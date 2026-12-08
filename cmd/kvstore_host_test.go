package cmd

import (
	"fmt"
	"reflect"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/kvstore"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"

	"github.com/inference-sim/inference-sim/sim/cluster"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
)

// The deployment's kv_stores block builds each entry's plugin once, with one Site per node it runs
// on, and attaches each engine on such a node to its store.

const testKVStorePlugin = "test-kvstore"

// recordingPlugin records what it was built with and what attached to it.
type recordingPlugin struct {
	cfg      kvstore.Config
	attached []kvstore.EngineSite
	store    *recordingStore
	// hostBytes is what the plugin reports holding on each of its sites.
	hostBytes int64
}

type recordingStore struct{ kvstore.Store }

func (p *recordingPlugin) Attach(_ kvstore.EngineRef, at kvstore.EngineSite, _ kvstore.KVLayout) (kvstore.Store, error) {
	p.attached = append(p.attached, at)
	return p.store, nil
}

func (p *recordingPlugin) Stores() []kvstore.Store                    { return []kvstore.Store{p.store} }
func (p *recordingPlugin) NextWake(kvstore.Time) (kvstore.Time, bool) { return 0, false }
func (p *recordingPlugin) Wake(kvstore.Time) []kvstore.StoreActions   { return nil }
func (p *recordingPlugin) HostBytes(plan.Endpoint) int64              { return p.hostBytes }
func (p *recordingPlugin) Manifest() kvstore.Manifest {
	return kvstore.Manifest{Module: "example.com/recording", Version: "v0.0.0", Commit: "test",
		Store:  kvstore.StoreRelease{Name: "recording", Release: "test", Commit: "test"},
		Params: []kvstore.Parameter{{Name: "rate", Value: "1", Unit: "bytes/s", Provenance: kvstore.Placeholder, Source: "test"}}}
}

// builtPlugins are the plugins the registered test plugin built, in order.
var builtPlugins []*recordingPlugin

// testHostBytes is what each test plugin it builds reports holding on each of its sites.
var testHostBytes int64

func init() {
	kvstore.Register(kvstore.Registration{Name: testKVStorePlugin, SpecName: "TestKVStoreSpec",
		New: func(cfg kvstore.Config) (kvstore.Plugin, error) {
			p := &recordingPlugin{cfg: cfg, store: &recordingStore{}, hostBytes: testHostBytes}
			builtPlugins = append(builtPlugins, p)
			return p, nil
		}})
}

func kvDeployment(t *testing.T, doc string) *deployment.Deployment {
	t.Helper()
	var d deployment.Deployment
	if err := yaml.Unmarshal([]byte(doc), &d); err != nil {
		t.Fatal(err)
	}
	if p := d.Validate(); !p.OK() {
		t.Fatalf("the test deployment is invalid:\n%s", p.Error())
	}
	return &d
}

// testPools are two pools of two 4-GPU nodes, the second starting at cluster node 2; each
// instance is a two-GPU group, two to a node.
func testPools(nic float64) map[int]*kvStorePool {
	pool := func(origin int) *kvStorePool {
		return &kvStorePool{originNode: origin, gpusPerNode: 4, hostRate: 5e10, nicRate: nic, racks: map[int]int{origin: 1, origin + 1: 1},
			place: func(index int) (plan.Endpoint, []int) {
				g := index % 4
				return plan.Endpoint{Node: origin + g/2}, groupOrdinals(g, 2, 4)
			}}
	}
	return map[int]*kvStorePool{0: pool(0), 1: pool(2)}
}

const twoPools = `kind: Deployment
name: d
pd_transfer: {connector: NixlConnector}
pools:
  - {role: prefill, nodes: 2, parallel: {tp: 2, pp: 1, dp: 1}, engine: {}%s}
  - {role: decode, nodes: 2, parallel: {tp: 2, pp: 1, dp: 1}, engine: {}%s}
%s`

func TestBuildKVStores_SitesSeedsAndOptions(t *testing.T) {
	builtPlugins = nil
	dep := kvDeployment(t, fmt.Sprintf(twoPools, ", kv_stores: [{plugin: test-kvstore, nodes: [1], options: {dram: 1}}]", "",
		"kv_stores: [{plugin: test-kvstore}]\n"))
	r, err := buildKVStores(dep, testPools(2.5e10), 1000, 42)
	if err != nil {
		t.Fatal(err)
	}
	if len(builtPlugins) != 2 {
		t.Fatalf("%d plugins built, want the deployment's entry (decode pool) and the prefill pool's own", len(builtPlugins))
	}
	shared, own := builtPlugins[0], builtPlugins[1]
	var nodes []int
	for _, s := range shared.cfg.Sites {
		nodes = append(nodes, s.Node.Node)
	}
	if !reflect.DeepEqual(nodes, []int{2, 3}) {
		t.Errorf("the deployment's entry runs on cluster nodes %v, want the decode pool's 2 and 3 (the prefill pool states its own)", nodes)
	}
	if len(own.cfg.Sites) != 1 || own.cfg.Sites[0].Node.Node != 1 {
		t.Errorf("the prefill pool's entry runs on %+v, want its node 1", own.cfg.Sites)
	}
	s := own.cfg.Sites[0]
	want := kvstore.Site{Node: plan.Endpoint{Node: 1}, Host: []kernel.LinkUse{
		{Link: "host/node/1/gpu/0", BytesPerSecond: 5e10}, {Link: "host/node/1/gpu/1", BytesPerSecond: 5e10},
		{Link: "host/node/1/gpu/2", BytesPerSecond: 5e10}, {Link: "host/node/1/gpu/3", BytesPerSecond: 5e10}},
		NICEgress:  kernel.LinkUse{Link: "nic/egress/node/1", BytesPerSecond: 2.5e10},
		NICIngress: kernel.LinkUse{Link: "nic/ingress/node/1", BytesPerSecond: 2.5e10}}
	if !reflect.DeepEqual(s, want) {
		t.Errorf("site %+v\nwant %+v", s, want)
	}
	if string(own.cfg.Options) != "{dram: 1}\n" || shared.cfg.Options != nil {
		t.Errorf("options %q and %q, want the prefill entry's and none", own.cfg.Options, shared.cfg.Options)
	}
	if own.cfg.Seed == shared.cfg.Seed {
		t.Errorf("two entries share seed %d", own.cfg.Seed)
	}
	again, _ := buildKVStores(dep, testPools(2.5e10), 1000, 42)
	if again == nil || builtPlugins[2].cfg.Seed != shared.cfg.Seed || builtPlugins[3].cfg.Seed != own.cfg.Seed {
		t.Errorf("seeds differ between two builds of one run")
	}
	other, _ := buildKVStores(dep, testPools(2.5e10), 1000, 43)
	if other == nil || builtPlugins[4].cfg.Seed == shared.cfg.Seed {
		t.Errorf("another run seed gives the plugin the same seed")
	}
	if got := r.host.Plugins(); !reflect.DeepEqual(got, []string{testKVStorePlugin}) {
		t.Errorf("plugins %v", got)
	}
	// Each plugin resolves the router's endpoint addresses through the run's host (Peer); before
	// the host runs in a cluster it resolves none.
	for _, p := range []*recordingPlugin{shared, own} {
		if p.cfg.Peer == nil {
			t.Fatal("a plugin was built with no peer resolver")
		}
		if ref, ok := p.cfg.Peer("10.1.0.0:8000"); ok {
			t.Errorf("an unbound host resolved a peer to %q", ref)
		}
	}
	// On a one-node cluster a site states no NIC.
	builtPlugins = nil
	if _, err := buildKVStores(dep, testPools(0), 1000, 42); err != nil {
		t.Fatal(err)
	}
	if s := builtPlugins[1].cfg.Sites[0]; s.NICEgress != (kernel.LinkUse{}) || s.NICIngress != (kernel.LinkUse{}) {
		t.Errorf("a site with no NIC rate states NIC links %+v %+v", s.NICEgress, s.NICIngress)
	}
}

func TestBuildKVStores_NoBlockBuildsNothing(t *testing.T) {
	r, err := buildKVStores(kvDeployment(t, fmt.Sprintf(twoPools, "", "", "")), testPools(0), 1000, 1)
	if err != nil || r != nil {
		t.Errorf("a deployment with no kv_stores built %+v (%v)", r, err)
	}
	var nilRun *kvStoreRun
	if err := nilRun.attach(nil, 0, 0); err != nil {
		t.Errorf("attach with no stores: %v", err)
	}
}

// An unregistered plugin is refused, naming the registered ones.
func TestBuildKVStores_UnregisteredPlugin(t *testing.T) {
	dep := kvDeployment(t, fmt.Sprintf(twoPools, "", "", "kv_stores: [{plugin: no-such-store}]\n"))
	_, err := buildKVStores(dep, testPools(0), 1000, 1)
	if err == nil || !strings.Contains(err.Error(), `no KV store plugin "no-such-store"`) ||
		!strings.Contains(err.Error(), "registered: "+testKVStorePlugin) {
		t.Errorf("err %v, want a refusal naming the plugin and the registered ones", err)
	}
}

// storeReaching is an engine that reaches an external store and states its layout.
type storeReaching struct {
	engine.Engine
	reg kvstore.Registration
	h   kvstore.Handle
}

func (e *storeReaching) UseStore(r kvstore.Registration, h kvstore.Handle) error {
	e.reg, e.h = r, h
	return nil
}

func (e *storeReaching) StoreLayout() (kvstore.KVLayout, error) {
	return kvstore.KVLayout{KeyBytes: 4096, BlocksPerKey: 1, TokensPerBlock: 16, Ranks: 2}, nil
}

// An engine on a node a store serves is attached at its site, with its GPUs' ordinals, and given
// the store's handle; one on another node is left alone; one that cannot reach a store is refused.
func TestKVStoreRun_Attach(t *testing.T) {
	builtPlugins = nil
	dep := kvDeployment(t, fmt.Sprintf(twoPools, ", kv_stores: [{plugin: test-kvstore, nodes: [1]}]", "", ""))
	r, err := buildKVStores(dep, testPools(0), 1000, 1)
	if err != nil {
		t.Fatal(err)
	}
	served, unserved := &storeReaching{}, &storeReaching{}
	// Instance 3 is the pool's fourth group: node 1, GPUs 2 and 3. Instance 0 is on node 0.
	if err := r.attach(served, 3, 0); err != nil {
		t.Fatal(err)
	}
	if err := r.attach(unserved, 0, 0); err != nil {
		t.Fatal(err)
	}
	if served.h == nil || served.reg.Name != testKVStorePlugin || unserved.h != nil {
		t.Errorf("handles: served %v (%q), unserved %v", served.h, served.reg.Name, unserved.h)
	}
	p := builtPlugins[0]
	if want := []kvstore.EngineSite{{Node: plan.Endpoint{Node: 1}, GPUs: []int{2, 3}}}; !reflect.DeepEqual(p.attached, want) {
		t.Errorf("attached %+v, want %+v", p.attached, want)
	}
	var plain struct{ engine.Engine }
	err = r.attach(plain, 2, 0)
	if err == nil || !strings.Contains(err.Error(), "does not implement kvstore.Engine") {
		t.Errorf("an engine that cannot reach a store: %v", err)
	}
}

func TestGroupOrdinals(t *testing.T) {
	for _, c := range []struct {
		g, width, perNode int
		want              []int
	}{
		{0, 4, 8, []int{0, 1, 2, 3}},
		{1, 4, 8, []int{4, 5, 6, 7}},
		{2, 4, 8, []int{0, 1, 2, 3}},
		{3, 6, 8, []int{0, 1, 2, 3, 4, 5}}, // one 6-GPU group a node
		{1, 16, 8, []int{0, 1, 2, 3, 4, 5, 6, 7}},
		{0, 2, 0, []int{0, 1}},
	} {
		if got := groupOrdinals(c.g, c.width, c.perNode); !reflect.DeepEqual(got, c.want) {
			t.Errorf("groupOrdinals(%d, %d, %d) = %v, want %v", c.g, c.width, c.perNode, got, c.want)
		}
	}
}

// A pool's site links take the rates the run's own flows use: the host link at the rate the
// Environment prices a same-node copy over it, and the NIC at the kernel's handoff rate.
func TestKVStorePoolsOf_RatesAreTheRunsOwn(t *testing.T) {
	pools, _ := offloadDPPools(t)
	got, err := kvStorePoolsOf(pools, nil, 8)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Fatalf("%d pools, want the prefill and decode pools", len(got))
	}
	for i, p := range got {
		m := pools.prefill
		if p.originNode != poolOrigin(pools.prefill).Node {
			m = pools.decode
		}
		e, err := newTransferEnvironment(m, nil)
		if err != nil {
			t.Fatal(err)
		}
		if p.hostRate != e.hostRate() || !(p.hostRate > 0) {
			t.Errorf("pool %d: host rate %v, the Environment's %v", i, p.hostRate, e.hostRate())
		}
		d := m.Kernel().PDTransferDemand(1, kernel.Placement{Node: 0, Rack: 0}, kernel.Placement{Node: 1, Rack: 1})
		var nic float64
		for _, l := range d.Links {
			if strings.HasPrefix(string(l.Link), "nic/") {
				nic = l.BytesPerSecond
			}
		}
		if p.nicRate != nic || !(nic > 0) {
			t.Errorf("pool %d: NIC rate %v, the kernel's %v", i, p.nicRate, nic)
		}
	}
	one, err := kvStorePoolsOf(pools, nil, 1)
	if err != nil {
		t.Fatal(err)
	}
	for i, p := range one {
		if p.nicRate != 0 {
			t.Errorf("pool %d of a one-node cluster states a NIC rate %v", i, p.nicRate)
		}
	}
}

func TestKVStoreReports(t *testing.T) {
	if kvStoreReports(nil) != nil {
		t.Error("no stores reported something")
	}
	got := kvStoreReports([]cluster.KVStoreMetrics{{Key: "p/0", Metrics: engine.Metrics{At: 7, Families: []engine.Family{
		{Name: "hits", Kind: engine.Counter, Help: "h", Samples: []engine.Sample{{Value: 3, Labels: map[string]string{"tier": "dram"}}}}}}}})
	want := map[string]any{"p/0": map[string]any{"at_us": int64(7), "families": []any{map[string]any{"name": "hits", "kind": "counter",
		"help": "h", "samples": []any{map[string]any{"value": 3.0, "labels": map[string]any{"tier": "dram"}}}}}}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("reports %#v\nwant %#v", got, want)
	}
}

// A run records the plugins it used in its revisions; one with none records none, so its Result
// is as before.
func TestResultRevisions_KVStorePlugins(t *testing.T) {
	if r := resultRevisions(); r.KVStorePlugins != nil {
		t.Errorf("a run with no stores records plugins %v", r.KVStorePlugins)
	}
	m := (&recordingPlugin{}).Manifest()
	r := resultRevisions(cluster.PluginManifest{Name: "certus", Manifest: m})
	want := []result.KVStorePlugin{{Name: "certus", Module: m.Module, Version: m.Version, Commit: m.Commit,
		Store:  result.KVStoreRelease{Name: "recording", Release: "test", Commit: "test"},
		Params: []result.KVStorePluginParam{{Name: "rate", Value: "1", Unit: "bytes/s", Provenance: "placeholder", Source: "test"}}}}
	if !reflect.DeepEqual(r.KVStorePlugins, want) {
		t.Errorf("plugins %+v, want the manifest copied: %+v", r.KVStorePlugins, want)
	}
}

// Through the command: a deployment naming a plugin this build does not register is refused,
// naming it; one naming a registered plugin on an engine whose offload names no store's spec is
// refused, naming that; the same deployment with no kv_stores runs (TestRunCmd_KernelBackend_*).
func TestRunCmd_KVStoreRefusals(t *testing.T) {
	for _, tt := range []struct{ plugin, want string }{
		{"no-such-store", `no KV store plugin \"no-such-store\" (registered: ` + testKVStorePlugin},
		{testKVStorePlugin, "the engine's configuration names no external store's spec"},
	} {
		t.Run(tt.plugin, func(t *testing.T) {
			// A store's host links take the CPU tier's rate, a registry entry the scenario lists.
			dir := colocatedVariant(t, setField("Deployment", "[{plugin: "+tt.plugin+"}]", "kv_stores"),
				setField("Scenario", "[cost-model-primitives, cost-model-collectives, cost-model-host-overheads, "+
					"cost-model-attention, cost-model-recurrent, cost-model-memory, cost-model-offload-tiers]", "coefficients"))
			_, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "variant.yaml", "--num-requests", "4", "--rate", "2")
			if err == nil || !strings.Contains(stderr, tt.want) {
				t.Errorf("want a refusal naming %q, got err=%v\n%s", tt.want, err, lastLines(stderr, 8))
			}
		})
	}
}

// A node's host memory figure counts what its stores hold once, as their plugins report it, and
// the engines' own figures beside it, with the cpu_dram tier only where no store serves the node
// (SUB-14, the RFC's BC-H4-6).
func TestBuildKVStores_HostMemoryPerNode(t *testing.T) {
	const gib = int64(1) << 30
	pools := func(stated float64) map[int]*kvStorePool {
		ps := testPools(0)
		for _, p := range ps {
			p.host = &poolHostFigure{NodeGiB: stated, Source: "stated", TierGiB: 8, TablesGiB: 1}
		}
		return ps
	}
	everyNode := fmt.Sprintf(twoPools, "", "", "kv_stores: [{plugin: test-kvstore}]\n")
	oneNode := fmt.Sprintf(twoPools, ", kv_stores: [{plugin: test-kvstore, nodes: [1]}]", "", "")
	cases := []struct {
		name     string
		doc      string
		store    int64
		stated   float64
		refusal  []string // empty: the run builds
		noStated bool
	}{
		// 8 GiB a node held by the store and 1 of tables: 9 GiB, not 17 (the tier is the store's).
		{name: "the store's tier is counted once", doc: everyNode, store: 8 * gib, stated: 9},
		{name: "a store's report over the node", doc: everyNode, store: 8 * gib, stated: 8.5,
			refusal: []string{"node 0", "8.5 GiB", "8.0 GiB its KV stores hold", "host_memory_gib"}},
		// Node 1 holds the store's 2 GiB and the tables (3 GiB); node 0, which no store serves,
		// holds the engine's own 8 GiB tier and the tables (9 GiB).
		{name: "a node no store serves keeps the engine's tier", doc: oneNode, store: 2 * gib, stated: 5,
			refusal: []string{"node 0", "9.0 GiB", "0.0 GiB its KV stores hold"}},
		{name: "nothing stated: nothing checked", doc: everyNode, store: 1 << 50, noStated: true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			testHostBytes = c.store
			defer func() { testHostBytes = 0 }()
			ps := pools(c.stated)
			if c.noStated {
				ps = testPools(0)
			}
			_, err := buildKVStores(kvDeployment(t, c.doc), ps, 1000, 1)
			if len(c.refusal) == 0 {
				if err != nil {
					t.Fatalf("refused: %v", err)
				}
				return
			}
			if err == nil {
				t.Fatal("built")
			}
			for _, w := range c.refusal {
				if !strings.Contains(err.Error(), w) {
					t.Errorf("the refusal %q does not name %q", err, w)
				}
			}
		})
	}
}
