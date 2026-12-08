package cmd

import (
	"fmt"
	"sort"
	"strings"

	"gopkg.in/yaml.v3"

	blisschemas "github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/kvstore"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/cluster"
)

// External KV stores (blis-substrate contracts/engine/kvstore). A deployment's kv_stores block
// names the store plugins it runs and on which nodes of each pool. The run builds each entry's
// plugin once, from its registration (kvstore.Lookup), with one Site for each node it runs on:
// the node's links as the run's own flows name them, so a store's flows share capacity with
// BLIS's. As it builds each engine, it attaches the engine to the store serving its node and
// hands it the store's handle (kvstore.Engine.UseStore) before the engine's first Schedule. The
// cluster hosts the stores (cluster.KVStoreHost).
//
// A deployment-level entry is one plugin for every pool that inherits it, so its stores may serve
// the engines of several pools; a pool's own entry serves that pool.

// kvStoreHost is the run's KV store host, built by engineDriverFactory from the deployment's
// kv_stores; nil when it states none. The run's DeploymentConfig takes it.
var kvStoreHost *cluster.KVStoreHost

// kvStorePool is one pool as the store host places stores and engines on it (kvStorePoolsOf).
type kvStorePool struct {
	// originNode is the cluster node of the pool's node 0.
	originNode  int
	gpusPerNode int
	// hostRate is each GPU's host link rate and nicRate the NIC's (0 on a one-node cluster), in
	// bytes per second.
	hostRate, nicRate float64
	// racks is each cluster node's rack plus one, as the pool's placements state it.
	racks map[int]int
	// place is where instance index's engine sits: its first node in cluster numbering, and the
	// ordinals of its GPUs on that node.
	place func(index int) (plan.Endpoint, []int)
	// host is one node's host memory as the pool's engines plan it, nil where the node's is not
	// stated. The engine's build site fills it (X7: only it imports the engine).
	host *poolHostFigure
}

// poolHostFigure is one node of a pool's host memory as its engines plan it (SUB-14): the node's
// stated memory and whose figure it is, the CPU KV tier and the host-resident tables one node
// holds.
type poolHostFigure struct {
	NodeGiB            float64
	Source             string
	TierGiB, TablesGiB float64
}

// kvStoreRun is the run's stores and which plugin serves each node of each pool.
type kvStoreRun struct {
	host  *cluster.KVStoreHost
	regs  []kvstore.Registration
	pools map[int]*kvStorePool
	// served is, for each pool, the plugin (the host's index) serving each of its nodes, counted
	// from the pool's first.
	served map[int]map[int]int
}

// registeredKVStores names every registered plugin, for a refusal.
func registeredKVStores() string {
	var names []string
	for _, r := range kvstore.Registered() {
		names = append(names, r.Name)
	}
	if len(names) == 0 {
		return "none is registered in this build"
	}
	return "registered: " + strings.Join(names, ", ")
}

// buildKVStores builds the stores dep's kv_stores block names over the run's pools. It returns
// nil when no pool the run builds runs a store.
func buildKVStores(dep *deployment.Deployment, pools map[int]*kvStorePool, horizon, seed int64) (*kvStoreRun, error) {
	if dep == nil {
		return nil, nil
	}
	var indices []int
	for i := range pools {
		indices = append(indices, i)
	}
	sort.Ints(indices)
	type entry struct {
		at    string
		store deployment.KVStore
		pools []int
	}
	var entries []entry
	for k, s := range dep.KVStores {
		e := entry{at: fmt.Sprintf("kv_stores[%d]", k), store: s}
		for _, i := range indices {
			if _, at := dep.PoolKVStores(i); at == "kv_stores" {
				e.pools = append(e.pools, i)
			}
		}
		entries = append(entries, e)
	}
	for _, i := range indices {
		if i >= len(dep.Pools) {
			continue
		}
		for k, s := range dep.Pools[i].KVStores {
			entries = append(entries, entry{at: fmt.Sprintf("pools[%d].kv_stores[%d]", i, k), store: s, pools: []int{i}})
		}
	}
	r := &kvStoreRun{host: cluster.NewKVStoreHost(horizon), pools: pools, served: map[int]map[int]int{}}
	built := false
	for _, e := range entries {
		if len(e.pools) == 0 {
			continue
		}
		reg, ok := kvstore.Lookup(e.store.Plugin)
		if !ok {
			return nil, fmt.Errorf("deployment %s.plugin: no KV store plugin %q (%s)", e.at, e.store.Plugin, registeredKVStores())
		}
		cfg := kvstore.Config{
			Seed: sim.NewStream(seed, sim.StreamName{Component: "kvstore", Purpose: "seed", Entity: e.at}).Int63(),
			// A store resolves the peer the router names (remote_kv_source.remote_host) to the
			// engine at that address, as the gateway names endpoints.
			Peer: r.host.Peer,
		}
		if n := e.store.Options.Node(); n != nil {
			b, err := yaml.Marshal(n)
			if err != nil {
				return nil, fmt.Errorf("deployment %s.options: %w", e.at, err)
			}
			cfg.Options = b
		}
		pi := len(r.regs)
		for _, i := range e.pools {
			p := pools[i]
			if r.served[i] == nil {
				r.served[i] = map[int]int{}
			}
			for _, n := range e.store.NodesIn(dep.Pools[i].Nodes) {
				site, err := p.site(p.originNode + n)
				if err != nil {
					return nil, fmt.Errorf("deployment %s: pools[%d] node %d: %w", e.at, i, n, err)
				}
				cfg.Sites = append(cfg.Sites, site)
				r.served[i][n] = pi
			}
		}
		got, err := r.host.AddPlugin(reg, cfg)
		if err != nil {
			return nil, fmt.Errorf("deployment %s: %w", e.at, err)
		}
		if got != pi {
			panic(fmt.Sprintf("kv store host: plugin index %d, want %d", got, pi))
		}
		r.regs = append(r.regs, reg)
		built = true
	}
	if !built {
		return nil, nil
	}
	if err := r.checkHostMemory(dep); err != nil {
		return nil, err
	}
	return r, nil
}

// checkHostMemory refuses a node whose host memory figure exceeds the node's stated host memory
// (SUB-14). A node's figure is what its stores hold, as their plugins report it, counted once
// however many stores and engines the node runs, plus each pool's own figure for the node: the
// host-resident tables, and the cpu_dram tier only on a node no store serves (where a store
// serves the node, the tier is the store's, and its report holds it). A node whose memory no
// source states is not checked.
func (r *kvStoreRun) checkHostMemory(dep *deployment.Deployment) error {
	type figure struct {
		stated    float64
		source    string
		engineGiB float64
	}
	const gib = float64(1 << 30)
	var indices []int
	for i := range r.pools {
		indices = append(indices, i)
	}
	sort.Ints(indices)
	nodes := map[int]*figure{}
	var order []int
	for _, i := range indices {
		p := r.pools[i]
		if p.host == nil || i >= len(dep.Pools) {
			continue
		}
		for n := range max(dep.Pools[i].Nodes, 1) {
			c := p.originNode + n
			f := nodes[c]
			if f == nil {
				f = &figure{stated: p.host.NodeGiB, source: p.host.Source}
				nodes[c] = f
				order = append(order, c)
			}
			f.engineGiB += p.host.TablesGiB
			if _, served := r.served[i][n]; !served {
				f.engineGiB += p.host.TierGiB
			}
		}
	}
	sort.Ints(order)
	for _, c := range order {
		f := nodes[c]
		b, err := r.host.HostBytes(c)
		if err != nil {
			return err
		}
		if used := f.engineGiB + float64(b)/gib; used > f.stated {
			return fmt.Errorf("node %d: its host memory is %g GiB (%s), but the run keeps %.1f GiB there: %.1f GiB its KV stores "+
				"hold, as their plugins report it, and %.1f GiB of the engines' own (host-resident tables, and a CPU tier no store "+
				"serves). Shrink the stores' tiers in their options, or state host_memory_gib in the cluster if the node has more",
				c, f.stated, f.source, used, float64(b)/gib, f.engineGiB)
		}
	}
	return nil
}

// site is cluster node node's Site: one host link per GPU and, on a cluster of more than one
// node, the NIC's two links, named as the run's own flows name them.
func (p *kvStorePool) site(node int) (kvstore.Site, error) {
	if !(p.hostRate > 0) {
		return kvstore.Site{}, fmt.Errorf("the chip's host link states no rate, so a store's flows cannot cross it: the scenario's "+
			"coefficient sets carry no %s for it (the registry set cost-model-offload-tiers)", coefficient.OffloadTierReadRate(cpuTierDevice))
	}
	s := kvstore.Site{Node: plan.Endpoint{Node: node, Rack: max(p.racks[node]-1, 0)}}
	for g := range max(p.gpusPerNode, 1) {
		s.Host = append(s.Host, kernel.LinkUse{Link: kernel.LinkID(fmt.Sprintf("host/node/%d/gpu/%d", node, g)),
			BytesPerSecond: p.hostRate})
	}
	if p.nicRate > 0 {
		s.NICEgress = kernel.LinkUse{Link: kernel.LinkID(fmt.Sprintf("nic/egress/node/%d", node)), BytesPerSecond: p.nicRate}
		s.NICIngress = kernel.LinkUse{Link: kernel.LinkID(fmt.Sprintf("nic/ingress/node/%d", node)), BytesPerSecond: p.nicRate}
	}
	return s, nil
}

// attach gives instance index's engine, built from pool pool, the store serving its node, if a
// store serves it. An engine on such a node that cannot reach a store is refused: the store would
// serve nothing, and the run would not be the deployment it states.
func (r *kvStoreRun) attach(eng engine.Engine, index, pool int) error {
	if r == nil {
		return nil
	}
	p, ok := r.pools[pool]
	if !ok {
		return nil
	}
	at, gpus := p.place(index)
	pi, ok := r.served[pool][at.Node-p.originNode]
	if !ok {
		return nil
	}
	reg := r.regs[pi]
	ref := fmt.Sprintf("instance_%d", index)
	ke, ok := eng.(kvstore.Engine)
	if !ok {
		return fmt.Errorf("%s runs on node %d, which KV store plugin %q serves, and its engine (%T) cannot reach an external store "+
			"(it does not implement kvstore.Engine)", ref, at.Node, reg.Name, eng)
	}
	layout, err := ke.StoreLayout()
	if err != nil {
		return fmt.Errorf("%s: the engine's KV layout for a store: %w", ref, err)
	}
	h, err := r.host.Attach(pi, ref, kvstore.EngineSite{Node: at, GPUs: gpus}, layout)
	if err != nil {
		return err
	}
	if err := ke.UseStore(reg, h); err != nil {
		return fmt.Errorf("%s: the engine refused KV store plugin %q: %w", ref, reg.Name, err)
	}
	return nil
}

// groupOrdinals are the ordinals, within its first node, of the GPUs of the g-th group of
// groupGPUs GPUs on nodes of gpusPerNode: groups that fit in a node fill it in order, and a wider
// group holds every GPU of each node it spans.
func groupOrdinals(g, groupGPUs, gpusPerNode int) []int {
	width, start := max(groupGPUs, 1), 0
	if gpusPerNode > 0 {
		if width >= gpusPerNode {
			width = gpusPerNode
		} else {
			start = (g % (gpusPerNode / width)) * width
		}
	}
	out := make([]int, width)
	for i := range out {
		out[i] = start + i
	}
	return out
}

// kvStoreReports are the stores' exported series as the Result carries them (Reports.KVStores):
// each store's under its key, nil when the run has none.
func kvStoreReports(ms []cluster.KVStoreMetrics) map[string]any {
	if len(ms) == 0 {
		return nil
	}
	out := make(map[string]any, len(ms))
	for _, m := range ms {
		families := make([]any, 0, len(m.Metrics.Families))
		for _, f := range m.Metrics.Families {
			samples := make([]any, 0, len(f.Samples))
			for _, s := range f.Samples {
				row := map[string]any{"value": s.Value}
				if s.Name != "" {
					row["name"] = s.Name
				}
				if len(s.Labels) > 0 {
					labels := make(map[string]any, len(s.Labels))
					for k, v := range s.Labels {
						labels[k] = v
					}
					row["labels"] = labels
				}
				samples = append(samples, row)
			}
			fam := map[string]any{"name": f.Name, "kind": string(f.Kind), "samples": samples}
			if f.Help != "" {
				fam["help"] = f.Help
			}
			families = append(families, fam)
		}
		out[m.Key] = map[string]any{"at_us": int64(m.Metrics.At), "families": families}
	}
	return out
}

// runKVStores builds the stores the run's deployment names, nil when it names none.
func runKVStores(horizon, seed int64) (*kvStoreRun, error) {
	sc, dep, err := blisschemas.LoadBundle(engineScenarioPath())
	if err != nil {
		return nil, fmt.Errorf("reading the deployment's kv_stores: %w", err)
	}
	if dep == nil || !statesKVStores(dep) {
		return nil, nil
	}
	pools, err := kvStorePoolsOf(kernelPDOpened, kernelOpened, sc.Cluster.Nodes)
	if err != nil {
		return nil, err
	}
	return buildKVStores(dep, pools, horizon, seed)
}

// statesKVStores reports whether the deployment or any pool states a kv_stores entry.
func statesKVStores(dep *deployment.Deployment) bool {
	if len(dep.KVStores) > 0 {
		return true
	}
	for _, p := range dep.Pools {
		if len(p.KVStores) > 0 {
			return true
		}
	}
	return false
}
