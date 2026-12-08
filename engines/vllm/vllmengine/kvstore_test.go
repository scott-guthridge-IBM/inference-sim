// Original to blis-vllm.

package vllmengine

import (
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/kvstore"
	"gopkg.in/yaml.v3"
)

var engineTestStore = kvstore.Registration{Name: "vllmengine-test-store", SpecName: "EngineTestStoreSpec",
	SpecModulePath: "test_pkg.store", New: func(kvstore.Config) (kvstore.Plugin, error) { return nil, errors.New("not built") }}

func init() { kvstore.Register(engineTestStore) }

// storeScenario is the arm-D fixture with its offload naming spec under the connector options'
// spec_module_path module.
func storeScenario(t *testing.T, spec, module string) engine.Spec {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("testdata", "muse-h200-roce-armD-pp1-sync.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	s := strings.Replace(string(raw), "  eviction_policy: lru\n", "  spec: "+spec+"\n  connector_options: {spec_module_path: "+module+"}\n", 1)
	path := filepath.Join(t.TempDir(), "s.yaml")
	if err := os.WriteFile(path, []byte(s), 0o644); err != nil {
		t.Fatal(err)
	}
	r := roots(t, "muse-h200-roce-armD-pp1-sync.yaml")
	r[RootScenario] = path
	return engine.Spec{Kind: "vllm", UpstreamVersion: "0.34.0+0fda86a35419", Roots: r}
}

// A deployment whose offload names a spec a registered plugin stands for, by its spec_name and the
// connector options' spec_module_path, builds an engine that reaches the plugin's store
// (kvstore.Engine) and states the layout the store needs; the same spec from another module is
// refused as code BLIS does not have.
func TestADeploymentNamingARegisteredSpecBuildsAStoreEngine(t *testing.T) {
	Register()
	e, err := engine.New(storeScenario(t, "EngineTestStoreSpec", "test_pkg.store"))
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := e.(kvstore.Engine); !ok {
		t.Fatalf("%T is not a kvstore.Engine", e)
	}
	l, err := e.(interface {
		StoreLayout() (kvstore.KVLayout, error)
	}).StoreLayout()
	if err != nil || l.Validate() != nil || l.BlocksPerKey != 1 || l.Ranks != 8 {
		t.Fatalf("layout %+v (%v), want one block a key over the pool's 8 ranks", l, err)
	}
	if _, err := e.Schedule(0); !errors.Is(err, kvstore.ErrNoStore) {
		t.Fatalf("Schedule with no store: %v, want kvstore.ErrNoStore", err)
	}
	if _, err := engine.New(storeScenario(t, "EngineTestStoreSpec", "other_pkg.store")); err == nil ||
		!strings.Contains(err.Error(), "code_not_visible") {
		t.Fatalf("a spec of another module: %v, want refused as code_not_visible", err)
	}
}

// A P/D deployment over MultiConnector[NixlConnector, OffloadingConnector] whose offload names a
// spec a registered plugin stands for builds both pools as engines that reach the plugin's store:
// the offloading child states the spec under spec_name and its spec_module_path, as vLLM reads them
// from the child's kv_connector_extra_config. Left in kv_offload, spec_module_path is refused beside
// the MultiConnector, and without it the spec is code vLLM does not ship.
func TestAMultiConnectorPoolNamingARegisteredSpecReachesTheStore(t *testing.T) {
	Register()
	raw, err := os.ReadFile(filepath.Join("testdata", multiScenario))
	if err != nil {
		t.Fatal(err)
	}
	s := strings.Replace(string(raw), "  eviction_policy: lru\n",
		"  spec: EngineTestStoreSpec\n  connector_options: {spec_module_path: test_pkg.store}\n", 1)
	path := filepath.Join(t.TempDir(), "s.yaml")
	if err := os.WriteFile(path, []byte(s), 0o644); err != nil {
		t.Fatal(err)
	}
	r := roots(t, multiScenario)
	r[RootScenario] = path
	for pool, role := range []string{"kv_producer", "kv_consumer"} {
		done, err := prepare(engine.Spec{Kind: "vllm", UpstreamVersion: "0.34.0+0fda86a35419", Roots: r, Pool: pool}, nil)
		if err != nil {
			t.Fatal(err)
		}
		var b struct {
			KV struct {
				Connector string `yaml:"connector"`
				Role      string `yaml:"kv_role"`
				Extra     struct {
					Connectors []struct {
						Connector string         `yaml:"kv_connector"`
						Extra     map[string]any `yaml:"kv_connector_extra_config"`
					} `yaml:"connectors"`
				} `yaml:"kv_connector_extra_config"`
			} `yaml:"kv_transfer"`
			Off map[string]any `yaml:"kv_offload"`
		}
		if err := done.Config.Decode(&b); err != nil {
			t.Fatal(err)
		}
		kids := b.KV.Extra.Connectors
		if b.KV.Connector != "MultiConnector" || b.KV.Role != role || len(kids) != 2 ||
			kids[0].Connector != "NixlConnector" || kids[1].Connector != "OffloadingConnector" ||
			kids[1].Extra["spec_name"] != "EngineTestStoreSpec" || kids[1].Extra["spec_module_path"] != "test_pkg.store" {
			t.Fatalf("pool %d: kv_transfer %+v, want NIXL then the offloading child naming the store's spec and module", pool, b.KV)
		}
		for _, k := range []string{"spec", "spec_module_path"} {
			if _, ok := b.Off[k]; ok {
				t.Errorf("pool %d: kv_offload still states %s: %v", pool, k, b.Off)
			}
		}
		e, err := engine.New(engine.Spec{Kind: "vllm", UpstreamVersion: "0.34.0+0fda86a35419", Roots: r, Pool: pool})
		if err != nil {
			t.Fatalf("pool %d: %v", pool, err)
		}
		if _, ok := e.(kvstore.Engine); !ok {
			t.Fatalf("pool %d: %T is not a kvstore.Engine", pool, e)
		}
		rq := req("a", 4096, 8)
		if err := e.Add(rq, 0); err != nil {
			t.Fatal(err)
		}
		if _, err := e.Schedule(0); !errors.Is(err, kvstore.ErrNoStore) {
			t.Fatalf("pool %d: Schedule with no store: %v, want kvstore.ErrNoStore (the engine asks the store)", pool, err)
		}
	}
}

// splitOffload moves every key the offloading child reads into the child's tier under vLLM's names,
// and keeps in kv_offload only what vLLM derives from the model.
func TestSplitOffloadMovesTheChildsKeys(t *testing.T) {
	var off yaml.Node
	if err := yaml.Unmarshal([]byte("{connector: OffloadingConnector, cpu_bytes: 8, bytes_per_block: 2, workers: 1, mla: false, "+
		"copies: 1, spec: S, spec_module_path: m.s, eviction_policy: lru, block_size: 32, blocks_per_chunk: 2, "+
		"offload_prompt_only: false}"), &off); err != nil {
		t.Fatal(err)
	}
	derived, tier := splitOffload(off.Content[0])
	var d, c map[string]any
	if err := derived.Decode(&d); err != nil {
		t.Fatal(err)
	}
	if err := tier.Decode(&c); err != nil {
		t.Fatal(err)
	}
	want := map[string]any{"cpu_bytes_to_use": 8, "spec_name": "S", "spec_module_path": "m.s", "eviction_policy": "lru",
		"block_size": 32, "blocks_per_chunk": 2, "offload_prompt_only": false}
	if !reflect.DeepEqual(c, want) {
		t.Errorf("child tier %v, want %v", c, want)
	}
	if !reflect.DeepEqual(d, map[string]any{"connector": "OffloadingConnector", "bytes_per_block": 2, "workers": 1, "mla": false, "copies": 1}) {
		t.Errorf("kv_offload %v, want only the connector and what vLLM derives from the model", d)
	}
}
