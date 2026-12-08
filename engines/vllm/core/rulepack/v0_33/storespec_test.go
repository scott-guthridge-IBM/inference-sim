// Original to blis-vllm.

package v0_33

import (
	"errors"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/kvstore"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
)

func init() {
	kvstore.Register(kvstore.Registration{Name: "rules-test-store", SpecName: "RulesTestStoreSpec", SpecModulePath: "test_pkg.store",
		New: func(kvstore.Config) (kvstore.Plugin, error) { return nil, errors.New("not built") }})
}

// A spec an external KV store plugin of this build stands for, named with the plugin's
// spec_module_path, is known; the same spec under another module path, or none, is not.
func TestOffloadSpecKnownConsultsTheStoreRegistry(t *testing.T) {
	for _, c := range []struct {
		path  string
		fires bool
	}{{"test_pkg.store", false}, {"other_pkg.store", true}, {"", true}} {
		opts, err := engineconfig.EncodeConnectorOptions(&engineconfig.ConnectorOptions{SpecModulePath: c.path})
		if err != nil {
			t.Fatal(err)
		}
		if c.path == "" {
			opts = deployment.EngineBlock{}
		}
		s := dep(colocated(deployment.Parallelism{TP: 8, PP: 1, DP: 1}, engineconfig.Engine{}))
		s.Offload = &deployment.Offload{Spec: "RulesTestStoreSpec", ConnectorOptions: opts,
			Tiers: []deployment.Tier{{Device: "cpu_dram", Bytes: 1 << 40}}}
		if p := run(t, s, moe224Graph()); fired(p, "offload-spec-known") != c.fires {
			t.Errorf("spec_module_path %q: offload-spec-known fired %v, want %v", c.path, !c.fires, c.fires)
		}
	}
}
