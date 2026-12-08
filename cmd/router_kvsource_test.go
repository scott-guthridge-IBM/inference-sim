package cmd

import (
	"fmt"
	"testing"
)

// The routing sidecars pull from a router-named KV source only as the deployment's router.sidecar
// states, by the sidecar's p2pPullAvailable: --kv-connector=offloading, or nixlv2 with
// --enable-p2p-pull. A deployment that states no sidecar has no pull, whatever its engines run:
// nothing is inferred from the pools' connectors.
func TestPullsKVSource(t *testing.T) {
	const colocated = "kind: Deployment\nname: d\npools:\n  - {role: colocated, nodes: 1, parallel: {tp: 1, pp: 1, dp: 1}, engine: {}}\n%s"
	const offload = "offload: {connector: OffloadingConnector, tiers: [{tier: cpu_dram, bytes: 1073741824}]}\n"
	for _, tc := range []struct {
		name string
		doc  string
		want bool
	}{
		{"aggregated, sidecar over offloading", fmt.Sprintf(colocated, offload+"router: {sidecar: {kv_connector: offloading}}\n"), true},
		{"aggregated, no sidecar", fmt.Sprintf(colocated, offload), false},
		{"aggregated, a router block without a sidecar", fmt.Sprintf(colocated, offload+"router: {epp_flags: [--pool-name=x]}\n"), false},
		{"P/D, nixlv2 with p2p pull", fmt.Sprintf(twoPools, "", "", offload+"router: {sidecar: {kv_connector: nixlv2, enable_p2p_pull: true}}\n"), true},
		{"P/D, nixlv2 without p2p pull", fmt.Sprintf(twoPools, "", "", offload+"router: {sidecar: {kv_connector: nixlv2}}\n"), false},
		{"P/D, no sidecar", fmt.Sprintf(twoPools, "", "", offload), false},
		{"P/D, shared storage", fmt.Sprintf(twoPools, "", "", "router: {sidecar: {kv_connector: shared-storage}}\n"), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := pullsKVSource(kvDeployment(t, tc.doc)); got != tc.want {
				t.Errorf("pullsKVSource = %t, want %t", got, tc.want)
			}
		})
	}
}
