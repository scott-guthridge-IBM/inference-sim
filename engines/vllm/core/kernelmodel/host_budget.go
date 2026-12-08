// Original to blis-vllm.

package kernelmodel

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/scenario"

	latencykernel "github.com/inference-sim/inference-sim/substrate/kernel"
)

// cpuTierDevice is the catalog device that names host DRAM (build.OffloadCPUTier).
const cpuTierDevice = "cpu_dram"

// hostBudget is a node's host memory against what the pool keeps in it (SUB-14, #1924): the CPU KV
// tier, and the model's host-resident Engram tables.
type hostBudget struct {
	// NodeGiB and Source are the node's host memory and whose figure it is.
	NodeGiB float64
	Source  scenario.PackagingSource
	// TierGiB is the CPU tier one node holds. The tier's bytes are the engine's (cpu_bytes_to_use is
	// per engine core), and a node runs ranksOnNode / ranksPerEngine engines, or a share of one
	// where an engine spans nodes.
	TierGiB float64
	// TablesGiB is the Engram tables one node holds: the shards its ranks read.
	TablesGiB float64
}

// UsedGiB is what the pool keeps in one node's host memory.
func (b hostBudget) UsedGiB() float64 { return b.TierGiB + b.TablesGiB }

// hostBudgetOf is the host memory one node of the pool holds against the node's, or nil where no
// source states the node's memory (scenario.Cluster.HostMemory): then nothing can be checked, and
// the pool is not refused for it. The chip's entry states it only where the product fixes it (a
// Grace compute tray); any other scenario states host_memory_gib to have it checked.
func hostBudgetOf(cluster scenario.Cluster, chip *hardware.Chip, par deployment.Parallelism, tiers []deployment.Tier,
	gpusPerNode int, tableBytes float64, tableShards int) *hostBudget {
	hm := cluster.HostMemory(chip)
	if hm.GiB <= 0 {
		return nil
	}
	pos := func(n int) int { return max(n, 1) }
	perEngine := pos(par.TP) * pos(par.PP) * pos(par.PCP)
	ranks := perEngine * pos(par.DP)
	onNode := min(max(gpusPerNode, 1), ranks)
	b := &hostBudget{NodeGiB: hm.GiB, Source: hm.Source}
	var tier int64
	for _, t := range tiers {
		if t.Device == cpuTierDevice {
			tier += t.Bytes
		}
	}
	const gib = float64(1 << 30)
	b.TierGiB = float64(tier) * float64(onNode) / float64(perEngine) / gib
	if tableBytes > 0 {
		shards := max(tableShards, 1)
		b.TablesGiB = tableBytes * float64(min(shards, onNode)) / float64(shards) / gib
	}
	return b
}

// HostFigure is one node of the pool's host memory as the engine plans it (SUB-14): the node's
// stated memory and whose figure it is, the CPU KV tier one node holds, and the host-resident
// Engram tables one node holds. Where the pool's tier is an external store's, the store reports
// the node's host memory it holds (kvstore.Plugin.HostBytes), and a node's total counts the
// store's figure in place of TierGiB.
type HostFigure struct {
	NodeGiB            float64
	Source             scenario.PackagingSource
	TierGiB, TablesGiB float64
}

// HostFigure is the pool's per-node host memory figure, false where no source states the node's
// memory (then nothing is checked).
func (m *Model) HostFigure() (HostFigure, bool) {
	if m.host == nil {
		return HostFigure{}, false
	}
	return HostFigure{NodeGiB: m.host.NodeGiB, Source: m.host.Source, TierGiB: m.host.TierGiB, TablesGiB: m.host.TablesGiB}, true
}

// checkHostBudget refuses a pool whose CPU tier and host-resident tables do not fit the node's
// host memory, naming each figure and the two ways to settle it. vLLM would fail to pin the memory
// at launch; BLIS would otherwise simulate a tier larger than the node. It returns the pool's
// figure, nil where the node's memory is not stated.
//
// A pool that runs external KV stores (kv_stores) keeps its cpu_dram tier in the stores, which
// report its host memory per node; the pool's check then leaves the tier out, and the run checks
// each node's total once the stores are built (the store's figure counted once, SUB-14).
func checkHostBudget(in latencykernel.Inputs, k *latencykernel.Kernel, gpusPerNode int) (*hostBudget, error) {
	var tiers []deployment.Tier
	if o := in.Deployment.PoolOffload(in.PoolIndex); o != nil {
		tiers = o.Tiers
	}
	tableBytes, shards := k.HostResidentTables()
	pool := in.Deployment.Pools[in.PoolIndex]
	b := hostBudgetOf(in.Scenario.Cluster, in.Chip, pool.Parallel, tiers, gpusPerNode, tableBytes, shards)
	if b == nil {
		return nil, nil
	}
	used, tier := b.UsedGiB(), b.TierGiB
	if stores, _ := in.Deployment.PoolKVStores(in.PoolIndex); len(stores) > 0 {
		used, tier = b.TablesGiB, 0
	}
	if used <= b.NodeGiB {
		return b, nil
	}
	return nil, fmt.Errorf("%s pool: a node's host memory is %.0f GiB (%s), but the pool keeps %.1f GiB there: %.1f GiB of CPU KV tier "+
		"and %.1f GiB of host-resident Engram tables. Shrink the cpu_dram tier, or state host_memory_gib in the cluster if the "+
		"node has more (a chip entry states it only where the product fixes it)",
		pool.Role, b.NodeGiB, b.Source, used, tier, b.TablesGiB)
}
