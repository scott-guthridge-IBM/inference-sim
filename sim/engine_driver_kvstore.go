package sim

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// External KV stores (blis-substrate contracts/engine/kvstore). An engine that reaches a store
// begins each load and store job through the store's handle, and reports the job as a transfer
// in a batch's TransfersStarted, as it reports any offload copy. The store, not the cost model,
// decides when the job ends: the driver neither prices such a transfer from its Move nor queues
// it behind the tier's other copies (the store models its own concurrency), and the host reports
// it done when the store completes it (StoreJobDone).

// SetStoreJobs installs the host's test for the jobs the engine began through its store's
// handle: a transfer it reports true for is the store's to time.
func (d *EngineDriver) SetStoreJobs(owns func(engine.TransferID) bool) { d.storeJobs = owns }

// StoreJobDone reports at now that the store ended the job the engine reports as transfer id,
// successfully or not, and steps the engine, since a finished load can run a request and a
// finished store can free blocks.
func (d *EngineDriver) StoreJobDone(id engine.TransferID, ok bool, now int64) {
	defer d.drainPeer(now)
	if err := d.eng.TransferDone(id, ok, now); err != nil {
		panic(fmt.Sprintf("engine driver: TransferDone(%d, %t) of a KV store job: %v", id, ok, err))
	}
	d.kick(now)
}
