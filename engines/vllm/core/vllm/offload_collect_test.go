package vllm

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// loadBack runs request b's load of a's offloaded prompt (TestOffloadHitLoadsBackWithoutRecomputing's
// setup) with a decode request ccc keeping every step busy, steps of 10 us. landAfter places the
// load's end that long after the schedule that started it. It returns the step that started the
// load and the step that first computed b's new tokens.
func loadBack(t *testing.T, landAfter engine.Time, busy bool) (loadStep, computeStep int) {
	t.Helper()
	e := mustEngine(t, cpuTier+tightGPU)
	a := req("a", 96, 2)
	if err := e.Add(a, 0); err != nil {
		t.Fatal(err)
	}
	_, _, now := runOne(t, e, 5000)
	if err := e.Add(req("xx", 140, 2), now); err != nil {
		t.Fatal(err)
	}
	_, _, now = runOne(t, e, 10)
	if busy {
		// A request of tokens no other shares (req derives a prompt from the ID's length), which
		// prefills and is decoding before b arrives.
		if err := e.Add(req("ccc", 16, 400), now); err != nil {
			t.Fatal(err)
		}
		for i := 0; i < 3; i++ {
			batch, err := e.Schedule(now)
			if err != nil {
				t.Fatal(err)
			}
			for _, tr := range batch.TransfersStarted {
				if err := e.TransferDone(tr.ID, true, now); err != nil {
					t.Fatal(err)
				}
			}
			if batch.Empty() {
				t.Fatalf("ccc's step %d ran nothing", i)
			}
			now += 10
			if _, err := e.Complete(batch.ID, engine.Outcome{}, now); err != nil {
				t.Fatal(err)
			}
		}
	}
	b := req("b", 0, 3)
	b.Prompt = append(append([]int32(nil), a.Prompt...), 7, 8, 9, 10)
	if err := e.Add(b, now); err != nil {
		t.Fatal(err)
	}
	loadStep, computeStep = -1, -1
	var landing engine.Time = -1
	var loadID engine.TransferID
	for step := 0; step < 200 && computeStep < 0; step++ {
		if landing >= 0 && landing <= now {
			if err := e.TransferDone(loadID, true, landing); err != nil {
				t.Fatal(err)
			}
			landing = -1
		}
		batch, err := e.Schedule(now)
		if err != nil {
			t.Fatal(err)
		}
		for _, tr := range batch.TransfersStarted {
			switch {
			case tr.Kind == engine.TransferLoad && tr.Request == "b":
				loadStep, loadID, landing = step, tr.ID, now+landAfter
			default:
				if err := e.TransferDone(tr.ID, true, now); err != nil {
					t.Fatal(err)
				}
			}
		}
		for _, sc := range batch.Reqs {
			if sc.ID == "b" && sc.Tokens > 0 {
				computeStep = step
			}
		}
		if batch.Empty() {
			// An idle engine sleeps until the next event: here, the load's end.
			if landing >= 0 {
				now = max(now+1, landing)
			} else {
				now++
			}
			continue
		}
		end := now + 10
		if landing >= 0 && landing < end {
			// The load ends during this step: the simulator reports it then.
			if err := e.TransferDone(loadID, true, landing); err != nil {
				t.Fatal(err)
			}
			landing = -1
		}
		now = end
		if _, err := e.Complete(batch.ID, engine.Outcome{}, now); err != nil {
			t.Fatal(err)
		}
	}
	if loadStep < 0 || computeStep < 0 {
		t.Fatalf("load started at step %d, b computed at step %d: the load-back did not run", loadStep, computeStep)
	}
	return loadStep, computeStep
}

// A load that ends during a step is not in that step's output: vLLM's worker collects finished
// transfers when it leaves the connector's context, right after launching the step's forward
// (_get_kv_connector_output@v0.30.0), so the next step reports it and the request computes in the
// step after that. With a step of 10 us and the load ending 5 us into the step after the one that
// started it, b computes three steps after the load started, not two.
func TestOffloadLoadEndingMidStepIsReportedByTheNextStep(t *testing.T) {
	load, compute := loadBack(t, 15, true)
	if compute-load != 3 {
		t.Fatalf("load started at step %d, b computed at step %d: want 3 steps later (seen by the step after the one it ended in)", load, compute)
	}
	// Ending exactly as a step is scheduled, the load is that step's to report.
	load, compute = loadBack(t, 10, true)
	if compute-load != 2 {
		t.Fatalf("load ending at a schedule: started at step %d, computed at %d, want 2 steps later", load, compute)
	}
}

// With nothing else running, the engine's empty steps collect too (kv_connector_no_forward): a load
// that ends while the engine is idle is reported by the schedule that follows, and the request
// computes, rather than the engine waiting on a report no step will make.
func TestOffloadLoadEndingWhileIdleIsCollectedByTheNextSchedule(t *testing.T) {
	load, compute := loadBack(t, 37, false)
	if compute <= load || compute-load > 4 {
		t.Fatalf("idle engine: load started at step %d, b computed at step %d", load, compute)
	}
}
