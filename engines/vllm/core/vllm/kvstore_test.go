// Original to blis-vllm.

package vllm

import (
	"errors"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/kvstore"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/units"
)

// testStore is the plugin these tests register: a spec a real deployment would name in
// kv_connector_extra_config, which vLLM would import from spec_module_path.
var testStore = kvstore.Registration{Name: "test-store", SpecName: "TestStoreSpec", SpecModulePath: "test_pkg.store",
	New: func(kvstore.Config) (kvstore.Plugin, error) { return nil, errors.New("not built in these tests") }}

func init() { kvstore.Register(testStore) }

// storeTier is an OffloadingConnector whose spec the test plugin stands for, beside the tight GPU
// cache of the CPU-tier tests.
const storeTier = "kv_offload: {connector: OffloadingConnector, spec: TestStoreSpec, spec_module_path: test_pkg.store, " +
	"cpu_bytes: 819200, bytes_per_block: 4096}\n" + tightGPU

// fakeStore is a store as the engine reaches it (kvstore.Handle): it holds the keys of the stores
// it completed, answers a key's scripted results before that, declines the keys decline names, and
// fails the loads failLoads says. The test's driver completes its jobs (complete), as the
// simulator would when the store returns CompleteJob.
type fakeStore struct {
	t         *testing.T
	held      map[kvstore.Key]bool
	script    map[kvstore.Key][]kvstore.LookupResult
	decline   func(job kvstore.Job, i int) bool
	failLoads bool
	jobs      map[engine.TransferID]fakeJob
	events    []kvstore.StoreEvent
	// log is every call, in order, for the determinism check.
	log     []string
	lookups map[kvstore.Key]int
	loaded  map[engine.TransferID]kvstore.Job
	// lookupCost, storeCost and endCost are what each Lookup, BeginStore and ScheduleEnd holds the
	// scheduler.
	lookupCost, storeCost, endCost kvstore.SchedulerCost
}

type fakeJob struct {
	load bool
	job  kvstore.Job
	keys []kvstore.Key // accepted
}

func newFakeStore(t *testing.T) *fakeStore {
	return &fakeStore{t: t, held: map[kvstore.Key]bool{}, script: map[kvstore.Key][]kvstore.LookupResult{},
		jobs: map[engine.TransferID]fakeJob{}, lookups: map[kvstore.Key]int{}, loaded: map[engine.TransferID]kvstore.Job{}}
}

func (f *fakeStore) Lookup(req kvstore.ReqContext, keys []kvstore.Key, now kvstore.Time) ([]kvstore.LookupResult, kvstore.SchedulerCost) {
	out := make([]kvstore.LookupResult, len(keys))
	for i, k := range keys {
		f.lookups[k]++
		switch {
		case len(f.script[k]) > 0:
			out[i] = f.script[k][0]
			f.script[k] = f.script[k][1:]
		case f.held[k]:
			out[i] = kvstore.Hit
		}
	}
	f.log = append(f.log, "lookup "+req.ID+" "+fmtResults(out))
	return out, f.lookupCost
}

func fmtResults(rs []kvstore.LookupResult) string {
	var s []string
	for _, r := range rs {
		s = append(s, r.String())
	}
	return strings.Join(s, ",")
}

func (f *fakeStore) BeginLoad(job kvstore.Job, now kvstore.Time) {
	if job.ID != 0 {
		f.t.Errorf("the engine set job ID %d, which is the simulator's", job.ID)
	}
	job.ID = kvstore.JobID(job.Transfer) // the simulator's numbering, here the transfer's
	if err := job.Validate(); err != nil {
		f.t.Errorf("BeginLoad: %v", err)
	}
	for _, k := range job.Keys {
		if !f.held[k] {
			f.t.Errorf("BeginLoad of transfer %d names a key the store does not hold", job.Transfer)
		}
	}
	f.jobs[job.Transfer] = fakeJob{load: true, job: job, keys: job.Keys}
	f.loaded[job.Transfer] = job
	f.log = append(f.log, "load "+job.Request.ID)
}

func (f *fakeStore) BeginStore(job kvstore.Job, now kvstore.Time) ([]kvstore.Key, kvstore.SchedulerCost) {
	if job.ID != 0 {
		f.t.Errorf("the engine set job ID %d, which is the simulator's", job.ID)
	}
	job.ID = kvstore.JobID(job.Transfer)
	if err := job.Validate(); err != nil {
		f.t.Errorf("BeginStore: %v", err)
	}
	var acc []kvstore.Key
	for i, k := range job.Keys {
		if f.decline == nil || !f.decline(job, i) {
			acc = append(acc, k)
		}
	}
	if len(acc) > 0 {
		f.jobs[job.Transfer] = fakeJob{job: job, keys: acc}
	}
	f.log = append(f.log, "store "+job.Request.ID)
	return acc, f.storeCost
}

func (f *fakeStore) Touch(req kvstore.ReqContext, keys []kvstore.Key, now kvstore.Time) {
	f.log = append(f.log, "touch "+req.ID)
}

func (f *fakeStore) RequestFinished(req kvstore.ReqContext, now kvstore.Time) {
	f.log = append(f.log, "finished "+req.ID)
}

func (f *fakeStore) ScheduleEnd(now kvstore.Time) kvstore.SchedulerCost {
	f.log = append(f.log, "end")
	return f.endCost
}

func (f *fakeStore) TakeEvents() []kvstore.StoreEvent {
	ev := f.events
	f.events = nil
	return ev
}

// complete ends a job, as the simulator does at the store's CompleteJob: a store's accepted keys
// become held, with their events.
func (f *fakeStore) complete(id engine.TransferID) bool {
	j := f.jobs[id]
	delete(f.jobs, id)
	if j.load {
		return !f.failLoads
	}
	for _, k := range j.keys {
		f.held[k] = true
		f.events = append(f.events, kvstore.StoreEvent{Key: k, Tier: "test-dram"})
	}
	return true
}

var _ kvstore.Handle = (*fakeStore)(nil)

// storeEngine is an engine of the test plugin's spec with the fake store given to it.
func storeEngine(t *testing.T, extra string) (*Engine, *fakeStore) {
	t.Helper()
	e := mustEngine(t, extra)
	f := newFakeStore(t)
	if err := e.UseStore(testStore, f); err != nil {
		t.Fatal(err)
	}
	return e, f
}

// storeRun is what a run through the engine showed: every batch, every result and the transfers
// started.
type storeRun struct {
	batches []engine.Batch
	results []engine.Result
	started []engine.Transfer
}

// drive runs the engine until it has nothing left to do: each transfer it starts is the store's
// job, which the store completes one microsecond later, and every transfer's Move is one the plan
// accepts.
func drive(t *testing.T, e *Engine, f *fakeStore, now engine.Time, run *storeRun) engine.Time {
	t.Helper()
	type due struct {
		at engine.Time
		id engine.TransferID
	}
	var pending []due
	p := e.Plan()
	for steps := 0; steps < 10000; steps++ {
		for len(pending) > 0 && pending[0].at <= now {
			id := pending[0].id
			pending = pending[1:]
			if _, ok := f.jobs[id]; !ok {
				t.Fatalf("transfer %d is not a job the store was given", id)
			}
			if err := e.TransferDone(id, f.complete(id), now); err != nil {
				t.Fatal(err)
			}
		}
		b, err := e.Schedule(now)
		if err != nil {
			t.Fatal(err)
		}
		run.batches = append(run.batches, b)
		for _, tr := range b.TransfersStarted {
			if err := p.CheckTransfer(tr.Move); err != nil {
				t.Errorf("transfer %+v: the plan refuses its move: %v", tr, err)
			}
			if tr.Tier != testStore.Name {
				t.Errorf("transfer %+v names tier %q, want the plugin's %q", tr, tr.Tier, testStore.Name)
			}
			run.started = append(run.started, tr)
			pending = append(pending, due{now + 1, tr.ID})
		}
		if b.Empty() {
			if !e.s.HasUnfinished() && len(pending) == 0 && !e.off.conn.HasPendingPushWork() {
				return now
			}
			now += 1000
			if len(pending) > 0 {
				now = min(now, pending[0].at)
			}
			continue
		}
		now += e.StepTime(b)
		res, err := e.Complete(b.ID, engine.Outcome{}, now)
		if err != nil {
			t.Fatal(err)
		}
		run.results = append(run.results, res)
	}
	t.Fatal("no progress")
	return now
}

// hitScenario stores a's prompt, pushes it out of the GPU's prefix cache with another request, and
// sends b, whose prompt is a's and four tokens more.
func hitScenario(t *testing.T, e *Engine, f *fakeStore) (run storeRun, a, b engine.Request) {
	t.Helper()
	a = req("a", 96, 2)
	if err := e.Add(a, 0); err != nil {
		t.Fatal(err)
	}
	now := drive(t, e, f, 0, &run)
	if err := e.Add(req("xx", 140, 2), now); err != nil {
		t.Fatal(err)
	}
	now = drive(t, e, f, now, &run)
	b = req("b", 0, 3)
	b.Prompt = append(append([]int32(nil), a.Prompt...), 7, 8, 9, 10)
	if err := e.Add(b, now); err != nil {
		t.Fatal(err)
	}
	drive(t, e, f, now, &run)
	return run, a, b
}

// computedOf is a request's (computed, tokens) in each batch that ran more than one of its tokens.
func computedOf(run storeRun, id string) []int {
	var out []int
	for _, b := range run.batches {
		for _, sc := range b.Reqs {
			if sc.ID == id && sc.Tokens > 1 {
				out = append(out, sc.Computed, sc.Tokens)
			}
		}
	}
	return out
}

func transfersOf(run storeRun, id string, kind engine.TransferKind) []engine.Transfer {
	var out []engine.Transfer
	for _, tr := range run.started {
		if tr.Request == id && tr.Kind == kind {
			out = append(out, tr)
		}
	}
	return out
}

// An engine whose spec a registered plugin stands for builds it, and reaches the store through the
// Handle UseStore gave it: a's prompt is stored there (each store a job begun under its transfer's
// ID, with the keys' payload), and b, which finds the prefix in the store, loads it (a job under
// the load transfer's ID) and computes only the rest.
func TestARegisteredSpecReachesTheStore(t *testing.T) {
	e, f := storeEngine(t, storeTier)
	var begun []kvstore.Job
	f.decline = func(job kvstore.Job, _ int) bool {
		if len(begun) == 0 || begun[len(begun)-1].Transfer != job.Transfer {
			begun = append(begun, job)
		}
		return false
	}
	run, _, _ := hitScenario(t, e, f)
	stores := transfersOf(run, "a", engine.TransferStore)
	if len(stores) == 0 {
		t.Fatalf("a's prompt was not stored: transfers %+v", run.started)
	}
	byID := map[engine.TransferID]kvstore.Job{}
	for _, j := range begun {
		byID[j.Transfer] = j
	}
	for _, tr := range stores {
		j, ok := byID[tr.ID]
		if !ok {
			t.Fatalf("store transfer %d was begun at the store under no job of its ID (jobs %+v)", tr.ID, begun)
		}
		if j.Request.ID != "a" || len(j.Keys) != tr.Blocks || j.Bytes != int64(len(j.Keys))*4096 {
			t.Errorf("store job %+v for transfer %+v: want a's request, one key a block, 4096 bytes a key", j, tr)
		}
	}
	// The GPU may still hold the prompt's first blocks (a local hit); the store supplies the rest.
	loads := transfersOf(run, "b", engine.TransferLoad)
	if len(loads) != 1 || loads[0].Tokens == 0 || loads[0].Tokens%16 != 0 {
		t.Fatalf("b's loads %+v, want one of a's offloaded prompt blocks", loads)
	}
	if j := f.loaded[loads[0].ID]; j.Request.ID != "b" || len(j.Keys) != loads[0].Blocks || j.Bytes != int64(len(j.Keys))*4096 {
		t.Errorf("load job %+v for transfer %+v: want b's job under the transfer's ID, one key a block", j, loads[0])
	}
	if got := computedOf(run, "b"); !slices.Equal(got, []int{96, 4}) {
		t.Fatalf("b's prefill ran (computed, tokens) %v, want (96, 4): the store's prefix not recomputed", got)
	}
	if !slices.Contains(f.log, "load b") || !slices.Contains(f.log, "finished a") || !slices.Contains(f.log, "finished b") {
		t.Errorf("the store saw %v, want b's load and both requests' ends", f.log)
	}
}

// A key the store declines is not stored: the job moves only the keys it accepted, and a later
// request whose first key past its local hit is the declined one finds nothing to load. (b's GPU
// hit is a's first two blocks, so the third is declined.)
func TestAStoreDeclinesAKey(t *testing.T) {
	e, f := storeEngine(t, storeTier)
	var declined kvstore.Key
	f.decline = func(job kvstore.Job, i int) bool {
		if declined == "" && job.Request.ID == "a" {
			declined = job.Keys[2]
		}
		return job.Keys[i] == declined
	}
	run, _, _ := hitScenario(t, e, f)
	offered, moved := 0, 0
	for _, tr := range transfersOf(run, "a", engine.TransferStore) {
		moved += tr.Blocks
	}
	for _, l := range f.log {
		if l == "store a" {
			offered++
		}
	}
	if offered == 0 || moved != 96/16-1 || f.held[declined] {
		t.Fatalf("a's stores moved %d blocks over %d jobs, want its six prompt blocks less the declined one", moved, offered)
	}
	if loads := transfersOf(run, "b", engine.TransferLoad); len(loads) != 0 {
		t.Fatalf("b loaded %+v, though the store declined the first key past its local hit", loads)
	}
	if got := computedOf(run, "b"); len(got) == 0 || got[0] != 32 {
		t.Fatalf("b's prefill ran (computed, tokens) %v, want it to compute its prompt past its 32-token local hit", got)
	}
}

// A key the store answers HitPending, or Retry, for defers the request, which asks again at a
// later step and loads the prefix once the store answers Hit.
func TestAPendingOrRetriedKeyDefersTheLoad(t *testing.T) {
	for _, r := range []kvstore.LookupResult{kvstore.HitPending, kvstore.Retry} {
		t.Run(r.String(), func(t *testing.T) {
			a := req("a", 96, 2)
			first := thirdKey(t, a)
			e2, f2 := storeEngine(t, storeTier)
			var r2 storeRun
			if err := e2.Add(a, 0); err != nil {
				t.Fatal(err)
			}
			now := drive(t, e2, f2, 0, &r2)
			if err := e2.Add(req("xx", 140, 2), now); err != nil {
				t.Fatal(err)
			}
			now = drive(t, e2, f2, now, &r2)
			b := req("b", 0, 3)
			b.Prompt = append(append([]int32(nil), a.Prompt...), 7, 8, 9, 10)
			f2.script[first] = []kvstore.LookupResult{r, r}
			before := f2.lookups[first]
			if err := e2.Add(b, now); err != nil {
				t.Fatal(err)
			}
			drive(t, e2, f2, now, &r2)
			if n := f2.lookups[first] - before; n < 3 {
				t.Errorf("the key was looked up %d times for b, want at least three: two %v, then the hit", n, r)
			}
			if loads := transfersOf(r2, "b", engine.TransferLoad); len(loads) != 1 || loads[0].Tokens == 0 {
				t.Fatalf("b's loads %+v, want one of the prompt's blocks once the store answers hit", loads)
			}
			if got := computedOf(r2, "b"); !slices.Equal(got, []int{96, 4}) {
				t.Fatalf("b's prefill ran (computed, tokens) %v, want (96, 4)", got)
			}
		})
	}
}

// thirdKey is the offload key of a request's third chunk on a store engine, the first past b's
// two-block local hit in hitScenario: the third key of a's first store job.
func thirdKey(t *testing.T, a engine.Request) kvstore.Key {
	t.Helper()
	probe, f := storeEngine(t, storeTier)
	var key kvstore.Key
	f.decline = func(job kvstore.Job, i int) bool {
		if key == "" {
			key = job.Keys[2]
		}
		return false
	}
	if err := probe.Add(a, 0); err != nil {
		t.Fatal(err)
	}
	drive(t, probe, f, 0, &storeRun{})
	if key == "" {
		t.Fatal("a was never stored")
	}
	return key
}

// A load the store fails is a failed receive: under the default kv_load_failure_policy, fail, the
// request finishes as an error, and the engine goes on.
func TestAFailedStoreLoadFailsTheRequest(t *testing.T) {
	e, f := storeEngine(t, storeTier)
	f.failLoads = true
	run, _, _ := hitScenario(t, e, f)
	if loads := transfersOf(run, "b", engine.TransferLoad); len(loads) != 1 {
		t.Fatalf("b's loads %+v, want the one the store fails", loads)
	}
	var fins []engine.Finished
	for _, b := range run.batches {
		fins = append(fins, b.Finished...)
	}
	for _, r := range run.results {
		fins = append(fins, r.Finished...)
	}
	var reason engine.FinishReason
	found := false
	for _, fin := range fins {
		if fin.ID == "b" {
			reason, found = fin.Reason, true
		}
	}
	if !found || reason != engine.FinishError {
		t.Fatalf("b finished %v (finishes %+v), want an error finish for its failed load", reason, fins)
	}
	if e.s.HasUnfinished() || e.off.conn.HasPendingPushWork() {
		t.Fatal("the engine kept work after the failed load")
	}
}

// The keys the store reports stored are KV events on the store's tier, one per GPU block with the
// block's hash, parent and tokens, the same blocks the device cache published; a removal is the
// blocks' hashes on that tier.
func TestStoreEventsAreKVEventsOnItsTier(t *testing.T) {
	e, f := storeEngine(t, storeTier)
	e.EnableKVEvents()
	a := req("a", 96, 2)
	if err := e.Add(a, 0); err != nil {
		t.Fatal(err)
	}
	var run storeRun
	now := drive(t, e, f, 0, &run)
	device, tier := map[string]engine.KVEvent{}, []engine.KVEvent{}
	collect := func() {
		for _, r := range run.results {
			for _, ev := range r.KVEvents {
				switch {
				case ev.Tier == "" && !ev.Removed:
					device[ev.Hash] = ev
				case ev.Tier != "":
					tier = append(tier, ev)
				}
			}
		}
	}
	collect()
	if len(tier) != 6 {
		t.Fatalf("store events %+v, want a's six prompt blocks", tier)
	}
	for _, ev := range tier {
		d, ok := device[ev.Hash]
		if ev.Tier != "test-dram" || ev.Removed || !ok || ev.Parent != d.Parent || !slices.Equal(ev.Tokens, d.Tokens) ||
			ev.GroupIdx == nil || *ev.GroupIdx != 0 {
			t.Errorf("store event %+v, want a stored block of tier test-dram as the device cache published it (%+v)", ev, d)
		}
		if err := ev.Validate(); err != nil {
			t.Error(err)
		}
	}
	// The store evicts a's first key.
	var k kvstore.Key
	for key := range f.held {
		if k == "" || key < k {
			k = key
		}
	}
	f.events = append(f.events, kvstore.StoreEvent{Key: k, Removed: true, Tier: "test-dram"})
	run = storeRun{}
	if err := e.Add(req("zz", 20, 2), now); err != nil {
		t.Fatal(err)
	}
	drive(t, e, f, now, &run)
	tier = nil
	collect()
	removed := 0
	for _, ev := range tier {
		if ev.Removed {
			removed++
			if ev.Tier != "test-dram" || ev.Tokens != nil || ev.Parent != "" {
				t.Errorf("removal %+v, want the block's hash alone on tier test-dram", ev)
			}
		}
	}
	if removed != 1 {
		t.Fatalf("store events %+v, want one removal", tier)
	}
}

// Two runs of the same inputs give the same batches, results and store calls.
func TestStoreRunsAreDeterministic(t *testing.T) {
	var runs [2]storeRun
	var logs [2][]string
	for i := range runs {
		e, f := storeEngine(t, storeTier)
		e.EnableKVEvents()
		f.decline = func(job kvstore.Job, i int) bool { return i == 2 }
		runs[i], _, _ = hitScenario(t, e, f)
		logs[i] = f.log
	}
	if !reflect.DeepEqual(runs[0], runs[1]) || !slices.Equal(logs[0], logs[1]) {
		t.Fatal("two identical runs differ")
	}
}

// An engine whose configuration names a store's spec and was given no store refuses to schedule;
// UseStore refuses another plugin, a second store and an engine that names no store's spec.
func TestAStoreSpecNeedsItsStore(t *testing.T) {
	e := mustEngine(t, storeTier)
	if err := e.Add(req("a", 20, 2), 0); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Schedule(0); !errors.Is(err, kvstore.ErrNoStore) {
		t.Fatalf("Schedule without a store: %v, want kvstore.ErrNoStore", err)
	}
	other := testStore
	other.Name = "other"
	if err := e.UseStore(other, newFakeStore(t)); err == nil {
		t.Error("UseStore took another plugin's registration")
	}
	if err := e.UseStore(testStore, nil); err == nil {
		t.Error("UseStore took no handle")
	}
	if err := e.UseStore(testStore, newFakeStore(t)); err != nil {
		t.Fatal(err)
	}
	if err := e.UseStore(testStore, newFakeStore(t)); err == nil {
		t.Error("UseStore took a second store")
	}
	if _, err := e.Schedule(0); err != nil {
		t.Fatalf("Schedule with a store: %v", err)
	}
	cpu := mustEngine(t, cpuTier)
	if err := cpu.UseStore(testStore, newFakeStore(t)); err == nil {
		t.Error("UseStore took a store on an engine whose spec is the CPU tier's")
	}
	if _, err := cpu.StoreLayout(); err == nil {
		t.Error("StoreLayout of an engine that names no store")
	}
}

// The layout the store is told: one key a chunk of blocks_per_chunk GPU blocks, each block's bytes
// on a rank, a block's tokens and the world size; and the plan's tier for the store is host memory
// the node shares, sized as the deployment's tier.
func TestStoreLayoutAndPlanTier(t *testing.T) {
	for _, c := range []struct {
		extra string
		want  kvstore.KVLayout
	}{
		{storeTier, kvstore.KVLayout{KeyBytes: 4096, BlocksPerKey: 1, TokensPerBlock: 16, Ranks: 1}},
		{"kv_offload: {connector: OffloadingConnector, spec: TestStoreSpec, spec_module_path: test_pkg.store, cpu_bytes: 3276800, " +
			"bytes_per_block: 4096, block_size: 32, workers: 4}\n", kvstore.KVLayout{KeyBytes: 8192, BlocksPerKey: 2, TokensPerBlock: 16, Ranks: 4}},
	} {
		e := mustEngine(t, c.extra)
		got, err := e.StoreLayout()
		if err != nil || got != c.want {
			t.Errorf("%s: layout %+v (%v), want %+v", c.extra, got, err, c.want)
		}
		if reg, ok := e.StoreRegistration(); !ok || reg.Name != testStore.Name {
			t.Errorf("%s: registration %+v, want the test plugin's", c.extra, reg)
		}
	}
	p := mustEngine(t, storeTier).Plan()
	want := []plan.KVTier{{Device: "cpu_dram", Bytes: units.Rank(units.Bytes(819200)), Shared: true}}
	if !reflect.DeepEqual(p.Tiers, want) {
		t.Errorf("plan tiers %+v, want %+v", p.Tiers, want)
	}
}

// A spec no plugin stands for stays code BLIS does not have: the registered spec under another
// module path is the case closest to the registered one.
func TestAStoreSpecOfAnotherModuleIsNotVisible(t *testing.T) {
	_, err := build(t, "kv_offload: {connector: OffloadingConnector, spec: TestStoreSpec, spec_module_path: other_pkg.store, "+
		"cpu_bytes: 819200, bytes_per_block: 4096}\n")()
	var nv *CodeNotVisibleError
	if !errors.As(err, &nv) || nv.Setting != "kv_offload.spec_name" || nv.Value != "TestStoreSpec" {
		t.Fatalf("built with %v, want refused as code_not_visible by kv_offload.spec_name", err)
	}
	// A data-parallel group is not given a store.
	if _, err := build(t, storeTier+"data_parallel_size: 2\nplacement: {hardware: h100, fabric: ib-400g, data: 2, nodes: 2, "+
		"ranks_per_node: 1, node_racks: [0, 1]}\n")(); err == nil || !strings.Contains(err.Error(), "data parallelism") {
		t.Fatalf("a data-parallel group with a store spec: %v, want refused", err)
	}
}

// A store whose calls hold the scheduler makes each step that made them that much longer, as
// scheduler time before the forward pass: a batch's StepTime is the kernel's price plus the cost of
// the Lookup and BeginStore calls its schedule made, and those made at Add since the last schedule.
// A store that charges nothing prices every step as before, and the cost changes no decision.
func TestAStoresSchedulerCostLengthensTheStep(t *testing.T) {
	const lookup, store = 7, 1000
	run := func(lc, sc kvstore.SchedulerCost) (steps []engine.Duration, want []engine.Duration, batches []engine.Batch) {
		e, f := storeEngine(t, storeTier)
		f.lookupCost, f.storeCost = lc, sc
		mark := 0
		now := engine.Time(0)
		var pending []engine.TransferID
		add := func(r engine.Request) {
			if err := e.Add(r, now); err != nil {
				t.Fatal(err)
			}
		}
		a := req("a", 96, 2)
		b := req("b", 0, 3)
		b.Prompt = append(append([]int32(nil), a.Prompt...), 7, 8, 9, 10)
		queue := []engine.Request{a, req("xx", 140, 2), b}
		for n := 0; n < 10000; n++ {
			if !e.s.HasUnfinished() && len(pending) == 0 && !e.off.conn.HasPendingPushWork() {
				if len(queue) == 0 {
					return
				}
				add(queue[0])
				queue = queue[1:]
			}
			for _, id := range pending {
				if err := e.TransferDone(id, f.complete(id), now); err != nil {
					t.Fatal(err)
				}
			}
			pending = nil
			bt, err := e.Schedule(now)
			if err != nil {
				t.Fatal(err)
			}
			batches = append(batches, bt)
			for _, tr := range bt.TransfersStarted {
				pending = append(pending, tr.ID)
			}
			if bt.Empty() {
				// An empty schedule's calls hold the scheduler, and charge no later batch.
				mark = len(f.log)
				if w, held := e.NextWake(now); held && e.heldUntil > now {
					now = w
				} else {
					now += 1000
				}
				continue
			}
			var w engine.Duration = 100
			for _, l := range f.log[mark:] {
				switch {
				case strings.HasPrefix(l, "lookup "):
					w += lc
				case strings.HasPrefix(l, "store "):
					w += sc
				}
			}
			mark = len(f.log)
			d := e.StepTime(bt)
			steps, want = append(steps, d), append(want, w)
			if st := e.StageTimes(bt); len(st) != 1 || st[0] != d {
				t.Errorf("batch %d: stages %v, want the one stage of %d", bt.ID, st, d)
			}
			now += d
			if _, err := e.Complete(bt.ID, engine.Outcome{}, now); err != nil {
				t.Fatal(err)
			}
		}
		t.Fatal("no progress")
		return
	}
	free, _, freeBatches := run(0, 0)
	for i, d := range free {
		if d != 100 {
			t.Fatalf("batch %d: a free store's step is %d, want the kernel's 100", i, d)
		}
	}
	charged, want, chargedBatches := run(lookup, store)
	if !slices.Equal(charged, want) {
		t.Fatalf("steps %v, want %v: the kernel's 100 plus the calls' costs", charged, want)
	}
	if slices.Equal(charged, free) {
		t.Fatal("the charging store's costs reached no step")
	}
	if !reflect.DeepEqual(freeBatches, chargedBatches) {
		t.Error("a charging store changed what the engine scheduled")
	}
}

// Under pipeline parallelism the store's cost is the first stage's: the scheduler waits on the store
// before the batch enters the pipeline, and the stages still sum to StepTime.
func TestAStoresSchedulerCostIsTheFirstStages(t *testing.T) {
	s := spec(t, "kv_offload: {connector: OffloadingConnector, spec: TestStoreSpec, spec_module_path: test_pkg.store, "+
		"cpu_bytes: 1638400, bytes_per_block: 4096, workers: 2}\n"+tightGPU+"async_scheduling: true\nuse_v2_model_runner: true\npipeline_parallel_size: 2\n")
	eng, err := Factory{Pricer: func(engine.Spec) (Pricer, error) { return stagedPricer{2}, nil }}.New(s)
	if err != nil {
		t.Fatal(err)
	}
	e := eng.(*Engine)
	f := newFakeStore(t)
	f.lookupCost = 500
	if err := e.UseStore(testStore, f); err != nil {
		t.Fatal(err)
	}
	if err := e.Add(req("a", 40, 2), 0); err != nil {
		t.Fatal(err)
	}
	b, err := e.Schedule(0)
	if err != nil || b.Empty() {
		t.Fatalf("schedule %+v, %v", b, err)
	}
	calls := 0
	for _, l := range f.log {
		if strings.HasPrefix(l, "lookup ") {
			calls++
		}
	}
	cost := engine.Duration(500 * calls)
	if cost == 0 {
		t.Fatal("a's admission looked up no key")
	}
	plain := stagedPricer{2}.StageTimes(b)
	st := e.StageTimes(b)
	if len(st) != 2 || st[0] != plain[0]+cost || st[1] != plain[1] || st[0]+st[1] != e.StepTime(b) {
		t.Fatalf("stages %v (kernel %v), want the cost %d on the first, summing to StepTime %d", st, plain, cost, e.StepTime(b))
	}
}

// A schedule that runs nothing holds the scheduler for its store calls' cost from its instant: no
// schedule before now plus the cost asks the store anything, NextWake is that instant, the next
// lookup happens exactly then, and the cost is charged to no later batch.
func TestAnEmptyScheduleHoldsTheSchedulerForItsStoreCost(t *testing.T) {
	const c = 300
	e, f := storeEngine(t, storeTier)
	var run storeRun
	a := req("a", 96, 2)
	if err := e.Add(a, 0); err != nil {
		t.Fatal(err)
	}
	now := drive(t, e, f, 0, &run)
	if err := e.Add(req("xx", 140, 2), now); err != nil {
		t.Fatal(err)
	}
	now = drive(t, e, f, now, &run)
	// b's first key past its local hit answers HitPending once, so b's first schedule runs nothing.
	key := thirdKey(t, a)
	f.script[key] = []kvstore.LookupResult{kvstore.HitPending}
	f.lookupCost = c
	b := req("b", 0, 3)
	b.Prompt = append(append([]int32(nil), a.Prompt...), 7, 8, 9, 10)
	if err := e.Add(b, now); err != nil {
		t.Fatal(err)
	}
	countLookups := func() int {
		n := 0
		for _, l := range f.log {
			if strings.HasPrefix(l, "lookup ") {
				n++
			}
		}
		return n
	}
	before := countLookups()
	bt, err := e.Schedule(now)
	if err != nil || !bt.Empty() {
		t.Fatalf("b's first schedule %+v (%v), want it deferred", bt, err)
	}
	calls := countLookups() - before
	if calls == 0 {
		t.Fatal("the schedule asked the store nothing")
	}
	end := now + engine.Duration(calls*c)
	if w, ok := e.NextWake(now); !ok || w != end {
		t.Fatalf("NextWake %d, %v, want the hold's end %d", w, ok, end)
	}
	if bt, err := e.Schedule(end - 1); err != nil || !bt.Empty() || countLookups() != before+calls {
		t.Fatalf("a schedule inside the hold: %+v (%v), %d lookups, want empty and none", bt, err, countLookups()-before-calls)
	}
	if w, ok := e.NextWake(end - 1); !ok || w != end {
		t.Fatalf("NextWake inside the hold %d, %v, want %d", w, ok, end)
	}
	f.lookupCost = 0
	bt, err = e.Schedule(end)
	if err != nil || countLookups() == before+calls {
		t.Fatalf("the schedule at the hold's end asked the store nothing (%v)", err)
	}
	if len(bt.TransfersStarted) != 1 || bt.TransfersStarted[0].Kind != engine.TransferLoad {
		t.Fatalf("the schedule at the hold's end started %+v, want b's load", bt.TransfersStarted)
	}
	id := bt.TransfersStarted[0].ID
	if err := e.TransferDone(id, f.complete(id), end+1); err != nil {
		t.Fatal(err)
	}
	for at := end + 1; ; at += 1000 {
		bt, err := e.Schedule(at)
		if err != nil {
			t.Fatal(err)
		}
		if !bt.Empty() {
			if d := e.StepTime(bt); d != 100 {
				t.Errorf("b's batch after the hold steps %d, want the kernel's 100: the hold's cost is not carried", d)
			}
			break
		}
		if at > end+10000 {
			t.Fatal("b never ran")
		}
	}
}

// countCalls is how many of log's calls begin with prefix.
func countCalls(log []string, prefix string) int {
	n := 0
	for _, l := range log {
		if strings.HasPrefix(l, prefix) {
			n++
		}
	}
	return n
}

// Each schedule that runs the scheduler tells the store once that it ended, as the last store
// call of the schedule (on_schedule_end); its cost is the step's, beside the lookups', so StepTime
// is the kernel's price plus both.
func TestScheduleEndOncePerStepAndItsCostIsTheSteps(t *testing.T) {
	const lookup, end = 7, 40
	e, f := storeEngine(t, storeTier)
	f.lookupCost, f.endCost = lookup, end
	if err := e.Add(req("a", 96, 3), 0); err != nil {
		t.Fatal(err)
	}
	now, steps := engine.Time(0), 0
	for e.s.HasUnfinished() {
		mark := len(f.log)
		b, err := e.Schedule(now)
		if err != nil {
			t.Fatal(err)
		}
		calls := f.log[mark:]
		if n := countCalls(calls, "end"); n != 1 || calls[len(calls)-1] != "end" {
			t.Fatalf("schedule at %d: store calls %v, want one ScheduleEnd, last", now, calls)
		}
		if b.Empty() {
			t.Fatalf("schedule at %d ran nothing", now)
		}
		want := engine.Duration(100 + lookup*countCalls(calls, "lookup ") + end)
		if d := e.StepTime(b); d != want {
			t.Errorf("batch %d steps %d, want the kernel's 100 plus its lookups' and ScheduleEnd's costs, %d", b.ID, d, want)
		}
		now += e.StepTime(b)
		if _, err := e.Complete(b.ID, engine.Outcome{}, now); err != nil {
			t.Fatal(err)
		}
		steps++
	}
	if steps < 2 {
		t.Fatalf("a ran in %d steps, want its prefill and decodes", steps)
	}
}

// A schedule that runs nothing, whose only store cost is its ScheduleEnd's, holds the scheduler for
// that cost (holdStore): NextWake is now plus the cost, and a schedule inside the hold asks the store
// nothing.
func TestAnEmptyScheduleHoldsTheSchedulerForItsScheduleEnd(t *testing.T) {
	const c = 250
	e, f := storeEngine(t, storeTier)
	var run storeRun
	a := req("a", 96, 2)
	if err := e.Add(a, 0); err != nil {
		t.Fatal(err)
	}
	now := drive(t, e, f, 0, &run)
	if err := e.Add(req("xx", 140, 2), now); err != nil {
		t.Fatal(err)
	}
	now = drive(t, e, f, now, &run)
	// b's first key past its local hit answers HitPending once, so b's first schedule runs nothing.
	f.script[thirdKey(t, a)] = []kvstore.LookupResult{kvstore.HitPending}
	f.endCost = c
	b := req("b", 0, 3)
	b.Prompt = append(append([]int32(nil), a.Prompt...), 7, 8, 9, 10)
	if err := e.Add(b, now); err != nil {
		t.Fatal(err)
	}
	mark := len(f.log)
	bt, err := e.Schedule(now)
	if err != nil || !bt.Empty() {
		t.Fatalf("b's first schedule %+v (%v), want it deferred", bt, err)
	}
	if n := countCalls(f.log[mark:], "end"); n != 1 {
		t.Fatalf("the deferred schedule called ScheduleEnd %d times, want once", n)
	}
	if w, ok := e.NextWake(now); !ok || w != now+c {
		t.Fatalf("NextWake %d, %v, want the hold's end %d", w, ok, now+c)
	}
	mark = len(f.log)
	if bt, err := e.Schedule(now + c - 1); err != nil || !bt.Empty() || len(f.log) != mark {
		t.Fatalf("a schedule inside the hold: %+v (%v), store calls %v, want empty and none", bt, err, f.log[mark:])
	}
}
