package cluster

import (
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/enginetest"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/kvstore"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/units"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/internal/testutil"
)

// The KV store host, driven through the cluster with a scripted store and an engine that reaches
// it: a request the engine must load first is held until its load job completes, and a request
// the engine stores after it finishes begins a store job.

// hostRate is the test site's host link rate: 1 GB/s, so a megabyte takes 1048.576 us alone.
const hostRate = 1 << 30

// jobScript is what the scripted store does with a job, keyed by the job's first key (the
// request's ID): a device phase of deviceUs, then a flow of flowBytes over the engine's GPU's
// host link (and extra links), then a completion with ok. never leaves the job parked forever.
type jobScript struct {
	deviceUs  int64
	flowBytes int64
	extra     []kernel.LinkUse
	ok        bool
	never     bool
	// decline makes BeginStore accept no key.
	decline bool
	// atScheduleEnd holds the job until the engine's next ScheduleEnd, whose actions complete it
	// (as a connector sends its work at the step's end).
	atScheduleEnd bool
}

type pendingJob struct {
	id  kvstore.JobID
	due int64
	sc  jobScript
	gpu int
}

// scriptStore is one node's store.
type scriptStore struct {
	// wakeAt and hasWakeAt are the store's last NextWake answer, kept by scriptPlugin.
	wakeAt    kvstore.Time
	hasWakeAt bool
	site      kvstore.Site
	script    map[kvstore.Key]jobScript
	gpuOf     map[kvstore.EngineRef]int
	pending   []pendingJob
	flows     map[kvstore.FlowID]pendingJob
	nextFlow  kvstore.FlowID
	// delays is how many Touch calls each push every pending job delayUs later.
	delays  int
	delayUs int64
	// wakeNow makes NextWake answer now itself, which the contract forbids.
	wakeNow bool
	// periodUs, when set, makes the store ask to be woken at every multiple of it for ever, as a
	// store's background work does (a disk evictor that wakes on a period while its disk is full).
	periodUs int64
	// timers are instants the store asks to be woken at, each once: a timer due now and not yet
	// run is answered as now (NextWake). peer and armPeerUs make the store's first Touch arm a
	// timer armPeerUs later in peer, another store of the plugin, as a requester arms its
	// responder.
	timers    []int64
	peer      *scriptStore
	armPeerUs int64
	// atEnd are the jobs held for the next ScheduleEnd; scheduleEnds counts its calls.
	atEnd        []pendingJob
	scheduleEnds int

	log       *[]string
	wakes     []int64
	spurious  []int64
	jobIDs    []kvstore.JobID
	completed int
}

func (s *scriptStore) note(format string, args ...any) {
	*s.log = append(*s.log, fmt.Sprintf(format, args...))
}

// lookupCost and storeCost are the scheduler time a Lookup and a BeginStore hold.
const (
	lookupCost = 3 // us
	storeCost  = 5 // us
)

func (s *scriptStore) Lookup(e kvstore.EngineRef, _ kvstore.ReqContext, keys []kvstore.Key, now kvstore.Time) ([]kvstore.LookupResult, kvstore.SchedulerCost) {
	out := make([]kvstore.LookupResult, len(keys))
	for i := range out {
		out[i] = kvstore.Hit
	}
	return out, lookupCost
}

func (s *scriptStore) begin(e kvstore.EngineRef, job kvstore.Job, now kvstore.Time) []kvstore.Action {
	s.jobIDs = append(s.jobIDs, job.ID)
	sc := s.script[job.Keys[0]]
	s.note("%d begin %s job %d (%s)", now, e, job.ID, job.Keys[0])
	p := pendingJob{id: job.ID, sc: sc, gpu: s.gpuOf[e]}
	switch {
	case sc.never:
		return nil
	case sc.atScheduleEnd:
		s.atEnd = append(s.atEnd, p)
		return nil
	case sc.deviceUs > 0:
		p.due = int64(now) + sc.deviceUs
		s.pending = append(s.pending, p)
		return nil
	}
	return s.afterDevice(p)
}

func (s *scriptStore) afterDevice(p pendingJob) []kvstore.Action {
	if p.sc.flowBytes > 0 {
		s.nextFlow++
		s.flows[s.nextFlow] = p
		links := append([]kernel.LinkUse{s.site.Host[p.gpu]}, p.sc.extra...)
		return []kvstore.Action{kvstore.StartFlow{Flow: s.nextFlow, Demand: kernel.TransferDemand{Bytes: p.sc.flowBytes, Links: links}}}
	}
	s.completed++
	return []kvstore.Action{kvstore.CompleteJob{Job: p.id, OK: p.sc.ok}}
}

func (s *scriptStore) BeginLoad(e kvstore.EngineRef, job kvstore.Job, now kvstore.Time) []kvstore.Action {
	return s.begin(e, job, now)
}

func (s *scriptStore) BeginStore(e kvstore.EngineRef, job kvstore.Job, now kvstore.Time) ([]kvstore.Key, kvstore.SchedulerCost, []kvstore.Action) {
	if s.script[job.Keys[0]].decline {
		s.note("%d decline %s job %d", now, e, job.ID)
		return nil, storeCost, nil
	}
	return job.Keys, storeCost, s.begin(e, job, now)
}

func (s *scriptStore) Touch(_ kvstore.EngineRef, _ kvstore.ReqContext, _ []kvstore.Key, now kvstore.Time) []kvstore.Action {
	if s.peer != nil {
		at := int64(now) + s.armPeerUs
		s.note("%d arm the peer at %d", now, at)
		s.peer.timers = append(s.peer.timers, at)
		s.peer = nil
	}
	if s.delays > 0 && len(s.pending) > 0 {
		s.delays--
		for i := range s.pending {
			s.pending[i].due += s.delayUs
		}
		s.note("%d delay pending jobs by %d", now, s.delayUs)
	}
	return nil
}

func (s *scriptStore) RequestFinished(kvstore.EngineRef, kvstore.ReqContext, kvstore.Time) []kvstore.Action {
	return nil
}

// scheduleEndCost is the scheduler time a ScheduleEnd holds.
const scheduleEndCost = 2 // us

// ScheduleEnd completes the jobs held for it (atScheduleEnd), as their actions.
func (s *scriptStore) ScheduleEnd(_ kvstore.EngineRef, now kvstore.Time) (kvstore.SchedulerCost, []kvstore.Action) {
	s.scheduleEnds++
	var out []kvstore.Action
	for _, p := range s.atEnd {
		s.note("%d schedule end sends job %d", now, p.id)
		out = append(out, s.afterDevice(p)...)
	}
	s.atEnd = nil
	return scheduleEndCost, out
}

func (s *scriptStore) FlowLanded(f kvstore.FlowID, now kvstore.Time) []kvstore.Action {
	p, ok := s.flows[f]
	if !ok {
		panic(fmt.Sprintf("scriptStore: flow %d landed twice or was never started", f))
	}
	delete(s.flows, f)
	s.note("%d flow %d landed", now, f)
	s.completed++
	return []kvstore.Action{kvstore.CompleteJob{Job: p.id, OK: p.sc.ok}}
}

func (s *scriptStore) NextWake(now kvstore.Time) (kvstore.Time, bool) {
	if s.wakeNow && len(s.pending) > 0 {
		return now, true
	}
	var at int64
	for _, p := range s.pending {
		if p.due > int64(now) && (at == 0 || p.due < at) {
			at = p.due
		}
	}
	for _, w := range s.timers {
		if at == 0 || w < at {
			at = w
		}
	}
	if s.periodUs > 0 {
		if next := (int64(now)/s.periodUs + 1) * s.periodUs; at == 0 || next < at {
			at = next
		}
	}
	return kvstore.Time(at), at != 0
}

func (s *scriptStore) Wake(now kvstore.Time) []kvstore.Action {
	s.wakes = append(s.wakes, int64(now))
	fired := false
	timers := s.timers[:0]
	for _, w := range s.timers {
		if w <= int64(now) {
			s.note("%d timer due at %d", now, w)
			fired = true
			continue
		}
		timers = append(timers, w)
	}
	s.timers = timers
	var out []kvstore.Action
	kept := s.pending[:0]
	for _, p := range s.pending {
		if p.due <= int64(now) {
			s.note("%d device phase of job %d done", now, p.id)
			out = append(out, s.afterDevice(p)...)
			continue
		}
		kept = append(kept, p)
	}
	s.pending = kept
	if len(out) == 0 && !fired {
		s.spurious = append(s.spurious, int64(now))
	}
	return out
}

func (s *scriptStore) TakeEvents(kvstore.EngineRef) []kvstore.StoreEvent { return nil }

func (s *scriptStore) Metrics(now kvstore.Time) engine.Metrics {
	return engine.Metrics{At: now, Families: []engine.Family{{Name: "jobs_completed", Kind: engine.Counter,
		Samples: []engine.Sample{{Value: float64(s.completed)}}}}}
}

// scriptPlugin runs one scriptStore on each site.
type scriptPlugin struct {
	stores []*scriptStore
	byNode map[int]*scriptStore
	cfg    kvstore.Config
}

func (p *scriptPlugin) Attach(e kvstore.EngineRef, at kvstore.EngineSite, _ kvstore.KVLayout) (kvstore.Store, error) {
	s, ok := p.byNode[at.Node.Node]
	if !ok {
		return nil, fmt.Errorf("no store on node %d", at.Node.Node)
	}
	s.gpuOf[e] = at.GPUs[0]
	return s, nil
}

func (p *scriptPlugin) Stores() []kvstore.Store {
	out := make([]kvstore.Store, len(p.stores))
	for i, s := range p.stores {
		out[i] = s
	}
	return out
}

// HostBytes: the scripted stores hold no host memory.
func (p *scriptPlugin) HostBytes(plan.Endpoint) int64 { return 0 }

// Manifest states the scripted plugin's identity; the test stores model no real store.
func (p *scriptPlugin) Manifest() kvstore.Manifest {
	return kvstore.Manifest{Module: "example.com/scripted", Version: "v0.0.0", Commit: "test",
		Store: kvstore.StoreRelease{Name: "scripted", Release: "test", Commit: "test"}}
}

// NextWake is the earliest of the stores' next wakes (contract: Plugin.NextWake). Each store's
// answer is kept, since a store reports only work due after the instant it is asked at.
func (p *scriptPlugin) NextWake(now kvstore.Time) (kvstore.Time, bool) {
	var best kvstore.Time
	found := false
	for _, s := range p.stores {
		at, ok := s.NextWake(now)
		s.wakeAt, s.hasWakeAt = at, ok
		if ok && (!found || at < best) {
			best, found = at, true
		}
	}
	return best, found
}

// Wake wakes every store whose last answered wake is due at now, in store order.
func (p *scriptPlugin) Wake(now kvstore.Time) []kvstore.StoreActions {
	var out []kvstore.StoreActions
	for _, s := range p.stores {
		if s.hasWakeAt && s.wakeAt <= now {
			s.hasWakeAt = false
			out = append(out, kvstore.StoreActions{Store: s, Actions: s.Wake(now)})
		}
	}
	return out
}

func scriptRegistration(script map[kvstore.Key]jobScript, log *[]string, built **scriptPlugin, tune func(*scriptStore)) kvstore.Registration {
	return kvstore.Registration{Name: "scripted", SpecName: "ScriptedSpec", New: func(cfg kvstore.Config) (kvstore.Plugin, error) {
		p := &scriptPlugin{byNode: map[int]*scriptStore{}, cfg: cfg}
		for _, site := range cfg.Sites {
			s := &scriptStore{site: site, script: script, gpuOf: map[kvstore.EngineRef]int{}, flows: map[kvstore.FlowID]pendingJob{}, log: log}
			if tune != nil {
				tune(s)
			}
			p.stores = append(p.stores, s)
			p.byNode[site.Node.Node] = s
		}
		*built = p
		return p, nil
	}}
}

// storeTier is the engine's label of the store's tier, and storeDevice its catalog device in the
// plan; the environment refuses to price a move to or from it, since the store times its jobs.
const (
	storeTier   = "store"
	storeDevice = "store_dram"
)

// storeEngine is a FIFO that reaches an external store: a request in loads is held until its load
// job completes, a request in stores begins a store job when it finishes, and a request in copies
// starts an ordinary CPU-tier store when it first runs. It touches its running requests each
// schedule.
type storeEngine struct {
	*enginetest.FIFO
	h                     kvstore.Handle
	loads, stores, copies map[string]bool

	held       map[string]engine.Request
	toLoad     []string
	toStore    []string
	nextXfer   engine.TransferID
	mine       map[engine.TransferID]string
	done       map[string]transferResult
	copied     map[string]bool
	usedStores int
	// cost is the scheduler time the store's answers held this engine's scheduler, and endCost
	// the part its ScheduleEnd calls held.
	cost, endCost kvstore.SchedulerCost
}

func (e *storeEngine) StoreLayout() (kvstore.KVLayout, error) {
	return kvstore.KVLayout{KeyBytes: 1 << 20, BlocksPerKey: 1, TokensPerBlock: 16, Ranks: 1}, nil
}

type transferResult struct {
	at int64
	ok bool
}

func (e *storeEngine) UseStore(_ kvstore.Registration, h kvstore.Handle) error {
	e.h = h
	e.usedStores++
	return nil
}

func (e *storeEngine) Add(r engine.Request, now engine.Time) error {
	if e.loads[r.ID] {
		e.held[r.ID] = r
		e.toLoad = append(e.toLoad, r.ID)
		return nil
	}
	return e.FIFO.Add(r, now)
}

func (e *storeEngine) transfer(id, kind string) engine.Transfer {
	e.nextXfer++
	e.mine[e.nextXfer] = kind + " " + id
	k, mk, tier, dev := engine.TransferLoad, plan.TransferFromTier, storeTier, storeDevice
	switch kind {
	case "store":
		k, mk = engine.TransferStore, plan.TransferToTier
	case "copy":
		k, mk, tier, dev = engine.TransferStore, plan.TransferToTier, "cpu", "cpu_dram"
	}
	return engine.Transfer{ID: e.nextXfer, Request: id, Kind: k, Tier: tier, Tokens: 16, Blocks: 1,
		Move: plan.Transfer{Tokens: units.Tokens(16), Kind: mk, Tier: dev}}
}

func (e *storeEngine) Schedule(now engine.Time) (engine.Batch, error) {
	b, err := e.FIFO.Schedule(now)
	if err != nil {
		return b, err
	}
	for _, s := range b.Reqs {
		e.h.Touch(kvstore.ReqContext{ID: s.ID}, []kvstore.Key{kvstore.Key(s.ID)}, now)
		if e.copies[s.ID] && !e.copied[s.ID] {
			e.copied[s.ID] = true
			b.TransfersStarted = append(b.TransfersStarted, e.transfer(s.ID, "copy"))
		}
	}
	for _, id := range e.toLoad {
		t := e.transfer(id, "load")
		_, c := e.h.Lookup(kvstore.ReqContext{ID: id}, []kvstore.Key{kvstore.Key(id)}, now)
		e.cost += c
		e.h.BeginLoad(kvstore.Job{Transfer: t.ID, Request: kvstore.ReqContext{ID: id}, Keys: []kvstore.Key{kvstore.Key(id)}, Bytes: 1 << 20}, now)
		b.TransfersStarted = append(b.TransfersStarted, t)
	}
	for _, id := range e.toStore {
		t := e.transfer(id, "store")
		accepted, c := e.h.BeginStore(kvstore.Job{Transfer: t.ID, Request: kvstore.ReqContext{ID: id}, Keys: []kvstore.Key{kvstore.Key(id)}, Bytes: 1 << 20}, now)
		e.cost += c
		if len(accepted) == 0 {
			// Declined whole: the job is complete, and no transfer reports it.
			delete(e.mine, t.ID)
			e.done["store "+id] = transferResult{at: int64(now), ok: true}
			continue
		}
		b.TransfersStarted = append(b.TransfersStarted, t)
	}
	e.toLoad, e.toStore = nil, nil
	e.endCost += e.h.ScheduleEnd(now)
	return b, nil
}

func (e *storeEngine) Complete(id engine.BatchID, o engine.Outcome, now engine.Time) (engine.Result, error) {
	res, err := e.FIFO.Complete(id, o, now)
	for _, f := range res.Finished {
		if e.stores[f.ID] {
			e.toStore = append(e.toStore, f.ID)
		}
		e.h.RequestFinished(kvstore.ReqContext{ID: f.ID}, now)
	}
	return res, err
}

func (e *storeEngine) TransferDone(id engine.TransferID, ok bool, now engine.Time) error {
	what, mine := e.mine[id]
	if !mine {
		return e.FIFO.TransferDone(id, ok, now)
	}
	delete(e.mine, id)
	e.done[what] = transferResult{at: int64(now), ok: ok}
	if kind, req, _ := strings.Cut(what, " "); kind == "load" {
		r := e.held[req]
		delete(e.held, req)
		return e.FIFO.Add(r, now)
	}
	return nil
}

var _ kvstore.Engine = (*storeEngine)(nil)

// storeRun is one cluster run's outcome.
type storeRun struct {
	plugin  *scriptPlugin
	engines []*storeEngine
	log     []string
	err     error
	cs      *ClusterSimulator
	priced  []string
}

type storeRunSpec struct {
	instances             int
	script                map[kvstore.Key]jobScript
	loads, stores, copies []string
	// copyLink and copyB are the ordinary CPU-tier copy's demand: its link and bytes.
	copyLink kernel.LinkUse
	copyB    int64
	tune     func(*scriptStore)
	reqs     []*sim.Request
	// ref, when set, is the ID every engine is attached under, in place of its instance's.
	ref string
	// sites is the plugin's sites (one store each), one when unset: site i is node i, and the
	// engines all run on node 0.
	sites int
	// gateway, when set, is the cluster's gateway in place of the default.
	gateway Gateway
}

func setOf(ids []string) map[string]bool {
	m := map[string]bool{}
	for _, id := range ids {
		m[id] = true
	}
	return m
}

// runStores runs spec: every instance on node 0, instance i on GPU i, one site with two GPUs.
func runStores(t *testing.T, spec storeRunSpec) storeRun {
	t.Helper()
	var out storeRun
	host := NewKVStoreHost(1 << 40)
	reg := scriptRegistration(spec.script, &out.log, &out.plugin, spec.tune)
	var sites []kvstore.Site
	for n := range max(spec.sites, 1) {
		sites = append(sites, kvstore.Site{Node: plan.Endpoint{Node: n}, Host: []kernel.LinkUse{
			{Link: kernel.LinkID(fmt.Sprintf("host/node/%d/gpu/0", n)), BytesPerSecond: hostRate},
			{Link: kernel.LinkID(fmt.Sprintf("host/node/%d/gpu/1", n)), BytesPerSecond: hostRate}}})
	}
	pi, err := host.AddPlugin(reg, kvstore.Config{Sites: sites, Seed: 7})
	if err != nil {
		t.Fatal(err)
	}
	cfg := newTestDeploymentConfig(spec.instances)
	cfg.KVStores = host
	cfg.NewEngine = func(index int, _ sim.InstanceConfig) (*sim.EngineDriver, error) {
		fifo, err := enginetest.NewFIFO(enginetest.FIFOConfig{MaxRunning: 4, TokenBudget: 64, InFlight: 1, StepBaseUs: 10})
		if err != nil {
			return nil, err
		}
		eng := &storeEngine{FIFO: fifo, loads: setOf(spec.loads), stores: setOf(spec.stores), copies: setOf(spec.copies),
			held: map[string]engine.Request{}, mine: map[engine.TransferID]string{}, done: map[string]transferResult{},
			copied: map[string]bool{}, nextXfer: 1000}
		out.engines = append(out.engines, eng)
		ref := fmt.Sprintf("instance_%d", index)
		if spec.ref != "" {
			ref = spec.ref
		}
		h, err := host.Attach(pi, ref, kvstore.EngineSite{Node: plan.Endpoint{}, GPUs: []int{index}},
			kvstore.KVLayout{KeyBytes: 1 << 20, BlocksPerKey: 1, TokensPerBlock: 16, Ranks: 1})
		if err != nil {
			return nil, err
		}
		if err := eng.UseStore(reg, h); err != nil {
			return nil, err
		}
		environment := testutil.PullEnv{BlockTokens: 16, Tier: func(m plan.Transfer) kernel.TransferDemand {
			out.priced = append(out.priced, m.Tier)
			return kernel.TransferDemand{Bytes: spec.copyB, Links: []kernel.LinkUse{spec.copyLink}}
		}}
		return sim.NewEngineDriver(eng, sim.EngineDriverConfig{Horizon: 1 << 40, Environment: environment}), nil
	}
	out.cs = newTestCluster(cfg, NewSliceRequestSource(spec.reqs), nil)
	if spec.gateway != nil {
		out.cs.SetGateway(spec.gateway)
	}
	out.err = out.cs.Run()
	return out
}

// Plan is storeEngine's plan: the CPU tier and the store's, so the driver would accept a move to
// either.
func (e *storeEngine) Plan() plan.PoolPlan {
	return plan.PoolPlan{Hardware: "fake-chip", Layout: plan.Layout{Tensor: 1, RanksPerNode: 1, Nodes: 1},
		Tiers: []plan.KVTier{{Device: "cpu_dram"}, {Device: storeDevice}}}
}

func req(id string, at int64, out int) *sim.Request {
	return &sim.Request{ID: id, ArrivalTime: at, InputTokens: make([]sim.TokenID, 16), OutputTokens: make([]sim.TokenID, out),
		State: sim.StateQueued}
}

func completedAt(t *testing.T, r storeRun, id string) int64 {
	t.Helper()
	at, ok := r.cs.AggregatedMetrics().RequestCompletionTimes[id]
	if !ok {
		t.Fatalf("request %s did not complete; log:\n%s", id, strings.Join(r.log, "\n"))
	}
	return int64(at)
}

// A load with a device phase, then a flow, then a completion: the request waits for all three,
// the job's transfer is never priced from its Move, and the store is woken exactly when its device
// phase ends.
func TestKVStore_LoadDevicePhaseThenFlowThenComplete(t *testing.T) {
	r := runStores(t, storeRunSpec{instances: 1, loads: []string{"a"}, reqs: []*sim.Request{req("a", 0, 1)},
		script: map[kvstore.Key]jobScript{"a": {deviceUs: 300, flowBytes: 1 << 20, ok: true}}})
	if r.err != nil {
		t.Fatal(r.err)
	}
	s := r.plugin.stores[0]
	if !reflect.DeepEqual(s.wakes, []int64{300}) || len(s.spurious) > 0 {
		t.Errorf("store woken at %v (spurious %v), want once at 300, when the device phase ends", s.wakes, s.spurious)
	}
	got := r.engines[0].done["load a"]
	// The flow starts at 300 and moves 1 MiB at 1 GiB/s alone: 976.5625 us, rounded up.
	if want := int64(300 + 977); got.at != want || !got.ok {
		t.Errorf("load done at %d (ok %t), want %d ok; log:\n%s", got.at, got.ok, want, strings.Join(r.log, "\n"))
	}
	if done := completedAt(t, r, "a"); done < got.at {
		t.Errorf("request a completed at %d, before its load at %d", done, got.at)
	}
	if c := r.engines[0].cost; c != lookupCost {
		t.Errorf("the engine was told its scheduler was held %v, want the Lookup's %v", c, lookupCost)
	}
	for _, tier := range r.priced {
		if tier == storeDevice {
			t.Errorf("a store job was priced from its Move")
		}
	}
	if len(r.cs.KVStores().Plugins()) != 1 || r.cs.KVStores().Plugins()[0] != "scripted" {
		t.Errorf("plugins %v, want [scripted]", r.cs.KVStores().Plugins())
	}
	m := r.cs.KVStores().Metrics(r.cs.Clock())
	if len(m) != 1 || m[0].Key != "scripted/0" || m[0].Metrics.Families[0].Samples[0].Value != 1 {
		t.Errorf("store metrics %+v, want scripted/0 with one job completed", m)
	}
}

// A store job begun after a request finishes: its flow lands and the engine is told.
func TestKVStore_StoreAfterFinish(t *testing.T) {
	r := runStores(t, storeRunSpec{instances: 1, stores: []string{"a"}, reqs: []*sim.Request{req("a", 0, 2)},
		script: map[kvstore.Key]jobScript{"a": {flowBytes: 1 << 19, ok: true}}})
	if r.err != nil {
		t.Fatal(r.err)
	}
	done := completedAt(t, r, "a")
	got, ok := r.engines[0].done["store a"]
	if !ok || !got.ok || got.at <= done {
		t.Errorf("store of a: %+v (reported %t), want ok after a finished at %d", got, ok, done)
	}
	if c := r.engines[0].cost; c != storeCost {
		t.Errorf("the engine was told its scheduler was held %v, want BeginStore's %v", c, storeCost)
	}
}

// A store whose background work asks to be woken for ever (a disk evictor's period) does not keep
// the run alive once no engine has a job outstanding at it: its wakes are daemon events, which run
// while there is other work and end with it. While a job is outstanding they are not, so a job
// whose device phase is the only work left still completes.
func TestKVStore_BackgroundWakesDoNotKeepTheRunAlive(t *testing.T) {
	r := runStores(t, storeRunSpec{instances: 1, stores: []string{"a"}, loads: []string{"a"}, reqs: []*sim.Request{req("a", 0, 2)},
		script: map[kvstore.Key]jobScript{"a": {deviceUs: 40_000, flowBytes: 1 << 19, ok: true}},
		tune:   func(s *scriptStore) { s.periodUs = 5_000 }})
	if r.err != nil {
		t.Fatal(r.err)
	}
	done := completedAt(t, r, "a")
	s := r.plugin.stores[0]
	if s.completed == 0 {
		t.Fatal("the job did not complete")
	}
	var after int
	for _, w := range s.wakes {
		if w > done {
			after++
		}
	}
	// The store's last job (the store of a, begun after a finished) may still hold the run a little;
	// past that, the period's wakes must stop with the run rather than run on for ever.
	if after > 50 {
		t.Errorf("the store was woken %d times after the last request finished at %d: its background wakes kept the run alive", after, done)
	}
	if r.cs.daemonQueued < 0 {
		t.Errorf("daemonQueued went negative: %d", r.cs.daemonQueued)
	}
}

// A store job whose store accepts no key is complete when BeginStore returns: it takes no
// CompleteJob, and the host does not hold it in flight, so the run ends cleanly.
func TestKVStore_StoreDeclinedWholeIsNotOutstanding(t *testing.T) {
	r := runStores(t, storeRunSpec{instances: 1, stores: []string{"a"}, reqs: []*sim.Request{req("a", 0, 2)},
		script: map[kvstore.Key]jobScript{"a": {decline: true}}})
	if r.err != nil {
		t.Fatalf("a declined store left the run in error: %v", r.err)
	}
	if s := r.plugin.stores[0]; len(s.jobIDs) != 0 || s.completed != 0 {
		t.Errorf("the declined job was begun %v / completed %d times", s.jobIDs, s.completed)
	}
	if _, ok := r.engines[0].done["store a"]; !ok {
		t.Error("the engine did not see its declined store end")
	}
}

// A failed job reaches the engine as a failed transfer, and the request still runs (the engine's
// choice: it recomputes).
func TestKVStore_FailedJob(t *testing.T) {
	r := runStores(t, storeRunSpec{instances: 1, loads: []string{"a"}, reqs: []*sim.Request{req("a", 0, 1)},
		script: map[kvstore.Key]jobScript{"a": {deviceUs: 50, ok: false}}})
	if r.err != nil {
		t.Fatal(r.err)
	}
	if got := r.engines[0].done["load a"]; got.ok || got.at != 50 {
		t.Errorf("failed load reported %+v, want not ok at 50", got)
	}
	completedAt(t, r, "a")
}

// Two engines on one node share its store, and each numbers its transfers alike: the host gives
// the store a job ID of its own for each, and each engine is told of its own job.
func TestKVStore_TwoEnginesShareOneStore(t *testing.T) {
	r := runStores(t, storeRunSpec{instances: 2, loads: []string{"a", "b"},
		reqs:   []*sim.Request{req("a", 0, 1), req("b", 0, 1)},
		script: map[kvstore.Key]jobScript{"a": {flowBytes: 1 << 20, ok: true}, "b": {flowBytes: 1 << 20, ok: true}}})
	if r.err != nil {
		t.Fatal(r.err)
	}
	if len(r.plugin.stores) != 1 {
		t.Fatalf("%d stores, want one for the node", len(r.plugin.stores))
	}
	s := r.plugin.stores[0]
	if len(s.jobIDs) != 2 || s.jobIDs[0] == s.jobIDs[1] {
		t.Errorf("the store saw job IDs %v, want two distinct", s.jobIDs)
	}
	var loads []transferResult
	for i, e := range r.engines {
		for what, res := range e.done {
			if !res.ok || !strings.HasPrefix(what, "load ") {
				t.Errorf("engine %d: %s %+v", i, what, res)
			}
			loads = append(loads, res)
		}
		if e.usedStores != 1 {
			t.Errorf("engine %d was given %d stores", i, e.usedStores)
		}
	}
	if len(loads) != 2 {
		t.Fatalf("%d loads reported, want one for each engine; log:\n%s", len(loads), strings.Join(r.log, "\n"))
	}
	// Each engine's GPU has its own host link, so the two flows do not slow each other.
	for _, l := range loads {
		if l.at != 977 {
			t.Errorf("a load on its own GPU's link done at %d, want 977 as alone", l.at)
		}
	}
	completedAt(t, r, "a")
	completedAt(t, r, "b")
}

// A store that moves its device phase later as events arrive (Touch here) supersedes its wake:
// the earlier wake does nothing, and the store is woken only when its work is due.
func TestKVStore_SupersededWakesAreDropped(t *testing.T) {
	spec := storeRunSpec{instances: 1, loads: []string{"b"}, reqs: []*sim.Request{req("a", 0, 40), req("b", 0, 1)},
		script: map[kvstore.Key]jobScript{"b": {deviceUs: 100, ok: true}},
		tune:   func(s *scriptStore) { s.delays, s.delayUs = 3, 25 }}
	r := runStores(t, spec)
	if r.err != nil {
		t.Fatal(r.err)
	}
	s := r.plugin.stores[0]
	if len(s.spurious) > 0 || len(s.wakes) != 1 {
		t.Errorf("store woken at %v (spurious %v), want once, when its delayed work was due; log:\n%s",
			s.wakes, s.spurious, strings.Join(r.log, "\n"))
	}
	if got := r.engines[0].done["load b"]; got.at != 100+3*25 {
		t.Errorf("load done at %d, want %d (three delays of 25 us)", got.at, 100+3*25)
	}
}

// Two runs of one scenario are identical: the store's calls, the engines' transfers and the
// requests' completions.
func TestKVStore_Deterministic(t *testing.T) {
	spec := func() storeRunSpec {
		return storeRunSpec{instances: 2, loads: []string{"a", "c"}, stores: []string{"b"},
			reqs: []*sim.Request{req("a", 0, 3), req("b", 5, 2), req("c", 7, 4)},
			script: map[kvstore.Key]jobScript{"a": {deviceUs: 40, flowBytes: 1 << 18, ok: true},
				"b": {flowBytes: 1 << 19, ok: true}, "c": {deviceUs: 10, ok: true}},
			tune: func(s *scriptStore) { s.delays, s.delayUs = 2, 7 }}
	}
	r1, r2 := runStores(t, spec()), runStores(t, spec())
	if r1.err != nil || r2.err != nil {
		t.Fatal(r1.err, r2.err)
	}
	if !reflect.DeepEqual(r1.log, r2.log) {
		t.Errorf("the store's calls differ between two runs:\n%s\n---\n%s", strings.Join(r1.log, "\n"), strings.Join(r2.log, "\n"))
	}
	m1, m2 := r1.cs.AggregatedMetrics().RequestCompletionTimes, r2.cs.AggregatedMetrics().RequestCompletionTimes
	if !reflect.DeepEqual(m1, m2) || len(m1) != 3 {
		t.Errorf("completions differ: %v vs %v", m1, m2)
	}
	for i := range r1.engines {
		if !reflect.DeepEqual(r1.engines[i].done, r2.engines[i].done) {
			t.Errorf("engine %d transfers differ: %v vs %v", i, r1.engines[i].done, r2.engines[i].done)
		}
	}
}

// A store's flow shares a link with an engine's ordinary CPU-tier copy over it: each takes longer
// than alone, and the link carried both at once.
func TestKVStore_FlowSharesALinkWithATierCopy(t *testing.T) {
	link := kernel.LinkUse{Link: "host/node/0/gpu/0", BytesPerSecond: hostRate}
	run := func(copies, loads []string) storeRun {
		r := runStores(t, storeRunSpec{instances: 1, copies: copies, loads: loads, copyLink: link, copyB: 1 << 20,
			reqs:   []*sim.Request{req("a", 0, 1), req("c", 0, 1)},
			script: map[kvstore.Key]jobScript{"a": {flowBytes: 1 << 20, ok: true}}})
		if r.err != nil {
			t.Fatal(r.err)
		}
		return r
	}
	flowAlone := run(nil, []string{"a"}).engines[0].done["load a"].at
	copyAlone := run([]string{"c"}, nil).engines[0].done["copy c"]
	both := run([]string{"c"}, []string{"a"})
	flow, cp := both.engines[0].done["load a"], both.engines[0].done["copy c"]
	if flow.at <= flowAlone || cp.at <= copyAlone.at {
		t.Errorf("sharing one link: flow done at %d (alone %d), copy at %d (alone %d); want both later",
			flow.at, flowAlone, cp.at, copyAlone.at)
	}
	if peak := both.cs.TierLinkPeakConcurrent()[string(link.Link)]; peak != 2 {
		t.Errorf("the link carried at most %d transfers at once, want the flow and the copy", peak)
	}
}

// A job the store never completes, with no wake and no flow left, would never be called again:
// the run fails, naming the store and the job, rather than end as if the load were still coming.
func TestKVStore_ParkedJobFailsTheRun(t *testing.T) {
	r := runStores(t, storeRunSpec{instances: 1, loads: []string{"a"}, reqs: []*sim.Request{req("a", 0, 1)},
		script: map[kvstore.Key]jobScript{"a": {never: true}}})
	if r.err == nil || !strings.Contains(r.err.Error(), "never completed 1 job(s) (instance_0 transfer 1001)") {
		t.Fatalf("run error %v, want the parked job named", r.err)
	}
	// The closest run that passes: the same job completed.
	if r := runStores(t, storeRunSpec{instances: 1, loads: []string{"a"}, reqs: []*sim.Request{req("a", 0, 1)},
		script: map[kvstore.Key]jobScript{"a": {ok: true}}}); r.err != nil {
		t.Fatal(r.err)
	}
}

// A store that breaks the contract ends the run with an error naming the breach: a link restated
// at a different rate, a completion of a job not in flight, a wake not after now.
func TestKVStore_ContractBreachesFailTheRun(t *testing.T) {
	// A restated link: the flow names the GPU's host link at half its rate while a copy holds it.
	link := kernel.LinkUse{Link: "host/node/0/gpu/0", BytesPerSecond: hostRate}
	r := runStores(t, storeRunSpec{instances: 1, copies: []string{"c"}, loads: []string{"a"}, copyLink: link, copyB: 1 << 20,
		reqs:   []*sim.Request{req("c", 0, 1), req("a", 0, 1)},
		script: map[kvstore.Key]jobScript{"a": {deviceUs: 20, flowBytes: 1, ok: true}},
		tune: func(s *scriptStore) {
			s.site.Host[0].BytesPerSecond = hostRate / 2
		}})
	if r.err == nil || !strings.Contains(r.err.Error(), "already in use") {
		t.Errorf("a restated link: run error %v", r.err)
	}
	// A wake that is not after now.
	r = runStores(t, storeRunSpec{instances: 1, loads: []string{"a"}, reqs: []*sim.Request{req("a", 0, 1)},
		script: map[kvstore.Key]jobScript{"a": {deviceUs: 5, ok: true}},
		tune:   func(s *scriptStore) { s.wakeNow = true }})
	// A plugin may answer now after an engine call (work it made ready runs at this instant), but
	// not after its own wake at now: the second answer at the same instant is the breach.
	if r.err == nil || !strings.Contains(r.err.Error(), "not after its wake at") {
		t.Errorf("a wake that never advances: run error %v", r.err)
	}
	// An engine attached under an ID that is no instance of the cluster.
	r = runStores(t, storeRunSpec{instances: 1, reqs: []*sim.Request{req("a", 0, 1)}, ref: "instance_9"})
	if r.err == nil || !strings.Contains(r.err.Error(), "instance_9 were attached to a KV store under an ID that is no instance") {
		t.Errorf("an unbound handle: run error %v", r.err)
	}
}

// ScheduleEnd reaches the store at the end of each of the engine's schedules: the actions it
// returns are carried out as any other call's (here, the completion of a load held for it), and
// the scheduler time it holds is returned to the engine.
func TestKVStore_ScheduleEndActionsAndCost(t *testing.T) {
	r := runStores(t, storeRunSpec{instances: 1, loads: []string{"a"}, reqs: []*sim.Request{req("a", 0, 1)},
		script: map[kvstore.Key]jobScript{"a": {atScheduleEnd: true, ok: true}}})
	if r.err != nil {
		t.Fatal(r.err)
	}
	s, e := r.plugin.stores[0], r.engines[0]
	if got := e.done["load a"]; !got.ok {
		t.Errorf("the load held for ScheduleEnd: %+v, want done ok; log:\n%s", got, strings.Join(r.log, "\n"))
	}
	completedAt(t, r, "a")
	if s.scheduleEnds == 0 || e.endCost != kvstore.SchedulerCost(s.scheduleEnds)*scheduleEndCost {
		t.Errorf("ScheduleEnd called %d times, the engine told it held %v, want %v each", s.scheduleEnds, e.endCost, scheduleEndCost)
	}
	if e.cost != lookupCost {
		t.Errorf("the other calls held the scheduler %v, want the Lookup's %v", e.cost, lookupCost)
	}
}

// pairOf is a tune that makes the plugin's first store arm a timer armUs after its first Touch
// in its second, as a requester arms its responder.
func pairOf(armUs int64) func(*scriptStore) {
	var first *scriptStore
	return func(s *scriptStore) {
		if first == nil {
			first = s
			return
		}
		first.peer, first.armPeerUs = s, armUs
	}
}

// A call into one store of a plugin may arm work in another (a requester's fetch arms its
// responder): the host asks every store of the plugin NextWake after the call, so the other
// store's wake fires at the instant it armed.
func TestKVStore_ACallArmsAnotherStoreOfThePlugin(t *testing.T) {
	r := runStores(t, storeRunSpec{instances: 1, sites: 2, reqs: []*sim.Request{req("a", 0, 50)}, tune: pairOf(100)})
	if r.err != nil {
		t.Fatal(r.err)
	}
	var armed int64 = -1
	for _, l := range r.log {
		if _, err := fmt.Sscanf(l, "%d arm the peer at %d", new(int64), &armed); err == nil {
			break
		}
	}
	if armed < 0 {
		t.Fatalf("the first store never armed its peer; log:\n%s", strings.Join(r.log, "\n"))
	}
	if done := completedAt(t, r, "a"); done <= armed {
		t.Fatalf("the run ended at %d, before the armed wake at %d: the test proves nothing", done, armed)
	}
	if got := r.plugin.stores[1].wakes; !reflect.DeepEqual(got, []int64{armed}) {
		t.Errorf("the second store was woken at %v, want once at %d, where the first armed it", got, armed)
	}
}

// Two stores of one plugin due at the same instant: waking the first asks the second NextWake,
// which answers that instant itself (its wake has not run yet). That is no breach: both wake at
// it, in store order.
func TestKVStore_StoresWakingAtOneInstant(t *testing.T) {
	r := runStores(t, storeRunSpec{instances: 1, sites: 2, reqs: []*sim.Request{req("a", 0, 50)},
		tune: func(s *scriptStore) { s.timers = []int64{200} }})
	if r.err != nil {
		t.Fatal(r.err)
	}
	if done := completedAt(t, r, "a"); done <= 200 {
		t.Fatalf("the run ended at %d, before the wakes at 200", done)
	}
	for i, s := range r.plugin.stores {
		if !reflect.DeepEqual(s.wakes, []int64{200}) {
			t.Errorf("store %d woken at %v, want once at 200", i, s.wakes)
		}
	}
	want := []string{"200 timer due at 200", "200 timer due at 200"}
	if !reflect.DeepEqual(r.log, want) {
		t.Errorf("log %q, want %q", r.log, want)
	}
}

// addrGateway is the default test gateway naming instance_<i> by the address 10.0.0.<i>:8000, as
// the llm-d gateway names its endpoints (EndpointResolver).
type addrGateway struct{ fakeGateway }

func (g *addrGateway) InstanceAt(addr string) (InstanceID, bool) {
	var i int
	if _, err := fmt.Sscanf(strings.TrimSuffix(addr, ":8000"), "10.0.0.%d", &i); err != nil {
		return "", false
	}
	return InstanceID(fmt.Sprintf("instance_%d", i)), true
}

// Peer resolves the address the gateway names an instance by to the engine attached under that
// instance; an address of no instance, or of one attached to no store, resolves to none, and so
// does every address before the host runs in a cluster or under a gateway that names none.
func TestKVStore_PeerResolvesTheGatewaysAddresses(t *testing.T) {
	r := runStores(t, storeRunSpec{instances: 2, reqs: []*sim.Request{req("a", 0, 1)}, gateway: &addrGateway{}})
	if r.err != nil {
		t.Fatal(r.err)
	}
	h := r.cs.KVStores()
	for addr, want := range map[string]kvstore.EngineRef{"10.0.0.1:8000": "instance_1", "10.0.0.0": "instance_0"} {
		if got, ok := h.Peer(addr); !ok || got != want {
			t.Errorf("Peer(%q) = %q, %t; want %q", addr, got, ok, want)
		}
	}
	for _, addr := range []string{"10.0.0.5:8000", "10.9.9.9:8000"} {
		if got, ok := h.Peer(addr); ok {
			t.Errorf("Peer(%q) = %q; want none (no instance attached to a store there)", addr, got)
		}
	}
	if _, ok := NewKVStoreHost(1).Peer("10.0.0.0:8000"); ok {
		t.Error("a host in no cluster resolved a peer")
	}
	plain := runStores(t, storeRunSpec{instances: 1, reqs: []*sim.Request{req("a", 0, 1)}})
	if _, ok := plain.cs.KVStores().Peer("10.0.0.0:8000"); ok {
		t.Error("a gateway that names no addresses resolved a peer")
	}
}

// hostPlugin reports bytes on each of its sites.
type hostPlugin struct {
	*scriptPlugin
	bytes int64
}

func (p hostPlugin) HostBytes(plan.Endpoint) int64 { return p.bytes }

// The host's per-node figure sums every plugin's report for that node's sites, and refuses a
// negative report.
func TestKVStoreHost_HostBytesSumsPluginsPerNode(t *testing.T) {
	h := NewKVStoreHost(1000)
	add := func(name string, bytes int64, nodes ...int) {
		t.Helper()
		var sites []kvstore.Site
		for _, n := range nodes {
			sites = append(sites, kvstore.Site{Node: plan.Endpoint{Node: n}})
		}
		reg := kvstore.Registration{Name: name, New: func(kvstore.Config) (kvstore.Plugin, error) {
			return hostPlugin{scriptPlugin: &scriptPlugin{}, bytes: bytes}, nil
		}}
		if _, err := h.AddPlugin(reg, kvstore.Config{Sites: sites}); err != nil {
			t.Fatal(err)
		}
	}
	add("a", 8<<30, 0, 1)
	add("b", 2<<30, 1)
	for node, want := range map[int]int64{0: 8 << 30, 1: 10 << 30, 2: 0} {
		if got, err := h.HostBytes(node); err != nil || got != want {
			t.Errorf("node %d: %d (%v), want %d", node, got, err, want)
		}
	}
	add("bad", -1, 2)
	if _, err := h.HostBytes(2); err == nil || !strings.Contains(err.Error(), `"bad"`) {
		t.Errorf("a negative report: %v", err)
	}
}
