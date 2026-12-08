package cluster

import (
	"fmt"
	"sort"
	"strings"

	"github.com/sirupsen/logrus"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/kvstore"
)

// External KV stores (blis-substrate contracts/engine/kvstore): models of a store process that
// serves engines from outside them, such as a cache server one host runs for the engines on it.
// The KVStoreHost hosts a run's stores. It hands each engine a Handle bound to the store serving
// it, forwards the engine's calls with the engine's name and the call's instant, and carries out
// what the store asks for: a StartFlow joins the cluster's link arbiter beside every other flow
// (admitTierFlow), and its landing is reported to the store; a CompleteJob reports the engine's
// transfer done (sim.EngineDriver.StoreJobDone). A store's wakes are cluster events of their own
// class and sender (KVStoreWakeEvent).
//
// Actions are queued as the store returns them and carried out, in order and at the instant of
// the call that returned them, after the cluster event or instance event that made the call
// (drain). Every engine call happens inside one such event, so an action is never carried out
// inside an engine call, and the engine has reported the job's transfer in its batch before the
// job's completion reaches it. After the queue drains, the host asks each plugin it called or
// woke for its next wake, once, and keeps one pending wake per plugin: a plugin's stores may arm
// work in one another (a requester's fetch arms its responder's), so the plugin, not the host,
// finds which of its stores are due.
//
// The host assigns each job its kvstore.JobID, unique within the store (the engines a store serves
// number their transfers independently), and maps it back to the engine and its transfer when the
// store completes it.

// KVStoreHost is a run's external KV stores.
type KVStoreHost struct {
	plugins []*hostedPlugin
	stores  []*hostedStore
	handles map[kvstore.EngineRef]*storeHandle

	cs      *ClusterSimulator
	queue   []queuedAction
	dirty   []*hostedPlugin
	err     error
	sender  eventSender
	horizon int64
}

type hostedPlugin struct {
	idx    int
	name   string
	plugin kvstore.Plugin
	sites  []kvstore.Site
	// dirty is set when one of the plugin's stores was called, or the plugin woken, since the last
	// drain, so the host asks the plugin NextWake; woke is set when the plugin itself was woken,
	// so its next wake must be strictly after the wake's instant.
	dirty, woke bool

	// gen is the generation of the plugin's pending wake: a wake event of another generation
	// was superseded and does nothing. hasWake and wakeAt are the plugin's last NextWake answer,
	// whether or not its wake falls inside the horizon.
	gen        int64
	hasWake    bool
	wakeDaemon bool // the pending wake was scheduled as a daemon event (no job outstanding)
	wakeAt     int64
}

// hostedStore is one store and the host's books for it.
type hostedStore struct {
	idx    int
	plugin *hostedPlugin
	// key names the store in the Result: its plugin and its index among that plugin's stores.
	key   string
	store kvstore.Store

	flows   map[kvstore.FlowID]bool
	jobs    map[kvstore.JobID]storeJob
	nextJob kvstore.JobID
}

// storeJob is a job in flight: the engine that began it and its TransferID there.
type storeJob struct {
	handle   *storeHandle
	transfer engine.TransferID
}

type queuedAction struct {
	store  *hostedStore
	action kvstore.Action
	at     int64
}

// NewKVStoreHost returns a host with no stores. horizon is the run's: a store's wake after it is
// not scheduled.
func NewKVStoreHost(horizon int64) *KVStoreHost {
	return &KVStoreHost{handles: map[kvstore.EngineRef]*storeHandle{}, sender: eventSender{id: senderKVStore},
		horizon: horizon}
}

// AddPlugin builds the stores of one kv_stores entry: the registration's constructor with cfg. It
// returns the plugin's index for Attach.
func (h *KVStoreHost) AddPlugin(reg kvstore.Registration, cfg kvstore.Config) (int, error) {
	p, err := reg.New(cfg)
	if err != nil {
		return 0, fmt.Errorf("kv store plugin %q: %w", reg.Name, err)
	}
	if p == nil {
		return 0, fmt.Errorf("kv store plugin %q: its constructor returned no plugin", reg.Name)
	}
	if err := p.Manifest().Validate(); err != nil {
		return 0, fmt.Errorf("kv store plugin %q: %w", reg.Name, err)
	}
	hp := &hostedPlugin{idx: len(h.plugins), name: reg.Name, plugin: p, sites: cfg.Sites}
	h.plugins = append(h.plugins, hp)
	if err := h.refresh(hp); err != nil {
		return 0, err
	}
	return len(h.plugins) - 1, nil
}

// HostBytes is the host memory every plugin's stores on cluster node node hold, as each plugin
// reports it (kvstore.Plugin.HostBytes): the node's store share of its host memory figure
// (SUB-14). A report below zero is an error.
func (h *KVStoreHost) HostBytes(node int) (int64, error) {
	var total int64
	for _, p := range h.plugins {
		for _, s := range p.sites {
			if s.Node.Node != node {
				continue
			}
			b := p.plugin.HostBytes(s.Node)
			if b < 0 {
				return 0, fmt.Errorf("kv store plugin %q reports %d bytes of host memory on node %d", p.name, b, node)
			}
			total += b
		}
	}
	return total, nil
}

// refresh adds the stores p reports that the host does not hold yet, in the order p reports
// them. A plugin may build a store when an engine first attaches to it.
func (h *KVStoreHost) refresh(p *hostedPlugin) error {
	for _, s := range p.plugin.Stores() {
		if s == nil {
			return fmt.Errorf("kv store plugin %q reports a nil store", p.name)
		}
		if h.find(s) != nil {
			continue
		}
		n := 0
		for _, o := range h.stores {
			if o.plugin.name == p.name {
				n++
			}
		}
		h.stores = append(h.stores, &hostedStore{idx: len(h.stores), plugin: p, key: fmt.Sprintf("%s/%d", p.name, n),
			store: s, flows: map[kvstore.FlowID]bool{}, jobs: map[kvstore.JobID]storeJob{}})
	}
	return nil
}

func (h *KVStoreHost) find(s kvstore.Store) *hostedStore {
	for _, o := range h.stores {
		if o.store == s {
			return o
		}
	}
	return nil
}

// Attach assigns the engine named ref to the store of plugin p (AddPlugin's index) that serves
// it, and returns the handle the engine reaches that store through.
func (h *KVStoreHost) Attach(p int, ref string, at kvstore.EngineSite, layout kvstore.KVLayout) (kvstore.Handle, error) {
	if p < 0 || p >= len(h.plugins) {
		return nil, fmt.Errorf("kv store host: no plugin %d", p)
	}
	if err := layout.Validate(); err != nil {
		return nil, fmt.Errorf("engine %s: %w", ref, err)
	}
	r := kvstore.EngineRef(ref)
	if _, dup := h.handles[r]; dup {
		return nil, fmt.Errorf("engine %s is attached to a KV store twice", ref)
	}
	hp := h.plugins[p]
	s, err := hp.plugin.Attach(r, at, layout)
	if err != nil {
		return nil, fmt.Errorf("kv store plugin %q: engine %s at node %d: %w", hp.name, ref, at.Node.Node, err)
	}
	if s == nil {
		return nil, fmt.Errorf("kv store plugin %q: engine %s: Attach returned no store", hp.name, ref)
	}
	hs := h.find(s)
	if hs == nil {
		if err := h.refresh(hp); err != nil {
			return nil, err
		}
		if hs = h.find(s); hs == nil {
			return nil, fmt.Errorf("kv store plugin %q: the store engine %s was attached to is not among its Stores()", hp.name, ref)
		}
	}
	if hs.plugin != hp {
		return nil, fmt.Errorf("kv store plugin %q: engine %s was attached to a store of plugin %q", hp.name, ref, hs.plugin.name)
	}
	hd := &storeHandle{host: h, ref: r, store: hs, begun: map[engine.TransferID]*begunJob{}}
	h.handles[r] = hd
	h.touch(hs)
	return hd, nil
}

// EndpointResolver is implemented by a gateway that names instances by router endpoint address,
// as the router names its endpoints.
type EndpointResolver interface {
	// InstanceAt is the instance addr names ("host:port", or the host alone), if any.
	InstanceAt(addr string) (InstanceID, bool)
}

// Peer resolves an engine's address, as the run's router names endpoints ("host:port", or the
// host alone), to the engine attached to a store of the run under that instance
// (kvstore.Config.Peer). It answers through the cluster's gateway, once the cluster runs; a run
// whose gateway names no endpoints by address resolves none.
func (h *KVStoreHost) Peer(addr string) (kvstore.EngineRef, bool) {
	if h.cs == nil {
		return "", false
	}
	r, ok := h.cs.gateway.(EndpointResolver)
	if !ok {
		return "", false
	}
	id, ok := r.InstanceAt(addr)
	if !ok {
		return "", false
	}
	ref := kvstore.EngineRef(id)
	if _, attached := h.handles[ref]; !attached {
		return "", false
	}
	return ref, true
}

// Plugins are the names of the plugins the run built, sorted, each once.
func (h *KVStoreHost) Plugins() []string {
	if h == nil {
		return nil
	}
	seen := map[string]bool{}
	var out []string
	for _, p := range h.plugins {
		if !seen[p.name] {
			seen[p.name] = true
			out = append(out, p.name)
		}
	}
	sort.Strings(out)
	return out
}

// PluginManifest is one plugin the run built, by its registered name, and the manifest it stated.
type PluginManifest struct {
	Name     string
	Manifest kvstore.Manifest
}

// Manifests are the manifests of the run's plugins, one per kv_stores entry, sorted by name and
// then in the order the entries were built; nil when the run has none.
func (h *KVStoreHost) Manifests() []PluginManifest {
	if h == nil {
		return nil
	}
	var out []PluginManifest
	for _, p := range h.plugins {
		out = append(out, PluginManifest{Name: p.name, Manifest: p.plugin.Manifest()})
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

// KVStoreMetrics is one store's exported series: Key names its plugin and its index among that
// plugin's stores ("<plugin>/<index>").
type KVStoreMetrics struct {
	Key     string
	Metrics engine.Metrics
}

// Metrics returns every store's series as of now, in store order.
func (h *KVStoreHost) Metrics(now int64) []KVStoreMetrics {
	if h == nil {
		return nil
	}
	out := make([]KVStoreMetrics, 0, len(h.stores))
	for _, s := range h.stores {
		out = append(out, KVStoreMetrics{Key: s.key, Metrics: s.store.Metrics(engine.Time(now))})
	}
	return out
}

// bind connects the host to the cluster that runs it.
func (h *KVStoreHost) bind(cs *ClusterSimulator) { h.cs = cs }

// bindInstance connects an instance to the handle its engine was attached with: the driver hands
// the store's jobs to it, and the host reports them done through the instance.
func (h *KVStoreHost) bindInstance(inst *InstanceSimulator) {
	hd, ok := h.handles[kvstore.EngineRef(inst.ID())]
	if !ok || inst.drv == nil {
		return
	}
	hd.inst = inst
	inst.drv.SetStoreJobs(hd.owns)
}

// start asks every store when it first wakes, at the run's start.
func (h *KVStoreHost) start(now int64) {
	for _, p := range h.plugins {
		if err := h.refresh(p); err != nil {
			h.fail(err)
			return
		}
	}
	if err := h.unbound(); err != nil {
		h.fail(err)
		return
	}
	for _, s := range h.stores {
		h.touch(s)
	}
	for _, p := range h.plugins {
		h.touchPlugin(p)
	}
	h.drain(now)
}

// unbound refuses a handle whose engine is no instance of the cluster: its jobs could never be
// reported done. The handle is named by the instance ID the build site attached it under.
func (h *KVStoreHost) unbound() error {
	var refs []string
	for ref, hd := range h.handles {
		if hd.inst == nil {
			refs = append(refs, string(ref))
		}
	}
	if len(refs) == 0 {
		return nil
	}
	sort.Strings(refs)
	return fmt.Errorf("engine(s) %s were attached to a KV store under an ID that is no instance of the cluster",
		strings.Join(refs, ", "))
}

func (h *KVStoreHost) fail(err error) {
	if h.err == nil {
		h.err = err
	}
}

// touch records a call into s: the host asks s's plugin NextWake once the queue drains, since the
// call may have armed work in any of its stores.
func (h *KVStoreHost) touch(s *hostedStore) { h.touchPlugin(s.plugin) }

func (h *KVStoreHost) touchPlugin(p *hostedPlugin) {
	if !p.dirty {
		p.dirty = true
		h.dirty = append(h.dirty, p)
	}
}

// enqueue queues the actions s returned from a call at at.
func (h *KVStoreHost) enqueue(s *hostedStore, acts []kvstore.Action, at int64) {
	h.touch(s)
	for _, a := range acts {
		h.queue = append(h.queue, queuedAction{store: s, action: a, at: at})
	}
}

// drain carries out every queued action, in the order queued (an action may queue more), then
// asks each plugin called or woken since the last drain when it next wakes, in plugin order. now
// is the cluster's clock.
func (h *KVStoreHost) drain(now int64) {
	for len(h.queue) > 0 && h.err == nil {
		qa := h.queue[0]
		h.queue = h.queue[1:]
		h.carryOut(qa)
	}
	if h.err != nil {
		return
	}
	dirty := h.dirty
	h.dirty = nil
	sort.Slice(dirty, func(i, j int) bool { return dirty[i].idx < dirty[j].idx })
	for _, p := range dirty {
		woke := p.woke
		p.dirty, p.woke = false, false
		h.rearm(p, now, woke)
	}
}

func (h *KVStoreHost) carryOut(qa queuedAction) {
	s := qa.store
	switch a := qa.action.(type) {
	case kvstore.StartFlow:
		if s.flows[a.Flow] {
			h.fail(fmt.Errorf("kv store %s started flow %d twice", s.key, a.Flow))
			return
		}
		if err := a.Demand.Check(); err != nil {
			h.fail(fmt.Errorf("kv store %s: flow %d: %w", s.key, a.Flow, err))
			return
		}
		f := FlowOf(a.Demand)
		if err := h.cs.pdLinks.checkRates(f); err != nil {
			h.fail(fmt.Errorf("kv store %s: flow %d: %w", s.key, a.Flow, err))
			return
		}
		s.flows[a.Flow] = true
		id := a.Flow
		h.cs.admitTierFlow(a.Demand, qa.at, func(at int64) { h.flowLanded(s, id, at) })
	case kvstore.CompleteJob:
		j, ok := s.jobs[a.Job]
		if !ok {
			h.fail(fmt.Errorf("kv store %s completed job %d, which is not in flight", s.key, a.Job))
			return
		}
		delete(s.jobs, a.Job)
		j.handle.completed(j.transfer)
		if j.handle.inst == nil {
			h.fail(fmt.Errorf("kv store %s completed a job of engine %s, which is not in the cluster", s.key, j.handle.ref))
			return
		}
		j.handle.inst.drv.StoreJobDone(j.transfer, a.OK, qa.at)
	case nil:
		h.fail(fmt.Errorf("kv store %s returned a nil action", s.key))
	default:
		h.fail(fmt.Errorf("kv store %s returned an action of unknown type %T", s.key, a))
	}
}

// flowLanded reports to s that its flow moved its last byte at at.
func (h *KVStoreHost) flowLanded(s *hostedStore, f kvstore.FlowID, at int64) {
	delete(s.flows, f)
	h.enqueue(s, s.store.FlowLanded(f, engine.Time(at)), at)
}

// rearm keeps one pending wake for plugin p: its NextWake answer as of now, superseding any
// earlier one. After the plugin's own wake at now (woke) the answer must be strictly after now;
// after an engine call it must be no earlier than now (contract: Plugin.NextWake).
func (h *KVStoreHost) rearm(p *hostedPlugin, now int64, woke bool) {
	at, ok := p.plugin.NextWake(engine.Time(now))
	if ok && woke && int64(at) <= now {
		h.fail(fmt.Errorf("kv store plugin %q asked to wake at %d, not after its wake at %d", p.name, at, now))
		return
	}
	if ok && int64(at) < now {
		h.fail(fmt.Errorf("kv store plugin %q asked to wake at %d, before now (%d)", p.name, at, now))
		return
	}
	// A wake while no engine has a job outstanding at any of the plugin's stores is background
	// work (a write-back, a disk evictor's period): it runs when due but does not keep the run
	// alive, as the gateway's background loops do not. A wake while a job is outstanding does,
	// since an engine waits on it.
	daemon := true
	for _, s := range h.stores {
		if s.plugin == p && len(s.jobs) > 0 {
			daemon = false
			break
		}
	}
	if ok == p.hasWake && (!ok || (int64(at) == p.wakeAt && daemon == p.wakeDaemon)) {
		return
	}
	p.gen++
	p.hasWake, p.wakeAt, p.wakeDaemon = ok, int64(at), daemon
	if ok && int64(at) <= h.horizon {
		if daemon {
			h.cs.daemonQueued++
		}
		h.cs.schedule(&KVStoreWakeEvent{time: int64(at), plugin: p.idx, gen: p.gen, daemon: daemon}, &h.sender)
	}
}

// wake runs plugin p's work due at now and queues each store's actions.
func (h *KVStoreHost) wake(p *hostedPlugin, now int64) {
	p.hasWake = false
	p.woke = true
	h.touchPlugin(p)
	for _, g := range p.plugin.Wake(engine.Time(now)) {
		s := h.find(g.Store)
		if s == nil || s.plugin != p {
			h.fail(fmt.Errorf("kv store plugin %q woke a store that is not among its Stores()", p.name))
			return
		}
		h.enqueue(s, g.Actions, now)
	}
}

// finish checks, at the end of a run, that no store holds a job that can never complete: one
// begun through a handle and not completed, while the store has no wake and no flow in flight,
// so nothing would ever call it again (the contract's liveness rule).
func (h *KVStoreHost) finish() error {
	if h.err != nil {
		return h.err
	}
	if err := h.unbound(); err != nil {
		return err
	}
	for _, s := range h.stores {
		if len(s.jobs) > 0 && (s.plugin.hasWake || len(s.flows) > 0) {
			// The run ended (at its horizon, or with nothing else left) while engines still waited
			// on this store. Not an error by itself -- the store may have been about to finish them
			// -- but a store that keeps waking with jobs it never completes holds an unbounded run
			// open, so say which jobs.
			logrus.Warnf("kv store %s ended the run with %d job(s) outstanding (%s); wake pending %t, %d flow(s) in flight",
				s.key, len(s.jobs), strings.Join(s.jobList(), ", "), s.plugin.hasWake, len(s.flows))
		}
		if len(s.jobs) == 0 || s.plugin.hasWake || len(s.flows) > 0 {
			continue
		}
		return fmt.Errorf("kv store %s never completed %d job(s) (%s), and it has no wake and no flow in flight, "+
			"so nothing would call it again: a store must complete every job it is given, or ask to be woken",
			s.key, len(s.jobs), strings.Join(s.jobList(), ", "))
	}
	return nil
}

// KVStoreWakeEvent runs a plugin's work due at its time. Only the latest wake the host scheduled
// for the plugin acts. Class 7: after the instant's transfer completions and link wakes (whose
// landings a store may be told of), before the autoscaler's tick.
type KVStoreWakeEvent struct {
	time   int64
	plugin int
	gen    int64
	daemon bool // no store of the plugin had an outstanding job when the wake was scheduled
}

func (e *KVStoreWakeEvent) Timestamp() int64 { return e.time }
func (e *KVStoreWakeEvent) Priority() int    { return 7 }

// Execute wakes the plugin; the cluster loop carries out what it returns (drainKVStores).
func (e *KVStoreWakeEvent) Execute(cs *ClusterSimulator) {
	if e.daemon {
		cs.daemonQueued--
	}
	h := cs.kvStores
	p := h.plugins[e.plugin]
	if e.gen != p.gen {
		return
	}
	h.wake(p, e.time)
}

// storeHandle is a store as one engine reaches it (kvstore.Handle).
type storeHandle struct {
	host  *KVStoreHost
	ref   kvstore.EngineRef
	store *hostedStore
	inst  *InstanceSimulator
	// begun are the jobs begun through the handle whose transfer the driver has not seen in a
	// batch yet, or that the store has not completed yet, by the engine's TransferID.
	begun map[engine.TransferID]*begunJob
}

// begunJob is a job begun through a handle: whether the driver has seen its transfer (owns) and
// whether the store has completed it. It is forgotten once both are true.
type begunJob struct {
	seen, done bool
}

// owns reports whether transfer id, which the driver found in a batch's TransfersStarted, is a
// job begun through this handle. The driver asks once for each transfer.
func (hd *storeHandle) owns(id engine.TransferID) bool {
	j, ok := hd.begun[id]
	if !ok {
		return false
	}
	j.seen = true
	if j.done {
		delete(hd.begun, id)
	}
	return true
}

// completed records that the store completed the job of transfer id.
func (hd *storeHandle) completed(id engine.TransferID) {
	if j := hd.begun[id]; j != nil {
		j.done = true
		if j.seen {
			delete(hd.begun, id)
		}
	}
}

func (hd *storeHandle) Lookup(req kvstore.ReqContext, keys []kvstore.Key, now kvstore.Time) ([]kvstore.LookupResult, kvstore.SchedulerCost) {
	s := hd.store
	hd.host.touch(s)
	r, cost := s.store.Lookup(hd.ref, req, keys, now)
	if len(r) != len(keys) {
		hd.host.fail(fmt.Errorf("kv store %s answered %d of %d keys of a lookup by %s", s.key, len(r), len(keys), hd.ref))
	}
	return r, cost
}

// job gives an engine's job its ID in the store (kvstore.JobID, unique within the store) and
// records it in flight.
func (hd *storeHandle) job(job kvstore.Job) (kvstore.Job, bool) {
	if job.ID != 0 {
		hd.host.fail(fmt.Errorf("engine %s set the ID of its job of transfer %d; the simulator assigns it", hd.ref, job.Transfer))
		return job, false
	}
	s := hd.store
	job.ID = s.nextJob + 1
	if err := job.Validate(); err != nil {
		hd.host.fail(fmt.Errorf("engine %s: %w", hd.ref, err))
		return job, false
	}
	if _, dup := hd.begun[job.Transfer]; dup {
		hd.host.fail(fmt.Errorf("engine %s began a job of transfer %d twice", hd.ref, job.Transfer))
		return job, false
	}
	s.nextJob = job.ID
	hd.begun[job.Transfer] = &begunJob{}
	s.jobs[job.ID] = storeJob{handle: hd, transfer: job.Transfer}
	return job, true
}

func (hd *storeHandle) BeginLoad(job kvstore.Job, now kvstore.Time) {
	j, ok := hd.job(job)
	if !ok {
		return
	}
	hd.host.enqueue(hd.store, hd.store.store.BeginLoad(hd.ref, j, now), int64(now))
}

// BeginStore starts a store job. One whose store accepts no key is complete when BeginStore
// returns and takes no CompleteJob, so it is not held in flight.
func (hd *storeHandle) BeginStore(job kvstore.Job, now kvstore.Time) ([]kvstore.Key, kvstore.SchedulerCost) {
	j, ok := hd.job(job)
	if !ok {
		return nil, 0
	}
	accepted, cost, acts := hd.store.store.BeginStore(hd.ref, j, now)
	if len(accepted) == 0 {
		delete(hd.store.jobs, j.ID)
		hd.completed(j.Transfer)
	}
	hd.host.enqueue(hd.store, acts, int64(now))
	return accepted, cost
}

func (hd *storeHandle) Touch(req kvstore.ReqContext, keys []kvstore.Key, now kvstore.Time) {
	hd.host.enqueue(hd.store, hd.store.store.Touch(hd.ref, req, keys, now), int64(now))
}

func (hd *storeHandle) RequestFinished(req kvstore.ReqContext, now kvstore.Time) {
	hd.host.enqueue(hd.store, hd.store.store.RequestFinished(hd.ref, req, now), int64(now))
}

// ScheduleEnd tells the store the engine's scheduler finished a step's schedule, carries out what
// it returns as any other call's, and returns how long it held the scheduler.
func (hd *storeHandle) ScheduleEnd(now kvstore.Time) kvstore.SchedulerCost {
	cost, acts := hd.store.store.ScheduleEnd(hd.ref, now)
	hd.host.enqueue(hd.store, acts, int64(now))
	return cost
}

func (hd *storeHandle) TakeEvents() []kvstore.StoreEvent {
	hd.host.touch(hd.store)
	return hd.store.store.TakeEvents(hd.ref)
}

var _ kvstore.Handle = (*storeHandle)(nil)

// drainKVStores carries out what the run's KV stores asked for during the event that just ran,
// at its instant (KVStoreHost.drain); a store's or an engine's breach of the store contract ends
// the run with its error.
func (c *ClusterSimulator) drainKVStores() error {
	if c.kvStores == nil {
		return nil
	}
	c.kvStores.drain(c.clock)
	return c.kvStores.err
}

// KVStores is the run's KV store host, nil when the run has none.
func (c *ClusterSimulator) KVStores() *KVStoreHost { return c.kvStores }

// jobList names s's outstanding jobs, in job order: the engine and transfer each stands for.
func (s *hostedStore) jobList() []string {
	ids := make([]kvstore.JobID, 0, len(s.jobs))
	for id := range s.jobs {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
	out := make([]string, 0, len(ids))
	for _, id := range ids {
		j := s.jobs[id]
		out = append(out, fmt.Sprintf("%s transfer %d", j.handle.ref, j.transfer))
	}
	return out
}
