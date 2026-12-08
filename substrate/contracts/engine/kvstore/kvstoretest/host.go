// Package kvstoretest is the conformance suite for KV store plugins (kvstore.Plugin): a fake
// simulator host that drives a plugin's stores as the simulator does and fails the test on any
// breach of the store contract it can see, and checks a plugin author runs from their own tests
// (Run). It also holds a reference plugin (NewReference) that satisfies the contract, which the
// suite's own tests run.
//
// The suite checks the contracts the plugin can be held to without the simulator: next-wake
// timing (BC-H1-1), job completion (BC-H1-2), commuting calls (BC-H1-3), liveness (BC-H1-4),
// lookups (BC-H1-5), determinism (BC-H1-6), daemon wakes (BC-H1-7) and the manifest (BC-H1-8).
// The fake host lands each flow after its demand's AloneTime, with no contention: link sharing is
// the simulator's (BC-H4-1), not the plugin's.
package kvstoretest

import (
	"fmt"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/kvstore"
)

// Time is a simulated instant in microseconds.
type Time = kvstore.Time

// JobRecord is the host's books for one job.
type JobRecord struct {
	Label  string
	Engine kvstore.EngineRef
	Load   bool // a load; else a store
	Keys   []kvstore.Key
	// Accepted are the keys a store job's BeginStore took; a load takes all of Keys.
	Accepted []kvstore.Key
	// Begun is set when the job is outstanding: every load, and a store job that accepted a key.
	Begun, Done, OK bool
	BegunAt, DoneAt Time
	// Store is the index of the store serving the job's engine.
	Store int
}

// LookupAnswer is a store's answer to one lookup, filled in when the call runs.
type LookupAnswer struct {
	Ran     bool
	At      Time
	Results []kvstore.LookupResult
	Cost    kvstore.SchedulerCost
}

// Hits is how many keys from the first the answer can load now: vLLM loads the prefix of hits.
func (a *LookupAnswer) Hits() int {
	n := 0
	for _, r := range a.Results {
		if r != kvstore.Hit {
			break
		}
		n++
	}
	return n
}

type item struct {
	at  Time
	seq uint64
	fn  func()
}

type flowKey struct {
	store int
	flow  kvstore.FlowID
}

// Host is a fake simulator host for one plugin. It delivers engine calls at stated instants,
// carries out the stores' actions, lands each flow after its demand's AloneTime, and wakes the
// plugin at its NextWake, in time order; at one instant, landed flows first, then the plugin's
// wake, then engine calls (the cluster-first rule). It fails the test on a next wake that breaks
// BC-H1-1, a job completed twice, by the wrong store or never begun (BC-H1-2), a malformed flow,
// and a stall (BC-H1-4); it keeps a transcript of every call, answer and action (BC-H1-6).
type Host struct {
	t      testing.TB
	pl     kvstore.Plugin
	stores []kvstore.Store
	now    Time
	seq    uint64
	calls  []item
	flows  []item
	live   map[flowKey]bool
	jobs   map[kvstore.JobID]*JobRecord
	handle map[kvstore.EngineRef]kvstore.Store
	waking bool
	log    []string
}

// NewHost builds the plugin from cfg with newPlugin, giving it an address book in which an
// engine's address is its EngineRef (cfg.Peer is replaced).
func NewHost(t testing.TB, newPlugin func(kvstore.Config) (kvstore.Plugin, error), cfg kvstore.Config) *Host {
	t.Helper()
	h := &Host{t: t, live: map[flowKey]bool{}, jobs: map[kvstore.JobID]*JobRecord{}, handle: map[kvstore.EngineRef]kvstore.Store{}}
	cfg.Peer = func(addr string) (kvstore.EngineRef, bool) {
		_, ok := h.handle[kvstore.EngineRef(addr)]
		return kvstore.EngineRef(addr), ok
	}
	pl, err := newPlugin(cfg)
	if err != nil {
		t.Fatalf("kvstoretest: building the plugin: %v", err)
	}
	if pl == nil {
		t.Fatal("kvstoretest: the plugin's constructor returned no plugin")
	}
	h.pl = pl
	h.refresh()
	return h
}

// Plugin is the plugin under test.
func (h *Host) Plugin() kvstore.Plugin { return h.pl }

// Stores are the plugin's stores, in the order it reports them.
func (h *Host) Stores() []kvstore.Store { return h.stores }

// Now is the host's clock.
func (h *Host) Now() Time { return h.now }

// Job is the host's record of job id, nil if no call named it.
func (h *Host) Job(id kvstore.JobID) *JobRecord { return h.jobs[id] }

// Transcript is every call, answer and action so far, one per line, each with its instant.
func (h *Host) Transcript() []string { return append([]string(nil), h.log...) }

func (h *Host) refresh() {
	for _, s := range h.pl.Stores() {
		if s == nil {
			h.t.Fatal("kvstoretest: the plugin reports a nil store")
		}
		if h.index(s) < 0 {
			h.stores = append(h.stores, s)
		}
	}
}

func (h *Host) index(s kvstore.Store) int {
	for i, o := range h.stores {
		if o == s {
			return i
		}
	}
	return -1
}

func (h *Host) logf(f string, a ...any) {
	h.log = append(h.log, fmt.Sprintf("%d: ", h.now)+fmt.Sprintf(f, a...))
}

// Attach assigns engine e to its store, as the simulator does before the run starts.
func (h *Host) Attach(e kvstore.EngineRef, at kvstore.EngineSite, layout kvstore.KVLayout) {
	h.t.Helper()
	if _, dup := h.handle[e]; dup {
		h.t.Fatalf("kvstoretest: engine %s attached twice", e)
	}
	st, err := h.pl.Attach(e, at, layout)
	if err != nil {
		h.t.Fatalf("kvstoretest: attaching %s: %v", e, err)
	}
	if st == nil {
		h.t.Fatalf("kvstoretest: attaching %s returned no store", e)
	}
	h.refresh()
	if h.index(st) < 0 {
		h.t.Fatalf("kvstoretest: %s's store is not among the plugin's Stores", e)
	}
	h.handle[e] = st
	h.logf("attach %s -> store %d", e, h.index(st))
}

func (h *Host) storeOf(e kvstore.EngineRef) kvstore.Store {
	h.t.Helper()
	st, ok := h.handle[e]
	if !ok {
		h.t.Fatalf("kvstoretest: engine %s is not attached", e)
	}
	return st
}

// At runs fn at instant at, among the engine calls at that instant in the order they were
// scheduled; fn may make calls with the Now methods.
func (h *Host) At(at Time, fn func()) {
	h.seq++
	h.calls = append(h.calls, item{at: at, seq: h.seq, fn: fn})
}

// Lookup schedules engine e's lookup of keys for req at instant at.
func (h *Host) Lookup(at Time, e kvstore.EngineRef, req kvstore.ReqContext, keys []kvstore.Key) *LookupAnswer {
	a := &LookupAnswer{}
	h.At(at, func() { *a = *h.LookupNow(e, req, keys) })
	return a
}

// LookupNow is engine e's lookup now.
func (h *Host) LookupNow(e kvstore.EngineRef, req kvstore.ReqContext, keys []kvstore.Key) *LookupAnswer {
	h.t.Helper()
	r, c := h.storeOf(e).Lookup(e, req, keys, h.now)
	if len(r) != len(keys) {
		h.t.Fatalf("kvstoretest: %s's lookup of %d keys answered %d", e, len(keys), len(r))
	}
	if c < 0 {
		h.t.Fatalf("kvstoretest: %s's lookup held the scheduler %d", e, c)
	}
	h.logf("lookup %s %s %v -> %v cost %d", e, req.ID, keys, r, c)
	h.checkWake()
	return &LookupAnswer{Ran: true, At: h.now, Results: r, Cost: c}
}

func (h *Host) newJob(id kvstore.JobID, label string, e kvstore.EngineRef, load bool, keys []kvstore.Key) *JobRecord {
	h.t.Helper()
	if _, dup := h.jobs[id]; dup || id == 0 {
		h.t.Fatalf("kvstoretest: job ID %d reused or zero", id)
	}
	j := &JobRecord{Label: label, Engine: e, Load: load, Keys: keys, Store: h.index(h.storeOf(e))}
	h.jobs[id] = j
	return j
}

// LoadNow begins engine e's load job id of keys (bytes is its payload) now; label names it in
// comparisons.
func (h *Host) LoadNow(id kvstore.JobID, label string, e kvstore.EngineRef, req kvstore.ReqContext, keys []kvstore.Key, bytes int64) {
	h.t.Helper()
	j := h.newJob(id, label, e, true, keys)
	job := kvstore.Job{ID: id, Transfer: 1000 + engine.TransferID(id), Request: req, Keys: keys, Bytes: bytes}
	if err := job.Validate(); err != nil {
		h.t.Fatalf("kvstoretest: the suite built a bad job: %v", err)
	}
	j.Accepted, j.Begun, j.BegunAt = keys, true, h.now
	h.logf("load %s job %d (%s) %v", e, id, label, keys)
	st := h.storeOf(e)
	h.apply(st, st.BeginLoad(e, job, h.now))
}

// StoreNow begins engine e's store job id of keys now.
func (h *Host) StoreNow(id kvstore.JobID, label string, e kvstore.EngineRef, req kvstore.ReqContext, keys []kvstore.Key, bytes int64) {
	h.t.Helper()
	j := h.newJob(id, label, e, false, keys)
	job := kvstore.Job{ID: id, Transfer: 1000 + engine.TransferID(id), Request: req, Keys: keys, Bytes: bytes}
	if err := job.Validate(); err != nil {
		h.t.Fatalf("kvstoretest: the suite built a bad job: %v", err)
	}
	st := h.storeOf(e)
	acc, cost, acts := st.BeginStore(e, job, h.now)
	want := map[kvstore.Key]bool{}
	for _, k := range keys {
		want[k] = true
	}
	for _, k := range acc {
		if !want[k] {
			h.t.Fatalf("kvstoretest: store job %d accepted key %q it did not name, or twice", id, k)
		}
		delete(want, k)
	}
	if cost < 0 {
		h.t.Fatalf("kvstoretest: store job %d held the scheduler %d", id, cost)
	}
	j.Accepted = acc
	if len(acc) > 0 {
		j.Begun, j.BegunAt = true, h.now
	}
	h.logf("store %s job %d (%s) %v accepted %v cost %d", e, id, label, keys, acc, cost)
	h.apply(st, acts)
}

// Load schedules LoadNow at instant at.
func (h *Host) Load(at Time, id kvstore.JobID, label string, e kvstore.EngineRef, req kvstore.ReqContext, keys []kvstore.Key, bytes int64) {
	h.At(at, func() { h.LoadNow(id, label, e, req, keys, bytes) })
}

// Store schedules StoreNow at instant at.
func (h *Host) Store(at Time, id kvstore.JobID, label string, e kvstore.EngineRef, req kvstore.ReqContext, keys []kvstore.Key, bytes int64) {
	h.At(at, func() { h.StoreNow(id, label, e, req, keys, bytes) })
}

// Touch schedules engine e's touch of keys at instant at.
func (h *Host) Touch(at Time, e kvstore.EngineRef, req kvstore.ReqContext, keys []kvstore.Key) {
	h.At(at, func() {
		h.logf("touch %s %s %v", e, req.ID, keys)
		st := h.storeOf(e)
		h.apply(st, st.Touch(e, req, keys, h.now))
	})
}

// RequestFinished schedules engine e's notice that req ended, at instant at.
func (h *Host) RequestFinished(at Time, e kvstore.EngineRef, req kvstore.ReqContext) {
	h.At(at, func() {
		h.logf("finished %s %s", e, req.ID)
		st := h.storeOf(e)
		h.apply(st, st.RequestFinished(e, req, h.now))
	})
}

// ScheduleEnd schedules engine e's end of a step's schedule at instant at.
func (h *Host) ScheduleEnd(at Time, e kvstore.EngineRef) {
	h.At(at, func() {
		st := h.storeOf(e)
		c, acts := st.ScheduleEnd(e, h.now)
		if c < 0 {
			h.t.Fatalf("kvstoretest: %s's schedule end held the scheduler %d", e, c)
		}
		h.logf("schedule end %s cost %d", e, c)
		h.apply(st, acts)
	})
}

func (h *Host) apply(st kvstore.Store, acts []kvstore.Action) {
	h.t.Helper()
	si := h.index(st)
	if si < 0 {
		h.t.Fatal("kvstoretest: actions from a store the plugin does not report")
	}
	for _, a := range acts {
		switch a := a.(type) {
		case kvstore.StartFlow:
			if err := a.Demand.Check(); err != nil {
				h.t.Fatalf("kvstoretest: store %d flow %d: %v", si, a.Flow, err)
			}
			k := flowKey{si, a.Flow}
			if h.live[k] {
				h.t.Fatalf("kvstoretest: store %d started flow %d while it is in flight", si, a.Flow)
			}
			h.live[k] = true
			d := a.Demand.AloneTime()
			land := h.now + Time((d+time.Microsecond-1)/time.Microsecond)
			h.logf("store %d flow %d start %d bytes, lands %d", si, a.Flow, a.Demand.Bytes, land)
			h.seq++
			h.flows = append(h.flows, item{at: land, seq: h.seq, fn: func() {
				delete(h.live, k)
				h.logf("store %d flow %d landed", si, k.flow)
				h.apply(st, st.FlowLanded(k.flow, h.now))
			}})
		case kvstore.CompleteJob:
			j, ok := h.jobs[a.Job]
			switch {
			case !ok:
				h.t.Fatalf("kvstoretest: store %d completed job %d, which no call began (BC-H1-2)", si, a.Job)
			case !j.Begun:
				h.t.Fatalf("kvstoretest: store %d completed job %d, a store job that accepted nothing and takes no completion (BC-H1-2)", si, a.Job)
			case j.Done:
				h.t.Fatalf("kvstoretest: store %d completed job %d twice (BC-H1-2)", si, a.Job)
			case j.Store != si:
				h.t.Fatalf("kvstoretest: store %d completed job %d of store %d (BC-H1-2)", si, a.Job, j.Store)
			}
			j.Done, j.OK, j.DoneAt = true, a.OK, h.now
			h.logf("store %d job %d done ok=%v", si, a.Job, a.OK)
		case nil:
			h.t.Fatalf("kvstoretest: store %d returned a nil action", si)
		default:
			h.t.Fatalf("kvstoretest: store %d returned an unknown action %T", si, a)
		}
	}
	h.checkWake()
}

// checkWake asks the plugin for its next wake, as the simulator does after every call and every
// wake (BC-H1-1): after a wake at now it must be strictly after now, and after an engine call no
// earlier than now.
func (h *Host) checkWake() {
	h.t.Helper()
	w, ok := h.pl.NextWake(h.now)
	if !ok {
		return
	}
	if h.waking && w <= h.now {
		h.t.Fatalf("kvstoretest: after its wake at %d the plugin asks to wake at %d, not after it (BC-H1-1)", h.now, w)
	}
	if w < h.now {
		h.t.Fatalf("kvstoretest: at %d the plugin asks to wake at %d, in the past (BC-H1-1, INV-3)", h.now, w)
	}
}

// outstanding are the begun jobs not yet done, in ID order.
func (h *Host) outstanding() []kvstore.JobID {
	var ids []kvstore.JobID
	for id, j := range h.jobs {
		if j.Begun && !j.Done {
			ids = append(ids, id)
		}
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
	return ids
}

func earliest(items []item) (item, int) {
	best := -1
	for i, it := range items {
		if best < 0 || it.at < items[best].at || (it.at == items[best].at && it.seq < items[best].seq) {
			best = i
		}
	}
	if best < 0 {
		return item{}, -1
	}
	return items[best], best
}

// step runs the next event before until and reports whether there was one. When the clock is
// about to move past an instant, it checks liveness there (BC-H1-4): a job outstanding with no
// flow in flight and no wake pending has stalled. Calls at one instant are taken together, so an
// engine's ScheduleEnd at the same instant may still start the work.
func (h *Host) step(until Time) bool {
	h.t.Helper()
	next, kind := Time(-1), ""
	if f, i := earliest(h.flows); i >= 0 && f.at < until {
		next, kind = f.at, "flow"
	}
	if w, ok := h.pl.NextWake(h.now); ok && w < until && (next < 0 || w < next) {
		next, kind = w, "wake"
	}
	if c, i := earliest(h.calls); i >= 0 && c.at < until && (next < 0 || c.at < next) {
		next, kind = c.at, "call"
	}
	if next < 0 || next > h.now {
		h.checkStall()
	}
	if next < 0 {
		return false
	}
	if next < h.now {
		h.t.Fatalf("kvstoretest: time went back: %d < %d (%s)", next, h.now, kind)
	}
	h.now = next
	switch kind {
	case "flow":
		_, i := earliest(h.flows)
		f := h.flows[i]
		h.flows = append(h.flows[:i], h.flows[i+1:]...)
		f.fn()
	case "wake":
		h.waking = true
		h.logf("wake")
		for _, g := range h.pl.Wake(h.now) {
			if h.index(g.Store) < 0 {
				h.t.Fatal("kvstoretest: the plugin's wake returned actions of a store it does not report")
			}
			h.apply(g.Store, g.Actions)
		}
		h.checkWake()
		h.waking = false
	case "call":
		_, i := earliest(h.calls)
		c := h.calls[i]
		h.calls = append(h.calls[:i], h.calls[i+1:]...)
		c.fn()
	}
	return true
}

func (h *Host) checkStall() {
	h.t.Helper()
	ids := h.outstanding()
	if len(ids) == 0 || len(h.flows) > 0 {
		return
	}
	if _, ok := h.pl.NextWake(h.now); ok {
		return
	}
	h.t.Fatalf("kvstoretest: at %d jobs %v are outstanding with no flow in flight and no wake pending: a stall (BC-H1-4)", h.now, ids)
}

// Run processes events in time order until none is left before until.
func (h *Host) Run(until Time) {
	h.t.Helper()
	for h.step(until) {
	}
}

// Settle runs until no call, flow or job is left, and fails the test if that has not happened
// by limit. A wake the plugin keeps asking for with no job outstanding (a daemon: a checkpoint, an
// evictor) does not hold the run open (BC-H1-7). It then records every store's metrics in the
// transcript.
func (h *Host) Settle(limit Time) {
	h.t.Helper()
	for len(h.calls) > 0 || len(h.flows) > 0 || len(h.outstanding()) > 0 {
		if !h.step(limit) {
			break
		}
	}
	if ids := h.outstanding(); len(ids) > 0 || len(h.flows) > 0 || len(h.calls) > 0 {
		h.t.Fatalf("kvstoretest: at the limit %d, jobs %v outstanding, %d flows in flight, %d calls not run", limit, ids, len(h.flows), len(h.calls))
	}
	for i, s := range h.stores {
		m := s.Metrics(h.now)
		for _, f := range m.Families {
			var b strings.Builder
			for _, x := range f.Samples {
				fmt.Fprintf(&b, " %s%v=%v", x.Name, x.Labels, x.Value)
			}
			h.logf("store %d metric %s %s:%s", i, f.Name, f.Kind, b.String())
		}
	}
}
