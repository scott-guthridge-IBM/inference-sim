package kvstoretest

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/kvstore"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
)

// NewReference returns the constructor of the reference plugin: the smallest plugin that
// satisfies the store contract. It runs one store per site with unlimited room; a load or store
// is one flow over the engine's first GPU's host link, and completes when the flow lands. With
// tick > 0, each store also wakes every tick microseconds whether or not a job is outstanding (a
// daemon, BC-H1-7). The suite's own tests run it, and a plugin author can read it as a worked
// example of the contract.
func NewReference(tick Time) func(kvstore.Config) (kvstore.Plugin, error) {
	return func(cfg kvstore.Config) (kvstore.Plugin, error) {
		if len(cfg.Sites) == 0 {
			return nil, fmt.Errorf("reference: no sites")
		}
		p := &refPlugin{tick: tick, byNode: map[plan.Endpoint]*refStore{}}
		for _, s := range cfg.Sites {
			st := &refStore{p: p, site: s, held: map[kvstore.Key]bool{}, flows: map[kvstore.FlowID]refFlow{},
				events: map[kvstore.EngineRef][]kvstore.StoreEvent{}, links: map[kvstore.EngineRef]kernel.LinkUse{}}
			if tick > 0 {
				st.wakeAt, st.hasWake = tick, true
			}
			p.stores = append(p.stores, st)
			p.byNode[s.Node] = st
		}
		return p, nil
	}
}

type refPlugin struct {
	tick   Time
	stores []*refStore
	byNode map[plan.Endpoint]*refStore
}

type refFlow struct {
	job   kvstore.JobID
	e     kvstore.EngineRef
	store bool
	keys  []kvstore.Key
}

type refStore struct {
	p       *refPlugin
	site    kvstore.Site
	held    map[kvstore.Key]bool
	pending map[kvstore.Key]bool
	flows   map[kvstore.FlowID]refFlow
	next    kvstore.FlowID
	events  map[kvstore.EngineRef][]kvstore.StoreEvent
	links   map[kvstore.EngineRef]kernel.LinkUse
	ticks   int
	wakeAt  Time
	hasWake bool
	loaded  int64
	stored  int64
}

func (p *refPlugin) Attach(e kvstore.EngineRef, at kvstore.EngineSite, layout kvstore.KVLayout) (kvstore.Store, error) {
	if err := layout.Validate(); err != nil {
		return nil, err
	}
	st, ok := p.byNode[at.Node]
	if !ok {
		return nil, fmt.Errorf("reference: no site on node %+v", at.Node)
	}
	if len(at.GPUs) == 0 || at.GPUs[0] < 0 || at.GPUs[0] >= len(st.site.Host) {
		return nil, fmt.Errorf("reference: %s's GPUs %v have no host link on the site", e, at.GPUs)
	}
	st.links[e] = st.site.Host[at.GPUs[0]]
	return st, nil
}

func (p *refPlugin) Stores() []kvstore.Store {
	out := make([]kvstore.Store, len(p.stores))
	for i, s := range p.stores {
		out[i] = s
	}
	return out
}

// NextWake is the earliest store's tick; the reference starts every flow in the call that makes
// it ready, so it has no other wake.
func (p *refPlugin) NextWake(Time) (Time, bool) {
	var w Time
	ok := false
	for _, s := range p.stores {
		if s.hasWake && (!ok || s.wakeAt < w) {
			w, ok = s.wakeAt, true
		}
	}
	return w, ok
}

func (p *refPlugin) Wake(now Time) []kvstore.StoreActions {
	for _, s := range p.stores {
		if s.hasWake && s.wakeAt <= now {
			s.ticks++
			s.wakeAt = now + p.tick
		}
	}
	return nil
}

func (p *refPlugin) HostBytes(plan.Endpoint) int64 { return 0 }

func (p *refPlugin) Manifest() kvstore.Manifest {
	return kvstore.Manifest{Module: "github.com/inference-sim/inference-sim/substrate/contracts/engine/kvstore/kvstoretest",
		Version: "v0.0.0", Commit: "reference",
		Store: kvstore.StoreRelease{Name: "reference", Release: "none", Commit: "none"},
		Surface: []kvstore.SurfaceItem{{Kind: kvstore.EvictionPolicy, Name: "none", Status: kvstore.Modelled,
			Evidence: "the reference store has unlimited room and never evicts"}},
		Fields: []kvstore.ConfigField{{Name: "tick", Class: kvstore.FieldModelled, Evidence: "NewReference's argument"}},
		Params: []kvstore.Parameter{{Name: "tick", Value: fmt.Sprint(p.tick), Unit: "us", Provenance: kvstore.Placeholder,
			Source: "the test's choice"}}}
}

func (s *refStore) Lookup(_ kvstore.EngineRef, _ kvstore.ReqContext, keys []kvstore.Key, _ Time) ([]kvstore.LookupResult, kvstore.SchedulerCost) {
	out := make([]kvstore.LookupResult, len(keys))
	for i, k := range keys {
		switch {
		case s.held[k]:
			out[i] = kvstore.Hit
		case s.pending[k]:
			out[i] = kvstore.HitPending
		default:
			out[i] = kvstore.Miss
		}
	}
	return out, 0
}

func (s *refStore) flow(e kvstore.EngineRef, job kvstore.Job, store bool, keys []kvstore.Key, bytes int64) []kvstore.Action {
	s.next++
	s.flows[s.next] = refFlow{job: job.ID, e: e, store: store, keys: keys}
	d := kernel.TransferDemand{Bytes: bytes}
	if bytes > 0 {
		d.Links = []kernel.LinkUse{s.links[e]}
	}
	return []kvstore.Action{kvstore.StartFlow{Flow: s.next, Demand: d}}
}

func (s *refStore) BeginLoad(e kvstore.EngineRef, job kvstore.Job, _ Time) []kvstore.Action {
	return s.flow(e, job, false, job.Keys, job.Bytes)
}

func (s *refStore) BeginStore(e kvstore.EngineRef, job kvstore.Job, _ Time) ([]kvstore.Key, kvstore.SchedulerCost, []kvstore.Action) {
	if s.pending == nil {
		s.pending = map[kvstore.Key]bool{}
	}
	var acc []kvstore.Key
	for _, k := range job.Keys {
		if !s.held[k] && !s.pending[k] {
			acc = append(acc, k)
			s.pending[k] = true
		}
	}
	if len(acc) == 0 {
		return nil, 0, nil
	}
	bytes := job.Bytes * int64(len(acc)) / int64(len(job.Keys))
	return acc, 0, s.flow(e, job, true, acc, bytes)
}

func (s *refStore) Touch(kvstore.EngineRef, kvstore.ReqContext, []kvstore.Key, Time) []kvstore.Action {
	return nil
}
func (s *refStore) RequestFinished(kvstore.EngineRef, kvstore.ReqContext, Time) []kvstore.Action {
	return nil
}
func (s *refStore) ScheduleEnd(kvstore.EngineRef, Time) (kvstore.SchedulerCost, []kvstore.Action) {
	return 0, nil
}

func (s *refStore) FlowLanded(f kvstore.FlowID, _ Time) []kvstore.Action {
	fl, ok := s.flows[f]
	if !ok {
		panic(fmt.Sprintf("reference: flow %d landed twice or never started", f))
	}
	delete(s.flows, f)
	if fl.store {
		for _, k := range fl.keys {
			delete(s.pending, k)
			s.held[k] = true
			s.events[fl.e] = append(s.events[fl.e], kvstore.StoreEvent{Key: k, Tier: "reference"})
		}
		s.stored += int64(len(fl.keys))
	} else {
		s.loaded += int64(len(fl.keys))
	}
	return []kvstore.Action{kvstore.CompleteJob{Job: fl.job, OK: true}}
}

func (s *refStore) TakeEvents(e kvstore.EngineRef) []kvstore.StoreEvent {
	ev := s.events[e]
	delete(s.events, e)
	return ev
}

func (s *refStore) Metrics(now Time) engine.Metrics {
	one := func(name string, kind engine.MetricKind, v float64) engine.Family {
		return engine.Family{Name: name, Kind: kind, Samples: []engine.Sample{{Value: v}}}
	}
	return engine.Metrics{At: now, Families: []engine.Family{
		one("reference_keys_held", engine.Gauge, float64(len(s.held))),
		one("reference_keys_stored_total", engine.Counter, float64(s.stored)),
		one("reference_keys_loaded_total", engine.Counter, float64(s.loaded)),
		one("reference_ticks_total", engine.Counter, float64(s.ticks)),
	}}
}
