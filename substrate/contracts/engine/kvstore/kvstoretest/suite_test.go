package kvstoretest

import (
	"fmt"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/kvstore"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
)

func refSuite(newPlugin func(kvstore.Config) (kvstore.Plugin, error)) Suite {
	site := func(n int) kvstore.Site {
		return kvstore.Site{Node: plan.Endpoint{Node: n}, Host: []kernel.LinkUse{
			{Link: kernel.LinkID(fmt.Sprintf("host/node/%d/gpu/0", n)), BytesPerSecond: 2e10}}}
	}
	layout := kvstore.KVLayout{KeyBytes: 1 << 20, BlocksPerKey: 1, TokensPerBlock: 64, Ranks: 1}
	return Suite{New: newPlugin, Config: kvstore.Config{Seed: 1, Sites: []kvstore.Site{site(0), site(1)}},
		Engines: []Engine{
			{Ref: "a", Site: kvstore.EngineSite{Node: plan.Endpoint{Node: 0}, GPUs: []int{0}}, Layout: layout},
			{Ref: "b", Site: kvstore.EngineSite{Node: plan.Endpoint{Node: 0}, GPUs: []int{0}}, Layout: layout},
			{Ref: "c", Site: kvstore.EngineSite{Node: plan.Endpoint{Node: 1}, GPUs: []int{0}}, Layout: layout},
		}}
}

// The reference plugin passes the whole suite, with and without a daemon tick (BC-H1-7: its
// ticks do not hold the run open).
func TestReferencePasses(t *testing.T) {
	Run(t, refSuite(NewReference(0)))
	t.Run("daemon tick", func(t *testing.T) { Run(t, refSuite(NewReference(250))) })
}

// recorder is a testing.TB that records a failure instead of failing the test.
type recorder struct {
	testing.TB
	mu      sync.Mutex
	failed  bool
	skipped bool
	msgs    []string
}

func (r *recorder) Helper() {}
func (r *recorder) Errorf(f string, a ...any) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.failed = true
	r.msgs = append(r.msgs, fmt.Sprintf(f, a...))
}
func (r *recorder) Error(a ...any)            { r.Errorf("%s", fmt.Sprint(a...)) }
func (r *recorder) Fatalf(f string, a ...any) { r.Errorf(f, a...); runtime.Goexit() }
func (r *recorder) Fatal(a ...any)            { r.Error(a...); runtime.Goexit() }
func (r *recorder) Skip(...any)               { r.skipped = true; runtime.Goexit() }
func (r *recorder) Logf(string, ...any)       {}

// mustFail runs check against s and requires it to fail with a message naming want.
func mustFail(t *testing.T, check func(testing.TB, Suite), s Suite, want string) {
	t.Helper()
	r := &recorder{TB: t}
	done := make(chan struct{})
	go func() { defer close(done); check(r, s) }()
	<-done
	if !r.failed {
		t.Fatalf("the check passed a plugin that breaks %s", want)
	}
	if all := strings.Join(r.msgs, "\n"); !strings.Contains(all, want) {
		t.Errorf("the check failed, but not naming %q:\n%s", want, all)
	}
}

// broken wraps the reference plugin's stores with f, keeping the plugin's store identities.
type broken struct {
	kvstore.Plugin
	wrap     map[kvstore.Store]kvstore.Store
	wake     func(p kvstore.Plugin, now kvstore.Time) []kvstore.StoreActions
	manifest func(kvstore.Manifest) kvstore.Manifest
}

func breakWith(tick kvstore.Time, f func(kvstore.Store) kvstore.Store, adjust func(*broken)) func(kvstore.Config) (kvstore.Plugin, error) {
	return func(cfg kvstore.Config) (kvstore.Plugin, error) {
		inner, err := NewReference(tick)(cfg)
		if err != nil {
			return nil, err
		}
		b := &broken{Plugin: inner, wrap: map[kvstore.Store]kvstore.Store{}}
		for _, s := range inner.Stores() {
			b.wrap[s] = s
			if f != nil {
				b.wrap[s] = f(s)
			}
		}
		if adjust != nil {
			adjust(b)
		}
		return b, nil
	}
}

func (b *broken) Attach(e kvstore.EngineRef, at kvstore.EngineSite, l kvstore.KVLayout) (kvstore.Store, error) {
	s, err := b.Plugin.Attach(e, at, l)
	return b.wrap[s], err
}

func (b *broken) Stores() []kvstore.Store {
	var out []kvstore.Store
	for _, s := range b.Plugin.Stores() {
		out = append(out, b.wrap[s])
	}
	return out
}

func (b *broken) Wake(now kvstore.Time) []kvstore.StoreActions {
	if b.wake != nil {
		return b.wake(b.Plugin, now)
	}
	got := b.Plugin.Wake(now)
	for i := range got {
		got[i].Store = b.wrap[got[i].Store]
	}
	return got
}

func (b *broken) Manifest() kvstore.Manifest {
	if b.manifest != nil {
		return b.manifest(b.Plugin.Manifest())
	}
	return b.Plugin.Manifest()
}

// A store whose FlowLanded is replaced.
type landing struct {
	kvstore.Store
	landed func(inner kvstore.Store, f kvstore.FlowID, now kvstore.Time) []kvstore.Action
}

func (l *landing) FlowLanded(f kvstore.FlowID, now kvstore.Time) []kvstore.Action {
	return l.landed(l.Store, f, now)
}

func withLanding(fn func(kvstore.Store, kvstore.FlowID, kvstore.Time) []kvstore.Action) func(kvstore.Store) kvstore.Store {
	return func(s kvstore.Store) kvstore.Store { return &landing{Store: s, landed: fn} }
}

// The suite fails each way a plugin can break the contract it checks.
func TestSuiteCatchesBrokenPlugins(t *testing.T) {
	t.Run("BC-H1-1 a wake that does not move the next wake", func(t *testing.T) {
		stuck := breakWith(100, nil, func(b *broken) {
			b.wake = func(kvstore.Plugin, kvstore.Time) []kvstore.StoreActions { return nil }
		})
		mustFail(t, CheckWorkload, refSuite(stuck), "not after it (BC-H1-1)")
	})
	t.Run("BC-H1-2 a job completed twice", func(t *testing.T) {
		twice := withLanding(func(s kvstore.Store, f kvstore.FlowID, now kvstore.Time) []kvstore.Action {
			a := s.FlowLanded(f, now)
			return append(a, a...)
		})
		mustFail(t, CheckWorkload, refSuite(breakWith(0, twice, nil)), "twice (BC-H1-2)")
	})
	t.Run("BC-H1-2 a completion no call began", func(t *testing.T) {
		stray := withLanding(func(s kvstore.Store, f kvstore.FlowID, now kvstore.Time) []kvstore.Action {
			return append(s.FlowLanded(f, now), kvstore.CompleteJob{Job: 999_999, OK: true})
		})
		mustFail(t, CheckWorkload, refSuite(breakWith(0, stray, nil)), "which no call began (BC-H1-2)")
	})
	t.Run("BC-H1-4 a job that never completes", func(t *testing.T) {
		drop := withLanding(func(s kvstore.Store, f kvstore.FlowID, now kvstore.Time) []kvstore.Action {
			s.FlowLanded(f, now)
			return nil
		})
		mustFail(t, CheckWorkload, refSuite(breakWith(0, drop, nil)), "a stall (BC-H1-4)")
	})
	t.Run("BC-H1-8 an incomplete manifest", func(t *testing.T) {
		noUnit := breakWith(0, nil, func(b *broken) {
			b.manifest = func(m kvstore.Manifest) kvstore.Manifest { m.Params[0].Unit = ""; return m }
		})
		mustFail(t, CheckManifest, refSuite(noUnit), "unit is empty")
	})
	t.Run("BC-H1-6 a store that remembers across runs", func(t *testing.T) {
		var calls int
		leaky := func(s kvstore.Store) kvstore.Store { return &leakyStore{Store: s, n: &calls} }
		mustFail(t, CheckDeterminism, refSuite(breakWith(0, leaky, nil)), "BC-H1-6")
	})
	t.Run("BC-H1-3 room for one store an instant", func(t *testing.T) {
		mustFail(t, CheckCommuting, refSuite(breakWith(0, func(s kvstore.Store) kvstore.Store { return &oneAnInstant{Store: s, last: -1} }, nil)),
			"BC-H1-3")
	})
	t.Run("BC-H1-5 a lookup that delays later flows", func(t *testing.T) {
		mustFail(t, CheckLookups, refSuite(breakWith(0, func(s kvstore.Store) kvstore.Store { return &slowingLookup{Store: s} }, nil)),
			"BC-H1-5")
	})
}

// leakyStore's metrics count calls shared by every plugin built: a store with state outside
// its configuration.
type leakyStore struct {
	kvstore.Store
	n *int
}

func (s *leakyStore) Metrics(now kvstore.Time) engine.Metrics {
	*s.n++
	m := s.Store.Metrics(now)
	m.Families = append(m.Families, engine.Family{Name: "leak", Kind: engine.Counter, Samples: []engine.Sample{{Value: float64(*s.n)}}})
	return m
}

// oneAnInstant declines every store after the first at one instant: which engine is declined
// depends on the order of commuting calls.
type oneAnInstant struct {
	kvstore.Store
	last kvstore.Time
}

func (s *oneAnInstant) BeginStore(e kvstore.EngineRef, j kvstore.Job, now kvstore.Time) ([]kvstore.Key, kvstore.SchedulerCost, []kvstore.Action) {
	if now == s.last {
		return nil, 0, nil
	}
	s.last = now
	return s.Store.BeginStore(e, j, now)
}

// slowingLookup makes each lookup slow every later store flow by a millisecond (a floor above the
// transfer time, which AloneTime would otherwise take).
type slowingLookup struct {
	kvstore.Store
	lookups int
}

func (s *slowingLookup) Lookup(e kvstore.EngineRef, r kvstore.ReqContext, k []kvstore.Key, now kvstore.Time) ([]kvstore.LookupResult, kvstore.SchedulerCost) {
	s.lookups++
	return s.Store.Lookup(e, r, k, now)
}

func (s *slowingLookup) BeginStore(e kvstore.EngineRef, j kvstore.Job, now kvstore.Time) ([]kvstore.Key, kvstore.SchedulerCost, []kvstore.Action) {
	acc, c, acts := s.Store.BeginStore(e, j, now)
	for i, a := range acts {
		if f, ok := a.(kvstore.StartFlow); ok {
			f.Demand.Floor += lookupDelay(s.lookups)
			acts[i] = f
		}
	}
	return acc, c, acts
}

func lookupDelay(n int) time.Duration { return time.Duration(n) * time.Millisecond }
