package kvstoretest

import (
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/kvstore"
)

// Engine is one engine the suite attaches to the plugin.
type Engine struct {
	Ref    kvstore.EngineRef
	Site   kvstore.EngineSite
	Layout kvstore.KVLayout
}

// Suite is a plugin under test: its constructor, the configuration to build it with (Options and
// Sites; the suite sets Peer), and the engines to attach. The configuration must hold every key
// the workload stores (Rounds x KeysPerJob a engine) without evicting, so that calls on disjoint
// keys commute (BC-H1-3).
type Suite struct {
	New     func(kvstore.Config) (kvstore.Plugin, error)
	Config  kvstore.Config
	Engines []Engine
	// Rounds, KeysPerJob, Gap and Limit shape the workload; zero takes 3 rounds of 4 keys, 2 ms
	// apart, settling within 10 s.
	Rounds, KeysPerJob int
	Gap, Limit         Time
}

func (s Suite) shape() (rounds, keys int, gap, limit Time) {
	rounds, keys, gap, limit = s.Rounds, s.KeysPerJob, s.Gap, s.Limit
	if rounds <= 0 {
		rounds = 3
	}
	if keys <= 0 {
		keys = 4
	}
	if gap <= 0 {
		gap = 2000
	}
	if limit <= 0 {
		limit = 10_000_000
	}
	return
}

// Run runs every check of the suite as a subtest.
func Run(t *testing.T, s Suite) {
	t.Run("BC-H1-8 manifest", func(t *testing.T) { CheckManifest(t, s) })
	t.Run("BC-H1-1,2,4,7 workload", func(t *testing.T) { CheckWorkload(t, s) })
	t.Run("BC-H1-6 determinism", func(t *testing.T) { CheckDeterminism(t, s) })
	t.Run("BC-H1-3 commuting calls", func(t *testing.T) { CheckCommuting(t, s) })
	t.Run("BC-H1-5 lookups", func(t *testing.T) { CheckLookups(t, s) })
}

// CheckManifest fails a plugin whose manifest lacks any field BC-H1-8 requires: the plugin's
// module, version and commit, the modelled store's release and commit, an X9 status for every
// surface item, a VLM-3 class and evidence for every field, and a value, unit, provenance and
// source for every parameter (kvstore.Manifest.Validate).
func CheckManifest(t testing.TB, s Suite) {
	t.Helper()
	h := NewHost(t, s.New, s.Config)
	if err := h.Plugin().Manifest().Validate(); err != nil {
		t.Fatalf("BC-H1-8: %v", err)
	}
}

// outcome is what a workload's run gave, keyed by label so that two runs that schedule the same
// calls in another order compare.
type outcome struct {
	jobs    map[string]string
	lookups map[string]string
	metrics []string
	log     []string
}

type workloadOpts struct {
	reversed     bool // engines' calls at each instant in reverse order
	extraLookups bool // a lookup of every key so far between rounds
}

// workload runs the suite's workload on a fresh plugin: in each round, at one instant, every
// engine looks up its keys so far, loads the hits, stores the round's new keys (disjoint across
// engines and rounds) and ends its schedule; between rounds each engine touches its hits and
// finishes the round's request. It settles, checking BC-H1-1, -2, -4 and -7 as it runs.
func workload(t testing.TB, s Suite, o workloadOpts) outcome {
	t.Helper()
	if len(s.Engines) == 0 {
		t.Fatal("kvstoretest: the suite names no engine")
	}
	rounds, perJob, gap, limit := s.shape()
	h := NewHost(t, s.New, s.Config)
	for _, e := range s.Engines {
		h.Attach(e.Ref, e.Site, e.Layout)
	}
	out := outcome{jobs: map[string]string{}, lookups: map[string]string{}}
	answers := map[string]*LookupAnswer{}
	keysOf := func(i, r int) []kvstore.Key {
		ks := make([]kvstore.Key, perJob)
		for k := range ks {
			ks[k] = kvstore.Key(fmt.Sprintf("e%d/r%d/k%d", i, r, k))
		}
		return ks
	}
	order := make([]int, len(s.Engines))
	for i := range order {
		order[i] = i
		if o.reversed {
			order[i] = len(order) - 1 - i
		}
	}
	for r := range rounds {
		at := Time(r+1) * gap
		for _, i := range order {
			e := s.Engines[i]
			bytesPerKey := e.Layout.KeyBytes * int64(e.Layout.Ranks)
			req := kvstore.ReqContext{ID: fmt.Sprintf("e%d/r%d", i, r)}
			label := req.ID
			var prefix []kvstore.Key
			for q := range r {
				prefix = append(prefix, keysOf(i, q)...)
			}
			h.At(at, func() {
				if len(prefix) > 0 {
					a := h.LookupNow(e.Ref, req, prefix)
					answers[label] = a
					if n := a.Hits(); n > 0 {
						h.LoadNow(kvstore.JobID(i*1000+r*4+2), label+"/load", e.Ref, req, prefix[:n], int64(n)*bytesPerKey)
					}
				}
				h.StoreNow(kvstore.JobID(i*1000+r*4+1), label+"/store", e.Ref, req, keysOf(i, r), int64(perJob)*bytesPerKey)
			})
			h.ScheduleEnd(at, e.Ref)
			if o.extraLookups && len(prefix) > 0 {
				h.At(at+gap/4, func() { h.LookupNow(e.Ref, kvstore.ReqContext{ID: label + "/extra"}, prefix) })
			}
			h.At(at+gap/2, func() {
				if a := answers[label]; a != nil && a.Hits() > 0 {
					st := h.storeOf(e.Ref)
					h.logf("touch %s %s", e.Ref, req.ID)
					h.apply(st, st.Touch(e.Ref, req, prefix[:a.Hits()], h.now))
				}
				st := h.storeOf(e.Ref)
				h.logf("finished %s %s", e.Ref, req.ID)
				h.apply(st, st.RequestFinished(e.Ref, req, h.now))
			})
		}
	}
	h.Settle(limit)
	for _, j := range h.jobs {
		out.jobs[j.Label] = fmt.Sprintf("accepted %v begun %v done %v ok %v at %d..%d", j.Accepted, j.Begun, j.Done, j.OK, j.BegunAt, j.DoneAt)
	}
	for l, a := range answers {
		out.lookups[l] = fmt.Sprintf("%v at %d cost %d", a.Results, a.At, a.Cost)
	}
	for _, line := range h.log {
		if strings.Contains(line, " metric ") {
			out.metrics = append(out.metrics, line)
		}
	}
	out.log = h.Transcript()
	return out
}

// CheckWorkload runs the workload once: the host fails it on a next wake that breaks BC-H1-1, a
// job completed twice, by the wrong store or never begun (BC-H1-2), a stall (BC-H1-4), or a run
// that does not end when its last job completes (BC-H1-7). It also requires every load to
// complete and every store job to complete or to have accepted nothing.
func CheckWorkload(t testing.TB, s Suite) {
	t.Helper()
	o := workload(t, s, workloadOpts{})
	var loads int
	for l := range o.jobs {
		if strings.HasSuffix(l, "/load") {
			loads++
		}
	}
	if rounds, _, _, _ := s.shape(); loads == 0 && rounds > 1 {
		t.Errorf("kvstoretest: no lookup found a stored key, so no load ran; the workload checked stores only (does the plugin hold what it accepts?)")
	}
}

// CheckDeterminism runs the workload twice on fresh plugins and requires identical transcripts:
// every answer, action, instant and metric (BC-H1-6).
func CheckDeterminism(t testing.TB, s Suite) {
	t.Helper()
	a, b := workload(t, s, workloadOpts{}), workload(t, s, workloadOpts{})
	if !reflect.DeepEqual(a.log, b.log) {
		t.Errorf("BC-H1-6: two runs of the same calls differ:\n%s", firstDiff(a.log, b.log))
	}
}

// CheckCommuting runs the workload with each instant's engine calls in the given order and in
// reverse, and requires the same answers, job outcomes and metrics: the calls touch disjoint keys
// and the store has room for all of them (BC-H1-3). It needs two engines.
func CheckCommuting(t testing.TB, s Suite) {
	t.Helper()
	if len(s.Engines) < 2 {
		t.Skip("kvstoretest: BC-H1-3 needs two engines")
	}
	a, b := workload(t, s, workloadOpts{}), workload(t, s, workloadOpts{reversed: true})
	if !reflect.DeepEqual(a.lookups, b.lookups) {
		t.Errorf("BC-H1-3: lookup answers depend on the order of commuting calls:\n%s", mapDiff(a.lookups, b.lookups))
	}
	if !reflect.DeepEqual(a.jobs, b.jobs) {
		t.Errorf("BC-H1-3: job outcomes depend on the order of commuting calls:\n%s", mapDiff(a.jobs, b.jobs))
	}
	if !reflect.DeepEqual(a.metrics, b.metrics) {
		t.Errorf("BC-H1-3: metrics depend on the order of commuting calls:\n%s", firstDiff(a.metrics, b.metrics))
	}
}

// CheckLookups runs the workload with and without extra lookups between rounds and requires
// every store job's outcome unchanged: a lookup runs nothing that is due, so it moves no job's
// completion (BC-H1-5; that it returns no actions is the contract's signature). Loads are not
// compared, since a later lookup's answer may legitimately depend on an earlier lookup (a lookup
// cache).
func CheckLookups(t testing.TB, s Suite) {
	t.Helper()
	a, b := workload(t, s, workloadOpts{}), workload(t, s, workloadOpts{extraLookups: true})
	for l, v := range a.jobs {
		if strings.HasSuffix(l, "/store") && b.jobs[l] != v {
			t.Errorf("BC-H1-5: extra lookups changed store job %s: %s, then %s", l, v, b.jobs[l])
		}
	}
}

func firstDiff(a, b []string) string {
	for i := range max(len(a), len(b)) {
		var x, y string
		if i < len(a) {
			x = a[i]
		}
		if i < len(b) {
			y = b[i]
		}
		if x != y {
			return fmt.Sprintf("line %d:\n  %s\n  %s", i, x, y)
		}
	}
	return "(same)"
}

func mapDiff(a, b map[string]string) string {
	var out []string
	for k, v := range a {
		if b[k] != v {
			out = append(out, fmt.Sprintf("  %s: %s | %s", k, v, b[k]))
		}
	}
	for k, v := range b {
		if _, ok := a[k]; !ok {
			out = append(out, fmt.Sprintf("  %s: (none) | %s", k, v))
		}
	}
	return strings.Join(out, "\n")
}
