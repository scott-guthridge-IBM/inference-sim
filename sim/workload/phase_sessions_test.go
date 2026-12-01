package workload

import (
	"fmt"
	"sort"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/trace"

	"github.com/inference-sim/inference-sim/sim"
)

// gateSend is one send a drain gate made: the session and round of the request, and its clock.
type gateSend struct {
	session string
	round   int
	at      int64
}

func (s gateSend) String() string { return fmt.Sprintf("%s%d@%d", s.session, s.round, s.at) }

// roundZero returns round 0 of each named session, in the order given, in phase "p".
func roundZero(sessions ...string) []*sim.Request {
	var out []*sim.Request
	for _, s := range sessions {
		out = append(out, &sim.Request{ID: s + "0", SessionID: s, Phase: "p", State: sim.StateQueued})
	}
	return out
}

// driveSessionGate runs a session phase "p" (then a plain phase "after" of one request) through
// the gate as the cluster and the session driver do: each request sent ends dur(session, round)
// after its send, the gate hears the end (Ended), then the round's follow-up, the session's next
// round while it has one of rounds (FollowUps), ready think after the end (its generated
// arrival). It returns every send in order.
func driveSessionGate(t *testing.T, sessions []string, rounds, slots int, dur func(string, int) int64) []gateSend {
	return driveSessionGateThink(t, sessions, rounds, slots, 0, dur)
}

func driveSessionGateThink(t *testing.T, sessions []string, rounds, slots int, think int64, dur func(string, int) int64) []gateSend {
	t.Helper()
	reqs := append(roundZero(sessions...), &sim.Request{ID: "after0", Phase: "after", State: sim.StateQueued})
	phases := []trace.Phase{{Name: "p", Concurrency: slots}, {Name: "after", OffsetUs: 7}}
	g, initial, err := NewPhaseGateWithSessions(phases, reqs, []string{"p"})
	if err != nil {
		t.Fatal(err)
	}
	var sends []gateSend
	type flight struct {
		req *sim.Request
		end int64
	}
	var inFlight []flight
	send := func(rs []*sim.Request) {
		for _, r := range rs {
			sends = append(sends, gateSend{r.SessionID, r.RoundIndex, r.ArrivalTime})
			if r.ID == "after0" {
				sends[len(sends)-1].session = "after"
				continue
			}
			inFlight = append(inFlight, flight{r, r.ArrivalTime + dur(r.SessionID, r.RoundIndex)})
		}
	}
	send(initial)
	for len(inFlight) > 0 {
		sort.SliceStable(inFlight, func(i, j int) bool { return inFlight[i].end < inFlight[j].end })
		f := inFlight[0]
		inFlight = inFlight[1:]
		send(g.Ended(f.req, f.end))
		var next []*sim.Request
		if f.req.RoundIndex+1 < rounds {
			next = append(next, &sim.Request{ID: fmt.Sprintf("%s%d", f.req.SessionID, f.req.RoundIndex+1),
				SessionID: f.req.SessionID, RoundIndex: f.req.RoundIndex + 1, ArrivalTime: f.end + think, State: sim.StateQueued})
		}
		send(g.FollowUps(f.req, next, f.end))
	}
	if u := g.Unsent(0); len(u) != 0 {
		t.Errorf("the gate holds %d unsent rounds after every session ended: %+v", len(u), u)
	}
	return sends
}

// The worked case of the benchmark client's rule (longdoc_router.py run_interleaved): one FIFO
// of ready rounds starting with round 0 of every session, a round's successor appended to the
// back when it ends, then the freed worker takes the front. 3 sessions of 3 rounds, 2 slots;
// round durations A0 10, B0 15, C0 12, A1 4, B1 10, A2 3, C1 20, B2 5, C2 5. By hand:
//
//	t=0  send A0, B0                         queue [C0]
//	t=10 A0 ends: queue [C0 A1], send C0     queue [A1]
//	t=15 B0 ends: queue [A1 B1], send A1     queue [B1]
//	t=19 A1 ends: queue [B1 A2], send B1     queue [A2]
//	t=22 C0 ends: queue [A2 C1], send A2     queue [C1]
//	t=25 A2 ends, A done: send C1            queue []
//	t=29 B1 ends, queue empty: B2 joins and is sent at once
//	t=34 B2 ends, B done; a slot stays free
//	t=45 C1 ends: C2 joins the empty queue and is sent at once
//	t=50 C2 ends, C done: the phase drains; "after" starts at 50 + its offset 7
func TestPhaseGate_SessionPhaseSendsInTheBenchmarkClientsOrder(t *testing.T) {
	d := map[string]int64{"A0": 10, "B0": 15, "C0": 12, "A1": 4, "B1": 10, "A2": 3, "C1": 20, "B2": 5, "C2": 5}
	got := driveSessionGate(t, []string{"A", "B", "C"}, 3, 2, func(s string, r int) int64 { return d[fmt.Sprintf("%s%d", s, r)] })
	want := []gateSend{{"A", 0, 0}, {"B", 0, 0}, {"C", 0, 10}, {"A", 1, 15}, {"B", 1, 19}, {"A", 2, 22},
		{"C", 1, 25}, {"B", 2, 29}, {"C", 2, 45}, {"after", 0, 57}}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Errorf("sends\n got %v\nwant %v", got, want)
	}
}

// A follow-up that arrives while its phase has a free slot is sent at once, at the clock the
// round's end freed the slot, even when the slot freed earlier by another session's end; and a
// round's client deadline counts from its send.
func TestPhaseGate_SessionFollowUpWithAFreeSlotIsSentAtOnce(t *testing.T) {
	reqs := roundZero("X", "Y")
	reqs[0].ArrivalTime, reqs[0].Deadline = 3, 103
	reqs[1].ArrivalTime, reqs[1].Deadline = 4, 104
	g, initial, err := NewPhaseGateWithSessions([]trace.Phase{{Name: "p", Concurrency: 2}}, reqs, []string{"p"})
	if err != nil {
		t.Fatal(err)
	}
	if len(initial) != 2 || initial[0].ArrivalTime != 3 || initial[1].ArrivalTime != 3 || initial[1].Deadline != 103 {
		t.Fatalf("initial sends = %+v, want both at the phase start 3, Y's deadline moved to 103", initial)
	}
	// X ends at 5 and its session ends: its slot stays free, nothing is queued.
	if out := g.Ended(reqs[0], 5); len(out) != 0 {
		t.Fatalf("X's end sent %d requests with an empty queue", len(out))
	}
	if out := g.FollowUps(reqs[0], nil, 5); len(out) != 0 {
		t.Fatalf("X's session ended and the gate sent %d requests", len(out))
	}
	// Y ends at 8 (the cluster's end clock); its follow-up, generated at the client's clock 7, is
	// sent at once, at 8.
	if out := g.Ended(reqs[1], 8); len(out) != 0 {
		t.Fatalf("Y's end sent %d requests with an empty queue", len(out))
	}
	fu := &sim.Request{ID: "Y1", SessionID: "Y", RoundIndex: 1, ArrivalTime: 7, Deadline: 307}
	out := g.FollowUps(reqs[1], []*sim.Request{fu}, 7)
	if len(out) != 1 || out[0] != fu || fu.ArrivalTime != 8 || fu.Deadline != 308 || fu.Phase != "p" {
		t.Fatalf("follow-up sends = %+v (Y1 arrival %d deadline %d phase %q), want Y1 alone at 8, deadline 308, in phase p",
			out, fu.ArrivalTime, fu.Deadline, fu.Phase)
	}
	if again := g.FollowUps(reqs[1], []*sim.Request{fu}, 7); len(again) != 0 {
		t.Errorf("a second report of Y0's follow-ups sent %d requests", len(again))
	}
}

// A session that ends early (its round dropped or timed out: the driver generates no follow-up)
// sends no more rounds, and the phase still drains: the next phase starts when the last session
// ends.
func TestPhaseGate_SessionPhaseDrainsWhenASessionEndsEarly(t *testing.T) {
	// B's round 0 ends its session (no follow-up); A and C run all 3 rounds; 1 slot.
	reqs := append(roundZero("A", "B", "C"), &sim.Request{ID: "after0", Phase: "after"})
	g, initial, err := NewPhaseGateWithSessions([]trace.Phase{{Name: "p", Concurrency: 1}, {Name: "after"}}, reqs, []string{"p"})
	if err != nil {
		t.Fatal(err)
	}
	var order []string
	queue := initial
	clock := int64(0)
	for len(queue) > 0 {
		r := queue[0]
		queue = queue[1:]
		order = append(order, r.ID)
		if r.ID == "after0" {
			if r.ArrivalTime != clock {
				t.Errorf("the next phase starts at %d, want the drain clock %d", r.ArrivalTime, clock)
			}
			continue
		}
		clock += 10
		queue = append(queue, g.Ended(r, clock)...)
		var next []*sim.Request
		if r.SessionID != "B" && r.RoundIndex < 2 {
			next = []*sim.Request{{ID: fmt.Sprintf("%s%d", r.SessionID, r.RoundIndex+1), SessionID: r.SessionID, RoundIndex: r.RoundIndex + 1}}
		}
		queue = append(queue, g.FollowUps(r, next, clock)...)
	}
	if want := "[A0 B0 C0 A1 C1 A2 C2 after0]"; fmt.Sprint(order) != want {
		t.Errorf("sends %v, want %s", order, want)
	}
}

// sessionPhaseSpec is one concurrency-limited phase of closed-loop accumulate sessions.
func sessionPhaseSpec(sessions, rounds, slots int) *WorkloadSpec {
	return &WorkloadSpec{Version: "2", Seed: 11, Category: "reasoning", AggregateRate: 100,
		Phases: []PhaseSpec{{Name: "measured", NumRequests: int64(sessions * rounds), Concurrency: slots}},
		Clients: []ClientSpec{{ID: "s", Phase: "measured", TenantID: "t", SLOClass: "standard", RateFraction: 1,
			Arrival:    ArrivalSpec{Process: "poisson"},
			InputDist:  DistSpec{Type: "constant", Params: map[string]float64{"value": 30}},
			OutputDist: DistSpec{Type: "constant", Params: map[string]float64{"value": 5}},
			Reasoning: &ReasoningSpec{ReasonRatioDist: DistSpec{Type: "constant", Params: map[string]float64{"value": 0}},
				MultiTurn: &MultiTurnSpec{MaxRounds: rounds, ContextGrowth: "accumulate"}}}}}
}

// A session phase generates round 0 of num_requests / max_rounds sessions, in the order they
// start, and the blueprint of each and no other; two generations are the same.
func TestGeneratePhased_SessionPhaseYieldsRoundZeroOfEachSessionAndItsBlueprint(t *testing.T) {
	reqs, bps, err := GeneratePhased(sessionPhaseSpec(5, 4, 2))
	if err != nil {
		t.Fatal(err)
	}
	if len(reqs) != 5 || len(bps) != 5 {
		t.Fatalf("%d requests and %d blueprints, want 5 of each (20 rounds / 4 per session)", len(reqs), len(bps))
	}
	ids := map[string]bool{}
	for i, r := range reqs {
		if r.RoundIndex != 0 || r.Phase != "measured" || r.ID != fmt.Sprintf("request_%d", i) || ids[r.SessionID] {
			t.Errorf("request %d = %s session %q round %d phase %q, want request_%d, round 0 of a new session, in measured",
				i, r.ID, r.SessionID, r.RoundIndex, r.Phase, i)
		}
		if i > 0 && r.ArrivalTime < reqs[i-1].ArrivalTime {
			t.Errorf("request %d starts before request %d: not in session order", i, i-1)
		}
		ids[r.SessionID] = true
	}
	for _, bp := range bps {
		if !ids[bp.SessionID] || bp.MaxRounds != 4 || bp.ContextGrowth != "accumulate" {
			t.Errorf("blueprint %+v is not one of the generated sessions with 4 accumulate rounds", bp.SessionID)
		}
	}
	again, _, err := GeneratePhased(sessionPhaseSpec(5, 4, 2))
	if err != nil {
		t.Fatal(err)
	}
	for i := range reqs {
		if again[i].SessionID != reqs[i].SessionID || again[i].InputTokens[0] != reqs[i].InputTokens[0] {
			t.Fatalf("request %d differs between two generations of one spec", i)
		}
	}
}

// A run cut short in a session phase states every planned round once: issued, queued in the
// gate (Unsent) or planned and never generated (SessionManager.PlannedUnissued).
func TestPhaseGate_SessionPhaseCutShortStatesEveryPlannedRoundOnce(t *testing.T) {
	spec := sessionPhaseSpec(4, 3, 2)
	reqs, bps, err := GeneratePhased(spec)
	if err != nil {
		t.Fatal(err)
	}
	g, initial, err := NewPhaseGateWithSessions(spec.TracePhases(), reqs, spec.SessionPhases())
	if err != nil {
		t.Fatal(err)
	}
	sm := NewSessionManager(bps)
	seen := map[string]int{}
	note := func(session string, round int) { seen[fmt.Sprintf("%s/%d", session, round)]++ }
	queue := initial
	clock := int64(0)
	// Serve 5 rounds: the first one times out (its session is cancelled), the rest complete.
	for served := 0; served < 5; served++ {
		r := queue[0]
		queue = queue[1:]
		note(r.SessionID, r.RoundIndex)
		clock += 100
		if served == 0 {
			r.State = sim.StateTimedOut
		} else {
			r.State, r.GeneratedTokens = sim.StateCompleted, len(r.OutputTokens)
		}
		queue = append(queue, g.Ended(r, clock)...)
		queue = append(queue, g.FollowUps(r, sm.OnComplete(r, clock), clock)...)
	}
	// The run ends: the sent rounds not yet served are issued (they end at the horizon).
	for _, r := range queue {
		note(r.SessionID, r.RoundIndex)
	}
	for _, p := range append(g.Unsent(clock), sm.PlannedUnissued()...) {
		note(p.SessionID, p.RoundIndex)
	}
	cancelled := reqs[0].SessionID
	for _, bp := range bps {
		for round := 0; round < 3; round++ {
			if n := seen[fmt.Sprintf("%s/%d", bp.SessionID, round)]; n != 1 {
				t.Errorf("session %s round %d is stated %d times, want once (cancelled session: %s)", bp.SessionID, round, n, cancelled)
			}
		}
	}
	if len(seen) != 12 {
		t.Errorf("%d rounds stated, want 4 sessions x 3", len(seen))
	}
}

// The spec refuses the session phases the gate cannot run yet, naming the follow-up.
func TestPhasedSpec_SessionPhaseRefusals(t *testing.T) {
	plain := ClientSpec{ID: "q", Phase: "measured", TenantID: "t", SLOClass: "standard", RateFraction: 1,
		Arrival:    ArrivalSpec{Process: "poisson"},
		InputDist:  DistSpec{Type: "constant", Params: map[string]float64{"value": 30}},
		OutputDist: DistSpec{Type: "constant", Params: map[string]float64{"value": 5}}}
	open := false
	cases := []struct {
		name   string
		edit   func(*WorkloadSpec)
		expect string
	}{
		{"not a multiple of max_rounds", func(s *WorkloadSpec) { s.Phases[0].NumRequests = 13 }, "not a multiple"},
		{"no concurrency limit", func(s *WorkloadSpec) { s.Phases[0].Concurrency = 0 }, "no concurrency limit"},
		{"mixed phase", func(s *WorkloadSpec) { s.Clients = append(s.Clients, plain) }, "one client"},
		{"two session clients", func(s *WorkloadSpec) {
			c := s.Clients[0]
			c.ID = "s2"
			s.Clients = append(s.Clients, c)
		}, "one client"},
		{"open-loop sessions", func(s *WorkloadSpec) { s.Clients[0].ClosedLoop = &open }, "open-loop"},
	}
	for _, c := range cases {
		s := sessionPhaseSpec(4, 3, 2)
		c.edit(s)
		err := s.Validate()
		if err == nil || !strings.Contains(err.Error(), c.expect) {
			t.Errorf("%s: err = %v, want one containing %q", c.name, err, c.expect)
		}
		if err != nil && c.name != "not a multiple of max_rounds" && !strings.Contains(err.Error(), "not supported yet") {
			t.Errorf("%s: %v does not say the case is not supported yet", c.name, err)
		}
	}
	if err := sessionPhaseSpec(4, 3, 2).Validate(); err != nil {
		t.Errorf("the valid session phase is refused: %v", err)
	}
	thinking := sessionPhaseSpec(4, 3, 2)
	thinking.Clients[0].Reasoning.MultiTurn.ThinkTimeUs = 1000
	if err := thinking.Validate(); err != nil {
		t.Errorf("a session phase with think time is refused: %v", err)
	}
}

// Think time frees the slot while the client thinks: the worked case above with a 3 us think
// time. A follow-up is ready 3 after its round ends; a freed slot takes the queue's front, sent
// no sooner than it is ready. By hand:
//
//	t=0  send A0, B0                                   queue [C0]
//	t=10 A0 ends: the slot takes C0 (ready) at 10;     A1 (ready 13) joins: queue [A1]
//	     (a slot held through the think would send A1 at 13 and keep C0 waiting)
//	t=15 B0 ends: the slot takes A1 at 15;             B1 (ready 18) joins
//	t=19 A1 ends: the slot takes B1 at 19;             A2 (ready 22) joins
//	t=22 C0 ends: the slot takes A2 at 22;             C1 (ready 25) joins
//	t=25 A2 ends, A done: the slot takes C1 at 25
//	t=29 B1 ends, queue empty: B2 (ready 32) joins and is sent when ready, at 32
//	t=37 B2 ends, B done
//	t=45 C1 ends: C2 (ready 48) is sent at 48; it ends at 53, the phase drains; "after" at 60
func TestPhaseGate_ThinkTimeFreesTheSlot(t *testing.T) {
	d := map[string]int64{"A0": 10, "B0": 15, "C0": 12, "A1": 4, "B1": 10, "A2": 3, "C1": 20, "B2": 5, "C2": 5}
	got := driveSessionGateThink(t, []string{"A", "B", "C"}, 3, 2, 3, func(s string, r int) int64 { return d[fmt.Sprintf("%s%d", s, r)] })
	want := []gateSend{{"A", 0, 0}, {"B", 0, 0}, {"C", 0, 10}, {"A", 1, 15}, {"B", 1, 19}, {"A", 2, 22},
		{"C", 1, 25}, {"B", 2, 32}, {"C", 2, 48}, {"after", 0, 60}}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Errorf("sends\n got %v\nwant %v", got, want)
	}
}

// A follow-up sent after its think time keeps its client deadline the same span after its send
// as after its generated arrival.
func TestPhaseGate_ThinkTimeDeadlineCountsFromTheSend(t *testing.T) {
	reqs := roundZero("X")
	g, initial, err := NewPhaseGateWithSessions([]trace.Phase{{Name: "p", Concurrency: 1}}, reqs, []string{"p"})
	if err != nil || len(initial) != 1 {
		t.Fatalf("initial %v, err %v", initial, err)
	}
	if out := g.Ended(reqs[0], 10); len(out) != 0 {
		t.Fatalf("X0's end sent %d requests", len(out))
	}
	fu := &sim.Request{ID: "X1", SessionID: "X", RoundIndex: 1, ArrivalTime: 40, Deadline: 140} // think 30
	out := g.FollowUps(reqs[0], []*sim.Request{fu}, 10)
	if len(out) != 1 || fu.ArrivalTime != 40 || fu.Deadline != 140 {
		t.Fatalf("sends %v: X1 at %d deadline %d, want at 40 (ready) deadline 140", out, fu.ArrivalTime, fu.Deadline)
	}
}

// Rounds must become ready in the order they join the queue: a follow-up ready before one that
// joined earlier and is still thinking is refused loudly, since the gate would send it late.
func TestPhaseGate_ThinkTimeOutOfOrderReadinessPanics(t *testing.T) {
	reqs := roundZero("X", "Y")
	g, _, err := NewPhaseGateWithSessions([]trace.Phase{{Name: "p", Concurrency: 1}}, reqs, []string{"p"})
	if err != nil {
		t.Fatal(err)
	}
	g.Ended(reqs[0], 10)
	g.FollowUps(reqs[0], []*sim.Request{{ID: "X1", SessionID: "X", RoundIndex: 1, ArrivalTime: 100}}, 10)
	defer func() {
		if recover() == nil {
			t.Error("a follow-up ready at 50, before X1 (100, still thinking at 20), was accepted")
		}
	}()
	g.FollowUps(reqs[1], []*sim.Request{{ID: "Y1", SessionID: "Y", RoundIndex: 1, ArrivalTime: 50}}, 20)
}

// A concurrency-limited phase handed a session's later round in a list (a replayed trace) is
// refused: the gate cannot tell when its turn comes.
func TestNewPhaseGate_RefusesALaterSessionRoundInAConcurrencyLimitedPhase(t *testing.T) {
	reqs := []*sim.Request{{ID: "a", SessionID: "s", Phase: "p"}, {ID: "b", SessionID: "s", RoundIndex: 1, Phase: "p"}}
	_, _, err := NewPhaseGate([]trace.Phase{{Name: "p", Concurrency: 2}}, reqs)
	if err == nil || !strings.Contains(err.Error(), "not supported yet") {
		t.Errorf("err = %v, want a refusal of round 1 in a concurrency-limited phase", err)
	}
	if _, _, err := NewPhaseGate([]trace.Phase{{Name: "p"}}, reqs); err != nil {
		t.Errorf("a phase with no concurrency limit refuses a session's rounds: %v", err)
	}
}
