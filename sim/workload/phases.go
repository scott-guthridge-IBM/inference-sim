package workload

import (
	"fmt"
	"sort"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/trace"

	"github.com/inference-sim/inference-sim/sim"
)

// PhaseGate runs a workload in drain-gated phases (inference-sim#1926, blis-substrate#156). The
// first phase's requests are sent at the start; each later phase is held until the clock the
// previous phase drains (every one of its requests has reached its end) plus the phase's offset,
// or sent from a stated clock. The engines, the KV caches and the prefix state are the cluster's
// own and run on across phases, so the gate only decides when each request is sent.
//
// A phase with a concurrency limit sends that many of its requests at its start and one more
// each time one of its own ends, as a benchmark client with a fixed number of workers does; its
// requests then arrive when sent, not at their recorded arrival. Without a limit each request of
// a phase arrives at the phase's start plus its recorded arrival less the phase's earliest.
//
// A session phase (NewPhaseGateWithSessions) is a concurrency-limited phase of closed-loop
// sessions, run the way a benchmark client with a fixed number of workers and one queue of ready
// rounds runs them: the queue starts with round 0 of every session in session order, and the
// phase sends its concurrency of them at its start. When a round ends, its session's next round
// (FollowUps) joins the back of the queue and the slot the round freed takes the front; a slot
// that finds the queue empty takes the next round to join it. A round is sent at the clock its
// slot freed, and its client deadline counts from then. A session phase drains when no round of
// it is queued or in flight and every one of its sessions has ended.
//
// Think time (multi_turn.think_time_us) frees the slot while the client thinks: a follow-up is
// ready at the end of the round before it plus the think time (its generated arrival), and a slot
// that takes it before then sends it when it is ready. The phase's one client has one constant
// think time, and rounds end in clock order, so rounds become ready in the order they join the
// queue: a slot that takes the queue's front never passes over a round ready sooner, and sending
// that front when it is ready is the same as the slot waiting free until a round is ready. The
// gate checks that order (FollowUps).
type PhaseGate struct {
	phases []*gatePhase
	of     map[string]int // request ID -> phase index
	ended  map[string]bool
	// endAt is the clock at which a session-phase request's end freed its slot: the earliest its
	// session's next round is sent.
	endAt map[string]int64
	// heard holds the session-phase requests whose follow-ups the gate has been given.
	heard map[string]bool
}

type gatePhase struct {
	spec    trace.Phase
	pending []*sim.Request // not yet sent, in workload order (a session phase's queue of ready rounds)
	total   int
	ended   int
	base    int64 // earliest recorded arrival
	started bool
	start   int64
	lastEnd int64
	// sessions marks a session phase; inFlight is its rounds sent and not yet ended, and live
	// its sessions not yet ended.
	sessions bool
	inFlight int
	live     int
	// readyAt is the clock each queued follow-up is ready at (its generated arrival: the end of
	// its session's round before it plus the think time); lastReady the latest of them so far.
	readyAt   map[string]int64
	lastReady int64
}

// NewPhaseGate groups requests by their Phase label into the header's phases. It returns the
// requests to send at the start of the run: the first phase's, and those of every phase that
// starts at a clock of its own. A phase no request names, or a request naming a phase the list
// lacks, is an error. So is a session's later round in a concurrency-limited phase: a list cannot
// say when its turn comes (a session phase, NewPhaseGateWithSessions, has the session manager
// generate it when the round before it ends).
func NewPhaseGate(phases []trace.Phase, requests []*sim.Request) (*PhaseGate, []*sim.Request, error) {
	return NewPhaseGateWithSessions(phases, requests, nil)
}

// NewPhaseGateWithSessions is NewPhaseGate with the phases sessionPhases names run as session
// phases (PhaseGate). Each must be concurrency-limited, and its requests are round 0 of its
// sessions, one per session, in session order. Whoever ends a request of a session phase then
// hands the gate the request's follow-ups (FollowUps), none included, or the phase never drains.
func NewPhaseGateWithSessions(phases []trace.Phase, requests []*sim.Request, sessionPhases []string) (*PhaseGate, []*sim.Request, error) {
	g := &PhaseGate{of: map[string]int{}, ended: map[string]bool{}, endAt: map[string]int64{}, heard: map[string]bool{}}
	index := map[string]int{}
	for i, ph := range phases {
		g.phases = append(g.phases, &gatePhase{spec: ph, base: -1})
		index[ph.Name] = i
	}
	for _, name := range sessionPhases {
		i, ok := index[name]
		if !ok {
			return nil, nil, fmt.Errorf("session phase %q is not in the phase list", name)
		}
		if g.phases[i].spec.Concurrency <= 0 {
			return nil, nil, fmt.Errorf("session phase %q has no concurrency limit: a phase runs closed-loop sessions only under one", name)
		}
		g.phases[i].sessions = true
	}
	started := map[string]bool{} // the sessions a session phase's requests start
	for _, r := range requests {
		i, ok := index[string(r.Phase)]
		if !ok {
			return nil, nil, fmt.Errorf("request %s is in phase %q, which the phase list does not name", r.ID, r.Phase)
		}
		p := g.phases[i]
		switch {
		case p.sessions && (r.SessionID == "" || r.RoundIndex != 0 || started[r.SessionID]):
			return nil, nil, fmt.Errorf("request %s (session %q, round %d) of session phase %q is not the first round of a session of its own",
				r.ID, r.SessionID, r.RoundIndex, p.spec.Name)
		case !p.sessions && p.spec.Concurrency > 0 && r.SessionID != "" && r.RoundIndex > 0:
			return nil, nil, fmt.Errorf("request %s is round %d of session %q in concurrency-limited phase %q: sending a session's later rounds from a list in a concurrency-limited phase is not supported yet (inference-sim#1926 follow-up)",
				r.ID, r.RoundIndex, r.SessionID, p.spec.Name)
		}
		if p.sessions {
			started[r.SessionID] = true
			p.live++
		}
		p.pending = append(p.pending, r)
		p.total++
		if p.base < 0 || r.ArrivalTime < p.base {
			p.base = r.ArrivalTime
		}
		g.of[r.ID] = i
	}
	for _, p := range g.phases {
		if p.total == 0 {
			return nil, nil, fmt.Errorf("phase %q names no request", p.spec.Name)
		}
	}
	var initial []*sim.Request
	for i, p := range g.phases {
		switch {
		case p.spec.Start == trace.StartAt:
			initial = append(initial, g.begin(i, p.spec.OffsetUs)...)
		case i == 0:
			initial = append(initial, g.begin(0, p.base+p.spec.OffsetUs)...)
		}
	}
	// A phase that starts at a clock of its own can start before the first phase's last request.
	sort.SliceStable(initial, func(i, j int) bool { return initial[i].ArrivalTime < initial[j].ArrivalTime })
	return g, initial, nil
}

// begin starts phase i at clock start and returns the requests it sends then.
func (g *PhaseGate) begin(i int, start int64) []*sim.Request {
	p := g.phases[i]
	p.started, p.start = true, start
	n := len(p.pending)
	if c := p.spec.Concurrency; c > 0 && c < n {
		n = c
	}
	out := p.take(n, start, p.spec.Concurrency > 0)
	return out
}

// take removes the next n pending requests and sets their arrival: at the clock when the phase
// is concurrency-limited (the request is sent then), else its recorded offset into the phase. A
// session phase's round keeps its client deadline the same span after its arrival, so the
// deadline counts from the send, not from the clock the round was generated or recorded at.
func (p *gatePhase) take(n int, now int64, sentNow bool) []*sim.Request {
	out := p.pending[:n:n]
	p.pending = p.pending[n:]
	for _, r := range out {
		switch {
		case sentNow && p.sessions:
			// A follow-up is sent no sooner than it is ready (think time); round 0 is ready at once.
			at := now
			if ready, ok := p.readyAt[r.ID]; ok {
				at = max(now, ready)
				delete(p.readyAt, r.ID)
			}
			if r.Deadline > 0 {
				r.Deadline += at - r.ArrivalTime
			}
			r.ArrivalTime = at
		case sentNow:
			r.ArrivalTime = now
		default:
			r.ArrivalTime = p.start + (r.ArrivalTime - p.base)
		}
	}
	if p.sessions {
		p.inFlight += n
	}
	return out
}

// Ended is called when a request reaches its end at the given clock. It returns the requests to
// send now: the next one of the request's own concurrency-limited phase, and the first requests of
// the next phase when this one has drained. A session phase drains in FollowUps instead, which
// hears whether the request's session goes on.
func (g *PhaseGate) Ended(req *sim.Request, at int64) []*sim.Request {
	i, ok := g.of[req.ID]
	if !ok || g.ended[req.ID] {
		return nil
	}
	g.ended[req.ID] = true
	p := g.phases[i]
	p.ended++
	if at > p.lastEnd {
		p.lastEnd = at
	}
	var out []*sim.Request
	if p.sessions {
		p.inFlight--
		g.endAt[req.ID] = at
	}
	if p.spec.Concurrency > 0 && len(p.pending) > 0 {
		out = append(out, p.take(1, at, true)...)
	}
	if !p.sessions && p.ended == p.total {
		out = append(out, g.next(i)...)
	}
	return out
}

// FollowUps is called, after Ended, with the follow-up rounds the session driver generated when
// req ended (none when its session ended). It returns the requests to send now. A request outside
// a session phase sends its follow-ups as they are. A session phase's follow-up joins the back of
// its queue and is sent at once if a slot is free, at the latest of the clock req's end freed it,
// clock and the clock the follow-up is ready at (its generated arrival, after the think time). When the phase has drained, the next phase's first requests are sent too.
// A request the gate has not seen end (the run passed its horizon) queues its follow-ups unsent,
// for Unsent; a second call for one request is ignored.
func (g *PhaseGate) FollowUps(req *sim.Request, followUps []*sim.Request, clock int64) []*sim.Request {
	i, ok := g.of[req.ID]
	if !ok || !g.phases[i].sessions {
		return followUps
	}
	if g.heard[req.ID] {
		return nil
	}
	g.heard[req.ID] = true
	p := g.phases[i]
	for _, f := range followUps {
		// The order matters only while a round that joined earlier is not ready yet: with no think
		// time every round is ready by its end, and the clients' receive instants may interleave.
		if f.ArrivalTime < p.lastReady && p.lastReady > clock {
			panic(fmt.Sprintf("phase gate: follow-up %s of session phase %q is ready at %d, before %d, when a round that joined the queue earlier is ready: rounds must become ready in the order they join (one constant think time)",
				f.ID, p.spec.Name, f.ArrivalTime, p.lastReady))
		}
		p.lastReady = max(p.lastReady, f.ArrivalTime)
		if p.readyAt == nil {
			p.readyAt = map[string]int64{}
		}
		p.readyAt[f.ID] = f.ArrivalTime
		f.Phase = sim.Phase(p.spec.Name)
		g.of[f.ID] = i
		p.pending = append(p.pending, f)
	}
	if len(followUps) == 0 {
		p.live--
	}
	if !g.ended[req.ID] {
		return nil
	}
	var out []*sim.Request
	if n := min(p.spec.Concurrency-p.inFlight, len(p.pending)); n > 0 {
		out = p.take(n, max(clock, g.endAt[req.ID]), true)
	}
	if p.live == 0 && p.inFlight == 0 && len(p.pending) == 0 {
		out = append(out, g.next(i)...)
	}
	return out
}

// next starts the phase after phase i, which has drained, unless it has started or starts at a
// clock of its own.
func (g *PhaseGate) next(i int) []*sim.Request {
	if i+1 >= len(g.phases) {
		return nil
	}
	if next := g.phases[i+1]; !next.started && next.spec.Start != trace.StartAt {
		return g.begin(i+1, g.phases[i].lastEnd+next.spec.OffsetUs)
	}
	return nil
}

// Unsent returns the requests the run ended before sending. Each is a request the workload
// planned and never sent, so it ends not started (SIM-8). Its arrival is stated as the clock the
// run ended at, the earliest the plan allows. A session phase's unsent rounds are those queued:
// round 0 of a session never started, and a follow-up generated and never sent; the session
// manager states the rounds after them (SessionManager.PlannedUnissued), so none is stated twice.
func (g *PhaseGate) Unsent(at int64) []sim.PlannedRound {
	var out []sim.PlannedRound
	for _, p := range g.phases {
		for _, r := range p.pending {
			out = append(out, sim.PlannedRound{ID: r.ID, SessionID: r.SessionID, RoundIndex: r.RoundIndex,
				Model: r.Model, Adapter: r.Adapter, SLOClass: r.SLOClass, TenantID: r.TenantID,
				PromptTokens: len(r.InputTokens), Phase: r.Phase, ArrivalUs: at, HasArrival: true})
		}
	}
	return out
}
