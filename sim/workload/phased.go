package workload

import (
	"fmt"

	tracespec "github.com/inference-sim/inference-sim/substrate/contracts/spec/trace"

	"github.com/inference-sim/inference-sim/sim"
)

// TracePhases returns the spec's phases as the trace header lists them, which is what the run
// writes to the exported trace and the replay's PhaseGate reads. Nil when the spec has none.
func (s *WorkloadSpec) TracePhases() []tracespec.Phase {
	var out []tracespec.Phase
	for _, p := range s.Phases {
		out = append(out, tracespec.Phase{Name: p.Name, Start: p.Start, OffsetUs: p.OffsetUs, Concurrency: p.Concurrency})
	}
	return out
}

// validatePhases checks a phased workload: the phase list as the trace header's validator checks
// it, every client in exactly one phase, every phase with clients and a request count, and the
// client kinds the drain gate can run. A workload with no phases has no client naming one.
func (s *WorkloadSpec) validatePhases() error {
	clients := append([]ClientSpec{}, s.Clients...)
	for _, c := range s.Cohorts {
		clients = append(clients, ClientSpec{ID: c.ID, Phase: c.Phase, Reasoning: c.Reasoning, ClosedLoop: c.ClosedLoop,
			Lifecycle: cohortLifecycleMarker(c)})
	}
	if len(s.Phases) == 0 {
		for _, c := range clients {
			if c.Phase != "" {
				return fmt.Errorf("client %q names phase %q, but the workload lists no phases", c.ID, c.Phase)
			}
		}
		return nil
	}
	seed := s.Seed
	header := tracespec.Header{Version: TraceVersion, TimeUnit: "microseconds", Mode: tracespec.ModeGenerated,
		WorkloadSeed: &seed, Phases: s.TracePhases()}
	if p := header.Validate(); !p.OK() {
		return fmt.Errorf("phases: %w", p)
	}
	used := map[string]int{}
	for i, ph := range s.Phases {
		if ph.NumRequests <= 0 {
			return fmt.Errorf("phases[%d] %q: num_requests must be positive, got %d: a phase is a count of requests", i, ph.Name, ph.NumRequests)
		}
		if ph.AggregateRate < 0 {
			return fmt.Errorf("phases[%d] %q: aggregate_rate must not be negative, got %v", i, ph.Name, ph.AggregateRate)
		}
		if ph.AggregateRate > 0 && ph.Concurrency > 0 {
			return fmt.Errorf("phases[%d] %q: aggregate_rate and concurrency are exclusive: a concurrency-limited phase sends a request when a slot frees", i, ph.Name)
		}
		used[ph.Name] = 0
	}
	if s.NumRequests != 0 {
		var total int64
		for _, ph := range s.Phases {
			total += ph.NumRequests
		}
		if s.NumRequests != total {
			return fmt.Errorf("num_requests %d is not the sum %d of the phases' num_requests; omit it, a phased workload's size is its phases'", s.NumRequests, total)
		}
	}
	for _, c := range clients {
		if _, ok := used[c.Phase]; !ok {
			return fmt.Errorf("client %q is in phase %q, which the workload does not list (phases: %v)", c.ID, c.Phase, s.phaseNames())
		}
		used[c.Phase]++
		switch {
		case c.Concurrency > 0:
			return fmt.Errorf("client %q: a phased workload limits concurrency per phase (phases[].concurrency), not per client", c.ID)
		case c.Lifecycle != nil:
			return fmt.Errorf("client %q: lifecycle windows and phases both stage a workload; a phased workload stages by phases", c.ID)
		}
	}
	for _, ph := range s.Phases {
		if used[ph.Name] == 0 {
			return fmt.Errorf("phase %q has no client", ph.Name)
		}
	}
	for _, ph := range s.Phases {
		if err := validatePhaseSessions(ph, clients); err != nil {
			return err
		}
	}
	return nil
}

// validatePhaseSessions checks the session clients of phase ph, the ones the drain gate can run:
// a concurrency-limited phase whose one client runs closed-loop multi-turn sessions with no think
// time, and whose num_requests is a whole number of sessions (num_requests / max_rounds of them).
// The phase's slots take its sessions' ready rounds from one queue (PhaseGate). Every other
// session client in a phase is refused, naming what is not supported yet.
func validatePhaseSessions(ph PhaseSpec, clients []ClientSpec) error {
	var members []ClientSpec
	sessionClient := -1
	for _, c := range clients {
		if c.Phase != ph.Name {
			continue
		}
		members = append(members, c)
		if (c.Reasoning != nil && c.Reasoning.MultiTurn != nil) || (c.ClosedLoop != nil && *c.ClosedLoop) {
			sessionClient = len(members) - 1
		}
	}
	if sessionClient < 0 {
		return nil
	}
	c := members[sessionClient]
	const followUp = "not supported yet (inference-sim#1926 follow-up)"
	switch {
	case c.Reasoning == nil || c.Reasoning.MultiTurn == nil:
		return fmt.Errorf("client %q: closed_loop without reasoning.multi_turn in a phase is %s", c.ID, followUp)
	case !isClosedLoop(&c):
		return fmt.Errorf("client %q: open-loop sessions (closed_loop: false) in a phase are %s; a phase runs closed-loop sessions", c.ID, followUp)
	case ph.Concurrency <= 0:
		return fmt.Errorf("client %q: closed-loop sessions in phase %q, which has no concurrency limit, are %s; give the phase a concurrency", c.ID, ph.Name, followUp)
	case len(members) > 1:
		return fmt.Errorf("phase %q: a phase with closed-loop sessions has one client, the session client %q; a phase of several clients with sessions is %s", ph.Name, c.ID, followUp)
	case c.Reasoning.MultiTurn.ThinkTimeUs != 0:
		return fmt.Errorf("client %q: think_time_us %d in concurrency-limited phase %q; think time between a session's rounds in a concurrency-limited phase is %s (set think_time_us: 0)",
			c.ID, c.Reasoning.MultiTurn.ThinkTimeUs, ph.Name, followUp)
	case c.Reasoning.MultiTurn.SingleSession:
		return fmt.Errorf("client %q: single_session in a phase is %s", c.ID, followUp)
	case c.Reasoning.MultiTurn.MaxRounds <= 0:
		return fmt.Errorf("client %q: a session client in phase %q needs max_rounds > 0, got %d", c.ID, ph.Name, c.Reasoning.MultiTurn.MaxRounds)
	case ph.NumRequests%int64(c.Reasoning.MultiTurn.MaxRounds) != 0:
		return fmt.Errorf("phase %q: num_requests %d is not a multiple of client %q's max_rounds %d: the phase runs num_requests / max_rounds sessions",
			ph.Name, ph.NumRequests, c.ID, c.Reasoning.MultiTurn.MaxRounds)
	}
	return nil
}

// SessionPhases returns the names of the phases that run closed-loop sessions: the phases whose
// client is a session client (validatePhaseSessions). Nil when there are none.
func (s *WorkloadSpec) SessionPhases() []string {
	clients := append([]ClientSpec{}, s.Clients...)
	clients = append(clients, ExpandCohorts(s.Cohorts)...)
	var out []string
	for _, ph := range s.Phases {
		if _, ok := phaseSessionClient(ph, clients); ok {
			out = append(out, ph.Name)
		}
	}
	return out
}

// phaseSessionClient returns the closed-loop session client of phase ph, if it has one.
func phaseSessionClient(ph PhaseSpec, clients []ClientSpec) (*ClientSpec, bool) {
	for i := range clients {
		c := &clients[i]
		if c.Phase == ph.Name && c.Reasoning != nil && c.Reasoning.MultiTurn != nil && isClosedLoop(c) {
			return c, true
		}
	}
	return nil, false
}

func (s *WorkloadSpec) phaseNames() []string {
	var names []string
	for _, p := range s.Phases {
		names = append(names, p.Name)
	}
	return names
}

// cohortLifecycleMarker is a non-nil lifecycle when the cohort synthesizes lifecycle windows
// (diurnal, spike, drain), which a phased workload refuses as it refuses a client's.
func cohortLifecycleMarker(c CohortSpec) *LifecycleSpec {
	if c.Diurnal != nil || c.Spike != nil || c.Drain != nil {
		return &LifecycleSpec{}
	}
	return nil
}

// GeneratePhased builds a phased workload's requests: each phase's from its own clients, its
// NumRequests of them, in the phase's own time (arrivals from 0). The clients keep their place
// in the spec, so the phases' draws are distinct streams, and a prefix group is one token
// sequence in every phase that names it, which is what lets a measured phase hit the cache the
// warm-up filled. Request identifiers run on across the phases. Each request carries its phase.
// The drain gate (NewPhaseGate) places the phases on the clock.
//
// A phase of closed-loop sessions (validatePhaseSessions) yields round 0 of each of its
// NumRequests / MaxRounds sessions, in the order the sessions start, and their blueprints: the
// session manager generates every later round when the one before it ends, from the round's own
// streams, so a round's contents do not depend on when the rounds before it completed (DEV-6).
func GeneratePhased(spec *WorkloadSpec) ([]*sim.Request, []SessionBlueprint, error) {
	if err := validateAndExpandSpec(spec); err != nil {
		return nil, nil, err
	}
	if len(spec.Phases) == 0 {
		return nil, nil, fmt.Errorf("GeneratePhased: the workload has no phases")
	}
	allClients := append([]ClientSpec{}, spec.Clients...)
	if len(spec.Cohorts) > 0 {
		allClients = append(allClients, ExpandCohorts(spec.Cohorts)...)
	}
	prefixes := generatePrefixTokens(allClients, spec.Seed)
	var out []*sim.Request
	var blueprints []SessionBlueprint
	for _, ph := range spec.Phases {
		var members []ClientSpec
		var idx []int
		for i, c := range allClients {
			if c.Phase == ph.Name {
				members = append(members, c)
				idx = append(idx, i)
			}
		}
		rate := ph.AggregateRate
		if rate == 0 {
			rate = spec.AggregateRate
		}
		rates := normalizeRateFractions(members, rate)
		var preps []clientPrep
		for k, i := range idx {
			if rates[k] <= 0 && ph.Concurrency == 0 {
				continue
			}
			preps = append(preps, clientPrep{idx: i, client: &allClients[i], specSeed: spec.Seed,
				rate: rates[k], prefix: prefixes[allClients[i].PrefixGroup]})
		}
		// The source counts every round its sessions plan against the cap, in arrival order, and
		// yields round 0 of each: the first NumRequests rounds belong to at least NumRequests /
		// MaxRounds sessions, so a session phase takes the round 0 of the first that many.
		want := ph.NumRequests
		sc, sessionPhase := phaseSessionClient(ph, allClients)
		if sessionPhase {
			want = ph.NumRequests / int64(sc.Reasoning.MultiTurn.MaxRounds)
		}
		src, phaseBlueprints, _, err := assembleLazySourceFromPreps(preps, prefixes, allClients, spec.Seed, 1<<62, ph.NumRequests)
		if err != nil {
			return nil, nil, fmt.Errorf("phase %q: %w", ph.Name, err)
		}
		kept := map[string]bool{}
		var n int64
		for !sessionPhase || n < want {
			r, ok := src.Next()
			if !ok {
				break
			}
			r.ID = fmt.Sprintf("request_%d", len(out))
			r.Phase = sim.Phase(ph.Name)
			out = append(out, r)
			kept[r.SessionID] = true
			n++
		}
		if err := src.Err(); err != nil {
			return nil, nil, fmt.Errorf("phase %q: %w", ph.Name, err)
		}
		if n != want {
			what := "requests"
			if sessionPhase {
				what = "sessions"
			}
			return nil, nil, fmt.Errorf("phase %q generated %d %s, not the %d its num_requests %d makes", ph.Name, n, what, want, ph.NumRequests)
		}
		if sessionPhase {
			for _, bp := range phaseBlueprints {
				if kept[bp.SessionID] {
					blueprints = append(blueprints, bp)
				}
			}
		}
	}
	return out, blueprints, nil
}

// OpenLoopAccumulate reports whether the workload's session clients all grow their context by
// accumulation with every round pre-generated (closed_loop false), the case whose trace export
// must carry deltas (#1914). A workload with a closed-loop or independent-round session client,
// or none, is not.
func OpenLoopAccumulate(spec *WorkloadSpec) bool {
	clients := append([]ClientSpec{}, spec.Clients...)
	clients = append(clients, ExpandCohorts(spec.Cohorts)...)
	sessions := 0
	for i := range clients {
		c := &clients[i]
		if c.Reasoning == nil || c.Reasoning.MultiTurn == nil {
			continue
		}
		if isClosedLoop(c) || c.Reasoning.MultiTurn.ContextGrowth != "accumulate" {
			return false
		}
		sessions++
	}
	return sessions > 0
}
