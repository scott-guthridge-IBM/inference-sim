package cmd

import (
	"os"
	"path/filepath"
	"sort"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"

	"github.com/inference-sim/inference-sim/sim/workload"
)

// inference-sim#1926 follow-up: blis run sends a concurrency-limited phase of closed-loop
// accumulate sessions as a benchmark client with that many workers and one queue of ready rounds
// does. The Result shows: never more requests in flight than the limit; each session's rounds
// one at a time, round k sent no earlier than round k-1 ended; every planned round once; round
// k's prompt the accumulated context (the first prompt, then k outputs and k follow-up questions
// of follow_up_input_distribution's length); the next phase sent once every session has ended;
// the exported trace loads; and the same run twice gives the same rows (INV-6).
func TestRun_SessionPhaseRunsClosedLoopSessionsUnderItsConcurrencyLimit(t *testing.T) {
	const sessions, rounds, slots, input, output, question = 8, 3, 3, 200, 20, 7
	dir := t.TempDir()
	spec := filepath.Join(dir, "spec.yaml")
	body := `version: "2"
seed: 9
category: reasoning
aggregate_rate: 1000
phases:
  - {name: measured, num_requests: 24, concurrency: 3}
  - {name: after, num_requests: 2, concurrency: 2}
clients:
  - id: s
    phase: measured
    tenant_id: t
    slo_class: standard
    rate_fraction: 1
    arrival: {process: poisson}
    input_distribution: {type: constant, params: {value: 200}}
    output_distribution: {type: constant, params: {value: 20}}
    reasoning:
      reason_ratio_distribution: {type: constant, params: {value: 0}}
      multi_turn:
        {max_rounds: 3, think_time_us: 0, context_growth: accumulate,
         follow_up_input_distribution: {type: constant, params: {value: 7}}}
  - id: q
    phase: after
    tenant_id: t
    slo_class: standard
    rate_fraction: 1
    arrival: {process: poisson}
    input_distribution: {type: constant, params: {value: 50}}
    output_distribution: {type: constant, params: {value: 5}}
`
	if err := os.WriteFile(spec, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "trace")
	stdout, stderr, err := runKernelCLI(t, "run", "--scenario", kernelTestScenario, "--seed", "5", "--workload-spec", spec,
		"--trace-output", out)
	if err != nil {
		t.Fatalf("run: %v\n%s", err, lastLines(stderr, 5))
	}
	// The exported trace names every request's phase, as a phased trace must to load.
	if tr, err := workload.LoadTraceV2(out+".yaml", out+".csv"); err != nil || len(tr.Records) != sessions*rounds+2 {
		t.Errorf("the exported trace does not load as a phased trace of %d requests: %v", sessions*rounds+2, err)
	}
	res := parseResult(t, stdout)
	type span struct{ from, to int64 }
	bySession := map[string][]result.RequestRow{}
	var measured []span
	var lastSessionEnd int64
	var after []result.RequestRow
	for _, row := range res.RequestRows {
		if row.Phase == "after" {
			after = append(after, row)
			continue
		}
		if row.Fate != result.FateCompleted || row.E2EUs == nil {
			t.Fatalf("%s (session %s round %d) ended %s, want completed", row.ID, row.SessionID, row.RoundIndex, row.Fate)
		}
		end := row.ArrivalUs + *row.E2EUs
		measured = append(measured, span{row.ArrivalUs, end})
		lastSessionEnd = max(lastSessionEnd, end)
		bySession[row.SessionID] = append(bySession[row.SessionID], row)
		if want := input + row.RoundIndex*(output+question); row.PromptTokens != want {
			t.Errorf("%s: round %d has %d prompt tokens, want the accumulated %d", row.ID, row.RoundIndex, row.PromptTokens, want)
		}
	}
	if len(bySession) != sessions || len(measured) != sessions*rounds || len(after) != 2 {
		t.Fatalf("%d sessions, %d session rounds, %d later-phase requests; want %d, %d, 2",
			len(bySession), len(measured), len(after), sessions, sessions*rounds)
	}
	maxIn := 0
	for _, s := range measured {
		n := 0
		for _, o := range measured {
			if o.from <= s.from && s.from < o.to {
				n++
			}
		}
		maxIn = max(maxIn, n)
	}
	if maxIn != slots {
		t.Errorf("at most %d session rounds were in flight at once, want the limit %d reached and kept", maxIn, slots)
	}
	for id, rows := range bySession {
		sort.Slice(rows, func(i, j int) bool { return rows[i].RoundIndex < rows[j].RoundIndex })
		for k, row := range rows {
			if row.RoundIndex != k {
				t.Fatalf("session %s: rounds %v, want 0..%d once each", id, rows, rounds-1)
			}
			if k > 0 && row.ArrivalUs < rows[k-1].ArrivalUs+*rows[k-1].E2EUs {
				t.Errorf("session %s: round %d sent at %d, before round %d ended at %d", id, k, row.ArrivalUs,
					k-1, rows[k-1].ArrivalUs+*rows[k-1].E2EUs)
			}
		}
	}
	for _, row := range after {
		if row.ArrivalUs < lastSessionEnd {
			t.Errorf("%s of the next phase sent at %d, before the last session ended at %d", row.ID, row.ArrivalUs, lastSessionEnd)
		}
	}
	again, _, err := runKernelCLI(t, "run", "--scenario", kernelTestScenario, "--seed", "5", "--workload-spec", spec)
	if err != nil {
		t.Fatal(err)
	}
	second := parseResult(t, again)
	if len(second.RequestRows) != len(res.RequestRows) {
		t.Fatalf("INV-6: a second run has %d rows, the first %d", len(second.RequestRows), len(res.RequestRows))
	}
	for i, a := range res.RequestRows {
		b := second.RequestRows[i]
		if a.ID != b.ID || a.ArrivalUs != b.ArrivalUs || *a.E2EUs != *b.E2EUs || a.PromptTokens != b.PromptTokens {
			t.Errorf("INV-6: row %d is %s at %d in one run, %s at %d in the other", i, a.ID, a.ArrivalUs, b.ID, b.ArrivalUs)
		}
	}
}
