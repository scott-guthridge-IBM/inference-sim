package llmd

import (
	"context"
	"fmt"
	"net"
	"sort"
	"testing"

	embed "github.com/llm-d/llm-d-router/blisembed"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/cluster"
)

// sourceRouter is the router with a KV source added to each decision, as p2p-source-producer's
// header would name one: source picks it from the router's decision and every endpoint.
type sourceRouter struct {
	embed.Router
	g      *Gateway
	source func(d embed.Decision, all []string) string
}

func (r *sourceRouter) Route(ctx context.Context, req embed.Request, done func(embed.Flight, embed.Decision, *embed.Rejection)) {
	r.Router.Route(ctx, req, func(f embed.Flight, d embed.Decision, rej *embed.Rejection) {
		if rej == nil {
			var all []string
			for _, ep := range r.g.endpoints {
				all = append(all, net.JoinHostPort(ep.ep.IP, fmt.Sprint(ep.ep.Port)))
			}
			d.KVSource = r.source(d, all)
		}
		done(f, d, rej)
	})
}

// runWithSource runs n instances and m requests, each decision naming the KV source source picks.
func runWithSource(t *testing.T, n, m int, pull bool, source func(chosen string, all []string) string) ([]*sim.Request, *Gateway) {
	t.Helper()
	reqs, _, gw := runSourced(t, testDeployment(n), m, Options{Model: "test-model", KVSourcePull: pull},
		func(d embed.Decision, all []string) string { return source(d.Endpoint, all) })
	return reqs, gw
}

// runSourced runs m requests over dep with the gateway opts builds, each decision naming the KV
// source source picks, and returns the requests, the cluster and the gateway.
func runSourced(t *testing.T, dep cluster.DeploymentConfig, m int, opts Options,
	source func(d embed.Decision, all []string) string) ([]*sim.Request, *cluster.ClusterSimulator, *Gateway) {
	t.Helper()
	reqs := testRequests(m, 7, 500, 0)
	for _, r := range reqs {
		r.KVTransferParams = `{"client":"params"}`
	}
	cs := newCluster(dep, cluster.NewSliceRequestSource(reqs), nil)
	gw := New(opts)
	wrapped := false
	gw.observe = func(kind, _ string) {
		if kind == "request" && !wrapped {
			wrapped = true
			gw.router = &sourceRouter{Router: gw.router, g: gw, source: source}
		}
	}
	cs.SetGateway(gw)
	if err := cs.Run(); err != nil {
		t.Fatalf("Run: %v", err)
	}
	return reqs, cs, gw
}

// other is the first endpoint, in sorted order, that is not chosen.
func other(chosen string, all []string) string {
	best := ""
	for _, a := range all {
		if a != chosen && (best == "" || a < best) {
			best = a
		}
	}
	return best
}

// The gateway plays the routing sidecar's decode-only pull: a source that is another instance
// replaces the request's kv_transfer_params with remote_kv_source, keyed by the request ID, at
// the source's host and the P2P connector's port 7777. Two runs give every request the same params.
func TestKVSource_ReplacesTheParamsWithAPull(t *testing.T) {
	reqs, gw := runWithSource(t, 3, 12, true, other)
	for _, r := range reqs {
		src := gw.instanceAt(other(net.JoinHostPort(gw.endpoints[cluster.InstanceID(r.AssignedInstance)].ep.IP, "8000"),
			allAddrs(gw)))
		host := gw.endpoints[src.ID()].ep.IP
		want := fmt.Sprintf(`{"remote_kv_source":{"kv_request_id":%q,"remote_host":%q,"remote_port":7777}}`, r.ID, host)
		if r.KVTransferParams != want {
			t.Errorf("%s on %s: kv_transfer_params %s, want %s", r.ID, r.AssignedInstance, r.KVTransferParams, want)
		}
	}
	again, _ := runWithSource(t, 3, 12, true, other)
	for i, r := range reqs {
		if again[i].KVTransferParams != r.KVTransferParams || again[i].AssignedInstance != r.AssignedInstance {
			t.Errorf("%s: %s on %s, then %s on %s", r.ID, r.KVTransferParams, r.AssignedInstance,
				again[i].KVTransferParams, again[i].AssignedInstance)
		}
	}
}

func allAddrs(g *Gateway) []string {
	var out []string
	for _, ep := range g.endpoints {
		out = append(out, net.JoinHostPort(ep.ep.IP, fmt.Sprint(ep.ep.Port)))
	}
	return out
}

// The sidecar drops the source, leaving the request's params as they are, when its connector
// cannot pull, when the source is the computing instance itself, and when the source is not
// host:port or names no instance.
func TestKVSource_IgnoredWhereTheSidecarDropsIt(t *testing.T) {
	for _, tc := range []struct {
		name   string
		pull   bool
		source func(chosen string, all []string) string
	}{
		{"the connector cannot pull", false, other},
		{"the source computes the request", true, func(chosen string, _ []string) string { return chosen }},
		{"a bare host", true, func(chosen string, all []string) string { h, _, _ := net.SplitHostPort(other(chosen, all)); return h }},
		{"no instance", true, func(string, []string) string { return "10.200.0.1:8000" }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reqs, _ := runWithSource(t, 2, 6, tc.pull, tc.source)
			for _, r := range reqs {
				if r.KVTransferParams != `{"client":"params"}` {
					t.Errorf("%s: kv_transfer_params %s, want the client's unchanged", r.ID, r.KVTransferParams)
				}
			}
		})
	}
}

// InstanceAt names the instance of a router endpoint address, with or without its port.
func TestKVSource_InstanceAtTakesHostPortOrHost(t *testing.T) {
	res := runCluster(t, 2, 2, Options{})
	for id, ep := range res.gw.endpoints {
		for _, addr := range []string{net.JoinHostPort(ep.ep.IP, fmt.Sprint(ep.ep.Port)), ep.ep.IP} {
			if got, ok := res.gw.InstanceAt(addr); !ok || got != id {
				t.Errorf("InstanceAt(%q) = %q, %t; want %q", addr, got, ok, id)
			}
		}
	}
	if got, ok := res.gw.InstanceAt("10.200.0.1:8000"); ok {
		t.Errorf("an unknown address names %q", got)
	}
}

// runPD runs 24 requests over two prefill and two decode instances under llm-d's P/D configuration,
// each decision naming the KV source source picks, and returns the requests and the disaggregated
// ones' parents.
func runPD(t *testing.T, pull bool, source func(d embed.Decision, all []string) string) ([]*sim.Request, []*cluster.ParentRequest, *Gateway) {
	t.Helper()
	dep := testDeployment(4)
	dep.PrefillInstances, dep.DecodeInstances = 2, 2
	setPDPrice(&dep, func(tokens int64) int64 { return 50 + tokens/50 })
	reqs, cs, gw := runSourced(t, dep, 24, Options{Model: "test-model", PodLabels: roleLabels,
		EPPFlags: append(DefaultEPPFlags(), "--config-text="+pdConfig), KVSourcePull: pull}, source)
	parents := cs.ParentRequests()
	if len(parents) == 0 {
		t.Fatal("the router disaggregated no request")
	}
	sort.Slice(parents, func(i, j int) bool { return parents[i].ID < parents[j].ID })
	return reqs, parents, gw
}

// notPrefill names the first endpoint, in sorted order, that is not the decision's prefiller.
func notPrefill(d embed.Decision, all []string) string { return other(d.Prefill, all) }

// The gateway plays the routing sidecar's P/D pull (addP2PPullToPrefill): a source other than the
// prefill endpoint the router chose reaches the prefill sub-request as remote_kv_source, keyed by
// the request ID, at the source's host and port 7777. The decode sub-request and the client's
// request keep their params. Two runs give every sub-request the same params.
func TestKVSource_PDPullReachesThePrefill(t *testing.T) {
	reqs, parents, gw := runPD(t, true, notPrefill)
	for _, p := range parents {
		prefillAddr := net.JoinHostPort(gw.endpoints[p.PrefillInstanceID].ep.IP, "8000")
		host, _, _ := net.SplitHostPort(other(prefillAddr, allAddrs(gw)))
		want := fmt.Sprintf(`{"remote_kv_source":{"kv_request_id":%q,"remote_host":%q,"remote_port":7777}}`, p.OriginalRequest.ID, host)
		if got := p.PrefillSubReq.KVTransferParams; got != want {
			t.Errorf("%s: prefill kv_transfer_params %s, want %s", p.ID, got, want)
		}
		if p.DecodeSubReq != nil && p.DecodeSubReq.KVTransferParams != "" {
			t.Errorf("%s: decode kv_transfer_params %s, want none", p.ID, p.DecodeSubReq.KVTransferParams)
		}
	}
	for _, r := range reqs {
		if r.KVTransferParams != `{"client":"params"}` {
			t.Errorf("%s: the client request's kv_transfer_params became %s", r.ID, r.KVTransferParams)
		}
	}
	_, again, _ := runPD(t, true, notPrefill)
	if len(again) != len(parents) {
		t.Fatalf("%d disaggregated, then %d", len(parents), len(again))
	}
	for i, p := range parents {
		if q := again[i]; q.ID != p.ID || q.PrefillInstanceID != p.PrefillInstanceID ||
			q.PrefillSubReq.KVTransferParams != p.PrefillSubReq.KVTransferParams {
			t.Errorf("%s: prefill on %s with %s, then %s on %s with %s", p.ID, p.PrefillInstanceID, p.PrefillSubReq.KVTransferParams,
				q.ID, q.PrefillInstanceID, q.PrefillSubReq.KVTransferParams)
		}
	}
}

// The sidecar adds no pull to the prefill request when its connector cannot pull, when the source
// is the prefill endpoint itself, and when the source is not host:port (a bare host, or a URL,
// which the sidecar drops as a malformed header). The decode sub-request is given none either way.
func TestKVSource_PDPullDroppedWhereTheSidecarDropsIt(t *testing.T) {
	for _, tc := range []struct {
		name   string
		pull   bool
		source func(d embed.Decision, all []string) string
	}{
		{"the connector cannot pull", false, notPrefill},
		{"the source is the prefiller", true, func(d embed.Decision, _ []string) string { return d.Prefill }},
		{"the prefiller as a URL", true, func(d embed.Decision, _ []string) string { return "http://" + d.Prefill }},
		{"a bare host", true, func(d embed.Decision, all []string) string {
			h, _, _ := net.SplitHostPort(notPrefill(d, all))
			return h
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, parents, _ := runPD(t, tc.pull, tc.source)
			for _, p := range parents {
				if p.PrefillSubReq.KVTransferParams != "" {
					t.Errorf("%s: prefill kv_transfer_params %s, want none", p.ID, p.PrefillSubReq.KVTransferParams)
				}
				if p.DecodeSubReq != nil && p.DecodeSubReq.KVTransferParams != "" {
					t.Errorf("%s: decode kv_transfer_params %s, want none", p.ID, p.DecodeSubReq.KVTransferParams)
				}
			}
		})
	}
}

// normalizeEndpoint reduces a scheme-qualified endpoint to host:port and writes IPv6 literals alike,
// as the sidecar's does; a value without a port stays as given, scheme stripped.
func TestKVSource_NormalizeEndpoint(t *testing.T) {
	for in, want := range map[string]string{
		"10.0.0.1:8000": "10.0.0.1:8000", "http://10.0.0.1:8000": "10.0.0.1:8000", "https://10.0.0.1:8000/x": "10.0.0.1:8000",
		"[::0001]:8000": "[::1]:8000", "http://[0:0::1]:8000": "[::1]:8000", "10.0.0.1": "10.0.0.1", "http://10.0.0.1": "10.0.0.1",
	} {
		if got := normalizeEndpoint(in); got != want {
			t.Errorf("normalizeEndpoint(%q) = %q, want %q", in, got, want)
		}
	}
}

// The source is compared with the prefill endpoint after both are normalized, as the sidecar
// compares them: the same endpoint written with a scheme or as another spelling of an IPv6 literal
// is the prefiller, and gets no pull; another endpoint does.
func TestKVSource_PDPullComparesNormalizedEndpoints(t *testing.T) {
	g := &Gateway{opts: Options{KVSourcePull: true}}
	f := &flight{req: &sim.Request{ID: "r"}}
	for _, tc := range []struct {
		source, prefill string
		pull            bool
	}{
		{"10.0.0.1:8000", "http://10.0.0.1:8000", false},
		{"[::1]:8000", "[0::0001]:8000", false},
		{"10.0.0.2:8000", "http://10.0.0.1:8000", true},
		{"10.0.0.1:8001", "10.0.0.1:8000", true},
	} {
		got := g.prefillPullParams(f, tc.source, tc.prefill)
		if (got != "") != tc.pull {
			t.Errorf("source %s, prefill %s: params %q, want a pull %t", tc.source, tc.prefill, got, tc.pull)
		}
	}
}
