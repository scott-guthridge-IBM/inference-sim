package deployment

import (
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

// The kv_stores block names the external KV store plugins a deployment runs: the deployment's
// block is the default every pool that states none inherits, as offload is, and each entry's
// options are the plugin's, held unopened.

func TestKVStores_PoolInheritsTheDeploymentsAndItsOwnWins(t *testing.T) {
	d := kvsDeployment(t,
		"    kv_stores: [{plugin: own, nodes: [0]}]\n",
		"",
		"kv_stores: [{plugin: shared}]\n")
	if p := d.Validate(); !p.OK() {
		t.Fatalf("a valid kv_stores block is refused:\n%s", p.Error())
	}
	if s, at := d.PoolKVStores(0); len(s) != 1 || s[0].Plugin != "own" || at != "pools[0].kv_stores" {
		t.Errorf("prefill pool stores = %+v at %q, want its own", s, at)
	}
	if s, at := d.PoolKVStores(1); len(s) != 1 || s[0].Plugin != "shared" || at != "kv_stores" {
		t.Errorf("decode pool stores = %+v at %q, want the deployment's", s, at)
	}
	if s, _ := d.PoolKVStores(2); s != nil {
		t.Errorf("an out-of-range pool has stores %+v", s)
	}
	if got := (KVStore{}).NodesIn(3); len(got) != 3 || got[0] != 0 || got[2] != 2 {
		t.Errorf("an entry with no nodes runs on %v, want every node of the pool", got)
	}
	if got := (KVStore{Nodes: []int{1}}).NodesIn(3); len(got) != 1 || got[0] != 1 {
		t.Errorf("an entry with nodes [1] runs on %v", got)
	}
}

func TestKVStores_NoBlockIsNone(t *testing.T) {
	d := kvsDeployment(t, "", "", "")
	for i := range d.Pools {
		if s, at := d.PoolKVStores(i); s != nil || at != "" {
			t.Errorf("pool %d runs %+v at %q with no kv_stores block", i, s, at)
		}
	}
}

// The options are the plugin's: misspelled keys load, and the document round-trips unchanged.
func TestKVStores_OptionsAreHeldUnopenedAndRoundTrip(t *testing.T) {
	const doc = "plugin: certus\nnodes:\n    - 0\noptions:\n    dram_bytes: 1\n    not_a_known_key: x\n"
	var s KVStore
	dec := yaml.NewDecoder(strings.NewReader(doc))
	dec.KnownFields(true)
	if err := dec.Decode(&s); err != nil {
		t.Fatalf("the options are the plugin's to check, but decoding refused them: %v", err)
	}
	if s.Options.IsZero() {
		t.Fatal("stated options decoded as absent")
	}
	out, err := yaml.Marshal(s)
	if err != nil || string(out) != doc {
		t.Errorf("the entry did not round-trip:\n%s\nwant\n%s (%v)", out, doc, err)
	}
	var bare KVStore
	if err := yaml.Unmarshal([]byte("plugin: certus\n"), &bare); err != nil || !bare.Options.IsZero() || bare.Nodes != nil {
		t.Errorf("an entry with only a plugin: %+v, %v", bare, err)
	}
	out, err = yaml.Marshal(bare)
	if err != nil || string(out) != "plugin: certus\n" {
		t.Errorf("an entry with only a plugin wrote %q (%v)", out, err)
	}
}

// A deployment that states no kv_stores is written back without the key, so every existing
// document keeps its bytes.
func TestKVStores_AbsentIsNotWritten(t *testing.T) {
	d := kvsDeployment(t, "", "", "")
	out, err := yaml.Marshal(d)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(out), "kv_stores") {
		t.Errorf("a deployment with no stores wrote kv_stores:\n%s", out)
	}
}

// kvsDeployment is kvDeployment with the connector a disaggregated deployment needs.
func kvsDeployment(t *testing.T, prefill, decode, tail string) *Deployment {
	t.Helper()
	return kvDeployment(t, prefill, decode, tail+"pd_transfer: {connector: NixlConnector}\n")
}

// Each way an entry can be wrong is refused at its field, and the closest valid entry is not.
func TestKVStores_Refusals(t *testing.T) {
	cases := []struct {
		name, prefill, tail string
		field, words        string
	}{
		{"no plugin", "    kv_stores: [{nodes: [0]}]\n", "", "pools[0].kv_stores[0].plugin", "required"},
		{"negative node", "    kv_stores: [{plugin: p, nodes: [-1]}]\n", "", "pools[0].kv_stores[0].nodes[0]", "negative"},
		{"duplicate node", "    kv_stores: [{plugin: p, nodes: [0, 0]}]\n", "", "pools[0].kv_stores[0].nodes[1]", "duplicate node 0"},
		{"node out of the pool", "    kv_stores: [{plugin: p, nodes: [1]}]\n", "", "pools[0].kv_stores[0].nodes[0]", "not a node of pools[0], which has 1"},
		{"deployment node out of an inheriting pool", "", "kv_stores: [{plugin: p, nodes: [1]}]\n", "kv_stores[0].nodes[0]", "not a node of pools[0]"},
		{"two entries on one node", "    kv_stores: [{plugin: a}, {plugin: b, nodes: [0]}]\n", "", "pools[0].kv_stores[1]", "also served by pools[0].kv_stores[0]"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			p := kvsDeployment(t, c.prefill, "", c.tail).Validate()
			if p.OK() {
				t.Fatalf("accepted")
			}
			msg := p.Error()
			if !strings.Contains(msg, c.field) || !strings.Contains(msg, c.words) {
				t.Errorf("refusal %q does not name %s with %q", msg, c.field, c.words)
			}
		})
	}
	// The closest valid entries: node 0 of a one-node pool, and two entries on different pools.
	ok := []struct{ prefill, decode, tail string }{
		{"    kv_stores: [{plugin: p, nodes: [0]}]\n", "", ""},
		{"    kv_stores: [{plugin: a}]\n", "    kv_stores: [{plugin: b}]\n", ""},
		{"", "", "kv_stores: [{plugin: p, nodes: [0]}]\n"},
	}
	for _, c := range ok {
		if p := kvsDeployment(t, c.prefill, c.decode, c.tail).Validate(); !p.OK() {
			t.Errorf("a valid kv_stores block is refused:\n%s", p.Error())
		}
	}
}
