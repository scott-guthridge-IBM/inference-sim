package kvstore

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

type nopPlugin struct{}

func (nopPlugin) Attach(EngineRef, EngineSite, KVLayout) (Store, error) { return nil, nil }
func (nopPlugin) Stores() []Store                                       { return nil }
func (nopPlugin) NextWake(Time) (Time, bool)                            { return 0, false }
func (nopPlugin) Wake(Time) []StoreActions                              { return nil }
func (nopPlugin) HostBytes(plan.Endpoint) int64                         { return 0 }
func (nopPlugin) Manifest() Manifest {
	return Manifest{Module: "example.com/nop", Version: "v0.0.0", Commit: "test",
		Store: StoreRelease{Name: "nop", Release: "test", Commit: "test"}}
}

func reset() { mu.Lock(); registry = map[string]Registration{}; mu.Unlock() }

func TestRegisterAndLookUpBySpec(t *testing.T) {
	reset()
	defer reset()
	newP := func(Config) (Plugin, error) { return nopPlugin{}, nil }
	Register(Registration{Name: "b", SpecName: "SpecB", SpecModulePath: "mod.b", New: newP})
	Register(Registration{Name: "a", SpecName: "SpecA", New: newP})
	if _, ok := Lookup("a"); !ok {
		t.Fatal("a not found")
	}
	if r, ok := BySpec("SpecB", "mod.b"); !ok || r.Name != "b" {
		t.Fatalf("BySpec(SpecB, mod.b) = %+v, %v", r, ok)
	}
	if _, ok := BySpec("SpecB", "other.module"); ok {
		t.Fatal("a stated module path must match")
	}
	if r, ok := BySpec("SpecA", "any.module"); !ok || r.Name != "a" {
		t.Fatal("an empty registered module path matches any")
	}
	got := Registered()
	if len(got) != 2 || got[0].Name != "a" || got[1].Name != "b" {
		t.Fatalf("Registered not in name order: %+v", got)
	}
}

func TestRegisterRefusesDuplicatesAndIncomplete(t *testing.T) {
	reset()
	defer reset()
	newP := func(Config) (Plugin, error) { return nopPlugin{}, nil }
	Register(Registration{Name: "x", SpecName: "S", New: newP})
	for name, r := range map[string]Registration{
		"duplicate": {Name: "x", SpecName: "S", New: newP},
		"no name":   {SpecName: "S", New: newP},
		"no spec":   {Name: "y", New: newP},
		"no new":    {Name: "z", SpecName: "S"},
	} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%s: Register did not panic", name)
				}
			}()
			Register(r)
		}()
	}
}

func TestJobAndLayoutValidate(t *testing.T) {
	good := Job{ID: 1, Transfer: 7, Keys: []Key{"k1", "k2"}, Bytes: 10}
	if err := good.Validate(); err != nil {
		t.Fatal(err)
	}
	for name, j := range map[string]Job{
		"no id":     {Transfer: 7, Keys: []Key{"k"}},
		"no xfer":   {ID: 1, Keys: []Key{"k"}},
		"no keys":   {ID: 1, Transfer: 7},
		"twice":     {ID: 1, Transfer: 7, Keys: []Key{"k", "k"}},
		"neg bytes": {ID: 1, Transfer: 7, Keys: []Key{"k"}, Bytes: -1},
	} {
		if j.Validate() == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if err := (KVLayout{KeyBytes: 1, BlocksPerKey: 1, TokensPerBlock: 16, Ranks: 1}).Validate(); err != nil {
		t.Fatal(err)
	}
	if err := (KVLayout{}).Validate(); err == nil || !strings.Contains(err.Error(), "positive") {
		t.Fatalf("zero layout: %v", err)
	}
}

func TestLookupResultNames(t *testing.T) {
	for r, want := range map[LookupResult]string{Miss: "miss", Hit: "hit", HitPending: "hit-pending", Retry: "retry"} {
		if r.String() != want {
			t.Errorf("%d: %q", int(r), r.String())
		}
	}
}
