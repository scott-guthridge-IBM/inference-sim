package kvstore

import (
	"fmt"
	"strings"
)

// Manifest is what a built plugin states about itself and about the store it models, so that a
// reader of a Result can trace every number the plugin used (KVS-1, KVS-5, KVS-7). The
// simulator copies it into the Result unchanged; the conformance suite checks its form, not that
// its lists are complete.
type Manifest struct {
	// Module, Version and Commit name the plugin's own Go module and its build.
	Module, Version, Commit string
	// Store names the store the plugin models and the release it models (KVS-1).
	Store StoreRelease
	// Surface lists every eviction policy, storage backend, placement strategy and replication
	// mode the modelled release can select, each with its status (KVS-5, X9).
	Surface []SurfaceItem
	// Fields classifies the real store's configuration fields (KVS-7, VLM-3).
	Fields []ConfigField
	// Params are the values the plugin uses, from its options or its own defaults, each with
	// its provenance.
	Params []Parameter
}

// StoreRelease is the store a plugin models: its name, its release and that release's commit.
type StoreRelease struct {
	Name, Release, Commit string
}

// SurfaceItem is one policy, backend, placement strategy or replication mode of the modelled
// release, with its status and the evidence for it.
type SurfaceItem struct {
	Kind     SurfaceKind
	Name     string
	Status   SurfaceStatus
	Evidence string
}

// SurfaceKind is what a SurfaceItem is.
type SurfaceKind string

// The kinds of surface item KVS-5 lists.
const (
	EvictionPolicy    SurfaceKind = "eviction_policy"
	StorageBackend    SurfaceKind = "storage_backend"
	PlacementStrategy SurfaceKind = "placement_strategy"
	ReplicationMode   SurfaceKind = "replication_mode"
)

// SurfaceStatus is an X9 status: modelled with evidence, refused by name with an issue, or out
// of scope for a stated reason.
type SurfaceStatus string

// The X9 statuses.
const (
	Modelled   SurfaceStatus = "modelled"
	Refused    SurfaceStatus = "refused"
	OutOfScope SurfaceStatus = "out_of_scope"
)

// ConfigField is one of the real store's configuration fields, classified as VLM-3 classifies an
// engine's: modelled, proven inert (with a proof) or not modelled (with an issue), and the
// evidence for the class.
type ConfigField struct {
	Name     string
	Class    FieldClass
	Evidence string
}

// FieldClass is a VLM-3 class.
type FieldClass string

// The VLM-3 classes.
const (
	FieldModelled    FieldClass = "modelled"
	FieldProvenInert FieldClass = "proven_inert"
	FieldNotModelled FieldClass = "not_modelled"
)

// Parameter is one value a plugin uses: its name, its value as written, its unit, where the value
// comes from and the source that states it.
type Parameter struct {
	Name, Value, Unit string
	Provenance        Provenance
	Source            string
}

// Provenance is where a parameter's value comes from.
type Provenance string

// The provenances a parameter may have.
const (
	Measured    Provenance = "measured"
	Fitted      Provenance = "fitted"
	Placeholder Provenance = "placeholder"
)

// Validate checks the manifest's form: every name, version and commit is stated, and every item
// has a known kind, status, class or provenance and its evidence or source (BC-H1-8). It does not
// check that the lists are complete.
func (m Manifest) Validate() error {
	var errs []string
	need := func(what, v string) {
		if strings.TrimSpace(v) == "" {
			errs = append(errs, what+" is empty")
		}
	}
	need("module", m.Module)
	need("version", m.Version)
	need("commit", m.Commit)
	need("the modelled store's name", m.Store.Name)
	need("the modelled store's release", m.Store.Release)
	need("the modelled store's commit", m.Store.Commit)
	for i, s := range m.Surface {
		at := fmt.Sprintf("surface[%d] (%s)", i, s.Name)
		need(at+" name", s.Name)
		switch s.Kind {
		case EvictionPolicy, StorageBackend, PlacementStrategy, ReplicationMode:
		default:
			errs = append(errs, fmt.Sprintf("%s has kind %q, not one of eviction_policy, storage_backend, placement_strategy, replication_mode", at, s.Kind))
		}
		switch s.Status {
		case Modelled, Refused, OutOfScope:
		default:
			errs = append(errs, fmt.Sprintf("%s has status %q, not one of modelled, refused, out_of_scope (X9)", at, s.Status))
		}
		need(at+" evidence", s.Evidence)
	}
	for i, f := range m.Fields {
		at := fmt.Sprintf("fields[%d] (%s)", i, f.Name)
		need(at+" name", f.Name)
		switch f.Class {
		case FieldModelled, FieldProvenInert, FieldNotModelled:
		default:
			errs = append(errs, fmt.Sprintf("%s has class %q, not one of modelled, proven_inert, not_modelled (VLM-3)", at, f.Class))
		}
		need(at+" evidence", f.Evidence)
	}
	for i, p := range m.Params {
		at := fmt.Sprintf("params[%d] (%s)", i, p.Name)
		need(at+" name", p.Name)
		need(at+" value", p.Value)
		need(at+" unit", p.Unit)
		switch p.Provenance {
		case Measured, Fitted, Placeholder:
		default:
			errs = append(errs, fmt.Sprintf("%s has provenance %q, not one of measured, fitted, placeholder", at, p.Provenance))
		}
		need(at+" source", p.Source)
	}
	if len(errs) > 0 {
		return fmt.Errorf("plugin manifest: %s", strings.Join(errs, "; "))
	}
	return nil
}
