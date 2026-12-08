// Package kvstore is the contract between a simulator, an engine and an external KV store: a
// model of a KV-cache store process that serves engines from outside them, such as a cache server
// one host runs for the engines on it. The engine reaches the store at the points its upstream's
// offload connector reaches a real one (for vLLM, the OffloadingManager of an out-of-tree
// OffloadingSpec); the simulator hosts the store, carries out what it asks for, and wakes it.
//
// A store is a passive state machine, as an engine is (package engine). Every call carries the
// simulated instant; a store never reads a clock, starts a goroutine or draws randomness except
// from its seed, and asks for future attention only through NextWake. Calls are sequential.
//
// A job (a load into an engine's cache, or a store out of it) has two phases. In the device phase
// the store decides when the work on its own media is done, and may move that instant as later
// events change its state. In the data-movement phase the store states the bytes and the links in
// a StartFlow, and the simulator moves them in its link arbiter beside every other flow. Either
// phase may be empty. A job is done only when the store says so, with a CompleteJob.
//
// Nothing here names an engine: a store serves any engine whose model reaches it through Handle.
package kvstore

import (
	"errors"
	"fmt"
	"sort"
	"sync"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
)

// Time is a simulated instant in microseconds, as engine.Time.
type Time = engine.Time

// Key identifies one stored unit (for vLLM, one offload key: a chunk of GPU blocks of one KV
// cache group). It is the engine's own encoding, opaque to the store and the simulator, and two
// engines of one model that compute the same key mean the same KV.
type Key string

// EngineRef names an engine a store serves: the simulator's instance name.
type EngineRef string

// JobID identifies a job to a store. The simulator assigns it, unique within the store, because
// the engines a store serves number their transfers independently; the simulator maps it back to
// the engine and transfer that reported the job.
type JobID uint64

// FlowID identifies a flow a store started. A store numbers its own flows; the simulator keys
// them by (store, FlowID).
type FlowID uint64

// EngineSite is where an engine runs: its node in the simulator's cluster numbering, and the
// ordinals of its GPUs within that node (0 .. GPUs per node - 1). A store that models the host's
// internal layout (sockets, the GPUs and drives on each) states that layout in its own options and
// uses the ordinals to place the engine in it.
type EngineSite struct {
	Node plan.Endpoint
	GPUs []int
}

// KVLayout is what a store needs of an engine's KV cache: the bytes one key's unit holds on each
// of the engine's ranks, the GPU blocks it spans, and the tokens in a block.
type KVLayout struct {
	KeyBytes       int64
	BlocksPerKey   int
	TokensPerBlock int
	Ranks          int
}

// ReqContext is the request a call is about: its identifier and the transfer parameters its
// client stated (vLLM's kv_transfer_params), which a store may read, as a real connector does
// (a peer to fetch from, a cap on the tokens to load). Params is the request's own; a store must
// not modify it.
type ReqContext struct {
	ID     string
	Params map[string]any
}

// LookupResult is a store's answer for one key, as vLLM's OffloadingManager.lookup gives it.
type LookupResult int

const (
	// Miss: the store does not hold the key.
	Miss LookupResult = iota
	// Hit: the store holds the key and can load it now.
	Hit
	// HitPending: the store holds or is fetching the key and cannot load it yet.
	HitPending
	// Retry: the store has not resolved the key; the engine asks again at its next step.
	Retry
)

func (r LookupResult) String() string {
	switch r {
	case Miss:
		return "miss"
	case Hit:
		return "hit"
	case HitPending:
		return "hit-pending"
	case Retry:
		return "retry"
	}
	return fmt.Sprintf("LookupResult(%d)", int(r))
}

// Job is one load or store an engine's scheduler submitted. Transfer is the engine's TransferID
// for the transfer that reports the job in a Batch; the simulator does not price that transfer from
// its Move, and reports it done when the store returns CompleteJob for ID. An engine sets Transfer
// and leaves ID zero; the simulator sets ID before the store sees the job.
type Job struct {
	ID       JobID
	Transfer engine.TransferID
	Request  ReqContext
	Keys     []Key
	// Bytes is the payload the job moves to or from the engine's GPUs: what the engine's cache
	// holds for Keys, summed over its ranks.
	Bytes int64
}

// StoreEvent is one change to what a store holds for an engine's router: a key stored or removed,
// on a named tier. The engine turns it into its own KV event (engine.KVEvent), since only the
// engine knows the block hashes a key stands for.
type StoreEvent struct {
	Key     Key
	Removed bool
	Tier    string
}

// An Action is what a store asks the simulator to do. Actions are carried out in the order they
// are returned, at the instant of the call that returned them.
type Action interface{ isAction() }

// StartFlow moves bytes over the run's links. The simulator prices Demand in its link arbiter,
// where the flow shares each link with every other flow on it, and calls Store.FlowLanded when
// the last byte lands. Demand's links are ones the store was given (Site) or a peer site's.
type StartFlow struct {
	Flow   FlowID
	Demand kernel.TransferDemand
}

// CompleteJob ends a job: the simulator reports the engine's transfer done, successfully or not.
// A store job whose BeginStore accepted no key is complete when BeginStore returns, and takes no
// CompleteJob.
type CompleteJob struct {
	Job JobID
	OK  bool
}

func (StartFlow) isAction()   {}
func (CompleteJob) isAction() {}

// SchedulerCost is time a call holds the engine's scheduler, which the engine adds to the step it
// is scheduling: the round trips a real store's client makes while the scheduler waits on it, and
// any queueing for the store's request channels. Zero for a call the scheduler does not wait on.
type SchedulerCost = engine.Duration

// Store is one simulated store process.
type Store interface {
	// Lookup answers an engine's scheduler for each key, in order, and says how long the answer
	// held the scheduler.
	Lookup(e EngineRef, req ReqContext, keys []Key, now Time) ([]LookupResult, SchedulerCost)
	// BeginLoad starts a load of job.Keys into the engine's cache.
	BeginLoad(e EngineRef, job Job, now Time) []Action
	// BeginStore starts a store of job.Keys out of the engine's cache, and says which keys it
	// accepts and how long deciding held the scheduler; the job completes for the accepted keys,
	// and a declined key is not stored.
	BeginStore(e EngineRef, job Job, now Time) (accepted []Key, cost SchedulerCost, actions []Action)
	// Touch is the engine's notice that keys were used again (OffloadingManager.touch).
	Touch(e EngineRef, req ReqContext, keys []Key, now Time) []Action
	// RequestFinished is the engine's notice that a request ended.
	RequestFinished(e EngineRef, req ReqContext, now Time) []Action
	// ScheduleEnd is the engine's notice that its scheduler finished a step's schedule
	// (OffloadingManager.on_schedule_end), the last store call of the step: a store that sends
	// work at a step's end (as a connector sends a remote fetch) does it here, and says how long
	// it held the scheduler.
	ScheduleEnd(e EngineRef, now Time) (SchedulerCost, []Action)
	// FlowLanded reports that a flow this store started has moved its last byte.
	FlowLanded(f FlowID, now Time) []Action
	// TakeEvents returns the events since the last call for keys the engine stored, and forgets
	// them.
	TakeEvents(e EngineRef) []StoreEvent
	// Metrics returns the store's exported series as of now; the simulator copies them into its
	// report.
	Metrics(now Time) engine.Metrics
}

// Site is one node a deployment runs a plugin's stores on, with the links of that node a store's
// flows may cross. The links' IDs and rates are the simulator's, so a store's flows share
// capacity with the simulator's own on them.
type Site struct {
	Node plan.Endpoint
	// Host is each GPU's link to host memory, by GPU ordinal.
	Host []kernel.LinkUse
	// NICEgress and NICIngress are the node's network links; zero-valued on a one-node cluster.
	NICEgress, NICIngress kernel.LinkUse
}

// Config is what a plugin is built with.
type Config struct {
	// Options are the deployment's options for the plugin, as YAML, held unopened by the
	// simulator; the plugin decodes and validates them.
	Options []byte
	// Sites are the nodes the plugin's stores run on.
	Sites []Site
	// Seed is the plugin's random seed, derived from the run's.
	Seed int64
	// Peer resolves an engine's address, as the router names endpoints ("host:port", or the
	// host alone), to the engine, as a real store resolves a peer through the cluster's own
	// directory. It answers for engines attached to any plugin of the run, from the first call
	// after Attach; nil when the run has none to resolve.
	Peer func(addr string) (EngineRef, bool)
}

// Plugin is one run's set of stores of one kind. A plugin's stores may arm work in one another (a
// requester's fetch arms its responder's), so the simulator keeps one timer per plugin, not per
// store: after any call into one of its stores, and after each of its wakes, it asks the plugin
// for its next wake, and the plugin finds which of its stores are due when woken.
type Plugin interface {
	// Attach assigns an engine to the store that serves it, before the run starts. An engine on a
	// node with no site, or one the plugin cannot serve, is an error.
	Attach(e EngineRef, at EngineSite, layout KVLayout) (Store, error)
	// Stores returns every store, in a fixed order.
	Stores() []Store
	// NextWake is the earliest instant at which any of the plugin's stores may change state
	// without another call; false means none. After a wake at t the answer is strictly after t.
	// After an engine call at now it is no earlier than now: work due at now that a call makes
	// ready runs inside that call, so the plugin is woken at most once more at that instant.
	NextWake(now Time) (Time, bool)
	// Wake runs what is due at now in every store of the plugin, and returns each store's
	// actions, in the order of Stores.
	Wake(now Time) []StoreActions
	// Manifest is what the plugin states about itself and the store it models (Manifest); the
	// simulator copies it into the Result.
	Manifest() Manifest
	// HostBytes is the host memory the plugin's stores on node hold, in bytes: every store
	// process on the node, whatever socket or NUMA domain it uses (the simulator sees no
	// sockets). 0 for a node with no site. It holds the store's tier, which an engine plans as
	// its cpu_dram offload tier, so the simulator counts that tier once, here (SUB-14).
	HostBytes(node plan.Endpoint) int64
}

// StoreActions are the actions one store returned from a plugin's Wake.
type StoreActions struct {
	Store   Store
	Actions []Action
}

// Handle is a store as an engine reaches it: the engine-facing half of the calls, bound to the
// engine. The simulator implements it; the actions a call returns go to the simulator, not to the
// engine.
type Handle interface {
	Lookup(req ReqContext, keys []Key, now Time) ([]LookupResult, SchedulerCost)
	BeginLoad(job Job, now Time)
	BeginStore(job Job, now Time) (accepted []Key, cost SchedulerCost)
	Touch(req ReqContext, keys []Key, now Time)
	RequestFinished(req ReqContext, now Time)
	ScheduleEnd(now Time) SchedulerCost
	TakeEvents() []StoreEvent
}

// Engine is implemented by an engine model that can reach an external store. The simulator calls
// StoreLayout, then UseStore with the store serving the engine and the registration it came from,
// before the engine's first Schedule. An engine whose configuration names a store's spec and is
// never given one refuses to run, because loading nothing would misprice every hit.
//
// The engine adds the SchedulerCost of every Lookup and BeginStore it makes while scheduling a
// batch to that batch's step time, as time its scheduler spent before the forward pass.
type Engine interface {
	StoreLayout() (KVLayout, error)
	UseStore(r Registration, h Handle) error
}

// Registration is a plugin as a build of the simulator knows it.
type Registration struct {
	// Name is the plugin's name in a deployment's kv_stores block.
	Name string
	// SpecName and SpecModulePath are the offloading spec the plugin stands for, as an engine's
	// configuration names it (for vLLM, kv_connector_extra_config's spec_name and
	// spec_module_path), so the real deployment's configuration selects it unchanged.
	SpecName, SpecModulePath string
	// New builds the run's stores.
	New func(Config) (Plugin, error)
}

var (
	mu       sync.Mutex
	registry = map[string]Registration{}
)

// Register adds a plugin to this build. It is called from a plugin package's init; a second
// registration of a name, or one with no name, spec or constructor, panics, since the build is
// wrong.
func Register(r Registration) {
	if r.Name == "" || r.SpecName == "" || r.New == nil {
		panic(fmt.Sprintf("kvstore: registration %+v needs a name, a spec name and a constructor", r))
	}
	mu.Lock()
	defer mu.Unlock()
	if _, dup := registry[r.Name]; dup {
		panic(fmt.Sprintf("kvstore: plugin %q registered twice", r.Name))
	}
	registry[r.Name] = r
}

// Lookup returns the registration of a plugin name.
func Lookup(name string) (Registration, bool) {
	mu.Lock()
	defer mu.Unlock()
	r, ok := registry[name]
	return r, ok
}

// BySpec returns the registration whose spec an engine configuration names. A spec module path
// that is empty in the registration matches any; otherwise both must match.
func BySpec(specName, specModulePath string) (Registration, bool) {
	mu.Lock()
	defer mu.Unlock()
	for _, n := range sortedNames() {
		r := registry[n]
		if r.SpecName == specName && (r.SpecModulePath == "" || r.SpecModulePath == specModulePath) {
			return r, true
		}
	}
	return Registration{}, false
}

// Registered returns every registration, by name.
func Registered() []Registration {
	mu.Lock()
	defer mu.Unlock()
	var out []Registration
	for _, n := range sortedNames() {
		out = append(out, registry[n])
	}
	return out
}

func sortedNames() []string {
	names := make([]string, 0, len(registry))
	for n := range registry {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

// ErrNoStore is returned by an engine whose configuration names a store's spec when no store was
// given to it.
var ErrNoStore = errors.New("kvstore: the configuration names an external store and none was given")

// Validate reports a job no store can run: one with no ID or transfer, no keys, a key twice, or a
// negative payload.
func (j Job) Validate() error {
	if j.ID == 0 || j.Transfer == 0 {
		return fmt.Errorf("kvstore: job (ID %d, transfer %d) lacks an ID or a transfer", j.ID, j.Transfer)
	}
	if len(j.Keys) == 0 {
		return fmt.Errorf("kvstore: job %d has no keys", j.ID)
	}
	if j.Bytes < 0 {
		return fmt.Errorf("kvstore: job %d has %d bytes", j.ID, j.Bytes)
	}
	seen := make(map[Key]bool, len(j.Keys))
	for _, k := range j.Keys {
		if seen[k] {
			return fmt.Errorf("kvstore: job %d names a key twice", j.ID)
		}
		seen[k] = true
	}
	return nil
}

// Validate reports a layout no store can size: a non-positive unit, block count, block or rank
// count.
func (l KVLayout) Validate() error {
	if l.KeyBytes <= 0 || l.BlocksPerKey <= 0 || l.TokensPerBlock <= 0 || l.Ranks <= 0 {
		return fmt.Errorf("kvstore: layout %+v: every field is positive", l)
	}
	return nil
}
