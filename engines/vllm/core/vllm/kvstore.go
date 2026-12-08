// Original to blis-vllm.

package vllm

import (
	"encoding/binary"
	"fmt"
	"slices"
	"strconv"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/kvstore"

	"github.com/inference-sim/inference-sim/engines/vllm/core/connector/offloading"
	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
)

// An external KV store through the OffloadingConnector (contracts/engine/kvstore).
//
// vLLM builds the OffloadingConnector's spec by spec_name, importing it from spec_module_path when
// the release does not register the name (vllm/v1/kv_offload/factory.py:30-51@4ba787ec). A spec a
// plugin registered in this build stands for (kvstore.BySpec) is not refused as code_not_visible:
// the engine builds the connector with storeAdapter as the spec's OffloadingManager, supplied
// through offloading.Config.Manager, so the connector's scheduler side is unchanged, and the
// adapter forwards each manager call the scheduler makes to the store's Handle, which the
// simulator gives the engine with UseStore before its first Schedule. A spec no plugin stands for
// is refused as before.
//
// Each job the scheduler submits is still reported as a Transfer among the batch's
// TransfersStarted, and is also begun at the store with the transfer's ID as its job ID: a load
// when the transfer is reported (started), a store when prepare_store asks the manager which keys
// it takes (PrepareStore), since that is where vLLM's manager answers, and the transfer ID is
// assigned there. The simulator reports the transfer done when the store completes the job, and
// the outcome reaches the scheduler with the next applied output, as for the CPU tier (offload.go).
// The transfer's Move names the store's memory tier as the catalog's cpu_dram (offloadTiers), and
// its Tier label is the plugin's name.

// storeSpec is the registration a spec stands for when the release does not register the spec
// itself; false for an in-tree spec or a spec no plugin of this build stands for.
func storeSpec(spec, modulePath string) (kvstore.Registration, bool) {
	if spec == "" || slices.Contains(registeredSpecs, spec) {
		return kvstore.Registration{}, false
	}
	return kvstore.BySpec(spec, modulePath)
}

// storeAdapter is a registered spec's OffloadingManager over an external store's Handle. It
// decides nothing: every answer is the store's. The scheduler's chunk ids of its keys are
// synthetic, one per key while a job in flight names it, so its bookkeeping stays that of a
// manager whose chunks the scheduler never reads.
type storeAdapter struct {
	reg    kvstore.Registration
	h      kvstore.Handle
	o      *offload
	s      *sched.Scheduler
	layout kvstore.KVLayout
	// now is the instant of the engine call the manager call is part of.
	now engine.Time
	// cost is the SchedulerCost of the store calls since the last schedule took it, as a batch's
	// step time (Engine.chargeStore) or as a hold on the scheduler (Engine.holdStore).
	cost engine.Duration
	// ids are the synthetic chunk ids of the keys jobs in flight name, keyOf their inverse, and
	// refs how many jobs in flight name each key; nextID is the next id, never reused.
	ids    map[offloading.Key]int
	keyOf  map[int]offloading.Key
	refs   map[offloading.Key]int
	nextID int
	// loads and stores are the jobs prepared since the last schedule's metadata was reported, in
	// the order the scheduler made them, which is its metadata's order (started).
	loads  []preparedJob
	stores []preparedJob
	// events is whether the engine publishes KV events; meta the payload of each key it stored,
	// kept until the store reports the key removed.
	events bool
	meta   map[offloading.Key]keyMeta
	// hashScale is a GPU block's hashes at the scheduler's hash block size, hashesPerKey a key's;
	// kvGroups the engine's KV cache group of each offloaded group.
	hashScale, hashesPerKey int
	kvGroups                []int
}

// preparedJob is a job the scheduler prepared: its request, its keys and their chunk ids, and for
// a store the transfer ID it was begun under.
type preparedJob struct {
	req  kvstore.ReqContext
	keys []offloading.Key
	ids  []int
	id   engine.TransferID
}

// keyMeta is what a key's KV events report: its GPU blocks' hashes, the hash before them, their
// tokens a block each, its group and the request's adapter (OffloadingEventsTracker's
// _OffloadEventMetadata, vllm/distributed/kv_transfer/kv_connector/v1/offloading/events.py:82-97
// @4ba787ec).
type keyMeta struct {
	hashes [][]byte
	parent []byte
	tokens [][]int32
	group  int
	lora   int
	name   string
}

func newStoreAdapter(reg kvstore.Registration, s *sched.Scheduler, layout kvstore.KVLayout, kvGroups []int) *storeAdapter {
	scale := max(layout.TokensPerBlock/s.KV.HashBlockSize(), 1)
	return &storeAdapter{reg: reg, s: s, layout: layout, ids: map[offloading.Key]int{}, keyOf: map[int]offloading.Key{},
		refs: map[offloading.Key]int{}, meta: map[offloading.Key]keyMeta{}, hashScale: scale,
		hashesPerKey: scale * layout.BlocksPerKey, kvGroups: kvGroups}
}

func reqContext(a *offloading.Access) kvstore.ReqContext {
	return kvstore.ReqContext{ID: a.ReqID(), Params: a.Params()}
}

func storeKeys(keys []offloading.Key) []kvstore.Key {
	out := make([]kvstore.Key, len(keys))
	for i, k := range keys {
		out[i] = kvstore.Key(k)
	}
	return out
}

// jobBytes is a job's payload on the engine's GPUs: each key's unit on every rank.
func (a *storeAdapter) jobBytes(keys int) int64 {
	return int64(keys) * a.layout.KeyBytes * int64(a.layout.Ranks)
}

// hold gives each key its chunk id, a new one for a key no job in flight names, and counts the job.
func (a *storeAdapter) hold(keys []offloading.Key) []int {
	ids := make([]int, len(keys))
	for i, k := range keys {
		id, ok := a.ids[k]
		if !ok {
			id = a.nextID
			a.nextID++
			a.ids[k], a.keyOf[id] = id, k
		}
		a.refs[k]++
		ids[i] = id
	}
	return ids
}

// release ends a job's hold on its keys.
func (a *storeAdapter) release(keys []offloading.Key) {
	for _, k := range keys {
		if a.refs[k]--; a.refs[k] <= 0 {
			delete(a.keyOf, a.ids[k])
			delete(a.ids, k)
			delete(a.refs, k)
		}
	}
}

// OnNewRequest is on_new_request: the store offloads the chunks a request computes (CHUNK_LEVEL,
// the default, vllm/v1/kv_offload/base.py:130-137@4ba787ec). The contract carries no policy.
func (a *storeAdapter) OnNewRequest(*offloading.Access) offloading.Policy {
	return offloading.ChunkLevel
}

// Lookup is lookup, the store's answer for the key.
func (a *storeAdapter) Lookup(k offloading.Key, acc *offloading.Access) offloading.LookupResult {
	if a.h == nil {
		return offloading.Miss
	}
	res, cost := a.h.Lookup(reqContext(acc), []kvstore.Key{kvstore.Key(k)}, a.now)
	a.cost += cost
	if len(res) != 1 {
		panic(fmt.Sprintf("vllm: store %s answered %d results for one key", a.reg.Name, len(res)))
	}
	switch res[0] {
	case kvstore.Hit:
		return offloading.Hit
	case kvstore.HitPending:
		return offloading.HitPending
	case kvstore.Retry:
		return offloading.Retry
	}
	return offloading.Miss
}

// LoadSource is get_load_source: the store's memory tier is host memory (CacheHitSource.HOST).
func (a *storeAdapter) LoadSource(offloading.Key, *offloading.Access) string { return "HOST" }

// PrepareLoad is prepare_load: the keys' chunk ids. The store begins the load when its transfer
// is reported (started).
func (a *storeAdapter) PrepareLoad(keys []offloading.Key, acc *offloading.Access) []int {
	ids := a.hold(keys)
	a.loads = append(a.loads, preparedJob{req: reqContext(acc), keys: append([]offloading.Key(nil), keys...), ids: ids})
	a.record(keys, acc)
	return ids
}

// CompleteLoad is complete_load: the store learned of the job's end when it completed it.
func (a *storeAdapter) CompleteLoad(keys []offloading.Key, _ *offloading.Access) { a.release(keys) }

// PrepareStore is prepare_store: the store begins the job under the transfer ID the scheduler's
// job will be reported with, and takes the keys it accepts, in the scheduler's order. Nothing is
// evicted that the scheduler is told of, and the store never refuses the call as a whole.
func (a *storeAdapter) PrepareStore(keys []offloading.Key, acc *offloading.Access) ([]offloading.Key, []int, []offloading.Key, bool) {
	id := a.o.newID()
	if a.h == nil {
		a.o.void[id] = true
		return nil, nil, nil, true
	}
	job := kvstore.Job{Transfer: id, Request: reqContext(acc), Keys: storeKeys(keys), Bytes: a.jobBytes(len(keys))}
	accepted, cost := a.h.BeginStore(job, a.now)
	a.cost += cost
	take := make(map[kvstore.Key]bool, len(accepted))
	for _, k := range accepted {
		take[k] = true
	}
	var stored []offloading.Key
	for _, k := range keys {
		if take[kvstore.Key(k)] {
			stored = append(stored, k)
			delete(take, kvstore.Key(k))
		}
	}
	if len(take) > 0 {
		panic(fmt.Sprintf("vllm: store %s accepted keys the job of transfer %d did not offer", a.reg.Name, id))
	}
	if len(stored) == 0 {
		// No job follows: the scheduler advances past the keys, and the store's job is complete at
		// once with no CompleteJob (kvstore.Handle.BeginStore). A TransferDone for the ID all the
		// same changes nothing (offload.done).
		a.o.void[id] = true
		return nil, nil, nil, true
	}
	ids := a.hold(stored)
	a.stores = append(a.stores, preparedJob{req: job.Request, keys: stored, ids: ids, id: id})
	a.record(stored, acc)
	return stored, ids, nil, true
}

// CompleteStore is complete_store. A failed store's keys are the store's to forget; the scheduler
// is told the job ended either way, as the worker reports it.
func (a *storeAdapter) CompleteStore(keys []offloading.Key, _ *offloading.Access, _ bool) {
	a.release(keys)
}

// Touch is touch, forwarded. vLLM v0.33.0's connector scheduler never calls it
// (offloading/scheduler.py@4ba787ec), so neither does this one.
func (a *storeAdapter) Touch(keys []offloading.Key, acc *offloading.Access) {
	if a.h != nil {
		a.h.Touch(reqContext(acc), storeKeys(keys), a.now)
	}
}

// OnRequestFinished is on_request_finished.
func (a *storeAdapter) OnRequestFinished(acc *offloading.Access) {
	if a.h != nil {
		a.h.RequestFinished(reqContext(acc), a.now)
	}
}

// OnScheduleEnd is on_schedule_end, the last manager call of a step: the store's ScheduleEnd, where
// a store sends what it gathered in the step (as a connector sends a remote fetch). The scheduler
// waits on it, so its cost is charged as a Lookup's is: to the step's batch (chargeStore), or as a
// hold when the schedule ran nothing (holdStore).
func (a *storeAdapter) OnScheduleEnd(offloading.ScheduleEnd) {
	a.cost += a.h.ScheduleEnd(a.now)
}

// HasPendingWork is has_pending_work: the store's own work is the simulator's to wake, not the
// engine's (the scheduler's jobs in flight keep it stepping).
func (a *storeAdapter) HasPendingWork() bool { return false }

// TakeEvents is take_events: the store's events for the keys this engine stored.
func (a *storeAdapter) TakeEvents() []kvstore.StoreEvent {
	if a.h == nil {
		return nil
	}
	return a.h.TakeEvents()
}

var _ offloading.Manager = (*storeAdapter)(nil)

// record keeps the KV event payload of each key a request loads or stores, while the request is
// at hand (OffloadingEventsTracker.record_store and record_lookup, offloading/events.py:126-169
// @4ba787ec).
func (a *storeAdapter) record(keys []offloading.Key, acc *offloading.Access) {
	if !a.events {
		return
	}
	r := a.s.Request(acc.ReqID())
	if r == nil {
		return
	}
	hs := r.BlockHashes()
	var tokens []int64
	idx := map[offloading.Key]int{} // key -> its chunk index in the request
	for _, k := range keys {
		if _, seen := a.meta[k]; seen {
			continue
		}
		if len(idx) == 0 {
			for c := 0; (c+1)*a.hashesPerKey <= len(hs); c++ {
				for gi := range a.kvGroups {
					idx[offloading.MakeKey(hs[(c+1)*a.hashesPerKey-1], gi)] = c
				}
			}
		}
		c, ok := idx[k]
		if !ok {
			continue
		}
		g := a.kvGroups[k.Group()]
		if !a.s.KV.PrefixIndexable(uint32(g)) {
			continue
		}
		m := keyMeta{group: g, lora: r.LoRA, name: r.LoRAName}
		first := c * a.layout.BlocksPerKey
		if first > 0 {
			m.parent = hs[first*a.hashScale-1]
		}
		if tokens == nil {
			tokens = append(append(make([]int64, 0, r.NumTokens()), r.Prompt...), r.Output...)
		}
		for b := first; b < first+a.layout.BlocksPerKey; b++ {
			m.hashes = append(m.hashes, hs[(b+1)*a.hashScale-1])
			var ts []int32
			if hi := (b + 1) * a.layout.TokensPerBlock; hi <= len(tokens) {
				for _, t := range tokens[b*a.layout.TokensPerBlock : hi] {
					ts = append(ts, int32(t))
				}
			}
			m.tokens = append(m.tokens, ts)
		}
		a.meta[k] = m
	}
}

// kvEvents are the store's events since the last call as the engine's KV events, each tagged with
// the store's tier: a stored key as its GPU blocks, each with its parent, tokens and adapter, a
// removed key as its blocks' hashes, as OffloadingEventsTracker publishes them
// (offloading/events.py:254-280, 384-469@4ba787ec). A key of a group the engine does not publish (indexable)
// is dropped; a key whose payload the engine did not record is its own hash alone (the tracker's
// placeholder, :352-382).
func (a *storeAdapter) kvEvents() []engine.KVEvent {
	evs := a.TakeEvents()
	if !a.events {
		return nil
	}
	h := func(b []byte) string {
		if b == nil {
			return ""
		}
		return strconv.FormatUint(binary.BigEndian.Uint64(b[len(b)-8:]), 10)
	}
	var out []engine.KVEvent
	for _, ev := range evs {
		k := offloading.Key(ev.Key)
		if len(k) < 12 || k.Group() >= len(a.kvGroups) {
			continue
		}
		m, known := a.meta[k]
		if !known {
			g := a.kvGroups[k.Group()]
			if !a.s.KV.PrefixIndexable(uint32(g)) {
				continue
			}
			ke := engine.KVEvent{Removed: ev.Removed, Hash: h([]byte(k[:len(k)-4])), Tier: ev.Tier, GroupIdx: &g}
			if !ev.Removed {
				ke.SpecKind = "full_attention"
			}
			out = append(out, ke)
			continue
		}
		if ev.Removed {
			delete(a.meta, k)
		}
		parent := h(m.parent)
		for i, bh := range m.hashes {
			g := m.group
			ke := engine.KVEvent{Removed: ev.Removed, Hash: h(bh), Tier: ev.Tier, GroupIdx: &g}
			if !ev.Removed {
				ke.Parent, ke.SpecKind = parent, "full_attention"
				ke.Tokens = m.tokens[i]
				if m.name != "" {
					id := m.lora
					ke.LoRAID, ke.LoRAName = &id, m.name
				}
			}
			out = append(out, ke)
			parent = ke.Hash
		}
	}
	return out
}

// storeTransfer begins a job the scheduler's metadata reports at the store, under the transfer
// ID it is reported with: a store was begun when it was prepared, under the ID it carries; a load
// is begun now.
func (a *storeAdapter) storeTransfer(j offloading.Job, store bool) engine.TransferID {
	q := &a.loads
	if store {
		q = &a.stores
	}
	if len(*q) == 0 || (*q)[0].req.ID != j.Req || !slices.Equal((*q)[0].ids, j.CPU) {
		panic(fmt.Sprintf("vllm: offload job %d of %s is not the next one the store adapter prepared", j.ID, j.Req))
	}
	p := (*q)[0]
	*q = (*q)[1:]
	if store {
		return p.id
	}
	id := a.o.newID()
	if len(p.keys) > 0 && a.h != nil {
		a.h.BeginLoad(kvstore.Job{Transfer: id, Request: p.req, Keys: storeKeys(p.keys), Bytes: a.jobBytes(len(p.keys))}, a.now)
		a.o.owned[id] = true
	}
	return id
}

// StoreLayout is what the store an engine's configuration names needs of the engine's KV cache
// (kvstore.KVLayout): one offload key's bytes on one rank (one GPU block's KV bytes, over the
// offloaded groups as vLLM's worker_kv_bytes_per_block counts them, times blocks_per_chunk), the
// GPU blocks a key spans (blocks_per_chunk), a block's tokens and the engine's world size. A
// simulator calls it before UseStore, to attach the engine to its store; an engine whose
// configuration names no store's spec returns an error.
func (e *Engine) StoreLayout() (kvstore.KVLayout, error) {
	if e.off == nil || e.off.store == nil {
		return kvstore.KVLayout{}, fmt.Errorf("vllm: the engine's configuration names no external store's spec")
	}
	return e.off.store.layout, nil
}

// StoreRegistration is the plugin the engine's configuration names, false for none.
func (e *Engine) StoreRegistration() (kvstore.Registration, bool) {
	if e.off == nil || e.off.store == nil {
		return kvstore.Registration{}, false
	}
	return e.off.store.reg, true
}

// UseStore implements kvstore.Engine: the store that serves the engine, from the registration its
// configuration's spec names. It is refused for an engine whose configuration names no store's
// spec, for another plugin's registration, for no handle, and once a store was given.
func (e *Engine) UseStore(r kvstore.Registration, h kvstore.Handle) error {
	if e.off == nil || e.off.store == nil {
		return fmt.Errorf("vllm: UseStore(%s): the engine's configuration names no external store's spec", r.Name)
	}
	a := e.off.store
	switch {
	case h == nil:
		return fmt.Errorf("vllm: UseStore(%s): no handle", r.Name)
	case r.Name != a.reg.Name:
		return fmt.Errorf("vllm: UseStore(%s): the engine's spec %s is plugin %s's", r.Name, a.reg.SpecName, a.reg.Name)
	case a.h != nil:
		return fmt.Errorf("vllm: UseStore(%s): the engine was given its store already", r.Name)
	}
	a.h = h
	return nil
}

var _ kvstore.Engine = (*Engine)(nil)

// needsStore is kvstore.ErrNoStore for an engine whose configuration names a store's spec and
// that was given no store.
func (e *Engine) needsStore() error {
	if e.off != nil && e.off.store != nil && e.off.store.h == nil {
		return kvstore.ErrNoStore
	}
	return nil
}

// storeTick sets the store adapter's instant to that of the engine call that follows.
func (o *offload) storeTick(now engine.Time) {
	if o != nil && o.store != nil {
		o.store.now = max(o.store.now, now)
	}
}

// The store's SchedulerCost holds the engine's scheduler, as vLLM's scheduler thread is held in the
// connector's synchronous calls (get_num_new_matched_tokens and build_connector_meta call the
// manager's lookup and prepare_store inline, offloading/scheduler.py@4ba787ec), from the instant
// of the Schedule that made them. The cost a Schedule accrues is its own calls' and that of any
// calls made outside a schedule since the last one (at Add, at a Finish), which have no step of
// their own and hold the next schedule.
//
// chargeStore gives a batch that runs tokens, as it gets its ID, that cost: its forward pass starts
// after the scheduler returns, so StepTime adds it (and StageTimes adds it to the first stage).
// A zero cost leaves no record, so a store that charges nothing prices every step as before.
func (e *Engine) chargeStore(id engine.BatchID) {
	if e.off == nil || e.off.store == nil || e.off.store.cost == 0 {
		return
	}
	if e.schedCost == nil {
		e.schedCost = map[engine.BatchID]engine.Duration{}
	}
	e.schedCost[id] += e.off.store.cost
	e.off.store.cost = 0
}

// holdStore ends a schedule that ran nothing: the cost its store calls accrued holds the scheduler
// from now, so the engine schedules nothing, and asks no connector, before now plus the cost
// (Schedule returns an empty batch until then, and NextWake is its end). The cost is not carried to a
// later batch. A zero cost holds nothing.
func (e *Engine) holdStore(now engine.Time) {
	if e.off == nil || e.off.store == nil || e.off.store.cost == 0 {
		return
	}
	e.heldUntil = now + e.off.store.cost
	e.off.store.cost = 0
}
