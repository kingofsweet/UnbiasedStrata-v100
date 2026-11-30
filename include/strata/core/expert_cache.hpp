// include/strata/core/expert_cache.hpp - R4: the VRAM-resident expert tier.
//
// **WHY THIS EXISTS, IN ONE PARAGRAPH.** The CPU expert pool is the engine's largest single cost: measured,
// **663.6 MB of expert bytes per token at ~40 GB/s = 16.2 ms**, on a token of ~53 ms, and `test_expert_pool`
// says the pipeline hides **1.055 ms of 19.035** - the CPU work is 96% exposed because the residual chain is
// strictly serial. The only way past it is to stop reading those bytes: put some of the 48 x 512 experts in
// VRAM and let the GPU compute them, so the CPU reads only the misses.
//
// **THE DESIGN IS SIZED AGAINST MEASUREMENTS, NOT AGAINST THE PLAN'S ASSUMPTIONS.**
//
//   * `h_expert` at 4,105 slots, **ten-fold leave-one-out: 0.6447 [0.6110, 0.6750]** (`tools/routing_kfold.py`).
//     The 0.6573 the README published is in-sample and 0.4720 measured a single-prompt CORPUS, not the metric.
//   * VRAM, measured on a live run rather than at startup: **6414 MiB free** with the engine at steady state,
//     against **5413 MiB** for 4,105 slots. It fits, with ~1 GB spare. `strata-device`'s planner agrees and says
//     FITS, but the planner runs before the dense arena exists, so the live figure is the one that counts.
//   * `h_layer` held-out is **0.0456** - only 4.6% of (layer, token) pairs have all ten experts resident - so
//     this cannot be a per-layer grouped kernel and the three-way split is not an optimisation.
//
// **WHAT THIS FILE IS.** The SLOT STORAGE and the RESIDENCY TABLE: it allocates the VRAM, fills it from the host
// arena, and answers `(layer, expert) -> slot or -1`. It computes nothing itself: the GPU computes the experts it
// holds in the verify window's grouped kernels and the prompt path (the hit/miss split), and the CPU pool the rest.
// (Written when nothing consumed the slots yet and `--expert-cache` defaulted to 0; setup's configs use `auto`.)
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "strata/core/vmm.hpp"

namespace strata::core {

/// Where one expert's VRAM lives, or -1.  `int32_t` and not a bool because the slot index is what the kernel
/// needs, and a table that has to be re-derived from a bitmask is a table that will be re-derived differently
/// in the two places that use it.
inline constexpr int32_t kNotResident = -1;

/// v100opt tpcpusplit (Option B): the whole-expert socket ownership rule, in ONE place so the cache's
/// `cpu_owner` and the CPU-only parity bench compute the SAME thing and cannot drift apart.  By default
/// each layer's experts are partitioned into contiguous per-socket blocks (`(expert * nodes) / n_expert`,
/// e.g. 0..255 on node 0 and 256..511 on node 1) so the pinned expert arena and 2 MiB hugepages can be
/// `mbind`'d cleanly in 2 contiguous half-layer ranges per layer (96 VMAs instead of 24,576).
/// Set STRATA_CPU_OWNER_MOD=1 to restore round-robin `(layer * n_expert + expert) % nodes`.
inline int expert_cpu_owner(int64_t layer, int64_t expert, int64_t n_expert, int nodes) {
    if (nodes <= 0 || n_expert <= 0 || layer < 0 || expert < 0 || expert >= n_expert) return -1;
    static const bool use_mod = [] {
        const char* v = std::getenv("STRATA_CPU_OWNER_MOD");
        return v != nullptr && v[0] == '1';
    }();
    if (use_mod) return (int) ((layer * n_expert + expert) % (int64_t) nodes);
    return (int) ((expert * (int64_t) nodes) / n_expert);
}

/// **THE STATIC RESIDENCY PLAN, READ BACK FROM THE FILE `tools/make_profile.py` WROTE.**
///
/// `profile.bin` is `STRP`, then `version, n_layers, n_expert, slots, n_ranked`, then `n_ranked` `(layer,
/// expert)` pairs ranked by descending routing frequency, then a `n_layers x n_expert` frequency table.
///
/// **WHY A PROFILE AND NOT THE COMPULSORY-MISS POLICY THIS ENGINE ALREADY HAD.**  Compulsory-miss fills with
/// the first `S` DISTINCT experts the run happens to route, which on this workload is whatever the prompt
/// touched first - it measured `h = 0.4864`.  A profile ranked by frequency over a whole trace is what the
/// plan's `0.6447` refers to, and the CPU's half of the drain is linear in `h`, so the gap is worth about
/// 4 ms of drain.  The point of reading it from a file is that a profile built on ONE prompt can be scored on
/// ANOTHER, which is the only way to know whether it transfers.
///
/// The frequency table is not returned: it is the profile's own working, and the engine measures `h` by
/// running rather than by re-deriving what the file claims.
bool read_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                         std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err);

/// #477 (--expert-profile-save): what the adaptive tier learned, as a profile ranking EVERY (layer, expert) pair -
/// the experts resident in VRAM now first (where the swaps left the cache), then the rest; within each, by `heat`
/// (the routing the adaptive tier counted since the start, descending), then by `prior` (the profile the engine
/// started from: an expert this run never routed keeps its old place), then by index.  A start from it begins
/// where this one ended; one with more slots adds the hottest of the rest, one with fewer keeps the hottest.
/// `resident` and `heat`: n_layers x n_expert entries (`heat` may be empty: no counts, the prior decides).
std::vector<std::pair<int32_t, int32_t>> rank_learned_profile(int64_t n_layers, int64_t n_expert,
                                                              const std::vector<uint8_t>& resident,
                                                              const std::vector<double>& heat,
                                                              const std::vector<std::pair<int32_t, int32_t>>& prior);

/// #477: writes `ranked` in tools/make_profile.py's format, byte for byte: `STRP`, `1, n_layers, n_expert,
/// n_ranked, n_ranked` (uint32), the pairs (uint16 layer, uint16 expert), then the n_layers x n_expert int32 table
/// of each pair's rank (-1: not ranked).  Atomically: a `<path>.tmp` beside it, renamed over `path` once complete,
/// so a reader (the next start) never sees half a file.  False with `err` when it could not be written.
bool write_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                          const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err);

/// Free device memory for the expert cache.  On a unified memory system - one memory for the CPU and the GPU, such as
/// the DGX Spark (GB10); CUDA reports it as cudaDevAttrIntegrated - cudaMemGetInfo counts only MemFree, not the page cache - which, with the experts read from the GGUF in place, is mostly those
/// files' clean pages and gives way to a device allocation.  There the figure is MemAvailable less 6 GiB for the OS
/// and the engine's host side (STRATA_UMA_HEADROOM_GIB).  Elsewhere it is cudaMemGetInfo's.
size_t device_free_bytes();

/// One piece of an expert blob that lives contiguously in a source's own memory: `n` bytes at `p`, to land `at` bytes into the blob.
struct BlobPart { const uint8_t* p; uint64_t n; uint64_t at; };

class ExpertCache {
public:
    ExpertCache() = default;
    ~ExpertCache();
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    /// Allocates `n_slots * blob_bytes` of DEVICE memory and a `n_layers * n_expert` residency table, and
    /// **CHECKS THE ALLOCATION AGAINST WHAT THE CARD ACTUALLY HAS** rather than assuming the planner was right.
    /// A cache that silently allocates less than it was asked for would report a hit rate for slots it does
    /// not have, which is the shape of error this project keeps paying for.
    bool open(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes, std::string& err);
    /// Plan v0.3 P6: slots of the given sizes, back to back (a native pack's blobs differ per layer, and a
    /// profile-filled tier never moves an expert to another layer's slot, so each slot keeps its first size).
    bool open_sized(const std::vector<int64_t>& slot_bytes, int64_t n_layers, int64_t n_expert, std::string& err);
    /// Byte offset of each slot in the arena (null for uniform slots).
    const uint64_t* slot_offsets() const { return off_.empty() ? nullptr : off_.data(); }
    void close();

    bool valid() const { return base_ != nullptr; }
    /// The slots usable now: all of them, unless `shrink` gave the tail's VRAM back (#533) - then the ones wholly
    /// inside the VRAM still backed, always a prefix.  The prompt path's loan (the last slots) and every report
    /// follow this; `full_slots()` is what `open` allocated.
    int64_t slots() const { return live_slots_; }
    int64_t full_slots() const { return slots_; }
    /// Slots actually claimed.  Not the same as `slots()` - the cache does not evict, so a run that routes
    /// fewer distinct experts than there are slots leaves the rest empty.
    int64_t resident() const { return per_layer_ ? admitted_ : next_free_; }
    /// The bytes of `slots()` (all of the arena unless shrunk); `full_bytes()`: of every slot.
    int64_t bytes() const { return slot_end(live_slots_); }
    int64_t full_bytes() const { return slot_end(slots_); }
    double gib() const { return (double) bytes() / 1073741824.0; }

    /// **#533: HOT VRAM RESIZE, OPT-IN (--vram-elastic).**  With a segment size set before `open`/`open_sized`, the
    /// arena is one reserved address range backed by physical segments of that size (CUDA virtual memory
    /// management) instead of one cudaMalloc, so `shrink` can give the tail's VRAM back to the driver - for another
    /// program - and `grow` can take it again, while every slot keeps its address (the captured graphs, the verify
    /// plan's pointers and the prompt path's loan all hold addresses into it).  0 (the default): one cudaMalloc, as
    /// always.  CUDA only: a HIP build refuses it at open.  The slots past `slots()` after a shrink must hold no
    /// resident expert and no loan: the CALLER evicts them first (they become CPU misses).
    void set_segment_bytes(int64_t seg_bytes) { seg_req_ = seg_bytes > 0 ? seg_bytes : 0; }
    /// STRATA_MMQ_DIRECT: `open_sized` leaves at least `g` bytes of room after each slot's blob (the prompt MMQ
    /// reads a little past a down matrix when it reads an expert in its slot).  Set before opening, like
    /// `set_segment_bytes`; `close` keeps it.  0 (the default): no guard.  The uniform `open` ignores it, and so does
    /// the SYCL engine's open_sized (its slots then have no guard, and `slot_tail` finds no room).
    void set_slot_guard(int64_t g) { guard_req_ = g > 0 ? g : 0; }
    /// The guard the open slots were laid out with: what `open_sized` applied (0 for uniform slots, when closed, and
    /// on SYCL, whose open_sized applies none).
    int64_t slot_guard() const { return guard_; }
    /// A sized slot's arena bytes: the blob plus the guard, 256-byte aligned.
    static int64_t slot_stride(int64_t blob, int64_t guard = 0) { return (blob + guard + 255) / 256 * 256; }
    bool segmented() const { return !segs_.empty(); }
    int64_t segment_bytes() const { return seg_; }
    /// Bytes of the arena backed by VRAM now (a whole number of segments; the arena when not segmented).
    int64_t mapped_bytes() const;
    /// Unmaps every segment past the first `keep_bytes` (rounded UP to a segment boundary): `slots()` becomes the
    /// slots wholly inside what stays.  Waits for the device first.  False with `err` when not segmented or a driver
    /// call failed.
    bool shrink(int64_t keep_bytes, std::string& err);
    /// Maps segments again up to `want_bytes` (rounded DOWN to a segment, at most the arena; the last, shorter
    /// segment only when `want_bytes` covers the arena).  Stops at the first segment the driver cannot back (false,
    /// `err`: what was mapped by then stays).  The new slots are empty until the caller fills them.
    bool grow(int64_t want_bytes, std::string& err);
    /// The number of leading slots that fit wholly inside the first `bytes` bytes.
    int64_t slots_within(int64_t bytes) const;
    /// The bytes the first `n` slots span.
    int64_t bytes_of(int64_t n) const { return slot_end(n < 0 ? 0 : n > slots_ ? slots_ : n); }

    /// `(layer, expert)` -> slot index, or `kNotResident`.  Bounds-checked: a bad layer or expert returns
    /// `kNotResident` rather than reading whatever is adjacent in the table.
    int32_t slot_of(int64_t layer, int64_t expert) const;
    /// Claims the next free slot for `(layer, expert)`.  Returns the slot, or `kNotResident` when the cache is
    /// full - **it never evicts**, because eviction policy is a measured question (`R4.1`'s LFU-decay vs LRU
    /// sweep) and a placeholder policy would set the hit rate that everything downstream is then sized against.
    /// v100opt lavram: an expert already in flight as a PENDING read-ahead (reserved, H2D not landed) is NOT
    /// admitted a second time and NOT double-written - `admit` returns `kNotResident` (a miss this dispatch) so
    /// the pending copy is the only writer of that slot.  With the LA-VRAM arm off `pending_` is empty and this
    /// guard is inert: byte-identical to the pre-lavram path.
    int32_t admit(int64_t layer, int64_t expert);

    // ================= v100opt lavram: bounded pending read-ahead, publish only at arrival =================
    // Opt-in STRATA_LA_VRAM=1 (default OFF: nothing below is called and the file's behaviour is unchanged).
    // The state machine a normal `admit` lacks: `admit` PUBLISHES residency the moment it takes a slot, so a
    // dispatch that reads `slot_of` before the H2D copy has arrived reads a not-yet-written slot.  Here a slot
    // is RESERVED (`pending_`, residency_ still `kNotResident`), copied on a dedicated async stream with an
    // event, and PUBLISHED (residency_ set, the existing `slot_of` mechanism) only when `land_pending` sees the
    // event arrived.  No eviction/LRU in this milestone; slots are taken from the same cursor `admit` uses, so
    // `reserve_pending` and `admit` can never both claim the slot.
    static bool la_vram_enabled();               ///< reads STRATA_LA_VRAM once; default OFF
    void set_la_cap(int64_t cap) { la_cap_ = cap > 0 ? cap : 0; }   ///< bounded in-flight list size
    int64_t la_cap() const { return la_cap_; }
    /// Reserve a FREE slot for `(layer, expert)`, mark it PENDING (residency_ untouched), copy `host_blob` into
    /// it on the async LA stream and record an event.  Returns the reserved slot, or `kNotResident` on ANY
    /// conflict: already resident, already pending, cap reached, no free slot in the layer's range, or a bad
    /// blob/stream.  A `kNotResident` that was a real offer is counted as abandoned.
    int32_t reserve_pending(int64_t layer, int64_t expert, const uint8_t* host_blob, std::string& err,
                            int64_t bytes = 0);
    /// Non-blocking landing pass for ONE layer: `cudaEventQuery` each pending entry whose target layer is
    /// `layer`; if the event arrived, publish residency_ (so `slot_of` now returns it) and free the entry.
    /// Never blocks, never reads a slot that has not landed.  Returns how many were published this pass; when
    /// `out_experts` is given (capacity `out_cap`), the expert ids published are copied there so a caller can
    /// count exactly which just-published experts a dispatch then served (`la_used`).
    int32_t land_pending(int64_t layer, std::string& err, int32_t* out_experts = nullptr, int out_cap = 0);
    bool has_pending(int64_t layer, int64_t expert) const;
    /// Count landed read-ahead experts a dispatch then actually served from VRAM (the `used` counter).  The
    /// caller (the dispatch arm) decides what counts: this method only advances the counter.
    void note_la_used(int64_t n);
    int64_t la_requested() const { return la_requested_; }   ///< offers that took a slot (reserve_pending ok)
    int64_t la_issued() const { return la_issued_; }         ///< H2D copies actually launched
    int64_t la_arrived() const { return la_arrived_; }       ///< landings observed (published residency_)
    int64_t la_used() const { return la_used_; }             ///< landed entries a dispatch served
    int64_t la_cancelled() const { return la_cancelled_; }   ///< offers abandoned (no slot / cap / conflict)
    int64_t la_bytes() const { return la_bytes_; }           ///< bytes of the copies launched
    /// Still-pending entries for a layer (a dispatch may abandon them: counted on `close`).
    int64_t la_pending_now() const { return (int64_t) la_inflight_.size(); }

    /// Publish a same-layer replacement after its slot copy has completed.
    void replace(int64_t layer, int32_t old_expert, int32_t new_expert) {
        auto& old = residency_[(size_t) layer * n_expert_ + old_expert];
        residency_[(size_t) layer * n_expert_ + new_expert] = old;
        old = kNotResident;
    }

    // ============ v100opt tparena: caller-side replacement (default OFF, inert) ============
    // The cache still never evicts on its own (the measured question it refuses to pre-empt).  But a caller
    // that HAS a policy (the TP tier's heat swap, modelled on `RemoteExpertOpt::adapt`: copy the new expert
    // into the victim's slot, then `replace` to publish) needs the victim's slot to become claimable again.
    // `release_slot` hands it to the per-layer reclaim list `land_pending`/`reserve_pending` already use, and
    // `set_reclaim_admission(true)` lets a per-layer `admit` pop from that list before giving up.  With the
    // flag off nothing calls either and `admit` is byte-identical to the pre-tparena path.
    /// Free the slot `(layer, expert)` holds: residency becomes `kNotResident` and the slot joins this layer's
    /// reclaim list.  False for an out-of-range pair, a non-resident pair, or a pair whose read-ahead is in
    /// flight (`reserve_pending` owns it).  The slot's bytes stay stale until the caller fills them: the caller
    /// must copy the replacement in BEFORE calling `replace`, exactly the `RemoteExpertOpt::adapt` order.
    bool release_slot(int64_t layer, int32_t expert);
    void set_reclaim_admission(bool on) { reclaim_admit_ = on; }
    bool reclaim_admission() const { return reclaim_admit_; }
    /// Slots released by `release_slot` (the swap arm's eviction counter for its report).
    int64_t released() const { return released_; }

    /// **R4.2g: GIVE EACH LAYER ITS OWN SLOTS.  ROUND 328 MEASURED WHY THE GLOBAL FORM CANNOT WORK.**
    ///
    /// `admit`'s original policy hands out slots in ARRIVAL ORDER from one counter shared by every layer
    /// (`if (next_free_ >= slots_) return kNotResident;`).  A position looks at 10 experts in each of 48
    /// layers, so the first `n_slots` distinct (layer, expert) pairs are **about 26 layers of POSITION 0** -
    /// the cache fills entirely inside the first position it ever sees and never changes again, so hits are
    /// confined to those few layers for the rest of the run.
    ///
    /// Measured, `--expert-cache 256`: **1781 of 60000 = 2.97%**.  `Memory/cache_allocation.py` scores the
    /// same run's routing and says **8 slots per layer is worth 21.4%** and 64 is worth **70.4%**.  The cache
    /// was never short of capacity - it was handing all of it to two layers.
    ///
    /// With this on, layer `l` may only use slots `[l*q, (l+1)*q)` where `q = slots()/n_layers`, the last
    /// layer taking the remainder.  **EVICTION IS STILL ABSENT** - the property the comment above calls
    /// deliberate is preserved exactly; only WHICH slot a layer may take changes.  Default off, so every
    /// caller that predates this flag is bit-for-bit unaffected.
    void set_per_layer_admission(bool on) { per_layer_ = on; }
    bool per_layer_admission() const { return per_layer_; }
    /// The slot range layer `l` may admit into under per-layer admission.  Exposed so a test can check it.
    void layer_slot_range(int64_t layer, int64_t& lo, int64_t& hi) const;

    // ============ v100opt tpcpusplit (Option B): whole experts split across the two CPU sockets ============
    // Opt-in STRATA_TP_CPU_SPLIT=1 (default OFF: nothing below is built and the file's behaviour is
    // byte-identical to the pre-tpcpusplit cache).  The two sockets each own WHOLE experts in their own RAM
    // (the plan's Option B: 'each CPU has whole experts in RAM; when an expert misses, the CPU that owns it
    // computes it entirely; the result is then split for the two GPUs').  The cache answers WHICH socket owns
    // a (layer, expert) so the CPU-miss dispatch runs on the owning socket instead of the default one.
    // It is a residency-side ownership TABLE only: it changes no slot layout, no admit, no fill, no residency_
    // publication - the slot machinery above is untouched.  Built lazily on the first cpu_owner() call, so the
    // default OFF path (no cpu_owner call) allocates nothing and is unaffected.
    static bool tpcpusplit_enabled();          ///< reads STRATA_TP_CPU_SPLIT once; default OFF
    static int  tpcpusplit_nodes();            ///< sockets to spread over: STRATA_TP_CPU_NODES (1..64), default 2
    /// The sockets this cache spreads experts over (0 when the option is OFF).
    int cpu_nodes() const { return cpu_nodes_; }
    /// Which socket computes this expert's CPU-miss (0..cpu_nodes()-1), or -1 when the option is OFF or the
    /// indices are out of range.  A WHOLE expert lives on exactly one socket: its result rows are then split
    /// between the two card halves downstream, never re-summed per card.
    int cpu_owner(int64_t layer, int64_t expert);
    /// How many experts of the table fall on `node` (0 when the option is OFF).  Exposed so a test can check the
    /// distribution is balanced.
    int64_t cpu_owned_experts(int node);
    /// v100opt tpcpusplit: set the ownership-table dimensions WITHOUT allocating the VRAM arena, so a CPU-only
    /// caller (a host parity bench, or a TP setup layer that needs owners before the tier) can ask `cpu_owner`
    /// without `open()`.  Default OFF: a no-op (dims untouched, byte-identical).  On: only the ownership table is
    /// sized (built lazily by `cpu_owner`); no cudaMalloc, no residency change.
    void configure_ownership(int64_t n_layers, int64_t n_expert);

    /// v100opt lavram: the dedicated LA copy stream (null until the first reserve_pending).  Handed out as void*
    /// so a caller can pair a blob with `ExpertSource::note_async_read` (#1237: a pinned stage buffer must not
    /// be recycled under an in-flight copy) without this header carrying a CUDA type.
    void* la_stream() const { return la_stream_; }

    /// The device address of one slot.
    uint8_t* device_slot(int32_t slot);
    const uint8_t* device_slot(int32_t slot) const;

    /// Copies `(layer, expert)`'s blob from `host_blob` into `slot` on `stream`.  Asynchronous: the caller
    /// orders it.  Returns false if the indices are out of range rather than reading past the arena.
    /// `bytes` (plan v0.3 P6): the blob's own size when it is smaller than the slot (a native pack); 0 = the slot.
    bool fill_slot(int32_t slot, const uint8_t* host_blob, void* stream, std::string& err, int64_t bytes = 0);

    /// **THE SAME COPY, BUT BLOCKING, AND THE PROFILE FILL NEEDS IT.**  `fill_slot` is asynchronous because on
    /// the token path the fill and the kernel that reads it are ordered by one stream and waiting would be a
    /// synchronisation per layer.  At STARTUP there is no such ordering to lean on: the source is pageable host
    /// memory, `verify_slot` reads the slot back on the LEGACY stream, and a legacy-stream copy is not ordered
    /// against a `cudaStreamNonBlocking` one.  The first version used the async form and `verify_slot` refused
    /// the whole run with "slot 0 differs from the arena at byte 0" - which is the check doing its job.
    bool fill_slot_blocking(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);
    /// perf-review D-4: `fill_slot_blocking`'s copy on the same (legacy) stream, but queued: many slots are refilled
    /// with one `sync_queued` at the end instead of a wait per slot. Same ordering against earlier work, same bytes.
    bool fill_slot_queued(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);
    /// `fill_slot_queued` for a blob that is not in one piece: each `parts[i].n` bytes at `parts[i].p` go to byte `parts[i].at`
    /// of the slot (the pieces tile the blob).  Same queue, same `sync_queued`.
    bool fill_slot_queued_parts(int32_t slot, const BlobPart* parts, int n, std::string& err);
    bool sync_queued(std::string& err);

    /// Reads `slot` back to the host and compares it to `host_blob`, byte for byte.  **THE ONLY THING THAT SAYS
    /// THE CACHE HOLDS THE EXPERT IT CLAIMS TO.**  A slot table that is right about indices and wrong about
    /// bytes produces a plausible token, which is exactly the failure this project has paid for most often.
    bool verify_slot(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);

    /// Slots filled so far, for the startup report.
    int64_t fills() const { return fills_; }

    /// The elastic K/V (--kv-grow): the arena in a VMM range (vmm.hpp) instead of one cudaMalloc, so the K/V can take
    /// single chunks of it and give them back. Applies to the next `open`; ignored where VMM is not available.
    static void set_vmm(bool enabled);
    /// The arena's range (null: one cudaMalloc).
    VmmRange* vmm_range() { return vmm_.get(); }
    /// Byte offset of slot `s` in the arena (s == slots(): the end).
    uint64_t slot_offset(int64_t s) const { return off_.empty() ? (uint64_t) s * (uint64_t) blob_ : off_[(size_t) s]; }
    /// The arena bytes of slot `s` (its blob, any slack and the guard).
    uint64_t slot_room(int32_t s) const { return slot_offset(s + 1) - slot_offset(s); }
    /// STRATA_MMQ_DIRECT: the address `blob` bytes into slot `s` when the slot has room for `need` more bytes there
    /// (null otherwise, or for a bad slot).  Uniform slots too: their stride is the largest blob.
    uint8_t* slot_tail(int32_t s, uint64_t blob, uint64_t need) const {
        if (s < 0 || s >= slots_ || base_ == nullptr) return nullptr;
        return slot_room(s) >= blob + need ? base_ + slot_offset(s) + blob : nullptr;
    }

private:
#if defined(STRATA_USE_HIP)
    bool ensure_blocking_staging(std::size_t bytes, std::string& err);
    uint8_t* blocking_staging_ = nullptr;
    std::size_t blocking_staging_bytes_ = 0;
#endif
    int64_t slot_end(int64_t n) const { return off_.empty() ? n * blob_ : (int64_t) off_[(size_t) n]; }
    bool open_segmented(uint64_t want, std::string& err);
    void release_segmented();
    uint8_t* base_ = nullptr;
    int64_t live_slots_ = 0;            ///< #533: slots() - all of them unless shrunk
    int64_t seg_req_ = 0;               ///< #533: the segment size asked for (0: one cudaMalloc)
    int64_t guard_req_ = 0;             ///< STRATA_MMQ_DIRECT: bytes kept after each sized slot's blob (set_slot_guard)
    int64_t guard_ = 0;                 ///< ...the guard open_sized applied to the open slots (0: none)
    int64_t seg_ = 0;                   ///< #533: the segment size used (a multiple of the driver's granularity)
    uint64_t reserved_ = 0;             ///< #533: the reserved address range's size
    std::vector<unsigned long long> segs_;   ///< #533: each segment's physical handle (0: unmapped)
    std::vector<int64_t> seg_size_;     ///< #533: each segment's size (the last one may be shorter)
    int64_t mapped_segs_ = 0;           ///< #533: segments [0, mapped_segs_) are backed
    std::unique_ptr<VmmRange> vmm_;    ///< the arena's range when it is in VMM (set_vmm)
    std::vector<int32_t> residency_;   ///< [n_layers * n_expert] -> slot or kNotResident
    int64_t slots_ = 0;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    int64_t blob_ = 0;
    int64_t next_free_ = 0;
    int64_t fills_ = 0;
    /// R4.2g.  `per_layer_` off (the default) leaves `next_free_` as the only admission counter, so the
    /// pre-existing path is untouched.
    bool per_layer_ = false;
    std::vector<int32_t> layer_next_;   ///< [n_layers] -> that layer's next free slot
    std::vector<uint64_t> off_;         ///< plan v0.3 P6: slot offsets (slots + 1 entries) when sized
    int64_t admitted_ = 0;
    // v100opt tparena (default OFF, inert): the reclaim-admission flag and the eviction counter of the
    // caller-side swap policy (see release_slot).  reclaim_admit_ off = `admit` never pops a reclaim entry.
    bool reclaim_admit_ = false;
    int64_t released_ = 0;
    // v100opt tpcpusplit (default OFF, inert): the whole-expert socket ownership table, built lazily on the
    // first cpu_owner() call only when the option is on.  [n_layers * n_expert] -> 0..cpu_nodes_-1.  Empty and
    // cpu_nodes_ == 0 while OFF, so the default path holds nothing extra and no behaviour changes.
    std::vector<int32_t> cpu_owner_;    ///< [n_layers * n_expert] -> owning socket, or -1 while OFF
    int cpu_nodes_ = 0;                 ///< sockets spread over (0: option OFF)
    std::vector<int64_t> cpu_counts_;   ///< [cpu_nodes_] -> experts owned per socket (for the balance report)

    // ================= v100opt lavram: the pending read-ahead state (default OFF, inert) =================
    // `pending_` is the RESERVATION table (n_layers x n_expert: reserved slot or kNotResident).  While an entry
    // is pending its `residency_` cell stays kNotResident - that is the whole point: `slot_of` cannot name a slot
    // whose H2D copy has not arrived.  On landing the entry is PUBLISHED: residency_[at] = slot, pending_[at] =
    // kNotResident - through the existing `slot_of` mechanism, no second publication path.
    struct LaInFlight {
        int64_t layer;
        int64_t expert;
        int32_t slot;
        void* event;      // a cudaEvent_t; void* so this header keeps carrying no CUDA type
    };
    std::vector<int32_t> pending_;               // [n_layers * n_expert] -> reserved slot or kNotResident
    std::vector<LaInFlight> la_inflight_;        // the bounded in-flight list (size <= la_cap_)
    std::vector<std::vector<int32_t>> la_reclaim_;  // per-layer: slots freed when a pending copy was cancelled
    void* la_stream_ = nullptr;                  // the dedicated LA copy stream, created lazily (void*: no CUDA type here)
    int64_t la_cap_ = 8;                         // the bounded in-flight list (this milestone's K)
    int64_t la_requested_ = 0;                   ///< offers that took a slot
    int64_t la_issued_ = 0;                      ///< H2D copies actually launched
    int64_t la_arrived_ = 0;                     ///< copies whose arrival was observed (residency_ published)
    int64_t la_used_ = 0;                        ///< landed entries a dispatch then served
    int64_t la_cancelled_ = 0;                   ///< offers abandoned: no slot, cap reached, or a publication conflict
    int64_t la_bytes_ = 0;                       ///< bytes of the launched copies
};

}  // namespace strata::core
