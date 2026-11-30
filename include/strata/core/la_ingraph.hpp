// include/strata/core/la_ingraph.hpp - LA-INGRAPH: the prediction of layers l+1 and l+2 through their
// routers, recorded INSIDE layer l's own window graph from l's MoE input mixed_ (v100opt laingraph,
// spec-la-ingraph).  Measurement only.
//
// Opt-in only: with STRATA_LA_INGRAPH unset nothing here is allocated, nothing is launched, the counters
// stay empty and the engine is byte-identical to the reference binary.
//
// What it is: the two kernels LookaheadGpu already validated (la_gemv_kernel and la_topk_d_kernel,
// launched exactly as predict_topk launches them) applied to layer l's MoE input inside the window graph,
// with the ids and the window's epoch published into host-mapped memory - the doorbell's pattern
// (Verifier h_seq_/h_ids_, layer.cpp g_publish_kernel).  The CPU reads the table at the dispatch point of
// layer l, without a synchronization and without ever waiting for a prediction.
//
// What it is not: a copy-ahead, a Foresight contact, a read-back of the prediction into the computation,
// a new arithmetic kernel, or a consumer.  Nothing in the engine reads these ids; they exist to be counted.
//
// Lifetime without a global reset: every launched window carries a monotone epoch.  The CPU writes it into
// the mapped control word BEFORE cudaGraphLaunch; the in-graph publication kernel copies it into the
// layer's stamp row together with the ids.  A slot is classified against the stamp of the SAME window, so
// an older window's slot reads as stale and is never erased from under a window still in flight.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata { namespace core {

static const int kLaMaxRows = 8;         // strata::kernels::kVerifyMaxT: a verify window's rows
static const int kLaKmaxDefault = 32;    // spec-la-ingraph: top-k=32 on the existing device top-k path
static const int kLaKmaxBound = 64;      // LA_MAX_K in lookahead_gpu_kernels.cuh
static const int kLaProductionN = 512;   // the engine's production router width: the scratch is sized for it
static const int kLaStampStride = 4;     // per layer: [0] the layer's own window stamp, [1] target l+1, [2] target l+2

// Read when a Verifier configures its state (once per engine init, never per token or per dispatch): the
// milestone's meaning of default OFF is that the environment decides AT INIT, and an unset variable after
// that leaves an already configured state off exactly as it left it unconfigured.
inline bool la_ingraph_enabled() {
    const char* e = std::getenv("STRATA_LA_INGRAPH");
    return e != nullptr && std::atoi(e) != 0;
}
inline int la_ingraph_kmax() {
    const char* e = std::getenv("STRATA_LA_INGRAPH_K");
    const int k = e != nullptr ? std::atoi(e) : kLaKmaxDefault;
    return k >= 1 && k <= kLaKmaxBound ? k : kLaKmaxDefault;
}
inline bool la_ingraph_trace() {
    const char* e = std::getenv("STRATA_LA_INGRAPH_TRACE");
    return e != nullptr && std::atoi(e) != 0;
}
// Measurement horizon for the diagnostic read: how many lookahead targets this dispatch classifies.
// Default 1 (measure only l+1; the l+2 table stays allocated).  STRATA_LA_INGRAPH_HORIZONS=2 restores
// the original two-target read.  Out-of-range values fall back to 1.
inline int la_ingraph_horizons() {
    const char* e = std::getenv("STRATA_LA_INGRAPH_HORIZONS");
    const int h = e != nullptr ? std::atoi(e) : 1;
    return h >= 1 && h <= 2 ? h : 1;
}

// v100opt lacopy (LA-INGRAPH-COPY): the opt-in that connects the in-graph prediction to ANTICIPATED expert
// copies, beside (never inside) the LA-INGRAPH prediction arm.  Default OFF: with STRATA_LA_COPY unset nothing
// here is read or published and the engine is byte-identical.  STRATA_LA_COPY=1 alone is not enough: the copy
// also needs the in-graph predictor on (STRATA_LA_INGRAPH=1, d.la non-null) and the ForesightSwap allocated
// (STRATA_FS_SLOTS>0, d.fs non-null) - otherwise it is inert.
inline bool la_copy_enabled() {
    const char* e = std::getenv("STRATA_LA_COPY");
    return e != nullptr && std::atoi(e) != 0;
}
// Effective admission bound K: how many fresh, non-resident l+1 experts one dispatch may offer to the swap, in
// rank-major order.  Default 8 (prudent).  It bounds only this arm's offers; the swap keeps its own per-card
// budget/slot/inflight rules, so K is a ceiling, never a guarantee.
inline int la_copy_k() {
    const char* e = std::getenv("STRATA_LA_COPY_K");
    const int k = e != nullptr ? std::atoi(e) : 8;
    return k >= 1 && k <= kLaKmaxBound ? k : 8;
}
// v100opt lacopyh2 (LA-INGRAPH-COPY HORIZON-2 PUBLICATION): the timing fix.  Default OFF: the copy arm reads
// the l+1 slot the SAME window wrote for the dispatched layer L (slot (L,1)), exactly the racy point the first
// run measured - that slot is published by graph L, which is still in flight at L's own CPU dispatch.  ON:
// the arm reads instead the horizon-2 slot the PREVIOUS graph wrote - slot (L-1,2), the prediction of layer
// (L-1)+2 = L+1 that the fully-completed graph L-1 recorded - and offers copies for target L+1 there.  The
// copy then has all of layer L's execution to land before dispatch L+1.  Needs the recording horizon on
// (STRATA_LA_INGRAPH_HORIZONS=2); otherwise slot (L-1,2) reads no-prediction and the arm is inert as before.
inline bool la_copy_h2() {
    const char* e = std::getenv("STRATA_LA_COPY_H2");
    return e != nullptr && std::atoi(e) != 0;
}
// v100opt lapinned (LA-INGRAPH-COPY -> PINNED READ-AHEAD): a SEPARATE copy arm that skips the ForesightSwap
// entirely.  Default OFF: nothing here reads or warms and the engine is byte-identical.  ON (needs the in-graph
// predictor on, STRATA_LA_INGRAPH=1): at the dispatch of layer L the FRESH l+1 ids (the same copy_fresh_ids
// read; H1 is enough because the pinned path already stages a layer ahead) are handed to the file tier's
// EXISTING read-ahead path via the public ExpertSource::warm(target, experts, n): that routes to io_enqueue ->
// io_worker -> claim_stage(...,ahead=true) -> a cudaHostAlloc stage buffer, i.e. pre-stages the L+1 expert into
// the pinned arena while layer L executes.  It never calls fs->predict and never touches card_at_layer.  Bounded
// by the same K (STRATA_LA_COPY_K, 8 then 12); non-resident only; the dispatch never waits (warm is off-thread).
inline bool la_pinned_enabled() {
    const char* e = std::getenv("STRATA_LA_PINNED");
    return e != nullptr && std::atoi(e) != 0;
}
// v100opt lavram (bounded VRAM read-ahead): a THIRD copy arm, on top of bin-lapinned.  Default OFF.  ON (needs
// the in-graph predictor on, STRATA_LA_INGRAPH=1): at the dispatch of layer L the FRESH l+1 ids (the SAME
// copy_fresh_ids read the pinned arm uses) are reserved as PENDING VRAM slots in the ExpertCache
// (reserve_pending: a free slot + an H2D copy on a dedicated stream + an event, residency NOT published yet).
// At the dispatch of layer L+1 the arm first runs land_pending(L+1) - a non-blocking cudaEventQuery pass that
// publishes residency ONLY for copies already arrived - then reads the ids.  A pending copy is never read before
// it lands (ExpertCache::admit refuses a pending expert, so no second writer of its slot); not-yet-arrived is a
// normal miss.  K (STRATA_LA_COPY_K, 8) bounds the in-flight list; no eviction, no LRU in this milestone.
inline bool la_vram_enabled() {
    const char* e = std::getenv("STRATA_LA_VRAM");
    return e != nullptr && std::atoi(e) != 0;
}


// ---- the table's layout: pure host arithmetic, testable without CUDA and without an engine run ----
inline bool la_ingraph_rows_ok(int rows) { return rows >= 1 && rows <= kLaMaxRows; }
inline bool la_ingraph_kmax_ok(int kmax, int64_t n_expert) { return kmax >= 1 && kmax <= kLaKmaxBound && (int64_t) kmax <= n_expert; }
inline bool la_ingraph_shape_ok(int64_t n_expert) { return n_expert == kLaProductionN; }
inline size_t la_ids_words(int64_t n_layers, int kmax) { return (size_t) n_layers * 2u * (size_t) kLaMaxRows * (size_t) kmax; }
inline size_t la_ids_offset(int64_t layer, int target, int row, int j, int kmax) {
    return (((size_t) layer * 2u + (size_t) (target - 1)) * (size_t) kLaMaxRows + (size_t) row) * (size_t) kmax + (size_t) j;
}
inline size_t la_stamp_offset(int64_t layer, int kind) { return (size_t) layer * (size_t) kLaStampStride + (size_t) kind; }

enum class LaState : uint32_t { LaInvalid = 0, LaNoPrediction = 1, LaStale = 2, LaFresh = 3 };

// The whole classification rule.  A stamp of 0 means the in-graph path never published this layer on this
// card (off, out of range, an unsupported path): invalid, never a guess.  A slot epoch of 0 means nothing
// was ever recorded for this target.  Equal epochs mean the prediction belongs to the window being
// dispatched now; different epochs mean a prediction of an EARLIER window - stale, kept, never cleared.
inline LaState la_ingraph_classify(uint32_t window_stamp, uint32_t slot_epoch) {
    if (window_stamp == 0u) return LaState::LaInvalid;
    if (slot_epoch == 0u) return LaState::LaNoPrediction;
    return slot_epoch == window_stamp ? LaState::LaFresh : LaState::LaStale;
}

// One Verifier's state.  Host-only by contract, exactly like lookahead_gpu.hpp: this header carries no CUDA
// type, so its callers (.cpp) need only link strata_engine.  The CUDA allocations and the launches live in
// src/core/la_ingraph.cu.
class LaIngraph {

  public:
    void configure(int64_t n_layers, int64_t lb, int64_t le, int64_t n_embd, int64_t n_expert) {
        n_layers_ = n_layers; lb_ = lb; le_ = le; n_embd_ = n_embd; n_expert_ = n_expert;
        kmax_ = la_ingraph_kmax(); trace_ = la_ingraph_trace(); on_ = la_ingraph_enabled();
        horizons_ = la_ingraph_horizons();
        // v100opt lacopy: the copy arm's knobs are read at init too (default OFF).  They never gate anything
        // unless on_ is also true (the in-graph predictor allocated the table) and the swap is present.
        copy_on_ = on_ && la_copy_enabled();
        copy_k_ = la_copy_k();
        copy_h2_ = copy_on_ && la_copy_h2();   // v100opt lacopyh2: read init once, default OFF
        pinned_ = on_ && la_pinned_enabled();  // v100opt lapinned: the pinned read-ahead arm, default OFF
        vram_ = on_ && la_vram_enabled();      // v100opt lavram: the bounded VRAM read-ahead arm, default OFF
        // v100opt lavram-diag: one init banner, printed ONLY when the env var is set (an OFF run stays
        // byte-identical).  Reports the gate that actually resolved, so an inerte run is distinguishable
        // from a run that never reached this arm.  Read at init only; no behaviour change.
        if (la_vram_enabled())
            std::fprintf(stderr, "strata lavram banner: env=1 la_on=%d vram_arm=%d copy_on=%d copy_h2=%d pinned=%d K=%d\n",
                         on_ ? 1 : 0, vram_ ? 1 : 0, copy_on_ ? 1 : 0, copy_h2_ ? 1 : 0, pinned_ ? 1 : 0, copy_k_);
        // Per-layer copy histograms.  Allocated when EITHER copy arm is on (the swap arm or the pinned arm);
        // a bounded fixed number of layers (this stage's [lb_,le_) window), never per token.  With both off the
        // body is byte-identical to before (nothing allocated).
        if (copy_on_ || pinned_) {
            const size_t span = (size_t) (le_ > lb_ ? le_ - lb_ : 0);
            copy_layer_published_.assign(span, 0);
            copy_layer_pinned_.assign(span, 0);
            copy_layer_land_early_.assign(span, 0);
            copy_layer_land_late_.assign(span, 0);
            copy_layer_land_never_.assign(span, 0);
        }
    }
    void disable() { on_ = false; }
    bool on() const { return on_; }
    bool trace() const { return trace_; }

    int64_t n_layers() const { return n_layers_; }
    int64_t lb() const { return lb_; }
    int64_t le() const { return le_; }
    int64_t n_embd() const { return n_embd_; }
    int64_t n_expert() const { return n_expert_; }
    int kmax() const { return kmax_; }
    int horizons() const { return horizons_; }

    /// A target layer is served by THIS card only inside [lb_, le_) - the stage range set_stage installs.
    /// Outside it the prediction is structurally impossible (the weight is another stage's or does not
    /// exist): an invalid, never a foreign read.
    bool target_in_range(int64_t target) const { return target >= lb_ && target < le_ && target < n_layers_; }
    bool router_ok(const void* data, uint64_t bytes) const {
        return data != nullptr && bytes == (uint64_t) n_expert_ * (uint64_t) n_embd_ * 2u;
    }

    /// One monotone epoch per launched window.  Called by the CPU immediately before cudaGraphLaunch; the
    /// graph's publication kernel copies the mapped value into the layer's stamp row.  Never a reset.
    void begin_window() {
        if (!on_ || h_epoch_ == nullptr) return;
        epoch_ += 1u;
        *(volatile uint32_t*) h_epoch_ = epoch_;
    }
    uint32_t epoch() const { return epoch_; }

    // ---- v100opt lacopy (LA-INGRAPH-COPY): connect the fresh l+1 prediction to anticipated expert copies ----
    // The arm is inert unless ALL of: on_ (the in-graph table exists), copy_on_ (STRATA_LA_COPY=1 read at init),
    // the swap is present (the caller checks d.fs), and the target is on this card (target_in_range).  Reading
    // the mapped slot is host-only and never blocks: a prediction still in flight simply reads non-fresh and is
    // left untouched.  Nothing here launches or waits for anything.
    bool copy_on() const { return on_ && copy_on_; }
    int copy_k() const { return copy_k_; }
    long long c_copy_fresh_disp() const { return copy_fresh_disp_.load(std::memory_order_relaxed); }
    long long c_copy_candidates() const { return copy_candidates_.load(std::memory_order_relaxed); }
    long long c_copy_resident() const { return copy_resident_.load(std::memory_order_relaxed); }
    long long c_copy_published() const { return copy_published_.load(std::memory_order_relaxed); }

    /// Fill `out` with the FRESH l+1 ids of the window being dispatched, rank-major (row 0 first, then row 1,
    /// ...) deduped, clamped to `cap` and to [0, n_expert).  Returns the count written, or 0 (and leaves
    /// *fresh false) when the l+1 slot does not read fresh for THIS window.  Host-only, never blocking, never a
    /// CUDA call: the same mapped read read_at_dispatch already does.  `cap` bounds the effective admission K.
    int copy_fresh_ids(int64_t layer, int rows, int k, int32_t* out, int cap, bool* fresh) {
        *fresh = false;
        if (cap <= 0) return 0;
        // v100opt lapinned: either copy arm may drive this read (the swap arm or the pinned read-ahead arm).
        // With both off nothing is allocated and copy_on_ && pinned_ are both false -> identical to before.
        // v100opt lavram: any of the three copy arms may drive this read (swap / pinned / VRAM read-ahead).
        if ((!copy_on() && !pinned_ && !vram_) || h_ids_ == nullptr || h_stamp_ == nullptr) return 0;
        if (!la_ingraph_rows_ok(rows) || k < 1 || k > kmax_) return 0;
        const int64_t target = layer + 1;
        if (!target_in_range(target)) return 0;
        // v100opt lacopyh2: which recorded slot feeds target L+1.
        //   OFF (default): the SAME-window slot (layer,1) - the racy point measured by the first LA-COPY run
        //     (that prediction is published by graph L, still in flight at L's CPU dispatch).
        //   ON: the horizon-2 slot the PREVIOUS graph wrote, (layer-1,2) - the prediction of (layer-1)+2 =
        //     layer+1 that graph L-1 fully executed.  A whole layer of landing room before dispatch L+1.
        int64_t rec_layer = layer;
        int tgt_idx = 1;
        if (copy_h2_) {
            rec_layer = layer - 1;
            tgt_idx = 2;
            if (rec_layer < 0 || rec_layer >= n_layers_) return 0;   // no previous graph: nothing to read
        }
        // Self-consistent classification: the target slot is fresh only when its stamp equals the stamp the
        // recording graph wrote for its OWN dispatched layer (rec_layer,0) - the same epoch that graph carried.
        const uint32_t ref = *(volatile uint32_t*) (h_stamp_ + la_stamp_offset(rec_layer, 0));
        const LaState s = la_ingraph_classify(ref, *(volatile uint32_t*) (h_stamp_ + la_stamp_offset(rec_layer, tgt_idx)));
        if (s != LaState::LaFresh) return 0;
        *fresh = true;
        copy_fresh_disp_.fetch_add(1, std::memory_order_relaxed);
        int n = 0;
        for (int row = 0; row < rows && n < cap; ++row) {
            for (int j = 0; j < k && n < cap; ++j) {
                const int32_t e = *(volatile int32_t*) (h_ids_ + la_ids_offset(rec_layer, tgt_idx, row, j, kmax_));
                if (e < 0 || e >= n_expert_) continue;
                bool dup = false;
                for (int p = 0; p < n; ++p) if (out[p] == e) { dup = true; break; }
                if (dup) continue;
                out[n++] = e;
            }
        }
        copy_candidates_.fetch_add(n, std::memory_order_relaxed);
        return n;
    }

    void note_copy_publish(int n) { if (n > 0) copy_published_.fetch_add(n, std::memory_order_relaxed); }
    void note_copy_resident(int n) { if (n > 0) copy_resident_.fetch_add(n, std::memory_order_relaxed); }
    // v100opt lacopyh2: per-target-layer copy counters.  `target` is the layer the copy is meant for
    // (always layer+1 here); the histogram buckets it by target so a report shows, layer by layer, how many
    // copies were offered and how many landed early/late/never.  Out-of-window targets are ignored.
    void note_copy_publish_layer(int64_t target, int n) {
        if (n <= 0) return;
        note_copy_publish(n);
        if (!copy_layer_published_.empty() && target >= lb_ && target < le_) {
            copy_layer_published_[(size_t) (target - lb_)] += n;
        }
    }
    void note_copy_resident_layer(int64_t target, int n) {
        if (n <= 0) return;
        note_copy_resident(n);
    }
    // v100opt lacopyh2: landing-room outcomes, filled from the swap-side take()/late classification (see
    // expert_source).  early = a published copy served before its target layer was dispatched;
    // late = served only after the target dispatched (no runway); never = expired before it was ever served.
    void note_copy_land_early(int64_t target, int n) {
        if (n <= 0) return;
        if (!copy_layer_land_early_.empty() && target >= lb_ && target < le_) copy_layer_land_early_[(size_t) (target - lb_)] += n;
    }
    void note_copy_land_late(int64_t target, int n) {
        if (n <= 0) return;
        if (!copy_layer_land_late_.empty() && target >= lb_ && target < le_) copy_layer_land_late_[(size_t) (target - lb_)] += n;
    }
    void note_copy_land_never(int64_t target, int n) {
        if (n <= 0) return;
        if (!copy_layer_land_never_.empty() && target >= lb_ && target < le_) copy_layer_land_never_[(size_t) (target - lb_)] += n;
    }
    bool copy_h2() const { return copy_h2_; }
    // ---- v100opt lapinned: the pinned read-ahead arm's view ----
    bool copy_pinned() const { return pinned_; }
    // ---- v100opt lavram: the bounded VRAM read-ahead arm's view (ExpertCache holds the core counters) ----
    bool copy_vram() const { return vram_; }
    long long c_copy_vram_offered() const { return copy_vram_offered_.load(std::memory_order_relaxed); }
    long long c_copy_vram_resident() const { return copy_vram_resident_.load(std::memory_order_relaxed); }
    /// Record `n` fresh target ids offered to ExpertCache::reserve_pending.  The six milestone counters
    /// (requested/issued/arrived/used/cancelled/bytes) live in the ExpertCache; this is the arm's selection view.
    void note_copy_vram_offer(int n) { if (n > 0) copy_vram_offered_.fetch_add(n, std::memory_order_relaxed); }
    void note_copy_vram_enter() { copy_vram_enter_.fetch_add(1, std::memory_order_relaxed); }
    void note_copy_vram_nc0() { copy_vram_nc0_.fetch_add(1, std::memory_order_relaxed); }
    void note_copy_vram_nullblob(int n) { if (n > 0) copy_vram_nullblob_.fetch_add(n, std::memory_order_relaxed); }
    long long c_copy_vram_enter() const { return copy_vram_enter_.load(std::memory_order_relaxed); }
    long long c_copy_vram_nc0() const { return copy_vram_nc0_.load(std::memory_order_relaxed); }
    long long c_copy_vram_nullblob() const { return copy_vram_nullblob_.load(std::memory_order_relaxed); }
    void note_copy_vram_resident(int n) { if (n > 0) copy_vram_resident_.fetch_add(n, std::memory_order_relaxed); }
    long long c_copy_pinned_issued() const { return copy_pinned_issued_.load(std::memory_order_relaxed); }
    long long c_copy_pinned_resident() const { return copy_pinned_resident_.load(std::memory_order_relaxed); }
    /// Record `n` non-resident fresh target ids handed to ExpertSource::warm() (the pinned read-ahead).
    /// `warm` itself skips a blob already resident in the file tier; the caller only asks for non-resident
    /// candidates, so this counter is the arm's offer, bucketed per target layer for the A/B histogram.
    void note_copy_pinned_layer(int64_t target, int n) {
        if (n <= 0) return;
        copy_pinned_issued_.fetch_add(n, std::memory_order_relaxed);
        if (!copy_layer_pinned_.empty() && target >= lb_ && target < le_) copy_layer_pinned_[(size_t) (target - lb_)] += n;
    }
    void note_copy_pinned_resident(int n) {
        if (n > 0) copy_pinned_resident_.fetch_add(n, std::memory_order_relaxed);
    }
    long long c_copy_layer_pinned(int64_t target) const {
        return (!copy_layer_pinned_.empty() && target >= lb_ && target < le_) ? copy_layer_pinned_[(size_t) (target - lb_)] : 0;
    }
    long long c_copy_layer_published(int64_t target) const {
        return (!copy_layer_published_.empty() && target >= lb_ && target < le_) ? copy_layer_published_[(size_t) (target - lb_)] : 0;
    }
    long long c_copy_layer_land_early(int64_t target) const {
        return (!copy_layer_land_early_.empty() && target >= lb_ && target < le_) ? copy_layer_land_early_[(size_t) (target - lb_)] : 0;
    }
    long long c_copy_layer_land_late(int64_t target) const {
        return (!copy_layer_land_late_.empty() && target >= lb_ && target < le_) ? copy_layer_land_late_[(size_t) (target - lb_)] : 0;
    }
    long long c_copy_layer_land_never(int64_t target) const {
        return (!copy_layer_land_never_.empty() && target >= lb_ && target < le_) ? copy_layer_land_never_[(size_t) (target - lb_)] : 0;
    }

    void note_invalid(int64_t layer, const char* why) {
        invalid_.fetch_add(1, std::memory_order_relaxed);
        if (inv_reason_[0] == 0) std::snprintf(inv_reason_, sizeof inv_reason_, "l%lld: %s", (long long) layer, why);
        if (trace_) std::fprintf(stderr, "strata la-ingraph: layer=%lld invalid %s\n", (long long) layer, why);
    }

    /// Read-only and never blocking, at the dispatch point of `layer`: classify the two target slots against
    /// the stamp the SAME window wrote for this layer.  No CUDA call, no event, no wait, no copy.
    void read_at_dispatch(int64_t layer, int rows, int k) {
        if (!on_ || h_stamp_ == nullptr) return;
        dispatches_.fetch_add(1, std::memory_order_relaxed);
        // The bounds that matter here: the window's rows (kVerifyMaxRows) and the dispatch's routed width k,
        // which the table must be able to hold (k <= kmax).  The recording side checks kmax against the
        // kernel's own bound (LA_MAX_K) and the router's width; nothing is waited for or read further.
        if (!la_ingraph_rows_ok(rows) || k < 1 || k > kmax_) {

            note_invalid(layer, "the dispatch's rows or k are outside the in-graph predictor");
            return;
        }
        const uint32_t ref = *(volatile uint32_t*) (h_stamp_ + la_stamp_offset(layer, 0));
        if (ref != 0u && ref == epoch_) ready_.fetch_add(1, std::memory_order_relaxed);
        const LaState s1 = la_ingraph_classify(ref, *(volatile uint32_t*) (h_stamp_ + la_stamp_offset(layer, 1)));
        bump(s1, 1);
        // Default horizon 1: only the l+2 bump is suppressed (so fresh_l2/stale_l2 stay 0).  The l+2 slot is
        // still read here (host-only, no wait) so the trace keeps its target=2 column; with
        // STRATA_LA_INGRAPH_HORIZONS=2 the l+2 slot is bumped too.  Table and recording support stay
        // allocated in both cases.
        const LaState s2 = la_ingraph_classify(ref, *(volatile uint32_t*) (h_stamp_ + la_stamp_offset(layer, 2)));
        if (horizons_ >= 2) bump(s2, 2);
        if (trace_) {
            std::fprintf(stderr, "strata la-ingraph: dispatch inst=%p stamp=%p layer=%lld epoch=%u window_stamp=%u target=1 %s target=2 %s\n",
                         (void*)this, (void*)h_stamp_, (long long) layer, epoch_, ref, state_name(s1), state_name(s2));
        }
    }

    long long c_dispatches() const { return dispatches_.load(std::memory_order_relaxed); }
    long long c_ready() const { return ready_.load(std::memory_order_relaxed); }
    long long c_fresh(int t) const { return t == 1 ? fresh1_.load(std::memory_order_relaxed) : fresh2_.load(std::memory_order_relaxed); }
    long long c_stale(int t) const { return t == 1 ? stale1_.load(std::memory_order_relaxed) : stale2_.load(std::memory_order_relaxed); }
    long long c_nopred(int t) const { return t == 1 ? nop1_.load(std::memory_order_relaxed) : nop2_.load(std::memory_order_relaxed); }
    long long c_invalid() const { return invalid_.load(std::memory_order_relaxed); }
    const char* last_invalid() const { return inv_reason_[0] != 0 ? inv_reason_ : "-"; }

    void report(const char* at) const {
        if (!on_) return;
        std::fprintf(stderr, "strata la-ingraph (%s): %lld dispatches, ready_current=%lld, fresh_l1=%lld stale_l1=%lld nopred_l1=%lld, fresh_l2=%lld stale_l2=%lld nopred_l2=%lld, invalid=%lld last_invalid=%s\n",
                     at, c_dispatches(), c_ready(), c_fresh(1), c_stale(1), c_nopred(1),
                     c_fresh(2), c_stale(2), c_nopred(2), c_invalid(), last_invalid());
        if (copy_on()) {   // v100opt lacopy: the copy arm's dispatch-side view.  Publications (offered to the
                           // swap) and the resident skips; the swap's own report() adds what it served/expired/transferred.
            std::fprintf(stderr, "strata la-copy: fresh-dispatch-reads=%lld, candidates=%lld, resident-skip=%lld, published=%lld (K=%d, h2=%d)\n",
                         c_copy_fresh_disp(), c_copy_candidates(), c_copy_resident(), c_copy_published(), copy_k_, copy_h2_ ? 1 : 0);
            // v100opt lacopyh2: layer-by-layer publication histogram (the timing metric).  Early/late/never
            // landing is the swap report's job (pred_used/pred_expired/late-take/started-late/lag-layers-max);
            // here we only show, per target layer, how many copies this arm offered it.
            if (copy_h2_ && !copy_layer_published_.empty()) {
                std::fprintf(stderr, "strata la-copy h2 (target layer: published): ");
                bool any = false;
                for (size_t b = 0; b < copy_layer_published_.size(); ++b) {
                    if (copy_layer_published_[b] == 0) continue;
                    if (any) std::fprintf(stderr, ", ");
                    std::fprintf(stderr, "l%lld:%lld", (long long) (lb_ + (int64_t) b), copy_layer_published_[b]);
                    any = true;
                }
                if (!any) std::fprintf(stderr, "(none)");
                std::fprintf(stderr, "\n");
            }
        }
        if (pinned_) {   // v100opt lapinned: the pinned read-ahead arm's dispatch-side view.  The file tier's
                         // own io_counters() already add pf_used (a pre-staged blob a layer then used = served from
                         // staging) and pf_unused (read ahead, never asked = read avoided); here we count the offers.
                         // fresh-dispatch-reads/candidates are shared with the swap arm when both are on.
            std::fprintf(stderr, "strata la-pinned: fresh-dispatch-reads=%lld, candidates=%lld, resident-skip=%lld, warm-issued=%lld (K=%d)\n",
                         c_copy_fresh_disp(), c_copy_candidates(),
                         copy_pinned_resident_.load(std::memory_order_relaxed),
                         copy_pinned_issued_.load(std::memory_order_relaxed), copy_k_);
            if (!copy_layer_pinned_.empty()) {
                std::fprintf(stderr, "strata la-pinned (target layer: warm-issued): ");
                bool any = false;
                for (size_t b = 0; b < copy_layer_pinned_.size(); ++b) {
                    if (copy_layer_pinned_[b] == 0) continue;
                    if (any) std::fprintf(stderr, ", ");
                    std::fprintf(stderr, "l%lld:%lld", (long long) (lb_ + (int64_t) b), copy_layer_pinned_[b]);
                    any = true;
                }
                if (!any) std::fprintf(stderr, "(none)");
                std::fprintf(stderr, "\n");
            }
        }
        if (vram_) {   // v100opt lavram-diag: the VRAM read-ahead arm's own tally.  Counters only; an OFF run prints nothing new.
            std::fprintf(stderr, "strata la-vram: arm-enter=%lld, no-fresh-reads=%lld, offered=%lld, resident-skip=%lld, null-blob=%lld (K=%d, copy_h2=%d)\n",
                         c_copy_vram_enter(), c_copy_vram_nc0(), c_copy_vram_offered(), c_copy_vram_resident(),
                         c_copy_vram_nullblob(), copy_k_, copy_h2_ ? 1 : 0);
        }
    }

    // The mapped table and the graph scratch, allocated by la_ingraph_alloc in la_ingraph.cu (at init,
    // never during a graph capture, always freed by la_ingraph_free).
    int32_t* host_ids() const { return h_ids_; }
    int32_t* dev_ids_alias() const { return m_ids_; }
    uint32_t* host_stamp() const { return h_stamp_; }
    uint32_t* dev_stamp_alias() const { return m_stamp_; }
    uint32_t* host_epoch() const { return h_epoch_; }
    uint32_t* dev_epoch_alias() const { return m_epoch_; }
    float* d_logits() const { return d_logits_; }
    int32_t* d_ids_dev() const { return d_ids_dev_; }
    bool allocated() const { return h_ids_ != nullptr && h_stamp_ != nullptr && h_epoch_ != nullptr; }
    void set_buffers(int32_t* hi, int32_t* mi, uint32_t* hs, uint32_t* ms, uint32_t* he, uint32_t* me) {
        h_ids_ = hi; m_ids_ = mi; h_stamp_ = hs; m_stamp_ = ms; h_epoch_ = he; m_epoch_ = me;
    }
    void set_scratch(float* lg, int32_t* ids) { d_logits_ = lg; d_ids_dev_ = ids; }

  private:
    void bump(LaState s, int target) {
        switch (s) {
            case LaState::LaFresh:        (target == 1 ? fresh1_ : fresh2_).fetch_add(1, std::memory_order_relaxed); break;
            case LaState::LaStale:        (target == 1 ? stale1_ : stale2_).fetch_add(1, std::memory_order_relaxed); break;
            case LaState::LaNoPrediction: (target == 1 ? nop1_  : nop2_ ).fetch_add(1, std::memory_order_relaxed); break;
            case LaState::LaInvalid:      invalid_.fetch_add(1, std::memory_order_relaxed); break;
        }
    }
    static const char* state_name(LaState s) {
        switch (s) {
            case LaState::LaFresh: return "fresh";
            case LaState::LaStale: return "stale";
            case LaState::LaNoPrediction: return "no-prediction";
            default: return "invalid";
        }
    }

    bool on_ = false, trace_ = false;
    // v100opt lacopy: the copy arm's knobs, read once in configure() (default OFF).  They never gate anything
    // unless on_ is also true (the in-graph predictor allocated the table) AND the swap is present.
    bool copy_on_ = false;
    bool copy_h2_ = false;                 // v100opt lacopyh2: horizon-2 (previous graph) copy source
    bool pinned_ = false;                  // v100opt lapinned: pinned read-ahead arm, default OFF
    bool vram_ = false;                    // v100opt lavram: bounded VRAM read-ahead arm, default OFF
    int copy_k_ = 8;
    // v100opt lacopyh2: per-target-layer copy latency histogram, sized to this stage's [lb_,le_) span in
    // configure() (only when the copy arm is on).  Fixed, bounded, never per token or per dispatch.
    std::vector<long long> copy_layer_published_, copy_layer_pinned_;
    std::vector<long long> copy_layer_land_early_, copy_layer_land_late_, copy_layer_land_never_;
    int64_t n_layers_ = 0, lb_ = 0, le_ = 0, n_embd_ = 0, n_expert_ = 0;
    int kmax_ = kLaKmaxDefault;
    int horizons_ = 1;
    uint32_t epoch_ = 0;
    int32_t* h_ids_ = nullptr;   int32_t* m_ids_ = nullptr;
    uint32_t* h_stamp_ = nullptr; uint32_t* m_stamp_ = nullptr;
    uint32_t* h_epoch_ = nullptr; uint32_t* m_epoch_ = nullptr;
    float* d_logits_ = nullptr;  int32_t* d_ids_dev_ = nullptr;
    std::atomic<long long> dispatches_{0}, ready_{0}, fresh1_{0}, fresh2_{0},
        stale1_{0}, stale2_{0}, nop1_{0}, nop2_{0}, invalid_{0};
    // v100opt lacopy dispatch-side copy counters.  These count THIS arm's reads and offers at the dispatch
    // point only; the swap's own report() counts what the swap actually served/expired/transferred, so the two
    // together separate "what the fresh prediction offered" from "what the copies really did".
    std::atomic<long long> copy_fresh_disp_{0};    // dispatches whose l+1 slot read fresh (the arm acted)
    std::atomic<long long> copy_candidates_{0};    // fresh, in-range l+1 ids the arm looked at
    std::atomic<long long> copy_resident_{0};      // candidates already resident: no copy asked (useful for nothing)
    std::atomic<long long> copy_published_{0};     // non-resident fresh ids offered to the swap (<= K per dispatch)
    // v100opt lapinned: pinned read-ahead arm counters (the swap is never called; these count warm() calls only).
    std::atomic<long long> copy_pinned_issued_{0};    // warm() calls handed to the file tier for non-resident fresh targets
    std::atomic<long long> copy_pinned_resident_{0};  // fresh targets skipped: already resident or already warmed
    // v100opt lavram: the VRAM arm's selection-view counters.  The six milestone counters (requested/issued/
    // arrived/used/cancelled/bytes) live in the ExpertCache; these only show what the fresh-id read OFFERED it.
    std::atomic<long long> copy_vram_offered_{0};     // fresh non-resident l+1 ids handed to reserve_pending
    std::atomic<long long> copy_vram_resident_{0};    // fresh ids skipped: already resident or already pending
    // v100opt lavram-diag: abandon-reason counters ONLY (no pending-semantics change).
    std::atomic<long long> copy_vram_enter_{0};       // dispatches that passed the arm's gate
    std::atomic<long long> copy_vram_nc0_{0};         // copy_fresh_ids returned 0 (no fresh l+1 read)
    std::atomic<long long> copy_vram_nullblob_{0};    // candidates dropped on a null host blob
    char inv_reason_[96] = {};
};

// The CUDA side, implemented in src/core/la_ingraph.cu (after the class, where LaIngraph is a known type).
// A stream is handed over as void* so this header keeps its contract of carrying no CUDA type: the caller
// passes the stream it already has, and the .cu casts it back.
bool la_ingraph_alloc(LaIngraph& st, std::string& err);
void la_ingraph_free(LaIngraph& st);
bool la_ingraph_record(LaIngraph& st, const uint16_t* router_dev, const float* x_dev,
                       int64_t layer, int target, int rows, void* cs, std::string& err);

}}  // namespace strata::core

