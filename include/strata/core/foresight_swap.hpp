#pragma once
// Foresight swap space (opt-in: STRATA_FS_SLOTS > 0; unset = nothing here exists and the engine is unchanged).
//
// A few VRAM slots per layer on each card, apart from the expert cache, refilled on their own copy stream with experts
// that just missed.  The verify pool asks, for every expert it would otherwise give the CPU, whether that expert sits
// in a slot whose copy has landed; if so the expert becomes a plain GPU group (kind 0) pointing at the slot, exactly
// like a cache hit - the grouped kernel reads whatever address the plan carries, so no kernel changes.  The host pool
// decides and the GPU follows the plan, so both always agree on who computes an expert.
//
// Safety: a slot is refilled only when every window that may have read it has finished: each plan reference stamps
// the slot with the count of finished verify windows, and a slot is reusable once `depth` more windows finished
// (STRATA_FS_DEPTH, default 4; --pipeline-windows 2 keeps at most two windows in flight).  A copy that has not landed
// is simply not used (the CPU computes the expert as before).  Not with STRATA_VERIFY_DEVICE_PLAN (the device would
// plan resident layers without the host).
//
// With STRATA_FS_AHEAD=1 (default 1 when the swap space is on) the router look-ahead (RouterLookahead, one layer ahead on the
// previous layer's MoE input) also feeds the slots, not only the page warming of the file tier.
//
// Switches: STRATA_FS_SLOTS (per layer and card), STRATA_FS_BUDGET (copies per card per finished window, default 32),
// STRATA_FS_ADMIT (misses within the last 4 windows before an expert is copied, default 1), STRATA_FS_DEPTH,
// STRATA_FS_VERIFY=1 (test mode: every slot is read back and compared with its source the first time it is used).
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::core {

class ExpertSource;

struct ForesightSwap {
    struct Slot {
        int32_t expert = -1;
        bool ready = false;                  ///< the copy has landed (dispatch thread only)
        bool loading = false;                ///< a copy is assigned and not yet seen landed (dispatch thread only)
        std::atomic<bool> issued{false};     ///< the filler has queued the copy and recorded `ev`
        std::atomic<bool> verifying{false};  ///< v100opt fsdiag: a verify read-back is in flight (smu_ free during it)
        uint64_t last_ref = 0;               ///< finished-window count when a plan last pointed here
        unsigned long long dptr = 0;         ///< the slot's device address
        const uint8_t* src = nullptr;        ///< the host blob being copied in
        uint64_t bytes = 0;
        void* ev = nullptr;                  ///< cudaEvent_t on the layer's card
        bool predicted = false;              ///< v100opt fsmin: this slot holds a predicted copy (anti-churn key)
        bool used = false;                   ///< v100opt fsmin: the slot's copy has already been served (anti-churn key)
        bool counted = false;                ///< fsmin: its copy is counted in this card's predicted inflight
    };

    int slots = 0, budget = 32, admit = 1, depth = 4;
    // v100opt fsmin (STRATA_FS_MINIMAL=1): the rare-prediction policy.  OFF (the default) keeps every field below
    // inactive: request_locked / fill_loop take no new branch, so the swap behaves byte-identically to bin-fsm3.
    bool minimal = false;                    ///< STRATA_FS_MINIMAL=1: rank-major rare predictions with per-card inflight
    int min_ranks = 2;                       ///< STRATA_FS_MIN_RANKS (default 2): publish only these prediction ranks
    int min_per_layer = 2;                   ///< STRATA_FS_MIN_PER_LAYER (default 2): max ids published per layer
    int min_inflight = 1;                    ///< STRATA_FS_MIN_INFLIGHT (default 1): max predicted copies queued+running per card
    int min_keep = 4;                        ///< STRATA_FS_MIN_KEEP_WINDOWS (default 4): how long an unused predicted slot is kept
    bool min_stale_drop = true;              ///< fsminstale STRATA_FS_MIN_STALE=0/1 (default 1: the fsmin stale rule drops the copy; 0: staleness measured only, never dropped)
    int64_t n_layers = 0, n_expert = 0;
    std::unique_ptr<Slot[]> slot;            ///< n_layers x slots
    std::vector<int16_t> where;              ///< (layer, expert) -> slot in its layer, -1
    std::vector<uint8_t> miss_cnt;           ///< STRATA_FS_ADMIT > 1: recent misses per (layer, expert)
    std::vector<uint64_t> miss_at;
    std::vector<int> layer_card, layer_dev;
    std::vector<void*> card_stream;          ///< cudaStream_t per card
    std::vector<void*> card_mem;             ///< the slots' allocation per card
    std::vector<int> card_dev;
    std::vector<uint64_t> card_round;
    std::vector<int> card_used;
    std::vector<int> card_inflight_min;          ///< fsmin: predicted copies queued+running per card (under smu_)
    std::vector<std::vector<int32_t>> card_pred_idx;   ///< fsminfix: per-card slot indices of counted predictions, reaped under smu_ to free inflight at completion/abandon
    std::unique_ptr<std::atomic<int64_t>[]> card_at_layer; ///< fsmin: the dispatch's current layer per card (the worker's stale drop)
    std::atomic<uint64_t> completed{0};      ///< finished verify windows (the serve loops count them)
    std::atomic<bool> failed{false};
    // counters (dispatch thread)
    uint64_t hits = 0, copies = 0, busy = 0, over_budget = 0, pending = 0, predicted = 0;   // (under smu_)
    // v100opt lacopy (LA-INGRAPH-COPY): the copy-arm accounting, always on but never gating a path.  They
    // only move on the PREDICTED copies (predict()/request_locked(predicted=true)); real misses (note_miss)
    // leave them untouched.  pred_used = a predicted copy later served by take(); pred_expired = a predicted
    // copy dropped before H2D or reclaimed unused before ever being served; pred_bytes = the byte traffic of
    // the predicted copies that entered the queue.  Report() prints them only when predicted > 0, so a run
    // without any predicted copy (the default, or FS off) keeps its report byte-identical.
    uint64_t pred_used = 0;       // predicted copies served from the swap space
    uint64_t pred_expired = 0;    // predicted copies dropped before H2D or reclaimed unused
    uint64_t pred_bytes = 0;      // bytes of predicted copies that entered the queue (PCIe traffic)
    // v100opt fsmin counters.  queued/used/backpressure/evict/landed are bumped under smu_; started/stale are bumped
    // by the filler worker (atomic), so they are atomics throughout.  None gate a path except the minimal knobs.
    std::atomic<uint64_t> min_queued{0};         ///< predicted requests that entered the queue
    std::atomic<uint64_t> min_started{0};        ///< predicted copies the worker actually launched (H2D begun)
    std::atomic<uint64_t> min_used{0};           ///< predicted copies later served by take()
    std::atomic<uint64_t> min_stale{0};          ///< predicted copies dropped before H2D (worker staleness check)
    std::atomic<uint64_t> min_backpressure{0};   ///< predicted requests refused by the per-card inflight limit
    std::atomic<uint64_t> min_evict_unused{0};   ///< unused predicted slots reclaimed (window expired or stale)
    std::atomic<uint64_t> min_landed_unused{0};  ///< a landed predicted copy evicted without ever being served
    std::atomic<uint64_t> min_late_take{0};      ///< a started predicted copy whose event was not ready when take() ran
    std::atomic<uint64_t> min_stale_at_predict{0}; ///< fsminstale: predicted request whose target the dispatch had already passed at predict entry
    std::atomic<uint64_t> min_stale_at_pop{0};     ///< fsminstale: predicted copy measured stale (target passed) when the worker popped it, counted whether or not the drop is on
    std::atomic<uint64_t> min_lag_layers_sum{0};   ///< fsminstale: sum of (card_at_layer - target), only positive, at predict entry (predicted only)
    std::atomic<uint64_t> min_lag_layers_max{0};   ///< fsminstale: max of the same lag at predict entry (0 = none positive)
    std::atomic<uint64_t> min_started_late{0};     ///< fsminstale: predicted copy that began its H2D only after its target layer was already passed (possible only with STRATA_FS_MIN_STALE=0; never an anticipated copy)
    bool verify = false;                     ///< STRATA_FS_VERIFY=1: read every landed slot back and compare (slow, tests)
    uint64_t verify_ok = 0, verify_bad = 0;
    uint64_t dropped = 0;                    ///< slots dropped because an exchange moved their expert's bytes (under smu_)
    // v100opt fsdiag: non-blocking diagnostics (STRATA_FS_DIAG=1).  They never gate a path: counters only.
    bool diag = false;                       ///< STRATA_FS_DIAG=1: update the counters below (one relaxed store each)
    std::atomic<uint64_t> diag_take_wait{0};   ///< verify read-backs that released smu_ (the contention fix)
    std::atomic<uint64_t> diag_verify_hold{0}; ///< (legacy) verify read-backs that held smu_ (pre-fix path)
    static constexpr int16_t kHeld = -2;     ///< `where`: an exchange is moving this expert's bytes, no copy now (#2134)
    static constexpr int32_t kDropped = -2;  ///< Slot::expert: dropped by `hold`, reusable under the same depth rule

    /// Allocates the slots on each card and starts the filler.  `card_of_layer[l]` indexes `devices` (CUDA ids).
    bool init(int slots_per_layer, int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
              const std::vector<int>& devices, std::string& err);
    ~ForesightSwap();

    /// The pool, for a routed expert that is not in the cache: true and its device address when a landed slot holds it.
    bool take(int64_t layer, int32_t expert, unsigned long long& ptr);
    /// The pool, for an expert the CPU computes now: maybe copy it into a slot of its layer for the next windows.
    void note_miss(ExpertSource* src, int64_t layer, int32_t expert);
    /// The router look-ahead (any thread), for an expert the next layer's router predicts and no cache holds: maybe copy
    /// it into a slot of that layer now, so that the copy has landed when the layer's plan is made.  One prefetch design
    /// with note_miss (the same slots, budget and reuse rule); a prediction only ever moves bytes, the plan is still made
    /// by the host pool and the model's own router stays authoritative.
    void predict(ExpertSource* src, int64_t layer, int32_t expert);
    /// #2134: the adaptive tier moves this expert's bytes in the RAM copy (an exchange, its two halves or a rotation),
    /// so a copy issued from its old place may land holding another expert's bytes.  Its slot is dropped (never served;
    /// refilled only once `depth` windows finished, like any slot a window may still read; a copy in flight finishes
    /// first) and no copy of it is issued until `unhold`, when its bytes sit at their new place.  Any thread.
    void hold(int64_t layer, int32_t expert);
    void unhold(int64_t layer, int32_t expert);
    std::string report() const;

private:
    void request_locked(ExpertSource* src, int64_t layer, int32_t expert, bool predicted);
    std::mutex smu_;                         ///< slot, where, card_* and the counters: the pool thread and the look-ahead thread
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<int64_t> queue_;              ///< slot indices whose copy the filler issues
    bool stop_ = false;
    std::thread filler_;
    void fill_loop();
};

ForesightSwap* foresight_swap_from_env(int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                                       const std::vector<int>& devices);

}  // namespace strata::core
