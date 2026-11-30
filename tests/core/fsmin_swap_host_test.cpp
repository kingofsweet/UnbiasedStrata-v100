// tests/core/fsmin_swap_host_test.cpp - v100opt fsmin host test (CPU only, no GPU, no engine run).
// Drives the REAL strata::core::ForesightSwap through a mock CUDA backend (GNU --wrap) to verify the
// minimal-prediction policy: per-card inflight backpressure, stale drop before H2D, anti-churn keep,
// clean `where`/slot on a dropped prediction, destruction with queued predictions, and that the legacy
// (variables-absent) path stays byte-identical (min_* never move, `want`/predicted unchanged).
// The rank-major selection itself lives in RouterLookahead (fs_publish_minimal, file-static); this test
// checks it through a faithful local reference of the same algorithm (see case 1) and documents that the
// live predictor loop is exercised only by the parent's engine A/B, not here.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "strata/core/expert_source.hpp"
#include "strata/core/foresight_swap.hpp"

// ---- mock CUDA backend (GNU --wrap) ----
namespace mock {
std::atomic<int64_t> memcpy_calls{0};
std::atomic<int64_t> h2d_started{0};
std::atomic<bool> block_h2d{false};
std::atomic<bool> release{false};
std::atomic<int64_t> event_done_gen{0};
int64_t ev_seq = 0;
}
extern "C" cudaError_t __wrap_cudaMalloc(void** p, size_t n) { *p = std::malloc(n); return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaFree(void* p) { std::free(p); return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind k) {
    if (k == cudaMemcpyHostToDevice) {
        mock::memcpy_calls.fetch_add(1, std::memory_order_relaxed);
        mock::h2d_started.fetch_add(1, std::memory_order_relaxed);
        if (mock::block_h2d.load(std::memory_order_acquire)) {
            const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!mock::release.load(std::memory_order_acquire) &&
                   std::chrono::steady_clock::now() < end) std::this_thread::yield();
        }
    }
    if (dst && src && n) std::memcpy(dst, src, n);
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind k, cudaStream_t) {
    return __wrap_cudaMemcpy(dst, src, n, k);
}
extern "C" cudaError_t __wrap_cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) { *s = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(1)); return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaDeviceSynchronize() { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaSetDevice(int) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaGetLastError() { return cudaSuccess; }
extern "C" const char* __wrap_cudaGetErrorString(cudaError_t) { return "mock"; }
extern "C" cudaError_t __wrap_cudaEventCreateWithFlags(cudaEvent_t* e, unsigned int) { *e = reinterpret_cast<cudaEvent_t>(static_cast<uintptr_t>(++mock::ev_seq)); return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaEventRecord(cudaEvent_t e, cudaStream_t) { mock::event_done_gen.store((int64_t)(uintptr_t)e, std::memory_order_release); return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaEventQuery(cudaEvent_t e) {
    if (mock::event_done_gen.load(std::memory_order_acquire) >= (int64_t)(uintptr_t)e) return cudaSuccess;
    return cudaErrorNotReady;
}
extern "C" cudaError_t __wrap_cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }

// ---- a minimal ExpertSource handing out pinned blobs ----
namespace {
static std::vector<uint8_t> g_blob;
class MockSource : public strata::core::ExpertSource {
public:
    static constexpr size_t kBlob = 1382400;
    MockSource() {
        g_blob.assign((size_t) 8 * 8 * kBlob, 0);
        for (size_t i = 0; i < g_blob.size(); i += kBlob) g_blob[i] = (uint8_t) ((i / kBlob) & 0xff);
    }
    const uint8_t* blob(int64_t l, int64_t e) override {
        size_t off = (size_t) ((l * 8 + e) * kBlob);
        return off < g_blob.size() ? g_blob.data() + off : nullptr;
    }
    bool pinned(int64_t, int64_t) const override { return true; }
};

int failures = 0;
void check(bool ok, const char* what) { std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what); std::fflush(stdout); if (!ok) ++failures; }
template <typename Fn> bool poll_until(Fn fn, int ms) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (std::chrono::steady_clock::now() < end) { if (fn()) return true; std::this_thread::yield(); }
    return fn();
}

// A faithful reference of RouterLookahead's fs_publish_minimal (the live engine predictor is not run here).
// It mirrors the exact algorithm: rank-major over candidate ranks, dedup, per-layer cap.
static std::vector<int32_t> publish_minimal_ref(const std::vector<std::pair<int,int32_t>>& rank_of, int ranks, int cap) {
    std::vector<int32_t> out; out.reserve((size_t) cap);
    for (int r = 0; r < ranks; ++r) {
        for (const auto& kv : rank_of) {
            if (kv.first != r) continue;
            const int32_t e = kv.second;
            if (std::find(out.begin(), out.end(), e) == out.end()) out.push_back(e);
            if ((int) out.size() >= cap) break;
        }
        if ((int) out.size() >= cap) break;
    }
    return out;
}
}  // namespace

using namespace strata::core;

int main() {
    const int64_t n_layers = 2, n_expert = 8;
    std::vector<int> card((size_t) n_layers, 0);
    std::vector<int> devs{0};
    MockSource src;
    std::string err;

    // ---- case 1: rank-major order + dedup + per-layer cap (reference algorithm) ----
    // Two tokens overlap.  Candidates (best rank, expert):
    //   token A: rank0 -> e5, rank1 -> e6
    //   token B: rank0 -> e5 (overlap), rank1 -> e7
    // Expect rank-major publish with ranks=2, cap=2 -> [5, 6] (e5 once, then first rank-1).  cap=3 -> [5,6,7].
    std::vector<std::pair<int,int32_t>> rank_of = { {0, 5}, {1, 6}, {0, 5}, {1, 7} };
    auto out2 = publish_minimal_ref(rank_of, 2, 2);
    auto out3 = publish_minimal_ref(rank_of, 2, 3);
    check(out2.size() == 2, "C1: cap=2 yields exactly 2 ids");
    check(out2.size() == 2 && out2[0] == 5 && out2[1] == 6, "C1: rank-major order with dedup (all rank0 then rank1) = [5,6]");
    check(out3.size() == 3 && out3[0] == 5 && out3[1] == 6 && out3[2] == 7, "C1: cap=3 -> [5,6,7] (rank0 first, dedup e5)");

    // ---- a minimal swap for the swap-level cases ----
    ForesightSwap fs;
    check(fs.init(2, n_layers, n_expert, card, devs, err), "init(): slots allocated (mock CUDA)");
    if (fs.slot == nullptr) { std::fprintf(stderr, "init err: %s\n", err.c_str()); return 1; }
    fs.minimal = true; fs.min_ranks = 2; fs.min_per_layer = 2; fs.min_inflight = 1; fs.min_keep = 4;
    fs.completed.store(1, std::memory_order_release);

    // ---- case 2: inflight=1 backpressure for predictions, real miss not blocked ----
    // Predict a FUTURE target layer (1 > card_at_layer 0) so the copy stays queued (it is not stale-dropped)
    // while the filler's H2D is blocked; the second prediction is then refused by the per-card inflight cap.
    mock::block_h2d.store(true, std::memory_order_release);   // hold the filler so the first copy stays queued
    int64_t bp0 = (int64_t) fs.min_backpressure.load();
    fs.predict(&src, 1, 1);   // first prediction queued (layer 1 is future) -> inflight becomes 1
    check(poll_until([&] { return (int64_t) fs.min_queued.load() >= 1; }, 1000), "C2: first prediction queued (min_queued>=1)");
    fs.predict(&src, 1, 2);   // second prediction refused by inflight=1
    check((int64_t) fs.min_backpressure.load() > bp0, "C2: second prediction refused by per-card inflight limit");
    fs.note_miss(&src, 1, 2);  // a real request for the same (layer,expert) must NOT be blocked by prediction inflight
    check(fs.where[(size_t) (1 * n_expert + 2)] >= 0 || (int64_t) fs.copies > 0,
          "C2: a real request is admitted despite the prediction backpressure");
    mock::release.store(true, std::memory_order_release);
    mock::block_h2d.store(false, std::memory_order_release);
    poll_until([&] { unsigned long long q = 0; return fs.take(1, 2, q); }, 2000);

    // ---- case 3: a prediction whose target layer is already reached is dropped stale before H2D (no copy) ----
    // Fresh swap: its per-card inflight starts at 0, so the staleness path is isolated from case 2's carry-over.
    ForesightSwap fsA;
    check(fsA.init(2, n_layers, n_expert, card, devs, err), "C3: fsA init ok");
    fsA.minimal = true; fsA.min_inflight = 1; fsA.min_keep = 4;
    fsA.completed.store(10, std::memory_order_release);
    fsA.card_at_layer[0].store(2, std::memory_order_relaxed);   // fsminfix: dispatch strictly PAST layer 1
    int64_t stale0 = (int64_t) fsA.min_stale.load();
    int64_t started0 = (int64_t) fsA.min_started.load();
    fsA.predict(&src, 1, 4);     // target 1 < at_layer 2 -> the worker must drop it before H2D
    check(poll_until([&] { return (int64_t) fsA.min_stale.load() > stale0; }, 1000),
          "C3: a prediction whose target layer was reached is dropped stale before H2D");
    check((int64_t) fsA.min_started.load() == started0,
          "C3: the stale prediction started no H2D copy (min_started unchanged)");

    // ---- case 4: a FUTURE prediction is launched normally; a real request is never stale-dropped ----
    // Fresh swap with at_layer 0 so layer 1 is genuinely in the future.
    ForesightSwap fsB;
    check(fsB.init(2, n_layers, n_expert, card, devs, err), "C4: fsB init ok");
    fsB.minimal = true; fsB.min_inflight = 4; fsB.min_keep = 4;
    fsB.completed.store(10, std::memory_order_release);
    int64_t started1 = (int64_t) fsB.min_started.load();
    fsB.predict(&src, 1, 4);     // target layer 1 > at_layer 0 -> launched normally (no stale drop)
    bool started = poll_until([&] { return (int64_t) fsB.min_started.load() > started1; }, 1000);
    check(started, "C4: a future prediction is launched normally (target layer not yet reached)");
    fsB.note_miss(&src, 1, 5);   // a real request at the dispatch's layer is never treated as a stale prediction
    check(fsB.where[(size_t) (1 * n_expert + 5)] >= 0 || (int64_t) fsB.copies > 0,
          "C4: a real request at the dispatch's layer is not dropped by the stale rule");

    // ---- case 5: a stale drop leaves no dangling `where`, slot reusable ----
    // Force a queued prediction, then advance the dispatch clock past its layer so the worker stale-drops it,
    // then confirm where[] for that expert is back to -1 and a new prediction can take its slot.
    ForesightSwap fs2;
    check(fs2.init(2, n_layers, n_expert, card, devs, err), "C5: fs2 init ok");
    fs2.minimal = true; fs2.min_inflight = 1; fs2.min_keep = 4;
    fs2.completed.store(10, std::memory_order_release);
    mock::block_h2d.store(true, std::memory_order_release);
    fs2.note_miss(&src, 0, 0);          // clock at layer 0
    fs2.predict(&src, 1, 0);            // queued for layer 1, filler blocked -> stays queued
    poll_until([&] { return fs2.where[(size_t) (1 * n_expert + 0)] >= 0; }, 1000);
    fs2.card_at_layer[0].store(2, std::memory_order_relaxed);   // fsminfix: advance strictly past layer 1: the queued prediction is now stale
    mock::release.store(true, std::memory_order_release);
    mock::block_h2d.store(false, std::memory_order_release);
    check(poll_until([&] { return fs2.where[(size_t) (1 * n_expert + 0)] == -1 && (int64_t) fs2.min_stale.load() >= 1; }, 1500),
          "C5: stale drop clears `where` (no dangling pointer) and the slot is reusable");

    // ---- case 6: destruction with queued predictions: no race, no leak (object exits cleanly) ----
    {
        ForesightSwap fs3;
        check(fs3.init(2, n_layers, n_expert, card, devs, err), "C6: fs3 init ok");
        fs3.minimal = true; fs3.min_inflight = 4; fs3.min_keep = 4;
        fs3.completed.store(20, std::memory_order_release);
        mock::block_h2d.store(true, std::memory_order_release);
        for (int e = 1; e <= 4; ++e) fs3.predict(&src, 1, e);   // queue predictions (filler blocked)
        mock::release.store(true, std::memory_order_release);
        mock::block_h2d.store(false, std::memory_order_release);
    }   // destructor runs: must join the filler and free slots without hanging
    check(true, "C6: destruction with queued predictions returned cleanly (filler joined, no hang)");

    // ---- case 7: variables absent (minimal=false) -> legacy semantics, min_* never move ----
    ForesightSwap legacy;
    check(legacy.init(2, n_layers, n_expert, card, devs, err), "C7: legacy swap init ok");
    check(legacy.minimal == false, "C7: minimal defaults to OFF");
    legacy.completed.store(1, std::memory_order_release);
    int64_t copies0 = (int64_t) legacy.copies;
    int64_t predicted0 = (int64_t) legacy.predicted;
    legacy.predict(&src, 0, 1);        // legacy predict: bumps predicted/copies, no min_* effect
    poll_until([&] { unsigned long long q = 0; return legacy.take(0, 1, q); }, 1500);
    legacy.note_miss(&src, 0, 2);
    check((int64_t) legacy.predicted > predicted0 && (int64_t) legacy.copies > copies0,
          "C7: legacy predict/note_miss behave as bin-fsm3 (predicted/copies advance)");
    check((int64_t) legacy.min_queued.load() == 0 && (int64_t) legacy.min_started.load() == 0 &&
          (int64_t) legacy.min_backpressure.load() == 0 && (int64_t) legacy.min_stale.load() == 0,
          "C7: with minimal OFF the min_* counters never move (default path byte-identical)");

    // ---- case 8/9/10 (fsminfix): predicted copies complete WITHOUT take() and free their inflight slot ----
    // Proves the corrected lifetime: card_inflight_min tracks queued+H2D-not-terminated predictions, released
    // exactly once at completion confirmation, so it never blocks new predictions for their whole life.
    {
        ForesightSwap fsF;
        check(fsF.init(2, n_layers, n_expert, card, devs, err), "C8: fsF init ok");
        fsF.minimal = true; fsF.min_inflight = 1; fsF.min_keep = 4;
        fsF.completed.store(10, std::memory_order_release);
        mock::block_h2d.store(false, std::memory_order_release);
        mock::release.store(true, std::memory_order_release);
        fsF.predict(&src, 1, 1);            // predicted copy launched (recorded) but NEVER served
        check(poll_until([&] { return (int64_t) fsF.min_started.load() >= 1; }, 1500), "C8: first predicted copy started");
        int64_t bp0 = (int64_t) fsF.min_backpressure.load();
        fsF.predict(&src, 1, 2);            // the reap at the top of request_locked frees the completed e1 -> e2 admitted
        check(poll_until([&] { return (int64_t) fsF.min_queued.load() >= 2; }, 1500),
              "C9: a completed, never-served prediction freed its inflight slot (e2 admitted)");
        check((int64_t) fsF.min_backpressure.load() == bp0, "C9: no spurious backpressure from a completed prediction");
        for (int e = 3; e <= 5; ++e) {      // each next predict waits for the previous to complete, then reaps it
            poll_until([&] { return (int64_t) fsF.min_started.load() >= (int64_t) (e - 1); }, 1500);
            fsF.predict(&src, 1, e);
        }
        check((int64_t) fsF.min_backpressure.load() == bp0,
              "C10: sequential completed predictions never block (no lifetime refusal)");
        // layer 1 has only 2 slots and anti-churn keeps completed-unserved predictions, so at most 2 queue;
        // the point is that the reap freed the completed e1 so e2 got in (no lifetime refusal) and inflight
        // stayed within its limit (never stuck >0, no leak/double-decrement).
        check((int64_t) fsF.min_queued.load() >= 2 &&
              fsF.card_inflight_min[0] >= 0 && fsF.card_inflight_min[0] <= fsF.min_inflight,
              "C10: completed prediction freed its slot (>=2 queued) and inflight never exceeded its limit (no leak)");
    }

    // ---- case 12 (fsminfix): a predicted copy protects its slot only until its H2D completes ----
    {
        ForesightSwap fsP;
        check(fsP.init(2, n_layers, n_expert, card, devs, err), "C12: fsP init ok");
        fsP.minimal = true; fsP.min_inflight = 1; fsP.min_keep = 4;
        fsP.completed.store(10, std::memory_order_release);
        mock::release.store(true, std::memory_order_release);
        mock::block_h2d.store(true, std::memory_order_release);   // e1 queued, its H2D not finished -> not reaped
        fsP.predict(&src, 1, 1);
        check(poll_until([&] { return fsP.where[(size_t) (1 * n_expert + 1)] >= 0; }, 1000), "C12: unfinished prediction occupies a slot");
        int64_t bp0 = (int64_t) fsP.min_backpressure.load();
        fsP.predict(&src, 1, 2);            // e1 not completed -> its slot is protected -> e2 refused (never reused mid-H2D)
        check((int64_t) fsP.min_backpressure.load() > bp0, "C12: an unfinished predicted copy protects its slot (refused reuse)");
        mock::release.store(true, std::memory_order_release);
        mock::block_h2d.store(false, std::memory_order_release);
        poll_until([&] { return (int64_t) fsP.min_started.load() >= 1; }, 1500);   // e1 completes (recorded)
        fsP.predict(&src, 1, 2);            // reap frees the now-completed e1 -> admitted
        check(poll_until([&] { return (int64_t) fsP.min_queued.load() >= 2; }, 1500),
              "C12: after completion a new prediction is admitted (protected only until completion)");
    }

    // ---- case 13 (fsminfix): strict staleness — entry into the target layer no longer kills a prediction ----
    {
        ForesightSwap fsT;
        check(fsT.init(2, n_layers, n_expert, card, devs, err), "C13: fsT init ok");
        fsT.minimal = true; fsT.min_inflight = 2; fsT.min_keep = 4;
        fsT.completed.store(10, std::memory_order_release);
        mock::block_h2d.store(false, std::memory_order_release);
        mock::release.store(true, std::memory_order_release);
        // (a) target == at_layer: launched, not dropped (mere entry into the target is not stale).
        fsT.note_miss(&src, 1, 0);          // advance the dispatch clock to layer 1
        int64_t st0 = (int64_t) fsT.min_started.load();
        int64_t sl0 = (int64_t) fsT.min_stale.load();
        fsT.predict(&src, 1, 3);            // target 1 == at_layer 1: NOT stale -> launched
        check(poll_until([&] { return (int64_t) fsT.min_started.load() > st0; }, 1500),
              "C13: a prediction at the dispatch's current layer is launched, not dropped (mere entry is not stale)");
        check((int64_t) fsT.min_stale.load() == sl0, "C13: entering the target layer does not mark the prediction stale");
        // (b) strictly past: a fresh swap with the clock set directly (both slots free) and the filler blocked,
        //     so the prediction is QUEUED, then the dispatch is advanced strictly past its target; the worker
        //     must drop it before H2D (no copy started).  Mirrors the proven queued-staleness pattern.
        ForesightSwap fsU;
        check(fsU.init(2, n_layers, n_expert, card, devs, err), "C13: fsU init ok");
        fsU.minimal = true; fsU.min_inflight = 4; fsU.min_keep = 4;
        fsU.completed.store(10, std::memory_order_release);
        fsU.card_at_layer[0].store(1, std::memory_order_relaxed);   // at_layer 1, both slots free
        mock::block_h2d.store(true, std::memory_order_release);
        int64_t st1 = (int64_t) fsU.min_started.load();
        int64_t sl1 = (int64_t) fsU.min_stale.load();
        fsU.predict(&src, 1, 5);            // queued, filler blocked -> stays queued (not started)
        check(poll_until([&] { return fsU.where[(size_t) (1 * n_expert + 5)] >= 0; }, 1000), "C13: strict-past prediction queued");
        fsU.card_at_layer[0].store(2, std::memory_order_relaxed);   // dispatch strictly PAST layer 1
        mock::release.store(true, std::memory_order_release);
        mock::block_h2d.store(false, std::memory_order_release);
        check(poll_until([&] { return (int64_t) fsU.min_stale.load() > sl1; }, 1500),
              "C13: a prediction whose target the dispatch is strictly past is dropped stale");
        check((int64_t) fsU.min_started.load() == st1, "C13: the strictly-past prediction started no H2D copy");
    }

    // ---- case 14 (fsminfix): late-take — a started predicted copy whose event is not ready at take() ----
    {
        ForesightSwap fsL;
        check(fsL.init(2, n_layers, n_expert, card, devs, err), "C14: fsL init ok");
        fsL.minimal = true; fsL.min_inflight = 1; fsL.min_keep = 4;
        fsL.completed.store(10, std::memory_order_release);
        mock::block_h2d.store(false, std::memory_order_release);
        mock::release.store(true, std::memory_order_release);
        fsL.predict(&src, 1, 6);            // launched and recorded (started)
        check(poll_until([&] { return (int64_t) fsL.min_started.load() >= 1; }, 1500), "C14: predicted copy started");
        mock::event_done_gen.store(0, std::memory_order_release);   // pretend the copy is not ready yet
        int64_t lt0 = (int64_t) fsL.min_late_take.load();
        unsigned long long q = 0;
        bool served = fsL.take(1, 6, q);
        check(!served && (int64_t) fsL.min_late_take.load() > lt0,
              "C14: a started predicted copy whose event is not ready increments late-take and serves nothing");
    }

    // ---- case 15 (fsminstale): default (drop ON) - the new pop counter tracks the classic stale drop ----
    {
        ForesightSwap fsD;
        check(fsD.init(2, n_layers, n_expert, card, devs, err), "C15: fsD init ok");
        fsD.minimal = true; fsD.min_inflight = 1; fsD.min_keep = 4;
        fsD.completed.store(10, std::memory_order_release);
        check(fsD.min_stale_drop, "C15: the stale drop is ON by default (field default)");
        fsD.card_at_layer[0].store(2, std::memory_order_relaxed);   // dispatch strictly PAST layer 1
        int64_t sl0 = (int64_t) fsD.min_stale.load();
        int64_t ap0 = (int64_t) fsD.min_stale_at_pop.load();
        int64_t st0 = (int64_t) fsD.min_started.load();
        fsD.predict(&src, 1, 4);
        check(poll_until([&] { return (int64_t) fsD.min_stale.load() > sl0; }, 1500),
              "C15: with the default the strictly-past prediction is still dropped stale");
        check((int64_t) fsD.min_stale_at_pop.load() > ap0,
              "C15: stale-at-pop is counted alongside the default drop");
        check((int64_t) fsD.min_started.load() == st0, "C15: the default-stale prediction started no copy");
        check((int64_t) fsD.min_started_late.load() == 0, "C15: no started-late when the drop is on");
    }

    // ---- case 16 (fsminstale): STRATA_FS_MIN_STALE=0 -> staleness measured only, copy kept, started-late flagged ----
    {
        ForesightSwap fsO;
        check(fsO.init(2, n_layers, n_expert, card, devs, err), "C16: fsO init ok");
        fsO.minimal = true; fsO.min_inflight = 4; fsO.min_keep = 4;
        fsO.min_stale_drop = false;                        // the experimental switch, as the env parse sets it
        fsO.completed.store(10, std::memory_order_release);
        fsO.card_at_layer[0].store(2, std::memory_order_relaxed);   // dispatch strictly PAST the target layer 1
        int64_t sl0 = (int64_t) fsO.min_stale.load();
        int64_t ap0 = (int64_t) fsO.min_stale_at_predict.load();
        int64_t po0 = (int64_t) fsO.min_stale_at_pop.load();
        fsO.predict(&src, 1, 4);                           // published late: its target is already passed
        check((int64_t) fsO.min_stale_at_predict.load() > ap0, "C16: stale-at-predict counted at entry (drop off)");
        check((int64_t) fsO.min_lag_layers_sum.load() >= 1 && (int64_t) fsO.min_lag_layers_max.load() >= 1,
              "C16: lag-layers-sum/max record the predict lag (card_at_layer - target = 1)");
        check(poll_until([&] { return (int64_t) fsO.min_stale_at_pop.load() > po0; }, 1500),
              "C16: stale-at-pop counted at pop even with the drop off");
        check((int64_t) fsO.min_stale.load() == sl0, "C16: no stale drop with STRATA_FS_MIN_STALE=0 (min_stale unchanged)");
        check(poll_until([&] { return (int64_t) fsO.min_started.load() >= 1; }, 1500),
              "C16: the strictly-past prediction is kept and its copy started (not dropped)");
        check((int64_t) fsO.min_started_late.load() >= 1,
              "C16: started-late flags a copy started only after its target layer was passed");
        check(fsO.where[(size_t) (1 * n_expert + 4)] >= 0, "C16: the kept prediction still owns its slot");
        check((int64_t) fsO.min_backpressure.load() == 0, "C16: no spurious backpressure in this flow");
    }

    // ---- case 17 (fsminstale): real (non-predicted) requests never touch the predicted-only counters ----
    {
        ForesightSwap fsR;
        check(fsR.init(2, n_layers, n_expert, card, devs, err), "C17: fsR init ok");
        fsR.minimal = true; fsR.min_inflight = 4; fsR.min_keep = 4;
        fsR.completed.store(10, std::memory_order_release);
        fsR.card_at_layer[0].store(1, std::memory_order_relaxed);   // a request 'late' for a prediction would be
        int64_t ap0 = (int64_t) fsR.min_stale_at_predict.load();
        int64_t po0 = (int64_t) fsR.min_stale_at_pop.load();
        int64_t lt0 = (int64_t) fsR.min_started_late.load();
        int64_t lg0 = (int64_t) fsR.min_lag_layers_sum.load();
        int64_t mc0 = (int64_t) mock::memcpy_calls.load();
        int64_t cp0 = (int64_t) fsR.copies;
        fsR.note_miss(&src, 0, 3);   // a REAL request (never stale-dropped, never counted in predicted-only counters)
        check((int64_t) fsR.copies > cp0, "C17: the real request was admitted (copies advanced)");
        check(poll_until([&] { return (int64_t) mock::memcpy_calls.load() > mc0; }, 1500),
              "C17: the real request started its H2D copy (min_started is predicted-only by design)");
        check((int64_t) fsR.min_stale_at_predict.load() == ap0 && (int64_t) fsR.min_stale_at_pop.load() == po0 &&
              (int64_t) fsR.min_started_late.load() == lt0 && (int64_t) fsR.min_lag_layers_sum.load() == lg0,
              "C17: a real request never moves predicted-only counters");
    }

    // ---- case 18 (fsminstale): env parsing of STRATA_FS_MIN_STALE (default 1 preserved) ----
    {
        setenv("STRATA_FS_SLOTS", "2", 1);
        ForesightSwap* f1 = foresight_swap_from_env(n_layers, n_expert, card, devs);
        check(f1 != nullptr, "C18: foresight_swap_from_env built a swap (mock CUDA)");
        if (f1) { check(f1->min_stale_drop, "C18: STRATA_FS_MIN_STALE unset -> drop ON (default preserved)"); delete f1; }
        setenv("STRATA_FS_MIN_STALE", "0", 1);
        ForesightSwap* f2 = foresight_swap_from_env(n_layers, n_expert, card, devs);
        check(f2 != nullptr, "C18: swap built with the switch at 0");
        if (f2) { check(!f2->min_stale_drop, "C18: STRATA_FS_MIN_STALE=0 -> drop off"); delete f2; }
        setenv("STRATA_FS_MIN_STALE", "1", 1);
        ForesightSwap* f3 = foresight_swap_from_env(n_layers, n_expert, card, devs);
        if (f3) { check(f3->min_stale_drop, "C18: STRATA_FS_MIN_STALE=1 -> drop on"); delete f3; }
        unsetenv("STRATA_FS_MIN_STALE");
        unsetenv("STRATA_FS_SLOTS");
    }

    std::printf("\n%s (%d failures)\n", failures == 0 ? "ALL PASS" : "FAILURES", failures);
    return failures == 0 ? 0 : 1;
}
