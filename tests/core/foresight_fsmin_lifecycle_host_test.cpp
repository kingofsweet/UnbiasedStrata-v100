// tests/core/foresight_fsmin_lifecycle_host_test.cpp - v100opt lacopy lifecycle diagnostic (CPU only,
// no GPU, no engine run).  Drives the REAL strata::core::ForesightSwap with the fsmin (minimal) policy
// through the same mock CUDA backend (GNU --wrap) used by foresight_swap_host_test.  It demonstrates the
// exact failure the first two LA-COPY runs showed (22k published, ~150 useful, huge stale-at-predict /
// stale-at-pop / pred_expired, lag-layers-max ~ stage-depth) even though copy_fresh_ids read FRESH:
//
//   ForesightSwap's staleness clock `card_at_layer[card]` is a per-card HIGH-WATER layer.  It is advanced
//   only by take()/note_miss() via `while (layer > cur && CAS(cur,layer))` and is never wrapped per window.
//   After one full window the engine has walked the card to the stage's top layer, so card_at_layer sits at
//   the top for the rest of the run.  An ANTICIPATORY predicted copy aimed at a LOWER target (a layer the
//   engine will only reach in the NEXT window) then satisfies `card_at_layer > target`, so request_locked()
//   flags it stale-at-predict (lag = card_at_layer - target) and fill_loop() drops it before H2D
//   (min_stale_drop=1) -> pred_expired.  This clock is independent of the in-graph prediction epoch, so a
//   fresh prediction (H2) is still killed.  A copy aimed at the CURRENT high-water layer or a future layer
//   is allowed.  Therefore the swap tolerates only late/now targets, not anticipatory ones -> structure.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

static int64_t mock_ev_seq = 0;
static std::atomic<int64_t> mock_event_done_gen{0};
#include "strata/core/expert_source.hpp"
#include "strata/core/foresight_swap.hpp"

extern "C" cudaError_t __wrap_cudaMalloc(void** p, size_t n) { *p = std::malloc(n); return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaFree(void* p) { std::free(p); return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    if (dst && src && n) std::memcpy(dst, src, n); return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {
    return __wrap_cudaMemcpy(dst, src, n, cudaMemcpyDefault); }
extern "C" cudaError_t __wrap_cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) { *s = (cudaStream_t)(uintptr_t)1; return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaDeviceSynchronize() { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaSetDevice(int) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaGetLastError() { return cudaSuccess; }
extern "C" const char* __wrap_cudaGetErrorString(cudaError_t) { return "mock"; }
extern "C" cudaError_t __wrap_cudaEventCreateWithFlags(cudaEvent_t* e, unsigned int) { *e = (cudaEvent_t)(uintptr_t)(++mock_ev_seq); return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaEventRecord(cudaEvent_t e, cudaStream_t) { mock_event_done_gen.store((int64_t)(uintptr_t)e, std::memory_order_release); return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaEventQuery(cudaEvent_t e) {
    if (mock_event_done_gen.load(std::memory_order_acquire) >= (int64_t)(uintptr_t)e) return cudaSuccess; return cudaErrorNotReady; }
extern "C" cudaError_t __wrap_cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }

namespace { std::vector<uint8_t> g_blob; }
class MockSource : public strata::core::ExpertSource {
  public:
    static constexpr size_t kBlob = 1382400;
    MockSource() { g_blob.assign((size_t) 4 * 8 * kBlob, 0);
                   for (size_t i = 0; i < g_blob.size(); i += kBlob) g_blob[i] = (uint8_t)((i / kBlob) & 0xff); }
    const uint8_t* blob(int64_t l, int64_t e) override { size_t off = (size_t)((l * 8 + e) * kBlob); return off < g_blob.size() ? g_blob.data() + off : nullptr; }
    bool pinned(int64_t, int64_t) const override { return true; }
};
int failures = 0;
void check(bool ok, const char* what) { std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what); std::fflush(stdout); if (!ok) ++failures; }
template <typename Fn> bool poll_until(Fn fn, int ms) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (std::chrono::steady_clock::now() < end) { if (fn()) return true; std::this_thread::yield(); } return fn(); }
using namespace strata::core;

int main() {
    const int64_t n_layers = 4, n_expert = 8;
    std::vector<int> card((size_t) n_layers, 0);   // all layers on card 0
    std::vector<int> devs{0};
    MockSource src;
    std::string err;

    ForesightSwap fs;
    fs.minimal = true;            // fsmin policy ON (this is where the stale drop lives)
    fs.min_stale_drop = true;     // STRATA_FS_MIN_STALE=1 (default): the drop is active
    fs.min_inflight = 8;          // disable per-card backpressure so we measure staleness, not refusals
    check(fs.init(4, n_layers, n_expert, card, devs, err), "init(): 4 layers, fsmin on, mock CUDA");
    if (fs.slot == nullptr) { std::fprintf(stderr, "init err: %s\n", err.c_str()); return 1; }
    fs.budget = 32;
    fs.completed.store(1, std::memory_order_release);

    // The high-water clock starts at 0.
    check(fs.card_at_layer[0].load(std::memory_order_relaxed) == 0, "card_at_layer starts at 0");

    // Window W: the engine walks the card to its top layer (L=3).  note_miss (the pool path) advances the
    // monotone clock to the current dispatch layer, exactly as the real serve loop does at each dispatch.
    fs.note_miss(&src, 3, 0);    // dispatch reached layer 3 -> card_at_layer = 3 (high water)
    check(fs.card_at_layer[0].load(std::memory_order_relaxed) == 3, "after a walk to layer 3, card_at_layer = 3 (high water, never rewound)");

    // Anticipatory predictions for the NEXT window's LOW layers.  Each is a fresh, well-before-target copy
    // (the H2 arm's whole point).  But card_at_layer is already 3 > these targets -> stale-at-predict.
    uint64_t sp0 = fs.min_stale_at_predict.load(std::memory_order_relaxed);
    fs.predict(&src, 0, 4);      // copy for layer 0 of the upcoming window
    fs.predict(&src, 1, 5);      // copy for layer 1
    fs.predict(&src, 2, 6);      // copy for layer 2
    uint64_t sp1 = fs.min_stale_at_predict.load(std::memory_order_relaxed);
    check(sp1 - sp0 == 3, "anticipatory predicts for layers 0/1/2 are ALL flagged stale-at-predict (card_at_layer 3 > target)");
    check(fs.min_lag_layers_max.load(std::memory_order_relaxed) == 3, "lag-layers-max == card_at_layer - lowest target = 3");

    // Let the filler pop them: stale-at-pop and (drop ON) pred_expired, pred_used stays 0.
    check(poll_until([&] { return fs.min_stale_at_pop.load(std::memory_order_relaxed) >= 3; }, 3000),
          "filler pops the anticipatory copies as stale-at-pop");
    check(poll_until([&] { return fs.pred_expired >= 3; }, 3000),
          "stale-drop ON -> the anticipatory copies are dropped before H2D (pred_expired >= 3)");
    check(fs.pred_used == 0, "none of the anticipatory copies was ever served (pred_used == 0)");

    // Control: a copy aimed at the CURRENT high-water layer (target == card_at_layer) is NOT stale-at-predict
    // (the rule is strict >), so it survives to start its H2D.  This is a LATE copy, not an anticipatory one.
    {
        uint64_t b0 = fs.min_stale_at_predict.load(std::memory_order_relaxed);
        fs.predict(&src, 3, 1);
        check(fs.min_stale_at_predict.load(std::memory_order_relaxed) == b0, "a copy aimed AT the high-water layer (target == card_at_layer) is NOT stale-at-predict");
        check(poll_until([&] { return fs.min_started.load(std::memory_order_relaxed) >= 1; }, 3000),
              "that late copy actually starts its H2D (min_started >= 1)");
    }

    // Contrast the mechanism: the staleness is NOT the in-graph epoch/window (copy_fresh_ids would read these
    // fresh).  It is the swap's own monotone high-water clock.  Show the clock survives any number of
    // 'new windows' (completed advancing) -- there is no per-window wrap to reset it.
    fs.completed.store(2, std::memory_order_release);
    fs.completed.store(9, std::memory_order_release);
    check(fs.card_at_layer[0].load(std::memory_order_relaxed) == 3,
          "advancing `completed` (new windows) does NOT rewind card_at_layer -> the next window's low targets stay stale");

    std::printf("\n%s (%d failures)\n", failures == 0 ? "ALL PASS" : "FAILURES", failures);
    return failures ? 1 : 0;
}
