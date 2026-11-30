// tests/core/fsm3_fs_detach_host_test.cpp - v100opt fsm3conn host test (CPU only, no GPU, no engine run).
// Drives the REAL strata::core::RouterLookahead (M3 async ON) against the REAL strata::core::ForesightSwap
// (mock CUDA via GNU --wrap) to prove the M3 -> Foresight connection and its detach protocol:
//   A1  async + swap + ahead armed: after the prediction's collection and warm, the swap's counters show
//       predicted > 0 and copies > 0, over EXACTLY the prediction's `want` list (per-token top k_, deduped,
//       host_res-filtered: the resident-filter run predicts 3 where the all-miss run predicts 4, never a
//       blind n_expert ids).
//   A2  the gate arms: ahead OFF (set_foresight_ahead(false), the STRATA_FS_AHEAD=0 figure) or no swap
//       attached -> zero predict, while src_->warm still happens (warming unchanged).
//   A3  detach protocol: with a predict active (a queued job whose swap call is in flight) detach DEFERS;
//       submits meanwhile are not blocked; jobs queued before the detach are processed AFTER it with zero
//       new predict; then the swap is destroyed while the predictor lives - no block, no UAF, counters frozen.
//   H3  the sync path (run(), busy_) is unweakened: detach still defers during a sync prediction.
// Pacing: steady_clock + yield only (no libc sleep).
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "strata/core/expert_source.hpp"
#include "strata/core/foresight_swap.hpp"

// ---- mock CUDA backend (GNU --wrap): identical shape to foresight_swap_host_test.cpp -----------------
namespace mock {
std::atomic<int64_t> memcpy_calls{0};
std::atomic<bool> slow_blob{false};
std::atomic<bool> blob_release{false};
std::atomic<int64_t> event_done_gen{0};
int64_t ev_seq = 0;
}

extern "C" cudaError_t __wrap_cudaMalloc(void** p, size_t n) { *p = std::malloc(n); return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaFree(void* p) { std::free(p); return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    mock::memcpy_calls.fetch_add(1, std::memory_order_relaxed);
    if (dst != nullptr && src != nullptr && n) std::memcpy(dst, src, n);
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {
    return __wrap_cudaMemcpy(dst, src, n, cudaMemcpyDefault);
}
extern "C" cudaError_t __wrap_cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) {
    *s = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(1)); return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaDeviceSynchronize() { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaSetDevice(int) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaGetLastError() { return cudaSuccess; }
extern "C" const char* __wrap_cudaGetErrorString(cudaError_t) { return "mock"; }
extern "C" cudaError_t __wrap_cudaEventCreateWithFlags(cudaEvent_t* e, unsigned int) {
    *e = reinterpret_cast<cudaEvent_t>(static_cast<uintptr_t>(++mock::ev_seq)); return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaEventRecord(cudaEvent_t e, cudaStream_t) {
    mock::event_done_gen.store((int64_t) (uintptr_t) e, std::memory_order_release); return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaEventQuery(cudaEvent_t e) {
    if (mock::event_done_gen.load(std::memory_order_acquire) >= (int64_t) (uintptr_t) e) return cudaSuccess;
    return cudaErrorNotReady;
}
extern "C" cudaError_t __wrap_cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudart() { return cudaSuccess; }

// ---- an ExpertSource that counts warm() (async path) and pinned() (swap copies) ---------------------
namespace {
static std::vector<uint8_t> g_blob;
class CountingSource : public strata::core::ExpertSource {
public:
    static constexpr size_t kBlob = 1382400;      // expert_layout().blob_bytes() (see foresight_swap_host_test)
    std::atomic<int64_t> warms_{0};        // experts warmed (n per call)
    std::atomic<int64_t> warm_calls_{0};      // warm() CALLS: one per prediction the predictor consumed
    CountingSource() {
        g_blob.assign((size_t) 8 * 8 * kBlob, 0);
        for (size_t i = 0; i < g_blob.size(); i += kBlob) g_blob[i] = (uint8_t) ((i / kBlob) & 0xff);
    }
    const uint8_t* blob(int64_t l, int64_t e) override {
        // v100opt fsm3conn (A3): optionally hold the swap's request inside the look-ahead's predict window -
        // this is the "predict actif" the detach has to wait for.  It never blocks submit(): the predictor
        // holds no RouterLookahead lock here.
        if (mock::slow_blob.load(std::memory_order_acquire)) {
            const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!mock::blob_release.load(std::memory_order_acquire) &&
                   std::chrono::steady_clock::now() < end) std::this_thread::yield();
        }
        size_t off = (size_t) ((l * 8 + e) * kBlob);
        return off < g_blob.size() ? g_blob.data() + off : nullptr;
    }
    bool pinned(int64_t, int64_t) const override { return true; }
    void warm(int64_t, const int64_t* e, int64_t n) override {
        (void) e; warms_.fetch_add(n, std::memory_order_relaxed);
        warm_calls_.fetch_add(1, std::memory_order_relaxed);
    }
    bool warms() const override { return true; }
};

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what); std::fflush(stdout);
    if (!ok) ++failures;
}
template <typename Fn> bool poll_until(Fn fn, int ms) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (std::chrono::steady_clock::now() < end) { if (fn()) return true; std::this_thread::yield(); }
    return fn();
}

// Deterministic routers: expert e's row carries bf16(e+1) in column 0 and zeros elsewhere, and x carries
// 1.0f in column 0 - so every token's logits are exactly 1..n_expert and the top k_ are the ids
// n_expert-1 .. n_expert-k_.  No ties, no permutation doubt in the assertions below.
std::vector<std::vector<uint16_t>> make_routers(int64_t n_layers, int64_t n_expert, int64_t n_embd) {
    std::vector<std::vector<uint16_t>> routers((size_t) n_layers, std::vector<uint16_t>((size_t) (n_expert * n_embd), 0));
    for (int64_t l = 0; l < n_layers; ++l)
        for (int64_t e = 0; e < n_expert; ++e) {
            const float f = (float) (e + 1);
            uint32_t bits; std::memcpy(&bits, &f, sizeof bits);
            routers[(size_t) l][(size_t) (e * n_embd)] = (uint16_t) (bits >> 16);
        }
    return routers;
}
}  // namespace

using namespace strata::core;

struct Case {
    int64_t n_embd = 16, n_expert = 24;
    int k = 4, n_layers = 3;
    int nt = 1;
    std::vector<int> card{0, 0, 0};
    std::vector<int> devs{0};
};

// One async (M3) predictor with no GPU attached (the CPU-fallback consumption: the whole job queue drains,
// no GPU is ever touched), against a fresh swap.  Returns the swap's predicted/copies after `submits`
// paced submissions; `host_res` optionally marks some (layer, expert) resident (>= 0).
static void run_async_case(const char* tag, bool ahead, bool attach_fs, const int32_t* host_res,
                           int64_t& out_predicted, int64_t& out_copies, int64_t& out_warms, int64_t& out_drops) {
    Case c;
    CountingSource src;
    std::string err;
    RouterLookahead la;
    la.set_gpu_async(true);
    std::unique_ptr<ForesightSwap> fs;
    if (attach_fs) {
        fs = std::make_unique<ForesightSwap>();
        if (!fs->init(4, c.n_layers, c.n_expert, c.card, c.devs, err)) {
            std::printf("FAIL  %s: swap init: %s\n", tag, err.c_str()); ++failures; return;
        }
        fs->budget = 8;                      // the fsm3 run recipe's STRATA_FS_BUDGET=8
        fs->completed.store(1, std::memory_order_release);
        la.set_foresight(fs.get());
    }
    la.set_foresight_ahead(ahead);
    auto routers = make_routers(c.n_layers, c.n_expert, c.n_embd);
    if (!la.start(std::move(routers), c.n_embd, c.n_expert, c.k, &src, err, true)) {
        std::printf("FAIL  %s: start(): %s\n", tag, err.c_str()); ++failures; return;
    }
    std::vector<float> x((size_t) (8 * c.n_embd), 0.0f);
    x[0] = 1.0f;
    for (int i = 0; i < 8; ++i) {
        la.submit(0, x.data(), c.nt, host_res);          // target layer 1 every time
        if (!poll_until([&] { return src.warm_calls_.load(std::memory_order_relaxed) >= (int64_t) (i + 1); }, 3000)) break;
    }
    poll_until([&] { return la.foresight_active() == 0; }, 2000);
    out_predicted = fs ? fs->predicted : 0;
    out_copies = fs ? fs->copies : 0;
    out_warms = src.warm_calls_.load(std::memory_order_relaxed);
    out_drops = la.async_job_drops();
    if (fs) la.set_foresight(nullptr);   // detach before the swap leaves (the FsDetach contract)
}

// A1/A2: the four gate arms of the M3 -> Foresight connection.
static void run_connection_probe() {
    int64_t p = 0, cp = 0, w = 0, d = 0;
    run_async_case("A1-allmiss", true, true, nullptr, p, cp, w, d);
    std::printf("      A1 all-miss: predicted %lld copies %lld warms %lld drops %lld\n",
                (long long) p, (long long) cp, (long long) w, (long long) d);
    check(p == 4,  "A1: async+FS+ahead publishes exactly the prediction's top-k list (4 predicted copies)");
    check(cp == 4, "A1: the swap issued the 4 copies the look-ahead asked for");
    check(w == 8 && d == 0, "A1: warming and the bounded queue are unchanged (8 warms, 0 drops)");

    // The same prediction with expert 23 (a top-k id) resident: it leaves `want`, so 3 copies, not 4.
    Case c; std::vector<int32_t> hr((size_t) (c.n_layers * c.n_expert), -1);
    hr[(size_t) (1 * c.n_expert + 23)] = 0;   // on the GPU cache: never copied ahead
    run_async_case("A1-resident", true, true, hr.data(), p, cp, w, d);
    std::printf("      A1 resident: predicted %lld copies %lld warms %lld drops %lld\n",
                (long long) p, (long long) cp, (long long) w, (long long) d);
    check(p == 3, "A1: host_res filtering is reproduced (3 predicted copies, the resident top-k id skipped)");
    check(cp == 3 && p < c.n_expert, "A1: the publish list is the want list - never a blind n_expert blast");

    run_async_case("A2-ahead-off", false, true, nullptr, p, cp, w, d);
    check(p == 0 && cp == 0 && w == 8 && d == 0,
          "A2: ahead=0 (STRATA_FS_AHEAD=0) -> zero predict/copies, warming intact");

    run_async_case("A2-no-fs", true, false, nullptr, p, cp, w, d);
    check(p == 0 && cp == 0 && w == 8 && d == 0,
          "A2: no swap (FS absent / stats-only M3) -> zero predict, warming intact");
}

// A3: the detach protocol on the async path - deferral, queued jobs, destruction.
static void run_detach_probe() {
    Case c;
    CountingSource src;
    std::string err;
    RouterLookahead la;
    la.set_gpu_async(true);
    auto fs = std::make_unique<ForesightSwap>();
    check(fs->init(4, c.n_layers, c.n_expert, c.card, c.devs, err), "A3: ForesightSwap init ok (mock CUDA)");
    if (fs->slot == nullptr) { std::fprintf(stderr, "init err: %s\n", err.c_str()); ++failures; return; }
    fs->budget = 8;
    fs->completed.store(1, std::memory_order_release);
    la.set_foresight(fs.get());
    la.set_foresight_ahead(true);
    auto routers = make_routers(c.n_layers, c.n_expert, c.n_embd);
    if (!la.start(std::move(routers), c.n_embd, c.n_expert, c.k, &src, err, true)) {
        std::printf("FAIL  A3: start(): %s\n", err.c_str()); ++failures; return;
    }
    std::vector<float> x((size_t) (8 * c.n_embd), 0.0f);
    x[0] = 1.0f;

    // The first submission is processed with a swap call held open (blob() sleeps): that is the predict
    // in progress the detach must wait for.
    mock::slow_blob.store(true, std::memory_order_release);
    mock::blob_release.store(false, std::memory_order_release);
    la.submit(0, x.data(), c.nt, nullptr);
    check(poll_until([&] { return la.foresight_active() > 0; }, 3000),
          "A3a: a predict is in flight on the async path (foresight_active() > 0)");

    // The dispatch is never blocked while a predict runs: time a submit during the held window.
    const auto s0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 4; ++i) la.submit(0, x.data(), c.nt, nullptr);   // jobs that pile up behind the held one
    const int64_t submit_us = (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                  std::chrono::steady_clock::now() - s0).count();
    std::printf("      A3: 4 submits during an active predict took %lld us\n", (long long) submit_us);
    check(submit_us < 50000, "A3b: submit() is not blocked by an active predict (4 accepted dispatches)");

    // Detach while that predict is active: it must DEFER.
    std::atomic<bool> detached{false};
    const auto d0 = std::chrono::steady_clock::now();
    std::thread detacher([&] { la.set_foresight(nullptr); detached.store(true, std::memory_order_release); });
    poll_until([&] { return detached.load(std::memory_order_acquire); }, 400);
    const bool deferred = !detached.load(std::memory_order_acquire);
    mock::blob_release.store(true, std::memory_order_release);      // the held swap call finishes
    detacher.join();
    const int64_t detach_us = (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now() - d0).count();
    std::printf("      A3: detach while a predict was active waited %lld us\n", (long long) detach_us);
    check(deferred && detach_us > 100000,
          "A3c: set_foresight(nullptr) waits for the predict in progress (not a bare counter)");
    mock::slow_blob.store(false, std::memory_order_release);

    // After the detach returned: the jobs queued BEFORE it are processed with fs_ null -> zero new predict.
    const int64_t predicted_at_detach = fs->predicted;
    check(predicted_at_detach > 0, "A3d: the first prediction published copies before the detach");
    check(poll_until([&] { return src.warm_calls_.load(std::memory_order_relaxed) >= 5; }, 3000),
          "A3e: queued jobs are still consumed after the detach (warm reached the source)");
    check(fs->predicted == predicted_at_detach,
          "A3f: zero new predict from jobs already in the queue once the detach returned");
    check(la.async_job_drops() == 0, "A3g: no counted drops during the whole detach window");
    check(la.foresight_active() == 0, "A3h: no predict in flight after the detach");

    // Destruction while the predictor thread lives: no block, no UAF; the predictor keeps working.
    const auto r0 = std::chrono::steady_clock::now();
    fs.reset();
    const int64_t reset_us = (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                  std::chrono::steady_clock::now() - r0).count();
    std::printf("      A3: swap destruction took %lld us\n", (long long) reset_us);
    check(reset_us < 1000000, "A3i: destroying the swap after the detach does not block");
    const int64_t w_before = src.warm_calls_.load(std::memory_order_relaxed);
    for (int i = 5; i < 9; ++i) {
        la.submit(0, x.data(), c.nt, nullptr);
        if (!poll_until([&] { return src.warm_calls_.load(std::memory_order_relaxed) >= w_before + (int64_t) (i - 4); }, 3000)) break;
    }
    check(src.warm_calls_.load(std::memory_order_relaxed) >= w_before + 4 && la.async_job_drops() == 0,
          "A3j: submits after the destruction are consumed (no counted drops, no dangling fs_)");
}

int main() {
    run_connection_probe();
    run_detach_probe();

    // H3 (sync path, busy_ protection is NOT weakened): drive run() (async OFF, no GPU) with a slow warm,
    // and show set_foresight(nullptr) defers until that prediction finishes.
    {
        const int64_t n_embd = 16, n_expert = 24;
        const int k = 4, n_layers = 3, nt = 4;
        class SlowSource : public strata::core::ExpertSource {
        public:
            std::atomic<bool> entered{false}, release{false};
            const uint8_t* blob(int64_t, int64_t) override { return nullptr; }
            void warm(int64_t, const int64_t*, int64_t n) override {
                (void) n;
                entered.store(true, std::memory_order_release);
                const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(1);
                while (!release.load(std::memory_order_acquire) &&
                       std::chrono::steady_clock::now() < end) std::this_thread::yield();
            }
            bool warms() const override { return true; }
        } slow;
        std::vector<std::vector<uint16_t>> routers((size_t) n_layers,
            std::vector<uint16_t>((size_t) (n_expert * n_embd), 0x3f80 >> 1));
        std::string err;
        RouterLookahead la;                        // async OFF (the default: the M1/M2 run() path)
        if (!la.start(std::move(routers), n_embd, n_expert, k, &slow, err, true)) {
            std::printf("FAIL  H3: start() failed: %s\n", err.c_str()); ++failures;
        } else {
            std::vector<float> x((size_t) (8 * n_embd), 1.0f);
            la.submit(0, x.data(), nt, nullptr);   // a prediction the predictor picks up and warms slowly
            poll_until([&] { return slow.entered.load(std::memory_order_acquire); }, 3000);
            check(slow.entered.load(std::memory_order_acquire), "H3a: a sync prediction is in progress (warm entered)");
            const auto d0 = std::chrono::steady_clock::now();
            std::atomic<bool> detached{false};
            std::thread detacher([&] { la.set_foresight(nullptr); detached.store(true, std::memory_order_release); });
            poll_until([&] { return detached.load(std::memory_order_acquire); }, 600);   // must still be running
            const bool deferred = !detached.load(std::memory_order_acquire);
            slow.release.store(true, std::memory_order_release);
            const int64_t defer_us = (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                         std::chrono::steady_clock::now() - d0).count();
            detacher.join();
            std::printf("      detach while a sync prediction is in progress waited %lld us\n", (long long) defer_us);
            check(deferred && defer_us > 100000,
                  "H3b: set_foresight(nullptr) still defers while busy_ (the lagpu guarantee is intact)");
        }
    }

    std::printf("\n%s (%d failures)\n", failures == 0 ? "ALL PASS" : "FAILURES", failures);
    return failures == 0 ? 0 : 1;
}
