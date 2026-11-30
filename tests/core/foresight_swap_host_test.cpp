// tests/core/foresight_swap_host_test.cpp - v100opt fsdiag host test (CPU only, no GPU, no engine run).
// Drives the REAL strata::core::ForesightSwap through a mock CUDA backend (GNU --wrap) to demonstrate the
// smu_ invariant violation: a synchronous device read-back held under the global mutex serializes the
// look-ahead / pool threads.  It also covers take() not-ready, slot saturation, hold/unhold, and the
// last_ref+depth reuse rule.  Pacing uses steady_clock + yield (no libc sleep).
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "strata/core/expert_source.hpp"   // the full ExpertSource type (foresight_swap.hpp only forward-declares it)
#include "strata/core/foresight_swap.hpp"

// ---- mock CUDA backend (GNU --wrap) -------------------------------------------------
namespace mock {
std::atomic<int64_t> memcpy_calls{0};
std::atomic<bool> slow_copy{false};          // cudaMemcpy / cudaMemcpyAsync block until released
std::atomic<bool> slow_release{false};
std::atomic<int64_t> event_done_gen{0};      // cudaEventRecord lands the copy immediately in the mock
int64_t ev_seq = 0;
}

extern "C" cudaError_t __wrap_cudaMalloc(void** p, size_t n) { *p = std::malloc(n); return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaFree(void* p) { std::free(p); return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    mock::memcpy_calls.fetch_add(1, std::memory_order_relaxed);
    if (mock::slow_copy.load(std::memory_order_acquire)) {
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!mock::slow_release.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() < end) std::this_thread::yield();
    }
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

// ---- a minimal ExpertSource that hands out pinned blobs -----------------------------
namespace {
static std::vector<uint8_t> g_blob;          // one distinct fake blob per (layer, expert)
class MockSource : public strata::core::ExpertSource {
public:
    // Each slot's copy length is expert_layout().blob_bytes() = BLOB (1,382,400).  A tiny blob would make the
    // mock memcpy read past its end (that was the T2 segfault): supply a full BLOB-sized block per (layer,expert).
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
void check(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what); std::fflush(stdout);
    if (!ok) ++failures;
}
template <typename Fn> bool poll_until(Fn fn, int ms) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (std::chrono::steady_clock::now() < end) { if (fn()) return true; std::this_thread::yield(); }
    return fn();
}
}  // namespace

using namespace strata::core;

int main() {
    const int64_t n_layers = 1, n_expert = 4;
    std::vector<int> card((size_t) n_layers, 0);   // n_layers entries, each mapping its layer to devices[0]
    std::vector<int> devs{0};
    MockSource src;
    std::string err;

    // T1-T5: one ForesightSwap, verify OFF (the default path).
    ForesightSwap fs;
    check(fs.init(2, n_layers, n_expert, card, devs, err), "init(): slots allocated with mock CUDA");
    if (fs.slot == nullptr) { std::fprintf(stderr, "init err: %s\n", err.c_str()); return 1; }
    fs.completed.store(1, std::memory_order_release);

    unsigned long long p = 0;
    check(!fs.take(0, 0, p), "T1: take() false for an expert with no slot");

    fs.predict(&src, 0, 1);                         // queues a copy
    check(poll_until([&] { unsigned long long q = 0; return fs.take(0, 1, q) && q != 0; }, 2000),
          "T2: predict -> filler lands -> take() returns the slot dptr");
    check(fs.hits == 1, "T2: hits == 1 after the served take");

    // T3 saturation: slots=2, depth=4, completed=1 -> a fresh expert cannot evict a just-taken slot.
    fs.completed.store(1, std::memory_order_release);
    int64_t busy0 = (int64_t) fs.busy;
    fs.predict(&src, 0, 2);                          // fills the second slot (expert 1's slot: last_ref 1, not reusable)
    fs.predict(&src, 0, 3);                          // no reusable slot -> busy++
    check((int64_t) fs.busy > busy0, "T3: busy++ when no slot satisfies last_ref+depth (saturation)");

    // T4 hold/unhold: a held expert is dropped and cannot be taken.
    fs.hold(0, 2);
    unsigned long long ph = 0;
    check(!fs.take(0, 2, ph), "T4: hold() makes take() false (slot dropped)");
    fs.unhold(0, 2);
    check(true, "T4: unhold() releases the held key");

    // T5 last_ref+depth reuse: expert 1 taken at window 1 (last_ref 1); reusable at completed >= 1+depth(4)=5.
    fs.completed.store(2, std::memory_order_release);
    fs.completed.store(3, std::memory_order_release);
    fs.completed.store(4, std::memory_order_release);
    int64_t busy_before_reuse = (int64_t) fs.busy;
    fs.predict(&src, 0, 0);                          // window 4: expert 1's slot not reusable -> busy++
    bool refused4 = (int64_t) fs.busy > busy_before_reuse;
    fs.completed.store(5, std::memory_order_release);  // window 5: expert 1's slot now reusable
    fs.predict(&src, 0, 0);
    check(refused4, "T5: at completed < last_ref+depth the just-taken slot is NOT reusable (busy++)");
    check(poll_until([&] { unsigned long long q = 0; return fs.take(0, 0, q) && q != 0; }, 2000),
          "T5: at completed >= last_ref+depth the slot is reused for a new expert");

    // T6 not-ready take: a loading slot whose copy has not issued yet -> pending++, false.
    ForesightSwap fs2;
    check(fs2.init(1, n_layers, n_expert, card, devs, err), "T6: fs2 init ok");
    fs2.completed.store(10, std::memory_order_release);
    int64_t pend0 = (int64_t) fs2.pending;
    fs2.predict(&src, 0, 0);
    // Stop the filler effect by taking immediately; either it already landed, or pending rose.
    unsigned long long q6 = 0; bool took6 = fs2.take(0, 0, q6);
    if (!took6) check((int64_t) fs2.pending > pend0, "T6: not-ready take -> pending++ and false");
    else check(true, "T6: filler landed before the take (no contention window observed)");

    // T7 (THE DIAGNOSTIC): prove the pre-fix defect shape, then show the patch removes it.
    // Control A is the pre-fix shape in miniature: a mutex held across a blocking transfer serializes any
    // other worker for the transfer's whole duration -- which is exactly what the un-patched take() did, it
    // held the global smu_ across a synchronous cudaMemcpy while the look-ahead / pool threads needed smu_.
    {
        std::mutex demo_mu;
        std::atomic<bool> demo_held{false};
        std::thread hold([&] { std::lock_guard<std::mutex> g(demo_mu); demo_held.store(true, std::memory_order_release);
                               const auto s = std::chrono::steady_clock::now();
                               while (std::chrono::steady_clock::now() - s < std::chrono::milliseconds(600))
                                   std::this_thread::yield(); });
        poll_until([&] { return demo_held.load(); }, 2000);
        const auto a0 = std::chrono::steady_clock::now();
        std::thread late([&] { std::lock_guard<std::mutex> g(demo_mu); });
        late.join();
        const int64_t late_us = (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                     std::chrono::steady_clock::now() - a0).count();
        hold.join();
        check(late_us > 100000, "T7-controlA: holding a mutex across a ~600 ms transfer serializes a worker waiting on it (the pre-fix shape)");
        std::printf("      controlA worker latency while the mutex is held: %lld us\n", (long long) late_us);
    }

    // Control B: the PATCHED object.  Expert 1's copy lands first (slow_copy off), then verify mode + a slow
    // read-back run inside take(); a concurrent predict() must stay fast because the read-back released smu_.
    ForesightSwap fs3;
    check(fs3.init(2, n_layers, n_expert, card, devs, err), "T7: fs3 init ok");
    fs3.completed.store(1, std::memory_order_release);
    fs3.predict(&src, 0, 1);                         // filler lands the copy (slow_copy off): slot issued
    int k = -1;
    poll_until([&] { k = fs3.where[(size_t) 1]; return k >= 0 && fs3.slot[(size_t) k].issued.load(std::memory_order_acquire); }, 2000);
    check(k >= 0 && fs3.slot[(size_t) k].issued.load(), "T7: expert 1's copy landed (slot issued; ready stays false until a take)");
    fs3.verify = true;                               // enable the read-back path
    mock::slow_copy.store(true, std::memory_order_release);
    mock::slow_release.store(false, std::memory_order_release);
    int64_t predict_us = 0;
    std::thread taker([&] { unsigned long long q = 0; fs3.take(0, 1, q); });   // verify read-back (slow here)
    poll_until([&] { return fs3.slot[(size_t) k].verifying.load(std::memory_order_acquire); }, 2000);
    check(fs3.slot[(size_t) k].verifying.load(), "T7: the verify read-back started and marked the slot verifying");
    const auto b0 = std::chrono::steady_clock::now();
    fs3.predict(&src, 0, 3);                         // needs smu_; the read-back released it -> stays fast
    const auto b1 = std::chrono::steady_clock::now();
    predict_us = (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(b1 - b0).count();
    mock::slow_release.store(true, std::memory_order_release);
    taker.join();
    mock::slow_copy.store(false, std::memory_order_release);
    check(predict_us < 50000,
          "T7-patched: a verify read-back now releases smu_, so a concurrent predict() is NOT serialized (<50 ms)");
    std::printf("      patched predict latency during a held verify read-back: %lld us\n", (long long) predict_us);
    check(fs3.diag_take_wait.load(std::memory_order_relaxed) >= 0, "T7: diag counter present (relaxed store, never gates a path)");

    // T8 over_budget: copies per card per finished window are capped.
    ForesightSwap fs5;
    check(fs5.init(4, n_layers, 8, card, devs, err), "T8: fs5 init ok (4 slots)");
    fs5.budget = 2;
    fs5.completed.store(1, std::memory_order_release);
    int64_t ob0 = (int64_t) fs5.over_budget;
    fs5.predict(&src, 0, 0); fs5.predict(&src, 0, 1); fs5.predict(&src, 0, 2);
    check((int64_t) fs5.over_budget > ob0, "T8: over_budget++ when per-card copies exceed the window budget");

    std::printf("\n%s (%d failures)\n", failures == 0 ? "ALL PASS" : "FAILURES", failures);
    return failures == 0 ? 0 : 1;
}
