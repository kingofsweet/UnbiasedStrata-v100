// v100opt lagpu3fix host test (CPU-only, no GPU, no engine run): drives the REAL strata::core::RouterLookahead
// with async ON but NO GPU attached, reproducing the wiring order that produced the refuted-diagnostic counters
// (bin-lagpu3): start() launches the predictor thread while set_gpu() has not landed.  A non-blocking CPU
// ExpertSource counts warm() calls.
//   * pre-fix: run_async() latched the null ring and bailed to run(), which waits on pending_ - a flag async
//     submit() never sets.  The thread parked; NO job was ever consumed (warm=0, predicted=0).
//   * post-fix: run_async() re-reads la_gpu_ each round and answers an unattached job on the CPU in submission
//     order, so the predictor consumes its bounded queue (predicted>0, warm>0).
// Submits are PACED (bounded wait-until-warmed via steady_clock + yield, never libc sleep): the bounded queue
// (LA_JOBQ) is a counted-drop design when a burst outruns consumption, so a paced stream must be fully consumed.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <thread>
#include <vector>
#include "strata/core/expert_source.hpp"

namespace {
class CountingSource : public strata::core::ExpertSource {
public:
    std::atomic<int64_t> warms_{0};
    const uint8_t* blob(int64_t, int64_t) override { return nullptr; }
    void warm(int64_t, const int64_t* e, int64_t n) override {
        (void) e; warms_.fetch_add(n, std::memory_order_relaxed);
    }
    bool warms() const override { return true; }
};

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok  " : "FAIL", what); std::fflush(stdout);
    if (!ok) ++failures;
}
// bounded, non-blocking wait until `warms` reaches `want` (chrono + yield, no libc sleep)
bool wait_for(std::atomic<int64_t>& warms, int64_t want, int ms) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (std::chrono::steady_clock::now() < end) {
        if (warms.load(std::memory_order_relaxed) >= want) return true;
        std::this_thread::yield();
    }
    return warms.load(std::memory_order_relaxed) >= want;
}
} // namespace

int main() {
    const int64_t n_embd = 16, n_expert = 24;   // n_embd multiple of 8, k_ 4 < n_expert
    const int k = 4, n_layers = 3, nt = 4, submits = 12;

    std::string err;
    bool started = false;
    int64_t seen = 0, drops = 0, predicted = 0;
    int depth = 0;
    const int64_t want_warms = (int64_t) submits * nt;

    {
        std::vector<std::vector<uint16_t>> routers((size_t) n_layers,
            std::vector<uint16_t>((size_t) (n_expert * n_embd), 0x3f80 >> 1));
        CountingSource src;
        strata::core::RouterLookahead la;
        la.set_gpu_async(true);
        check(la.gpu_async_on(), "async flag set before start");
        started = la.start(std::move(routers), n_embd, n_expert, k, &src, err, false);
        check(started, "start(): predictor thread launched with async ON and no GPU");
        if (started) {
            std::vector<float> x((size_t) (8 * n_embd), 1.0f);
            // paced submits: hand one job in, wait until the predictor consumed it, then the next.
            for (int i = 0; i < submits; ++i) {
                la.submit((i % 2) ? 1 : 0, x.data(), nt, nullptr);
                if (!wait_for(src.warms_, (int64_t) (i + 1) * nt, 3000)) break;
            }
            // final drain for any not-yet-consumed tail before the scope closes.
            wait_for(src.warms_, want_warms, 2000);
            seen = src.warms_.load(std::memory_order_relaxed);
            drops = la.async_job_drops();
            depth = la.async_queue_depth_max();
            predicted = la.predicted();
        }
    }   // la destructs exactly once: destructor sets quit_, notifies, joins; guarded drain runs.

    std::printf("info  submits=%d warm-calls=%lld predicted=%lld job-drops=%lld queue-depth-max=%d\n",
                submits, (long long) seen, (long long) predicted, (long long) drops, depth);
    std::fflush(stdout);

    // Anti-park proof (the refuted log had predicted=0, collected=0): the predictor consumed its queue.
    check(predicted > 0, "predictor consumed jobs (predicted > 0): it did not park on pending_");
    check(seen == want_warms, "every paced submit reached the expert source (mandatory consumption)");
    check(drops == 0, "paced stream never saturated the bounded queue (no counted drops)");

    if (failures == 0) { std::printf("ALL_OK\n"); return 0; }
    std::printf("FAILURES %d\n", failures); return 1;
}
