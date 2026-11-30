// v100opt latiming host test (CPU-only, NO GPU, no engine run): drives the REAL strata::core::RouterLookahead
// async predictor with STRATA_LOOKAHEAD_TIMING semantics (set_timing(true)), no horizons and no GPU ring
// (run_async answers each request on the CPU in submission order).  Proves that the NORMAL l+1 job alone is
// classified: one timing slot, no horizon job, invariant before+stale+late == collected, exact wall
// submit->publish buckets summing to collected, and top-32 non-resident recall scored at the target layer.
// classify_publish is exercised as a pure function.  No libc sleep: pacing uses chrono+yield.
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
    void warm(int64_t, const int64_t* e, int64_t n) override { (void)e; warms_.fetch_add(n, std::memory_order_relaxed); }
    bool warms() const override { return true; }
};
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok  " : "FAIL", what); std::fflush(stdout);
    if (!ok) ++failures;
}
bool wait_for(std::atomic<int64_t>& v, int64_t want, int ms) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (std::chrono::steady_clock::now() < end) {
        if (v.load(std::memory_order_relaxed) >= want) return true;
        std::this_thread::yield();
    }
    return v.load(std::memory_order_relaxed) >= want;
}
} // namespace

int main() {
    using strata::core::RouterLookahead;
    // 1. classify_publish: the l+1 criterion reuses the same pure verdict function.
    check(RouterLookahead::classify_publish(5, 7, 0) == RouterLookahead::LA_VER_NO_TARGET_DISPATCH, "classify: target not dispatched -> NO_TARGET_DISPATCH");
    check(RouterLookahead::classify_publish(2, 5, 9) == RouterLookahead::LA_VER_BEFORE_TARGET, "classify: pub before target dispatch -> BEFORE_TARGET");
    check(RouterLookahead::classify_publish(2, 9, 9) == RouterLookahead::LA_VER_BEFORE_TARGET, "classify: pub at target tick -> BEFORE_TARGET");
    check(RouterLookahead::classify_publish(2, 11, 9) == RouterLookahead::LA_VER_STALE_AT_PUBLISH, "classify: pub after target dispatch -> STALE");
    check(RouterLookahead::classify_publish(10, 12, 9) == RouterLookahead::LA_VER_DICTATED, "classify: submit after target -> DICTATED");

    // 2. timing OFF is inert: no slot, no horizon counters, no clock.
    {
        RouterLookahead la;
        check(!la.timing_on(), "timing off by default");
        check(la.timing_slot() == -1, "timing slot -1 when not armed");
    }

    const int64_t n_embd = 16, n_expert = 24;
    const int k = 4, n_layers = 12, nt = 4;
    {
        std::vector<std::vector<uint16_t>> routers((size_t) n_layers,
                                                   std::vector<uint16_t>((size_t) (n_expert * n_embd), (uint16_t) (0x3f80 >> 1)));
        RouterLookahead la;
        la.set_gpu_async(true);          // the M3 loop, no ring attached: run_async answers on the CPU
        la.set_timing(true);             // the ONLY arm: no set_horizons() call -> no horizon job ever queued
        CountingSource src;
        std::string err;
        const bool started = la.start(std::move(routers), n_embd, n_expert, k, &src, err, true);
        check(started, "start(): async predictor launched with timing and no GPU");
        if (started) {
            check(!la.horizons_on(), "no horizon armed by timing");
            la.enable_stats(n_layers);
            check(la.stats_on(), "stats armed for timing");
            check(la.timing_slot() == 0, "timing slot is the first (only) slot");
            check(la.horizon_counters().size() == 1, "exactly one counter group: the l+1 timing slot");
            std::vector<float> x((size_t) (8 * n_embd), 1.0f);
            // Feed the clock and submit per dispatch layer, pacing so the bounded queue drains (no sleep).
            // The submission for layer L publishes the prediction of its target L+1; scoring that target's
            // reference (stats_score) must therefore happen AFTER its publication - exactly what the real
            // dispatch does when it reaches layer L+1.  This harness has no real routing, so the existing
            // l+1 reference is fed by hand with one non-resident expert per target layer.
            // One window: gen_ advances once, so every job handed in during it stamps gen_+1 and every
            // target it publishes is scored in that same window - exactly the real dispatch's gate.
            la.stats_window_start();
            for (int64_t lay = 0; lay < n_layers; ++lay) {
                la.dispatch_clock(lay);
                la.submit(lay, x.data(), nt, nullptr);
                if (!wait_for(src.warms_, (int64_t) (lay + 1) * nt, 4000)) break;
                if (lay + 1 < n_layers) {
                    const int32_t ids[2] = { (int32_t) ((lay + 1) % n_expert), 123456 };
                    la.stats_score(lay + 1, ids, 2, nullptr, 0);
                }
            }
            check(la.la_clock_get(0) <= la.la_clock_get(n_layers - 1) &&
                  la.la_clock_get(n_layers - 1) >= (uint64_t) n_layers, "layer clock monotone and fed");
            const auto& hc = la.horizon_counters();
            check(hc.size() == 1, "one counter group after the run");
            const auto& c = hc[0];
            check(c.collected.load() > 0, "l+1 predictions collected (non-zero)");
            check(c.submitted.load() == 0, "no horizon job submitted (timing adds none)");
            check(c.jobdrop.load() == 0, "no job drop on the l+1 path");
            // Invariant: before_target + stale_at_publish + late == collected.
            check(c.before_target.load() + c.stale_at_publish.load() + c.late.load() == c.collected.load(),
                  "invariant before+stale+late == collected (l+1)");
            // The before-target sub-counter never exceeds the before-target total.
            check(c.no_target_dispatch.load() <= c.before_target.load(), "target_clock==0 is a sub-count of before-target");
            // Exact wall submit->publish: every publication lands in exactly one bucket.
            uint64_t buckets = 0;
            for (int i = 0; i < 8; ++i) buckets += la.timing_wall_bucket(i);
            check(buckets == c.collected.load(), "wall submit->publish buckets cover every publication");
            check(la.timing_wall_us_max() <= la.timing_wall_us_sum(), "wall sum >= max");
            // Recall reference: the target layer was scored against this slot.
            check(c.score_seen.load() > 0, "l+1 top-32 recall scored at the target layer");
        }
    }   // la destructs once: quit_, notify, join.

    // 3. horizons + timing together: the l+1 slot is appended AFTER the horizon slots.
    {
        std::vector<std::vector<uint16_t>> routers((size_t) n_layers,
                                                   std::vector<uint16_t>((size_t) (n_expert * n_embd), (uint16_t) (0x3f80 >> 1)));
        RouterLookahead la;
        la.set_gpu_async(true);
        la.set_horizons({2, 4});
        la.set_timing(true);
        CountingSource src;
        std::string err;
        if (la.start(std::move(routers), n_embd, n_expert, k, &src, err, true)) {
            la.enable_stats(n_layers);
            check(la.timing_slot() == 2, "timing slot appended after two horizon slots");
            check(la.horizon_counters().size() == 3, "three counter groups (2 horizons + l+1 timing)");
        }
    }

    std::printf(failures ? "FAILURES %d\n" : "ALL_OK\n", failures);
    std::fflush(stdout);
    return failures ? 1 : 0;
}
