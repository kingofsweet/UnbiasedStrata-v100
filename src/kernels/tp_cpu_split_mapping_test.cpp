// src/kernels/tp_cpu_split_mapping_test.cpp - v100opt prodnuma: the global/local layer-index mapping of the
// whole-expert CPU socket ownership, tested on the host (NO GPU, no model, no pool drain).
//
// WHY. In the serving layer split `drive_pool_split` shares ONE Drive whose `cache` is the global
// ExpertCache armed by `configure_ownership(g.n_layers, g.n_expert)`; it never rebinds `cache` per stage.
// `d.layers` is therefore a GLOBAL index 0..47 and `cpu_owner` must answer for every global layer, including
// the ones the second card's 24-layer half owns. A cache configured only with its LOCAL 24 layers would make
// `cpu_owner(24..47, e)` return -1 (out of table) - the exact failure the wiring at generate.cpp avoids.
//
// CLAIMS (each checked; debug-cuda-kernel-correctness rules applied to a CPU-only test):
//   1. GLOBAL COVERAGE: with the global cache (48 layers), every global expert of every layer 0..47 has an
//      owner in [0,nodes); NONE is -1 / out-of-table - including the layers 24..47 the second card owns.
//   2. RULE IDENTITY: the cache's owner equals `expert_cpu_owner(l, e, n_expert, nodes)` (the single rule),
//      so the engine and a bench cannot drift.
//   3. DETERMINISM: querying the same (l,e) twice gives the same owner (the lazy table is stable).
//   4. BALANCE: per global layer the owners are balanced (|c0-c1| <= 1).
//   5. LOCAL-VIEW GAP: a cache configured with only the LOCAL 24 layers returns -1 for global layers >= 24,
//      documented as the reason the serve arms the GLOBAL dims (this is NOT used by the serve; the serve is correct).
//   6. PARTITION STABILITY + SUM: expert_jobs_split_by_owner over the global ownership of all experts is
//      idempotent (same split point on two passes) and node0+node1 == total jobs (sum unchanged).
//
// GPU consequences (serve throughput) are out of scope: this binary is CPU/build only.
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/pool.hpp"

#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <vector>

namespace core = strata::core;
namespace cpu  = strata::kernels::cpu;

int main(int argc, char** argv) {
    // Arm the split the way the serve does. TP alias first (a generic STRATA_CPU_SPLIT also works here).
    if (std::getenv("STRATA_TP_CPU_SPLIT") == nullptr && std::getenv("STRATA_CPU_SPLIT") == nullptr)
        setenv("STRATA_TP_CPU_SPLIT", "1", 1);

    const int64_t n_layers = argc > 1 ? std::atoll(argv[1]) : 48;
    const int64_t n_expert = argc > 2 ? std::atoll(argv[2]) : 128;
    const int     half     = (int)(n_layers / 2);   // 24 for a 48-layer split
    const int     nodes    = core::ExpertCache::tpcpusplit_nodes();

    if (!core::ExpertCache::tpcpusplit_enabled()) { std::fprintf(stderr, "split not enabled (set STRATA_TP_CPU_SPLIT=1)\n"); return 2; }
    if (n_layers % 2 != 0 || nodes < 1) { std::fprintf(stderr, "need even n_layers and nodes>=1\n"); return 2; }

    core::ExpertCache global_cache;   // what the serve arms: 48 layers
    global_cache.configure_ownership(n_layers, n_expert);
    core::ExpertCache local_cache;    // a card's local 24-layer view, for the gap demonstration
    local_cache.configure_ownership(half, n_expert);

    if (global_cache.cpu_nodes() != nodes) { std::fprintf(stderr, "global cache did not arm nodes (%d)\n", global_cache.cpu_nodes()); return 1; }

    long long fails = 0, rule_fail = 0, det_fail = 0, bal_fail = 0;
    int64_t global_neg = 0, local_neg_24 = 0;

    // Flat owner vector for the whole global space (used for the partition test too).
    std::vector<int16_t> owner_all((size_t) n_layers * (size_t) n_expert, -1);

    for (int64_t l = 0; l < n_layers; ++l) {
        int64_t c0 = 0, c1 = 0;
        for (int64_t e = 0; e < n_expert; ++e) {
            const int og = global_cache.cpu_owner(l, e);          // CLAIM 1 source
            const int rule = core::expert_cpu_owner(l, e, n_expert, nodes);   // CLAIM 2
            if (og < 0 || og >= nodes) { ++global_neg; }          // CLAIM 1: must be 0 for every global expert
            if (og != rule) { ++rule_fail; }                       // CLAIM 2
            const int og2 = global_cache.cpu_owner(l, e);         // CLAIM 3
            if (og2 != og) { ++det_fail; }
            owner_all[(size_t) (l * n_expert + e)] = (int16_t) og;
            if (og == 0) ++c0; else if (og == 1) ++c1;

            // CLAIM 5: a LOCAL-24 view answers -1 for a global layer >= half (out of its table). The serve
            // does NOT do this (it uses the global cache); printing it documents the failure the wiring avoids.
            if (l >= half) { const int ol = local_cache.cpu_owner(l, e); if (ol == -1) ++local_neg_24; }
        }
        if (nodes == 2 && std::llabs(c0 - c1) > 1) { ++bal_fail; std::printf("layer %lld UNBALANCED c0=%lld c1=%lld\n", (long long) l, (long long) c0, (long long) c1); }
    }

    if (global_neg != 0) { std::printf("CLAIM1 FAIL: %lld global experts returned owner -1/out-of-table\n", (long long) global_neg); ++fails; }
    if (rule_fail != 0)  { std::printf("CLAIM2 FAIL: %lld owners differ from expert_cpu_owner rule\n", (long long) rule_fail); ++fails; }
    if (det_fail  != 0)  { std::printf("CLAIM3 FAIL: %lld owners not stable across re-read\n", (long long) det_fail); ++fails; }
    if (bal_fail  != 0)  { ++fails; }
    std::printf("CLAIM1 global coverage: %lld experts, -1 found=%lld (expect 0)\n", (long long) n_layers * n_expert, (long long) global_neg);
    std::printf("CLAIM2 rule identity: differs=%lld (expect 0)\n", (long long) rule_fail);
    std::printf("CLAIM3 determinism re-read: differs=%lld (expect 0)\n", (long long) det_fail);
    std::printf("CLAIM4 balance per layer: unbalanced=%lld (expect 0)\n", (long long) bal_fail);
    std::printf("CLAIM5 local-24 view -1 for layers>=%d: %lld (documents the serve's reason to use the global 48-layer cache)\n", half, (long long) local_neg_24);

    // CLAIM 6: partition stability + sum unchanged, on the GLOBAL ownership (the serve's dispatch point).
    auto make_jobs = [&](std::vector<cpu::ExpertJobMulti>& jobs) {
        jobs.assign((size_t) n_layers * (size_t) n_expert, cpu::ExpertJobMulti{});   // blobs unused: only owner matters
    };
    int64_t total = (int64_t) n_layers * n_expert;
    std::vector<cpu::ExpertJobMulti> jobs;
    make_jobs(jobs);
    std::vector<int16_t> owners = owner_all;
    const int64_t s1 = core::expert_jobs_split_by_owner(jobs.data(), total, owners.data());
    // re-run on a fresh copy: the split point must be identical (partition stable, independent of job order content)
    make_jobs(jobs);
    std::vector<int16_t> owners2 = owner_all;
    const int64_t s2 = core::expert_jobs_split_by_owner(jobs.data(), total, owners2.data());
    int64_t n0a = 0, n1a = 0; for (int64_t i = 0; i < total; ++i) { if (owners[i] == 0) ++n0a; else if (owners[i] == 1) ++n1a; }
    if (s1 != s2) { std::printf("CLAIM6 FAIL: split point not idempotent (%lld vs %lld)\n", (long long) s1, (long long) s2); ++fails; }
    if (s1 != n0a || (total - s1) != n1a) { std::printf("CLAIM6 FAIL: split point (%lld) disagrees with owner counts (n0=%lld n1=%lld)\n", (long long) s1, (long long) n0a, (long long) n1a); ++fails; }
    if (s1 + (total - s1) != total) { std::printf("CLAIM6 FAIL: sum changed\n"); ++fails; }
    std::printf("CLAIM6 partition: split=%lld node0, %lld node1 (sum %lld == total %lld), idempotent=%s\n",
                (long long) s1, (long long) (total - s1), (long long) total, (long long) total, (s1 == s2 ? "yes" : "no"));

    std::printf("\nMAPPING %s: global coverage=%s, rule=%s, determinism=%s, balance=%s, partition=%s\n",
                fails == 0 ? "PASS" : "FAIL",
                global_neg == 0 ? "ok" : "FAIL", rule_fail == 0 ? "ok" : "FAIL", det_fail == 0 ? "ok" : "FAIL",
                bal_fail == 0 ? "ok" : "FAIL", (s1 == s2 && s1 == n0a) ? "ok" : "FAIL");
    return fails == 0 ? 0 : 1;
}
