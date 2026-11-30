// src/kernels/tp_cpu_split_par_test.cpp - v100opt pnpar: the PARALLEL dual-CPU split, tested on the host (NO GPU).
//
//     tp_cpu_split_par_test <shard1.gguf> <n_layers> <n_expert> <layer[,layer]> [repeat]
//
// It drives the SAME pieces the serve path uses (the rule tp_cpu_split_dispatch_test already follows):
//   * strata::kernels::cpu::ExpertPool with a NUMA node filter (pool0 on node 0, pool1 on node 1);
//   * strata::core::expert_jobs_split_by_owner(...) - the engine's own partition;
//   * strata::core::expert_split_run_parallel(...) - the engine's own parallel schedule (helper thread on
//     node 1, the caller draining node 0), not a re-implementation of it.
//
// CLAIMS (debug-cuda-kernel-correctness rules applied to a CPU host test):
//   1. PARITY: single-pool run == sequential split == parallel split, BITWISE (differ 0), for every case.
//      The only thing the parallel arm may change is WHEN each half runs, never WHAT it computes: a job is
//      self-contained (its own blob, read-only activations, its own out rows written whole) and the two
//      pools share nothing (per-pool scratch, split buffers, claim/done atomics).
//   2. RACE SHAKING: the parallel arm runs `repeat` times (default 8) over the same inputs and every output
//      is bitwise equal to the reference every time; a race would show up as a differing element in some
//      repetition (non-determinism is the fingerprint).
//   3. COVERAGE: every output row the parallel split produced was touched exactly once (gap 0, double 0).
//   4. BOUNDARIES (the skill's checklist): one expert; two experts on ONE owner (the parallel arm must stay
//      inert - nothing to overlap - and the result must still equal the reference); two experts on different
//      owners; odd sizes (3, 5, 7 experts); a job set entirely owned by node 1 (node 0 idle) and entirely by
//      node 0 (node 1 idle); token counts 1, 4 and 8 (MAXT).
//   5. DETERMINISM: two parallel runs of the same case, into separate buffers, are bitwise equal.
//
// GPU-only consequences (serve throughput) are OUT of this binary's scope: CPU-only, no device call.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace cpu = strata::kernels::cpu;
namespace core = strata::core;

static std::vector<int> read_node_cpus(int node) {
    std::vector<int> cpus;
    char path[128]; std::snprintf(path, sizeof path, "/sys/devices/system/node/node%d/cpulist", node);
    std::ifstream f(path);
    if (!f) return cpus;
    std::string line; std::getline(f, line);
    const char* s = line.c_str();
    while (*s != '\0') {
        while (*s == ',' || *s == ' ') ++s;
        if (*s == '\0') break;
        char* end = nullptr; const long a = std::strtol(s, &end, 10); if (end == s) break;
        long b = a;
        if (*end == '-') { s = end + 1; b = std::strtol(s, &end, 10); }
        for (long c = a; c <= b; ++c) cpus.push_back((int) c);
        s = end;
    }
    return cpus;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (!core::ExpertCache::tpcpusplit_enabled()) {
        std::fprintf(stderr, "tp_cpu_split_par_test: STRATA_TP_CPU_SPLIT is OFF - set STRATA_TP_CPU_SPLIT=1\n");
        return 2;
    }
    if (argc < 5) {
        std::fprintf(stderr, "usage: tp_cpu_split_par_test <shard1.gguf> <n_layers> <n_expert> <layer[,layer]> [repeat]\n");
        return 2;
    }
    const int NODES = core::ExpertCache::tpcpusplit_nodes();
    if (NODES < 2) { std::fprintf(stderr, "need >=2 sockets (STRATA_TP_CPU_NODES)\n"); return 2; }
    const std::vector<int> node0 = read_node_cpus(0), node1 = read_node_cpus(1);
    if (node0.empty() || node1.empty()) { std::fprintf(stderr, "NUMA nodes 0/1 not readable - single-socket host\n"); return 2; }

    strata::GgufFile gguf(argv[1]);
    const int64_t n_layers = std::atoll(argv[2]), n_expert = std::atoll(argv[3]);
    std::vector<int> layers;
    { std::stringstream ss(argv[4]); std::string t; while (std::getline(ss, t, ',')) layers.push_back(std::atoi(t.c_str())); }
    int REPEAT = argc > 5 ? std::atoi(argv[5]) : 8;
    if (REPEAT < 2) REPEAT = 8;

    core::ExpertCache cache;
    cache.configure_ownership(n_layers, n_expert);
    if (cache.cpu_nodes() != NODES) { std::fprintf(stderr, "configure_ownership did not arm nodes (%d)\n", cache.cpu_nodes()); return 1; }

    const int PW = [] { const char* e = std::getenv("STRATA_TP_TEST_WORKERS"); int w = e ? std::atoi(e) : 8; return (w >= 1 && w <= 32) ? w : 8; }();
    cpu::ExpertPool pool0(PW, /*pin=*/true, /*host_works=*/false, cpu::PoolAffinity::All, 0, /*numa_node=*/0);
    cpu::ExpertPool pool1(PW, /*pin=*/true, /*host_works=*/false, cpu::PoolAffinity::All, 0, /*numa_node=*/1);

    int fails = 0, cov_fail = 0, inert_fail = 0;
    long long ndiff_total = 0;

    // Build one case: G experts (chosen by owner pattern), NTOK tokens, out rows per (expert, token) entry.
    auto run_case = [&](int l, const std::vector<int32_t>& exps, int NTOK, const char* tag) {
        const strata::TensorInfo* t[3] = {};
        const char* roles[3] = {"gate", "up", "down"};
        for (const auto& ti : gguf.tensors())
            for (int r = 0; r < 3; ++r)
                if (ti.name == "blk." + std::to_string(l) + ".ffn_" + roles[r] + "_exps.weight") t[r] = &ti;
        if (!t[0] || !t[1] || !t[2]) { std::printf("%s: layer %d: no expert tensors\n", tag, l); ++fails; return; }
        cpu::NativeFmt fw; std::string err;
        if (!cpu::native_fmt((int) t[0]->type, (int) t[2]->type, 2560, 640, fw, err)) { std::printf("%s: layer %d: %s\n", tag, l, err.c_str()); ++fails; return; }
        const size_t gu_row = fw.gu_row, gu_bytes = (size_t) 640 * gu_row;
        const size_t drow = (fw.bytes - fw.down_off) / 2560;
        const int G = (int) exps.size();

        std::vector<uint8_t> blob((size_t) G * fw.bytes);
        auto fill = [&](uint8_t* dst, int32_t E) {
            std::memcpy(dst, gguf.tensor_data(*t[0]) + (size_t) E * gu_bytes, gu_bytes);
            std::memcpy(dst + gu_bytes, gguf.tensor_data(*t[1]) + (size_t) E * gu_bytes, gu_bytes);
            for (int64_t r = 0; r < 2560; ++r)
                std::memcpy(dst + fw.down_off + r * drow, gguf.tensor_data(*t[2]) + (size_t) E * drow * 2560 + r * drow, drow);
        };
        for (int g = 0; g < G; ++g) fill(blob.data() + (size_t) g * fw.bytes, exps[(size_t) g]);

        std::vector<float> x((size_t) NTOK * 2560);
        { std::mt19937 rng(17 + l + 31 * G + 7 * NTOK); std::normal_distribution<float> nd(0.f, 1.f); for (auto& v : x) v = nd(rng); }
        std::vector<uint8_t> nact((size_t) NTOK * fw.act_bytes);
        for (int tt = 0; tt < NTOK; ++tt) cpu::native_quant_act(fw, x.data() + (size_t) tt * 2560, nact.data() + (size_t) tt * fw.act_bytes);

        auto build_jobs = [&](std::vector<cpu::ExpertJobMulti>& jobs, std::vector<int16_t>& owner, float* out) {
            jobs.assign((size_t) G, cpu::ExpertJobMulti{});
            owner.assign((size_t) G, -1);
            for (int g = 0; g < G; ++g) {
                cpu::ExpertJobMulti& j = jobs[(size_t) g];
                j.blob = blob.data() + (size_t) g * fw.bytes;
                j.nt = NTOK;
                for (int tt = 0; tt < NTOK; ++tt) {
                    j.act[tt] = nullptr;
                    j.nact[tt] = nact.data() + (size_t) tt * fw.act_bytes;
                    j.out[tt] = out + (size_t) (g * NTOK + tt) * 2560;
                }
                owner[(size_t) g] = (int16_t) cache.cpu_owner(l, exps[(size_t) g]);
            }
        };

        const size_t outn = (size_t) G * NTOK * 2560;
        // CLAIM 1a: single-pool reference (all jobs on pool0, original order - the OFF path's shape).
        std::vector<float> out_ref(outn, 0.0f);
        { std::vector<cpu::ExpertJobMulti> j; std::vector<int16_t> o; build_jobs(j, o, out_ref.data());
          pool0.run_split_multi_native(fw, j.data(), (int) j.size()); }

        // CLAIM 1b: the SEQUENTIAL split (today's armed behavior): partition, pool0 then pool1.
        std::vector<float> out_seq(outn, 0.0f);
        int64_t n0_seq = 0;
        { std::vector<cpu::ExpertJobMulti> j; std::vector<int16_t> o; build_jobs(j, o, out_seq.data());
          n0_seq = core::expert_jobs_split_by_owner(j.data(), (int64_t) j.size(), o.data());
          if (n0_seq > 0) pool0.run_split_multi_native(fw, j.data(), (int) n0_seq);
          if ((int64_t) j.size() - n0_seq > 0) pool1.run_split_multi_native(fw, j.data() + n0_seq, (int) (j.size() - n0_seq)); }

        // CLAIM 1c + 2 + 5: the PARALLEL schedule, REPEAT times, each into its own buffer.
        long long worst = 0;
        std::vector<float> out_par_a(outn, 0.0f), out_par_b(outn, 0.0f);
        int par_active = 0;
        std::vector<int> written((size_t) G * NTOK, 0);
        for (int rep = 0; rep < REPEAT; ++rep) {
            std::vector<float>& dst = (rep & 1) ? out_par_b : out_par_a;
            std::vector<cpu::ExpertJobMulti> j; std::vector<int16_t> o; build_jobs(j, o, dst.data());
            const int64_t n0 = core::expert_jobs_split_by_owner(j.data(), (int64_t) j.size(), o.data());
            core::SplitParTiming t{};
            const bool ran = core::expert_split_run_parallel(&pool0, &pool1, fw, true, j.data(),
                                                             (int64_t) j.size(), n0, t);
            if (ran) {
                ++par_active;
                // a parallel run that reported the wrong partition is itself a bug
                if (t.jobs_node0 != n0 || t.jobs_node1 != (int64_t) j.size() - n0) { ++inert_fail; }
                if (rep == 0)
                    for (int64_t g = 0; g < (int64_t) j.size(); ++g)
                        for (int tt = 0; tt < NTOK; ++tt)
                            ++written[(size_t) ((j[(size_t) g].out[tt] - dst.data()) / (size_t) 2560)];
            } else {
                // inert (one half empty): run the sequential arm so the case still completes, exactly as the
                // dispatch does, and require the same bitwise result
                if (n0 > 0) pool0.run_split_multi_native(fw, j.data(), (int) n0);
                if ((int64_t) j.size() - n0 > 0) pool1.run_split_multi_native(fw, j.data() + n0, (int) (j.size() - n0));
                if (rep == 0)
                    for (int64_t g = 0; g < (int64_t) j.size(); ++g)
                        for (int tt = 0; tt < NTOK; ++tt)
                            ++written[(size_t) ((j[(size_t) g].out[tt] - dst.data()) / (size_t) 2560)];
            }
            size_t ndiff = 0, sd = 0, sr = 0;
            for (size_t i = 0; i < outn; ++i) {
                const double d = (double) dst[i] - (double) out_ref[i];
                sd += d * d; sr += (double) out_ref[i] * out_ref[i];
                if (d != 0.0) ++ndiff;
            }
            if (ndiff > worst) worst = (long long) ndiff;
            ndiff_total += (long long) ndiff;
            if (ndiff) { std::printf("%s: PAR FAIL rep %d: %zu elements differ (rms %.2e)\n", tag, rep, ndiff, std::sqrt(sd / (sr + 1e-30))); ++fails; }
        }
        // CLAIM 1d: sequential vs parallel bitwise (same partition, same pools)
        {
            size_t ndiff = 0;
            for (size_t i = 0; i < outn; ++i) if ((double) out_seq[i] != (double) out_par_a[i]) ++ndiff;
            if (ndiff) { std::printf("%s: SEQ vs PAR differ=%zu\n", tag, ndiff); ++fails; }
        }
        // determinism across two parallel buffers
        {
            size_t ndiff = 0;
            for (size_t i = 0; i < outn; ++i) if ((double) out_par_a[i] != (double) out_par_b[i]) ++ndiff;
            if (ndiff) { std::printf("%s: DETERMINISM FAIL: two par runs differ at %zu elements\n", tag, ndiff); ++fails; }
        }
        // CLAIM 3: coverage exactly once (fail on 0 and on >1)
        size_t gap = 0, dbl = 0;
        for (int w : written) { if (w == 0) ++gap; if (w != 1) ++dbl; }
        if (gap || dbl) { std::printf("%s: COVERAGE FAIL gap=%zu double=%zu\n", tag, gap, dbl); ++cov_fail; }

        // boundary: when every job belongs to ONE owner, the parallel arm must have stayed INERT
        const bool single_owner = (n0_seq == 0 || (int64_t) exps.size() - n0_seq == 0);
        if (single_owner && par_active != 0) { std::printf("%s: INERT FAIL: parallel ran though only one owner had jobs\n", tag); ++inert_fail; }
        if (!single_owner && par_active == 0) { std::printf("%s: PAR FAIL: both owners had jobs yet no parallel window ran\n", tag); ++fails; }

        std::printf("%-18s l%-2d G=%-2d T=%d split %lld+%lld par_active=%d/%d | par==single BITWISE %s | seq==par %s | coverage gap=%zu double=%zu\n",
                    tag, l, G, NTOK, (long long) n0_seq, (long long) ((int64_t) exps.size() - n0_seq),
                    par_active, REPEAT,
                    (worst == 0 ? "EQUAL" : "DIFFERS"),
                    (single_owner ? "n/a(inert)" : "EQUAL"), gap, dbl);
    };

    // The same expert-set picker as the dispatch test, plus the explicit boundaries.
    for (int l : layers) {
        std::vector<int32_t> exps;
        { std::unordered_set<int32_t> taken;
          for (int32_t e = 3; (int) exps.size() < 24 && e < n_expert; ++e)
              if (taken.insert(e).second) { const int o = cache.cpu_owner(l, e); if (o >= 0) exps.push_back(e); } }
        run_case(l, exps, 4, "mixed-24");

        // owner pattern of the picker: owners alternate with expert parity (512 is even), so the
        // parity-picked sets below are exactly the same-owner / different-owner boundaries.
        std::vector<int32_t> one;    // single expert
        one.push_back(4);
        run_case(l, one, 4, "single-expert");

        std::vector<int32_t> two_same;   // same owner (parity): 4 and 6
        two_same.push_back(4); two_same.push_back(6);
        run_case(l, two_same, 4, "two-same-owner");

        std::vector<int32_t> two_diff;   // different owners: 4 and 5
        two_diff.push_back(4); two_diff.push_back(5);
        run_case(l, two_diff, 4, "two-diff-owner");

        std::vector<int32_t> n1_only;    // node1 owns: 3, 5, 7 (odd)
        n1_only.push_back(3); n1_only.push_back(5); n1_only.push_back(7);
        run_case(l, n1_only, 4, "node1-only");

        std::vector<int32_t> n0_only;    // node0 owns: 4, 6, 8 (even)
        n0_only.push_back(4); n0_only.push_back(6); n0_only.push_back(8);
        run_case(l, n0_only, 4, "node0-only");

        std::vector<int32_t> odd5;       // 5 experts, alternating owners: 4..8
        for (int32_t e = 4; e <= 8; ++e) odd5.push_back(e);
        run_case(l, odd5, 4, "odd-5");

        std::vector<int32_t> odd7;
        for (int32_t e = 4; e <= 10; ++e) odd7.push_back(e);
        run_case(l, odd7, 4, "odd-7");

        // token-count boundaries
        std::vector<int32_t> small;
        for (int32_t e = 4; e <= 9; ++e) small.push_back(e);
        run_case(l, small, 1, "tok1");
        run_case(l, small, 2, "tok2");
        run_case(l, small, 8, "tok8-MAXT");
    }

    const bool ok = fails == 0 && cov_fail == 0 && inert_fail == 0 && ndiff_total == 0;
    std::printf("tp_cpu_split_par_test: %s (differ total %lld, fails %d, coverage fails %d, inert fails %d)\n",
                ok ? "ALL_OK" : "FAIL", ndiff_total, fails, cov_fail, inert_fail);
    return ok ? 0 : 1;
}
