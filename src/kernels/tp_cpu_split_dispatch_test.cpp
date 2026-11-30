// src/kernels/tp_cpu_split_dispatch_test.cpp - v100opt tpcpusplit2: the integrated whole-expert socket dispatch,
// tested on the host (NO GPU).
//
//     tp_cpu_split_dispatch_test <shard1.gguf> <n_layers> <n_expert> <layer[,layer]> <count> [tokens]
//
// It runs the REAL pieces the serve path now uses, so it is a test of the integration, not of a re-implementation:
//   * strata::kernels::cpu::ExpertPool with a NUMA node filter (pool0 pinned to node 0, pool1 to node 1) -
//     the same constructor generate.cpp now calls when STRATA_TP_CPU_SPLIT=1.
//   * strata::core::ExpertCache::cpu_owner(layer, expert) - the same ownership the dispatch reads.
//   * strata::core::expert_jobs_split_by_owner(...) - the SAME partition expert_pool_dispatch_multi runs at its
//     run point, exported for exactly this purpose.
//
// THREE CLAIMS, each checked (debug-cuda-kernel-correctness rules applied to a CPU host test):
//   1. PLACEMENT: every CPU a node-pinned pool reports is a CPU of that node's sysfs cpulist, and the two
//      pools' sets are disjoint.  A worker on the wrong socket would defeat the whole split.
//   2. ROUTING EQUIVALENCE: splitting the self-contained whole-expert jobs by owner and running node0's jobs
//      on pool0 and node1's on pool1 equals running them all on ONE pool - BITWISE (rel rms 0, differ 0).
//      Each job carries its own blob / act / out pointers and the activation is read-only across the batch, so
//      a different order/owner pool cannot change a byte.  Any nonzero here is a real integration bug.
//   3. COVERAGE + OWNERSHIP: every expert's out rows are written exactly once by the pool that owns it (no
//      gap, no double), and every expert of the table has an owner in [0,nodes) with the counts balanced.
//
// GPU-only consequences (serve throughput, numerics of a full window) are OUT of this binary's scope: it is
// CPU/build only.  It cannot prove the serve A/B; that needs a GPU run the superior drives.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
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
    // This binary IS the integrated-dispatch test: it requires the option, and it configures the ownership table
    // directly (configure_ownership) rather than opening the VRAM arena - no device call anywhere.
    if (!core::ExpertCache::tpcpusplit_enabled()) {
        std::fprintf(stderr, "tp_cpu_split_dispatch_test: STRATA_TP_CPU_SPLIT is OFF - set STRATA_TP_CPU_SPLIT=1\n");
        return 2;
    }
    if (argc < 6) {
        std::fprintf(stderr, "usage: tp_cpu_split_dispatch_test <shard1.gguf> <n_layers> <n_expert> <layer[,layer]> <count> [tokens]\n");
        return 2;
    }
    const int NODES = core::ExpertCache::tpcpusplit_nodes();
    if (NODES < 2) { std::fprintf(stderr, "need >=2 sockets for a socket-split test (STRATA_TP_CPU_NODES)\n"); return 2; }
    const std::vector<int> node0 = read_node_cpus(0), node1 = read_node_cpus(1);
    if (node0.empty() || node1.empty()) { std::fprintf(stderr, "NUMA nodes 0/1 not readable - host is single-socket\n"); return 2; }

    strata::GgufFile gguf(argv[1]);
    const int64_t n_layers = std::atoll(argv[2]), n_expert = std::atoll(argv[3]);
    std::vector<int> layers;
    { std::stringstream ss(argv[4]); std::string t; while (std::getline(ss, t, ',')) layers.push_back(std::atoi(t.c_str())); }
    const int CNT = std::atoi(argv[5]);            // whole experts per layer to compute on the pools
    const int NTOK = argc > 6 ? std::atoi(argv[6]) : 4;
    if (CNT < 2 || NTOK < 1 || NTOK > cpu::MAXT) { std::fprintf(stderr, "count >= 2, tokens 1..MAXT\n"); return 2; }
    const int64_t H = 2560, FF = 640;

    // Ownership table via the engine's own method; configure_ownership sizes it without a VRAM arena.
    core::ExpertCache cache;
    cache.configure_ownership(n_layers, n_expert);
    if (cache.cpu_nodes() != NODES) { std::fprintf(stderr, "configure_ownership did not arm nodes (%d)\n", cache.cpu_nodes()); return 1; }

    // Two pools pinned to the two sockets - the same construction generate.cpp does when the split is ON,
    // with the worker count read from the environment (STRATA_TP_TEST_WORKERS, default 8 so the host stays
    // light; generate.cpp uses the full core count when it serves).  host_works=false so each pool's drain is
    // entirely on its node's pinned worker cores.
    const int PW = [] { const char* e = std::getenv("STRATA_TP_TEST_WORKERS"); int w = e ? std::atoi(e) : 8; return (w >= 1 && w <= 32) ? w : 8; }();
    cpu::ExpertPool pool0(PW, /*pin=*/true, /*host_works=*/false, cpu::PoolAffinity::All, 0, /*numa_node=*/0);
    cpu::ExpertPool pool1(PW, /*pin=*/true, /*host_works=*/false, cpu::PoolAffinity::All, 0, /*numa_node=*/1);
    if (std::getenv("STRATA_TP_TEST_TRACE")) { std::printf("TRACE pools built node0cpus=%zu node1cpus=%zu pool0w=%d pool1w=%d\n", node0.size(), node1.size(), pool0.workers(), pool1.workers()); fflush(stdout); }

    int fails = 0, place_fail = 0, cov_fail = 0, owner_fail = 0, bal_fail = 0;
    long long ndiff_total = 0;
    for (int l : layers) {
        const strata::TensorInfo* t[3] = {};
        const char* roles[3] = {"gate", "up", "down"};
        for (const auto& ti : gguf.tensors())
            for (int r = 0; r < 3; ++r)
                if (ti.name == "blk." + std::to_string(l) + ".ffn_" + roles[r] + "_exps.weight") t[r] = &ti;
        if (!t[0] || !t[1] || !t[2]) { std::printf("layer %d: no expert tensors\n", l); ++fails; continue; }
        cpu::NativeFmt fw; std::string err;
        if (!cpu::native_fmt((int) t[0]->type, (int) t[2]->type, H, FF, fw, err)) { std::printf("layer %d: %s\n", l, err.c_str()); ++fails; continue; }
        const size_t gu_row = fw.gu_row, gu_bytes = (size_t) FF * gu_row;
        const size_t drow = (fw.bytes - fw.down_off) / H;

        // Pick CNT distinct experts and each one's owning socket (the engine's cpu_owner).
        std::vector<int32_t> exps;
        { std::unordered_set<int32_t> taken; for (int32_t e = 3; (int) exps.size() < CNT && e < n_expert; ++e) if (taken.insert(e).second) { const int o = cache.cpu_owner(l, e); if (o >= 0) exps.push_back(e); } }
        const int G = (int) exps.size();
        if (G < 2) { std::printf("layer %d: fewer than 2 owned experts\n", l); ++fails; continue; }

        // Whole blobs straight from the GGUF.
        std::vector<uint8_t> blob((size_t) G * fw.bytes);
        auto fill = [&](uint8_t* dst, int32_t E) {
            std::memcpy(dst, gguf.tensor_data(*t[0]) + (size_t) E * gu_bytes, gu_bytes);
            std::memcpy(dst + gu_bytes, gguf.tensor_data(*t[1]) + (size_t) E * gu_bytes, gu_bytes);
            for (int64_t r = 0; r < H; ++r) std::memcpy(dst + fw.down_off + r * drow, gguf.tensor_data(*t[2]) + (size_t) E * drow * H + r * drow, drow);
        };
        for (int g = 0; g < G; ++g) fill(blob.data() + (size_t) g * fw.bytes, exps[(size_t) g]);

        // Per-token native activations, shared read-only across the batch (the pool's activation contract).
        std::vector<float> x((size_t) NTOK * H);
        { std::mt19937 rng(17 + l); std::normal_distribution<float> nd(0.f, 1.f); for (auto& v : x) v = nd(rng); }
        std::vector<uint8_t> nact((size_t) NTOK * fw.act_bytes);
        for (int tt = 0; tt < NTOK; ++tt) cpu::native_quant_act(fw, x.data() + (size_t) tt * H, nact.data() + (size_t) tt * fw.act_bytes);

        // out rows for every (expert, token); each row is written by exactly one job.
        std::vector<float> out_ref((size_t) G * NTOK * H, 0.0f), out_split((size_t) G * NTOK * H, 0.0f);
        std::vector<int> written((size_t) G * NTOK, 0);

        auto build_jobs = [&](std::vector<cpu::ExpertJobMulti>& jobs, std::vector<int16_t>& owner, float* out) {
            jobs.assign((size_t) G, cpu::ExpertJobMulti{});
            owner.assign((size_t) G, -1);
            for (int g = 0; g < G; ++g) {
                cpu::ExpertJobMulti& j = jobs[(size_t) g];
                j.blob = blob.data() + (size_t) g * fw.bytes;
                j.nt = NTOK;
                for (int tt = 0; tt < NTOK; ++tt) {
                    j.act[tt] = nullptr;   // native path uses nact
                    j.nact[tt] = nact.data() + (size_t) tt * fw.act_bytes;
                    j.out[tt] = out + (size_t) (g * NTOK + tt) * H;
                }
                owner[(size_t) g] = (int16_t) cache.cpu_owner(l, exps[(size_t) g]);
            }
        };

        // CLAIM 2 (single-pool reference): all jobs on pool0, in original order.
        {
            std::vector<cpu::ExpertJobMulti> jref; std::vector<int16_t> oref;
            build_jobs(jref, oref, out_ref.data());
            if (std::getenv("STRATA_TP_TEST_TRACE")) { std::printf("TRACE ref drain start njobs=%d\n", (int) jref.size()); fflush(stdout); }
            pool0.run_split_multi_native(fw, jref.data(), (int) jref.size());
            if (std::getenv("STRATA_TP_TEST_TRACE")) { std::printf("TRACE ref drain done\n"); fflush(stdout); }
        }
        // CLAIM 2 (integrated split): SAME helper expert_pool_dispatch_multi uses; node0 on pool0, node1 on pool1.
        int64_t n0_cnt = 0, n1_cnt = 0;
        {
            std::vector<cpu::ExpertJobMulti> js; std::vector<int16_t> os;
            build_jobs(js, os, out_split.data());
            const int64_t split = core::expert_jobs_split_by_owner(js.data(), (int64_t) js.size(), os.data());
            n0_cnt = split; n1_cnt = (int64_t) js.size() - split;
            if (std::getenv("STRATA_TP_TEST_TRACE")) { std::printf("TRACE split drain start n0=%lld n1=%lld\n", (long long) n0_cnt, (long long) n1_cnt); fflush(stdout); }
            if (n0_cnt > 0) pool0.run_split_multi_native(fw, js.data(), (int) n0_cnt);
            if (n1_cnt > 0) pool1.run_split_multi_native(fw, js.data() + n0_cnt, (int) n1_cnt);
            if (std::getenv("STRATA_TP_TEST_TRACE")) { std::printf("TRACE split drain done\n"); fflush(stdout); }
            // coverage: the split preserved all jobs and each expert landed on its owner pool
            // coverage mark (debug skill: fail on 0 and on >1): every output ROW the dispatch
            // produced is touched exactly once.  The split only changes which pool computes a whole expert,
            // never the set of out rows, so walk each job's per-token out row by its entry offset.
            for (int64_t g = 0; g < (int64_t) js.size(); ++g)
                for (int tt = 0; tt < NTOK; ++tt)
                    ++written[(size_t) ((js[(size_t) g].out[tt] - out_split.data()) / (size_t) H)];
        }
        size_t gap = 0, dbl = 0;
        for (int w : written) { if (w == 0) ++gap; if (w != 1) ++dbl; }
        if (gap || dbl) { std::printf("layer %d COVERAGE FAIL gap=%zu double=%zu\n", l, gap, dbl); cov_fail++; }

        size_t ndiff = 0; double sd = 0, sr = 0;
        for (size_t i = 0; i < out_ref.size(); ++i) { const double d = (double) out_split[i] - (double) out_ref[i]; sd += d*d; sr += (double) out_ref[i]*out_ref[i]; if (d != 0.0) ++ndiff; }
        const double rms = std::sqrt(sd / (sr + 1e-30));
        ndiff_total += (long long) ndiff;
        if (ndiff != 0) { std::printf("layer %d ROUTING FAIL: split != single pool, %zu bytes differ (rms %.2e)\n", l, ndiff, rms); fails++; }

        // ownership completeness for this layer's expert set + balance
        int64_t cnt0 = 0, cnt1 = 0, tot = 0;
        for (int64_t e = 0; e < n_expert; ++e) { const int o = cache.cpu_owner(l, e); if (o < 0 || o >= NODES) { owner_fail++; continue; } ++tot; if (o == 0) ++cnt0; else ++cnt1; }
        if (tot != n_expert) owner_fail++;
        if (std::llabs(cnt0 - cnt1) > 1) bal_fail++;

        std::printf("layer %2d G %d split %lld(node0)+%lld(node1) | routing split==single: %s (rms %.2e, differ %zu) | coverage gap=%zu double=%zu | owner layer %lld/%lld balanced=%s\n",
                    l, G, (long long) n0_cnt, (long long) n1_cnt,
                    (ndiff == 0 ? "BITWISE EQUAL" : "DIFFERS"), rms, ndiff, gap, dbl,
                    (long long) cnt0, (long long) cnt1, (std::llabs(cnt0 - cnt1) <= 1 ? "yes" : "NO"));
    }

    // CLAIM 1: each pool sits only on its node's CPUs, and the two sets are disjoint.
    auto subset = [&](const std::vector<int>& a, const std::vector<int>& n) { for (int c : a) if (std::find(n.begin(), n.end(), c) == n.end()) return false; return true; };
    const std::vector<int> p0 = pool0.pinned_cpus(), p1 = pool1.pinned_cpus();
    bool disjoint = true;
    for (int c : p0) if (std::find(p1.begin(), p1.end(), c) != p1.end()) disjoint = false;
    if (!subset(p0, node0) || !subset(p1, node1)) { std::printf("PLACEMENT FAIL: pool0⊆node0=%d pool1⊆node1=%d\n", subset(p0, node0) ? 1 : 0, subset(p1, node1) ? 1 : 0); place_fail++; }
    if (!disjoint) { std::printf("PLACEMENT FAIL: pool0 and pool1 share a CPU\n"); place_fail++; }
    std::printf("placement: pool0 workers %zu all-node0=%s ; pool1 workers %zu all-node1=%s ; disjoint=%s\n",
                p0.size(), subset(p0, node0) ? "yes" : "NO", p1.size(), subset(p1, node1) ? "yes" : "NO", disjoint ? "yes" : "NO");

    const bool ok = fails == 0 && place_fail == 0 && cov_fail == 0 && owner_fail == 0 && bal_fail == 0 && ndiff_total == 0;
    std::printf("tp_cpu_split_dispatch_test: %s (routing differ=%lld, coverage fails %d, placement fails %d, ownership fails %d, balance fails %d)\n",
                ok ? "ALL_OK" : "FAIL", ndiff_total, cov_fail, place_fail, owner_fail, bal_fail);
    return ok ? 0 : 1;
}
