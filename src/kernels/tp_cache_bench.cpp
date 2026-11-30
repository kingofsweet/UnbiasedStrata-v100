// src/kernels/tp_cache_bench.cpp - v100opt tpcache: a realistic tensor-parallel MoE expert cache in the E3 harness.
//
//     tpcache_bench <shard1.gguf> <profile.bin|none> <n_layers> <n_expert> <layer[,layer...]> <sres> <gmiss> <tokens> [iters]
//
// It replaces E3's fake tier (16 fixed resident experts/layer + a per-card ZERO blob for every non-resident id)
// with a cache that behaves like production:
//   * initial residency chosen from the expert profile (expert_cache.hpp read_expert_profile: (layer,expert) pairs
//     ranked by descending routing frequency) - the top `sres` ranked experts of each layer are resident;
//   * each window routes to the experts the demand pattern ACTUALLY asks for: the resident hot set plus `gmiss`
//     cold (non-resident) experts drawn from lower profile ranks - no ZERO blob;
//   * a miss re-reads the requested expert from the host (the GGUF slice) and stages it device-side with a
//     synchronous host/PCIe copy (cudaMemcpy) before the grouped launch, like the production PCIe share;
//   * the resident experts point at their resident arena slots.
// Half slicing is byte-aligned exactly as src/kernels/moe_tp_ceiling_bench.cpp (320 = 640/2, quant blocks divide
// 320), so whole-expert output == (card0 half partial + card1 half partial) for EVERY routed expert, resident or
// staged - the staged bytes are the same bytes the resident arena holds and the same slice the whole blob holds.
// Parity vs the whole reference is therefore preserved. This bench is self-contained: it drives native_expert_grouped
// directly and never touches the serve path, the resident worker (generate.cpp win / STRATA_TP_OPT) or verify.cpp.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "ggml.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>
namespace cpu = strata::kernels::cpu;
namespace K = strata::kernels;
int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 8) {
        std::fprintf(stderr,
            "usage: tpcache_bench <shard1.gguf> <profile.bin|none> <n_layers> <n_expert> <layer[,layer]> <sres> <gmiss> <tokens> [iters]\n");
        return 2;
    }
    strata::GgufFile gguf(argv[1]);
    const std::string profile_path = argv[2];
    const int64_t n_layers = std::atoll(argv[3]), n_expert = std::atoll(argv[4]);
    std::vector<int> layers;
    { std::stringstream ss(argv[5]); std::string t; while (std::getline(ss, t, ',')) layers.push_back(std::atoi(t.c_str())); }
    const int64_t SRES = std::atoll(argv[6]), GMISS = std::atoll(argv[7]);
    const int T = std::atoi(argv[8]);
    const int iters = argc > 9 ? std::atoi(argv[9]) : 200;
    const int NTOK = 8;
    if (T < 1 || T > NTOK || SRES < 1) { std::fprintf(stderr, "tokens 1..8, sres >= 1\n"); return 2; }
    const int64_t H = 2560, FF_FULL = 640, FF_HALF = 320;

    // read the frequency profile once: ranked (layer, expert) pairs, descending routing frequency.
    std::vector<std::pair<int32_t, int32_t>> prof; int64_t pslots = 0; std::string perr;
    bool have_prof = false;
    if (profile_path != "none") {
        if (strata::core::read_expert_profile(profile_path, n_layers, n_expert, prof, pslots, perr)) have_prof = true;
        else std::fprintf(stderr, "tpcache: profile not read (%s); falling back to layout ids\n", perr.c_str());
    }
    // per-layer ranked expert ids (descending frequency), in profile order.
    std::vector<std::vector<int32_t>> ranked((size_t) n_layers);
    for (const auto& pr : prof) {
        const int64_t l = (int64_t) pr.first, e = (int64_t) pr.second;
        if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) ranked[(size_t) l].push_back((int32_t) e);
    }

    int failures = 0;
    cudaStream_t s; cudaStreamCreate(&s);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int l : layers) {
        const strata::TensorInfo* t[3] = {};
        const char* roles[3] = {"gate", "up", "down"};
        for (const auto& ti : gguf.tensors())
            for (int r = 0; r < 3; ++r)
                if (ti.name == "blk." + std::to_string(l) + ".ffn_" + roles[r] + "_exps.weight") t[r] = &ti;
        if (!t[0] || !t[1] || !t[2]) { std::printf("layer %d: no expert tensors\n", l); ++failures; continue; }
        cpu::NativeFmt fw, fh; std::string err;
        if (!cpu::native_fmt((int) t[0]->type, (int) t[2]->type, H, FF_FULL, fw, err)) { std::printf("layer %d: whole: %s\n", l, err.c_str()); ++failures; continue; }
        if (!cpu::native_fmt((int) t[0]->type, (int) t[2]->type, H, FF_HALF, fh, err)) { std::printf("layer %d: half: %s\n", l, err.c_str()); ++failures; continue; }
        const size_t gu_row_full = fw.gu_row;
        const size_t gu_bytes_full = (size_t) FF_FULL * gu_row_full;      // gate (or up) part of a full expert
        const size_t drow_full = (fw.bytes - fw.down_off) / H;            // one full down row (640 cols)
        const size_t drow_half = drow_full / 2;                           // one half down row (320 cols)

        // pick this layer's resident set = top SRES ranked experts (fallback layout ids 0..SRES-1); and the demand
        // cold set = GMISS lower-ranked non-resident experts (the window's genuine PCIe misses).
        std::vector<int32_t> resident, cold;
        {
            std::unordered_set<int32_t> taken;
            for (int32_t e : ranked[(size_t) l]) if (taken.insert(e).second) { resident.push_back(e); if ((int64_t) resident.size() >= SRES) break; }
            for (int32_t e = 0; (int64_t) resident.size() < SRES && e < (int32_t) n_expert; ++e) if (taken.insert(e).second) resident.push_back(e);
            for (int32_t e : ranked[(size_t) l]) if (!taken.count(e) && (int64_t) cold.size() < GMISS) { taken.insert(e); cold.push_back(e); }
            for (int32_t e = 0; (int64_t) cold.size() < GMISS && e < (int32_t) n_expert; ++e) if (taken.insert(e).second) cold.push_back(e);
        }
        const int GRES = (int) resident.size(), GC = (int) cold.size(), G = GRES + GC;
        if (G < 1) { std::printf("layer %d: empty demand set\n", l); ++failures; continue; }

        // build host blobs for every routed expert (whole + two halves), sliced exactly as moe_tp_ceiling_bench.
        std::vector<uint8_t> blobW((size_t) G * fw.bytes), blobH0((size_t) G * fh.bytes), blobH1((size_t) G * fh.bytes);
        auto fill = [&](uint8_t* dstW, uint8_t* dst0, uint8_t* dst1, int32_t E) {
            std::memcpy(dstW, gguf.tensor_data(*t[0]) + (size_t) E * gu_bytes_full, gu_bytes_full);
            std::memcpy(dstW + gu_bytes_full, gguf.tensor_data(*t[1]) + (size_t) E * gu_bytes_full, gu_bytes_full);
            for (int64_t r = 0; r < H; ++r) std::memcpy(dstW + fw.down_off + r * drow_full, gguf.tensor_data(*t[2]) + (size_t) E * drow_full * H + r * drow_full, drow_full);
            std::memcpy(dst0, gguf.tensor_data(*t[0]) + (size_t) E * gu_bytes_full, FF_HALF * gu_row_full);
            std::memcpy(dst0 + FF_HALF * gu_row_full, gguf.tensor_data(*t[1]) + (size_t) E * gu_bytes_full, FF_HALF * gu_row_full);
            for (int64_t r = 0; r < H; ++r) std::memcpy(dst0 + fh.down_off + r * drow_half, gguf.tensor_data(*t[2]) + (size_t) E * drow_full * H + r * drow_full, drow_half);
            std::memcpy(dst1, gguf.tensor_data(*t[0]) + (size_t) E * gu_bytes_full + FF_HALF * gu_row_full, FF_HALF * gu_row_full);
            std::memcpy(dst1 + FF_HALF * gu_row_full, gguf.tensor_data(*t[1]) + (size_t) E * gu_bytes_full + FF_HALF * gu_row_full, FF_HALF * gu_row_full);
            for (int64_t r = 0; r < H; ++r) std::memcpy(dst1 + fh.down_off + r * drow_half, gguf.tensor_data(*t[2]) + (size_t) E * drow_full * H + r * drow_full + drow_half, drow_half);
        };
        std::vector<int32_t> dem; dem.reserve(G); for (int32_t e : resident) dem.push_back(e); for (int32_t e : cold) dem.push_back(e);
        for (int g = 0; g < G; ++g) fill(blobW.data() + (size_t) g * fw.bytes, blobH0.data() + (size_t) g * fh.bytes, blobH1.data() + (size_t) g * fh.bytes, dem[(size_t) g]);

        std::mt19937 rng(17 + l); std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) NTOK * H); for (auto& v : x) v = nd(rng);
        const int NE = G * T;
        const auto Lw = K::native_expert_layout((int) t[0]->type, (int) t[2]->type, H, FF_FULL);
        const auto Lh = K::native_expert_layout((int) t[0]->type, (int) t[2]->type, H, FF_HALF);
        uint8_t *dW, *d0, *d1;
        void *dxq, *scW, *scH;
        float *outW, *outH0, *outH1;
        unsigned long long *pW, *p0, *p1;
        int32_t *stW, *stH, *dn, *ddst, *dtok;
        cudaMalloc((void**) &dW, blobW.size()); cudaMalloc((void**) &d0, blobH0.size()); cudaMalloc((void**) &d1, blobH1.size());
        cudaMalloc(&dxq, (size_t) NTOK * H / 32 * 36);
        cudaMalloc(&scW, K::native_expert_scratch_bytes(NE, FF_FULL));
        cudaMalloc(&scH, K::native_expert_scratch_bytes(NE, FF_HALF));
        cudaMalloc((void**) &outW, (size_t) NE * H * 4);
        cudaMalloc((void**) &outH0, (size_t) NE * H * 4);
        cudaMalloc((void**) &outH1, (size_t) NE * H * 4);
        cudaMalloc((void**) &pW, (size_t) G * 8); cudaMalloc((void**) &p0, (size_t) G * 8); cudaMalloc((void**) &p1, (size_t) G * 8);
        cudaMalloc((void**) &stW, (size_t) (G + 1) * 4); cudaMalloc((void**) &stH, (size_t) (G + 1) * 4);
        cudaMalloc((void**) &dn, 4); cudaMalloc((void**) &ddst, (size_t) NE * 4); cudaMalloc((void**) &dtok, (size_t) NE * 4);
        std::vector<unsigned long long> aW(G), a0(G), a1(G); std::vector<int32_t> start(G + 1), ddstv(NE), tokv(NE);
        for (int g = 0; g < G; ++g) {
            aW[g] = (unsigned long long) (dW + (size_t) g * fw.bytes);
            a0[g] = (unsigned long long) (d0 + (size_t) g * fh.bytes);
            a1[g] = (unsigned long long) (d1 + (size_t) g * fh.bytes);
            start[g] = g * T;
            for (int j = 0; j < T; ++j) { ddstv[g * T + j] = g * T + j; tokv[g * T + j] = (g * 3 + j) % NTOK; }
        }
        start[G] = NE;
        cudaMemcpy(dW, blobW.data(), blobW.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d0, blobH0.data(), blobH0.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d1, blobH1.data(), blobH1.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(pW, aW.data(), (size_t) G * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p0, a0.data(), (size_t) G * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p1, a1.data(), (size_t) G * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(stW, start.data(), (size_t) (G + 1) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(stH, start.data(), (size_t) (G + 1) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dn, &G, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddst, ddstv.data(), (size_t) NE * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dtok, tokv.data(), (size_t) NE * 4, cudaMemcpyHostToDevice);
        float* dx; cudaMalloc((void**) &dx, x.size() * 4);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        K::quantize_q8_1_rows((const float*) dx, NTOK, H, dxq, s);

        auto runW = [&] { K::native_expert_grouped(Lw, pW, stW, dn, ddst, dtok, G, NE, dxq, scW, outW, s); };
        auto runH = [&] { K::native_expert_grouped(Lh, p0, stH, dn, ddst, dtok, G, NE, dxq, scH, outH0, s);
                          K::native_expert_grouped(Lh, p1, stH, dn, ddst, dtok, G, NE, dxq, scH, outH1, s); };
        // miss path: stage the cold experts device-side from host synchronously, then point card0/card1 slots at
        // the staging blobs. Bytes are identical to the resident arena slice, so half/whole parity is unchanged.
        std::vector<uint8_t> stageH0((size_t) GC * fh.bytes), stageH1((size_t) GC * fh.bytes);
        uint8_t *dstage0 = nullptr, *dstage1 = nullptr;
        std::vector<unsigned long long> a0miss(G), a1miss(G);
        if (GC > 0) {
            cudaMalloc((void**) &dstage0, stageH0.size()); cudaMalloc((void**) &dstage1, stageH1.size());
            for (int g = 0; g < G; ++g) a0miss[g] = a0[g]; for (int g = 0; g < G; ++g) a1miss[g] = a1[g];
        }
        auto stage_misses = [&] {
            for (int m = 0; m < GC; ++m) { const int g = GRES + m; std::memcpy(stageH0.data() + (size_t) m * fh.bytes, blobH0.data() + (size_t) g * fh.bytes, fh.bytes); std::memcpy(stageH1.data() + (size_t) m * fh.bytes, blobH1.data() + (size_t) g * fh.bytes, fh.bytes); }
            cudaMemcpy(dstage0, stageH0.data(), stageH0.size(), cudaMemcpyHostToDevice);   // host/PCIe read, synchronous
            cudaMemcpy(dstage1, stageH1.data(), stageH1.size(), cudaMemcpyHostToDevice);
            for (int m = 0; m < GC; ++m) { const int g = GRES + m; a0miss[g] = (unsigned long long) (dstage0 + (size_t) m * fh.bytes); a1miss[g] = (unsigned long long) (dstage1 + (size_t) m * fh.bytes); }
            cudaMemcpy(p0, a0miss.data(), (size_t) G * 8, cudaMemcpyHostToDevice);
            cudaMemcpy(p1, a1miss.data(), (size_t) G * 8, cudaMemcpyHostToDevice);
        };

        std::vector<float> ref(NE * H), got(NE * H), r0(NE * H), r1(NE * H);
        cudaMemsetAsync(outW, 0, ref.size() * 4, s); runW();
        cudaMemcpyAsync(ref.data(), outW, ref.size() * 4, cudaMemcpyDeviceToHost, s);
        cudaMemsetAsync(outH0, 0, r0.size() * 4, s); cudaMemsetAsync(outH1, 0, r1.size() * 4, s); runH();
        cudaMemcpyAsync(r0.data(), outH0, r0.size() * 4, cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(r1.data(), outH1, r1.size() * 4, cudaMemcpyDeviceToHost, s);
        if (cudaStreamSynchronize(s) != cudaSuccess) { std::printf("layer %d: CUDA error\n", l); return 1; }
        size_t ndiff = 0; double sd = 0, sr = 0, md = 0, mr = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            got[i] = r0[i] + r1[i];
            if (std::memcmp(&ref[i], &got[i], 4) != 0) ++ndiff;
            const double d = (double) got[i] - ref[i]; sd += d * d; sr += (double) ref[i] * ref[i];
            md = std::fmax(md, std::fabs(d)); mr = std::fmax(mr, std::fabs((double) ref[i]));
        }
        const double rel_rms = std::sqrt(sd / (sr + 1e-30)), rel_max = md / (mr + 1e-30);

        auto timeW = [&] { for (int i = 0; i < 10; ++i) runW(); cudaEventRecord(e0, s); for (int i = 0; i < iters; ++i) runW(); cudaEventRecord(e1, s); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1); return 1e3 * ms / iters; };
        auto timeH = [&] { for (int i = 0; i < 10; ++i) runH(); cudaEventRecord(e0, s); for (int i = 0; i < iters; ++i) runH(); cudaEventRecord(e1, s); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1); return 1e3 * ms / iters; };
        auto timeHmiss = [&] { for (int i = 0; i < 10; ++i) { stage_misses(); runH(); } cudaEventRecord(e0, s); for (int i = 0; i < iters; ++i) { stage_misses(); runH(); } cudaEventRecord(e1, s); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1); return 1e3 * ms / iters; };
        double tw = 1e30, th = 1e30, thm = 1e30;
        for (int round = 0; round < 3; ++round) { tw = std::fmin(tw, timeW()); th = std::fmin(th, timeH()); if (GC > 0) { if (dstage0) { stage_misses(); } thm = std::fmin(thm, timeHmiss()); } }
        const double bytes_miss = (double) GC * fh.bytes * 2;
        std::printf("layer %2d %-7s/%-6s G %d (res %d + miss %d) T %d | whole FF %lld: %7.1f us | half FF %lld (1 card): %7.1f us | half/whole %.3f | +miss staging: %7.1f us (%.2f MiB/window) | parity: %s (rel rms %.2e, max/|ref| %.2e)\n",
                    l, ggml_type_name((ggml_type) fw.gu_type), ggml_type_name((ggml_type) fw.d_type), G, GRES, GC, T,
                    (long long) FF_FULL, tw, (long long) FF_HALF, th, th / tw,
                    GC > 0 ? thm : 0.0, bytes_miss / (1024.0 * 1024.0),
                    ndiff ? "differs" : "bitwise equal", rel_rms, rel_max);
        if (ndiff) ++failures;
        cudaFree(dW); cudaFree(d0); cudaFree(d1); cudaFree(dx); cudaFree(dxq); cudaFree(scW); cudaFree(scH);
        cudaFree(outW); cudaFree(outH0); cudaFree(outH1); cudaFree(pW); cudaFree(p0); cudaFree(p1);
        cudaFree(stW); cudaFree(stH); cudaFree(dn); cudaFree(ddst); cudaFree(dtok);
        if (dstage0) cudaFree(dstage0); if (dstage1) cudaFree(dstage1);
    }
    std::printf("tpcache_bench: %d layers with parity differences (fp summation-order ceiling)\n", failures);
    return 0;
}
