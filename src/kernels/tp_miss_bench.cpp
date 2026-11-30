// src/kernels/tp_miss_bench.cpp - v100opt tpmiss: the production CPU/GPU miss split in the TP bench.
//
//     tp_miss_bench <shard1.gguf> <profile.bin|none> <n_layers> <n_expert> <layer[,layer...]> <sres> <gmiss> <tokens> [iters] [pcie_pct]
//
// Same window / profile residency / byte-aligned half-FF model as src/kernels/tp_cache_bench.cpp (the E3 harness),
// but the window's non-resident (cold) experts are split between the two shares the production engine uses
// (src/core/expert_source.cpp: pcie_model.pick + fetch_blobs beside the CPU's work + copy_rows_from_mapped):
//   * the PCIe share  : the cold expert's HALF BLOB (the multi-MiB weights) is staged device-side over host/PCIe,
//                       then a native_expert_grouped launch over the resident + PCIe groups computes it on the GPU.
//   * the CPU share   : the cold expert is computed on the HOST from its in-place half blob (native_gu_rows /
//                       native_quant_h / native_down_rows over the half FF); ONLY its H-wide result partial rows
//                       (T x H floats) are copied host->GPU into the card's accumulator - the weights never cross PCIe.
// pcie_pct (0..100) sets how many cold experts take the PCIe share (the FIRST mp of the cold set); the rest take the
// CPU share. pcie_pct = 100 is the pessimistic whole-PCIe arm the previous tpcache bench measured; pcie_pct = 0 is
// the CPU-share-only ceiling. Resident experts are always the card's grouped GPU share.
// Half slicing is byte-aligned exactly as tp_cache_bench (320 = 640/2), so for the cold experts the host-computed
// card0 half result row must equal the GPU grouped card0-half result row (same bytes, same slice) - that is the
// parity this bench reports, the fp summation-order ceiling of tp_cache_bench. Whole == card0 + card1 is unchanged.
// Self-contained: it drives native_expert_grouped + the CPU native rows directly and does NOT modify the serve path,
// the resident worker (generate.cpp win / STRATA_TP_OPT) or verify.cpp - those stay byte-identical.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "ggml.h"
#include <cuda_runtime.h>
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
            "usage: tp_miss_bench <shard1.gguf> <profile.bin|none> <n_layers> <n_expert> <layer[,layer]> <sres> <gmiss> <tokens> [iters] [pcie_pct]\n");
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
    const int pcie_pct = argc > 10 ? std::max(0, std::min(100, std::atoi(argv[10]))) : 25;
    const int NTOK = 8;
    if (T < 1 || T > NTOK || SRES < 1) { std::fprintf(stderr, "tokens 1..8, sres >= 1\n"); return 2; }
    const int64_t H = 2560, FF_FULL = 640, FF_HALF = 320;

    std::vector<std::pair<int32_t, int32_t>> prof; int64_t pslots = 0; std::string perr;
    bool have_prof = false;
    if (profile_path != "none") {
        if (strata::core::read_expert_profile(profile_path, n_layers, n_expert, prof, pslots, perr)) have_prof = true;
        else std::fprintf(stderr, "tpmiss: profile not read (%s); falling back to layout ids\n", perr.c_str());
    }
    std::vector<std::vector<int32_t>> ranked((size_t) n_layers);
    for (const auto& pr : prof) {
        const int64_t l = (int64_t) pr.first, e = (int64_t) pr.second;
        if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) ranked[(size_t) l].push_back((int32_t) e);
    }

    int failures = 0;
    cudaStream_t s;  cudaStreamCreate(&s);
    cudaStream_t cpy; cudaStreamCreate(&cpy);   // the PCIe copy engine, beside the CPU's work (fetch_dma analog)
    cudaEvent_t ev_cpy; cudaEventCreate(&ev_cpy);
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
        const size_t gu_bytes_full = (size_t) FF_FULL * gu_row_full;
        const size_t drow_full = (fw.bytes - fw.down_off) / H;
        const size_t drow_half = drow_full / 2;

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
        const int mp   = (int) ((int64_t) GC * pcie_pct / 100);   // PCIe share of the cold experts
        const int mcpu = GC - mp;                                  // CPU share of the cold experts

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

        uint8_t *dW, *d0, *d1; void *dxq, *scW, *scH;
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

        // staging arena for the PCIe share's cold blobs (fetch_blobs / sink_.staging analog)
        std::vector<uint8_t> stageH0((size_t) GC * fh.bytes);
        uint8_t *dstage0 = nullptr;
        std::vector<unsigned long long> p0split(G), p1split(G);
        if (GC > 0) { cudaMalloc((void**) &dstage0, stageH0.size()); for (int g = 0; g < G; ++g) { p0split[g] = a0[g]; p1split[g] = a1[g]; } }

        // pinned host scratch for the CPU share's activations / rows (the pool's per-token jobs analog)
        std::vector<uint8_t> cact((size_t) NTOK * fh.act_bytes);
        std::vector<uint8_t> chq((size_t) NTOK * fh.h_bytes);
        std::vector<float> cff((size_t) NTOK * FF_HALF);
        std::vector<float> crow((size_t) NTOK * H);
        std::vector<void*> actp(NTOK), hqp(NTOK); std::vector<float*> ffpp(NTOK), outpp(NTOK);
        for (int tt = 0; tt < NTOK; ++tt) { actp[tt] = cact.data() + (size_t) tt * fh.act_bytes; hqp[tt] = chq.data() + (size_t) tt * fh.h_bytes; ffpp[tt] = cff.data() + (size_t) tt * FF_HALF; outpp[tt] = crow.data() + (size_t) tt * H; }

        auto runW = [&] { K::native_expert_grouped(Lw, pW, stW, dn, ddst, dtok, G, NE, dxq, scW, outW, s); };
        auto runH = [&] { K::native_expert_grouped(Lh, p0, stH, dn, ddst, dtok, G, NE, dxq, scH, outH0, s);
                          K::native_expert_grouped(Lh, p1, stH, dn, ddst, dtok, G, NE, dxq, scH, outH1, s); };

        // arm 1: all-PCIe half (the pessimistic tp_cache_bench miss: every cold expert = a weight upload)
        auto stage_all = [&] {
            for (int m = 0; m < GC; ++m) { const int g = GRES + m;
                std::memcpy(stageH0.data() + (size_t) m * fh.bytes, blobH0.data() + (size_t) g * fh.bytes, fh.bytes); }
            cudaMemcpy(dstage0, stageH0.data(), stageH0.size(), cudaMemcpyHostToDevice);
            for (int m = 0; m < GC; ++m) { const int g = GRES + m; p0split[g] = (unsigned long long) (dstage0 + (size_t) m * fh.bytes); }
            cudaMemcpy(p0, p0split.data(), (size_t) G * 8, cudaMemcpyHostToDevice);
        };
        auto run_allpcie = [&] { stage_all(); K::native_expert_grouped(Lh, p0, stH, dn, ddst, dtok, G, NE, dxq, scH, outH0, s); };
        auto time_allpcie = [&] { for (int i = 0; i < 10; ++i) run_allpcie(); cudaEventRecord(e0, s); for (int i = 0; i < iters; ++i) run_allpcie(); cudaEventRecord(e1, s); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1); return 1e3 * ms / iters; };

        // CPU share of one cold expert on the card0 half: host half blob -> crow[token][0..H), then copy the
        // group's T result rows (H floats each) into outH0. Weights never cross PCIe - only the result rows.
        auto cpu_act_all = [&] { for (int tt = 0; tt < NTOK; ++tt) cpu::native_quant_act(fh, x.data() + (size_t) tt * H, actp[tt]); };
        auto cpu_share = [&](int g) {
            const uint8_t* blob = blobH0.data() + (size_t) g * fh.bytes;
            cpu::native_gu_rows(fh, blob, actp.data(), NTOK, ffpp.data(), 0, (int) FF_HALF);
            for (int tt = 0; tt < NTOK; ++tt) cpu::native_quant_h(fh, ffpp[tt], hqp[tt]);
            cpu::native_down_rows(fh, blob, hqp.data(), NTOK, outpp.data(), 0, (int) H);
            for (int j = 0; j < T; ++j) { const int ent = g * T + j; const int tok = tokv[ent];
                cudaMemcpyAsync(outH0 + (size_t) ent * H, crow.data() + (size_t) tok * H, (size_t) H * 4, cudaMemcpyHostToDevice, s); }
        };

        // split arms: GPU groups = resident + first mp cold; CPU groups = last mcpu cold.
        const int g_gpu = GRES + mp;
        std::vector<int32_t> startgpu((size_t) g_gpu + 1);
        for (int g = 0; g < g_gpu; ++g) startgpu[g] = g * T; startgpu[g_gpu] = g_gpu * T;
        int32_t *dstartgpu = nullptr, *dngpu = nullptr;
        cudaMalloc((void**) &dstartgpu, (size_t) (g_gpu + 1) * 4); cudaMalloc((void**) &dngpu, 4);
        cudaMemcpy(dstartgpu, startgpu.data(), (size_t) (g_gpu + 1) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dngpu, &g_gpu, 4, cudaMemcpyHostToDevice);
        auto run_split = [&] {
            cpu_act_all();
            // PCIe share: upload the mp staged blobs on the copy engine, beside the CPU's compute below.
            for (int m = 0; m < mp; ++m) { const int g = GRES + m;
                std::memcpy(stageH0.data() + (size_t) m * fh.bytes, blobH0.data() + (size_t) g * fh.bytes, fh.bytes);
                cudaMemcpyAsync(dstage0 + (size_t) m * fh.bytes, stageH0.data() + (size_t) m * fh.bytes, fh.bytes, cudaMemcpyHostToDevice, cpy); }
            cudaEventRecord(ev_cpy, cpy);
            std::vector<unsigned long long> pp((size_t) g_gpu);
            for (int g = 0; g < g_gpu; ++g) pp[g] = a0[g];
            for (int m = 0; m < mp; ++m) { const int g = GRES + m; pp[g] = (unsigned long long) (dstage0 + (size_t) m * fh.bytes); }
            cudaMemcpyAsync(p0, pp.data(), (size_t) g_gpu * 8, cudaMemcpyHostToDevice, s);
            cudaStreamWaitEvent(s, ev_cpy, 0);   // the grouped launch waits only for its staged blobs
            // CPU share: compute the remaining cold experts on the host (expert_source kind == -1 path).
            for (int m = mp; m < GC; ++m) cpu_share(GRES + m);
            // grouped launch over the resident + PCIe groups into outH0 (memset covers the whole accumulator; the
            // CPU rows above land in [g_gpu*T, G*T) and the grouped launch writes [0, g_gpu*T)).
            K::native_expert_grouped(Lh, p0, dstartgpu, dngpu, ddst, dtok, g_gpu, NE, dxq, scH, outH0, s);
        };
        auto time_split = [&] { for (int i = 0; i < 10; ++i) run_split(); cudaEventRecord(e0, s); for (int i = 0; i < iters; ++i) run_split(); cudaEventRecord(e1, s); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1); return 1e3 * ms / iters; };

        // parity: for every cold expert, the host CPU-share card0 result row (outH0 after split) must equal the
        // GPU grouped card0-half result row for the same expert (outH0 after all-PCIe). Same bytes, same slice.
        std::vector<float> ref(NE * H), gpu_half(NE * H), split_out(NE * H);
        cudaMemsetAsync(outW, 0, ref.size() * 4, s); runW();
        cudaMemcpyAsync(ref.data(), outW, ref.size() * 4, cudaMemcpyDeviceToHost, s);
        cudaMemsetAsync(outH0, 0, gpu_half.size() * 4, s); run_allpcie();
        cudaMemcpyAsync(gpu_half.data(), outH0, gpu_half.size() * 4, cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        cpu_act_all();
        // CPU-share-only parity (mcpu = GC): compute every cold expert on the host into outH0, then compare.
        cudaMemsetAsync(outH0, 0, split_out.size() * 4, s);
        for (int m = 0; m < GC; ++m) cpu_share(GRES + m);
        cudaMemcpyAsync(split_out.data(), outH0, split_out.size() * 4, cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        // v100opt tpmiss fix: outH0 is ENTRY-MAJOR with H floats per entry (cpu_share writes outH0 + ent*H, the
        // grouped kernel writes the same), so the comparison must walk the whole H-wide result row of each cold
        // entry. Indexing with the flat entry id (g*T+j) read 1 float per entry - 20 of G*T*H - and read them at
        // flat offsets 64..79, which are entry 0's row: memset-zero in split_out (the CPU arm writes its rows at
        // (g*T+j)*H) and live GPU data in gpu_half. sd == sr and mdev == mr exactly, which is the fingerprint of
        // rel rms 1.00e+00 together with max/|ref| 1.00e+00. Same defect as the skill's "coverage, not values":
        // a comparison only on the cells the index map named, never on the rows that were actually written.
        size_t ndiff = 0; double sd = 0, sr = 0, mdev = 0, mr = 0;
        for (int g = GRES; g < G; ++g) for (int j = 0; j < T; ++j) {
            const size_t i = (size_t) (g * T + j) * (size_t) H;
            for (int64_t r = 0; r < H; ++r) {
                const double d = (double) split_out[i + r] - (double) gpu_half[i + r];
                sd += d * d; sr += (double) gpu_half[i + r] * gpu_half[i + r];
                mdev = std::fmax(mdev, std::fabs(d)); mr = std::fmax(mr, std::fabs((double) gpu_half[i + r]));
                if (d != 0.0) ++ndiff;
            }
        }
        const double rel_rms = std::sqrt(sd / (sr + 1e-30)), rel_max = mdev / (mr + 1e-30);
        const double tol = 1e-6;   // host fp32 row vs GPU card0-half row: summation order only (probe: ~1e-7)
        const bool parity_ok = (rel_rms <= tol);
        if (!parity_ok && ndiff == 0) ndiff = 1;
        const size_t ncmp = (size_t) GC * T * (size_t) H;

        double tw = 1e30, t_all = 1e30, t_split = 1e30;
        auto timeW = [&] { for (int i = 0; i < 10; ++i) runW(); cudaEventRecord(e0, s); for (int i = 0; i < iters; ++i) runW(); cudaEventRecord(e1, s); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1); return 1e3 * ms / iters; };
        for (int round = 0; round < 3; ++round) { tw = std::fmin(tw, timeW()); t_all = std::fmin(t_all, time_allpcie()); t_split = std::fmin(t_split, time_split()); }
        const double bytes_all = (double) GC * fh.bytes;                       // whole half-weights uploaded
        const double bytes_split = (double) mp * fh.bytes + (double) mcpu * T * H * 4.0;  // weights for PCIe share only; CPU share copies result rows
        std::printf("layer %2d %-7s/%-6s G %d (res %d + miss %d) T %d pcie%% %d -> %d PCIe / %d CPU | whole FF %lld: %7.1f us | half all-PCIe: %7.1f us (%.2f MiB) | half split: %7.1f us (%.2f MiB) | split/whole %.3f | miss parity: %s (rel rms %.2e, max/|ref| %.2e)\n",
                    l, ggml_type_name((ggml_type) fw.gu_type), ggml_type_name((ggml_type) fw.d_type), G, GRES, GC, T, pcie_pct, mp, mcpu,
                    (long long) FF_FULL, tw, t_all, bytes_all / (1024.0 * 1024.0), t_split, bytes_split / (1024.0 * 1024.0),
                    t_split / tw, parity_ok ? "within tol" : "differs", rel_rms, rel_max);
        std::printf("layer %2d parity coverage: %zu floats compared (miss rows GC*T*H), %zu non-equal, tol %.1e\n", l, ncmp, ndiff, tol);
        if (!parity_ok) ++failures;
        cudaFree(dW); cudaFree(d0); cudaFree(d1); cudaFree(dx); cudaFree(dxq); cudaFree(scW); cudaFree(scH);
        cudaFree(outW); cudaFree(outH0); cudaFree(outH1); cudaFree(pW); cudaFree(p0); cudaFree(p1);
        cudaFree(stW); cudaFree(stH); cudaFree(dn); cudaFree(ddst); cudaFree(dtok);
        cudaFree(dstartgpu); cudaFree(dngpu);
        if (dstage0) cudaFree(dstage0);
    }
    std::printf("tp_miss_bench: %d layers with miss-parity differences beyond tol (host CPU-share row vs GPU card0-half row)\n", failures);
    return 0;
}
