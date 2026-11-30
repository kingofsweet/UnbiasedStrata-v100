// src/kernels/moe_tp_ceiling_bench.cpp - v100opt E3(c): MoE tensor-parallel compute ceiling.
//
//     moe_tp_ceiling_bench <shard1.gguf> <layer[,layer...]> <experts-per-layer> <tokens> [iters]
//
// For each layer it takes a FIXED set of experts (the routed experts a synthetic window uses, chosen
// deterministically so every expert a window needs is always present - no dependence on the real expert cache),
// builds the WHOLE expert blobs and two complementary HALF blobs (card 0 = hidden columns [0,320), card 1 =
// [320,640); FF 640 -> 320), and:
//   * PARITY: sum(card0 partial, card1 partial) vs the whole expert's output -> TP-MoE numerical ceiling.
//   * TIMING: whole-expert grouped time vs a per-card half-expert grouped time -> the half/whole compute ratio.
// Half slicing is byte-aligned: 320 = 640/2 and the quant block sizes (32 / 64) divide 320, so a half down row
// is the first / second half of the full row's bytes and a half gate/up blob is rows [0,320) / [320,640).
#include "strata/artifact/gguf_reader.hpp"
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
#include <vector>
namespace cpu = strata::kernels::cpu;
namespace K = strata::kernels;
int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 5) {
        std::fprintf(stderr, "usage: moe_tp_ceiling_bench <shard1.gguf> <layer[,layer]> <experts> <tokens> [iters]\n");
        return 2;
    }
    strata::GgufFile gguf(argv[1]);
    std::vector<int> layers;
    { std::stringstream ss(argv[2]); std::string t; while (std::getline(ss, t, ',')) layers.push_back(std::atoi(t.c_str())); }
    const int G = std::atoi(argv[3]), T = std::atoi(argv[4]);
    const int iters = argc > 5 ? std::atoi(argv[5]) : 200;
    const int NTOK = 8;
    if (T < 1 || T > NTOK || G < 1) { std::fprintf(stderr, "tokens 1..8, experts >= 1\n"); return 2; }
    const int64_t H = 2560, FF_FULL = 640, FF_HALF = 320;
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
        cpu::NativeFmt fw, fh;   std::string err;
        if (!cpu::native_fmt((int) t[0]->type, (int) t[2]->type, H, FF_FULL, fw, err)) { std::printf("layer %d: whole: %s\n", l, err.c_str()); ++failures; continue; }
        if (!cpu::native_fmt((int) t[0]->type, (int) t[2]->type, H, FF_HALF, fh, err)) { std::printf("layer %d: half: %s\n", l, err.c_str()); ++failures; continue; }
        const size_t gu_row_full = fw.gu_row;                    // bytes per gate/up row (full n_embd cols)
        const size_t gu_bytes_full = (size_t) FF_FULL * gu_row_full;   // gate (or up) part of a full expert
        const size_t drow_full = (fw.bytes - fw.down_off) / H;   // bytes per full down row (640 cols)
        const size_t drow_half = drow_full / 2;                  // bytes per half down row (320 cols)
        std::vector<uint8_t> blobW((size_t) G * fw.bytes), blobH0((size_t) G * fh.bytes), blobH1((size_t) G * fh.bytes);
        for (int g = 0; g < G; ++g) {
            const int E = (g * 37 + 5) % 256;                    // deterministic expert id (window uses exactly these)
            uint8_t* bW = blobW.data() + (size_t) g * fw.bytes;
            uint8_t* b0 = blobH0.data() + (size_t) g * fh.bytes;
            uint8_t* b1 = blobH1.data() + (size_t) g * fh.bytes;
            // whole: gate 640 rows | up 640 rows | down 2560 rows (full columns)
            std::memcpy(bW, gguf.tensor_data(*t[0]) + (size_t) E * gu_bytes_full, gu_bytes_full);
            std::memcpy(bW + gu_bytes_full, gguf.tensor_data(*t[1]) + (size_t) E * gu_bytes_full, gu_bytes_full);
            for (int64_t r = 0; r < H; ++r) std::memcpy(bW + fw.down_off + r * drow_full, gguf.tensor_data(*t[2]) + (size_t) E * drow_full * H + r * drow_full, drow_full);
            // half0: gate/up rows [0,320) | down first drow_half bytes per row (columns [0,320))
            std::memcpy(b0, gguf.tensor_data(*t[0]) + (size_t) E * gu_bytes_full, FF_HALF * gu_row_full);
            std::memcpy(b0 + FF_HALF * gu_row_full, gguf.tensor_data(*t[1]) + (size_t) E * gu_bytes_full, FF_HALF * gu_row_full);
            for (int64_t r = 0; r < H; ++r) std::memcpy(b0 + fh.down_off + r * drow_half, gguf.tensor_data(*t[2]) + (size_t) E * drow_full * H + r * drow_full, drow_half);
            // half1: gate/up rows [320,640) | down second drow_half bytes per row (columns [320,640))
            std::memcpy(b1, gguf.tensor_data(*t[0]) + (size_t) E * gu_bytes_full + FF_HALF * gu_row_full, FF_HALF * gu_row_full);
            std::memcpy(b1 + FF_HALF * gu_row_full, gguf.tensor_data(*t[1]) + (size_t) E * gu_bytes_full + FF_HALF * gu_row_full, FF_HALF * gu_row_full);
            for (int64_t r = 0; r < H; ++r) std::memcpy(b1 + fh.down_off + r * drow_half, gguf.tensor_data(*t[2]) + (size_t) E * drow_full * H + r * drow_full + drow_half, drow_half);
        }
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
        auto timeH = [&] { for (int i = 0; i < 10; ++i) { K::native_expert_grouped(Lh, p0, stH, dn, ddst, dtok, G, NE, dxq, scH, outH0, s); } cudaEventRecord(e0, s); for (int i = 0; i < iters; ++i) K::native_expert_grouped(Lh, p0, stH, dn, ddst, dtok, G, NE, dxq, scH, outH0, s); cudaEventRecord(e1, s); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1); return 1e3 * ms / iters; };
        double tw = 1e30, th = 1e30;
        for (int round = 0; round < 3; ++round) { tw = std::fmin(tw, timeW()); th = std::fmin(th, timeH()); }
        std::printf("layer %2d %-7s/%-6s G %d T %d | whole FF %lld: %7.1f us | half FF %lld (1 card): %7.1f us | half/whole %.3f | parity: %s (rel rms %.2e, max/|ref| %.2e)\n",
                    l, ggml_type_name((ggml_type) fw.gu_type), ggml_type_name((ggml_type) fw.d_type), G, T,
                    (long long) FF_FULL, tw, (long long) FF_HALF, th, th / tw,
                    ndiff ? "differs" : "bitwise equal", rel_rms, rel_max);
        if (ndiff) ++failures;
        cudaFree(dW); cudaFree(d0); cudaFree(d1); cudaFree(dx); cudaFree(dxq); cudaFree(scW); cudaFree(scH);
        cudaFree(outW); cudaFree(outH0); cudaFree(outH1); cudaFree(pW); cudaFree(p0); cudaFree(p1);
        cudaFree(stW); cudaFree(stH); cudaFree(dn); cudaFree(ddst); cudaFree(dtok);
    }
    std::printf("moe_tp_ceiling_bench: %d layers with parity differences (fp summation-order ceiling)\n", failures);
    return 0;
}
