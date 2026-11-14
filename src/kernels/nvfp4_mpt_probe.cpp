// src/kernels/nvfp4_mpt_probe.cpp - does qpn2_experts at mpt=8 agree with the same tokens at mpt=1?
//
// The parity bench answers "is the engine accurate against an FP64 expert", which is the question that
// matters for viability.  This probe answers a narrower one first, and cheaply: the mpt generalization
// turned row 0 of the mma tile into eight rows of eight tokens.  If that is wrong, the two launches
// disagree wildly and there is no point running a minute of FP64 per blob.  If they agree to a fraction
// of a percent, the arithmetic is the same arithmetic and the FP64 oracle can then confirm the level.
//
//     nvfp4_mpt_probe packs/nvfp4/experts.bin [expert ...]
#include "strata/kernels/native_nvfp4_tc.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

namespace k = strata::kernels;
static const int MPT_T = 8;
namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); }
}
constexpr int64_t N = 2560, FF = 640;
constexpr int T = 8;
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: nvfp4_mpt_probe experts.bin [expert ...]\n"); return 2; }
    std::vector<int> picks;
    for (int i = 2; i < argc; ++i) picks.push_back(std::atoi(argv[i]));
    if (picks.empty()) picks = {0, 1, 63};
    const k::NativeExpertLayout L = k::native_expert_layout(40, 40, N, FF);
    const size_t layer_bytes = 512ull * L.bytes;
    std::ifstream f(argv[1], std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) T * N);
    for (float& v : x) v = nd(rng);
    double worst = 0;
    for (int e : picks) {
        std::vector<uint8_t> blob(L.bytes);
        f.seekg((std::streamoff) (0 * layer_bytes + (size_t) e * L.bytes));
        if (!f.read((char*) blob.data(), (std::streamsize) blob.size())) { std::fprintf(stderr, "short read\n"); return 2; }
        uint8_t* db = nullptr; ck(cudaMalloc(&db, blob.size()), "db");
        ck(cudaMemcpy(db, blob.data(), blob.size(), cudaMemcpyHostToDevice), "h2d");
        float* dx = nullptr; ck(cudaMalloc(&dx, x.size() * 4), "dx");
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x2d");
        void* dxq = nullptr; ck(cudaMalloc(&dxq, (size_t) T * N / 32 * 36), "xq");
        k::quantize_q8_1_rows(dx, T, N, dxq, nullptr);
        __half* dxh = nullptr; ck(cudaMalloc((void**) &dxh, (size_t) T * N * 2), "xh");
        k::native_nvfp4_tc_quantize_activations(dxq, dxh, N, T, nullptr);
        float* d1 = nullptr; ck(cudaMalloc(&d1, (size_t) T * FF * 4), "d1");
        float* d8 = nullptr; ck(cudaMalloc(&d8, (size_t) T * FF * 4), "d8");
        ck(cudaMemset(d1, 0, (size_t) T * FF * 4), "z1");
        ck(cudaMemset(d8, 0, (size_t) T * FF * 4), "z8");
        // grp_ptr holds one blob pointer per group: the probe uses the same blob for all of them.
        unsigned long long* dp = nullptr;
        std::vector<unsigned long long> pv((size_t) T, (unsigned long long) db);
        ck(cudaMalloc(&dp, 8 * (size_t) T), "dp");
        ck(cudaMemcpy(dp, pv.data(), 8 * (size_t) T, cudaMemcpyHostToDevice), "p2d");
        // mpt1: one entry per token (T entries); mpt8: one entry that owns the eight tokens.
        const int32_t ng1 = T, ng8 = 1;
        int32_t* dng = nullptr; ck(cudaMalloc(&dng, 4), "dn");
        ck(cudaMemcpy(dng, &ng1, 4, cudaMemcpyHostToDevice), "dnc");
        const size_t gu = (size_t) FF * (N / 64) * 36;

        // mpt = 1: one entry per token, each writing its own row
        std::vector<int32_t> tok1(T), dst1(T);
        for (int t = 0; t < T; ++t) { tok1[t] = t; dst1[t] = t; }
        std::vector<int32_t> s1(T + 1);
        for (int t = 0; t <= T; ++t) s1[t] = t;
        int32_t *ds1 = nullptr, *dt1 = nullptr, *dd1 = nullptr;
        ck(cudaMalloc(&ds1, 4 * (T + 1)), "s1"); ck(cudaMemcpy(ds1, s1.data(), 4 * (T + 1), cudaMemcpyHostToDevice), "s1c");
        ck(cudaMalloc(&dt1, 4 * T), "t1"); ck(cudaMemcpy(dt1, tok1.data(), 4 * T, cudaMemcpyHostToDevice), "t1c");
        ck(cudaMalloc(&dd1, 4 * T), "d1i"); ck(cudaMemcpy(dd1, dst1.data(), 4 * T, cudaMemcpyHostToDevice), "d1c");
        std::printf("[probe] lancement mpt1\n"); std::fflush(stdout);
        k::native_nvfp4_tc_run(dp, 0, gu, L.tail_off, 0, dxh, ds1, dng, dt1, dd1, d1, N, FF, T, 1, FF, 8, 1, nullptr);
        { cudaError_t le = cudaGetLastError(); std::printf("[probe] mpt1 launch err=%s\n", cudaGetErrorString(le)); std::fflush(stdout); }
        std::printf("[probe] attente sync mpt1\n"); std::fflush(stdout);
        ck(cudaDeviceSynchronize(), "mpt1");
        std::printf("[probe] mpt1 fait\n"); std::fflush(stdout);
        ck(cudaMemcpy(dng, &ng8, 4, cudaMemcpyHostToDevice), "dnc8");

        // mpt = 8: one entry covering the eight tokens, one weight pass
        const int32_t s8[2] = {0, 1};
        int32_t tok8[MPT_T], dst8[MPT_T];
        for (int k = 0; k < MPT_T; ++k) { tok8[k] = k; dst8[k] = k; }
        int32_t *ds8 = nullptr, *dt0 = nullptr, *dd0 = nullptr;
        ck(cudaMalloc(&ds8, 8), "s8"); ck(cudaMemcpy(ds8, s8, 8, cudaMemcpyHostToDevice), "s8c");
        ck(cudaMalloc(&dt0, 4 * MPT_T), "t0"); ck(cudaMemcpy(dt0, tok8, 4 * MPT_T, cudaMemcpyHostToDevice), "t0c");
        ck(cudaMalloc(&dd0, 4 * MPT_T), "d0i"); ck(cudaMemcpy(dd0, dst8, 4 * MPT_T, cudaMemcpyHostToDevice), "d0c");
        std::printf("[probe] lancement mpt8\n"); std::fflush(stdout);
        k::native_nvfp4_tc_run(dp, 0, gu, L.tail_off, 0, dxh, ds8, dng, dt0, dd0, d8, N, FF, T, T, FF, 8, 1, nullptr);
        { cudaError_t le = cudaGetLastError(); std::printf("[probe] mpt8 launch err=%s\n", cudaGetErrorString(le)); std::fflush(stdout); }
        std::printf("[probe] attente sync mpt8\n"); std::fflush(stdout);
        ck(cudaDeviceSynchronize(), "mpt8");
        std::printf("[probe] mpt8 fait\n"); std::fflush(stdout);

        std::vector<float> g1((size_t) T * FF), g8((size_t) T * FF);
        ck(cudaMemcpy(g1.data(), d1, g1.size() * 4, cudaMemcpyDeviceToHost), "g1");
        ck(cudaMemcpy(g8.data(), d8, g8.size() * 4, cudaMemcpyDeviceToHost), "g8");
        double num = 0, den = 0;
        int nonfin = 0, zero1 = 0, zero8 = 0;
        for (size_t i = 0; i < g1.size(); ++i) {
            if (!std::isfinite(g8[i])) ++nonfin;
            if (g1[i] == 0.f) ++zero1;
            if (g8[i] == 0.f) ++zero8;
            const double d = (double) g8[i] - (double) g1[i];
            num += d * d; den += (double) g1[i] * g1[i];
        }
        const double rel = 100 * std::sqrt(num / (den > 0 ? den : 1));
        std::printf("  expert %3d  mpt8 vs mpt1 rel=%8.4f%%  non-finis=%d  zeros mpt1=%d mpt8=%d\n",
                    e, rel, nonfin, zero1, zero8);
        std::printf("      mpt1[0..3]=%.6g %.6g %.6g %.6g\n", g1[0], g1[1], g1[2], g1[3]);
        std::printf("      mpt8[0..3]=%.6g %.6g %.6g %.6g\n", g8[0], g8[1], g8[2], g8[3]);
        if (rel > worst) worst = rel;
        /* ---- debit : une passe de poids peut servir mpt tokens ---- */
        {
            const double wbytes = (double) FF * (N / 64) * 36;
            const int iters = 200;
            cudaEvent_t ev0, ev1;
            cudaEventCreate(&ev0); cudaEventCreate(&ev1);
            ck(cudaMemcpy(dng, &ng1, 4, cudaMemcpyHostToDevice), "dnc1t");
            for (int warm = 0; warm < 20; ++warm)
                k::native_nvfp4_tc_run(dp, 0, gu, L.tail_off, 0, dxh, ds1, dng, dt1, dd1, d1, N, FF, T, 1, FF, 8, 1, nullptr);
            ck(cudaDeviceSynchronize(), "warm1");
            cudaEventRecord(ev0);
            for (int it = 0; it < iters; ++it)
                k::native_nvfp4_tc_run(dp, 0, gu, L.tail_off, 0, dxh, ds1, dng, dt1, dd1, d1, N, FF, T, 1, FF, 8, 1, nullptr);
            cudaEventRecord(ev1); ck(cudaEventSynchronize(ev1), "t1");
            float ms1 = 0; cudaEventElapsedTime(&ms1, ev0, ev1);
            const double t1 = ms1 / iters;
            ck(cudaMemcpy(dng, &ng8, 4, cudaMemcpyHostToDevice), "dnc8b");
            for (int warm = 0; warm < 20; ++warm)
                k::native_nvfp4_tc_run(dp, 0, gu, L.tail_off, 0, dxh, ds8, dng, dt0, dd0, d8, N, FF, T, T, FF, 8, 1, nullptr);
            ck(cudaDeviceSynchronize(), "warm8");
            cudaEventRecord(ev0);
            for (int it = 0; it < iters; ++it)
                k::native_nvfp4_tc_run(dp, 0, gu, L.tail_off, 0, dxh, ds8, dng, dt0, dd0, d8, N, FF, T, T, FF, 8, 1, nullptr);
            cudaEventRecord(ev1); ck(cudaEventSynchronize(ev1), "t8");
            float ms8 = 0; cudaEventElapsedTime(&ms8, ev0, ev1);
            const double t8 = ms8 / iters;
            std::printf("  [debit] poids = %.0f octets, %d iterations\n", wbytes, iters);
            std::printf("  [debit] mpt1 : %.4f ms -> %7.1f GB/s (1 tok/passe, %d passes)\n", t1, wbytes / t1 / 1e6, T);
            std::printf("  [debit] mpt8 : %.4f ms -> %7.1f GB/s (%d toks/passe, 1 passe)\n", t8, wbytes / t8 / 1e6, T);
            std::printf("  [debit] total mpt1=%.3f ms  mpt8=%.3f ms  gain=%.2fx\n", t1 * T, t8, (t1 * T) / t8);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        }
        cudaFree(db); cudaFree(dx); cudaFree(dxq); cudaFree(dxh);
        cudaFree(d1); cudaFree(d8); cudaFree(dp); cudaFree(dng);
        cudaFree(ds1); cudaFree(dt1); cudaFree(dd1); cudaFree(ds8); cudaFree(dt0); cudaFree(dd0);
    }    std::printf("RESULT: pire ecart mpt8/mpt1 = %.4f%%\n", worst);
    return 0;
}
