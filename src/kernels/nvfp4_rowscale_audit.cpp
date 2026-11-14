// Audit: does native_nvfp4_tc_quantize_activations lose an outlier row when row_scale is not
// supplied, as the decode call site does?  Compare the halves it writes against the exact
// dequant of the q8_1 blocks it read, restoring the per-row 2^e when it is known.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_nvfp4_tc.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace k = strata::kernels;
static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); }
}
struct Q81 { half2 ds; int8_t qs[32]; };

int main() {
    constexpr int N = 2560, T = 4;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) T * N);
    for (float& v : x) v = nd(rng);
    x[(size_t) 1 * N + 17] = 1e7f;   // a massive activation, as the real prompt path carries
    x[(size_t) 2 * N + 3] = 4e4f;

    float* dx = nullptr; void* dxq = nullptr; half* dxh = nullptr; float* drs = nullptr;
    ck(cudaMalloc(&dx, x.size() * 4), "x");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMalloc(&dxq, (size_t) T * N / 32 * 36), "xq");
    ck(cudaMalloc(&dxh, (size_t) T * N * 2), "xh");
    ck(cudaMalloc(&drs, (size_t) T * 4), "rs");
    k::quantize_q8_1_rows(dx, T, N, dxq, nullptr);

    std::vector<Q81> hq((size_t) T * N / 32);
    ck(cudaMemcpy(hq.data(), dxq, hq.size() * sizeof(Q81), cudaMemcpyDeviceToHost), "q back");

    for (int mode = 0; mode < 2; ++mode) {
        ck(cudaMemset(dxh, 0, (size_t) T * N * 2), "xh0");
        ck(cudaMemset(drs, 0, (size_t) T * 4), "rs0");
        k::native_nvfp4_tc_quantize_activations(dxq, dxh, N, T, nullptr, mode ? drs : nullptr);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<half> hh((size_t) T * N);
        std::vector<float> rs(T, 0.f);
        ck(cudaMemcpy(hh.data(), dxh, hh.size() * 2, cudaMemcpyDeviceToHost), "xh back");
        if (mode) ck(cudaMemcpy(rs.data(), drs, T * 4, cudaMemcpyDeviceToHost), "rs back");
        std::printf("\n=== row_scale %s ===\n", mode ? "SUPPLIED (2^e restored)" : "nullptr, NO restore (as decode does)");
        for (int row = 0; row < T; ++row) {
            double num = 0, den = 0, worst = 0;
            for (int c = 0; c < N; ++c) {
                const int kb = c / 32, j = c % 32;
                const float d = __low2float(hq[(size_t) row * (N / 32) + kb].ds);
                const double exact = (double) hq[(size_t) row * (N / 32) + kb].qs[j] * d;
                const double got = (double) __half2float(hh[(size_t) row * N + c]) * (mode ? (double) rs[row] : 1.0);
                num += (got - exact) * (got - exact);
                den += exact * exact;
                if (std::fabs(exact) > 1e-6) worst = std::fmax(worst, std::fabs(got / exact - 1.0));
            }
            std::printf("  row %d: rel_rms=%.6e  worst=%.6e  row_scale=%.6g\n",
                        row, den > 0 ? std::sqrt(num / den) : 0.0, worst, mode ? rs[row] : 0.f);
        }
    }
    return 0;
}
