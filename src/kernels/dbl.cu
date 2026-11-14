// dbl: a double prepack must destroy the blob.  Proves that a fill path which copies
// without permuting (or permutes twice) is enough to produce non-finite logits.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_nvfp4_tc.hpp"
#include "ggml.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <fstream>
#include <vector>
#include <random>
namespace k = strata::kernels;
#define CK(e) do{cudaError_t r=(e);if(r){printf("CUDA %s @%d\n",cudaGetErrorString(r),__LINE__);exit(1);}}while(0)
int main(int argc, char** argv) {
    constexpr int64_t N = 2560, FF = 640;
    constexpr int T = 8;
    const k::NativeExpertLayout L = k::native_expert_layout(40, 40, N, FF);
    const size_t layer_bytes = 512 * L.bytes;
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<uint8_t> blob(L.bytes);
    f.seekg(0); f.read((char*) blob.data(), (std::streamsize) blob.size());
    float tail[4]; std::memcpy(tail, blob.data() + L.tail_off, sizeof tail);
    const ggml_type_traits* tt = ggml_get_type_traits(GGML_TYPE_NVFP4);
    std::vector<float> wg((size_t) FF * N), wu((size_t) FF * N), wd((size_t) N * FF), x((size_t) T * N);
    tt->to_float(blob.data(), wg.data(), FF * N);
    tt->to_float(blob.data() + L.up_off, wu.data(), FF * N);
    tt->to_float(blob.data() + L.down_off, wd.data(), N * FF);
    std::mt19937 rng(9); std::normal_distribution<float> nd(0.f, 1.f);
    for (float& v : x) v = nd(rng);
    std::vector<double> ref((size_t) T * N);
    for (int t = 0; t < T; ++t) {
        std::vector<double> h(FF);
        for (int64_t r = 0; r < FF; ++r) {
            double g = 0, u = 0;
            for (int64_t c = 0; c < N; ++c) { g += (double) wg[(size_t) r * N + c] * x[(size_t) t * N + c]; u += (double) wu[(size_t) r * N + c] * x[(size_t) t * N + c]; }
            g *= tail[0]; u *= tail[1];
            h[r] = g / (1 + std::exp(-g)) * u;
        }
        for (int64_t r = 0; r < N; ++r) { double s = 0; for (int64_t c = 0; c < FF; ++c) s += (double) wd[(size_t) r * FF + c] * h[c]; ref[(size_t) t * N + r] = s * tail[2]; }
    }
    for (int passes = 1; passes <= 2; ++passes) {
        uint8_t* db; CK(cudaMalloc(&db, blob.size()));
        CK(cudaMemcpy(db, blob.data(), blob.size(), cudaMemcpyHostToDevice));
        void* pscr = nullptr; CK(cudaMalloc(&pscr, blob.size()));
        for (int p = 0; p < passes; ++p) {
            strata::kernels::native_nvfp4_tc_prepack_expert(db, pscr, N, FF, nullptr);
            CK(cudaDeviceSynchronize());
        }
        cudaFree(pscr);
        float *dx, *dout; void *dxq, *scr; int32_t *dstart, *dng, *ddst, *dtok; unsigned long long* dptr;
        CK(cudaMalloc(&dx, x.size() * 4)); CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dxq, (size_t) T * N / 32 * 36)); CK(cudaMalloc(&dout, (size_t) T * N * 4));
        CK(cudaMalloc(&scr, k::native_expert_scratch_bytes(T, FF, N)));
        const unsigned long long ptr = (unsigned long long) db;
        const int32_t start[2] = {0, T}, ng = 1;
        const int32_t ids[T] = {0,1,2,3,4,5,6,7}, toks[T] = {0,1,2,3,4,5,6,7};
        CK(cudaMalloc(&dptr, 8)); CK(cudaMemcpy(dptr, &ptr, 8, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dstart, 8)); CK(cudaMemcpy(dstart, start, 8, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dng, 4)); CK(cudaMemcpy(dng, &ng, 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&ddst, 4 * T)); CK(cudaMemcpy(ddst, ids, 4 * T, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dtok, 4 * T)); CK(cudaMemcpy(dtok, toks, 4 * T, cudaMemcpyHostToDevice));
        k::quantize_q8_1_rows(dx, T, N, dxq, nullptr);
        k::native_expert_grouped(L, dptr, dstart, dng, ddst, dtok, 1, T, dxq, scr, dout, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> got((size_t) T * N);
        CK(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost));
        double num = 0, den = 0; int nonfinite = 0;
        for (int e = 0; e < T; ++e) for (int64_t r = 0; r < N; ++r) {
            const double d2 = (double) got[(size_t) ids[e] * N + r] - ref[(size_t) toks[e] * N + r];
            num += d2 * d2; den += ref[(size_t) toks[e] * N + r] * ref[(size_t) toks[e] * N + r];
            if (!std::isfinite(got[(size_t) ids[e] * N + r])) ++nonfinite;
        }
        std::printf("prepack x%d : rel=%.3f%%   non-finis=%d/%d\n", passes, 100 * std::sqrt(num / den), nonfinite, T * (int) N);
        cudaFree(db); cudaFree(dx); cudaFree(dxq); cudaFree(dout); cudaFree(scr);
        cudaFree(dptr); cudaFree(dstart); cudaFree(dng); cudaFree(ddst); cudaFree(dtok);
    }
}
