// v100opt: GDN decode recurrence (conv+l2+a/b, then step+out norm), full heads vs half heads (tensor-parallel share).
// Verify mode (no commit), 16 cold buffer sets, median of 3 runs of 400 calls.
#include "strata/kernels/verify_kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <random>
namespace k = strata::kernels;
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::printf("%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); } }
template <class X> static X* up(size_t n, std::mt19937& r, float sc) {
    std::vector<X> h(n); std::normal_distribution<float> nd(0.f, sc);
    for (auto& v : h) { float f = nd(r); if constexpr (sizeof(X) == 2) { uint32_t u; std::memcpy(&u, &f, 4); v = (X) (u >> 16); } else v = (X) f; }
    X* d; ck(cudaMalloc(&d, n * sizeof(X) + 64), "malloc"); ck(cudaMemcpy(d, h.data(), n * sizeof(X), cudaMemcpyHostToDevice), "up"); return d;
}
struct Set { float *hist, *qkv, *cw, *h, *x, *dt, *sa, *gate, *beta, *state, *z, *gam, *y; uint16_t *wa, *wb; };
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    constexpr int SS = 128, N = 2560, SETS = 16, IT = 400, MT = 8;
    std::mt19937 rng(3);
    cudaStream_t st; ck(cudaStreamCreate(&st), "stream");
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int half = 0; half < 2; ++half) {
        const int HK = half ? 8 : 16, HV = half ? 24 : 48, C = 2 * SS * HK + SS * HV, ZV = SS * HV;
        std::vector<Set> s(SETS);
        for (auto& q : s) {
            q.hist = up<float>((size_t) C * 3, rng, 1.f); q.qkv = up<float>((size_t) MT * C, rng, 1.f); q.cw = up<float>((size_t) C * 4, rng, 0.3f);
            q.h = up<float>((size_t) MT * C, rng, 0.f); q.x = up<float>((size_t) MT * N, rng, 1.f);
            q.wa = up<uint16_t>((size_t) HV * N, rng, 0.02f); q.wb = up<uint16_t>((size_t) HV * N, rng, 0.02f);
            q.dt = up<float>(HV, rng, 0.5f); q.sa = up<float>(HV, rng, 0.5f); q.gate = up<float>((size_t) MT * HV, rng, 0.f); q.beta = up<float>((size_t) MT * HV, rng, 0.f);
            q.state = up<float>((size_t) SS * SS * HV, rng, 0.05f); q.z = up<float>((size_t) MT * ZV, rng, 1.f); q.gam = up<float>((size_t) ZV, rng, 1.f); q.y = up<float>((size_t) MT * ZV, rng, 0.f);
        }
        ck(cudaDeviceSynchronize(), "init");
        for (int T = 1; T <= 4; ++T) {
            double r[3];
            for (int part = 0; part < 3; ++part) {   // 0 conv+ab, 1 step+norm, 2 both
                auto one = [&](const Set& q) {
                    if (part != 1) k::gdn_conv_ab_multi(q.hist, q.qkv, q.cw, q.h, C, 2 * HK, 1e-6f, T, 0, false, q.x, q.wa, q.wb, q.dt, q.sa, q.gate, q.beta, N, HV, st);
                    if (part != 0) k::gdn_step_norm_multi(q.state, q.h, C, q.gate, q.beta, q.z, q.gam, 1e-6f, q.y, HK, HV, T, nullptr, st, 0, nullptr);
                };
                for (int i = 0; i < 50; ++i) one(s[i % SETS]);
                std::vector<double> v;
                for (int rep = 0; rep < 3; ++rep) {
                    cudaEventRecord(a, st); for (int i = 0; i < IT; ++i) one(s[i % SETS]); cudaEventRecord(b, st); cudaEventSynchronize(b);
                    float ms = 0; cudaEventElapsedTime(&ms, a, b); v.push_back(1e3 * ms / IT);
                }
                std::sort(v.begin(), v.end()); r[part] = v[1];
            }
            ck(cudaGetLastError(), "run");
            std::printf("GDN %-5s HK %2d HV %2d C %5d T %d | conv+ab %6.1f us | step+norm %6.1f us | both %6.1f us\n", half ? "half" : "full", HK, HV, C, T, r[0], r[1], r[2]);
        }
    }
    std::printf("gdn_tp_bench: done\n");
    return 0;
}
