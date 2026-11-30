// v100opt E1: parity of the tensor-parallel weight cut. Full native_mmvq vs (a) output-row halves concatenated
// (contiguous byte ranges: must be bitwise equal) and (b) input halves summed (half the blocks of each row:
// differs only by the order of the sum, checked by relative RMS).
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
namespace K = strata::kernels;
struct Case { const char* name; int type, n_in, n_out, block_elems, block_bytes; int scale_at[2]; bool in_split; };
static const Case CASES[] = {
    {"gdn qkv Q5_K", 13, 2560, 10240, 256, 176, {0, 2}, false},
    {"gdn qkv Q6_K", 14, 2560, 10240, 256, 210, {208, -1}, false},
    {"gdn qkv IQ4_XS", 23, 2560, 10240, 256, 136, {0, -1}, false},
    {"qsa q IQ4_XS", 23, 2560, 12288, 256, 136, {0, -1}, false},
    {"head Q5_K", 13, 2560, 248320, 256, 176, {0, 2}, false},
    {"gdn out Q6_K", 14, 6144, 2560, 256, 210, {208, -1}, true},
    {"gdn out IQ4_XS", 23, 6144, 2560, 256, 136, {0, -1}, true},
    {"gdn out Q4_K", 12, 6144, 2560, 256, 144, {0, 2}, true},
    {"shexp down IQ4_NL", 20, 640, 2560, 32, 18, {0, -1}, true},
};
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::printf("CUDA %s: %s\n", w, cudaGetErrorString(e)); std::exit(2); } }
static uint16_t sane_half(std::mt19937& r) { const uint32_t x = r(); return (uint16_t) (((x >> 31) << 15) | ((5u + (x >> 10) % 5u) << 10) | (x & 0x3ffu)); }
template <class X> static X* dev(const std::vector<X>& h) { X* d; ck(cudaMalloc(&d, h.size() * sizeof(X) + 64), "malloc"); ck(cudaMemcpy(d, h.data(), h.size() * sizeof(X), cudaMemcpyHostToDevice), "up"); return d; }
static std::vector<float> down(const float* d, size_t n) { std::vector<float> h(n); ck(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost), "down"); return h; }
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    cudaStream_t s; ck(cudaStreamCreate(&s), "stream");
    int fails = 0;
    for (const Case& c : CASES) {
        if (!K::native_mmvq_supported(c.type)) { std::printf("%-18s unsupported\n", c.name); ++fails; continue; }
        std::mt19937 rng(11u + (unsigned) c.type * 7u + (unsigned) c.n_out);
        const size_t wb = K::native_mmvq_weight_bytes(c.type, c.n_in, c.n_out), nbr = (size_t) c.n_in / c.block_elems;
        const size_t rowb = nbr * c.block_bytes;
        std::vector<uint8_t> w(wb); for (auto& x : w) x = (uint8_t) (rng() & 0xff);
        for (size_t k = 0; k < (size_t) c.n_out * nbr; ++k) for (int at : c.scale_at) if (at >= 0) { uint16_t h = sane_half(rng); std::memcpy(&w[k * c.block_bytes + at], &h, 2); }
        for (int T : {1, 3, 4}) {
            std::normal_distribution<float> nd(0.f, 1.f);
            std::vector<float> x((size_t) T * c.n_in); for (auto& v : x) v = nd(rng);
            float* dx = dev(x); void* xq; ck(cudaMalloc(&xq, K::native_q8_1_bytes(c.n_in, T) + 64), "xq");
            K::native_quantize_q8_1(dx, xq, c.n_in, T, s);
            uint8_t* dw = dev(w); float* yf; ck(cudaMalloc(&yf, (size_t) T * c.n_out * 4), "yf");
            K::native_mmvq(c.type, dw, xq, yf, c.n_in, c.n_out, T, s); ck(cudaStreamSynchronize(s), "full");
            const std::vector<float> full = down(yf, (size_t) T * c.n_out);
            if (!c.in_split) {   // output rows: card h takes rows [h*n_out/2, (h+1)*n_out/2) = a contiguous byte range
                const int ho = c.n_out / 2; std::vector<float> cat((size_t) T * c.n_out);
                for (int h = 0; h < 2; ++h) {
                    float* yh; ck(cudaMalloc(&yh, (size_t) T * ho * 4), "yh");
                    K::native_mmvq(c.type, dw + (size_t) h * ho * rowb, xq, yh, c.n_in, ho, T, s); ck(cudaStreamSynchronize(s), "half");
                    const auto part = down(yh, (size_t) T * ho);
                    for (int t = 0; t < T; ++t) std::memcpy(&cat[(size_t) t * c.n_out + (size_t) h * ho], &part[(size_t) t * ho], (size_t) ho * 4);
                    cudaFree(yh);
                }
                const bool same = std::memcmp(cat.data(), full.data(), full.size() * 4) == 0;
                if (!same) ++fails;
                std::printf("%-18s T %d | out-rows split | concat == full : %s\n", c.name, T, same ? "BITWISE" : "DIFF");
            } else {   // input halves: card h takes blocks [h*nbr/2, (h+1)*nbr/2) of every row and its half of x
                const int hi = c.n_in / 2; const size_t hb = nbr / 2 * c.block_bytes; std::vector<float> sum((size_t) T * c.n_out, 0.f);
                for (int h = 0; h < 2; ++h) {
                    std::vector<uint8_t> wh((size_t) c.n_out * hb);
                    for (int r = 0; r < c.n_out; ++r) std::memcpy(&wh[(size_t) r * hb], &w[(size_t) r * rowb + (size_t) h * hb], hb);
                    std::vector<float> xh((size_t) T * hi);
                    for (int t = 0; t < T; ++t) std::memcpy(&xh[(size_t) t * hi], &x[(size_t) t * c.n_in + (size_t) h * hi], (size_t) hi * 4);
                    float* dxh = dev(xh); void* xqh; ck(cudaMalloc(&xqh, K::native_q8_1_bytes(hi, T) + 64), "xqh");
                    K::native_quantize_q8_1(dxh, xqh, hi, T, s);
                    uint8_t* dwh = dev(wh); float* yh; ck(cudaMalloc(&yh, (size_t) T * c.n_out * 4), "yh");
                    K::native_mmvq(c.type, dwh, xqh, yh, hi, c.n_out, T, s); ck(cudaStreamSynchronize(s), "half");
                    const auto part = down(yh, (size_t) T * c.n_out);
                    for (size_t i = 0; i < sum.size(); ++i) sum[i] = h == 0 ? part[i] : sum[i] + part[i];
                    cudaFree(dxh); cudaFree(xqh); cudaFree(dwh); cudaFree(yh);
                }
                double num = 0, den = 0, mx = 0; bool fin = true;
                for (size_t i = 0; i < sum.size(); ++i) { const double d = (double) sum[i] - full[i]; num += d * d; den += (double) full[i] * full[i]; mx = std::fmax(mx, std::fabs(d)); fin &= std::isfinite(sum[i]); }
                const double rel = std::sqrt(num / (den > 0 ? den : 1));
                if (!fin || rel > 1e-5) ++fails;
                std::printf("%-18s T %d | in-blocks split | sum vs full rel rms %.2e, max |d| %.2e%s\n", c.name, T, rel, mx, fin ? "" : " NONFINITE");
            }
            cudaFree(dx); cudaFree(xq); cudaFree(dw); cudaFree(yf);
        }
    }
    std::printf("tp_split_bench: %d failures\n", fails);
    return fails ? 1 : 0;
}
