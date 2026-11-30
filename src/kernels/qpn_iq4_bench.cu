// src/kernels/qpn_iq4_bench.cu - v100opt lab: a QPN-style (Volta mma.sync.m8n8k4) IQ4_XS GEMV for 1..8 rows, against
// native_mmvq (dp4a on q8_1 activations) and native_mmvq_il.  Weights stay native IQ4_XS blocks; codes decode to exact
// fp16 integers (kvalues_iq4nl), the MMA accumulates fp32 per 32-value sub-block, d*(ls-32) is applied in fp32: only
// the activations are rounded (fp16 instead of q8_1).  Fragment maps from v100-skinny (MIT, dnv2003/v100-skinny).
//     qpn_iq4_bench [reps] [device]
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;

namespace {

__constant__ int8_t c_kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
const int8_t h_kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

#define MMA884(C, A0, A1, B0, B1)                                                                          \
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                                       \
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"           \
                 : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), "+f"(C[5]), "+f"(C[6]),      \
                   "+f"(C[7])                                                                            \
                 : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

// fp32 rows -> fp16, each 32-value sub-block reordered x0,x16,x1,x17,...,x15,x31 (the decoded byte pairs' order)
__global__ void prep_x(const float* __restrict__ x, __half* __restrict__ xi, int Kd, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * Kd) return;
    const int row = i / Kd, k = i % Kd, j = k & 31;
    const int dst = j < 16 ? 2 * j : 2 * (j - 16) + 1;
    xi[(size_t) row * Kd + (k & ~31) + dst] = __float2half_rn(x[i]);
}

// CTA: WARPS warps on one 32-row tile of the output, K split by sub-blocks across warps; lane owns weight row
// tile*32 + qp*8 + r and activation row r.
template <int M, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) qpn_iq4xs(const uint8_t* __restrict__ w, const __half* __restrict__ xi,
                                                        float* __restrict__ y, int N, int Kd) {
    __shared__ uint32_t tab[256 * 32];   // byte -> half2(kv[lo], kv[hi]), one copy per bank
    __shared__ float cs[WARPS][8 * 32];
    for (int e = threadIdx.x; e < 256 * 32; e += WARPS * 32) {
        const int ent = e >> 5;
        __half2 h = __halves2half2(__int2half_rn((int) c_kv[ent & 15]), __int2half_rn((int) c_kv[ent >> 4]));
        tab[e] = *reinterpret_cast<uint32_t*>(&h);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int n = blockIdx.x * 32 + qp * 8 + r;
    const int bpr = Kd / 256, nsb = Kd / 32;
    const uint8_t* wrow = w + (size_t) n * bpr * 136;
    const int cb = ((lane >> 1) & 1) << 1;
    int src[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int cc = (s & 1) + cb + ((s >> 1) << 2);
        src[s] = qp * 4 + (cc & 3) + ((cc & 4) ? 16 : 0);
    }
    const __half* xrow = xi + (size_t) r * Kd;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll 2
    for (int sb = warp; sb < nsb; sb += WARPS) {
        const uint8_t* blk = wrow + (size_t) (sb >> 3) * 136;
        const int ib = sb & 7;
        const uint2 hdr = *reinterpret_cast<const uint2*>(blk);
        const uint2 q0 = *reinterpret_cast<const uint2*>(blk + 8 + 16 * ib);
        const uint2 q1 = *reinterpret_cast<const uint2*>(blk + 16 + 16 * ib);
        uint32_t aw[16];
        if (r < M) {
            const uint4* xp = reinterpret_cast<const uint4*>(xrow + sb * 32);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const uint4 t = __ldg(xp + v);
                aw[4 * v] = t.x; aw[4 * v + 1] = t.y; aw[4 * v + 2] = t.z; aw[4 * v + 3] = t.w;
            }
        } else {
#pragma unroll
            for (int v = 0; v < 16; ++v) aw[v] = 0u;
        }
        const uint32_t qw[4] = {q0.x, q0.y, q1.x, q1.y};
        float ca[8], cb2[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { ca[i] = 0.f; cb2[i] = 0.f; }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint32_t word = qw[m >> 1];
            const int sh = 8 * ((2 * m) & 3);
            const uint32_t b0 = tab[(((word >> sh) & 0xffu) << 5) | lane];
            const uint32_t b1 = tab[(((word >> (sh + 8)) & 0xffu) << 5) | lane];
            if (m & 1) MMA884(cb2, aw[2 * m], aw[2 * m + 1], b0, b1);
            else MMA884(ca, aw[2 * m], aw[2 * m + 1], b0, b1);
        }
        const float d = __half2float(__ushort_as_half((unsigned short) (hdr.x & 0xffffu)));
        const uint32_t slb = (hdr.y >> (8 * (ib >> 1))) & 0xffu;
        const int ls = (int) ((slb >> (4 * (ib & 1))) & 0xfu) | (int) (((hdr.x >> (16 + 2 * ib)) & 3u) << 4);
        const float sc = d * (float) (ls - 32);
        float s4[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) s4[s] = __shfl_sync(0xffffffffu, sc, src[s]);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(s4[(i & 1) | ((i >> 2) << 1)], ca[i] + cb2[i], acc[i]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        cs[warp][row * 32 + qp * 8 + col] = acc[i];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < M * 32; e += WARPS * 32) {
        float v = 0.f;
#pragma unroll
        for (int k = 0; k < WARPS; ++k) v += cs[k][e];
        y[(size_t) (e >> 5) * N + blockIdx.x * 32 + (e & 31)] = v;
    }
}

template <int WARPS>
void launch_w(int T, const uint8_t* w, const __half* xi, float* y, int N, int Kd, cudaStream_t s) {
    const dim3 g(N / 32), b(WARPS * 32);
    switch (T) {
        case 1: qpn_iq4xs<1, WARPS><<<g, b, 0, s>>>(w, xi, y, N, Kd); break;
        case 2: qpn_iq4xs<2, WARPS><<<g, b, 0, s>>>(w, xi, y, N, Kd); break;
        case 3: qpn_iq4xs<3, WARPS><<<g, b, 0, s>>>(w, xi, y, N, Kd); break;
        case 4: qpn_iq4xs<4, WARPS><<<g, b, 0, s>>>(w, xi, y, N, Kd); break;
        case 5: qpn_iq4xs<5, WARPS><<<g, b, 0, s>>>(w, xi, y, N, Kd); break;
        case 6: qpn_iq4xs<6, WARPS><<<g, b, 0, s>>>(w, xi, y, N, Kd); break;
        case 7: qpn_iq4xs<7, WARPS><<<g, b, 0, s>>>(w, xi, y, N, Kd); break;
        default: qpn_iq4xs<8, WARPS><<<g, b, 0, s>>>(w, xi, y, N, Kd); break;
    }
}

void launch_qpn(int warps, int T, const uint8_t* w, const __half* xi, float* y, int N, int Kd, cudaStream_t s) {
    if (warps == 8) launch_w<8>(T, w, xi, y, N, Kd, s);
    else launch_w<4>(T, w, xi, y, N, Kd, s);
}

bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); return false; }
    return true;
}

struct Shape { const char* name; int Kd, N; };

double rel_rms(const std::vector<float>& y, const std::vector<double>& ref, int T, int N) {
    double num = 0, den = 0;
    for (size_t i = 0; i < (size_t) T * N; ++i) { const double d = (double) y[i] - ref[i]; num += d * d; den += ref[i] * ref[i]; }
    return std::sqrt(num / std::max(den, 1e-300));
}
double rel_rms_ff(const std::vector<float>& a, const std::vector<float>& b, int T, int N) {
    double num = 0, den = 0;
    for (size_t i = 0; i < (size_t) T * N; ++i) { const double d = (double) a[i] - b[i]; num += d * d; den += (double) b[i] * b[i]; }
    return std::sqrt(num / std::max(den, 1e-300));
}

}  // namespace

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 200;
    const int dev = argc > 2 ? std::atoi(argv[2]) : 0;
    if (!ck(cudaSetDevice(dev), "device")) return 1;
    cudaStream_t s;
    cudaStreamCreate(&s);
    const Shape shapes[] = {{"gdn qkv IQ4_XS", 2560, 10240}, {"gdn out IQ4_XS", 6144, 2560}, {"qsa q IQ4_XS", 2560, 12288}};
    int bad = 0;
    std::printf("qpn_iq4_bench: reps %d, device %d; times in us (median); err = rel rms vs fp64\n", reps, dev);
    for (const Shape& c : shapes) {
        const size_t bytes = K::native_mmvq_weight_bytes(23, c.Kd, c.N);
        const size_t expect = (size_t) c.N * (c.Kd / 256) * 136;
        if (bytes != expect) { std::printf("%s: weight bytes %zu != %zu\n", c.name, bytes, expect); return 1; }
        std::mt19937 rng(1234u + (unsigned) c.N);
        std::vector<uint8_t> w(bytes);
        for (auto& b : w) b = (uint8_t) (rng() & 0xff);
        std::uniform_real_distribution<float> ud(0.001f, 0.01f);
        const size_t nb = (size_t) c.N * (c.Kd / 256);
        for (size_t k = 0; k < nb; ++k) { const __half h = __float2half(ud(rng)); std::memcpy(&w[k * 136], &h, 2); }
        std::vector<float> x((size_t) 8 * c.Kd);
        std::normal_distribution<float> nx(0.f, 1.f);
        for (auto& v : x) v = nx(rng);
        // fp64 reference on the exact dequantized weights
        std::vector<double> ref((size_t) 8 * c.N, 0.0);
        std::vector<double> wr(c.Kd);
        for (int n = 0; n < c.N; ++n) {
            for (int kb = 0; kb < c.Kd / 256; ++kb) {
                const uint8_t* p = &w[((size_t) n * (c.Kd / 256) + kb) * 136];
                __half hd; std::memcpy(&hd, p, 2);
                const double d = (double) __half2float(hd);
                const uint16_t sh = (uint16_t) (p[2] | (p[3] << 8));
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((p[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
                    const double dl = d * (ls - 32);
                    const uint8_t* qs = p + 8 + 16 * ib;
                    for (int j = 0; j < 16; ++j) {
                        wr[kb * 256 + ib * 32 + j] = dl * h_kv[qs[j] & 0xf];
                        wr[kb * 256 + ib * 32 + j + 16] = dl * h_kv[qs[j] >> 4];
                    }
                }
            }
            for (int m = 0; m < 8; ++m) {
                double a = 0;
                const float* xm = &x[(size_t) m * c.Kd];
                for (int k = 0; k < c.Kd; ++k) a += wr[k] * xm[k];
                ref[(size_t) m * c.N + n] = a;
            }
        }
        const size_t copies = std::max<size_t>(2, std::min<size_t>(6, (64u << 20) / bytes + 1));
        std::vector<void*> dw;
        for (size_t k = 0; k < copies; ++k) {
            void* d = nullptr;
            if (!ck(cudaMalloc(&d, bytes), "malloc w") || !ck(cudaMemcpy(d, w.data(), bytes, cudaMemcpyHostToDevice), "copy w")) return 1;
            dw.push_back(d);
        }
        float *xf = nullptr, *y = nullptr; void *xq = nullptr, *xil = nullptr; __half* xi = nullptr;
        size_t ilb = 0;
        for (int T = 1; T <= 8; ++T) ilb = std::max(ilb, K::native_q8_1_il_bytes(c.Kd, T));
        if (!ck(cudaMalloc(&xf, x.size() * 4), "xf") || !ck(cudaMalloc(&y, (size_t) 8 * c.N * 4), "y") ||
            !ck(cudaMalloc(&xq, K::native_q8_1_bytes(c.Kd, 8)), "xq") || !ck(cudaMalloc(&xil, ilb), "xil") ||
            !ck(cudaMalloc(&xi, x.size() * 2), "xi"))
            return 1;
        cudaMemcpy(xf, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        K::quantize_q8_1_rows(xf, 8, c.Kd, xq, s);
        prep_x<<<(8 * c.Kd + 255) / 256, 256, 0, s>>>(xf, xi, c.Kd, 8);
        if (!ck(cudaStreamSynchronize(s), "prep")) return 1;
        std::vector<cudaEvent_t> ev((size_t) 2 * reps);
        for (auto& e : ev) cudaEventCreate(&e);
        auto median = [&](auto&& fn) {
            for (int r = 0; r < 20; ++r) fn(r % (int) copies);
            for (int r = 0; r < reps; ++r) { cudaEventRecord(ev[2 * r], s); fn(r % (int) copies); cudaEventRecord(ev[2 * r + 1], s); }
            cudaStreamSynchronize(s);
            std::vector<float> t(reps);
            for (int r = 0; r < reps; ++r) cudaEventElapsedTime(&t[r], ev[2 * r], ev[2 * r + 1]);
            std::nth_element(t.begin(), t.begin() + reps / 2, t.end());
            return 1000.0 * t[reps / 2];
        };
        std::vector<float> h((size_t) 8 * c.N), hd((size_t) 8 * c.N);
        std::printf("== %s (K %d, N %d, %.2f MiB)\n", c.name, c.Kd, c.N, bytes / 1048576.0);
        std::printf("  T | dp4a   il     | qpn4   qpn8   | best qpn/prod | err dp4a  err qpn   qpn-vs-dp4a | prep q8_1 / f16\n");
        for (int T = 1; T <= 8; ++T) {
            K::native_mmvq(23, dw[0], xq, y, c.Kd, c.N, T, s);
            cudaMemcpy(hd.data(), y, (size_t) T * c.N * 4, cudaMemcpyDeviceToHost);
            const double e_dp = rel_rms(hd, ref, T, c.N);
            const double t_dp = median([&](int k) { K::native_mmvq(23, dw[k], xq, y, c.Kd, c.N, T, s); });
            double t_il = -1;
            if (K::native_mmvq_il_supported(23, T, c.N)) {
                K::native_q8_1_interleave(xq, xil, c.Kd, T, s);
                t_il = median([&](int k) { K::native_mmvq_il(23, dw[k], xq, xil, y, c.Kd, c.N, T, s); });
                cudaMemcpy(h.data(), y, (size_t) T * c.N * 4, cudaMemcpyDeviceToHost);
                if (rel_rms_ff(h, hd, T, c.N) > 1e-6) std::printf("  (il differs from dp4a: %.2e)\n", rel_rms_ff(h, hd, T, c.N));
            }
            double t_q[2], e_q = 0, e_qd = 0;
            for (int wi = 0; wi < 2; ++wi) {
                const int warps = wi ? 8 : 4;
                cudaMemset(y, 0, (size_t) 8 * c.N * 4);
                launch_qpn(warps, T, (const uint8_t*) dw[0], xi, y, c.N, c.Kd, s);
                if (!ck(cudaStreamSynchronize(s), "qpn")) return 1;
                cudaMemcpy(h.data(), y, (size_t) T * c.N * 4, cudaMemcpyDeviceToHost);
                const double e = rel_rms(h, ref, T, c.N);
                if (wi == 0) { e_q = e; e_qd = rel_rms_ff(h, hd, T, c.N); }
                if (e > 1e-2) { std::printf("  QPN%d T=%d WRONG: rel rms %.3e\n", warps, T, e); ++bad; }
                t_q[wi] = median([&](int k) { launch_qpn(warps, T, (const uint8_t*) dw[k], xi, y, c.N, c.Kd, s); });
            }
            const double t_pq = median([&](int) { K::quantize_q8_1_rows(xf, T, c.Kd, xq, s); });
            const double t_ph = median([&](int) { prep_x<<<(T * c.Kd + 255) / 256, 256, 0, s>>>(xf, xi, c.Kd, T); });
            K::quantize_q8_1_rows(xf, 8, c.Kd, xq, s);
            const double prod = t_il > 0 ? std::min(t_dp, t_il) : t_dp;
            const double best = std::min(t_q[0], t_q[1]);
            std::printf("  %d | %6.1f %6.1f | %6.1f %6.1f | %5.2f         | %.2e  %.2e  %.2e    | %5.1f / %5.1f\n", T, t_dp, t_il,
                        t_q[0], t_q[1], best / prod, e_dp, e_q, e_qd, t_pq, t_ph);
        }
        for (auto& e : ev) cudaEventDestroy(e);
        for (void* d : dw) cudaFree(d);
        cudaFree(xf); cudaFree(y); cudaFree(xq); cudaFree(xil); cudaFree(xi);
    }
    std::printf("qpn_iq4_bench: %s\n", bad ? "FAILED" : "ok");
    return bad ? 1 : 0;
}
