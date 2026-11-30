// v100opt P13: q8_1 written by the sFNX read (STRATA_HC_SFNX_QFUSE=1) vs the caller's quantize, byte for byte.
// usage: hc_sfnx_q8_test [one=0|1] [grid] [device] [onlyT]   (defaults 1, 40, 0, 0). one and grid are read as process statics
//   v100opt P13b: onlyT = 0 replays every T; otherwise only that single T (1..4).
//   (STRATA_HC_SFNX_ONE / STRATA_HC_SFNX_GRID), so run the parity matrix with one=1 / one=0 and grid=40 / 80.
#include "strata/kernels/hc_sfnx.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_mmvq.hpp"   // native_quantize_q8_1 / _il, native_q8_1_il_bytes
#include <cmath>   // v100opt P14: the cpu reference
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace K = strata::kernels;
#define CK(call) do { const cudaError_t e_ = (call); if (e_ != cudaSuccess) { std::fprintf(stderr, "Q8 error %s: %s\n", #call, cudaGetErrorString(e_)); return 1; } } while (0)

static constexpr int N = 2560, HC = 4, D = N * HC, LR = 320, TMAX = 8;
static constexpr int64_t NB = (int64_t) LR * D / 32;   // 102400 Q8_0 blocks a matrix, 34 bytes each

// sFNX's Q8 layout: bytes 0-1 the fp16 scale, bytes 2-33 the int8 codes
static void fill_q8(std::vector<uint8_t>& buf, std::mt19937& rng) {
    std::uniform_int_distribution<int> q(-127, 127);
    const uint16_t hb = __half_as_ushort(__float2half(0.002f));
    for (int64_t b = 0; b < NB; ++b) {
        uint8_t* p = buf.data() + (size_t) b * 34;
        p[0] = (uint8_t) (hb & 0xffu);
        p[1] = (uint8_t) (hb >> 8);
        for (int i = 2; i < 34; ++i) p[i] = (uint8_t) (int8_t) q(rng);
    }
}
static uint16_t bf16_of(float v) { uint32_t b; std::memcpy(&b, &v, 4); return (uint16_t) (b >> 16); }

// fill R for an input mode: 0 random, 1 all zero, 2 large but finite amplitude
static void fill_R(std::vector<float>& R0, std::mt19937& rng, int mode) {
    if (mode == 1) { for (float& v : R0) v = 0.0f; return; }
    if (mode == 2) { std::uniform_real_distribution<float> u(-4000.0f, 4000.0f); for (float& v : R0) v = u(rng); return; }
    std::uniform_real_distribution<float> u(0.0f, 1.0f); for (float& v : R0) v = u(rng);
}

// v100opt P14: a CPU reference for mixed / inject in double precision, on the Q8_0 bytes as fill_q8 made them
// (k_conv reorganizes them but keeps every scale and code). Same quantization structure as k_hc: xs per slice in
// 32-blocks to int8 + a scale, the down dots as ints scaled by weight scale x activation scale, lo as silu of the
// rs-weighted sums re-quantized per 32, then the up dots and the mean over HC. Float rounding is not emulated bit
// for bit (rsqrtf and __expf are approximations), so it is a tolerance check, not a bitwise one.
static constexpr int R_SL = 512, R_NS = 20, R_SPS = 5, R_ROWS = 324;
static inline double p14_f16(uint16_t h) {
    const uint32_t sg = (uint32_t) (h >> 15) & 1u, ex = (uint32_t) (h >> 10) & 0x1fu, m = (uint32_t) h & 0x3ffu;
    if (ex == 0x1fu) { const uint32_t b = (sg << 31) | 0x7f800000u | (m << 13); float f; std::memcpy(&f, &b, 4); return (double) f; }
    if (ex == 0) { const double v = (double) m * 5.9604644775390625e-8; return sg ? -v : v; }
    const uint32_t b = (sg << 31) | ((ex + 112u) << 23) | (m << 13); float f; std::memcpy(&f, &b, 4); return (double) f;
}
static void cpu_ref(const std::vector<float>& R0, const std::vector<uint8_t>& hq, const std::vector<float>& wn,
                    double eps, int T, std::vector<float>& mix)
{
    auto rprime = [&](int k, int c, int i) -> float {   // bo = 0.25 and inj_prev = 0.5: the test's own fill
        const float r = R0[(size_t) k * D + c * N + i];
        return std::fmaf(0.25f, 2.0f / (1.0f + std::exp(-0.125f)), r);
    };
    auto wq8 = [&](int64_t blk, int lane) -> int { return (int) (int8_t) hq[(size_t) blk * 34 + 2 + lane]; };
    auto wsc8 = [&](int64_t blk) -> double {
        return p14_f16((uint16_t) (hq[(size_t) blk * 34] | ((uint16_t) hq[(size_t) blk * 34 + 1] << 8)));
    };
    std::vector<double> part((size_t) R_NS * T * R_ROWS, 0.0), ssp((size_t) T * R_NS, 0.0);
    for (int s = 0; s < R_NS; ++s) {
        const int c = s / R_SPS, i0 = (s % R_SPS) * R_SL, col0 = s * R_SL;
        for (int k = 0; k < T; ++k) {
            double r[R_SL]; float xs[R_SL];
            for (int j = 0; j < R_SL; ++j) r[j] = rprime(k, c, i0 + j);
            for (int j = 0; j < R_SL; ++j) xs[j] = (float) (r[j] * (double) wn[col0 + j]);
            double v = 0.0;
            for (int j = 0; j < R_SL; ++j) v += r[j] * r[j];
            ssp[(size_t) k * R_NS + s] = v;
            int8_t xq[R_SL]; double xd[R_SL / 32];
            for (int blk = 0; blk < R_SL / 32; ++blk) {
                double amax = 0.0;
                for (int l = 0; l < 32; ++l) { const double a = std::fabs((double) xs[blk * 32 + l]); if (a > amax) amax = a; }
                const double sc = amax / 127.0;
                for (int l = 0; l < 32; ++l) xq[blk * 32 + l] = amax == 0.0 ? 0 : (int8_t) std::round(xs[blk * 32 + l] / sc);
                xd[blk] = sc;
            }
            for (int rr = 0; rr < LR; ++rr) {
                double acc = 0.0;
                const int64_t w32 = (int64_t) rr * 320 + (int64_t) s * 16;   // (rr * D + col0) / 32
                for (int blk = 0; blk < R_SL / 32; ++blk) {
                    int64_t iv = 0;
                    for (int l = 0; l < 32; ++l) iv += (int64_t) wq8(w32 + blk, l) * (int64_t) xq[blk * 32 + l];
                    acc += (double) iv * (wsc8(w32 + blk) * xd[blk]);
                }
                part[((size_t) s * T + k) * R_ROWS + rr] = acc;
            }
        }
    }
    std::vector<int8_t> loq((size_t) T * LR, 0);
    std::vector<double> lod((size_t) T * LR / 32, 0.0), rsall((size_t) T * HC, 0.0);
    for (int k = 0; k < T; ++k) {
        for (int cc = 0; cc < HC; ++cc) {
            double vv = 0.0;
            for (int ss = 0; ss < R_SPS; ++ss) vv += ssp[(size_t) k * R_NS + cc * R_SPS + ss];
            rsall[(size_t) k * HC + cc] = 1.0 / std::sqrt(vv / (double) N + eps);
        }
        for (int blk = 0; blk < LR / 32; ++blk) {
            float lv[32];
            for (int l = 0; l < 32; ++l) {
                const int row = blk * 32 + l;
                double sum = 0.0;
                for (int cc = 0; cc < HC; ++cc) {
                    double pp = 0.0;
                    for (int ss = 0; ss < R_SPS; ++ss) pp += part[((size_t) ss * T + k) * R_ROWS + row];
                    sum += rsall[(size_t) k * HC + cc] * pp;
                }
                const double z = sum / (double) HC;
                lv[l] = (float) (z / (1.0 + std::exp(-z)));
            }
            double amax = 0.0;
            for (int l = 0; l < 32; ++l) { const double a = std::fabs((double) lv[l]); if (a > amax) amax = a; }
            const double sc = amax / 127.0;
            for (int l = 0; l < 32; ++l) loq[blk * 32 + l] = amax == 0.0 ? 0 : (int8_t) std::round(lv[l] / sc);
            lod[blk] = sc;
        }
    }
    for (int k = 0; k < T; ++k) {
        for (int b = 0; b < N / 32; ++b) {
            for (int col = 0; col < 32; ++col) {
                const int dc = b * 32 + col;
                double m4[HC];
                for (int cc = 0; cc < HC; ++cc) {
                    double a = 0.0;
                    for (int uj = 0; uj < LR / 32; ++uj) {
                        const int64_t w32 = ((int64_t) cc * N + dc) * (LR / 32) + uj;
                        int64_t iv = 0;
                        for (int l = 0; l < 32; ++l) iv += (int64_t) wq8(w32, l) * (int64_t) loq[uj * 32 + l];   // v100opt P14b: the weight block is w32 (was w32 + l: wrong bytes, and a read past hq)
                        a += (double) iv * (wsc8(w32) * lod[uj]);
                    }
                    const double rv = (double) rprime(k, cc, dc);
                    m4[cc] = (1.0 / (1.0 + std::exp(-a))) * (rv * (double) wn[(size_t) cc * N + dc] * rsall[(size_t) k * HC + cc]);
                }
                mix[(size_t) k * N + dc] = (float) ((m4[0] + m4[1] + m4[2] + m4[3]) / (double) HC);
            }
        }
    }
}

int main(int argc, char** argv) {
    const int one = argc > 1 ? (std::atoi(argv[1]) ? 1 : 0) : 1;
    const int grid = argc > 2 ? std::atoi(argv[2]) : 40;
    const int device = argc > 3 ? std::atoi(argv[3]) : 0;
    const int onlyT = argc > 4 ? std::atoi(argv[4]) : 0;   // v100opt P13b: 0 = all T, else only this T
    const int mode_test = argc > 5 ? std::atoi(argv[5]) : 0;   // v100opt P13c: 0 = parity (unchanged), 1 = repro; v100opt P14: 2 = the CPU reference
    // process statics: set the env before the first read / prepare
    std::string one_s = one ? "4" : "0";   // one = (T <= STRATA_HC_SFNX_ONE): 4 covers every T we test when one
    setenv("STRATA_HC_SFNX_ONE", one_s.c_str(), 1);
    setenv("STRATA_HC_SFNX_GRID", std::to_string(grid).c_str(), 1);
    unsetenv("STRATA_HC_SFNX_SPLIT");   // v100opt P13: the fused form only
    std::printf("P13 test one=%d grid=%d device=%d onlyT=%d\n", one, grid, device, onlyT);   // v100opt P13b

    CK(cudaSetDevice(device));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 rng(4321);

    std::vector<uint8_t> hq((size_t) NB * 34);
    fill_q8(hq, rng);
    uint8_t *q8_down = nullptr, *q8_up = nullptr;
    CK(cudaMalloc((void**) &q8_down, (size_t) NB * 34));
    CK(cudaMalloc((void**) &q8_up, (size_t) NB * 34));
    CK(cudaMemcpy(q8_down, hq.data(), (size_t) NB * 34, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(q8_up, hq.data(), (size_t) NB * 34, cudaMemcpyHostToDevice));
    std::string err;
    if (!K::hc_sfnx_convert(q8_down, NB, err)) { std::fprintf(stderr, "Q8 error convert(down): %s\n", err.c_str()); return 1; }
    if (!K::hc_sfnx_convert(q8_up, NB, err)) { std::fprintf(stderr, "Q8 error convert(up): %s\n", err.c_str()); return 1; }
    if (!K::hc_sfnx_prepare(err)) { std::fprintf(stderr, "Q8 error prepare: %s\n", err.c_str()); return 1; }

    std::vector<float> w_norm((size_t) D);
    { std::uniform_real_distribution<float> u(0.5f, 1.5f); for (float& v : w_norm) v = u(rng); }
    std::vector<uint16_t> w_inject((size_t) HC * D);
    { std::uniform_real_distribution<float> u(0.0f, 0.02f); for (uint16_t& v : w_inject) v = bf16_of(u(rng)); }

    float *w_norm_d = nullptr; uint16_t* w_inject_d = nullptr;
    CK(cudaMalloc((void**) &w_norm_d, (size_t) D * sizeof(float)));
    CK(cudaMalloc((void**) &w_inject_d, (size_t) HC * D * sizeof(uint16_t)));
    CK(cudaMemcpy(w_norm_d, w_norm.data(), (size_t) D * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(w_inject_d, w_inject.data(), (size_t) HC * D * sizeof(uint16_t), cudaMemcpyHostToDevice));

    float *R = nullptr, *mixed = nullptr, *inject = nullptr, *scratch = nullptr;
    CK(cudaMalloc((void**) &R, (size_t) TMAX * D * sizeof(float)));
    CK(cudaMalloc((void**) &mixed, (size_t) TMAX * N * sizeof(float)));
    CK(cudaMalloc((void**) &inject, (size_t) TMAX * HC * sizeof(float)));
    CK(cudaMalloc((void**) &scratch, (size_t) TMAX * HC * N * sizeof(float)));
    float* bo_d = nullptr; float* injp_d = nullptr;
    CK(cudaMalloc((void**) &bo_d, (size_t) TMAX * N * sizeof(float)));
    CK(cudaMalloc((void**) &injp_d, (size_t) TMAX * HC * sizeof(float)));
    std::vector<float> bo((size_t) TMAX * N, 0.25f), injp((size_t) TMAX * HC, 0.5f);
    CK(cudaMemcpy(bo_d, bo.data(), (size_t) TMAX * N * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(injp_d, injp.data(), (size_t) TMAX * HC * sizeof(float), cudaMemcpyHostToDevice));

    // q8_1 buffers: the plain blocks (TMAX * N/32 * 36) and the interleaved copy (native_q8_1_il_bytes(N, TMAX))
    const size_t q8_max = (size_t) TMAX * (N / 32) * 36;
    const size_t il_max = K::native_q8_1_il_bytes(N, TMAX);
    uint8_t *xq_ref = nullptr, *xq2 = nullptr, *xil_ref = nullptr, *xil2 = nullptr;
    CK(cudaMalloc((void**) &xq_ref, q8_max));
    CK(cudaMalloc((void**) &xq2, q8_max));
    CK(cudaMalloc((void**) &xil_ref, il_max));
    CK(cudaMalloc((void**) &xil2, il_max));

    K::FusedGrArgs args[TMAX];
    for (int t = 0; t < TMAX; ++t) {
        K::FusedGrArgs& x = args[t];
        x.R = R + (size_t) t * D; x.R_out = R + (size_t) t * D;
        x.apply = true; x.bo_prev = bo_d + (size_t) t * N; x.inj_prev = injp_d + (size_t) t * HC;
        x.w_norm = w_norm_d; x.q8_down = q8_down; x.q8_up = q8_up; x.w_inject = w_inject_d;
        x.eps = 1e-6f; x.inject_out = inject + (size_t) t * HC; x.mixed = mixed + (size_t) t * N;
    }

    bool failed = false;
    // v100opt P13b: a recognisable sentinelle so unwritten buffers are visible, and both reads start identical
    auto sentinel = [&]() {
        CK(cudaMemset(mixed, 0xAB, (size_t) TMAX * N * sizeof(float)));
        CK(cudaMemset(scratch, 0xAB, (size_t) TMAX * HC * N * sizeof(float)));
    };
    // v100opt P13c: the parity sweep runs only in parity mode (default): the loop body is untouched
    for (int mode = 0; !mode_test && mode < 3; ++mode) {
        std::vector<float> R0((size_t) TMAX * D);
        fill_R(R0, rng, mode);
        for (int T = 1; T <= 4; ++T) {
            if (onlyT && T != onlyT) continue;   // v100opt P13b
            const size_t q8_bytes = (size_t) T * (N / 32) * 36;   // mixed's q8_1 blocks for T tokens
            const size_t il_bytes = K::native_q8_1_il_bytes(N, T);
            CK(cudaMemset(xq_ref, 0, q8_max)); CK(cudaMemset(xq2, 0, q8_max));
            CK(cudaMemset(xil_ref, 0, il_max)); CK(cudaMemset(xil2, 0, il_max));

            // -------- reference: the read WITHOUT P13, then the caller's quantize on mixed
            setenv("STRATA_HC_SFNX_QFUSE", "", 1);  // off
            for (int t = 0; t < TMAX; ++t) { args[t].q8_mixed = nullptr; args[t].q8_il = nullptr; }
            sentinel();   // v100opt P13b
            CK(cudaMemcpy(R, R0.data(), (size_t) T * D * sizeof(float), cudaMemcpyHostToDevice));
            (void) K::hc_sfnx_read(args, T, scratch, (void*) st);
            CK(cudaGetLastError()); CK(cudaStreamSynchronize(st));
            std::vector<float> refM((size_t) T * N), refR((size_t) T * D);
            CK(cudaMemcpy(refM.data(), mixed, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(refR.data(), R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToHost));
            if (T == 1) K::native_quantize_q8_1(mixed, xq_ref, N, 1, (void*) st);
            else K::native_quantize_q8_1_il(mixed, xq_ref, xil_ref, N, T, (void*) st);
            CK(cudaGetLastError()); CK(cudaStreamSynchronize(st));
            std::vector<uint8_t> xq_h(q8_bytes), xil_h(il_bytes);
            CK(cudaMemcpy(xq_h.data(), xq_ref, q8_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(xil_h.data(), xil_ref, il_bytes, cudaMemcpyDeviceToHost));

            // -------- P13: the read writes the q8_1 image (and its interleaved copy) inside k_hc
            setenv("STRATA_HC_SFNX_QFUSE", "1", 1);
            for (int t = 0; t < TMAX; ++t) {
                args[t].q8_mixed = xq2 + (size_t) t * (N / 32) * 36;
                args[t].q8_il = (T >= 2 && T <= 4) ? xil2 : nullptr;
            }
            sentinel();   // v100opt P13b: same starting state as the reference read
            CK(cudaMemcpy(R, R0.data(), (size_t) T * D * sizeof(float), cudaMemcpyHostToDevice));
            const bool wrote = K::hc_sfnx_read(args, T, scratch, (void*) st);
            CK(cudaGetLastError()); CK(cudaStreamSynchronize(st));
            std::vector<float> gotM((size_t) T * N), gotR((size_t) T * D);
            CK(cudaMemcpy(gotM.data(), mixed, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(gotR.data(), R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<uint8_t> xq_g(q8_bytes), xil_g(il_bytes);
            CK(cudaMemcpy(xq_g.data(), xq2, q8_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(xil_g.data(), xil2, il_bytes, cudaMemcpyDeviceToHost));

            // v100opt P13b: per-buffer counts with the first faulty index
            size_t nM = 0, nR = 0, nQ = 0, nI = 0;
            int fM = -1, fR = -1, fQ = -1, fI = -1;
            for (size_t i = 0; i < refM.size(); ++i) if (refM[i] != gotM[i]) { if (fM < 0) fM = (int) i; ++nM; }
            for (size_t i = 0; i < refR.size(); ++i) if (refR[i] != gotR[i]) { if (fR < 0) fR = (int) i; ++nR; }
            for (size_t i = 0; i < q8_bytes; ++i) if (xq_h[i] != xq_g[i]) { if (fQ < 0) fQ = (int) i; ++nQ; }
            if (T >= 2) for (size_t i = 0; i < il_bytes; ++i) if (xil_h[i] != xil_g[i]) { if (fI < 0) fI = (int) i; ++nI; }
            const size_t nW = wrote ? 0 : 1;   // v100opt P13b: the read must report it wrote the image
            // v100opt P13b: first-fault details per buffer
            std::string first;
            char bb[256];
            if (fM >= 0) { std::snprintf(bb, sizeof bb, "mixed[i=%zu t=%zu col=%zu exp=%.9g got=%.9g] ", (size_t) fM, (size_t) fM / N, (size_t) fM % N, refM[fM], gotM[fM]); first += bb; }
            if (fR >= 0) { std::snprintf(bb, sizeof bb, "R[i=%zu t=%zu off=%zu exp=%.9g got=%.9g] ", (size_t) fR, (size_t) fR / D, (size_t) fR % D, refR[fR], gotR[fR]); first += bb; }
            if (fQ >= 0) { const size_t per = (size_t) (N / 32) * 36; std::snprintf(bb, sizeof bb, "xq[i=%zu t=%zu blk=%zu pos=%zu exp=%02x got=%02x] ", (size_t) fQ, (size_t) fQ / per, (size_t) (fQ % per) / 36, (size_t) fQ % 36, xq_h[fQ], xq_g[fQ]); first += bb; }
            if (fI >= 0) {   // v100opt P13b: zone from q8_1_il_parts: bm [0,words*4), pm [words*4,2*), d [2*,...)
                const size_t nb = (size_t) (N / 32); const int cp = (T <= 2) ? 2 : (T <= 4) ? 4 : 8;
                const size_t words = nb * 8 * (size_t) cp, bw = words * sizeof(int);
                size_t z = (size_t) fI; const char* zn = "bm";
                if (z >= 2 * bw) { z -= 2 * bw; zn = "d"; } else if (z >= bw) { z -= bw; zn = "pm"; }
                std::snprintf(bb, sizeof bb, "xil[zone=%s i=%zu inzone=%zu cp=%d exp=%02x got=%02x] ", zn, (size_t) fI, z, cp, xil_h[fI], xil_g[fI]); first += bb;
            }
            const size_t total = nW + nM + nR + nQ + nI;
            if (total) failed = true;
            std::printf("P13 T=%d one=%d grid=%d mode=%d wrote=%d mixed=%zu R=%zu xq=%zu xil=%zu %s\n", T, one, grid, mode, wrote ? 1 : 0, nM, nR, nQ, nI, first.c_str());
        }
    }
    // v100opt P13c: repro mode - is k_hc non-deterministic, or does the parity harness's second read see the first?
    if (mode_test == 1) {   // v100opt P14: 2 now goes to the CPU reference below
        std::printf("P13C mode=repro one=%d grid=%d onlyT=%d\n", one, grid, onlyT);
        // v100opt P13c: B needs its own q8_1 destinations per read (no sharing of xq2/xil2)
        uint8_t *xq_b1 = nullptr, *xq_b2 = nullptr, *xil_b1 = nullptr, *xil_b2 = nullptr;
        CK(cudaMalloc((void**) &xq_b1, q8_max)); CK(cudaMalloc((void**) &xq_b2, q8_max));
        CK(cudaMalloc((void**) &xil_b1, il_max)); CK(cudaMalloc((void**) &xil_b2, il_max));
        // v100opt P13c: C's game 2: its own mixed / scratch / inject (and R: the read demands every token's buffers
        // contiguous); the weights and hc_sfnx_prepare stay shared, as in steady-state use
        float *R2 = nullptr, *mixed2 = nullptr, *inject2 = nullptr, *scratch2 = nullptr;
        CK(cudaMalloc((void**) &R2, (size_t) TMAX * D * sizeof(float)));
        CK(cudaMalloc((void**) &mixed2, (size_t) TMAX * N * sizeof(float)));
        CK(cudaMalloc((void**) &inject2, (size_t) TMAX * HC * sizeof(float)));
        CK(cudaMalloc((void**) &scratch2, (size_t) TMAX * HC * N * sizeof(float)));
        K::FusedGrArgs args2[TMAX];
        for (int t = 0; t < TMAX; ++t) {
            K::FusedGrArgs& x = args2[t];
            x.R = R2 + (size_t) t * D; x.R_out = R2 + (size_t) t * D;
            x.apply = true; x.bo_prev = bo_d + (size_t) t * N; x.inj_prev = injp_d + (size_t) t * HC;
            x.w_norm = w_norm_d; x.q8_down = q8_down; x.q8_up = q8_up; x.w_inject = w_inject_d;
            x.eps = 1e-6f; x.inject_out = inject2 + (size_t) t * HC; x.mixed = mixed2 + (size_t) t * N;
        }
        // v100opt P13c: one read's starting state: sentinel over mixed/scratch/inject, R re-copied from R0
        auto prep = [&](float* m, float* sc, float* inj, float* rr, const std::vector<float>& R0, int T, int byte) -> int {
            CK(cudaMemset(m, byte, (size_t) TMAX * N * sizeof(float)));
            CK(cudaMemset(sc, byte, (size_t) TMAX * HC * N * sizeof(float)));
            CK(cudaMemset(inj, byte, (size_t) TMAX * HC * sizeof(float)));
            CK(cudaMemcpy(rr, R0.data(), (size_t) T * D * sizeof(float), cudaMemcpyHostToDevice));
            return 0;
        };
        // v100opt P13c: count the differing floats, with the first faulty index decomposed (step = N or D)
        auto cmp_f = [&](const std::vector<float>& a, const std::vector<float>& b, const char* tag, size_t step,
                         size_t& n, std::string& first) {
            n = 0;
            for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) {
                if (n == 0) { char bb[256]; std::snprintf(bb, sizeof bb, "%s[i=%zu t=%zu off=%zu a=%.9g b=%.9g] ", tag, i, i / step, i % step, a[i], b[i]); first += bb; }
                ++n;
            }
        };
        // v100opt P13c: same over q8_1 bytes
        auto cmp_b = [&](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, const char* tag,
                         size_t& n, std::string& first) {
            n = 0;
            for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) {
                if (n == 0) { char bb[256]; std::snprintf(bb, sizeof bb, "%s[i=%zu exp=%02x got=%02x] ", tag, i, a[i], b[i]); first += bb; }
                ++n;
            }
        };
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<float> R0((size_t) TMAX * D);
            fill_R(R0, rng, mode);
            for (int T = 1; T <= 4; ++T) {
                if (onlyT && T != onlyT) continue;   // v100opt P13b
                const size_t q8_bytes = (size_t) T * (N / 32) * 36;
                const size_t il_bytes = K::native_q8_1_il_bytes(N, T);

                // ---------------- A: two reads WITHOUT P13 (qfuse off, q8_mixed/q8_il null), distinct host copies
                setenv("STRATA_HC_SFNX_QFUSE", "", 1);   // v100opt P13c
                for (int t = 0; t < TMAX; ++t) { args[t].q8_mixed = nullptr; args[t].q8_il = nullptr; }
                std::vector<float> m1((size_t) T * N), m2((size_t) T * N), rr1((size_t) T * D), rr2((size_t) T * D);
                for (int pass = 0; pass < 2; ++pass) {
                    if (prep(mixed, scratch, inject, R, R0, T, pass ? 0xCD : 0xAB)) return 1;   // v100opt P13c
                    (void) K::hc_sfnx_read(args, T, scratch, (void*) st);
                    CK(cudaGetLastError()); CK(cudaStreamSynchronize(st));
                    float* dstm = pass ? m2.data() : m1.data(); float* dstr = pass ? rr2.data() : rr1.data();
                    CK(cudaMemcpy(dstm, mixed, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(dstr, R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToHost));
                }
                size_t nAm = 0, nAr = 0; std::string fA;
                cmp_f(m1, m2, "mixed", N, nAm, fA); cmp_f(rr1, rr2, "R", D, nAr, fA);
                std::printf("P13C T=%d one=%d grid=%d mode=%d A_noP13 mixed=%zu R=%zu %s\n", T, one, grid, mode, nAm, nAr, fA.c_str());

                // ---------------- B: two reads WITH P13, each into its own xq/xil destination
                setenv("STRATA_HC_SFNX_QFUSE", "1", 1);   // v100opt P13c
                std::vector<float> m3((size_t) T * N), m4((size_t) T * N), rr3((size_t) T * D), rr4((size_t) T * D);
                std::vector<uint8_t> qa1(q8_bytes), qa2(q8_bytes);
                for (int pass = 0; pass < 2; ++pass) {
                    uint8_t* xq_dst = pass ? xq_b2 : xq_b1; uint8_t* il_dst = pass ? xil_b2 : xil_b1;
                    CK(cudaMemset(xq_dst, 0, q8_max)); CK(cudaMemset(il_dst, 0, il_max));   // v100opt P13c
                    for (int t = 0; t < TMAX; ++t) {
                        args[t].q8_mixed = xq_dst + (size_t) t * (N / 32) * 36;
                        args[t].q8_il = (T >= 2 && T <= 4) ? il_dst : nullptr;
                    }
                    if (prep(mixed, scratch, inject, R, R0, T, pass ? 0xCD : 0xAB)) return 1;   // v100opt P13c
                    (void) K::hc_sfnx_read(args, T, scratch, (void*) st);
                    CK(cudaGetLastError()); CK(cudaStreamSynchronize(st));
                    float* dstm = pass ? m4.data() : m3.data(); float* dstr = pass ? rr4.data() : rr3.data();
                    CK(cudaMemcpy(dstm, mixed, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(dstr, R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy((pass ? qa2 : qa1).data(), xq_dst, q8_bytes, cudaMemcpyDeviceToHost));
                }
                size_t nBm = 0, nBr = 0, nBq = 0; std::string fB;
                cmp_f(m3, m4, "mixed", N, nBm, fB); cmp_f(rr3, rr4, "R", D, nBr, fB); cmp_b(qa1, qa2, "xq", nBq, fB);
                std::printf("P13C T=%d one=%d grid=%d mode=%d B_P13 mixed=%zu R=%zu xq=%zu %s\n", T, one, grid, mode, nBm, nBr, nBq, fB.c_str());

                // ---------------- C: parity again, but with separate device buffers per read (game 1 / game 2)
                CK(cudaMemset(xq_ref, 0, q8_max)); CK(cudaMemset(xq2, 0, q8_max));
                CK(cudaMemset(xil_ref, 0, il_max)); CK(cudaMemset(xil2, 0, il_max));
                setenv("STRATA_HC_SFNX_QFUSE", "", 1);   // v100opt P13c: game 1 = the read without P13 + the caller's quantize
                for (int t = 0; t < TMAX; ++t) { args[t].q8_mixed = nullptr; args[t].q8_il = nullptr; }
                if (prep(mixed, scratch, inject, R, R0, T, 0xAB)) return 1;   // v100opt P13c
                (void) K::hc_sfnx_read(args, T, scratch, (void*) st);
                CK(cudaGetLastError()); CK(cudaStreamSynchronize(st));
                std::vector<float> refM((size_t) T * N), refR((size_t) T * D);
                CK(cudaMemcpy(refM.data(), mixed, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(refR.data(), R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToHost));
                if (T == 1) K::native_quantize_q8_1(mixed, xq_ref, N, 1, (void*) st);
                else K::native_quantize_q8_1_il(mixed, xq_ref, xil_ref, N, T, (void*) st);
                CK(cudaGetLastError()); CK(cudaStreamSynchronize(st));
                std::vector<uint8_t> xq_h(q8_bytes), xil_h(il_bytes);
                CK(cudaMemcpy(xq_h.data(), xq_ref, q8_bytes, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(xil_h.data(), xil_ref, il_bytes, cudaMemcpyDeviceToHost));
                setenv("STRATA_HC_SFNX_QFUSE", "1", 1);   // v100opt P13c: game 2 = the read writing the q8_1 image
                for (int t = 0; t < TMAX; ++t) {
                    args2[t].q8_mixed = xq2 + (size_t) t * (N / 32) * 36;
                    args2[t].q8_il = (T >= 2 && T <= 4) ? xil2 : nullptr;
                }
                if (prep(mixed2, scratch2, inject2, R2, R0, T, 0xAB)) return 1;   // v100opt P13c
                const bool wroteC = K::hc_sfnx_read(args2, T, scratch2, (void*) st);
                CK(cudaGetLastError()); CK(cudaStreamSynchronize(st));
                std::vector<float> gotM((size_t) T * N), gotR((size_t) T * D);
                CK(cudaMemcpy(gotM.data(), mixed2, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(gotR.data(), R2, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToHost));
                std::vector<uint8_t> xq_g(q8_bytes), xil_g(il_bytes);
                CK(cudaMemcpy(xq_g.data(), xq2, q8_bytes, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(xil_g.data(), xil2, il_bytes, cudaMemcpyDeviceToHost));
                size_t nCm = 0, nCr = 0, nCq = 0, nCi = 0; std::string fC;
                cmp_f(refM, gotM, "mixed", N, nCm, fC); cmp_f(refR, gotR, "R", D, nCr, fC);
                cmp_b(xq_h, xq_g, "xq", nCq, fC);
                if (T >= 2) cmp_b(xil_h, xil_g, "xil", nCi, fC);
                std::printf("P13C T=%d one=%d grid=%d mode=%d C_separate wrote=%d mixed=%zu R=%zu xq=%zu xil=%zu %s\n",
                            T, one, grid, mode, wroteC ? 1 : 0, nCm, nCr, nCq, nCi, fC.c_str());
            }
        }
        std::printf("P13C_DONE\n");
        CK(cudaStreamDestroy(st));
        return 0;
    }

    // v100opt P14: mode_test = 2 - the CPU reference for T = 2 and T = 3: which of the GPU values is the correct one
    if (mode_test == 2) {
        std::setvbuf(stdout, nullptr, _IONBF, 0);   // v100opt P14b: no block buffer for the reference
        std::printf("P14 mode=cpu one=%d grid=%d onlyT=%d\n", one, grid, onlyT);
        auto prep2 = [&](float* m, float* sc, float* inj, float* rr, const std::vector<float>& R0, int T, int byte) -> int {
            CK(cudaMemset(m, byte, (size_t) TMAX * N * sizeof(float)));
            CK(cudaMemset(sc, byte, (size_t) TMAX * HC * N * sizeof(float)));
            CK(cudaMemset(inj, byte, (size_t) TMAX * HC * sizeof(float)));
            CK(cudaMemcpy(rr, R0.data(), (size_t) T * D * sizeof(float), cudaMemcpyHostToDevice));
            return 0;
        };
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<float> R0((size_t) TMAX * D);
            fill_R(R0, rng, mode);
            for (int T = 1; T <= 4; ++T) {
                if (onlyT && T != onlyT) continue;
                if (T != 2) continue;   // v100opt P14b: the host reference stays at T = 2
                std::vector<float> g1, g2, cref;
                for (int pass = 0; pass < 2; ++pass) {
                    if (prep2(mixed, scratch, inject, R, R0, T, pass ? 0xCD : 0xAB)) return 1;
                    (void) K::hc_sfnx_read(args, T, scratch, (void*) st);
                    CK(cudaGetLastError()); CK(cudaStreamSynchronize(st));
                    std::vector<float> g((size_t) T * N);
                    CK(cudaMemcpy(g.data(), mixed, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToHost));
                    if (pass) g2 = g; else g1 = g;
                }
                cpu_ref(R0, hq, w_norm, (double) args[0].eps, T, cref);
                size_t n12 = 0;
                for (int i = 0; i < T * N; ++i) if (g1[i] != g2[i]) ++n12;
                std::printf("P14CPU T=%d mode=%d g1_vs_g2=%zu\n", T, mode, n12);
                for (int t = 0; t < T; ++t) {
                    double worst = 0.0; size_t nbad = 0;
                    for (int i = 0; i < N; ++i) {
                        const double d1 = std::fabs((double) g1[(size_t) t * N + i] - (double) cref[(size_t) t * N + i]);
                        const double d2 = std::fabs((double) g2[(size_t) t * N + i] - (double) cref[(size_t) t * N + i]);
                        const double w = d1 > d2 ? d1 : d2;
                        if (w > worst) worst = w;
                        if (w > 8e-3) ++nbad;
                    }
                    for (int col = 0; col < 4; ++col)
                        std::printf("P14CPU T=%d mode=%d t=%d col=%d cpu=%.9g g1=%.9g g2=%.9g\n", T, mode, t, col,
                                    (double) cref[(size_t) t * N + col], (double) g1[(size_t) t * N + col],
                                    (double) g2[(size_t) t * N + col]);
                    std::printf("P14CPU T=%d mode=%d t=%d worst_vs_cpu=%.3e nbad_gt_8e-3=%zu\n", T, mode, t, worst, nbad);
                    std::fflush(stdout);   // v100opt P14b
                }
            }
        }
        std::printf("P14_CPU_DONE\n");
        CK(cudaStreamDestroy(st));
        return 0;
    }

    CK(cudaStreamDestroy(st));
    if (failed) { std::printf("FAILED\n"); return 1; }   // v100opt P13b
    std::printf("P13_TEST_DONE\n");
    return 0;
}
