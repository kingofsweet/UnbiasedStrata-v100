// src/kernels/nvfp4_expert_gpu_parity.cpp - the decode path's GPU experts (native_expert_grouped) on real NVFP4
// blobs with their global scales, against a double-precision expert.
//
//     nvfp4_expert_gpu_parity pack/experts.bin [layer expert ...]
//
// Eight tokens of N(0,1) activations through one expert: q8_1 input, gate/up with s_gate / s_up, SwiGLU, q8_1 of the
// hidden, down with s_down on its output. Only the two activation roundings separate it from the reference (~1%).
#include "strata/kernels/iq_kernels.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "strata/kernels/native_nvfp4_tc.hpp"
#include <fstream>
#include <random>
#include <vector>

namespace k = strata::kernels;
static int sk_env() { const char* v = std::getenv("STRATA_TC_SK"); return v ? std::atoi(v) : 8; }


namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: nvfp4_expert_gpu_parity pack/experts.bin [layer expert ...]\n"); return 2; }
    constexpr int64_t N = 2560, FF = 640;
    constexpr int T = 8;
    const k::NativeExpertLayout L = k::native_expert_layout(40, 40, N, FF);
    const size_t layer_bytes = 512 * L.bytes;          // L.bytes counts the 16-byte tail
    std::vector<int> picks;
    for (int i = 2; i + 1 < argc; i += 2) { picks.push_back(std::atoi(argv[i])); picks.push_back(std::atoi(argv[i + 1])); }
    if (picks.empty()) picks = {0, 0, 0, 7, 12, 100, 24, 300, 40, 5, 47, 511};
    std::ifstream f(argv[1], std::ios::binary);
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.f, 1.f);
    const ggml_type_traits* tt = ggml_get_type_traits(GGML_TYPE_NVFP4);
    double worst = 0;
    for (size_t pi = 0; pi < picks.size(); pi += 2) {
        const int layer = picks[pi], e = picks[pi + 1];
        std::vector<uint8_t> blob(L.bytes);
        f.seekg((std::streamoff) (layer * layer_bytes + (size_t) e * L.bytes));
        if (!f.read((char*) blob.data(), (std::streamsize) blob.size())) { std::fprintf(stderr, "cannot read\n"); return 2; }
        float tail[4];
        std::memcpy(tail, blob.data() + L.tail_off, sizeof tail);
        std::vector<float> wg((size_t) FF * N), wu((size_t) FF * N), wd((size_t) N * FF), x((size_t) T * N);
        tt->to_float(blob.data(), wg.data(), FF * N);
        tt->to_float(blob.data() + L.up_off, wu.data(), FF * N);
        tt->to_float(blob.data() + L.down_off, wd.data(), N * FF);
        for (float& v : x) v = nd(rng);
        // STRATA_TC_XOUTLIER=<mag>: plant a massive activation in token 0, as the real prompt path does.
        // The decode path scales such a row by 2^e in q81_to_half_kernel; whether it is restored is
        // exactly what this harness is asked to show.
        if (const char* ov = std::getenv("STRATA_TC_XOUTLIER")) {
            const float mag = (float) std::atof(ov);
            x[0] = mag;
            std::printf("  [xoutlier] x[0][0] = %.6g\n", mag);
        }
        std::vector<double> ref((size_t) T * N);
        for (int t = 0; t < T; ++t) {
            std::vector<double> h(FF);
            for (int64_t r = 0; r < FF; ++r) {
                double g = 0, u = 0;
                for (int64_t c = 0; c < N; ++c) {
                    g += (double) wg[(size_t) r * N + c] * x[(size_t) t * N + c];
                    u += (double) wu[(size_t) r * N + c] * x[(size_t) t * N + c];
                }
                g *= tail[0];
                u *= tail[1];
                h[r] = g / (1 + std::exp(-g)) * u;
            }
            for (int64_t r = 0; r < N; ++r) {
                double s = 0;
                for (int64_t c = 0; c < FF; ++c) s += (double) wd[(size_t) r * FF + c] * h[c];
                ref[(size_t) t * N + r] = s * tail[2];
            }
        }
        uint8_t* db; float *dx, *dout; void *dxq, *scr; unsigned long long* dptr; int32_t *dstart, *dng, *ddst, *dtok;
        ck(cudaMalloc(&db, blob.size()), "blob");
        ck(cudaMemcpy(db, blob.data(), blob.size(), cudaMemcpyHostToDevice), "blob");
        // TC path: the blob must carry the fragment order before the kernel reads it.
        const char* tce = std::getenv("STRATA_NVFP4_TC");
        const bool tc = tce != nullptr && tce[0] == '1';
        if (tc) {
            std::vector<uint8_t> before(64);
            ck(cudaMemcpy(before.data(), db, 64, cudaMemcpyDeviceToHost), "dump before");
            void* pscr = nullptr;
            ck(cudaMalloc(&pscr, blob.size()), "prepack scratch");
            strata::kernels::native_nvfp4_tc_prepack_expert(db, pscr, N, FF, nullptr);
            ck(cudaDeviceSynchronize(), "prepack");
            cudaFree(pscr);
            std::vector<uint8_t> after(64);
            ck(cudaMemcpy(after.data(), db, 64, cudaMemcpyDeviceToHost), "dump after");
            int diff = 0;
            for (int i = 0; i < 64; ++i) if (before[i] != after[i]) ++diff;
            std::printf("  [prepack] octets differents dans les 64 premiers : %d/64\n", diff);
            std::printf("  [prepack] avant :");
            for (int i = 0; i < 8; ++i) std::printf(" %02x", before[i]);
            std::printf("\n  [prepack] apres :");
            for (int i = 0; i < 8; ++i) std::printf(" %02x", after[i]);
            std::printf("\n");
        }
        ck(cudaMalloc(&dx, x.size() * 4), "x");
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        ck(cudaMalloc(&dxq, (size_t) T * N / 32 * 36), "xq");
        ck(cudaMalloc(&dout, (size_t) T * N * 4), "out");
        ck(cudaMalloc(&scr, k::native_expert_scratch_bytes(T, FF, N)), "scratch");
        const unsigned long long ptr = (unsigned long long) db;
        const int32_t start[2] = {0, T}, ng = 1;
        // tok and dst deliberately differ: the gate/up projections index by token slot, the down
        // projection by entry.  Equal arrays would hide a mix-up between the two.
        // STRATA_TC_PERM=1: make dst a real PERMUTATION, as verify_kernels.cu:1409 does (the entry's
        // original index sits at its grouped position).  The default identity is what hid the bug in
        // which gate/up wrote at ent_dst[e] while the bounded SwiGLU read row e.
        int32_t ids[T] = {0, 1, 2, 3, 4, 5, 6, 7};
        if (std::getenv("STRATA_TC_PERM")) {
            const int32_t perm[T] = {5, 0, 7, 2, 1, 6, 3, 4};   // a genuine derangement
            for (int i = 0; i < T; ++i) ids[perm[i]] = i;      // dst[grouped] = original index
        }
        const int32_t toks[T] = {3, 6, 1, 7, 0, 4, 2, 5};
        ck(cudaMalloc(&dptr, 8), "p"); ck(cudaMemcpy(dptr, &ptr, 8, cudaMemcpyHostToDevice), "p");
        ck(cudaMalloc(&dstart, 8), "s"); ck(cudaMemcpy(dstart, start, 8, cudaMemcpyHostToDevice), "s");
        ck(cudaMalloc(&dng, 4), "n"); ck(cudaMemcpy(dng, &ng, 4, cudaMemcpyHostToDevice), "n");
        ck(cudaMalloc(&ddst, 4 * T), "d"); ck(cudaMemcpy(ddst, ids, 4 * T, cudaMemcpyHostToDevice), "d");
        ck(cudaMalloc(&dtok, 4 * T), "t"); ck(cudaMemcpy(dtok, toks, 4 * T, cudaMemcpyHostToDevice), "t");
        k::quantize_q8_1_rows(dx, T, N, dxq, nullptr);
        // ---- isolated check of the gate projection alone ----
        if (tc) {
            half* dxh = nullptr;
            ck(cudaMalloc(&dxh, (size_t) T * N * 2), "xh");
            float* drs = nullptr;
            ck(cudaMalloc(&drs, (size_t) T * 4), "rs");
            strata::kernels::native_nvfp4_tc_quantize_activations(dxq, dxh, N, T, nullptr, drs);
            // the kernel reads row_scale by OUTPUT row; scatter the per-activation scale there
            float rs_tok[T]; ck(cudaMemcpy(rs_tok, drs, T * 4, cudaMemcpyDeviceToHost), "rs back");
            float rs_dst[T]; for (int e2 = 0; e2 < T; ++e2) rs_dst[e2] = rs_tok[toks[e2]];
            ck(cudaMemcpy(drs, rs_dst, T * 4, cudaMemcpyHostToDevice), "rs scatter");
            float* dg = nullptr;
            ck(cudaMalloc(&dg, (size_t) T * FF * 4), "g");
            ck(cudaMemset(dg, 0, (size_t) T * FF * 4), "g0");
            std::printf("  [unit] gate seul, apres prepack\n");
            strata::kernels::native_nvfp4_tc_run(dptr, 0, (size_t) FF * (N / 64) * 36, L.tail_off, 0, dxh, dstart, dng,
                                                 dtok, ddst, dg, N, FF, T, 1, FF, sk_env(), 1, nullptr, nullptr, nullptr, nullptr, nullptr, drs);
            ck(cudaDeviceSynchronize(), "unit run");
            std::vector<float> gv((size_t) T * FF);
            ck(cudaMemcpy(gv.data(), dg, gv.size() * 4, cudaMemcpyDeviceToHost), "unit out");
            double num = 0, den = 0;
            for (int e = 0; e < T; ++e) {
                const int t = toks[e], d = ids[e];
                for (int64_t r = 0; r < FF; ++r) {
                    double g = 0;
                    for (int64_t c = 0; c < N; ++c) g += (double) wg[(size_t) r * N + c] * x[(size_t) t * N + c];
                    g *= tail[0];
                    const double diff = (double) gv[(size_t) d * FF + r] - g;
                    num += diff * diff; den += g * g;
                }
            }
            std::printf("  [unit] gate rel=%.3f%%  gv[0..3]:", 100 * std::sqrt(num / den));
            float r0[4];
            for (int j = 0; j < 4; ++j) {
                double g = 0;
                for (int64_t c = 0; c < N; ++c) g += (double) wg[(size_t) j * N + c] * x[(size_t) toks[0] * N + c];
                r0[j] = (float) (g * tail[0]);
            }
            std::printf("  [unit] ref[0..3]      : %.5g %.5g %.5g %.5g\n", r0[0], r0[1], r0[2], r0[3]);
            std::printf("  [unit] ratio got/ref  : %.4g %.4g %.4g %.4g\n",
                        gv[(size_t) ids[0] * FF + 0] / r0[0], gv[(size_t) ids[0] * FF + 1] / r0[1],
                        gv[(size_t) ids[0] * FF + 2] / r0[2], gv[(size_t) ids[0] * FF + 3] / r0[3]);
            for (int j = 0; j < 4; ++j) std::printf(" %.5g", gv[(size_t) ids[0] * FF + j]);
            std::printf("\n");
            cudaFree(dxh); cudaFree(dg);
        }
        if (tc) {
            // A1 / mpt: one entry covering T tokens.  The eight rows of the mma tile each carry a token,
            // so a single weight pass serves all of them - v100-skinny calls this MT and it is what makes
            // the prompt band affordable.  The reference is the same double-precision gate, per token.
            half* dxh8 = nullptr;
            ck(cudaMalloc(&dxh8, (size_t) T * N * 2), "xh8");
            strata::kernels::native_nvfp4_tc_quantize_activations(dxq, dxh8, N, T, nullptr);
            float* dg8 = nullptr;
            ck(cudaMalloc(&dg8, (size_t) T * FF * 4), "g8");
            ck(cudaMemset(dg8, 0, (size_t) T * FF * 4), "g8z");
            const int32_t start1[2] = {0, 1};
            const int32_t ng1 = 1;
            int32_t tok8[T], dst8[T];
            for (int k = 0; k < T; ++k) { tok8[k] = k; dst8[k] = k; }
            int32_t *ds1 = nullptr, *dt1 = nullptr, *dd1 = nullptr, *dn1 = nullptr;
            ck(cudaMalloc(&ds1, 8), "s8"); ck(cudaMemcpy(ds1, start1, 8, cudaMemcpyHostToDevice), "s8c");
            ck(cudaMalloc(&dn1, 4), "n8"); ck(cudaMemcpy(dn1, &ng1, 4, cudaMemcpyHostToDevice), "n8c");
            ck(cudaMalloc(&dt1, 4 * T), "t8"); ck(cudaMemcpy(dt1, tok8, 4 * T, cudaMemcpyHostToDevice), "t8c");
            ck(cudaMalloc(&dd1, 4 * T), "d8"); ck(cudaMemcpy(dd1, dst8, 4 * T, cudaMemcpyHostToDevice), "d8c");
            strata::kernels::native_nvfp4_tc_run(dptr, 0, (size_t) FF * (N / 64) * 36, L.tail_off, 0, dxh8, ds1, dn1,
                                                 dt1, dd1, dg8, N, FF, T, T, FF, sk_env(), 1, nullptr);
            ck(cudaDeviceSynchronize(), "mpt8 run");
            std::vector<float> g8((size_t) T * FF);
            ck(cudaMemcpy(g8.data(), dg8, g8.size() * 4, cudaMemcpyDeviceToHost), "mpt8 out");
            double num8 = 0, den8 = 0;
            for (int t = 0; t < T; ++t) {
                for (int64_t r = 0; r < FF; ++r) {
                    double g = 0;
                    for (int64_t c = 0; c < N; ++c) g += (double) wg[(size_t) r * N + c] * x[(size_t) t * N + c];
                    g *= tail[0];
                    const double d = (double) g8[(size_t) t * FF + r] - g;
                    num8 += d * d; den8 += g * g;
                }
            }
            std::printf("  [mpt8] gate rel=%.3f%%  une passe de poids pour %d tokens\n", 100 * std::sqrt(num8 / den8), T);
            cudaFree(dxh8); cudaFree(dg8); cudaFree(ds1); cudaFree(dt1); cudaFree(dd1); cudaFree(dn1);
        }
        k::native_expert_grouped(L, dptr, dstart, dng, ddst, dtok, 1, T, dxq, scr, dout, nullptr);
        ck(cudaDeviceSynchronize(), "run");
        std::vector<float> got((size_t) T * N);
        ck(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost), "out");
        for (void* p : {(void*) db, (void*) dx, dxq, (void*) dout, scr, (void*) dptr, (void*) dstart, (void*) dng,
                        (void*) ddst, (void*) dtok})
            cudaFree(p);
        double num = 0, den = 0;
        for (int e = 0; e < T; ++e) {
            const int t = toks[e], d = ids[e];
            for (int64_t r = 0; r < N; ++r) {
                const double diff = (double) got[(size_t) d * N + r] - ref[(size_t) t * N + r];
                num += diff * diff;
                den += ref[(size_t) t * N + r] * ref[(size_t) t * N + r];
            }
        }
        const double rel = std::sqrt(num / den);
        worst = std::fmax(worst, rel);
        if (std::getenv("TC_DUMP")) {
            std::printf("  got[0..5] (row dst0):");
            for (int j = 0; j < 6; ++j) std::printf(" %.6g", got[(size_t) ids[0] * N + j]);
            std::printf("\n  ref[0..5] (row tok0):");
            for (int j = 0; j < 6; ++j) std::printf(" %.6g", ref[(size_t) toks[0] * N + j]);
            std::printf("\n");
            double gm = 0, rm = 0;
            for (size_t i = 0; i < got.size(); ++i) { gm = std::fmax(gm, std::fabs(got[i])); rm = std::fmax(rm, std::fabs(ref[i])); }
            std::printf("  max|got| %.6g   max|ref| %.6g\n", gm, rm);
        }
        worst = std::fmax(worst, rel);
        std::printf("layer %2d expert %3d: s_gate %.3g s_up %.3g s_down %.3g -> expert output rel. error %.3f%%\n", layer,
                    e, tail[0], tail[1], tail[2], 100 * rel);
    }
    std::printf("RESULT: %s (worst %.3f%%)\n", worst < 0.03 ? "ok" : "TOO FAR", 100 * worst);
    return worst < 0.03 ? 0 : 1;
}
