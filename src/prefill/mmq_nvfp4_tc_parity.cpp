// src/prefill/mmq_nvfp4_parity.cpp - the prompt path's NVFP4 expert products (MMQ) against an exact reference.
//
//     STRATA_PREFILL_NVFP4=w4a8|w4a4 mmq_nvfp4_parity pack/experts.bin [rows ...]
//     STRATA_PREFILL_NVFP4=w4a8|w4a4 mmq_nvfp4_parity pack/experts.bin --group
//     STRATA_PREFILL_NVFP4=w4a8|w4a4 mmq_nvfp4_parity pack/experts.bin --layers [expert]
//     STRATA_PREFILL_NVFP4=w4a8|w4a4 mmq_nvfp4_parity pack/experts.bin --real moe_input.bin layer
//
// --group: the prompt path's launch shape - 20 experts of layer 0 with 0..60 rows each, one activation array in
// expert order, gate/up in two launches (experts 0-15, then 16-19 through the same absolute bounds, 16 in), and the
// second group's down from its own rows through relative bounds.
// --layers: one expert (default 7) of every one of the 48 layers, 64 rows - scales differ by layer.
// --real: a layer's MoE input from a prompt (STRATA_DUMP_MOE_INPUT) through its 12 most-routed experts, gate/up on
// the real rows and down on the hidden they produce; also an FP16-activation product (the fp16 path) and the rows'
// outlier ratio (max |x| / rms x).
//
// One real expert (layer 0, expert 0): gate/up [1280, 2560] and down [2560, 640], as the prompt path gathers them.
// Activations are random rows; the reference dequantizes the weights with ggml's own NVFP4 decode and sums in double.
// Reported per product: relative Frobenius error and the worst element relative to the row's largest output.
// 8-bit activations land near 0.5%; FP4 activations near 10% - the difference between the two modes.
#include "strata/prefill/moe_mmq.hpp"
#include "strata/kernels/native_nvfp4_tc.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include "ggml.h"

#include <cuda_runtime.h>
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <random>
#include <vector>

namespace mmq = strata::prefill::mmq;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

// one product: x [T, cols] times w [rows, cols]^T
float half_round(float v) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtps_ph(_mm_set_ss(v), 0))); }

int product(const uint8_t* w_host, int64_t rows, int64_t cols, int T, const char* what, std::mt19937& rng,
            const std::vector<float>* given = nullptr, double* rel_out = nullptr, double* rel16_out = nullptr,
            std::vector<double>* ref_out = nullptr) {
    const size_t wbytes = mmq::matrix_bytes(GGML_TYPE_NVFP4, rows, cols);
    std::vector<float> wf((size_t) rows * cols);
    ggml_get_type_traits(GGML_TYPE_NVFP4)->to_float(w_host, wf.data(), rows * cols);
    std::vector<float> x((size_t) T * cols);
    if (given) {
        x = *given;
    } else {
        std::normal_distribution<float> nd(0.f, 1.f);
        std::uniform_real_distribution<float> mag(0.1f, 10.f);
        for (int t = 0; t < T; ++t) {
            const float m = mag(rng);                                 // rows of different magnitude, like a residual
            for (int64_t k = 0; k < cols; ++k) x[(size_t) t * cols + k] = nd(rng) * m;
        }
    }
    std::vector<double> ref((size_t) T * rows);
    for (int t = 0; t < T; ++t)
        for (int64_t r = 0; r < rows; ++r) {
            double s = 0;
            const float* a = x.data() + (size_t) t * cols;
            const float* b = wf.data() + (size_t) r * cols;
            for (int64_t k = 0; k < cols; ++k) s += (double) a[k] * b[k];
            ref[(size_t) t * rows + r] = s;
        }

    uint8_t* dw = nullptr; float* dx = nullptr; void* dq = nullptr; float* dys = nullptr; float* dd = nullptr;
    int32_t* dids = nullptr; int32_t* dbounds = nullptr;
    ck(cudaMalloc(&dw, wbytes + 4096), "w");
    ck(cudaMemset(dw, 0, wbytes + 4096), "w");
    ck(cudaMemcpy(dw, w_host, wbytes, cudaMemcpyHostToDevice), "w");
    ck(cudaMalloc(&dx, x.size() * sizeof(float)), "x");
    ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "x");
    ck(cudaMalloc(&dq, mmq::q8_bytes(T, cols)), "xq");
    ck(cudaMalloc(&dys, T * sizeof(float)), "yscale");
    ck(cudaMalloc(&dd, (size_t) T * rows * sizeof(float)), "dst");
    // mul_mat_q reads ids[] up to its tile size, not up to total_rows: with T = 37 it reads ids[37..39].
    // Harmless in production (those rows are outside bounds and their output is dropped) but memcheck
    // reports it, so the oracle pads its own table and the sanitizer run can be read as a verdict on
    // the kernel under test rather than on the reference path.
    const int Tpad = (T + 7) / 8 * 8;
    ck(cudaMalloc(&dids, (size_t) Tpad * sizeof(int32_t)), "ids");
    ck(cudaMalloc(&dbounds, 2 * sizeof(int32_t)), "bounds");
    const int32_t bounds[2] = {0, T};
    ck(cudaMemcpy(dbounds, bounds, sizeof bounds, cudaMemcpyHostToDevice), "bounds");
    mmq::iota(dids, Tpad, nullptr);
    mmq::quantize(dx, nullptr, dq, GGML_TYPE_NVFP4, cols, cols, T, nullptr, dys);
    mmq::Context ctx;
    mmq::Product p;
    p.w = dw; p.type = GGML_TYPE_NVFP4; p.w_rows = rows; p.w_cols = cols; p.expert_bytes = wbytes; p.n = 1;
    p.xq = dq; p.bounds = dbounds; p.ids = dids; p.total_rows = T; p.max_rows = T; p.dst = dd; p.ld_dst = rows;
    p.y_scale = mmq::fp4_activations(GGML_TYPE_NVFP4) ? dys : nullptr;
    ctx.run(p, nullptr);
    ck(cudaDeviceSynchronize(), "run");
    std::vector<float> got((size_t) T * rows);
    ck(cudaMemcpy(got.data(), dd, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "dst");
    cudaFree(dw); cudaFree(dx); cudaFree(dq); cudaFree(dys); cudaFree(dd); cudaFree(dids); cudaFree(dbounds);

    double num = 0, den = 0, worst = 0;
    for (int t = 0; t < T; ++t) {
        double rmax = 0;
        for (int64_t r = 0; r < rows; ++r) rmax = std::fmax(rmax, std::fabs(ref[(size_t) t * rows + r]));
        for (int64_t r = 0; r < rows; ++r) {
            const double e = (double) got[(size_t) t * rows + r] - ref[(size_t) t * rows + r];
            num += e * e;
            den += ref[(size_t) t * rows + r] * ref[(size_t) t * rows + r];
            worst = std::fmax(worst, std::fabs(e) / (rmax > 0 ? rmax : 1));
        }
    }
    const double rel = std::sqrt(num / den);
    if (rel_out) *rel_out = rel;
    if (ref_out) *ref_out = ref;
    if (rel16_out) {                                                  // the fp16 path: activations rounded to FP16
        double n16 = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<float> xh(cols);
            for (int64_t k = 0; k < cols; ++k) xh[k] = half_round(x[(size_t) t * cols + k]);
            for (int64_t r = 0; r < rows; ++r) {
                double s = 0;
                for (int64_t k = 0; k < cols; ++k) s += (double) xh[k] * wf[(size_t) r * cols + k];
                const double e = s - ref[(size_t) t * rows + r];
                n16 += e * e;
            }
        }
        *rel16_out = std::sqrt(n16 / den);
        return rel > 0.2 ? 1 : 0;
    }
    std::printf("%-8s T %4d  [%lld x %lld]  rel. error %.4f%%  worst %.4f%% of the row max%s\n", what, T,
                (long long) rows, (long long) cols, 100 * rel, 100 * worst, rel > 0.05 ? "  <-- FP4-level or wrong" : "");
    return rel > 0.2 ? 1 : 0;
}

double dot_ref(const float* a, const float* b, int64_t n) {
    double s = 0;
    for (int64_t k = 0; k < n; ++k) s += (double) a[k] * b[k];
    return s;
}

struct Err {
    double num = 0, den = 0;
    void add(double got, double ref) { num += (got - ref) * (got - ref); den += ref * ref; }
    double rel() const { return den > 0 ? std::sqrt(num / den) : 0; }
};

int group(const char* path) {
    constexpr int64_t N = 2560, FF = 640;
    constexpr int E = 20;
    constexpr size_t STRIDE = 2764816;                                 // one layer-0 blob in experts.bin
    const size_t gub = mmq::matrix_bytes(GGML_TYPE_NVFP4, 2 * FF, N), db = mmq::matrix_bytes(GGML_TYPE_NVFP4, N, FF);
    std::vector<uint8_t> all((size_t) E * STRIDE);
    std::ifstream f(path, std::ios::binary);
    if (!f.read((char*) all.data(), (std::streamsize) all.size())) { std::fprintf(stderr, "cannot read %s\n", path); return 2; }
    std::vector<uint8_t> G((size_t) E * gub + 4096, 0), D((size_t) E * db + 4096, 0);
    for (int e = 0; e < E; ++e) {
        std::memcpy(G.data() + e * gub, all.data() + e * STRIDE, gub);
        std::memcpy(D.data() + e * db, all.data() + e * STRIDE + gub, db);
    }
    std::mt19937 rng(5);
    std::uniform_int_distribution<int> cntd(0, 60);
    std::vector<int32_t> bounds(E + 1, 0);
    int maxA = 0, maxB = 0;
    for (int e = 0; e < E; ++e) {
        const int c = (e % 7 == 3) ? 0 : cntd(rng);
        bounds[e + 1] = bounds[e] + c;
        if (e < 16) maxA = std::max(maxA, c); else maxB = std::max(maxB, c);
    }
    const int T = bounds[E];
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> mag(0.1f, 10.f);
    std::vector<float> x((size_t) T * N);
    for (int t = 0; t < T; ++t) { const float m = mag(rng); for (int64_t k = 0; k < N; ++k) x[(size_t) t * N + k] = nd(rng) * m; }
    // group B's down input: its own rows of FF values
    const int rB = bounds[16], nB = T - rB;
    std::vector<float> h((size_t) std::max(nB, 1) * FF);
    for (auto& v : h) v = nd(rng);
    std::vector<int32_t> relB(5);
    for (int i = 0; i <= 4; ++i) relB[i] = bounds[16 + i] - rB;

    uint8_t *dG, *dD; float *dx, *dh, *dgu, *ddn, *dys, *dhs; void *dxq, *dhq; int32_t *dids, *dbounds, *drel;
    ck(cudaMalloc(&dG, G.size()), "G"); ck(cudaMemcpy(dG, G.data(), G.size(), cudaMemcpyHostToDevice), "G");
    ck(cudaMalloc(&dD, D.size()), "D"); ck(cudaMemcpy(dD, D.data(), D.size(), cudaMemcpyHostToDevice), "D");
    ck(cudaMalloc(&dx, x.size() * 4), "x"); ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMalloc(&dh, h.size() * 4), "h"); ck(cudaMemcpy(dh, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "h");
    ck(cudaMalloc(&dgu, (size_t) T * 2 * FF * 4), "gu"); ck(cudaMemset(dgu, 0, (size_t) T * 2 * FF * 4), "gu");
    ck(cudaMalloc(&ddn, (size_t) std::max(nB, 1) * N * 4), "dn");
    ck(cudaMalloc(&dxq, mmq::q8_bytes(T, N)), "xq"); ck(cudaMalloc(&dhq, mmq::q8_bytes(std::max(nB, 1), FF)), "hq");
    ck(cudaMalloc(&dys, T * 4), "ys"); ck(cudaMalloc(&dhs, std::max(nB, 1) * 4), "hs");
    ck(cudaMalloc(&dids, T * 4), "ids"); ck(cudaMalloc(&dbounds, (E + 1) * 4), "b"); ck(cudaMalloc(&drel, 5 * 4), "rel");
    ck(cudaMemcpy(dbounds, bounds.data(), (E + 1) * 4, cudaMemcpyHostToDevice), "b");
    ck(cudaMemcpy(drel, relB.data(), 5 * 4, cudaMemcpyHostToDevice), "rel");
    mmq::iota(dids, T, nullptr);
    const bool fp4 = mmq::fp4_activations(GGML_TYPE_NVFP4);
    mmq::quantize(dx, nullptr, dxq, GGML_TYPE_NVFP4, N, N, T, nullptr, dys);
    mmq::Context ctx;
    for (int grp = 0; grp < 2; ++grp) {
        mmq::Product p;
        p.w = dG + (grp ? 16 * gub : 0); p.type = GGML_TYPE_NVFP4; p.w_rows = 2 * FF; p.w_cols = N; p.expert_bytes = gub;
        p.n = grp ? 4 : 16; p.xq = dxq; p.bounds = dbounds + (grp ? 16 : 0); p.ids = dids; p.total_rows = T;
        p.max_rows = grp ? maxB : maxA; p.dst = dgu; p.ld_dst = 2 * FF; p.y_scale = fp4 ? dys : nullptr;
        ctx.run(p, nullptr);
    }
    mmq::quantize(dh, nullptr, dhq, GGML_TYPE_NVFP4, FF, FF, nB, nullptr, dhs);
    {
        mmq::Product p;
        p.w = dD + 16 * db; p.type = GGML_TYPE_NVFP4; p.w_rows = N; p.w_cols = FF; p.expert_bytes = db; p.n = 4;
        p.xq = dhq; p.bounds = drel; p.ids = dids; p.total_rows = nB; p.max_rows = maxB; p.dst = ddn; p.ld_dst = N;
        p.y_scale = fp4 ? dhs : nullptr;
        ctx.run(p, nullptr);
    }
    ck(cudaDeviceSynchronize(), "run");
    std::vector<float> gu((size_t) T * 2 * FF), dn((size_t) std::max(nB, 1) * N);
    ck(cudaMemcpy(gu.data(), dgu, gu.size() * 4, cudaMemcpyDeviceToHost), "gu");
    ck(cudaMemcpy(dn.data(), ddn, dn.size() * 4, cudaMemcpyDeviceToHost), "dn");
    cudaFree(dG); cudaFree(dD); cudaFree(dx); cudaFree(dh); cudaFree(dgu); cudaFree(ddn); cudaFree(dxq); cudaFree(dhq);
    cudaFree(dys); cudaFree(dhs); cudaFree(dids); cudaFree(dbounds); cudaFree(drel);

    Err ea, eb, ed;
    std::vector<float> wf((size_t) 2 * FF * N), wd((size_t) N * FF);
    for (int e = 0; e < E; ++e) {
        ggml_get_type_traits(GGML_TYPE_NVFP4)->to_float(G.data() + e * gub, wf.data(), 2 * FF * N);
        for (int t = bounds[e]; t < bounds[e + 1]; ++t)
            for (int64_t r = 0; r < 2 * FF; ++r)
                (e < 16 ? ea : eb).add(gu[(size_t) t * 2 * FF + r], dot_ref(x.data() + (size_t) t * N, wf.data() + r * N, N));
        if (e >= 16) {
            ggml_get_type_traits(GGML_TYPE_NVFP4)->to_float(D.data() + e * db, wd.data(), N * FF);
            for (int t = bounds[e]; t < bounds[e + 1]; ++t)
                for (int64_t r = 0; r < N; ++r)
                    ed.add(dn[(size_t) (t - rB) * N + r], dot_ref(h.data() + (size_t) (t - rB) * FF, wd.data() + r * FF, FF));
        }
    }
    std::printf("group: %d rows over %d experts (max %d / %d per expert)\n", T, E, maxA, maxB);
    std::printf("  gate/up, experts 0-15 (bounds from 0)      rel. error %.4f%%\n", 100 * ea.rel());
    std::printf("  gate/up, experts 16-19 (bounds from 16)    rel. error %.4f%%\n", 100 * eb.rel());
    std::printf("  down, experts 16-19 (relative bounds)      rel. error %.4f%%\n", 100 * ed.rel());
    const double worst = std::max(ea.rel(), std::max(eb.rel(), ed.rel()));
    std::printf("RESULT: %s\n", worst > 0.2 ? "WRONG (error beyond 20%)" : "ok");
    return worst > 0.2 ? 1 : 0;
}

int layers(const char* path, int e) {
    constexpr int64_t N = 2560, FF = 640;
    constexpr size_t STRIDE = 2764816, LAYER = 512 * STRIDE;
    const size_t gub = mmq::matrix_bytes(GGML_TYPE_NVFP4, 2 * FF, N), db = mmq::matrix_bytes(GGML_TYPE_NVFP4, N, FF);
    std::vector<uint8_t> blob(gub + db);
    std::ifstream f(path, std::ios::binary);
    std::mt19937 rng(3);
    int bad = 0;
    for (int l = 0; l < 48; ++l) {
        f.seekg((std::streamoff) (l * LAYER + (size_t) e * STRIDE));
        if (!f.read((char*) blob.data(), (std::streamsize) blob.size())) { std::fprintf(stderr, "cannot read layer %d\n", l); return 2; }
        char name[32];
        std::snprintf(name, sizeof name, "L%02d gu", l);
        bad += product(blob.data(), 2 * FF, N, 64, name, rng);
        std::snprintf(name, sizeof name, "L%02d dn", l);
        bad += product(blob.data() + gub, N, FF, 64, name, rng);
    }
    std::printf("RESULT: %s\n", bad ? "WRONG (error beyond 20%)" : "ok");
    return bad ? 1 : 0;
}

int real(const char* experts_bin, const char* dump, int layer) {
    std::ifstream d(dump, std::ios::binary);
    int64_t hdr[3];
    if (!d.read((char*) hdr, sizeof hdr)) { std::fprintf(stderr, "cannot read %s\n", dump); return 2; }
    const int64_t T = hdr[0], N = hdr[1], K = hdr[2], FF = 640;
    std::vector<float> x((size_t) (T * N));
    std::vector<int32_t> ids((size_t) (T * K));
    d.read((char*) x.data(), (std::streamsize) (x.size() * 4));
    d.read((char*) ids.data(), (std::streamsize) (ids.size() * 4));
    // the rows' outlier ratio
    std::vector<double> ratio;
    for (int64_t t = 0; t < T; ++t) {
        double mx = 0, ss = 0;
        for (int64_t k = 0; k < N; ++k) { const double v = x[(size_t) (t * N + k)]; mx = std::fmax(mx, std::fabs(v)); ss += v * v; }
        ratio.push_back(mx / std::sqrt(ss / N + 1e-30));
    }
    std::sort(ratio.begin(), ratio.end());
    std::printf("layer %d: %lld tokens, max|x| / rms: median %.1f, p99 %.1f, max %.1f\n", layer, (long long) T,
                ratio[ratio.size() / 2], ratio[ratio.size() * 99 / 100], ratio.back());
    std::vector<int> cnt(512, 0);
    for (int32_t e : ids) if (e >= 0 && e < 512) ++cnt[e];
    std::vector<int> order(512);
    for (int i = 0; i < 512; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
    constexpr size_t STRIDE = 2764816, LAYER = 512 * STRIDE;
    const size_t gub = mmq::matrix_bytes(GGML_TYPE_NVFP4, 2 * FF, N);
    std::ifstream f(experts_bin, std::ios::binary);
    std::vector<uint8_t> blob(STRIDE);
    std::mt19937 rng(1);
    double s_gu = 0, s_gu16 = 0, s_dn = 0, s_dn16 = 0;
    int n = 0;
    std::printf("%6s %5s  %10s %10s  %10s %10s\n", "expert", "rows", "gu mmq", "gu fp16", "down mmq", "down fp16");
    for (int i = 0; i < 12; ++i) {
        const int e = order[i];
        f.seekg((std::streamoff) (layer * LAYER + (size_t) e * STRIDE));
        f.read((char*) blob.data(), (std::streamsize) blob.size());
        float tail[4];
        std::memcpy(tail, blob.data() + STRIDE - 16, sizeof tail);
        std::vector<float> xe;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t k = 0; k < K; ++k)
                if (ids[(size_t) (t * K + k)] == e) xe.insert(xe.end(), x.begin() + t * N, x.begin() + (t + 1) * N);
        const int Te = (int) (xe.size() / N);
        double gu = 0, gu16 = 0, dn = 0, dn16 = 0;
        std::vector<double> ref;
        product(blob.data(), 2 * FF, N, Te, "gu", rng, &xe, &gu, &gu16, &ref);
        std::vector<float> h((size_t) Te * FF);                      // the hidden the exact gate/up gives
        for (int t = 0; t < Te; ++t)
            for (int64_t r = 0; r < FF; ++r) {
                const double g = ref[(size_t) t * 2 * FF + r] * tail[0], u = ref[(size_t) t * 2 * FF + FF + r] * tail[1];
                h[(size_t) t * FF + r] = (float) (g / (1 + std::exp(-g)) * u);
            }
        product(blob.data() + gub, N, FF, Te, "down", rng, &h, &dn, &dn16);
        std::printf("%6d %5d  %9.3f%% %9.3f%%  %9.3f%% %9.3f%%\n", e, Te, 100 * gu, 100 * gu16, 100 * dn, 100 * dn16);
        s_gu += gu; s_gu16 += gu16; s_dn += dn; s_dn16 += dn16; ++n;
    }
    std::printf("%6s %5s  %9.3f%% %9.3f%%  %9.3f%% %9.3f%%\n", "mean", "", 100 * s_gu / n, 100 * s_gu16 / n,
                100 * s_dn / n, 100 * s_dn16 / n);
    return 0;
}


// --tc: the same rows through the tensor-core group path instead of MMQ.  `dump` = "-" generates the
// prompt path's shapes synthetically (no model load needed); a real STRATA_DUMP_MOE_INPUT file gives
// the real activations and routing.  Either way the buffers, the entries and the arguments are the
// ones prefill.cpp builds, so a fault here is a fault the prompt path would hit.
int tc(const char* experts_bin, const char* dump, int layer, int want) {
    const bool synth = (!dump || !*dump || std::string(dump) == "-");
    int64_t T = 512, N = 2560, K = 10;
    const int64_t FF = 640;
    std::vector<float> x;
    std::vector<int32_t> ids;
    if (synth) {
        std::mt19937 r(7);
        std::normal_distribution<float> nd(0.f, 1.f);
        const char* am_env = std::getenv("STRATA_TC_ACTMAG");
        const float am = am_env ? (float) std::atof(am_env) : 10.f;
        std::uniform_real_distribution<float> mag(0.1f, am);
        std::printf("[tc] activation magnitude up to %.1f\n", am);
        x.resize((size_t) (T * N));
        for (int64_t t = 0; t < T; ++t) {
            const float m = mag(r);
            for (int64_t k = 0; k < N; ++k) x[(size_t) (t * N + k)] = nd(r) * m;
        }
        ids.resize((size_t) (T * K));
        std::uniform_int_distribution<int> ex(0, 511);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = ex(r);
        std::printf("[tc] synthetic T=%lld K=%lld over 512 experts\n", (long long) T, (long long) K);
    } else {
        std::ifstream d(dump, std::ios::binary);
        int64_t hdr[3];
        if (!d.read((char*) hdr, sizeof hdr)) { std::fprintf(stderr, "cannot read %s\n", dump); return 2; }
        T = hdr[0]; N = hdr[1]; K = hdr[2];
        x.resize((size_t) (T * N));
        ids.resize((size_t) (T * K));
        d.read((char*) x.data(), (std::streamsize) (x.size() * 4));
        d.read((char*) ids.data(), (std::streamsize) (ids.size() * 4));
        std::printf("[tc] dump %s: T=%lld K=%lld\n", dump, (long long) T, (long long) K);
    }

    std::vector<int> cnt(512, 0);
    for (int32_t e : ids) if (e >= 0 && e < 512) ++cnt[e];
    std::vector<int> order(512);
    for (int i = 0; i < 512; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });

    constexpr size_t STRIDE = 2764816, LAYER = 512 * STRIDE;
    const strata::kernels::NativeExpertLayout L =
        strata::kernels::native_expert_layout(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, N, FF);
    std::printf("[tc] blob %zu (pack %zu), up_off %zu, down_off %zu, tail_off %zu\n",
                L.bytes, STRIDE, L.up_off, L.down_off, L.tail_off);
    if (L.bytes != STRIDE) { std::fprintf(stderr, "layout %zu != stride %zu\n", L.bytes, STRIDE); return 2; }
    const size_t gu_bytes = L.up_off, d_bytes = L.tail_off - L.down_off;

    const int nq = want;
    std::vector<int32_t> ebase, ecnt, etail, estart;
    std::vector<float> tails((size_t) nq * 4, 1.f);
    std::vector<std::vector<float>> xe(nq);
    std::vector<uint8_t> blob((size_t) nq * STRIDE);
    std::ifstream f(experts_bin, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", experts_bin); return 2; }
    for (int q = 0; q < nq; ++q) {
        const int e = order[q];
        f.seekg((std::streamoff) (layer * LAYER + (size_t) e * STRIDE));
        if (!f.read((char*) blob.data() + (size_t) q * STRIDE, (std::streamsize) STRIDE)) {
            std::fprintf(stderr, "short read expert %d\n", e); return 2;
        }
        float tl[4];
        std::memcpy(tl, blob.data() + (size_t) q * STRIDE + L.tail_off, sizeof tl);
        for (int c = 0; c < 4; ++c) tails[(size_t) q * 4 + c] = tl[c];
        for (int64_t t = 0; t < T; ++t)
            for (int64_t k = 0; k < K; ++k)
                if (ids[(size_t) (t * K + k)] == e)
                    xe[q].insert(xe[q].end(), x.begin() + (size_t) (t * N), x.begin() + (size_t) ((t + 1) * N));
    }
    // STRATA_TC_ROWS=<n>: force every expert to carry EXACTLY n routed rows, by cycling through the
    // rows the routing gave it.  The kernel splits an expert into one entry per 8 rows, so n = 9, 16,
    // 17, 37 exercise the second, third and fifth chunks - the paths a routing that put more than 8
    // tokens on one expert would take, and which nothing had tested.
    if (const char* rv = std::getenv("STRATA_TC_ROWS")) {
        const int want = std::atoi(rv);
        if (want > 0) {
            for (int q = 0; q < nq; ++q) {
                const size_t have = xe[q].size() / (size_t) N;
                if (have == 0) continue;
                std::vector<float> src = xe[q];
                xe[q].clear();
                for (int r = 0; r < want; ++r)
                    xe[q].insert(xe[q].end(), src.begin() + (size_t) (r % have) * N,
                                 src.begin() + (size_t) (r % have + 1) * N);
            }
            std::printf("[tc] STRATA_TC_ROWS=%d: chaque expert porte %d lignes\n", want, want);
        }
    }
    // STRATA_TC_GROUPED=1: one GROUP per expert, its 8-row tiles as entries inside it - what the
    // prefill now emits.  The default keeps one group per tile, the shape every earlier measurement
    // used, so the two run on identical data and their outputs can be compared.
    const char* gv = std::getenv("STRATA_TC_GROUPED");
    const bool grouped = gv != nullptr && gv[0] != 0 && gv[0] != 48;   // "0" is off
    size_t R = 0, rb0 = 0;
    int ngrp = 0;
    for (int q = 0; q < nq; ++q) {
        const int nt = (int) (xe[q].size() / (size_t) N);
        if (grouped) estart.push_back((int32_t) ebase.size());
        for (int o2 = 0; o2 < nt; o2 += 8) {
            ebase.push_back((int32_t) (rb0 + o2));
            ecnt.push_back(nt - o2 < 8 ? nt - o2 : 8);
            etail.push_back(q);
            if (!grouped) estart.push_back((int32_t) ebase.size() - 1);
        }
        ngrp += grouped ? 1 : (nt + 7) / 8;
        rb0 += (size_t) nt;
    }
    estart.push_back((int32_t) ebase.size());
    const int ne = (int32_t) ebase.size();
    R = rb0;
    std::printf("[tc] %d experts, %zu rows, %d entries\n", nq, R, ne);
    if (ne == 0) { std::printf("[tc] no rows routed to these experts\n"); return 0; }

    // The outlier goes into the rows the ORACLE also reads: product() is fed xe[0], so injecting into a
    // copy (xall) alone compared a clean reference against an outlier-carrying output and reported
    // thousands of percent that measured the injection, not the kernel.  xe[0][0] is the first value of
    // the first routed row of the first routed expert.
    if (const char* ov = std::getenv("STRATA_TC_OUTLIER")) {
        const float mag = (float) std::atof(ov);
        if (mag > 0.f && !xe.empty() && !xe[0].empty()) {
            xe[0][0] = mag;
            std::printf("[tc] outlier: xe[0][0] = %.6g (the oracle sees it too)\n", mag);
        }
    }
    std::vector<float> xall;
    for (int q = 0; q < nq; ++q) xall.insert(xall.end(), xe[q].begin(), xe[q].end());

    uint8_t* dblob = nullptr; float *dGU = nullptr, *dH = nullptr, *dDm = nullptr;
    half *dxh = nullptr, *dxm = nullptr; void* dxq = nullptr;
    unsigned long long *dpu = nullptr, *dpd = nullptr;
    int32_t *deb = nullptr, *dec = nullptr, *det = nullptr, *des = nullptr, *dne = nullptr;
    float* dtails = nullptr;
    ck(cudaMalloc(&dblob, blob.size()), "dblob");
    ck(cudaMemcpy(dblob, blob.data(), blob.size(), cudaMemcpyHostToDevice), "blob2d");
    std::vector<unsigned long long> pu((size_t) ngrp), pd((size_t) ngrp);
    { int i = 0;
      for (int q = 0; q < nq; ++q) {
          const int nt = (int) (xe[q].size() / (size_t) N);
          const int nsub = grouped ? 1 : (nt + 7) / 8;
          for (int o2 = 0; o2 < nsub * 8; o2 += 8) {
              pu[(size_t) i] = (unsigned long long) (dblob + (size_t) q * STRIDE);
              pd[(size_t) i] = (unsigned long long) (dblob + (size_t) q * STRIDE + L.down_off);
              ++i; } } }
    ck(cudaMalloc(&dpu, 8 * (size_t) ne), "pu"); ck(cudaMemcpy(dpu, pu.data(), 8 * (size_t) ne, cudaMemcpyHostToDevice), "pu2d");
    ck(cudaMalloc(&dpd, 8 * (size_t) ne), "pd"); ck(cudaMemcpy(dpd, pd.data(), 8 * (size_t) ne, cudaMemcpyHostToDevice), "pd2d");
    ck(cudaMalloc(&deb, 4 * (size_t) ne), "eb"); ck(cudaMemcpy(deb, ebase.data(), 4 * (size_t) ne, cudaMemcpyHostToDevice), "eb2d");
    ck(cudaMalloc(&dec, 4 * (size_t) ne), "ec"); ck(cudaMemcpy(dec, ecnt.data(), 4 * (size_t) ne, cudaMemcpyHostToDevice), "ec2d");
    ck(cudaMalloc(&det, 4 * (size_t) ne), "et"); ck(cudaMemcpy(det, etail.data(), 4 * (size_t) ne, cudaMemcpyHostToDevice), "et2d");
    ck(cudaMalloc(&des, 4 * (size_t) (ne + 1)), "es"); ck(cudaMemcpy(des, estart.data(), 4 * (size_t) (ne + 1), cudaMemcpyHostToDevice), "es2d");
    ck(cudaMalloc(&dne, 4), "ne"); { const int n = grouped ? ngrp : ne; ck(cudaMemcpy(dne, &n, 4, cudaMemcpyHostToDevice), "ne2d"); }
    ck(cudaMalloc(&dtails, 4 * (size_t) nq * 4), "tails");
    ck(cudaMemcpy(dtails, tails.data(), 4 * (size_t) nq * 4, cudaMemcpyHostToDevice), "t2d");
    ck(cudaMalloc(&dGU, (size_t) R * 1280 * 4), "GU");
    ck(cudaMalloc(&dH, (size_t) R * FF * 4), "H");
    ck(cudaMalloc(&dDm, (size_t) R * N * 4), "Dm");
    ck(cudaMalloc(&dxm, (size_t) R * FF * 2), "xmid");
    ck(cudaMalloc(&dxh, (size_t) R * N * 2), "xhalf");
    ck(cudaMalloc(&dxq, (size_t) R * N / 32 * 36 + 4096), "xq");
    float* drowscale = nullptr; float* dmidscale = nullptr;
    // the real prompt path carries activations past fp16's 65504; STRATA_TC_OUTLIER plants one so the
    // per-row power-of-two scaling is exercised here instead of only in a served request.
    ck(cudaMalloc((void**) &drowscale, (size_t) R * 4), "rsc");
    ck(cudaMalloc((void**) &dmidscale, (size_t) R * 4), "msc");
    {
        float* dxf = nullptr;
        ck(cudaMalloc(&dxf, xall.size() * 4), "dxf");
        ck(cudaMemcpy(dxf, xall.data(), xall.size() * 4, cudaMemcpyHostToDevice), "x2d");
        strata::kernels::quantize_q8_1_rows(dxf, (int64_t) R, N, dxq, nullptr);
        strata::kernels::native_nvfp4_tc_quantize_activations(dxq, dxh, (int64_t) N, (int) R, nullptr, drowscale);
        ck(cudaDeviceSynchronize(), "activations");
        {
            std::vector<half> chk((size_t) R * N);
            ck(cudaMemcpy(chk.data(), dxh, chk.size() * 2, cudaMemcpyDeviceToHost), "xh<-");
            size_t nbad = 0; float vmax = 0.f;
            for (half h2 : chk) { const float v = __half2float(h2);
                if (!std::isfinite(v)) ++nbad;
                else vmax = std::fmax(vmax, std::fabs(v)); }
            std::printf("[tc] x_half: %zu / %zu non-finite, max |x_half| = %.4g\n", nbad, chk.size(), vmax);
            // How much of the row q8_1 ITSELF discards: a value 1e7 sets the block scale to 78735, so every
            // ordinary value in the same 32-block quantizes to 0.  Reporting it separates the quantizer's
            // loss from anything the tensor-core path does.
            size_t nz = 0, tot = 0;
            for (size_t i = 0; i < xall.size(); ++i) {
                ++tot;
                if (xall[i] != 0.f && chk[i] == __float2half(0.f)) ++nz;
            }
            std::printf("[tc] q8_1 zeroed %zu / %zu of the non-zero inputs (the quantizer, not the mma)\n", nz, tot);
        }
        cudaFree(dxf);
    }

    const char* gg_env = std::getenv("STRATA_TC_GRID");
    const int gg = gg_env ? std::atoi(gg_env) : ngrp;
    // the K-reduction split: 8 was the setting everything was measured with, and the DRAM bench showed
    // the gate/up optimum is 1 (long k-run per warp, no split-k reduction) while the down's is 4.
    const char* skg_env = std::getenv("STRATA_TC_SPLITK_GU");
    const char* skd_env = std::getenv("STRATA_TC_SPLITK_D");
    const int sk_gu = skg_env ? std::atoi(skg_env) : 8;
    const int sk_d = skd_env ? std::atoi(skd_env) : 8;
    std::printf("[tc] grid_groups=%d (entries=%d, groups=%d)  splitk gu=%d down=%d\n", gg, ne, ngrp, sk_gu, sk_d);
    strata::kernels::native_nvfp4_tc_group_gu(dpu, 0, gu_bytes, L.tail_off, (const void*) dxh, des, dne,
                                              deb, dec, det, dtails, dGU, 1280, dH, (void*) dxm,
                                              N, FF, (int) R, 8, sk_gu, gg, 0, (int64_t) R, nullptr,
                                              drowscale, dmidscale);
    ck(cudaDeviceSynchronize(), "group_gu");
    strata::kernels::native_nvfp4_tc_run(dpd, 0, d_bytes, L.tail_off, 2, (const void*) dxm, des, dne,
                                         nullptr, nullptr, dDm, FF, N, (int) R, 8, N, sk_d, ngrp, nullptr,
                                         deb, dec, det, dtails, dmidscale);
    ck(cudaDeviceSynchronize(), "down");

    std::vector<float> GU((size_t) R * 1280), Dm((size_t) R * N);
    std::vector<half> xmid((size_t) R * FF);
    ck(cudaMemcpy(GU.data(), dGU, GU.size() * 4, cudaMemcpyDeviceToHost), "GU<-");
    ck(cudaMemcpy(Dm.data(), dDm, Dm.size() * 4, cudaMemcpyDeviceToHost), "Dm<-");
    ck(cudaMemcpy(xmid.data(), dxm, xmid.size() * 2, cudaMemcpyDeviceToHost), "xm<-");
    std::vector<float> rowscale((size_t) R, 1.f);
    ck(cudaMemcpy(rowscale.data(), drowscale, rowscale.size() * 4, cudaMemcpyDeviceToHost), "rsc<-");
    std::vector<float> midscale((size_t) R, 1.f);
    ck(cudaMemcpy(midscale.data(), dmidscale, midscale.size() * 4, cudaMemcpyDeviceToHost), "msc<-");
    { float mn = 1e30f, mx = -1e30f; for (float v : midscale) { mn = std::fmin(mn, v); mx = std::fmax(mx, v); }
      std::printf("[diag] mid_scale range %.6g .. %.6g  (first rows:", mn, mx);
      for (int i = 0; i < 6 && i < (int) R; ++i) std::printf(" %.4g", midscale[(size_t) i]);
      std::printf(")\n"); }

    // diagnostics: the tail the pack actually carries, and the first row's values both ways
    std::printf("[diag] tails q0 = {%.6g, %.6g, %.6g, %.6g}\n",
                tails[0], tails[1], tails[2], tails[3]);
    {
        std::mt19937 r0(1);
        const int Te0 = (int) (xe[0].size() / (size_t) N);
        std::printf("[diag] xe[0] rows=%d  R=%zu  ne=%d\n", Te0, R, ne);
        if (Te0 > 0) {
            std::vector<double> ref0;
            product(blob.data(), 2 * FF, N, Te0, "diag-gu", r0, &xe[0], nullptr, nullptr, &ref0);
            std::printf("[diag] row0 GU   :");
            for (int i = 0; i < 6; ++i) std::printf(" %10.5f", GU[(size_t) i]);
            std::printf("\n[diag] row0 ref*s:");
            for (int i = 0; i < 6; ++i) std::printf(" %10.5f", ref0[(size_t) i] * tails[i < FF ? 0 : 1]);
            std::printf("\n[diag] row0 ref  :");
            for (int i = 0; i < 6; ++i) std::printf(" %10.5f", ref0[(size_t) i]);
            std::printf("\n[diag] up offset GU   :");
            for (int i = FF; i < FF + 6; ++i) std::printf(" %10.5f", GU[(size_t) i]);
            std::printf("\n[diag] up offset ref*s:");
            for (int i = FF; i < FF + 6; ++i) std::printf(" %10.5f", ref0[(size_t) i] * tails[1]);
            std::printf("\n[diag] down row0 Dm  :");
            for (int i = 0; i < 6; ++i) std::printf(" %10.5f", Dm[(size_t) i]);
            std::printf("\n[diag] down s_down=%.6g  xmid[0..5]:", tails[2]);
            for (int i = 0; i < 6; ++i) std::printf(" %8.4f", __half2float(xmid[(size_t) i]));
            std::printf("\n[diag] GU rows 0/1 same col0: %.5f %.5f  (row1 base=%d)\n",
                        GU[0], GU[1280], ecnt.empty() ? -1 : ebase[0]);
        }
    }
    std::vector<half> xh_back((size_t) R * N);
    ck(cudaMemcpy(xh_back.data(), dxh, xh_back.size() * 2, cudaMemcpyDeviceToHost), "xh<-");
    {   // are the halves the kernel reads the ones we meant?  and is the row order right?
        double nq_tot = 0, nq_den = 0;
        for (size_t i = 0; i < xh_back.size(); ++i) {
            const double a = __half2float(xh_back[i]);
            const double b = (double) half_round(xall[i]);
            nq_tot += (a - b) * (a - b); nq_den += b * b;
        }
        std::printf("[diag] x_half vs fp16(x) : rel %.4f%%   sample x=%8.4f %8.4f %8.4f -> xh=%8.4f %8.4f %8.4f\n",
                    100 * std::sqrt(nq_tot / nq_den), xall[0], xall[1], xall[2],
                    __half2float(xh_back[0]), __half2float(xh_back[1]), __half2float(xh_back[2]));
        std::printf("[diag] entries: ne=%d  cnt=", ne);
        for (int i = 0; i < ne && i < 12; ++i) std::printf("%d ", ecnt[(size_t) i]);
        std::printf(" base=");
        for (int i = 0; i < ne && i < 12; ++i) std::printf("%d ", ebase[(size_t) i]);
        std::printf(" start=");
        for (int i = 0; i <= ne && i < 13; ++i) std::printf("%d ", estart[(size_t) i]);
        std::printf("\n");
    }
    {   // does the SWIGLU hidden overflow the fp16 the down kernel reads?
        size_t nbad = 0; size_t nbig = 0; float vmax = 0.f;
        for (half hv : xmid) {
            const float v = __half2float(hv);
            if (!std::isfinite(v)) ++nbad;
            else { vmax = std::fmax(vmax, std::fabs(v)); if (std::fabs(v) > 60000.f) ++nbig; }
        }
        size_t gnbad = 0; float gmax = 0.f;
        for (float gv : GU) { if (!std::isfinite(gv)) ++gnbad; else gmax = std::fmax(gmax, std::fabs(gv)); }
        std::printf("[ovf] x_mid: %zu/%zu non-finite, %zu near-max, max|v|=%.6g   GU: %zu non-finite, max=%.6g\n",
                    nbad, xmid.size(), nbig, vmax, gnbad, gmax);
    }
    std::mt19937 rng(1);
    double ng_tot = 0, ng_den = 0, nd_tot = 0, nd_den = 0;
    double ng_tot_eff = 0, ng_den_eff = 0;
    size_t rb = 0;
    for (int q = 0; q < nq; ++q) {
        const int Te = (int) (xe[q].size() / (size_t) N);
        if (Te == 0) continue;
        std::vector<double> ref;
        product(blob.data() + (size_t) q * STRIDE, 2 * FF, N, Te, "tc-gu", rng, &xe[q], nullptr, nullptr, &ref);
        const float sg = tails[(size_t) q * 4 + 0], su = tails[(size_t) q * 4 + 1];
        double q_tot = 0, q_den = 0;
        for (int t = 0; t < Te; ++t)
            for (int64_t r = 0; r < 2 * FF; ++r) {
                const double sc = (r < FF ? sg : su);
                const double got = GU[(rb + (size_t) t) * 1280 + (size_t) r];
                const double want = ref[(size_t) t * 2 * FF + (size_t) r] * sc;
                const double e = got - want;
                ng_tot += e * e; ng_den += want * want;
                q_tot += e * e; q_den += want * want;
            }
        std::printf("[per] expert q=%d rows=%d rel=%.4f%%  GU[0]=%.5f ref[0]*s=%.5f  GU[row1]=%.5f ref[row1]*s=%.5f\n",
                    q, Te, 100 * std::sqrt(q_tot / (q_den > 0 ? q_den : 1)),
                    GU[(rb) * 1280], ref[0] * sg,
                    Te > 1 ? GU[(rb + 1) * 1280] : 0.0, Te > 1 ? ref[(size_t) 2 * FF] * sg : 0.0);
        // What the tensor core ACTUALLY multiplied: x_half holds the row's q8_1 values divided by 2^e,
        // so fp16(x_half) * row_scale IS the activation the mma consumed.  xe[q] still carries every
        // value the q8_1 block discarded - a 1e7 outlier sets the block scale to 78740 and zeroes the
        // other 31 - so an oracle fed by xe[q] measures that quantizer loss, not this kernel.  Two
        // numbers, deliberately: the first says how much q8_1 throws away, the second says whether the
        // tensor-core path reproduces what remained.
        {
            std::vector<float> xe_eff;
            xe_eff.reserve(xe[q].size());
            for (int t = 0; t < Te; ++t) {
                const float rs = rowscale[rb + (size_t) t];
                for (int64_t j = 0; j < N; ++j)
                    xe_eff.push_back(__half2float(xh_back[(rb + (size_t) t) * N + (size_t) j]) * rs);
            }
            std::vector<double> ref_eff;
            product(blob.data() + (size_t) q * STRIDE, 2 * FF, N, Te, "tc-gu-eff", rng, &xe_eff, nullptr, nullptr, &ref_eff);
            double qe_tot = 0, qe_den = 0;
            for (int t = 0; t < Te; ++t)
                for (int64_t r2 = 0; r2 < 2 * FF; ++r2) {
                    const double sc2 = (r2 < FF ? sg : su);
                    const double got = GU[(rb + (size_t) t) * 1280 + (size_t) r2];
                    const double want = ref_eff[(size_t) t * 2 * FF + (size_t) r2] * sc2;
                    const double e = got - want;
                    qe_tot += e * e; qe_den += want * want;
                }
            ng_tot_eff += qe_tot; ng_den_eff += qe_den;
            std::printf("[per-eff] expert q=%d rel=%.4f%%  (oracle fed by x_half*row_scale)\n", q,
                        100 * std::sqrt(qe_tot / (qe_den > 0 ? qe_den : 1)));
        }
        std::vector<float> wf((size_t) N * FF);
        ggml_get_type_traits(GGML_TYPE_NVFP4)->to_float(blob.data() + (size_t) q * STRIDE + L.down_off,
                                                       wf.data(), (int64_t) N * FF);
        const double sd = tails[(size_t) q * 4 + 2];
        for (int t = 0; t < Te; ++t) {
            const half* a = xmid.data() + (rb + (size_t) t) * FF;
            for (int64_t r = 0; r < N; ++r) {
                double s2 = 0;
                const float* b = wf.data() + (size_t) r * FF;
                for (int64_t k = 0; k < FF; ++k) s2 += (double) __half2float(a[k]) * (double) b[k];
                // x_mid is the hidden DIVIDED by this row's power of two (so an activation past fp16's
                // 65504 fits); the kernel multiplies it back in its epilogue, so the oracle must too or
                // it compares against a value that is 2^e times too small.  Dm/oracle printed exactly
                // mid_scale when this was missing.
                const double want = s2 * sd * (double) midscale[rb + (size_t) t];
                if (q == 0 && t == 0 && r < 6)
                    std::printf("[diag-down] r=%lld  Dm=%.6g  oracle=%.6g  Dm/oracle=%.6g  msc=%.6g\n",
                                (long long) r, Dm[(rb + (size_t) t) * N + (size_t) r], want,
                                want != 0 ? Dm[(rb + (size_t) t) * N + (size_t) r] / want : 0.0, midscale[rb + (size_t) t]);
                const double e = Dm[(rb + (size_t) t) * N + (size_t) r] - want;
                nd_tot += e * e; nd_den += want * want;
            }
        }
        rb += (size_t) Te;
    }
    const double rg = std::sqrt(ng_tot / (ng_den > 0 ? ng_den : 1));
    const double rd = std::sqrt(nd_tot / (nd_den > 0 ? nd_den : 1));
    const double rg_eff = std::sqrt(ng_tot_eff / (ng_den_eff > 0 ? ng_den_eff : 1));
    std::printf("\n[tc] gate/up rel %.4f%%  (vs raw x: includes what q8_1 discarded)\n", 100 * rg);
    std::printf("[tc] gate/up rel %.4f%%  (vs x_half*row_scale: the kernel itself)\n", 100 * rg_eff);
    std::printf("[tc] down rel %.4f%%   (%zu rows, %d entries)\n", 100 * rd, R, ne);
    cudaFree(dblob); cudaFree(dGU); cudaFree(dH); cudaFree(dDm); cudaFree(dxm); cudaFree(dxh); cudaFree(dxq);
    cudaFree(dpu); cudaFree(dpd); cudaFree(deb); cudaFree(dec); cudaFree(det); cudaFree(des); cudaFree(dne);
    cudaFree(dtails);
    return (rg > 0.05 || rd > 0.05) ? 1 : 0;
}


// ---- bench: MMQ (w4a8 dp4a) against the tensor-core path, same experts, same rows ----
// The question this answers: on the SAME gathered weights and the SAME routed rows, which path
// delivers more weight bytes per second?  Every earlier number compared my kernel at mpt=1 against
// my kernel at mpt=8 - never dp4a against the tensor core.
//   bench_tc_vs_dp4a <pack/experts.bin> <E> <tokens_per_expert>
// tokens_per_expert=0 uses the PRODUCTION distribution measured on a real prompt (mostly 1, a few 2).
int bench(const char* experts_bin, int E, int per) {
    constexpr int64_t N = 2560, FF = 640;
    constexpr size_t STRIDE = 2764816;
    const size_t gub = mmq::matrix_bytes(GGML_TYPE_NVFP4, 2 * FF, N), db = mmq::matrix_bytes(GGML_TYPE_NVFP4, N, FF);

    // rows per expert: the real routing is extremely skewed - the measured prompt average was ~1.03 rows
    // per expert, so almost every entry owns ONE row.  That is the case that decides, because the mma
    // tile is always 8 rows high: a 1-row expert costs a full tile on the tensor core.
    std::vector<int32_t> cnt((size_t) E);
    for (int e = 0; e < E; ++e) cnt[(size_t) e] = per > 0 ? per : (e % 32 == 0 ? 2 : 1);
    std::vector<int32_t> bounds((size_t) E + 1, 0);
    for (int e = 0; e < E; ++e) bounds[(size_t) e + 1] = bounds[(size_t) e] + cnt[(size_t) e];
    const int T = bounds[(size_t) E];
    int maxr = 1; for (int e = 0; e < E; ++e) maxr = std::max(maxr, (int) cnt[(size_t) e]);
    std::printf("[bench] %d experts, %d rows total, max %d rows/expert\n", E, T, maxr);

    std::vector<uint8_t> all((size_t) E * STRIDE);
    std::ifstream f(experts_bin, std::ios::binary);
    if (!f.read((char*) all.data(), (std::streamsize) all.size())) { std::fprintf(stderr, "cannot read %s\n", experts_bin); return 2; }
    std::vector<uint8_t> G((size_t) E * gub + 4096, 0), D((size_t) E * db + 4096, 0);
    for (int e = 0; e < E; ++e) {
        std::memcpy(G.data() + (size_t) e * gub, all.data() + (size_t) e * STRIDE, gub);
        std::memcpy(D.data() + (size_t) e * db, all.data() + (size_t) e * STRIDE + gub, db);
    }

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> mag(0.1f, 10.f);
    std::vector<float> x((size_t) T * N);
    for (int t = 0; t < T; ++t) { const float m = mag(rng); for (int64_t k = 0; k < N; ++k) x[(size_t) t * N + k] = nd(rng) * m; }
    std::vector<float> h((size_t) T * FF);
    for (auto& v : h) v = nd(rng);

    uint8_t *dG, *dD, *dgu_g, *ddn_g; float *dx, *dh, *dgu, *ddn, *dys, *dhs, *dtails, *drowscale, *dmidscale;
    void *dxq, *dhq; int32_t *dids, *dbounds, *drel, *deb, *dec, *det, *des, *dne; unsigned long long *dpu, *dpd;
    half *dxh, *dxm;
    ck(cudaMalloc(&dG, G.size()), "G"); ck(cudaMemcpy(dG, G.data(), G.size(), cudaMemcpyHostToDevice), "G");
    ck(cudaMalloc(&dD, D.size()), "D"); ck(cudaMemcpy(dD, D.data(), D.size(), cudaMemcpyHostToDevice), "D");
    ck(cudaMalloc(&dx, (size_t) T * N * 4), "x"); ck(cudaMemcpy(dx, x.data(), (size_t) T * N * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMalloc(&dh, (size_t) T * FF * 4), "h"); ck(cudaMemcpy(dh, h.data(), (size_t) T * FF * 4, cudaMemcpyHostToDevice), "h");
    ck(cudaMalloc(&dgu, (size_t) T * 2 * FF * 4), "gu"); ck(cudaMalloc(&ddn, (size_t) T * N * 4), "dn");
    ck(cudaMalloc(&dxq, mmq::q8_bytes(T, N)), "xq"); ck(cudaMalloc(&dhq, mmq::q8_bytes(T, FF)), "hq");
    ck(cudaMalloc(&dys, (size_t) T * 4), "ys"); ck(cudaMalloc(&dhs, (size_t) T * 4), "hs");
    ck(cudaMalloc(&dids, (size_t) T * 4), "ids"); ck(cudaMalloc(&dbounds, (size_t) (E + 1) * 4), "b");
    ck(cudaMemcpy(dbounds, bounds.data(), (size_t) (E + 1) * 4, cudaMemcpyHostToDevice), "b");
    mmq::iota(dids, T, nullptr);
    mmq::quantize(dx, nullptr, dxq, GGML_TYPE_NVFP4, N, N, T, nullptr, dys);
    mmq::quantize(dh, nullptr, dhq, GGML_TYPE_NVFP4, FF, FF, T, nullptr, dhs);

    // the tensor-core side's own buffers, in the prefill's shapes
    ck(cudaMalloc(&dxh, (size_t) T * N * 2), "xh"); ck(cudaMalloc(&dxm, (size_t) T * FF * 2), "xm");
    ck(cudaMalloc(&drowscale, (size_t) T * 4), "rs"); ck(cudaMalloc(&dmidscale, (size_t) T * 4), "ms");
    ck(cudaMalloc(&deb, (size_t) E * 4), "eb"); ck(cudaMalloc(&dec, (size_t) E * 4), "ec"); ck(cudaMalloc(&det, (size_t) E * 4), "et");
    ck(cudaMalloc(&des, (size_t) (E + 1) * 4), "es"); ck(cudaMalloc(&dne, 4), "ne");
    ck(cudaMalloc(&dtails, (size_t) E * 16), "tl");
    ck(cudaMalloc(&dpu, (size_t) E * 8), "pu"); ck(cudaMalloc(&dpd, (size_t) E * 8), "pd");
    // one entry per expert here (the prefill makes one per 8 rows; with 1 row per expert the counts match)
    std::vector<int32_t> eb((size_t) E), ec((size_t) E), et((size_t) E), es_((size_t) E + 1, 0);
    std::vector<float> tl((size_t) E * 4);
    std::vector<unsigned long long> pu((size_t) E), pd((size_t) E);
    for (int e = 0; e < E; ++e) {
        eb[(size_t) e] = bounds[(size_t) e]; ec[(size_t) e] = cnt[(size_t) e]; et[(size_t) e] = e;
        es_[(size_t) e + 1] = e + 1;
        for (int c = 0; c < 4; ++c) tl[(size_t) e * 4 + c] = 1.f;
        pu[(size_t) e] = (unsigned long long) (dG + (size_t) e * gub);
        pd[(size_t) e] = (unsigned long long) (dD + (size_t) e * db);
    }
    { const int n = E; ck(cudaMemcpy(dne, &n, 4, cudaMemcpyHostToDevice), "ne"); }
    ck(cudaMemcpy(deb, eb.data(), (size_t) E * 4, cudaMemcpyHostToDevice), "eb");
    ck(cudaMemcpy(dec, ec.data(), (size_t) E * 4, cudaMemcpyHostToDevice), "ec");
    ck(cudaMemcpy(det, et.data(), (size_t) E * 4, cudaMemcpyHostToDevice), "et");
    ck(cudaMemcpy(des, es_.data(), (size_t) (E + 1) * 4, cudaMemcpyHostToDevice), "es");
    ck(cudaMemcpy(dtails, tl.data(), (size_t) E * 16, cudaMemcpyHostToDevice), "tl");
    ck(cudaMemcpy(dpu, pu.data(), (size_t) E * 8, cudaMemcpyHostToDevice), "pu");
    ck(cudaMemcpy(dpd, pd.data(), (size_t) E * 8, cudaMemcpyHostToDevice), "pd");

    // weight bytes one full pass must read: gate+up and down of every gathered expert, once
    const double wbytes = (double) E * (double) (gub + db);
    const double gu_bytes_only = (double) E * (double) gub, d_bytes_only = (double) E * (double) db;
    std::printf("[bench] gub=%.0f B  db=%.0f B  par expert : %.2f MiB\n", (double) gub, (double) db, (double) (gub + db) / 1048576.0);
    std::printf("[bench] gate/up : %.2f MiB   down : %.2f MiB   total : %.2f MiB\n",
                gu_bytes_only / 1048576.0, d_bytes_only / 1048576.0, wbytes / 1048576.0);

    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    const int IT = 30;
    auto timeit = [&](const char* name, double bytes, auto fn) {
        fn(); ck(cudaDeviceSynchronize(), "warm");
        cudaEventRecord(a); for (int i = 0; i < IT; ++i) fn(); cudaEventRecord(b);
        ck(cudaEventSynchronize(b), "sync");
        float ms = 0; cudaEventElapsedTime(&ms, a, b); ms /= IT;
        std::printf("  %-38s %8.3f ms   %7.1f GB/s\n", name, ms, ms > 0 ? bytes / (ms * 1e6) : 0.0);
        return ms;
    };

    std::printf("\n-- MMQ w4a8 (dp4a, the production prompt path) --\n");
    mmq::Context ctx;
    const bool fp4 = mmq::fp4_activations(GGML_TYPE_NVFP4);
    const double ms_mmq_gu = timeit("gate/up  (Product, n=experts)", gu_bytes_only, [&]{
        mmq::Product p;
        p.w = dG; p.type = GGML_TYPE_NVFP4; p.w_rows = 2 * FF; p.w_cols = N; p.expert_bytes = gub;
        p.n = E; p.xq = dxq; p.bounds = dbounds; p.ids = dids; p.total_rows = T;
        p.max_rows = maxr; p.dst = dgu; p.ld_dst = 2 * FF; p.y_scale = fp4 ? dys : nullptr;
        ctx.run(p, nullptr);
    });
    const double ms_mmq_d = timeit("down     (Product, n=experts)", d_bytes_only, [&]{
        mmq::Product p;
        p.w = dD; p.type = GGML_TYPE_NVFP4; p.w_rows = N; p.w_cols = FF; p.expert_bytes = db;
        p.n = E; p.xq = dhq; p.bounds = dbounds; p.ids = dids; p.total_rows = T;
        p.max_rows = maxr; p.dst = ddn; p.ld_dst = N; p.y_scale = fp4 ? dhs : nullptr;
        ctx.run(p, nullptr);
    });

    std::printf("\n-- tensor core (this branch) --\n");
    // SEPARE : le quantize des activations est une etape a part, pas une partie du produit.  Il est fait UNE
    // fois par couche dans le prefill (m.tc_xhalf_layer), donc le compter dans chaque groupe le surestime ;
    // et a 0.470 ms mesure au micro-benchmark il domine un produit de 0.619 ms.
    const double ms_tc_q = timeit("quantize x_half (q81_to_half)", 0.0, [&]{
        strata::kernels::native_nvfp4_tc_quantize_activations(dxq, dxh, N, T, nullptr, drowscale);
    });
    // DECOMPOSITION: le produit gate et le produit up sont deux lancements de native_nvfp4_tc_run, et
    // group_gu y ajoute le SwiGLU puis mid_quant.  Les mesurer separement dit lequel des quatre coutes.
    // splitk: how many warps split the K reduction of one 32-column tile.  The launch geometry and
    // the number of weight passes are unchanged; only the number of in-flight loads per SM moves.
    double ms_sk[3] = {0, 0, 0};
    const int sks[3] = {1, 4, 8};
    for (int si = 0; si < 3; ++si) {
        const int sk = sks[si];
        char nm[64]; std::snprintf(nm, sizeof nm, "  gate splitk=%d", sk);
        ms_sk[si] = timeit(nm, gu_bytes_only / 2, [&]{
            strata::kernels::native_nvfp4_tc_run(dpu, 0, gub / 2, 0, 0, (const void*) dxh, des, dne, nullptr, nullptr,
                                                 dgu, N, FF, T, 8, 2 * FF, sk, E, nullptr, deb, dec, det, dtails, drowscale);
        });
    }
    const double ms_tc_gate = timeit("  produit gate seul (splitk 8)", gu_bytes_only / 2, [&]{
        strata::kernels::native_nvfp4_tc_run(dpu, 0, gub / 2, 0, 0, (const void*) dxh, des, dne, nullptr, nullptr,
                                             dgu, N, FF, T, 8, 2 * FF, 8, E, nullptr, deb, dec, det, dtails, drowscale);
    });
    const double ms_tc_up = timeit("  produit up seul", gu_bytes_only / 2, [&]{
        strata::kernels::native_nvfp4_tc_run(dpu, gub / 2, gub / 2, 0, 1, (const void*) dxh, des, dne, nullptr, nullptr,
                                             dgu + FF, N, FF, T, 8, 2 * FF, 8, E, nullptr, deb, dec, det, dtails, drowscale);
    });
    const double ms_tc_gu_only = timeit("gate/up+swiglu (group_gu seul)", gu_bytes_only, [&]{
        strata::kernels::native_nvfp4_tc_group_gu(dpu, 0, gub / 2, 0, (const void*) dxh, des, dne, deb, dec, det, dtails,
                                                  dgu, 2 * FF, dh, (void*) dxm, N, FF, T, 8, 8, E, 0, T, nullptr,
                                                  drowscale, dmidscale);
    });
    const double ms_tc_gu = ms_tc_q + ms_tc_gu_only;
    std::printf("  -> quantize %.3f ms\n", ms_tc_q);
    std::printf("  -> gate seul %.3f ms + up seul %.3f ms = %.3f ms de produit  (group_gu total %.3f ms)\n",
                ms_tc_gate, ms_tc_up, ms_tc_gate + ms_tc_up, ms_tc_gu_only);
    std::printf("  -> donc swiglu + mid_quant + 2 lancements = %.3f ms\n", ms_tc_gu_only - (ms_tc_gate + ms_tc_up));
    double ms_d_sk[3] = {0, 0, 0};
    for (int si = 0; si < 3; ++si) {
        const int sk = sks[si];
        char nm[64]; std::snprintf(nm, sizeof nm, "  down splitk=%d", sk);
        ms_d_sk[si] = timeit(nm, d_bytes_only, [&]{
            strata::kernels::native_nvfp4_tc_run(dpd, 0, db, 0, 2, (const void*) dxm, des, dne, nullptr, nullptr,
                                                 ddn, FF, N, T, 8, N, sk, E, nullptr, deb, dec, det, dtails, dmidscale);
        });
    }
    const double ms_tc_d = timeit("down     (tc run, splitk 8)", d_bytes_only, [&]{
        strata::kernels::native_nvfp4_tc_run(dpd, 0, db, 0, 2, (const void*) dxm, des, dne, nullptr, nullptr,
                                             ddn, FF, N, T, 8, N, 8, E, nullptr, deb, dec, det, dtails, dmidscale);
    });
    // the combination that matters: splitk=1 on both projections
    std::printf("\n  COMBINAISON splitk=1 : gate %.3f + up %.3f + down %.3f = %.3f ms\n",
                ms_sk[0], ms_sk[0], ms_d_sk[0], 2 * ms_sk[0] + ms_d_sk[0]);
    std::printf("  COMBINAISON splitk=8 : gate %.3f + up %.3f + down %.3f = %.3f ms\n",
                ms_sk[2], ms_sk[2], ms_d_sk[2], 2 * ms_sk[2] + ms_d_sk[2]);
    std::printf("  MMQ equivalent      : %.3f ms\n", ms_mmq_gu + ms_mmq_d);

    std::printf("\n-- verdict (same weights, same rows) --\n");
    const double m_gu = ms_mmq_gu, t_gu = ms_tc_gu, m_d = ms_mmq_d, t_d = ms_tc_d;
    std::printf("  gate/up : MMQ %.3f ms   TC %.3f ms   TC/MMQ speed = %.2fx\n", m_gu, t_gu, t_gu > 0 ? m_gu / t_gu : 0.0);
    std::printf("  down    : MMQ %.3f ms   TC %.3f ms   TC/MMQ speed = %.2fx\n", m_d, t_d, t_d > 0 ? m_d / t_d : 0.0);
    std::printf("  total   : MMQ %.3f ms   TC %.3f ms   TC/MMQ speed = %.2fx\n", m_gu + m_d, t_gu + t_d,
                (t_gu + t_d) > 0 ? (m_gu + m_d) / (t_gu + t_d) : 0.0);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: mmq_nvfp4_parity pack/experts.bin [rows ...]\n"); return 2; }
    constexpr int64_t N = 2560, FF = 640;
    const size_t gu_bytes = mmq::matrix_bytes(GGML_TYPE_NVFP4, 2 * FF, N), d_bytes = mmq::matrix_bytes(GGML_TYPE_NVFP4, N, FF);
    std::vector<uint8_t> blob(gu_bytes + d_bytes);
    std::ifstream f(argv[1], std::ios::binary);
    if (!f.read((char*) blob.data(), (std::streamsize) blob.size())) { std::fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }
    if (argc >= 3 && std::string(argv[2]) == "--group") return group(argv[1]);
    if (argc >= 3 && std::string(argv[2]) == "--bench") return bench(argv[1], argc >= 4 ? std::atoi(argv[3]) : 64, argc >= 5 ? std::atoi(argv[4]) : 0);
    if (argc >= 5 && std::string(argv[2]) == "--real") return real(argv[1], argv[3], std::atoi(argv[4]));
    if (argc >= 4 && std::string(argv[2]) == "--tc") return tc(argv[1], argv[3], argc >= 5 ? std::atoi(argv[4]) : 0, argc >= 6 ? std::atoi(argv[5]) : 2);
    if (argc >= 3 && std::string(argv[2]) == "--layers") return layers(argv[1], argc >= 4 ? std::atoi(argv[3]) : 7);
    const char* mode = std::getenv("STRATA_PREFILL_NVFP4");
    std::printf("mode %s, FP4 activations: %s\n", mode ? mode : "default", mmq::fp4_activations(GGML_TYPE_NVFP4) ? "yes" : "no");
    std::vector<int> Ts;
    for (int i = 2; i < argc; ++i) Ts.push_back(std::atoi(argv[i]));
    if (Ts.empty()) Ts = {1, 7, 37, 128, 300};
    std::mt19937 rng(11);
    int bad = 0;
    for (int T : Ts) {
        bad += product(blob.data(), 2 * FF, N, T, "gate/up", rng);
        bad += product(blob.data() + gu_bytes, N, FF, T, "down", rng);
    }
    std::printf("RESULT: %s\n", bad ? "WRONG (error beyond 20%)" : "ok");
    return bad ? 1 : 0;
}
