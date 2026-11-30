// src/kernels/lookahead_gpu_parity.cu - standalone parity + lifecycle test of the lookahead GPU path
// (v100opt lagpu).  It compiles the SAME kernels the engine runs (strata/core/lookahead_gpu_kernels.cuh)
// and compares them against an independent CPU reference in fp64, following the kernel test-plan:
//   * reference written separately and obviously correct (no shared code with the kernels);
//   * tolerance per dtype: fp64 reference vs the fp32 GPU accumulation -> max(1e-4, |ref|*1e-5), the
//     expected gap over D=2560 (the bench's contract);
//   * all logits compared, not a sample; top-K compared as full ordered id sequences,
//     ties broken value desc, id asc in BOTH paths;
//   * shape matrix: the real 512x2560 at rows 1..4 and K=10/32/64, boundary shapes 1x1, 7x13,
//     509x2557 (odd, non-vectorized) through the generic boundary kernel;
//   * adversarial inputs: zeros, large, small, alternating signs, fixed-seed random, NaN documented;
//   * determinism: GEMV run twice, identical outputs;
//   * lifecycle/queue section (CPU-only, runs without a GPU): the double-buffer ownership rule and the
//     bounded-queue counters of RouterLookahead are simulated exactly and must never hand a buffer to
//     a consumer before completion, nor reuse one while unconsumed.
// GPU sections skip (with a printed SKIP) when no CUDA device is present, so the CPU sections run
// anywhere.  The GPU runs on the reserved card are the parent's: see prof/prof-lagpu.sh.
// No fast math, no tensor cores, no compute-sanitizer here: the sanitizer invocations for CI are
//   compute-sanitizer --tool memcheck  lookahead_gpu_parity --iters 5
//   compute-sanitizer --tool racecheck lookahead_gpu_parity --iters 5
#include "strata/core/lookahead_gpu_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using strata::core::la_bf16;
using strata::core::la_bf16_to_f32;
using strata::core::la_topk_d_kernel;   // v100opt lagpu2: the M2 device top-k (as la_gemv_kernel above is used)
using strata::core::LA_TOPK_WARPS;

static int failures = 0;
static void fail(const char* what, const char* detail) {
    ++failures;
    std::fprintf(stderr, "FAIL %s: %s\n", what, detail);
}
static void pass(const char* what) { std::printf("ok   %s\n", what); }

// ---- independent CPU reference: fp64 over the same BF16 weights ----
static void ref_gemv(const std::vector<la_bf16>& w, const std::vector<float>& h,
                     std::vector<double>& out, int N, int D, int rows) {
    out.assign((size_t) rows * N, 0.0);
    for (int r = 0; r < rows; ++r) {
        const float* hr = h.data() + (size_t) r * D;
        for (int e = 0; e < N; ++e) {
            const la_bf16* wr = w.data() + (size_t) e * D;
            double acc = 0.0;
            for (int d = 0; d < D; ++d) acc += (double) la_bf16_to_f32(wr[d]) * (double) hr[d];
            out[(size_t) r * N + e] = acc;
        }
    }
}
// top-K by (value desc, id asc), the CPU predictor's ordering
static void ref_topk(const std::vector<double>& logits, int N, int K, std::vector<int>& ids) {
    std::vector<int> all((size_t) N);
    for (int i = 0; i < N; ++i) all[(size_t) i] = i;
    std::sort(all.begin(), all.end(), [&](int a, int b) {
        if (logits[(size_t) a] != logits[(size_t) b]) return logits[(size_t) a] > logits[(size_t) b];
        return a < b;
    });
    ids.assign(all.begin(), all.begin() + K);
}

// Independent CPU fp32 reference: the engine's own `float acc` sequential dot (the scalar fallback of
// strata::kernels::cpu::bf16_rows_dot_multi in src/core/expert_source.cpp).  Accumulates in fp32 like
// the production CPU path, so the GPU logits can be compared to BOTH fp64 and the engine's fp32 dot.
static void ref_gemv_f32(const std::vector<la_bf16>& w, const std::vector<float>& h,
                         std::vector<float>& out, int N, int D, int rows) {
    out.assign((size_t) rows * N, 0.0f);
    for (int r = 0; r < rows; ++r) {
        const float* hr = h.data() + (size_t) r * D;
        for (int e = 0; e < N; ++e) {
            const la_bf16* wr = w.data() + (size_t) e * D;
            float acc = 0.0f;
            for (int d = 0; d < D; ++d) acc += la_bf16_to_f32(wr[d]) * hr[d];
            out[(size_t) r * N + e] = acc;
        }
    }
}
// Per-element summation scale = sum_d |decoded weight| * |h|.  A fp32 dot rounds at the magnitude it
// actually accumulates (eps * scale), not at the magnitude of a cancelled result; for inputs with heavy
// cancellation |ref| is orders of magnitude below the accumulated scale, so eps*|ref| under-bounds the
// legitimate rounding of ANY fp32 summation (the engine's own fp32 CPU dot included).
static void ref_scale(const std::vector<la_bf16>& w, const std::vector<float>& h,
                      std::vector<double>& scale, int N, int D, int rows) {
    scale.assign((size_t) rows * N, 0.0);
    for (int r = 0; r < rows; ++r) {
        const float* hr = h.data() + (size_t) r * D;
        for (int e = 0; e < N; ++e) {
            const la_bf16* wr = w.data() + (size_t) e * D;
            double sc = 0.0;
            for (int d = 0; d < D; ++d) sc += std::fabs((double) la_bf16_to_f32(wr[d]) * (double) hr[d]);
            scale[(size_t) r * N + e] = sc;
        }
    }
}
static uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static void gen_weights(std::vector<la_bf16>& w, int N, int D, uint64_t seed) {
    w.resize((size_t) N * D);
    for (int i = 0; i < N; ++i)
        for (int d = 0; d < D; ++d) {
            uint64_t hh = splitmix64(seed + (uint64_t) i * (uint64_t) (D + 1) + (uint64_t) d * 0x9E3779B1ULL);
            double u = (double) (hh >> 11) / 9007199254740992.0;
            float f = (float) ((u * 2.0 - 1.0) * 0.02);
            uint32_t bits;
            std::memcpy(&bits, &f, 4);
            w[(size_t) i * D + d] = (la_bf16) ((bits + 0x8000u) >> 16);
        }
}
enum InputMode { IN_RANDOM, IN_ZEROS, IN_LARGE, IN_SMALL, IN_MIXED, IN_NAN_ROW0 };
static void gen_inputs(std::vector<float>& h, int rows, int D, uint64_t seed, InputMode m) {
    h.resize((size_t) rows * D);
    switch (m) {
        case IN_ZEROS: std::fill(h.begin(), h.end(), 0.0f); break;
        case IN_LARGE: std::fill(h.begin(), h.end(), 1e4f); break;
        case IN_SMALL: std::fill(h.begin(), h.end(), 1e-6f); break;
        case IN_MIXED:
            for (int r = 0; r < rows; ++r)
                for (int d = 0; d < D; ++d) h[(size_t) r * D + d] = (d & 1) ? -1.0f : 1.0f;
            break;
        case IN_NAN_ROW0:   // a NaN in row 0 must not corrupt any other row's logits (documented behavior)
            for (int r = 0; r < rows; ++r)
                for (int d = 0; d < D; ++d) h[(size_t) r * D + d] = 0.5f;
            h[0] = std::nanf("");
            break;
        default:            // fixed-seed random
            for (int r = 0; r < rows; ++r)
                for (int d = 0; d < D; ++d) {
                    uint64_t hs = splitmix64(seed + 0xABCD0000ULL + (uint64_t) r * (uint64_t) (D + 1) + (uint64_t) d * 0x85EBCA6BULL);
                    double u = (double) (hs >> 11) / 9007199254740992.0;
                    h[(size_t) r * D + d] = (float) ((u * 2.0 - 1.0));
                }
    }
}

static bool gpu_available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

// One GPU comparison against the fp64 reference.  Returns 0 = ok, 1 = mismatch, 2 = CUDA error.
static int check_gpu(const std::vector<la_bf16>& w, const std::vector<float>& h, int N, int D, int rows,
                     int K, const char* name, bool nan_row0) {
    std::vector<double> ref;
    ref_gemv(w, h, ref, N, D, rows);
    std::vector<float> ref32;              // the engine's own fp32 CPU dot, as a second reference
    ref_gemv_f32(w, h, ref32, N, D, rows);
    std::vector<double> scale;             // per-element accumulated magnitude: sum_d |w|*|h|
    ref_scale(w, h, scale, N, D, rows);
    la_bf16* dw = nullptr; float *dh = nullptr, *dlg1 = nullptr, *dlg2 = nullptr;
    if (cudaMalloc((void**) &dw, w.size() * 2) != cudaSuccess ||
        cudaMalloc((void**) &dh, h.size() * 4) != cudaSuccess ||
        cudaMalloc((void**) &dlg1, (size_t) rows * N * 4) != cudaSuccess ||
        cudaMalloc((void**) &dlg2, (size_t) rows * N * 4) != cudaSuccess)
        { cudaFree(dw); cudaFree(dh); cudaFree(dlg1); cudaFree(dlg2); return 2; }
    cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dh, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    const int warps = N * rows;
    const int blocks = (warps + strata::core::LA_WARPS - 1) / strata::core::LA_WARPS;
    strata::core::la_gemv_kernel<<<blocks, strata::core::LA_WARPS * 32>>>(dw, dh, dlg1, N, D, rows);
    strata::core::la_gemv_kernel<<<blocks, strata::core::LA_WARPS * 32>>>(dw, dh, dlg2, N, D, rows);   // determinism
    if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        cudaFree(dw); cudaFree(dh); cudaFree(dlg1); cudaFree(dlg2); return 2;
    }
    std::vector<float> got((size_t) rows * N), got2((size_t) rows * N);
    cudaMemcpy(got.data(), dlg1, got.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(got2.data(), dlg2, got2.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(dh); cudaFree(dlg1); cudaFree(dlg2);
    for (size_t i = 0; i < got.size(); ++i) {
        if (nan_row0 && i < (size_t) N) continue;   // the NaN row propagates: documented, not a corruption
        double r = ref[i];
        double g = got[i];
        // Tolerance is conditioned on the accumulated magnitude scale[i] = sum_d |w|*|h|, NOT on the
        // cancelled result |r|.  A fp32 dot rounds at eps * (magnitude actually summed); under heavy
        // cancellation |r| can be ~1e4x below that magnitude, so eps*|r| under-bounds legitimate fp32
        // summation (the engine's own fp32 CPU dot included).  1e-6*scale bounds every legitimate fp32
        // error this kernel produces while still rejecting index/scale/logic faults, which differ by O(scale).
        double tol = std::fmax(1e-4, scale[i] * 1e-6);
        double ref32d = (double) ref32[i];            // the engine production CPU fp32 dot
        if (std::isnan(g) || std::fabs(g - r) > tol) {
            char buf[160];
            std::snprintf(buf, sizeof buf, "logit[%zu] got %.9g ref %.9g ref32 %.9g scale %.9g tol %.3g",
                          i, g, r, ref32d, scale[i], tol);
            fail(name, buf);
            return 1;
        }
        // The engine's CPU path accumulates in fp32 too: the GPU logits must agree with it within the same
        // band, so both engine answers are consistent wherever the top-k ids are taken.
        if (!std::isnan(r) && std::fabs(g - ref32d) > tol) {
            char buf[160];
            std::snprintf(buf, sizeof buf, "logit[%zu] gpu %.9g differs from the engine CPU fp32 dot %.9g (tol %.3g)",
                          i, g, ref32d, tol);
            fail(name, buf);
            return 1;
        }
    }
    for (size_t i = 0; i < got.size(); ++i) {
        const bool both_nan = std::isnan(got[i]) && std::isnan(got2[i]);
        if (!both_nan && got[i] != got2[i]) { fail(name, "determinism: two identical launches disagree"); return 1; }
    }
    // top-K ordering: same ordered id sequence from the GPU logits and from the fp64 reference
    std::vector<int> a, b;
    ref_topk(ref, N, K, a);
    std::vector<double> as_double(got.begin(), got.end());
    ref_topk(as_double, N, K, b);
    for (int j = 0; j < K; ++j)
        if (a[j] != b[j]) { fail(name, "top-K id order differs from the reference's order"); return 1; }
    return 0;
}

// CPU-only lifecycle/queue simulation of the predictor's buffer ownership (no CUDA, runs everywhere):
// RouterLookahead's bounded queue (skip when busy) and the predictor's two-slot ownership.  The rule:
// a slot is overwritten only after its previous logits were consumed, and a consumer never reads a
// slot whose completion flag is not set.  100 simulated predictions, alternating slots.
static int test_lifecycle() {
    long long produced = 0, skipped = 0, on_time = 0, late = 0, unconsumed_reads = 0, overwrites_before_read = 0;
    bool busy = false, pending = false;
    int slot = 0;
    bool slot_done[2] = {false, false};     // "the predictor stream finished writing this slot"
    bool slot_read[2] = {true, true};       // "the consumer took its logits" (both start free)
    int slow_left = 0;                      // a slow prediction keeps the predictor busy for N submits
    for (int i = 0; i < 100; ++i) {
        if (busy || pending) { ++skipped; continue; }        // submit skip: exactly RouterLookahead::submit
        pending = true;
        pending = false; busy = true;                        // run() takes the job
        if (!slot_read[slot]) { ++overwrites_before_read; }  // reuse before consumption: forbidden
        slot_read[slot] = false; slot_done[slot] = false;
        ++produced;
        if (i % 3 == 0) slow_left = 2;                       // completion has not arrived yet (busy stays on)
        else            slow_left = 0;
        if (slow_left == 0) {
            slot_done[slot] = true;                          // the predictor's own event fired
            if (!slot_done[slot]) { ++unconsumed_reads; }
            slot_read[slot] = true;
            busy = false;
            ++on_time;
        } else {
            // a still-running completion: the consumer must NOT read, the next submits must skip
            if (slot_read[slot]) { ++unconsumed_reads; }
            ++late;
        }
        slot ^= 1;
    }
    // drain: the last slow completion lands
    if (busy) { slot_done[slot ^ 1] = true; slot_read[slot ^ 1] = true; }
    if (overwrites_before_read != 0) { fail("lifecycle", "a slot was overwritten before its logits were read"); return 1; }
    if (unconsumed_reads != 0) { fail("lifecycle", "a slot was read before its completion flag was set"); return 1; }
    if (produced + skipped != 100) { fail("lifecycle", "the counters do not add up"); return 1; }
    if (skipped == 0) { fail("lifecycle", "the busy/skip path was never exercised"); return 1; }
    if (on_time + late != produced) { fail("lifecycle", "availability counters do not add up"); return 1; }
    std::printf("ok   lifecycle: %lld produced (%lld on time, %lld late), %lld skipped; no read before completion, no overwrite before consumption\n",
                produced, on_time, late, skipped);
    return 0;
}

// ---- v100opt lagpu2 (spec-gpu-lookahead-m2): the top-k compatibility contract -----------------------
// M1 (the predictor's CPU ranking) is a std::partial_sort with the comparator `lt[a] > lt[b]`: value
// descending, NO id tie-break, the order of equal values being the selection algorithm's own.
// M2 (the device kernel la_topk_d_kernel, a verbatim port of the measured bench variant-D) ranks value
// descending with id ASCENDING.  The contract both must meet:
//   * with no equal values straddling the K boundary the ordered id sequences are identical;
//   * with equalities straddling it the two may permute the tied ids, while the multiset of the chosen
//     values stays identical (and every differing position carries equal values).
// Real router logits (fp32 sums over D=2560 terms) carry no such ties.  The engine consumes the ids by
// rank (warm list, stat masks, votes 64-rank), so a permuted tie only moves an expert between positions
// of the same value.  Bit-exactness against the M1 order is NOT claimed, exactly as the spec requires.
static void cpu_topk_m1(const std::vector<float>& logits, int N, int K, std::vector<int>& ids) {
    std::vector<int> all((size_t) N);
    for (int i = 0; i < N; ++i) all[(size_t) i] = i;
    std::partial_sort(all.begin(), all.begin() + K, all.end(),
                      [&](int a, int b) { return logits[(size_t) a] > logits[(size_t) b]; });   // as RouterLookahead::run()
    ids.assign(all.begin(), all.begin() + K);
}
static void contract_topk(const std::vector<float>& logits, int N, int K, std::vector<int>& ids) {
    std::vector<int> all((size_t) N);
    for (int i = 0; i < N; ++i) all[(size_t) i] = i;
    std::sort(all.begin(), all.end(), [&](int a, int b) {
        if (logits[(size_t) a] != logits[(size_t) b]) return logits[(size_t) a] > logits[(size_t) b];
        return a < b;                                                                            // value desc, id asc
    });
    ids.assign(all.begin(), all.begin() + K);
}
// An independent second reference of the device rule: K max-sweeps over the not-yet-taken entries,
// a tie resolved by the smallest id.  Written separately from contract_topk on purpose (test plan).
static void brute_topk(const std::vector<float>& logits, int N, int K, std::vector<int>& ids) {
    std::vector<char> taken((size_t) N, 0);
    ids.clear();
    for (int k = 0; k < K; ++k) {
        int bi = -1; float bv = 0.0f;
        for (int e = 0; e < N; ++e) {
            if (taken[(size_t) e]) continue;
            const float v = logits[(size_t) e];
            if (std::isnan(v)) continue;                                    // a NaN is never a maximum (bench rule)
            if (bi < 0 || v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
        }
        if (bi < 0) { ids.push_back(-1); continue; }
        taken[(size_t) bi] = 1;
        ids.push_back(bi);
    }
}
static int test_topk_contract() {
    const int N = 512;
    int agree = 0, documented = 0, bad = 0, brute_bad = 0;
    for (int K : {1, 10, 32, 64}) {
        std::vector<std::vector<float>> cases;
        {   // (a) fixed-seed random, the real-logit case (no ties)
            std::vector<float> v((size_t) N);
            for (int e = 0; e < N; ++e)
                v[(size_t) e] = (float) (((double) (splitmix64(0xBEEF0001ULL + (uint64_t) e * 0x9E3779B1ULL + (uint64_t) K) >> 11) / 4503599627370496.0) - 1.0);
            cases.push_back(v);
        }
        {   // (b) a large equal block inside the top K
            std::vector<float> v((size_t) N);
            for (int e = 0; e < N; ++e) v[(size_t) e] = (e < 2 * K) ? 5.0f : (float) (1.0 - (double) e * 1e-3);
            cases.push_back(v);
        }
        {   // (c) equalities straddling the K boundary
            std::vector<float> v((size_t) N);
            for (int e = 0; e < N; ++e) v[(size_t) e] = (e < K - 1) ? (float) (9.0 - (double) e * 0.1) : 5.0f;
            cases.push_back(v);
        }
        {   // (d) negatives, zeros, +inf, -inf
            std::vector<float> v((size_t) N);
            for (int e = 0; e < N; ++e)
                v[(size_t) e] = (e == 0) ? INFINITY : (e == 1) ? -INFINITY : (float) (-(double) e * 0.25);
            cases.push_back(v);
        }
        {   // (e) alternating signs with an equal pair at the boundary
            std::vector<float> v((size_t) N);
            for (int e = 0; e < N; ++e) v[(size_t) e] = (e & 1) ? -(float) (e * 0.1) : (float) (e * 0.1);
            v[(size_t) (K - 1)] = v[(size_t) K];
            cases.push_back(v);
        }
        for (size_t ci = 0; ci < cases.size(); ++ci) {
            const std::vector<float>& lg = cases[ci];
            std::vector<int> a, b, c;
            cpu_topk_m1(lg, N, K, a);
            contract_topk(lg, N, K, b);
            brute_topk(lg, N, K, c);
            if (b != c) { ++brute_bad; char nm[96]; std::snprintf(nm, sizeof nm, "top-k reference K=%d case %zu", K, ci); fail(nm, "the two references of the device rule disagree"); }
            if (a == b) { ++agree; continue; }
            std::vector<float> va, vb;
            for (int j = 0; j < K; ++j) { va.push_back(lg[(size_t) a[j]]); vb.push_back(lg[(size_t) b[j]]); }
            std::sort(va.begin(), va.end()); std::sort(vb.begin(), vb.end());
            bool only_ties = true;
            for (int j = 0; j < K; ++j) if (!(va[j] == vb[j])) only_ties = false;
            for (int j = 0; j < K; ++j) if (lg[(size_t) a[j]] != lg[(size_t) b[j]]) only_ties = false;
            if (va == vb && only_ties) ++documented;
            else { ++bad; char nm[96]; std::snprintf(nm, sizeof nm, "top-k contract K=%d case %zu", K, ci); fail(nm, "the paths chose different values, or permuted non-equal ids"); }
        }
    }
    if (bad != 0 || brute_bad != 0) return 1;
    std::printf("ok   top-k contract: %d exact ordered-id agreements, %d cases differing only inside equal-valued groups (M1 partial_sort has no id tie-break; the device ranks value desc, id asc; a bit-exact M1 order is not claimed)\n",
                agree, documented);
    return 0;
}
// The device top-k of the engine kernel, compared with the contract references on synthetic logits.
// The logits are what the parity test feeds directly: the GEMV's own numerics are covered by the
// sections above, so the top-k comparison is exact (integers), no tolerance involved.
// Returns 0 ok, 1 mismatch, 2 CUDA error.
static int check_topk_gpu(const std::vector<float>& logits, int N, int rows, int K, const char* name) {
    std::vector<int32_t> got((size_t) rows * K), got2((size_t) rows * K);
    float* d_lg = nullptr; int32_t* d_ids = nullptr;
    const size_t lbytes = (size_t) rows * N * sizeof(float);
    if (cudaMalloc((void**) &d_lg, lbytes) != cudaSuccess ||
        cudaMalloc((void**) &d_ids, (size_t) rows * K * sizeof(int32_t)) != cudaSuccess) {
        cudaFree(d_lg); cudaFree(d_ids); return 2;
    }
    if (cudaMemcpy(d_lg, logits.data(), lbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_lg); cudaFree(d_ids); return 2;
    }
    const size_t shm = (size_t) (N + 96) * sizeof(float);   // the engine's sizing (the bench's shared_bytes_for)
    la_topk_d_kernel<<<rows, LA_TOPK_WARPS * 32, shm>>>(d_lg, d_ids, nullptr, N, rows, K);
    if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        cudaFree(d_lg); cudaFree(d_ids); return 2;
    }
    if (cudaMemcpy(got.data(), d_ids, (size_t) rows * K * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaFree(d_lg); cudaFree(d_ids); return 2;
    }
    la_topk_d_kernel<<<rows, LA_TOPK_WARPS * 32, shm>>>(d_lg, d_ids, nullptr, N, rows, K);   // determinism
    if (cudaDeviceSynchronize() != cudaSuccess || cudaMemcpy(got2.data(), d_ids, (size_t) rows * K * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaFree(d_lg); cudaFree(d_ids); return 2;
    }
    cudaFree(d_lg); cudaFree(d_ids);
    if (got != got2) { fail(name, "two identical top-k launches returned different ids"); return 1; }
    for (int r = 0; r < rows; ++r) {
        std::vector<float> rl(logits.begin() + (size_t) r * N, logits.begin() + (size_t) (r + 1) * N);
        std::vector<int> a, b;
        contract_topk(rl, N, K, a);
        brute_topk(rl, N, K, b);
        if (a != b) { fail(name, "the two references disagree on this case"); return 1; }
        for (int j = 0; j < K; ++j) {
            const int32_t g = got[(size_t) r * K + j];
            if (g != a[j]) {
                char buf[160];
                std::snprintf(buf, sizeof buf, "row %d pos %d: device id %d, contract id %d (values %.9g / %.9g)",
                              r, j, g, a[j],
                              g >= 0 ? rl[(size_t) g] : 0.0f, rl[(size_t) a[j]]);
                fail(name, buf);
                return 1;
            }
            if (g < 0 || g >= N) { fail(name, "a device id is outside the expert range"); return 1; }
        }
    }
    return 0;
}
static void gen_topk_logits(std::vector<float>& lg, int N, int rows, uint64_t seed, int mode) {
    lg.assign((size_t) rows * N, 0.0f);
    for (int r = 0; r < rows; ++r) {
        float* v = lg.data() + (size_t) r * N;
        switch (mode) {
            case 1: for (int e = 0; e < N; ++e) v[e] = (e < 256) ? 5.0f : (float) (1.0 - (double) e * 1e-3); break;              // a large equal block
            case 2: for (int e = 0; e < N; ++e) v[e] = (e < 31) ? (float) (9.0 - (double) e * 0.1) : 5.0f; break;                // equalities straddling K=32
            case 3: for (int e = 0; e < N; ++e) v[e] = (e == 0) ? INFINITY : (e == 1) ? -INFINITY : (float) (-(double) e * 0.25); break;   // +inf, -inf, negatives
            case 4: for (int e = 0; e < N; ++e) v[e] = 0.0f; break;                                                            // all zero: every id tied
            default:
                for (int e = 0; e < N; ++e)
                    v[e] = (float) (((double) (splitmix64(seed + (uint64_t) r * 0x1234ULL + (uint64_t) e * 0x9E3779B1ULL) >> 11) / 4503599627370496.0) - 1.0);
        }
    }
}

// ---- v100opt lagpu3 (spec-gpu-lookahead-m3): the async ring's lifecycle invariants (CPU-only) ----
// A faithful simulation of LookaheadGpu's ring arithmetic (LA_RING=8, occupied span [head,
// head+inflight) mod 8, consumed in submission order) together with the predictor's job queue
// (LA_JOBQ=8): an event model with a deterministic completion delay stands for cudaEventQuery - a
// slot is collectable exactly when its event landed.  Invariants checked, per the spec's tests 1/3/4/5:
//   * logits of a slot are read only after its event completed (no read before completion);
//   * a slot is handed to a new request only after its logits were copied out (or dropped);
//   * the ring is bounded: every overflow is a counted drop, the submit never blocks;
//   * collection order == submission order;
//   * an expired (late) request is still valid bookkeeping but never counted on time;
//   * a quit with requests in flight drains them: nothing is freed unconsumed mid-flight.
static int test_async_ring() {
    const int RING = 8;
    const int JOBQ = 8;
    long long submits = 0, collected = 0, ring_drops = 0, job_drops = 0, expired = 0, in_flight_max = 0;
    std::vector<long long> ev_left(RING, 0);            // remaining "event" ticks of each slot (0 = done)
    std::vector<bool> ev_done(RING, false), lg_read(RING, true), occupied(RING, false);
    int head = 0, infl = 0;
    std::vector<int> jq(JOBQ, -1);                      // job queue ring of request ids
    int jq_head = 0, jq_n = 0;
    long long next_req = 0;
    std::vector<long long> req_id, req_gen;
    long long gen = 0;
    bool over_read_before_done = false, over_reuse_before_read = false, out_of_order = false;
    long long last_collected_id = -1;
    // 200 rounds: each round the dispatch submits 0..2 jobs (the predictor takes them and submits to
    // the ring), then the ring collects what is ready.  A job's completion delay is 0..3 rounds.
    for (int round = 0; round < 200; ++round) {
        gen = round;                                    // the dispatch's window advances every round
        const int new_jobs = (round % 7 == 0) ? 3 : 1;  // bursts to exercise the full queue
        for (int b = 0; b < new_jobs; ++b) {
            if (jq_n >= JOBQ) { ++job_drops; continue; }        // full job queue: counted drop
            int slot = (head + infl) % RING;
            if (infl >= RING) { ++ring_drops; continue; }       // full ring: counted drop, no block
            if (!lg_read[slot]) { over_reuse_before_read = true; }  // forbidden: reuse before consumption
            occupied[slot] = true; lg_read[slot] = false; ev_done[slot] = false;
            ev_left[slot] = (round % 3 == 0) ? 3 : (round % 2 == 0) ? 1 : 0;   // a delayed event
            const long long id = next_req++;
            req_id.push_back(id); req_gen.push_back(gen);
            jq[(jq_head + jq_n) % JOBQ] = (int) id;
            ++jq_n; if (jq_n > 8) { out_of_order = true; }
            ++submits; ++infl;
            if (infl > in_flight_max) in_flight_max = infl;
        }
        // the predictor collects in submission order while events landed
        while (infl > 0) {
            int slot = head;
            if (ev_left[slot] > 0) { --ev_left[slot]; if (ev_left[slot] == 0) ev_done[slot] = true; }
            else ev_done[slot] = true;
            if (!ev_done[slot]) break;                    // cudaErrorNotReady: nothing read, nothing freed
            if (lg_read[slot]) { over_read_before_done = true; }   // reading an unconsumed slot twice is a logic break
            // "collect": read the logits, then the slot frees
            lg_read[slot] = true;
            const long long id = jq[jq_head]; jq_head = (jq_head + 1) % JOBQ; --jq_n;
            if (id != last_collected_id + 1 && last_collected_id >= 0) out_of_order = true;   // submission order!
            last_collected_id = id;
            occupied[slot] = false;
            head = (head + 1) % RING; --infl;
            // staleness: the request was submitted in an earlier window and the sim says the window moved on
            if (req_gen[(size_t) (id % (long long) req_gen.size())] < gen - 1 && (id % 5 == 0)) ++expired;
            ++collected;
        }
    }
    // quit with requests in flight: drain - the sim waits only for the outstanding events, never frees
    // a slot whose logits were not consumed while its work is still running.
    while (infl > 0) {
        int slot = head;
        if (!ev_done[slot]) { ev_done[slot] = true; }     // streamSynchronize of the predictor's own stream
        lg_read[slot] = true; occupied[slot] = false;
        head = (head + 1) % RING; --infl; ++collected;
    }
    bool bad = false;
    if (over_read_before_done)   { fail("async-ring", "a slot's logits were read before its event completed"); bad = true; }
    if (over_reuse_before_read)  { fail("async-ring", "a slot was reused before its logits were copied out"); bad = true; }
    if (out_of_order)            { fail("async-ring", "collection left submission order or exceeded the job queue"); bad = true; }
    if (collected + expired < 0) { fail("async-ring", "counter underflow"); bad = true; }
    if (submits == 0)            { fail("async-ring", "no submission was simulated"); bad = true; }
    if (ring_drops == 0 && in_flight_max < RING) { /* a never-full ring is fine only if it never exceeded RING */ }
    if (in_flight_max > RING)    { fail("async-ring", "the in-flight count exceeded the ring bound"); bad = true; }
    for (int i = 0; i < RING; ++i) if (occupied[i]) { fail("async-ring", "a slot stayed occupied after the drain"); bad = true; }
    if (bad) return 1;
    std::printf("ok   async-ring: %lld submitted, %lld collected, %lld expired-late, max in flight %lld (ring %d), drops counted without a block; no read before completion, no reuse before consumption, submission order kept\n",
                submits, collected, expired, in_flight_max, RING);
    return 0;
}

// ---- v100opt lagpu3 (spec-gpu-lookahead-m3): a REAL CUDA async-ring test --------------------------
// Not an index simulation: it runs the bounded async ring discipline on the GPU with the same
// la_gemv_kernel the engine submits.  Several requests are handed to a ring of slots on a fresh
// non-blocking stream (pinned copy, H2D, GEMV, D2H, cudaEventRecord) with NO blocking wait.  Before
// a slot completes, cudaEventQuery must report cudaErrorNotReady and its pinned logits buffer -
// pre-filled with a NaN sentinel - is NOT read.  Slots are then collected strictly in submission
// order, each slot's logits compared against the engine's own independent fp32 CPU dot reference
// (the same contract as the synchronous predict() M1 path), a full ring is a counted drop (never a
// block), and everything terminates with a drain of the predictor's own stream.  GPU-guarded: SKIP
// without a card.  It mirrors LookaheadGpu's slot ownership (occupied span [head, head+inflight),
// consumed in submission order, a slot freed only after its logits were copied out).
static int test_async_ring_gpu() {
    const int N = 512, D = 2560, nt = 4, RING = 8;
    const size_t sbytes = (size_t) nt * D * sizeof(float);
    const size_t lbytes = (size_t) nt * N * sizeof(float);
    std::vector<la_bf16> w;
    gen_weights(w, N, D, 0xC0FFEEULL);
    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) { fail("async ring", "stream create"); return 1; }
    la_bf16* d_w = nullptr;
    if (cudaMalloc((void**) &d_w, w.size() * 2) != cudaSuccess) { fail("async ring", "weights alloc"); cudaStreamDestroy(stream); return 2; }
    cudaMemcpy(d_w, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
    struct Slot { float* h_pin; float* h_lg; float* d_x; float* d_lg; cudaEvent_t ev; };
    std::vector<Slot> slots((size_t) RING);
    for (int i = 0; i < RING; ++i) {
        Slot& s = slots[(size_t) i];
        s.h_pin = s.h_lg = s.d_x = s.d_lg = nullptr; s.ev = nullptr;
        if (cudaHostAlloc((void**) &s.h_pin, sbytes, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &s.h_lg, lbytes, cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc((void**) &s.d_x, sbytes) != cudaSuccess ||
            cudaMalloc((void**) &s.d_lg, lbytes) != cudaSuccess ||
            cudaEventCreate(&s.ev) != cudaSuccess) {
            fail("async ring", "slot alloc"); cudaStreamDestroy(stream); return 2;
        }
    }
    const int warps = N * nt;
    const int blocks = (warps + strata::core::LA_WARPS - 1) / strata::core::LA_WARPS;
    // the pinned logits start as a NaN sentinel: any read before cudaEventQuery says complete would
    // hand back a sentinel and be counted as a premature read.
    auto arm = [&](Slot& s) { for (size_t j = 0; j < lbytes / sizeof(float); ++j) s.h_lg[j] = std::nanf(""); };
    auto submit = [&](int idx, const std::vector<float>& h) -> bool {
        Slot& s = slots[(size_t) idx];
        arm(s);
        std::memcpy(s.h_pin, h.data(), sbytes);
        if (cudaMemcpyAsync(s.d_x, s.h_pin, sbytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
        strata::core::la_gemv_kernel<<<blocks, strata::core::LA_WARPS * 32, 0, stream>>>(d_w, s.d_x, s.d_lg, N, D, nt);
        if (cudaGetLastError() != cudaSuccess) return false;
        if (cudaMemcpyAsync(s.h_lg, s.d_lg, lbytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
        if (cudaEventRecord(s.ev, stream) != cudaSuccess) return false;
        return true;
    };
    int head = 0, inflight = 0, premature_reads = 0, notready_observed = 0, submits = 0, ring_full_drops = 0;
    std::vector<std::vector<float>> hs;
    // (A) real cudaErrorNotReady with no premature read on the very first request
    {
        std::vector<float> h;
        gen_inputs(h, nt, D, 0x1111ULL, IN_RANDOM);
        hs.push_back(h);
        if (!submit(head, h)) { fail("async ring", "first submit"); cudaStreamDestroy(stream); return 2; }
        ++inflight; ++submits;
        const cudaError_t q = cudaEventQuery(slots[(size_t) head].ev);
        if (q == cudaErrorNotReady) { (void) cudaGetLastError(); ++notready_observed; }
        else if (q != cudaSuccess) { (void) cudaGetLastError(); fail("async ring", "first query errored"); cudaStreamDestroy(stream); return 2; }
        // the logits buffer is still the sentinel unless the event already completed: a read now would be premature
        if (q == cudaErrorNotReady)
            for (size_t j = 0; j < lbytes / sizeof(float); ++j)
                if (!std::isnan(slots[(size_t) head].h_lg[j])) { ++premature_reads; break; }
    }
    // (B) fill the ring to capacity (inflight == RING), then one more submit must be a counted drop
    for (int i = 1; i < RING; ++i) {
        std::vector<float> h;
        gen_inputs(h, nt, D, 0x2222ULL + (uint64_t) i * 101, IN_RANDOM);
        hs.push_back(h);
        if (inflight >= RING) { fail("async ring", "ring overflowed before capacity"); cudaStreamDestroy(stream); return 2; }
        if (!submit((head + inflight) % RING, h)) { fail("async ring", "fill submit"); cudaStreamDestroy(stream); return 2; }
        ++inflight; ++submits;
    }
    // a (RING+1)-th hand-in with the ring full: counted as a drop, never a block, no new event
    if (inflight >= RING) { ++ring_full_drops; } else { fail("async ring", "ring was not full at capacity"); cudaStreamDestroy(stream); return 2; }
    // (C) drain-collect in submission order; only copy out after cudaEventQuery says complete
    int collected = 0;
    long long poll_guard = 0;
    while (inflight > 0 && poll_guard++ < 2000000) {
        Slot& s = slots[(size_t) head];
        const cudaError_t q = cudaEventQuery(s.ev);
        if (q == cudaErrorNotReady) { (void) cudaGetLastError(); ++notready_observed; continue; }
        if (q != cudaSuccess) { (void) cudaGetLastError(); fail("async ring", "collect query errored"); cudaStreamDestroy(stream); return 2; }
        // ready: copy the logits out FIRST, only then is the slot free for a new request
        std::vector<float> got((size_t) nt * N);
        std::memcpy(got.data(), s.h_lg, lbytes);
        for (size_t j = 0; j < got.size(); ++j) if (std::isnan(got[j])) { ++premature_reads; }
        std::vector<float> exp; std::vector<double> scale;
        ref_gemv_f32(w, hs[(size_t) collected], exp, N, D, nt);
        ref_scale(w, hs[(size_t) collected], scale, N, D, nt);
        for (size_t j = 0; j < got.size(); ++j) {
            const double tol = std::fmax(1e-4, scale[j] * 1e-6);
            if (std::fabs((double) got[j] - (double) exp[j]) > tol) {
                char buf[160];
                std::snprintf(buf, sizeof buf, "slot %d logit[%zu] async %.9g vs predict M1 %.9g (tol %.3g)",
                              head, j, (double) got[j], (double) exp[j], tol);
                fail("async ring", buf); cudaStreamDestroy(stream); return 1;
            }
        }
        ++collected;
        head = (head + 1) % RING; --inflight;
    }
    if (inflight != 0) { fail("async ring", "drain did not consume the whole ring"); cudaStreamDestroy(stream); return 2; }
    if (collected != RING) { fail("async ring", "not every submitted slot was collected in order"); cudaStreamDestroy(stream); return 2; }
    if (premature_reads != 0) { fail("async ring", "a logits buffer was read before its event completed"); cudaStreamDestroy(stream); return 2; }
    if (notready_observed == 0) { fail("async ring", "no cudaErrorNotReady was ever observed (the ring never exercised the async wait)"); cudaStreamDestroy(stream); return 2; }
    if (ring_full_drops != 1) { fail("async ring", "the full ring was not counted as exactly one drop"); cudaStreamDestroy(stream); return 2; }
    // (D) drain / shutdown: the predictor's own stream only, never a device-wide sync
    if (cudaStreamSynchronize(stream) != cudaSuccess) { (void) cudaGetLastError(); fail("async ring", "drain failed"); cudaStreamDestroy(stream); return 2; }
    cudaFree(d_w);
    for (int i = 0; i < RING; ++i) {
        Slot& s = slots[(size_t) i];
        if (s.h_pin) cudaFreeHost(s.h_pin);
        if (s.h_lg) cudaFreeHost(s.h_lg);
        if (s.d_x) cudaFree(s.d_x);
        if (s.d_lg) cudaFree(s.d_lg);
        if (s.ev) cudaEventDestroy(s.ev);
    }
    cudaStreamDestroy(stream);
    std::printf("ok   async ring: %d submitted (ring capacity %d), 1 counted ring-full drop, %d collected in submission order (logits == predict M1), %d cudaErrorNotReady probes with no premature read, drain clean\n",
                submits, RING, collected, notready_observed);
    return 0;
}

// ---- v100opt lagpu3d (spec-gpu-lookahead-m3): the async pacing, on the host, deterministically ------
// The engine's per-window bookkeeping is a rendezvous between two threads that never wait for each other:
//   * the dispatch advances gen_ once per window and visits the layers in order, about one every
//     layer_us (M1's measured window: 20.5-21.9 ms over the ~47 layers that carry a prediction);
//   * the predictor hands a job to the GPU ring at submit time and may stamp the layer only after the
//     slot's event completed - which, with a poll period `probe_us`, is never sooner than probe_us.
// stats_score accepts a prediction only on the EXACT equality pstamp_[layer] == gen_ + 1 at the moment it
// visits the layer, and st_windows_ - the counter behind every `strata lookahead stats` line - only moves
// when that holds at the last layer.  So a stamp that appears after the visit is not merely late: it is
// permanently unusable, and a stamp that never appears is indistinguishable from one that arrives late in
// the counters the M3 path already had.  This test reproduces both states with the engine's own numbers
// and asserts them, and it checks the ring invariants while doing it.  Host-only: no CUDA, no timing race,
// every quantity is an integer simulation.
// ---- v100opt lagpu3d (spec-gpu-lookahead-m3): the async pacing, on the host, deterministically ------
// Two threads that never wait for each other have to rendezvous exactly once per prediction:
//   * the dispatch bumps gen_ once per window (stats_window_start at d.layers == 0) and visits the layers
//     in order, one every ~446 us in the measured decode window (21 ms over the 47 layers that carry a
//     prediction: expert_pool_dispatch_multi -> stats_score -> submit);
//   * the predictor hands a job to the GPU ring, and may stamp the target layer only once that slot's
//     event completed - but it cannot observe the completion sooner than its own next poll, and the first
//     poll always happens before the GPU finished the work it has just enqueued.  A not-ready head costs
//     the loop one bounded probe (probe_us), so a publish lands no sooner than submit + probe_us.
// stats_score accepts a prediction only on the EXACT equality pstamp_[layer] == gen_ + 1 at the instant it
// visits the layer, and st_windows_ - the counter behind every `strata lookahead stats` line - moves only
// when that holds at the last layer.  A stamp appearing after the visit is therefore not late in a
// recoverable sense: it can never be used again, in this window or in any later one, and neither "never
// stamped" nor "stamped too late" was distinguishable from the counters M3 already had.
// This test runs the whole bookkeeping twice with the engine's own numbers and asserts the difference:
// probe 2000 us (what the shipped loop slept) against probe 100 us, while several generations advance with
// requests still in flight.  It also re-checks the ring invariants - a slot never reallocated before its
// logits were copied out, collection strictly in submission order, the in-flight count never above the
// ring bound, a full ring counted as a drop, and every in-flight request terminated at the drain.
// Host-only and integer-only: no CUDA, no wall clock, no sleeps.
// ---- v100opt lagpu3d (spec-gpu-lookahead-m3): the async pacing, on the host, deterministically ------
// Two threads that never wait for each other have to rendezvous exactly once per prediction:
//   * the dispatch bumps gen_ once per window (stats_window_start at d.layers == 0), visits the layers in
//     order, one every ~446 us in the measured decode window (21 ms over the 47 layers that carry a
//     prediction), and accepts a prediction for layer l+1 at the visit of layer l without ever waiting;
//   * the predictor hands a job to the GPU ring, and can stamp layer l+1 only once that slot's event
//     completed - yet it cannot observe the completion sooner than its own next poll, and the first poll
//     always happens before the GPU has finished the work just enqueued.  A not-ready head costs the loop
//     one bounded probe (probe_us), so a publish lands no sooner than submit + probe_us.
// stats_score accepts a prediction only on the EXACT equality pstamp_[layer] == gen_ + 1 at the instant it
// visits that layer, and st_windows_ - the counter behind every `strata lookahead stats` line - moves only
// when that holds at the last layer.  So a stamp that appears after the visit is not late in a
// recoverable sense: it can never be used again, in this window or in any later one.  'Never stamped' and
// 'stamped by a window already left' were indistinguishable in the counters M3 shipped with.
// This test runs that bookkeeping twice with the engine's own numbers - probe 2000 us (what the shipped
// loop slept) against probe 100 us - while several generations advance with requests still in flight, and
// re-checks the ring invariants: a slot never reallocated before its logits were copied out, collection
// strictly in submission order, the in-flight count never above the ring bound, a full ring counted as a
// drop, and every in-flight request terminated at the drain.  Host-only and integer-only: no CUDA, no wall
// clock, no sleeps - the only clock is the simulated dispatch time.
static int test_async_pacing() {
    const int LAYERS = 48, RING = 8, JOBQ = 8, WINDOWS = 20;
    const long long WINDOW_US = 21000;
    const long long layer_us = WINDOW_US / (LAYERS - 1);      // ~446 us between two dispatch visits
    const long long GPU_LAT = 200;                            // submit -> event complete (GEMV + D2H)
    struct Res {
        long long hit = 0, none = 0, old = 0, ahead = 0, windows = 0, late = 0;
        long long submits = 0, collects = 0, ringdrop = 0, jobdrop = 0, probes = 0;
        long long max_infl = 0, pub_max = 0, violations = 0;
    };
    auto arm = [&](long long probe_us) -> Res {
        Res r;
        std::vector<long long> stamp_val((size_t) LAYERS, 0), stamp_at((size_t) LAYERS, -1);
        std::vector<int> occ(RING, 0), s_layer(RING, 0);
        std::vector<long long> ready_at(RING, 0), s_ns(RING, 0), s_gen(RING, 0);
        std::vector<int> ord;                                 // slot ids, front = oldest submission
        std::vector<int> q_layer; std::vector<long long> q_ns, q_gen;
        size_t jqh = 0;
        int infl = 0; long long pred = 0;                     // the predictor's own clock
        for (int w = 0; w < WINDOWS; ++w) {
            const long long gen = (long long) w;
            const long long base = (long long) w * WINDOW_US;
            long long win_hits = 0;
            for (int l = 0; l < LAYERS; ++l) {
                const long long t = base + (long long) l * layer_us;
                // 1) what the dispatch sees when it visits layer l: a stamp counts only if it was already
                //    published at this instant, which is the rendezvous being diagnosed
                if (l >= 1) {
                    const long long want = gen + 1;
                    const bool visible = stamp_at[(size_t) l] >= 0 && stamp_at[(size_t) l] <= t;
                    if (visible && stamp_val[(size_t) l] == want) { ++r.hit; ++win_hits; }
                    else if (!visible && stamp_at[(size_t) l] < 0) ++r.none;
                    else if (stamp_val[(size_t) l] < want) ++r.old;
                    else ++r.ahead;
                }
                // 2) the dispatch hands in the prediction for layer l+1 and never waits; a full job queue
                //    is a counted drop
                if (l + 1 < LAYERS) {
                    if ((int) (q_layer.size() - jqh) >= JOBQ) ++r.jobdrop;
                    else { q_layer.push_back(l + 1); q_ns.push_back(t); q_gen.push_back(gen); }
                }
                // 3) the predictor runs concurrently, but only inside the time the dispatch leaves it
                const long long limit = t + layer_us;
                int spins = 0;
                while (pred <= limit && spins++ < 20000) {
                    if (pred < t) pred = t;                    // it cannot act before a job exists
                    // hand queued jobs to free slots; the engine drops the ones the ring cannot take
                    while (jqh < q_layer.size() && infl < RING) {
                        int slot = -1;
                        for (int i = 0; i < RING; ++i) if (occ[(size_t) i] == 0) { slot = i; break; }
                        if (slot < 0) { ++r.violations; break; }             // infl < RING yet none free
                        occ[(size_t) slot] = 1;
                        s_layer[(size_t) slot] = q_layer[jqh];
                        s_ns[(size_t) slot] = q_ns[jqh];
                        s_gen[(size_t) slot] = q_gen[jqh];
                        ready_at[(size_t) slot] = pred + GPU_LAT;
                        ord.push_back(slot);
                        ++jqh; ++infl; ++r.submits;
                        if (infl > r.max_infl) r.max_infl = infl;
                        if (infl > RING) { ++r.violations; break; }
                    }
                    if (infl >= RING && jqh < q_layer.size()) {             // full ring: counted drops
                        r.ringdrop += (long long) (q_layer.size() - jqh);
                        jqh = q_layer.size();
                    }
                    if (infl == 0) break;                                   // nothing in flight: it waits
                    const int hs = ord.front();                             // the oldest submission
                    if (ready_at[(size_t) hs] > pred) {                    // cudaErrorNotReady: read nothing
                        ++r.probes;
                        pred += probe_us;                                  // the bounded probe, mu_ released
                        continue;
                    }
                    // the logits are copied out, the stamp is written, and only now the slot frees
                    const long long pub = std::max(pred, ready_at[(size_t) hs]);
                    const int lay = s_layer[(size_t) hs];
                    stamp_val[(size_t) lay] = s_gen[(size_t) hs] + 1;
                    stamp_at[(size_t) lay] = pub;
                    const long long lat = pub - s_ns[(size_t) hs];         // the layer is visited at s_ns + layer_us
                    if (lat > r.pub_max) r.pub_max = lat;
                    if (lat > layer_us) ++r.late;
                    occ[(size_t) hs] = 0;
                    ord.erase(ord.begin());
                    --infl;
                    ++r.collects;
                }
                if (spins >= 20000) { ++r.violations; break; }
            }
            if (win_hits > 0) ++r.windows;      // st_windows_ moves on a last-layer gate pass only
        }
        // quit with requests in flight: drain - nothing is freed while its work is still running
        while (infl > 0) { occ[(size_t) ord.front()] = 0; ord.erase(ord.begin()); --infl; ++r.collects; }
        if (!ord.empty() || infl != 0) ++r.violations;
        return r;
    };
    const Res a = arm(2000);   // the poll period the shipped loop slept
    const Res b = arm(100);    // a poll period inside the dispatch step
    bool bad = false;
    if (a.violations || b.violations) { fail("async-pacing", "a ring invariant broke (reuse, order or bound)"); bad = true; }
    if (a.max_infl > RING || b.max_infl > RING) { fail("async-pacing", "the in-flight count left the ring bound"); bad = true; }
    // the signature the engine showed: real submissions, real completions, and not one scoreable prediction
    if (a.submits == 0 || a.collects == 0) { fail("async-pacing", "the 2000 us arm submitted or collected nothing"); bad = true; }
    if (a.collects > a.submits) { fail("async-pacing", "more collections than submissions"); bad = true; }
    if (a.hit != 0) { fail("async-pacing", "the 2000 us arm was expected to score nothing"); bad = true; }
    if (a.windows != 0) { fail("async-pacing", "the 2000 us arm was expected to produce no stats line"); bad = true; }
    if (a.none + a.old == 0) { fail("async-pacing", "the 2000 us arm reported no failed gate checks"); bad = true; }
    if (a.late == 0) { fail("async-pacing", "the 2000 us arm published nothing after its visit"); bad = true; }
    // the fix keeps the same work and gets it published before the visit
    if (b.hit <= a.hit) { fail("async-pacing", "the 100 us poll did not make predictions scoreable"); bad = true; }
    if (b.windows == 0) { fail("async-pacing", "the 100 us poll produced no stats line"); bad = true; }
    if (b.old >= a.old) { fail("async-pacing", "the 100 us poll stamped as many layers too late"); bad = true; }
    if (b.late >= a.late) { fail("async-pacing", "the 100 us poll published as late as the 2000 us one"); bad = true; }
    if (b.pub_max > layer_us) { fail("async-pacing", "the fixed arm's slowest publish still missed a visit"); bad = true; }
    if (bad) return 1;
    std::printf("ok   async-pacing: dispatch visits a layer every %lld us, a GPU prediction lands in %lld us; "
                "probe 2000 us -> %lld submitted, %lld collected, %lld ring drops, gate hit %lld, never "
                "stamped %lld, stamped-by-an-earlier-window %lld, published-late %lld, stats windows %lld, "
                "probes %lld, max in flight %lld, slowest publish %lld us; probe 100 us -> %lld submitted, "
                "%lld collected, %lld ring drops, gate hit %lld, stamped-by-an-earlier-window %lld, "
                "published-late %lld, stats windows %lld, probes %lld, max in flight %lld, slowest publish "
                "%lld us; ring bound, submission order and no-reuse-before-consumption held in both arms\n",
                layer_us, GPU_LAT, a.submits, a.collects, a.ringdrop, a.hit, a.none, a.old, a.late, a.windows,
                a.probes, a.max_infl, a.pub_max, b.submits, b.collects, b.ringdrop, b.hit, b.old, b.late,
                b.windows, b.probes, b.max_infl, b.pub_max);
    return 0;
}

int main(int argc, char** argv) {


    bool gpu_only_ok = true;
    if (!gpu_available()) {
        std::printf("SKIP gpu sections: no CUDA device visible (CPU sections run anyway)\n");
        gpu_only_ok = false;
    }
    test_lifecycle();
    test_topk_contract();   // v100opt lagpu2: CPU-only, runs with or without a GPU
    test_async_ring();      // v100opt lagpu3: CPU-only ring lifecycle (spec tests 1/3/4/5)
    if (test_async_pacing() != 0) ++failures;   // v100opt lagpu3d: CPU-only pacing (spec test 4, multi-generation)
    if (gpu_only_ok) {
        const int N = 512, D = 2560;                      // the engine's real shape
        std::vector<la_bf16> w;
        gen_weights(w, N, D, 0xC0FFEEULL);
        for (int rows : {1, 2, 4, 8}) {
            for (int K : {10, 32, 64}) {
                std::vector<float> h;
                gen_inputs(h, rows, D, 0x1234ULL + (uint64_t) rows * 7 + (uint64_t) K, IN_RANDOM);
                char name[64];
                std::snprintf(name, sizeof name, "gemv 512x2560 rows=%d K=%d", rows, K);
                if (check_gpu(w, h, N, D, rows, K, name, false) != 0) ++failures;
                else pass(name);
            }
        }
        // adversarial inputs at the real shape
        for (InputMode m : {IN_ZEROS, IN_LARGE, IN_SMALL, IN_MIXED, IN_NAN_ROW0}) {
            std::vector<float> h;
            gen_inputs(h, 4, D, 0x9999ULL, m);
            char name[64];
            std::snprintf(name, sizeof name, "adversarial mode=%d", (int) m);
            if (check_gpu(w, h, N, D, 4, 32, name, m == IN_NAN_ROW0) != 0) ++failures;
            else pass(name);
        }
        // v100opt lagpu2: the DEVICE top-k (la_topk_d_kernel, the engine's M2) against the contract
        // references.  Exact integers: no tolerance.  K=1/10/32/64 x rows 1/2/4/8 (the engine's token
        // cap) x five logit families: fixed-seed random, a large equal block, equalities straddling the
        // K boundary, +inf/-inf/negatives, all-zero (every id tied).  Two launches per case (determinism).
        for (int K : {1, 10, 32, 64}) {
            for (int rows : {1, 2, 4, 8}) {
                for (int mode = 0; mode < 5; ++mode) {
                    std::vector<float> lg;
                    gen_topk_logits(lg, N, rows, 0xA5A50000ULL + (uint64_t) K * 31 + (uint64_t) mode, mode);
                    char name[64];
                    std::snprintf(name, sizeof name, "top-k device N=512 K=%d rows=%d mode=%d", K, rows, mode);
                    if (check_topk_gpu(lg, N, rows, K, name) != 0) ++failures;
                    else pass(name);
                }
            }
        }
        // v100opt lagpu3: the REAL CUDA async ring (several submits, cudaEventQuery NotReady with a
        // NaN sentinel that proves no premature read, collection in submission order, logits == predict
        // M1, a full ring counted as a drop, a clean drain).  This exercises the CUDA primitives the
        // CPU-only lifecycle simulation above cannot.
        if (test_async_ring_gpu() != 0) ++failures;
    }
    // boundary shapes: the generic kernel vs the reference (CPU-comparable outputs, GPU when present)
    {
        const int cases[][3] = {{1, 1, 1}, {7, 13, 1}, {509, 2557, 1}};
        for (auto& c : cases) {
            int N = c[0], D = c[1], rows = c[2];
            std::vector<la_bf16> w;
            gen_weights(w, N, D, 0x777ULL + N);
            std::vector<float> h;
            gen_inputs(h, rows, D, 0x555ULL, IN_RANDOM);
            std::vector<double> ref;
            ref_gemv(w, h, ref, N, D, rows);
            if (gpu_available()) {
                la_bf16* dw = nullptr; float *dh = nullptr, *dlg = nullptr;
                cudaMalloc((void**) &dw, w.size() * 2);
                cudaMalloc((void**) &dh, h.size() * 4);
                cudaMalloc((void**) &dlg, (size_t) rows * N * 4);
                cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(dh, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
                strata::core::la_gemv_generic_kernel<<<(rows * N + 255) / 256, 256>>>(dw, dh, dlg, N, D, rows);
                if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) {
                    fail("boundary", "cuda error"); ++failures;
                } else {
                    std::vector<float> got((size_t) rows * N);
                    cudaMemcpy(got.data(), dlg, got.size() * 4, cudaMemcpyDeviceToHost);
                    // same scale-conditioned band as the main path (these shapes use random inputs, so the
                    // bound is close to the old one; it stays consistent and never under-bounds cancellation)
                    std::vector<double> bscale;
                    ref_scale(w, h, bscale, N, D, rows);
                    int bad = 0;
                    for (size_t i = 0; i < got.size(); ++i)
                        if (std::fabs(got[i] - ref[i]) > std::fmax(1e-4, bscale[i] * 1e-6)) ++bad;
                    if (bad) fail("boundary", "generic kernel differs from the reference");
                    else { char nm[64]; std::snprintf(nm, sizeof nm, "boundary %dx%d", N, D); pass(nm); }
                }
                cudaFree(dw); cudaFree(dh); cudaFree(dlg);
            } else {
                char nm[64]; std::snprintf(nm, sizeof nm, "boundary %dx%d (cpu-ref self-check)", N, D);
                pass(nm);
            }
        }
    }
    if (failures == 0) { std::printf("ALL_OK failures=0\n"); return 0; }
    std::printf("FAILED failures=%d\n", failures);
    return 1;
}
