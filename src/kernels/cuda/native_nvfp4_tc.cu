// NVFP4 tensor-core experts for Volta (sm_70): the v100-skinny QPN2 dataflow ported to this engine.
//
// Provenance: dnv2003/v100-skinny kernels/skinny_kernels.cu (dequant8_tm, qpn2, mma.sync.m8n8k4),
// validated standalone in the nvfp4-port tree against an FP64 oracle (residual = the final
// half rounding alone) and measured at 769 GB/s on this engine's own (n_ff/32, n_groups) grid.
//
// Opt-in only: every entry point here is gated by STRATA_NVFP4_TC at startup.  The reference
// Split<40> dp4a kernels keep the default path and are untouched.
//
// Layout: the pack's experts.bin keeps block_nvfp4 (4 UE4M3 scales + 32 bytes of split-half E2M1
// codes), the checkpoint's own order.  qpn2 wants the fragment order instead, so each matrix of a
// blob is permuted once on the device right after its H2D (native_nvfp4_tc_prepack_expert).  That
// permutation is pure data movement - no value changes, same numbers, same product order.

#include <cuda_fp16.h>
#include <vector>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "strata/kernels/native_nvfp4_tc.hpp"

namespace strata::kernels {
namespace {

constexpr int kQK = 64;          // values per block_nvfp4
constexpr int kBlockBytes = 36;  // 4 scale bytes + 32 code bytes

// codes and scales of a prepacked matrix: 8 code bytes + 1 scale byte per (tile, group, lane).
inline size_t codes_bytes(size_t matrix_bytes) { return matrix_bytes * 8 / 9; }

template <class T, class P>
__host__ __device__ __forceinline__ T* as(P* p) {
    return reinterpret_cast<T*>(const_cast<void*>(static_cast<const void*>(p)));
}

// The exact value of ggml_ue4m3_to_fp32, in half.  v100-skinny derives it from the bits with a
// x256 re-bias folded into a global gscale the caller supplies; this engine has no gscale (the
// blob tail carries s_gate / s_up / s_down, applied in FP32), and x256 on top of the 2^14 that
// dequant8_tm already divides by overflows half (448 * 16384 = 7.3e6) into Inf.  Every ue4m3
// value is exact in half, so this conversion rounds nothing.
__device__ __forceinline__ half ue4m3_to_half(unsigned char x) {
    if (x == 0u || x == 0x7Fu) return __float2half(0.f);
    const unsigned exp = ((unsigned) x >> 3) & 0xFu, man = (unsigned) x & 0x7u;
    const float f = exp == 0 ? (float) man * 0.001953125f
                             : __uint_as_float(((exp + 120u) << 23) | (man << 20));
    return __float2half(f);
}
__device__ __forceinline__ half2 e4m3_to_half2(unsigned char b) {
    const half hs = ue4m3_to_half(b);
    return __halves2half2(hs, hs);
}

// E2M1 to four half2 fragments by shift and re-bias: no LUT, no branch.  Constants and shifts are
// v100-skinny's dequant8_tm verbatim; the scale is an FP16 multiply so both paths round alike.
__device__ __forceinline__ void dequant8_tm(unsigned q, half2 sc2p, half2 out[4]) {
    constexpr unsigned S = 0x80008000u, EM = 0x0E000E00u;
    unsigned v[4];
    v[0] = ((q << 12) & S) | ((q << 9) & EM);
    v[1] = ((q << 8) & S) | ((q << 5) & EM);
    v[2] = ((q << 4) & S) | ((q << 1) & EM);
    v[3] = (q & S) | ((q >> 3) & EM);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        half2 hv;
        memcpy(&hv, &v[i], sizeof(hv));
        out[i] = __hmul2(hv, sc2p);
    }
}

// Volta's only FP16 tensor-core instruction: 8 rows x 8 columns x 4 deep, FP32 accumulate.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
#define STRATA_TC_MMA8N8K4(C, A0, A1, B0, B1)                                                                          \
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "     \
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                                                       \
                 : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), "+f"(C[5]), "+f"(C[6]), "+f"(C[7])      \
                 : "r"(A0), "r"(A1), "r"(B0), "r"(B1))
#else
#define STRATA_TC_MMA8N8K4(C, A0, A1, B0, B1)                                                                          \
    do { (void) (C); (void) (A0); (void) (A1); (void) (B0); (void) (B1); } while (0)
#endif

// Permute one matrix (nrows x K of block_nvfp4) into qpn2's fragment order, in place.
//   qc: [tile][k-group][lane] x 8 bytes, the (i, i+4) nibble pair pre-interleaved
//   qs: [tile][k-group][lane] x 1 byte, after qc
// Needs a scratch of the same size; the caller supplies one blob.
__global__ void prepack_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ qc,
                               uint8_t* __restrict__ qs, int nrows, int K) {
    const int tiles = nrows / 32, groups = K / 16;
    const long long idx = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long) tiles * groups * 32) return;

    const int lane = (int) (idx % 32);
    const int g = (int) ((idx / 32) % groups);
    const int t = (int) (idx / (32 * groups));

    const int col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
    const int row = t * 32 + col;

    const int korder[16] = {0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15};
    const uint8_t* srow = src + (long long) row * (K / kQK) * kBlockBytes;
    uint8_t* dst = qc + ((long long) t * groups * 32 + (long long) g * 32 + lane) * 8;

    for (int j = 0; j < 8; ++j) {
        const int klo = g * 16 + korder[2 * j];
        const int khi = g * 16 + korder[2 * j + 1];
        const int blk_lo = klo / kQK, kk_lo = klo % kQK;
        const int blk_hi = khi / kQK, kk_hi = khi % kQK;
        const uint8_t* qlo = srow + (long long) blk_lo * kBlockBytes + 4;
        const uint8_t* qhi = srow + (long long) blk_hi * kBlockBytes + 4;
        // ggml's block_nvfp4 packs two codes per byte: qs[p & 31], low nibble for p < 32 and high
        // nibble for p >= 32.  This is the layout the validated prototype decodes.
        auto code_at = [](const uint8_t* qs, int p) -> uint8_t {
            const int sb = (p & 63) >> 4, j = p & 7;
            const uint8_t byte = qs[sb * 8 + j];
            return ((p >> 3) & 1) ? (uint8_t) (byte >> 4) : (uint8_t) (byte & 0x0F);
        };
        const uint8_t vb = code_at(qlo, kk_lo);
        const uint8_t vh = code_at(qhi, kk_hi);
        dst[j] = (uint8_t) (vb | (vh << 4));
    }
    const int blk_s = (g * 16) / kQK, sub = ((g * 16) % kQK) / 16;
    qs[idx] = srow[(long long) blk_s * kBlockBytes + sub];
}

// One launch over a group list: blockIdx.y walks the groups (grid-strided, as the engine's own expert
// kernels do), blockIdx.x the 32-column tiles.  One entry = one token, so only row 0 of the 8-row
// fragment carries data; the split-K staging matches the validated prototype byte for byte
// (cs[warp][row * 32 + col], 256 floats per warp, summed over the warps).
// STRATA_NVFP4_TC path C: the pack's experts.bin keeps ggml's block_nvfp4 order and the kernel gathers
// the fragment it needs in registers.  Nothing is written back, so the prefill MMQ (w4a8), the dp4a
// reference and the profile fill keep reading the same bytes they always read.
//
// Per lane and per group the 16 codes of a k-group live in ONE block_nvfp4: k = g*16..g*16+15, so the
// block is g/4 and the 16-value sub-block is g%4.  ggml keeps value j in the low nibble of
// qs[8*sb + j] and value j + 8 in the high one (nvfp4_avx2.cpp), and the fragment the mma wants is
// the korder permutation of those 16 codes as (j, j+8) nibble pairs - eight bytes built in registers.
// One launch over a group list: blockIdx.y walks the groups, blockIdx.x the 32-column tiles.  An entry
// covers `mpt` tokens: entry e owns tokens ent_tok[e] .. ent_tok[e] + mpt - 1 and writes rows
// ent_dst[e] .. ent_dst[e] + mpt - 1.  With mpt = 1 only row 0 of the 8-row fragment carries work, which
// is the decode case; with mpt = 8 all eight rows do, which is the prompt (MMQ) case.  The 8 rows of the
// fragment are exactly the mpt of the tensor-core tile, so a wider launch needs no extra weight pass -
// that is the whole point of MT in v100-skinny's terms.
template <int SPLITK>
__global__ void qpn2_experts(const unsigned long long* __restrict__ grp_ptr, size_t off, size_t rstride,
                             size_t tail_off, int tail_idx, const half* __restrict__ x,
                             const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                             const int32_t* __restrict__ ent_tok, const int32_t* __restrict__ ent_dst,
                             const int32_t* __restrict__ ent_base, const int32_t* __restrict__ ent_cnt,
                             const int32_t* __restrict__ ent_tail,
                             const float* __restrict__ tails, float* __restrict__ out, int K, int M, int mpt,
                             float scale_override, int ld_out, const float* __restrict__ row_scale) {
    __shared__ float cs[SPLITK > 1 ? SPLITK : 1][SPLITK > 1 ? 256 : 1];
    const int ng = *n_groups;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int tile = blockIdx.x;
    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
    const int G = K >> 4, Gq = G / SPLITK;
    const int g0 = warp * Gq;
    const half2 gm2 = __float2half2_rn(1.f);
    const float kDequantRebias = 16384.f;

    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) (uintptr_t) grp_ptr[g];
        const uint8_t* row = blob + off + (size_t) (tile * 32 + col) * rstride;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; ++e) {
            // The tail scales are per expert.  Decode reads them from the blob's own tail.  The prefill
            // gathers them into grp_tail, one 4-float block per GATHERED expert, so when one expert's
            // rows are split over several entries (more than `mpt` routed tokens) `ent_tail` says which
            // expert's block an entry uses.  Without ent_tail the entry index IS the expert index.
            const float es = tails ? tails[(size_t) (ent_tail ? ent_tail[e] : e) * 4 + tail_idx]
                                   : (tail_off ? ((const float*) (blob + tail_off))[tail_idx] : 1.0f);
            const float scale = es * scale_override * kDequantRebias;
            const int base = mpt > 1 ? (ent_base ? ent_base[e] : e * mpt) : e;
            const int ti = mpt > 1 ? base + r : e;
            const int t0 = ent_tok ? ent_tok[ti] : (mpt > 1 ? ti : e);
            int tok = mpt > 1 ? t0 : t0 + r;
            // An expert owns ent_base[e] .. ent_base[e] + ntok - 1 rows; rows past ntok must stay
            // silent or they would overwrite the next entry's.  ent_cnt carries ntok where the
            // caller knows it (the prefill does); otherwise every entry owns all mpt rows.
            const int nvalid = ent_cnt ? ent_cnt[e] : mpt;
            const bool valid = (r < mpt && r < nvalid && tok >= 0 && tok < M);
            // A row r carries token t0 + r; rows at or past mpt load zero so that the collective
            // MMA still executes on every lane (Volta deadlocks on an inactive lane) while the
            // rows it must not contribute stay empty.
            if (tok < 0 || tok >= M) tok = (t0 >= 0 && t0 < M) ? t0 : 0;
            float c[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) c[i] = 0.f;
            {
#pragma unroll 4
                // One block_nvfp4 is 36 bytes - four scale bytes, then 32 qs bytes - and serves FOUR
                // k-groups.  Reading it once and keeping the four sub-blocks in registers turns the
                // twelve weight requests per block into nine, and stops the scale byte being fetched
                // four times.  The arithmetic is identical to the per-k-group form: the same
                // STRATA_TC_PR permutation, the same dequant8_tm, the same MMA order.
                //
                // The loads stay 4-byte: the stride is 36, so a 16-byte uint4 would be misaligned on
                // every odd block and a uint2 on every other one.
#define STRATA_TC_PR(x) ((unsigned) (((x) & 0xFu) | ((((x) >> 16) & 0xFu) << 4) | ((((x) >> 8) & 0xFu) << 8) | ((((x) >> 24) & 0xFu) << 12)))
#define STRATA_TC_KG(W0, W1, SCB, GKI) do {                                            \
                    const unsigned w0 = (W0), w1 = (W1);                               \
                    const unsigned qA0 = STRATA_TC_PR(w0 & 0x0F0F0F0Fu);               \
                    const unsigned qA1 = STRATA_TC_PR(w1 & 0x0F0F0F0Fu);               \
                    const unsigned qB0 = STRATA_TC_PR((w0 >> 4) & 0x0F0F0F0Fu);        \
                    const unsigned qB1 = STRATA_TC_PR((w1 >> 4) & 0x0F0F0F0Fu);        \
                    const unsigned o0 = (qA0 & 0xFFu) | ((qA1 & 0xFFu) << 8) | ((qA0 & 0xFF00u) << 8) | ((qA1 & 0xFF00u) << 16); \
                    const unsigned o1 = (qB0 & 0xFFu) | ((qB1 & 0xFFu) << 8) | ((qB0 & 0xFF00u) << 8) | ((qB1 & 0xFF00u) << 16); \
                    const uint2 q2 = make_uint2(o0, o1);                               \
                    const half2 sc2 = __hmul2(e4m3_to_half2((uint8_t) (SCB)), gm2);    \
                    half2 b[8];                                                        \
                    dequant8_tm(q2.x, sc2, b + 0);                                     \
                    dequant8_tm(q2.y, sc2, b + 4);                                     \
                    const unsigned* B = reinterpret_cast<const unsigned*>(b);          \
                    const half* xrow = x + (size_t) tok * K;                           \
                    const uint4 a01 = valid ? *reinterpret_cast<const uint4*>(xrow + (GKI) * 16) : make_uint4(0u, 0u, 0u, 0u); \
                    const uint4 a23 = valid ? *reinterpret_cast<const uint4*>(xrow + (GKI) * 16 + 8) : make_uint4(0u, 0u, 0u, 0u); \
                    const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);      \
                    const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);      \
                    STRATA_TC_MMA8N8K4(c, A0[0], A0[1], B[0], B[1]);                   \
                    STRATA_TC_MMA8N8K4(c, A0[2], A0[3], B[2], B[3]);                   \
                    STRATA_TC_MMA8N8K4(c, A1[0], A1[1], B[4], B[5]);                   \
                    STRATA_TC_MMA8N8K4(c, A1[2], A1[3], B[6], B[7]);                   \
                } while (0)
                int gk = g0;
                const int gk_end = g0 + Gq;
                // head: k-groups before the first four-group boundary
                for (; gk < gk_end && (gk & 3) != 0; ++gk) {
                    const uint8_t* blk = row + (size_t) (gk >> 2) * kBlockBytes;
                    STRATA_TC_KG(*reinterpret_cast<const unsigned*>(blk + 4 + (gk & 3) * 8),
                                 *reinterpret_cast<const unsigned*>(blk + 8 + (gk & 3) * 8),
                                 __ldg(blk + (gk & 3)), gk);
                }
                // whole blocks: one 36-byte read, four k-groups
                for (; gk + 4 <= gk_end; gk += 4) {
                    const uint8_t* blk = row + (size_t) (gk >> 2) * kBlockBytes;
                    const unsigned sc4 = *reinterpret_cast<const unsigned*>(blk);
                    const unsigned q0 = *reinterpret_cast<const unsigned*>(blk + 4);
                    const unsigned q1 = *reinterpret_cast<const unsigned*>(blk + 8);
                    const unsigned q2w = *reinterpret_cast<const unsigned*>(blk + 12);
                    const unsigned q3 = *reinterpret_cast<const unsigned*>(blk + 16);
                    const unsigned q4 = *reinterpret_cast<const unsigned*>(blk + 20);
                    const unsigned q5 = *reinterpret_cast<const unsigned*>(blk + 24);
                    const unsigned q6 = *reinterpret_cast<const unsigned*>(blk + 28);
                    const unsigned q7 = *reinterpret_cast<const unsigned*>(blk + 32);
                    STRATA_TC_KG(q0, q1, sc4, gk + 0);
                    STRATA_TC_KG(q2w, q3, sc4 >> 8, gk + 1);
                    STRATA_TC_KG(q4, q5, sc4 >> 16, gk + 2);
                    STRATA_TC_KG(q6, q7, sc4 >> 24, gk + 3);
                }
                // tail
                for (; gk < gk_end; ++gk) {
                    const uint8_t* blk = row + (size_t) (gk >> 2) * kBlockBytes;
                    STRATA_TC_KG(*reinterpret_cast<const unsigned*>(blk + 4 + (gk & 3) * 8),
                                 *reinterpret_cast<const unsigned*>(blk + 8 + (gk & 3) * 8),
                                 __ldg(blk + (gk & 3)), gk);
                }
#undef STRATA_TC_KG
#undef STRATA_TC_PR
            }
            // ntok = the rows this entry really owns.  With ent_base (mpt > 1) that is the gap to the
            // next entry s base, so an expert with fewer than mpt routed tokens writes only its own
            // rows instead of smearing into the next entry s destinations.
            const int ntok = ent_cnt ? ent_cnt[e] : ((mpt > 1 && ent_base) ? (ent_base[e + 1] - ent_base[e]) : mpt);
            // d0 is the base output row of THIS ENTRY: the mma rows rr then offset from it, so an
            // entry's mpt destinations must be consecutive (they are e*mpt .. e*mpt+mpt-1 here).
            const int dbase = mpt > 1 ? base : e;
            const int d0 = ent_dst ? ent_dst[dbase] : dbase;
            if (SPLITK == 1) {
                if (warp == 0) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                        if (rr >= ntok) continue;
                        const int colo = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                        const int ostr = ld_out > 0 ? ld_out : (int) gridDim.x * 32;
                        // row_scale carries back the 2^e the quantizer divided this row by (see
                        // q81_to_half_kernel).  The activation row of entry row rr is d0 + rr, the output row.
                        const float rs = row_scale ? row_scale[d0 + rr] : 1.f;
                        out[(size_t) (d0 + rr) * (size_t) ostr + (size_t) tile * 32 + qp * 8 + colo] = c[i] * scale * rs;
                    }
                }
                continue;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                cs[warp][rr * 32 + qp * 8 + cc] = c[i];
            }
            __syncthreads();
            for (int e2 = threadIdx.x; e2 < 8 * 32; e2 += blockDim.x) {
                const int rr = e2 >> 5, cc2 = e2 & 31;
                if (rr >= ntok) continue;
                float v = 0.f;
#pragma unroll
                for (int w = 0; w < SPLITK; ++w) v += cs[w][e2];
                const int ostr2 = ld_out > 0 ? ld_out : (int) gridDim.x * 32;
                const float rs2 = row_scale ? row_scale[d0 + rr] : 1.f;
                out[(size_t) (d0 + rr) * (size_t) ostr2 + (size_t) tile * 32 + cc2] = v * scale * rs2;
            }
            __syncthreads();
        }
    }
}
// block_q8_1 as ggml lays it out: a half2 (d, s) then 32 int8 values.
struct Q81 { half2 ds; int8_t qs[32]; };



// q8_1 blocks to halves, once per call: the form mma.sync consumes.  2.4 us per call on a V100 for
// these shapes, against a verification pass of tens of milliseconds.
// q8_1 blocks to halves WITHOUT losing an activation past fp16's 65504.  The real prompt path carries
// outliers far above it ('the engine produced non-finite logits'), and a plain dequantize saturates
// them to inf, which then poisons the whole expert.  Each ROW is scaled by a power of two `2^e` chosen
// so its largest |q*d| fits: dividing and re-multiplying by a power of two is exact in binary floating
// point (bar subnormals), so the product the mma sees is bit-identical to the unscaled one - only the
// range moves.  `row_scale` (one float per row) carries `2^e` back to the epilogue.
__global__ void q81_to_half_kernel(const Q81* __restrict__ xq, half* __restrict__ x, int n_in, int ncols,
                                   float* __restrict__ row_scale) {
    // one block per row: reduce the row's magnitude, then write its scaled halves
    __shared__ float smax[256];
    for (int col = blockIdx.x; col < ncols; col += gridDim.x) {
        const Q81* base = xq + (size_t) col * (n_in / 32);
        float mx = 0.f;
        for (int kb = threadIdx.x; kb < n_in / 32; kb += blockDim.x) {
            const float d = __low2float(base[kb].ds);
            const int8_t* q = base[kb].qs;
#pragma unroll
            for (int j = 0; j < 32; ++j) mx = fmaxf(mx, fabsf((float) q[j] * d));
        }
        smax[threadIdx.x] = mx;
        __syncthreads();
        for (int st = blockDim.x / 2; st > 0; st >>= 1) {
            if (threadIdx.x < st) smax[threadIdx.x] = fmaxf(smax[threadIdx.x], smax[threadIdx.x + st]);
            __syncthreads();
        }
        const float rowmax = smax[0];
        // the smallest power of two that brings the row under 30000 (half the fp16 ceiling, for headroom)
        float sc = 1.f;
        if (rowmax > 30000.f) {
            int e = 0;
            while (rowmax / sc > 30000.f && e < 60) { sc *= 2.f; ++e; }
        }
        const float inv = 1.f / sc;
        if (row_scale) row_scale[col] = sc;
        for (int kb = threadIdx.x; kb < n_in / 32; kb += blockDim.x) {
            const float d = __low2float(base[kb].ds) * inv;
            const int8_t* q = base[kb].qs;
#pragma unroll
            for (int j = 0; j < 32; ++j) x[(size_t) col * n_in + kb * 32 + j] = __float2half((float) q[j] * d);
        }
        __syncthreads();
    }
}

}  // namespace

bool native_nvfp4_tc_available(int cc) { return cc >= 70 && cc < 75; }

size_t native_nvfp4_tc_prepack_bytes(int64_t nrows, int64_t K) {
    return (size_t) (nrows * K / kQK) * kBlockBytes;
}

void native_nvfp4_tc_prepack_expert(void* d_blob, void* d_scratch, int64_t n_embd, int64_t n_ff, void* stream) {
    // Path C: the tensor-core kernel gathers its fragment out of ggml's block_nvfp4 order in registers,
    // so nothing is permuted in the arena.  That keeps the prefill MMQ (w4a8), the dp4a reference and
    // the profile fill reading the bytes they have always read, and makes a double fill harmless.
    (void) d_blob;
    (void) d_scratch;
    (void) n_embd;
    (void) n_ff;
    (void) stream;
}

void native_nvfp4_tc_prepack_expert_legacy(void* d_blob, void* d_scratch, int64_t n_embd, int64_t n_ff, void* stream) {
    if (n_embd % 32 || n_ff % 32) throw std::invalid_argument("native_nvfp4_tc_prepack_expert: dims must be multiples of 32");
    auto st = (cudaStream_t) stream;
    uint8_t* blob = as<uint8_t>(d_blob);
    uint8_t* scr = as<uint8_t>(d_scratch);
    const size_t gu = (size_t) n_ff * (size_t) (n_embd / kQK) * kBlockBytes;
    const size_t dn = (size_t) n_embd * (size_t) (n_ff / kQK) * kBlockBytes;
    const int threads = 256;
    auto region = [&](size_t off, size_t bytes, int nrows, int K) {
        const long long n = (long long) (nrows / 32) * (K / 16) * 32;
        uint8_t* qc = scr + off;
        uint8_t* qsv = qc + codes_bytes(bytes);
        prepack_kernel<<<(unsigned) ((n + threads - 1) / threads), threads, 0, st>>>(blob + off, qc, qsv, nrows, K);
    };
    region(0, gu, (int) n_ff, (int) n_embd);
    region(gu, gu, (int) n_ff, (int) n_embd);
    region(2 * gu, dn, (int) n_embd, (int) n_ff);
    const cudaError_t me = cudaMemcpyAsync(blob, scr, gu * 2 + dn, cudaMemcpyDeviceToDevice, st);
    if (me != cudaSuccess) { std::fprintf(stderr, "native_nvfp4_tc_prepack_expert: %s\n", cudaGetErrorString(me)); cudaGetLastError(); }
}

// row_scale scatter: q81_to_half_kernel produces one scale per ACTIVATION row (token), but the
// projection's epilogue reads row_scale by OUTPUT row.  dst[edst[e]] = src[etok ? etok[e] : e]
// bridges the two; without it an outlier row stays divided by 2^e and the expert output is wrong.
__global__ void rs_scatter_kernel(float* __restrict__ dst, const float* __restrict__ src,
                                  const int32_t* __restrict__ edst, const int32_t* __restrict__ etok, int n) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    dst[edst[e]] = src[etok ? etok[e] : e];
}

// Bounded on a call's OWN entries: [grp_start[0], grp_start[*n_groups]), read on the device as
// swiglu_q8_1_entries_kernel does.  Entries past the live ones carry stale ent_dst/ent_tok, and a
// stale ent_dst can name a VALID output row - the scatter would then stamp a power of two computed
// from junk onto a correct expert.  That is the failure this bound closes.
__global__ void rs_scatter_entries_kernel(float* __restrict__ dst, const float* __restrict__ src,
                                          const int32_t* __restrict__ ent_dst, const int32_t* __restrict__ ent_tok,
                                          const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups) {
    const int lo = grp_start[0], hi = grp_start[*n_groups];
    for (int e = lo + blockIdx.x * blockDim.x + threadIdx.x; e < hi; e += gridDim.x * blockDim.x)
        dst[ent_dst ? ent_dst[e] : e] = src[ent_tok ? ent_tok[e] : e];
}

void native_nvfp4_tc_rs_scatter(float* dst, const float* src, const int32_t* ent_dst,
                                const int32_t* ent_tok, int n, void* stream) {
    // keep the old entry-range signature for the orthogonal callers that have no group list
    if (n <= 0) return;
    rs_scatter_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(dst, src, ent_dst, ent_tok, n);
}

void native_nvfp4_tc_rs_scatter_entries(float* dst, const float* src, const int32_t* ent_dst,
                                        const int32_t* ent_tok, const int32_t* grp_start,
                                        const int32_t* n_groups, void* stream) {
    rs_scatter_entries_kernel<<<32, 256, 0, (cudaStream_t) stream>>>(dst, src, ent_dst, ent_tok, grp_start, n_groups);
}

// q81_to_half over a call's OWN entries.  The body is q81_to_half_kernel's, unchanged; only the
// row range moves from the whole buffer to [grp_start[0], grp_start[*n_groups]).
__global__ void q81_to_half_entries_kernel(const Q81* __restrict__ xq, half* __restrict__ x, int n_in,
                                           const int32_t* __restrict__ grp_start,
                                           const int32_t* __restrict__ n_groups, float* __restrict__ row_scale) {
    __shared__ float smax[256];
    const int lo = grp_start[0], hi = grp_start[*n_groups];
    const int ncols = hi - lo;
    for (int c = blockIdx.x; c < ncols; c += gridDim.x) {
        const int col = lo + c;
        const Q81* base = xq + (size_t) col * (n_in / 32);
        float mx = 0.f;
        for (int kb = threadIdx.x; kb < n_in / 32; kb += blockDim.x) {
            const float d = __low2float(base[kb].ds);
            const int8_t* q = base[kb].qs;
#pragma unroll
            for (int j = 0; j < 32; ++j) mx = fmaxf(mx, fabsf((float) q[j] * d));
        }
        smax[threadIdx.x] = mx;
        __syncthreads();
        for (int st = blockDim.x / 2; st > 0; st >>= 1) {
            if (threadIdx.x < st) smax[threadIdx.x] = fmaxf(smax[threadIdx.x], smax[threadIdx.x + st]);
            __syncthreads();
        }
        const float rowmax = smax[0];
        float sc = 1.f;
        if (rowmax > 30000.f) { int e = 0; while (rowmax / sc > 30000.f && e < 60) { sc *= 2.f; ++e; } }
        const float inv = 1.f / sc;
        if (row_scale && threadIdx.x == 0) row_scale[col] = sc;
        for (int kb = threadIdx.x; kb < n_in / 32; kb += blockDim.x) {
            const float d = __low2float(base[kb].ds) * inv;
            const int8_t* q = base[kb].qs;
#pragma unroll
            for (int j = 0; j < 32; ++j) x[(size_t) col * n_in + kb * 32 + j] = __float2half((float) q[j] * d);
        }
        __syncthreads();
    }
}

void native_nvfp4_tc_quantize_activations_entries(const void* x_q8_1, void* x_half, int64_t n_in,
                                                  const int32_t* grp_start, const int32_t* n_groups,
                                                  void* stream, float* row_scale) {
    q81_to_half_entries_kernel<<<256, 256, 0, (cudaStream_t) stream>>>(
        as<const Q81>(x_q8_1), as<half>(x_half), (int) n_in, grp_start, n_groups, row_scale);
}

void native_nvfp4_tc_quantize_activations(const void* x_q8_1, void* x_half, int64_t n_in, int ncols, void* stream,
                                          float* row_scale) {
    const unsigned blocks = (unsigned) (ncols < 2048 ? (ncols > 0 ? ncols : 1) : 2048);
    q81_to_half_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        as<const Q81>(x_q8_1), as<half>(x_half), (int) n_in, ncols, row_scale);
}

void native_nvfp4_tc_run(const unsigned long long* grp_ptr, size_t off, size_t matrix_bytes, size_t tail_off,
                         int tail_idx, const void* x_half, const int32_t* grp_start, const int32_t* n_groups,
                         const int32_t* ent_tok, const int32_t* ent_dst, float* out, int64_t K, int64_t n_ff,
                         int M, int mpt, int n_dst_stride, int splitk, int grid_groups, void* stream,
                         const int32_t* ent_base, const int32_t* ent_cnt, const int32_t* ent_tail,
                         const float* tails, const float* row_scale) {
    const half* xh = (const half*) x_half;
    const dim3 grid(unsigned(n_ff / 32), unsigned(grid_groups > 0 ? grid_groups : 1));
    auto st = (cudaStream_t) stream;
    const size_t cb = codes_bytes(matrix_bytes);
    // path C: the blob keeps ggml order, so a row of the matrix is matrix_bytes / n_ff bytes
    const size_t rstride = (size_t) (matrix_bytes / (size_t) (n_ff > 0 ? n_ff : 1));
    // n_dst_stride > 0 : row stride of out (the prefill writes into ld_dst = 1280 buffers); 0 = the
    // decode layout, gridDim.x * 32 columns.
    switch (splitk) {
    case 1:  qpn2_experts<1><<<grid, 32, 0, st>>>(grp_ptr, off, rstride, tail_off, tail_idx, xh, grp_start, n_groups,
                                                  ent_tok, ent_dst, ent_base, ent_cnt, ent_tail, tails, out, (int) K, M, mpt, 1.0f, n_dst_stride, row_scale); break;
    case 4:  qpn2_experts<4><<<grid, 4 * 32, 0, st>>>(grp_ptr, off, rstride, tail_off, tail_idx, xh, grp_start, n_groups,
                                                      ent_tok, ent_dst, ent_base, ent_cnt, ent_tail, tails, out, (int) K, M, mpt, 1.0f, n_dst_stride, row_scale); break;
    default: qpn2_experts<8><<<grid, 8 * 32, 0, st>>>(grp_ptr, off, rstride, tail_off, tail_idx, xh, grp_start, n_groups,
                                                      ent_tok, ent_dst, ent_base, ent_cnt, ent_tail, tails, out, (int) K, M, mpt, 1.0f, n_dst_stride, row_scale); break;
    }
}

}  // namespace strata::kernels
namespace strata::kernels {
// Dedicated activation buffer for the tensor-core path: the shared expert scratch ends right
// where the q8_1 blocks end, so x_half cannot live there (it overflowed by cap_entries*n_embd*2).
void* native_nvfp4_tc_xhalf(int dev, size_t bytes) {
    static std::vector<void*> buf;
    static std::vector<size_t> cap;
    if (dev < 0) dev = 0;
    if ((size_t) dev >= buf.size()) { buf.resize((size_t) dev + 1, nullptr); cap.resize((size_t) dev + 1, 0); }
    if (buf[(size_t) dev] != nullptr && cap[(size_t) dev] >= bytes) return buf[(size_t) dev];
    if (buf[(size_t) dev] != nullptr) cudaFree(buf[(size_t) dev]);
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) { cudaGetLastError(); buf[(size_t) dev] = nullptr; cap[(size_t) dev] = 0; return nullptr; }
    buf[(size_t) dev] = p; cap[(size_t) dev] = bytes;
    return p;
}
}  // namespace strata::kernels
