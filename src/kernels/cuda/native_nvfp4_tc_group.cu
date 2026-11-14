// native_nvfp4_tc_group.cu - the prefill's group entry point for the Volta NVFP4 tensor-core path.
//
// The prefill gathers a group of experts into MMQ's group buffers (`gather_native` copies each blob
// in ggml order), which is exactly the layout native_nvfp4_tc_run reads.  One call below does a
// group's gate/up stage - gate, up, SwiGLU, and the dequantized halves the down projection consumes
// - and the caller issues the down after it.
//
// Row addressing: an entry's rows are ent_base[e] .. ent_base[e] + ent_cnt[e] - 1, and a row's
// activations live at x_half[row * K] - the prefill's row order, not the token order, so nothing is
// gathered twice.  `tokens` stays null and the kernel's identity form (token = row) addresses it.
// A gathered expert with more than eight routed rows becomes several entries, all sharing its blob
// (so ent_tail names the expert whose tail block carries its scales).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include "strata/kernels/native_nvfp4_tc.hpp"
#include "strata/kernels/q8_1_finite.hpp"

namespace strata::kernels {
namespace {

// ggml's block_q8_1: a half2 (d, s) then 32 int8 values.  q8_1_finite.hpp owns the scale and the
// quantizer; this is only the container, and its size is asserted because nothing reads the blocks
// on this path (a wrong size would otherwise go unnoticed until the halves came out wrong).
struct Q81 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q81) == 36, "block_q8_1 is 4 + 32 bytes");

// SwiGLU over a group's GU rows (gate at [0, n_ff), up at [n_ff, 2 * n_ff) of each row).  `h` gets the
// raw value; the halves the down projection's mma consumes are written by mid_quant_kernel below, in a
// second pass, because the scale that keeps them inside fp16 is a per-ROW quantity and a warp only
// sees one 32-value block.
__global__ void swiglu_half_kernel(const float* __restrict__ gu, int gu_ld, float* __restrict__ h,
                                   int n_ff, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long long row = i / n_ff, col = i % n_ff;
    const float g = gu[row * gu_ld + col];
    const float u = gu[row * gu_ld + n_ff + col];
    // the product swiglu_q8_1_entries_kernel forms: rounded on its own, never contracted into the
    // block sum's first add
    h[i] = __fmul_rn(g / (1.0f + __expf(-g)), u);
}

// `h` (fp32) to the halves the down projection multiplies, with the same q8_1 blocks q8_1_store forms
// (one warp per 32 values, the same finite scale and clamp) and then divided by a per-ROW power of two.
// The real prompt path carries SwiGLU outputs past fp16's 65504; a plain dequantize saturates them to
// inf and poisons the expert.  Dividing by 2^e and multiplying it back in the epilogue is exact in
// binary floating point, so the product the mma sees is the unscaled one - only the range moves.
__global__ void mid_quant_kernel(const float* __restrict__ h, half* __restrict__ xh, int n_ff, long long n,
                                 float* __restrict__ row_scale) {
    // one block per row: the row's largest quantized value, then the halves
    __shared__ float smax[256];
    const long long rows = n / n_ff;
    for (long long row = blockIdx.x; row < rows; row += gridDim.x) {
        const float* hrow = h + row * n_ff;
        float mx = 0.f;
        for (int c = threadIdx.x; c < n_ff; c += blockDim.x) mx = fmaxf(mx, fabsf(hrow[c]));
        smax[threadIdx.x] = mx;
        __syncthreads();
        for (int st = blockDim.x / 2; st > 0; st >>= 1) {
            if (threadIdx.x < st) smax[threadIdx.x] = fmaxf(smax[threadIdx.x], smax[threadIdx.x + st]);
            __syncthreads();
        }
        // the smallest power of two that brings the row under 30000 (half the fp16 ceiling)
        float sc = 1.f;
        if (smax[0] > 30000.f) { int e = 0; while (smax[0] / sc > 30000.f && e < 60) { sc *= 2.f; ++e; } }
        const float inv = 1.f / sc;
        if (row_scale) row_scale[row] = sc;
        // the row's q8_1 blocks, value by value (n_ff % 32 == 0 keeps a block inside one row)
        for (int c0 = threadIdx.x * 32; c0 + 32 <= n_ff; c0 += blockDim.x * 32) {
            const float* w = hrow + c0;
            float a = 0.f;
#pragma unroll
            for (int j = 0; j < 32; ++j) a = fmaxf(a, fabsf(w[j]));
            const float d = q8_1_finite(a / 127.0f) * inv;
            for (int j = 0; j < 32; ++j) {
                const int8_t q = q8_1_quant(w[j], d / inv, a);
                xh[row * n_ff + c0 + j] = __float2half(d * (float) q);
            }
        }
        __syncthreads();
    }
}

}  // namespace

// STRATA_TC_TRACE=1: name the stage that faulted.  A kernel fault is sticky, so without a sync
// between the stages the next one reports the same error and the culprit stays anonymous.
static void tc_stage(const char* what, cudaStream_t st) {
    if (std::getenv("STRATA_TC_TRACE") == nullptr) return;
    const cudaError_t e = cudaStreamSynchronize(st);
    std::fprintf(stderr, "[tc-stage] %s : %s\n", what, cudaGetErrorString(e));
    if (e != cudaSuccess) cudaGetLastError();
}

void native_nvfp4_tc_group_gu(const unsigned long long* grp_ptr, size_t off, size_t matrix_bytes,
                              size_t tail_off, const void* x_half, const int32_t* grp_start,
                              const int32_t* n_groups_dev, const int32_t* ent_base, const int32_t* ent_cnt,
                              const int32_t* ent_tail, const float* tails,
                              float* gu, int gu_ld, float* h, void* x_mid,
                              int64_t K, int64_t n_ff, int M, int mpt, int splitk, int grid_groups,
                              int64_t row0, int64_t nrows, void* stream,
                              const float* row_scale, float* mid_scale) {
    auto st = (cudaStream_t) stream;
    // gate then up: two weight passes, into the two halves of the group's GU rows
    // ent_dst stays null: ent_base already carries each entry's first OUTPUT row, and the kernel adds
    // the mma row index rr to it.  Passing ent_base as ent_dst made the kernel index ent_base BY a row
    // number (ent_base[ent_base[e]]), i.e. read past the table and write to an arbitrary row - the
    // prompt path's cublasGemmEx status 13.
    native_nvfp4_tc_run(grp_ptr, off, matrix_bytes, tail_off, 0, x_half, grp_start, n_groups_dev, nullptr,
                        nullptr, gu, K, n_ff, M, mpt, gu_ld, splitk, grid_groups, stream,
                        ent_base, ent_cnt, ent_tail, tails, row_scale);
    tc_stage("gate", st);
    native_nvfp4_tc_run(grp_ptr, off + matrix_bytes, matrix_bytes, tail_off, 1, x_half, grp_start, n_groups_dev,
                        nullptr, nullptr, gu + 640, K, n_ff, M, mpt, gu_ld, splitk, grid_groups, stream,
                        ent_base, ent_cnt, ent_tail, tails, row_scale);
    tc_stage("up", st);
    // SwiGLU, then the down's halves.  `h` and `x_mid` both carry n_ff values per ROW, so the group's
    // rows are an offset of row0 * n_ff in either.
    const long long n = (long long) nrows * n_ff;
    swiglu_half_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(
        gu + row0 * gu_ld, gu_ld, h + row0 * n_ff, (int) n_ff, n);
    tc_stage("swiglu", st);
    const unsigned mblocks = (unsigned) (nrows < 2048 ? (nrows > 0 ? nrows : 1) : 2048);
    mid_quant_kernel<<<mblocks, 256, 0, st>>>(h + row0 * n_ff, (half*) x_mid + row0 * n_ff, (int) n_ff, n,
                                              mid_scale ? mid_scale + row0 : nullptr);
    tc_stage("mid_quant", st);
}

}  // namespace strata::kernels
