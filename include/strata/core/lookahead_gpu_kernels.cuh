// include/strata/core/lookahead_gpu_kernels.cuh - the GPU predictor kernels (v100opt lagpu).
//
// A verbatim port of the measured microbenchmark bench/lookahead_gpu/lookahead_bench.cu (variant B
// GEMV + the generic boundary GEMV), so the parity test and the engine compile the SAME kernels.
// No tensor cores, no BF16 arithmetic (a shift decodes each weight), no fast math, no grid sync,
// no global barriers.  One warp per (expert, row); the fp32 input is read through float4 when D is
// a multiple of 4, scalar otherwise (the boundary shapes).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata { namespace core {

using la_bf16 = uint16_t;

__host__ __device__ static inline float la_bf16_to_f32(la_bf16 v) {
    union { uint32_t u; float f; } cv;
    cv.u = (uint32_t) v << 16;
    return cv.f;
}

__device__ __forceinline__ float la_dot_warp(const la_bf16* __restrict__ wr, const float* __restrict__ hr,
                                             int D, int lane)
{
    float acc = 0.f;
    if ((D & 3) == 0) {
        const float4* hr4 = (const float4*) hr;
        int nv = D >> 2;
        for (int v = lane; v < nv; v += 32) {
            float4 x = hr4[v];
            int b = v * 4;
            acc += la_bf16_to_f32(wr[b + 0]) * x.x;
            acc += la_bf16_to_f32(wr[b + 1]) * x.y;
            acc += la_bf16_to_f32(wr[b + 2]) * x.z;
            acc += la_bf16_to_f32(wr[b + 3]) * x.w;
        }
    } else {
        for (int d = lane; d < D; d += 32) acc += la_bf16_to_f32(wr[d]) * hr[d];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    return acc;
}

// Variant B, horizon fixed to 1 in the engine: one launch, warp per (expert,row), out row-major.
__global__ void la_gemv_kernel(const la_bf16* __restrict__ w, const float* __restrict__ h,
                               float* __restrict__ logits, int N, int D, int rows)
{
    int wid  = blockIdx.x * (blockDim.x >> 5) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    int row  = wid / N;
    int e    = wid % N;
    if (row >= rows) return;
    float acc = la_dot_warp(w + (size_t) e * D, h + (size_t) row * D, D, lane);
    if (lane == 0) logits[(size_t) row * N + e] = acc;
}

// Generic boundary kernel (the bench's gemv_generic_kernel): one thread per (row, expert), any N, D.
__global__ void la_gemv_generic_kernel(const la_bf16* __restrict__ w, const float* __restrict__ h,
                                       float* __restrict__ logits, int N, int D, int rows)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * N) return;
    int row = idx / N, e = idx % N;
    const la_bf16* wr = w + (size_t) e * D;
    const float* hr = h + (size_t) row * D;
    float acc = 0.f;
    for (int d = 0; d < D; d++) acc += la_bf16_to_f32(wr[d]) * hr[d];
    logits[(size_t) row * N + e] = acc;
}

static const int LA_WARPS = 8;        // 256 threads per block: the bench's AW; never a full-card grid
static const int LA_MAX_ROWS = 8;     // RouterLookahead caps a prediction at 8 tokens
static const int LA_TOPK_WARPS = 32;  // the bench's TW: 1024 threads per top-k block (the sm_70 max)
static const int LA_MAX_K = 64;       // the bench's fixed production top-K bound (K <= 64)

__device__ __forceinline__ float la_neginf() { return __int_as_float(0xFF800000); }

// Shared block top-K. Selection order: value desc, id asc. Deterministic.
// A verbatim port of the measured microbenchmark's block_topk_d (bench/lookahead_gpu variant D):
// all (logit,id) stay in shared memory, an extracted element is masked with a `taken` bitmask (no
// -inf rewrite of the whole list), a per-warp parallel max reduction plus a block combine.  No fast
// math, no tensor cores, no grid sync, no global barriers.  NaN: `ov > best_v` is false for a NaN, so
// a NaN is never selected as a top-K value (the bench's documented shared behavior).
__device__ __forceinline__ void la_block_topk_d(float* logits, int N, int K,
                                                int* out_ids, float* out_vals,
                                                float* aux, bool write_vals)
{
    const int nwarps = (int)(blockDim.x >> 5);
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    uint32_t* taken_mask = (uint32_t*)aux;
    float* s_best = (float*)(aux + 16);
    int*   s_idx  = (int*)(aux + 16 + LA_TOPK_WARPS);
    float* s_val  = aux + 16 + LA_TOPK_WARPS + LA_TOPK_WARPS;
    int*   s_ch   = (int*)(aux + 16 + LA_TOPK_WARPS + LA_TOPK_WARPS + 1);

    for(int k=0; k<K; k++){
        if(lane==0) s_idx[wid] = -1;
        float best_v = la_neginf();
        int best_i = -1;

        if(tid < N){
            int mask_idx = tid >> 5;
            int bit_idx = tid & 31;
            uint32_t mask = taken_mask[mask_idx];
            if(!(mask & (1u << bit_idx))){
                best_v = logits[tid];
                best_i = tid;
            }
        }

        #pragma unroll
        for(int off=16; off>0; off>>=1){
            float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            int oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if(oi >= 0){
                if(best_i < 0 || ov > best_v || (ov == best_v && oi < best_i)){
                    best_v = ov;
                    best_i = oi;
                }
            }
        }

        if(lane == 0 && best_i >= 0){
            s_best[wid] = best_v;
            s_idx[wid] = best_i;
        }
        __syncthreads();

        if(tid == 0){
            float bv = la_neginf(); int bi = -1;
            for(int w2=0; w2<nwarps; w2++){
                if(s_idx[w2] >= 0){
                    float v = s_best[w2];
                    if(bi < 0 || v > bv || (v == bv && s_idx[w2] < bi)){
                        bv = v; bi = s_idx[w2];
                    }
                }
            }
            *s_ch = bi;
            if(bi >= 0){
                s_val[0] = bv;
                taken_mask[bi >> 5] |= (1u << (bi & 31));
            }
        }
        __syncthreads();

        int chosen = *s_ch;
        if(lane == 0){
            out_ids[k] = chosen;
            if(write_vals) out_vals[k] = s_val[0];
        }
    }
}

// The device top-k of one prediction: one block per row (horizon 1 in the engine), the logits the GEMV
// just wrote, ids (+ values when asked) out.  Shared: N logits + 96 aux floats, exactly the bench's
// shared_bytes_for(N) sizing.  The engine's fixed production shape is N=512, K <= LA_MAX_K.
__global__ void la_topk_d_kernel(const float* __restrict__ logits_in,
                                 int* __restrict__ ids, float* __restrict__ vals,
                                 int N, int rows, int kmax)
{
    extern __shared__ float s[];
    const int row = blockIdx.x;
    if(row >= rows) return;
    float* logits_s = s;
    float* aux = s + N;

    const float* src = logits_in + (size_t) row * N;
    for(int i = threadIdx.x; i < N; i += blockDim.x) logits_s[i] = src[i];
    if(threadIdx.x < 16) ((uint32_t*) aux)[threadIdx.x] = 0;
    __syncthreads();

    int* out_ids = ids + (size_t) row * kmax;
    float* out_vals = vals ? vals + (size_t) row * kmax : nullptr;
    la_block_topk_d(logits_s, N, kmax, out_ids, out_vals, aux, vals != nullptr);
}

}}  // namespace strata::core
