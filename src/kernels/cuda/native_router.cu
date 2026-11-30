// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "strata/kernels/native_router.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
__launch_bounds__(256, 1)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights) {
    // Preserve the pinned 32x8 block geometry; only row zero is active here.
    // blockIdx.x = the token (a multi-token launch; 0 for the single one)
    logits += (size_t) blockIdx.x * 512; ids += (size_t) blockIdx.x * 10; weights += (size_t) blockIdx.x * 10;
    if (threadIdx.y != 0) return;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    __syncthreads();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            const int win_i = expert >> 5;
#pragma unroll
            for (int i = 0; i < 16; ++i)
                if (i == win_i) values[i] = -INFINITY;
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
__launch_bounds__(256, 1)
__global__ void route_multi(const float* __restrict__ logits, int32_t* __restrict__ ids,
                            float* __restrict__ weights, int n_tok) {
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * 512; ids += (size_t) tk * 10; weights += (size_t) tk * 10;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            const int win_i = expert >> 5;
#pragma unroll
            for (int i = 0; i < 16; ++i)
                if (i == win_i) values[i] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
// The same contract for other (experts, top-k) shapes - Qwen3.6-35B-A3B's 256 / 8 - one warp per token, n_tok tokens
// (8 per block).  The 512 / 10 path keeps its own kernels above (the Flash-Next bits), this template is only used
// for the other shapes.
template <int NE, int K>
__launch_bounds__(256, 1)
__global__ void route_topk(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                           int n_tok) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * NE; ids += (size_t) tk * K; weights += (size_t) tk * K;
    const int lane = threadIdx.x;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < V; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            const int win_i = expert >> 5;
#pragma unroll
            for (int i = 0; i < V; ++i)
                if (i == win_i) values[i] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < K) weights[lane] = selected * inverse_selected_sum;
}
bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}
void native_router_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_router_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream) {
    if (!stream || !valid(logits, 512 * 4) || !valid(ids, 10 * 4) || !valid(weights, 10 * 4)
        || overlap(logits, 512 * 4, ids, 10 * 4) || overlap(logits, 512 * 4, weights, 10 * 4)
        || overlap(ids, 10 * 4, weights, 10 * 4))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
    route<<<1, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 512 * 4) || !valid(ids, (size_t) n_tok * 10 * 4) ||
        !valid(weights, (size_t) n_tok * 10 * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,512]/[n,10] buffers");
    route_multi<<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
// C2+C3 (spec-c2c3, opt-in STRATA_ROUTER_FUSE=1, default OFF): ONE kernel for the whole per-window router chain -
// the top-10 (native_router_top10_multi), the residency plan (resident_plan_kernel) and the doorbell publish
// (doorbell_publish_res_kernel) - so a layer's window drops two GPU nodes.  One block of dim3(32,8) = 8 warps:
// warp y runs token y's top-10 with route_multi's arithmetic exactly (this file is compiled with the same
// --use_fast_math, so expf rounds the same way); the plan phase then runs resident_plan_kernel's grouping and
// scan over the ids just written (warps 0..3 = its 128 threads, its own barriers replaced by the block's), and
// the doorbell phase publishes ids, the MoE input rows when any expert is non-resident, and ONLY THEN the fanion:
// every data store, then __threadfence_system(), then the volatile seq increment.  A waitA / wait_flag_ge reader
// therefore sees the flag rise strictly after the data it gates on, exactly as in the three-kernel chain.
// The window is at most kVerifyMaxT = 8 tokens, so the 8 warps cover every token and 1 block covers every plan
// entry (8 * 10 = 80 <= kResidentPlanMax = 128).  CUDA only: the call site keeps the old chain on HIP.
__launch_bounds__(256, 1)
__global__ void router_top10_plan_bell_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                              float* __restrict__ weights, int n_tok, int n_entries,
                                              const int32_t* __restrict__ res, int n_expert,
                                              const uint8_t* cache_base, const unsigned long long* slot_off,
                                              long long blob, int32_t* __restrict__ pl, long long capx,
                                              uint32_t* skip, uint32_t ring, const float* __restrict__ x,
                                              int64_t nx, float* x_out, int32_t* __restrict__ ids_out, uint32_t* seq) {
    constexpr int PLAN_THREADS = 128;   // kResidentPlanMax (verify_kernels.cu)
    const int lane = threadIdx.x;
    const int tid = (int) threadIdx.x + (int) threadIdx.y * 32;   // 0..255; warps 0..3 are the plan's 128 threads
    const int tk = (int) threadIdx.y;                             // the token this warp routes (blockIdx.x == 0)
    __shared__ int32_t s_ids[PLAN_THREADS];
    __shared__ int32_t s_excl[PLAN_THREADS];
    __shared__ int32_t s_wsum[4];
    __shared__ int s_bad;
    __shared__ int s_missw[8];
    if (tid == 0) s_bad = 0;
    __syncthreads();

    // 1) top-10: exactly route_multi's arithmetic for this token (bitwise: same file, same flags, same shuffles).
    if (tk < n_tok) {
        const float* lg = logits + (size_t) tk * 512;
        int32_t* id = ids + (size_t) tk * 10;
        float* w = weights + (size_t) tk * 10;
        float values[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) values[i] = lg[lane + i * 32];
        __syncwarp();
        float maximum = -INFINITY;
#pragma unroll
        for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
        maximum = warp_max(maximum);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            values[i] = expf(values[i] - maximum);
            sum += values[i];
        }
        const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            values[i] *= reciprocal;
            if (__isnanf(values[i])) values[i] = -FLT_MAX;
        }
        float selected = 0.0f, selected_sum = 0.0f;
        for (int rank = 0; rank < 10; ++rank) {
            float best = values[0];
            int expert = lane;
#pragma unroll
            for (int i = 1; i < 16; ++i) {
                if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
            }
#pragma unroll
            for (int mask = 16; mask; mask >>= 1) {
                const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
                const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
                if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
            }
            if ((expert & 31) == lane) {
                const int win_i = expert >> 5;
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    if (i == win_i) values[i] = -INFINITY;
                id[rank] = expert;
                selected_sum += best;   // by WINNING EXPERT lane, as route_multi does
            }
            if (rank == lane) selected = best;
        }
        selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
        const float inverse_selected_sum = 1.0f / selected_sum;
        if (lane < 10) w[lane] = selected * inverse_selected_sum;
    }
    __syncthreads();

    // 2) residency plan: resident_plan_kernel's phase 1 (read the ids just written; a non-resident or out-of-range
    // expert marks the group as bad, which is also the doorbell's "publish the rows" condition).
    const int plan_lane = tid & 31, plan_warp = tid >> 5;
    int32_t eid = -1, slot = -1;
    if (plan_warp < 4) {
        if (tid < n_entries) {
            eid = ids[tid];
            s_ids[tid] = eid;
            slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
            if (slot < 0) atomicOr(&s_bad, 1);
        }
    }
    __syncthreads();
    const bool bad = (s_bad != 0);

    // 3) grouping and the packed scan (groups = distinct experts in order of first occurrence, entries inside a
    // group in increasing index) - resident_plan_kernel's arithmetic, thread for thread.
    int first_j = tid, rank_in_group = 0, count_same = 0;
    int my_pack = 0;
    bool is_first = false;
    if (plan_warp < 4) {
        if (tid < n_entries) {
            for (int j = 0; j < n_entries; ++j) {
                if (s_ids[j] == eid) {
                    if (j < first_j) first_j = j;
                    if (j < tid) ++rank_in_group;
                    ++count_same;
                }
            }
        }
        is_first = (tid < n_entries && first_j == tid && slot >= 0);
        my_pack = ((is_first ? count_same : 0) << 16) | (is_first ? 1 : 0);
        int pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (plan_lane >= d) pref += up;
        }
        s_excl[tid] = pref - my_pack;
        if (plan_lane == 31) s_wsum[plan_warp] = pref;
    }
    __syncthreads();

    if (bad) {   // the group's plan is not usable on the device: the host plan takes over (skip = 0)
        if (tid == 0 && skip != nullptr) *skip = 0;
    } else if (plan_warp < 4) {
        int32_t* counts = pl;
        int32_t* start = pl + 4;
        int32_t* dst = start + capx + 1;
        int32_t* tok = dst + capx;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
        int32_t* start2 = pl + ptr_off + 4 * capx;
        if (is_first) {
            int tot = s_excl[tid];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (w < plan_warp) tot += s_wsum[w];
            }
            const int grp_idx = tot & 0xffff;
            const int ent_start = tot >> 16;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (tid < n_entries) {
            const int fj_warp = first_j >> 5;
            int fj_tot = s_excl[first_j];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (w < fj_warp) fj_tot += s_wsum[w];
            }
            const int out_idx = (fj_tot >> 16) + rank_in_group;
            dst[out_idx] = tid;
            tok[out_idx] = tid / 10;
        }
        if (tid == 0) {
            const int groups = (s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) & 0xffff;
            start[groups] = n_entries;
            start2[0] = n_entries;
            counts[0] = groups;
            counts[1] = n_entries;
            counts[2] = 0;
            if (skip != nullptr) {
                __threadfence();
                *skip = ring;
            }
        }
    }
    __syncthreads();

    // 4) doorbell: the ids rows, the MoE input rows when any routed expert is NOT resident, then - strictly
    // after every data store and a system fence - the fanion.  Same data set and same order as doorbell_publish_res.
    int any_miss = 0;
    if (tid < n_entries) {
        const int32_t id = ids[tid];
        ids_out[tid] = id;
        if (res == nullptr || id < 0 || id >= n_expert || res[id] < 0) any_miss = 1;
    }
    int miss_or = any_miss;
#pragma unroll
    for (int m = 16; m; m >>= 1) miss_or |= __shfl_xor_sync(0xffffffffu, miss_or, m, 32);
    if (lane == 0) s_missw[threadIdx.y] = miss_or;
    __syncthreads();
    int miss_all = 0;
    for (int i = 0; i < 8; ++i) miss_all |= s_missw[i];
    if (miss_all)
        for (int64_t i = tid; i < nx; i += 256) x_out[i] = x[i];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;
}
void native_router_top10_plan_bell(const float* logits, int32_t* ids, float* weights, int n_tok,
                                   const int32_t* res_layer, int n_expert, const uint8_t* cache_base,
                                   const unsigned long long* slot_off, long long blob, int32_t* plan, long long capx,
                                   uint32_t* skip, uint32_t ring, const float* x, int64_t nx, float* x_out,
                                   int32_t* ids_out, uint32_t* seq, void* stream) {
    if (!stream || n_tok < 1 || n_tok > 8 || !valid(logits, (size_t) n_tok * 512 * 4) ||
        !valid(ids, (size_t) n_tok * 10 * 4) || !valid(weights, (size_t) n_tok * 10 * 4) || n_expert < 1 || capx < 10)
        throw std::invalid_argument("router fuse requires a stream, 1..8 aligned [n,512]/[n,10] rows and capx >= 10");
    router_top10_plan_bell_kernel<<<1, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, n_tok, n_tok * 10, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, skip,
        ring, x, nx, x_out, ids_out, seq);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
// v100opt STRATA_GPU_ROUTER_FUSE=1 (paired with STRATA_GPU_PLAN=1): ONE fused kernel for top-10 +
// early doorbell (signed ids_out + float4 x_out + *seq=ring FIRST!) + O(log N) warp-shuffle hybrid VRAM plan.
template <bool FENCE2>
__launch_bounds__(256, 1)
__global__ void router_top10_hybrid_bell_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                                float* __restrict__ weights, int n_tok, int n_entries,
                                                const int32_t* __restrict__ res, int n_expert,
                                                const uint8_t* cache_base, const unsigned long long* slot_off,
                                                long long blob, int32_t* __restrict__ pl, long long capx,
                                                uint32_t* skip, uint32_t ring, const float* __restrict__ x,
                                                int64_t nx, float* x_out, int32_t* __restrict__ ids_out, uint32_t* seq) {
    constexpr int PLAN_THREADS = 128;
    const int lane = threadIdx.x;
    const int tid = (int) threadIdx.x + (int) threadIdx.y * 32;
    const int tk = (int) threadIdx.y;
    __shared__ int32_t s_ids[PLAN_THREADS];
    __shared__ int32_t s_slot[PLAN_THREADS];
    __shared__ int32_t s_excl[PLAN_THREADS];
    __shared__ int32_t s_wsum[4];
    __shared__ int s_any_miss;
    if (tid == 0) s_any_miss = 0;
    __syncthreads();

    // 1) top-10: exact route_multi arithmetic (bitwise identical), writing both ids[] and s_ids[].
    if (tk < n_tok) {
        const float* lg = logits + (size_t) tk * 512;
        int32_t* id = ids + (size_t) tk * 10;
        float* w = weights + (size_t) tk * 10;
        float values[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) values[i] = lg[lane + i * 32];
        __syncwarp();
        float maximum = -INFINITY;
#pragma unroll
        for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
        maximum = warp_max(maximum);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            values[i] = expf(values[i] - maximum);
            sum += values[i];
        }
        const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            values[i] *= reciprocal;
            if (__isnanf(values[i])) values[i] = -FLT_MAX;
        }
        float selected = 0.0f, selected_sum = 0.0f;
        for (int rank = 0; rank < 10; ++rank) {
            float best = values[0];
            int expert = lane;
#pragma unroll
            for (int i = 1; i < 16; ++i) {
                if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
            }
#pragma unroll
            for (int mask = 16; mask; mask >>= 1) {
                const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
                const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
                if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
            }
            if ((expert & 31) == lane) {
                const int win_i = expert >> 5;
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    if (i == win_i) values[i] = -INFINITY;
                id[rank] = expert;
                s_ids[tk * 10 + rank] = expert;
                selected_sum += best;
            }
            if (rank == lane) selected = best;
        }
        selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
        const float inverse_selected_sum = 1.0f / selected_sum;
        if (lane < 10) w[lane] = selected * inverse_selected_sum;
    }
    __syncthreads();

    // 2) residency lookup + EARLY DOORBELL (before local GPU plan scan so CPU wakes up ASAP!)
    int32_t eid = -1, slot = -1;
    if (tid < n_entries) {
        eid = s_ids[tid];
        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        s_slot[tid] = slot;
        if (slot < 0) s_any_miss = 1;
        ((volatile int32_t*) ids_out)[tid] = (slot >= 0) ? -(eid + 1) : eid;
    }
    __syncthreads();
    const bool any_miss = (s_any_miss != 0);
    if (any_miss) {
        if ((nx & 3) == 0 && (((uintptr_t) x | (uintptr_t) x_out) & 15u) == 0) {
            const float4* x4 = (const float4*) x;
            float4* xo4 = (float4*) x_out;
            const int64_t n4 = nx >> 2;
            for (int64_t i = tid; i < n4; i += 256) xo4[i] = x4[i];
        } else {
            for (int64_t i = tid; i < nx; i += 256) x_out[i] = x[i];
        }
    }
    __syncthreads();
    __threadfence_system();
    if (tid == 0) *(volatile uint32_t*) seq = ring;
    if constexpr (FENCE2) __threadfence_system();

    // 3) O(log N) warp-shuffle packed prefix scan for ALL VRAM hits (even when any_miss == true!)
    const int plan_lane = tid & 31, plan_warp = tid >> 5;
    int first_j = tid, rank_in_group = 0, count_same = 0;
    bool is_first = false;
    if (plan_warp < 4) {
        if (tid < n_entries && slot >= 0) {
            for (int j = 0; j < n_entries; ++j) {
                if (s_slot[j] >= 0 && s_ids[j] == eid) {
                    if (j < first_j) first_j = j;
                    if (j < tid) ++rank_in_group;
                    ++count_same;
                }
            }
            is_first = (first_j == tid);
        }
        const int my_pack = ((is_first ? count_same : 0) << 16) | (is_first ? 1 : 0);
        int pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (plan_lane >= d) pref += up;
        }
        s_excl[tid] = pref - my_pack;
        if (plan_lane == 31) s_wsum[plan_warp] = pref;
    }
    __syncthreads();
    if (plan_warp < 4) {
        int32_t* counts = pl;
        int32_t* start = pl + 4;
        int32_t* dst = start + capx + 1;
        int32_t* tok = dst + capx;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
        int32_t* start2 = pl + ptr_off + 4 * capx;
        if (is_first) {
            int tot = s_excl[tid];
#pragma unroll
            for (int w = 0; w < 4; ++w)
                if (w < plan_warp) tot += s_wsum[w];
            const int grp_idx = tot & 0xffff;
            const int ent_start = tot >> 16;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (tid < n_entries && slot >= 0) {
            const int fj_warp = first_j >> 5;
            int fj_tot = s_excl[first_j];
#pragma unroll
            for (int w = 0; w < 4; ++w)
                if (w < fj_warp) fj_tot += s_wsum[w];
            const int out_idx = (fj_tot >> 16) + rank_in_group;
            dst[out_idx] = tid;
            tok[out_idx] = tid / 10;
        }
        if (tid == 0) {
            const int tot_all = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
            const int groups = tot_all & 0xffff;
            const int n_hits = tot_all >> 16;
            start[groups] = n_hits;
            start2[0] = n_hits;
            counts[0] = groups;
            counts[1] = n_hits;
            counts[2] = 0;
            if (skip != nullptr) *skip = any_miss ? 0u : ring;
        }
    }
}
void native_router_top10_hybrid_bell(const float* logits, int32_t* ids, float* weights, int n_tok,
                                     const int32_t* res_layer, int n_expert, const uint8_t* cache_base,
                                     const unsigned long long* slot_off, long long blob, int32_t* plan, long long capx,
                                     uint32_t* skip, uint32_t ring, const float* x, int64_t nx, float* x_out,
                                     int32_t* ids_out, uint32_t* seq, void* stream) {
    if (!stream || n_tok < 1 || n_tok > 8 || !valid(logits, (size_t) n_tok * 512 * 4) ||
        !valid(ids, (size_t) n_tok * 10 * 4) || !valid(weights, (size_t) n_tok * 10 * 4) || n_expert < 1 || capx < 10)
        throw std::invalid_argument("hybrid router fuse requires a stream, 1..8 aligned [n,512]/[n,10] rows and capx >= 10");
    static const bool fence2 = [] { const char* v = std::getenv("STRATA_DOORBELL_FENCE2"); return !v || v[0] != '0'; }();
    if (fence2)
        router_top10_hybrid_bell_kernel<true><<<1, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(
            logits, ids, weights, n_tok, n_tok * 10, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, skip,
            ring, x, nx, x_out, ids_out, seq);
    else
        router_top10_hybrid_bell_kernel<false><<<1, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(
            logits, ids, weights, n_tok, n_tok * 10, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, skip,
            ring, x, nx, x_out, ids_out, seq);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
bool native_router_topk_supported(int n_expert, int k) { return (n_expert == 512 && k == 10) || (n_expert == 256 && k == 8); }
void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream) {
    if (n_expert == 512 && k == 10) {   // Flash-Next: the pinned kernels above, unchanged
        if (n_tok == 1) native_router_top10(logits, ids, weights, stream);
        else native_router_top10_multi(logits, ids, weights, n_tok, stream);
        return;
    }
    if (!stream || n_tok < 1 || !native_router_topk_supported(n_expert, k) ||
        !valid(logits, (size_t) n_tok * n_expert * 4) || !valid(ids, (size_t) n_tok * k * 4) ||
        !valid(weights, (size_t) n_tok * k * 4))
        throw std::invalid_argument("native_router_topk: a stream, a supported (experts, k) and aligned buffers");
    route_topk<256, 8><<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

// STRATA_ROUTE_RESIDENT (EXPERIMENTAL, opt-in, changes the output): residency-biased routing for 512 x 10.
// After the top-10: for the ranks lo..hi a non-resident expert is replaced by the best resident expert not already
// picked when its logit is within `margin` of the replaced one; the weights are then the softmax of the selected
// logits (the router's renormalisation).  Tokens without a swap keep the router's exact bits.
// stats (device, 4 x uint64): [0] tail entries seen, [1] swaps, [2] non-resident entries before, [3] after.
//
// One warp per token.  This used to be one THREAD per token scanning all 512 experts (4 ranks x 512 x 12 scalar
// ops on up to 6 threads): 45 us per layer, 2.2 ms of a 19.4 ms window, which is exactly what the option saved in
// PCIe experts (~2.4 ms) - the swap cost as much as the misses it removed.  The ranks are still visited in order
// (a swap changes the set already picked), but the scan is coalesced (lane j reads f = j, j + 32, ...) and reduced
// within the warp.  The bits are unchanged: a strictly greater logit wins, the smallest expert index breaks ties,
// and the softmax is the same expression.
__global__ void route_resident_k(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                                 const int32_t* __restrict__ res, int n_tok, float margin, int lo, int hi,
                                 unsigned long long* __restrict__ stats) {
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    const int lane = (int) threadIdx.x;
    const float* l = logits + (size_t) t * 512;
    int32_t* id = ids + (size_t) t * 10;
    int32_t my[10];
    for (int r = 0; r < 10; ++r) my[r] = id[r];
    int swaps = 0, tail = 0, before = 0;
    if (lane == 0)
        for (int r = 0; r < 10; ++r) before += res[my[r]] < 0;
    for (int r = lo; r <= hi && r < 10; ++r) {
        const int e = my[r];
        if (res[e] >= 0) continue;                      // already resident: uniform across the warp
        if (lane == 0) ++tail;
        float bv = -INFINITY;
        int bi = -1;
        for (int f = lane; f < 512; f += 32) {
            if (res[f] < 0) continue;
            bool used = false;
            for (int q = 0; q < 10; ++q) used |= my[q] == f;
            if (used) continue;
            if (l[f] > bv) { bv = l[f]; bi = f; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane == 0 && bi >= 0 && l[e] - bv <= margin) { my[r] = bi; ++swaps; }
        my[r] = __shfl_sync(0xffffffffu, my[r], 0);     // all lanes keep the same picked set
    }
    int after = 0;
    if (lane == 0)
        for (int r = 0; r < 10; ++r) after += res[my[r]] < 0;
    const int sw = __shfl_sync(0xffffffffu, swaps, 0);
    if (sw) {
        float m = -INFINITY;
        for (int r = 0; r < 10; ++r) m = fmaxf(m, l[my[r]]);
        float ex[10], sum = 0.0f;
        for (int r = 0; r < 10; ++r) { ex[r] = expf(l[my[r]] - m); sum += ex[r]; }
        for (int r = 0; r < 10; ++r) weights[(size_t) t * 10 + r] = ex[r] / sum;
    }
    if (lane == 0) {
        for (int r = 0; r < 10; ++r) id[r] = my[r];
        if (stats) {
            atomicAdd(stats + 0, (unsigned long long) tail);
            atomicAdd(stats + 1, (unsigned long long) sw);
            atomicAdd(stats + 2, (unsigned long long) before);
            atomicAdd(stats + 3, (unsigned long long) after);
        }
    }
}
void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream) {
    if (!stream || n_tok < 1 || !res_layer) throw std::invalid_argument("native_route_resident: bad arguments");
    route_resident_k<<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, res_layer, n_tok, margin, rank_lo, rank_hi, stats);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}
