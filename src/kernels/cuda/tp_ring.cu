// v100opt TP: two-card sum, ported from the sFNX fp16 + tag ring (MIT, see LICENSE.sfnx) as measured in tplayer
#include "strata/kernels/tp_ring.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdlib>
namespace strata::kernels {
namespace {
struct RingCard { int dev = -1; unsigned long long* in = nullptr; unsigned* win = nullptr; unsigned* err = nullptr; };
RingCard g_rc[2];
int g_n = 0, g_rows = 0, g_calls = 0;
int g_sleep_us = 0;   // v100opt tpopt10 opt-in (STRATA_TP_RING_SLEEP, ns, default 0 = original tight spin)
bool g_ready = false;
__global__ void tp_tick_k(unsigned* win) { ++*win; }
__global__ void tp_ring_k(float* x, unsigned long long* peer_in, const unsigned long long* my_in, const unsigned* win,
                          int call, int n_pairs, int rows, int max_rows, int n_calls, int rank, unsigned* err, int sleep_us) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n_pairs) return;
    const unsigned w = *win, tag = w * 256u + (unsigned) call + 1u;
    const size_t slot = ((size_t) (w & 1u) * n_calls + call) * (size_t) max_rows * n_pairs + i;
    const float2 v = reinterpret_cast<const float2*>(x)[i];
    const __half2 h = __floats2half2_rn(v.x, v.y);
    const unsigned hb = *reinterpret_cast<const unsigned*>(&h);
    *(volatile unsigned long long*) (peer_in + slot) = ((unsigned long long) tag << 32) | hb;
    const volatile unsigned long long* src = my_in + slot;
    unsigned long long r; long sp = 0;
    while (((r = *src) >> 32) != tag) {
        if (++sp > (1L << 27)) { atomicOr(err, 0x100u); return; }
        if (sleep_us > 0 && sp > 4096) __nanosleep(sleep_us);   // v100opt tpopt10 opt-in: back off the P2P poll so a waiting card stops hammering the peer's write path (sm_70 __nanosleep). sleep_us=0 (default) keeps the original tight spin and the exact same summed value.
    }
    const unsigned rb = (unsigned) r;
    const __half2 hp = *reinterpret_cast<const __half2*>(&rb);
    const float2 a = __half22float2(h), b = __half22float2(hp);   // a: this card's, b: the peer's
    reinterpret_cast<float2*>(x)[i] = rank == 0 ? make_float2(a.x + b.x, a.y + b.y) : make_float2(b.x + a.x, b.y + a.y);
}
}  // namespace
bool tp_ring_init(int dev0, int dev1, int n, int max_rows, int n_calls, std::string& err) {
    if (g_ready) return true;
    if (n <= 0 || (n & 1) || max_rows <= 0 || n_calls <= 0 || n_calls > 255) { err = "tp ring: bad geometry"; return false; }
    int cur = 0; cudaGetDevice(&cur);
    const size_t words = (size_t) 2 * n_calls * max_rows * (n / 2);
    const int devs[2] = {dev0, dev1};
    for (int r = 0; r < 2; ++r) {
        RingCard& c = g_rc[r]; c.dev = devs[r];
        if (cudaSetDevice(c.dev) != cudaSuccess) { err = "tp ring: device"; cudaSetDevice(cur); return false; }
        const cudaError_t pe = cudaDeviceEnablePeerAccess(devs[1 - r], 0);
        if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) { err = "tp ring: peer access"; cudaSetDevice(cur); return false; }
        cudaGetLastError();
        void* p = nullptr;
        if (cudaMalloc(&p, words * 8 + 256) != cudaSuccess || cudaMemset(p, 0, words * 8 + 256) != cudaSuccess) {
            err = "tp ring: alloc"; cudaSetDevice(cur); return false;
        }
        c.in = (unsigned long long*) p;
        c.win = (unsigned*) ((char*) p + words * 8);
        c.err = c.win + 1;
    }
    cudaSetDevice(cur);
    g_n = n; g_rows = max_rows; g_calls = n_calls; g_ready = true;
    {   const char* v = std::getenv("STRATA_TP_RING_SLEEP");   // ns; 0/unset = original tight spin
        int s = v ? std::atoi(v) : 0;
        if (s < 0) s = 0; if (s > 200) s = 200;
        g_sleep_us = s;
    }
    return true;
}
bool tp_ring_ready() { return g_ready; }
void tp_ring_tick(int rank, void* stream) { tp_tick_k<<<1, 1, 0, (cudaStream_t) stream>>>(g_rc[rank].win); }
void tp_ring_sum(int rank, float* x, int rows, int call, void* stream) {
    if (rows <= 0) return;
    const int pairs = g_n / 2, th = 128, bl = (rows * pairs + th - 1) / th;
    tp_ring_k<<<bl, th, 0, (cudaStream_t) stream>>>(x, g_rc[1 - rank].in, g_rc[rank].in, g_rc[rank].win, call, pairs, rows,
                                                   g_rows, g_calls, rank, g_rc[rank].err, g_sleep_us);
}
unsigned tp_ring_error(int rank, bool clear) {
    unsigned e = 0;
    int cur = 0; cudaGetDevice(&cur);
    cudaSetDevice(g_rc[rank].dev);
    cudaMemcpy(&e, g_rc[rank].err, 4, cudaMemcpyDeviceToHost);
    if (clear) cudaMemset(g_rc[rank].err, 0, 4);
    cudaSetDevice(cur);
    return e;
}
// ---- v100opt TP: the head's greedy pick over two half-vocabularies (exchange of (value, global index) per row)
namespace {
unsigned long long* g_pk[2] = {nullptr, nullptr};
__global__ void tp_pick_k(const float* __restrict__ logits, int n_local, int off, int n_total, unsigned long long* peer,
                          const unsigned long long* mine, const unsigned* win, int max_rows, int rank, unsigned* err,
                          int32_t* out) {
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_local;
    float bv = __int_as_float(0xff800000);
    int best = n_local;
    for (int v = threadIdx.x; v < n_local; v += blockDim.x) { const float s = l[v]; if (s > bv) { bv = s; best = v; } }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, o); const int oi = __shfl_down_sync(0xFFFFFFFFu, best, o);
        if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
    }
    __shared__ float sv[32]; __shared__ int si[32];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = best; }
    __syncthreads();
    if (warp != 0) return;
    const int nw = (int) ((blockDim.x + 31) >> 5);
    float wv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
    int wi = lane < nw ? si[lane] : n_local;
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, o); const int oi = __shfl_down_sync(0xFFFFFFFFu, wi, o);
        if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
    }
    if (lane != 0) return;
    const int gi = wi < n_local ? wi + off : n_total;   // n_total: no candidate (loses every comparison)
    const unsigned w = *win, tag = (w << 1) | 1u;
    const size_t slot = ((size_t) (w & 1u) * max_rows + t) * 2;
    *(volatile unsigned long long*) (peer + slot) = ((unsigned long long) tag << 32) | (unsigned) __float_as_int(wv);
    *(volatile unsigned long long*) (peer + slot + 1) = ((unsigned long long) tag << 32) | (unsigned) gi;
    const volatile unsigned long long* src = mine + slot;
    unsigned long long a, b; long sp = 0;
    while (((a = src[0]) >> 32) != tag || ((b = src[1]) >> 32) != tag) {
        if (++sp > (1L << 27)) { atomicOr(err, 0x200u); out[t] = 0; return; }
    }
    const float pv = __int_as_float((int) (unsigned) a); const int pi = (int) (unsigned) b;
    // the same (value, index) comparison on both cards: the token the one-card argmax gives, on both
    float fv = wv; int fi = gi;
    if (pv > fv || (pv == fv && pi < fi)) { fv = pv; fi = pi; }
    out[t] = fi < n_total ? fi : 0;
}
}  // namespace
bool tp_ring_pick_init(std::string& err) {
    if (!g_ready) { err = "tp pick: tp_ring_init first"; return false; }
    if (g_pk[0] != nullptr) return true;
    int cur = 0; cudaGetDevice(&cur);
    const size_t words = (size_t) 2 * g_rows * 2;
    for (int r = 0; r < 2; ++r) {
        void* p = nullptr;
        if (cudaSetDevice(g_rc[r].dev) != cudaSuccess || cudaMalloc(&p, words * 8) != cudaSuccess ||
            cudaMemset(p, 0, words * 8) != cudaSuccess) { err = "tp pick: alloc"; cudaSetDevice(cur); return false; }
        g_pk[r] = (unsigned long long*) p;
    }
    cudaSetDevice(cur);
    return true;
}
void tp_ring_pick(int rank, const float* logits, int rows, int n_local, int vocab_off, int n_total, int32_t* out,
                  void* stream) {
    if (rows <= 0) return;
    tp_pick_k<<<rows, 1024, 0, (cudaStream_t) stream>>>(logits, n_local, vocab_off, n_total, g_pk[1 - rank], g_pk[rank],
                                                       g_rc[rank].win, g_rows, rank, g_rc[rank].err, out);
}
}  // namespace strata::kernels
