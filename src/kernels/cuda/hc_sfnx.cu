// STRATA_HC_SFNX=1: the hyper-connection read of sFNX (k_hc, MIT licence, see LICENSE.sfnx) on the converted Q8_0
// projections of STRATA_HC_Q8. One launch, grid barriers; the grid is capped (STRATA_HC_SFNX_GRID, default 40) so the
// card's other streams keep SMs. Not bitwise the default read (int8 activations): an opt-in experiment.
#include "strata/kernels/hc_sfnx.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_mmvq.hpp"   // v100opt P13: native_q8_1_il_cp for the interleaved copy
#include "strata/kernels/q8_1_finite.hpp"   // v100opt P13: q8_1_finite / q8_1_quant / q8_1_ds (used by k_hc)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
namespace strata::kernels {
namespace hcsfnx {
constexpr int N = 2560, HC = 4, D = N * HC, LR = 320, MAXT = 16;
struct Q8S { int8_t* q = nullptr; uint16_t* d = nullptr; };
struct block_q8_1 { half2 ds; int8_t qs[32]; };
__device__ __forceinline__ float wsum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }
__device__ __forceinline__ float wmax(float v) { for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu_(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float bf(uint16_t h) { return __uint_as_float((unsigned) h << 16); }
__device__ __forceinline__ float f16(uint16_t h) { return __half2float(__ushort_as_half(h)); }
inline void twin_of(const void*, int, int8_t*& tq, float*& td) { tq = nullptr; td = nullptr; }
#include "hc_sfnx_kernel.cuh"
void launch(const HcArgs& a, int T, cudaStream_t s, bool one, int g, bool split) {
    switch (T) {
        case 1: hc_launch<1>(a, s, one, g, split); break; case 2: hc_launch<2>(a, s, one, g, split); break;
        case 3: hc_launch<3>(a, s, one, g, split); break; case 4: hc_launch<4>(a, s, one, g, split); break;
        case 5: hc_launch<5>(a, s, one, g, split); break; case 6: hc_launch<6>(a, s, one, g, split); break;
        case 7: hc_launch<7>(a, s, one, g, split); break; default: hc_launch<8>(a, s, one, g, split); break;
    }
}
__global__ void k_conv(const uint8_t* src, int8_t* q, uint16_t* d, int64_t nb) {
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* blk = src + b * 34;
    q[b * 32 + lane] = (int8_t) blk[2 + lane];
    if (lane == 0) d[b] = (uint16_t) (blk[0] | (blk[1] << 8));
}
unsigned* g_bar[64] = {};
unsigned* g_err[64] = {};
int g_grid[64] = {};
bool g_split[64] = {};   // v100opt A: the split form on this card (STRATA_HC_SFNX_SPLIT[<d>])
constexpr int64_t kMat = (int64_t) LR * D;   // down and up: the same element count
Q8S q8s_of(const uint8_t* p) { return Q8S{(int8_t*) p, (uint16_t*) (p + kMat)}; }
}  // namespace hcsfnx

bool hc_sfnx_enabled() {
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_SFNX"); return v && v[0] == '1'; }();
    return on;
}

bool hc_sfnx_convert(void* q8_0, int64_t nb, std::string& err) {
    uint8_t* tmp = nullptr;
    if (cudaMalloc(&tmp, (size_t) nb * 34) != cudaSuccess) { err = "STRATA_HC_SFNX: convert alloc"; return false; }
    hcsfnx::k_conv<<<(unsigned) ((nb * 32 + 255) / 256), 256>>>((const uint8_t*) q8_0, (int8_t*) tmp, (uint16_t*) (tmp + nb * 32), nb);
    const bool ok = cudaGetLastError() == cudaSuccess && cudaMemcpy(q8_0, tmp, (size_t) nb * 34, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                    cudaDeviceSynchronize() == cudaSuccess;
    cudaFree(tmp);
    if (!ok) err = "STRATA_HC_SFNX: convert failed";
    return ok;
}

bool hc_sfnx_prepare(std::string& err) {
    int cur = 0, n = 0;
    cudaGetDevice(&cur);
    cudaGetDeviceCount(&n);
    const char* gv = std::getenv("STRATA_HC_SFNX_GRID");
    const int want = gv ? std::atoi(gv) : 40;
    for (int d = 0; d < n && d < 64; ++d) {
        if (hcsfnx::g_bar[d]) continue;
        if (cudaSetDevice(d) != cudaSuccess) continue;
        const std::string gk = "STRATA_HC_SFNX_GRID" + std::to_string(d);   // per card, over STRATA_HC_SFNX_GRID
        const char* gd = std::getenv(gk.c_str());
        const int want_d = gd ? std::atoi(gd) : want;
        int sms = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, d);
        void* p = nullptr;
        if (cudaMalloc(&p, 8) != cudaSuccess || cudaMemset(p, 0, 8) != cudaSuccess) { err = "STRATA_HC_SFNX: counter alloc"; cudaSetDevice(cur); return false; }
        hcsfnx::g_bar[d] = (unsigned*) p;
        hcsfnx::g_err[d] = (unsigned*) p + 1;
        hcsfnx::g_grid[d] = std::max(1, std::min({want_d > 0 ? want_d : 40, sms, hcsfnx::H_BLOCKS}));
        std::fprintf(stderr, "strata: STRATA_HC_SFNX=1: sFNX hyper-connection read on card %d, grid %d of %d SMs\n", d, hcsfnx::g_grid[d], sms);
        {   // v100opt A: STRATA_HC_SFNX_SPLIT=1 (every card) or STRATA_HC_SFNX_SPLIT<d>=1: 2-3 launches, no grid barrier
            const std::string sk = "STRATA_HC_SFNX_SPLIT" + std::to_string(d);
            const char* sd = std::getenv(sk.c_str());
            const char* use = sd ? sd : std::getenv("STRATA_HC_SFNX_SPLIT");
            hcsfnx::g_split[d] = use && use[0] == '1';
            if (hcsfnx::g_split[d])
                std::fprintf(stderr, "strata: STRATA_HC_SFNX split on card %d: %d blocks a launch, no grid barrier\n", d, hcsfnx::H_BLOCKS);
        }
    }
    cudaSetDevice(cur);
    return true;
}

bool hc_sfnx_read(const FusedGrArgs* a, int T, float* scratch, void* stream) {   // v100opt P13: returns whether the q8_1 image was written
    using namespace hcsfnx;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64 || !g_bar[dev] || T < 1 || T > kFusedGrMaxT) { std::fprintf(stderr, "hc_sfnx_read: not prepared on card %d (T %d)\n", dev, T); std::exit(1); }
    const FusedGrArgs& x = a[0];
    for (int t = 0; t < T; ++t) {
        const FusedGrArgs& y = a[t];
        const bool ok = y.R == x.R + (size_t) t * D && y.R_out == y.R && y.mixed == x.mixed + (size_t) t * N &&
                        (!x.w_inject || y.inject_out == x.inject_out + (size_t) t * HC) &&
                        (!x.apply || (y.bo_prev == x.bo_prev + (size_t) t * N && y.inj_prev == x.inj_prev + (size_t) t * HC));
        if (!ok) { std::fprintf(stderr, "hc_sfnx_read: token %d's buffers are not contiguous\n", t); std::exit(1); }
    }
    HcArgs h{};
    h.R = x.R_out;
    h.bo = x.apply ? x.bo_prev : nullptr;
    h.inj_prev = x.apply ? x.inj_prev : nullptr;
    h.w_norm = x.w_norm;
    h.w_down = q8s_of(x.q8_down);
    h.w_up = q8s_of(x.q8_up);
    h.w_inj = x.w_inject;
    h.eps = x.eps;
    h.mixed = x.mixed;
    h.inject = x.inject_out;
    h.part = scratch;
    h.ssp = h.part + (size_t) H_NS * T * H_ROWS;
    h.loq = (int8_t*) (h.ssp + (size_t) T * H_NS);
    h.lod = h.ssp + (size_t) T * H_NS + (size_t) T * LR / 4;
    h.bar = g_bar[dev];
    h.err = g_err[dev];
    // v100opt P13: STRATA_HC_SFNX_QFUSE=1 writes mixed's q8_1 image (and its interleaved copy) inside k_hc, so the
    // caller skips its quantize launch. Off by default. Needs the fused form (no split) and every token's q8_mixed
    // non-null and contiguous.
    static const bool qfuse = [] { return std::getenv("STRATA_HC_SFNX_QFUSE") != nullptr; }();
    bool q8_ok = false;
    if (qfuse && a[0].q8_mixed != nullptr) {
        q8_ok = true;
        for (int t = 1; t < T; ++t)
            if (a[t].q8_mixed != a[0].q8_mixed + (size_t) t * (N / 32) * 36) { q8_ok = false; break; }
    }
    if (q8_ok) {
        h.q8 = (block_q8_1*) a[0].q8_mixed;
        static const int il_max_t = [] { const char* v = std::getenv("STRATA_IL_T5"); return (v != nullptr && std::atoi(v) != 0) ? 5 : 4; }();
        if (a[0].q8_il != nullptr && T >= 2 && T <= il_max_t) {   // v100opt P13/P22C: interleaved copy, same parts as q8_1_il_parts
            const int cp = strata::kernels::native_q8_1_il_cp(T);
            const std::size_t words = (std::size_t) (N / 32) * 8 * (std::size_t) cp;
            const int* bm = (const int*) a[0].q8_il;
            h.il_bm = (int*) bm;
            h.il_pm = (int*) (bm + words);
            h.il_dl = (float*) (bm + 2 * words);
            h.il_cp = cp;
        }
    } else {
        h.q8 = nullptr;   // v100opt P13: unchanged behaviour
    }
    static const int one_rows = [] { const char* v = std::getenv("STRATA_HC_SFNX_ONE"); return v ? std::atoi(v) : 3; }();
    static const bool det = [] { const char* v = std::getenv("STRATA_HC_SFNX_DET"); return v && v[0] != '0'; }();   // v100opt P14
    static const bool u4 = [] { const char* v = std::getenv("STRATA_HC_SFNX_U4"); return v != nullptr && std::atoi(v) != 0; }();
    h.det = det;   // v100opt P14
    h.u4 = u4;
    launch(h, T, (cudaStream_t) stream, T <= one_rows, g_grid[dev], g_split[dev]);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "hc_sfnx_read: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return h.q8 != nullptr;   // v100opt P13
}

bool hc_sfnx_read_split(const FusedGrArgs* a, int T, float* scratch, void* stream) {
    using namespace hcsfnx;
    if (T < 1 || T > kFusedGrMaxT) { std::fprintf(stderr, "hc_sfnx_read_split: bad T %d\n", T); std::exit(1); }
    const FusedGrArgs& x = a[0];
    for (int t = 0; t < T; ++t) {
        const FusedGrArgs& y = a[t];
        const bool ok = y.R == x.R + (size_t) t * D && y.R_out == y.R && y.mixed == x.mixed + (size_t) t * N &&
                        (!x.w_inject || y.inject_out == x.inject_out + (size_t) t * HC) &&
                        (!x.apply || (y.bo_prev == x.bo_prev + (size_t) t * N && y.inj_prev == x.inj_prev + (size_t) t * HC));
        if (!ok) { std::fprintf(stderr, "hc_sfnx_read_split: token %d's buffers are not contiguous\n", t); std::exit(1); }
    }
    HcArgs h{};
    h.R = x.R_out;
    h.bo = x.apply ? x.bo_prev : nullptr;
    h.inj_prev = x.apply ? x.inj_prev : nullptr;
    h.w_norm = x.w_norm;
    h.w_down = q8s_of(x.q8_down);
    h.w_up = q8s_of(x.q8_up);
    h.w_inj = x.w_inject;
    h.eps = x.eps;
    h.mixed = x.mixed;
    h.inject = x.inject_out;
    h.part = scratch;
    h.ssp = h.part + (size_t) H_NS * T * H_ROWS;
    h.loq = (int8_t*) (h.ssp + (size_t) T * H_NS);
    h.lod = h.ssp + (size_t) T * H_NS + (size_t) T * LR / 4;
    h.bar = nullptr;
    h.err = nullptr;
    bool q8_ok = x.q8_mixed != nullptr;
    if (q8_ok) {
        for (int t = 1; t < T; ++t)
            if (a[t].q8_mixed != a[0].q8_mixed + (size_t) t * (N / 32) * 36) { q8_ok = false; break; }
    }
    h.q8 = q8_ok ? (block_q8_1*) x.q8_mixed : nullptr;
    static const int one_rows = [] { const char* v = std::getenv("STRATA_HC_SFNX_ONE"); return v ? std::atoi(v) : 3; }();
    // STRATA_MTP_HC_GRID=<n> (default H_BLOCKS = 80): caps the MTP's split read to n blocks (the walking form), so the
    // main stream's k_hc on the same card keeps SMs. Same shares, same sums: same bits.
    static const int mtp_grid = [] { const char* v = std::getenv("STRATA_MTP_HC_GRID"); const int n = v ? std::atoi(v) : H_BLOCKS; return std::max(1, std::min(n, (int) H_BLOCKS)); }();
    launch(h, T, (cudaStream_t) stream, T <= one_rows, mtp_grid, true);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "hc_sfnx_read_split: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return h.q8 != nullptr;
}
void hc_sfnx_set_split(int dev, bool on) { if (dev >= 0 && dev < 64) hcsfnx::g_split[dev] = on; }   // v100opt A: tests
}  // namespace strata::kernels
