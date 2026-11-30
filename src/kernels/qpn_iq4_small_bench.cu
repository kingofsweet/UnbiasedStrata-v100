// src/kernels/qpn_iq4_small_bench.cu - v100opt lab QPN-SMALL (spec-qpn-small): an OPT-IN variant bench for the
// Volta mma.sync.m8n8k4 IQ4_XS GEMV at small verify windows (T=2,3,4).  The shipped bench
// src/kernels/qpn_iq4_bench.cu is NOT modified: this is a separate executable (qpn_iq4_small_bench) whose variants
// are selected by env/args.  Weight blocks stay native IQ4_XS; only the activation rounding differs from native_mmvq.
//
//   v0  the shipped QPN kernel, semantics byte-identical: shared tab[256*32] (one copy per bank), 8192-entry fill
//   v1a spec option 1 - __constant__ 256-entry packed half2 table: no per-CTA fill, no 32 KiB shared table
//   v1b spec option 2 - table-free decode: the 16-entry kvalue LUT held in a register, resolved with __shfl_sync and
//       combined with one __byte_perm (0x7610); no shared or constant lookup in the hot loop at all
//   v1c shared table WITHOUT the 32x bank duplication: 256 entries, filled with one PRMT per entry from a 16-entry
//       __constant__ table (measures the fill cost separately from the lookup width)
//
// V2 (suppressing useless MMA tiles at small T) is deliberately NOT implemented.  Reason, written at the end of this
// file and reported to the operator: in this kernel the token axis is the LANE map (row r = (lane&3) + 4*(lane&16)),
// every mma.sync.m8n8k4 instruction is warp-wide SIMT over all eight rows r=0..7, and the eight MMAs per 32-value
// sub-block cover successive k-slices of the weights (aw[2m], aw[2m+1]) - not token tiles.  The accumulator already
// carries eight distinct output columns (n = blockIdx*32 + qp*8 + col), so no MMA can be dropped for rows >= M
// without moving tokens into the accumulator column axis, i.e. without remapping the fragments.  The spec forbids
// that change, so V2 stops here instead of being forced.
//
//   qpn_iq4_small_bench [reps] [device]
// env:  SMALLQPN_T="2 3 4"       windows to TIME (correctness always runs T=1..8)
//       SMALLQPN_WARPS="4,8"     warp counts to try
//       SMALLQPN_VARIANTS=v0,v1a,v1b,v1c
//       SMALLQPN_SEEDS=2         weight seeds (default 2)
//       SMALLQPN_COVER=0         1 -> run a coverage pass (each output cell written exactly once)
// production baseline note: run with STRATA_MMVF_ROWS=1 to reproduce prof/qpn-run-prod.log's native_mmvq.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace K = strata::kernels;

namespace {

__constant__ int8_t c_kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
const int8_t h_kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// exact fp16 bit pattern of every IQ4_XS kvalue, packed as half2(v, v).  Values are integers in [-127,113], so fp16 is
// exact (11-bit significand covers |x| < 2048); the patterns below match __int2half_rn of the same values.
__constant__ uint32_t c_tab16[16] = {
    0xd7f0d7f0u, 0xd680d680u, 0xd530d530u, 0xd410d410u, 0xd220d220u, 0xd060d060u, 0xcd80cd80u, 0xc900c900u,
    0x3c003c00u, 0x4a804a80u, 0x4e404e40u, 0x50c050c0u, 0x52a052a0u, 0x54505450u, 0x55905590u, 0x57105710u};

// v1a: byte -> half2(kv[lo], kv[hi]), 256 entries, built once on the host and copied to constant memory.
__constant__ uint32_t c_tab256[256];

#define MMA884(C, A0, A1, B0, B1)                                                                          \
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                                       \
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"           \
                 : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), "+f"(C[5]), "+f"(C[6]),      \
                   "+f"(C[7])                                                                            \
                 : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

// host-side exact half2 pair for one code byte: mirrors __halves2half2(int2half_rn(kv[b&15]), int2half_rn(kv[b>>4]))
uint32_t half_bits(int n) {
    if (n == 0) return 0u;
    const uint32_t s = (n < 0) ? 0x8000u : 0u;
    const unsigned a = (unsigned) (n < 0 ? -n : n);
    unsigned e = 0; while ((1u << (e + 1)) <= a) ++e;
    return s | ((e + 15u) << 10) | ((a - (1u << e)) << (10 - e));
}
uint32_t half2_pair(int b) { return half_bits((int) h_kv[b & 15]) | (half_bits((int) h_kv[b >> 4]) << 16); }

// fp32 rows -> fp16, each 32-value sub-block reordered x0,x16,x1,x17,...,x15,x31 (the decoded byte pairs' order)
__global__ void prep_x(const float* __restrict__ x, __half* __restrict__ xi, int Kd, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * Kd) return;
    const int row = i / Kd, k = i % Kd, j = k & 31;
    const int dst = j < 16 ? 2 * j : 2 * (j - 16) + 1;
    xi[(size_t) row * Kd + (k & ~31) + dst] = __float2half_rn(x[i]);
}

// CTA shape, lane map, MMA feed, FP32 scaling and the shared-memory reduction are identical to the shipped kernel for
// every DEC: only the code-byte -> half2 operand source changes.
//   DEC 0 = v0 shipped table,  DEC 1 = v1a __constant__ 256,  DEC 2 = v1b shuffle+PRMT,  DEC 3 = v1c shared 256
enum { DEC_V0 = 0, DEC_CONST256 = 1, DEC_SHUF = 2, DEC_SHARED256 = 3 };

template <int M, int WARPS, int DEC, bool COVER>
__global__ void __launch_bounds__(WARPS * 32) qpn_iq4xs_s(const uint8_t* __restrict__ w, const __half* __restrict__ xi,
                                                           float* __restrict__ y, int N, int Kd, unsigned* __restrict__ cover) {
    __shared__ uint32_t tab[(DEC == DEC_V0) ? 256 * 32 : ((DEC == DEC_SHARED256) ? 256 : 1)];
    __shared__ float cs[WARPS][8 * 32];
    if constexpr (DEC == DEC_V0) {
        for (int e = threadIdx.x; e < 256 * 32; e += WARPS * 32) {
            const int ent = e >> 5;
            __half2 h = __halves2half2(__int2half_rn((int) c_kv[ent & 15]), __int2half_rn((int) c_kv[ent >> 4]));
            tab[e] = *reinterpret_cast<uint32_t*>(&h);
        }
        __syncthreads();
    } else if constexpr (DEC == DEC_SHARED256) {
        // 256 stores instead of 8192; every entry is one PRMT of two packed-half2 constants.
        for (int e = threadIdx.x; e < 256; e += WARPS * 32) {
            tab[e] = __byte_perm(c_tab16[e & 15], c_tab16[e >> 4], 0x7610);
        }
        __syncthreads();
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int n = blockIdx.x * 32 + qp * 8 + r;
    const int bpr = Kd / 256, nsb = Kd / 32;
    const uint8_t* wrow = w + (size_t) n * bpr * 136;
    const int cb = ((lane >> 1) & 1) << 1;
    int src[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int cc = (s & 1) + cb + ((s >> 1) << 2);
        src[s] = qp * 4 + (cc & 3) + ((cc & 4) ? 16 : 0);
    }
    // v1b: this lane holds LUT entry [lane & 15]; a 4-bit selector then resolves any entry with __shfl_sync.
    uint32_t lutreg = 0u;
    if constexpr (DEC == DEC_SHUF) lutreg = c_tab16[lane & 15];
    const __half* xrow = xi + (size_t) r * Kd;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll 2
    for (int sb = warp; sb < nsb; sb += WARPS) {
        const uint8_t* blk = wrow + (size_t) (sb >> 3) * 136;
        const int ib = sb & 7;
        const uint2 hdr = *reinterpret_cast<const uint2*>(blk);
        const uint2 q0 = *reinterpret_cast<const uint2*>(blk + 8 + 16 * ib);
        const uint2 q1 = *reinterpret_cast<const uint2*>(blk + 16 + 16 * ib);
        uint32_t aw[16];
        if (r < M) {
            const uint4* xp = reinterpret_cast<const uint4*>(xrow + sb * 32);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const uint4 t = __ldg(xp + v);
                aw[4 * v] = t.x; aw[4 * v + 1] = t.y; aw[4 * v + 2] = t.z; aw[4 * v + 3] = t.w;
            }
        } else {
#pragma unroll
            for (int v = 0; v < 16; ++v) aw[v] = 0u;
        }
        const uint32_t qw[4] = {q0.x, q0.y, q1.x, q1.y};
        float ca[8], cb2[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { ca[i] = 0.f; cb2[i] = 0.f; }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint32_t word = qw[m >> 1];
            const int sh = 8 * ((2 * m) & 3);
            const uint32_t byte0 = (word >> sh) & 0xffu;
            const uint32_t byte1 = (word >> (sh + 8)) & 0xffu;
            uint32_t b0, b1;
            if constexpr (DEC == DEC_V0) {
                b0 = tab[(byte0 << 5) | lane];
                b1 = tab[(byte1 << 5) | lane];
            } else if constexpr (DEC == DEC_CONST256) {
                b0 = c_tab256[byte0];
                b1 = c_tab256[byte1];
            } else if constexpr (DEC == DEC_SHARED256) {
                b0 = tab[byte0];
                b1 = tab[byte1];
            } else {
                const uint32_t lo0 = __shfl_sync(0xffffffffu, lutreg, byte0 & 0xfu);
                const uint32_t hi0 = __shfl_sync(0xffffffffu, lutreg, (byte0 >> 4) & 0xfu);
                const uint32_t lo1 = __shfl_sync(0xffffffffu, lutreg, byte1 & 0xfu);
                const uint32_t hi1 = __shfl_sync(0xffffffffu, lutreg, (byte1 >> 4) & 0xfu);
                b0 = __byte_perm(lo0, hi0, 0x7610);
                b1 = __byte_perm(lo1, hi1, 0x7610);
            }
            if (m & 1) MMA884(cb2, aw[2 * m], aw[2 * m + 1], b0, b1);
            else MMA884(ca, aw[2 * m], aw[2 * m + 1], b0, b1);
        }
        const float d = __half2float(__ushort_as_half((unsigned short) (hdr.x & 0xffffu)));
        const uint32_t slb = (hdr.y >> (8 * (ib >> 1))) & 0xffu;
        const int ls = (int) ((slb >> (4 * (ib & 1))) & 0xfu) | (int) (((hdr.x >> (16 + 2 * ib)) & 3u) << 4);
        const float sc = d * (float) (ls - 32);
        float s4[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) s4[s] = __shfl_sync(0xffffffffu, sc, src[s]);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(s4[(i & 1) | ((i >> 2) << 1)], ca[i] + cb2[i], acc[i]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        cs[warp][row * 32 + qp * 8 + col] = acc[i];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < M * 32; e += WARPS * 32) {
        float v = 0.f;
#pragma unroll
        for (int k = 0; k < WARPS; ++k) v += cs[k][e];
        const size_t off = (size_t) (e >> 5) * N + blockIdx.x * 32 + (e & 31);
        y[off] = v;
        if constexpr (COVER) atomicAdd(&cover[off], 1u);
    }
}

template <int WARPS, int DEC, bool COVER>
void launch_s_c(int T, const uint8_t* w, const __half* xi, float* y, int N, int Kd, unsigned* cover, cudaStream_t s) {
    const dim3 g(N / 32), b(WARPS * 32);
    switch (T) {
        case 1: qpn_iq4xs_s<1, WARPS, DEC, COVER><<<g, b, 0, s>>>(w, xi, y, N, Kd, cover); break;
        case 2: qpn_iq4xs_s<2, WARPS, DEC, COVER><<<g, b, 0, s>>>(w, xi, y, N, Kd, cover); break;
        case 3: qpn_iq4xs_s<3, WARPS, DEC, COVER><<<g, b, 0, s>>>(w, xi, y, N, Kd, cover); break;
        case 4: qpn_iq4xs_s<4, WARPS, DEC, COVER><<<g, b, 0, s>>>(w, xi, y, N, Kd, cover); break;
        case 5: qpn_iq4xs_s<5, WARPS, DEC, COVER><<<g, b, 0, s>>>(w, xi, y, N, Kd, cover); break;
        case 6: qpn_iq4xs_s<6, WARPS, DEC, COVER><<<g, b, 0, s>>>(w, xi, y, N, Kd, cover); break;
        case 7: qpn_iq4xs_s<7, WARPS, DEC, COVER><<<g, b, 0, s>>>(w, xi, y, N, Kd, cover); break;
        default: qpn_iq4xs_s<8, WARPS, DEC, COVER><<<g, b, 0, s>>>(w, xi, y, N, Kd, cover); break;
    }
}

template <int WARPS, int DEC>
void launch_s(int T, const uint8_t* w, const __half* xi, float* y, int N, int Kd, unsigned* cover, cudaStream_t s) {
    if (cover) launch_s_c<WARPS, DEC, true>(T, w, xi, y, N, Kd, cover, s);
    else launch_s_c<WARPS, DEC, false>(T, w, xi, y, N, Kd, cover, s);
}

// variant selection ---------------------------------------------------------------------------------------------
struct VSpec { const char* tag; int dec; };
const VSpec VARIANTS[] = {{"v0", DEC_V0}, {"v1a", DEC_CONST256}, {"v1b", DEC_SHUF}, {"v1c", DEC_SHARED256}};

void launch_variant(int dec, int warps, int T, const uint8_t* w, const __half* xi, float* y, int N, int Kd,
                    unsigned* cover, cudaStream_t s) {
    if (warps == 8) {
        switch (dec) {
            case DEC_V0: launch_s<8, DEC_V0>(T, w, xi, y, N, Kd, cover, s); break;
            case DEC_CONST256: launch_s<8, DEC_CONST256>(T, w, xi, y, N, Kd, cover, s); break;
            case DEC_SHUF: launch_s<8, DEC_SHUF>(T, w, xi, y, N, Kd, cover, s); break;
            default: launch_s<8, DEC_SHARED256>(T, w, xi, y, N, Kd, cover, s); break;
        }
    } else {
        switch (dec) {
            case DEC_V0: launch_s<4, DEC_V0>(T, w, xi, y, N, Kd, cover, s); break;
            case DEC_CONST256: launch_s<4, DEC_CONST256>(T, w, xi, y, N, Kd, cover, s); break;
            case DEC_SHUF: launch_s<4, DEC_SHUF>(T, w, xi, y, N, Kd, cover, s); break;
            default: launch_s<4, DEC_SHARED256>(T, w, xi, y, N, Kd, cover, s); break;
        }
    }
}

bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); return false; }
    return true;
}
// launch + error check + synchronization, as required by the spec
bool run_sync(cudaStream_t s, const char* what) {
    const cudaError_t le = cudaGetLastError();
    if (le != cudaSuccess) { std::fprintf(stderr, "%s launch: %s\n", what, cudaGetErrorString(le)); return false; }
    const cudaError_t se = cudaStreamSynchronize(s);
    if (se != cudaSuccess) { std::fprintf(stderr, "%s sync: %s\n", what, cudaGetErrorString(se)); return false; }
    return true;
}

struct Shape { const char* tag; const char* name; int Kd, N; };

double rel_rms(const std::vector<float>& y, const std::vector<double>& ref, int T, int N) {
    double num = 0, den = 0;
    for (size_t i = 0; i < (size_t) T * N; ++i) { const double d = (double) y[i] - ref[i]; num += d * d; den += ref[i] * ref[i]; }
    return std::sqrt(num / std::max(den, 1e-300));
}
double rel_rms_ff(const std::vector<float>& a, const std::vector<float>& b, int T, int N) {
    double num = 0, den = 0;
    for (size_t i = 0; i < (size_t) T * N; ++i) { const double d = (double) a[i] - b[i]; num += d * d; den += (double) b[i] * b[i]; }
    return std::sqrt(num / std::max(den, 1e-300));
}
double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b, int T, int N) {
    double m = 0;
    for (size_t i = 0; i < (size_t) T * N; ++i) m = std::max(m, std::fabs((double) a[i] - (double) b[i]));
    return m;
}

template <class F>
double median_of(F&& fn, int reps, int copies, cudaStream_t s) {
    for (int r = 0; r < 20; ++r) fn(r % copies);
    std::vector<cudaEvent_t> ev((size_t) 2 * reps);
    for (auto& e : ev) cudaEventCreate(&e);
    for (int r = 0; r < reps; ++r) { cudaEventRecord(ev[2 * r], s); fn(r % copies); cudaEventRecord(ev[2 * r + 1], s); }
    cudaStreamSynchronize(s);
    std::vector<float> t(reps);
    for (int r = 0; r < reps; ++r) cudaEventElapsedTime(&t[r], ev[2 * r], ev[2 * r + 1]);
    for (auto& e : ev) cudaEventDestroy(e);
    std::nth_element(t.begin(), t.begin() + reps / 2, t.end());
    return t[reps / 2];
}

// interleaved rounds -> pooled samples; returns median/p10/p90 in us
struct Stat { double med, p10, p90; };
Stat stat_of(std::vector<float>& t) {
    std::sort(t.begin(), t.end());
    const size_t n = t.size();
    return {t[n / 2], t[n / 10], t[(9 * n) / 10]};
}

std::vector<int> env_ints(const char* name, const std::vector<int>& dflt) {
    const char* v = std::getenv(name);
    std::vector<int> out;
    if (!v) return dflt;
    std::string all = v;
    for (char& c : all) if (c == ',' || c == ';') c = ' ';
    std::istringstream is(all);
    int x;
    while (is >> x) if (x > 0) out.push_back(x);
    if (out.empty()) out = dflt;
    return out;
}

std::vector<const char*> env_variants() {
    static const char* all[] = {"v0", "v1a", "v1b", "v1c"};
    std::vector<const char*> out;
    const char* v = std::getenv("SMALLQPN_VARIANTS");
    if (!v) { for (const char* t : all) out.push_back(t); return out; }
    std::istringstream is(v);
    std::string tok;
    while (std::getline(is, tok, ',')) {
        if (!tok.empty()) {
            for (int i = 0; i < 4; ++i) if (tok == all[i]) { out.push_back(all[i]); break; }
        }
    }
    if (out.empty()) { for (const char* t : all) out.push_back(t); }
    return out;
}

int variant_dec(const char* tag) {
    for (const VSpec& v : VARIANTS) if (std::strcmp(tag, v.tag) == 0) return v.dec;
    return DEC_V0;
}

// the three model shapes, same as the shipped bench
const Shape SHAPES[] = {{"gdn_qkv", "gdn qkv IQ4_XS", 2560, 10240}, {"gdn_out", "gdn out IQ4_XS", 6144, 2560}, {"qsa_q", "qsa q IQ4_XS", 2560, 12288}};


template <class F>
void collect(F&& fn, int reps, int copies, int rounds, cudaStream_t s, std::vector<float>& out_us) {
    std::vector<cudaEvent_t> ev((size_t) 2 * reps);
    for (auto& e : ev) cudaEventCreate(&e);
    for (int rd = 0; rd < rounds; ++rd) {
        for (int r = 0; r < 20; ++r) fn(r % copies);
        for (int r = 0; r < reps; ++r) { cudaEventRecord(ev[2 * r], s); fn(r % copies); cudaEventRecord(ev[2 * r + 1], s); }
        cudaStreamSynchronize(s);
        for (int r = 0; r < reps; ++r) { float ms = 0.f; cudaEventElapsedTime(&ms, ev[2 * r], ev[2 * r + 1]); out_us.push_back(1000.0 * ms); }
    }
    for (auto& e : ev) cudaEventDestroy(e);
}

}  // namespace

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 200;
    const int dev = argc > 2 ? std::atoi(argv[2]) : 0;
    const std::vector<int> tlist = env_ints("SMALLQPN_T", {2, 3, 4});
    const std::vector<int> warpsv = env_ints("SMALLQPN_WARPS", {4, 8});
    const std::vector<const char*> variants = env_variants();
    // correctness always compares against v0, even when the timed set excludes it
    std::vector<const char*> cvars{"v0"};
    for (const char* t : variants) { bool seen = false; for (const char* u : cvars) if (std::strcmp(t, u) == 0) seen = true; if (!seen) cvars.push_back(t); }
    int nseeds = 2; if (const char* sd = std::getenv("SMALLQPN_SEEDS")) { int x = std::atoi(sd); if (x > 0) nseeds = x; }
    const bool coverflag = std::getenv("SMALLQPN_COVER") && std::atoi(std::getenv("SMALLQPN_COVER")) != 0;
    const int rounds = 3;
    if (!ck(cudaSetDevice(dev), "device")) return 1;
    cudaStream_t s;
    cudaStreamCreate(&s);

    {
        std::vector<uint32_t> tab(256);
        for (int b = 0; b < 256; ++b) tab[b] = half2_pair(b);
        if (!ck(cudaMemcpyToSymbol(c_tab256, tab.data(), 256 * 4), "c_tab256")) return 1;
    }

    std::printf("qpn_iq4_small_bench: reps %d, device %d, rounds %d, timed T=[", reps, dev, rounds);
    for (size_t i = 0; i < tlist.size(); ++i) std::printf("%s%d", i ? " " : "", tlist[i]);
    std::printf("], warps=[");
    for (size_t i = 0; i < warpsv.size(); ++i) std::printf("%s%d", i ? " " : "", warpsv[i]);
    std::printf("], variants=[");
    for (size_t i = 0; i < variants.size(); ++i) std::printf("%s%s", i ? "," : "", variants[i]);
    std::printf("], seeds %d, cover %d\n", nseeds, coverflag ? 1 : 0);

    const int GUARD = 32;
    int bad = 0;
    for (const Shape& c : SHAPES) {
        const size_t bytes = K::native_mmvq_weight_bytes(23, c.Kd, c.N);
        const size_t expect = (size_t) c.N * (c.Kd / 256) * 136;
        if (bytes != expect) { std::printf("%s: weight bytes %zu != %zu\n", c.name, bytes, expect); return 1; }
        const size_t nb = (size_t) c.N * (c.Kd / 256);
        const size_t copies = std::max<size_t>(2, std::min<size_t>(4, (64u << 20) / bytes + 1));

        float *xf = nullptr, *y = nullptr, *yg = nullptr;
        void *xq = nullptr, *xil = nullptr; __half* xi = nullptr;
        size_t ilb = 0;
        for (int T = 1; T <= 8; ++T) ilb = std::max(ilb, K::native_q8_1_il_bytes(c.Kd, T));
        if (!ck(cudaMalloc(&xf, (size_t) 8 * c.Kd * 4), "xf") || !ck(cudaMalloc(&yg, ((size_t) 8 * c.N + 2 * GUARD) * 4), "yg") ||
            !ck(cudaMalloc(&xq, K::native_q8_1_bytes(c.Kd, 8)), "xq") || !ck(cudaMalloc(&xil, ilb), "xil") ||
            !ck(cudaMalloc(&xi, (size_t) 8 * c.Kd * 2), "xi"))
            return 1;
        y = yg + GUARD;

        // activations: fixed host pattern, same distribution family as the shipped bench
        std::mt19937 arng(555u + (unsigned) c.Kd);
        std::normal_distribution<float> nx(0.f, 1.f);
        std::vector<float> x((size_t) 8 * c.Kd);
        for (auto& v : x) v = nx(arng);
        if (!ck(cudaMemcpy(xf, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x")) return 1;

        std::vector<float> v0out((size_t) 8 * c.N), cand((size_t) 8 * c.N);
        std::vector<float> tmed;  // best per timed T: [variant+prod+prep index]

        for (int seed = 0; seed < nseeds; ++seed) {
            std::mt19937 rng(1234u + (unsigned) c.N + 7919u * (unsigned) seed);
            std::vector<uint8_t> w(bytes);
            for (auto& b : w) b = (uint8_t) (rng() & 0xff);
            std::uniform_real_distribution<float> ud(0.001f, 0.01f);
            for (size_t k = 0; k < nb; ++k) { const __half h = __float2half(ud(rng)); std::memcpy(&w[k * 136], &h, 2); }

            std::vector<double> ref((size_t) 8 * c.N, 0.0);
            std::vector<double> wr(c.Kd);
            for (int n = 0; n < c.N; ++n) {
                for (int kb = 0; kb < c.Kd / 256; ++kb) {
                    const uint8_t* p = &w[((size_t) n * (c.Kd / 256) + kb) * 136];
                    __half hd; std::memcpy(&hd, p, 2);
                    const double d = (double) __half2float(hd);
                    const uint16_t sh = (uint16_t) (p[2] | (p[3] << 8));
                    for (int ib = 0; ib < 8; ++ib) {
                        const int ls = ((p[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
                        const double dl = d * (ls - 32);
                        const uint8_t* qs = p + 8 + 16 * ib;
                        for (int j = 0; j < 16; ++j) {
                            wr[kb * 256 + ib * 32 + j] = dl * h_kv[qs[j] & 0xf];
                            wr[kb * 256 + ib * 32 + j + 16] = dl * h_kv[qs[j] >> 4];
                        }
                    }
                }
                for (int m = 0; m < 8; ++m) {
                    double a = 0;
                    const float* xm = &x[(size_t) m * c.Kd];
                    for (int k = 0; k < c.Kd; ++k) a += wr[k] * xm[k];
                    ref[(size_t) m * c.N + n] = a;
                }
            }

            uint8_t* dws = nullptr;
            if (!ck(cudaMalloc((void**) &dws, bytes), "malloc ws") ||
                !ck(cudaMemcpy(dws, w.data(), bytes, cudaMemcpyHostToDevice), "copy ws"))
                return 1;

            K::quantize_q8_1_rows(xf, 8, c.Kd, xq, s);
            prep_x<<<(8 * c.Kd + 255) / 256, 256, 0, s>>>(xf, xi, c.Kd, 8);
            if (!run_sync(s, "prep")) return 1;

            std::printf("== %s seed %d: correctness vs fp64 and vs v0, T=1..8\n", c.name, seed);
            for (int warps : warpsv) {
                for (const char* tag : cvars) {
                    const int dec = variant_dec(tag);
                    for (int T = 1; T <= 8; ++T) {
                        if (!ck(cudaMemset(yg, 0xFF, ((size_t) 8 * c.N + 2 * GUARD) * 4), "sentinel")) return 1;  // 0xFF.. = NaN
                        unsigned* dcover = nullptr;
                        if (coverflag) {
                            if (!ck(cudaMalloc((void**) &dcover, (size_t) T * c.N * 4), "cover") ||
                                !ck(cudaMemset(dcover, 0, (size_t) T * c.N * 4), "cover0"))
                                return 1;
                        }
                        launch_variant(dec, warps, T, dws, xi, y, c.N, c.Kd, dcover, s);
                        if (!run_sync(s, tag)) return 1;

                        std::vector<float> guard0(GUARD), guard1(GUARD);
                        cudaMemcpy(guard0.data(), yg, GUARD * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(guard1.data(), yg + GUARD + (size_t) 8 * c.N, GUARD * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(cand.data(), y, (size_t) T * c.N * 4, cudaMemcpyDeviceToHost);

                        bool ok = true;
                        for (int g = 0; g < GUARD; ++g)
                            if (!std::isnan(guard0[g]) || !std::isnan(guard1[g])) { ok = false; break; }
                        if (!ok) { std::printf("  GUARD BROKEN %s T=%d warps=%d\n", tag, T, warps); ++bad; }
                        int nan = 0;
                        for (size_t i = 0; i < (size_t) T * c.N; ++i) if (std::isnan(cand[i])) ++nan;
                        if (nan) { std::printf("  NaN OUTPUT %s T=%d warps=%d count %d\n", tag, T, warps, nan); ++bad; }

                        const double e64 = rel_rms(cand, ref, T, c.N);
                        double mad = -1, erel = -1;
                        if (dec == DEC_V0) {
                            v0out = cand;
                        } else {
                            mad = max_abs_diff(cand, v0out, T, c.N);
                            erel = rel_rms_ff(cand, v0out, T, c.N);
                        }
                        if (e64 > 1e-2) { std::printf("  WRONG vs fp64 %s T=%d warps=%d rel rms %.3e\n", tag, T, warps, e64); ++bad; }
                        if (mad >= 0) std::printf("  %-4s T=%d warps=%d  rel_rms_fp64=%.2e  max_abs_vs_v0=%.2e  rel_rms_vs_v0=%.2e\n",
                                                  tag, T, warps, e64, mad, erel);
                        else std::printf("  %-4s T=%d warps=%d  rel_rms_fp64=%.2e\n", tag, T, warps, e64);

                        if (coverflag && dcover) {
                            std::vector<unsigned> hc((size_t) T * c.N);
                            cudaMemcpy(hc.data(), dcover, (size_t) T * c.N * 4, cudaMemcpyDeviceToHost);
                            size_t zero = 0, dup = 0;
                            for (size_t i = 0; i < hc.size(); ++i) { if (hc[i] == 0u) ++zero; if (hc[i] != 1u) ++dup; }
                            if (zero || dup) { std::printf("  COVER BROKEN %s T=%d warps=%d zero=%zu not1=%zu\n", tag, T, warps, zero, dup); ++bad; }
                            else std::printf("  COVER ok %s T=%d warps=%d (%zu cells exactly once)\n", tag, T, warps, hc.size());
                            cudaFree(dcover);
                        }
                    }
                }
            }
            cudaFree(dws);
        }

        // timing arm: seed-0 weights only, interleaved rounds
        {
            std::mt19937 rng(1234u + (unsigned) c.N);
            std::vector<uint8_t> w(bytes);
            for (auto& b : w) b = (uint8_t) (rng() & 0xff);
            std::uniform_real_distribution<float> ud(0.001f, 0.01f);
            for (size_t k = 0; k < nb; ++k) { const __half h = __float2half(ud(rng)); std::memcpy(&w[k * 136], &h, 2); }
            std::vector<uint8_t*> dw;
            for (size_t k = 0; k < copies; ++k) {
                uint8_t* d = nullptr;
                if (!ck(cudaMalloc((void**) &d, bytes), "malloc w") || !ck(cudaMemcpy(d, w.data(), bytes, cudaMemcpyHostToDevice), "copy w"))
                    return 1;
                dw.push_back(d);
            }
            K::quantize_q8_1_rows(xf, 8, c.Kd, xq, s);
            prep_x<<<(8 * c.Kd + 255) / 256, 256, 0, s>>>(xf, xi, c.Kd, 8);
            if (!run_sync(s, "prep")) return 1;

            std::printf("== %s timing (reps %d x rounds %d, interleaved arms)\n", c.name, reps, rounds);
            for (int T : tlist) {
                if (T < 1 || T > 8) continue;
                std::vector<float> us;
                collect([&](int k) { K::native_mmvq(23, dw[k], xq, y, c.Kd, c.N, T, s); }, reps, (int) copies, rounds, s, us);
                const Stat st_dp = stat_of(us);
                us.clear();
                Stat st_il{0, 0, 0};
                if (K::native_mmvq_il_supported(23, T, c.N)) {
                    collect([&](int k) { K::native_mmvq_il(23, dw[k], xq, xil, y, c.Kd, c.N, T, s); }, reps, (int) copies, rounds, s, us);
                    st_il = stat_of(us); us.clear();
                }
                collect([&](int) { prep_x<<<(T * c.Kd + 255) / 256, 256, 0, s>>>(xf, xi, c.Kd, T); }, reps, 1, rounds, s, us);
                const Stat st_pf = stat_of(us); us.clear();
                collect([&](int) { K::quantize_q8_1_rows(xf, T, c.Kd, xq, s); }, reps, 1, rounds, s, us);
                const Stat st_pq = stat_of(us); us.clear();
                K::quantize_q8_1_rows(xf, 8, c.Kd, xq, s);

                const double prod = (st_il.med > 0) ? std::min(st_dp.med, st_il.med) : st_dp.med;
                std::printf("SMALLQPN shape=%s T=%d variant=prod_dp4a med_us=%.2f p10_us=%.2f p90_us=%.2f\n", c.tag, T, st_dp.med, st_dp.p10, st_dp.p90);
                std::printf("SMALLQPN shape=%s T=%d variant=prod_il med_us=%.2f p10_us=%.2f p90_us=%.2f\n", c.tag, T, st_il.med, st_il.p10, st_il.p90);
                std::printf("SMALLQPN shape=%s T=%d variant=prep_f16 med_us=%.2f p10_us=%.2f p90_us=%.2f\n", c.tag, T, st_pf.med, st_pf.p10, st_pf.p90);
                std::printf("SMALLQPN shape=%s T=%d variant=prep_q8_1 med_us=%.2f p10_us=%.2f p90_us=%.2f\n", c.tag, T, st_pq.med, st_pq.p10, st_pq.p90);

                double best = 1e30; char bestlbl[64] = "-"; int bestw = 0; const char* besttag = "-";
                for (int warps : warpsv) {
                    for (const char* tag : variants) {
                        collect([&](int k) { launch_variant(variant_dec(tag), warps, T, dw[k], xi, y, c.N, c.Kd, nullptr, s); },
                                reps, (int) copies, rounds, s, us);
                        if (!run_sync(s, tag)) return 1;
                        const Stat st = stat_of(us); us.clear();
                        std::printf("SMALLQPN shape=%s T=%d variant=%s warps=%d med_us=%.2f p10_us=%.2f p90_us=%.2f\n",
                                    c.tag, T, tag, warps, st.med, st.p10, st.p90);
                        if (st.med < best) { best = st.med; bestw = warps; besttag = tag; }
                    }
                }
                std::snprintf(bestlbl, sizeof(bestlbl), "%s_w%d", besttag, bestw);
                std::printf("SMALLQPN shape=%s T=%d summary=1 prod_med_us=%.2f best=%s best_med_us=%.2f prep_f16_us=%.2f ratio_best_over_prod=%.3f ratio_best_plus_prep_over_prod=%.3f\n",
                            c.tag, T, prod, bestlbl, best, st_pf.med, best / prod, (best + st_pf.med) / prod);
            }
            for (void* d : dw) cudaFree(d);
        }
        cudaFree(xf); cudaFree(yg); cudaFree(xq); cudaFree(xil); cudaFree(xi);
    }
    std::printf("qpn_iq4_small_bench: %s\n", bad ? "FAILED" : "ok");
    return bad ? 1 : 0;
}

// V2 (spec section "supprimer les tuiles MMA inutiles a petit T") - STOPPED, NOT IMPLEMENTED.
//
// Coverage of the fragment map as it stands (verified against the emitted accumulator map, see the COVER mode):
//   row (token) = (lane & 3) + 4 * ((lane & 16) != 0)          -> one of eight tokens, chosen by the LANE
//   column      = qp*8 + col,  col = (i&1) | 2*((lane>>1)&1) | 4*(i>>2)   -> eight distinct outputs of the warp
//   MMA index m = 0..7 inside a 32-value sub-block selects which four k-positions of that sub-block feed the
//                   instruction (operands aw[2m], aw[2m+1]); it does NOT select a token tile.
// Consequence: every mma.sync.m8n8k4 in the loop is warp-wide SIMT over all eight rows r=0..7 at once, and each m
// contributes the k-slice 8m..8m+3 to outputs that are already needed for every valid token r<M. There is no MMA
// whose "active rows are all outside T": dropping an m for T<8 would delete a k-slice from the FP32 accumulator of
// the valid rows, which the spec forbids ("conserver le meme ordre de scaling et de reduction").
// To skip instructions at T=2,3,4 the token axis would have to move from the lane map into the accumulator column
// axis (e.g. 2 tokens x 4 columns per MMA), and the weights would have to be re-fed with a different B map. That is
// precisely the fragment-map change the spec excludes ("Si la carte des fragments empeche de supprimer des tuiles
// sans changer le mapping, documenter pourquoi et ne pas forcer V2"). It is also not a small edit here: aw, qw, the
// cs[] scatter and the shuffle-scaled source lanes (src[4]) are all derived from the same map.
// V1 (removing the 8192-entry shared table) is therefore the whole implementable scope of this prototype.
