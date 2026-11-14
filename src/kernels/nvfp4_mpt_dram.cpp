// mpt=1 vs mpt=8 on a DRAM-bound working set: the same 512 tokens are served by the same
// 64 expert blobs (64 x 2.76 MB = 177 MB, far past the 6 MB L2).  mpt=1 needs one weight pass
// per token (512 passes), mpt=8 needs one per eight tokens (64 passes): the only difference is
// how many tokens ride on each read of the weights.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <fstream>
#include <string>
#include "strata/kernels/native_nvfp4_tc.hpp"
#include "strata/kernels/iq_kernels.hpp"
namespace k = strata::kernels;
static const int N = 2560, FF = 640, G = 64, MPT = 8;
static const int T = G * MPT;                      // 512 tokens
#define CK(x, w) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e_)); std::exit(1); } } while (0)
#define MAL(p, n, w) CK(cudaMalloc((void**) &(p), (size_t)(n)), w)
int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: nvfp4_mpt_dram experts.bin\n"); return 2; }
    const k::NativeExpertLayout L = k::native_expert_layout(40, 40, N, FF);
    const size_t layer_bytes = 512ull * L.bytes;
    std::ifstream f(argv[1], std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
    std::vector<uint8_t> host((size_t) G * L.bytes);
    for (int g = 0; g < G; ++g) {
        f.seekg((std::streamoff) ((size_t) g * L.bytes));
        if (!f.read((char*) host.data() + (size_t) g * L.bytes, (std::streamsize) L.bytes)) {
            std::fprintf(stderr, "short read at %d\n", g); return 2;
        }
    }
    uint8_t* db = nullptr;
    MAL(db, host.size(), "db");
    CK(cudaMemcpy(db, host.data(), host.size(), cudaMemcpyHostToDevice), "h2d");
    // mpt=1 declares T groups (one entry each) but eight consecutive entries share one blob, so the
    // pointer table indexes the blob by g / MPT; mpt=8 declares G groups with a distinct blob each.
    std::vector<unsigned long long> ptrA((size_t) T), ptrB((size_t) G);
    for (int i = 0; i < T; ++i) ptrA[i] = (unsigned long long) (db + (size_t) (i / MPT) * L.bytes);
    for (int g = 0; g < G; ++g) ptrB[g] = (unsigned long long) (db + (size_t) g * L.bytes);
    unsigned long long *dptrA = nullptr, *dptrB = nullptr;
    MAL(dptrA, 8 * T, "dpA");
    CK(cudaMemcpy(dptrA, ptrA.data(), 8 * T, cudaMemcpyHostToDevice), "pA2d");
    MAL(dptrB, 8 * G, "dpB");
    CK(cudaMemcpy(dptrB, ptrB.data(), 8 * G, cudaMemcpyHostToDevice), "pB2d");
    // activations
    std::vector<float> x((size_t) T * N);
    srand(7);
    for (float& v : x) v = ((rand() % 2000) - 1000) / 500.f;
    float* dx = nullptr;
    MAL(dx, x.size() * 4, "dx");
    CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x2d");
    void* dxq = nullptr;
    MAL(dxq, (size_t) T * N / 32 * 36, "xq");
    k::quantize_q8_1_rows(dx, T, N, dxq, nullptr);
    half* dxh = nullptr;
    CK(cudaMalloc((void**) &dxh, (size_t) T * N * 2), "xh");
    k::native_nvfp4_tc_quantize_activations(dxq, dxh, T, N, nullptr);
    float* dout = nullptr;
    MAL(dout, (size_t) T * FF * 4, "out");
    CK(cudaMemset(dout, 0, (size_t) T * FF * 4), "z");
    const size_t gu = (size_t) FF * (N / 64) * 36;
    // mpt=1: G*MPT entries, one token each
    std::vector<int32_t> sA(T + 1), tA(T), dA(T);
    for (int i = 0; i <= T; ++i) sA[i] = i;
    for (int i = 0; i < T; ++i) { tA[i] = i; dA[i] = i; }
    // mpt=8: G entries, eight tokens each
    std::vector<int32_t> sB(G + 1), tB((size_t) G * MPT), dB((size_t) G * MPT);
    for (int i = 0; i <= G; ++i) sB[i] = i;
    for (int g = 0; g < G; ++g) {
        for (int k = 0; k < MPT; ++k) { tB[(size_t) g * MPT + k] = g * MPT + k; dB[(size_t) g * MPT + k] = g * MPT + k; }
    }
    int32_t *dsA, *dtA, *ddA, *dsB, *dtB, *ddB, *dn;
    MAL(dsA, 4 * (T + 1), "sA"); CK(cudaMemcpy(dsA, sA.data(), 4 * (T + 1), cudaMemcpyHostToDevice), "sA");
    MAL(dtA, 4 * T, "tA"); CK(cudaMemcpy(dtA, tA.data(), 4 * T, cudaMemcpyHostToDevice), "tA");
    MAL(ddA, 4 * T, "dA"); CK(cudaMemcpy(ddA, dA.data(), 4 * T, cudaMemcpyHostToDevice), "dA");
    MAL(dsB, 4 * (G + 1), "sB"); CK(cudaMemcpy(dsB, sB.data(), 4 * (G + 1), cudaMemcpyHostToDevice), "sB");
    MAL(dtB, 4 * (size_t) G * MPT, "tB"); CK(cudaMemcpy(dtB, tB.data(), 4 * (size_t) G * MPT, cudaMemcpyHostToDevice), "tB");
    MAL(ddB, 4 * (size_t) G * MPT, "dB"); CK(cudaMemcpy(ddB, dB.data(), 4 * (size_t) G * MPT, cudaMemcpyHostToDevice), "dB");
    MAL(dn, 4, "dn");
    const int32_t ngA = T, ngB = G;
    auto runA = [&] { CK(cudaMemcpy(dn, &ngA, 4, cudaMemcpyHostToDevice), "ngA");
        k::native_nvfp4_tc_run(dptrA, 0, L.bytes, L.tail_off, 0, dxh, dsA, dn, dtA, ddA, dout, N, FF, T, 1, FF, 8, 1, nullptr); };
    auto runB = [&] { CK(cudaMemcpy(dn, &ngB, 4, cudaMemcpyHostToDevice), "ngB");
        k::native_nvfp4_tc_run(dptrB, 0, L.bytes, L.tail_off, 0, dxh, dsB, dn, dtB, ddB, dout, N, FF, T, MPT, FF, 8, 1, nullptr); };
    // A2: the eight tokens of an entry are NOT consecutive - the prefill routes an expert to
    // scattered positions.  ent_base gives each entry its own row base.
    std::vector<int32_t> tC((size_t) G * MPT), dC((size_t) G * MPT), bsC(G + 1);
    for (int g = 0; g < G; ++g) {
        bsC[g] = g * MPT;
        for (int k = 0; k < MPT; ++k) {
            const int tok = (g * 37 + k * 101) % T;   // scattered, still a permutation of 0..T-1
            tC[(size_t) g * MPT + k] = tok;
            dC[(size_t) g * MPT + k] = g * MPT + k;   // destinations are consecutive: out row = d0 + rr
        }
    }
    bsC[G] = G * MPT;   // ent_base needs ng+1 entries: the last entry s ntok is the gap to this sentinel
    int32_t *dtC = nullptr, *ddC = nullptr, *dbC = nullptr;
    MAL(dtC, 4 * (size_t) G * MPT, "tC"); CK(cudaMemcpy(dtC, tC.data(), 4 * (size_t) G * MPT, cudaMemcpyHostToDevice), "tC");
    MAL(ddC, 4 * (size_t) G * MPT, "dC"); CK(cudaMemcpy(ddC, dC.data(), 4 * (size_t) G * MPT, cudaMemcpyHostToDevice), "dC");
    MAL(dbC, 4 * (G + 1), "bC"); CK(cudaMemcpy(dbC, bsC.data(), 4 * (G + 1), cudaMemcpyHostToDevice), "bC");
    float* doutC = nullptr;
    MAL(doutC, (size_t) T * FF * 4, "outC");
    CK(cudaMemset(doutC, 0, (size_t) T * FF * 4), "zC");
    auto runC = [&] { CK(cudaMemcpy(dn, &ngB, 4, cudaMemcpyHostToDevice), "ngC");
        k::native_nvfp4_tc_run(dptrB, 0, L.bytes, L.tail_off, 0, dxh, dsB, dn, dtC, ddC, doutC, N, FF, T, MPT, FF, 8, 1, nullptr, dbC); };
    runA(); CK(cudaDeviceSynchronize(), "wA");
    runB(); CK(cudaDeviceSynchronize(), "wB");
    const double wbytes = (double) G * L.bytes;
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    const int IT = 30;
    float bestA = 1e30f, bestB = 1e30f;
    for (int i = 0; i < IT; ++i) {
        cudaEventRecord(a); runA(); cudaEventRecord(b); CK(cudaEventSynchronize(b), "A");
        float ms = 0; cudaEventElapsedTime(&ms, a, b); bestA = ms < bestA ? ms : bestA;
    }
    for (int i = 0; i < IT; ++i) {
        cudaEventRecord(a); runB(); cudaEventRecord(b); CK(cudaEventSynchronize(b), "B");
        float ms = 0; cudaEventElapsedTime(&ms, a, b); bestB = ms < bestB ? ms : bestB;
    }
    // A2 check: the same scattered (expert, token) pairs served one token at a time (mpt=1) and
    // eight at a time (mpt=8 with ent_base).  Same blobs, same tokens, same destinations.
    std::vector<int32_t> sD(T + 1), tD(T), dD(T);
    for (int i = 0; i <= T; ++i) sD[i] = i;
    for (int i = 0; i < T; ++i) { tD[i] = tC[i]; dD[i] = i; }   // same pairs, one token per entry
    int32_t *dsD = nullptr, *dtD = nullptr, *ddD = nullptr;
    MAL(dsD, 4 * (T + 1), "sD"); CK(cudaMemcpy(dsD, sD.data(), 4 * (T + 1), cudaMemcpyHostToDevice), "sD");
    MAL(dtD, 4 * T, "tD"); CK(cudaMemcpy(dtD, tD.data(), 4 * T, cudaMemcpyHostToDevice), "tD");
    MAL(ddD, 4 * T, "dD"); CK(cudaMemcpy(ddD, dD.data(), 4 * T, cudaMemcpyHostToDevice), "dD");
    float* doutD = nullptr;
    MAL(doutD, (size_t) T * FF * 4, "outD");
    CK(cudaMemset(doutD, 0, (size_t) T * FF * 4), "zD");
    CK(cudaMemcpy(dn, &ngA, 4, cudaMemcpyHostToDevice), "ngD");
    k::native_nvfp4_tc_run(dptrA, 0, L.bytes, L.tail_off, 0, dxh, dsD, dn, dtD, ddD, doutD, N, FF, T, 1, FF, 8, 1, nullptr);
    CK(cudaDeviceSynchronize(), "A2d");
    std::vector<float> oA((size_t) T * FF);
    CK(cudaMemcpy(oA.data(), doutD, oA.size() * 4, cudaMemcpyDeviceToHost), "oA");
    runC(); CK(cudaDeviceSynchronize(), "A2c");
    std::vector<float> oC((size_t) T * FF);
    CK(cudaMemcpy(oC.data(), doutC, oC.size() * 4, cudaMemcpyDeviceToHost), "oC");
    double numA = 0, denA = 0;
    for (size_t i = 0; i < oA.size(); ++i) { const double d = (double) oC[i] - (double) oA[i]; numA += d * d; denA += (double) oA[i] * oA[i]; }
    std::printf("A2 tokens disperses via ent_base vs mpt1 : rel=%.6f%%\n", 100 * std::sqrt(numA / denA));
    int dev = 0, bus = 0, clk = 0; cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, dev);
    cudaDeviceGetAttribute(&clk, cudaDevAttrMemoryClockRate, dev);
    const double peak = 2.0 * clk * 1e3 * (bus / 8) / 1e9;
    std::printf("512 tokens, %d experts, poids lu = %.0f Mo\n", G, wbytes / 1e6);
    std::printf("  mpt1 : %7.3f ms  %6.1f GB/s/passe  %d passes  -> %7.1f tok/s  (%.0f%% pic)\n",
                bestA, wbytes / bestA / 1e6, T, T * 1000.0 / bestA, 100.0 * (wbytes / bestA / 1e6) / peak);
    std::printf("  mpt8 : %7.3f ms  %6.1f GB/s/passe  %d passes  -> %7.1f tok/s  (%.0f%% pic)\n",
                bestB, wbytes / bestB / 1e6, G, T * 1000.0 / bestB, 100.0 * (wbytes / bestB / 1e6) / peak);
    std::printf("  gain : %.2fx\n", bestA / bestB);
    return 0;
}
