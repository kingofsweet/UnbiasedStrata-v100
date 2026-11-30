// v100opt A: the sFNX HC read, one launch vs the split form: bitwise parity and time (stream and graph)
// usage: hc_sfnx_split_test [reps] [device]   (defaults 200, 0)
#include "strata/kernels/hc_sfnx.hpp"
#include "strata/kernels/fused_gr.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace K = strata::kernels;

#define CK(call) do { const cudaError_t e_ = (call); if (e_ != cudaSuccess) { std::fprintf(stderr, "HS error %s: %s\n", #call, cudaGetErrorString(e_)); return 1; } } while (0)

static constexpr int N = 2560, HC = 4, D = N * HC, LR = 320, TMAX = 8;
static constexpr int64_t NB = (int64_t) LR * D / 32;   // 102400 Q8_0 blocks a matrix, 34 bytes each

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

// sFNX's Q8 layout: bytes 0-1 the fp16 scale of 0.002 (little endian), bytes 2-33 the int8 codes
static void fill_q8(std::vector<uint8_t>& buf, std::mt19937& rng) {
    std::uniform_int_distribution<int> q(-127, 127);
    const uint16_t hb = __half_as_ushort(__float2half(0.002f));
    for (int64_t b = 0; b < NB; ++b) {
        uint8_t* p = buf.data() + (size_t) b * 34;
        p[0] = (uint8_t) (hb & 0xffu);
        p[1] = (uint8_t) (hb >> 8);
        for (int i = 2; i < 34; ++i) p[i] = (uint8_t) (int8_t) q(rng);
    }
}

static uint16_t bf16_of(float v) {
    uint32_t b; std::memcpy(&b, &v, 4);
    return (uint16_t) (b >> 16);
}

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 200;
    const int device = argc > 2 ? std::atoi(argv[2]) : 0;
    const char* gv = std::getenv("STRATA_HC_SFNX_GRID");
    std::printf("HS env STRATA_HC_SFNX_GRID=%s\n", gv ? gv : "unset");

    CK(cudaSetDevice(device));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    std::mt19937 rng(4321);

    // ---- the Q8_0 projections, host-filled then converted in place on the device
    std::vector<uint8_t> hq((size_t) NB * 34);
    fill_q8(hq, rng);
    uint8_t *q8_down = nullptr, *q8_up = nullptr;
    CK(cudaMalloc((void**) &q8_down, (size_t) NB * 34));
    CK(cudaMalloc((void**) &q8_up, (size_t) NB * 34));
    CK(cudaMemcpy(q8_down, hq.data(), (size_t) NB * 34, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(q8_up, hq.data(), (size_t) NB * 34, cudaMemcpyHostToDevice));
    std::string err;
    if (!K::hc_sfnx_convert(q8_down, NB, err)) { std::fprintf(stderr, "HS error hc_sfnx_convert(down): %s\n", err.c_str()); return 1; }
    if (!K::hc_sfnx_convert(q8_up, NB, err)) { std::fprintf(stderr, "HS error hc_sfnx_convert(up): %s\n", err.c_str()); return 1; }
    if (!K::hc_sfnx_prepare(err)) { std::fprintf(stderr, "HS error hc_sfnx_prepare: %s\n", err.c_str()); return 1; }

    // ---- weights
    std::vector<float> w_norm((size_t) D);
    {
        std::uniform_real_distribution<float> u(0.5f, 1.5f);
        for (float& v : w_norm) v = u(rng);
    }
    std::vector<uint16_t> w_inject((size_t) HC * D);
    {
        std::uniform_real_distribution<float> u(0.0f, 0.02f);
        for (uint16_t& v : w_inject) v = bf16_of(u(rng));
    }

    // ---- activations
    std::vector<float> R0((size_t) TMAX * D), bo((size_t) TMAX * N), injp((size_t) TMAX * HC);
    {
        std::uniform_real_distribution<float> u01(0.0f, 1.0f), u005(0.0f, 0.5f);
        for (float& v : R0) v = u01(rng);
        for (float& v : bo) v = u005(rng);
        for (float& v : injp) v = u01(rng);
    }
    float *R = nullptr, *mixed = nullptr, *inject = nullptr, *scratch = nullptr;
    CK(cudaMalloc((void**) &R, (size_t) TMAX * D * sizeof(float)));
    CK(cudaMalloc((void**) &mixed, (size_t) TMAX * N * sizeof(float)));
    CK(cudaMalloc((void**) &inject, (size_t) TMAX * HC * sizeof(float)));
    CK(cudaMalloc((void**) &scratch, (size_t) TMAX * HC * N * sizeof(float)));

    // ---- the per-token arguments
    K::FusedGrArgs args[TMAX];
    float* w_norm_d = nullptr; uint16_t* w_inject_d = nullptr;
    CK(cudaMalloc((void**) &w_norm_d, (size_t) D * sizeof(float)));
    CK(cudaMalloc((void**) &w_inject_d, (size_t) HC * D * sizeof(uint16_t)));
    CK(cudaMemcpy(w_norm_d, w_norm.data(), (size_t) D * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(w_inject_d, w_inject.data(), (size_t) HC * D * sizeof(uint16_t), cudaMemcpyHostToDevice));
    for (int t = 0; t < TMAX; ++t) {
        K::FusedGrArgs& x = args[t];
        x.R = R + (size_t) t * D;
        x.R_out = R + (size_t) t * D;
        x.apply = true;
        x.bo_prev = bo.data() + (size_t) t * N;
        x.inj_prev = injp.data() + (size_t) t * HC;
        x.w_norm = w_norm_d;
        x.q8_down = q8_down;
        x.q8_up = q8_up;
        x.w_inject = w_inject_d;
        x.eps = 1e-6f;
        x.inject_out = inject + (size_t) t * HC;
        x.mixed = mixed + (size_t) t * N;
    }

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    // bo and injp stay host-side here: the read's `apply` half is checked for contiguity only on the device buffers
    // it owns, and k_hc reads bo_prev / inj_prev from the pointers it is given (the device copies below).
    float* bo_d = nullptr; float* injp_d = nullptr;
    CK(cudaMalloc((void**) &bo_d, (size_t) TMAX * N * sizeof(float)));
    CK(cudaMalloc((void**) &injp_d, (size_t) TMAX * HC * sizeof(float)));
    CK(cudaMemcpy(bo_d, bo.data(), (size_t) TMAX * N * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(injp_d, injp.data(), (size_t) TMAX * HC * sizeof(float), cudaMemcpyHostToDevice));
    for (int t = 0; t < TMAX; ++t) {
        args[t].bo_prev = bo_d + (size_t) t * N;
        args[t].inj_prev = injp_d + (size_t) t * HC;
    }

    bool failed = false;
    for (int T = 1; T <= TMAX; ++T) {
        // ---------------- parity: the one-launch read vs the split form, bitwise
        std::vector<float> refR, refM, refI;
        for (int mode = 0; mode < 2; ++mode) {
            const bool split = mode == 1;
            CK(cudaMemcpy(R, R0.data(), (size_t) T * D * sizeof(float), cudaMemcpyHostToDevice));
            K::hc_sfnx_set_split(device, split);
            K::hc_sfnx_read(args, T, scratch, (void*) st);
            CK(cudaGetLastError());
            CK(cudaStreamSynchronize(st));
            std::vector<float> r((size_t) T * D), m((size_t) T * N), i((size_t) T * HC);
            CK(cudaMemcpy(r.data(), R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(m.data(), mixed, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(i.data(), inject, (size_t) T * HC * sizeof(float), cudaMemcpyDeviceToHost));
            if (mode == 0) { refR = std::move(r); refM = std::move(m); refI = std::move(i); }
            else {
                const bool okr = refR == r, okm = refM == m, oki = refI == i;
                std::printf("HS T=%d parity R=%s mixed=%s inject=%s\n", T, okr ? "ok" : "DIFF",
                            okm ? "ok" : "DIFF", oki ? "ok" : "DIFF");
                if (!okr || !okm || !oki) failed = true;
            }
        }

        // ---------------- time (stream): 20 warmup calls, then reps calls, a reused event pair
        double sf = 0.0, ss = 0.0, gf = 0.0, gs = 0.0;
        for (int mode = 0; mode < 2; ++mode) {
            const bool split = mode == 1;
            K::hc_sfnx_set_split(device, split);
            for (int i = 0; i < 20; ++i) K::hc_sfnx_read(args, T, scratch, (void*) st);
            CK(cudaStreamSynchronize(st));
            std::vector<double> v;
            for (int i = 0; i < reps; ++i) {
                CK(cudaEventRecord(ev0, st));
                K::hc_sfnx_read(args, T, scratch, (void*) st);
                CK(cudaEventRecord(ev1, st));
                CK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, ev0, ev1));
                v.push_back((double) ms * 1000.0);
            }
            if (mode == 0) sf = median(v); else ss = median(v);
        }

        // ---------------- time (graph): a captured graph of 10 consecutive calls, reps launches
        for (int mode = 0; mode < 2; ++mode) {
            const bool split = mode == 1;
            K::hc_sfnx_set_split(device, split);
            cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            for (int i = 0; i < 10; ++i) K::hc_sfnx_read(args, T, scratch, (void*) st);
            CK(cudaStreamEndCapture(st, &graph));
            CK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
            std::vector<double> v;
            for (int i = 0; i < reps; ++i) {
                CK(cudaEventRecord(ev0, st));
                CK(cudaGraphLaunch(exec, st));
                CK(cudaEventRecord(ev1, st));
                CK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, ev0, ev1));
                v.push_back((double) ms * 1000.0 / 10.0);
            }
            CK(cudaGraphExecDestroy(exec));
            CK(cudaGraphDestroy(graph));
            if (mode == 0) gf = median(v); else gs = median(v);
        }

        std::printf("HS T=%d stream fused=%.2f split=%.2f graph fused=%.2f split=%.2f\n", T, sf, ss, gf, gs);
    }

    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    CK(cudaStreamDestroy(st));
    if (failed) { std::printf("hc_sfnx_split_test: FAILED\n"); return 1; }
    std::printf("hc_sfnx_split_test: ok\n");
    return 0;
}
