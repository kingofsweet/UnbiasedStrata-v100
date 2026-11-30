// src/kernels/router_chain_bench.cpp - what the FFN-side router chain of one layer costs in a captured graph:
// the router GEMV (bf16 [512][2560], T rows), the top-10, the doorbell publish; 48 layers' worth with distinct
// weights (cold), as one graph, per-layer microseconds.  Bench only (no parity: the kernels are the engine's own).
//
//     build/router_chain_bench [T=2] [reps=20]
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)


int legacy_main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int T = argc > 1 ? std::atoi(argv[1]) : 2;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 20;
    const bool c2_only = argc > 1 && std::strcmp(argv[1], "c2only") == 0;
    const int L = 48, N = 2560, NE = 512, KK = 10;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> w((size_t) NE * N);
    for (auto& x : w) {
        const float f = 0.05f * nd(rng);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        x = (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
    }
    std::vector<float> xh((size_t) T * N);
    for (auto& x : xh) x = nd(rng);
    std::vector<uint16_t*> dw(L);
    for (int l = 0; l < L; ++l) {
        CK(cudaMalloc((void**) &dw[l], w.size() * 2));
        CK(cudaMemcpy(dw[l], w.data(), w.size() * 2, cudaMemcpyHostToDevice));
    }
    float *dx, *dlog, *dwt, *dxo;
    int32_t *dids, *dids_o, *dres;
    CK(cudaMalloc((void**) &dx, xh.size() * 4));
    CK(cudaMemcpy(dx, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc((void**) &dlog, (size_t) T * NE * 4));
    CK(cudaMalloc((void**) &dwt, (size_t) T * KK * 4));
    CK(cudaMalloc((void**) &dids, (size_t) T * KK * 4));
    CK(cudaMalloc((void**) &dids_o, (size_t) T * KK * 4));
    CK(cudaMalloc((void**) &dxo, xh.size() * 4));
    CK(cudaMalloc((void**) &dres, NE * 4));
    std::vector<int32_t> res(NE);
    for (int i = 0; i < NE; ++i) res[i] = i;
    CK(cudaMemcpy(dres, res.data(), NE * 4, cudaMemcpyHostToDevice));
    uint32_t* hseq;
    CK(cudaHostAlloc((void**) &hseq, 64, cudaHostAllocMapped | cudaHostAllocPortable));
    *hseq = 0;
    uint32_t* dseq;
    CK(cudaHostGetDevicePointer((void**) &dseq, hseq, 0));
    int* dz;
    CK(cudaMalloc((void**) &dz, 16));
    CK(cudaMemset(dz, 0, 16));
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    {   // outputs of the router GEMV for several shapes and token counts as FNV hashes: compare across STRATA_MMVF_PF=0/1
        const int shapes[][2] = {{2560, 512}, {2560, 256}, {2560, 64}, {1280, 513}, {640, 100}, {4096, 50}, {2048, 7}, {256, 33}, {8192, 90}};
        for (const auto& sh : shapes) {
            const int ni = sh[0], no = sh[1];
            std::vector<uint16_t> wh((size_t) no * ni);
            for (auto& v : wh) {
                const float f = 0.05f * nd(rng);
                uint32_t u;
                std::memcpy(&u, &f, 4);
                v = (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
            }
            std::vector<float> xs((size_t) 8 * ni);
            for (auto& v : xs) v = nd(rng);
            uint16_t* dwp;
            float *dxp, *dyp;
            CK(cudaMalloc((void**) &dwp, wh.size() * 2));
            CK(cudaMemcpy(dwp, wh.data(), wh.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMalloc((void**) &dxp, xs.size() * 4));
            CK(cudaMemcpy(dxp, xs.data(), xs.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc((void**) &dyp, (size_t) 8 * no * 4));
            for (int tk = 1; tk <= 8; ++tk) {
                CK(cudaMemset(dyp, 0xff, (size_t) 8 * no * 4));
                K::bf16_gemv_fp32_mmvf_multi(dxp, ni, dwp, dyp, no, ni, no, tk, s);
                CK(cudaStreamSynchronize(s));
                std::vector<float> yh((size_t) 8 * no);
                CK(cudaMemcpy(yh.data(), dyp, yh.size() * 4, cudaMemcpyDeviceToHost));
                unsigned long long h = 1469598103934665603ull;
                for (size_t b = 0; b < yh.size() * 4; ++b) h = (h ^ ((const unsigned char*) yh.data())[b]) * 1099511628211ull;
                std::printf("PARITY n_in %d n_out %d T %d hash %016llx\n", ni, no, tk, h);
            }
            cudaFree(dwp); cudaFree(dxp); cudaFree(dyp);
        }
    }
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    {   // the BF16 GEMV by shape and token count, 48 distinct weight copies in one graph: us per call (STRATA_MMVF_PF=0 / 1 to compare)
        const int outs[] = {512, 256, 128, 64, 48, 8, 1};
        const int ins[] = {2560, 2560, 2560, 2560, 2560, 2560, 2560};
        for (int si = 0; si < 7; ++si) {
            const int no = outs[si], ni = ins[si];
            std::vector<uint16_t*> dws(L);
            for (int l = 0; l < L; ++l) {
                CK(cudaMalloc((void**) &dws[l], (size_t) no * ni * 2));
                CK(cudaMemcpy(dws[l], w.data(), (size_t) no * ni * 2 < w.size() * 2 ? (size_t) no * ni * 2 : w.size() * 2, cudaMemcpyHostToDevice));
            }
            for (int tk : {1, 2, 3, 4, 6}) {
                cudaGraph_t g;
                cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                for (int l = 0; l < L; ++l) K::bf16_gemv_fp32_mmvf_multi(dx, N, dws[l], dlog, NE, ni, no, tk, s);
                CK(cudaStreamEndCapture(s, &g));
                CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                for (int i = 0; i < 5; ++i) CK(cudaGraphLaunch(ge, s));
                CK(cudaStreamSynchronize(s));
                std::vector<float> ms;
                for (int r = 0; r < reps; ++r) {
                    CK(cudaEventRecord(e0, s));
                    CK(cudaGraphLaunch(ge, s));
                    CK(cudaEventRecord(e1, s));
                    CK(cudaEventSynchronize(e1));
                    float m = 0;
                    CK(cudaEventElapsedTime(&m, e0, e1));
                    ms.push_back(m);
                }
                std::sort(ms.begin(), ms.end());
                std::printf("SHAPE n_in %d n_out %3d T %d : %6.2f us per call\n", ni, no, tk, 1e3 * ms[ms.size() / 2] / L);
                cudaGraphExecDestroy(ge);
                cudaGraphDestroy(g);
            }
            for (int l = 0; l < L; ++l) cudaFree(dws[l]);
        }
    }
    // mode bits: 1 mmvf, 2 route, 4 doorbell, 8 an empty kernel per layer (the node floor)
    const char* names[] = {"empty node", "mmvf", "route", "mmvf+route", "doorbell", "mmvf+doorbell", "route+doorbell", "mmvf+route+doorbell"};
    for (int mode = 0; mode < 8; ++mode) {
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < L; ++l) {
            if (mode == 0) K::gpu_stamp((unsigned long long*) dz, 0, s);
            if (mode & 1) K::bf16_gemv_fp32_mmvf_multi(dx, N, dw[l], dlog, NE, N, NE, T, s);
            if (mode & 2) K::native_router_top10_multi(dlog, dids, dwt, T, s);
            if (mode & 4) K::doorbell_publish_res(dx, dids, dres, NE, (int64_t) T * N, (int64_t) T * KK, dxo, dids_o, dseq, s);
        }
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        for (int i = 0; i < 5; ++i) CK(cudaGraphLaunch(ge, s));
        CK(cudaStreamSynchronize(s));
        std::vector<float> ms;
        for (int r = 0; r < reps; ++r) {
            CK(cudaEventRecord(e0, s));
            CK(cudaGraphLaunch(ge, s));
            CK(cudaEventRecord(e1, s));
            CK(cudaEventSynchronize(e1));
            float m = 0;
            CK(cudaEventElapsedTime(&m, e0, e1));
            ms.push_back(m);
        }
        std::sort(ms.begin(), ms.end());
        std::printf("T %d %-20s : %6.2f us per layer (median of %d graphs of %d layers)\n", T, names[mode], 1e3 * ms[ms.size() / 2] / L, reps, L);
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
    }
    // ===== C2+C3: fused (native_router_top10_plan_bell) vs unfused (top10 -> resident_plan -> doorbell_publish_res)
    // GPU parity (bit-exact) then fused-vs-unfused graph timing. Bench only; existing chains above unchanged.
    {
        const int maxT = 8, capx = 128; const int64_t n_exp = NE; const int k = KK; const long long blob = 1024;
        const uint32_t ring = 1u;
        float *c2_dlog, *c2_dx, *c2_dwt, *c2_dxo;
        int32_t *c2_ids, *c2_ids_o, *c2_res, *c2_plan;
        uint32_t *c2_skip;
        uint8_t* c2_arena;
        uint32_t* c2_hseq; uint32_t* c2_seq;
        CK(cudaMalloc((void**) &c2_dlog, (size_t) maxT * n_exp * 4));
        CK(cudaMalloc((void**) &c2_dx, (size_t) maxT * N * 4));
        CK(cudaMalloc((void**) &c2_dwt, (size_t) maxT * k * 4));
        CK(cudaMalloc((void**) &c2_dxo, (size_t) maxT * N * 4));
        CK(cudaMalloc((void**) &c2_ids, (size_t) maxT * k * 4));
        CK(cudaMalloc((void**) &c2_ids_o, (size_t) maxT * k * 4));
        CK(cudaMalloc((void**) &c2_res, n_exp * 4));
        CK(cudaMalloc((void**) &c2_plan, 1024 * 4));
        CK(cudaMalloc((void**) &c2_skip, 4));
        CK(cudaMalloc((void**) &c2_arena, (size_t) n_exp * blob));
        CK(cudaHostAlloc((void**) &c2_hseq, 64, cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaHostGetDevicePointer((void**) &c2_seq, c2_hseq, 0));
        std::mt19937 pnd_rng(12345);
        std::normal_distribution<float> pnd(0.f, 1.f);
        bool par_ok = true;
        const int seed_list[] = {0, 1, 2, 3, 4};
        const int scen_pct[] = {0, 5, 25, 100};   // % of distinct routed experts forced non-resident
        for (int seed : seed_list) {
            for (int sc = 0; sc < 4; ++sc) {
                for (int t = 2; t <= 8; ++t) {
                    std::mt19937 lr((unsigned) seed * 1000u + (unsigned) t);
                    std::vector<float> lh((size_t) t * n_exp);
                    for (auto& v : lh) v = pnd(lr);
                    CK(cudaMemcpy(c2_dlog, lh.data(), lh.size() * 4, cudaMemcpyHostToDevice));
                    std::vector<float> xh((size_t) t * N);
                    for (auto& v : xh) v = pnd(lr);
                    CK(cudaMemcpy(c2_dx, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice));
                    std::vector<int32_t> res(n_exp);
                    for (int i = 0; i < n_exp; ++i) res[i] = i;
                    CK(cudaMemcpy(c2_res, res.data(), n_exp * 4, cudaMemcpyHostToDevice));
                    // baseline top10 (all resident) to learn which experts the window routes
                    CK(cudaMemset(c2_ids, 0xAA, (size_t) t * k * 4));
                    CK(cudaMemset(c2_dwt, 0xAA, (size_t) t * k * 4));
                    K::native_router_top10_multi(c2_dlog, c2_ids, c2_dwt, t, s);
                    CK(cudaGetLastError()); CK(cudaStreamSynchronize(s));
                    std::vector<int32_t> ids_h((size_t) t * k);
                    CK(cudaMemcpy(ids_h.data(), c2_ids, ids_h.size() * 4, cudaMemcpyDeviceToHost));
                    std::vector<int32_t> distinct;
                    for (int v : ids_h) { bool found = false; for (int d : distinct) if (d == v) found = true; if (!found) distinct.push_back(v); }
                    std::sort(distinct.begin(), distinct.end());
                    const int mark = (int) ((long long) scen_pct[sc] * (int) distinct.size() / 100);
                    for (int m = 0; m < mark; ++m) res[distinct[m]] = -1;
                    CK(cudaMemcpy(c2_res, res.data(), n_exp * 4, cudaMemcpyHostToDevice));
                    *c2_hseq = 0u;
                    // UNFUSED chain
                    CK(cudaMemset(c2_ids, 0xAA, (size_t) t * k * 4));
                    CK(cudaMemset(c2_dwt, 0xAA, (size_t) t * k * 4));
                    CK(cudaMemset(c2_ids_o, 0xAA, (size_t) t * k * 4));
                    CK(cudaMemset(c2_dxo, 0xAA, (size_t) t * N * 4));
                    CK(cudaMemset(c2_plan, 0xAA, 1024 * 4));
                    CK(cudaMemset(c2_skip, 0xAA, 4));
                    K::native_router_top10_multi(c2_dlog, c2_ids, c2_dwt, t, s);
                    K::resident_plan(c2_ids, t * k, k, c2_res, (int) n_exp, c2_arena, nullptr, blob, c2_plan, capx, c2_skip, ring, s);
                    K::doorbell_publish_res(c2_dx, c2_ids, c2_res, (int) n_exp, (int64_t) t * N, (int64_t) t * k, c2_dxo, c2_ids_o, c2_seq, s);
                    CK(cudaGetLastError()); CK(cudaStreamSynchronize(s));
                    std::vector<int32_t> u_ids(ids_h.size()), u_idso(ids_h.size()), u_plan(1024);
                    std::vector<float> u_wt((size_t) t * k), u_xo((size_t) t * N);
                    uint32_t u_skip = 0, u_seq = 0;
                    CK(cudaMemcpy(u_ids.data(), c2_ids, u_ids.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(u_wt.data(), c2_dwt, u_wt.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(u_idso.data(), c2_ids_o, u_idso.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(u_xo.data(), c2_dxo, u_xo.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(u_plan.data(), c2_plan, u_plan.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(&u_skip, c2_skip, 4, cudaMemcpyDeviceToHost)); u_seq = *c2_hseq;
                    // FUSED chain (reset with sentinels first)
                    *c2_hseq = 0u;
                    CK(cudaMemset(c2_ids, 0xAA, (size_t) t * k * 4));
                    CK(cudaMemset(c2_dwt, 0xAA, (size_t) t * k * 4));
                    CK(cudaMemset(c2_ids_o, 0xAA, (size_t) t * k * 4));
                    CK(cudaMemset(c2_dxo, 0xAA, (size_t) t * N * 4));
                    CK(cudaMemset(c2_plan, 0xAA, 1024 * 4));
                    CK(cudaMemset(c2_skip, 0xAA, 4));
                    K::native_router_top10_plan_bell(c2_dlog, c2_ids, c2_dwt, t, c2_res, (int) n_exp, c2_arena, nullptr, blob, c2_plan, capx, c2_skip, ring, c2_dx, (int64_t) t * N, c2_dxo, c2_ids_o, c2_seq, s);
                    CK(cudaGetLastError()); CK(cudaStreamSynchronize(s));
                    std::vector<int32_t> f_ids(ids_h.size()), f_idso(ids_h.size()), f_plan(1024);
                    std::vector<float> f_wt((size_t) t * k), f_xo((size_t) t * N);
                    uint32_t f_skip = 0, f_seq = 0;
                    CK(cudaMemcpy(f_ids.data(), c2_ids, f_ids.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(f_wt.data(), c2_dwt, f_wt.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(f_idso.data(), c2_ids_o, f_idso.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(f_xo.data(), c2_dxo, f_xo.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(f_plan.data(), c2_plan, f_plan.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(&f_skip, c2_skip, 4, cudaMemcpyDeviceToHost)); f_seq = *c2_hseq;
                    const bool ids_eq = u_ids == f_ids, wt_eq = u_wt == f_wt, plan_eq = u_plan == f_plan,
                        idso_eq = u_idso == f_idso, xo_eq = u_xo == f_xo, skip_eq = (u_skip == f_skip), seq_eq = (u_seq == f_seq);
                    if (!(ids_eq && wt_eq && plan_eq && idso_eq && xo_eq && skip_eq && seq_eq)) {
                        par_ok = false;
                        size_t b_id = 0, b_wt = 0, b_pl = 0, b_io = 0, b_xo = 0;
                        for (size_t i = 0; i < u_ids.size(); ++i) if (u_ids[i] != f_ids[i]) ++b_id;
                        for (size_t i = 0; i < u_wt.size(); ++i) if (u_wt[i] != f_wt[i]) ++b_wt;
                        for (size_t i = 0; i < u_plan.size(); ++i) if (u_plan[i] != f_plan[i]) ++b_pl;
                        for (size_t i = 0; i < u_idso.size(); ++i) if (u_idso[i] != f_idso[i]) ++b_io;
                        for (size_t i = 0; i < u_xo.size(); ++i) if (u_xo[i] != f_xo[i]) ++b_xo;
                        std::printf("C2_PARITY seed %d scen %d%% T %d FAIL ids %zu wt %zu plan %zu ids_out %zu x_out %zu skip %u/%u seq %u/%u\n",
                                    seed, scen_pct[sc], t, b_id, b_wt, b_pl, b_io, b_xo, u_skip, f_skip, u_seq, f_seq);
                    }
                }
            }
        }
        std::printf("%s\n", par_ok ? "C2_PARITY_GPU_OK" : "C2_PARITY_GPU_FAIL");
        // timing: UNFUSED = 3 nodes/layer, FUSED = 1 node/layer, same L=48, same reps, same buffers
        {
            std::vector<float> lh((size_t) maxT * n_exp), xh((size_t) maxT * N);
            std::mt19937 tr(777);
            for (auto& v : lh) v = pnd(tr);
            for (auto& v : xh) v = pnd(tr);
            CK(cudaMemcpy(c2_dlog, lh.data(), lh.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(c2_dx, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice));
            std::vector<int32_t> res(n_exp); for (int i = 0; i < n_exp; ++i) res[i] = i;
            CK(cudaMemcpy(c2_res, res.data(), n_exp * 4, cudaMemcpyHostToDevice));
            const int t_list[] = {2, 3, 4, 5, 8};
            for (int t : t_list) {
                cudaGraph_t gu; cudaGraphExec_t geu;
                CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                for (int l = 0; l < L; ++l) {
                    K::native_router_top10_multi(c2_dlog, c2_ids, c2_dwt, t, s);
                    K::resident_plan(c2_ids, t * k, k, c2_res, (int) n_exp, c2_arena, nullptr, blob, c2_plan, capx, c2_skip, ring, s);
                    K::doorbell_publish_res(c2_dx, c2_ids, c2_res, (int) n_exp, (int64_t) t * N, (int64_t) t * k, c2_dxo, c2_ids_o, c2_seq, s);
                }
                CK(cudaStreamEndCapture(s, &gu)); CK(cudaGraphInstantiate(&geu, gu, nullptr, nullptr, 0));
                for (int i = 0; i < 5; ++i) CK(cudaGraphLaunch(geu, s)); CK(cudaStreamSynchronize(s));
                std::vector<float> mu;
                for (int r = 0; r < reps; ++r) { CK(cudaEventRecord(e0, s)); CK(cudaGraphLaunch(geu, s)); CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1)); float m = 0; CK(cudaEventElapsedTime(&m, e0, e1)); mu.push_back(m); }
                std::sort(mu.begin(), mu.end());
                cudaGraphExecDestroy(geu); cudaGraphDestroy(gu);
                cudaGraph_t gf; cudaGraphExec_t gef;
                CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                for (int l = 0; l < L; ++l)
                    K::native_router_top10_plan_bell(c2_dlog, c2_ids, c2_dwt, t, c2_res, (int) n_exp, c2_arena, nullptr, blob, c2_plan, capx, c2_skip, ring, c2_dx, (int64_t) t * N, c2_dxo, c2_ids_o, c2_seq, s);
                CK(cudaStreamEndCapture(s, &gf)); CK(cudaGraphInstantiate(&gef, gf, nullptr, nullptr, 0));
                for (int i = 0; i < 5; ++i) CK(cudaGraphLaunch(gef, s)); CK(cudaStreamSynchronize(s));
                std::vector<float> mf;
                for (int r = 0; r < reps; ++r) { CK(cudaEventRecord(e0, s)); CK(cudaGraphLaunch(gef, s)); CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1)); float m = 0; CK(cudaEventElapsedTime(&m, e0, e1)); mf.push_back(m); }
                std::sort(mf.begin(), mf.end());
                cudaGraphExecDestroy(gef); cudaGraphDestroy(gf);
                std::printf("C2_PERF T %d L %d : UNFUSED %6.2f us/layer  FUSED %6.2f us/layer  (median of %d graphs)\n",
                            t, L, 1e3 * mu[mu.size() / 2] / L, 1e3 * mf[mf.size() / 2] / L, reps);
            }
        }
        CK(cudaFree(c2_dlog)); CK(cudaFree(c2_dx)); CK(cudaFree(c2_dwt)); CK(cudaFree(c2_dxo));
        CK(cudaFree(c2_ids)); CK(cudaFree(c2_ids_o)); CK(cudaFree(c2_res)); CK(cudaFree(c2_plan));
        CK(cudaFree(c2_skip)); CK(cudaFree(c2_arena)); CK(cudaFreeHost(c2_hseq));
    }
int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    cudaStream_t s;
    CK(cudaSetDevice(0));
    CK(cudaStreamCreate(&s));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const int L = 48, N = 2560, NE = 512, KK = 10;
    const int reps = argc > 1 ? atoi(argv[1]) : 20;
    return 0;
}
