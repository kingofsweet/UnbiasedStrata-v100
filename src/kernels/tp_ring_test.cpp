// v100opt TP: tp_ring on two cards - exact sum (card0 + card1 through fp16), the same bits on both cards, in a graph,
// over many windows (the tag / double set), and the time of 96 sums.
#include "strata/kernels/tp_ring.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
namespace K = strata::kernels;
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::printf("CUDA %s: %s\n", w, cudaGetErrorString(e)); std::exit(2); } }
static float r16(float v) { return __half2float(__float2half_rn(v)); }
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int N = 2560, MAXR = 8, CALLS = 96; std::string err;
    if (!K::tp_ring_init(0, 1, N, MAXR, CALLS, err)) { std::printf("init: %s\n", err.c_str()); return 2; }
    std::mt19937 rng(5); std::normal_distribution<float> nd(0.f, 1.f);
    cudaStream_t s[2]; float* d[2][CALLS]; std::vector<float> h[2][CALLS];
    int fails = 0;
    for (int T : {1, 3, 8}) {
        for (int r = 0; r < 2; ++r) {
            ck(cudaSetDevice(r), "dev"); if (T == 1) ck(cudaStreamCreateWithFlags(&s[r], cudaStreamNonBlocking), "stream");
            for (int c = 0; c < CALLS; ++c) {
                h[r][c].resize((size_t) T * N); for (auto& v : h[r][c]) v = nd(rng) * (r ? 0.7f : 1.3f);
                if (T == 1) ck(cudaMalloc(&d[r][c], (size_t) MAXR * N * 4), "x");
            }
        }
        cudaGraphExec_t ex[2];
        for (int r = 0; r < 2; ++r) {   // one window = tick + 96 sums, captured
            ck(cudaSetDevice(r), "dev"); cudaGraph_t gr;
            ck(cudaStreamBeginCapture(s[r], cudaStreamCaptureModeThreadLocal), "cap");
            K::tp_ring_tick(r, s[r]);
            for (int c = 0; c < CALLS; ++c) K::tp_ring_sum(r, d[r][c], T, c, s[r]);
            ck(cudaStreamEndCapture(s[r], &gr), "endcap"); ck(cudaGraphInstantiate(&ex[r], gr, 0), "inst"); cudaGraphDestroy(gr);
        }
        double ms_best = 1e9;
        for (int it = 0; it < 40; ++it) {   // 40 windows: the tag and the double set wrap many times
            for (int r = 0; r < 2; ++r) { ck(cudaSetDevice(r), "dev"); for (int c = 0; c < CALLS; ++c) ck(cudaMemcpyAsync(d[r][c], h[r][c].data(), (size_t) T * N * 4, cudaMemcpyHostToDevice, s[r]), "up"); ck(cudaStreamSynchronize(s[r]), "sync up"); }
            const auto t0 = std::chrono::high_resolution_clock::now();
            for (int r = 0; r < 2; ++r) { ck(cudaSetDevice(r), "dev"); ck(cudaGraphLaunch(ex[r], s[r]), "launch"); }
            for (int r = 0; r < 2; ++r) { ck(cudaSetDevice(r), "dev"); ck(cudaStreamSynchronize(s[r]), "sync"); }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
            if (it >= 5 && ms < ms_best) ms_best = ms;
            if (it == 39) {
                size_t bad = 0, diff = 0;
                for (int c = 0; c < CALLS; ++c) {
                    std::vector<float> o[2];
                    for (int r = 0; r < 2; ++r) { ck(cudaSetDevice(r), "dev"); o[r].resize((size_t) T * N); ck(cudaMemcpy(o[r].data(), d[r][c], (size_t) T * N * 4, cudaMemcpyDeviceToHost), "down"); }
                    for (size_t i = 0; i < o[0].size(); ++i) {
                        const float want = r16(h[0][c][i]) + r16(h[1][c][i]);
                        if (std::memcmp(&o[0][i], &want, 4)) ++bad;
                        if (std::memcmp(&o[0][i], &o[1][i], 4)) ++diff;
                    }
                }
                const unsigned e0 = K::tp_ring_error(0, true), e1 = K::tp_ring_error(1, true);
                const bool ok = bad == 0 && diff == 0 && e0 == 0 && e1 == 0; if (!ok) ++fails;
                std::printf("T %d | 40 windows x 96 sums | vs fp16 reference: %zu wrong | card0 vs card1: %zu differ | err %u/%u | best window %.3f ms : %s\n",
                            T, bad, diff, e0, e1, ms_best, ok ? "PASS" : "FAIL");
            }
        }
        for (int r = 0; r < 2; ++r) cudaGraphExecDestroy(ex[r]);
    }
    {   // ---- tp_ring_pick: the greedy token over two half-vocabularies, against a host argmax over the whole row
        if (!K::tp_ring_pick_init(err)) { std::printf("pick init: %s\n", err.c_str()); return 2; }
        const int NT = 248320, NL = NT / 2;
        std::vector<float> hl((size_t) MAXR * NT);
        float* dl[2]; int32_t* dout[2];
        for (int r = 0; r < 2; ++r) {
            ck(cudaSetDevice(r), "dev"); ck(cudaMalloc(&dl[r], (size_t) MAXR * NL * 4), "logits"); ck(cudaMalloc(&dout[r], MAXR * 4), "out");
        }
        std::uniform_real_distribution<float> ud(-10.f, 10.f);
        const float NINF = -INFINITY;
        size_t wrong = 0, differ = 0;
        for (int w = 0; w < 6; ++w) {
            const int TT = (w & 1) ? 8 : 3;
            for (auto& v : hl) v = ud(rng);
            auto row = [&](int t) { return hl.data() + (size_t) t * NT; };
            row(1)[5] = row(1)[NL + 3] = 50.f;            // a tie across the cards: the lower id (5)
            row(2)[NL + 100] = row(2)[NL + 50] = 60.f;    // a tie inside card 1: NL + 50
            if (TT == 8) {
                for (int v = 0; v < NT; ++v) row(3)[v] = NINF;   // no candidate: 0
                row(4)[NL + 7] = 70.f;                    // card 1 only
                row(5)[9] = row(5)[2] = 80.f;             // a tie inside card 0: 2
            }
            std::vector<int> want(TT);
            for (int t = 0; t < TT; ++t) {
                float b = NINF; int bi = NT;
                for (int v = 0; v < NT; ++v) if (row(t)[v] > b) { b = row(t)[v]; bi = v; }
                want[t] = bi < NT ? bi : 0;
            }
            for (int r = 0; r < 2; ++r) {
                ck(cudaSetDevice(r), "dev");
                ck(cudaMemcpy2DAsync(dl[r], (size_t) NL * 4, hl.data() + (size_t) r * NL, (size_t) NT * 4, (size_t) NL * 4, TT, cudaMemcpyHostToDevice, s[r]), "h2d");
                ck(cudaMemsetAsync(dout[r], 0xff, MAXR * 4, s[r]), "clr"); ck(cudaStreamSynchronize(s[r]), "up");
            }
            for (int r = 0; r < 2; ++r) { ck(cudaSetDevice(r), "dev"); K::tp_ring_tick(r, s[r]); K::tp_ring_pick(r, dl[r], TT, NL, r * NL, NT, dout[r], s[r]); }
            for (int r = 0; r < 2; ++r) { ck(cudaSetDevice(r), "dev"); ck(cudaStreamSynchronize(s[r]), "sync"); }
            int32_t o[2][MAXR];
            for (int r = 0; r < 2; ++r) { ck(cudaSetDevice(r), "dev"); ck(cudaMemcpy(o[r], dout[r], MAXR * 4, cudaMemcpyDeviceToHost), "d2h"); }
            for (int t = 0; t < TT; ++t) {
                if (o[0][t] != want[t]) { ++wrong; std::printf("  pick w%d row %d: got %d want %d\n", w, t, o[0][t], want[t]); }
                if (o[0][t] != o[1][t]) ++differ;
            }
            if (w == 1) std::printf("  pick sample (8 rows): %d %d %d %d %d %d (want %d %d %d %d %d %d)\n", o[0][0], o[0][1], o[0][2], o[0][3], o[0][4], o[0][5],
                                    want[0], want[1], want[2], want[3], want[4], want[5]);
        }
        const unsigned e0 = K::tp_ring_error(0, true), e1 = K::tp_ring_error(1, true);
        const bool ok = wrong == 0 && differ == 0 && e0 == 0 && e1 == 0; if (!ok) ++fails;
        std::printf("pick | 6 windows (3/8 rows), vocab %d in two halves | vs host argmax: %zu wrong | card0 vs card1: %zu differ | err %u/%u : %s\n",
                    NT, wrong, differ, e0, e1, ok ? "PASS" : "FAIL");
    }

    std::printf("tp_ring_test: %d failures\n", fails);
    return fails ? 1 : 0;
}
