// src/kernels/router_bell_bench.cu - v100opt lab: times the verify window's router + top10 + doorbell launches at the model's sizes
//     router_bell_bench [reps] [device]   (defaults: reps 400, device 0)
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_router.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace K = strata::kernels;

namespace {

constexpr int64_t N = 2560;   // n_embd
constexpr int NE = 512;       // experts
constexpr int K_TOP = 10;     // top-k
constexpr int MAXN = 8;       // max rows measured

bool g_bad = false;

void ck(const char* name, cudaError_t e) {
  if (e != cudaSuccess) {
    printf("RB error %s: %s\n", name, cudaGetErrorString(e));
    g_bad = true;
  }
}

uint16_t top16(float v) {
  uint32_t u;
  std::memcpy(&u, &v, sizeof(u));
  return static_cast<uint16_t>(u >> 16);
}

struct Stats { double med, p10, p90; };

// 20 warmup launches, then reps timed launch pairs (events allocated once), median/p10/p90 in us.
bool time_us(const std::function<void()>& launch, int reps, Stats& out) {
  for (int i = 0; i < 20; i++) launch();
  if (g_bad) return false;
  cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) { ck("cudaDeviceSynchronize warmup", e); return false; }
  std::vector<cudaEvent_t> a(reps), b(reps);
  for (int i = 0; i < reps; i++) {
    ck("cudaEventCreate", cudaEventCreate(&a[i]));
    ck("cudaEventCreate", cudaEventCreate(&b[i]));
  }
  if (g_bad) return false;
  for (int i = 0; i < reps; i++) {
    ck("cudaEventRecord", cudaEventRecord(a[i]));
    launch();
    ck("cudaEventRecord", cudaEventRecord(b[i]));
  }
  ck("cudaDeviceSynchronize", cudaDeviceSynchronize());
  if (g_bad) return false;
  std::vector<double> us(reps);
  for (int i = 0; i < reps; i++) {
    float ms = 0.f;
    ck("cudaEventElapsedTime", cudaEventElapsedTime(&ms, a[i], b[i]));
    us[i] = static_cast<double>(ms) * 1000.0;
  }
  for (int i = 0; i < reps; i++) { ck("cudaEventDestroy", cudaEventDestroy(a[i])); ck("cudaEventDestroy", cudaEventDestroy(b[i])); }
  if (g_bad) return false;
  std::sort(us.begin(), us.end());
  auto pick = [&](double q) {
    int i = static_cast<int>(q * (reps - 1));
    if (i < 0) i = 0;
    if (i > reps - 1) i = reps - 1;
    return us[i];
  };
  out.med = pick(0.50);
  out.p10 = pick(0.10);
  out.p90 = pick(0.90);
  return true;
}

void report(const char* op, int n, const Stats& s) {
  printf("RB op=%s n=%d med=%.2f p10=%.2f p90=%.2f\n", op, n, s.med, s.p10, s.p90);
}

}  // namespace

int main(int argc, char** argv) {
  int reps = (argc > 1) ? std::atoi(argv[1]) : 400;
  int device = (argc > 2) ? std::atoi(argv[2]) : 0;
  if (reps < 1) reps = 1;

  const char* env = std::getenv("STRATA_MMVF_ROWS");
  printf("RB env STRATA_MMVF_ROWS=%s\n", env ? env : "unset");

  cudaError_t e = cudaSetDevice(device);
  if (e != cudaSuccess) { printf("RB error cudaSetDevice: %s\n", cudaGetErrorString(e)); return 1; }

  cudaStream_t stream = nullptr;
  e = cudaStreamCreate(&stream);
  if (e != cudaSuccess) { printf("RB error cudaStreamCreateWithFlags: %s\n", cudaGetErrorString(e)); return 1; }

  // Device buffers, filled from seeded host data.
  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> d_act(-1.0f, 1.0f);
  std::uniform_real_distribution<float> d_wgt(-0.05f, 0.05f);

  std::vector<float> h_x(static_cast<size_t>(MAXN) * N);
  for (auto& v : h_x) v = d_act(rng);

  std::vector<uint16_t> h_w(static_cast<size_t>(NE) * N);
  for (auto& v : h_w) v = top16(d_wgt(rng));

  std::vector<float> h_logits(static_cast<size_t>(MAXN) * NE, 0.0f);
  std::vector<int32_t> h_ids(static_cast<size_t>(MAXN) * K_TOP, 0);
  std::vector<float> h_wts(static_cast<size_t>(MAXN) * K_TOP, 0.0f);

  std::vector<int32_t> h_res_all(NE), h_res_miss(NE);
  for (int i = 0; i < NE; i++) { h_res_all[i] = i; h_res_miss[i] = -1; }

  float* x = nullptr;
  uint16_t* w_router = nullptr;
  float* logits = nullptr;
  int32_t* ids = nullptr;
  float* wts = nullptr;
  int32_t* d_res_all = nullptr;
  int32_t* d_res_miss = nullptr;

  auto mal = [&](void** p, size_t bytes, const char* name) -> bool {
    cudaError_t err = cudaMalloc(p, bytes);
    if (err != cudaSuccess) { printf("RB error cudaMalloc(%s): %s\n", name, cudaGetErrorString(err)); return false; }
    return true;
  };
  if (!mal(reinterpret_cast<void**>(&x), static_cast<size_t>(MAXN) * N * sizeof(float), "x")) return 1;
  if (!mal(reinterpret_cast<void**>(&w_router), static_cast<size_t>(NE) * N * sizeof(uint16_t), "w_router")) return 1;
  if (!mal(reinterpret_cast<void**>(&logits), static_cast<size_t>(MAXN) * NE * sizeof(float), "logits")) return 1;
  if (!mal(reinterpret_cast<void**>(&ids), static_cast<size_t>(MAXN) * K_TOP * sizeof(int32_t), "ids")) return 1;
  if (!mal(reinterpret_cast<void**>(&wts), static_cast<size_t>(MAXN) * K_TOP * sizeof(float), "wts")) return 1;
  if (!mal(reinterpret_cast<void**>(&d_res_all), static_cast<size_t>(NE) * sizeof(int32_t), "d_res_all")) return 1;
  if (!mal(reinterpret_cast<void**>(&d_res_miss), static_cast<size_t>(NE) * sizeof(int32_t), "d_res_miss")) return 1;

  auto cptd = [&](void* dst, const void* src, size_t bytes, const char* name) -> bool {
    cudaError_t err = cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) { printf("RB error cudaMemcpy(%s): %s\n", name, cudaGetErrorString(err)); return false; }
    return true;
  };
  if (!cptd(x, h_x.data(), h_x.size() * sizeof(float), "x")) return 1;
  if (!cptd(w_router, h_w.data(), h_w.size() * sizeof(uint16_t), "w_router")) return 1;
  if (!cptd(d_res_all, h_res_all.data(), h_res_all.size() * sizeof(int32_t), "d_res_all")) return 1;
  if (!cptd(d_res_miss, h_res_miss.data(), h_res_miss.size() * sizeof(int32_t), "d_res_miss")) return 1;

  // Mapped host regions, as the engine does (src/core/layer.cpp): cudaHostAlloc + cudaHostGetDevicePointer.
  float* h_m_x = nullptr; int32_t* h_m_ids = nullptr; float* h_m_w = nullptr; uint32_t* h_m_seq = nullptr;
  float* m_x = nullptr; int32_t* m_ids = nullptr; float* m_w = nullptr; uint32_t* m_seq = nullptr;

  auto mapregion = [&](void** hh, void** dd, size_t bytes, const char* name) -> bool {
    cudaError_t err = cudaHostAlloc(hh, bytes, cudaHostAllocMapped);
    if (err != cudaSuccess) { printf("RB error cudaHostAlloc(%s): %s\n", name, cudaGetErrorString(err)); return false; }
    std::memset(*hh, 0, bytes);
    err = cudaHostGetDevicePointer(dd, *hh, 0);
    if (err != cudaSuccess) { printf("RB error cudaHostGetDevicePointer(%s): %s\n", name, cudaGetErrorString(err)); return false; }
    return true;
  };
  if (!mapregion(reinterpret_cast<void**>(&h_m_x), reinterpret_cast<void**>(&m_x), static_cast<size_t>(MAXN) * N * sizeof(float), "m_x")) return 1;
  if (!mapregion(reinterpret_cast<void**>(&h_m_ids), reinterpret_cast<void**>(&m_ids), static_cast<size_t>(MAXN) * K_TOP * sizeof(int32_t), "m_ids")) return 1;
  if (!mapregion(reinterpret_cast<void**>(&h_m_w), reinterpret_cast<void**>(&m_w), static_cast<size_t>(MAXN) * K_TOP * sizeof(float), "m_w")) return 1;
  if (!mapregion(reinterpret_cast<void**>(&h_m_seq), reinterpret_cast<void**>(&m_seq), 64, "m_seq")) return 1;

  // Warm the router chain once at the widest size so ids/wts hold real top-10 results.
  K::bf16_gemv_fp32_mmvf_multi(x, N, w_router, logits, NE, N, NE, MAXN, stream);
  ck("bf16_gemv_fp32_mmvf_multi warmup", cudaGetLastError());
  K::native_router_top10_multi(logits, ids, wts, MAXN, stream);
  ck("native_router_top10_multi warmup", cudaGetLastError());
  ck("cudaDeviceSynchronize warm router", cudaDeviceSynchronize());
  if (g_bad) return 1;

  for (int n : {1, 2, 3, 4, 8}) {
    Stats s;
    if (!time_us([&] { K::bf16_gemv_fp32_mmvf_multi(x, N, w_router, logits, NE, N, NE, n, stream); ck("bf16_gemv_fp32_mmvf_multi", cudaGetLastError()); }, reps, s)) return 1;
    report("gemv", n, s);

    if (!time_us([&] { K::native_router_top10_multi(logits, ids, wts, n, stream); ck("native_router_top10_multi", cudaGetLastError()); }, reps, s)) return 1;
    report("top10", n, s);

    if (!time_us([&] { K::doorbell_publish(x, ids, wts, static_cast<int64_t>(n) * N, static_cast<int64_t>(n) * K_TOP, m_x, m_ids, m_w, m_seq, stream); ck("doorbell_publish", cudaGetLastError()); }, reps, s)) return 1;
    report("bell", n, s);

    if (!time_us([&] { K::doorbell_publish_res(x, ids, d_res_all, NE, static_cast<int64_t>(n) * N, static_cast<int64_t>(n) * K_TOP, m_x, m_ids, m_seq, stream); ck("doorbell_publish_res hit", cudaGetLastError()); }, reps, s)) return 1;
    report("bell_res_hit", n, s);

    if (!time_us([&] { K::doorbell_publish_res(x, ids, d_res_miss, NE, static_cast<int64_t>(n) * N, static_cast<int64_t>(n) * K_TOP, m_x, m_ids, m_seq, stream); ck("doorbell_publish_res miss", cudaGetLastError()); }, reps, s)) return 1;
    report("bell_res_miss", n, s);

    auto chain = [&] {
      K::bf16_gemv_fp32_mmvf_multi(x, N, w_router, logits, NE, N, NE, n, stream);
      K::native_router_top10_multi(logits, ids, wts, n, stream);
      K::doorbell_publish(x, ids, wts, static_cast<int64_t>(n) * N, static_cast<int64_t>(n) * K_TOP, m_x, m_ids, m_w, m_seq, stream);
      ck("chain launches", cudaGetLastError());
    };
    if (!time_us(chain, reps, s)) return 1;
    report("chain", n, s);

    // Capture the same chain once into a CUDA graph, then time cudaGraphLaunch.
    ck("cudaStreamBeginCapture", cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    chain();
    cudaGraph_t graph = nullptr;
    ck("cudaStreamEndCapture", cudaStreamEndCapture(stream, &graph));
    if (g_bad || graph == nullptr) { printf("RB error graph capture n=%d\n", n); return 1; }
    cudaGraphExec_t exec = nullptr;
    ck("cudaGraphInstantiateWithFlags", cudaGraphInstantiateWithFlags(&exec, graph, 0));
    if (g_bad || exec == nullptr) { cudaGraphDestroy(graph); printf("RB error graph instantiate n=%d\n", n); return 1; }
    if (!time_us([&] { ck("cudaGraphLaunch", cudaGraphLaunch(exec, stream)); }, reps, s)) { cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); return 1; }
    report("chain_graph", n, s);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
  }

  cudaFree(x); cudaFree(w_router); cudaFree(logits); cudaFree(ids); cudaFree(wts);
  cudaFree(d_res_all); cudaFree(d_res_miss);
  cudaFreeHost(h_m_x); cudaFreeHost(h_m_ids); cudaFreeHost(h_m_w); cudaFreeHost(h_m_seq);
  cudaStreamDestroy(stream);
  return g_bad ? 1 : 0;
}
