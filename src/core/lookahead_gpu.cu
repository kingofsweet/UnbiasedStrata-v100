// src/core/lookahead_gpu.cu - the GPU routing predictor behind STRATA_LOOKAHEAD_GPU=1 (v100opt lagpu).
//
// A bounded intermediate milestone (spec-gpu-lookahead-integration.md, etude-prealable clause): the
// validated microbenchmark path bench/lookahead_gpu (variant B GEMV, sm_70, 12.7 us at rows=2 and
// 31.7 us at rows=4, K=32, N=512 D=2560) runs inside the engine on its OWN non-blocking stream, one
// launch per prediction, horizon l+1 only.  It returns LOGITS to the CPU; the CPU keeps its top-k,
// warm, vote and stats semantics byte-identical, and does NOT recompute the router dot.
//
// What this file never does (the spec's prohibitions): cudaLaunchHostFunc callbacks, cudaDeviceSynchronize,
// grid sync or global barriers, tensor-core/BF16 arithmetic, per-layer synchronization of the engine's
// streams, a Foresight copy, and anything on a stream a graph is captured on.  The session graphs are
// captured and launched on their own streams (src/core/session.cpp); this predictor never touches them.
//
// Notification model (study item 5): the device writes the logits, an event recorded on the predictor
// stream marks completion, and the predictor thread waits on its OWN event only
// (cudaEventSynchronize of an event it created waits for this stream's work, not for the device).
// Documented cost per prediction: one H2D of nt*D fp32 (8*2560*4 = 80 KiB, ~10 us of PCIe at the
// probed ~800 GB/s), the GEMV itself, one D2H of nt*N fp32 (16 KiB, ~2 us), one event.  No callback.
//
// Buffer ownership: two slots (double buffering).  The only consumer is the predictor thread itself:
// it synchronizes the slot it just launched and copies it out before the slot is ever reused (the
// index flips per call and the thread is single-threaded), so an overwrite before consumption is
// impossible by construction.  The router copies are uploaded once per layer and live until free().

#include "strata/core/lookahead_gpu.hpp"
#include "strata/core/lookahead_gpu_kernels.cuh"
#include "strata/core/on_device.hpp"
#include "strata/core/la_ingraph.hpp"   // v100opt laingraph: the in-graph predictor's state and table layout


#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace strata { namespace core {

namespace {

using bf16 = la_bf16;                          // the kernels live in lookahead_gpu_kernels.cuh

struct Slot {
    float* h_pin = nullptr;                    // pinned host input
    float* h_lg  = nullptr;                    // pinned host logits out
    float* d_x   = nullptr;
    float* d_lg  = nullptr;
    cudaEvent_t ev = nullptr;
    // M3 (async ring): a slot's own metadata.  A submitted slot is occupied until its logits have
    // been COPIED OUT (or it is explicitly dropped), so no buffer or event is ever reused before
    // full consumption.
    int layer = -1;                            // the layer the slot answers (the prediction target)
    int nt = 0;                                // rows it carries
    long long sub_ns = 0;                      // submission timestamp (steady_clock ns, host)
};

// M3 (v100opt lagpu3, spec-gpu-lookahead-m3): the bounded async ring.  Slots are consumed in
// submission order: the occupied span is [head, head + inflight) mod LA_RING, so submit takes the
// slot right after the newest in-flight one and collect frees the head one - a slot is never handed
// to a new request while its logits are unconsumed.  A full ring is a counted drop, never a block.
static const int LA_RING = 8;

}  // namespace

// The header declares `struct Impl* impl_` in namespace strata::core; the definition must use that
// exact name (an elaborated type specifier in the header names the namespace scope).
// Phase attribution (STRATA_LOOKAHEAD_PHASE=1, study item 1 of spec-gpu-lookahead-m2): the predictor's
// own events bracket the device work in stream order - A: after the H2D, B: after the GEMV, C: after
// the device top-k (M2) or after the logits D2H (M1), D: after the ids D2H (M2).  cudaEventElapsedTime
// then separates GPU execution from PCIe and from the predictor thread's own waiting, instead of one
// undivided submit-to-logits figure.  Events belong to this predictor and are recorded on its own
// stream only - never a cudaDeviceSynchronize, never a synchronization of an engine stream.
struct Impl {
    cudaStream_t stream = nullptr;
    bool low_priority = false;
    std::unordered_map<int, const bf16*> router;     // layer -> device BF16 rows, uploaded once
    Slot slot[2];
    int cur = 0;
    int64_t D = 0, N = 0;
    int device = -1;
    long long predictions = 0, launches = 0, fallback = 0, us = 0, h2d_us = 0, d2h_us = 0;

    // M2 (STRATA_LOOKAHEAD_GPU_TOPK=1): the device top-k serves kmax ids per row.  The buffers are the
    // predictor thread's alone (the same single-consumer double-buffer rule as the logits slots), so no
    // second slot set is needed: the ids of a prediction are copied out before the thread returns.
    bool device_topk = false;
    int kmax = 0;
    int32_t* d_ids = nullptr;      float* d_vals = nullptr;
    int32_t* h_ids = nullptr;      float* h_vals = nullptr;
    long long n_topk = 0, us_topk_gpu = 0;

    // M3 (v100opt lagpu3, STRATA_LOOKAHEAD_GPU_ASYNC=1): the bounded async ring lives in its OWN slot
    // set (the M1 double buffer `slot[2]` and the synchronous predict() stay byte-identical).  Only
    // the predictor thread ever touches the ring: it submits, probes with cudaEventQuery and collects
    // - a single thread owns every slot, so an overwrite before consumption is impossible by the
    // ring order itself (occupied span [head, head+inflight), consumed in submission order).
    bool async = false;
    Slot ring[LA_RING];
    int head = 0;                    // the oldest in-flight slot
    int inflight = 0;                // submitted, not yet consumed (0..LA_RING)
    long long submits_ = 0, drops_ = 0, ready_ = 0, collect_fail_ = 0;
    long long us_query_wait_ = 0;    // how long a collect would have had to wait (measured, not slept): 0 here, the collect never waits

    // phase sums (microseconds) and the predictor's own measurement events
    bool phase = false;
    cudaEvent_t ev_a = nullptr, ev_b = nullptr, ev_c = nullptr, ev_d = nullptr;
    long long us_pinned = 0, us_h2d = 0, us_gemv = 0, us_wait = 0, us_d2h = 0, us_copyout = 0;
    long long us_gemv_gpu = 0, us_d2h_gpu = 0, us_topk_d2h = 0;

    ~Impl() {
        for (int i = 0; i < 2; ++i) {
            if (slot[i].h_pin) cudaFreeHost(slot[i].h_pin);
            if (slot[i].h_lg) cudaFreeHost(slot[i].h_lg);
            if (slot[i].d_x) cudaFree(slot[i].d_x);
            if (slot[i].d_lg) cudaFree(slot[i].d_lg);
            if (slot[i].ev) cudaEventDestroy(slot[i].ev);
        }
        // M3: the ring's buffers are the predictor's own; this destructor runs after RouterLookahead has
        // joined its thread, so no prediction can still be in flight on the ring at this point.
        for (int i = 0; i < LA_RING; ++i) {
            if (ring[i].h_pin) cudaFreeHost(ring[i].h_pin);
            if (ring[i].h_lg) cudaFreeHost(ring[i].h_lg);
            if (ring[i].d_x) cudaFree(ring[i].d_x);
            if (ring[i].d_lg) cudaFree(ring[i].d_lg);
            if (ring[i].ev) cudaEventDestroy(ring[i].ev);
        }
        if (d_ids) cudaFree(d_ids);
        if (d_vals) cudaFree(d_vals);
        if (h_ids) cudaFreeHost(h_ids);
        if (h_vals) cudaFreeHost(h_vals);
        if (ev_a) cudaEventDestroy(ev_a);
        if (ev_b) cudaEventDestroy(ev_b);
        if (ev_c) cudaEventDestroy(ev_c);
        if (ev_d) cudaEventDestroy(ev_d);
        for (auto& kv : router) cudaFree((void*) kv.second);
        if (stream) cudaStreamDestroy(stream);
    }
};

LookaheadGpu::LookaheadGpu() = default;
LookaheadGpu::~LookaheadGpu() { delete impl_; }

bool LookaheadGpu::init(int device, int64_t n_embd, int64_t n_expert, std::string& err) {
    if (impl_ != nullptr && impl_->device == device && impl_->stream != nullptr) return true;
    if (n_embd <= 0 || n_expert <= 0) { err = "lookahead gpu: bad shape"; return false; }
    OnDevice on(device);
    if (impl_ == nullptr) impl_ = new Impl();
    Impl& st = *impl_;
    st.device = device;
    st.D = n_embd;
    st.N = n_expert;
    if (st.stream == nullptr) {
        int lo = 0, hi = 0;
#if !defined(STRATA_USE_HIP)   // the hip shim maps the plain calls; keep the priority ask CUDA-only
        if (cudaDeviceGetStreamPriorityRange(&lo, &hi) == cudaSuccess && lo > 0 &&
            cudaStreamCreateWithPriority(&st.stream, cudaStreamNonBlocking, lo) == cudaSuccess)
            st.low_priority = true;
#endif
        if (st.stream == nullptr &&
            cudaStreamCreateWithFlags(&st.stream, cudaStreamNonBlocking) != cudaSuccess) {
            err = "lookahead gpu: stream create failed";
            return false;
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (st.slot[i].h_pin == nullptr &&
            cudaHostAlloc((void**) &st.slot[i].h_pin, (size_t) LA_MAX_ROWS * n_embd * sizeof(float),
                          cudaHostAllocDefault) != cudaSuccess) { err = "lookahead gpu: pinned input"; return false; }
        if (st.slot[i].h_lg == nullptr &&
            cudaHostAlloc((void**) &st.slot[i].h_lg, (size_t) LA_MAX_ROWS * n_expert * sizeof(float),
                          cudaHostAllocDefault) != cudaSuccess) { err = "lookahead gpu: pinned logits"; return false; }
        if (st.slot[i].d_x == nullptr &&
            cudaMalloc((void**) &st.slot[i].d_x, (size_t) LA_MAX_ROWS * n_embd * sizeof(float)) != cudaSuccess) { err = "lookahead gpu: device input"; return false; }
        if (st.slot[i].d_lg == nullptr &&
            cudaMalloc((void**) &st.slot[i].d_lg, (size_t) LA_MAX_ROWS * n_expert * sizeof(float)) != cudaSuccess) { err = "lookahead gpu: device logits"; return false; }
        if (st.slot[i].ev == nullptr && cudaEventCreate(&st.slot[i].ev) != cudaSuccess) { err = "lookahead gpu: event"; return false; }
    }
    // M2 ids buffers (the predictor thread's only; the double-buffer rule of the logits slots applies the
    // same way, so one set is enough: the ids are copied out inside the call).  Allocated regardless of
    // STRATA_LOOKAHEAD_GPU_TOPK: they are 2 KiB each and their presence changes nothing on the M1 path.
    if (st.d_ids == nullptr && cudaMalloc((void**) &st.d_ids, (size_t) LA_MAX_ROWS * LA_MAX_K * sizeof(int32_t)) != cudaSuccess) { err = "lookahead gpu: device ids"; return false; }
    if (st.d_vals == nullptr && cudaMalloc((void**) &st.d_vals, (size_t) LA_MAX_ROWS * LA_MAX_K * sizeof(float)) != cudaSuccess) { err = "lookahead gpu: device vals"; return false; }
    if (st.h_ids == nullptr && cudaHostAlloc((void**) &st.h_ids, (size_t) LA_MAX_ROWS * LA_MAX_K * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) { err = "lookahead gpu: pinned ids"; return false; }
    if (st.h_vals == nullptr && cudaHostAlloc((void**) &st.h_vals, (size_t) LA_MAX_ROWS * LA_MAX_K * sizeof(float), cudaHostAllocDefault) != cudaSuccess) { err = "lookahead gpu: pinned vals"; return false; }
    if (st.ev_a == nullptr && cudaEventCreate(&st.ev_a) != cudaSuccess) { err = "lookahead gpu: phase event"; return false; }
    if (st.ev_b == nullptr && cudaEventCreate(&st.ev_b) != cudaSuccess) { err = "lookahead gpu: phase event"; return false; }
    if (st.ev_c == nullptr && cudaEventCreate(&st.ev_c) != cudaSuccess) { err = "lookahead gpu: phase event"; return false; }
    if (st.ev_d == nullptr && cudaEventCreate(&st.ev_d) != cudaSuccess) { err = "lookahead gpu: phase event"; return false; }
    return true;
}

// One router per layer, uploaded once from the arena (WeightRef::data, a DEVICE pointer).  A device
// copy on the predictor's own stream; the upload is synchronized before the first use so the first
// prediction cannot read a router that has not landed.
bool LookaheadGpu::set_router(int layer, const void* dev_bits, uint64_t bytes, std::string& err) {
    if (impl_ == nullptr || impl_->stream == nullptr) { err = "lookahead gpu: not initialized"; return false; }
    Impl& st = *impl_;
    if (st.router.count(layer) != 0) return true;
    OnDevice on(st.device);
    if (dev_bits == nullptr || bytes != (uint64_t) st.N * st.D * 2) { err = "lookahead gpu: router shape"; return false; }
    bf16* d = nullptr;
    if (cudaMalloc((void**) &d, (size_t) bytes) != cudaSuccess) { err = "lookahead gpu: router alloc"; return false; }
    if (cudaMemcpyAsync(d, dev_bits, (size_t) bytes, cudaMemcpyDeviceToDevice, st.stream) != cudaSuccess ||
        cudaStreamSynchronize(st.stream) != cudaSuccess) {
        cudaFree(d);
        (void) cudaGetLastError();
        err = "lookahead gpu: router upload";
        return false;
    }
    st.router[layer] = d;
    return true;
}

// One prediction: layer's router over nt rows of the host fp32 x.  Writes nt*N logits to out.
// false on any CUDA failure: the caller falls back to its CPU dot for this prediction (answers and
// warm behavior unchanged), and the failure is counted.
bool LookaheadGpu::predict(int layer, const float* x, int nt, float* out, std::string& err) {
    if (impl_ == nullptr || impl_->stream == nullptr) { err = "lookahead gpu: not initialized"; return false; }
    Impl& st = *impl_;
    if (nt < 1 || nt > LA_MAX_ROWS) { err = "lookahead gpu: token count"; return false; }
    auto it = st.router.find(layer);
    if (it == st.router.end()) { err = "lookahead gpu: router not uploaded"; return false; }
    OnDevice on(st.device);
    Slot& s = st.slot[st.cur];
    st.cur ^= 1;                       // double buffer; this thread is the only consumer
    const auto t0 = std::chrono::steady_clock::now();
    std::memcpy(s.h_pin, x, (size_t) nt * st.D * sizeof(float));
    const auto t_pin = std::chrono::steady_clock::now();
    if (cudaMemcpyAsync(s.d_x, s.h_pin, (size_t) nt * st.D * sizeof(float), cudaMemcpyHostToDevice, st.stream) != cudaSuccess) {
        (void) cudaGetLastError(); ++st.fallback; err = "lookahead gpu: h2d"; return false;
    }
    if (st.phase) cudaEventRecord(st.ev_a, st.stream);
    const int warps = (int) (st.N * nt);
    const int blocks = (warps + LA_WARPS - 1) / LA_WARPS;
    la_gemv_kernel<<<blocks, LA_WARPS * 32, 0, st.stream>>>(it->second, s.d_x, s.d_lg, (int) st.N, (int) st.D, nt);
    ++st.launches;
    if (cudaGetLastError() != cudaSuccess) { ++st.fallback; err = "lookahead gpu: launch"; return false; }
    if (st.phase) cudaEventRecord(st.ev_b, st.stream);
    if (cudaMemcpyAsync(s.h_lg, s.d_lg, (size_t) nt * st.N * sizeof(float), cudaMemcpyDeviceToHost, st.stream) != cudaSuccess) {
        (void) cudaGetLastError(); ++st.fallback; err = "lookahead gpu: d2h"; return false;
    }
    if (st.phase) cudaEventRecord(st.ev_c, st.stream);
    if (cudaEventRecord(s.ev, st.stream) != cudaSuccess) { ++st.fallback; err = "lookahead gpu: event record"; return false; }
    const auto t_w0 = std::chrono::steady_clock::now();
    if (cudaEventSynchronize(s.ev) != cudaSuccess) { ++st.fallback; err = "lookahead gpu: event wait"; return false; }
    const auto t_w1 = std::chrono::steady_clock::now();
    std::memcpy(out, s.h_lg, (size_t) nt * st.N * sizeof(float));
    const auto t1 = std::chrono::steady_clock::now();
    ++st.predictions;
    st.us += (long long) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    if (st.phase) {
        st.us_pinned  += (long long) std::chrono::duration_cast<std::chrono::microseconds>(t_pin - t0).count();
        st.us_h2d     += (long long) std::chrono::duration_cast<std::chrono::microseconds>(t_w0 - t_pin).count();   // submit + the GEMV/top-k launch, CPU-side
        st.us_wait    += (long long) std::chrono::duration_cast<std::chrono::microseconds>(t_w1 - t_w0).count();    // the predictor thread blocked on its own event
        st.us_copyout += (long long) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t_w1).count();
        float ms_ab = 0.f, ms_bc = 0.f;
        if (cudaEventElapsedTime(&ms_ab, st.ev_a, st.ev_b) == cudaSuccess) st.us_gemv += (long long) (ms_ab * 1000.0f + 0.5f);
        if (cudaEventElapsedTime(&ms_bc, st.ev_b, st.ev_c) == cudaSuccess) st.us_d2h  += (long long) (ms_bc * 1000.0f + 0.5f);
        (void) cudaGetLastError();
    }
    return true;
}

long long LookaheadGpu::predictions() const { return impl_ ? impl_->predictions : 0; }
long long LookaheadGpu::launches() const { return impl_ ? impl_->launches : 0; }
long long LookaheadGpu::fallbacks() const { return impl_ ? impl_->fallback : 0; }
long long LookaheadGpu::microseconds() const { return impl_ ? impl_->us : 0; }
int LookaheadGpu::device() const { return impl_ ? impl_->device : -1; }
bool LookaheadGpu::low_priority() const { return impl_ && impl_->low_priority; }
bool LookaheadGpu::topk_on() const { return impl_ && impl_->device_topk; }
long long LookaheadGpu::us_pinned() const { return impl_ ? impl_->us_pinned : 0; }
long long LookaheadGpu::us_h2d() const { return impl_ ? impl_->us_h2d : 0; }
long long LookaheadGpu::us_gemv() const { return impl_ ? impl_->us_gemv : 0; }
long long LookaheadGpu::us_wait() const { return impl_ ? impl_->us_wait : 0; }
long long LookaheadGpu::us_d2h() const { return impl_ ? impl_->us_d2h : 0; }
long long LookaheadGpu::us_copyout() const { return impl_ ? impl_->us_copyout : 0; }
long long LookaheadGpu::us_topk_gpu() const { return impl_ ? impl_->us_topk_gpu : 0; }
long long LookaheadGpu::n_topk() const { return impl_ ? impl_->n_topk : 0; }

void LookaheadGpu::set_topk(int kmax, bool device_topk) {
    if (impl_ == nullptr) return;
    impl_->kmax = (kmax >= 1 && kmax <= LA_MAX_K) ? kmax : 0;
    impl_->device_topk = device_topk && impl_->kmax >= 1;
}

void LookaheadGpu::set_phase(bool on) { if (impl_ != nullptr) impl_->phase = on; }

// ================= v100opt lagpu3 (spec-gpu-lookahead-m3): the bounded async ring =================
// The M1 GEMV (la_gemv_kernel, same launch config) and the M1 logits H2D/D2H (same sizes, same pinned
// layout) run on the predictor's own non-blocking stream with NO blocking wait: submit returns right
// after the event record, and the consumer probes with cudaEventQuery.  cudaErrorNotReady is the
// "not ready yet" state (the last error is cleared), never an error, never a CPU fallback.  A slot is
// reused only after its logits were copied out (or an explicit drop after its event completed).
bool LookaheadGpu::set_async(bool on, std::string& err) {
    if (impl_ == nullptr || impl_->stream == nullptr) { err = "lookahead gpu: not initialized"; return false; }
    Impl& st = *impl_;
    if (!on) { st.async = false; return true; }
    if (st.device_topk) { err = "lookahead gpu: async is the M1 logits path, not the device top-k"; return false; }
    OnDevice on_(st.device);
    for (int i = 0; i < LA_RING; ++i) {
        Slot& s = st.ring[i];
        if (s.h_pin == nullptr &&
            cudaHostAlloc((void**) &s.h_pin, (size_t) LA_MAX_ROWS * st.D * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            err = "lookahead gpu: async pinned input"; return false;
        }
        if (s.h_lg == nullptr &&
            cudaHostAlloc((void**) &s.h_lg, (size_t) LA_MAX_ROWS * st.N * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            err = "lookahead gpu: async pinned logits"; return false;
        }
        if (s.d_x == nullptr && cudaMalloc((void**) &s.d_x, (size_t) LA_MAX_ROWS * st.D * sizeof(float)) != cudaSuccess) {
            err = "lookahead gpu: async device input"; return false;
        }
        if (s.d_lg == nullptr && cudaMalloc((void**) &s.d_lg, (size_t) LA_MAX_ROWS * st.N * sizeof(float)) != cudaSuccess) {
            err = "lookahead gpu: async device logits"; return false;
        }
        if (s.ev == nullptr && cudaEventCreate(&s.ev) != cudaSuccess) { err = "lookahead gpu: async event"; return false; }
    }
    st.head = 0; st.inflight = 0;
    st.async = true;
    return true;
}

// Hand a prediction to the ring: slot allocation, pinned copy, H2D, the M1 GEMV, the logits D2H, the
// event record - then return immediately.  A full ring is a counted drop (returns false), the caller
// never blocks.  Same launch geometry as predict(): warps = N*nt, LA_WARPS*32 threads, own stream.
bool LookaheadGpu::submit_async(int layer, const float* x, int nt, std::string& err) {
    if (impl_ == nullptr || impl_->stream == nullptr) { err = "lookahead gpu: not initialized"; return false; }
    Impl& st = *impl_;
    if (!st.async) { err = "lookahead gpu: async off"; return false; }
    if (nt < 1 || nt > LA_MAX_ROWS) { err = "lookahead gpu: token count"; return false; }
    auto it = st.router.find(layer);
    if (it == st.router.end()) { err = "lookahead gpu: router not uploaded"; return false; }
    if (st.inflight >= LA_RING) { ++st.drops_; return false; }   // full ring: counted drop, no block
    Slot& s = st.ring[(st.head + st.inflight) % LA_RING];        // the slot after the newest in-flight one
    OnDevice on_(st.device);
    std::memcpy(s.h_pin, x, (size_t) nt * st.D * sizeof(float));
    if (cudaMemcpyAsync(s.d_x, s.h_pin, (size_t) nt * st.D * sizeof(float), cudaMemcpyHostToDevice, st.stream) != cudaSuccess) {
        (void) cudaGetLastError(); ++st.collect_fail_; err = "lookahead gpu: async h2d"; return false;
    }
    const int warps = (int) (st.N * nt);
    const int blocks = (warps + LA_WARPS - 1) / LA_WARPS;
    la_gemv_kernel<<<blocks, LA_WARPS * 32, 0, st.stream>>>(it->second, s.d_x, s.d_lg, (int) st.N, (int) st.D, nt);
    ++st.launches;
    if (cudaGetLastError() != cudaSuccess) { ++st.collect_fail_; err = "lookahead gpu: async launch"; return false; }
    if (cudaMemcpyAsync(s.h_lg, s.d_lg, (size_t) nt * st.N * sizeof(float), cudaMemcpyDeviceToHost, st.stream) != cudaSuccess) {
        (void) cudaGetLastError(); ++st.collect_fail_; err = "lookahead gpu: async d2h"; return false;
    }
    if (cudaEventRecord(s.ev, st.stream) != cudaSuccess) { ++st.collect_fail_; err = "lookahead gpu: async event record"; return false; }
    s.layer = layer;
    s.nt = nt;
    s.sub_ns = (long long) std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    ++st.submits_;
    ++st.inflight;
    return true;
}

// Consume the OLDEST in-flight slot, but only when its event reports complete.  NotReady: no logits
// are read, no slot is freed, no error state is left behind, no fallback is counted.
int LookaheadGpu::collect_ready(int& layer, float* out, int& nt_out, std::string& err) {
    if (impl_ == nullptr || impl_->stream == nullptr) { err = "lookahead gpu: not initialized"; return LA_COLLECT_FAIL; }
    Impl& st = *impl_;
    if (!st.async || st.inflight == 0) return LA_COLLECT_NOT_READY;
    Slot& s = st.ring[st.head];
    const cudaError_t q = cudaEventQuery(s.ev);
    if (q == cudaErrorNotReady) { (void) cudaGetLastError(); return LA_COLLECT_NOT_READY; }   // not an error, not a fallback
    if (q != cudaSuccess) {
        (void) cudaGetLastError(); ++st.collect_fail_; ++st.fallback;
        err = "lookahead gpu: async event error";
        // a genuine CUDA failure frees the slot (its buffers go back to the ring only now) and the
        // caller falls back to its CPU dot for this prediction, exactly as predict() does
        s.layer = -1; s.nt = 0; s.sub_ns = 0;
        st.head = (st.head + 1) % LA_RING; --st.inflight;
        return LA_COLLECT_FAIL;
    }
    // ready: copy the logits out FIRST, only then the slot is free for a new request
    std::memcpy(out, s.h_lg, (size_t) s.nt * st.N * sizeof(float));
    layer = s.layer; nt_out = s.nt;
    const long long t1 = (long long) std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now().time_since_epoch()).count();
    st.us += t1 - s.sub_ns;              // submit-to-logits-in-hand, the same figure predict() reports
    ++st.predictions;
    ++st.ready_;
    s.layer = -1; s.nt = 0; s.sub_ns = 0;
    st.head = (st.head + 1) % LA_RING; --st.inflight;
    return LA_COLLECT_OK;
}

// Abandon the head slot explicitly (an expired request: never presented as an on-time prediction).
// The slot frees only when its event completed - its buffers are not reused mid-flight.
bool LookaheadGpu::drop_inflight(std::string& err) {
    if (impl_ == nullptr) { err = "lookahead gpu: not initialized"; return false; }
    Impl& st = *impl_;
    if (!st.async || st.inflight == 0) return false;
    Slot& s = st.ring[st.head];
    const cudaError_t q = cudaEventQuery(s.ev);
    if (q == cudaErrorNotReady) { (void) cudaGetLastError(); return false; }
    if (q != cudaSuccess) { (void) cudaGetLastError(); ++st.collect_fail_; ++st.fallback; err = "lookahead gpu: drop event error"; }
    s.layer = -1; s.nt = 0; s.sub_ns = 0;
    st.head = (st.head + 1) % LA_RING; --st.inflight;
    ++st.drops_;
    return true;
}

// Shutdown: the predictor thread has quit and will not submit or consume any more.  Wait for the ring's
// remaining work on the PREDICTOR'S OWN stream (never a device-wide sync, never an engine stream),
// then release the slots.  LookaheadGpu's destructor may free the buffers only after this.
bool LookaheadGpu::drain(std::string& err) {
    if (impl_ == nullptr) return true;
    Impl& st = *impl_;
    if (st.stream != nullptr && cudaStreamSynchronize(st.stream) != cudaSuccess) {
        (void) cudaGetLastError(); err = "lookahead gpu: drain";
        st.head = 0; st.inflight = 0;   // buffers stay valid; the destructor frees them
        return false;
    }
    st.head = 0; st.inflight = 0;
    for (int i = 0; i < LA_RING; ++i) { st.ring[i].layer = -1; st.ring[i].nt = 0; st.ring[i].sub_ns = 0; }
    return true;
}

bool LookaheadGpu::async_on() const { return impl_ && impl_->async; }
long long LookaheadGpu::submits() const { return impl_ ? impl_->submits_ : 0; }
long long LookaheadGpu::inflight() const { return impl_ ? impl_->inflight : 0; }
long long LookaheadGpu::ready_now() const { return impl_ ? impl_->ready_ : 0; }
long long LookaheadGpu::ring_drops() const { return impl_ ? impl_->drops_ : 0; }
long long LookaheadGpu::collect_fails() const { return impl_ ? impl_->collect_fail_ : 0; }

// M2 (spec-gpu-lookahead-m2): the GEMV and the measured bench variant-D top-k on the predictor's own
// stream, horizon 1, one launch each; only kmax ids per row (and optionally the values) cross PCIe -
// not the nt*N logits.  Same double-buffer rule, same own-event completion (never a device-wide or an
// engine-stream synchronization), same fallback contract as `predict`.
bool LookaheadGpu::predict_topk(int layer, const float* x, int nt, int kmax, int32_t* ids_out,
                                float* vals_out, std::string& err) {
    if (impl_ == nullptr || impl_->stream == nullptr) { err = "lookahead gpu: not initialized"; return false; }
    Impl& st = *impl_;
    if (nt < 1 || nt > LA_MAX_ROWS) { err = "lookahead gpu: token count"; return false; }
    if (kmax < 1 || kmax > LA_MAX_K || kmax > st.N) { err = "lookahead gpu: kmax"; return false; }
    auto it = st.router.find(layer);
    if (it == st.router.end()) { err = "lookahead gpu: router not uploaded"; return false; }
    OnDevice on(st.device);
    Slot& s = st.slot[st.cur];
    st.cur ^= 1;
    const auto t0 = std::chrono::steady_clock::now();
    std::memcpy(s.h_pin, x, (size_t) nt * st.D * sizeof(float));
    const auto t_pin = std::chrono::steady_clock::now();
    if (cudaMemcpyAsync(s.d_x, s.h_pin, (size_t) nt * st.D * sizeof(float), cudaMemcpyHostToDevice, st.stream) != cudaSuccess) {
        (void) cudaGetLastError(); ++st.fallback; err = "lookahead gpu: h2d"; return false;
    }
    if (st.phase) cudaEventRecord(st.ev_a, st.stream);
    const int warps = (int) (st.N * nt);
    const int blocks = (warps + LA_WARPS - 1) / LA_WARPS;
    la_gemv_kernel<<<blocks, LA_WARPS * 32, 0, st.stream>>>(it->second, s.d_x, s.d_lg, (int) st.N, (int) st.D, nt);
    ++st.launches;
    if (cudaGetLastError() != cudaSuccess) { ++st.fallback; err = "lookahead gpu: launch"; return false; }
    if (st.phase) cudaEventRecord(st.ev_b, st.stream);
    // the device top-k: one block per row, shared = (N + 96) floats, the bench's sizing (N=512: 2432 B,
    // under the 96 KiB sm_70 limit; no grid sync, no barrier, no callback)
    const size_t shm = (size_t) (st.N + 96) * sizeof(float);
    la_topk_d_kernel<<<nt, LA_TOPK_WARPS * 32, shm, st.stream>>>(s.d_lg, st.d_ids, vals_out ? st.d_vals : nullptr,
                                                                 (int) st.N, nt, kmax);
    ++st.launches;
    if (cudaGetLastError() != cudaSuccess) { ++st.fallback; err = "lookahead gpu: topk launch"; return false; }
    if (st.phase) cudaEventRecord(st.ev_c, st.stream);
    if (cudaMemcpyAsync(st.h_ids, st.d_ids, (size_t) nt * kmax * sizeof(int32_t), cudaMemcpyDeviceToHost, st.stream) != cudaSuccess) {
        (void) cudaGetLastError(); ++st.fallback; err = "lookahead gpu: d2h ids"; return false;
    }
    if (vals_out &&
        cudaMemcpyAsync(st.h_vals, st.d_vals, (size_t) nt * kmax * sizeof(float), cudaMemcpyDeviceToHost, st.stream) != cudaSuccess) {
        (void) cudaGetLastError(); ++st.fallback; err = "lookahead gpu: d2h vals"; return false;
    }
    if (st.phase) cudaEventRecord(st.ev_d, st.stream);
    if (cudaEventRecord(s.ev, st.stream) != cudaSuccess) { ++st.fallback; err = "lookahead gpu: event record"; return false; }
    const auto t_w0 = std::chrono::steady_clock::now();
    if (cudaEventSynchronize(s.ev) != cudaSuccess) { ++st.fallback; err = "lookahead gpu: event wait"; return false; }
    const auto t_w1 = std::chrono::steady_clock::now();
    std::memcpy(ids_out, st.h_ids, (size_t) nt * kmax * sizeof(int32_t));
    if (vals_out) std::memcpy(vals_out, st.h_vals, (size_t) nt * kmax * sizeof(float));
    const auto t1 = std::chrono::steady_clock::now();
    ++st.predictions;
    ++st.n_topk;
    st.us += (long long) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    if (st.phase) {
        st.us_pinned  += (long long) std::chrono::duration_cast<std::chrono::microseconds>(t_pin - t0).count();
        st.us_h2d     += (long long) std::chrono::duration_cast<std::chrono::microseconds>(t_w0 - t_pin).count();
        st.us_wait    += (long long) std::chrono::duration_cast<std::chrono::microseconds>(t_w1 - t_w0).count();
        st.us_copyout += (long long) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t_w1).count();
        float ms_ab = 0.f, ms_bc = 0.f, ms_cd = 0.f;
        if (cudaEventElapsedTime(&ms_ab, st.ev_a, st.ev_b) == cudaSuccess) st.us_gemv += (long long) (ms_ab * 1000.0f + 0.5f);
        if (cudaEventElapsedTime(&ms_bc, st.ev_b, st.ev_c) == cudaSuccess) st.us_topk_gpu += (long long) (ms_bc * 1000.0f + 0.5f);
        if (cudaEventElapsedTime(&ms_cd, st.ev_c, st.ev_d) == cudaSuccess) st.us_d2h  += (long long) (ms_cd * 1000.0f + 0.5f);
        (void) cudaGetLastError();
    }
    return true;
}

// ---- v100opt laingraph (spec-la-ingraph): the thin wrapper around the kernels above ---------------------
// It adds no arithmetic kernel: the publication is a movement kernel (ids + this window's epoch into the
// mapped table), the doorbell's pattern.  Everything is allocated at init and freed by the Verifier; no
// allocation ever happens inside a graph capture.  With STRATA_LA_INGRAPH unset none of this is called.
namespace {
__global__ void la_publish_kernel(const int32_t* __restrict__ ids_dev, const volatile uint32_t* epoch_p,
                                  int32_t* __restrict__ m_ids, uint32_t* __restrict__ m_stamp,
                                  size_t ids_base, size_t stamp_idx, size_t base_stamp_idx, int total)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Read the mapped epoch at EXECUTION time (the doorbell's mapped word), NOT a value frozen into the
    // captured kernel at graph-capture time.  begin_window() writes this mapped word just before every
    // cudaGraphLaunch; a captured scalar argument replays the capture-time value (0) forever, which is what
    // left stamp(layer,0) at 0 and made every dispatch read invalid even after the base_stamp fix.
    const uint32_t epoch = *epoch_p;
    if (i < total) m_ids[ids_base + (size_t) i] = ids_dev[i];
    // Publish this window's epoch under BOTH slot indices the CPU reads at dispatch: the target stamp
    // (stamp_idx) AND the CURRENT layer's own stamp (base_stamp_idx = la_stamp_offset(layer, 0)).  Without
    // the latter read_at_dispatch's ref stays 0 and every dispatch classifies as invalid.  Same launch, same
    // epoch; the target write is kept intact.
    if (i == 0) { m_stamp[stamp_idx] = epoch; m_stamp[base_stamp_idx] = epoch; }
}
}  // namespace

bool la_ingraph_alloc(LaIngraph& st, std::string& err) {
    if (!st.on()) return true;                       // OFF: nothing is allocated, the engine is untouched
    if (st.allocated()) return true;
    if (!la_ingraph_shape_ok(st.n_expert())) { err = "la-ingraph: the router width is not the production 512"; return false; }
    if (!la_ingraph_kmax_ok(st.kmax(), st.n_expert())) { err = "la-ingraph: kmax out of range"; return false; }
    // Called from Verifier::init, which already holds its device; no device switch here.
    const size_t ids_words = la_ids_words(st.n_layers(), st.kmax());

    const size_t stamp_words = (size_t) st.n_layers() * (size_t) kLaStampStride;
    int32_t* h_ids = nullptr;  int32_t* m_ids = nullptr;
    uint32_t* h_stamp = nullptr; uint32_t* m_stamp = nullptr;
    uint32_t* h_epoch = nullptr; uint32_t* m_epoch = nullptr;
    if (cudaHostAlloc((void**) &h_ids, ids_words * 4u, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &m_ids, h_ids, 0) != cudaSuccess) {
        if (h_ids) cudaFreeHost(h_ids);
        err = "la-ingraph: the mapped ids table could not be allocated"; return false;
    }
    if (cudaHostAlloc((void**) &h_stamp, stamp_words * 4u, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &m_stamp, h_stamp, 0) != cudaSuccess) {
        cudaFreeHost(h_ids);
        if (h_stamp) cudaFreeHost(h_stamp);
        err = "la-ingraph: the mapped stamp table could not be allocated"; return false;
    }
    if (cudaHostAlloc((void**) &h_epoch, 16u, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &m_epoch, h_epoch, 0) != cudaSuccess) {
        cudaFreeHost(h_ids); cudaFreeHost(h_stamp);
        if (h_epoch) cudaFreeHost(h_epoch);
        err = "la-ingraph: the mapped epoch word could not be allocated"; return false;
    }
    std::memset(h_ids, 0, ids_words * 4u);
    std::memset(h_stamp, 0, stamp_words * 4u);
    std::memset(h_epoch, 0, 16u);
    float* d_logits = nullptr;  int32_t* d_ids_dev = nullptr;
    if (cudaMalloc((void**) &d_logits, (size_t) kLaMaxRows * (size_t) kLaProductionN * 4u) != cudaSuccess) {
        cudaFreeHost(h_ids); cudaFreeHost(h_stamp); cudaFreeHost(h_epoch);
        err = "la-ingraph: the logits scratch could not be allocated"; return false;
    }
    if (cudaMalloc((void**) &d_ids_dev, (size_t) kLaMaxRows * (size_t) kLaKmaxBound * 4u) != cudaSuccess) {
        cudaFree(d_logits); cudaFreeHost(h_ids); cudaFreeHost(h_stamp); cudaFreeHost(h_epoch);
        err = "la-ingraph: the ids scratch could not be allocated"; return false;
    }
    st.set_buffers(h_ids, m_ids, h_stamp, m_stamp, h_epoch, m_epoch);
    st.set_scratch(d_logits, d_ids_dev);
    std::fprintf(stderr, "strata la-ingraph: on, table %zu ids words + %zu stamps mapped, scratch %d rows x %d logits\n",
                 ids_words, stamp_words, kLaMaxRows, kLaProductionN);
    if (st.trace())   // STRATA_LA_INGRAPH_TRACE: instance identity for wiring diagnosis (parent's run)
        std::fprintf(stderr, "strata la-ingraph: alloc inst=%p stamp=%p epoch=%p n_layers=%lld stage[%lld,%lld)\n",
                     (void*)&st, (void*)h_stamp, (void*)h_epoch, (long long)st.n_layers(),
                     (long long)st.lb(), (long long)st.le());
    return true;
}

void la_ingraph_free(LaIngraph& st) {
    if (st.host_ids() != nullptr) cudaFreeHost(st.host_ids());
    if (st.host_stamp() != nullptr) cudaFreeHost(st.host_stamp());
    if (st.host_epoch() != nullptr) cudaFreeHost(st.host_epoch());
    if (st.d_logits() != nullptr) cudaFree(st.d_logits());
    if (st.d_ids_dev() != nullptr) cudaFree(st.d_ids_dev());
    st.set_buffers(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    st.set_scratch(nullptr, nullptr);
}

bool la_ingraph_record(LaIngraph& st, const uint16_t* router_dev, const float* x_dev,
                       int64_t layer, int target, int rows, void* cs_stream, std::string& err) {
    if (!st.on()) return true;                                  // OFF: nothing launched, ever
    if (!st.allocated() || st.d_logits() == nullptr) { err = "la-ingraph: not allocated"; return false; }
    if (!la_ingraph_rows_ok(rows)) { err = "la-ingraph: rows out of range"; return false; }
    const int kmax = st.kmax();
    if (!la_ingraph_kmax_ok(kmax, st.n_expert())) { err = "la-ingraph: kmax out of range"; return false; }
    if (router_dev == nullptr) { err = "la-ingraph: no router for the target layer"; return false; }
    cudaStream_t cs = (cudaStream_t) cs_stream;
    const int N = (int) st.n_expert(), D = (int) st.n_embd(), nt = rows;

    // The GEMV, exactly the config predict_topk uses above: one warp per (expert, row).
    const int blocks = ((int) (N * nt) + LA_WARPS - 1) / LA_WARPS;
    la_gemv_kernel<<<blocks, LA_WARPS * 32, 0, cs>>>(router_dev, x_dev, st.d_logits(), N, D, nt);
    if (cudaGetLastError() != cudaSuccess) { err = "la-ingraph: the gemv launch failed"; return false; }

    // The device top-k, the same config and the same shared-memory sizing as above (N=512: 2432 B).
    const size_t shm = (size_t) (N + 96) * sizeof(float);
    la_topk_d_kernel<<<nt, LA_TOPK_WARPS * 32, shm, cs>>>(st.d_logits(), st.d_ids_dev(), nullptr, N, nt, kmax);
    if (cudaGetLastError() != cudaSuccess) { err = "la-ingraph: the top-k launch failed"; return false; }

    // Publish ids + this window's epoch into the mapped slot: a movement kernel, read by the CPU later with
    // no synchronization (the doorbell's contract).  Nothing here reads the ids back into the engine.
    const int total = nt * kmax;
    la_publish_kernel<<<(total + 255) / 256, 256, 0, cs>>>(st.d_ids_dev(), (const volatile uint32_t*) st.dev_epoch_alias(),
                                                           st.dev_ids_alias(), st.dev_stamp_alias(),
                                                           la_ids_offset(layer, target, 0, 0, kmax),
                                                           la_stamp_offset(layer, target),
                                                           la_stamp_offset(layer, 0), total);
    if (cudaGetLastError() != cudaSuccess) { err = "la-ingraph: the publication launch failed"; return false; }
    return true;
}

}}  // namespace strata::core

