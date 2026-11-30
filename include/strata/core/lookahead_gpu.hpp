// include/strata/core/lookahead_gpu.hpp - the GPU routing predictor behind STRATA_LOOKAHEAD_GPU=1.
//
// Opt-in only (v100opt lagpu milestone): with the variable unset nothing here is constructed and the
// engine is byte-identical to the reference binary.  The class is CUDA-only on the engine side: the
// interface carries no CUDA types so the predictor's caller (RouterLookahead, a .cpp) does not need
// the CUDA language rules, only link with strata_core (see the note on strata_core in CMakeLists).
//
// What it is: a small device path (the measured bench/lookahead_gpu variant-B GEMV, one warp per
// (expert,row), horizon l+1) that turns a layer's router and a host fp32 hidden-state copy into
// fp32 logits on pinned host memory, on a dedicated non-blocking stream the engine's graphs never
// touch.  The CPU keeps the top-k / warm / votes / stats semantics unchanged; the CPU dot is skipped
// when a GPU prediction succeeds, recomputed on a fallback.
//
// What it is not: a copy-ahead.  It never contacts ForesightSwap, never copies an expert, never runs
// inside a captured graph, never uses a callback or a device-wide synchronization.
#pragma once

#include <cstdint>
#include <string>

namespace strata { namespace core {

class LookaheadGpu {
  public:
    LookaheadGpu();
    ~LookaheadGpu();
    LookaheadGpu(const LookaheadGpu&) = delete;
    LookaheadGpu& operator=(const LookaheadGpu&) = delete;

    /// Prepare the stream, the pinned/device buffers and the shape.  Idempotent for the same device.
    bool init(int device, int64_t n_embd, int64_t n_expert, std::string& err);
    /// Upload layer's router (BF16 bits, n_expert rows of n_embd) from a DEVICE pointer, once.
    bool set_router(int layer, const void* dev_bits, uint64_t bytes, std::string& err);
    /// One prediction: nt rows of `x` (host fp32) through layer's router; writes nt*n_expert host
    /// logits into `out`.  false = CUDA failure of any kind: the caller falls back to the CPU dot.
    /// M1 (the historical path): the whole logits come back and the CPU does its own top-k.
    bool predict(int layer, const float* x, int nt, float* out, std::string& err);

    /// M2 (v100opt lagpu2, STRATA_LOOKAHEAD_GPU=1 + STRATA_LOOKAHEAD_GPU_TOPK=1): the device runs the
    /// GEMV and the measured bench/lookahead_gpu variant-D top-k (`la_topk_d_kernel`, value desc, id
    /// asc) and only the kmax ids per row (+ values when `vals`) cross PCIe.  `out` is nt*kmax ids.
    /// The same kernel the standalone parity test compiles.  false = CUDA failure of any kind: the
    /// caller falls back exactly as it does for `predict` (the CPU dot and the CPU top-k, unchanged).
    bool predict_topk(int layer, const float* x, int nt, int kmax, int32_t* ids_out,
                      float* vals_out, std::string& err);
    /// Ask for the device top-k of `kmax` per row.  kmax < 1 or > 64 turns the device top-k off (the
    /// M1 logits path is kept, so a fallback exists for any kmax the device kernel cannot serve).
    void set_topk(int kmax, bool device_topk);

    /// M3 (v100opt lagpu3, spec-gpu-lookahead-m3, STRATA_LOOKAHEAD_GPU_ASYNC=1, opt-in): the M1 GEMV
    /// and the M1 logits transfer run on a BOUNDED ring of slots with NO blocking wait in the caller.
    /// `submit_async` allocates a free slot, copies x into its pinned input, enqueues H2D, the M1
    /// GEMV kernel and the logits D2H on the predictor's own stream, records the slot's event and
    /// returns immediately.  `collect_ready` consumes a slot only when `cudaEventQuery` reports its
    /// event complete (cudaErrorNotReady = not ready, never an error, never a fallback), always in
    /// submission order, and frees the slot only after the logits were copied out.  A full ring is a
    /// counted drop, never a block.  The M1 kernels, the H2D/D2H sizes and the logits layout are
    /// exactly `predict`'s; M2 top-k is not part of this path.  false = the ring cannot be prepared
    /// (the caller stays on the synchronous M1 path).
    bool set_async(bool on, std::string& err);
    bool submit_async(int layer, const float* x, int nt, std::string& err);
    /// collect_ready return codes
    static const int LA_COLLECT_OK = 0, LA_COLLECT_NOT_READY = 1, LA_COLLECT_FAIL = 2;
    /// Consume the OLDEST submitted slot when its event is ready: writes its logits into `out`
    /// (nt rows of n_expert, the caller's buffer) and frees the slot.  LA_COLLECT_NOT_READY is not
    /// an error and never clears the caller's CUDA state.
    int collect_ready(int& layer, float* out, int& nt_out, std::string& err);
    /// Give up an in-flight slot WITHOUT consuming its logits (an expired request: the slot is freed
    /// only when its event is ready, so its buffers are never reused mid-flight).
    bool drop_inflight(std::string& err);   // probes the head slot; true = freed (ready), false = not ready yet or none in flight
    /// Shutdown drain (spec: destruction only after every request terminated): synchronize the
    /// PREDICTOR'S OWN stream - never a device-wide synchronization, never an engine stream - and free
    /// every remaining slot after its work has landed.  Called when the predictor thread quits.
    bool drain(std::string& err);
    /// STRATA_LOOKAHEAD_PHASE=1 (measurement only): per-phase timers of one prediction (pinned copy,
    /// H2D, the GPU span, the event wait, D2H, the copy-out) and of the CPU work the predictor does.
    void set_phase(bool on);

    long long predictions() const;    // completions published to the CPU
    long long launches() const;       // GEMV launches
    long long fallbacks() const;      // predictions answered on the CPU because the GPU path failed
    long long microseconds() const;   // submit-to-logits-in-hand, summed
    int device() const;
    bool low_priority() const;        // the stream got a real low priority (diagnostic)
    bool topk_on() const;             // the device top-k path is active (M2)
    bool async_on() const;            // M3: the bounded async ring is on (STRATA_LOOKAHEAD_GPU_ASYNC=1)
    long long submits() const;        // M3: predictions handed to the ring
    long long inflight() const;       // M3: slots submitted but not yet consumed
    long long ready_now() const;      // M3: submissions whose event was found ready
    long long ring_drops() const;     // M3: submits refused by a full ring (counted, never a block)
    long long collect_fails() const;  // M3: a ready slot whose collect hit a real CUDA error (fallback counted)

    // Phase sums in microseconds, for the parent's attribution of the predictor thread's time.
    long long us_pinned() const;      long long us_h2d() const;
    long long us_gemv() const;        long long us_wait() const;
    long long us_d2h() const;         long long us_copyout() const;
    long long us_topk_gpu() const;    // included in us_gemv: the launch of the device top-k
    long long n_topk() const;         // predictions that answered with device ids

  private:
    struct Impl* impl_ = nullptr;
};

}}  // namespace strata::core
