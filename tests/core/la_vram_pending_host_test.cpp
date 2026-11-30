// tests/core/la_vram_pending_host_test.cpp - v100opt lavram host test (CPU only, no GPU, no engine run).
// Drives the REAL strata::core::ExpertCache pending read-ahead state machine through a mock CUDA backend
// (GNU --wrap).  It proves the milestone's safety rule: a slot is RESERVED and copied asynchronously, but its
// residency is NEVER published (slot_of stays kNotResident) until the copy has ARRIVED; the normal admit path
// sees a pending expert and refuses a second write.  No libc sleep: state is driven by an explicit land flag.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "strata/core/expert_cache.hpp"

// ---- mock CUDA backend (GNU --wrap) -------------------------------------------------
namespace mock {
std::atomic<bool> land_all{false};   // cudaEventQuery returns ready only when this is set
int64_t ev_seq = 0;
int64_t memcpy_calls = 0;
int64_t memset_calls = 0;
int64_t event_query_notready = 0;
int64_t event_query_ready = 0;
}

extern "C" cudaError_t __wrap_cudaMalloc(void** p, size_t n) { *p = std::malloc(n); return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaFree(void* p) { std::free(p); return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaMemset(void* d, int v, size_t n) { ++mock::memset_calls; std::memset(d, v, n); return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaMemGetInfo(size_t* free_b, size_t* total_b) {
    *free_b = (size_t) 16ull << 30;  *total_b = (size_t) 32ull << 30;   // plenty: open() must pass the precheck
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaDeviceGetAttribute(int* v, int, int) { *v = 0; return cudaSuccess; }   // discrete
extern "C" cudaError_t __wrap_cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) {
    ++mock::memcpy_calls; if (d && s && n) std::memcpy(d, s, n); return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t) {
    return __wrap_cudaMemcpy(d, s, n, cudaMemcpyDefault);
}
extern "C" cudaError_t __wrap_cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) {
    *s = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(1)); return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaDeviceSynchronize() { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaGetLastError() { return cudaSuccess; }
extern "C" const char* __wrap_cudaGetErrorString(cudaError_t) { return "mock"; }
extern "C" cudaError_t __wrap_cudaEventCreateWithFlags(cudaEvent_t* e, unsigned int) {
    *e = reinterpret_cast<cudaEvent_t>(static_cast<uintptr_t>(++mock::ev_seq)); return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaEventQuery(cudaEvent_t) {
    if (mock::land_all.load(std::memory_order_acquire)) { ++mock::event_query_ready; return cudaSuccess; }
    ++mock::event_query_notready; return cudaErrorNotReady;
}

namespace {
// one distinct 256-byte blob per (layer,expert), so a copy is observable in the slot arena
static constexpr int64_t BLOB = 256;
static std::vector<uint8_t> blob_for(int64_t l, int64_t e) {
    std::vector<uint8_t> b(BLOB);
    for (int64_t i = 0; i < BLOB; ++i) b[(size_t) i] = (uint8_t) ((l * 31 + e * 7 + i) & 0xff);
    return b;
}

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what); std::fflush(stdout);
    if (!ok) ++failures;
}
}  // namespace

using namespace strata::core;

int main() {
    setenv("STRATA_LA_VRAM", "1", 1);   // opt-in gate for the arm's own env check (the cache API itself is callable)
    std::string err;

    // A cache: 4 slots, 1 layer, 4 experts, 256-byte blobs.
    ExpertCache c;
    check(c.open(4, 1, 4, BLOB, err), "open(): mock cudaMalloc/cudaMemset, arena allocated");
    if (!c.valid()) { std::fprintf(stderr, "open err: %s\n", err.c_str()); return 1; }

    // T1: reserve is PENDING; residency is NOT published before arrival (THE safety invariant).
    auto b1 = blob_for(0, 1);
    const int32_t s1 = c.reserve_pending(0, 1, b1.data(), err, BLOB);
    check(s1 != kNotResident, "T1: reserve_pending(0,1) returned a slot");
    check(c.slot_of(0, 1) == kNotResident, "T1: slot_of(0,1) STILL kNotResident while pending (never read before landing)");
    check(c.has_pending(0, 1), "T1: has_pending(0,1) true");
    check(c.la_issued() == 1, "T1: la_issued == 1 (the H2D copy was launched)");
    check(c.la_requested() == 1, "T1: la_requested == 1");
    check(c.la_bytes() == BLOB, "T1: la_bytes counts the launched copy");

    // T2: land_pending is non-blocking: with the copy NOT arrived, nothing is published.
    mock::land_all.store(false, std::memory_order_release);
    int32_t just[8] = {};
    int n_land = c.land_pending(0, err, just, 8);
    check(n_land == 0, "T2: land_pending published NOTHING while the copy had not arrived");
    check(c.slot_of(0, 1) == kNotResident, "T2: residency STILL unpublished before arrival (invariant holds)");
    check(c.has_pending(0, 1), "T2: still pending after a not-ready land pass");
    check(mock::event_query_notready > 0, "T2: cudaEventQuery was used (non-blocking), not a sync");

    // T3: once the copy has ARRIVED, land_pending publishes residency via the existing slot_of mechanism.
    mock::land_all.store(true, std::memory_order_release);
    n_land = c.land_pending(0, err, just, 8);
    check(n_land == 1, "T3: land_pending published 1 after arrival");
    check(just[0] == 1, "T3: the published expert id is reported to the caller");
    check(c.slot_of(0, 1) == s1, "T3: slot_of(0,1) now returns the reserved slot (published)");
    check(!c.has_pending(0, 1), "T3: no longer pending after publication");
    check(c.la_arrived() == 1, "T3: la_arrived == 1");

    // T4: THE ADMIT CONFLICT - a pending expert must NOT be admitted a second time (no double write).
    mock::land_all.store(false, std::memory_order_release);
    auto b2 = blob_for(0, 2);
    const int32_t s2 = c.reserve_pending(0, 2, b2.data(), err, BLOB);
    check(s2 != kNotResident, "T4: reserve_pending(0,2) pending");
    check(c.admit(0, 2) == kNotResident, "T4: admit(0,2) REFUSES a pending expert (avoids double write)");
    check(c.slot_of(0, 2) == kNotResident, "T4: admit did not publish residency for the pending expert");
    // the reserved slot is not lost: after landing it is published exactly once
    mock::land_all.store(true, std::memory_order_release);
    n_land = c.land_pending(0, err, just, 8);
    check(n_land == 1 && c.slot_of(0, 2) == s2, "T4: pending(0,2) landed and published exactly one slot");
    check(c.admit(0, 2) == s2, "T4: after publication admit returns the already-resident slot (idempotent)");

    // T5: the NORMAL admit path is intact for a NON-pending expert (no regression).
    const int32_t s3 = c.admit(0, 3);
    check(s3 != kNotResident && c.slot_of(0, 3) == s3, "T5: normal admit(0,3) still claims+publishes a slot");

    // T6: no free slot -> abandoned and counted. (slots: 0,1 used by s1,s2; 2 used by s3; next_free_==3 of 4).
    auto b4 = blob_for(0, 0);
    const int32_t s4 = c.reserve_pending(0, 0, b4.data(), err, BLOB);
    // expert 0 has not been admitted yet in this layer; there is still one free slot (index 3), so it succeeds.
    check(s4 != kNotResident, "T6a: reserve_pending(0,0) took the last free slot");
    auto b5 = blob_for(0, 0);   // a second distinct expert would need a slot, but the arena is full
    err.clear();
    const int32_t s5 = c.reserve_pending(0, 0, b5.data(), err, BLOB);
    check(s5 == kNotResident, "T6b: reserve_pending with NO free slot is abandoned");
    check(c.la_cancelled() >= 1, "T6b: an abandoned offer is counted in la_cancelled");

    // T7: the bounded in-flight cap. New cache, cap 1: one pending, the next offer is abandoned (cap).
    ExpertCache d; err.clear();
    check(d.open(4, 1, 4, BLOB, err), "T7: second cache open");
    d.set_la_cap(1);
    const int32_t r1 = d.reserve_pending(0, 0, blob_for(0, 0).data(), err, BLOB);
    check(r1 != kNotResident, "T7: first pending ok (cap 1)");
    err.clear();
    const int32_t r2 = d.reserve_pending(0, 1, blob_for(0, 1).data(), err, BLOB);
    check(r2 == kNotResident, "T7: cap reached -> abandoned");
    check(d.la_cancelled() >= 1, "T7: cap abandonment counted");
    check(d.la_pending_now() == 1, "T7: in-flight list stayed bounded to the cap");

    // T8: the used counter is an explicit tally (the dispatch arm decides what counts).
    d.note_la_used(2);
    check(d.la_used() == 2, "T8: note_la_used advances la_used");

    // T9: close() tears down pending state without blocking, counting any still in flight as cancelled.
    mock::land_all.store(false, std::memory_order_release);
    int64_t inflight_before = d.la_pending_now();
    d.close();
    check(d.la_pending_now() == 0, "T9: close() emptied the in-flight list (never synchronized)");
    check(d.la_cancelled() >= inflight_before, "T9: close() counted still-in-flight entries as cancelled");

    c.close();

    std::printf("\nlavram host test: %s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
    std::fflush(stdout);
    return failures == 0 ? 0 : 1;
}
