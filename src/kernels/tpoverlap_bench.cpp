// src/kernels/tpoverlap_bench.cpp - v100opt tpoverlap: the production expert-path TP bench with the CPU/GPU miss
// recouvrement measured IN PARALLEL, not in series.
//
//     tpoverlap_bench <shard1.gguf> <profile.bin|none> <n_layers> <n_expert> <layer[,layer]> <sres> <gmiss> <tokens> [iters] [--fake]
//
// It is the `tpprod_bench` harness (dynamic profile-ranked ExpertCache tier, byte-for-byte verify, no ZERO blob,
// half-FF demi blobs card0/card1, CPU expert kernels from native_expert.hpp) with ONE change: the CPU recouvrement
// of the cache MISSES runs on a WORKER POOL IN PARALLEL with the compute of the cache HITS, the way src/core/
// expert_source.cpp + verify.cpp overlap the pool's CPU experts with the resident (GPU) work via the doorbell
// (doorbell_publish_res / m_ids_) and the flags (m_flagA_/m_flagB_/m_flag_, mapped m_ymiss_).
//
// In the CPU-only bench there is no GPU, so the HIT experts stand in for the "GPU proxy" work that production
// overlaps with the CPU pool, and the MISS experts are the pool's work. Every window is timed twice:
//   * SERIAL  : every expert (hit + miss) computed back-to-back on one thread  = the OLD tpprod measurement.
//   * OVERLAP : a persistent pool computes the MISS experts from the doorbell while the main thread computes the
//               HIT experts; the combine waits on the pool's done flag (m_flag_ analogue), bounded spin.
// TP_OVERLAP selects the arm whose tok/s is reported. The overlap-vs-serial bitwise self-check runs either way and
// is the correctness gate: TP_OVERLAP=0 keeps the reported path byte-identical to tpprod.
//
// CPU ONLY: no cudaMalloc, no device memory, no grouped kernel, no GPU, no --gpus. Does NOT touch the serve path,
// the resident worker (generate.cpp win / STRATA_TP_OPT) or verify.cpp - those stay byte-identical.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace cpu = strata::kernels::cpu;

// A host mirror of ExpertCache: a slot arena of demi blobs, a residency table (slot_of/admit), a blocking fill
// and a byte-for-byte verify. No eviction (ExpertCache's deliberate property), no ZERO blob.
class HostTier {
public:
    bool open(int64_t n_expert, int64_t slots, size_t blob_bytes, std::string& err) {
        if (slots <= 0) { err = "no slots"; return false; }
        n_expert_ = n_expert; slots_ = slots; blob_ = blob_bytes;
        residency_.assign((size_t) n_expert, strata::core::kNotResident);
        d0_.assign((size_t) slots * blob_bytes, 0);
        d1_.assign((size_t) slots * blob_bytes, 0);
        next_free_ = 0;
        return true;
    }
    int32_t slot_of(int64_t e) const {
        if (e < 0 || e >= n_expert_) return strata::core::kNotResident;
        return residency_[(size_t) e];
    }
    int64_t resident() const { return next_free_; }
    int32_t admit(int64_t e, std::string& err) {
        if (e < 0 || e >= n_expert_) { err = "bad expert"; return strata::core::kNotResident; }
        if (residency_[(size_t) e] != strata::core::kNotResident) return residency_[(size_t) e];
        if (next_free_ >= slots_) { err = "tier full"; return strata::core::kNotResident; }
        int32_t s = (int32_t) next_free_++;
        residency_[(size_t) e] = s;
        return s;
    }
    bool fill_slot(int32_t s, const uint8_t* half0, const uint8_t* half1, std::string& err) {
        if (s < 0 || s >= slots_) { err = "bad slot"; return false; }
        std::memcpy(d0_.data() + (size_t) s * blob_, half0, blob_);
        std::memcpy(d1_.data() + (size_t) s * blob_, half1, blob_);
        return true;
    }
    bool verify_slot(int32_t s, const uint8_t* half0, const uint8_t* half1, std::string& err) const {
        if (s < 0 || s >= slots_) { err = "bad slot"; return false; }
        if (std::memcmp(d0_.data() + (size_t) s * blob_, half0, blob_) != 0) { err = "card0 differs"; return false; }
        if (std::memcmp(d1_.data() + (size_t) s * blob_, half1, blob_) != 0) { err = "card1 differs"; return false; }
        return true;
    }
    const uint8_t* slot0(int32_t s) const { return d0_.data() + (size_t) s * blob_; }
    const uint8_t* slot1(int32_t s) const { return d1_.data() + (size_t) s * blob_; }
private:
    std::vector<int32_t> residency_;
    std::vector<uint8_t> d0_, d1_;
    int64_t n_expert_ = 0, slots_ = 0, next_free_ = 0;
    size_t blob_ = 0;
};

// Per-worker scratch. The production pool's jobs are independent per expert; a shared activation/hidden scratch
// would be a data race under the pool. Each worker owns its scratch; out slots are per-expert disjoint so hits and
// misses written by different threads never collide (order-independent, bitwise identical to serial).
struct Scratch {
    std::vector<uint8_t> act, hq;
    std::vector<float> ff, row;
    std::vector<void*> actp, hqp;
    std::vector<float*> ffpp, outpp;
    void init(size_t actb, size_t hb, int NTOK, int FF_HALF, int H) {
        act.assign((size_t) NTOK * actb, 0); hq.assign((size_t) NTOK * hb, 0);
        ff.assign((size_t) NTOK * FF_HALF, 0); row.assign((size_t) NTOK * H, 0);
        actp.resize(NTOK); hqp.resize(NTOK); ffpp.resize(NTOK); outpp.resize(NTOK);
        for (int t = 0; t < NTOK; ++t) {
            actp[t] = act.data() + (size_t) t * actb; hqp[t] = hq.data() + (size_t) t * hb;
            ffpp[t] = ff.data() + (size_t) t * FF_HALF; outpp[t] = row.data() + (size_t) t * H;
        }
    }
};

// Per-window globals the worker compute reads (so a worker only needs the slot index g, exactly like the pool
// consuming a doorbell list).
static const strata::kernels::cpu::NativeFmt* G_FH = nullptr;
static std::vector<const uint8_t*>* G_C0 = nullptr;
static std::vector<const uint8_t*>* G_C1 = nullptr;
static std::vector<int32_t>* G_TOKV = nullptr;
static std::vector<float>* G_O0 = nullptr;
static std::vector<float>* G_O1 = nullptr;
static int G_NTOK = 8, G_T = 1, G_H = 2560, G_FFH = 320;

// The CPU-only expert compute for one demi expert (both card halves) into the window's out slots, using a scratch.
static void demi_scr(int g, const uint8_t* b0, const uint8_t* b1, Scratch& scr) {
    // card0
    cpu::native_gu_rows(*G_FH, b0, scr.actp.data(), G_NTOK, scr.ffpp.data(), 0, G_FFH);
    for (int tt = 0; tt < G_NTOK; ++tt) cpu::native_quant_h(*G_FH, scr.ffpp[tt], scr.hqp[tt]);
    cpu::native_down_rows(*G_FH, b0, scr.hqp.data(), G_NTOK, scr.outpp.data(), 0, G_H);
    for (int j = 0; j < G_T; ++j)
        std::memcpy(G_O0->data() + (size_t) (g * G_T + j) * G_H, scr.row.data() + (size_t) (*G_TOKV)[g * G_T + j] * G_H, (size_t) G_H * 4);
    // card1
    cpu::native_gu_rows(*G_FH, b1, scr.actp.data(), G_NTOK, scr.ffpp.data(), 0, G_FFH);
    for (int tt = 0; tt < G_NTOK; ++tt) cpu::native_quant_h(*G_FH, scr.ffpp[tt], scr.hqp[tt]);
    cpu::native_down_rows(*G_FH, b1, scr.hqp.data(), G_NTOK, scr.outpp.data(), 0, G_H);
    for (int j = 0; j < G_T; ++j)
        std::memcpy(G_O1->data() + (size_t) (g * G_T + j) * G_H, scr.row.data() + (size_t) (*G_TOKV)[g * G_T + j] * G_H, (size_t) G_H * 4);
}
static void demi_worker(int g, Scratch& scr) { demi_scr(g, (*G_C0)[(size_t) g], (*G_C1)[(size_t) g], scr); }

// The worker pool: a doorbell (the list of MISS expert slots published at plan time) + a generation counter (the
// flag that releases the workers) + a done counter (the m_flag_ analogue the combine waits on). Persistent across
// the timing loop, like FileExpertSource's io_workers_ / the expert pool.
class MissPool {
public:
    void start(int W) {
        W_ = W; shutdown_.store(false); gen_.store(0); cursor_.store(0); done_.store(0); job_n_ = 0;
        for (int w = 0; w < W_; ++w) th_.emplace_back([this, w] { worker(w); });
    }
    void stop() {
        shutdown_.store(true);
        cv_.notify_all();
        for (std::thread& t : th_) if (t.joinable()) t.join();
        th_.clear();
    }
    int workers() const { return W_; }
    void set_scratch(std::vector<Scratch>* s) { scratch_ = s; }   // set before start(): a worker reads it under the lock
    void publish(const std::vector<int32_t>& misses) {   // doorbell: hand the pool the miss list and release it
        std::unique_lock<std::mutex> lk(mu_);
        job_g_ = misses; job_n_ = (int) misses.size();
        cursor_.store(0); done_.store(0);
        gen_.fetch_add(1, std::memory_order_release);
        lk.unlock();
        cv_.notify_all();
    }
    bool wait_done(int expected) {   // combine wait on the done flag (m_flag_), bounded spin
        const long kSpinMax = 400000000;   // bounded: a spin that never ends is a hang, never a false result
        long spins = 0;
        while (done_.load(std::memory_order_acquire) < expected) {
            std::this_thread::yield();
            if (++spins > kSpinMax) return false;
        }
        return true;
    }
private:
    void worker(int wid) {
        int my_gen = -1;
        for (;;) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this, my_gen] { return shutdown_.load() || gen_.load(std::memory_order_acquire) != my_gen; });
            if (shutdown_.load()) return;
            my_gen = gen_.load(std::memory_order_acquire);
            int n = job_n_;
            Scratch* scr = &(*scratch_)[(size_t) wid];   // scratch_ is set before the first publish; the lock orders it
            lk.unlock();
            for (;;) {
                int idx = cursor_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n) break;
                demi_worker(job_g_[(size_t) idx], *scr);
                done_.fetch_add(1, std::memory_order_release);
            }
        }
    }
    int W_ = 0;
    std::vector<Scratch>* scratch_ = nullptr;
    std::atomic<bool> shutdown_{false};
    std::atomic<int> gen_{0};
    std::atomic<int> cursor_{0};
    std::atomic<int> done_{0};
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::thread> th_;
    std::vector<int32_t> job_g_;
    int job_n_ = 0;
};

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool fake = false;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) { if (std::strcmp(argv[i], "--fake") == 0) fake = true; else pos.push_back(argv[i]); }
    if (pos.size() < 8) {
        std::fprintf(stderr,
            "usage: tpoverlap_bench <shard1.gguf> <profile.bin|none> <n_layers> <n_expert> <layer[,layer]> <sres> <gmiss> <tokens> [iters] [--fake]\n"
            "env: TP_OVERLAP=0|1 (arm whose tok/s is reported), TP_POOL=<workers>\n");
        return 2;
    }
    const bool overlap = [] { const char* v = std::getenv("TP_OVERLAP"); return v && std::atoi(v) != 0; }();
    const int nproc_pool = [] { const char* v = std::getenv("TP_POOL"); return v ? std::atoi(v) : 0; }();

    strata::GgufFile gguf(pos[0]);
    const std::string profile_path = pos[1];
    const int64_t n_layers = std::atoll(pos[2].c_str()), n_expert = std::atoll(pos[3].c_str());
    std::vector<int> layers;
    { std::stringstream ss(pos[4]); std::string t; while (std::getline(ss, t, ',')) layers.push_back(std::atoi(t.c_str())); }
    const int64_t SRES = std::atoll(pos[5].c_str()), GMISS = std::atoll(pos[6].c_str());
    const int T = std::atoi(pos[7].c_str());
    const int iters = (pos.size() >= 9) ? std::atoi(pos[8].c_str()) : 20;
    const int NTOK = 8;
    if (T < 1 || T > NTOK || SRES < 1) { std::fprintf(stderr, "tokens 1..8, sres >= 1\n"); return 2; }
    const int64_t H = 2560, FF_FULL = 640, FF_HALF = 320;

    // Read the frequency profile ONCE (expert_cache.hpp read_expert_profile): ranked (layer,expert) pairs.
    std::vector<std::pair<int32_t, int32_t>> prof; int64_t pslots = 0; std::string perr;
    if (profile_path != "none") {
        if (!strata::core::read_expert_profile(profile_path, n_layers, n_expert, prof, pslots, perr))
            std::fprintf(stderr, "tpoverlap: profile not read (%s); falling back to layout ids\n", perr.c_str());
    }
    std::vector<std::vector<int32_t>> ranked((size_t) n_layers);
    for (const auto& pr : prof) {
        const int64_t l = (int64_t) pr.first, e = (int64_t) pr.second;
        if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) ranked[(size_t) l].push_back((int32_t) e);
    }

    int failures = 0, tier_verify_fail = 0, tier_gguf_diff = 0, overlap_diff = 0, spin_fallback = 0;
    long long hit_total = 0, miss_total = 0;
    for (int l : layers) {
        const strata::TensorInfo* t[3] = {};
        const char* roles[3] = {"gate", "up", "down"};
        for (const auto& ti : gguf.tensors())
            for (int r = 0; r < 3; ++r)
                if (ti.name == "blk." + std::to_string(l) + ".ffn_" + roles[r] + "_exps.weight") t[r] = &ti;
        if (!t[0] || !t[1] || !t[2]) { std::printf("layer %d: no expert tensors\n", l); ++failures; continue; }
        cpu::NativeFmt fw, fh; std::string err;
        if (!cpu::native_fmt((int) t[0]->type, (int) t[2]->type, H, FF_FULL, fw, err)) { std::printf("layer %d: whole: %s\n", l, err.c_str()); ++failures; continue; }
        if (!cpu::native_fmt((int) t[0]->type, (int) t[2]->type, H, FF_HALF, fh, err)) { std::printf("layer %d: half: %s\n", l, err.c_str()); ++failures; continue; }
        const size_t gu_row_full = fw.gu_row;
        const size_t gu_bytes_full = (size_t) FF_FULL * gu_row_full;
        const size_t drow_full = (fw.bytes - fw.down_off) / H;
        const size_t drow_half = drow_full / 2;

        // Demand window: a profile-ranked resident hot set (the tier's experts) + GMISS cold (non-resident).
        // --fake reproduces the OLD harness: residency = layout ids 0..SRES-1 (not the profile) and a ZERO blob for every miss.
        std::vector<int32_t> resident, cold;
        {
            std::unordered_set<int32_t> taken;
            if (fake) {
                for (int32_t e = 0; (int64_t) resident.size() < SRES && e < (int32_t) n_expert; ++e)
                    if (taken.insert(e).second) resident.push_back(e);
            } else {
                for (int32_t e : ranked[(size_t) l]) if (taken.insert(e).second) { resident.push_back(e); if ((int64_t) resident.size() >= SRES) break; }
                for (int32_t e = 0; (int64_t) resident.size() < SRES && e < (int32_t) n_expert; ++e) if (taken.insert(e).second) resident.push_back(e);
            }
            for (int32_t e : ranked[(size_t) l]) if (!taken.count(e) && (int64_t) cold.size() < GMISS) { taken.insert(e); cold.push_back(e); }
            for (int32_t e = 0; (int64_t) cold.size() < GMISS && e < (int32_t) n_expert; ++e) if (taken.insert(e).second) cold.push_back(e);
        }
        const int GRES = (int) resident.size(), GC = (int) cold.size(), G = GRES + GC;
        if (G < 1) { std::printf("layer %d: empty demand set\n", l); ++failures; continue; }
        std::vector<int32_t> dem; dem.reserve(G); for (int32_t e : resident) dem.push_back(e); for (int32_t e : cold) dem.push_back(e);

        // Build the GGUF demi blobs (the file tier's in-place reads) for every routed expert (byte-aligned as
        // tp_cache_bench's fill lambda).
        auto fill = [&](uint8_t* dstW, uint8_t* dst0, uint8_t* dst1, int32_t E) {
            std::memcpy(dstW, gguf.tensor_data(*t[0]) + (size_t) E * gu_bytes_full, gu_bytes_full);
            std::memcpy(dstW + gu_bytes_full, gguf.tensor_data(*t[1]) + (size_t) E * gu_bytes_full, gu_bytes_full);
            for (int64_t r = 0; r < H; ++r) std::memcpy(dstW + fw.down_off + r * drow_full, gguf.tensor_data(*t[2]) + (size_t) E * drow_full * H + r * drow_full, drow_full);
            std::memcpy(dst0, gguf.tensor_data(*t[0]) + (size_t) E * gu_bytes_full, FF_HALF * gu_row_full);
            std::memcpy(dst0 + FF_HALF * gu_row_full, gguf.tensor_data(*t[1]) + (size_t) E * gu_bytes_full, FF_HALF * gu_row_full);
            for (int64_t r = 0; r < H; ++r) std::memcpy(dst0 + fh.down_off + r * drow_half, gguf.tensor_data(*t[2]) + (size_t) E * drow_full * H + r * drow_full, drow_half);
            std::memcpy(dst1, gguf.tensor_data(*t[0]) + (size_t) E * gu_bytes_full + FF_HALF * gu_row_full, FF_HALF * gu_row_full);
            std::memcpy(dst1 + FF_HALF * gu_row_full, gguf.tensor_data(*t[1]) + (size_t) E * gu_bytes_full + FF_HALF * gu_row_full, FF_HALF * gu_row_full);
            for (int64_t r = 0; r < H; ++r) std::memcpy(dst1 + fh.down_off + r * drow_half, gguf.tensor_data(*t[2]) + (size_t) E * drow_full * H + r * drow_full + drow_half, drow_half);
        };
        std::vector<uint8_t> ggW((size_t) G * fw.bytes), ggH0((size_t) G * fh.bytes), ggH1((size_t) G * fh.bytes);
        for (int g = 0; g < G; ++g) fill(ggW.data() + (size_t) g * fw.bytes, ggH0.data() + (size_t) g * fh.bytes, ggH1.data() + (size_t) g * fh.bytes, dem[(size_t) g]);

        // Fill the production tier from the profile-ranked resident experts and verify it byte for byte.
        HostTier tier; std::string terr;
        if (!tier.open(n_expert, (int64_t) GRES, fh.bytes, terr)) { std::printf("layer %d: tier open: %s\n", l, terr.c_str()); ++failures; continue; }
        int tver = 0;
        for (int g = 0; g < GRES; ++g) {
            std::string verr;
            int32_t s = tier.admit(dem[(size_t) g], verr);
            const uint8_t* h0 = ggH0.data() + (size_t) g * fh.bytes;
            const uint8_t* h1 = ggH1.data() + (size_t) g * fh.bytes;
            if (s < 0 || !tier.fill_slot(s, h0, h1, verr) || !tier.verify_slot(s, h0, h1, verr)) { std::printf("layer %d: tier fill/verify expert %d: %s\n", l, (int) dem[(size_t) g], verr.c_str()); ++tver; }
        }
        tier_verify_fail += tver;

        // Token activations.
        std::vector<float> x((size_t) NTOK * H);
        { std::mt19937 rng(17 + l); std::normal_distribution<float> nd(0.f, 1.f); for (auto& v : x) v = nd(rng); }
        const int NE = G * T;
        std::vector<int32_t> tokv(NE);
        for (int g = 0; g < G; ++g) for (int j = 0; j < T; ++j) tokv[g * T + j] = (g * 3 + j) % NTOK;

        // Production window: hits read the tier's demi blob, misses read the GGUF demi blob (CPU recouvrement).
        std::vector<const uint8_t*> c0(G), c1(G);
        for (int g = 0; g < G; ++g) {
            int32_t s = tier.slot_of(dem[(size_t) g]);
            if (s >= 0) { c0[g] = tier.slot0(s); c1[g] = tier.slot1(s); }                                   // HIT: tier demi blob
            else { c0[g] = ggH0.data() + (size_t) g * fh.bytes; c1[g] = ggH1.data() + (size_t) g * fh.bytes; }  // MISS: GGUF demi blob
        }
        // Miss doorbell list: the indices g of the cold (non-resident) experts.
        std::vector<int32_t> miss_idx; miss_idx.reserve(GC);
        for (int g = GRES; g < G; ++g) miss_idx.push_back((int32_t) g);

        // Scratch: main thread + pool workers (each worker owns its own scratch; out slots are disjoint).
        const int W = (nproc_pool > 0) ? nproc_pool : std::min<int>(std::max<int>(GC, 1), 16);
        std::vector<Scratch> pool_scr((size_t) W);
        Scratch main_scr;
        main_scr.init(fh.act_bytes, fh.h_bytes, NTOK, FF_HALF, H);
        for (auto& s : pool_scr) s.init(fh.act_bytes, fh.h_bytes, NTOK, FF_HALF, H);

        auto quant_scr = [&](Scratch& scr) { for (int tt = 0; tt < NTOK; ++tt) cpu::native_quant_act(fh, x.data() + (size_t) tt * H, scr.actp[tt]); };

        // Publish the per-window globals the pool's compute reads (out slots + tokv + the selected blobs + formats).
        G_FH = &fh; G_NTOK = NTOK; G_T = T; G_H = (int) H; G_FFH = (int) FF_HALF;
        G_TOKV = &tokv; G_C0 = &c0; G_C1 = &c1;
        std::vector<float> out0((size_t) NE * H), out1((size_t) NE * H);
        G_O0 = &out0; G_O1 = &out1;

        MissPool pool; pool.set_scratch(&pool_scr); pool.start(W);

        auto run_serial = [&] {
            quant_scr(main_scr);
            std::fill(out0.begin(), out0.end(), 0.f);
            std::fill(out1.begin(), out1.end(), 0.f);
            for (int g = 0; g < G; ++g) {
                if (fake && g >= GRES) continue;   // fake ZERO blob for every miss
                demi_scr(g, c0[g], c1[g], main_scr);
            }
        };
        // Overlap: doorbell the miss experts, main thread computes the HITS (GPU-proxy work) while the pool computes
        // the MISSES (CPU recouvrement) from its own scratch; combine waits on the pool's done flag.
        auto run_overlap = [&] {
            std::fill(out0.begin(), out0.end(), 0.f);
            std::fill(out1.begin(), out1.end(), 0.f);
            // fake has no CPU recouvrement (the OLD harness's zero blob): overlap must equal serial there.
            if (fake || GC == 0) { run_serial(); return; }
            quant_scr(main_scr);
            for (auto& s : pool_scr) quant_scr(s);
            pool.publish(miss_idx);
            for (int g = 0; g < GRES; ++g) demi_scr(g, c0[g], c1[g], main_scr);   // hits on the main thread
            if (!pool.wait_done(GC)) {
                ++spin_fallback;   // bounded spin overflow: finish the misses on the main thread (CPU fallback)
                for (int g = GRES; g < G; ++g) demi_scr(g, c0[g], c1[g], main_scr);
            }
        };

        // Parity + accounting (computed once on the serial result, not timed), exactly as tpprod.
        run_serial();
        std::vector<float> outSer0 = out0, outSer1 = out1;
        std::vector<float> outWref((size_t) NE * H);
        {
            std::vector<uint8_t> wact((size_t) NTOK * fw.act_bytes), whq((size_t) NTOK * fw.h_bytes);
            std::vector<float> wff((size_t) NTOK * FF_FULL), wrow((size_t) NTOK * H);
            std::vector<void*> wa(NTOK), wh(NTOK); std::vector<float*> wf(NTOK), wo(NTOK);
            for (int tt = 0; tt < NTOK; ++tt) { wa[tt] = wact.data() + (size_t) tt * fw.act_bytes; wh[tt] = whq.data() + (size_t) tt * fw.h_bytes; wf[tt] = wff.data() + (size_t) tt * FF_FULL; wo[tt] = wrow.data() + (size_t) tt * H; }
            auto whole1 = [&](int g, const uint8_t* blob) {
                for (int tt = 0; tt < NTOK; ++tt) cpu::native_quant_act(fw, x.data() + (size_t) tt * H, wa[tt]);
                cpu::native_gu_rows(fw, blob, wa.data(), NTOK, wf.data(), 0, (int) FF_FULL);
                for (int tt = 0; tt < NTOK; ++tt) cpu::native_quant_h(fw, wf[tt], wh[tt]);
                cpu::native_down_rows(fw, blob, wh.data(), NTOK, wo.data(), 0, (int) H);
                for (int j = 0; j < T; ++j)
                    std::memcpy(outWref.data() + (size_t) (g * T + j) * H, wrow.data() + (size_t) tokv[g * T + j] * H, (size_t) H * 4);
            };
            for (int g = 0; g < G; ++g) whole1(g, ggW.data() + (size_t) g * fw.bytes);
        }
        size_t ndiff_whole = 0; double sd = 0, sr = 0, md = 0, mr = 0;
        for (size_t i = 0; i < outWref.size(); ++i) {
            const float got = outSer0[i] + outSer1[i];
            const double d = (double) got - outWref[i];
            sd += d * d; sr += (double) outWref[i] * outWref[i];
            md = std::fmax(md, std::fabs(d)); mr = std::fmax(mr, std::fabs((double) outWref[i]));
            if (d != 0.0) ++ndiff_whole;
        }
        const double rel_whole = std::sqrt(sd / (sr + 1e-30)), rel_max_whole = md / (mr + 1e-30);
        (void) rel_max_whole;   // reported below via the tier line; kept for the accounting audit

        // tier-vs-GGUF bitwise parity per resident (hit) expert (as tpprod).
        size_t tvg = 0;
        if (!fake) {
            std::vector<float> a0((size_t) T * H), b0((size_t) T * H);
            Scratch one_scr; one_scr.init(fh.act_bytes, fh.h_bytes, NTOK, FF_HALF, H);
            quant_scr(one_scr);
            auto one = [&](const uint8_t* blob, float* dst) {
                cpu::native_gu_rows(fh, blob, one_scr.actp.data(), NTOK, one_scr.ffpp.data(), 0, (int) FF_HALF);
                for (int tt = 0; tt < NTOK; ++tt) cpu::native_quant_h(fh, one_scr.ffpp[tt], one_scr.hqp[tt]);
                cpu::native_down_rows(fh, blob, one_scr.hqp.data(), NTOK, one_scr.outpp.data(), 0, (int) H);
                for (int j = 0; j < T; ++j) std::memcpy(dst + (size_t) j * H, one_scr.row.data() + (size_t) tokv[0 * T + j] * H, (size_t) H * 4);
            };
            for (int g = 0; g < GRES; ++g) {
                const uint8_t* tg = tier.slot0(tier.slot_of(dem[(size_t) g]));
                const uint8_t* gg = ggH0.data() + (size_t) g * fh.bytes;
                one(tg, a0.data()); one(gg, b0.data());
                if (std::memcmp(a0.data(), b0.data(), (size_t) T * H * 4) != 0) ++tvg;
            }
        }
        tier_gguf_diff += (int) tvg;

        // OVERLAP vs SERIAL bitwise self-check (correctness gate): the overlapped result must equal the serial one.
        run_overlap();
        size_t ndiff_ov = 0;
        for (size_t i = 0; i < out0.size(); ++i) { if (out0[i] != outSer0[i] || out1[i] != outSer1[i]) ++ndiff_ov; }
        if (ndiff_ov) ++overlap_diff;

        // Timings: serial (the old tpprod measurement) and overlapped (production-style recouvrement).
        double tser = 1e30, tov = 1e30;
        for (int r = 0; r < 3; ++r) {
            for (int i = 0; i < 3; ++i) run_serial();
            auto a = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) run_serial();
            tser = std::fmin(tser, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / iters);

            for (int i = 0; i < 3; ++i) run_overlap();
            a = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) run_overlap();
            tov = std::fmin(tov, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / iters);
        }
        const double win_s = 1e3 / (overlap ? tov : tser);
        const double hitpct = (double) GRES / (double) G * 100.0;
        const double miss_mib = (double) GC * fh.bytes / (1024.0 * 1024.0);
        hit_total += GRES; miss_total += GC;

        std::printf("layer %2d %-7s/%-6s G %d (hit %d + miss %d, hit%% %.1f) T %d pool %d | serial: %9.1f us/win | overlap: %9.1f us/win | gain %5.1f%% | tok/s %.1f | CPU-miss bytes %.2f MiB | overlap/serial %s | tier verify %s | tier-vs-gguf %s | demi/whole parity: %s (rel rms %.2e)\n",
                    l, ggml_type_name((ggml_type) fw.gu_type), ggml_type_name((ggml_type) fw.d_type),
                    G, GRES, GC, hitpct, T, W, tser, tov, 100.0 * (tser - tov) / tser, win_s * T, miss_mib,
                    ndiff_ov ? "DIFFERS" : "bitwise equal",
                    tver ? "FAILED" : "byte-equal",
                    fake ? "n/a (fake)" : (tvg ? "differs" : "bitwise equal"),
                    (ndiff_whole==0 ? "bitwise equal" : (rel_whole<=1e-4 ? "fp rounding" : "GROSS")), rel_whole);
        if (tver) ++failures;
        if (!fake && tvg) ++failures;
        if (!fake && rel_whole > 1e-4) ++failures;
        if (ndiff_ov) ++failures;   // overlap must not change the result

        pool.stop();   // join the pool before the next layer (a joinable std::thread destructor would terminate)
    }
    const double hit_all = (hit_total + miss_total) ? 100.0 * (double) hit_total / (double) (hit_total + miss_total) : 0.0;
    std::printf("tpoverlap_bench: %s arm, overall cache hit %.1f%%, %d layer failures (tier-verify/tier-vs-gguf/gross half-whole/overlap!=serial), pool-spin fallbacks %d\n",
                overlap ? "OVERLAP" : "SERIAL", hit_all, failures, spin_fallback);
    (void) tier_verify_fail; (void) tier_gguf_diff; (void) overlap_diff;
    return failures ? 1 : 0;
}
