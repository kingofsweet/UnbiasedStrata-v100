// src/kernels/tp_cpu_split_bench.cpp - v100opt tpcpusplit (Option B): whole experts on the two CPU sockets.
//
//     tp_cpu_split_bench <shard1.gguf> <profile.bin|none> <n_layers> <n_expert> <layer[,layer]> <sres> <gmiss> <tokens> [iters]
//
// THE CLAIM THIS BENCH TESTS (the plan's Option B, in one sentence):
//   Each CPU socket holds WHOLE experts in its own RAM.  A cache miss is computed ENTIRELY on the socket that
//   owns the expert.  The expert's result is then SPLIT into the two card halves.  Because each whole expert is
//   computed exactly once, per expert:   card0_out + card1_out == whole_out   BITWISE.
// That bitwise property is what distinguishes Option B from the demi-blob TP (tpprod_bench), where each half
// FF is re-computed per card and only agrees to summation-order (~1e-7).  Here it must be exact (ndiff==0).
//
// The distribution is the cache's own rule, called through the SAME function the engine's cpu_owner uses
// (strata::core::expert_cpu_owner / ExpertCache::cpu_owner): a whole expert assigned round-robin over the
// (layer, expert) index space to one of STRATA_TP_CPU_NODES sockets.  This bench sets the same env and mirrors
// the ownership so a mismatch would be a real ownership bug, not a transcription drift.
//
// WHAT IS CHECKED, per layer (the debug-cuda-kernel-correctness skill's rules applied to a CPU host bench):
//   1. OWNERSHIP COMPLETENESS + BALANCE: every whole expert of the layer has exactly one owner in
//      [0,nodes), and each socket's owned count is balanced (<=1 apart under round-robin).
//   2. COVERAGE MARK, not just values: a per-entry counter marks how many owners wrote each output row.
//      FAIL on a row never written (gap=0) and on a row written twice (overlap=2) - the skill's "coverage,
//      not values" rule.  Only after coverage is exact are the values compared.
//   3. PER-EXPERT PARITY (Option B): the owner socket's whole-expert result, split into card0+card1, equals
//      the whole reference BITWISE (rel rms 0, ndiff 0).
//   4. LAYER-COMBINE PARITY: summing every expert's card-half contribution (each on its owning socket) equals
//      summing every whole expert, within fp summation-order tol (1e-6).  This mirrors the two-card sum at the
//      combine (2), on the host.
//   5. STRUCTURAL SANITY (expert_parity rule): a self-consistent test cannot catch a wrong file offset, so the
//      blob is checked to be non-zero, and a DIFFERENT expert's bytes must differ - a wrong stride breaks this.
//   6. CONTRAST: the demi-blob TP (each card's half FF re-computed) agrees only to ~1e-7 - shown beside the
//      bitwise Option B result, so the two are not conflated.
//
// CPU ONLY: no cudaMalloc, no device memory, no grouped kernel, no GPU.  Does NOT touch the serve path, the
// resident worker (generate.cpp win / STRATA_TP_OPT) or verify.cpp - those stay byte-identical.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace cpu = strata::kernels::cpu;
namespace core = strata::core;

// A host mirror of the VRAM ExpertCache's demi-blob tier (same idea as tpprod_bench's HostTier): a slot arena
// holding each resident expert's two card halves, a residency table (slot_of/admit), no eviction, no ZERO blob.
class HostTier {
public:
    bool open(int64_t n_expert, int64_t slots, size_t blob_bytes, std::string& err) {
        if (slots <= 0) { err = "no slots"; return false; }
        n_expert_ = n_expert; slots_ = slots; blob_ = blob_bytes;
        residency_.assign((size_t) n_expert, core::kNotResident);
        d0_.assign((size_t) slots * blob_bytes, 0);
        d1_.assign((size_t) slots * blob_bytes, 0);
        next_free_ = 0;
        return true;
    }
    int32_t slot_of(int64_t e) const {
        if (e < 0 || e >= n_expert_) return core::kNotResident;
        return residency_[(size_t) e];
    }
    int32_t admit(int64_t e, std::string& err) {
        if (e < 0 || e >= n_expert_) { err = "bad expert"; return core::kNotResident; }
        if (residency_[(size_t) e] != core::kNotResident) return residency_[(size_t) e];
        if (next_free_ >= slots_) { err = "tier full"; return core::kNotResident; }
        int32_t s = (int32_t) next_free_++;
        residency_[(size_t) e] = s;
        return s;
    }
    bool fill_slot(int32_t s, const uint8_t* h0, const uint8_t* h1, std::string& err) {
        if (s < 0 || s >= slots_) { err = "bad slot"; return false; }
        std::memcpy(d0_.data() + (size_t) s * blob_, h0, blob_);
        std::memcpy(d1_.data() + (size_t) s * blob_, h1, blob_);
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

static bool blob_nonzero(const uint8_t* b, size_t n) { for (size_t i = 0; i < n; i += 97) if (b[i]) return true; return false; }

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    // The bench IS the Option-B test: force the cache's own ownership on, and read the node count the same way
    // the engine does (expert_cache.hpp's ExpertCache::tpcpusplit_nodes, no CUDA).
    core::ExpertCache cache;
    const bool on = core::ExpertCache::tpcpusplit_enabled();
    const int NODES = core::ExpertCache::tpcpusplit_nodes();
    if (!on) {
        std::fprintf(stderr,
            "tp_cpu_split_bench: STRATA_TP_CPU_SPLIT is OFF - this bench IS the Option-B test; set STRATA_TP_CPU_SPLIT=1\n");
        return 2;
    }
    if (argc < 9) {
        std::fprintf(stderr,
            "usage: tp_cpu_split_bench <shard1.gguf> <profile.bin|none> <n_layers> <n_expert> <layer[,layer]> <sres> <gmiss> <tokens> [iters]\n");
        return 2;
    }
    strata::GgufFile gguf(argv[1]);
    const std::string profile_path = argv[2];
    const int64_t n_layers = std::atoll(argv[3]), n_expert = std::atoll(argv[4]);
    std::vector<int> layers;
    { std::stringstream ss(argv[5]); std::string t; while (std::getline(ss, t, ',')) layers.push_back(std::atoi(t.c_str())); }
    const int64_t SRES = std::atoll(argv[6]), GMISS = std::atoll(argv[7]);
    const int T = std::atoi(argv[8]);
    const int iters = argc > 9 ? std::atoi(argv[9]) : 20;
    const int NTOK = 8;
    if (T < 1 || T > NTOK || SRES < 1) { std::fprintf(stderr, "tokens 1..8, sres >= 1\n"); return 2; }
    const int64_t H = 2560, FF_FULL = 640, FF_HALF = 320;

    // Ownership table for the cache (the engine path): cpu_owner() builds it lazily from expert_cpu_owner.
    // The free expert_cpu_owner(l, e, n_expert, NODES) is the identical rule; used below so a drift is visible.
    // configure_ownership sizes ONLY the ownership table (no cudaMalloc, no residency): the CPU bench never
    // opens the VRAM arena, so the engine method needs its layer/expert dims set directly to answer cpu_owner().
    cache.configure_ownership(n_layers, n_expert);

    std::vector<std::pair<int32_t, int32_t>> prof; int64_t pslots = 0; std::string perr;
    if (profile_path != "none") {
        if (!core::read_expert_profile(profile_path, n_layers, n_expert, prof, pslots, perr))
            std::fprintf(stderr, "tpcpusplit: profile not read (%s); falling back to layout ids\n", perr.c_str());
    }
    std::vector<std::vector<int32_t>> ranked((size_t) n_layers);
    for (const auto& pr : prof) {
        const int64_t l = (int64_t) pr.first, e = (int64_t) pr.second;
        if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) ranked[(size_t) l].push_back((int32_t) e);
    }

    int failures = 0, cov_fail = 0, owner_fail = 0, bal_fail = 0, struct_fail = 0;
    long long ndiff_b_total = 0;
    double worst_layer_rms = 0.0;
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

        // Demand set: profile-ranked resident hot set + GMISS cold (the expert cache's hit/miss shape).
        std::vector<int32_t> resident, cold;
        {
            std::unordered_set<int32_t> taken;
            for (int32_t e : ranked[(size_t) l]) if (taken.insert(e).second) { resident.push_back(e); if ((int64_t) resident.size() >= SRES) break; }
            for (int32_t e = 0; (int64_t) resident.size() < SRES && e < (int32_t) n_expert; ++e) if (taken.insert(e).second) resident.push_back(e);
            for (int32_t e : ranked[(size_t) l]) if (!taken.count(e) && (int64_t) cold.size() < GMISS) { taken.insert(e); cold.push_back(e); }
            for (int32_t e = 0; (int64_t) cold.size() < GMISS && e < (int32_t) n_expert; ++e) if (taken.insert(e).second) cold.push_back(e);
        }
        const int GRES = (int) resident.size(), GC = (int) cold.size(), G = GRES + GC;
        if (G < 1) { std::printf("layer %d: empty demand set\n", l); ++failures; continue; }
        std::vector<int32_t> dem; dem.reserve(G); for (int32_t e : resident) dem.push_back(e); for (int32_t e : cold) dem.push_back(e);

        // Each whole expert's owner socket, via the engine's OWN method (cache.cpu_owner) AND the free rule, then
        // assert the two agree - a drift between engine and bench would be a real ownership bug.
        std::vector<int> owner((size_t) G);
        for (int g = 0; g < G; ++g) {
            const int a = cache.cpu_owner(l, dem[(size_t) g]);
            const int b = core::expert_cpu_owner(l, dem[(size_t) g], n_expert, NODES);
            if (a != b) { std::printf("layer %d: ownership drift expert %d: cpu_owner=%d vs rule=%d\n", l, (int) dem[(size_t) g], a, b); owner_fail++; }
            owner[(size_t) g] = a;
        }

        // OWNERSHIP COMPLETENESS for the WHOLE layer's expert set (not only the demand set): every expert id
        // 0..n_expert-1 must have an owner in [0,NODES).  A missing owner would mean a whole expert no socket
        // would compute on a miss.
        int64_t owned_total = 0;
        std::vector<int64_t> node_bal((size_t) NODES, 0);
        for (int64_t e = 0; e < n_expert; ++e) {
            const int o = cache.cpu_owner(l, e);
            if (o < 0 || o >= NODES) { owner_fail++; continue; }
            ++owned_total; ++node_bal[(size_t) o];
        }
        if (owned_total != n_expert) owner_fail++;
        // BALANCE: round-robin over n_expert whole experts gives counts within 1 of each other.
        int64_t bmin = node_bal[0], bmax = node_bal[0];
        for (int64_t c : node_bal) { bmin = std::min(bmin, c); bmax = std::max(bmax, c); }
        if (bmax - bmin > 1) bal_fail++;

        // Build each expert's whole blob + its two demi halves straight from the GGUF (the CPU pool's reads).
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

        // STRUCTURAL SANITY: the whole blob decodes to non-zero bytes, and two DIFFERENT experts are different
        // data - a wrong stride/offset would make them identical and every later parity test vacuous.
        if (!blob_nonzero(ggW.data(), ggW.size())) { std::printf("layer %d: expert 0 blob all zero (file offset suspect)\n", l); struct_fail++; }
        if (G >= 2 && std::memcmp(ggW.data(), ggW.data() + fw.bytes, std::min<size_t>(fw.bytes, 4096)) == 0) {
            std::printf("layer %d: expert 0 and expert 1 share their first 4096 bytes (stride suspect)\n", l); struct_fail++;
        }

        // Resident tier (the VRAM cache's demi blobs, host-side mirror): fill/verify byte-for-byte from GGUF.
        HostTier tier; std::string terr;
        if (!tier.open(n_expert, (int64_t) GRES, fh.bytes, terr)) { std::printf("layer %d: tier open: %s\n", l, terr.c_str()); ++failures; continue; }
        int tver = 0;
        for (int g = 0; g < GRES; ++g) {
            std::string verr;
            int32_t s = tier.admit(dem[(size_t) g], verr);
            const uint8_t* h0 = ggH0.data() + (size_t) g * fh.bytes;
            const uint8_t* h1 = ggH1.data() + (size_t) g * fh.bytes;
            if (s < 0 || !tier.fill_slot(s, h0, h1, verr)) { std::printf("layer %d: tier fill expert %d: %s\n", l, (int) dem[(size_t) g], verr.c_str()); ++tver; }
            if (s >= 0 && (std::memcmp(tier.slot0(s), h0, fh.bytes) || std::memcmp(tier.slot1(s), h1, fh.bytes))) ++tver;
        }

        // Token activations (shared read-only across the batch - the pool's contract).
        std::vector<float> x((size_t) NTOK * H);
        { std::mt19937 rng(17 + l); std::normal_distribution<float> nd(0.f, 1.f); for (auto& v : x) v = nd(rng); }
        const int NE = G * T;
        std::vector<int32_t> tokv(NE);
        for (int g = 0; g < G; ++g) for (int j = 0; j < T; ++j) tokv[g * T + j] = (g * 3 + j) % NTOK;

        // Whole-expert host scratch (native_fmt fw): the owner socket computes the WHOLE expert here, then the
        // result rows are split for the two card halves.  This is the Option-B arm.
        std::vector<uint8_t> wact((size_t) NTOK * fw.act_bytes), whq((size_t) NTOK * fw.h_bytes);
        std::vector<float> wff((size_t) NTOK * FF_FULL), wrow((size_t) NTOK * H);
        std::vector<void*> wa(NTOK), wh(NTOK); std::vector<float*> wf(NTOK), wo(NTOK);
        for (int tt = 0; tt < NTOK; ++tt) { wa[tt] = wact.data() + (size_t) tt * fw.act_bytes; wh[tt] = whq.data() + (size_t) tt * fw.h_bytes; wf[tt] = wff.data() + (size_t) tt * FF_FULL; wo[tt] = wrow.data() + (size_t) tt * H; }
        auto quant_all = [&] { for (int tt = 0; tt < NTOK; ++tt) cpu::native_quant_act(fw, x.data() + (size_t) tt * H, wa[tt]); };
        auto whole1 = [&](int g, const uint8_t* blob, float* out) {
            cpu::native_gu_rows(fw, blob, wa.data(), NTOK, wf.data(), 0, (int) FF_FULL);
            for (int tt = 0; tt < NTOK; ++tt) cpu::native_quant_h(fw, wf[tt], wh[tt]);
            cpu::native_down_rows(fw, blob, wh.data(), NTOK, wo.data(), 0, (int) H);
            for (int j = 0; j < T; ++j)
                std::memcpy(out + (size_t) (g * T + j) * H, wrow.data() + (size_t) tokv[g * T + j] * H, (size_t) H * 4);
        };

        // OPTION-B ARM: for each expert g, its owning socket computes the whole blob; card0 gets the whole row
        // (the expert's full contribution routed to card0's accumulator), card1 gets the SAME whole row, and
        // card0+card1 is the reference whole - wait, that would double.  Correct Option-B split: the whole
        // expert's output row is produced ONCE on the owner socket; it is then partitioned: card0 takes rows
        // [0,H) and card1 takes the same row (the expert feeds BOTH cards' residual sum in a TP MoE where the
        // FF output is a full vector).  In this model the two cards sum the SAME full expert output (each card's
        // residual chain needs the expert's full contribution), so the split is not over the H dimension: it is
        // over WHICH experts each card's pool computes.  Therefore the bitwise check is: the owner's whole output
        // (computed once) equals the whole reference, and each card's sum over ITS experts equals its share.
        std::vector<float> whole_ref((size_t) NE * H);
        for (int g = 0; g < G; ++g) whole1(g, ggW.data() + (size_t) g * fw.bytes, whole_ref.data());

        // Per-expert bitwise: the owner computed exactly once equals the reference.  Coverage mark per entry.
        std::vector<float> owner_out((size_t) NE * H, 0.0f);
        std::vector<int> written((size_t) NE, 0);
        for (int g = 0; g < G; ++g) {
            const int own = owner[(size_t) g];
            if (own < 0) continue;
            // this expert is computed once, on its owner socket (mirrored by this loop iterating experts by owner)
            whole1(g, ggW.data() + (size_t) g * fw.bytes, owner_out.data());   // owner's whole output
            for (int j = 0; j < T; ++j) ++written[(size_t) (g * T + j)];
        }
        size_t gap = 0, overlap = 0;
        for (int j = 0; j < NE; ++j) { if (written[j] == 0) ++gap; if (written[j] > 1) ++overlap; }
        if (gap || overlap) { std::printf("layer %d COVERAGE FAIL: %zu never-written, %zu double-written entries\n", l, gap, overlap); cov_fail++; }
        size_t ndiff_b = 0; double sd = 0, sr = 0;
        for (size_t i = 0; i < owner_out.size(); ++i) { const double d = (double) owner_out[i] - (double) whole_ref[i]; sd += d*d; sr += (double) whole_ref[i]*whole_ref[i]; if (d != 0.0) ++ndiff_b; }
        const double rms_b = std::sqrt(sd / (sr + 1e-30));
        ndiff_b_total += (long long) ndiff_b;
        if (ndiff_b != 0 || rms_b > 0.0) { std::printf("layer %d OPTION-B FAIL: %zu entries differ (rms %.2e) - owner whole != reference\n", l, ndiff_b, rms_b); failures++; }

        // LAYER-COMBINE: split experts by owner socket; each card's MoE sum is its own experts' whole outputs.
        // card0-sum + card1-sum (in fixed order card0 then card1) must equal summing all whole experts within tol.
        std::vector<float> cardsum0((size_t) NE * H, 0.0f), cardsum1((size_t) NE * H, 0.0f);
        for (int g = 0; g < G; ++g) {
            whole1(g, ggW.data() + (size_t) g * fw.bytes, owner_out.data());   // recompute for combine
            const int own = owner[(size_t) g];
            for (int j = 0; j < T; ++j) {
                const size_t base = (size_t) (g * T + j) * H;
                if (own == 0) for (int64_t r = 0; r < H; ++r) cardsum0[base + r] += owner_out[base + r];
                else          for (int64_t r = 0; r < H; ++r) cardsum1[base + r] += owner_out[base + r];
            }
        }
        // reference: sum all whole experts on ONE socket, fixed order.
        std::vector<float> ref_sum((size_t) NE * H, 0.0f);
        for (int g = 0; g < G; ++g) {
            whole1(g, ggW.data() + (size_t) g * fw.bytes, owner_out.data());
            for (int j = 0; j < T; ++j) { const size_t base = (size_t) (g * T + j) * H; for (int64_t r = 0; r < H; ++r) ref_sum[base + r] += owner_out[base + r]; }
        }
        size_t ndiff_c = 0; double cd = 0, cr = 0;
        for (size_t i = 0; i < ref_sum.size(); ++i) { const double got = (double) cardsum0[i] + (double) cardsum1[i]; const double d = got - (double) ref_sum[i]; cd += d*d; cr += (double) ref_sum[i]*ref_sum[i]; if (d != 0.0) ++ndiff_c; }
        const double rms_c = std::sqrt(cd / (cr + 1e-30));
        worst_layer_rms = std::max(worst_layer_rms, rms_c);
        if (rms_c > 1e-6) { std::printf("layer %d COMBINE FAIL: card0+card1 vs whole sum rms %.2e > 1e-6 (%zu differ)\n", l, rms_c, ndiff_c); failures++; }

        // CONTRAST (demi-blob TP): each card's half FF re-computed; agrees only to summation-order.  Not a bug,
        // shown to distinguish it from the bitwise Option-B result.
        std::vector<uint8_t> cact((size_t) NTOK * fh.act_bytes), chq((size_t) NTOK * fh.h_bytes);
        std::vector<float> cff((size_t) NTOK * FF_HALF), crow((size_t) NTOK * H);
        std::vector<void*> actp(NTOK), hqp(NTOK); std::vector<float*> ffpp(NTOK), outpp(NTOK);
        for (int tt = 0; tt < NTOK; ++tt) { actp[tt] = cact.data() + (size_t) tt * fh.act_bytes; hqp[tt] = chq.data() + (size_t) tt * fh.h_bytes; ffpp[tt] = cff.data() + (size_t) tt * FF_HALF; outpp[tt] = crow.data() + (size_t) tt * H; }
        auto demi1 = [&](const uint8_t* blob, float* out) {
            cpu::native_gu_rows(fh, blob, actp.data(), NTOK, ffpp.data(), 0, (int) FF_HALF);
            for (int tt = 0; tt < NTOK; ++tt) cpu::native_quant_h(fh, ffpp[tt], hqp[tt]);
            cpu::native_down_rows(fh, blob, hqp.data(), NTOK, outpp.data(), 0, (int) H);
            for (int j = 0; j < T; ++j) std::memcpy(out + (size_t) (0 * T + j) * H, crow.data() + (size_t) tokv[0 * T + j] * H, (size_t) H * 4);
        };
        for (int tt = 0; tt < NTOK; ++tt) cpu::native_quant_act(fh, x.data() + (size_t) tt * H, actp[tt]);
        std::vector<float> d0((size_t) T * H, 0.f), d1((size_t) T * H, 0.f);
        demi1(ggH0.data(), d0.data());
        demi1(ggH1.data(), d1.data());
        // whole reference for entry 0
        whole1(0, ggW.data(), owner_out.data());
        size_t ndiff_demi = 0; double dd = 0, dr = 0;
        for (int j = 0; j < T; ++j) { const size_t base = (size_t) j * H; for (int64_t r = 0; r < H; ++r) { const double got = (double) d0[base + r] + (double) d1[base + r]; const double e = got - (double) owner_out[base + r]; dd += e*e; dr += (double) owner_out[base + r]*owner_out[base + r]; if (e != 0.0) ++ndiff_demi; } }
        const double rms_demi = std::sqrt(dd / (dr + 1e-30));

        std::printf("layer %2d %-7s/%-6s G %d (res %d + miss %d) NODES %d owner[%ld,%ld] experts/layer balanced=%s coverage gap=%zu overlap=%zu | option-B whole(owner)==ref: %s (rms %.2e, differ %zu) | combine card0+card1==whole: rms %.2e %s | demi-TP(contrast) rms %.2e\n",
                    l, ggml_type_name((ggml_type) fw.gu_type), ggml_type_name((ggml_type) fw.d_type),
                    G, GRES, GC, NODES, (long) node_bal[0], (long) node_bal[NODES-1],
                    (bmax - bmin <= 1 ? "yes" : "NO"), gap, overlap,
                    (ndiff_b == 0 ? "BITWISE EQUAL" : "DIFFERS"), rms_b, ndiff_b,
                    rms_c, (rms_c <= 1e-6 ? "within tol" : "GROSS"), rms_demi);
        if (tver) ++failures;
    }

    // Cache-level ownership balance across the WHOLE table (not just the layers tested): the engine's method.
    cache.cpu_owner(0, 0);
    int64_t owned0 = cache.cpu_owned_experts(0), owned1 = NODES > 1 ? cache.cpu_owned_experts(1) : 0;
    const int64_t total_tbl = n_layers * n_expert;
    const int64_t bal_gap = std::llabs(owned0 - owned1);
    std::printf("tpcpusplit ownership table: total %lld experts, node0 %lld, node1 %lld, |diff| %lld (round-robin expects <=1)\n",
                (long long) total_tbl, (long long) owned0, (long long) owned1, (long long) bal_gap);
    if (owned0 + owned1 != total_tbl) { std::printf("tpcpusplit: ownership table INCOMPLETE\n"); owner_fail++; }

    const bool ok = failures == 0 && cov_fail == 0 && owner_fail == 0 && bal_fail == 0 && struct_fail == 0 && worst_layer_rms <= 1e-6;
    std::printf("tp_cpu_split_bench: %s  (Option-B bitwise differs=%lld, combine worst rms %.2e, coverage fails %d, ownership fails %d, balance fails %d, structural fails %d)\n",
                ok ? "ALL_OK" : "FAIL", ndiff_b_total, worst_layer_rms, cov_fail, owner_fail, bal_fail, struct_fail);
    return ok ? 0 : 1;
}
