// src/kernels/tpprod_bench.cpp - v100opt tpprod: the REAL production expert path in the TP harness.
//
//     tpprod_bench <shard1.gguf> <profile.bin|none> <n_layers> <n_expert> <layer[,layer]> <sres> <gmiss> <tokens> [iters] [--fake]
//
// Replaces the E3 harness's fake tier (tp_cache_bench: fixed layout-resident experts/layer + a per-card ZERO
// blob for every non-resident id) with the production expert path, measured in SERIES (no pipeline, no MTP):
//   * a DYNAMIC expert cache mirroring src/core/ExpertCache: residency ranked from the routing profile
//     (strata::core::read_expert_profile), per-layer admit/slot_of (ExpertCache R4.2g), a blocking fill and a
//     byte-for-byte verify (fill_slot_blocking + verify_slot). It never evicts and writes NO ZERO blob.
//   * a cache HIT (resident expert) is computed from the tier's own demi blob (the VRAM-resident tier's bytes).
//   * a cache MISS (cold expert) is recouvered on the CPU like src/core/expert_source.cpp: the demi blob read
//     from the GGUF in place (the gguf_mode file tier) and computed on the HOST with the real CPU expert kernels
//     (native_gu_rows / native_quant_act / native_quant_h / native_down_rows). No weight blob crosses to a device.
//   * demi-blobs: card0 = left half of gate/up and left half of the down columns, card1 = right half, sliced
//     byte-aligned exactly as moe_tp_ceiling_bench.cpp / tp_cache_bench.cpp (320 = 640/2). Whole == card0+card1
//     for every routed expert (parity vs the whole reference, fp summation-order only).
//   * tier-vs-GGUF bitwise parity per resident expert proves the tier holds the expert it claims (verify_slot).
//
// CPU ONLY: no cudaMalloc, no device memory, no grouped kernel, no GPU. Does NOT touch the serve path, the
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

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool fake = false;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) { if (std::strcmp(argv[i], "--fake") == 0) fake = true; else pos.push_back(argv[i]); }
    if (pos.size() < 8) {
        std::fprintf(stderr,
            "usage: tpprod_bench <shard1.gguf> <profile.bin|none> <n_layers> <n_expert> <layer[,layer]> <sres> <gmiss> <tokens> [iters] [--fake]\n");
        return 2;
    }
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
            std::fprintf(stderr, "tpprod: profile not read (%s); falling back to layout ids\n", perr.c_str());
    }
    std::vector<std::vector<int32_t>> ranked((size_t) n_layers);
    for (const auto& pr : prof) {
        const int64_t l = (int64_t) pr.first, e = (int64_t) pr.second;
        if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) ranked[(size_t) l].push_back((int32_t) e);
    }

    int failures = 0, tier_verify_fail = 0, tier_gguf_diff = 0;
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
        // --fake reproduces the OLD harness: residency = layout ids 0..SRES-1 (not the profile) and a ZERO blob
        // for every miss.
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

        // Per-token host scratch (the CPU pool's per-token jobs): activation + hidden + result rows.
        std::vector<uint8_t> cact((size_t) NTOK * fh.act_bytes), chq((size_t) NTOK * fh.h_bytes);
        std::vector<float> cff((size_t) NTOK * FF_HALF), crow((size_t) NTOK * H);
        std::vector<void*> actp(NTOK), hqp(NTOK); std::vector<float*> ffpp(NTOK), outpp(NTOK);
        for (int tt = 0; tt < NTOK; ++tt) { actp[tt] = cact.data() + (size_t) tt * fh.act_bytes; hqp[tt] = chq.data() + (size_t) tt * fh.h_bytes; ffpp[tt] = cff.data() + (size_t) tt * FF_HALF; outpp[tt] = crow.data() + (size_t) tt * H; }
        auto quant_all = [&] { for (int tt = 0; tt < NTOK; ++tt) cpu::native_quant_act(fh, x.data() + (size_t) tt * H, actp[tt]); };

        // Compute one demi expert's card output for the window's T entries into out[g*T ..] (entry-major H-wide).
        auto demi1 = [&](int g, const uint8_t* blob, float* out) {
            cpu::native_gu_rows(fh, blob, actp.data(), NTOK, ffpp.data(), 0, (int) FF_HALF);
            for (int tt = 0; tt < NTOK; ++tt) cpu::native_quant_h(fh, ffpp[tt], hqp[tt]);
            cpu::native_down_rows(fh, blob, hqp.data(), NTOK, outpp.data(), 0, (int) H);
            for (int j = 0; j < T; ++j)
                std::memcpy(out + (size_t) (g * T + j) * H, crow.data() + (size_t) tokv[g * T + j] * H, (size_t) H * 4);
        };
        // Compute one whole expert's output for the window's T entries (the half/whole parity reference).
        std::vector<uint8_t> wact((size_t) NTOK * fw.act_bytes), whq((size_t) NTOK * fw.h_bytes);
        std::vector<float> wff((size_t) NTOK * FF_FULL), wrow((size_t) NTOK * H);
        std::vector<void*> wa(NTOK), wh(NTOK); std::vector<float*> wf(NTOK), wo(NTOK);
        for (int tt = 0; tt < NTOK; ++tt) { wa[tt] = wact.data() + (size_t) tt * fw.act_bytes; wh[tt] = whq.data() + (size_t) tt * fw.h_bytes; wf[tt] = wff.data() + (size_t) tt * FF_FULL; wo[tt] = wrow.data() + (size_t) tt * H; }
        auto whole1 = [&](int g, const uint8_t* blob, float* out) {
            for (int tt = 0; tt < NTOK; ++tt) cpu::native_quant_act(fw, x.data() + (size_t) tt * H, wa[tt]);
            cpu::native_gu_rows(fw, blob, wa.data(), NTOK, wf.data(), 0, (int) FF_FULL);
            for (int tt = 0; tt < NTOK; ++tt) cpu::native_quant_h(fw, wf[tt], wh[tt]);
            cpu::native_down_rows(fw, blob, wh.data(), NTOK, wo.data(), 0, (int) H);
            for (int j = 0; j < T; ++j)
                std::memcpy(out + (size_t) (g * T + j) * H, wrow.data() + (size_t) tokv[g * T + j] * H, (size_t) H * 4);
        };

        // Production window: hits read the tier's demi blob, misses read the GGUF demi blob (CPU recouvrement).
        std::vector<const uint8_t*> c0(G), c1(G);
        for (int g = 0; g < G; ++g) {
            const int32_t e = dem[(size_t) g];
            int32_t s = tier.slot_of(e);
            if (s >= 0) { c0[g] = tier.slot0(s); c1[g] = tier.slot1(s); }                                   // HIT: tier demi blob
            else { c0[g] = ggH0.data() + (size_t) g * fh.bytes; c1[g] = ggH1.data() + (size_t) g * fh.bytes; }  // MISS: GGUF demi blob
        }
        std::vector<float> out0((size_t) NE * H), out1((size_t) NE * H);
        auto run_prod = [&] {
            std::fill(out0.begin(), out0.end(), 0.f);
            std::fill(out1.begin(), out1.end(), 0.f);
            for (int g = 0; g < G; ++g) {
                if (fake && g >= GRES) continue;   // fake ZERO blob for every miss
                demi1(g, c0[g], out0.data());
                demi1(g, c1[g], out1.data());
            }
        };
        auto time_prod = [&] {
            for (int i = 0; i < 3; ++i) { quant_all(); run_prod(); }
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) { quant_all(); run_prod(); }
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        };

        // Parity + accounting (computed once, not timed).
        quant_all();
        run_prod();
        std::vector<float> outWref((size_t) NE * H);
        for (int g = 0; g < G; ++g) whole1(g, ggW.data() + (size_t) g * fw.bytes, outWref.data());
        size_t ndiff_whole = 0; double sd = 0, sr = 0, md = 0, mr = 0;
        for (size_t i = 0; i < outWref.size(); ++i) {
            const float got = out0[i] + out1[i];
            const double d = (double) got - outWref[i];
            sd += d * d; sr += (double) outWref[i] * outWref[i];
            md = std::fmax(md, std::fabs(d)); mr = std::fmax(mr, std::fabs((double) outWref[i]));
            if (d != 0.0) ++ndiff_whole;
        }
        const double rel_whole = std::sqrt(sd / (sr + 1e-30)), rel_max_whole = md / (mr + 1e-30);

        // tier-vs-GGUF bitwise parity per resident (hit) expert: the tier read and the fresh GGUF read must match.
        size_t tvg = 0;
        if (!fake) {
            std::vector<float> a0((size_t) T * H), b0((size_t) T * H);
            auto one = [&](const uint8_t* blob, float* dst) {
                cpu::native_gu_rows(fh, blob, actp.data(), NTOK, ffpp.data(), 0, (int) FF_HALF);
                for (int tt = 0; tt < NTOK; ++tt) cpu::native_quant_h(fh, ffpp[tt], hqp[tt]);
                cpu::native_down_rows(fh, blob, hqp.data(), NTOK, outpp.data(), 0, (int) H);
                for (int j = 0; j < T; ++j) std::memcpy(dst + (size_t) j * H, crow.data() + (size_t) tokv[0 * T + j] * H, (size_t) H * 4);
            };
            for (int g = 0; g < GRES; ++g) {
                const uint8_t* tg = tier.slot0(tier.slot_of(dem[(size_t) g]));
                const uint8_t* gg = ggH0.data() + (size_t) g * fh.bytes;
                one(tg, a0.data()); one(gg, b0.data());
                if (std::memcmp(a0.data(), b0.data(), (size_t) T * H * 4) != 0) ++tvg;
            }
        }
        tier_gguf_diff += (int) tvg;

        double tprod = 1e30; for (int r = 0; r < 3; ++r) tprod = std::fmin(tprod, time_prod());
        const double win_s = 1e3 / tprod;
        const double hitpct = (double) GRES / (double) G * 100.0;
        const double miss_mib = (double) GC * fh.bytes / (1024.0 * 1024.0);
        hit_total += GRES; miss_total += GC;

        std::printf("layer %2d %-7s/%-6s G %d (hit %d + miss %d, hit%% %.1f) T %d | demi-TP serial: %9.1f us/window | tok/s %.1f | exp/s %.1f | CPU-miss bytes %.2f MiB | tier verify %s | tier-vs-gguf %s | demi/whole parity: %s (rel rms %.2e, max/|ref| %.2e)\n",
                    l, ggml_type_name((ggml_type) fw.gu_type), ggml_type_name((ggml_type) fw.d_type),
                    G, GRES, GC, hitpct, T, tprod, win_s * T, win_s * (double) G, miss_mib,
                    tver ? "FAILED" : "byte-equal",
                    fake ? "n/a (fake)" : (tvg ? "differs" : "bitwise equal"),
                    (ndiff_whole==0 ? "bitwise equal" : (rel_whole<=1e-4 ? "fp rounding" : "GROSS")), rel_whole, rel_max_whole);
        if (tver) ++failures;
        if (!fake && tvg) ++failures;
        if (!fake && rel_whole > 1e-4) ++failures;   // gross demi/whole divergence is a real bug, not summation order
    }
    const double hit_all = (hit_total + miss_total) ? 100.0 * (double) hit_total / (double) (hit_total + miss_total) : 0.0;
    std::printf("tpprod_bench: %s path, overall cache hit %.1f%%, %d layer failures (tier-verify/tier-vs-gguf/gross half-whole)\n",
                fake ? "FAKE tier" : "PRODUCTION", hit_all, failures);
    return failures ? 1 : 0;
}
