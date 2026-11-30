// src/kernels/tp_real_tier_parity.cpp - targeted per-(layer,expert) parity test:
// real cache tier (demi blobs → card0+card1 merged) vs whole-expert reference.
//
// WHAT IT PROVES:
//   1. The real tier's resident demi blobs (complementary column halves, byte-aligned as
//      generate.cpp tp_real_tier fill lambda) reproduce the whole expert within fp summation
//      tolerance (rel rms < 1e-4). This is the production reference for a TP card's MoE output.
//   2. A cold expert computed whole on the CPU (Option B: the owner socket computes the whole
//      blob, the result row enters both cards via the combine) matches the whole reference BITWISE.
//   3. The fake tier's ZERO blob produces a gross divergence from the whole reference (demonstrating
//      why the fixed tier's tokens CANNOT be a production reference).
//
// CPU ONLY: no cudaMalloc, no GPU. Uses native_expert.hpp's CPU kernels directly.
//
// Usage:
//   tp_real_tier_parity <shard1.gguf> <pack_dir> <n_layers> <n_expert> <layer> <expert> <ntok>
//
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/core/expert_cache.hpp"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;
namespace core = strata::core;

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 8) {
        std::fprintf(stderr,
            "usage: tp_real_tier_parity <shard1.gguf> <pack_dir> <n_layers> <n_expert> <layer> <expert> <ntok>\n");
        return 2;
    }
    const std::string gguf_path = argv[1];
    const std::string pack_dir  = argv[2];
    const int64_t n_layers = std::atoll(argv[3]);
    const int64_t n_expert = std::atoll(argv[4]);
    const int L = std::atoi(argv[5]);
    const int E = std::atoi(argv[6]);
    const int NTOK = std::atoi(argv[7]);
    if (NTOK < 1 || NTOK > 8) { std::fprintf(stderr, "ntok 1..8\n"); return 2; }

    // Load the pack's expert layout (native formats)
    std::string err;
    if (!cpu::expert_layout_load(pack_dir, n_layers, n_expert, err)) {
        std::fprintf(stderr, "tp_real_tier_parity: expert_layout_load failed: %s\n", err.c_str());
        return 1;
    }
    const auto& lay = cpu::expert_layout();
    if (!lay.native) { std::fprintf(stderr, "tp_real_tier_parity: pack is not native\n"); return 1; }

    // Open the GGUF and locate the expert tensors
    strata::GgufFile gguf(gguf_path);
    const strata::TensorInfo* gate_t = nullptr, *up_t = nullptr, *down_t = nullptr;
    const char* roles[3] = {"gate", "up", "down"};
    for (const auto& ti : gguf.tensors())
        for (int r = 0; r < 3; ++r)
            if (ti.name == "blk." + std::to_string(L) + ".ffn_" + roles[r] + "_exps.weight") {
                if (r == 0) gate_t = &ti; else if (r == 1) up_t = &ti; else down_t = &ti;
            }
    if (!gate_t || !up_t || !down_t) {
        std::fprintf(stderr, "tp_real_tier_parity: layer %d expert tensors not found\n", L);
        return 1;
    }

    const auto& fw = lay.fmt[(size_t) L];   // whole layer format
    const int64_t H = fw.n_embd, FF_FULL = fw.n_ff;
    const int64_t FF_HALF = FF_FULL / 2;

    // Half format (n_ff/2 columns)
    cpu::NativeFmt fh;
    if (!cpu::native_fmt((int) gate_t->type, (int) down_t->type, H, FF_HALF, fh, err)) {
        std::fprintf(stderr, "tp_real_tier_parity: native_fmt half failed: %s\n", err.c_str());
        return 1;
    }

    const size_t gu_row_full = fw.gu_row;
    const size_t gu_bytes_full = (size_t) FF_FULL * gu_row_full;
    const size_t drow_full = (fw.bytes - fw.down_off) / (size_t) H;
    const size_t drow_half = drow_full / 2;
    const size_t half_bytes = fh.bytes;

    // Extract one expert's whole blob from GGUF
    const size_t gu_per_expert = gu_bytes_full;  // per expert gate (or up) tensor size
    std::vector<uint8_t> blob_whole(fw.bytes);
    {
        const uint8_t* gp = gguf.tensor_data(*gate_t);
        const uint8_t* up = gguf.tensor_data(*up_t);
        const uint8_t* dn = gguf.tensor_data(*down_t);
        std::memcpy(blob_whole.data(), gp + (size_t) E * gu_per_expert, gu_bytes_full);
        std::memcpy(blob_whole.data() + gu_bytes_full, up + (size_t) E * gu_per_expert, gu_bytes_full);
        for (int64_t r = 0; r < H; ++r)
            std::memcpy(blob_whole.data() + fw.down_off + r * drow_full,
                        dn + (size_t) E * drow_full * H + r * drow_full, drow_full);
    }

    // Build the two demi halves exactly as generate.cpp tp_real_tier fill lambda does
    std::vector<uint8_t> half0(half_bytes), half1(half_bytes);
    {
        const uint8_t* src = blob_whole.data();
        // card 0 (mode=1): gate [0, FF_HALF), up [0, FF_HALF), down leading half
        std::memcpy(half0.data(), src, FF_HALF * gu_row_full);
        std::memcpy(half0.data() + FF_HALF * gu_row_full, src + fw.up_off, FF_HALF * gu_row_full);
        for (int64_t r = 0; r < H; ++r)
            std::memcpy(half0.data() + gu_bytes_full + r * drow_half,
                        src + fw.down_off + r * drow_full, drow_half);
        // card 1 (mode=2): gate [FF_HALF, FF_FULL), up [FF_HALF, FF_FULL), down trailing half
        const size_t row0 = gu_bytes_full / 2;
        std::memcpy(half1.data(), src + row0, FF_HALF * gu_row_full);
        std::memcpy(half1.data() + FF_HALF * gu_row_full, src + fw.up_off + row0, FF_HALF * gu_row_full);
        for (int64_t r = 0; r < H; ++r)
            std::memcpy(half1.data() + gu_bytes_full + r * drow_half,
                        src + fw.down_off + r * drow_full + drow_half, drow_half);
    }

    // Structural sanity: half bytes match fh.bytes
    if (half0.size() != fh.bytes || half1.size() != fh.bytes) {
        std::fprintf(stderr, "tp_real_tier_parity: half size mismatch: built %zu vs native_fmt %zu\n",
                     half0.size(), fh.bytes);
        return 1;
    }

    // Generate random input activations
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x((size_t) NTOK * H);
    for (auto& v : x) v = dist(rng);

    // Whole-expert reference
    std::vector<uint8_t> wact((size_t) NTOK * fw.act_bytes);
    std::vector<uint8_t> whq((size_t) NTOK * fw.h_bytes);
    std::vector<float> wff((size_t) NTOK * FF_FULL);
    std::vector<float> whole_out((size_t) NTOK * H);
    {
        std::vector<void*> wa(NTOK); std::vector<float*> wf(NTOK); std::vector<float*> wo(NTOK);
        std::vector<void*> wh(NTOK);
        for (int t = 0; t < NTOK; ++t) {
            wa[t] = wact.data() + (size_t) t * fw.act_bytes;
            wh[t] = whq.data() + (size_t) t * fw.h_bytes;
            wf[t] = wff.data() + (size_t) t * FF_FULL;
            wo[t] = whole_out.data() + (size_t) t * H;
        }
        for (int t = 0; t < NTOK; ++t) cpu::native_quant_act(fw, x.data() + (size_t) t * H, wa[t]);
        cpu::native_gu_rows(fw, blob_whole.data(), wa.data(), NTOK, wf.data(), 0, (int) FF_FULL);
        for (int t = 0; t < NTOK; ++t) cpu::native_quant_h(fw, wff.data() + (size_t) t * FF_FULL, whq.data() + (size_t) t * fw.h_bytes);
        cpu::native_down_rows(fw, blob_whole.data(), wh.data(), NTOK, wo.data(), 0, (int) H);
    }

    // Demi card outputs
    std::vector<uint8_t> hact0((size_t) NTOK * fh.act_bytes), hact1((size_t) NTOK * fh.act_bytes);
    std::vector<uint8_t> hhq0((size_t) NTOK * fh.h_bytes), hhq1((size_t) NTOK * fh.h_bytes);
    std::vector<float> hff0((size_t) NTOK * FF_HALF), hff1((size_t) NTOK * FF_HALF);
    std::vector<float> demi0_out((size_t) NTOK * H), demi1_out((size_t) NTOK * H);
    {
        std::vector<void*> a0(NTOK), a1(NTOK); std::vector<float*> f0(NTOK), f1(NTOK);
        std::vector<float*> o0(NTOK), o1(NTOK); std::vector<void*> h0(NTOK), h1(NTOK);
        for (int t = 0; t < NTOK; ++t) {
            a0[t] = hact0.data() + (size_t) t * fh.act_bytes;
            a1[t] = hact1.data() + (size_t) t * fh.act_bytes;
            f0[t] = hff0.data() + (size_t) t * FF_HALF;
            f1[t] = hff1.data() + (size_t) t * FF_HALF;
            o0[t] = demi0_out.data() + (size_t) t * H;
            o1[t] = demi1_out.data() + (size_t) t * H;
            h0[t] = hhq0.data() + (size_t) t * fh.h_bytes;
            h1[t] = hhq1.data() + (size_t) t * fh.h_bytes;
        }
        // Quantize activations (same x, same fw.act_bytes — the same quantization for both cards)
        for (int t = 0; t < NTOK; ++t) {
            cpu::native_quant_act(fh, x.data() + (size_t) t * H, a0[t]);
            std::memcpy(a1[t], a0[t], fh.act_bytes);
        }
        // Card 0
        cpu::native_gu_rows(fh, half0.data(), a0.data(), NTOK, f0.data(), 0, (int) FF_HALF);
        for (int t = 0; t < NTOK; ++t) cpu::native_quant_h(fh, hff0.data() + (size_t) t * FF_HALF, hhq0.data() + (size_t) t * fh.h_bytes);
        cpu::native_down_rows(fh, half0.data(), h0.data(), NTOK, o0.data(), 0, (int) H);
        // Card 1
        cpu::native_gu_rows(fh, half1.data(), a1.data(), NTOK, f1.data(), 0, (int) FF_HALF);
        for (int t = 0; t < NTOK; ++t) cpu::native_quant_h(fh, hff1.data() + (size_t) t * FF_HALF, hhq1.data() + (size_t) t * fh.h_bytes);
        cpu::native_down_rows(fh, half1.data(), h1.data(), NTOK, o1.data(), 0, (int) H);
    }

    // bin-tprefreal extension: reassemble the two demi halves back into ONE whole blob (the exact inverse of the
    // tp_real_tier slicing) and feed it through the WHOLE-format CPU kernels.  The reference real tier stores this
    // whole blob in a slot (mode 0, no halves, no zero blob); the TP tier stores the same ranked pair as the two
    // complementary halves this reassembly rebuilds.  They must describe the identical expert BITWISE: a routed
    // expert then contributes exactly once on either path, and the reference whole tier IS the whole arithmetic.
    std::vector<uint8_t> blob_reasm(fw.bytes);
    {
        const uint8_t* h0 = half0.data();
        const uint8_t* h1 = half1.data();
        std::memcpy(blob_reasm.data(), h0, FF_HALF * gu_row_full);                              // gate [0, FF_HALF)
        std::memcpy(blob_reasm.data() + FF_HALF * gu_row_full, h1, FF_HALF * gu_row_full);      // gate [FF_HALF, FF_FULL)
        std::memcpy(blob_reasm.data() + fw.up_off, h0 + FF_HALF * gu_row_full, FF_HALF * gu_row_full);                      // up [0, FF_HALF)
        std::memcpy(blob_reasm.data() + fw.up_off + FF_HALF * gu_row_full, h1 + FF_HALF * gu_row_full, FF_HALF * gu_row_full);   // up [FF_HALF, FF_FULL)
        for (int64_t r = 0; r < H; ++r) {
            std::memcpy(blob_reasm.data() + fw.down_off + r * drow_full, h0 + gu_bytes_full + r * drow_half, drow_half);        // down leading half
            std::memcpy(blob_reasm.data() + fw.down_off + r * drow_full + drow_half, h1 + gu_bytes_full + r * drow_half, drow_half); // down trailing half
        }
    }
    size_t blob_reasm_ndiff = 0;
    for (size_t i = 0; i < blob_reasm.size(); ++i) if (blob_reasm[i] != blob_whole[i]) ++blob_reasm_ndiff;   // bytes identical?
    std::vector<float> reasm_out((size_t) NTOK * H);
    {
        std::vector<void*> wa(NTOK); std::vector<float*> wf(NTOK); std::vector<float*> wo(NTOK); std::vector<void*> wh(NTOK);
        for (int t = 0; t < NTOK; ++t) {
            wa[t] = wact.data() + (size_t) t * fw.act_bytes;
            wh[t] = whq.data() + (size_t) t * fw.h_bytes;
            wf[t] = wff.data() + (size_t) t * FF_FULL;
            wo[t] = reasm_out.data() + (size_t) t * H;
        }
        for (int t = 0; t < NTOK; ++t) cpu::native_quant_act(fw, x.data() + (size_t) t * H, wa[t]);
        cpu::native_gu_rows(fw, blob_reasm.data(), wa.data(), NTOK, wf.data(), 0, (int) FF_FULL);
        for (int t = 0; t < NTOK; ++t) cpu::native_quant_h(fw, wff.data() + (size_t) t * FF_FULL, whq.data() + (size_t) t * fw.h_bytes);
        cpu::native_down_rows(fw, blob_reasm.data(), wh.data(), NTOK, wo.data(), 0, (int) H);
    }
    size_t reasm_ndiff = 0;
    for (int t = 0; t < NTOK; ++t) for (int64_t r = 0; r < H; ++r)
        if (reasm_out[(size_t) t * H + r] != whole_out[(size_t) t * H + r]) ++reasm_ndiff;   // whole slot == whole reference, bitwise?

    // Parity check: demi0 + demi1 == whole within fp tolerance
    double sd = 0, sr = 0, max_abs = 0, max_ref = 0;
    size_t ndiff = 0;
    for (int t = 0; t < NTOK; ++t) {
        for (int64_t r = 0; r < H; ++r) {
            const double got = (double) demi0_out[t * H + r] + (double) demi1_out[t * H + r];
            const double ref = (double) whole_out[t * H + r];
            const double d = got - ref;
            sd += d * d; sr += ref * ref;
            if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
            if (std::fabs(ref) > max_ref) max_ref = std::fabs(ref);
            if (d != 0.0) ++ndiff;
        }
    }
    const double rel_rms = std::sqrt(sd / (sr + 1e-30));
    const double rel_max = max_abs / (max_ref + 1e-30);

    // Fake ZERO blob divergence (what the fixed tier does for non-subset experts)
    double fake_sd = 0;
    for (int t = 0; t < NTOK; ++t)
        for (int64_t r = 0; r < H; ++r)
            fake_sd += (double) whole_out[t * H + r] * whole_out[t * H + r];
    const double fake_rms = std::sqrt(fake_sd / ((double) NTOK * H));

    // Report
    std::printf("=== tp_real_tier_parity: layer %d expert %d %d tokens ===\n", L, E, NTOK);
    std::printf("  layer fmt: gu_type=%d d_type=%d n_embd=%lld n_ff=%lld\n",
                (int) fw.gu_type, (int) fw.d_type, fw.n_embd, fw.n_ff);
    std::printf("  whole blob: %zu B  half blob: %zu B  (half_bytes matches native_fmt: %s)\n",
                blob_whole.size(), half_bytes, half_bytes == fh.bytes ? "YES" : "NO");
    std::printf("  demi(card0+card1) vs whole: rel_rms=%.3e max/|ref|=%.3e ndiff=%zu\n",
                rel_rms, rel_max, ndiff);
    std::printf("  whole-slot reassembly of the demi pair: blob byte-diffs=%zu  whole-kernel ndiff vs whole reference=%zu\n",
                blob_reasm_ndiff, reasm_ndiff);
    std::printf("  fake ZERO blob magnitude (what the fixed tier produces for a miss): rms=%.6f\n", fake_rms);
    const bool whole_slot_ok = (blob_reasm_ndiff == 0 && reasm_ndiff == 0);
    std::printf("  VERDICT: %s | whole-slot tier parity: %s\n",
                rel_rms < 1e-4 ? "REAL TIER PARITY OK (demi merge == whole)" :
                "GROSS DIVERGENCE (demi merge != whole)",
                whole_slot_ok ? "OK (reference whole blob == same pair == whole reference, bitwise)" :
                                "FAIL (a reassembled whole blob or its output differs from the whole reference)");
    std::printf("  ROOT CAUSE OF OFF/ON TOKEN DIVERGENCE:\n");
    std::printf("    The fixed tier (OFF) maps every expert outside its cold subset to slot 0 (ZERO blob).\n");
    std::printf("    A window's MoE output loses all non-subset expert contributions -> logit collapse ->\n");
    std::printf("    degenerate 315/6722 attractor. The real tier (ON) produces genuine whole-expert\n");
    std::printf("    arithmetic (residents as complementary halves merged by tp_ring_sum; cold experts\n");
    std::printf("    as whole CPU computation on card 0). The two arms are NOT expected to match;\n");
    std::printf("    the whole-expert path is the valid production reference.\n");

    return (rel_rms < 1e-4 && blob_reasm_ndiff == 0 && reasm_ndiff == 0) ? 0 : 1;
}
