// v100opt E1: NativeDense TP shares on the REAL model weights. Layers 0-3 are loaded three times (whole, rank 0, rank 1);
// each share is checked against spans re-derived here: geometry, exact disjoint cover, GDN pairing (value head j <-> key
// head j % 16), and native_mmvq (out-row cuts bitwise vs the whole rows, input cuts summed vs the whole product).
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/hc_sfnx.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>
using strata::core::NativeDense; using strata::core::WeightTable; using strata::core::WeightRef;
namespace K = strata::kernels;
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::printf("CUDA %s: %s\n", w, cudaGetErrorString(e)); std::exit(2); } }
struct Load { WeightTable wt; NativeDense dense; void* arena = nullptr; };
static bool load(Load& l, const std::string& pack, const std::vector<std::string>& shards, int rank, std::string& err) {
    NativeDense::TpGeom g; g.hk = 16; g.hv = 48; g.s = 128; g.n_head = 24; g.n_kv = 2; g.head_dim = 256;
    NativeDense::set_tp_part(rank, g);
    NativeDense::set_layer_range(0, 4);
    std::set<std::string> skip;
    if (!NativeDense::served_names(shards, true, skip, err)) return false;
    skip.insert("output.weight");       // generate.cpp: the head is served by NativeHead
    skip.insert("token_embd.weight");   // generate.cpp: a native pack keeps the embedding in host memory
    if (!NativeDense::keep_unquantized_ple_key(pack, skip, err)) return false;
    uint64_t pool = 0;
    if (!WeightTable::pool_bytes(pack, pool, err, &skip)) return false;
    if (cudaMalloc(&l.arena, pool ? pool : 256) != cudaSuccess) { err = "arena cudaMalloc"; return false; }
    if (!l.wt.load(pack, l.arena, pool ? pool : 256, err, &skip)) return false;
    if (!l.dense.load(shards, l.wt, err, true)) return false;
    return l.dense.tp_regroup_gdn(l.wt, err);
}
struct Sp { int64_t a, n; };
static std::vector<Sp> spans(const std::string& suf, int c, int64_t ne0, int64_t ne1, bool& in) {
    const int64_t hk = 16, hv = 48, S = 128, kh = 8; std::vector<Sp> v; in = false;
    auto vg = [&](int64_t base) { for (int64_t gi = 0; gi < hv / hk; ++gi) v.push_back({base + (gi * hk + c * kh) * S, kh * S}); };
    if (suf == "attn_qkv") { v.push_back({c * kh * S, kh * S}); v.push_back({hk * S + c * kh * S, kh * S}); vg(2 * hk * S); }
    else if (suf == "attn_gate") vg(0);
    else if (suf == "ssm_out") { vg(0); in = true; }
    else if (suf == "attn_q") v.push_back({c * 12 * 2 * 256, 12 * 2 * 256});
    else if (suf == "attn_k" || suf == "attn_v") v.push_back({c * 256, 256});
    else if (suf == "attn_output") { v.push_back({c * 12 * 256, 12 * 256}); in = true; }
    else if (suf == "ffn_gate_shexp" || suf == "ffn_up_shexp") v.push_back({c * (ne1 / 2), ne1 / 2});
    else if (suf == "ffn_down_shexp") { v.push_back({c * (ne0 / 2), ne0 / 2}); in = true; }
    return v;
}
static std::vector<float> mm(int ty, const void* w, const std::vector<float>& x, int n_in, int n_out, int T, cudaStream_t s) {
    float* dx; ck(cudaMalloc(&dx, x.size() * 4), "x"); ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x up");
    void* xq; ck(cudaMalloc(&xq, K::native_q8_1_bytes(n_in, T) + 64), "xq");
    K::native_quantize_q8_1(dx, xq, n_in, T, s);
    float* y; ck(cudaMalloc(&y, (size_t) T * n_out * 4), "y");
    K::native_mmvq(ty, w, xq, y, n_in, n_out, T, s); ck(cudaStreamSynchronize(s), "mmvq");
    std::vector<float> h((size_t) T * n_out); ck(cudaMemcpy(h.data(), y, h.size() * 4, cudaMemcpyDeviceToHost), "y down");
    cudaFree(dx); cudaFree(xq); cudaFree(y); return h;
}
int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) { std::printf("usage: tp_load_test <pack dir> <gguf shard>...\n"); return 2; }
    const std::string pack = argv[1]; const std::vector<std::string> shards(argv + 2, argv + argc);
    ck(cudaSetDevice(0), "device");
    Load L[3]; const int ranks[3] = {-1, 0, 1}; std::string err;
    for (int i = 0; i < 3; ++i) {
        if (!load(L[i], pack, shards, ranks[i], err)) { std::printf("load rank %d: %s\n", ranks[i], err.c_str()); return 2; }
        std::printf("load rank %2d (layers 0-3): %zu native matrices, %.2f MiB\n", ranks[i], L[i].dense.tensor_count(),
                    (double) L[i].dense.weight_bytes() / 1048576.0);
    }
    NativeDense::set_tp_part(-1, NativeDense::TpGeom{}); NativeDense::set_layer_range(-1, -1);
    cudaStream_t s; ck(cudaStreamCreate(&s), "stream");
    struct E { int layer; const char* suf; };
    const E list[] = {{0, "attn_qkv"}, {0, "attn_gate"}, {0, "ssm_out"}, {0, "ffn_gate_shexp"}, {0, "ffn_up_shexp"},
                      {0, "ffn_down_shexp"}, {3, "attn_q"}, {3, "attn_k"}, {3, "attn_v"}, {3, "attn_output"}, {3, "ffn_down_shexp"}};
    int fails = 0, checks = 0; std::mt19937 rng(7);
    for (const E& e : list) {
        const std::string name = "blk." + std::to_string(e.layer) + "." + e.suf + ".weight";
        const WeightRef* f = L[0].wt.find(name); const WeightRef* p[2] = {L[1].wt.find(name), L[2].wt.find(name)};
        if (!f || !f->native_data) { std::printf("%-26s SKIP (not served natively)\n", name.c_str()); continue; }
        if (!p[0] || !p[1] || !p[0]->native_data || !p[1]->native_data) { std::printf("%-26s FAIL share not loaded\n", name.c_str()); ++fails; continue; }
        const int64_t n_in = f->ne0, n_out = f->ne1; const int ty = f->native_type;
        bool in = false; std::vector<Sp> sp[2]; for (int c = 0; c < 2; ++c) sp[c] = spans(e.suf, c, n_in, n_out, in);
        const int64_t lim = in ? n_in : n_out; std::vector<int> cover((size_t) lim, 0); bool geom = true; int64_t keep[2] = {0, 0};
        for (int c = 0; c < 2; ++c) {
            for (const Sp& q : sp[c]) { if (q.a < 0 || q.n <= 0 || q.a + q.n > lim) { geom = false; break; } for (int64_t i = q.a; i < q.a + q.n; ++i) ++cover[(size_t) i]; keep[c] += q.n; }
            if (p[c]->native_type != ty) geom = false;
            if (in ? (p[c]->ne0 != keep[c] || p[c]->ne1 != n_out) : (p[c]->ne1 != keep[c] || p[c]->ne0 != n_in)) geom = false;
        }
        for (int64_t i = 0; i < lim && geom; ++i) if (cover[(size_t) i] != 1) geom = false;
        bool pair = true;
        if (!std::strcmp(e.suf, "attn_qkv"))
            for (int c = 0; c < 2; ++c) for (size_t k = 2; k < sp[c].size(); ++k) {
                const int64_t j0 = (sp[c][k].a - 2 * 16 * 128) / 128;
                for (int64_t j = j0; j < j0 + sp[c][k].n / 128; ++j) if ((j % 16) / 8 != c) pair = false;
            }
        if (!geom || !pair) {
            std::printf("%-26s FAIL geometry/pairing (whole %lld x %lld, share0 %lld x %lld, share1 %lld x %lld)\n", name.c_str(),
                        (long long) n_in, (long long) n_out, (long long) p[0]->ne0, (long long) p[0]->ne1, (long long) p[1]->ne0, (long long) p[1]->ne1);
            ++fails; continue;
        }
        for (int T : {1, 3}) {
            std::normal_distribution<float> nd(0.f, 1.f); std::vector<float> x((size_t) T * n_in); for (auto& v : x) v = nd(rng);
            const std::vector<float> yf = mm(ty, f->native_data, x, (int) n_in, (int) n_out, T, s);
            ++checks;
            if (!in) {
                bool same = true;
                for (int c = 0; c < 2; ++c) {
                    const int64_t nc = p[c]->ne1; const auto yc = mm(ty, p[c]->native_data, x, (int) n_in, (int) nc, T, s); int64_t k = 0;
                    for (const Sp& q : sp[c]) for (int64_t r = q.a; r < q.a + q.n; ++r, ++k)
                        for (int t = 0; t < T; ++t) if (std::memcmp(&yc[(size_t) t * nc + k], &yf[(size_t) t * n_out + r], 4)) same = false;
                }
                if (!same) ++fails;
                std::printf("%-26s type %2d %6lld x %6lld T %d | rows  %lld + %lld | shares == whole rows : %s\n", name.c_str(), ty,
                            (long long) n_in, (long long) n_out, T, (long long) keep[0], (long long) keep[1], same ? "BITWISE" : "DIFF");
            } else {
                std::vector<double> sum((size_t) T * n_out, 0.0);
                for (int c = 0; c < 2; ++c) {
                    std::vector<float> xc((size_t) T * keep[c]);
                    for (int t = 0; t < T; ++t) { int64_t k = 0; for (const Sp& q : sp[c]) for (int64_t i = q.a; i < q.a + q.n; ++i, ++k) xc[(size_t) t * keep[c] + k] = x[(size_t) t * n_in + i]; }
                    const auto yc = mm(ty, p[c]->native_data, xc, (int) keep[c], (int) n_out, T, s);
                    for (size_t i = 0; i < sum.size(); ++i) sum[i] += yc[i];
                }
                double num = 0, den = 0; bool fin = true;
                for (size_t i = 0; i < sum.size(); ++i) { const double d = (double) (float) sum[i] - yf[i]; num += d * d; den += (double) yf[i] * yf[i]; fin = fin && std::isfinite(sum[i]); }
                const double rel = std::sqrt(num / (den > 0 ? den : 1));
                if (!fin || rel > 1e-5) ++fails;
                std::printf("%-26s type %2d %6lld x %6lld T %d | inputs %lld + %lld | sum vs whole rel rms %.2e%s\n", name.c_str(), ty,
                            (long long) n_in, (long long) n_out, T, (long long) keep[0], (long long) keep[1], rel, fin ? "" : " NONFINITE");
            }
        }
    }
    {   // v100opt TP: the small GDN arena tensors of layer 0, regrouped per card, byte for byte
        const char* sm[] = {"ssm_alpha.weight", "ssm_beta.weight", "ssm_dt.bias", "ssm_a", "ssm_conv1d.weight", "ssm_norm.weight"};
        for (const char* suf : sm) {
            const std::string name = std::string("blk.0.") + suf;
            const WeightRef* f = L[0].wt.find(name); const WeightRef* p[2] = {L[1].wt.find(name), L[2].wt.find(name)};
            if (!f || !f->data || !p[0] || !p[1] || !p[0]->data || !p[1]->data) { std::printf("%-26s FAIL missing\n", name.c_str()); ++fails; continue; }
            const bool conv = !std::strcmp(suf, "ssm_conv1d.weight"), norm = !std::strcmp(suf, "ssm_norm.weight");
            const int64_t rows = f->ne1 > 1 ? f->ne1 : f->elements; const size_t rb = (size_t) (f->elements / rows) * (f->bytes / f->elements);
            std::vector<uint8_t> hf(f->bytes); ck(cudaMemcpy(hf.data(), f->data, f->bytes, cudaMemcpyDeviceToHost), "small whole");
            bool same = true; int64_t keep[2] = {0, 0}; ++checks;
            for (int c = 0; c < 2; ++c) {
                std::vector<Sp> v;
                if (norm) v.push_back({0, rows});
                else if (conv) { v.push_back({c * 8 * 128, 8 * 128}); v.push_back({16 * 128 + c * 8 * 128, 8 * 128}); for (int64_t gi = 0; gi < 3; ++gi) v.push_back({2 * 16 * 128 + (gi * 16 + c * 8) * 128, 8 * 128}); }
                else for (int64_t gi = 0; gi < 3; ++gi) v.push_back({gi * 16 + c * 8, 8});
                for (const Sp& q : v) keep[c] += q.n;
                if (p[c]->bytes != (uint64_t) keep[c] * rb) { same = false; continue; }
                std::vector<uint8_t> hc(p[c]->bytes); ck(cudaMemcpy(hc.data(), p[c]->data, p[c]->bytes, cudaMemcpyDeviceToHost), "small share");
                size_t at = 0;
                for (const Sp& q : v) { if (std::memcmp(hc.data() + at, hf.data() + (size_t) q.a * rb, (size_t) q.n * rb)) same = false; at += (size_t) q.n * rb; }
            }
            if (!same) ++fails;
            std::printf("%-26s %6lld rows x %4zu B | %lld + %lld | shares == expected rows : %s\n", name.c_str(), (long long) rows, rb,
                        (long long) keep[0], (long long) keep[1], same ? "BYTEWISE" : "DIFF");
        }
    }
    {   // v100opt: hc_bf16_view under sFNX - dequant of the sFNX layout == dequant of the Q8_0 blocks, byte for byte
        const char* hn[] = {"blk.0.hc_attn_down.weight", "blk.3.hc_ffn_up.weight"};
        for (const char* name : hn) {
            const WeightRef* w = L[0].wt.find(name);
            if (!w || !w->data || w->bytes != (uint64_t) w->elements * 2 || w->elements % 32) { std::printf("%-26s FAIL not a bf16 arena matrix\n", name); ++fails; continue; }
            const int64_t nb = w->elements / 32; uint8_t *qa = nullptr, *qb = nullptr; uint16_t *ba = nullptr, *bb = nullptr;
            ck(cudaMalloc(&qa, nb * 34), "qa"); ck(cudaMalloc(&qb, nb * 34), "qb"); ck(cudaMalloc(&ba, nb * 64), "ba"); ck(cudaMalloc(&bb, nb * 64), "bb");
            K::fused_gr_quantize_q8_0((const uint16_t*) w->data, qa, nb, s); ck(cudaStreamSynchronize(s), "quant");
            ck(cudaMemcpy(qb, qa, nb * 34, cudaMemcpyDeviceToDevice), "dup");
            if (!K::hc_sfnx_convert(qb, nb, err)) { std::printf("%-26s FAIL convert: %s\n", name, err.c_str()); ++fails; continue; }
            K::fused_gr_dequant_q8_0(qa, ba, nb, s); K::fused_gr_dequant_q8s(qb, bb, nb, s); ck(cudaStreamSynchronize(s), "dequant");
            std::vector<uint16_t> ha((size_t) nb * 32), hb((size_t) nb * 32), h0((size_t) nb * 32);
            ck(cudaMemcpy(ha.data(), ba, nb * 64, cudaMemcpyDeviceToHost), "ha"); ck(cudaMemcpy(hb.data(), bb, nb * 64, cudaMemcpyDeviceToHost), "hb");
            ck(cudaMemcpy(h0.data(), w->data, nb * 64, cudaMemcpyDeviceToHost), "h0");
            const bool same = std::memcmp(ha.data(), hb.data(), ha.size() * 2) == 0; size_t diff0 = 0;
            for (size_t i = 0; i < ha.size(); ++i) diff0 += ha[i] != h0[i];
            ++checks; if (!same) ++fails;
            std::printf("%-26s %lld x %lld | dequant sFNX == dequant Q8_0 : %s (vs original bf16: %.2f %% values differ)\n", name,
                        (long long) w->ne0, (long long) w->ne1, same ? "BYTEWISE" : "DIFF", 100.0 * diff0 / ha.size());
            cudaFree(qa); cudaFree(qb); cudaFree(ba); cudaFree(bb);
        }
    }
    {   // v100opt TP: the head's vocabulary halves on the real output.weight
        const int64_t HN = 2560, HV = 248320; strata::core::NativeHead hd[3];
        for (int i = 0; i < 3; ++i) {
            NativeDense::TpGeom g; NativeDense::set_tp_part(ranks[i], g);
            if (!hd[i].load(shards, HN, HV, err)) { std::printf("head load rank %d: %s\n", ranks[i], err.c_str()); return 2; }
            std::printf("head rank %2d: type %d, %.2f MiB, rows from %lld\n", ranks[i], hd[i].type(), (double) hd[i].weight_bytes() / 1048576.0,
                        (long long) hd[i].vocab_offset());
        }
        NativeDense::set_tp_part(-1, NativeDense::TpGeom{});
        const int ty = hd[0].type();
        bool geom = hd[1].vocab_offset() == 0 && hd[2].vocab_offset() == HV / 2 && hd[1].type() == ty && hd[2].type() == ty &&
                    hd[1].weight_bytes() * 2 == hd[0].weight_bytes() && hd[2].weight_bytes() * 2 == hd[0].weight_bytes();
        if (!geom) { std::printf("head FAIL geometry\n"); ++fails; }
        else for (int T : {1, 3}) {
            std::normal_distribution<float> nd(0.f, 1.f); std::vector<float> x((size_t) T * HN); for (auto& v : x) v = nd(rng);
            const auto yf = mm(ty, hd[0].weights(), x, (int) HN, (int) HV, T, s); bool same = true; ++checks;
            for (int c = 0; c < 2; ++c) {
                const int64_t nc = HV / 2, off = hd[1 + c].vocab_offset(); const auto yc = mm(ty, hd[1 + c].weights(), x, (int) HN, (int) nc, T, s);
                for (int t = 0; t < T; ++t) if (std::memcmp(&yc[(size_t) t * nc], &yf[(size_t) t * HV + off], (size_t) nc * 4)) same = false;
            }
            if (!same) ++fails;
            std::printf("output.weight (head)       type %2d %6lld x %6lld T %d | rows %lld + %lld | halves == whole rows : %s\n", ty,
                        (long long) HN, (long long) HV, T, (long long) (HV / 2), (long long) (HV / 2), same ? "BITWISE" : "DIFF");
        }
    }
    std::printf("tp_load_test: %d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
