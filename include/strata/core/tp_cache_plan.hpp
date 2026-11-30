#ifndef STRATA_CORE_TP_CACHE_PLAN_HPP
#define STRATA_CORE_TP_CACHE_PLAN_HPP
// ================= v100opt tparena: the TP real tier's auto-dimensioning (pure CPU math) =================
// Header-only and CUDA-free on purpose: prof/tparena_sizing_test.cpp compiles and checks THIS file with no
// GPU, and the engine calls the same functions (src/program/generate.cpp, the TP real tier).
//
// What it replaces: the tier used ONE uniform stride - the card's largest half blob - for every slot, so the
// slots of the smaller layers carried dead bytes and the residency a card could afford was decided by its
// BIGGEST layer. A native pack's half blobs differ per layer (lay.fmt[l].bytes >> 1). The sized plan below
// keeps the per-layer quota the cache already enforces (ExpertCache::layer_slot_range: layer l owns
// [l*q, (l+1)*q)) and sizes each of the q slots with ITS OWN layer's half blob - the shape open_sized was
// built for and the shape the production --expert-cache auto path uses (its per-layer list is quota copies
// of each layer's blob, src/program/generate.cpp R4.2g block).
#include <cstdint>
#include <string>
#include <vector>

namespace strata {
namespace core {

// A slot's arena bytes: the blob plus the guard, 256-byte aligned - ExpertCache::slot_stride's exact
// formula, kept here so the plan and the cache layout cannot drift apart.
inline int64_t tp_slot_stride(int64_t blob_bytes, int64_t guard = 0) {
    return (blob_bytes + guard + 255) / 256 * 256;
}

struct TpCachePlan {
    bool sized = false;              // false: uniform slots of max_stride (the pre-tparena shape)
    int64_t quota = 0;               // slots per layer (equal: what layer_slot_range enforces)
    int64_t slots = 0;               // quota * n_layers
    int64_t bytes = 0;               // arena bytes the plan asks the card for
    int64_t max_stride = 0;          // the largest slot stride (the uniform report / fallback)
    std::vector<int64_t> slot_bytes; // sized only: [slots], layer order, quota copies of each layer's blob
};

// The tier's budget from what the card had free at the tier's OWN allocation point:
//   budget = free - reserve - margin
// `reserve`: the tier's headroom for what comes AFTER it (the sessions' KV, the captured window graphs,
// the MTP draft head); `margin`: the auto path's extra floor for state the measurement cannot see yet.
// An explicit slot count bypasses this (the caller rounds it to the per-layer quota itself).
inline int64_t tp_budget(int64_t free_bytes, int64_t reserve_bytes, int64_t margin_bytes) {
    const int64_t b = free_bytes - reserve_bytes - margin_bytes;
    return b > 0 ? b : 0;
}

// The sized plan: the largest per-layer quota q with sum_l q * tp_slot_stride(half[l]) <= budget.
// Floor 1 per layer (a layer with no resident expert is a whole-layer CPU miss - the tier refuses that),
// cap n_expert (a layer never holds more experts than it has).
inline bool tp_plan_per_layer(int64_t n_layers, const std::vector<int64_t>& half_bytes, int64_t n_expert,
                              int64_t guard, int64_t budget, TpCachePlan& out, std::string& err) {
    err.clear();
    if (n_layers <= 0 || (int64_t) half_bytes.size() != n_layers || n_expert <= 0 || budget <= 0) {
        err = "tp cache plan: nothing to plan (bad dimensions or an empty budget)";
        return false;
    }
    int64_t cost_per_quota = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if (half_bytes[(size_t) l] <= 0) { err = "tp cache plan: a layer's half blob is not positive"; return false; }
        cost_per_quota += tp_slot_stride(half_bytes[(size_t) l], guard);
    }
    int64_t q = budget / cost_per_quota;
    if (q > n_expert) q = n_expert;
    if (q <= 0) { err = "tp cache plan: the budget holds no expert of every layer"; return false; }
    out.sized = true; out.quota = q; out.slots = q * n_layers; out.bytes = 0; out.max_stride = 0;
    out.slot_bytes.clear(); out.slot_bytes.reserve((size_t) out.slots);
    for (int64_t l = 0; l < n_layers; ++l) {
        const int64_t st = tp_slot_stride(half_bytes[(size_t) l], guard);
        if (st > out.max_stride) out.max_stride = st;
        out.bytes += q * st;
        for (int64_t s = 0; s < q; ++s) out.slot_bytes.push_back(half_bytes[(size_t) l]);
    }
    return true;
}

// The uniform plan: n_slots rounded DOWN to the per-layer quota (rule 4 needs both cards to agree, and
// layer_slot_range divides the arena equally), every slot the largest stride - the pre-tparena shape, kept
// for an explicit STRATA_TP_REAL_SLOTS and for the sized-off fallback.
inline bool tp_plan_uniform(int64_t n_layers, int64_t n_expert, int64_t max_half_bytes, int64_t n_slots,
                            TpCachePlan& out, std::string& err) {
    err.clear();
    if (n_layers <= 0 || n_expert <= 0 || max_half_bytes <= 0 || n_slots <= 0) {
        err = "tp cache plan: nothing to plan (bad dimensions or an empty slot count)";
        return false;
    }
    int64_t q = n_slots / n_layers;
    if (q > n_expert) q = n_expert;
    if (q <= 0) { err = "tp cache plan: fewer slots than layers"; return false; }
    out.sized = false; out.quota = q; out.slots = q * n_layers; out.max_stride = tp_slot_stride(max_half_bytes);
    out.bytes = out.slots * out.max_stride; out.slot_bytes.clear();
    return true;
}

}  // namespace core
}  // namespace strata
#endif
