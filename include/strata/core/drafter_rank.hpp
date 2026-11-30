// include/strata/core/drafter_rank.hpp - STRATA_DRAFTER_RANK=1 diagnostic (pure host math, no CUDA).
//
// At every draft the verify window rejects, measure where the token the verifier actually chose sits in the
// drafter MTP's own distribution at that position, reusing the draft-logits snapshot the graph already writes
// (top2_dev_, one row per chain output).  Nothing here recomputes the model or changes any draft/verify decision:
// with the switch off none of this runs.  The scan is O(draft_vocab) on the host and only happens per rejection.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::core {

// Bucket of the verifier token's rank inside the drafter's draft distribution at a rejected position:
// 0 absent from draft_vocab, 1 rank-1 (top), 2 rank-2, 3 rank 3-4, 4 rank 5-8, 5 rank 9-16, 6 rank 17-32, 7 rank 32+.
constexpr int kDrankBuckets = 8;
constexpr int kDrankDepth = 4;   // rejections are tracked at depths 0,1,2,3

inline int drank_bucket_of_rank(int rank) {
    if (rank <= 1) return 1;
    if (rank == 2) return 2;
    if (rank <= 4) return 3;
    if (rank <= 8) return 4;
    if (rank <= 16) return 5;
    if (rank <= 32) return 6;
    return 7;
}

// Classify `token` in one draft-logits row.  row[i] is the logit of token `vocab[i]` for a subset head
// (vocab != nullptr), or the logit of token i for a full head (vocab == nullptr).  Returns the bucket above
// (0 when the token is not in the draft vocabulary); when present, *logit = its logit and *prob its softmax
// probability.  Rank is 1 + the count of logits strictly greater than the token's own.
inline int drank_classify(const float* row, int64_t nv, int32_t token, const int32_t* vocab,
                          float* logit, float* prob) {
    int64_t idx = -1;
    if (vocab == nullptr) { idx = (token >= 0 && (int64_t) token < nv) ? (int64_t) token : -1; }
    else { for (int64_t i = 0; i < nv; ++i) if (vocab[i] == token) { idx = i; break; } }
    if (idx < 0) { if (logit) *logit = 0.0f; if (prob) *prob = 0.0f; return 0; }
    const float v = row[idx];
    float mx = v;
    for (int64_t i = 0; i < nv; ++i) if (row[i] > mx) mx = row[i];
    double sum = 0.0;
    for (int64_t i = 0; i < nv; ++i) sum += std::exp((double) (row[i] - mx));
    const float pv = sum > 0.0 ? (float) (std::exp((double) (v - mx)) / sum) : 0.0f;
    int rank = 1;
    for (int64_t i = 0; i < nv; ++i) if (row[i] > v) ++rank;
    if (logit) *logit = v;
    if (prob) *prob = pv;
    return drank_bucket_of_rank(rank);
}

// Compact per-request aggregation: rejections by depth (0..3) split into the 8 rank buckets, plus the mean
// logit / softmax probability over the rejections whose token was present in the draft vocabulary.
struct DrAgg {
    int64_t rej[kDrankDepth][kDrankBuckets] = {};
    int64_t present[kDrankDepth] = {};
    double logit_sum[kDrankDepth] = {};
    double prob_sum[kDrankDepth] = {};
    void add(int depth, int bucket, float logit, float prob) {
        if (depth < 0 || bucket < 0 || bucket >= kDrankBuckets) return;
        if (depth >= kDrankDepth) depth = kDrankDepth - 1;
        ++rej[depth][bucket];
        if (bucket > 0) { ++present[depth]; logit_sum[depth] += logit; prob_sum[depth] += prob; }
    }
};

}  // namespace strata::core
