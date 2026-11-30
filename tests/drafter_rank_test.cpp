// tests/drafter_rank_test.cpp - STRATA_DRAFTER_RANK: pure host math of the drafter-rank diagnostic.
// No CUDA, no model: classifies a verifier token against a draft-logits row and buckets its rank.
#include "strata/core/drafter_rank.hpp"

#include <cstdio>
#include <vector>

using namespace strata::core;

static int failures = 0;
static void ck(const char* what, bool ok) {
    if (!ok) { ++failures; std::printf("FAIL %s\n", what); } else { std::printf("ok   %s\n", what); }
}

int main() {
    // bucket boundaries
    ck("rank1->bucket1", drank_bucket_of_rank(1) == 1);
    ck("rank2->bucket2", drank_bucket_of_rank(2) == 2);
    ck("rank3->bucket3", drank_bucket_of_rank(3) == 3);
    ck("rank4->bucket3", drank_bucket_of_rank(4) == 3);
    ck("rank5->bucket4", drank_bucket_of_rank(5) == 4);
    ck("rank8->bucket4", drank_bucket_of_rank(8) == 4);
    ck("rank9->bucket5", drank_bucket_of_rank(9) == 5);
    ck("rank16->bucket5", drank_bucket_of_rank(16) == 5);
    ck("rank17->bucket6", drank_bucket_of_rank(17) == 6);
    ck("rank32->bucket6", drank_bucket_of_rank(32) == 6);
    ck("rank33->bucket7", drank_bucket_of_rank(33) == 7);

    // full head (vocab == nullptr): token id == row index
    // row: token 4 is the max (rank1); token 0 rank2; token 2 rank3
    std::vector<float> row = {0.5f, -2.0f, 0.2f, -1.0f, 3.0f};
    float lg = 0.0f, pr = 0.0f;
    int b = drank_classify(row.data(), (int64_t) row.size(), 4, nullptr, &lg, &pr);
    ck("full head top token -> bucket1", b == 1);
    ck("top token logit is 3.0", std::abs((double) (lg - 3.0f)) < 1e-6);
    ck("top token prob > others", pr > 0.5f);
    b = drank_classify(row.data(), (int64_t) row.size(), 0, nullptr, &lg, &pr);
    ck("full head second token -> bucket2", b == 2);
    b = drank_classify(row.data(), (int64_t) row.size(), 2, nullptr, &lg, &pr);
    ck("full head third token -> bucket3", b == 3);

    // softmax probabilities sum to 1
    double sum = 0.0;
    for (int t = 0; t < (int) row.size(); ++t) { drank_classify(row.data(), row.size(), t, nullptr, &lg, &pr); sum += pr; }
    ck("softmax sums to 1", std::abs(sum - 1.0) < 1e-5);

    // absent token (out of range) for a full head -> bucket0
    b = drank_classify(row.data(), (int64_t) row.size(), 99, nullptr, &lg, &pr);
    ck("absent (out of range) -> bucket0", b == 0);
    ck("absent prob is 0", std::abs((double) pr) < 1e-9);

    // subset head: vocab maps row index -> token id (10, 20, 30); token 40 is absent
    std::vector<int32_t> vocab = {10, 20, 30};
    std::vector<float> sub = {1.0f, 5.0f, 2.0f};   // token 20 is top, token 30 rank2, token 10 rank3
    b = drank_classify(sub.data(), (int64_t) sub.size(), 20, vocab.data(), &lg, &pr);
    ck("subset top token -> bucket1", b == 1 && std::abs((double)(lg-5.0f)) < 1e-6);
    b = drank_classify(sub.data(), (int64_t) sub.size(), 30, vocab.data(), &lg, &pr);
    ck("subset second token -> bucket2", b == 2);
    b = drank_classify(sub.data(), (int64_t) sub.size(), 10, vocab.data(), &lg, &pr);
    ck("subset third token -> bucket3", b == 3);
    b = drank_classify(sub.data(), (int64_t) sub.size(), 40, vocab.data(), &lg, &pr);
    ck("subset absent token -> bucket0", b == 0);

    // deep rank: 64 tokens, target has the lowest logit -> rank 64 -> bucket7
    std::vector<float> wide(64, 1.0f);
    for (int i = 0; i < 64; ++i) wide[i] = (float) i;
    b = drank_classify(wide.data(), 64, 0, nullptr, &lg, &pr);
    ck("lowest of 64 -> bucket7 (rank 64)", b == 7);
    // target just above 32nd best (32 tokens strictly greater) -> bucket6
    // token index 31 has 32 strictly-greater tokens (indices 32..63) -> rank 33 -> bucket7; pick index 32 (31 greater) -> rank32 bucket6
    b = drank_classify(wide.data(), 64, 32, nullptr, &lg, &pr);
    ck("rank32 boundary -> bucket6", b == 6);

    // DrAgg accumulation across depths
    DrAgg agg;
    agg.add(0, 1, 2.0f, 0.5f);
    agg.add(0, 0, 0.0f, 0.0f);   // absent: counts in bucket0, not 'present'
    agg.add(1, 4, 1.0f, 0.1f);
    agg.add(1, 4, 3.0f, 0.3f);
    ck("agg depth0 present==1", agg.present[0] == 1);
    ck("agg depth0 absent==1", agg.rej[0][0] == 1);
    ck("agg depth1 present==2", agg.present[1] == 2);
    ck("agg depth1 bucket4==2", agg.rej[1][4] == 2);
    ck("agg depth1 mean logit==2.0", std::abs(agg.logit_sum[1] / agg.present[1] - 2.0) < 1e-9);

    // out-of-range depth clamps to last tracked depth, out-of-range bucket ignored
    agg.add(9, 1, 1.0f, 1.0f);   // depth clamps to 3
    agg.add(0, 99, 1.0f, 1.0f);  // bad bucket ignored entirely
    ck("depth clamp", agg.present[3] == 1);
    ck("bad bucket ignored (depth0 present unchanged)", agg.present[0] == 1);

    if (failures == 0) { std::printf("DRAFTER_RANK_TEST_DONE 0 failures\n"); return 0; }
    std::printf("DRAFTER_RANK_TEST_FAILED %d failures\n", failures);
    return 1;
}
