// src/spec/suffix_drafter_test.cpp - plan v0.3 P6: suffix-lookup drafter tests and an offline simulation.
//
//   suffix_drafter_test                                              unit tests
//   suffix_drafter_test --digest   [--k K] FILE.ids ...
//   suffix_drafter_test --simulate [--k K | --ks 3,5,8,16] [--no-timing] FILE.ids ...
//
// The simulation replays text as if a model had produced it: each step drafts up to K tokens, accepts the
// prefix that matches the true next tokens, and commits that prefix plus one model token (the verify pass's
// bonus). tokens/step is the lookup drafter's ceiling speedup on that text when a K+1-token verify costs the same
// as a 1-token step. Two regimes per file:
//   continue  history = first half of the prompt; generate its second half (natural continuation)
//   copy      history = the whole prompt; generate its middle third again (output quoting input: edits)
// No model runs; this measures the drafter on text, not on the model's own outputs.
//
// WAYS - the candidates kept per trigram - is compiled in. Production keeps its default of 4; the WAYS study
// compiles THIS file three times, -DSUFFIX_DRAFTER_WAYS=4/8/16, and replays the identical corpora with the
// identical method, so the only difference between the variants is the width of the lookup. The selection rule
// (longest match wins, most recent on ties) is never changed here, and neither is DraftPolicy.
//
// Metrics per regime: tokens/step, proposals %, accepted drafts/proposal, accepted drafts/token, the
// distribution of match lengths, and per-call nanoseconds of propose() and append() at p50/p95. Timings use
// CLOCK_MONOTONIC with a measured no-op overhead subtracted, and each timed pass is preceded by an untimed
// replay of the same inputs (warmup, discarded).
//
// --digest prints FNV-1a digests of the proposed drafts, of the accepted prefixes and of the match lengths of
// every step; the WAYS=4 build must reproduce the pre-patch baseline digests exactly (non-regression anchor).
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using strata::spec::SuffixDrafter;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}

std::vector<int32_t> read_ids(const char* path) {
    std::ifstream f(path);
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    for (char& c : text) if (c == ',') c = ' ';
    std::istringstream in(text);
    std::vector<int32_t> ids;
    for (int32_t v; in >> v;) ids.push_back(v);
    return ids;
}

// ------------------------------------------------------------------ timing and digest helpers
uint64_t now_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

uint64_t pct(std::vector<uint64_t> v, double q) {
    if (v.empty()) return 0;
    const size_t idx = (size_t) (q * (double) (v.size() - 1) + 0.5);
    std::nth_element(v.begin(), v.begin() + idx, v.end());
    return v[idx];
}

// The clock itself costs nanoseconds per pair of reads; measure it once so a propose() that takes 200 ns is
// not reported as 240 ns. Samples are clamped at 0 after the subtraction.
struct Clock {
    uint64_t overhead = 0;
    Clock() {
        std::vector<uint64_t> s;
        s.reserve(20000);
        for (int i = 0; i < 20000; ++i) { const uint64_t a = now_ns(); const uint64_t b = now_ns(); s.push_back(b - a); }
        overhead = pct(s, 0.5);
    }
};

constexpr uint64_t FNV_OFFSET = 0xcbf29ce484222325ull, FNV_PRIME = 0x100000001b3ull;
uint64_t fnv(uint64_t h, uint64_t v) { h ^= v; return h * FNV_PRIME; }

struct Sim {
    long steps = 0, tokens = 0, proposals = 0, accepted = 0;
    long m_none = 0, m3 = 0, m4 = 0, m5_8 = 0, m9_16 = 0, m17_31 = 0, m32 = 0;
    int max_match = 0;
    std::vector<uint64_t> ns_propose, ns_append;
    std::vector<uint32_t> append_tokens;
    uint64_t digest_draft = FNV_OFFSET, digest_acc = FNV_OFFSET, digest_match = FNV_OFFSET;
};

// One replay. `timed` only adds clock reads and bookkeeping: the drafter's decisions are identical either way.
Sim simulate(const std::vector<int32_t>& history, const std::vector<int32_t>& target, int K, bool timed,
             const Clock& clk, double* ms_out = nullptr) {
    if (timed) {                                   // warmup: an untimed replay of the same inputs, discarded
        SuffixDrafter w(3, 32, history.size() + target.size() + 16);
        w.append(history.data(), history.size());
        std::vector<int32_t> wd(K);
        size_t wi = 0;
        while (wi < target.size()) {
            const int wn = w.propose(K, wd.data());
            int wa = 0;
            while (wa < wn && wi + wa < target.size() && wd[wa] == target[wi + wa]) ++wa;
            const size_t wc = std::min(target.size() - wi, (size_t) wa + 1);
            w.append(&target[wi], wc);
            wi += wc;
        }
    }
    const uint64_t wall0 = now_ns();
    SuffixDrafter d(3, 32, history.size() + target.size() + 16);
    d.append(history.data(), history.size());
    Sim s;
    std::vector<int32_t> draft(K);
    size_t i = 0;
    while (i < target.size()) {
        const uint64_t t0 = timed ? now_ns() : 0;
        const int n = d.propose(K, draft.data());
        const uint64_t t1 = timed ? now_ns() : 0;
        for (int j = 0; j < n; ++j) s.digest_draft = fnv(s.digest_draft, (uint64_t) draft[j] + 1);
        s.digest_draft = fnv(s.digest_draft, (uint64_t) n);              // the sequence boundary is part of the draft
        const int lm = d.last_match();
        s.digest_match = fnv(s.digest_match, (uint64_t) lm);
        if (n == 0) ++s.m_none;
        else if (lm == 3) ++s.m3;
        else if (lm == 4) ++s.m4;
        else if (lm <= 8) ++s.m5_8;
        else if (lm <= 16) ++s.m9_16;
        else if (lm <= 31) ++s.m17_31;
        else ++s.m32;                                                     // capped at max_match = 32
        if (lm > s.max_match) s.max_match = lm;
        int a = 0;
        while (a < n && i + a < target.size() && draft[a] == target[i + a]) ++a;
        if (n > 0) { ++s.proposals; s.accepted += a; }
        for (int j = 0; j < a; ++j) s.digest_acc = fnv(s.digest_acc, (uint64_t) draft[j] + 1);
        const size_t commit = std::min(target.size() - i, (size_t) a + 1);
        const uint64_t t2 = timed ? now_ns() : 0;
        d.append(&target[i], commit);
        const uint64_t t3 = timed ? now_ns() : 0;
        if (timed) {
            const uint64_t po = clk.overhead > (t1 - t0) ? (t1 - t0) : (t1 - t0) - clk.overhead;
            const uint64_t ao = clk.overhead > (t3 - t2) ? (t3 - t2) : (t3 - t2) - clk.overhead;
            s.ns_propose.push_back(po);
            s.ns_append.push_back(ao);
            s.append_tokens.push_back((uint32_t) commit);
        }
        i += commit;
        s.tokens += (long) commit;
        ++s.steps;
    }
    if (ms_out) *ms_out = (double) (now_ns() - wall0) / 1e6;
    return s;
}

void report(const char* name, const char* regime, int K, const Sim& s, double ms) {
    long app_tok = 0;
    for (uint32_t t : s.append_tokens) app_tok += t;
    std::printf("  K=%2d %-8s tok/step=%7.3f proposals=%6.1f%% acc/prop=%6.2f acc/tok=%6.3f "
                "steps=%ld tokens=%ld dur=%7.1f ms\n",
                K, regime, s.steps ? (double) s.tokens / s.steps : 0.0,
                s.steps ? 100.0 * s.proposals / s.steps : 0.0,
                s.proposals ? (double) s.accepted / s.proposals : 0.0,
                s.tokens ? (double) s.accepted / s.tokens : 0.0, s.steps, s.tokens, ms);
    std::printf("       match len: 3=%ld 4=%ld 5-8=%ld 9-16=%ld 17-31=%ld 32=%ld none=%ld max=%d\n",
                s.m3, s.m4, s.m5_8, s.m9_16, s.m17_31, s.m32, s.m_none, s.max_match);
    if (!s.ns_propose.empty()) {
        uint64_t tot_append = 0;
        for (uint64_t v : s.ns_append) tot_append += v;
        std::printf("       ns/propose p50=%6llu p95=%6llu   ns/append p50=%6llu p95=%6llu   ns/append per token=%7.1f\n",
                    (unsigned long long) pct(s.ns_propose, 0.50), (unsigned long long) pct(s.ns_propose, 0.95),
                    (unsigned long long) pct(s.ns_append, 0.50), (unsigned long long) pct(s.ns_append, 0.95),
                    app_tok ? (double) tot_append / app_tok : 0.0);
    }
}

// ------------------------------------------------------------------ unit tests (reference drafts for WAYS=4)
void unit_tests() {
    {   // a repeated passage is proposed verbatim
        SuffixDrafter d;
        const std::vector<int32_t> doc = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        d.append(doc.data(), doc.size());
        const int32_t again[] = {10, 11, 12};
        d.append(again, 3);
        int32_t out[8];
        const int n = d.propose(5, out);
        check(n == 5 && out[0] == 13 && out[4] == 17, "repeat proposes the continuation");
        check(d.last_match() == 3, "match length is the shared suffix");
    }
    {   // no earlier occurrence: nothing proposed
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 4, 5, 6, 7};
        d.append(doc.data(), doc.size());
        int32_t out[4];
        check(d.propose(4, out) == 0, "no match proposes nothing");
    }
    {   // two occurrences of the trigram: the longer match wins even though it is older
        SuffixDrafter d;
        const std::vector<int32_t> doc = {7, 8, 1, 2, 3, 100, 101, 9, 1, 2, 3, 200, 201, 50, 7, 8, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[2];
        const int n = d.propose(2, out);
        check(n == 2 && out[0] == 100 && out[1] == 101, "longest match preferred over most recent");
        check(d.last_match() == 5, "longest match length 5");
    }
    {   // a match shorter than min_match is ignored (only a bigram in common)
        SuffixDrafter d(4);
        const std::vector<int32_t> doc = {1, 2, 3, 9, 5, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[2];
        check(d.propose(2, out) == 0, "min_match respected");
    }
    {   // periodic text: the continuation may run into the current suffix
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 1, 2, 3, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[6];
        const int n = d.propose(6, out);
        check(n >= 3 && out[0] == 1 && out[1] == 2 && out[2] == 3, "periodic continuation");
    }
    {   // bounded memory: appending beyond the nominal capacity does not crash and still works
        SuffixDrafter d(3, 32, 1024);
        std::vector<int32_t> doc;
        for (int i = 0; i < 5000; ++i) doc.push_back(i % 997);
        d.append(doc.data(), doc.size());
        int32_t out[4];
        check(d.propose(4, out) > 0, "propose after overflow of nominal capacity");
    }
    {
        // --lookup-chain: the match continues from the drafts appended to the history, which stays unchanged
        SuffixDrafter d(3, 32, 256);
        const int32_t hist[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 51, 52, 1, 2};
        d.append(hist, sizeof(hist) / sizeof(hist[0]));
        const int32_t drafts[] = {3, 4};
        int32_t out[8] = {};
        const int k = d.propose_after(drafts, 2, 3, out);
        check(k == 3 && out[0] == 5 && out[1] == 6 && out[2] == 7, "propose_after continues after the drafts");
        check(d.last_match() >= 4, "propose_after match length counts the drafts");
        check(d.size() == sizeof(hist) / sizeof(hist[0]), "propose_after leaves the history unchanged");
        const int32_t miss[] = {99, 98, 97};
        check(d.propose_after(miss, 3, 3, out) == 0, "propose_after without a match proposes nothing");
        // the plain proposal is unaffected: the history's own suffix (52, 1, 2) has no earlier occurrence
        check(d.propose(3, out) == 0, "propose after propose_after");
        check(d.propose_after(nullptr, 0, 3, out) == d.propose(3, out), "propose_after with no drafts == propose");
    }
    {   // the candidate window IS WAYS: six occurrences of one trigram, and only the OLDEST has the longer
        // backward match. WAYS keeps the most recent WAYS end positions, so at WAYS=4 the long match is out of
        // the window and the draft comes from the most recent occurrence; at WAYS>=8 the long match wins.
        SuffixDrafter d(3, 32, 1024);
        const std::vector<int32_t> doc = {
            100, 10, 11, 12, 201,     // occurrence 1: preceded by 100, which is also the final prefix
            110, 10, 11, 12, 202,     // 2
            120, 10, 11, 12, 203,     // 3
            130, 10, 11, 12, 204,     // 4
            140, 10, 11, 12, 205,     // 5
            150, 10, 11, 12, 206,     // 6: the most recent occurrence
            100, 10, 11, 12,          // the current suffix (10, 11, 12) preceded by 100
        };
        d.append(doc.data(), doc.size());
        int32_t out[4] = {};
        const int n = d.propose(2, out);
        check(n == 2, "candidate-window case proposes two tokens");
        if (SuffixDrafter::WAYS == 4) {
            check(out[0] == 206 && d.last_match() == 3, "WAYS=4 sees only the 4 most recent candidates");
        } else {
            check(out[0] == 201 && d.last_match() == 4, "WAYS>4 finds the older longer match");
        }
    }
    std::printf("suffix_drafter unit tests (WAYS=%d): %s\n", SuffixDrafter::WAYS, g_fail ? "FAILED" : "OK");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--digest") == 0) {
        int K = 8, first = 2;
        if (argc > 3 && std::strcmp(argv[2], "--k") == 0) { K = std::atoi(argv[3]); first = 4; }
        const Clock clk;
        for (int f = first; f < argc; ++f) {
            const std::vector<int32_t> ids = read_ids(argv[f]);
            if (ids.size() < 64) continue;
            const size_t half = ids.size() / 2;
            const Sim c = simulate({ids.begin(), ids.begin() + half}, {ids.begin() + half, ids.end()}, K, false, clk);
            const size_t a = ids.size() / 3, b = 2 * ids.size() / 3;
            const Sim p = simulate(ids, {ids.begin() + a, ids.begin() + b}, K, false, clk);
            const char* name = std::strrchr(argv[f], '/') ? std::strrchr(argv[f], '/') + 1 : argv[f];
            std::printf("DIGEST WAYS=%d %s K=%d continue draft=%016llx acc=%016llx match=%016llx copy draft=%016llx acc=%016llx match=%016llx\n",
                        SuffixDrafter::WAYS, name, K,
                        (unsigned long long) c.digest_draft, (unsigned long long) c.digest_acc, (unsigned long long) c.digest_match,
                        (unsigned long long) p.digest_draft, (unsigned long long) p.digest_acc, (unsigned long long) p.digest_match);
        }
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--simulate") == 0) {
        int K = 8, first = 2;
        bool timing = true;
        std::vector<int> ks;
        for (int i = 2; i < argc; ++i) {
            if (!std::strcmp(argv[i], "--k") && i + 1 < argc) { ks.push_back(std::atoi(argv[++i])); first = i + 1; }
            else if (!std::strcmp(argv[i], "--ks") && i + 1 < argc) {
                std::istringstream in(argv[++i]);
                for (std::string part; std::getline(in, part, ',');) ks.push_back(std::atoi(part.c_str()));
                first = i + 1;
            } else if (!std::strcmp(argv[i], "--no-timing")) { timing = false; first = i + 1; }
        }
        if (ks.empty()) ks.push_back(K);
        const Clock clk;
        std::printf("suffix_drafter simulate: WAYS=%d clock-overhead=%llu ns/sample warmup=1 untimed replay discarded\n",
                    SuffixDrafter::WAYS, (unsigned long long) clk.overhead);
        for (int f = first; f < argc; ++f) {
            const std::vector<int32_t> ids = read_ids(argv[f]);
            if (ids.size() < 64) continue;
            const char* name = std::strrchr(argv[f], '/') ? std::strrchr(argv[f], '/') + 1 : argv[f];
            std::printf("FILE %s tokens=%zu\n", name, ids.size());
            for (int k : ks) {
                const size_t half = ids.size() / 2;
                double ms_c = 0, ms_p = 0;
                const Sim c = simulate({ids.begin(), ids.begin() + half}, {ids.begin() + half, ids.end()}, k, timing, clk, &ms_c);
                const size_t a = ids.size() / 3, b = 2 * ids.size() / 3;
                const Sim p = simulate(ids, {ids.begin() + a, ids.begin() + b}, k, timing, clk, &ms_p);
                report(name, "continue", k, c, ms_c);
                report(name, "copy", k, p, ms_p);
            }
        }
        return 0;
    }
    unit_tests();
    return g_fail ? 1 : 0;
}
