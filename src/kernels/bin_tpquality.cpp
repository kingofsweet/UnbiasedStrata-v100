// v100opt bin-tpquality: CPU-only (NO CUDA, NO GPU) quality analyzer for the teacher-forced TP validation.
// Reads the binary logits sidecar written by the engine (src/core/verify.cpp, STRATA_TPDUMP_LOGITS_BIN; record
// header 'TQLB': pos0, rank, tok, layer, grp, vocab_offset, nval, then nval floats) for the whole-model reference
// arm (--tp-serve-ref, rank -1, whole vocabulary) and the two-card TP arm (--tp-serve, ranks 0/1, complementary
// half vocabularies). One serve stdin run dumps SEVERAL prompts into one sidecar, so records are grouped into
// requests by the position reset (a group starts at pos0=0; a group's pos0 is non-decreasing), and R group k is
// paired with EQ group k - the same prompt list drives both arms in the same order.
//
// Per position (pos0, tok) - the tok-th row of the window captured at pos0 - each arm's records are stitched into
// one full-vocabulary logit vector, then, with log-softmax (max shift, long double accumulation):
//
//   KL(R || TP) = sum_v p_R * (log p_R - log p_TP),   0 * log(anything) := 0,  p_R = softmax of the reference row
//
// the reference FIRST: the probability mass is the reference's, so an unseen-in-TP bin contributes p_R * (+inf)
// only if its log p_TP were non-finite - impossible for finite logits - while a bin unseen in R contributes 0.
// Validity: a position counts ONLY when both arms cover the same full span with finite values and no bin is
// covered twice (a TP gap - a vocabulary range neither rank holds - invalidates the position and is counted).
//
// Reported per request and in aggregate: positions compared, top-1 agreement, KL mean/median/p95/max, and the
// FIRST top-1 divergence (position, the two argmaxes, that position's KL).
//
// Usage: bin-tpquality [R.sidecar] [EQ.sidecar] [--limit N] [--show-first N] [--csv out.csv]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <vector>

struct BinRec {
    int64_t pos0; int rank; int tok; int32_t voff; uint32_t nval;
    uint64_t off;                 // byte offset of this record's header inside the file it was read from
    std::string file;             // that file (so a fault can be located, not only noticed)
    std::vector<float> v;
};

static std::string sidecar_err(const char* what, const char* path, uint64_t off) {
    char b[320]; std::snprintf(b, sizeof b, "%s at byte offset %llu of %s", what, (unsigned long long) off, path);
    return std::string(b);
}

// Read ONE per-rank sidecar file. expect_rank >= 0 => every record must carry that rank: a file named as rank 1's
// that holds rank 0 records (or the interleaved-dump signature: a rank field read out of the wrong place) is
// rejected. expect_rank < 0 accepts any rank, which is what the single-card reference dumps. Every format error
// names the file and the byte offset of the record it tripped on.
static bool read_sidecar(const char* path, int expect_rank, std::vector<BinRec>& out, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = std::string("cannot open ") + path; return false; }
    uint64_t off = 0;
    while (in.peek() != EOF) {
        const uint64_t rec_off = off;
        uint32_t magic = 0, hdr = 0; int64_t pos0 = 0;
        int32_t rank = 0, tok = 0, layer = 0, grp = 0, voff = 0; uint32_t nval = 0;
        if (!in.read((char*) &magic, 4)) break;
        off += 4;
        if (magic != 0x424C5154u) { err = sidecar_err("bad magic (not a TQLB record)", path, rec_off); return false; }
        if (!in.read((char*) &hdr, 4)) { err = sidecar_err("truncated header", path, rec_off); return false; }
        off += 4;
        if (hdr != 40) { err = sidecar_err("header size != 40", path, rec_off); return false; }
        if (!in.read((char*) &pos0, 8)) { err = sidecar_err("truncated pos0", path, rec_off); return false; }
        off += 8;
        if (!in.read((char*) &rank, 4) || !in.read((char*) &tok, 4) || !in.read((char*) &layer, 4) ||
            !in.read((char*) &grp, 4) || !in.read((char*) &voff, 4) || !in.read((char*) &nval, 4)) { err = sidecar_err("truncated record", path, rec_off); return false; }
        off += 24;
        (void) layer; (void) grp;
        if (expect_rank >= 0 && rank != expect_rank) {
            char w[224]; std::snprintf(w, sizeof w, "rank field mismatch: record carries rank %d voff %d nval %u, but this is the rank %d sidecar", rank, voff, nval, expect_rank);
            err = sidecar_err(w, path, rec_off); return false;
        }
        BinRec r; r.pos0 = pos0; r.rank = rank; r.tok = tok; r.voff = voff; r.nval = nval;
        r.off = rec_off; r.file = path;
        r.v.resize(nval);
        if (nval && !in.read((char*) r.v.data(), (std::streamsize) nval * 4)) { err = sidecar_err("truncated row", path, rec_off); return false; }
        off += (uint64_t) nval * 4;
        out.push_back(std::move(r));
    }
    return true;
}

// Split a sidecar stream into requests: a group ends when a record's pos0 drops below the group's maximum.
static std::vector<std::vector<BinRec>> group_requests(const std::vector<BinRec>& recs) {
    std::vector<std::vector<BinRec>> g;
    int64_t runmax = -1;
    for (const BinRec& r : recs) {
        if (g.empty() || r.pos0 < runmax) { g.emplace_back(); runmax = -1; }
        g.back().push_back(r);
        if (r.pos0 > runmax) runmax = r.pos0;
    }
    return g;
}

static bool file_exists(const std::string& p) { std::ifstream t(p); return (bool) t; }

// Resolve one arm's sidecar file(s) and the rank each file must carry. The engine writes one file per rank
// (src/core/verify.cpp, tpdump_bin_path): the requested path either contains '%r' (replaced by the rank number) or,
// in TP, gets '.rank0'/'.rank1' appended; a single-card reference keeps its requested path unchanged.
static std::vector<std::pair<std::string,int>> resolve_arm(const std::string& base) {
    std::vector<std::pair<std::string,int>> v;
    const std::string m = "%r";
    if (base.find(m) != std::string::npos) {
        std::string p0 = base, p1 = base;
        const size_t k0 = p0.find(m); p0.replace(k0, m.size(), "0");
        const size_t k1 = p1.find(m); p1.replace(k1, m.size(), "1");
        const bool e0 = file_exists(p0), e1 = file_exists(p1);
        if (e1) { if (e0) v.push_back({p0, 0}); v.push_back({p1, 1}); return v; }
        v.push_back({p0, -1});                    // only one file present: a single-card dump, accept its rank
        return v;
    }
    const std::string r0 = base + ".rank0", r1 = base + ".rank1";
    if (file_exists(r0) || file_exists(r1)) {
        if (file_exists(r0)) v.push_back({r0, 0});
        if (file_exists(r1)) v.push_back({r1, 1});
        return v;
    }
    v.push_back({base, -1});                      // legacy single-file dump, or a missing file (the read reports it)
    return v;
}

// Merge an arm's per-rank streams into one list of request groups. Every rank file is grouped on its own - its
// records are strictly that rank's and in time order - and group k of each file is the same prompt, so the groups
// are merged pairwise. Concatenating the raw streams would invent request boundaries, because one rank's stream
// ends while the other's is still growing.
static std::vector<std::vector<BinRec>> merge_rank_streams(const std::vector<std::vector<BinRec>>& streams, std::string& warn) {
    std::vector<std::vector<std::vector<BinRec>>> per;
    for (const auto& s : streams) per.push_back(group_requests(s));
    size_t nreq = 0; for (const auto& g : per) if (g.size() > nreq) nreq = g.size();
    for (const auto& g : per) {
        if (g.size() != nreq) {
            char b[160]; std::snprintf(b, sizeof b, "rank streams hold a different number of request groups (%zu vs %zu) - pairing %zu of them", g.size(), nreq, nreq);
            warn = b; break;
        }
    }
    std::vector<std::vector<BinRec>> out(nreq);
    for (size_t q = 0; q < nreq; ++q) for (const auto& g : per) if (q < g.size()) for (const BinRec& r : g[q]) out[q].push_back(r);
    return out;
}

// Report the vocabulary range each rank of an arm claims and name two ranks whose claimed ranges overlap - the
// leftover signature of the interleaved dump (e.g. rank 1 showing voff 0) or of a rank that lost its offset.
static int cover_summary(const char* label, const std::vector<std::vector<BinRec>>& streams) {
    std::map<int, std::pair<int64_t,int64_t>> rng;
    for (const auto& s : streams) for (const BinRec& r : s) {
        const int64_t a = r.voff, b = (int64_t) r.voff + (int64_t) r.nval;
        auto it = rng.find(r.rank);
        if (it == rng.end()) rng.insert({r.rank, {a, b}});
        else { if (a < it->second.first) it->second.first = a; if (b > it->second.second) it->second.second = b; }
    }
    std::vector<std::pair<int, std::pair<int64_t,int64_t>>> rv(rng.begin(), rng.end());
    std::printf("%s coverage:", label);
    for (const auto& kv : rv) std::printf(" rank %d [%lld,%lld)", kv.first, (long long) kv.second.first, (long long) kv.second.second);
    std::printf("\n");
    int faults = 0;
    // Two or more rank files must TILE the vocabulary: a bin that no rank of this arm claims is missing
    // coverage (a rank that lost its vocab_offset, or a rank whose half was never written) - rejected too.
    if (rv.size() >= 2) {
        std::sort(rv.begin(), rv.end(), [](const std::pair<int,std::pair<int64_t,int64_t>>& a, const std::pair<int,std::pair<int64_t,int64_t>>& b) { return a.second.first < b.second.first; });
        int64_t reach = rv[0].second.first;
        for (const auto& kv : rv) {
            if (kv.second.first > reach) {
                ++faults;
                std::printf("%s FAULT: bins [%lld,%lld) claimed by NO rank of this arm - rank %d starts at %lld\n",
                            label, (long long) reach, (long long) kv.second.first, kv.first, (long long) kv.second.first);
            }
            if (kv.second.second > reach) reach = kv.second.second;
        }
    }
    for (size_t i = 0; i < rv.size(); ++i) for (size_t j = i + 1; j < rv.size(); ++j) {
        const int64_t a0 = rv[i].second.first, a1 = rv[i].second.second, b0 = rv[j].second.first, b1 = rv[j].second.second;
        if (a0 < b1 && b0 < a1) {
            ++faults;
            std::printf("%s FAULT: rank %d [%lld,%lld) and rank %d [%lld,%lld) claim OVERLAPPING vocabulary - the rank files are not complementary halves\n",
                        label, rv[i].first, (long long) a0, (long long) a1, rv[j].first, (long long) b0, (long long) b1);
        }
    }
    return faults;
}

// Stitch one arm's records at one (pos0, tok) into a full-vocab vector. false => invalid position
// (a bin covered twice, a bin covered by nobody, an out-of-vocab range, or a non-finite source value).
static bool stitch(const std::vector<BinRec>& recs, int64_t pos0, int tok, int64_t vocab,
                   std::vector<double>& full, std::vector<char>& seen, std::string& fault) {
    full.assign((size_t) vocab, 0.0);
    seen.assign((size_t) vocab, 0);
    fault.clear();
    bool any = false;
    char b[420];
    for (const BinRec& r : recs) {
        if (r.pos0 != pos0 || r.tok != tok) continue;
        if (r.voff < 0 || (int64_t) r.voff + (int64_t) r.nval > vocab) {
            std::snprintf(b, sizeof b, "pos0=%lld tok=%d: record rank %d voff %d nval %u at byte %llu of %s lies outside [0,%lld)",
                          (long long) pos0, tok, r.rank, r.voff, r.nval, (unsigned long long) r.off, r.file.c_str(), (long long) vocab);
            fault = b; return false;
        }
        any = true;
        for (uint32_t i = 0; i < r.nval; ++i) {
            const float x = r.v[i];
            if (!(x == x) || x == std::numeric_limits<float>::infinity() || x == -std::numeric_limits<float>::infinity()) {
                std::snprintf(b, sizeof b, "pos0=%lld tok=%d: non-finite logit at bin %u of record rank %d voff %d nval %u at byte %llu of %s",
                              (long long) pos0, tok, (unsigned) ((size_t) r.voff + i), r.rank, r.voff, r.nval,
                              (unsigned long long) r.off, r.file.c_str());
                fault = b; return false;
            }
            const size_t k = (size_t) r.voff + i;
            if (seen[k]) {
                std::snprintf(b, sizeof b, "pos0=%lld tok=%d: bin %zu covered TWICE, second write from record rank %d voff %d nval %u at byte %llu of %s",
                              (long long) pos0, tok, k, r.rank, r.voff, r.nval, (unsigned long long) r.off, r.file.c_str());
                fault = b; return false;
            }
            full[k] = (double) x; seen[k] = 1;
        }
    }
    if (!any) { fault = "no record for this position"; return false; }
    for (size_t k = 0; k < seen.size(); ++k) if (!seen[k]) {
        std::snprintf(b, sizeof b, "pos0=%lld tok=%d: bin %zu covered by NO rank (gap in the rank coverage)",
                      (long long) pos0, tok, k);
        fault = b; return false;
    }
    return true;
}

static void log_softmax(const std::vector<double>& lg, std::vector<double>& lp) {
    lp.assign(lg.size(), 0.0);
    long double mx = -std::numeric_limits<long double>::infinity();
    for (double x : lg) if ((long double) x > mx) mx = (long double) x;
    long double s = 0.0L;
    for (double x : lg) s += std::exp((long double) x - mx);
    const long double logZ = mx + std::log(s);
    for (size_t i = 0; i < lg.size(); ++i) lp[i] = (double) ((long double) lg[i] - logZ);
}

struct PosStat { int64_t pos0; int tok; double kl; int amr; int amt; bool agree; };

static void summarize(const std::vector<PosStat>& st, const char* label, size_t invalid) {
    const size_t n = st.size();
    if (!n) { std::printf("%s: no valid positions (invalid skipped: %zu)\n", label, invalid); return; }
    std::vector<double> kls; kls.reserve(n);
    size_t agree = 0; long first = -1;
    for (size_t i = 0; i < n; ++i) {
        kls.push_back(st[i].kl);
        if (st[i].agree) ++agree;
        else if (first < 0) first = (long) i;
    }
    std::sort(kls.begin(), kls.end());
    long double s = 0; for (double x : kls) s += (long double) x;
    const double mean = (double) (s / (long double) n);
    const double med = kls[n / 2];
    const double maxk = kls.back();
    const double p95 = kls[std::min(n - 1, (size_t) ((long double) (n - 1) * 0.95L))];
    std::printf("%s: positions=%zu invalid=%zu | KL(R||TP) mean=%.8f median=%.8f p95=%.8f max=%.8f | top-1 agree %zu/%zu = %.4f%%\n",
                label, n, invalid, mean, med, p95, maxk, agree, n, 100.0 * (double) agree / (double) n);
    if (first >= 0) {
        const PosStat& d = st[(size_t) first];
        std::printf("%s: FIRST top-1 divergence at pos0=%lld tok=%d: argmaxR=%d argmaxTP=%d KL=%.8f\n",
                    label, (long long) d.pos0, d.tok, d.amr, d.amt, d.kl);
    } else std::printf("%s: first top-1 divergence: none\n", label);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char* rp = "/mnt/cache/appdata/UnbiasedStrata-v100dev/prof/tpquality-R.bin";
    const char* ep = "/mnt/cache/appdata/UnbiasedStrata-v100dev/prof/tpquality-EQ.bin";
    long limit = 0; int show_first = 6; const char* csv = nullptr;
    std::vector<const char*> files;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--limit") && i + 1 < argc) limit = std::atol(argv[++i]);
        else if (!std::strcmp(argv[i], "--show-first") && i + 1 < argc) show_first = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--csv") && i + 1 < argc) csv = argv[++i];
        else files.push_back(argv[i]);
    }
    if (files.size() == 2) { rp = files[0]; ep = files[1]; }
    // Each arm is ONE logical sidecar: either a single file (whole-vocab reference) or the engine's per-rank pair
    // ('%r' substituted, or '.rank0'/'.rank1' appended). The rank files are read with their rank enforced.
    std::string warnR, warnE;
    const auto armR = resolve_arm(rp), armE = resolve_arm(ep);
    std::vector<std::vector<BinRec>> stR, stE;                 // one stream per rank file, per arm
    for (const auto& fl : armR) {
        std::vector<BinRec> s; std::string err;
        if (!read_sidecar(fl.first.c_str(), fl.second, s, err)) { std::printf("bin-tpquality: R: %s\n", err.c_str()); return 2; }
        stR.push_back(std::move(s));
    }
    for (const auto& fl : armE) {
        std::vector<BinRec> s; std::string err;
        if (!read_sidecar(fl.first.c_str(), fl.second, s, err)) { std::printf("bin-tpquality: EQ: %s\n", err.c_str()); return 2; }
        stE.push_back(std::move(s));
    }
    size_t nR = 0, nE = 0;
    for (const auto& s : stR) nR += s.size();
    for (const auto& s : stE) nE += s.size();
    if (nR == 0 || nE == 0) { std::printf("bin-tpquality: empty sidecar (R=%zu EQ=%zu)\n", nR, nE); return 2; }
    int64_t vocab = 0;
    for (const auto& s : stR) for (const BinRec& r : s) vocab = std::max(vocab, (int64_t) r.voff + (int64_t) r.nval);
    for (const auto& s : stE) for (const BinRec& r : s) vocab = std::max(vocab, (int64_t) r.voff + (int64_t) r.nval);
    // Vocabulary coverage of each arm, per rank: two ranks whose claimed ranges OVERLAP are rejected outright -
    // the leftover signature of a dump where a rank wrote a wrong vocab_offset (rank 1 starting at 0) or of the two
    // rank files being swapped. A gap (a bin no rank claims) is not a global fault: it invalidates that position.
    const int faultR = cover_summary("R", stR);
    const int faultE = cover_summary("EQ", stE);
    if (faultR || faultE) {
        std::printf("bin-tpquality: FATAL: %s - duplicated or missing rank coverage, refusing to pair the arms\n",
                    (faultR && faultE) ? "both arms have broken rank vocabularies"
                                       : (faultR ? "R has broken rank vocabularies" : "EQ has broken rank vocabularies"));
        return 3;
    }
    const auto gR = merge_rank_streams(stR, warnR);
    const auto gE = merge_rank_streams(stE, warnE);
    if (!warnR.empty()) std::printf("bin-tpquality: WARNING R: %s\n", warnR.c_str());
    if (!warnE.empty()) std::printf("bin-tpquality: WARNING EQ: %s\n", warnE.c_str());
    const size_t nreq = std::min(gR.size(), gE.size());
    std::printf("bin-tpquality: R records=%zu requests=%zu | EQ records=%zu requests=%zu | vocab=%lld\n",
                nR, gR.size(), nE, gE.size(), (long long) vocab);
    if (gR.size() != gE.size())
        std::printf("bin-tpquality: WARNING request counts differ (%zu vs %zu) - pairing the first %zu pairs only\n",
                    gR.size(), gE.size(), nreq);
    std::vector<PosStat> all; std::vector<PosStat> per;
    std::vector<std::string> faults;      // first few coverage faults, named precisely
    size_t invalid_all = 0, groups_done = 0;
    for (size_t q = 0; q < nreq; ++q) {
        per.clear(); invalid_all = 0;
        std::vector<std::pair<int64_t,int>> keys;
        for (const BinRec& r : gR[q]) keys.push_back({r.pos0, r.tok});
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        size_t invalid = 0;
        for (auto& k : keys) {
            std::vector<double> fr, fe, lpr, lpe; std::vector<char> sr, se;
            std::string fR, fE;
            if (!stitch(gR[q], k.first, k.second, vocab, fr, sr, fR)) { ++invalid; if (faults.size() < 5) faults.push_back("R: " + fR); continue; }
            if (!stitch(gE[q], k.first, k.second, vocab, fe, se, fE)) { ++invalid; if (faults.size() < 5) faults.push_back("EQ: " + fE); continue; }
            log_softmax(fr, lpr); log_softmax(fe, lpe);
            long double kl = 0.0L; int amr = 0, ame = 0; double mxr = -1e300, mxe = -1e300;
            for (size_t i = 0; i < fr.size(); ++i) {
                if (fr[i] > mxr) { mxr = fr[i]; amr = (int) i; }
                if (fe[i] > mxe) { mxe = fe[i]; ame = (int) i; }
                const long double p = std::exp((long double) lpr[i]);
                if (p <= 0.0L) continue;                 // 0 * log(anything) := 0 (contribution below mass)
                kl += p * ((long double) lpr[i] - (long double) lpe[i]);
            }
            if (kl < 0.0L && kl > -1e-12L) kl = 0.0L;   // a near-tie cannot make a true KL negative
            per.push_back(PosStat{k.first, k.second, (double) kl, amr, ame, amr == ame});
        }
        char lab[64]; std::snprintf(lab, sizeof lab, "prompt %zu", q + 1);
        summarize(per, lab, invalid);
        ++groups_done;
        if (limit > 0 && all.size() + per.size() > (size_t) limit) break;
        for (auto& s : per) all.push_back(s);
        if (show_first > 0 && !per.empty()) {
            std::printf("--- prompt %zu, first %zu positions ---\n", q + 1, std::min(per.size(), (size_t) show_first));
            for (size_t i = 0; i < per.size() && (int) i < show_first; ++i) {
                const PosStat& s2 = per[i];
                std::printf("  pos0=%lld tok=%d agree=%d argmaxR=%d argmaxTP=%d KL=%.8f\n",
                            (long long) s2.pos0, s2.tok, s2.agree ? 1 : 0, s2.amr, s2.amt, s2.kl);
            }
        }
        invalid_all += invalid;
    }
    std::printf("\n=== aggregate over %zu paired prompt arm(s) ===\n", groups_done);
    summarize(all, "ALL", invalid_all);
    if (!faults.empty()) {
        std::printf("coverage faults (first %zu of %zu invalid positions):\n", faults.size(), invalid_all);
        for (const std::string& fs : faults) std::printf("  %s\n", fs.c_str());
    }
    if (csv) {
        std::FILE* fc = std::fopen(csv, "w");
        if (fc) {
            std::fprintf(fc, "request,pos0,tok,argmax_r,argmax_tp,agree,kl\n");
            for (size_t i = 0; i < all.size(); ++i) {
                const PosStat& s = all[i];
                std::fprintf(fc, "%zu,%lld,%d,%d,%d,%d,%.10f\n", i + 1, (long long) s.pos0, s.tok, s.amr, s.amt, s.agree ? 1 : 0, s.kl);
            }
            std::fclose(fc);
            std::printf("csv written: %s\n", csv);
        }
    }
    std::printf("\nNOTE: KL(R || TP) between the two engines' next-token distributions under one shared teacher\n"
                "sequence (the SAME input token at the SAME position in both arms, real expert caches armed). It is\n"
                "not a training loss and not a free-run quality score: it measures how far the TP window's\n"
                "arithmetic - above all the fp16 ring transport - moves the distribution when the inputs are held\n"
                "identical. Free-run trajectories diverge; only teacher-forced positions are comparable here.\n");
    return 0;
}
