// v100opt lacopy (LA-INGRAPH-COPY): host-only test of the copy arm's selection rule.  No CUDA, no engine run.
// It exercises LaIngraph::copy_fresh_ids: the FRESH gate (same epoch rule as read_at_dispatch), the rank-major
// row order, deduplication, the cap clamp, the out-of-range target, and the invalid rows/k guards.  Resident
// filtering happens at the dispatch site (host_res), verified there; here we assert which ids the arm offers.
#include "strata/core/la_ingraph.hpp"
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <vector>
using namespace strata::core;

static int failures = 0;
static void ok(bool cond, const char* what) {
    if (!cond) { ++failures; std::fprintf(stderr, "FAIL: %s\n", what); }
}

int main() {
    // Configure the arm ON (env at init): the in-graph predictor plus the copy opt-in.
    setenv("STRATA_LA_INGRAPH", "1", 1);
    setenv("STRATA_LA_INGRAPH_K", "32", 1);
    setenv("STRATA_LA_COPY", "1", 1);
    setenv("STRATA_LA_COPY_K", "4", 1);
    LaIngraph st;
    const int64_t NL = 8, NE = 64;
    st.configure(NL, 0, NL, 2048, NE);   // stage range [0,8)
    ok(st.on(), "ingraph arm on");
    ok(st.copy_on(), "copy arm on");
    ok(st.copy_k() == 4, "copy_k read");

    // Host buffers standing in for the mapped table (no CUDA here).
    std::vector<int32_t> ids(la_ids_words(NL, 32), 0);
    std::vector<uint32_t> stamp((size_t) NL * kLaStampStride, 0);
    std::vector<uint32_t> epoch(1, 0);
    st.set_buffers(ids.data(), nullptr, stamp.data(), nullptr, epoch.data(), nullptr);
    ok(st.allocated(), "buffers set");

    int32_t out[64];
    bool fresh = false;

    // 1) no-prediction: target slot never stamped (0) -> arm offers nothing, fresh=false.
    {
        stamp[la_stamp_offset(1, 0)] = 11u;      // this window's own stamp for layer 1
        stamp[la_stamp_offset(1, 1)] = 0u;       // l+1 slot empty
        int n = st.copy_fresh_ids(1, 2, 8, out, 4, &fresh);
        ok(!fresh && n == 0, "no-prediction yields nothing");
    }

    // 2) stale: target slot stamped by a DIFFERENT window -> nothing offered.
    {
        stamp[la_stamp_offset(2, 0)] = 11u;      // current window stamp
        stamp[la_stamp_offset(2, 1)] = 9u;       // an earlier window's l+1 stamp
        for (int j = 0; j < 8; ++j) ids[la_ids_offset(2, 1, 0, j, 32)] = j;
        int n = st.copy_fresh_ids(2, 2, 8, out, 4, &fresh);
        ok(!fresh && n == 0, "stale yields nothing");
    }

    // 3) fresh, rank-major + dedup + cap clamp.
    {
        const int64_t L = 3;
        stamp[la_stamp_offset(L, 0)] = 12u;      // window stamp
        stamp[la_stamp_offset(L, 1)] = 12u;      // l+1 fresh for this window
        // row 0 (rank 0 for each token): 5, 7, 5(dup), 9, 9(dup), 3, 3, 1
        int row0[8] = {5, 7, 5, 9, 9, 3, 3, 1};
        for (int j = 0; j < 8; ++j) ids[la_ids_offset(L, 1, 0, j, 32)] = row0[j];
        // row 1 (rank 1): 7(dup with row0), 11, 12, ...
        int row1[8] = {7, 11, 12, 13, 14, 15, 16, 17};
        for (int j = 0; j < 8; ++j) ids[la_ids_offset(L, 1, 1, j, 32)] = row1[j];
        int n = st.copy_fresh_ids(L, 2, 8, out, 4, &fresh);
        ok(fresh, "fresh detected");
        ok(n == 4, "cap honored (4)");
        // rank-major dedup: row0 first deduped -> 5,7,9,3 ; cap 4 reached before row1.
        ok(out[0] == 5 && out[1] == 7 && out[2] == 9 && out[3] == 3, "rank-major dedup order");
        ok(st.c_copy_fresh_disp() == 1, "fresh-dispatch counter");
        ok(st.c_copy_candidates() == 4, "candidates counter");
    }

    // 4) cap smaller than fresh candidates.
    {
        const int64_t L = 4;
        stamp[la_stamp_offset(L, 0)] = 13u; stamp[la_stamp_offset(L, 1)] = 13u;
        for (int j = 0; j < 8; ++j) ids[la_ids_offset(L, 1, 0, j, 32)] = 20 + j;   // 20..27 all distinct
        int n = st.copy_fresh_ids(L, 2, 8, out, 2, &fresh);
        ok(fresh && n == 2, "smaller cap honored");
        ok(out[0] == 20 && out[1] == 21, "row order respected under small cap");
    }

    // 5) out-of-range target: the last layer's l+1 is not on this card -> inert.
    {
        const int64_t L = NL - 1;   // target = NL -> target_in_range false
        stamp[la_stamp_offset(L, 0)] = 14u; stamp[la_stamp_offset(L, 1)] = 14u;
        for (int j = 0; j < 8; ++j) ids[la_ids_offset(L, 1, 0, j, 32)] = 30 + j;
        int n = st.copy_fresh_ids(L, 2, 8, out, 4, &fresh);
        ok(!fresh && n == 0, "out-of-range target inert");
    }

    // 6) invalid rows/k: rows out of kVerifyMaxRows or k > kmax -> 0.
    {
        const int64_t L = 5;
        stamp[la_stamp_offset(L, 0)] = 15u; stamp[la_stamp_offset(L, 1)] = 15u;
        int n = st.copy_fresh_ids(L, 9, 8, out, 4, &fresh);   // rows 9 > 8
        ok(!fresh && n == 0, "rows bound enforced");
        n = st.copy_fresh_ids(L, 2, 33, out, 4, &fresh);      // k 33 > kmax 32
        ok(!fresh && n == 0, "k bound enforced");
    }

    // 7) copy OFF (reconfigure without STRATA_LA_COPY): the arm must be inert even if fresh.
    {
        unsetenv("STRATA_LA_COPY");
        LaIngraph st2;
        st2.configure(NL, 0, NL, 2048, NE);
        st2.set_buffers(ids.data(), nullptr, stamp.data(), nullptr, epoch.data(), nullptr);
        ok(!st2.on() || !st2.copy_on(), "copy arm off by default");
        stamp[la_stamp_offset(1, 0)] = 16u; stamp[la_stamp_offset(1, 1)] = 16u;
        for (int j = 0; j < 8; ++j) ids[la_ids_offset(1, 1, 0, j, 32)] = 40 + j;
        int n = st2.copy_fresh_ids(1, 2, 8, out, 4, &fresh);
        ok(!fresh && n == 0, "copy OFF yields nothing");
    }

    // 8) v100opt lacopyh2 ON: the copy arm reads the PREVIOUS graph's horizon-2 slot (layer-1,2) for target
    //    layer+1, NOT the same-graph (layer,1) it reads when OFF.  Fresh, dedup and cap still apply.
    {
        setenv("STRATA_LA_COPY", "1", 1);
        setenv("STRATA_LA_COPY_H2", "1", 1);
        LaIngraph st3;
        st3.configure(NL, 0, NL, 2048, NE);          // copy_h2_ = copy_on_ && la_copy_h2()
        st3.set_buffers(ids.data(), nullptr, stamp.data(), nullptr, epoch.data(), nullptr);
        ok(st3.copy_on(), "h2: copy arm on");
        ok(st3.copy_h2(), "h2: horizon-2 source on");

        // A) fresh via (L-1,2): graph L-1 (rec_layer=2) stamped its own layer AND its target-2 with the same
        //    epoch -> the prediction of layer (2)+2 = 4 (= dispatched 3 + 1) reads fresh.
        const int64_t L = 3;   // rec_layer = 2, target = 4
        stamp[la_stamp_offset(2, 0)] = 21u;          // graph L-1's own stamp
        stamp[la_stamp_offset(2, 2)] = 21u;          // its horizon-2 target (predicts layer 4) fresh
        int h2row0[8] = {61, 62, 61, 63, 63, 4, 5, 6};     // row 0 dedup -> 61,62,63,4,... (all < 64)
        int h2row1[8] = {62, 7, 8, 9, 10, 11, 12, 13};     // row 1, 62 dup with row0
        for (int j = 0; j < 8; ++j) ids[la_ids_offset(2, 2, 0, j, 32)] = h2row0[j];
        for (int j = 0; j < 8; ++j) ids[la_ids_offset(2, 2, 1, j, 32)] = h2row1[j];
        // Poison the SAME-graph slot (L,1) so a fallback to it would be detected as wrong ids.
        stamp[la_stamp_offset(L, 0)] = 21u;
        stamp[la_stamp_offset(L, 1)] = 21u;
        for (int j = 0; j < 8; ++j) ids[la_ids_offset(L, 1, 0, j, 32)] = 30;   // would be 30 if read -> wrong
        int n = st3.copy_fresh_ids(L, 2, 8, out, 4, &fresh);
        ok(fresh, "h2 fresh via (L-1,2)");
        ok(n == 4, "h2 cap honored (4)");
        // rank-major dedup from (L-1,2): row0 61,62,63,4; NOT 30 (the poisoned same-graph slot).
        ok(out[0] == 61 && out[1] == 62 && out[2] == 63 && out[3] == 4, "h2 rank-major dedup from (L-1,2), not (L,1)");

        // B) stale: rec_layer's own stamp != its target-2 stamp -> nothing.
        {
            const int64_t Ls = 4;   // rec_layer = 3
            stamp[la_stamp_offset(3, 0)] = 22u;
            stamp[la_stamp_offset(3, 2)] = 20u;      // earlier window
            for (int j = 0; j < 8; ++j) ids[la_ids_offset(3, 2, 0, j, 32)] = 70 + j;
            int nn = st3.copy_fresh_ids(Ls, 2, 8, out, 4, &fresh);
            ok(!fresh && nn == 0, "h2 stale (target-2 old epoch) yields nothing");
        }

        // C) no-prediction: rec_layer's target-2 never stamped (0) -> nothing (record horizon left at 1).
        {
            const int64_t Ln = 5;   // rec_layer = 4
            stamp[la_stamp_offset(4, 0)] = 23u;
            stamp[la_stamp_offset(4, 2)] = 0u;
            int nn = st3.copy_fresh_ids(Ln, 2, 8, out, 4, &fresh);
            ok(!fresh && nn == 0, "h2 with no horizon-2 record yields nothing");
        }

        // D) out-of-range rec_layer: dispatched layer 0 has no previous graph -> inert.
        {
            int nn = st3.copy_fresh_ids(0, 2, 8, out, 4, &fresh);   // rec_layer = -1
            ok(!fresh && nn == 0, "h2 dispatched layer 0 inert (no previous graph)");
        }

        // E) per-layer publication accessor buckets by TARGET layer (the call-site histogram).
        st3.note_copy_publish_layer(4, 3);
        st3.note_copy_publish_layer(4, 2);
        ok(st3.c_copy_layer_published(4) == 5, "h2 per-target published counter");
        ok(st3.c_copy_layer_published(5) == 0, "h2 per-target published isolated per layer");
    }

    // 9) v100opt lapinned: a SEPARATE arm.  Pinned ON, swap copy OFF -> the arm still reads fresh ids (the
    //    gate is copy_on() || pinned_) and buckets warm() offers per target layer, but the swap arm stays inert.
    {
        unsetenv("STRATA_LA_COPY");           // the swap arm OFF
        unsetenv("STRATA_LA_COPY_H2");
        setenv("STRATA_LA_PINNED", "1", 1);    // pinned read-ahead arm ON
        LaIngraph st4;
        st4.configure(NL, 0, NL, 2048, NE);
        st4.set_buffers(ids.data(), nullptr, stamp.data(), nullptr, epoch.data(), nullptr);
        ok(st4.copy_on() == false, "lapinned: swap copy arm OFF");
        ok(st4.copy_pinned() == true, "lapinned: pinned arm on");
        // Fresh via (L,1) (H1 default; rec_layer=layer since copy_h2_ is false).  ids[L][1] stamped fresh.
        const int64_t L = 3;
        stamp[la_stamp_offset(L, 0)] = 24u;
        stamp[la_stamp_offset(L, 1)] = 24u;
        int prow[8] = {30, 31, 30, 32, 32, 33, 34, 35};
        for (int j = 0; j < 8; ++j) ids[la_ids_offset(L, 1, 0, j, 32)] = prow[j];
        int n = st4.copy_fresh_ids(L, 2, 8, out, 4, &fresh);
        ok(fresh && n == 4, "lapinned: fresh ids readable under pinned-only");
        ok(out[0] == 30 && out[1] == 31 && out[2] == 32 && out[3] == 33, "lapinned: rank-major dedup");
        // The arm records warm() offers per target layer (always target = layer+1 = 4).
        st4.note_copy_pinned_layer(4, 3);
        st4.note_copy_pinned_layer(4, 2);
        ok(st4.c_copy_pinned_issued() == 5, "lapinned: warm-issued counter");
        ok(st4.c_copy_layer_pinned(4) == 5, "lapinned: per-target histogram");
        ok(st4.c_copy_layer_pinned(5) == 0, "lapinned: per-target histogram isolated");
        st4.note_copy_pinned_resident(7);
        ok(st4.c_copy_pinned_resident() == 7, "lapinned: resident-skip counter");
    }

    // 10) pinned OFF (reconfigure without STRATA_LA_PINNED): the pinned arm must be inert (byte-identical default).
    {
        unsetenv("STRATA_LA_PINNED");
        LaIngraph st5;
        st5.configure(NL, 0, NL, 2048, NE);
        st5.set_buffers(ids.data(), nullptr, stamp.data(), nullptr, epoch.data(), nullptr);
        ok(st5.copy_pinned() == false, "lapinned: pinned arm OFF by default");
        int nn = st5.copy_fresh_ids(1, 2, 8, out, 4, &fresh);   // copy also OFF -> inert
        ok(!fresh && nn == 0, "lapinned: with both arms OFF copy_fresh_ids inert");
    }

    if (failures == 0) std::fprintf(stderr, "LA_COPY_HOST_TEST_PASS\n");
    else std::fprintf(stderr, "LA_COPY_HOST_TEST_FAIL %d\n", failures);
    return failures ? 1 : 0;
}
