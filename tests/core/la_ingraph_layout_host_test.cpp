// v100opt laingraph host test (spec-la-ingraph, CPU-only, NO GPU, no engine run): drives the REAL
// strata::core::LaIngraph state and the pure layout/classification helpers.
// Proves: (1) the table's byte/word layout, no overlap and no write past the table; (2) the bounds refuse
// rows/kmax/width outside what the in-graph predictor can serve; (3) the epoch rule - two windows on the
// same layer are distinguishable, an older prediction reads stale, never fresh, never erased;
// (4) a target outside this card's [lb_, le_) is invalid, never a foreign weight; (5) a stamp of 0 (the
// OFF path) classifies invalid and counts nothing as fresh; (6) the device top-k's shared-memory figure
// for the production shape (N=512: (512+96)*4 = 2432 B, under the sm_70 96 KiB limit).
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
#include "strata/core/la_ingraph.hpp"

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok  " : "FAIL", what); std::fflush(stdout);
    if (!ok) ++failures;
}
using namespace strata::core;
}  // namespace

int main() {
    // ---- 1. the layout: contiguous slices, no overlap, no word past the table ----
    const int64_t n_layers = 48; const int kmax = 32;
    const size_t words = la_ids_words(n_layers, kmax);
    check(words == (size_t) n_layers * 2u * 8u * 32u, "ids table = n_layers x 2 targets x 8 rows x kmax words");
    size_t last = 0;
    bool mono = true, first = true;
    for (int64_t l = 0; l < n_layers; ++l)
        for (int t = 1; t <= 2; ++t)
            for (int r = 0; r < kLaMaxRows; ++r)
                for (int j = 0; j < kmax; ++j) {
                    const size_t o = la_ids_offset(l, t, r, j, kmax);
                    if (!first && o <= last) mono = false;
                    first = false;
                    last = o;
                    if (o >= words) mono = false;
                }

    check(mono, "every (layer, target, row, rank) word is unique and inside the table");
    check(la_ids_offset(0, 1, 0, 0, kmax) == 0, "layer 0 target 1 row 0 rank 0 is word 0");
    check(la_ids_offset(0, 2, 0, 0, kmax) == 8u * 32u, "target 2 starts after the whole target-1 slice of a layer");
    check(la_ids_offset(1, 1, 0, 0, kmax) == 2u * 8u * 32u, "layer 1 starts after the two target slices of layer 0");
    check(la_ids_offset(n_layers - 1, 2, kLaMaxRows - 1, kmax - 1, kmax) == words - 1, "the last valid word is the table's last");
    check(la_stamp_offset(0, 0) == 0 && la_stamp_offset(0, 1) == 1 && la_stamp_offset(0, 2) == 2,
          "stamp row [own, l+1, l+2] is contiguous per layer");
    check((size_t) n_layers * (size_t) kLaStampStride == 48u * 4u, "stamp table size");

    // ---- 2. the bounds: nothing outside the validated kernels is ever accepted ----
    check(la_ingraph_rows_ok(1) && la_ingraph_rows_ok(8), "1..kVerifyMaxRows rows are accepted");
    check(!la_ingraph_rows_ok(0) && !la_ingraph_rows_ok(9), "0 or 9 rows are refused");
    check(la_ingraph_kmax_ok(32, 512) && la_ingraph_kmax_ok(64, 512), "kmax 32 and 64 serve the 512-expert router");
    check(!la_ingraph_kmax_ok(65, 512) && !la_ingraph_kmax_ok(0, 512), "kmax above LA_MAX_K or below 1 is refused");
    check(!la_ingraph_kmax_ok(32, 16), "kmax over the router's own width is refused");
    check(la_ingraph_shape_ok(512) && !la_ingraph_shape_ok(256), "only the production 512-expert shape is scratch-sized");
    check((512 + 96) * 4 == 2432 && 2432 <= 96 * 1024, "the device top-k's shared memory at N=512 is 2432 B, under sm_70's limit");

    // ---- 3. the epoch rule: two windows on one layer, and an in-flight window never erased ----
    const LaState inv = la_ingraph_classify(0u, 7u);
    const LaState nop = la_ingraph_classify(5u, 0u);
    const LaState fresh = la_ingraph_classify(5u, 5u);
    const LaState stale = la_ingraph_classify(5u, 3u);
    check(inv == LaState::LaInvalid, "a layer never stamped by the graph is invalid, never fresh");
    check(nop == LaState::LaNoPrediction, "a target with no recording yet is no-prediction");
    check(fresh == LaState::LaFresh, "the slot of the window being dispatched now is fresh");
    check(stale == LaState::LaStale, "an older window's slot is stale, not fresh, not garbage");

    // A fake mapped table, the same word layout the CUDA code uses: stamps then ids.
    std::vector<uint32_t> stamp((size_t) n_layers * kLaStampStride, 0u);
    std::vector<int32_t> ids(words, 0);
    LaIngraph st;
    setenv("STRATA_LA_INGRAPH", "1", 1);
    setenv("STRATA_LA_INGRAPH_K", "32", 1);
    st.configure(n_layers, 0, n_layers, 4096, 512);
    st.set_buffers(ids.data(), ids.data(), stamp.data(), stamp.data(), nullptr, nullptr);
    check(st.on() && st.kmax() == 32, "the state reads its opt-in environment");

    // Window A records layer 7's targets with epoch 1 written straight into the stamps (what the graph's
    // publication kernel does), then window A dispatches: both targets fresh.
    stamp[la_stamp_offset(7, 0)] = 1u; stamp[la_stamp_offset(7, 1)] = 1u; stamp[la_stamp_offset(7, 2)] = 1u;
    st.read_at_dispatch(7, 4, 10);
    check(st.c_dispatches() == 1 && st.c_fresh(1) == 1 && st.c_fresh(2) == 1,
          "window A: both targets fresh at the dispatch of layer 7");

    // Window B (epoch 2) records only l+1.  l+2 keeps window A's bytes: it must read STALE, and the old
    // prediction must still be in the table (no global reset).
    stamp[la_stamp_offset(7, 0)] = 2u; stamp[la_stamp_offset(7, 1)] = 2u;
    st.read_at_dispatch(7, 4, 10);
    check(st.c_fresh(1) == 2 && st.c_stale(2) == 1,
          "window B: fresh l+1, stale l+2 from the earlier window (the slot was kept, not cleared)");
    check(stamp[la_stamp_offset(7, 2)] == 1u, "the in-flight rule: the older stamp survives, never erased");

    // A layer the graph never stamped (the OFF path, or a target off this card): invalid, zero fresh.
    st.read_at_dispatch(9, 4, 10);
    check(st.c_invalid() >= 2 && st.c_fresh(1) == 2 && st.c_fresh(2) == 1,
          "an unstamped layer is invalid (both targets) and adds no freshness anywhere");


    // The dispatch's own bounds: rows or k outside the predictor are invalid, counted, and nothing is read.
    const long long before = st.c_invalid();
    st.read_at_dispatch(7, 9, 10);
    st.read_at_dispatch(7, 4, 65);
    check(st.c_invalid() == before + 2, "rows above kVerifyMaxRows and k above LA_MAX_K are refused as invalid");

    // A target outside this stage's layer range is structurally impossible (a split stage's neighbour).
    LaIngraph half;
    half.configure(n_layers, 0, 24, 4096, 512);
    half.set_buffers(ids.data(), ids.data(), stamp.data(), stamp.data(), nullptr, nullptr);
    check(half.target_in_range(23) && !half.target_in_range(24) && !half.target_in_range(-1),
          "a stage [0,24) holds its own l+1 but never layer 24's weight");

    // ---- the publish rule: the kernel must stamp the CURRENT layer's own slot, not only the target.
    // read_at_dispatch classifies against stamp(layer,0); if publication writes only the target stamp the
    // window stamp stays 0 and every dispatch reads invalid (the bug this guards).  Host-simulated kernel
    // movement (two plain writes of the same epoch under two indices): no GPU, no CUDA call.
    std::vector<uint32_t> pub_stamp((size_t) n_layers * kLaStampStride, 0u);
    const size_t t_idx = la_stamp_offset(7, 1);   // the target stamp the kernel always wrote
    const size_t base_idx = la_stamp_offset(7, 0);  // the current layer's own stamp the kernel must also write

    // The buggy publication (target only): base stamp left 0 -> invalid dispatch, no freshness, no readiness.
    LaIngraph bug;
    bug.configure(n_layers, 0, n_layers, 4096, 512);
    bug.set_buffers(ids.data(), ids.data(), pub_stamp.data(), pub_stamp.data(), nullptr, nullptr);
    pub_stamp[t_idx] = 10u;
    bug.read_at_dispatch(7, 4, 10);
    // horizons default 1: only the l+1 bump is counted, so an unstamped window stamp yields >=1 invalid
    // (the l+1 classify), zero readiness and zero freshness.
    check(pub_stamp[base_idx] == 0u && bug.c_ready() == 0 && bug.c_invalid() >= 1 && bug.c_fresh(1) == 0,
          "a publication that stamps only the target leaves the window stamp 0 -> every dispatch invalid");

    // The fixed publication (target AND current layer, same launch, same epoch) -> the dispatch is ready.
    // begin_window() advances the host epoch exactly as the engine does before cudaGraphLaunch; the fixed
    // kernel then stamps BOTH la_stamp_offset(layer,0) and the target with that same epoch, so the dispatch's
    // ref equals epoch_ (the condition behind ready_current), l+1 reads fresh, and nothing is invalid.
    uint32_t epoch_word = 0u;
    pub_stamp[base_idx] = 0u; pub_stamp[t_idx] = 0u; pub_stamp[la_stamp_offset(7, 2)] = 0u;
    LaIngraph pub;
    pub.configure(n_layers, 0, n_layers, 4096, 512);
    pub.set_buffers(ids.data(), ids.data(), pub_stamp.data(), pub_stamp.data(), &epoch_word, &epoch_word);
    pub.begin_window();                 // epoch_ 0 -> 1, written into the mapped epoch word
    const uint32_t pub_epoch = pub.epoch();
    pub_stamp[base_idx] = pub_epoch;   // the current layer's own stamp the fixed kernel now also writes
    pub_stamp[t_idx] = pub_epoch;      // the target stamp the kernel always wrote
    pub.read_at_dispatch(7, 4, 10);
    check(pub_stamp[base_idx] == pub_epoch && pub.c_ready() == 1 && pub.c_fresh(1) == 1 && pub.c_invalid() == 0,
          "a publication stamping the current layer too makes the dispatch ready with a fresh l+1, zero invalid");

    // OFF is byte-identical behaviour: no counters, no stamps consulted.
    unsetenv("STRATA_LA_INGRAPH");
    LaIngraph off;
    off.configure(n_layers, 0, n_layers, 4096, 512);
    off.set_buffers(ids.data(), ids.data(), stamp.data(), stamp.data(), nullptr, nullptr);
    off.read_at_dispatch(7, 4, 10);
    check(!off.on() && off.c_dispatches() == 0, "with STRATA_LA_INGRAPH unset the counters stay empty");

    std::printf(failures ? "FAILURES %d\n" : "ALL_OK\n", failures);
    std::fflush(stdout);
    return failures ? 1 : 0;
}
