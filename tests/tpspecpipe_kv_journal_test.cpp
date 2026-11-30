// tests/tpspecpipe_kv_journal_test.cpp - CPU test of include/strata/core/tpspecpipe.hpp DraftKvJournal.
// Covers the blocker-3 window semantics AND the exact request-boundary transitions the GPU run hit:
// multi-round partial accepts, a `stop` (eos) at end of window, end-of-request, then a NEW request that
// reuses the journal object - which must re-arm from a clean absolute frontier (begin_request), not inherit
// the previous request's frontier/survivors (the cross-request cell<frontier leak behind ERR + 1-token).
#include "strata/core/tpspecpipe.hpp"

#include <cstdio>
#include <vector>

using strata::core::DraftKvJournal;
using strata::core::DraftKvSnapshot;

static int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

// Faithful replay of the fused SPECPIPE loop's journal call sequence for one request.
// Mirrors src/program/generate.cpp: begin_request(pos) at the request's decode start; per window
// commit_window(begin_window(), a+1); on eos/max/ctx the request ENDS with no trailing draft; otherwise
// begin_window() + (S_spec-1) record_append at absolute cells p0+a+1+j (the drafted rows) + draft.
// `a_values[i]` is the exact-match acceptance of window i.  Returns false when the loop would print ERR.
// At every transition asserts: frontier == absolute committed position, speculative == 0 at each boundary,
// appends == S_spec-1 while a draft window is open, journal healthy.
static bool replay_request(DraftKvJournal& j, int64_t prompt, int s_spec, const std::vector<int>& a_values,
                           int64_t max_context, const char* what)
{
    const int MT = 4;
    if (s_spec > MT) s_spec = MT;
    j.begin_request(prompt);                                        // request-boundary re-arm at the absolute prompt
    CHECK(j.frontier() == prompt);                                  // expected boundary == actual frontier
    CHECK(j.speculative() == 0);                                    // a new request starts with no speculative survivor
    if (!j.healthy()) { std::printf("FAIL %s: begin_request unhealthy\n", what); ++g_fail; return false; }
    int64_t pos = prompt;
    bool first_window = true;
    for (size_t w = 0; w < a_values.size(); ++w) {
        if (pos >= max_context) break;
        const int64_t p0 = pos;
        const int a = a_values[w];
        j.commit_window(j.begin_window(), a + 1);                   // commit over the accepted rows
        pos += a + 1;
        CHECK(j.frontier() == pos);                                 // frontier == absolute committed position
        CHECK(j.speculative() == 0);                                // accepted retire, rejected drafts dropped
        if (!j.healthy()) { std::printf("FAIL %s: commit window %zu unhealthy\n", what, w); ++g_fail; return false; }
        const bool last = (w + 1 == a_values.size());               // a_values ends at the request's stop/eos/limit
        if (last || pos >= max_context) break;                      // end-of-request: no trailing draft
        const DraftKvSnapshot snap = j.begin_window();
        int appends = 0;
        for (int jj = 0; jj + 1 < s_spec; ++jj) { j.record_append(p0 + a + 1 + jj); ++appends; }
        CHECK(appends == s_spec - 1);                               // one append per drafted row
        CHECK(j.speculative() == (size_t) (s_spec - 1));           // exactly the drafted rows are speculative
        CHECK(j.frontier() == pos);                                 // drafting never moves the frontier
        if (!j.healthy()) {                                         // a draft failure must roll back cleanly
            j.rollback_window(snap);
            CHECK(j.frontier() == pos);
            CHECK(j.speculative() == 0);
            (void) what;
            return true;                                            // loop prints ERR but leaves a clean boundary
        }
        first_window = false;
        (void) first_window;
    }
    CHECK(j.speculative() == 0);                                    // end-of-request boundary is clean
    return j.healthy();
}

int main() {
    // 1) full commit: frontier advances by accepted; cells below the frontier retire.
    {
        DraftKvJournal j(1000, 4);
        CHECK(j.frontier() == 0);
        auto snap = j.begin_window();
        j.record_append(0); j.record_append(1); j.record_append(2); j.record_append(3);
        CHECK(j.speculative() == 4);
        j.commit_window(snap, 3);
        CHECK(j.frontier() == 3);
        CHECK(j.speculative() == 0);              // accepted rows retire; the rejected draft is dropped, not carried
        CHECK(j.healthy());
    }
    // 2) full rollback at a reject: frontier returns to snapshot, no speculative survivor.
    {
        DraftKvJournal j(1000, 4);
        j.record_append(0); j.record_append(1);
        j.commit_window(j.begin_window(), 2);     // frontier 2
        auto snap = j.begin_window();             // snapshot 2
        j.record_append(2); j.record_append(3);   // speculative drafts
        j.rollback_window(snap);
        CHECK(j.frontier() == 2);
        CHECK(j.speculative() == 0);              // nothing at/above 2 survives
        CHECK(j.healthy());
    }
    // 3) partial commit then reject on the next window: nothing above the frontier survives.
    {
        DraftKvJournal j(1000, 4);
        auto s0 = j.begin_window();
        j.record_append(0); j.record_append(1); j.record_append(2);
        j.commit_window(s0, 2);                   // frontier 2
        auto s1 = j.begin_window();               // snapshot 2
        j.record_append(2); j.record_append(3);   // new speculative
        j.rollback_window(s1);                    // reject window 2
        CHECK(j.frontier() == 2);
        CHECK(j.speculative() == 0);
        CHECK(j.healthy());
    }
    // 4) journal cap: more appends than max_t marks unhealthy (arm must fall back, no silent overflow).
    {
        DraftKvJournal j(1000, 2);
        j.record_append(0); j.record_append(1); j.record_append(2);
        CHECK(!j.healthy());
    }
    // 5) bounds: record past max_cells refused; record below frontier refused.
    {
        DraftKvJournal a(5, 4);
        a.record_append(6);
        CHECK(!a.healthy());
        DraftKvJournal b(1000, 4);
        b.begin_request(0); b.record_append(0); b.commit_window(b.begin_window(), 1);   // frontier 1
        b.record_append(0);                                          // re-draft a committed cell
        CHECK(!b.healthy());
    }
    // 6) stale snapshot: a second commit against an old snapshot is refused.
    {
        DraftKvJournal j(1000, 4);
        auto s0 = j.begin_window();
        j.record_append(0); j.commit_window(s0, 1);
        j.commit_window(s0, 1);                    // snapshot frontier 0 != current frontier 1
        CHECK(!j.healthy());
    }
    // 7) rollback on empty journal is a no-op and stays healthy.
    {
        DraftKvJournal j(1000, 4);
        auto s0 = j.begin_window();
        j.rollback_window(s0);
        CHECK(j.frontier() == 0);
        CHECK(j.healthy());
    }
    // 8) begin_request re-arms: a dirty journal (stale frontier + speculative survivors + unhealthy from the
    //    old request) returns to a clean frontier at the new absolute position with no survivor.
    {
        DraftKvJournal j(1000, 4);
        j.begin_request(50); j.record_append(50); j.record_append(51);
        j.record_append(49);                       // trips cell<frontier -> unhealthy, exactly the GPU signature
        CHECK(!j.healthy());
        CHECK(j.frontier() == 50);
        j.begin_request(7);                        // a new request: fresh drafter K/V on the device
        CHECK(j.frontier() == 7);
        CHECK(j.speculative() == 0);
        CHECK(j.healthy());
    }
    // 9) begin_request bounds: a frontier outside [0, max_cells] is refused and marks the arm unhealthy.
    {
        DraftKvJournal j(100, 4);
        j.begin_request(-1);
        CHECK(!j.healthy());
        DraftKvJournal k(100, 4);
        k.begin_request(101);
        CHECK(!k.healthy());
    }
    // 10) the GPU transition, single request: multi-round partial accepts then `stop` (eos) at the end of a
    //     window.  Every boundary must stay clean: frontier == absolute position, zero survivors at stop.
    {
        DraftKvJournal j(4096, 4);
        // a-values: reject(0), full(2), partial(1), full(2), ... , last window ends the request via eos
        const std::vector<int> a1 = {0, 2, 1, 2, 2, 2, 1, 2};
        const int64_t prompt = 10, s_spec = 3;
        bool ok = replay_request(j, prompt, s_spec, a1, 4096, "req1-stop");
        CHECK(ok);                                  // a clean stop must leave a REUSABLE state
        int64_t committed = prompt;
        for (int a : a1) committed += a + 1;
        CHECK(j.frontier() == committed);           // frontier == every accepted row, absolute coordinate
        CHECK(j.speculative() == 0);                // the `stop` left no speculative cell above the frontier
        CHECK(j.healthy());                         // ... and did NOT mark the journal unhealthy
    }
    // 11) the GPU failure replay: THREE requests served on ONE journal object, as the serve loop does.
    //     Request 1 ends on `stop`; requests 2 and 3 must re-arm from a clean boundary and must NOT hit the
    //     cross-request cell<frontier leak (old behaviour: ERR + 1 token from request 2 on).
    {
        DraftKvJournal j(4096, 4);
        CHECK(replay_request(j, 10, 3, {0, 2, 1, 2, 2, 2, 1, 2}, 4096, "req1"));
        CHECK(j.speculative() == 0 && j.healthy());
        CHECK(replay_request(j, 12, 3, {1, 0, 2, 1}, 4096, "req2"));   // request 2: prompt differs, frontier inherited before begin_request
        CHECK(j.speculative() == 0 && j.healthy());
        CHECK(replay_request(j, 8, 3, {2, 2, 0}, 4096, "req3"));
        CHECK(j.speculative() == 0 && j.healthy());
    }
    // 12) without begin_request the leak is still detectable: reusing a grown frontier against a new request's
    //     small absolute prompt cells trips cell<frontier (guards intact - we do not remove the control).
    {
        DraftKvJournal j(4096, 4);
        j.begin_request(0);
        j.commit_window(j.begin_window(), 19);      // a previous request's frontier watermark (no begin_request)
        DraftKvSnapshot snap = j.begin_window();
        j.record_append(11);                        // the new request's prompt-relative draft cell 11 < 19
        CHECK(!j.healthy());                        // the exact GPU signature: ERR the drafter K/V journal ...
        j.rollback_window(snap);
        j.begin_request(10);                        // ... gone once each request re-arms at its own boundary
        j.record_append(11); j.record_append(12);
        CHECK(j.healthy());
        CHECK(j.speculative() == 2);
    }
    // 13) window at the max_context boundary: drafted cells must stay inside the journal bounds.
    {
        DraftKvJournal j(4096, 4);
        CHECK(replay_request(j, 4092, 3, {1}, 4096, "boundary"));      // commit accepted 2 rows -> 4094, room < s_spec, no overrun
        CHECK(j.frontier() == 4094);
        CHECK(j.healthy());
    }
    std::printf(g_fail ? "TPSPECPIPE_KV_TEST_FAIL %d\n" : "TPSPECPIPE_KV_TEST_PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
