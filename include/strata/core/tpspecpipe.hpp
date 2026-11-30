// include/strata/core/tpspecpipe.hpp - host-side plumbing for the TP SPECPIPE+MTP arm.
//
// A pure-host, CUDA-free model of the drafter's transactional dense-attention K/V.  The drafter appends one
// K/V cell per drafted position; the verify window commits only the ACCEPTED rows.  A reject or a partial commit
// must leave no speculative K/V above the committed frontier that is not destined to be re-appended.  A full
// device checkpoint is too expensive, so we keep a host frontier watermark plus a bounded journal of the cells
// appended ahead of it (<= max_t per window):
//   commit_window   -> frontier += accepted; journal entries at/below the new frontier are retired;
//   rollback_window -> frontier returns to the snapshot; the speculative entries this window added are dropped.
// The next round re-appends from the frontier before any read reaches a dropped cell (dense attention reads only
// cells <= the drafted cell), so a dropped speculative cell never survives to be read.  This is the CPU-testable
// half of blocker 3; the device-side re-append coverage is proven on the GPU (prof/tpspecpipe-parent.sh).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata {
namespace core {

/// A window's transactional boundary in the drafter's K/V frontier/journal (host only).
struct DraftKvSnapshot {
    int64_t frontier = 0;       // committed cells at the snapshot
    size_t journal_len = 0;     // speculative entries at the snapshot
};

/// Host model of the drafter's append-only K/V with snapshot/commit/rollback over the accepted rows.
/// Only one speculative window is active at a time (the verify chain is serialized by its dependency).
class DraftKvJournal {
  public:
    DraftKvJournal(int64_t max_cells, int max_t)
        : max_cells_(max_cells), max_t_(max_t > 0 ? (size_t) max_t : 1) {}

    /// Call before a speculative window's drafts: marks where a commit or rollback returns to.
    DraftKvSnapshot begin_window() const {
        DraftKvSnapshot s;
        s.frontier = frontier_;
        s.journal_len = journal_.size();
        return s;
    }

    /// A new request re-initializes the drafter's dense K/V on the device.  The journal must follow with a clean
    /// frontier at the request's ABSOLUTE prompt length so the frontier shares record_append's absolute coordinate
    /// system and a previous request's residue (its frontier and any speculative survivors) never contaminates the
    /// next request - the cross-request leak that tripped the cell<frontier guard.  Every control below (cell
    /// <frontier, bounds, stale snapshot, max_t) stays active within the new request; only the frontier and the
    /// speculative journal are reset, and the arm is re-armed healthy because the new request starts from a fresh
    /// drafter K/V boundary, not from a laundered error.
    void begin_request(int64_t frontier) {
        if (frontier < 0 || frontier > max_cells_) { healthy_ = false; return; }
        frontier_ = frontier;
        journal_.clear();
        healthy_ = true;
    }

    /// Record that the drafter appended K/V at `cell` (speculative until its window commits).  An append below
    /// the committed frontier is incoherent (a committed cell cannot be re-drafted) and marks the arm unhealthy.
    void record_append(int64_t cell) {
        if (cell < 0 || cell >= max_cells_ || cell < frontier_) { healthy_ = false; return; }
        journal_.push_back((int32_t) cell);
        if (journal_.size() > max_t_) healthy_ = false;   // a window cannot draft more than max_t rows
    }

    /// The window committed `accepted` rows: the frontier advances; retired entries fall below it.  A snapshot
    /// whose frontier is not the current one is stale (no active window at that frontier) and is refused.
    void commit_window(const DraftKvSnapshot& snap, int accepted) {
        if (snap.frontier != frontier_) { healthy_ = false; return; }
        if (accepted < 0 || frontier_ + accepted > max_cells_) { healthy_ = false; return; }
        frontier_ += accepted;
        journal_.clear();   // accepted rows retire (below the frontier); rejected drafts are dropped and will be
                            // re-drafted from the frontier by the next window - none survive as speculative
    }

    /// The window was rejected (or committed fewer than drafted): return to the snapshot frontier and drop the
    /// speculative entries this window added, so no speculative K/V survives above the restored frontier.
    void rollback_window(const DraftKvSnapshot& snap) {
        if (snap.journal_len > journal_.size()) { healthy_ = false; return; }
        frontier_ = snap.frontier;
        journal_.clear();   // the speculative cells this window appended are gone; re-drafted from the frontier
    }

    /// How many appended cells are still speculative (at or above the committed frontier).
    size_t speculative() const {
        size_t n = 0;
        for (int32_t c : journal_) if ((int64_t) c >= frontier_) ++n;
        return n;
    }

    int64_t frontier() const { return frontier_; }
    bool healthy() const { return healthy_; }

  private:
    void prune_() {
        journal_.erase(std::remove_if(journal_.begin(), journal_.end(),
                                      [&](int32_t c) { return (int64_t) c < frontier_; }),
                       journal_.end());
    }
    int64_t max_cells_;
    size_t max_t_;
    int64_t frontier_ = 0;
    std::vector<int32_t> journal_;
    bool healthy_ = true;
};

}  // namespace core
}  // namespace strata
