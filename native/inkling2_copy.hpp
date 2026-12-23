#pragma once

// History copy drafts for Inkling 2 decode. A step first looks for an earlier span of the
// session that repeats the newest committed tokens and verifies the tokens that followed it.
// Without a match the step keeps its DSpark drafts. The target verifies every copied row, so a
// copy only changes how many tokens a step commits.

#include "deepseek41.hpp"
#include "flash_mtp.hpp"
#include "inkling2.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

namespace vf::inkling2 {

inline constexpr int kInkling2MaxCopyDrafts = 7;

// Drafts one lane can copy. Attention reads the global pages once per eight query rows, so a
// ninth row would add a full pass, and a cohort shares 16 rows. Above 256K context the fourth
// draft needs over three times the pass rate of the first two to pay for its row.
inline constexpr int inkling2_copy_cap(int position, int active_lanes) noexcept {
    const int cap = std::min(kInkling2MaxCopyDrafts, 16 / std::max(1, active_lanes) - 1);
    return position < kInkling2DsparkLongContextPos ? cap : std::min(3, cap);
}

struct Inkling2CopyStats {
    uint64_t steps = 0;
    uint64_t draft_tokens = 0;
    uint64_t accepted = 0;
    uint64_t committed = 0;
};

class Inkling2CopyDraft {
public:
    static constexpr size_t kConfirmedPrefix = 12;
    static constexpr size_t kStrongPrefix = 20;

    // Tokens a match must confirm before it replaces DSpark. A head that lands most of its
    // drafts gives way only to a longer match.
    size_t confirmed_prefix() const { return pass_rate_ >= 0.7f ? kStrongPrefix : kConfirmedPrefix; }

    // Drop the history and continue at trunk position `position`.
    void restart(int64_t position) {
        history_.reset();
        window_ = {};
        pass_rate_ = 0.0f;
        base_ = position;
    }

    // Load the committed tokens of a restored session that ends at trunk position `position`.
    void restore(std::span<const uint32_t> tokens, int64_t position) {
        const auto kept = tokens.last(std::min(tokens.size(), static_cast<size_t>(flash_mtp::CopyHistory::window)));
        restart(position - static_cast<int64_t>(kept.size()));
        history_.append(kept);
    }

    void append(std::span<const uint32_t> tokens) { history_.append(tokens); }

    // Write up to `limit` drafts that follow `token` and return their count. A history that
    // misses trunk inputs, such as image rows, proposes nothing.
    template<class Stops>
    int propose(uint32_t token, int64_t position, int limit, std::span<int32_t> out, Stops&& stops) {
        // The caller commits trunk rows before `append`, so allocate here.
        history_.prepare_append();
        if (limit <= 0 || base_ + history_.length() != position || !window_.unanchored_prefix(1)) return 0;
        std::array<uint32_t, kInkling2MaxCopyDrafts> drafts{};
        const int count = history_.propose_unanchored(token, limit, std::span<uint32_t>(drafts),
                                                      std::forward<Stops>(stops), confirmed_prefix());
        std::copy_n(drafts.begin(), count, out.begin());
        return count;
    }

    // Record a verified step. `copied` is zero when DSpark supplied the `drafted` rows.
    void settle(int copied, int drafted, int accepted) {
        window_.settle(copied, accepted, copied > 0);
        if (copied > 0) {
            ++stats.steps;
            stats.draft_tokens += static_cast<uint64_t>(copied);
            stats.accepted += static_cast<uint64_t>(accepted);
        } else if (drafted > 0) {
            pass_rate_ += (static_cast<float>(accepted) / static_cast<float>(drafted) - pass_rate_) * 0.25f;
        }
    }

    Inkling2CopyStats stats;

private:
    flash_mtp::CopyHistory history_{3};
    int64_t base_ = 0;  // Trunk position of the first history token.
    dsv41::CopyDraftWindow window_;
    float pass_rate_ = 0.0f;  // Moving share of DSpark drafts that the target accepts.
};

}  // namespace vf::inkling2
