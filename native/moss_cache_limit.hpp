#pragma once

#include <mlx/memory.h>

#include <algorithm>
#include <cstddef>
#include <mutex>
#include <optional>
#include <set>

namespace vf::moss {

// The MLX allocator is shared by all runs. Keep the smallest active limit and
// restore the latest base limit after the last run, even if runs end out of order.
class MossCacheLimit {
public:
    explicit MossCacheLimit(size_t target) {
        std::lock_guard lock(mutex_);
        const bool first = targets_.empty();
        target_ = targets_.insert(target);
        if (first) {
            // MLX has no getter. Exchanging with zero cannot raise a tighter limit.
            try {
                original_cache_limit_ = mlx::core::set_cache_limit(0);
                known_base_limit_ = original_cache_limit_;
            } catch (...) {
                targets_.erase(target_);
                throw;
            }
        }
        try {
            apply_active_limit();
        } catch (...) {
            targets_.erase(target_);
            try {
                apply_active_limit();
            } catch (...) {}
            throw;
        }
    }

    MossCacheLimit(const MossCacheLimit&) = delete;
    MossCacheLimit& operator=(const MossCacheLimit&) = delete;

    ~MossCacheLimit() {
        std::lock_guard lock(mutex_);
        targets_.erase(target_);
        try {
            apply_active_limit();
            if (targets_.empty()) {
                known_base_limit_ = original_cache_limit_;
            }
        } catch (...) {}
    }

    // Update the non-MOSS base cache limit without letting an active MossCacheLimit
    // restore a stale limit on destruction.
    static size_t exchange_base_limit(size_t limit) {
        std::lock_guard lock(mutex_);
        if (targets_.empty()) {
            const size_t previous = mlx::core::set_cache_limit(limit);
            known_base_limit_ = limit;
            return previous;
        }
        const size_t previous = original_cache_limit_;
        original_cache_limit_ = limit;
        known_base_limit_ = limit;
        apply_active_limit();
        return previous;
    }

    // Lower the base cache limit to at most `max_limit` when it is currently higher.
    static void clamp_base_limit(size_t max_limit) {
        std::lock_guard lock(mutex_);
        if (targets_.empty()) {
            if (known_base_limit_.has_value() && *known_base_limit_ <= max_limit) {
                return;
            }
            const size_t previous = mlx::core::set_cache_limit(0);
            const size_t clamped = std::min(previous, max_limit);
            mlx::core::set_cache_limit(clamped);
            known_base_limit_ = clamped;
            return;
        }
        if (original_cache_limit_ > max_limit) {
            original_cache_limit_ = max_limit;
            known_base_limit_ = max_limit;
            apply_active_limit();
        }
    }

private:
    static void apply_active_limit() {
        const size_t limit = targets_.empty()
            ? original_cache_limit_
            : std::min(original_cache_limit_, *targets_.begin());
        mlx::core::set_cache_limit(limit);
    }

    inline static std::mutex mutex_;
    inline static std::multiset<size_t> targets_;
    inline static size_t original_cache_limit_ = 0;
    inline static std::optional<size_t> known_base_limit_;
    std::multiset<size_t>::iterator target_;
};

}  // namespace vf::moss
