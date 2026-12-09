#pragma once

#include <mlx/memory.h>

#include <algorithm>
#include <cstddef>
#include <mutex>
#include <set>

namespace vf::moss {

// The MLX allocator is shared by all runs. Keep the smallest active limit and
// restore the caller's limit after the last run, even if runs end out of order.
class MossCacheLimit {
public:
    explicit MossCacheLimit(size_t target) {
        std::lock_guard lock(mutex_);
        const bool first = targets_.empty();
        target_ = targets_.insert(target);
        // MLX has no getter. Exchanging with zero cannot raise a tighter limit.
        try {
            previous_cache_limit_ = mlx::core::set_cache_limit(0);
        } catch (...) {
            targets_.erase(target_);
            throw;
        }
        if (first) {
            original_cache_limit_ = previous_cache_limit_;
        }
        try {
            apply_active_limit();
        } catch (...) {
            targets_.erase(target_);
            mlx::core::set_cache_limit(previous_cache_limit_);
            throw;
        }
    }

    MossCacheLimit(const MossCacheLimit&) = delete;
    MossCacheLimit& operator=(const MossCacheLimit&) = delete;

    ~MossCacheLimit() {
        std::lock_guard lock(mutex_);
        targets_.erase(target_);
        apply_active_limit();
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
    std::multiset<size_t>::iterator target_;
    size_t previous_cache_limit_ = 0;
};

}  // namespace vf::moss
