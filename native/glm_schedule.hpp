#pragma once

#include "stream_sync.hpp"
#include "text_weights.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vf::glm_schedule {

struct Counts {
    uint64_t decode_steps = 0;
    uint64_t sparse_sync = 0;
    uint64_t sparse_deferred = 0;
    uint64_t layer_sync = 0;
    uint64_t layer_async = 0;
    uint64_t readout_sync = 0;
    uint64_t cache_roots = 0;
    uint64_t cache_verified = 0;
};

inline thread_local Counts counts;

enum class Root { conv, recurrent, latent, pools, keys_tail, gate_tail, count };

struct RootAudit {
    std::array<uint64_t, static_cast<size_t>(Root::count)> submitted{};
    std::array<uint64_t, static_cast<size_t>(Root::count)> verified{};
    uint64_t final_layers = 0;
    uint64_t final_roots = 0;
    uint64_t final_verified = 0;
    uint64_t dense_pools = 0;
    uint64_t dense_pools_verified = 0;
};

inline thread_local RootAudit root_audit;

class Decode {
public:
    // Flag bits are defined by the Rust GLM session.
    explicit Decode(uint32_t flags, unsigned async_interval)
        : defer_sparse_((flags & 1) && mx::default_device() == mx::Device::gpu),
          grouped_((flags & 2) && mx::default_device() == mx::Device::gpu),
          verify_(flags & 4), fused_moe_((flags & 8) && mx::default_device() == mx::Device::gpu),
          verify_moe_(flags & 16),
          fused_hc_((flags & 32) && mx::default_device() == mx::Device::gpu),
          fused_kda_((flags & 64) && mx::default_device() == mx::Device::gpu),
          verify_g6_(flags & 128), early_(flags & early_eval_flag),
          async_interval_(async_interval) {
        ++counts.decode_steps;
    }

    // Flag bit 8: front-loaded submission. While the host still builds layer 1 the GPU
    // idles, so with an interval of at least four the first groups submit after layers
    // 1, 2, 4 and 6, then every interval layers (6 + k * interval): 1, 2, 4, 6, 14, 22,
    // 30, 38 for 45 layers at interval 8. The uniform schedule submits at multiples of
    // the interval. Submission only moves evaluation earlier; it never changes values.
    static constexpr uint32_t early_eval_flag = 1u << 8;

    bool early() const { return early_ && async_interval_ >= 4; }

    bool should_submit(int done, int layers) const {
        if (done <= 0 || done >= layers || async_interval_ == 0) {
            return false;
        }
        if (!early()) {
            return static_cast<unsigned>(done) % async_interval_ == 0;
        }
        if (done == 1 || done == 2 || done == 4 || done == 6) {
            return true;
        }
        return done > 6 && static_cast<unsigned>(done - 6) % async_interval_ == 0;
    }

    // The last submission point before `layers` (0 when none): layers from it on
    // form the final group read out with the logits.
    int last_submit(int layers) const {
        for (int done = layers - 1; done > 0; --done) {
            if (should_submit(done, layers)) {
                return done;
            }
        }
        return 0;
    }

    bool defer_sparse() const { return defer_sparse_; }
    bool grouped() const { return grouped_; }
    bool verify() const { return verify_; }
    bool fused_moe() const { return fused_moe_; }
    bool verify_moe() const { return verify_moe_; }
    bool fused_hc() const { return fused_hc_; }
    bool fused_kda() const { return fused_kda_; }
    bool verify_g6() const { return verify_g6_; }
    std::vector<Array>& roots() { return roots_; }

    void start_layer(int i, int layers) {
        if (!verify_) {
            return;
        }
        final_group_ = grouped_ && i >= last_submit(layers);
        root_audit.final_layers += final_group_;
        if (!grouped_) {
            notes_.clear();
        }
    }

    void remember(Root kind, bool dense_pool = false) {
        if (!verify_) {
            return;
        }
        notes_.push_back({kind, final_group_, dense_pool});
        ++root_audit.submitted[static_cast<size_t>(kind)];
        root_audit.final_roots += final_group_;
        root_audit.dense_pools += dense_pool;
    }

    void submit(int done, int layers, const Array& hidden) {
        if (!should_submit(done, layers)) {
            return;
        }
        std::vector<Array> dispatch;
        dispatch.reserve(roots_.size() - dispatched_ + 1);
        dispatch.push_back(hidden);
        for (auto i = dispatched_; i < roots_.size(); ++i) {
            dispatch.push_back(roots_[i]);
        }
        vf::async_eval(std::move(dispatch));
        dispatched_ = roots_.size();
        ++counts.layer_async;
    }

    void check_cache(const std::vector<Array>& roots, std::size_t first, std::size_t stop) const {
        if (!verify_) {
            return;
        }
        if (notes_.size() != stop - first) {
            throw std::runtime_error("GLM decode cache root audit differs from its pending roots");
        }
        for (auto i = first; i < stop; ++i) {
            if (!roots[i].is_available() || roots[i].has_primitive()) {
                throw std::runtime_error("GLM decode did not materialize its cache roots");
            }
            const auto& note = notes_[i - first];
            ++root_audit.verified[static_cast<size_t>(note.kind)];
            root_audit.final_verified += note.final_group;
            root_audit.dense_pools_verified += note.dense_pool;
        }
        counts.cache_verified += stop - first;
    }

    template<class... Outputs>
    void readout(const Outputs&... outputs) {
        const auto cache_count = roots_.size();
        (roots_.push_back(outputs), ...);
        mx::eval(roots_);
        check_cache(roots_, 0, cache_count);
        roots_.clear();
        notes_.clear();
        dispatched_ = 0;
        if (mx::default_device() == mx::Device::gpu) {
            // Drain Metal completion handlers so cache buffers drop to refcount 1
            // before the next decode step attempts in-place SliceUpdate donation.
            mx::synchronize();
        }
    }

    template<class... Outputs>
    void readout_span(std::span<const Array> extra, const Outputs&... outputs) {
        const auto cache_count = roots_.size();
        roots_.insert(roots_.end(), extra.begin(), extra.end());
        (roots_.push_back(outputs), ...);
        mx::eval(roots_);
        check_cache(roots_, 0, cache_count);
        roots_.clear();
        notes_.clear();
        dispatched_ = 0;
        if (mx::default_device() == mx::Device::gpu) {
            // Drain Metal completion handlers so cache buffers drop to refcount 1
            // before the next decode step attempts in-place SliceUpdate donation.
            mx::synchronize();
        }
    }

private:
    struct RootNote {
        Root kind;
        bool final_group;
        bool dense_pool;
    };

    bool defer_sparse_;
    bool grouped_;
    bool verify_;
    bool fused_moe_;
    bool verify_moe_;
    bool fused_hc_;
    bool fused_kda_;
    bool verify_g6_;
    bool early_;
    unsigned async_interval_;
    std::size_t dispatched_ = 0;
    bool final_group_ = false;
    std::vector<Array> roots_;
    std::vector<RootNote> notes_;
};

}  // namespace vf::glm_schedule
