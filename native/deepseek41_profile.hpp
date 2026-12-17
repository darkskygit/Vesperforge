#pragma once

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace vf::dsv41 {

enum class ProfilePhase {
    attn_dense, kv_append, swa_write, indexer_query, indexer_dequant, indexer_score_topk, sparse_attn,
    moe_router, moe_take, moe_w13, moe_w2, moe_shared,
    engram_wait, engram_merge, pool_resize, dspark_draft, lm_head, sync_eval, count,
};

inline constexpr std::array profile_phase_names{
    "attn_dense", "kv_append", "swa_write", "indexer_query", "indexer_dequant", "indexer_score_topk", "sparse_attn",
    "moe_router", "moe_take", "moe_w13", "moe_w2", "moe_shared",
    "engram_wait", "engram_merge", "pool_resize", "dspark_draft", "lm_head", "sync_eval",
};
static_assert(profile_phase_names.size() == static_cast<size_t>(ProfilePhase::count));

inline bool profile_enabled() {
    // VESPERFORGE_DSV41_PROFILE=1 measures synchronous phase boundaries for new sessions.
    const char* env = std::getenv("VESPERFORGE_DSV41_PROFILE");
    return env && std::strcmp(env, "1") == 0;
}

inline size_t count_unique_experts(std::span<const uint32_t> ids, std::span<uint64_t> seen) {
    std::fill(seen.begin(), seen.end(), 0);
    size_t count = 0;
    for (uint32_t id : ids) {
        const size_t word = id / 64;
        if (word >= seen.size()) continue;
        const uint64_t mask = uint64_t{1} << (id % 64);
        count += (seen[word] & mask) == 0;
        seen[word] |= mask;
    }
    return count;
}

struct ProfileTotals {
    std::array<double, profile_phase_names.size()> ms{};
    double wall_ms = 0;
    double encoder_ms = 0;
    double decoder_ms = 0;
    uint64_t prompt_tokens = 0;
    uint64_t chunk_count = 0;
    uint64_t cone_replay_rows = 0;
    uint64_t cone_replay_layer_rows = 0;
    uint64_t steps = 0;
    uint64_t total_verify_rows = 0;
    uint64_t committed_tokens = 0;
    uint64_t accepted_tokens = 0;
    uint64_t draft_tokens = 0;
    uint64_t unique_experts = 0;
    uint64_t routed_layers = 0;
    size_t max_width = 0;

    void merge(const ProfileTotals& other);
    std::string json(bool prefill, int prefill_chunk_rows, bool dspark_loaded) const;

    double& phase(ProfilePhase phase) { return ms[static_cast<size_t>(phase)]; }
};

class ProfileRun {
public:
    ProfileRun(bool prefill, int prefill_chunk_rows, bool dspark_loaded)
        : prefill_(prefill), prefill_chunk_rows_(prefill_chunk_rows), dspark_loaded_(dspark_loaded) {}
    ~ProfileRun();

    // A shared dispatch belongs to all of its lanes. Merge their active runs once.
    static void join(std::shared_ptr<ProfileRun>& run, std::shared_ptr<ProfileRun>& lane);
    void add(const ProfileTotals& totals);

private:
    static std::shared_ptr<ProfileRun> root(std::shared_ptr<ProfileRun> run);
    std::shared_ptr<ProfileRun> parent_;
    ProfileTotals totals_;
    bool prefill_;
    int prefill_chunk_rows_;
    bool dspark_loaded_;
};

using ProfileClock = std::chrono::steady_clock;

class ProfileTimer {
public:
    explicit ProfileTimer(double* ms) : ms_(ms) {
        if (ms_) start_ = ProfileClock::now();
    }
    ~ProfileTimer() {
        if (ms_) *ms_ += std::chrono::duration<double, std::milli>(ProfileClock::now() - start_).count();
    }
    ProfileTimer(const ProfileTimer&) = delete;
    ProfileTimer& operator=(const ProfileTimer&) = delete;

private:
    double* ms_;
    ProfileClock::time_point start_;
};

class ProfileScope {
public:
    ProfileScope(std::shared_ptr<ProfileRun> run, bool prefill, bool instrument = true);
    ~ProfileScope();
    ProfileScope(const ProfileScope&) = delete;
    ProfileScope& operator=(const ProfileScope&) = delete;

    void routed_experts(const mlx::core::array& ids, int experts);
    bool prefill() const { return prefill_; }

    ProfileTotals totals;

private:
    std::shared_ptr<ProfileRun> run_;
    ProfileScope* previous_;
    bool prefill_;
    std::vector<uint64_t> seen_experts_;
    ProfileClock::time_point start_ = ProfileClock::now();
};

inline thread_local ProfileScope* active_profile = nullptr;

template <class... Arrays>
inline void profile_eval(ProfilePhase phase, const Arrays&... arrays) {
    if (auto* profile = active_profile) {
        ProfileTimer timer(&profile->totals.phase(phase));
        mlx::core::eval(arrays...);
    }
}

template <class... Arrays>
inline void profile_materialize(const Arrays&... arrays) {
    if (active_profile) mlx::core::eval(arrays...);
}

}  // namespace vf::dsv41
