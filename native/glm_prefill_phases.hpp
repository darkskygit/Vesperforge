#pragma once

#include "text_weights.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace vf::glm_prefill_phases {

enum Kind {
    hc,
    kda_proj,
    kda_scan,
    kda_out,
    mla_proj,
    mla_absorb_q,
    mla_score,
    mla_radix,
    mla_sdpa,
    mla_absorb_v,
    mla_attn,
    mla_out,
    dense,
    router,
    moe_sort,
    moe_gate_up,
    moe_down,
    moe_wsum,
    routed,
    shared,
    count
};

inline constexpr const char* names[count] = {
    "hc",           "kda_proj",  "kda_scan",  "kda_out",    "mla_proj",
    "mla_absorb_q", "mla_score", "mla_radix", "mla_sdpa",   "mla_absorb_v",
    "mla_attn",     "mla_out",   "dense",     "router",     "moe_sort",
    "moe_gate_up",  "moe_down",  "moe_wsum",  "routed",     "shared",
};

inline bool env_enabled() {
    static const bool on = [] {
        const auto* v = std::getenv("VESPERFORGE_GLM_PREFILL_PHASES");
        return v && std::string_view(v) == "1";
    }();
    return on;
}

inline thread_local int pause_depth = 0;

inline bool enabled() {
    return env_enabled() && pause_depth == 0;
}

struct ScopedPause {
    bool active = env_enabled();
    ScopedPause() {
        if (active) {
            ++pause_depth;
        }
    }
    ~ScopedPause() {
        if (active) {
            --pause_depth;
        }
    }
    ScopedPause(const ScopedPause&) = delete;
    ScopedPause& operator=(const ScopedPause&) = delete;
};

struct MoeStats {
    uint64_t layers = 0;
    uint64_t gate_max_tiles = 0;
    uint64_t gate_active_tiles = 0;
    uint64_t down_max_tiles = 0;
    uint64_t down_active_tiles = 0;
    uint64_t empty_experts = 0;
    uint64_t total_experts = 0;
    uint64_t gate_tail_tiles = 0;
    uint64_t gate_tail_waste = 0;
    uint64_t down_tail_tiles = 0;
    uint64_t down_tail_waste = 0;
    std::string gate_plan;
    std::string down_plan;
};

inline thread_local std::array<double, count> ms{};
inline thread_local MoeStats moe_stats{};
inline thread_local std::chrono::steady_clock::time_point mark;
inline thread_local bool mark_set = false;

inline void sync() {
    mx::synchronize();
}

inline void reset() {
    ms = {};
    moe_stats = {};
    sync();
    mark = std::chrono::steady_clock::now();
    mark_set = true;
}

// Ends the phase that started at the last mark: evaluates `done`, charges the
// elapsed time to `kind` and restarts the clock.
template <class... A>
inline void charge(Kind kind, const A&... done) {
    if (!enabled()) {
        return;
    }
    std::vector<Array> roots{done...};
    mx::eval(roots);
    sync();
    const auto now = std::chrono::steady_clock::now();
    if (mark_set) {
        ms[kind] += std::chrono::duration<double, std::milli>(now - mark).count();
    }
    mark = now;
    mark_set = true;
}

inline void charge_all(Kind kind, std::vector<Array> roots) {
    if (!enabled()) {
        return;
    }
    mx::eval(roots);
    sync();
    const auto now = std::chrono::steady_clock::now();
    if (mark_set) {
        ms[kind] += std::chrono::duration<double, std::milli>(now - mark).count();
    }
    mark = now;
    mark_set = true;
}

inline void accumulate_moe_tiles(const Array& tiles, const Array& count, int max_tiles, int bm,
                                 int experts, std::string plan_name, bool is_gate,
                                 MoeStats& stats) {
    const uint32_t active =
        std::min<uint32_t>(count.data<uint32_t>()[0], static_cast<uint32_t>(max_tiles));
    const uint32_t* ptr = tiles.data<uint32_t>();
    uint64_t tail_tiles = 0;
    uint64_t tail_waste = 0;
    if (is_gate) {
        std::vector<uint8_t> seen(static_cast<std::size_t>(experts), 0);
        for (uint32_t t = 0; t < active; ++t) {
            const uint32_t expert = ptr[t * 4 + 1];
            const uint32_t rows = ptr[t * 4 + 2];
            if (expert < static_cast<uint32_t>(experts)) {
                seen[expert] = 1;
            }
            if (rows < static_cast<uint32_t>(bm)) {
                ++tail_tiles;
                tail_waste += static_cast<uint32_t>(bm) - rows;
            }
        }
        uint64_t used = 0;
        for (uint8_t s : seen) {
            used += s;
        }
        ++stats.layers;
        stats.gate_max_tiles += static_cast<uint64_t>(max_tiles);
        stats.gate_active_tiles += active;
        stats.empty_experts += static_cast<uint64_t>(experts) - used;
        stats.total_experts += static_cast<uint64_t>(experts);
        stats.gate_tail_tiles += tail_tiles;
        stats.gate_tail_waste += tail_waste;
        stats.gate_plan = std::move(plan_name);
    } else {
        for (uint32_t t = 0; t < active; ++t) {
            const uint32_t rows = ptr[t * 4 + 2];
            if (rows < static_cast<uint32_t>(bm)) {
                ++tail_tiles;
                tail_waste += static_cast<uint32_t>(bm) - rows;
            }
        }
        stats.down_max_tiles += static_cast<uint64_t>(max_tiles);
        stats.down_active_tiles += active;
        stats.down_tail_tiles += tail_tiles;
        stats.down_tail_waste += tail_waste;
        stats.down_plan = std::move(plan_name);
    }
}

inline void record_moe_tiles(const Array& tiles, const Array& count, int max_tiles, int bm,
                             int experts, std::string plan_name, bool is_gate) {
    if (!enabled()) {
        return;
    }
    accumulate_moe_tiles(tiles, count, max_tiles, bm, experts, std::move(plan_name), is_gate,
                         moe_stats);
    mark = std::chrono::steady_clock::now();
}

} // namespace vf::glm_prefill_phases
