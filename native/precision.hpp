#pragma once

// Precision plans, exact kernel routing and readout health.
//
// Rust owns the policy (src/precision.rs). It resolves a request to a `Plan`, parses the
// exact-preserving kernel switches from the environment once per model (`Routing`) and
// passes both through the `_p` FFI entry points. Native code reads them from the scoped
// per-call `Context` and never latches process state with getenv or function statics.

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <utility>
#include <stdexcept>
#include <string>

#include <mlx/mlx.h>

namespace vf::precision {

using Plan = uint32_t;

inline constexpr Plan exact = 0;

// C class: compute precision. May act in prefill and decode.
inline constexpr Plan c_tf32_prefill = 1u << 0;
inline constexpr Plan c_qwen_wide_m4 = 1u << 1;
inline constexpr Plan c_flash_wide_qmv = 1u << 2;
inline constexpr Plan c_glm_indexed_nax_long = 1u << 3;
inline constexpr Plan c_moss_d1c = 1u << 4;
inline constexpr Plan c_bailing_prefill = 1u << 5;
inline constexpr Plan c_ernie55_prefill = 1u << 6;
inline constexpr Plan c_qwen_dflash_qmm = 1u << 7;
inline constexpr Plan c_verify_nax_qmv = 1u << 20;
inline constexpr Plan c_verify_nax_sdpa = 1u << 21;
inline constexpr Plan c_ds41_prefill = 1u << 22;
inline constexpr Plan c_verify_nax_qmv_g32 = 1u << 23;
inline constexpr Plan c_ds41_verify_nax = 1u << 25;
inline constexpr Plan c_ds41_sparse_decode_nax = 1u << 26;
inline constexpr Plan ds41_decode_nax = c_ds41_verify_nax | c_ds41_sparse_decode_nax;
// K class: cache shadows and prefill activation quantization.
inline constexpr Plan k_qwen_kv_q8 = 1u << 8;
inline constexpr Plan k_ds41_prefill_int8 = 1u << 10;
inline constexpr Plan ds41_prefill_nax = c_ds41_prefill | k_ds41_prefill_int8;
// W class: hot weight overlays. Decode only.
inline constexpr Plan w_hot_hi6 = 1u << 12;
inline constexpr Plan w_hot_hi4 = 1u << 13;
inline constexpr Plan w_hot_hi5 = 1u << 14;

inline constexpr Plan c_mask = 0x06f0'00ffu;
inline constexpr Plan k_mask = 0x0000'0f00u;
inline constexpr Plan w_mask = 0x000f'f000u;
inline constexpr Plan fast_mask = 0x7100'0000u;
inline constexpr Plan decode_only = k_qwen_kv_q8 | w_mask | c_qwen_wide_m4 | c_flash_wide_qmv |
    c_qwen_dflash_qmm | c_verify_nax_qmv | c_verify_nax_sdpa | c_verify_nax_qmv_g32 | ds41_decode_nax;
inline constexpr Plan prefill_only = c_tf32_prefill | c_glm_indexed_nax_long | c_bailing_prefill |
    c_ernie55_prefill | c_ds41_prefill | k_ds41_prefill_int8;
inline constexpr Plan known = c_tf32_prefill | c_qwen_wide_m4 | c_flash_wide_qmv |
    c_glm_indexed_nax_long | c_moss_d1c | c_bailing_prefill | c_ernie55_prefill |
    c_qwen_dflash_qmm | c_verify_nax_qmv | c_verify_nax_sdpa | c_ds41_prefill |
    c_verify_nax_qmv_g32 | ds41_decode_nax |
    k_qwen_kv_q8 | k_ds41_prefill_int8 |
    w_hot_hi6 | w_hot_hi5 | w_hot_hi4;

inline void check(Plan plan) {
    if ((plan & ~known) != 0) {
        throw std::invalid_argument("precision plan has unknown bits " + std::to_string(plan & ~known));
    }
    const Plan hot = plan & (w_hot_hi6 | w_hot_hi5 | w_hot_hi4);
    if ((hot & (hot - 1)) != 0) {
        throw std::invalid_argument("precision plan selects two hot weight overlays");
    }
    if ((plan & (c_verify_nax_qmv | c_verify_nax_qmv_g32)) && (plan & (c_qwen_wide_m4 | c_flash_wide_qmv | w_mask))) {
        throw std::invalid_argument("NAX verify QMV conflicts with wide QMV and hot weight overlays");
    }
}

// The NAX verify projection bit that admits affine weights with this group size. Groups of 32
// take their own explicit candidate bit, so no certified plan reaches them.
inline constexpr Plan nax_verify_qmv_bit(int group_size) {
    return group_size == 32 ? c_verify_nax_qmv_g32 : c_verify_nax_qmv;
}

enum class Phase : uint8_t { prefill, decode };

inline constexpr Plan for_phase(Plan plan, Phase phase) {
    return phase == Phase::prefill ? plan & ~decode_only : plan & ~prefill_only;
}
static_assert((prefill_only & decode_only) == 0);
static_assert(for_phase(c_tf32_prefill | c_glm_indexed_nax_long, Phase::prefill) ==
              (c_tf32_prefill | c_glm_indexed_nax_long));
static_assert(for_phase(c_tf32_prefill | c_glm_indexed_nax_long, Phase::decode) == exact);
static_assert(for_phase(c_tf32_prefill | c_glm_indexed_nax_long | k_qwen_kv_q8, Phase::decode) == k_qwen_kv_q8);
static_assert(for_phase(k_ds41_prefill_int8, Phase::prefill) == k_ds41_prefill_int8);
static_assert(for_phase(k_ds41_prefill_int8, Phase::decode) == exact);
static_assert(for_phase(ds41_prefill_nax, Phase::prefill) == ds41_prefill_nax);
static_assert(for_phase(ds41_prefill_nax, Phase::decode) == exact);

enum class Override : uint8_t { automatic = 0, disabled = 1, enabled = 2 };

// Mirrors `KernelRouting` in src/precision.rs. Each field keeps the default of the
// environment variable it replaces when it is `automatic`.
struct Routing {
    Override row_exact_qmv = Override::automatic;        // default on for Qwen and Flash
    Override gdn_decode_fused = Override::automatic;     // default on
    Override gdn_prefill_prework = Override::automatic;  // default on
    Override gdn_tb12 = Override::automatic;             // default on
    Override gdn_tb12_verify = Override::automatic;      // default off
    Override glm_decode_router = Override::automatic;
    Override glm_batch_routed_moe = Override::automatic;
    Override glm_batch_shared_moe = Override::automatic;
    Override glm_hc_mix = Override::automatic;
    Override glm_hc_mix_batch = Override::automatic;
    Override tf32 = Override::automatic;  // automatic: force FP32 on GLM paths
    Override glm_decode_hc_v2 = Override::automatic;   // default on after its live probe
    Override glm_decode_kda_v2 = Override::automatic;  // default on after its live probe
    Override glm_decode_moe_v2 = Override::automatic;  // default on after its live probe
    uint8_t reserved[2] = {};
};
static_assert(sizeof(Routing) == 16 && alignof(Routing) == 1);

inline constexpr bool on(Override value, bool fallback) {
    return value == Override::automatic ? fallback : value == Override::enabled;
}

// Device-side readout summary of one lane. Mirrors `VfHealth` in src/precision.rs.
struct Health {
    float top1_logit;
    float margin;
    float lse;
    uint8_t finite;
    uint8_t reserved[3];
};
static_assert(sizeof(Health) == 16 && alignof(Health) == 4);

struct Context {
    Plan plan = exact;
    Phase phase = Phase::decode;
    Routing routing{};
    // Optional per-lane readout summaries. When set, readout reports non-finite lanes
    // through `Health::finite` instead of failing the whole call.
    Health* health = nullptr;
    size_t health_lanes = 0;
    // Optional device scores capture for same-process plan comparison.
    std::optional<mlx::core::array>* scores = nullptr;
    // Monotonic instance generation of the active model (0 in standalone probes).
    uint64_t model_generation = 0;

    bool default_row_exact_qmv = false;

    Plan effective() const { return for_phase(plan, phase); }
    bool has(Plan bit) const { return (effective() & bit) == bit; }

    bool row_exact_qmv() const {
        return on(routing.row_exact_qmv, default_row_exact_qmv) && mlx::core::default_device() == mlx::core::Device::gpu;
    }
    bool gdn_decode_fused() const { return on(routing.gdn_decode_fused, true); }
    bool gdn_prefill_prework() const { return on(routing.gdn_prefill_prework, true); }
    bool gdn_tb12() const { return on(routing.gdn_tb12, true); }
    bool gdn_tb12_verify() const { return on(routing.gdn_tb12_verify, false); }

    // GLM keeps exact FP32 selector arithmetic unless MLX TF32 was requested explicitly or
    // a certified plan enables TF32 for prefill.
    bool tf32_prefill() const {
        return phase == Phase::prefill && has(c_tf32_prefill);
    }
    bool glm_exact_fp32() const {
        return routing.tf32 != Override::enabled && !tf32_prefill();
    }
};

namespace detail {
inline thread_local const Context* active = nullptr;
// Routing of the most recent call on this thread, for counters read after the call.
inline thread_local Routing last_routing{};
inline const Context& fallback() {
    static const Context context{};
    return context;
}
}  // namespace detail

// The context of the FFI call in progress on this thread. Without a scope (unit tests that
// call kernels directly) it is the exact plan with every route at its default.
inline const Context& current() {
    return detail::active ? *detail::active : detail::fallback();
}

class Scope {
public:
    explicit Scope(Context context) : context_(context), previous_(detail::active) {
        check(context_.plan);
        detail::active = &context_;
        detail::last_routing = context_.routing;
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() { detail::active = previous_; }

    const Context& context() const { return context_; }

private:
    Context context_;
    const Context* previous_;
};

// Exact decode context with the routing of the most recent call, for policy reports.
inline Context reporting_context() {
    Context context;
    context.routing = detail::last_routing;
    return context;
}

// Key fused expert bindings and other plan-derived caches by the knobs that change
// weights or compute. Exact and every plan without such knobs share one entry.
inline constexpr Plan cache_key(Plan plan) {
    return plan & ((c_mask & ~(c_verify_nax_qmv | c_verify_nax_sdpa | c_verify_nax_qmv_g32 | ds41_decode_nax)) | w_mask);
}

// Plan-keyed cache of derived bindings (fused expert plans). Entries keep stable addresses,
// so switching plans between ticks never rebuilds or invalidates an earlier entry.
template<class T>
class PlanCache {
public:
    template<class Make>
    const std::optional<T>& get(Plan plan, Make&& make) {
        const auto key = cache_key(plan);
        for (const auto& [entry_key, value] : entries_) {
            if (entry_key == key) {
                return value;
            }
        }
        entries_.emplace_back(key, make());
        return entries_.back().second;
    }

    size_t size() const { return entries_.size(); }

private:
    std::deque<std::pair<Plan, std::optional<T>>> entries_;
};

}  // namespace vf::precision
