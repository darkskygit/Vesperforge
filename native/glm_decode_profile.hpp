#pragma once

#include "precision.hpp"

#include <cstdint>

namespace vf::glm_decode_profile {

// Rust parses the VESPERFORGE_GLM_* and MLX_ENABLE_TF32 variables into the call's routing.
using Override = precision::Override;

inline constexpr uint32_t width_one = 1u << 1;
inline constexpr uint32_t width_two = 1u << 2;
inline constexpr uint32_t width_three = 1u << 3;
inline constexpr uint32_t width_four = 1u << 4;
inline constexpr uint32_t width_five = 1u << 5;
inline constexpr uint32_t width_six = 1u << 6;
inline constexpr uint32_t width_seven = 1u << 7;
inline constexpr uint32_t width_eight = 1u << 8;
inline constexpr uint32_t wide_batch = width_five | width_six | width_seven | width_eight;
inline constexpr uint32_t router_supported = width_one | width_two | width_three | width_four | wide_batch;
inline constexpr uint32_t routed_supported = width_two | width_three | width_four | wide_batch;
inline constexpr uint32_t router_default = router_supported;
inline constexpr uint32_t routed_default = routed_supported;
inline constexpr uint32_t hc_mix_supported = width_one | width_two | width_three | width_four;

inline bool exact_fp32() {
    return precision::current().glm_exact_fp32();
}

inline constexpr uint32_t choose(Override flag, uint32_t defaults, uint32_t supported) {
    if (flag == Override::disabled) {
        return 0;
    }
    return flag == Override::enabled ? supported : defaults;
}

inline uint32_t router_widths() {
    return choose(precision::current().routing.glm_decode_router, router_default, router_supported);
}

inline uint32_t routed_widths() {
    return choose(precision::current().routing.glm_batch_routed_moe, routed_default, routed_supported);
}

// Width two co-launches each lane's Q8 shared expert inside the routed grid (+2.5%).
// Width four supports explicit opt-in (`VESPERFORGE_GLM_DECODE_BATCH_SHARED_MOE=1`)
// but defaults off because `row_exact_qmv` reads the shared expert weights once across
// four lanes instead of four times (+10.6% TG on M5 Ultra).
inline constexpr uint32_t shared_moe_default = width_two;
inline constexpr uint32_t shared_moe_supported = width_two | width_four;

inline uint32_t shared_moe_widths() {
    const auto widths = choose(precision::current().routing.glm_batch_shared_moe,
                               shared_moe_default, shared_moe_supported);
    return exact_fp32() ? widths : 0;
}

inline uint32_t hc_mix_widths() {
    const auto widths = choose(precision::current().routing.glm_hc_mix, hc_mix_supported, hc_mix_supported);
    return exact_fp32() ? widths : 0;
}

inline uint32_t hc_mix_batch_widths() {
    const auto widths = choose(precision::current().routing.glm_hc_mix_batch,
                               width_two | width_three | width_four,
                               width_two | width_three | width_four);
    return hc_mix_widths() & widths;
}

// Decode kernels. Each route still passes its own live bitwise probe before use.
inline constexpr uint32_t v2_supported = width_one | width_two | width_three | width_four;

inline uint32_t hc_v2_widths() {
    const auto widths = choose(precision::current().routing.glm_decode_hc_v2, v2_supported, v2_supported);
    return hc_mix_widths() != 0 ? widths : 0;
}

inline uint32_t kda_v2_widths() {
    const auto widths = choose(precision::current().routing.glm_decode_kda_v2, v2_supported, v2_supported);
    return exact_fp32() ? widths : 0;
}

inline uint32_t moe_v2_widths() {
    const auto widths = choose(precision::current().routing.glm_decode_moe_v2, v2_supported, v2_supported);
    return exact_fp32() ? widths : 0;
}

inline bool allows(uint32_t widths, int width) {
    return width >= 1 && width <= 8 && (widths & (1u << width)) != 0;
}

}  // namespace vf::glm_decode_profile
