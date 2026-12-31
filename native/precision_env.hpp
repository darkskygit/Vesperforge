#pragma once

// Test and probe harnesses only. Library translation units must not include this header:
// production routing is parsed by Rust (src/precision.rs) and passed through the FFI.

#include "precision.hpp"

#include <cstdlib>
#include <string_view>

namespace vf::precision::testing {

// Same parse rules as `KernelRouting::from_lookup` in src/precision.rs.
inline Routing routing_from_env() {
    const auto read = [](const char* name) -> const char* { return std::getenv(name); };
    const auto on_if_one = [&](const char* name) {
        const auto* value = read(name);
        return !value ? Override::automatic
                      : std::string_view(value) == "1" ? Override::enabled : Override::disabled;
    };
    const auto off_if_zero = [&](const char* name) {
        const auto* value = read(name);
        return !value ? Override::automatic
                      : std::string_view(value) == "0" ? Override::disabled : Override::enabled;
    };
    const auto tristate = [&](const char* name) {
        const auto* value = read(name);
        if (value && std::string_view(value) == "0") {
            return Override::disabled;
        }
        return value && std::string_view(value) == "1" ? Override::enabled : Override::automatic;
    };
    Routing routing;
    routing.row_exact_qmv = off_if_zero("VESPERFORGE_BATCH_ROW_EXACT_QMV");
    routing.gdn_decode_fused = on_if_one("VESPERFORGE_GDN_DECODE_FUSED");
    routing.gdn_prefill_prework = off_if_zero("VESPERFORGE_FLASH_GDN_PREFILL_PREWORK");
    routing.gdn_tb12 = off_if_zero("VESPERFORGE_FLASH_GDN_TB12");
    routing.glm_decode_hc_v2 = off_if_zero("VESPERFORGE_GLM_DECODE_HC_V2");
    routing.glm_decode_kda_v2 = off_if_zero("VESPERFORGE_GLM_DECODE_KDA_V2");
    routing.glm_decode_moe_v2 = off_if_zero("VESPERFORGE_GLM_DECODE_MOE_V2");
    routing.glm_decode_router = tristate("VESPERFORGE_GLM_DECODE_ROUTER");
    routing.glm_batch_routed_moe = tristate("VESPERFORGE_GLM_DECODE_BATCH_ROUTED_MOE");
    routing.glm_batch_shared_moe = tristate("VESPERFORGE_GLM_DECODE_BATCH_SHARED_MOE");
    routing.glm_hc_mix = tristate("VESPERFORGE_GLM_HC_MIX");
    routing.glm_hc_mix_batch = tristate("VESPERFORGE_GLM_HC_MIX_BATCH");
    routing.tf32 = off_if_zero("MLX_ENABLE_TF32");
    return routing;
}

inline Context context_from_env(Plan plan = exact) {
    Context context;
    context.plan = plan;
    context.routing = routing_from_env();
    return context;
}

}  // namespace vf::precision::testing
