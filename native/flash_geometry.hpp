#pragma once

namespace vf {

struct FlashGeometry {
    int hidden_size = 2560;
    int hc_count = 4;
    int hc_lowrank = 320;
    int q_heads = 24;
    int kv_heads = 2;
    int head_dim = 256;
    int linear_k_heads = 16;
    int linear_v_heads = 48;
    int linear_head_dim = 128;
    int experts = 512;
    int top_k = 10;
    int moe_intermediate = 640;
    int shared_intermediate = 640;
    int ple_head_width = 160;

    constexpr int stream_width() const { return hidden_size * hc_count; }
    constexpr bool is_80b() const {
        return hidden_size == 2560 && hc_lowrank == 320 && q_heads == 24 &&
               kv_heads == 2 && head_dim == 256 && linear_k_heads == 16 &&
               linear_v_heads == 48 && linear_head_dim == 128 && experts == 512 &&
               moe_intermediate == 640 && ple_head_width == 160;
    }
    constexpr bool is_a3b() const {
        return hidden_size == 2048 && hc_lowrank == 256 && q_heads == 16 &&
               kv_heads == 2 && head_dim == 256 && linear_k_heads == 16 &&
               linear_v_heads == 32 && linear_head_dim == 128 && experts == 256 &&
               moe_intermediate == 512 && ple_head_width == 128;
    }
    static constexpr FlashGeometry flash_80b() { return {}; }
    static constexpr FlashGeometry qwen4_a3b() {
        return {2048, 4, 256, 16, 2, 256, 16, 32, 128, 256, 8, 512, 512, 128};
    }
};

} // namespace vf
