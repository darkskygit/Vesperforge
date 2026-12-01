// Does one causal two-query SDPA over [0, L + 2) equal two one-query SDPA
// calls over [0, L + 1) and [0, L + 2) bit for bit? The MTP verification uses
// the split form unless VESPERFORGE_MTP_PAIR_SDPA=causal. Run this check on
// the target GPU before switching. Shapes follow Qwen3.8-27B full attention:
// 24 query heads, 4 KV heads, head_dim 256, BF16, inside a larger KV buffer.
//
//   c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_qwen27_pair_sdpa.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o target/native_qwen27_pair_sdpa

#include <mlx/mlx.h>

#include <chrono>
#include <cstdio>
#include <vector>

namespace mx = mlx::core;

namespace {
constexpr int heads = 24, kv_heads = 4, dim = 256;

mx::array attend(const mx::array& q, const mx::array& k, const mx::array& v, const char* mask) {
    auto out = mx::fast::scaled_dot_product_attention(
        mx::expand_dims(mx::transpose(q, {1, 0, 2}), 0), mx::expand_dims(k, 0),
        mx::expand_dims(v, 0), 1.0f / 16.0f, -1, mask);
    return mx::transpose(mx::squeeze(out, 0), {1, 0, 2});
}

mx::array split(const mx::array& q, const mx::array& keys, const mx::array& values, int past) {
    std::vector<mx::array> rows;
    for (int row = 0; row < 2; ++row) {
        const int end = past + row + 1;
        rows.push_back(attend(mx::slice(q, {row, 0, 0}, {row + 1, heads, dim}),
                              mx::slice(keys, {0, 0, 0}, {kv_heads, end, dim}),
                              mx::slice(values, {0, 0, 0}, {kv_heads, end, dim}), ""));
    }
    return mx::concatenate(rows, 0);
}

mx::array fused(const mx::array& q, const mx::array& keys, const mx::array& values, int past) {
    return attend(q, mx::slice(keys, {0, 0, 0}, {kv_heads, past + 2, dim}),
                  mx::slice(values, {0, 0, 0}, {kv_heads, past + 2, dim}), "causal");
}

template<class F>
double milliseconds(F&& f, int repeats) {
    mx::eval(f());
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; ++i) {
        mx::eval(f());
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() /
           repeats;
}
}

int main() {
    mx::set_default_device(mx::Device::gpu);
    bool all_equal = true;
    for (const int past : {255, 1023, 4095, 8191, 16383, 65535}) {
        const int capacity = 2 * (past + 2);
        auto key = mx::random::key(static_cast<uint64_t>(past));
        auto parts = mx::random::split(key, 3);
        auto keys = mx::astype(mx::random::normal({kv_heads, capacity, dim}, mx::float32, 0.0f, 1.0f,
                                                  mx::take(parts, mx::array(0), 0)), mx::bfloat16);
        auto values = mx::astype(mx::random::normal({kv_heads, capacity, dim}, mx::float32, 0.0f, 1.0f,
                                                    mx::take(parts, mx::array(1), 0)), mx::bfloat16);
        auto q = mx::astype(mx::random::normal({2, heads, dim}, mx::float32, 0.0f, 1.0f,
                                               mx::take(parts, mx::array(2), 0)), mx::bfloat16);
        mx::eval(keys, values, q);
        auto a = split(q, keys, values, past);
        auto b = fused(q, keys, values, past);
        const bool equal = mx::all(mx::equal(mx::view(a, mx::uint16), mx::view(b, mx::uint16))).item<bool>();
        const int differing = mx::sum(mx::not_equal(mx::view(a, mx::uint16), mx::view(b, mx::uint16)))
                                  .item<int>();
        const double split_ms = milliseconds([&] { return split(q, keys, values, past); }, 20);
        const double fused_ms = milliseconds([&] { return fused(q, keys, values, past); }, 20);
        std::printf("{\"kv\":%d,\"bitwise_equal\":%s,\"differing_values\":%d,\"split_ms\":%.4f,\"causal_ms\":%.4f}\n",
                    past + 2, equal ? "true" : "false", differing, split_ms, fused_ms);
        all_equal &= equal;
    }
    std::printf("{\"status\":\"%s\"}\n", all_equal ? "equal" : "different");
    return 0;
}
