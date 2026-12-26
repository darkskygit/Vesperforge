// Verify bit-exact (0-ULP) parity, dispatch counters, qNaN pool poisoning, boundary guards,
// and peak memory savings for Qwen3.5 fused full-attention Q/K RMSNorm + RoPE + transpose.
// Build: clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -I$MLX/include
//        tests/native_qwen35_qk_norm_rope.cpp -L$MLX/lib -Wl,-rpath,$MLX/lib -lmlx
//        -framework Foundation -framework Metal -framework Accelerate -o build/native_qwen35_qk_norm_rope

#include "qwen35.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace mx = mlx::core;

namespace {

using vf::Array;
using vf::Weights;
namespace q35 = vf::qwen35;

constexpr auto kLayerPrefix = "language_model.model.layers.3";
constexpr auto kAttnName = "language_model.model.layers.3.self_attn";

struct EnvGuard {
    const char* name;
    bool had_old = false;
    std::string old_val;

    EnvGuard(const char* key, const char* value) : name(key) {
        if (const char* prev = std::getenv(name)) {
            had_old = true;
            old_val = prev;
        }
        if (value) {
            setenv(name, value, 1);
        } else {
            unsetenv(name);
        }
    }

    ~EnvGuard() {
        if (had_old) {
            setenv(name, old_val.c_str(), 1);
        } else {
            unsetenv(name);
        }
    }
};

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void assert_bit_exact(const Array& got_in, const Array& ref_in, const char* label) {
    auto got = mx::contiguous(got_in);
    auto ref = mx::contiguous(ref_in);
    mx::eval(got, ref);
    check_true(got.shape() == ref.shape(), label);
    check_true(got.dtype() == ref.dtype(), label);
    const size_t nbytes = got.nbytes();
    if (nbytes == 0) {
        return;
    }
    if (std::memcmp(got.data<uint8_t>(), ref.data<uint8_t>(), nbytes) != 0) {
        const auto* g = got.data<uint8_t>();
        const auto* r = ref.data<uint8_t>();
        const size_t width = got.itemsize();
        size_t mismatches = 0;
        size_t first = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            if (std::memcmp(g + i * width, r + i * width, width) != 0) {
                if (mismatches == 0) first = i;
                ++mismatches;
            }
        }
        uint32_t got_bits = 0, ref_bits = 0;
        std::memcpy(&got_bits, g + first * width, width);
        std::memcpy(&ref_bits, r + first * width, width);
        std::fprintf(stderr, "FAIL [%s]: %zu mismatches (first idx=%zu got=0x%08x ref=0x%08x)\n",
                     label, mismatches, first, got_bits, ref_bits);
        std::exit(1);
    }
}

Weights make_norm_weights(uint32_t seed, mx::Dtype dtype = mx::bfloat16) {
    Weights w;
    auto qw = mx::astype(
        mx::random::normal({q35::head_dim}, mx::float32, 1.0f, 0.25f, mx::random::key(seed)),
        dtype);
    auto kw = mx::astype(
        mx::random::normal({q35::head_dim}, mx::float32, 1.0f, 0.25f, mx::random::key(seed + 1u)),
        dtype);
    mx::eval(qw, kw);
    w.tensors.emplace(std::string(kAttnName) + ".q_norm.weight", std::move(qw));
    w.tensors.emplace(std::string(kAttnName) + ".k_norm.weight", std::move(kw));
    return w;
}

Weights make_full_attn_weights(uint32_t seed) {
    Weights w = make_norm_weights(seed);
    auto make_proj = [&](int out_dim, int in_dim, uint32_t s) {
        auto arr = mx::astype(
            mx::random::normal({out_dim, in_dim}, mx::float32, 0.0f, 0.02f, mx::random::key(s)),
            mx::bfloat16);
        mx::eval(arr);
        return arr;
    };
    w.tensors.emplace(std::string(kAttnName) + ".q_proj.weight",
                      make_proj(q35::query_heads * 2 * q35::head_dim, 64, seed + 10u));
    w.tensors.emplace(std::string(kAttnName) + ".k_proj.weight",
                      make_proj(q35::kv_heads * q35::head_dim, 64, seed + 11u));
    w.tensors.emplace(std::string(kAttnName) + ".v_proj.weight",
                      make_proj(q35::kv_heads * q35::head_dim, 64, seed + 12u));
    w.tensors.emplace(std::string(kAttnName) + ".o_proj.weight",
                      make_proj(64, q35::query_width, seed + 13u));
    return w;
}

Array make_positions(int rows, int base) {
    auto p = mx::reshape(mx::arange(base, base + rows * 3, mx::int32), {rows, 3});
    mx::eval(p);
    return p;
}

q35::FullInputs make_full_inputs(int rows, uint32_t seed) {
    auto qg = mx::astype(
        mx::random::normal({rows, q35::query_heads * 2 * q35::head_dim}, mx::float32, 0.0f, 1.5f,
                           mx::random::key(seed)),
        mx::bfloat16);
    auto k = mx::astype(
        mx::random::normal({rows, q35::kv_heads * q35::head_dim}, mx::float32, 0.0f, 1.5f,
                           mx::random::key(seed + 1u)),
        mx::bfloat16);
    auto v = mx::astype(
        mx::random::normal({rows, q35::kv_heads * q35::head_dim}, mx::float32, 0.0f, 1.5f,
                           mx::random::key(seed + 2u)),
        mx::bfloat16);
    mx::eval(qg, k, v);
    return {std::move(qg), std::move(k), std::move(v)};
}

Array offset_by_four_bytes(const Array& input) {
    const int length = static_cast<int>(input.size());
    const int prefix = static_cast<int>(4 / input.itemsize());
    auto backing = mx::concatenate({mx::zeros({prefix}, input.dtype()), mx::reshape(input, {length})});
    mx::eval(backing);
    const auto sliced = mx::slice(backing, {prefix}, {prefix + length});
    auto result = mx::reshape(sliced, input.shape());
    mx::eval(result);
    check_true(result.offset() == 4u && reinterpret_cast<uintptr_t>(result.data<char>()) % 16u == 4u,
               "evaluated 1D slice must retain a four-byte offset");
    return result;
}

// Exercise all four weight combinations, both RoPE modes, and both layouts.
void test_direct_parity_and_extremes(mx::Dtype q_dtype, mx::Dtype k_dtype) {
    auto make_weight = [](mx::Dtype dtype, uint32_t seed) {
        return offset_by_four_bytes(mx::astype(
            mx::random::normal({q35::head_dim}, mx::float32, 1.0f, 0.25f, mx::random::key(seed)), dtype));
    };
    Weights weights;
    weights.tensors.emplace(std::string(kAttnName) + ".q_norm.weight", make_weight(q_dtype, 101u));
    weights.tensors.emplace(std::string(kAttnName) + ".k_norm.weight", make_weight(k_dtype, 102u));
    for (bool yarn : {false, true}) {
        const vf::attention_detail::RotaryEmbedding rotary(yarn);
        for (int rows : {1, 2, 4, 8, 17, 64}) {
            auto in = make_full_inputs(rows, 200u + static_cast<uint32_t>(rows) + (yarn ? 1000u : 0u));
            in.qg = offset_by_four_bytes(in.qg);
            in.k = offset_by_four_bytes(in.k);
            auto pos = offset_by_four_bytes(make_positions(rows, 1000 + rows * 7));
            for (bool transpose_q : {false, true}) {
                auto [ref_q, ref_k] = [&] {
                    EnvGuard off("VESPERFORGE_QWEN35_FUSED_QK_ROPE", "0");
                    q35::qk_norm_rope_kernel_calls = 0;
                    auto [q, k] = q35::full_qk_norm_rope(
                        weights, kAttnName, in.qg, in.k, pos, rotary, transpose_q);
                    mx::eval(q, k);
                    check_true(q35::qk_norm_rope_kernel_calls == 0,
                               "disabled env must not launch fused kernel");
                    return std::pair<Array, Array>{std::move(q), std::move(k)};
                }();
                {
                    EnvGuard on("VESPERFORGE_QWEN35_FUSED_QK_ROPE", nullptr);
                    q35::qk_norm_rope_kernel_calls = 0;
                    auto [q, k] = q35::full_qk_norm_rope(
                        weights, kAttnName, in.qg, in.k, pos, rotary, transpose_q);
                    mx::eval(q, k);
                    check_true(q35::qk_norm_rope_kernel_calls == 1,
                               "default GPU path must launch fused kernel once (Q + K)");
                    assert_bit_exact(q, ref_q, "direct normal Q");
                    assert_bit_exact(k, ref_k, "direct normal K");
                }
            }
        }

        // Extreme BF16 bit patterns isolated by head so NaN never masks +/-0, subnormals, or +/-inf:
        //   head % 4 == 0: finite values (+/-0, +/-min_subnormal, +/-1, +/-65504, 42.0)
        //   head % 4 == 1: pure +/-0.0 only (verifies exact -0.0 sign preservation with rsqrt(0 + eps))
        //   head % 4 == 2: +/-inf mixed with finite (no NaN)
        //   head % 4 == 3: qNaN mixed with finite/+inf
        constexpr int rows = 8;
        const uint16_t finite_pats[] = {
            0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x3f80u, 0xbf80u, 0x7f7fu, 0xff7fu, 0x4228u,
        };
        const uint16_t zero_pats[] = {0x0000u, 0x8000u};
        const uint16_t inf_pats[] = {0x7f80u, 0xff80u, 0x3f80u, 0xbf80u, 0x0000u, 0x8000u};
        const uint16_t nan_pats[] = {0x7fc0u, 0x3f80u, 0x7f80u, 0x8000u};
        auto fill_head = [&](uint16_t* dst, int head_idx, size_t salt) {
            for (int d = 0; d < q35::head_dim; ++d) {
                const size_t idx = static_cast<size_t>(d) * 7u + salt;
                switch (head_idx % 4) {
                    case 0: dst[d] = finite_pats[idx % (sizeof(finite_pats) / sizeof(finite_pats[0]))]; break;
                    case 1: dst[d] = zero_pats[idx % (sizeof(zero_pats) / sizeof(zero_pats[0]))]; break;
                    case 2: dst[d] = inf_pats[idx % (sizeof(inf_pats) / sizeof(inf_pats[0]))]; break;
                    default: dst[d] = nan_pats[idx % (sizeof(nan_pats) / sizeof(nan_pats[0]))]; break;
                }
            }
        };
        std::vector<uint16_t> qg_bits(static_cast<size_t>(rows) * q35::query_heads * 2 * q35::head_dim, 0x3f80u);
        std::vector<uint16_t> k_bits(static_cast<size_t>(rows) * q35::kv_heads * q35::head_dim, 0x3f80u);
        for (int r = 0; r < rows; ++r) {
            for (int h = 0; h < q35::query_heads; ++h) {
                fill_head(&qg_bits[(static_cast<size_t>(r) * q35::query_heads + h) * 2 * q35::head_dim],
                          h + r, static_cast<size_t>(r * 13 + h));
            }
            for (int h = 0; h < q35::kv_heads; ++h) {
                fill_head(&k_bits[(static_cast<size_t>(r) * q35::kv_heads + h) * q35::head_dim],
                          h + r, static_cast<size_t>(r * 11 + h));
            }
        }
        auto qg_ext = mx::view(Array(qg_bits.data(), {rows, q35::query_heads * 2 * q35::head_dim}, mx::uint16),
                               mx::bfloat16);
        auto k_ext = mx::view(Array(k_bits.data(), {rows, q35::kv_heads * q35::head_dim}, mx::uint16),
                              mx::bfloat16);
        auto pos = make_positions(rows, 500000);
        mx::eval(qg_ext, k_ext, pos);
        mx::synchronize();
        const auto* q_raw = qg_ext.data<uint16_t>();
        bool has_7f7f = false, has_8000 = false, has_0001 = false;
        for (int d = 0; d < q35::head_dim; ++d) {
            has_7f7f = has_7f7f || q_raw[d] == 0x7f7fu;
            has_8000 = has_8000 || q_raw[d] == 0x8000u;
            has_0001 = has_0001 || q_raw[d] == 0x0001u;
        }
        check_true(has_7f7f && has_8000 && has_0001,
                   "extreme head 0 must retain 0x7f7f, 0x8000, and 0x0001");

        auto [ref_q, ref_k] = [&] {
            EnvGuard off("VESPERFORGE_QWEN35_FUSED_QK_ROPE", "0");
            auto [q, k] = q35::full_qk_norm_rope(weights, kAttnName, qg_ext, k_ext, pos, rotary, true);
            mx::eval(q, k);
            return std::pair<Array, Array>{std::move(q), std::move(k)};
        }();
        {
            EnvGuard on("VESPERFORGE_QWEN35_FUSED_QK_ROPE", nullptr);
            q35::qk_norm_rope_kernel_calls = 0;
            auto [q, k] = q35::full_qk_norm_rope(weights, kAttnName, qg_ext, k_ext, pos, rotary, true);
            mx::eval(q, k);
            check_true(q35::qk_norm_rope_kernel_calls == 1, "extreme GPU path must hit fused kernel");
            assert_bit_exact(q, ref_q, "extreme isolated-head Q");
            assert_bit_exact(k, ref_k, "extreme isolated-head K");
        }
    }

    std::printf("  [PASS] 4B slices and isolated extremes (Q=%s, K=%s)\n",
                q_dtype == mx::float32 ? "F32" : "BF16", k_dtype == mx::float32 ? "F32" : "BF16");
}

void test_lazy_inputs() {
    // Unevaluated non-contiguous / non-unit-last-stride views: broadcast (stride=0) and strided slice (stride=2).
    {
        auto w = make_norm_weights(888u);
        const vf::attention_detail::RotaryEmbedding rotary(false);
        constexpr int rows = 8;
        auto pos = make_positions(rows, 300);

        // (i) Unevaluated broadcast view (x_strides[2] == 0)
        auto q_seed = mx::astype(
            mx::random::normal({rows, 1}, mx::float32, 0.0f, 1.0f, mx::random::key(889u)),
            mx::bfloat16);
        auto k_seed = mx::astype(
            mx::random::normal({rows, 1}, mx::float32, 0.0f, 1.0f, mx::random::key(890u)),
            mx::bfloat16);
        mx::eval(q_seed, k_seed);
        auto qg_bcast_ref = mx::broadcast_to(q_seed, {rows, q35::query_heads * 2 * q35::head_dim});
        auto k_bcast_ref = mx::broadcast_to(k_seed, {rows, q35::kv_heads * q35::head_dim});
        auto [ref_bq, ref_bk] = [&] {
            EnvGuard off("VESPERFORGE_QWEN35_FUSED_QK_ROPE", "0");
            auto [q, k] = q35::full_qk_norm_rope(w, kAttnName, qg_bcast_ref, k_bcast_ref, pos, rotary, true);
            mx::eval(q, k);
            return std::pair<Array, Array>{std::move(q), std::move(k)};
        }();
        auto qg_bcast_got = mx::broadcast_to(q_seed, {rows, q35::query_heads * 2 * q35::head_dim});
        auto k_bcast_got = mx::broadcast_to(k_seed, {rows, q35::kv_heads * q35::head_dim});
        {
            EnvGuard on("VESPERFORGE_QWEN35_FUSED_QK_ROPE", nullptr);
            q35::qk_norm_rope_kernel_calls = 0;
            auto [q, k] = q35::full_qk_norm_rope(w, kAttnName, qg_bcast_got, k_bcast_got, pos, rotary, true);
            mx::eval(q, k);
            check_true(q35::qk_norm_rope_kernel_calls == 1, "lazy broadcast view must hit fused kernel");
            assert_bit_exact(q, ref_bq, "lazy broadcast Q");
            assert_bit_exact(k, ref_bk, "lazy broadcast K");
        }

        // (ii) Unevaluated strided column slice (x_strides[2] == 2)
        auto q_wide = mx::astype(
            mx::random::normal({rows, q35::query_heads * 4 * q35::head_dim}, mx::float32, 0.0f, 1.0f,
                               mx::random::key(891u)),
            mx::bfloat16);
        auto k_wide = mx::astype(
            mx::random::normal({rows, q35::kv_heads * 2 * q35::head_dim}, mx::float32, 0.0f, 1.0f,
                               mx::random::key(892u)),
            mx::bfloat16);
        mx::eval(q_wide, k_wide);
        auto qg_strided_ref = mx::contiguous(
            mx::slice(q_wide, {0, 0}, {rows, q35::query_heads * 4 * q35::head_dim}, {1, 2}));
        auto k_strided_ref = mx::contiguous(
            mx::slice(k_wide, {0, 0}, {rows, q35::kv_heads * 2 * q35::head_dim}, {1, 2}));
        mx::eval(qg_strided_ref, k_strided_ref);
        auto [ref_sq, ref_sk] = [&] {
            EnvGuard off("VESPERFORGE_QWEN35_FUSED_QK_ROPE", "0");
            auto [q, k] = q35::full_qk_norm_rope(w, kAttnName, qg_strided_ref, k_strided_ref, pos, rotary, true);
            mx::eval(q, k);
            return std::pair<Array, Array>{std::move(q), std::move(k)};
        }();
        auto qg_strided_got = mx::slice(q_wide, {0, 0}, {rows, q35::query_heads * 4 * q35::head_dim}, {1, 2});
        auto k_strided_got = mx::slice(k_wide, {0, 0}, {rows, q35::kv_heads * 2 * q35::head_dim}, {1, 2});
        check_true(!qg_strided_got.is_available() && !k_strided_got.is_available(),
                   "strided slices must be lazy before call");
        {
            EnvGuard on("VESPERFORGE_QWEN35_FUSED_QK_ROPE", nullptr);
            q35::qk_norm_rope_kernel_calls = 0;
            auto [q, k] = q35::full_qk_norm_rope(w, kAttnName, qg_strided_got, k_strided_got, pos, rotary, true);
            mx::eval(qg_strided_got, k_strided_got, q, k);
            check_true(!qg_strided_got.flags().row_contiguous && qg_strided_got.strides()[1] == 2 &&
                       !k_strided_got.flags().row_contiguous && k_strided_got.strides()[1] == 2,
                       "strided slices must keep column stride 2");
            check_true(q35::qk_norm_rope_kernel_calls == 1, "lazy strided slice must hit fused kernel");
            assert_bit_exact(q, ref_sq, "lazy strided slice Q");
            assert_bit_exact(k, ref_sk, "lazy strided slice K");
        }
    }

    // Unevaluated lazy matmul inputs (production path where q_proj/k_proj are not yet evaluated).
    {
        auto w = make_full_attn_weights(777u);
        const vf::attention_detail::RotaryEmbedding rotary(false);
        auto x = mx::astype(
            mx::random::normal({12, 64}, mx::float32, 0.0f, 1.0f, mx::random::key(778u)),
            mx::bfloat16);
        auto pos = make_positions(12, 42);
        mx::eval(x, pos);

        auto qg_lazy_ref = mx::matmul(x, mx::transpose(w.get(std::string(kAttnName) + ".q_proj.weight")));
        auto k_lazy_ref = mx::matmul(x, mx::transpose(w.get(std::string(kAttnName) + ".k_proj.weight")));
        auto [ref_q, ref_k] = [&] {
            EnvGuard off("VESPERFORGE_QWEN35_FUSED_QK_ROPE", "0");
            auto [q, k] = q35::full_qk_norm_rope(w, kAttnName, qg_lazy_ref, k_lazy_ref, pos, rotary, true);
            mx::eval(q, k);
            return std::pair<Array, Array>{std::move(q), std::move(k)};
        }();
        auto qg_lazy_got = mx::matmul(x, mx::transpose(w.get(std::string(kAttnName) + ".q_proj.weight")));
        auto k_lazy_got = mx::matmul(x, mx::transpose(w.get(std::string(kAttnName) + ".k_proj.weight")));
        {
            EnvGuard on("VESPERFORGE_QWEN35_FUSED_QK_ROPE", nullptr);
            q35::qk_norm_rope_kernel_calls = 0;
            auto [q, k] = q35::full_qk_norm_rope(w, kAttnName, qg_lazy_got, k_lazy_got, pos, rotary, true);
            mx::eval(q, k);
            check_true(q35::qk_norm_rope_kernel_calls == 1, "lazy matmul inputs must hit fused kernel");
            assert_bit_exact(q, ref_q, "lazy matmul Q");
            assert_bit_exact(k, ref_k, "lazy matmul K");
        }
    }
    std::printf("  [PASS] lazy broadcast, strided slice, and matmul parity\n");
}

// 2. All 5 full-attention entry points: dispatch counter + 0-ULP parity vs stock.
void test_all_five_entry_points() {
    auto weights = make_full_attn_weights(301u);
    const vf::attention_detail::RotaryEmbedding rotary(false);

    // (a) full_state (prefill rows=8 and decode rows=1)
    for (int rows : {8, 1}) {
        auto in = make_full_inputs(rows, 400u + static_cast<uint32_t>(rows));
        auto pos = make_positions(rows, 16);
        q35::Cache ref_cache, got_cache;
        auto ref_out = [&] {
            EnvGuard off("VESPERFORGE_QWEN35_FUSED_QK_ROPE", "0");
            q35::qk_norm_rope_kernel_calls = 0;
            auto out = q35::full_state(weights, kAttnName, in, pos, ref_cache, rotary);
            mx::eval(out, *ref_cache.keys, *ref_cache.values);
            check_true(q35::qk_norm_rope_kernel_calls == 0, "full_state stock calls == 0");
            return out;
        }();
        auto got_out = [&] {
            EnvGuard on("VESPERFORGE_QWEN35_FUSED_QK_ROPE", nullptr);
            q35::qk_norm_rope_kernel_calls = 0;
            auto out = q35::full_state(weights, kAttnName, in, pos, got_cache, rotary);
            mx::eval(out, *got_cache.keys, *got_cache.values);
            check_true(q35::qk_norm_rope_kernel_calls == 1, "full_state fused calls == 1");
            return out;
        }();
        assert_bit_exact(got_out, ref_out, "full_state out");
        assert_bit_exact(*got_cache.keys, *ref_cache.keys, "full_state keys");
    }

    // (b) full_state_pair
    {
        auto in = make_full_inputs(2, 410u);
        auto pos = make_positions(2, 24);
        q35::Cache ref_cache, got_cache;
        auto ref_out = [&] {
            EnvGuard off("VESPERFORGE_QWEN35_FUSED_QK_ROPE", "0");
            q35::qk_norm_rope_kernel_calls = 0;
            auto out = q35::full_state_pair(weights, kAttnName, in, pos, ref_cache, rotary);
            mx::eval(out, *ref_cache.keys, *ref_cache.values);
            check_true(q35::qk_norm_rope_kernel_calls == 0, "full_state_pair stock calls == 0");
            return out;
        }();
        auto got_out = [&] {
            EnvGuard on("VESPERFORGE_QWEN35_FUSED_QK_ROPE", nullptr);
            q35::qk_norm_rope_kernel_calls = 0;
            auto out = q35::full_state_pair(weights, kAttnName, in, pos, got_cache, rotary);
            mx::eval(out, *got_cache.keys, *got_cache.values);
            check_true(q35::qk_norm_rope_kernel_calls == 1, "full_state_pair fused calls == 1");
            return out;
        }();
        assert_bit_exact(got_out, ref_out, "full_state_pair out");
        assert_bit_exact(*got_cache.keys, *ref_cache.keys, "full_state_pair keys");
    }

    // (c) full_state_pair_batch (2 lanes x 2 rows = 4 rows)
    {
        auto in = make_full_inputs(4, 420u);
        auto pos = make_positions(4, 32);
        q35::Cache ref_c0, ref_c1, got_c0, got_c1;
        std::vector<q35::PairLane> ref_lanes = {{&ref_c0, true}, {&ref_c1, false}};
        std::vector<q35::PairLane> got_lanes = {{&got_c0, true}, {&got_c1, false}};
        auto ref_out = [&] {
            EnvGuard off("VESPERFORGE_QWEN35_FUSED_QK_ROPE", "0");
            q35::qk_norm_rope_kernel_calls = 0;
            auto out = q35::full_state_pair_batch(weights, kAttnName, in, pos, ref_lanes, rotary);
            mx::eval(out, *ref_c0.keys, *ref_c1.keys);
            check_true(q35::qk_norm_rope_kernel_calls == 0, "full_state_pair_batch stock calls == 0");
            return out;
        }();
        auto got_out = [&] {
            EnvGuard on("VESPERFORGE_QWEN35_FUSED_QK_ROPE", nullptr);
            q35::qk_norm_rope_kernel_calls = 0;
            auto out = q35::full_state_pair_batch(weights, kAttnName, in, pos, got_lanes, rotary);
            mx::eval(out, *got_c0.keys, *got_c1.keys);
            check_true(q35::qk_norm_rope_kernel_calls == 1, "full_state_pair_batch fused calls == 1");
            return out;
        }();
        assert_bit_exact(got_out, ref_out, "full_state_pair_batch out");
        assert_bit_exact(*got_c0.keys, *ref_c0.keys, "full_state_pair_batch lane0 keys");
        assert_bit_exact(*got_c1.keys, *ref_c1.keys, "full_state_pair_batch lane1 keys");
    }

    // (d) full_state_rows_batch (2 lanes x 3 rows = 6 rows)
    {
        auto in = make_full_inputs(6, 430u);
        auto pos = make_positions(6, 48);
        q35::Cache ref_c0, ref_c1, got_c0, got_c1;
        std::array<q35::Cache*, 2> ref_lanes = {&ref_c0, &ref_c1};
        std::array<q35::Cache*, 2> got_lanes = {&got_c0, &got_c1};
        auto ref_out = [&] {
            EnvGuard off("VESPERFORGE_QWEN35_FUSED_QK_ROPE", "0");
            q35::qk_norm_rope_kernel_calls = 0;
            auto out = q35::full_state_rows_batch(weights, kAttnName, in, pos, ref_lanes, 3, rotary);
            mx::eval(out, *ref_c0.keys, *ref_c1.keys);
            check_true(q35::qk_norm_rope_kernel_calls == 0, "full_state_rows_batch stock calls == 0");
            return out;
        }();
        auto got_out = [&] {
            EnvGuard on("VESPERFORGE_QWEN35_FUSED_QK_ROPE", nullptr);
            q35::qk_norm_rope_kernel_calls = 0;
            auto out = q35::full_state_rows_batch(weights, kAttnName, in, pos, got_lanes, 3, rotary);
            mx::eval(out, *got_c0.keys, *got_c1.keys);
            check_true(q35::qk_norm_rope_kernel_calls == 1, "full_state_rows_batch fused calls == 1");
            return out;
        }();
        assert_bit_exact(got_out, ref_out, "full_state_rows_batch out");
        assert_bit_exact(*got_c0.keys, *ref_c0.keys, "full_state_rows_batch lane0 keys");
        assert_bit_exact(*got_c1.keys, *ref_c1.keys, "full_state_rows_batch lane1 keys");
    }

    // (e) batch_attention (full attention, 2 decode lanes of 1 row each, exact batched vs NAX batched)
    for (bool use_nax_sdpa : {false, true}) {
        vf::precision::Context ctx;
        ctx.phase = vf::precision::Phase::decode;
        ctx.plan = use_nax_sdpa ? vf::precision::c_verify_nax_sdpa : vf::precision::exact;
        vf::precision::Scope scope(ctx);
        const bool expect_batched =
            (use_nax_sdpa && vf::qwen27_pair_sdpa::nax_available()) ||
            q35::full_gate_lanes_available();
        const uint64_t expected_calls = expect_batched ? 1u : 2u;
        auto x = mx::astype(
            mx::random::normal({2, 64}, mx::float32, 0.0f, 1.0f, mx::random::key(440u)),
            mx::bfloat16);
        mx::eval(x);
        q35::Cache ref_c0, ref_c1, got_c0, got_c1;
        std::array<q35::AttentionLane, 2> ref_lanes = {{{&ref_c0, 64}, {&ref_c1, 71}}};
        std::array<q35::AttentionLane, 2> got_lanes = {{{&got_c0, 64}, {&got_c1, 71}}};
        auto ref_out = [&] {
            EnvGuard off("VESPERFORGE_QWEN35_FUSED_QK_ROPE", "0");
            q35::qk_norm_rope_kernel_calls = 0;
            auto out = q35::batch_attention(weights, kLayerPrefix, /*linear=*/false, x,
                                            ref_lanes, rotary, /*exact_lanes=*/true);
            mx::eval(out, *ref_c0.keys, *ref_c1.keys);
            check_true(q35::qk_norm_rope_kernel_calls == 0, "batch_attention stock calls == 0");
            return out;
        }();
        auto got_out = [&] {
            EnvGuard on("VESPERFORGE_QWEN35_FUSED_QK_ROPE", nullptr);
            q35::qk_norm_rope_kernel_calls = 0;
            auto out = q35::batch_attention(weights, kLayerPrefix, /*linear=*/false, x,
                                            got_lanes, rotary, /*exact_lanes=*/true);
            mx::eval(out, *got_c0.keys, *got_c1.keys);
            check_true(q35::qk_norm_rope_kernel_calls == expected_calls,
                       expect_batched ? "batch_attention batched branch must report exact 1 call"
                                      : "batch_attention per-lane branch must report exact 2 calls");
            return out;
        }();
        assert_bit_exact(got_out, ref_out, "batch_attention out");
        assert_bit_exact(*got_c0.keys, *ref_c0.keys, "batch_attention lane0 keys");
        assert_bit_exact(*got_c1.keys, *ref_c1.keys, "batch_attention lane1 keys");
        if (!use_nax_sdpa) {
            q35::Cache fb_c0, fb_c1;
            std::array<q35::AttentionLane, 2> fb_lanes = {{{&fb_c0, 64}, {&fb_c1, 71}}};
            EnvGuard gate_off("VESPERFORGE_QWEN35_BATCH_FULL_GATE", "0");
            EnvGuard on("VESPERFORGE_QWEN35_FUSED_QK_ROPE", nullptr);
            q35::qk_norm_rope_kernel_calls = 0;
            auto fb_out = q35::batch_attention(weights, kLayerPrefix, /*linear=*/false, x,
                                               fb_lanes, rotary, /*exact_lanes=*/true);
            mx::eval(fb_out, *fb_c0.keys, *fb_c1.keys);
            check_true(q35::qk_norm_rope_kernel_calls == 2u,
                       "batch_attention exact ENV=0 fallback must report exact 2 calls");
            assert_bit_exact(fb_out, ref_out, "batch_attention exact ENV=0 fallback out");
            assert_bit_exact(*fb_c0.keys, *ref_c0.keys, "batch_attention exact ENV=0 lane0 keys");
            assert_bit_exact(*fb_c1.keys, *ref_c1.keys, "batch_attention exact ENV=0 lane1 keys");
        }
        std::printf("    batch_attention(%s): branch=%s calls=%llu\n",
                    use_nax_sdpa ? "c_verify_nax_sdpa" : "exact",
                    expect_batched ? "batched-1" : "per-lane-2",
                    static_cast<unsigned long long>(expected_calls));
    }

    std::printf("  [PASS] all 5 entry points (dispatch counters + 0-ULP)\n");
}

// 3. CPU guard, M==0 safety, and unsupported weight dtype must report zero fused calls.
void test_guards_and_boundaries() {
    const vf::attention_detail::RotaryEmbedding rotary(false);
    auto weights_bf16 = make_norm_weights(501u, mx::bfloat16);

    // (a) CPU default device guard
    {
        EnvGuard on("VESPERFORGE_QWEN35_FUSED_QK_ROPE", nullptr);
        mx::set_default_device(mx::Device::cpu);
        auto in = make_full_inputs(4, 502u);
        auto pos = make_positions(4, 10);
        q35::qk_norm_rope_kernel_calls = 0;
        auto [q, k] = q35::full_qk_norm_rope(weights_bf16, kAttnName, in.qg, in.k, pos, rotary, true);
        mx::eval(q, k);
        check_true(q35::qk_norm_rope_kernel_calls == 0, "CPU path must report 0 fused calls");
        mx::set_default_device(mx::Device::gpu);
    }

    // (b) M == 0 safe exit
    {
        EnvGuard on("VESPERFORGE_QWEN35_FUSED_QK_ROPE", nullptr);
        auto qg0 = mx::zeros({0, q35::query_heads * 2 * q35::head_dim}, mx::bfloat16);
        auto k0 = mx::zeros({0, q35::kv_heads * q35::head_dim}, mx::bfloat16);
        auto pos0 = mx::zeros({0, 3}, mx::int32);
        mx::eval(qg0, k0, pos0);
        q35::qk_norm_rope_kernel_calls = 0;
        auto [q, k] = q35::full_qk_norm_rope(weights_bf16, kAttnName, qg0, k0, pos0, rotary, true);
        mx::eval(q, k);
        check_true(q35::qk_norm_rope_kernel_calls == 0, "M==0 must not launch fused kernel");
        check_true(q.shape(0) == q35::query_heads && q.shape(1) == 0 && q.shape(2) == q35::head_dim,
                   "M==0 Q shape");
        check_true(k.shape(0) == q35::kv_heads && k.shape(1) == 0 && k.shape(2) == q35::head_dim,
                   "M==0 K shape");
    }

    // (c) Unsupported weight dtype fallback
    {
        EnvGuard on("VESPERFORGE_QWEN35_FUSED_QK_ROPE", nullptr);
        auto weights_fp16 = make_norm_weights(503u, mx::float16);
        auto in = make_full_inputs(4, 504u);
        auto pos = make_positions(4, 20);
        q35::qk_norm_rope_kernel_calls = 0;
        auto [q, k] = q35::full_qk_norm_rope(weights_fp16, kAttnName, in.qg, in.k, pos, rotary, true);
        mx::eval(q, k);
        check_true(q35::qk_norm_rope_kernel_calls == 0, "FP16 weight must fall back to stock");
    }

    std::printf("  [PASS] CPU guard, M==0 boundary, and dtype fallback\n");
}

// 4. True qNaN buffer pool poisoning test (no clear_cache before candidate).
void test_qnan_pool_poisoning() {
    auto weights = make_norm_weights(601u);
    const vf::attention_detail::RotaryEmbedding rotary(false);
    constexpr int rows = 64;
    auto in = make_full_inputs(rows, 602u);
    auto pos = make_positions(rows, 128);

    auto [ref_q, ref_k] = [&] {
        EnvGuard off("VESPERFORGE_QWEN35_FUSED_QK_ROPE", "0");
        auto [q, k] = q35::full_qk_norm_rope(weights, kAttnName, in.qg, in.k, pos, rotary, true);
        mx::eval(q, k);
        return std::pair<Array, Array>{std::move(q), std::move(k)};
    }();

    // Step 1: Drain cache and seed pool with exact target output shapes filled with BF16 qNaN (0x7fc0).
    mx::synchronize();
    mx::clear_cache();
    std::set<const void*> q_ptrs;
    std::set<const void*> k_ptrs;
    {
        std::vector<Array> poison_q;
        std::vector<Array> poison_k;
        for (int i = 0; i < 4; ++i) {
            auto pq = mx::view(mx::full({q35::query_heads, rows, q35::head_dim}, uint16_t(0x7fc0u), mx::uint16),
                               mx::bfloat16);
            auto pk = mx::view(mx::full({q35::kv_heads, rows, q35::head_dim}, uint16_t(0x7fc0u), mx::uint16),
                               mx::bfloat16);
            mx::eval(pq, pk);
            q_ptrs.insert(pq.data<void>());
            k_ptrs.insert(pk.data<void>());
            poison_q.push_back(std::move(pq));
            poison_k.push_back(std::move(pk));
        }
    }
    mx::synchronize();

    // Step 2: Prove allocator reuses poisoned buffers from the original set, then refill with qNaN.
    {
        auto probe_q = mx::view(mx::full({q35::query_heads, rows, q35::head_dim}, uint16_t(0x7fc0u), mx::uint16),
                                mx::bfloat16);
        auto probe_k = mx::view(mx::full({q35::kv_heads, rows, q35::head_dim}, uint16_t(0x7fc0u), mx::uint16),
                                mx::bfloat16);
        mx::eval(probe_q, probe_k);
        check_true(q_ptrs.count(probe_q.data<void>()) == 1, "qNaN probe Q must reuse poisoned pool address");
        check_true(k_ptrs.count(probe_k.data<void>()) == 1, "qNaN probe K must reuse poisoned pool address");
    }
    mx::synchronize();

    // Step 3: Run candidate WITHOUT calling clear_cache() and verify q/k actually reuse poisoned pool buffers.
    {
        EnvGuard on("VESPERFORGE_QWEN35_FUSED_QK_ROPE", nullptr);
        q35::qk_norm_rope_kernel_calls = 0;
        auto [q, k] = q35::full_qk_norm_rope(weights, kAttnName, in.qg, in.k, pos, rotary, true);
        mx::eval(q, k);
        check_true(q35::qk_norm_rope_kernel_calls == 1, "poisoned run must hit fused kernel");
        check_true(q_ptrs.count(q.data<void>()) == 1,
                   "candidate Q output must actually reuse a poisoned pool buffer");
        check_true(k_ptrs.count(k.data<void>()) == 1,
                   "candidate K output must actually reuse a poisoned pool buffer");
        assert_bit_exact(q, ref_q, "qNaN poisoned Q");
        assert_bit_exact(k, ref_k, "qNaN poisoned K");
    }

    std::printf("  [PASS] true qNaN buffer pool poisoning (address reuse verified, 0-ULP)\n");
}

// 5. Realistic full-attention layer net peak memory hard assertion (M=4096, 1L with SDPA).
void test_full_layer_peak_memory() {
    auto weights = make_norm_weights(701u);
    const vf::attention_detail::RotaryEmbedding rotary(false);
    constexpr int rows = 4096;
    auto in = make_full_inputs(rows, 702u);
    auto pos = make_positions(rows, 0);

    auto measure_peak_mib = [&](const char* env_val) -> double {
        EnvGuard guard("VESPERFORGE_QWEN35_FUSED_QK_ROPE", env_val);
        // Warmup once so kernel compilation / qualification does not skew peak.
        {
            q35::Cache warm_cache;
            auto wout = q35::full_state(weights, kAttnName, in, pos, warm_cache, rotary);
            mx::eval(wout);
        }
        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();
        {
            q35::Cache cache;
            auto out = q35::full_state(weights, kAttnName, in, pos, cache, rotary);
            mx::eval(out);
            mx::synchronize();
        }
        const double peak_mib = static_cast<double>(mx::get_peak_memory()) / (1024.0 * 1024.0);
        mx::clear_cache();
        return peak_mib;
    };

    const double stock_peak = measure_peak_mib("0");
    const double fused_peak = measure_peak_mib(nullptr);
    const double saved_mib = stock_peak - fused_peak;
    std::printf("  [PEAK M=4096 1L] stock=%.1f MiB fused=%.1f MiB saved=%.1f MiB\n",
                stock_peak, fused_peak, saved_mib);
    check_true(saved_mib >= 128.0,
               "full-attention layer at M=4096 must reduce peak memory by >= 128 MiB");
}

// 6. Qwen3.5 BF16 residual-add + RMSNorm (D=5120 wide-row probe, extremes, qNaN pool, lazy views, guards).
void test_residual_rms_norm_bf16() {
    constexpr int D = q35::hidden_size;
    constexpr float eps = vf::attention_detail::eps;

    // Hard assertion on NAX GPUs: wide-row D=5120 self-proving probe must qualify.
    const bool wide_ok = q35::residual_rms_norm_wide_qualified(D);
    if (mx::metal::is_nax_available()) {
        check_true(wide_ok,
                   "wide-row D=5120 real bfloat16 self-proving probe must return true on NAX GPU");
    }

    // Narrow-row positive case (D=256 <= 4096) must always qualify and hit fused kernel on GPU.
    {
        constexpr int D_narrow = 256;
        Array xn = mx::astype(mx::random::normal({8, D_narrow}, mx::float32, 0.0f, 1.0f, mx::random::key(8051u)),
                              mx::bfloat16);
        Array yn = mx::astype(mx::random::normal({8, D_narrow}, mx::float32, 0.0f, 1.0f, mx::random::key(8052u)),
                              mx::bfloat16);
        Array wn = mx::astype(mx::random::normal({D_narrow}, mx::float32, 1.0f, 0.25f, mx::random::key(8053u)),
                              mx::bfloat16);
        mx::eval({xn, yn, wn});

        auto [hn_ref, nn_ref] = [&] {
            EnvGuard off("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM", "0");
            auto res = q35::residual_rms_norm_bf16(xn, yn, wn, eps);
            mx::eval({res.first, res.second});
            return res;
        }();
        {
            EnvGuard on("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM", "1");
            const uint64_t c0 = q35::residual_rms_norm_dispatch_count();
            auto [hn_fus, nn_fus] = q35::residual_rms_norm_bf16(xn, yn, wn, eps);
            mx::eval({hn_fus, nn_fus});
            check_true(q35::residual_rms_norm_dispatch_count() == c0 + 1u,
                       "narrow D=256 BF16 residual_rms_norm must hit fused kernel");
            assert_bit_exact(hn_fus, hn_ref, "residual_rms_norm narrow D=256 h_out");
            assert_bit_exact(nn_fus, nn_ref, "residual_rms_norm narrow D=256 norm_out");
        }
    }

    // (a) Raw uint16_t bit-pattern extremes readback + 0-ULP parity on 2D and 3D shapes.
    {
        constexpr int rows = 8;
        std::vector<uint16_t> x_bits(static_cast<size_t>(rows * D), 0x3c00u);
        std::vector<uint16_t> y_bits(static_cast<size_t>(rows * D), 0x3b80u);
        std::vector<uint16_t> w_bits(static_cast<size_t>(D), 0x3f80u);
        const std::array<uint16_t, 6> x_ext{0x7f7fu, 0x8000u, 0x0001u, 0xff7fu, 0x7f80u, 0x7fc0u};
        const std::array<uint16_t, 6> y_ext{0x0000u, 0x8000u, 0x0001u, 0x0000u, 0x0000u, 0x3f80u};
        for (int r = 0; r < rows; ++r) {
            const size_t base = static_cast<size_t>(r) * D;
            for (int c = 0; c < D; ++c) {
                const uint32_t h = static_cast<uint32_t>(r * 1315423911u + c * 2654435761u);
                x_bits[base + c] = static_cast<uint16_t>(0x3e00u | (h & 0x01ffu));
                y_bits[base + c] = static_cast<uint16_t>(0xbe00u | ((h >> 9) & 0x01ffu));
                if (r == 0) {
                    w_bits[static_cast<size_t>(c)] = static_cast<uint16_t>(0x3f00u | ((h >> 18) & 0x00ffu));
                }
            }
        }
        // Inject raw BF16 extremes into distinct rows so non-finite rows stay isolated.
        for (size_t i = 0; i < x_ext.size(); ++i) {
            const size_t base = i * D;
            x_bits[base] = x_ext[i];
            y_bits[base] = y_ext[i];
        }
        Array x = mx::view(Array(x_bits.data(), {rows, D}, mx::uint16), mx::bfloat16);
        Array y = mx::view(Array(y_bits.data(), {rows, D}, mx::uint16), mx::bfloat16);
        Array w1d = mx::view(Array(w_bits.data(), {D}, mx::uint16), mx::bfloat16);
        mx::eval({x, y, w1d});

        Array x_u16 = mx::contiguous(mx::view(x, mx::uint16));
        mx::eval(x_u16);
        const uint16_t* xp = x_u16.data<uint16_t>();
        check_true(xp[0] == 0x7f7fu && xp[D] == 0x8000u && xp[2 * D] == 0x0001u,
                   "raw uint16_t extremes readback must preserve 0x7f7f, -0.0, and 0x0001");

        auto [h_ref, n_ref] = [&] {
            EnvGuard off("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM", "0");
            const uint64_t c0 = q35::residual_rms_norm_dispatch_count();
            auto res = q35::residual_rms_norm_bf16(x, y, w1d, eps);
            mx::eval({res.first, res.second});
            check_true(q35::residual_rms_norm_dispatch_count() == c0,
                       "VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM=0 must dispatch 0 kernels");
            return res;
        }();

        {
            EnvGuard on("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM", "1");
            const uint64_t c0 = q35::residual_rms_norm_dispatch_count();
            auto [h_fus, n_fus] = q35::residual_rms_norm_bf16(x, y, w1d, eps);
            mx::eval({h_fus, n_fus});
            check_true(q35::residual_rms_norm_dispatch_count() == c0 + (wide_ok ? 1u : 0u),
                       "D=5120 BF16 residual_rms_norm dispatch count must match wide_qualified");
            assert_bit_exact(h_fus, h_ref, "residual_rms_norm extremes h_out (1D w)");
            assert_bit_exact(n_fus, n_ref, "residual_rms_norm extremes norm_out (1D w)");

            // 3D shape {2, 4, D}.
            Array x3 = mx::reshape(x, {2, 4, D});
            Array y3 = mx::reshape(y, {2, 4, D});
            const uint64_t c3 = q35::residual_rms_norm_dispatch_count();
            auto [h3_fus, n3_fus] = q35::residual_rms_norm_bf16(x3, y3, w1d, eps);
            mx::eval({h3_fus, n3_fus});
            check_true(q35::residual_rms_norm_dispatch_count() == c3 + (wide_ok ? 1u : 0u),
                       "3D {2, 4, 5120} residual_rms_norm dispatch count must match wide_qualified");
            assert_bit_exact(h3_fus, mx::reshape(h_ref, {2, 4, D}), "residual_rms_norm 3D h_out");
            assert_bit_exact(n3_fus, mx::reshape(n_ref, {2, 4, D}), "residual_rms_norm 3D norm_out");
        }
    }

    // (b) 8-block qNaN physical poison pool hard address reuse verification.
    {
        constexpr int rows = 32;
        Array x = mx::astype(mx::random::normal({rows, D}, mx::float32, 0.0f, 1.0f, mx::random::key(8101u)),
                             mx::bfloat16);
        Array y = mx::astype(mx::random::normal({rows, D}, mx::float32, 0.0f, 1.0f, mx::random::key(8102u)),
                             mx::bfloat16);
        Array w = mx::astype(mx::random::normal({D}, mx::float32, 1.0f, 0.25f, mx::random::key(8103u)),
                             mx::bfloat16);
        mx::eval({x, y, w});

        auto [h_ref, n_ref] = [&] {
            EnvGuard off("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM", "0");
            auto res = q35::residual_rms_norm_bf16(x, y, w, eps);
            mx::eval({res.first, res.second});
            return res;
        }();

        mx::synchronize();
        mx::clear_cache();
        std::set<const void*> poisoned;
        {
            std::vector<Array> trash;
            trash.reserve(8);
            for (int i = 0; i < 8; ++i) {
                Array t = mx::view(mx::full({rows, D}, uint16_t(0x7fc0u), mx::uint16), mx::bfloat16);
                mx::eval(t);
                poisoned.insert(t.data<void>());
                trash.push_back(std::move(t));
            }
        }
        mx::synchronize();

        {
            EnvGuard on("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM", "1");
            const uint64_t c0 = q35::residual_rms_norm_dispatch_count();
            auto [h_fus, n_fus] = q35::residual_rms_norm_bf16(x, y, w, eps);
            mx::eval({h_fus, n_fus});
            mx::synchronize();
            check_true(q35::residual_rms_norm_dispatch_count() == c0 + (wide_ok ? 1u : 0u),
                       "qNaN pool residual_rms_norm dispatch count must match wide_qualified");
            check_true(poisoned.count(h_fus.data<void>()) == 1 &&
                           poisoned.count(n_fus.data<void>()) == 1,
                       "qNaN pool residual_rms_norm outputs must reuse poisoned pool buffers");
            assert_bit_exact(h_fus, h_ref, "qNaN pool residual_rms_norm h_out");
            assert_bit_exact(n_fus, n_ref, "qNaN pool residual_rms_norm norm_out");
        }
    }

    // (c) Lazy non-contiguous slices fed into residual_rms_norm_bf16.
    {
        constexpr int rows = 16;
        Array x_wide = mx::astype(
            mx::random::normal({rows, D + 512}, mx::float32, 0.0f, 1.0f, mx::random::key(8201u)),
            mx::bfloat16);
        Array y_wide = mx::astype(
            mx::random::normal({rows, D * 2}, mx::float32, 0.0f, 1.0f, mx::random::key(8202u)),
            mx::bfloat16);
        Array w = mx::astype(
            mx::random::normal({D}, mx::float32, 1.0f, 0.2f, mx::random::key(8203u)),
            mx::bfloat16);
        mx::eval({x_wide, y_wide, w});

        Array x_lazy = mx::slice(x_wide, {0, 128}, {rows, 128 + D});
        Array y_lazy = mx::slice(y_wide, {0, 0}, {rows, D * 2}, {1, 2});
        check_true(!x_lazy.is_available(), "x_lazy must be unevaluated before dispatch");
        check_true(!y_lazy.is_available(), "y_lazy must be unevaluated before dispatch");

        EnvGuard on("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM", "1");
        const uint64_t c0 = q35::residual_rms_norm_dispatch_count();
        auto [h_fus, n_fus] = q35::residual_rms_norm_bf16(x_lazy, y_lazy, w, eps);
        check_true(q35::residual_rms_norm_dispatch_count() == c0 + (wide_ok ? 1u : 0u),
                   "lazy non-contiguous slices dispatch count must match wide_qualified");
        mx::eval({h_fus, n_fus, x_lazy, y_lazy});

        check_true(!x_lazy.flags().row_contiguous && x_lazy.strides()[0] == D + 512 &&
                       x_lazy.strides()[1] == 1,
                   "x_lazy must retain non-contiguous strides {D+512, 1}");
        check_true(!y_lazy.flags().row_contiguous && y_lazy.strides()[0] == D * 2 &&
                       y_lazy.strides()[1] == 2,
                   "y_lazy must retain non-contiguous strides {2*D, 2}");

        Array x_ref_in = mx::contiguous(x_lazy);
        Array y_ref_in = mx::contiguous(y_lazy);
        EnvGuard off("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM", "0");
        auto [h_ref, n_ref] = q35::residual_rms_norm_bf16(x_ref_in, y_ref_in, w, eps);
        mx::eval({h_ref, n_ref});
        assert_bit_exact(h_fus, h_ref, "lazy non-contiguous residual_rms_norm h_out");
        assert_bit_exact(n_fus, n_ref, "lazy non-contiguous residual_rms_norm norm_out");
    }

    // (d) Single-factor negative cases and CPU fallback must dispatch 0 kernels and match stock.
    {
        EnvGuard on("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM", "1");
        auto check_zero_hit = [&](const Array& x, const Array& y, const Array& w, const char* label) {
            const uint64_t c0 = q35::residual_rms_norm_dispatch_count();
            auto [hf, nf] = q35::residual_rms_norm_bf16(x, y, w, eps);
            mx::eval({hf, nf});
            check_true(q35::residual_rms_norm_dispatch_count() == c0, label);
            Array hr = x + y;
            Array nr = mx::fast::rms_norm(hr, w, eps);
            mx::eval({hr, nr});
            assert_bit_exact(hf, hr, label);
            assert_bit_exact(nf, nr, label);
        };

        // D=4 (< 8)
        check_zero_hit(mx::ones({2, 4}, mx::bfloat16), mx::ones({2, 4}, mx::bfloat16),
                       mx::ones({4}, mx::bfloat16), "negative D=4 must fall back");
        // D=10 (D % 4 != 0)
        check_zero_hit(mx::ones({2, 10}, mx::bfloat16), mx::ones({2, 10}, mx::bfloat16),
                       mx::ones({10}, mx::bfloat16), "negative D=10 must fall back");
        // D=8196 (> 8192)
        check_zero_hit(mx::ones({1, 8196}, mx::bfloat16), mx::ones({1, 8196}, mx::bfloat16),
                       mx::ones({8196}, mx::bfloat16), "negative D=8196 must fall back");
        // 2D weights {1, D} and {D, 1} must be rejected with 0 fused hits and match stock MLX.
        const std::array<mx::Shape, 2> bad_w_shapes{mx::Shape{1, 16}, mx::Shape{16, 1}};
        for (const mx::Shape& bad_w_shape : bad_w_shapes) {
            const uint64_t c0 = q35::residual_rms_norm_dispatch_count();
            bool threw_fused = false;
            bool threw_stock = false;
            try {
                auto [hf, nf] = q35::residual_rms_norm_bf16(
                    mx::ones({2, 16}, mx::bfloat16), mx::ones({2, 16}, mx::bfloat16),
                    mx::ones(bad_w_shape, mx::bfloat16), eps);
                mx::eval({hf, nf});
            } catch (const std::exception&) {
                threw_fused = true;
            }
            check_true(q35::residual_rms_norm_dispatch_count() == c0,
                       "non-1D weight {1, D} or {D, 1} must dispatch 0 fused kernels");
            try {
                Array hr = mx::ones({2, 16}, mx::bfloat16) + mx::ones({2, 16}, mx::bfloat16);
                Array nr = mx::fast::rms_norm(hr, mx::ones(bad_w_shape, mx::bfloat16), eps);
                mx::eval({hr, nr});
            } catch (const std::exception&) {
                threw_stock = true;
            }
            check_true(threw_fused == threw_stock,
                       "non-1D weight fallback behavior must match stock MLX");
        }
        // Empty rows=0
        check_zero_hit(mx::zeros({0, D}, mx::bfloat16), mx::zeros({0, D}, mx::bfloat16),
                       mx::ones({D}, mx::bfloat16), "negative rows=0 must fall back");
        // FP32 dtype
        check_zero_hit(mx::ones({2, 16}, mx::float32), mx::ones({2, 16}, mx::float32),
                       mx::ones({16}, mx::float32), "negative float32 dtype must fall back");

        // CPU device fallback
        mx::set_default_device(mx::Device::cpu);
        const uint64_t cpu0 = q35::residual_rms_norm_dispatch_count();
        auto [hc, nc] = q35::residual_rms_norm_bf16(
            mx::ones({2, D}, mx::bfloat16), mx::ones({2, D}, mx::bfloat16),
            mx::ones({D}, mx::bfloat16), eps);
        mx::eval({hc, nc});
        check_true(q35::residual_rms_norm_dispatch_count() == cpu0,
                   "CPU device must dispatch 0 residual_rms_norm kernels");
        mx::set_default_device(mx::Device::gpu);
    }

    std::printf("  [PASS] residual_rms_norm_bf16 (D=5120 wide-row probe, extremes, qNaN pool, lazy views, guards)\n");
}

}  // namespace

int main() {
    if (!mx::metal::is_available()) {
        std::printf("SKIP: Metal GPU unavailable\n");
        return 0;
    }
    mx::set_default_device(mx::Device::gpu);
    std::printf("=== native_qwen35_qk_norm_rope ===\n");
    for (const auto q_dtype : {mx::bfloat16, mx::float32}) {
        for (const auto k_dtype : {mx::bfloat16, mx::float32}) {
            test_direct_parity_and_extremes(q_dtype, k_dtype);
        }
    }
    test_lazy_inputs();
    test_all_five_entry_points();
    test_guards_and_boundaries();
    test_qnan_pool_poisoning();
    test_full_layer_peak_memory();
    test_residual_rms_norm_bf16();
    std::printf("ALL PASS\n");
    return 0;
}
