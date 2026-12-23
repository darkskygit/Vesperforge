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
        const auto* g = got.data<uint16_t>();
        const auto* r = ref.data<uint16_t>();
        size_t mismatches = 0;
        size_t first = 0;
        for (size_t i = 0; i < nbytes / 2; ++i) {
            if (g[i] != r[i]) {
                if (mismatches == 0) first = i;
                ++mismatches;
            }
        }
        std::fprintf(stderr, "FAIL [%s]: %zu mismatches (first idx=%zu got=0x%04x ref=0x%04x)\n",
                     label, mismatches, first, g[first], r[first]);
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

// 1. Direct full_qk_norm_rope 0-ULP parity across yarn=0/1, normal + extreme values + unevaluated graph.
void test_direct_parity_and_extremes() {
    auto weights = make_norm_weights(101u);
    for (bool yarn : {false, true}) {
        const vf::attention_detail::RotaryEmbedding rotary(yarn);
        for (int rows : {1, 2, 4, 8, 17, 64}) {
            auto in = make_full_inputs(rows, 200u + static_cast<uint32_t>(rows) + (yarn ? 1000u : 0u));
            auto pos = make_positions(rows, 1000 + rows * 7);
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
                          h, static_cast<size_t>(r * 13 + h));
            }
            for (int h = 0; h < q35::kv_heads; ++h) {
                fill_head(&k_bits[(static_cast<size_t>(r) * q35::kv_heads + h) * q35::head_dim],
                          h, static_cast<size_t>(r * 11 + h));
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
    std::printf("  [PASS] direct parity (yarn=0/1, normal, extreme+qNaN, lazy matmul)\n");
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

    // (e) batch_attention (full attention, 2 decode lanes of 1 row each, exact per-lane vs NAX batched)
    for (bool use_nax_sdpa : {false, true}) {
        vf::precision::Context ctx;
        ctx.phase = vf::precision::Phase::decode;
        ctx.plan = use_nax_sdpa ? vf::precision::c_verify_nax_sdpa : vf::precision::exact;
        vf::precision::Scope scope(ctx);
        const bool expect_batched = use_nax_sdpa && vf::qwen27_pair_sdpa::nax_available();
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
                       expect_batched ? "batch_attention NAX batched branch must report exact 1 call"
                                      : "batch_attention per-lane branch must report exact 2 calls");
            return out;
        }();
        assert_bit_exact(got_out, ref_out, "batch_attention out");
        assert_bit_exact(*got_c0.keys, *ref_c0.keys, "batch_attention lane0 keys");
        assert_bit_exact(*got_c1.keys, *ref_c1.keys, "batch_attention lane1 keys");
        std::printf("    batch_attention(%s): branch=%s calls=%llu\n",
                    use_nax_sdpa ? "c_verify_nax_sdpa" : "exact",
                    expect_batched ? "batched-1" : "per-lane-2",
                    static_cast<unsigned long long>(expected_calls));
    }

    std::printf("  [PASS] all 5 entry points (dispatch counters + 0-ULP)\n");
}

// 3. CPU guard, M==0 safety, and non-BF16 fallback (all must report 0 fused calls).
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

    // (c) Non-BF16 weight fallback
    {
        EnvGuard on("VESPERFORGE_QWEN35_FUSED_QK_ROPE", nullptr);
        auto weights_fp32 = make_norm_weights(503u, mx::float32);
        auto in = make_full_inputs(4, 504u);
        auto pos = make_positions(4, 20);
        q35::qk_norm_rope_kernel_calls = 0;
        auto [q, k] = q35::full_qk_norm_rope(weights_fp32, kAttnName, in.qg, in.k, pos, rotary, true);
        mx::eval(q, k);
        check_true(q35::qk_norm_rope_kernel_calls == 0, "FP32 weight must fall back to stock");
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

}  // namespace

int main() {
    if (!mx::metal::is_available()) {
        std::printf("SKIP: Metal GPU unavailable\n");
        return 0;
    }
    mx::set_default_device(mx::Device::gpu);
    std::printf("=== native_qwen35_qk_norm_rope ===\n");
    test_direct_parity_and_extremes();
    test_all_five_entry_points();
    test_guards_and_boundaries();
    test_qnan_pool_poisoning();
    test_full_layer_peak_memory();
    std::printf("ALL PASS\n");
    return 0;
}
