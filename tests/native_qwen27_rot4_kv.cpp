// Verify rotated 4-bit KV slab storage, Metal 4 INT8 NAX attention kernels,
// NaN tail isolation, sink boundary chunking, multi-lane batching, zero-copy
// transaction rollback with exact replay, session snapshot round-trip, and
// exact 0-ULP preservation for Qwen3.8-27B full attention.
//
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_qwen27_rot4_kv.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -framework Foundation \
//     -framework Metal -o target/native_qwen27_rot4_kv

#include "precision.hpp"
#include "qwen27_rot4_kv.hpp"
#include "qwen35.hpp"
#include "qwen35_decode_eval.hpp"
#include "session_snapshot.hpp"
#include "session_transaction.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace mx = mlx::core;
namespace rot4 = vf::qwen27_rot4_kv;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("FAIL: " + msg);
    }
}

mx::array rand_bf16(const mx::Shape& shape, uint32_t seed, float scale = 1.0f) {
    auto a = mx::astype(
        mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed)),
        mx::bfloat16);
    mx::eval(a);
    return a;
}

float rel_l2(const mx::array& actual, const mx::array& ref) {
    auto a = mx::astype(actual, mx::float32);
    auto b = mx::astype(ref, mx::float32);
    auto diff = a - b;
    const float num = std::sqrt(mx::sum(mx::square(diff)).item<float>());
    const float den = std::sqrt(mx::sum(mx::square(b)).item<float>());
    return den > 0.0f ? (num / den) : num;
}

bool all_finite(const mx::array& a) {
    return mx::all(mx::isfinite(mx::astype(a, mx::float32))).item<bool>();
}

// CPU reference for unsigned Sylvester H_256 / 16.
void fwht256_cpu(std::array<float, 256>& v) {
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = v[static_cast<size_t>(i + j)];
                const float b = v[static_cast<size_t>(i + j + len)];
                v[static_cast<size_t>(i + j)] = a + b;
                v[static_cast<size_t>(i + j + len)] = a - b;
            }
        }
    }
    for (float& x : v) {
        x *= 0.0625f;
    }
}

// Test 1: H_256 orthogonality, quantize/dequantize round-trip, and Prefill/Decode NAX parity.
void test_h256_quant_and_attention_parity() {
    std::printf("[1/7] H_256 orthogonality, quant round-trip, and NAX attention parity...\n");

    // Check H_256 involution and quantize/dequantize against CPU reference.
    auto k_in = rand_bf16({rot4::kv_heads, 16, rot4::head_dim}, 1001u, 1.5f);
    auto v_in = rand_bf16({rot4::kv_heads, 16, rot4::head_dim}, 1002u, 1.5f);
    rot4::Cache cache;
    // Append 128 sink tokens + 16 rotated tokens.
    auto k_sink = rand_bf16({rot4::kv_heads, 128, rot4::head_dim}, 1003u, 1.0f);
    auto v_sink = rand_bf16({rot4::kv_heads, 128, rot4::head_dim}, 1004u, 1.0f);
    rot4::append_kv(cache, k_sink, v_sink, 0);
    rot4::append_kv(cache, k_in, v_in, 128);
    auto [k_deq, v_deq] = rot4::dequantize_rot4_to_fp32_kv(cache, 144);
    mx::eval(k_deq, v_deq);

    // Compare row 0 of head 0 in rotated region against CPU H_256 + sym4 + inv H_256.
    auto k_in_f32 = mx::astype(k_in, mx::float32);
    mx::eval(k_in_f32);
    std::array<float, 256> cpu_vec{};
    std::memcpy(cpu_vec.data(), k_in_f32.data<float>(), 256 * sizeof(float));
    auto orig = cpu_vec;
    fwht256_cpu(cpu_vec);
    auto inv_check = cpu_vec;
    fwht256_cpu(inv_check);
    for (size_t i = 0; i < 256; ++i) {
        require(std::fabs(inv_check[i] - orig[i]) < 1e-4f, "H_256 involution mismatch");
    }
    float absmax = 0.0f;
    for (float x : cpu_vec) absmax = std::max(absmax, std::fabs(x));
    const float sc_f = static_cast<float>(mx::array(absmax / 7.0f, mx::float16).item<mx::float16_t>());
    for (float& x : cpu_vec) {
        const int q = std::clamp(static_cast<int>(std::rint(x / sc_f)), -7, 7);
        x = static_cast<float>(q) * sc_f;
    }
    fwht256_cpu(cpu_vec);

    auto k_deq_row = mx::contiguous(mx::slice(k_deq, {0, 128, 0}, {1, 129, 256}));
    mx::eval(k_deq_row);
    const float* gpu_ptr = k_deq_row.data<float>();
    float max_diff = 0.0f;
    for (size_t i = 0; i < 256; ++i) {
        max_diff = std::max(max_diff, std::fabs(gpu_ptr[i] - cpu_vec[i]));
    }
    require(max_diff < 1e-3f, "GPU rot4 quant/dequant differs from CPU reference: " + std::to_string(max_diff));

    // Attention parity across lengths and query row counts.
    const std::vector<int> lengths = {1, 64, 128, 129, 159, 160, 256, 513, 2048, 8193};
    const int max_len = lengths.back();
    auto all_k = rand_bf16({rot4::kv_heads, max_len, rot4::head_dim}, 1101u, 1.0f);
    auto all_v = rand_bf16({rot4::kv_heads, max_len, rot4::head_dim}, 1102u, 1.0f);

    rot4::Cache full_cache;
    rot4::append_kv(full_cache, all_k, all_v, 0);
    mx::eval(*full_cache.sink_keys, *full_cache.sink_values,
             *full_cache.k_packed, *full_cache.k_scale,
             *full_cache.v_packed, *full_cache.v_scale);

    uint32_t seed = 1200u;
    for (int len : lengths) {
        const std::vector<int> row_counts = (len <= 160)
            ? std::vector<int>{1, 2, 4, 8, 16}
            : std::vector<int>{1, 2, 3, 4, 8, 16, 64};
        for (int rows : row_counts) {
            if (rows > len) continue;
            const int past = len - rows;
            auto q = rand_bf16({rows, rot4::query_heads, rot4::head_dim}, seed++, 1.0f);
            auto qg = rand_bf16({rows, 2 * rot4::query_width}, seed++, 2.0f);

            auto ref = rot4::attend_gated_replay_exact(q, qg, full_cache, past);
            auto prefill_out = rot4::attend_gated_prefill(q, qg, full_cache, past);
            mx::eval(ref, prefill_out);
            require(all_finite(prefill_out), "prefill output non-finite at len=" + std::to_string(len));
            const float prefill_err = rel_l2(prefill_out, ref);
            const float tol = (len <= rot4::kSinkTokens) ? 0.01f : 0.025f;
            require(prefill_err <= tol,
                    "prefill rel_L2=" + std::to_string(prefill_err) + " > " + std::to_string(tol) +
                    " at len=" + std::to_string(len) + " rows=" + std::to_string(rows));

            if (rows <= 16) {
                const std::array<const rot4::Cache*, 1> cs{&full_cache};
                const std::array<int, 1> ps{past};
                auto dec_out = rot4::attend_gated_nax_batch(q, qg, cs, ps, rows);
                mx::eval(dec_out);
                require(all_finite(dec_out), "decode output non-finite at len=" + std::to_string(len));
                const float dec_err = rel_l2(dec_out, ref);
                require(dec_err <= tol,
                        "decode rel_L2=" + std::to_string(dec_err) + " > " + std::to_string(tol) +
                        " at len=" + std::to_string(len) + " rows=" + std::to_string(rows));
            }
        }
    }
    std::printf("  PASS\n");
}

// Test 2: NaN poisoning in out-of-bounds tail slots of sink and rot4 slabs.
void test_nan_poisoning_tails() {
    std::printf("[2/7] NaN poisoning tail isolation...\n");
    const std::vector<int> lengths = {129, 130, 159, 161, 255};
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    for (int len : lengths) {
        auto k = rand_bf16({rot4::kv_heads, len, rot4::head_dim}, 2000u + static_cast<uint32_t>(len), 1.0f);
        auto v = rand_bf16({rot4::kv_heads, len, rot4::head_dim}, 2500u + static_cast<uint32_t>(len), 1.0f);

        rot4::Cache clean;
        rot4::append_kv(clean, k, v, 0);
        mx::eval(*clean.sink_keys, *clean.sink_values,
                 *clean.k_packed, *clean.k_scale, *clean.v_packed, *clean.v_scale);

        rot4::Cache poisoned = clean;
        const int rot_len = len - rot4::kSinkTokens;
        const int rot_cap = poisoned.k_packed->shape(1);
        require(rot_cap > rot_len, "expected spare rot4 capacity for poisoning");

        auto poison_u8 = mx::full({rot4::kv_heads, rot_cap - rot_len, rot4::packed_dim},
                                  static_cast<uint8_t>(0xFF), mx::uint8);
        auto poison_f16 = mx::full({rot4::kv_heads, rot_cap - rot_len}, qnan, mx::float16);
        poisoned.k_packed = mx::slice_update(*poisoned.k_packed, poison_u8,
                                             {0, rot_len, 0}, {rot4::kv_heads, rot_cap, rot4::packed_dim});
        poisoned.v_packed = mx::slice_update(*poisoned.v_packed, poison_u8,
                                             {0, rot_len, 0}, {rot4::kv_heads, rot_cap, rot4::packed_dim});
        poisoned.k_scale = mx::slice_update(*poisoned.k_scale, poison_f16,
                                            {0, rot_len}, {rot4::kv_heads, rot_cap});
        poisoned.v_scale = mx::slice_update(*poisoned.v_scale, poison_f16,
                                            {0, rot_len}, {rot4::kv_heads, rot_cap});
        mx::eval(*poisoned.k_packed, *poisoned.k_scale, *poisoned.v_packed, *poisoned.v_scale);

        for (int rows : {1, 2, 4, 16}) {
            const int past = len - rows;
            auto q = rand_bf16({rows, rot4::query_heads, rot4::head_dim}, 2900u + static_cast<uint32_t>(rows), 1.0f);
            auto qg = rand_bf16({rows, 2 * rot4::query_width}, 2950u + static_cast<uint32_t>(rows), 2.0f);

            const std::array<const rot4::Cache*, 1> c_clean{&clean};
            const std::array<const rot4::Cache*, 1> c_pois{&poisoned};
            const std::array<int, 1> ps{past};
            auto dec_clean = rot4::attend_gated_nax_batch(q, qg, c_clean, ps, rows);
            auto dec_pois = rot4::attend_gated_nax_batch(q, qg, c_pois, ps, rows);
            auto pre_clean = rot4::attend_gated_prefill(q, qg, clean, past);
            auto pre_pois = rot4::attend_gated_prefill(q, qg, poisoned, past);
            mx::eval(dec_clean, dec_pois, pre_clean, pre_pois);

            require(all_finite(dec_pois), "decode poisoned NaN at len=" + std::to_string(len));
            require(all_finite(pre_pois), "prefill poisoned NaN at len=" + std::to_string(len));
            require(mx::array_equal(mx::view(dec_clean, mx::uint16), mx::view(dec_pois, mx::uint16)).item<bool>(),
                    "decode output changed under tail poisoning at len=" + std::to_string(len));
            require(mx::array_equal(mx::view(pre_clean, mx::uint16), mx::view(pre_pois, mx::uint16)).item<bool>(),
                    "prefill output changed under tail poisoning at len=" + std::to_string(len));
        }
    }

    // Check sink_keys and sink_values tail NaN isolation for len = 65 < 128.
    {
        constexpr int sink_len = 65;
        auto k = rand_bf16({rot4::kv_heads, sink_len, rot4::head_dim}, 2801u, 1.0f);
        auto v = rand_bf16({rot4::kv_heads, sink_len, rot4::head_dim}, 2802u, 1.0f);
        rot4::Cache clean;
        rot4::append_kv(clean, k, v, 0);
        mx::eval(*clean.sink_keys, *clean.sink_values);

        rot4::Cache poisoned = clean;
        const int sink_cap = poisoned.sink_keys->shape(1);
        require(sink_cap > sink_len, "expected spare sink capacity for poisoning");
        auto poison_bf = mx::full({rot4::kv_heads, sink_cap - sink_len, rot4::head_dim},
                                  qnan, mx::bfloat16);
        poisoned.sink_keys = mx::slice_update(*poisoned.sink_keys, poison_bf,
                                              {0, sink_len, 0}, {rot4::kv_heads, sink_cap, rot4::head_dim});
        poisoned.sink_values = mx::slice_update(*poisoned.sink_values, poison_bf,
                                                {0, sink_len, 0}, {rot4::kv_heads, sink_cap, rot4::head_dim});
        mx::eval(*poisoned.sink_keys, *poisoned.sink_values);

        for (int rows : {1, 2, 16}) {
            const int past = sink_len - rows;
            auto q = rand_bf16({rows, rot4::query_heads, rot4::head_dim}, 2810u + static_cast<uint32_t>(rows), 1.0f);
            auto qg = rand_bf16({rows, 2 * rot4::query_width}, 2820u + static_cast<uint32_t>(rows), 2.0f);
            const std::array<const rot4::Cache*, 1> c_clean{&clean};
            const std::array<const rot4::Cache*, 1> c_pois{&poisoned};
            const std::array<int, 1> ps{past};
            auto dec_clean = rot4::attend_gated_nax_batch(q, qg, c_clean, ps, rows);
            auto dec_pois = rot4::attend_gated_nax_batch(q, qg, c_pois, ps, rows);
            auto pre_clean = rot4::attend_gated_prefill(q, qg, clean, past);
            auto pre_pois = rot4::attend_gated_prefill(q, qg, poisoned, past);
            mx::eval(dec_clean, dec_pois, pre_clean, pre_pois);
            require(all_finite(dec_pois), "decode sink tail poisoned NaN at len=65");
            require(all_finite(pre_pois), "prefill sink tail poisoned NaN at len=65");
            require(mx::array_equal(mx::view(dec_clean, mx::uint16), mx::view(dec_pois, mx::uint16)).item<bool>(),
                    "decode output changed under sink tail poisoning at len=65");
            require(mx::array_equal(mx::view(pre_clean, mx::uint16), mx::view(pre_pois, mx::uint16)).item<bool>(),
                    "prefill output changed under sink tail poisoning at len=65");
        }
    }

    // Check prefill q_block=0 (tc=16 < BK=32) when past=0, rows=160 and sink slots [16..32) are NaN.
    {
        constexpr int rows = 160;
        auto k = rand_bf16({rot4::kv_heads, rows, rot4::head_dim}, 2851u, 1.0f);
        auto v = rand_bf16({rot4::kv_heads, rows, rot4::head_dim}, 2852u, 1.0f);
        rot4::Cache clean;
        rot4::append_kv(clean, k, v, 0);
        mx::eval(*clean.sink_keys, *clean.sink_values,
                 *clean.k_packed, *clean.k_scale, *clean.v_packed, *clean.v_scale);

        rot4::Cache poisoned = clean;
        auto poison_bf = mx::full({rot4::kv_heads, 16, rot4::head_dim}, qnan, mx::bfloat16);
        poisoned.sink_keys = mx::slice_update(*poisoned.sink_keys, poison_bf,
                                              {0, 16, 0}, {rot4::kv_heads, 32, rot4::head_dim});
        poisoned.sink_values = mx::slice_update(*poisoned.sink_values, poison_bf,
                                                {0, 16, 0}, {rot4::kv_heads, 32, rot4::head_dim});
        mx::eval(*poisoned.sink_keys, *poisoned.sink_values);

        auto q = rand_bf16({rows, rot4::query_heads, rot4::head_dim}, 2853u, 1.0f);
        auto qg = rand_bf16({rows, 2 * rot4::query_width}, 2854u, 2.0f);
        auto pre_clean = rot4::attend_gated_prefill(q, qg, clean, 0);
        auto pre_pois = rot4::attend_gated_prefill(q, qg, poisoned, 0);
        auto clean_b0 = mx::slice(pre_clean, {0, 0}, {16, rot4::query_width});
        auto pois_b0 = mx::slice(pre_pois, {0, 0}, {16, rot4::query_width});
        mx::eval(clean_b0, pois_b0);
        require(all_finite(pois_b0), "prefill q_block=0 poisoned NaN at past=0 rows=160");
        require(mx::array_equal(mx::view(clean_b0, mx::uint16), mx::view(pois_b0, mx::uint16)).item<bool>(),
                "prefill q_block=0 changed under sink [16..32) NaN poisoning");
    }

    std::printf("  PASS\n");
}

// Test 3: Chunked prefill crossing SINK=128 matches single-shot prefill bit-for-bit.
void test_sink128_chunk_equivalence() {
    std::printf("[3/7] SINK=128 cross-boundary chunking equivalence...\n");
    constexpr int total_len = 300;
    auto k = rand_bf16({rot4::kv_heads, total_len, rot4::head_dim}, 3001u, 1.0f);
    auto v = rand_bf16({rot4::kv_heads, total_len, rot4::head_dim}, 3002u, 1.0f);

    rot4::Cache single;
    rot4::append_kv(single, k, v, 0);

    rot4::Cache chunked;
    const std::array<std::pair<int, int>, 3> chunks{{{0, 100}, {100, 160}, {160, 300}}};
    for (const auto& [s, e] : chunks) {
        rot4::append_kv(
            chunked,
            mx::slice(k, {0, s, 0}, {rot4::kv_heads, e, rot4::head_dim}),
            mx::slice(v, {0, s, 0}, {rot4::kv_heads, e, rot4::head_dim}),
            s);
    }

    auto eq = [](const mx::array& a, const mx::array& b, int rows, bool has_d) {
        auto sa = has_d ? mx::slice(a, {0, 0, 0}, {rot4::kv_heads, rows, a.shape(2)})
                        : mx::slice(a, {0, 0}, {rot4::kv_heads, rows});
        auto sb = has_d ? mx::slice(b, {0, 0, 0}, {rot4::kv_heads, rows, b.shape(2)})
                        : mx::slice(b, {0, 0}, {rot4::kv_heads, rows});
        return mx::array_equal(sa, sb).item<bool>();
    };

    const int rot_rows = total_len - rot4::kSinkTokens;
    require(eq(*single.sink_keys, *chunked.sink_keys, rot4::kSinkTokens, true), "sink_keys mismatch");
    require(eq(*single.sink_values, *chunked.sink_values, rot4::kSinkTokens, true), "sink_values mismatch");
    require(eq(*single.k_packed, *chunked.k_packed, rot_rows, true), "k_packed mismatch");
    require(eq(*single.k_scale, *chunked.k_scale, rot_rows, false), "k_scale mismatch");
    require(eq(*single.v_packed, *chunked.v_packed, rot_rows, true), "v_packed mismatch");
    require(eq(*single.v_scale, *chunked.v_scale, rot_rows, false), "v_scale mismatch");

    auto q = rand_bf16({1, rot4::query_heads, rot4::head_dim}, 3010u, 1.0f);
    auto qg = rand_bf16({1, 2 * rot4::query_width}, 3011u, 2.0f);
    const std::array<const rot4::Cache*, 1> c1{&single}, c2{&chunked};
    const std::array<int, 1> ps{total_len - 1};
    auto o1 = rot4::attend_gated_nax_batch(q, qg, c1, ps, 1);
    auto o2 = rot4::attend_gated_nax_batch(q, qg, c2, ps, 1);
    mx::eval(o1, o2);
    require(mx::array_equal(mx::view(o1, mx::uint16), mx::view(o2, mx::uint16)).item<bool>(),
            "chunked vs single decode output mismatch");
    std::printf("  PASS\n");
}

// Test 4: Multi-lane batching W in {1, 4, 8} x rows in {1, 2, 4, 8, 16}.
void test_batch_width_and_m_routing() {
    std::printf("[4/7] Multi-lane batching W=1..8 and M routing...\n");
    constexpr int max_w = 8;
    std::vector<rot4::Cache> caches(max_w);
    std::vector<int> lens(max_w);
    for (int w = 0; w < max_w; ++w) {
        // Mix lengths below and above 128 and across 4096 boundary.
        lens[w] = (w == 0) ? 100 : (w == 7 ? 4200 : 200 + w * 43);
        auto k = rand_bf16({rot4::kv_heads, lens[w], rot4::head_dim}, 4000u + static_cast<uint32_t>(w * 2), 1.0f);
        auto v = rand_bf16({rot4::kv_heads, lens[w], rot4::head_dim}, 4001u + static_cast<uint32_t>(w * 2), 1.0f);
        rot4::append_kv(caches[w], k, v, 0);
    }

    uint32_t seed = 4500u;
    for (int width : {1, 4, 8}) {
        for (int rows : {1, 2, 4, 8, 16}) {
            const int total_rows = width * rows;
            auto q = rand_bf16({total_rows, rot4::query_heads, rot4::head_dim}, seed++, 1.0f);
            auto qg = rand_bf16({total_rows, 2 * rot4::query_width}, seed++, 2.0f);

            std::vector<const rot4::Cache*> ptrs(width);
            std::vector<int> pasts(width);
            for (int n = 0; n < width; ++n) {
                ptrs[n] = &caches[n];
                pasts[n] = lens[n] - rows;
            }
            auto batched = rot4::attend_gated_nax_batch(q, qg, ptrs, pasts, rows);
            std::vector<mx::array> solo_parts;
            solo_parts.reserve(width);
            for (int n = 0; n < width; ++n) {
                const int r0 = n * rows;
                const int r1 = r0 + rows;
                const std::array<const rot4::Cache*, 1> c1{ptrs[n]};
                const std::array<int, 1> p1{pasts[n]};
                solo_parts.push_back(rot4::attend_gated_nax_batch(
                    mx::slice(q, {r0, 0, 0}, {r1, rot4::query_heads, rot4::head_dim}),
                    mx::slice(qg, {r0, 0}, {r1, 2 * rot4::query_width}),
                    c1, p1, rows));
            }
            auto solo = width == 1 ? solo_parts[0] : mx::concatenate(std::move(solo_parts), 0);
            mx::eval(batched, solo);
            require(all_finite(batched), "batched output non-finite");
            const float diff = rel_l2(batched, solo);
            require(diff <= 0.005f,
                    "batched vs solo mismatch W=" + std::to_string(width) +
                    " rows=" + std::to_string(rows) + " rel_L2=" + std::to_string(diff));
        }
    }
    std::printf("  PASS\n");
}

// Test 5: Zero-copy transaction rollback across rot4 growth + replay_exact under Plan::exact.
void test_rollback_and_replay_exact() {
    std::printf("[5/7] Zero-copy rollback across growth and replay_exact fallback...\n");
    vf::qwen35::Cache cache;
    // Start at length 380 (rot_len = 252, capacity = 256) so 16 decode steps cross 256 -> 512.
    constexpr int init_len = 380;
    auto k0 = rand_bf16({rot4::kv_heads, init_len, rot4::head_dim}, 5001u, 1.0f);
    auto v0 = rand_bf16({rot4::kv_heads, init_len, rot4::head_dim}, 5002u, 1.0f);
    cache.rot4.emplace();
    rot4::append_kv(*cache.rot4, k0, v0, 0);
    cache.length = init_len;

    // Exercise DecodeEvaluation::keep with rot4 active.
    vf::qwen35::DecodeEvaluation eval_ctx(2, 4, 1);
    eval_ctx.keep(cache);
    eval_ctx.finish(*cache.rot4->k_packed);

    const auto mark = vf::transaction::capture(cache);
    require(mark.rot4, "DenseMark should record rot4=true");
    require(cache.rot4->k_packed->shape(1) == 256, "expected initial rot4 capacity 256");

    // Simulate 16 decode steps crossing the 256 -> 512 rot4 capacity boundary.
    for (int step = 0; step < 16; ++step) {
        auto ks = rand_bf16({rot4::kv_heads, 1, rot4::head_dim}, 5100u + static_cast<uint32_t>(step * 2), 1.0f);
        auto vs = rand_bf16({rot4::kv_heads, 1, rot4::head_dim}, 5101u + static_cast<uint32_t>(step * 2), 1.0f);
        rot4::append_kv(*cache.rot4, ks, vs, cache.length);
        cache.length += 1;
    }
    require(cache.rot4->k_packed->shape(1) >= 512, "expected rot4 capacity growth to >= 512");

    // Roll back O(1) without copying buffers.
    const auto id_before = cache.rot4->k_packed->id();
    vf::transaction::restore(cache, mark);
    require(cache.length == init_len, "rollback did not restore cache.length");
    require(cache.rot4->k_packed->id() == id_before, "rollback replaced k_packed buffer");

    // Replay 4 steps under Plan::exact (without k_qwen27_rot4_kv): must use FP32-dequant fallback.
    vf::precision::Context exact_ctx;
    exact_ctx.plan = vf::precision::exact;
    exact_ctx.phase = vf::precision::Phase::decode;
    vf::precision::Scope scope(exact_ctx);
    require(vf::qwen35::use_rot4_kv(cache), "rot4 cache must stay routed through rot4 under exact replay");
    require(vf::qwen35::rot4_exact_replay(cache), "rot4_exact_replay must be true under Plan::exact");

    for (int step = 0; step < 4; ++step) {
        auto ks = rand_bf16({rot4::kv_heads, 1, rot4::head_dim}, 5200u + static_cast<uint32_t>(step * 4), 1.0f);
        auto vs = rand_bf16({rot4::kv_heads, 1, rot4::head_dim}, 5201u + static_cast<uint32_t>(step * 4), 1.0f);
        auto q = rand_bf16({1, rot4::query_heads, rot4::head_dim}, 5202u + static_cast<uint32_t>(step * 4), 1.0f);
        auto qg = rand_bf16({1, 2 * rot4::query_width}, 5203u + static_cast<uint32_t>(step * 4), 2.0f);
        const int past = cache.length;
        rot4::append_kv(*cache.rot4, ks, vs, past);
        cache.length = past + 1;
        auto out = vf::qwen35::full_state_rows_attend(q, qg, cache, past);
        mx::eval(out);
        require(all_finite(out), "replay_exact output non-finite at step " + std::to_string(step));
        require(!cache.keys.has_value() && !cache.values.has_value(), "BF16 keys/values must remain empty");
    }
    std::printf("  PASS\n");
}

// Test 6: SessionSnapshot dense() round-trip with rot4 RowMap{1, -128} and plan isolation.
void test_snapshot_roundtrip() {
    std::printf("[6/7] SessionSnapshot rot4 round-trip and plan isolation...\n");

    // Verify k_qwen27_rot4_kv stays set in both prefill and decode phases (isolating snapshot identity).
    require(vf::precision::for_phase(vf::precision::k_qwen27_rot4_kv, vf::precision::Phase::prefill) ==
            vf::precision::k_qwen27_rot4_kv, "k_qwen27_rot4_kv missing from prefill phase");
    require(vf::precision::for_phase(vf::precision::k_qwen27_rot4_kv, vf::precision::Phase::decode) ==
            vf::precision::k_qwen27_rot4_kv, "k_qwen27_rot4_kv missing from decode phase");
    require(vf::precision::for_phase(vf::precision::k_qwen27_rot4_kv, vf::precision::Phase::prefill) !=
            vf::precision::for_phase(vf::precision::exact, vf::precision::Phase::prefill),
            "rot4 prefill bits must differ from exact");

    for (int len : {256, 512, 768}) {
        vf::qwen35::Cache orig;
        orig.rot4.emplace();
        auto k = rand_bf16({rot4::kv_heads, len, rot4::head_dim}, 6000u + static_cast<uint32_t>(len), 1.0f);
        auto v = rand_bf16({rot4::kv_heads, len, rot4::head_dim}, 6500u + static_cast<uint32_t>(len), 1.0f);
        rot4::append_kv(*orig.rot4, k, v, 0);
        orig.length = len;

        // Export anchor and blocks via ExportOp + block_record_into.
        vf::snapshot::ExportOp exp;
        exp.length = len;
        exp.anchor.put<uint32_t>(vf::snapshot::anchor_magic);
        exp.anchor.put<uint32_t>(vf::snapshot::version);
        exp.anchor.put<uint64_t>(static_cast<uint64_t>(len));
        vf::snapshot::dense(exp, orig, {});

        for (auto& f : exp.fields) {
            if (f) {
                f->storage = vf::snapshot::readable(f->storage);
            }
        }
        std::vector<std::vector<uint8_t>> blocks;
        for (int end = 256; end <= len; end += 256) {
            std::vector<uint8_t> rec;
            vf::snapshot::block_record_into(exp.fields, end, {}, rec);
            blocks.push_back(std::move(rec));
        }

        // Import into a fresh empty Cache via LayoutOp + stage_block + ImportOp.
        vf::qwen35::Cache restored;
        vf::snapshot::LayoutOp layout;
        vf::snapshot::dense(layout, restored, {});
        require(!restored.rot4.has_value(), "LayoutOp must not mutate reset cache");

        const auto plan = vf::snapshot::plan_anchor_capacities(
            exp.anchor.data(), len, layout, 0, 0);
        std::vector<vf::snapshot::Staged> staged(layout.maps.size());
        for (size_t i = 0; i < staged.size(); ++i) {
            staged[i].target_capacity = plan.row_capacities[i];
        }
        for (size_t b = 0; b < blocks.size(); ++b) {
            const int64_t end = static_cast<int64_t>(b + 1) * 256;
            auto rec = vf::snapshot::open_block(blocks[b], end, 0, false);
            vf::snapshot::stage_block(rec.hot, end, len, layout, staged, false);
        }

        vf::snapshot::ImportOp imp{vf::snapshot::Reader(exp.anchor.data()), staged, 0};
        require(imp.anchor.get<uint32_t>() == vf::snapshot::anchor_magic, "anchor magic mismatch");
        require(imp.anchor.get<uint32_t>() == vf::snapshot::version, "anchor version mismatch");
        require(imp.anchor.get<uint64_t>() == static_cast<uint64_t>(len), "anchor length mismatch");
        vf::snapshot::dense(imp, restored, {});
        require(imp.anchor.done(), "anchor has trailing bytes");

        require(restored.length == len && restored.rot4.has_value(), "restored cache missing rot4");
        require(!restored.keys.has_value() && !restored.values.has_value(), "restored BF16 must be empty");

        // Continue decoding one step on both orig and restored and verify bit-exact equality.
        auto k_next = rand_bf16({rot4::kv_heads, 1, rot4::head_dim}, 6900u + static_cast<uint32_t>(len), 1.0f);
        auto v_next = rand_bf16({rot4::kv_heads, 1, rot4::head_dim}, 6901u + static_cast<uint32_t>(len), 1.0f);
        auto q_next = rand_bf16({1, rot4::query_heads, rot4::head_dim}, 6902u + static_cast<uint32_t>(len), 1.0f);
        auto qg_next = rand_bf16({1, 2 * rot4::query_width}, 6903u + static_cast<uint32_t>(len), 2.0f);

        rot4::append_kv(*orig.rot4, k_next, v_next, len);
        rot4::append_kv(*restored.rot4, k_next, v_next, len);
        const std::array<const rot4::Cache*, 1> c1{&*orig.rot4}, c2{&*restored.rot4};
        const std::array<int, 1> ps{len};
        auto o1 = rot4::attend_gated_nax_batch(q_next, qg_next, c1, ps, 1);
        auto o2 = rot4::attend_gated_nax_batch(q_next, qg_next, c2, ps, 1);
        mx::eval(o1, o2);
        require(mx::array_equal(mx::view(o1, mx::uint16), mx::view(o2, mx::uint16)).item<bool>(),
                "snapshot restored decode differs from reference at len=" + std::to_string(len));
    }
    std::printf("  PASS\n");
}

// Test 7: Exact / Auto / Fast path keeps cache.rot4 == std::nullopt and 0-ULP parity.
void test_exact_zero_ulp() {
    std::printf("[7/7] Exact 0-ULP and zero rot4 allocation check...\n");
    vf::precision::Context exact_ctx;
    exact_ctx.plan = vf::precision::exact;
    exact_ctx.phase = vf::precision::Phase::decode;
    vf::precision::Scope scope(exact_ctx);

    vf::qwen35::Cache cache;
    require(!vf::qwen35::use_rot4_kv(cache), "Exact plan must not enable rot4");

    constexpr int len = 260;
    auto k = rand_bf16({rot4::kv_heads, len, rot4::head_dim}, 7001u, 1.0f);
    auto v = rand_bf16({rot4::kv_heads, len, rot4::head_dim}, 7002u, 1.0f);
    vf::qwen35::append_kv(cache.keys, k, 0);
    vf::qwen35::append_kv(cache.values, v, 0);
    cache.length = len;
    require(!cache.rot4.has_value(), "Exact cache must keep rot4 == std::nullopt");

    auto q = rand_bf16({2, rot4::query_heads, rot4::head_dim}, 7003u, 1.0f);
    auto qg = rand_bf16({2, 2 * rot4::query_width}, 7004u, 2.0f);
    auto actual = vf::qwen35::full_state_pair_attend(q, qg, cache, len - 2, true);

    std::vector<mx::array> parts;
    for (int r = 0; r < 2; ++r) {
        const int end = len - 2 + r + 1;
        auto qr = mx::slice(q, {r, 0, 0}, {r + 1, rot4::query_heads, rot4::head_dim});
        auto kr = mx::slice(*cache.keys, {0, 0, 0}, {rot4::kv_heads, end, rot4::head_dim});
        auto vr = mx::slice(*cache.values, {0, 0, 0}, {rot4::kv_heads, end, rot4::head_dim});
        auto out = mx::fast::scaled_dot_product_attention(
            mx::expand_dims(mx::transpose(qr, {1, 0, 2}), 0),
            mx::expand_dims(kr, 0), mx::expand_dims(vr, 0),
            1.0f / 16.0f, -1, "");
        parts.push_back(mx::squeeze(out, 0));
    }
    auto expected = vf::qwen35::full_gate_output(mx::concatenate(std::move(parts), 1), qg);
    mx::eval(actual, expected);
    require(mx::array_equal(mx::view(actual, mx::uint16), mx::view(expected, mx::uint16)).item<bool>(),
            "Exact path drifted from 0-ULP reference");
    require(!cache.rot4.has_value(), "Exact path unexpectedly allocated rot4");

    // Verify fail-closed guard: enabling rot4 on a non-empty BF16 cache must throw.
    bool threw = false;
    try {
        vf::qwen35::ensure_rot4(cache);
    } catch (const std::logic_error&) {
        threw = true;
    }
    require(threw, "ensure_rot4 must throw on a non-empty BF16 cache");
    std::printf("  PASS\n");
}

}  // namespace

int main() {
    if (mx::default_device() != mx::Device::gpu) {
        std::printf("SKIP: GPU required\n");
        return 0;
    }
    if (!rot4::nax_available()) {
        std::printf("SKIP: Metal 4 NAX required\n");
        return 0;
    }
    test_h256_quant_and_attention_parity();
    test_nan_poisoning_tails();
    test_sink128_chunk_equivalence();
    test_batch_width_and_m_routing();
    test_rollback_and_replay_exact();
    test_snapshot_roundtrip();
    test_exact_zero_ulp();
    std::printf("ALL 7 TESTS PASSED\n");
    return 0;
}
