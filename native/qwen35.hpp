#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "row_contiguous.hpp"
#include "attention.hpp"
#include "qwen27_pair_sdpa.hpp"
#include "qwen27_rot4_kv.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vf::qwen35 {

inline constexpr int hidden_size = 5120;
inline constexpr int intermediate_size = 17408;
inline constexpr int kv_heads = 4;
inline constexpr int query_heads = attention_detail::full_heads;
inline constexpr int head_dim = attention_detail::full_head_dim;
inline constexpr int query_width = query_heads * head_dim;
inline constexpr auto norm_name = "language_model.model.norm.weight";

struct Cache {
    AttentionCache delta;
    std::optional<Array> keys;
    std::optional<Array> values;
    std::optional<qwen27_rot4_kv::Cache> rot4;
    int length = 0;
    int max_capacity = 0;
};

inline bool use_rot4_kv(const Cache& cache) {
    return precision::current().has(precision::k_qwen27_rot4_kv) || cache.rot4.has_value();
}

inline bool rot4_exact_replay(const Cache& cache) {
    return !precision::current().has(precision::k_qwen27_rot4_kv) && cache.rot4.has_value();
}

inline void ensure_rot4(Cache& cache) {
    if (!cache.rot4) {
        if (cache.length > 0) {
            throw std::logic_error("cannot enable rot4 KV on a non-empty BF16 cache");
        }
        cache.keys.reset();
        cache.values.reset();
        cache.rot4.emplace();
    }
}

// Keep native MLX head-major K/V storage and feed SDPA only the initialized prefix.
inline Array append_kv(std::optional<Array>& buffer, const Array& block, int past,
                       int max_capacity = 0, bool* large_replacement = nullptr,
                       std::vector<Array>* async_release = nullptr,
                       bool* retired_slab = nullptr) {
    // Admission reserves one old KV layer, so retire replacements at every capacity.
    return attention_detail::append_kv(buffer, block, past, true, max_capacity, large_replacement,
                                       async_release, /*eager_min_override=*/0, retired_slab);
}

inline Array norm(const Weights& weights, const Array& x, const std::string& name) {
    return mx::fast::rms_norm(x, weights.get(name), attention_detail::eps);
}

struct FullInputs {
    Array qg, k, v;

    FullInputs lane(int index, int rows = 1) const {
        return segment(index * rows, rows);
    }

    // Slice whole rows, leaving the projected buffers shared between lanes.
    FullInputs segment(int offset, int rows) const {
        auto row = [offset, rows](const Array& x) {
            return mx::slice(x, {offset, 0}, {offset + rows, x.shape(1)});
        };
        return {row(qg), row(k), row(v)};
    }
};

inline FullInputs full_inputs(const Weights& weights, const std::string& name,
                              const Array& x, bool exact_lanes = false) {
    return {weights.linear(x, name + ".q_proj", exact_lanes),
            weights.linear(x, name + ".k_proj", exact_lanes),
            weights.linear(x, name + ".v_proj", exact_lanes)};
}

inline Array full_gate_output(const Array& sdpa_out, const Array& qg_rows,
                              bool head_major = true);

inline Array sdpa_to_blhd(const Array& attended, int rows) {
    return mx::reshape(mx::transpose(attended, {0, 2, 1, 3}),
                       {rows, query_heads, head_dim});
}

inline thread_local uint64_t qk_norm_rope_kernel_calls = 0;

// Set VESPERFORGE_QWEN35_FUSED_QK_ROPE=0 to select the stock Q/K norm and RoPE path.
inline bool qk_norm_rope_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const auto* value = std::getenv("VESPERFORGE_QWEN35_FUSED_QK_ROPE");
    return !value || std::string_view(value) != "0";
}

inline std::pair<Array, Array> qk_norm_rope_fused(
    const Array& qg, const Array& k_in, const Array& q_weight, const Array& k_weight,
    const Array& positions, const attention_detail::RotaryEmbedding& rotary,
    bool transpose_q, mx::StreamOrDevice stream = {}) {
    static_assert(attention_detail::RotaryEmbedding::dim <= head_dim);
    static_assert(attention_detail::RotaryEmbedding::half == 32);
    static const auto kernel = vf::metal_kernel(
        "vf_qwen35_qk_norm_rope",
        {"qg", "k_in", "q_weight", "k_weight", "positions", "axes", "inv_freq",
         "params", "fparams"},
        {"q_out", "k_out"}, R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        constexpr uint QH = 24u, KH = 4u, D = 256u;
        const uint lid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint head = threadgroup_position_in_grid.y;
        const uint row = threadgroup_position_in_grid.z;
        const uint rows = uint(params[0]);
        if (row >= rows || head >= QH + KH) return;

        const bool is_q = head < QH;
        const uint h = is_q ? head : (head - QH);
        const size_t q_off = (size_t(row) * QH + h) * (2u * D);
        const size_t k_off = (size_t(row) * KH + h) * D;
        const uint base = lid * 4u;
        const auto packed = *reinterpret_cast<const device packed_vec<T, 4>*>(
            is_q ? qg + q_off + base : k_in + k_off + base);
        float4 values;
        float sum = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {
            values[i] = float(packed[i]);
            sum += values[i] * values[i];
        }
        sum = simd_sum(sum);
        threadgroup float sg_sum[2];
        if (lane == 0u) {
            sg_sum[sg] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total = sg_sum[0] + sg_sum[1];
        const float inv = metal::precise::rsqrt(total * (1.0f / float(D)) + fparams[1]);
        const size_t pos_base = size_t(row) * 3u;
        if (is_q) {
            const size_t dst = (TRANSPOSE_Q ? size_t(h) * rows + row : size_t(row) * QH + h) * D;
            qwen35_store_qk<QW_T, YARN>(q_weight + base, q_out + dst + base, values, inv,
                                        positions + pos_base, axes, inv_freq, fparams[0], sg, lane);
        } else {
            const size_t dst = (size_t(h) * rows + row) * D;
            qwen35_store_qk<KW_T, YARN>(k_weight + base, k_out + dst + base, values, inv,
                                        positions + pos_base, axes, inv_freq, fparams[0], sg, lane);
        }
        )metal", R"metal(
        template <typename R, int YARN>
        inline void qwen35_store_qk(const device R* weight, device R* dst, float4 values, float inv,
                                    const device int* pos, const device int* axes,
                                    const device float* inv_freq, float rope_scale, uint sg, uint lane) {
            #pragma clang fp reassociate(off)
            #pragma clang fp contract(off)
            const auto w = *reinterpret_cast<const device packed_vec<R, 4>*>(weight);
            packed_vec<R, 4> result;
            for (uint i = 0u; i < 4u; ++i) {
                result[i] = w[i] * R(values[i] * inv);
            }
            if (sg == 0u) {
                const uint rot_col = (lane & 7u) * 4u;
                for (uint i = 0u; i < 4u; ++i) {
                    const float self_f = float(result[i]);
                    const float mate_f = simd_shuffle_xor(self_f, 8u);
                    if (lane < 16u) {
                        const uint rc = rot_col + i;
                        const float angle = float(pos[axes[rc]]) * inv_freq[rc];
                        const float cf = metal::precise::cos(angle);
                        const float sf = metal::precise::sin(angle);
                        if constexpr (YARN == 1) {
                            const R cv = R(cf * rope_scale);
                            const R sv = R(sf * rope_scale);
                            result[i] = lane < 8u ? result[i] * cv - R(mate_f) * sv
                                                 : result[i] * cv + R(mate_f) * sv;
                        } else {
                            result[i] = lane < 8u ? R(self_f * cf - mate_f * sf)
                                                 : R(self_f * cf + mate_f * sf);
                        }
                    }
                }
            }
            *reinterpret_cast<device packed_vec<R, 4>*>(dst) = result;
        }
        )metal", true);
    const int rows = qg.shape(0);
    const int threads = head_dim / 4;
    const mx::Shape q_shape = transpose_q
        ? mx::Shape{query_heads, rows, head_dim}
        : mx::Shape{rows, query_heads, head_dim};
    const mx::Shape k_shape{kv_heads, rows, head_dim};
    const std::array<int32_t, 8> params{rows};
    const std::array<float, 8> fparams{rotary.yarn ? rotary.attention_scale : 1.0f, attention_detail::eps};
    // MLX binds inputs with fewer than eight elements to constant memory.
    const auto position_count = static_cast<int>(positions.size());
    const auto device_positions = position_count >= 8 ? positions : mx::pad(
        mx::reshape(positions, {position_count}, stream), std::pair{0, 8 - position_count},
        Array(0, mx::int32), "constant", stream);
    auto out = kernel(
        {qg, k_in, q_weight, k_weight, device_positions, rotary.axes, rotary.inv_freq,
         Array(params.data(), {8}, mx::int32), Array(fparams.data(), {8}, mx::float32)},
        {q_shape, k_shape}, {q_weight.dtype(), k_weight.dtype()},
        {threads, query_heads + kv_heads, rows}, {threads, 1, 1},
        {{"T", qg.dtype()}, {"QW_T", q_weight.dtype()}, {"KW_T", k_weight.dtype()},
         {"YARN", rotary.yarn ? 1 : 0}, {"TRANSPOSE_Q", transpose_q ? 1 : 0}},
        std::nullopt, false, stream);
    return {std::move(out[0]), std::move(out[1])};
}

inline bool qk_norm_rope_probe(bool yarn, mx::Dtype qw_dtype = mx::bfloat16,
                               mx::Dtype kw_dtype = mx::bfloat16) {
    struct StreamDrainGuard {
        mx::Stream stream;
        ~StreamDrainGuard() noexcept {
            try {
                mx::synchronize(stream);
            } catch (...) {
            }
        }
    };
    try {
        const auto stream = vf::new_stream(mx::Device::gpu);
        const StreamDrainGuard drain{stream};
        constexpr int rows = 17;
        const attention_detail::RotaryEmbedding rot(yarn);
        const auto qg = mx::astype(
            mx::random::normal({rows, query_heads * 2 * head_dim}, mx::float32, 0.0f, 1.5f,
                               mx::random::key(7601u + (yarn ? 19u : 0u)), stream),
            mx::bfloat16, stream);
        const auto k_in = mx::astype(
            mx::random::normal({rows, kv_heads * head_dim}, mx::float32, 0.0f, 1.5f,
                               mx::random::key(7651u + (yarn ? 19u : 0u)), stream),
            mx::bfloat16, stream);
        const auto qw = mx::astype(
            mx::random::normal({head_dim}, mx::float32, 1.0f, 0.25f,
                               mx::random::key(7701u), stream),
            qw_dtype, stream);
        const auto kw = mx::astype(
            mx::random::normal({head_dim}, mx::float32, 1.0f, 0.25f,
                               mx::random::key(7702u), stream),
            kw_dtype, stream);
        const auto pos = mx::reshape(
            mx::arange(1000, 1000 + rows * 3, mx::int32, stream), {rows, 3}, stream);
        mx::eval(qg, k_in, qw, kw, pos, rot.axes, rot.inv_freq);
        const auto [got_q0, got_k0] = qk_norm_rope_fused(qg, k_in, qw, kw, pos, rot, false, stream);
        const auto [got_q1, got_k1] = qk_norm_rope_fused(qg, k_in, qw, kw, pos, rot, true, stream);
        const auto stock_one = [&](const Array& x_3d, const Array& w, int heads) {
            auto normed = mx::fast::rms_norm(x_3d, w, attention_detail::eps, stream);
            auto angles = mx::expand_dims(
                mx::multiply(mx::astype(mx::take(pos, rot.axes, 1, stream), mx::float32, stream),
                             rot.inv_freq, stream),
                1, stream);
            auto cs = mx::cos(angles, stream);
            auto sn = mx::sin(angles, stream);
            auto f = mx::slice(normed, {0, 0, 0}, {rows, heads, attention_detail::RotaryEmbedding::half}, stream);
            auto sc = mx::slice(normed, {0, 0, attention_detail::RotaryEmbedding::half},
                                {rows, heads, attention_detail::RotaryEmbedding::dim}, stream);
            auto p = mx::slice(normed, {0, 0, attention_detail::RotaryEmbedding::dim}, {rows, heads, head_dim}, stream);
            if (rot.yarn) {
                cs = mx::astype(mx::multiply(cs, Array(rot.attention_scale), stream), normed.dtype(), stream);
                sn = mx::astype(mx::multiply(sn, Array(rot.attention_scale), stream), normed.dtype(), stream);
            } else {
                f = mx::astype(f, mx::float32, stream);
                sc = mx::astype(sc, mx::float32, stream);
            }
            return mx::concatenate(
                {mx::astype(mx::subtract(mx::multiply(f, cs, stream), mx::multiply(sc, sn, stream), stream),
                            normed.dtype(), stream),
                 mx::astype(mx::add(mx::multiply(sc, cs, stream), mx::multiply(f, sn, stream), stream),
                            normed.dtype(), stream),
                 p}, -1, stream);
        };
        auto q_raw = mx::slice(mx::reshape(qg, {rows, query_heads, 2 * head_dim}, stream),
                               {0, 0, 0}, {rows, query_heads, head_dim}, stream);
        auto k_raw = mx::reshape(k_in, {rows, kv_heads, head_dim}, stream);
        const auto ref_q0 = stock_one(q_raw, qw, query_heads);
        const auto ref_q1 = mx::contiguous(mx::transpose(ref_q0, {1, 0, 2}, stream), false, stream);
        const auto ref_k = mx::contiguous(mx::transpose(stock_one(k_raw, kw, kv_heads), {1, 0, 2}, stream),
                                          false, stream);
        const auto ok1 = mx::array_equal(mx::view(got_q0, mx::uint8, stream),
                                         mx::view(ref_q0, mx::uint8, stream), false, stream);
        const auto ok2 = mx::array_equal(mx::view(got_q1, mx::uint8, stream),
                                         mx::view(ref_q1, mx::uint8, stream), false, stream);
        const auto ok3 = mx::array_equal(mx::view(got_k0, mx::uint8, stream),
                                         mx::view(ref_k, mx::uint8, stream), false, stream);
        const auto ok4 = mx::array_equal(mx::view(got_k1, mx::uint8, stream),
                                         mx::view(ref_k, mx::uint8, stream), false, stream);
        mx::eval(ok1, ok2, ok3, ok4);
        return ok1.item<bool>() && ok2.item<bool>() && ok3.item<bool>() && ok4.item<bool>();
    } catch (const std::exception&) {
        return false;
    }
}

inline bool qk_norm_rope_qualified(bool yarn, mx::Dtype qw_dtype = mx::bfloat16,
                                   mx::Dtype kw_dtype = mx::bfloat16) {
    const size_t slot = (yarn ? 4u : 0u) + (qw_dtype == mx::float32 ? 2u : 0u) +
                        (kw_dtype == mx::float32 ? 1u : 0u);
    static std::array<std::once_flag, 8> flags{};
    static std::array<bool, 8> matched{};
    std::call_once(flags[slot], [&] { matched[slot] = qk_norm_rope_probe(yarn, qw_dtype, kw_dtype); });
    return matched[slot];
}

inline std::pair<Array, Array> full_qk_norm_rope(
    const Weights& weights, const std::string& name, const Array& qg, const Array& k_in,
    const Array& positions, const attention_detail::RotaryEmbedding& rotary, bool transpose_q) {
    const int rows = qg.shape(0);
    const bool safe_rows = rows > 0 &&
        static_cast<uint64_t>(rows) <=
            static_cast<uint64_t>(std::numeric_limits<int>::max()) /
                static_cast<uint64_t>(query_heads * 2 * head_dim);
    if (safe_rows && qk_norm_rope_enabled() &&
        qg.ndim() == 2 && qg.shape(1) == query_heads * 2 * head_dim && qg.dtype() == mx::bfloat16 &&
        k_in.ndim() == 2 && k_in.shape(0) == rows && k_in.shape(1) == kv_heads * head_dim &&
        k_in.dtype() == mx::bfloat16 &&
        positions.ndim() == 2 && positions.shape(0) == rows && positions.shape(1) == 3 &&
        positions.dtype() == mx::int32 &&
        rotary.axes.ndim() == 1 && rotary.axes.shape(0) == attention_detail::RotaryEmbedding::half &&
        rotary.axes.dtype() == mx::int32 &&
        rotary.inv_freq.ndim() == 1 && rotary.inv_freq.shape(0) == attention_detail::RotaryEmbedding::half &&
        rotary.inv_freq.dtype() == mx::float32) {
        const auto& q_norm_w = weights.get(name + ".q_norm.weight");
        const auto& k_norm_w = weights.get(name + ".k_norm.weight");
        if (q_norm_w.ndim() == 1 && q_norm_w.shape(0) == head_dim &&
            (q_norm_w.dtype() == mx::bfloat16 || q_norm_w.dtype() == mx::float32) &&
            q_norm_w.flags().row_contiguous &&
            k_norm_w.ndim() == 1 && k_norm_w.shape(0) == head_dim &&
            (k_norm_w.dtype() == mx::bfloat16 || k_norm_w.dtype() == mx::float32) &&
            k_norm_w.flags().row_contiguous &&
            qk_norm_rope_qualified(rotary.yarn, q_norm_w.dtype(), k_norm_w.dtype())) {
            auto [q, k_hm] = qk_norm_rope_fused(qg, k_in, q_norm_w, k_norm_w, positions, rotary, transpose_q);
            ++qk_norm_rope_kernel_calls;
            return {std::move(q), std::move(k_hm)};
        }
    }
    auto qg_3d = mx::reshape(qg, {rows, query_heads, 2 * head_dim});
    auto q_raw = mx::slice(qg_3d, {0, 0, 0}, {rows, query_heads, head_dim});
    auto k_raw = mx::reshape(k_in, {rows, kv_heads, head_dim});
    auto q = attention_detail::rope(norm(weights, q_raw, name + ".q_norm.weight"),
                                    positions, rotary);
    if (transpose_q) {
        q = mx::transpose(q, {1, 0, 2});
    }
    auto k = attention_detail::rope(norm(weights, k_raw, name + ".k_norm.weight"),
                                    positions, rotary);
    return {std::move(q), mx::transpose(k, {1, 0, 2})};
}

inline Array full_state(const Weights& weights, const std::string& name, const FullInputs& inputs,
                        const Array& positions, Cache& cache,
                        const attention_detail::RotaryEmbedding& rotary) {
    const int rows = inputs.qg.shape(0);
    if (use_rot4_kv(cache)) {
        auto [q, k_hm] = full_qk_norm_rope(
            weights, name, inputs.qg, inputs.k, positions, rotary, false);
        auto v_hm = mx::transpose(mx::reshape(inputs.v, {rows, kv_heads, head_dim}), {1, 0, 2});
        const int past = cache.length;
        ensure_rot4(cache);
        qwen27_rot4_kv::append_kv(*cache.rot4, k_hm, v_hm, past, cache.max_capacity);
        cache.length += rows;
        return qwen27_rot4_kv::attend_gated(q, inputs.qg, *cache.rot4, past, rot4_exact_replay(cache));
    }
    const bool q_head_major = rows > 1;
    auto [q, k_hm] = full_qk_norm_rope(
        weights, name, inputs.qg, inputs.k, positions, rotary, q_head_major);
    auto v = mx::reshape(inputs.v, {rows, kv_heads, head_dim});
    const int past = cache.length;
    bool grew = false;
    bool retired_slab = false;
    std::vector<Array> release_slabs;
    auto k = append_kv(cache.keys, k_hm, past, cache.max_capacity, &grew, &release_slabs,
                       &retired_slab);
    if (rows > 8 && cache.values) {
        constexpr int tile_rows = 32;
        const int end = k.shape(1);
        const int padding = (tile_rows - end % tile_rows) % tile_rows;
        if (padding > 0 && cache.values->shape(1) - end >= padding &&
            cache.keys->shape(1) - end >= padding && qwen27_pair_sdpa::nax_available() &&
            (mx::result_type(q, k, *cache.values) != mx::float32 || mx::env::enable_tf32())) {
            // MLX can load a full 32-row V tile beyond the causal prefix.
            // Clear that padding so a zero attention weight cannot multiply a stale NaN.
            const auto zeros = mx::zeros({kv_heads, padding, head_dim}, cache.values->dtype());
            cache.values = mx::slice_update(*cache.values, zeros, {0, end, 0},
                                            {kv_heads, end + padding, head_dim});
        }
    }
    v = append_kv(cache.values, mx::transpose(v, {1, 0, 2}), past, cache.max_capacity, &grew,
                  &release_slabs, &retired_slab);
    attention_detail::retire_grown_kv_slabs(release_slabs, grew, retired_slab, cache.keys,
                                            cache.values);
    cache.length += rows;

    if (rows == 1 && precision::current().phase == precision::Phase::decode &&
        precision::current().has(precision::c_verify_nax_sdpa)) {
        const std::array<const Array*, 1> ks{&*cache.keys};
        const std::array<const Array*, 1> vs{&*cache.values};
        const std::array<int, 1> pasts{past};
        if (auto fused = qwen27_pair_sdpa::attend_gated_nax_batch(q, inputs.qg, ks, vs, pasts, 1)) {
            return *fused;
        }
    }

    // MLX uses vector or split attention through eight query rows. The vector
    // kernel fits 32 rows per KV head and the split kernel requires 128 keys.
    // Keep larger GPU chunks fused to avoid a dense score matrix.
    const bool short_fused_available = rows <= 32 / (query_heads / kv_heads) || k.shape(1) >= 128;
    const bool force_fused = rows > 1 && mx::default_device() == mx::Device::gpu &&
        (rows > 8 || short_fused_available);
    auto attended = mx::fast::scaled_dot_product_attention(
        mx::expand_dims(q_head_major ? q : mx::transpose(q, {1, 0, 2}), 0), mx::expand_dims(k, 0),
        mx::expand_dims(v, 0), 1.0f / 16.0f, -1, rows == 1 ? "" : "causal",
        {}, {}, force_fused);
    return full_gate_output(sdpa_to_blhd(attended, rows), inputs.qg, /*head_major=*/false);
}

inline Array full_state_rows_attend(const Array& q, const Array& qg, const Cache& cache, int past) {
    if (cache.rot4.has_value()) {
        return qwen27_rot4_kv::attend_gated(q, qg, *cache.rot4, past, rot4_exact_replay(cache));
    }
    const int rows = q.shape(0);
    std::vector<Array> attended;
    attended.reserve(rows);
    for (int row = 0; row < rows; ++row) {
        const int end = past + row + 1;
        auto query = mx::slice(q, {row, 0, 0}, {row + 1, query_heads, head_dim});
        auto keys = mx::slice(*cache.keys, {0, 0, 0}, {kv_heads, end, head_dim});
        auto values = mx::slice(*cache.values, {0, 0, 0}, {kv_heads, end, head_dim});
        auto out = mx::fast::scaled_dot_product_attention(
            mx::expand_dims(mx::transpose(query, {1, 0, 2}), 0), mx::expand_dims(keys, 0),
            mx::expand_dims(values, 0), 1.0f / 16.0f, -1, "");
        attended.push_back(mx::squeeze(out, 0));
    }
    return full_gate_output(mx::concatenate(std::move(attended), 1), qg);
}

// Two consecutive rows of one session, as the MTP verification feeds them.
// Both K/V rows enter the cache with one slice_update per buffer. When
// `causal` is true, two-pass lengths with matching partition plans use the
// single-pass-KV Split-K pair kernel with fused output gating. Boundary
// lengths where row 0 and row 1 cross a stock partition-count threshold fall
// back to two single-query calls so every length stays bitwise equal to plain
// decode. The caller sets `cache.length` once it knows how many rows to commit.
inline Array full_state_pair_attend(const Array& q, const Array& qg, const Cache& cache,
                                    int past, bool causal) {
    if (cache.rot4.has_value()) {
        return qwen27_rot4_kv::attend_gated(q, qg, *cache.rot4, past, rot4_exact_replay(cache));
    }
    constexpr int rows = 2;
    if (causal) {
        if (auto fused = qwen27_pair_sdpa::attend_gated(
                q, qg, *cache.keys, *cache.values, past)) {
            return *fused;
        }
        if (qwen27_pair_sdpa::causal_stock_exact(past)) {
            auto keys = mx::slice(*cache.keys, {0, 0, 0}, {kv_heads, past + rows, head_dim});
            auto values = mx::slice(*cache.values, {0, 0, 0}, {kv_heads, past + rows, head_dim});
            auto out = mx::fast::scaled_dot_product_attention(
                mx::expand_dims(mx::transpose(q, {1, 0, 2}), 0), mx::expand_dims(keys, 0),
                mx::expand_dims(values, 0), 1.0f / 16.0f, -1, "causal");
            return full_gate_output(sdpa_to_blhd(out, rows), qg, /*head_major=*/false);
        }
    }
    return full_state_rows_attend(q, qg, cache, past);
}

inline Array full_state_pair(const Weights& weights, const std::string& name,
                             const FullInputs& inputs, const Array& positions, Cache& cache,
                             const attention_detail::RotaryEmbedding& rotary,
                             bool causal = false) {
    constexpr int rows = 2;
    if (inputs.qg.shape(0) != rows || positions.shape(0) != rows) {
        throw std::invalid_argument("paired attention needs two rows");
    }
    auto [q, k_hm] = full_qk_norm_rope(
        weights, name, inputs.qg, inputs.k, positions, rotary, false);
    auto v = mx::reshape(inputs.v, {rows, kv_heads, head_dim});
    const int past = cache.length;
    if (use_rot4_kv(cache)) {
        ensure_rot4(cache);
        qwen27_rot4_kv::append_kv(*cache.rot4, k_hm, mx::transpose(v, {1, 0, 2}),
                                  past, cache.max_capacity);
        return full_state_pair_attend(q, inputs.qg, cache, past, causal);
    }
    bool grew = false;
    bool retired_slab = false;
    std::vector<Array> release_slabs;
    append_kv(cache.keys, k_hm, past, cache.max_capacity, &grew, &release_slabs, &retired_slab);
    append_kv(cache.values, mx::transpose(v, {1, 0, 2}), past, cache.max_capacity, &grew,
              &release_slabs, &retired_slab);
    attention_detail::retire_grown_kv_slabs(release_slabs, grew, retired_slab, cache.keys,
                                            cache.values);
    return full_state_pair_attend(q, inputs.qg, cache, past, causal);
}

struct PairLane {
    Cache* cache;
    bool causal;
};

// Batched two-row MTP attention for 1 to 4 independent sessions. Runs Q/K norms
// and RoPE once across all 2W rows, updates each lane's KV cache, and launches
// a single batched Split-K pair SDPA + fused gate grid whenever all lanes share
// the same two-pass partition count.
inline Array full_state_pair_batch(const Weights& weights, const std::string& name,
                                   const FullInputs& inputs, const Array& positions,
                                   std::span<const PairLane> lanes,
                                   const attention_detail::RotaryEmbedding& rotary) {
    const int width = static_cast<int>(lanes.size());
    const int total_rows = 2 * width;
    if (width < 1 || width > qwen27_pair_sdpa::max_lanes ||
        inputs.qg.shape(0) != total_rows || positions.shape(0) != total_rows) {
        throw std::invalid_argument("batched paired attention needs 1 to 4 two-row lanes");
    }
    auto [q, k_hm] = full_qk_norm_rope(
        weights, name, inputs.qg, inputs.k, positions, rotary, false);
    auto v = mx::reshape(inputs.v, {total_rows, kv_heads, head_dim});
    auto v_hm = mx::transpose(v, {1, 0, 2});

    bool any_rot4 = false;
    bool all_rot4 = true;
    for (int n = 0; n < width; ++n) {
        const bool lane_rot4 = use_rot4_kv(*lanes[n].cache);
        any_rot4 |= lane_rot4;
        all_rot4 &= lane_rot4;
    }
    if (any_rot4) {
        std::array<int, qwen27_rot4_kv::max_lanes> pasts{};
        std::array<const qwen27_rot4_kv::Cache*, qwen27_rot4_kv::max_lanes> rot_caches{};
        for (int n = 0; n < width; ++n) {
            auto& cache = *lanes[n].cache;
            pasts[n] = cache.length;
            auto k_lane = mx::slice(k_hm, {0, 2 * n, 0}, {kv_heads, 2 * n + 2, head_dim});
            auto v_lane = mx::slice(v_hm, {0, 2 * n, 0}, {kv_heads, 2 * n + 2, head_dim});
            if (use_rot4_kv(cache)) {
                ensure_rot4(cache);
                qwen27_rot4_kv::append_kv(*cache.rot4, k_lane, v_lane, pasts[n], cache.max_capacity);
                rot_caches[n] = &*cache.rot4;
            } else {
                bool grew = false;
                bool retired_slab = false;
                std::vector<Array> release_slabs;
                append_kv(cache.keys, k_lane, pasts[n], cache.max_capacity,
                          &grew, &release_slabs, &retired_slab);
                append_kv(cache.values, v_lane, pasts[n], cache.max_capacity,
                          &grew, &release_slabs, &retired_slab);
                attention_detail::retire_grown_kv_slabs(release_slabs, grew, retired_slab,
                                                        cache.keys, cache.values);
            }
        }
        if (all_rot4 && precision::current().has(precision::k_qwen27_rot4_kv)) {
            return qwen27_rot4_kv::attend_gated_nax_batch(
                q, inputs.qg, {rot_caches.data(), lanes.size()}, {pasts.data(), lanes.size()}, 2);
        }
        std::vector<Array> states;
        states.reserve(width);
        for (int n = 0; n < width; ++n) {
            auto q_lane = mx::slice(q, {2 * n, 0, 0}, {2 * n + 2, query_heads, head_dim});
            auto qg_lane = mx::slice(inputs.qg, {2 * n, 0}, {2 * n + 2, 2 * query_width});
            states.push_back(full_state_pair_attend(q_lane, qg_lane, *lanes[n].cache,
                                                    pasts[n], lanes[n].causal));
        }
        return mx::concatenate(std::move(states), 0);
    }

    std::array<int, qwen27_pair_sdpa::max_lanes> pasts{};
    std::array<const Array*, qwen27_pair_sdpa::max_lanes> ks{};
    std::array<const Array*, qwen27_pair_sdpa::max_lanes> vs{};
    bool all_causal = true;
    for (int n = 0; n < width; ++n) {
        auto& cache = *lanes[n].cache;
        pasts[n] = cache.length;
        bool grew = false;
        bool retired_slab = false;
        std::vector<Array> release_slabs;
        append_kv(cache.keys, mx::slice(k_hm, {0, 2 * n, 0}, {kv_heads, 2 * n + 2, head_dim}),
                  pasts[n], cache.max_capacity, &grew, &release_slabs, &retired_slab);
        append_kv(cache.values, mx::slice(v_hm, {0, 2 * n, 0}, {kv_heads, 2 * n + 2, head_dim}),
                  pasts[n], cache.max_capacity, &grew, &release_slabs, &retired_slab);
        attention_detail::retire_grown_kv_slabs(release_slabs, grew, retired_slab, cache.keys,
                                                cache.values);
        ks[n] = &*cache.keys;
        vs[n] = &*cache.values;
        all_causal &= lanes[n].causal;
    }

    if (all_causal) {
        if (auto fused = qwen27_pair_sdpa::attend_gated_batch(
                q, inputs.qg, {ks.data(), lanes.size()}, {vs.data(), lanes.size()},
                {pasts.data(), lanes.size()})) {
            return *fused;
        }
    }

    std::vector<Array> states;
    states.reserve(width);
    for (int n = 0; n < width; ++n) {
        auto q_lane = mx::slice(q, {2 * n, 0, 0}, {2 * n + 2, query_heads, head_dim});
        auto qg_lane = mx::slice(inputs.qg, {2 * n, 0}, {2 * n + 2, 2 * query_width});
        states.push_back(full_state_pair_attend(q_lane, qg_lane, *lanes[n].cache,
                                                pasts[n], lanes[n].causal));
    }
    return mx::concatenate(std::move(states), 0);
}

// Append the candidate rows. The caller publishes the accepted cache length.
inline Array full_state_rows_batch(const Weights& weights, const std::string& name,
                                   const FullInputs& inputs, const Array& positions,
                                   std::span<Cache* const> lanes, int rows_per_lane,
                                   const attention_detail::RotaryEmbedding& rotary) {
    bool any_rot4 = false;
    bool all_rot4 = !lanes.empty();
    for (auto* cache : lanes) {
        const bool lane_rot4 = use_rot4_kv(*cache);
        any_rot4 |= lane_rot4;
        all_rot4 &= lane_rot4;
    }
    const size_t lane_cap = all_rot4 ? static_cast<size_t>(qwen27_rot4_kv::max_lanes)
                                     : static_cast<size_t>(qwen27_pair_sdpa::max_lanes);
    if (lanes.empty() || lanes.size() > lane_cap ||
        rows_per_lane < 2 || rows_per_lane > 8) {
        throw std::invalid_argument("batched attention needs 1 to 4 lanes of 2 to 8 rows");
    }
    const int width = static_cast<int>(lanes.size());
    const int total_rows = width * rows_per_lane;
    if (inputs.qg.shape(0) != total_rows || positions.shape(0) != total_rows) {
        throw std::invalid_argument("batched attention row count differs from lane layout");
    }
    auto [q, k_hm] = full_qk_norm_rope(
        weights, name, inputs.qg, inputs.k, positions, rotary, false);
    auto v_hm = mx::transpose(mx::reshape(inputs.v, {total_rows, kv_heads, head_dim}), {1, 0, 2});

    if (any_rot4) {
        std::array<int, qwen27_rot4_kv::max_lanes> pasts{};
        std::array<const qwen27_rot4_kv::Cache*, qwen27_rot4_kv::max_lanes> rot_caches{};
        for (int n = 0; n < width; ++n) {
            auto& cache = *lanes[n];
            const int first = n * rows_per_lane, end = first + rows_per_lane;
            pasts[n] = cache.length;
            auto k_lane = mx::slice(k_hm, {0, first, 0}, {kv_heads, end, head_dim});
            auto v_lane = mx::slice(v_hm, {0, first, 0}, {kv_heads, end, head_dim});
            if (use_rot4_kv(cache)) {
                ensure_rot4(cache);
                qwen27_rot4_kv::append_kv(*cache.rot4, k_lane, v_lane, pasts[n], cache.max_capacity);
                rot_caches[n] = &*cache.rot4;
            } else {
                bool grew = false;
                bool retired_slab = false;
                std::vector<Array> release_slabs;
                append_kv(cache.keys, k_lane, pasts[n], cache.max_capacity,
                          &grew, &release_slabs, &retired_slab);
                append_kv(cache.values, v_lane, pasts[n], cache.max_capacity,
                          &grew, &release_slabs, &retired_slab);
                attention_detail::retire_grown_kv_slabs(release_slabs, grew, retired_slab,
                                                        cache.keys, cache.values);
            }
        }
        if (all_rot4 && precision::current().has(precision::k_qwen27_rot4_kv)) {
            return qwen27_rot4_kv::attend_gated_nax_batch(
                q, inputs.qg, {rot_caches.data(), lanes.size()}, {pasts.data(), lanes.size()},
                rows_per_lane);
        }
        std::vector<Array> out;
        out.reserve(width);
        for (int n = 0; n < width; ++n) {
            const int first = n * rows_per_lane, end = first + rows_per_lane;
            out.push_back(full_state_rows_attend(
                mx::slice(q, {first, 0, 0}, {end, query_heads, head_dim}),
                inputs.lane(n, rows_per_lane).qg, *lanes[n], pasts[n]));
        }
        return mx::concatenate(std::move(out), 0);
    }

    std::array<int, qwen27_pair_sdpa::max_lanes> pasts{};
    std::array<const Array*, qwen27_pair_sdpa::max_lanes> ks{}, vs{};
    for (int n = 0; n < width; ++n) {
        auto& cache = *lanes[n];
        const int first = n * rows_per_lane, end = first + rows_per_lane;
        pasts[n] = cache.length;
        bool grew = false;
        bool retired_slab = false;
        std::vector<Array> release_slabs;
        append_kv(cache.keys, mx::slice(k_hm, {0, first, 0}, {kv_heads, end, head_dim}),
                  cache.length, cache.max_capacity, &grew, &release_slabs, &retired_slab);
        append_kv(cache.values, mx::slice(v_hm, {0, first, 0}, {kv_heads, end, head_dim}),
                  cache.length, cache.max_capacity, &grew, &release_slabs, &retired_slab);
        attention_detail::retire_grown_kv_slabs(release_slabs, grew, retired_slab, cache.keys,
                                                cache.values);
        ks[n] = &*cache.keys;
        vs[n] = &*cache.values;
    }
    if (auto out = qwen27_pair_sdpa::attend_gated_rows_batch(
            q, inputs.qg, {ks.data(), lanes.size()}, {vs.data(), lanes.size()},
            {pasts.data(), lanes.size()}, rows_per_lane)) {
        return *out;
    }
    std::vector<Array> out;
    out.reserve(width);
    for (int n = 0; n < width; ++n) {
        const int first = n * rows_per_lane, end = first + rows_per_lane;
        out.push_back(full_state_rows_attend(
            mx::slice(q, {first, 0, 0}, {end, query_heads, head_dim}),
            inputs.lane(n, rows_per_lane).qg, *lanes[n], pasts[n]));
    }
    return mx::concatenate(std::move(out), 0);
}

inline Array full_attention(const Weights& weights, const std::string& name, const Array& x,
                            const Array& positions, Cache& cache,
                            const attention_detail::RotaryEmbedding& rotary) {
    auto out = full_state(weights, name, full_inputs(weights, name, x), positions, cache, rotary);
    return weights.linear(out, name + ".o_proj");
}

inline thread_local uint64_t swiglu_kernel_calls = 0;
inline thread_local uint64_t gdn_norm_gate_kernel_calls = 0;
inline thread_local uint64_t full_gate_kernel_calls = 0;
inline thread_local uint64_t full_gate_lanes_kernel_calls = 0;

inline bool env_flag(const char* name, bool default_value) {
    const auto* setting = std::getenv(name);
    if (!setting) {
        return default_value;
    }
    const std::string_view value(setting);
    if (value == "1") {
        return true;
    }
    if (value == "0") {
        return false;
    }
    return default_value;
}

inline bool is_known_full_gate_row_contiguous(const Array& a) {
    if (vf::is_known_row_contiguous(a)) {
        return true;
    }
    // MLX GPU ScaledDotProductAttention writes physical [1, L, H, D] (BLHD) when
    // L == 1 or L > 8. In sdpa_vector mode (L in [2, 8]) it can write BHLD, so
    // only bypass contiguous for unscheduled SDPA when L == 1 or L > 8.
    if (a.status() == Array::unscheduled && a.has_primitive() &&
        a.ndim() == 3 && a.inputs().size() == 1) {
        const std::string_view op = a.primitive().name();
        const bool ok_outer = (op == "Reshape") ||
            (op == "Squeeze" &&
             static_cast<const mx::Squeeze&>(a.primitive()).state() == std::vector<int>{0});
        if (ok_outer) {
            const Array& t = a.inputs()[0];
            if (t.status() == Array::unscheduled && t.has_primitive() &&
                std::string_view(t.primitive().name()) == "Transpose" &&
                t.ndim() == 4 && t.shape(0) == 1 && t.inputs().size() == 1 &&
                static_cast<const mx::Transpose&>(t.primitive()).state() ==
                    std::vector<int>{0, 2, 1, 3}) {
                const Array& src = t.inputs()[0];
                if (src.ndim() == 4 && src.shape(0) == 1 &&
                    t.shape(1) == src.shape(2) && t.shape(2) == src.shape(1) &&
                    t.shape(3) == src.shape(3) &&
                    a.shape(0) == t.shape(1) && a.shape(1) == t.shape(2) &&
                    a.shape(2) == t.shape(3)) {
                    const int rows = src.shape(2);
                    if (src.status() != Array::unscheduled) {
                        const auto& st = src.strides();
                        return st.size() == 4 && st[3] == 1 &&
                               st[1] == static_cast<int64_t>(src.shape(3)) &&
                               (rows == 1 ||
                                st[2] == static_cast<int64_t>(src.shape(1)) *
                                             static_cast<int64_t>(src.shape(3)));
                    }
                    if ((rows == 1 || rows > 8) && src.has_primitive() &&
                        std::string_view(src.primitive().name()) ==
                            "ScaledDotProductAttention" &&
                        src.primitive().stream().device == mx::Device::gpu) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

inline Array full_gate_stock(const Array& sdpa_out, const Array& qg_rows,
                             mx::StreamOrDevice stream = {}, bool head_major = true) {
    const int rows = qg_rows.shape(0);
    auto gate = mx::slice(
        mx::reshape(qg_rows, {rows, query_heads, 2 * head_dim}, stream),
        {0, 0, head_dim}, {rows, query_heads, 2 * head_dim}, stream);
    auto attended = head_major ? mx::transpose(sdpa_out, {1, 0, 2}, stream) : sdpa_out;
    return mx::reshape(
        mx::multiply(attended, mx::sigmoid(gate, stream), stream),
        {rows, query_width}, stream);
}

inline Array full_gate_kernel(const Array& sdpa_out, const Array& qg_rows,
                              bool head_major = true, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_qwen35_full_gate", {"attended", "qg", "params"}, {"out"},
        R"metal(
        #pragma clang fp contract(off)
        constexpr uint QH = 24u, HD = 256u, VW = QH * HD;
        const uint d4 = thread_position_in_grid.x;
        const uint h = thread_position_in_grid.y;
        const uint r = thread_position_in_grid.z;
        const uint d = d4 * 4u;
        const uint rows = uint(params[0]);
        if (d >= HD || h >= QH || r >= rows) return;
        const size_t att_off = size_t(h) * size_t(uint(params[1]))
                             + size_t(r) * size_t(uint(params[2]))
                             + size_t(d);
        const size_t qg_off = (size_t(r) * QH + h) * (2u * HD) + HD + d;
        const size_t out_off = size_t(r) * VW + size_t(h) * HD + d;
        const packed_bfloat4 a = *(const device packed_bfloat4*)(attended + att_off);
        const packed_bfloat4 g = *(const device packed_bfloat4*)(qg + qg_off);
        packed_bfloat4 res;
        for (uint i = 0u; i < 4u; ++i) {
            const bfloat16_t gi = g[i];
            const auto sy = 1 / (1 + metal::precise::exp(metal::abs(gi)));
            const bfloat16_t s = static_cast<bfloat16_t>((gi < bfloat16_t(0)) ? sy : 1 - sy);
            res[i] = static_cast<bfloat16_t>(a[i] * s);
        }
        *(device packed_bfloat4*)(out + out_off) = res;
        )metal",
        "", /*ensure_row_contiguous=*/false);
    const int rows = qg_rows.shape(0);
    auto att_c = is_known_full_gate_row_contiguous(sdpa_out)
        ? sdpa_out
        : mx::contiguous(sdpa_out, false, stream);
    auto qg_c = vf::is_known_row_contiguous(qg_rows)
        ? qg_rows
        : mx::contiguous(qg_rows, false, stream);
    const std::array<int32_t, 8> params_buf{
        rows,
        head_major ? (rows * head_dim) : head_dim,
        head_major ? head_dim : (query_heads * head_dim),
        0, 0, 0, 0, 0};
    Array params(params_buf.data(), {8}, mx::int32);
    return kernel({att_c, qg_c, params},
                  {{rows, query_width}}, {mx::bfloat16},
                  {head_dim / 4, query_heads, rows}, {head_dim / 4, 1, 1},
                  {}, std::nullopt, false, stream)[0];
}

inline bool full_gate_available() {
    if (!env_flag("VESPERFORGE_QWEN_FULL_GATE_KERNEL", true) ||
        mx::default_device() != mx::Device::gpu) {
        return false;
    }
    static std::atomic<bool> done{false};
    static bool passed = false;
    if (done.load(std::memory_order_acquire)) {
        return passed;
    }
    static std::mutex mutex;
    std::lock_guard lock(mutex);
    if (done.load(std::memory_order_relaxed)) {
        return passed;
    }
    try {
        const auto probe_stream = vf::new_stream(mx::Device::gpu);
        mx::StreamContext context(probe_stream);
        constexpr int rows = 16;
        auto keys = mx::random::split(mx::random::key(0x71776667u), 2);
        auto k = [&](int i) { return mx::reshape(mx::slice(keys, {i, 0}, {i + 1, 2}), {2}); };
        auto att_hm = mx::astype(
            mx::random::normal({query_heads, rows, head_dim}, mx::float32, 0.f, 1.5f, k(0), probe_stream),
            mx::bfloat16, probe_stream);
        auto att_rm = mx::contiguous(mx::transpose(att_hm, {1, 0, 2}, probe_stream), false, probe_stream);
        auto qg = mx::astype(
            mx::random::normal({rows, 2 * query_width}, mx::float32, 0.f, 3.0f, k(1), probe_stream),
            mx::bfloat16, probe_stream);
        mx::eval(att_hm, att_rm, qg);
        auto expected = full_gate_stock(att_hm, qg, probe_stream);
        auto actual_hm = full_gate_kernel(att_hm, qg, true, probe_stream);
        auto actual_rm = full_gate_kernel(att_rm, qg, false, probe_stream);
        const bool ok_hm = mx::array_equal(mx::view(actual_hm, mx::uint16, probe_stream),
                                           mx::view(expected, mx::uint16, probe_stream),
                                           probe_stream)
                               .item<bool>();
        const bool ok_rm = mx::array_equal(mx::view(actual_rm, mx::uint16, probe_stream),
                                           mx::view(expected, mx::uint16, probe_stream),
                                           probe_stream)
                               .item<bool>();
        passed = ok_hm && ok_rm;
    } catch (...) {
        passed = false;
    }
    done.store(true, std::memory_order_release);
    return passed;
}

inline Array full_gate_output(const Array& sdpa_out, const Array& qg_rows, bool head_major) {
    const int rows = qg_rows.shape(0);
    const mx::Shape expected_shape = head_major
        ? mx::Shape{query_heads, rows, head_dim}
        : mx::Shape{rows, query_heads, head_dim};
    if (sdpa_out.dtype() == mx::bfloat16 && qg_rows.dtype() == mx::bfloat16 &&
        sdpa_out.shape() == expected_shape &&
        qg_rows.shape() == mx::Shape{rows, 2 * query_width} &&
        rows >= 1 && full_gate_available()) {
        ++full_gate_kernel_calls;
        return full_gate_kernel(sdpa_out, qg_rows, head_major);
    }
    return full_gate_stock(sdpa_out, qg_rows, {}, head_major);
}

inline Array full_gate_lanes_kernel(std::span<const Array> att_lanes, const Array& qg_rows,
                                    bool head_major, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_qwen35_full_attn_gate_lanes_bf16",
        {"att0", "att1", "att2", "att3", "qg", "lane_meta"},
        {"out"},
        R"metal(
        #pragma clang fp contract(off)
        constexpr uint QH = 24u, HD = 256u, VW = QH * HD;
        const uint d4 = thread_position_in_grid.x;
        const uint h = thread_position_in_grid.y;
        const uint r = thread_position_in_grid.z;
        const uint d = d4 * 4u;
        const uint total_rows = uint(lane_meta[13]);
        if (d >= HD || h >= QH || r >= total_rows) return;

        const uint e0 = uint(lane_meta[0]);
        const uint e1 = uint(lane_meta[1]);
        const uint e2 = uint(lane_meta[2]);
        uint w = 0u;
        uint local_r = r;
        if (r >= e2) {
            w = 3u;
            local_r = r - e2;
        } else if (r >= e1) {
            w = 2u;
            local_r = r - e1;
        } else if (r >= e0) {
            w = 1u;
            local_r = r - e0;
        }

        const size_t att_off = size_t(h) * size_t(uint(lane_meta[4u + w]))
                             + size_t(local_r) * size_t(uint(lane_meta[8u + w]))
                             + size_t(d);
        const device bfloat16_t* att_ptr =
            (w == 0u) ? att0 : ((w == 1u) ? att1 : ((w == 2u) ? att2 : att3));
        const packed_bfloat4 a = *(const device packed_bfloat4*)(att_ptr + att_off);
        const size_t qg_off = size_t(r) * size_t(uint(lane_meta[12]))
                            + size_t(h) * (2u * HD) + HD + size_t(d);
        const packed_bfloat4 g = *(const device packed_bfloat4*)(qg + qg_off);

        packed_bfloat4 res;
        for (uint i = 0u; i < 4u; ++i) {
            const bfloat16_t gi = g[i];
            const auto sy = 1 / (1 + metal::precise::exp(metal::abs(gi)));
            const bfloat16_t s = static_cast<bfloat16_t>((gi < bfloat16_t(0)) ? sy : 1 - sy);
            res[i] = static_cast<bfloat16_t>(a[i] * s);
        }
        const size_t out_off = size_t(r) * VW + size_t(h) * HD + size_t(d);
        *(device packed_bfloat4*)(out + out_off) = res;
        )metal",
        "", /*ensure_row_contiguous=*/false);

    const size_t width = att_lanes.size();
    std::array<int32_t, 16> meta{};
    int32_t cum_rows = 0;
    std::vector<Array> att_c;
    att_c.reserve(qwen27_pair_sdpa::max_lanes);
    for (size_t w = 0; w < qwen27_pair_sdpa::max_lanes; ++w) {
        const size_t idx = std::min(w, width - 1);
        const Array& src = att_lanes[idx];
        const int32_t lane_rows = head_major ? src.shape(1) : src.shape(0);
        if (w < width) {
            cum_rows += lane_rows;
            att_c.push_back(is_known_full_gate_row_contiguous(src)
                                ? src
                                : mx::contiguous(src, false, stream));
        } else {
            att_c.push_back(att_c[0]);
        }
        meta[w] = cum_rows;
        meta[4 + w] = head_major ? (lane_rows * head_dim) : head_dim;
        meta[8 + w] = head_major ? head_dim : (query_heads * head_dim);
    }
    meta[12] = 2 * query_width;
    meta[13] = cum_rows;
    meta[14] = static_cast<int32_t>(width);
    meta[15] = 0;

    auto qg_c = vf::is_known_row_contiguous(qg_rows)
        ? qg_rows
        : mx::contiguous(qg_rows, false, stream);
    Array lane_meta(meta.data(), {16}, mx::int32);
    return kernel({att_c[0], att_c[1], att_c[2], att_c[3], qg_c, lane_meta},
                  {{cum_rows, query_width}}, {mx::bfloat16},
                  {head_dim / 4, query_heads, cum_rows}, {head_dim / 4, 1, 1},
                  {}, std::nullopt, false, stream)[0];
}

// Set VESPERFORGE_QWEN35_BATCH_FULL_GATE=0 to select per-lane full_gate_output and concatenate.
inline bool full_gate_lanes_available() {
    if (!env_flag("VESPERFORGE_QWEN35_BATCH_FULL_GATE", true) ||
        mx::default_device() != mx::Device::gpu) {
        return false;
    }
    static std::atomic<bool> done{false};
    static bool passed = false;
    if (done.load(std::memory_order_acquire)) {
        return passed;
    }
    static std::mutex mutex;
    std::lock_guard lock(mutex);
    if (done.load(std::memory_order_relaxed)) {
        return passed;
    }
    try {
        const auto probe_stream = vf::new_stream(mx::Device::gpu);
        mx::StreamContext context(probe_stream);
        constexpr std::array<int, 4> lane_rows{1, 3, 2, 4};
        constexpr int total_rows = 10;
        auto keys = mx::random::split(mx::random::key(0x7177676cu), 5);
        auto k = [&](int i) { return mx::reshape(mx::slice(keys, {i, 0}, {i + 1, 2}), {2}); };
        std::vector<Array> att_hm;
        std::vector<Array> att_rm;
        att_hm.reserve(4);
        att_rm.reserve(4);
        for (int w = 0; w < 4; ++w) {
            auto hm = mx::astype(
                mx::random::normal({query_heads, lane_rows[w], head_dim}, mx::float32,
                                   0.f, 1.5f, k(w), probe_stream),
                mx::bfloat16, probe_stream);
            auto rm = mx::contiguous(mx::transpose(hm, {1, 0, 2}, probe_stream), false, probe_stream);
            att_hm.push_back(std::move(hm));
            att_rm.push_back(std::move(rm));
        }
        auto qg = mx::astype(
            mx::random::normal({total_rows, 2 * query_width}, mx::float32,
                               0.f, 3.0f, k(4), probe_stream),
            mx::bfloat16, probe_stream);
        std::vector<Array> to_eval = {qg};
        for (int w = 0; w < 4; ++w) {
            to_eval.push_back(att_hm[w]);
            to_eval.push_back(att_rm[w]);
        }
        mx::eval(to_eval);

        std::vector<Array> ref_parts;
        ref_parts.reserve(4);
        int off = 0;
        for (int w = 0; w < 4; ++w) {
            auto qg_w = mx::slice(qg, {off, 0}, {off + lane_rows[w], 2 * query_width}, probe_stream);
            ref_parts.push_back(full_gate_stock(att_hm[w], qg_w, probe_stream));
            off += lane_rows[w];
        }
        auto expected = mx::concatenate(std::move(ref_parts), 0, probe_stream);
        auto actual_hm = full_gate_lanes_kernel(att_hm, qg, true, probe_stream);
        auto actual_rm = full_gate_lanes_kernel(att_rm, qg, false, probe_stream);
        const bool ok_hm = mx::array_equal(mx::view(actual_hm, mx::uint16, probe_stream),
                                           mx::view(expected, mx::uint16, probe_stream),
                                           probe_stream)
                               .item<bool>();
        const bool ok_rm = mx::array_equal(mx::view(actual_rm, mx::uint16, probe_stream),
                                           mx::view(expected, mx::uint16, probe_stream),
                                           probe_stream)
                               .item<bool>();
        passed = ok_hm && ok_rm;
    } catch (...) {
        passed = false;
    }
    done.store(true, std::memory_order_release);
    return passed;
}

inline void prewarm_full_gate_lanes() {
    (void)full_gate_available();
    (void)full_gate_lanes_available();
    (void)gdn_out_norm::prewarm_lanes(true, mx::bfloat16, mx::bfloat16);
    (void)gdn_out_norm::prewarm_lanes(true, mx::bfloat16, mx::float32);
}

inline Array full_gate_output_lanes(std::span<const Array> att_lanes, const Array& qg_rows,
                                    bool head_major = true) {
    const size_t width = att_lanes.size();
    bool valid = width >= 2 && width <= qwen27_pair_sdpa::max_lanes &&
        qg_rows.dtype() == mx::bfloat16 && qg_rows.ndim() == 2 &&
        qg_rows.shape(1) == 2 * query_width && full_gate_lanes_available();
    int total_rows = 0;
    if (valid) {
        for (size_t w = 0; w < width; ++w) {
            const auto& att = att_lanes[w];
            if (att.dtype() != mx::bfloat16 || att.ndim() != 3 || att.shape(2) != head_dim) {
                valid = false;
                break;
            }
            const int heads = head_major ? att.shape(0) : att.shape(1);
            const int lane_rows = head_major ? att.shape(1) : att.shape(0);
            if (heads != query_heads || lane_rows <= 0) {
                valid = false;
                break;
            }
            total_rows += lane_rows;
        }
        if (total_rows != qg_rows.shape(0)) {
            valid = false;
        }
    }
    if (valid) {
        ++full_gate_lanes_kernel_calls;
        return full_gate_lanes_kernel(att_lanes, qg_rows, head_major);
    }
    std::vector<Array> states;
    states.reserve(width);
    int off = 0;
    for (size_t w = 0; w < width; ++w) {
        const auto& att = att_lanes[w];
        const int lane_rows = head_major ? att.shape(1) : att.shape(0);
        auto qg_w = mx::slice(qg_rows, {off, 0}, {off + lane_rows, qg_rows.shape(1)});
        states.push_back(full_gate_output(att, qg_w, head_major));
        off += lane_rows;
    }
    return states.size() == 1 ? std::move(states[0]) : mx::concatenate(std::move(states), 0);
}

inline Array swiglu_stock(const Array& gate, const Array& up, mx::StreamOrDevice stream = {}) {
    return mx::multiply(mx::multiply(gate, mx::sigmoid(gate, stream), stream), up, stream);
}

inline Array swiglu_kernel(const Array& gate, const Array& up, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_qwen35_swiglu_exact", {"gate", "up", "n"}, {"out"},
        R"metal(
        const uint gid = thread_position_in_grid.x;
        const uint base = gid * 4u;
        if (base + 4u <= uint(n)) {
            const vec<T, 4> g_in = *(const device vec<T, 4>*)(gate + base);
            const vec<T, 4> u_in = *(const device vec<T, 4>*)(up + base);
            vec<T, 4> res;
            for (uint i = 0; i < 4; ++i) {
                const T g = g_in[i];
                const auto sy = 1 / (1 + metal::precise::exp(metal::abs(g)));
                const T s = static_cast<T>((g < T(0)) ? sy : 1 - sy);
                res[i] = static_cast<T>(static_cast<T>(g * s) * u_in[i]);
            }
            *(device vec<T, 4>*)(out + base) = res;
        } else {
            for (uint i = 0; i < 4 && base + i < uint(n); ++i) {
                const uint idx = base + i;
                const T g = gate[idx];
                const auto sy = 1 / (1 + metal::precise::exp(metal::abs(g)));
                const T s = static_cast<T>((g < T(0)) ? sy : 1 - sy);
                out[idx] = static_cast<T>(static_cast<T>(g * s) * up[idx]);
            }
        }
        )metal");
    auto g_c = mx::contiguous(gate, false, stream);
    auto u_c = mx::contiguous(up, false, stream);
    const int total = static_cast<int>(g_c.size());
    const int groups = (total + 3) / 4;
    const int tg = std::min(groups, 256);
    const int grid = ((groups + tg - 1) / tg) * tg;
    return kernel({g_c, u_c, Array(total, mx::int32)},
                  {g_c.shape()}, {g_c.dtype()},
                  {grid, 1, 1}, {tg, 1, 1},
                  {{"T", g_c.dtype()}}, std::nullopt, false, stream)[0];
}

inline bool swiglu_kernel_available() {
    if (!env_flag("VESPERFORGE_QWEN_SWIGLU_KERNEL", true) ||
        mx::default_device() != mx::Device::gpu) {
        return false;
    }
    static std::atomic<bool> done{false};
    static bool passed = false;
    if (done.load(std::memory_order_acquire)) {
        return passed;
    }
    static std::mutex mutex;
    std::lock_guard lock(mutex);
    if (done.load(std::memory_order_relaxed)) {
        return passed;
    }
    try {
        const auto probe_stream = vf::new_stream(mx::Device::gpu);
        mx::StreamContext context(probe_stream);
        constexpr int rows = 16;
        auto keys = mx::random::split(mx::random::key(0x71777367u), 2);
        auto k = [&](int i) { return mx::reshape(mx::slice(keys, {i, 0}, {i + 1, 2}), {2}); };
        auto gate = mx::astype(
            mx::random::normal({rows, intermediate_size}, mx::float32, 0.f, 4.0f, k(0), probe_stream),
            mx::bfloat16, probe_stream);
        auto up = mx::astype(
            mx::random::normal({rows, intermediate_size}, mx::float32, 0.f, 4.0f, k(1), probe_stream),
            mx::bfloat16, probe_stream);
        mx::eval(gate, up);
        auto expected = swiglu_stock(gate, up, probe_stream);
        auto actual = swiglu_kernel(gate, up, probe_stream);
        passed = mx::array_equal(mx::view(actual, mx::uint16, probe_stream),
                                 mx::view(expected, mx::uint16, probe_stream),
                                 probe_stream)
                     .item<bool>();
    } catch (...) {
        passed = false;
    }
    done.store(true, std::memory_order_release);
    return passed;
}

inline Array swiglu_exact(const Array& gate, const Array& up) {
    if (gate.dtype() == mx::bfloat16 && up.dtype() == mx::bfloat16 &&
        gate.shape() == up.shape() && gate.size() > 0 &&
        swiglu_kernel_available()) {
        ++swiglu_kernel_calls;
        return swiglu_kernel(gate, up);
    }
    return swiglu_stock(gate, up);
}

// MLX fuses the stock graph into one launch that writes into the gate buffer. The custom
// kernel never donates an input, so it holds a third [rows, 17408] buffer.
inline Array swiglu_in_place(const Array& gate, const Array& up) {
    static const auto fused = mx::compile(+[](const std::vector<Array>& inputs) {
        return std::vector<Array>{swiglu_stock(inputs[0], inputs[1])};
    }, true);
    return fused({gate, up})[0];
}

inline constexpr int prefill_mlp_rows = 128;
inline constexpr int whole_mlp_rows = 2048;

// Prefill reuses the gate buffer and runs more than 2,048 rows in two halves. The halves
// lower the peak of multi-layer prefill, where layers are submitted while earlier ones run.
// They do not lower the peak of one layer below the whole in-place graph. Both halves keep at
// least 1,024 rows because a short tail takes another projection kernel and rounds differently.
// Decode and verification keep the custom kernel.
// VESPERFORGE_QWEN_SWIGLU_KERNEL=0 selects the whole stock graph.
inline Array mlp(const Weights& weights, const std::string& name, const Array& x,
                 bool exact_lanes = false) {
    const int rows = x.shape(0);
    const bool prefill = rows >= prefill_mlp_rows && x.dtype() == mx::bfloat16 &&
        mx::default_device() == mx::Device::gpu &&
        env_flag("VESPERFORGE_QWEN_SWIGLU_KERNEL", true);
    const auto run = [&](const Array& part) {
        auto gate = weights.linear(part, name + ".gate_proj", exact_lanes);
        auto up = weights.linear(part, name + ".up_proj", exact_lanes);
        const bool in_place = prefill && gate.dtype() == mx::bfloat16 && up.dtype() == mx::bfloat16;
        return weights.linear(in_place ? swiglu_in_place(gate, up) : swiglu_exact(gate, up),
                              name + ".down_proj", exact_lanes);
    };
    if (!prefill || rows <= whole_mlp_rows) {
        return run(x);
    }
    const int middle = (rows / 2) & ~63;
    return mx::concatenate({run(mx::slice(x, {0, 0}, {middle, x.shape(1)})),
                            run(mx::slice(x, {middle, 0}, {rows, x.shape(1)}))}, 0);
}

inline Array gdn_norm_silu_gate_stock(const Array& y, const Array& z_rows, const Array& norm_w,
                                      float eps, mx::StreamOrDevice stream = {}) {
    const int rows = z_rows.shape(0);
    const int value_heads = z_rows.shape(1) / gdn::dim;
    auto out = mx::fast::rms_norm(y, norm_w, eps, stream);
    auto z_float = mx::astype(mx::reshape(z_rows, {1, rows, value_heads, gdn::dim}, stream),
                              mx::float32, stream);
    auto gate = mx::multiply(z_float, mx::sigmoid(z_float, stream), stream);
    auto gated = mx::astype(mx::multiply(mx::astype(out, mx::float32, stream), gate, stream),
                            y.dtype(), stream);
    return mx::reshape(gated, {rows, value_heads * gdn::dim}, stream);
}

inline Array gdn_norm_silu_gate_kernel(const Array& y, const Array& z_rows, const Array& norm_w,
                                       float eps, mx::StreamOrDevice stream = {}) {
    const auto z = mx::reshape(z_rows, y.shape(), stream);
    return mx::reshape(gdn_out_norm::fused(y, z, norm_w, eps, true, stream), z_rows.shape(), stream);
}

// Set VESPERFORGE_QWEN_GDN_NORM_GATE_KERNEL=0 to use the generic dense delta path.
inline bool gdn_norm_silu_gate_available(mx::Dtype weight_dtype = mx::bfloat16) {
    return env_flag("VESPERFORGE_QWEN_GDN_NORM_GATE_KERNEL", true) &&
           mx::default_device() == mx::Device::gpu && gdn_out_norm::enabled() &&
           gdn_out_norm::qualified(true, mx::bfloat16, weight_dtype);
}

inline Array gdn_norm_silu_gate(const Array& y, const Array& z_rows, const Array& norm_w, float eps) {
    if (z_rows.ndim() != 2 || y.ndim() != 4 || y.dtype() != mx::bfloat16 ||
        z_rows.dtype() != y.dtype() || y.shape(0) != 1 || y.shape(1) != z_rows.shape(0) ||
        y.shape(3) != gdn::dim || z_rows.shape(0) < 1 || y.shape(2) < 1 ||
        y.size() / 4 > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        z_rows.size() != y.size() || norm_w.shape() != mx::Shape{gdn::dim} ||
        !gdn_norm_silu_gate_available(norm_w.dtype())) {
        return gdn_norm_silu_gate_stock(y, z_rows, norm_w, eps);
    }
    ++gdn_norm_gate_kernel_calls;
    auto out = gdn_out_norm::run(y, mx::reshape(z_rows, y.shape()), norm_w, eps, true);
    return mx::reshape(out, z_rows.shape());
}

inline Array dense_delta_state(const Weights& weights, const std::string& prefix,
                               const attention_detail::DeltaInputs& input,
                               AttentionCache& cache, bool fused_decode) {
    const auto& [qkv, z_rows, a, b] = input;
    const int rows = qkv.shape(0);
    const int value_heads = z_rows.shape(1) / gdn::dim;
    const int channels = qkv.shape(1);
    const auto& norm_w = weights.get(prefix + ".norm.weight");
    if ((fused_decode && rows == 1) ||
        mx::default_device() != mx::Device::gpu ||
        qkv.dtype() != mx::bfloat16 || z_rows.dtype() != mx::bfloat16 ||
        norm_w.shape() != mx::Shape{gdn::dim} || value_heads <= 0 ||
        !gdn_norm_silu_gate_available(norm_w.dtype())) {
        return attention_detail::delta_state(
            weights, prefix, input, cache, attention_detail::DeltaVariant::DenseQwen, fused_decode);
    }

    auto history = cache.conv_tail ? *cache.conv_tail : mx::zeros({gdn::tail, channels}, qkv.dtype());
    const auto& conv_weight = weights.get(prefix + ".conv1d.weight");
    const bool own_tail = rows > 1 && attention_detail::own_prefill_tails();
    auto [q, k, v, next_tail] = own_tail &&
            gdn::prefill_prework_enabled() &&
            gdn::dense_available() &&
            gdn::prefill_prework_eligible(qkv, history, conv_weight)
        ? gdn::prefill_prework<true>(qkv, history, conv_weight, attention_detail::eps)
        : attention_detail::delta_prework_stock(
              qkv, history, conv_weight, attention_detail::DeltaVariant::DenseQwen, own_tail);
    const auto& dt_bias = weights.get(prefix + ".dt_bias");
    const auto& rate_log = weights.get(prefix + ".A_log");
    const bool decay_beta_ok = attention_detail::gdn_decay_beta_enabled() &&
        a.dtype() == mx::bfloat16 && b.dtype() == mx::bfloat16 &&
        (dt_bias.dtype() == mx::bfloat16 || dt_bias.dtype() == mx::float32) &&
        (rate_log.dtype() == mx::bfloat16 || rate_log.dtype() == mx::float32) &&
        a.ndim() == 2 && b.shape() == a.shape() &&
        dt_bias.shape() == mx::Shape{value_heads} && rate_log.shape() == mx::Shape{value_heads} &&
        value_heads > 0 && value_heads <= 1024 &&
        attention_detail::gdn_decay_beta_qualified(rate_log.dtype(), dt_bias.dtype());
    auto decay_beta = decay_beta_ok
        ? attention_detail::gdn_decay_beta_fused(a, b, dt_bias, rate_log)
        : attention_detail::gdn_decay_beta_stock(a, b, dt_bias, rate_log);
    auto result = attention_detail::delta_scan(
        q, k, v, decay_beta[0], decay_beta[1],
        cache.recurrent, rows >= 64 && gdn::tb12_enabled());
    auto flat = gdn_norm_silu_gate(result[0], z_rows, norm_w, attention_detail::eps);

    cache.conv_tail = std::move(next_tail);
    cache.recurrent = std::move(result[1]);
    return own_tail ? mx::depends({flat}, {*cache.conv_tail})[0] : flat;
}

inline Array attention_block(const Weights& weights, const std::string& prefix, bool linear,
                             const Array& input, const Array& positions, Cache& cache,
                             const attention_detail::RotaryEmbedding& rotary) {
    if (!linear) {
        return full_attention(weights, prefix + ".self_attn", input, positions, cache, rotary);
    }
    if (input.shape(0) > 1) {
        const auto name = prefix + ".linear_attn";
        auto out = dense_delta_state(
            weights, name, attention_detail::delta_inputs(weights, name, input), cache.delta, false);
        return weights.linear(out, name + ".out_proj");
    }
    return attention_detail::gated_delta(weights, prefix + ".linear_attn", input, cache.delta,
                                         attention_detail::DeltaVariant::DenseQwen);
}

struct AttentionLane {
    Cache* cache;
    int32_t position;
};

inline thread_local std::array<uint64_t, 2> shared_attention_layers{};
inline thread_local uint64_t stock_m4_layers = 0;

inline Array batch_attention(const Weights& weights, const std::string& prefix, bool linear,
                             const Array& input, std::span<const AttentionLane> lanes,
                             const attention_detail::RotaryEmbedding& rotary, bool exact_lanes) {
    std::vector<Array> states;
    states.reserve(lanes.size());
    if (linear) {
        const auto name = prefix + ".linear_attn";
        const auto projected = attention_detail::delta_inputs(weights, name, input, exact_lanes);
        std::array<AttentionCache*, gdn_multistep::max_split_lanes> caches{};
        if (lanes.size() <= caches.size()) {
            for (size_t i = 0; i < lanes.size(); ++i) {
                caches[i] = &lanes[i].cache->delta;
            }
            if (auto out = attention_detail::delta_state_rows(
                    weights, name, projected, {caches.data(), lanes.size()}, 1,
                    attention_detail::DeltaVariant::DenseQwen, gdn::decode_enabled())) {
                ++shared_attention_layers[0];
                return weights.linear(*out, name + ".out_proj", exact_lanes);
            }
        }
        for (int i = 0; i < static_cast<int>(lanes.size()); ++i) {
            states.push_back(attention_detail::delta_state(
                weights, name, projected.lane(i), lanes[i].cache->delta,
                attention_detail::DeltaVariant::DenseQwen, gdn::decode_enabled()));
        }
        ++shared_attention_layers[0];
        return weights.linear(mx::concatenate(std::move(states), 0), name + ".out_proj", exact_lanes);
    }

    const auto name = prefix + ".self_attn";
    const auto projected = full_inputs(weights, name, input, exact_lanes);
    const int width = static_cast<int>(lanes.size());
    bool any_rot4 = false;
    bool all_rot4 = width >= 1 && width <= qwen27_rot4_kv::max_lanes;
    for (int i = 0; i < width; ++i) {
        const bool lane_rot4 = use_rot4_kv(*lanes[i].cache);
        any_rot4 |= lane_rot4;
        all_rot4 &= lane_rot4;
    }
    if (all_rot4) {
        std::array<int32_t, qwen27_rot4_kv::max_lanes * 3> pos_buf{};
        for (int i = 0; i < width; ++i) {
            pos_buf[3 * i] = lanes[i].position;
            pos_buf[3 * i + 1] = lanes[i].position;
            pos_buf[3 * i + 2] = lanes[i].position;
        }
        const Array positions(pos_buf.data(), {width, 3}, mx::int32);
        auto [q, k_hm] = full_qk_norm_rope(
            weights, name, projected.qg, projected.k, positions, rotary, false);
        auto v_hm = mx::transpose(mx::reshape(projected.v, {width, kv_heads, head_dim}), {1, 0, 2});

        std::array<int, qwen27_rot4_kv::max_lanes> pasts{};
        std::array<const qwen27_rot4_kv::Cache*, qwen27_rot4_kv::max_lanes> rot_caches{};
        for (int n = 0; n < width; ++n) {
            auto& cache = *lanes[n].cache;
            pasts[n] = cache.length;
            ensure_rot4(cache);
            qwen27_rot4_kv::append_kv(
                *cache.rot4,
                mx::slice(k_hm, {0, n, 0}, {kv_heads, n + 1, head_dim}),
                mx::slice(v_hm, {0, n, 0}, {kv_heads, n + 1, head_dim}),
                pasts[n], cache.max_capacity);
            cache.length = pasts[n] + 1;
            rot_caches[n] = &*cache.rot4;
        }
        ++shared_attention_layers[1];
        if (precision::current().has(precision::k_qwen27_rot4_kv)) {
            auto fused = qwen27_rot4_kv::attend_gated_nax_batch(
                q, projected.qg, {rot_caches.data(), lanes.size()},
                {pasts.data(), lanes.size()}, 1);
            return weights.linear(fused, name + ".o_proj", exact_lanes);
        }
        for (int n = 0; n < width; ++n) {
            auto q_lane = mx::slice(q, {n, 0, 0}, {n + 1, query_heads, head_dim});
            auto qg_lane = mx::slice(projected.qg, {n, 0}, {n + 1, 2 * query_width});
            states.push_back(qwen27_rot4_kv::attend_gated_replay_exact(
                q_lane, qg_lane, *rot_caches[n], pasts[n]));
        }
        return weights.linear(mx::concatenate(std::move(states), 0), name + ".o_proj", exact_lanes);
    }
    const bool use_nax_sdpa = !any_rot4 && width >= 1 && width <= qwen27_pair_sdpa::max_lanes &&
        precision::current().phase == precision::Phase::decode &&
        precision::current().has(precision::c_verify_nax_sdpa) &&
        qwen27_pair_sdpa::nax_available() &&
        projected.qg.dtype() == mx::bfloat16;
    const bool gate_lanes_ok = !any_rot4 && width >= 2 && width <= qwen27_pair_sdpa::max_lanes &&
        projected.qg.dtype() == mx::bfloat16 && full_gate_lanes_available();
    if (use_nax_sdpa || gate_lanes_ok) {
        std::array<int32_t, qwen27_pair_sdpa::max_lanes * 3> pos_buf{};
        for (int i = 0; i < width; ++i) {
            pos_buf[3 * i] = lanes[i].position;
            pos_buf[3 * i + 1] = lanes[i].position;
            pos_buf[3 * i + 2] = lanes[i].position;
        }
        const Array positions(pos_buf.data(), {width, 3}, mx::int32);
        auto [q, k_hm] = full_qk_norm_rope(
            weights, name, projected.qg, projected.k, positions, rotary, false);

        std::array<int, qwen27_pair_sdpa::max_lanes> pasts{};
        std::array<const Array*, qwen27_pair_sdpa::max_lanes> ks{};
        std::array<const Array*, qwen27_pair_sdpa::max_lanes> vs{};
        for (int n = 0; n < width; ++n) {
            auto& cache = *lanes[n].cache;
            pasts[n] = cache.length;
            bool grew = false;
            bool retired_slab = false;
            std::vector<Array> release_slabs;
            append_kv(cache.keys, mx::slice(k_hm, {0, n, 0}, {kv_heads, n + 1, head_dim}),
                      pasts[n], cache.max_capacity, &grew, &release_slabs, &retired_slab);
            auto v_lane = mx::reshape(
                mx::slice(projected.v, {n, 0}, {n + 1, kv_heads * head_dim}),
                {1, kv_heads, head_dim});
            append_kv(cache.values, mx::transpose(v_lane, {1, 0, 2}),
                      pasts[n], cache.max_capacity, &grew, &release_slabs, &retired_slab);
            attention_detail::retire_grown_kv_slabs(release_slabs, grew, retired_slab, cache.keys,
                                                    cache.values);
            cache.length = pasts[n] + 1;
            ks[n] = &*cache.keys;
            vs[n] = &*cache.values;
        }
        if (use_nax_sdpa) {
            if (auto fused = qwen27_pair_sdpa::attend_gated_nax_batch(
                    q, projected.qg, {ks.data(), lanes.size()}, {vs.data(), lanes.size()},
                    {pasts.data(), lanes.size()}, 1)) {
                ++shared_attention_layers[1];
                return weights.linear(*fused, name + ".o_proj", exact_lanes);
            }
        }
        std::vector<Array> attended_lanes;
        attended_lanes.reserve(width);
        for (int n = 0; n < width; ++n) {
            auto& cache = *lanes[n].cache;
            const int end = pasts[n] + 1;
            auto q_lane = mx::slice(q, {n, 0, 0}, {n + 1, query_heads, head_dim});
            auto k_lane = mx::slice(*cache.keys, {0, 0, 0}, {kv_heads, end, head_dim});
            auto v_lane = mx::slice(*cache.values, {0, 0, 0}, {kv_heads, end, head_dim});
            auto attended = mx::fast::scaled_dot_product_attention(
                mx::expand_dims(mx::transpose(q_lane, {1, 0, 2}), 0), mx::expand_dims(k_lane, 0),
                mx::expand_dims(v_lane, 0), 1.0f / 16.0f, -1, "");
            attended_lanes.push_back(sdpa_to_blhd(attended, 1));
        }
        ++shared_attention_layers[1];
        if (gate_lanes_ok) {
            return weights.linear(
                full_gate_output_lanes(attended_lanes, projected.qg, /*head_major=*/false),
                name + ".o_proj", exact_lanes);
        }
        for (int n = 0; n < width; ++n) {
            auto qg_lane = mx::slice(projected.qg, {n, 0}, {n + 1, 2 * query_width});
            states.push_back(full_gate_output(attended_lanes[n], qg_lane, /*head_major=*/false));
        }
        return weights.linear(mx::concatenate(std::move(states), 0), name + ".o_proj", exact_lanes);
    }
    for (int i = 0; i < width; ++i) {
        const auto position = lanes[i].position;
        const int32_t positions[] = {position, position, position};
        states.push_back(full_state(weights, name, projected.lane(i),
                                    Array(positions, {1, 3}, mx::int32), *lanes[i].cache, rotary));
    }
    ++shared_attention_layers[1];
    return weights.linear(mx::concatenate(std::move(states), 0), name + ".o_proj", exact_lanes);
}

struct PrefillAttentionLane {
    Cache* cache;
    Array positions;
};

inline Array prefill_attention(const Weights& weights, const std::string& prefix, bool linear,
                               const Array& input, std::span<const PrefillAttentionLane> lanes,
                               const attention_detail::RotaryEmbedding& rotary) {
    // Even when the cohort ends in one-row tails, project the whole cohort.
    int offset = 0;
    const auto name = prefix + (linear ? ".linear_attn" : ".self_attn");
    std::vector<Array> states;
    states.reserve(lanes.size());
    if (linear) {
        const auto projected = attention_detail::delta_inputs(weights, name, input);
        const auto& norm_w = weights.get(name + ".norm.weight");
        const int value_heads = projected.z.shape(1) / gdn::dim;
        const int channels = projected.qkv.shape(1);
        bool can_batch_gdn = lanes.size() >= 2 &&
            lanes.size() <= static_cast<size_t>(gdn_out_norm::max_lanes) &&
            gdn_out_norm::lanes_enabled() &&
            mx::default_device() == mx::Device::gpu &&
            projected.qkv.dtype() == mx::bfloat16 && projected.z.dtype() == mx::bfloat16 &&
            (norm_w.dtype() == mx::bfloat16 || norm_w.dtype() == mx::float32) &&
            norm_w.shape() == mx::Shape{gdn::dim} &&
            value_heads > 0 &&
            gdn_out_norm::lanes_qualified(true, projected.z.dtype(), norm_w.dtype());
        int total_rows = 0;
        if (can_batch_gdn) {
            for (const auto& lane : lanes) {
                const int rows = lane.positions.shape(0);
                if (rows <= 0) {
                    can_batch_gdn = false;
                    break;
                }
                total_rows += rows;
            }
            if (total_rows != projected.qkv.shape(0)) {
                can_batch_gdn = false;
            }
        }
        if (can_batch_gdn) {
            const auto& conv_weight = weights.get(name + ".conv1d.weight");
            const auto& dt_bias = weights.get(name + ".dt_bias");
            const auto& rate_log = weights.get(name + ".A_log");
            const bool decay_beta_ok = attention_detail::gdn_decay_beta_enabled() &&
                projected.a.dtype() == mx::bfloat16 && projected.b.dtype() == mx::bfloat16 &&
                (dt_bias.dtype() == mx::bfloat16 || dt_bias.dtype() == mx::float32) &&
                (rate_log.dtype() == mx::bfloat16 || rate_log.dtype() == mx::float32) &&
                projected.a.ndim() == 2 && projected.b.shape() == projected.a.shape() &&
                dt_bias.shape() == mx::Shape{value_heads} && rate_log.shape() == mx::Shape{value_heads} &&
                value_heads > 0 && value_heads <= 1024 &&
                attention_detail::gdn_decay_beta_qualified(rate_log.dtype(), dt_bias.dtype());
            auto decay_beta_all = decay_beta_ok
                ? attention_detail::gdn_decay_beta_fused(projected.a, projected.b, dt_bias, rate_log)
                : attention_detail::gdn_decay_beta_stock(projected.a, projected.b, dt_bias, rate_log);
            std::vector<Array> y_lanes;
            y_lanes.reserve(lanes.size());
            std::vector<Array> own_tails;
            for (const auto& lane : lanes) {
                const int rows = lane.positions.shape(0);
                auto& cache = lane.cache->delta;
                auto qkv_lane = mx::slice(projected.qkv, {offset, 0}, {offset + rows, channels});
                auto history = cache.conv_tail
                    ? *cache.conv_tail
                    : mx::zeros({gdn::tail, channels}, qkv_lane.dtype());
                const bool own_tail = rows > 1 && attention_detail::own_prefill_tails();
                auto [q, k, v, next_tail] = own_tail &&
                        gdn::prefill_prework_enabled() &&
                        gdn::dense_available() &&
                        gdn::prefill_prework_eligible(qkv_lane, history, conv_weight)
                    ? gdn::prefill_prework<true>(qkv_lane, history, conv_weight, attention_detail::eps)
                    : attention_detail::delta_prework_stock(
                          qkv_lane, history, conv_weight, attention_detail::DeltaVariant::DenseQwen, own_tail);
                auto decay_lane = mx::slice(decay_beta_all[0], {0, offset, 0}, {1, offset + rows, value_heads});
                auto beta_lane = mx::slice(decay_beta_all[1], {0, offset, 0}, {1, offset + rows, value_heads});
                auto result = attention_detail::delta_scan(
                    q, k, v, decay_lane, beta_lane,
                    cache.recurrent, rows >= 64 && gdn::tb12_enabled());
                y_lanes.push_back(std::move(result[0]));
                cache.conv_tail = std::move(next_tail);
                cache.recurrent = std::move(result[1]);
                if (own_tail) {
                    own_tails.push_back(*cache.conv_tail);
                }
                offset += rows;
            }
            auto flat = gdn_out_norm::run_lanes(y_lanes, projected.z, norm_w, attention_detail::eps, true);
            if (!own_tails.empty()) {
                flat = mx::depends({flat}, own_tails)[0];
            }
            return weights.linear(flat, name + ".out_proj");
        }
        for (const auto& lane : lanes) {
            const int rows = lane.positions.shape(0);
            states.push_back(dense_delta_state(
                weights, name, projected.segment(offset, rows), lane.cache->delta, false));
            offset += rows;
        }
    } else {
        const auto projected = full_inputs(weights, name, input);
        bool any_rot4 = false;
        for (const auto& lane : lanes) {
            if (use_rot4_kv(*lane.cache)) {
                any_rot4 = true;
                break;
            }
        }
        bool can_batch_full = !any_rot4 && lanes.size() >= 2 && lanes.size() <= qwen27_pair_sdpa::max_lanes &&
            projected.qg.dtype() == mx::bfloat16 && full_gate_lanes_available();
        int total_rows = 0;
        if (can_batch_full) {
            for (const auto& lane : lanes) {
                if (lane.positions.ndim() != 2 || lane.positions.shape(1) != 3 ||
                    lane.positions.shape(0) <= 0) {
                    can_batch_full = false;
                    break;
                }
                total_rows += lane.positions.shape(0);
            }
            if (total_rows != projected.qg.shape(0)) {
                can_batch_full = false;
            }
        }
        if (can_batch_full) {
            std::vector<Array> pos_parts;
            pos_parts.reserve(lanes.size());
            for (const auto& lane : lanes) {
                pos_parts.push_back(lane.positions);
            }
            auto all_positions = mx::concatenate(std::move(pos_parts), 0);
            auto [q_all, k_hm_all] = full_qk_norm_rope(
                weights, name, projected.qg, projected.k, all_positions, rotary, false);
            std::vector<Array> attended_lanes;
            attended_lanes.reserve(lanes.size());
            for (const auto& lane : lanes) {
                const int rows = lane.positions.shape(0);
                auto& cache = *lane.cache;
                const int past = cache.length;
                auto q_lane = mx::slice(q_all, {offset, 0, 0},
                                        {offset + rows, query_heads, head_dim});
                auto k_slice = mx::slice(k_hm_all, {0, offset, 0},
                                         {kv_heads, offset + rows, head_dim});
                bool grew = false;
                bool retired_slab = false;
                std::vector<Array> release_slabs;
                auto k = append_kv(cache.keys, k_slice, past, cache.max_capacity, &grew,
                                   &release_slabs, &retired_slab);
                if (rows > 8 && cache.values) {
                    constexpr int tile_rows = 32;
                    const int end = k.shape(1);
                    const int padding = (tile_rows - end % tile_rows) % tile_rows;
                    if (padding > 0 && cache.values->shape(1) - end >= padding &&
                        cache.keys->shape(1) - end >= padding &&
                        qwen27_pair_sdpa::nax_available() &&
                        (mx::result_type(q_lane, k, *cache.values) != mx::float32 ||
                         mx::env::enable_tf32())) {
                        const auto zeros = mx::zeros({kv_heads, padding, head_dim},
                                                     cache.values->dtype());
                        cache.values = mx::slice_update(*cache.values, zeros, {0, end, 0},
                                                        {kv_heads, end + padding, head_dim});
                    }
                }
                auto v_slice = mx::slice(projected.v, {offset, 0},
                                         {offset + rows, kv_heads * head_dim});
                auto v_lane = mx::reshape(v_slice, {rows, kv_heads, head_dim});
                auto v = append_kv(cache.values, mx::transpose(v_lane, {1, 0, 2}),
                                   past, cache.max_capacity, &grew, &release_slabs, &retired_slab);
                attention_detail::retire_grown_kv_slabs(release_slabs, grew, retired_slab,
                                                        cache.keys, cache.values);
                cache.length += rows;

                const bool short_fused_available =
                    rows <= 32 / (query_heads / kv_heads) || k.shape(1) >= 128;
                const bool force_fused = rows > 1 && mx::default_device() == mx::Device::gpu &&
                    (rows > 8 || short_fused_available);
                auto attended = mx::fast::scaled_dot_product_attention(
                    mx::expand_dims(mx::transpose(q_lane, {1, 0, 2}), 0),
                    mx::expand_dims(k, 0), mx::expand_dims(v, 0),
                    1.0f / 16.0f, -1, rows == 1 ? "" : "causal", {}, {}, force_fused);
                attended_lanes.push_back(sdpa_to_blhd(attended, rows));
                offset += rows;
            }
            return weights.linear(
                full_gate_output_lanes(attended_lanes, projected.qg, /*head_major=*/false),
                name + ".o_proj");
        }
        for (const auto& lane : lanes) {
            const int rows = lane.positions.shape(0);
            states.push_back(full_state(weights, name, projected.segment(offset, rows),
                                        lane.positions, *lane.cache, rotary));
            offset += rows;
        }
    }
    return weights.linear(mx::concatenate(std::move(states), 0),
                          name + (linear ? ".out_proj" : ".o_proj"));
}

inline std::atomic<uint64_t>& residual_rms_norm_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t residual_rms_norm_dispatch_count() {
    return residual_rms_norm_dispatch_counter().load(std::memory_order_relaxed);
}

// Set VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM=0 to select the stock residual add and RMSNorm path.
inline bool residual_rms_norm_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const auto* value = std::getenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM");
    return !value || std::string_view(value) != "0";
}

inline int residual_rms_norm_tg(int d) {
    const int needed = ((d / 4) + 31) / 32 * 32;
    return std::min(1024, std::max(32, needed));
}

inline std::pair<Array, Array> residual_rms_norm_bf16_launch(
    const Array& x, const Array& y, const Array& weight, float eps,
    int rows, int d) {
    static const auto kernel = vf::metal_kernel(
        "vf_qwen35_residual_rms_norm_bf16",
        {"x", "y", "w", "params", "eps_buf"},
        {"h_out", "norm_out"},
        R"metal(
        #pragma clang fp contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint rows = uint(params[0]);
        const uint D = uint(params[1]);
        const uint TG = threads_per_threadgroup.x;
        if (row >= rows) return;

        const size_t base = size_t(row) * size_t(D);
        float4 vals[2];
        float acc = 0.0f;
        uint it = 0u;
        for (uint col = tid * 4u; col < D; col += TG * 4u, ++it) {
            const float4 xv = float4(*(const device packed_bfloat4*)(x + base + col));
            const float4 yv = float4(*(const device packed_bfloat4*)(y + base + col));
            const float4 s_f32 = xv + yv;
            const packed_bfloat4 h_bf = packed_bfloat4(
                bfloat16_t(s_f32.x), bfloat16_t(s_f32.y),
                bfloat16_t(s_f32.z), bfloat16_t(s_f32.w));
            *(device packed_bfloat4*)(h_out + base + col) = h_bf;
            const float4 v = float4(h_bf);
            vals[it] = v;
            acc = metal::fma(v.x, v.x, acc);
            acc = metal::fma(v.y, v.y, acc);
            acc = metal::fma(v.z, v.z, acc);
            acc = metal::fma(v.w, v.w, acc);
        }

        acc = simd_sum(acc);
        threadgroup float sg_sums[32];
        if (lane == 0u) {
            sg_sums[sg] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint num_sg = TG / 32u;
        if (sg == 0u) {
            float s = (lane < num_sg) ? sg_sums[lane] : 0.0f;
            s = simd_sum(s);
            if (lane == 0u) {
                sg_sums[0] = metal::precise::rsqrt(s / float(D) + eps_buf[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv = sg_sums[0];
        it = 0u;
        for (uint col = tid * 4u; col < D; col += TG * 4u, ++it) {
            const packed_bfloat4 w_bf = *(const device packed_bfloat4*)(w + col);
            const float4 v = vals[it];
            const packed_bfloat4 o_bf = packed_bfloat4(
                w_bf.x * bfloat16_t(v.x * inv),
                w_bf.y * bfloat16_t(v.y * inv),
                w_bf.z * bfloat16_t(v.z * inv),
                w_bf.w * bfloat16_t(v.w * inv));
            *(device packed_bfloat4*)(norm_out + base + col) = o_bf;
        }
        )metal");

    const int tg = residual_rms_norm_tg(d);
    const std::array<int32_t, 8> p{rows, d};
    const std::array<float, 8> f{eps};
    Array params(p.data(), {8}, mx::int32);
    Array eps_buf(f.data(), {8}, mx::float32);
    Array x_c = mx::contiguous(x);
    Array y_c = mx::contiguous(y);
    Array w_c = mx::contiguous(weight);
    auto outs = kernel({x_c, y_c, w_c, params, eps_buf}, {x.shape(), x.shape()},
                       {mx::bfloat16, mx::bfloat16},
                       {rows * tg, 1, 1}, {tg, 1, 1}, {}, std::nullopt, false, {});
    return {outs[0], outs[1]};
}

inline bool residual_rms_norm_1024_launches() {
    static const bool launched = vf::launches("Qwen35 residual RMSNorm 1024-thread", [] {
        Array z = mx::zeros({1, 4096}, mx::bfloat16);
        auto [h, n] = residual_rms_norm_bf16_launch(z, z, mx::ones({4096}, mx::bfloat16),
                                                    attention_detail::eps, 1, 4096);
        mx::eval({h, n});
    });
    return launched;
}

// Self-proving wide-row probe for D > 4096 on the real bfloat16 rms_norm pipeline.
inline bool residual_rms_norm_wide_qualified(int d) {
    if (d < 8 || (d % 4) != 0 || d > 8192) {
        return false;
    }
    if (d <= 4096) {
        return residual_rms_norm_tg(d) <= 512 || residual_rms_norm_1024_launches();
    }
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    static std::mutex cache_mu;
    static std::unordered_map<int, bool> cache;
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        if (const auto it = cache.find(d); it != cache.end()) {
            return it->second;
        }
    }

    auto bf16_to_f32 = [](uint16_t b) -> float {
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto f32_bits = [](float f) -> uint32_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        return u;
    };
    auto f32_to_bf16_rne = [&](float f) -> uint16_t {
        const uint32_t u = f32_bits(f);
        const uint32_t rounding = 0x7fffu + ((u >> 16) & 1u);
        return static_cast<uint16_t>((u + rounding) >> 16);
    };
    auto shift_ulp = [&](float f, int delta) -> float {
        const uint32_t u = static_cast<uint32_t>(
            static_cast<int64_t>(f32_bits(f)) + static_cast<int64_t>(delta));
        float out = 0.0f;
        std::memcpy(&out, &u, sizeof(out));
        return out;
    };

    bool ok = false;
    try {
        constexpr int kCapRows = 31;
        constexpr int kRowA = 31;
        constexpr int kRowB = 32;
        constexpr int kProbeRows = 33;
        constexpr size_t kWitnessStart = 8;
        constexpr size_t kWitnessCount = 120;
        const float eps = attention_detail::eps;
        const size_t stride_d = static_cast<size_t>(d);

        struct ProbeCandidate {
            float big = 0.0f;
            float bal = 0.0f;
            float inv_a = 0.0f;
            bool valid = false;
        };
        constexpr int kTargetOffsets[9] = {0, -1, 1, -2, 2, -3, 3, -4, 4};
        constexpr int kCandidateSlots = 9;
        ProbeCandidate candidates[kCandidateSlots]{};
        int found_slots = 0;

        float witness_vals[128];
        for (int m = 0; m < 128; ++m) {
            witness_vals[m] = bf16_to_f32(static_cast<uint16_t>(0x3300u | static_cast<uint16_t>(m)));
        }

        const float fd = static_cast<float>(d);
        for (uint16_t b1 = 0x4580u; b1 <= 0x4590u && found_slots < kCandidateSlots; ++b1) {
            const float big = bf16_to_f32(b1);
            const float big2 = big * big;
            for (uint16_t b2 = 0x4400u; b2 <= 0x4560u && found_slots < kCandidateSlots; ++b2) {
                const float bal = bf16_to_f32(b2);
                const float s_fma = std::fmaf(bal, bal, big2);
                const float s_add = big2 + bal * bal;
                if (s_fma != s_add || s_fma < 16777216.0f || s_fma >= 33554432.0f) {
                    continue;
                }
                if ((f32_bits(s_fma) & 1u) != 0u) {
                    continue;
                }
                const float mean_a = s_fma / fd + eps;
                const float mean_b = (s_fma + 4.0f) / fd + eps;
                const float inv_a = static_cast<float>(1.0 / std::sqrt(static_cast<double>(mean_a)));
                const float inv_b = static_cast<float>(1.0 / std::sqrt(static_cast<double>(mean_b)));
                bool pair_used = false;
                for (int m = 0; m < 128 && found_slots < kCandidateSlots && !pair_used; ++m) {
                    const float pa = witness_vals[m] * inv_a;
                    const float pb = witness_vals[m] * inv_b;
                    for (int slot = 0; slot < kCandidateSlots; ++slot) {
                        if (!candidates[slot].valid &&
                            f32_to_bf16_rne(shift_ulp(pa, kTargetOffsets[slot])) !=
                                f32_to_bf16_rne(shift_ulp(pb, kTargetOffsets[slot]))) {
                            candidates[slot] = {big, bal, inv_a, true};
                            ++found_slots;
                            pair_used = true;
                            break;
                        }
                    }
                }
            }
        }

        const Array w_ones = mx::ones({d}, mx::bfloat16);
        const Array zeros = mx::zeros({kProbeRows, d}, mx::bfloat16);
        for (const auto& cand : candidates) {
            if (!cand.valid) {
                continue;
            }
            std::vector<int> order(128);
            for (int m = 0; m < 128; ++m) {
                order[static_cast<size_t>(m)] = m;
            }
            std::sort(order.begin(), order.end(), [&](int lhs, int rhs) {
                const int dl = std::abs(
                    static_cast<int>(f32_bits(witness_vals[lhs] * cand.inv_a) & 0xffffu) - 0x8000);
                const int dr = std::abs(
                    static_cast<int>(f32_bits(witness_vals[rhs] * cand.inv_a) & 0xffffu) - 0x8000);
                return dl < dr;
            });

            std::vector<float> x_vals(static_cast<size_t>(kProbeRows) * stride_d, 0.0f);
            auto fill_base = [&](size_t row_off) {
                x_vals[row_off + 0] = cand.big;
                x_vals[row_off + 1] = cand.bal;
                for (size_t w = 0; w < kWitnessCount; ++w) {
                    x_vals[row_off + kWitnessStart + w] = witness_vals[order[w]];
                }
            };
            for (int k = 0; k < kCapRows; ++k) {
                const int cap_threads = 32 * (k + 1);
                const size_t row_off = static_cast<size_t>(k) * stride_d;
                fill_base(row_off);
                const size_t stride_col = static_cast<size_t>(4 * cap_threads);
                for (size_t j = 0; j < 4; ++j) {
                    x_vals[row_off + stride_col + j] = 1.0f;
                }
            }
            fill_base(static_cast<size_t>(kRowA) * stride_d);
            fill_base(static_cast<size_t>(kRowB) * stride_d);
            x_vals[static_cast<size_t>(kRowB) * stride_d + 4] = 2.0f;

            const Array x_probe = mx::astype(
                Array(x_vals.data(), {kProbeRows, d}, mx::float32), mx::bfloat16);
            const Array ref_norm = mx::contiguous(mx::fast::rms_norm(x_probe, w_ones, eps));
            const Array ref_raw = mx::view(ref_norm, mx::uint16);
            mx::eval(ref_raw);
            mx::synchronize();

            const uint16_t* ref_ptr = ref_raw.data<uint16_t>();
            size_t witness_col = stride_d;
            uint16_t bits_b = 0;
            for (size_t w = 0; w < kWitnessCount; ++w) {
                const size_t col = kWitnessStart + w;
                const uint16_t ba = ref_ptr[static_cast<size_t>(kRowA) * stride_d + col];
                const uint16_t bb = ref_ptr[static_cast<size_t>(kRowB) * stride_d + col];
                if (ba != bb) {
                    witness_col = col;
                    bits_b = bb;
                    break;
                }
            }
            if (witness_col == stride_d) {
                continue;
            }

            bool all_caps_full = true;
            for (int k = 0; k < kCapRows; ++k) {
                if (ref_ptr[static_cast<size_t>(k) * stride_d + witness_col] != bits_b) {
                    all_caps_full = false;
                    break;
                }
            }
            if (!all_caps_full) {
                ok = false;
                break;
            }

            auto [got_h, got_norm] = residual_rms_norm_bf16_launch(
                x_probe, zeros, w_ones, eps, kProbeRows, d);
            const Array got_h_c = mx::contiguous(got_h);
            const Array got_n_c = mx::contiguous(got_norm);
            const Array ref_h_c = mx::contiguous(x_probe);
            mx::eval({got_h_c, got_n_c, ref_h_c});
            mx::synchronize();
            ok = got_h_c.nbytes() == ref_h_c.nbytes() &&
                 got_n_c.nbytes() == ref_norm.nbytes() &&
                 std::memcmp(got_h_c.data<void>(), ref_h_c.data<void>(), ref_h_c.nbytes()) == 0 &&
                 std::memcmp(got_n_c.data<void>(), ref_norm.data<void>(), ref_norm.nbytes()) == 0;
            break;
        }
    } catch (...) {
        ok = false;
    }

    std::lock_guard<std::mutex> lock(cache_mu);
    cache[d] = ok;
    return ok;
}

inline std::pair<Array, Array> residual_rms_norm_bf16(
    const Array& x, const Array& y, const Array& weight, float eps) {
    if (residual_rms_norm_enabled() &&
        x.dtype() == mx::bfloat16 && y.dtype() == mx::bfloat16 &&
        weight.dtype() == mx::bfloat16 &&
        x.shape() == y.shape() &&
        (x.ndim() == 2 || x.ndim() == 3)) {
        const int d = x.shape(-1);
        const bool weight_ok = weight.ndim() == 1 && weight.shape(0) == d;
        if (weight_ok && d >= 8 && (d % 4) == 0 && d <= 8192) {
            const size_t rows_sz = x.ndim() == 2
                ? static_cast<size_t>(x.shape(0))
                : static_cast<size_t>(x.shape(0)) * static_cast<size_t>(x.shape(1));
            const int tg = residual_rms_norm_tg(d);
            if (rows_sz > 0 &&
                rows_sz <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
                rows_sz * static_cast<size_t>(tg) <=
                    static_cast<size_t>(std::numeric_limits<int>::max()) &&
                residual_rms_norm_wide_qualified(d)) {
                residual_rms_norm_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
                return residual_rms_norm_bf16_launch(
                    x, y, weight, eps, static_cast<int>(rows_sz), d);
            }
        }
    }
    Array h = x + y;
    Array normed = mx::fast::rms_norm(h, weight, eps);
    return {std::move(h), std::move(normed)};
}

inline constexpr int prefill_residual_norm_min_rows = 64;

// Set VESPERFORGE_QWEN35_DECODE_CROSS_NORM=0 to select stock MLP residual add and next RMSNorm
// in multi-row speculative verification.
inline bool decode_cross_norm_enabled() {
    if (!residual_rms_norm_enabled()) {
        return false;
    }
    const auto* value = std::getenv("VESPERFORGE_QWEN35_DECODE_CROSS_NORM");
    return !value || std::string_view(value) != "0";
}

struct BlockOutput {
    Array hidden;
    std::optional<Array> next_norm;
};

template<class Attend>
inline BlockOutput block_with_attention_fused(
    const Weights& weights, const std::string& prefix,
    const Array& x, Attend&& attend,
    const Array* pre_normed = nullptr,
    const Array* next_norm_weight = nullptr,
    bool exact_lanes = false,
    int min_next_norm_rows = prefill_residual_norm_min_rows) {
    auto input = pre_normed ? *pre_normed
                            : norm(weights, x, prefix + ".input_layernorm.weight");
    auto [h, feed] = residual_rms_norm_bf16(
        x, attend(input), weights.get(prefix + ".post_attention_layernorm.weight"),
        attention_detail::eps);
    auto mlp_out = mlp(weights, prefix + ".mlp", feed, exact_lanes);
    if (next_norm_weight && h.ndim() >= 2 && h.shape(0) >= min_next_norm_rows) {
        auto [next_h, next_n] = residual_rms_norm_bf16(
            h, mlp_out, *next_norm_weight, attention_detail::eps);
        return {std::move(next_h), std::move(next_n)};
    }
    return {h + mlp_out, std::nullopt};
}

template<class Attend>
inline Array block_with_attention(const Weights& weights, const std::string& prefix,
                                  const Array& x, Attend&& attend, bool exact_lanes = false) {
    return block_with_attention_fused(
               weights, prefix, x, std::forward<Attend>(attend), nullptr, nullptr, exact_lanes)
        .hidden;
}

inline BlockOutput block_fused(const Weights& weights, const std::string& prefix, bool linear,
                               const Array& x, const Array& positions, Cache& cache,
                               const attention_detail::RotaryEmbedding& rotary,
                               const Array* pre_normed = nullptr,
                               const Array* next_norm_weight = nullptr) {
    return block_with_attention_fused(
        weights, prefix, x,
        [&](const Array& input) {
            return attention_block(weights, prefix, linear, input, positions, cache, rotary);
        },
        pre_normed, next_norm_weight);
}

inline Array block(const Weights& weights, const std::string& prefix, bool linear,
                   const Array& x, const Array& positions, Cache& cache,
                   const attention_detail::RotaryEmbedding& rotary) {
    return block_with_attention(weights, prefix, x, [&](const Array& input) {
        return attention_block(weights, prefix, linear, input, positions, cache, rotary);
    });
}

} // namespace vf::qwen35
