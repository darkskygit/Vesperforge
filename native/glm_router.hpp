#pragma once

#include "metal_kernel.hpp"
#include "text_weights.hpp"
#include "glm_decode_profile.hpp"
#include "vendor/omlx_glm/router_source.hpp"

#include <array>
#include <cstdlib>
#include <string_view>

namespace vf::glm_router {

inline constexpr int hidden = 4096;
inline constexpr int experts = 288;
inline constexpr int top_k = 8;

struct Selection {
    Array ids;
    Array weights;
};

enum Metric { calls, checks, layer_mask, raw_diff, sigmoid_diff, biased_diff, ids_diff, weights_diff, count };
inline thread_local std::array<std::array<uint64_t, count>, 5> counters{};

inline bool flag(const char* name) {
    const auto* value = std::getenv(name);
    return value && std::string_view(value) == "1";
}

inline bool enabled(int width) {
    return glm_decode_profile::allows(glm_decode_profile::router_widths(), width);
}

inline bool verify_enabled() {
    static const bool on = flag("VESPERFORGE_GLM_DECODE_ROUTER_VERIFY");
    return on;
}

// The router kernel widens each weight and bias element to FP32, so BF16 and FP32
// checkpoints share one kernel source.
inline bool supports_weight_dtype(mx::Dtype dtype) {
    return dtype == mx::bfloat16 || dtype == mx::float32;
}

inline bool supports(const Array& x, const Array& weight, const Array& bias) {
    if (x.ndim() != 2 || x.shape(1) != hidden ||
        weight.shape() != mx::Shape{experts, hidden} || bias.shape() != mx::Shape{experts} ||
        x.dtype() != mx::bfloat16 || !supports_weight_dtype(weight.dtype()) ||
        !supports_weight_dtype(bias.dtype()) || mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const int rows = x.shape(0);
    return glm_decode_profile::exact_fp32() && rows >= 1 && rows <= 8;
}

struct Stock {
    Array raw;
    Array sigmoid;
    Array biased;
    Selection selected;
};

inline Selection stock_select(const Array& sigmoid, const Array& biased) {
    auto order = mx::argpartition(-biased, top_k - 1, -1);
    const auto ids = mx::slice(order, {0, 0}, {order.shape(0), top_k});
    auto weights = mx::take_along_axis(sigmoid, ids, -1);
    weights = (weights / mx::sum(weights, -1, true)) * 2.5f;
    return {ids, weights};
}

inline Stock stock(const Array& x, const Array& weight, const Array& bias) {
    auto raw = mx::matmul(mx::astype(x, mx::float32), mx::transpose(mx::astype(weight, mx::float32)));
    auto sigmoid = mx::sigmoid(raw);
    auto biased = sigmoid + mx::astype(bias, mx::float32);
    auto selected = stock_select(sigmoid, biased);
    return {raw, sigmoid, biased, selected};
}

inline std::vector<Array> score(const Array& x, const Array& weight, const Array& bias, bool witness) {
    static const auto compute = vf::metal_kernel("vf_glm_router_gemv_sigmoid",
        {"hidden", "weight", "bias"}, {"sigmoid", "biased"}, omlx_glm::router_logits);
    const int rows = x.shape(0);
    const int rtile = (rows >= 1 && rows <= 8) ? rows : 1;
    const int grid_y = (rows >= 1 && rows <= 8) ? 1 : rows;
    if (!witness) {
        return compute({x, weight, bias}, {{rows, experts}, {rows, experts}},
                       {mx::float32, mx::float32}, {128 * (experts / 4), grid_y, 1}, {128, 1, 1},
                       {{"ROWS", rtile}}, std::nullopt, false, {});
    }
    static const auto checked = [] {
        std::string body(omlx_glm::router_logits);
        constexpr std::string_view at = "/* raw witness */";
        body.replace(body.find(at), at.size(), "raw[i] = d;");
        return vf::metal_kernel("vf_glm_router_gemv_sigmoid_verify",
            {"hidden", "weight", "bias"}, {"sigmoid", "biased", "raw"}, body);
    }();
    return checked({x, weight, bias}, {{rows, experts}, {rows, experts}, {rows, experts}},
                   {mx::float32, mx::float32, mx::float32}, {128 * (experts / 4), grid_y, 1}, {128, 1, 1},
                   {{"ROWS", rtile}}, std::nullopt, false, {});
}

inline Selection select(const Array& sigmoid, const Array& biased) {
    static const auto select_rows = vf::metal_kernel("vf_glm_router_select",
        {"sigmoid", "biased"}, {"ids", "weights"}, omlx_glm::router_select);
    const int rows = sigmoid.shape(0);
    auto output = select_rows({sigmoid, biased}, {{rows, top_k}, {rows, top_k}},
        {mx::uint32, mx::float32}, {32 * rows, 1, 1}, {32, 1, 1}, {}, std::nullopt, false, {});
    return {output[0], output[1]};
}

inline Array differences(const Array& a, const Array& b) {
    return mx::sum(mx::astype(mx::not_equal(mx::view(a, mx::uint32), mx::view(b, mx::uint32)), mx::int32));
}

inline std::array<uint64_t, 5> compare(const Array& x, const Array& weight, const Array& bias,
                                       const std::vector<Array>& scores, const Selection& selected) {
    std::vector<Array> diffs;
    const auto rows = mx::split(x, x.shape(0), 0);
    for (int lane = 0; lane < x.shape(0); ++lane) {
        const auto ref = stock(rows[lane], weight, bias);
        auto row = [lane](const Array& array) {
            return mx::slice(array, {lane, 0}, {lane + 1, array.shape(1)});
        };
        diffs.push_back(differences(row(scores[2]), ref.raw));
        diffs.push_back(differences(row(scores[0]), ref.sigmoid));
        diffs.push_back(differences(row(scores[1]), ref.biased));
        diffs.push_back(differences(row(selected.ids), ref.selected.ids));
        diffs.push_back(differences(row(selected.weights), ref.selected.weights));
    }
    auto sums = mx::sum(mx::reshape(mx::stack(diffs), {-1, 5}), 0);
    mx::eval(sums);
    std::array<uint64_t, 5> counts{};
    for (size_t i = 0; i < counts.size(); ++i) {
        counts[i] = sums.data<int>()[i];
    }
    return counts;
}

inline std::optional<Selection> candidate(const Array& x, const Array& weight, const Array& bias,
                                           int layer) {
    if (!enabled(x.shape(0)) || !supports(x, weight, bias)) {
        return std::nullopt;
    }
    const bool witness = verify_enabled();
    auto scores = score(x, weight, bias, witness);
    auto selected = select(scores[0], scores[1]);
    if (x.shape(0) >= 0 && x.shape(0) < static_cast<int>(counters.size())) {
        auto& row = counters[x.shape(0)];
        ++row[calls];
        row[layer_mask] |= uint64_t{1} << layer;
        if (witness) {
            const auto diffs = compare(x, weight, bias, scores, selected);
            ++row[checks];
            for (size_t i = 0; i < diffs.size(); ++i) {
                row[raw_diff + i] += diffs[i];
            }
        }
    }
    return selected;
}

enum class RouterBiasSpace : uint8_t {
    Score = 0,
    Logit = 1,
};

inline constexpr const char* kRoutedLogitsSource = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    const uint lane = thread_index_in_simdgroup;
    const uint expert = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
    const uint base_row = threadgroup_position_in_grid.y * uint(ROWS);
    const uint total_rows = uint(hidden_shape[0]);
    if (expert >= uint(EXPERTS)) return;
    const auto matrix = weight + size_t(expert) * size_t(DIM);

    float dot[ROWS];
    #pragma unroll
    for (uint r = 0; r < uint(ROWS); ++r) {
        dot[r] = 0.0f;
    }
    for (uint offset = lane * 4u; offset < uint(DIM); offset += 128u) {
        const float w0 = float(matrix[offset + 0u]);
        const float w1 = float(matrix[offset + 1u]);
        const float w2 = float(matrix[offset + 2u]);
        const float w3 = float(matrix[offset + 3u]);
        #pragma unroll
        for (uint r = 0; r < uint(ROWS); ++r) {
            const uint row = min(base_row + r, total_rows - 1u);
            const device bfloat16_t* vec = hidden + size_t(row) * size_t(DIM) + offset;
            dot[r] += w0 * float(vec[0]);
            dot[r] += w1 * float(vec[1]);
            dot[r] += w2 * float(vec[2]);
            dot[r] += w3 * float(vec[3]);
        }
    }
    const float b = float(bias[expert]);
    #pragma unroll
    for (uint r = 0; r < uint(ROWS); ++r) {
        float d = dot[r];
        for (ushort off = 16; off >= 1; off >>= 1) {
            d += simd_shuffle_down(d, off);
        }
        if (lane == 0u && base_row + r < total_rows) {
            const uint i = (base_row + r) * uint(EXPERTS) + expert;
            const float y_raw = 1.0f / (1.0f + metal::precise::exp(metal::abs(d)));
            const float s_raw = d < 0.0f ? y_raw : 1.0f - y_raw;
            if constexpr (BIAS_LOGIT) {
                const float db = d + b;
                const float y_b = 1.0f / (1.0f + metal::precise::exp(metal::abs(db)));
                const float s_b = db < 0.0f ? y_b : 1.0f - y_b;
                choice[i] = s_b;
                score[i] = UNBIASED_RENORM ? s_raw : s_b;
            } else {
                score[i] = s_raw;
                choice[i] = s_raw + b;
            }
        }
    }
)metal";

inline constexpr const char* kRoutedSelectSource = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    const uint lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.x;
    const device float* row_choice = choice + size_t(row) * size_t(EXPERTS);
    const device float* row_score = score + size_t(row) * size_t(EXPERTS);
    constexpr uint CHUNKS = uint(EXPERTS) / 32u;
    float local_choice[CHUNKS];
    bool used[CHUNKS];
    #pragma unroll
    for (uint j = 0; j < CHUNKS; ++j) {
        local_choice[j] = row_choice[j * 32u + lane];
        used[j] = false;
    }
    uint picked[TOPK];
    for (uint rank = 0; rank < uint(TOPK); ++rank) {
        float best = -INFINITY;
        uint index = 0x7fffffffu;
        for (uint j = 0; j < CHUNKS; ++j) {
            const uint e = j * 32u + lane;
            const float s = local_choice[j];
            if (!used[j] && !isnan(s) &&
                (index == 0x7fffffffu || s > best || (s == best && e < index))) {
                best = s;
                index = e;
            }
        }
        for (ushort off = 16; off >= 1; off >>= 1) {
            const float other = simd_shuffle_xor(best, off);
            const uint other_index = simd_shuffle_xor(index, off);
            if (other_index != 0x7fffffffu &&
                (index == 0x7fffffffu || other > best ||
                 (other == best && other_index < index))) {
                best = other;
                index = other_index;
            }
        }
        if (index == 0x7fffffffu) {
            for (uint j = 0; j < CHUNKS; ++j) {
                if (!used[j]) {
                    index = min(index, j * 32u + lane);
                }
            }
            for (ushort off = 16; off >= 1; off >>= 1) {
                index = min(index, simd_shuffle_xor(index, off));
            }
        }
        picked[rank] = index;
        if ((index & 31u) == lane) {
            used[index >> 5] = true;
        }
    }
    if (lane == 0u) {
        const float scale = routed_scale[0];
        float total = 0.0f;
        float gathered[TOPK];
        for (uint rank = 0; rank < uint(TOPK); ++rank) {
            gathered[rank] = row_score[picked[rank]];
            total = gathered[rank] + total;
        }
        for (uint rank = 0; rank < uint(TOPK); ++rank) {
            ids[size_t(row) * size_t(TOPK) + rank] = picked[rank];
            weights[size_t(row) * size_t(TOPK) + rank] = (gathered[rank] / total) * scale;
        }
    }
)metal";

inline Stock select_routed_stock(
    const Array& x,
    const Array& gate_weight,
    const Array& bias,
    int k,
    float routed_scale,
    RouterBiasSpace bias_space,
    bool unbiased_renorm = false) {
    auto x_f32 = mx::astype(x, mx::float32);
    auto w_f32 = mx::astype(gate_weight, mx::float32);
    auto b_f32 = mx::astype(bias, mx::float32);
    const int rows = x.shape(0);
    const int num_experts = gate_weight.shape(0);

    // Match single-row GEMV reduction order for every row in the batch.
    Array raw(0.0f);
    if (rows == 1) {
        raw = mx::matmul(x_f32, mx::transpose(w_f32));
    } else {
        std::vector<Array> parts;
        parts.reserve(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            auto xr = mx::slice(x_f32, {r, 0}, {r + 1, x.shape(1)});
            parts.push_back(mx::matmul(xr, mx::transpose(w_f32)));
        }
        raw = mx::concatenate(std::move(parts), 0);
    }

    Array score_arr(0.0f);
    Array choice_arr(0.0f);
    if (bias_space == RouterBiasSpace::Logit) {
        auto biased_logits = raw + b_f32;
        auto sig_b = mx::sigmoid(biased_logits);
        choice_arr = sig_b;
        score_arr = unbiased_renorm ? mx::sigmoid(raw) : sig_b;
    } else {
        auto sig = mx::sigmoid(raw);
        score_arr = sig;
        choice_arr = sig + b_f32;
    }

    // Deterministic top-k selection with smallest expert id tie-break.
    auto c_eval = mx::contiguous(choice_arr);
    auto s_eval = mx::contiguous(score_arr);
    mx::eval({c_eval, s_eval});
    const float* c_ptr = c_eval.data<float>();
    const float* s_ptr = s_eval.data<float>();
    std::vector<uint32_t> ids_host(static_cast<size_t>(rows) * static_cast<size_t>(k));
    std::vector<float> weights_host(static_cast<size_t>(rows) * static_cast<size_t>(k));
    std::vector<uint8_t> used(static_cast<size_t>(num_experts), 0);
    for (int r = 0; r < rows; ++r) {
        std::fill(used.begin(), used.end(), 0);
        const float* cr = c_ptr + static_cast<size_t>(r) * static_cast<size_t>(num_experts);
        const float* sr = s_ptr + static_cast<size_t>(r) * static_cast<size_t>(num_experts);
        float total = 0.0f;
        std::vector<float> gathered(static_cast<size_t>(k));
        for (int rank = 0; rank < k; ++rank) {
            float best = -std::numeric_limits<float>::infinity();
            int best_idx = -1;
            for (int e = 0; e < num_experts; ++e) {
                if (used[static_cast<size_t>(e)]) continue;
                const float v = cr[e];
                if (!std::isnan(v) && (best_idx < 0 || v > best)) {
                    best = v;
                    best_idx = e;
                }
            }
            if (best_idx < 0) {
                for (int e = 0; e < num_experts; ++e) {
                    if (!used[static_cast<size_t>(e)]) {
                        best_idx = e;
                        break;
                    }
                }
            }
            used[static_cast<size_t>(best_idx)] = 1;
            ids_host[static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(rank)] =
                static_cast<uint32_t>(best_idx);
            gathered[static_cast<size_t>(rank)] = sr[best_idx];
            total = gathered[static_cast<size_t>(rank)] + total;
        }
        for (int rank = 0; rank < k; ++rank) {
            weights_host[static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(rank)] =
                (gathered[static_cast<size_t>(rank)] / total) * routed_scale;
        }
    }
    Array ids(ids_host.data(), {rows, k}, mx::uint32);
    Array w_out(weights_host.data(), {rows, k}, mx::float32);
    return {raw, score_arr, choice_arr, {ids, w_out}};
}

inline bool supports_routed(const Array& x, const Array& gate_weight, const Array& bias, int k) {
    if (mx::default_device() != mx::Device::gpu) return false;
    if (x.ndim() != 2 || gate_weight.ndim() != 2 || bias.ndim() != 1) return false;
    const int rows = x.shape(0);
    const int dim = x.shape(1);
    const int num_experts = gate_weight.shape(0);
    if (rows <= 0 || dim <= 0 || (dim % 128) != 0) return false;
    if (gate_weight.shape(1) != dim || bias.shape(0) != num_experts) return false;
    if (num_experts <= 0 || (num_experts % 32) != 0 || num_experts > 1024) return false;
    if (k <= 0 || k > 16 || k > num_experts) return false;
    return x.dtype() == mx::bfloat16 && supports_weight_dtype(gate_weight.dtype()) &&
           supports_weight_dtype(bias.dtype());
}

inline Selection select_routed(
    const Array& x,
    const Array& gate_weight,
    const Array& bias,
    int k = 10,
    float routed_scale = 3.16f,
    RouterBiasSpace bias_space = RouterBiasSpace::Score,
    bool unbiased_renorm = false) {
    if (!supports_routed(x, gate_weight, bias, k)) {
        return select_routed_stock(x, gate_weight, bias, k, routed_scale, bias_space, unbiased_renorm)
            .selected;
    }

    static const auto score_kernel = vf::metal_kernel(
        "vf_routed_router_gemv_sigmoid",
        {"hidden", "weight", "bias"},
        {"score", "choice"},
        kRoutedLogitsSource);
    static const auto select_kernel = vf::metal_kernel(
        "vf_routed_router_select",
        {"score", "choice", "routed_scale"},
        {"ids", "weights"},
        kRoutedSelectSource);

    const int rows = x.shape(0);
    const int dim = x.shape(1);
    const int num_experts = gate_weight.shape(0);
    const int rtile = (rows >= 1 && rows <= 8) ? rows : 1;
    const int grid_y = (rows + rtile - 1) / rtile;
    const bool bias_logit = (bias_space == RouterBiasSpace::Logit);

    auto scored = score_kernel(
        {x, gate_weight, bias},
        {{rows, num_experts}, {rows, num_experts}},
        {mx::float32, mx::float32},
        {128 * (num_experts / 4), grid_y, 1},
        {128, 1, 1},
        {{"ROWS", rtile}, {"DIM", dim}, {"EXPERTS", num_experts},
         {"BIAS_LOGIT", bias_logit}, {"UNBIASED_RENORM", unbiased_renorm}},
        std::nullopt, false, {});

    Array scale_arr(&routed_scale, {1}, mx::float32);
    auto picked = select_kernel(
        {scored[0], scored[1], scale_arr},
        {{rows, k}, {rows, k}},
        {mx::uint32, mx::float32},
        {32 * rows, 1, 1},
        {32, 1, 1},
        {{"EXPERTS", num_experts}, {"TOPK", k}},
        std::nullopt, false, {});
    return {picked[0], picked[1]};
}

}  // namespace vf::glm_router
