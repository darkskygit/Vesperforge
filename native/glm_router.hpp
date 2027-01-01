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

}  // namespace vf::glm_router
