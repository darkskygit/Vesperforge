// Offline parity and ABBA benchmark suite for prefill NAX MoE across MXFP4,
// 3-bit affine (g=128, g=64, and Hadamard rotated), and 3-bit Trellis T3.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native \
//     -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_nemochonk_prefill_moe.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_nemochonk_prefill_moe
//   /tmp/native_nemochonk_prefill_moe
// Pass the benchmark flag to run the in-process ABBA suite.

#include "nemochonk_prefill_moe.hpp"

#include <mlx/config.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace {

namespace mx = mlx::core;
using namespace vf::nemochonk::moe;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void release_cache() {
    mx::synchronize();
    mx::clear_cache();
}

double swap_used_mib() {
#ifdef __APPLE__
    struct xsw_usage sw{};
    size_t len = sizeof(sw);
    if (sysctlbyname("vm.swapusage", &sw, &len, nullptr, 0) == 0) {
        return static_cast<double>(sw.xsu_used) / static_cast<double>(1ull << 20);
    }
#endif
    return 0.0;
}

// Full-entropy 2D uint32 hash generator to avoid zero-page compression on large banks.
Array make_entropy_u32(const mx::Shape& shape, uint32_t seed) {
    size_t total = 1;
    for (int d : shape) total *= static_cast<size_t>(d);
    const int cols = shape.empty() ? 1 : shape.back();
    const int rows = static_cast<int>(total / static_cast<size_t>(cols));
    Array r = mx::reshape(mx::arange(0, rows, mx::uint32), {rows, 1});
    Array c = mx::reshape(mx::arange(0, cols, mx::uint32), {1, cols});
    Array h = mx::bitwise_xor(
        mx::multiply(r + Array(seed, mx::uint32), Array(0x9e3779b1u, mx::uint32)),
        mx::multiply(c + Array(seed ^ 0x85ebca6bu, mx::uint32), Array(0x27d4eb2du, mx::uint32)));
    h = mx::bitwise_xor(h, mx::right_shift(h, Array(15u, mx::uint32)));
    h = mx::multiply(h, Array(0x85ebca6bu, mx::uint32));
    h = mx::bitwise_xor(h, mx::right_shift(h, Array(13u, mx::uint32)));
    h = mx::multiply(h, Array(0xc2b2ae35u, mx::uint32));
    h = mx::bitwise_xor(h, mx::right_shift(h, Array(16u, mx::uint32)));
    return mx::contiguous(mx::reshape(h, shape));
}

Array make_entropy_e8m0(const mx::Shape& shape, uint32_t seed) {
    Array h = make_entropy_u32(shape, seed);
    Array offset = mx::bitwise_and(h, Array(7u, mx::uint32));
    return mx::contiguous(mx::astype(Array(120u, mx::uint32) + offset, mx::uint8));
}

Array make_entropy_bf16(const mx::Shape& shape, uint32_t seed, float scale) {
    Array h = make_entropy_u32(shape, seed);
    Array u = mx::astype(mx::bitwise_and(h, Array(0xFFFFu, mx::uint32)), mx::float32);
    Array centered = (u * Array(2.0f / 65535.0f) - Array(1.0f)) * Array(scale);
    return mx::contiguous(mx::astype(centered, mx::bfloat16));
}

Array make_route_ids(int rows, int topk, int num_experts, std::mt19937& rng) {
    std::vector<uint32_t> ids(static_cast<size_t>(rows) * static_cast<size_t>(topk));
    std::uniform_int_distribution<int> hot(0, std::min(num_experts - 1, 63));
    std::uniform_int_distribution<int> wide(0, num_experts - 1);
    for (int r = 0; r < rows; ++r) {
        std::vector<uint32_t> picked;
        picked.reserve(static_cast<size_t>(topk));
        while (static_cast<int>(picked.size()) < topk) {
            const uint32_t e = static_cast<uint32_t>(
                (static_cast<int>(picked.size()) < topk / 2) ? hot(rng) : wide(rng));
            if (std::find(picked.begin(), picked.end(), e) == picked.end()) {
                picked.push_back(e);
            }
        }
        for (int k = 0; k < topk; ++k) {
            ids[static_cast<size_t>(r) * static_cast<size_t>(topk) + static_cast<size_t>(k)] =
                picked[static_cast<size_t>(k)];
        }
    }
    return Array(ids.data(), {rows, topk}, mx::uint32);
}

Array make_route_weights(int rows, int topk, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(0.05f, 1.0f);
    std::vector<float> w(static_cast<size_t>(rows) * static_cast<size_t>(topk));
    for (int r = 0; r < rows; ++r) {
        float sum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            const float v = dist(rng);
            w[static_cast<size_t>(r) * static_cast<size_t>(topk) + static_cast<size_t>(k)] = v;
            sum += v;
        }
        for (int k = 0; k < topk; ++k) {
            float& cell =
                w[static_cast<size_t>(r) * static_cast<size_t>(topk) + static_cast<size_t>(k)];
            cell = (cell / sum) * 3.16f;
        }
    }
    return Array(w.data(), {rows, topk}, mx::float32);
}

struct ErrorStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double max_rel = 0.0;
    size_t total = 0;
    size_t ulp0 = 0;
    size_t ulp1 = 0;
    size_t ulp2 = 0;
    size_t ulp_gt2 = 0;
    uint32_t max_ulp = 0;
    size_t nonfinite = 0;
};

uint32_t bf16_ordered(uint16_t bits) {
    return (bits & 0x8000u) ? (0x8000u - (bits & 0x7FFFu)) : (bits + 0x8000u);
}

ErrorStats compare_bf16(const Array& a_in, const Array& b_in) {
    Array a = mx::contiguous(a_in);
    Array b = mx::contiguous(b_in);
    mx::eval({a, b});
    require(a.shape() == b.shape() && a.dtype() == mx::bfloat16 && b.dtype() == mx::bfloat16,
            "compare_bf16 requires matching BF16 shapes");

    const auto* pa = reinterpret_cast<const uint16_t*>(a.data<mx::bfloat16_t>());
    const auto* pb = reinterpret_cast<const uint16_t*>(b.data<mx::bfloat16_t>());
    ErrorStats st;
    st.total = a.size();
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    double ref_max_abs = 0.0;
    for (size_t i = 0; i < st.total; ++i) {
        const float fa = std::bit_cast<float>(static_cast<uint32_t>(pa[i]) << 16);
        const float fb = std::bit_cast<float>(static_cast<uint32_t>(pb[i]) << 16);
        if (!std::isfinite(fa) || !std::isfinite(fb)) {
            ++st.nonfinite;
            continue;
        }
        const double d = std::fabs(static_cast<double>(fa) - static_cast<double>(fb));
        st.max_abs = std::max(st.max_abs, d);
        ref_max_abs = std::max(ref_max_abs, std::fabs(static_cast<double>(fb)));
        diff_sq += d * d;
        ref_sq += static_cast<double>(fb) * static_cast<double>(fb);

        const uint32_t oa = bf16_ordered(pa[i]);
        const uint32_t ob = bf16_ordered(pb[i]);
        const uint32_t ulp = oa > ob ? (oa - ob) : (ob - oa);
        st.max_ulp = std::max(st.max_ulp, ulp);
        if (ulp == 0u) ++st.ulp0;
        else if (ulp == 1u) ++st.ulp1;
        else if (ulp == 2u) ++st.ulp2;
        else ++st.ulp_gt2;
    }
    st.rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    st.max_rel = (ref_max_abs > 0.0) ? (st.max_abs / ref_max_abs) : st.max_abs;
    return st;
}

void require_exact_bits(const Array& a_in, const Array& b_in, const std::string& label) {
    Array a = mx::contiguous(a_in);
    Array b = mx::contiguous(b_in);
    mx::eval({a, b});
    require(a.shape() == b.shape() && a.dtype() == b.dtype(), label + " metadata mismatch");
    if (std::memcmp(a.data<char>(), b.data<char>(), a.nbytes()) != 0) {
        if (a.dtype() == mx::bfloat16) {
            const auto st = compare_bf16(a, b);
            std::fprintf(stderr, "FAIL [%s]: bit mismatch max_ulp=%u max_abs=%g rel_l2=%g\n",
                         label.c_str(), st.max_ulp, st.max_abs, st.rel_l2);
        } else {
            std::fprintf(stderr, "FAIL [%s]: bit mismatch\n", label.c_str());
        }
        std::exit(1);
    }
}

vf::TrellisLinearEntry make_trellis_t3_bank(
    int num_experts, int n, int k, int rot_in, bool shared_isign, bool grouped_words, uint32_t seed) {
    constexpr auto code = vf::TrellisCode::T3;
    const int words_per_tile = static_cast<int>(code);
    const int tiles_n = n / 16;
    const int tiles_k = k / 16;
    const int words_per_expert = tiles_n * tiles_k * words_per_tile;

    Array words = make_entropy_u32({num_experts, words_per_expert}, seed);
    Array r_raw = make_entropy_u32({num_experts, n}, seed + 1u);
    Array r_u = mx::astype(mx::bitwise_and(r_raw, Array(0xFFFFu, mx::uint32)), mx::float32);
    Array rscale = mx::contiguous(Array(0.0005f) + r_u * Array(0.0015f / 65535.0f));

    const mx::Shape isign_shape = shared_isign ? mx::Shape{k / 32} : mx::Shape{num_experts, k / 32};
    Array isign = make_entropy_u32(isign_shape, seed + 2u);
    Array osign = make_entropy_u32({num_experts, n / 32}, seed + 3u);
    mx::eval({words, rscale, isign, osign});

    return vf::TrellisLinearEntry{
        code, n, k, rot_in,
        std::move(words), std::move(rscale), std::move(isign), std::move(osign),
        mx::zeros({0}, mx::uint32), grouped_words};
}

Array trellis_prefill_ref(
    const TrellisMoe2MatBank& bank,
    const Array& z_lat,
    const Array& route_ids,
    const Array& route_weights,
    float clamp_scale) {
    const int rows = z_lat.shape(0);
    const int topk = route_ids.shape(1);
    const int total_routes = rows * topk;
    Array x_in = mx::contiguous(
        z_lat.dtype() == mx::bfloat16 ? z_lat : mx::astype(z_lat, mx::bfloat16));
    Array flat_ids = mx::contiguous(mx::reshape(
        route_ids.dtype() == mx::uint32 ? route_ids : mx::astype(route_ids, mx::uint32), {-1}));
    Array rw_f32 = mx::contiguous(
        route_weights.dtype() == mx::float32 ? route_weights : mx::astype(route_weights, mx::float32));
    Array flat_weights = mx::contiguous(mx::reshape(rw_f32, {-1}));

    auto routed = vf::trellis_moe::sort_and_bucket_tiles(
        flat_ids, bank.num_experts, total_routes > 256, true);
    const vf::trellis_moe::Routes routes{
        std::move(routed.sorted_experts), std::move(routed.order), std::move(flat_weights), topk};
    const auto xh_w1 = bank.shared_w1_isign
        ? vf::trellis_moe::rotate_shared_prefill(bank.w1, x_in)
        : vf::trellis_moe::rotate(bank.w1, x_in, routes, false, true, bank.w1.k / 32, 0.0f);
    const Array h1 = vf::trellis_moe::prefill_tiles_nax(
        bank.w1, xh_w1, routes, routed.tiles, bank.shared_w1_isign, false);
    const auto xh_w2 = vf_nemochonk_trellis_rotate_clamped_relu2_256(
        h1, bank.w2.isign, routes.experts, bank.w2.k / 32, clamp_scale);
    const Array y_routes = vf::trellis_moe::prefill_tiles_nax(
        bank.w2, xh_w2, routes, routed.tiles, false, true);
    return vf_nemochonk_moe_weighted_reduce(
        mx::reshape(y_routes, {rows, topk, bank.w2.n}), rw_f32, true);
}

Array stock_mxfp4_prefill_ref(
    const Array& z_lat,
    const Array& w1, const Array& s1,
    const Array& w2, const Array& s2,
    const Array& route_ids,
    const Array& route_weights,
    float clamp_scale,
    const Array* routed_norm_w = nullptr,
    float norm_eps = kDefaultNormEps) {
    const int rows = z_lat.shape(0);
    const int k_lat = z_lat.shape(1);
    const int topk = route_ids.shape(1);
    const int n_hid = w1.shape(1);
    const int n_routes = rows * topk;
    Array z_bf16 = mx::contiguous(
        z_lat.dtype() == mx::bfloat16 ? z_lat : mx::astype(z_lat, mx::bfloat16));
    Array ids_u32 = mx::contiguous(
        route_ids.dtype() == mx::uint32 ? route_ids : mx::astype(route_ids, mx::uint32));
    Array rw_f32 = mx::contiguous(
        route_weights.dtype() == mx::float32 ? route_weights : mx::astype(route_weights, mx::float32));

    auto maps = vf::glm_prefill_moe::stock_route_maps(ids_u32);
    Array x_sorted = mx::reshape(mx::take(z_bf16, maps.row_map, 0), {n_routes, 1, k_lat});
    Array h1_sorted = mx::squeeze(
        mx::gather_qmm(
            x_sorted, w1, s1, std::nullopt, std::nullopt, maps.sorted_ids,
            true, 32, 4, "mxfp4", std::nullopt, true),
        1);
    Array act_sorted = mx::reshape(
        vf_nemochonk_clamped_relu2_metal(h1_sorted, clamp_scale, mx::bfloat16),
        {n_routes, 1, n_hid});
    Array y_sorted = mx::squeeze(
        mx::gather_qmm(
            act_sorted, w2, s2, std::nullopt, std::nullopt, maps.sorted_ids,
            true, 32, 4, "mxfp4", std::nullopt, true),
        1);
    Array y_unsorted = mx::reshape(mx::take(y_sorted, maps.inverse, 0), {rows, topk, k_lat});
    if (routed_norm_w != nullptr) {
        return vf_nemochonk_moe_weighted_reduce_norm(
            y_unsorted, rw_f32, *routed_norm_w, norm_eps, false);
    }
    return vf_nemochonk_moe_weighted_reduce(y_unsorted, rw_f32, false);
}

Array stock_affine_prefill_ref(
    const Array& z_lat,
    const Array& w1, const Array& s1, const Array& b1,
    const Array& w2, const Array& s2, const Array& b2,
    const Array& route_ids,
    const Array& route_weights,
    int bits,
    int group_size,
    float clamp_scale,
    const vf::oqh::Mask* w1_mask = nullptr,
    const vf::oqh::Mask* w2_mask = nullptr,
    const Array* routed_norm_w = nullptr,
    float norm_eps = kDefaultNormEps) {
    const int rows = z_lat.shape(0);
    const int k_lat = z_lat.shape(1);
    const int topk = route_ids.shape(1);
    const int n_hid = w1.shape(1);
    const int n_routes = rows * topk;
    Array z_bf16 = mx::contiguous(
        z_lat.dtype() == mx::bfloat16 ? z_lat : mx::astype(z_lat, mx::bfloat16));
    Array ids_u32 = mx::contiguous(
        route_ids.dtype() == mx::uint32 ? route_ids : mx::astype(route_ids, mx::uint32));
    Array rw_f32 = mx::contiguous(
        route_weights.dtype() == mx::float32 ? route_weights : mx::astype(route_weights, mx::float32));

    Array z_in = (w1_mask != nullptr) ? vf::oqh::fwht(z_bf16, *w1_mask) : z_bf16;
    auto maps = vf::glm_prefill_moe::stock_route_maps(ids_u32);
    Array x_sorted = mx::reshape(mx::take(z_in, maps.row_map, 0), {n_routes, 1, k_lat});
    Array h1_sorted = mx::squeeze(
        mx::gather_qmm(
            x_sorted, w1, s1, b1, std::nullopt, maps.sorted_ids,
            true, group_size, bits, "affine", std::nullopt, true),
        1);
    Array act_2d = vf_nemochonk_clamped_relu2_metal(h1_sorted, clamp_scale, mx::bfloat16);
    if (w2_mask != nullptr) {
        act_2d = vf::oqh::fwht(act_2d, *w2_mask);
    }
    Array act_sorted = mx::reshape(act_2d, {n_routes, 1, n_hid});
    Array y_sorted = mx::squeeze(
        mx::gather_qmm(
            act_sorted, w2, s2, b2, std::nullopt, maps.sorted_ids,
            true, group_size, bits, "affine", std::nullopt, true),
        1);
    Array y_unsorted = mx::reshape(mx::take(y_sorted, maps.inverse, 0), {rows, topk, k_lat});
    if (routed_norm_w != nullptr) {
        return vf_nemochonk_moe_weighted_reduce_norm(
            y_unsorted, rw_f32, *routed_norm_w, norm_eps, false);
    }
    return vf_nemochonk_moe_weighted_reduce(y_unsorted, rw_f32, false);
}

void set_nax_env(bool enabled) {
    setenv("VESPERFORGE_NEMOCHONK_PREFILL_MOE_NAX", enabled ? "1" : "0", 1);
}

void test_weighted_reduce_inv_parity() {
    std::mt19937 rng(7001);
    const int dim = 768;
    const int num_experts = 512;

    // Empty batch guard.
    {
        Array y0 = mx::zeros({0, dim}, mx::bfloat16);
        Array inv0 = mx::zeros({0}, mx::uint32);
        Array rw0 = mx::zeros({0, 10}, mx::float32);
        Array out0 = vf_nemochonk_moe_weighted_reduce_inv(y0, inv0, rw0, 0, 10);
        require(out0.shape() == mx::Shape({0, dim}) && out0.dtype() == mx::bfloat16,
                "weighted_reduce_inv empty batch");
    }

    for (int topk : {10, 16}) {
        for (int rows : {1, 32, 256}) {
            Array ids = make_route_ids(rows, topk, num_experts, rng);
            Array rw = make_route_weights(rows, topk, rng);
            auto maps = vf::glm_prefill_moe::counting_route_maps_weighted(ids, rw, num_experts);
            require(maps.has_value(), "counting_route_maps_weighted must succeed for E=512");
            Array y_sorted = make_entropy_bf16({rows * topk, dim}, 7100u + static_cast<uint32_t>(rows + topk), 0.75f);

            Array got = vf_nemochonk_moe_weighted_reduce_inv(y_sorted, maps->inverse, rw, rows, topk);
            Array y_unsorted = mx::reshape(mx::take(y_sorted, maps->inverse, 0), {rows, topk, dim});
            Array ref = vf_nemochonk_moe_weighted_reduce(y_unsorted, rw, false);
            require_exact_bits(got, ref,
                               "weighted_reduce_inv_R" + std::to_string(rows) + "_K" + std::to_string(topk));

            Array nw = make_entropy_bf16({dim}, 7150u + static_cast<uint32_t>(rows + topk), 1.1f);
            Array got_norm = vf_nemochonk_moe_weighted_reduce_inv_norm(
                y_sorted, maps->inverse, rw, nw, kDefaultNormEps, rows, topk);
            Array ref_norm = vf_nemochonk_moe_weighted_reduce_norm(
                y_unsorted, rw, nw, kDefaultNormEps, false);
            require_exact_bits(got_norm, ref_norm,
                               "weighted_reduce_inv_norm_R" + std::to_string(rows) + "_K" + std::to_string(topk));

            if (rows <= 32) {
                mx::eval({y_sorted, maps->inverse, rw, nw, got, got_norm});
                mx::set_default_device(mx::Device::cpu);
                Array cpu_inv = vf_nemochonk_moe_weighted_reduce_inv(
                    y_sorted, maps->inverse, rw, rows, topk);
                Array cpu_inv_norm = vf_nemochonk_moe_weighted_reduce_inv_norm(
                    y_sorted, maps->inverse, rw, nw, kDefaultNormEps, rows, topk);
                Array cpu_ref_norm = nemochonk_rms_norm_bf16(cpu_inv, nw, kDefaultNormEps);
                mx::eval({cpu_inv, cpu_inv_norm, cpu_ref_norm});
                mx::set_default_device(mx::Device::gpu);
                require_exact_bits(cpu_inv, got,
                                   "weighted_reduce_inv_cpu_vs_gpu_R" + std::to_string(rows) +
                                       "_K" + std::to_string(topk));
                require_exact_bits(cpu_inv_norm, cpu_ref_norm,
                                   "weighted_reduce_inv_norm_cpu_0ulp_R" + std::to_string(rows) +
                                       "_K" + std::to_string(topk));
                const auto st_norm = compare_bf16(cpu_inv_norm, got_norm);
                require(st_norm.nonfinite == 0 && st_norm.max_ulp <= 1u && st_norm.rel_l2 <= 1e-4,
                        "weighted_reduce_inv_norm cpu vs gpu parity");
            }
        }
    }

    // NaN propagation guard.
    {
        const int rows = 2;
        const int topk = 4;
        std::vector<float> y_host(static_cast<size_t>(rows * topk * dim), 1.0f);
        y_host[static_cast<size_t>(3 * dim + 17)] = std::numeric_limits<float>::quiet_NaN();
        Array y_sorted = mx::astype(Array(y_host.data(), {rows * topk, dim}, mx::float32), mx::bfloat16);
        const std::array<uint32_t, 8> inv_host = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
        Array inv(inv_host.data(), {rows * topk}, mx::uint32);
        Array rw = mx::ones({rows, topk}, mx::float32);
        Array out = mx::astype(
            vf_nemochonk_moe_weighted_reduce_inv(y_sorted, inv, rw, rows, topk), mx::float32);
        mx::eval(out);
        const float* op = out.data<float>();
        require(std::isnan(op[17]), "weighted_reduce_inv must propagate NaN");
        require(std::isfinite(op[0]) && std::isfinite(op[dim + 17]),
                "weighted_reduce_inv NaN must remain isolated to affected lane");
    }

    release_cache();
    std::puts("PASS [weighted_reduce_inv_parity]: rows in {0,1,32,256}, topk in {10,16} 0-ULP + NaN guard");
}

void test_mxfp4_prefill_parity() {
    std::mt19937 rng(7002);
    const int E = 512;
    const int K_lat = 768;
    const int N_hid = 4096;

    Array w1 = make_entropy_u32({E, N_hid, K_lat / 8}, 8101u);
    Array s1 = make_entropy_e8m0({E, N_hid, K_lat / 32}, 8102u);
    Array w2 = make_entropy_u32({E, K_lat, N_hid / 8}, 8103u);
    Array s2 = make_entropy_e8m0({E, K_lat, N_hid / 32}, 8104u);
    mx::eval({w1, s1, w2, s2});

    // Empty batch, rows < 32, exact_lanes=true, and env toggle = 0 must match SIMT 0-ULP.
    {
        Array z0 = mx::zeros({0, K_lat}, mx::bfloat16);
        Array i0 = mx::zeros({0, 10}, mx::uint32);
        Array w0 = mx::zeros({0, 10}, mx::float32);
        Array o0 = nemochonk_prefill_moe_mxfp4(z0, w1, s1, w2, s2, i0, w0, 16.0f, false);
        require(o0.shape() == mx::Shape({0, K_lat}), "mxfp4 empty shape");

        Array z16 = make_entropy_bf16({16, K_lat}, 8110u, 0.35f);
        Array i16 = make_route_ids(16, 10, E, rng);
        Array w16 = make_route_weights(16, 10, rng);
        set_nax_env(true);
        Array got16 = nemochonk_prefill_moe_mxfp4(z16, w1, s1, w2, s2, i16, w16, 16.0f, false);
        Array ref16 = nemochonk_moe_mxfp4(z16, w1, s1, w2, s2, i16, w16, 16.0f);
        require_exact_bits(got16, ref16, "mxfp4_below_threshold_R16");

        Array z32 = make_entropy_bf16({32, K_lat}, 8111u, 0.35f);
        Array i32 = make_route_ids(32, 10, E, rng);
        Array w32 = make_route_weights(32, 10, rng);
        Array exact32 = nemochonk_prefill_moe_mxfp4(z32, w1, s1, w2, s2, i32, w32, 16.0f, true);
        Array ref32 = nemochonk_moe_mxfp4(z32, w1, s1, w2, s2, i32, w32, 16.0f);
        require_exact_bits(exact32, ref32, "mxfp4_exact_lanes_R32");

        set_nax_env(false);
        Array off32 = nemochonk_prefill_moe_mxfp4(z32, w1, s1, w2, s2, i32, w32, 16.0f, false);
        require_exact_bits(off32, ref32, "mxfp4_env_off_R32");
        set_nax_env(true);
    }

    for (int topk : {10, 16}) {
        for (int rows : {32, 256, 1024, 2048}) {
            if (topk == 16 && rows == 2048) continue;
            Array z = make_entropy_bf16({rows, K_lat}, 8120u + static_cast<uint32_t>(rows + topk), 0.35f);
            Array ids = make_route_ids(rows, topk, E, rng);
            Array rw = make_route_weights(rows, topk, rng);

            Array got = nemochonk_prefill_moe_mxfp4(z, w1, s1, w2, s2, ids, rw, 16.0f, false);
            Array got2 = nemochonk_prefill_moe_mxfp4(z, w1, s1, w2, s2, ids, rw, 16.0f, false);
            require_exact_bits(got, got2, "mxfp4_determinism_R" + std::to_string(rows));

            Array stock_ref = stock_mxfp4_prefill_ref(z, w1, s1, w2, s2, ids, rw, 16.0f);
            require_exact_bits(got, stock_ref,
                               "mxfp4_vs_stock_0ulp_R" + std::to_string(rows) + "_K" + std::to_string(topk));

            if (rows == 32 || rows == 256) {
                Array nw = make_entropy_bf16({K_lat}, 8140u + static_cast<uint32_t>(rows + topk), 1.1f);
                Array got_norm = nemochonk_prefill_moe_mxfp4(
                    z, w1, s1, w2, s2, ids, rw, 16.0f, false, &nw, kDefaultNormEps);
                Array stock_norm = stock_mxfp4_prefill_ref(
                    z, w1, s1, w2, s2, ids, rw, 16.0f, &nw, kDefaultNormEps);
                require_exact_bits(got_norm, stock_norm,
                                   "mxfp4_norm_vs_stock_0ulp_R" + std::to_string(rows) +
                                       "_K" + std::to_string(topk));
            }

            Array ref = nemochonk_moe_mxfp4(z, w1, s1, w2, s2, ids, rw, 16.0f);
            const auto st = compare_bf16(got, ref);
            require(st.nonfinite == 0, "mxfp4 prefill nonfinite output");
            require(st.rel_l2 <= 2e-2 && st.max_rel <= 5e-2,
                    "mxfp4 prefill parity exceeded tolerance at R=" + std::to_string(rows));
            std::printf("  MXFP4 R=%4d K=%2d: max_abs=%.4e rel_L2=%.4e max_rel=%.4e ulp(0/1/2/>2)=%zu/%zu/%zu/%zu max_ulp=%u\n",
                        rows, topk, st.max_abs, st.rel_l2, st.max_rel,
                        st.ulp0, st.ulp1, st.ulp2, st.ulp_gt2, st.max_ulp);
        }
    }

    // NaN propagation guard on prefill path.
    {
        const int rows = 32;
        Array z = make_entropy_bf16({rows, K_lat}, 8199u, 0.35f);
        Array z_f32 = mx::contiguous(mx::astype(z, mx::float32));
        mx::eval(z_f32);
        std::vector<float> buf(z_f32.data<float>(), z_f32.data<float>() + z_f32.size());
        buf[5] = std::numeric_limits<float>::quiet_NaN();
        Array z_nan = mx::astype(Array(buf.data(), {rows, K_lat}, mx::float32), mx::bfloat16);
        Array ids = make_route_ids(rows, 10, E, rng);
        Array rw = make_route_weights(rows, 10, rng);
        Array out = mx::astype(
            nemochonk_prefill_moe_mxfp4(z_nan, w1, s1, w2, s2, ids, rw, 16.0f, false), mx::float32);
        mx::eval(out);
        bool row0_has_nan = false;
        const float* op = out.data<float>();
        for (int c = 0; c < K_lat; ++c) {
            if (std::isnan(op[c])) {
                row0_has_nan = true;
                break;
            }
        }
        require(row0_has_nan, "mxfp4 prefill must propagate NaN in row 0");
    }

    release_cache();
    std::puts("PASS [mxfp4_prefill_parity]: E=512 N=4096 K=768 M in {32,256,1024,2048} topk in {10,16}");
}

void test_affine_prefill_parity() {
    std::mt19937 rng(7003);
    const int E = 512;
    const int K_lat = 768;
    const int N_hid = 4096;
    const int bits = 3;

    for (int gs : {128, 64}) {
        Array w1 = make_entropy_u32({E, N_hid, (K_lat * bits) / 32}, 8201u + static_cast<uint32_t>(gs));
        Array s1 = make_entropy_bf16({E, N_hid, K_lat / gs}, 8202u + static_cast<uint32_t>(gs), 0.04f);
        Array b1 = make_entropy_bf16({E, N_hid, K_lat / gs}, 8203u + static_cast<uint32_t>(gs), 0.04f);
        Array w2 = make_entropy_u32({E, K_lat, (N_hid * bits) / 32}, 8204u + static_cast<uint32_t>(gs));
        Array s2 = make_entropy_bf16({E, K_lat, N_hid / gs}, 8205u + static_cast<uint32_t>(gs), 0.04f);
        Array b2 = make_entropy_bf16({E, K_lat, N_hid / gs}, 8206u + static_cast<uint32_t>(gs), 0.04f);
        mx::eval({w1, s1, b1, w2, s2, b2});

        // Toggle and exact_lanes guard check.
        {
            Array z32 = make_entropy_bf16({32, K_lat}, 8210u, 0.35f);
            Array i32 = make_route_ids(32, 10, E, rng);
            Array w32 = make_route_weights(32, 10, rng);
            set_nax_env(false);
            Array off32 = nemochonk_prefill_moe_affine(
                z32, w1, s1, b1, w2, s2, b2, i32, w32, bits, gs, 16.0f, false);
            Array ref32 = nemochonk_moe_affine(
                z32, w1, s1, b1, w2, s2, b2, i32, w32, bits, gs, 16.0f);
            require_exact_bits(off32, ref32, "affine_env_off_gs" + std::to_string(gs));
            set_nax_env(true);
            Array exact32 = nemochonk_prefill_moe_affine(
                z32, w1, s1, b1, w2, s2, b2, i32, w32, bits, gs, 16.0f, true);
            require_exact_bits(exact32, ref32, "affine_exact_lanes_gs" + std::to_string(gs));
        }

        for (int topk : {10, 16}) {
            for (int rows : {32, 256, 1024}) {
                if (topk == 16 && rows == 1024 && gs == 64) continue;
                Array z = make_entropy_bf16({rows, K_lat}, 8220u + static_cast<uint32_t>(rows + gs + topk), 0.35f);
                Array ids = make_route_ids(rows, topk, E, rng);
                Array rw = make_route_weights(rows, topk, rng);

                Array got = nemochonk_prefill_moe_affine(
                    z, w1, s1, b1, w2, s2, b2, ids, rw, bits, gs, 16.0f, false);
                Array got2 = nemochonk_prefill_moe_affine(
                    z, w1, s1, b1, w2, s2, b2, ids, rw, bits, gs, 16.0f, false);
                require_exact_bits(got, got2, "affine_determinism_gs" + std::to_string(gs));

                Array stock_ref = stock_affine_prefill_ref(
                    z, w1, s1, b1, w2, s2, b2, ids, rw, bits, gs, 16.0f);
                require_exact_bits(got, stock_ref,
                                   "affine_vs_stock_0ulp_gs" + std::to_string(gs) +
                                       "_R" + std::to_string(rows) + "_K" + std::to_string(topk));

                if (rows == 32 || rows == 256) {
                    Array nw = make_entropy_bf16({K_lat}, 8240u + static_cast<uint32_t>(rows + gs + topk), 1.1f);
                    Array got_norm = nemochonk_prefill_moe_affine(
                        z, w1, s1, b1, w2, s2, b2, ids, rw, bits, gs, 16.0f, false,
                        nullptr, nullptr, &nw, kDefaultNormEps);
                    Array stock_norm = stock_affine_prefill_ref(
                        z, w1, s1, b1, w2, s2, b2, ids, rw, bits, gs, 16.0f,
                        nullptr, nullptr, &nw, kDefaultNormEps);
                    require_exact_bits(got_norm, stock_norm,
                                       "affine_norm_vs_stock_0ulp_gs" + std::to_string(gs) +
                                           "_R" + std::to_string(rows) + "_K" + std::to_string(topk));
                }

                Array ref = nemochonk_moe_affine(
                    z, w1, s1, b1, w2, s2, b2, ids, rw, bits, gs, 16.0f);
                const auto st = compare_bf16(got, ref);
                require(st.nonfinite == 0, "affine prefill nonfinite output");
                require(st.max_rel <= 2e-2 && st.rel_l2 <= 2e-2,
                        "affine prefill parity exceeded 2e-2 at gs=" + std::to_string(gs) +
                            " R=" + std::to_string(rows));
                std::printf("  Affine gs=%3d R=%4d K=%2d: max_abs=%.4e rel_L2=%.4e max_rel=%.4e max_ulp=%u\n",
                            gs, rows, topk, st.max_abs, st.rel_l2, st.max_rel, st.max_ulp);
            }
        }

        // AffineRotated parity check (with Hadamard masks).
        if (gs == 128) {
            Array m1_bits = make_entropy_u32({K_lat / 32}, 8291u);
            Array m2_bits = make_entropy_u32({N_hid / 32}, 8292u);
            mx::eval({m1_bits, m2_bits});
            std::vector<uint32_t> m1_words(
                m1_bits.data<uint32_t>(), m1_bits.data<uint32_t>() + m1_bits.size());
            std::vector<uint32_t> m2_words(
                m2_bits.data<uint32_t>(), m2_bits.data<uint32_t>() + m2_bits.size());
            vf::oqh::Mask mask1{m1_bits, 256, K_lat, std::move(m1_words)};
            vf::oqh::Mask mask2{m2_bits, 256, N_hid, std::move(m2_words)};

            Array z = make_entropy_bf16({64, K_lat}, 8293u, 0.35f);
            Array ids = make_route_ids(64, 10, E, rng);
            Array rw = make_route_weights(64, 10, rng);

            set_nax_env(true);
            Array got = nemochonk_prefill_moe_affine(
                z, w1, s1, b1, w2, s2, b2, ids, rw, bits, gs, 16.0f, false, &mask1, &mask2);
            Array stock_rot = stock_affine_prefill_ref(
                z, w1, s1, b1, w2, s2, b2, ids, rw, bits, gs, 16.0f, &mask1, &mask2);
            require_exact_bits(got, stock_rot, "affine_rotated_vs_stock_0ulp");

            Array nw_rot = make_entropy_bf16({K_lat}, 8295u, 1.1f);
            Array got_rot_norm = nemochonk_prefill_moe_affine(
                z, w1, s1, b1, w2, s2, b2, ids, rw, bits, gs, 16.0f, false,
                &mask1, &mask2, &nw_rot, kDefaultNormEps);
            Array stock_rot_norm = stock_affine_prefill_ref(
                z, w1, s1, b1, w2, s2, b2, ids, rw, bits, gs, 16.0f,
                &mask1, &mask2, &nw_rot, kDefaultNormEps);
            require_exact_bits(got_rot_norm, stock_rot_norm, "affine_rotated_norm_vs_stock_0ulp");

            set_nax_env(false);
            Array ref = nemochonk_prefill_moe_affine(
                z, w1, s1, b1, w2, s2, b2, ids, rw, bits, gs, 16.0f, false, &mask1, &mask2);
            set_nax_env(true);

            const auto st = compare_bf16(got, ref);
            require(st.nonfinite == 0 && st.max_rel <= 2e-2 && st.rel_l2 <= 2e-2,
                    "affine_rotated prefill parity exceeded 2e-2");
            std::printf("  AffineRotated gs=128 R=64 K=10: max_abs=%.4e rel_L2=%.4e max_rel=%.4e max_ulp=%u\n",
                        st.max_abs, st.rel_l2, st.max_rel, st.max_ulp);
        }

        release_cache();
    }

    std::puts("PASS [affine_prefill_parity]: 3-bit gs in {128,64} + AffineRotated max_rel <= 2e-2");
}

void test_trellis_prefill_parity() {
    std::mt19937 rng(7004);
    const int E = 512;
    const int K_lat = 768;
    const int N_hid = 4096;

    // Verify sub-chunk calculation for the 336 MiB BF16 h1 cap.
    require(trellis_prefill_sub_rows(1024, 10, N_hid) == 1024, "M=1024 topk=10 fits in 336 MiB");
    require(trellis_prefill_sub_rows(2048, 10, N_hid) == 2048, "M=2048 topk=10 fits in 336 MiB");
    require(trellis_prefill_sub_rows(2048, 16, N_hid) == 2048, "M=2048 topk=16 fits in 336 MiB");
    require(trellis_prefill_sub_rows(4096, 16, 2048) == 4096, "M=4096 topk=16 N=2048 fits in 336 MiB");
    require(trellis_prefill_sub_rows(4096, 16, N_hid) == 2688, "M=4096 topk=16 N=4096 sub-chunks to 2688");
    require(trellis_prefill_sub_rows(2048, 10, N_hid, 96ull << 20) == 1228,
            "explicit 96 MiB cap sub-chunks M=2048 topk=10 to 1228");

    for (bool grouped : {true, false}) {
        TrellisMoe2MatBank bank{
            make_trellis_t3_bank(E, N_hid, K_lat, 256, true, grouped, grouped ? 8301u : 8351u),
            make_trellis_t3_bank(E, K_lat, N_hid, 256, false, grouped, grouped ? 8311u : 8361u),
            E,
            true,
        };

        // Empty batch and exact_lanes=true guard.
        {
            Array z0 = mx::zeros({0, K_lat}, mx::bfloat16);
            Array i0 = mx::zeros({0, 10}, mx::uint32);
            Array w0 = mx::zeros({0, 10}, mx::float32);
            Array o0 = nemochonk_prefill_moe_trellis(bank, z0, i0, w0, 16.0f, false);
            require(o0.shape() == mx::Shape({0, K_lat}), "trellis empty shape");

            Array z32 = make_entropy_bf16({32, K_lat}, 8320u, 0.35f);
            Array i32 = make_route_ids(32, 10, E, rng);
            Array w32 = make_route_weights(32, 10, rng);
            Array exact32 = nemochonk_prefill_moe_trellis(bank, z32, i32, w32, 16.0f, true);
            Array ref32 = nemochonk_moe_trellis(bank, z32, i32, w32, 16.0f);
            require_exact_bits(exact32, ref32, "trellis_exact_lanes_R32");
        }

        const std::vector<std::pair<int, int>> cases = grouped
            ? std::vector<std::pair<int, int>>{{32, 10}, {256, 10}, {1024, 10}, {1024, 16}, {2048, 10}}
            : std::vector<std::pair<int, int>>{{32, 10}, {256, 10}};

        for (const auto& [rows, topk] : cases) {
            Array z = make_entropy_bf16({rows, K_lat}, 8330u + static_cast<uint32_t>(rows + topk), 0.35f);
            Array ids = make_route_ids(rows, topk, E, rng);
            Array rw = make_route_weights(rows, topk, rng);

            Array got = nemochonk_prefill_moe_trellis(bank, z, ids, rw, 16.0f, false);
            Array ref = trellis_prefill_ref(bank, z, ids, rw, 16.0f);
            require_exact_bits(
                got, ref,
                "trellis_0ulp_R" + std::to_string(rows) + "_K" + std::to_string(topk));
            if (grouped && rows == 32 && topk == 10) {
                Array flat_ids = mx::contiguous(mx::reshape(ids, {-1}));
                Array flat_w = mx::contiguous(mx::reshape(rw, {-1}));
                auto [sorted_experts, order] = vf::trellis_moe::sort_routes(flat_ids, bank.num_experts);
                const vf::trellis_moe::Routes routes{
                    std::move(sorted_experts), std::move(order), std::move(flat_w), topk};
                const auto tiles = vf::glm_prefill_moe::scan_tiles(
                    routes.experts, bank.num_experts, {0, 32, 64, 0, 0}, mx::Device::gpu);
                const auto xh_w1 = vf::trellis_moe::rotate_shared_prefill(bank.w1, z);
                const Array h1_f32 = vf::trellis_moe::prefill_tiles_exact(
                    bank.w1, xh_w1, routes, tiles, true, false, false);
                const Array h1_bf16 = vf::trellis_moe::prefill_tiles_exact(
                    bank.w1, xh_w1, routes, tiles, true, false, true);
                require(h1_bf16.dtype() == mx::bfloat16, "prefill_tiles_exact out_bf16 dtype");
                require_exact_bits(h1_bf16, mx::astype(h1_f32, mx::bfloat16),
                                   "prefill_tiles_exact_out_bf16_0ulp");
                if (mx::metal::is_nax_available()) {
                    auto routed = vf::trellis_moe::sort_and_bucket_tiles(
                        flat_ids, bank.num_experts, false, true);
                    const vf::trellis_moe::Routes nax_routes{
                        std::move(routed.sorted_experts), std::move(routed.order),
                        mx::contiguous(mx::reshape(rw, {-1})), topk};
                    const Array nax_f32 = vf::trellis_moe::prefill_tiles_nax(
                        bank.w1, xh_w1, nax_routes, routed.tiles, true, false, false);
                    const Array nax_bf16 = vf::trellis_moe::prefill_tiles_nax(
                        bank.w1, xh_w1, nax_routes, routed.tiles, true, false, true);
                    require(nax_bf16.dtype() == mx::bfloat16, "prefill_tiles_nax out_bf16 dtype");
                    require_exact_bits(nax_bf16, mx::astype(nax_f32, mx::bfloat16),
                                       "prefill_tiles_nax_out_bf16_0ulp");
                }
            }
            if (grouped && rows == 2048 && topk == 10) {
                // Exercise explicit sub-chunking guard and verify 0-ULP parity with single-pass output.
                Array got_chunked = nemochonk_prefill_moe_trellis(
                    bank, z, ids, rw, 16.0f, false, nullptr, kDefaultNormEps, 96ull << 20);
                require_exact_bits(got_chunked, ref, "trellis_subchunk_0ulp_R2048_K10");
            }

            if (rows <= 256) {
                Array simt = nemochonk_moe_trellis(bank, z, ids, rw, 16.0f);
                require_exact_bits(
                    got, simt,
                    std::string("trellis_vs_decode_union_0ulp_g") + (grouped ? "1" : "0") +
                        "_R" + std::to_string(rows) + "_K" + std::to_string(topk));
                Array nw = make_entropy_bf16({K_lat}, 8340u + static_cast<uint32_t>(rows + topk), 1.1f);
                Array got_norm = nemochonk_prefill_moe_trellis(
                    bank, z, ids, rw, 16.0f, false, &nw, kDefaultNormEps);
                Array simt_norm = nemochonk_moe_trellis(
                    bank, z, ids, rw, 16.0f, &nw, kDefaultNormEps);
                require_exact_bits(
                    got_norm, simt_norm,
                    std::string("trellis_norm_vs_decode_union_0ulp_g") + (grouped ? "1" : "0") +
                        "_R" + std::to_string(rows) + "_K" + std::to_string(topk));
                std::printf("  Trellis grouped=%d R=%4d K=%2d: 0-ULP vs prefill_ref and decode_union (with and without norm)\n",
                            grouped ? 1 : 0, rows, topk);
            } else {
                std::printf("  Trellis grouped=%d R=%4d K=%2d: 0-ULP vs prefill_ref (sub_rows=%d)\n",
                            grouped ? 1 : 0, rows, topk, trellis_prefill_sub_rows(rows, topk, N_hid));
            }
        }
        release_cache();
    }

    std::puts("PASS [trellis_prefill_parity]: T3 ROT=256 0-ULP + 336 MiB sub-chunk guard verified");
}

struct AbbaResult {
    double a1_ms = 0.0;
    double b1_ms = 0.0;
    double b2_ms = 0.0;
    double a2_ms = 0.0;
    double a_mean_ms = 0.0;
    double b_mean_ms = 0.0;
    double speedup = 0.0;
    double peak_a_mib = 0.0;
    double peak_b_mib = 0.0;
    double swap_delta_mib = 0.0;
    ErrorStats err;
};

template <typename FnA, typename FnB>
AbbaResult run_abba(FnA&& fn_a, FnB&& fn_b, int warmup_iters, int timed_iters) {
    AbbaResult res;
    const double swap_before = swap_used_mib();

    // Warmup both paths and capture parity output.
    set_nax_env(false);
    Array out_a = fn_a();
    mx::eval(out_a);
    mx::synchronize();
    for (int i = 1; i < warmup_iters; ++i) {
        Array t = fn_a();
        mx::eval(t);
        mx::synchronize();
    }

    set_nax_env(true);
    Array out_b = fn_b();
    mx::eval(out_b);
    mx::synchronize();
    for (int i = 1; i < warmup_iters; ++i) {
        Array t = fn_b();
        mx::eval(t);
        mx::synchronize();
    }

    res.err = compare_bf16(out_b, out_a);

    auto time_leg = [&](auto&& fn, bool nax_on, double& peak_mib) -> double {
        set_nax_env(nax_on);
        mx::reset_peak_memory();
        mx::synchronize();
        std::vector<double> samples;
        samples.reserve(static_cast<size_t>(timed_iters));
        for (int i = 0; i < timed_iters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            Array y = fn();
            mx::eval(y);
            mx::synchronize();
            const auto t1 = std::chrono::steady_clock::now();
            samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        peak_mib = std::max(peak_mib, static_cast<double>(mx::get_peak_memory()) / static_cast<double>(1ull << 20));
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    };

    res.a1_ms = time_leg(fn_a, false, res.peak_a_mib);
    res.b1_ms = time_leg(fn_b, true, res.peak_b_mib);
    res.b2_ms = time_leg(fn_b, true, res.peak_b_mib);
    res.a2_ms = time_leg(fn_a, false, res.peak_a_mib);
    set_nax_env(true);

    res.a_mean_ms = 0.5 * (res.a1_ms + res.a2_ms);
    res.b_mean_ms = 0.5 * (res.b1_ms + res.b2_ms);
    res.speedup = (res.b_mean_ms > 0.0) ? (res.a_mean_ms / res.b_mean_ms) : 0.0;
    res.swap_delta_mib = swap_used_mib() - swap_before;
    return res;
}

void print_abba(const char* name, int rows, int topk, const AbbaResult& r) {
    const double pct0 = r.err.total ? (100.0 * static_cast<double>(r.err.ulp0) / static_cast<double>(r.err.total)) : 0.0;
    const double pct1 = r.err.total ? (100.0 * static_cast<double>(r.err.ulp0 + r.err.ulp1) / static_cast<double>(r.err.total)) : 0.0;
    const double pct2 = r.err.total ? (100.0 * static_cast<double>(r.err.ulp0 + r.err.ulp1 + r.err.ulp2) / static_cast<double>(r.err.total)) : 0.0;
    std::printf(
        "BENCH %-18s M=%4d K=%2d | A=%.2f ms (%.2f, %.2f) B=%.2f ms (%.2f, %.2f) | speedup=%.2fx | "
        "max_abs=%.4e rel_L2=%.4e max_rel=%.4e | ulp(0/<=1/<=2)=%.2f%%/%.2f%%/%.2f%% max_ulp=%u | "
        "peakA=%.1f MiB peakB=%.1f MiB dPeak=%+.1f MiB | swap_d=%.2f MiB\n",
        name, rows, topk,
        r.a_mean_ms, r.a1_ms, r.a2_ms,
        r.b_mean_ms, r.b1_ms, r.b2_ms,
        r.speedup,
        r.err.max_abs, r.err.rel_l2, r.err.max_rel,
        pct0, pct1, pct2, r.err.max_ulp,
        r.peak_a_mib, r.peak_b_mib, r.peak_b_mib - r.peak_a_mib,
        r.swap_delta_mib);
}

void run_benchmarks() {
    std::mt19937 rng(9001);
    const int E = 512;
    const int K_lat = 768;
    const int N_hid = 4096;
    const int warmup = 2;
    const int iters = 5;

    std::printf("NAX available: %s\n", mx::metal::is_nax_available() ? "true" : "false");

    // 1. MXFP4 M=1024 and M=2048.
    {
        Array w1 = make_entropy_u32({E, N_hid, K_lat / 8}, 9101u);
        Array s1 = make_entropy_e8m0({E, N_hid, K_lat / 32}, 9102u);
        Array w2 = make_entropy_u32({E, K_lat, N_hid / 8}, 9103u);
        Array s2 = make_entropy_e8m0({E, K_lat, N_hid / 32}, 9104u);
        mx::eval({w1, s1, w2, s2});

        for (int rows : {1024, 2048}) {
            Array z = make_entropy_bf16({rows, K_lat}, 9110u + static_cast<uint32_t>(rows), 0.35f);
            Array ids = make_route_ids(rows, 10, E, rng);
            Array rw = make_route_weights(rows, 10, rng);
            mx::eval({z, ids, rw});

            auto run = [&]() {
                return nemochonk_prefill_moe_mxfp4(z, w1, s1, w2, s2, ids, rw, 16.0f, false);
            };
            const auto r = run_abba(run, run, warmup, iters);
            print_abba("MXFP4", rows, 10, r);
        }
    }
    release_cache();

    // 2. 3-bit Affine g=128 and g=64 at M=1024.
    for (int gs : {128, 64}) {
        const int bits = 3;
        Array w1 = make_entropy_u32({E, N_hid, (K_lat * bits) / 32}, 9201u + static_cast<uint32_t>(gs));
        Array s1 = make_entropy_bf16({E, N_hid, K_lat / gs}, 9202u + static_cast<uint32_t>(gs), 0.04f);
        Array b1 = make_entropy_bf16({E, N_hid, K_lat / gs}, 9203u + static_cast<uint32_t>(gs), 0.04f);
        Array w2 = make_entropy_u32({E, K_lat, (N_hid * bits) / 32}, 9204u + static_cast<uint32_t>(gs));
        Array s2 = make_entropy_bf16({E, K_lat, N_hid / gs}, 9205u + static_cast<uint32_t>(gs), 0.04f);
        Array b2 = make_entropy_bf16({E, K_lat, N_hid / gs}, 9206u + static_cast<uint32_t>(gs), 0.04f);
        mx::eval({w1, s1, b1, w2, s2, b2});

        const int rows = 1024;
        Array z = make_entropy_bf16({rows, K_lat}, 9210u + static_cast<uint32_t>(gs), 0.35f);
        Array ids = make_route_ids(rows, 10, E, rng);
        Array rw = make_route_weights(rows, 10, rng);
        mx::eval({z, ids, rw});

        auto run = [&]() {
            return nemochonk_prefill_moe_affine(
                z, w1, s1, b1, w2, s2, b2, ids, rw, bits, gs, 16.0f, false);
        };
        const auto r = run_abba(run, run, warmup, iters);
        const std::string tag = "Affine_3b_g" + std::to_string(gs);
        print_abba(tag.c_str(), rows, 10, r);
        release_cache();
    }

    // 3. Trellis T3 M=1024, M=2048, and M=1024 topk=16.
    {
        TrellisMoe2MatBank bank{
            make_trellis_t3_bank(E, N_hid, K_lat, 256, true, true, 9301u),
            make_trellis_t3_bank(E, K_lat, N_hid, 256, false, true, 9311u),
            E,
            true,
        };

        for (const auto& [rows, topk] : std::vector<std::pair<int, int>>{{1024, 10}, {2048, 10}, {1024, 16}}) {
            Array z = make_entropy_bf16({rows, K_lat}, 9320u + static_cast<uint32_t>(rows + topk), 0.35f);
            Array ids = make_route_ids(rows, topk, E, rng);
            Array rw = make_route_weights(rows, topk, rng);
            mx::eval({z, ids, rw});

            auto run = [&]() {
                return nemochonk_prefill_moe_trellis(bank, z, ids, rw, 16.0f, false);
            };
            const auto r = run_abba(run, run, warmup, iters);
            print_abba("Trellis_T3", rows, topk, r);
        }
    }
    release_cache();
}

}  // namespace

int main(int argc, char** argv) {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            bench = true;
        }
    }
    if (bench) {
        run_benchmarks();
        return 0;
    }
    test_weighted_reduce_inv_parity();
    test_mxfp4_prefill_parity();
    test_affine_prefill_parity();
    test_trellis_prefill_parity();
    std::puts("ALL native_nemochonk_prefill_moe TESTS PASSED");
    return 0;
}
