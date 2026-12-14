// Affine NAX projection parity and routing on synthetic tensors.
//
// clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_nax_verify_qmv.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -framework Metal \
//   -o target/native_nax_verify_qmv
// target/native_nax_verify_qmv

#include "text_weights.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace mx = mlx::core;
namespace nax = vf::nax_verify_qmv;
using mx::array;

void require(bool good, const std::string& label) {
    if (!good) {
        throw std::runtime_error(label);
    }
}

void same_bits(const array& a, const array& b, const std::string& label) {
    require(a.shape() == b.shape() && a.dtype() == b.dtype(), label + " shape or type");
    auto x = mx::contiguous(a);
    auto y = mx::contiguous(b);
    mx::eval(x, y);
    require(x.nbytes() == 0 || std::memcmp(x.data<void>(), y.data<void>(), x.nbytes()) == 0, label);
}

enum class Affine { regular, tiny, subnormal, large };

struct Fixture {
    array x, packed, scales, biases;
    vf::Quant format;
    std::vector<float> reference;
};

Fixture fixture(int m, int n, int k, vf::Quant format = {64, 4}, Affine precision = Affine::regular) {
    const auto [group, bits] = format;
    const int words = k * bits / 32;
    const int groups = k / group;
    const uint32_t qmax = (1u << bits) - 1u;
    std::mt19937 rng(12345);
    std::normal_distribution<float> input_dist(0.0f, 1.0f);
    std::vector<float> xv(size_t(m) * k);
    for (float& value : xv) {
        // Unflushed products with subnormal affine parameters would be normal in FP32.
        value = precision == Affine::subnormal ? 0x1p16f : input_dist(rng);
    }
    const auto x = array(xv.data(), {m, k}, mx::bfloat16);
    const auto [packed, scales, biases] = [&]() -> std::array<array, 3> {
        if (precision != Affine::regular) {
            constexpr std::array<uint16_t, 4> subnormal{0x0001, 0x007f, 0x8001, 0x807f};
            // Positive and negative 2^-25 and 2^-20 are normal FP32 values.
            constexpr std::array<uint16_t, 4> tiny{0x3300, 0xb580, 0xb300, 0x3580};
            constexpr std::array<uint16_t, 4> large{0x4480, 0xc480, 0x4480, 0xc480};
            const auto& values = precision == Affine::subnormal ? subnormal :
                                 precision == Affine::tiny ? tiny : large;
            std::vector<uint16_t> scale(size_t(n) * groups), bias(scale.size());
            for (size_t i = 0; i < scale.size(); ++i) {
                scale[i] = values[(i / groups) % values.size()];
                bias[i] = values[(i / groups + 1) % values.size()];
            }
            return {mx::full({n, words}, UINT32_MAX, mx::uint32),
                    mx::view(array(scale.data(), {n, groups}, mx::uint16), mx::bfloat16),
                    mx::view(array(bias.data(), {n, groups}, mx::uint16), mx::bfloat16)};
        }
        std::normal_distribution<float> weight_dist(0.0f, 0.05f);
        std::vector<float> weights(size_t(n) * k);
        for (float& value : weights) {
            value = weight_dist(rng);
        }
        const auto quantized = mx::quantize(array(weights.data(), {n, k}, mx::bfloat16), group, bits);
        return {quantized[0], quantized[1], quantized[2]};
    }();

    if (precision == Affine::subnormal) {
        return {x, packed, scales, biases, format, {}};
    }
    mx::eval(x, packed, scales, biases);
    const auto decode_bf16 = [](mx::bfloat16_t value) {
        return std::bit_cast<float>(uint32_t(std::bit_cast<uint16_t>(value)) << 16);
    };
    const auto* raw_x = x.data<mx::bfloat16_t>();
    const auto* raw_scale = scales.data<mx::bfloat16_t>();
    const auto* raw_bias = biases.data<mx::bfloat16_t>();
    const auto* codes = packed.data<uint32_t>();
    for (size_t i = 0; i < xv.size(); ++i) {
        xv[i] = decode_bf16(raw_x[i]);
    }
    std::vector<float> ref(size_t(m) * n);
    std::vector<double> row(k);
    for (int col = 0; col < n; ++col) {
        for (int i = 0; i < k; ++i) {
            const int bit = i * bits;
            const int shift = bit % 32;
            const size_t word = size_t(col) * words + bit / 32;
            uint32_t code = codes[word] >> shift;
            if (shift + bits > 32) {
                code |= codes[word + 1] << (32 - shift);
            }
            const size_t g = size_t(col) * groups + i / group;
            row[i] = double(code & qmax) * decode_bf16(raw_scale[g]) + decode_bf16(raw_bias[g]);
        }
        for (int r = 0; r < m; ++r) {
            double sum = 0.0;
            for (int i = 0; i < k; ++i) {
                sum += double(xv[size_t(r) * k + i]) * row[i];
            }
            ref[size_t(r) * n + col] = static_cast<float>(sum);
        }
    }
    return {x, packed, scales, biases, format, std::move(ref)};
}

array row(const array& x, int index) {
    return mx::slice(x, {index, 0}, {index + 1, x.shape(1)});
}

array project(const array& x, const Fixture& f) {
    auto output = nax::project(x, f.packed, f.scales, f.biases, f.format.group_size, f.format.bits, true, true);
    require(output.has_value(), "valid projection rejected");
    return *output;
}

void row_invariance(int n, int k, vf::Quant format) {
    const auto f = fixture(8, n, k, format);
    const auto all = project(f.x, f);
    const auto poison = mx::full({7, k}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
    for (int m = 1; m <= 8; ++m) {
        const auto prefix = project(mx::slice(f.x, {0, 0}, {m, k}), f);
        for (int r = 0; r < m; ++r) {
            const auto single = project(row(f.x, r), f);
            same_bits(single, row(prefix, r), "singleton versus prefix");
            same_bits(single, row(all, r), "singleton versus eight rows");
            auto others = mx::concatenate({row(f.x, r), poison}, 0);
            same_bits(single, row(project(others, f), 0), "NaN leaked from another row");
        }
    }
    const std::array<int32_t, 8> order{2, 4, 7, 5, 0, 1, 3, 6};
    const auto shuffled = project(mx::take(f.x, array(order.data(), {8}, mx::int32), 0), f);
    for (int r = 0; r < 8; ++r) {
        same_bits(row(shuffled, r), row(all, order[r]), "reordering changed a row");
    }
    const auto interleaved = mx::reshape(mx::stack({f.x, f.x}, -1), {8, 2 * k});
    const auto strided = mx::slice(interleaved, {0, 0}, {8, 2 * k}, {1, 2});
    same_bits(project(strided, f), all, "strided input changed a row");
    const auto shifted = mx::concatenate({mx::zeros({1, 1}, mx::bfloat16), row(f.x, 0)}, 1);
    same_bits(project(mx::slice(shifted, {0, 1}, {1, k + 1}), f), row(all, 0),
              "unaligned singleton input changed a row");
}

void check_fp32(const Fixture& f, int m, int splits, const std::string& label) {
    const int n = f.packed.shape(0);
    const auto x = mx::slice(f.x, {0, 0}, {m, f.x.shape(1)});
    auto out = nax::detail::launch(x, f.packed, f.scales, f.biases,
                                   f.format.group_size, f.format.bits, splits, mx::float32);
    mx::eval(out);
    const auto* y = out.data<float>();
    double error = 0.0;
    double norm = 0.0;
    for (int i = 0; i < m * n; ++i) {
        if (!std::isfinite(y[i])) {
            throw std::runtime_error(label + " produced non-finite output");
        }
        const double ref = f.reference[i];
        const double delta = double(y[i]) - ref;
        error += delta * delta;
        norm += ref * ref;
    }
    const double rel_l2 = norm > 0.0 ? std::sqrt(error / norm) : std::sqrt(error);
    require(rel_l2 < 5e-6 && (norm > 0.0 || error == 0.0),
            label + " exceeds FP32 relative L2 tolerance: " + std::to_string(rel_l2));
}

void poison_pool(int m, int n, int splits) {
    const auto poison = mx::full({splits, m, n}, std::numeric_limits<float>::quiet_NaN(), mx::float32);
    const auto inf = mx::full({splits, m, n}, -std::numeric_limits<float>::infinity(), mx::float32);
    mx::eval(poison, inf);
    mx::synchronize();
}

void precision_and_poisoned_pool() {
    for (auto scale : {Affine::regular, Affine::tiny, Affine::large}) {
        check_fp32(fixture(1, 128, 64, {64, 4}, scale), 1, 1, "minimum direct");
        check_fp32(fixture(8, 256, 512, {64, 4}, scale), 8, 8, "eight splits");
    }
    const auto f = fixture(8, 640, 2560);
    for (int m : {1, 4, 5, 6, 8}) {
        for (int splits : {1, 2, 8, 10}) {
            poison_pool(m, 640, splits);
            mx::synchronize();
            check_fp32(f, m, splits, "poisoned pool m=" + std::to_string(m) + " splits=" + std::to_string(splits));
        }
    }
    const auto tail = fixture(5, 640, 2048);
    poison_pool(5, 640, 8);
    mx::synchronize();
    check_fp32(tail, 5, 8, "padded accumulation tail");
}

// GGUF repacks Q4_0, Q4_K, Q5_0, Q5_1, Q5_K, Q8_0 and the Q6_K output head to groups of 32.
void group32_poisoned_pool() {
    for (const int bits : {4, 5, 6, 8}) {
        const auto f = fixture(8, 640, 2560, {32, bits});
        for (int m = 1; m <= 8; ++m) {
            for (int splits : {1, 2, 8, 10}) {
                poison_pool(m, 640, splits);
                check_fp32(f, m, splits, "group 32 Q" + std::to_string(bits) + " poisoned pool m=" +
                                             std::to_string(m) + " splits=" + std::to_string(splits));
            }
        }
    }
}

void check_subnormal_ftz(vf::Quant format) {
    const auto [group, bits] = format;
    const auto f = fixture(8, 256, 512, format, Affine::subnormal);
    const auto exact = vf::row_exact_qmv::project(f.x, f.packed, f.scales, f.biases, group, bits);
    const auto split = nax::project(f.x, f.packed, f.scales, f.biases, group, bits, true);
    require(exact.has_value() && split.has_value(), "valid subnormal affine parameters rejected");
    const auto direct = nax::detail::launch(f.x, f.packed, f.scales, f.biases, group, bits, 1, mx::bfloat16);
    // Metal flushes true FP32 subnormals. Both projection routes must keep finite zero outputs.
    const auto zero = mx::zeros(direct.shape(), mx::bfloat16);
    require(mx::all(mx::isfinite(direct) && (direct == zero)).item<bool>(), "subnormal direct output is not finite zero");
    require(mx::all(mx::isfinite(*split) && (*split == zero)).item<bool>(), "subnormal split output is not finite zero");
    same_bits(direct, *exact, "subnormal direct output differs from row-exact QMV");
    same_bits(*split, *exact, "subnormal split output differs from row-exact QMV");
}

void compare_row_exact(vf::Quant format) {
    const auto f = fixture(8, 256, 512, format);
    const auto exact = vf::row_exact_qmv::project(f.x, f.packed, f.scales, f.biases, format.group_size, format.bits);
    require(exact.has_value(), "row-exact reference rejected a supported format");
    const auto actual = project(f.x, f);
    mx::eval(actual, *exact);
    const auto* got = actual.data<mx::bfloat16_t>();
    const auto* want = exact->data<mx::bfloat16_t>();
    for (size_t i = 0; i < actual.size(); ++i) {
        const float x = float(got[i]), y = float(want[i]);
        const int distance = std::abs(int(std::bit_cast<uint16_t>(got[i])) -
                                      int(std::bit_cast<uint16_t>(want[i])));
        require(std::isfinite(x) && std::isfinite(y) && (x == y || distance <= 1),
                "NAX differs from row-exact QMV by more than one BF16 ULP");
    }
}

void add(vf::Weights& w, const std::string& name, const array& packed,
         const array& scales, const array& biases, int group = 64, int bits = 4) {
    w.tensors.emplace(name + ".weight", packed);
    w.tensors.emplace(name + ".scales", scales);
    w.tensors.emplace(name + ".biases", biases);
    w.overrides.emplace(name, vf::Quant{group, bits});
}

array linear(const vf::Weights& w, const array& x, const std::string& name, vf::precision::Plan plan,
             vf::precision::Phase phase = vf::precision::Phase::decode, bool shared = true) {
    vf::precision::Scope context({.plan = plan, .phase = phase, .default_row_exact_qmv = true});
    return w.linear(x, name, shared);
}

constexpr auto candidate = vf::precision::c_verify_nax_qmv;
constexpr auto exact = vf::precision::exact;

void affine_boundaries_and_routing(vf::Quant format) {
    const auto [group, bits] = format;
    const bool group32 = group == 32;
    // Groups of 32 take their own plan bit. The bit of the other groups must not route them.
    const auto candidate = vf::precision::nax_verify_qmv_bit(group);
    const auto other = group32 ? vf::precision::c_verify_nax_qmv : vf::precision::c_verify_nax_qmv_g32;
    const auto f = fixture(1, 128, group, format);
    require(nax::supported_weights(f.packed, f.scales, f.biases, group, bits, true) &&
                nax::supported_weights(f.packed, f.scales, f.biases, group, bits, false) == !group32,
            "only groups of 32 need the group 32 flag");
    const auto truncated = mx::slice(f.packed, {0, 0}, {128, f.packed.shape(1) - 1});
    require(!nax::supported_weights(truncated, f.scales, f.biases, group, bits, true), "partial packed row accepted");
    require(!nax::supported(mx::zeros({1, 2 * group}, mx::bfloat16), f.packed, f.scales, f.biases, group, bits, true),
            "incompatible input width accepted");
    vf::Weights weights;
    add(weights, "valid", f.packed, f.scales, f.biases, group, bits);
    const auto narrow = fixture(2, 48, 512, format);
    add(weights, "narrow", narrow.packed, narrow.scales, narrow.biases, group, bits);
    struct Boundary {
        uint16_t scale, bias;
        bool safe;
    };
    const Boundary cases[]{
        {0x0000, 0x8000, true}, {0x8000, 0x0000, true},
        {0x0001, 0x807f, true}, {0x007f, 0x8001, true},
        {0x8001, 0x007f, true}, {0x807f, 0x0001, true},
        {0x4480, 0xc480, true}, {0xc480, 0x4480, true},
        {0x7f80, 0x0000, false}, {0x3f80, 0xff80, false},
        {0x7fc0, 0x0000, false}, {0x0000, 0x7fc0, false},
    };
    const auto boundary = fixture(2, 128, 512, format);
    const auto affine = [](uint16_t bits, int groups) {
        return mx::view(mx::full({128, groups}, bits, mx::uint16), mx::bfloat16);
    };
    for (size_t i = 0; i < std::size(cases); ++i) {
        const auto [s, b, safe] = cases[i];
        const auto scales = affine(s, 512 / group);
        const auto biases = affine(b, 512 / group);
        const auto name = "boundary" + std::to_string(i);
        add(weights, name, boundary.packed, scales, biases, group, bits);
        require(nax::finite_affine(scales, biases, bits) == safe, name + " affine finiteness");
        const auto output = nax::project(boundary.x, boundary.packed, scales, biases, group, bits, true);
        require(output.has_value() == safe, name + " standalone affine guard");
        if (safe && (s & 0x7fffu) == 0 && (b & 0x7fffu) == 0) {
            require(mx::all(*output == mx::zeros({2, 128}, mx::bfloat16)).item<bool>(),
                    name + " signed zero");
        }
    }
    require(weights.nax_finite_affine_scales.empty(), "affine validation ran before first candidate use");
    require(weights.ensure_nax_verify_qmv_ready(group32), "valid affine weights did not enable the candidate");
    require(!weights.ensure_nax_verify_qmv_ready(!group32), "the other group bit found eligible weights");
    for (size_t i = 0; i < std::size(cases); ++i) {
        const auto name = "boundary" + std::to_string(i);
        const auto& scales = weights.get(name + ".scales");
        require(weights.nax_finite_affine_scales.contains(scales.id()) == cases[i].safe, name + " load guard");
        if (!cases[i].safe) {
            const auto before = nax::calls;
            const auto row_exact_before = vf::row_exact_qmv::calls[2];
            same_bits(linear(weights, boundary.x, name, candidate),
                      linear(weights, boundary.x, name, exact), name + " fallback");
            require(vf::row_exact_qmv::calls[2] == row_exact_before + 2, name + " missed row-exact QMV");
            require(nax::calls == before, name + " entered the candidate");
        }
    }
    auto aliased = vf::Weights{};
    add(aliased, "safe", f.packed, f.scales, f.biases, group, bits);
    add(aliased, "unsafe", f.packed, f.scales, affine(0x7f80, 1), group, bits);
    require(!aliased.ensure_nax_verify_qmv_ready(group32), "unsafe weight format scheduled for prewarm");
    require(!aliased.nax_finite_affine_scales.contains(f.scales.id()), "unsafe bias shared a valid scale ID");
    const auto before = nax::calls;
    const auto row_exact_before = vf::row_exact_qmv::calls[2];
    const auto expected = linear(weights, f.x, "valid", exact);
    same_bits(linear(weights, f.x, "valid", candidate, vf::precision::Phase::prefill), expected, "prefill route");
    same_bits(linear(weights, narrow.x, "narrow", candidate), linear(weights, narrow.x, "narrow", exact),
              "48-output fallback");
    require(vf::row_exact_qmv::calls[2] == row_exact_before + 2, "fallback missed row-exact QMV");
    require(nax::calls == before, "exact, prefill or narrow used the candidate");
    const auto got = linear(weights, f.x, "valid", candidate);
    require(nax::calls[1] == before[1] + 1, "decode missed the candidate");
    same_bits(got, linear(weights, f.x, "valid", candidate, vf::precision::Phase::decode, false),
              "plain and verify use different projections");
    const auto other_before = nax::calls;
    same_bits(linear(weights, f.x, "valid", other), expected, "the other group bit changed the projection");
    require(nax::calls == other_before, "the other group bit used the candidate");
    same_bits(linear(weights, f.x, "valid", candidate | other), got, "both bits changed the projection");
    require(nax::calls[1] == other_before[1] + 1, "both bits missed the candidate");
    require(vf::precision::cache_key(candidate) == vf::precision::cache_key(exact), "candidate changed cache key");
    for (auto conflict : {vf::precision::c_qwen_wide_m4, vf::precision::c_flash_wide_qmv,
                          vf::precision::w_hot_hi4, vf::precision::w_hot_hi5, vf::precision::w_hot_hi6}) {
        bool rejected = false;
        try {
            vf::precision::check(candidate | conflict);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "precision validation accepted conflicting routes");
    }
}

void recover_affine_cancellation(vf::Quant format) {
    const auto [group, bits] = format;
    constexpr int n = 128;
    const int k = 2 * group;
    std::vector<uint32_t> codes(k * bits / 32, 0);
    for (int i = 0; i < k; ++i) {
        const int bit = i * bits;
        codes[bit / 32] |= 1u << (bit % 32);
    }
    const auto w = mx::broadcast_to(array(codes.data(), {1, static_cast<int>(codes.size())}, mx::uint32),
                                    {n, static_cast<int>(codes.size())});
    struct Case {
        float x, scale, bias;
    };
    const Case cases[]{
        {1.0f, 0x1p122f, -0x1p122f},
        {0x1p22f, 0x1p100f, -0x1p100f},
        {0x1p126f, 1.0f, -1.0f},
    };
    for (const auto [input, scale, bias] : cases) {
        const auto active = mx::full({1, k}, input, mx::bfloat16);
        const auto poison = mx::full({1, k}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
        const auto x = mx::concatenate({active, poison}, 0);
        const auto scales = mx::full({n, 2}, scale, mx::bfloat16);
        const auto biases = mx::full({n, 2}, bias, mx::bfloat16);
        require(nax::finite_affine(scales, biases, bits), "finite cancelling affine parameters rejected");
        const auto before = nax::calls[2];
        const auto output = nax::project(x, w, scales, biases, group, bits, true);
        require(output.has_value() && nax::calls[2] == before + 1, "cancelling affine projection missed NAX");

        const double reference = double(k) * double(input) * std::fma(double(scale), 1.0, double(bias));
        const auto expected = mx::full({1, n}, reference, mx::bfloat16);
        same_bits(row(*output, 0), expected, "cancelling affine projection versus FP64");
        require(mx::all(mx::isnan(row(*output, 1))).item<bool>(), "cancelling projection hid a NaN activation");
    }

    // The full split must retain the finite groups after recomputing the cancelling groups.
    constexpr float huge = 0x1p122f;
    const float host_scales[]{huge, 1.0f, huge, 2.0f};
    const float host_biases[]{-huge, 0.0f, -huge, 0.0f};
    const auto x = mx::ones({1, 2 * k}, mx::bfloat16);
    const auto packed = mx::concatenate({w, w}, 1);
    const auto scales = mx::broadcast_to(array(host_scales, {1, 4}, mx::bfloat16), {n, 4});
    const auto biases = mx::broadcast_to(array(host_biases, {1, 4}, mx::bfloat16), {n, 4});
    double reference = 0.0;
    for (size_t g = 0; g < std::size(host_scales); ++g) {
        reference += group * std::fma(double(host_scales[g]), 1.0, double(host_biases[g]));
    }
    for (const int splits : {1, 2}) {
        const auto output = nax::detail::launch(x, packed, scales, biases, group, bits, splits, mx::bfloat16);
        same_bits(output, mx::full({1, n}, reference, mx::bfloat16), "affine recovery through a mixed split");
    }
}

void recover_cross_split_cancellation() {
    constexpr int n = 128, k = 256, group = 64, bits = 4;
    constexpr int splits = k / group;
    constexpr float scale = 0x1p120f;
    constexpr float infinity = std::numeric_limits<float>::infinity();
    require(nax::grid_splits(n, k, group) == splits, "overflow case does not use four splits");

    const std::array<float, splits> cancelling{128.0f, 128.0f, -128.0f, -128.0f};
    std::array<float, 3 * k> activations{};
    double reference = 0.0;
    for (int split = 0; split < splits; ++split) {
        activations[split * group] = cancelling[split];
        activations[k + split * group] = 128.0f;
        activations[2 * k + split * group] = cancelling[split];
        reference += double(cancelling[split]) * double(scale);
    }
    activations[2 * k] = std::numeric_limits<float>::quiet_NaN();
    const auto x = array(activations.data(), {3, k}, mx::bfloat16);
    const auto w = mx::full({n, k * bits / 32}, 0x11111111u, mx::uint32);
    const auto scales = mx::full({n, splits}, scale, mx::bfloat16);
    const auto biases = mx::zeros({n, splits}, mx::bfloat16);
    const auto result = nax::project(x, w, scales, biases, group, bits, true);
    require(result.has_value(), "cross split overflow case missed NAX");
    same_bits(row(*result, 0), mx::full({1, n}, reference, mx::bfloat16),
              "cross split cancellation versus FP64");
    require(mx::all(row(*result, 1) == mx::full({1, n}, infinity, mx::bfloat16)).item<bool>(),
            "true cross split overflow did not produce positive infinity");
    require(mx::all(mx::isnan(row(*result, 2))).item<bool>(), "cross split reduction hid a NaN activation");
}

void fail_closed_geometry() {
    struct Geometry {
        int m, n, k, group, bits;
        mx::Dtype dtype;
    };
    const Geometry cases[]{
        {0, 128, 64, 64, 4, mx::bfloat16}, {9, 128, 64, 64, 4, mx::bfloat16},
        {1, 32, 64, 64, 4, mx::bfloat16}, {1, 48, 64, 64, 4, mx::bfloat16},
        {1, 320, 64, 64, 4, mx::bfloat16}, {1, 576, 64, 64, 4, mx::bfloat16},
        {1, 128, 64, 64, 2, mx::bfloat16}, {1, 128, 64, 64, 3, mx::bfloat16},
        {1, 128, 64, 32, 3, mx::bfloat16}, {1, 128, 64, 64, 4, mx::float16},
    };
    for (const auto [m, n, k, group, bits, dtype] : cases) {
        const auto x = mx::full({m, k}, 0.25f, dtype);
        const auto w = mx::full({n, k * bits / 32}, 0x89abcdefu, mx::uint32);
        const auto s = mx::full({n, k / group}, 0.03125f, dtype);
        const auto b = mx::full({n, k / group}, -0.125f, dtype);
        const auto before = nax::calls;
        require(!nax::project(x, w, s, b, group, bits, true), "unsupported shape or type accepted");
        vf::Weights weights;
        add(weights, "scaled", w, s, b, group, bits);
        same_bits(linear(weights, x, "scaled", candidate), linear(weights, x, "scaled", exact),
                  "unsupported shape or type changed the fallback");
        require(nax::calls == before, "unsupported shape or type used the candidate");
    }
    const auto valid = fixture(1, 128, 64);
    require(!nax::project(mx::zeros({1, 96}, mx::bfloat16), valid.packed, valid.scales, valid.biases, 64, 4, true),
            "K=96 accepted at group 64");
    // Group 32 takes K=64 and K=96, which groups of 64 reject, and only with the group 32 flag.
    for (const int k : {64, 96}) {
        const auto g32 = fixture(1, 128, k, {32, 4});
        require(!nax::project(g32.x, g32.packed, g32.scales, g32.biases, 32, 4, false),
                "group 32 accepted without its flag at K=" + std::to_string(k));
        const auto before = nax::calls[1];
        require(nax::project(g32.x, g32.packed, g32.scales, g32.biases, 32, 4, true).has_value() &&
                    nax::calls[1] == before + 1,
                "group 32 rejected K=" + std::to_string(k));
        check_fp32(g32, 1, 1, "group 32 K=" + std::to_string(k));
    }
    require(!nax::finite_affine(mx::zeros({0, 1}, mx::bfloat16), mx::zeros({0, 1}, mx::bfloat16), 4),
            "empty affine weights accepted");
}

} // namespace

int main() {
    try {
        if (!mx::metal::is_available() || !mx::metal::is_nax_available()) {
            std::puts("skip: this GPU does not support NAX");
            return 0;
        }
        mx::set_default_device(mx::Device::gpu);
        nax::prewarm();
        row_invariance(128, 64, {64, 4});
        precision_and_poisoned_pool();
        constexpr vf::Quant formats[]{
            {32, 4}, {64, 4}, {128, 4}, {32, 5}, {64, 5}, {128, 5},
            {32, 6}, {64, 6}, {128, 6}, {32, 8}, {64, 8}, {128, 8},
        };
        for (const auto format : formats) {
            const auto [group, bits] = format;
            std::printf("Q%d group %d\n", bits, group);
            nax::prewarm(bits, group);
            row_invariance(640, 2048, format);
            check_fp32(fixture(1, 128, group, format), 1, 1, "minimum group");
            check_fp32(fixture(8, 256, 3 * group, format), 8, 3, "three group-aligned splits");
            check_fp32(fixture(1, 128, group, format, Affine::tiny), 1, 1, "FP32-normal tiny affine");
            check_subnormal_ftz(format);
            check_fp32(fixture(1, 128, group, format, Affine::large), 1, 1, "large finite affine");
            compare_row_exact(format);
            affine_boundaries_and_routing(format);
            recover_affine_cancellation(format);
        }
        group32_poisoned_pool();
        recover_cross_split_cancellation();
        fail_closed_geometry();
        std::puts("NAX verify QMV parity and routing passed");
        return 0;
    } catch (const std::exception& err) {
        std::fprintf(stderr, "%s\n", err.what());
        return 1;
    }
}
