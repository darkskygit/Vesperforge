// Uses -Werror. Run with python3 tools/run_native_tests.py --suite native_trellis_linear.
// Also links native/deepseek41.cpp to exercise the decode readout.
// See trellis_linear.hpp and THIRD_PARTY.md for the FITQ and oMLX source hashes.

#include "../native/deepseek41_linear.hpp"
#include "../native/trellis_reference.hpp"
#include "deepseek41_fixture.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <iostream>
#include <numeric>
#include <random>

namespace {
namespace ref = vf::trellis_reference;
namespace gpu = vf::trellis;
namespace mx = mlx::core;
using vf::Array;
using vf::TrellisCode;
using Bf = mx::bfloat16_t;

void require(bool pass, const std::string& message) {
    if (!pass) throw std::runtime_error(message);
}

void add_trellis_weights(vf::Weights& weights, const std::string& key, TrellisCode code,
                         int n, int k, int rot, std::mt19937& rng) {
    const int stride = (k / 128) * static_cast<int>(code) / 2;
    std::vector<uint32_t> words(size_t(n) * stride), isign(k / 32), osign(n / 32);
    for (auto* v : {&words, &isign, &osign}) {
        for (auto& word : *v) word = rng();
    }
    std::vector<float> scale(n);
    for (auto& value : scale) value = float(160 + rng() % 193) / 262144.0f;
    weights.tensors.emplace(key + ".tq_words", Array(words.data(), {n, stride}, mx::uint32));
    weights.tensors.emplace(key + ".tq_rscale", Array(scale.data(), {n}, mx::float32));
    weights.tensors.emplace(key + ".tq_isign", Array(isign.data(), {k / rot, rot / 32}, mx::uint32));
    weights.tensors.emplace(key + ".tq_osign", Array(osign.data(), {n / 128, 4}, mx::uint32));
    const char* prefixes[] = {key.c_str()};
    const uint32_t widths[] = {static_cast<uint32_t>(code)};
    weights.register_trellis_codes(prefixes, widths);
    weights.finalize_trellis();
}

vf::Weights make_weights(TrellisCode code, int n, int k, int rot, std::mt19937& rng) {
    vf::Weights weights;
    add_trellis_weights(weights, "proj", code, n, k, rot, rng);
    return weights;
}

// Use the independent FITQ unpacker for both numerical oracles. Only the
// ordered split reduction mirrors the Metal decode accumulator.
std::vector<Bf> split_reference(const vf::TrellisLinearEntry& tr,
                                std::span<const uint8_t> bytes,
                                std::span<const float> input, bool prefill) {
    const int k = tr.k, n = tr.n, rot = tr.rot_in;
    const int xg = std::min(rot, 512), splits = k / xg;
    const float centre = ref::code_spec(tr.code).centre;
    const float scale_factor = static_cast<float>(1.0 / std::sqrt(prefill ? 128.0 : double(rot) * 128.0));
    const auto* scale = tr.rscale.data<float>();
    std::vector<float> x(input.begin(), input.end()), sums(splits), y(n);
    ref::apply_signs(x, {tr.isign.data<uint32_t>(), size_t(k / 32)});
    for (int i = 0; i < splits; ++i) sums[i] = x[i * xg];
    ref::fwht(sums, rot / xg);
    for (auto& s : sums) s *= float(xg);
    ref::fwht(x, rot);
    const float norm = prefill ? static_cast<float>(1 / std::sqrt(double(rot))) : 0x1p-6f;
    for (auto& v : x) v = float(mx::float16_t(v * norm));
    float prefill_sum = 0;
    if (prefill) {
        for (auto v : x) prefill_sum += v;
    }
    for (int j = 0; j < n; ++j) {
        const auto* w = bytes.data() + size_t(j) * k;
        float sum = 0;
        if (prefill) {
            for (int c = 0; c < k; ++c) sum = std::fma(x[c], 256.0f + float(w[c]), sum);
            sum -= (centre + 256.0f) * prefill_sum;
        } else {
            for (int s = 0; s < splits; ++s) {
                float dot = 0;
                for (int c = s * xg; c < (s + 1) * xg; ++c) {
                    dot = std::fma(x[c], std::ldexp(float(w[c]), -24), dot);
                }
                // Keep the multiplication and subtraction separate, as in Metal.
                const float offset = centre * sums[s];
                sum += dot * 0x1p30f - offset;
            }
        }
        y[j] = sum * (scale[j] * scale_factor);
    }
    ref::fwht(y, 128);
    ref::apply_signs(y, {tr.osign.data<uint32_t>(), size_t(n / 32)});
    return {y.begin(), y.end()};
}

void equal_bits(std::span<const Bf> x, std::span<const Bf> y, const std::string& label) {
    require(x.size() == y.size(), label + " size");
    for (size_t i = 0; i < x.size(); ++i) {
        const auto a = std::bit_cast<uint16_t>(x[i]), b = std::bit_cast<uint16_t>(y[i]);
        if (a != b) {
            throw std::runtime_error(label + " BF16 bits at " + std::to_string(i) + ": " +
                                     std::to_string(a) + " != " + std::to_string(b));
        }
    }
}

double rel_l2(std::span<const Bf> x, std::span<const Bf> y) {
    double signal = 0, error = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double expected = float(y[i]);
        const double delta = float(x[i]) - expected;
        signal += expected * expected;
        error += delta * delta;
    }
    return std::sqrt(error / signal);
}

struct Shape {
    int n, k, rot;
};

void print_widths(std::span<const int> widths) {
    for (size_t i = 0; i < widths.size();) {
        if (i != 0) std::cout << ',';
        const int first = widths[i++];
        std::cout << first;
        while (i < widths.size() && widths[i] == widths[i - 1] + 1) ++i;
        if (widths[i - 1] != first) std::cout << ".." << widths[i - 1];
    }
}

void test_projection(TrellisCode code, Shape shape, std::span<const int> decode_widths,
                     std::span<const int> prefill_widths, bool check_all_rows) {
    const auto [n, k, rot] = shape;
    std::mt19937 rng(385);
    auto weights = make_weights(code, n, k, rot, rng);
    const auto& tr = *weights.trellis_linear("proj");
    const int m = decode_widths.back();
    std::vector<Bf> bx(size_t(m) * k);
    std::vector<float> fx(bx.size());
    for (size_t i = 0; i < bx.size(); ++i) {
        bx[i] = Bf(float(int(rng() % 2047) - 1023) / 16384.0f);
        fx[i] = float(bx[i]);
    }
    const Array x(bx.data(), {m, k}, mx::bfloat16);
    mx::eval({tr.words, tr.rscale, tr.signs_concat});
    const auto bytes = ref::unpack(tr);
    std::vector<Array> singles;
    for (int row = 0; row < m; ++row) {
        singles.push_back(weights.linear(mx::slice(x, {row, 0}, {row + 1, k}), "proj", true));
    }
    mx::eval(singles);
    const auto label = "code=" + std::to_string(static_cast<int>(code)) + " N=" + std::to_string(n) +
                       " K=" + std::to_string(k) + " rot=" + std::to_string(rot);
    double decode_error = 0;
    std::vector<std::vector<Bf>> expected_rows;
    for (int row = 0; row < (check_all_rows ? m : 1); ++row) {
        const auto input = std::span(fx).subspan(size_t(row) * k, k);
        const auto& expected = expected_rows.emplace_back(split_reference(tr, bytes, input, false));
        const auto actual = std::span(singles[row].data<Bf>(), n);
        equal_bits(actual, expected, label + " split CPU reference");
        // Unpack and check against the original serial CPU implementation.
        if (row == 0) decode_error = rel_l2(actual, ref::project(tr, input));
    }
    require(decode_error <= 0.0005, label + " serial CPU reference rel_L2=" + std::to_string(decode_error));

    for (int rows : decode_widths) {
        const auto xw = mx::slice(x, {0, 0}, {rows, k});
        const uint64_t before_exact_prefill = gpu::exact_prefill_calls;
        const auto result = vf::dsv41::decode_linear(weights, xw, "proj", true, false);
        mx::eval(result);
        if (rows > gpu::decode_tile_rows && gpu::nax_prefill_supported(tr)) {
            require(gpu::exact_prefill_calls > before_exact_prefill,
                    label + " width=" + std::to_string(rows) + " must hit dense_prefill_exact");
        } else {
            require(gpu::exact_prefill_calls == before_exact_prefill,
                    label + " width=" + std::to_string(rows) + " must stay on dense_decode");
        }
        for (int row = 0; row < rows; ++row) {
            const auto actual = std::span(result.data<Bf>() + size_t(row) * n, n);
            const auto row_label = label + " width=" + std::to_string(rows) + " row=" + std::to_string(row);
            equal_bits(actual, {singles[row].data<Bf>(), size_t(n)}, row_label + " single row");
            if (row < static_cast<int>(expected_rows.size())) {
                equal_bits(actual, expected_rows[row], row_label + " split CPU reference");
            }
        }
    }

    double prefill_error = 0;
    for (int rows : prefill_widths) {
        const auto xw = mx::slice(x, {0, 0}, {rows, k});
        const auto prefill = weights.linear(xw, "proj");
        const auto verify = vf::dsv41::decode_linear(weights, xw, "proj", true, true);
        const auto simd = gpu::dense_prefill(tr, xw, false);
        const auto verify_expected = mx::metal::is_nax_available() && gpu::nax_rows_supported(tr)
            ? gpu::nax_rows(tr, xw) : weights.linear(xw, "proj", true);
        mx::eval({prefill, verify, simd, verify_expected});
        equal_bits({verify.data<Bf>(), verify.size()}, {verify_expected.data<Bf>(), verify_expected.size()},
                   label + " verify projection");
        const auto explicit_nax = vf::dsv41::decode_linear(weights, xw, "proj", true, false, false, true);
        mx::eval(explicit_nax);
        equal_bits({explicit_nax.data<Bf>(), explicit_nax.size()}, {verify.data<Bf>(), verify.size()},
                   label + " explicit Trellis NAX projection");
        for (int row : {0, rows - 1}) {
            const auto input = std::span(fx).subspan(size_t(row) * k, k);
            const auto expected = split_reference(tr, bytes, input, true);
            for (const auto& out : {prefill, simd}) {
                const double error = rel_l2({out.data<Bf>() + size_t(row) * n, size_t(n)}, expected);
                require(error <= 0.003, label + " prefill rel_L2=" + std::to_string(error));
                prefill_error = std::max(prefill_error, error);
            }
        }
    }
    std::cout << label << " exact M=";
    print_widths(decode_widths);
    std::cout << " prefill M=";
    print_widths(prefill_widths);
    std::cout << " decode rel_L2=" << decode_error << " prefill rel_L2=" << prefill_error << '\n';
}

void test_poisoned_padding() {
    static const auto poison = vf::metal_kernel(
        "trellis_poison_test", {}, {"out"}, "out[thread_position_in_grid.x] = as_type<half>(ushort(0x7fc0));");
    for (const auto& [k, rot] : {std::pair{1280, 256}, std::pair{5120, 1024}}) {
        constexpr int rows = 5, n = 128, padded = 16;
        std::mt19937 rng(129);
        auto weights = make_weights(TrellisCode::T6, n, k, rot, rng);
        const auto& tr = *weights.trellis_linear("proj");
        std::vector<Bf> values(size_t(rows) * k, Bf(0.125f));
        const Array x(values.data(), {rows, k}, mx::bfloat16);
        const auto clean = weights.linear(x, "proj");
        mx::eval({x, clean, tr.signs_concat});
        mx::synchronize();
        mx::clear_cache();

        uintptr_t poisoned_buffer;
        {
            const auto seeded = poison({}, {{padded, k}}, {mx::float16}, {padded * k, 1, 1}, {128, 1, 1},
                                       {}, std::nullopt, false, mx::Device::gpu)[0];
            mx::eval(seeded);
            mx::synchronize();
            require(std::isnan(float(seeded.data<mx::float16_t>()[0])), "poison fixture must be NaN");
            poisoned_buffer = reinterpret_cast<uintptr_t>(seeded.data<mx::float16_t>());
        }
        const bool use_nax = mx::metal::is_nax_available() && gpu::nax_prefill_supported(tr);
        const auto readout = gpu::rotate(tr, x, padded, !use_nax);
        mx::eval(readout);
        require(reinterpret_cast<uintptr_t>(readout[0].data<mx::float16_t>()) == poisoned_buffer,
                "rotation must reuse the poisoned activation buffer");
        for (size_t i = size_t(rows) * k; i < readout[0].size(); ++i) {
            require(std::bit_cast<uint16_t>(readout[0].data<mx::float16_t>()[i]) == 0, "rotation tail must be +0");
        }
        const auto actual = gpu::prefill_tiles(tr, readout, rows, mx::metal::is_nax_available());
        mx::eval(actual);
        for (size_t i = 0; i < actual.size(); ++i) {
            require(std::isfinite(float(actual.data<Bf>()[i])), "poisoned prefill output must be finite");
        }
        equal_bits({actual.data<Bf>(), actual.size()}, {clean.data<Bf>(), clean.size()}, "poisoned prefill output");
    }
    std::cout << "NaN-poisoned FP16 pool and padded rows passed\n";
}
void test_nax_widths(TrellisCode code, Shape shape) {
    const auto [n, k, rot] = shape;
    constexpr int widths[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20};
    constexpr int max_rows = widths[std::size(widths) - 1];
    std::mt19937 rng(910);
    auto weights = make_weights(code, n, k, rot, rng);
    const auto& tr = *weights.trellis_linear("proj");
    std::vector<Bf> values(size_t(max_rows) * k);
    for (auto& value : values) value = Bf(float(int(rng() % 2047) - 1023) / 16384.0f);
    const Array x(values.data(), {max_rows, k}, mx::bfloat16);
    mx::eval({tr.words, tr.rscale, tr.signs_concat});
    const auto bytes = ref::unpack(tr);
    const auto label = "NAX code=" + std::to_string(static_cast<int>(code)) + " K=" + std::to_string(k) +
                       " rot=" + std::to_string(rot);
    std::vector<Array> singles;
    for (int row = 0; row < max_rows; ++row) {
        singles.push_back(gpu::nax_rows(tr, mx::slice(x, {row, 0}, {row + 1, k})));
    }
    mx::eval(singles);
    double max_error = 0;
    std::vector<Bf> actual_matrix, expected_matrix;
    std::vector<float> fx(k);
    for (int row = 0; row < max_rows; ++row) {
        const auto begin = values.begin() + size_t(row) * k;
        std::transform(begin, begin + k, fx.begin(), [](Bf value) { return float(value); });
        const auto expected = split_reference(tr, bytes, fx, false);
        const auto got = std::span(singles[row].data<Bf>(), size_t(n));
        actual_matrix.insert(actual_matrix.end(), got.begin(), got.end());
        expected_matrix.insert(expected_matrix.end(), expected.begin(), expected.end());
        max_error = std::max(max_error, rel_l2(got, expected));
    }
    const double matrix_error = rel_l2(actual_matrix, expected_matrix);
    require(matrix_error <= 0.0005, label + " matrix rel_L2=" + std::to_string(matrix_error));
    for (int rows : widths) {
        const auto result = gpu::nax_rows(tr, mx::slice(x, {0, 0}, {rows, k}));
        mx::eval(result);
        for (int row = 0; row < rows; ++row) {
            const auto got = std::span(result.data<Bf>() + size_t(row) * n, n);
            equal_bits(got, {singles[row].data<Bf>(), size_t(n)},
                       label + " M=" + std::to_string(rows) + " row=" + std::to_string(row));
        }
    }
    std::cout << label << " widths 0 ULP, matrix rel_L2=" << matrix_error << " max row rel_L2=" << max_error << '\n';
}

void test_nax_poisoned_pool(Shape shape) {
    const auto [n, k, rot] = shape;
    std::mt19937 rng(619);
    auto weights = make_weights(TrellisCode::T6, n, k, rot, rng);
    const auto& tr = *weights.trellis_linear("proj");
    const int kr = gpu::nax_split_k(tr), splits = k / kr;
    for (int rows : {1, 2, 3, 4, 5, 6, 15}) {
        std::vector<Bf> values(size_t(rows) * k);
        for (auto& value : values) value = Bf(float(int(rng() % 2047) - 1023) / 16384.0f);
        const Array x(values.data(), {rows, k}, mx::bfloat16);
        const auto clean = gpu::nax_rows(tr, x);
        mx::eval(clean);
        mx::synchronize();
        const bool fused = gpu::nax_fuses_rotation(rows, kr);
        const auto label = "NAX poisoned pool M=" + std::to_string(rows) + " NSPLIT=" + std::to_string(splits);

        std::vector<uintptr_t> half_buffers, float_buffers;
        {
            std::vector<mx::allocator::Data> seeded;
            auto& allocator = mx::allocator::allocator();
            const auto seed = [&]<typename Bits>(size_t count, Bits bits, std::vector<uintptr_t>& addresses) {
                // Hold each reusable buffer of this size until the allocator has to request
                // a fresh one. The smallest fitting buffer can then be reused deterministically.
                size_t old_cache;
                do {
                    old_cache = mx::get_cache_memory();
                    auto data = mx::allocator::malloc(count * sizeof(Bits));
                    auto buffer = data.buffer();
                    auto* ptr = static_cast<Bits*>(buffer.raw_ptr());
                    std::fill_n(ptr, allocator.size(buffer) / sizeof(Bits), bits);
                    addresses.push_back(reinterpret_cast<uintptr_t>(ptr));
                    seeded.push_back(std::move(data));
                } while (mx::get_cache_memory() < old_cache);
            };
            seed(rows * n, uint16_t(0x7fc0), half_buffers);
            seed(gpu::nax_scratch_size(n, rows, splits), uint32_t(0x7fc00000), float_buffers);
            if (!fused) {
                seed(rows * k, uint16_t(0x7fc0), half_buffers);
                seed(rows * splits, uint32_t(0x7fc00000), float_buffers);
            }
            mx::synchronize();
        }
        const auto rotated = fused ? std::vector<Array>{} : gpu::nax_rotate(tr, x, kr);
        const auto output = gpu::nax_rows_tile(tr, x, kr, rotated);
        mx::eval(output);
        mx::synchronize();
        const auto reused = [&](const auto* ptr, const std::vector<uintptr_t>& seeds) {
            return std::find(seeds.begin(), seeds.end(), reinterpret_cast<uintptr_t>(ptr)) != seeds.end();
        };
        require(reused(output[0].data<Bf>(), half_buffers), label + " output must reuse poisoned memory");
        require(reused(output[1].data<float>(), float_buffers), label + " scratch must reuse poisoned memory");
        if (splits == 1) {
            require(std::bit_cast<uint32_t>(output[1].data<float>()[0]) == 0x7fc00000u,
                    label + " single-split scratch must stay untouched");
        }
        if (!fused) {
            require(reused(rotated[0].data<mx::float16_t>(), half_buffers), label + " FP16 rotation buffer reuse");
            require(reused(rotated[1].data<float>(), float_buffers), label + " FP32 rotation sum buffer reuse");
        }
        const auto got = std::span(output[0].data<Bf>(), output[0].size());
        for (const auto value : got) require(std::isfinite(float(value)), label + " finite output");
        equal_bits(got, {clean.data<Bf>(), clean.size()}, label);
    }
    std::cout << "NaN-poisoned NAX pool NSPLIT=" << splits << " M={1,2,3,4,5,6,15} passed\n";
}

void test_exact_prefill_poisoned_pool() {
    for (const Shape shape : {Shape{128, 1280, 256}, Shape{5120, 2304, 256}}) {
        const auto [n, k, rot] = shape;
        std::mt19937 rng(823u + uint32_t(n));
        auto weights = make_weights(TrellisCode::T6, n, k, rot, rng);
        const auto& tr = *weights.trellis_linear("proj");
        const int splits = k / gpu::rotation_group(rot);
        for (int rows : {25, 31, 33, 63, 99}) {
            std::vector<Bf> values(size_t(rows) * k);
            for (auto& value : values) value = Bf(float(int(rng() % 2047) - 1023) / 16384.0f);
            const Array x(values.data(), {rows, k}, mx::bfloat16);
            const auto clean = gpu::dense_prefill_exact(tr, x);
            mx::eval(clean);
            mx::synchronize();
            const auto label = "exact prefill poisoned pool N=" + std::to_string(n) +
                               " K=" + std::to_string(k) + " M=" + std::to_string(rows);

            std::vector<uintptr_t> half_buffers, float_buffers;
            {
                std::vector<mx::allocator::Data> seeded;
                auto& allocator = mx::allocator::allocator();
                const auto seed = [&]<typename Bits>(size_t count, Bits bits, std::vector<uintptr_t>& addresses) {
                    size_t old_cache;
                    do {
                        old_cache = mx::get_cache_memory();
                        auto data = mx::allocator::malloc(count * sizeof(Bits));
                        auto buffer = data.buffer();
                        auto* ptr = static_cast<Bits*>(buffer.raw_ptr());
                        std::fill_n(ptr, allocator.size(buffer) / sizeof(Bits), bits);
                        addresses.push_back(reinterpret_cast<uintptr_t>(ptr));
                        seeded.push_back(std::move(data));
                    } while (mx::get_cache_memory() < old_cache);
                };
                seed(size_t(rows) * n, uint16_t(0x7fc0), half_buffers);
                seed(size_t(rows) * k, uint16_t(0x7fc0), half_buffers);
                seed(size_t(rows) * splits, uint32_t(0x7fc00000), float_buffers);
                mx::synchronize();
            }
            const auto actual = gpu::dense_prefill_exact(tr, x);
            mx::eval(actual);
            mx::synchronize();
            const auto reused = [&](const auto* ptr, const std::vector<uintptr_t>& seeds) {
                return std::find(seeds.begin(), seeds.end(), reinterpret_cast<uintptr_t>(ptr)) != seeds.end();
            };
            require(reused(actual.data<Bf>(), half_buffers), label + " output must reuse poisoned memory");
            const auto got = std::span(actual.data<Bf>(), actual.size());
            for (const auto value : got) require(std::isfinite(float(value)), label + " finite output");
            equal_bits(got, {clean.data<Bf>(), clean.size()}, label);
        }
        std::cout << "NaN-poisoned exact prefill pool N=" << n << " K=" << k
                  << " M={25,31,33,63,99} passed\n";
    }
}

void bench_exact_prefill_2048() {
    constexpr int rows = 2048, n = 5120, k = 5120, rot = 1024;
    std::mt19937 rng(2048);
    auto weights = make_weights(TrellisCode::T2p5, n, k, rot, rng);
    const auto& tr = *weights.trellis_linear("proj");
    std::vector<Bf> values(size_t(rows) * k);
    for (auto& value : values) value = Bf(float(int(rng() % 2047) - 1023) / 16384.0f);
    const Array x(values.data(), {rows, k}, mx::bfloat16);
    mx::eval({x, tr.words, tr.rscale, tr.signs_concat});
    mx::synchronize();

    const auto run_decode_chunks = [&]() {
        constexpr int chunk = gpu::decode_tile_rows;
        std::vector<Array> chunks;
        chunks.reserve((rows + chunk - 1) / chunk);
        for (int start = 0; start < rows; start += chunk) {
            chunks.push_back(gpu::dense_decode(
                tr, mx::slice(x, {start, 0}, {std::min(start + chunk, rows), k}, mx::Device::gpu)));
        }
        return mx::concatenate(chunks, 0, mx::Device::gpu);
    };

    const auto check_exact = gpu::dense_prefill_exact(tr, x);
    const auto check_decode = run_decode_chunks();
    mx::eval({check_exact, check_decode});
    mx::synchronize();
    equal_bits({check_exact.data<Bf>(), check_exact.size()},
               {check_decode.data<Bf>(), check_decode.size()},
               "M=2048 exact prefill vs chunked decode");

    const auto measure_ms = [](auto&& fn) {
        for (int i = 0; i < 2; ++i) {
            auto out = fn();
            mx::eval(out);
            mx::synchronize();
        }
        constexpr int iters = 5;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            auto out = fn();
            mx::eval(out);
            mx::synchronize();
        }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(iters);
    };
    const double exact_ms = measure_ms([&] { return gpu::dense_prefill_exact(tr, x); });
    const double decode_ms = measure_ms(run_decode_chunks);
    std::cout << "M=2048 N=5120 K=5120 T2p5 exact_prefill=" << exact_ms
              << " ms vs chunked_decode=" << decode_ms
              << " ms speedup=" << (decode_ms / exact_ms) << "x\n";
}

void test_trellis_decode_readout() {
    namespace dsv41 = vf::dsv41;
    namespace precision = vf::precision;
    constexpr auto verify = precision::c_ds41_verify_nax;
    constexpr auto trellis = precision::c_ds41_trellis_nax;
    const bool has_nax = mx::metal::is_nax_available();

    size_t prewarm_dispatches[2] = {};
    for (const int n : {128, 5120}) {
        auto cfg = dsv41::Config::mini_4();
        cfg.vocab_size = n;
        cfg.hidden_size = 256;
        cfg.num_layers = 1;
        cfg.compress_ratios = {0};
        cfg.candidate_source_layer = -1;
        cfg.kv_sources.clear();
        cfg.index_sources.clear();
        cfg.engram_layers.clear();
        auto model = vf::test::build_mini_model(cfg);
        const auto head = model.key("head");
        model.weights.tensors.erase(head + ".weight");
        std::mt19937 rng(748);
        add_trellis_weights(model.weights, head, TrellisCode::T2p5, n, cfg.hidden_size, 256, rng);

        // Hold the trunk's projected contributions at zero so its optional affine and attention
        // routes cannot change the readout input. The real decode path still evaluates the layer.
        const auto layer = model.layer_key(0);
        for (const auto suffix : {".attn.wo_b.weight", ".ffn.experts.w2.weight", ".ffn.shared_experts.w2.weight"}) {
            const auto name = layer + suffix;
            const auto& weight = model.weights.get(name);
            model.weights.tensors.insert_or_assign(name, mx::zeros(weight.shape(), weight.dtype()));
        }
        {
            const uint64_t saved_calls = gpu::nax_rows_calls;
            const uint64_t saved_exact_calls = gpu::exact_prefill_calls;
            gpu::nax_rows_calls = 41u;
            gpu::exact_prefill_calls = 53u;
            const auto stats = dsv41::prewarm_decode(model);
            require(gpu::nax_rows_calls == 41u, "prewarm_decode must restore trellis::nax_rows_calls");
            require(gpu::exact_prefill_calls == 53u, "prewarm_decode must restore trellis::exact_prefill_calls");
            gpu::nax_rows_calls = saved_calls;
            gpu::exact_prefill_calls = saved_exact_calls;
            prewarm_dispatches[n == 5120 ? 1 : 0] = stats.dispatches;
        }
        const auto decode = [&](int rows, precision::Plan plan) {
            std::vector<dsv41::Session> storage;
            std::vector<dsv41::Session*> sessions;
            std::vector<int32_t> tokens(rows);
            storage.reserve(rows);
            for (int i = 0; i < rows; ++i) {
                storage.emplace_back(cfg, 32);
                sessions.push_back(&storage.back());
                tokens[i] = i + 1;
            }
            Array out(0.0f);
            dsv41::forward_decode_batch(model, sessions, tokens, nullptr, nullptr, plan, out, false);
            mx::eval(out);
            return out;
        };

        const bool expected_hit = n == 5120 && has_nax;
        for (const int rows : {15, 16, 17}) {
            const auto before_exact = gpu::nax_rows_calls;
            const auto exact = decode(rows, precision::exact);
            require(gpu::nax_rows_calls == before_exact, "exact decode must not hit a Trellis NAX head");
            require(exact.shape() == mx::Shape{rows, n}, "decode readout shape");
            for (const auto plan : {trellis, verify, trellis | verify}) {
                const auto before = gpu::nax_rows_calls;
                const auto actual = decode(rows, plan);
                const auto label = "Trellis head N=" + std::to_string(n) + " M=" + std::to_string(rows) +
                                   " plan=" + std::to_string(plan);
                require(gpu::nax_rows_calls - before == uint64_t(expected_hit), label + " NAX hits");
                require(actual.shape() == exact.shape(), label + " readout shape");
                for (size_t i = 0; i < actual.size(); ++i) {
                    const float value = actual.data<float>()[i];
                    require(std::isfinite(value), label + " requires finite logits");
                    if (!expected_hit) {
                        require(std::bit_cast<uint32_t>(value) == std::bit_cast<uint32_t>(exact.data<float>()[i]),
                                label + " exact fallback bits");
                    }
                }
            }
        }
    }
    require(prewarm_dispatches[1] - prewarm_dispatches[0] == (has_nax ? 3u : 0u),
            "prewarm_decode must warm NAX row capacity buckets {1, 3, 6} for supported projections");
    std::cout << "Trellis decode readout routes at M={15,16,17} passed\n";
}

void test_nax_prefill(std::span<const TrellisCode> codes) {
    constexpr Shape shapes[] = {
        {2304, 5120, 1024},
        {5120, 2304, 256},
        {5120, 5120, 1024},
        {8192, 5120, 1024},
    };
    constexpr int widths[] = {5, 16, 31, 32, 33, 63, 64, 65, 128, 256};
    constexpr int check_rows[] = {0, 4, 15, 30, 31, 32, 62, 63, 64, 127, 255};
    constexpr int max_rows = 256;
    double worst_rel_l2 = 0.0;
    double min_bf16_match = 1.0;
    int worst_bf16_ulp = 0;
    size_t total_bf16_match = 0;
    size_t total_bf16_elems = 0;
    for (const auto shape : shapes) {
        const auto [n, k, rot] = shape;
        for (const auto code : codes) {
            std::mt19937 rng(1207u + static_cast<uint32_t>(code) * 31u + uint32_t(n) + uint32_t(k));
            auto weights = make_weights(code, n, k, rot, rng);
            const auto& tr = *weights.trellis_linear("proj");
            std::vector<Bf> bx(size_t(max_rows) * k);
            for (auto& value : bx) value = Bf(float(int(rng() % 2047) - 1023) / 16384.0f);
            const Array x(bx.data(), {max_rows, k}, mx::bfloat16);
            mx::eval({tr.words, tr.rscale, tr.signs_concat});
            const auto bytes = ref::unpack(tr);

            std::vector<std::pair<int, std::vector<Bf>>> refs;
            refs.reserve(std::size(check_rows));
            std::vector<float> fx(k);
            for (int row : check_rows) {
                for (int c = 0; c < k; ++c) fx[c] = float(bx[size_t(row) * k + c]);
                refs.emplace_back(row, split_reference(tr, bytes, fx, false));
            }

            const auto label = "NAX prefill code=" + std::to_string(static_cast<int>(code)) +
                               " N=" + std::to_string(n) + " K=" + std::to_string(k);
            double shape_max = 0.0;
            double shape_min_match = 1.0;
            for (int rows : widths) {
                const auto xw = mx::slice(x, {0, 0}, {rows, k});
                const auto out = gpu::dense_prefill(tr, xw, true);
                mx::eval(out);
                require(out.shape() == mx::Shape{rows, n}, label + " M=" + std::to_string(rows) + " shape");
                const auto* ptr = out.data<Bf>();
                for (size_t i = 0; i < out.size(); ++i) {
                    require(std::isfinite(float(ptr[i])), label + " M=" + std::to_string(rows) + " finite");
                }
                std::vector<Bf> got_mat, ref_mat;
                for (const auto& [row, expected] : refs) {
                    if (row >= rows) break;
                    const auto* row_ptr = ptr + size_t(row) * n;
                    got_mat.insert(got_mat.end(), row_ptr, row_ptr + n);
                    ref_mat.insert(ref_mat.end(), expected.begin(), expected.end());
                }
                const double err = rel_l2(got_mat, ref_mat);
                require(err <= 2.5e-4, label + " M=" + std::to_string(rows) + " rel_L2 vs decode=" + std::to_string(err));
                size_t matched = 0;
                for (size_t i = 0; i < got_mat.size(); ++i) {
                    const uint16_t a = std::bit_cast<uint16_t>(got_mat[i]);
                    const uint16_t b = std::bit_cast<uint16_t>(ref_mat[i]);
                    if (a == b) {
                        ++matched;
                    } else {
                        const int oa = (a & 0x8000u) ? -int(a & 0x7fffu) : int(a);
                        const int ob = (b & 0x8000u) ? -int(b & 0x7fffu) : int(b);
                        worst_bf16_ulp = std::max(worst_bf16_ulp, std::abs(oa - ob));
                    }
                }
                const double match_rate = double(matched) / double(got_mat.size());
                total_bf16_match += matched;
                total_bf16_elems += got_mat.size();
                shape_max = std::max(shape_max, err);
                shape_min_match = std::min(shape_min_match, match_rate);
                worst_rel_l2 = std::max(worst_rel_l2, err);
                min_bf16_match = std::min(min_bf16_match, match_rate);
            }
            std::cout << label << " M=5..256 max rel_L2 vs decode=" << shape_max
                      << " min BF16 bit-match=" << (shape_min_match * 100.0) << "%\n";
        }
    }
    const double overall_bf16_match = double(total_bf16_match) / double(total_bf16_elems);
    require(overall_bf16_match >= 0.998,
            "NAX prefill overall BF16 bit-match=" + std::to_string(overall_bf16_match * 100.0) + "%");
    std::cout << "NAX prefill 7 codes x 4 shapes x 10 widths passed (worst rel_L2 vs decode=" << worst_rel_l2
              << ", max BF16 ULP=" << worst_bf16_ulp
              << ", BF16 bit-match min=" << (min_bf16_match * 100.0) << "% overall="
              << (overall_bf16_match * 100.0) << "%)\n";
}

void test_nax_rows(std::span<const TrellisCode> codes) {
    for (int m = 1; m <= 16; ++m) {
        const int expected = m <= 1 ? 1 : m <= 3 ? 3 : m <= 6 ? 6 : 16;
        require(gpu::nax_row_bucket(m) == expected, "nax_row_bucket M=" + std::to_string(m));
    }
    require(gpu::nax_fuses_rotation(3, 2048), "m_cap=3 kr=2048 must fuse rotation");
    require(!gpu::nax_fuses_rotation(4, 2048), "m_cap=6 kr=2048 must use device rotation");
    require(!gpu::nax_fuses_rotation(6, 2048), "m_cap=6 kr=2048 must use device rotation");
    constexpr Shape shapes[] = {{128, 1280, 256}, {128, 2304, 256}, {128, 5120, 1024}, {128, 8192, 4096}};
    for (const auto shape : shapes) {
        for (const auto code : codes) test_nax_widths(code, shape);
    }
    for (const auto index : {0, 2, 3}) test_nax_poisoned_pool(shapes[index]);
}

} // namespace

int main(int argc, char** argv) {
    try {
        mx::set_default_device(mx::Device::gpu);
        std::cout << "Trellis prefill route: "
                  << (mx::metal::is_nax_available() ? "NAX and SIMD" : "SIMD") << std::endl;
        constexpr TrellisCode codes[] = {TrellisCode::T2, TrellisCode::T2p5, TrellisCode::T3,
                                         TrellisCode::T3p5, TrellisCode::T4, TrellisCode::T5, TrellisCode::T6};
        const bool nax = mx::metal::is_nax_available();
        if (argc == 2 && std::string_view(argv[1]) == "--nax-rows-only") {
            require(nax, "NAX rows test needs a NAX GPU");
            test_nax_rows(codes);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--nax-prefill-only") {
            require(nax, "NAX prefill test needs a NAX GPU");
            test_nax_prefill(codes);
            return 0;
        }
        if (nax) {
            test_nax_rows(codes);
            test_nax_prefill(codes);
        }
        test_trellis_decode_readout();
        std::array<int, 35> exact_widths = {};
        std::iota(exact_widths.begin(), exact_widths.begin() + 25, 1);
        exact_widths[25] = 31;
        exact_widths[26] = 32;
        exact_widths[27] = 33;
        exact_widths[28] = 63;
        exact_widths[29] = 64;
        exact_widths[30] = 65;
        exact_widths[31] = 99;
        exact_widths[32] = 127;
        exact_widths[33] = 128;
        exact_widths[34] = 256;
        constexpr int prefill_widths[] = {5, 16, 17, 33, 64};
        constexpr int real_exact[] = {1, 5, 25, 31, 32, 33, 63, 64, 65, 99, 127, 128, 256};
        constexpr int narrow_prefill[] = {5};
        for (auto code : codes) test_projection(code, {128, 1280, 256}, exact_widths, prefill_widths, true);
        for (const Shape shape : {Shape{128, 2304, 256}, {128, 5120, 1024}, {128, 8192, 8192}}) {
            test_projection(TrellisCode::T2p5, shape, exact_widths, prefill_widths, true);
        }
        const auto trellis6_widths = std::span(exact_widths).first(25);
        for (const Shape shape : {Shape{128, 2304, 256}, {128, 5120, 1024}, {128, 8192, 4096}}) {
            test_projection(TrellisCode::T6, shape, trellis6_widths, {}, true);
        }
        for (const Shape shape : {Shape{1280, 5120, 1024}, {2304, 5120, 1024}, {4096, 1280, 256},
                                  {5120, 2304, 256}, {5120, 8192, 4096}, {32768, 1280, 256}}) {
            test_projection(TrellisCode::T2, shape, real_exact, narrow_prefill, false);
        }
        bool run_bench = false;
        for (int i = 1; i < argc; ++i) {
            if (std::string_view(argv[i]) == "--bench") run_bench = true;
        }
        test_poisoned_padding();
        test_exact_prefill_poisoned_pool();
        if (run_bench) bench_exact_prefill_2048();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
