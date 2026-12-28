// Uses -Werror. Run with python3 tools/run_native_tests.py --suite native_trellis_linear.
// Also links native/deepseek41.cpp to exercise the decode readout.
// See trellis_linear.hpp and THIRD_PARTY.md for the FITQ and oMLX source hashes.

#include "../native/deepseek41_block.hpp"
#include "../native/deepseek41_linear.hpp"
#include "../native/trellis_reference.hpp"
#include "deepseek41_fixture.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <set>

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
                         int n, int k, int rot, std::mt19937& rng, const Array* input_signs = nullptr) {
    const int stride = (k / 128) * static_cast<int>(code) / 2;
    std::vector<uint32_t> words(size_t(n) * stride), isign(k / 32), osign(n / 32);
    for (auto* v : {&words, &isign, &osign}) {
        for (auto& word : *v) word = rng();
    }
    std::vector<float> scale(n);
    for (auto& value : scale) value = float(160 + rng() % 193) / 262144.0f;
    weights.tensors.emplace(key + ".tq_words", Array(words.data(), {n, stride}, mx::uint32));
    weights.tensors.emplace(key + ".tq_rscale", Array(scale.data(), {n}, mx::float32));
    weights.tensors.emplace(key + ".tq_isign", input_signs ? *input_signs : Array(isign.data(), {k / rot, rot / 32}, mx::uint32));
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
    if (!prefill) {
        return ref::project_h1(tr, bytes, input);
    }
    const int k = tr.k, n = tr.n, rot = tr.rot_in;
    const float centre = ref::code_spec(tr.code).centre;
    const float scale_factor = static_cast<float>(1.0 / std::sqrt(128.0));
    const auto* scale = tr.rscale.data<float>();
    std::vector<float> x(input.begin(), input.end()), y(n);
    ref::apply_signs(x, {tr.isign.data<uint32_t>(), size_t(k / 32)});
    ref::fwht(x, rot);
    const float norm = static_cast<float>(1 / std::sqrt(double(rot)));
    for (auto& v : x) v = float(mx::float16_t(v * norm));
    float prefill_sum = 0;
    for (auto v : x) prefill_sum += v;
    for (int j = 0; j < n; ++j) {
        const auto* w = bytes.data() + size_t(j) * k;
        float sum = 0;
        for (int c = 0; c < k; ++c) sum = std::fma(x[c], 256.0f + float(w[c]), sum);
        sum -= (centre + 256.0f) * prefill_sum;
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
        const uint64_t before_nax_rows = gpu::nax_rows_calls;
        const uint64_t before_nax_prefill = gpu::nax_prefill_calls;
        const auto result = vf::dsv41::decode_linear(weights, xw, "proj", true, false);
        mx::eval(result);
        if (mx::metal::is_nax_available()) {
            const bool rows_route = (rows <= gpu::nax_tile_rows && gpu::nax_rows_supported(tr)) ||
                                    gpu::nax_mid_rows_nsplit(tr, rows) > 1;
            if (rows_route) {
                require(gpu::nax_rows_calls == before_nax_rows + 1 &&
                            gpu::nax_prefill_calls == before_nax_prefill,
                        label + " width=" + std::to_string(rows) + " must hit nax_rows");
            } else if (rows > gpu::nax_tile_rows && gpu::prefill_tile_aligned(tr)) {
                require(gpu::nax_prefill_calls == before_nax_prefill + 1 &&
                            gpu::nax_rows_calls == before_nax_rows,
                        label + " width=" + std::to_string(rows) + " must hit dense_prefill_nax");
            }
        } else if (rows > gpu::decode_tile_rows && gpu::prefill_tile_aligned(tr)) {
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
        const auto simd = gpu::dense_prefill_exact(tr, xw);
        const auto verify_expected = mx::metal::is_nax_available() && gpu::nax_rows_supported(tr)
            ? gpu::nax_rows(tr, xw) : weights.linear(xw, "proj", true);
        mx::eval({prefill, verify, simd, verify_expected});
        equal_bits({verify.data<Bf>(), verify.size()}, {verify_expected.data<Bf>(), verify_expected.size()},
                   label + " verify projection");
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

void test_rotate_register_fwht() {
    std::mt19937 rng(4242);
    for (const int rot : {128, 256, 512, 1024, 2048, 4096}) {
        const int k = std::max(rot * 2, 1024);
        const int xg = gpu::rotation_group(rot);
        const int groups = k / xg;
        auto weights = make_weights(TrellisCode::T3, 128, k, rot, rng);
        const auto& tr = *weights.trellis_linear("proj");
        mx::eval({tr.isign, tr.signs_concat});
        for (const int rows : {1, 4, 5, 6, 8, 10, 12, 13, 16, 33}) {
            std::vector<Bf> bx(size_t(rows) * k);
            for (auto& value : bx) value = Bf(float(int(rng() % 2047) - 1023) / 16384.0f);
            const Array x(bx.data(), {rows, k}, mx::bfloat16);
            const auto out = gpu::rotate(tr, x);
            mx::eval(out);
            const auto* got_xh = out[0].data<mx::float16_t>();
            const auto* got_xsum = out[1].data<float>();
            const auto* signs = tr.isign.data<uint32_t>();
            for (int r = 0; r < rows; ++r) {
                std::vector<float> fx(k);
                for (int c = 0; c < k; ++c) fx[c] = float(bx[size_t(r) * k + c]);
                ref::apply_signs(fx, {signs, size_t(k / 32)});
                std::vector<float> sums(groups);
                for (int s = 0; s < groups; ++s) sums[s] = fx[size_t(s) * xg];
                ref::fwht(sums, rot / xg);
                for (auto& s : sums) s *= float(xg);
                ref::fwht(fx, rot);
                for (int s = 0; s < groups; ++s) {
                    const uint32_t a = std::bit_cast<uint32_t>(got_xsum[size_t(r) * groups + s]);
                    const uint32_t b = std::bit_cast<uint32_t>(sums[s]);
                    require(a == b, "rotate xsum 0-ULP mismatch rot=" + std::to_string(rot) +
                            " rows=" + std::to_string(rows) + " row=" + std::to_string(r) +
                            " s=" + std::to_string(s));
                }
                for (int c = 0; c < k; ++c) {
                    const uint16_t a = std::bit_cast<uint16_t>(got_xh[size_t(r) * k + c]);
                    const uint16_t b = std::bit_cast<uint16_t>(mx::float16_t(fx[c] / 64.0f));
                    require(a == b, "rotate xh 0-ULP mismatch rot=" + std::to_string(rot) +
                            " rows=" + std::to_string(rows) + " row=" + std::to_string(r) +
                            " c=" + std::to_string(c));
                }
            }
        }
    }
    auto& dev = mx::metal::device(mx::Device::gpu);
    for (const int rot : {128, 256, 512, 1024, 2048, 4096}) {
        const int k_sram = std::max(rot * 2, 2048);
        const std::string lib_name = "vf_test_rotate_sram_r" + std::to_string(rot);
        auto* lib = dev.get_library(lib_name, [&] {
            std::string src =
                "#include <metal_stdlib>\n"
                "using namespace metal;\n" +
                std::string(gpu::signs_header) +
                "using X = bfloat;\n"
                "constexpr constant int K = " + std::to_string(k_sram) + ";\n"
                "constexpr constant int ROT = " + std::to_string(rot) + ";\n"
                "kernel void check_rot_sram(\n"
                "    const device X* x [[buffer(0)]],\n"
                "    const device uint* signs [[buffer(1)]],\n"
                "    constant int& rows [[buffer(2)]],\n"
                "    device half* xh [[buffer(3)]],\n"
                "    device float* xsum [[buffer(4)]],\n"
                "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
                "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],\n"
                "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
                "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {\n" +
                std::string(gpu::rotate_source) + "\n}\n";
            return src;
        });
        auto* pso = dev.get_kernel("check_rot_sram", lib);
        const size_t tg_bytes = pso->staticThreadgroupMemoryLength();
        if (rot <= 256) {
            require(tg_bytes == 0u, "rotate ROT=" + std::to_string(rot) +
                    " must use 0 B TG SRAM, got " + std::to_string(tg_bytes));
        } else if (rot == 512) {
            require(tg_bytes <= 2048u, "rotate ROT=512 must use <= 2048 B TG SRAM, got " +
                    std::to_string(tg_bytes));
        } else if (rot == 1024) {
            require(tg_bytes <= 4096u, "rotate ROT=1024 must use <= 4096 B TG SRAM, got " +
                    std::to_string(tg_bytes));
        } else if (rot == 2048) {
            require(tg_bytes <= 8192u, "rotate ROT=2048 must use <= 8192 B TG SRAM, got " +
                    std::to_string(tg_bytes));
        } else {
            require(tg_bytes <= 16384u, "rotate ROT=4096 must use <= 16384 B TG SRAM, got " +
                    std::to_string(tg_bytes));
        }
    }
    std::cout << "Register FWHT rotate 0-ULP (ROT=128..4096) and TG SRAM bounds passed\n";
}

struct ScopedEnv {
    std::string name;
    bool had_prev = false;
    std::string prev;

    ScopedEnv(std::string key, const char* value) : name(std::move(key)) {
        if (const char* cur = std::getenv(name.c_str())) {
            had_prev = true;
            prev = cur;
        }
        if (value) {
            setenv(name.c_str(), value, 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ~ScopedEnv() {
        if (had_prev) {
            setenv(name.c_str(), prev.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

struct ScopedDefaultDevice {
    mx::Device prev;
    explicit ScopedDefaultDevice(mx::Device next) : prev(mx::default_device()) {
        mx::set_default_device(next);
    }
    ~ScopedDefaultDevice() { mx::set_default_device(prev); }
};

void test_rotate_2048_vectorized_guards() {
    constexpr int rot = 2048;
    constexpr int k = 4096;
    constexpr int rows = 5;
    std::mt19937 rng(20489);
    auto weights = make_weights(TrellisCode::T3, 128, k, rot, rng);
    const auto& tr = *weights.trellis_linear("proj");
    mx::eval({tr.isign, tr.signs_concat});

    auto compare_outputs = [](const std::vector<Array>& a, const std::vector<Array>& b,
                              const std::string& label) {
        const auto a0 = mx::contiguous(a[0]);
        const auto a1 = mx::contiguous(a[1]);
        const auto b0 = mx::contiguous(b[0]);
        const auto b1 = mx::contiguous(b[1]);
        mx::eval({a0, a1, b0, b1});
        require(a0.nbytes() == b0.nbytes() &&
                    std::memcmp(a0.data<void>(), b0.data<void>(), a0.nbytes()) == 0,
                label + " xh memcmp mismatch");
        require(a1.nbytes() == b1.nbytes() &&
                    std::memcmp(a1.data<void>(), b1.data<void>(), a1.nbytes()) == 0,
                label + " xsum memcmp mismatch");
    };

    // Pure finite extreme rows (zero NaN) and isolated qNaN row parity against scalar fallback.
    {
        std::vector<uint16_t> finite_u16(size_t(rows) * k);
        const uint16_t neg_zero = 0x8000u;
        const uint16_t subnorm = 0x0001u;
        const uint16_t large_pos = 0x4580u;
        const uint16_t large_neg = 0xc580u;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < k; ++c) {
                if (r == 0) {
                    finite_u16[size_t(r) * k + c] = (c & 1) ? neg_zero : subnorm;
                } else if (r == 1 && c < 16) {
                    finite_u16[size_t(r) * k + c] = (c & 1) ? large_pos : large_neg;
                } else {
                    const Bf v(float(int(rng() % 2047) - 1023) / 16384.0f);
                    finite_u16[size_t(r) * k + c] = std::bit_cast<uint16_t>(v);
                }
            }
        }
        const Array x_fin = mx::view(Array(finite_u16.data(), {rows, k}, mx::uint16), mx::bfloat16);
        mx::eval(x_fin);
        std::vector<Array> got_fin;
        std::vector<Array> ref_fin;
        {
            ScopedEnv env("VESPERFORGE_TRELLIS_ROT2048_VEC", "1");
            got_fin = gpu::rotate(tr, x_fin);
            mx::eval(got_fin);
        }
        {
            ScopedEnv env("VESPERFORGE_TRELLIS_ROT2048_VEC", "0");
            ref_fin = gpu::rotate(tr, x_fin);
            mx::eval(ref_fin);
        }
        for (size_t i = 0; i < got_fin[0].size(); ++i) {
            require(std::isfinite(float(got_fin[0].data<mx::float16_t>()[i])),
                    "rot2048 finite extreme xh produced non-finite value");
        }
        for (size_t i = 0; i < got_fin[1].size(); ++i) {
            require(std::isfinite(got_fin[1].data<float>()[i]),
                    "rot2048 finite extreme xsum produced non-finite value");
        }
        compare_outputs(got_fin, ref_fin, "rot2048 finite extremes");

        // Isolated qNaN row must match scalar fallback and must not pollute clean rows.
        auto nan_u16 = finite_u16;
        nan_u16[size_t(2) * k + 17] = 0x7fc1u;
        const Array x_nan = mx::view(Array(nan_u16.data(), {rows, k}, mx::uint16), mx::bfloat16);
        mx::eval(x_nan);
        std::vector<Array> got_nan;
        std::vector<Array> ref_nan;
        {
            ScopedEnv env("VESPERFORGE_TRELLIS_ROT2048_VEC", "1");
            got_nan = gpu::rotate(tr, x_nan);
            mx::eval(got_nan);
        }
        {
            ScopedEnv env("VESPERFORGE_TRELLIS_ROT2048_VEC", "0");
            ref_nan = gpu::rotate(tr, x_nan);
            mx::eval(ref_nan);
        }
        compare_outputs(got_nan, ref_nan, "rot2048 isolated qNaN");
        require(std::isnan(float(got_nan[0].data<mx::float16_t>()[size_t(2) * k])),
                "rot2048 poisoned row must contain NaN");
        for (int r : {0, 1, 3, 4}) {
            const auto clean_row = mx::slice(got_fin[0], {r, 0}, {r + 1, k});
            const auto test_row = mx::slice(got_nan[0], {r, 0}, {r + 1, k});
            mx::eval({clean_row, test_row});
            require(std::memcmp(clean_row.data<void>(), test_row.data<void>(), clean_row.nbytes()) == 0,
                    "rot2048 qNaN leaked into clean row");
        }
    }

    // 1D offset slice with 2-byte alignment (ptr % 8 == 2) and row_contiguous == true.
    {
        std::vector<Bf> flat_data(size_t(1) + size_t(rows) * k);
        for (auto& v : flat_data) v = Bf(float(int(rng() % 2047) - 1023) / 16384.0f);
        const Array flat(flat_data.data(), {1 + rows * k}, mx::bfloat16);
        const Array x_off = mx::reshape(mx::slice(flat, {1}, {1 + rows * k}), {rows, k});
        mx::eval(x_off);
        require(x_off.flags().row_contiguous &&
                    (reinterpret_cast<uintptr_t>(x_off.data<void>()) % 8u) == 2u,
                "rot2048 offset slice must be row_contiguous with ptr % 8 == 2");
        std::vector<Array> got_off;
        std::vector<Array> ref_off;
        {
            ScopedEnv env("VESPERFORGE_TRELLIS_ROT2048_VEC", "1");
            got_off = gpu::rotate(tr, x_off);
            mx::eval(got_off);
        }
        {
            ScopedEnv env("VESPERFORGE_TRELLIS_ROT2048_VEC", "0");
            ref_off = gpu::rotate(tr, x_off);
            mx::eval(ref_off);
        }
        compare_outputs(got_off, ref_off, "rot2048 offset ptr%8==2");
    }

    // Eight-block qNaN buffer pool poisoning reuse verification.
    {
        std::vector<Bf> base_data(size_t(rows) * k);
        for (auto& v : base_data) v = Bf(float(int(rng() % 2047) - 1023) / 16384.0f);
        const Array x_base(base_data.data(), {rows, k}, mx::bfloat16);
        std::vector<Array> ref_pool;
        {
            ScopedEnv env("VESPERFORGE_TRELLIS_ROT2048_VEC", "0");
            ref_pool = gpu::rotate(tr, x_base);
            mx::eval({x_base, ref_pool[0], ref_pool[1]});
        }
        mx::synchronize();
        mx::clear_cache();
        const int xsum_cols = k / gpu::rotation_group(rot);
        std::set<const void*> xh_poison_ptrs;
        std::set<const void*> xsum_poison_ptrs;
        {
            std::vector<Array> xh_pool;
            std::vector<Array> xsum_pool;
            const std::vector<uint16_t> qnan_f16(size_t(rows) * k, 0x7e01u);
            const std::vector<uint32_t> qnan_f32(size_t(rows) * xsum_cols, 0x7fc01234u);
            for (int i = 0; i < 8; ++i) {
                xh_pool.push_back(mx::view(Array(qnan_f16.data(), {rows, k}, mx::uint16), mx::float16));
                xsum_pool.push_back(mx::view(Array(qnan_f32.data(), {rows, xsum_cols}, mx::uint32), mx::float32));
            }
            mx::eval(xh_pool);
            mx::eval(xsum_pool);
            mx::synchronize();
            for (const auto& a : xh_pool) xh_poison_ptrs.insert(a.data<void>());
            for (const auto& a : xsum_pool) xsum_poison_ptrs.insert(a.data<void>());
        }
        ScopedEnv env("VESPERFORGE_TRELLIS_ROT2048_VEC", "1");
        const auto got_pool = gpu::rotate(tr, x_base);
        mx::eval(got_pool);
        mx::synchronize();
        require(xh_poison_ptrs.count(got_pool[0].data<void>()) == 1u &&
                    xsum_poison_ptrs.count(got_pool[1].data<void>()) == 1u,
                "rot2048 must reuse qNaN poisoned output pool buffers");
        compare_outputs(got_pool, ref_pool, "rot2048 qNaN pool reuse");
    }

    // Fresh unevaluated lazy strided and negative-stride slices from independent factories.
    {
        std::vector<Bf> wide_data(size_t(rows) * 2 * k);
        for (auto& v : wide_data) v = Bf(float(int(rng() % 2047) - 1023) / 16384.0f);
        const Array wide(wide_data.data(), {rows, 2 * k}, mx::bfloat16);
        mx::eval(wide);

        auto make_strided = [&]() { return mx::slice(wide, {0, 0}, {rows, 2 * k}, {1, 2}); };
        auto make_neg = [&]() {
            return mx::slice(wide, {rows - 1, 2 * k - 1}, {-rows - 1, -2 * k - 1}, {-1, -2});
        };

        for (const bool neg : {false, true}) {
            const Array cand_x = neg ? make_neg() : make_strided();
            require(!cand_x.is_available() && cand_x.status() == Array::unscheduled &&
                        cand_x.shape(0) == rows && cand_x.shape(1) == k,
                    "rot2048 lazy slice must be unscheduled with expected shape before dispatch");
            std::vector<Array> got_lazy;
            std::vector<Array> ref_lazy;
            {
                ScopedEnv env("VESPERFORGE_TRELLIS_ROT2048_VEC", "1");
                got_lazy = gpu::rotate(tr, cand_x);
                mx::eval(got_lazy);
            }
            const Array ref_x = mx::contiguous(neg ? make_neg() : make_strided());
            {
                ScopedEnv env("VESPERFORGE_TRELLIS_ROT2048_VEC", "0");
                ref_lazy = gpu::rotate(tr, ref_x);
                mx::eval(ref_lazy);
            }
            compare_outputs(got_lazy, ref_lazy, neg ? "rot2048 lazy neg stride" : "rot2048 lazy strided");
        }
    }

    // RAII ScopedEnv positive hit increment, env=0 negative, and CPU single-factor negative.
    {
        std::vector<Bf> base_data(size_t(rows) * k);
        for (auto& v : base_data) v = Bf(float(int(rng() % 2047) - 1023) / 16384.0f);
        const Array x_base(base_data.data(), {rows, k}, mx::bfloat16);
        mx::eval(x_base);

        {
            ScopedEnv env("VESPERFORGE_TRELLIS_ROT2048_VEC", "1");
            const uint64_t before = gpu::rotate_2048_vec_hits.load(std::memory_order_relaxed);
            const auto out = gpu::rotate(tr, x_base);
            mx::eval(out);
            const uint64_t after = gpu::rotate_2048_vec_hits.load(std::memory_order_relaxed);
            require(after == before + 1u, "rot2048 env=1 must increment hit counter");
        }
        {
            ScopedEnv env("VESPERFORGE_TRELLIS_ROT2048_VEC", "0");
            const uint64_t before = gpu::rotate_2048_vec_hits.load(std::memory_order_relaxed);
            const auto out = gpu::rotate(tr, x_base);
            mx::eval(out);
            const uint64_t after = gpu::rotate_2048_vec_hits.load(std::memory_order_relaxed);
            require(after == before, "rot2048 env=0 must record zero hits");
        }
        {
            ScopedEnv env("VESPERFORGE_TRELLIS_ROT2048_VEC", "1");
            ScopedDefaultDevice cpu_dev(mx::Device::cpu);
            const uint64_t before = gpu::rotate_2048_vec_hits.load(std::memory_order_relaxed);
            const auto out = gpu::rotate(tr, x_base);
            mx::eval(out);
            const uint64_t after = gpu::rotate_2048_vec_hits.load(std::memory_order_relaxed);
            require(after == before, "rot2048 CPU default device must record zero hits");
        }
    }
    std::cout << "Trellis ROT=2048 vectorized 0-ULP guards passed\n";
}

void test_poisoned_padding() {
    static const auto poison = vf::metal_kernel(
        "trellis_poison_test", {}, {"out"}, "out[thread_position_in_grid.x] = as_type<half>(ushort(0x7fc0));");
    for (const auto& [k, rot] : {std::pair{1280, 256}, std::pair{5120, 1024}, std::pair{8192, 4096}}) {
        constexpr int rows = 5, n = 128;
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
            const auto seeded = poison({}, {{rows, k}}, {mx::float16}, {rows * k, 1, 1}, {128, 1, 1},
                                       {}, std::nullopt, false, mx::Device::gpu)[0];
            mx::eval(seeded);
            mx::synchronize();
            require(std::isnan(float(seeded.data<mx::float16_t>()[0])), "poison fixture must be NaN");
            poisoned_buffer = reinterpret_cast<uintptr_t>(seeded.data<mx::float16_t>());
        }
        const bool use_nax = mx::metal::is_nax_available() && gpu::prefill_tile_aligned(tr);
        const auto readout = gpu::rotate(tr, x);
        mx::eval(readout);
        require(reinterpret_cast<uintptr_t>(readout[0].data<mx::float16_t>()) == poisoned_buffer,
                "rotation must reuse the poisoned activation buffer");
        const auto actual = use_nax ? gpu::dense_prefill_nax(tr, readout, rows) : gpu::dense_prefill_exact(tr, x);
        mx::eval(actual);
        for (size_t i = 0; i < actual.size(); ++i) {
            require(std::isfinite(float(actual.data<Bf>()[i])), "poisoned prefill output must be finite");
        }
        equal_bits({actual.data<Bf>(), actual.size()}, {clean.data<Bf>(), clean.size()}, "poisoned prefill output");
    }
    std::cout << "NaN-poisoned FP16 pool reuse passed\n";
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
    const auto label = "NAX code=" + std::to_string(static_cast<int>(code)) + " N=" + std::to_string(n) +
                       " K=" + std::to_string(k) + " rot=" + std::to_string(rot);
    std::vector<Array> singles;
    for (int row = 0; row < max_rows; ++row) {
        singles.push_back(gpu::nax_rows(tr, mx::slice(x, {row, 0}, {row + 1, k})));
    }
    const auto scalar_all = gpu::dense_decode(tr, x);
    mx::eval(singles);
    mx::eval(scalar_all);
    std::vector<float> fx(k);
    for (int row = 0; row < max_rows; ++row) {
        const auto begin = values.begin() + size_t(row) * k;
        std::transform(begin, begin + k, fx.begin(), [](Bf value) { return float(value); });
        const auto expected = ref::project_h1(tr, bytes, fx);
        const auto got = std::span(singles[row].data<Bf>(), size_t(n));
        const auto scalar = std::span(scalar_all.data<Bf>() + size_t(row) * n, size_t(n));
        equal_bits(got, expected, label + " row=" + std::to_string(row) + " vs CPU project_h1");
        equal_bits(got, scalar, label + " row=" + std::to_string(row) + " vs scalar dense_decode");
    }
    for (int rows : widths) {
        const auto result = gpu::nax_rows(tr, mx::slice(x, {0, 0}, {rows, k}));
        mx::eval(result);
        for (int row = 0; row < rows; ++row) {
            const auto got = std::span(result.data<Bf>() + size_t(row) * n, n);
            equal_bits(got, {singles[row].data<Bf>(), size_t(n)},
                       label + " M=" + std::to_string(rows) + " row=" + std::to_string(row));
        }
    }
    std::cout << label << " M=1..17,20 100.0% 0-ULP vs scalar & CPU project_h1\n";
}

void test_nax_poisoned_pool(Shape shape) {
    const auto [n, k, rot] = shape;
    std::mt19937 rng(619);
    auto weights = make_weights(TrellisCode::T6, n, k, rot, rng);
    const auto& tr = *weights.trellis_linear("proj");
    const int splits = gpu::nax_nsplit(tr);
    const int xg = gpu::rotation_group(rot), xgroups = k / xg;
    for (int rows : {1, 2, 3, 4, 5, 6, 15}) {
        std::vector<Bf> values(size_t(rows) * k);
        for (auto& value : values) value = Bf(float(int(rng() % 2047) - 1023) / 16384.0f);
        const Array x(values.data(), {rows, k}, mx::bfloat16);
        const auto clean = gpu::nax_rows(tr, x);
        mx::eval(clean);
        mx::synchronize();
        const bool fused = gpu::nax_can_fuse_rotation_nsplit(tr, rows, splits);
        const auto label = "NAX poisoned pool K=" + std::to_string(k) + " rot=" + std::to_string(rot) +
                           " M=" + std::to_string(rows) + " NSPLIT=" + std::to_string(splits);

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
            if (splits > 1) {
                seed(gpu::nax_scratch_size(n, rows, splits, xgroups), uint32_t(0x7fc00000), float_buffers);
                seed(n / 128, uint32_t(0xdeadbeefu), float_buffers);
            }
            if (!fused) {
                seed(rows * k, uint16_t(0x7fc0), half_buffers);
                seed(rows * xgroups, uint32_t(0x7fc00000), float_buffers);
            }
            mx::synchronize();
        }
        const auto rotated = fused ? std::vector<Array>{} : gpu::rotate(tr, x);
        const auto output = gpu::nax_rows_tile_nsplit(tr, x, splits, rotated);
        mx::eval(output);
        mx::synchronize();
        const auto reused = [&](const auto* ptr, const std::vector<uintptr_t>& seeds) {
            return std::find(seeds.begin(), seeds.end(), reinterpret_cast<uintptr_t>(ptr)) != seeds.end();
        };
        require(reused(output[0].data<Bf>(), half_buffers), label + " output must reuse poisoned memory");
        if (splits == 1) {
            require(output.size() == 1u, label + " single-split must not allocate scratch");
        } else {
            require(output.size() == 2u, label + " multi-split must return scratch");
            require(reused(output[1].data<float>(), float_buffers), label + " scratch must reuse poisoned memory");
        }
        if (!fused) {
            require(reused(rotated[0].data<mx::float16_t>(), half_buffers), label + " FP16 rotation buffer reuse");
            require(reused(rotated[1].data<float>(), float_buffers), label + " FP32 rotation sum buffer reuse");
        }
        const auto got = std::span(output[0].data<Bf>(), output[0].size());
        for (const auto value : got) require(std::isfinite(float(value)), label + " finite output");
        equal_bits(got, {clean.data<Bf>(), clean.size()}, label);
    }
    std::cout << "NaN-poisoned NAX pool K=" << k << " rot=" << rot << " NSPLIT=" << splits
              << " M={1,2,3,4,5,6,15} passed\n";
}

void test_nax_prefill_poisoned_pool() {
    for (const Shape shape : {Shape{128, 1280, 256}, Shape{5120, 2304, 256}}) {
        const auto [n, k, rot] = shape;
        std::mt19937 rng(937u + uint32_t(n));
        auto weights = make_weights(TrellisCode::T6, n, k, rot, rng);
        const auto& tr = *weights.trellis_linear("proj");
        const int xgroups = k / gpu::rotation_group(rot);
        for (int rows : {17, 31, 33, 63, 65, 99}) {
            std::vector<Bf> values(size_t(rows) * k);
            for (auto& value : values) value = Bf(float(int(rng() % 2047) - 1023) / 16384.0f);
            const Array x(values.data(), {rows, k}, mx::bfloat16);
            const auto clean = gpu::dense_prefill_exact(tr, x);
            mx::eval(clean);
            mx::synchronize();
            const auto label = "NAX prefill poisoned pool N=" + std::to_string(n) +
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
                seed(size_t(rows) * xgroups, uint32_t(0x7fc00000), float_buffers);
                mx::synchronize();
            }
            const auto actual = gpu::dense_prefill_nax(tr, gpu::rotate(tr, x), rows);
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
        std::cout << "NaN-poisoned NAX prefill pool N=" << n << " K=" << k
                  << " M={17,31,33,63,65,99} 0-ULP passed\n";
    }
    for (const auto [n, k, rot, rows] : {std::array{1024, 1280, 256, 1025}, std::array{512, 2304, 256, 1533}}) {
        std::mt19937 rng(1937u + uint32_t(n));
        auto weights = make_weights(TrellisCode::T6, n, k, rot, rng);
        const auto& tr = *weights.trellis_linear("proj");
        const int xgroups = k / gpu::rotation_group(rot);
        std::vector<Bf> values(size_t(rows) * k);
        for (auto& value : values) value = Bf(float(int(rng() % 2047) - 1023) / 16384.0f);
        const Array x(values.data(), {rows, k}, mx::bfloat16);
        const auto clean = gpu::dense_prefill_exact(tr, x);
        mx::eval(clean);
        mx::synchronize();
        const auto label = "NAX prefill preunpack poisoned pool N=" + std::to_string(n) +
                           " K=" + std::to_string(k) + " M=" + std::to_string(rows);

        std::vector<uintptr_t> byte_buffers, half_buffers, float_buffers;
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
            seed(size_t(n) * size_t(k), uint8_t(0xffu), byte_buffers);
            seed(size_t(rows) * n, uint16_t(0x7fc0), half_buffers);
            seed(size_t(rows) * k, uint16_t(0x7fc0), half_buffers);
            seed(size_t(rows) * xgroups, uint32_t(0x7fc00000), float_buffers);
            mx::synchronize();
        }
        const uint64_t before_preunpack = gpu::nax_prefill_preunpack_calls;
        const auto actual = gpu::dense_prefill_nax(tr, gpu::rotate(tr, x), rows);
        mx::eval(actual);
        mx::synchronize();
        require(gpu::nax_prefill_preunpack_calls == before_preunpack + 1u,
                label + " must hit preunpack path");
        const auto reused = [&](const auto* ptr, const std::vector<uintptr_t>& seeds) {
            return std::find(seeds.begin(), seeds.end(), reinterpret_cast<uintptr_t>(ptr)) != seeds.end();
        };
        require(reused(actual.data<Bf>(), half_buffers), label + " output must reuse poisoned memory");
        const auto got = std::span(actual.data<Bf>(), actual.size());
        for (const auto value : got) require(std::isfinite(float(value)), label + " finite output");
        equal_bits(got, {clean.data<Bf>(), clean.size()}, label);
        std::cout << "NaN-poisoned NAX prefill preunpack pool N=" << n << " K=" << k
                  << " M=" << rows << " 0-ULP passed\n";
    }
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
            const uint64_t saved_grp_calls = gpu::nax_sibling_group_calls;
            const uint64_t saved_rot_calls = gpu::nax_shared_rotate_calls;
            const uint64_t saved_exact_calls = gpu::exact_prefill_calls;
            gpu::nax_rows_calls = 41u;
            gpu::nax_sibling_group_calls = 47u;
            gpu::nax_shared_rotate_calls = 51u;
            gpu::exact_prefill_calls = 53u;
            const auto stats = dsv41::prewarm_decode(model);
            require(gpu::nax_rows_calls == 41u, "prewarm_decode must restore trellis::nax_rows_calls");
            require(gpu::nax_sibling_group_calls == 47u,
                    "prewarm_decode must restore trellis::nax_sibling_group_calls");
            require(gpu::nax_shared_rotate_calls == 51u,
                    "prewarm_decode must restore trellis::nax_shared_rotate_calls");
            require(gpu::exact_prefill_calls == 53u, "prewarm_decode must restore trellis::exact_prefill_calls");
            gpu::nax_rows_calls = saved_calls;
            gpu::nax_sibling_group_calls = saved_grp_calls;
            gpu::nax_shared_rotate_calls = saved_rot_calls;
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

        for (const int rows : {1, 15, 16, 17}) {
            const bool expect_nax_rows = has_nax && rows <= gpu::nax_tile_rows;
            const bool expect_nax_prefill = has_nax && rows > gpu::nax_tile_rows;
            const auto before_rows = gpu::nax_rows_calls;
            const auto before_prefill = gpu::nax_prefill_calls;
            const auto exact = decode(rows, precision::exact);
            require(gpu::nax_rows_calls - before_rows == uint64_t(expect_nax_rows),
                    "exact decode Trellis NAX rows hits");
            require(gpu::nax_prefill_calls - before_prefill == uint64_t(expect_nax_prefill),
                    "exact decode Trellis NAX prefill hits");
            require(exact.shape() == mx::Shape{rows, n}, "decode readout shape");
            {
                const auto before_verify_rows = gpu::nax_rows_calls;
                const auto before_verify_prefill = gpu::nax_prefill_calls;
                const auto actual = decode(rows, verify);
                const auto label = "Trellis head N=" + std::to_string(n) + " M=" + std::to_string(rows) +
                                   " plan=" + std::to_string(verify);
                require(gpu::nax_rows_calls - before_verify_rows == uint64_t(expect_nax_rows),
                        label + " NAX rows hits");
                require(gpu::nax_prefill_calls - before_verify_prefill == uint64_t(expect_nax_prefill),
                        label + " NAX prefill hits");
                require(actual.shape() == exact.shape(), label + " readout shape");
                for (size_t i = 0; i < actual.size(); ++i) {
                    const float value = actual.data<float>()[i];
                    require(std::isfinite(value), label + " requires finite logits");
                    require(std::bit_cast<uint32_t>(value) == std::bit_cast<uint32_t>(exact.data<float>()[i]),
                            label + " 0-ULP readout parity");
                }
            }
        }
    }
    require(prewarm_dispatches[1] == prewarm_dispatches[0],
            "prewarm_decode must warm NAX row capacity buckets for all supported projections including N=128");
    std::cout << "Trellis decode readout routes at M={1,15,16,17} 0-ULP passed\n";
}

void test_nax_prefill(std::span<const TrellisCode> codes) {
    constexpr Shape full_code_shapes[] = {
        {128, 512, 128},
        {512, 512, 128},
        {2304, 5120, 1024},
        {5120, 2304, 256},
        {5120, 5120, 1024},
        {8192, 5120, 1024},
    };
    constexpr Shape wide_shapes[] = {
        {1280, 1280, 256},
        {4096, 1280, 256},
        {5120, 8192, 4096},
        {5120, 8192, 8192},
        {32768, 1280, 256},
    };
    std::vector<int> widths;
    for (int m = 1; m <= 32; ++m) widths.push_back(m);
    widths.insert(widths.end(), {33, 63, 64, 65, 128, 256});
    constexpr int check_rows[] = {0, 1, 4, 15, 16, 17, 30, 31, 32, 62, 63, 64, 127, 255};

    const auto run_shape = [&](TrellisCode code, Shape shape, std::span<const int> test_widths) {
        const auto [n, k, rot] = shape;
        std::mt19937 rng(1207u + static_cast<uint32_t>(code) * 31u + uint32_t(n) + uint32_t(k));
        auto weights = make_weights(code, n, k, rot, rng);
        const auto& tr = *weights.trellis_linear("proj");
        const int hi = test_widths.back();
        std::vector<Bf> bx(size_t(hi) * k);
        for (auto& value : bx) value = Bf(float(int(rng() % 2047) - 1023) / 16384.0f);
        const Array x(bx.data(), {hi, k}, mx::bfloat16);
        mx::eval({tr.words, tr.rscale, tr.signs_concat});
        const auto bytes = ref::unpack(tr);

        const auto scalar_ref = gpu::dense_prefill_exact(tr, x);
        mx::eval(scalar_ref);

        std::vector<std::pair<int, std::vector<Bf>>> cpu_refs;
        std::vector<float> fx(k);
        for (int row : check_rows) {
            if (row >= hi) break;
            for (int c = 0; c < k; ++c) fx[c] = float(bx[size_t(row) * k + c]);
            cpu_refs.emplace_back(row, ref::project_h1(tr, bytes, fx));
        }

        const auto label = "NAX prefill code=" + std::to_string(static_cast<int>(code)) +
                           " N=" + std::to_string(n) + " K=" + std::to_string(k) +
                           " rot=" + std::to_string(rot);
        for (int rows : test_widths) {
            const auto xw = mx::slice(x, {0, 0}, {rows, k});
            const auto out = gpu::dense_prefill_nax(tr, gpu::rotate(tr, xw), rows);
            mx::eval(out);
            require(out.shape() == mx::Shape{rows, n}, label + " M=" + std::to_string(rows) + " shape");
            const auto* ptr = out.data<Bf>();
            equal_bits({ptr, out.size()}, {scalar_ref.data<Bf>(), out.size()},
                       label + " M=" + std::to_string(rows) + " vs scalar dense_prefill_exact");
            for (const auto& [row, expected] : cpu_refs) {
                if (row >= rows) break;
                equal_bits({ptr + size_t(row) * n, size_t(n)}, expected,
                           label + " M=" + std::to_string(rows) + " row=" + std::to_string(row) + " vs CPU project_h1");
            }
        }
        std::cout << label << " M=";
        print_widths(test_widths);
        std::cout << " 100.0% 0-ULP\n";
    };

    for (const auto shape : full_code_shapes) {
        for (const auto code : codes) {
            if (shape.n <= 512) {
                run_shape(code, shape, widths);
            } else {
                constexpr int compact_widths[] = {1, 16, 17, 31, 32, 33, 63, 64, 65, 128, 256};
                run_shape(code, shape, compact_widths);
            }
        }
    }
    constexpr int wide_widths[] = {1, 16, 17, 32, 33, 64, 65, 128, 256};
    for (const auto shape : wide_shapes) {
        run_shape(TrellisCode::T2p5, shape, wide_widths);
    }
    // Verify M>=1024 pre-unpack and swizzled grid 0-ULP parity across all 7 codes and tail rows,
    // including a non-multiple-of-16 N-tile count (n_tiles=17) to exercise SWIZZLE=16 tail groups.
    {
        constexpr int long_widths[] = {1024, 1025, 2048, 4095, 4096};
        for (const Shape shape : {Shape{1024, 1280, 256}, Shape{2176, 1280, 256}, Shape{512, 2304, 256}}) {
            for (const auto code : codes) {
                const uint64_t before = gpu::nax_prefill_preunpack_calls;
                run_shape(code, shape, long_widths);
                require(gpu::nax_prefill_preunpack_calls - before == std::size(long_widths),
                        "NAX prefill preunpack dispatch count mismatch");
            }
        }
        // The dense projection geometries of the DeepSeek-V4.1 attention and shared expert.
        constexpr int tail_widths[] = {1027, 1533};
        for (const Shape shape : {Shape{1280, 5120, 1024}, Shape{512, 5120, 1024}, Shape{32768, 1280, 256},
                                  Shape{5120, 8192, 4096}, Shape{2304, 5120, 1024}, Shape{5120, 2304, 256}}) {
            for (const auto code : {TrellisCode::T3, TrellisCode::T4, TrellisCode::T6}) {
                const uint64_t before = gpu::nax_prefill_preunpack_calls;
                run_shape(code, shape, tail_widths);
                require(gpu::nax_prefill_preunpack_calls - before == std::size(tail_widths),
                        "dense projection tail rows must hit the preunpack path");
            }
        }
        constexpr int m2048_widths[] = {2048};
        run_shape(TrellisCode::T2p5, {512, 512, 128}, m2048_widths);
        run_shape(TrellisCode::T2p5, {5120, 5120, 1024}, m2048_widths);
        vf::TrellisLinearEntry oversized{
            TrellisCode::T6, 151936, 5120, 1024,
            Array(0), Array(0), Array(0), Array(0), Array(0),
        };
        require(!gpu::dense_prefill_uses_preunpack(oversized, 4096),
                "oversized >84 MiB matrix must skip preunpack");
    }
    test_nax_prefill_poisoned_pool();
    std::cout << "NAX prefill 100.0% 0-ULP passed (7 codes x 6 shapes M=1..256, 7 codes M=1024..4096 tail rows, 6 dense projections T3/T4/T6 M=1027,1533, 5 wide shapes T2p5, M=2048 T2p5 on 512x512 & 5120x5120, NaN pool)\n";
}

void test_nax_signed_zero_bits() {
    std::mt19937 rng(2026);
    auto weights = make_weights(TrellisCode::T4, 128, 512, 512, rng);
    const auto& tr = *weights.trellis_linear("proj");
    const auto bytes = ref::unpack(tr);
    for (int rows : {1, 4, 17}) {
        std::vector<Bf> zeros(size_t(rows) * 512, Bf(0.0f));
        for (int r = 0; r < rows; ++r) {
            if (r % 2 == 1) {
                std::fill_n(zeros.data() + size_t(r) * 512, 512, std::bit_cast<Bf>(uint16_t(0x8000u)));
            }
        }
        const Array x(zeros.data(), {rows, 512}, mx::bfloat16);
        const auto got_nax = gpu::nax_rows(tr, x);
        const auto got_prefill = gpu::dense_prefill_nax(tr, gpu::rotate(tr, x), rows);
        const auto got_scalar = rows <= gpu::decode_tile_rows
            ? gpu::dense_decode(tr, x) : gpu::dense_prefill_exact(tr, x);
        mx::eval({got_nax, got_prefill, got_scalar});
        std::vector<float> fx(512);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < 512; ++c) fx[c] = float(zeros[size_t(r) * 512 + c]);
            const auto cpu = ref::project_h1(tr, bytes, fx);
            equal_bits({got_nax.data<Bf>() + size_t(r) * 128, 128}, cpu,
                       "signed zero nax_rows M=" + std::to_string(rows) + " row=" + std::to_string(r));
            equal_bits({got_prefill.data<Bf>() + size_t(r) * 128, 128}, cpu,
                       "signed zero dense_prefill_nax M=" + std::to_string(rows) + " row=" + std::to_string(r));
            equal_bits({got_scalar.data<Bf>() + size_t(r) * 128, 128}, cpu,
                       "signed zero scalar M=" + std::to_string(rows) + " row=" + std::to_string(r));
        }
    }
    std::cout << "NAX signed-zero (+/-0.0) BF16 bit parity passed\n";
}

void test_nax_size_bounds() {
    // Pure metadata checks without allocating large matrices.
    require(gpu::nax_scratch_size_checked(5120, 16, 5, 10).has_value(),
            "normal multi-split scratch size must succeed");
    require(!gpu::nax_scratch_size_checked(1 << 20, 16, 2, 1024).has_value(),
            "int-overflowing scratch size must be rejected");
    require(!gpu::nax_scratch_size_checked(65536, 16, 2, 128).has_value(),
            "scratch size above 64M float cap must be rejected");
    vf::TrellisLinearEntry extreme{
        TrellisCode::T2, 128, 32896, 128,
        Array(0), Array(0), Array(0), Array(0), Array(0),
    };
    {
        ScopedEnv legacy("VESPERFORGE_TRELLIS_ADAPTIVE_NSPLIT", "0");
        require(!gpu::nax_rows_supported(extreme),
                "legacy extreme K=32896 rot=128 exceeding 32 KiB xsum_t TG SRAM must be rejected");
    }
    vf::TrellisLinearEntry wide_extreme{
        TrellisCode::T2, 65536, 33024, 128,
        Array(0), Array(0), Array(0), Array(0), Array(0),
    };
    require(!gpu::nax_rows_supported(wide_extreme),
            "wide extreme N=65536 K=33024 rot=128 exceeding TG SRAM must skip nax_rows");
    require(gpu::dense_prefill_nax_fallback(wide_extreme, 4),
            "wide extreme N=65536 K=33024 rot=128 M=4 must fall back to dense_prefill_nax");
    require(gpu::dense_prefill_nax_fallback(wide_extreme, 16),
            "wide extreme N=65536 K=33024 rot=128 M=16 must fall back to dense_prefill_nax");
    vf::TrellisLinearEntry normal_shape{
        TrellisCode::T2p5, 5120, 5120, 1024,
        Array(0), Array(0), Array(0), Array(0), Array(0),
    };
    require(!gpu::dense_prefill_nax_fallback(normal_shape, 16),
            "normal 5120x5120 shape must not trigger oversized-partial prefill fallback");
    std::cout << "NAX scratch overflow and TG SRAM size bounds passed\n";
}

void test_nax_rows(std::span<const TrellisCode> codes) {
    test_nax_size_bounds();
    for (int m = 1; m <= 16; ++m) {
        const int expected = m <= 1 ? 1 : m <= 3 ? 3 : m <= 6 ? 6 : 16;
        require(gpu::nax_row_bucket(m) == expected, "nax_row_bucket M=" + std::to_string(m));
    }
    require(gpu::nax_fuses_rotation(3, 2048, 512), "m_cap=3 kr=2048 must fuse rotation");
    require(!gpu::nax_fuses_rotation(4, 2048, 512), "m_cap=6 kr=2048 must use device rotation");
    require(!gpu::nax_fuses_rotation(6, 2048, 512), "m_cap=6 kr=2048 must use device rotation");
    // Verify legacy and adaptive nax_nsplit / nax_rows_supported.
    {
        std::mt19937 rng(777);
        {
            ScopedEnv legacy("VESPERFORGE_TRELLIS_ADAPTIVE_NSPLIT", "0");
            for (const auto& [shape, want_kr] : {
                     std::pair{Shape{128, 512, 128}, 512},
                     std::pair{Shape{128, 1024, 512}, 1024},
                     std::pair{Shape{128, 1280, 256}, 1280},
                     std::pair{Shape{128, 2048, 2048}, 2048},
                     std::pair{Shape{128, 2304, 256}, 2304},
                     std::pair{Shape{128, 5120, 1024}, 1024},
                     std::pair{Shape{128, 8192, 4096}, 2048},
                     std::pair{Shape{128, 8192, 8192}, 2048},
                     std::pair{Shape{5120, 2304, 256}, 2304},
                 }) {
                vf::TrellisLinearEntry tr{
                    TrellisCode::T2p5, shape.n, shape.k, shape.rot,
                    Array(0), Array(0), Array(0), Array(0), Array(0),
                };
                require(gpu::nax_split_k(tr) == want_kr, "legacy nax_split_k mismatch");
                require(gpu::nax_rows_supported(tr), "legacy nax_rows_supported must accept legal shapes");
            }
        }
        for (const auto& [shape, want_ns] : {
                 std::pair{Shape{24576, 2304, 256}, 1},
                 std::pair{Shape{129280, 5120, 1024}, 5},
                 std::pair{Shape{24576, 5120, 1024}, 5},
                 std::pair{Shape{5120, 8192, 4096}, 4},
                 std::pair{Shape{5120, 2304, 256}, 5},
                 std::pair{Shape{5120, 6656, 512}, 5},
                 std::pair{Shape{6144, 19968, 512}, 3},
                 std::pair{Shape{512, 5120, 1024}, 5},
                 std::pair{Shape{1536, 5120, 1024}, 5},
             }) {
            vf::TrellisLinearEntry tr{
                TrellisCode::T2p5, shape.n, shape.k, shape.rot,
                Array(0), Array(0), Array(0), Array(0), Array(0),
            };
            require(gpu::nax_nsplit(tr) == want_ns,
                    "adaptive nax_nsplit mismatch for N=" + std::to_string(shape.n) +
                        " K=" + std::to_string(shape.k));
            require(gpu::nax_rows_supported(tr), "adaptive nax_rows_supported must accept legal shapes");
        }
        // Repeated consecutive nax_rows calls (batched in one eval and sequential evals) must not
        // suffer stale atomic arrival counters or uninitialized scratch corruption.
        for (const Shape shape : {Shape{5120, 2304, 256}, Shape{2048, 5120, 1024}, Shape{5120, 8192, 4096}}) {
            auto w = make_weights(TrellisCode::T2p5, shape.n, shape.k, shape.rot, rng);
            const auto& tr = *w.trellis_linear("proj");
            for (const int rows : {1, 4}) {
                std::vector<Array> xs;
                std::vector<Array> refs;
                std::vector<Array> batched;
                xs.reserve(8);
                refs.reserve(8);
                batched.reserve(8);
                for (int iter = 0; iter < 8; ++iter) {
                    std::vector<Bf> vals(size_t(rows) * shape.k);
                    for (auto& v : vals) v = Bf(float(int(rng() % 2047) - 1023) / 16384.0f);
                    xs.emplace_back(vals.data(), mx::Shape{rows, shape.k}, mx::bfloat16);
                    refs.push_back(gpu::dense_decode(tr, xs.back()));
                    batched.push_back(gpu::nax_rows(tr, xs.back()));
                }
                mx::eval(refs);
                mx::eval(batched);
                for (int iter = 0; iter < 8; ++iter) {
                    equal_bits({batched[iter].data<Bf>(), batched[iter].size()},
                               {refs[iter].data<Bf>(), refs[iter].size()},
                               "batched consecutive nax_rows N=" + std::to_string(shape.n) +
                                   " K=" + std::to_string(shape.k) + " M=" + std::to_string(rows) +
                                   " iter=" + std::to_string(iter));
                    const auto seq = gpu::nax_rows(tr, xs[iter]);
                    mx::eval(seq);
                    equal_bits({seq.data<Bf>(), seq.size()},
                               {refs[iter].data<Bf>(), refs[iter].size()},
                               "sequential consecutive nax_rows N=" + std::to_string(shape.n) +
                                   " K=" + std::to_string(shape.k) + " M=" + std::to_string(rows) +
                                   " iter=" + std::to_string(iter));
                }
            }
        }
        std::cout << "NAX split_k (KR=2304) and consecutive atomic counter parity passed\n";
    }
    constexpr Shape shapes[] = {
        {128, 512, 128},
        {128, 1024, 512},
        {128, 1280, 256},
        {128, 2048, 2048},
        {128, 2304, 256},
        {128, 5120, 1024},
        {128, 8192, 4096},
        {128, 8192, 8192},
    };
    for (const auto shape : shapes) {
        for (const auto code : codes) test_nax_widths(code, shape);
    }
    for (const auto index : {2, 3, 4, 5, 7}) test_nax_poisoned_pool(shapes[index]);
    test_nax_poisoned_pool(Shape{5120, 5120, 1024});
    test_nax_signed_zero_bits();

    // Test NaxPairedSwigluPrimitive 0-ULP parity across shapes, same/diff isign, and rows 1..16.
    {
        std::mt19937 rng(919);
        for (const Shape shape : {Shape{256, 1280, 256}, Shape{256, 2304, 256},
                                  Shape{2304, 5120, 1024}, Shape{256, 4096, 2048}}) {
            for (const bool same_isign : {true, false}) {
                vf::Weights w;
                add_trellis_weights(w, "w1", TrellisCode::T2p5, shape.n, shape.k, shape.rot, rng);
                add_trellis_weights(w, "w3", TrellisCode::T2p5, shape.n, shape.k, shape.rot, rng);
                auto tr1 = *w.trellis_linear("w1");
                auto tr3 = *w.trellis_linear("w3");
                if (same_isign) {
                    tr3.isign = tr1.isign;
                    tr3.signs_concat = mx::concatenate({mx::reshape(tr1.isign, {shape.k / 32}),
                                                        mx::reshape(tr3.osign, {shape.n / 32})}, 0);
                }
                mx::eval({tr1.words, tr1.rscale, tr1.signs_concat,
                          tr3.words, tr3.rscale, tr3.signs_concat});
                require(gpu::same_input_signs(tr1, tr3) == same_isign, "same_input_signs mismatch");
                for (const int rows : {1, 2, 4, 6, 8, 16}) {
                    std::vector<Bf> bx(size_t(rows) * shape.k);
                    for (auto& v : bx) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
                    const Array x(bx.data(), {rows, shape.k}, mx::bfloat16);
                    for (const float limit : {0.0f, 7.0f}) {
                        const uint64_t before = gpu::nax_paired_swiglu_calls;
                        const auto got = gpu::project_paired_swiglu(tr1, tr3, x, limit);
                        require(got.has_value(), "project_paired_swiglu must dispatch");
                        require(gpu::nax_paired_swiglu_calls > before, "nax_paired_swiglu_calls must increment");
                        const auto g = gpu::dense_decode(tr1, x);
                        const auto u = gpu::dense_decode(tr3, x);
                        const auto ref = vf::dsv41::swiglu_clamped_bf16(g, u, limit, mx::bfloat16);
                        mx::eval({*got, ref});
                        equal_bits({got->data<Bf>(), got->size()}, {ref.data<Bf>(), ref.size()},
                                   "paired_swiglu N=" + std::to_string(shape.n) +
                                       " K=" + std::to_string(shape.k) +
                                       " rot=" + std::to_string(shape.rot) +
                                       " same=" + std::to_string(same_isign) +
                                       " M=" + std::to_string(rows) +
                                       " lim=" + std::to_string(int(limit)));
                    }
                }
            }
        }
        // Single-split (NSPLIT == 1) paired SwiGLU coverage: fused (K=rot=512) and device-rotated (K=8704, rot=512, rows=8).
        struct SingleSplitCase {
            Shape shape;
            int rows;
            bool expect_fused;
        };
        {
            ScopedEnv legacy("VESPERFORGE_TRELLIS_ADAPTIVE_NSPLIT", "0");
            for (const SingleSplitCase& tc : {SingleSplitCase{Shape{256, 512, 512}, 4, true},
                                              SingleSplitCase{Shape{256, 512, 512}, 6, true},
                                              SingleSplitCase{Shape{256, 512, 512}, 8, false},
                                              SingleSplitCase{Shape{256, 8704, 512}, 8, false}}) {
                for (const bool same_isign : {true, false}) {
                    vf::Weights w;
                    add_trellis_weights(w, "w1", TrellisCode::T2p5, tc.shape.n, tc.shape.k, tc.shape.rot, rng);
                    add_trellis_weights(w, "w3", TrellisCode::T2p5, tc.shape.n, tc.shape.k, tc.shape.rot, rng);
                    auto tr1 = *w.trellis_linear("w1");
                    auto tr3 = *w.trellis_linear("w3");
                    if (same_isign) {
                        tr3.isign = tr1.isign;
                        tr3.signs_concat = mx::concatenate({mx::reshape(tr1.isign, {tc.shape.k / 32}),
                                                            mx::reshape(tr3.osign, {tc.shape.n / 32})}, 0);
                    }
                    mx::eval({tr1.words, tr1.rscale, tr1.signs_concat,
                              tr3.words, tr3.rscale, tr3.signs_concat});
                    require(gpu::nax_split_k(tr1) == tc.shape.k, "single-split case must use kr == K");
                    require(gpu::nax_can_fuse_rotation_nsplit(tr1, tc.rows, 1) == tc.expect_fused,
                            "single-split case fused flag mismatch");
                    require(gpu::same_input_signs(tr1, tr3) == same_isign, "single-split same_input_signs mismatch");
                    std::vector<Bf> bx(size_t(tc.rows) * tc.shape.k);
                    for (auto& v : bx) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
                    const Array x(bx.data(), {tc.rows, tc.shape.k}, mx::bfloat16);
                    for (const float limit : {0.0f, 7.0f}) {
                        const uint64_t before = gpu::nax_paired_swiglu_calls;
                        const auto got = gpu::project_paired_swiglu(tr1, tr3, x, limit);
                        require(got.has_value(), "single-split project_paired_swiglu must dispatch");
                        require(gpu::nax_paired_swiglu_calls > before, "single-split nax_paired_swiglu_calls must increment");
                        const auto g = gpu::dense_decode(tr1, x);
                        const auto u = gpu::dense_decode(tr3, x);
                        const auto ref = vf::dsv41::swiglu_clamped_bf16(g, u, limit, mx::bfloat16);
                        mx::eval({*got, ref});
                        equal_bits({got->data<Bf>(), got->size()}, {ref.data<Bf>(), ref.size()},
                                   "paired_swiglu_s1 N=" + std::to_string(tc.shape.n) +
                                       " K=" + std::to_string(tc.shape.k) +
                                       " rot=" + std::to_string(tc.shape.rot) +
                                       " same=" + std::to_string(same_isign) +
                                       " M=" + std::to_string(tc.rows) +
                                       " lim=" + std::to_string(int(limit)));
                    }
                }
            }
        }

        // Lazy (unevaluated) broadcast, transpose, and slice regression tests for fused rotation inputs.
        {
            for (const Shape shape : {Shape{256, 512, 512}, Shape{256, 1280, 256}}) {
                vf::Weights w;
                add_trellis_weights(w, "w1", TrellisCode::T2p5, shape.n, shape.k, shape.rot, rng);
                add_trellis_weights(w, "w3", TrellisCode::T2p5, shape.n, shape.k, shape.rot, rng);
                auto tr1 = *w.trellis_linear("w1");
                auto tr3 = *w.trellis_linear("w3");
                tr3.isign = tr1.isign;
                tr3.signs_concat = mx::concatenate({mx::reshape(tr1.isign, {shape.k / 32}),
                                                    mx::reshape(tr3.osign, {shape.n / 32})}, 0);
                mx::eval({tr1.words, tr1.rscale, tr1.signs_concat,
                          tr3.words, tr3.rscale, tr3.signs_concat});

                std::vector<Bf> row1(size_t(shape.k));
                for (auto& v : row1) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
                const Array x_row(row1.data(), {1, shape.k}, mx::bfloat16);
                const Array x_bcast = mx::broadcast_to(x_row, {4, shape.k});

                std::vector<Bf> cols(size_t(shape.k) * 4);
                for (auto& v : cols) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
                const Array x_col(cols.data(), {shape.k, 4}, mx::bfloat16);
                const Array x_trans = mx::transpose(x_col);

                std::vector<Bf> wide(size_t(4) * (shape.k + 64));
                for (auto& v : wide) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
                const Array x_wide(wide.data(), {4, shape.k + 64}, mx::bfloat16);
                const Array x_slice = mx::slice(x_wide, {0, 32}, {4, shape.k + 32});

                for (const auto& [name, x_lazy] : std::vector<std::pair<std::string, Array>>{
                         {"bcast", x_bcast}, {"trans", x_trans}, {"slice", x_slice}}) {
                    // Do NOT eval x_lazy before calling nax_rows / project_paired_swiglu.
                    const auto got_lin = gpu::nax_rows(tr1, x_lazy);
                    const auto ref_lin = gpu::dense_decode(tr1, mx::contiguous(x_lazy));
                    const auto got_sw = gpu::project_paired_swiglu(tr1, tr3, x_lazy, 7.0f);
                    require(got_sw.has_value(), "lazy " + name + " project_paired_swiglu must dispatch");
                    const auto ref_sw = vf::dsv41::swiglu_clamped_bf16(
                        ref_lin, gpu::dense_decode(tr3, mx::contiguous(x_lazy)), 7.0f, mx::bfloat16);
                    mx::eval({got_lin, ref_lin, *got_sw, ref_sw});
                    equal_bits({got_lin.data<Bf>(), got_lin.size()}, {ref_lin.data<Bf>(), ref_lin.size()},
                               "lazy_" + name + "_nax_rows K=" + std::to_string(shape.k));
                    equal_bits({got_sw->data<Bf>(), got_sw->size()}, {ref_sw.data<Bf>(), ref_sw.size()},
                               "lazy_" + name + "_paired_swiglu K=" + std::to_string(shape.k));
                }
            }
        }
        std::cout << "NAX paired w1/w3+SwiGLU 0-ULP parity passed\n";
    }
}

void test_t6_dense_split_k() {
    static const auto poison_u32 = vf::metal_kernel(
        "trellis_t6_poison_u32", {}, {"out"}, "out[thread_position_in_grid.x] = 0x7FFF7FFFu;");
    std::mt19937 rng(9813);
    for (const Shape shape : {Shape{1280, 5120, 1024}, {512, 5120, 1024}, {32768, 1280, 256},
                              {5120, 8192, 4096}, {5120, 2304, 256}}) {
        const auto [n, k, rot] = shape;
        auto weights = make_weights(TrellisCode::T6, n, k, rot, rng);
        const auto& tr = *weights.trellis_linear("proj");
        require(!gpu::nax_t6_split_k(tr, 17, false), "T6 dense split requires one row tile");
        for (int rows = 1; rows <= 16; ++rows) {
            const bool split = n != 32768 && (k != 8192 || rows <= 10 || vf::device_gpu_cores() > 32);
            require((gpu::nax_t6_split_k(tr, rows, false) != 0) == split, "T6 dense split policy");
            std::vector<Bf> values(size_t(rows) * k);
            for (auto& v : values) v = Bf(float(int(rng() % 2047) - 1023) / 64.0f);
            const Array x(values.data(), {rows, k}, mx::bfloat16);
            const auto expected = gpu::dense_decode(tr, x);
            mx::eval(x, expected, tr.words, tr.rscale, tr.signs_concat);
            mx::synchronize();
            const bool wide_rotation = n == 5120 && k == 8192 && rot == 4096;
            std::set<const void*> poison_buffers;
            if (wide_rotation) {
                // Leave only poisoned buffers for xh, xsum, partial and y in the cache.
                mx::clear_cache();
                const int segs = k / gpu::rotation_group(rot);
                std::vector<Array> poison;
                for (const int words : {rows * k / 2, rows * segs, segs * rows * n, rows * n / 2}) {
                    poison.push_back(poison_u32({}, {{words}}, {mx::uint32}, {words, 1, 1}, {256, 1, 1},
                                                {}, std::nullopt, false, mx::Device::gpu)[0]);
                }
                mx::eval(poison);
                mx::synchronize();
                for (const auto& p : poison) poison_buffers.insert(p.data<uint32_t>());
            }
            const auto actual = wide_rotation ? gpu::nax_t6_rows(tr, x, 1024) : gpu::project_linear(tr, x);
            if (wide_rotation) {
                const Array partial = actual.inputs()[0];
                const Array xh = partial.inputs()[2], xsum = partial.inputs()[3];
                mx::eval(actual);
                mx::synchronize();
                const std::set<const void*> used{xh.data<void>(), xsum.data<void>(), partial.data<void>(),
                                                 actual.data<void>()};
                require(used == poison_buffers,
                        "T6 dense must reuse all four poisoned buffers at rows=" + std::to_string(rows));
            }
            const auto routed = gpu::project_linear(tr, x);
            mx::eval(actual, routed);
            for (size_t i = 0; i < actual.size(); ++i) {
                require(std::isfinite(float(actual.data<Bf>()[i])),
                        "T6 dense qNaN-poisoned output must be finite");
            }
            equal_bits({actual.data<Bf>(), actual.size()}, {expected.data<Bf>(), expected.size()},
                       "T6 dense N=" + std::to_string(n) + " K=" + std::to_string(k) +
                           " rows=" + std::to_string(rows));
            equal_bits({routed.data<Bf>(), routed.size()}, {expected.data<Bf>(), expected.size()},
                       "T6 routed N=" + std::to_string(n) + " K=" + std::to_string(k) +
                           " rows=" + std::to_string(rows));
        }
    }
    std::cout << "T6 dense split-K 0-ULP and qNaN pool poisoning parity passed\n";
}

void test_t6_paired_swiglu_split_k() {
    constexpr int n = 2304, k = 5120, rot = 1024;
    constexpr float limit = 10.0f;
    std::mt19937 rng(5191);
    vf::Weights weights;
    add_trellis_weights(weights, "w1", TrellisCode::T6, n, k, rot, rng);
    add_trellis_weights(weights, "w3", TrellisCode::T6, n, k, rot, rng);
    const auto& w1 = *weights.trellis_linear("w1");
    auto w3 = *weights.trellis_linear("w3");
    w3.isign = w1.isign;
    w3.signs_concat = mx::concatenate({mx::reshape(w1.isign, {k / 32}),
                                       mx::reshape(w3.osign, {n / 32})});
    mx::eval({w1.signs_concat, w3.signs_concat});
    require(gpu::same_input_signs(w1, w3) && gpu::nax_split_k(w1) < k,
            "T6 paired SwiGLU needs shared input signs and split K");
    require(!gpu::nax_t6_split_k(w1, 17, true), "T6 paired split requires one row tile");
    for (int rows = 1; rows <= 16; ++rows) {
        require(gpu::nax_t6_split_k(w1, rows, true) == 512, "T6 paired split policy");
        std::vector<Array> actual, expected;
        // Queue independent projections together to exercise scratch lifetimes.
        for (int i = 0; i < 3; ++i) {
            std::vector<Bf> values(size_t(rows) * k);
            for (auto& v : values) v = Bf(float(int(rng() % 2047) - 1023) / 64.0f);
            const Array x(values.data(), {rows, k}, mx::bfloat16);
            const auto paired = gpu::project_paired_swiglu(w1, w3, x, limit);
            require(paired.has_value(), "T6 paired SwiGLU must dispatch");
            actual.push_back(*paired);
            expected.push_back(vf::dsv41::swiglu_clamped_bf16(
                gpu::dense_decode(w1, x), gpu::dense_decode(w3, x), limit, mx::bfloat16));
        }
        mx::eval(actual);
        mx::eval(expected);
        for (size_t i = 0; i < actual.size(); ++i) {
            equal_bits({actual[i].data<Bf>(), actual[i].size()},
                       {expected[i].data<Bf>(), expected[i].size()},
                       "T6 paired SwiGLU rows=" + std::to_string(rows) + " batch=" + std::to_string(i));
        }
    }
    std::cout << "T6 paired SwiGLU split-K 0-ULP parity passed\n";
}

void test_rotate_8192_vectorized_guards() {
    constexpr int rot = 8192;
    std::mt19937 rng(81921);
    auto set_env = [](const char* v) {
        if (v) setenv("VESPERFORGE_TRELLIS_ROT8192_VEC", v, 1);
        else unsetenv("VESPERFORGE_TRELLIS_ROT8192_VEC");
    };
    const char* prev_env = std::getenv("VESPERFORGE_TRELLIS_ROT8192_VEC");
    const bool had_prev = prev_env != nullptr;
    const std::string prev_str = prev_env ? prev_env : "";
    struct EnvRestore {
        bool had;
        std::string val;
        mx::Device dev;
        ~EnvRestore() {
            mx::set_default_device(dev);
            if (had) setenv("VESPERFORGE_TRELLIS_ROT8192_VEC", val.c_str(), 1);
            else unsetenv("VESPERFORGE_TRELLIS_ROT8192_VEC");
        }
    } restore{had_prev, prev_str, mx::default_device()};

    auto cmp_pair = [](const std::vector<Array>& a, const std::vector<Array>& b, const std::string& tag) {
        Array a0 = mx::contiguous(a[0]), b0 = mx::contiguous(b[0]);
        Array a1 = mx::contiguous(a[1]), b1 = mx::contiguous(b[1]);
        mx::eval({a0, b0, a1, b1});
        mx::synchronize();
        require(a0.nbytes() == b0.nbytes() &&
                    std::memcmp(a0.data<void>(), b0.data<void>(), a0.nbytes()) == 0,
                tag + " xh 0-ULP mismatch");
        require(a1.nbytes() == b1.nbytes() &&
                    std::memcmp(a1.data<void>(), b1.data<void>(), a1.nbytes()) == 0,
                tag + " xsum 0-ULP mismatch");
    };

    for (const int k : {8192, 16384}) {
        vf::Weights weights;
        add_trellis_weights(weights, "rot8192", TrellisCode::T2p5, 128, k, rot, rng);
        const auto& tr = *weights.trellis_linear("rot8192");

        for (const mx::Dtype dt : {mx::bfloat16, mx::float32}) {
            constexpr int rows = 4;
            std::vector<float> host(static_cast<size_t>(rows) * static_cast<size_t>(k), 0.0f);
            const float ext_vals[6] = {256.0f, -256.0f, 1e-4f, -1e-4f, 0.0f, -0.0f};
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < k; ++c) {
                    const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(c);
                    if (r == 0) host[idx] = ext_vals[c % 6];
                    else if (r == 1) host[idx] = -0.0f;
                    else if (r == 2 && c == 19) host[idx] = std::numeric_limits<float>::quiet_NaN();
                    else host[idx] = static_cast<float>(int(rng() % 2047) - 1023) / 128.0f;
                }
            }
            Array x_f32(host.data(), {rows, k}, mx::float32);
            Array x = (dt == mx::float32) ? x_f32 : mx::astype(x_f32, dt);
            mx::eval(x);

            set_env("0");
            const uint64_t b0 = gpu::rotate_8192_vec_hits.load(std::memory_order_relaxed);
            auto ref = gpu::rotate(tr, x);
            mx::eval(ref);
            require(gpu::rotate_8192_vec_hits.load(std::memory_order_relaxed) == b0,
                    "ROT=8192 env=0 must record 0 hits");

            set_env("1");
            const uint64_t b1 = gpu::rotate_8192_vec_hits.load(std::memory_order_relaxed);
            auto got = gpu::rotate(tr, x);
            mx::eval(got);
            require(gpu::rotate_8192_vec_hits.load(std::memory_order_relaxed) == b1 + 1u,
                    "ROT=8192 env=1 must increment hit counter");
            cmp_pair(got, ref, "rot8192 K=" + std::to_string(k));

            // Non-qNaN rows (0 and 1) must be 100% finite.
            Array fin_xh = mx::slice(got[0], {0, 0}, {2, k});
            Array fin_xs = mx::slice(got[1], {0, 0}, {2, k / 512});
            mx::eval({fin_xh, fin_xs});
            require(mx::all(mx::isfinite(fin_xh)).item<bool>() &&
                        mx::all(mx::isfinite(fin_xs)).item<bool>(),
                    "ROT=8192 finite extreme and -0.0 rows must stay finite");

            if (k == 8192) {
                // 1D offset-by-1 unaligned reshape.
                const int nelem = rows * k;
                Array cat = mx::concatenate({mx::zeros({1}, dt), mx::reshape(x, {nelem})}, 0);
                mx::eval(cat);
                Array un = mx::reshape(mx::slice(cat, {1}, {1 + nelem}), {rows, k});
                mx::eval(un);
                const size_t align_mod = (dt == mx::float32) ? 16u : 8u;
                require(un.flags().row_contiguous &&
                            (reinterpret_cast<uintptr_t>(un.data<void>()) % align_mod) != 0u,
                        "ROT=8192 offset-by-1 must be row_contiguous and unaligned");
                const uint64_t bu = gpu::rotate_8192_vec_hits.load(std::memory_order_relaxed);
                auto got_u = gpu::rotate(tr, un);
                mx::eval(got_u);
                require(gpu::rotate_8192_vec_hits.load(std::memory_order_relaxed) == bu + 1u,
                        "ROT=8192 unaligned must increment hit counter");
                cmp_pair(got_u, ref, "rot8192 unaligned");

                // True lazy strided slice.
                Array wide = mx::concatenate({x, x}, 1);
                mx::eval(wide);
                Array lazy = mx::slice(wide, {0, 0}, {rows, k});
                require(!lazy.is_available(), "ROT=8192 lazy slice must be unevaluated");
                const uint64_t bl = gpu::rotate_8192_vec_hits.load(std::memory_order_relaxed);
                auto got_l = gpu::rotate(tr, lazy);
                mx::eval(got_l);
                require(gpu::rotate_8192_vec_hits.load(std::memory_order_relaxed) == bl + 1u,
                        "ROT=8192 lazy strided must increment hit counter");
                cmp_pair(got_l, ref, "rot8192 lazy strided");
            }
        }

        // Empty rows early return must not increment hit counter.
        set_env("1");
        const uint64_t be = gpu::rotate_8192_vec_hits.load(std::memory_order_relaxed);
        auto empty_out = gpu::rotate(tr, mx::zeros({0, k}, mx::bfloat16));
        mx::eval(empty_out);
        require(empty_out[0].shape(0) == 0 &&
                    gpu::rotate_8192_vec_hits.load(std::memory_order_relaxed) == be,
                "ROT=8192 empty rows must return empty with 0 hits");

        // CPU default device negative guard.
        mx::set_default_device(mx::Device::cpu);
        const uint64_t bc = gpu::rotate_8192_vec_hits.load(std::memory_order_relaxed);
        auto cpu_out = gpu::rotate(tr, mx::zeros({1, k}, mx::bfloat16));
        mx::eval(cpu_out);
        require(gpu::rotate_8192_vec_hits.load(std::memory_order_relaxed) == bc,
                "ROT=8192 CPU default device must record 0 hits");
        mx::set_default_device(mx::Device::gpu);
    }
    std::cout << "ROT=8192 vectorized 0-ULP guards passed\n";
}

} // namespace

void test_rms_norm_rotate_512_0ulp_and_guards() {
    constexpr int K = 1536, N = 128, ROT = 512;
    const float eps = 1e-6f;
    std::mt19937 rng(314159);
    auto weights = make_weights(TrellisCode::T4, N, K, ROT, rng);
    const auto& tr = *weights.trellis_linear("proj");

    std::vector<float> w_host(K);
    for (int i = 0; i < K; ++i) w_host[static_cast<size_t>(i)] = 0.6f + 0.001f * static_cast<float>(i % 256);
    const Array w_bf16 = mx::astype(Array(w_host.data(), {K}, mx::float32), mx::bfloat16);
    mx::eval(w_bf16);

    auto memcmp_eq = [](const Array& a, const Array& b, const std::string& label) {
        require(a.shape() == b.shape() && a.dtype() == b.dtype(), label + " shape/dtype mismatch");
        const Array ac = mx::contiguous(a);
        const Array bc = mx::contiguous(b);
        mx::eval(ac, bc);
        mx::synchronize();
        require(std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0,
                label + " bitwise mismatch");
    };

    // 1. 0-ULP parity on rows=17, 33 with positive weights, -0.0, and qNaN (rows > 16 gate).
    {
        ScopedEnv en("VESPERFORGE_DSV41_FUSED_Q_NORM_ROT512", "1");
        for (int rows : {17, 33}) {
            std::vector<float> x_host(static_cast<size_t>(rows) * K);
            for (size_t i = 0; i < x_host.size(); ++i) {
                x_host[i] = static_cast<float>(static_cast<int>(i % 41) - 20) * 0.125f;
            }
            x_host[0] = -0.0f;
            x_host[static_cast<size_t>(K) + 1u] = std::numeric_limits<float>::quiet_NaN();
            x_host[x_host.size() - 1] = -0.0f;
            const Array x = mx::astype(Array(x_host.data(), {rows, K}, mx::float32), mx::bfloat16);
            mx::eval(x);

            const uint64_t h0 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
            const auto fused = gpu::rms_norm_rotate_512(tr, x, w_bf16, eps);
            require(gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == h0 + 1u,
                    "rms_norm_rot512 env=1 must increment hits");

            const Array ref_norm = vf::dsv41::rms_norm(x, w_bf16, eps);
            const auto ref_rot = gpu::rotate(tr, ref_norm);
            memcmp_eq(fused[2], ref_norm, "rms_norm_rot512 normed rows=" + std::to_string(rows));
            memcmp_eq(fused[0], ref_rot[0], "rms_norm_rot512 xh rows=" + std::to_string(rows));
            memcmp_eq(fused[1], ref_rot[1], "rms_norm_rot512 xsum rows=" + std::to_string(rows));

            // Production dispatch entry: Trellis entry hits +1, null (non-Trellis) entry hits +0.
            if (mx::metal::is_nax_available()) {
                const auto fused_no_norm = gpu::rms_norm_rotate_512<false>(tr, x, w_bf16, eps);
                require(fused_no_norm.size() == 2u, "rms_norm_rotate_512<false> must return 2 arrays");
                memcmp_eq(fused_no_norm[0], ref_rot[0], "rms_norm_rot512<false> xh rows=" + std::to_string(rows));
                memcmp_eq(fused_no_norm[1], ref_rot[1], "rms_norm_rot512<false> xsum rows=" + std::to_string(rows));

                const uint64_t hd0 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
                auto dispatched = gpu::try_rms_norm_project_512(&tr, nullptr, x, w_bf16, eps, true);
                require(dispatched.has_value() && dispatched->normed.has_value() && !dispatched->sibling.has_value(),
                        "try_rms_norm_project_512 must dispatch with normed when requested");
                require(gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == hd0 + 1u,
                        "try_rms_norm_project_512 trellis must increment hits");
                const Array ref_proj = gpu::dense_prefill_nax(tr, ref_rot, rows);
                memcmp_eq(*dispatched->normed, ref_norm, "dispatched normed rows=" + std::to_string(rows));
                memcmp_eq(dispatched->primary, ref_proj, "dispatched proj rows=" + std::to_string(rows));

                auto no_norm = gpu::try_rms_norm_project_512(&tr, nullptr, x, w_bf16, eps, false);
                require(no_norm.has_value() && !no_norm->normed.has_value() && !no_norm->sibling.has_value(),
                        "try_rms_norm_project_512 must omit dead normed when not needed");
                memcmp_eq(no_norm->primary, ref_proj, "dispatched no-norm proj rows=" + std::to_string(rows));

                const uint64_t he0 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
                auto non_trellis = gpu::try_rms_norm_project_512(nullptr, nullptr, x, w_bf16, eps, false);
                require(!non_trellis.has_value(), "try_rms_norm_project_512 must skip non-trellis");
                require(gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == he0,
                        "try_rms_norm_project_512 non-trellis zero hits");
            }
        }

        // Single-target fusion starts at four rows.
        for (int small_rows : {0, 1, 3}) {
            const Array x_small = small_rows == 0
                ? mx::zeros({0, K}, mx::bfloat16)
                : mx::astype(mx::random::normal({small_rows, K}, mx::float32, mx::random::key(7300 + small_rows)),
                             mx::bfloat16);
            mx::eval(x_small);
            const uint64_t hs0 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
            auto res = gpu::try_rms_norm_project_512(&tr, nullptr, x_small, w_bf16, eps, false);
            require(!res.has_value(), "rms_norm_rot512 must reject empty or unpaired narrow rows");
            require(gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == hs0,
                    "rms_norm_rot512 rows < 4 zero hits");
        }

        // Sibling reuse, 1D 4-byte offset()==4u slice, same/diff signs & codes, and row-isolated poison.
        if (mx::metal::is_nax_available()) {
            auto w_sib_same = make_weights(TrellisCode::T4, 256, K, ROT, rng);
            auto w_sib_t3 = make_weights(TrellisCode::T3, 256, K, ROT, rng);
            auto w_sib_diff = make_weights(TrellisCode::T4, 256, K, ROT, rng);
            vf::TrellisLinearEntry sib_same = *w_sib_same.trellis_linear("proj");
            sib_same.isign = tr.isign;
            sib_same.signs_concat = mx::concatenate({mx::flatten(tr.isign), mx::flatten(sib_same.osign)}, 0);
            vf::TrellisLinearEntry sib_t3 = *w_sib_t3.trellis_linear("proj");
            sib_t3.isign = tr.isign;
            sib_t3.signs_concat = mx::concatenate({mx::flatten(tr.isign), mx::flatten(sib_t3.osign)}, 0);
            const auto& sib_diff = *w_sib_diff.trellis_linear("proj");
            mx::eval({sib_same.signs_concat, sib_t3.signs_concat, sib_diff.signs_concat});
            require(gpu::same_input_signs(tr, sib_same) && gpu::same_input_signs(tr, sib_t3),
                    "sibling same_input_signs setup");
            require(!gpu::same_input_signs(tr, sib_diff), "sibling diff_input_signs setup");

            constexpr int single_n = 24576;
            const auto single_weights = make_weights(TrellisCode::T3, single_n, K, ROT, rng);
            const auto& single = *single_weights.trellis_linear("proj");

            for (int rows = 1; rows <= gpu::nax_tile_rows; ++rows) {
                std::vector<Bf> narrow_bits(static_cast<size_t>(rows) * K + 2u);
                for (size_t j = 2; j < narrow_bits.size(); ++j) {
                    narrow_bits[j] = Bf(float(int(j % 41) - 20) / 16.0f);
                }
                narrow_bits[2] = std::bit_cast<Bf>(uint16_t{0x0001});
                narrow_bits[3] = std::bit_cast<Bf>(uint16_t{0x8000});
                narrow_bits[4] = Bf(0.0f);
                if (rows > 1) narrow_bits[2 + K] = std::bit_cast<Bf>(uint16_t{0x7fc0});
                if (rows > 2) narrow_bits[2 + 2 * K] = std::bit_cast<Bf>(uint16_t{0x7f80});
                if (rows > 3) narrow_bits[2 + 3 * K] = std::bit_cast<Bf>(uint16_t{0xff80});
                const Array flat(narrow_bits.data(), {static_cast<int>(narrow_bits.size())}, mx::bfloat16);
                const Array x = mx::reshape(mx::slice(flat, {2}, {static_cast<int>(narrow_bits.size())}), {rows, K});
                mx::eval(x);
                require(x.flags().row_contiguous && x.offset() == 4u &&
                            (reinterpret_cast<uintptr_t>(x.data<uint8_t>()) & 15u) == 4u,
                        "narrow input must retain its 4-byte slice offset");
                const auto normed = vf::dsv41::rms_norm(x, w_bf16, eps);
                if (rows >= 4) {
                    const auto reference = gpu::nax_rows(single, normed);
                    for (const bool emit_normed : {false, true}) {
                        const auto hits = gpu::rms_norm_rot512_hits.load();
                        const auto fused = gpu::try_rms_norm_project_512(
                            &single, nullptr, x, w_bf16, eps, emit_normed);
                        const auto label = "single narrow projection rows=" + std::to_string(rows);
                        require(fused && !fused->sibling && fused->normed.has_value() == emit_normed,
                                label + " dispatch and normed output");
                        require(gpu::rms_norm_rot512_hits.load() == hits + 1,
                                label + " fusion count");
                        if (emit_normed) memcmp_eq(*fused->normed, normed, label + " normed parity");
                        memcmp_eq(fused->primary, reference, label + " parity");

                        // Rows 1..3 contain qNaN and infinities. All other rows must stay finite,
                        // including row 0 with a BF16 subnormal and negative zero.
                        const auto output = mx::contiguous(fused->primary);
                        mx::eval(output);
                        for (int r = 0; r < rows; ++r) {
                            if (r >= 1 && r <= 3) continue;
                            const auto* row = output.data<Bf>() + size_t(r) * single_n;
                            require(std::all_of(row, row + single_n, [](Bf value) {
                                return std::isfinite(static_cast<float>(value));
                            }), label + " non-finite value in a clean row");
                        }
                    }
                }
                const std::array<const vf::TrellisLinearEntry*, 2> pair{&tr, &sib_same};
                const auto stock = gpu::project_siblings(pair, normed);
                for (const bool emit_normed : {false, true}) {
                    const auto hits = gpu::rms_norm_rot512_hits.load();
                    const auto groups = gpu::nax_sibling_group_calls;
                    const auto fused = gpu::try_rms_norm_project_512(&tr, &sib_same, x, w_bf16, eps, emit_normed);
                    require(fused && fused->sibling && fused->normed.has_value() == emit_normed,
                            "narrow sibling dispatch and normed output guard");
                    require(gpu::rms_norm_rot512_hits.load() == hits + 1 &&
                                gpu::nax_sibling_group_calls == groups + 1,
                            "narrow sibling projection must launch both custom kernels");
                    if (emit_normed) memcmp_eq(*fused->normed, normed, "narrow normed parity");
                    memcmp_eq(fused->primary, stock[0], "narrow wq_b parity rows=" + std::to_string(rows));
                    memcmp_eq(*fused->sibling, stock[1], "narrow indexer parity rows=" + std::to_string(rows));
                }
            }

            // 1D flat 4-byte slice (offset()==4u) + row-isolated poison (qNaN, +-Inf, 0x0001, -0.0) across rows={18, 24, 31, 32}.
            for (const int rows : {18, 24, 31, 32}) {
                std::vector<uint16_t> flat_bits(static_cast<size_t>(rows) * K + 2u, 0u);
                for (int r = 0; r < rows; ++r) {
                    for (int c = 0; c < K; ++c) {
                        const float v = static_cast<float>(((r * 37 + c * 13) % 41) - 20) * 0.0625f;
                        flat_bits[2u + static_cast<size_t>(r) * K + static_cast<size_t>(c)] =
                            std::bit_cast<uint16_t>(Bf(v));
                    }
                }
                // Poison rows 1, 2, 3, 4; keep row 0 and rows >= 5 finite & clean.
                flat_bits[2u + 1u * K + 3u] = 0x7fc0u; // qNaN
                flat_bits[2u + 2u * K + 5u] = 0x7f80u; // +Inf
                flat_bits[2u + 3u * K + 7u] = 0xff80u; // -Inf
                flat_bits[2u + 4u * K + 9u] = 0x0001u; // bf16 min subnormal
                flat_bits[2u + 4u * K + 11u] = 0x8000u; // -0.0
                const Array flat_buf(reinterpret_cast<const Bf*>(flat_bits.data()),
                                     {static_cast<int>(flat_bits.size())}, mx::bfloat16);
                const Array x_off4 = mx::reshape(
                    mx::slice(flat_buf, {2}, {static_cast<int>(flat_bits.size())}), {rows, K});
                mx::eval(x_off4);
                require(x_off4.offset() == 4u &&
                            (reinterpret_cast<uintptr_t>(x_off4.data<uint8_t>()) % 16u) == 4u,
                        "1D flat 4B slice must have offset() == 4u and 4B-misaligned pointer");

                const Array ref_norm = vf::dsv41::rms_norm(x_off4, w_bf16, eps);
                const std::array<const vf::TrellisLinearEntry*, 2> pair_same{&tr, &sib_same};
                const auto ref_same = gpu::project_siblings(pair_same, ref_norm);

                const uint64_t g0 = gpu::nax_sibling_group_calls;
                const uint64_t h0 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
                auto got_same = gpu::try_rms_norm_project_512(&tr, &sib_same, x_off4, w_bf16, eps, false);
                require(got_same.has_value() && !got_same->normed.has_value() && got_same->sibling.has_value(),
                        "same-sign sibling must omit normed and produce both outputs");
                require(gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == h0 + 1u,
                        "same-sign sibling must fire 1 rms_norm_rot512");
                if (rows <= gpu::nax_group_max_rows) {
                    require(gpu::nax_sibling_group_calls == g0 + 1u,
                            "rows=18..31 same-code sibling must stack into 1 NaxRowsGroupPrimitive");
                } else {
                    require(gpu::nax_sibling_group_calls == g0,
                            "rows>=32 same-code sibling must use prefill path");
                }
                memcmp_eq(got_same->primary, ref_same[0], "fused q_norm same-sign primary rows=" + std::to_string(rows));
                memcmp_eq(*got_same->sibling, ref_same[1], "fused q_norm same-sign sibling rows=" + std::to_string(rows));

                // Verify poisoned rows 1..3 never contaminate healthy rows 0, 4 (subnormal/-0.0), and 5..rows-1.
                const Array primary_c = mx::contiguous(got_same->primary);
                const Array sibling_c = mx::contiguous(*got_same->sibling);
                mx::eval(primary_c, sibling_c);
                for (int r = 0; r < rows; ++r) {
                    if (r >= 1 && r <= 3) continue;
                    for (int c = 0; c < N; ++c) {
                        require(std::isfinite(static_cast<float>(primary_c.data<Bf>()[static_cast<size_t>(r) * N + c])),
                                "fused q_norm primary healthy row contaminated by poison");
                    }
                    for (int c = 0; c < 256; ++c) {
                        require(std::isfinite(static_cast<float>(sibling_c.data<Bf>()[static_cast<size_t>(r) * 256 + c])),
                                "fused q_norm sibling healthy row contaminated by poison");
                    }
                }

                // Mixed-code (T4 + T3) same-sign sibling: shares single rotation without group launch.
                if (rows == 24) {
                    const std::array<const vf::TrellisLinearEntry*, 2> pair_t3{&tr, &sib_t3};
                    const auto ref_t3 = gpu::project_siblings(pair_t3, ref_norm);
                    const uint64_t gm0 = gpu::nax_sibling_group_calls;
                    auto got_t3 = gpu::try_rms_norm_project_512(&tr, &sib_t3, x_off4, w_bf16, eps, false);
                    require(got_t3.has_value() && !got_t3->normed.has_value() && got_t3->sibling.has_value(),
                            "mixed-code same-sign sibling must share rotation and omit normed");
                    require(gpu::nax_sibling_group_calls == gm0,
                            "mixed-code sibling must not launch NaxRowsGroupPrimitive");
                    memcmp_eq(got_t3->primary, ref_t3[0], "fused q_norm mixed-code primary rows=24");
                    memcmp_eq(*got_t3->sibling, ref_t3[1], "fused q_norm mixed-code sibling rows=24");

                    // Different-sign sibling: emits normed for downstream fallback, sibling is nullopt.
                    auto got_diff = gpu::try_rms_norm_project_512(&tr, &sib_diff, x_off4, w_bf16, eps, false);
                    require(got_diff.has_value() && got_diff->normed.has_value() && !got_diff->sibling.has_value(),
                            "different-sign sibling must emit normed and leave sibling empty");
                    memcmp_eq(*got_diff->normed, ref_norm, "fused q_norm diff-sign normed 0-ULP");
                    memcmp_eq(got_diff->primary, gpu::dense_prefill_nax(tr, gpu::rotate(tr, ref_norm), rows),
                              "fused q_norm diff-sign primary 0-ULP");
                }
            }
        }
    }

    // 2. env=0 negative, 3. True lazy transpose negative, 4. Direct CPU negative (via dispatch entry).
    const Array x_contig = mx::astype(mx::random::normal({17, K}, mx::float32, mx::random::key(7302)), mx::bfloat16);
    const Array x_base_t = mx::astype(mx::random::normal({K, 17}, mx::float32, mx::random::key(7303)), mx::bfloat16);
    mx::eval(x_contig, x_base_t);
    mx::synchronize();

    {
        ScopedEnv dis("VESPERFORGE_DSV41_FUSED_Q_NORM_ROT512", "0");
        const uint64_t h0 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
        auto res = gpu::try_rms_norm_project_512(&tr, nullptr, x_contig, w_bf16, eps, false);
        require(!res.has_value(), "rms_norm_rot512 env=0 must return nullopt");
        require(gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == h0,
                "rms_norm_rot512 env=0 zero hits");
    }
    {
        ScopedEnv en("VESPERFORGE_DSV41_FUSED_Q_NORM_ROT512", "1");
        if (mx::metal::is_nax_available()) {
            const uint64_t hp0 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
            auto pos = gpu::try_rms_norm_project_512(&tr, nullptr, x_contig, w_bf16, eps, false);
            require(pos.has_value(), "rms_norm_rot512 contig must dispatch");
            require(gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == hp0 + 1u,
                    "rms_norm_rot512 contig must increment hits");
        }
        const Array x_lazy_t = mx::transpose(x_base_t, {1, 0});
        require(x_lazy_t.status() == Array::unscheduled, "rms_norm_rot512 lazy_t unscheduled");
        const uint64_t h0 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
        auto neg = gpu::try_rms_norm_project_512(&tr, nullptr, x_lazy_t, w_bf16, eps, false);
        require(!neg.has_value(), "rms_norm_rot512 lazy_t must return nullopt");
        require(gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == h0,
                "rms_norm_rot512 lazy_t zero hits");
        const Array ref_t = vf::dsv41::rms_norm(x_lazy_t, w_bf16, eps);
        const Array ref_c = vf::dsv41::rms_norm(mx::contiguous(mx::transpose(x_base_t, {1, 0})), w_bf16, eps);
        memcmp_eq(ref_t, ref_c, "rms_norm_rot512 lazy_t fallback parity");
    }
    {
        ScopedEnv en("VESPERFORGE_DSV41_FUSED_Q_NORM_ROT512", "1");
        ScopedDefaultDevice cpu_dev(mx::Device::cpu);
        const uint64_t h0 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
        auto neg = gpu::try_rms_norm_project_512(&tr, nullptr, x_contig, w_bf16, eps, false);
        require(!neg.has_value(), "rms_norm_rot512 CPU device must return nullopt");
        require(gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == h0,
                "rms_norm_rot512 CPU zero hits");
        const Array cpu_norm = vf::dsv41::rms_norm(x_contig, w_bf16, eps);
        const Array cpu_stock = vf::dsv41::rms_norm_stock(x_contig, w_bf16, eps);
        memcmp_eq(cpu_norm, cpu_stock, "rms_norm_rot512 CPU fallback parity");
    }
    std::cout << "Trellis RMSNorm + ROT=512 fused 0-ULP guards passed\n";
}

void test_adaptive_nsplit_and_sibling_stacking() {
    if (!mx::metal::is_nax_available()) return;
    std::mt19937 rng(7036);

    // 1. Adaptive NSPLIT 0-ULP parity across uneven K-splits, real NSPLIT==1 wide matrix,
    //    and narrow high-split, plus cross-width W=1..8 consistency vs dense_decode and legacy.
    {
        for (const Shape shape : {Shape{512, 6656, 512}, Shape{5120, 2304, 256},
                                  Shape{24576, 2304, 256}, Shape{1536, 5120, 1024}}) {
            auto weights = make_weights(TrellisCode::T4, shape.n, shape.k, shape.rot, rng);
            const auto& tr = *weights.trellis_linear("proj");
            if (shape.n == 24576 && shape.k == 2304) {
                require(gpu::nax_nsplit(tr) == 1, "wide N=24576 K=2304 rot=256 must exercise NSPLIT==1");
            }
            std::vector<Bf> bx(size_t(8) * shape.k);
            for (auto& v : bx) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
            const Array x8(bx.data(), {8, shape.k}, mx::bfloat16);
            mx::eval({tr.words, tr.rscale, tr.signs_concat, x8});

            std::vector<Array> singles;
            singles.reserve(8);
            for (int r = 0; r < 8; ++r) {
                singles.push_back(gpu::project_linear(tr, mx::slice(x8, {r, 0}, {r + 1, shape.k})));
            }
            mx::eval(singles);
            for (int rows : {1, 2, 4, 8}) {
                const Array xm = mx::slice(x8, {0, 0}, {rows, shape.k});
                const uint64_t r0 = gpu::nax_rows_calls;
                const Array got = gpu::project_linear(tr, xm);
                require(gpu::nax_rows_calls == r0 + 1u, "project_linear must hit nax_rows_calls");
                const Array ref = gpu::dense_decode(tr, xm);
                Array legacy(0.0f);
                {
                    ScopedEnv dis("VESPERFORGE_TRELLIS_ADAPTIVE_NSPLIT", "0");
                    legacy = gpu::project_linear(tr, xm);
                }
                mx::eval({got, ref, legacy});
                equal_bits({got.data<Bf>(), got.size()}, {ref.data<Bf>(), ref.size()},
                           "adaptive_nsplit vs dense_decode N=" + std::to_string(shape.n) +
                               " K=" + std::to_string(shape.k) + " M=" + std::to_string(rows));
                equal_bits({got.data<Bf>(), got.size()}, {legacy.data<Bf>(), legacy.size()},
                           "adaptive_nsplit vs legacy N=" + std::to_string(shape.n) +
                               " K=" + std::to_string(shape.k) + " M=" + std::to_string(rows));
                for (int r = 0; r < rows; ++r) {
                    equal_bits({got.data<Bf>() + size_t(r) * shape.n, size_t(shape.n)},
                               {singles[static_cast<size_t>(r)].data<Bf>(), size_t(shape.n)},
                               "adaptive_nsplit width parity N=" + std::to_string(shape.n) +
                                   " M=" + std::to_string(rows) + " r=" + std::to_string(r));
                }
            }
        }
    }

    // 2. Mixed-code sibling subgroup stacking (T4 q/k/v + T3 g on uneven K=6656) across all m_cap
    //    bucket boundaries M in {1,2,3,4,5,6,7,8,15,16,17}, compared against independent dense_decode
    //    and CPU ref::project_h1.
    {
        constexpr int k = 6656, rot = 512;
        vf::Weights w;
        add_trellis_weights(w, "q", TrellisCode::T4, 512, k, rot, rng);
        add_trellis_weights(w, "k", TrellisCode::T4, 256, k, rot, rng);
        add_trellis_weights(w, "v", TrellisCode::T4, 256, k, rot, rng);
        add_trellis_weights(w, "g", TrellisCode::T3, 256, k, rot, rng);
        auto tr_q = *w.trellis_linear("q");
        auto tr_k = *w.trellis_linear("k");
        auto tr_v = *w.trellis_linear("v");
        auto tr_g = *w.trellis_linear("g");
        for (auto* tr : {&tr_k, &tr_v, &tr_g}) {
            tr->isign = tr_q.isign;
            tr->signs_concat = mx::concatenate({mx::reshape(tr_q.isign, {k / 32}),
                                                mx::reshape(tr->osign, {tr->n / 32})}, 0);
        }
        mx::eval({tr_q.words, tr_q.rscale, tr_q.signs_concat,
                  tr_k.words, tr_k.rscale, tr_k.signs_concat,
                  tr_v.words, tr_v.rscale, tr_v.signs_concat,
                  tr_g.words, tr_g.rscale, tr_g.signs_concat});
        const std::array<const vf::TrellisLinearEntry*, 4> sibs{&tr_q, &tr_k, &tr_v, &tr_g};
        std::array<std::vector<uint8_t>, 4> cpu_bytes{
            ref::unpack(tr_q), ref::unpack(tr_k), ref::unpack(tr_v), ref::unpack(tr_g)};

        for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17}) {
            std::vector<Bf> bx(size_t(rows) * k);
            for (auto& v : bx) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
            const Array x(bx.data(), {rows, k}, mx::bfloat16);
            mx::eval(x);
            const uint64_t rot_before = gpu::nax_shared_rotate_calls;
            const uint64_t grp_before = gpu::nax_sibling_group_calls;
            const uint64_t rows_before = gpu::nax_rows_calls;
            const auto got = gpu::project_siblings(sibs, x);
            if (rows <= gpu::nax_tile_rows) {
                require(gpu::nax_sibling_group_calls == grp_before + 1u,
                        "T4 q/k/v subgroup must stack into one NAX group launch");
                require(gpu::nax_rows_calls == rows_before + 1u,
                        "T3 g singleton must dispatch one nax_rows call");
                const bool expect_fused = gpu::nax_fuses_rotation(rows, 512, 512);
                require(gpu::nax_shared_rotate_calls == rot_before + uint64_t(!expect_fused),
                        "rot=512 sibling group must fuse when it fits TG SRAM and share rotation otherwise");
            } else {
                require(gpu::nax_shared_rotate_calls == rot_before + 1u,
                        "prefill mixed-code siblings must share one rotation");
            }
            std::vector<Array> refs;
            refs.reserve(4);
            for (const auto* e : sibs) {
                if (rows <= gpu::decode_tile_rows) {
                    refs.push_back(gpu::dense_decode(*e, x));
                } else {
                    std::vector<Array> chunks;
                    for (int s = 0; s < rows; s += gpu::decode_tile_rows) {
                        chunks.push_back(gpu::dense_decode(
                            *e, mx::slice(x, {s, 0}, {std::min(s + gpu::decode_tile_rows, rows), k})));
                    }
                    refs.push_back(mx::concatenate(chunks, 0));
                }
            }
            mx::eval(got);
            mx::eval(refs);
            for (size_t i = 0; i < 4; ++i) {
                equal_bits({got[i].data<Bf>(), got[i].size()}, {refs[i].data<Bf>(), refs[i].size()},
                           "mixed_code_siblings vs dense_decode idx=" + std::to_string(i) +
                               " M=" + std::to_string(rows));
            }
            if (rows == 4) {
                std::vector<float> fx(k);
                for (int r = 0; r < rows; ++r) {
                    const auto begin = bx.begin() + size_t(r) * k;
                    std::transform(begin, begin + k, fx.begin(), [](Bf v) { return float(v); });
                    const auto single = gpu::project_siblings(sibs, mx::slice(x, {r, 0}, {r + 1, k}));
                    mx::eval(single);
                    for (size_t i = 0; i < 4; ++i) {
                        const int n_i = sibs[i]->n;
                        const auto cpu = ref::project_h1(*sibs[i], cpu_bytes[i], fx);
                        equal_bits({got[i].data<Bf>() + size_t(r) * n_i, size_t(n_i)}, cpu,
                                   "mixed_code_siblings vs CPU project_h1 idx=" + std::to_string(i));
                        equal_bits({got[i].data<Bf>() + size_t(r) * n_i, size_t(n_i)},
                                   {single[i].data<Bf>(), size_t(n_i)},
                                   "mixed_code_siblings W=1..4 parity idx=" + std::to_string(i));
                    }
                }
            }
        }

        // 2b. Device-rotated shared-rotation mixed-code siblings (rot=1024, K=5120, M=8 where fused exceeds TG SRAM).
        {
            constexpr int k1024 = 5120, rot1024 = 1024;
            vf::Weights w1024;
            add_trellis_weights(w1024, "q", TrellisCode::T4, 512, k1024, rot1024, rng);
            add_trellis_weights(w1024, "k", TrellisCode::T4, 256, k1024, rot1024, rng);
            add_trellis_weights(w1024, "idx", TrellisCode::T3, 256, k1024, rot1024, rng);
            auto tr_q2 = *w1024.trellis_linear("q");
            auto tr_k2 = *w1024.trellis_linear("k");
            auto tr_i2 = *w1024.trellis_linear("idx");
            for (auto* tr : {&tr_k2, &tr_i2}) {
                tr->isign = tr_q2.isign;
                tr->signs_concat = mx::concatenate({mx::reshape(tr_q2.isign, {k1024 / 32}),
                                                    mx::reshape(tr->osign, {tr->n / 32})}, 0);
            }
            mx::eval({tr_q2.words, tr_q2.rscale, tr_q2.signs_concat,
                      tr_k2.words, tr_k2.rscale, tr_k2.signs_concat,
                      tr_i2.words, tr_i2.rscale, tr_i2.signs_concat});
            const std::array<const vf::TrellisLinearEntry*, 3> sibs2{&tr_q2, &tr_k2, &tr_i2};
            std::vector<Bf> bx8(size_t(8) * k1024);
            for (auto& v : bx8) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
            const Array x8(bx8.data(), {8, k1024}, mx::bfloat16);
            mx::eval(x8);
            const uint64_t r0 = gpu::nax_shared_rotate_calls;
            const uint64_t g0 = gpu::nax_sibling_group_calls;
            const auto got = gpu::project_siblings(sibs2, x8);
            require(gpu::nax_shared_rotate_calls == r0 + 1u,
                    "M=8 rot=1024 mixed-code siblings must share one device rotation");
            require(gpu::nax_sibling_group_calls == g0 + 1u,
                    "M=8 rot=1024 T4 q/k subgroup must stack into one NAX group launch");
            std::vector<Array> refs;
            for (const auto* e : sibs2) {
                refs.push_back(mx::concatenate(
                    {gpu::dense_decode(*e, mx::slice(x8, {0, 0}, {6, k1024})),
                     gpu::dense_decode(*e, mx::slice(x8, {6, 0}, {8, k1024}))}, 0));
            }
            mx::eval(got);
            mx::eval(refs);
            for (size_t i = 0; i < 3; ++i) {
                equal_bits({got[i].data<Bf>(), got[i].size()}, {refs[i].data<Bf>(), refs[i].size()},
                           "mixed_code_rot1024_m8 vs dense_decode idx=" + std::to_string(i));
            }
        }

        // 2c. Real NSPLIT==1 NaxRowsGroupPrimitive (N0=12288, N1=12288, K=2304, rot=256) fused + device.
        {
            constexpr int k1 = 2304, rot1 = 256;
            vf::Weights ws1;
            add_trellis_weights(ws1, "a", TrellisCode::T3, 12288, k1, rot1, rng);
            add_trellis_weights(ws1, "b", TrellisCode::T3, 12288, k1, rot1, rng);
            auto tr_a = *ws1.trellis_linear("a");
            auto tr_b = *ws1.trellis_linear("b");
            tr_b.isign = tr_a.isign;
            tr_b.signs_concat = mx::concatenate({mx::reshape(tr_a.isign, {k1 / 32}),
                                                 mx::reshape(tr_b.osign, {tr_b.n / 32})}, 0);
            mx::eval({tr_a.words, tr_a.rscale, tr_a.signs_concat,
                      tr_b.words, tr_b.rscale, tr_b.signs_concat});
            require(gpu::nax_nsplit_legacy(tr_a) == 1 &&
                        gpu::nax_nsplit_for(tr_a.n + tr_b.n, k1, 256, rot1) == 1,
                    "wide N0+N1=24576 K=2304 rot=256 group must exercise NSPLIT==1");
            const std::array<const vf::TrellisLinearEntry*, 2> s1_sibs{&tr_a, &tr_b};
            for (int rows : {1, 4, 8}) {
                std::vector<Bf> bx(size_t(rows) * k1);
                for (auto& v : bx) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
                const Array x(bx.data(), {rows, k1}, mx::bfloat16);
                mx::eval(x);
                const uint64_t g0 = gpu::nax_sibling_group_calls;
                const auto got = gpu::project_siblings(s1_sibs, x);
                require(gpu::nax_sibling_group_calls == g0 + 1u,
                        "NSPLIT==1 wide sibling group must launch NaxRowsGroupPrimitive");
                std::vector<Array> refs;
                for (const auto* e : s1_sibs) {
                    if (rows <= gpu::decode_tile_rows) {
                        refs.push_back(gpu::dense_decode(*e, x));
                    } else {
                        refs.push_back(mx::concatenate(
                            {gpu::dense_decode(*e, mx::slice(x, {0, 0}, {6, k1})),
                             gpu::dense_decode(*e, mx::slice(x, {6, 0}, {rows, k1}))}, 0));
                    }
                }
                mx::eval(got);
                mx::eval(refs);
                for (size_t i = 0; i < 2; ++i) {
                    equal_bits({got[i].data<Bf>(), got[i].size()}, {refs[i].data<Bf>(), refs[i].size()},
                               "nax_group_nsplit1 idx=" + std::to_string(i) + " M=" + std::to_string(rows));
                }
            }
        }

        // 2d. PARTS==4 and parts==5 (>4 chunking: 4-part group + 1 singleton) same-code siblings.
        {
            constexpr int k4 = 2304, rot4 = 256;
            vf::Weights w5;
            std::vector<vf::TrellisLinearEntry> es;
            es.reserve(5);
            for (int i = 0; i < 5; ++i) {
                const std::string nm = "p" + std::to_string(i);
                add_trellis_weights(w5, nm, TrellisCode::T4, 128 * (1 + (i % 2)), k4, rot4, rng);
                es.push_back(*w5.trellis_linear(nm));
            }
            for (int i = 1; i < 5; ++i) {
                es[static_cast<size_t>(i)].isign = es[0].isign;
                es[static_cast<size_t>(i)].signs_concat = mx::concatenate(
                    {mx::reshape(es[0].isign, {k4 / 32}),
                     mx::reshape(es[static_cast<size_t>(i)].osign, {es[static_cast<size_t>(i)].n / 32})}, 0);
            }
            for (auto& e : es) mx::eval({e.words, e.rscale, e.signs_concat});
            const std::array<const vf::TrellisLinearEntry*, 4> p4{&es[0], &es[1], &es[2], &es[3]};
            const std::array<const vf::TrellisLinearEntry*, 5> p5{&es[0], &es[1], &es[2], &es[3], &es[4]};
            for (int rows : {2, 8}) {
                std::vector<Bf> bx(size_t(rows) * k4);
                for (auto& v : bx) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
                const Array x(bx.data(), {rows, k4}, mx::bfloat16);
                mx::eval(x);
                const uint64_t g0 = gpu::nax_sibling_group_calls;
                const auto got4 = gpu::project_siblings(p4, x);
                require(gpu::nax_sibling_group_calls == g0 + 1u, "PARTS==4 must launch one group");
                const uint64_t g1 = gpu::nax_sibling_group_calls;
                const uint64_t r1 = gpu::nax_rows_calls;
                const auto got5 = gpu::project_siblings(p5, x);
                require(gpu::nax_sibling_group_calls == g1 + 1u && gpu::nax_rows_calls == r1 + 1u,
                        "parts==5 must chunk into one 4-part group + one singleton");
                std::vector<Array> refs;
                for (const auto* e : p5) {
                    refs.push_back(rows <= gpu::decode_tile_rows
                        ? gpu::dense_decode(*e, x)
                        : mx::concatenate({gpu::dense_decode(*e, mx::slice(x, {0, 0}, {6, k4})),
                                           gpu::dense_decode(*e, mx::slice(x, {6, 0}, {rows, k4}))}, 0));
                }
                mx::eval(got4);
                mx::eval(got5);
                mx::eval(refs);
                for (size_t i = 0; i < 4; ++i) {
                    equal_bits({got4[i].data<Bf>(), got4[i].size()}, {refs[i].data<Bf>(), refs[i].size()},
                               "parts4 idx=" + std::to_string(i) + " M=" + std::to_string(rows));
                }
                for (size_t i = 0; i < 5; ++i) {
                    equal_bits({got5[i].data<Bf>(), got5[i].size()}, {refs[i].data<Bf>(), refs[i].size()},
                               "parts5 idx=" + std::to_string(i) + " M=" + std::to_string(rows));
                }
            }
        }

        // 2e. Row isolation with qNaN / +/-Inf in row 0, finite rows with -0.0 and subnormal in 1..M-1
        //     across fused (M=4) and direct device-half (M=8) NaxRowsGroupPrimitive + uneven NSPLIT.
        {
            const Bf subnormal_bf = std::bit_cast<Bf>(uint16_t(0x0001u));
            const Bf neg_zero_bf = std::bit_cast<Bf>(uint16_t(0x8000u));
            for (int rows : {4, 8}) {
                std::vector<Bf> bx(size_t(rows) * k);
                for (size_t idx = 0; idx < bx.size(); ++idx) {
                    bx[idx] = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
                }
                bx[0] = Bf(std::numeric_limits<float>::quiet_NaN());
                bx[1] = Bf(std::numeric_limits<float>::infinity());
                bx[2] = Bf(-std::numeric_limits<float>::infinity());
                bx[size_t(k) + 0] = neg_zero_bf;
                bx[size_t(k) + 1] = subnormal_bf;
                bx[size_t(2) * k + 3] = neg_zero_bf;
                const Array x(bx.data(), {rows, k}, mx::bfloat16);
                mx::eval(x);
                const auto got = gpu::project_siblings(sibs, x);
                mx::eval(got);
                for (int r = 1; r < rows; ++r) {
                    const auto single = gpu::project_siblings(sibs, mx::slice(x, {r, 0}, {r + 1, k}));
                    mx::eval(single);
                    for (size_t i = 0; i < 4; ++i) {
                        const int n_i = sibs[i]->n;
                        const auto row_span = std::span(got[i].data<Bf>() + size_t(r) * n_i, size_t(n_i));
                        for (const auto v : row_span) {
                            require(std::isfinite(float(v)),
                                    "row-isolation special-value finite check idx=" + std::to_string(i));
                        }
                        equal_bits(row_span, {single[i].data<Bf>(), size_t(n_i)},
                                   "row-isolation special-value parity M=" + std::to_string(rows) +
                                       " r=" + std::to_string(r) + " idx=" + std::to_string(i));
                    }
                }
            }
        }

        // 2f. NaN-poisoned allocator pool reuse on NaxRowsGroupPrimitive.
        {
            constexpr int rows = 8;
            std::vector<Bf> bx(size_t(rows) * k);
            for (auto& v : bx) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
            const Array x(bx.data(), {rows, k}, mx::bfloat16);
            mx::eval(x);
            const auto clean = gpu::project_siblings(sibs, x);
            mx::eval(clean);
            mx::synchronize();
            const int n_total = tr_q.n + tr_k.n + tr_v.n;
            const int s_total = k / rot;
            const size_t scratch_floats = size_t(n_total) * size_t(rows) * size_t(s_total);
            {
                std::vector<mx::allocator::Data> seeded;
                auto& allocator = mx::allocator::allocator();
                const auto seed = [&]<typename Bits>(size_t count, Bits bits) {
                    size_t old_cache;
                    do {
                        old_cache = mx::get_cache_memory();
                        auto data = mx::allocator::malloc(count * sizeof(Bits));
                        auto buffer = data.buffer();
                        auto* ptr = static_cast<Bits*>(buffer.raw_ptr());
                        std::fill_n(ptr, allocator.size(buffer) / sizeof(Bits), bits);
                        seeded.push_back(std::move(data));
                    } while (mx::get_cache_memory() < old_cache);
                };
                seed(scratch_floats, uint32_t(0x7fc00000u));
                seed(size_t(rows) * size_t(tr_q.n), uint16_t(0x7fc0u));
                mx::synchronize();
            }
            const auto actual = gpu::project_siblings(sibs, x);
            mx::eval(actual);
            mx::synchronize();
            for (size_t i = 0; i < 4; ++i) {
                for (const auto v : std::span(actual[i].data<Bf>(), actual[i].size())) {
                    require(std::isfinite(float(v)), "poisoned NaxRowsGroup output finite");
                }
                equal_bits({actual[i].data<Bf>(), actual[i].size()},
                           {clean[i].data<Bf>(), clean[i].size()},
                           "poisoned NaxRowsGroup parity idx=" + std::to_string(i));
            }
        }

        // 2g. Shape, dtype, strided slice, empty-row, null-entry, and CPU fallback guards.
        {
            // Empty rows {0, K} and {2, 0, K}.
            for (const mx::Shape& eshape : {mx::Shape{0, k}, mx::Shape{2, 0, k}}) {
                const auto empty_outs = gpu::project_siblings(sibs, mx::zeros(eshape, mx::bfloat16));
                require(empty_outs.size() == 4, "empty project_siblings count");
                for (size_t i = 0; i < 4; ++i) {
                    mx::Shape want = eshape;
                    want.back() = sibs[i]->n;
                    require(empty_outs[i].shape() == want && empty_outs[i].dtype() == mx::bfloat16,
                            "empty project_siblings output shape/dtype");
                }
            }
            // 3D {2, 3, K} and float16/float32 + non-contiguous strided slice.
            const Array x3d_f32 = mx::random::normal({2, 3, k}, mx::float32, mx::random::key(70362));
            const Array x3d_f16 = mx::astype(x3d_f32, mx::float16);
            mx::eval({x3d_f32, x3d_f16});
            for (const Array& x3d : {x3d_f32, x3d_f16}) {
                const auto got = gpu::project_siblings(sibs, x3d);
                std::vector<Array> refs;
                for (const auto* e : sibs) refs.push_back(gpu::project_linear(*e, x3d));
                mx::eval(got);
                mx::eval(refs);
                for (size_t i = 0; i < 4; ++i) {
                    require(got[i].shape() == refs[i].shape() && got[i].dtype() == x3d.dtype(),
                            "3D/dtype project_siblings shape/dtype");
                    const Array gc = mx::contiguous(got[i]);
                    const Array rc = mx::contiguous(refs[i]);
                    mx::eval({gc, rc});
                    require(std::memcmp(gc.data<uint8_t>(), rc.data<uint8_t>(), gc.nbytes()) == 0,
                            "3D/dtype project_siblings bitwise parity");
                }
            }
            const Array wide_x = mx::astype(
                mx::random::normal({4, 2 * k}, mx::float32, mx::random::key(70363)), mx::bfloat16);
            mx::eval(wide_x);
            const Array strided = mx::slice(wide_x, {0, 0}, {4, k});
            const auto got_s = gpu::project_siblings(sibs, strided);
            std::vector<Array> refs_s;
            for (const auto* e : sibs) refs_s.push_back(gpu::dense_decode(*e, mx::contiguous(strided)));
            mx::eval(got_s);
            mx::eval(refs_s);
            for (size_t i = 0; i < 4; ++i) {
                equal_bits({got_s[i].data<Bf>(), got_s[i].size()},
                           {refs_s[i].data<Bf>(), refs_s[i].size()},
                           "strided project_siblings parity idx=" + std::to_string(i));
            }
            // Null-entry exception guard across count==1 and count==2.
            bool threw_null = false;
            try {
                const std::array<const vf::TrellisLinearEntry*, 1> bad1{nullptr};
                (void)gpu::project_siblings(bad1, mx::zeros({1, k}, mx::bfloat16));
            } catch (const std::invalid_argument&) {
                threw_null = true;
            }
            require(threw_null, "project_siblings must reject null entry even for count==1");
            // CPU default device fallback (0 Metal exception, 0 NAX counter increment).
            {
                const Array x_cpu = mx::astype(
                    mx::random::normal({2, k}, mx::float32, mx::random::key(70364)), mx::bfloat16);
                mx::eval(x_cpu);
                ScopedDefaultDevice cpu_dev(mx::Device::cpu);
                const uint64_t r0 = gpu::nax_shared_rotate_calls;
                const uint64_t g0 = gpu::nax_sibling_group_calls;
                const uint64_t n0 = gpu::nax_rows_calls;
                const auto got_cpu = gpu::project_siblings(sibs, x_cpu);
                mx::eval(got_cpu);
                require(gpu::nax_shared_rotate_calls == r0 &&
                            gpu::nax_sibling_group_calls == g0 &&
                            gpu::nax_rows_calls == n0,
                        "CPU default device project_siblings must record zero NAX hits");
            }
        }

        // 3. Negative guards: env=0 disables stacking/shared-rotate with 0-ULP parity; distinct isign must not share.
        {
            const Array x4 = mx::astype(
                mx::random::normal({4, k}, mx::float32, mx::random::key(70361)), mx::bfloat16);
            mx::eval(x4);
            {
                ScopedEnv dis("VESPERFORGE_TRELLIS_SIBLING_STACK", "0");
                const uint64_t r0 = gpu::nax_shared_rotate_calls;
                const uint64_t g0 = gpu::nax_sibling_group_calls;
                const auto got = gpu::project_siblings(sibs, x4);
                std::vector<Array> refs;
                for (const auto* e : sibs) refs.push_back(gpu::dense_decode(*e, x4));
                mx::eval(got);
                mx::eval(refs);
                require(gpu::nax_shared_rotate_calls == r0 && gpu::nax_sibling_group_calls == g0,
                        "VESPERFORGE_TRELLIS_SIBLING_STACK=0 must record zero group/shared hits");
                for (size_t i = 0; i < 4; ++i) {
                    equal_bits({got[i].data<Bf>(), got[i].size()}, {refs[i].data<Bf>(), refs[i].size()},
                               "sibling_stack_env0 parity idx=" + std::to_string(i));
                }
            }
            vf::Weights w2;
            add_trellis_weights(w2, "a", TrellisCode::T4, 256, k, rot, rng);
            add_trellis_weights(w2, "b", TrellisCode::T4, 256, k, rot, rng);
            const auto& tr_a = *w2.trellis_linear("a");
            const auto& tr_b = *w2.trellis_linear("b");
            mx::eval({tr_a.words, tr_a.rscale, tr_a.signs_concat,
                      tr_b.words, tr_b.rscale, tr_b.signs_concat});
            require(!gpu::same_input_signs(tr_a, tr_b), "distinct random isigns must differ");
            const uint64_t r0 = gpu::nax_shared_rotate_calls;
            const uint64_t g0 = gpu::nax_sibling_group_calls;
            const std::array<const vf::TrellisLinearEntry*, 2> diff_sibs{&tr_a, &tr_b};
            require(!gpu::nax_rows_group(diff_sibs, x4, nullptr).has_value(),
                    "nax_rows_group must reject siblings with distinct input signs");
            const auto got = gpu::project_siblings(diff_sibs, x4);
            const auto ref_a = gpu::dense_decode(tr_a, x4);
            const auto ref_b = gpu::dense_decode(tr_b, x4);
            mx::eval({got[0], got[1], ref_a, ref_b});
            require(gpu::nax_shared_rotate_calls == r0 && gpu::nax_sibling_group_calls == g0,
                    "distinct isigns must not share rotation or stack");
            equal_bits({got[0].data<Bf>(), got[0].size()}, {ref_a.data<Bf>(), ref_a.size()}, "diff_isign a");
            equal_bits({got[1].data<Bf>(), got[1].size()}, {ref_b.data<Bf>(), ref_b.size()}, "diff_isign b");
        }
    }

    // 4. Adaptive paired SwiGLU on uneven K=2304 (NSPLIT=5) and wide real NSPLIT==1 (N=24576, K=2304).
    {
        for (const Shape shape : {Shape{5120, 2304, 256}, Shape{24576, 2304, 256}}) {
            vf::Weights w;
            add_trellis_weights(w, "w1", TrellisCode::T3, shape.n, shape.k, shape.rot, rng);
            add_trellis_weights(w, "w3", TrellisCode::T3, shape.n, shape.k, shape.rot, rng);
            auto tr1 = *w.trellis_linear("w1");
            auto tr3 = *w.trellis_linear("w3");
            tr3.isign = tr1.isign;
            tr3.signs_concat = mx::concatenate({mx::reshape(tr1.isign, {shape.k / 32}),
                                                mx::reshape(tr3.osign, {shape.n / 32})}, 0);
            mx::eval({tr1.words, tr1.rscale, tr1.signs_concat,
                      tr3.words, tr3.rscale, tr3.signs_concat});
            for (int rows : {1, 4, 8}) {
                std::vector<Bf> bx(size_t(rows) * shape.k);
                for (auto& v : bx) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
                const Array x(bx.data(), {rows, shape.k}, mx::bfloat16);
                const auto got = gpu::project_paired_swiglu(tr1, tr3, x, 7.0f);
                require(got.has_value(), "adaptive paired SwiGLU must dispatch");
                const auto ref = vf::dsv41::swiglu_clamped_bf16(
                    rows <= gpu::decode_tile_rows
                        ? gpu::dense_decode(tr1, x)
                        : mx::concatenate({gpu::dense_decode(tr1, mx::slice(x, {0, 0}, {6, shape.k})),
                                           gpu::dense_decode(tr1, mx::slice(x, {6, 0}, {rows, shape.k}))}, 0),
                    rows <= gpu::decode_tile_rows
                        ? gpu::dense_decode(tr3, x)
                        : mx::concatenate({gpu::dense_decode(tr3, mx::slice(x, {0, 0}, {6, shape.k})),
                                           gpu::dense_decode(tr3, mx::slice(x, {6, 0}, {rows, shape.k}))}, 0),
                    7.0f, mx::bfloat16);
                mx::eval({*got, ref});
                equal_bits({got->data<Bf>(), got->size()}, {ref.data<Bf>(), ref.size()},
                           "adaptive paired_swiglu N=" + std::to_string(shape.n) +
                               " K=" + std::to_string(shape.k) + " M=" + std::to_string(rows));
            }
        }
    }
    std::cout << "PASS: adaptive NSPLIT (incl. NSPLIT==1), PARTS==4/>4 mixed-code sibling stacking, "
                 "row-isolation special values, poisoned pool, and CPU/empty/3D guards\n";
}

void test_sibling_group_rows_17_to_31() {
    std::mt19937 rng(23209);
    const int k = 1024;
    const int rot = 512;
    vf::Weights w;
    add_trellis_weights(w, "a0", TrellisCode::T2p5, 256, k, rot, rng);
    add_trellis_weights(w, "a1", TrellisCode::T2p5, 128, k, rot, rng);
    add_trellis_weights(w, "a2", TrellisCode::T2p5, 256, k, rot, rng);
    add_trellis_weights(w, "a3", TrellisCode::T2p5, 128, k, rot, rng);
    add_trellis_weights(w, "b0", TrellisCode::T3, 256, k, rot, rng);
    add_trellis_weights(w, "sw1", TrellisCode::T2p5, 256, k, rot, rng);
    add_trellis_weights(w, "sw3", TrellisCode::T2p5, 256, k, rot, rng);
    auto a0 = *w.trellis_linear("a0");
    auto a1 = *w.trellis_linear("a1");
    auto a2 = *w.trellis_linear("a2");
    auto a3 = *w.trellis_linear("a3");
    auto b0 = *w.trellis_linear("b0");
    auto sw1 = *w.trellis_linear("sw1");
    auto sw3 = *w.trellis_linear("sw3");
    for (auto* tr : {&a1, &a2, &a3, &b0}) {
        tr->isign = a0.isign;
        tr->signs_concat = mx::concatenate({mx::reshape(a0.isign, {k / 32}),
                                            mx::reshape(tr->osign, {tr->n / 32})}, 0);
    }
    sw3.isign = sw1.isign;
    sw3.signs_concat = mx::concatenate({mx::reshape(sw1.isign, {k / 32}),
                                        mx::reshape(sw3.osign, {sw3.n / 32})}, 0);
    for (auto* tr : {&a0, &a1, &a2, &a3, &b0, &sw1, &sw3}) {
        mx::eval({tr->words, tr->rscale, tr->signs_concat});
    }

    ScopedEnv stack("VESPERFORGE_TRELLIS_SIBLING_STACK", "1");
    ScopedEnv adaptive("VESPERFORGE_TRELLIS_ADAPTIVE_NSPLIT", "1");
    auto sibling_reference = [](std::span<const vf::TrellisLinearEntry* const> entries,
                                const Array& x) {
        ScopedEnv unstack("VESPERFORGE_TRELLIS_SIBLING_STACK", "0");
        ScopedEnv legacy("VESPERFORGE_TRELLIS_ADAPTIVE_NSPLIT",
                         x.shape(0) > gpu::nax_tile_rows ? "0" : "1");
        return gpu::project_siblings(entries, x);
    };

    const std::array<const vf::TrellisLinearEntry*, 2> pair{&a0, &a1};
    const std::array<const vf::TrellisLinearEntry*, 4> quad{&a0, &a1, &a2, &a3};
    const std::array<const vf::TrellisLinearEntry*, 3> mixed{&a0, &a1, &b0};

    // 1. Empty guard (rows == 0) + boundary sweep (16, 17, 18, 24, 31, 32) with exact counters and 0-ULP vs ENV=0.
    {
        const Array x0 = mx::zeros({0, k}, mx::bfloat16);
        const uint64_t g0 = gpu::nax_sibling_group_calls;
        const uint64_t p0 = gpu::nax_prefill_calls;
        const auto outs0 = gpu::project_siblings(quad, x0);
        require(outs0.size() == 4u && outs0[0].shape(0) == 0 && outs0[3].shape(1) == a3.n,
                "rows==0 sibling guard shape mismatch");
        require(gpu::nax_sibling_group_calls == g0 && gpu::nax_prefill_calls == p0,
                "rows==0 must not launch NAX kernels");
    }
    for (int rows : {16, 17, 18, 24, 31, 32}) {
        std::vector<Bf> bx(size_t(rows) * k);
        for (auto& v : bx) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
        const Array x(bx.data(), {rows, k}, mx::bfloat16);
        mx::eval(x);

        const auto ref_pair = sibling_reference(pair, x);
        const auto ref_quad = sibling_reference(quad, x);
        const auto ref_mixed = sibling_reference(mixed, x);

        const uint64_t g0 = gpu::nax_sibling_group_calls;
        const uint64_t p0 = gpu::nax_prefill_calls;
        const auto got_pair = gpu::project_siblings(pair, x);
        if (rows <= gpu::nax_group_max_rows) {
            require(gpu::nax_sibling_group_calls == g0 + 1u && gpu::nax_prefill_calls == p0,
                    "2-way siblings rows<=31 must stack in nax_rows_group");
        } else {
            require(gpu::nax_sibling_group_calls == g0 && gpu::nax_prefill_calls == p0 + 2u,
                    "2-way siblings rows==32 must stay on dense_prefill_nax");
        }

        const uint64_t g1 = gpu::nax_sibling_group_calls;
        const uint64_t p1 = gpu::nax_prefill_calls;
        const auto got_quad = gpu::project_siblings(quad, x);
        if (rows <= gpu::nax_group_max_rows) {
            require(gpu::nax_sibling_group_calls == g1 + 1u && gpu::nax_prefill_calls == p1,
                    "4-way siblings rows<=31 must stack in nax_rows_group");
        } else {
            require(gpu::nax_sibling_group_calls == g1 && gpu::nax_prefill_calls == p1 + 4u,
                    "4-way siblings rows==32 must stay on dense_prefill_nax");
        }

        const uint64_t g2 = gpu::nax_sibling_group_calls;
        const uint64_t p2 = gpu::nax_prefill_calls;
        const auto got_mixed = gpu::project_siblings(mixed, x);
        if (rows <= gpu::nax_tile_rows) {
            require(gpu::nax_sibling_group_calls == g2 + 1u && gpu::nax_prefill_calls == p2,
                    "mixed siblings rows<=16 must stack pair and run singleton on nax_rows");
        } else if (rows <= gpu::nax_group_max_rows) {
            require(gpu::nax_sibling_group_calls == g2 + 1u && gpu::nax_prefill_calls == p2 + 1u,
                    "mixed siblings rows 17..31 must stack pair and route singleton to dense_prefill_nax");
        } else {
            require(gpu::nax_sibling_group_calls == g2 && gpu::nax_prefill_calls == p2 + 3u,
                    "mixed siblings rows==32 must route all to dense_prefill_nax");
        }

        mx::eval(ref_pair); mx::eval(got_pair);
        mx::eval(ref_quad); mx::eval(got_quad);
        mx::eval(ref_mixed); mx::eval(got_mixed);
        for (size_t i = 0; i < 2; ++i) {
            equal_bits({got_pair[i].data<Bf>(), got_pair[i].size()},
                       {ref_pair[i].data<Bf>(), ref_pair[i].size()},
                       "sib_pair_17_31 M=" + std::to_string(rows) + " i=" + std::to_string(i));
        }
        for (size_t i = 0; i < 4; ++i) {
            equal_bits({got_quad[i].data<Bf>(), got_quad[i].size()},
                       {ref_quad[i].data<Bf>(), ref_quad[i].size()},
                       "sib_quad_17_31 M=" + std::to_string(rows) + " i=" + std::to_string(i));
        }
        for (size_t i = 0; i < 3; ++i) {
            equal_bits({got_mixed[i].data<Bf>(), got_mixed[i].size()},
                       {ref_mixed[i].data<Bf>(), ref_mixed[i].size()},
                       "sib_mixed_17_31 M=" + std::to_string(rows) + " i=" + std::to_string(i));
        }
    }

    // Verify the single and paired entry points against the routes selected before split K.
    auto check_dense = [&](const Array& x, const std::string& label, bool special = false) {
        const int rows = x.shape(0);
        const bool split = rows > gpu::nax_tile_rows && rows <= gpu::nax_group_max_rows;
        const auto stock = [&](const vf::TrellisLinearEntry& tr) {
            if (rows <= gpu::nax_tile_rows) return gpu::nax_rows(tr, x);
            return gpu::dense_prefill_nax(tr, gpu::rotate(tr, x), rows);
        };
        const Array ref_linear = stock(sw1);
        const Array ref_pair = gpu::swiglu_clamped_bf16_pair(ref_linear, stock(sw3), 7.0f);
        const uint64_t linear0 = gpu::nax_rows_calls;
        const uint64_t paired0 = gpu::nax_paired_swiglu_calls;
        const uint64_t prefill0 = gpu::nax_prefill_calls;
        const uint64_t shared_rot0 = gpu::nax_shared_rotate_calls;
        const Array linear = gpu::project_linear(sw1, x);
        const auto paired = gpu::project_paired_swiglu(sw1, sw3, x, 7.0f);
        const bool row_tile = rows <= gpu::nax_group_max_rows;
        require(paired.has_value() &&
                gpu::nax_rows_calls == linear0 + row_tile &&
                gpu::nax_paired_swiglu_calls == paired0 + row_tile &&
                gpu::nax_shared_rotate_calls == shared_rot0 + !row_tile &&
                gpu::nax_prefill_calls == prefill0 + (row_tile ? 0u : 3u), label + " dispatch");
        if (split) {
            require(linear.has_primitive() && std::string_view(linear.primitive().name()) == "TrellisNaxRowsSplit" &&
                    linear.inputs().size() == 5, label + " device split K");
            require(paired->has_primitive() && std::string_view(paired->primitive().name()) == "TrellisNaxPairedSwiglu" &&
                    paired->inputs().size() == 10, label + " device paired split K");
            const auto& slots = paired->inputs();
            for (const auto& slot : slots) {
                require(slot.size() >= 8, label + " paired slot size");
            }
            for (const auto& slot : linear.inputs()) {
                require(slot.size() >= 8, label + " linear slot size");
            }
            require(slots[6].id() == slots[8].id() && slots[7].id() == slots[9].id(),
                    label + " shared device rotation");
        }
        auto compare = [&](const Array& got, const Array& expected, const std::string& path) {
            mx::eval(got, expected);
            equal_bits({got.data<Bf>(), got.size()}, {expected.data<Bf>(), expected.size()}, label + path);
        };
        compare(linear, ref_linear, " linear");
        if (paired) compare(*paired, ref_pair, " paired");
        if (special) {
            for (const auto* out : {&linear, &*paired}) {
                const Bf* data = out->data<Bf>();
                for (const int r : {0, 1, 16, 17, 23}) {
                    const Bf* row = data + size_t(r) * sw1.n;
                    require(std::all_of(row, row + sw1.n, [](Bf v) { return std::isfinite(float(v)); }),
                            label + " finite row isolation");
                }
            }
        }
    };
    for (const int rows : {16, 17, 20, 24, 31, 32}) {
        std::vector<Bf> host(size_t(rows) * k);
        for (auto& v : host) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
        check_dense(Array(host.data(), {rows, k}, mx::bfloat16), "dense rows=" + std::to_string(rows));
    }

    // 2. Non-16B (4B) offset mx::slice view at rows == 24.
    {
        const int rows = 24;
        std::vector<Bf> flat((size_t(rows) * k) + 2u);
        for (auto& v : flat) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
        const Array backing(flat.data(), {static_cast<int>(flat.size())}, mx::bfloat16);
        const Array sliced = mx::reshape(
            mx::slice(backing, {2}, {2 + rows * k}), {rows, k});
        mx::eval(sliced);
        require(sliced.flags().row_contiguous && sliced.offset() == 4u,
                "4B-offset slice must be evaluated row-contiguous view with offset()==4");
        require(reinterpret_cast<std::uintptr_t>(sliced.data<Bf>()) % 16u == 4u,
                "4B-offset slice data pointer must be 4B mod 16B");
        check_dense(sliced, "dense 4B offset");
        {
            ScopedEnv legacy("VESPERFORGE_TRELLIS_ADAPTIVE_NSPLIT", "0");
            const uint64_t r0 = gpu::nax_rows_calls;
            const uint64_t sw0 = gpu::nax_paired_swiglu_calls;
            const uint64_t pf0 = gpu::nax_prefill_calls;
            const auto out = gpu::project_linear(sw1, sliced);
            require(!gpu::project_paired_swiglu(sw1, sw3, sliced, 7.0f) &&
                    gpu::nax_rows_calls == r0 && gpu::nax_paired_swiglu_calls == sw0 &&
                    gpu::nax_prefill_calls == pf0 + 1, "adaptive ENV=0 dense fallback");
            const auto ref = gpu::dense_prefill_nax(sw1, gpu::rotate(sw1, sliced), rows);
            mx::eval(out, ref);
            equal_bits({out.data<Bf>(), out.size()}, {ref.data<Bf>(), ref.size()}, "adaptive ENV=0 parity");
        }
        {
            ScopedDefaultDevice cpu(mx::Device::cpu);
            const uint64_t r0 = gpu::nax_rows_calls;
            const uint64_t sw0 = gpu::nax_paired_swiglu_calls;
            const uint64_t pf0 = gpu::nax_prefill_calls;
            const auto out = gpu::project_linear(sw1, sliced);
            require(!gpu::project_paired_swiglu(sw1, sw3, sliced, 7.0f) &&
                    gpu::nax_rows_calls == r0 && gpu::nax_paired_swiglu_calls == sw0 &&
                    gpu::nax_prefill_calls == pf0, "CPU default device dense fallback");
            const auto ref = gpu::dense_decode(sw1, sliced);
            mx::eval(out, ref);
            equal_bits({out.data<Bf>(), out.size()}, {ref.data<Bf>(), ref.size()}, "CPU fallback parity");
        }
        const auto ref = sibling_reference(quad, sliced);
        const uint64_t g0 = gpu::nax_sibling_group_calls;
        const auto got = gpu::project_siblings(quad, sliced);
        require(gpu::nax_sibling_group_calls == g0 + 1u, "4B-offset slice rows=24 must stack");
        mx::eval(ref); mx::eval(got);
        for (size_t i = 0; i < 4; ++i) {
            equal_bits({got[i].data<Bf>(), got[i].size()}, {ref[i].data<Bf>(), ref[i].size()},
                       "sib_4b_offset_slice_24 i=" + std::to_string(i));
        }
    }

    // 3. Row-isolated special values at rows == 24 (qNaN isolated from finite subnormal 0x0001 and -0.0).
    {
        const int rows = 24;
        std::vector<Bf> bx(size_t(rows) * k);
        for (auto& v : bx) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
        auto bf_bits = [](uint16_t bits) {
            Bf b;
            std::memcpy(&b, &bits, sizeof(bits));
            return b;
        };
        // Row 0: finite subnormal 0x0001; Row 1: -0.0; Row 3: isolated qNaN (lower half);
        // Row 16: finite subnormal 0x0001; Row 17: -0.0; Row 19: isolated qNaN (upper half);
        // Row 22: +Inf; Row 23: normal finite.
        for (int c = 0; c < k; ++c) {
            bx[size_t(0) * k + c] = bf_bits(0x0001u);
            bx[size_t(1) * k + c] = bf_bits(0x8000u);
            bx[size_t(16) * k + c] = bf_bits(0x0001u);
            bx[size_t(17) * k + c] = bf_bits(0x8000u);
        }
        bx[size_t(3) * k + 7] = bf_bits(0x7FC0u);
        bx[size_t(19) * k + 13] = bf_bits(0x7FC0u);
        bx[size_t(22) * k + 5] = bf_bits(0x7F80u);
        const Array x(bx.data(), {rows, k}, mx::bfloat16);
        mx::eval(x);
        check_dense(x, "dense row-isolated special values", true);
        const auto ref = sibling_reference(quad, x);
        const uint64_t g0 = gpu::nax_sibling_group_calls;
        const auto got = gpu::project_siblings(quad, x);
        require(gpu::nax_sibling_group_calls == g0 + 1u,
                "row-isolated special values rows=24 must stack");
        mx::eval(ref); mx::eval(got);
        for (size_t i = 0; i < 4; ++i) {
            equal_bits({got[i].data<Bf>(), got[i].size()}, {ref[i].data<Bf>(), ref[i].size()},
                       "sib_row_isolated_specials_24 i=" + std::to_string(i));
            const Bf* p = got[i].data<Bf>();
            const int n = got[i].shape(1);
            for (int r : {0, 1, 16, 17, 23}) {
                for (int c = 0; c < n; ++c) {
                    require(std::isfinite(float(p[size_t(r) * n + c])),
                            "finite row must not receive NaN bleed in rows=24 sibling group");
                }
            }
        }
    }

    // 4. Non-default dtype (float32, float16) and CPU device negative fallback at rows == 24.
    {
        const int rows = 24;
        std::vector<float> fx(size_t(rows) * k);
        for (auto& v : fx) v = float(int(rng() % 2047) - 1023) / 1024.0f;
        for (mx::Dtype dt : {mx::float32, mx::float16}) {
            const Array x = mx::astype(Array(fx.data(), {rows, k}, mx::float32), dt);
            mx::eval(x);
            const auto ref = sibling_reference(pair, x);
            const uint64_t g0 = gpu::nax_sibling_group_calls;
            const auto got = gpu::project_siblings(pair, x);
            require(gpu::nax_sibling_group_calls == g0 + 1u, "non-default dtype rows=24 must stack");
            mx::eval(ref); mx::eval(got);
            for (size_t i = 0; i < 2; ++i) {
                require(got[i].dtype() == dt && ref[i].dtype() == dt, "output dtype mismatch");
                require(got[i].nbytes() == ref[i].nbytes() &&
                            std::memcmp(got[i].data<void>(), ref[i].data<void>(), got[i].nbytes()) == 0,
                        "non-default dtype rows=24 bitwise mismatch");
            }
        }

        const Array x_bf = mx::astype(Array(fx.data(), {rows, k}, mx::float32), mx::bfloat16);
        mx::eval(x_bf);
        const mx::Device prev = mx::default_device();
        mx::set_default_device(mx::Device::cpu);
        const uint64_t g0 = gpu::nax_sibling_group_calls;
        const auto cpu_got = gpu::project_siblings(pair, x_bf);
        const Array cpu_ref0 = gpu::project_linear(a0, x_bf);
        const Array cpu_ref1 = gpu::project_linear(a1, x_bf);
        mx::set_default_device(prev);
        require(gpu::nax_sibling_group_calls == g0, "CPU device must not increment nax_sibling_group_calls");
        mx::eval(cpu_got); mx::eval({cpu_ref0, cpu_ref1});
        equal_bits({cpu_got[0].data<Bf>(), cpu_got[0].size()}, {cpu_ref0.data<Bf>(), cpu_ref0.size()},
                   "sib_cpu_fallback_24_0");
        equal_bits({cpu_got[1].data<Bf>(), cpu_got[1].size()}, {cpu_ref1.data<Bf>(), cpu_ref1.size()},
                   "sib_cpu_fallback_24_1");
    }

    // 5. Guaranteed splits==1 + TILE_M==32 (g_count==2: k=1024, rot=1024, xg=512) at rows=24, 31.
    {
        ScopedEnv legacy_mid("VESPERFORGE_TRELLIS_MID_UNFUSED_NSPLIT", "0");
        const int k_s1 = 1024;
        const int rot_s1 = 1024;
        vf::Weights ws1;
        add_trellis_weights(ws1, "s0", TrellisCode::T2p5, 256, k_s1, rot_s1, rng);
        add_trellis_weights(ws1, "s1", TrellisCode::T2p5, 256, k_s1, rot_s1, rng);
        auto s0 = *ws1.trellis_linear("s0");
        auto s1 = *ws1.trellis_linear("s1");
        s1.isign = s0.isign;
        s1.signs_concat = mx::concatenate({mx::reshape(s0.isign, {k_s1 / 32}),
                                           mx::reshape(s1.osign, {s1.n / 32})}, 0);
        mx::eval({s0.words, s0.rscale, s0.signs_concat, s1.words, s1.rscale, s1.signs_concat});
        const int cores = std::max(1, vf::device_gpu_cores());
        require(gpu::nax_mid_rows_unfused_nsplit_for(s0.n + s1.n, k_s1, 512, rot_s1, cores) == 1,
                "k=1024 rot=1024 xg=512 with MID_UNFUSED_NSPLIT=0 must force splits==1 with g_count==2");
        const std::array<const vf::TrellisLinearEntry*, 2> s1_pair{&s0, &s1};
        for (int rows : {24, 31}) {
            std::vector<Bf> bx(size_t(rows) * k_s1);
            for (auto& v : bx) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
            const Array x(bx.data(), {rows, k_s1}, mx::bfloat16);
            mx::eval(x);
            const auto ref = sibling_reference(s1_pair, x);
            const uint64_t g0 = gpu::nax_sibling_group_calls;
            const auto got = gpu::project_siblings(s1_pair, x);
            require(gpu::nax_sibling_group_calls == g0 + 1u,
                    "splits==1 TILE_M==32 sibling pair must stack");
            mx::eval(ref); mx::eval(got);
            for (size_t i = 0; i < 2; ++i) {
                equal_bits({got[i].data<Bf>(), got[i].size()}, {ref[i].data<Bf>(), ref[i].size()},
                           "sib_s1_m32 M=" + std::to_string(rows) + " i=" + std::to_string(i));
            }
        }
    }

    // 6. Unfused mid-rows split-K dispatch table (cores=20/40/80) and 0-ULP parity.
    {
        {
            ScopedEnv mid_on("VESPERFORGE_TRELLIS_MID_UNFUSED_NSPLIT", "1");
            require(gpu::nax_mid_rows_unfused_nsplit_for(5120, 8192, 512, 4096, 80) == 4,
                    "cores=80 o_proj unfused mid_rows splits must be 4 (160 TGs)");
            require(gpu::nax_mid_rows_unfused_nsplit_for(2304, 5120, 512, 1024, 80) == 10,
                    "cores=80 shared_experts unfused mid_rows splits must be 10 (180 TGs)");
            require(gpu::nax_mid_rows_unfused_nsplit_for(36864, 1280, 256, 256, 80) == 1,
                    "cores=80 wide wq_b+idx group must stay splits==1");
            require(gpu::nax_mid_rows_unfused_nsplit_for(5120, 8192, 512, 4096, 40) == 2,
                    "cores=40 o_proj unfused mid_rows splits must be 2");
            require(gpu::nax_mid_rows_unfused_nsplit_for(2304, 5120, 512, 1024, 40) == 5,
                    "cores=40 shared_experts unfused mid_rows splits must be 5");
            require(gpu::nax_mid_rows_unfused_nsplit_for(5120, 8192, 512, 4096, 20) == 1,
                    "cores=20 o_proj unfused mid_rows splits must stay 1");
            require(gpu::nax_mid_rows_unfused_nsplit_for(2304, 5120, 512, 1024, 20) == 2,
                    "cores=20 shared_experts unfused mid_rows splits must be 2");
        }
        {
            ScopedEnv mid_off("VESPERFORGE_TRELLIS_MID_UNFUSED_NSPLIT", "0");
            require(gpu::nax_mid_rows_unfused_nsplit_for(5120, 8192, 512, 4096, 80) == 2,
                    "MID_UNFUSED_NSPLIT=0 must revert o_proj to legacy rot_in cap 2");
            require(gpu::nax_mid_rows_unfused_nsplit_for(2304, 5120, 512, 1024, 80) == 5,
                    "MID_UNFUSED_NSPLIT=0 must revert shared_experts to legacy rot_in cap 5");
        }

        const int k_m = 1024;
        const int rot_m = 1024;
        vf::Weights wm;
        add_trellis_weights(wm, "m0", TrellisCode::T2p5, 256, k_m, rot_m, rng);
        add_trellis_weights(wm, "m1", TrellisCode::T2p5, 256, k_m, rot_m, rng);
        auto m0 = *wm.trellis_linear("m0");
        auto m1 = *wm.trellis_linear("m1");
        m1.isign = m0.isign;
        m1.signs_concat = mx::concatenate({mx::reshape(m0.isign, {k_m / 32}),
                                           mx::reshape(m1.osign, {m1.n / 32})}, 0);
        mx::eval({m0.words, m0.rscale, m0.signs_concat, m1.words, m1.rscale, m1.signs_concat});
        const std::array<const vf::TrellisLinearEntry*, 2> m_pair{&m0, &m1};
        for (int rows : {24, 31}) {
            std::vector<Bf> bx(size_t(rows) * k_m);
            for (auto& v : bx) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
            const Array x(bx.data(), {rows, k_m}, mx::bfloat16);
            mx::eval(x);
            std::vector<Array> ref_off;
            {
                ScopedEnv mid_off("VESPERFORGE_TRELLIS_MID_UNFUSED_NSPLIT", "0");
                ref_off = gpu::project_siblings(m_pair, x);
            }
            ScopedEnv mid_on("VESPERFORGE_TRELLIS_MID_UNFUSED_NSPLIT", "1");
            const auto got_on = gpu::project_siblings(m_pair, x);
            mx::eval(ref_off);
            mx::eval(got_on);
            for (size_t i = 0; i < 2; ++i) {
                equal_bits({got_on[i].data<Bf>(), got_on[i].size()},
                           {ref_off[i].data<Bf>(), ref_off[i].size()},
                           "sib_mid_unfused M=" + std::to_string(rows) + " i=" + std::to_string(i));
            }
        }
    }

    std::cout << "PASS: dense and paired split K (0-ULP, dispatch, offsets, special values, and fallbacks)\n";
    std::cout << "PASS: sibling group rows=17..31 (boundaries 0/16/17/18/24/31/32, 4B slice, "
                 "row-isolated qNaN/subnormal/-0.0, f32/f16 dtypes, CPU fallback, splits==1 TILE_M==32, mid unfused nsplit)\n";
}

void test_t6_sibling_group() {
    if (!mx::metal::is_nax_available()) {
        std::cout << "SKIP: t6_sibling_group (NAX unavailable)\n";
        return;
    }
    std::mt19937 rng(62901);
    constexpr int k = 5120;
    constexpr int rot = 1024;
    vf::Weights w;
    add_trellis_weights(w, "t6_1280", TrellisCode::T6, 1280, k, rot, rng);
    add_trellis_weights(w, "t6_512a", TrellisCode::T6, 512, k, rot, rng);
    add_trellis_weights(w, "t6_512b", TrellisCode::T6, 512, k, rot, rng);
    add_trellis_weights(w, "t6_512c", TrellisCode::T6, 512, k, rot, rng);
    add_trellis_weights(w, "t3_512", TrellisCode::T3, 512, k, rot, rng);
    auto t6_1280 = *w.trellis_linear("t6_1280");
    auto t6_512a = *w.trellis_linear("t6_512a");
    auto t6_512b = *w.trellis_linear("t6_512b");
    auto t6_512c = *w.trellis_linear("t6_512c");
    auto t3_512 = *w.trellis_linear("t3_512");
    for (auto* tr : {&t6_512a, &t6_512b, &t6_512c, &t3_512}) {
        tr->isign = t6_1280.isign;
        tr->signs_concat = mx::concatenate({mx::reshape(t6_1280.isign, {k / 32}),
                                            mx::reshape(tr->osign, {tr->n / 32})}, 0);
    }
    for (auto* tr : {&t6_1280, &t6_512a, &t6_512b, &t6_512c, &t3_512}) {
        mx::eval({tr->words, tr->rscale, tr->signs_concat});
    }

    ScopedEnv stack_on("VESPERFORGE_TRELLIS_SIBLING_STACK", "1");
    ScopedEnv t6_grp_on("VESPERFORGE_TRELLIS_T6_SIBLING_GROUP", "1");
    ScopedEnv mid_on("VESPERFORGE_TRELLIS_MID_UNFUSED_NSPLIT", "1");

    // 1. Dispatch grid assertions for T6 sibling groups and env toggle.
    {
        require(gpu::nax_t6_group_split_k(t6_1280, 1792, 1) == 512 &&
                (1792 / 64) * (k / 512) == 280, "2-way {1280,512} T6 group must launch 280 TGs");
        require(gpu::nax_t6_group_split_k(t6_1280, 2304, 16) == 512 &&
                (2304 / 64) * (k / 512) == 360, "3-way {1280,512,512} T6 group must launch 360 TGs");
        require(gpu::nax_t6_group_split_k(t6_512a, 1536, 20) == 512 &&
                (1536 / 64) * (k / 512) == 240, "3-way {512x3} T6 group must launch 240 TGs");
        require(gpu::nax_t6_group_split_k(t6_1280, 36864, 5) == 0,
                "wide n_total > 5120 must stay on single-pass NaxRowsGroupPrimitive");
        ScopedEnv t6_grp_off("VESPERFORGE_TRELLIS_T6_SIBLING_GROUP", "0");
        require(gpu::nax_t6_group_split_k(t6_1280, 1792, 1) == 0,
                "T6_SIBLING_GROUP=0 must disable nax_t6_group_split_k");
    }

    const std::array<const vf::TrellisLinearEntry*, 2> g2{&t6_1280, &t6_512a};
    const std::array<const vf::TrellisLinearEntry*, 3> g3_kv{&t6_512a, &t6_512b, &t6_512c};
    const std::array<const vf::TrellisLinearEntry*, 3> g3_l20{&t6_1280, &t6_512a, &t6_512b};
    const std::array<const vf::TrellisLinearEntry*, 4> g4{&t6_1280, &t6_512a, &t6_512b, &t6_512c};
    const std::array<const vf::TrellisLinearEntry*, 3> g_mixed{&t6_1280, &t6_512a, &t3_512};

    auto ref_stack0 = [](std::span<const vf::TrellisLinearEntry* const> entries, const Array& x) {
        ScopedEnv off("VESPERFORGE_TRELLIS_SIBLING_STACK", "0");
        return gpu::project_siblings(entries, x);
    };
    auto ref_t6grp0 = [](std::span<const vf::TrellisLinearEntry* const> entries, const Array& x) {
        ScopedEnv off("VESPERFORGE_TRELLIS_T6_SIBLING_GROUP", "0");
        return gpu::project_siblings(entries, x);
    };

    // 2. Empty guard (rows == 0).
    {
        const Array x0 = mx::zeros({0, k}, mx::bfloat16);
        const uint64_t g0 = gpu::nax_sibling_group_calls;
        const uint64_t r0 = gpu::nax_shared_rotate_calls;
        const uint64_t p0 = gpu::nax_prefill_calls;
        const auto outs = gpu::project_siblings(g4, x0);
        require(outs.size() == 4u && outs[0].shape(0) == 0 && outs[3].shape(1) == 512,
                "T6 sibling rows==0 shape mismatch");
        require(gpu::nax_sibling_group_calls == g0 && gpu::nax_shared_rotate_calls == r0 &&
                gpu::nax_prefill_calls == p0, "T6 sibling rows==0 must not launch kernels");
    }

    // 3. Full boundary sweep across rows {1, 2, 4, 5, 6, 7, 15, 16, 17, 20, 24, 31, 32}.
    for (int rows : {1, 2, 4, 5, 6, 7, 15, 16, 17, 20, 24, 31, 32}) {
        std::vector<Bf> bx(size_t(rows) * k);
        for (auto& v : bx) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
        const Array x(bx.data(), {rows, k}, mx::bfloat16);
        mx::eval(x);

        auto check_group = [&](std::span<const vf::TrellisLinearEntry* const> grp,
                               const char* name, bool is_mixed) {
            const auto r_s0 = ref_stack0(grp, x);
            const auto r_t0 = ref_t6grp0(grp, x);
            const uint64_t gc0 = gpu::nax_sibling_group_calls;
            const uint64_t rc0 = gpu::nax_shared_rotate_calls;
            const uint64_t pc0 = gpu::nax_prefill_calls;
            const auto got = gpu::project_siblings(grp, x);
            if (rows <= gpu::nax_tile_rows) {
                require(gpu::nax_sibling_group_calls == gc0 + 1u &&
                        gpu::nax_shared_rotate_calls == rc0 + (is_mixed ? 1u : 0u) &&
                        gpu::nax_prefill_calls == pc0,
                        std::string(name) + " counters rows=" + std::to_string(rows));
            } else if (rows <= gpu::nax_group_max_rows) {
                require(gpu::nax_sibling_group_calls == gc0 + 1u &&
                        gpu::nax_shared_rotate_calls == rc0 + 1u &&
                        gpu::nax_prefill_calls == pc0 + (is_mixed ? 1u : 0u),
                        std::string(name) + " mid counters rows=" + std::to_string(rows));
            } else {
                require(gpu::nax_sibling_group_calls == gc0 &&
                        gpu::nax_prefill_calls == pc0 + grp.size(),
                        std::string(name) + " prefill counters rows=32");
            }
            mx::eval(r_s0);
            mx::eval(r_t0);
            mx::eval(got);
            for (size_t i = 0; i < grp.size(); ++i) {
                equal_bits({got[i].data<Bf>(), got[i].size()}, {r_s0[i].data<Bf>(), r_s0[i].size()},
                           std::string(name) + "_vs_stack0 M=" + std::to_string(rows) + " i=" + std::to_string(i));
                equal_bits({got[i].data<Bf>(), got[i].size()}, {r_t0[i].data<Bf>(), r_t0[i].size()},
                           std::string(name) + "_vs_t6grp0 M=" + std::to_string(rows) + " i=" + std::to_string(i));
            }
            if (rows <= 6 && !is_mixed && grp.size() == 2) {
                for (size_t i = 0; i < grp.size(); ++i) {
                    const Array dd = gpu::dense_decode(*grp[i], x);
                    mx::eval(dd);
                    equal_bits({got[i].data<Bf>(), got[i].size()}, {dd.data<Bf>(), dd.size()},
                               std::string(name) + "_vs_dense_decode M=" + std::to_string(rows) +
                                   " i=" + std::to_string(i));
                }
            }
        };

        check_group(g2, "t6_2way", false);
        check_group(g3_kv, "t6_3way_kv", false);
        if (rows == 1 || rows == 5 || rows == 16 || rows == 20 || rows == 31 || rows == 32) {
            check_group(g3_l20, "t6_3way_l20", false);
            check_group(g4, "t6_4way", false);
            check_group(g_mixed, "t6_mixed", true);
        }
    }

    // 4. +4B offset slice, float16/float32 input dtypes, and CPU fallback at rows = 5 and 20.
    for (int rows : {5, 20}) {
        std::vector<Bf> flat((size_t(rows) * k) + 2u);
        for (auto& v : flat) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
        const Array backing(flat.data(), {static_cast<int>(flat.size())}, mx::bfloat16);
        const Array sliced = mx::reshape(mx::slice(backing, {2}, {2 + rows * k}), {rows, k});
        mx::eval(sliced);
        require(sliced.offset() == 4u, "T6 sibling +4B slice offset");
        const auto ref = ref_stack0(g3_kv, sliced);
        const auto got = gpu::project_siblings(g3_kv, sliced);
        mx::eval(ref);
        mx::eval(got);
        for (size_t i = 0; i < 3; ++i) {
            equal_bits({got[i].data<Bf>(), got[i].size()}, {ref[i].data<Bf>(), ref[i].size()},
                       "t6_4b_slice M=" + std::to_string(rows) + " i=" + std::to_string(i));
        }

        std::vector<float> fx(size_t(rows) * k);
        for (auto& v : fx) v = float(int(rng() % 2047) - 1023) / 1024.0f;
        for (mx::Dtype dt : {mx::float16, mx::float32}) {
            const Array x_dt = mx::astype(Array(fx.data(), {rows, k}, mx::float32), dt);
            mx::eval(x_dt);
            const auto r_dt = ref_stack0(g2, x_dt);
            const auto g_dt = gpu::project_siblings(g2, x_dt);
            mx::eval(r_dt);
            mx::eval(g_dt);
            for (size_t i = 0; i < 2; ++i) {
                require(g_dt[i].dtype() == dt && g_dt[i].nbytes() == r_dt[i].nbytes() &&
                            std::memcmp(g_dt[i].data<void>(), r_dt[i].data<void>(), g_dt[i].nbytes()) == 0,
                        "T6 sibling non-default dtype mismatch");
            }
        }

        const Array x_bf = mx::astype(Array(fx.data(), {rows, k}, mx::float32), mx::bfloat16);
        mx::eval(x_bf);
        ScopedDefaultDevice cpu(mx::Device::cpu);
        const uint64_t gc0 = gpu::nax_sibling_group_calls;
        const auto cpu_got = gpu::project_siblings(g2, x_bf);
        const Array cpu_ref0 = gpu::project_linear(t6_1280, x_bf);
        const Array cpu_ref1 = gpu::project_linear(t6_512a, x_bf);
        require(gpu::nax_sibling_group_calls == gc0, "T6 sibling CPU fallback must not increment counter");
        mx::eval(cpu_got);
        mx::eval({cpu_ref0, cpu_ref1});
        equal_bits({cpu_got[0].data<Bf>(), cpu_got[0].size()}, {cpu_ref0.data<Bf>(), cpu_ref0.size()},
                   "t6_cpu_fallback_0");
        equal_bits({cpu_got[1].data<Bf>(), cpu_got[1].size()}, {cpu_ref1.data<Bf>(), cpu_ref1.size()},
                   "t6_cpu_fallback_1");
    }

    // 5. Row-isolated special values (qNaN, +Inf, -Inf, subnormal, -0.0) at rows = 20.
    {
        constexpr int rows = 20;
        std::vector<Bf> bx(size_t(rows) * k);
        for (auto& v : bx) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
        auto bf_bits = [](uint16_t bits) {
            Bf b;
            std::memcpy(&b, &bits, sizeof(bits));
            return b;
        };
        bx[size_t(0) * k + 3] = bf_bits(0x7FC0u);   // qNaN on row 0
        bx[size_t(2) * k + 5] = bf_bits(0x7F80u);   // +Inf on row 2
        bx[size_t(3) * k + 9] = bf_bits(0xFF80u);   // -Inf on row 3
        bx[size_t(16) * k + 11] = bf_bits(0x7FC0u); // qNaN on row 16
        for (int c = 0; c < k; ++c) {
            bx[size_t(1) * k + c] = bf_bits(0x0001u);  // subnormal on row 1
            bx[size_t(4) * k + c] = bf_bits(0x8000u);  // -0.0 on row 4
            bx[size_t(17) * k + c] = bf_bits(0x0001u); // subnormal on row 17
            bx[size_t(18) * k + c] = bf_bits(0x8000u); // -0.0 on row 18
        }
        const Array x(bx.data(), {rows, k}, mx::bfloat16);
        mx::eval(x);
        const auto ref = ref_stack0(g2, x);
        const auto got = gpu::project_siblings(g2, x);
        mx::eval(ref);
        mx::eval(got);
        for (size_t i = 0; i < 2; ++i) {
            equal_bits({got[i].data<Bf>(), got[i].size()}, {ref[i].data<Bf>(), ref[i].size()},
                       "t6_row_isolated_specials i=" + std::to_string(i));
            const Bf* p = got[i].data<Bf>();
            const int n = got[i].shape(1);
            for (int r : {1, 4, 5, 15, 17, 18, 19}) {
                for (int c = 0; c < n; ++c) {
                    require(std::isfinite(float(p[size_t(r) * n + c])),
                            "T6 sibling finite row must not receive NaN bleed");
                }
            }
        }
    }

    // 6. Metal 4 MPP qNaN-poisoned BufferCache reuse at non-multiple-of-16 row counts.
    {
        for (int rows : {1, 5, 15, 17, 20, 31}) {
            {
                std::vector<Array> poison;
                for (int b = 0; b < 6; ++b) {
                    poison.push_back(mx::full({10, rows, 2304}, std::numeric_limits<float>::quiet_NaN(), mx::float32));
                    poison.push_back(mx::full({rows, k}, std::numeric_limits<float>::quiet_NaN(), mx::float16));
                }
                mx::eval(poison);
                mx::synchronize();
            }
            std::vector<Bf> bx(size_t(rows) * k);
            for (auto& v : bx) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
            const Array x(bx.data(), {rows, k}, mx::bfloat16);
            mx::eval(x);
            const auto ref = ref_stack0(g3_l20, x);
            const auto got = gpu::project_siblings(g3_l20, x);
            mx::eval(ref);
            mx::eval(got);
            for (size_t i = 0; i < 3; ++i) {
                const Bf* p = got[i].data<Bf>();
                for (size_t j = 0; j < got[i].size(); ++j) {
                    require(std::isfinite(float(p[j])),
                            "T6 sibling qNaN-poisoned pool output must be finite M=" + std::to_string(rows));
                }
                equal_bits({got[i].data<Bf>(), got[i].size()}, {ref[i].data<Bf>(), ref[i].size()},
                           "t6_poisoned_pool M=" + std::to_string(rows) + " i=" + std::to_string(i));
            }
        }
    }

    std::cout << "PASS: T6 64-col 4-SG two-pass sibling group (0-ULP, 2/3/4-way, mixed-code, "
                 "rows 0..32, +4B slice, dtypes, CPU fallback, row-isolated specials, qNaN pool)\n";
}

void test_prefill_int8_nax_guards() {
    if (!mx::metal::is_nax_available()) {
        std::cout << "SKIP: prefill_int8_nax_guards (NAX unavailable)\n";
        return;
    }

    auto accuracy_stats = [](const Array& got_in, const Array& ref_in) {
        const Array got = mx::contiguous(mx::astype(got_in, mx::float32));
        const Array ref = mx::contiguous(mx::astype(ref_in, mx::float32));
        mx::eval({got, ref});
        const float* pg = got.data<float>();
        const float* pr = ref.data<float>();
        const size_t n = got.size();
        double dot = 0.0, ng = 0.0, nr = 0.0;
        size_t nonfinite = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(pg[i]) || !std::isfinite(pr[i])) {
                ++nonfinite;
                continue;
            }
            dot += double(pg[i]) * double(pr[i]);
            ng += double(pg[i]) * double(pg[i]);
            nr += double(pr[i]) * double(pr[i]);
        }
        const double cos = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 1.0;
        return std::pair<double, size_t>{cos, nonfinite};
    };

    // 1. 1D offset==4u + mx::eval + counter +1 + ENV=0 bitwise parity (project_linear,
    //    project_siblings, project_paired_swiglu, try_rms_norm_project_512).
    {
        std::mt19937 rng(41001);
        constexpr int rows = 33, n = 256, k = 1536, rot = 512;
        vf::Weights w;
        add_trellis_weights(w, "a", TrellisCode::T3, n, k, rot, rng);
        add_trellis_weights(w, "b", TrellisCode::T3, n, k, rot, rng);
        auto tr_a = *w.trellis_linear("a");
        auto tr_b = *w.trellis_linear("b");
        tr_b.isign = tr_a.isign;
        tr_b.signs_concat = mx::concatenate({mx::reshape(tr_a.isign, {k / 32}),
                                             mx::reshape(tr_b.osign, {n / 32})}, 0);
        std::vector<Bf> nw(k);
        for (auto& v : nw) v = Bf(float(512 + int(rng() % 512)) / 512.0f);
        const Array norm_w(nw.data(), {k}, mx::bfloat16);
        mx::eval({tr_a.words, tr_a.rscale, tr_a.signs_concat,
                  tr_b.words, tr_b.rscale, tr_b.signs_concat, norm_w});

        const int total = rows * k;
        std::vector<Bf> flat_host(size_t(total) + 4u);
        for (auto& v : flat_host) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
        const Array flat(flat_host.data(), {total + 4}, mx::bfloat16);
        const Array x_off4 = mx::reshape(mx::slice(flat, {2}, {2 + total}), {rows, k});
        const Array x_aligned = mx::contiguous(x_off4);
        mx::eval({x_off4, x_aligned});
        require(x_off4.flags().row_contiguous && x_off4.offset() == 4u,
                "prefill_int8 offset==4u view must be row_contiguous with byte offset 4");

        // project_linear: offset==4u matches aligned bit-for-bit and increments prefill_int8_calls by 1.
        {
            ScopedEnv en("VESPERFORGE_TRELLIS_LINEAR_PREFILL_INT8", "1");
            gpu::PrefillInt8Scope scope(true);
            const uint64_t c0 = gpu::prefill_int8_calls;
            const Array out_off4 = gpu::project_linear(tr_a, x_off4);
            require(gpu::prefill_int8_calls == c0 + 1u,
                    "offset==4u project_linear must increment prefill_int8_calls by 1");
            const Array out_aligned = gpu::project_linear(tr_a, x_aligned);
            require(gpu::prefill_int8_calls == c0 + 2u,
                    "aligned project_linear must increment prefill_int8_calls by 1");
            mx::eval({out_off4, out_aligned});
            equal_bits({out_off4.data<Bf>(), out_off4.size()},
                       {out_aligned.data<Bf>(), out_aligned.size()},
                       "prefill_int8 offset==4u vs aligned project_linear");

            // Siblings (shared rotate_quant_g128) and paired SwiGLU.
            const std::array<const vf::TrellisLinearEntry*, 2> sibs{&tr_a, &tr_b};
            const uint64_t cs0 = gpu::prefill_int8_calls;
            const auto sib_off4 = gpu::project_siblings(sibs, x_off4);
            const auto sib_aligned = gpu::project_siblings(sibs, x_aligned);
            require(gpu::prefill_int8_calls == cs0 + 4u,
                    "project_siblings INT8 must increment prefill_int8_calls by 2 per call");
            mx::eval(sib_off4); mx::eval(sib_aligned);
            equal_bits({sib_off4[0].data<Bf>(), sib_off4[0].size()},
                       {sib_aligned[0].data<Bf>(), sib_aligned[0].size()},
                       "prefill_int8 offset==4u siblings[0]");
            equal_bits({sib_off4[1].data<Bf>(), sib_off4[1].size()},
                       {sib_aligned[1].data<Bf>(), sib_aligned[1].size()},
                       "prefill_int8 offset==4u siblings[1]");

            const uint64_t cp0 = gpu::prefill_int8_calls;
            const auto ps_off4 = gpu::project_paired_swiglu(tr_a, tr_b, x_off4, 7.0f);
            const auto ps_aligned = gpu::project_paired_swiglu(tr_a, tr_b, x_aligned, 7.0f);
            require(ps_off4.has_value() && ps_aligned.has_value(),
                    "project_paired_swiglu INT8 must dispatch for rows > 16");
            require(gpu::prefill_int8_calls == cp0 + 4u,
                    "project_paired_swiglu INT8 must increment prefill_int8_calls by 2 per call");
            mx::eval({*ps_off4, *ps_aligned});
            equal_bits({ps_off4->data<Bf>(), ps_off4->size()},
                       {ps_aligned->data<Bf>(), ps_aligned->size()},
                       "prefill_int8 offset==4u paired_swiglu");

            // try_rms_norm_project_512: offset==4u, normed 0-ULP vs rms_norm, sibling sharing + no-normed parity.
            const uint64_t cr0 = gpu::prefill_int8_calls;
            auto r_off4 = gpu::try_rms_norm_project_512(&tr_a, nullptr, x_off4, norm_w, 1e-6f, true);
            auto r_aligned = gpu::try_rms_norm_project_512(&tr_a, nullptr, x_aligned, norm_w, 1e-6f, false);
            auto r_sib = gpu::try_rms_norm_project_512(&tr_a, &tr_b, x_off4, norm_w, 1e-6f, false);
            require(r_off4.has_value() && r_off4->normed.has_value() &&
                    r_aligned.has_value() && !r_aligned->normed.has_value() &&
                    r_sib.has_value() && !r_sib->normed.has_value() && r_sib->sibling.has_value(),
                    "try_rms_norm_project_512 INT8 must dispatch on offset==4u with/without sibling");
            require(gpu::prefill_int8_calls == cr0 + 4u,
                    "try_rms_norm_project_512 INT8 must increment prefill_int8_calls by 1+1+2");
            const Array ref_norm = vf::dsv41::rms_norm(x_aligned, norm_w, 1e-6f);
            const Array ref_sib_b = gpu::dense_prefill_int8_nax(
                tr_b, gpu::rotate_quant_g128(tr_b, ref_norm), x_aligned.shape(0));
            mx::eval({*r_off4->normed, r_off4->primary, r_aligned->primary,
                      r_sib->primary, *r_sib->sibling, ref_norm, ref_sib_b});
            equal_bits({r_off4->normed->data<Bf>(), r_off4->normed->size()},
                       {ref_norm.data<Bf>(), ref_norm.size()},
                       "prefill_int8 rms_norm_rot512 normed 0-ULP");
            equal_bits({r_off4->primary.data<Bf>(), r_off4->primary.size()},
                       {r_aligned->primary.data<Bf>(), r_aligned->primary.size()},
                       "prefill_int8 rms_norm_rot512 offset==4u proj");
            equal_bits({r_sib->primary.data<Bf>(), r_sib->primary.size()},
                       {r_aligned->primary.data<Bf>(), r_aligned->primary.size()},
                       "prefill_int8 rms_norm_rot512 sibling primary 0-ULP");
            equal_bits({r_sib->sibling->data<Bf>(), r_sib->sibling->size()},
                       {ref_sib_b.data<Bf>(), ref_sib_b.size()},
                       "prefill_int8 rms_norm_rot512 sibling secondary 0-ULP");
        }

        // ENV=0 fallback: counter +0 and bitwise identical to PrefillInt8Scope(false).
        {
            gpu::PrefillInt8Scope s_off(false);
            const Array ref_fp16 = gpu::project_linear(tr_a, x_off4);
            auto ref_rms = gpu::try_rms_norm_project_512(&tr_a, nullptr, x_off4, norm_w, 1e-6f, false);
            mx::eval({ref_fp16, ref_rms->primary});

            ScopedEnv dis("VESPERFORGE_TRELLIS_LINEAR_PREFILL_INT8", "0");
            gpu::PrefillInt8Scope s_on(true);
            const uint64_t c0 = gpu::prefill_int8_calls;
            const Array got_env0 = gpu::project_linear(tr_a, x_off4);
            auto got_rms0 = gpu::try_rms_norm_project_512(&tr_a, nullptr, x_off4, norm_w, 1e-6f, false);
            require(gpu::prefill_int8_calls == c0, "ENV=0 must record 0 prefill_int8_calls");
            mx::eval({got_env0, got_rms0->primary});
            equal_bits({got_env0.data<Bf>(), got_env0.size()},
                       {ref_fp16.data<Bf>(), ref_fp16.size()},
                       "prefill_int8 ENV=0 project_linear parity");
            equal_bits({got_rms0->primary.data<Bf>(), got_rms0->primary.size()},
                       {ref_rms->primary.data<Bf>(), ref_rms->primary.size()},
                       "prefill_int8 ENV=0 rms_norm_rot512 parity");
        }
    }

    // 2. 2D/size==0, rows<=16, exact scope, CPU fallback, and unsupported rot==8192 guards (+0 hits).
    {
        std::mt19937 rng(41002);
        auto w = make_weights(TrellisCode::T2p5, 256, 512, 128, rng);
        const auto& tr = *w.trellis_linear("proj");
        mx::eval({tr.words, tr.rscale, tr.signs_concat});
        ScopedEnv en("VESPERFORGE_TRELLIS_LINEAR_PREFILL_INT8", "1");
        {
            gpu::PrefillInt8Scope scope(true);
            const uint64_t c0 = gpu::prefill_int8_calls;
            const Array empty_x = mx::zeros({0, 512}, mx::bfloat16);
            const Array empty_y = gpu::project_linear(tr, empty_x);
            require(empty_y.shape() == mx::Shape{0, 256} && empty_y.size() == 0,
                    "M==0 must return empty [0, N]");
            for (int small_m : {1, 16}) {
                const Array xs = mx::zeros({small_m, 512}, mx::bfloat16);
                const Array ys = gpu::project_linear(tr, xs);
                mx::eval(ys);
            }
            require(gpu::prefill_int8_calls == c0, "M==0 and rows<=16 must record 0 prefill_int8_calls");
        }
        {
            gpu::PrefillInt8Scope scope(false);
            const uint64_t c0 = gpu::prefill_int8_calls;
            const Array x32 = mx::zeros({32, 512}, mx::bfloat16);
            const Array y32 = gpu::project_linear(tr, x32);
            mx::eval(y32);
            require(gpu::prefill_int8_calls == c0, "PrefillInt8Scope(false) must record 0 prefill_int8_calls");
        }
        {
            ScopedDefaultDevice cpu_dev(mx::Device::cpu);
            gpu::PrefillInt8Scope scope(true);
            const uint64_t c0 = gpu::prefill_int8_calls;
            const Array x32 = mx::zeros({32, 512}, mx::bfloat16);
            const Array y32 = gpu::project_linear(tr, x32);
            mx::eval(y32);
            require(gpu::prefill_int8_calls == c0, "CPU device must record 0 prefill_int8_calls");
        }
        {
            auto w8k = make_weights(TrellisCode::T2p5, 128, 8192, 8192, rng);
            const auto& tr8k = *w8k.trellis_linear("proj");
            mx::eval({tr8k.words, tr8k.rscale, tr8k.signs_concat});
            gpu::PrefillInt8Scope scope(true);
            const uint64_t c0 = gpu::prefill_int8_calls;
            const Array x32 = mx::zeros({32, 8192}, mx::bfloat16);
            const Array y32 = gpu::project_linear(tr8k, x32);
            mx::eval(y32);
            require(gpu::prefill_int8_calls == c0, "rot==8192 must fall back with 0 prefill_int8_calls");
        }
    }

    // 3. Row-isolated qNaN / +-Inf / subnormal / -0.0 across BM=32, BM=64, and preunpacked (M=1027).
    {
        std::mt19937 rng(41003);
        auto w = make_weights(TrellisCode::T3, 256, 512, 256, rng);
        const auto& tr = *w.trellis_linear("proj");
        mx::eval({tr.words, tr.rscale, tr.signs_concat});
        ScopedEnv en("VESPERFORGE_TRELLIS_LINEAR_PREFILL_INT8", "1");
        gpu::PrefillInt8Scope scope(true);

        for (int m : {31, 65, 1027}) {
            std::vector<Bf> xs(size_t(m) * 512u);
            for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
            const Array x_clean(xs.data(), {m, 512}, mx::bfloat16);
            // Poison allocator pool with NaN buffers before running clean input.
            {
                const Array nan_f(std::numeric_limits<float>::quiet_NaN());
                const Array p1 = mx::contiguous(mx::full({m, 512}, int8_t{-1}, mx::int8));
                const Array p2 = mx::contiguous(mx::full({m, 4}, nan_f, mx::float32));
                const Array p3 = mx::contiguous(mx::full({m, 256}, nan_f, mx::bfloat16));
                mx::eval({p1, p2, p3});
                mx::synchronize();
            }
            const Array out_clean = mx::contiguous(gpu::project_linear(tr, x_clean));
            mx::eval(out_clean);
            const Bf* cp = out_clean.data<Bf>();
            for (size_t i = 0; i < out_clean.size(); ++i) {
                require(std::isfinite(float(cp[i])), "clean INT8 prefill output must be finite");
            }

            const int r_nan = 3;
            const int r_pinf = 17;
            const int r_ninf = m - 2;
            const int r_sub = 1;
            const int r_nzero = m - 1;
            std::vector<Bf> xe = xs;
            xe[size_t(r_nan) * 512u + 7] = Bf(std::numeric_limits<float>::quiet_NaN());
            xe[size_t(r_pinf) * 512u + 131] = Bf(std::numeric_limits<float>::infinity());
            xe[size_t(r_ninf) * 512u + 259] = Bf(-std::numeric_limits<float>::infinity());
            const Bf sub_bf16 = std::bit_cast<Bf>(uint16_t{0x0001u});
            const Bf nzero_bf16 = std::bit_cast<Bf>(uint16_t{0x8000u});
            for (int c = 0; c < 512; ++c) {
                xe[size_t(r_sub) * 512u + c] = sub_bf16;
                xe[size_t(r_nzero) * 512u + c] = nzero_bf16;
            }
            const Array x_edge(xe.data(), {m, 512}, mx::bfloat16);
            const Array out_edge = mx::contiguous(gpu::project_linear(tr, x_edge));
            mx::eval(out_edge);
            const Bf* ep = out_edge.data<Bf>();
            for (int r = 0; r < m; ++r) {
                const Bf* cr = cp + size_t(r) * 256u;
                const Bf* er = ep + size_t(r) * 256u;
                if (r == r_nan || r == r_pinf || r == r_ninf) {
                    bool saw_nonfinite = false;
                    for (int c = 0; c < 256; ++c) {
                        if (!std::isfinite(float(er[c]))) { saw_nonfinite = true; break; }
                    }
                    require(saw_nonfinite, "poisoned row must propagate nonfinite M=" + std::to_string(m));
                } else if (r == r_sub || r == r_nzero) {
                    for (int c = 0; c < 256; ++c) {
                        require(std::isfinite(float(er[c])),
                                "subnormal/-0.0 row must stay finite M=" + std::to_string(m));
                    }
                } else {
                    equal_bits({er, 256u}, {cr, 256u},
                               "row isolation neighbor M=" + std::to_string(m) + " r=" + std::to_string(r));
                }
            }
        }
    }

    // 4. T2..T4 (all 5 codes T2, T2p5, T3, T3p5, T4) + all ROT in {128..4096} + try_rms_norm_project_512
    //    accuracy (cos>=0.99995, 0 nonfinite) + deepseek41 end-to-end Plan::K_DS41_PREFILL_INT8 + prewarm restore.
    {
        std::mt19937 rng(41004);
        ScopedEnv en("VESPERFORGE_TRELLIS_LINEAR_PREFILL_INT8", "1");
        constexpr TrellisCode test_codes[] = {
            TrellisCode::T2, TrellisCode::T2p5, TrellisCode::T3, TrellisCode::T3p5, TrellisCode::T4};
        for (const auto code : test_codes) {
            auto w = make_weights(code, 256, 512, 256, rng);
            const auto& tr = *w.trellis_linear("proj");
            mx::eval({tr.words, tr.rscale, tr.signs_concat});
            for (int m : {65, 1025}) {
                std::vector<Bf> bx(size_t(m) * 512u);
                for (auto& v : bx) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
                const Array x(bx.data(), {m, 512}, mx::bfloat16);
                mx::eval(x);
                Array ref(0.0f), got(0.0f);
                {
                    gpu::PrefillInt8Scope s(false);
                    ref = gpu::project_linear(tr, x);
                }
                {
                    gpu::PrefillInt8Scope s(true);
                    const uint64_t c0 = gpu::prefill_int8_calls;
                    got = gpu::project_linear(tr, x);
                    require(gpu::prefill_int8_calls == c0 + 1u, "code sweep must hit prefill_int8");
                }
                const auto [cos, bad] = accuracy_stats(got, ref);
                require(bad == 0 && cos >= 0.99995,
                        "code=" + std::to_string(static_cast<int>(code)) + " M=" + std::to_string(m) +
                        " cos=" + std::to_string(cos) + " bad=" + std::to_string(bad));
            }
        }

        for (const int rot : {128, 256, 512, 1024, 2048, 4096}) {
            const int k = std::max(rot, 512);
            auto w = make_weights(TrellisCode::T3, 256, k, rot, rng);
            const auto& tr = *w.trellis_linear("proj");
            mx::eval({tr.words, tr.rscale, tr.signs_concat});
            std::vector<Bf> bx(size_t(33) * size_t(k));
            for (auto& v : bx) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
            const Array x(bx.data(), {33, k}, mx::bfloat16);
            mx::eval(x);
            Array ref(0.0f), got(0.0f);
            { gpu::PrefillInt8Scope s(false); ref = gpu::project_linear(tr, x); }
            { gpu::PrefillInt8Scope s(true); got = gpu::project_linear(tr, x); }
            const auto [cos, bad] = accuracy_stats(got, ref);
            require(bad == 0 && cos >= 0.99995,
                    "rot=" + std::to_string(rot) + " cos=" + std::to_string(cos) + " bad=" + std::to_string(bad));
        }

        // End-to-end DeepSeek-V4.1 mini model with dense Trellis attention + shared_experts weights.
        namespace ds = vf::dsv41;
        auto cfg = ds::Config::mini_4();
        cfg.hidden_size = cfg.moe_inter_dim = cfg.q_lora_rank = cfg.head_dim = 128;
        auto model = vf::test::build_mini_model(cfg);
        const auto replace_dense = [&](const std::string& key, int n_out, int k_in) {
            model.weights.tensors.erase(key + ".weight");
            add_trellis_weights(model.weights, key, TrellisCode::T3, n_out, k_in, 128, rng);
        };
        for (int l = 0; l < cfg.num_layers; ++l) {
            const std::string lp = model.layer_key(l);
            replace_dense(lp + ".attn.wq_a", cfg.q_lora_rank, cfg.hidden_size);
            replace_dense(lp + ".attn.wq_b", cfg.num_heads * cfg.head_dim, cfg.q_lora_rank);
            replace_dense(lp + ".ffn.shared_experts.w1", cfg.moe_inter_dim, cfg.hidden_size);
            replace_dense(lp + ".ffn.shared_experts.w3", cfg.moe_inter_dim, cfg.hidden_size);
            replace_dense(lp + ".ffn.shared_experts.w2", cfg.hidden_size, cfg.moe_inter_dim);
        }

        const uint64_t pre_before = gpu::prefill_int8_calls;
        require(ds::prewarm_decode(model).dispatches > 0, "prewarm must succeed on dense trellis model");
        require(gpu::prefill_int8_calls == pre_before, "prewarm must preserve trellis::prefill_int8_calls");

        auto run_prefill = [&](ds::Session& session, const ds::PrefillSegment& seg, bool cone,
                               vf::precision::Plan plan) {
            std::vector<ds::Session*> lanes{&session};
            std::vector<Array> logits;
            ds::forward_prefill_cohort(model, lanes, {seg}, nullptr, plan, cone, logits);
            return logits.at(0);
        };
        std::vector<int32_t> tokens(17);
        std::iota(tokens.begin(), tokens.end(), 1);
        const ds::PrefillSegment seg{.tokens = tokens, .is_image = {}, .full_logits = true};

        ds::Session s_exact(cfg, 32), s_c(cfg, 32), s_i8(cfg, 32), s_cone(cfg, 32);
        const uint64_t ce0 = gpu::prefill_int8_calls;
        const Array l_exact = mx::contiguous(run_prefill(s_exact, seg, false, vf::precision::exact));
        mx::eval(l_exact);
        require(gpu::prefill_int8_calls == ce0, "Plan::EXACT must record 0 trellis::prefill_int8_calls");

        const uint64_t cc0 = gpu::prefill_int8_calls;
        const Array l_c = mx::contiguous(run_prefill(s_c, seg, false, vf::precision::c_ds41_prefill));
        mx::eval(l_c);
        require(gpu::prefill_int8_calls == cc0, "Plan::C_DS41_PREFILL must record 0 trellis::prefill_int8_calls");

        const uint64_t ci0 = gpu::prefill_int8_calls;
        const Array l_i8 = mx::contiguous(run_prefill(s_i8, seg, false, vf::precision::k_ds41_prefill_int8));
        mx::eval(l_i8);
        require(gpu::prefill_int8_calls > ci0, "Plan::K_DS41_PREFILL_INT8 must dispatch dense INT8 prefill");
        require(mx::all(mx::isfinite(l_i8)).item<bool>(), "Plan::K_DS41_PREFILL_INT8 logits must be finite");

        const ds::PrefillSegment cone_prefix{.tokens = tokens, .is_image = {}, .flush_cone = false, .emit_logits = false};
        const ds::PrefillSegment cone_tail{.tokens = {18, 19, 20, 21, 22}, .is_image = {}};
        const uint64_t ccone0 = gpu::prefill_int8_calls;
        run_prefill(s_cone, cone_prefix, true, vf::precision::k_ds41_prefill_int8);
        const uint64_t ccone_mid = gpu::prefill_int8_calls;
        require(ccone_mid > ccone0, "DS_CONE encoder must dispatch dense INT8 prefill");
        const Array l_cone = mx::contiguous(run_prefill(s_cone, cone_tail, true, vf::precision::k_ds41_prefill_int8));
        mx::eval(l_cone);
        require(gpu::prefill_int8_calls > ccone_mid, "DS_CONE decoder replay must dispatch dense INT8 prefill");
        require(mx::all(mx::isfinite(l_cone)).item<bool>(), "DS_CONE dense INT8 logits must be finite");
    }

    std::cout << "PASS: prefill_int8_nax_guards (offset==4u, ENV=0, M==0/rows<=16/CPU/exact/rot8192, "
                 "row-isolated NaN/Inf/subnormal/-0.0, T2..T4, ROT 128..4096, rms_norm_rot512, DS-V4.1 e2e)\n";
}

void test_shared_swiglu_quant() {
    std::mt19937 rng(583);
    const auto equal_bytes = [](const Array& got, const Array& want, const std::string& label) {
        require(got.shape() == want.shape() && got.dtype() == want.dtype() &&
                    std::memcmp(got.data<uint8_t>(), want.data<uint8_t>(), want.nbytes()) == 0,
                label);
    };
    const auto value = [&] { return Bf(float(int(rng() % 4097) - 2048) / 128.0f); };
    constexpr uint16_t special[] = {0x7fc0, 0x7f80, 0xff80, 0x0001, 0x0000, 0x8000};
    constexpr int widths[] = {17, 64, 256, 512, 2048};
    for (const int rot : {128, 256, 512, 1024, 2048, 4096}) {
        const int k = rot >= 2048 ? 2 * rot : 3 * rot;
        const auto weights = make_weights(TrellisCode::T6, 256, k, rot, rng);
        const auto& tr = *weights.trellis_linear("proj");
        std::vector<Bf> gate_row(k), up_row(k);
        std::generate(gate_row.begin(), gate_row.end(), value);
        std::generate(up_row.begin(), up_row.end(), value);
        for (const int rows : widths) {
            const int total = rows * k;
            std::vector<Bf> gate_host(size_t(total) + 2), up_host(size_t(total) + 2);
            for (int r = 0; r < rows; ++r) {
                std::copy(gate_row.begin(), gate_row.end(), gate_host.begin() + 2 + r * k);
                std::copy(up_row.begin(), up_row.end(), up_host.begin() + 2 + r * k);
            }
            for (size_t i = 0; i < std::size(special); ++i) {
                const size_t offset = 2 + (i + 1) * size_t(k);
                const auto edge = std::bit_cast<Bf>(special[i]);
                gate_host[offset] = edge;
                up_host[offset + 1] = edge;
            }
            const auto offset_view = [&](const std::vector<Bf>& host) {
                const Array flat(host.data(), {total + 2}, mx::bfloat16);
                return mx::reshape(mx::slice(flat, {2}, {total + 2}), {rows, k});
            };
            const auto gate = offset_view(gate_host);
            const auto up = offset_view(up_host);
            mx::eval({gate, up});
            require(gate.offset() == 4u && up.offset() == 4u &&
                        gate.flags().row_contiguous && up.flags().row_contiguous,
                    "shared SwiGLU inputs must be row contiguous with byte offset 4");
            for (const float limit : {0.0f, 7.0f}) {
                const auto hits = gpu::shared_swiglu_quant_calls;
                const auto got = gpu::swiglu_rotate_quant_g128(tr, gate, up, limit);
                const auto want = gpu::rotate_quant_g128(
                    tr, gpu::swiglu_clamped_bf16_pair(gate, up, limit));
                require(gpu::shared_swiglu_quant_calls == hits + 1u,
                        "shared SwiGLU quantization must dispatch once");
                mx::eval(got);
                mx::eval(want);
                const auto label = "shared SwiGLU quant ROT=" + std::to_string(rot) +
                                   " rows=" + std::to_string(rows) +
                                   " limit=" + std::to_string(limit);
                for (size_t i = 0; i < got.size(); ++i) {
                    equal_bytes(got[i], want[i], label + " output=" + std::to_string(i));
                    const size_t row_bytes = got[i].nbytes() / rows;
                    const auto* p = got[i].data<uint8_t>();
                    for (size_t r = std::size(special) + 1; r < size_t(rows); ++r) {
                        require(std::memcmp(p, p + r * row_bytes, row_bytes) == 0,
                                label + " special values crossed a row boundary");
                    }
                }
            }
        }
        if (rot >= 2048) {
            constexpr int rows2 = 64;
            const int total2 = rows2 * k;
            std::vector<Bf> gate_h2(size_t(total2) + 1), up_h2(size_t(total2) + 1);
            gate_h2[0] = std::bit_cast<Bf>(uint16_t(0x7fc0));
            up_h2[0] = std::bit_cast<Bf>(uint16_t(0x7fc0));
            for (int r = 0; r < rows2; ++r) {
                std::copy(gate_row.begin(), gate_row.end(), gate_h2.begin() + 1 + size_t(r) * k);
                std::copy(up_row.begin(), up_row.end(), up_h2.begin() + 1 + size_t(r) * k);
            }
            const Array gflat(gate_h2.data(), {total2 + 1}, mx::bfloat16);
            const Array uflat(up_h2.data(), {total2 + 1}, mx::bfloat16);
            const Array g2 = mx::reshape(mx::slice(gflat, {1}, {total2 + 1}), {rows2, k});
            const Array u2 = mx::reshape(mx::slice(uflat, {1}, {total2 + 1}), {rows2, k});
            mx::eval({g2, u2});
            require(g2.offset() == 2u && u2.offset() == 2u &&
                        g2.flags().row_contiguous && u2.flags().row_contiguous,
                    "shared SwiGLU +2B inputs must be row contiguous with byte offset 2");
            const auto hits2 = gpu::shared_swiglu_quant_calls;
            const auto got2 = gpu::swiglu_rotate_quant_g128(tr, g2, u2, 7.0f);
            const auto want2 = gpu::rotate_quant_g128(
                tr, gpu::swiglu_clamped_bf16_pair(g2, u2, 7.0f));
            require(gpu::shared_swiglu_quant_calls == hits2 + 1u,
                    "shared SwiGLU +2B quantization must dispatch once");
            mx::eval(got2);
            mx::eval(want2);
            for (size_t i = 0; i < got2.size(); ++i) {
                equal_bytes(got2[i], want2[i],
                            "shared SwiGLU quant +2B ROT=" + std::to_string(rot) +
                                " output=" + std::to_string(i));
            }
        }
        const auto hits = gpu::shared_swiglu_quant_calls;
        const auto empty = mx::zeros({0, k}, mx::bfloat16);
        const auto quantized = gpu::swiglu_rotate_quant_g128(tr, empty, empty, 7.0f);
        require(quantized[0].shape() == mx::Shape{0, k} &&
                    quantized[1].shape() == mx::Shape{0, k / 128} &&
                    quantized[2].shape() == quantized[1].shape() &&
                    gpu::shared_swiglu_quant_calls == hits,
                "empty shared SwiGLU quantization must skip dispatch");
    }

    constexpr int hidden = 256, inter = 2048;
    vf::Weights weights;
    add_trellis_weights(weights, "gate", TrellisCode::T6, inter, hidden, 256, rng);
    const Array signs = weights.trellis_linear("gate")->isign;
    add_trellis_weights(weights, "up", TrellisCode::T6, inter, hidden, 256, rng, &signs);
    add_trellis_weights(weights, "down", TrellisCode::T6, hidden, inter, 256, rng);
    add_trellis_weights(weights, "wide_down", TrellisCode::T6, hidden, inter, 2048, rng);
    const auto& tr1 = *weights.trellis_linear("gate");
    const auto& tr3 = *weights.trellis_linear("up");
    const auto& tr2 = *weights.trellis_linear("down");
    const auto& wide_tr2 = *weights.trellis_linear("wide_down");
    ScopedEnv int8("VESPERFORGE_TRELLIS_LINEAR_PREFILL_INT8", "1");
    ScopedEnv enabled("VESPERFORGE_TRELLIS_SHARED_SWIGLU_QUANT", "1");
    gpu::PrefillInt8Scope scope(true);
    require(gpu::prefill_int8_should_run(wide_tr2), "wide down projection must support baseline INT8");
    for (const int rows : widths) {
        std::vector<Bf> host(size_t(rows) * hidden);
        std::generate(host.begin(), host.end(), value);
        const Array x(host.data(), {rows, hidden}, mx::bfloat16);
        const auto hits = gpu::shared_swiglu_quant_calls;
        const auto got = gpu::try_project_shared_ffn_prefill_int8(tr1, tr3, tr2, x, 7.0f);
        require(got.has_value() && gpu::shared_swiglu_quant_calls == hits + 1u,
                "shared expert must dispatch fused quantization once");
        const auto act = gpu::project_paired_swiglu(tr1, tr3, x, 7.0f);
        require(act.has_value(), "shared expert baseline paired SwiGLU must dispatch");
        const auto want = gpu::project_linear(tr2, *act);
        mx::eval({*got, want});
        equal_bytes(*got, want, "shared expert 0-ULP rows=" + std::to_string(rows));
        const auto got_wide = gpu::try_project_shared_ffn_prefill_int8(tr1, tr3, wide_tr2, x, 7.0f);
        require(got_wide.has_value() && gpu::shared_swiglu_quant_calls == hits + 2u,
                "ROT=2048 shared expert must dispatch fused quantization once");
        const auto want_wide = gpu::project_linear(wide_tr2, *act);
        mx::eval({*got_wide, want_wide});
        equal_bytes(*got_wide, want_wide, "shared expert ROT=2048 0-ULP rows=" + std::to_string(rows));
        {
            ScopedEnv disabled("VESPERFORGE_TRELLIS_SHARED_SWIGLU_QUANT", "0");
            require(!gpu::try_project_shared_ffn_prefill_int8(tr1, tr3, tr2, x, 7.0f),
                    "ENV=0 shared expert must use the baseline");
            require(!gpu::try_project_shared_ffn_prefill_int8(tr1, tr3, wide_tr2, x, 7.0f),
                    "ENV=0 ROT=2048 shared expert must use the baseline");
        }
        {
            ScopedEnv scalar_wide("VESPERFORGE_TRELLIS_DENSE_QUANT_WIDE_ROT_VEC", "0");
            require(!gpu::try_project_shared_ffn_prefill_int8(tr1, tr3, wide_tr2, x, 7.0f),
                    "WIDE_ROT_VEC=0 ROT=2048 shared expert must use the baseline");
            const auto want_wide_scalar = gpu::project_linear(wide_tr2, *act);
            mx::eval(want_wide_scalar);
            equal_bytes(*got_wide, want_wide_scalar,
                        "shared expert ROT=2048 scalar fallback 0-ULP rows=" + std::to_string(rows));
        }
        require(gpu::shared_swiglu_quant_calls == hits + 2u, "shared expert fallback must skip fusion");
    }

    // Production DS-V4.1 shared_experts.w2 shape: K=8192, N=5120, ROT=4096.
    {
        constexpr int prod_in = 256, prod_inter = 8192, prod_out = 5120;
        vf::Weights prod_weights;
        add_trellis_weights(prod_weights, "gate", TrellisCode::T3, prod_inter, prod_in, 256, rng);
        const Array prod_signs = prod_weights.trellis_linear("gate")->isign;
        add_trellis_weights(prod_weights, "up", TrellisCode::T3, prod_inter, prod_in, 256, rng, &prod_signs);
        add_trellis_weights(prod_weights, "down", TrellisCode::T3, prod_out, prod_inter, 4096, rng);
        const auto& p_tr1 = *prod_weights.trellis_linear("gate");
        const auto& p_tr3 = *prod_weights.trellis_linear("up");
        const auto& p_tr2 = *prod_weights.trellis_linear("down");
        require(gpu::prefill_int8_should_run(p_tr2), "ROT=4096 down projection must support baseline INT8");
        for (const int rows : {64, 256}) {
            std::vector<Bf> host(size_t(rows) * prod_in);
            std::generate(host.begin(), host.end(), value);
            const Array x(host.data(), {rows, prod_in}, mx::bfloat16);
            const auto hits = gpu::shared_swiglu_quant_calls;
            const auto got = gpu::try_project_shared_ffn_prefill_int8(p_tr1, p_tr3, p_tr2, x, 7.0f);
            require(got.has_value() && gpu::shared_swiglu_quant_calls == hits + 1u,
                    "ROT=4096 shared expert must dispatch fused quantization once");
            const auto act = gpu::project_paired_swiglu(p_tr1, p_tr3, x, 7.0f);
            require(act.has_value(), "ROT=4096 shared expert baseline paired SwiGLU must dispatch");
            const auto want = gpu::project_linear(p_tr2, *act);
            mx::eval({*got, want});
            equal_bytes(*got, want, "shared expert ROT=4096 0-ULP rows=" + std::to_string(rows));
            {
                ScopedEnv disabled("VESPERFORGE_TRELLIS_SHARED_SWIGLU_QUANT", "0");
                require(!gpu::try_project_shared_ffn_prefill_int8(p_tr1, p_tr3, p_tr2, x, 7.0f),
                        "ENV=0 ROT=4096 shared expert must use the baseline");
            }
            {
                ScopedEnv scalar_wide("VESPERFORGE_TRELLIS_DENSE_QUANT_WIDE_ROT_VEC", "0");
                require(!gpu::try_project_shared_ffn_prefill_int8(p_tr1, p_tr3, p_tr2, x, 7.0f),
                        "WIDE_ROT_VEC=0 ROT=4096 shared expert must use the baseline");
                const auto want_scalar = gpu::project_linear(p_tr2, *act);
                mx::eval(want_scalar);
                equal_bytes(*got, want_scalar,
                            "shared expert ROT=4096 scalar fallback 0-ULP rows=" + std::to_string(rows));
            }
            require(gpu::shared_swiglu_quant_calls == hits + 1u,
                    "ROT=4096 shared expert fallback must skip fusion");
        }
    }
    std::cout << "PASS: shared_swiglu_quant (0 ULP for six rotations 128..4096, offset 2/4, edge values, production K=8192 N=5120 ROT=4096 and dual fallback)\n";
}

void test_dense_quant_wide_rot_vec() {
    std::mt19937 rng(606);
    const auto equal_bytes = [](const Array& got, const Array& want, const std::string& label) {
        require(got.shape() == want.shape() && got.dtype() == want.dtype() &&
                    got.nbytes() == want.nbytes() &&
                    std::memcmp(got.data<uint8_t>(), want.data<uint8_t>(), want.nbytes()) == 0,
                label);
    };
    const auto value = [&] { return Bf(float(int(rng() % 4097) - 2048) / 128.0f); };
    // Row 0: normal finite baseline; Row 1: qNaN isolated; Row 2: +Inf; Row 3: -Inf;
    // Row 4: subnormal + -0.0 + +0.0 finite edge values; Rows 5..: identical copies of Row 0.
    constexpr uint16_t special_bits[] = {0x7fc0, 0x7f80, 0xff80, 0x0001};
    struct WideCase {
        int n, k, rot;
    };
    constexpr WideCase cases[] = {
        {256, 8192, 4096},
        {256, 4096, 4096},
        {256, 2048, 2048},
    };
    constexpr int row_counts[] = {8, 64, 256};

    for (const auto& c : cases) {
        const auto weights = make_weights(TrellisCode::T3, c.n, c.k, c.rot, rng);
        const auto& tr = *weights.trellis_linear("proj");
        std::vector<Bf> base_row(c.k);
        std::generate(base_row.begin(), base_row.end(), value);

        for (const int rows : row_counts) {
            const int total = rows * c.k;
            // Lead with 1 BF16 element (+2B byte offset) to test 2-byte aligned packed_bfloat4 loads.
            std::vector<Bf> host(size_t(total) + 1);
            host[0] = std::bit_cast<Bf>(uint16_t(0x7fc0));
            for (int r = 0; r < rows; ++r) {
                std::copy(base_row.begin(), base_row.end(), host.begin() + 1 + size_t(r) * c.k);
            }
            // Isolated non-finite rows (1: NaN, 2: +Inf, 3: -Inf) and finite special row (4: subnormal/-0.0/+0.0).
            host[1 + 1 * size_t(c.k) + 7] = std::bit_cast<Bf>(special_bits[0]);
            host[1 + 2 * size_t(c.k) + 13] = std::bit_cast<Bf>(special_bits[1]);
            host[1 + 3 * size_t(c.k) + 29] = std::bit_cast<Bf>(special_bits[2]);
            host[1 + 4 * size_t(c.k) + 0] = std::bit_cast<Bf>(special_bits[3]);
            host[1 + 4 * size_t(c.k) + 1] = std::bit_cast<Bf>(uint16_t(0x8000));
            host[1 + 4 * size_t(c.k) + 2] = std::bit_cast<Bf>(uint16_t(0x0000));

            const Array flat(host.data(), {total + 1}, mx::bfloat16);
            const Array x = mx::reshape(mx::slice(flat, {1}, {total + 1}), {rows, c.k});
            mx::eval(x);
            require(x.offset() == 2u && x.flags().row_contiguous,
                    "wide rot int8 quant input must be row contiguous with +2B byte offset");

            std::vector<Array> got_q, want_q;
            Array got_y(0.0f), want_y(0.0f);
            {
                ScopedEnv env("VESPERFORGE_TRELLIS_DENSE_QUANT_WIDE_ROT_VEC", "1");
                const uint64_t hits_before = gpu::dense_quant_wide_rot_vec_hits.load(std::memory_order_relaxed);
                got_q = gpu::rotate_quant_g128(tr, x);
                got_y = gpu::dense_prefill_int8_nax(tr, got_q, rows);
                mx::eval(got_q);
                mx::eval(got_y);
                mx::synchronize();
                const uint64_t hits_after = gpu::dense_quant_wide_rot_vec_hits.load(std::memory_order_relaxed);
                require(hits_after == hits_before + 1u,
                        "wide rot int8 quant ENV=1 must dispatch vectorized kernel");
            }
            {
                ScopedEnv env("VESPERFORGE_TRELLIS_DENSE_QUANT_WIDE_ROT_VEC", "0");
                const uint64_t hits_before = gpu::dense_quant_wide_rot_vec_hits.load(std::memory_order_relaxed);
                want_q = gpu::rotate_quant_g128(tr, x);
                want_y = gpu::dense_prefill_int8_nax(tr, want_q, rows);
                mx::eval(want_q);
                mx::eval(want_y);
                mx::synchronize();
                const uint64_t hits_after = gpu::dense_quant_wide_rot_vec_hits.load(std::memory_order_relaxed);
                require(hits_after == hits_before,
                        "wide rot int8 quant ENV=0 must fall back to scalar kernel");
            }

            const auto tag = "wide_rot_int8 K=" + std::to_string(c.k) +
                             " ROT=" + std::to_string(c.rot) + " rows=" + std::to_string(rows);
            for (size_t i = 0; i < 3; ++i) {
                equal_bytes(got_q[i], want_q[i], tag + " q_out=" + std::to_string(i));
                // Verify isolated special rows did not contaminate normal rows 5..rows-1.
                const size_t row_bytes = got_q[i].nbytes() / size_t(rows);
                const auto* p = got_q[i].data<uint8_t>();
                for (int r = 5; r < rows; ++r) {
                    require(std::memcmp(p, p + size_t(r) * row_bytes, row_bytes) == 0,
                            tag + " special values crossed a row boundary");
                }
            }
            equal_bytes(got_y, want_y, tag + " dense_prefill_int8_nax e2e");
        }

        // rows == 0 early exit must return empty shapes without launching kernel.
        {
            ScopedEnv env("VESPERFORGE_TRELLIS_DENSE_QUANT_WIDE_ROT_VEC", "1");
            const uint64_t hits_before = gpu::dense_quant_wide_rot_vec_hits.load(std::memory_order_relaxed);
            const Array empty = mx::zeros({0, c.k}, mx::bfloat16);
            const auto out = gpu::rotate_quant_g128(tr, empty);
            require(out.size() == 3u &&
                        out[0].shape() == mx::Shape{0, c.k} &&
                        out[1].shape() == mx::Shape{0, c.k / 128} &&
                        out[2].shape() == mx::Shape{0, c.k / 128},
                    "wide rot int8 quant rows=0 must return empty shapes");
            require(gpu::dense_quant_wide_rot_vec_hits.load(std::memory_order_relaxed) == hits_before,
                    "wide rot int8 quant rows=0 must early exit before dispatch");
        }
    }
    std::cout << "PASS: dense_quant_wide_rot_vec (0 ULP for K=8192/4096 ROT=4096 and K=2048 ROT=2048, +2B slice, isolated NaN/Inf/-0.0, rows=0, ENV=0 fallback)\n";
}

void test_narrow_query_projection_decode(bool single_target) {
    namespace ds = vf::dsv41;
    auto cfg = ds::Config::mini_4();
    cfg.q_lora_rank = 1536;
    std::mt19937 rng(1536512);
    for (const bool trellis : {false, true}) {
        auto model = vf::test::build_mini_model(cfg);
        const auto ap = model.layer_key(single_target ? 0 : 1) + ".attn";
        std::vector<std::string> keys{ap + ".wq_b"};
        if (!single_target) keys.push_back(ap + ".indexer.wq_b");
        if (trellis) {
            const Array signs = mx::zeros({3, 16}, mx::uint32);
            mx::eval(signs);
            for (const auto& key : keys) {
                const int n = model.weights.get(key + ".weight").shape(0);
                model.weights.tensors.erase(key + ".weight");
                add_trellis_weights(model.weights, key, TrellisCode::T3, n, 1536, 512, rng, &signs);
            }
        } else {
            for (const auto& key : keys) {
                const auto packed = mx::quantize(model.weights.get(key + ".weight"), 64, 4, "affine");
                model.weights.tensors.insert_or_assign(key + ".weight", packed[0]);
                model.weights.tensors.emplace(key + ".scales", packed[1]);
                model.weights.tensors.emplace(key + ".biases", packed[2]);
            }
        }
        const auto prepare_and_decode = [&](const char* enabled) {
            ScopedEnv env("VESPERFORGE_DSV41_FUSED_Q_NORM_ROT512", enabled);
            // The mini fixture has a small output dimension. Keep its rotation separate
            // from the NAX projection to exercise the same route as the large projection.
            ScopedEnv nsplit("VESPERFORGE_TRELLIS_ADAPTIVE_NSPLIT", single_target ? "0" : "1");
            const int lanes = single_target ? 4 : 1;
            std::vector<std::unique_ptr<ds::Session>> owned;
            std::vector<ds::Session*> sessions;
            for (int lane = 0; lane < lanes; ++lane) {
                owned.push_back(std::make_unique<ds::Session>(cfg, 32));
                sessions.push_back(owned.back().get());
            }
            const ds::PrefillSegment segment{.tokens = {1, 2, 3, 4}, .is_image = {}};
            std::vector<Array> logits;
            ds::forward_prefill_cohort(model, sessions, std::vector<ds::PrefillSegment>(lanes, segment),
                                       nullptr, vf::precision::exact, false, logits);
            mx::eval(logits);
            const auto hits = gpu::rms_norm_rot512_hits.load();
            Array result(0.0f);
            const std::vector<int32_t> tokens(lanes, 5);
            ds::forward_decode_batch(model, sessions, tokens, nullptr, nullptr,
                                     vf::precision::exact, result, false);
            result = mx::contiguous(result);
            mx::eval(result);
            mx::synchronize();
            const auto expected = uint64_t(trellis && enabled[0] == '1');
            require(gpu::rms_norm_rot512_hits.load() == hits + expected,
                    "DeepSeek narrow decode fused projection count");
            return result;
        };
        const Array stock = prepare_and_decode("0");
        const Array fused = prepare_and_decode("1");
        require(stock.shape() == fused.shape() && stock.dtype() == fused.dtype() &&
                    std::memcmp(stock.data<uint8_t>(), fused.data<uint8_t>(), stock.nbytes()) == 0,
                "DeepSeek narrow decode output must match the stock projection at 0 ULP");
    }
}

void test_prefill_paired_swiglu_0ulp() {
    std::mt19937 rng(6432026);
    gpu::PrefillInt8Scope no_int8(false);

    auto run_case = [&](TrellisCode code1, TrellisCode code3, int n, int k, int rot_in, int rows,
                        bool same_signs, float limit, const Array* custom_x,
                        const std::string& label) {
        vf::Weights weights;
        add_trellis_weights(weights, "w1", code1, n, k, rot_in, rng);
        const auto& w1 = *weights.trellis_linear("w1");
        add_trellis_weights(weights, "w3", code3, n, k, rot_in, rng,
                            same_signs ? &w1.isign : nullptr);
        const auto& w3 = *weights.trellis_linear("w3");
        require(gpu::same_input_signs(w1, w3) == same_signs, label + " sign setup");

        Array x = custom_x ? *custom_x : [&] {
            std::vector<Bf> values(size_t(rows) * k);
            for (auto& v : values) v = Bf(float(int(rng() % 2047) - 1023) / 64.0f);
            return Array(values.data(), {rows, k}, mx::bfloat16);
        }();
        mx::eval(x);

        Array stock(0.0f);
        {
            ScopedEnv off("VESPERFORGE_TRELLIS_PREFILL_PAIRED_SWIGLU", "0");
            const uint64_t r0 = gpu::nax_shared_rotate_calls;
            require(!gpu::project_paired_swiglu(w1, w3, x, limit).has_value(),
                    label + " env=0 must return nullopt");
            require(gpu::nax_shared_rotate_calls == r0,
                    label + " env=0 must not increment shared rotate counter");
            stock = vf::dsv41::swiglu_clamped_bf16(
                gpu::project_linear(w1, x), gpu::project_linear(w3, x), limit, mx::bfloat16);
            stock = mx::contiguous(stock);
            mx::eval(stock);
        }
        {
            ScopedEnv on("VESPERFORGE_TRELLIS_PREFILL_PAIRED_SWIGLU", "1");
            const uint64_t r0 = gpu::nax_shared_rotate_calls;
            const uint64_t p0 = gpu::nax_prefill_calls;
            const auto out = gpu::project_paired_swiglu(w1, w3, x, limit);
            if (!same_signs) {
                require(!out.has_value(), label + " distinct signs must return nullopt");
                require(gpu::nax_shared_rotate_calls == r0, label + " distinct signs counter");
                return;
            }
            require(out.has_value(), label + " env=1 must dispatch");
            require(gpu::nax_shared_rotate_calls == r0 + 1u &&
                    gpu::nax_prefill_calls == p0 + 2u,
                    label + " env=1 must increment shared rotate and prefill counters");
            const Array fused = mx::contiguous(*out);
            mx::eval(fused);
            mx::synchronize();
            require(stock.shape() == fused.shape() && stock.dtype() == fused.dtype(),
                    label + " shape/dtype mismatch");
            if (std::memcmp(stock.data<uint8_t>(), fused.data<uint8_t>(), stock.nbytes()) != 0) {
                equal_bits({fused.data<Bf>(), fused.size()}, {stock.data<Bf>(), stock.size()}, label);
            }
        }
    };

    // Cover rows across non-preunpack (32..513) and preunpacked (1025), codes, sign sharing, and limits.
    constexpr int row_cases[] = {32, 33, 64, 65, 256, 512, 513, 1025};
    constexpr TrellisCode code_cases[] = {TrellisCode::T2p5, TrellisCode::T3, TrellisCode::T6};
    for (const int rows : row_cases) {
        const TrellisCode code = code_cases[rows % 3];
        const bool same_signs = (rows != 65 && rows != 513);
        const float limit = (rows % 2 == 0) ? 7.0f : 0.0f;
        run_case(code, code, 256, 512, 256, rows, same_signs, limit, nullptr,
                 "prefill_paired_rows_" + std::to_string(rows));
    }

    // Cover all three codes plus mixed code (T2p5 + T3) on both routes and distinct-sign fallback.
    for (const TrellisCode code : code_cases) {
        for (const bool same_signs : {true, false}) {
            run_case(code, code, 256, 512, 256, 65, same_signs, 7.0f, nullptr,
                     "prefill_paired_nonpreunpack_c" + std::to_string(int(code)) +
                     "_s" + std::to_string(int(same_signs)));
            run_case(code, code, 256, 512, 256, 1025, same_signs, 7.0f, nullptr,
                     "prefill_paired_preunpacked_c" + std::to_string(int(code)) +
                     "_s" + std::to_string(int(same_signs)));
        }
    }
    run_case(TrellisCode::T2p5, TrellisCode::T3, 256, 512, 256, 1025, true, 7.0f, nullptr,
             "prefill_paired_mixed_code");

    // Cover rot_in in {128, 256, 512, 1024, 2048}.
    for (const int rot_in : {128, 256, 512, 1024, 2048}) {
        run_case(TrellisCode::T2p5, TrellisCode::T2p5, 256, 2048, rot_in, 65, true, 7.0f, nullptr,
                 "prefill_paired_rot_" + std::to_string(rot_in));
    }

    // Verify limit changes do not reuse stale cached values on identical weights and inputs.
    {
        constexpr int n = 256, k = 512, rot_in = 256, rows = 64;
        vf::Weights weights;
        add_trellis_weights(weights, "w1", TrellisCode::T2p5, n, k, rot_in, rng);
        const auto& w1 = *weights.trellis_linear("w1");
        add_trellis_weights(weights, "w3", TrellisCode::T2p5, n, k, rot_in, rng, &w1.isign);
        const auto& w3 = *weights.trellis_linear("w3");
        std::vector<Bf> values(size_t(rows) * k);
        for (auto& v : values) v = Bf(float(int(rng() % 2047) - 1023) / 16.0f);
        const Array x(values.data(), {rows, k}, mx::bfloat16);
        mx::eval(x);
        ScopedEnv on("VESPERFORGE_TRELLIS_PREFILL_PAIRED_SWIGLU", "1");
        auto check_limit = [&](float lim) {
            const auto fused_opt = gpu::project_paired_swiglu(w1, w3, x, lim);
            require(fused_opt.has_value(), "limit switch must dispatch");
            const Array fused = mx::contiguous(*fused_opt);
            const Array stock = mx::contiguous(vf::dsv41::swiglu_clamped_bf16(
                gpu::project_linear(w1, x), gpu::project_linear(w3, x), lim, mx::bfloat16));
            mx::eval(fused, stock);
            mx::synchronize();
            equal_bits({fused.data<Bf>(), fused.size()}, {stock.data<Bf>(), stock.size()},
                       "prefill_paired_limit_" + std::to_string(lim));
            return fused;
        };
        const Array out_lim7 = check_limit(7.0f);
        const Array out_lim0 = check_limit(0.0f);
        const Array out_lim1 = check_limit(1.0f);
        require(std::memcmp(out_lim0.data<uint8_t>(), out_lim1.data<uint8_t>(), out_lim0.nbytes()) != 0,
                "changing limit must change output");
        (void)out_lim7;
    }

    // Edge values: NaN, -0.0, subnormals, and large magnitudes on both non-preunpack and preunpacked routes.
    for (const int rows : {33, 1025}) {
        constexpr int n = 256, k = 512, rot_in = 256;
        std::vector<Bf> values(size_t(rows) * k, Bf(0.0f));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < k; ++c) {
                values[size_t(r) * k + c] = Bf(float(int(rng() % 1023) - 511) / 128.0f);
            }
        }
        for (int c = 0; c < k; ++c) values[c] = std::bit_cast<Bf>(uint16_t(0x8000u));
        for (int c = 0; c < k; ++c) {
            values[size_t(1) * k + c] = std::bit_cast<Bf>(uint16_t((c & 1) ? 0x8001u : 0x0001u));
        }
        for (int c = 0; c < k; ++c) {
            values[size_t(2) * k + c] = Bf((c & 1) ? -12000.0f : 12000.0f);
        }
        values[size_t(3) * k] = std::bit_cast<Bf>(uint16_t(0x7FC0u));
        values[size_t(rows - 1) * k + (k - 1)] = std::bit_cast<Bf>(uint16_t(0xFFC0u));
        const Array x(values.data(), {rows, k}, mx::bfloat16);
        for (const float limit : {0.0f, 7.0f}) {
            run_case(TrellisCode::T2p5, TrellisCode::T2p5, n, k, rot_in, rows, true, limit, &x,
                     "prefill_paired_edge_r" + std::to_string(rows) + "_lim" + std::to_string(int(limit)));
        }
    }
    std::cout << "Trellis prefill paired SwiGLU shared-rotation 0-ULP parity passed\n";
}

void test_rms_norm_rotate_256_dsv41_0ulp_and_guards() {
    constexpr int K = 1280, ROT = 256;
    const float eps = 1e-6f;
    std::mt19937 rng(1280256);

    auto memcmp_eq = [](const Array& a, const Array& b, const std::string& label) {
        require(a.shape() == b.shape() && a.dtype() == b.dtype(), label + " shape/dtype mismatch");
        const Array ac = mx::contiguous(a);
        const Array bc = mx::contiguous(b);
        mx::eval(ac, bc);
        mx::synchronize();
        require(std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0,
                label + " bitwise mismatch");
    };

    std::vector<float> w_host(K);
    for (int i = 0; i < K; ++i) {
        w_host[static_cast<size_t>(i)] = 0.55f + 0.0015f * static_cast<float>(i % 256);
    }
    const Array w_bf16 = mx::astype(Array(w_host.data(), {K}, mx::float32), mx::bfloat16);
    const Array w_f32(w_host.data(), {K}, mx::float32);
    mx::eval(w_bf16, w_f32);

    // Large N primary (wq_b-like) and siblings: same-code same-isign, mixed-code same-isign, diff-isign.
    constexpr int primary_n = 24576;
    constexpr int sib_n = 256;
    auto w_primary = make_weights(TrellisCode::T3, primary_n, K, ROT, rng);
    auto w_sib_same = make_weights(TrellisCode::T3, sib_n, K, ROT, rng);
    auto w_sib_t4 = make_weights(TrellisCode::T4, primary_n, K, ROT, rng);
    auto w_sib_diff = make_weights(TrellisCode::T3, sib_n, K, ROT, rng);
    const auto& tr_p = *w_primary.trellis_linear("proj");
    vf::TrellisLinearEntry sib_same = *w_sib_same.trellis_linear("proj");
    sib_same.isign = tr_p.isign;
    sib_same.signs_concat = mx::concatenate({mx::flatten(tr_p.isign), mx::flatten(sib_same.osign)}, 0);
    vf::TrellisLinearEntry sib_t4 = *w_sib_t4.trellis_linear("proj");
    sib_t4.isign = tr_p.isign;
    sib_t4.signs_concat = mx::concatenate({mx::flatten(tr_p.isign), mx::flatten(sib_t4.osign)}, 0);
    const auto& sib_diff = *w_sib_diff.trellis_linear("proj");
    mx::eval({sib_same.signs_concat, sib_t4.signs_concat, sib_diff.signs_concat});
    require(gpu::same_input_signs(tr_p, sib_same) && gpu::same_input_signs(tr_p, sib_t4),
            "rot256 sibling same_input_signs setup");
    require(!gpu::same_input_signs(tr_p, sib_diff), "rot256 sibling diff_input_signs setup");

    // 1. Direct kernel & try_rms_norm_project_512 across rows={1,3,6,7,12,16,17,24,31,32,64},
    //    offset()==4u slice, -0.0, 0x0001 subnormal, and row-isolated qNaN/+-Inf.
    {
        ScopedEnv en("VESPERFORGE_DSV41_FUSED_Q_NORM_ROT512", "1");
        constexpr int row_cases[] = {1, 3, 6, 7, 12, 16, 17, 24, 31, 32, 64};
        for (const int rows : row_cases) {
            std::vector<uint16_t> flat_bits(static_cast<size_t>(rows) * K + 2u, 0u);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < K; ++c) {
                    const float v = static_cast<float>(((r * 31 + c * 17) % 41) - 20) * 0.0625f;
                    flat_bits[2u + static_cast<size_t>(r) * K + static_cast<size_t>(c)] =
                        std::bit_cast<uint16_t>(Bf(v));
                }
            }
            flat_bits[2u + 0u] = 0x0001u; // bf16 min subnormal
            flat_bits[2u + 1u] = 0x8000u; // -0.0
            flat_bits[2u + 2u] = 0x0000u; // +0.0
            if (rows > 1) flat_bits[2u + 1u * K + 3u] = 0x7fc0u; // qNaN
            if (rows > 2) flat_bits[2u + 2u * K + 5u] = 0x7f80u; // +Inf
            if (rows > 3) flat_bits[2u + 3u * K + 7u] = 0xff80u; // -Inf
            const Array flat_buf(reinterpret_cast<const Bf*>(flat_bits.data()),
                                 {static_cast<int>(flat_bits.size())}, mx::bfloat16);
            const Array x = mx::reshape(
                mx::slice(flat_buf, {2}, {static_cast<int>(flat_bits.size())}), {rows, K});
            mx::eval(x);
            require(x.offset() == 4u && x.flags().row_contiguous,
                    "rot256 input must retain 4-byte slice offset");

            const Array& norm_w = (rows % 2 == 0) ? w_f32 : w_bf16;
            const Array ref_norm = vf::dsv41::rms_norm(x, norm_w, eps);
            const auto ref_rot = gpu::rotate(tr_p, ref_norm);
            for (const bool emit_normed : {false, true}) {
                const uint64_t h0 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
                const auto fused = emit_normed
                    ? gpu::rms_norm_rotate_512<true>(tr_p, x, norm_w, eps)
                    : gpu::rms_norm_rotate_512<false>(tr_p, x, norm_w, eps);
                require(gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == h0 + 1u,
                        "rot256 direct kernel hit increment");
                require(fused.size() == (emit_normed ? 3u : 2u), "rot256 output count");
                require(fused[1].shape() == mx::Shape{rows, K / ROT}, "rot256 xsum shape");
                memcmp_eq(fused[0], ref_rot[0], "rot256 xh rows=" + std::to_string(rows));
                memcmp_eq(fused[1], ref_rot[1], "rot256 xsum rows=" + std::to_string(rows));
                if (emit_normed) {
                    memcmp_eq(fused[2], ref_norm, "rot256 normed rows=" + std::to_string(rows));
                }
            }

            if (mx::metal::is_nax_available()) {
                // FP16 dispatch route across single, same-code sibling, mixed-code sibling, and diff-isign sibling.
                {
                    gpu::PrefillInt8Scope no_i8(false);
                    const Array ref_single = gpu::project_linear(tr_p, ref_norm);
                    const bool expect_single_hit =
                        rows > gpu::nax_tile_rows ||
                        (rows >= 4 && !gpu::nax_can_fuse_rotation_nsplit(tr_p, rows, gpu::nax_nsplit(tr_p)));
                    const uint64_t hs0 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
                    auto got_single = gpu::try_rms_norm_project_512(&tr_p, nullptr, x, norm_w, eps, false);
                    require(got_single.has_value() == expect_single_hit,
                            "rot256 single dispatch expectation rows=" + std::to_string(rows));
                    if (got_single) {
                        require(gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == hs0 + 1u &&
                                    !got_single->normed.has_value() && !got_single->sibling.has_value(),
                                "rot256 single fused hit & omitted normed");
                        memcmp_eq(got_single->primary, ref_single,
                                  "rot256 single proj rows=" + std::to_string(rows));
                    }

                    // Same-code same-isign sibling (wq_b + indexer.wq_b): gated off for rot256 rows < 4.
                    const std::array<const vf::TrellisLinearEntry*, 2> pair_same{&tr_p, &sib_same};
                    const auto ref_same = gpu::project_siblings(pair_same, ref_norm);
                    for (const bool emit_normed : {false, true}) {
                        const uint64_t h1 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
                        auto got_same = gpu::try_rms_norm_project_512(&tr_p, &sib_same, x, norm_w, eps, emit_normed);
                        if (rows < 4) {
                            require(!got_same.has_value() &&
                                        gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == h1,
                                    "rot256 same-code sibling must skip rows < 4 rows=" + std::to_string(rows));
                            continue;
                        }
                        require(got_same && got_same->sibling && got_same->normed.has_value() == emit_normed &&
                                    gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == h1 + 1u,
                                "rot256 same-code sibling dispatch rows=" + std::to_string(rows));
                        memcmp_eq(got_same->primary, ref_same[0],
                                  "rot256 same-code primary rows=" + std::to_string(rows));
                        memcmp_eq(*got_same->sibling, ref_same[1],
                                  "rot256 same-code sibling rows=" + std::to_string(rows));
                        if (emit_normed) {
                            memcmp_eq(*got_same->normed, ref_norm,
                                      "rot256 same-code normed rows=" + std::to_string(rows));
                        }
                        // Clean rows must remain finite despite poisoned rows 1..3.
                        const Array pc = mx::contiguous(got_same->primary);
                        const Array sc = mx::contiguous(*got_same->sibling);
                        mx::eval(pc, sc);
                        for (int r = 0; r < rows; ++r) {
                            if (r >= 1 && r <= 3) continue;
                            for (int c = 0; c < sib_n; ++c) {
                                require(std::isfinite(static_cast<float>(sc.data<Bf>()[static_cast<size_t>(r) * sib_n + c])),
                                        "rot256 sibling clean row contaminated by poison");
                            }
                            require(std::isfinite(static_cast<float>(pc.data<Bf>()[static_cast<size_t>(r) * primary_n])),
                                    "rot256 primary clean row contaminated by poison");
                        }
                    }

                    // Mixed-code same-isign sibling (T3 + T4): exercises narrow_shared_sibling for rows=7..16.
                    if (rows >= 7) {
                        const std::array<const vf::TrellisLinearEntry*, 2> pair_mix{&tr_p, &sib_t4};
                        const auto ref_mix = gpu::project_siblings(pair_mix, ref_norm);
                        const uint64_t hm0 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
                        auto got_mix = gpu::try_rms_norm_project_512(&tr_p, &sib_t4, x, norm_w, eps, false);
                        require(got_mix && got_mix->sibling && !got_mix->normed.has_value() &&
                                    gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == hm0 + 1u,
                                "rot256 mixed-code sibling must reuse rotation and omit normed rows=" +
                                    std::to_string(rows));
                        memcmp_eq(got_mix->primary, ref_mix[0],
                                  "rot256 mixed-code primary rows=" + std::to_string(rows));
                        memcmp_eq(*got_mix->sibling, ref_mix[1],
                                  "rot256 mixed-code sibling rows=" + std::to_string(rows));
                    }

                    // Distinct-isign sibling: must emit normed and leave sibling empty.
                    if (expect_single_hit) {
                        auto got_diff = gpu::try_rms_norm_project_512(&tr_p, &sib_diff, x, norm_w, eps, false);
                        require(got_diff && got_diff->normed.has_value() && !got_diff->sibling.has_value(),
                                "rot256 distinct-isign sibling must emit normed");
                        memcmp_eq(*got_diff->normed, ref_norm,
                                  "rot256 distinct-isign normed rows=" + std::to_string(rows));
                        memcmp_eq(got_diff->primary, ref_single,
                                  "rot256 distinct-isign primary rows=" + std::to_string(rows));
                    }
                }

                // INT8 prefill route (rows >= 17).
                if (rows >= 17) {
                    ScopedEnv i8_env("VESPERFORGE_TRELLIS_LINEAR_PREFILL_INT8", "1");
                    gpu::PrefillInt8Scope i8_scope(true);
                    const auto ref_q = gpu::rotate_quant_g128(tr_p, ref_norm);
                    for (const bool emit_normed : {false, true}) {
                        const auto fused_q = emit_normed
                            ? gpu::rms_norm_rotate_512_quant_g128<true>(tr_p, x, norm_w, eps)
                            : gpu::rms_norm_rotate_512_quant_g128<false>(tr_p, x, norm_w, eps);
                        require(fused_q.size() == (emit_normed ? 4u : 3u), "rot256 int8 output count");
                        memcmp_eq(fused_q[0], ref_q[0], "rot256 int8 xq rows=" + std::to_string(rows));
                        memcmp_eq(fused_q[1], ref_q[1], "rot256 int8 ascale rows=" + std::to_string(rows));
                        memcmp_eq(fused_q[2], ref_q[2], "rot256 int8 gsum rows=" + std::to_string(rows));
                        if (emit_normed) {
                            memcmp_eq(fused_q[3], ref_norm, "rot256 int8 normed rows=" + std::to_string(rows));
                        }
                    }
                    if (rows >= 32) {
                        const auto got_i8 = gpu::try_rms_norm_project_512(&tr_p, &sib_same, x, norm_w, eps, false);
                        require(got_i8 && got_i8->sibling && !got_i8->normed.has_value(),
                                "rot256 int8 try_rms_norm_project_512 dispatch");
                        const Array ref_p0 = gpu::dense_prefill_int8_nax(tr_p, ref_q, rows);
                        const Array ref_p1 = gpu::dense_prefill_int8_nax(sib_same, ref_q, rows);
                        memcmp_eq(got_i8->primary, ref_p0, "rot256 int8 primary rows=" + std::to_string(rows));
                        memcmp_eq(*got_i8->sibling, ref_p1, "rot256 int8 sibling rows=" + std::to_string(rows));
                    }
                }
            }
        }
    }

    // 2. Mini DS-V4.1 model with real q_lora_rank == 1280 (ROT=256): prefill + decode ENV=0 vs ENV=1 0-ULP + prewarm.
    if (mx::metal::is_nax_available()) {
        namespace ds = vf::dsv41;
        auto cfg = ds::Config::mini_4();
        cfg.q_lora_rank = 1280;
        auto model = vf::test::build_mini_model(cfg);
        const auto ap0 = model.layer_key(0) + ".attn";
        const auto ap1 = model.layer_key(1) + ".attn";
        const Array signs = mx::zeros({5, 8}, mx::uint32);
        mx::eval(signs);
        for (const std::string& key : {ap0 + ".wq_b", ap1 + ".wq_b", ap1 + ".indexer.wq_b"}) {
            const int n = model.weights.get(key + ".weight").shape(0);
            model.weights.tensors.erase(key + ".weight");
            add_trellis_weights(model.weights, key, TrellisCode::T3, n, 1280, 256, rng, &signs);
        }

        // Verify prewarm compiles cleanly for q_lora_rank=1280 without leaking dispatch counters.
        {
            const uint64_t h_before = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
            (void)ds::prewarm_decode(model);
            require(gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == h_before,
                    "prewarm must restore rms_norm_rot512_hits");
        }

        auto run_e2e = [&](const char* enabled) {
            ScopedEnv env("VESPERFORGE_DSV41_FUSED_Q_NORM_ROT512", enabled);
            ds::Session s(cfg, 64);
            std::vector<ds::Session*> sessions{&s};
            std::vector<int32_t> prompt(24);
            std::iota(prompt.begin(), prompt.end(), 1);
            const ds::PrefillSegment seg{.tokens = prompt, .is_image = {}, .full_logits = true};
            std::vector<Array> prefill_logits;
            const uint64_t h0 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
            ds::forward_prefill_cohort(model, sessions, {seg}, nullptr, vf::precision::exact, false, prefill_logits);
            Array p_out = mx::contiguous(prefill_logits[0]);
            mx::eval(p_out);
            mx::synchronize();
            const uint64_t h1 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
            require(h1 == h0 + (enabled[0] == '1' ? 2u : 0u),
                    "DS-V4.1 q_lora_rank=1280 prefill must hit both trellis layers");

            Array d_out(0.0f);
            ds::forward_decode_batch(model, sessions, {25}, nullptr, nullptr, vf::precision::exact, d_out, false);
            d_out = mx::contiguous(d_out);
            mx::eval(d_out);
            mx::synchronize();
            const uint64_t h2 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
            require(h2 == h1,
                    "DS-V4.1 q_lora_rank=1280 rows=1 decode must skip fused rot256 sibling path");
            return std::pair<Array, Array>{std::move(p_out), std::move(d_out)};
        };

        const auto [p0, d0] = run_e2e("0");
        const auto [p1, d1] = run_e2e("1");
        memcmp_eq(p1, p0, "DS-V4.1 q_lora_rank=1280 prefill 0-ULP");
        memcmp_eq(d1, d0, "DS-V4.1 q_lora_rank=1280 decode 0-ULP");
    }

    std::cout << "PASS: rms_norm_rotate_256_dsv41_0ulp_and_guards (K=1280 ROT=256 FP16+INT8, "
                 "same/mixed/diff siblings, offset==4u poison, mini DS-V4.1 e2e + prewarm)\n";
}

void test_grouped_8x1024_rotate_0ulp_and_peak() {
    constexpr int K = 8192;
    std::mt19937 rng(81024);

    auto memcmp_eq = [](const Array& a, const Array& b, const std::string& label) {
        require(a.shape() == b.shape() && a.dtype() == b.dtype(), label + " shape/dtype mismatch");
        const Array ac = mx::contiguous(a);
        const Array bc = mx::contiguous(b);
        mx::eval(ac, bc);
        mx::synchronize();
        require(std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0,
                label + " bitwise mismatch");
    };

    // 1. All ROT in {128, 256, 512, 1024, 2048, 4096, 8192} + scalar fallback toggles + rows={2,7,17,33,128},
    //    both evaluated offset()==4u src and unscheduled lazy Matmul -> Transpose({1,0,2}) -> Reshape.
    constexpr int rots[] = {128, 256, 512, 1024, 2048, 4096, 8192};
    constexpr int row_cases[] = {2, 7, 17, 33, 128};
    for (const int rot : rots) {
        auto weights = make_weights(TrellisCode::T3, 256, K, rot, rng);
        const auto& tr = *weights.trellis_linear("proj");

        for (const int rows : row_cases) {
            if (rows == 128 && rot != 4096 && rot != 8192) continue;
            const size_t total = static_cast<size_t>(8) * static_cast<size_t>(rows) * 1024u;
            std::vector<uint16_t> flat_bits(total + 2u, 0u);
            for (size_t i = 0; i < total; ++i) {
                const float v = static_cast<float>((static_cast<int>(i * 29u) % 41) - 20) * 0.0625f;
                flat_bits[2u + i] = std::bit_cast<uint16_t>(Bf(v));
            }
            flat_bits[2u + 0u] = 0x8000u; // -0.0
            flat_bits[2u + 1u] = 0x0001u; // subnormal
            flat_bits[2u + 1024u + 3u] = 0x7fc0u; // qNaN in row 1
            const Array flat_buf(reinterpret_cast<const Bf*>(flat_bits.data()),
                                 {static_cast<int>(flat_bits.size())}, mx::bfloat16);
            const Array src_eval = mx::reshape(
                mx::slice(flat_buf, {2}, {static_cast<int>(flat_bits.size())}), {8, rows, 1024});
            mx::eval(src_eval);
            require(src_eval.offset() == 4u && src_eval.flags().row_contiguous,
                    "grouped src_eval must retain offset()==4u");

            auto check_rotate_pair = [&](auto make_src, const std::string& tag) {
                std::vector<Array> ref, got;
                {
                    ScopedEnv off("VESPERFORGE_TRELLIS_GROUPED_ROTATE", "0");
                    const Array x_lazy = mx::reshape(mx::transpose(make_src(), {1, 0, 2}), {rows, K});
                    const uint64_t h0 = gpu::grouped_rotate_8x1024_hits.load(std::memory_order_relaxed);
                    ref = gpu::rotate(tr, x_lazy);
                    mx::eval(ref);
                    require(gpu::grouped_rotate_8x1024_hits.load(std::memory_order_relaxed) == h0,
                            tag + " ENV=0 must record 0 grouped hits");
                }
                {
                    ScopedEnv on("VESPERFORGE_TRELLIS_GROUPED_ROTATE", "1");
                    const Array x_lazy = mx::reshape(mx::transpose(make_src(), {1, 0, 2}), {rows, K});
                    const uint64_t h0 = gpu::grouped_rotate_8x1024_hits.load(std::memory_order_relaxed);
                    got = gpu::rotate(tr, x_lazy);
                    mx::eval(got);
                    require(gpu::grouped_rotate_8x1024_hits.load(std::memory_order_relaxed) == h0 + 1u,
                            tag + " ENV=1 must record +1 grouped hit");
                }
                memcmp_eq(got[0], ref[0], tag + " xh");
                memcmp_eq(got[1], ref[1], tag + " xsum");

                if (rot <= 4096) {
                    std::vector<Array> qref, qgot;
                    {
                        ScopedEnv off("VESPERFORGE_TRELLIS_GROUPED_ROTATE", "0");
                        const Array x_lazy = mx::reshape(mx::transpose(make_src(), {1, 0, 2}), {rows, K});
                        const uint64_t h0 = gpu::grouped_rotate_8x1024_hits.load(std::memory_order_relaxed);
                        qref = gpu::rotate_quant_g128(tr, x_lazy);
                        mx::eval(qref);
                        require(gpu::grouped_rotate_8x1024_hits.load(std::memory_order_relaxed) == h0,
                                tag + " quant ENV=0 must record 0 grouped hits");
                    }
                    {
                        ScopedEnv on("VESPERFORGE_TRELLIS_GROUPED_ROTATE", "1");
                        const Array x_lazy = mx::reshape(mx::transpose(make_src(), {1, 0, 2}), {rows, K});
                        const uint64_t h0 = gpu::grouped_rotate_8x1024_hits.load(std::memory_order_relaxed);
                        qgot = gpu::rotate_quant_g128(tr, x_lazy);
                        mx::eval(qgot);
                        require(gpu::grouped_rotate_8x1024_hits.load(std::memory_order_relaxed) == h0 + 1u,
                                tag + " quant ENV=1 must record +1 grouped hit");
                    }
                    for (size_t i = 0; i < 3u; ++i) {
                        memcmp_eq(qgot[i], qref[i], tag + " quant out=" + std::to_string(i));
                    }
                }
            };

            const std::string base_tag =
                "grouped_rot ROT=" + std::to_string(rot) + " rows=" + std::to_string(rows);
            check_rotate_pair([&]() { return src_eval; }, base_tag + " eval_off4");

            // Unscheduled lazy Matmul -> Transpose({1,0,2}) -> Reshape.
            if (rows == 17) {
                const Array lhs = mx::astype(
                    mx::random::normal({8, rows, 32}, mx::float32, mx::random::key(8100 + rot)), mx::bfloat16);
                const Array rhs = mx::astype(
                    mx::random::normal({8, 32, 1024}, mx::float32, mx::random::key(8200 + rot)), mx::bfloat16);
                mx::eval(lhs, rhs);
                check_rotate_pair([&]() { return mx::matmul(lhs, rhs); }, base_tag + " lazy_matmul");

                // Scalar fallback toggles for ROT=2048/4096/8192.
                if (rot == 2048) {
                    ScopedEnv s2048("VESPERFORGE_TRELLIS_ROT2048_VEC", "0");
                    ScopedEnv swide("VESPERFORGE_TRELLIS_DENSE_QUANT_WIDE_ROT_VEC", "0");
                    check_rotate_pair([&]() { return src_eval; }, base_tag + " scalar_fallback");
                } else if (rot == 4096) {
                    ScopedEnv swide("VESPERFORGE_TRELLIS_DENSE_QUANT_WIDE_ROT_VEC", "0");
                    check_rotate_pair([&]() { return src_eval; }, base_tag + " scalar_wide_quant");
                } else if (rot == 8192) {
                    ScopedEnv s8192("VESPERFORGE_TRELLIS_ROT8192_VEC", "0");
                    check_rotate_pair([&]() { return src_eval; }, base_tag + " scalar_fallback");
                }
            }
        }
    }

    // 2. Negative guards: rows==1, K!=8192, Transpose({0,2,1}), non-contiguous src, ENV=0 -> hits +0 & 0-ULP.
    {
        auto w8192 = make_weights(TrellisCode::T3, 256, 8192, 4096, rng);
        auto w4096 = make_weights(TrellisCode::T3, 256, 4096, 4096, rng);
        const auto& tr8192 = *w8192.trellis_linear("proj");
        const auto& tr4096 = *w4096.trellis_linear("proj");
        ScopedEnv on("VESPERFORGE_TRELLIS_GROUPED_ROTATE", "1");

        // rows == 1
        {
            const Array src1 = mx::astype(mx::random::normal({8, 1, 1024}, mx::float32, mx::random::key(9001)), mx::bfloat16);
            mx::eval(src1);
            const Array x1 = mx::reshape(mx::transpose(src1, {1, 0, 2}), {1, 8192});
            const uint64_t h0 = gpu::grouped_rotate_8x1024_hits.load(std::memory_order_relaxed);
            const auto out = gpu::rotate(tr8192, x1);
            mx::eval(out);
            require(gpu::grouped_rotate_8x1024_hits.load(std::memory_order_relaxed) == h0,
                    "grouped rotate must skip rows==1");
        }
        // K != 8192
        {
            const Array src4k = mx::astype(mx::random::normal({4, 4, 1024}, mx::float32, mx::random::key(9002)), mx::bfloat16);
            mx::eval(src4k);
            const Array x4k = mx::reshape(mx::transpose(src4k, {1, 0, 2}), {4, 4096});
            const uint64_t h0 = gpu::grouped_rotate_8x1024_hits.load(std::memory_order_relaxed);
            const auto out = gpu::rotate(tr4096, x4k);
            mx::eval(out);
            require(gpu::grouped_rotate_8x1024_hits.load(std::memory_order_relaxed) == h0,
                    "grouped rotate must skip K!=8192");
        }
        // Wrong Transpose axes {0, 2, 1}
        {
            const Array src_bad_ax = mx::astype(mx::random::normal({4, 1024, 8}, mx::float32, mx::random::key(9003)), mx::bfloat16);
            mx::eval(src_bad_ax);
            const Array x_bad = mx::reshape(mx::transpose(src_bad_ax, {0, 2, 1}), {4, 8192});
            const uint64_t h0 = gpu::grouped_rotate_8x1024_hits.load(std::memory_order_relaxed);
            const auto out = gpu::rotate(tr8192, x_bad);
            mx::eval(out);
            require(gpu::grouped_rotate_8x1024_hits.load(std::memory_order_relaxed) == h0,
                    "grouped rotate must reject Transpose({0,2,1})");
        }
        // Non-contiguous src (strided slice)
        {
            const Array wide = mx::astype(mx::random::normal({8, 8, 1024}, mx::float32, mx::random::key(9004)), mx::bfloat16);
            mx::eval(wide);
            const Array strided_src = mx::slice(wide, {0, 0, 0}, {8, 4, 1024});
            const Array x_strided = mx::reshape(mx::transpose(strided_src, {1, 0, 2}), {4, 8192});
            const uint64_t h0 = gpu::grouped_rotate_8x1024_hits.load(std::memory_order_relaxed);
            const auto got = gpu::rotate(tr8192, x_strided);
            const auto ref = gpu::rotate(tr8192, mx::contiguous(x_strided));
            mx::eval(got);
            mx::eval(ref);
            require(gpu::grouped_rotate_8x1024_hits.load(std::memory_order_relaxed) == h0,
                    "grouped rotate must reject non-contiguous strided src");
            memcmp_eq(got[0], ref[0], "grouped rotate strided fallback xh");
            memcmp_eq(got[1], ref[1], "grouped rotate strided fallback xsum");
        }
    }

    // 3. Real peak memory reduction assertion at rows=4096, K=8192, N=5120, ROT=4096 (>= 48 MiB drop).
    if (mx::metal::is_nax_available()) {
        constexpr int peak_rows = 4096;
        auto w_wob = make_weights(TrellisCode::T3, 5120, K, 4096, rng);
        const auto& tr_wob = *w_wob.trellis_linear("proj");
        const Array src = mx::astype(
            mx::random::normal({8, peak_rows, 1024}, mx::float32, mx::random::key(94096)), mx::bfloat16);
        mx::eval(src);
        mx::synchronize();

        auto run_once = [&](const char* enabled) {
            ScopedEnv env("VESPERFORGE_TRELLIS_GROUPED_ROTATE", enabled);
            gpu::PrefillInt8Scope no_i8(false);
            const Array x_lazy = mx::reshape(mx::transpose(src, {1, 0, 2}), {peak_rows, K});
            const Array out = gpu::project_linear(tr_wob, x_lazy);
            mx::eval(out);
            mx::synchronize();
            return out;
        };
        // Warm PSOs and verify 0-ULP parity before measuring peak memory.
        {
            const Array out_off = run_once("0");
            const Array out_on = run_once("1");
            memcmp_eq(out_on, out_off, "grouped_8x1024 wo_b rows=4096 0-ULP");
        }
        auto measure_peak = [&](const char* enabled) {
            mx::clear_cache();
            mx::synchronize();
            mx::reset_peak_memory();
            {
                const Array out = run_once(enabled);
                (void)out;
            }
            return mx::get_peak_memory();
        };

        const size_t peak_off = measure_peak("0");
        const size_t peak_on = measure_peak("1");
        constexpr size_t min_drop = 48u * 1024u * 1024u;
        const double off_mib = static_cast<double>(peak_off) / (1024.0 * 1024.0);
        const double on_mib = static_cast<double>(peak_on) / (1024.0 * 1024.0);
        std::cout << "  grouped_8x1024 wo_b rows=4096 peak: off=" << off_mib
                  << " MiB on=" << on_mib << " MiB delta=" << (on_mib - off_mib) << " MiB\n";
        require(peak_on + min_drop <= peak_off,
                "grouped_8x1024 wo_b rows=4096 peak must drop by at least 48 MiB");
    }

    std::cout << "PASS: grouped_8x1024_rotate_0ulp_and_peak (ROT 128..8192 FP16+INT8, scalar fallbacks, "
                 "lazy+off4+poison, negative guards, >=48 MiB peak drop)\n";
}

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
            test_adaptive_nsplit_and_sibling_stacking();
            test_sibling_group_rows_17_to_31();
            test_t6_sibling_group();
            test_t6_dense_split_k();
            test_t6_paired_swiglu_split_k();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--nax-prefill-only") {
            require(nax, "NAX prefill test needs a NAX GPU");
            test_nax_prefill(codes);
            test_prefill_paired_swiglu_0ulp();
            test_prefill_int8_nax_guards();
            test_shared_swiglu_quant();
            test_dense_quant_wide_rot_vec();
            return 0;
        }
        if (nax) {
            test_nax_rows(codes);
            test_adaptive_nsplit_and_sibling_stacking();
            test_sibling_group_rows_17_to_31();
            test_t6_sibling_group();
            test_t6_dense_split_k();
            test_t6_paired_swiglu_split_k();
            test_nax_prefill(codes);
            test_prefill_paired_swiglu_0ulp();
            test_prefill_int8_nax_guards();
            test_shared_swiglu_quant();
            test_dense_quant_wide_rot_vec();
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
        test_rotate_register_fwht();
        test_rotate_2048_vectorized_guards();
        test_rotate_8192_vectorized_guards();
        test_rms_norm_rotate_512_0ulp_and_guards();
        test_rms_norm_rotate_256_dsv41_0ulp_and_guards();
        test_grouped_8x1024_rotate_0ulp_and_peak();
        if (nax) {
            test_narrow_query_projection_decode(false);
            test_narrow_query_projection_decode(true);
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
