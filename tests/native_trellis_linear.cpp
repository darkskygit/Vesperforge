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
            if (rows <= gpu::nax_tile_rows && gpu::nax_rows_supported(tr)) {
                require(gpu::nax_rows_calls > before_nax_rows,
                        label + " width=" + std::to_string(rows) + " must hit nax_rows");
            } else if (rows > gpu::nax_tile_rows && gpu::prefill_tile_aligned(tr)) {
                require(gpu::nax_prefill_calls > before_nax_prefill,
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
    const int kr = gpu::nax_split_k(tr), splits = k / kr;
    const int xg = gpu::rotation_group(rot), xgroups = k / xg;
    for (int rows : {1, 2, 3, 4, 5, 6, 15}) {
        std::vector<Bf> values(size_t(rows) * k);
        for (auto& value : values) value = Bf(float(int(rng() % 2047) - 1023) / 16384.0f);
        const Array x(values.data(), {rows, k}, mx::bfloat16);
        const auto clean = gpu::nax_rows(tr, x);
        mx::eval(clean);
        mx::synchronize();
        const bool fused = rot <= kr && gpu::nax_fuses_rotation(rows, kr, xg);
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
        const auto output = gpu::nax_rows_tile(tr, x, kr, rotated);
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
    require(!gpu::nax_rows_supported(extreme),
            "extreme K=32896 rot=128 exceeding 32 KiB xsum_t TG SRAM must be rejected");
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
    // Verify nax_split_k and nax_rows_supported (K=2304 -> KR=2304, N=128, rot=512/2048/8192).
    {
        std::mt19937 rng(777);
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
            require(gpu::nax_split_k(tr) == want_kr, "nax_split_k mismatch");
            require(gpu::nax_rows_supported(tr), "nax_rows_supported must accept all legal Trellis dense shapes");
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
                require(gpu::nax_can_fuse_rotation(tr1, tc.rows, tc.shape.k) == tc.expect_fused,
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
                const uint64_t hd0 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
                auto dispatched = gpu::try_rms_norm_project_prefill_512(&tr, x, w_bf16, eps);
                require(dispatched.has_value(), "try_rms_norm_project_prefill_512 must dispatch for trellis");
                require(gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == hd0 + 1u,
                        "try_rms_norm_project_prefill_512 trellis must increment hits");
                const Array ref_proj = gpu::dense_prefill_nax(tr, ref_rot, rows);
                memcmp_eq(dispatched->first, ref_norm, "dispatched normed rows=" + std::to_string(rows));
                memcmp_eq(dispatched->second, ref_proj, "dispatched proj rows=" + std::to_string(rows));

                const uint64_t he0 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
                auto non_trellis = gpu::try_rms_norm_project_prefill_512(nullptr, x, w_bf16, eps);
                require(!non_trellis.has_value(), "try_rms_norm_project_prefill_512 must skip non-trellis");
                require(gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == he0,
                        "try_rms_norm_project_prefill_512 non-trellis zero hits");
            }
        }

        // Gate check: rows <= 16 (including boundary rows=16) must not dispatch.
        for (int small_rows : {7, 16}) {
            const Array x_small = mx::astype(
                mx::random::normal({small_rows, K}, mx::float32, mx::random::key(7300 + small_rows)), mx::bfloat16);
            mx::eval(x_small);
            const uint64_t hs0 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
            auto res = gpu::try_rms_norm_project_prefill_512(&tr, x_small, w_bf16, eps);
            require(!res.has_value(), "rms_norm_rot512 must reject rows <= 16");
            require(gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == hs0,
                    "rms_norm_rot512 rows <= 16 zero hits");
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
        auto res = gpu::try_rms_norm_project_prefill_512(&tr, x_contig, w_bf16, eps);
        require(!res.has_value(), "rms_norm_rot512 env=0 must return nullopt");
        require(gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == h0,
                "rms_norm_rot512 env=0 zero hits");
    }
    {
        ScopedEnv en("VESPERFORGE_DSV41_FUSED_Q_NORM_ROT512", "1");
        if (mx::metal::is_nax_available()) {
            const uint64_t hp0 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
            auto pos = gpu::try_rms_norm_project_prefill_512(&tr, x_contig, w_bf16, eps);
            require(pos.has_value(), "rms_norm_rot512 contig must dispatch");
            require(gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == hp0 + 1u,
                    "rms_norm_rot512 contig must increment hits");
        }
        const Array x_lazy_t = mx::transpose(x_base_t, {1, 0});
        require(x_lazy_t.status() == Array::unscheduled, "rms_norm_rot512 lazy_t unscheduled");
        const uint64_t h0 = gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed);
        auto neg = gpu::try_rms_norm_project_prefill_512(&tr, x_lazy_t, w_bf16, eps);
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
        auto neg = gpu::try_rms_norm_project_prefill_512(&tr, x_contig, w_bf16, eps);
        require(!neg.has_value(), "rms_norm_rot512 CPU device must return nullopt");
        require(gpu::rms_norm_rot512_hits.load(std::memory_order_relaxed) == h0,
                "rms_norm_rot512 CPU zero hits");
        const Array cpu_norm = vf::dsv41::rms_norm(x_contig, w_bf16, eps);
        const Array cpu_stock = vf::dsv41::rms_norm_stock(x_contig, w_bf16, eps);
        memcmp_eq(cpu_norm, cpu_stock, "rms_norm_rot512 CPU fallback parity");
    }
    std::cout << "Trellis RMSNorm + ROT=512 fused 0-ULP guards passed\n";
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
            test_t6_dense_split_k();
            test_t6_paired_swiglu_split_k();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--nax-prefill-only") {
            require(nax, "NAX prefill test needs a NAX GPU");
            test_nax_prefill(codes);
            return 0;
        }
        if (nax) {
            test_nax_rows(codes);
            test_t6_dense_split_k();
            test_t6_paired_swiglu_split_k();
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
        test_rotate_register_fwht();
        test_rotate_2048_vectorized_guards();
        test_rotate_8192_vectorized_guards();
        test_rms_norm_rotate_512_0ulp_and_guards();
        test_poisoned_padding();
        test_exact_prefill_poisoned_pool();
        if (run_bench) bench_exact_prefill_2048();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
