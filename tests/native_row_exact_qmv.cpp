#include "text_weights.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>
#include <vector>

namespace {
using namespace vf;

Array values(int rows, int cols, mx::Dtype dtype, int seed) {
    auto x = mx::reshape(mx::arange(rows * cols, mx::float32), {rows, cols});
    auto gain = mx::exp(mx::remainder((x + Array(seed)), Array(9.0f)) - 4.0f);
    return mx::astype(gain * mx::sin((x + Array(seed)) * 0.1937f), dtype);
}

bool verify(int rows, int n, int k, int group, int bits, mx::Dtype dtype) {
    auto x = mx::slice(values(rows, k + 8, dtype, 17), {0, 4}, {rows, k + 4});
    auto pack = mx::quantize(values(n, k, dtype, 73), group, bits);
    auto result = row_exact_qmv::project(x, pack[0], pack[1], pack[2], group, bits);
    if (!result) {
        return false;
    }
    std::vector<Array> individual;
    for (int row = 0; row < rows; ++row) {
        individual.push_back(mx::quantized_matmul(
            mx::slice(x, {row, 0}, {row + 1, k}), pack[0], pack[1], pack[2], true, group, bits));
    }
    auto expected = mx::concatenate(std::move(individual), 0);
    return mx::all(mx::equal(mx::view(*result, mx::uint16),
                             mx::view(expected, mx::uint16))).item<bool>();
}

bool memcmp_equal(const Array& a_in, const Array& b_in) {
    if (a_in.shape() != b_in.shape() || a_in.dtype() != b_in.dtype()) {
        return false;
    }
    auto a = mx::contiguous(a_in);
    auto b = mx::contiguous(b_in);
    mx::eval(a, b);
    mx::synchronize();
    return a.nbytes() == b.nbytes() &&
           (a.nbytes() == 0 || std::memcmp(a.data<void>(), b.data<void>(), a.nbytes()) == 0);
}

Array single_row_ref(const Array& x, const Array& w, const Array& s, const Array& b, int group, int bits) {
    const int rows = x.shape(0);
    const int k = x.shape(1);
    std::vector<Array> individual;
    individual.reserve(rows);
    for (int row = 0; row < rows; ++row) {
        individual.push_back(mx::quantized_matmul(
            mx::slice(x, {row, 0}, {row + 1, k}), w, s, b, true, group, bits));
    }
    return mx::concatenate(std::move(individual), 0);
}

bool verify_b6_register_tiled() {
    constexpr int n = 1536;
    constexpr int k = 1024;
    for (int group : {32, 64, 128}) {
        auto pack = mx::quantize(values(n, k, mx::bfloat16, 173 + group), group, 6);
        mx::eval(pack);
        for (int rows : {4, 6, 8, 12, 16}) {
            // 1. Standard register-tiled 6-bit 0-ULP memcmp == 0 with dispatch counter verification.
            auto x = values(rows, k, mx::bfloat16, 217 + rows + group);
            mx::eval(x);
            const uint64_t reg_before = row_exact_qmv::register_tile_calls;
            const uint64_t calls_before = row_exact_qmv::calls[rows];
            auto result = row_exact_qmv::project(x, pack[0], pack[1], pack[2], group, 6);
            if (!result ||
                row_exact_qmv::register_tile_calls != reg_before + 1 ||
                row_exact_qmv::calls[rows] != calls_before + 1 ||
                !memcmp_equal(*result, single_row_ref(x, pack[0], pack[1], pack[2], group, 6))) {
                return false;
            }
        }
    }

    // 1b. N = 512 stays below the register-tile threshold (register_tile_calls + 0).
    {
        constexpr int small_n = 512;
        constexpr int rows = 8;
        auto pack = mx::quantize(values(small_n, k, mx::bfloat16, 263), 64, 6);
        auto x = values(rows, k, mx::bfloat16, 269);
        mx::eval(pack);
        mx::eval(x);
        const uint64_t reg_before = row_exact_qmv::register_tile_calls;
        const uint64_t calls_before = row_exact_qmv::calls[rows];
        auto result = row_exact_qmv::project(x, pack[0], pack[1], pack[2], 64, 6);
        if (!result ||
            row_exact_qmv::register_tile_calls != reg_before ||
            row_exact_qmv::calls[rows] != calls_before + 1 ||
            !memcmp_equal(*result, single_row_ref(x, pack[0], pack[1], pack[2], 64, 6))) {
            return false;
        }
    }

    // 1c. Weights::linear(..., true) routing guards (enabled, disabled override, CPU device).
    {
        constexpr int rows = 8;
        auto pack = mx::quantize(values(n, k, mx::bfloat16, 277), 64, 6);
        auto x = values(rows, k, mx::bfloat16, 281);
        mx::eval(pack);
        mx::eval(x);
        Weights weights;
        weights.tensors.insert_or_assign("proj.weight", pack[0]);
        weights.tensors.insert_or_assign("proj.scales", pack[1]);
        weights.tensors.insert_or_assign("proj.biases", pack[2]);
        weights.overrides.insert_or_assign("proj", Quant{64, 6});
        auto expected_gpu = single_row_ref(x, pack[0], pack[1], pack[2], 64, 6);
        mx::eval(expected_gpu);

        {
            precision::Context ctx;
            ctx.default_row_exact_qmv = true;
            const precision::Scope scope(ctx);
            const uint64_t reg_before = row_exact_qmv::register_tile_calls;
            const uint64_t calls_before = row_exact_qmv::calls[rows];
            auto out = weights.linear(x, "proj", true);
            if (row_exact_qmv::register_tile_calls != reg_before + 1 ||
                row_exact_qmv::calls[rows] != calls_before + 1 ||
                !memcmp_equal(out, expected_gpu)) {
                return false;
            }
        }

        {
            precision::Context ctx;
            ctx.default_row_exact_qmv = true;
            ctx.routing.row_exact_qmv = precision::Override::disabled;
            const precision::Scope scope(ctx);
            const uint64_t reg_before = row_exact_qmv::register_tile_calls;
            const uint64_t calls_before = row_exact_qmv::calls[rows];
            auto out = weights.linear(x, "proj", true);
            if (row_exact_qmv::register_tile_calls != reg_before ||
                row_exact_qmv::calls[rows] != calls_before ||
                !memcmp_equal(out, expected_gpu)) {
                return false;
            }
        }

        {
            struct RestoreGpu {
                ~RestoreGpu() { mx::set_default_device(mx::Device::gpu); }
            } restore_gpu;
            mx::set_default_device(mx::Device::cpu);
            precision::Context ctx;
            ctx.default_row_exact_qmv = true;
            const precision::Scope scope(ctx);
            const uint64_t reg_before = row_exact_qmv::register_tile_calls;
            const uint64_t calls_before = row_exact_qmv::calls[rows];
            auto out_cpu = weights.linear(x, "proj", true);
            auto expected_cpu = single_row_ref(x, pack[0], pack[1], pack[2], 64, 6);
            if (row_exact_qmv::register_tile_calls != reg_before ||
                row_exact_qmv::calls[rows] != calls_before ||
                !memcmp_equal(out_cpu, expected_cpu)) {
                return false;
            }
        }
    }

    // 2. In-place uint16_t extreme bit patterns (0x7f7f, 0x8000, 0x0001) isolated in row 0.
    {
        constexpr int rows = 8;
        auto pack = mx::quantize(values(n, k, mx::bfloat16, 307), 64, 6);
        auto base = values(rows, k, mx::bfloat16, 311);
        auto base_u16 = mx::contiguous(mx::view(base, mx::uint16));
        mx::eval(pack);
        mx::eval(base_u16);
        mx::synchronize();
        std::vector<uint16_t> raw(base_u16.data<uint16_t>(), base_u16.data<uint16_t>() + base_u16.size());
        raw[0] = 0x7f7fu;
        raw[1] = 0x8000u;
        raw[2] = 0x0001u;
        Array x_ext = mx::view(Array(raw.data(), {rows, k}, mx::uint16), mx::bfloat16);
        mx::eval(x_ext);
        mx::synchronize();
        const auto* bits = reinterpret_cast<const uint16_t*>(x_ext.data<void>());
        if (bits[0] != 0x7f7fu || bits[1] != 0x8000u || bits[2] != 0x0001u) {
            return false;
        }
        auto result = row_exact_qmv::project(x_ext, pack[0], pack[1], pack[2], 64, 6);
        if (!result || !memcmp_equal(*result, single_row_ref(x_ext, pack[0], pack[1], pack[2], 64, 6))) {
            return false;
        }
    }

    // 3. Physical qNaN buffer pool poisoning reuse test for register-tiled 6-bit output.
    {
        constexpr int rows = 12;
        auto pack = mx::quantize(values(n, k, mx::bfloat16, 409), 64, 6);
        auto x = values(rows, k, mx::bfloat16, 419);
        mx::eval(pack);
        mx::eval(x);
        auto expected = single_row_ref(x, pack[0], pack[1], pack[2], 64, 6);
        mx::eval(expected);
        mx::synchronize();

        mx::clear_cache();
        std::unordered_set<const void*> poisoned;
        {
            Array qnan_scalar(uint16_t{0x7fc0u}, mx::uint16);
            auto pa = mx::view(mx::full({rows, n}, qnan_scalar, mx::uint16), mx::bfloat16);
            auto pb = mx::view(mx::full({rows, n}, qnan_scalar, mx::uint16), mx::bfloat16);
            mx::eval(pa, pb);
            mx::synchronize();
            poisoned.insert(pa.data<void>());
            poisoned.insert(pb.data<void>());
        }
        auto result = row_exact_qmv::project(x, pack[0], pack[1], pack[2], 64, 6);
        if (!result) {
            return false;
        }
        mx::eval(*result);
        mx::synchronize();
        if (!poisoned.contains(result->data<void>()) || !memcmp_equal(*result, expected)) {
            return false;
        }
    }

    // 4. True column-stride {1, 2} lazy slice input against independent contiguous reference copy.
    {
        constexpr int rows = 8;
        auto pack = mx::quantize(values(n, k, mx::bfloat16, 509), 64, 6);
        auto wide = values(rows, k * 2, mx::bfloat16, 521);
        mx::eval(pack);
        mx::eval(wide);
        auto x_strided = mx::slice(wide, {0, 0}, {rows, k * 2}, {1, 2});
        if (x_strided.is_available()) {
            return false;
        }
        auto ref_contig = mx::contiguous(mx::copy(mx::slice(wide, {0, 0}, {rows, k * 2}, {1, 2})));
        mx::eval(ref_contig);
        auto expected = single_row_ref(ref_contig, pack[0], pack[1], pack[2], 64, 6);
        auto result = row_exact_qmv::project(x_strided, pack[0], pack[1], pack[2], 64, 6);
        if (!result) {
            return false;
        }
        mx::eval(*result, x_strided);
        if (x_strided.flags().row_contiguous || x_strided.strides()[1] != 2) {
            return false;
        }
        if (!memcmp_equal(*result, expected)) {
            return false;
        }
    }
    return true;
}

bool verify_b4_m3_and_b8_m4_register_tiled() {
    constexpr int n = 1536;
    // 4-bit rows=3 blocked register tile across groups 32/64/128.
    {
        constexpr int k = 1024;
        constexpr int rows = 3;
        for (int group : {32, 64, 128}) {
            auto pack = mx::quantize(values(n, k, mx::bfloat16, 601 + group), group, 4);
            auto x = values(rows, k, mx::bfloat16, 613 + group);
            mx::eval(pack);
            mx::eval(x);
            const uint64_t reg_before = row_exact_qmv::register_tile_calls;
            const uint64_t calls_before = row_exact_qmv::calls[rows];
            auto result = row_exact_qmv::project(x, pack[0], pack[1], pack[2], group, 4);
            if (!result ||
                row_exact_qmv::register_tile_calls != reg_before + 1 ||
                row_exact_qmv::calls[rows] != calls_before + 1 ||
                !memcmp_equal(*result, single_row_ref(x, pack[0], pack[1], pack[2], group, 4))) {
                return false;
            }
        }
        // Separate finite extremes, negative zero, and isolated qNaN row.
        auto pack = mx::quantize(values(n, k, mx::bfloat16, 631), 32, 4);
        auto base = values(rows, k, mx::bfloat16, 641);
        auto base_u16 = mx::contiguous(mx::view(base, mx::uint16));
        mx::eval(pack);
        mx::eval(base_u16);
        mx::synchronize();
        std::vector<uint16_t> raw(base_u16.data<uint16_t>(), base_u16.data<uint16_t>() + base_u16.size());
        raw[0] = 0x7000u;
        raw[1] = 0x8000u;
        raw[2] = 0x0001u;
        raw[2 * k] = 0x7fc0u;
        Array x_ext = mx::view(Array(raw.data(), {rows, k}, mx::uint16), mx::bfloat16);
        mx::eval(x_ext);
        auto ref_ext = single_row_ref(x_ext, pack[0], pack[1], pack[2], 32, 4);
        auto res_ext = row_exact_qmv::project(x_ext, pack[0], pack[1], pack[2], 32, 4);
        if (!res_ext || !memcmp_equal(*res_ext, ref_ext) ||
            !mx::all(mx::isfinite(mx::slice(*res_ext, {0, 0}, {rows - 1, n}))).item<bool>() ||
            !mx::all(mx::isfinite(mx::slice(ref_ext, {0, 0}, {rows - 1, n}))).item<bool>()) {
            return false;
        }
        // Strided lazy slice input against an independent contiguous reference copy.
        auto wide = values(rows, k * 2, mx::bfloat16, 647);
        mx::eval(wide);
        auto x_strided = mx::slice(wide, {0, 0}, {rows, k * 2}, {1, 2});
        if (x_strided.is_available()) {
            return false;
        }
        auto ref_contig = mx::contiguous(mx::copy(mx::slice(wide, {0, 0}, {rows, k * 2}, {1, 2})));
        mx::eval(ref_contig);
        auto expected_strided = single_row_ref(ref_contig, pack[0], pack[1], pack[2], 32, 4);
        const uint64_t reg_strided = row_exact_qmv::register_tile_calls;
        auto res_strided = row_exact_qmv::project(x_strided, pack[0], pack[1], pack[2], 32, 4);
        if (!res_strided || row_exact_qmv::register_tile_calls != reg_strided + 1) {
            return false;
        }
        mx::eval(*res_strided, x_strided);
        if (x_strided.flags().row_contiguous || x_strided.strides()[1] != 2 ||
            !memcmp_equal(*res_strided, expected_strided)) {
            return false;
        }
        // Negative guards: small N, FP16, and CPU must not increment register_tile_calls.
        auto small_pack = mx::quantize(values(64, k, mx::bfloat16, 653), 32, 4);
        auto x_bf = values(rows, k, mx::bfloat16, 659);
        auto fp16_pack = mx::quantize(values(n, k, mx::float16, 661), 32, 4);
        auto x_fp16 = values(rows, k, mx::float16, 673);
        mx::eval(small_pack);
        mx::eval(fp16_pack);
        mx::eval(x_bf, x_fp16);
        const uint64_t reg_before = row_exact_qmv::register_tile_calls;
        auto r_small = row_exact_qmv::project(x_bf, small_pack[0], small_pack[1], small_pack[2], 32, 4);
        auto r_fp16 = row_exact_qmv::project(x_fp16, fp16_pack[0], fp16_pack[1], fp16_pack[2], 32, 4);
        if (!r_small || !r_fp16 || row_exact_qmv::register_tile_calls != reg_before ||
            !memcmp_equal(*r_small, single_row_ref(x_bf, small_pack[0], small_pack[1], small_pack[2], 32, 4)) ||
            !memcmp_equal(*r_fp16, single_row_ref(x_fp16, fp16_pack[0], fp16_pack[1], fp16_pack[2], 32, 4))) {
            return false;
        }
        {
            Weights weights;
            weights.tensors.insert_or_assign("proj.weight", pack[0]);
            weights.tensors.insert_or_assign("proj.scales", pack[1]);
            weights.tensors.insert_or_assign("proj.biases", pack[2]);
            weights.overrides.insert_or_assign("proj", Quant{32, 4});
            struct RestoreGpu {
                ~RestoreGpu() { mx::set_default_device(mx::Device::gpu); }
            } restore_gpu;
            mx::set_default_device(mx::Device::cpu);
            precision::Context ctx;
            ctx.default_row_exact_qmv = true;
            const precision::Scope scope(ctx);
            const uint64_t cpu_reg = row_exact_qmv::register_tile_calls;
            const uint64_t cpu_calls = row_exact_qmv::calls[rows];
            auto out_cpu = weights.linear(x_bf, "proj", true);
            auto expected_cpu = single_row_ref(x_bf, pack[0], pack[1], pack[2], 32, 4);
            if (row_exact_qmv::register_tile_calls != cpu_reg ||
                row_exact_qmv::calls[rows] != cpu_calls ||
                !memcmp_equal(out_cpu, expected_cpu)) {
                return false;
            }
        }
    }

    // 8-bit rows=4 register tile at K > 5120 across groups 32/64/128.
    {
        constexpr int k = 5632;
        constexpr int rows = 4;
        for (int group : {32, 64, 128}) {
            auto pack = mx::quantize(values(n, k, mx::bfloat16, 701 + group), group, 8);
            auto x = values(rows, k, mx::bfloat16, 719 + group);
            mx::eval(pack);
            mx::eval(x);
            const uint64_t reg_before = row_exact_qmv::register_tile_calls;
            const uint64_t calls_before = row_exact_qmv::calls[rows];
            auto result = row_exact_qmv::project(x, pack[0], pack[1], pack[2], group, 8);
            if (!result ||
                row_exact_qmv::register_tile_calls != reg_before + 1 ||
                row_exact_qmv::calls[rows] != calls_before + 1 ||
                !memcmp_equal(*result, single_row_ref(x, pack[0], pack[1], pack[2], group, 8))) {
                return false;
            }
        }
        // Finite extremes, negative zero, and isolated qNaN row.
        auto pack = mx::quantize(values(n, k, mx::bfloat16, 733), 32, 8);
        auto base = values(rows, k, mx::bfloat16, 739);
        auto base_u16 = mx::contiguous(mx::view(base, mx::uint16));
        mx::eval(pack);
        mx::eval(base_u16);
        mx::synchronize();
        std::vector<uint16_t> raw(base_u16.data<uint16_t>(), base_u16.data<uint16_t>() + base_u16.size());
        raw[0] = 0x7000u;
        raw[1] = 0x8000u;
        raw[2] = 0x0001u;
        raw[3 * k] = 0x7fc0u;
        Array x_ext = mx::view(Array(raw.data(), {rows, k}, mx::uint16), mx::bfloat16);
        mx::eval(x_ext);
        auto ref_ext = single_row_ref(x_ext, pack[0], pack[1], pack[2], 32, 8);
        auto res_ext = row_exact_qmv::project(x_ext, pack[0], pack[1], pack[2], 32, 8);
        if (!res_ext || !memcmp_equal(*res_ext, ref_ext) ||
            !mx::all(mx::isfinite(mx::slice(*res_ext, {0, 0}, {rows - 1, n}))).item<bool>() ||
            !mx::all(mx::isfinite(mx::slice(ref_ext, {0, 0}, {rows - 1, n}))).item<bool>()) {
            return false;
        }
        // Strided lazy slice input against an independent contiguous reference copy.
        auto wide = values(rows, k * 2, mx::bfloat16, 743);
        mx::eval(wide);
        auto x_strided = mx::slice(wide, {0, 0}, {rows, k * 2}, {1, 2});
        if (x_strided.is_available()) {
            return false;
        }
        auto ref_contig = mx::contiguous(mx::copy(mx::slice(wide, {0, 0}, {rows, k * 2}, {1, 2})));
        mx::eval(ref_contig);
        auto expected_strided = single_row_ref(ref_contig, pack[0], pack[1], pack[2], 32, 8);
        const uint64_t reg_strided = row_exact_qmv::register_tile_calls;
        auto res_strided = row_exact_qmv::project(x_strided, pack[0], pack[1], pack[2], 32, 8);
        if (!res_strided || row_exact_qmv::register_tile_calls != reg_strided + 1) {
            return false;
        }
        mx::eval(*res_strided, x_strided);
        if (x_strided.flags().row_contiguous || x_strided.strides()[1] != 2 ||
            !memcmp_equal(*res_strided, expected_strided)) {
            return false;
        }
        // Negative guards: small N, FP16, and CPU must not increment register_tile_calls.
        auto small_pack = mx::quantize(values(512, k, mx::bfloat16, 751), 32, 8);
        auto x_bf = values(rows, k, mx::bfloat16, 757);
        auto fp16_pack = mx::quantize(values(n, k, mx::float16, 761), 32, 8);
        auto x_fp16 = values(rows, k, mx::float16, 769);
        mx::eval(small_pack);
        mx::eval(fp16_pack);
        mx::eval(x_bf, x_fp16);
        const uint64_t reg_before = row_exact_qmv::register_tile_calls;
        auto r_small = row_exact_qmv::project(x_bf, small_pack[0], small_pack[1], small_pack[2], 32, 8);
        auto r_fp16 = row_exact_qmv::project(x_fp16, fp16_pack[0], fp16_pack[1], fp16_pack[2], 32, 8);
        if (!r_small || !r_fp16 || row_exact_qmv::register_tile_calls != reg_before ||
            !memcmp_equal(*r_small, single_row_ref(x_bf, small_pack[0], small_pack[1], small_pack[2], 32, 8)) ||
            !memcmp_equal(*r_fp16, single_row_ref(x_fp16, fp16_pack[0], fp16_pack[1], fp16_pack[2], 32, 8))) {
            return false;
        }
        {
            Weights weights;
            weights.tensors.insert_or_assign("proj.weight", pack[0]);
            weights.tensors.insert_or_assign("proj.scales", pack[1]);
            weights.tensors.insert_or_assign("proj.biases", pack[2]);
            weights.overrides.insert_or_assign("proj", Quant{32, 8});
            struct RestoreGpu {
                ~RestoreGpu() { mx::set_default_device(mx::Device::gpu); }
            } restore_gpu;
            mx::set_default_device(mx::Device::cpu);
            precision::Context ctx;
            ctx.default_row_exact_qmv = true;
            const precision::Scope scope(ctx);
            const uint64_t cpu_reg = row_exact_qmv::register_tile_calls;
            const uint64_t cpu_calls = row_exact_qmv::calls[rows];
            auto out_cpu = weights.linear(x_bf, "proj", true);
            auto expected_cpu = single_row_ref(x_bf, pack[0], pack[1], pack[2], 32, 8);
            if (row_exact_qmv::register_tile_calls != cpu_reg ||
                row_exact_qmv::calls[rows] != cpu_calls ||
                !memcmp_equal(out_cpu, expected_cpu)) {
                return false;
            }
        }
    }
    return true;
}

bool verify_b4_m2_register_tiled() {
    constexpr int n = 1536;
    constexpr int k = 1024;
    constexpr int rows = 2;
    for (int group : {32, 64, 128}) {
        auto pack = mx::quantize(values(n, k, mx::bfloat16, 809 + group), group, 4);
        auto x = values(rows, k, mx::bfloat16, 811 + group);
        mx::eval(pack);
        mx::eval(x);
        const uint64_t reg_before = row_exact_qmv::register_tile_calls;
        const uint64_t calls_before = row_exact_qmv::calls[rows];
        auto result = row_exact_qmv::project(x, pack[0], pack[1], pack[2], group, 4);
        if (!result ||
            row_exact_qmv::register_tile_calls != reg_before + 1 ||
            row_exact_qmv::calls[rows] != calls_before + 1 ||
            !memcmp_equal(*result, single_row_ref(x, pack[0], pack[1], pack[2], group, 4))) {
            return false;
        }
    }

    auto pack = mx::quantize(values(n, k, mx::bfloat16, 821), 32, 4);
    mx::eval(pack);

    // 4-byte buffer offset (2 bf16 elements) on a row-contiguous input.
    {
        auto flat = mx::reshape(values(1, rows * k + 2, mx::bfloat16, 823), {rows * k + 2});
        mx::eval(flat);
        auto x_off4 = mx::reshape(mx::slice(flat, {2}, {2 + rows * k}), {rows, k});
        mx::eval(x_off4);
        if (!x_off4.flags().row_contiguous || x_off4.offset() != 4) {
            return false;
        }
        auto ref_off4 = single_row_ref(x_off4, pack[0], pack[1], pack[2], 32, 4);
        const uint64_t reg_before = row_exact_qmv::register_tile_calls;
        const uint64_t calls_before = row_exact_qmv::calls[rows];
        auto res_off4 = row_exact_qmv::project(x_off4, pack[0], pack[1], pack[2], 32, 4);
        if (!res_off4 ||
            row_exact_qmv::register_tile_calls != reg_before + 1 ||
            row_exact_qmv::calls[rows] != calls_before + 1 ||
            !memcmp_equal(*res_off4, ref_off4)) {
            return false;
        }
    }

    // Row-isolated finite extremes, negative zero, subnormal (row 0) and qNaN (row 1).
    {
        auto base = values(rows, k, mx::bfloat16, 827);
        auto base_u16 = mx::contiguous(mx::view(base, mx::uint16));
        mx::eval(base_u16);
        mx::synchronize();
        std::vector<uint16_t> raw(base_u16.data<uint16_t>(), base_u16.data<uint16_t>() + base_u16.size());
        raw[0] = 0x7000u;
        raw[1] = 0x8000u;
        raw[2] = 0x0001u;
        raw[k] = 0x7fc0u;
        Array x_ext = mx::view(Array(raw.data(), {rows, k}, mx::uint16), mx::bfloat16);
        mx::eval(x_ext);
        auto ref_ext = single_row_ref(x_ext, pack[0], pack[1], pack[2], 32, 4);
        const uint64_t reg_before = row_exact_qmv::register_tile_calls;
        auto res_ext = row_exact_qmv::project(x_ext, pack[0], pack[1], pack[2], 32, 4);
        if (!res_ext ||
            row_exact_qmv::register_tile_calls != reg_before + 1 ||
            !memcmp_equal(*res_ext, ref_ext) ||
            !mx::all(mx::isfinite(mx::slice(*res_ext, {0, 0}, {1, n}))).item<bool>() ||
            !mx::all(mx::isfinite(mx::slice(ref_ext, {0, 0}, {1, n}))).item<bool>()) {
            return false;
        }
    }

    // Strided lazy slice input against an independent contiguous reference copy.
    {
        auto wide = values(rows, k * 2, mx::bfloat16, 829);
        mx::eval(wide);
        auto x_strided = mx::slice(wide, {0, 0}, {rows, k * 2}, {1, 2});
        if (x_strided.is_available()) {
            return false;
        }
        auto ref_contig = mx::contiguous(mx::copy(mx::slice(wide, {0, 0}, {rows, k * 2}, {1, 2})));
        mx::eval(ref_contig);
        auto expected_strided = single_row_ref(ref_contig, pack[0], pack[1], pack[2], 32, 4);
        const uint64_t reg_strided = row_exact_qmv::register_tile_calls;
        auto res_strided = row_exact_qmv::project(x_strided, pack[0], pack[1], pack[2], 32, 4);
        if (!res_strided || row_exact_qmv::register_tile_calls != reg_strided + 1) {
            return false;
        }
        mx::eval(*res_strided, x_strided);
        if (x_strided.flags().row_contiguous || x_strided.strides()[1] != 2 ||
            !memcmp_equal(*res_strided, expected_strided)) {
            return false;
        }
    }

    // Negative guards: small N, FP16, 6/8-bit, and CPU must not increment register_tile_calls.
    {
        auto small_pack = mx::quantize(values(512, k, mx::bfloat16, 839), 32, 4);
        auto x_bf = values(rows, k, mx::bfloat16, 853);
        auto fp16_pack = mx::quantize(values(n, k, mx::float16, 857), 32, 4);
        auto x_fp16 = values(rows, k, mx::float16, 859);
        auto b6_pack = mx::quantize(values(n, k, mx::bfloat16, 863), 64, 6);
        auto b8_pack = mx::quantize(values(n, k, mx::bfloat16, 877), 64, 8);
        mx::eval(small_pack);
        mx::eval(fp16_pack);
        mx::eval(b6_pack);
        mx::eval(b8_pack);
        mx::eval(x_bf, x_fp16);
        const uint64_t reg_before = row_exact_qmv::register_tile_calls;
        auto r_small = row_exact_qmv::project(x_bf, small_pack[0], small_pack[1], small_pack[2], 32, 4);
        auto r_fp16 = row_exact_qmv::project(x_fp16, fp16_pack[0], fp16_pack[1], fp16_pack[2], 32, 4);
        auto r_b6 = row_exact_qmv::project(x_bf, b6_pack[0], b6_pack[1], b6_pack[2], 64, 6);
        auto r_b8 = row_exact_qmv::project(x_bf, b8_pack[0], b8_pack[1], b8_pack[2], 64, 8);
        if (!r_small || !r_fp16 || !r_b6 || !r_b8 ||
            row_exact_qmv::register_tile_calls != reg_before ||
            !memcmp_equal(*r_small, single_row_ref(x_bf, small_pack[0], small_pack[1], small_pack[2], 32, 4)) ||
            !memcmp_equal(*r_fp16, single_row_ref(x_fp16, fp16_pack[0], fp16_pack[1], fp16_pack[2], 32, 4)) ||
            !memcmp_equal(*r_b6, single_row_ref(x_bf, b6_pack[0], b6_pack[1], b6_pack[2], 64, 6)) ||
            !memcmp_equal(*r_b8, single_row_ref(x_bf, b8_pack[0], b8_pack[1], b8_pack[2], 64, 8))) {
            return false;
        }
        Weights weights;
        weights.tensors.insert_or_assign("proj.weight", pack[0]);
        weights.tensors.insert_or_assign("proj.scales", pack[1]);
        weights.tensors.insert_or_assign("proj.biases", pack[2]);
        weights.overrides.insert_or_assign("proj", Quant{32, 4});
        struct RestoreGpu {
            ~RestoreGpu() { mx::set_default_device(mx::Device::gpu); }
        } restore_gpu;
        mx::set_default_device(mx::Device::cpu);
        precision::Context ctx;
        ctx.default_row_exact_qmv = true;
        const precision::Scope scope(ctx);
        const uint64_t cpu_reg = row_exact_qmv::register_tile_calls;
        const uint64_t cpu_calls = row_exact_qmv::calls[rows];
        auto out_cpu = weights.linear(x_bf, "proj", true);
        auto expected_cpu = single_row_ref(x_bf, pack[0], pack[1], pack[2], 32, 4);
        if (row_exact_qmv::register_tile_calls != cpu_reg ||
            row_exact_qmv::calls[rows] != cpu_calls ||
            !memcmp_equal(out_cpu, expected_cpu)) {
            return false;
        }
    }
    return true;
}

bool verify_large_vocab() {
    constexpr int n = 32768;
    constexpr int k = 512;

    // 1. Exhaustive Q4 BF16 rows=9..32: hits on [9,32]\{12,16}, bypasses on 12/16.
    {
        auto pack = mx::quantize(values(n, k, mx::bfloat16, 907), 64, 4);
        mx::eval(pack);
        for (int rows = 9; rows <= 32; ++rows) {
            auto x = values(rows, k, mx::bfloat16, 911 + rows);
            mx::eval(x);
            const uint64_t lv_before = row_exact_qmv::large_vocab_calls;
            const uint64_t calls_before = row_exact_qmv::calls[rows];
            const bool expect_hit = (rows != 12 && rows != 16);
            auto result = row_exact_qmv::project(x, pack[0], pack[1], pack[2], 64, 4);
            if (!result ||
                row_exact_qmv::large_vocab_calls != lv_before + (expect_hit ? 1 : 0) ||
                row_exact_qmv::calls[rows] != calls_before + 1 ||
                !memcmp_equal(*result, single_row_ref(x, pack[0], pack[1], pack[2], 64, 4))) {
                return false;
            }
        }
    }

    // 2. Q4 BF16 across groups 32/64/128 and Q8 (BF16/FP16) across groups 32/64/128.
    for (int group : {32, 64, 128}) {
        auto pack4 = mx::quantize(values(n, k, mx::bfloat16, 953 + group), group, 4);
        mx::eval(pack4);
        for (int rows : {12, 14, 16, 21, 28, 32}) {
            auto x = values(rows, k, mx::bfloat16, 977 + rows + group);
            mx::eval(x);
            const uint64_t lv_before = row_exact_qmv::large_vocab_calls;
            const bool expect_hit = (rows != 12 && rows != 16);
            auto result = row_exact_qmv::project(x, pack4[0], pack4[1], pack4[2], group, 4);
            if (!result ||
                row_exact_qmv::large_vocab_calls != lv_before + (expect_hit ? 1 : 0) ||
                !memcmp_equal(*result, single_row_ref(x, pack4[0], pack4[1], pack4[2], group, 4))) {
                return false;
            }
        }

        const mx::Dtype q8_dtype = group == 128 ? mx::float16 : mx::bfloat16;
        auto pack8 = mx::quantize(values(n, k, q8_dtype, 991 + group), group, 8);
        mx::eval(pack8);
        for (int rows : {12, 14, 16, 17, 21, 28, 32}) {
            auto x = values(rows, k, q8_dtype, 997 + rows + group);
            mx::eval(x);
            const uint64_t lv_before = row_exact_qmv::large_vocab_calls;
            const bool expect_hit = (rows >= 17);
            auto result = row_exact_qmv::project(x, pack8[0], pack8[1], pack8[2], group, 8);
            if (!result ||
                row_exact_qmv::large_vocab_calls != lv_before + (expect_hit ? 1 : 0) ||
                !memcmp_equal(*result, single_row_ref(x, pack8[0], pack8[1], pack8[2], group, 8))) {
                return false;
            }
        }
    }

    auto pack_q4 = mx::quantize(values(n, k, mx::bfloat16, 1009), 64, 4);
    auto pack_q8 = mx::quantize(values(n, k, mx::bfloat16, 1013), 64, 8);
    mx::eval(pack_q4);
    mx::eval(pack_q8);

    // 3. True 1D 4-byte offset slice (offset == 4u && uintptr_t % 16u == 4u) for Q4 and Q8.
    for (int bits : {4, 8}) {
        const auto& pack = bits == 4 ? pack_q4 : pack_q8;
        const std::vector<int> slice_rows =
            bits == 4 ? std::vector<int>{14, 21, 28, 32} : std::vector<int>{21, 28, 32};
        for (int rows : slice_rows) {
            auto flat = mx::reshape(values(1, rows * k + 2, mx::bfloat16, 1019 + rows + bits),
                                    {rows * k + 2});
            mx::eval(flat);
            mx::synchronize();
            auto x_off4 = mx::reshape(mx::slice(flat, {2}, {2 + rows * k}), {rows, k});
            mx::eval(x_off4);
            mx::synchronize();
            const uintptr_t addr = reinterpret_cast<uintptr_t>(x_off4.data<void>());
            if (!x_off4.flags().row_contiguous || x_off4.offset() != 4u || (addr % 16u) != 4u) {
                return false;
            }
            auto ref_off4 = single_row_ref(x_off4, pack[0], pack[1], pack[2], 64, bits);
            const uint64_t lv_before = row_exact_qmv::large_vocab_calls;
            auto res_off4 = row_exact_qmv::project(x_off4, pack[0], pack[1], pack[2], 64, bits);
            if (!res_off4 ||
                row_exact_qmv::large_vocab_calls != lv_before + 1 ||
                !memcmp_equal(*res_off4, ref_off4)) {
                return false;
            }
        }
    }

    // 4. Row-isolated qNaN / +-Inf / finite extremes and strided lazy slice for Q4 and Q8.
    for (int bits : {4, 8}) {
        const auto& pack = bits == 4 ? pack_q4 : pack_q8;
        constexpr int rows = 21;
        auto base = values(rows, k, mx::bfloat16, 1031 + bits);
        auto base_u16 = mx::contiguous(mx::view(base, mx::uint16));
        mx::eval(base_u16);
        mx::synchronize();
        std::vector<uint16_t> raw(base_u16.data<uint16_t>(), base_u16.data<uint16_t>() + base_u16.size());
        raw[0] = 0x7000u;           // finite extreme in row 0
        raw[1] = 0x8000u;           // -0.0 in row 0
        raw[2] = 0x0001u;           // subnormal in row 0
        raw[5 * k] = 0x7fc0u;       // isolated qNaN in row 5
        raw[13 * k] = 0x7f80u;      // isolated +Inf in row 13
        raw[20 * k] = 0xff80u;      // isolated -Inf in row 20
        Array x_ext = mx::view(Array(raw.data(), {rows, k}, mx::uint16), mx::bfloat16);
        mx::eval(x_ext);
        auto ref_ext = single_row_ref(x_ext, pack[0], pack[1], pack[2], 64, bits);
        const uint64_t lv_before = row_exact_qmv::large_vocab_calls;
        auto res_ext = row_exact_qmv::project(x_ext, pack[0], pack[1], pack[2], 64, bits);
        if (!res_ext ||
            row_exact_qmv::large_vocab_calls != lv_before + 1 ||
            !memcmp_equal(*res_ext, ref_ext) ||
            !mx::all(mx::isfinite(mx::slice(*res_ext, {0, 0}, {5, n}))).item<bool>() ||
            !mx::all(mx::isfinite(mx::slice(*res_ext, {6, 0}, {13, n}))).item<bool>() ||
            !mx::all(mx::isfinite(mx::slice(*res_ext, {14, 0}, {20, n}))).item<bool>()) {
            return false;
        }

        auto wide = values(rows, k * 2, mx::bfloat16, 1039 + bits);
        mx::eval(wide);
        auto x_strided = mx::slice(wide, {0, 0}, {rows, k * 2}, {1, 2});
        if (x_strided.is_available()) {
            return false;
        }
        auto ref_contig = mx::contiguous(mx::copy(mx::slice(wide, {0, 0}, {rows, k * 2}, {1, 2})));
        mx::eval(ref_contig);
        auto expected_strided = single_row_ref(ref_contig, pack[0], pack[1], pack[2], 64, bits);
        const uint64_t lv_strided = row_exact_qmv::large_vocab_calls;
        auto res_strided = row_exact_qmv::project(x_strided, pack[0], pack[1], pack[2], 64, bits);
        if (!res_strided || row_exact_qmv::large_vocab_calls != lv_strided + 1) {
            return false;
        }
        mx::eval(*res_strided, x_strided);
        if (x_strided.flags().row_contiguous || x_strided.strides()[1] != 2 ||
            !memcmp_equal(*res_strided, expected_strided)) {
            return false;
        }
    }

    // 5. ENV=0 fallback, CPU fallback, and negative gate guards (n < 32768, n % 8 != 0,
    //    rows <= 8, Q4 FP16, 5-bit).
    {
        constexpr int rows = 28;
        auto x = values(rows, k, mx::bfloat16, 1049);
        mx::eval(x);
        auto expected_q4 = single_row_ref(x, pack_q4[0], pack_q4[1], pack_q4[2], 64, 4);
        auto expected_q8 = single_row_ref(x, pack_q8[0], pack_q8[1], pack_q8[2], 64, 8);
        mx::eval(expected_q4, expected_q8);

        struct EnvGuard {
            EnvGuard() { setenv("VESPERFORGE_ROW_EXACT_LARGE_VOCAB", "0", 1); }
            ~EnvGuard() { unsetenv("VESPERFORGE_ROW_EXACT_LARGE_VOCAB"); }
        };
        {
            EnvGuard guard;
            const uint64_t lv_before = row_exact_qmv::large_vocab_calls;
            auto r4 = row_exact_qmv::project(x, pack_q4[0], pack_q4[1], pack_q4[2], 64, 4);
            auto r8 = row_exact_qmv::project(x, pack_q8[0], pack_q8[1], pack_q8[2], 64, 8);
            if (!r4 || !r8 ||
                row_exact_qmv::large_vocab_calls != lv_before ||
                !memcmp_equal(*r4, expected_q4) ||
                !memcmp_equal(*r8, expected_q8)) {
                return false;
            }
        }

        {
            auto pack_below = mx::quantize(values(32760, k, mx::bfloat16, 1051), 64, 4);
            auto pack_unaligned = mx::quantize(values(32770, k, mx::bfloat16, 1061), 64, 4);
            auto pack_fp16 = mx::quantize(values(n, k, mx::float16, 1069), 64, 4);
            auto pack_b5 = mx::quantize(values(n, k, mx::bfloat16, 1087), 64, 5);
            auto x8 = values(8, k, mx::bfloat16, 1063);
            auto x_fp16 = values(14, k, mx::float16, 1091);
            mx::eval(pack_below);
            mx::eval(pack_unaligned);
            mx::eval(pack_fp16);
            mx::eval(pack_b5);
            mx::eval(x8, x_fp16);
            const uint64_t lv_before = row_exact_qmv::large_vocab_calls;
            auto r_below = row_exact_qmv::project(x, pack_below[0], pack_below[1], pack_below[2], 64, 4);
            auto r_unaligned = row_exact_qmv::project(
                x, pack_unaligned[0], pack_unaligned[1], pack_unaligned[2], 64, 4);
            auto r_rows8 = row_exact_qmv::project(x8, pack_q4[0], pack_q4[1], pack_q4[2], 64, 4);
            auto r_fp16 = row_exact_qmv::project(x_fp16, pack_fp16[0], pack_fp16[1], pack_fp16[2], 64, 4);
            auto r_b5 = row_exact_qmv::project(x, pack_b5[0], pack_b5[1], pack_b5[2], 64, 5);
            if (!r_below || !r_unaligned || !r_rows8 || !r_fp16 || !r_b5 ||
                row_exact_qmv::large_vocab_calls != lv_before ||
                !memcmp_equal(*r_below, single_row_ref(x, pack_below[0], pack_below[1], pack_below[2], 64, 4)) ||
                !memcmp_equal(*r_unaligned, single_row_ref(x, pack_unaligned[0], pack_unaligned[1], pack_unaligned[2], 64, 4)) ||
                !memcmp_equal(*r_rows8, single_row_ref(x8, pack_q4[0], pack_q4[1], pack_q4[2], 64, 4)) ||
                !memcmp_equal(*r_fp16, single_row_ref(x_fp16, pack_fp16[0], pack_fp16[1], pack_fp16[2], 64, 4)) ||
                !memcmp_equal(*r_b5, single_row_ref(x, pack_b5[0], pack_b5[1], pack_b5[2], 64, 5))) {
                return false;
            }
        }

        // CPU fallback through Weights::linear(..., true).
        {
            Weights weights;
            weights.tensors.insert_or_assign("lm_head.weight", pack_q4[0]);
            weights.tensors.insert_or_assign("lm_head.scales", pack_q4[1]);
            weights.tensors.insert_or_assign("lm_head.biases", pack_q4[2]);
            weights.overrides.insert_or_assign("lm_head", Quant{64, 4});
            struct RestoreGpu {
                ~RestoreGpu() { mx::set_default_device(mx::Device::gpu); }
            } restore_gpu;
            mx::set_default_device(mx::Device::cpu);
            precision::Context ctx;
            ctx.default_row_exact_qmv = true;
            const precision::Scope scope(ctx);
            const uint64_t lv_before = row_exact_qmv::large_vocab_calls;
            const uint64_t calls_before = row_exact_qmv::calls[rows];
            auto out_cpu = weights.linear(x, "lm_head", true);
            auto expected_cpu = single_row_ref(x, pack_q4[0], pack_q4[1], pack_q4[2], 64, 4);
            if (row_exact_qmv::large_vocab_calls != lv_before ||
                row_exact_qmv::calls[rows] != calls_before ||
                !memcmp_equal(out_cpu, expected_cpu)) {
                return false;
            }
        }
    }

    return true;
}

Array offset4_2d(const Array& src) {
    const int r = src.shape(0);
    const int c = src.shape(1);
    const int total = r * c;
    const int pad = (src.dtype() == mx::uint32) ? 1 : 2;
    auto flat = mx::concatenate({mx::zeros({pad}, src.dtype()), mx::reshape(mx::contiguous(src), {total})}, 0);
    mx::eval(flat);
    mx::synchronize();
    auto sliced = mx::reshape(mx::slice(flat, {pad}, {pad + total}), {r, c});
    mx::eval(sliced);
    mx::synchronize();
    return sliced;
}

bool is_offset4(const Array& a) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(a.data<void>());
    return a.flags().row_contiguous && a.offset() == 4u && (addr % 16u) == 4u;
}

bool verify_short_affine_tiles() {
    struct Shape { int bits, n, k; };
    for (const auto& [bits, n, k] : {Shape{4, 128, 512}, Shape{4, 1024, 5120},
                                    Shape{5, 1536, 512}, Shape{6, 32768, 512}}) {
        const bool large_vocab = n == 32768;
        for (const int group : {32, 64, 128}) {
            auto pack = mx::quantize(values(n, k, mx::bfloat16, 1301 + bits + group), group, bits);
            mx::eval(pack);
            const auto route_calls = [&]() {
                return large_vocab ? row_exact_qmv::large_vocab_calls : row_exact_qmv::register_tile_calls;
            };
            for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16}) {
                if (large_vocab && rows > 8) continue;
                auto x = values(rows, k, mx::bfloat16, 1321 + rows);
                const uint64_t before = route_calls();
                auto result = row_exact_qmv::project(x, pack[0], pack[1], pack[2], group, bits);
                if (rows == 1) {
                    if (result || route_calls() != before) {
                        return false;
                    }
                    continue;
                }
                const bool blocked = bits == 4 ? rows >= 3 : (large_vocab || (group == 32 && rows <= 8));
                if (!result || route_calls() != before + (blocked ? 1 : 0) ||
                    !memcmp_equal(*result, single_row_ref(x, pack[0], pack[1], pack[2], group, bits))) {
                    return false;
                }
            }
        }

        // Exercise non-aligned and strided inputs with a partial tile.
        constexpr int rows = 5;
        auto pack = mx::quantize(values(n, k, mx::bfloat16, 1361 + bits), 32, bits);
        auto base = mx::view(values(rows, k, mx::bfloat16, 1373), mx::uint16);
        mx::eval(base);
        mx::synchronize();
        std::vector<uint16_t> raw(base.data<uint16_t>(), base.data<uint16_t>() + base.size());
        raw[0] = 0x7000u;
        raw[1] = 0x8000u;
        raw[2] = 0x0001u;
        raw[2 * k] = 0x7f80u;
        raw[3 * k] = 0xff80u;
        raw.back() = 0x7fc0u;
        auto x = offset4_2d(mx::view(Array(raw.data(), {rows, k}, mx::uint16), mx::bfloat16));
        auto w = offset4_2d(pack[0]);
        auto scales = offset4_2d(pack[1]);
        auto biases = offset4_2d(pack[2]);
        const auto route_before = large_vocab ? row_exact_qmv::large_vocab_calls : row_exact_qmv::register_tile_calls;
        auto result = row_exact_qmv::project(x, w, scales, biases, 32, bits);
        const auto route_after = large_vocab ? row_exact_qmv::large_vocab_calls : row_exact_qmv::register_tile_calls;
        const bool blocked = bits == 4 || n >= 1536;
        if (!result || route_after != route_before + (blocked ? 1 : 0) || !is_offset4(x) || !is_offset4(w) || !is_offset4(scales) || !is_offset4(biases) ||
            !memcmp_equal(*result, single_row_ref(x, w, scales, biases, 32, bits)) ||
            !mx::all(mx::isfinite(mx::slice(*result, {0, 0}, {2, n}))).item<bool>() ||
            !mx::all(mx::isnan(mx::slice(*result, {rows - 1, 0}, {rows, n}))).item<bool>()) {
            return false;
        }
        auto wide = values(rows, k * 2, mx::bfloat16, 1399);
        auto strided = mx::slice(wide, {0, 0}, {rows, k * 2}, {1, 2});
        auto ref = single_row_ref(mx::contiguous(strided), w, scales, biases, 32, bits);
        auto out = row_exact_qmv::project(strided, w, scales, biases, 32, bits);
        if (!out || !memcmp_equal(*out, ref) || strided.strides()[1] != 2) return false;
    }
    return true;
}

bool verify_q6_large_vocab() {
    constexpr int n = 32768;
    constexpr int k = 512;

    // 1. Exhaustive Q6 BF16 and FP16 rows=9..32 at group=64.
    for (const auto dtype : {mx::bfloat16, mx::float16}) {
        auto pack = mx::quantize(values(n, k, dtype, dtype == mx::bfloat16 ? 1103 : 1109), 64, 6);
        mx::eval(pack);
        for (int rows = 9; rows <= 32; ++rows) {
            auto x = values(rows, k, dtype, 1117 + rows);
            mx::eval(x);
            const uint64_t lv_before = row_exact_qmv::large_vocab_calls;
            const uint64_t calls_before = row_exact_qmv::calls[rows];
            const bool expect_hit = (rows != 13) &&
                                    (dtype != mx::bfloat16 || (rows != 12 && rows != 16));
            auto result = row_exact_qmv::project(x, pack[0], pack[1], pack[2], 64, 6);
            if (!result ||
                row_exact_qmv::large_vocab_calls != lv_before + (expect_hit ? 1 : 0) ||
                row_exact_qmv::calls[rows] != calls_before + 1 ||
                !memcmp_equal(*result, single_row_ref(x, pack[0], pack[1], pack[2], 64, 6))) {
                return false;
            }
        }
    }

    // 2. Q6 across groups 32/64/128 (BF16 and FP16).
    for (int group : {32, 64, 128}) {
        for (const auto dtype : {mx::bfloat16, mx::float16}) {
            auto pack = mx::quantize(values(n, k, dtype, 1151 + group + (dtype == mx::float16 ? 7 : 0)), group, 6);
            mx::eval(pack);
            for (int rows : {9, 12, 13, 14, 16, 18, 24, 28, 32}) {
                auto x = values(rows, k, dtype, 1171 + rows + group);
                mx::eval(x);
                const uint64_t lv_before = row_exact_qmv::large_vocab_calls;
                const uint64_t calls_before = row_exact_qmv::calls[rows];
                const bool expect_hit = (rows != 13) &&
                                        (dtype != mx::bfloat16 || (rows != 12 && rows != 16));
                auto result = row_exact_qmv::project(x, pack[0], pack[1], pack[2], group, 6);
                if (!result ||
                    row_exact_qmv::large_vocab_calls != lv_before + (expect_hit ? 1 : 0) ||
                    row_exact_qmv::calls[rows] != calls_before + 1 ||
                    !memcmp_equal(*result, single_row_ref(x, pack[0], pack[1], pack[2], group, 6))) {
                    return false;
                }
            }
        }
    }

    auto pack_q6 = mx::quantize(values(n, k, mx::bfloat16, 1201), 32, 6);
    mx::eval(pack_q6);

    // 3. True 4-byte non-16B aligned slices on activation AND weight/scales/biases simultaneously.
    {
        auto w_off4 = offset4_2d(pack_q6[0]);
        auto s_off4 = offset4_2d(pack_q6[1]);
        auto b_off4 = offset4_2d(pack_q6[2]);
        if (!is_offset4(w_off4) || !is_offset4(s_off4) || !is_offset4(b_off4)) {
            return false;
        }
        for (int rows : {14, 21, 28, 32}) {
            auto x_off4 = offset4_2d(values(rows, k, mx::bfloat16, 1213 + rows));
            if (!is_offset4(x_off4)) {
                return false;
            }
            auto ref = single_row_ref(x_off4, w_off4, s_off4, b_off4, 32, 6);
            const uint64_t lv_before = row_exact_qmv::large_vocab_calls;
            const uint64_t calls_before = row_exact_qmv::calls[rows];
            auto res = row_exact_qmv::project(x_off4, w_off4, s_off4, b_off4, 32, 6);
            if (!res ||
                row_exact_qmv::large_vocab_calls != lv_before + 1 ||
                row_exact_qmv::calls[rows] != calls_before + 1 ||
                !memcmp_equal(*res, ref)) {
                return false;
            }
        }
    }

    // 4. Row-isolated qNaN / +-Inf / extremes and strided lazy slice.
    {
        constexpr int rows = 21;
        auto base = values(rows, k, mx::bfloat16, 1223);
        auto base_u16 = mx::contiguous(mx::view(base, mx::uint16));
        mx::eval(base_u16);
        mx::synchronize();
        std::vector<uint16_t> raw(base_u16.data<uint16_t>(), base_u16.data<uint16_t>() + base_u16.size());
        raw[0] = 0x7000u;
        raw[1] = 0x8000u;
        raw[2] = 0x0001u;
        raw[5 * k] = 0x7fc0u;
        raw[13 * k] = 0x7f80u;
        raw[20 * k] = 0xff80u;
        Array x_ext = mx::view(Array(raw.data(), {rows, k}, mx::uint16), mx::bfloat16);
        mx::eval(x_ext);
        auto ref_ext = single_row_ref(x_ext, pack_q6[0], pack_q6[1], pack_q6[2], 32, 6);
        const uint64_t lv_before = row_exact_qmv::large_vocab_calls;
        auto res_ext = row_exact_qmv::project(x_ext, pack_q6[0], pack_q6[1], pack_q6[2], 32, 6);
        if (!res_ext ||
            row_exact_qmv::large_vocab_calls != lv_before + 1 ||
            !memcmp_equal(*res_ext, ref_ext) ||
            !mx::all(mx::isfinite(mx::slice(*res_ext, {0, 0}, {5, n}))).item<bool>() ||
            !mx::all(mx::isfinite(mx::slice(*res_ext, {6, 0}, {13, n}))).item<bool>() ||
            !mx::all(mx::isfinite(mx::slice(*res_ext, {14, 0}, {20, n}))).item<bool>()) {
            return false;
        }

        auto wide = values(rows, k * 2, mx::bfloat16, 1229);
        mx::eval(wide);
        auto x_strided = mx::slice(wide, {0, 0}, {rows, k * 2}, {1, 2});
        if (x_strided.is_available()) {
            return false;
        }
        auto ref_contig = mx::contiguous(mx::copy(mx::slice(wide, {0, 0}, {rows, k * 2}, {1, 2})));
        mx::eval(ref_contig);
        auto expected_strided = single_row_ref(ref_contig, pack_q6[0], pack_q6[1], pack_q6[2], 32, 6);
        const uint64_t lv_strided = row_exact_qmv::large_vocab_calls;
        auto res_strided = row_exact_qmv::project(x_strided, pack_q6[0], pack_q6[1], pack_q6[2], 32, 6);
        if (!res_strided || row_exact_qmv::large_vocab_calls != lv_strided + 1) {
            return false;
        }
        mx::eval(*res_strided, x_strided);
        if (x_strided.flags().row_contiguous || x_strided.strides()[1] != 2 ||
            !memcmp_equal(*res_strided, expected_strided)) {
            return false;
        }
    }

    // 5. ENV=0 and CPU fallback for 6-bit large_vocab.
    {
        constexpr int rows = 24;
        auto x = values(rows, k, mx::bfloat16, 1237);
        mx::eval(x);
        auto expected = single_row_ref(x, pack_q6[0], pack_q6[1], pack_q6[2], 32, 6);
        mx::eval(expected);

        struct EnvGuard {
            EnvGuard() { setenv("VESPERFORGE_ROW_EXACT_LARGE_VOCAB", "0", 1); }
            ~EnvGuard() { unsetenv("VESPERFORGE_ROW_EXACT_LARGE_VOCAB"); }
        };
        {
            EnvGuard guard;
            const uint64_t lv_before = row_exact_qmv::large_vocab_calls;
            auto r = row_exact_qmv::project(x, pack_q6[0], pack_q6[1], pack_q6[2], 32, 6);
            if (!r || row_exact_qmv::large_vocab_calls != lv_before || !memcmp_equal(*r, expected)) {
                return false;
            }
        }

        Weights weights;
        weights.tensors.insert_or_assign("lm_head.weight", pack_q6[0]);
        weights.tensors.insert_or_assign("lm_head.scales", pack_q6[1]);
        weights.tensors.insert_or_assign("lm_head.biases", pack_q6[2]);
        weights.overrides.insert_or_assign("lm_head", Quant{32, 6});
        struct RestoreGpu {
            ~RestoreGpu() { mx::set_default_device(mx::Device::gpu); }
        } restore_gpu;
        mx::set_default_device(mx::Device::cpu);
        precision::Context ctx;
        ctx.default_row_exact_qmv = true;
        const precision::Scope scope(ctx);
        const uint64_t lv_before = row_exact_qmv::large_vocab_calls;
        const uint64_t calls_before = row_exact_qmv::calls[rows];
        auto out_cpu = weights.linear(x, "lm_head", true);
        auto expected_cpu = single_row_ref(x, pack_q6[0], pack_q6[1], pack_q6[2], 32, 6);
        if (row_exact_qmv::large_vocab_calls != lv_before ||
            row_exact_qmv::calls[rows] != calls_before ||
            !memcmp_equal(out_cpu, expected_cpu)) {
            return false;
        }
    }
    return true;
}

bool verify_wide_ffn_large_vocab() {
    struct Shape {
        int n;
        int k;
    };
    const std::vector<Shape> shapes{{17408, 5120}, {5120, 17408}};

    // 1. Both wide FFN shapes across {4,6,8}-bit and {32,64,128}-group.
    for (const auto& shape : shapes) {
        for (int bits : {4, 6, 8}) {
            for (int group : {32, 64, 128}) {
                auto pack = mx::quantize(
                    values(shape.n, shape.k, mx::bfloat16, 1301 + shape.n % 97 + bits * 13 + group),
                    group, bits);
                mx::eval(pack);
                const std::vector<int> test_rows =
                    (group == 64) ? std::vector<int>{17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32}
                                  : std::vector<int>{17, 18, 20, 21, 22, 24, 28, 31, 32};
                for (int rows : test_rows) {
                    auto x = values(rows, shape.k, mx::bfloat16, 1409 + rows + bits + group);
                    mx::eval(x);
                    const bool expect_hit = (bits == 4 || bits == 6) ||
                                            (rows % row_exact_qmv::large_vocab_tile_r(rows) == 0);
                    const uint64_t lv_before = row_exact_qmv::large_vocab_calls;
                    const uint64_t calls_before = row_exact_qmv::calls[rows];
                    auto res = row_exact_qmv::project(x, pack[0], pack[1], pack[2], group, bits);
                    if (!res ||
                        row_exact_qmv::large_vocab_calls != lv_before + (expect_hit ? 1 : 0) ||
                        row_exact_qmv::calls[rows] != calls_before + 1 ||
                        !memcmp_equal(*res, single_row_ref(x, pack[0], pack[1], pack[2], group, bits))) {
                        return false;
                    }
                }
            }
        }
    }

    // 2. 4-byte non-16B aligned activation & weight/scales/biases slices on (17408, 5120).
    for (int bits : {4, 6, 8}) {
        constexpr int n = 17408;
        constexpr int k = 5120;
        constexpr int rows = 24;
        auto pack = mx::quantize(values(n, k, mx::bfloat16, 1511 + bits), 64, bits);
        mx::eval(pack);
        auto w_off4 = offset4_2d(pack[0]);
        auto s_off4 = offset4_2d(pack[1]);
        auto b_off4 = offset4_2d(pack[2]);
        auto x_off4 = offset4_2d(values(rows, k, mx::bfloat16, 1523 + bits));
        if (!is_offset4(w_off4) || !is_offset4(s_off4) || !is_offset4(b_off4) || !is_offset4(x_off4)) {
            return false;
        }
        const uint64_t lv_before = row_exact_qmv::large_vocab_calls;
        const uint64_t calls_before = row_exact_qmv::calls[rows];
        auto res = row_exact_qmv::project(x_off4, w_off4, s_off4, b_off4, 64, bits);
        if (!res ||
            row_exact_qmv::large_vocab_calls != lv_before + 1 ||
            row_exact_qmv::calls[rows] != calls_before + 1 ||
            !memcmp_equal(*res, single_row_ref(x_off4, w_off4, s_off4, b_off4, 64, bits))) {
            return false;
        }
    }

    // 3. Row-isolated qNaN / +-Inf on (5120, 17408) across {4,6,8}-bit.
    for (int bits : {4, 6, 8}) {
        constexpr int n = 5120;
        constexpr int k = 17408;
        constexpr int rows = 24;
        auto pack = mx::quantize(values(n, k, mx::bfloat16, 1601 + bits), 64, bits);
        auto base = values(rows, k, mx::bfloat16, 1607 + bits);
        auto base_u16 = mx::contiguous(mx::view(base, mx::uint16));
        mx::eval(pack);
        mx::eval(base_u16);
        mx::synchronize();
        std::vector<uint16_t> raw(base_u16.data<uint16_t>(), base_u16.data<uint16_t>() + base_u16.size());
        raw[0] = 0x7000u;
        raw[1] = 0x8000u;
        raw[2] = 0x0001u;
        raw[4 * k] = 0x7fc0u;
        raw[11 * k] = 0x7f80u;
        raw[23 * k] = 0xff80u;
        Array x_ext = mx::view(Array(raw.data(), {rows, k}, mx::uint16), mx::bfloat16);
        mx::eval(x_ext);
        auto ref = single_row_ref(x_ext, pack[0], pack[1], pack[2], 64, bits);
        const uint64_t lv_before = row_exact_qmv::large_vocab_calls;
        auto res = row_exact_qmv::project(x_ext, pack[0], pack[1], pack[2], 64, bits);
        if (!res ||
            row_exact_qmv::large_vocab_calls != lv_before + 1 ||
            !memcmp_equal(*res, ref) ||
            !mx::all(mx::isfinite(mx::slice(*res, {0, 0}, {4, n}))).item<bool>() ||
            !mx::all(mx::isfinite(mx::slice(*res, {5, 0}, {11, n}))).item<bool>() ||
            !mx::all(mx::isfinite(mx::slice(*res, {12, 0}, {23, n}))).item<bool>()) {
            return false;
        }
    }

    // 4. Negative guards: non-wide (5120, 5120), rows=16, FP16, ENV=0, and CPU fallback.
    {
        auto pack_sq = mx::quantize(values(5120, 5120, mx::bfloat16, 1709), 64, 4);
        auto pack_ffn = mx::quantize(values(17408, 5120, mx::bfloat16, 1721), 64, 4);
        auto pack_fp16 = mx::quantize(values(17408, 5120, mx::float16, 1723), 64, 6);
        auto x24 = values(24, 5120, mx::bfloat16, 1733);
        auto x16 = values(16, 5120, mx::bfloat16, 1741);
        auto x24_fp16 = values(24, 5120, mx::float16, 1747);
        mx::eval(pack_sq);
        mx::eval(pack_ffn);
        mx::eval(pack_fp16);
        mx::eval(x24, x16, x24_fp16);
        const uint64_t lv_before = row_exact_qmv::large_vocab_calls;
        auto r_sq = row_exact_qmv::project(x24, pack_sq[0], pack_sq[1], pack_sq[2], 64, 4);
        auto r_16 = row_exact_qmv::project(x16, pack_ffn[0], pack_ffn[1], pack_ffn[2], 64, 4);
        auto r_fp16 = row_exact_qmv::project(x24_fp16, pack_fp16[0], pack_fp16[1], pack_fp16[2], 64, 6);
        if (!r_sq || !r_16 || !r_fp16 ||
            row_exact_qmv::large_vocab_calls != lv_before ||
            !memcmp_equal(*r_sq, single_row_ref(x24, pack_sq[0], pack_sq[1], pack_sq[2], 64, 4)) ||
            !memcmp_equal(*r_16, single_row_ref(x16, pack_ffn[0], pack_ffn[1], pack_ffn[2], 64, 4)) ||
            !memcmp_equal(*r_fp16, single_row_ref(x24_fp16, pack_fp16[0], pack_fp16[1], pack_fp16[2], 64, 6))) {
            return false;
        }

        struct EnvGuard {
            EnvGuard() { setenv("VESPERFORGE_ROW_EXACT_LARGE_VOCAB", "0", 1); }
            ~EnvGuard() { unsetenv("VESPERFORGE_ROW_EXACT_LARGE_VOCAB"); }
        };
        {
            EnvGuard guard;
            const uint64_t env_lv = row_exact_qmv::large_vocab_calls;
            auto r_env = row_exact_qmv::project(x24, pack_ffn[0], pack_ffn[1], pack_ffn[2], 64, 4);
            if (!r_env || row_exact_qmv::large_vocab_calls != env_lv ||
                !memcmp_equal(*r_env, single_row_ref(x24, pack_ffn[0], pack_ffn[1], pack_ffn[2], 64, 4))) {
                return false;
            }
        }

        Weights weights;
        weights.tensors.insert_or_assign("mlp.gate_proj.weight", pack_ffn[0]);
        weights.tensors.insert_or_assign("mlp.gate_proj.scales", pack_ffn[1]);
        weights.tensors.insert_or_assign("mlp.gate_proj.biases", pack_ffn[2]);
        weights.overrides.insert_or_assign("mlp.gate_proj", Quant{64, 4});
        struct RestoreGpu {
            ~RestoreGpu() { mx::set_default_device(mx::Device::gpu); }
        } restore_gpu;
        mx::set_default_device(mx::Device::cpu);
        precision::Context ctx;
        ctx.default_row_exact_qmv = true;
        const precision::Scope scope(ctx);
        const uint64_t cpu_lv = row_exact_qmv::large_vocab_calls;
        const uint64_t cpu_calls = row_exact_qmv::calls[24];
        auto out_cpu = weights.linear(x24, "mlp.gate_proj", true);
        auto expected_cpu = single_row_ref(x24, pack_ffn[0], pack_ffn[1], pack_ffn[2], 64, 4);
        if (row_exact_qmv::large_vocab_calls != cpu_lv ||
            row_exact_qmv::calls[24] != cpu_calls ||
            !memcmp_equal(out_cpu, expected_cpu)) {
            return false;
        }
    }
    return true;
}

bool unsupported() {
    auto x = values(4, 128, mx::bfloat16, 11);
    auto pack = mx::quantize(values(16, 128, mx::bfloat16, 73), 32, 4);
    auto x33 = values(33, 512, mx::bfloat16, 19);
    auto pack33 = mx::quantize(values(22, 512, mx::bfloat16, 79), 64, 3);
    return !row_exact_qmv::supports(x, pack[0], pack[1], pack[2], 32, 4) &&
           !row_exact_qmv::supports(x33, pack33[0], pack33[1], pack33[2], 64, 3);
}
}

int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        int cases = 0;
        for (const auto dtype : {mx::bfloat16, mx::float16}) {
            for (int group : {32, 64, 128}) {
                for (int bits : {2, 3, 4, 5, 6, 8}) {
                    for (int rows : {2, 3, 4, 5}) {
                        if (!verify(rows, 22, 512, group, bits, dtype)) {
                            std::printf("{\"status\":\"fail\",\"width\":%d,\"group\":%d,\"bits\":%d,\"k\":512,\"n\":22}\n",
                                        rows, group, bits);
                            return 1;
                        }
                        ++cases;
                    }
                }
            }
        }
        for (const auto dtype : {mx::bfloat16, mx::float16}) {
            for (int group : {32, 64, 128}) {
                for (int bits : {2, 3, 4, 5, 6, 8}) {
                    for (int rows : {3, 6}) {
                        if (!row_exact_qmv::use_tg_wide(rows, 512) ||
                            !verify(rows, 512, 512, group, bits, dtype)) {
                            std::printf("{\"status\":\"fail\",\"width\":%d,\"group\":%d,"
                                        "\"bits\":%d,\"k\":512,\"n\":512,\"bf16\":%s}\n",
                                        rows, group, bits, dtype == mx::bfloat16 ? "true" : "false");
                            return 1;
                        }
                        ++cases;
                    }
                }
            }
        }
        for (int k : {2560, 5120}) {
            for (int bits : {2, 3, 4, 5, 6, 8}) {
                for (int rows : {2, 4, 5, 6, 7, 8, 12, 16}) {
                    if (!verify(rows, 640, k, 64, bits, mx::bfloat16)) {
                        std::printf("{\"status\":\"fail\",\"width\":%d,\"group\":64,\"bits\":%d,\"k\":%d,\"n\":640}\n",
                                    rows, bits, k);
                        return 1;
                    }
                    ++cases;
                }
            }
        }
        for (const auto dtype : {mx::bfloat16, mx::float16}) {
            for (int group : {32, 64, 128}) {
                for (int bits : {2, 3, 4, 5, 6, 8}) {
                    for (int rows : {7, 8, 9, 12, 15, 16, 17, 32}) {
                        if (!verify(rows, 22, 512, group, bits, dtype)) {
                            std::printf("{\"status\":\"fail\",\"width\":%d,\"group\":%d,\"bits\":%d,\"k\":512,\"n\":22,\"bf16\":%s}\n",
                                        rows, group, bits, dtype == mx::bfloat16 ? "true" : "false");
                            return 1;
                        }
                        ++cases;
                    }
                }
            }
        }
        for (int group : {32, 64, 128}) {
            for (int bits : {4, 6, 8}) {
                for (int rows : {4, 6, 8, 12, 16}) {
                    if (!verify(rows, 1536, 1024, group, bits, mx::bfloat16)) {
                        std::printf("{\"status\":\"fail\",\"width\":%d,\"group\":%d,\"bits\":%d,\"k\":1024,\"n\":1536}\n",
                                    rows, group, bits);
                        return 1;
                    }
                    ++cases;
                }
            }
        }
        if (!verify_b6_register_tiled()) {
            std::printf("{\"status\":\"fail\",\"stage\":\"b6_register_tiled\"}\n");
            return 1;
        }
        if (!verify_b4_m3_and_b8_m4_register_tiled()) {
            std::printf("{\"status\":\"fail\",\"stage\":\"b4_m3_b8_m4_register_tiled\"}\n");
            return 1;
        }
        if (!verify_b4_m2_register_tiled()) {
            std::printf("{\"status\":\"fail\",\"stage\":\"b4_m2_register_tiled\"}\n");
            return 1;
        }
        if (!verify_large_vocab()) {
            std::printf("{\"status\":\"fail\",\"stage\":\"large_vocab\"}\n");
            return 1;
        }
        if (!verify_short_affine_tiles()) {
            std::printf("{\"status\":\"fail\",\"stage\":\"short_q5_and_q6_tiles\"}\n");
            return 1;
        }
        if (!verify_q6_large_vocab()) {
            std::printf("{\"status\":\"fail\",\"stage\":\"q6_large_vocab\"}\n");
            return 1;
        }
        if (!verify_wide_ffn_large_vocab()) {
            std::printf("{\"status\":\"fail\",\"stage\":\"wide_ffn_large_vocab\"}\n");
            return 1;
        }
        const bool fallback = unsupported();
        std::printf("{\"status\":\"%s\",\"bitwise\":true,\"layouts\":%d,\"small_fallback\":%s}\n",
                    fallback ? "pass" : "fail", cases, fallback ? "true" : "false");
        return fallback ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
