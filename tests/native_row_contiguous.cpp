// Row contiguity of lazy arrays (native/row_contiguous.hpp) on the GPU.
//
// Each case classifies a lazy graph, evaluates it and compares the answer with the layout
// MLX produced. An array classified as row contiguous must be row contiguous after evaluation.
//
// c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_row_contiguous.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o target/native_row_contiguous
// target/native_row_contiguous

#include "row_contiguous.hpp"

#include <mlx/allocator.h>
#include <mlx/compile.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace mx = mlx::core;
using Array = mx::array;

namespace {

struct Case {
    std::string name;
    Array graph;
    bool known;
};

class NamedPackedPrimitive final : public mx::Primitive {
  public:
    NamedPackedPrimitive(mx::Stream stream, const char* op_name)
        : mx::Primitive(stream), name_(op_name) {}

    void eval_cpu(const std::vector<Array>&, std::vector<Array>& outputs) override {
        auto& out = outputs[0];
        out.set_data(mx::allocator::malloc(out.nbytes()));
        std::memset(out.data<void>(), 0, out.nbytes());
    }

    void eval_gpu(const std::vector<Array>&, std::vector<Array>& outputs) override {
        auto& out = outputs[0];
        out.set_data(mx::allocator::malloc(out.nbytes()));
    }

    const char* name() const override { return name_; }

  private:
    const char* name_;
};

Array make_named_packed(const char* op_name, const mx::Shape& shape) {
    auto s = mx::default_stream(mx::default_device());
    return Array(shape, mx::bfloat16, std::make_shared<NamedPackedPrimitive>(s, op_name), {});
}

} // namespace

int main() {
    const int rows = 6, heads = 4, dim = 32;
    const auto packed = mx::random::normal({rows, heads, dim}, mx::float32, 0.0f, 1.0f, mx::random::key(1));
    const auto source = mx::random::normal({heads, rows, dim}, mx::float32, 0.0f, 1.0f, mx::random::key(2));
    const auto weight = mx::random::normal({dim}, mx::float32, 0.0f, 1.0f, mx::random::key(3));
    const auto matrix = mx::random::normal({dim, dim}, mx::float32, 0.0f, 1.0f, mx::random::key(4));
    const auto bias = mx::random::normal({3, 2}, mx::float32, 0.0f, 1.0f, mx::random::key(5));
    mx::eval(packed, source, weight, matrix, bias);

    const auto permute = [&] { return mx::transpose(source, {1, 0, 2}); };
    const auto permute_outer = [&] {
        return mx::transpose(mx::reshape(source, {2, heads / 2, rows, dim}), {1, 0, 2, 3});
    };
    const auto repeat_rows = [&] {
        return mx::broadcast_to(mx::reshape(mx::slice(source, {0, 0, 0}, {1, rows, dim}), {rows, 1, dim}),
                                {rows, heads, dim});
    };
    const auto wide = [&](const Array& a) { return mx::broadcast_to(a, {rows, heads, dim}); };
    const Array half(0.5f);
    const auto scale = mx::compile([](const std::vector<Array>& in) {
        return std::vector{in[0] + in[0] * Array(0.5f)};
    });

    const std::vector<Case> cases{
        {"transpose", permute(), false},
        {"rms_norm packed", mx::fast::rms_norm(mx::abs(packed), weight, 1e-6f), true},
        {"rms_norm permuted", mx::fast::rms_norm(permute_outer(), weight, 1e-6f), false},
        {"rms_norm broadcast", mx::fast::rms_norm(repeat_rows(), weight, 1e-6f), false},
        {"layer_norm packed", mx::fast::layer_norm(mx::abs(packed), weight, weight, 1e-6f), true},
        {"layer_norm permuted", mx::fast::layer_norm(permute_outer(), weight, weight, 1e-6f), false},
        {"layer_norm broadcast", mx::fast::layer_norm(repeat_rows(), weight, weight, 1e-6f), false},
        {"sigmoid packed", mx::sigmoid(packed), true},
        {"sigmoid permuted", mx::sigmoid(permute()), false},
        {"compiled packed", scale({packed})[0], true},
        {"compiled permuted", scale({permute()})[0], false},
        {"matmul transposed", mx::matmul(mx::transpose(matrix), matrix), true},
        {"rope permuted", mx::fast::rope(permute(), dim, false, 10000.0f, 1.0f, 0), true},
        {"full scalar", mx::zeros({rows, dim}, mx::float32), true},
        {"full vector", mx::full({rows, heads, dim}, weight), false},
        {"full permuted", mx::full({rows, heads, dim}, permute()), false},
        {"contiguous permuted", mx::contiguous(permute()), true},
        {"contiguous transposed", mx::contiguous(mx::transpose(matrix), false), true},
        {"contiguous column major", mx::contiguous(mx::transpose(matrix), true), false},
        {"conv2d 8 channels", mx::conv2d(mx::ones({1, 2, 2, 3}), mx::ones({8, 1, 1, 3})), true},
        {"conv3d 8 channels", mx::conv3d(mx::ones({1, 2, 2, 2, 3}), mx::ones({8, 1, 1, 1, 3})), false},
        {"conv3d 16 channels", mx::conv3d(mx::ones({1, 2, 2, 2, 3}), mx::ones({16, 1, 1, 1, 3})), true},
        {"addmm permuted bias", mx::addmm(mx::transpose(matrix), matrix, matrix, 1.0f, 2.0f), true},
        {"addmm empty inner axis",
         mx::addmm(mx::transpose(bias), mx::zeros({2, 0}), mx::zeros({0, 3}), 1.0f, 2.0f), false},
        {"add last axis vector", mx::add(packed, weight), true},
        {"add broadcast vector and scalar", mx::add(wide(weight), half), false},
        {"add broadcast scalars", mx::add(wide(half), half), false},
        {"add permuted and scalar", mx::add(permute(), half), false},
        {"slice leading rows", mx::slice(packed, {1, 0, 0}, {4, heads, dim}), true},
        {"slice one row", mx::slice(packed, {2, 1, 0}, {3, 3, dim}), true},
        {"slice inner axis", mx::slice(packed, {0, 1, 0}, {rows, 3, dim}), false},
        {"slice stepped rows", mx::slice(packed, {0, 0, 0}, {rows, heads, dim}, {2, 1, 1}), false},
        {"slice reversed rows",
         mx::slice(packed, {rows - 1, 0, 0}, {-rows - 1, heads, dim}, {-1, 1, 1}), false},
        {"slice permuted", mx::slice(permute(), {1, 0, 0}, {4, heads, dim}), false},
        {"pad", mx::pad(permute(), {{1, 1}, {0, 0}, {0, 0}}), true},
    };

    int failures = 0;
    for (const auto& [name, graph, known] : cases) {
        // Compilation can be disabled, which would leave plain elementwise primitives.
        const bool compiled = !name.starts_with("compiled") ||
            std::string_view(graph.primitive().name()).starts_with("Compiled");
        const bool lazy = graph.status() == Array::Status::unscheduled;
        const bool got = vf::is_known_row_contiguous(graph);
        Array out = graph;
        mx::eval(out);
        const bool actual = out.flags().row_contiguous;
        const bool ok = lazy && compiled && got == known && actual == known;
        std::printf("%s %s known=%d evaluated=%d\n", ok ? "PASS" : "FAIL", name.c_str(), got, actual);
        failures += !ok;
    }

    const char* custom_ops[] = {
        "TrellisFoldedMoE",
        "TrellisNaxRowsGroup",
        "TrellisNaxPairedSwiglu",
        "TrellisMoePrefillNax",
        "TrellisMoePrefillInt8Nax",
        "Metal41NAXMatmul",
        "Metal41NAXFp8Scaled",
        "Metal41NAXFp8Block128",
        "Metal41NAXMxfp4Block32",
    };
    unsetenv("VESPERFORGE_LAZY_CUSTOM_ROW_CONTIG");
    for (const char* op_name : custom_ops) {
        Array arr = make_named_packed(op_name, {rows, dim});
        const bool lazy = arr.status() == Array::Status::unscheduled;
        const bool got_default = vf::is_known_row_contiguous(arr);
        setenv("VESPERFORGE_LAZY_CUSTOM_ROW_CONTIG", "0", 1);
        const bool got_disabled = vf::is_known_row_contiguous(arr);
        unsetenv("VESPERFORGE_LAZY_CUSTOM_ROW_CONTIG");
        mx::eval(arr);
        const bool actual = arr.flags().row_contiguous;
        const bool ok = lazy && got_default && !got_disabled && actual;
        std::printf(
            "%s custom %s default=%d disabled=%d evaluated=%d\n",
            ok ? "PASS" : "FAIL",
            op_name,
            got_default,
            got_disabled,
            actual);
        failures += !ok;
    }
    {
        Array split = make_named_packed("TrellisNaxRowsSplit", {rows, dim});
        setenv("VESPERFORGE_LAZY_CUSTOM_ROW_CONTIG", "0", 1);
        const bool got_split = vf::is_known_row_contiguous(split);
        unsetenv("VESPERFORGE_LAZY_CUSTOM_ROW_CONTIG");
        Array unknown = make_named_packed("UnknownCustomOp", {rows, dim});
        const bool got_unknown = vf::is_known_row_contiguous(unknown);
        const bool ok = got_split && !got_unknown;
        std::printf("%s custom gate split=%d unknown=%d\n", ok ? "PASS" : "FAIL", got_split, got_unknown);
        failures += !ok;
    }
    return failures == 0 ? 0 : 1;
}
