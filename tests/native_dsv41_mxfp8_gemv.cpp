// DeepSeek-V4.1 MXFP8 GEMV dispatch and parity tests.
//
// Standalone build and run on Apple silicon:
//   python3 tools/run_native_tests.py --suite native_dsv41_mxfp8_gemv --jobs 3

#include "deepseek41_linear.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

namespace mx = mlx::core;
namespace gemv = vf::dsv41::mxfp8_gemv;
using mx::array;

struct Shape {
    int rows;
    int k;
    int n;
};

constexpr Shape added[] = {
    {10, 512, 128},
    {21, 512, 128},
    {22, 512, 128},
    {23, 512, 128},
    {24, 512, 128},
    {35, 512, 128},
    {37, 512, 128},
    {42, 512, 128},
    {44, 512, 128},
    {45, 512, 128},
    {49, 512, 128},
    {51, 512, 128},
    {52, 512, 128},
    {53, 512, 128},
    {54, 512, 128},
    {55, 512, 128},
    {10, 5120, 32},
};

array activation(int rows, int cols) {
    return mx::astype(mx::random::normal({rows, cols}, mx::float32, 0, 1, mx::random::key(401)),
                      mx::bfloat16);
}

array offset_view(const array& x, int elements) {
    auto padded = mx::concatenate({mx::zeros({elements}, x.dtype()), mx::flatten(x)});
    auto view = mx::reshape(mx::slice(padded, {elements}, {elements + static_cast<int>(x.size())}), x.shape());
    mx::eval(view);
    if (!view.flags().row_contiguous || view.offset() != elements * static_cast<int64_t>(x.itemsize())) {
        throw std::runtime_error("expected a contiguous offset view");
    }
    return view;
}

void require_match(const array& expected, const array& actual, const std::string& label) {
    mx::eval(expected, actual);
    if (expected.shape() != actual.shape() || expected.dtype() != actual.dtype() ||
        expected.nbytes() != actual.nbytes()) {
        throw std::runtime_error(label + ": output metadata mismatch");
    }
    auto lhs = expected.data<mx::bfloat16_t>(), rhs = actual.data<mx::bfloat16_t>();
    const size_t count = expected.size();
    if (std::memcmp(lhs, rhs, expected.nbytes()) == 0) return;
    for (size_t i = 0; i < count; ++i) {
        uint16_t l, r;
        std::memcpy(&l, lhs + i, sizeof(l));
        std::memcpy(&r, rhs + i, sizeof(r));
        if (l != r) throw std::runtime_error(label + ": BF16 mismatch at " + std::to_string(i));
    }
}

void verify_shape(Shape shape) {
    const auto [rows, k, n] = shape;
    const std::string label = "W=" + std::to_string(rows) + " K=" + std::to_string(k) + " N=" + std::to_string(n);
    auto x = activation(rows, k);
    auto q = mx::quantize(activation(n, k), 32, 8, "mxfp8");
    mx::eval(x, q[0], q[1]);

    vf::Weights weights;
    weights.defaults = {32, 8};
    weights.default_mode = vf::QuantMode::mxfp8;
    weights.tensors.emplace("proj.weight", offset_view(q[0], 1));
    weights.tensors.emplace("proj.scales", q[1]);
    auto compare_projection = [&](const array& input) {
        auto expected = weights.float_linear(input, "proj", true);
        const uint64_t calls_before = gemv::calls;
        auto result = vf::dsv41::decode_linear(weights, input, "proj", true);
        if (gemv::calls != calls_before + 1) throw std::runtime_error(label + ": new shape fell back");
        require_match(expected, result, label);
        return result;
    };
    auto finite = compare_projection(offset_view(x, 1));
    compare_projection(offset_view(x, 2));

    const float inf = std::numeric_limits<float>::infinity();
    const auto filled = [&](float value) { return mx::full({1, k}, value, mx::bfloat16); };
    auto poisoned = mx::concatenate({filled(std::numeric_limits<float>::quiet_NaN()),
                                    mx::slice(x, {1, 0}, {rows - 2, k}), filled(inf), filled(-inf)}, 0);
    auto with_poison = compare_projection(poisoned);
    require_match(mx::contiguous(mx::slice(finite, {1, 0}, {rows - 2, n})),
                  mx::contiguous(mx::slice(with_poison, {1, 0}, {rows - 2, n})), label + ": finite rows changed");

    setenv("VESPERFORGE_DSV41_MXFP8_GEMV", "0", 1);
    const uint64_t calls_before = gemv::calls;
    auto stock = vf::dsv41::decode_linear(weights, x, "proj", true);
    unsetenv("VESPERFORGE_DSV41_MXFP8_GEMV");
    if (gemv::calls != calls_before) throw std::runtime_error("environment control did not select stock");
    require_match(finite, stock, label + ": stock fallback");

    mx::set_default_device(mx::Device::cpu);
    const bool cpu_supported = gemv::supports(x, q[0], q[1], vf::Quant{32, 8}, vf::QuantMode::mxfp8);
    mx::set_default_device(mx::Device::gpu);
    if (cpu_supported) throw std::runtime_error("GPU GEMV accepted CPU device");
}

}  // namespace

int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        if (!gemv::shape_qualified(8, 512, 128) || !gemv::shape_qualified(128, 1024, 519) ||
            gemv::shape_qualified(1, 512, 128) || gemv::shape_qualified(129, 1024, 519) ||
            gemv::shape_qualified(9, 512, 128) || gemv::shape_qualified(65, 512, 128) ||
            gemv::shape_qualified(16, 513, 128) || gemv::shape_qualified(16, 512, 31)) {
            throw std::runtime_error("legacy qualification or invalid-shape rejection changed");
        }
        for (const int n : {32, 127, 128, 511, 512, 519, 2049, 32768}) {
            for (const int k : {512, 768, 1024, 1280, 5120}) {
                const int legacy_limit = n < 512 ? 8 : k >= 1024 ? 128 : 1;
                for (int rows = 2; rows <= legacy_limit; ++rows) {
                    if (!gemv::shape_qualified(rows, k, n)) {
                        throw std::runtime_error("previously qualified shape fell back");
                    }
                }
            }
        }
        for (Shape shape : added) {
            verify_shape(shape);
            mx::clear_cache();
        }
        std::puts("PASS MXFP8 GEMV qualification and 0-ULP parity");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
