// DeepSeek-V4.1 BF16 parity for the qualified small KV projections.
#include "dsv41_bf16_gemv.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace {
namespace mx = mlx::core;
namespace gemv = vf::dsv41::bf16_gemv;
using mx::array;

array offset_bf16(const array& input, int elements) {
    const auto flat = mx::concatenate({mx::zeros({elements}, mx::bfloat16), mx::flatten(input)});
    auto view = mx::reshape(mx::slice(flat, {elements}, {elements + static_cast<int>(input.size())}),
                            input.shape());
    mx::eval(view);
    if (!view.flags().row_contiguous || view.offset() % 16 != 2 * elements) {
        throw std::runtime_error("expected the requested contiguous BF16 offset");
    }
    return view;
}

array stock(const array& x, const array& w) {
    return mx::squeeze(mx::matmul(mx::expand_dims(x, 1),
                                  mx::expand_dims(mx::transpose(w), 0)), 1);
}

void check_projection(const array& x, const array& w, int nan_row = -1) {
    const auto before = gemv::calls;
    auto y = gemv::project(x, w);
    if (!y || gemv::calls != before + 1) {
        throw std::runtime_error("expected one BF16 GEMV call");
    }
    auto ref = stock(x, w);
    if (y->nbytes() != ref.nbytes() || y->shape() != ref.shape() || y->dtype() != ref.dtype()) {
        throw std::runtime_error("BF16 GEMV output metadata mismatch");
    }
    auto actual = mx::contiguous(mx::view(*y, mx::uint16));
    auto expected = mx::contiguous(mx::view(ref, mx::uint16));
    mx::eval(actual, expected);
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto a = actual.data<uint16_t>()[i];
        const auto b = expected.data<uint16_t>()[i];
        if (nan_row >= 0 && i / static_cast<size_t>(w.shape(0)) == static_cast<size_t>(nan_row)) {
            if ((a & 0x7fff) <= 0x7f80 || (b & 0x7fff) <= 0x7f80) {
                throw std::runtime_error("expected NaN in the poisoned activation row");
            }
            continue;
        }
        if (a != b) {
            std::fprintf(stderr, "BF16 GEMV mismatch at W=%d K=%d N=%d xoff=%lld woff=%lld i=%zu: %04x vs %04x\n",
                         x.shape(0), x.shape(1), w.shape(0), x.offset(), w.offset(), i,
                         static_cast<unsigned>(a), static_cast<unsigned>(b));
            throw std::runtime_error("BF16 GEMV differs from stock");
        }
    }
}

void check_shape(int k, int n, int lanes) {
    auto x = mx::astype(mx::random::normal({lanes, k}), mx::bfloat16);
    auto w = mx::astype(mx::random::normal({n, k}), mx::bfloat16);
    mx::eval(x, w);
    check_projection(x, w);
    for (int offset : {1, 2}) {
        check_projection(offset_bf16(x, offset), w);
        check_projection(x, offset_bf16(w, offset));
    }
    const float inf = std::numeric_limits<float>::infinity();
    const auto positive_w = mx::add(mx::abs(w), mx::array(1, mx::bfloat16));
    for (float special : {std::numeric_limits<float>::quiet_NaN(), inf, -inf}) {
        const int row = lanes / 2;
        auto poisoned = mx::concatenate({mx::slice(x, {0, 0}, {row, k}),
                                         mx::full({1, k}, special, mx::bfloat16),
                                         mx::slice(x, {row + 1, 0}, {lanes, k})}, 0);
        mx::eval(poisoned, positive_w);
        check_projection(poisoned, positive_w, special == inf || special == -inf ? -1 : row);
    }
}

void check_declines(const array& x, const array& w) {
    const auto before = gemv::calls;
    if (gemv::project(x, w) || gemv::calls != before) {
        throw std::runtime_error("expected BF16 GEMV to defer to stock");
    }
}

void check_fallbacks() {
    auto w = mx::ones({512, 5120}, mx::bfloat16);
    auto wk = mx::ones({128, 512}, mx::bfloat16);
    auto x = mx::ones({8, 5120}, mx::bfloat16);
    mx::eval(w, wk, x);
    for (int lanes : {1, 5, 129, 257}) {
        check_declines(mx::ones({lanes, 5120}, mx::bfloat16), w);
    }
    for (int lanes : {1, 2, 5, 8, 10, 11, 15, 16, 80, 129, 257}) {
        check_declines(mx::ones({lanes, 512}, mx::bfloat16), wk);
    }
    check_declines(x, mx::ones({513, 5120}, mx::bfloat16));
    check_declines(x, mx::ones({512, 4992}, mx::bfloat16));
    setenv("VESPERFORGE_DSV41_BF16_GEMV", "0", 1);
    check_declines(x, w);
    unsetenv("VESPERFORGE_DSV41_BF16_GEMV");
    mx::set_default_device(mx::Device::cpu);
    check_declines(x, w);
    mx::set_default_device(mx::Device::gpu);
}
}  // namespace

int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        mx::random::seed(494);
        for (int lanes : {4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                          32, 40, 48, 64, 80, 96, 112, 128}) {
            check_shape(5120, 512, lanes);
        }
        check_fallbacks();
        std::puts("PASS: DeepSeek-V4.1 short BF16 projection parity and fallback");
        return 0;
    } catch (const std::exception& err) {
        std::fprintf(stderr, "%s\n", err.what());
        return 1;
    }
}
