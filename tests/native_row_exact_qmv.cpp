#include "text_weights.hpp"

#include <cstdio>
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
            for (int bits : {4, 8}) {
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
        const bool fallback = unsupported();
        std::printf("{\"status\":\"%s\",\"bitwise\":true,\"layouts\":%d,\"small_fallback\":%s}\n",
                    fallback ? "pass" : "fail", cases, fallback ? "true" : "false");
        return fallback ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
