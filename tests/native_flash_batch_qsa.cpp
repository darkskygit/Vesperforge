#include "../native/attention.hpp"
#include "../native/flash_batch_qk_prep.hpp"

#include <cstdio>
#include <stdexcept>

namespace {
namespace mx = mlx::core;
using vf::Array;
using namespace vf::attention_detail;

Array bf16(const mx::Shape& shape) {
    return mx::astype(mx::random::normal(shape), mx::bfloat16);
}

int mismatch(const Array& a, const Array& b) {
    return mx::sum(mx::astype(mx::not_equal(mx::view(a, mx::uint16),
                                           mx::view(b, mx::uint16)), mx::int32)).item<int>();
}

int qk_check(int width, bool yarn) {
    const auto q = bf16({width, 24, 512});
    const auto k = bf16({width, 2, 256});
    const auto i = bf16({width, 5, 128});
    const auto qw = bf16({256});
    const auto kw = bf16({256});
    const auto iw = bf16({128});
    const auto positions = mx::reshape(mx::arange(7537, 7537 + width * 3), {width, 3});
    const RotaryEmbedding rope(yarn);
    std::optional<vf::flash_qk_prep::Scales> stock_scale, batch_scale;
    const auto batch = vf::flash_batch_qk_prep::run(q, k, i, positions, rope.axes, rope.inv_freq,
                                                   yarn, rope.attention_scale, qw, kw, iw, batch_scale);
    if (!batch) {
        throw std::runtime_error("Q/K batch canary did not select its kernel");
    }
    auto lane = [](const Array& x, int n) {
        return mx::slice(x, {n, 0, 0}, {n + 1, x.shape(1), x.shape(2)});
    };
    int different = 0;
    for (int n = 0; n < width; ++n) {
        const auto single = vf::flash_qk_prep::run(
            lane(q, n), lane(k, n), lane(i, n), mx::slice(positions, {n, 0}, {n + 1, 3}),
            rope.axes, rope.inv_freq, yarn, rope.attention_scale, qw, kw, iw, stock_scale);
        if (!single) {
            throw std::runtime_error("Singleton Q/K control was ineligible");
        }
        different += mismatch((*single)[0], lane((*batch)[0], n));
        different += mismatch((*single)[1], mx::transpose(lane((*batch)[1], n), {1, 0, 2}));
        different += mismatch((*single)[2], lane((*batch)[2], n));
    }
    return different;
}

int indexed_check(int width, int depth) {
    int different = 0;
    for (int n = 0; n < width; ++n) {
        const int end = depth + n;
        const auto q = bf16({1, full_heads, full_head_dim});
        const auto k_buffer = bf16({kv_heads, end + 19, full_head_dim});
        const auto v_buffer = bf16({kv_heads, end + 37, full_head_dim});
        const auto k = kv_prefix(k_buffer, end);
        const auto v = kv_prefix(v_buffer, end);
        const auto iq = bf16({1, index_heads, index_head_dim});
        const auto ik = bf16({end / block_size, index_head_dim});
        const auto a = sparse_rows(q, k, v, iq, ik, end - 1);
        const auto b = sparse_rows(q, k, v, iq, ik, end - 1, false, width);
        different += mismatch(a, b);
    }
    return different;
}
}

int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        mx::random::seed(42);
        int qk_diff = 0, indexed_diff = 0;
        for (int width : {2, 4}) {
            qk_diff += qk_check(width, false) + qk_check(width, true);
            for (int base : {7544, 16096, 65272}) {
                indexed_diff += indexed_check(width, base);
            }
        }
        const auto& qk = vf::flash_batch_qk_prep::dispatches;
        const auto& qsa = vf::qsa_indexed_decode::batch_lane_calls;
        const bool pass = qk_diff == 0 && indexed_diff == 0 && qk[2] == 2 && qk[4] == 2
                          && qsa[2] == 6 && qsa[4] == 12 && vf::qsa_indexed_decode::calls == 0;
        std::printf("{\"pass\":%s,\"qk_bitwise_mismatches\":%d,\"indexed_bitwise_mismatches\":%d,"
                    "\"qk_dispatch_w2_w4\":[%llu,%llu],\"indexed_lanes_w2_w4\":[%llu,%llu]}\n",
                    pass ? "true" : "false", qk_diff, indexed_diff,
                    (unsigned long long)qk[2], (unsigned long long)qk[4],
                    (unsigned long long)qsa[2], (unsigned long long)qsa[4]);
        return pass ? 0 : 2;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
