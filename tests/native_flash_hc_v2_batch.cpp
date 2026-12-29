#include "flash_hc_v2.hpp"

#include <cstdio>
#include <functional>
#include <limits>
#include <numeric>

namespace {
using namespace vf;
using namespace vf::flash_hc_v2;

Array synthetic(const mx::Shape& shape, int seed) {
    const auto n = std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>());
    auto x = mx::arange(n, mx::float32);
    return mx::reshape(mx::astype(mx::sin((x + Array(seed)) * 0.193f) * 0.15f,
                                  mx::bfloat16), shape);
}

void projection(Weights& w, const std::string& key, int in, int out, int group, int bits, int seed) {
    const auto pack = mx::quantize(synthetic({out, in}, seed), group, bits);
    w.overrides.emplace(key, Quant{group, bits});
    w.tensors.emplace(key + ".weight", pack[0]);
    w.tensors.emplace(key + ".scales", pack[1]);
    w.tensors.emplace(key + ".biases", pack[2]);
}

Array matrix(int nrows, int columns, int seed, float amplitude) {
    const auto r = mx::reshape(mx::arange(nrows, mx::float32), {nrows, 1});
    const auto c = mx::arange(columns, mx::float32);
    return mx::astype(amplitude * (mx::sin(0.239f * r + 0.093f * c + 0.031f * r * c + Array(seed)) +
                                  0.5f * mx::cos(0.411f * r - 0.285f * c + 0.023f * r * c)),
                      mx::bfloat16);
}

Weights make_weights(int h, int group, bool dense_down, bool dense_up) {
    const int k = hc * h;
    const int r = rank_for(h);
    Weights w;
    w.tensors.emplace("hc.hc_norm.weight", synthetic({k}, 8));
    const auto add = [&](const std::string& name, int in, int out, bool dense, int bits, int seed) {
        if (dense) {
            w.tensors.emplace(name + ".weight", matrix(out, in, seed, 0.032f));
        } else {
            projection(w, name, in, out, group, bits, seed);
        }
    };
    add("hc.input_mix_weight_down", k, r, dense_down, 5, 11);
    add("hc.input_mix_weight_up", r, k, dense_up, 6, 17);
    add("hc.block_inject_weight", k, hc, dense_down, 8, 23);
    return w;
}

Array lane(const Array& x, int row) {
    return mx::slice(x, {row, 0}, {row + 1, x.shape(1)});
}

bool bits_equal(const Array& a, const Array& b) {
    return a.shape() == b.shape() &&
           mx::all(mx::equal(mx::view(a, mx::uint16), mx::view(b, mx::uint16))).item<bool>();
}

bool verify(int rows, int h, const Weights& w, bool inject, bool pending_write, bool dense_up) {
    const auto x = matrix(rows, hc * h, 77, 0.9f);
    const auto branch = matrix(rows, h, 31, 0.7f);
    const auto gate = matrix(rows, hc, 41, 0.5f);
    const ResidualWrite write{branch, gate};
    const auto batch = project(w, "hc", x, inject, pending_write ? &write : nullptr);
    if (!batch) {
        return false;
    }
    const auto residual = pending_write ?
        x + mx::reshape(mx::expand_dims(branch, 1) * mx::expand_dims(gate, 2), x.shape()) : x;
    const auto zero = mx::zeros({rows, hc}, mx::bfloat16);
    if (!bits_equal(batch->residual, residual) ||
        (dense_up && !inject && !bits_equal(batch->injection, zero))) {
        return false;
    }
    for (int i = 0; i < rows; ++i) {
        const auto one_branch = lane(branch, i);
        const auto one_gate = lane(gate, i);
        const ResidualWrite one_write{one_branch, one_gate};
        const auto one = project(w, "hc", lane(x, i), inject, pending_write ? &one_write : nullptr);
        if (!one || !bits_equal(lane(batch->mixed, i), one->mixed) ||
            !bits_equal(lane(batch->residual, i), one->residual) ||
            (inject && !bits_equal(lane(batch->injection, i), one->injection))) {
            return false;
        }
    }
    return true;
}
bool verify_rejection(int h) {
    const std::string key = "hc.input_mix_weight_up";
    const auto x = matrix(1, hc * h, 77, 0.9f);
    auto w = make_weights(h, 32, true, true);
    const auto transposed = mx::transpose(matrix(rank_for(h), hc * h, 19, 0.032f));
    mx::eval(transposed);
    w.tensors.insert_or_assign(key + ".weight", transposed);
    if (transposed.flags().row_contiguous || project(w, "hc", x, true)) {
        std::fprintf(stderr, "H=%d non-contiguous weight was not rejected\n", h);
        return false;
    }
    w.tensors.insert_or_assign(key + ".weight", matrix(hc * h, rank_for(h), 17, 0.032f));
    w.tensors.emplace(key + ".bias", mx::zeros({hc * h}, mx::bfloat16));
    if (project(w, "hc", x, true)) {
        std::fprintf(stderr, "H=%d projection with bias was not rejected\n", h);
        return false;
    }
    return true;
}

bool compare_stock_readout(int h) {
    const auto w = make_weights(h, 32, true, true);
    const auto x = matrix(1, hc * h, 77, 0.9f);
    const auto fused = project(w, "hc", x, true);
    if (!fused) {
        std::fprintf(stderr, "H=%d dense projection declined the stock comparison\n", h);
        return false;
    }
    const auto groups = mx::reshape(mx::astype(x, mx::float32), {1, hc, h});
    const auto scale = 1.0f + mx::reshape(mx::astype(w.get("hc.hc_norm.weight"), mx::float32), {hc, h});
    const auto norm = mx::astype(mx::reshape(groups * mx::rsqrt(mx::mean(mx::square(groups), -1, true) +
                    1e-6f) * scale, x.shape()), x.dtype());
    const auto down = w.linear(norm, "hc.input_mix_weight_down", true) / Array(hc, x.dtype());
    const auto up = w.linear(down * mx::sigmoid(down), "hc.input_mix_weight_up", true);
    const auto mixed = mx::mean(mx::reshape(mx::sigmoid(up) * norm, {1, hc, h}), -2);
    const auto inj = Array(2, x.dtype()) * mx::sigmoid(
        w.linear(norm, "hc.block_inject_weight", true) / Array(hc, x.dtype()));
    const float mix_diff = mx::max(mx::abs(mx::astype(fused->mixed, mx::float32) -
                                          mx::astype(mixed, mx::float32))).item<float>();
    const float inj_diff = mx::max(mx::abs(mx::astype(fused->injection, mx::float32) -
                                          mx::astype(inj, mx::float32))).item<float>();
    std::printf("H=%d stock max_abs_diff mixed=%g injection=%g\n", h, mix_diff, inj_diff);
    return mix_diff <= 0.03125f && inj_diff <= 0.03125f;
}
bool verify_row_isolation(int h) {
    const auto w = make_weights(h, 32, true, true);
    const auto x = matrix(4, hc * h, 77, 0.9f);
    const auto branch = matrix(4, h, 31, 0.7f);
    const auto gate = matrix(4, hc, 41, 0.5f);
    const auto nan = mx::full({1, hc * h}, Array(std::numeric_limits<float>::quiet_NaN()), mx::bfloat16);
    const auto poisoned = mx::concatenate({nan, mx::slice(x, {1, 0}, {4, hc * h})}, 0);
    const ResidualWrite write{branch, gate};
    const auto batch = project(w, "hc", poisoned, true, &write);
    if (!batch || !mx::all(mx::isnan(lane(batch->mixed, 0))).item<bool>()) {
        return false;
    }
    for (int r = 1; r < 4; ++r) {
        const auto b = lane(branch, r);
        const auto g = lane(gate, r);
        const ResidualWrite one_write{b, g};
        const auto one = project(w, "hc", lane(x, r), true, &one_write);
        if (!one || !bits_equal(lane(batch->mixed, r), one->mixed) ||
            !bits_equal(lane(batch->residual, r), one->residual) ||
            !bits_equal(lane(batch->injection, r), one->injection)) {
            return false;
        }
    }
    return true;
}
} // namespace

int main() {
    vf::mx::set_default_device(vf::mx::Device::gpu);
    try {
        int cases = 0;
        for (int h : {2048, 2560}) {
            if (!verify_rejection(h) || !compare_stock_readout(h)) return 1;
            if (!verify_row_isolation(h)) {
                std::fprintf(stderr, "H=%d poisoned row isolation failed\n", h);
                return 1;
            }
            for (int group : {32, 64}) {
                for (bool dense_down : {false, true}) {
                    for (bool dense_up : {false, true}) {
                        const auto w = make_weights(h, group, dense_down, dense_up);
                        for (int rows = 1; rows <= 8; ++rows) {
                            for (bool pending : {false, true}) {
                                for (bool inject : {false, true}) {
                                    if (!verify(rows, h, w, inject, pending, dense_up)) {
                                        std::fprintf(stderr, "H=%d group=%d rows=%d dense_down=%d dense_up=%d "
                                                     "inject=%d pending=%d bitwise mismatch\n",
                                                     h, group, rows, dense_down, dense_up, inject, pending);
                                        return 1;
                                    }
                                    ++cases;
                                }
                            }
                        }
                    }
                }
            }
        }
        std::printf("{\"status\":\"pass\",\"bitwise\":true,\"cases\":%d}\n", cases);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
