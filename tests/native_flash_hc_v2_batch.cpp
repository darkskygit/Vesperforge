#include "flash_hc_v2.hpp"

#include <cstdio>
#include <functional>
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

Array lane(const Array& x, int row) {
    return mx::slice(x, {row, 0}, {row + 1, x.shape(1)});
}

bool bits_equal(const Array& a, const Array& b) {
    return a.shape() == b.shape() &&
           mx::all(mx::equal(mx::view(a, mx::uint16), mx::view(b, mx::uint16))).item<bool>();
}

bool verify(int rows, const Weights& w, bool inject, bool pending_write) {
    const auto x = synthetic({rows, width}, 77);
    const auto branch = synthetic({rows, hidden}, 31);
    const auto gate = synthetic({rows, hc}, 41);
    const ResidualWrite write{branch, gate};
    const auto batch = project(w, "hc", x, inject, pending_write ? &write : nullptr);
    if (!batch) {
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
} // namespace

int main() {
    vf::mx::set_default_device(vf::mx::Device::gpu);
    try {
        for (int group : {32, 64}) {
            Weights w;
            w.tensors.emplace("hc.hc_norm.weight", synthetic({width}, 8));
            projection(w, "hc.input_mix_weight_down", width, rank, group, 5, 11);
            projection(w, "hc.input_mix_weight_up", rank, width, group, 6, 17);
            projection(w, "hc.block_inject_weight", width, hc, group, 8, 23);
            for (int rows : {2, 4}) {
                if (!verify(rows, w, true, false) || !verify(rows, w, true, true) ||
                    !verify(rows, w, false, false)) {
                    std::puts("{\"status\":\"fail\",\"bitwise\":false}");
                    return 1;
                }
            }
        }
        std::puts("{\"status\":\"pass\",\"bitwise\":true,\"groups\":12,\"lanes_compared\":36}");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
