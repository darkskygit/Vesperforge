#include "flash_hc_bulk.hpp"

#include <array>
#include <cassert>
#include <vector>
#include <iostream>

bool check_up_mix() {
    namespace hc = vf::flash_hc_bulk;
    namespace mx = vf::mx;
    constexpr int rows = 65;
    const auto sample = [](const mx::Shape& shape, int seed, float scale) {
        return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale,
                                            mx::random::key(seed)), mx::bfloat16);
    };
    const bool nax = mx::metal::is_nax_available();
    int bitwise = 0, dispatched = 0, nax_bitwise = 0;
    for (int hidden : {2048, 2560}) {
        const int rank = hidden / 8;
        const auto input = sample({rows, rank}, 9443, 0.4f);
        const auto normed = sample({rows, 4 * hidden}, 8269, 1.f);
        const auto weight = sample({4 * hidden, rank}, 5051, 0.05f);
        for (int group : {32, 64}) {
            const auto packed = mx::quantize(weight, group, 8);
            vf::Weights weights;
            weights.overrides.emplace("up", vf::Quant{group, 8});
            weights.tensors.emplace("up.weight", packed[0]);
            weights.tensors.emplace("up.scales", packed[1]);
            weights.tensors.emplace("up.biases", packed[2]);
            const auto up = weights.linear(input, "up");
            const auto before = hc::mix_calls;
            const auto fused = hc::project_up_mix(weights, "up", input, normed);
            assert(hc::mix_calls - before == static_cast<unsigned>(fused.has_value()));
            assert(nax || !fused);
            dispatched += fused.has_value();
            const auto expected = hc::reference_mix_up_mean(up, normed, {});
            const auto mixed = fused ? *fused : hc::mix_up_mean(up, normed);
            bitwise += hc::equal_bits(mixed, expected, {});
            if (nax) {
                const auto direct = vf::flash_hc_nax::up_mix(input, normed, packed[0], packed[1],
                                                             packed[2], group, hc::mix_mode(hidden));
                nax_bitwise += hc::equal_bits(direct, expected, {});
            }
        }
    }
    std::cout << "{\"up_mix_q8_cases\":4,\"bitwise\":" << bitwise
              << ",\"nax_available\":" << (nax ? "true" : "false")
              << ",\"nax_dispatches\":" << dispatched
              << ",\"nax_bitwise\":" << nax_bitwise << "}\n";
    return bitwise == 4 && (!nax || (dispatched == 4 && nax_bitwise == 4));
}

namespace {

namespace hc = vf::flash_hc_bulk;
namespace mx = vf::mx;

mx::array boundary_bf16(int rows, int cols, uint32_t seed, float scale) {
    constexpr std::array edges{0.0f, -0.0f, 0x1p-126f, -0x1p-126f, 0x1p-133f, -0x1p-133f,
                               0x1p-8f, -0x1p-8f, 1.0f, -1.0f, 32.0f, -32.0f, 128.0f, -128.0f};
    std::vector<float> values(static_cast<size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            seed = 1664525u * seed + 1013904223u;
            const int sample = static_cast<int>((seed >> 16) & 1023u) - 512;
            float v = float(sample) * (scale / 512.0f);
            if ((c == 0 || c == cols - 1 || c % 31 == 0) && (r < 2 || r % 31 == 0 || r == rows - 1)) {
                v = edges[(static_cast<size_t>(r) + c + (seed >> 27)) % edges.size()];
            }
            values[static_cast<size_t>(r) * cols + c] = v;
        }
    }
    return mx::array(values.begin(), {rows, cols}, mx::bfloat16);
}

bool check_dense_up_mix() {
    constexpr std::array rows_to_test{64, 65, 96, 127, 128, 256, 512, 1024, 2048, 4096};
    const auto sample = [](const mx::Shape& shape, uint64_t seed, float scale) {
        return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale,
                                            mx::random::key(seed)), mx::bfloat16);
    };
    const bool nax = mx::metal::is_nax_available();
    size_t cases = 0;
    size_t bitwise = 0;
    size_t dispatched = 0;
    size_t threshold_fallbacks = 0;
    for (const int hidden : {2048, 2560}) {
        const int rank = hidden / 8;
        const int width = hc::streams * hidden;
        for (const bool edge : {false, true}) {
            const auto weight = edge ? boundary_bf16(width, rank, 651u, 0.10f)
                                     : sample({width, rank}, 652u, 0.18f);
            mx::eval(weight);
            vf::Weights weights;
            weights.tensors.emplace("up.weight", weight);
            for (const int rows : rows_to_test) {
                const auto input = edge ? boundary_bf16(rows, rank, 649u, 0.12f)
                                        : sample({rows, rank}, 650u, 0.25f);
                const auto normed = edge ? boundary_bf16(rows, width, 653u, 0.8f)
                                         : sample({rows, width}, 654u, 1.15f);
                const auto before = hc::dense_up_mix_calls;
                const auto mix_before = hc::mix_calls;
                const auto fused = hc::project_up_mix(weights, "up", input, normed);
                const bool expect_fused = nax && rows != 64;
                if (fused.has_value() != expect_fused ||
                    hc::dense_up_mix_calls - before != static_cast<uint64_t>(expect_fused) ||
                    hc::mix_calls - mix_before != static_cast<uint64_t>(expect_fused)) {
                    std::cerr << "dense up-mix dispatch mismatch H=" << hidden << " rows=" << rows
                              << " edge=" << edge << '\n';
                    return false;
                }
                const auto up = mx::matmul(input, mx::transpose(weight));
                const auto expected = hc::reference_mix_up_mean(up, normed);
                const auto mixed = fused ? *fused : hc::mix_up_mean(up, normed);
                const bool exact = hc::equal_bits(mixed, expected, {});
                if (!exact) {
                    std::cerr << "dense up-mix bits differ H=" << hidden << " rows=" << rows
                              << " edge=" << edge << '\n';
                }
                ++cases;
                bitwise += exact;
                dispatched += fused.has_value();
                threshold_fallbacks += rows == 64 && !fused && exact;
            }
        }
    }
    std::cout << "{\"dense_up_mix_cases\":" << cases << ",\"bitwise\":" << bitwise
              << ",\"nax_available\":" << (nax ? "true" : "false")
              << ",\"dense_up_mix_calls\":" << dispatched
              << ",\"threshold_fallbacks_64\":" << threshold_fallbacks << "}\n";
    return cases == 40 && bitwise == cases && threshold_fallbacks == 4 &&
           dispatched == (nax ? 36u : 0u);
}

} // namespace

int main() {
    try {
        vf::mx::set_default_device(vf::mx::Device::gpu);
        const bool exact = vf::flash_hc_bulk::exact_probe(vf::mx::new_stream(vf::mx::Device::gpu));
        std::cout << "{\"norm_residual_and_next_norm_bitwise\":" << (exact ? "true" : "false")
                  << ",\"rows\":1024,\"weight_dtypes\":2}\n";
        return check_up_mix() && check_dense_up_mix() && exact ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
