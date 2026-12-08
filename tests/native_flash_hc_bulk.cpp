#include "flash_hc_bulk.hpp"

#include <cassert>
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

int main() {
    try {
        vf::mx::set_default_device(vf::mx::Device::gpu);
        const bool exact = vf::flash_hc_bulk::exact_probe(vf::mx::new_stream(vf::mx::Device::gpu));
        std::cout << "{\"norm_residual_and_next_norm_bitwise\":" << (exact ? "true" : "false")
                  << ",\"rows\":1024,\"weight_dtypes\":2}\n";
        return check_up_mix() && exact ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
