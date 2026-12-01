#include "attention.hpp"
#include "mlx/random.h"

#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

namespace {
using vf::Array;
namespace mx = vf::mx;

uint64_t mismatches(const Array& a, const Array& b) {
    const auto lhs = mx::contiguous(a);
    const auto rhs = mx::contiguous(b);
    mx::eval(lhs, rhs);
    if (lhs.dtype() != mx::bfloat16 || rhs.dtype() != mx::bfloat16 || lhs.shape() != rhs.shape()) {
        throw std::runtime_error("unexpected BF16 comparison shape or dtype");
    }
    const auto* x = lhs.data<uint16_t>();
    const auto* y = rhs.data<uint16_t>();
    uint64_t count = 0;
    for (size_t i = 0; i < lhs.size(); ++i) {
        count += x[i] != y[i];
    }
    return count;
}

Array input(int rows, uint64_t seed, float scale = 1.0f) {
    return mx::astype(mx::random::normal({rows, vf::gdn::channels}, mx::float32, 0.0f,
                                        scale, mx::random::key(seed)), mx::bfloat16);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }
    try {
        using namespace vf::gdn;
        using namespace vf::attention_detail;
        mx::set_default_device(mx::Device::gpu);
        std::ifstream manifest(argv[1]);
        uint64_t layers = 0;
        uint64_t cases = 0;
        std::array<uint64_t, 4> bad{};
        std::array<uint64_t, 4> values{};
        std::array<uint64_t, 9> stage_bad{};
        std::array<uint64_t, 9> stage_values{};
        for (std::string path, name; manifest >> std::quoted(path) >> name;) {
            const auto saved = mx::load_safetensors(path, mx::Device::cpu);
            const auto& weight = saved.first.at(name);
            auto stock_tail = mx::zeros({tail, channels}, mx::bfloat16);
            auto fused_tail = stock_tail;
            ++layers;
            for (const int rows : {64, 376, 1024, 1024}) {
                auto qkv = input(rows, 19 + cases, cases % 2 ? 1.75f : 0.25f);
                if (!prefill_prework_eligible(qkv, stock_tail, weight)) {
                    return 3;
                }
                auto control = delta_prework_stock(qkv, stock_tail, weight,
                                                  DeltaVariant::FlashNext, true);
                auto fused = prefill_prework(qkv, fused_tail, weight);
                auto trace = diagnose_prefill_prework(qkv, fused_tail, weight);
                const auto conv_input = mx::concatenate({fused_tail, qkv}, 0);
                const auto stock_conv = mx::squeeze(mx::conv1d(mx::expand_dims(conv_input, 0),
                                                              weight, 1, 0, 1, channels), 0);
                const auto stock_silu_same_input = trace.convolved * mx::sigmoid(trace.convolved);
                const auto stock_silu = stock_conv * mx::sigmoid(stock_conv);
                const auto same_q = mx::reshape(
                    mx::slice(trace.activated, {0, 0}, {rows, key_heads * dim}), fused.q.shape());
                const auto same_k = mx::reshape(
                    mx::slice(trace.activated, {0, key_heads * dim}, {rows, 2 * key_heads * dim}),
                    fused.k.shape());
                const auto normalize = [](const Array& x) {
                    return x * mx::rsqrt(mx::sum(mx::square(x), -1, true) +
                                         Array(vf::attention_detail::eps, x.dtype()));
                };
                const auto stock_q = normalize(same_q) * Array(1.0f / std::sqrt(dim), same_q.dtype());
                const auto stock_k = normalize(same_k);
                const std::array<const Array*, 9> stage_ref{
                    &stock_conv, &stock_silu_same_input, &stock_silu, &control.v,
                    &stock_q, &stock_k, &fused.q, &fused.k, &fused.v,
                };
                const std::array<const Array*, 9> stage_fused{
                    &trace.convolved, &trace.activated, &trace.activated, &fused.v,
                    &trace.result.q, &trace.result.k, &trace.result.q, &trace.result.k, &trace.result.v,
                };
                for (size_t i = 0; i < stage_ref.size(); ++i) {
                    stage_values[i] += stage_ref[i]->size();
                    stage_bad[i] += mismatches(*stage_ref[i], *stage_fused[i]);
                }
                const std::array<const Array*, 4> a{&control.q, &control.k, &control.v, &control.tail};
                const std::array<const Array*, 4> b{&fused.q, &fused.k, &fused.v, &fused.tail};
                for (size_t i = 0; i < a.size(); ++i) {
                    values[i] += a[i]->size();
                    bad[i] += mismatches(*a[i], *b[i]);
                }
                stock_tail = std::move(control.tail);
                fused_tail = std::move(fused.tail);
                ++cases;
            }
        }
        auto print = [](const auto& x) {
            std::cout << "[";
            for (size_t i = 0; i < x.size(); ++i) {
                std::cout << (i == 0 ? "" : ",") << x[i];
            }
            std::cout << "]";
        };
        std::cout << "{\"layers\":" << layers << ",\"cases\":" << cases
                  << ",\"prefill_prework_calls\":" << prefill_prework_calls << ",\"values\":";
        print(values);
        std::cout << ",\"mismatches_q_k_v_tail\":";
        print(bad);
        std::cout << ",\"stage_order\":[\"conv\",\"silu_same_conv\",\"silu_end_to_end\",\"v_end_to_end\","
                     "\"q_same_activation\",\"k_same_activation\",\"q_diagnostic_vs_production\","
                     "\"k_diagnostic_vs_production\",\"v_diagnostic_vs_production\"]";
        std::cout << ",\"stage_values\":";
        print(stage_values);
        std::cout << ",\"stage_mismatches\":";
        print(stage_bad);
        std::cout << "}" << std::endl;
        return layers == 36 && cases == 144 && bad == std::array<uint64_t, 4>{} &&
               stage_bad == std::array<uint64_t, 9>{} ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 4;
    }
}
