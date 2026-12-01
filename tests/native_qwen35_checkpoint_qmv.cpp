#include "text_weights.hpp"
#include "precision_env.hpp"

#include <array>
#include <fstream>
#include <iostream>
#include <sstream>

namespace {
using namespace vf;

struct Projection {
    std::string shard;
    std::string name;
    int group;
    int bits;
};

std::vector<Projection> load_manifest(const char* path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot read projection manifest");
    }
    std::vector<Projection> result;
    for (std::string line; std::getline(input, line);) {
        Projection p{};
        std::istringstream cells(line);
        if (!std::getline(cells, p.shard, '\t') || !std::getline(cells, p.name, '\t') ||
            !(cells >> p.group >> p.bits)) {
            throw std::runtime_error("invalid projection manifest");
        }
        result.push_back(std::move(p));
    }
    return result;
}

Array input(int width, int k, int seed, mx::Dtype dtype) {
    auto x = mx::reshape(mx::arange(width * (k + 8), mx::float32), {width, k + 8});
    auto values = mx::sin((x + Array(seed)) * 0.127f) *
                  mx::exp(mx::remainder(x + Array(seed), Array(9.0f)) - 4.0f);
    return mx::slice(mx::astype(values, dtype), {0, 4}, {width, k + 4});
}

bool compare(const Weights& w, const Projection& p, bool gpu) {
    const auto& weight = w.get(p.name + ".weight");
    const auto& scales = w.get(p.name + ".scales");
    const auto& biases = w.get(p.name + ".biases");
    const int n = weight.shape(0);
    const int k = scales.shape(1) * p.group;
    bool passed = true;
    for (const int width : {2, 3, 4}) {
        // Use a strided BF16 view. Each row also passes the same strided view to stock QMV.
        auto x = input(width, k, 73 + width, scales.dtype());
        bool exact = row_exact_qmv::supports(x, weight, scales, biases, p.group, p.bits);
        if (exact && gpu) {
            const auto calls = row_exact_qmv::calls[width];
            const auto paired = row_exact_qmv::paired_four_calls;
            auto actual = w.linear(x, p.name, true);
            std::vector<Array> individual;
            for (int lane = 0; lane < width; ++lane) {
                individual.push_back(w.linear(mx::slice(x, {lane, 0}, {lane + 1, k}), p.name));
            }
            auto expected = mx::concatenate(std::move(individual), 0);
            const auto bits = mx::view(actual, mx::uint16);
            exact = row_exact_qmv::calls[width] == calls + 1 &&
                row_exact_qmv::paired_four_calls == paired + (width == 4) &&
                mx::array_equal(bits, mx::view(expected, mx::uint16)).item<bool>();
            if (width == 4) {
                const auto a = w.linear(mx::slice(x, {0, 0}, {2, k}), p.name, true);
                const auto b = w.linear(mx::slice(x, {2, 0}, {4, k}), p.name, true);
                auto split = mx::concatenate({a, b}, 0);
                exact &= mx::array_equal(bits, mx::view(split, mx::uint16)).item<bool>();
            }
        }
        std::cout << "bits=" << p.bits << " group=" << p.group << " n=" << n << " k=" << k
                  << " width=" << width << " pair=" << (width == 4 && gpu)
                  << " " << (gpu ? "bitwise" : "eligible") << '=' << exact << '\n';
        passed &= exact;
    }
    return passed;
}
}

int main(int argc, char** argv) {
    // Routing switches come from the environment, as the Rust CLI parses them.
    vf::precision::Scope routing(vf::precision::testing::context_from_env());
    if (argc != 3 || (std::string_view(argv[2]) != "--gpu" && std::string_view(argv[2]) != "--cpu")) {
        return 2;
    }
    const bool gpu = std::string_view(argv[2]) == "--gpu";
    mx::set_default_device(gpu ? mx::Device::gpu : mx::Device::cpu);
    if (gpu && !row_exact_qmv::enabled()) {
        return 2;
    }
    try {
        const auto manifest = load_manifest(argv[1]);
        bool passed = !manifest.empty();
        for (const auto& spec : manifest) {
            auto [tensors, metadata] = mx::load_safetensors(spec.shard, mx::Device::cpu);
            Weights w;
            w.pair_exact_four = true;
            w.overrides.emplace(spec.name, Quant{spec.group, spec.bits});
            for (const auto* suffix : {".weight", ".scales", ".biases"}) {
                auto name = spec.name + suffix;
                auto node = tensors.extract(name);
                if (node.empty()) {
                    throw std::runtime_error("incomplete affine projection");
                }
                w.tensors.insert(std::move(node));
            }
            passed &= compare(w, spec, gpu);
        }
        return passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
