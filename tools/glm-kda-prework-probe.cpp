#include "../native/glm_kda_prefill.hpp"

#include <cstdint>
#include <iostream>
#include <vector>

namespace {
namespace mx = mlx::core;
using vf::Array;
using namespace vf::glm_kda_prefill;

Array values(const mx::Shape& shape, int offset, float scale) {
    size_t size = 1;
    for (const auto dim : shape) {
        size *= dim;
    }
    std::vector<float> data(size);
    for (size_t i=0; i<size; ++i) {
        const int raw = static_cast<int>((i * 29 + i / 17 + offset) % 263) - 131;
        data[i] = scale * static_cast<float>(raw);
    }
    return mx::astype(Array(data.data(),shape,mx::float32),mx::bfloat16);
}

bool check(int rows, int offset) {
    auto input = values({rows,channels},offset,1.f/128.f);
    auto history = values({3,channels},offset+37,1.f/128.f);
    auto weight = values({channels,4,1},offset+83,1.f/256.f);
    auto window = mx::concatenate({history,input},0);
    auto expected = stock(window,weight,rows);
    auto actual = prepare(input,history,weight);
    mx::eval(expected);
    mx::eval(actual);
    int mismatches[3]{};
    for (size_t i=0; i<3; ++i) {
        auto same = mx::equal(mx::view(expected[i],mx::uint16),mx::view(actual[i],mx::uint16));
        mismatches[i] = mx::sum(mx::astype(mx::logical_not(same),mx::int32)).item<int>();
    }
    std::cout << "{\"rows\":" << rows << ",\"elements_per_output\":" << rows*heads*dim
              << ",\"bit_differences\":[" << mismatches[0] << ","
              << mismatches[1] << "," << mismatches[2] << "]}\n";
    return mismatches[0]==0 && mismatches[1]==0 && mismatches[2]==0;
}
}

int main() {
    mx::set_default_device(mx::Device::gpu);
    const bool seam = check(64,0);
    const bool partial = check(261,11);
    const bool full = check(1024,23);
    return seam && partial && full ? 0 : 1;
}
