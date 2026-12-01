#include "glm_g6.hpp"
#include "glm_mmap_embed.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <array>
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <random>

namespace {
using namespace vf;
constexpr int vocabulary = 67;
constexpr int packed_width = 1024;
constexpr int groups = 64;

struct Fixture {
    Weights stock;
    const uint8_t* mapped;
    size_t length;
    glm_mmap_embed::Source source;

    Fixture() : mapped(nullptr), length(0) {
        std::mt19937 rng(9013);
        std::vector<uint32_t> packed(vocabulary * packed_width);
        std::vector<uint16_t> scales(vocabulary * groups), biases(vocabulary * groups);
        for (auto& word : packed) {
            word = rng();
        }
        for (auto& scale : scales) {
            scale = 0x3800 + rng() % 512;
        }
        for (auto& bias : biases) {
            bias = 0xbd00 + rng() % 512;
        }
        biases.front() = 0x8000;
        stock.defaults = {64, 8};
        stock.tensors.emplace("embed.weight", Array(packed.begin(), {vocabulary, packed_width}, mx::uint32));
        stock.tensors.emplace("embed.scales", mx::view(Array(scales.begin(), {vocabulary, groups}, mx::uint16),
                                                      mx::bfloat16));
        stock.tensors.emplace("embed.biases", mx::view(Array(biases.begin(), {vocabulary, groups}, mx::uint16),
                                                      mx::bfloat16));

        // The SafeTensors payload can have an unaligned file offset.
        std::vector<uint8_t> data{0x5a};
        const auto push = [&](const auto& bytes) {
            const auto* first = reinterpret_cast<const uint8_t*>(bytes.data());
            data.insert(data.end(), first, first + bytes.size() * sizeof(bytes.front()));
        };
        const auto weight_offset = data.size();
        push(packed);
        const auto scales_offset = data.size();
        push(scales);
        const auto biases_offset = data.size();
        push(biases);
        char path[] = "/tmp/vesperforge-glm-embed-XXXXXX";
        const int fd = mkstemp(path);
        if (fd < 0) {
            throw std::runtime_error("mkstemp failed");
        }
        unlink(path);
        const auto written = write(fd, data.data(), data.size());
        if (written != static_cast<ssize_t>(data.size())) {
            close(fd);
            throw std::runtime_error("could not write embedding fixture");
        }
        auto* view = mmap(nullptr, data.size(), PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (view == MAP_FAILED) {
            throw std::runtime_error("could not map embedding fixture");
        }
        mapped = static_cast<const uint8_t*>(view);
        length = data.size();
        source = {mapped + weight_offset, mapped + scales_offset, mapped + biases_offset};
    }

    ~Fixture() { munmap(const_cast<uint8_t*>(mapped), length); }

    void check(std::span<const uint32_t> ids) const {
        const auto input = Array(ids.data(), {static_cast<int>(ids.size())}, mx::uint32);
        const auto expected = stock.embedding(input, "embed");
        const auto actual = glm_mmap_embed::lookup(source, ids, vocabulary);
        assert(actual.dtype() == mx::bfloat16 && glm_g6::same_bits(expected, actual));
    }
};
}  // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    const Fixture fixture;
    fixture.check(std::array<uint32_t, 1>{0});
    fixture.check(std::array<uint32_t, 1>{vocabulary - 1});
    fixture.check(std::array<uint32_t, 4>{vocabulary - 1, 0, vocabulary - 1, 1});
    fixture.check(std::array<uint32_t, 4>{3, 3, 3, 3});
    std::vector<uint32_t> prefill(1024);
    for (size_t i = 0; i < prefill.size(); ++i) {
        prefill[i] = (i * 37 + 11) % vocabulary;
    }
    fixture.check(prefill);
    try {
        glm_mmap_embed::lookup(fixture.source, std::array<uint32_t, 1>{vocabulary}, vocabulary);
        assert(false && "out of bounds token succeeded");
    } catch (const std::out_of_range&) {}
    std::cout << "mapped GLM embeddings match resident lookup bitwise\n";
}
