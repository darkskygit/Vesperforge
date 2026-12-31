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
        source.weight = mapped + weight_offset;
        source.scales = mapped + scales_offset;
        source.biases = mapped + biases_offset;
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

    // Generalized Dense (BF16, F16 -> BF16) and Affine Q4 g64 (BF16, F16 scales -> BF16) 0-ULP parity.
    struct StreamCtx {
        const uint8_t* w;
        const uint8_t* s;
        const uint8_t* b;
        size_t w_row;
        size_t g_row;
    };
    auto stream_fn = [](const void* tables, const uint32_t* tokens, size_t count,
                        uint8_t* weight, uint8_t* scales, uint8_t* biases) -> bool {
        const auto& ctx = *static_cast<const StreamCtx*>(tables);
        for (size_t i = 0; i < count; ++i) {
            std::memcpy(weight + i * ctx.w_row, ctx.w + tokens[i] * ctx.w_row, ctx.w_row);
            if (ctx.g_row > 0) {
                std::memcpy(scales + i * ctx.g_row, ctx.s + tokens[i] * ctx.g_row, ctx.g_row);
                std::memcpy(biases + i * ctx.g_row, ctx.b + tokens[i] * ctx.g_row, ctx.g_row);
            }
        }
        return true;
    };
    std::mt19937 rng2(4242);
    const std::array<uint32_t, 5> sample_ids{0, 17, 66, 17, 3};
    const Array sample_arr(sample_ids.data(), {static_cast<int>(sample_ids.size())}, mx::uint32);
    constexpr int hidden = 256;
    for (bool f16 : {false, true}) {
        // Dense BF16 / F16
        std::vector<uint16_t> raw(vocabulary * hidden);
        for (auto& v : raw) v = f16 ? (0x3800 + rng2() % 512) : (0x3e00 + rng2() % 512);
        auto raw_arr = mx::view(Array(raw.begin(), {vocabulary, hidden}, mx::uint16),
                                f16 ? mx::float16 : mx::bfloat16);
        Weights resident, streamed;
        insert_tensor(resident, "emb.weight", raw_arr);
        StreamCtx ctx{reinterpret_cast<const uint8_t*>(raw.data()), nullptr, nullptr,
                      static_cast<size_t>(hidden) * 2, 0};
        streamed.streamed_embed.stream_tables = &ctx;
        streamed.streamed_embed.stream_lookup = stream_fn;
        streamed.streamed_embed.prefix = "emb";
        streamed.streamed_embed.vocab_size = vocabulary;
        streamed.streamed_embed.hidden_size = hidden;
        streamed.streamed_embed.bits = 0;
        streamed.streamed_embed.group_size = 0;
        streamed.streamed_embed.f16_data = f16;
        assert(glm_g6::same_bits(resident.embedding(sample_arr, "emb"),
                                 streamed.embedding(sample_arr, "emb")));
        assert(glm_g6::same_bits(resident.embedding(sample_arr, "emb"),
                                 streamed.embedding(std::span<const uint32_t>(sample_ids), "emb")));

        // Affine Q4 g64 with BF16 / F16 scales & biases
        constexpr int q4_cols = hidden * 4 / 32;
        constexpr int q4_groups = hidden / 64;
        std::vector<uint32_t> q4w(vocabulary * q4_cols);
        std::vector<uint16_t> q4s(vocabulary * q4_groups), q4b(vocabulary * q4_groups);
        for (auto& w : q4w) w = rng2();
        for (auto& s : q4s) s = f16 ? (0x3400 + rng2() % 512) : (0x3c00 + rng2() % 512);
        for (auto& b : q4b) b = f16 ? (0xb400 + rng2() % 512) : (0xbc00 + rng2() % 512);
        auto dtype = f16 ? mx::float16 : mx::bfloat16;
        Weights q4_res, q4_str;
        q4_res.defaults = {64, 4};
        insert_tensor(q4_res, "emb.weight", Array(q4w.begin(), {vocabulary, q4_cols}, mx::uint32));
        insert_tensor(q4_res, "emb.scales", mx::view(Array(q4s.begin(), {vocabulary, q4_groups}, mx::uint16), dtype));
        insert_tensor(q4_res, "emb.biases", mx::view(Array(q4b.begin(), {vocabulary, q4_groups}, mx::uint16), dtype));
        StreamCtx q4_ctx{reinterpret_cast<const uint8_t*>(q4w.data()),
                         reinterpret_cast<const uint8_t*>(q4s.data()),
                         reinterpret_cast<const uint8_t*>(q4b.data()),
                         static_cast<size_t>(q4_cols) * 4, static_cast<size_t>(q4_groups) * 2};
        q4_str.streamed_embed.stream_tables = &q4_ctx;
        q4_str.streamed_embed.stream_lookup = stream_fn;
        q4_str.streamed_embed.prefix = "emb";
        q4_str.streamed_embed.vocab_size = vocabulary;
        q4_str.streamed_embed.hidden_size = hidden;
        q4_str.streamed_embed.bits = 4;
        q4_str.streamed_embed.group_size = 64;
        q4_str.streamed_embed.f16_data = f16;
        assert(glm_g6::same_bits(q4_res.embedding(sample_arr, "emb"),
                                 q4_str.embedding(sample_arr, "emb")));
        assert(q4_str.embedding_vocab("emb") == vocabulary);
        assert(q4_str.has_streamed_embedding("emb"));
        assert(!q4_str.has("emb.weight"));
    }

    // Affine Q6 g32 (BF16 scales) and Q8 g128 (F16 scales -> BF16) 0-ULP parity.
    for (auto [bits, gs, f16] : std::array<std::tuple<int, int, bool>, 2>{{{6, 32, false}, {8, 128, true}}}) {
        const int cols = hidden * bits / 32;
        const int groups = hidden / gs;
        std::vector<uint32_t> qw(vocabulary * cols);
        std::vector<uint16_t> qs(vocabulary * groups), qb(vocabulary * groups);
        for (auto& w : qw) w = rng2();
        for (auto& s : qs) s = f16 ? (0x3400 + rng2() % 512) : (0x3c00 + rng2() % 512);
        for (auto& b : qb) b = f16 ? (0xb400 + rng2() % 512) : (0xbc00 + rng2() % 512);
        const auto dtype = f16 ? mx::float16 : mx::bfloat16;
        Weights res, str;
        res.defaults = {gs, bits};
        insert_tensor(res, "emb.weight", Array(qw.begin(), {vocabulary, cols}, mx::uint32));
        insert_tensor(res, "emb.scales", mx::view(Array(qs.begin(), {vocabulary, groups}, mx::uint16), dtype));
        insert_tensor(res, "emb.biases", mx::view(Array(qb.begin(), {vocabulary, groups}, mx::uint16), dtype));
        StreamCtx ctx{reinterpret_cast<const uint8_t*>(qw.data()),
                      reinterpret_cast<const uint8_t*>(qs.data()),
                      reinterpret_cast<const uint8_t*>(qb.data()),
                      static_cast<size_t>(cols) * 4, static_cast<size_t>(groups) * 2};
        str.streamed_embed.stream_tables = &ctx;
        str.streamed_embed.stream_lookup = stream_fn;
        str.streamed_embed.prefix = "emb";
        str.streamed_embed.vocab_size = vocabulary;
        str.streamed_embed.hidden_size = hidden;
        str.streamed_embed.bits = bits;
        str.streamed_embed.group_size = gs;
        str.streamed_embed.f16_data = f16;
        assert(glm_g6::same_bits(res.embedding(sample_arr, "emb"), str.embedding(sample_arr, "emb")));
    }

    {
        std::vector<uint8_t> bytes(vocabulary * 2);
        for (int id = 0; id < vocabulary; ++id) {
            bytes[2 * id] = id;
            bytes[2 * id + 1] = id + 1;
        }
        StreamCtx ctx{bytes.data(), nullptr, nullptr, 2, 0};
        glm_mmap_embed::Source raw;
        raw.stream_tables = &ctx;
        raw.stream_lookup = stream_fn;
        raw.vocab_size = vocabulary;
        raw.hidden_size = 2;
        raw.gguf_encoding = 42;
        raw.raw_row_bytes = 2;
        raw.raw_decode = [](const Array& rows, int count, int width, uint32_t encoding) {
            assert(count == 4 && width == 2 && encoding == 42);
            assert(rows.shape() == mx::Shape({count, width}));
            return mx::astype(rows, mx::bfloat16);
        };
        const auto result = glm_mmap_embed::lookup(raw, sample_ids, vocabulary);
        const std::array<uint8_t, 10> expected{0, 1, 17, 18, 66, 67, 17, 18, 3, 4};
        assert(glm_g6::same_bits(result,
            mx::astype(Array(expected.data(), {5, 2}, mx::uint8), mx::bfloat16)));
    }

    // Callback failure throws std::runtime_error.
    {
        auto fail_fn = [](const void*, const uint32_t*, size_t, uint8_t*, uint8_t*, uint8_t*) -> bool {
            return false;
        };
        int dummy = 0;
        glm_mmap_embed::Source fail_src;
        fail_src.stream_tables = &dummy;
        fail_src.stream_lookup = fail_fn;
        fail_src.vocab_size = vocabulary;
        fail_src.hidden_size = hidden;
        fail_src.bits = 0;
        bool threw = false;
        try {
            glm_mmap_embed::lookup(fail_src, sample_ids, vocabulary);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw && "failing stream_lookup callback must throw std::runtime_error");
    }
    std::cout << "mapped GLM embeddings match resident lookup bitwise\n";
}
