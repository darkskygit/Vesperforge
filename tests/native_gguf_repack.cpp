// clang++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" tests/native_gguf_repack.cpp -L"$MLX_ROOT/lib" -lmlx -o target/native_gguf_repack
#include "gguf_repack.hpp"
#include "flash_prefill_seg.hpp"
#include "glm_batch_mtp.hpp"
#include "ple.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>

#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

namespace mx = mlx::core;
namespace gguf = vf::gguf;
using gguf::Array;
using gguf::Encoding;

void require(bool ok, const std::string& label) {
    if (!ok) throw std::runtime_error(label);
    std::printf("PASS %s\n", label.c_str());
}

bool same(const Array& a, const Array& b) {
    return a.shape() == b.shape() && a.dtype() == b.dtype() &&
        mx::array_equal(mx::view(a, a.itemsize() == 2 ? mx::uint16 : mx::uint32),
                        mx::view(b, b.itemsize() == 2 ? mx::uint16 : mx::uint32)).item<bool>();
}

gguf::Packed load(const std::vector<uint8_t>& bytes, mx::Shape input, Encoding type,
                  bool head = false, gguf::Transform transform = {}, mx::Shape output = {}) {
    std::unique_ptr<FILE, decltype(&std::fclose)> file(std::tmpfile(), std::fclose);
    if (!file || std::fwrite(bytes.data(), 1, bytes.size(), file.get()) != bytes.size() ||
        std::fflush(file.get()) != 0) {
        throw std::runtime_error("could not write synthetic GGUF tensor");
    }
    if (output.empty()) output = input;
    return gguf::repack(fileno(file.get()), 0, input, output, type, head, transform);
}

void embedding_stream_rows() {
    constexpr int rows = 7, width = 512;
    constexpr auto encodings = std::array{
        Encoding::bf16, Encoding::f16, Encoding::iq4_nl, Encoding::q4_0, Encoding::q4_1,
        Encoding::q5_0, Encoding::q5_1, Encoding::q8_0, Encoding::q4_k, Encoding::q5_k, Encoding::q6_k,
    };
    struct RawTable {
        std::vector<uint8_t> bytes;
        size_t row_bytes;
    };
    for (const auto encoding : encodings) {
        const auto format = gguf::layout(encoding);
        const size_t row_bytes = width / format.columns * format.bytes;
        RawTable table{std::vector<uint8_t>(rows * row_bytes), row_bytes};
        for (size_t i = 0; i < table.bytes.size() / format.bytes; ++i) {
            auto* block = table.bytes.data() + i * format.bytes;
            for (int j = 0; j < format.bytes; ++j) {
                block[j] = static_cast<uint8_t>(i * 17 + j * 13 + i / 7);
            }
            const auto half = [&](int offset, uint16_t base) {
                const uint16_t bits = base + i % 127;
                block[offset] = static_cast<uint8_t>(bits);
                block[offset + 1] = static_cast<uint8_t>(bits >> 8);
            };
            switch (encoding) {
            case Encoding::bf16: half(0, 0x3c00); break;
            case Encoding::f16: half(0, 0x2800); break;
            case Encoding::q6_k: half(208, 0x2800); break;
            case Encoding::q4_1: case Encoding::q5_1: case Encoding::q4_k: case Encoding::q5_k:
                half(2, 0x2800);
                [[fallthrough]];
            default: half(0, 0x2c00); break;
            }
        }

        vf::Weights resident;
        gguf::insert(resident, "embedding.weight", load(table.bytes, {rows, width}, encoding));
        vf::glm_mmap_embed::Source stream;
        stream.stream_tables = &table;
        stream.stream_lookup = [](const void* context, const uint32_t* ids, size_t count,
                                  uint8_t* out, uint8_t* scales, uint8_t* biases) {
            if (scales || biases) return false;
            const auto& raw = *static_cast<const RawTable*>(context);
            for (size_t i = 0; i < count; ++i) {
                std::memcpy(out + i * raw.row_bytes, raw.bytes.data() + ids[i] * raw.row_bytes, raw.row_bytes);
            }
            return true;
        };
        stream.vocab_size = rows;
        stream.hidden_size = width;
        stream.gguf_encoding = static_cast<uint32_t>(encoding);
        stream.raw_row_bytes = static_cast<int>(row_bytes);
        stream.raw_decode = &gguf::decode_embedding_rows;
        const std::array<uint32_t, 1> first{0}, last{rows - 1};
        const std::array<uint32_t, 5> repeated{rows - 1, 1, 0, rows - 1, 3};
        for (const std::span<const uint32_t> ids : {
                std::span<const uint32_t>(first), std::span<const uint32_t>(last),
                std::span<const uint32_t>(repeated)}) {
            require(same(resident.embedding(ids, "embedding"), vf::glm_mmap_embed::lookup(stream, ids, rows)),
                    "streamed GGUF embedding rows at 0 ULP, encoding " +
                    std::to_string(static_cast<uint32_t>(encoding)) + ", first row " +
                    std::to_string(ids.front()) + ", count " + std::to_string(ids.size()));
        }
    }
}

unsigned code(const Array& packed, size_t index, unsigned bits) {
    const auto* words = packed.data<uint32_t>();
    const auto offset = index * bits;
    const auto shift = offset % 32;
    uint32_t value = words[offset / 32] >> shift;
    if (shift + bits > 32) value |= words[offset / 32 + 1] << (32 - shift);
    return value & ((1u << bits) - 1);
}

void mxfp4_blocks() {
    constexpr std::array<uint8_t, 6> scales{0, 1, 2, 126, 127, 130};
    constexpr std::array<float, 8> magnitudes{0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    std::vector<uint8_t> blocks;
    std::vector<float> expected;
    std::vector<unsigned> nibbles;
    for (uint8_t scale : scales) {
        blocks.push_back(scale);
        for (unsigned j = 0; j < 16; ++j) {
            const unsigned high = (j * 7 + scale + 3) % 16;
            blocks.push_back(uint8_t(j | (high << 4)));
        }
        for (unsigned j = 0; j < 32; ++j) {
            const auto byte = blocks[blocks.size() - 16 + j % 16];
            const unsigned nibble = j < 16 ? byte & 15 : byte >> 4;
            const float value = std::ldexp(magnitudes[nibble & 7], int(scale) - 127);
            nibbles.push_back(nibble);
            expected.push_back(nibble & 8 ? -value : value);
        }
    }
    auto packed = load(blocks, {2, 96}, Encoding::mxfp4);
    require(packed.mode == vf::QuantMode::mxfp4 && packed.weight.dtype() == mx::uint32 &&
            packed.scales && packed.scales->dtype() == mx::uint8 && !packed.biases,
            "MXFP4 uses packed U32 weights and U8 scales");
    require(std::equal(scales.begin(), scales.end(), packed.scales->data<uint8_t>()),
            "MXFP4 keeps E8M0 bytes through unaligned source blocks");
    for (size_t j = 0; j < nibbles.size(); ++j) {
        if (code(packed.weight, j, 4) != nibbles[j]) throw std::runtime_error("MXFP4 nibble order");
    }
    const auto cpu = mx::dequantize(packed.weight, *packed.scales, std::nullopt, 32, 4,
                                    "mxfp4", std::nullopt, mx::float32, mx::Device::cpu);
    require(same(cpu, Array(expected.data(), {2, 96})), "MLX CPU MXFP4 dequantize at 0 ULP");
    // Metal flushes FP32 subnormals. Its normal-range result must still match bitwise.
    const auto gpu = mx::dequantize(packed.weight, *packed.scales, std::nullopt, 32, 4,
                                   "mxfp4", std::nullopt, mx::float32, mx::Device::gpu);
    require(same(mx::slice(gpu, {1, 0}, {2, 96}), Array(expected.data() + 96, {1, 96})),
            "MLX GPU MXFP4 normal-range dequantize at 0 ULP");
    vf::Weights weights;
    gguf::insert(weights, "embedding.weight", std::move(packed));
    gguf::tie_output(weights, "head", "embedding");
    require(weights.mode("head") == vf::QuantMode::mxfp4 && !weights.biases("head"),
            "MXFP4 tied output inherits packed quantization");
    // A GGUF selector can store its single row as a rank-one tensor.
    auto selector = load(blocks, {96}, Encoding::mxfp4, false, {}, {1, 96});
    require(selector.weight.shape() == mx::Shape{1, 12}, "MXFP4 selector gets a matrix shape");
    gguf::insert(weights, "selector.weight", std::move(selector));
    gguf::tie_output(weights, "copy", "selector");
    gguf::combine(weights, "joined", "selector", "copy", false);
    require(weights.mode("joined") == vf::QuantMode::mxfp4 &&
            weights.get("joined.weight").shape() == mx::Shape{2, 12}, "joined MXFP4 stays packed");

    const auto cache = std::filesystem::temp_directory_path() /
        ("vf-gguf-mxfp4-" + std::to_string(getpid()) + ".safetensors");
    gguf::cache_weights(weights, cache.c_str(), false);
    vf::Weights restored;
    gguf::cache_weights(restored, cache.c_str(), true);
    std::filesystem::remove(cache);
    require(restored.mode("embedding") == vf::QuantMode::mxfp4 &&
            same(restored.get("embedding.weight"), weights.get("embedding.weight")) &&
            mx::array_equal(restored.get("embedding.scales"),
                            weights.get("embedding.scales")).item<bool>(),
            "MXFP4 cache restores packed bytes and quantization mode");

    bool rejected = false;
    try {
        (void)load(blocks, {2, 95}, Encoding::mxfp4);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "MXFP4 rejects partial column blocks");
}

void mxfp4_glm_nextn_alias() {
    namespace glm = vf::glm53;
    const auto cpu = mx::Device::cpu;
    mx::set_default_device(cpu);
    vf::Weights weights;
    const std::string alias = "model.layers.45.";
    for (const auto* norm : {"enorm.weight", "hnorm.weight", "input_layernorm.weight",
                             "post_attention_layernorm.weight", "shared_head.norm.weight"}) {
        weights.tensors.emplace(alias + norm, mx::ones({glm::hidden}, mx::bfloat16));
    }
    weights.tensors.emplace(alias + "eh_proj.weight", mx::zeros({glm::hidden, 2 * glm::hidden}));
    // The expert banks are already stacked. This test only materializes the MLA projections.
    for (const auto* proj : {"gate_proj", "up_proj", "down_proj"}) {
        weights.tensors.emplace(alias + "mlp.switch_mlp." + proj + ".weight",
                                mx::zeros({glm::routed, 1, 1}));
    }
    const auto kv = alias + "self_attn.kv_b_proj";
    constexpr int outputs = glm::heads * 2 * glm::q_dim;
    auto weights_packed = mx::full({outputs, glm::rank / 8}, Array(0x22222222u));
    auto scales = mx::full({outputs, glm::rank / 32}, Array(uint8_t(127), mx::uint8));
    gguf::insert(weights, kv + ".weight",
                 {weights_packed, scales, {}, 32, 4, false, vf::QuantMode::mxfp4});

    vf::glm_mtp::Parameters params;
    vf::glm_mtp::prepare(weights, params);
    const auto canonical = vf::glm_mtp::attention + "kv_b_proj";
    require(weights.mode(canonical) == vf::QuantMode::mxfp4 &&
            !weights.modes.contains(kv), "GLM NextN alias preserves MXFP4 mode");
    const auto expected = mx::ones({glm::heads, glm::q_dim, glm::rank}, mx::bfloat16);
    require(same(*params.absorb_key, expected) && same(*params.absorb_value, expected),
            "GLM NextN MLA dequantizes MXFP4 without affine biases");
    mx::set_default_device(mx::Device::gpu);
}

void linear_blocks() {
    for (auto type : {Encoding::q4_0, Encoding::q4_1, Encoding::q5_0, Encoding::q5_1, Encoding::q8_0}) {
        const auto format = gguf::layout(type);
        std::vector<uint8_t> bytes(format.bytes, 0);
        bytes[1] = 0x38;  // 0.5
        const bool offset = type == Encoding::q4_1 || type == Encoding::q5_1;
        const int high = offset ? 4 : 2;
        const int low = high + (format.bits == 5 ? 4 : 0);
        if (offset) bytes[3] = 0xbc;  // -1
        std::array<unsigned, 32> expected{};
        for (unsigned i = 0; i < expected.size(); ++i) {
            const auto q = (i * 53 + (i / 8) * 7) & ((1u << format.bits) - 1);
            expected[i] = q;
            if (format.bits == 8) bytes[2 + i] = q ^ 128;
            else {
                bytes[low + i % 16] |= (q & 15) << (4 * (i / 16));
                if (format.bits == 5) bytes[high + i / 8] |= (q >> 4) << (i % 8);
            }
        }
        const auto model = load(bytes, {1, 32}, type);
        bool ok = model.group == 32 && model.bits == format.bits &&
            model.scales->data<mx::bfloat16_t>()[0] == mx::bfloat16_t(0.5f) &&
            model.biases->data<mx::bfloat16_t>()[0] == mx::bfloat16_t(offset ? -1.f : -0.5f * (1 << (format.bits - 1)));
        for (size_t i = 0; i < expected.size(); ++i) ok &= code(model.weight, i, format.bits) == expected[i];
        require(ok, "linear GGUF grid type " + std::to_string(int(type)));
    }
}

void superblocks() {
    constexpr int rows = 4;
    for (auto type : {Encoding::q4_k, Encoding::q5_k}) {
        const auto format = gguf::layout(type);
        std::vector<uint8_t> raw(rows * format.bytes, 0);
        std::vector<unsigned> codes;
        std::vector<mx::bfloat16_t> s, b;
        constexpr std::array scales{4u, 27u, 38u, 59u, 51u, 28u, 43u, 19u};
        constexpr std::array mins{55u, 13u, 62u, 16u, 18u, 47u, 24u, 61u};
        for (int row = 0; row < rows; ++row) {
            auto* super = raw.data() + row * format.bytes;
            super[0] = 0x55;
            super[1] = 0x35; // 0.333251953125
            super[2] = 0x66;
            super[3] = 0x2e; // 0.0999755859375
            for (unsigned group = 0; group < 8; ++group) {
                const unsigned scale = scales[(group + row) % 8], min = mins[(group + row) % 8];
                s.emplace_back(0.333251953125f * scale);
                b.emplace_back(-0.0999755859375f * min);
                if (group < 4) {
                    super[4 + group] |= scale;
                    super[8 + group] |= min;
                } else {
                    super[group] |= (scale >> 4) << 6;
                    super[group + 4] |= (min >> 4) << 6;
                    super[8 + group] = (scale & 15) | ((min & 15) << 4);
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    const auto q = (lane * 13 + group * 7 + row) & ((1u << format.bits) - 1);
                    codes.push_back(q);
                    const int low = format.bits == 4 ? 16 : 48;
                    super[low + (group / 2) * 32 + lane] |= (q & 15) << (4 * (group % 2));
                    if (format.bits == 5) super[16 + lane] |= (q >> 4) << group;
                }
            }
        }
        auto packed = load(raw, {rows, 256}, type);
        bool ok = same(*packed.scales, Array(s.data(), {rows, 8}, mx::bfloat16)) &&
            same(*packed.biases, Array(b.data(), {rows, 8}, mx::bfloat16));
        for (size_t i = 0; i < codes.size(); ++i) ok &= code(packed.weight, i, format.bits) == codes[i];
        require(ok, "K-quant integer grid and rounded affine type " + std::to_string(int(type)));
    }

    std::vector<uint8_t> raw(rows * 210, 0);
    std::vector<float> expected;
    for (int row = 0; row < rows; ++row) {
        auto* super = raw.data() + row * 210;
        super[209] = 0x30;  // 0.125
        for (int group = 0; group < 16; ++group) super[192 + group] = uint8_t(group - 8);
        for (unsigned i = 0; i < 256; ++i) {
            const unsigned q = (i * 53 + i / 32 + row) & 63;
            const unsigned quarter = (i % 128) / 32, lane = i % 32;
            super[(i / 128) * 64 + (quarter % 2) * 32 + lane] |= (q & 15) << (4 * (quarter / 2));
            super[128 + (i / 128) * 32 + lane] |= (q >> 4) << (2 * quarter);
            expected.push_back((int(q) - 32) * (int(i / 16) - 8) * 0.125f);
        }
    }
    const auto dense = mx::astype(Array(expected.data(), {rows, 256}, mx::float32), mx::bfloat16);
    for (bool head : {false, true}) {
        const auto model = load(raw, {rows, 256}, Encoding::q6_k, head);
        const auto stock = mx::quantize(dense, head ? 32 : 64, head ? 6 : 8);
        require(same(model.weight, stock[0]) && same(*model.scales, stock[1]) &&
            same(*model.biases, stock[2]), head ? "Q6_K to Q6_g32" : "Q6_K to Q8_g64");
    }
}

void row_layouts() {
    const std::array<float, 8> source{1, 3, 5, 7, 9, 11, 13, 15};
    const auto* bytes = reinterpret_cast<const uint8_t*>(source.data());
    const std::vector<uint8_t> raw(bytes, bytes + sizeof(source));
    const auto result = load(raw, {8}, Encoding::f32, false, {.flags = 1, .rotary = 4, .head_stride = 8});
    const auto want = Array({0.f, 4.f, 2.f, 6.f, 8.f, 10.f, 12.f, 14.f}, {8}, mx::bfloat16);
    require(same(result.weight, want), "centered RMSNorm and partial interleaved rotary gather");
    const std::vector<uint8_t> encoded_f16{0x00, 0x3c, 0x00, 0x40};
    const std::vector<uint8_t> encoded_bf16{0x80, 0x3f, 0x00, 0x40};
    const auto floats = Array({1.f, 2.f}, {2}, mx::bfloat16);
    require(same(load(encoded_f16, {2}, Encoding::f16).weight, floats) &&
        same(load(encoded_bf16, {2}, Encoding::bf16).weight, floats), "F16 and BF16");
    auto matrix = load(raw, {4, 2}, Encoding::f32, false, {.gdn_keys = 2, .gdn_values_per_key = 2,
                       .gdn_head_width = 1});
    require(same(matrix.weight, Array({1.f, 3.f, 9.f, 11.f, 5.f, 7.f, 13.f, 15.f}, {4, 2}, mx::bfloat16)),
            "GDN inverse head order");
    const std::vector<uint8_t> experts = [&] {
        std::vector<uint8_t> data(33 * 2 * 18, 0);
        for (size_t i = 0; i < 33 * 2; ++i) {
            data[i * 18 + 1] = 0x38;
            data[i * 18 + 2] = i % 16;
        }
        return data;
    }();
    const auto part = load(experts, {33, 2, 32}, Encoding::q4_0, false, {.first_row = 1}, {33, 1, 32});
    bool ok = true;
    for (size_t i = 0; i < 33; ++i) ok &= code(part.weight, 32 * i, 4) == (i * 2 + 1) % 16;
    require(ok, "multi-chunk expert slice keeps each expert's row order");
}

void iq4_nl_lookup() {
    // 256 rows x 128 cols (4 blocks/row, 72 bytes/row), sliced into 128 PLE shards of 2 rows each.
    constexpr int total_rows = 256;
    constexpr int cols = 128;
    constexpr int blocks_per_row = cols / 32;
    constexpr int row_bytes = blocks_per_row * 18;
    std::vector<uint8_t> raw(total_rows * row_bytes, 0);
    std::vector<mx::bfloat16_t> expected(total_rows * cols);
    constexpr std::array<uint16_t, 6> scales_f16{
        0x3c00, // 1.0
        0xb800, // -0.5
        0x2e66, // ~0.1
        0x0001, // smallest subnormal
        0x0000, // +0.0
        0x3555, // ~0.33325
    };
    for (int r = 0; r < total_rows; ++r) {
        for (int b = 0; b < blocks_per_row; ++b) {
            uint8_t* dst = raw.data() + size_t(r) * row_bytes + size_t(b) * 18;
            const uint16_t bits = scales_f16[(r * 5 + b) % scales_f16.size()];
            dst[0] = uint8_t(bits & 0xff);
            dst[1] = uint8_t(bits >> 8);
            mx::float16_t half_d;
            std::memcpy(&half_d, &bits, 2);
            const float d = static_cast<float>(half_d);
            for (int j = 0; j < 16; ++j) {
                const uint8_t lo = uint8_t((r + b * 3 + j) & 15);
                const uint8_t hi = uint8_t((r * 7 + b + j * 5 + 3) & 15);
                dst[2 + j] = uint8_t(lo | (hi << 4));
                expected[size_t(r) * cols + size_t(b) * 32 + j] =
                    mx::bfloat16_t(d * float(vf::iq4_nl::kvalues[lo]));
                expected[size_t(r) * cols + size_t(b) * 32 + j + 16] =
                    mx::bfloat16_t(d * float(vf::iq4_nl::kvalues[hi]));
            }
        }
    }

    // 1. Direct token_embd GPU lookup vs reference BF16 (0-ULP bit exact)
    vf::Weights weights;
    auto full = load(raw, {total_rows, cols}, Encoding::iq4_nl);
    require(full.iq4_nl && full.weight.dtype() == mx::uint8 &&
            full.weight.shape() == mx::Shape{total_rows, row_bytes},
            "IQ4_NL repack keeps raw 18-byte blocks verbatim");
    gguf::insert(weights, "token_embd.weight", std::move(full));
    const auto ids = Array({0, 17, 129, 255, 42}, {5}, mx::int32);
    const auto gpu_rows = weights.embedding(ids, "token_embd");
    const auto ref_table = Array(expected.data(), {total_rows, cols}, mx::bfloat16);
    require(same(gpu_rows, mx::take(ref_table, ids, 0)),
            "IQ4_NL Metal embedding lookup matches exact LUT 0-ULP");

    // 2. Tied lm_head and GEMM projections reject IQ4_NL cleanly
    bool tied_rejected = false;
    try {
        gguf::tie_output(weights, "lm_head", "token_embd");
    } catch (const std::runtime_error&) {
        tied_rejected = true;
    }
    require(tied_rejected, "IQ4_NL tied output head rejected");
    bool linear_rejected = false;
    try {
        (void)weights.linear(mx::zeros({1, cols}, mx::bfloat16), "token_embd");
    } catch (const std::runtime_error&) {
        linear_rejected = true;
    }
    require(linear_rejected, "IQ4_NL linear GEMM rejected");

    // 3. 128-shard PLE host_packed_rows (CPU) vs prefill GPU path (0-ULP parity)
    for (int s = 0; s < vf::ple_detail::shards; ++s) {
        auto shard = load(raw, {total_rows, cols}, Encoding::iq4_nl, false,
                          {.first_row = s * 2}, {2, cols});
        gguf::insert(weights, "ple.shards." + std::to_string(s) + ".weight", std::move(shard));
    }
    vf::ple_detail::HashTables tables{};
    tables.multipliers = {1315423911LL, 2654435761LL, 97531LL};
    for (int h = 0; h < vf::ple_detail::heads; ++h) {
        tables.sizes[h] = 16;
        tables.offsets[h] = h * 16;
    }
    tables.shard_rows = 2;
    std::array<uint32_t, 2> h_gpu{0, 0}, h_cpu{0, 0};
    const std::array<uint32_t, 2> tok_pair{11, 29};
    const auto gpu_ple = vf::ple_detail::embeddings(weights, "ple.shards.", tok_pair, 0, tables,
                                                    h_gpu, false, nullptr);
    std::optional<vf::ple_detail::HostShardCache> slot;
    const auto cpu_ple = vf::ple_detail::host_packed_rows(weights, "ple.shards.", tok_pair, 0,
                                                          tables, h_cpu, slot);
    require(cpu_ple.has_value() && h_gpu == h_cpu && same(*cpu_ple, gpu_ple),
            "IQ4_NL PLE host CPU decode matches GPU prefill 0-ULP");

    // 4. --quant-cache round-trip preserves IQ4_NL metadata and 0-ULP lookup
    const auto cache_path = std::filesystem::temp_directory_path() /
        ("vesperforge-iq4nl-cache-" + std::to_string(getpid()) + ".safetensors");
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() { std::filesystem::remove(p); }
    } guard{cache_path};
    gguf::cache_weights(weights, cache_path.c_str(), false);
    vf::Weights reloaded;
    gguf::cache_weights(reloaded, cache_path.c_str(), true);
    require(reloaded.is_iq4_nl("token_embd") &&
            reloaded.is_iq4_nl("ple.shards.0") &&
            reloaded.is_iq4_nl("ple.shards.127") &&
            same(reloaded.embedding(ids, "token_embd"), gpu_rows),
            "IQ4_NL quant-cache round-trip preserves metadata and 0-ULP values");

    // 5. Exhaustive non-NaN fp16 scales (63,490 values) x 16 LUT entries x lo/hi nibble planes (2,031,680 elements)
    std::vector<uint8_t> exhaustive_raw;
    std::vector<mx::bfloat16_t> exhaustive_cpu;
    int valid_halves = 0;
    for (int h = 0; h < 65536; ++h) {
        if ((h & 0x7c00) == 0x7c00 && (h & 0x03ff) != 0) continue; // NaN payload is implementation-defined in MSL
        const size_t base = exhaustive_raw.size();
        exhaustive_raw.resize(base + 18);
        uint8_t* blk = exhaustive_raw.data() + base;
        blk[0] = uint8_t(h & 0xff);
        blk[1] = uint8_t(h >> 8);
        for (int j = 0; j < 16; ++j) {
            // Cover both lo nibble = j and hi nibble = (15 - j) for every fp16 scale.
            blk[2 + j] = uint8_t(j | ((15 - j) << 4));
        }
        const size_t out_base = exhaustive_cpu.size();
        exhaustive_cpu.resize(out_base + 32);
        vf::iq4_nl::dequantize_row_cpu(blk, 32, exhaustive_cpu.data() + out_base);
        ++valid_halves;
    }
    const auto gpu_all = vf::iq4_nl::dequantize_rows(
        Array(exhaustive_raw.data(), {valid_halves, 18}, mx::uint8));
    const auto cpu_all = Array(exhaustive_cpu.data(), {valid_halves, 32}, mx::bfloat16);
    require(same(gpu_all, cpu_all),
            "IQ4_NL exhaustive 2,031,680-element GPU vs CPU bit-exact parity (all 63,490 non-NaN fp16 scales)");
}

vf::glm_decode_moe::Projection packed(mx::Shape shape, int k, int bits, int group, int seed) {
    shape.push_back(k * bits / 32);
    auto words = mx::random::bits(shape, 4, mx::random::key(seed));
    shape.back() = k / group;
    auto scales = mx::astype(mx::random::uniform(Array(0.003f), Array(0.005f), shape, mx::float32,
        mx::random::key(seed + 1)), mx::bfloat16);
    auto biases = mx::astype(mx::multiply(mx::astype(scales, mx::float32), Array(-0.5f * (1 << bits))),
        mx::bfloat16);
    mx::eval(words, scales, biases);
    return {words, scales, biases};
}

Array inputs(mx::Shape shape, int seed) {
    return mx::astype(mx::random::normal(shape, mx::float32, 0.f, 0.17f, mx::random::key(seed)), mx::bfloat16);
}

void decode_moe() {
    namespace moe = vf::glm_decode_moe;
    constexpr int n = moe::width, k = moe::intermediate;
    const moe::Plan plan{
        packed({8, k}, n, 4, 32, 1), packed({8, k}, n, 4, 32, 3),
        packed({8, n}, k, 4, 32, 5), packed({k}, n, 8, 32, 7),
        packed({k}, n, 8, 32, 9), packed({n}, k, 8, 32, 11), 32, 32};
    for (int rows : {1, 2, 4}) {
        const auto x = inputs({rows, n}, rows + 47);
        const auto ids = mx::broadcast_to(mx::arange(8, mx::uint32), {rows, 8});
        const auto scores = mx::full({rows, 8}, Array(0.125f));
        auto routed = [&](const Array& signal, const moe::Projection& p) {
            return mx::gather_qmm(signal, p.packed, p.scales, p.biases, std::nullopt, ids,
                                  true, 32, 4);
        };
        auto shared = [&](const Array& signal, const moe::Projection& p) {
            std::vector<Array> single;
            for (int row = 0; row < signal.shape(0); ++row) {
                const auto lane = mx::slice(signal, {row, 0}, {row + 1, signal.shape(1)});
                single.push_back(mx::quantized_matmul(lane, p.packed, p.scales, p.biases, true, 32, 8));
            }
            return mx::concatenate(single, 0);
        };
        const auto x4 = mx::expand_dims(x, std::vector<int>{1, 2});
        const auto gated = vf::glm_prefill_moe::clamped_swiglu(routed(x4, plan.gate), routed(x4, plan.up));
        const auto one_shared = vf::glm_prefill_moe::clamped_swiglu(shared(x, plan.shared_gate), shared(x, plan.shared_up));
        const auto stock_acts = mx::concatenate({mx::squeeze(gated, -2), mx::expand_dims(one_shared, 1)}, 1);
        const auto acts = moe::activate(plan, x, ids);
        require(same(mx::reshape(acts, {rows, 9, k}), stock_acts), "GLM MoE G32 activation W=" + std::to_string(rows));
        const auto down = mx::reshape(routed(gated, plan.down), {rows, 8, n});
        const auto reduced = mx::astype(mx::sum(mx::astype(down, mx::float32) * mx::expand_dims(scores, -1), 1), mx::bfloat16);
        require(same(moe::combine(plan, acts, ids, scores), reduced + shared(one_shared, plan.shared_down)),
                "GLM MoE G32 output W=" + std::to_string(rows));
    }
}

void kda_projection() {
    namespace kda = vf::glm_kda_decode;
    const auto q = packed({kda::width}, kda::hidden, 4, 32, 101);
    const auto k = packed({kda::width}, kda::hidden, 8, 32, 103);
    const auto v = packed({kda::width}, kda::hidden, 4, 64, 105);
    const auto fa = packed({kda::dim}, kda::hidden, 4, 32, 107);
    const auto ga = packed({kda::dim}, kda::hidden, 8, 32, 109);
    const auto beta = packed({kda::heads}, kda::hidden, 6, 32, 111);
    const std::array<kda::Projection, 6> weights{{
        {q.packed, q.scales, q.biases, {32, 4}}, {k.packed, k.scales, k.biases, {32, 8}},
        {v.packed, v.scales, v.biases, {64, 4}}, {fa.packed, fa.scales, fa.biases, {32, 4}},
        {ga.packed, ga.scales, ga.biases, {32, 8}}, {beta.packed, beta.scales, beta.biases, {32, 6}}}};
    for (int rows : {1, 2, 4, 6, 8}) {
        const auto x = inputs({rows, kda::hidden}, 123 + rows);
        const auto fused = vf::glm_mtp::detail::batch_kda_project(x, weights);
        auto stock = [&](size_t i) {
            const auto& p = weights[i];
            std::vector<Array> single;
            for (int row = 0; row < rows; ++row) {
                const auto lane = mx::slice(x, {row, 0}, {row + 1, kda::hidden});
                single.push_back(mx::quantized_matmul(lane, p.weight, p.scales,
                    p.biases, true, p.quant.group_size, p.quant.bits));
            }
            return mx::concatenate(single, 0);
        };
        require(same(fused.combined, mx::concatenate({stock(0), stock(1), stock(2)}, 1)) &&
            same(fused.fa, stock(3)) && same(fused.ga, stock(4)) && same(fused.beta, stock(5)),
            "GLM KDA G32 projections rows=" + std::to_string(rows));
        if (rows <= 4) {
            const auto ref = stock(0);
            const auto actual = vf::row_exact_qmv::project(x, q.packed, q.scales, q.biases, 32, 4);
            if (rows >= 2) require(actual && same(*actual, ref), "row-exact G32 W=" + std::to_string(rows));
        }
    }
}

void kda_temporal_pair() {
    namespace kda = vf::glm_kda_decode;
    const auto f = packed({kda::width}, kda::dim, 8, 32, 150);
    const auto g = packed({kda::width}, kda::dim, 8, 32, 151);
    const auto signal = inputs({4, kda::channels}, 152);
    const auto fa = inputs({4, kda::dim}, 153);
    const auto ga = inputs({4, kda::dim}, 154);
    const auto beta = inputs({4, kda::heads}, 155);
    const auto conv_weight = inputs({kda::channels, 4, 1}, 156);
    const auto norm = inputs({kda::dim}, 157);
    const auto a_log = mx::zeros({kda::heads}, mx::float32);
    const auto dt_bias = mx::zeros({kda::width}, mx::float32);
    const auto conv = inputs({3, kda::channels}, 158);
    const auto state = mx::zeros({kda::heads, kda::dim, kda::dim}, mx::float32);
    std::vector<Array> mixed, conv_first, conv_last, state_first, state_last;
    auto row = [](const Array& x, int i) { return mx::slice(x, {i, 0}, {i + 1, x.shape(1)}); };
    for (int lane = 0; lane < 2; ++lane) {
        auto history = conv;
        auto recurrent = state;
        for (int token = 0; token < 2; ++token) {
            const int i = 2 * lane + token;
            const auto forget = mx::quantized_matmul(row(fa, i), f.packed, f.scales, f.biases, true, 32, 8);
            const auto gate = mx::quantized_matmul(row(ga, i), g.packed, g.scales, g.biases, true, 32, 8);
            auto stock = vf::glm_g6::kda(row(signal, i), history, conv_weight, recurrent, forget, gate,
                                         row(beta, i), a_log, dt_bias, norm);
            mixed.push_back(std::move(stock[0]));
            history = stock[1];
            recurrent = stock[2];
            (token == 0 ? conv_first : conv_last).push_back(history);
            (token == 0 ? state_first : state_last).push_back(recurrent);
        }
    }
    const auto ref = mx::concatenate(mixed, 0);
    bool exact = false;
    for (int mode : {0, 1}) {
        const kda::Layer layer{conv_weight, a_log, dt_bias, norm,
                               {f.packed, f.scales, f.biases, {32, 8}},
                               {g.packed, g.scales, g.biases, {32, 8}}};
        const std::array<kda::Lane, 2> lanes{kda::Lane{conv, state}, kda::Lane{conv, state}};
        const auto fused = kda::step_pairs({signal, fa, ga, beta}, lanes, layer,
                                           kda::pair_constants(layer), mode);
        exact = same(fused.mixed, ref);
        for (int lane = 0; lane < 2; ++lane) {
            exact &= same(fused.first[lane].conv, conv_first[lane]) &&
                same(fused.second[lane].conv, conv_last[lane]) &&
                same(fused.first[lane].state, state_first[lane]) &&
                same(fused.second[lane].state, state_last[lane]);
        }
        if (exact) break;
    }
    require(exact, "GLM KDA G32 temporal pair output, convolution and rollback state");
}

#ifdef VF_GGUF_TEST_ABI
extern "C" {
int vf_text_model_new(const uint8_t*, size_t, uint32_t, size_t, bool, int, int, int, bool, bool,
                      void**, char*, size_t) noexcept;
void vf_text_model_free(void*) noexcept;
int vf_gguf_load_tensor(void*, int, uint64_t, uint32_t, const int32_t*, size_t,
                        const int32_t*, size_t, const gguf::Transform*, const char*,
                        char*, size_t) noexcept;
int vf_gguf_cache_save(void*, const char*, char*, size_t) noexcept;
int vf_gguf_cache_load_open(int, const char*, bool, bool, const char*, bool*, void**, char*, size_t) noexcept;
int vf_gguf_cache_load_step(void*, void*, bool*, uint64_t*, char*, size_t) noexcept;
void vf_gguf_cache_load_free(void*, bool) noexcept;
}

void abi_cache() {
    const auto make_model = [] {
        std::array<char, 512> error{};
        void* raw = nullptr;
        if (vf_text_model_new(nullptr, 0, 0, 0, true, 32, 4, 0, false, true, &raw, error.data(),
                              error.size()) != 0) throw std::runtime_error(error.data());
        return std::unique_ptr<void, decltype(&vf_text_model_free)>(raw, vf_text_model_free);
    };
    std::unique_ptr<FILE, decltype(&std::fclose)> file(std::tmpfile(), std::fclose);
    if (!file) throw std::runtime_error("could not open GGUF test file");
    const std::array<float, 2> values{1.25f, 1.5f};
    if (std::fwrite(values.data(), sizeof(float), values.size(), file.get()) != values.size() ||
        std::fflush(file.get()) != 0) throw std::runtime_error("could not write GGUF test file");
    auto model = make_model();
    constexpr std::array<int32_t, 1> dims{2};
    const gguf::Transform transform{.flags = 1};
    std::array<char, 512> error{};
    const auto check = [&](int status) {
        if (status != 0) throw std::runtime_error(error.data());
    };
    check(vf_gguf_load_tensor(model.get(), fileno(file.get()), 0, uint32_t(Encoding::f32),
                              dims.data(), dims.size(), dims.data(), dims.size(), &transform,
                              "language_model.model.norm.weight", error.data(), error.size()));
    constexpr std::array projections{
        std::pair{"gate", Encoding::q4_k}, std::pair{"up", Encoding::q5_k},
        std::pair{"down", Encoding::q8_0}, std::pair{"language_model.lm_head", Encoding::q6_k}};
    constexpr std::array<int32_t, 2> matrix{256, 256};
    std::unordered_map<std::string, Array> reference_weights;
    std::array<vf::Quant, projections.size()> quant{};
    uint64_t offset = sizeof(values);
    for (size_t i = 0; i < projections.size(); ++i) {
        const auto [base, encoding] = projections[i];
        const auto layout = gguf::layout(encoding);
        std::vector<uint8_t> raw(matrix[0] * matrix[1] / layout.columns * layout.bytes);
        for (size_t n = 0; n < raw.size(); n += layout.bytes) {
            for (int byte = 0; byte < layout.bytes; ++byte) {
                raw[n + byte] = uint8_t((n + byte) * 53 + n / 7);
            }
            if (encoding == Encoding::q6_k) {
                raw[n + 208] = 0;
                raw[n + 209] = 0x18;
            } else {
                raw[n] = 0;
                raw[n + 1] = 0x18;
                if (encoding != Encoding::q8_0) {
                    raw[n + 2] = 0;
                    raw[n + 3] = 0x18;
                }
            }
        }
        if (std::fwrite(raw.data(), 1, raw.size(), file.get()) != raw.size() ||
            std::fflush(file.get()) != 0) throw std::runtime_error("could not append GGUF projection");
        const auto name = std::string(base) + ".weight";
        const gguf::Transform identity{};
        check(vf_gguf_load_tensor(model.get(), fileno(file.get()), offset, uint32_t(encoding),
            matrix.data(), matrix.size(), matrix.data(), matrix.size(), &identity, name.c_str(),
            error.data(), error.size()));
        offset += raw.size();
        const auto ref = load(raw, {256, 256}, encoding, encoding == Encoding::q6_k);
        reference_weights.emplace(name, ref.weight);
        reference_weights.emplace(std::string(base) + ".scales", *ref.scales);
        reference_weights.emplace(std::string(base) + ".biases", *ref.biases);
        quant[i] = {ref.group, ref.bits};
    }
    const auto cache_path = std::filesystem::temp_directory_path() /
        ("vesperforge-gguf-abi-" + std::to_string(getpid()) + ".safetensors");
    struct Scratch {
        std::filesystem::path path;
        ~Scratch() { std::filesystem::remove(path); }
    } cache{cache_path}, restored{cache_path.string() + ".restored.safetensors"},
      reference{cache_path.string() + ".reference.safetensors"};
    check(vf_gguf_cache_save(model.get(), cache.path.c_str(), error.data(), error.size()));
    auto second = make_model();
    void* raw_load = nullptr;
    bool skipped_head = false;
    check(vf_gguf_cache_load_open(-1, cache.path.c_str(), false, false, nullptr, &skipped_head,
                                 &raw_load, error.data(), error.size()));
    bool done = false;
    const auto release = [&done](void* load) { vf_gguf_cache_load_free(load, done); };
    std::unique_ptr<void, decltype(release)> load(raw_load, release);
    while (!done) {
        uint64_t bytes = 0;
        check(vf_gguf_cache_load_step(second.get(), load.get(), &done, &bytes, error.data(), error.size()));
    }
    load.reset();
    check(vf_gguf_cache_save(second.get(), restored.path.c_str(), error.data(), error.size()));
    auto [arrays, meta] = mx::load_safetensors(restored.path);
    require(same(arrays.at("language_model.model.norm.weight"), Array({0.25f, 0.5f}, {2}, mx::bfloat16)),
            "C ABI imports centered weight and reloads the affine cache");
    mx::save_safetensors(reference.path.string(), reference_weights);
    auto [expected, unused] = mx::load_safetensors(reference.path.string());
    for (const auto& [name, value] : expected) {
        if (!same(arrays.at(name), value)) throw std::runtime_error("cache tensor differs for " + name);
    }
    const auto forward = [&](const auto& weights, const Array& signal) {
        auto linear = [&](int i, const Array& x) {
            const std::string base(projections[i].first);
            return mx::quantized_matmul(x, weights.at(base + ".weight"), weights.at(base + ".scales"),
                weights.at(base + ".biases"), true, quant[i].group_size, quant[i].bits);
        };
        auto activated = vf::glm_prefill_moe::clamped_swiglu(linear(0, signal), linear(1, signal));
        return linear(3, linear(2, activated));
    };
    const auto prompt = inputs({8, 256}, 201);
    const auto first = forward(arrays, prompt);
    const auto ref = forward(expected, prompt);
    require(same(first, ref), "GGUF C ABI prefill equals affine SafeTensors");
    const auto embeddings = inputs({256, 256}, 202);
    const auto next = mx::take(embeddings, mx::argmax(mx::slice(first, {7, 0}, {8, 256}), 1), 0);
    const auto expected_next = mx::take(embeddings, mx::argmax(mx::slice(ref, {7, 0}, {8, 256}), 1), 0);
    require(same(forward(arrays, next), forward(expected, expected_next)),
            "GGUF C ABI next-token decode equals affine SafeTensors");
}
#endif

void pinned_fd_aligned_nocache_parity() {
    std::unique_ptr<FILE, decltype(&std::fclose)> file(std::tmpfile(), std::fclose);
    if (!file) throw std::runtime_error("could not create pinned reader temp file");
    const size_t total = (5u << 20) + 1973;  // > 4 MiB bounce chunk + non-page-aligned tail
    std::vector<char> ref(total);
    for (size_t i = 0; i < total; ++i) {
        ref[i] = static_cast<char>((i * 131 + (i >> 7) + 17) & 0xff);
    }
    if (std::fwrite(ref.data(), 1, ref.size(), file.get()) != ref.size() ||
        std::fflush(file.get()) != 0) {
        throw std::runtime_error("could not write pinned reader temp file");
    }
    vf::PinnedFdReader reader(fileno(file.get()), "aligned-nocache-test", true);
    require(reader.has_cloexec(), "PinnedFdReader sets FD_CLOEXEC via F_DUPFD_CLOEXEC");
    const std::array<std::pair<size_t, size_t>, 8> cases{{
        {0, 0},
        {0, 1},
        {3, 67},
        {16381, 13},
        {16384, 32768},
        {47239, (4u << 20) + 5123},
        {total - 19, 19},
        {0, total},
    }};
    for (const auto& [off, len] : cases) {
        std::vector<char> got(len, 0);
        reader.read(got.data(), len, off);
        if (len > 0 && std::memcmp(got.data(), ref.data() + off, len) != 0) {
            throw std::runtime_error("PinnedFdReader aligned bounce mismatch");
        }
    }
    bool threw = false;
    try {
        std::array<char, 8> extra{};
        reader.read(extra.data(), extra.size(), total - 4);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw, "PinnedFdReader aligned bounce rejects out-of-bounds read");

    // The loop tests below pass destination offsets as integers, so a 3 GiB span needs no
    // 3 GiB buffer and no pointer ever points past an allocation.
    constexpr size_t kPage = vf::PinnedFdReader::kPage;
    constexpr size_t kThreeGib = 3ull << 30;
    constexpr std::uintptr_t kAligned = 0x100000000ull;
    require(vf::PinnedFdReader::is_aligned_direct_io(kAligned, kThreeGib, kPage, kThreeGib + kPage),
            "3 GiB aligned direct I/O recognized");
    require(!vf::PinnedFdReader::is_aligned_direct_io(kAligned + 4096, kPage, kPage, kThreeGib),
            "4 KiB-only address rejected by 16 KiB direct I/O check");
    {
        std::vector<std::tuple<size_t, size_t, size_t>> calls;
        size_t fallback_calls = 0;
        vf::PinnedFdReader::read_direct_nocache_loop(
            kThreeGib, kPage,
            [&](size_t done, size_t len, size_t off) -> ssize_t {
                calls.emplace_back(done, len, off);
                return static_cast<ssize_t>(len);
            },
            [&](size_t, size_t, size_t) { ++fallback_calls; },
            "virtual-3gib");
        require(calls.size() == 2 && fallback_calls == 0, "3 GiB splits into 2 aligned direct calls");
        for (const auto& [done, len, off] : calls) {
            require((done & (kPage - 1)) == 0 && (len & (kPage - 1)) == 0 && (off & (kPage - 1)) == 0,
                    "every 3 GiB direct pread chunk keeps 16 KiB destination, length and offset alignment");
        }
        require(std::get<0>(calls[1]) == std::get<1>(calls[0]) &&
                    std::get<1>(calls[0]) + std::get<1>(calls[1]) == kThreeGib,
                "3 GiB chunks cover full span");
    }
    {
        size_t direct_calls = 0;
        std::tuple<size_t, size_t, size_t> fb{0, 0, 0};
        size_t fallback_calls = 0;
        const size_t total_len = 4 * kPage;
        const size_t short_got = kPage + 777;
        vf::PinnedFdReader::read_direct_nocache_loop(
            total_len, 2 * kPage,
            [&](size_t, size_t, size_t) -> ssize_t {
                ++direct_calls;
                return static_cast<ssize_t>(short_got);
            },
            [&](size_t done, size_t len, size_t off) {
                ++fallback_calls;
                fb = {done, len, off};
            },
            "short-read");
        require(direct_calls == 1 && fallback_calls == 1,
                "unaligned short read delegates remainder immediately without unaligned second pread");
        require(fb == std::make_tuple(short_got, total_len - short_got, 2 * kPage + short_got),
                "unaligned short read passes exact remaining destination, length and offset to fallback");
    }
    {
        size_t direct_calls = 0;
        size_t fallback_calls = 0;
        vf::PinnedFdReader::read_direct_nocache_loop(
            4 * kPage, 0,
            [&](size_t, size_t, size_t) -> ssize_t {
                ++direct_calls;
                return static_cast<ssize_t>(2 * kPage);
            },
            [&](size_t, size_t, size_t) { ++fallback_calls; },
            "aligned-short-read");
        require(direct_calls == 2 && fallback_calls == 0,
                "page-aligned short read continues on aligned direct path");
    }

    // Real buffers: a synthetic file read through aligned memory with short reads. Every bounce
    // read must start on a page and fill the bounce buffer from its start.
    {
        const size_t file_size = 6 * kPage + 1973;
        std::vector<char> image(file_size);
        for (size_t i = 0; i < file_size; ++i) {
            image[i] = static_cast<char>((i * 37 + (i >> 9) + 5) & 0xff);
        }
        auto aligned_alloc = [](size_t bytes) {
            void* raw = nullptr;
            if (::posix_memalign(&raw, kPage, bytes) != 0 || !raw) throw std::bad_alloc();
            return std::unique_ptr<char, decltype(&std::free)>(static_cast<char*>(raw), &std::free);
        };
        // Each case is (offset, length, bounce size, the byte counts that successive reads return
        // before full reads resume).
        struct BounceCase {
            size_t offset;
            size_t length;
            size_t bounce;
            std::vector<size_t> short_reads;
        };
        const std::vector<BounceCase> cases{
            {3, 5 * kPage, 2 * kPage, {kPage + 777, 9000}},
            {kPage - 1, kPage + 2, kPage * 2, {kPage}},
            {2 * kPage + 100, 4 * kPage + 1873, kPage, {101, kPage - 1}},
            {file_size - 19, 19, kPage, {1960}},
        };
        for (const auto& c : cases) {
            auto bounce = aligned_alloc(c.bounce);
            std::vector<char> out(c.length, 0);
            std::vector<std::pair<size_t, size_t>> reads;
            size_t next_short = 0;
            vf::PinnedFdReader::read_bounce_nocache_loop(
                c.length, c.offset, file_size, c.bounce,
                [&](size_t len, size_t off) -> ssize_t {
                    reads.emplace_back(len, off);
                    size_t got = std::min(len, file_size - off);
                    if (next_short < c.short_reads.size()) got = std::min(got, c.short_reads[next_short++]);
                    std::memcpy(bounce.get(), image.data() + off, got);
                    return static_cast<ssize_t>(got);
                },
                [&](size_t done, size_t lead, size_t len) {
                    std::memcpy(out.data() + done, bounce.get() + lead, len);
                },
                "bounce-short-read");
            for (const auto& [len, off] : reads) {
                require((off & (kPage - 1)) == 0 && len <= c.bounce,
                        "every bounce read starts on a 16 KiB page and fits the bounce buffer");
            }
            require(next_short == c.short_reads.size() && reads.size() > c.short_reads.size(),
                    "short bounce reads resume on the page of the first missing byte");
            require(std::memcmp(out.data(), image.data() + c.offset, c.length) == 0,
                    "bounce reads with short reads return the exact bytes");
        }
        bool threw = false;
        try {
            auto bounce = aligned_alloc(kPage);
            vf::PinnedFdReader::read_bounce_nocache_loop(
                10, kPage + 500, file_size, kPage,
                [](size_t, size_t) -> ssize_t { return 500; },
                [](size_t, size_t, size_t) {},
                "bounce-shrunk");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw, "a bounce read that ends before the first missing byte fails as EOF");

        // The direct path hands an unaligned short read to the bounce path at the right byte.
        auto dst = aligned_alloc(4 * kPage);
        auto bounce = aligned_alloc(2 * kPage);
        char* const data = dst.get();
        const size_t offset = kPage;
        const size_t short_got = kPage + 777;
        size_t direct_calls = 0;
        vf::PinnedFdReader::read_direct_nocache_loop(
            4 * kPage, offset,
            [&](size_t done, size_t len, size_t off) -> ssize_t {
                ++direct_calls;
                const size_t got = std::min(len, short_got);
                std::memcpy(data + done, image.data() + off, got);
                return static_cast<ssize_t>(got);
            },
            [&](size_t done, size_t len, size_t off) {
                vf::PinnedFdReader::read_bounce_nocache_loop(
                    len, off, file_size, 2 * kPage,
                    [&](size_t read_len, size_t read_off) -> ssize_t {
                        require((read_off & (kPage - 1)) == 0, "fallback bounce read stays page aligned");
                        const size_t got = std::min(read_len, file_size - read_off);
                        std::memcpy(bounce.get(), image.data() + read_off, got);
                        return static_cast<ssize_t>(got);
                    },
                    [&](size_t copied, size_t lead, size_t bytes) {
                        std::memcpy(data + done + copied, bounce.get() + lead, bytes);
                    },
                    "direct-fallback");
            },
            "direct-real");
        require(direct_calls == 1 && std::memcmp(data, image.data() + offset, 4 * kPage) == 0,
                "direct read with an unaligned short read returns the exact bytes through the bounce path");
    }

    // Checkpoint readers reject pipes under both cache policies.
    {
        int pipe_fds[2];
        if (::pipe(pipe_fds) != 0) throw std::runtime_error("could not create pipe");
        bool rejected = true;
        for (const bool force_nocache : {false, true}) {
            try {
                vf::PinnedFdReader reader(pipe_fds[0], "pipe", force_nocache);
                rejected = false;
            } catch (const std::runtime_error& error) {
                rejected &= std::string_view(error.what()) == "pipe is not a regular file";
            }
        }
        ::close(pipe_fds[0]);
        ::close(pipe_fds[1]);
        require(rejected, "PinnedFdReader rejects non-regular files with either cache policy");
    }
    require(true, "PinnedFdReader aligned F_NOCACHE bounce parity");
}

void gguf_read_bounce_aligned_invariants() {
    constexpr auto page = gguf::AlignedReadScratch::kPage;
    constexpr auto bounce = gguf::AlignedReadScratch::kBounce;
    std::vector<uint8_t> source(bounce + 3 * page + 17);
    for (size_t i = 0; i < source.size(); ++i) source[i] = (i ^ (i >> 13)) & 255;
    gguf::AlignedReadScratch scratch;
    for (size_t offset : {size_t(32), page - 1, page + 1}) {
        std::vector<uint8_t> out(source.size() - offset);
        int calls = 0, stats = 0;
        auto pread = [&](uint8_t* dst, size_t len, uint64_t at) -> ssize_t {
            if (reinterpret_cast<uintptr_t>(dst) % page || at % page ||
                (len % page && at + len != source.size()) || len > bounce) {
                throw std::runtime_error("unaligned GGUF bounce read");
            }
            switch (++calls) {
                case 1: errno = EINTR; return -1;
                case 2: len = offset % page; break;
                case 4: len = page + 11; break;
            }
            std::memcpy(dst, source.data() + at, len);
            return ssize_t(len);
        };
        gguf::read_bounce_aligned_loop(offset, out.data(), out.size(), source.size(), scratch, pread,
                                      [&] { ++stats; return std::optional<uint64_t>(source.size()); });
        require(stats == 1 && calls >= 6 && std::equal(out.begin(), out.end(), source.begin() + offset),
                "GGUF aligned read handles EINTR, short reads, a bounce boundary and EOF");
    }

    for (const ssize_t got : {0, 16}) {
        uint8_t byte = 0;
        bool truncated = false;
        try {
            gguf::read_bounce_aligned_loop(32, &byte, 1, source.size(), scratch,
                [=](uint8_t*, size_t, uint64_t) { return got; },
                [] { return std::optional<uint64_t>(16); });
        } catch (const std::runtime_error& error) {
            truncated = std::string_view(error.what()) == "truncated GGUF tensor";
        }
        require(truncated, "GGUF aligned read reports a truncated tensor");
    }
}

void gguf_repack_aligned_nocache_parity() {
    for (auto encoding : {Encoding::q4_k, Encoding::q6_k, Encoding::mxfp4,
                          Encoding::iq4_nl, Encoding::bf16}) {
        const auto layout = gguf::layout(encoding);
        const mx::Shape shape{257, 256};
        std::vector<uint8_t> bytes(shape[0] * shape[1] / layout.columns * layout.bytes);
        for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = (i * 17 + i / 97) & 127;
        const auto reference = load(bytes, shape, encoding);
        std::unique_ptr<FILE, decltype(&std::fclose)> file(std::tmpfile(), std::fclose);
        const std::array<uint8_t, 32> prefix{};
        require(file && std::fwrite(prefix.data(), 1, prefix.size(), file.get()) == prefix.size() &&
                std::fwrite(bytes.data(), 1, bytes.size(), file.get()) == bytes.size() &&
                std::fflush(file.get()) == 0, "write unaligned GGUF fixture");
        const int fd = fileno(file.get());
#ifdef __APPLE__
        require(::fcntl(fd, F_NOCACHE, 1) == 0, "enable F_NOCACHE for GGUF fixture");
#endif
        const auto aligned = gguf::repack(fd, prefix.size(), shape, shape, encoding, false);
        const auto equal_bits = [](const Array& a, const Array& b) {
            mx::eval(a, b);
            return a.shape() == b.shape() && a.dtype() == b.dtype() &&
                std::memcmp(a.data<uint8_t>(), b.data<uint8_t>(), a.nbytes()) == 0;
        };
        require(equal_bits(reference.weight, aligned.weight) &&
                (!reference.scales || (aligned.scales && equal_bits(*reference.scales, *aligned.scales))) &&
                (!reference.biases || (aligned.biases && equal_bits(*reference.biases, *aligned.biases))),
                "unaligned F_NOCACHE GGUF repack preserves bits");
    }
}

void gguf_cache_load_skip_head_and_corrupt_order() {
    const auto dir = std::filesystem::temp_directory_path() /
        ("gguf-skip-head-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() { std::filesystem::remove_all(dir); }
    } cleanup{dir};
    const auto path = dir / "cache.safetensors";
    const std::string head = "lm_head.weight";
    for (const auto dtype : {mx::bfloat16, mx::uint32}) {
        const bool dense = dtype == mx::bfloat16;
        std::unordered_map<std::string, Array> tensors{{head, mx::zeros({32, 128}, dtype)}};
        if (!dense) {
            tensors.emplace("lm_head.scales", mx::zeros({32, 32}, mx::bfloat16));
            tensors.emplace("lm_head.biases", mx::zeros({32, 32}, mx::bfloat16));
        }
        mx::save_safetensors(path.string(), tensors, {{"vesperforge_affine", dense ? "" : "32 4 lm_head\n"}});
        std::unique_ptr<FILE, decltype(&std::fclose)> pin(std::fopen(path.c_str(), "rb"), std::fclose);
        require(bool(pin), "pin GGUF cache fixture");
        gguf::CacheLoad cache(fileno(pin.get()), "unlinked path", false, false, "lm_head");
        vf::Weights weights;
        uint64_t bytes = 0;
        require(cache.step(weights, bytes) && cache.skipped_head == dense && weights.has(head) != dense,
                "skip only the BF16 cache head through the pinned descriptor");
    }
    for (const char* kind : {"affine", "mxfp4", "iq4_nl"}) {
        std::unordered_map<std::string, std::string> meta{{"vesperforge_affine", ""}};
        meta[std::string("vesperforge_") + kind] = std::string_view(kind) == "affine"
            ? "32 4 lm_head\n" : "lm_head\n";
        mx::save_safetensors(path.string(), {{head, mx::zeros({32, 128}, mx::bfloat16)}}, meta);
        bool rejected = false;
        try {
            gguf::CacheLoad cache(-1, path.c_str(), true, true, "lm_head");
        } catch (const gguf::CacheCorruptError&) {
            rejected = true;
        }
        require(rejected, std::string("validate GGUF cache metadata before skipping head: ") + kind);
    }
}

void skip_ple_rejects_invalid_cache_metadata() {
    const auto path = std::filesystem::temp_directory_path() /
        ("invalid-gguf-cache-" + std::to_string(getpid()) + ".safetensors");
    struct RemoveFile {
        std::filesystem::path path;
        ~RemoveFile() { std::filesystem::remove(path); }
    } cleanup{path};
    const std::string shard = "model.layers.0.ple.ple_embedding.ngram_embedding.shards.0";
    for (const auto* kind : {"affine", "mxfp4", "iq4_nl"}) {
        std::unordered_map<std::string, std::string> meta{{"vesperforge_affine", ""}};
        meta[std::string("vesperforge_") + kind] =
            (std::string_view(kind) == "affine" ? "32 4 " : "") + shard + "\n";
        mx::save_safetensors(path.string(), {{shard + ".weight", mx::zeros({2, 2})}}, meta);
        bool rejected = false;
        try {
            gguf::CacheLoad cache(path.c_str(), true);
        } catch (const std::runtime_error& error) {
            rejected = std::string_view(error.what()).starts_with("invalid GGUF cache ");
        }
        require(rejected, std::string("skip PLE validates cache metadata for ") + kind);
    }
}

void uncached_writer_crosses_buffer_boundary() {
    const auto path = std::filesystem::temp_directory_path() /
        ("uncached-gguf-writer-" + std::to_string(getpid()));
    struct RemoveFile {
        std::filesystem::path path;
        ~RemoveFile() { std::filesystem::remove(path); }
    } cleanup{path};
    std::vector<char> expected((5u << 20) + 137);
    for (size_t i = 0; i < expected.size(); ++i) {
        expected[i] = static_cast<char>((i ^ (i >> 13)) & 0xff);
    }
    gguf::UncachedFileWriter writer(path.c_str());
    writer.write(expected.data(), 137);
    require(writer.tell() == 137, "uncached writer counts buffered bytes");
    writer.write(expected.data() + 137, expected.size() - 137);
    require(writer.tell() == expected.size(), "uncached writer counts flushed and buffered bytes");
    writer.finish();

    std::ifstream file(path, std::ios::binary);
    std::vector<char> actual(expected.size());
    require(bool(file.read(actual.data(), actual.size())) && actual == expected &&
                file.peek() == std::char_traits<char>::eof(),
            "uncached writer preserves bytes across a buffer boundary and through the EOF tail");
}

void cache_save_snapshot_and_cancellation() {
    const auto dir = std::filesystem::temp_directory_path() /
        ("vf-gguf-cache-save-" + std::to_string(getpid()));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() { std::filesystem::remove_all(dir); }
    } guard{dir};

    // 1. Background snapshot write preserves weights even after the source map is cleared,
    // covers multiple dtypes and escaped metadata, and creates zero foreign-thread MLX streams.
    vf::Weights weights;
    auto big = mx::full({5 << 20}, Array(uint8_t(0x5a), mx::uint8));
    auto u32_t = Array({0x12345678u, 0xdeadbeefu}, {1, 2}, mx::uint32);
    auto bf16_t = Array({1.5f, -2.25f}, {2}, mx::bfloat16);
    auto f32_t = Array({0.125f, -3.5f}, {2}, mx::float32);
    auto f16_t = Array({0.5f, 4.0f}, {2}, mx::float16);
    auto i64_t = Array({int64_t(-7), int64_t(42)}, {2}, mx::int64);
    mx::eval({big, u32_t, bf16_t, f32_t, f16_t, i64_t});
    weights.tensors.emplace("blob.weight", big);
    weights.tensors.emplace("u32.weight", u32_t);
    weights.tensors.emplace("bf16.weight", bf16_t);
    weights.tensors.emplace("f32.weight", f32_t);
    weights.tensors.emplace("f16.weight", f16_t);
    weights.tensors.emplace("i64.weight", i64_t);
    weights.tensors.emplace("esc\"key\\\n\t.weight", f32_t);
    weights.overrides.emplace("u32", vf::Quant{32, 4});
    weights.modes.emplace("u32", vf::QuantMode::mxfp4);
    weights.iq4_nl.insert("esc\"key\\\n\t");
    gguf::CacheSave snapshot(weights);
    weights.tensors.clear();

    const size_t streams_before = mx::get_streams().size();
    const auto out_path = dir / "snapshot.safetensors";
    std::exception_ptr worker_err;
    std::thread writer([&] {
        try {
            snapshot.write(out_path.c_str());
        } catch (...) {
            worker_err = std::current_exception();
        }
    });
    const auto gpu_check = mx::add(Array({1.0f, 2.0f}, {2}), Array({3.0f, 4.0f}, {2}), mx::Device::gpu);
    mx::eval(gpu_check);
    writer.join();
    if (worker_err) std::rethrow_exception(worker_err);
    const size_t streams_after = mx::get_streams().size();
    require(streams_before == streams_after,
            "background CacheSave snapshot creates zero foreign-thread MLX streams");

    auto [loaded, meta] = mx::load_safetensors(out_path.string(), mx::Device::cpu);
    require(mx::array_equal(loaded.at("blob.weight"), big).item<bool>() &&
                same(loaded.at("u32.weight"), u32_t) &&
                same(loaded.at("bf16.weight"), bf16_t) &&
                same(loaded.at("f32.weight"), f32_t) &&
                same(loaded.at("f16.weight"), f16_t) &&
                same(loaded.at("i64.weight"), i64_t) &&
                same(loaded.at("esc\"key\\\n\t.weight"), f32_t) &&
                meta.at("vesperforge_iq4_nl") == "esc\"key\\\n\t\n" &&
                meta.at("vesperforge_mxfp4") == "u32\n",
            "background CacheSave snapshot writes multi-dtype and escaped metadata 0-ULP");

    // 2. CacheLoad distinguishes corrupt cache errors from transient OS / OOM errors.
    require(gguf::is_corrupt_cache_exception(gguf::CacheCorruptError("invalid GGUF weight cache")),
            "CacheCorruptError classified as corrupt");
    require(gguf::is_corrupt_cache_exception(
                std::runtime_error("[load_safetensors] Invalid json header length")),
            "SafeTensors header failure classified as corrupt");
    require(!gguf::is_corrupt_cache_exception(
                std::system_error(EACCES, std::generic_category(), "failed to open GGUF weight cache")),
            "EACCES open error classified as non-corrupt");
    require(!gguf::is_corrupt_cache_exception(std::bad_alloc()),
            "std::bad_alloc classified as non-corrupt");

    // 3. Cancelling mid-write aborts inside UncachedFileWriter before writing the full payload.
    struct CancelAfterFirstCheck {
        std::atomic<int> polls{0};
    } state;
    const auto cancel_fn = [](const void* ctx) -> bool {
        auto* s = const_cast<CancelAfterFirstCheck*>(static_cast<const CancelAfterFirstCheck*>(ctx));
        return s->polls.fetch_add(1, std::memory_order_relaxed) >= 2;
    };
    const auto cancel_path = dir / "cancelled.safetensors.tmp";
    bool cancelled = false;
    try {
        snapshot.write(cancel_path.c_str(), cancel_fn, &state);
    } catch (const std::system_error& err) {
        cancelled = err.code() == std::errc::operation_canceled;
    }
    require(cancelled, "CacheSave aborts with ECANCELED when cancelled mid-write");
    require(!std::filesystem::exists(cancel_path) ||
                std::filesystem::file_size(cancel_path) < (5u << 20),
            "cancelled CacheSave stops before writing full payload");
}

void iq4_nl_dequant_vec4_guards() {
    struct ScopedEnv {
        std::string name;
        std::optional<std::string> prev;
        ScopedEnv(std::string n, const char* val) : name(std::move(n)) {
            if (const char* old = std::getenv(name.c_str())) {
                prev = std::string(old);
            }
            ::setenv(name.c_str(), val, 1);
        }
        ~ScopedEnv() {
            if (prev) {
                ::setenv(name.c_str(), prev->c_str(), 1);
            } else {
                ::unsetenv(name.c_str());
            }
        }
    };
    struct ScopedDevice {
        mx::Device prev;
        explicit ScopedDevice(mx::Device d) : prev(mx::default_device()) {
            mx::set_default_device(d);
        }
        ~ScopedDevice() { mx::set_default_device(prev); }
    };
    auto memcmp_eq = [](const Array& a, const Array& b) {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval({ac, bc});
        return ac.shape() == bc.shape() && ac.dtype() == bc.dtype() && ac.nbytes() == bc.nbytes() &&
               std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };

    // 1. Separate rows for finite extremes (row 0), -0.0 with positive LUT entries (row 1),
    //    and qNaN (row 2), plus non-256-aligned block count (5 blocks/row).
    constexpr int rows = 6;
    constexpr int blocks_per_row = 5;
    constexpr int row_bytes = blocks_per_row * vf::iq4_nl::block_bytes;
    constexpr int cols = blocks_per_row * vf::iq4_nl::block_elements;
    std::vector<uint8_t> raw(static_cast<size_t>(rows * row_bytes), 0);
    std::vector<mx::bfloat16_t> cpu_ref(static_cast<size_t>(rows * cols));
    constexpr std::array<uint16_t, 5> ext_scales{0x7bffu, 0xfbffu, 0x0001u, 0x3c00u, 0xb800u};
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks_per_row; ++b) {
            uint8_t* dst = raw.data() + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(b) * 18u;
            uint16_t scale_bits = ext_scales[static_cast<size_t>((r + b) % ext_scales.size())];
            if (r == 1) {
                scale_bits = 0x8000u; // -0.0h
            } else if (r == 2 && b == 1) {
                scale_bits = 0x7e00u; // qNaN
            }
            dst[0] = static_cast<uint8_t>(scale_bits & 0xffu);
            dst[1] = static_cast<uint8_t>(scale_bits >> 8);
            for (int j = 0; j < 16; ++j) {
                const uint8_t lo = (r == 1) ? static_cast<uint8_t>(8u + (j & 7u))
                                            : static_cast<uint8_t>((r * 3 + b + j) & 15u);
                const uint8_t hi = (r == 1) ? static_cast<uint8_t>(8u + ((j + 3) & 7u))
                                            : static_cast<uint8_t>((r * 7 + b * 5 + j + 1) & 15u);
                dst[2 + j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
        vf::iq4_nl::dequantize_row_cpu(raw.data() + static_cast<size_t>(r) * row_bytes, cols,
                                       cpu_ref.data() + static_cast<size_t>(r) * cols);
    }
    Array raw_arr(raw.data(), {rows, row_bytes}, mx::uint8);
    Array ref_arr(cpu_ref.data(), {rows, cols}, mx::bfloat16);
    mx::eval({raw_arr, ref_arr});

    Array stock_out(0.0f);
    {
        ScopedEnv off("VESPERFORGE_IQ4_NL_VEC4", "0");
        const uint64_t c0 = vf::iq4_nl::dequantize_vec4_dispatch_count();
        stock_out = vf::iq4_nl::dequantize_rows(raw_arr);
        mx::eval(stock_out);
        require(vf::iq4_nl::dequantize_vec4_dispatch_count() == c0,
                "iq4_nl env=0 must record 0 vec4 hits");
        require(memcmp_eq(stock_out, ref_arr), "iq4_nl env=0 matches independent CPU reference");
    }
    {
        ScopedEnv on("VESPERFORGE_IQ4_NL_VEC4", "1");
        const uint64_t c0 = vf::iq4_nl::dequantize_vec4_dispatch_count();
        Array vec4_out = vf::iq4_nl::dequantize_rows(raw_arr);
        mx::eval(vec4_out);
        require(vf::iq4_nl::dequantize_vec4_dispatch_count() == c0 + 1u,
                "iq4_nl env=1 must increment vec4 hits by 1");
        require(memcmp_eq(vec4_out, stock_out), "iq4_nl vec4 matches stock GPU 0-ULP");
        require(memcmp_eq(vec4_out, ref_arr), "iq4_nl vec4 matches independent CPU reference 0-ULP");

        Array row0 = mx::slice(vec4_out, {0, 0}, {1, cols});
        mx::eval(row0);
        require(mx::all(mx::isfinite(row0)).item<bool>(), "iq4_nl finite row 0 stays finite");

        Array row1_bits = mx::contiguous(mx::view(mx::slice(vec4_out, {1, 0}, {2, cols}), mx::uint16));
        mx::eval(row1_bits);
        const uint16_t* p = row1_bits.data<uint16_t>();
        bool all_neg_zero = true;
        for (int c = 0; c < cols; ++c) {
            all_neg_zero &= (p[c] == 0x8000u);
        }
        require(all_neg_zero, "iq4_nl -0.0 row with positive LUT entries keeps 0x8000");

        // 2. Production lazy mx::take upstream via Weights::embedding.
        vf::Weights weights;
        weights.tensors.emplace("emb.weight", raw_arr);
        weights.iq4_nl.insert("emb");
        const Array ids = Array({0, 1, 2, 5}, {4}, mx::int32);
        const uint64_t c_emb = vf::iq4_nl::dequantize_vec4_dispatch_count();
        Array emb_out = weights.embedding(ids, "emb");
        mx::eval(emb_out);
        require(vf::iq4_nl::dequantize_vec4_dispatch_count() == c_emb + 1u,
                "iq4_nl Weights::embedding lazy Gather upstream must increment vec4 hits by 1");
        require(memcmp_eq(emb_out, mx::take(ref_arr, ids, 0)),
                "iq4_nl Weights::embedding matches independent reference 0-ULP");

        // 3. True non-contiguous lazy transpose negative case (no length-1 axes).
        Array base = mx::reshape(raw_arr, {row_bytes, rows});
        mx::eval(base);
        Array ctrl = mx::contiguous(mx::transpose(base, {1, 0}));
        mx::eval(ctrl);
        const uint64_t c_ctrl = vf::iq4_nl::dequantize_vec4_dispatch_count();
        Array got_ctrl = vf::iq4_nl::dequantize_rows(ctrl);
        mx::eval(got_ctrl);
        require(vf::iq4_nl::dequantize_vec4_dispatch_count() == c_ctrl + 1u,
                "iq4_nl contiguous control must increment vec4 hits by 1");

        Array lazy_t = mx::transpose(base, {1, 0});
        require(!lazy_t.is_available(), "iq4_nl lazy transpose must be unevaluated");
        const uint64_t c_t = vf::iq4_nl::dequantize_vec4_dispatch_count();
        Array got_t = vf::iq4_nl::dequantize_rows(lazy_t);
        mx::eval({got_t, lazy_t});
        require(vf::iq4_nl::dequantize_vec4_dispatch_count() == c_t,
                "iq4_nl lazy non-contiguous transpose must record 0 vec4 hits");
        require(!lazy_t.flags().row_contiguous,
                "iq4_nl lazy transpose must remain non-contiguous");
        require(memcmp_eq(got_t, got_ctrl),
                "iq4_nl lazy transpose fallback matches contiguous result 0-ULP");

        // 4. Direct CPU negative case (env=1, +0 hits, matches independent CPU reference).
        {
            ScopedDevice cpu_dev(mx::Device::cpu);
            Array raw_cpu(raw.data(), {rows, row_bytes}, mx::uint8);
            mx::eval(raw_cpu);
            const uint64_t c_cpu = vf::iq4_nl::dequantize_vec4_dispatch_count();
            Array out_cpu = vf::iq4_nl::dequantize_rows(raw_cpu);
            mx::eval(out_cpu);
            require(vf::iq4_nl::dequantize_vec4_dispatch_count() == c_cpu,
                    "iq4_nl CPU path must record 0 vec4 hits");
            require(memcmp_eq(out_cpu, ref_arr),
                    "iq4_nl CPU path matches independent CPU reference 0-ULP");
        }
    }

    // 5. 67 rows of 5 blocks fill five 256-thread groups and part of a sixth.
    {
        constexpr int many_rows = 67;
        std::vector<uint8_t> many_raw(static_cast<size_t>(many_rows * row_bytes));
        uint32_t state = 0x9e3779b9u;
        for (auto& byte : many_raw) {
            state = state * 1664525u + 1013904223u;
            byte = static_cast<uint8_t>(state >> 24);
        }
        for (size_t at = 1; at < many_raw.size(); at += vf::iq4_nl::block_bytes) {
            many_raw[at] &= 0xbfu; // Keep each half scale finite.
        }
        std::vector<mx::bfloat16_t> many_ref(static_cast<size_t>(many_rows * cols));
        for (int r = 0; r < many_rows; ++r) {
            vf::iq4_nl::dequantize_row_cpu(many_raw.data() + static_cast<size_t>(r) * row_bytes, cols,
                                           many_ref.data() + static_cast<size_t>(r) * cols);
        }
        Array many_in(many_raw.data(), {many_rows, row_bytes}, mx::uint8);
        Array many_ref_arr(many_ref.data(), {many_rows, cols}, mx::bfloat16);
        mx::eval({many_in, many_ref_arr});
        for (const bool fused : {false, true}) {
            ScopedEnv env("VESPERFORGE_IQ4_NL_VEC4", fused ? "1" : "0");
            const uint64_t c0 = vf::iq4_nl::dequantize_vec4_dispatch_count();
            Array out = vf::iq4_nl::dequantize_rows(many_in);
            mx::eval(out);
            require(vf::iq4_nl::dequantize_vec4_dispatch_count() == c0 + (fused ? 1u : 0u),
                    "iq4_nl 67-row vec4 hit count");
            require(memcmp_eq(out, many_ref_arr), "iq4_nl 67-row output matches CPU reference 0-ULP");
        }
    }

    // 6. Element counts past INT_MAX fail before any allocation.
    {
        constexpr int over = std::numeric_limits<int>::max() / vf::iq4_nl::block_elements + 1;
        const Array zero(static_cast<uint8_t>(0), mx::uint8);
        for (const mx::Shape& shape : {mx::Shape{1, over * vf::iq4_nl::block_bytes},
                                       mx::Shape{over, vf::iq4_nl::block_bytes}}) {
            bool threw = false;
            try {
                (void)vf::iq4_nl::dequantize_rows(mx::broadcast_to(zero, shape));
            } catch (const std::runtime_error&) {
                threw = true;
            }
            require(threw, "iq4_nl element count past INT_MAX must fail");
        }
    }
}

int main(int argc, char**) {
    try {
        mx::set_default_device(mx::Device::gpu);
        pinned_fd_aligned_nocache_parity();
        gguf_read_bounce_aligned_invariants();
        gguf_repack_aligned_nocache_parity();
        gguf_cache_load_skip_head_and_corrupt_order();
        uncached_writer_crosses_buffer_boundary();
        cache_save_snapshot_and_cancellation();
        skip_ple_rejects_invalid_cache_metadata();
        mxfp4_blocks();
        mxfp4_glm_nextn_alias();
        linear_blocks();
        superblocks();
        row_layouts();
        iq4_nl_lookup();
        iq4_nl_dequant_vec4_guards();
        embedding_stream_rows();
#ifdef VF_GGUF_TEST_ABI
        abi_cache();
#endif
        if (argc > 1 || !mx::metal::is_nax_available()) return 0;
        const auto stream = mx::new_stream(mx::Device::gpu);
        namespace gp = vf::glm_prefill_moe;
        require(vf::flash_prefill_moe::exact_probe(stream, 2048, 512, 32), "Flash split gate/up G32");
        require(vf::flash_prefill_seg::probe(gp::seg128, gp::seg128, 2048, 512, stream, 32, 32),
                "Flash segmented gate/up and down G32");
        require(gp::exact_probe(stream, 32), "GLM split gate/up G32");
        require(gp::seg_probe(gp::seg128, stream, 32), "GLM segmented gate/up and down G32");
        decode_moe();
        kda_projection();
        kda_temporal_pair();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL %s\n", error.what());
        return 1;
    }
}
