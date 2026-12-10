// Deterministic parity and mid-run live eviction tests for PLE/Engram and GLM streaming (GPU).
//
// c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//   native/deepseek41.cpp tests/native_engram_stream.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//   -framework Foundation -framework Metal -o target/native_engram_stream
// target/native_engram_stream

#include "text.cpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

const mlx::core::array& vf_vision_embedding_array(const void*) {
    throw std::logic_error("no vision embeddings in this test");
}

namespace {
namespace mx = mlx::core;
using vf::Array;
using vf::Quant;
using vf::Weights;

int failures = 0;

#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            ++failures;                                                      \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                 \
            std::printf(__VA_ARGS__);                                        \
            std::printf("\n");                                               \
        }                                                                    \
    } while (0)

uint64_t mismatches(const Array& actual, const Array& expected) {
    if (actual.shape() != expected.shape() || actual.dtype() != expected.dtype()) {
        return ~uint64_t{0};
    }
    auto a = mx::contiguous(actual);
    auto b = mx::contiguous(expected);
    mx::eval(a, b);
    const auto item = a.itemsize();
    const auto* ap = a.data<uint8_t>();
    const auto* bp = b.data<uint8_t>();
    if (std::memcmp(ap, bp, a.nbytes()) == 0) {
        return 0;
    }
    uint64_t count = 0;
    for (size_t offset = 0; offset < a.nbytes(); offset += item) {
        count += std::memcmp(ap + offset, bp + offset, item) != 0;
    }
    return count;
}

Array normal(const mx::Shape& shape, uint64_t seed, float scale, mx::Dtype dtype = mx::bfloat16) {
    auto x = mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed));
    x = mx::astype(x, dtype);
    mx::eval(x);
    return x;
}

void affine(Weights& w, const std::string& name, const mx::Shape& shape, int group, int bits,
            uint64_t seed, float scale = 0.02f) {
    auto dense = mx::random::normal(shape, mx::bfloat16, 0.0f, scale, mx::random::key(seed));
    auto packed = mx::quantize(dense, group, bits);
    mx::eval(packed);
    w.overrides.insert_or_assign(name, Quant{group, bits});
    w.tensors.insert_or_assign(name + ".weight", packed[0]);
    w.tensors.insert_or_assign(name + ".scales", packed[1]);
    w.tensors.insert_or_assign(name + ".biases", packed[2]);
}

void dense(Weights& w, const std::string& name, Array value) {
    w.tensors.insert_or_assign(name, std::move(value));
}

struct Geo {
    int hidden, rank, q_heads, value_heads, experts, top_k, inner, ple_width;
};

constexpr Geo a3b_geo{2048, 256, 16, 32, 256, 8, 512, 128};
constexpr uint32_t eos_token = 248046;

void hyper_connection(Weights& w, const std::string& prefix, const Geo& g, bool inject, uint64_t seed) {
    const int width = 4 * g.hidden;
    dense(w, prefix + ".hc_norm.weight", normal({width}, seed, 0.1f));
    affine(w, prefix + ".input_mix_weight_down", {g.rank, width}, 64, 8, seed + 1, 0.02f);
    affine(w, prefix + ".input_mix_weight_up", {width, g.rank}, 64, 8, seed + 2, 0.05f);
    if (inject) {
        affine(w, prefix + ".block_inject_weight", {4, width}, 64, 8, seed + 3, 0.02f);
    }
}

void moe_layer(Weights& w, const std::string& prefix, const Geo& g, uint64_t seed) {
    const auto mlp = prefix + ".mlp";
    dense(w, mlp + ".gate.weight", normal({g.experts, g.hidden}, seed, 0.03f));
    affine(w, mlp + ".switch_mlp.gate_proj", {g.experts, g.inner, g.hidden}, 64, 4, seed + 1);
    affine(w, mlp + ".switch_mlp.up_proj", {g.experts, g.inner, g.hidden}, 64, 4, seed + 2);
    affine(w, mlp + ".switch_mlp.down_proj", {g.experts, g.hidden, g.inner}, 64, 4, seed + 3);
    affine(w, mlp + ".shared_expert.gate_proj", {g.inner, g.hidden}, 128, 8, seed + 4);
    affine(w, mlp + ".shared_expert.up_proj", {g.inner, g.hidden}, 128, 8, seed + 5);
    affine(w, mlp + ".shared_expert.down_proj", {g.hidden, g.inner}, 128, 8, seed + 6);
    affine(w, mlp + ".shared_expert_gate", {1, g.hidden}, 64, 8, seed + 7, 0.05f);
}

void gdn_layer(Weights& w, const std::string& prefix, const Geo& g, uint64_t seed) {
    const auto name = prefix + ".linear_attn";
    const int value_width = g.value_heads * 128;
    const int channels = 2 * 16 * 128 + value_width;
    affine(w, name + ".in_proj_qkv", {channels, g.hidden}, 64, 8, seed);
    affine(w, name + ".in_proj_z", {value_width, g.hidden}, 64, 8, seed + 1);
    affine(w, name + ".in_proj_a", {g.value_heads, g.hidden}, 64, 8, seed + 2);
    affine(w, name + ".in_proj_b", {g.value_heads, g.hidden}, 64, 8, seed + 3);
    affine(w, name + ".out_proj", {g.hidden, value_width}, 64, 8, seed + 4);
    dense(w, name + ".conv1d.weight", normal({channels, 4, 1}, seed + 5, 0.3f));
    dense(w, name + ".A_log", normal({g.value_heads}, seed + 6, 0.5f, mx::float32));
    dense(w, name + ".dt_bias", normal({g.value_heads}, seed + 7, 0.5f));
    dense(w, name + ".norm.weight",
          mx::astype(mx::add(normal({128}, seed + 8, 0.1f), Array(1.0f)), mx::bfloat16));
}

void qsa_layer(Weights& w, const std::string& prefix, const Geo& g, uint64_t seed) {
    const auto name = prefix + ".self_attn";
    affine(w, name + ".q_proj", {2 * g.q_heads * 256, g.hidden}, 64, 8, seed);
    affine(w, name + ".k_proj", {512, g.hidden}, 64, 8, seed + 1);
    affine(w, name + ".v_proj", {512, g.hidden}, 64, 8, seed + 2);
    affine(w, name + ".o_proj", {g.hidden, g.q_heads * 256}, 64, 8, seed + 3);
    dense(w, name + ".q_norm.weight", normal({256}, seed + 4, 0.1f));
    dense(w, name + ".k_norm.weight", normal({256}, seed + 5, 0.1f));
    affine(w, name + ".indexer.index_qk_proj", {640, g.hidden}, 64, 8, seed + 6, 0.03f);
    dense(w, name + ".indexer.q_layernorm.weight", normal({128}, seed + 7, 0.1f));
    dense(w, name + ".indexer.k_layernorm.weight", normal({128}, seed + 8, 0.1f));
}

struct NocacheBacking {
    int fd = -1;
    uint64_t next_offset = 0;

    NocacheBacking() {
        char path[] = "/tmp/vf-engram-test-XXXXXX";
        fd = mkstemp(path);
        if (fd < 0) {
            throw std::runtime_error("mkstemp failed");
        }
        unlink(path);
#ifdef F_NOCACHE
        if (fcntl(fd, F_NOCACHE, 1) == -1) {
            close(fd);
            throw std::runtime_error("F_NOCACHE failed");
        }
#endif
    }

    ~NocacheBacking() {
        if (fd >= 0) {
            close(fd);
        }
    }

    NocacheBacking(const NocacheBacking&) = delete;
    NocacheBacking& operator=(const NocacheBacking&) = delete;

    uint64_t append_array(const Array& arr) {
        auto c = mx::contiguous(arr);
        mx::eval(c);
        const size_t nbytes = c.nbytes();
        const uint64_t offset = next_offset;
        const auto* ptr = c.data<uint8_t>();
        size_t written = 0;
        while (written < nbytes) {
            const ssize_t rc = pwrite(fd, ptr + written, nbytes - written,
                                      static_cast<off_t>(offset + written));
            if (rc <= 0) {
                throw std::runtime_error("pwrite failed");
            }
            written += static_cast<size_t>(rc);
        }
        next_offset += nbytes;
        return offset;
    }

    void pread_exact(uint64_t offset, uint8_t* dst, size_t nbytes) const {
        size_t read_total = 0;
        while (read_total < nbytes) {
            const ssize_t rc = pread(fd, dst + read_total, nbytes - read_total,
                                     static_cast<off_t>(offset + read_total));
            if (rc <= 0) {
                throw std::runtime_error("pread failed");
            }
            read_total += static_cast<size_t>(rc);
        }
    }
};

struct NocachePleTable {
    struct ShardOffsets {
        uint64_t weight = 0;
        uint64_t scales = 0;
        uint64_t biases = 0;
    };
    const NocacheBacking* backing = nullptr;
    size_t shard_rows = 0;
    size_t w_row_bytes = 0;
    size_t g_row_bytes = 0;
    std::array<ShardOffsets, vf::ple_detail::shards> offsets{};
    uint64_t pack_calls = 0;
    uint64_t prefetch_calls = 0;
};

bool nocache_ple_pack(const void* tables, const vf::ple_detail::Hash* hash,
                      const uint32_t* tokens, size_t count, uint32_t eos,
                      uint32_t* history_two, uint8_t* weight, uint8_t* scales,
                      uint8_t* biases) {
    auto* t = const_cast<NocachePleTable*>(static_cast<const NocachePleTable*>(tables));
    ++t->pack_calls;
    vf::ple_detail::HashTables ht{*hash, static_cast<int>(t->shard_rows)};
    std::array<uint32_t, 2> history{history_two[0], history_two[1]};
    size_t slot = 0;
    for (size_t idx = 0; idx < count; ++idx) {
        vf::ple_detail::hash_token(tokens[idx], eos, ht, history, [&](int32_t shard, int32_t row) {
            const auto& off = t->offsets[static_cast<size_t>(shard)];
            t->backing->pread_exact(off.weight + static_cast<size_t>(row) * t->w_row_bytes,
                                    weight + slot * t->w_row_bytes, t->w_row_bytes);
            if (t->g_row_bytes != 0) {
                t->backing->pread_exact(off.scales + static_cast<size_t>(row) * t->g_row_bytes,
                                        scales + slot * t->g_row_bytes, t->g_row_bytes);
                t->backing->pread_exact(off.biases + static_cast<size_t>(row) * t->g_row_bytes,
                                        biases + slot * t->g_row_bytes, t->g_row_bytes);
            }
            ++slot;
        });
    }
    history_two[0] = history[0];
    history_two[1] = history[1];
    return true;
}

void nocache_ple_prefetch(const void* tables, const vf::ple_detail::Hash*, const uint32_t*,
                          size_t, uint32_t, const uint32_t*) {
    auto* t = const_cast<NocachePleTable*>(static_cast<const NocachePleTable*>(tables));
    ++t->prefetch_calls;
}

void test_iq4_nl_streamed_embeddings() {
    using namespace vf::ple_detail;
    for (const int width : {128, 160}) {
        constexpr int rows = 16;
        const int row_bytes = width / vf::iq4_nl::block_elements * vf::iq4_nl::block_bytes;
        const std::string layer = "language_model.model.layers.0";
        const auto prefix = layer + ".ple.ple_embedding.ngram_embedding.shards.";
        vf::Model model(false, false);
        model.layers.push_back({layer, false, true});
        auto& weights = model.weights;
        NocacheBacking backing;
        NocachePleTable table;
        table.backing = &backing;
        table.shard_rows = rows;
        table.w_row_bytes = row_bytes;
        std::mt19937 rng(2026);
        std::vector<uint8_t> bytes(rows * row_bytes);
        for (int shard = 0; shard < shards; ++shard) {
            for (size_t i = 0; i < bytes.size(); i += vf::iq4_nl::block_bytes) {
                // Exercise positive and negative finite FP16 scales and all LUT entries.
                const uint16_t scale = (rng() & 0x83ff) | 0x2400;
                bytes[i] = static_cast<uint8_t>(scale);
                bytes[i + 1] = static_cast<uint8_t>(scale >> 8);
                for (int j = 2; j < vf::iq4_nl::block_bytes; ++j) {
                    bytes[i + j] = static_cast<uint8_t>(rng());
                }
            }
            auto key = prefix + std::to_string(shard);
            auto packed = Array(bytes.data(), {rows, row_bytes}, mx::uint8);
            table.offsets[shard].weight = backing.append_array(packed);
            weights.iq4_nl.insert(key);
            dense(weights, key + ".weight", std::move(packed));
        }
        constexpr auto encoding = vf::gguf::Encoding::iq4_nl;
        const MappedSource standalone{&table, rows, nocache_ple_pack, width, 0, 0, nullptr, encoding};
        HashTables hash{{{1000003, -2000029, 3000017}, {}, {}}, rows};
        for (int h = 0; h < heads; ++h) {
            hash.sizes[h] = 127;
            hash.offsets[h] = h * 127;
        }
        auto history = std::array<uint32_t, 2>{eos_token, eos_token};
        std::optional<HostShardCache> host;
        const std::array<uint32_t, 11> tokens{17, 89, eos_token, 42, 89, 5, 128, 77, 17, 40, 11};
        auto previous = history;
        const auto singleton = std::span(tokens).first(1);
        auto warm = host_packed_rows(weights, prefix, singleton, eos_token, hash, history, host);
        auto streamed = mapped_embeddings(standalone, singleton, eos_token, hash, previous);
        CHECK(warm && mismatches(*warm, streamed) == 0 && history == previous,
              "IQ4_NL %d first token differs", width);

        const auto pair = std::span(tokens).subspan(1, 2);
        const auto bulk = std::span(tokens).subspan(3);
        auto pair_ref = host_packed_rows(weights, prefix, pair, eos_token, hash, history, host);
        auto bulk_ref = embeddings(weights, prefix, bulk, eos_token, hash, history);
        // Evaluate the control before resident weights are removed.
        mx::eval(bulk_ref);
        const auto resident_bytes = static_cast<uint64_t>(shards) * rows * row_bytes;
        vf_text_set_ple_stream_layer(&model, 0, &table, rows, width, 0, 0, static_cast<uint32_t>(encoding),
                                     false, nocache_ple_pack, nullptr, false);
        char error[256]{};
        uint64_t freed = 0;
        CHECK(vf_text_evict_resident_tables(&model, &freed, error, sizeof(error)) == 0 &&
              freed == resident_bytes && vf_text_resident_table_bytes(&model) == 0,
              "IQ4_NL %d eviction failed: %s", width, error);

        auto streamed_pair = mapped_embeddings(model.ple_source(0), pair, eos_token, hash, previous);
        auto streamed_bulk = mapped_embeddings(model.ple_source(0), bulk, eos_token, hash, previous);
        CHECK(pair_ref && mismatches(*pair_ref, streamed_pair) == 0,
              "IQ4_NL %d verification pair differs", width);
        CHECK(mismatches(bulk_ref, streamed_bulk) == 0 && history == previous,
              "IQ4_NL %d prefill rows or history differ", width);
    }
}

void test_gguf_streamed_embeddings() {
    using namespace vf::ple_detail;
    using vf::gguf::Encoding;
    constexpr int width = 160;
    constexpr int rows = 16;
    const std::array<uint32_t, 5> tokens{0, 89, eos_token, 42, 11};
    HashTables hash{{{1000003, -2000029, 3000017}, {}, {}}, rows};
    for (int h = 0; h < heads; ++h) {
        hash.sizes[h] = 127;
        hash.offsets[h] = h * 127;
    }
    for (const auto encoding : {Encoding::q4_0, Encoding::q4_1, Encoding::q5_0,
                                Encoding::q5_1, Encoding::q8_0, Encoding::bf16, Encoding::f16}) {
        const auto layout = vf::gguf::layout(encoding);
        const int row_bytes = width / layout.columns * layout.bytes;
        std::vector<uint8_t> bytes(shards * rows * row_bytes);
        std::mt19937 rng(2026);
        const bool dense_encoding = layout.columns == 1;
        for (size_t i = 0; i < bytes.size(); i += layout.bytes) {
            if (encoding == Encoding::bf16) {
                const auto bits = static_cast<uint16_t>(i / 2);
                std::memcpy(bytes.data() + i, &bits, sizeof(bits));
                continue;
            }
            if (encoding == Encoding::f16) {
                const std::array<uint16_t, 8> values{
                    0, 0x8000, 1, 0x8001, 0x7c00, 0xfc00, 0x7e00,
                    uint16_t(0x3500 | (rng() & 0x800f)),
                };
                std::memcpy(bytes.data() + i, &values[(i / 2) % values.size()], sizeof(uint16_t));
                continue;
            }
            for (int j = 0; j < layout.bytes; ++j) {
                bytes[i + j] = static_cast<uint8_t>(rng());
            }
            bytes[i + 1] = (bytes[i + 1] & 0x83) | 0x24;
            if (encoding == Encoding::q4_1 || encoding == Encoding::q5_1) {
                bytes[i + 3] = (bytes[i + 3] & 0x83) | 0x24;
            }
        }
        NocacheBacking backing;
        const auto offset = backing.append_array(
            Array(bytes.data(), {shards * rows, row_bytes}, mx::uint8));
        NocachePleTable table;
        table.backing = &backing;
        table.shard_rows = rows;
        table.w_row_bytes = row_bytes;
        for (int shard = 0; shard < shards; ++shard) {
            table.offsets[shard].weight = offset + size_t(shard) * rows * row_bytes;
        }

        const mx::Shape shape{shards * rows, width};
        auto resident = vf::gguf::repack(backing.fd, offset, shape, shape, encoding, false);
        auto values = dense_encoding ? resident.weight
            : mx::dequantize(resident.weight, *resident.scales, *resident.biases, resident.group, resident.bits);
        const MappedSource source{&table, rows, nocache_ple_pack, width, 0, 0, nullptr, encoding};
        if (encoding == Encoding::bf16) {
            constexpr int rows_per_head = shards * rows / heads;
            HashTables sequential{{{1, 0, 0}, {}, {}}, rows};
            for (int head = 0; head < heads; ++head) {
                sequential.sizes[head] = rows_per_head;
                sequential.offsets[head] = head * rows_per_head;
            }
            std::array<uint32_t, rows_per_head> each_row{};
            for (int row = 0; row < rows_per_head; ++row) {
                each_row[row] = static_cast<uint32_t>(row);
            }
            auto history = std::array<uint32_t, 2>{eos_token, eos_token};
            auto actual = mapped_embeddings(source, each_row, eos_token, sequential, history);
            mx::eval(values, actual);
            CHECK(std::memcmp(values.data<uint8_t>(), bytes.data(), bytes.size()) == 0,
                  "resident BF16 GGUF changed source bits");
            const auto* mapped = actual.data<uint8_t>();
            bool identical = true;
            for (int row = 0; row < rows_per_head; ++row) {
                for (int head = 0; head < heads; ++head) {
                    const auto expected = (head * rows_per_head + row) * row_bytes;
                    const auto offset = (row * heads + head) * row_bytes;
                    identical &= std::memcmp(mapped + offset, bytes.data() + expected, row_bytes) == 0;
                }
            }
            CHECK(identical, "streamed BF16 GGUF changed source bits");
        }
        for (size_t count : {1u, 2u, 4u}) {
            const auto input = std::span(tokens).first(count);
            auto expected_history = std::array<uint32_t, 2>{eos_token, eos_token};
            auto history = expected_history;
            std::vector<int32_t> ids;
            for (const auto token : input) {
                hash_token(token, eos_token, hash, expected_history, [&](int32_t shard, int32_t row) {
                    ids.push_back(shard * rows + row);
                });
            }
            const auto indices = Array(ids.begin(), {int(ids.size())});
            const auto expected = mx::reshape(mx::take(mx::view(values, mx::uint16), indices, 0),
                                              {int(count), heads * width});
            const auto actual = mapped_embeddings(source, input, eos_token, hash, history);
            CHECK(mismatches(expected, mx::view(actual, mx::uint16)) == 0 && history == expected_history,
                  "GGUF type %d streamed PLE differs for %zu tokens", static_cast<int>(encoding), count);
        }
    }
}

uint64_t add_ple_layer(Weights& w, const std::string& prefix, const Geo& g, int group_size,
                       uint64_t seed, NocacheBacking* backing, NocachePleTable* stream_out,
                       bool f16_scales) {
    const auto ple = prefix + ".ple.";
    const int width = 4 * g.hidden;
    affine(w, ple + "key_proj", {width, g.hidden}, 64, 8, seed);
    affine(w, ple + "value_proj", {g.hidden, g.hidden}, 64, 8, seed + 1);
    for (const auto* leaf : {"norm_key.weight", "norm_query.weight", "norm_conv.weight"}) {
        dense(w, ple + leaf, normal({width}, seed + 2, 0.1f));
        ++seed;
    }
    dense(w, ple + "conv1d.weight", normal({width, 4, 1}, seed + 5, 0.3f));
    const auto embedding = ple + "ple_embedding";
    const int64_t multipliers[] = {1000003, 2000029, 3000017};
    std::vector<int64_t> sizes, offsets;
    int64_t rows = 0;
    for (int head = 0; head < 16; ++head) {
        sizes.push_back(997 + 13 * head);
        offsets.push_back(rows);
        rows += sizes.back();
    }
    dense(w, embedding + ".layer_multipliers", Array(multipliers, {3}, mx::int64));
    dense(w, embedding + ".ngram_heads_vocab_sizes", Array(sizes.data(), {16}, mx::int64));
    dense(w, embedding + ".ngram_heads_offsets", Array(offsets.data(), {16}, mx::int64));
    dense(w, embedding + ".weight_scale", Array(1.0f, mx::bfloat16));
    const int64_t div = g.ple_width == 128 ? 512 : 128;
    const int shard_rows = static_cast<int>(((rows + div - 1) / div * div) / 128);
    uint64_t total_bytes = 0;
    if (stream_out) {
        stream_out->backing = backing;
        stream_out->shard_rows = static_cast<size_t>(shard_rows);
        stream_out->w_row_bytes = static_cast<size_t>(g.ple_width * 4 / 32) * sizeof(uint32_t);
        stream_out->g_row_bytes = static_cast<size_t>(g.ple_width / group_size) * sizeof(uint16_t);
    }
    for (int shard = 0; shard < 128; ++shard) {
        const auto name = embedding + ".ngram_embedding.shards." + std::to_string(shard);
        affine(w, name, {shard_rows, g.ple_width}, group_size, 4, seed + 100 + shard, 0.5f);
        const auto& wt = w.get(name + ".weight");
        auto st = w.get(name + ".scales");
        auto bt = w.get(name + ".biases");
        if (f16_scales) {
            // The file keeps FP16 groups. The resident load casts them to BF16.
            st = mx::astype(st, mx::float16);
            bt = mx::astype(bt, mx::float16);
            mx::eval(st, bt);
            w.tensors.insert_or_assign(name + ".scales", vf::ingest_tensor(st));
            w.tensors.insert_or_assign(name + ".biases", vf::ingest_tensor(bt));
        }
        total_bytes += wt.nbytes() + st.nbytes() + bt.nbytes();
        if (backing && stream_out) {
            stream_out->offsets[static_cast<size_t>(shard)] = {
                backing->append_array(wt),
                backing->append_array(st),
                backing->append_array(bt),
            };
        }
    }
    return total_bytes;
}

void mtp_head(Weights& w, const Geo& g, uint64_t seed) {
    affine(w, "mtp.fc_embedding", {g.hidden, g.hidden}, 64, 8, seed);
    affine(w, "mtp.fc_hidden", {g.hidden, g.hidden}, 64, 8, seed + 1);
    dense(w, "mtp.pre_fc_norm_embedding.weight", normal({g.hidden}, seed + 2, 0.1f));
    dense(w, "mtp.pre_fc_norm_hidden.weight", normal({4 * g.hidden}, seed + 3, 0.1f));
    hyper_connection(w, "mtp.hyper_connection_mixer", g, false, seed + 10);
    hyper_connection(w, "mtp.layers.0.attn_hyper_connection", g, true, seed + 20);
    hyper_connection(w, "mtp.layers.0.mlp_hyper_connection", g, true, seed + 30);
    qsa_layer(w, "mtp.layers.0", g, seed + 40);
    moe_layer(w, "mtp.layers.0", g, seed + 60);
}

// Which PLE layers bind a disk stream, and how.
struct PleStreams {
    std::span<const int> layers;
    bool f16_scales = false;
    bool active = false;
};

// `ple_bytes_out` receives the resident bytes of the streamed layers.
void build_flash_model(vf::Model& model, const Geo& g, std::span<const int> ple_layers,
                       int ple_group_size, NocacheBacking* backing,
                       std::vector<std::unique_ptr<NocachePleTable>>* tables_out,
                       uint64_t* ple_bytes_out, PleStreams streams = {}) {
    if (streams.layers.empty()) {
        streams.layers = ple_layers;
    }
    model.eos = eos_token;
    model.top_k = g.top_k;
    model.normalize_top_k = true;
    model.flash_geom = vf::FlashGeometry::qwen4_a3b();
    model.flash_geom.top_k = g.top_k;
    model.flash_mtp_experts = g.experts;
    model.flash_mtp_top_k = g.top_k;
    model.mtp_requested = true;
    model.scoped_batch_defaults = true;
    model.weights.pair_exact_four = true;
    model.weights.defaults = {64, 4};

    auto& w = model.weights;
    affine(w, vf::embedding_name, {vf::vocabulary, g.hidden}, 64, 8, 11, 1.0f);
    affine(w, vf::head_name, {vf::vocabulary, g.hidden}, 64, 6, 12, 0.03f);
    hyper_connection(w, vf::mixer_name, g, false, 20);
    uint64_t ple_bytes = 0;
    for (int i = 0; i < 4; ++i) {
        const auto prefix = "language_model.model.layers." + std::to_string(i);
        const bool is_linear = (i % 4 != 3);
        const bool has_ple = std::find(ple_layers.begin(), ple_layers.end(), i) != ple_layers.end();
        model.layers.push_back({prefix, is_linear, has_ple});
        const uint64_t seed = 1000 + 100 * i;
        hyper_connection(w, prefix + ".attn_hyper_connection", g, true, seed);
        hyper_connection(w, prefix + ".mlp_hyper_connection", g, true, seed + 10);
        if (is_linear) {
            gdn_layer(w, prefix, g, seed + 20);
        } else {
            qsa_layer(w, prefix, g, seed + 20);
        }
        if (has_ple) {
            std::unique_ptr<NocachePleTable> table;
            if (backing && tables_out &&
                std::find(streams.layers.begin(), streams.layers.end(), i) != streams.layers.end()) {
                table = std::make_unique<NocachePleTable>();
            }
            const auto bytes = add_ple_layer(w, prefix, g, ple_group_size, seed + 40, backing, table.get(),
                                             streams.f16_scales);
            if (table) {
                ple_bytes += bytes;
                vf_text_set_ple_stream_layer(&model, static_cast<size_t>(i), table.get(),
                                             table->shard_rows, g.ple_width, ple_group_size, 4, UINT32_MAX,
                                             streams.f16_scales, nocache_ple_pack, nocache_ple_prefetch,
                                             streams.active);
                tables_out->push_back(std::move(table));
            }
        }
        moe_layer(w, prefix, g, seed + 60);
    }
    mtp_head(w, g, 9000);
    if (ple_bytes_out) {
        *ple_bytes_out = ple_bytes;
    }
    char err[256]{};
    if (vf_text_model_check(&model, err, sizeof(err)) != 0) {
        throw std::runtime_error(std::string("model check failed: ") + err);
    }
}

void run_prefill_chunk(vf::Session& session, std::span<const uint32_t> tokens, int32_t start_pos,
                       std::vector<float>& logits, uint32_t& next_token) {
    std::vector<int32_t> pos;
    pos.reserve(tokens.size() * 3);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int32_t p = start_pos + static_cast<int32_t>(i);
        pos.insert(pos.end(), 3, p);
    }
    vf::forward(session, tokens, pos.data(), {}, logits, vf::vocabulary, &next_token, false, false);
}

void test_mid_run_ple_eviction(int ple_group_size, std::span<const int> ple_layers,
                               const char* label) {
    std::printf("== Mid-run PLE live eviction (%s)\n", label);
    auto control = std::make_unique<vf::Model>(false, false);
    auto evictable = std::make_unique<vf::Model>(false, false);
    NocacheBacking backing;
    std::vector<std::unique_ptr<NocachePleTable>> stream_tables;
    uint64_t expected_ple_bytes = 0;

    build_flash_model(*control, a3b_geo, ple_layers, ple_group_size, nullptr, nullptr, nullptr);
    build_flash_model(*evictable, a3b_geo, ple_layers, ple_group_size, &backing, &stream_tables,
                      &expected_ple_bytes);

    CHECK(vf_text_resident_table_bytes(evictable.get()) == expected_ple_bytes,
          "%s: resident bytes before eviction mismatch", label);
    CHECK(!evictable->ple_source(ple_layers[0]), "%s: stream must start inactive", label);

    std::vector<uint32_t> prompt1(128), prompt2(128);
    for (size_t i = 0; i < 128; ++i) {
        prompt1[i] = static_cast<uint32_t>((i * 41 + 17) % 248000);
        prompt2[i] = static_cast<uint32_t>((i * 53 + 91) % 248000);
    }
    prompt2[37] = eos_token;

    std::array<std::unique_ptr<vf::Session>, 4> ctrl_sessions;
    std::array<std::unique_ptr<vf::Session>, 4> evict_sessions;
    for (int lane = 0; lane < 4; ++lane) {
        ctrl_sessions[lane] = std::make_unique<vf::Session>(*control, 1024);
        evict_sessions[lane] = std::make_unique<vf::Session>(*evictable, 1024);
        ctrl_sessions[lane]->flash_mtp.emplace(1024);
        evict_sessions[lane]->flash_mtp.emplace(1024);
    }

    // Phase 1 (Resident): prefill first chunk + single-lane decode so HostShardCache caches raw pointers
    // while keeping every session's MTP timeline intact.
    std::vector<float> logits_c(vf::vocabulary), logits_e(vf::vocabulary);
    std::array<uint32_t, 4> seed_c{}, seed_e{};
    for (int lane = 0; lane < 4; ++lane) {
        std::vector<uint32_t> p = prompt1;
        p[0] = static_cast<uint32_t>(100 + lane * 17);
        run_prefill_chunk(*ctrl_sessions[lane], p, 0, logits_c, seed_c[lane]);
        run_prefill_chunk(*evict_sessions[lane], p, 0, logits_e, seed_e[lane]);
        CHECK(seed_c[lane] == seed_e[lane], "%s: phase1 seed mismatch lane %d", label, lane);
    }
    for (int step = 0; step < 2; ++step) {
        const int32_t pos = 128 + step;
        const int32_t p3[3]{pos, pos, pos};
        for (int lane = 0; lane < 4; ++lane) {
            vf::forward(*ctrl_sessions[lane], {&seed_c[lane], 1}, p3, {}, logits_c, vf::vocabulary,
                        &seed_c[lane], true);
            vf::forward(*evict_sessions[lane], {&seed_e[lane], 1}, p3, {}, logits_e, vf::vocabulary,
                        &seed_e[lane], true);
            CHECK(seed_c[lane] == seed_e[lane], "%s: phase1 decode mismatch lane %d", label, lane);
        }
    }
    for (int ply : ple_layers) {
        CHECK(evict_sessions[0]->layers[ply].ple.host_shards.has_value(),
              "%s: HostShardCache should be populated before eviction", label);
    }

    // Mid-run live eviction while all 4 sessions hold active KV, recurrent state, and HostShardCache.
    uint64_t freed_bytes = 0;
    char err[256]{};
    const int rc = vf_text_evict_resident_tables(evictable.get(), &freed_bytes, err, sizeof(err));
    CHECK(rc == 0, "%s: eviction failed: %s", label, err);
    CHECK(freed_bytes == expected_ple_bytes, "%s: freed bytes mismatch", label);
    CHECK(vf_text_resident_table_bytes(evictable.get()) == 0, "%s: resident bytes remain", label);
    CHECK(evictable->weights.resident_ple_epoch == 1, "%s: epoch did not advance", label);
    for (int ply : ple_layers) {
        CHECK(bool(evictable->ple_source(ply)), "%s: stream source inactive after eviction", label);
    }

    // Phase 2: continue prefilling second chunk (with EOS inside), W=1 decode, MTP verify,
    // W=2 batch MTP verify, and W=4 batch decode.
    for (int lane = 0; lane < 4; ++lane) {
        run_prefill_chunk(*ctrl_sessions[lane], prompt2, 130, logits_c, seed_c[lane]);
        run_prefill_chunk(*evict_sessions[lane], prompt2, 130, logits_e, seed_e[lane]);
        CHECK(seed_c[lane] == seed_e[lane], "%s: phase2 prefill token mismatch lane %d", label, lane);
        CHECK(std::memcmp(logits_c.data(), logits_e.data(), logits_c.size() * sizeof(float)) == 0,
              "%s: phase2 prefill logits differ at 0-ULP lane %d", label, lane);
    }

    // Single-lane decode after eviction (triggers async prefetch + HostShardCache epoch invalidation).
    for (int step = 0; step < 3; ++step) {
        const int32_t pos = 258 + step;
        const int32_t p3[3]{pos, pos, pos};
        vf::forward(*ctrl_sessions[0], {&seed_c[0], 1}, p3, {}, logits_c, vf::vocabulary, &seed_c[0], true);
        vf::forward(*evict_sessions[0], {&seed_e[0], 1}, p3, {}, logits_e, vf::vocabulary, &seed_e[0], true);
        CHECK(seed_c[0] == seed_e[0], "%s: post-eviction W=1 decode mismatch step %d", label, step);
        CHECK(std::memcmp(logits_c.data(), logits_e.data(), logits_c.size() * sizeof(float)) == 0,
              "%s: post-eviction W=1 logits differ step %d", label, step);
    }

    // Single-lane MTP verification after eviction on lane 0.
    const uint32_t draft_c = vf::flash_mtp_draft(*ctrl_sessions[0], seed_c[0]);
    const uint32_t draft_e = vf::flash_mtp_draft(*evict_sessions[0], seed_e[0]);
    CHECK(draft_c == draft_e, "%s: post-eviction MTP draft mismatch", label);
    vf::MtpStep step_c{}, step_e{};
    std::vector<float> mtp_lc(2 * vf::vocabulary), mtp_le(2 * vf::vocabulary);
    vf::verify_flash_mtp2(*ctrl_sessions[0], seed_c[0], draft_c, 261, step_c, mtp_lc);
    vf::verify_flash_mtp2(*evict_sessions[0], seed_e[0], draft_e, 261, step_e, mtp_le);
    CHECK(step_c.count == step_e.count && step_c.tokens[0] == step_e.tokens[0] &&
          step_c.tokens[1] == step_e.tokens[1] && step_c.draft == step_e.draft,
          "%s: post-eviction MTP verify step mismatch", label);
    CHECK(std::memcmp(mtp_lc.data(), mtp_le.data(), mtp_lc.size() * sizeof(float)) == 0,
          "%s: post-eviction MTP verify logits differ", label);

    // W=2 batch MTP verification on lanes 1 and 2 after eviction.
    const uint32_t d1_c = vf::flash_mtp_draft(*ctrl_sessions[1], seed_c[1]);
    const uint32_t d1_e = vf::flash_mtp_draft(*evict_sessions[1], seed_e[1]);
    const uint32_t d2_c = vf::flash_mtp_draft(*ctrl_sessions[2], seed_c[2]);
    const uint32_t d2_e = vf::flash_mtp_draft(*evict_sessions[2], seed_e[2]);
    CHECK(d1_c == d1_e && d2_c == d2_e, "%s: post-eviction W=2 MTP draft mismatch", label);
    std::array<vf::MtpLane, 2> mtp_clanes{
        vf::MtpLane{ctrl_sessions[1].get(), seed_c[1], d1_c, 258},
        vf::MtpLane{ctrl_sessions[2].get(), seed_c[2], d2_c, 258},
    };
    std::array<vf::MtpLane, 2> mtp_elanes{
        vf::MtpLane{evict_sessions[1].get(), seed_e[1], d1_e, 258},
        vf::MtpLane{evict_sessions[2].get(), seed_e[2], d2_e, 258},
    };
    std::array<vf::MtpStep, 2> mtp_out_c{}, mtp_out_e{};
    vf::verify_flash_mtp_lanes(mtp_clanes, mtp_out_c);
    vf::verify_flash_mtp_lanes(mtp_elanes, mtp_out_e);
    for (int l = 0; l < 2; ++l) {
        CHECK(mtp_out_c[l].count == mtp_out_e[l].count &&
              mtp_out_c[l].tokens[0] == mtp_out_e[l].tokens[0] &&
              mtp_out_c[l].tokens[1] == mtp_out_e[l].tokens[1] &&
              mtp_out_c[l].draft == mtp_out_e[l].draft,
              "%s: post-eviction W=2 MTP batch mismatch lane %d", label, l);
    }

    // W=4 batch decode after eviction on lanes 0..3.
    const int32_t pos0 = 261 + static_cast<int32_t>(step_c.count);
    const int32_t pos1 = 258 + static_cast<int32_t>(mtp_out_c[0].count);
    const int32_t pos2 = 258 + static_cast<int32_t>(mtp_out_c[1].count);
    seed_c[0] = step_c.tokens[step_c.count - 1];
    seed_e[0] = step_e.tokens[step_e.count - 1];
    seed_c[1] = mtp_out_c[0].tokens[mtp_out_c[0].count - 1];
    seed_e[1] = mtp_out_e[0].tokens[mtp_out_e[0].count - 1];
    seed_c[2] = mtp_out_c[1].tokens[mtp_out_c[1].count - 1];
    seed_e[2] = mtp_out_e[1].tokens[mtp_out_e[1].count - 1];
    for (int step = 0; step < 2; ++step) {
        const std::array<int32_t, 4> base_pos{pos0, pos1, pos2, 258};
        std::array<vf::DecodeLane, 4> clanes{}, elanes{};
        for (int lane = 0; lane < 4; ++lane) {
            clanes[lane] = {ctrl_sessions[lane].get(), seed_c[lane], base_pos[lane] + step};
            elanes[lane] = {evict_sessions[lane].get(), seed_e[lane], base_pos[lane] + step};
        }
        std::array<uint32_t, 4> next_c{}, next_e{};
        vf::decode_lanes(clanes, next_c, {});
        vf::decode_lanes(elanes, next_e, {});
        CHECK(next_c == next_e, "%s: post-eviction W=4 batch decode mismatch step %d", label, step);
        seed_c = next_c;
        seed_e = next_e;
    }

    for (const auto& t : stream_tables) {
        CHECK(t->pack_calls > 0, "%s: F_NOCACHE stream pack was not called", label);
        CHECK(t->prefetch_calls > 0, "%s: F_NOCACHE stream prefetch was not called", label);
    }
}

// Layer 1 streams FP16 groups from disk and layer 2 stays resident. Neither layer may read
// the other's table, and eviction must free only the streamed layer.
void test_partial_ple_streaming(bool active) {
    const char* label = active ? "streamed at load" : "evicted mid-run";
    std::printf("== Partial PLE streaming, one streamed and one resident layer (%s)\n", label);
    const std::array<int, 2> ple_layers{1, 2};
    const std::array<int, 1> streamed{1};
    auto control = std::make_unique<vf::Model>(false, false);
    auto subject = std::make_unique<vf::Model>(false, false);
    NocacheBacking backing;
    std::vector<std::unique_ptr<NocachePleTable>> tables;
    uint64_t streamed_bytes = 0;
    build_flash_model(*control, a3b_geo, ple_layers, 32, nullptr, nullptr, nullptr, {streamed, true, false});
    build_flash_model(*subject, a3b_geo, ple_layers, 32, &backing, &tables, &streamed_bytes,
                      {streamed, true, active});
    const auto resident_key = subject->layers[2].prefix + ".ple.ple_embedding.ngram_embedding.shards.0.weight";
    CHECK(streamed_bytes > 0 && vf_text_resident_table_bytes(subject.get()) == streamed_bytes,
          "%s: resident table bytes must count only the streamed layer", label);
    CHECK(bool(subject->ple_source(1)) == active && !subject->ple_source(2),
          "%s: stream sources before eviction", label);

    std::vector<uint32_t> prompt(64);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<uint32_t>((i * 37 + 11) % 248000);
    }
    vf::Session ctrl(*control, 1024);
    vf::Session subj(*subject, 1024);
    ctrl.flash_mtp.emplace(1024);
    subj.flash_mtp.emplace(1024);
    std::vector<float> logits_c(vf::vocabulary), logits_e(vf::vocabulary);
    uint32_t next_c = 0, next_e = 0;
    int32_t pos = 0;
    const auto compare = [&](const char* phase) {
        CHECK(next_c == next_e && std::memcmp(logits_c.data(), logits_e.data(),
                                              logits_c.size() * sizeof(float)) == 0,
              "%s: %s logits differ at 0-ULP", label, phase);
    };
    const auto decode = [&](const char* phase) {
        for (int step = 0; step < 2; ++step, ++pos) {
            const int32_t p3[3]{pos, pos, pos};
            vf::forward(ctrl, {&next_c, 1}, p3, {}, logits_c, vf::vocabulary, &next_c, true);
            vf::forward(subj, {&next_e, 1}, p3, {}, logits_e, vf::vocabulary, &next_e, true);
            compare(phase);
        }
    };
    run_prefill_chunk(ctrl, prompt, pos, logits_c, next_c);
    run_prefill_chunk(subj, prompt, pos, logits_e, next_e);
    pos += static_cast<int32_t>(prompt.size());
    compare("first prefill");
    decode("first decode");

    if (!active) {
        uint64_t freed = 0;
        char err[256]{};
        CHECK(vf_text_evict_resident_tables(subject.get(), &freed, err, sizeof(err)) == 0,
              "%s: eviction failed: %s", label, err);
        CHECK(freed == streamed_bytes && vf_text_resident_table_bytes(subject.get()) == 0,
              "%s: eviction must free exactly the streamed layer", label);
        CHECK(bool(subject->ple_source(1)) && !subject->ple_source(2),
              "%s: stream sources after eviction", label);
    }
    CHECK(subject->weights.has(resident_key), "%s: the resident layer lost its table", label);

    for (auto& token : prompt) {
        token = (token * 7 + 3) % 248000;
    }
    run_prefill_chunk(ctrl, prompt, pos, logits_c, next_c);
    run_prefill_chunk(subj, prompt, pos, logits_e, next_e);
    pos += static_cast<int32_t>(prompt.size());
    compare("second prefill");
    decode("second decode");
    CHECK(tables[0]->pack_calls > 0, "%s: the streamed layer never read its table", label);
}

struct NocacheGlmSource {
    const NocacheBacking* backing = nullptr;
    uint64_t w_off = 0;
    uint64_t s_off = 0;
    uint64_t b_off = 0;
    uint64_t calls = 0;
};

bool nocache_glm_lookup(const void* tables, const uint32_t* tokens, size_t count,
                        uint8_t* weight, uint8_t* scales, uint8_t* biases) {
    auto* src = const_cast<NocacheGlmSource*>(static_cast<const NocacheGlmSource*>(tables));
    ++src->calls;
    constexpr size_t w_bytes = 1024 * sizeof(uint32_t);
    constexpr size_t g_bytes = 64 * sizeof(uint16_t);
    for (size_t i = 0; i < count; ++i) {
        const size_t row = tokens[i];
        src->backing->pread_exact(src->w_off + row * w_bytes, weight + i * w_bytes, w_bytes);
        src->backing->pread_exact(src->s_off + row * g_bytes, scales + i * g_bytes, g_bytes);
        src->backing->pread_exact(src->b_off + row * g_bytes, biases + i * g_bytes, g_bytes);
    }
    return true;
}

void test_glm_embed_mid_run_eviction() {
    std::printf("== Mid-run GLM embed_tokens live eviction (Q8_g64)\n");
    constexpr int vocab = 256;
    constexpr int hidden = 4096;
    auto control = std::make_unique<vf::Model>(false, false);
    auto evictable = std::make_unique<vf::Model>(false, false);
    control->glm.emplace();
    evictable->glm.emplace();
    control->weights.defaults = {64, 8};
    evictable->weights.defaults = {64, 8};

    const auto name = std::string(vf::glm53::trunk) + "embed_tokens";
    affine(control->weights, name, {vocab, hidden}, 64, 8, 7001, 0.5f);
    affine(evictable->weights, name, {vocab, hidden}, 64, 8, 7001, 0.5f);

    NocacheBacking backing;
    NocacheGlmSource stream{
        &backing,
        backing.append_array(evictable->weights.get(name + ".weight")),
        backing.append_array(evictable->weights.get(name + ".scales")),
        backing.append_array(evictable->weights.get(name + ".biases")),
        0,
    };
    vf_glm_set_stream_embedding(evictable.get(), &stream, nocache_glm_lookup, false);
    const uint64_t expected_bytes = evictable->weights.get(name + ".weight").nbytes() +
                                    evictable->weights.get(name + ".scales").nbytes() +
                                    evictable->weights.get(name + ".biases").nbytes();
    CHECK(vf_text_resident_table_bytes(evictable.get()) == expected_bytes,
          "GLM resident embed bytes mismatch");

    // Phase 1: Resident lookup.
    const std::array<uint32_t, 4> p1{0, 17, 255, 17};
    CHECK(mismatches(vf::glm_embedding(*evictable, p1), vf::glm_embedding(*control, p1)) == 0,
          "GLM resident lookup mismatch");
    CHECK(stream.calls == 0, "GLM stream should stay inactive before eviction");

    // Evict mid-run.
    uint64_t freed = 0;
    char err[256]{};
    CHECK(vf_text_evict_resident_tables(evictable.get(), &freed, err, sizeof(err)) == 0,
          "GLM eviction failed: %s", err);
    CHECK(freed == expected_bytes, "GLM freed bytes mismatch");
    CHECK(vf_text_resident_table_bytes(evictable.get()) == 0, "GLM embed bytes remain resident");

    // Phase 2: Streamed F_NOCACHE lookup (1-token decode, duplicate batch, and prefill chunk).
    const std::array<uint32_t, 1> d1{42};
    CHECK(mismatches(vf::glm_embedding(*evictable, d1), vf::glm_embedding(*control, d1)) == 0,
          "GLM post-eviction decode lookup differs");
    std::vector<uint32_t> chunk(512);
    for (size_t i = 0; i < chunk.size(); ++i) {
        chunk[i] = static_cast<uint32_t>((i * 29 + 5) % vocab);
    }
    CHECK(mismatches(vf::glm_embedding(*evictable, chunk), vf::glm_embedding(*control, chunk)) == 0,
          "GLM post-eviction prefill lookup differs");
    CHECK(stream.calls == 2, "GLM stream callback not invoked");
}

}  // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    const std::array<int, 1> single_ple{1};
    const std::array<int, 2> multi_ple{1, 2};
    test_iq4_nl_streamed_embeddings();
    test_gguf_streamed_embeddings();
    test_mid_run_ple_eviction(32, single_ple, "Q4_g32 single PLE");
    test_mid_run_ple_eviction(64, multi_ple, "Q4_g64 multi-layer Engram");
    test_partial_ple_streaming(false);
    test_partial_ple_streaming(true);
    test_glm_embed_mid_run_eviction();
    if (failures == 0) {
        std::printf("PASS: all Engram/PLE and GLM streaming + live eviction checks passed at 0-ULP\n");
    }
    return failures == 0 ? 0 : 1;
}
