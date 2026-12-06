// Qwen4-35B-A3B and Flash-Next decode and prefill work, on synthetic
// tensors at the real widths (GPU).
//
//   bench [--layers L] [--ctx N] [--ticks T]   decode tick time at widths 1, 2 and 4
//     (any mode) [--pattern GGGQ] [--ple-layer 1]: layer kinds cycle through the pattern
//     (G GDN, Q QSA); --ple-layer -1 drops the PLE layer. Per-kind costs: --pattern G / Q.
//   bench-mtp [--layers L] [--ctx N] [--ticks T]  batched MTP verification step time, W = 1, 2, 4
//   mtp-nonfinite [--layers L] [--ctx N]        non-finite lane rollback and sibling isolation
//   mtp [--layers L] [--ctx N]                 batched MTP verification == one-lane verification
//   qsa [--layers L] [--ctx N]                 cross-lane sparse QSA decode == one-lane (kernels + ticks)
//   seg [--geometry a3b|80b]                   NAX prefill MoE shared-tile route == stock (M5)
//   qmv [--ticks T]                             row-exact QMV tile shapes: 0-ULP and timing
//
// c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//   tests/native_flash_batch_mtp.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//   -framework Foundation -framework Metal -o target/native_flash_batch_mtp

#include "text.cpp"

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <sys/wait.h>
#include <vector>

// text.cpp reads image rows through the vision library; this test feeds text only.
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

float max_abs_diff(const Array& a, const Array& b) {
    auto d = mx::max(mx::abs(mx::astype(a, mx::float32) - mx::astype(b, mx::float32)));
    mx::eval(d);
    return d.item<float>();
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
    bool a3b;
};

Geo geometry(const std::string& name) {
    if (name == "80b") {
        return {2560, 320, 24, 48, 512, 10, 640, 160, false};
    }
    return {2048, 256, 16, 32, 256, 8, 512, 128, true};
}

// ----------------------------------------------------------------------------------------
// Tensors of one Flash layer, the mixer and the MTP head (oQ4e-mtp precision layout).

void hyper_connection(Weights& w, const std::string& prefix, const Geo& g, bool inject, uint64_t seed) {
    const int width = 4 * g.hidden;
    dense(w, prefix + ".hc_norm.weight", normal({width}, seed, 0.1f));
    affine(w, prefix + ".input_mix_weight_down", {g.rank, width}, 64, 8, seed + 1, 0.02f);
    affine(w, prefix + ".input_mix_weight_up", {width, g.rank}, 64, 8, seed + 2, 0.05f);
    if (inject) {
        affine(w, prefix + ".block_inject_weight", {4, width}, 64, 8, seed + 3, 0.02f);
    }
}

void moe_layer(Weights& w, const std::string& prefix, const Geo& g, int shared_group, uint64_t seed) {
    const auto mlp = prefix + ".mlp";
    dense(w, mlp + ".gate.weight", normal({g.experts, g.hidden}, seed, 0.03f));
    affine(w, mlp + ".switch_mlp.gate_proj", {g.experts, g.inner, g.hidden}, 64, 4, seed + 1);
    affine(w, mlp + ".switch_mlp.up_proj", {g.experts, g.inner, g.hidden}, 64, 4, seed + 2);
    affine(w, mlp + ".switch_mlp.down_proj", {g.experts, g.hidden, g.inner}, 64, 4, seed + 3);
    affine(w, mlp + ".shared_expert.gate_proj", {g.inner, g.hidden}, shared_group, 8, seed + 4);
    affine(w, mlp + ".shared_expert.up_proj", {g.inner, g.hidden}, shared_group, 8, seed + 5);
    affine(w, mlp + ".shared_expert.down_proj", {g.hidden, g.inner}, shared_group, 8, seed + 6);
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
    dense(w, name + ".norm.weight", mx::astype(mx::add(normal({128}, seed + 8, 0.1f), Array(1.0f)),
                                               mx::bfloat16));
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

// PLE n-gram tables: 16 heads with small vocabularies (the shard layout of the checkpoint,
// [rows, head_width] Q4_g32 per shard, with fewer rows).
void ple_layer(Weights& w, const std::string& prefix, const Geo& g, uint64_t seed) {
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
    for (int shard = 0; shard < 128; ++shard) {
        affine(w, embedding + ".ngram_embedding.shards." + std::to_string(shard),
               {shard_rows, g.ple_width}, 32, 4, seed + 100 + shard, 0.5f);
    }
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
    moe_layer(w, "mtp.layers.0", g, 128, seed + 60);
}

int trunk_layers = 8;
// Layer kinds cycle through `layer_pattern` (G: GDN, Q: QSA); `ple_index` < 0 drops PLE.
std::string layer_pattern = "GGGQ";
int ple_index = 1;
bool is_qsa(int i) { return layer_pattern[i % layer_pattern.size()] == 'Q'; }
constexpr uint32_t eos_token = 248046;

void build_model(vf::Model& model, const Geo& g) {
    auto& w = model.weights;
    affine(w, vf::embedding_name, {vf::vocabulary, g.hidden}, 64, 8, 11, 1.0f);
    affine(w, vf::head_name, {vf::vocabulary, g.hidden}, 64, 6, 12, 0.03f);
    hyper_connection(w, vf::mixer_name, g, false, 20);
    for (int i = 0; i < trunk_layers; ++i) {
        const auto prefix = "language_model.model.layers." + std::to_string(i);
        const uint64_t seed = 1000 + 100 * i;
        hyper_connection(w, prefix + ".attn_hyper_connection", g, true, seed);
        hyper_connection(w, prefix + ".mlp_hyper_connection", g, true, seed + 10);
        if (is_qsa(i)) {
            qsa_layer(w, prefix, g, seed + 20);
        } else {
            gdn_layer(w, prefix, g, seed + 20);
        }
        if (i == ple_index) {
            ple_layer(w, prefix, g, seed + 40);
        }
        moe_layer(w, prefix, g, 128, seed + 60);
    }
    mtp_head(w, g, 9000);
}
std::vector<uint32_t> prompt(int length, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint32_t> ids(length);
    for (auto& id : ids) {
        id = rng() % 248000;
    }
    ids[length / 3] = eos_token;  // PLE history resets inside the prompt.
    return ids;
}

std::vector<int32_t> positions(int first, int count) {
    std::vector<int32_t> p;
    for (int i = 0; i < count; ++i) {
        p.insert(p.end(), 3, first + i);
    }
    return p;
}

struct Recorder {
    std::vector<std::string> names;
    std::vector<std::vector<float>> rows;

    void logits(const std::string& name, const std::vector<float>& values) {
        names.push_back(name);
        rows.push_back(values);
    }
    void tokens(const std::string& name, const std::vector<uint32_t>& ids) {
        std::vector<float> values;
        for (auto id : ids) {
            float f;
            std::memcpy(&f, &id, 4);
            values.push_back(f);
        }
        logits(name, values);
    }
    void floats(const std::string& name, const std::vector<float>& values) { logits(name, values); }

    void save(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        const uint64_t count = names.size();
        out.write(reinterpret_cast<const char*>(&count), 8);
        for (size_t i = 0; i < names.size(); ++i) {
            const uint64_t n = names[i].size(), m = rows[i].size();
            out.write(reinterpret_cast<const char*>(&n), 8);
            out.write(names[i].data(), n);
            out.write(reinterpret_cast<const char*>(&m), 8);
            out.write(reinterpret_cast<const char*>(rows[i].data()), 4 * m);
        }
    }
    static Recorder load(const std::string& path) {
        Recorder r;
        std::ifstream in(path, std::ios::binary);
        uint64_t count = 0;
        in.read(reinterpret_cast<char*>(&count), 8);
        for (uint64_t i = 0; i < count && in; ++i) {
            uint64_t n = 0, m = 0;
            in.read(reinterpret_cast<char*>(&n), 8);
            std::string name(n, '\0');
            in.read(name.data(), n);
            in.read(reinterpret_cast<char*>(&m), 8);
            std::vector<float> values(m);
            in.read(reinterpret_cast<char*>(values.data()), 4 * m);
            r.names.push_back(name);
            r.rows.push_back(std::move(values));
        }
        return r;
    }
};

char error_buffer[1024];

void ok(int status, const char* what) {
    if (status != 0) {
        throw std::runtime_error(std::string(what) + ": " + error_buffer);
    }
}

// Prefill `ids` in 1,024-row chunks; returns the seed token and its logits.
uint32_t prefill(void* session, const std::vector<uint32_t>& ids, std::vector<float>& logits) {
    uint32_t seed = 0;
    for (size_t start = 0; start < ids.size(); start += 1024) {
        const size_t count = std::min<size_t>(1024, ids.size() - start);
        const auto pos = positions(static_cast<int>(start), static_cast<int>(count));
        const bool last = start + count == ids.size();
        ok(vf_text_forward(session, ids.data() + start, pos.data(), count, nullptr, 0,
                           last ? logits.data() : nullptr, logits.size(), last ? &seed : nullptr,
                           error_buffer, sizeof(error_buffer)), "prefill");
    }
    return seed;
}

uint32_t decode(void* session, uint32_t token, int position, std::vector<float>& logits) {
    uint32_t next = 0;
    const auto pos = positions(position, 1);
    ok(vf_text_decode(session, &token, pos.data(), 1, nullptr, 0, logits.data(), logits.size(), &next,
                      error_buffer, sizeof(error_buffer)), "decode");
    return next;
}

// ----------------------------------------------------------------------------------------
// Decode tick bench: L-layer A3B trunk, four lanes prefilled to `ctx` tokens.

using Clock = std::chrono::steady_clock;

void* make_model(const Geo& g, bool mtp) {
    std::vector<uint8_t> plan;
    for (int i = 0; i < trunk_layers; ++i) {
        plan.push_back(static_cast<uint8_t>((is_qsa(i) ? 0 : 1) | (i == ple_index ? 2 : 0)));
    }
    void* handle = nullptr;
    ok(vf_text_model_new(plan.data(), plan.size(), eos_token, g.top_k, true, 64, 8, 0, false, false, &handle,
                         error_buffer, sizeof(error_buffer)), "model");
    auto& model = *static_cast<vf::Model*>(handle);
    vf_text_flash_batch_defaults(handle);
    build_model(model, g);
    if (mtp) {
        ok(vf_text_mtp_request(handle, error_buffer, sizeof(error_buffer)), "mtp request");
    }
    ok(vf_text_model_check(handle, error_buffer, sizeof(error_buffer)), "model check");
    return handle;
}

int run_bench(const Geo& g, int ctx, int ticks) {
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(size_t{512} << 20);
    auto* handle = make_model(g, false);
    std::vector<float> logits(vf::vocabulary);
    std::vector<void*> sessions;
    std::vector<uint32_t> tokens;
    std::vector<int> at;
    for (int lane = 0; lane < 4; ++lane) {
        void* s = nullptr;
        ok(vf_text_session_new_bounded(handle, ctx + 4096, &s, error_buffer, sizeof(error_buffer)), "session");
        const auto ids = prompt(ctx - 37 * lane, 10 + lane);
        tokens.push_back(prefill(s, ids, logits));
        at.push_back(static_cast<int>(ids.size()));
        sessions.push_back(s);
    }
    std::printf("   layers %d, ctx %d, prefilled\n", trunk_layers, ctx);
    std::vector<int> widths{1, 2, 4};
    if (const auto* only = std::getenv("W125_WIDTH")) {
        widths = {std::atoi(only)};
    }
    for (int width : widths) {
        std::printf("   start W=%d\n", width);
        double total = 0, cpu = 0;
        for (int step = 0; step < ticks + 3; ++step) {
            const auto t0 = Clock::now();
            const auto c0 = std::clock();
            if (width == 1) {
                // Device argmax only (no host copy of the logits), as the CLI decodes.
                uint32_t next = 0;
                const auto pos = positions(at[0], 1);
                ok(vf_text_decode(sessions[0], &tokens[0], pos.data(), 1, nullptr, 0, nullptr, vf::vocabulary, &next,
                                  error_buffer, sizeof(error_buffer)), "decode");
                tokens[0] = next;
                ++at[0];
            } else {
                std::vector<vf::DecodeLane> lanes;
                for (int lane = 0; lane < width; ++lane) {
                    lanes.push_back({static_cast<vf::Session*>(sessions[lane]), tokens[lane], at[lane]});
                }
                std::vector<uint32_t> next(width);
                // Device argmax only (no host margins), as the CLI decodes.
                ok(vf_flash_decode_batch(lanes.data(), width, next.data(), nullptr, error_buffer,
                                         sizeof(error_buffer)), "batch decode");
                for (int lane = 0; lane < width; ++lane) {
                    tokens[lane] = next[lane];
                    ++at[lane];
                }
            }
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            if (step >= 3) {
                total += ms;
                cpu += 1000.0 * double(std::clock() - c0) / CLOCKS_PER_SEC;
            }
        }
        const double per = total / ticks;
        std::printf("   W=%d: %.3f ms/tick (cpu %.3f), %.1f tok/s\n", width, per, cpu / ticks,
                    1000.0 * width / per);
    }
    for (auto* s : sessions) vf_text_session_free(s);
    vf_text_model_free(handle);
    return 0;
}

// ----------------------------------------------------------------------------------------
// Row-exact QMV tile shapes: every (rows per tile, outputs per SIMD group) pair returns the
// same bits as the one-row M=1 QMV; time each at the A3B projection shapes.

template<int Group, int Bits>
Array qmv_tile(const Array& x, const Array& w, const Array& scales, const Array& biases,
               int rows_per_tile, int rps) {
    static std::map<int, mx::fast::CustomKernelFunction> kernels;
    auto it = kernels.find(0);
    if (it == kernels.end()) {
        auto code = std::string("#define ROW_EXACT_UNROLL\n") + vf::omlx_row_exact_qmv::header;
        const auto set = [&code](std::string_view key, int value) {
            code.replace(code.find(key), key.size(), std::to_string(value));
        };
        set("__BITS__", Bits);
        set("__GS__", Group);
        set("__FAST__", 1);
        it = kernels.emplace(0, mx::fast::metal_kernel("w125_qmv_tile_b" + std::to_string(Bits) + "_g" +
            std::to_string(Group), {"x", "w", "scales", "biases"}, {"y"},
            vf::omlx_row_exact_qmv::source, code, true)).first;
    }
    const int rows = x.shape(0), n = w.shape(0);
    return it->second({x, w, scales, biases}, {{rows, n}}, {x.dtype()},
        {32, 2 * (rows / rows_per_tile), n / (2 * rps)}, {32, 2, 1},
        {{"T", x.dtype()}, {"K_SIZE", x.shape(1)}, {"N_SIZE", n},
         {"ROWS", rows_per_tile}, {"RPS", rps}},
        std::nullopt, false, {})[0];
}

template<int Group, int Bits>
void qmv_shape(const char* label, int n, int k, int reps) {
    Weights w;
    affine(w, "p", {n, k}, Group, Bits, 7, 0.02f);
    const auto& packed = w.get("p.weight");
    const auto& sc = w.get("p.scales");
    const auto& bi = w.get("p.biases");
    const double mib = (packed.nbytes() + sc.nbytes() + bi.nbytes()) / 1048576.0;
    std::printf("   %s [%d x %d] q%d/g%d %.1f MiB\n", label, n, k, Bits, Group, mib);
    for (int rows : {1, 2, 4, 8}) {
        auto x = normal({rows, k}, 40 + rows, 1.0f);
        // Reference: each row alone through the one-row tile.
        std::vector<Array> singles;
        for (int r = 0; r < rows; ++r) {
            singles.push_back(qmv_tile<Group, Bits>(mx::contiguous(mx::slice(x, {r, 0}, {r + 1, k})),
                                                     packed, sc, bi, 1, 4));
        }
        auto reference = mx::concatenate(singles, 0);
        mx::eval(reference);
        for (int rpt : {1, 2, 4, 8}) {
            if (rpt > rows || rows % rpt) continue;
            for (int rps : {1, 2, 4}) {
                if (n % (2 * rps)) continue;
                auto y = qmv_tile<Group, Bits>(x, packed, sc, bi, rpt, rps);
                mx::eval(y);
                CHECK(mismatches(y, reference) == 0, "%s rows %d tile %d rps %d differs", label, rows, rpt, rps);
                std::vector<Array> outs;
                const auto t0 = Clock::now();
                for (int i = 0; i < reps; ++i) {
                    outs.push_back(qmv_tile<Group, Bits>(x, packed, sc, bi, rpt, rps));
                }
                mx::eval(outs);
                const double us = 1000.0 * std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / reps;
                std::printf("     rows %d tile %d rps %d: %8.1f us  %6.1f GB/s\n", rows, rpt, rps, us,
                            mib * 1.048576 / us * 1000.0);
            }
        }
    }
}

void run_qmv(int reps) {
    mx::set_default_device(mx::Device::gpu);
    qmv_shape<64, 8>("gdn in_proj_qkv", 8192, 2048, reps);
    qmv_shape<64, 8>("gdn out_proj", 2048, 4096, reps);
    qmv_shape<64, 6>("lm_head", 248320, 2048, std::max(1, reps / 10));
}

// ----------------------------------------------------------------------------------------
// Batched MTP verification: W lanes in one pass equal W one-lane verifications bit for bit
// (committed tokens, counts and head drafts), under forced accept and reject patterns, and
// the trunk state after the batch equals the state after the one-lane steps (plain decodes
// that follow produce identical logits).

int run_mtp(const Geo& g, int prompt_len) {
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(size_t{512} << 20);
    auto* handle = make_model(g, true);
    const int vocab = vf::vocabulary;
    std::vector<float> logits(vocab), other(vocab);
    constexpr int lanes_max = 4, steps = 6, greedy_len = 2 * steps + 4;
    std::vector<std::vector<uint32_t>> ids, greedy;
    std::vector<void*> single, batch;
    std::vector<uint32_t> draft_single, draft_batch;
    std::vector<int> P;
    for (int lane = 0; lane < lanes_max; ++lane) {
        ids.push_back(prompt(prompt_len - 61 * lane, 50 + lane));
        P.push_back(static_cast<int>(ids.back().size()));
        void* plain = nullptr;
        ok(vf_text_session_new_bounded(handle, prompt_len + 256, &plain, error_buffer, sizeof(error_buffer)), "session");
        std::vector<uint32_t> seq{prefill(plain, ids.back(), logits)};
        for (int i = 0; i + 1 < greedy_len; ++i) {
            seq.push_back(decode(plain, seq.back(), P.back() + i, logits));
        }
        vf_text_session_free(plain);
        greedy.push_back(seq);
        for (auto* set : {&single, &batch}) {
            void* s = nullptr;
            ok(vf_text_session_new_bounded(handle, prompt_len + 256, &s, error_buffer, sizeof(error_buffer)), "session");
            ok(vf_text_mtp_enable(s, error_buffer, sizeof(error_buffer)), "mtp enable");
            CHECK(prefill(s, ids.back(), logits) == seq[0], "lane %d MTP seed", lane);
            uint32_t d = 0;
            ok(vf_text_mtp_draft(s, seq[0], &d, error_buffer, sizeof(error_buffer)), "draft");
            set->push_back(s);
            (set == &single ? draft_single : draft_batch).push_back(d);
        }
        CHECK(draft_single.back() == draft_batch.back(), "lane %d first draft", lane);
    }
    std::printf("   %d lanes prefilled (%d..%d tokens), greedy references ready\n", lanes_max,
                P.back(), P.front());

    // Widths cycle through 4, 2, 3, 1 over disjoint lane subsets; accept patterns vary per lane.
    std::vector<int> index(lanes_max, 0);
    const std::vector<std::vector<int>> schedule{{0, 1, 2, 3}, {1, 3}, {0, 2, 3}, {2}, {0, 1, 2, 3}, {3, 0}};
    int accepted = 0, rejected = 0;
    for (int step = 0; step < steps; ++step) {
        const auto& active = schedule[step % schedule.size()];
        std::vector<vf::MtpLane> lanes;
        std::vector<vf::MtpStep> expect;
        for (size_t k = 0; k < active.size(); ++k) {
            const int lane = active[k];
            const int at = index[lane];
            const bool accept = ((step + lane) % 3) != 1;
            const uint32_t tok0 = greedy[lane][at];
            const uint32_t draft1 = accept ? greedy[lane][at + 1] : (greedy[lane][at + 1] + 7) % 248000;
            vf::MtpStep one{};
            ok(vf_text_verify_mtp2(single[lane], tok0, draft1, P[lane] + at, &one, nullptr, vocab,
                                   error_buffer, sizeof(error_buffer)), "single verify");
            CHECK(one.count == (accept ? 2u : 1u), "single count lane %d", lane);
            CHECK(one.tokens[0] == greedy[lane][at + 1], "single token lane %d", lane);
            expect.push_back(one);
            lanes.push_back({static_cast<vf::Session*>(batch[lane]), tok0, draft1, P[lane] + at});
            (accept ? accepted : rejected)++;
        }
        std::vector<vf::MtpStep> got(lanes.size());
        ok(vf_flash_verify_mtp2_batch(lanes.data(), lanes.size(), got.data(), error_buffer,
                                      sizeof(error_buffer)), "batch verify");
        for (size_t k = 0; k < active.size(); ++k) {
            const int lane = active[k];
            CHECK(got[k].count == expect[k].count && got[k].tokens[0] == expect[k].tokens[0] &&
                  got[k].tokens[1] == expect[k].tokens[1] && got[k].draft == expect[k].draft,
                  "width %zu step %d lane %d: batch {%u,%u,n%u,d%u} vs single {%u,%u,n%u,d%u}",
                  active.size(), step, lane, got[k].tokens[0], got[k].tokens[1], got[k].count, got[k].draft,
                  expect[k].tokens[0], expect[k].tokens[1], expect[k].count, expect[k].draft);
            index[lane] += static_cast<int>(expect[k].count);
        }
    }
    // Timing (free-running drafts): W=4 batched verification against four one-lane ones.
    if (std::getenv("W125_MTP_TIMING")) {
        // Fresh sessions: the state checks below keep their own comparison.
        std::vector<void*> ta, tb;
        for (int lane = 0; lane < lanes_max; ++lane) {
            for (auto* set : {&ta, &tb}) {
                void* x = nullptr;
                ok(vf_text_session_new_bounded(handle, prompt_len + 512, &x, error_buffer, sizeof(error_buffer)), "session");
                ok(vf_text_mtp_enable(x, error_buffer, sizeof(error_buffer)), "mtp enable");
                prefill(x, ids[lane], logits);
                uint32_t d = 0;
                ok(vf_text_mtp_draft(x, greedy[lane][0], &d, error_buffer, sizeof(error_buffer)), "draft");
                set->push_back(x);
            }
        }
        const int reps = 12;
        for (int mode = 0; mode < 2; ++mode) {
            auto& set = mode ? tb : ta;
            std::vector<uint32_t> tok(lanes_max), draft(lanes_max);
            std::vector<int> pos(lanes_max);
            for (int lane = 0; lane < lanes_max; ++lane) {
                tok[lane] = greedy[lane][0];
                pos[lane] = P[lane];
                draft[lane] = greedy[lane][1];
            }
            double total = 0;
            int committed = 0;
            for (int rep = 0; rep < reps; ++rep) {
                const auto t0 = Clock::now();
                std::vector<vf::MtpStep> out(lanes_max);
                if (mode) {
                    std::vector<vf::MtpLane> lanes;
                    for (int lane = 0; lane < lanes_max; ++lane) {
                        lanes.push_back({static_cast<vf::Session*>(set[lane]), tok[lane], draft[lane], pos[lane]});
                    }
                    ok(vf_flash_verify_mtp2_batch(lanes.data(), lanes_max, out.data(), error_buffer,
                                                  sizeof(error_buffer)), "batch verify");
                } else {
                    for (int lane = 0; lane < lanes_max; ++lane) {
                        ok(vf_text_verify_mtp2(set[lane], tok[lane], draft[lane], pos[lane], &out[lane], nullptr,
                                               vocab, error_buffer, sizeof(error_buffer)), "single verify");
                    }
                }
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                if (rep >= 2) {
                    total += ms;
                }
                for (int lane = 0; lane < lanes_max; ++lane) {
                    tok[lane] = out[lane].tokens[out[lane].count - 1];
                    pos[lane] += out[lane].count;
                    draft[lane] = out[lane].draft;
                    committed += rep >= 2 ? out[lane].count : 0;
                }
            }
            std::printf("   %s: %.3f ms per 4-lane step, %.2f tokens/step\n",
                        mode ? "batched W=4 verify" : "4 x one-lane verify", total / (reps - 2),
                        double(committed) / (reps - 2));
        }
        for (auto* x : ta) vf_text_session_free(x);
        for (auto* x : tb) vf_text_session_free(x);
    }
    // Trunk state: one plain decode per lane from each copy must give identical logits.
    for (int lane = 0; lane < lanes_max; ++lane) {
        const int at = index[lane];
        const uint32_t a = decode(single[lane], greedy[lane][at], P[lane] + at, logits);
        const uint32_t b = decode(batch[lane], greedy[lane][at], P[lane] + at, other);
        CHECK(a == b && a == greedy[lane][at + 1] && std::memcmp(logits.data(), other.data(), 4 * vocab) == 0,
              "lane %d post-batch plain decode differs (token %u vs %u)", lane, a, b);
    }
    uint64_t widths[5];
    vf_flash_mtp_batch_counts(widths);
    std::printf("   verify: %d accepted, %d rejected rows; batch steps by width 1..4: %llu %llu %llu %llu\n",
                accepted, rejected, (unsigned long long)widths[1], (unsigned long long)widths[2],
                (unsigned long long)widths[3], (unsigned long long)widths[4]);
    const auto& rx = vf::row_exact_qmv::calls;
    std::printf("   routes at 6/8 rows: row-exact %llu/%llu, HC-v2 %llu/%llu, router softmax %llu/%llu, "
                "router GEMV %llu/%llu\n",
                (unsigned long long)rx[6], (unsigned long long)rx[8],
                (unsigned long long)vf::flash_hc_v2::calls_by_width[6],
                (unsigned long long)vf::flash_hc_v2::calls_by_width[8],
                (unsigned long long)vf::flash_decode_moe::router_softmax_calls[6],
                (unsigned long long)vf::flash_decode_moe::router_softmax_calls[8],
                (unsigned long long)vf::flash_decode_moe::router_gemv_calls[6],
                (unsigned long long)vf::flash_decode_moe::router_gemv_calls[8]);
    CHECK(rx[8] > 0 && vf::flash_hc_v2::calls_by_width[8] > 0 &&
          vf::flash_decode_moe::router_softmax_calls[8] > 0, "an eight-row fused route was not taken");
    const auto& pl = vf::flash_mtp::pair_lane_layers;
    std::printf("   batched verify-pair QSA layers W2/W3/W4: %llu/%llu/%llu (selector W2/W3/W4: %llu/%llu/%llu, "
                "attention W4: %llu)\n",
                (unsigned long long)pl[2], (unsigned long long)pl[3], (unsigned long long)pl[4],
                (unsigned long long)vf::flash_batch_qsa::select_calls[2],
                (unsigned long long)vf::flash_batch_qsa::select_calls[3],
                (unsigned long long)vf::flash_batch_qsa::select_calls[4],
                (unsigned long long)vf::flash_batch_qsa::attention_calls[4]);
    bool any_qsa = false;
    for (int i = 0; i < trunk_layers; ++i) any_qsa |= is_qsa(i);
    if (any_qsa && prompt_len > 2200 && vf::flash_batch_qsa::enabled()) {
        CHECK(pl[4] > 0 && pl[2] > 0, "the batched verify-pair QSA route was not taken");
    }
    for (auto* s : single) vf_text_session_free(s);
    for (auto* s : batch) vf_text_session_free(s);
    vf_text_model_free(handle);
    return 0;
}

int run_mtp_nonfinite(const Geo& g, int ctx) {
    mx::set_cache_limit(size_t{512} << 20);
    auto* handle = make_model(g, true);
    auto& model = *static_cast<vf::Model*>(handle);
    constexpr uint32_t poisoned = 248111;
    std::vector<float> logits(vf::vocabulary), expected_logits(vf::vocabulary);
    const auto scales_name = std::string(vf::embedding_name) + ".scales";
    const auto original_scales = model.weights.get(scales_name);
    auto bad_scales = mx::full({1, original_scales.shape(1)}, std::numeric_limits<float>::quiet_NaN(),
                               original_scales.dtype());
    auto poison = mx::slice_update(original_scales, bad_scales, {poisoned, 0},
                                   {poisoned + 1, original_scales.shape(1)});
    mx::eval(poison);

    for (const int width : {1, 4}) {
        const int bad_lane = width == 1 ? 0 : 1;
        std::array<vf::MtpLane, 4> lanes{};
        std::array<vf::Session*, 4> reference{};
        std::array<vf::MtpStep, 4> expected{}, actual{};
        for (int n = 0; n < width; ++n) {
            const auto ids = prompt(ctx - n, 70 + n);
            auto seed = [&](vf::Session*& output) {
                void* raw = nullptr;
                ok(vf_text_session_new_bounded(handle, ctx + 16, &raw, error_buffer,
                                               sizeof(error_buffer)), "session");
                output = static_cast<vf::Session*>(raw);
                ok(vf_text_mtp_enable(raw, error_buffer, sizeof(error_buffer)), "mtp enable");
                const auto token = prefill(raw, ids, logits);
                uint32_t proposal = 0;
                ok(vf_text_mtp_draft(raw, token, &proposal, error_buffer, sizeof(error_buffer)), "draft");
                return std::pair{token, proposal};
            };
            auto [token, proposal] = seed(lanes[n].session);
            CHECK(seed(reference[n]) == (std::pair{token, proposal}), "different reference seed");
            CHECK(token != poisoned && proposal != poisoned, "poison overlaps a healthy token");
            lanes[n].tok0 = token;
            lanes[n].draft1 = n == bad_lane ? poisoned : proposal;
            lanes[n].position = static_cast<int32_t>(ids.size());
        }

        for (int n = 0; n < width; ++n) {
            const auto& lane = lanes[n];
            if (n != bad_lane) {
                ok(vf_text_verify_mtp2(reference[n], lane.tok0, lane.draft1, lane.position, &expected[n],
                                       nullptr, logits.size(), error_buffer, sizeof(error_buffer)), "reference");
            }
        }
        model.weights.tensors.insert_or_assign(scales_name, poison);
        ok(vf_flash_verify_mtp2_batch(lanes.data(), width, actual.data(), error_buffer,
                                      sizeof(error_buffer)), "verify with non-finite lane");
        model.weights.tensors.insert_or_assign(scales_name, original_scales);
        CHECK(actual[bad_lane].count == 0 && actual[bad_lane].draft == UINT32_MAX,
              "non-finite lane must report zero tokens and no draft");
        CHECK(!vf_text_mtp_ready(lanes[bad_lane].session), "non-finite lane must leave its MTP timeline");
        for (int n = 0; n < width; ++n) {
            const auto& lane = lanes[n];
            if (n != bad_lane) {
                CHECK(std::memcmp(&actual[n], &expected[n], sizeof(vf::MtpStep)) == 0,
                      "W=%d, healthy lane %d differs", width, n);
                CHECK(vf_text_mtp_ready(lane.session), "healthy lane lost its MTP timeline");
            }
            const auto count = expected[n].count;
            const auto input = count ? expected[n].tokens[count - 1] : lane.tok0;
            const auto next_position = lane.position + static_cast<int32_t>(count);
            const auto token = decode(lane.session, input, next_position, logits);
            const auto reference_token = decode(reference[n], input, next_position, expected_logits);
            CHECK(token == reference_token &&
                  std::memcmp(logits.data(), expected_logits.data(), logits.size() * sizeof(float)) == 0,
                  "W=%d, lane %d resumed with different logits", width, n);
            vf_text_session_free(lane.session);
            vf_text_session_free(reference[n]);
        }
    }
    vf_text_model_free(handle);
    return 0;
}

// MTP decode bench: batched verification steps at widths 1, 2 and 4 on the same trunk
// (synthetic drafts are rarely accepted; tokens/s at acceptance a is W * (1 + a) / step).
int run_bench_mtp(const Geo& g, int ctx, int ticks) {
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(size_t{512} << 20);
    auto* handle = make_model(g, true);
    std::vector<float> logits(vf::vocabulary);
    std::vector<void*> sessions;
    std::vector<uint32_t> tok, draft;
    std::vector<int> pos;
    for (int lane = 0; lane < 4; ++lane) {
        void* s = nullptr;
        ok(vf_text_session_new_bounded(handle, ctx + 4096, &s, error_buffer, sizeof(error_buffer)), "session");
        ok(vf_text_mtp_enable(s, error_buffer, sizeof(error_buffer)), "mtp enable");
        const auto ids = prompt(ctx - 37 * lane, 10 + lane);
        tok.push_back(prefill(s, ids, logits));
        uint32_t d = 0;
        ok(vf_text_mtp_draft(s, tok.back(), &d, error_buffer, sizeof(error_buffer)), "draft");
        draft.push_back(d);
        pos.push_back(static_cast<int>(ids.size()));
        sessions.push_back(s);
    }
    std::printf("   layers %d, ctx %d, MTP sessions prefilled\n", trunk_layers, ctx);
    for (int width : {1, 2, 4}) {
        double total = 0, cpu = 0;
        int committed = 0;
        for (int step = 0; step < ticks + 3; ++step) {
            std::vector<vf::MtpLane> lanes;
            for (int lane = 0; lane < width; ++lane) {
                lanes.push_back({static_cast<vf::Session*>(sessions[lane]), tok[lane], draft[lane], pos[lane]});
            }
            std::vector<vf::MtpStep> out(width);
            const auto t0 = Clock::now();
            const auto c0 = std::clock();
            ok(vf_flash_verify_mtp2_batch(lanes.data(), width, out.data(), error_buffer, sizeof(error_buffer)),
               "batch verify");
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            if (step >= 3) {
                total += ms;
                cpu += 1000.0 * double(std::clock() - c0) / CLOCKS_PER_SEC;
            }
            for (int lane = 0; lane < width; ++lane) {
                tok[lane] = out[lane].tokens[out[lane].count - 1];
                pos[lane] += out[lane].count;
                draft[lane] = out[lane].draft;
                committed += step >= 3 ? out[lane].count : 0;
            }
        }
        const double per = total / ticks;
        std::printf("   MTP W=%d: %.3f ms/step (cpu %.3f), accepted %.2f/lane; at a=0.826: %.1f tok/s\n",
                    width, per, cpu / ticks, double(committed) / ticks / width - 1.0,
                    1000.0 * width * 1.826 / per);
    }
    for (auto* s : sessions) vf_text_session_free(s);
    vf_text_model_free(handle);
    return 0;
}

// ----------------------------------------------------------------------------------------
// Prefill MoE on the NAX shared-tile schedules (M5): every (gate/up, down) plan the A3B and
// 80B chunk widths pick, then whole routed layers at 1,024 / 2,048 / 4,096 rows against the
// stock sorted gather_qmm route, bit for bit.

int run_seg(const Geo& g) {
    mx::set_default_device(mx::Device::gpu);
    if (!mx::metal::is_nax_available()) {
        std::printf("   no NAX on this device: seg route skipped (stock route stays)\n");
        return 0;
    }
    namespace gp = vf::glm_prefill_moe;
    for (int rows : {1024, 2048, 4096}) {
        const int routes = rows * g.top_k;
        const auto gate_plan = gp::plan_for(routes, g.experts, g.hidden, g.inner * 2);
        const auto down_plan = gp::plan_for(routes, g.experts, g.inner, g.hidden);
        const bool ok_probe = vf::flash_prefill_seg::qualified(gate_plan, down_plan, g.hidden, g.inner);
        std::printf("   rows %d: gate/up plan {sched %d, bm %d, bk %d, gx %d}, down {sched %d, bm %d, bk %d, gx %d}: "
                    "probe %s\n", rows, gate_plan.sched, gate_plan.bm, gate_plan.bk, gate_plan.gx,
                    down_plan.sched, down_plan.bm, down_plan.bk, down_plan.gx, ok_probe ? "exact" : "FAILED");
        CHECK(ok_probe, "seg probe at %d rows", rows);
    }
    Weights w;
    const std::string prefix = "m.switch_mlp";
    affine(w, prefix + ".gate_proj", {g.experts, g.inner, g.hidden}, 64, 4, 71);
    affine(w, prefix + ".up_proj", {g.experts, g.inner, g.hidden}, 64, 4, 72);
    affine(w, prefix + ".down_proj", {g.experts, g.hidden, g.inner}, 64, 4, 73);
    for (int rows : {1024, 2048, 4096}) {
        auto x = normal({rows, g.hidden}, 80 + rows, 1.0f);
        auto logits = normal({rows, g.experts}, 90 + rows, 1.0f);
        auto selected = mx::astype(mx::slice(mx::argsort(logits, -1), {0, g.experts - g.top_k},
                                             {rows, g.experts}), mx::uint32);
        auto flat = mx::reshape(selected, {-1});
        auto order = mx::argsort(flat);
        auto ids = mx::take(flat, order, 0);
        auto row_map = mx::astype(mx::floor_divide(order, Array(g.top_k, mx::uint32)), mx::uint32);
        auto input = mx::expand_dims(mx::take(x, row_map, 0), 1);
        auto up = w.expert(input, ids, prefix + ".up_proj", true);
        auto gate = w.expert(input, ids, prefix + ".gate_proj", true);
        auto stock = w.expert(gate * mx::sigmoid(gate) * up, ids, prefix + ".down_proj", true);
        auto fused = vf::flash_prefill_seg::routed(w, prefix, x, ids, row_map);
        CHECK(fused.has_value(), "seg route declined %d rows", rows);
        if (fused) {
            mx::eval(stock, *fused);
            const auto diff = mismatches(*fused, stock);
            std::printf("   routed layer, %d rows (%d routes): %llu element(s) differ\n", rows, rows * g.top_k,
                        (unsigned long long)diff);
            CHECK(diff == 0, "seg routed layer differs at %d rows", rows);
            // Timing: stock vs seg, 10 layers' worth.
            for (int mode = 0; mode < 2; ++mode) {
                std::vector<Array> outs;
                const auto t0 = Clock::now();
                for (int r = 0; r < 10; ++r) {
                    if (mode) {
                        outs.push_back(*vf::flash_prefill_seg::routed(w, prefix, x, ids, row_map));
                    } else {
                        auto u2 = w.expert(input, ids, prefix + ".up_proj", true);
                        auto g2 = w.expert(input, ids, prefix + ".gate_proj", true);
                        outs.push_back(w.expert(g2 * mx::sigmoid(g2) * u2, ids, prefix + ".down_proj", true));
                    }
                }
                mx::eval(outs);
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / 10;
                std::printf("     %s: %.3f ms/layer (%.0f tok/s/layer-equivalent)\n", mode ? "seg" : "stock", ms,
                            rows / ms * 1000.0);
            }
        }
    }
    return 0;
}

// ----------------------------------------------------------------------------------------
// Cross-lane sparse QSA decode: the W-lane selector and W-lane indexed attention kernels
// against their one-lane kernels (bitwise, any GPU), then batch decode ticks of W = 4, 3, 2
// lanes against one-lane decodes (tokens and margins, bitwise) with the batched route on.

Array one_lane_indexed(const Array& q, const Array& k, const Array& v, const Array& indices) {
    namespace qid = vf::qsa_indexed_decode;
    static const auto first = mx::fast::metal_kernel(
        "w125_indexed_decode_1", {"queries", "keys", "values", "indices"},
        {"partials", "sums", "maxs"}, qid::partials_source(), "", false);
    static const auto second = mx::fast::metal_kernel(
        "w125_indexed_decode_2", {"partials", "sums", "maxs"}, {"out"},
        vf::omlx_qsa::indexed_decode_reduce, "", true);
    const int heads = q.shape(1), gqa = heads / qid::kv_heads;
    const mx::Shape sums_shape{heads, qid::blocks};
    const auto partial = first({q, k, v, indices}, {{heads, qid::blocks, qid::head_dim}, sums_shape, sums_shape},
        {q.dtype(), mx::float32, mx::float32}, {32 * qid::kv_heads, gqa, qid::blocks}, {32, gqa, 1},
        {{"BLOCKS", qid::blocks}, {"T", q.dtype()}, {"GQA", gqa}}, std::nullopt, false, {});
    return second(partial, {{1, heads, qid::head_dim}}, {q.dtype()}, {1024 * heads, 1, 1}, {1024, 1, 1},
                  {{"BLOCKS", qid::blocks}, {"D", qid::head_dim}, {"T", q.dtype()}}, std::nullopt, false, {})[0];
}

int run_qsa(const Geo& g, int ctx) {
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(size_t{512} << 20);
    // K1: selector. Lanes of different lengths and tails, random and tied scores.
    for (int lanes : {2, 3, 4}) {
        for (int base : {600, 4097, 50001, 70000}) {
            std::vector<Array> scores;
            std::vector<int> key_tokens;
            for (int r = 0; r < lanes; ++r) {
                const int blocks = base + 37 * r;
                auto sc = mx::random::normal({4, 1, blocks}, mx::float32, 0.0f, 1.0f, mx::random::key(base + r));
                if (r == 1) {
                    sc = mx::floor(sc * Array(2.0f));  // ties
                }
                mx::eval(sc);
                scores.push_back(sc);
                key_tokens.push_back(4 * blocks + (r + base) % 4);
            }
            auto batched = vf::flash_batch_qsa::tokens(scores, key_tokens);
            CHECK(batched.has_value(), "batched selector declined %d lanes at %d blocks", lanes, base);
            if (!batched) continue;
            for (int r = 0; r < lanes; ++r) {
                auto one = vf::qsa_singleton::tokens(scores[r], key_tokens[r]);
                CHECK(one.has_value(), "one-lane selector declined");
                if (one) {
                    auto b = mx::contiguous((*batched)[r]);
                    mx::eval(b, *one);
                    CHECK(mismatches(b, *one) == 0, "selector lane %d/%d at %d blocks differs", r, lanes, base);
                }
            }
        }
    }
    std::printf("   selector: W = 2, 3, 4 lanes x 600..70,037 blocks equal the one-lane selector\n");
    // K2: indexed attention kernels (both geometries' head counts).
    for (int heads : {16, 24}) {
        for (int lanes : {2, 3, 4}) {
            std::vector<Array> q, k, v, idx;
            for (int r = 0; r < lanes; ++r) {
                const int keys = 3000 + 500 * r;
                q.push_back(normal({1, heads, 256}, 300 + r, 1.0f));
                // Strided cache views: capacity beyond the active prefix.
                auto kc = normal({2, keys + 64, 256}, 400 + r, 1.0f);
                auto vc = normal({2, keys + 64, 256}, 500 + r, 1.0f);
                k.push_back(mx::slice(kc, {0, 0, 0}, {2, keys, 256}));
                v.push_back(mx::slice(vc, {0, 0, 0}, {2, keys, 256}));
                auto ids = mx::sort(mx::slice(mx::random::permutation(keys, mx::random::key(600 + r)), {0}, {2048 + r % 4}));
                idx.push_back(mx::reshape(mx::astype(ids, mx::int32), {1, -1}));
            }
            auto all = vf::flash_batch_qsa::launch(q, k, v, idx);
            for (int r = 0; r < lanes; ++r) {
                auto one = one_lane_indexed(q[r], k[r], v[r], idx[r]);
                auto b = mx::slice(all, {r, 0, 0}, {r + 1, heads, 256});
                mx::eval(b, one);
                CHECK(mismatches(mx::contiguous(b), one) == 0, "indexed attention lane %d/%d (%d heads) differs",
                      r, lanes, heads);
            }
        }
    }
    std::printf("   indexed attention: W = 2, 3, 4 lanes, 16 and 24 heads equal the one-lane kernels\n");

    // K4: verify-pair selector of W lanes (2W rows) against each lane's two-row selector.
    for (int lanes : {2, 3, 4}) {
        for (int base : {600, 4097, 50001, 70000}) {
            std::vector<Array> scores;
            std::vector<int> blocks, key_tokens;
            std::vector<std::array<Array, 2>> expected;
            for (int n = 0; n < lanes; ++n) {
                const int last = base + 37 * n;
                // Row 0 sees one block less whenever row 1 completes a block.
                const int first = last - (n % 2);
                auto bank = mx::random::normal({last, 128}, mx::float32, 0.0f, 1.0f, mx::random::key(base + 11 * n));
                if (n == 1) {
                    bank = mx::floor(bank * Array(2.0f));  // tied scores
                }
                auto queries = mx::astype(mx::random::normal({2, 4, 128}, mx::float32, 0.0f, 1.0f,
                                                             mx::random::key(base + 11 * n + 5)), mx::bfloat16);
                mx::eval(bank, queries);
                // Row 1 completes a block (row 0 then holds tail 3) or both share a block.
                const int t1 = 4 * last + (n % 2 ? 0 : 1 + (n + base) % 3);
                const int t0 = t1 - 1;
                auto one = vf::qsa_singleton::pair_tokens(queries, bank, {first, last}, {t0, t1});
                CHECK(one.has_value(), "one-lane pair selector declined");
                if (!one) continue;
                expected.push_back(*one);
                scores.push_back(vf::qsa_singleton::pair_head_scores(queries, bank));
                blocks.insert(blocks.end(), {first, last});
                key_tokens.insert(key_tokens.end(), {t0, t1});
            }
            auto batched = vf::flash_batch_qsa::pair_tokens(scores, blocks, key_tokens);
            CHECK(batched.has_value(), "batched pair selector declined %d lanes at %d blocks", lanes, base);
            if (!batched || static_cast<int>(expected.size()) != lanes) continue;
            for (int r = 0; r < 2 * lanes; ++r) {
                auto b = mx::contiguous((*batched)[r]);
                const auto& e = expected[r / 2][r % 2];
                mx::eval(b, e);
                CHECK(b.shape() == e.shape() && mismatches(b, e) == 0, "pair selector row %d/%d at %d blocks differs",
                      r, 2 * lanes, base);
            }
        }
    }
    std::printf("   pair selector: W = 2, 3, 4 lanes (2W rows) x 600..70,037 blocks equal each lane's pair selector\n");
    // K5: 2W-row indexed attention, both rows of a pair reading one strided cache.
    for (int heads : {16, 24}) {
        for (int lanes : {2, 3, 4}) {
            std::vector<Array> q, k, v, idx, row_k, row_v;
            for (int n = 0; n < lanes; ++n) {
                const int keys = 3000 + 500 * n;
                auto kc = normal({2, keys + 64, 256}, 700 + n, 1.0f);
                auto vc = normal({2, keys + 64, 256}, 800 + n, 1.0f);
                k.push_back(mx::slice(kc, {0, 0, 0}, {2, keys, 256}));
                v.push_back(mx::slice(vc, {0, 0, 0}, {2, keys, 256}));
                for (int j = 0; j < 2; ++j) {
                    const int end = keys - 1 + j;
                    q.push_back(normal({1, heads, 256}, 900 + 2 * n + j, 1.0f));
                    row_k.push_back(mx::slice(kc, {0, 0, 0}, {2, end, 256}));
                    row_v.push_back(mx::slice(vc, {0, 0, 0}, {2, end, 256}));
                    auto ids = mx::sort(mx::slice(mx::random::permutation(end, mx::random::key(1000 + 2 * n + j)),
                                                  {0}, {2048 + (n + j) % 4}));
                    idx.push_back(mx::reshape(mx::astype(ids, mx::int32), {1, -1}));
                }
            }
            auto all = vf::flash_batch_qsa::launch(q, k, v, idx, 2);
            {
                // The selector's packed [2W, 2051] output read in place (rows past the tail unset).
                std::vector<Array> rows;
                for (auto& row : idx) {
                    rows.push_back(mx::concatenate({row, mx::full({1, 2051 - row.shape(1)}, -7, mx::int32)}, 1));
                }
                auto packed = mx::concatenate(rows, 0);
                auto in_place = vf::flash_batch_qsa::launch(q, k, v, idx, 2, &packed);
                mx::eval(all, in_place);
                CHECK(mismatches(in_place, all) == 0, "in-place token rows differ (%d lanes, %d heads)", lanes, heads);
            }
            for (int r = 0; r < 2 * lanes; ++r) {
                auto one = one_lane_indexed(q[r], row_k[r], row_v[r], idx[r]);
                auto b = mx::slice(all, {r, 0, 0}, {r + 1, heads, 256});
                mx::eval(b, one);
                CHECK(mismatches(mx::contiguous(b), one) == 0, "pair indexed attention row %d/%d (%d heads) differs",
                      r, 2 * lanes, heads);
            }
        }
    }
    std::printf("   pair indexed attention: W = 2, 3, 4 lanes (2W rows), 16 and 24 heads equal the one-lane kernels\n");

    // K3: batch decode through the batched route against one-lane decodes.
    auto* handle = make_model(g, false);
    std::vector<float> logits(vf::vocabulary);
    std::vector<void*> singles, batch;
    std::vector<uint32_t> tokens;
    std::vector<int> at;
    for (int lane = 0; lane < 4; ++lane) {
        const auto ids = prompt(ctx - 131 * lane, 70 + lane);
        for (auto* set : {&singles, &batch}) {
            void* s = nullptr;
            ok(vf_text_session_new_bounded(handle, ctx + 64, &s, error_buffer, sizeof(error_buffer)), "session");
            const auto seed = prefill(s, ids, logits);
            if (set == &singles) {
                tokens.push_back(seed);
                at.push_back(static_cast<int>(ids.size()));
            }
            set->push_back(s);
        }
    }
    const auto before = vf::flash_batch_attention::sparse_lane_layers;
    const auto select_before = vf::flash_batch_qsa::select_calls;
    const std::vector<std::vector<int>> schedule{{0, 1, 2, 3}, {0, 1, 2, 3}, {1, 2, 3}, {0, 3}, {0, 1, 2, 3}};
    for (size_t step = 0; step < schedule.size(); ++step) {
        const auto& active = schedule[step];
        std::vector<vf::DecodeLane> lanes;
        for (int lane : active) {
            lanes.push_back({static_cast<vf::Session*>(batch[lane]), tokens[lane], at[lane]});
        }
        std::vector<uint32_t> next(lanes.size());
        std::vector<float> margins(lanes.size());
        ok(vf_flash_decode_batch(lanes.data(), lanes.size(), next.data(), margins.data(), error_buffer,
                                 sizeof(error_buffer)), "batch decode");
        for (size_t i = 0; i < active.size(); ++i) {
            const int lane = active[i];
            const uint32_t expect = decode(singles[lane], tokens[lane], at[lane], logits);
            const float margin = vf::top_two_margin(logits);
            CHECK(next[i] == expect && std::memcmp(&margin, &margins[i], 4) == 0,
                  "width %zu lane %d step %zu: token %u vs %u, margin %.9g vs %.9g", active.size(), lane, step,
                  next[i], expect, margins[i], margin);
            tokens[lane] = expect;
            ++at[lane];
        }
    }
    const auto& after = vf::flash_batch_attention::sparse_lane_layers;
    const auto& select_after = vf::flash_batch_qsa::select_calls;
    std::printf("   batch decode == one-lane decode; batched sparse layers W2/W3/W4: %llu/%llu/%llu, "
                "batched selector W2/W3/W4: %llu/%llu/%llu, batched attention W4: %llu\n",
                (unsigned long long)(after[2] - before[2]), (unsigned long long)(after[3] - before[3]),
                (unsigned long long)(after[4] - before[4]),
                (unsigned long long)(select_after[2] - select_before[2]),
                (unsigned long long)(select_after[3] - select_before[3]),
                (unsigned long long)(select_after[4] - select_before[4]),
                (unsigned long long)vf::flash_batch_qsa::attention_calls[4]);
    CHECK(after[4] > before[4] && select_after[4] > select_before[4], "the batched QSA route was not taken");
    for (auto* s : singles) vf_text_session_free(s);
    for (auto* s : batch) vf_text_session_free(s);
    vf_text_model_free(handle);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string command = argc > 1 ? argv[1] : "bench";
    std::string geo = "a3b";
    int ctx = 16384, ticks = 20;
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string key = argv[i];
        if (key == "--layers") trunk_layers = std::atoi(argv[i + 1]);
        else if (key == "--ctx") ctx = std::atoi(argv[i + 1]);
        else if (key == "--ticks") ticks = std::atoi(argv[i + 1]);
        else if (key == "--geometry") geo = argv[i + 1];
        else if (key == "--pattern") layer_pattern = argv[i + 1];
        else if (key == "--ple-layer") ple_index = std::atoi(argv[i + 1]);
    }
    try {
        const auto g = geometry(geo);
        mx::set_default_device(mx::Device::gpu);
        const auto& info = mx::device_info();
        if (auto it = info.find("architecture"); it != info.end()) {
            if (const auto* arch = std::get_if<std::string>(&it->second)) {
                std::printf("device %s, geometry %s\n", arch->c_str(), geo.c_str());
            }
        }
        if (command == "bench") {
            run_bench(g, ctx, ticks);
        } else if (command == "bench-mtp") {
            run_bench_mtp(g, ctx, ticks);
        } else if (command == "qsa") {
            run_qsa(g, ctx);
        } else if (command == "seg") {
            run_seg(g);
        } else if (command == "mtp-nonfinite") {
            run_mtp_nonfinite(g, ctx);
        } else if (command == "mtp") {
            run_mtp(g, ctx);
        } else if (command == "qmv") {
            run_qmv(ticks);
        }
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("%s: %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
