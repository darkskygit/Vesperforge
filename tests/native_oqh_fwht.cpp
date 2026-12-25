// Block Walsh-Hadamard rotation of routed expert inputs (`omlx_oqh`), on the GPU.
//
//   R1  vf::oqh::fwht at blocks 64, 128 and 256 against a sequential FP32 Sylvester transform on
//       the host, bit for bit, at several widths and row counts
//   R2  rotated weights times rotated inputs equal the original product (BF16 precision)
//   R3  eight expert rows laid end to end in one row (512 and 640 columns each) and a
//       padded decode activation row [rows, (K+1)*I + 1] rotated on its leading K*I columns
//       against one call per expert row and the host transform, bit for bit
//   R4  width invariance: rows 1 to 8 of one call equal each row alone, bit for bit
//   R5  the bank table: equal gate and up signs share one mask, bad masks are refused, the
//       load-time kernel check passes and a bank outside the model is refused
//   R6  MoE layers of rotated banks against a reference built from stock MLX operations and
//       the host transform, bit for bit, at (H 2048, I 512, E 256, top-8) and (H 2560, I 640,
//       E 512, top-10): decode widths 1, 2, 4 and 8 through flash_decode_moe (Q4, Q5 and Q8
//       with shared gate/up signs) and stock gathered QMM (distinct gate and up signs),
//       prefill of 64, 1,024 and 2,048 rows through flash_prefill_seg on NAX. The shared
//       expert reads the unrotated input, and a bank without signs (the MTP head) runs
//       unrotated through the fused kernels.
//   R7  GLM-5.3-Flash rotated banks (H 4096, I 2048, top-8 of 288 router rows on 16 synthetic
//       experts): the stock path (the real b4/b5 g128 layout, split gate and up signs) at
//       decode, unsorted and sorted prefill rows, the fused decode plan (g64 b4) through
//       glm53::moe v1 and v2, glm_decode_moe at widths 1, 2 and 4 with and without in-kernel
//       routes, moe_decode_v2_apply and the batched MTP rows, all against stock MLX
//       operations and the host transform bit for bit (Tier A). The routed output also
//       matches the unrotated FP32 product of the unfolded weights within 1e-2 relative L2
//       (Tier B), and fails it without the rotation. Both rotated and unrotated banks fuse
//       the shared expert and match the same reference.
//   R9  DeepSeek-V4.1 rotated banks (`<ffn>.experts.{w1,w3,w2}`, H 512, I 256, 8 experts,
//       top-4): the fused 2/3-bit g64 decode at widths 1, 2 and 6, the stock decode (4-bit g128
//       w1/w3 with 5-bit g128 w2, split w1/w3 signs, w1/w3 only, w2 only, unrotated) at widths
//       1 and 4 and prefill of 16 rows, and the sorted prefill of 64 rows, against stock MLX
//       operations and the host transform bit for bit (Tier A). A DSpark `mtp.0` stage reads
//       its own rotations. The routed output also matches the unrotated FP32 product of the
//       unfolded weights within 1e-2 relative L2 and fails it without the rotation (Tier B).
//       The load check reads w1, w3 and w2, accepts trunk layers and loaded DSpark stages,
//       and refuses other banks and rotated projections that are not affine.
//   R8  GLM bank table: NextN aliases take the canonical prefix with their rotations, the
//       load check accepts trunk banks 3 to 44 and the NextN bank only when NextN loads, and
//       refuses a dense layer bank and a hot weight overlay.
//
// c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" native/deepseek41.cpp tests/native_oqh_fwht.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -framework Foundation -framework Metal \
//   -o target/native_oqh_fwht
// target/native_oqh_fwht

#include "text.cpp"
#include "weights_fixture.hpp"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

// text.cpp reads image rows through the vision library. This test feeds text only.
const mlx::core::array& vf_vision_embedding_array(const void*) {
    throw std::logic_error("no vision embeddings in this test");
}

namespace {
namespace mx = mlx::core;
namespace oqh = vf::oqh;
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

// Elements whose bits differ, or all ones when the shapes or types differ.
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
    uint64_t count = 0;
    for (size_t offset = 0; offset < a.nbytes(); offset += item) {
        count += std::memcmp(ap + offset, bp + offset, item) != 0;
    }
    return count;
}

Array normal(const mx::Shape& shape, uint64_t seed, float scale) {
    auto x = mx::astype(mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed)),
                        mx::bfloat16);
    mx::eval(x);
    return x;
}

// Normal activations with a few large outlier columns.
Array activations(int rows, int cols, uint64_t seed) {
    auto x = mx::astype(normal({rows, cols}, seed, 1.0f), mx::float32);
    std::vector<float> spikes(cols, 1.0f);
    for (int c = 7; c < cols; c += 97) {
        spikes[c] = 60.0f;
    }
    x = mx::astype(mx::multiply(x, Array(spikes.data(), {cols})), mx::bfloat16);
    mx::eval(x);
    return x;
}

std::shared_ptr<const oqh::Mask> mask(int cols, int block, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint32_t> words(cols / 32);
    for (auto& word : words) {
        word = rng();
    }
    Array bits(words.data(), {cols / 32}, mx::uint32);
    mx::eval(bits);
    return std::make_shared<const oqh::Mask>(oqh::Mask{bits, block, cols, words});
}

// The sequential transform of each row in FP32: signs, butterflies at strides 1, 2, ...,
// B / 2, one product by 1 / sqrt(B), one rounding to BF16.
Array host_fwht(const Array& x, const oqh::Mask& m, int out_cols = 0) {
    const auto shape = x.shape();
    const int width = shape.back();
    const int rows = static_cast<int>(x.size() / width);
    const int cols = out_cols == 0 ? width : out_cols;
    auto values = mx::astype(mx::reshape(x, {rows, width}), mx::float32);
    mx::eval(values);
    const float* in = values.data<float>();
    const float norm = m.block == 256 ? 0.0625f : (m.block == 128 ? 0.08838834764831845f : 0.125f);
    std::vector<float> out(static_cast<size_t>(rows) * cols);
    std::vector<float> v(m.block);
    for (int r = 0; r < rows; ++r) {
        for (int start = 0; start < cols; start += m.block) {
            for (int i = 0; i < m.block; ++i) {
                const int c = start + i;
                const int s = c % m.cols;
                const float value = in[static_cast<size_t>(r) * width + c];
                v[i] = ((m.words[s / 32] >> (s % 32)) & 1u) ? -value : value;
            }
            for (int stride = 1; stride < m.block; stride <<= 1) {
                for (int i = 0; i < m.block; ++i) {
                    if ((i & stride) == 0) {
                        const float a = v[i];
                        const float b = v[i + stride];
                        v[i] = a + b;
                        v[i + stride] = a - b;
                    }
                }
            }
            for (int i = 0; i < m.block; ++i) {
                out[static_cast<size_t>(r) * cols + start + i] = v[i] * norm;
            }
        }
    }
    auto result = mx::astype(Array(out.data(), {rows, cols}, mx::float32), mx::bfloat16);
    if (out_cols == 0) {
        result = mx::reshape(result, shape);
    }
    mx::eval(result);
    return result;
}

void r1_against_host() {
    std::printf("== R1 FWHT against the host transform\n");
    struct Case { int block, cols, rows; };
    for (const auto& c : {Case{64, 64, 1}, Case{64, 192, 7}, Case{64, 2048, 33}, Case{128, 128, 1}, Case{128, 640, 3}, Case{128, 2048, 17}, Case{256, 256, 1},
                          Case{256, 512, 5}, Case{256, 2048, 33}, Case{256, 2048, 1024}}) {
        const auto m = mask(c.cols, c.block, 11 + c.cols + c.rows);
        const auto x = activations(c.rows, c.cols, 100 + c.cols + c.rows);
        const auto got = oqh::fwht(x, *m);
        const auto miss = mismatches(got, host_fwht(x, *m));
        CHECK(miss == 0, "B %d cols %d rows %d: %" PRIu64 " elements differ", c.block, c.cols, c.rows, miss);
    }
}

void r2_orthogonal() {
    std::printf("== R2 rotated weights times rotated inputs\n");
    for (const auto [block, cols] : {std::pair{256, 2048}, std::pair{128, 640}, std::pair{64, 192}}) {
        constexpr int out = 64;
        constexpr int rows = 4;
        const auto m = mask(cols, block, 7 + cols);
        auto w = mx::astype(normal({out, cols}, 300 + cols, 0.05f), mx::float32);
        mx::eval(w);
        const float* wp = w.data<float>();
        std::vector<float> rotated(static_cast<size_t>(out) * cols);
        const double scale = 1.0 / std::sqrt(static_cast<double>(block));
        for (int n = 0; n < out; ++n) {
            for (int c = 0; c < cols; ++c) {
                const int start = c / block * block;
                const int j = c % block;
                double sum = 0;
                for (int i = 0; i < block; ++i) {
                    const int k = start + i;
                    const double sign = ((m->words[k / 32] >> (k % 32)) & 1u) ? -1.0 : 1.0;
                    const double h = (__builtin_popcount(static_cast<unsigned>(i & j)) & 1) ? -1.0 : 1.0;
                    sum += wp[static_cast<size_t>(n) * cols + k] * sign * h;
                }
                rotated[static_cast<size_t>(n) * cols + c] = static_cast<float>(sum * scale);
            }
        }
        const Array w_rot(rotated.data(), {out, cols}, mx::float32);
        const auto x = activations(rows, cols, 400 + cols);
        const auto expected = mx::matmul(mx::astype(x, mx::float32), mx::transpose(w));
        const auto actual = mx::matmul(mx::astype(oqh::fwht(x, *m), mx::float32), mx::transpose(w_rot));
        const auto error = mx::sqrt(mx::sum(mx::square(actual - expected))) /
                           mx::sqrt(mx::sum(mx::square(expected)));
        mx::eval(error);
        const float relative = error.item<float>();
        std::printf("   B %d cols %d: relative error %.3g\n", block, cols, relative);
        CHECK(relative < 1e-2f, "B %d cols %d: rotated product differs by %g", block, cols, relative);
    }
}

void r3_expert_slots() {
    std::printf("== R3 expert slots and partial decode activation row\n");
    for (const auto [block, inner, slots] : {std::tuple{256, 512, 8}, std::tuple{128, 512, 8},
                                             std::tuple{128, 640, 10}}) {
        constexpr int rows = 3;
        const auto m = mask(inner, block, 21 + inner + block);
        const auto x = activations(rows, slots * inner, 500 + inner + block);
        const auto got = oqh::fwht(x, *m);
        std::vector<Array> parts;
        for (int s = 0; s < slots; ++s) {
            parts.push_back(oqh::fwht(mx::slice(x, {0, s * inner}, {rows, (s + 1) * inner}), *m));
        }
        const auto per_slot = mx::concatenate(parts, 1);
        CHECK(mismatches(got, per_slot) == 0, "B %d I %d: slots differ from one call per slot", block, inner);
        CHECK(mismatches(got, host_fwht(x, *m)) == 0, "B %d I %d: slots differ from the host",
              block, inner);

        // Padded decode activation buffer [rows, (K+1)*I + 1]: rotate only the leading K*I columns.
        const auto padded = activations(rows, (slots + 1) * inner + 1, 550 + inner + block);
        const auto prefix = oqh::fwht(padded, *m, slots * inner);
        const auto prefix_ref = host_fwht(padded, *m, slots * inner);
        CHECK(mismatches(prefix, prefix_ref) == 0,
              "B %d I %d: partial decode row differs from the host", block, inner);
        CHECK(mismatches(prefix, oqh::fwht(mx::slice(padded, {0, 0}, {rows, slots * inner}), *m)) == 0,
              "B %d I %d: partial decode row differs from sliced row", block, inner);
    }
}

void r4_width_invariance() {
    std::printf("== R4 width invariance\n");
    for (const auto [block, cols] : {std::pair{256, 2048}, std::pair{256, 512}, std::pair{128, 640}}) {
        const auto m = mask(cols, block, 31 + cols);
        const auto x = activations(8, cols, 600 + cols);
        const auto all = oqh::fwht(x, *m);
        for (int width = 1; width <= 8; ++width) {
            const auto part = oqh::fwht(mx::slice(x, {0, 0}, {width, cols}), *m);
            CHECK(mismatches(part, mx::slice(all, {0, 0}, {width, cols})) == 0,
                  "B %d cols %d: width %d differs", block, cols, width);
        }
        for (int row = 0; row < 8; ++row) {
            const auto one = oqh::fwht(mx::slice(x, {row, 0}, {row + 1, cols}), *m);
            CHECK(mismatches(one, mx::slice(all, {row, 0}, {row + 1, cols})) == 0,
                  "B %d cols %d: row %d alone differs", block, cols, row);
        }
    }
}

void r5_bank_table() {
    std::printf("== R5 bank table\n");
    oqh::Topology t;
    const auto a = mask(2048, 256, 1);
    const auto b = mask(2048, 256, 2);
    const auto d = mask(512, 256, 3);
    t.add("l0.mlp.switch_mlp.gate_proj", 256, 2048, a->words.data(), a->words.size());
    t.add("l0.mlp.switch_mlp.up_proj", 256, 2048, a->words.data(), a->words.size());
    t.add("l0.mlp.switch_mlp.down_proj", 256, 512, d->words.data(), d->words.size());
    t.add("l1.mlp.switch_mlp.up_proj", 256, 2048, a->words.data(), a->words.size());
    t.add("l1.mlp.switch_mlp.gate_proj", 256, 2048, b->words.data(), b->words.size());
    const auto* l0 = t.find("l0.mlp.switch_mlp");
    const auto* l1 = t.find("l1.mlp.switch_mlp");
    CHECK(l0 && l0->gate && l0->gate == l0->up && l0->down, "equal gate and up signs do not share a mask");
    CHECK(l1 && l1->gate && l1->up && l1->gate != l1->up && !l1->down, "distinct gate and up signs share a mask");
    CHECK(!t.find("mtp.layers.0.mlp.switch_mlp"), "an unlisted bank has signs");
    const auto refused = [&](const char* prefix, int block, int cols, size_t count) {
        try {
            t.add(prefix, block, cols, a->words.data(), count);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    CHECK(refused("l0.mlp.switch_mlp.gate_proj", 256, 2048, 64), "a duplicate mask was accepted");
    CHECK(refused("l2.mlp.switch_mlp.gate_proj", 32, 2048, 64), "block 32 was accepted");
    CHECK(refused("l2.mlp.switch_mlp.gate_proj", 256, 640, 20), "640 columns in blocks of 256 were accepted");
    CHECK(refused("l2.mlp.switch_mlp.gate_proj", 256, 2048, 63), "a short mask was accepted");
    CHECK(refused("l2.self_attn.q_proj", 256, 2048, 64), "a dense projection was accepted");
    CHECK(refused("l2.mlp.shared_expert.gate_proj", 256, 2048, 64), "the shared expert was accepted");

    // The load-time kernel check passes on this GPU, and a bank outside the model is refused.
    CHECK(oqh::self_check(*a) && oqh::self_check(*mask(640, 128, 4)) && oqh::self_check(*mask(192, 64, 5)),
          "the load-time kernel check failed");
    vf::Model model(false, false);
    model.layers.push_back({"language_model.model.layers.0", true, false});
    model.weights.oqh = std::make_unique<oqh::Topology>();
    model.weights.oqh->add("language_model.model.layers.1.mlp.switch_mlp.down_proj", 256, 512, d->words.data(),
                   d->words.size());
    bool stray = false;
    try {
        vf::check_oqh(model);
    } catch (const std::runtime_error&) {
        stray = true;
    }
    CHECK(stray, "a rotated bank outside the model was accepted");
}

// ---------------------------------------------------------------------------------------
// MoE layers.

struct Geo {
    const char* name;
    int hidden, inner, experts, top_k;
};

void affine(Weights& w, const std::string& name, const mx::Shape& shape, int group, int bits, uint64_t seed,
            float scale = 0.02f) {
    auto dense = mx::random::normal(shape, mx::bfloat16, 0.0f, scale, mx::random::key(seed));
    auto packed = mx::quantize(dense, group, bits);
    mx::eval(packed);
    w.overrides.insert_or_assign(name, Quant{group, bits});
    w.tensors.insert_or_assign(name + ".weight", packed[0]);
    w.tensors.insert_or_assign(name + ".scales", packed[1]);
    w.tensors.insert_or_assign(name + ".biases", packed[2]);
}

struct Layer {
    const char* prefix;
    int gu_group;
    int down_group;
    int gu_bits;
    int down_bits;
    bool shared_signs;
    bool rotated;
    bool dense_shared = false;
};

void add_layer(vf::Model& model, const Geo& g, const Layer& l, uint64_t seed) {
    const int hidden = g.hidden, inner = g.inner, experts = g.experts;
    auto& w = model.weights;
    const std::string mlp = l.prefix;
    const auto routed = mlp + ".switch_mlp";
    w.tensors.insert_or_assign(mlp + ".gate.weight", normal({experts, hidden}, seed, 0.03f));
    affine(w, routed + ".gate_proj", {experts, inner, hidden}, l.gu_group, l.gu_bits, seed + 1);
    affine(w, routed + ".up_proj", {experts, inner, hidden}, l.gu_group, l.gu_bits, seed + 2);
    affine(w, routed + ".down_proj", {experts, hidden, inner}, l.down_group, l.down_bits, seed + 3);
    if (l.dense_shared) {
        w.tensors.insert_or_assign(mlp + ".shared_expert.gate_proj.weight",
                                   normal({inner, hidden}, seed + 4, 0.02f));
        w.tensors.insert_or_assign(mlp + ".shared_expert.up_proj.weight",
                                   normal({inner, hidden}, seed + 5, 0.02f));
        w.tensors.insert_or_assign(mlp + ".shared_expert.down_proj.weight",
                                   normal({hidden, inner}, seed + 6, 0.02f));
        w.tensors.insert_or_assign(mlp + ".shared_expert_gate.weight",
                                   normal({1, hidden}, seed + 7, 0.05f));
    } else {
        affine(w, mlp + ".shared_expert.gate_proj", {inner, hidden}, 128, 8, seed + 4);
        affine(w, mlp + ".shared_expert.up_proj", {inner, hidden}, 128, 8, seed + 5);
        affine(w, mlp + ".shared_expert.down_proj", {hidden, inner}, 128, 8, seed + 6);
        affine(w, mlp + ".shared_expert_gate", {1, hidden}, 64, 8, seed + 7, 0.05f);
    }
    if (!l.rotated) {
        return;
    }
    const int down_block = inner % 256 == 0 ? 256 : 128;
    const auto gate = mask(hidden, 256, static_cast<uint32_t>(seed + 8));
    const auto up = l.shared_signs ? gate : mask(hidden, 256, static_cast<uint32_t>(seed + 9));
    const auto down = mask(inner, down_block, static_cast<uint32_t>(seed + 10));
    model.weights.oqh->add(routed + ".gate_proj", 256, hidden, gate->words.data(), gate->words.size());
    model.weights.oqh->add(routed + ".up_proj", 256, hidden, up->words.data(), up->words.size());
    model.weights.oqh->add(routed + ".down_proj", down_block, inner, down->words.data(), down->words.size());
}

// What the layer must compute, from stock MLX operations and the host transform. `skip`
// leaves out one rotation ('g' gate and up, 'd' down, 's' rotates the shared expert input too)
// to show that the comparison sees each one.
Array reference(const vf::Model& model, const Geo& g, const std::string& mlp, const Array& x, bool exact,
                char skip = 0) {
    const int hidden = g.hidden, experts = g.experts, top_k = g.top_k;
    const auto& w = model.weights;
    const int rows = x.shape(0);
    const auto routed = mlp + ".switch_mlp";
    const auto* bank = model.weights.rotation(routed);
    auto logits = w.linear(x, mlp + ".gate", exact);
    auto probabilities = mx::softmax(logits, -1, true);
    auto candidates = mx::argpartition(probabilities, experts - top_k, -1);
    auto ids = mx::slice(candidates, {0, experts - top_k}, {rows, experts});
    auto scores = mx::take_along_axis(probabilities, ids, -1);
    scores = scores / mx::sum(scores, -1, true);

    const auto rotate = [&](const Array& v, const std::shared_ptr<const oqh::Mask>& m) {
        return m ? host_fwht(v, *m) : v;
    };
    const bool input_rotation = bank && skip != 'g';
    const auto x_gate = input_rotation ? rotate(x, bank->gate) : x;
    const auto x_up = input_rotation ? rotate(x, bank->up) : x;
    Array mixed = x;
    if (rows * top_k < 64) {
        auto gate = w.expert(mx::expand_dims(x_gate, {1, 2}), ids, routed + ".gate_proj");
        auto up = w.expert(mx::expand_dims(x_up, {1, 2}), ids, routed + ".up_proj");
        auto act = vf::silu(gate) * up;
        if (bank && skip != 'd') {
            act = rotate(act, bank->down);
        }
        auto down = w.expert(act, ids, routed + ".down_proj");
        mixed = mx::sum(mx::reshape(down, {rows, top_k, hidden}) * mx::expand_dims(scores, -1), -2);
    } else {
        const auto maps = vf::glm_prefill_moe::stock_route_maps(ids);
        auto gate = w.expert(mx::expand_dims(mx::take(x_gate, maps.row_map, 0), 1), maps.sorted_ids,
                             routed + ".gate_proj", true);
        auto up = w.expert(mx::expand_dims(mx::take(x_up, maps.row_map, 0), 1), maps.sorted_ids,
                           routed + ".up_proj", true);
        auto act = vf::silu(gate) * up;
        if (bank && skip != 'd') {
            act = rotate(act, bank->down);
        }
        auto down = mx::take(w.expert(act, maps.sorted_ids, routed + ".down_proj", true), maps.inverse, 0);
        mixed = mx::sum(mx::reshape(down, {rows, top_k, hidden}) * mx::expand_dims(scores, -1), -2);
    }
    const auto shared = mlp + ".shared_expert";
    const auto xs = skip == 's' ? x_gate : x;
    auto gate = w.linear(xs, shared + ".gate_proj", exact);
    auto up = w.linear(xs, shared + ".up_proj", exact);
    auto down = w.linear(vf::silu(gate) * up, shared + ".down_proj", exact);
    const auto selector_name = mlp + ".shared_expert_gate";
    auto selector = exact ? w.linear(x, selector_name, true) : w.linear_rows(x, selector_name);
    return mixed + mx::sigmoid(selector) * down;
}

void moe_case(const Geo& g, std::span<const Layer> layers) {
    std::printf("== R6 rotated MoE layers, %s (H %d, I %d, E %d, top-%d)\n", g.name, g.hidden, g.inner, g.experts,
                g.top_k);
    const bool prefill_gate_up = vf::flash_prefill_moe::available(g.hidden, g.inner);
    std::printf("   prefill gate/up kernel %s\n", prefill_gate_up ? "on" : "unavailable (no NAX)");

    // Leaving out any one rotation, or rotating the shared expert input, must change the output.
    uint64_t seen[3] = {};
    uint64_t seed = 7000;
    for (const auto& layer : layers) {
        // Build one layer at a time so the 512-expert cases stay within 14 GiB runners.
        vf::Model model(false, false);
        model.top_k = g.top_k;
        model.normalize_top_k = true;
        model.weights.oqh = std::make_unique<oqh::Topology>();
        model.prefill_gate_up = prefill_gate_up;
        add_layer(model, g, layer, seed);
        seed += 100;
        const std::string mlp = layer.prefix;
        if (model.prefill_gate_up) {
            const auto routed = mlp + ".switch_mlp";
            const auto* rotation = model.weights.rotation(routed);
            if (!rotation || rotation->up == rotation->gate) {
                vf::flash_prefill_seg::prewarm(model.weights, routed, g.hidden, model.top_k);
            }
        }
        const bool fused = !layer.rotated || layer.shared_signs;
        if (fused) {
            const auto plan = vf::flash_decode_moe::make_plan(model.weights, mlp, true);
            CHECK(plan && plan->fuse_shared() == !layer.dense_shared,
                  "%s %s: fuse_shared mismatch", g.name, layer.prefix);
        }
        for (int rows : {1, 2, 4, 8}) {
            const bool exact = rows > 1;
            vf::flash_decode_moe::State state;
            const auto x = activations(rows, g.hidden, 8000 + rows);
            const auto layers_before = vf::flash_decode_moe::counts.layers;
            const auto out = vf::moe(model, mlp, x, &state, exact);
            mx::eval(out);
            const bool used = vf::flash_decode_moe::counts.layers == layers_before + 1;
            CHECK(used == fused, "%s %s decode rows %d: fused kernels %s", g.name, layer.prefix, rows,
                  used ? "ran" : "did not run");
            const auto miss = mismatches(out, reference(model, g, mlp, x, exact));
            CHECK(miss == 0, "%s %s decode rows %d: %" PRIu64 " elements differ", g.name, layer.prefix, rows, miss);
            if (rows == 1 && layer.rotated) {
                for (int i = 0; i < 3; ++i) {
                    seen[i] += mismatches(out, reference(model, g, mlp, x, exact, "gds"[i]));
                }
            }
        }
        const auto probes_before = vf::flash_prefill_seg::usage.probes;
        for (int rows : {64, 1024, 2048}) {
            const auto x = activations(rows, g.hidden, 9000 + rows);
            const auto gate_up_before = vf::flash_prefill_moe::usage.calls;
            const auto seg_before = vf::flash_prefill_seg::usage.calls;
            const auto out = vf::moe(model, mlp, x, nullptr);
            mx::eval(out);
            const bool gate_up = vf::flash_prefill_moe::usage.calls != gate_up_before;
            const bool seg = vf::flash_prefill_seg::usage.calls != seg_before;
            const bool seg_expected = model.prefill_gate_up && rows >= 1024 &&
                                      (!layer.rotated || layer.shared_signs);
            CHECK(seg == seg_expected, "%s %s prefill rows %d: seg kernel %s", g.name,
                  layer.prefix, rows, seg ? "ran" : "did not run");
            CHECK(vf::flash_prefill_seg::usage.probes == probes_before,
                  "%s %s prefill rows %d: seg probed mid-request", g.name, layer.prefix, rows);
            std::printf("   %s prefill %d rows: gate/up kernel %s, seg kernel %s\n", layer.prefix, rows,
                        gate_up ? "yes" : "no", seg ? "yes" : "no");
            const auto miss = mismatches(out, reference(model, g, mlp, x, false));
            CHECK(miss == 0, "%s %s prefill rows %d: %" PRIu64 " elements differ", g.name, layer.prefix, rows, miss);
        }
        mx::clear_cache();
    }
    for (int i = 0; i < 3; ++i) {
        CHECK(seen[i] != 0, "%s: the comparison does not see rotation '%c'", g.name, "gds"[i]);
    }
}

void r6_moe() {
    const Layer a3b[] = {
        {"a.mlp", 128, 128, 4, 4, true, true, false},
        {"b.mlp", 128, 128, 4, 5, true, true, true},
        {"q5g32.mlp", 32, 32, 5, 5, true, true, false},
        {"q6g64.mlp", 64, 64, 6, 6, true, true, false},
        {"mixg.mlp", 64, 128, 4, 5, true, true, false},
        {"q8.mlp", 128, 128, 8, 8, true, true, false},
        {"c.mlp", 64, 64, 4, 4, false, true, false},
        {"mtp.layers.0.mlp", 64, 64, 4, 4, true, false, false},
    };
    moe_case(Geo{"a3b", 2048, 512, 256, 8}, a3b);
    const Layer flash[] = {
        {"e.mlp", 128, 128, 4, 4, true, true, false},
        {"f.mlp", 128, 128, 4, 5, true, true, true},
        {"q5.mlp", 128, 128, 5, 5, true, true, false},
        {"q6.mlp", 64, 64, 6, 6, true, true, false},
        {"q8.mlp", 128, 128, 8, 8, true, true, false},
    };
    moe_case(Geo{"80b", 2560, 640, 512, 10}, flash);
}

// ---------------------------------------------------------------------------------------
// GLM-5.3-Flash.

namespace glm = vf::glm53;
namespace gmoe = vf::glm_decode_moe;
constexpr int glm_experts = 16;
constexpr int glm_hidden = glm::hidden;
constexpr int glm_inner = gmoe::intermediate;

struct GlmBank {
    const char* tag;
    int gu_group, gu_bits, down_group, down_bits;
    bool rotate_gate_up, split, rotate_down;
};

// Router rows for 288 experts whose bias keeps every route on the first 16, a routed bank of
// 16 experts and an 8-bit shared expert.
void glm_layer(Weights& w, const std::string& name, const GlmBank& b, uint64_t seed) {
    w.tensors.insert_or_assign(name + ".gate.weight", normal({gmoe::experts, glm_hidden}, seed, 0.02f));
    auto bias = mx::astype(mx::concatenate({mx::full({glm_experts}, 4.0f),
                                            mx::zeros({gmoe::experts - glm_experts})}, 0), mx::bfloat16);
    mx::eval(bias);
    w.tensors.insert_or_assign(name + ".gate.e_score_correction_bias", bias);
    const auto routed = name + ".switch_mlp";
    affine(w, routed + ".gate_proj", {glm_experts, glm_inner, glm_hidden}, b.gu_group, b.gu_bits, seed + 1);
    affine(w, routed + ".up_proj", {glm_experts, glm_inner, glm_hidden}, b.gu_group, b.gu_bits, seed + 2);
    affine(w, routed + ".down_proj", {glm_experts, glm_hidden, glm_inner}, b.down_group, b.down_bits, seed + 3);
    affine(w, name + ".shared_experts.gate_proj", {glm_inner, glm_hidden}, 64, 8, seed + 4);
    affine(w, name + ".shared_experts.up_proj", {glm_inner, glm_hidden}, 64, 8, seed + 5);
    affine(w, name + ".shared_experts.down_proj", {glm_hidden, glm_inner}, 64, 8, seed + 6);
    if (!b.rotate_gate_up && !b.rotate_down) {
        return;
    }
    if (!w.oqh) {
        w.oqh = std::make_unique<oqh::Topology>();
    }
    if (b.rotate_gate_up) {
        const auto gate = mask(glm_hidden, 256, static_cast<uint32_t>(seed + 8));
        const auto up = b.split ? mask(glm_hidden, 256, static_cast<uint32_t>(seed + 9)) : gate;
        w.oqh->add(routed + ".gate_proj", 256, glm_hidden, gate->words.data(), gate->words.size());
        w.oqh->add(routed + ".up_proj", 256, glm_hidden, up->words.data(), up->words.size());
    }
    if (b.rotate_down) {
        const auto down = mask(glm_inner, 256, static_cast<uint32_t>(seed + 10));
        w.oqh->add(routed + ".down_proj", 256, glm_inner, down->words.data(), down->words.size());
    }
}

// The routes and weights of the stock GLM router, of all rows at once or (batched decode)
// of each row alone.
vf::glm_router::Selection glm_routes(const Weights& w, const std::string& name, const Array& x,
                                     bool per_row = false) {
    const auto route = [&](const Array& rows) {
        return vf::glm_router::stock(rows, w.get(name + ".gate.weight"),
                                     w.get(name + ".gate.e_score_correction_bias")).selected;
    };
    auto selected = route(x);
    if (per_row && x.shape(0) > 1) {
        std::vector<Array> ids, weights;
        for (int r = 0; r < x.shape(0); ++r) {
            auto one = route(glm::row_slice(x, r, r + 1));
            ids.push_back(one.ids);
            weights.push_back(one.weights);
        }
        selected = {mx::concatenate(ids, 0), mx::concatenate(weights, 0)};
    }
    mx::eval(selected.ids, selected.weights);
    return selected;
}

// What a GLM layer must compute, from stock MLX operations and the host transform. `skip`
// leaves out one rotation ('g' gate and up, 'd' down) or rotates the shared expert input too
// ('s'). 64 rows or more take the sorted gathered QMM, as the sorted prefill does.
// Batched decode is row exact: with `per_row` each row runs alone.
Array glm_reference(const Weights& w, const std::string& name, const Array& x, bool routed_only = false,
                    char skip = 0, bool per_row = false) {
    const int rows = x.shape(0);
    if (per_row && rows > 1) {
        std::vector<Array> parts;
        for (int r = 0; r < rows; ++r) {
            parts.push_back(glm_reference(w, name, glm::row_slice(x, r, r + 1), routed_only, skip));
        }
        auto out = mx::concatenate(parts, 0);
        mx::eval(out);
        return out;
    }
    const auto routed = name + ".switch_mlp.";
    const auto* bank = w.rotation(name + ".switch_mlp");
    const auto rotate = [&](const Array& v, const std::shared_ptr<const oqh::Mask>& m) {
        return m ? host_fwht(v, *m) : v;
    };
    const bool input_rotation = bank && skip != 'g';
    const auto x_gate = input_rotation ? rotate(x, bank->gate) : x;
    const auto x_up = input_rotation ? rotate(x, bank->up) : x;
    const auto [ids, weights] = glm_routes(w, name, x);
    Array down = x;
    if (rows < 64) {
        auto gate = w.expert(mx::expand_dims(x_gate, {1, 2}), ids, routed + "gate_proj");
        auto up = w.expert(mx::expand_dims(x_up, {1, 2}), ids, routed + "up_proj");
        auto act = vf::glm_prefill_moe::clamped_swiglu(gate, up);
        if (bank && skip != 'd') {
            act = rotate(act, bank->down);
        }
        down = w.expert(act, ids, routed + "down_proj");
    } else {
        const auto maps = vf::glm_prefill_moe::stock_route_maps(ids);
        auto gate = w.expert(mx::expand_dims(mx::take(x_gate, maps.row_map, 0), 1), maps.sorted_ids,
                             routed + "gate_proj", true);
        auto up = w.expert(mx::expand_dims(mx::take(x_up, maps.row_map, 0), 1), maps.sorted_ids,
                           routed + "up_proj", true);
        auto act = vf::glm_prefill_moe::clamped_swiglu(gate, up);
        if (bank && skip != 'd') {
            act = rotate(act, bank->down);
        }
        down = mx::take(w.expert(act, maps.sorted_ids, routed + "down_proj", true), maps.inverse, 0);
    }
    auto mixed = mx::astype(mx::sum(glm::fp32(mx::reshape(down, {rows, gmoe::top_k, glm_hidden})) *
                                        mx::expand_dims(weights, -1), 1), x.dtype());
    if (routed_only) {
        return mixed;
    }
    return mixed + glm::mlp(w, name + ".shared_experts", skip == 's' ? x_gate : x);
}

// The fused decode plan of a 16-expert bank, bound as make_plan binds a 288-expert one.
std::optional<gmoe::Plan> glm_plan(const Weights& w, const std::string& name, int group) {
    const auto rotation = gmoe::fused_rotation(w, name);
    if (!rotation) {
        return std::nullopt;
    }
    using vf::flash_decode_moe::projection;
    const auto routed = name + ".switch_mlp.";
    const auto shared = name + ".shared_experts.";
    auto gate = projection(w, routed + "gate_proj", glm_hidden, glm_inner, 4, group, glm_experts, true);
    auto up = projection(w, routed + "up_proj", glm_hidden, glm_inner, 4, group, glm_experts, true);
    auto down = projection(w, routed + "down_proj", glm_inner, glm_hidden, 4, group, glm_experts, true);
    auto sg = projection(w, shared + "gate_proj", glm_hidden, glm_inner, 8, 64, 0, false);
    auto su = projection(w, shared + "up_proj", glm_hidden, glm_inner, 8, 64, 0, false);
    auto sd = projection(w, shared + "down_proj", glm_inner, glm_hidden, 8, 64, 0, false);
    if (!gate || !up || !down || !sg || !su || !sd) {
        return std::nullopt;
    }
    return gmoe::Plan{*gate, *up, *down, *sg, *su, *sd, group, 64, rotation->first, rotation->second};
}

// Relative L2 distance of `actual` from the FP32 routed product of the unfolded weights:
// each rotated weight row r becomes s * (H r) / sqrt(B), the unrotated row it encodes.
double glm_unfolded_error(const Weights& w, const oqh::Bank* bank, const std::string& name, const Array& x,
                          const Array& actual) {
    const auto routed = name + ".switch_mlp.";
    const auto [ids, weights] = glm_routes(w, name, x);
    const auto ids32 = mx::astype(ids, mx::int32);
    mx::eval(ids32);
    const auto unfold = [](Array dense, const oqh::Mask* m) {
        if (!m) {
            return dense;
        }
        const int n = dense.shape(0), k = dense.shape(1), block = m->block;
        std::vector<float> h(static_cast<size_t>(block) * block);
        for (int i = 0; i < block; ++i) {
            for (int j = 0; j < block; ++j) {
                h[static_cast<size_t>(i) * block + j] =
                    ((__builtin_popcount(static_cast<unsigned>(i & j)) & 1) ? -1.0f : 1.0f) /
                    std::sqrt(static_cast<float>(block));
            }
        }
        std::vector<float> signs(k);
        for (int c = 0; c < k; ++c) {
            const int s = c % m->cols;
            signs[c] = ((m->words[s / 32] >> (s % 32)) & 1u) ? -1.0f : 1.0f;
        }
        auto blocks = mx::matmul(mx::reshape(dense, {n, k / block, block}), Array(h.data(), {block, block}));
        return mx::multiply(mx::reshape(blocks, {n, k}), Array(signs.data(), {k}));
    };
    const auto dense = [&](const std::string& proj, int e, const oqh::Mask* m) {
        const auto base = routed + proj;
        const auto q = w.quant(base);
        const auto pick = [&](const Array& a) { return mx::take(a, Array(e), 0); };
        auto d = mx::dequantize(pick(w.get(base + ".weight")), pick(w.get(base + ".scales")),
                                pick(w.get(base + ".biases")), q.group_size, q.bits, "affine",
                                std::nullopt, mx::float32);
        return unfold(d, m);
    };
    const int rows = x.shape(0);
    const auto xf = glm::fp32(x);
    std::vector<Array> outputs;
    for (int r = 0; r < rows; ++r) {
        const auto xr = mx::reshape(mx::slice(xf, {r, 0}, {r + 1, glm_hidden}), {glm_hidden, 1});
        Array sum = mx::zeros({glm_hidden, 1}, mx::float32);
        for (int j = 0; j < gmoe::top_k; ++j) {
            const int e = ids32.data<int32_t>()[r * gmoe::top_k + j];
            const auto g = mx::minimum(mx::matmul(dense("gate_proj", e, bank ? bank->gate.get() : nullptr), xr),
                                       Array(10.0f));
            const auto u = mx::clip(mx::matmul(dense("up_proj", e, bank ? bank->up.get() : nullptr), xr),
                                    Array(-10.0f), Array(10.0f));
            const auto a = g * mx::sigmoid(g) * u;
            const auto d = mx::matmul(dense("down_proj", e, bank ? bank->down.get() : nullptr), a);
            sum = sum + mx::slice(weights, {r, j}, {r + 1, j + 1}) * d;
            mx::eval(sum);
        }
        outputs.push_back(mx::reshape(sum, {1, glm_hidden}));
    }
    const auto expected = mx::concatenate(outputs, 0);
    const auto error = mx::sqrt(mx::sum(mx::square(glm::fp32(actual) - expected))) /
                       mx::sqrt(mx::sum(mx::square(expected)));
    mx::eval(error);
    return error.item<float>();
}

void glm_stock_case(const GlmBank& b, uint64_t seed) {
    Weights w;
    const auto name = glm::layer_name(3) + ".mlp";
    glm_layer(w, name, b, seed);
    CHECK(!gmoe::make_plan(w, name), "%s: a 16-expert bank bound the 288-expert fused plan", b.tag);
    CHECK(gmoe::fused_rotation(w, name).has_value() == !b.split,
          "%s: fused rotation %s", b.tag, b.split ? "accepted split signs" : "refused shared signs");
    const vf::glm_schedule::Decode fused(8, 0);
    uint64_t seen[3] = {};
    for (int rows : {1, 2, 4, 8, 64, 256}) {
        gmoe::State state;
        const auto x = activations(rows, glm_hidden, seed + 100 + rows);
        const auto before = gmoe::counts.layers;
        const auto out = glm::moe(w, name, x, 3, rows >= 64, state, rows == 1 ? &fused : nullptr);
        mx::eval(out);
        CHECK(gmoe::counts.layers == before, "%s rows %d: the fused decode kernels ran", b.tag, rows);
        const auto miss = mismatches(out, glm_reference(w, name, x));
        CHECK(miss == 0, "%s rows %d: %" PRIu64 " elements differ", b.tag, rows, miss);
        if (rows == 2) {
            for (int i = 0; i < 3; ++i) {
                seen[i] += mismatches(out, glm_reference(w, name, x, false, "gds"[i]));
            }
        }
    }
    for (int i = 0; i < 3; ++i) {
        const bool rotated = i == 1 ? b.rotate_down : b.rotate_gate_up;
        CHECK(!rotated || seen[i] != 0, "%s: the comparison does not see rotation '%c'", b.tag, "gds"[i]);
    }
    if (b.rotate_gate_up || b.rotate_down) {
        gmoe::State state;
        const auto x = activations(2, glm_hidden, seed + 900);
        const auto routed = glm::moe(w, name, x, 3, false, state, nullptr, true);
        const auto* bank = w.rotation(name + ".switch_mlp");
        const double error = glm_unfolded_error(w, bank, name, x, routed);
        auto rotations = std::move(w.oqh);
        const auto plain = glm::moe(w, name, x, 3, false, state, nullptr, true);
        const double without = glm_unfolded_error(w, rotations->find(name + ".switch_mlp"), name, x, plain);
        w.oqh = std::move(rotations);
        std::printf("   %s Tier B: relative L2 %.3g, without rotation %.3g\n", b.tag, error, without);
        CHECK(error < 1e-2, "%s: rotated routed output differs from the unfolded product by %g", b.tag, error);
        CHECK(without > 0.5, "%s: dropping the rotation kept the output close (%g)", b.tag, without);
    }
    mx::clear_cache();
}

void glm_fused_case(const GlmBank& b, uint64_t seed) {
    Weights w;
    const auto name = glm::layer_name(3) + ".mlp";
    glm_layer(w, name, b, seed);
    const auto plan = glm_plan(w, name, b.gu_group);
    CHECK(plan.has_value(), "%s: no fused plan", b.tag);
    if (!plan) {
        return;
    }
    struct EnvGuard {
        std::optional<std::string> saved;
        EnvGuard() {
            if (const char* v = std::getenv("VESPERFORGE_GLM_DECODE_MOE_ROTATED_SHARED")) {
                saved = v;
                unsetenv("VESPERFORGE_GLM_DECODE_MOE_ROTATED_SHARED");
            }
        }
        ~EnvGuard() {
            if (saved) {
                setenv("VESPERFORGE_GLM_DECODE_MOE_ROTATED_SHARED", saved->c_str(), 1);
            }
        }
    } env_guard;
    const bool rotated = b.rotate_gate_up || b.rotate_down;
    CHECK(plan->rotated() == rotated && plan->fuses_shared(true),
          "%s: plan rotation or shared fusion is wrong", b.tag);
    const auto& gate = w.get(name + ".gate.weight");
    const auto& bias = w.get(name + ".gate.e_score_correction_bias");
    const auto score = [&](const Array& x) {
        auto s = vf::glm_router::score(x, gate, bias, false);
        return std::pair{s[0], s[1]};
    };
    const auto select = [&](const Array& sg, const Array& bi) {
        auto r = vf::glm_router::select(sg, bi);
        return std::pair{r.ids, r.weights};
    };
    const auto& v2 = gmoe::v2_status(*plan, score, select);
    std::printf("   %s fused decode: gate_rows=%d down_rows=%d select=%d\n", b.tag, v2.gate_rows,
                v2.down_rows & ~gmoe::zero_barrier, v2.select);
    // The kernels on their own, at every width and variant, with routes given and selected.
    for (int lanes : {1, 2, 4}) {
        const auto x = activations(lanes, glm_hidden, seed + 200 + lanes);
        const auto [ids, weights] = glm_routes(w, name, x, true);
        const auto expected = glm_reference(w, name, x, true, 0, true);
        for (int gate_rows : {2, 4}) {
            for (int down_rows : {2, 4, gmoe::zero_barrier | gmoe::zero_barrier_rows}) {
                const auto act = gmoe::activate_rows(*plan, x, &ids, false, gate_rows).out;
                const auto out = gmoe::combine_rows(*plan, act, ids, weights, false, down_rows);
                const auto miss = mismatches(out, expected);
                CHECK(miss == 0, "%s lanes %d gate %d down %d: %" PRIu64 " elements differ", b.tag, lanes,
                      gate_rows, down_rows, miss);
            }
            auto [sg, bi] = score(x);
            auto picked = gmoe::activate_rows(*plan, x, nullptr, false, gate_rows, &sg, &bi);
            const auto out = gmoe::combine_rows(*plan, picked.out, *picked.ids, *picked.weights, false, 2);
            const auto miss = mismatches(out, expected);
            CHECK(miss == 0, "%s lanes %d in-kernel routes gate %d: %" PRIu64 " elements differ", b.tag, lanes,
                  gate_rows, miss);
        }
        {
            const auto act = gmoe::activate_rows(*plan, x, &ids, true, 2).out;
            const auto out = gmoe::combine_rows(*plan, act, ids, weights, true, 2);
            const auto miss = mismatches(out, glm_reference(w, name, x, false, 0, true));
            CHECK(miss == 0, "%s lanes %d fused shared expert: %" PRIu64 " elements differ", b.tag, lanes, miss);
        }
        if (lanes > 1) {
            const bool fuse_shared = plan->fuses_shared(true);
            auto out = glm::moe_decode_v2_apply(w, name, x, 3, *plan, v2, fuse_shared, std::nullopt);
            if (!fuse_shared) {
                out = out + glm::batch_shared_expert(w, name, x);
            }
            const auto miss = mismatches(out, glm_reference(w, name, x, false, 0, true));
            CHECK(miss == 0, "%s lanes %d moe_decode_v2_apply: %" PRIu64 " elements differ", b.tag, lanes, miss);
        }
    }
    // The layer: v2 at one row, v1 with the stock comparison, and the batched MTP rows.
    for (const uint32_t flags : {8u, 8u | 16u}) {
        const vf::glm_schedule::Decode decode(flags, 0);
        gmoe::State state;
        state.plans.get(vf::precision::current().effective(), [&] { return plan; });
        const auto x = activations(1, glm_hidden, seed + 300 + flags);
        const auto before = gmoe::counts.layers;
        const auto out = glm::moe(w, name, x, 3, false, state, &decode);
        mx::eval(out);
        CHECK(gmoe::counts.layers == before + 1, "%s flags %u: the fused decode kernels did not run", b.tag, flags);
        const auto miss = mismatches(out, glm_reference(w, name, x));
        CHECK(miss == 0, "%s flags %u layer: %" PRIu64 " elements differ", b.tag, flags, miss);
    }
    for (int rows : {2, 3, 4}) {
        const vf::glm_schedule::Decode decode(8, 0);
        gmoe::State state;
        state.plans.get(vf::precision::current().effective(), [&] { return plan; });
        std::vector<gmoe::State> lanes(rows);
        std::vector<gmoe::State*> fallback;
        for (auto& lane : lanes) {
            fallback.push_back(&lane);
        }
        const auto x = activations(rows, glm_hidden, seed + 400 + rows);
        const auto out = vf::glm_mtp::detail::batch_moe_rows(w, name, x, state, fallback, 3, decode);
        const auto miss = mismatches(out, glm_reference(w, name, x, false, 0, true));
        CHECK(miss == 0, "%s batched MTP rows %d: %" PRIu64 " elements differ", b.tag, rows, miss);
    }
    if (rotated) {
        const vf::glm_schedule::Decode decode(8, 0);
        gmoe::State state;
        state.plans.get(vf::precision::current().effective(), [&] { return plan; });
        const auto x = activations(1, glm_hidden, seed + 900);
        const auto routed = glm::moe(w, name, x, 3, false, state, &decode, true);
        const double error = glm_unfolded_error(w, w.rotation(name + ".switch_mlp"), name, x, routed);
        std::printf("   %s Tier B (fused): relative L2 %.3g\n", b.tag, error);
        CHECK(error < 1e-2, "%s: fused rotated output differs from the unfolded product by %g", b.tag, error);
    }
    mx::clear_cache();
}

void r7_glm() {
    std::printf("== R7 GLM rotated banks\n");
    // The released layout: gate and up b4 g128, down b5 g128, blocks of 256.
    glm_stock_case({"real-b4b5g128", 128, 4, 128, 5, true, false, true}, 11000);
    glm_stock_case({"split-g64", 64, 4, 64, 4, true, true, true}, 12000);
    glm_stock_case({"gate-only-g128", 128, 4, 128, 5, true, false, false}, 13000);
    glm_stock_case({"plain-g128", 128, 4, 128, 5, false, false, false}, 14000);
    glm_fused_case({"fused-g64", 64, 4, 64, 4, true, false, true}, 15000);
    glm_fused_case({"fused-input-g64", 64, 4, 64, 4, true, false, false}, 16000);
    glm_fused_case({"fused-down-g64", 64, 4, 64, 4, false, false, true}, 17000);
    glm_fused_case({"fused-plain-g64", 64, 4, 64, 4, false, false, false}, 18000);
}

void r8_glm_bank_table() {
    std::printf("== R8 GLM bank table\n");
    const auto gate = mask(glm_hidden, 256, 91);
    const auto down = mask(glm_inner, 256, 92);
    const auto nextn = glm::layer_name(glm::layers);
    // NextN aliases take the canonical prefix together with their rotations.
    for (const char* alias : {"model.layers.45.", "language_model.model.layers.45."}) {
        Weights w;
        w.oqh = std::make_unique<oqh::Topology>();
        const auto routed = std::string(alias) + "mlp.switch_mlp";
        w.tensors.emplace(routed + ".gate_proj.weight", mx::zeros({1}, mx::uint32));
        w.oqh->add(routed + ".gate_proj", 256, glm_hidden, gate->words.data(), gate->words.size());
        vf::glm_mtp::canonicalize(w);
        CHECK(!w.rotation(routed) && w.rotation(nextn + ".mlp.switch_mlp") &&
                  w.rotation(nextn + ".mlp.switch_mlp")->gate,
              "alias %s kept its rotated bank name", alias);
        CHECK(w.has(nextn + ".mlp.switch_mlp.gate_proj.weight"), "alias %s kept its tensor name", alias);
    }
    // The load check: trunk banks 3 to 44, the NextN bank only with NextN.
    const auto check = [&](const std::string& layer, bool nextn_loads, bool overlay = false) {
        vf::Model model(false, false);
        model.mtp_requested = nextn_loads;
        auto& w = model.weights;
        w.oqh = std::make_unique<oqh::Topology>();
        const auto routed = layer + ".mlp.switch_mlp";
        affine(w, routed + ".down_proj", {2, 128, glm_inner}, 128, 5, 93);
        if (overlay) {
            w.tensors.insert_or_assign(routed + ".down_proj.fast.weight", mx::zeros({1}, mx::uint32));
        }
        w.oqh->add(routed + ".down_proj", 256, glm_inner, down->words.data(), down->words.size());
        try {
            vf::check_glm_oqh(model);
        } catch (const std::runtime_error&) {
            return false;
        }
        return true;
    };
    CHECK(check(glm::layer_name(3), false) && check(glm::layer_name(44), false), "a trunk bank was refused");
    CHECK(check(nextn, true), "the NextN bank was refused with NextN loaded");
    CHECK(!check(nextn, false), "the NextN bank was accepted without NextN");
    CHECK(!check(glm::layer_name(2), true), "a dense layer bank was accepted");
    CHECK(!check(glm::layer_name(3), false, true), "a rotated bank with a hot weight overlay was accepted");
}

// ---------------------------------------------------------------------------------------
// DeepSeek-V4.1.

namespace ds = vf::dsv41;
constexpr int ds_hidden = 512, ds_inner = 256, ds_experts = 8, ds_top = 4;

struct DsBank {
    const char* tag;
    int gu_bits, gu_group, down_bits, down_group;
    bool rotate_gate_up, split, rotate_down;
};

ds::Config ds_config() {
    ds::Config cfg;
    cfg.hidden_size = ds_hidden;
    cfg.moe_inter_dim = ds_inner;
    return cfg;
}

// A routed bank `<ffn>.experts` and zero BF16 shared experts, so the layer output is the
// routed sum alone.
void ds_layer(Weights& w, const std::string& ffn, const DsBank& b, uint64_t seed) {
    const auto ep = ffn + ".experts";
    affine(w, ep + ".w1", {ds_experts, ds_inner, ds_hidden}, b.gu_group, b.gu_bits, seed + 1);
    affine(w, ep + ".w3", {ds_experts, ds_inner, ds_hidden}, b.gu_group, b.gu_bits, seed + 2);
    affine(w, ep + ".w2", {ds_experts, ds_hidden, ds_inner}, b.down_group, b.down_bits, seed + 3);
    const auto sp = ffn + ".shared_experts";
    w.tensors.insert_or_assign(sp + ".w1.weight", mx::zeros({ds_inner, ds_hidden}, mx::bfloat16));
    w.tensors.insert_or_assign(sp + ".w3.weight", mx::zeros({ds_inner, ds_hidden}, mx::bfloat16));
    w.tensors.insert_or_assign(sp + ".w2.weight", mx::zeros({ds_hidden, ds_inner}, mx::bfloat16));
    if (!b.rotate_gate_up && !b.rotate_down) {
        return;
    }
    if (!w.oqh) {
        w.oqh = std::make_unique<oqh::Topology>();
    }
    if (b.rotate_gate_up) {
        const auto gate = mask(ds_hidden, 256, static_cast<uint32_t>(seed + 8));
        const auto up = b.split ? mask(ds_hidden, 256, static_cast<uint32_t>(seed + 9)) : gate;
        w.oqh->add(ep + ".w1", 256, ds_hidden, gate->words.data(), gate->words.size());
        w.oqh->add(ep + ".w3", 256, ds_hidden, up->words.data(), up->words.size());
    }
    if (b.rotate_down) {
        const auto down = mask(ds_inner, 128, static_cast<uint32_t>(seed + 10));
        w.oqh->add(ep + ".w2", 128, ds_inner, down->words.data(), down->words.size());
    }
}

// Routes of `rows` tokens over the 8 experts with FP32 weights, as the router hands them over.
ds::GateSelection ds_routes(int rows, uint64_t seed) {
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::vector<uint32_t> ids;
    std::vector<float> weights;
    std::uniform_real_distribution<float> unit(0.1f, 1.0f);
    for (int r = 0; r < rows; ++r) {
        std::vector<uint32_t> all(ds_experts);
        std::iota(all.begin(), all.end(), 0u);
        std::shuffle(all.begin(), all.end(), rng);
        for (int k = 0; k < ds_top; ++k) {
            ids.push_back(all[k]);
            weights.push_back(unit(rng));
        }
    }
    Array idx(ids.data(), {rows, ds_top}, mx::uint32);
    Array wt(weights.data(), {rows, ds_top}, mx::float32);
    mx::eval(idx, wt);
    return {idx, wt};
}

// The layer from stock MLX operations and the host transform. `sorted` mirrors the sorted
// prefill, which weighs the activations in its fused SwiGLU kernel. `skip` leaves out one
// rotation ('g' w1 and w3, 'd' w2).
Array ds_reference(const Weights& w, const std::string& ffn, const Array& x, const ds::GateSelection& sel,
                   bool sorted, char skip = 0) {
    const auto cfg = ds_config();
    const auto ep = ffn + ".experts";
    const auto* bank = w.rotation(ep);
    const auto rotate = [&](const Array& v, const std::shared_ptr<const oqh::Mask>& m) {
        return m ? host_fwht(v, *m) : v;
    };
    const bool input = bank && skip != 'g';
    const auto x1 = input ? rotate(x, bank->gate) : x;
    const auto x3 = input ? rotate(x, bank->up) : x;
    const auto down_rotate = [&](const Array& v) { return bank && skip != 'd' ? rotate(v, bank->down) : v; };
    const int n = x.shape(0);
    auto ord = mx::argsort(sel.indices, -1);
    auto idx = mx::take_along_axis(sel.indices, ord, -1);
    auto wt = mx::take_along_axis(sel.weights, ord, -1);
    Array down = x;
    if (sorted) {
        auto flat = mx::reshape(idx, {-1});
        auto order = mx::argsort(flat);
        auto ids = mx::take(flat, order, 0);
        auto row_map = mx::floor_divide(order, Array(ds_top, mx::uint32));
        auto inverse = mx::argsort(order);
        auto g = w.expert(mx::expand_dims(mx::take(x1, row_map, 0), 1), ids, ep + ".w1", true);
        auto u = w.expert(mx::expand_dims(mx::take(x3, row_map, 0), 1), ids, ep + ".w3", true);
        auto weighted = ds::swiglu_clamped_weighted_bf16_gpu(g, u, mx::take(mx::reshape(wt, {-1}), order, 0),
                                                            cfg.swiglu_limit);
        auto out = w.expert(down_rotate(weighted), ids, ep + ".w2", true);
        down = mx::reshape(mx::take(mx::squeeze(out, 1), inverse, 0), {n, ds_top, ds_hidden});
    } else {
        auto g = w.expert(mx::expand_dims(mx::expand_dims(x1, 1), 2), idx, ep + ".w1");
        auto u = w.expert(mx::expand_dims(mx::expand_dims(x3, 1), 2), idx, ep + ".w3");
        auto act = ds::swiglu_clamped(g, u, cfg.swiglu_limit);
        auto weighted = mx::astype(mx::multiply(act, mx::expand_dims(mx::expand_dims(wt, -1), -1)), x.dtype());
        down = mx::squeeze(w.expert(down_rotate(weighted), idx, ep + ".w2"), 2);
    }
    return ds::moe_sum_routed_shared(down, mx::zeros({n, ds_hidden}, mx::bfloat16));
}

// Relative L2 distance of `actual` from the FP32 routed sum of the unfolded weights.
double ds_unfolded_error(const Weights& w, const oqh::Bank* bank, const std::string& ffn, const Array& x,
                         const ds::GateSelection& sel, const Array& actual) {
    const auto cfg = ds_config();
    const auto ep = ffn + ".experts";
    const auto unfold = [](Array dense, const oqh::Mask* m) {
        if (!m) {
            return dense;
        }
        const int n = dense.shape(0), k = dense.shape(1), block = m->block;
        std::vector<float> h(static_cast<size_t>(block) * block);
        for (int i = 0; i < block; ++i) {
            for (int j = 0; j < block; ++j) {
                h[static_cast<size_t>(i) * block + j] = ((__builtin_popcount(static_cast<unsigned>(i & j)) & 1) ? -1.0f : 1.0f) /
                                                        std::sqrt(static_cast<float>(block));
            }
        }
        std::vector<float> signs(k);
        for (int c = 0; c < k; ++c) {
            const int s = c % m->cols;
            signs[c] = ((m->words[s / 32] >> (s % 32)) & 1u) ? -1.0f : 1.0f;
        }
        auto blocks = mx::matmul(mx::reshape(dense, {n, k / block, block}), Array(h.data(), {block, block}));
        return mx::multiply(mx::reshape(blocks, {n, k}), Array(signs.data(), {k}));
    };
    const auto dense = [&](const char* proj, int e, const oqh::Mask* m) {
        const auto base = ep + proj;
        const auto q = w.quant(base);
        const auto pick = [&](const Array& a) { return mx::take(a, Array(e), 0); };
        return unfold(mx::dequantize(pick(w.get(base + ".weight")), pick(w.get(base + ".scales")),
                                     pick(w.get(base + ".biases")), q.group_size, q.bits, "affine", std::nullopt,
                                     mx::float32), m);
    };
    const auto ids = mx::astype(sel.indices, mx::int32);
    mx::eval(ids);
    const auto xf = mx::astype(x, mx::float32);
    std::vector<Array> rows;
    for (int r = 0; r < x.shape(0); ++r) {
        const auto xr = mx::reshape(mx::slice(xf, {r, 0}, {r + 1, ds_hidden}), {ds_hidden, 1});
        Array sum = mx::zeros({ds_hidden, 1}, mx::float32);
        for (int k = 0; k < ds_top; ++k) {
            const int e = ids.data<int32_t>()[r * ds_top + k];
            const auto g = mx::minimum(mx::matmul(dense(".w1", e, bank ? bank->gate.get() : nullptr), xr),
                                       Array(cfg.swiglu_limit));
            const auto u = mx::clip(mx::matmul(dense(".w3", e, bank ? bank->up.get() : nullptr), xr),
                                    Array(-cfg.swiglu_limit), Array(cfg.swiglu_limit));
            const auto a = g * mx::sigmoid(g) * u * mx::slice(sel.weights, {r, k}, {r + 1, k + 1});
            sum = sum + mx::matmul(dense(".w2", e, bank ? bank->down.get() : nullptr), a);
            mx::eval(sum);
        }
        rows.push_back(mx::reshape(sum, {1, ds_hidden}));
    }
    const auto expected = mx::concatenate(rows, 0);
    const auto error = mx::sqrt(mx::sum(mx::square(mx::astype(actual, mx::float32) - expected))) /
                       mx::sqrt(mx::sum(mx::square(expected)));
    mx::eval(error);
    return error.item<float>();
}

void ds_case(const DsBank& b, const std::string& ffn, uint64_t seed) {
    Weights w;
    ds_layer(w, ffn, b, seed);
    const auto cfg = ds_config();
    const bool rotated = b.rotate_gate_up || b.rotate_down;
    const auto fusable_for = [&](int rows) {
        return !b.split && rows <= ds::moe_fused::kMaxRows &&
               ds::moe_fused::supported_affine_spec(b.gu_bits, b.gu_group, rows);
    };
    uint64_t seen[2] = {};
    struct Run { int rows; bool exact; };
    for (const auto [rows, exact] : {Run{1, true}, Run{2, true}, Run{4, true}, Run{6, true}, Run{16, true},
                                     Run{17, true}, Run{64, false}}) {
        const auto x = activations(rows, ds_hidden, seed + 100 + rows);
        const auto sel = ds_routes(rows, seed + 200 + rows);
        const auto before = ds::moe_fused::calls;
        const auto out = ds::moe_forward_routed(x, sel, w, ffn, cfg, exact);
        mx::eval(out);
        const bool sorted = !exact && rows >= 64;
        const bool fused = ds::moe_fused::calls != before;
        CHECK(fused == (!sorted && fusable_for(rows)), "%s %s rows %d: fused kernels %s", b.tag, ffn.c_str(), rows,
              fused ? "ran" : "did not run");
        const auto miss = mismatches(out, ds_reference(w, ffn, x, sel, sorted));
        CHECK(miss == 0, "%s %s rows %d: %" PRIu64 " elements differ", b.tag, ffn.c_str(), rows, miss);
        if (rows == 4 && rotated) {
            for (int i = 0; i < 2; ++i) {
                seen[i] += mismatches(out, ds_reference(w, ffn, x, sel, sorted, "gd"[i]));
            }
        }
    }
    CHECK(!b.rotate_gate_up || seen[0] != 0, "%s: the comparison does not see the w1/w3 rotation", b.tag);
    CHECK(!b.rotate_down || seen[1] != 0, "%s: the comparison does not see the w2 rotation", b.tag);
    if (rotated) {
        const auto x = activations(2, ds_hidden, seed + 900);
        const auto sel = ds_routes(2, seed + 901);
        const auto out = ds::moe_forward_routed(x, sel, w, ffn, cfg, true);
        const auto* bank = w.rotation(ffn + ".experts");
        const double error = ds_unfolded_error(w, bank, ffn, x, sel, out);
        auto rotations = std::move(w.oqh);
        const auto plain = ds::moe_forward_routed(x, sel, w, ffn, cfg, true);
        const double without = ds_unfolded_error(w, rotations->find(ffn + ".experts"), ffn, x, sel, plain);
        w.oqh = std::move(rotations);
        std::printf("   %s Tier B: relative L2 %.3g, without rotation %.3g\n", b.tag, error, without);
        CHECK(error < 1e-2, "%s: rotated output differs from the unfolded product by %g", b.tag, error);
        CHECK(without > 0.5, "%s: dropping the rotation kept the output close (%g)", b.tag, without);
    }
    mx::clear_cache();
}

void r9_deepseek() {
    std::printf("== R9 DeepSeek rotated banks\n");
    ds_case({"fused-q2g64", 2, 64, 2, 64, true, false, true}, "layers.0.ffn", 21000);
    ds_case({"fused-q3g64", 3, 64, 3, 64, true, false, true}, "layers.1.ffn", 22000);
    ds_case({"q4g128-q5g128", 4, 128, 5, 128, true, false, true}, "layers.2.ffn", 23000);
    ds_case({"split-q3g64", 3, 64, 3, 64, true, true, true}, "layers.3.ffn", 24000);
    ds_case({"input-only-q3g64", 3, 64, 3, 64, true, false, false}, "layers.4.ffn", 25000);
    ds_case({"down-only-q3g64", 3, 64, 3, 64, false, false, true}, "layers.5.ffn", 26000);
    ds_case({"plain-q3g64", 3, 64, 3, 64, false, false, false}, "layers.6.ffn", 27000);
    ds_case({"dspark-q3g64", 3, 64, 3, 64, true, false, true}, "mtp.0.ffn", 28000);
    // The bank table names DeepSeek projections w1, w3 and w2.
    oqh::Topology t;
    const auto a = mask(ds_hidden, 256, 1);
    t.add("layers.9.ffn.experts.w3", 256, ds_hidden, a->words.data(), a->words.size());
    t.add("layers.9.ffn.experts.w1", 256, ds_hidden, a->words.data(), a->words.size());
    const auto* bank = t.find("layers.9.ffn.experts");
    CHECK(bank && bank->gate && bank->gate == bank->up && !bank->down, "w1 and w3 with equal signs share a mask");
    bool refused = false;
    try {
        t.add("layers.9.ffn.shared_experts.w1", 256, ds_hidden, a->words.data(), a->words.size());
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    CHECK(refused, "a shared expert projection was accepted");
    refused = false;
    try {
        t.add("layers.9.ffn.experts.gate_proj", 256, ds_hidden, a->words.data(), a->words.size());
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    CHECK(refused, "a switch_mlp projection name was accepted on a DeepSeek bank");

    // The load check reads w1, w3 and w2 and accepts trunk layers, and DSpark stages only
    // when they load.
    const auto check = [&](const std::string& ffn, int stages, const char* non_affine = nullptr) {
        ds::Model model;
        model.prefix = "";
        model.config.num_layers = 2;
        model.config.dspark_num_stages = stages;
        model.config.dspark_target_layer_ids = stages > 0 ? std::vector<int>{1} : std::vector<int>{};
        ds_layer(model.weights, ffn, {"check", 3, 64, 3, 64, true, false, true}, 29000);
        if (non_affine) {
            model.weights.modes.insert_or_assign(ffn + ".experts." + non_affine, vf::QuantMode::mxfp4);
        }
        try {
            vf::check_deepseek_oqh(model);
        } catch (const std::runtime_error& error) {
            std::printf("   refused %s: %s\n", ffn.c_str(), error.what());
            return false;
        }
        return true;
    };
    CHECK(check("layers.0.ffn", 0) && check("layers.1.ffn", 0), "a trunk bank was refused");
    CHECK(check("mtp.0.ffn", 1), "the DSpark bank was refused with DSpark loaded");
    CHECK(!check("mtp.0.ffn", 0), "the DSpark bank was accepted without DSpark");
    CHECK(!check("layers.2.ffn", 0), "a bank past the last layer was accepted");
    CHECK(!check("layers.0.ffn", 0, "w2") && !check("layers.0.ffn", 0, "w1"), "a rotated mxfp4 projection was accepted");
}

void check_trellis_load_layout() {
    constexpr auto sparse_plan = vf::precision::c_ds41_prefill;
    CHECK(vf::deepseek_plan_supported(sparse_plan, true), "DeepSeek accepts the sparse prefill candidate");
    CHECK(!vf::deepseek_plan_supported(sparse_plan), "DeepSeek rejects the sparse prefill bit in decode");
    vf::Model model(false, false);
    auto& ds = model.deepseek.emplace();
    ds.config = vf::dsv41::Config::mini_4();
    auto& cfg = ds.config;
    cfg.hidden_size = 128;
    cfg.head_dim = 128;
    cfg.q_lora_rank = 128;
    cfg.moe_inter_dim = 128;
    cfg.o_lora_rank = 64;
    auto& weights = ds.weights;
    const auto put = [&](const std::string& key, const mx::Shape& shape) {
        weights.tensors.insert_or_assign(key, mx::zeros(shape, mx::bfloat16));
    };
    const auto projection = [&](const std::string& key, int n, int k) {
        put(key + ".weight", {n, k});
    };
    const auto trellis = [&](const std::string& key, int n, int k, int experts, bool shared) {
        std::vector<uint32_t> words(size_t(std::max(1, experts)) * n * (k / 16));
        std::vector<float> scale(size_t(std::max(1, experts)) * n, 1.0f);
        std::vector<uint32_t> isign(size_t(shared ? 1 : std::max(1, experts)) * k / 32);
        std::vector<uint32_t> osign(size_t(std::max(1, experts)) * n / 32);
        const auto add = [&](const char* suffix, vf::Array array) {
            weights.tensors.emplace(key + suffix, std::move(array));
        };
        add(".tq_words", vf::Array(words.data(), experts ? mx::Shape{experts, n, k / 16}
                                                         : mx::Shape{n, k / 16}, mx::uint32));
        add(".tq_rscale", vf::Array(scale.data(), experts ? mx::Shape{experts, n} : mx::Shape{n}, mx::float32));
        add(".tq_isign", vf::Array(isign.data(), experts && !shared ? mx::Shape{experts, k / 128, 4}
                                                                 : mx::Shape{k / 128, 4}, mx::uint32));
        add(".tq_osign", vf::Array(osign.data(), experts ? mx::Shape{experts, n / 128, 4}
                                                      : mx::Shape{n / 128, 4}, mx::uint32));
    };
    const auto register_codes = [&](std::span<const char* const> keys, std::span<const uint32_t> widths) {
        char error[256]{};
        const auto result = vf_text_trellis_codes(&model, keys.data(), widths.data(), keys.size(), error, sizeof(error));
        CHECK(result == 0, "register trellis codes: %s", error);
    };
    const auto verify = [&](std::string_view expected) {
        char error[256]{};
        const int result = vf_text_model_check(&model, error, sizeof(error));
        CHECK(expected.empty() ? result == 0 : result != 0 && std::string_view(error).find(expected) != std::string_view::npos,
              "model check expected '%.*s', got %s", int(expected.size()), expected.data(), error);
    };

    projection(ds.key("embed"), cfg.vocab_size, cfg.hidden_size);
    projection(ds.key("head"), cfg.vocab_size, cfg.hidden_size);
    put(ds.key("norm.weight"), {cfg.hidden_size});
    for (int layer = 0; layer < cfg.num_layers; ++layer) {
        const auto base = ds.layer_key(layer);
        const auto attn = base + ".attn";
        projection(attn + ".wq_a", cfg.q_lora_rank, cfg.hidden_size);
        projection(attn + ".wq_b", cfg.num_heads * cfg.head_dim, cfg.q_lora_rank);
        projection(attn + ".wkv", cfg.head_dim, cfg.hidden_size);
        projection(attn + ".wo_a", cfg.o_groups * cfg.o_lora_rank, cfg.num_heads / cfg.o_groups * cfg.head_dim);
        projection(attn + ".wo_b", cfg.hidden_size, cfg.o_groups * cfg.o_lora_rank);
        if (cfg.is_index_source(layer)) {
            projection(attn + ".indexer.wq_b", cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank);
        }
        if (cfg.is_kv_source(layer)) {
            projection(attn + ".compressor.wkv", cfg.head_dim, cfg.hidden_size);
            if (cfg.compress_ratio(layer) == 2) {
                projection(attn + ".compressor.wgate", cfg.head_dim, cfg.hidden_size);
            }
            projection(attn + ".indexer.wk", cfg.index_head_dim, cfg.head_dim);
        }
        const auto shared = base + ".ffn.shared_experts";
        projection(shared + ".w1", cfg.moe_inter_dim, cfg.hidden_size);
        projection(shared + ".w3", cfg.moe_inter_dim, cfg.hidden_size);
        projection(shared + ".w2", cfg.hidden_size, cfg.moe_inter_dim);
        if (layer != 0) {
            const auto experts = base + ".ffn.experts";
            put(experts + ".w1.weight", {cfg.moe_experts, cfg.moe_inter_dim, cfg.hidden_size});
            put(experts + ".w3.weight", {cfg.moe_experts, cfg.moe_inter_dim, cfg.hidden_size});
            put(experts + ".w2.weight", {cfg.moe_experts, cfg.hidden_size, cfg.moe_inter_dim});
        }
    }
    const auto add_bank = [&](const std::string& bank) {
        const auto gu = bank + ".gate_up_proj";
        const auto dn = bank + ".down_proj";
        trellis(gu, cfg.moe_inter_dim * 2, cfg.hidden_size, cfg.moe_experts, true);
        trellis(dn, cfg.hidden_size, cfg.moe_inter_dim, cfg.moe_experts, false);
        const char* names[] = {gu.c_str(), dn.c_str()};
        const uint32_t widths[] = {16, 16};
        register_codes(names, widths);
    };
    const auto bank = ds.layer_key(0) + ".ffn.experts";
    add_bank(bank);
    verify("");

    constexpr auto verify_nax = vf::precision::c_ds41_verify_nax;
    CHECK(!vf::deepseek_plan_supported(verify_nax, true), "DeepSeek prefill rejects the verify decode candidate");
    CHECK(vf::precision::cache_key(verify_nax) == vf::precision::exact,
          "Verify NAX must share exact rollback bindings");
    vf::Session session(model, 16);
    {
        char error[256]{};
        const auto rc = vf_text_decode_p(&session, nullptr, nullptr, 0, nullptr, 0, nullptr, 0, nullptr,
                                         verify_nax, nullptr, error, sizeof(error));
        // The call must reach DeepSeek's input check after passing precision validation.
        CHECK(rc != 0 && std::string_view(error) == "invalid DeepSeek forward length",
              "DeepSeek decode FFI must accept the verify NAX plan before checking inputs: %s", error);
    }

    const auto reject_special_projection = [&](const std::string& name, int outputs, int inputs, bool dspark = false) {
        auto saved_weights = std::move(weights);
        const auto saved_cfg = cfg;
        weights = vf::test::make_weights_variant(saved_weights);
        add_bank(bank);
        if (dspark) {
            cfg.dspark_num_stages = 1;
            cfg.dspark_target_layer_ids = {0};
            cfg.dspark_n_routed_experts = cfg.moe_experts;
            cfg.dspark_markov_rank = 128;
            const auto stage = ds.dspark_stage_key(0);
            const auto trunk = ds.layer_key(1);
            for (const auto* suffix : {".attn.wq_a.weight", ".attn.wq_b.weight", ".attn.wkv.weight",
                                       ".attn.wo_a.weight", ".attn.wo_b.weight", ".ffn.experts.w1.weight",
                                       ".ffn.experts.w2.weight", ".ffn.experts.w3.weight",
                                       ".ffn.shared_experts.w1.weight", ".ffn.shared_experts.w2.weight",
                                       ".ffn.shared_experts.w3.weight"}) {
                weights.tensors.emplace(stage + suffix, weights.get(trunk + suffix));
            }
            projection(stage + ".main_proj", cfg.hidden_size, cfg.hidden_size);
            put(stage + ".main_norm.weight", {cfg.hidden_size});
            put(stage + ".norm.weight", {cfg.hidden_size});
            projection(stage + ".markov_head.embed", cfg.vocab_size, cfg.dspark_markov_rank);
        }
        weights.tensors.erase(name + ".weight");
        trellis(name, outputs, inputs, 0, true);
        const char* names[] = {name.c_str()};
        constexpr uint32_t widths[] = {16};
        register_codes(names, widths);
        verify("unsupported trellis projection " + name);
        cfg = saved_cfg;
        weights = std::move(saved_weights);
    };
    reject_special_projection(ds.layer_key(0) + ".attn.wo_a", cfg.o_groups * cfg.o_lora_rank,
                              cfg.num_heads / cfg.o_groups * cfg.head_dim);
    reject_special_projection(ds.layer_key(0) + ".ffn.gate", 128, cfg.hidden_size);
    reject_special_projection(ds.dspark_stage_key(0) + ".markov_head.head", cfg.vocab_size, 128, true);

    const auto compressor = ds.layer_key(1) + ".attn.compressor";
    for (const auto* suffix : {".wkv", ".wgate"}) {
        const auto name = compressor + suffix;
        weights.tensors.erase(name + ".weight");
        verify("missing text tensor " + name);
        projection(name, cfg.head_dim, cfg.hidden_size / 2);
        verify("invalid checkpoint projection shape for " + name);
        projection(name, cfg.head_dim, cfg.hidden_size);
    }

    const auto query = ds.layer_key(3) + ".attn.indexer.wq_b";
    weights.tensors.erase(query + ".weight");
    verify("missing text tensor " + query);
    projection(query, 128, cfg.q_lora_rank);
    verify("invalid checkpoint projection shape for " + query);
    projection(query, cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank);
    const auto key = ds.layer_key(2) + ".attn.indexer.wk";
    weights.tensors.erase(key + ".weight");
    verify("missing text tensor " + key);
    projection(key, cfg.index_head_dim, 64);
    verify("invalid checkpoint projection shape for " + key);
    projection(key, cfg.index_head_dim, cfg.head_dim);

    for (const auto* kind : {".w1.weight", ".w2.weight", ".w3.weight"}) {
        put(bank + kind, {cfg.moe_experts, cfg.hidden_size, cfg.hidden_size});
        verify("conflicting trellis expert weights");
        weights.tensors.erase(bank + kind);
    }
    weights.oqh = std::make_unique<oqh::Topology>();
    const auto signs = mask(cfg.hidden_size, 128, 10);
    weights.oqh->add(bank + ".w1", 128, cfg.hidden_size, signs->words.data(), signs->words.size());
    verify("conflicting trellis expert weights");
    weights.oqh.reset();
    verify("");

    add_bank(ds.key("mtp.0.ffn.experts"));
    verify("trellis expert banks must belong to DeepSeek trunk layers");

    const auto separate = bank + ".w1";
    trellis(separate, cfg.moe_inter_dim, cfg.hidden_size, 0, true);
    const char* names[] = {separate.c_str()};
    const uint32_t widths[] = {16};
    register_codes(names, widths);
    verify("conflicting trellis expert weights for " + separate);

    const auto check_lookup = [&](const std::string& name) {
        weights.tensors.erase(name + ".weight");
        trellis(name, cfg.vocab_size, cfg.hidden_size, 0, true);
        const char* names[] = {name.c_str()};
        const uint32_t widths[] = {16};
        register_codes(names, widths);
        try {
            vf::check_projection(weights, name, cfg.hidden_size, cfg.vocab_size);
        } catch (const std::runtime_error& error) {
            CHECK(std::string_view(error.what()).find("cannot serve token lookup") != std::string_view::npos,
                  "wrong token lookup error: %s", error.what());
            return;
        }
        CHECK(false, "accepted trellis token lookup for %s", name.c_str());
    };
    check_lookup(ds.key("embed"));
    check_lookup(ds.key("mtp.2.markov_head.embed"));
}

struct ScopedEnv {
    std::string name;
    bool had_old = false;
    std::string old_val;
    ScopedEnv(const char* key, const char* value) : name(key) {
        if (const char* cur = std::getenv(key)) {
            had_old = true;
            old_val = cur;
        }
        if (value) {
            setenv(key, value, 1);
        } else {
            unsetenv(key);
        }
    }
    ~ScopedEnv() {
        if (had_old) {
            setenv(name.c_str(), old_val.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

Array make_bf16_extremes(int rows, int cols, uint32_t seed) {
    static constexpr uint16_t specials[] = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x807f,
        0x3f80, 0xbf80, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc0, 0x7fff,
    };
    std::vector<uint16_t> bits(static_cast<size_t>(rows) * cols);
    uint32_t s = seed;
    for (size_t i = 0; i < bits.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        if ((i % 29) == 0) {
            bits[i] = specials[(i / 29) % (sizeof(specials) / sizeof(specials[0]))];
        } else {
            const float f = static_cast<float>(static_cast<int>(s >> 16) - 32768) / 8192.0f;
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            bits[i] = static_cast<uint16_t>(u >> 16);
        }
    }
    return mx::view(Array(bits.data(), {rows, cols}, mx::uint16), mx::bfloat16);
}

Array make_fp16_extremes(int rows, int cols, uint32_t seed) {
    static constexpr uint16_t specials[] = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff,
        0x3c00, 0xbc00, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0x7fff,
    };
    const auto base = mx::astype(activations(rows, cols, seed), mx::float16);
    auto u16 = mx::contiguous(mx::view(base, mx::uint16));
    mx::eval(u16);
    std::vector<uint16_t> bits(u16.data<uint16_t>(), u16.data<uint16_t>() + u16.size());
    for (size_t i = 0; i < bits.size(); i += 29) {
        bits[i] = specials[(i / 29) % (sizeof(specials) / sizeof(specials[0]))];
    }
    return mx::view(Array(bits.data(), {rows, cols}, mx::uint16), mx::float16);
}

Array make_fp32_extremes(int rows, int cols, uint32_t seed) {
    static constexpr uint32_t specials[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007fffffu, 0x807fffffu,
        0x3f800000u, 0xbf800000u, 0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u,
        0x7fc00000u, 0x7fffffffu,
    };
    std::vector<uint32_t> bits(static_cast<size_t>(rows) * cols);
    uint32_t s = seed;
    for (size_t i = 0; i < bits.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        if ((i % 29) == 0) {
            bits[i] = specials[(i / 29) % (sizeof(specials) / sizeof(specials[0]))];
        } else {
            const float f = static_cast<float>(static_cast<int>(s >> 16) - 32768) / 8192.0f;
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            bits[i] = u;
        }
    }
    return mx::view(Array(bits.data(), {rows, cols}, mx::uint32), mx::float32);
}

void r10_sg_guard_and_parity() {
    std::printf("== R10 single-simdgroup FWHT guards and 0-ULP parity\n");

    // Pure arithmetic grid eligibility boundaries: 67,108,860 vs 67,108,861 blocks and block width.
    CHECK(oqh::sg_grid_eligible(256LL, 64) && oqh::sg_grid_eligible(256LL, 128) &&
              oqh::sg_grid_eligible(256LL, 256),
          "sg_grid_eligible must accept 256 blocks for B in {64, 128, 256}");
    CHECK(!oqh::sg_grid_eligible(255LL, 128) && !oqh::sg_grid_eligible(256LL, 32) &&
              !oqh::sg_grid_eligible(256LL, 512),
          "sg_grid_eligible must reject < 256 blocks or unsupported block widths");
    CHECK(oqh::sg_grid_eligible(67108860LL, 64) && oqh::sg_grid_eligible(67108860LL, 128) &&
              oqh::sg_grid_eligible(67108860LL, 256),
          "sg_grid_eligible must accept 67,108,860 blocks");
    CHECK(!oqh::sg_grid_eligible(67108861LL, 64) && !oqh::sg_grid_eligible(67108861LL, 128) &&
              !oqh::sg_grid_eligible(67108861LL, 256),
          "sg_grid_eligible must reject 67,108,861 blocks");

    // (a) & (e) Extreme bit patterns, non-multiple-of-4 tail blocks, partial out_cols,
    // 2-byte offset slices, and BF16/FP16/FP32 parity against the stock kernel.
    for (int block : {64, 128, 256}) {
        // Non-multiple-of-4 total blocks (257, 258, 259 rows x 1 block) exercise tail SG return.
        const auto m1 = mask(block, block, 0x1100u + block);
        for (int tail_rows : {257, 258, 259}) {
            const auto x_tail = make_bf16_extremes(tail_rows, block, 0x1200u + block + tail_rows);
            mx::eval(x_tail);
            Array ref_tail = x_tail;
            {
                ScopedEnv env("VESPERFORGE_OQH_FWHT_SG", "0");
                const auto sg_before = oqh::counts.sg_hits.load(std::memory_order_relaxed);
                ref_tail = oqh::fwht(x_tail, *m1);
                mx::eval(ref_tail);
                CHECK(oqh::counts.sg_hits.load(std::memory_order_relaxed) == sg_before,
                      "B %d tail %d: SG=0 incremented sg_hits", block, tail_rows);
            }
            {
                ScopedEnv env("VESPERFORGE_OQH_FWHT_SG", "1");
                const auto sg_before = oqh::counts.sg_hits.load(std::memory_order_relaxed);
                const auto got_tail = oqh::fwht(x_tail, *m1);
                mx::eval(got_tail);
                CHECK(oqh::counts.sg_hits.load(std::memory_order_relaxed) == sg_before + 1,
                      "B %d tail %d: SG=1 did not hit sg_kernel", block, tail_rows);
                CHECK(mismatches(got_tail, ref_tail) == 0,
                      "B %d tail %d: differs from stock kernel", block, tail_rows);
            }
        }

        const int cols = block * 4;
        const int rows = 65;
        const auto m = mask(cols, block, 0x1000u + block);
        const auto x_ext = make_bf16_extremes(rows, cols, 0x2000u + block);
        mx::eval(x_ext);

        Array ref_ext = x_ext;
        {
            ScopedEnv env("VESPERFORGE_OQH_FWHT_SG", "0");
            const auto sg_before = oqh::counts.sg_hits.load(std::memory_order_relaxed);
            ref_ext = oqh::fwht(x_ext, *m);
            mx::eval(ref_ext);
            CHECK(oqh::counts.sg_hits.load(std::memory_order_relaxed) == sg_before,
                  "B %d: SG=0 incremented sg_hits", block);
        }
        {
            ScopedEnv env("VESPERFORGE_OQH_FWHT_SG", "1");
            const auto sg_before = oqh::counts.sg_hits.load(std::memory_order_relaxed);
            const auto got_ext = oqh::fwht(x_ext, *m);
            mx::eval(got_ext);
            CHECK(oqh::counts.sg_hits.load(std::memory_order_relaxed) == sg_before + 1,
                  "B %d: SG=1 did not hit sg_kernel", block);
            CHECK(mismatches(got_ext, ref_ext) == 0,
                  "B %d: extreme bit patterns differ from stock kernel", block);
        }

        // Partial out_cols with padded stride (odd width) and 2-byte offset slice.
        const int pad_rows = 65;
        const int pad_width = cols + 5;
        const auto x_pad = make_bf16_extremes(pad_rows, pad_width, 0x3000u + block);
        mx::eval(x_pad);
        Array ref_pad = x_pad;
        {
            ScopedEnv env("VESPERFORGE_OQH_FWHT_SG", "0");
            ref_pad = oqh::fwht(x_pad, *m, cols);
            mx::eval(ref_pad);
        }
        {
            ScopedEnv env("VESPERFORGE_OQH_FWHT_SG", "1");
            const auto sg_before = oqh::counts.sg_hits.load(std::memory_order_relaxed);
            const auto got_pad = oqh::fwht(x_pad, *m, cols);
            mx::eval(got_pad);
            CHECK(oqh::counts.sg_hits.load(std::memory_order_relaxed) == sg_before + 1,
                  "B %d: partial out_cols did not hit sg_kernel", block);
            CHECK(mismatches(got_pad, ref_pad) == 0,
                  "B %d: partial out_cols differs from stock kernel", block);
        }

        const auto flat = make_bf16_extremes(1, rows * cols + 3, 0x4000u + block);
        mx::eval(flat);
        const auto off1 = mx::reshape(mx::slice(flat, {0, 1}, {1, 1 + rows * cols}), {rows, cols});
        mx::eval(off1);
        CHECK((reinterpret_cast<uintptr_t>(off1.data<void>()) & 7u) == 2u,
              "B %d: offset-1 slice must be 2-byte misaligned", block);
        Array ref_off1 = off1;
        {
            ScopedEnv env("VESPERFORGE_OQH_FWHT_SG", "0");
            ref_off1 = oqh::fwht(off1, *m);
            mx::eval(ref_off1);
        }
        {
            ScopedEnv env("VESPERFORGE_OQH_FWHT_SG", "1");
            const auto sg_before = oqh::counts.sg_hits.load(std::memory_order_relaxed);
            const auto got_off1 = oqh::fwht(off1, *m);
            mx::eval(got_off1);
            CHECK(oqh::counts.sg_hits.load(std::memory_order_relaxed) == sg_before + 1,
                  "B %d: offset-1 slice did not hit sg_kernel", block);
            CHECK(mismatches(got_off1, ref_off1) == 0,
                  "B %d: offset-1 slice differs from stock kernel", block);
        }

        for (mx::Dtype dt : {mx::bfloat16, mx::float16, mx::float32}) {
            const auto xf = dt == mx::bfloat16 ? make_bf16_extremes(rows, cols, 0x5000u + block)
                          : dt == mx::float16  ? make_fp16_extremes(rows, cols, 0x5100u + block)
                                               : make_fp32_extremes(rows, cols, 0x5200u + block);
            mx::eval(xf);
            Array ref_dt = xf;
            {
                ScopedEnv env("VESPERFORGE_OQH_FWHT_SG", "0");
                const auto sg_before = oqh::counts.sg_hits.load(std::memory_order_relaxed);
                ref_dt = oqh::fwht(xf, *m);
                mx::eval(ref_dt);
                CHECK(oqh::counts.sg_hits.load(std::memory_order_relaxed) == sg_before,
                      "B %d: dtype SG=0 incremented sg_hits", block);
            }
            {
                ScopedEnv env("VESPERFORGE_OQH_FWHT_SG", "1");
                const auto sg_before = oqh::counts.sg_hits.load(std::memory_order_relaxed);
                const auto got_dt = oqh::fwht(xf, *m);
                mx::eval(got_dt);
                CHECK(oqh::counts.sg_hits.load(std::memory_order_relaxed) == sg_before + 1,
                      "B %d: dtype SG=1 did not hit sg_kernel", block);
                CHECK(mismatches(got_dt, ref_dt) == 0,
                      "B %d: dtype extreme parity failed against stock kernel", block);
            }
        }
    }

    // (b) Physical qNaN pool reuse assertion after synchronize and clear_cache.
    {
        const int rows = 64;
        const int cols = 512;
        const auto m = mask(cols, 128, 0x6001u);
        const auto x = activations(rows, cols, 0x6002u);
        mx::eval(x);
        mx::synchronize();
        mx::clear_cache();
        std::unordered_set<uintptr_t> poisoned;
        {
            std::vector<Array> junk;
            for (int i = 0; i < 8; ++i) {
                Array qnan = mx::view(mx::full({rows, cols}, uint16_t(0x7fc0), mx::uint16), mx::bfloat16);
                mx::eval(qnan);
                poisoned.insert(reinterpret_cast<uintptr_t>(qnan.data<void>()));
                junk.push_back(std::move(qnan));
            }
            mx::synchronize();
        }
        ScopedEnv env("VESPERFORGE_OQH_FWHT_SG", "1");
        const auto sg_before = oqh::counts.sg_hits.load(std::memory_order_relaxed);
        auto got = oqh::fwht(x, *m);
        mx::eval(got);
        mx::synchronize();
        const bool reused = poisoned.contains(reinterpret_cast<uintptr_t>(got.data<void>()));
        CHECK(reused && oqh::counts.sg_hits.load(std::memory_order_relaxed) == sg_before + 1 &&
                  mismatches(got, host_fwht(x, *m)) == 0,
              "qNaN pool reuse failed (reused=%d)", reused ? 1 : 0);
    }

    // (c) Unevaluated lazy Slice, Split, View, and AsType(Transpose) check !is_available()
    // before dispatch, fall back with zero SG hits, and match host bit for bit.
    {
        const int rows = 64;
        const int cols = 512;
        const auto m = mask(cols, 128, 0x7001u);
        const auto base = activations(rows, cols * 2, 0x7002u);
        mx::eval(base);
        ScopedEnv env("VESPERFORGE_OQH_FWHT_SG", "1");

        const auto lazy_strided = mx::slice(base, {0, 0}, {rows, cols * 2}, {1, 2});
        CHECK(!lazy_strided.is_available(), "lazy strided slice must start unevaluated");
        const auto sg_before_slice = oqh::counts.sg_hits.load(std::memory_order_relaxed);
        const auto got_slice = oqh::fwht(lazy_strided, *m);
        CHECK(oqh::counts.sg_hits.load(std::memory_order_relaxed) == sg_before_slice,
              "lazy strided slice must fall back with zero SG hits");
        mx::eval(got_slice, lazy_strided);
        CHECK(lazy_strided.strides()[1] == 2 && !lazy_strided.flags().row_contiguous &&
                  mismatches(got_slice, host_fwht(lazy_strided, *m)) == 0,
              "lazy strided slice fallback differs from host");

        const auto splits = mx::split(base, 2, 1);
        const auto lazy_split = splits[0];
        CHECK(!lazy_split.is_available(), "lazy split must start unevaluated");
        const auto sg_before_split = oqh::counts.sg_hits.load(std::memory_order_relaxed);
        const auto got_split = oqh::fwht(lazy_split, *m);
        CHECK(oqh::counts.sg_hits.load(std::memory_order_relaxed) == sg_before_split,
              "lazy split must fall back with zero SG hits");
        mx::eval(got_split, lazy_split);
        CHECK(mismatches(got_split, host_fwht(lazy_split, *m)) == 0,
              "lazy split fallback differs from host");

        const auto u16_base = mx::contiguous(mx::view(activations(rows, cols, 0x7003u), mx::uint16));
        mx::eval(u16_base);
        const auto lazy_view = mx::view(u16_base, mx::bfloat16);
        CHECK(!lazy_view.is_available(), "lazy view must start unevaluated");
        const auto sg_before_view = oqh::counts.sg_hits.load(std::memory_order_relaxed);
        const auto got_view = oqh::fwht(lazy_view, *m);
        CHECK(oqh::counts.sg_hits.load(std::memory_order_relaxed) == sg_before_view,
              "lazy view must fall back with zero SG hits");
        mx::eval(got_view, lazy_view);
        CHECK(mismatches(got_view, host_fwht(lazy_view, *m)) == 0,
              "lazy view fallback differs from host");

        const auto base_t = mx::astype(activations(cols, rows, 0x7004u), mx::float16);
        mx::eval(base_t);
        const auto lazy_at = mx::astype(mx::transpose(base_t), mx::bfloat16);
        CHECK(!lazy_at.is_available(), "lazy AsType(Transpose) must start unevaluated");
        const auto sg_before_at = oqh::counts.sg_hits.load(std::memory_order_relaxed);
        const auto got_at = oqh::fwht(lazy_at, *m);
        CHECK(oqh::counts.sg_hits.load(std::memory_order_relaxed) == sg_before_at,
              "lazy AsType(Transpose) must fall back with zero SG hits");
        mx::eval(got_at, lazy_at);
        CHECK(!lazy_at.flags().row_contiguous &&
                  mismatches(got_at, host_fwht(mx::contiguous(lazy_at), *m)) == 0,
              "lazy AsType(Transpose) fallback differs from host");

        const auto base_t2 = activations(cols, rows, 0x7005u);
        mx::eval(base_t2);
        const auto t2 = mx::transpose(base_t2);
        const auto lazy_copy = mx::copy(t2);
        CHECK(!lazy_copy.is_available(), "lazy Copy(Transpose) must start unevaluated");
        const auto sg_before_copy = oqh::counts.sg_hits.load(std::memory_order_relaxed);
        const auto got_copy = oqh::fwht(lazy_copy, *m);
        CHECK(oqh::counts.sg_hits.load(std::memory_order_relaxed) == sg_before_copy,
              "lazy Copy(Transpose) must fall back with zero SG hits");
        mx::eval(got_copy, lazy_copy);
        CHECK(!lazy_copy.flags().row_contiguous &&
                  mismatches(got_copy, host_fwht(mx::contiguous(lazy_copy), *m)) == 0,
              "lazy Copy(Transpose) fallback differs from host");

        const auto lazy_full = mx::full({rows, cols}, t2, mx::bfloat16);
        CHECK(!lazy_full.is_available(), "lazy Full(Transpose) must start unevaluated");
        const auto sg_before_full = oqh::counts.sg_hits.load(std::memory_order_relaxed);
        const auto got_full = oqh::fwht(lazy_full, *m);
        CHECK(oqh::counts.sg_hits.load(std::memory_order_relaxed) == sg_before_full,
              "lazy Full(Transpose) must fall back with zero SG hits");
        mx::eval(got_full, lazy_full);
        CHECK(!lazy_full.flags().row_contiguous &&
                  mismatches(got_full, host_fwht(mx::contiguous(lazy_full), *m)) == 0,
              "lazy Full(Transpose) fallback differs from host");
    }

    // (d) Single-factor negative cases: total_blocks < 256 and CPU device.
    {
        const auto m = mask(512, 128, 0x8001u);
        const auto x_small = activations(63, 512, 0x8002u);  // 252 blocks < 256
        mx::eval(x_small);
        ScopedEnv env("VESPERFORGE_OQH_FWHT_SG", "1");
        const auto sg_before = oqh::counts.sg_hits.load(std::memory_order_relaxed);
        const auto got_small = oqh::fwht(x_small, *m);
        mx::eval(got_small);
        CHECK(oqh::counts.sg_hits.load(std::memory_order_relaxed) == sg_before &&
                  mismatches(got_small, host_fwht(x_small, *m)) == 0,
              "small total_blocks < 256 must fall back with zero SG hits");

        const auto x_cpu = activations(64, 512, 0x8003u);  // 256 blocks >= 256
        mx::eval(x_cpu);
        mx::set_default_device(mx::Device::cpu);
        const auto sg_cpu_before = oqh::counts.sg_hits.load(std::memory_order_relaxed);
        const auto got_cpu = oqh::fwht(x_cpu, *m);
        mx::eval(got_cpu);
        mx::set_default_device(mx::Device::gpu);
        CHECK(oqh::counts.sg_hits.load(std::memory_order_relaxed) == sg_cpu_before &&
                  mismatches(got_cpu, host_fwht(x_cpu, *m)) == 0,
              "CPU device must fall back with zero SG hits");
    }
}

}  // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    try {
        r1_against_host();
        r2_orthogonal();
        r3_expert_slots();
        r4_width_invariance();
        r5_bank_table();
        r6_moe();
        r7_glm();
        r8_glm_bank_table();
        r9_deepseek();
        r10_sg_guard_and_parity();
        mx::set_default_device(mx::Device::cpu);
        check_trellis_load_layout();
    } catch (const std::exception& e) {
        CHECK(false, "exception: %s", e.what());
    }
    std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
