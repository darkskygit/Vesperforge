// Block Walsh-Hadamard rotation of routed expert inputs (`omlx_oqh`), on the GPU.
//
//   R1  vf::oqh::fwht at blocks 128 and 256 against a sequential FP32 Sylvester transform on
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
//
// c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" native/deepseek41.cpp tests/native_oqh_fwht.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -framework Foundation -framework Metal \
//   -o target/native_oqh_fwht
// target/native_oqh_fwht

#include "text.cpp"

#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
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
    const float norm = m.block == 256 ? 0.0625f : 0.08838834764831845f;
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
    for (const auto& c : {Case{128, 128, 1}, Case{128, 640, 3}, Case{128, 2048, 17}, Case{256, 256, 1},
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
    for (const auto [block, cols] : {std::pair{256, 2048}, std::pair{128, 640}}) {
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
    CHECK(refused("l2.mlp.switch_mlp.gate_proj", 64, 2048, 64), "block 64 was accepted");
    CHECK(refused("l2.mlp.switch_mlp.gate_proj", 256, 640, 20), "640 columns in blocks of 256 were accepted");
    CHECK(refused("l2.mlp.switch_mlp.gate_proj", 256, 2048, 63), "a short mask was accepted");
    CHECK(refused("l2.self_attn.q_proj", 256, 2048, 64), "a dense projection was accepted");
    CHECK(refused("l2.mlp.shared_expert.gate_proj", 256, 2048, 64), "the shared expert was accepted");

    // The load-time kernel check passes on this GPU, and a bank outside the model is refused.
    CHECK(oqh::self_check(*a) && oqh::self_check(*mask(640, 128, 4)), "the load-time kernel check failed");
    vf::Model model(false, false);
    model.layers.push_back({"language_model.model.layers.0", true, false});
    model.oqh = std::make_unique<oqh::Topology>();
    model.oqh->add("language_model.model.layers.1.mlp.switch_mlp.down_proj", 256, 512, d->words.data(),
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
    model.oqh->add(routed + ".gate_proj", 256, hidden, gate->words.data(), gate->words.size());
    model.oqh->add(routed + ".up_proj", 256, hidden, up->words.data(), up->words.size());
    model.oqh->add(routed + ".down_proj", down_block, inner, down->words.data(), down->words.size());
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
    const auto* bank = model.oqh ? model.oqh->find(routed) : nullptr;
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
        model.oqh = std::make_unique<oqh::Topology>();
        model.prefill_gate_up = prefill_gate_up;
        add_layer(model, g, layer, seed);
        seed += 100;
        const std::string mlp = layer.prefix;
        if (model.prefill_gate_up) {
            const auto routed = mlp + ".switch_mlp";
            const auto* rotation = model.oqh ? model.oqh->find(routed) : nullptr;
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
    } catch (const std::exception& e) {
        CHECK(false, "exception: %s", e.what());
    }
    std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
