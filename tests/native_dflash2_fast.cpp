// Synthetic GPU parity suite for the fused DFlash2 draft kernels against the stock MLX graph.
//   topk    vf_dflash2_topk_bf16_span64 + merge == host order (larger value, lower ID) with ties,
//           +-inf, NaN, padded rows, V = 248320 / 151936 / 1003, BF16 and FP32 logits
//   absorb  vf_dflash2_absorb_scatter_all5 == k_norm + RoPE + ring layout graph (V rows bit exact)
//   ring    commits across the ring capacity keep the newest rows in order, a restored copy
//           replays identically and the window boundary drops exactly the oldest key
//   attend  vf_dflash2_attend_ring_swa == ring copy + mask + SDPA at pos 2044..2090, near 16K,
//           cold start and after a rollback, causal and bidirectional, GQA and MHA
// Build on Apple silicon with MLX_ROOT set.
// clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_dflash2_fast.cpp \
//   -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_dflash2_fast

#include "dflash2.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace vf::dflash2;

void check(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

std::vector<float> uniform_values(size_t n, uint32_t seed, float lo, float hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (float& v : out) v = dist(rng);
    return out;
}

Array make_bf16(const mx::Shape& shape, uint32_t seed, float amp = 0.25f) {
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    auto v = uniform_values(n, seed, -amp, amp);
    return mx::astype(Array(v.data(), shape, mx::float32), mx::bfloat16);
}

Array make_gamma(int dim, uint32_t seed) {
    auto v = uniform_values(static_cast<size_t>(dim), seed, 0.9f, 1.1f);
    return mx::astype(Array(v.data(), {dim}, mx::float32), mx::bfloat16);
}

std::vector<float> host_f32(const Array& a) {
    Array f = mx::contiguous(mx::astype(a, mx::float32));
    mx::eval(f);
    return std::vector<float>(f.data<float>(), f.data<float>() + f.size());
}

uint32_t bits(float v) {
    uint32_t b;
    std::memcpy(&b, &v, 4);
    return b;
}

// --- top-k ------------------------------------------------------------------------------

std::vector<int> host_topk(const float* row, int valid, int k) {
    std::vector<int> all(static_cast<size_t>(valid));
    for (int c = 0; c < valid; ++c) all[static_cast<size_t>(c)] = c;
    std::partial_sort(all.begin(), all.begin() + k, all.end(), [row](int a, int b) {
        const bool a_nan = std::isnan(row[a]), b_nan = std::isnan(row[b]);
        if (a_nan != b_nan) return b_nan;
        if (a_nan || row[a] == row[b]) return a < b;
        return row[a] > row[b];
    });
    all.resize(static_cast<size_t>(k));
    return all;
}

void test_topk_span64() {
    constexpr int rows = 7, k = 16;
    struct Case {
        int vocab;
        int width;
        mx::Dtype dtype;
        bool adversarial;
    };
    const std::vector<Case> cases{
        {248320, 248320, mx::bfloat16, true},
        {248320, 248320, mx::float32, false},
        {151936, 151936, mx::bfloat16, false},
        {151936, 152064, mx::bfloat16, true},
        {1003, 1003, mx::float32, true},
        {1003, 1024, mx::bfloat16, false},
        {40, 48, mx::float32, true},
    };
    int checked = 0;
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& c = cases[ci];
        auto host = uniform_values(static_cast<size_t>(rows) * c.width, 900 + static_cast<uint32_t>(ci), -8.0f, 8.0f);
        for (int r = 0; r < rows; ++r) {
            float* row = host.data() + static_cast<size_t>(r) * c.width;
            // Columns past the valid vocabulary must never be chosen.
            for (int col = c.vocab; col < c.width; ++col) row[col] = 1.0e30f;
            if (!c.adversarial) continue;
            const int V = c.vocab;
            // A tie that straddles the k-th place: lower IDs must win it.
            for (int t = 0; t < 24; ++t) row[(t * 37 + r * 11) % V] = 30.0f;
            row[(r * 13 + 5) % V] = std::numeric_limits<float>::infinity();
            row[(r * 17 + 3) % V] = std::numeric_limits<float>::quiet_NaN();
            row[(r * 19 + 7) % V] = -std::numeric_limits<float>::infinity();
            row[(r * 23 + 9) % V] = 3.0e38f;
            row[(r * 29 + 1) % V] = -0.0f;
            row[(r * 31 + 2) % V] = 0.0f;
            if (r == rows - 2) {
                // The two zeros compete for the last slot across spans.
                std::fill(row, row + V, -1.0f);
                std::fill(row, row + k - 1, 1.0f);
                row[k - 1] = -0.0f;
                row[V - 1] = 0.0f;
            }
            if (r == rows - 1) {
                // Every value equal: the k lowest IDs.
                std::fill(row, row + V, 1.5f);
            }
        }
        Array logits = mx::astype(Array(host.data(), {rows, c.width}, mx::float32), c.dtype);
        mx::eval(logits);
        const auto seen = host_f32(logits);
        const auto [ids, vals] = top_candidates_device(logits, c.vocab, k);
        mx::eval(ids, vals);
        const int32_t* id_ptr = ids.data<int32_t>();
        const float* val_ptr = vals.data<float>();
        for (int r = 0; r < rows; ++r) {
            const float* row = seen.data() + static_cast<size_t>(r) * c.width;
            const auto want = host_topk(row, c.vocab, k);
            if (c.adversarial && r == rows - 2) {
                if (c.dtype == mx::float32) {
                    check(bits(row[k - 1]) == 0x80000000u && bits(row[c.vocab - 1]) == 0u,
                          "fixture contains both signs of zero");
                }
                check(want.back() == k - 1, "numeric reference chooses the lower zero token ID");
            }
            for (int j = 0; j < k; ++j) {
                const size_t at = static_cast<size_t>(r) * k + static_cast<size_t>(j);
                const auto tag = "topk V=" + std::to_string(c.vocab) + " row " + std::to_string(r) + " rank " +
                                 std::to_string(j);
                const int expected_id = want[static_cast<size_t>(j)];
                check(id_ptr[at] == expected_id, tag + " token ID");
                const float expected = row[expected_id];
                const float actual = val_ptr[at];
                check(std::isnan(expected) ? std::isnan(actual) : bits(actual) == bits(expected),
                      tag + " value bits");
                ++checked;
            }
        }
        if (!c.adversarial && c.dtype == mx::float32) {
            // Without ties the stock argpartition graph selects the same set with the same values.
            const auto [ref_ids, ref_vals] = top_candidates_reference(logits, c.vocab, k);
            const auto ref_id_host = host_f32(ref_ids);
            const auto ref_val_host = host_f32(ref_vals);
            for (int r = 0; r < rows; ++r) {
                std::vector<std::pair<int32_t, uint32_t>> got, ref;
                for (int j = 0; j < k; ++j) {
                    const size_t at = static_cast<size_t>(r) * k + static_cast<size_t>(j);
                    got.emplace_back(id_ptr[at], bits(val_ptr[at]));
                    ref.emplace_back(static_cast<int32_t>(ref_id_host[at]), bits(ref_val_host[at]));
                }
                std::sort(got.begin(), got.end());
                std::sort(ref.begin(), ref.end());
                check(got == ref, "topk V=" + std::to_string(c.vocab) + " differs from the stock argpartition set");
            }
        }
    }
    std::cout << "[PASS] test_topk_span64 (" << checked << " ranked entries, 0 differences)\n";
}

// --- model fixture ------------------------------------------------------------------------

DFlash2Config make_config(bool causal, int hidden, int heads, int kv_heads, int vocab = 512) {
    DFlash2Config cfg;
    cfg.num_hidden_layers = 5;
    cfg.block_size = 8;
    cfg.hidden_size = hidden;
    cfg.intermediate_size = hidden * 2;
    cfg.num_attention_heads = heads;
    cfg.num_key_value_heads = kv_heads;
    cfg.head_dim = 128;
    cfg.sliding_window = 2048;
    cfg.conv_group_size = 16;
    cfg.selector_rank = 32;
    cfg.selector_top_k = 16;
    cfg.vocab_size = vocab;
    cfg.mask_token_id = 1;
    cfg.rope_theta = 10000000.0f;
    cfg.is_causal = causal;
    cfg.target_layer_ids = {2, 6, 10, 14, 18};
    cfg.validate();
    return cfg;
}

DFlash2Model make_model(const DFlash2Config& cfg, uint32_t seed) {
    std::unordered_map<std::string, Array> t;
    const int D = cfg.hidden_size, I = cfg.intermediate_size;
    t.emplace("fc.weight", make_bf16({D, cfg.tap_in_dim()}, seed + 1, 0.12f));
    t.emplace("hidden_norm.weight", make_gamma(D, seed + 2));
    t.emplace("norm.weight", make_gamma(D, seed + 3));
    t.emplace("candidate_selector.hidden_projection.weight", make_bf16({cfg.selector_rank, D}, seed + 4, 0.15f));
    t.emplace("candidate_selector.predecessor_codebook", make_bf16({cfg.vocab_size, cfg.selector_rank}, seed + 5, 0.2f));
    t.emplace("candidate_selector.successor_codebook", make_bf16({cfg.vocab_size, cfg.selector_rank}, seed + 6, 0.2f));
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        const uint32_t sb = seed + 100u * static_cast<uint32_t>(l + 1);
        t.emplace(p + "input_layernorm.weight", make_gamma(D, sb + 1));
        t.emplace(p + "attention_conv.base_kernel", make_bf16({2, cfg.conv_kernel_size, D}, sb + 2, 0.2f));
        t.emplace(p + "attention_conv.kernel_projection.weight", make_bf16({cfg.conv_proj_dim(), D}, sb + 3, 0.15f));
        t.emplace(p + "self_attn.q_proj.weight", make_bf16({cfg.q_dim(), D}, sb + 4, 0.15f));
        t.emplace(p + "self_attn.k_proj.weight", make_bf16({cfg.kv_dim(), D}, sb + 5, 0.15f));
        t.emplace(p + "self_attn.v_proj.weight", make_bf16({cfg.kv_dim(), D}, sb + 6, 0.15f));
        t.emplace(p + "self_attn.o_proj.weight", make_bf16({D, cfg.q_dim()}, sb + 7, 0.15f));
        t.emplace(p + "self_attn.q_norm.weight", make_gamma(cfg.head_dim, sb + 8));
        t.emplace(p + "self_attn.k_norm.weight", make_gamma(cfg.head_dim, sb + 9));
        t.emplace(p + "post_attention_layernorm.weight", make_gamma(D, sb + 10));
        t.emplace(p + "mlp_conv.base_kernel", make_bf16({2, cfg.conv_kernel_size, D}, sb + 11, 0.2f));
        t.emplace(p + "mlp_conv.kernel_projection.weight", make_bf16({cfg.conv_proj_dim(), D}, sb + 12, 0.15f));
        t.emplace(p + "mlp.gate_proj.weight", make_bf16({I, D}, sb + 13, 0.12f));
        t.emplace(p + "mlp.up_proj.weight", make_bf16({I, D}, sb + 14, 0.12f));
        t.emplace(p + "mlp.down_proj.weight", make_bf16({D, I}, sb + 15, 0.12f));
    }
    return DFlash2Model::load(cfg, std::move(t), DraftQuant::Q4);
}

struct Deviation {
    double rel = 0.0;
    size_t at = 0;
    float got = 0.0f, want = 0.0f;

    std::string describe() const {
        return "rel err " + std::to_string(rel) + " at " + std::to_string(at) + " got " + std::to_string(got) +
               " want " + std::to_string(want);
    }
};

// Largest |actual - expected| / (|expected| + floor) over two arrays of the same shape.
Deviation relative_error(const Array& actual, const Array& expected, double floor) {
    check(actual.shape() == expected.shape(), "shape mismatch");
    const auto a = host_f32(actual), e = host_f32(expected);
    Deviation worst;
    for (size_t i = 0; i < a.size(); ++i) {
        check(std::isfinite(a[i]), "non-finite kernel output at " + std::to_string(i));
        const double rel = std::abs(static_cast<double>(a[i]) - e[i]) / (std::abs(static_cast<double>(e[i])) + floor);
        if (rel > worst.rel) worst = {rel, i, a[i], e[i]};
    }
    return worst;
}

size_t bit_differences(const Array& a, const Array& b) {
    check(a.shape() == b.shape() && a.dtype() == b.dtype(), "bit compare shape or dtype mismatch");
    Array diff = mx::sum(mx::not_equal(mx::view(a, mx::uint16), mx::view(b, mx::uint16)));
    mx::eval(diff);
    return static_cast<size_t>(diff.item<int>());
}

// --- absorb -----------------------------------------------------------------------------

void test_absorb_parity() {
    double worst = 0.0;
    for (int kv_heads : {2, 8}) {
        const auto cfg = make_config(true, 256, 16, kv_heads);
        const auto model = make_model(cfg, 31 + static_cast<uint32_t>(kv_heads));
        for (int rows : {1, 8, 37}) {
            Array h = mx::fast::rms_norm(make_bf16({rows, cfg.hidden_size}, 41 + static_cast<uint32_t>(rows), 1.0f),
                                         model.weights.hidden_norm, cfg.rms_norm_eps);
            std::vector<int32_t> pos(static_cast<size_t>(rows));
            for (int i = 0; i < rows; ++i) pos[static_cast<size_t>(i)] = (i % 3 == 0 ? 2040 : 16380) + i;
            Array pos_arr(pos.data(), {rows}, mx::int32);
            Array got = model.absorb_rows(h, pos_arr);
            Array ref = model.absorb_rows_reference(h, pos_arr);
            mx::eval(got, ref);
            const int L = cfg.num_hidden_layers, d = cfg.head_dim;
            check(got.shape() == mx::Shape({L, 2, kv_heads, rows, d}), "absorb output shape");
            Array got_v = mx::slice(got, {0, 1, 0, 0, 0}, {L, 2, kv_heads, rows, d});
            Array ref_v = mx::slice(ref, {0, 1, 0, 0, 0}, {L, 2, kv_heads, rows, d});
            check(bit_differences(got_v, ref_v) == 0, "absorb V rows must be bit exact");
            Array got_k = mx::slice(got, {0, 0, 0, 0, 0}, {L, 1, kv_heads, rows, d});
            Array ref_k = mx::slice(ref, {0, 0, 0, 0, 0}, {L, 1, kv_heads, rows, d});
            const auto err = relative_error(got_k, ref_k, 0.25);
            worst = std::max(worst, err.rel);
            check(err.rel < 0.02, "absorb K rows exceed two BF16 steps against the stock graph: " + err.describe());
        }
    }
    std::cout << "[PASS] test_absorb_parity (K max rel err " << worst << ", V bit exact)\n";
}

// --- ring and attention ---------------------------------------------------------------------

struct AttendInputs {
    Array q, k, v;
};

AttendInputs block_inputs(const DFlash2Config& cfg, uint32_t seed) {
    const int B = cfg.block_size, d = cfg.head_dim;
    // Unit-RMS rows like the q_norm and k_norm outputs feeding attention.
    auto unit = [&](int heads, uint32_t s) {
        return mx::fast::rms_norm(make_bf16({B, heads, d}, s, 1.0f), std::nullopt, cfg.rms_norm_eps);
    };
    return {unit(cfg.num_attention_heads, seed), unit(cfg.num_key_value_heads, seed + 1),
            make_bf16({B, cfg.num_key_value_heads, d}, seed + 2, 1.0f)};
}

// The kernel (BF16 output, FP32 softmax) against the stock graph run in FP32 on the CPU. The
// BF16 GPU SDPA rounds the softmax weights to BF16 before the value product, which alone
// moves small outputs by several percent, so it is not a tight reference.
Deviation attend_error(const DFlash2Config& cfg, const DFlash2State& st, uint32_t seed, int P = -1) {
    const auto in = block_inputs(cfg, seed);
    const int pos = P >= 0 ? P : st.next_pos;
    const int hist = std::min(st.valid_count, cfg.sliding_window);
    Array ring_pos(st.ring_positions.data(), {st.ring_capacity}, mx::int32);
    DFlash2State wide = st;
    wide.ring = mx::astype(st.ring, mx::float32);
    auto f32 = [](const Array& a) { return mx::astype(a, mx::float32); };
    Deviation worst;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        Array got = attend_ring_swa(in.q, in.k, in.v, st, ring_pos, l, pos, hist, cfg);
        mx::eval(got, in.q, in.k, in.v, wide.ring);
        mx::set_default_device(mx::Device::cpu);
        Array ref(0.0f);
        try {
            ref = attend_ring_reference(f32(in.q), f32(in.k), f32(in.v), wide, l, pos, hist, cfg);
            mx::eval(ref);
        } catch (...) {
            mx::set_default_device(mx::Device::gpu);
            throw;
        }
        mx::set_default_device(mx::Device::gpu);
        const auto err = relative_error(got, ref, 0.01);
        if (err.rel >= worst.rel) worst = err;
    }
    return worst;
}

Array attend_all_layers(const DFlash2Config& cfg, const DFlash2State& st, uint32_t seed) {
    const auto in = block_inputs(cfg, seed);
    const int hist = std::min(st.valid_count, cfg.sliding_window);
    Array ring_pos(st.ring_positions.data(), {st.ring_capacity}, mx::int32);
    std::vector<Array> out;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        out.push_back(attend_ring_swa(in.q, in.k, in.v, st, ring_pos, l, st.next_pos, hist, cfg));
    }
    Array all = mx::stack(out, 0);
    mx::eval(all);
    return all;
}

void check_history_equal(const DFlash2State& a, const DFlash2State& b, int take, const std::string& tag) {
    check(a.recent_positions(take) == b.recent_positions(take), tag + " ring positions");
    for (int l = 0; l < a.num_layers; ++l) {
        for (int kind : {0, 1}) {
            check(bit_differences(a.history(l, kind, take), b.history(l, kind, take)) == 0, tag + " ring rows");
        }
    }
}

void test_ring_and_attend() {
    constexpr double tol = 0.01;
    double worst = 0.0;
    int points = 0;
    struct Geometry {
        bool causal;
        int heads;
        int kv_heads;
    };
    for (const auto& g : {Geometry{true, 16, 2}, Geometry{false, 8, 8}, Geometry{false, 32, 8}}) {
        const auto cfg = make_config(g.causal, 256, g.heads, g.kv_heads);
        const auto model = make_model(cfg, 61 + static_cast<uint32_t>(g.heads + g.kv_heads));
        const auto tag = std::string(g.causal ? "causal" : "bidirectional") + " H_q=" + std::to_string(g.heads) +
                         " H_kv=" + std::to_string(g.kv_heads);
        auto measure = [&](const DFlash2State& st, uint32_t seed, const std::string& where, int P = -1) {
            const auto err = attend_error(cfg, st, seed, P);
            worst = std::max(worst, err.rel);
            ++points;
            check(err.rel < tol, tag + " " + where + " attention differs from the FP32 SDPA graph: " + err.describe());
        };

        // Cold start: no history, only the block keys.
        auto cold = model.create_state();
        measure(cold, 101, "cold start");

        // Short history below the ring capacity.
        auto st = model.create_state();
        model.commit_context(st, make_bf16({20, cfg.tap_in_dim()}, 71, 0.3f), 0);
        measure(st, 102, "pos 20");

        // Prefill to 2044, then decode-sized commits that cross the 2,048 window, the 2,064-slot
        // ring capacity and the cursor wrap.
        st = model.create_state();
        model.commit_context(st, make_bf16({2044, cfg.tap_in_dim()}, 72, 0.3f), 0);
        measure(st, 103, "pos 2044");
        uint32_t seed = 200;
        for (int rows : {3, 8, 1, 5, 8, 2, 8, 7, 4}) {
            model.commit_context(st, make_bf16({rows, cfg.tap_in_dim()}, seed, 0.3f), st.next_pos);
            measure(st, seed + 1, "pos " + std::to_string(st.next_pos));
            seed += 2;
        }
        check(st.next_pos == 2090 && st.valid_count == st.ring_capacity && st.write_cursor == 2090 - 2064,
              tag + " ring cursor after the wrap");

        // A long prefill whose tail lands near 16K.
        auto far = model.create_state();
        model.commit_context(far, make_bf16({2100, cfg.tap_in_dim()}, 73, 0.3f), 14280);
        measure(far, 104, "pos 16380");
        model.commit_context(far, make_bf16({8, cfg.tap_in_dim()}, 74, 0.3f), far.next_pos);
        measure(far, 105, "pos 16388");

        // Rollback: a copy taken before a speculative commit replays like a state that never
        // saw it, and the in-place ring update leaves the copy untouched.
        auto saved = st;
        auto fresh = st;
        model.commit_context(st, make_bf16({8, cfg.tap_in_dim()}, 75, 0.3f), st.next_pos);
        Array accepted = make_bf16({3, cfg.tap_in_dim()}, 76, 0.3f);
        st = saved;
        model.commit_context(st, accepted, st.next_pos);
        model.commit_context(fresh, accepted, fresh.next_pos);
        check_history_equal(st, fresh, st.valid_count, tag + " rollback");
        check(bit_differences(attend_all_layers(cfg, st, 106), attend_all_layers(cfg, fresh, 106)) == 0,
              tag + " rollback attention");
        measure(st, 107, "after rollback");

        // Window boundary: a ring holding one extra older key (q_pos - k_pos == 2048 for row 0)
        // attends exactly like the surviving window, bit for bit.
        Array tap = make_bf16({2060, cfg.tap_in_dim()}, 77, 0.3f);
        // Both states project the surviving rows in one 2,047-row commit, so the GEMM tiling and
        // therefore the ring rows are the same bit for bit.
        Array survivors = mx::slice(tap, {13, 0}, {2060, cfg.tap_in_dim()});
        auto s_full = model.create_state();
        model.commit_context(s_full, mx::slice(tap, {0, 0}, {13, cfg.tap_in_dim()}), 0);
        model.commit_context(s_full, survivors, 13);
        auto s_win = model.create_state();
        model.commit_context(s_win, survivors, 13);
        check_history_equal(s_full, s_win, 2047, tag + " window");
        check(bit_differences(attend_all_layers(cfg, s_full, 108), attend_all_layers(cfg, s_win, 108)) == 0,
              tag + " window boundary attention");
        measure(s_full, 109, "window boundary");

        // query_pos_override: history keys at or past the query block are masked.
        measure(s_full, 110, "query override", 1500);
    }
    std::cout << "[PASS] test_ring_and_attend (" << points << " points, max rel err " << worst << ")\n";
}

struct ScopedEnv {
    std::string key;
    std::optional<std::string> prev;
    ScopedEnv(const char* name, const char* value) : key(name) {
        if (const char* old = std::getenv(name)) prev = old;
        if (value) {
            setenv(name, value, 1);
        } else {
            unsetenv(name);
        }
    }
    ~ScopedEnv() {
        if (prev) {
            setenv(key.c_str(), prev->c_str(), 1);
        } else {
            unsetenv(key.c_str());
        }
    }
};

bool memcmp_equal(const Array& a, const Array& b) {
    Array ac = mx::contiguous(a);
    Array bc = mx::contiguous(b);
    mx::eval(ac, bc);
    mx::synchronize();
    return ac.shape() == bc.shape() && ac.dtype() == bc.dtype() && ac.nbytes() == bc.nbytes() &&
           std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
}

Array bf16_from_bits(const std::vector<uint16_t>& bits, const mx::Shape& shape) {
    Array out = mx::view(Array(bits.data(), shape, mx::uint16), mx::bfloat16);
    mx::eval(out);
    mx::synchronize();
    return out;
}

void test_fused_draft_ops() {
    using namespace vf::dflash2;
    const float eps = 1e-6f;
    const NeoXRoPE rope(10000.0f, 128);

    // (a) Extreme raw uint16_t patterns (0x7f7f, 0x8000, 0x0001, qNaN), non-4-aligned, and <8.
    {
        ScopedEnv env("VESPERFORGE_DFLASH2_FUSED_DRAFT", "1");
        const std::array<uint16_t, 12> ext{
            0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x0080u, 0x3f80u,
            0xbf80u, 0x42c8u, 0xc2c8u, 0x7f7fu, 0xff7fu, 0x7fc0u};
        for (int len : {5, 13, 17, 64}) {
            std::vector<uint16_t> gb(static_cast<size_t>(len)), ub(static_cast<size_t>(len));
            for (int i = 0; i < len; ++i) {
                gb[static_cast<size_t>(i)] = ext[static_cast<size_t>(i) % ext.size()];
                ub[static_cast<size_t>(i)] = ext[static_cast<size_t>(i + 3) % ext.size()];
            }
            Array g = bf16_from_bits(gb, {1, len});
            Array u = bf16_from_bits(ub, {1, len});
            // Verify raw uint16_t readback preserves injected extremes.
            const auto* gp = reinterpret_cast<const uint16_t*>(g.data<void>());
            check(gp[0] == 0x0000u && gp[1] == 0x8000u && gp[2] == 0x0001u,
                  "swiglu extreme bit injection readback");
            const uint64_t before = swiglu_dispatch_count();
            Array got = swiglu_f32_bf16(g, u);
            Array ref = swiglu_f32_bf16_stock(g, u);
            check(memcmp_equal(got, ref), "swiglu extreme parity len=" + std::to_string(len));
            const uint64_t delta = swiglu_dispatch_count() - before;
            check(len < 8 ? delta == 0 : delta == 1, "swiglu dispatch count len=" + std::to_string(len));
        }

        const int B = 4, Hq = 4, Hkv = 2, dh = 128;
        std::vector<uint16_t> qb(static_cast<size_t>(B * Hq * dh));
        std::vector<uint16_t> kb(static_cast<size_t>(B * Hkv * dh));
        std::vector<uint16_t> qnb(static_cast<size_t>(dh));
        std::vector<uint16_t> knb(static_cast<size_t>(dh));
        for (size_t i = 0; i < qb.size(); ++i) {
            qb[i] = static_cast<uint16_t>(0x3d00u + ((i * 13u) % 64u));
        }
        for (size_t i = 0; i < kb.size(); ++i) {
            kb[i] = static_cast<uint16_t>(0xbd00u + ((i * 17u) % 64u));
        }
        for (size_t i = 0; i < static_cast<size_t>(dh); ++i) {
            qnb[i] = static_cast<uint16_t>(0x3f00u + ((i * 7u) % 32u));
            knb[i] = static_cast<uint16_t>(0x3f00u + ((i * 11u) % 32u));
        }
        // Isolate qNaN in head 0 of row 0 and keep other heads purely finite and non-constant.
        for (size_t i = 0; i < ext.size(); ++i) {
            qb[i] = ext[i];
            kb[i] = ext[(i + 5) % ext.size()];
        }
        // Head 1 of row 0: finite extreme patterns without qNaN.
        const std::array<uint16_t, 11> finite_ext{
            0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x0080u, 0x3f80u,
            0xbf80u, 0x42c8u, 0xc2c8u, 0x7f7fu, 0xff7fu};
        for (size_t i = 0; i < finite_ext.size(); ++i) {
            qb[size_t(dh) + i] = finite_ext[i];
            kb[size_t(dh) + i] = finite_ext[(i + 3) % finite_ext.size()];
            qnb[i] = finite_ext[i % 9];
            knb[i] = finite_ext[(i + 2) % 9];
        }
        // Deterministic half-ULP reduction-order counterexample for D=128 in head 2 of row 0.
        std::fill(qb.begin() + 2 * dh, qb.begin() + 3 * dh, 0x0000u);
        qb[size_t(2 * dh + 0)] = 0x3f80u;
        qb[size_t(2 * dh + 1)] = 0x3940u;
        qb[size_t(2 * dh + 2)] = 0x3940u;
        qb[size_t(2 * dh + 3)] = 0x3940u;
        qb[size_t(2 * dh + 4)] = 0x3f6eu;
        Array q_raw = bf16_from_bits(qb, {B, Hq * dh});
        Array k_raw = bf16_from_bits(kb, {B, Hkv * dh});
        Array qn = bf16_from_bits(qnb, {dh});
        Array kn = bf16_from_bits(knb, {dh});
        const auto* qrp = reinterpret_cast<const uint16_t*>(q_raw.data<void>());
        check(qrp[9] == 0x7f7fu && qrp[11] == 0x7fc0u, "prep_qk_rope extreme readback");
        const int32_t pv[4] = {0, 17, 4096, 131072};
        Array pos(pv, {B}, mx::int32);
        const uint64_t before = prep_qk_rope_dispatch_count();
        auto [gq, gk] = prep_qk_rope(q_raw, k_raw, qn, kn, pos, rope, B, Hq, Hkv, dh, eps);
        auto [rq, rk] = prep_qk_rope_stock(q_raw, k_raw, qn, kn, pos, rope, B, Hq, Hkv, dh, eps);
        check(prep_qk_rope_dispatch_count() == before + 1, "prep_qk_rope dispatch count");
        check(memcmp_equal(gq, rq) && memcmp_equal(gk, rk), "prep_qk_rope extreme parity");

        // Deterministic half-ULP counterexample for D=256 spanning both simdgroups.
        {
            const int d256 = 256;
            const NeoXRoPE rope256(10000.0f, d256);
            std::vector<uint16_t> q256(static_cast<size_t>(2 * 2 * d256), 0x0000u);
            std::vector<uint16_t> k256(static_cast<size_t>(2 * 1 * d256), 0x0000u);
            q256[0] = 0x3f80u; q256[1] = 0x3940u; q256[2] = 0x3940u; q256[3] = 0x3940u; q256[4] = 0x3f6eu;
            q256[128] = 0x3f80u; q256[129] = 0x3940u; q256[130] = 0x3940u; q256[131] = 0x3940u; q256[132] = 0x3f6eu;
            for (int c = 0; c < d256; ++c) {
                q256[size_t(d256 + c)] = static_cast<uint16_t>(0x3d00u + ((c * 19) % 64));
                k256[size_t(c)] = static_cast<uint16_t>(0xbd00u + ((c * 23) % 64));
            }
            k256[size_t(d256 + 0)] = 0x3f80u;
            k256[size_t(d256 + 1)] = 0x3940u;
            k256[size_t(d256 + 2)] = 0x3940u;
            k256[size_t(d256 + 3)] = 0x3940u;
            k256[size_t(d256 + 4)] = 0x3f6eu;
            Array q2 = bf16_from_bits(q256, {2, 2 * d256});
            Array k2 = bf16_from_bits(k256, {2, 1 * d256});
            Array qn2 = make_gamma(d256, 941);
            Array kn2 = make_gamma(d256, 942);
            const int32_t pv2[2] = {3, 4097};
            Array pos2(pv2, {2}, mx::int32);
            const uint64_t b256 = prep_qk_rope_dispatch_count();
            auto [gq2, gk2] = prep_qk_rope(q2, k2, qn2, kn2, pos2, rope256, 2, 2, 1, d256, eps);
            auto [rq2, rk2] = prep_qk_rope_stock(q2, k2, qn2, kn2, pos2, rope256, 2, 2, 1, d256, eps);
            check(prep_qk_rope_dispatch_count() == b256 + 1, "D=256 prep_qk_rope dispatch count");
            check(memcmp_equal(gq2, rq2) && memcmp_equal(gk2, rk2), "D=256 prep_qk_rope half-ULP parity");
        }

        // Sweep d_h in {16, 32, 64, 128, 256} positive hits + d_h = 18 negative fallback.
        for (int td : {16, 32, 64, 128, 256, 18}) {
            const NeoXRoPE tr(10000.0f, td);
            Array tq = make_bf16({2, 2 * td}, 950u + static_cast<uint32_t>(td), 1.5f);
            Array tk = make_bf16({2, 1 * td}, 960u + static_cast<uint32_t>(td), 1.5f);
            Array tqn = make_gamma(td, 970u + static_cast<uint32_t>(td));
            Array tkn = make_gamma(td, 980u + static_cast<uint32_t>(td));
            const int32_t tpv[2] = {7, 2049};
            Array tpos(tpv, {2}, mx::int32);
            const uint64_t tb = prep_qk_rope_dispatch_count();
            auto [tgq, tgk] = prep_qk_rope(tq, tk, tqn, tkn, tpos, tr, 2, 2, 1, td, eps);
            auto [trq, trk] = prep_qk_rope_stock(tq, tk, tqn, tkn, tpos, tr, 2, 2, 1, td, eps);
            const uint64_t tdelta = prep_qk_rope_dispatch_count() - tb;
            check(td == 18 ? tdelta == 0 : tdelta == 1, "prep_qk_rope sweep dispatch d_h=" + std::to_string(td));
            check(memcmp_equal(tgq, trq) && memcmp_equal(tgk, trk), "prep_qk_rope sweep parity d_h=" + std::to_string(td));
        }
    }

    // (b) 8-block qNaN poisoned allocator pool physical address reuse + memcmp == 0.
    {
        ScopedEnv env("VESPERFORGE_DFLASH2_FUSED_DRAFT", "1");
        mx::synchronize();
        mx::clear_cache();
        const int B = 4, Hq = 4, Hkv = 2, dh = 128;
        std::set<const void*> poisoned;
        {
            std::vector<Array> blocks;
            blocks.reserve(8);
            const std::vector<uint16_t> qnan_q(static_cast<size_t>(B * Hq * dh), 0x7fc0u);
            const std::vector<uint16_t> qnan_k(static_cast<size_t>(B * Hkv * dh), 0x7fc0u);
            for (int i = 0; i < 4; ++i) {
                blocks.push_back(bf16_from_bits(qnan_q, {B, Hq, dh}));
                blocks.push_back(bf16_from_bits(qnan_k, {B, Hkv, dh}));
            }
            for (const auto& blk : blocks) poisoned.insert(blk.data<void>());
        }
        mx::synchronize();
        Array g = make_bf16({B, Hq * dh}, 901, 2.0f);
        Array u = make_bf16({B, Hq * dh}, 902, 1.5f);
        Array sw_got = swiglu_f32_bf16(g, u);
        mx::eval(sw_got);
        mx::synchronize();
        check(poisoned.count(sw_got.data<void>()) > 0, "swiglu did not reuse poisoned pool buffer");
        check(memcmp_equal(sw_got, swiglu_f32_bf16_stock(g, u)), "swiglu poisoned pool parity");

        Array q_raw = make_bf16({B, Hq * dh}, 903, 1.2f);
        Array k_raw = make_bf16({B, Hkv * dh}, 904, 1.2f);
        Array qn = make_bf16({dh}, 905, 0.8f);
        Array kn = make_bf16({dh}, 906, 0.8f);
        const int32_t pv[4] = {12, 13, 14, 15};
        Array pos(pv, {B}, mx::int32);
        auto [gq, gk] = prep_qk_rope(q_raw, k_raw, qn, kn, pos, rope, B, Hq, Hkv, dh, eps);
        mx::eval(gq, gk);
        mx::synchronize();
        check(poisoned.count(gq.data<void>()) > 0 || poisoned.count(gk.data<void>()) > 0,
              "prep_qk_rope did not reuse poisoned pool buffer");
        auto [rq, rk] = prep_qk_rope_stock(q_raw, k_raw, qn, kn, pos, rope, B, Hq, Hkv, dh, eps);
        check(memcmp_equal(gq, rq) && memcmp_equal(gk, rk), "prep_qk_rope poisoned pool parity");
    }

    // (c) Lazy non-contiguous slices (stride 2 and offset-1 stride-1).
    {
        ScopedEnv env("VESPERFORGE_DFLASH2_FUSED_DRAFT", "1");
        Array big_g = make_bf16({4, 64}, 911, 2.5f);
        Array big_u = make_bf16({4, 64}, 912, 1.5f);
        Array lazy_g_s2 = mx::slice(big_g, {0, 0}, {4, 64}, {1, 2});
        Array lazy_u_s2 = mx::slice(big_u, {0, 0}, {4, 64}, {1, 2});
        check(!lazy_g_s2.is_available() && !lazy_u_s2.is_available(), "stride-2 slice must be lazy");
        Array got_s2 = swiglu_f32_bf16(lazy_g_s2, lazy_u_s2);
        mx::eval(lazy_g_s2, lazy_u_s2, got_s2);
        check(!lazy_g_s2.flags().row_contiguous, "stride-2 slice must stay non-contiguous");
        check(memcmp_equal(got_s2, swiglu_f32_bf16_stock(lazy_g_s2, lazy_u_s2)), "swiglu stride-2 parity");

        Array lazy_g_off = mx::slice(big_g, {0, 1}, {4, 34});
        Array lazy_u_off = mx::slice(big_u, {0, 1}, {4, 34});
        check(!lazy_g_off.is_available() && !lazy_u_off.is_available(), "offset-1 slice must be lazy");
        Array got_off = swiglu_f32_bf16(lazy_g_off, lazy_u_off);
        mx::eval(lazy_g_off, lazy_u_off, got_off);
        check(!lazy_g_off.flags().row_contiguous, "offset-1 slice must stay non-contiguous");
        check(memcmp_equal(got_off, swiglu_f32_bf16_stock(lazy_g_off, lazy_u_off)), "swiglu offset-1 parity");

        const int B = 2, Hq = 2, Hkv = 1, dh = 128;
        Array q_big = make_bf16({4, Hq * dh * 2}, 913, 1.0f);
        Array k_big = make_bf16({4, Hkv * dh * 2}, 914, 1.0f);
        Array q_s2 = mx::slice(q_big, {0, 0}, {B, Hq * dh * 2}, {1, 2});
        Array k_s2 = mx::slice(k_big, {0, 1}, {B, Hkv * dh + 1});
        Array qn = make_bf16({dh}, 915, 0.7f);
        Array kn = make_bf16({dh}, 916, 0.7f);
        const int32_t pv[2] = {5, 6};
        Array pos(pv, {B}, mx::int32);
        check(!q_s2.is_available() && !k_s2.is_available(), "prep_qk_rope slices must be lazy");
        auto [gq, gk] = prep_qk_rope(q_s2, k_s2, qn, kn, pos, rope, B, Hq, Hkv, dh, eps);
        mx::eval(q_s2, k_s2, gq, gk);
        check(!q_s2.flags().row_contiguous && !k_s2.flags().row_contiguous,
              "prep_qk_rope slices must stay non-contiguous");
        auto [rq, rk] = prep_qk_rope_stock(q_s2, k_s2, qn, kn, pos, rope, B, Hq, Hkv, dh, eps);
        check(memcmp_equal(gq, rq) && memcmp_equal(gk, rk), "prep_qk_rope lazy slice parity");

        // Contiguous 1D offset-1 reshaped views with 2-byte alignment (ptr % 8 == 2).
        const int sw_n = 4 * 32;
        Array g_flat = make_bf16({1 + sw_n}, 917, 2.0f);
        Array u_flat = make_bf16({1 + sw_n}, 918, 1.5f);
        Array g_1d = mx::reshape(mx::slice(g_flat, {1}, {1 + sw_n}), {4, 32});
        Array u_1d = mx::reshape(mx::slice(u_flat, {1}, {1 + sw_n}), {4, 32});
        mx::eval(g_1d, u_1d);
        check(g_1d.flags().row_contiguous && u_1d.flags().row_contiguous,
              "swiglu 1D offset-1 views must be row_contiguous");
        check((reinterpret_cast<uintptr_t>(g_1d.data<void>()) % 8u) == 2u &&
              (reinterpret_cast<uintptr_t>(u_1d.data<void>()) % 8u) == 2u,
              "swiglu 1D offset-1 views must have ptr % 8 == 2");
        const uint64_t sb1d = swiglu_dispatch_count();
        Array got_sw1d = swiglu_f32_bf16(g_1d, u_1d);
        check(swiglu_dispatch_count() == sb1d + 1, "swiglu 1D offset-1 must dispatch fused kernel");
        check(memcmp_equal(got_sw1d, swiglu_f32_bf16_stock(g_1d, u_1d)), "swiglu 1D offset-1 parity");

        const int q_n = B * Hq * dh;
        const int k_n = B * Hkv * dh;
        Array q_flat = make_bf16({1 + q_n}, 919, 1.0f);
        Array k_flat = make_bf16({1 + k_n}, 920, 1.0f);
        Array q_1d = mx::reshape(mx::slice(q_flat, {1}, {1 + q_n}), {B, Hq * dh});
        Array k_1d = mx::reshape(mx::slice(k_flat, {1}, {1 + k_n}), {B, Hkv * dh});
        mx::eval(q_1d, k_1d);
        check(q_1d.flags().row_contiguous && k_1d.flags().row_contiguous,
              "prep_qk_rope 1D offset-1 views must be row_contiguous");
        check((reinterpret_cast<uintptr_t>(q_1d.data<void>()) % 8u) == 2u &&
              (reinterpret_cast<uintptr_t>(k_1d.data<void>()) % 8u) == 2u,
              "prep_qk_rope 1D offset-1 views must have ptr % 8 == 2");
        const uint64_t pb1d = prep_qk_rope_dispatch_count();
        auto [gq1d, gk1d] = prep_qk_rope(q_1d, k_1d, qn, kn, pos, rope, B, Hq, Hkv, dh, eps);
        check(prep_qk_rope_dispatch_count() == pb1d + 1, "prep_qk_rope 1D offset-1 must dispatch fused kernel");
        auto [rq1d, rk1d] = prep_qk_rope_stock(q_1d, k_1d, qn, kn, pos, rope, B, Hq, Hkv, dh, eps);
        check(memcmp_equal(gq1d, rq1d) && memcmp_equal(gk1d, rk1d), "prep_qk_rope 1D offset-1 parity");
    }

    // (d) Env=0, CPU same-device fallback, and single-factor negative guards (0 hits).
    {
        const int B = 2, Hq = 2, Hkv = 1, dh = 128;
        Array g = make_bf16({B, 32}, 921, 1.5f);
        Array u = make_bf16({B, 32}, 922, 1.5f);
        Array q_raw = make_bf16({B, Hq * dh}, 923, 1.0f);
        Array k_raw = make_bf16({B, Hkv * dh}, 924, 1.0f);
        Array qn = make_bf16({dh}, 925, 0.7f);
        Array kn = make_bf16({dh}, 926, 0.7f);
        const int32_t pv[2] = {10, 11};
        Array pos(pv, {B}, mx::int32);

        {
            ScopedEnv off("VESPERFORGE_DFLASH2_FUSED_DRAFT", "0");
            const uint64_t sb = swiglu_dispatch_count();
            const uint64_t pb = prep_qk_rope_dispatch_count();
            Array sw = swiglu_f32_bf16(g, u);
            auto [gq, gk] = prep_qk_rope(q_raw, k_raw, qn, kn, pos, rope, B, Hq, Hkv, dh, eps);
            check(swiglu_dispatch_count() == sb && prep_qk_rope_dispatch_count() == pb,
                  "env=0 must record zero fused dispatches");
            check(memcmp_equal(sw, swiglu_f32_bf16_stock(g, u)), "env=0 swiglu parity");
            auto [rq, rk] = prep_qk_rope_stock(q_raw, k_raw, qn, kn, pos, rope, B, Hq, Hkv, dh, eps);
            check(memcmp_equal(gq, rq) && memcmp_equal(gk, rk), "env=0 prep_qk_rope parity");
        }
        {
            ScopedEnv on("VESPERFORGE_DFLASH2_FUSED_DRAFT", "1");
            const uint64_t sb = swiglu_dispatch_count();
            const uint64_t pb = prep_qk_rope_dispatch_count();
            // Negative guards: FP32 dtype, numel < 8, d_h < 16.
            Array gf = mx::astype(g, mx::float32);
            Array uf = mx::astype(u, mx::float32);
            check(memcmp_equal(swiglu_f32_bf16(gf, uf), swiglu_f32_bf16_stock(gf, uf)),
                  "fp32 swiglu fallback parity");
            Array g4 = make_bf16({1, 4}, 927, 1.0f);
            Array u4 = make_bf16({1, 4}, 928, 1.0f);
            check(memcmp_equal(swiglu_f32_bf16(g4, u4), swiglu_f32_bf16_stock(g4, u4)),
                  "small swiglu fallback parity");
            const NeoXRoPE small_rope(10000.0f, 8);
            Array qs = make_bf16({1, 8}, 929, 1.0f);
            Array ks = make_bf16({1, 8}, 930, 1.0f);
            Array qns = make_bf16({8}, 931, 0.7f);
            Array kns = make_bf16({8}, 932, 0.7f);
            Array pos1(pv, {1}, mx::int32);
            auto [sq, sk] = prep_qk_rope(qs, ks, qns, kns, pos1, small_rope, 1, 1, 1, 8, eps);
            auto [srq, srk] = prep_qk_rope_stock(qs, ks, qns, kns, pos1, small_rope, 1, 1, 1, 8, eps);
            check(memcmp_equal(sq, srq) && memcmp_equal(sk, srk), "small d_h fallback parity");
            check(swiglu_dispatch_count() == sb && prep_qk_rope_dispatch_count() == pb,
                  "negative guards must record zero fused dispatches");

            // CPU device fallback with same-device parity.
            mx::set_default_device(mx::Device::cpu);
            Array sw_cpu = swiglu_f32_bf16(g, u);
            Array sw_cpu_ref = swiglu_f32_bf16_stock(g, u);
            auto [cq, ck] = prep_qk_rope(q_raw, k_raw, qn, kn, pos, rope, B, Hq, Hkv, dh, eps);
            auto [crq, crk] = prep_qk_rope_stock(q_raw, k_raw, qn, kn, pos, rope, B, Hq, Hkv, dh, eps);
            check(memcmp_equal(sw_cpu, sw_cpu_ref), "cpu swiglu parity");
            check(memcmp_equal(cq, crq) && memcmp_equal(ck, crk), "cpu prep_qk_rope parity");
            mx::set_default_device(mx::Device::gpu);
            check(swiglu_dispatch_count() == sb && prep_qk_rope_dispatch_count() == pb,
                  "cpu path must record zero fused dispatches");
        }
    }

    // (e) DFlash2Model::propose_block production entry parity (env=1 vs 0) and +L dispatch counts.
    {
        DFlash2Config cfg;
        cfg.num_hidden_layers = 5;
        cfg.block_size = 8;
        cfg.hidden_size = 64;
        cfg.intermediate_size = 128;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 32;
        cfg.sliding_window = 64;
        cfg.conv_kernel_size = 2;
        cfg.conv_group_size = 16;
        cfg.selector_rank = 32;
        cfg.selector_top_k = 16;
        cfg.vocab_size = 128;
        cfg.mask_token_id = 1;
        cfg.rope_theta = 10000000.0f;
        cfg.rms_norm_eps = 1e-6f;
        cfg.max_position_embeddings = 1048576;
        cfg.is_causal = false;
        cfg.target_layer_ids = {2, 6, 10, 14, 18};
        cfg.tap_adapter = TapAdapter::SingleStreamPostLayer;
        cfg.validate();

        std::unordered_map<std::string, Array> tensors;
        const int D = cfg.hidden_size;
        const int I = cfg.intermediate_size;
        tensors.emplace("fc.weight", make_bf16({D, cfg.tap_in_dim()}, 1001, 0.12f));
        tensors.emplace("hidden_norm.weight", make_gamma(D, 1002));
        tensors.emplace("norm.weight", make_gamma(D, 1003));
        tensors.emplace("candidate_selector.hidden_projection.weight", make_bf16({cfg.selector_rank, D}, 1004, 0.15f));
        tensors.emplace("candidate_selector.predecessor_codebook", make_bf16({cfg.vocab_size, cfg.selector_rank}, 1005, 0.2f));
        tensors.emplace("candidate_selector.successor_codebook", make_bf16({cfg.vocab_size, cfg.selector_rank}, 1006, 0.2f));
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const uint32_t sb = 1100u + 100u * static_cast<uint32_t>(l);
            tensors.emplace(p + "input_layernorm.weight", make_gamma(D, sb + 1));
            tensors.emplace(p + "attention_conv.base_kernel", make_bf16({2, cfg.conv_kernel_size, D}, sb + 2, 0.2f));
            tensors.emplace(p + "attention_conv.kernel_projection.weight", make_bf16({cfg.conv_proj_dim(), D}, sb + 3, 0.15f));
            tensors.emplace(p + "self_attn.q_proj.weight", make_bf16({cfg.q_dim(), D}, sb + 4, 0.15f));
            tensors.emplace(p + "self_attn.k_proj.weight", make_bf16({cfg.kv_dim(), D}, sb + 5, 0.15f));
            tensors.emplace(p + "self_attn.v_proj.weight", make_bf16({cfg.kv_dim(), D}, sb + 6, 0.15f));
            tensors.emplace(p + "self_attn.o_proj.weight", make_bf16({D, cfg.q_dim()}, sb + 7, 0.15f));
            tensors.emplace(p + "self_attn.q_norm.weight", make_gamma(cfg.head_dim, sb + 8));
            tensors.emplace(p + "self_attn.k_norm.weight", make_gamma(cfg.head_dim, sb + 9));
            tensors.emplace(p + "post_attention_layernorm.weight", make_gamma(D, sb + 10));
            tensors.emplace(p + "mlp_conv.base_kernel", make_bf16({2, cfg.conv_kernel_size, D}, sb + 11, 0.2f));
            tensors.emplace(p + "mlp_conv.kernel_projection.weight", make_bf16({cfg.conv_proj_dim(), D}, sb + 12, 0.15f));
            tensors.emplace(p + "mlp.gate_proj.weight", make_bf16({I, D}, sb + 13, 0.12f));
            tensors.emplace(p + "mlp.up_proj.weight", make_bf16({I, D}, sb + 14, 0.12f));
            tensors.emplace(p + "mlp.down_proj.weight", make_bf16({D, I}, sb + 15, 0.12f));
        }
        DFlash2Model model = DFlash2Model::load(cfg, tensors, DraftQuant::Bf16);
        DFlash2State st(cfg);
        model.commit_context(st, make_bf16({6, cfg.tap_in_dim()}, 1701, 0.2f), 0);
        Array embeds = make_bf16({cfg.vocab_size, D}, 1702, 0.2f);
        Array lm_w = make_bf16({cfg.vocab_size, D}, 1703, 0.2f);
        mx::eval(embeds, lm_w);

        Array h_fused = mx::zeros({1});
        Array h_stock = mx::zeros({1});
        DFlash2Proposal prop_fused;
        DFlash2Proposal prop_stock;
        {
            ScopedEnv on("VESPERFORGE_DFLASH2_FUSED_DRAFT", "1");
            const uint64_t pb = prep_qk_rope_dispatch_count();
            const uint64_t sb = swiglu_dispatch_count();
            prop_fused = model.propose_block(st, 7u, embeds, [&](const Array& h_prop) {
                h_fused = h_prop;
                return mx::matmul(mx::astype(h_prop, mx::float32),
                                  mx::transpose(mx::astype(lm_w, mx::float32)));
            });
            check(prep_qk_rope_dispatch_count() == pb + static_cast<uint64_t>(cfg.num_hidden_layers),
                  "propose_block env=1 must dispatch prep_qk_rope L times");
            check(swiglu_dispatch_count() == sb + static_cast<uint64_t>(cfg.num_hidden_layers),
                  "propose_block env=1 must dispatch swiglu L times");
        }
        {
            ScopedEnv off("VESPERFORGE_DFLASH2_FUSED_DRAFT", "0");
            const uint64_t pb = prep_qk_rope_dispatch_count();
            const uint64_t sb = swiglu_dispatch_count();
            prop_stock = model.propose_block(st, 7u, embeds, [&](const Array& h_prop) {
                h_stock = h_prop;
                return mx::matmul(mx::astype(h_prop, mx::float32),
                                  mx::transpose(mx::astype(lm_w, mx::float32)));
            });
            check(prep_qk_rope_dispatch_count() == pb && swiglu_dispatch_count() == sb,
                  "propose_block env=0 must record zero fused dispatches");
        }
        check(memcmp_equal(h_fused, h_stock), "propose_block env=1 vs 0 hidden parity");
        check(prop_fused.draft_tokens == prop_stock.draft_tokens,
              "propose_block env=1 vs 0 draft token parity");
    }
    std::cout << "[PASS] test_fused_draft_ops\n";
}

}  // namespace

int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        test_topk_span64();
        test_absorb_parity();
        test_ring_and_attend();
        test_fused_draft_ops();
        std::cout << "ALL DFLASH2 FAST KERNEL TESTS PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
