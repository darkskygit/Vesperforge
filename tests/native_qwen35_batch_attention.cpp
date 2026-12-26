#include "qwen35.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace vf;
using namespace vf::qwen35;

constexpr int width = 64;
constexpr int lanes = 4;
constexpr int delta_width = gdn::value_heads * gdn::dim;

struct EnvGuard {
    std::string name;
    bool had_old = false;
    std::string old_val;
    EnvGuard(const char* n, const char* v) : name(n) {
        if (const char* cur = std::getenv(n)) {
            had_old = true;
            old_val = cur;
        }
        if (v) {
            setenv(n, v, 1);
        } else {
            unsetenv(n);
        }
    }
    ~EnvGuard() {
        if (had_old) {
            setenv(name.c_str(), old_val.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

struct DeviceGuard {
    mx::Device prev;
    explicit DeviceGuard(mx::Device next) : prev(mx::default_device()) {
        mx::set_default_device(next);
    }
    ~DeviceGuard() {
        mx::set_default_device(prev);
    }
};

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::abort();
    }
}

bool bit_equal(const Array& actual, const Array& expected) {
    auto a = mx::view(mx::contiguous(actual), mx::uint16);
    auto b = mx::view(mx::contiguous(expected), mx::uint16);
    auto eq = mx::array_equal(a, b);
    mx::eval(eq);
    return eq.item<bool>();
}

void projection(Weights& weights, const std::string& name, int input, int output, uint32_t seed = 0) {
    auto w = seed == 0
        ? mx::random::uniform(-0.04f, 0.04f, {output, input}, mx::bfloat16)
        : mx::astype(
              mx::random::uniform(-0.04f, 0.04f, {output, input}, mx::float32, mx::random::key(seed)),
              mx::bfloat16);
    auto tensors = mx::quantize(w, 32, 4);
    mx::eval(tensors[0], tensors[1], tensors[2]);
    weights.tensors.emplace(name + ".weight", tensors[0]);
    weights.tensors.emplace(name + ".scales", tensors[1]);
    weights.tensors.emplace(name + ".biases", tensors[2]);
}

void check_optional(const std::optional<Array>& actual, const std::optional<Array>& expected) {
    assert(actual.has_value() == expected.has_value());
    if (actual) {
        assert(mx::array_equal(*actual, *expected).item<bool>());
    }
}

void check_cpu(const Weights& weights, const Array& input, bool linear) {
    std::array<Cache, lanes> serial, grouped;
    const attention_detail::RotaryEmbedding rotary;
    for (int i = 0; i < lanes; ++i) {
        auto rows = mx::slice(input, {i, 0}, {i + 1, width});
        const int32_t position[] = {i * 3, i * 3, i * 3};
        for (auto* caches : {&serial, &grouped}) {
            for (int step = 0; step <= i; ++step) {
                auto value = attention_block(weights, "layer", linear, rows,
                    Array(position, {1, 3}, mx::int32), (*caches)[i], rotary);
                mx::eval(value);
            }
        }
    }

    std::vector<Array> expected;
    std::array<AttentionLane, lanes> view{};
    for (int i = 0; i < lanes; ++i) {
        auto row = mx::slice(input, {i, 0}, {i + 1, width});
        const int32_t offset = 9 + i * 7;
        const int32_t position[] = {offset, offset, offset};
        expected.push_back(attention_block(weights, "layer", linear, row,
            Array(position, {1, 3}, mx::int32), serial[i], rotary));
        view[i] = {&grouped[i], offset};
    }

    const uint64_t before_gate = full_gate_kernel_calls;
    const uint64_t before_lanes = full_gate_lanes_kernel_calls;
    auto actual = batch_attention(weights, "layer", linear, input, view, rotary, true);
    assert(mx::array_equal(actual, mx::concatenate(std::move(expected), 0)).item<bool>());
    require(full_gate_kernel_calls == before_gate,
            "CPU batch_attention must not invoke GPU full_gate kernel");
    require(full_gate_lanes_kernel_calls == before_lanes,
            "CPU batch_attention must not invoke GPU full_gate_lanes kernel");
    for (int i = 0; i < lanes; ++i) {
        assert(grouped[i].length == serial[i].length);
        check_optional(grouped[i].keys, serial[i].keys);
        check_optional(grouped[i].values, serial[i].values);
        check_optional(grouped[i].delta.conv_tail, serial[i].delta.conv_tail);
        check_optional(grouped[i].delta.recurrent, serial[i].delta.recurrent);
    }
}

Weights make_gpu_full_weights(uint32_t seed) {
    Weights w;
    w.defaults = {32, 4};
    projection(w, "layer.self_attn.q_proj", width, 2 * query_width, seed + 1);
    projection(w, "layer.self_attn.k_proj", width, kv_heads * head_dim, seed + 2);
    projection(w, "layer.self_attn.v_proj", width, kv_heads * head_dim, seed + 3);
    projection(w, "layer.self_attn.o_proj", query_width, width, seed + 4);
    auto qw = mx::astype(
        mx::random::normal({head_dim}, mx::float32, 1.0f, 0.15f, mx::random::key(seed + 5)),
        mx::bfloat16);
    auto kw = mx::astype(
        mx::random::normal({head_dim}, mx::float32, 1.0f, 0.15f, mx::random::key(seed + 6)),
        mx::bfloat16);
    mx::eval(qw, kw);
    w.tensors.emplace("layer.self_attn.q_norm.weight", qw);
    w.tensors.emplace("layer.self_attn.k_norm.weight", kw);
    return w;
}

// Check 1: 4B 1D flat-buffer slice alignment (offset == 4u && byte_addr % 16 == 4)
void test_gpu_4b_slice_alignment() {
    constexpr std::array<int, 4> lane_rows{1, 3, 2, 4};
    constexpr int total_rows = 10;

    auto make_4b_sliced_bf16 = [](const mx::Shape& shape, uint32_t seed) {
        int elems = 1;
        for (int dim : shape) elems *= dim;
        auto flat = mx::astype(
            mx::random::normal({elems + 8}, mx::float32, 0.0f, 2.0f, mx::random::key(seed)),
            mx::bfloat16);
        mx::eval(flat);
        auto sliced = mx::slice(flat, {2}, {2 + elems});
        mx::eval(sliced);
        require(sliced.offset() == 4u, "1D BF16 slice(2) must have byte offset == 4u");
        const auto addr = reinterpret_cast<uintptr_t>(sliced.data<void>());
        require((addr % 16u) == 4u, "1D BF16 slice(2) data pointer must satisfy % 16 == 4");
        auto view = mx::reshape(sliced, shape);
        mx::eval(view);
        require(view.flags().row_contiguous, "reshaped 4B slice must stay row_contiguous");
        require(view.offset() == 4u, "reshaped 4B slice must retain byte offset == 4u");
        return view;
    };

    std::vector<Array> att_hm, att_rm;
    for (int w = 0; w < 4; ++w) {
        att_hm.push_back(make_4b_sliced_bf16({query_heads, lane_rows[w], head_dim}, 1100u + w));
        att_rm.push_back(make_4b_sliced_bf16({lane_rows[w], query_heads, head_dim}, 1200u + w));
    }
    auto qg = make_4b_sliced_bf16({total_rows, 2 * query_width}, 1300u);

    for (bool head_major : {true, false}) {
        const auto& att = head_major ? att_hm : att_rm;
        Array ref = [&] {
            EnvGuard off("VESPERFORGE_QWEN35_BATCH_FULL_GATE", "0");
            const uint64_t c0 = full_gate_lanes_kernel_calls;
            auto out = full_gate_output_lanes(att, qg, head_major);
            mx::eval(out);
            require(full_gate_lanes_kernel_calls == c0, "ENV=0 must not dispatch full_gate_lanes");
            return out;
        }();
        Array got = [&] {
            EnvGuard on("VESPERFORGE_QWEN35_BATCH_FULL_GATE", nullptr);
            const uint64_t c0 = full_gate_lanes_kernel_calls;
            auto out = full_gate_output_lanes(att, qg, head_major);
            mx::eval(out);
            require(full_gate_lanes_kernel_calls == c0 + 1, "4B slice must dispatch full_gate_lanes");
            return out;
        }();
        require(bit_equal(got, ref), "4B 1D slice full_gate_output_lanes must be 0-ULP");
    }

    // Also test single-lane full_gate_output (head_major = true & false) on 4B 1D slices.
    {
        auto s_hm = make_4b_sliced_bf16({query_heads, total_rows, head_dim}, 1400u);
        auto s_rm = make_4b_sliced_bf16({total_rows, query_heads, head_dim}, 1500u);
        for (bool head_major : {true, false}) {
            const auto& att = head_major ? s_hm : s_rm;
            Array ref = [&] {
                EnvGuard off("VESPERFORGE_QWEN_FULL_GATE_KERNEL", "0");
                const uint64_t c0 = full_gate_kernel_calls;
                auto out = full_gate_output(att, qg, head_major);
                mx::eval(out);
                require(full_gate_kernel_calls == c0, "ENV=0 must not dispatch full_gate");
                return out;
            }();
            Array got = [&] {
                EnvGuard on("VESPERFORGE_QWEN_FULL_GATE_KERNEL", nullptr);
                const uint64_t c0 = full_gate_kernel_calls;
                auto out = full_gate_output(att, qg, head_major);
                mx::eval(out);
                require(full_gate_kernel_calls == c0 + 1, "4B slice must dispatch full_gate");
                return out;
            }();
            require(bit_equal(got, ref), "4B 1D slice full_gate_output must be 0-ULP");
        }
    }
    std::cout << "  [PASS] 4B 1D slice alignment (offset==4u && %16==4, single & lanes, head-major & row-major)\n";
}

// Check 2: Cross-lane special-value isolation (qNaN / +/-Inf / -0.0f / subnormal)
void test_gpu_special_value_isolation(const Weights& w, const attention_detail::RotaryEmbedding& rotary) {
    constexpr std::array<int, 4> lane_rows{1, 5, 2, 7};
    constexpr int total_rows = 15;

    std::vector<Array> att_lanes;
    for (int i = 0; i < 4; ++i) {
        const int elems = query_heads * lane_rows[i] * head_dim;
        std::vector<uint16_t> raw(static_cast<size_t>(elems), 0x3f80u); // 1.0 bf16
        if (i == 1) {
            for (int k = 0; k < elems; ++k) {
                switch (k % 5) {
                    case 0: raw[k] = 0x7fc0u; break; // qNaN
                    case 1: raw[k] = 0x7f80u; break; // +Inf
                    case 2: raw[k] = 0xff80u; break; // -Inf
                    case 3: raw[k] = 0x8000u; break; // -0.0
                    default: raw[k] = 0x0001u; break; // smallest positive BF16 subnormal
                }
            }
        } else {
            for (int k = 0; k < elems; ++k) {
                raw[k] = (k % 7 == 0) ? 0x8000u : ((k % 7 == 1) ? 0x0001u : static_cast<uint16_t>(0x3e80u + (k % 32)));
            }
        }
        auto arr = mx::view(Array(raw.data(), {query_heads, lane_rows[i], head_dim}, mx::uint16), mx::bfloat16);
        mx::eval(arr);
        att_lanes.push_back(std::move(arr));
    }

    const int qg_elems = total_rows * 2 * query_width;
    std::vector<uint16_t> qg_raw(static_cast<size_t>(qg_elems), 0x3f00u);
    for (int r = 0; r < total_rows; ++r) {
        const bool poisoned = (r >= lane_rows[0] && r < lane_rows[0] + lane_rows[1]);
        for (int c = 0; c < 2 * query_width; ++c) {
            const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(2 * query_width) + static_cast<size_t>(c);
            if (poisoned) {
                qg_raw[idx] = (c % 3 == 0) ? 0x7fc0u : ((c % 3 == 1) ? 0x7f80u : 0xff80u);
            } else {
                qg_raw[idx] = (c % 5 == 0) ? 0x8000u : static_cast<uint16_t>(0xbf00u + (c % 64));
            }
        }
    }
    auto qg = mx::view(Array(qg_raw.data(), {total_rows, 2 * query_width}, mx::uint16), mx::bfloat16);
    mx::eval(qg);

    Array ref = [&] {
        EnvGuard off("VESPERFORGE_QWEN35_BATCH_FULL_GATE", "0");
        auto out = full_gate_output_lanes(att_lanes, qg, true);
        mx::eval(out);
        return out;
    }();
    Array got = [&] {
        EnvGuard on("VESPERFORGE_QWEN35_BATCH_FULL_GATE", nullptr);
        auto out = full_gate_output_lanes(att_lanes, qg, true);
        mx::eval(out);
        return out;
    }();

    // Clean lanes (0, 2, 3) must be strictly bit-identical (0-ULP) and NaN-free.
    int off = 0;
    for (int i = 0; i < 4; ++i) {
        if (i != 1) {
            auto g_lane = mx::slice(got, {off, 0}, {off + lane_rows[i], query_width});
            auto r_lane = mx::slice(ref, {off, 0}, {off + lane_rows[i], query_width});
            require(bit_equal(g_lane, r_lane), "clean lane output must be bit-identical under Lane 1 qNaN poison");
            auto has_nan = mx::any(mx::isnan(g_lane));
            mx::eval(has_nan);
            require(!has_nan.item<bool>(), "clean lane must have zero NaN contamination");
        }
        off += lane_rows[i];
    }

    // Also test row-major (BLHD) lanes special-value isolation.
    {
        std::vector<Array> att_rm;
        att_rm.reserve(4);
        for (int i = 0; i < 4; ++i) {
            auto rm = mx::contiguous(mx::transpose(att_lanes[i], {1, 0, 2}), false);
            mx::eval(rm);
            att_rm.push_back(std::move(rm));
        }
        Array ref_rm = [&] {
            EnvGuard off("VESPERFORGE_QWEN35_BATCH_FULL_GATE", "0");
            auto out = full_gate_output_lanes(att_rm, qg, false);
            mx::eval(out);
            return out;
        }();
        Array got_rm = [&] {
            EnvGuard on("VESPERFORGE_QWEN35_BATCH_FULL_GATE", nullptr);
            auto out = full_gate_output_lanes(att_rm, qg, false);
            mx::eval(out);
            return out;
        }();
        int off_rm = 0;
        for (int i = 0; i < 4; ++i) {
            if (i != 1) {
                auto g_lane = mx::slice(got_rm, {off_rm, 0}, {off_rm + lane_rows[i], query_width});
                auto r_lane = mx::slice(ref_rm, {off_rm, 0}, {off_rm + lane_rows[i], query_width});
                require(bit_equal(g_lane, r_lane), "row-major clean lane output must be 0-ULP under Lane 1 poison");
                auto has_nan = mx::any(mx::isnan(g_lane));
                mx::eval(has_nan);
                require(!has_nan.item<bool>(), "row-major clean lane must have zero NaN contamination");
            }
            off_rm += lane_rows[i];
        }
    }

    // Also test prefill_attention with poisoned Lane 1 input x.
    std::vector<uint16_t> x_raw(static_cast<size_t>(total_rows * width), 0x3d00u);
    for (int r = lane_rows[0]; r < lane_rows[0] + lane_rows[1]; ++r) {
        for (int c = 0; c < width; ++c) {
            x_raw[static_cast<size_t>(r * width + c)] = (c % 2 == 0) ? 0x7fc0u : 0xff80u;
        }
    }
    auto x = mx::view(Array(x_raw.data(), {total_rows, width}, mx::uint16), mx::bfloat16);
    std::vector<Array> pos_lanes;
    for (int i = 0; i < 4; ++i) {
        auto p = mx::repeat(mx::reshape(mx::arange(i * 10, i * 10 + lane_rows[i], mx::int32), {lane_rows[i], 1}), 3, 1);
        mx::eval(p);
        pos_lanes.push_back(std::move(p));
    }
    mx::eval(x);

    std::array<Cache, 4> c_ref, c_got;
    std::vector<PrefillAttentionLane> l_ref, l_got;
    for (int i = 0; i < 4; ++i) {
        l_ref.push_back({&c_ref[i], pos_lanes[i]});
        l_got.push_back({&c_got[i], pos_lanes[i]});
    }
    auto pf_ref = [&] {
        EnvGuard off("VESPERFORGE_QWEN35_BATCH_FULL_GATE", "0");
        auto out = prefill_attention(w, "layer", false, x, l_ref, rotary);
        mx::eval(out);
        return out;
    }();
    auto pf_got = [&] {
        EnvGuard on("VESPERFORGE_QWEN35_BATCH_FULL_GATE", nullptr);
        auto out = prefill_attention(w, "layer", false, x, l_got, rotary);
        mx::eval(out);
        return out;
    }();
    off = 0;
    for (int i = 0; i < 4; ++i) {
        if (i != 1) {
            auto g_lane = mx::slice(pf_got, {off, 0}, {off + lane_rows[i], width});
            auto r_lane = mx::slice(pf_ref, {off, 0}, {off + lane_rows[i], width});
            require(bit_equal(g_lane, r_lane), "prefill_attention clean lane must be 0-ULP under Lane 1 poison");
            require(bit_equal(*c_got[i].keys, *c_ref[i].keys), "prefill_attention clean lane K cache must be 0-ULP");
            require(bit_equal(*c_got[i].values, *c_ref[i].values), "prefill_attention clean lane V cache must be 0-ULP");
        }
        off += lane_rows[i];
    }
    std::cout << "  [PASS] cross-lane special-value isolation (qNaN / +/-Inf / -0.0 / subnormal)\n";
}

// Check 3: prefill_attention + batch_attention (exact) parity, prewarm zero-leak, W=4->3->2 narrowing, ENV=0
void test_gpu_dual_entries_and_prewarm(const Weights& w, const attention_detail::RotaryEmbedding& rotary) {
    // Prewarm must not leak counters.
    {
        const uint64_t f0 = full_gate_kernel_calls;
        const uint64_t c0 = full_gate_lanes_kernel_calls;
        prewarm_full_gate_lanes();
        require(full_gate_kernel_calls == f0, "prewarm_full_gate_lanes must not leak full_gate counter");
        require(full_gate_lanes_kernel_calls == c0, "prewarm_full_gate_lanes must not leak full_gate_lanes counter");
    }

    // (a) prefill_attention heterogeneous W=4, W=3, W=2
    const std::vector<std::vector<int>> prefill_shapes = {
        {64, 192, 128, 256},
        {3, 1, 4, 2},
        {5, 11, 7},
        {17, 31},
    };
    for (size_t s = 0; s < prefill_shapes.size(); ++s) {
        const auto& lens = prefill_shapes[s];
        const int W = static_cast<int>(lens.size());
        int total_rows = 0;
        for (int r : lens) total_rows += r;
        auto x = mx::astype(
            mx::random::normal({total_rows, width}, mx::float32, 0.0f, 0.5f, mx::random::key(2000u + static_cast<uint32_t>(s))),
            mx::bfloat16);
        std::vector<Array> pos_lanes;
        for (int i = 0; i < W; ++i) {
            auto p = mx::repeat(mx::reshape(mx::arange(i * 13, i * 13 + lens[i], mx::int32), {lens[i], 1}), 3, 1);
            mx::eval(p);
            pos_lanes.push_back(std::move(p));
        }
        mx::eval(x);

        std::vector<Cache> c_ref(static_cast<size_t>(W)), c_got(static_cast<size_t>(W));
        std::vector<PrefillAttentionLane> l_ref, l_got;
        for (int i = 0; i < W; ++i) {
            l_ref.push_back({&c_ref[i], pos_lanes[i]});
            l_got.push_back({&c_got[i], pos_lanes[i]});
        }
        auto ref = [&] {
            EnvGuard off("VESPERFORGE_QWEN35_BATCH_FULL_GATE", "0");
            const uint64_t g0 = full_gate_lanes_kernel_calls;
            auto out = prefill_attention(w, "layer", false, x, l_ref, rotary);
            mx::eval(out);
            require(full_gate_lanes_kernel_calls == g0, "prefill_attention ENV=0 must not call full_gate_lanes");
            return out;
        }();
        auto got = [&] {
            EnvGuard on("VESPERFORGE_QWEN35_BATCH_FULL_GATE", nullptr);
            const uint64_t g0 = full_gate_lanes_kernel_calls;
            const uint64_t qk0 = qk_norm_rope_kernel_calls;
            auto out = prefill_attention(w, "layer", false, x, l_got, rotary);
            mx::eval(out);
            require(full_gate_lanes_kernel_calls == g0 + 1, "prefill_attention must call full_gate_lanes once");
            require(qk_norm_rope_kernel_calls == qk0 + 1, "prefill_attention must hoist full_qk_norm_rope to 1 call");
            return out;
        }();
        require(bit_equal(got, ref), "prefill_attention batched full attention must be 0-ULP");
        for (int i = 0; i < W; ++i) {
            require(bit_equal(*c_got[i].keys, *c_ref[i].keys), "prefill_attention K cache 0-ULP");
            require(bit_equal(*c_got[i].values, *c_ref[i].values), "prefill_attention V cache 0-ULP");
        }
    }

    // (b) batch_attention (--precision exact, W=4 -> 3 -> 2 narrowing)
    for (int W : {4, 3, 2}) {
        vf::precision::Context ctx;
        ctx.phase = vf::precision::Phase::decode;
        ctx.plan = vf::precision::exact;
        vf::precision::Scope scope(ctx);

        auto x = mx::astype(
            mx::random::normal({W, width}, mx::float32, 0.0f, 0.5f, mx::random::key(3000u + static_cast<uint32_t>(W))),
            mx::bfloat16);
        mx::eval(x);
        std::vector<Cache> c_ref(static_cast<size_t>(W)), c_got(static_cast<size_t>(W));
        std::vector<AttentionLane> l_ref(static_cast<size_t>(W)), l_got(static_cast<size_t>(W));
        for (int i = 0; i < W; ++i) {
            const int past = 32 + i * 19;
            auto k = mx::astype(mx::random::normal({kv_heads, past + 8, head_dim}, mx::float32, 0.0f, 0.5f, mx::random::key(3100u + i)), mx::bfloat16);
            auto v = mx::astype(mx::random::normal({kv_heads, past + 8, head_dim}, mx::float32, 0.0f, 0.5f, mx::random::key(3200u + i)), mx::bfloat16);
            mx::eval(k, v);
            c_ref[i].keys = k; c_ref[i].values = v; c_ref[i].length = past; c_ref[i].max_capacity = past + 8;
            c_got[i].keys = k; c_got[i].values = v; c_got[i].length = past; c_got[i].max_capacity = past + 8;
            l_ref[i] = {&c_ref[i], past + 5};
            l_got[i] = {&c_got[i], past + 5};
        }
        auto ref = [&] {
            EnvGuard off("VESPERFORGE_QWEN35_BATCH_FULL_GATE", "0");
            const uint64_t g0 = full_gate_lanes_kernel_calls;
            auto out = batch_attention(w, "layer", false, x, l_ref, rotary, true);
            mx::eval(out);
            require(full_gate_lanes_kernel_calls == g0, "batch_attention ENV=0 must not call full_gate_lanes");
            return out;
        }();
        auto got = [&] {
            EnvGuard on("VESPERFORGE_QWEN35_BATCH_FULL_GATE", nullptr);
            const uint64_t g0 = full_gate_lanes_kernel_calls;
            const uint64_t qk0 = qk_norm_rope_kernel_calls;
            auto out = batch_attention(w, "layer", false, x, l_got, rotary, true);
            mx::eval(out);
            require(full_gate_lanes_kernel_calls == g0 + 1, "batch_attention exact must call full_gate_lanes once");
            require(qk_norm_rope_kernel_calls == qk0 + 1, "batch_attention exact must hoist full_qk_norm_rope to 1 call");
            return out;
        }();
        require(bit_equal(got, ref), "batch_attention exact batched full attention must be 0-ULP");
        for (int i = 0; i < W; ++i) {
            require(bit_equal(*c_got[i].keys, *c_ref[i].keys), "batch_attention exact K cache 0-ULP");
            require(bit_equal(*c_got[i].values, *c_ref[i].values), "batch_attention exact V cache 0-ULP");
        }
    }
    std::cout << "  [PASS] dual entry points (prefill_attention + batch_attention exact), prewarm zero-leak, W=4/3/2, ENV=0\n";
}

// Check 4: Peak memory reduction on 4x1024 Cohort prefill (peak_on + 28 MiB <= peak_off)
void test_gpu_peak_memory(const Weights& w, const attention_detail::RotaryEmbedding& rotary) {
    constexpr int W = 4;
    constexpr int R = 1024;
    constexpr int total_rows = W * R;
    auto x = mx::astype(
        mx::random::normal({total_rows, width}, mx::float32, 0.0f, 0.5f, mx::random::key(4100u)),
        mx::bfloat16);
    std::vector<Array> pos_lanes;
    for (int i = 0; i < W; ++i) {
        auto p = mx::repeat(mx::reshape(mx::arange(0, R, mx::int32), {R, 1}), 3, 1);
        mx::eval(p);
        pos_lanes.push_back(std::move(p));
    }
    mx::eval(x);
    mx::synchronize();

    auto run_once = [&](const char* env_val) {
        EnvGuard g("VESPERFORGE_QWEN35_BATCH_FULL_GATE", env_val);
        std::array<Cache, W> caches;
        std::vector<PrefillAttentionLane> lv;
        for (int i = 0; i < W; ++i) lv.push_back({&caches[i], pos_lanes[i]});
        auto out = prefill_attention(w, "layer", false, x, lv, rotary);
        mx::eval(out);
        mx::synchronize();
    };

    run_once("0");
    run_once("1");

    mx::clear_cache();
    mx::synchronize();
    mx::reset_peak_memory();
    run_once("0");
    const size_t peak_off = mx::get_peak_memory();

    mx::clear_cache();
    mx::synchronize();
    mx::reset_peak_memory();
    run_once("1");
    const size_t peak_on = mx::get_peak_memory();

    std::printf("  [PASS] 4x1024 Cohort prefill peak memory: off=%.2f MiB, on=%.2f MiB (delta=%+.2f MiB)\n",
                peak_off / (1024.0 * 1024.0), peak_on / (1024.0 * 1024.0),
                (static_cast<double>(peak_on) - static_cast<double>(peak_off)) / (1024.0 * 1024.0));
    require(peak_on + 28u * 1024u * 1024u <= peak_off,
            "4x1024 Cohort prefill peak_on + 28 MiB must be <= peak_off");
}

Weights make_gpu_gdn_weights(uint32_t seed, bool fp32_dt_bias, bool fp32_norm) {
    Weights w;
    w.defaults = {32, 4};
    projection(w, "layer.linear_attn.in_proj_qkv", width, gdn::channels, seed + 1);
    projection(w, "layer.linear_attn.in_proj_z", width, delta_width, seed + 2);
    projection(w, "layer.linear_attn.in_proj_a", width, gdn::value_heads, seed + 3);
    projection(w, "layer.linear_attn.in_proj_b", width, gdn::value_heads, seed + 4);
    projection(w, "layer.linear_attn.out_proj", delta_width, width, seed + 5);
    auto cw = mx::astype(
        mx::random::normal({gdn::channels, gdn::conv_width, 1}, mx::float32, 0.0f, 0.15f, mx::random::key(seed + 6)),
        mx::bfloat16);
    auto a_log = mx::random::normal({gdn::value_heads}, mx::float32, 0.0f, 0.5f, mx::random::key(seed + 7));
    auto dt_bias = mx::astype(
        mx::random::normal({gdn::value_heads}, mx::float32, 0.0f, 1.0f, mx::random::key(seed + 8)),
        fp32_dt_bias ? mx::float32 : mx::bfloat16);
    auto norm_w = mx::astype(
        mx::random::normal({gdn::dim}, mx::float32, 1.0f, 0.25f, mx::random::key(seed + 9)),
        fp32_norm ? mx::float32 : mx::bfloat16);
    mx::eval(cw, a_log, dt_bias, norm_w);
    w.tensors.emplace("layer.linear_attn.conv1d.weight", cw);
    w.tensors.emplace("layer.linear_attn.A_log", a_log);
    w.tensors.emplace("layer.linear_attn.dt_bias", dt_bias);
    w.tensors.emplace("layer.linear_attn.norm.weight", norm_w);
    return w;
}

void test_gpu_gdn_cohort_and_gguf_fp32(const attention_detail::RotaryEmbedding& rotary) {
    // 1. Prewarm zero-leak verification through production prewarm_full_gate_lanes().
    {
        const uint64_t g0 = full_gate_lanes_kernel_calls;
        const uint64_t l0 = gdn_out_norm::lanes_calls.load(std::memory_order_relaxed);
        prewarm_full_gate_lanes();
        require(full_gate_lanes_kernel_calls == g0, "prewarm_full_gate_lanes leaked full_gate counter");
        require(gdn_out_norm::lanes_calls.load(std::memory_order_relaxed) == l0,
                "prewarm_full_gate_lanes leaked gdn_out_norm::lanes_calls");
    }

    // 2. Production prefill_attention(linear=true) & batch_attention(linear=true) with GGUF FP32 dt_bias + norm.
    Weights gw = make_gpu_gdn_weights(5100u, /*fp32_dt_bias=*/true, /*fp32_norm=*/true);

    // (a) prefill_attention heterogeneous W=4 {1, 63, 128, 257}, W=3, W=2: 0-ULP + hoisted decay_beta + run_lanes
    const std::vector<std::vector<int>> shapes = {
        {1, 63, 128, 257},
        {5, 19, 64},
        {17, 65},
    };
    for (size_t s = 0; s < shapes.size(); ++s) {
        const auto& lens = shapes[s];
        const int W = static_cast<int>(lens.size());
        int total_rows = 0;
        for (int r : lens) total_rows += r;
        auto x = mx::astype(
            mx::random::normal({total_rows, width}, mx::float32, 0.0f, 0.5f, mx::random::key(5200u + static_cast<uint32_t>(s))),
            mx::bfloat16);
        std::vector<Array> pos_lanes;
        for (int i = 0; i < W; ++i) {
            auto p = mx::repeat(mx::reshape(mx::arange(0, lens[i], mx::int32), {lens[i], 1}), 3, 1);
            mx::eval(p);
            pos_lanes.push_back(std::move(p));
        }
        mx::eval(x);

        std::vector<Cache> c_ref(static_cast<size_t>(W)), c_got(static_cast<size_t>(W));
        std::vector<PrefillAttentionLane> l_ref, l_got;
        for (int i = 0; i < W; ++i) {
            l_ref.push_back({&c_ref[i], pos_lanes[i]});
            l_got.push_back({&c_got[i], pos_lanes[i]});
        }
        auto ref = [&] {
            EnvGuard off("VESPERFORGE_GDN_OUT_NORM_LANES", "0");
            const uint64_t l0 = gdn_out_norm::lanes_calls.load(std::memory_order_relaxed);
            auto out = prefill_attention(gw, "layer", true, x, l_ref, rotary);
            mx::eval(out);
            require(gdn_out_norm::lanes_calls.load(std::memory_order_relaxed) == l0,
                    "prefill_attention ENV=0 must not hit gdn_out_norm::run_lanes");
            return out;
        }();
        auto got = [&] {
            EnvGuard on("VESPERFORGE_GDN_OUT_NORM_LANES", nullptr);
            const uint64_t l0 = gdn_out_norm::lanes_calls.load(std::memory_order_relaxed);
            const uint64_t db0 = attention_detail::gdn_decay_beta_calls.load(std::memory_order_relaxed);
            auto out = prefill_attention(gw, "layer", true, x, l_got, rotary);
            mx::eval(out);
            require(gdn_out_norm::lanes_calls.load(std::memory_order_relaxed) == l0 + 1,
                    "prefill_attention(linear=true) must call gdn_out_norm::run_lanes once");
            require(attention_detail::gdn_decay_beta_calls.load(std::memory_order_relaxed) == db0 + 1,
                    "prefill_attention(linear=true) must hoist gdn_decay_beta_fused to 1 call");
            return out;
        }();
        require(bit_equal(got, ref), "prefill_attention(linear=true) GGUF FP32 must be 0-ULP");
        for (int i = 0; i < W; ++i) {
            require(bit_equal(*c_got[i].delta.conv_tail, *c_ref[i].delta.conv_tail),
                    "prefill_attention(linear=true) conv_tail 0-ULP");
            require(bit_equal(mx::view(*c_got[i].delta.recurrent, mx::uint16),
                              mx::view(*c_ref[i].delta.recurrent, mx::uint16)),
                    "prefill_attention(linear=true) recurrent 0-ULP");
        }
    }

    // (b) Cross-lane qNaN / +-Inf / -0.0 / subnormal isolation in prefill_attention(linear=true)
    {
        constexpr std::array<int, 4> lens{3, 7, 4, 5};
        constexpr int total_rows = 19;
        std::vector<uint16_t> x_raw(static_cast<size_t>(total_rows * width), 0x3d00u);
        for (int r = lens[0]; r < lens[0] + lens[1]; ++r) {
            for (int c = 0; c < width; ++c) {
                static constexpr uint16_t kP[5] = {0x7fc0u, 0x7f80u, 0xff80u, 0x8000u, 0x0001u};
                x_raw[static_cast<size_t>(r * width + c)] = kP[c % 5];
            }
        }
        auto x = mx::view(Array(x_raw.data(), {total_rows, width}, mx::uint16), mx::bfloat16);
        std::vector<Array> pos_lanes;
        for (int i = 0; i < 4; ++i) {
            auto p = mx::repeat(mx::reshape(mx::arange(0, lens[i], mx::int32), {lens[i], 1}), 3, 1);
            mx::eval(p);
            pos_lanes.push_back(std::move(p));
        }
        mx::eval(x);
        std::array<Cache, 4> c_ref, c_got;
        std::vector<PrefillAttentionLane> l_ref, l_got;
        for (int i = 0; i < 4; ++i) {
            l_ref.push_back({&c_ref[i], pos_lanes[i]});
            l_got.push_back({&c_got[i], pos_lanes[i]});
        }
        auto ref = [&] {
            EnvGuard off("VESPERFORGE_GDN_OUT_NORM_LANES", "0");
            auto out = prefill_attention(gw, "layer", true, x, l_ref, rotary);
            mx::eval(out);
            return out;
        }();
        auto got = [&] {
            EnvGuard on("VESPERFORGE_GDN_OUT_NORM_LANES", nullptr);
            auto out = prefill_attention(gw, "layer", true, x, l_got, rotary);
            mx::eval(out);
            return out;
        }();
        int off = 0;
        for (int i = 0; i < 4; ++i) {
            if (i != 1) {
                auto g_lane = mx::slice(got, {off, 0}, {off + lens[i], width});
                auto r_lane = mx::slice(ref, {off, 0}, {off + lens[i], width});
                require(bit_equal(g_lane, r_lane), "prefill_attention(linear=true) clean lane 0-ULP under Lane 1 poison");
                auto has_nan = mx::any(mx::isnan(g_lane));
                mx::eval(has_nan);
                require(!has_nan.item<bool>(), "prefill_attention(linear=true) clean lane must be NaN-free");
                require(bit_equal(*c_got[i].delta.conv_tail, *c_ref[i].delta.conv_tail),
                        "prefill_attention(linear=true) clean lane conv_tail 0-ULP");
                require(bit_equal(mx::view(*c_got[i].delta.recurrent, mx::uint16),
                                  mx::view(*c_ref[i].delta.recurrent, mx::uint16)),
                        "prefill_attention(linear=true) clean lane recurrent 0-ULP");
            }
            off += lens[i];
        }
    }

    // (c) batch_attention(linear=true) with GGUF FP32 dt_bias + norm: hits gdn_multistep::calls + 0-ULP vs serial
    for (int W : {2, 3, 4}) {
        auto x = mx::astype(
            mx::random::normal({W, width}, mx::float32, 0.0f, 0.5f, mx::random::key(5300u + static_cast<uint32_t>(W))),
            mx::bfloat16);
        auto base_tail = mx::astype(
            mx::random::normal({gdn::tail, gdn::channels}, mx::float32, 0.0f, 0.4f, mx::random::key(5310u + static_cast<uint32_t>(W))),
            mx::bfloat16);
        auto base_rec = mx::random::normal(gdn::recurrent_shape(gdn::value_heads), mx::float32, 0.0f, 0.1f,
                                           mx::random::key(5320u + static_cast<uint32_t>(W)));
        mx::eval(x, base_tail, base_rec);

        std::vector<Cache> c_ref(static_cast<size_t>(W)), c_got(static_cast<size_t>(W));
        std::vector<AttentionLane> l_ref(static_cast<size_t>(W)), l_got(static_cast<size_t>(W));
        for (int i = 0; i < W; ++i) {
            c_ref[i].delta.conv_tail = base_tail; c_ref[i].delta.recurrent = base_rec;
            c_got[i].delta.conv_tail = base_tail; c_got[i].delta.recurrent = base_rec;
            l_ref[i] = {&c_ref[i], 10 + i};
            l_got[i] = {&c_got[i], 10 + i};
        }
        auto ref = [&] {
            EnvGuard off("VESPERFORGE_GDN_MULTISTEP", "0");
            const uint64_t m0 = gdn_multistep::calls;
            const uint64_t d0 = gdn::decode_calls;
            auto out = batch_attention(gw, "layer", true, x, l_ref, rotary, true);
            mx::eval(out);
            require(gdn_multistep::calls == m0, "VESPERFORGE_GDN_MULTISTEP=0 must not hit gdn_multistep");
            require(gdn::decode_calls == d0 + static_cast<uint64_t>(W),
                    "GGUF FP32 serial batch_attention must hit gdn::decode per lane");
            return out;
        }();
        auto got = [&] {
            EnvGuard on("VESPERFORGE_GDN_MULTISTEP", nullptr);
            const uint64_t m0 = gdn_multistep::calls;
            auto out = batch_attention(gw, "layer", true, x, l_got, rotary, true);
            mx::eval(out);
            require(gdn_multistep::calls == m0 + 1,
                    "GGUF FP32 batch_attention(linear=true) must hit gdn_multistep once");
            return out;
        }();
        require(bit_equal(got, ref), "GGUF FP32 batch_attention(linear=true) must match serial gdn::decode 0-ULP");
        for (int i = 0; i < W; ++i) {
            require(bit_equal(*c_got[i].delta.conv_tail, *c_ref[i].delta.conv_tail),
                    "GGUF FP32 batch_attention conv_tail 0-ULP");
            require(bit_equal(mx::view(*c_got[i].delta.recurrent, mx::uint16),
                              mx::view(*c_ref[i].delta.recurrent, mx::uint16)),
                    "GGUF FP32 batch_attention recurrent 0-ULP");
        }
    }

    // (d) 4x1024 Cohort GDN prefill_attention(linear=true) peak memory hard assertion: peak_on + 44 MiB <= peak_off
    {
        constexpr int W = 4;
        constexpr int R = 1024;
        constexpr int total_rows = W * R;
        auto x = mx::astype(
            mx::random::normal({total_rows, width}, mx::float32, 0.0f, 0.5f, mx::random::key(5400u)),
            mx::bfloat16);
        std::vector<Array> pos_lanes;
        for (int i = 0; i < W; ++i) {
            auto p = mx::repeat(mx::reshape(mx::arange(0, R, mx::int32), {R, 1}), 3, 1);
            mx::eval(p);
            pos_lanes.push_back(std::move(p));
        }
        mx::eval(x);
        mx::synchronize();

        auto run_once = [&](const char* env_val) {
            EnvGuard g("VESPERFORGE_GDN_OUT_NORM_LANES", env_val);
            std::array<Cache, W> caches;
            std::vector<PrefillAttentionLane> lv;
            for (int i = 0; i < W; ++i) lv.push_back({&caches[i], pos_lanes[i]});
            auto out = prefill_attention(gw, "layer", true, x, lv, rotary);
            mx::eval(out);
            mx::synchronize();
        };

        run_once("0");
        run_once("1");

        mx::clear_cache(); mx::synchronize(); mx::reset_peak_memory();
        run_once("0");
        const size_t peak_off = mx::get_peak_memory();

        mx::clear_cache(); mx::synchronize(); mx::reset_peak_memory();
        run_once("1");
        const size_t peak_on = mx::get_peak_memory();

        std::printf("  [PASS] 4x1024 Cohort GDN prefill peak memory: off=%.2f MiB, on=%.2f MiB (delta=%+.2f MiB)\n",
                    peak_off / (1024.0 * 1024.0), peak_on / (1024.0 * 1024.0),
                    (static_cast<double>(peak_on) - static_cast<double>(peak_off)) / (1024.0 * 1024.0));
        require(peak_on + 44u * 1024u * 1024u <= peak_off,
                "4x1024 Cohort GDN prefill peak_on + 44 MiB must be <= peak_off");
    }
    std::cout << "  [PASS] GGUF FP32 GDN decode/multistep, Cohort GDN prefill_attention, qNaN isolation, and peak checks\n";
}

// Check 5: Real GPU SDPA BLHD zero-copy bypass (L == 1 || L > 8), sdpa_vector BHLD safety
// (L in {2, 3, 4, 8}), non-fused Matmul-SDPA fallback (L <= 17), and full_state W=1 parity.
void test_gpu_real_sdpa_blhd_zero_copy_and_fallback(const Weights& w,
                                                    const attention_detail::RotaryEmbedding& rotary) {
    // (a) Lazy real GPU SDPA across L in {1, 2, 3, 4, 8, 9, 16, 17, 64}
    for (int L : {1, 2, 3, 4, 8, 9, 16, 17, 64}) {
        const int K = std::max(L, 16);
        auto q = mx::astype(mx::random::normal({1, query_heads, L, head_dim}, mx::float32, 0.f, 0.5f,
                                               mx::random::key(6100u + static_cast<uint32_t>(L))),
                            mx::bfloat16);
        auto k = mx::astype(mx::random::normal({1, kv_heads, K, head_dim}, mx::float32, 0.f, 0.5f,
                                               mx::random::key(6200u + static_cast<uint32_t>(L))),
                            mx::bfloat16);
        auto v = mx::astype(mx::random::normal({1, kv_heads, K, head_dim}, mx::float32, 0.f, 0.5f,
                                               mx::random::key(6300u + static_cast<uint32_t>(L))),
                            mx::bfloat16);
        auto qg = mx::astype(mx::random::normal({L, 2 * query_width}, mx::float32, 0.f, 1.5f,
                                                mx::random::key(6400u + static_cast<uint32_t>(L))),
                             mx::bfloat16);
        mx::eval(q, k, v, qg);

        const bool short_fused_available = L <= 32 / (query_heads / kv_heads) || K >= 128;
        const bool force_fused = L > 1 && (L > 8 || short_fused_available);
        auto sdpa_ref = mx::fast::scaled_dot_product_attention(
            q, k, v, 1.0f / 16.0f, -1, L == 1 ? "" : "causal", {}, {}, force_fused);
        auto ref = full_gate_stock(mx::squeeze(sdpa_ref, 0), qg);
        mx::eval(ref);

        auto sdpa_lazy = mx::fast::scaled_dot_product_attention(
            q, k, v, 1.0f / 16.0f, -1, L == 1 ? "" : "causal", {}, {}, force_fused);
        auto blhd_lazy = sdpa_to_blhd(sdpa_lazy, L);
        const bool bypassed = is_known_full_gate_row_contiguous(blhd_lazy);
        if (L == 1 || L > 8) {
            require(bypassed, "lazy GPU SDPA BLHD view must bypass contiguous for L == 1 || L > 8");
        } else {
            require(!bypassed, "lazy GPU SDPA view must NOT bypass contiguous for L in [2, 8]");
        }
        const uint64_t c0 = full_gate_kernel_calls;
        auto got = full_gate_output(blhd_lazy, qg, /*head_major=*/false);
        mx::eval(got);
        require(full_gate_kernel_calls == c0 + 1, "real SDPA BLHD must dispatch full_gate_kernel");
        require(bit_equal(got, ref), "lazy real GPU SDPA BLHD full_gate_output must be 0-ULP");

        // Also test 2-lane full_gate_output_lanes with lazy SDPA views.
        auto sdpa_lazy2 = mx::fast::scaled_dot_product_attention(
            q, k, v, 1.0f / 16.0f, -1, L == 1 ? "" : "causal", {}, {}, force_fused);
        auto qg2 = mx::concatenate({qg, qg}, 0);
        mx::eval(qg2);
        std::vector<Array> lanes_lazy{sdpa_to_blhd(sdpa_lazy, L), sdpa_to_blhd(sdpa_lazy2, L)};
        auto ref2 = mx::concatenate({ref, ref}, 0);
        mx::eval(ref2);
        const uint64_t l0 = full_gate_lanes_kernel_calls;
        auto got2 = full_gate_output_lanes(lanes_lazy, qg2, /*head_major=*/false);
        mx::eval(got2);
        require(full_gate_lanes_kernel_calls == l0 + 1, "real SDPA BLHD lanes must dispatch full_gate_lanes");
        require(bit_equal(got2, ref2), "lazy real GPU SDPA BLHD full_gate_output_lanes must be 0-ULP");
    }

    // (b) Non-fused Matmul-SDPA fallback (L <= 17, force_fused = false) must NOT bypass contiguous and must be 0-ULP.
    for (int L : {5, 8, 17}) {
        const int K = L;
        auto q = mx::astype(mx::random::normal({1, query_heads, L, head_dim}, mx::float32, 0.f, 0.5f,
                                               mx::random::key(6500u + static_cast<uint32_t>(L))),
                            mx::bfloat16);
        auto k = mx::astype(mx::random::normal({1, kv_heads, K, head_dim}, mx::float32, 0.f, 0.5f,
                                               mx::random::key(6600u + static_cast<uint32_t>(L))),
                            mx::bfloat16);
        auto v = mx::astype(mx::random::normal({1, kv_heads, K, head_dim}, mx::float32, 0.f, 0.5f,
                                               mx::random::key(6700u + static_cast<uint32_t>(L))),
                            mx::bfloat16);
        auto qg = mx::astype(mx::random::normal({L, 2 * query_width}, mx::float32, 0.f, 1.5f,
                                                mx::random::key(6800u + static_cast<uint32_t>(L))),
                             mx::bfloat16);
        mx::eval(q, k, v, qg);

        auto sdpa_mm = mx::fast::scaled_dot_product_attention(
            q, k, v, 1.0f / 16.0f, -1, "causal", {}, {}, /*force_fused=*/false);
        auto blhd_mm = sdpa_to_blhd(sdpa_mm, L);
        if (sdpa_mm.has_primitive() &&
            std::string_view(sdpa_mm.primitive().name()) != "ScaledDotProductAttention") {
            require(!is_known_full_gate_row_contiguous(blhd_mm),
                    "non-fused Matmul-SDPA fallback must not bypass contiguous");
        }
        auto ref = full_gate_stock(mx::squeeze(sdpa_mm, 0), qg);
        auto got = full_gate_output(blhd_mm, qg, /*head_major=*/false);
        mx::eval(ref, got);
        require(bit_equal(got, ref), "non-fused Matmul-SDPA fallback must be 0-ULP");
    }

    // (c) Production W=1 full_state across L in {1, 2, 3, 4, 9, 17, 64} vs ENV=0 stock.
    for (int L : {1, 2, 3, 4, 9, 17, 64}) {
        auto x = mx::astype(mx::random::normal({L, width}, mx::float32, 0.f, 0.5f,
                                               mx::random::key(6900u + static_cast<uint32_t>(L))),
                            mx::bfloat16);
        auto pos = mx::repeat(mx::reshape(mx::arange(0, L, mx::int32), {L, 1}), 3, 1);
        mx::eval(x, pos);
        Cache c_ref, c_got;
        auto ref = [&] {
            EnvGuard off("VESPERFORGE_QWEN_FULL_GATE_KERNEL", "0");
            const uint64_t g0 = full_gate_kernel_calls;
            auto out = attention_block(w, "layer", false, x, pos, c_ref, rotary);
            mx::eval(out);
            require(full_gate_kernel_calls == g0, "W=1 full_state ENV=0 must not dispatch full_gate");
            return out;
        }();
        auto got = [&] {
            EnvGuard on("VESPERFORGE_QWEN_FULL_GATE_KERNEL", nullptr);
            const uint64_t g0 = full_gate_kernel_calls;
            auto out = attention_block(w, "layer", false, x, pos, c_got, rotary);
            mx::eval(out);
            require(full_gate_kernel_calls == g0 + 1, "W=1 full_state must dispatch full_gate once");
            return out;
        }();
        require(bit_equal(got, ref), "W=1 full_state BLHD zero-copy must be 0-ULP");
    }
    std::cout << "  [PASS] real GPU SDPA BLHD zero-copy (L==1||L>8), sdpa_vector BHLD safety (L=2..8), Matmul fallback (L<=17), and W=1 full_state parity\n";
}

} // namespace

int main() {
    {
        DeviceGuard cpu(mx::Device::cpu);
        mx::random::seed(186);
        Weights w;
        w.defaults = {32, 4};
        for (const auto& [name, input, output] : std::array<std::tuple<const char*, int, int>, 9>{{
            {"self_attn.q_proj", width, 2 * query_width},
            {"self_attn.k_proj", width, kv_heads * head_dim},
            {"self_attn.v_proj", width, kv_heads * head_dim},
            {"self_attn.o_proj", query_width, width},
            {"linear_attn.in_proj_qkv", width, gdn::channels},
            {"linear_attn.in_proj_z", width, delta_width},
            {"linear_attn.in_proj_a", width, gdn::value_heads},
            {"linear_attn.in_proj_b", width, gdn::value_heads},
            {"linear_attn.out_proj", delta_width, width},
        }}) {
            projection(w, std::string("layer.") + name, input, output);
        }
        w.tensors.emplace("layer.self_attn.q_norm.weight", mx::ones({head_dim}, mx::bfloat16));
        w.tensors.emplace("layer.self_attn.k_norm.weight", mx::ones({head_dim}, mx::bfloat16));
        w.tensors.emplace("layer.linear_attn.conv1d.weight",
            mx::random::uniform(-0.12f, 0.12f, {gdn::channels, gdn::conv_width, 1}, mx::bfloat16));
        w.tensors.emplace("layer.linear_attn.A_log", mx::zeros({gdn::value_heads}));
        w.tensors.emplace("layer.linear_attn.dt_bias", mx::ones({gdn::value_heads}, mx::bfloat16));
        w.tensors.emplace("layer.linear_attn.norm.weight", mx::ones({gdn::dim}, mx::bfloat16));

        auto input = mx::random::uniform(-0.35f, 0.35f, {lanes, width}, mx::bfloat16);
        check_cpu(w, input, false);
        check_cpu(w, input, true);
        assert((shared_attention_layers == std::array<uint64_t, 2>{1, 1}));
        std::cout << "Four-lane DenseQwen attention and all cache roots matched serial BF16 on CPU\n";
    }

    if (mx::is_available(mx::Device::gpu)) {
        DeviceGuard gpu(mx::Device::gpu);
        const attention_detail::RotaryEmbedding rotary(false);
        Weights gw = make_gpu_full_weights(900u);
        require(full_gate_lanes_available(), "full_gate_lanes_available() must be true on Metal GPU");
        test_gpu_4b_slice_alignment();
        test_gpu_special_value_isolation(gw, rotary);
        test_gpu_dual_entries_and_prewarm(gw, rotary);
        test_gpu_peak_memory(gw, rotary);
        test_gpu_gdn_cohort_and_gguf_fp32(rotary);
        test_gpu_real_sdpa_blhd_zero_copy_and_fallback(gw, rotary);
        std::cout << "All GPU batched full-attention and GDN mechanical checks passed\n";
    }
    return 0;
}
