#include "moss.hpp"
#include "attention.hpp"
#include "metal_kernel.hpp"
#include "pinned_fd_reader.hpp"
#include "row_contiguous.hpp"
#include "stream_sync.hpp"

#include <mlx/primitives.h>

#include <fcntl.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace vf::moss {
namespace {

constexpr int num_layers = 32;
constexpr int key_heads = 16;
constexpr int value_heads = 32;
constexpr int head_dim = 128;
constexpr int key_width = key_heads * head_dim;
constexpr int value_width = value_heads * head_dim;
constexpr int conv_width = 2 * key_width + value_width;
constexpr std::string_view kTextRoot = "model.language_model.";
constexpr std::string_view kLayersPrefix = "model.language_model.layers.";
constexpr std::string_view kEmbedPrefix = "model.language_model.embed_tokens.";
constexpr std::string_view kEmbedScalesKey = "model.language_model.embed_tokens.scales";
constexpr std::string_view kEmbedBiasesKey = "model.language_model.embed_tokens.biases";
constexpr std::string_view kEmbedKey = "model.language_model.embed_tokens.weight";

std::atomic<uint64_t> g_moss_text_embed_disk_hits{0};
std::atomic<uint64_t> g_moss_deltanet_rms_norm_silu_hits{0};
std::atomic<uint64_t> g_moss_deltanet_conv1d_qkv_prep_hits{0};
std::atomic<uint64_t> g_moss_deltanet_decay_beta_hits{0};

// Set VESPERFORGE_MOSS_TEXT_FUSED=0 to disable the fused MOSS DeltaNet
// RMSNorm and SiLU gate Metal kernel for A/B runs.
bool moss_text_fused_enabled() {
    const char* value = std::getenv("VESPERFORGE_MOSS_TEXT_FUSED");
    return !(value && value[0] == '0' && value[1] == '\0');
}

// Set VESPERFORGE_MOSS_DELTANET_FUSED=0 to disable the fused MOSS DeltaNet
// conv1d+unit_keys, decay+beta kernels, and 8-layer async_eval pipeline for A/B runs.
bool moss_deltanet_fused_enabled() {
    const char* value = std::getenv("VESPERFORGE_MOSS_DELTANET_FUSED");
    return !(value && value[0] == '0' && value[1] == '\0');
}

inline constexpr auto kMossDeltanetRmsNormSiluHeader = R"metal(
template <typename U>
METAL_FUNC U vf_moss_sigmoid(U x) {
    const U tail = U(1) / (U(1) + U(metal::precise::exp(metal::fabs(x))));
    return x < U(0) ? tail : (U(1) - tail);
}
template <>
METAL_FUNC half vf_moss_sigmoid<half>(half x) {
    const float xf = float(x);
    const float tail = 1.0f / (1.0f + metal::precise::exp(metal::fabs(xf)));
    return half(xf < 0.0f ? tail : (1.0f - tail));
}
METAL_FUNC float vf_moss_logaddexp_zero(float x) {
    if (metal::isnan(x)) {
        return x;
    }
    const float maxval = metal::max(x, 0.0f);
    const float minval = metal::min(x, 0.0f);
    if (minval == -metal::numeric_limits<float>::infinity() ||
        maxval == metal::numeric_limits<float>::infinity()) {
        return maxval;
    }
    const float ex = metal::precise::exp(minval - maxval);
    const float xp1 = 1.0f + ex;
    float l1p = ex;
    if (xp1 == metal::numeric_limits<float>::max()) {
        l1p = metal::numeric_limits<float>::max();
    } else if (xp1 != 1.0f) {
        l1p = ex * (metal::precise::log(xp1) / (xp1 - 1.0f));
    }
    return maxval + l1p;
}
)metal";

inline constexpr auto kMossDeltanetConv1dQkvPrepSrc = R"metal(
    #pragma clang fp contract(off)
    const size_t group = size_t(threadgroup_position_in_grid.x);
    const size_t row = size_t(thread_position_in_grid.y);
    if (row >= size_t(rows)) {
        return;
    }
    const uint lane = thread_index_in_simdgroup;
    const size_t ch4 = group * 32u + size_t(lane);
    const size_t ch_base = ch4 * 4u;

    const device packed_vec<T, 4>* qkv4 = (const device packed_vec<T, 4>*)qkv;
    const device packed_vec<T, 4>* w4 = (const device packed_vec<T, 4>*)conv_w;

    const vec<T, 4> w0 = vec<T, 4>(w4[ch_base + 0u]);
    const vec<T, 4> w1 = vec<T, 4>(w4[ch_base + 1u]);
    const vec<T, 4> w2 = vec<T, 4>(w4[ch_base + 2u]);
    const vec<T, 4> w3 = vec<T, 4>(w4[ch_base + 3u]);

    float4 acc = float4(0.0f);
    #pragma clang loop unroll(full)
    for (int tap = 0; tap < 4; ++tap) {
        const int src_r = int(row) + tap - 3;
        const vec<T, 4> xv = (src_r < 0)
            ? vec<T, 4>(T(0))
            : vec<T, 4>(qkv4[size_t(src_r) * 2048u + ch4]);
        const float4 xf = float4(xv);
        const float4 wf = float4(float(w0[tap]), float(w1[tap]), float(w2[tap]), float(w3[tap]));
        acc += xf * wf;
    }

    vec<T, 4> act_v;
    float sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        const T conv = T(acc[i]);
        const T sig = vf_moss_sigmoid<T>(conv);
        const T act = conv * sig;
        act_v[i] = act;
        if (group < 32u) {
            const float fv = float(act);
            sq += fv * fv;
        }
    }

    if (group < 16u) {
        const float total_sq = simd_sum(sq);
        const float root = metal::precise::sqrt(total_sq);
        const float denom = metal::isnan(root) ? root : metal::max(root, 1e-12f);
        const float q_div = 11.313708498984761f; // sqrt(128.0f)
        const size_t out_base = (row * 16u + group) * 128u + size_t(lane) * 4u;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            const T unit_val = T(float(act_v[i]) / denom);
            q_out[out_base + size_t(i)] = float(unit_val) / q_div;
        }
    } else if (group < 32u) {
        const float total_sq = simd_sum(sq);
        const float root = metal::precise::sqrt(total_sq);
        const float denom = metal::isnan(root) ? root : metal::max(root, 1e-12f);
        const size_t k_head = group - 16u;
        const size_t out_base = (row * 16u + k_head) * 128u + size_t(lane) * 4u;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            const T unit_val = T(float(act_v[i]) / denom);
            k_out[out_base + size_t(i)] = float(unit_val);
        }
    } else {
        const size_t v_head = group - 32u;
        const size_t out_base4 = (row * 32u + v_head) * 32u + size_t(lane);
        device packed_vec<T, 4>* v4 = (device packed_vec<T, 4>*)v_out;
        v4[out_base4] = packed_vec<T, 4>(act_v);
    }
)metal";

inline constexpr auto kMossSwigluSrc = R"metal(
    #pragma clang fp contract(off)
    const size_t idx4 = size_t(thread_position_in_grid.x);
    if (idx4 >= size_t(n4)) {
        return;
    }
    const device packed_vec<T, 4>* g4 = (const device packed_vec<T, 4>*)gate;
    const device packed_vec<T, 4>* u4 = (const device packed_vec<T, 4>*)up;
    device packed_vec<T, 4>* o4 = (device packed_vec<T, 4>*)out;
    const vec<T, 4> gv = vec<T, 4>(g4[idx4]);
    const vec<T, 4> uv = vec<T, 4>(u4[idx4]);
    vec<T, 4> rv;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        const T g = gv[i];
        const T sg = g * vf_moss_sigmoid<T>(g);
        rv[i] = sg * uv[i];
    }
    o4[idx4] = packed_vec<T, 4>(rv);
)metal";

inline constexpr auto kMossDeltanetDecayBetaSrc = R"metal(
    #pragma clang fp contract(off)
    const size_t head = size_t(thread_position_in_grid.x);
    const size_t row = size_t(thread_position_in_grid.y);
    if (row >= size_t(rows) || head >= 32u) {
        return;
    }
    const size_t idx = row * 32u + head;
    const float step = float(a_in[idx]) + float(dt_bias[head]);
    const float rate = metal::precise::exp(float(a_log[head]));
    const float log_decay = (-rate) * vf_moss_logaddexp_zero(step);
    decay_out[idx] = metal::precise::exp(log_decay);
    beta_out[idx] = vf_moss_sigmoid<T>(b_in[idx]);
)metal";

inline constexpr auto kMossDeltanetRmsNormSiluSrc = R"metal(
    #pragma clang fp contract(off)
    const size_t head = size_t(threadgroup_position_in_grid.x);
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const uint lane = thread_index_in_simdgroup;
    const size_t d4 = size_t(dim) >> 2;
    const size_t base4 = (row * size_t(heads) + head) * d4;
    const device packed_vec<T, 4>* x4 = (const device packed_vec<T, 4>*)x + base4;
    const device packed_vec<T, 4>* z4 = (const device packed_vec<T, 4>*)z + base4;
    const device packed_vec<T, 4>* nw4 = (const device packed_vec<T, 4>*)norm_w;
    device packed_vec<T, 4>* o4 = (device packed_vec<T, 4>*)out + base4;

    float4 xv = float4(0.0f);
    float sq = 0.0f;
    if (size_t(lane) < d4) {
        xv = float4(vec<T, 4>(x4[lane]));
        sq = metal::fma(xv.x, xv.x, sq);
        sq = metal::fma(xv.y, xv.y, sq);
        sq = metal::fma(xv.z, xv.z, sq);
        sq = metal::fma(xv.w, xv.w, sq);
    }
    const float inv_rms = metal::precise::rsqrt(simd_sum(sq) / float(dim) + eps);
    if (size_t(lane) < d4) {
        const vec<T, 4> nw = vec<T, 4>(nw4[lane]);
        const vec<T, 4> normed = nw * vec<T, 4>(xv * inv_rms);
        const vec<T, 4> zv = vec<T, 4>(z4[lane]);
        vec<T, 4> res;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            const T sig = vf_moss_sigmoid<T>(zv[i]);
            const T sz = zv[i] * sig;
            res[i] = normed[i] * sz;
        }
        o4[lane] = packed_vec<T, 4>(res);
    }
)metal";

Array centered_norm(const Weights& w, const Array& x, const std::string& name) {
    return attention_detail::centered_norm(x, w.get(name + ".weight"));
}

Array unit_keys(const Array& x, mx::StreamOrDevice s = {}) {
    const auto f = mx::astype(x, mx::float32, s);
    const auto norm = mx::maximum(mx::sqrt(mx::sum(mx::square(f, s), -1, true, s), s),
                                  Array(1e-12f), s);
    return mx::astype(mx::astype(mx::divide(f, norm, s), x.dtype(), s), mx::float32, s);
}

DeltanetQkvPrep deltanet_conv1d_qkv_prep_stock(const Array& qkv, const Array& conv_w,
                                               mx::StreamOrDevice s = {}) {
    const int rows = qkv.shape(0);
    if (rows == 0) {
        return {mx::zeros({1, 0, key_heads, head_dim}, mx::float32, s),
                mx::zeros({1, 0, key_heads, head_dim}, mx::float32, s),
                mx::zeros({1, 0, value_heads, head_dim}, qkv.dtype(), s)};
    }
    auto input = mx::concatenate({mx::zeros({3, conv_width}, qkv.dtype(), s), qkv}, 0, s);
    auto filter = mx::transpose(conv_w, {0, 2, 1}, s);
    const auto conv = mx::squeeze(
        mx::conv1d(mx::expand_dims(input, 0, s), filter, 1, 0, 1, conv_width, s), 0, s);
    const auto projected = mx::multiply(conv, mx::sigmoid(conv, s), s);
    const auto qshape = mx::Shape{1, rows, key_heads, head_dim};
    const auto q = mx::divide(
        unit_keys(mx::reshape(mx::slice(projected, {0, 0}, {rows, key_width}, s), qshape, s), s),
        Array(std::sqrt(static_cast<float>(head_dim)), mx::float32), s);
    const auto k = unit_keys(
        mx::reshape(mx::slice(projected, {0, key_width}, {rows, 2 * key_width}, s), qshape, s), s);
    const auto v = mx::reshape(
        mx::slice(projected, {0, 2 * key_width}, {rows, conv_width}, s),
        {1, rows, value_heads, head_dim}, s);
    return {q, k, v};
}

DeltanetQkvPrep deltanet_conv1d_qkv_prep_metal(const Array& qkv, const Array& conv_w,
                                               mx::StreamOrDevice s = {}) {
    const int rows = qkv.shape(0);
    const int rpt = rows >= 4 ? 4 : 1;
    const int grid_rows = ((rows + rpt - 1) / rpt) * rpt;
    static const auto kernel = vf::metal_kernel(
        "vf_moss_deltanet_conv1d_qkv_prep",
        {"qkv", "conv_w", "rows"},
        {"q_out", "k_out", "v_out"},
        kMossDeltanetConv1dQkvPrepSrc,
        kMossDeltanetRmsNormSiluHeader,
        true,
        false);
    auto outs = kernel(
        {mx::contiguous(qkv, false, s), mx::contiguous(conv_w, false, s), Array(rows, mx::int32)},
        {{1, rows, key_heads, head_dim},
         {1, rows, key_heads, head_dim},
         {1, rows, value_heads, head_dim}},
        {mx::float32, mx::float32, qkv.dtype()},
        {32 * (2 * key_heads + value_heads), grid_rows, 1},
        {32, rpt, 1},
        {{"T", qkv.dtype()}},
        std::nullopt,
        false,
        s);
    return {std::move(outs[0]), std::move(outs[1]), std::move(outs[2])};
}

std::pair<Array, Array> deltanet_decay_beta_stock(const Array& a_in, const Array& b_in,
                                                  const Array& a_log, const Array& dt_bias,
                                                  mx::StreamOrDevice s = {}) {
    if (a_in.shape(0) == 0) {
        return {mx::zeros({1, 0, value_heads}, mx::float32, s),
                mx::zeros({1, 0, value_heads}, b_in.dtype(), s)};
    }
    const auto a = mx::astype(a_in, mx::float32, s);
    const auto log_decay = mx::multiply(
        mx::negative(mx::exp(mx::astype(a_log, mx::float32, s), s), s),
        mx::logaddexp(mx::add(a, mx::astype(dt_bias, mx::float32, s), s), Array(0.0f), s),
        s);
    const auto decay = mx::expand_dims(mx::exp(log_decay, s), 0, s);
    const auto beta = mx::expand_dims(mx::sigmoid(b_in, s), 0, s);
    return {decay, beta};
}

std::pair<Array, Array> deltanet_decay_beta_metal(const Array& a_in, const Array& b_in,
                                                  const Array& a_log, const Array& dt_bias,
                                                  mx::StreamOrDevice s = {}) {
    const int rows = a_in.shape(0);
    const int rpt = rows >= 8 ? 8 : 1;
    const int grid_rows = ((rows + rpt - 1) / rpt) * rpt;
    static const auto kernel = vf::metal_kernel(
        "vf_moss_deltanet_decay_beta",
        {"a_in", "b_in", "a_log", "dt_bias", "rows"},
        {"decay_out", "beta_out"},
        kMossDeltanetDecayBetaSrc,
        kMossDeltanetRmsNormSiluHeader,
        true,
        false);
    auto outs = kernel(
        {mx::contiguous(a_in, false, s), mx::contiguous(b_in, false, s),
         mx::contiguous(a_log, false, s), mx::contiguous(dt_bias, false, s),
         Array(rows, mx::int32)},
        {{1, rows, value_heads}, {1, rows, value_heads}},
        {mx::float32, b_in.dtype()},
        {value_heads, grid_rows, 1},
        {value_heads, rpt, 1},
        {{"T", b_in.dtype()}, {"A", a_log.dtype()}, {"B", dt_bias.dtype()}},
        std::nullopt,
        false,
        s);
    return {std::move(outs[0]), std::move(outs[1])};
}

struct MossProbeStreamDrainGuard {
    mx::Stream s;
    ~MossProbeStreamDrainGuard() noexcept {
        try {
            mx::synchronize(s);
        } catch (...) {
        }
    }
};

mx::Stream moss_probe_stream() {
    static thread_local mx::Stream s = vf::new_stream(mx::Device::gpu);
    return s;
}

bool probe_bit_equal(const Array& a, const Array& b, mx::Stream s) {
    const auto ac = mx::contiguous(a, false, s);
    const auto bc = mx::contiguous(b, false, s);
    const mx::Dtype view_dt = a.dtype() == mx::float32 ? mx::uint32 : mx::uint16;
    const auto eq = mx::array_equal(mx::view(ac, view_dt, s), mx::view(bc, view_dt, s), false, s);
    mx::eval(eq);
    return eq.item<bool>();
}

bool moss_deltanet_conv1d_qkv_prep_probe(mx::Dtype dt) {
    try {
        mx::synchronize();
        const auto s = moss_probe_stream();
        const MossProbeStreamDrainGuard drain{s};
        const mx::StreamContext scope(s);
        constexpr int rows = 7;
        const auto qkv = mx::astype(
            mx::random::normal({rows, conv_width}, mx::float32, 0.0f, 1.5f, mx::random::key(9101u), s),
            dt, s);
        const auto cw = mx::astype(
            mx::random::normal({conv_width, 1, 4}, mx::float32, 0.0f, 0.5f, mx::random::key(9102u), s),
            dt, s);
        mx::eval(qkv, cw);
        const auto fused = deltanet_conv1d_qkv_prep_metal(qkv, cw, s);
        const auto stock = deltanet_conv1d_qkv_prep_stock(qkv, cw, s);
        return probe_bit_equal(fused.q, stock.q, s) &&
               probe_bit_equal(fused.k, stock.k, s) &&
               probe_bit_equal(fused.v, stock.v, s);
    } catch (const std::exception&) {
        return false;
    }
}

bool moss_deltanet_conv1d_qkv_prep_qualified(mx::Dtype dt) {
    if (dt == mx::bfloat16) {
        static const bool ok = moss_deltanet_conv1d_qkv_prep_probe(mx::bfloat16);
        return ok;
    }
    if (dt == mx::float16) {
        static const bool ok = moss_deltanet_conv1d_qkv_prep_probe(mx::float16);
        return ok;
    }
    return false;
}

int moss_dtype_slot(mx::Dtype dt) {
    if (dt == mx::bfloat16) return 0;
    if (dt == mx::float16) return 1;
    if (dt == mx::float32) return 2;
    return -1;
}

bool moss_deltanet_decay_beta_probe(mx::Dtype dt, mx::Dtype a_log_dt, mx::Dtype bias_dt) {
    try {
        mx::synchronize();
        const auto s = moss_probe_stream();
        const MossProbeStreamDrainGuard drain{s};
        const mx::StreamContext scope(s);
        constexpr int rows = 13;
        const auto a = mx::astype(
            mx::random::normal({rows, value_heads}, mx::float32, 0.0f, 3.0f, mx::random::key(9201u), s),
            dt, s);
        const auto b = mx::astype(
            mx::random::normal({rows, value_heads}, mx::float32, 0.0f, 4.0f, mx::random::key(9202u), s),
            dt, s);
        const auto a_log = mx::astype(
            mx::random::normal({value_heads}, mx::float32, -2.0f, 0.5f, mx::random::key(9203u), s),
            a_log_dt, s);
        const auto dt_bias = mx::astype(
            mx::random::normal({value_heads}, mx::float32, 0.0f, 1.0f, mx::random::key(9204u), s),
            bias_dt, s);
        mx::eval(a, b, a_log, dt_bias);
        const auto fused = deltanet_decay_beta_metal(a, b, a_log, dt_bias, s);
        const auto stock = deltanet_decay_beta_stock(a, b, a_log, dt_bias, s);
        return probe_bit_equal(fused.first, stock.first, s) &&
               probe_bit_equal(fused.second, stock.second, s);
    } catch (const std::exception&) {
        return false;
    }
}

bool moss_deltanet_decay_beta_qualified(mx::Dtype dt, mx::Dtype a_log_dt, mx::Dtype bias_dt) {
    const int i0 = moss_dtype_slot(dt);
    const int i1 = moss_dtype_slot(a_log_dt);
    const int i2 = moss_dtype_slot(bias_dt);
    if (i0 < 0 || i1 < 0 || i2 < 0) {
        return false;
    }
    const int idx = (i0 * 3 + i1) * 3 + i2;
    static std::mutex mu;
    static std::array<int8_t, 27> cache{}; // 0 = unknown, 1 = ok, -1 = fail
    {
        std::lock_guard lock(mu);
        if (cache[static_cast<size_t>(idx)] != 0) {
            return cache[static_cast<size_t>(idx)] > 0;
        }
    }
    const bool ok = moss_deltanet_decay_beta_probe(dt, a_log_dt, bias_dt);
    std::lock_guard lock(mu);
    cache[static_cast<size_t>(idx)] = ok ? 1 : -1;
    return ok;
}

Array delta(const Weights& w, const Array& x, const std::string& name) {
    const int rows = x.shape(0);
    const auto qkv = linear(w, x, name + ".in_proj_qkv");
    const auto z = linear(w, x, name + ".in_proj_z");
    const auto prep = deltanet_conv1d_qkv_prep(qkv, w.get(name + ".conv1d.weight"));
    const auto a = linear(w, x, name + ".in_proj_a");
    const auto b = linear(w, x, name + ".in_proj_b");
    const auto [decay, beta] = deltanet_decay_beta(
        a, b, w.get(name + ".A_log"), w.get(name + ".dt_bias"));
    const auto scanned = attention_detail::delta_scan<value_heads>(
        prep.q, prep.k, prep.v, decay, beta, std::nullopt);
    const auto out = mx::reshape(mx::astype(scanned[0], x.dtype()), {rows, value_heads, head_dim});
    const auto gated = deltanet_rms_norm_silu_gate(
        out, mx::reshape(z, out.shape()), w.get(name + ".norm.weight"), 1e-6f);
    return linear(w, mx::reshape(gated, {rows, value_width}), name + ".out_proj");
}

Array gated_attention(const Weights& w, const Array& x, const std::string& name,
                      const Array& positions, const attention_detail::RotaryEmbedding& rotary) {
    constexpr int heads = 16, kv_heads = 4, dimension = 256;
    const int rows = x.shape(0);
    const auto qg = mx::reshape(linear(w, x, name + ".q_proj"), {rows, heads, 2 * dimension});
    const auto q = mx::slice(qg, {0, 0, 0}, {rows, heads, dimension});
    const auto gate = mx::slice(qg, {0, 0, dimension}, {rows, heads, 2 * dimension});
    const auto k = mx::reshape(linear(w, x, name + ".k_proj"), {rows, kv_heads, dimension});
    const auto v = mx::reshape(linear(w, x, name + ".v_proj"), k.shape());
    const auto qr = attention_detail::rope(centered_norm(w, q, name + ".q_norm"), positions, rotary);
    const auto kr = attention_detail::rope(centered_norm(w, k, name + ".k_norm"), positions, rotary);
    const auto attended = attention_heads(qr, kr, v, 1.0f / 16.0f, "causal");
    return linear(w, attended * mx::sigmoid(mx::reshape(gate, attended.shape())), name + ".o_proj");
}

Array moss_swiglu(const Array& gate, const Array& up) {
    const bool dtype_ok = gate.dtype() == mx::bfloat16 || gate.dtype() == mx::float16 ||
                          gate.dtype() == mx::float32;
    const size_t n = gate.size();
    const bool shape_ok =
        mx::default_device() == mx::Device::gpu && dtype_ok &&
        up.dtype() == gate.dtype() && gate.shape() == up.shape() &&
        n > 0 && (n % 4u) == 0u &&
        (n / 4u) <= static_cast<size_t>(std::numeric_limits<int32_t>::max()) &&
        is_known_row_contiguous(gate) && is_known_row_contiguous(up);
    if (shape_ok && moss_deltanet_fused_enabled()) {
        const int n4 = static_cast<int>(n / 4u);
        const int tg = 256;
        const int grid = ((n4 + tg - 1) / tg) * tg;
        static const auto kernel = vf::metal_kernel(
            "vf_moss_swiglu",
            {"gate", "up", "n4"},
            {"out"},
            kMossSwigluSrc,
            kMossDeltanetRmsNormSiluHeader,
            true,
            false);
        return kernel(
            {mx::contiguous(gate), mx::contiguous(up), Array(n4, mx::int32)},
            {gate.shape()},
            {gate.dtype()},
            {grid, 1, 1},
            {tg, 1, 1},
            {{"T", gate.dtype()}},
            std::nullopt,
            false,
            {})[0];
    }
    return silu(gate) * up;
}

Array run_layer(const Weights& w, const Array& x, int layer,
                const Array& positions, const attention_detail::RotaryEmbedding& rotary,
                std::optional<Array>* pipeline_prev = nullptr) {
    const auto name = std::string(kLayersPrefix) + std::to_string(layer);
    const auto normed = centered_norm(w, x, name + ".input_layernorm");
    auto h = x + (layer % 4 == 3
        ? gated_attention(w, normed, name + ".self_attn", positions, rotary)
        : delta(w, normed, name + ".linear_attn"));
    if (pipeline_prev) {
        vf::async_eval(h);
        if (pipeline_prev->has_value()) {
            mx::eval(**pipeline_prev);
        }
        *pipeline_prev = h;
    }
    const auto y = centered_norm(w, h, name + ".post_attention_layernorm");
    auto out = h + linear(w, moss_swiglu(linear(w, y, name + ".mlp.gate_proj"),
                                         linear(w, y, name + ".mlp.up_proj")),
                          name + ".mlp.down_proj");
    if (pipeline_prev) {
        vf::async_eval(out);
        mx::eval(**pipeline_prev);
        *pipeline_prev = out;
    }
    return out;
}

Array build_positions(int rows) {
    const auto p = mx::arange(rows, mx::int32);
    return mx::stack({p, p, p}, 1);
}

size_t query_working_set_bytes() {
    return static_cast<size_t>(vf::gpu_working_set_bytes());
}

int open_text_encoder_fd(const char* path) {
    if (!path || !*path) {
        throw std::runtime_error("MOSS text encoder path is empty");
    }
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error(std::string("Cannot open MOSS text encoder: ") + path);
    }
    return fd;
}

std::shared_ptr<vf::PinnedFdReader> open_text_encoder_reader(const char* path) {
    const int fd = open_text_encoder_fd(path);
    std::shared_ptr<vf::PinnedFdReader> reader;
    try {
        reader = std::make_shared<vf::PinnedFdReader>(fd, path, /*force_nocache=*/true);
    } catch (...) {
        ::close(fd);
        throw;
    }
    ::close(fd);
    return reader;
}

// Set VESPERFORGE_MOSS_TEXT_EMBED_STREAM=0 to use MLX embedding loads for A/B runs.
bool moss_text_embed_stream_enabled() {
    const char* value = std::getenv("VESPERFORGE_MOSS_TEXT_EMBED_STREAM");
    return !(value && value[0] == '0' && value[1] == '\0');
}

struct DiskTensor2D {
    mx::Dtype dtype;
    int rows;
    int cols;
    size_t row_bytes;
    size_t offset;
};

struct DiskEmbedPlan {
    bool affine_q4;
    int vocab;
    int hidden;
    DiskTensor2D weight;
    std::optional<DiskTensor2D> scales;
    std::optional<DiskTensor2D> biases;
};

struct SafetensorsHeaderSummary {
    std::optional<DiskEmbedPlan> embed_plan;
    bool malformed_embed_bounds = false;
};

size_t saturating_add(size_t a, size_t b) {
    return a + std::min(b, std::numeric_limits<size_t>::max() - a);
}

void skip_json_space(std::string_view& json) {
    const auto first = json.find_first_not_of(" \t\n\r");
    json.remove_prefix(first == std::string_view::npos ? json.size() : first);
}

bool consume_json(std::string_view& json, char c) {
    skip_json_space(json);
    if (json.empty() || json.front() != c) {
        return false;
    }
    json.remove_prefix(1);
    return true;
}

// Return the encoded contents of a JSON string. Callers that interpret a key or
// dtype can reject escapes, while callers skipping values can ignore them.
std::optional<std::string_view> read_json_string(std::string_view& json) {
    if (!consume_json(json, '"')) {
        return std::nullopt;
    }
    for (size_t i = 0; i < json.size(); ++i) {
        if (json[i] == '\\') {
            ++i;
        } else if (json[i] == '"') {
            const auto value = json.substr(0, i);
            json.remove_prefix(i + 1);
            return value;
        }
    }
    return std::nullopt;
}

bool skip_json_value(std::string_view& json) {
    skip_json_space(json);
    if (json.empty()) {
        return false;
    }
    if (json.front() == '"') {
        return read_json_string(json).has_value();
    }
    if (json.front() != '{' && json.front() != '[') {
        const size_t end = json.find_first_of(",]} \t\n\r");
        const size_t count = end == std::string_view::npos ? json.size() : end;
        json.remove_prefix(count);
        return count != 0;
    }
    size_t depth = 0;
    do {
        switch (json.front()) {
            case '"':
                if (!read_json_string(json)) return false;
                continue;
            case '{':
            case '[':
                ++depth;
                break;
            case '}':
            case ']':
                --depth;
                break;
        }
        json.remove_prefix(1);
    } while (depth != 0 && !json.empty());
    return depth == 0;
}

// An escaped spelling of a recognized key can shadow a literal entry in MLX.
bool matches_escaped_json_key(std::string_view encoded, std::string_view key) {
    for (const char expected : key) {
        if (encoded.empty()) {
            return false;
        }
        if (encoded.front() == expected) {
            encoded.remove_prefix(1);
            continue;
        }
        // All recognized tensor names use ASCII characters that can only be
        // escaped with a Unicode escape.
        if (!encoded.starts_with("\\u") || encoded.size() < 6) {
            return false;
        }
        unsigned int codepoint = 0;
        const auto* end = encoded.data() + 6;
        const auto result = std::from_chars(encoded.data() + 2, end, codepoint, 16);
        if (result.ec != std::errc{} || result.ptr != end ||
            codepoint != static_cast<unsigned char>(expected)) {
            return false;
        }
        encoded.remove_prefix(6);
    }
    return encoded.empty();
}

struct TensorHeaderFields {
    std::optional<std::string_view> dtype;
    std::optional<std::string_view> shape;
    std::optional<std::string_view> offsets;
};

std::optional<TensorHeaderFields> read_tensor_header(std::string_view& json) {
    TensorHeaderFields fields;
    bool usable = true;
    if (!consume_json(json, '{')) {
        return std::nullopt;
    }
    do {
        const auto key = read_json_string(json);
        if (!key || !consume_json(json, ':')) {
            return std::nullopt;
        }
        skip_json_space(json);
        const auto value_start = json;
        if (!skip_json_value(json)) {
            return std::nullopt;
        }
        const auto value = value_start.substr(0, value_start.size() - json.size());
        auto* field = *key == "dtype" ? &fields.dtype : *key == "shape" ? &fields.shape
            : *key == "data_offsets" ? &fields.offsets : nullptr;
        if (key->find('\\') != std::string_view::npos) {
            usable = false;
        } else if (field) {
            usable &= !field->has_value() && value.find('\\') == std::string_view::npos;
            *field = value;
        }
    } while (consume_json(json, ','));
    if (!consume_json(json, '}') || !usable) {
        return std::nullopt;
    }
    if (fields.dtype) {
        fields.dtype = read_json_string(*fields.dtype);
    }
    return fields;
}

std::optional<std::array<uint64_t, 2>> read_json_u64_pair(std::string_view json) {
    if (!consume_json(json, '[')) {
        return std::nullopt;
    }
    std::array<uint64_t, 2> values;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i && !consume_json(json, ',')) {
            return std::nullopt;
        }
        skip_json_space(json);
        const auto [end, ec] = std::from_chars(json.data(), json.data() + json.size(), values[i]);
        if (ec != std::errc{}) {
            return std::nullopt;
        }
        json.remove_prefix(static_cast<size_t>(end - json.data()));
    }
    return consume_json(json, ']') && json.empty() ? std::optional(values) : std::nullopt;
}

std::optional<mx::Dtype> dense_embed_dtype(std::optional<std::string_view> dtype) {
    if (dtype == "BF16") return mx::bfloat16;
    if (dtype == "F16") return mx::float16;
    if (dtype == "F32") return mx::float32;
    return std::nullopt;
}

std::optional<DiskTensor2D> parse_disk_tensor_2d(
    const TensorHeaderFields& fields, mx::Dtype dtype,
    size_t file_size, size_t data_base, bool& malformed) {
    const auto shape = fields.shape ? read_json_u64_pair(*fields.shape) : std::nullopt;
    const auto offsets = fields.offsets ? read_json_u64_pair(*fields.offsets) : std::nullopt;
    if (!shape || (*shape)[0] == 0 || (*shape)[0] > INT32_MAX ||
        (*shape)[1] == 0 || (*shape)[1] > INT32_MAX ||
        (*shape)[1] > std::numeric_limits<size_t>::max() / dtype.size()) {
        malformed = true;
        return std::nullopt;
    }
    const size_t row_bytes = static_cast<size_t>((*shape)[1]) * dtype.size();
    if (!offsets || (*shape)[0] > std::numeric_limits<size_t>::max() / row_bytes ||
        (*offsets)[0] > (*offsets)[1] || (*offsets)[1] > file_size - data_base ||
        (*offsets)[1] - (*offsets)[0] != (*shape)[0] * row_bytes) {
        malformed = true;
        return std::nullopt;
    }
    return DiskTensor2D{dtype, static_cast<int>((*shape)[0]), static_cast<int>((*shape)[1]),
                        row_bytes, data_base + static_cast<size_t>((*offsets)[0])};
}

// Inspect top-level SafeTensors entries without materializing any tensors.
SafetensorsHeaderSummary inspect_safetensors_header(vf::PinnedFdReader& reader) {
    SafetensorsHeaderSummary summary;
    reader.seek(0, std::ios_base::end);
    const size_t file_size = reader.tell();
    reader.seek(0, std::ios_base::beg);
    uint8_t len_bytes[8] = {};
    if (file_size < sizeof(len_bytes)) {
        return summary;
    }
    reader.read(reinterpret_cast<char*>(len_bytes), sizeof(len_bytes), 0);
    uint64_t header_len = 0;
    for (int i = 0; i < 8; ++i) {
        header_len |= static_cast<uint64_t>(len_bytes[i]) << (8 * i);
    }
    if (header_len == 0 || header_len > (64u << 20) || header_len > file_size - 8) {
        return summary;
    }
    const size_t data_base = 8 + static_cast<size_t>(header_len);
    std::string header(static_cast<size_t>(header_len), '\0');
    reader.read(header.data(), header.size(), 8);

    std::string_view json(header);
    if (!consume_json(json, '{')) {
        return summary;
    }
    std::optional<TensorHeaderFields> weight, scales, biases;
    do {
        const auto key = read_json_string(json);
        if (!key || !consume_json(json, ':')) {
            return summary;
        }
        auto* fields = *key == kEmbedKey ? &weight : *key == kEmbedScalesKey ? &scales
            : *key == kEmbedBiasesKey ? &biases : nullptr;
        if (fields) {
            if (fields->has_value()) {
                return summary;
            }
            *fields = read_tensor_header(json);
            if (!*fields) {
                return summary;
            }
        } else {
            const bool escaped_alias = key->find('\\') != std::string_view::npos &&
                (matches_escaped_json_key(*key, kEmbedKey) ||
                 matches_escaped_json_key(*key, kEmbedScalesKey) ||
                 matches_escaped_json_key(*key, kEmbedBiasesKey));
            if (key->starts_with(kEmbedPrefix) || escaped_alias || !skip_json_value(json)) {
                return summary;
            }
        }
    } while (consume_json(json, ','));
    if (!consume_json(json, '}') || !weight) {
        return summary;
    }
    auto parse_tensor = [&](const TensorHeaderFields& fields, mx::Dtype dtype) {
        return parse_disk_tensor_2d(fields, dtype, file_size, data_base, summary.malformed_embed_bounds);
    };

    if (const auto dtype = dense_embed_dtype(weight->dtype); dtype && !scales && !biases) {
        if (const auto w = parse_tensor(*weight, *dtype)) {
            summary.embed_plan = DiskEmbedPlan{false, w->rows, w->cols, *w, {}, {}};
        }
    } else if (weight->dtype == "U32" && scales && biases) {
        const auto dtype = dense_embed_dtype(scales->dtype);
        if (!dtype || dtype != dense_embed_dtype(biases->dtype)) {
            return summary;
        }
        const auto w = parse_tensor(*weight, mx::uint32);
        const auto s = parse_tensor(*scales, *dtype);
        const auto b = parse_tensor(*biases, *dtype);
        if (w && s && b && w->rows == s->rows && w->rows == b->rows && s->cols == b->cols &&
            s->cols <= INT32_MAX / 64 && w->cols == s->cols * 8) {
            summary.embed_plan = DiskEmbedPlan{true, w->rows, s->cols * 64, *w, s, b};
        }
    }
    return summary;
}

void select_embed_plan(SafetensorsHeaderSummary& header) {
    if (!moss_text_embed_stream_enabled()) {
        header.embed_plan.reset();
    } else if (header.malformed_embed_bounds) {
        throw std::runtime_error("Invalid MOSS text encoder embed_tokens bounds");
    }
}

bool is_streamed_embed_key(std::string_view name, const std::optional<DiskEmbedPlan>& plan) {
    return plan && (name == kEmbedKey ||
                    (plan->affine_q4 && (name == kEmbedScalesKey || name == kEmbedBiasesKey)));
}

void validate_embed_plan(std::optional<DiskEmbedPlan>& plan,
                         const std::unordered_map<std::string, Array>& raw_tensors) {
    if (!plan) {
        return;
    }
    bool weight = false, scales = false, biases = false;
    for (const auto& [name, tensor] : raw_tensors) {
        if (name == "model.language_model.norm.weight" && tensor.ndim() == 1 &&
            tensor.shape(0) != plan->hidden) {
            plan.reset();
            return;
        }
        if (!name.starts_with(kEmbedPrefix)) {
            continue;
        }
        const DiskTensor2D* expected = nullptr;
        if (name == kEmbedKey) {
            expected = &plan->weight;
            weight = true;
        } else if (name == kEmbedScalesKey && plan->scales) {
            expected = &*plan->scales;
            scales = true;
        } else if (name == kEmbedBiasesKey && plan->biases) {
            expected = &*plan->biases;
            biases = true;
        }
        if (!expected || tensor.dtype() != expected->dtype || tensor.ndim() != 2 ||
            tensor.shape(0) != expected->rows || tensor.shape(1) != expected->cols) {
            plan.reset();
            return;
        }
    }
    if (!weight || (plan->affine_q4 && (!scales || !biases))) {
        plan.reset();
    }
}

std::vector<uint32_t> collect_unique_token_ids(
    int vocab, std::span<const uint32_t> positive_ids, std::span<const uint32_t> negative_ids) {
    std::vector<uint32_t> ids;
    ids.reserve(positive_ids.size() + negative_ids.size());
    for (const auto prompt : {positive_ids, negative_ids}) {
        for (const auto id : prompt) {
            if (id >= static_cast<uint32_t>(vocab)) {
                throw std::out_of_range("MOSS text encoder token ID out of vocabulary range");
            }
            ids.push_back(id);
        }
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

std::vector<char> read_unique_tensor_rows_nocache(
    vf::PinnedFdReader& reader, const DiskTensor2D& tensor, std::span<const uint32_t> unique_ids) {
    constexpr size_t max_read = 4u << 20;
    std::vector<char> rows(unique_ids.size() * tensor.row_bytes);
    for (size_t first = 0; first < unique_ids.size();) {
        size_t end = first + 1;
        while (end < unique_ids.size() && unique_ids[end] == unique_ids[end - 1] + 1 &&
               end - first < max_read / tensor.row_bytes) {
            ++end;
        }
        const size_t bytes = (end - first) * tensor.row_bytes;
        const size_t file_offset = tensor.offset + unique_ids[first] * tensor.row_bytes;
        for (size_t done = 0; done < bytes;) {
            const size_t chunk = std::min(max_read, bytes - done);
            reader.read(rows.data() + first * tensor.row_bytes + done, chunk, file_offset + done);
            done += chunk;
        }
        first = end;
    }
    return rows;
}

Array scatter_rows_from_unique(
    const DiskTensor2D& tensor, std::span<const char> rows,
    std::span<const uint32_t> unique_ids, std::span<const uint32_t> ids) {
    if (ids.empty()) {
        return mx::zeros({0, tensor.cols}, tensor.dtype);
    }
    if (ids.size() > INT32_MAX || ids.size() > std::numeric_limits<size_t>::max() / tensor.row_bytes) {
        throw std::length_error("MOSS text encoder prompt embedding is too large");
    }
    const mx::Shape shape{static_cast<int>(ids.size()), tensor.cols};
    auto buffer = mx::allocator::malloc(ids.size() * tensor.row_bytes);
    auto* dst = static_cast<char*>(buffer.buffer().raw_ptr());
    for (const auto id : ids) {
        const auto index = std::lower_bound(unique_ids.begin(), unique_ids.end(), id) - unique_ids.begin();
        std::memcpy(dst, rows.data() + index * tensor.row_bytes, tensor.row_bytes);
        dst += tensor.row_bytes;
    }
    return Array(std::move(buffer), shape, tensor.dtype);
}

EncodedTextPair read_embed_pair_nocache(
    vf::PinnedFdReader& reader, const DiskEmbedPlan& plan, std::span<const uint32_t> positive_ids,
    std::optional<std::span<const uint32_t>> negative_ids) {
    const auto ids = collect_unique_token_ids(
        plan.vocab, positive_ids, negative_ids.value_or(std::span<const uint32_t>{}));
    const auto weight = read_unique_tensor_rows_nocache(reader, plan.weight, ids);
    std::vector<char> scales, biases;
    if (plan.affine_q4) {
        scales = read_unique_tensor_rows_nocache(reader, *plan.scales, ids);
        biases = read_unique_tensor_rows_nocache(reader, *plan.biases, ids);
    }
    auto scatter = [&](std::span<const uint32_t> prompt) {
        if (!plan.affine_q4) {
            return scatter_rows_from_unique(plan.weight, weight, ids, prompt);
        }
        if (prompt.empty()) {
            return mx::zeros({0, plan.hidden}, plan.scales->dtype);
        }
        return mx::dequantize(
            scatter_rows_from_unique(plan.weight, weight, ids, prompt),
            scatter_rows_from_unique(*plan.scales, scales, ids, prompt),
            scatter_rows_from_unique(*plan.biases, biases, ids, prompt), 64, 4);
    };

    EncodedTextPair out;
    out.positive = scatter(positive_ids);
    if (negative_ids) {
        out.negative.emplace(scatter(*negative_ids));
    }
    g_moss_text_embed_disk_hits.fetch_add(1, std::memory_order_relaxed);
    return out;
}

void async_eval_layer(const Weights& lw) {
    std::vector<Array> pending;
    pending.reserve(lw.tensors.size());
    for (const auto& [key, value] : lw.tensors) {
        if (!value.is_available()) {
            pending.push_back(value);
        }
    }
    if (!pending.empty()) {
        vf::async_eval(std::move(pending));
    }
}

bool parse_layer_index(std::string_view name, int& out_layer) {
    if (!name.starts_with(kLayersPrefix)) {
        return false;
    }
    const std::string_view rest = name.substr(kLayersPrefix.size());
    const size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0) {
        return false;
    }
    int idx = 0;
    for (size_t i = 0; i < dot; ++i) {
        if (rest[i] < '0' || rest[i] > '9') {
            return false;
        }
        idx = idx * 10 + (rest[i] - '0');
    }
    if (idx < 0 || idx >= num_layers) {
        return false;
    }
    out_layer = idx;
    return true;
}

struct SteppedTextState {
    static constexpr int kLayers = num_layers;
    std::shared_ptr<vf::PinnedFdReader> reader;
    std::array<Weights, kLayers> layers;
    Weights final_norm;
    Weights embed_fallback;
    Array x_pos{0.0f};
    std::optional<Array> x_neg;
    std::optional<Array> positions_pos;
    std::optional<Array> positions_neg;
    attention_detail::RotaryEmbedding rotary{false};
    bool has_neg = false;
    bool identical = false;
    bool run_neg = false;
    bool pos_non_empty = false;
    bool neg_non_empty = false;
    int next_layer = 0;
    bool done = false;
    bool taken = false;

    SteppedTextState(std::shared_ptr<vf::PinnedFdReader> in_reader,
                     std::unordered_map<std::string, Array>& raw_tensors,
                     const std::optional<DiskEmbedPlan>& embed_plan,
                     std::span<const uint32_t> positive_ids,
                     std::optional<std::span<const uint32_t>> negative_ids)
        : reader(std::move(in_reader)) {
        has_neg = negative_ids.has_value();
        identical = has_neg && negative_ids->size() == positive_ids.size() &&
            std::equal(positive_ids.begin(), positive_ids.end(), negative_ids->begin());
        run_neg = has_neg && !identical;
        pos_non_empty = !positive_ids.empty();
        neg_non_empty = run_neg && !negative_ids->empty();

        for (auto& [name, tensor] : raw_tensors) {
            if (!name.starts_with(kTextRoot) || is_streamed_embed_key(name, embed_plan)) {
                continue;
            }
            int layer = -1;
            if (parse_layer_index(name, layer)) {
                layers[static_cast<size_t>(layer)].tensors.emplace(name, std::move(tensor));
            } else if (name.starts_with("model.language_model.norm.")) {
                final_norm.tensors.emplace(name, std::move(tensor));
            } else if (name.starts_with(kEmbedPrefix)) {
                embed_fallback.tensors.emplace(name, std::move(tensor));
            }
        }
        raw_tensors.clear();

        if (embed_plan) {
            auto embeddings = read_embed_pair_nocache(
                *reader, *embed_plan, positive_ids, run_neg ? negative_ids : std::nullopt);
            x_pos = std::move(embeddings.positive);
            x_neg = std::move(embeddings.negative);
        } else {
            const std::string key = std::string(kTextRoot) + "embed_tokens";
            x_pos = embed_fallback.embedding(positive_ids, key);
            if (run_neg) {
                x_neg.emplace(embed_fallback.embedding(*negative_ids, key));
                mx::eval(x_pos, *x_neg);
            } else {
                mx::eval(x_pos);
            }
            embed_fallback.tensors.clear();
            vf::sync_current_thread_streams();
            mx::clear_cache();
        }

        if (!pos_non_empty && !neg_non_empty) {
            clear_layer_weights();
            next_layer = kLayers;
            done = true;
            return;
        }

        positions_pos.emplace(build_positions(static_cast<int>(positive_ids.size())));
        if (run_neg) {
            positions_neg.emplace(build_positions(static_cast<int>(negative_ids->size())));
        }
    }

    ~SteppedTextState() {
        try {
            clear_layer_weights();
            x_pos = Array(0.0f);
            x_neg.reset();
            positions_pos.reset();
            positions_neg.reset();
            reader.reset();
            vf::sync_current_thread_streams();
            mx::clear_cache();
        } catch (...) {
        }
    }

    void clear_layer_weights() noexcept {
        for (auto& lw : layers) {
            lw.tensors.clear();
        }
        final_norm.tensors.clear();
        embed_fallback.tensors.clear();
    }

    bool step(int max_layers) {
        if (done) {
            return true;
        }
        const int stride = std::max(1, max_layers);
        const int end = std::min(next_layer + stride, kLayers);
        // Prefetch only within the current tick so no layer weight crosses a yield boundary.
        async_eval_layer(layers[static_cast<size_t>(next_layer)]);
        for (int i = next_layer; i < end; ++i) {
            Weights lw = std::move(layers[static_cast<size_t>(i)]);
            if (i + 1 < end) {
                async_eval_layer(layers[static_cast<size_t>(i + 1)]);
            }
            if (pos_non_empty) {
                x_pos = run_layer(lw, x_pos, i, *positions_pos, rotary);
            }
            if (x_neg && neg_non_empty) {
                x_neg = run_layer(lw, *x_neg, i, *positions_neg, rotary);
                mx::eval(x_pos, *x_neg);
            } else {
                mx::eval(x_pos);
            }
            lw.tensors.clear();
            vf::sync_current_thread_streams();
            mx::clear_cache();
        }

        next_layer = end;
        if (end < kLayers) {
            return false;
        }

        if (pos_non_empty) {
            x_pos = centered_norm(final_norm, x_pos, std::string(kTextRoot) + "norm");
        }
        if (x_neg) {
            if (neg_non_empty) {
                x_neg = centered_norm(final_norm, *x_neg, std::string(kTextRoot) + "norm");
            }
            mx::eval(x_pos, *x_neg);
        } else {
            mx::eval(x_pos);
        }
        final_norm.tensors.clear();
        vf::sync_current_thread_streams();
        mx::clear_cache();
        next_layer = kLayers;
        done = true;
        return true;
    }

    EncodedTextPair take_result() {
        if (!done) {
            throw std::logic_error("MOSS text encoder has not finished");
        }
        if (taken) {
            throw std::logic_error("MOSS text encoder result already taken");
        }
        taken = true;
        EncodedTextPair out;
        out.positive = std::move(x_pos);
        if (identical) {
            out.negative.emplace(out.positive);
        } else if (x_neg) {
            out.negative.emplace(std::move(*x_neg));
        }
        positions_pos.reset();
        positions_neg.reset();
        reader.reset();
        return out;
    }
};

EncodedTextPair run_streaming_with_reader(std::shared_ptr<vf::PinnedFdReader> reader,
                                          std::unordered_map<std::string, Array>& raw_tensors,
                                          const std::optional<DiskEmbedPlan>& embed_plan,
                                          std::span<const uint32_t> positive_ids,
                                          std::optional<std::span<const uint32_t>> negative_ids) {
    SteppedTextState encoder(
        std::move(reader), raw_tensors, embed_plan, positive_ids, negative_ids);
    encoder.step(num_layers);
    return encoder.take_result();
}

} // namespace

struct MossTextEncoder::Impl : SteppedTextState {
    using SteppedTextState::SteppedTextState;
};

MossTextEncoder::MossTextEncoder(const char* path,
                                 std::span<const uint32_t> positive_ids,
                                 std::optional<std::span<const uint32_t>> negative_ids) {
    auto reader = open_text_encoder_reader(path);
    auto header = inspect_safetensors_header(*reader);
    select_embed_plan(header);
    auto [raw_tensors, metadata] = mx::load_safetensors(reader, mx::Device::cpu);
    validate_embed_plan(header.embed_plan, raw_tensors);
    impl_ = std::make_unique<Impl>(
        std::move(reader), raw_tensors, header.embed_plan, positive_ids, negative_ids);
}

MossTextEncoder::~MossTextEncoder() = default;
MossTextEncoder::MossTextEncoder(MossTextEncoder&&) noexcept = default;
MossTextEncoder& MossTextEncoder::operator=(MossTextEncoder&&) noexcept = default;

bool MossTextEncoder::step(int max_layers) {
    if (!impl_) {
        throw std::logic_error("MOSS text encoder is empty");
    }
    return impl_->step(max_layers);
}

int MossTextEncoder::next_layer() const noexcept {
    return impl_ ? impl_->next_layer : 0;
}

int MossTextEncoder::num_layers() const noexcept {
    return ::vf::moss::num_layers;
}

EncodedTextPair MossTextEncoder::take_result() {
    if (!impl_) {
        throw std::logic_error("MOSS text encoder is empty");
    }
    return impl_->take_result();
}

uint64_t deltanet_conv1d_qkv_prep_hit_count() noexcept {
    return g_moss_deltanet_conv1d_qkv_prep_hits.load(std::memory_order_relaxed);
}

void reset_deltanet_conv1d_qkv_prep_hit_count() noexcept {
    g_moss_deltanet_conv1d_qkv_prep_hits.store(0, std::memory_order_relaxed);
}

uint64_t deltanet_decay_beta_hit_count() noexcept {
    return g_moss_deltanet_decay_beta_hits.load(std::memory_order_relaxed);
}

void reset_deltanet_decay_beta_hit_count() noexcept {
    g_moss_deltanet_decay_beta_hits.store(0, std::memory_order_relaxed);
}

DeltanetQkvPrep deltanet_conv1d_qkv_prep(const Array& qkv, const Array& conv_w) {
    const bool dtype_ok = qkv.dtype() == mx::bfloat16 || qkv.dtype() == mx::float16;
    const bool shape_ok =
        mx::default_device() == mx::Device::gpu && dtype_ok &&
        conv_w.dtype() == qkv.dtype() &&
        qkv.ndim() == 2 && conv_w.ndim() == 3 &&
        qkv.shape(0) > 0 && qkv.shape(1) == conv_width &&
        conv_w.shape(0) == conv_width && conv_w.shape(1) == 1 && conv_w.shape(2) == 4 &&
        is_known_row_contiguous(qkv) && is_known_row_contiguous(conv_w);
    if (shape_ok && moss_deltanet_fused_enabled() &&
        moss_deltanet_conv1d_qkv_prep_qualified(qkv.dtype())) {
        g_moss_deltanet_conv1d_qkv_prep_hits.fetch_add(1, std::memory_order_relaxed);
        return deltanet_conv1d_qkv_prep_metal(qkv, conv_w);
    }
    return deltanet_conv1d_qkv_prep_stock(qkv, conv_w);
}

std::pair<Array, Array> deltanet_decay_beta(const Array& a, const Array& b,
                                            const Array& a_log, const Array& dt_bias) {
    const bool dtype_ok = a.dtype() == mx::bfloat16 || a.dtype() == mx::float16 ||
                          a.dtype() == mx::float32;
    const bool a_log_ok = a_log.dtype() == mx::bfloat16 || a_log.dtype() == mx::float16 ||
                          a_log.dtype() == mx::float32;
    const bool bias_ok = dt_bias.dtype() == mx::bfloat16 || dt_bias.dtype() == mx::float16 ||
                         dt_bias.dtype() == mx::float32;
    const bool shape_ok =
        mx::default_device() == mx::Device::gpu && dtype_ok && a_log_ok && bias_ok &&
        b.dtype() == a.dtype() &&
        a.ndim() == 2 && b.ndim() == 2 && a_log.ndim() == 1 && dt_bias.ndim() == 1 &&
        a.shape(0) > 0 && a.shape(1) == value_heads &&
        b.shape() == a.shape() &&
        a_log.shape(0) == value_heads && dt_bias.shape(0) == value_heads &&
        is_known_row_contiguous(a) && is_known_row_contiguous(b) &&
        is_known_row_contiguous(a_log) && is_known_row_contiguous(dt_bias);
    if (shape_ok && moss_deltanet_fused_enabled() &&
        moss_deltanet_decay_beta_qualified(a.dtype(), a_log.dtype(), dt_bias.dtype())) {
        g_moss_deltanet_decay_beta_hits.fetch_add(1, std::memory_order_relaxed);
        return deltanet_decay_beta_metal(a, b, a_log, dt_bias);
    }
    return deltanet_decay_beta_stock(a, b, a_log, dt_bias);
}

uint64_t deltanet_rms_norm_silu_gate_hit_count() noexcept {
    return g_moss_deltanet_rms_norm_silu_hits.load(std::memory_order_relaxed);
}

void reset_deltanet_rms_norm_silu_gate_hit_count() noexcept {
    g_moss_deltanet_rms_norm_silu_hits.store(0, std::memory_order_relaxed);
}

Array deltanet_rms_norm_silu_gate(const Array& out, const Array& z, const Array& norm_w, float eps) {
    const bool dtype_ok = out.dtype() == mx::bfloat16 || out.dtype() == mx::float16 ||
                          out.dtype() == mx::float32;
    const bool shape_ok =
        mx::default_device() == mx::Device::gpu && dtype_ok &&
        z.dtype() == out.dtype() && norm_w.dtype() == out.dtype() &&
        out.ndim() == 3 && z.ndim() == 3 && norm_w.ndim() == 1 &&
        out.shape() == z.shape() &&
        out.shape(0) > 0 && out.shape(1) > 0 &&
        out.shape(2) >= 16 && out.shape(2) <= 128 && (out.shape(2) % 4) == 0 &&
        norm_w.shape(0) == out.shape(2) &&
        out.size() >= 8 && z.size() >= 8 && norm_w.size() >= 8 &&
        static_cast<int64_t>(out.shape(1)) * 32 <= std::numeric_limits<int32_t>::max() &&
        is_known_row_contiguous(out) && is_known_row_contiguous(z) && is_known_row_contiguous(norm_w);
    if (shape_ok && moss_text_fused_enabled()) {
        g_moss_deltanet_rms_norm_silu_hits.fetch_add(1, std::memory_order_relaxed);
        const int rows = out.shape(0);
        const int heads = out.shape(1);
        const int dim = out.shape(2);
        static const auto kernel = vf::metal_kernel(
            "vf_moss_deltanet_rms_norm_silu",
            {"x", "z", "norm_w", "heads", "dim", "eps"},
            {"out"},
            kMossDeltanetRmsNormSiluSrc,
            kMossDeltanetRmsNormSiluHeader,
            true,
            false);
        return kernel(
            {mx::contiguous(out), mx::contiguous(z), mx::contiguous(norm_w),
             Array(heads, mx::int32), Array(dim, mx::int32), Array(eps, mx::float32)},
            {out.shape()},
            {out.dtype()},
            {heads * 32, rows, 1},
            {32, 1, 1},
            {{"T", out.dtype()}},
            std::nullopt,
            false,
            {})[0];
    }
    return mx::fast::rms_norm(out, norm_w, eps) * silu(z);
}

uint64_t host_memory_bytes() {
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) != 0) {
        return 0;
    }
    return memsize;
}

namespace {

Array encode_from_embeddings(const Weights& w, Array x) {
    const auto rows = x.shape(0);
    if (rows == 0) {
        return x;
    }
    const std::string root(kTextRoot);
    const auto positions = build_positions(rows);
    const attention_detail::RotaryEmbedding rotary(false);
    const bool pipelined =
        moss_deltanet_fused_enabled() && mx::default_device() == mx::Device::gpu;
    std::optional<Array> prev;
    for (int i = 0; i < num_layers; ++i) {
        if (!pipelined) {
            x = run_layer(w, x, i, positions, rotary);
            mx::eval(x);
        } else {
            x = run_layer(w, x, i, positions, rotary, &prev);
        }
    }
    if (pipelined) {
        mx::eval(x);
    }
    return centered_norm(w, x, root + "norm");
}

} // namespace

Array encode(const Weights& w, std::span<const uint32_t> ids) {
    return encode_from_embeddings(w, w.embedding(ids, std::string(kTextRoot) + "embed_tokens"));
}

uint64_t text_embed_disk_hit_count() noexcept {
    return g_moss_text_embed_disk_hits.load(std::memory_order_relaxed);
}

void reset_text_embed_disk_hit_count() noexcept {
    g_moss_text_embed_disk_hits.store(0, std::memory_order_relaxed);
}

bool should_stream_text_encoder(size_t weight_bytes,
                                size_t working_set_bytes,
                                uint64_t host_memory_bytes,
                                size_t resident_bytes) {
    // Reserve 12% of the Metal working set and cap at 13/16 of host RAM, keeping
    // 1 GiB of headroom for text activations and allocator overhead.
    constexpr size_t kHeadroomBytes = 1024ULL * 1024 * 1024;
    size_t budget = 0;
    if (working_set_bytes > 0) {
        budget = (working_set_bytes / 100u) * 88u;
    }
    if (host_memory_bytes > 0) {
        const size_t host_budget = static_cast<size_t>((host_memory_bytes / 16u) * 13u);
        budget = budget > 0 ? std::min(budget, host_budget) : host_budget;
    }
    if (budget == 0) {
        return false;
    }
    const size_t max_sz = std::numeric_limits<size_t>::max();
    const size_t resident_plus_weights =
        resident_bytes > max_sz - weight_bytes ? max_sz : resident_bytes + weight_bytes;
    const size_t needed =
        resident_plus_weights > max_sz - kHeadroomBytes
            ? max_sz
            : resident_plus_weights + kHeadroomBytes;
    return needed > budget;
}

EncodedTextPair encode_streaming(const char* path,
                                 std::span<const uint32_t> positive_ids,
                                 std::optional<std::span<const uint32_t>> negative_ids) {
    MossTextEncoder encoder(path, positive_ids, negative_ids);
    encoder.step(num_layers);
    return encoder.take_result();
}

EncodedTextPair encode_text_file(const char* path,
                                 std::span<const uint32_t> positive_ids,
                                 std::optional<std::span<const uint32_t>> negative_ids,
                                 size_t resident_bytes) {
    auto reader = open_text_encoder_reader(path);
    auto header = inspect_safetensors_header(*reader);
    select_embed_plan(header);
    auto [raw_tensors, metadata] = mx::load_safetensors(reader, mx::Device::cpu);
    validate_embed_plan(header.embed_plan, raw_tensors);
    size_t resident_weight_bytes = 0;
    for (const auto& [name, tensor] : raw_tensors) {
        if (name.starts_with(kTextRoot) && !is_streamed_embed_key(name, header.embed_plan)) {
            resident_weight_bytes = saturating_add(resident_weight_bytes, tensor.nbytes());
        }
    }
    if (should_stream_text_encoder(
            resident_weight_bytes, query_working_set_bytes(), host_memory_bytes(), resident_bytes)) {
        return run_streaming_with_reader(std::move(reader), raw_tensors, header.embed_plan, positive_ids, negative_ids);
    }

    Weights w;
    for (auto& [name, tensor] : raw_tensors) {
        if (name.starts_with(kTextRoot) && !is_streamed_embed_key(name, header.embed_plan)) {
            w.tensors.emplace(name, std::move(tensor));
        }
    }
    raw_tensors.clear();

    const bool identical = negative_ids && negative_ids->size() == positive_ids.size() &&
        std::equal(positive_ids.begin(), positive_ids.end(), negative_ids->begin());
    const auto distinct_negative = identical ? std::nullopt : negative_ids;
    EncodedTextPair out;
    if (header.embed_plan) {
        out = read_embed_pair_nocache(*reader, *header.embed_plan, positive_ids, distinct_negative);
        out.positive = encode_from_embeddings(w, std::move(out.positive));
        if (out.negative) {
            out.negative = encode_from_embeddings(w, std::move(*out.negative));
        }
    } else {
        out.positive = encode(w, positive_ids);
        if (distinct_negative) {
            out.negative.emplace(encode(w, *distinct_negative));
        }
    }
    if (identical) {
        out.negative.emplace(out.positive);
        mx::eval(out.positive);
    } else if (out.negative) {
        mx::eval(out.positive, *out.negative);
    } else {
        mx::eval(out.positive);
    }
    return out;
}

} // namespace vf::moss
