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
#include <cerrno>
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
constexpr std::string_view kEmbedKey = "model.language_model.embed_tokens.weight";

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

void pread_exact(int fd, char* dst, size_t n, size_t offset, const char* path) {
    size_t done = 0;
    while (done < n) {
        const ssize_t got = ::pread(fd, dst + done, n - done, static_cast<off_t>(offset + done));
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(std::string("Failed to read MOSS text encoder header: ") + path);
        }
        if (got == 0) {
            throw std::runtime_error(std::string("Unexpected EOF reading MOSS text encoder header: ") + path);
        }
        done += static_cast<size_t>(got);
    }
}

struct SafetensorsEmbedMeta {
    mx::Dtype dtype = mx::bfloat16;
    size_t elem_bytes = 2;
    size_t vocab = 0;
    size_t hidden = 0;
    size_t data_offset = 0;
};

struct SafetensorsHeaderSummary {
    size_t text_weight_bytes = 0;
    std::optional<SafetensorsEmbedMeta> embed_meta;
};

bool parse_json_u64_array(std::string_view obj, std::string_view key, std::vector<uint64_t>& out) {
    out.clear();
    const std::string needle = "\"" + std::string(key) + "\"";
    size_t pos = obj.find(needle);
    if (pos == std::string_view::npos) {
        return false;
    }
    pos = obj.find(':', pos + needle.size());
    if (pos == std::string_view::npos) {
        return false;
    }
    const size_t open = obj.find('[', pos + 1);
    const size_t close = open == std::string_view::npos ? std::string_view::npos : obj.find(']', open + 1);
    if (open == std::string_view::npos || close == std::string_view::npos) {
        return false;
    }
    size_t cur = open + 1;
    while (cur < close) {
        while (cur < close && (obj[cur] == ' ' || obj[cur] == '\t' || obj[cur] == '\n' ||
                               obj[cur] == '\r' || obj[cur] == ',')) {
            ++cur;
        }
        if (cur >= close) {
            break;
        }
        if (obj[cur] < '0' || obj[cur] > '9') {
            return false;
        }
        uint64_t val = 0;
        while (cur < close && obj[cur] >= '0' && obj[cur] <= '9') {
            val = val * 10u + static_cast<uint64_t>(obj[cur] - '0');
            ++cur;
        }
        out.push_back(val);
    }
    return !out.empty();
}

std::optional<std::string_view> parse_json_string(std::string_view obj, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    size_t pos = obj.find(needle);
    if (pos == std::string_view::npos) {
        return std::nullopt;
    }
    pos = obj.find(':', pos + needle.size());
    if (pos == std::string_view::npos) {
        return std::nullopt;
    }
    const size_t q1 = obj.find('"', pos + 1);
    const size_t q2 = q1 == std::string_view::npos ? std::string_view::npos : obj.find('"', q1 + 1);
    if (q1 == std::string_view::npos || q2 == std::string_view::npos) {
        return std::nullopt;
    }
    return obj.substr(q1 + 1, q2 - q1 - 1);
}

// Reads and scans the SafeTensors JSON header once over top-level entries (skipping
// "__metadata__") to compute total model.language_model.* weight bytes and optional
// embed_tokens row metadata.
SafetensorsHeaderSummary inspect_safetensors_header(int fd, const char* path) {
    SafetensorsHeaderSummary summary{};
    uint8_t len_bytes[8] = {};
    pread_exact(fd, reinterpret_cast<char*>(len_bytes), sizeof(len_bytes), 0, path);
    uint64_t header_len = 0;
    for (int i = 0; i < 8; ++i) {
        header_len |= static_cast<uint64_t>(len_bytes[i]) << (8 * i);
    }
    if (header_len == 0 || header_len > (64u << 20)) {
        return summary;
    }
    std::string header(static_cast<size_t>(header_len), '\0');
    pread_exact(fd, header.data(), header.size(), 8, path);

    size_t pos = header.find('{');
    if (pos == std::string::npos) {
        return summary;
    }
    ++pos;
    auto skip_ws = [&](size_t& p) {
        while (p < header.size() &&
               (header[p] == ' ' || header[p] == '\t' || header[p] == '\n' ||
                header[p] == '\r' || header[p] == ',')) {
            ++p;
        }
    };

    std::vector<uint64_t> shape;
    std::vector<uint64_t> offsets;
    while (pos < header.size()) {
        skip_ws(pos);
        if (pos >= header.size() || header[pos] == '}') {
            break;
        }
        if (header[pos] != '"') {
            break;
        }
        const size_t key_start = pos + 1;
        size_t key_end = key_start;
        while (key_end < header.size() && header[key_end] != '"') {
            if (header[key_end] == '\\' && key_end + 1 < header.size()) {
                key_end += 2;
            } else {
                ++key_end;
            }
        }
        if (key_end >= header.size()) {
            break;
        }
        const std::string_view key(header.data() + key_start, key_end - key_start);
        pos = key_end + 1;
        const size_t colon = header.find(':', pos);
        if (colon == std::string::npos) {
            break;
        }
        pos = colon + 1;
        skip_ws(pos);
        if (pos >= header.size() || header[pos] != '{') {
            break;
        }
        int depth = 0;
        bool in_str = false;
        const size_t obj_start = pos;
        size_t obj_end = pos;
        for (; obj_end < header.size(); ++obj_end) {
            const char ch = header[obj_end];
            if (ch == '"' && (obj_end == obj_start || header[obj_end - 1] != '\\')) {
                in_str = !in_str;
            } else if (!in_str) {
                if (ch == '{') {
                    ++depth;
                } else if (ch == '}') {
                    --depth;
                    if (depth == 0) {
                        break;
                    }
                }
            }
        }
        if (obj_end >= header.size() || depth != 0) {
            break;
        }
        if (key != "__metadata__" && key.starts_with(kTextRoot)) {
            const std::string_view obj(header.data() + obj_start, obj_end - obj_start + 1);
            if (parse_json_u64_array(obj, "data_offsets", offsets) &&
                offsets.size() == 2 && offsets[1] >= offsets[0]) {
                summary.text_weight_bytes += static_cast<size_t>(offsets[1] - offsets[0]);
                if (key == kEmbedKey) {
                    const auto dtype_str = parse_json_string(obj, "dtype");
                    if (dtype_str && parse_json_u64_array(obj, "shape", shape) &&
                        shape.size() == 2 && shape[0] > 0 && shape[1] > 0) {
                        SafetensorsEmbedMeta meta{};
                        bool supported = false;
                        if (*dtype_str == "BF16") {
                            meta.dtype = mx::bfloat16;
                            meta.elem_bytes = 2;
                            supported = true;
                        } else if (*dtype_str == "F16") {
                            meta.dtype = mx::float16;
                            meta.elem_bytes = 2;
                            supported = true;
                        } else if (*dtype_str == "F32") {
                            meta.dtype = mx::float32;
                            meta.elem_bytes = 4;
                            supported = true;
                        }
                        if (supported && offsets[1] - offsets[0] == shape[0] * shape[1] * meta.elem_bytes) {
                            meta.vocab = static_cast<size_t>(shape[0]);
                            meta.hidden = static_cast<size_t>(shape[1]);
                            meta.data_offset = static_cast<size_t>(8 + header_len + offsets[0]);
                            summary.embed_meta = meta;
                        }
                    }
                }
            }
        }
        pos = obj_end + 1;
    }
    return summary;
}

Array read_embedding_rows(vf::PinnedFdReader& reader,
                          const SafetensorsEmbedMeta& meta,
                          std::span<const uint32_t> ids) {
    const int rows = static_cast<int>(ids.size());
    const int hidden = static_cast<int>(meta.hidden);
    if (rows == 0) {
        return mx::zeros({0, hidden}, meta.dtype);
    }
    const size_t row_bytes = meta.hidden * meta.elem_bytes;
    std::vector<uint8_t> buf(ids.size() * row_bytes);
    for (size_t i = 0; i < ids.size(); ++i) {
        const size_t id = static_cast<size_t>(ids[i]);
        if (id >= meta.vocab) {
            throw std::out_of_range("MOSS text encoder token ID out of vocabulary range");
        }
        reader.read(reinterpret_cast<char*>(buf.data() + i * row_bytes),
                    row_bytes,
                    meta.data_offset + id * row_bytes);
    }
    if (meta.dtype == mx::bfloat16) {
        return Array(reinterpret_cast<const mx::bfloat16_t*>(buf.data()), {rows, hidden}, mx::bfloat16);
    }
    if (meta.dtype == mx::float16) {
        return Array(reinterpret_cast<const mx::float16_t*>(buf.data()), {rows, hidden}, mx::float16);
    }
    return Array(reinterpret_cast<const float*>(buf.data()), {rows, hidden}, mx::float32);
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

EncodedTextPair run_streaming_with_reader(std::shared_ptr<vf::PinnedFdReader> reader,
                                          std::unordered_map<std::string, Array>& raw_tensors,
                                          const std::optional<SafetensorsEmbedMeta>& embed_meta,
                                          std::span<const uint32_t> positive_ids,
                                          std::optional<std::span<const uint32_t>> negative_ids) {
    const bool has_neg = negative_ids.has_value();
    const bool identical = has_neg && negative_ids->size() == positive_ids.size() &&
        std::equal(positive_ids.begin(), positive_ids.end(), negative_ids->begin());
    const bool run_neg = has_neg && !identical;

    std::array<Weights, num_layers> layers;
    Weights final_norm;
    Weights embed_fallback;
    const bool quantized_embed = raw_tensors.contains("model.language_model.embed_tokens.scales");
    const bool use_direct_embed = !quantized_embed && embed_meta.has_value();

    for (auto& [name, tensor] : raw_tensors) {
        if (!name.starts_with(kTextRoot)) {
            continue;
        }
        int layer = -1;
        if (parse_layer_index(name, layer)) {
            layers[static_cast<size_t>(layer)].tensors.emplace(name, std::move(tensor));
        } else if (name.starts_with("model.language_model.norm.")) {
            final_norm.tensors.emplace(name, std::move(tensor));
        } else if (!use_direct_embed && name.starts_with("model.language_model.embed_tokens.")) {
            embed_fallback.tensors.emplace(name, std::move(tensor));
        }
    }
    raw_tensors.clear();

    Array x_pos(0.0f);
    std::optional<Array> x_neg;
    if (use_direct_embed) {
        x_pos = read_embedding_rows(*reader, *embed_meta, positive_ids);
        if (run_neg) {
            x_neg.emplace(read_embedding_rows(*reader, *embed_meta, *negative_ids));
        }
    } else {
        const auto pos_rows = static_cast<int>(positive_ids.size());
        x_pos = embed_fallback.embedding(
            Array(positive_ids.data(), {pos_rows}, mx::uint32),
            std::string(kTextRoot) + "embed_tokens");
        if (run_neg) {
            const auto neg_rows = static_cast<int>(negative_ids->size());
            x_neg.emplace(embed_fallback.embedding(
                Array(negative_ids->data(), {neg_rows}, mx::uint32),
                std::string(kTextRoot) + "embed_tokens"));
            mx::eval(x_pos, *x_neg);
        } else {
            mx::eval(x_pos);
        }
        embed_fallback.tensors.clear();
        mx::synchronize();
        mx::clear_cache();
    }

    const auto positions_pos = build_positions(static_cast<int>(positive_ids.size()));
    std::optional<Array> positions_neg;
    if (run_neg) {
        positions_neg.emplace(build_positions(static_cast<int>(negative_ids->size())));
    }
    const attention_detail::RotaryEmbedding rotary(false);

    // Kick off layer 0 before entering the loop so layer 1 prefetch never blocks layer 0.
    async_eval_layer(layers[0]);
    for (int i = 0; i < num_layers; ++i) {
        Weights lw = std::move(layers[static_cast<size_t>(i)]);
        if (i + 1 < num_layers) {
            async_eval_layer(layers[static_cast<size_t>(i + 1)]);
        }
        x_pos = run_layer(lw, x_pos, i, positions_pos, rotary);
        if (x_neg) {
            x_neg = run_layer(lw, *x_neg, i, *positions_neg, rotary);
            mx::eval(x_pos, *x_neg);
        } else {
            mx::eval(x_pos);
        }
        lw.tensors.clear();
        mx::synchronize();
        mx::clear_cache();
    }

    x_pos = centered_norm(final_norm, x_pos, std::string(kTextRoot) + "norm");
    if (x_neg) {
        x_neg = centered_norm(final_norm, *x_neg, std::string(kTextRoot) + "norm");
        mx::eval(x_pos, *x_neg);
    } else {
        mx::eval(x_pos);
    }
    final_norm.tensors.clear();
    vf::sync_current_thread_streams();
    mx::clear_cache();

    EncodedTextPair out;
    out.positive = std::move(x_pos);
    if (identical) {
        out.negative.emplace(out.positive);
    } else if (x_neg) {
        out.negative.emplace(std::move(*x_neg));
    }
    return out;
}

EncodedTextPair run_streaming_from_fd(int fd,
                                      const char* path,
                                      const std::optional<SafetensorsEmbedMeta>& embed_meta,
                                      std::span<const uint32_t> positive_ids,
                                      std::optional<std::span<const uint32_t>> negative_ids) {
    std::shared_ptr<vf::PinnedFdReader> reader;
    try {
        reader = std::make_shared<vf::PinnedFdReader>(fd, std::string(path), true);
    } catch (...) {
        ::close(fd);
        throw;
    }
    ::close(fd);
    auto [raw_tensors, metadata] = mx::load_safetensors(reader, mx::Device::cpu);
    (void)metadata;
    return run_streaming_with_reader(std::move(reader), raw_tensors, embed_meta, positive_ids, negative_ids);
}

} // namespace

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

Array encode(const Weights& w, std::span<const uint32_t> ids) {
    const std::string root(kTextRoot);
    const auto rows = static_cast<int>(ids.size());
    auto x = w.embedding(Array(ids.data(), {rows}, mx::uint32), root + "embed_tokens");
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
    const int fd = open_text_encoder_fd(path);
    SafetensorsHeaderSummary header;
    try {
        header = inspect_safetensors_header(fd, path);
    } catch (...) {
        ::close(fd);
        throw;
    }
    return run_streaming_from_fd(fd, path, header.embed_meta, positive_ids, negative_ids);
}

EncodedTextPair encode_text_file(const char* path,
                                 std::span<const uint32_t> positive_ids,
                                 std::optional<std::span<const uint32_t>> negative_ids,
                                 size_t resident_bytes) {
    const int fd = open_text_encoder_fd(path);
    SafetensorsHeaderSummary header;
    try {
        header = inspect_safetensors_header(fd, path);
    } catch (...) {
        ::close(fd);
        throw;
    }
    if (should_stream_text_encoder(
            header.text_weight_bytes, query_working_set_bytes(), host_memory_bytes(), resident_bytes)) {
        return run_streaming_from_fd(fd, path, header.embed_meta, positive_ids, negative_ids);
    }

    // Full-resident path on 32 GiB+ hosts: reuse open descriptor with uncached PinnedFdReader.
    std::shared_ptr<vf::PinnedFdReader> reader;
    try {
        reader = std::make_shared<vf::PinnedFdReader>(fd, std::string(path), /*force_nocache=*/true);
    } catch (...) {
        ::close(fd);
        throw;
    }
    ::close(fd);
    auto [raw_tensors, metadata] = mx::load_safetensors(std::move(reader), mx::Device::cpu);
    (void)metadata;
    Weights w;
    for (auto& [name, tensor] : raw_tensors) {
        if (name.starts_with(kTextRoot)) {
            w.tensors.emplace(name, std::move(tensor));
        }
    }
    raw_tensors.clear();

    EncodedTextPair out;
    out.positive = encode(w, positive_ids);
    if (negative_ids) {
        const bool identical = negative_ids->size() == positive_ids.size() &&
            std::equal(positive_ids.begin(), positive_ids.end(), negative_ids->begin());
        if (identical) {
            out.negative.emplace(out.positive);
            mx::eval(out.positive);
        } else {
            out.negative.emplace(encode(w, *negative_ids));
            mx::eval(out.positive, *out.negative);
        }
    } else {
        mx::eval(out.positive);
    }
    return out;
}

} // namespace vf::moss
