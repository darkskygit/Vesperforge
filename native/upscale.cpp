#include "upscale.hpp"
#include "metal_kernel.hpp"
#include "stream_sync.hpp"

#include <mlx/primitives.h>

#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <coroutine>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace vf::upscale {
namespace {

constexpr int kWhole = std::numeric_limits<int>::max() / 4;
thread_local uint64_t g_rrdb_pipe_steps = 0;
std::atomic<uint64_t> g_upscale_nearest2x_hits{0};
std::atomic<uint64_t> g_upscale_bias_lrelu_hits{0};
std::atomic<uint64_t> g_upscale_bias_scaled_residual_hits{0};

// Set VESPERFORGE_UPSCALE_FUSED=0 to disable fused Metal upsample, bias+lrelu
// and bias+scaled-residual kernels for A/B runs.
bool upscale_fused_enabled() {
    const char* value = std::getenv("VESPERFORGE_UPSCALE_FUSED");
    return !(value && value[0] == '0' && value[1] == '\0');
}

bool is_row_contiguous_upscale(const Array& a) {
    if (a.status() != Array::Status::unscheduled) {
        return a.flags().row_contiguous;
    }
    if (!a.has_primitive()) {
        return false;
    }
    const std::string_view op = a.primitive().name();
    if (op == "AsType" || op == "Copy" || op == "Reshape" || op == "Clip") {
        return a.inputs().size() == 1 && is_row_contiguous_upscale(a.inputs()[0]);
    }
    if (op == "Add" || op == "Multiply" || op == "Maximum" || op == "Minimum") {
        if (a.inputs().empty()) {
            return false;
        }
        for (const auto& raw_in : a.inputs()) {
            const Array& in = (raw_in.status() == Array::Status::unscheduled &&
                               raw_in.has_primitive() &&
                               std::string_view(raw_in.primitive().name()) == "Broadcast" &&
                               raw_in.inputs().size() == 1)
                                  ? raw_in.inputs()[0]
                                  : raw_in;
            if (in.size() == 1) {
                continue;
            }
            if (in.shape() == a.shape()) {
                if (!is_row_contiguous_upscale(in)) {
                    return false;
                }
            } else if (in.ndim() == 1 && a.ndim() >= 1 && in.shape(0) == a.shape(-1)) {
                if (!is_row_contiguous_upscale(in)) {
                    return false;
                }
            } else {
                return false;
            }
        }
        return true;
    }
    return op == "Convolution" || op == "CustomKernel" || op == "Compiled" ||
           op == "Concatenate" || op == "Pad" || op == "Full" || op == "Load";
}

bool upscale_fused_dtype(mx::Dtype dtype) noexcept {
    return dtype == mx::float16 || dtype == mx::bfloat16 || dtype == mx::float32;
}

inline constexpr auto kUpscalePackedHeader = R"metal(
template <typename U> struct UpscalePacked4;
template <> struct UpscalePacked4<half> {
    using v4 = packed_half4;
    using f4 = half4;
    static METAL_FUNC half qnan() { return as_type<half>(ushort(0x7e00u)); }
};
template <> struct UpscalePacked4<bfloat> {
    using v4 = packed_bfloat4;
    using f4 = bfloat4;
    static METAL_FUNC bfloat qnan() { return as_type<bfloat>(ushort(0x7fc0u)); }
};
template <> struct UpscalePacked4<float> {
    using v4 = packed_float4;
    using f4 = float4;
    static METAL_FUNC float qnan() { return as_type<float>(uint(0x7fc00000u)); }
};
template <typename U>
METAL_FUNC U vf_upscale_max(U a, U b) {
    if (metal::isnan(float(a)) || metal::isnan(float(b))) {
        return UpscalePacked4<U>::qnan();
    }
    return max(a, b);
}
METAL_FUNC half vf_upscale_clip_fp16(half s) {
    if (metal::isnan(float(s))) {
        return UpscalePacked4<half>::qnan();
    }
    return clamp(s, half(-65000.0h), half(65000.0h));
}
)metal";

inline constexpr auto kUpscaleNearest2xSrc = R"metal(
    using PT4 = typename UpscalePacked4<T>::v4;
    const size_t wc4 = size_t(thread_position_in_grid.x);
    const size_t y = size_t(thread_position_in_grid.y);
    const size_t c4_dim = size_t(C) >> 2;
    if (wc4 >= size_t(W) * c4_dim || y >= size_t(H)) return;
    const size_t x_col = wc4 / c4_dim;
    const size_t c4 = wc4 % c4_dim;
    const device PT4* src = (const device PT4*)x;
    device PT4* dst = (device PT4*)out;
    const PT4 v = src[(y * size_t(W) + x_col) * c4_dim + c4];
    const size_t row_stride4 = (size_t(W) * 2ul) * c4_dim;
    const size_t base0 = (y * 2ul) * row_stride4 + (x_col * 2ul) * c4_dim + c4;
    const size_t base1 = base0 + row_stride4;
    dst[base0] = v;
    dst[base0 + c4_dim] = v;
    dst[base1] = v;
    dst[base1 + c4_dim] = v;
)metal";

inline constexpr auto kUpscaleBiasLreluSrc = R"metal(
    #pragma clang fp contract(off)
    using PT4 = typename UpscalePacked4<T>::v4;
    using FT4 = typename UpscalePacked4<T>::f4;
    const size_t idx4 = size_t(thread_position_in_grid.x);
    const size_t c4_dim = size_t(C) >> 2;
    if (idx4 >= size_t(HW) * c4_dim) return;
    const size_t c4 = idx4 % c4_dim;
    const FT4 yv = FT4(((const device PT4*)y)[idx4]);
    const FT4 bv = FT4(((const device PT4*)bias)[c4]);
    const FT4 v = yv + bv;
    const FT4 scaled = v * T(slope);
    const FT4 res = FT4(vf_upscale_max(v.x, scaled.x), vf_upscale_max(v.y, scaled.y),
                        vf_upscale_max(v.z, scaled.z), vf_upscale_max(v.w, scaled.w));
    ((device PT4*)out)[idx4] = PT4(res);
)metal";

inline constexpr auto kUpscaleBiasScaledResidualSrc = R"metal(
    #pragma clang fp contract(off)
    using PT4 = typename UpscalePacked4<T>::v4;
    using FT4 = typename UpscalePacked4<T>::f4;
    const size_t idx4 = size_t(thread_position_in_grid.x);
    const size_t c4_dim = size_t(C) >> 2;
    if (idx4 >= size_t(HW) * c4_dim) return;
    const size_t c4 = idx4 % c4_dim;
    const FT4 xv = FT4(((const device PT4*)x)[idx4]);
    const FT4 yv = FT4(((const device PT4*)y)[idx4]);
    const FT4 bv = FT4(((const device PT4*)bias)[c4]);
    const FT4 added = yv + bv;
    const FT4 sum = xv + added * T(scale);
    if constexpr (CLIP_FP16 != 0) {
        const half4 hs = half4(sum);
        const half4 clamped = half4(vf_upscale_clip_fp16(hs.x), vf_upscale_clip_fp16(hs.y),
                                    vf_upscale_clip_fp16(hs.z), vf_upscale_clip_fp16(hs.w));
        ((device packed_half4*)out)[idx4] = packed_half4(clamped);
    } else {
        ((device PT4*)out)[idx4] = PT4(sum);
    }
)metal";

// Set VESPERFORGE_UPSCALE_PIPE=0 to disable 1-lag pipelined GPU evaluation
// for RRDB blocks, tiles and upsample head stages.
bool upscale_pipe_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const char* value = std::getenv("VESPERFORGE_UPSCALE_PIPE");
    return !(value && std::string_view(value) == "0");
}

void pipe_rrdb_step(std::optional<Array>& prev_root, const Array& cur) {
    vf::async_eval(cur);
    ++g_rrdb_pipe_steps;
    if (prev_root.has_value()) {
        mx::eval(*prev_root);
    }
    prev_root = cur;
}

void drain_rrdb_pipe(std::optional<Array>& prev_root, const Array& tail) {
    vf::async_eval(tail);
    if (prev_root.has_value()) {
        mx::eval(*prev_root);
        prev_root.reset();
    }
    mx::eval(tail);
}

Array scalar(float v, mx::Dtype dtype) {
    return Array(v, dtype);
}

Array lrelu(const Array& x, float slope) {
    return mx::maximum(x, mx::multiply(x, scalar(slope, x.dtype())));
}

int rows(const Array& x) {
    return x.shape(x.ndim() - 3);
}

int cols(const Array& x) {
    return x.shape(x.ndim() - 2);
}

int chans(const Array& x) {
    return x.shape(x.ndim() - 1);
}

// Slices rows [y0, y1) and cols [x0, x1) of a [1, H, W, C] map.
Array window(const Array& x, int y0, int y1, int x0, int x1) {
    return mx::slice(x, {0, y0, x0, 0}, {1, y1, x1, chans(x)});
}

Array crop(const Array& x, int k) {
    return window(x, k, rows(x) - k, k, cols(x) - k);
}

// Correlation with the kernels pre-flipped at load (see `load`). Going through
// the flipped convolution keeps MLX off its Winograd route (taken for 3x3,
// stride 1, C + O >= 256 on inputs of >= 4096 pixels): on MLX 0.32.5 / M5 that
// route is off by up to ~0.15 absolute (FP32 and FP16) against the CPU
// reference, and since it depends on the spatial extent it would also make
// tiled and whole-image runs disagree. The flipped implicit-GEMM route is
// within FP rounding of the CPU result and independent of the tile shape.
// Likewise, input channel counts other than 1..4 that are not a multiple of 16
// (the 12-channel `conv_first` after pixel_unshuffle) take a reduced-precision
// route (~1.6e-3 off in FP32) on inputs below ~16x16 pixels, i.e. on edge
// tiles only; such kernels are zero-padded to a multiple of 16 at load and the
// input gets matching zero channels, which leaves the result exact.
Array conv_no_bias(const Model& m, const Array& x, const std::string& p, int pad, int stride = 1) {
    const auto& w = m.get(p + ".weight");
    auto in = x;
    if (chans(x) < w.shape(3)) {
        in = mx::pad(x, {{0, 0}, {0, 0}, {0, 0}, {0, w.shape(3) - chans(x)}});
    }
    return mx::conv_general(in, w, {stride, stride}, {pad, pad}, {pad, pad}, {1, 1}, {1, 1}, 1,
                            /*flip=*/true);
}

Array conv(const Model& m, const Array& x, const std::string& p, int pad, int stride = 1) {
    return mx::add(conv_no_bias(m, x, p, pad, stride), m.get(p + ".bias"));
}

Array conv_t(const Model& m, const Array& x, const std::string& p, int stride, int pad) {
    return mx::add(conv_transpose_torch(x, m.get(p + ".weight"), stride, pad), m.get(p + ".bias"));
}

Array nearest(const Array& x, int s) {
    if (s == 2) {
        return nearest_upsample_2x(x);
    }
    return mx::repeat(mx::repeat(x, s, x.ndim() - 3), s, x.ndim() - 2);
}

// Total reflect index (period 2N-2) defined for any non-empty axis.
std::vector<int32_t> reflect_index(int n, int before, int after) {
    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(n + before + after));
    for (int i = -before; i < n + after; ++i) {
        if (n == 1) {
            out.push_back(0);
            continue;
        }
        const int p = 2 * n - 2;
        const int t = ((i % p) + p) % p;
        out.push_back(std::min(t, p - t));
    }
    return out;
}

Array index_array(const std::vector<int32_t>& v) {
    return Array(v.begin(), {static_cast<int>(v.size())}, mx::int32);
}

// Each suspension follows a completed tile, or under GPU RRDB 1-lag pipelining
// a submitted tile whose evaluation drains on the next resume or at stage end.
// Resuming and destroying the coroutine both run on the calling thread.
class TileRun {
public:
    struct promise_type {
        std::optional<Array> output;
        std::exception_ptr error;

        TileRun get_return_object() { return TileRun(Handle::from_promise(*this)); }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        std::suspend_always yield_value(std::nullptr_t) noexcept { return {}; }
        void return_value(Array value) { output.emplace(std::move(value)); }
        void unhandled_exception() noexcept { error = std::current_exception(); }
    };
    using Handle = std::coroutine_handle<promise_type>;

    TileRun(TileRun&& other) noexcept : handle_(std::exchange(other.handle_, {})) {}
    ~TileRun() {
        if (handle_) {
            handle_.destroy();
        }
    }

    bool step() {
        if (!handle_.done()) {
            handle_.resume();
        }
        if (handle_.promise().error) {
            std::rethrow_exception(handle_.promise().error);
        }
        return handle_.done();
    }

    Array take() {
        auto& output = handle_.promise().output;
        if (!handle_.done() || !output) {
            throw std::runtime_error("upscale output is unavailable");
        }
        auto value = std::move(*output);
        output.reset();
        return value;
    }

private:
    explicit TileRun(Handle handle) : handle_(handle) {}
    Handle handle_;
};

std::vector<int> starts(int n, int tile) {
    std::vector<int> out;
    for (int s = 0; s < n; s += tile) {
        out.push_back(s);
    }
    return out;
}

// Applies `fn` tile by tile over a [1, H, W, C] map. `fn(crop, y0, x0)` gets
// the core tile grown by `halo` (clamped at the image border, where the
// network's own zero padding applies) and returns its output at `scale`; only
// the core of that output is kept. Exact whenever halo >= receptive radius.
template <class F>
TileRun tiled(const Array& in, int halo, int scale, int tile, F fn,
              std::optional<Array>* pipe_prev = nullptr) {
    const int h = rows(in);
    const int w = cols(in);
    tile = std::max(1, tile);
    std::vector<Array> out_rows;
    for (int y0 : starts(h, tile)) {
        const int y1 = std::min(h, y0 + tile);
        const int ey0 = std::max(0, y0 - halo);
        const int ey1 = std::min(h, y1 + halo);
        std::vector<Array> out_cols;
        for (int x0 : starts(w, tile)) {
            const int x1 = std::min(w, x0 + tile);
            const int ex0 = std::max(0, x0 - halo);
            const int ex1 = std::min(w, x1 + halo);
            auto out = fn(window(in, ey0, ey1, ex0, ex1), ey0, ex0);
            if (rows(out) != scale * (ey1 - ey0) || cols(out) != scale * (ex1 - ex0)) {
                throw std::runtime_error("upscale tile produced an unexpected shape");
            }
            auto core = mx::contiguous(window(out, scale * (y0 - ey0), scale * (y1 - ey0),
                                              scale * (x0 - ex0), scale * (x1 - ex0)));
            if (pipe_prev) {
                pipe_rrdb_step(*pipe_prev, core);
            } else {
                mx::eval(core);
            }
            out_cols.push_back(std::move(core));
            co_yield nullptr;
        }
        out_rows.push_back(out_cols.size() == 1 ? out_cols[0] : mx::concatenate(out_cols, 2));
    }
    auto out = out_rows.size() == 1 ? out_rows[0] : mx::concatenate(out_rows, 1);
    if (pipe_prev) {
        drain_rrdb_pipe(*pipe_prev, out);
    } else {
        mx::eval(out);
    }
    co_return out;
}

Array finite_guard(const Array& x) {
    // FP16 activations: keep residual sums finite instead of overflowing to inf.
    if (x.dtype() != mx::float16) {
        return x;
    }
    return mx::clip(x, scalar(-65000.0f, x.dtype()), scalar(65000.0f, x.dtype()));
}

// ------------------------------------------------------------------ RRDBNet

Array rrdb_lrelu(const Array& x) {
    if (mx::default_device() != mx::Device::gpu) {
        return lrelu(x, 0.2f);
    }
    static const auto compiled = mx::compile([](const std::vector<Array>& input) {
        return std::vector{mx::maximum(input[0], mx::multiply(input[0], input[1]))};
    }, true);
    return compiled({x, scalar(0.2f, x.dtype())})[0];
}

Array rdb(const Model& m, const Array& x, const std::string& p) {
    std::vector<Array> v{x};
    for (int j = 1; j <= 4; ++j) {
        const auto cp = p + ".conv" + std::to_string(j);
        v.push_back(bias_lrelu_fused(conv_no_bias(m, mx::concatenate(v, 3), cp, 1),
                                     m.get(cp + ".bias"), 0.2f));
    }
    const auto c5p = p + ".conv5";
    return bias_scaled_residual_fused(x, conv_no_bias(m, mx::concatenate(v, 3), c5p, 1),
                                      m.get(c5p + ".bias"), 0.2f, false);
}

Array rrdb(const Model& m, const Array& x, int b) {
    const auto p = "body." + std::to_string(b);
    auto y = rdb(m, rdb(m, rdb(m, x, p + ".rdb1"), p + ".rdb2"), p + ".rdb3");
    return finite_guard(mx::add(x, mx::multiply(y, scalar(0.2f, y.dtype()))));
}

Array rrdb_head(const Model& m, const Array& trunk, std::optional<Array>* pipe_prev = nullptr) {
    auto y = bias_lrelu_fused(conv_no_bias(m, nearest(trunk, 2), "conv_up1", 1),
                              m.get("conv_up1.bias"), 0.2f);
    if (pipe_prev) {
        pipe_rrdb_step(*pipe_prev, y);
    }
    y = bias_lrelu_fused(conv_no_bias(m, nearest(y, 2), "conv_up2", 1),
                         m.get("conv_up2.bias"), 0.2f);
    if (pipe_prev) {
        pipe_rrdb_step(*pipe_prev, y);
    }
    y = bias_lrelu_fused(conv_no_bias(m, y, "conv_hr", 1),
                         m.get("conv_hr.bias"), 0.2f);
    if (pipe_prev) {
        pipe_rrdb_step(*pipe_prev, y);
    }
    return conv(m, y, "conv_last", 1);
}

Array rrdb_full(const Model& m, const Array& x, std::optional<Array>* pipe_prev = nullptr) {
    auto feat = conv(m, x, "conv_first", 1);
    auto body = feat;
    for (int b = 0; b < m.desc.blocks; ++b) {
        body = rrdb(m, body, b);
        if (pipe_prev) {
            pipe_rrdb_step(*pipe_prev, body);
        } else {
            mx::eval(body);
        }
    }
    auto trunk = finite_guard(mx::add(feat, conv(m, body, "conv_body", 1)));
    return rrdb_head(m, trunk, pipe_prev);
}

// Receptive radius on the RRDB feature grid: conv_first (1) + 15 per block +
// conv_body (1) + head (2 feature pixels covers nearest/conv chains at 2x, 4x).
int rrdb_feature_halo(int blocks) {
    return 15 * blocks + 4;
}

TileRun run_rrdb(RunStats& stats, const Model& m, Array image, RunOptions o) {
    const int u = m.desc.unshuffle;
    const int h = rows(image);
    const int w = cols(image);
    auto x = mx::astype(image, m.dtype);
    if (u > 1) {
        x = reflect_pad(x, 0, 0, (u - h % u) % u, (u - w % u) % u);
        x = pixel_unshuffle(x, u);
    }
    const int tile = o.tiling == Tiling::whole ? kWhole : std::max(1, o.tile / u);
    const bool use_pipe = upscale_pipe_enabled();
    Array out = x;
    if (o.tiling == Tiling::whole) {
        stats.halo = 0;
        if (use_pipe) {
            std::optional<Array> prev;
            out = rrdb_full(m, x, &prev);
            drain_rrdb_pipe(prev, out);
        } else {
            out = rrdb_full(m, x);
            mx::eval(out);
        }
        co_yield nullptr;
    } else if (o.tiling == Tiling::halo) {
        const int halo = std::max(0, (o.halo + u - 1) / u);
        stats.halo = int64_t{halo} * u;
        std::optional<Array> prev;
        std::optional<Array>* pipe_ptr = use_pipe ? &prev : nullptr;
        auto tiles = tiled(x, halo, 4, tile,
                           [&](const Array& c, int, int) { return rrdb_full(m, c, pipe_ptr); }, pipe_ptr);
        while (!tiles.step()) {
            co_yield nullptr;
        }
        out = tiles.take();
    } else {
        // Exact: synchronise the full feature map after every stage so each
        // stage only needs its own receptive radius (1, 15 per RRDB, 1, 2).
        stats.halo = int64_t{rrdb_feature_halo(m.desc.blocks)} * u;
        std::optional<Array> prev;
        std::optional<Array>* pipe_ptr = use_pipe ? &prev : nullptr;
        auto first = tiled(x, 1, 1, tile,
                           [&](const Array& c, int, int) { return conv(m, c, "conv_first", 1); }, pipe_ptr);
        while (!first.step()) {
            co_yield nullptr;
        }
        auto feat = first.take();
        auto body = feat;
        for (int b = 0; b < m.desc.blocks; ++b) {
            auto block = tiled(body, 15, 1, tile,
                               [&](const Array& c, int, int) { return rrdb(m, c, b); }, pipe_ptr);
            while (!block.step()) {
                co_yield nullptr;
            }
            body = block.take();
        }
        auto trunk_tiles = tiled(body, 1, 1, tile, [&](const Array& c, int y0, int x0) {
            auto skip = window(feat, y0, y0 + rows(c), x0, x0 + cols(c));
            return finite_guard(mx::add(skip, conv(m, c, "conv_body", 1)));
        }, pipe_ptr);
        while (!trunk_tiles.step()) {
            co_yield nullptr;
        }
        auto trunk = trunk_tiles.take();
        auto head = tiled(trunk, 2, 4, tile,
                          [&](const Array& c, int, int) { return rrdb_head(m, c, pipe_ptr); }, pipe_ptr);
        while (!head.step()) {
            co_yield nullptr;
        }
        out = head.take();
    }
    out = window(mx::astype(out, mx::float32), 0, (4 / u) * h, 0, (4 / u) * w);
    co_return out;
}

// ---------------------------------------------------------- SRVGGNetCompact

Array compact_bias_prelu(const Array& y, const Array& bias, const Array& slope) {
    if (mx::default_device() != mx::Device::gpu) {
        auto v = mx::add(y, bias);
        auto zero = scalar(0.0f, v.dtype());
        return mx::add(mx::maximum(v, zero), mx::multiply(slope, mx::minimum(v, zero)));
    }
    static const auto compiled = mx::compile([](const std::vector<Array>& input) {
        auto v = mx::add(input[0], input[1]);
        auto zero = input[3];
        return std::vector{mx::add(mx::maximum(v, zero), mx::multiply(input[2], mx::minimum(v, zero)))};
    }, true);
    return compiled({y, bias, slope, scalar(0.0f, y.dtype())})[0];
}

Array compact_full(const Model& m, const Array& x) {
    const int convs = m.desc.blocks;
    auto y = x;
    for (int i = 0; i <= convs; ++i) {
        const auto cp = "body." + std::to_string(2 * i);
        const auto& a = m.get("body." + std::to_string(2 * i + 1) + ".weight");
        y = compact_bias_prelu(conv_no_bias(m, y, cp, 1), m.get(cp + ".bias"), a);
        if ((i + 1) % 4 == 0) {
            mx::eval(y);
        }
    }
    y = conv(m, y, "body." + std::to_string(2 * convs + 2), 1);
    y = pixel_shuffle(y, m.desc.scale);
    return mx::add(y, nearest(x, m.desc.scale));
}

TileRun run_compact(RunStats& stats, const Model& m, Array image, RunOptions o) {
    auto x = mx::astype(image, m.dtype);
    const int s = m.desc.scale;
    Array out = x;
    if (o.tiling == Tiling::whole) {
        out = compact_full(m, x);
        mx::eval(out);
        co_yield nullptr;
    } else {
        const int halo = o.tiling == Tiling::exact ? m.desc.blocks + 2 : std::max(0, o.halo);
        stats.halo = halo;
        auto tiles = tiled(x, halo, s, o.tile, [&](const Array& c, int, int) { return compact_full(m, c); });
        while (!tiles.step()) {
            co_yield nullptr;
        }
        out = tiles.take();
    }
    co_return mx::astype(out, mx::float32);
}

// ------------------------------------------------------------- Real-CUGAN

Array cugan_lrelu(const Array& x) {
    if (mx::default_device() != mx::Device::gpu) {
        return lrelu(x, 0.1f);
    }
    static const auto compiled = mx::compile([](const std::vector<Array>& input) {
        return std::vector{mx::maximum(input[0], mx::multiply(input[0], input[1]))};
    }, true);
    return compiled({x, scalar(0.1f, x.dtype())})[0];
}

Array cugan_finish_4x(const Array& y, const Array& base_up, bool pro) {
    if (mx::default_device() != mx::Device::gpu) {
        auto v = mx::add(mx::astype(y, mx::float32), mx::astype(base_up, mx::float32));
        if (pro) {
            v = mx::divide(mx::subtract(v, scalar(0.15f, mx::float32)), scalar(0.7f, mx::float32));
        }
        return v;
    }
    if (pro) {
        static const auto compiled = mx::compile([](const std::vector<Array>& input) {
            auto v = mx::add(mx::astype(input[0], mx::float32), mx::astype(input[1], mx::float32));
            return std::vector{mx::divide(mx::subtract(v, input[2]), input[3])};
        }, true);
        return compiled({y, base_up, scalar(0.15f, mx::float32), scalar(0.7f, mx::float32)})[0];
    }
    static const auto compiled = mx::compile([](const std::vector<Array>& input) {
        return std::vector{mx::add(mx::astype(input[0], mx::float32), mx::astype(input[1], mx::float32))};
    }, true);
    return compiled({y, base_up})[0];
}

struct Cugan {
    const Model& m;
    int stop = -1;  // capture the pre-SE feature of this barrier and stop
    bool inline_means = false;
    std::array<std::optional<Array>, 4> means;
    std::optional<Array> captured;

    // Returns false when the forward pass must stop at barrier `k`.
    bool se(int k, Array& z, const std::string& p) {
        if (stop == k) {
            captured = z;
            return false;
        }
        const Array mean = inline_means ? mx::mean(mx::astype(z, mx::float32), {0, 1, 2}) : *means[k];
        auto v = mx::reshape(mean, {1, -1});
        auto hdn = mx::maximum(mx::add(mx::matmul(v, mx::transpose(m.get(p + ".conv1.weight"))),
                                       m.get(p + ".conv1.bias")),
                               scalar(0.0f, mx::float32));
        auto gate = mx::sigmoid(
            mx::add(mx::matmul(hdn, mx::transpose(m.get(p + ".conv2.weight"))), m.get(p + ".conv2.bias")));
        z = mx::multiply(z, mx::astype(gate, z.dtype()));
        return true;
    }

    Array unet_conv(const Array& x, const std::string& p) {
        auto y = cugan_lrelu(conv(m, x, p + ".conv.0", 0));
        return cugan_lrelu(conv(m, y, p + ".conv.2", 0));
    }

    std::optional<Array> unet1(const Array& x) {
        const int s = m.desc.scale;
        auto x1 = unet_conv(x, "unet1.conv1");
        auto x2 = cugan_lrelu(conv(m, x1, "unet1.conv1_down", 0, 2));
        x2 = unet_conv(x2, "unet1.conv2");
        if (!se(0, x2, "unet1.conv2.seblock")) {
            return std::nullopt;
        }
        x2 = cugan_lrelu(conv_t(m, x2, "unet1.conv2_up", 2, 0));
        auto x3 = cugan_lrelu(conv(m, mx::add(crop(x1, 4), x2), "unet1.conv3", 0));
        return s == 3 ? conv_t(m, x3, "unet1.conv_bottom", 3, 2) : conv_t(m, x3, "unet1.conv_bottom", 2, 3);
    }

    std::optional<Array> unet2(const Array& x) {
        auto x1 = unet_conv(x, "unet2.conv1");
        auto x2 = cugan_lrelu(conv(m, x1, "unet2.conv1_down", 0, 2));
        x2 = unet_conv(x2, "unet2.conv2");
        if (!se(1, x2, "unet2.conv2.seblock")) {
            return std::nullopt;
        }
        auto x3 = cugan_lrelu(conv(m, x2, "unet2.conv2_down", 0, 2));
        x3 = unet_conv(x3, "unet2.conv3");
        if (!se(2, x3, "unet2.conv3.seblock")) {
            return std::nullopt;
        }
        x3 = cugan_lrelu(conv_t(m, x3, "unet2.conv3_up", 2, 0));
        auto x4 = unet_conv(mx::add(crop(x2, 4), x3), "unet2.conv4");
        if (!se(3, x4, "unet2.conv4.seblock")) {
            return std::nullopt;
        }
        x4 = cugan_lrelu(conv_t(m, x4, "unet2.conv4_up", 2, 0));
        auto x5 = cugan_lrelu(conv(m, mx::add(crop(x1, 16), x4), "unet2.conv5", 0));
        return conv(m, x5, "unet2.conv_bottom", 0);
    }

    // From the UNet1 output to the network output (before the 4x residual).
    std::optional<Array> tail(const Array& u1) {
        auto x0 = unet2(u1);
        if (!x0) {
            return std::nullopt;
        }
        auto y = mx::add(*x0, crop(u1, 20));
        if (m.desc.scale == 4) {
            y = crop(conv(m, y, "conv_final", 0), 1);
            y = pixel_shuffle(y, 2);
        }
        return y;
    }
};

struct CuganGeometry {
    int align;
    int pad;
    int t;  // UNet1 output grid factor
};

CuganGeometry cugan_geometry(int scale) {
    switch (scale) {
    case 2:
        return {2, 18, 2};
    case 3:
        return {4, 14, 3};
    case 4:
        return {2, 19, 2};
    default:
        throw std::runtime_error("Real-CUGAN supports 2x, 3x and 4x");
    }
}

// Feature-grid offset of barrier k for an input offset aligned to `align`.
int barrier_offset(int k, int t, int input) {
    switch (k) {
    case 0:
        return input / 2;
    case 1:
        return t * input / 2;
    case 2:
        return t * input / 4;
    default:
        return t * input / 2;
    }
}

TileRun run_cugan(RunStats& stats, const Model& m, Array image, RunOptions o) {
    const int s = m.desc.scale;
    const auto g = cugan_geometry(s);
    const int h = rows(image);
    const int w = cols(image);
    auto x = mx::astype(image, mx::float32);
    if (m.desc.pro) {
        x = mx::add(mx::multiply(x, scalar(0.7f, mx::float32)), scalar(0.15f, mx::float32));
    }
    const int qh = g.align * ((h + g.align - 1) / g.align);
    const int qw = g.align * ((w + g.align - 1) / g.align);
    auto xp = mx::astype(reflect_pad(x, g.pad, g.pad, g.pad + qh - h, g.pad + qw - w), m.dtype);
    mx::eval(xp);
    stats.halo = g.pad;

    auto finish = [&](Array y, int y0, int y1, int x0, int x1) {
        if (s == 4) {
            auto base = window(xp, g.pad + y0, g.pad + y1, g.pad + x0, g.pad + x1);
            return cugan_finish_4x(y, nearest(base, 4), m.desc.pro);
        }
        y = mx::astype(y, mx::float32);
        if (m.desc.pro) {
            y = mx::divide(mx::subtract(y, scalar(0.15f, mx::float32)), scalar(0.7f, mx::float32));
        }
        return y;
    };

    int tile = o.tiling == Tiling::whole ? kWhole : std::max(g.align, (o.tile / g.align) * g.align);
    const auto ys = starts(qh, tile);
    const auto xs = starts(qw, tile);
    const int r2 = 2 * g.pad;
    auto input_tile = [&](size_t i, size_t j) {
        const int y0 = ys[i];
        const int y1 = std::min(qh, y0 + tile);
        const int x0 = xs[j];
        const int x1 = std::min(qw, x0 + tile);
        return window(xp, y0, y1 + r2, x0, x1 + r2);
    };

    Cugan net{m, -1, false, {}, std::nullopt};
    if (ys.size() == 1 && xs.size() == 1) {
        // One tile covers the image: single pass with inline global means.
        net.inline_means = true;
        auto u1 = net.unet1(xp);
        auto y = finish(*net.tail(*u1), 0, qh, 0, qw);
        mx::eval(y);
        co_yield nullptr;
        co_return window(y, 0, s * h, 0, s * w);
    }

    // Four global SE barriers. Each tile owns the feature rectangle from its
    // own origin to the next tile's origin (the last tile reaches the layer
    // end), so the accumulated sums cover every whole-image feature exactly
    // once; recomputed prefixes use the means of earlier barriers.
    const size_t n_tiles = ys.size() * xs.size();
    std::vector<std::optional<Array>> u1_cache(n_tiles);
    size_t cached_bytes = 0;
    constexpr size_t kCacheBudget = size_t{768} << 20;
    for (int k = 0; k < 4; ++k) {
        std::vector<double> sums;
        double count = 0;
        net.stop = k;
        for (size_t i = 0; i < ys.size(); ++i) {
            for (size_t j = 0; j < xs.size(); ++j) {
                const size_t id = i * xs.size() + j;
                net.captured.reset();
                if (k == 0) {
                    net.unet1(input_tile(i, j));
                } else {
                    Array u1 = u1_cache[id] ? *u1_cache[id] : *net.unet1(input_tile(i, j));
                    if (!u1_cache[id]) {
                        mx::eval(u1);
                        if (cached_bytes + u1.nbytes() <= kCacheBudget) {
                            cached_bytes += u1.nbytes();
                            u1_cache[id] = u1;
                        }
                    }
                    net.tail(u1);
                }
                if (!net.captured) {
                    throw std::runtime_error("SE barrier was not reached");
                }
                const auto& z = *net.captured;
                const int oy = barrier_offset(k, g.t, ys[i]);
                const int ox = barrier_offset(k, g.t, xs[j]);
                const int ly = i + 1 < ys.size() ? barrier_offset(k, g.t, ys[i + 1]) - oy : rows(z);
                const int lx = j + 1 < xs.size() ? barrier_offset(k, g.t, xs[j + 1]) - ox : cols(z);
                if (ly > rows(z) || lx > cols(z) || ly <= 0 || lx <= 0) {
                    throw std::runtime_error("SE ownership exceeds the tile feature map");
                }
                auto part = mx::sum(mx::astype(window(z, 0, ly, 0, lx), mx::float32), {0, 1, 2});
                mx::eval(part);
                const float* p = part.data<float>();
                if (sums.empty()) {
                    sums.assign(static_cast<size_t>(part.size()), 0.0);
                }
                for (size_t c = 0; c < sums.size(); ++c) {
                    sums[c] += p[c];
                }
                count += double(ly) * double(lx);
                co_yield nullptr;
            }
        }
        std::vector<float> mean(sums.size());
        for (size_t c = 0; c < sums.size(); ++c) {
            mean[c] = static_cast<float>(sums[c] / count);
        }
        net.means[k] = Array(mean.begin(), {static_cast<int>(mean.size())}, mx::float32);
        ++stats.se_barriers;
    }

    net.stop = -1;
    std::vector<Array> out_rows;
    for (size_t i = 0; i < ys.size(); ++i) {
        std::vector<Array> out_cols;
        for (size_t j = 0; j < xs.size(); ++j) {
            const size_t id = i * xs.size() + j;
            const Array u1 = u1_cache[id] ? *u1_cache[id] : *net.unet1(input_tile(i, j));
            const int y0 = ys[i];
            const int y1 = std::min(qh, y0 + tile);
            const int x0 = xs[j];
            const int x1 = std::min(qw, x0 + tile);
            auto y = finish(*net.tail(u1), y0, y1, x0, x1);
            if (rows(y) != s * (y1 - y0) || cols(y) != s * (x1 - x0)) {
                throw std::runtime_error("Real-CUGAN tile produced an unexpected shape");
            }
            mx::eval(y);
            u1_cache[id].reset();
            out_cols.push_back(std::move(y));
            co_yield nullptr;
        }
        out_rows.push_back(out_cols.size() == 1 ? out_cols[0] : mx::concatenate(out_cols, 2));
    }
    auto out = out_rows.size() == 1 ? out_rows[0] : mx::concatenate(out_rows, 1);
    out = window(out, 0, s * h, 0, s * w);
    mx::eval(out);
    co_return out;
}

// ------------------------------------------------------------------ loading

struct Expect {
    std::string name;
    int rank;
};

std::vector<Expect> expected_keys(const ModelDesc& d) {
    std::vector<Expect> out;
    auto conv_pair = [&](const std::string& p) {
        out.push_back({p + ".weight", 4});
        out.push_back({p + ".bias", 1});
    };
    switch (d.arch) {
    case Arch::rrdb:
        conv_pair("conv_first");
        for (int b = 0; b < d.blocks; ++b) {
            for (int q = 1; q <= 3; ++q) {
                for (int j = 1; j <= 5; ++j) {
                    conv_pair("body." + std::to_string(b) + ".rdb" + std::to_string(q) + ".conv" + std::to_string(j));
                }
            }
        }
        for (const char* p : {"conv_body", "conv_up1", "conv_up2", "conv_hr", "conv_last"}) {
            conv_pair(p);
        }
        break;
    case Arch::compact:
        for (int i = 0; i <= d.blocks; ++i) {
            conv_pair("body." + std::to_string(2 * i));
            out.push_back({"body." + std::to_string(2 * i + 1) + ".weight", 1});
        }
        conv_pair("body." + std::to_string(2 * d.blocks + 2));
        break;
    case Arch::cugan:
        for (const char* p : {"unet1.conv1.conv.0", "unet1.conv1.conv.2", "unet1.conv1_down", "unet1.conv2.conv.0",
                              "unet1.conv2.conv.2", "unet1.conv2.seblock.conv1", "unet1.conv2.seblock.conv2",
                              "unet1.conv2_up", "unet1.conv3", "unet1.conv_bottom", "unet2.conv1.conv.0",
                              "unet2.conv1.conv.2", "unet2.conv1_down", "unet2.conv2.conv.0", "unet2.conv2.conv.2",
                              "unet2.conv2.seblock.conv1", "unet2.conv2.seblock.conv2", "unet2.conv2_down",
                              "unet2.conv3.conv.0", "unet2.conv3.conv.2", "unet2.conv3.seblock.conv1",
                              "unet2.conv3.seblock.conv2", "unet2.conv3_up", "unet2.conv4.conv.0",
                              "unet2.conv4.conv.2", "unet2.conv4.seblock.conv1", "unet2.conv4.seblock.conv2",
                              "unet2.conv4_up", "unet2.conv5", "unet2.conv_bottom"}) {
            conv_pair(p);
        }
        if (d.scale == 4) {
            conv_pair("conv_final");
        }
        break;
    }
    return out;
}

bool is_transposed(const std::string& name) {
    static const std::unordered_set<std::string> names{"unet1.conv2_up.weight", "unet1.conv_bottom.weight",
                                                       "unet2.conv3_up.weight", "unet2.conv4_up.weight"};
    return names.contains(name);
}

void copy_error(const char* message, char* error, size_t capacity) {
    if (error && capacity) {
        std::snprintf(error, capacity, "%s", message);
    }
}

uint64_t rrdb_pipe_step_count() noexcept {
    return g_rrdb_pipe_steps;
}

}  // namespace

const Array& Model::get(const std::string& name) const {
    auto it = w.find(name);
    if (it == w.end()) {
        throw std::runtime_error("missing upscale tensor " + name);
    }
    return it->second;
}

UpscaleFusedHitCounts upscale_fused_hit_counts() noexcept {
    return UpscaleFusedHitCounts{
        .nearest2x = g_upscale_nearest2x_hits.load(std::memory_order_relaxed),
        .bias_lrelu = g_upscale_bias_lrelu_hits.load(std::memory_order_relaxed),
        .bias_scaled_residual = g_upscale_bias_scaled_residual_hits.load(std::memory_order_relaxed),
    };
}

void reset_upscale_fused_hit_counts() noexcept {
    g_upscale_nearest2x_hits.store(0, std::memory_order_relaxed);
    g_upscale_bias_lrelu_hits.store(0, std::memory_order_relaxed);
    g_upscale_bias_scaled_residual_hits.store(0, std::memory_order_relaxed);
}

Array nearest_upsample_2x(const Array& x) {
    const bool shape_ok = x.ndim() == 4 && x.shape(0) == 1 && x.shape(1) > 0 && x.shape(2) > 0 &&
                          x.shape(1) <= std::numeric_limits<int>::max() / 2 &&
                          x.shape(2) <= std::numeric_limits<int>::max() / 2 &&
                          x.shape(3) >= 4 && (x.shape(3) % 4 == 0) && x.size() >= 8 &&
                          upscale_fused_dtype(x.dtype()) &&
                          is_row_contiguous_upscale(x) &&
                          static_cast<int64_t>(x.shape(2)) * static_cast<int64_t>(x.shape(3) / 4) <=
                              static_cast<int64_t>(std::numeric_limits<int>::max()) &&
                          mx::default_device() == mx::Device::gpu;
    if (shape_ok && upscale_fused_enabled()) {
        g_upscale_nearest2x_hits.fetch_add(1, std::memory_order_relaxed);
        const int h = x.shape(1);
        const int w = x.shape(2);
        const int c = x.shape(3);
        static const auto kernel = vf::metal_kernel(
            "vf_upscale_nearest2x",
            {"x"},
            {"out"},
            kUpscaleNearest2xSrc,
            kUpscalePackedHeader,
            true);
        return kernel(
            {x},
            {{1, h * 2, w * 2, c}},
            {x.dtype()},
            {w * (c / 4), h, 1},
            {128, 1, 1},
            {{"T", x.dtype()}, {"H", h}, {"W", w}, {"C", c}},
            std::nullopt,
            false,
            {})[0];
    }
    return mx::repeat(mx::repeat(x, 2, x.ndim() - 3), 2, x.ndim() - 2);
}

Array bias_lrelu_fused(const Array& y, const Array& bias, float slope) {
    const bool shape_ok = y.ndim() == 4 && y.shape(0) == 1 && y.shape(1) > 0 && y.shape(2) > 0 &&
                          y.shape(3) >= 8 && (y.shape(3) % 4 == 0) &&
                          bias.ndim() == 1 && bias.shape(0) == y.shape(3) &&
                          y.dtype() == bias.dtype() && upscale_fused_dtype(y.dtype()) &&
                          is_row_contiguous_upscale(y) && is_row_contiguous_upscale(bias) &&
                          static_cast<int64_t>(y.shape(1)) * static_cast<int64_t>(y.shape(2)) *
                                  static_cast<int64_t>(y.shape(3) / 4) <=
                              static_cast<int64_t>(std::numeric_limits<int>::max()) &&
                          mx::default_device() == mx::Device::gpu;
    if (shape_ok && upscale_fused_enabled()) {
        g_upscale_bias_lrelu_hits.fetch_add(1, std::memory_order_relaxed);
        const int hw = y.shape(1) * y.shape(2);
        const int c = y.shape(3);
        const int total4 = hw * (c / 4);
        static const auto kernel = vf::metal_kernel(
            "vf_upscale_bias_lrelu",
            {"y", "bias", "slope"},
            {"out"},
            kUpscaleBiasLreluSrc,
            kUpscalePackedHeader,
            true);
        return kernel(
            {y, bias, scalar(slope, y.dtype())},
            {y.shape()},
            {y.dtype()},
            {total4, 1, 1},
            {256, 1, 1},
            {{"T", y.dtype()}, {"HW", hw}, {"C", c}},
            std::nullopt,
            false,
            {})[0];
    }
    auto added = mx::add(y, bias);
    if (slope == 0.2f) {
        return rrdb_lrelu(added);
    }
    if (slope == 0.1f) {
        return cugan_lrelu(added);
    }
    return lrelu(added, slope);
}

Array bias_scaled_residual_fused(const Array& x, const Array& y, const Array& bias,
                                 float scale, bool clip_fp16) {
    const bool shape_ok = x.ndim() == 4 && y.ndim() == 4 && x.shape() == y.shape() &&
                          x.shape(0) == 1 && x.shape(1) > 0 && x.shape(2) > 0 &&
                          x.shape(3) >= 8 && (x.shape(3) % 4 == 0) &&
                          bias.ndim() == 1 && bias.shape(0) == x.shape(3) &&
                          x.dtype() == y.dtype() && x.dtype() == bias.dtype() &&
                          upscale_fused_dtype(x.dtype()) &&
                          is_row_contiguous_upscale(x) && is_row_contiguous_upscale(y) &&
                          is_row_contiguous_upscale(bias) &&
                          static_cast<int64_t>(x.shape(1)) * static_cast<int64_t>(x.shape(2)) *
                                  static_cast<int64_t>(x.shape(3) / 4) <=
                              static_cast<int64_t>(std::numeric_limits<int>::max()) &&
                          mx::default_device() == mx::Device::gpu;
    if (shape_ok && upscale_fused_enabled()) {
        g_upscale_bias_scaled_residual_hits.fetch_add(1, std::memory_order_relaxed);
        const int hw = x.shape(1) * x.shape(2);
        const int c = x.shape(3);
        const int total4 = hw * (c / 4);
        const int do_clip = (clip_fp16 && x.dtype() == mx::float16) ? 1 : 0;
        static const auto kernel = vf::metal_kernel(
            "vf_upscale_bias_scaled_residual",
            {"x", "y", "bias", "scale"},
            {"out"},
            kUpscaleBiasScaledResidualSrc,
            kUpscalePackedHeader,
            true);
        return kernel(
            {x, y, bias, scalar(scale, x.dtype())},
            {x.shape()},
            {x.dtype()},
            {total4, 1, 1},
            {256, 1, 1},
            {{"T", x.dtype()}, {"HW", hw}, {"C", c}, {"CLIP_FP16", do_clip}},
            std::nullopt,
            false,
            {})[0];
    }
    auto added = mx::add(y, bias);
    auto out = mx::add(x, mx::multiply(added, scalar(scale, added.dtype())));
    return clip_fp16 ? finite_guard(out) : out;
}

Array conv_transpose_torch(const Array& x, const Array& w_ohwi, int stride, int pad) {
    // PyTorch ConvTranspose2d(padding=p) is the full transposed convolution
    // cropped by p on each side (output_padding 0, dilation 1).
    auto y = mx::conv_transpose2d(x, w_ohwi, {stride, stride}, {0, 0});
    return pad > 0 ? crop(y, pad) : y;
}

Array pixel_shuffle(const Array& x, int r) {
    const int h = rows(x);
    const int w = cols(x);
    const int c = chans(x) / (r * r);
    auto y = mx::reshape(x, {1, h, w, c, r, r});
    y = mx::transpose(y, {0, 1, 4, 2, 5, 3});
    return mx::reshape(y, {1, h * r, w * r, c});
}

Array pixel_unshuffle(const Array& x, int r) {
    const int h = rows(x) / r;
    const int w = cols(x) / r;
    const int c = chans(x);
    auto y = mx::reshape(x, {1, h, r, w, r, c});
    y = mx::transpose(y, {0, 1, 3, 5, 2, 4});
    return mx::reshape(y, {1, h, w, c * r * r});
}

Array reflect_pad(const Array& x, int top, int left, int bottom, int right) {
    const int ah = x.ndim() - 3;
    const int aw = x.ndim() - 2;
    auto y = x;
    if (top || bottom) {
        y = mx::take(y, index_array(reflect_index(rows(x), top, bottom)), ah);
    }
    if (left || right) {
        y = mx::take(y, index_array(reflect_index(cols(x), left, right)), aw);
    }
    return y;
}

Array resize_bilinear(const Array& x, int out_h, int out_w) {
    // Half-pixel centres (align_corners = false), edge clamped.
    auto axis = [&](const Array& in, int ax, int n, int m) {
        std::vector<int32_t> i0(m), i1(m);
        std::vector<float> f(m);
        const double ratio = double(n) / double(m);
        for (int o = 0; o < m; ++o) {
            double src = std::max(0.0, (o + 0.5) * ratio - 0.5);
            int a = std::min(n - 1, static_cast<int>(std::floor(src)));
            i0[o] = a;
            i1[o] = std::min(n - 1, a + 1);
            f[o] = static_cast<float>(src - a);
        }
        auto lo = mx::take(in, index_array(i0), ax);
        auto hi = mx::take(in, index_array(i1), ax);
        mx::Shape fshape(in.ndim(), 1);
        fshape[ax] = m;
        auto frac = mx::reshape(Array(f.begin(), {m}, mx::float32), fshape);
        return mx::add(lo, mx::multiply(mx::subtract(hi, lo), mx::astype(frac, in.dtype())));
    };
    auto y = x;
    if (out_h != rows(x)) {
        y = axis(y, x.ndim() - 3, rows(x), out_h);
    }
    if (out_w != cols(x)) {
        y = axis(y, x.ndim() - 2, cols(x), out_w);
    }
    return y;
}

int exact_halo(const ModelDesc& d) {
    switch (d.arch) {
    case Arch::rrdb:
        return rrdb_feature_halo(d.blocks) * d.unshuffle;
    case Arch::compact:
        return d.blocks + 2;
    case Arch::cugan:
        return cugan_geometry(d.scale).pad;
    }
    return 0;
}

Model load(const ModelDesc& desc, const std::vector<TensorView>& tensors, mx::Dtype dtype) {
    if (dtype != mx::float16 && dtype != mx::float32 && dtype != mx::bfloat16) {
        throw std::runtime_error("upscale execution dtype must be float16, bfloat16 or float32");
    }
    if (desc.arch == Arch::rrdb && (desc.unshuffle < 1 || 4 % desc.unshuffle != 0)) {
        throw std::runtime_error("RRDB unshuffle must be 1, 2 or 4");
    }
    if (desc.arch == Arch::compact && (desc.scale < 1 || desc.scale > 8)) {
        throw std::runtime_error("Compact scale out of range");
    }
    if (desc.arch == Arch::cugan) {
        cugan_geometry(desc.scale);
    }
    Model model;
    model.desc = desc;
    model.dtype = dtype;
    const auto expected = expected_keys(desc);
    std::unordered_map<std::string, int> ranks;
    for (const auto& e : expected) {
        ranks[e.name] = e.rank;
    }
    std::vector<Array> pending;
    for (const auto& t : tensors) {
        auto it = ranks.find(t.name);
        if (it == ranks.end()) {
            throw std::runtime_error("unexpected upscale tensor " + t.name);
        }
        if (static_cast<int>(t.shape.size()) != it->second) {
            throw std::runtime_error("upscale tensor " + t.name + " has the wrong rank");
        }
        mx::Shape shape(t.shape.begin(), t.shape.end());
        Array a(t.data, shape, mx::float32);
        const bool se = t.name.find(".seblock.") != std::string::npos;
        if (se) {
            // 1x1 conv kernels [O, I, 1, 1] -> matrices [O, I], kept in FP32.
            if (shape.size() == 4) {
                a = mx::reshape(a, {shape[0], shape[1]});
            }
        } else if (shape.size() == 4) {
            const bool transposed = is_transposed(t.name);
            a = mx::transpose(a, transposed ? std::vector<int>{1, 2, 3, 0} : std::vector<int>{0, 2, 3, 1});
            if (!transposed) {
                // Spatially flipped for `conv` (flip=true convolution == correlation).
                const int kh = a.shape(1);
                const int kw = a.shape(2);
                a = mx::slice(a, {0, kh - 1, kw - 1, 0}, {a.shape(0), -kh - 1, -kw - 1, a.shape(3)}, {1, -1, -1, 1});
                const int ci = a.shape(3);
                if (ci > 4 && ci % 16 != 0) {
                    a = mx::pad(a, {{0, 0}, {0, 0}, {0, 0}, {0, 16 - ci % 16}});
                }
            }
            a = mx::astype(a, dtype);
        } else {
            a = mx::astype(a, dtype);
        }
        a = mx::contiguous(a);
        pending.push_back(a);
        if (!model.w.emplace(t.name, std::move(a)).second) {
            throw std::runtime_error("duplicate upscale tensor " + t.name);
        }
    }
    for (const auto& e : expected) {
        if (!model.w.contains(e.name)) {
            throw std::runtime_error("missing upscale tensor " + e.name);
        }
    }
    mx::eval(pending);
    return model;
}

namespace {

TileRun start_tiles(RunStats& stats, const Model& model, const Array& image, const RunOptions& options) {
    auto x = image.ndim() == 3 ? mx::expand_dims(image, 0) : image;
    if (x.ndim() != 4 || x.shape(0) != 1 || chans(x) != 3 || rows(x) < 1 || cols(x) < 1) {
        throw std::runtime_error("upscale input must be a non-empty [H, W, 3] image");
    }
    if (options.tile < 1) {
        throw std::runtime_error("upscale tile must be positive");
    }
    switch (model.desc.arch) {
    case Arch::rrdb:
        return run_rrdb(stats, model, std::move(x), options);
    case Arch::compact:
        return run_compact(stats, model, std::move(x), options);
    case Arch::cugan:
        return run_cugan(stats, model, std::move(x), options);
    }
    throw std::runtime_error("unknown upscale architecture");
}

class UpscaleRunState {
public:
    UpscaleRunState(const Model& model, const Array& image, const RunOptions& options)
        : tiles_(start_tiles(stats, model, image, options)), clamp_(options.clamp) {}
    UpscaleRunState(const UpscaleRunState&) = delete;
    UpscaleRunState& operator=(const UpscaleRunState&) = delete;

    bool step() {
        if (tiles_.step()) {
            return true;
        }
        ++stats.tiles;
        return false;
    }

    Array take() {
        auto out = tiles_.take();
        if (clamp_) {
            out = mx::clip(out, scalar(0.0f, mx::float32), scalar(1.0f, mx::float32));
        }
        out = mx::squeeze(out, 0);
        mx::eval(out);
        return out;
    }

    RunStats stats;

private:
    TileRun tiles_;
    bool clamp_;
};

}  // namespace

Array run(const Model& model, const Array& image, const RunOptions& options, const Yield& yield, RunStats* stats) {
    UpscaleRunState run(model, image, options);
    while (!run.step()) {
        if (yield) {
            yield();
            ++run.stats.yields;
        }
    }
    auto out = run.take();
    if (stats) {
        *stats = run.stats;
    }
    return out;
}

}  // namespace vf::upscale

// =================================================================== C ABI

namespace mx = mlx::core;
using vf::upscale::Array;

struct VfFrame {
    Array image;  // [H, W, C] float32
};

struct VfUpscaler {
    std::shared_ptr<const vf::upscale::Model> model;
};

struct VfUpscaleRunHandle {
    std::shared_ptr<const vf::upscale::Model> model;
    vf::upscale::UpscaleRunState run;

    VfUpscaleRunHandle(const VfUpscaler& upscaler, const VfFrame& input, const vf::upscale::RunOptions& options)
        : model(upscaler.model), run(*model, input.image, options) {}
};

namespace {

template <class F>
auto guarded(char* error, size_t capacity, F&& fn) noexcept -> decltype(fn()) {
    try {
        return fn();
    } catch (const std::exception& e) {
        vf::upscale::copy_error(e.what(), error, capacity);
    } catch (...) {
        vf::upscale::copy_error("unknown native upscale error", error, capacity);
    }
    return decltype(fn())();
}

VfFrame* wrap(Array a) {
    mx::eval(a);
    return new VfFrame{std::move(a)};
}

template <class T>
struct CFRef {
    T ref = nullptr;
    explicit CFRef(T r) : ref(r) {}
    ~CFRef() {
        if (ref) {
            CFRelease(ref);
        }
    }
    CFRef(const CFRef&) = delete;
    CFRef& operator=(const CFRef&) = delete;
    T get() const {
        return ref;
    }
};

}  // namespace

extern "C" VfUpscaler* vf_upscaler_new(const VfUpscaleDesc* desc, const VfTensor* tensors, size_t count, char* error,
                                       size_t capacity) noexcept {
    return guarded(error, capacity, [&]() -> VfUpscaler* {
        vf::track_default_gpu_stream();
        if (!desc || (!tensors && count)) {
            throw std::runtime_error("null upscale descriptor");
        }
        vf::upscale::ModelDesc d;
        if (desc->arch < 0 || desc->arch > 2) {
            throw std::runtime_error("unknown upscale architecture");
        }
        d.arch = static_cast<vf::upscale::Arch>(desc->arch);
        d.scale = desc->scale;
        d.blocks = desc->blocks;
        d.features = desc->features;
        d.growth = desc->growth;
        d.unshuffle = std::max(1, desc->unshuffle);
        d.pro = desc->pro != 0;
        std::vector<vf::upscale::TensorView> views;
        views.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const auto& t = tensors[i];
            if (!t.name || !t.data || !t.shape || t.ndim < 0 || t.ndim > 8) {
                throw std::runtime_error("malformed upscale tensor view");
            }
            views.push_back({t.name, std::vector<int64_t>(t.shape, t.shape + t.ndim), t.data});
        }
        auto model = vf::upscale::load(d, views, desc->fp32 ? mx::float32 : mx::float16);
        return new VfUpscaler{std::make_shared<vf::upscale::Model>(std::move(model))};
    });
}

extern "C" void vf_upscaler_free(VfUpscaler* model) noexcept {
    delete model;
}

namespace {

vf::upscale::RunOptions run_options(const VfUpscaler* model, const VfFrame* input, const VfUpscaleRun* options) {
    if (!model || !input || !options) {
        throw std::runtime_error("null upscale argument");
    }
    if (options->tiling < 0 || options->tiling > 2) {
        throw std::runtime_error("unknown tiling mode");
    }
    return {static_cast<vf::upscale::Tiling>(options->tiling), options->tile, options->halo, options->clamp != 0};
}

}  // namespace

extern "C" VfUpscaleRunHandle* vf_upscaler_run_new(const VfUpscaler* model, const VfFrame* input,
                                                   const VfUpscaleRun* options, char* error,
                                                   size_t capacity) noexcept {
    return guarded(error, capacity, [&] {
        vf::track_default_gpu_stream();
        const auto o = run_options(model, input, options);
        return new VfUpscaleRunHandle(*model, *input, o);
    });
}

extern "C" int32_t vf_upscaler_run_step(VfUpscaleRunHandle* handle, char* error, size_t capacity) noexcept {
    return guarded(error, capacity, [&]() -> int32_t {
        vf::track_default_gpu_stream();
        if (!handle) {
            throw std::runtime_error("null upscale run");
        }
        return handle->run.step() ? 2 : 1;
    });
}

extern "C" VfFrame* vf_upscaler_run_take(VfUpscaleRunHandle* handle, char* error, size_t capacity) noexcept {
    return guarded(error, capacity, [&] {
        vf::track_default_gpu_stream();
        if (!handle) {
            throw std::runtime_error("null upscale run");
        }
        return new VfFrame{handle->run.take()};
    });
}

extern "C" void vf_upscaler_run_free(VfUpscaleRunHandle* handle) noexcept {
    delete handle;
}

extern "C" VfFrame* vf_upscaler_run(const VfUpscaler* model, const VfFrame* input, const VfUpscaleRun* options,
                                    VfYield yield, void* user, VfUpscaleStats* stats, char* error,
                                    size_t capacity) noexcept {
    return guarded(error, capacity, [&]() -> VfFrame* {
        vf::track_default_gpu_stream();
        const auto o = run_options(model, input, options);
        vf::upscale::Yield cb;
        if (yield) {
            cb = [yield, user] { yield(user); };
        }
        vf::upscale::RunStats s;
        auto out = vf::upscale::run(*model->model, input->image, o, cb, &s);
        if (stats) {
            *stats = {s.tiles, s.yields, s.se_barriers, s.halo};
        }
        return new VfFrame{std::move(out)};
    });
}

extern "C" VfFrame* vf_frame_from_host(const void* data, int32_t host_type, int32_t height, int32_t width,
                                       int32_t channels, char* error, size_t capacity) noexcept {
    return guarded(error, capacity, [&]() -> VfFrame* {
        vf::track_default_gpu_stream();
        if (!data || height < 1 || width < 1 || channels < 1 || channels > 4) {
            throw std::runtime_error("invalid host image");
        }
        const mx::Shape shape{height, width, channels};
        const size_t n = size_t(height) * size_t(width) * size_t(channels);
        Array a(0.0f);
        switch (host_type) {
        case VF_HOST_U8: {
            auto p = static_cast<const uint8_t*>(data);
            a = mx::divide(mx::astype(Array(p, shape, mx::uint8), mx::float32), Array(255.0f));
            break;
        }
        case VF_HOST_F16: {
            auto p = static_cast<const mx::float16_t*>(data);
            a = mx::astype(Array(p, shape, mx::float16), mx::float32);
            break;
        }
        case VF_HOST_F32: {
            auto p = static_cast<const float*>(data);
            a = Array(p, shape, mx::float32);
            break;
        }
        default:
            throw std::runtime_error("unknown host element type");
        }
        (void)n;
        return wrap(std::move(a));
    });
}

extern "C" int vf_frame_to_host(const VfFrame* frame, int32_t host_type, void* out, size_t bytes, char* error,
                                size_t capacity) noexcept {
    return guarded(error, capacity, [&]() -> int {
        vf::track_default_gpu_stream();
        if (!frame || !out) {
            throw std::runtime_error("null frame");
        }
        Array a = frame->image;
        size_t item = 0;
        switch (host_type) {
        case VF_HOST_U8:
            a = mx::astype(mx::round(mx::multiply(mx::clip(a, Array(0.0f), Array(1.0f)), Array(255.0f))), mx::uint8);
            item = 1;
            break;
        case VF_HOST_F16:
            a = mx::astype(a, mx::float16);
            item = 2;
            break;
        case VF_HOST_F32:
            a = mx::astype(a, mx::float32);
            item = 4;
            break;
        default:
            throw std::runtime_error("unknown host element type");
        }
        a = mx::contiguous(a);
        mx::eval(a);
        if (a.size() * item != bytes) {
            throw std::runtime_error("host buffer size mismatch");
        }
        std::memcpy(out, a.data<uint8_t>(), bytes);
        return 1;
    });
}

extern "C" void vf_frame_info(const VfFrame* frame, int32_t* height, int32_t* width, int32_t* channels) noexcept {
    if (!frame) {
        return;
    }
    if (height) {
        *height = frame->image.shape(0);
    }
    if (width) {
        *width = frame->image.shape(1);
    }
    if (channels) {
        *channels = frame->image.shape(2);
    }
}

extern "C" void vf_frame_free(VfFrame* frame) noexcept {
    delete frame;
}

extern "C" VfFrame* vf_frame_resize(const VfFrame* frame, int32_t height, int32_t width, char* error,
                                    size_t capacity) noexcept {
    return guarded(error, capacity, [&]() -> VfFrame* {
        vf::track_default_gpu_stream();
        if (!frame || height < 1 || width < 1) {
            throw std::runtime_error("invalid resize");
        }
        return wrap(vf::upscale::resize_bilinear(frame->image, height, width));
    });
}

extern "C" VfFrame* vf_frame_pad(const VfFrame* frame, int32_t top, int32_t left, int32_t bottom, int32_t right,
                                 char* error, size_t capacity) noexcept {
    return guarded(error, capacity, [&]() -> VfFrame* {
        vf::track_default_gpu_stream();
        if (!frame || top < 0 || left < 0 || bottom < 0 || right < 0) {
            throw std::runtime_error("invalid pad");
        }
        return wrap(vf::upscale::reflect_pad(frame->image, top, left, bottom, right));
    });
}

extern "C" VfFrame* vf_frame_crop(const VfFrame* frame, int32_t top, int32_t left, int32_t height, int32_t width,
                                  char* error, size_t capacity) noexcept {
    return guarded(error, capacity, [&]() -> VfFrame* {
        vf::track_default_gpu_stream();
        if (!frame || top < 0 || left < 0 || height < 1 || width < 1 || top + height > frame->image.shape(0) ||
            left + width > frame->image.shape(1)) {
            throw std::runtime_error("invalid crop");
        }
        const int c = frame->image.shape(2);
        return wrap(mx::contiguous(mx::slice(frame->image, {top, left, 0}, {top + height, left + width, c})));
    });
}

extern "C" VfFrame* vf_frame_composite(const VfFrame* frame, float r, float g, float b, char* error,
                                       size_t capacity) noexcept {
    return guarded(error, capacity, [&]() -> VfFrame* {
        vf::track_default_gpu_stream();
        if (!frame || frame->image.shape(2) != 4) {
            throw std::runtime_error("alpha composite needs an RGBA frame");
        }
        const auto& x = frame->image;
        const int h = x.shape(0);
        const int w = x.shape(1);
        auto rgb = mx::slice(x, {0, 0, 0}, {h, w, 3});
        auto alpha = mx::slice(x, {0, 0, 3}, {h, w, 4});
        auto bg = mx::reshape(Array({r, g, b}), {1, 1, 3});
        return wrap(mx::add(mx::multiply(rgb, alpha), mx::multiply(bg, mx::subtract(Array(1.0f), alpha))));
    });
}

extern "C" int vf_frame_split_alpha(const VfFrame* frame, VfFrame** rgb, VfFrame** alpha, char* error,
                                    size_t capacity) noexcept {
    return guarded(error, capacity, [&]() -> int {
        vf::track_default_gpu_stream();
        if (!frame || !rgb || !alpha || frame->image.shape(2) != 4) {
            throw std::runtime_error("alpha split needs an RGBA frame");
        }
        const auto& x = frame->image;
        const int h = x.shape(0);
        const int w = x.shape(1);
        *rgb = wrap(mx::contiguous(mx::slice(x, {0, 0, 0}, {h, w, 3})));
        *alpha = wrap(mx::contiguous(mx::slice(x, {0, 0, 3}, {h, w, 4})));
        return 1;
    });
}

extern "C" VfFrame* vf_frame_merge_alpha(const VfFrame* rgb, const VfFrame* alpha, char* error,
                                         size_t capacity) noexcept {
    return guarded(error, capacity, [&]() -> VfFrame* {
        vf::track_default_gpu_stream();
        if (!rgb || !alpha || rgb->image.shape(2) != 3 || alpha->image.shape(2) != 1 ||
            rgb->image.shape(0) != alpha->image.shape(0) || rgb->image.shape(1) != alpha->image.shape(1)) {
            throw std::runtime_error("alpha merge needs matching RGB and alpha frames");
        }
        return wrap(mx::concatenate({rgb->image, alpha->image}, 2));
    });
}

extern "C" int vf_image_decode(const uint8_t* bytes, size_t len, uint8_t** rgba, int32_t* width, int32_t* height,
                               int32_t* has_alpha, char* error, size_t capacity) noexcept {
    return guarded(error, capacity, [&]() -> int {
        if (!bytes || !len || !rgba || !width || !height) {
            throw std::runtime_error("invalid decode arguments");
        }
        CFRef<CFDataRef> data(CFDataCreateWithBytesNoCopy(nullptr, bytes, static_cast<CFIndex>(len), kCFAllocatorNull));
        CFRef<CGImageSourceRef> source(CGImageSourceCreateWithData(data.get(), nullptr));
        if (!source.get() || CGImageSourceGetCount(source.get()) < 1) {
            throw std::runtime_error("unsupported or corrupt image");
        }
        CFRef<CFDictionaryRef> props(CGImageSourceCopyPropertiesAtIndex(source.get(), 0, nullptr));
        int pw = 0;
        int ph = 0;
        if (props.get()) {
            auto num = [&](CFStringRef key) {
                int v = 0;
                if (auto n = static_cast<CFNumberRef>(CFDictionaryGetValue(props.get(), key))) {
                    CFNumberGetValue(n, kCFNumberIntType, &v);
                }
                return v;
            };
            pw = num(kCGImagePropertyPixelWidth);
            ph = num(kCGImagePropertyPixelHeight);
        }
        if (pw < 1 || ph < 1 || int64_t(pw) * ph > (int64_t{1} << 28)) {
            throw std::runtime_error("image dimensions missing or too large");
        }
        // The thumbnail path applies the EXIF orientation transform at full size.
        int max_side = std::max(pw, ph);
        CFRef<CFNumberRef> side(CFNumberCreate(nullptr, kCFNumberIntType, &max_side));
        const void* keys[] = {kCGImageSourceCreateThumbnailFromImageAlways, kCGImageSourceCreateThumbnailWithTransform,
                              kCGImageSourceThumbnailMaxPixelSize, kCGImageSourceShouldCacheImmediately};
        const void* values[] = {kCFBooleanTrue, kCFBooleanTrue, side.get(), kCFBooleanTrue};
        CFRef<CFDictionaryRef> options(CFDictionaryCreate(nullptr, keys, values, 4, &kCFTypeDictionaryKeyCallBacks,
                                                          &kCFTypeDictionaryValueCallBacks));
        CFRef<CGImageRef> image(CGImageSourceCreateThumbnailAtIndex(source.get(), 0, options.get()));
        if (!image.get()) {
            throw std::runtime_error("image decode failed");
        }
        const int w = static_cast<int>(CGImageGetWidth(image.get()));
        const int h = static_cast<int>(CGImageGetHeight(image.get()));
        const auto info = CGImageGetAlphaInfo(image.get());
        const bool alpha = info != kCGImageAlphaNone && info != kCGImageAlphaNoneSkipLast &&
                           info != kCGImageAlphaNoneSkipFirst;
        const size_t stride = size_t(w) * 4;
        auto* pixels = static_cast<uint8_t*>(std::malloc(stride * size_t(h)));
        if (!pixels) {
            throw std::runtime_error("out of memory");
        }
        std::memset(pixels, 0, stride * size_t(h));
        CFRef<CGColorSpaceRef> srgb(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
        CFRef<CGContextRef> ctx(CGBitmapContextCreate(pixels, w, h, 8, stride, srgb.get(),
                                                      static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) | static_cast<uint32_t>(kCGBitmapByteOrderDefault)));
        if (!ctx.get()) {
            std::free(pixels);
            throw std::runtime_error("bitmap context creation failed");
        }
        CGContextSetBlendMode(ctx.get(), kCGBlendModeCopy);
        CGContextDrawImage(ctx.get(), CGRectMake(0, 0, w, h), image.get());
        // Premultiplied -> straight alpha.
        for (size_t i = 0; i < stride * size_t(h); i += 4) {
            const int a = pixels[i + 3];
            if (a != 0 && a != 255) {
                for (int c = 0; c < 3; ++c) {
                    pixels[i + c] = static_cast<uint8_t>(std::min(255, (pixels[i + c] * 255 + a / 2) / a));
                }
            }
        }
        *rgba = pixels;
        *width = w;
        *height = h;
        if (has_alpha) {
            *has_alpha = alpha ? 1 : 0;
        }
        return 1;
    });
}

extern "C" int vf_image_encode(const uint8_t* pixels, int32_t width, int32_t height, int32_t channels,
                               const char* format, float quality, uint8_t** out, size_t* out_len, char* error,
                               size_t capacity) noexcept {
    return guarded(error, capacity, [&]() -> int {
        if (!pixels || width < 1 || height < 1 || (channels != 3 && channels != 4) || !out || !out_len) {
            throw std::runtime_error("invalid encode arguments");
        }
        const std::string fmt = format ? format : "png";
        CFStringRef uti = nullptr;
        if (fmt == "png") {
            uti = CFSTR("public.png");
        } else if (fmt == "jpeg" || fmt == "jpg") {
            uti = CFSTR("public.jpeg");
        } else if (fmt == "webp") {
            uti = CFSTR("org.webmproject.webp");
        } else if (fmt == "tiff") {
            uti = CFSTR("public.tiff");
        } else {
            throw std::runtime_error("unsupported output format " + fmt);
        }
        const size_t stride = size_t(width) * size_t(channels);
        CFRef<CFDataRef> data(CFDataCreate(nullptr, pixels, static_cast<CFIndex>(stride * size_t(height))));
        CFRef<CGDataProviderRef> provider(CGDataProviderCreateWithCFData(data.get()));
        CFRef<CGColorSpaceRef> srgb(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
        const CGBitmapInfo info = channels == 4 ? static_cast<CGBitmapInfo>(kCGImageAlphaLast)
                                                : static_cast<CGBitmapInfo>(kCGImageAlphaNone);
        CFRef<CGImageRef> image(CGImageCreate(width, height, 8, 8 * channels, stride, srgb.get(), info,
                                              provider.get(), nullptr, false, kCGRenderingIntentDefault));
        if (!image.get()) {
            throw std::runtime_error("CGImage creation failed");
        }
        CFRef<CFMutableDataRef> encoded(CFDataCreateMutable(nullptr, 0));
        CFRef<CGImageDestinationRef> dest(CGImageDestinationCreateWithData(encoded.get(), uti, 1, nullptr));
        if (!dest.get()) {
            throw std::runtime_error("no system encoder for " + fmt);
        }
        float q = std::clamp(quality, 0.0f, 1.0f);
        CFRef<CFNumberRef> qn(CFNumberCreate(nullptr, kCFNumberFloatType, &q));
        const void* keys[] = {kCGImageDestinationLossyCompressionQuality};
        const void* values[] = {qn.get()};
        CFRef<CFDictionaryRef> props(CFDictionaryCreate(nullptr, keys, values, 1, &kCFTypeDictionaryKeyCallBacks,
                                                        &kCFTypeDictionaryValueCallBacks));
        CGImageDestinationAddImage(dest.get(), image.get(), props.get());
        if (!CGImageDestinationFinalize(dest.get())) {
            throw std::runtime_error("image encode failed");
        }
        const size_t n = static_cast<size_t>(CFDataGetLength(encoded.get()));
        auto* buffer = static_cast<uint8_t*>(std::malloc(std::max<size_t>(n, 1)));
        if (!buffer) {
            throw std::runtime_error("out of memory");
        }
        std::memcpy(buffer, CFDataGetBytePtr(encoded.get()), n);
        *out = buffer;
        *out_len = n;
        return 1;
    });
}

extern "C" void vf_buffer_free(void* buffer) noexcept {
    std::free(buffer);
}

extern "C" void vf_upscale_memory(size_t* active, size_t* peak, size_t* cache) noexcept {
    try {
        if (active) {
            *active = mx::get_active_memory();
        }
        if (peak) {
            *peak = mx::get_peak_memory();
        }
        if (cache) {
            *cache = mx::get_cache_memory();
        }
    } catch (...) {
    }
}

extern "C" void vf_upscale_reset_peak(void) noexcept {
    try {
        mx::reset_peak_memory();
    } catch (...) {
    }
}
