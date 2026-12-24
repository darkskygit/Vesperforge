// Native super-resolution parity suite (Apple GPU).
//
//   c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_upscale_parity.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework CoreFoundation -framework CoreGraphics -framework ImageIO \
//     -o target/native_upscale_parity
//   target/native_upscale_parity [--size N]
//
// 1. Layout helpers against naive PyTorch-semantics references
//    (ConvTranspose2d with padding, pixel_shuffle / pixel_unshuffle,
//    reflect padding, PReLU broadcast).
// 2. For every topology (RRDBNet x4 / x2 / anime 6B, SRVGGNetCompact x4v3,
//    UpCunet 2x / 3x / 4x standard and Pro) with deterministic synthetic
//    weights: whole-image single pass vs exact tiled inference, in FP32 and
//    FP16. Tiled output must reach PSNR > 115 dB with max |d| <= 1/255;
//    CUGAN tiles share four global SE barriers. Real-ESRGAN one-shot halo
//    tiles with the full receptive-field halo must be seam-free as well.
// 3. FP16 vs FP32 whole-image agreement is reported for every topology.

#include "upscale.cpp"

#include <mlx/primitives.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <string_view>

namespace {

using namespace vf::upscale;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    }
}

struct Shape {
    std::string name;
    std::vector<int64_t> dims;
};

std::vector<Shape> shapes(const ModelDesc& d) {
    std::vector<Shape> out;
    auto conv = [&](const std::string& p, int64_t o, int64_t i, int64_t k = 3) {
        out.push_back({p + ".weight", {o, i, k, k}});
        out.push_back({p + ".bias", {o}});
    };
    auto convt = [&](const std::string& p, int64_t i, int64_t o, int64_t k) {
        out.push_back({p + ".weight", {i, o, k, k}});
        out.push_back({p + ".bias", {o}});
    };
    switch (d.arch) {
    case Arch::rrdb: {
        const int64_t nf = d.features;
        const int64_t gc = d.growth;
        conv("conv_first", nf, 3 * d.unshuffle * d.unshuffle);
        for (int b = 0; b < d.blocks; ++b) {
            for (int q = 1; q <= 3; ++q) {
                const auto p = "body." + std::to_string(b) + ".rdb" + std::to_string(q) + ".conv";
                for (int j = 1; j <= 4; ++j) {
                    conv(p + std::to_string(j), gc, nf + gc * (j - 1));
                }
                conv(p + "5", nf, nf + 4 * gc);
            }
        }
        for (const char* p : {"conv_body", "conv_up1", "conv_up2", "conv_hr"}) {
            conv(p, nf, nf);
        }
        conv("conv_last", 3, nf);
        break;
    }
    case Arch::compact:
        for (int i = 0; i <= d.blocks; ++i) {
            conv("body." + std::to_string(2 * i), d.features, i == 0 ? 3 : d.features);
            out.push_back({"body." + std::to_string(2 * i + 1) + ".weight", {d.features}});
        }
        conv("body." + std::to_string(2 * d.blocks + 2), 3 * d.scale * d.scale, d.features);
        break;
    case Arch::cugan: {
        const int s = d.scale;
        conv("unet1.conv1.conv.0", 32, 3);
        conv("unet1.conv1.conv.2", 64, 32);
        conv("unet1.conv1_down", 64, 64, 2);
        conv("unet1.conv2.conv.0", 128, 64);
        conv("unet1.conv2.conv.2", 64, 128);
        conv("unet1.conv2.seblock.conv1", 8, 64, 1);
        conv("unet1.conv2.seblock.conv2", 64, 8, 1);
        convt("unet1.conv2_up", 64, 64, 2);
        conv("unet1.conv3", 64, 64);
        convt("unet1.conv_bottom", 64, s == 4 ? 64 : 3, s == 3 ? 5 : 4);
        conv("unet2.conv1.conv.0", 32, s == 4 ? 64 : 3);
        conv("unet2.conv1.conv.2", 64, 32);
        conv("unet2.conv1_down", 64, 64, 2);
        conv("unet2.conv2.conv.0", 64, 64);
        conv("unet2.conv2.conv.2", 128, 64);
        conv("unet2.conv2.seblock.conv1", 16, 128, 1);
        conv("unet2.conv2.seblock.conv2", 128, 16, 1);
        conv("unet2.conv2_down", 128, 128, 2);
        conv("unet2.conv3.conv.0", 256, 128);
        conv("unet2.conv3.conv.2", 128, 256);
        conv("unet2.conv3.seblock.conv1", 16, 128, 1);
        conv("unet2.conv3.seblock.conv2", 128, 16, 1);
        convt("unet2.conv3_up", 128, 128, 2);
        conv("unet2.conv4.conv.0", 64, 128);
        conv("unet2.conv4.conv.2", 64, 64);
        conv("unet2.conv4.seblock.conv1", 8, 64, 1);
        conv("unet2.conv4.seblock.conv2", 64, 8, 1);
        convt("unet2.conv4_up", 64, 64, 2);
        conv("unet2.conv5", 64, 64);
        conv("unet2.conv_bottom", s == 4 ? 64 : 3, 64);
        if (s == 4) {
            conv("conv_final", 12, 64);
        }
        break;
    }
    }
    return out;
}

// Deterministic fan-in scaled synthetic weights (PyTorch layout).
Model synthetic(const ModelDesc& d, mx::Dtype dtype, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<std::vector<float>> storage;
    std::vector<TensorView> views;
    for (const auto& s : shapes(d)) {
        size_t n = 1;
        for (auto v : s.dims) {
            n *= size_t(v);
        }
        std::vector<float> v(n);
        if (s.dims.size() == 4) {
            const bool transposed = is_transposed(s.name);
            const double fan_in = transposed ? double(s.dims[0]) : double(s.dims[1] * s.dims[2] * s.dims[3]);
            const float a = float(0.9 * std::sqrt(3.0 / fan_in));
            for (auto& x : v) {
                x = a * u(rng);
            }
        } else if (d.arch == Arch::compact && s.name.ends_with(".weight")) {
            for (auto& x : v) {
                x = 0.2f + 0.05f * u(rng);
            }
        } else {
            for (auto& x : v) {
                x = 0.02f * u(rng);
            }
        }
        storage.push_back(std::move(v));
        views.push_back({s.name, s.dims, storage.back().data()});
    }
    return load(d, views, dtype);
}

Array test_image(int h, int w) {
    std::vector<float> v(size_t(h) * w * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float* p = &v[(size_t(y) * w + x) * 3];
            p[0] = 0.5f + 0.4f * std::sin(x * 0.21f) * std::cos(y * 0.13f);
            p[1] = 0.5f + 0.35f * std::sin((x + y) * 0.07f);
            p[2] = float((x * 37 + y * 11) % 256) / 255.0f;
        }
    }
    return Array(v.begin(), {h, w, 3}, mx::float32);
}

struct Diff {
    double psnr;
    double max;
};

Diff diff(const Array& a, const Array& b) {
    auto d = mx::subtract(mx::astype(a, mx::float32), mx::astype(b, mx::float32));
    auto mse = mx::mean(mx::square(d));
    auto mx_ = mx::max(mx::abs(d));
    mx::eval(mse, mx_);
    const double m = mse.item<float>();
    return {m == 0.0 ? INFINITY : -10.0 * std::log10(m), double(mx_.item<float>())};
}

std::string db(double v) {
    char buf[32];
    if (std::isinf(v)) {
        return "inf";
    }
    std::snprintf(buf, sizeof buf, "%.1f", v);
    return buf;
}

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// ------------------------------------------------------------- layout checks

void layout_checks() {
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    // ConvTranspose2d(Ci, Co, k, s, p): naive scatter reference in NCHW terms.
    struct Case {
        int ci, co, k, s, p, h, w;
    };
    for (auto c : {Case{3, 4, 4, 2, 3, 5, 6}, Case{2, 3, 5, 3, 2, 4, 3}, Case{4, 4, 2, 2, 0, 3, 5}}) {
        std::vector<float> x(size_t(c.h) * c.w * c.ci), wt(size_t(c.ci) * c.co * c.k * c.k);
        for (auto& v : x) {
            v = u(rng);
        }
        for (auto& v : wt) {
            v = u(rng);
        }
        const int fh = (c.h - 1) * c.s + c.k;
        const int fw = (c.w - 1) * c.s + c.k;
        std::vector<double> full(size_t(fh) * fw * c.co, 0.0);
        for (int y = 0; y < c.h; ++y)
            for (int xx = 0; xx < c.w; ++xx)
                for (int i = 0; i < c.ci; ++i)
                    for (int o = 0; o < c.co; ++o)
                        for (int ky = 0; ky < c.k; ++ky)
                            for (int kx = 0; kx < c.k; ++kx) {
                                // PyTorch weight [Ci, Co, k, k]
                                const float wv = wt[((size_t(i) * c.co + o) * c.k + ky) * c.k + kx];
                                full[(size_t(y * c.s + ky) * fw + (xx * c.s + kx)) * c.co + o] +=
                                    double(x[(size_t(y) * c.w + xx) * c.ci + i]) * wv;
                            }
        const int oh = fh - 2 * c.p;
        const int ow = fw - 2 * c.p;
        Array xa(x.begin(), {1, c.h, c.w, c.ci}, mx::float32);
        Array wa(wt.begin(), {c.ci, c.co, c.k, c.k}, mx::float32);
        auto w_ohwi = mx::transpose(wa, {1, 2, 3, 0});
      // Semantics are checked on the CPU stream (FP32 accumulate). On the GPU,
      // MLX 0.32.5 routes these through the M5 NAX matmul whose FP32 inputs are
      // rounded to reduced precision (~1e-3 relative), below the FP16 default.
      for (const bool cpu : {true, false}) {
        std::optional<mx::StreamContext> ctx;
        if (cpu) {
            ctx.emplace(mx::default_stream(mx::Device::cpu));
        }
        auto y = conv_transpose_torch(xa, w_ohwi, c.s, c.p);
        mx::eval(y);
        double err = 0;
        bool shape_ok = y.shape(1) == oh && y.shape(2) == ow && y.shape(3) == c.co;
        if (shape_ok) {
            auto yc = mx::contiguous(y);
            mx::eval(yc);
            const float* p = yc.data<float>();
            for (int a = 0; a < oh; ++a)
                for (int b = 0; b < ow; ++b)
                    for (int o = 0; o < c.co; ++o) {
                        const double ref = full[(size_t(a + c.p) * fw + (b + c.p)) * c.co + o];
                        err = std::max(err, std::abs(ref - p[(size_t(a) * ow + b) * c.co + o]));
                    }
        }
        std::printf("conv_transpose k%d s%d p%d (%s): shape %s, max err %.2e\n", c.k, c.s, c.p, cpu ? "cpu" : "gpu",
                    shape_ok ? "ok" : "BAD", err);
        check(shape_ok && err < (cpu ? 1e-5 : 1e-2), "conv_transpose_torch");
      }
    }
    // pixel_shuffle(r): out[c, h*r+i, w*r+j] = in[c*r*r + i*r + j, h, w].
    {
        const int h = 3, w = 2, c = 3, r = 2;
        std::vector<float> v(size_t(h) * w * c * r * r);
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = float(i);
        }
        Array x(v.begin(), {1, h, w, c * r * r}, mx::float32);
        auto y = mx::contiguous(pixel_shuffle(x, r));
        auto back = mx::contiguous(pixel_unshuffle(y, r));
        mx::eval(y, back);
        const float* p = y.data<float>();
        bool ok = true;
        for (int cc = 0; cc < c; ++cc)
            for (int hh = 0; hh < h; ++hh)
                for (int ww = 0; ww < w; ++ww)
                    for (int i = 0; i < r; ++i)
                        for (int j = 0; j < r; ++j) {
                            const float want = v[(size_t(hh) * w + ww) * c * r * r + cc * r * r + i * r + j];
                            const float got = p[(size_t(hh * r + i) * w * r + (ww * r + j)) * c + cc];
                            ok &= want == got;
                        }
        ok &= diff(back, x).max == 0.0;
        std::printf("pixel_shuffle / pixel_unshuffle: %s\n", ok ? "exact" : "MISMATCH");
        check(ok, "pixel_shuffle");
    }
    // Reflect padding: torch 'reflect' (no edge repeat).
    {
        std::vector<float> v{0, 1, 2, 3};
        Array x(v.begin(), {1, 1, 4, 1}, mx::float32);
        auto y = mx::contiguous(reflect_pad(x, 0, 3, 0, 2));
        mx::eval(y);
        const float want[] = {3, 2, 1, 0, 1, 2, 3, 2, 1};
        bool ok = y.shape(2) == 9;
        for (int i = 0; ok && i < 9; ++i) {
            ok &= y.data<float>()[i] == want[i];
        }
        std::printf("reflect_pad: %s\n", ok ? "exact" : "MISMATCH");
        check(ok, "reflect_pad");
    }
}

// --------------------------------------------------------------- topologies

struct Topology {
    const char* name;
    ModelDesc desc;
    int h, w, tile;
};

void topology(const Topology& t) {
    const auto image = test_image(t.h, t.w);
    Array whole32(0.0f), whole16(0.0f);
    for (auto dtype : {mx::float32, mx::float16}) {
        const auto model = synthetic(t.desc, dtype, 1234);
        RunOptions o;
        o.tiling = Tiling::whole;
        double t0 = now_ms();
        auto whole = run(model, image, o, {});
        const double t_whole = now_ms() - t0;
        o.tiling = Tiling::exact;
        o.tile = t.tile;
        int yields = 0;
        RunStats stats;
        t0 = now_ms();
        auto tiled = run(model, image, o, [&] { ++yields; }, &stats);
        const double t_tiled = now_ms() - t0;
        const auto d = diff(whole, tiled);
        const bool ok = d.psnr > 115.0 && d.max <= 1.0 / 255.0 && yields == stats.tiles && stats.tiles > 1 &&
                        (t.desc.arch != Arch::cugan || stats.se_barriers == 4);
        std::printf("%-22s %s %3dx%-3d whole %8.1f ms | exact %3lld tiles (tile %d, halo %lld, SE %lld) %8.1f ms"
                    " | PSNR %s dB max|d| %.2e %s\n",
                    t.name, dtype == mx::float16 ? "fp16" : "fp32", t.w, t.h, t_whole, (long long)stats.tiles, t.tile,
                    (long long)stats.halo, (long long)stats.se_barriers, t_tiled, db(d.psnr).c_str(), d.max,
                    ok ? "ok" : "FAIL");
        check(ok, t.name);
        if (t.desc.arch != Arch::cugan) {
            // Official-style independent tiles with the full receptive halo.
            o.tiling = Tiling::halo;
            o.halo = exact_halo(t.desc);
            auto halo = run(model, image, o, {}, &stats);
            const auto dh = diff(whole, halo);
            const bool hok = dh.psnr > 115.0 && dh.max <= 1.0 / 255.0;
            std::printf("%-22s %s one-shot halo %d px: %lld tiles, PSNR %s dB max|d| %.2e %s\n", t.name,
                        dtype == mx::float16 ? "fp16" : "fp32", o.halo, (long long)stats.tiles, db(dh.psnr).c_str(),
                        dh.max, hok ? "ok" : "FAIL");
            check(hok, t.name);
        }
        (dtype == mx::float32 ? whole32 : whole16) = whole;
    }
    const auto d = diff(whole32, whole16);
    std::printf("%-22s fp16 vs fp32 whole: PSNR %s dB, max|d| %.2e\n", t.name, db(d.psnr).c_str(), d.max);
}

Array stock_rrdb_lrelu(const Array& x) {
    return mx::maximum(x, mx::multiply(x, Array(0.2f, x.dtype())));
}

void check_compile_device(const Array& output, mx::Device device, const char* label) {
    bool compiled = false;
    std::vector<Array> stack{output};
    while (!stack.empty()) {
        auto node = std::move(stack.back());
        stack.pop_back();
        if (!node.has_primitive()) {
            continue;
        }
        if (std::string_view(node.primitive().name()).starts_with("Compiled")) {
            check(node.primitive().stream().device == device, label);
            compiled = true;
        }
        stack.insert(stack.end(), node.inputs().begin(), node.inputs().end());
    }
    check(compiled == (device == mx::Device::gpu), label);
}

void check_rrdb_compile_device(const Array& output, mx::Device device) {
    check_compile_device(output, device, "RRDB activation must compile only on the GPU");
}

template <typename Bits>
std::vector<const void*> poison_rrdb_pool(const Array& input, mx::Dtype uint_dtype, Bits qnan) {
    mx::synchronize();
    mx::clear_cache();
    std::vector<Array> buffers;
    std::vector<const void*> addresses;
    for (int i = 0; i < 8; ++i) {
        Array bits(mx::allocator::malloc(input.nbytes()), input.shape(), uint_dtype);
        std::fill_n(bits.data<Bits>(), input.size(), qnan);
        auto raw = mx::view(mx::view(bits, input.dtype()), uint_dtype);
        mx::eval(raw);
        check(raw.data<Bits>()[0] == qnan && raw.data<Bits>()[input.size() - 1] == qnan,
              "RRDB pool requires raw qNaN bits");
        addresses.push_back(raw.data<Bits>());
        buffers.push_back(std::move(raw));
    }
    mx::synchronize();
    return addresses;
}

template <typename Bits>
void check_rrdb_activation(mx::Dtype dtype, mx::Dtype uint_dtype, Bits negative_zero, Bits qnan,
                           Bits positive, Bits negative) {
    const mx::Shape shape{1, 32, 32, 64};
    std::vector<Bits> before(65536);
    for (size_t i = 0; i < before.size(); ++i) {
        before[i] = i % 3 == 0 ? positive : negative;
    }
    before[0] = negative_zero;
    before[1] = 0;
    const Array input = mx::view(Array(before.data(), shape, uint_dtype), dtype);
    const Array snapshot = mx::view(Array(before.data(), shape, uint_dtype), dtype);
    mx::eval(input, snapshot);

    for (auto device : {mx::Device::gpu, mx::Device::cpu, mx::Device::gpu}) {
        mx::set_default_device(device);
        auto ref = stock_rrdb_lrelu(snapshot);
        auto sibling_ref = mx::negative(snapshot);
        mx::eval(ref, sibling_ref);
        mx::synchronize();
        auto addresses = device == mx::Device::gpu ? poison_rrdb_pool(input, uint_dtype, qnan)
                                                   : std::vector<const void*>{};

        auto result = rrdb_lrelu(input);
        auto sibling = mx::negative(input);
        check_rrdb_compile_device(result, device);
        mx::eval(result, sibling);
        mx::synchronize();
        check(result.flags().row_contiguous && sibling.flags().row_contiguous,
              "RRDB shared consumers must produce contiguous results");
        check(std::memcmp(input.data<Bits>(), before.data(), input.nbytes()) == 0,
              "RRDB fusion must preserve shared input bits");
        check(std::memcmp(result.data<Bits>(), ref.data<Bits>(), result.nbytes()) == 0 &&
                  std::memcmp(sibling.data<Bits>(), sibling_ref.data<Bits>(), sibling.nbytes()) == 0,
              "RRDB shared consumers must match stock bitwise");
        check(result.data<Bits>()[0] == negative_zero, "RRDB activation must preserve output negative zero");
        if (device == mx::Device::gpu) {
            check(std::find(addresses.begin(), addresses.end(), result.data<Bits>()) != addresses.end(),
                  "RRDB fused output must reuse a poisoned pool address");
        }
    }
}

void test_rrdb_fusion_dispatch() {
    check_rrdb_activation<uint16_t>(mx::float16, mx::uint16, 0x8000, 0x7e05, 0x3400, 0xb400);
    check_rrdb_activation<uint16_t>(mx::bfloat16, mx::uint16, 0x8000, 0x7fc5, 0x3e80, 0xbe80);
    check_rrdb_activation<uint32_t>(mx::float32, mx::uint32, 0x80000000, 0x7fc51234, 0x3e800000, 0xbe800000);
    if (failures == 0) {
        std::puts("RRDB fusion GPU/CPU/GPU routing, signed zero, shared inputs and qNaN pool reuse passed");
    }
}

Array stock_rrdb_tile(const Model& m, const Array& input, int tile) {
    auto run_tiles = [tile](const Array& in, int halo, int scale, const auto& fn) {
        auto tiles = tiled(in, halo, scale, tile, fn);
        while (!tiles.step()) {
        }
        return tiles.take();
    };
    auto stock_rdb = [&](const Array& x, const std::string& p) {
        std::vector<Array> v{x};
        for (int j = 1; j <= 4; ++j) {
            v.push_back(stock_rrdb_lrelu(conv(m, mx::concatenate(v, 3), p + ".conv" + std::to_string(j), 1)));
        }
        const auto c5 = conv(m, mx::concatenate(v, 3), p + ".conv5", 1);
        return mx::add(x, mx::multiply(c5, Array(0.2f, c5.dtype())));
    };
    const auto x = mx::astype(mx::expand_dims(input, 0), m.dtype);
    const auto feat = run_tiles(x, 1, 1, [&](const Array& c, int, int) { return conv(m, c, "conv_first", 1); });
    auto body = feat;
    for (int b = 0; b < m.desc.blocks; ++b) {
        body = run_tiles(body, 15, 1, [&](const Array& c, int, int) {
            const auto p = "body." + std::to_string(b);
            auto y = stock_rdb(stock_rdb(stock_rdb(c, p + ".rdb1"), p + ".rdb2"), p + ".rdb3");
            return finite_guard(mx::add(c, mx::multiply(y, Array(0.2f, y.dtype()))));
        });
    }
    const auto trunk = run_tiles(body, 1, 1, [&](const Array& c, int y, int x) {
        const auto skip = window(feat, y, y + rows(c), x, x + cols(c));
        return finite_guard(mx::add(skip, conv(m, c, "conv_body", 1)));
    });
    const auto head = run_tiles(trunk, 2, 4, [&](const Array& c, int, int) {
        auto y = stock_rrdb_lrelu(conv(m, nearest(c, 2), "conv_up1", 1));
        y = stock_rrdb_lrelu(conv(m, nearest(y, 2), "conv_up2", 1));
        return conv(m, stock_rrdb_lrelu(conv(m, y, "conv_hr", 1)), "conv_last", 1);
    });
    const auto out = window(mx::astype(head, mx::float32), 0, input.shape(0) * 4, 0, input.shape(1) * 4);
    return mx::squeeze(mx::clip(out, Array(0.0f), Array(1.0f)), 0);
}

void test_rrdb_tile_peak() {
    constexpr int tile = 512;
    constexpr size_t mib = 1024 * 1024;
    ModelDesc desc;
    desc.blocks = 6;
    const auto model = synthetic(desc, mx::float16, 1234);
    const auto image = test_image(tile, tile);
    mx::eval(image);
    const RunOptions options{Tiling::exact, tile, 16, true};
    auto run_tile = [&](bool fused) {
        auto out = fused ? run(model, image, options, {}) : stock_rrdb_tile(model, image, tile);
        mx::eval(out);
        mx::synchronize();
        return out;
    };
    (void)run_tile(false);
    (void)run_tile(true);

    auto measure = [&](bool fused) {
        mx::synchronize();
        mx::clear_cache();
        const size_t active = mx::get_active_memory();
        mx::reset_peak_memory();
        auto out = run_tile(fused);
        const size_t peak = mx::get_peak_memory();
        check(peak >= active, "RRDB MLX peak fell below active bytes");
        return std::pair{std::move(out), peak - active};
    };
    const auto [stock, stock_peak] = measure(false);
    const auto [fused, fused_peak] = measure(true);
    auto finite = mx::all(mx::isfinite(fused));
    mx::eval(finite);
    check(finite.item<bool>() && stock.shape() == fused.shape() &&
              std::memcmp(stock.data<float>(), fused.data<float>(), stock.nbytes()) == 0,
          "RRDB full tile must be finite and match stock bitwise");
    std::printf("RRDB full tile stock peak=%zu fused peak=%zu bytes\n", stock_peak, fused_peak);
    check(stock_peak >= fused_peak + 64 * mib, "RRDB full tile must save at least 64 MiB");
}

Array stock_compact_bias_prelu(const Array& y, const Array& bias, const Array& slope) {
    auto v = mx::add(y, bias);
    auto zero = Array(0.0f, v.dtype());
    return mx::add(mx::maximum(v, zero), mx::multiply(slope, mx::minimum(v, zero)));
}

Array stock_cugan_lrelu(const Array& x) {
    return mx::maximum(x, mx::multiply(x, Array(0.1f, x.dtype())));
}

Array stock_cugan_finish_4x(const Array& y, const Array& base_up, bool pro) {
    auto v = mx::add(mx::astype(y, mx::float32), mx::astype(base_up, mx::float32));
    if (pro) {
        v = mx::divide(mx::subtract(v, Array(0.15f, mx::float32)), Array(0.7f, mx::float32));
    }
    return v;
}

template <typename Bits>
void check_srvgg_and_cugan_activations(mx::Dtype dtype, mx::Dtype uint_dtype, Bits negative_zero, Bits qnan,
                                       Bits positive, Bits negative) {
    const mx::Shape shape{1, 32, 32, 64};
    std::vector<Bits> x_before(65536), bias_before(64), slope_before(64);
    for (size_t i = 0; i < x_before.size(); ++i) {
        x_before[i] = i % 3 == 0 ? positive : negative;
    }
    x_before[0] = negative_zero;
    x_before[1] = 0;
    for (size_t c = 0; c < 64; ++c) {
        bias_before[c] = c % 2 == 0 ? positive : negative;
        slope_before[c] = c % 3 == 0 ? negative : positive;
    }
    bias_before[0] = 0;
    slope_before[0] = positive;

    const Array input = mx::view(Array(x_before.data(), shape, uint_dtype), dtype);
    const Array snapshot = mx::view(Array(x_before.data(), shape, uint_dtype), dtype);
    const Array bias = mx::view(Array(bias_before.data(), {64}, uint_dtype), dtype);
    const Array slope = mx::view(Array(slope_before.data(), {64}, uint_dtype), dtype);
    mx::eval(input, snapshot, bias, slope);

    const mx::Shape rgb_shape{1, 32, 32, 3};
    std::vector<Bits> y_before(3072), b_before(3072);
    for (size_t i = 0; i < y_before.size(); ++i) {
        y_before[i] = i % 2 == 0 ? positive : negative;
        b_before[i] = i % 3 == 0 ? negative : positive;
    }
    y_before[0] = negative_zero;
    b_before[0] = negative_zero;
    const Array y_in = mx::view(Array(y_before.data(), rgb_shape, uint_dtype), dtype);
    const Array base_in = mx::view(Array(b_before.data(), rgb_shape, uint_dtype), dtype);
    const Array y_snap = mx::view(Array(y_before.data(), rgb_shape, uint_dtype), dtype);
    const Array base_snap = mx::view(Array(b_before.data(), rgb_shape, uint_dtype), dtype);
    mx::eval(y_in, base_in, y_snap, base_snap);

    for (auto device : {mx::Device::gpu, mx::Device::cpu, mx::Device::gpu}) {
        mx::set_default_device(device);

        // SRVGG bias + PReLU with real [1, H, W, C] + [C] broadcast shape.
        {
            auto ref = stock_compact_bias_prelu(snapshot, bias, slope);
            auto sibling_ref = mx::negative(snapshot);
            mx::eval(ref, sibling_ref);
            mx::synchronize();
            auto addresses = device == mx::Device::gpu ? poison_rrdb_pool(input, uint_dtype, qnan)
                                                       : std::vector<const void*>{};

            auto result = compact_bias_prelu(input, bias, slope);
            auto sibling = mx::negative(input);
            check_compile_device(result, device, "SRVGG bias+PReLU must compile only on the GPU");
            mx::eval(result, sibling);
            mx::synchronize();
            check(result.flags().row_contiguous && sibling.flags().row_contiguous,
                  "SRVGG shared consumers must produce contiguous results");
            check(std::memcmp(input.data<Bits>(), x_before.data(), input.nbytes()) == 0,
                  "SRVGG fusion must preserve shared input bits");
            check(std::memcmp(result.data<Bits>(), ref.data<Bits>(), result.nbytes()) == 0 &&
                      std::memcmp(sibling.data<Bits>(), sibling_ref.data<Bits>(), sibling.nbytes()) == 0,
                  "SRVGG bias+PReLU must match stock bitwise");
            if (device == mx::Device::gpu) {
                check(std::find(addresses.begin(), addresses.end(), result.data<Bits>()) != addresses.end(),
                      "SRVGG fused output must reuse a poisoned pool address");
            }
        }

        // Real-CUGAN lrelu(x, 0.1f).
        {
            auto ref = stock_cugan_lrelu(snapshot);
            auto sibling_ref = mx::negative(snapshot);
            mx::eval(ref, sibling_ref);
            mx::synchronize();
            auto addresses = device == mx::Device::gpu ? poison_rrdb_pool(input, uint_dtype, qnan)
                                                       : std::vector<const void*>{};

            auto result = cugan_lrelu(input);
            auto sibling = mx::negative(input);
            check_compile_device(result, device, "Real-CUGAN lrelu must compile only on the GPU");
            mx::eval(result, sibling);
            mx::synchronize();
            check(result.flags().row_contiguous && sibling.flags().row_contiguous,
                  "Real-CUGAN shared consumers must produce contiguous results");
            check(std::memcmp(input.data<Bits>(), x_before.data(), input.nbytes()) == 0,
                  "Real-CUGAN fusion must preserve shared input bits");
            check(std::memcmp(result.data<Bits>(), ref.data<Bits>(), result.nbytes()) == 0 &&
                      std::memcmp(sibling.data<Bits>(), sibling_ref.data<Bits>(), sibling.nbytes()) == 0,
                  "Real-CUGAN lrelu must match stock bitwise");
            check(result.data<Bits>()[0] == negative_zero, "Real-CUGAN lrelu must preserve negative zero");
            if (device == mx::Device::gpu) {
                check(std::find(addresses.begin(), addresses.end(), result.data<Bits>()) != addresses.end(),
                      "Real-CUGAN fused output must reuse a poisoned pool address");
            }
        }

        // Real-CUGAN 4x finish (standard and pro).
        for (bool pro : {false, true}) {
            auto ref = stock_cugan_finish_4x(y_snap, base_snap, pro);
            auto sibling_ref = mx::negative(y_snap);
            mx::eval(ref, sibling_ref);
            mx::synchronize();
            auto addresses = device == mx::Device::gpu
                                 ? poison_rrdb_pool<uint32_t>(ref, mx::uint32, 0x7fc51234u)
                                 : std::vector<const void*>{};

            auto result = cugan_finish_4x(y_in, base_in, pro);
            auto sibling = mx::negative(y_in);
            check_compile_device(result, device, "Real-CUGAN finish must compile only on the GPU");
            mx::eval(result, sibling);
            mx::synchronize();
            check(std::memcmp(y_in.data<Bits>(), y_before.data(), y_in.nbytes()) == 0,
                  "Real-CUGAN finish must preserve shared input bits");
            check(std::memcmp(result.data<uint32_t>(), ref.data<uint32_t>(), ref.nbytes()) == 0 &&
                      std::memcmp(sibling.data<Bits>(), sibling_ref.data<Bits>(), sibling.nbytes()) == 0,
                  "Real-CUGAN finish must match stock bitwise");
            if (device == mx::Device::gpu) {
                check(std::find(addresses.begin(), addresses.end(), result.data<uint32_t>()) != addresses.end(),
                      "Real-CUGAN finish output must reuse a poisoned pool address");
            }
        }
    }
}

void test_srvgg_and_cugan_fusion_dispatch() {
    check_srvgg_and_cugan_activations<uint16_t>(mx::float16, mx::uint16, 0x8000, 0x7e05, 0x3400, 0xb400);
    check_srvgg_and_cugan_activations<uint16_t>(mx::bfloat16, mx::uint16, 0x8000, 0x7fc5, 0x3e80, 0xbe80);
    check_srvgg_and_cugan_activations<uint32_t>(mx::float32, mx::uint32, 0x80000000, 0x7fc51234, 0x3e800000,
                                                0xbe800000);
    if (failures == 0) {
        std::puts("SRVGG and Real-CUGAN fusion GPU/CPU/GPU routing, signed zero, shared inputs and qNaN pool reuse passed");
    }
}

Array stock_compact_tile(const Model& m, const Array& input, int tile) {
    auto x = mx::astype(mx::expand_dims(input, 0), m.dtype);
    const int s = m.desc.scale;
    const int halo = m.desc.blocks + 2;
    auto tiles = tiled(x, halo, s, tile, [&](const Array& c, int, int) {
        auto y = c;
        for (int i = 0; i <= m.desc.blocks; ++i) {
            y = conv(m, y, "body." + std::to_string(2 * i), 1);
            const auto& a = m.get("body." + std::to_string(2 * i + 1) + ".weight");
            auto zero = Array(0.0f, y.dtype());
            y = mx::add(mx::maximum(y, zero), mx::multiply(a, mx::minimum(y, zero)));
        }
        y = conv(m, y, "body." + std::to_string(2 * m.desc.blocks + 2), 1);
        return mx::add(pixel_shuffle(y, s), nearest(c, s));
    });
    while (!tiles.step()) {
    }
    auto out = mx::astype(tiles.take(), mx::float32);
    return mx::squeeze(mx::clip(out, Array(0.0f), Array(1.0f)), 0);
}

Array stock_cugan_tile(const Model& m, const Array& input) {
    const int s = m.desc.scale;
    const auto g = cugan_geometry(s);
    auto img4 = mx::expand_dims(input, 0);
    const int h = rows(img4);
    const int w = cols(img4);
    auto x = mx::astype(img4, mx::float32);
    if (m.desc.pro) {
        x = mx::add(mx::multiply(x, Array(0.7f, mx::float32)), Array(0.15f, mx::float32));
    }
    const int qh = g.align * ((h + g.align - 1) / g.align);
    const int qw = g.align * ((w + g.align - 1) / g.align);
    auto xp = mx::astype(reflect_pad(x, g.pad, g.pad, g.pad + qh - h, g.pad + qw - w), m.dtype);
    mx::eval(xp);

    auto se = [&](Array& z, const std::string& p) {
        const Array mean = mx::mean(mx::astype(z, mx::float32), {0, 1, 2});
        auto v = mx::reshape(mean, {1, -1});
        auto hdn = mx::maximum(mx::add(mx::matmul(v, mx::transpose(m.get(p + ".conv1.weight"))),
                                       m.get(p + ".conv1.bias")),
                               Array(0.0f, mx::float32));
        auto gate = mx::sigmoid(
            mx::add(mx::matmul(hdn, mx::transpose(m.get(p + ".conv2.weight"))), m.get(p + ".conv2.bias")));
        z = mx::multiply(z, mx::astype(gate, z.dtype()));
    };
    auto uc = [&](const Array& in, const std::string& p) {
        auto y = stock_cugan_lrelu(conv(m, in, p + ".conv.0", 0));
        return stock_cugan_lrelu(conv(m, y, p + ".conv.2", 0));
    };
    auto u1 = [&]() {
        auto x1 = uc(xp, "unet1.conv1");
        auto x2 = stock_cugan_lrelu(conv(m, x1, "unet1.conv1_down", 0, 2));
        x2 = uc(x2, "unet1.conv2");
        se(x2, "unet1.conv2.seblock");
        x2 = stock_cugan_lrelu(conv_t(m, x2, "unet1.conv2_up", 2, 0));
        auto x3 = stock_cugan_lrelu(conv(m, mx::add(crop(x1, 4), x2), "unet1.conv3", 0));
        return conv_t(m, x3, "unet1.conv_bottom", 2, 3);
    }();
    auto y = [&]() {
        auto y1 = uc(u1, "unet2.conv1");
        auto y2 = stock_cugan_lrelu(conv(m, y1, "unet2.conv1_down", 0, 2));
        y2 = uc(y2, "unet2.conv2");
        se(y2, "unet2.conv2.seblock");
        auto y3 = stock_cugan_lrelu(conv(m, y2, "unet2.conv2_down", 0, 2));
        y3 = uc(y3, "unet2.conv3");
        se(y3, "unet2.conv3.seblock");
        y3 = stock_cugan_lrelu(conv_t(m, y3, "unet2.conv3_up", 2, 0));
        auto y4 = uc(mx::add(crop(y2, 4), y3), "unet2.conv4");
        se(y4, "unet2.conv4.seblock");
        y4 = stock_cugan_lrelu(conv_t(m, y4, "unet2.conv4_up", 2, 0));
        auto y5 = stock_cugan_lrelu(conv(m, mx::add(crop(y1, 16), y4), "unet2.conv5", 0));
        auto x0 = conv(m, y5, "unet2.conv_bottom", 0);
        auto out_y = mx::add(x0, crop(u1, 20));
        out_y = pixel_shuffle(crop(conv(m, out_y, "conv_final", 0), 1), 2);
        auto base = window(xp, g.pad, g.pad + qh, g.pad, g.pad + qw);
        out_y = mx::add(mx::astype(out_y, mx::float32), nearest(mx::astype(base, mx::float32), 4));
        if (m.desc.pro) {
            out_y = mx::divide(mx::subtract(out_y, Array(0.15f, mx::float32)), Array(0.7f, mx::float32));
        }
        return out_y;
    }();
    mx::eval(y);
    auto out = window(y, 0, s * h, 0, s * w);
    return mx::squeeze(mx::clip(out, Array(0.0f), Array(1.0f)), 0);
}

void test_srvgg_and_cugan_tile_peak() {
    constexpr int tile = 512;
    constexpr size_t mib = 1024 * 1024;
    const auto image = test_image(tile, tile);
    mx::eval(image);
    const RunOptions options{Tiling::exact, tile, 16, true};

    // SRVGGNetCompact x4v3 full tile peak and bitwise parity.
    {
        ModelDesc desc;
        desc.arch = Arch::compact;
        desc.blocks = 32;
        desc.features = 64;
        desc.scale = 4;
        const auto model = synthetic(desc, mx::float16, 2026);
        auto run_tile = [&](bool fused) {
            auto out = fused ? run(model, image, options, {}) : stock_compact_tile(model, image, tile);
            mx::eval(out);
            mx::synchronize();
            return out;
        };
        (void)run_tile(false);
        (void)run_tile(true);
        auto measure = [&](bool fused) {
            mx::synchronize();
            mx::clear_cache();
            const size_t active = mx::get_active_memory();
            mx::reset_peak_memory();
            auto out = run_tile(fused);
            const size_t peak = mx::get_peak_memory();
            check(peak >= active, "SRVGG MLX peak fell below active bytes");
            return std::pair{std::move(out), peak - active};
        };
        const auto [stock, stock_peak] = measure(false);
        const auto [fused, fused_peak] = measure(true);
        auto finite = mx::all(mx::isfinite(fused));
        mx::eval(finite);
        check(finite.item<bool>() && stock.shape() == fused.shape() &&
                  std::memcmp(stock.data<float>(), fused.data<float>(), stock.nbytes()) == 0,
              "SRVGG full tile must be finite and match stock bitwise");
        std::printf("SRVGG full tile stock peak=%zu fused peak=%zu bytes\n", stock_peak, fused_peak);
        check(stock_peak >= fused_peak + 512 * mib, "SRVGG full tile must save at least 512 MiB");
    }

    // Real-CUGAN UpCunet 4x (standard and pro) full tile peak and bitwise parity.
    for (bool pro : {false, true}) {
        ModelDesc desc;
        desc.arch = Arch::cugan;
        desc.scale = 4;
        desc.pro = pro;
        const auto model = synthetic(desc, mx::float16, pro ? 3031 : 3030);
        auto run_tile = [&](bool fused) {
            auto out = fused ? run(model, image, options, {}) : stock_cugan_tile(model, image);
            mx::eval(out);
            mx::synchronize();
            return out;
        };
        (void)run_tile(false);
        (void)run_tile(true);
        auto measure = [&](bool fused) {
            mx::synchronize();
            mx::clear_cache();
            const size_t active = mx::get_active_memory();
            mx::reset_peak_memory();
            auto out = run_tile(fused);
            const size_t peak = mx::get_peak_memory();
            check(peak >= active, "Real-CUGAN MLX peak fell below active bytes");
            return std::pair{std::move(out), peak - active};
        };
        const auto [stock, stock_peak] = measure(false);
        const auto [fused, fused_peak] = measure(true);
        auto finite = mx::all(mx::isfinite(fused));
        mx::eval(finite);
        check(finite.item<bool>() && stock.shape() == fused.shape() &&
                  std::memcmp(stock.data<float>(), fused.data<float>(), stock.nbytes()) == 0,
              "Real-CUGAN full tile must be finite and match stock bitwise");
        std::printf("Real-CUGAN %s full tile stock peak=%zu fused peak=%zu bytes\n",
                    pro ? "Pro" : "Std", stock_peak, fused_peak);
        check(stock_peak >= fused_peak + 48 * mib, "Real-CUGAN full tile must save at least 48 MiB");
    }
}

struct ScopedEnvVar {
    std::string name;
    std::optional<std::string> prev;

    ScopedEnvVar(const char* key, const char* value) : name(key) {
        if (const char* cur = std::getenv(key)) {
            prev = std::string(cur);
        }
        if (value) {
            setenv(name.c_str(), value, 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ~ScopedEnvVar() {
        if (prev) {
            setenv(name.c_str(), prev->c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;
};

struct ScopedDefaultDevice {
    mx::Device prev;

    explicit ScopedDefaultDevice(mx::Device target) : prev(mx::default_device()) {
        mx::set_default_device(target);
    }

    ~ScopedDefaultDevice() {
        mx::set_default_device(prev);
    }

    ScopedDefaultDevice(const ScopedDefaultDevice&) = delete;
    ScopedDefaultDevice& operator=(const ScopedDefaultDevice&) = delete;
};

bool poison_metal_pool_qnan_f32(const mx::Shape& shape, int count = 4) {
    mx::synchronize();
    mx::clear_cache();

    size_t nelems = 1;
    for (int d : shape) {
        nelems *= static_cast<size_t>(d);
    }
    const size_t nbytes = nelems * sizeof(uint32_t);

    std::set<const void*> addrs;
    {
        std::vector<Array> junk;
        junk.reserve(static_cast<size_t>(count));
        for (int k = 0; k < count; ++k) {
            auto buffer = mx::allocator::malloc(nbytes);
            void* raw = buffer.buffer().raw_ptr();
            Array a(std::move(buffer), shape, mx::float32);
            const uint32_t pattern = 0x7fc05173U + static_cast<uint32_t>(k);
            auto* dst = static_cast<uint32_t*>(raw);
            std::fill_n(dst, nelems, pattern);
            if (dst[0] != pattern || dst[nelems - 1] != pattern) {
                return false;
            }
            addrs.insert(raw);
            junk.push_back(std::move(a));
        }
        mx::synchronize();
    }
    if (addrs.size() != static_cast<size_t>(count)) {
        return false;
    }

    bool reused = false;
    {
        auto probe = mx::allocator::malloc(nbytes);
        void* raw = probe.buffer().raw_ptr();
        Array a(std::move(probe), shape, mx::float32);
        reused = addrs.contains(raw);
        auto* dst = static_cast<uint32_t*>(raw);
        std::fill_n(dst, nelems, 0x7fc05173U);
    }
    return reused;
}

void test_rrdb_pipeline_modes() {
    ModelDesc rrdb_desc{};
    rrdb_desc.arch = Arch::rrdb;
    rrdb_desc.blocks = 2;
    rrdb_desc.unshuffle = 1;
    rrdb_desc.scale = 4;
    const auto rrdb_model = synthetic(rrdb_desc, mx::float16, 4040);

    ModelDesc compact_desc{};
    compact_desc.arch = Arch::compact;
    compact_desc.blocks = 4;
    compact_desc.scale = 4;
    const auto compact_model = synthetic(compact_desc, mx::float16, 4041);

    const auto image = mx::random::uniform(0.0f, 1.0f, {32, 32, 3}, mx::float32, mx::random::key(4042));
    mx::eval(image);

    const RunOptions opt_whole{Tiling::whole, 32, 0, true};
    const RunOptions opt_exact{Tiling::exact, 16, 0, true};
    const RunOptions opt_halo{Tiling::halo, 16, 4, true};

    auto run_sync_ref = [&](const Model& model, const RunOptions& opt) {
        ScopedEnvVar off("VESPERFORGE_UPSCALE_PIPE", "0");
        auto out = mx::contiguous(run(model, image, opt, {}));
        mx::eval(out);
        mx::synchronize();
        return out;
    };

    const auto ref_whole = run_sync_ref(rrdb_model, opt_whole);
    const auto ref_exact = run_sync_ref(rrdb_model, opt_exact);
    const auto ref_halo = run_sync_ref(rrdb_model, opt_halo);

    struct Case {
        const char* name;
        mx::Device device;
        const char* env_value;
        const Model* model;
        RunOptions opt;
        const Array* ref;
        uint64_t expected_steps;
        bool poison;
    };
    const Case cases[] = {
        {"gpu_rrdb_whole", mx::Device::gpu, nullptr, &rrdb_model, opt_whole, &ref_whole, 5, true},
        {"gpu_rrdb_exact_2x2", mx::Device::gpu, nullptr, &rrdb_model, opt_exact, &ref_exact, 32, true},
        {"gpu_rrdb_halo_2x2", mx::Device::gpu, nullptr, &rrdb_model, opt_halo, &ref_halo, 24, true},
        {"gpu_rrdb_whole_off", mx::Device::gpu, "0", &rrdb_model, opt_whole, &ref_whole, 0, false},
        {"gpu_rrdb_exact_off", mx::Device::gpu, "0", &rrdb_model, opt_exact, &ref_exact, 0, false},
        {"gpu_rrdb_halo_off", mx::Device::gpu, "0", &rrdb_model, opt_halo, &ref_halo, 0, false},
        {"cpu_rrdb_whole_default", mx::Device::cpu, nullptr, &rrdb_model, opt_whole, nullptr, 0, false},
        {"gpu_compact_untouched", mx::Device::gpu, nullptr, &compact_model, opt_whole, nullptr, 0, false},
    };

    for (const auto& c : cases) {
        ScopedDefaultDevice dev(c.device);
        ScopedEnvVar env("VESPERFORGE_UPSCALE_PIPE", c.env_value);
        if (c.poison && c.ref) {
            check(poison_metal_pool_qnan_f32(c.ref->shape()),
                  (std::string(c.name) + "_poison_reuse").c_str());
        }
        const uint64_t before = rrdb_pipe_step_count();
        const auto out = mx::contiguous(run(*c.model, image, c.opt, {}));
        mx::eval(out);
        mx::synchronize();
        const uint64_t delta = rrdb_pipe_step_count() - before;
        check(delta == c.expected_steps, (std::string(c.name) + "_step_count").c_str());
        check(mx::all(mx::isfinite(out)).item<bool>(), (std::string(c.name) + "_finite").c_str());
        if (c.ref) {
            const bool eq = out.shape() == c.ref->shape() && out.dtype() == c.ref->dtype() &&
                            std::memcmp(out.data<void>(), c.ref->data<void>(), out.nbytes()) == 0;
            check(eq, (std::string(c.name) + "_0ulp_memcmp").c_str());
        }
        std::printf("RRDB pipeline case %s: steps=%llu\n",
                    c.name, static_cast<unsigned long long>(delta));
    }
}

}  // namespace

int main(int argc, char** argv) {
    int size = 64;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--size") {
            size = std::max(16, std::atoi(argv[i + 1]));
        }
    }
    try {
        if (!mx::is_available(mx::Device::gpu)) {
            throw std::runtime_error("native upscale tests require a GPU");
        }
        mx::set_default_device(mx::Device::gpu);
        test_rrdb_fusion_dispatch();
        test_srvgg_and_cugan_fusion_dispatch();
        test_rrdb_pipeline_modes();
        if (failures != 0) {
            return 1;
        }
        test_rrdb_tile_peak();
        test_srvgg_and_cugan_tile_peak();
        layout_checks();
        auto rrdb = [](int blocks, int unshuffle) {
            ModelDesc d;
            d.arch = Arch::rrdb;
            d.blocks = blocks;
            d.unshuffle = unshuffle;
            d.scale = 4 / unshuffle;
            return d;
        };
        ModelDesc compact;
        compact.arch = Arch::compact;
        compact.blocks = 32;
        compact.scale = 4;
        auto cugan = [](int scale, bool pro) {
            ModelDesc d;
            d.arch = Arch::cugan;
            d.scale = scale;
            d.pro = pro;
            return d;
        };
        const int h = size - 3;
        const int w = size + 9;
        const Topology all[] = {
            {"RRDBNet x4 (23)", rrdb(23, 1), h, w, 24},
            {"RRDBNet x2 (23, unsh)", rrdb(23, 2), h, w, 32},
            {"RRDBNet anime 6B", rrdb(6, 1), h, w, 24},
            {"SRVGGNetCompact x4v3", compact, h, w, 20},
            {"UpCunet 2x", cugan(2, false), h, w, 24},
            {"UpCunet 3x", cugan(3, false), h, w, 24},
            {"UpCunet 4x", cugan(4, false), h, w, 24},
            {"UpCunet Pro 2x", cugan(2, true), h, w, 24},
            {"UpCunet Pro 3x", cugan(3, true), h, w, 24},
        };
        for (const auto& t : all) {
            topology(t);
        }

        // Fused nearest2x, bias+lrelu, and bias+scaled_residual 0-ULP and guard checks.
        if (mx::default_device() == mx::Device::gpu) {
            struct ScopedEnv {
                const char* key;
                std::optional<std::string> prev;
                ScopedEnv(const char* k, const char* val) : key(k) {
                    if (const char* p = std::getenv(k)) prev = p;
                    setenv(k, val, 1);
                }
                ~ScopedEnv() {
                    if (prev) setenv(key, prev->c_str(), 1);
                    else unsetenv(key);
                }
            };
            auto bit_eq = [&](const Array& a, const Array& b) {
                auto ac = mx::contiguous(a);
                auto bc = mx::contiguous(b);
                mx::eval(ac, bc);
                mx::synchronize();
                return ac.dtype() == bc.dtype() && ac.shape() == bc.shape() &&
                       ac.nbytes() == bc.nbytes() &&
                       std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
            };
            auto check_cond = [&](bool ok, const char* label) {
                if (!ok) {
                    std::printf("FAIL %s\n", label);
                    ++failures;
                }
            };
            auto make_vals = [](const mx::Shape& shape, mx::Dtype dt, int seed) {
                size_t n = 1;
                for (int d : shape) n *= static_cast<size_t>(d);
                std::vector<float> buf(n);
                for (size_t i = 0; i < n; ++i) {
                    const int idx = static_cast<int>(i % 251u) - 125;
                    buf[i] = static_cast<float>(idx + (seed % 7)) * 0.03125f;
                }
                auto a = mx::astype(Array(buf.data(), shape, mx::float32), dt);
                mx::eval(a);
                return a;
            };
            for (mx::Dtype dt : {mx::float16, mx::bfloat16, mx::float32}) {
                const auto x = make_vals({1, 16, 20, 16}, dt, 1);
                const auto y = make_vals({1, 16, 20, 16}, dt, 3);
                const auto bias = make_vals({16}, dt, 5);
                Array n_fused(0.0f), n_stock(0.0f);
                Array l_fused(0.0f), l_stock(0.0f);
                Array r_fused(0.0f), r_stock(0.0f);
                {
                    ScopedEnv on("VESPERFORGE_UPSCALE_FUSED", "1");
                    vf::upscale::reset_upscale_fused_hit_counts();
                    n_fused = vf::upscale::nearest_upsample_2x(x);
                    l_fused = vf::upscale::bias_lrelu_fused(y, bias, 0.2f);
                    r_fused = vf::upscale::bias_scaled_residual_fused(x, y, bias, 0.2f, true);
                    const auto h = vf::upscale::upscale_fused_hit_counts();
                    check_cond(h.nearest2x == 1 && h.bias_lrelu == 1 && h.bias_scaled_residual == 1,
                               "upscale_fused_positive_hits");
                }
                {
                    ScopedEnv off("VESPERFORGE_UPSCALE_FUSED", "0");
                    vf::upscale::reset_upscale_fused_hit_counts();
                    n_stock = vf::upscale::nearest_upsample_2x(x);
                    l_stock = vf::upscale::bias_lrelu_fused(y, bias, 0.2f);
                    r_stock = vf::upscale::bias_scaled_residual_fused(x, y, bias, 0.2f, true);
                    const auto h = vf::upscale::upscale_fused_hit_counts();
                    check_cond(h.nearest2x == 0 && h.bias_lrelu == 0 && h.bias_scaled_residual == 0,
                               "upscale_fused_off_zero_hits");
                }
                check_cond(bit_eq(n_fused, n_stock), "upscale_nearest2x_0ulp");
                check_cond(bit_eq(l_fused, l_stock), "upscale_bias_lrelu_0ulp");
                check_cond(bit_eq(r_fused, r_stock), "upscale_bias_scaled_residual_0ulp");
            }
            // Negative-zero input with negative-zero bias so all 3 ops preserve -0.0 (0x8000).
            {
                std::vector<uint16_t> raw(1 * 8 * 8 * 16, 0x8000u);
                std::vector<uint16_t> braw(16, 0x8000u);
                auto xn0 = mx::view(Array(raw.data(), {1, 8, 8, 16}, mx::uint16), mx::float16);
                auto bz = mx::view(Array(braw.data(), {16}, mx::uint16), mx::float16);
                mx::eval(xn0, bz);
                Array n_f(0.0f), n_s(0.0f), l_f(0.0f), l_s(0.0f), r_f(0.0f), r_s(0.0f);
                {
                    ScopedEnv on("VESPERFORGE_UPSCALE_FUSED", "1");
                    vf::upscale::reset_upscale_fused_hit_counts();
                    n_f = vf::upscale::nearest_upsample_2x(xn0);
                    l_f = vf::upscale::bias_lrelu_fused(xn0, bz, 0.2f);
                    r_f = vf::upscale::bias_scaled_residual_fused(xn0, xn0, bz, 0.2f, true);
                    const auto h = vf::upscale::upscale_fused_hit_counts();
                    check_cond(h.nearest2x == 1 && h.bias_lrelu == 1 && h.bias_scaled_residual == 1,
                               "upscale_neg0_hits");
                }
                {
                    ScopedEnv off("VESPERFORGE_UPSCALE_FUSED", "0");
                    n_s = vf::upscale::nearest_upsample_2x(xn0);
                    l_s = vf::upscale::bias_lrelu_fused(xn0, bz, 0.2f);
                    r_s = vf::upscale::bias_scaled_residual_fused(xn0, xn0, bz, 0.2f, true);
                }
                auto has_neg0_u16 = [](const Array& a) {
                    auto ac = mx::contiguous(mx::view(a, mx::uint16));
                    mx::eval(ac);
                    mx::synchronize();
                    const auto* p = ac.data<uint16_t>();
                    for (size_t i = 0; i < ac.size(); ++i) {
                        if (p[i] == 0x8000u) return true;
                    }
                    return false;
                };
                check_cond(bit_eq(n_f, n_s) && bit_eq(l_f, l_s) && bit_eq(r_f, r_s) &&
                               has_neg0_u16(n_f) && has_neg0_u16(l_f) && has_neg0_u16(r_f),
                           "upscale_neg0_0ulp_and_signbit");
            }
            // FP16 extremes: saturation (+/-65504), +/-Inf, canonical/non-canonical qNaN (0x7e00, 0x7e01).
            {
                const std::array<uint16_t, 8> ext_bits = {
                    0x7bffu, 0xfbffu, 0x7c00u, 0xfc00u, 0x7e00u, 0x7e01u, 0x3c00u, 0xbc00u
                };
                std::vector<uint16_t> x_raw(1 * 2 * 4 * 8), y_raw(1 * 2 * 4 * 8), b_raw(8, 0x0000u);
                for (size_t i = 0; i < x_raw.size(); ++i) {
                    x_raw[i] = ext_bits[i % ext_bits.size()];
                    y_raw[i] = ext_bits[(i + 1) % ext_bits.size()];
                }
                auto xe = mx::view(Array(x_raw.data(), {1, 2, 4, 8}, mx::uint16), mx::float16);
                auto ye = mx::view(Array(y_raw.data(), {1, 2, 4, 8}, mx::uint16), mx::float16);
                auto be = mx::view(Array(b_raw.data(), {8}, mx::uint16), mx::float16);
                auto y_zero = mx::zeros({1, 2, 4, 8}, mx::float16);
                mx::eval(xe, ye, be, y_zero);
                Array lf(0.0f), ls(0.0f), rf(0.0f), rs(0.0f), rsf(0.0f), rss(0.0f);
                {
                    ScopedEnv on("VESPERFORGE_UPSCALE_FUSED", "1");
                    vf::upscale::reset_upscale_fused_hit_counts();
                    lf = vf::upscale::bias_lrelu_fused(ye, be, 0.2f);
                    rf = vf::upscale::bias_scaled_residual_fused(xe, ye, be, 0.2f, true);
                    rsf = vf::upscale::bias_scaled_residual_fused(xe, y_zero, be, 0.2f, true);
                    const auto h = vf::upscale::upscale_fused_hit_counts();
                    check_cond(h.bias_lrelu == 1 && h.bias_scaled_residual == 2,
                               "upscale_fp16_extremes_hits");
                }
                {
                    ScopedEnv off("VESPERFORGE_UPSCALE_FUSED", "0");
                    ls = vf::upscale::bias_lrelu_fused(ye, be, 0.2f);
                    rs = vf::upscale::bias_scaled_residual_fused(xe, ye, be, 0.2f, true);
                    rss = vf::upscale::bias_scaled_residual_fused(xe, y_zero, be, 0.2f, true);
                }
                check_cond(bit_eq(lf, ls) && bit_eq(rf, rs) && bit_eq(rsf, rss),
                           "upscale_fp16_extremes_qnan_0ulp");
            }
            // Negative and boundary cases inside env=1: small <8 tensors, C=4 vs C=8, lazy non-contiguous, astype(lazy_nc).
            {
                ScopedEnv on("VESPERFORGE_UPSCALE_FUSED", "1");
                auto base = make_vals({1, 8, 8, 16}, mx::float16, 7);
                auto lazy_nc = mx::transpose(base, {0, 2, 1, 3});
                auto base_f32 = make_vals({1, 8, 8, 16}, mx::float32, 7);
                auto astype_nc = mx::astype(mx::transpose(base_f32, {0, 2, 1, 3}), mx::float16);
                auto tiny4 = make_vals({1, 1, 1, 4}, mx::float16, 8);
                auto c4 = make_vals({1, 8, 8, 4}, mx::float16, 9);
                auto c8 = make_vals({1, 8, 8, 8}, mx::float16, 10);
                auto bad_c = make_vals({1, 8, 8, 6}, mx::float16, 11);
                auto bias4 = make_vals({4}, mx::float16, 12);
                auto bias6 = make_vals({6}, mx::float16, 13);
                auto bias8 = make_vals({8}, mx::float16, 14);
                auto bias16 = make_vals({16}, mx::float16, 15);
                vf::upscale::reset_upscale_fused_hit_counts();
                auto o1 = vf::upscale::nearest_upsample_2x(lazy_nc);
                auto o2 = vf::upscale::nearest_upsample_2x(bad_c);
                auto o3 = vf::upscale::nearest_upsample_2x(tiny4);
                auto o4 = vf::upscale::nearest_upsample_2x(astype_nc);
                auto o5 = vf::upscale::bias_lrelu_fused(lazy_nc, bias16, 0.2f);
                auto o6 = vf::upscale::bias_lrelu_fused(bad_c, bias6, 0.2f);
                auto o7 = vf::upscale::bias_lrelu_fused(c4, bias4, 0.2f);
                auto o8 = vf::upscale::bias_lrelu_fused(astype_nc, bias16, 0.2f);
                auto o9 = vf::upscale::bias_scaled_residual_fused(lazy_nc, lazy_nc, bias16, 0.2f, true);
                auto o10 = vf::upscale::bias_scaled_residual_fused(bad_c, bad_c, bias6, 0.2f, true);
                auto o11 = vf::upscale::bias_scaled_residual_fused(c4, c4, bias4, 0.2f, true);
                auto o12 = vf::upscale::bias_scaled_residual_fused(astype_nc, astype_nc, bias16, 0.2f, true);
                mx::eval(o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12);
                const auto h_neg = vf::upscale::upscale_fused_hit_counts();
                check_cond(h_neg.nearest2x == 0 && h_neg.bias_lrelu == 0 && h_neg.bias_scaled_residual == 0,
                           "upscale_negative_cases_zero_hits");

                // C=8 boundary must hit all 3 fused kernels (+1 each) and match stock bitwise.
                vf::upscale::reset_upscale_fused_hit_counts();
                auto c8_n = vf::upscale::nearest_upsample_2x(c8);
                auto c8_l = vf::upscale::bias_lrelu_fused(c8, bias8, 0.2f);
                auto c8_r = vf::upscale::bias_scaled_residual_fused(c8, c8, bias8, 0.2f, true);
                const auto h_c8 = vf::upscale::upscale_fused_hit_counts();
                check_cond(h_c8.nearest2x == 1 && h_c8.bias_lrelu == 1 && h_c8.bias_scaled_residual == 1,
                           "upscale_c8_boundary_hits");

                Array r_o3(0.0f), r_o4(0.0f), r_o7(0.0f), r_o8(0.0f), r_o11(0.0f), r_o12(0.0f);
                Array r_c8_n(0.0f), r_c8_l(0.0f), r_c8_r(0.0f);
                {
                    ScopedEnv off("VESPERFORGE_UPSCALE_FUSED", "0");
                    r_o3 = vf::upscale::nearest_upsample_2x(tiny4);
                    r_o4 = vf::upscale::nearest_upsample_2x(astype_nc);
                    r_o7 = vf::upscale::bias_lrelu_fused(c4, bias4, 0.2f);
                    r_o8 = vf::upscale::bias_lrelu_fused(astype_nc, bias16, 0.2f);
                    r_o11 = vf::upscale::bias_scaled_residual_fused(c4, c4, bias4, 0.2f, true);
                    r_o12 = vf::upscale::bias_scaled_residual_fused(astype_nc, astype_nc, bias16, 0.2f, true);
                    r_c8_n = vf::upscale::nearest_upsample_2x(c8);
                    r_c8_l = vf::upscale::bias_lrelu_fused(c8, bias8, 0.2f);
                    r_c8_r = vf::upscale::bias_scaled_residual_fused(c8, c8, bias8, 0.2f, true);
                }
                check_cond(bit_eq(o3, r_o3) && bit_eq(o4, r_o4) && bit_eq(o7, r_o7) &&
                               bit_eq(o8, r_o8) && bit_eq(o11, r_o11) && bit_eq(o12, r_o12) &&
                               bit_eq(c8_n, r_c8_n) && bit_eq(c8_l, r_c8_l) && bit_eq(c8_r, r_c8_r),
                           "upscale_negative_and_c8_parity");
            }
            // End-to-end RRDB full-chain fused hit-count check (verifies Broadcast bias unwrapping).
            {
                ScopedEnv on("VESPERFORGE_UPSCALE_FUSED", "1");
                ModelDesc desc;
                desc.blocks = 2;
                const auto model = synthetic(desc, mx::float16, 4321);
                const auto img = test_image(16, 16);
                mx::eval(img);
                vf::upscale::reset_upscale_fused_hit_counts();
                auto out = run(model, img, RunOptions{Tiling::whole, 512, 0, true}, {});
                mx::eval(out);
                const auto h = vf::upscale::upscale_fused_hit_counts();
                check_cond(h.nearest2x == 2 && h.bias_lrelu == 27 && h.bias_scaled_residual == 6,
                           "upscale_rrdb_full_chain_hit_counts");
            }
        }
        std::printf("peak MLX memory %.1f MiB\n", double(mx::get_peak_memory()) / (1 << 20));
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
        return 2;
    }
    std::printf(failures ? "%d FAILURES\n" : "all upscale parity checks passed\n", failures);
    return failures ? 1 : 0;
}
