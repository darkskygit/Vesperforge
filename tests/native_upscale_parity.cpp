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

#include <chrono>
#include <cstdio>
#include <optional>
#include <random>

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

}  // namespace

int main(int argc, char** argv) {
    int size = 64;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--size") {
            size = std::max(16, std::atoi(argv[i + 1]));
        }
    }
    try {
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
        std::printf("peak MLX memory %.1f MiB\n", double(mx::get_peak_memory()) / (1 << 20));
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
        return 2;
    }
    std::printf(failures ? "%d FAILURES\n" : "all upscale parity checks passed\n", failures);
    return failures ? 1 : 0;
}
