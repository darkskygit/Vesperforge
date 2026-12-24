// Metal 0-ULP parity and microbenchmark suite for GLM-5.3-Flash and Qwen3.8-27B prefill.
// Compile with the same MLX headers/library as build.rs:
//   c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_glm_qwen27_prefill_parity.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -o target/native_glm_qwen27_prefill_parity

#include "glm_mtp.hpp"
#include "qwen35.hpp"
#include "session_transaction.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace mx = mlx::core;
namespace glm = vf::glm53;
namespace mtp = vf::glm_mtp;
namespace qwen = vf::qwen35;
using vf::Array;
using vf::Weights;

int failures = 0;

void check(bool ok, const std::string& label) {
    if (!ok) {
        std::printf("FAIL %s\n", label.c_str());
        ++failures;
    }
}

uint64_t diff_bits(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return UINT64_MAX;
    }
    const auto view_type = a.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::sum(mx::astype(mx::not_equal(mx::view(a, view_type), mx::view(b, view_type)),
                              mx::uint64))
        .item<uint64_t>();
}

Array bf16_normal(const mx::Shape& shape, uint64_t seed, float scale = 1.0f) {
    return mx::astype(
        mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed)),
        mx::bfloat16);
}

Array fp32_normal(const mx::Shape& shape, uint64_t seed, float scale = 1.0f) {
    return mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed));
}

void add_bf16_linear(Weights& w, const std::string& name, int out_features, int in_features,
                     uint64_t seed, float scale = 0.02f) {
    auto weight = bf16_normal({out_features, in_features}, seed, scale);
    mx::eval(weight);
    w.tensors.emplace(name + ".weight", std::move(weight));
}

void add_q4_linear(Weights& w, const std::string& name, int out_features, int in_features,
                   uint64_t seed) {
    constexpr int group_size = 64;
    constexpr int bits = 4;
    auto packed = mx::random::bits({out_features, in_features * bits / 32}, 4,
                                   mx::random::key(seed));
    auto scales = mx::astype(
        mx::random::uniform(Array(0.005f), Array(0.02f), {out_features, in_features / group_size},
                            mx::float32, mx::random::key(seed + 1000)),
        mx::bfloat16);
    auto biases = mx::astype(mx::astype(scales, mx::float32) * (-7.5f), mx::bfloat16);
    mx::eval(packed, scales, biases);
    w.tensors.emplace(name + ".weight", std::move(packed));
    w.tensors.emplace(name + ".scales", std::move(scales));
    w.tensors.emplace(name + ".biases", std::move(biases));
    w.overrides.emplace(name, vf::Quant{group_size, bits});
}

struct BenchResult {
    double stock_ms = 0.0;
    double fused_ms = 0.0;
    double speedup = 1.0;
};

template <class StockFn, class FusedFn>
BenchResult bench_ab(StockFn&& stock, FusedFn&& fused, int iters = 9) {
    using Clock = std::chrono::steady_clock;
    auto time_once = [](auto& fn) {
        const auto t0 = Clock::now();
        fn();
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };
    // Warm up both paths.
    stock();
    fused();
    stock();
    fused();
    std::vector<double> stock_times(iters), fused_times(iters);
    for (int i = 0; i < iters; ++i) {
        if (i % 2 == 0) {
            stock_times[i] = time_once(stock);
            fused_times[i] = time_once(fused);
        } else {
            fused_times[i] = time_once(fused);
            stock_times[i] = time_once(stock);
        }
    }
    std::sort(stock_times.begin(), stock_times.end());
    std::sort(fused_times.begin(), fused_times.end());
    const double s = stock_times[iters / 2];
    const double f = fused_times[iters / 2];
    return {s, f, s / f};
}

void test_glm_mtp_fuse() {
    const std::vector<int> row_counts{1, 17, 256, 1024, 2048};
    Weights w;
    w.tensors.emplace(mtp::prefix + "enorm.weight", bf16_normal({glm::hidden}, 101, 0.5f));
    w.tensors.emplace(mtp::prefix + "hnorm.weight", bf16_normal({glm::hidden}, 102, 0.5f));
    add_bf16_linear(w, mtp::prefix + "eh_proj", glm::hidden, 2 * glm::hidden, 103, 0.02f);
    mx::eval(w.tensors.at(mtp::prefix + "enorm.weight"),
             w.tensors.at(mtp::prefix + "hnorm.weight"));

    for (int rows : row_counts) {
        auto emb = bf16_normal({rows, glm::hidden}, 200 + rows, 1.0f);
        auto hid = bf16_normal({rows, glm::hidden}, 300 + rows, 1.5f);
        mx::eval(emb, hid);

        auto ref = mtp::fuse_norms_stock(emb, hid, w.get(mtp::prefix + "enorm.weight"),
                                         w.get(mtp::prefix + "hnorm.weight"));
        auto got = mtp::fuse_norms_kernel(emb, hid, w.get(mtp::prefix + "enorm.weight"),
                                          w.get(mtp::prefix + "hnorm.weight"));
        mx::eval(ref, got);
        check(diff_bits(got, ref) == 0,
              "glm_mtp::fuse_norms 0-ULP rows=" + std::to_string(rows));

        setenv("VESPERFORGE_GLM_MTP_FUSE_KERNEL", "0", 1);
        auto proj_ref = mtp::fuse(w, hid, emb);
        setenv("VESPERFORGE_GLM_MTP_FUSE_KERNEL", "1", 1);
        const auto before_calls = mtp::fuse_kernel_calls;
        auto proj_got = mtp::fuse(w, hid, emb);
        mx::eval(proj_ref, proj_got);
        check(mtp::fuse_kernel_calls == before_calls + 1,
              "glm_mtp::fuse kernel activated rows=" + std::to_string(rows));
        check(diff_bits(proj_got, proj_ref) == 0,
              "glm_mtp::fuse end-to-end 0-ULP rows=" + std::to_string(rows));
    }

    for (int rows : {1024, 2048}) {
        auto emb = bf16_normal({rows, glm::hidden}, 400 + rows, 1.0f);
        auto hid = bf16_normal({rows, glm::hidden}, 500 + rows, 1.5f);
        mx::eval(emb, hid);
        const auto& enorm = w.get(mtp::prefix + "enorm.weight");
        const auto& hnorm = w.get(mtp::prefix + "hnorm.weight");
        const auto res = bench_ab(
            [&] {
                auto out = mtp::fuse_norms_stock(emb, hid, enorm, hnorm);
                mx::eval(out);
            },
            [&] {
                auto out = mtp::fuse_norms_kernel(emb, hid, enorm, hnorm);
                mx::eval(out);
            });
        std::printf("BENCH glm_mtp_fuse_norms rows=%d stock_ms=%.3f fused_ms=%.3f speedup=%.2fx\n",
                    rows, res.stock_ms, res.fused_ms, res.speedup);
    }
}

void test_glm_mtp_observe_sequence() {
    Weights w;
    w.tensors.emplace(mtp::prefix + "enorm.weight", bf16_normal({glm::hidden}, 1001, 0.5f));
    w.tensors.emplace(mtp::prefix + "hnorm.weight", bf16_normal({glm::hidden}, 1002, 0.5f));
    w.tensors.emplace(mtp::prefix + "input_layernorm.weight", bf16_normal({glm::hidden}, 1003, 0.5f));
    add_bf16_linear(w, mtp::prefix + "eh_proj", glm::hidden, 2 * glm::hidden, 1004, 0.02f);
    const std::string idx = mtp::attention + "indexer";
    add_bf16_linear(w, mtp::attention + "kv_a_proj_with_mqa", glm::rank, glm::hidden, 1005, 0.02f);
    w.tensors.emplace(mtp::attention + "kv_a_layernorm.weight", bf16_normal({glm::rank}, 1006, 0.5f));
    add_bf16_linear(w, idx + ".wk", glm::index_dim, glm::hidden, 1007, 0.02f);
    w.tensors.emplace(idx + ".k_norm.weight", fp32_normal({glm::index_dim}, 1008, 0.5f));
    w.tensors.emplace(idx + ".k_norm.bias", fp32_normal({glm::index_dim}, 1009, 0.05f));
    w.tensors.emplace(idx + ".index_kpool_compress_gate",
                      bf16_normal({glm::index_dim, glm::hidden}, 1010, 0.02f));
    w.tensors.emplace(idx + ".index_kpool_compress_ape",
                      bf16_normal({1, glm::pool_width, glm::index_dim}, 1011, 0.02f));
    for (const auto& [k, v] : w.tensors) {
        mx::eval(v);
    }

    const std::vector<int> chunk_rows{1024, 17, 1, 256, 1024, 2048};
    std::vector<Array> raws, embs;
    int total = 0;
    for (size_t i = 0; i < chunk_rows.size(); ++i) {
        raws.push_back(bf16_normal({chunk_rows[i], glm::hidden}, 2000 + i, 1.0f));
        embs.push_back(bf16_normal({chunk_rows[i], glm::hidden}, 3000 + i, 1.0f));
        mx::eval(raws.back(), embs.back());
        total += chunk_rows[i];
    }

    const auto run_seq = [&](bool async_mode) {
        setenv("VESPERFORGE_GLM_MTP_ASYNC_OBSERVE", async_mode ? "1" : "0", 1);
        mtp::State state(total + 64);
        for (size_t i = 0; i < chunk_rows.size(); ++i) {
            mtp::observe(w, state, raws[i], embs[i], static_cast<uint32_t>(i + 1));
        }
        mtp::sync(state);
        return state;
    };

    auto sync_state = run_seq(false);
    auto async_state = run_seq(true);
    check(sync_state.cache.latent.size() == total - 1 &&
          async_state.cache.latent.size() == total - 1,
          "glm_mtp::observe latent length");
    check(diff_bits(async_state.cache.latent.active(), sync_state.cache.latent.active()) == 0,
          "glm_mtp::observe latent 0-ULP");
    check(diff_bits(async_state.cache.pools.active(), sync_state.cache.pools.active()) == 0,
          "glm_mtp::observe pools 0-ULP");
    check(async_state.cache.keys_tail.has_value() == sync_state.cache.keys_tail.has_value(),
          "glm_mtp::observe keys_tail presence");
    if (sync_state.cache.keys_tail) {
        check(diff_bits(*async_state.cache.keys_tail, *sync_state.cache.keys_tail) == 0,
              "glm_mtp::observe keys_tail 0-ULP");
        check(diff_bits(*async_state.cache.gate_tail, *sync_state.cache.gate_tail) == 0,
              "glm_mtp::observe gate_tail 0-ULP");
    }
    check(async_state.pending.has_value() && sync_state.pending.has_value() &&
          diff_bits(*async_state.pending, *sync_state.pending) == 0,
          "glm_mtp::observe pending 0-ULP");

    // Benchmark multi-chunk sequence overlapped with simulated trunk work.
    constexpr int bench_chunks = 8;
    auto b_raw = bf16_normal({1024, glm::hidden}, 4001, 1.0f);
    auto b_emb = bf16_normal({1024, glm::hidden}, 4002, 1.0f);
    auto trunk_w = bf16_normal({glm::hidden, glm::hidden}, 4003, 0.02f);
    mx::eval(b_raw, b_emb, trunk_w);

    const auto run_bench = [&](bool async_mode) {
        setenv("VESPERFORGE_GLM_MTP_ASYNC_OBSERVE", async_mode ? "1" : "0", 1);
        mtp::State state(bench_chunks * 1024 + 64);
        for (int c = 0; c < bench_chunks; ++c) {
            auto trunk_work = mx::matmul(b_raw, trunk_w);
            mx::eval(trunk_work);
            mtp::observe(w, state, b_raw, b_emb, 1);
        }
        mtp::sync(state);
    };
    const auto res = bench_ab(
        [&] { run_bench(false); },
        [&] { run_bench(true); },
        7);
    std::printf("BENCH glm_mtp_observe_8x1024 sync_ms=%.3f async_ms=%.3f speedup=%.2fx\n",
                res.stock_ms, res.fused_ms, res.speedup);
    unsetenv("VESPERFORGE_GLM_MTP_ASYNC_OBSERVE");
}

void test_glm_clamped_swiglu() {
    const std::vector<int> row_counts{1, 17, 256, 1024, 2048};
    for (int cols : {vf::glm_prefill_moe::intermediate, 12288}) {
        for (int rows : row_counts) {
            auto gate = bf16_normal({rows, cols}, 5000 + rows + cols, 6.0f);
            auto up = bf16_normal({rows, cols}, 6000 + rows + cols, 6.0f);
            mx::eval(gate, up);

            auto ref = vf::glm_prefill_moe::clamped_swiglu(gate, up);
            setenv("VESPERFORGE_GLM_SWIGLU_KERNEL", "1", 1);
            const auto before = glm::clamped_swiglu_kernel_calls;
            auto got = glm::swiglu(gate, up);
            mx::eval(ref, got);
            check(glm::clamped_swiglu_kernel_calls == before + 1,
                  "glm53::swiglu kernel activated rows=" + std::to_string(rows) +
                      " cols=" + std::to_string(cols));
            check(diff_bits(got, ref) == 0,
                  "glm53::swiglu 0-ULP rows=" + std::to_string(rows) +
                      " cols=" + std::to_string(cols));
        }
    }
    for (auto [rows, cols] : {std::pair{1024, 12288}, std::pair{4096, 2048}}) {
        auto gate = bf16_normal({rows, cols}, 7000 + rows, 6.0f);
        auto up = bf16_normal({rows, cols}, 8000 + rows, 6.0f);
        mx::eval(gate, up);
        const auto res = bench_ab(
            [&] {
                auto out = vf::glm_prefill_moe::clamped_swiglu(gate, up);
                mx::eval(out);
            },
            [&] {
                auto out = glm::clamped_swiglu_kernel(gate, up);
                mx::eval(out);
            });
        std::printf("BENCH glm_clamped_swiglu shape=%dx%d stock_ms=%.3f fused_ms=%.3f speedup=%.2fx\n",
                    rows, cols, res.stock_ms, res.fused_ms, res.speedup);
    }
}

void test_qwen_swiglu() {
    const std::vector<int> row_counts{1, 17, 256, 1024, 2048};
    for (int rows : row_counts) {
        auto gate = bf16_normal({rows, qwen::intermediate_size}, 9000 + rows, 4.0f);
        auto up = bf16_normal({rows, qwen::intermediate_size}, 10000 + rows, 4.0f);
        mx::eval(gate, up);

        auto ref = qwen::swiglu_stock(gate, up);
        setenv("VESPERFORGE_QWEN_SWIGLU_KERNEL", "1", 1);
        const auto before = qwen::swiglu_kernel_calls;
        auto got = qwen::swiglu_exact(gate, up);
        mx::eval(ref, got);
        check(qwen::swiglu_kernel_calls == before + 1,
              "qwen35::swiglu_exact kernel activated rows=" + std::to_string(rows));
        check(diff_bits(got, ref) == 0,
              "qwen35::swiglu_exact 0-ULP rows=" + std::to_string(rows));
    }

    for (int rows : {1024, 2048}) {
        auto gate = bf16_normal({rows, qwen::intermediate_size}, 11000 + rows, 4.0f);
        auto up = bf16_normal({rows, qwen::intermediate_size}, 12000 + rows, 4.0f);
        mx::eval(gate, up);
        const auto res = bench_ab(
            [&] {
                auto out = qwen::swiglu_stock(gate, up);
                mx::eval(out);
            },
            [&] {
                auto out = qwen::swiglu_kernel(gate, up);
                mx::eval(out);
            });
        std::printf("BENCH qwen_swiglu shape=%dx%d stock_ms=%.3f fused_ms=%.3f speedup=%.2fx\n",
                    rows, qwen::intermediate_size, res.stock_ms, res.fused_ms, res.speedup);
    }
}

void test_qwen_mlp() {
    const std::string name = "mlp";
    Weights w;
    add_q4_linear(w, name + ".gate_proj", qwen::intermediate_size, qwen::hidden_size, 14001);
    add_q4_linear(w, name + ".up_proj", qwen::intermediate_size, qwen::hidden_size, 14002);
    add_q4_linear(w, name + ".down_proj", qwen::hidden_size, qwen::intermediate_size, 14003);
    const auto kernel_mlp = [&](const Array& x) {
        return w.linear(qwen::swiglu_exact(w.linear(x, name + ".gate_proj"),
                                           w.linear(x, name + ".up_proj")),
                        name + ".down_proj");
    };

    for (int rows : {1, 64, 127, 128, 1024, 2048, 2049, 2500, 3073, 4096}) {
        const auto label = " rows=" + std::to_string(rows);
        auto x = bf16_normal({rows, qwen::hidden_size}, 14100 + rows, 0.5f);
        mx::eval(x);
        setenv("VESPERFORGE_QWEN_SWIGLU_KERNEL", "0", 1);
        auto stock = qwen::mlp(w, name, x);
        mx::eval(stock);
        setenv("VESPERFORGE_QWEN_SWIGLU_KERNEL", "1", 1);
        auto kernel = kernel_mlp(x);
        mx::eval(kernel);
        check(mx::all(mx::isfinite(stock)).item<bool>(), "qwen35::mlp finite reference" + label);

        // Fill the buffer cache with NaN buffers of the output size, then require one of them back.
        mx::synchronize();
        mx::clear_cache();
        std::vector<const void*> poisoned;
        {
            std::vector<Array> poison;
            for (int i = 0; i < 12; ++i) {
                poison.push_back(mx::full(stock.shape(), std::numeric_limits<float>::quiet_NaN(),
                                          mx::bfloat16));
            }
            mx::eval(poison);
            mx::synchronize();
            for (const auto& array : poison) {
                poisoned.push_back(array.buffer().ptr());
            }
        }
        const auto calls = qwen::swiglu_kernel_calls;
        auto got = qwen::mlp(w, name, x);
        check(qwen::swiglu_kernel_calls == calls + (rows < 128 ? 1 : 0),
              "qwen35::mlp keeps the custom kernel below 128 rows" + label);
        const bool halves = std::string(got.primitive().name()) == "Concatenate";
        check(halves == (rows > 2048), "qwen35::mlp splits above 2,048 rows" + label);
        if (halves) {
            check(got.inputs().size() == 2 && got.inputs()[0].shape(0) >= 1024 &&
                      got.inputs()[0].shape(0) % 64 == 0 && got.inputs()[1].shape(0) >= 1024,
                  "qwen35::mlp halves keep 1,024 rows" + label);
        }
        mx::eval(got);
        check(std::find(poisoned.begin(), poisoned.end(), got.buffer().ptr()) != poisoned.end(),
              "qwen35::mlp output reuses a poisoned buffer" + label);
        check(diff_bits(got, stock) == 0, "qwen35::mlp 0-ULP against stock" + label);
        check(diff_bits(got, kernel) == 0, "qwen35::mlp 0-ULP against the custom kernel" + label);
    }

    constexpr int rows = 4096;
    auto x = bf16_normal({rows, qwen::hidden_size}, 14500, 0.5f);
    auto wide = bf16_normal({rows, qwen::intermediate_size}, 14501, 4.0f);
    mx::eval(x, wide);
    const auto peak = [](const auto& build) {
        mx::synchronize();
        mx::clear_cache();
        const auto active = mx::get_active_memory();
        mx::reset_peak_memory();
        {
            auto out = build();
            mx::eval(out);
            mx::synchronize();
        }
        return mx::get_peak_memory() - active;
    };
    const auto lazy_swiglu = [&](auto swiglu) {
        return [&, swiglu] { return swiglu(mx::negative(wide), mx::abs(wide)); };
    };
    // Both inputs are live when SwiGLU allocates, so donation saves exactly one buffer.
    const auto kernel_swiglu = peak(lazy_swiglu(
        [](const Array& gate, const Array& up) { return qwen::swiglu_exact(gate, up); }));
    const auto in_place = peak(lazy_swiglu(
        [](const Array& gate, const Array& up) { return qwen::swiglu_in_place(gate, up); }));
    check(kernel_swiglu >= in_place + wide.nbytes(),
          "qwen35::swiglu_in_place saves one gate buffer");
    auto gate = mx::negative(wide);
    auto up = mx::abs(wide);
    mx::eval(gate, up);
    check(diff_bits(qwen::swiglu_in_place(gate, up), qwen::swiglu_stock(gate, up)) == 0,
          "qwen35::swiglu_in_place 0-ULP against stock at sigma 4");
    // Reusing the gate buffer takes one layer from three [rows, 17408] buffers to two. The
    // halves only keep that bound here: two wide buffers, one output and its joined copy when
    // no command buffer has completed. They lower the peak of multi-layer prefill, which this
    // single layer does not measure. The graph checks above cover the split itself.
    const auto whole = peak([&] { return kernel_mlp(x); });
    const auto halves = peak([&] { return qwen::mlp(w, name, x); });
    check(whole >= 3 * wide.nbytes(), "custom kernel MLP holds three wide buffers");
    check(halves <= 2 * wide.nbytes() + 2 * x.nbytes() + (1 << 20),
          "qwen35::mlp in-place reuse holds two wide buffers in one split layer");
    std::printf("PEAK qwen_mlp rows=%d swiglu_kernel=%zu swiglu_in_place=%zu whole=%zu halves=%zu\n",
                rows, kernel_swiglu, in_place, whole, halves);
    unsetenv("VESPERFORGE_QWEN_SWIGLU_KERNEL");
}

void test_qwen_gdn_norm_silu_gate() {
    constexpr int hv = vf::gdn::value_heads;
    constexpr int d = vf::gdn::dim;
    auto norm_w = bf16_normal({d}, 13001, 0.4f);
    mx::eval(norm_w);

    const std::vector<int> row_counts{1, 17, 256, 1024, 2048};
    for (int rows : row_counts) {
        auto y = bf16_normal({1, rows, hv, d}, 13100 + rows, 1.5f);
        auto z = bf16_normal({rows, hv * d}, 13200 + rows, 2.5f);
        mx::eval(y, z);

        auto ref = qwen::gdn_norm_silu_gate_stock(y, z, norm_w, vf::attention_detail::eps);
        setenv("VESPERFORGE_QWEN_GDN_NORM_GATE_KERNEL", "1", 1);
        const auto before = qwen::gdn_norm_gate_kernel_calls;
        auto got = qwen::gdn_norm_silu_gate(y, z, norm_w, vf::attention_detail::eps);
        mx::eval(ref, got);
        check(qwen::gdn_norm_gate_kernel_calls == before + 1,
              "qwen35::gdn_norm_silu_gate kernel activated rows=" + std::to_string(rows));
        check(diff_bits(got, ref) == 0,
              "qwen35::gdn_norm_silu_gate 0-ULP rows=" + std::to_string(rows));
    }

    for (int rows : {1024, 2048}) {
        auto y = bf16_normal({1, rows, hv, d}, 14100 + rows, 1.5f);
        auto z = bf16_normal({rows, hv * d}, 14200 + rows, 2.5f);
        mx::eval(y, z);
        const auto res = bench_ab(
            [&] {
                auto out = qwen::gdn_norm_silu_gate_stock(y, z, norm_w, vf::attention_detail::eps);
                mx::eval(out);
            },
            [&] {
                auto out = qwen::gdn_norm_silu_gate_kernel(y, z, norm_w, vf::attention_detail::eps);
                mx::eval(out);
            });
        std::printf("BENCH qwen_gdn_norm_silu_gate shape=%dx%d stock_ms=%.3f fused_ms=%.3f speedup=%.2fx\n",
                    rows, hv * d, res.stock_ms, res.fused_ms, res.speedup);
    }
}

void test_qwen_full_gate() {
    const std::vector<int> row_counts{1, 17, 256, 1024, 2048};
    for (int rows : row_counts) {
        auto att = bf16_normal({qwen::query_heads, rows, qwen::head_dim}, 15000 + rows, 1.5f);
        auto qg = bf16_normal({rows, 2 * qwen::query_width}, 16000 + rows, 3.0f);
        mx::eval(att, qg);

        auto ref = qwen::full_gate_stock(att, qg);
        setenv("VESPERFORGE_QWEN_FULL_GATE_KERNEL", "1", 1);
        const auto before = qwen::full_gate_kernel_calls;
        auto got = qwen::full_gate_output(att, qg);
        mx::eval(ref, got);
        check(qwen::full_gate_kernel_calls == before + 1,
              "qwen35::full_gate_output kernel activated rows=" + std::to_string(rows));
        check(diff_bits(got, ref) == 0,
              "qwen35::full_gate_output 0-ULP rows=" + std::to_string(rows));
    }

    for (int rows : {1024, 2048}) {
        auto att = bf16_normal({qwen::query_heads, rows, qwen::head_dim}, 17000 + rows, 1.5f);
        auto qg = bf16_normal({rows, 2 * qwen::query_width}, 18000 + rows, 3.0f);
        mx::eval(att, qg);
        const auto res = bench_ab(
            [&] {
                auto out = qwen::full_gate_stock(att, qg);
                mx::eval(out);
            },
            [&] {
                auto out = qwen::full_gate_kernel(att, qg);
                mx::eval(out);
            });
        std::printf("BENCH qwen_full_gate shape=%dx%d stock_ms=%.3f fused_ms=%.3f speedup=%.2fx\n",
                    rows, qwen::query_width, res.stock_ms, res.fused_ms, res.speedup);
    }
}

Weights build_qwen_layers(int num_layers) {
    Weights w;
    constexpr int h = qwen::hidden_size;
    constexpr int inter = qwen::intermediate_size;
    constexpr int gdn_c = vf::gdn::channels;
    constexpr int gdn_v = vf::gdn::value_heads * vf::gdn::dim;
    constexpr int gdn_hv = vf::gdn::value_heads;
    constexpr int full_q = 2 * qwen::query_heads * qwen::head_dim;
    constexpr int full_kv = qwen::kv_heads * qwen::head_dim;

    for (int i = 0; i < num_layers; ++i) {
        const std::string p = "language_model.model.layers." + std::to_string(i);
        const uint64_t s = 20000ULL + i * 100ULL;
        const bool linear = (i % 4 != 3);
        w.tensors.emplace(p + ".input_layernorm.weight", bf16_normal({h}, s + 1, 0.3f));
        w.tensors.emplace(p + ".post_attention_layernorm.weight", bf16_normal({h}, s + 2, 0.3f));
        add_q4_linear(w, p + ".mlp.gate_proj", inter, h, s + 10);
        add_q4_linear(w, p + ".mlp.up_proj", inter, h, s + 12);
        add_q4_linear(w, p + ".mlp.down_proj", h, inter, s + 14);
        if (linear) {
            const std::string la = p + ".linear_attn";
            add_q4_linear(w, la + ".in_proj_qkv", gdn_c, h, s + 20);
            add_q4_linear(w, la + ".in_proj_z", gdn_v, h, s + 22);
            add_bf16_linear(w, la + ".in_proj_a", gdn_hv, h, s + 24, 0.02f);
            add_bf16_linear(w, la + ".in_proj_b", gdn_hv, h, s + 25, 0.02f);
            w.tensors.emplace(la + ".conv1d.weight",
                              bf16_normal({gdn_c, vf::gdn::conv_width, 1}, s + 26, 0.3f));
            w.tensors.emplace(la + ".dt_bias", bf16_normal({gdn_hv}, s + 27, 0.2f));
            w.tensors.emplace(la + ".A_log", fp32_normal({gdn_hv}, s + 28, 0.4f));
            w.tensors.emplace(la + ".norm.weight", bf16_normal({vf::gdn::dim}, s + 29, 0.4f));
            add_q4_linear(w, la + ".out_proj", h, gdn_v, s + 30);
        } else {
            const std::string sa = p + ".self_attn";
            add_q4_linear(w, sa + ".q_proj", full_q, h, s + 40);
            add_q4_linear(w, sa + ".k_proj", full_kv, h, s + 42);
            add_q4_linear(w, sa + ".v_proj", full_kv, h, s + 44);
            add_q4_linear(w, sa + ".o_proj", h, qwen::query_width, s + 46);
            w.tensors.emplace(sa + ".q_norm.weight", bf16_normal({qwen::head_dim}, s + 48, 0.3f));
            w.tensors.emplace(sa + ".k_norm.weight", bf16_normal({qwen::head_dim}, s + 49, 0.3f));
        }
    }
    for (auto& [k, v] : w.tensors) {
        mx::eval(v);
    }
    return w;
}

Array position_ids(int start, int rows) {
    auto col = mx::reshape(mx::arange(start, start + rows, 1, mx::int32), {rows, 1});
    return mx::broadcast_to(col, {rows, 3});
}

void test_qwen_short_prefill(mx::Dtype dtype) {
    const vf::precision::Scope scope({.phase = vf::precision::Phase::prefill});
    constexpr int heads = qwen::query_heads;
    constexpr int kv_heads = qwen::kv_heads;
    constexpr int dim = qwen::head_dim;
    const bool use_nax = vf::qwen27_pair_sdpa::nax_available() &&
        (dtype != mx::float32 || mx::env::enable_tf32());
    const std::string name = "self_attn";
    const vf::attention_detail::RotaryEmbedding rotary;
    const auto normal = [&](const mx::Shape& shape, uint64_t seed, float scale = 1.0f) {
        return mx::astype(fp32_normal(shape, seed, scale), dtype);
    };
    Weights w;
    w.tensors.emplace(name + ".q_norm.weight", normal({dim}, 33001, 0.5f));
    w.tensors.emplace(name + ".k_norm.weight", normal({dim}, 33002, 0.5f));

    for (int rows : {1, 5, 6, 7, 8, 9, 16, 32, 33}) {
        const qwen::FullInputs inputs{
            normal({rows, 2 * qwen::query_width}, 33100 + rows),
            normal({rows, kv_heads * dim}, 33200 + rows),
            normal({rows, kv_heads * dim}, 33300 + rows),
        };
        const auto qg = mx::reshape(inputs.qg, {rows, heads, 2 * dim});
        const auto query = mx::slice(qg, {0, 0, 0}, {rows, heads, dim});
        const auto keys = mx::reshape(inputs.k, {rows, kv_heads, dim});
        const auto values = mx::transpose(mx::reshape(inputs.v, {rows, kv_heads, dim}), {1, 0, 2});

        // Exercise 127 and 128 active keys at every query length.
        for (int past : {0, 11, 127 - rows, 128 - rows, 4096}) {
            const int end = past + rows;
            const int capacity = end + 17;
            const auto pos = position_ids(past, rows);
            const auto project = [&](const Array& x, const std::string& norm) {
                return mx::transpose(vf::attention_detail::rope(qwen::norm(w, x, norm), pos, rotary),
                                     {1, 0, 2});
            };
            qwen::Cache cache;
            const auto make_bank = [&](const Array& block, std::optional<Array>& bank, uint64_t seed) {
                if (past == 0) return mx::contiguous(block);
                const auto prefix = normal({kv_heads, past, dim}, seed);
                const auto poison = mx::full({kv_heads, capacity, dim},
                                             Array(std::numeric_limits<float>::quiet_NaN()), dtype);
                bank = mx::slice_update(poison, prefix, {0, 0, 0}, prefix.shape());
                return mx::concatenate({prefix, block}, 1);
            };
            const auto expected_keys = make_bank(project(keys, name + ".k_norm.weight"), cache.keys, 33401);
            const auto expected_values = make_bank(values, cache.values, 33402);
            cache.length = past;

            // Compare with the original forced path wherever MLX supports it.
            const bool fused_ref = rows > 1 && (rows * (heads / kv_heads) <= 32 || rows > 8 || end >= 128);
            const auto attended = mx::fast::scaled_dot_product_attention(
                mx::expand_dims(project(query, name + ".q_norm.weight"), 0),
                mx::expand_dims(expected_keys, 0), mx::expand_dims(expected_values, 0),
                1.0f / 16.0f, -1, rows == 1 ? "" : "causal", {}, {}, fused_ref);
            const auto expected = qwen::full_gate_stock(mx::squeeze(attended, 0), inputs.qg);
            const auto actual = qwen::full_state(w, name, inputs, pos, cache, rotary);
            const auto label = std::string(dtype == mx::bfloat16 ? " bf16" : " fp32") +
                " rows=" + std::to_string(rows) + " past=" + std::to_string(past);
            check(mx::all(mx::isfinite(actual)).item<bool>() && diff_bits(actual, expected) == 0,
                  "qwen35::full_state finite and 0-ULP" + label);
            check(cache.length == end, "qwen35::full_state cache length" + label);
            const auto check_bank = [&](const Array& bank, const Array& ref, const char* kind,
                                        int poison_start) {
                const auto active = mx::slice(bank, {0, 0, 0}, {kv_heads, end, dim});
                check(diff_bits(active, ref) == 0, std::string("qwen35::full_state active ") + kind + label);
                if (past != 0) {
                    const auto bank_label = std::string("qwen35::full_state ") + kind + label;
                    check(bank.shape(1) == capacity, bank_label + " capacity");
                    if (poison_start < capacity) {
                        const auto tail = mx::slice(bank, {0, poison_start, 0}, {kv_heads, capacity, dim});
                        check(mx::all(mx::isnan(tail)).item<bool>(), bank_label + " poisoned tail");
                    }
                }
            };
            int value_poison_start = end;
            const int remainder = end % 32;
            if (past != 0 && rows > 8 && use_nax && remainder != 0 && capacity - end >= 32 - remainder) {
                value_poison_start += 32 - remainder;
                const auto padding = mx::slice(cache.values.value(), {0, end, 0},
                                               {kv_heads, value_poison_start, dim});
                check(diff_bits(padding, mx::zeros(padding.shape(), dtype)) == 0,
                      "qwen35::full_state zero V padding" + label);
            }
            check_bank(cache.keys.value(), expected_keys, "K", end);
            check_bank(cache.values.value(), expected_values, "V", value_poison_start);
        }
    }
}

void test_qwen_prefill_after_rollback() {
    if (!vf::qwen27_pair_sdpa::nax_available()) return;
    const vf::precision::Scope scope({.phase = vf::precision::Phase::prefill});
    constexpr int past = 24;
    constexpr int discarded_rows = 42;
    constexpr int retry_rows = 9;
    constexpr int end = past + retry_rows;
    constexpr int discarded_end = past + discarded_rows;
    constexpr int aligned_end = 64;
    constexpr int dim = qwen::head_dim;
    constexpr int kv_width = qwen::kv_heads * dim;
    const std::string name = "self_attn";
    const vf::attention_detail::RotaryEmbedding rotary;
    Weights w;
    w.tensors.emplace(name + ".q_norm.weight", mx::ones({dim}, mx::bfloat16));
    w.tensors.emplace(name + ".k_norm.weight", mx::ones({dim}, mx::bfloat16));
    const auto prefill = [&](qwen::Cache& cache, int rows, float value) {
        const qwen::FullInputs inputs{
            mx::zeros({rows, 2 * qwen::query_width}, mx::bfloat16),
            mx::zeros({rows, kv_width}, mx::bfloat16),
            mx::full({rows, kv_width}, Array(value), mx::bfloat16),
        };
        return qwen::full_state(w, name, inputs, position_ids(cache.length, rows), cache, rotary);
    };
    const auto value_rows = [](const qwen::Cache& cache, int start, int stop) {
        return mx::slice(cache.values.value(), {0, start, 0}, {qwen::kv_heads, stop, qwen::head_dim});
    };

    qwen::Cache cache, clean;
    cache.max_capacity = clean.max_capacity = 96;
    mx::eval(prefill(cache, past, 0.25f));
    mx::eval(prefill(clean, past, 0.25f));
    const auto mark = vf::transaction::capture(cache);
    mx::eval(prefill(cache, discarded_rows, std::numeric_limits<float>::quiet_NaN()));
    const auto backing = vf::transaction::buffer_identity(cache.values);
    vf::transaction::restore(cache, mark);
    check(cache.length == past && vf::transaction::buffer_identity(cache.values) == backing,
          "qwen35::full_state rollback keeps V storage");
    check(mx::all(mx::isnan(value_rows(cache, end, discarded_end))).item<bool>(),
          "qwen35::full_state rollback leaves discarded V rows");

    const auto actual = prefill(cache, retry_rows, 0.75f);
    const auto expected = prefill(clean, retry_rows, 0.75f);
    check(mx::all(mx::isfinite(actual)).item<bool>() && diff_bits(actual, expected) == 0,
          "qwen35::full_state prefill after rollback finite and 0-ULP");
    check(cache.length == end && diff_bits(value_rows(cache, 0, end), value_rows(clean, 0, end)) == 0,
          "qwen35::full_state prefill after rollback keeps active V");
    const auto padding = value_rows(cache, end, aligned_end);
    check(diff_bits(padding, mx::zeros(padding.shape(), mx::bfloat16)) == 0 &&
              mx::all(mx::isnan(value_rows(cache, aligned_end, discarded_end))).item<bool>(),
          "qwen35::full_state prefill after rollback clears only V padding");
}

void test_qwen_prefill_blocks() {
    constexpr int num_layers = 4;  // 3 GDN + 1 FullAttn
    Weights w = build_qwen_layers(num_layers);
    vf::attention_detail::RotaryEmbedding rotary;

    for (int rows : {17, 256, 1024}) {
        auto x0 = bf16_normal({rows, qwen::hidden_size}, 30000 + rows, 0.5f);
        auto pos = position_ids(0, rows);
        mx::eval(x0, pos);

        auto run_blocks = [&](bool fused) {
            setenv("VESPERFORGE_QWEN_SWIGLU_KERNEL", fused ? "1" : "0", 1);
            setenv("VESPERFORGE_QWEN_GDN_NORM_GATE_KERNEL", fused ? "1" : "0", 1);
            setenv("VESPERFORGE_QWEN_FULL_GATE_KERNEL", fused ? "1" : "0", 1);
            std::vector<qwen::Cache> caches(num_layers);
            Array x = x0;
            for (int i = 0; i < num_layers; ++i) {
                const std::string prefix = "language_model.model.layers." + std::to_string(i);
                x = qwen::block(w, prefix, i % 4 != 3, x, pos, caches[i], rotary);
            }
            std::vector<Array> roots{x};
            for (const auto& c : caches) {
                if (c.delta.conv_tail) roots.push_back(*c.delta.conv_tail);
                if (c.delta.recurrent) roots.push_back(*c.delta.recurrent);
                if (c.keys) roots.push_back(*c.keys);
                if (c.values) roots.push_back(*c.values);
            }
            mx::eval(roots);
            return std::pair{x, std::move(caches)};
        };

        auto [ref_x, ref_caches] = run_blocks(false);
        auto [got_x, got_caches] = run_blocks(true);
        check(diff_bits(got_x, ref_x) == 0,
              "qwen35::block 4-layer prefill 0-ULP rows=" + std::to_string(rows));
        for (int i = 0; i < num_layers; ++i) {
            if (i % 4 != 3) {
                check(diff_bits(*got_caches[i].delta.conv_tail, *ref_caches[i].delta.conv_tail) == 0,
                      "qwen35::block conv_tail 0-ULP layer=" + std::to_string(i));
                check(diff_bits(*got_caches[i].delta.recurrent, *ref_caches[i].delta.recurrent) == 0,
                      "qwen35::block recurrent 0-ULP layer=" + std::to_string(i));
            } else {
                check(diff_bits(*got_caches[i].keys, *ref_caches[i].keys) == 0,
                      "qwen35::block keys 0-ULP layer=" + std::to_string(i));
                check(diff_bits(*got_caches[i].values, *ref_caches[i].values) == 0,
                      "qwen35::block values 0-ULP layer=" + std::to_string(i));
            }
        }
    }

    // Verify prefill_attention (multi-lane W=2 cohort path) 0-ULP.
    {
        constexpr int lane_rows = 256;
        auto x0 = bf16_normal({2 * lane_rows, qwen::hidden_size}, 31000, 0.5f);
        auto p0 = position_ids(0, lane_rows);
        auto p1 = position_ids(0, lane_rows);
        mx::eval(x0, p0, p1);
        auto run_cohort = [&](bool fused) {
            setenv("VESPERFORGE_QWEN_SWIGLU_KERNEL", fused ? "1" : "0", 1);
            setenv("VESPERFORGE_QWEN_GDN_NORM_GATE_KERNEL", fused ? "1" : "0", 1);
            setenv("VESPERFORGE_QWEN_FULL_GATE_KERNEL", fused ? "1" : "0", 1);
            std::vector<qwen::Cache> c0(num_layers), c1(num_layers);
            Array x = x0;
            for (int i = 0; i < num_layers; ++i) {
                const std::string prefix = "language_model.model.layers." + std::to_string(i);
                const std::array<qwen::PrefillAttentionLane, 2> lanes{
                    qwen::PrefillAttentionLane{&c0[i], p0},
                    qwen::PrefillAttentionLane{&c1[i], p1},
                };
                x = qwen::block_with_attention(w, prefix, x, [&](const Array& input) {
                    return qwen::prefill_attention(w, prefix, i % 4 != 3, input, lanes, rotary);
                });
            }
            mx::eval(x);
            return x;
        };
        auto ref = run_cohort(false);
        auto got = run_cohort(true);
        check(diff_bits(got, ref) == 0, "qwen35::prefill_attention 4-layer 0-ULP");
    }

    // Microbenchmark 4-layer prefill block at rows=1024.
    {
        constexpr int rows = 1024;
        auto x0 = bf16_normal({rows, qwen::hidden_size}, 32000, 0.5f);
        auto pos = position_ids(0, rows);
        mx::eval(x0, pos);
        auto run_once = [&](bool fused) {
            setenv("VESPERFORGE_QWEN_SWIGLU_KERNEL", fused ? "1" : "0", 1);
            setenv("VESPERFORGE_QWEN_GDN_NORM_GATE_KERNEL", fused ? "1" : "0", 1);
            setenv("VESPERFORGE_QWEN_FULL_GATE_KERNEL", fused ? "1" : "0", 1);
            std::vector<qwen::Cache> caches(num_layers);
            Array x = x0;
            for (int i = 0; i < num_layers; ++i) {
                const std::string prefix = "language_model.model.layers." + std::to_string(i);
                x = qwen::block(w, prefix, i % 4 != 3, x, pos, caches[i], rotary);
            }
            std::vector<Array> roots{x};
            for (const auto& c : caches) {
                if (c.delta.conv_tail) roots.push_back(*c.delta.conv_tail);
                if (c.delta.recurrent) roots.push_back(*c.delta.recurrent);
                if (c.keys) roots.push_back(*c.keys);
                if (c.values) roots.push_back(*c.values);
            }
            mx::eval(roots);
        };
        const auto res = bench_ab([&] { run_once(false); }, [&] { run_once(true); }, 7);
        std::printf("BENCH qwen_4layer_prefill rows=%d stock_ms=%.3f fused_ms=%.3f speedup=%.2fx\n",
                    rows, res.stock_ms, res.fused_ms, res.speedup);
    }

    unsetenv("VESPERFORGE_QWEN_SWIGLU_KERNEL");
    unsetenv("VESPERFORGE_QWEN_GDN_NORM_GATE_KERNEL");
    unsetenv("VESPERFORGE_QWEN_FULL_GATE_KERNEL");
}

bool memcmp_equal(const Array& a_in, const Array& b_in) {
    if (a_in.shape() != b_in.shape() || a_in.dtype() != b_in.dtype()) {
        return false;
    }
    auto a = mx::contiguous(a_in);
    auto b = mx::contiguous(b_in);
    mx::eval(a, b);
    mx::synchronize();
    return a.nbytes() == b.nbytes() &&
           (a.nbytes() == 0 || std::memcmp(a.data<void>(), b.data<void>(), a.nbytes()) == 0);
}

void test_gdn_prefill_prework_vec() {
    auto run_variant = [&](auto dense_tag, int hv, const char* tag) {
        constexpr bool Dense = decltype(dense_tag)::value;
        const int c = (2 * vf::gdn::key_heads + hv) * vf::gdn::dim;
        auto weight = bf16_normal({c, vf::gdn::conv_width, 1}, 41001 + hv, 0.4f);
        auto history = bf16_normal({vf::gdn::conv_width - 1, c}, 41002 + hv, 0.8f);
        mx::eval(weight, history);

        for (int rows : {3, 64, 67}) {
            auto qkv = bf16_normal({rows, c}, 41100 + rows + hv, 1.0f);
            mx::eval(qkv);
            setenv("VESPERFORGE_GDN_PREFILL_PREWORK_VEC", "0", 1);
            const auto vec_off_before = vf::gdn::prefill_prework_vec_calls;
            const auto all_off_before = vf::gdn::prefill_prework_calls;
            auto ref = vf::gdn::prefill_prework<Dense>(qkv, history, weight, 1e-6f);
            check(vf::gdn::prefill_prework_vec_calls == vec_off_before &&
                      vf::gdn::prefill_prework_calls == all_off_before + 1,
                  std::string("gdn::prefill_prework env=0 counter ") + tag + " rows=" + std::to_string(rows));

            unsetenv("VESPERFORGE_GDN_PREFILL_PREWORK_VEC");
            const auto vec_on_before = vf::gdn::prefill_prework_vec_calls;
            const auto all_on_before = vf::gdn::prefill_prework_calls;
            auto got = vf::gdn::prefill_prework<Dense>(qkv, history, weight, 1e-6f);
            check(vf::gdn::prefill_prework_vec_calls == vec_on_before + 1 &&
                      vf::gdn::prefill_prework_calls == all_on_before + 1,
                  std::string("gdn::prefill_prework vec counter ") + tag + " rows=" + std::to_string(rows));
            check(memcmp_equal(got.q, ref.q) && memcmp_equal(got.k, ref.k) &&
                      memcmp_equal(got.v, ref.v) && memcmp_equal(got.tail, ref.tail),
                  std::string("gdn::prefill_prework vec 0-ULP ") + tag + " rows=" + std::to_string(rows));
        }

        // Separate finite-extreme row, negative zero row, and isolated qNaN row.
        {
            constexpr int rows = 5;
            auto base = bf16_normal({rows, c}, 41200 + hv, 0.5f);
            auto base_u16 = mx::contiguous(mx::view(base, mx::uint16));
            mx::eval(base_u16);
            mx::synchronize();
            std::vector<uint16_t> raw(base_u16.data<uint16_t>(), base_u16.data<uint16_t>() + base_u16.size());
            // Row 0: finite large and subnormal patterns that keep sumsq finite.
            raw[0] = 0x5800u;
            raw[1] = 0xd800u;
            raw[2] = 0x0001u;
            // Row 1: negative zero.
            raw[c + 0] = 0x8000u;
            raw[c + 1] = 0x8000u;
            // Row 4: isolated qNaN.
            raw[4 * c + 0] = 0x7fc0u;
            Array qkv_ext = mx::view(Array(raw.data(), {rows, c}, mx::uint16), mx::bfloat16);
            mx::eval(qkv_ext);
            setenv("VESPERFORGE_GDN_PREFILL_PREWORK_VEC", "0", 1);
            auto ref = vf::gdn::prefill_prework<Dense>(qkv_ext, history, weight, 1e-6f);
            unsetenv("VESPERFORGE_GDN_PREFILL_PREWORK_VEC");
            auto got = vf::gdn::prefill_prework<Dense>(qkv_ext, history, weight, 1e-6f);
            check(memcmp_equal(got.q, ref.q) && memcmp_equal(got.k, ref.k) &&
                      memcmp_equal(got.v, ref.v) && memcmp_equal(got.tail, ref.tail),
                  std::string("gdn::prefill_prework vec extreme/qNaN/-0.0 0-ULP ") + tag);
            auto finite_q = mx::slice(got.q, {0, 0, 0, 0}, {1, 2, vf::gdn::key_heads, vf::gdn::dim});
            check(mx::all(mx::isfinite(finite_q)).template item<bool>(),
                  std::string("gdn::prefill_prework vec finite rows stay finite ") + tag);
        }

        // All negative-zero history and qkv with +1.0 weights to check -0.0 sign-bit parity.
        {
            constexpr int rows = 4;
            Array neg_zero_scalar(uint16_t{0x8000u}, mx::uint16);
            Array pos_one_scalar(uint16_t{0x3f80u}, mx::uint16);
            auto nz_hist = mx::view(mx::full({vf::gdn::conv_width - 1, c}, neg_zero_scalar, mx::uint16), mx::bfloat16);
            auto nz_qkv = mx::view(mx::full({rows, c}, neg_zero_scalar, mx::uint16), mx::bfloat16);
            auto one_w = mx::view(mx::full({c, vf::gdn::conv_width, 1}, pos_one_scalar, mx::uint16), mx::bfloat16);
            mx::eval(nz_hist, nz_qkv, one_w);
            setenv("VESPERFORGE_GDN_PREFILL_PREWORK_VEC", "0", 1);
            auto ref = vf::gdn::prefill_prework<Dense>(nz_qkv, nz_hist, one_w, 1e-6f);
            unsetenv("VESPERFORGE_GDN_PREFILL_PREWORK_VEC");
            auto got = vf::gdn::prefill_prework<Dense>(nz_qkv, nz_hist, one_w, 1e-6f);
            check(memcmp_equal(got.q, ref.q) && memcmp_equal(got.k, ref.k) &&
                      memcmp_equal(got.v, ref.v) && memcmp_equal(got.tail, ref.tail),
                  std::string("gdn::prefill_prework vec all -0.0 raw-bit parity ") + tag);
        }

        // Unaligned 1D offset-by-1 slice reshaped to {rows, c}.
        {
            constexpr int rows = 13;
            auto flat = bf16_normal({rows * c + 1}, 41300 + hv, 0.8f);
            mx::eval(flat);
            auto sliced = mx::reshape(mx::slice(flat, {1}, {1 + rows * c}), {rows, c});
            mx::eval(sliced);
            const auto addr = reinterpret_cast<std::uintptr_t>(sliced.data<void>());
            check(sliced.flags().row_contiguous && (addr % 8u) == 2u,
                  std::string("gdn::prefill_prework vec unaligned 1D slice offset ") + tag);
            setenv("VESPERFORGE_GDN_PREFILL_PREWORK_VEC", "0", 1);
            auto ref = vf::gdn::prefill_prework<Dense>(sliced, history, weight, 1e-6f);
            unsetenv("VESPERFORGE_GDN_PREFILL_PREWORK_VEC");
            auto got = vf::gdn::prefill_prework<Dense>(sliced, history, weight, 1e-6f);
            check(memcmp_equal(got.q, ref.q) && memcmp_equal(got.k, ref.k) &&
                      memcmp_equal(got.v, ref.v) && memcmp_equal(got.tail, ref.tail),
                  std::string("gdn::prefill_prework vec unaligned 1D slice 0-ULP ") + tag);
        }
    };

    run_variant(std::true_type{}, vf::gdn::value_heads, "dense");
    run_variant(std::false_type{}, vf::gdn::a3b_value_heads, "moe");

    // Verify dense_exact_probe leaves both prefill_prework counters unchanged.
    const auto before_all_probe = vf::gdn::prefill_prework_calls;
    const auto before_vec_probe = vf::gdn::prefill_prework_vec_calls;
    check(vf::gdn::dense_exact_probe(mx::default_stream(mx::Device::gpu)),
          "gdn::dense_exact_probe passes");
    check(vf::gdn::prefill_prework_calls == before_all_probe &&
              vf::gdn::prefill_prework_vec_calls == before_vec_probe,
          "gdn::dense_exact_probe does not pollute prefill_prework counters");

    // Negative guard: CPU default device is not eligible for Metal GDN prefill_prework.
    {
        const int c = (2 * vf::gdn::key_heads + vf::gdn::value_heads) * vf::gdn::dim;
        auto qkv_cpu = bf16_normal({64, c}, 41401, 0.5f);
        auto hist_cpu = bf16_normal({vf::gdn::conv_width - 1, c}, 41402, 0.5f);
        auto w_cpu = bf16_normal({c, vf::gdn::conv_width, 1}, 41403, 0.5f);
        mx::eval(qkv_cpu, hist_cpu, w_cpu);
        struct RestoreGpu {
            ~RestoreGpu() { mx::set_default_device(mx::Device::gpu); }
        } restore_gpu;
        mx::set_default_device(mx::Device::cpu);
        check(!vf::gdn::prefill_prework_eligible(qkv_cpu, hist_cpu, w_cpu),
              "gdn::prefill_prework_eligible returns false on CPU");
    }
    unsetenv("VESPERFORGE_GDN_PREFILL_PREWORK_VEC");
}

void test_qwen_block_fused_mlp_residual() {
    constexpr int num_layers = 4;
    Weights w = build_qwen_layers(num_layers);
    vf::attention_detail::RotaryEmbedding rotary;

    auto run_unfused = [&](const Array& x0, const Array& pos) {
        std::vector<qwen::Cache> caches(num_layers);
        Array x = x0;
        for (int i = 0; i < num_layers; ++i) {
            const std::string p = "language_model.model.layers." + std::to_string(i);
            x = qwen::block(w, p, i % 4 != 3, x, pos, caches[i], rotary);
        }
        std::vector<Array> roots{x};
        for (const auto& c : caches) {
            if (c.delta.conv_tail) roots.push_back(*c.delta.conv_tail);
            if (c.delta.recurrent) roots.push_back(*c.delta.recurrent);
            if (c.keys) roots.push_back(*c.keys);
            if (c.values) roots.push_back(*c.values);
        }
        mx::eval(roots);
        return std::pair{x, std::move(caches)};
    };

    auto run_fused = [&](const Array& x0, const Array& pos, bool expect_mlp_fusion) {
        std::vector<qwen::Cache> caches(num_layers);
        Array x = x0;
        std::optional<Array> pre_norm;
        for (int i = 0; i < num_layers; ++i) {
            const std::string p = "language_model.model.layers." + std::to_string(i);
            const Array* next_w = (i + 1 < num_layers)
                ? &w.get("language_model.model.layers." + std::to_string(i + 1) +
                         ".input_layernorm.weight")
                : nullptr;
            auto out = qwen::block_fused(
                w, p, i % 4 != 3, x, pos, caches[i], rotary,
                pre_norm ? &*pre_norm : nullptr, next_w);
            const bool want_next = expect_mlp_fusion && next_w != nullptr;
            check(out.next_norm.has_value() == want_next,
                  "qwen35::block_fused next_norm presence layer=" + std::to_string(i));
            x = std::move(out.hidden);
            pre_norm = std::move(out.next_norm);
        }
        std::vector<Array> roots{x};
        for (const auto& c : caches) {
            if (c.delta.conv_tail) roots.push_back(*c.delta.conv_tail);
            if (c.delta.recurrent) roots.push_back(*c.delta.recurrent);
            if (c.keys) roots.push_back(*c.keys);
            if (c.values) roots.push_back(*c.values);
        }
        mx::eval(roots);
        return std::pair{x, std::move(caches)};
    };

    const bool wide_ok = qwen::residual_rms_norm_wide_qualified(qwen::hidden_size);
    if (mx::metal::is_nax_available()) {
        check(wide_ok, "wide-row D=5120 residual_rms_norm probe must qualify on NAX GPU");
    }

    // Prefill threshold (>= 64) fuses MLP residual and next input_layernorm, while < 64 does not.
    for (int rows : {4, 63, 64, 67}) {
        auto x0 = bf16_normal({rows, qwen::hidden_size}, 42000 + rows, 0.5f);
        auto pos = position_ids(0, rows);
        mx::eval(x0, pos);
        unsetenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM");
        auto [ref_x, ref_caches] = run_unfused(x0, pos);
        const uint64_t before = qwen::residual_rms_norm_dispatch_count();
        const bool expect_fuse = rows >= 64;
        auto [got_x, got_caches] = run_fused(x0, pos, expect_fuse);
        const uint64_t expected_delta = wide_ok
            ? (expect_fuse ? static_cast<uint64_t>(2 * num_layers - 1)
                           : static_cast<uint64_t>(num_layers))
            : 0u;
        check(qwen::residual_rms_norm_dispatch_count() - before == expected_delta,
              "qwen35::block_fused dispatch count rows=" + std::to_string(rows));
        check(memcmp_equal(got_x, ref_x),
              "qwen35::block_fused output 0-ULP rows=" + std::to_string(rows));
        for (int i = 0; i < num_layers; ++i) {
            if (i % 4 != 3) {
                check(memcmp_equal(*got_caches[i].delta.conv_tail, *ref_caches[i].delta.conv_tail),
                      "qwen35::block_fused conv_tail 0-ULP rows=" + std::to_string(rows));
                check(memcmp_equal(*got_caches[i].delta.recurrent, *ref_caches[i].delta.recurrent),
                      "qwen35::block_fused recurrent 0-ULP rows=" + std::to_string(rows));
            } else {
                check(memcmp_equal(*got_caches[i].keys, *ref_caches[i].keys),
                      "qwen35::block_fused keys 0-ULP rows=" + std::to_string(rows));
                check(memcmp_equal(*got_caches[i].values, *ref_caches[i].values),
                      "qwen35::block_fused values 0-ULP rows=" + std::to_string(rows));
            }
        }
    }

    // Negative test: VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM=0 disables fused dispatch at rows=64.
    {
        constexpr int rows = 64;
        auto x0 = bf16_normal({rows, qwen::hidden_size}, 42500, 0.5f);
        auto pos = position_ids(0, rows);
        mx::eval(x0, pos);
        setenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM", "0", 1);
        auto [ref_x, ref_caches_env] = run_unfused(x0, pos);
        const uint64_t before = qwen::residual_rms_norm_dispatch_count();
        auto [got_x, got_caches_env] = run_fused(x0, pos, true);
        (void)ref_caches_env;
        (void)got_caches_env;
        check(qwen::residual_rms_norm_dispatch_count() == before,
              "qwen35::block_fused env=0 keeps dispatch count unchanged");
        check(memcmp_equal(got_x, ref_x),
              "qwen35::block_fused env=0 0-ULP");
        unsetenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM");
    }

    // Finite-extreme and negative-zero parity at rows=64 with finiteness assertions.
    {
        constexpr int rows = 64;
        auto base = bf16_normal({rows, qwen::hidden_size}, 42600, 0.4f);
        auto base_u16 = mx::contiguous(mx::view(base, mx::uint16));
        mx::eval(base_u16);
        mx::synchronize();
        std::vector<uint16_t> raw(base_u16.data<uint16_t>(), base_u16.data<uint16_t>() + base_u16.size());
        raw[0] = 0x4600u;
        raw[1] = 0xc600u;
        raw[qwen::hidden_size] = 0x8000u;
        Array x_ext = mx::view(Array(raw.data(), {rows, qwen::hidden_size}, mx::uint16), mx::bfloat16);
        auto pos = position_ids(0, rows);
        mx::eval(x_ext, pos);
        auto [ref_x, ref_caches_ext] = run_unfused(x_ext, pos);
        auto [got_x, got_caches_ext] = run_fused(x_ext, pos, true);
        (void)ref_caches_ext;
        (void)got_caches_ext;
        check(mx::all(mx::isfinite(ref_x)).item<bool>() &&
                  mx::all(mx::isfinite(got_x)).item<bool>(),
              "qwen35::block_fused finite-extreme rows stay finite");
        check(memcmp_equal(got_x, ref_x),
              "qwen35::block_fused finite-extreme/-0.0 0-ULP");

        // Separate qNaN case so attention 0 * NaN does not mask finite-row checks above.
        raw[63 * qwen::hidden_size] = 0x7fc0u;
        Array x_nan = mx::view(Array(raw.data(), {rows, qwen::hidden_size}, mx::uint16), mx::bfloat16);
        mx::eval(x_nan);
        auto [ref_nan, ref_caches_nan] = run_unfused(x_nan, pos);
        auto [got_nan, got_caches_nan] = run_fused(x_nan, pos, true);
        (void)ref_caches_nan;
        (void)got_caches_nan;
        check(memcmp_equal(got_nan, ref_nan),
              "qwen35::block_fused isolated qNaN 0-ULP");
    }

    // Cohort block_with_attention_fused parity at lane_rows=64 (total 128).
    {
        constexpr int lane_rows = 64;
        auto x0 = bf16_normal({2 * lane_rows, qwen::hidden_size}, 42700, 0.5f);
        auto p0 = position_ids(0, lane_rows);
        auto p1 = position_ids(0, lane_rows);
        mx::eval(x0, p0, p1);
        std::vector<qwen::Cache> rc0(num_layers), rc1(num_layers);
        Array ref_x = x0;
        for (int i = 0; i < num_layers; ++i) {
            const std::string p = "language_model.model.layers." + std::to_string(i);
            const std::array<qwen::PrefillAttentionLane, 2> lanes{
                qwen::PrefillAttentionLane{&rc0[i], p0},
                qwen::PrefillAttentionLane{&rc1[i], p1},
            };
            ref_x = qwen::block_with_attention(w, p, ref_x, [&](const Array& in) {
                return qwen::prefill_attention(w, p, i % 4 != 3, in, lanes, rotary);
            });
        }
        std::vector<qwen::Cache> fc0(num_layers), fc1(num_layers);
        Array got_x = x0;
        std::optional<Array> pre_norm;
        const uint64_t before = qwen::residual_rms_norm_dispatch_count();
        for (int i = 0; i < num_layers; ++i) {
            const std::string p = "language_model.model.layers." + std::to_string(i);
            const std::array<qwen::PrefillAttentionLane, 2> lanes{
                qwen::PrefillAttentionLane{&fc0[i], p0},
                qwen::PrefillAttentionLane{&fc1[i], p1},
            };
            const Array* next_w = (i + 1 < num_layers)
                ? &w.get("language_model.model.layers." + std::to_string(i + 1) +
                         ".input_layernorm.weight")
                : nullptr;
            auto out = qwen::block_with_attention_fused(
                w, p, got_x,
                [&](const Array& in) {
                    return qwen::prefill_attention(w, p, i % 4 != 3, in, lanes, rotary);
                },
                pre_norm ? &*pre_norm : nullptr, next_w);
            got_x = std::move(out.hidden);
            pre_norm = std::move(out.next_norm);
        }
        mx::eval(ref_x, got_x);
        const uint64_t expected_cohort = wide_ok ? static_cast<uint64_t>(2 * num_layers - 1) : 0u;
        check(qwen::residual_rms_norm_dispatch_count() - before == expected_cohort,
              "qwen35::block_with_attention_fused cohort dispatch count");
        check(memcmp_equal(got_x, ref_x),
              "qwen35::block_with_attention_fused cohort 0-ULP");
    }

    // Negative guard: CPU default device keeps residual_rms_norm_dispatch_count unchanged.
    {
        auto x_cpu = bf16_normal({64, qwen::hidden_size}, 42800, 0.5f);
        auto y_cpu = bf16_normal({64, qwen::hidden_size}, 42801, 0.5f);
        auto nw_cpu = bf16_normal({qwen::hidden_size}, 42802, 0.5f);
        mx::eval(x_cpu, y_cpu, nw_cpu);
        struct RestoreGpu {
            ~RestoreGpu() { mx::set_default_device(mx::Device::gpu); }
        } restore_gpu;
        mx::set_default_device(mx::Device::cpu);
        const uint64_t before = qwen::residual_rms_norm_dispatch_count();
        auto [h_cpu, n_cpu] = qwen::residual_rms_norm_bf16(x_cpu, y_cpu, nw_cpu, vf::attention_detail::eps);
        mx::eval(h_cpu, n_cpu);
        check(qwen::residual_rms_norm_dispatch_count() == before,
              "qwen35::residual_rms_norm_bf16 CPU guard keeps dispatch count unchanged");
    }
}

} // namespace

int main() {
    if (mx::default_device() != mx::Device::gpu) {
        std::printf("Metal GPU device required\n");
        return 1;
    }
    try {
        test_qwen_short_prefill(mx::bfloat16);
        test_qwen_short_prefill(mx::float32);
        test_qwen_prefill_after_rollback();
        test_glm_mtp_fuse();
        test_glm_mtp_observe_sequence();
        test_glm_clamped_swiglu();
        test_qwen_swiglu();
        test_qwen_mlp();
        test_qwen_gdn_norm_silu_gate();
        test_qwen_full_gate();
        test_qwen_prefill_blocks();
        test_gdn_prefill_prework_vec();
        test_qwen_block_fused_mlp_residual();
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        return 1;
    }
    if (failures == 0) {
        std::printf("PASS all GLM and Qwen3.8-27B 0-ULP prefill parity checks\n");
        return 0;
    }
    std::printf("FAIL %d check(s)\n", failures);
    return 1;
}
