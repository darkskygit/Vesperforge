#include "glm_cohort_prefill.hpp"
#include "mlx/config.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {
using namespace vf;
using Clock = std::chrono::steady_clock;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct ScopedEnv {
    const char* key;
    std::optional<std::string> prev;
    ScopedEnv(const char* k, const char* val) : key(k) {
        if (const char* p = std::getenv(k)) prev = p;
        if (val) setenv(k, val, 1);
        else unsetenv(k);
    }
    ~ScopedEnv() {
        if (prev) setenv(key, prev->c_str(), 1);
        else unsetenv(key);
    }
};

bool bit_equal(const Array& a, const Array& b) {
    auto ac = mx::contiguous(a);
    auto bc = mx::contiguous(b);
    mx::eval(ac, bc);
    mx::synchronize();
    return ac.dtype() == bc.dtype() && ac.shape() == bc.shape() && ac.nbytes() == bc.nbytes() &&
           std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
}

bool has_any_nan(const Array& a) {
    auto bad = mx::any(mx::isnan(mx::astype(a, mx::float32)));
    mx::eval(bad);
    return bad.item<bool>();
}

// Scalar 1-pass FP32 reference kernel with the same sequential TK=2 dot product,
// simd_sum, fast::exp online softmax and single BF16 writeback, without TG staging.
Array scalar_1pass_fp32_sdpa(const Array& q, const Array& latent, const Array& ids) {
    static const auto kernel = vf::metal_kernel(
        "vf_test_glm_mla_prefill_sdpa_scalar_ref", {"queries", "latent", "ids"}, {"out"},
        R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        constexpr int D = 512;
        constexpr int EPT = D / 32;
        const int lane = int(thread_index_in_simdgroup);
        const int head = int(thread_position_in_grid.y);
        const int row = int(threadgroup_position_in_grid.z);
        const int col = lane * EPT;
        const int keys = int(ids_shape[1]);
        const int total = int(latent_shape[0]);
        const auto* row_ids = ids + size_t(row) * size_t(keys);
        const device bfloat16_t* qp = queries + (size_t(row) * 64ul + size_t(head)) * D + col;

        float q[EPT];
        for (int j = 0; j < EPT; ++j) {
            q[j] = 0.0625f * float(qp[j]);
        }
        float o[EPT] = {0};
        float max_score = Limits<float>::finite_min;
        float sum_exp = 0.f;

        for (int slot = 0; slot < keys; slot += 2) {
            const int id0 = row_ids[slot];
            const int id1 = (slot + 1 < keys) ? row_ids[slot + 1] : -1;
            const bool use0 = id0 >= 0 && id0 < total;
            const bool use1 = id1 >= 0 && id1 < total;
            if (!use0 && !use1) {
                continue;
            }
            float k0[EPT];
            float k1[EPT];
            for (int j = 0; j < EPT; ++j) {
                k0[j] = use0 ? float(latent[size_t(id0) * D + size_t(col + j)]) : 0.f;
                k1[j] = use1 ? float(latent[size_t(id1) * D + size_t(col + j)]) : 0.f;
            }
            float s0 = 0.f;
            float s1 = 0.f;
            for (int j = 0; j < EPT; ++j) {
                s0 += q[j] * k0[j];
                s1 += q[j] * k1[j];
            }
            s0 = simd_sum(s0);
            s1 = simd_sum(s1);
            const float next = max(max_score, max(use0 ? s0 : max_score, use1 ? s1 : max_score));
            const float keep = fast::exp(max_score - next);
            const float a0w = use0 ? fast::exp(s0 - next) : 0.f;
            const float a1w = use1 ? fast::exp(s1 - next) : 0.f;
            max_score = next;
            sum_exp = sum_exp * keep + a0w + a1w;
            for (int j = 0; j < EPT; ++j) {
                o[j] = o[j] * keep + a0w * k0[j] + a1w * k1[j];
            }
        }
        device bfloat16_t* dst = out + (size_t(row) * 64ul + size_t(head)) * D + col;
        for (int j = 0; j < EPT; ++j) {
            const float v = (sum_exp == 0.f) ? o[j] : (o[j] / sum_exp);
            dst[j] = bfloat16_t(v);
        }
        )metal",
        "", true);
    const int rows = q.shape(0);
    return kernel({q, latent, ids}, {{rows, glm_mla_prefill::heads, glm_mla_prefill::width}},
                  {mx::bfloat16}, {32, glm_mla_prefill::heads, rows}, {32, 8, 1}, {},
                  std::nullopt, false, {})[0];
}

Weights synthetic_mla_weights(int width) {
    using namespace glm53;
    Weights w;
    const auto p = layer_name(3) + ".self_attn.";
    const auto idx = p + "indexer.";
    auto add = [&](const std::string& name, const mx::Shape& shape, int seed, float scale) {
        auto arr = mx::astype(
            mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed)),
            mx::bfloat16);
        mx::eval(arr);
        w.tensors.emplace(name, std::move(arr));
    };
    add(p + "q_a_proj.weight", {1536, width}, 7101, 0.02f);
    add(p + "q_a_layernorm.weight", {1536}, 7102, 0.1f);
    add(p + "q_b_proj.weight", {heads * q_dim, 1536}, 7103, 0.02f);
    add(p + "kv_a_proj_with_mqa.weight", {rank, width}, 7104, 0.02f);
    add(p + "kv_a_layernorm.weight", {rank}, 7105, 0.1f);
    add(p + "kv_b_proj.weight", {heads * 2 * q_dim, rank}, 7106, 0.02f);
    add(p + "o_proj.weight", {width, heads * q_dim}, 7107, 0.02f);
    add(idx + "wk.weight", {index_dim, width}, 7108, 0.02f);
    add(idx + "k_norm.weight", {index_dim}, 7109, 0.1f);
    add(idx + "k_norm.bias", {index_dim}, 7110, 0.05f);
    add(idx + "index_kpool_compress_gate", {index_dim, width}, 7111, 0.02f);
    add(idx + "index_kpool_compress_ape", {pool_width, index_dim}, 7112, 0.05f);
    add(idx + "wq_b.weight", {index_heads * index_dim, 1536}, 7113, 0.02f);
    add(idx + "weights_proj.weight", {index_heads, width}, 7114, 0.02f);
    return w;
}

template<class Run>
double median_ms(Run run) {
    std::vector<double> times;
    for (int i = -2; i < 9; ++i) {
        const auto start = Clock::now();
        run();
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (i >= 0) times.push_back(elapsed);
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

Array random_array(const mx::Shape& shape, int seed, mx::Dtype dtype = mx::bfloat16,
                   float scale = 1.f) {
    return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed)),
                      dtype);
}

int count_differences(const Array& a, const Array& b) {
    const auto bits = a.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::sum(mx::astype(mx::view(a, bits) != mx::view(b, bits), mx::int32)).item<int>();
}

void test_pipeline() {
    constexpr int layers = 45;
    auto seed = random_array({512, 512}, 20);
    auto weight = random_array({512, 512}, 21, mx::bfloat16, 0.03f);
    mx::eval(seed, weight);
    const auto run = [&](bool rolling) {
        glm53::cohort::LayerPipeline pipeline(true, rolling, 2);
        auto x = seed;
        std::vector<Array> caches;
        caches.reserve(layers + 1);
        for (int i = 0; i < layers; ++i) {
            x = mx::tanh(mx::matmul(x, weight) + seed);
            auto cache = mx::sum(mx::astype(x, mx::float32), 1);
            caches.push_back(cache);
            pipeline.roots().push_back(cache);
            pipeline.roots().push_back(x);
            pipeline.submit(i, i + 1 == layers);
        }
        pipeline.finish();
        caches.push_back(x);
        return caches;
    };
    glm_schedule::counts = {};
    auto expected = run(false);
    const auto paired = glm_schedule::counts;
    glm_schedule::counts = {};
    auto actual = run(true);
    const auto rolling = glm_schedule::counts;
    check(paired.layer_async == 22 && paired.layer_sync == 23 &&
          rolling.layer_async == 45 && rolling.layer_sync == 45, "B2 wrong submission/drain count");
    int differences = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        differences += count_differences(actual[i], expected[i]);
    }
    const double stock_ms = median_ms([&] { run(false); });
    const double fast_ms = median_ms([&] { run(true); });
    std::cout << "B2 synthetic 45 layers differences=" << differences
              << " paired_ms=" << stock_ms << " rolling_ms=" << fast_ms << std::endl;
    check(differences == 0, "B2 output or cache root changed");
}

void test_kda() {
    using namespace glm_kda_prefill;
    constexpr int rows = 1024;
    const std::array<Array, 3> qkv{
        random_array({rows, width}, 31), random_array({rows, width}, 32),
        random_array({rows, width}, 33),
    };
    const auto forget = random_array({rows, width}, 34);
    const auto beta = random_array({rows, heads}, 35);
    const auto gate = random_array({rows, width}, 36);
    const auto weight = random_array({channels, 4, 1}, 37);
    const auto a_log = random_array({heads}, 38);
    const auto dt_bias = random_array({width}, 39);
    const auto norm = random_array({dim}, 40);
    const auto history = random_array({3, channels}, 41);
    const auto recurrent = random_array({heads, dim, dim}, 42, mx::float32, 0.01f);
    mx::eval(qkv[0], qkv[1], qkv[2], forget, beta, gate, weight, a_log, dt_bias, norm, history, recurrent);
    glm53::Parameters params;
    params.kda_prefill_prework = true;
    auto live = [&](const Array& combined, const Array& forget_rows, const Array& beta_rows,
                    const Array& gate_rows, const Array& state,
                    const std::optional<Array>& initial) {
        return glm53::kda_stock(params, {combined, forget_rows, beta_rows, gate_rows}, state,
                                weight, a_log, dt_bias, norm, initial, mx::bfloat16, nullptr);
    };
    const auto& execution = plan(weight, a_log, dt_bias, norm, live);
    check(execution.enabled && execution.split_prework, "B3 live KDA probe failed");
    for (const auto& lanes : {std::vector<Lane>{{history, recurrent, 0, rows}},
                             std::vector<Lane>{{history, recurrent, 0, 260}, {{}, {}, 260, 251},
                                               {{}, recurrent, 511, 257}, {history, {}, 768, 256}}}) {
        auto stock = [&] {
            auto packed = mx::concatenate({qkv[0], qkv[1], qkv[2]}, 1);
            return advance(packed, forget, beta, gate, weight, a_log, dt_bias, norm, lanes, execution);
        };
        auto split = [&] {
            return run_cohort_qkv(qkv, forget, beta, gate, weight, a_log, dt_bias, norm, lanes, execution);
        };
        auto evaluate = [](const Advanced& a) {
            std::vector<Array> roots{a.mixed};
            roots.insert(roots.end(), a.conv.begin(), a.conv.end());
            roots.insert(roots.end(), a.recurrent.begin(), a.recurrent.end());
            mx::eval(roots);
        };
        auto expected = stock();
        auto actual = split();
        int differences = count_differences(actual.mixed, expected.mixed);
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            differences += count_differences(actual.conv[i], expected.conv[i]);
            differences += count_differences(actual.recurrent[i], expected.recurrent[i]);
        }
        const double stock_ms = median_ms([&] { evaluate(stock()); });
        const double fast_ms = median_ms([&] { evaluate(split()); });
        std::cout << "B3 rows=" << rows << " lanes=" << lanes.size() << " differences=" << differences
                  << " packed_ms=" << stock_ms << " split_ms=" << fast_ms << std::endl;
        check(differences == 0, "B3 output, convolution tail or recurrent cache changed");
    }
}

void test_hc() {
    using namespace glm_hc_prefill;
    Weights weights;
    const std::string prefix = "hc_";
    const auto fn = random_array({mixes, width}, 61, mx::float32, 0.03f);
    const auto norm = random_array({hidden}, 63, mx::bfloat16, 0.1f) + Array(1.f, mx::bfloat16);
    weights.tensors.emplace(prefix + "fn", fn);
    weights.tensors.emplace(prefix + "scale", mx::ones({3}, mx::float32));
    weights.tensors.emplace(prefix + "base", random_array({mixes}, 64, mx::float32, 0.03f));
    mx::eval(fn, norm, weights.get(prefix + "scale"), weights.get(prefix + "base"));
    for (int rows : {67, 1024, 2048, 4096}) {
        auto residual = random_array({rows, streams, hidden}, 62);
        mx::eval(residual);
        const auto baseline = [&] {
            auto x = mx::reshape(mx::astype(residual, mx::float32), {rows, width});
            return mx::matmul(mx::fast::rms_norm(x, std::nullopt, glm53::eps), mx::transpose(fn));
        };
        const auto stock = [&] { return mx::matmul(normalize(residual, glm53::eps), mx::transpose(fn)); };
        const auto tree = [&] { return stock_tree_scores(residual, fn, glm53::eps); };
        auto expected = baseline();
        mx::eval(expected);
        const int tree_diff = count_differences(tree(), expected);
        const double stock_ms = median_ms([&] { mx::eval(stock()); });
        const double tree_ms = median_ms([&] { mx::eval(tree()); });
        std::cout << "B4 rows=" << rows << " partitions=" << stock_tree_partitions(rows)
                  << " tree_differences=" << tree_diff
                  << " stock_ms=" << stock_ms << " tree_ms=" << tree_ms << std::endl;
        check(tree_diff == 0, "B4 exact FP32 mix scores changed");
        // Check the normal HC entry, including collapse and expansion.
        if (rows == 67) {
            auto before = glm53::prepare_hyper(weights, prefix, residual, norm, nullptr);
            auto expected_output = glm53::finish_hyper(before, before.branch, norm, nullptr);
            const auto output = glm53::hyper(weights, prefix, residual, norm, nullptr,
                                              [](const Array& x) { return x; });
            const int differences = count_differences(output, expected_output);
            std::cout << "B4 hyper entry tree_calls=" << counts.stock_tree
                      << " output_differences=" << differences << std::endl;
            check(counts.stock_tree > 0 && differences == 0, "B4 Auto HC route failed");
        }
    }
}

void test_sparse_boundary_2048() {
    using namespace glm53;
    constexpr int past = 1536;
    constexpr int rows = 1024;
    constexpr int total = past + rows;
    constexpr int pool_count = total / pool_width;
    auto q = random_array({rows, heads, rank}, 8101, mx::bfloat16, 0.5f);
    auto q_hm = mx::contiguous(mx::transpose(q, {1, 0, 2}));
    auto latent = random_array({total, rank}, 8102, mx::bfloat16, 0.5f);
    auto index_q = random_array({rows, index_heads, index_dim}, 8103, mx::bfloat16, 0.5f);
    auto index_w = random_array({rows, index_heads}, 8104, mx::bfloat16, 0.1f);
    auto bank = random_array({pool_count, index_dim}, 8105, mx::bfloat16, 0.5f);
    mx::eval(q, q_hm, latent, index_q, index_w, bank);

    auto fast_scores = glm_mla_prefill::pool_scores(index_q, index_w, bank);
    auto fast_ids = prefill_pool_indices(fast_scores, past, total);
    auto stock_ids = select(index_q, index_w, fp32(bank), past, rows, total);
    check(bit_equal(fast_ids, stock_ids), "boundary 2048 prefill_pool_indices memcmp mismatch");

    Rows pools_cache(pool_count);
    pools_cache.append(bank);
    mx::eval(*pools_cache.storage());
    auto out_rm = attend_sparse(q, latent, index_q, index_w, pools_cache, past, false, 1, false);
    auto ref_sdpa = glm_mla_prefill::sdpa(q, latent, stock_ids, false);
    check(bit_equal(out_rm, ref_sdpa), "boundary 2048 attend_sparse memcmp mismatch");

    auto out_hm = mla_attention_on_views(
        q_hm, latent, bank, past, rows, false, 1, [&] { return std::pair{index_q, index_w}; });
    check(bit_equal(out_hm, mx::transpose(out_rm, {1, 0, 2})),
          "boundary 2048 head_major memcmp mismatch");

    auto fp32_ref = glm_mla_prefill::fp32_reference_sdpa(q, latent, stock_ids, false);
    auto excess = mx::max(mx::abs(mx::astype(out_rm, mx::float32) - fp32_ref) -
                          (glm_mla_prefill::verify_abs +
                           glm_mla_prefill::verify_rel * mx::abs(fp32_ref)));
    mx::eval(excess);
    const float over = excess.item<float>();
    check(std::isfinite(over) && over <= 0.0f, "boundary 2048 exceeded FP32 reference bound");
    std::cout << "sparse_boundary_2048 past=" << past << " rows=" << rows << " OK" << std::endl;
}

void test_sparse_sdpa_parity() {
    using namespace glm_mla_prefill;
    for (int rows : {1, 7, 32}) {
        for (int l_sel : {17, 256, 2051}) {
            const int total = 2200;
            const int seed = 8200 + rows * 31 + l_sel;
            auto q = random_array({rows, heads, width}, seed, mx::bfloat16, 0.5f);
            auto q_hm = mx::contiguous(mx::transpose(q, {1, 0, 2}));
            auto latent = random_array({total, width}, seed + 1, mx::bfloat16, 0.5f);
            std::vector<int32_t> id_buf(static_cast<size_t>(rows) * l_sel);
            for (int r = 0; r < rows; ++r) {
                for (int k = 0; k < l_sel; ++k) {
                    const int v = (k * 13 + r * 29) % (total + 25);
                    id_buf[static_cast<size_t>(r) * l_sel + k] =
                        (k % 37 == 0) ? -1 : (v >= total ? total + 3 : v);
                }
            }
            Array ids(id_buf.data(), {rows, l_sel}, mx::int32);
            mx::eval(q, q_hm, latent, ids);

            auto got_rm = sdpa(q, latent, ids, false);
            auto got_hm = sdpa(q_hm, latent, ids, true);
            auto ref_scalar = scalar_1pass_fp32_sdpa(q, latent, ids);
            check(bit_equal(got_rm, ref_scalar),
                  "sdpa vs scalar 1-pass FP32 baseline memcmp mismatch");
            check(bit_equal(got_hm, mx::transpose(got_rm, {1, 0, 2})),
                  "sdpa head_major vs transpose(false) memcmp mismatch");
        }
    }

    // Peaky scores (scale=8.0f) against exact 2-pass FP32 softmax reference.
    {
        constexpr int rows = 16;
        constexpr int total = 2100;
        constexpr int l_sel = 2051;
        auto q = random_array({rows, heads, width}, 8291, mx::bfloat16, 8.0f);
        auto latent = random_array({total, width}, 8292, mx::bfloat16, 1.0f);
        std::vector<int32_t> id_buf(static_cast<size_t>(rows) * l_sel);
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < l_sel; ++k) {
                id_buf[static_cast<size_t>(r) * l_sel + k] =
                    (k == l_sel - 1) ? -1 : ((k * 7 + r * 19) % total);
            }
        }
        Array ids(id_buf.data(), {rows, l_sel}, mx::int32);
        mx::eval(q, latent, ids);

        auto got = sdpa(q, latent, ids, false);
        auto ref = fp32_reference_sdpa(q, latent, ids, false);
        auto excess = mx::max(mx::abs(mx::astype(got, mx::float32) - ref) -
                              (verify_abs + verify_rel * mx::abs(ref)));
        mx::eval(excess);
        const float over = excess.item<float>();
        check(std::isfinite(over) && over <= 0.0f,
              "peaky score sdpa exceeded 2e-3 + |x|/128 FP32 reference bound");
    }
    std::cout << "sparse_sdpa_parity scalar_memcmp peaky_fp32 head_major OK" << std::endl;
}

void test_sparse_sdpa_adversarial() {
    using namespace glm_mla_prefill;
    constexpr int rows = 6;
    constexpr int total = 2100;
    constexpr int l_sel = 2051;
    auto q = random_array({rows, heads, width}, 8301, mx::bfloat16, 0.5f);
    auto latent = random_array({total, width}, 8302, mx::bfloat16, 0.5f);
    std::vector<int32_t> id_buf(static_cast<size_t>(rows) * l_sel);
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < l_sel; ++k) {
            if (k == 2049) {
                id_buf[static_cast<size_t>(r) * l_sel + k] = -1;
            } else if (k == 2050) {
                id_buf[static_cast<size_t>(r) * l_sel + k] = total + 11;
            } else {
                id_buf[static_cast<size_t>(r) * l_sel + k] = (k * 5 + r * 23) % total;
            }
        }
    }
    Array ids(id_buf.data(), {rows, l_sel}, mx::int32);
    mx::eval(q, latent, ids);
    auto baseline_rm = sdpa(q, latent, ids, false);
    auto baseline_hm = sdpa(mx::contiguous(mx::transpose(q, {1, 0, 2})), latent, ids, true);
    mx::eval(baseline_rm, baseline_hm);

    // 1. +1 BF16 (2-byte) unaligned slices for both q and latent.
    {
        auto pad = mx::zeros({1}, mx::bfloat16);
        auto lat_1d = mx::concatenate({pad, mx::reshape(latent, {-1})}, 0);
        auto lat_unaligned = mx::reshape(mx::slice(lat_1d, {1}, {1 + total * width}), {total, width});
        auto q_1d = mx::concatenate({pad, mx::reshape(q, {-1})}, 0);
        auto q_unaligned =
            mx::reshape(mx::slice(q_1d, {1}, {1 + rows * heads * width}), {rows, heads, width});
        mx::eval(lat_unaligned, q_unaligned);
        check(lat_unaligned.offset() == 2 && q_unaligned.offset() == 2,
              "adversarial +1 BF16 offset check failed");
        auto got = sdpa(q_unaligned, lat_unaligned, ids, false);
        check(bit_equal(got, baseline_rm), "adversarial +1 BF16 unaligned slice memcmp mismatch");
    }

    // 2. Strided views with non-contiguous outer strides and +2B inner offset.
    {
        auto q_pad = mx::concatenate(
            {mx::zeros({rows, heads, 1}, mx::bfloat16), q}, 2);
        auto q_interleaved = mx::reshape(
            mx::concatenate({q_pad, mx::zeros_like(q_pad)}, 1), {rows * 2, heads, width + 1});
        auto q_strided = mx::slice(q_interleaved, {0, 0, 1}, {rows * 2, heads, width + 1}, {2, 1, 1});
        auto lat_pad = mx::concatenate({mx::zeros({total, 1}, mx::bfloat16), latent}, 1);
        auto lat_strided = mx::slice(lat_pad, {0, 1}, {total, width + 1});
        mx::eval(q_strided, lat_strided);
        auto got_rm = sdpa(q_strided, lat_strided, ids, false);
        check(bit_equal(got_rm, baseline_rm), "adversarial strided row-major memcmp mismatch");

        auto q_hm_src = mx::transpose(q_strided, {1, 0, 2});
        auto got_hm = sdpa(q_hm_src, lat_strided, ids, true);
        check(bit_equal(got_hm, baseline_hm), "adversarial strided head-major memcmp mismatch");
    }

    // 3. Odd length 2051 vs scalar 1-pass baseline.
    check(bit_equal(baseline_rm, scalar_1pass_fp32_sdpa(q, latent, ids)),
          "adversarial odd length 2051 scalar mismatch");

    // 4. All -1 masked rows produce exact zero with zero NaNs.
    {
        auto all_masked = mx::full({rows, l_sel}, -1, mx::int32);
        mx::eval(all_masked);
        auto got_rm = sdpa(q, latent, all_masked, false);
        auto got_hm = sdpa(mx::contiguous(mx::transpose(q, {1, 0, 2})), latent, all_masked, true);
        auto zeros_rm = mx::zeros({rows, heads, width}, mx::bfloat16);
        auto zeros_hm = mx::zeros({heads, rows, width}, mx::bfloat16);
        check(!has_any_nan(got_rm) && bit_equal(got_rm, zeros_rm),
              "adversarial all -1 mask row-major failed");
        check(!has_any_nan(got_hm) && bit_equal(got_hm, zeros_hm),
              "adversarial all -1 mask head-major failed");
    }

    // 5. Inject qNaN / +Inf / -Inf into heads 0..2 and verify heads 3..63 have 0 pollution.
    {
        auto q_clean = mx::contiguous(q);
        mx::eval(q_clean);
        mx::synchronize();
        std::vector<uint16_t> raw(static_cast<size_t>(rows) * heads * width);
        std::memcpy(raw.data(), q_clean.data<void>(), q_clean.nbytes());
        for (int r = 0; r < rows; ++r) {
            for (int d = 0; d < width; ++d) {
                raw[(static_cast<size_t>(r) * heads + 0) * width + d] = 0x7fc0u;
                raw[(static_cast<size_t>(r) * heads + 1) * width + d] = 0x7f80u;
                raw[(static_cast<size_t>(r) * heads + 2) * width + d] = 0xff80u;
            }
        }
        auto q_poison = mx::view(Array(raw.data(), {rows, heads, width}, mx::uint16), mx::bfloat16);
        auto q_poison_hm = mx::contiguous(mx::transpose(q_poison, {1, 0, 2}));
        mx::eval(q_poison, q_poison_hm);

        auto got_rm = sdpa(q_poison, latent, ids, false);
        auto got_hm = sdpa(q_poison_hm, latent, ids, true);
        auto clean_rm = mx::slice(got_rm, {0, 3, 0}, {rows, heads, width});
        auto expect_rm = mx::slice(baseline_rm, {0, 3, 0}, {rows, heads, width});
        auto clean_hm = mx::slice(got_hm, {3, 0, 0}, {heads, rows, width});
        auto expect_hm = mx::slice(baseline_hm, {3, 0, 0}, {heads, rows, width});
        check(!has_any_nan(clean_rm) && bit_equal(clean_rm, expect_rm),
              "adversarial head 0..2 poison contaminated row-major heads 3..63");
        check(!has_any_nan(clean_hm) && bit_equal(clean_hm, expect_hm),
              "adversarial head 0..2 poison contaminated head-major heads 3..63");
    }

    // 6. Recycled Metal buffer pool poisoned with 0x7fc0 qNaN returns 0 NaNs and
    //    physically reuses poisoned buffer addresses.
    {
        auto all_masked = mx::full({rows, l_sel}, -1, mx::int32);
        auto q_hm = mx::contiguous(mx::transpose(q, {1, 0, 2}));
        mx::eval(all_masked, q_hm);
        mx::synchronize();
        mx::clear_cache();
        std::unordered_set<uintptr_t> poisoned;
        {
            std::vector<Array> poison;
            for (int i = 0; i < 8; ++i) {
                auto p = mx::view(mx::full({rows, heads, width}, uint16_t(0x7fc0u), mx::uint16),
                                  mx::bfloat16);
                mx::eval(p);
                poisoned.insert(reinterpret_cast<uintptr_t>(p.data<void>()));
                poison.push_back(std::move(p));
            }
            mx::synchronize();
        }
        auto got_norm = sdpa(q, latent, ids, false);
        auto got_mask = sdpa(q, latent, all_masked, false);
        auto got_hm = sdpa(q_hm, latent, ids, true);
        mx::eval(got_norm, got_mask, got_hm);
        mx::synchronize();
        const bool reused_norm =
            poisoned.contains(reinterpret_cast<uintptr_t>(got_norm.data<void>()));
        const bool reused_mask =
            poisoned.contains(reinterpret_cast<uintptr_t>(got_mask.data<void>()));
        const bool reused_hm =
            poisoned.contains(reinterpret_cast<uintptr_t>(got_hm.data<void>()));
        check(reused_norm && reused_mask && reused_hm,
              "adversarial dirty pool did not reuse poisoned Metal buffers");
        check(!has_any_nan(got_norm) && bit_equal(got_norm, baseline_rm),
              "adversarial dirty pool normal output mismatch");
        check(!has_any_nan(got_mask) &&
                  bit_equal(got_mask, mx::zeros({rows, heads, width}, mx::bfloat16)),
              "adversarial dirty pool masked output mismatch");
        check(!has_any_nan(got_hm) && bit_equal(got_hm, baseline_hm),
              "adversarial dirty pool head-major output mismatch");
    }

    // 7. Unevaluated lazy views (no mx::eval before sdpa): step=2 slice, step=-1 reverse slice,
    //    outer and last-dim broadcast, lazy transpose({1,0,2}) zero-copy pass-through,
    //    last-dim transpose, and lazy non-contiguous ids.
    {
        auto q_wide = random_array({rows, heads, width * 2}, 8341, mx::bfloat16, 0.5f);
        auto lat_wide = random_array({total, width * 2}, 8342, mx::bfloat16, 0.5f);
        auto q1 = random_array({1, heads, width}, 8343, mx::bfloat16, 0.5f);
        auto lat1 = random_array({1, width}, 8344, mx::bfloat16, 0.5f);
        auto q_col = random_array({rows, heads, 1}, 8345, mx::bfloat16, 0.5f);
        auto lat_col = random_array({total, 1}, 8346, mx::bfloat16, 0.5f);
        auto q_t_src = random_array({rows, width, heads}, 8347, mx::bfloat16, 0.5f);
        auto ids_wide = mx::concatenate({ids, ids}, 1);
        auto ids_row0 = mx::slice(ids, {0, 0}, {1, l_sel});
        auto ids_t_src = mx::contiguous(mx::transpose(ids, {1, 0}));
        mx::eval(q_wide, lat_wide, q1, lat1, q_col, lat_col, q_t_src, ids_wide, ids_row0,
                 ids_t_src);

        // (a) Unevaluated last-dim step=2 slices on both q and latent.
        {
            auto lazy_q = mx::slice(q_wide, {0, 0, 0}, {rows, heads, width * 2}, {1, 1, 2});
            auto lazy_lat = mx::slice(lat_wide, {0, 0}, {total, width * 2}, {1, 2});
            check(!lazy_q.is_available() && !lazy_lat.is_available() &&
                      !has_valid_sdpa_strides(lazy_q, 3) && !has_valid_sdpa_strides(lazy_lat, 2),
                  "lazy step=2 slices must be unscheduled and rejected by stride check");
            auto got = sdpa(lazy_q, lazy_lat, ids, false);
            auto ref = scalar_1pass_fp32_sdpa(mx::contiguous(lazy_q), mx::contiguous(lazy_lat), ids);
            check(bit_equal(got, ref), "lazy step=2 slice memcmp mismatch");
        }

        // (b) Unevaluated negative-step reverse slices (outer and last dim).
        {
            auto lazy_q_rev0 =
                mx::slice(q, {rows - 1, 0, 0}, {-rows - 1, heads, width}, {-1, 1, 1});
            auto lazy_q_rev2 =
                mx::slice(q, {0, 0, width - 1}, {rows, heads, -width - 1}, {1, 1, -1});
            auto lazy_lat_rev0 =
                mx::slice(latent, {total - 1, 0}, {-total - 1, width}, {-1, 1});
            check(!lazy_q_rev0.is_available() && !lazy_q_rev2.is_available() &&
                      !lazy_lat_rev0.is_available() &&
                      !has_valid_sdpa_strides(lazy_q_rev0, 3) &&
                      !has_valid_sdpa_strides(lazy_q_rev2, 3) &&
                      !has_valid_sdpa_strides(lazy_lat_rev0, 2),
                  "lazy negative-step slices must be rejected by stride check");
            auto got0 = sdpa(lazy_q_rev0, lazy_lat_rev0, ids, false);
            auto ref0 =
                scalar_1pass_fp32_sdpa(mx::contiguous(lazy_q_rev0), mx::contiguous(lazy_lat_rev0),
                                       ids);
            auto got2 = sdpa(lazy_q_rev2, latent, ids, false);
            auto ref2 = scalar_1pass_fp32_sdpa(mx::contiguous(lazy_q_rev2), latent, ids);
            check(bit_equal(got0, ref0) && bit_equal(got2, ref2),
                  "lazy negative-step slice memcmp mismatch");
        }

        // (c) Unevaluated outer-dim and last-dim broadcasts on q and latent.
        {
            auto lazy_q_outer = mx::broadcast_to(q1, {rows, heads, width});
            auto lazy_lat_outer = mx::broadcast_to(lat1, {total, width});
            auto lazy_q_last = mx::broadcast_to(q_col, {rows, heads, width});
            auto lazy_lat_last = mx::broadcast_to(lat_col, {total, width});
            check(!lazy_q_outer.is_available() && !lazy_lat_outer.is_available() &&
                      !lazy_q_last.is_available() && !lazy_lat_last.is_available() &&
                      has_valid_sdpa_strides(lazy_q_outer, 3) &&
                      has_valid_sdpa_strides(lazy_lat_outer, 2) &&
                      !has_valid_sdpa_strides(lazy_q_last, 3) &&
                      !has_valid_sdpa_strides(lazy_lat_last, 2),
                  "lazy broadcast stride classification mismatch");
            auto got_outer = sdpa(lazy_q_outer, lazy_lat_outer, ids, false);
            auto ref_outer = scalar_1pass_fp32_sdpa(mx::contiguous(lazy_q_outer),
                                                    mx::contiguous(lazy_lat_outer), ids);
            auto got_last = sdpa(lazy_q_last, lazy_lat_last, ids, false);
            auto ref_last = scalar_1pass_fp32_sdpa(mx::contiguous(lazy_q_last),
                                                   mx::contiguous(lazy_lat_last), ids);
            check(bit_equal(got_outer, ref_outer) && bit_equal(got_last, ref_last),
                  "lazy broadcast memcmp mismatch");
        }

        // (d) Unevaluated Transpose({1,0,2}) zero-copy pass-through and last-dim Transpose({0,2,1}).
        {
            auto lazy_q_hm = mx::transpose(q, {1, 0, 2});
            auto lazy_q_last_t = mx::transpose(q_t_src, {0, 2, 1});
            check(!lazy_q_hm.is_available() && !lazy_q_last_t.is_available() &&
                      has_valid_sdpa_strides(lazy_q_hm, 3) &&
                      !has_valid_sdpa_strides(lazy_q_last_t, 3),
                  "lazy transpose stride classification mismatch");
            auto got_hm = sdpa(lazy_q_hm, latent, ids, true);
            auto got_last_t = sdpa(lazy_q_last_t, latent, ids, false);
            auto ref_last_t = scalar_1pass_fp32_sdpa(mx::contiguous(lazy_q_last_t), latent, ids);
            check(bit_equal(got_hm, baseline_hm) && bit_equal(got_last_t, ref_last_t),
                  "lazy transpose memcmp mismatch");
        }

        // (e) Unevaluated non-contiguous ids (broadcast, step=2 slice, transpose).
        {
            auto lazy_ids_bcast = mx::broadcast_to(ids_row0, {rows, l_sel});
            auto lazy_ids_step2 = mx::slice(ids_wide, {0, 0}, {rows, l_sel * 2}, {1, 2});
            auto lazy_ids_t = mx::transpose(ids_t_src, {1, 0});
            check(!lazy_ids_bcast.is_available() && !lazy_ids_step2.is_available() &&
                      !lazy_ids_t.is_available() &&
                      !vf::is_known_row_contiguous(lazy_ids_bcast) &&
                      !vf::is_known_row_contiguous(lazy_ids_step2) &&
                      !vf::is_known_row_contiguous(lazy_ids_t),
                  "lazy non-contiguous ids must be rejected by is_known_row_contiguous");
            auto got_bcast = sdpa(q, latent, lazy_ids_bcast, false);
            auto ref_bcast = scalar_1pass_fp32_sdpa(q, latent, mx::contiguous(lazy_ids_bcast));
            auto got_step2 = sdpa(q, latent, lazy_ids_step2, false);
            auto ref_step2 = scalar_1pass_fp32_sdpa(q, latent, mx::contiguous(lazy_ids_step2));
            auto got_t = sdpa(q, latent, lazy_ids_t, false);
            auto ref_t = scalar_1pass_fp32_sdpa(q, latent, mx::contiguous(lazy_ids_t));
            check(bit_equal(got_bcast, ref_bcast) && bit_equal(got_step2, ref_step2) &&
                      bit_equal(got_t, ref_t),
                  "lazy non-contiguous ids memcmp mismatch");
        }
    }
    std::cout << "sparse_sdpa_adversarial unaligned strided odd2051 mask isolation dirty_pool lazy OK"
              << std::endl;
}

void test_sparse_chunk_self_consistency() {
    using namespace glm53;
    constexpr int width = 512;
    constexpr int base_rows = 2049;
    constexpr int chunk_rows = 4096;
    auto w = synthetic_mla_weights(width);
    Parameters params;
    auto x_all = random_array({base_rows + chunk_rows, width}, 8401, mx::bfloat16, 0.5f);
    mx::eval(x_all);

    auto make_warmed_session = [&](int capacity, bool prealloc_full = false) {
        std::vector<Cache> sess;
        sess.reserve(layers);
        for (int l = 0; l < layers; ++l) {
            sess.emplace_back(capacity);
        }
        if (prealloc_full) {
            // Pre-size latent and pools storage so the upcoming 4096-row chunk fits without growth.
            sess[3].latent.assign(mx::zeros({capacity, rank}, mx::bfloat16), 0, false);
            sess[3].pools.assign(mx::zeros({capacity / pool_width, index_dim}, mx::bfloat16), 0,
                                 false);
            mx::eval(*sess[3].latent.storage(), *sess[3].pools.storage());
            mx::synchronize();
        }
        for (int b = 0; b < base_rows; b += 1024) {
            const int len = std::min(1024, base_rows - b);
            std::vector<GlmSegmentView> segs{{std::span<Cache>(sess), len, false}};
            std::vector<cohort::Span> sp{{0, len}};
            auto out = cohort::mla(w, params, 3, row_slice(x_all, b, b + len), segs, sp);
            std::vector<Array> roots{out};
            retain_cache(sess[3], roots, nullptr);
            mx::eval(roots);
        }
        mx::synchronize();
        return sess;
    };

    auto chunk = row_slice(x_all, base_rows, base_rows + chunk_rows);
    mx::eval(chunk);

    // Reference: single 4096-row segment.
    auto s_4096 = make_warmed_session(8192);
    std::vector<GlmSegmentView> v_4096{{std::span<Cache>(s_4096), chunk_rows, false}};
    std::vector<cohort::Span> sp_4096{{0, chunk_rows}};
    auto out_4096 = cohort::mla(w, params, 3, chunk, v_4096, sp_4096);
    {
        std::vector<Array> roots{out_4096};
        retain_cache(s_4096[3], roots, nullptr);
        mx::eval(roots);
        mx::synchronize();
    }

    // W=1: 4 x 1024 adjacent segments in one cohort::mla call, verifying in-place zero-copy donation.
    auto s_4x1024 = make_warmed_session(8192, true);
    check(s_4x1024[3].latent.storage().has_value() && s_4x1024[3].pools.storage().has_value() &&
              s_4x1024[3].latent.storage()->shape(0) >= base_rows + chunk_rows,
          "warmed session missing pre-sized latent or pools storage");
    const void* latent_ptr_before = s_4x1024[3].latent.storage()->data<void>();
    const void* pools_ptr_before = s_4x1024[3].pools.storage()->data<void>();
    std::vector<GlmSegmentView> v_4x1024;
    std::vector<cohort::Span> sp_4x1024;
    for (int i = 0; i < 4; ++i) {
        v_4x1024.push_back({std::span<Cache>(s_4x1024), 1024, false});
        sp_4x1024.push_back({i * 1024, 1024});
    }
    auto out_4x1024 = cohort::mla(w, params, 3, chunk, v_4x1024, sp_4x1024);
    {
        std::vector<Array> roots{out_4x1024};
        retain_cache(s_4x1024[3], roots, nullptr);
        mx::eval(roots);
        mx::synchronize();
    }
    const void* latent_ptr_after = s_4x1024[3].latent.storage()->data<void>();
    const void* pools_ptr_after = s_4x1024[3].pools.storage()->data<void>();
    check(latent_ptr_after == latent_ptr_before,
          "W=1 4x1024 cohort::mla copied latent buffer instead of donating in place");
    check(pools_ptr_after == pools_ptr_before,
          "W=1 4x1024 cohort::mla copied pools buffer instead of donating in place");

    // 16 x 256 adjacent segments in one cohort::mla call (verifying deep SliceUpdate chain zero-copy).
    auto s_16x256 = make_warmed_session(8192, true);
    const void* latent_ptr_16_before = s_16x256[3].latent.storage()->data<void>();
    const void* pools_ptr_16_before = s_16x256[3].pools.storage()->data<void>();
    std::vector<GlmSegmentView> v_16x256;
    std::vector<cohort::Span> sp_16x256;
    for (int i = 0; i < 16; ++i) {
        v_16x256.push_back({std::span<Cache>(s_16x256), 256, false});
        sp_16x256.push_back({i * 256, 256});
    }
    auto out_16x256 = cohort::mla(w, params, 3, chunk, v_16x256, sp_16x256);
    // Verify the >=18-deep lazy SliceUpdate + Slice view passes stride derivation zero-copy.
    auto lazy_deep_latent = row_slice(s_16x256[3].latent.active(), 0, base_rows + 256);
    check(!lazy_deep_latent.is_available() &&
              glm_mla_prefill::has_valid_sdpa_strides(lazy_deep_latent, 2),
          "16x256 deep SliceUpdate + Slice latent view must pass lazy stride check");
    {
        std::vector<Array> roots{out_16x256};
        retain_cache(s_16x256[3], roots, nullptr);
        mx::eval(roots);
        mx::synchronize();
    }
    check(s_16x256[3].latent.storage()->data<void>() == latent_ptr_16_before &&
              s_16x256[3].pools.storage()->data<void>() == pools_ptr_16_before,
          "W=1 16x256 cohort::mla copied latent or pools buffer instead of donating in place");

    auto check_same_cache = [](const Cache& a, const Cache& b, const char* label) {
        check(bit_equal(a.latent.active(), b.latent.active()), label);
        check(bit_equal(a.pools.active(), b.pools.active()), label);
        check(a.keys_tail.has_value() == b.keys_tail.has_value(), label);
        check(a.gate_tail.has_value() == b.gate_tail.has_value(), label);
        if (a.keys_tail) {
            check(bit_equal(*a.keys_tail, *b.keys_tail), label);
            check(bit_equal(*a.gate_tail, *b.gate_tail), label);
        }
    };
    check(bit_equal(out_4x1024, out_4096), "chunk self-consistency 4x1024 vs 4096 output mismatch");
    check(bit_equal(out_16x256, out_4096), "chunk self-consistency 16x256 vs 4096 output mismatch");
    check_same_cache(s_4x1024[3], s_4096[3], "chunk self-consistency 4x1024 cache mismatch");
    check_same_cache(s_16x256[3], s_4096[3], "chunk self-consistency 16x256 cache mismatch");
    std::cout << "sparse_chunk_self_consistency 4096 vs 4x1024 vs 16x256 zero-copy OK" << std::endl;
}

void test_sparse_ragged_cohort() {
    using namespace glm53;
    constexpr int width = 512;
    auto w = synthetic_mla_weights(width);
    Parameters params;

    // 4 lanes: dense, straddling 2048, sparse, and odd-tail sparse.
    const std::array<int, 4> init_lens{128, 1920, 2560, 2305};
    const std::array<int, 4> seg_lens{192, 256, 192, 131};

    auto make_lane = [&](int lane, int init_len) {
        std::vector<Cache> sess(layers);
        auto x_init = random_array({init_len, width}, 8500 + lane * 10, mx::bfloat16, 0.5f);
        mx::eval(x_init);
        for (int b = 0; b < init_len; b += 1024) {
            const int len = std::min(1024, init_len - b);
            std::vector<GlmSegmentView> v{{std::span<Cache>(sess), len, false}};
            std::vector<cohort::Span> sp{{0, len}};
            auto out = cohort::mla(w, params, 3, row_slice(x_init, b, b + len), v, sp);
            std::vector<Array> roots{out};
            retain_cache(sess[3], roots, nullptr);
            mx::eval(roots);
        }
        mx::synchronize();
        return sess;
    };

    std::vector<std::vector<Cache>> sess_cohort, sess_serial;
    std::vector<Array> x_parts;
    for (int l = 0; l < 4; ++l) {
        sess_cohort.push_back(make_lane(l, init_lens[l]));
        sess_serial.push_back(make_lane(l, init_lens[l]));
        auto xl = random_array({seg_lens[l], width}, 8550 + l, mx::bfloat16, 0.5f);
        mx::eval(xl);
        x_parts.push_back(std::move(xl));
    }
    auto x_flat = mx::concatenate(x_parts, 0);
    mx::eval(x_flat);

    std::vector<GlmSegmentView> segs;
    std::vector<cohort::Span> spans;
    int offset = 0;
    for (int l = 0; l < 4; ++l) {
        segs.push_back({std::span<Cache>(sess_cohort[l]), seg_lens[l], false});
        spans.push_back({offset, seg_lens[l]});
        offset += seg_lens[l];
    }
    auto out_cohort = cohort::mla(w, params, 3, x_flat, segs, spans);
    {
        std::vector<Array> roots{out_cohort};
        for (int l = 0; l < 4; ++l) {
            retain_cache(sess_cohort[l][3], roots, nullptr);
        }
        mx::eval(roots);
        mx::synchronize();
    }

    // Run each lane serially with the same per-lane projected inputs through advance_mla.
    std::vector<Array> serial_outs;
    for (int l = 0; l < 4; ++l) {
        std::vector<GlmSegmentView> single_seg{{std::span<Cache>(sess_serial[l]), seg_lens[l], false}};
        std::vector<cohort::Span> single_span{{0, seg_lens[l]}};
        auto out_l = cohort::mla(w, params, 3, x_parts[l], single_seg, single_span);
        std::vector<Array> roots{out_l};
        retain_cache(sess_serial[l][3], roots, nullptr);
        mx::eval(roots);
        serial_outs.push_back(std::move(out_l));
    }
    mx::synchronize();
    auto out_serial = mx::concatenate(std::move(serial_outs), 0);
    check(bit_equal(out_cohort, out_serial), "W=4 ragged cohort vs serial output memcmp mismatch");
    for (int l = 0; l < 4; ++l) {
        const auto& a = sess_cohort[l][3];
        const auto& b = sess_serial[l][3];
        check(bit_equal(a.latent.active(), b.latent.active()),
              "W=4 ragged cohort latent cache mismatch");
        check(bit_equal(a.pools.active(), b.pools.active()),
              "W=4 ragged cohort pools cache mismatch");
        check(a.keys_tail.has_value() == b.keys_tail.has_value(),
              "W=4 ragged cohort tail presence mismatch");
        if (a.keys_tail) {
            check(bit_equal(*a.keys_tail, *b.keys_tail) && bit_equal(*a.gate_tail, *b.gate_tail),
                  "W=4 ragged cohort tail memcmp mismatch");
        }
    }

    // Same-session adjacent [dense, straddling-2048, sparse] three-segment cohort vs serial.
    {
        const std::array<int, 3> tri_lens{1536, 1024, 512};
        auto x_tri = random_array({1536 + 1024 + 512, width}, 8570, mx::bfloat16, 0.5f);
        mx::eval(x_tri);
        std::vector<Cache> sess_tri_cohort(layers);
        std::vector<Cache> sess_tri_serial(layers);
        std::vector<GlmSegmentView> v_tri;
        std::vector<cohort::Span> sp_tri;
        int off = 0;
        for (int len : tri_lens) {
            v_tri.push_back({std::span<Cache>(sess_tri_cohort), len, false});
            sp_tri.push_back({off, len});
            off += len;
        }
        auto out_tri_cohort = cohort::mla(w, params, 3, x_tri, v_tri, sp_tri);
        {
            std::vector<Array> roots{out_tri_cohort};
            retain_cache(sess_tri_cohort[3], roots, nullptr);
            mx::eval(roots);
            mx::synchronize();
        }
        std::vector<Array> tri_serial_parts;
        off = 0;
        for (int len : tri_lens) {
            std::vector<GlmSegmentView> sv{{std::span<Cache>(sess_tri_serial), len, false}};
            std::vector<cohort::Span> ssp{{0, len}};
            auto o = cohort::mla(w, params, 3, row_slice(x_tri, off, off + len), sv, ssp);
            std::vector<Array> roots{o};
            retain_cache(sess_tri_serial[3], roots, nullptr);
            mx::eval(roots);
            tri_serial_parts.push_back(std::move(o));
            off += len;
        }
        mx::synchronize();
        auto out_tri_serial = mx::concatenate(std::move(tri_serial_parts), 0);
        check(bit_equal(out_tri_cohort, out_tri_serial),
              "same-session [dense, straddling, sparse] cohort output mismatch");
        check(bit_equal(sess_tri_cohort[3].latent.active(), sess_tri_serial[3].latent.active()) &&
                  bit_equal(sess_tri_cohort[3].pools.active(), sess_tri_serial[3].pools.active()),
              "same-session [dense, straddling, sparse] cohort cache mismatch");
    }

    // Non-adjacent [A, B, A] cohort segments vs serial.
    {
        auto sess_a_c = make_lane(10, 2100);
        auto sess_b_c = make_lane(11, 1900);
        auto sess_a_s = make_lane(10, 2100);
        auto sess_b_s = make_lane(11, 1900);
        auto xa0 = random_array({256, width}, 8581, mx::bfloat16, 0.5f);
        auto xb0 = random_array({256, width}, 8582, mx::bfloat16, 0.5f);
        auto xa1 = random_array({256, width}, 8583, mx::bfloat16, 0.5f);
        auto x_aba = mx::concatenate({xa0, xb0, xa1}, 0);
        mx::eval(xa0, xb0, xa1, x_aba);

        std::vector<GlmSegmentView> v_aba{
            {std::span<Cache>(sess_a_c), 256, false},
            {std::span<Cache>(sess_b_c), 256, false},
            {std::span<Cache>(sess_a_c), 256, false},
        };
        std::vector<cohort::Span> sp_aba{{0, 256}, {256, 256}, {512, 256}};
        auto out_aba_c = cohort::mla(w, params, 3, x_aba, v_aba, sp_aba);
        {
            std::vector<Array> roots{out_aba_c};
            retain_cache(sess_a_c[3], roots, nullptr);
            retain_cache(sess_b_c[3], roots, nullptr);
            mx::eval(roots);
            mx::synchronize();
        }
        auto run_one = [&](std::vector<Cache>& sess, const Array& xs) {
            std::vector<GlmSegmentView> sv{{std::span<Cache>(sess), xs.shape(0), false}};
            std::vector<cohort::Span> ssp{{0, xs.shape(0)}};
            auto o = cohort::mla(w, params, 3, xs, sv, ssp);
            std::vector<Array> roots{o};
            retain_cache(sess[3], roots, nullptr);
            mx::eval(roots);
            return o;
        };
        auto out_aba_s = mx::concatenate(
            {run_one(sess_a_s, xa0), run_one(sess_b_s, xb0), run_one(sess_a_s, xa1)}, 0);
        mx::synchronize();
        check(bit_equal(out_aba_c, out_aba_s), "non-adjacent [A, B, A] cohort output mismatch");
        check(bit_equal(sess_a_c[3].latent.active(), sess_a_s[3].latent.active()) &&
                  bit_equal(sess_a_c[3].pools.active(), sess_a_s[3].pools.active()) &&
                  bit_equal(sess_b_c[3].latent.active(), sess_b_s[3].latent.active()) &&
                  bit_equal(sess_b_c[3].pools.active(), sess_b_s[3].pools.active()),
              "non-adjacent [A, B, A] cohort cache mismatch");
    }
    std::cout << "sparse_ragged_cohort W=4 + [dense,straddling,sparse] + [A,B,A] OK" << std::endl;
}

void test_sparse_env_and_memory() {
    using namespace glm53;
    // 1. A/B environment switches: SPARSE_SDPA=0, FAST_SELECT=0, VERIFY_PREFILL_SPARSE=1.
    {
        constexpr int past = 2200;
        constexpr int rows = 32;
        constexpr int total = past + rows;
        constexpr int pool_count = total / pool_width;
        auto q = random_array({rows, heads, rank}, 8601, mx::bfloat16, 0.5f);
        auto latent = random_array({total, rank}, 8602, mx::bfloat16, 0.5f);
        auto index_q = random_array({rows, index_heads, index_dim}, 8603, mx::bfloat16, 0.5f);
        auto index_w = random_array({rows, index_heads}, 8604, mx::bfloat16, 0.1f);
        auto bank = random_array({pool_count, index_dim}, 8605, mx::bfloat16, 0.5f);
        mx::eval(q, latent, index_q, index_w, bank);

        Rows pools_cache(pool_count);
        pools_cache.append(bank);
        mx::eval(*pools_cache.storage());

        // Default (1, 1)
        glm_mla_prefill::counts = {};
        auto out_default = attend_sparse(q, latent, index_q, index_w, pools_cache, past, false, 1, false);
        mx::eval(out_default);
        check(glm_mla_prefill::counts.sdpa_calls > 0 &&
                  glm_mla_prefill::counts.fast_select_calls > 0,
              "default attend_sparse did not use prefill sparse SDPA and fast select");

        // FAST_SELECT=0 keeps SDPA and falls back to stock select (0-ULP identical to default).
        {
            ScopedEnv e_fs("VESPERFORGE_GLM_PREFILL_FAST_SELECT", "0");
            glm_mla_prefill::counts = {};
            auto out_stock_sel =
                attend_sparse(q, latent, index_q, index_w, pools_cache, past, false, 1, false);
            mx::eval(out_stock_sel);
            check(glm_mla_prefill::counts.sdpa_calls > 0 &&
                      glm_mla_prefill::counts.fast_select_calls == 0 &&
                      glm_mla_prefill::counts.stock_select_calls > 0,
                  "FAST_SELECT=0 counter check failed");
            check(bit_equal(out_stock_sel, out_default),
                  "FAST_SELECT=0 vs default memcmp mismatch");
        }

        // VERIFY_PREFILL_SPARSE=1 runs runtime 0-ULP selection and FP32 SDPA checks.
        {
            ScopedEnv e_ver("VESPERFORGE_GLM_VERIFY_PREFILL_SPARSE", "1");
            glm_mla_prefill::counts = {};
            auto out_ver =
                attend_sparse(q, latent, index_q, index_w, pools_cache, past, false, 1, false);
            mx::eval(out_ver);
            check(glm_mla_prefill::counts.verified > 0, "VERIFY_PREFILL_SPARSE=1 did not verify");
            check(bit_equal(out_ver, out_default), "VERIFY_PREFILL_SPARSE=1 output mismatch");
        }

        // SPARSE_SDPA=0 falls back completely to stock attend_sparse.
        {
            ScopedEnv e_sdpa("VESPERFORGE_GLM_PREFILL_SPARSE_SDPA", "0");
            glm_mla_prefill::counts = {};
            auto out_stock =
                attend_sparse(q, latent, index_q, index_w, pools_cache, past, false, 1, false);
            mx::eval(out_stock);
            check(glm_mla_prefill::counts.sdpa_calls == 0 &&
                      glm_mla_prefill::counts.fast_select_calls == 0,
                  "SPARSE_SDPA=0 must bypass glm_mla_prefill");
            auto ref_stock =
                attend_sparse_stock_prefill(q, latent, index_q, index_w, bank, past, false, 1);
            check(bit_equal(out_stock, ref_stock), "SPARSE_SDPA=0 stock fallback mismatch");
        }
    }

    // 2. Peak active memory delta at R=1024, pools=65536 must stay under 160 MiB.
    {
        constexpr int rows = 1024;
        constexpr int pools = 65536;
        constexpr int total = pools * pool_width;
        constexpr int past = total - rows;
        auto q = random_array({heads, rows, rank}, 8611, mx::bfloat16, 0.5f);
        auto latent = random_array({total, rank}, 8612, mx::bfloat16, 0.5f);
        auto index_q = random_array({rows, index_heads, index_dim}, 8613, mx::bfloat16, 0.5f);
        auto index_w = random_array({rows, index_heads}, 8614, mx::bfloat16, 0.1f);
        auto bank = random_array({pools, index_dim}, 8615, mx::bfloat16, 0.5f);
        mx::eval(q, latent, index_q, index_w, bank);
        mx::synchronize();
        mx::clear_cache();

        const size_t active_before = mx::get_active_memory();
        mx::reset_peak_memory();
        auto out = prefill_sparse_attention(q, latent, index_q, index_w, bank, past, true);
        mx::eval(out);
        mx::synchronize();
        const size_t peak_after = mx::get_peak_memory();
        const size_t delta_bytes = peak_after > active_before ? (peak_after - active_before) : 0;
        const double delta_mib = static_cast<double>(delta_bytes) / (1024.0 * 1024.0);
        std::cout << "sparse_env_and_memory R=1024 pools=65536 peak_delta_mib=" << delta_mib
                  << std::endl;
        check(delta_bytes < 160ull * 1024ull * 1024ull,
              "R=1024 pools=65536 peak memory delta exceeded 160 MiB");
    }
}

void test_linked_mlx_version() {
    check(std::string_view(mx::version()) == "0.32.5",
          "MLX version changed. Revalidate the GLM hyperconnection NAX path.");
}

} // namespace

int main() {
    test_linked_mlx_version();
    mx::set_default_device(mx::Device::gpu);
    mx::config::ScopedUpdate precision(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::cout << std::fixed << std::setprecision(3)
              << "MLX version=" << mx::version() << " stock_nax=" << mx::metal::is_nax_available()
              << std::endl;
    for (const auto& [name, test] :
         {std::pair{"B2", &test_pipeline}, std::pair{"B3", &test_kda}, std::pair{"B4", &test_hc},
          std::pair{"S3", &test_sparse_boundary_2048}, std::pair{"S4", &test_sparse_sdpa_parity},
          std::pair{"S5", &test_sparse_sdpa_adversarial},
          std::pair{"S6", &test_sparse_chunk_self_consistency},
          std::pair{"S7", &test_sparse_ragged_cohort},
          std::pair{"S8", &test_sparse_env_and_memory}}) {
        mx::reset_peak_memory();
        test();
        mx::synchronize();
        std::cout << name << " peak_active_bytes=" << mx::get_peak_memory() << std::endl;
    }
}
