// Offline UE8M0 FP8 KV/Indexer round-trip, ReLU FP8 Lightning Indexer Top-2048,
// and NaN-poisoned capacity tail adversarial tests for DSA Sparse NoPE MQA.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native \
//     -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_nemochonk_dsa.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_nemochonk_dsa
//   /tmp/native_nemochonk_dsa

#include "nemochonk.hpp"
#include "nemochonk_dsa.hpp"

#include <mlx/config.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace mx = mlx::core;
using namespace vf::nemochonk::dsa;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

Array make_f32(const mx::Shape& shape, std::mt19937& rng, float scale) {
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> buf(n);
    for (size_t i = 0; i < n; ++i) buf[i] = dist(rng);
    return Array(buf.data(), shape, mx::float32);
}

Array make_bf16(const mx::Shape& shape, std::mt19937& rng, float scale) {
    return mx::contiguous(mx::astype(make_f32(shape, rng, scale), mx::bfloat16));
}

bool all_finite(const Array& a) {
    Array ok = mx::all(mx::isfinite(mx::astype(a, mx::float32)));
    mx::eval(ok);
    return ok.item<bool>();
}

void require_exact_bytes(const Array& a_in, const Array& b_in, const std::string& label) {
    Array a = mx::contiguous(a_in);
    Array b = mx::contiguous(b_in);
    mx::eval({a, b});
    require(a.shape() == b.shape() && a.dtype() == b.dtype(), label + " metadata mismatch");
    if (std::memcmp(a.data<char>(), b.data<char>(), a.nbytes()) != 0) {
        std::fprintf(stderr, "FAIL [%s]: byte mismatch\n", label.c_str());
        std::exit(1);
    }
}

void require_exact_bf16(const Array& a_in, const Array& b_in, const std::string& label) {
    Array a = mx::contiguous(mx::astype(a_in, mx::bfloat16));
    Array b = mx::contiguous(mx::astype(b_in, mx::bfloat16));
    mx::eval({a, b});
    require(a.shape() == b.shape(), label + " shape mismatch");
    const auto* pa = reinterpret_cast<const uint16_t*>(a.data<mx::bfloat16_t>());
    const auto* pb = reinterpret_cast<const uint16_t*>(b.data<mx::bfloat16_t>());
    for (size_t i = 0; i < a.size(); ++i) {
        if (pa[i] != pb[i]) {
            const int ulp = static_cast<int>(pa[i] > pb[i] ? (pa[i] - pb[i]) : (pb[i] - pa[i]));
            std::fprintf(stderr, "FAIL [%s]: idx=%zu a=0x%04x b=0x%04x ulp=%d\n",
                         label.c_str(), i, pa[i], pb[i], ulp);
            std::exit(1);
        }
    }
}

// Fill [visible..cap) of a packed UE8M0 FP8 buffer with 0x7F (FP8 E4M3 NaN) and 0xFF (UE8M0 NaN scale).
Array make_poisoned_pool(const Array& valid_rows, int capacity, int dim) {
    const int groups = dim / kKvGroupSize;
    const int stride = dim + groups;
    Array vc = mx::contiguous(valid_rows);
    mx::eval(vc);
    const int visible = vc.shape(0);
    require(visible <= capacity && vc.shape(1) == stride, "poisoned pool shape");

    std::vector<uint8_t> buf(static_cast<size_t>(capacity) * stride);
    if (visible > 0) {
        std::memcpy(buf.data(), vc.data<uint8_t>(), static_cast<size_t>(visible) * stride);
    }
    for (int r = visible; r < capacity; ++r) {
        uint8_t* dst = buf.data() + static_cast<size_t>(r) * stride;
        std::memset(dst, 0x7F, static_cast<size_t>(dim));
        std::memset(dst + dim, 0xFF, static_cast<size_t>(groups));
    }
    return Array(buf.data(), {capacity, stride}, mx::uint8);
}

void test_ue8m0_kv_and_indexer_roundtrip() {
    std::mt19937 rng(5101);
    const int n = 37;
    Array k_bf = make_bf16({n, kHeadDim}, rng, 3.0f);
    Array v_bf = make_bf16({n, kHeadDim}, rng, 3.0f);
    Array ik_bf = make_bf16({n, kIndexerHeadDim}, rng, 3.0f);

    // Inject boundary rows: zero, 0x1.0p-126f, 0x1.0p-118f (FTZ-sensitive), 1e-7f, and 448 saturation.
    {
        mx::eval({k_bf, v_bf, ik_bf});
        std::vector<mx::bfloat16_t> kh(k_bf.data<mx::bfloat16_t>(), k_bf.data<mx::bfloat16_t>() + k_bf.size());
        std::vector<mx::bfloat16_t> vh(v_bf.data<mx::bfloat16_t>(), v_bf.data<mx::bfloat16_t>() + v_bf.size());
        std::vector<mx::bfloat16_t> ih(ik_bf.data<mx::bfloat16_t>(), ik_bf.data<mx::bfloat16_t>() + ik_bf.size());
        for (int j = 0; j < kHeadDim; ++j) {
            kh[0 * kHeadDim + j] = mx::bfloat16_t(0.0f);
            vh[0 * kHeadDim + j] = mx::bfloat16_t(0.0f);
            kh[1 * kHeadDim + j] = mx::bfloat16_t((j & 1) ? 0x1.0p-126f : -0x1.0p-126f);
            vh[1 * kHeadDim + j] = mx::bfloat16_t((j & 1) ? -0x1.0p-126f : 0x1.0p-126f);
            kh[2 * kHeadDim + j] = mx::bfloat16_t((j & 1) ? 0x1.0p-118f : -0x1.0p-118f);
            vh[2 * kHeadDim + j] = mx::bfloat16_t((j & 1) ? -0x1.0p-118f : 0x1.0p-118f);
            kh[3 * kHeadDim + j] = mx::bfloat16_t(1e-7f);
            vh[3 * kHeadDim + j] = mx::bfloat16_t(-1e-7f);
            kh[4 * kHeadDim + j] = mx::bfloat16_t((j & 1) ? 1e38f : -1e38f);
            vh[4 * kHeadDim + j] = mx::bfloat16_t((j & 1) ? -5000.0f : 5000.0f);
        }
        for (int j = 0; j < kIndexerHeadDim; ++j) {
            ih[0 * kIndexerHeadDim + j] = mx::bfloat16_t(0.0f);
            ih[1 * kIndexerHeadDim + j] = mx::bfloat16_t((j & 1) ? 0x1.0p-126f : -0x1.0p-126f);
            ih[2 * kIndexerHeadDim + j] = mx::bfloat16_t((j & 1) ? 0x1.0p-118f : -0x1.0p-118f);
            ih[3 * kIndexerHeadDim + j] = mx::bfloat16_t(1e-7f);
            ih[4 * kIndexerHeadDim + j] = mx::bfloat16_t((j & 1) ? 1e38f : -1e38f);
        }
        k_bf = Array(kh.data(), {n, kHeadDim}, mx::bfloat16);
        v_bf = Array(vh.data(), {n, kHeadDim}, mx::bfloat16);
        ik_bf = Array(ih.data(), {n, kIndexerHeadDim}, mx::bfloat16);
    }

    auto [kp, vp] = vf_nemochonk_dsa_write_kv_ue8m0(k_bf, v_bf);
    Array ikp = vf_nemochonk_dsa_pack_128_ue8m0(ik_bf);

    require(kp.shape() == mx::Shape({n, 264}) && vp.shape() == mx::Shape({n, 264}),
            "KV byte stride must be 264 + 264 = 528 B/tok");
    require(kp.nbytes() + vp.nbytes() == static_cast<size_t>(n) * 528u,
            "KV total bytes per token must equal 528");
    require(ikp.shape() == mx::Shape({n, 132}) && ikp.nbytes() == static_cast<size_t>(n) * 132u,
            "Indexer K byte stride must equal 132 B/tok");

    Array kp_ref = dsa_pack_ue8m0_ref(k_bf);
    Array vp_ref = dsa_pack_ue8m0_ref(v_bf);
    Array ikp_ref = dsa_pack_ue8m0_ref(ik_bf);

    require_exact_bytes(kp, kp_ref, "kv_k_pack_ue8m0");
    require_exact_bytes(vp, vp_ref, "kv_v_pack_ue8m0");
    require_exact_bytes(ikp, ikp_ref, "indexer_k_pack_ue8m0");

    // Verify zero row, 0x1.0p-126f, and 0x1.0p-118f round-trip exactly without FTZ drift.
    Array k_unp = dsa_unpack_ue8m0_ref(kp, kHeadDim);
    Array v_unp = dsa_unpack_ue8m0_ref(vp, kHeadDim);
    Array ik_unp = dsa_unpack_ue8m0_ref(ikp, kIndexerHeadDim);
    require(all_finite(k_unp) && all_finite(v_unp) && all_finite(ik_unp),
            "unpacked UE8M0 records including zero, tiny, and saturated rows must be finite");
    mx::eval({kp, ikp, k_unp, ik_unp});
    for (int j = 0; j < kHeadDim; ++j) {
        require(k_unp.data<float>()[0 * kHeadDim + j] == 0.0f, "zero row must round-trip to exact 0.0f");
        const float expected_126 = (j & 1) ? 0x1.0p-126f : -0x1.0p-126f;
        const float expected_118 = (j & 1) ? 0x1.0p-118f : -0x1.0p-118f;
        require(k_unp.data<float>()[1 * kHeadDim + j] == expected_126,
                "0x1.0p-126f KV row must round-trip exactly");
        require(k_unp.data<float>()[2 * kHeadDim + j] == expected_118,
                "0x1.0p-118f KV row must round-trip exactly");
    }
    for (int g = 0; g < kKvScaleBytes; ++g) {
        require(kp.data<uint8_t>()[1 * kKvPlaneBytes + kHeadDim + g] == 0u,
                "0x1.0p-126f UE8M0 scale byte must be 0");
        require(kp.data<uint8_t>()[2 * kKvPlaneBytes + kHeadDim + g] == 1u,
                "0x1.0p-118f UE8M0 scale byte must be 1");
    }
    for (int j = 0; j < kIndexerHeadDim; ++j) {
        const float expected_126 = (j & 1) ? 0x1.0p-126f : -0x1.0p-126f;
        const float expected_118 = (j & 1) ? 0x1.0p-118f : -0x1.0p-118f;
        require(ik_unp.data<float>()[1 * kIndexerHeadDim + j] == expected_126,
                "0x1.0p-126f indexer K row must round-trip exactly");
        require(ik_unp.data<float>()[2 * kIndexerHeadDim + j] == expected_118,
                "0x1.0p-118f indexer K row must round-trip exactly");
    }

    // Verify DsaKvCache grows via vf::kv_capacity without fixed cap.
    DsaKvCache cache;
    cache.ensure_capacity(512);
    require(cache.capacity == vf::kv_capacity(512, 0), "cache growth 512");
    cache.ensure_capacity(4096);
    require(cache.capacity == vf::kv_capacity(4096, 0), "cache growth 4096");
    require(vf::kv_capacity(100000, 0) == 131072, "kv_capacity 64K paging above 64K");
    require(vf::kv_capacity(6000, 8192) == 8192, "kv_capacity limit cap");

    std::puts("PASS [ue8m0_kv_and_indexer_roundtrip]: 528 B/tok KV + 132 B/tok Indexer K 0-ULP + 0x1p-126/0x1p-118 + 448 saturation");
}

void test_indexer_layernorm_and_topk_exactness() {
    std::mt19937 rng(5102);

    // 1. Verify q_input_norm [3072] and k_norm [128] LayerNorm (mean + var + bias, eps=1e-6).
    for (int dim : {128, 3072}) {
        Array x = make_bf16({5, dim}, rng, 2.5f) + Array(3.0f, mx::bfloat16);
        Array w = make_bf16({dim}, rng, 1.0f);
        Array b = make_bf16({dim}, rng, 0.5f);
        Array got = vf_nemochonk_layernorm_bf16(x, w, b, kDefaultLayerNormEps);
        Array ref = dsa_layernorm_ref(x, w, b, kDefaultLayerNormEps);
        Array diff = mx::max(mx::abs(mx::astype(got, mx::float32) - mx::astype(ref, mx::float32)));
        mx::eval(diff);
        require(diff.item<float>() < 2e-2f && all_finite(got), "LayerNorm mismatch");
    }

    // 2. Verify analytic 1 / sqrt(head_dim * n_heads) indexer score scaling for H_idx in {4, 8}.
    for (int h_idx : {4, 8}) {
        Array q_ones = vf_nemochonk_dsa_pack_128_ue8m0(mx::ones({1, h_idx, 128}, mx::bfloat16));
        Array k_ones = vf_nemochonk_dsa_pack_128_ue8m0(mx::ones({1, 128}, mx::bfloat16));
        Array w_ones = mx::ones({1, h_idx}, mx::float32);
        const int32_t pq0 = 0;
        Array pos_q(&pq0, {1}, mx::int32);
        Array sc_gpu = vf_nemochonk_dsa_indexer_score_metal(q_ones, w_ones, k_ones, pos_q, 1);
        auto [sc_ref, _] = dsa_indexer_score_and_topk_ref(q_ones, w_ones, k_ones, pos_q, 1, 1);
        require_exact_bytes(sc_gpu, sc_ref, "indexer_scale_gpu_vs_ref_h" + std::to_string(h_idx));
        mx::eval(sc_gpu);
        const float expected = static_cast<float>(128 * h_idx) / std::sqrt(static_cast<float>(128 * h_idx));
        require(std::fabs(sc_gpu.data<float>()[0] - expected) < 1e-5f,
                "indexer score scaling mismatch for H_idx=" + std::to_string(h_idx));
    }

    // 3. Sweep V in {1, 19, 32, 33, 512, 2047, 2048, 2049, 8192} for H_idx in {4, 8}.
    const std::vector<int> vis_sweep = {1, 19, 32, 33, 512, 2047, 2048, 2049, 8192};
    for (int h_idx : {4, 8}) {
        const int max_cap = 8192;
        Array k_all_fp8 = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({max_cap, 128}, rng, 1.5f));
        mx::eval(k_all_fp8);

        for (int vis : vis_sweep) {
            const int q_len = 2;
            Array q_fp8 = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({q_len, h_idx, 128}, rng, 1.5f));
            Array w_idx = make_f32({q_len, h_idx}, rng, 1.0f);
            const std::array<int32_t, 2> pq_host = {vis - 1, std::max(0, vis - 2)};
            const std::array<int32_t, 2> vl_host = {vis, std::max(1, vis - 1)};
            Array pos_q(pq_host.data(), {q_len}, mx::int32);
            Array vis_lens(vl_host.data(), {q_len}, mx::int32);

            Array scores_gpu = vf_nemochonk_dsa_indexer_score_metal(
                q_fp8, w_idx, k_all_fp8, pos_q, vis);
            Array sel_gpu = vf_nemochonk_dsa_indexer_topk_metal(scores_gpu, vis_lens, kDefaultTopK);
            auto [scores_ref, sel_ref] = dsa_indexer_score_and_topk_ref(
                q_fp8, w_idx, k_all_fp8, pos_q, vis, kDefaultTopK);

            mx::eval({scores_gpu, scores_ref, sel_gpu, sel_ref});
            const float* sg_f = scores_gpu.data<float>();
            const float* sr_f = scores_ref.data<float>();
            for (size_t i = 0; i < scores_gpu.size(); ++i) {
                if (std::isinf(sr_f[i]) && sr_f[i] < 0.0f) {
                    require(std::isinf(sg_f[i]) && sg_f[i] < 0.0f,
                            "indexer masked score mismatch at H_idx=" + std::to_string(h_idx));
                } else {
                    const float tol = 1e-4f * std::max(1.0f, std::fabs(sr_f[i]));
                    require(std::isfinite(sg_f[i]) && std::fabs(sg_f[i] - sr_f[i]) <= tol,
                            "indexer scaled score drift at H_idx=" + std::to_string(h_idx) +
                                " V=" + std::to_string(vis));
                }
            }

            // Check causal mask on row 1 (pos_q = vis - 2 -> slot vis - 1 must be -INF when vis >= 2).
            if (vis >= 2) {
                const float masked_score = scores_gpu.data<float>()[1 * vis + (vis - 1)];
                require(std::isinf(masked_score) && masked_score < 0.0f,
                        "causal mask must emit -INF for s > pos_q");
            }

            // Verify exact Top-2048 index set match.
            const int32_t* sg = sel_gpu.data<int32_t>();
            const int32_t* sr = sel_ref.data<int32_t>();
            for (int r = 0; r < q_len; ++r) {
                const int rv = vl_host[static_cast<size_t>(r)];
                const int expected_valid = std::min(rv, kDefaultTopK);
                std::set<int32_t> set_gpu, set_ref;
                for (int i = 0; i < kDefaultTopK; ++i) {
                    const int32_t g = sg[r * kDefaultTopK + i];
                    const int32_t e = sr[r * kDefaultTopK + i];
                    if (g >= 0) {
                        require(g < rv, "selected index exceeds visible range");
                        set_gpu.insert(g);
                    }
                    if (e >= 0) set_ref.insert(e);
                }
                require(static_cast<int>(set_gpu.size()) == expected_valid,
                        "valid count mismatch at V=" + std::to_string(vis));
                require(set_gpu == set_ref,
                        "exact Top-2048 index set mismatch at H_idx=" + std::to_string(h_idx) +
                            " V=" + std::to_string(vis));
            }
        }
    }
    std::puts("PASS [indexer_layernorm_and_topk_exactness]: H_idx in {4,8}, V in {1..8192}, exact Top-2048 set");
}

void test_nan_poisoned_pool_adversarial() {
    std::mt19937 rng(5103);
    const int capacity = 4096;
    const std::vector<int> vis_sweep = {
        1, 3, 15, 16, 17, 31, 32, 33, 63, 511, 2047, 2048, 2051
    };

    // Pre-generate valid base rows up to 2051 so each sweep step slices [0..visible) and poisons [visible..4096).
    const int max_vis_test = 2051;
    auto [k_valid_all, v_valid_all] = vf_nemochonk_dsa_write_kv_ue8m0(
        make_bf16({max_vis_test, kHeadDim}, rng, 1.5f),
        make_bf16({max_vis_test, kHeadDim}, rng, 1.5f));
    Array ik_valid_all = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({max_vis_test, kIndexerHeadDim}, rng, 1.5f));
    mx::eval({k_valid_all, v_valid_all, ik_valid_all});

    for (int vis : vis_sweep) {
        Array k_pool = make_poisoned_pool(
            mx::slice(k_valid_all, {0, 0}, {vis, kKvPlaneBytes}), capacity, kHeadDim);
        Array v_pool = make_poisoned_pool(
            mx::slice(v_valid_all, {0, 0}, {vis, kKvPlaneBytes}), capacity, kHeadDim);
        Array ik_pool = make_poisoned_pool(
            mx::slice(ik_valid_all, {0, 0}, {vis, kIndexerKeyBytes}), capacity, kIndexerHeadDim);

        // 1. Test Indexer scorer + Top-K against NaN-poisoned tail (with max_vis > vis to exercise tile tail).
        const int max_vis_pad = std::min(capacity, ((vis + 31) / 32) * 32 + 16);
        for (int h_idx : {4, 8}) {
            Array q_fp8 = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({1, h_idx, 128}, rng, 1.5f));
            Array w_idx = make_f32({1, h_idx}, rng, 1.0f);
            const int32_t pq_val = vis - 1;
            const int32_t vl_val = vis;
            Array pos_q(&pq_val, {1}, mx::int32);
            Array vis_lens(&vl_val, {1}, mx::int32);

            Array scores = vf_nemochonk_dsa_indexer_score_metal(
                q_fp8, w_idx, ik_pool, pos_q, max_vis_pad);
            mx::eval(scores);
            const float* sp = scores.data<float>();
            for (int s = 0; s < max_vis_pad; ++s) {
                require(!std::isnan(sp[s]), "Indexer NaN leak at vis=" + std::to_string(vis));
                if (s < vis) {
                    require(std::isfinite(sp[s]), "Indexer non-finite valid score");
                } else {
                    require(std::isinf(sp[s]) && sp[s] < 0.0f, "Indexer masked slot not -INF");
                }
            }

            Array sel = vf_nemochonk_dsa_indexer_topk_metal(scores, vis_lens, kDefaultTopK);
            mx::eval(sel);
            const int32_t* selp = sel.data<int32_t>();
            for (int i = 0; i < kDefaultTopK; ++i) {
                if (i < std::min(vis, kDefaultTopK)) {
                    require(selp[i] >= 0 && selp[i] < vis, "Indexer selected poisoned slot");
                } else {
                    require(selp[i] == -1, "Indexer failed to pad -1");
                }
            }

            // 2. Test Sparse NoPE MQA (16:1 Nano and 32:1 Flash, split_k = 1 and 8) on NaN-poisoned K/V pools
            //    and -1 padded sel slots (also inject an OOB poisoned index >= vis in the last test slot).
            if (h_idx == 4) {
                for (int h_q : {16, 32}) {
                    Array q = make_bf16({1, h_q, kHeadDim}, rng, 1.2f);
                    DsaAttnConfig acfg;
                    acfg.num_heads = h_q;
                    acfg.split_k = 1;

                    Array out_s1 = vf_nemochonk_dsa_sparse_mqa_metal(q, k_pool, v_pool, sel, vis_lens, acfg);
                    Array gpu_ref = dsa_sparse_mqa_gpu_ref(q, k_pool, v_pool, sel, vis_lens, acfg);
                    Array cpu_ref = dsa_sparse_mqa_ref(q, k_pool, v_pool, sel, vis_lens, acfg);
                    require(all_finite(out_s1), "MQA split=1 NaN/Inf leak at vis=" + std::to_string(vis));
                    require_exact_bf16(out_s1, gpu_ref,
                                       "mqa_poison_h" + std::to_string(h_q) + "_v" + std::to_string(vis));
                    Array cpu_diff = mx::max(mx::abs(
                        mx::astype(out_s1, mx::float32) - mx::astype(cpu_ref, mx::float32)));
                    mx::eval(cpu_diff);
                    require(cpu_diff.item<float>() < 1e-3f,
                            "MQA CPU oracle drift at vis=" + std::to_string(vis));

                    acfg.split_k = 8;
                    Array out_s8 = vf_nemochonk_dsa_sparse_mqa_metal(q, k_pool, v_pool, sel, vis_lens, acfg);
                    require(all_finite(out_s8), "MQA split=8 NaN/Inf leak at vis=" + std::to_string(vis));
                    Array diff = mx::max(mx::abs(mx::astype(out_s8, mx::float32) - mx::astype(gpu_ref, mx::float32)));
                    mx::eval(diff);
                    require(diff.item<float>() < 2e-2f,
                            "MQA split=8 drift at vis=" + std::to_string(vis));

                    // Inject explicit poisoned OOB indices (>= vis) into unused slots to confirm 0*NaN immunity.
                    if (vis < kDefaultTopK) {
                        std::vector<int32_t> sel_oob(selp, selp + kDefaultTopK);
                        sel_oob[static_cast<size_t>(vis)] = std::min(vis + 7, capacity - 1);
                        Array sel_bad(sel_oob.data(), {1, kDefaultTopK}, mx::int32);
                        acfg.split_k = 1;
                        Array out_oob = vf_nemochonk_dsa_sparse_mqa_metal(q, k_pool, v_pool, sel_bad, vis_lens, acfg);
                        require(all_finite(out_oob), "MQA OOB poisoned slot leaked NaN");
                        require_exact_bf16(out_oob, gpu_ref,
                                           "mqa_oob_poison_h" + std::to_string(h_q) + "_v" + std::to_string(vis));
                    }
                }
            }
        }
    }
    std::puts("PASS [nan_poisoned_pool_adversarial]: 0x7F/0xFF tail + -1 slots across vis in {1..2051}, 0 NaN, 0-ULP");
}

void test_q_tiled_and_query_tile64_zero_ulp() {
    std::mt19937 rng(5104);
    const int q_len = 193;

    for (int h_idx : {4, 8}) {
        for (int pos0 : {0, 2100}) {
            const int max_vis = pos0 + q_len;
            const int capacity = max_vis + 96;
            const int top_k_eff = std::min(max_vis, kDefaultTopK);

            Array k_valid = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({max_vis, kIndexerHeadDim}, rng, 1.5f));
            Array ik_pool = make_poisoned_pool(k_valid, capacity, kIndexerHeadDim);
            Array q_fp8 = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({q_len, h_idx, kIndexerHeadDim}, rng, 1.5f));
            Array w_idx = make_f32({q_len, h_idx}, rng, 1.0f);

            std::vector<int32_t> pos_host(static_cast<size_t>(q_len));
            std::vector<int32_t> vis_host(static_cast<size_t>(q_len));
            for (int t = 0; t < q_len; ++t) {
                pos_host[static_cast<size_t>(t)] = pos0 + t;
                vis_host[static_cast<size_t>(t)] = pos0 + t + 1;
            }
            Array pos_q(pos_host.data(), {q_len}, mx::int32);
            Array vis_lens(vis_host.data(), {q_len}, mx::int32);

            Array scores_qtile = vf_nemochonk_dsa_indexer_score_metal(
                q_fp8, w_idx, ik_pool, pos_q, max_vis, false);
            Array scores_single = vf_nemochonk_dsa_indexer_score_metal(
                q_fp8, w_idx, ik_pool, pos_q, max_vis, true);
            const std::string tag = "qtile_h" + std::to_string(h_idx) + "_pos" + std::to_string(pos0);
            require_exact_bytes(scores_qtile, scores_single, tag + "_scores");

            mx::eval(scores_qtile);
            const float* sp = scores_qtile.data<float>();
            for (int r = 0; r < q_len; ++r) {
                const int pq = pos0 + r;
                const float* row_s = sp + static_cast<size_t>(r) * static_cast<size_t>(max_vis);
                for (int s = 0; s < max_vis; ++s) {
                    if (s <= pq) {
                        require(std::isfinite(row_s[s]), tag + " non-finite valid score");
                    } else {
                        require(std::isinf(row_s[s]) && row_s[s] < 0.0f, tag + " masked slot not -INF");
                    }
                }
            }

            Array sel_tiled = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
                q_fp8, w_idx, ik_pool, pos_q, vis_lens, pos0, kDefaultTopK,
                vf::nemochonk::kPrefillIndexerQueryTile, false);
            Array sel_untiled = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
                q_fp8, w_idx, ik_pool, pos_q, vis_lens, pos0, kDefaultTopK, q_len, true);
            require(sel_tiled.shape() == mx::Shape({q_len, top_k_eff}), tag + " tiled shape mismatch");
            require_exact_bytes(sel_tiled, sel_untiled, tag + "_topk");
        }
    }
    std::puts("PASS [q_tiled_and_query_tile64_zero_ulp]: H_idx in {4,8}, L=193, pos0 in {0,2100}, 0-ULP + NaN tail safe");
}

void test_large_max_vis_transient_peak_bound() {
    std::mt19937 rng(5105);
    const int q_len = 512;
    const int h_idx = 4;
    const int pos0 = 130560;
    const int max_vis = pos0 + q_len;
    const int capacity = 131200;

    // Warm up Metal pipelines with a small call before peak memory measurement.
    {
        Array kw = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({32, kIndexerHeadDim}, rng, 1.0f));
        Array qw = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({16, h_idx, kIndexerHeadDim}, rng, 1.0f));
        Array ww = make_f32({16, h_idx}, rng, 1.0f);
        std::vector<int32_t> pw(16), vw(16);
        for (int t = 0; t < 16; ++t) {
            pw[static_cast<size_t>(t)] = t;
            vw[static_cast<size_t>(t)] = t + 1;
        }
        Array warm = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
            qw, ww, kw, Array(pw.data(), {16}, mx::int32), Array(vw.data(), {16}, mx::int32),
            0, kDefaultTopK, vf::nemochonk::kPrefillIndexerQueryTile);
        mx::eval(warm);
        mx::synchronize();
    }

    // Build deterministic 131072 valid packed keys plus NaN-poisoned tail up to 131200.
    Array k_base = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({256, kIndexerHeadDim}, rng, 1.5f));
    Array k_valid = mx::contiguous(mx::tile(k_base, {max_vis / 256, 1}));
    Array ik_pool = make_poisoned_pool(k_valid, capacity, kIndexerHeadDim);
    Array q_fp8 = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({q_len, h_idx, kIndexerHeadDim}, rng, 1.5f));
    Array w_idx = make_f32({q_len, h_idx}, rng, 1.0f);

    std::vector<int32_t> pos_host(static_cast<size_t>(q_len));
    std::vector<int32_t> vis_host(static_cast<size_t>(q_len));
    for (int t = 0; t < q_len; ++t) {
        pos_host[static_cast<size_t>(t)] = pos0 + t;
        vis_host[static_cast<size_t>(t)] = pos0 + t + 1;
    }
    Array pos_q(pos_host.data(), {q_len}, mx::int32);
    Array vis_lens(vis_host.data(), {q_len}, mx::int32);

    mx::eval({q_fp8, w_idx, ik_pool, pos_q, vis_lens});
    mx::synchronize();
    mx::clear_cache();
    const size_t baseline = mx::get_active_memory();
    mx::reset_peak_memory();

    Array sel = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
        q_fp8, w_idx, ik_pool, pos_q, vis_lens, pos0, kDefaultTopK,
        vf::nemochonk::kPrefillIndexerQueryTile);
    mx::eval(sel);
    mx::synchronize();
    const size_t peak_mem = mx::get_peak_memory();
    const size_t peak_delta = peak_mem > baseline ? (peak_mem - baseline) : 0u;

    require(sel.shape() == mx::Shape({q_len, kDefaultTopK}), "large max_vis sel shape mismatch");
    const int32_t* sp = sel.data<int32_t>();
    for (int r : {0, q_len - 1}) {
        const int rv = pos0 + r + 1;
        for (int i = 0; i < kDefaultTopK; ++i) {
            const int32_t idx = sp[static_cast<size_t>(r) * kDefaultTopK + static_cast<size_t>(i)];
            require(idx >= 0 && idx < rv, "large max_vis selected index out of range");
        }
    }
    require(peak_delta < 64ULL * 1024ULL * 1024ULL,
            "tiled indexer transient peak exceeded 64 MiB: " + std::to_string(peak_delta));
    std::printf("PASS [large_max_vis_transient_peak_bound]: L=512 max_vis=131072 peak_delta=%.2f MiB (< 64 MiB)\n",
                static_cast<double>(peak_delta) / (1024.0 * 1024.0));
}

void test_decode_split_k_schedule_accuracy_and_cross_width_zero_ulp() {
    std::mt19937 rng(5106);
    const std::vector<int> vis_sweep = {17, 64, 65, 192, 193, 512, 513, 1024, 1025, 2048, 2500};
    const int max_vis = 2500;
    const int capacity = 2600;

    std::set<int> seen_splits;
    for (int vis : vis_sweep) {
        const int top_k_eff = std::min(vis, kDefaultTopK);
        seen_splits.insert(vf::nemochonk::dsa_decode_split_k(top_k_eff));
    }
    require(seen_splits == std::set<int>({1, 2, 4, 8, 16}),
            "dsa_decode_split_k must cover {1, 2, 4, 8, 16}");

    auto [k_valid_all, v_valid_all] = vf_nemochonk_dsa_write_kv_ue8m0(
        make_bf16({max_vis, kHeadDim}, rng, 1.4f),
        make_bf16({max_vis, kHeadDim}, rng, 1.4f));
    Array ik_valid_all = vf_nemochonk_dsa_pack_128_ue8m0(
        make_bf16({max_vis, kIndexerHeadDim}, rng, 1.4f));
    mx::eval({k_valid_all, v_valid_all, ik_valid_all});

    for (int vis : vis_sweep) {
        const int top_k_eff = std::min(vis, kDefaultTopK);
        const int split_k = vf::nemochonk::dsa_decode_split_k(top_k_eff);

        Array k_pool = make_poisoned_pool(
            mx::slice(k_valid_all, {0, 0}, {vis, kKvPlaneBytes}), capacity, kHeadDim);
        Array v_pool = make_poisoned_pool(
            mx::slice(v_valid_all, {0, 0}, {vis, kKvPlaneBytes}), capacity, kHeadDim);
        Array ik_pool = make_poisoned_pool(
            mx::slice(ik_valid_all, {0, 0}, {vis, kIndexerKeyBytes}), capacity, kIndexerHeadDim);

        Array q_idx = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({1, 4, kIndexerHeadDim}, rng, 1.4f));
        Array w_idx = make_f32({1, 4}, rng, 1.0f);
        const int32_t pq_val = vis - 1;
        const int32_t vl_val = vis;
        Array pos_q(&pq_val, {1}, mx::int32);
        Array vis_lens(&vl_val, {1}, mx::int32);

        Array scores = vf_nemochonk_dsa_indexer_score_metal(q_idx, w_idx, ik_pool, pos_q, vis);
        Array sel = vf_nemochonk_dsa_indexer_topk_metal(scores, vis_lens, top_k_eff);
        require(sel.shape() == mx::Shape({1, top_k_eff}), "decode sel shape mismatch");

        for (int h_q : {16, 32}) {
            Array q = make_bf16({1, h_q, kHeadDim}, rng, 1.2f);
            DsaAttnConfig cfg_s1{};
            cfg_s1.num_heads = h_q;
            cfg_s1.split_k = 1;
            DsaAttnConfig cfg_sk = cfg_s1;
            cfg_sk.split_k = split_k;

            Array out_s1 = vf_nemochonk_dsa_sparse_mqa_metal(q, k_pool, v_pool, sel, vis_lens, cfg_s1);
            Array out_sk1 = vf_nemochonk_dsa_sparse_mqa_metal(q, k_pool, v_pool, sel, vis_lens, cfg_sk);
            Array out_sk2 = vf_nemochonk_dsa_sparse_mqa_metal(q, k_pool, v_pool, sel, vis_lens, cfg_sk);
            require(all_finite(out_sk1), "decode split_k output must be finite");
            require_exact_bf16(out_sk1, out_sk2,
                               "split_k_determinism_h" + std::to_string(h_q) + "_v" + std::to_string(vis));
            if (split_k == 1) {
                require_exact_bf16(out_sk1, out_s1,
                                   "split_k1_exact_h" + std::to_string(h_q) + "_v" + std::to_string(vis));
            } else {
                Array diff = mx::max(mx::abs(
                    mx::astype(out_sk1, mx::float32) - mx::astype(out_s1, mx::float32)));
                mx::eval(diff);
                require(diff.item<float>() < 2e-3f,
                        "decode split_k accuracy drift at h=" + std::to_string(h_q) +
                            " vis=" + std::to_string(vis));
            }
        }
    }

    // Heterogeneous W=4 group verifies W=1 vs W=4 per-lane split_k matching at 0-ULP.
    const std::array<int, 4> vis_group = {17, 193, 700, 2048};
    Array q_batch = make_bf16({4, 16, kHeadDim}, rng, 1.2f);
    Array q_idx_batch = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({4, 4, kIndexerHeadDim}, rng, 1.4f));
    Array w_idx_batch = make_f32({4, 4}, rng, 1.0f);

    std::vector<Array> single_outs;
    std::vector<Array> batch_outs;
    single_outs.reserve(4);
    batch_outs.reserve(4);
    for (int b = 0; b < 4; ++b) {
        const int vis = vis_group[static_cast<size_t>(b)];
        const int top_k_eff = std::min(vis, kDefaultTopK);
        Array k_pool = make_poisoned_pool(
            mx::slice(k_valid_all, {0, 0}, {vis, kKvPlaneBytes}), capacity, kHeadDim);
        Array v_pool = make_poisoned_pool(
            mx::slice(v_valid_all, {0, 0}, {vis, kKvPlaneBytes}), capacity, kHeadDim);
        Array ik_pool = make_poisoned_pool(
            mx::slice(ik_valid_all, {0, 0}, {vis, kIndexerKeyBytes}), capacity, kIndexerHeadDim);

        Array qb = mx::slice(q_batch, {b, 0, 0}, {b + 1, 16, kHeadDim});
        Array qib = mx::slice(q_idx_batch, {b, 0, 0}, {b + 1, 4, kIndexerKeyBytes});
        Array wib = mx::slice(w_idx_batch, {b, 0}, {b + 1, 4});
        const int32_t pq_val = vis - 1;
        const int32_t vl_val = vis;
        Array pos_q(&pq_val, {1}, mx::int32);
        Array vis_lens(&vl_val, {1}, mx::int32);

        DsaAttnConfig acfg{};
        acfg.num_heads = 16;
        acfg.split_k = vf::nemochonk::dsa_decode_split_k(top_k_eff);

        Array sel_single = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
            qib, wib, ik_pool, pos_q, vis_lens, pq_val, kDefaultTopK,
            vf::nemochonk::kPrefillIndexerQueryTile);
        single_outs.push_back(vf_nemochonk_dsa_sparse_mqa_metal(qb, k_pool, v_pool, sel_single, vis_lens, acfg));

        Array sc_b = vf_nemochonk_dsa_indexer_score_metal(qib, wib, ik_pool, pos_q, vis);
        Array sel_b = vf_nemochonk_dsa_indexer_topk_metal(sc_b, vis_lens, top_k_eff);
        batch_outs.push_back(vf_nemochonk_dsa_sparse_mqa_metal(qb, k_pool, v_pool, sel_b, vis_lens, acfg));
    }
    for (int b = 0; b < 4; ++b) {
        require_exact_bf16(single_outs[static_cast<size_t>(b)], batch_outs[static_cast<size_t>(b)],
                           "hetero_w4_lane_" + std::to_string(b));
    }
    std::puts("PASS [decode_split_k_schedule_accuracy_and_cross_width_zero_ulp]: split_k in {1,2,4,8,16} + W=4 hetero 0-ULP");
}

uint32_t host_f32_to_desc_key(float score) {
    if (score == 0.0f) score = 0.0f;
    const uint32_t bits = std::bit_cast<uint32_t>(score);
    const uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return ~ord;
}

std::vector<int32_t> host_exact_topk_row(const float* row_s, int vis, int top_k) {
    std::vector<int32_t> out(static_cast<size_t>(top_k), -1);
    if (vis <= top_k) {
        for (int i = 0; i < vis; ++i) {
            out[static_cast<size_t>(i)] = std::isfinite(row_s[i]) ? i : -1;
        }
        return out;
    }
    std::vector<int32_t> idx(static_cast<size_t>(vis));
    std::iota(idx.begin(), idx.end(), 0);
    auto cmp = [row_s](int32_t a, int32_t b) {
        const uint32_t ka = host_f32_to_desc_key(row_s[a]);
        const uint32_t kb = host_f32_to_desc_key(row_s[b]);
        if (ka != kb) return ka < kb;
        return a < b;
    };
    std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), cmp);
    std::sort(idx.begin(), idx.begin() + top_k);
    for (int i = 0; i < top_k; ++i) {
        const int32_t p = idx[static_cast<size_t>(i)];
        out[static_cast<size_t>(i)] = std::isfinite(row_s[p]) ? p : -1;
    }
    return out;
}

// Bit-exact CPU reference for indexer scores matching the GPU binary tree reduction.
Array host_indexer_score_exact_ref(
    const Array& q_idx_fp8,
    const Array& w_idx,
    const Array& idx_k_cache,
    const Array& pos_q,
    int max_vis) {
    #pragma clang fp reassociate(off) contract(off)
    Array q_f32 = dsa_unpack_ue8m0_ref(q_idx_fp8, kIndexerHeadDim);
    Array w_f32 = mx::contiguous(mx::astype(w_idx, mx::float32));
    Array k_c = mx::contiguous(idx_k_cache);
    Array pq_c = mx::contiguous(mx::astype(pos_q, mx::int32));
    mx::eval({q_f32, w_f32, k_c, pq_c});

    const int q_len = q_f32.shape(0);
    const int h_idx = q_f32.shape(1);
    const int cap = k_c.shape(0);
    const float* qp = q_f32.data<float>();
    const float* wp = w_f32.data<float>();
    const uint8_t* kp = k_c.data<uint8_t>();
    const int32_t* pqp = pq_c.data<int32_t>();

    const float score_scale = 1.0f / std::sqrt(static_cast<float>(kIndexerHeadDim * h_idx));
    std::vector<float> scores(
        static_cast<size_t>(q_len) * static_cast<size_t>(max_vis),
        -std::numeric_limits<float>::infinity());
    std::vector<float> k_row(kIndexerHeadDim);

    for (int q = 0; q < q_len; ++q) {
        const int vis = std::min({pqp[q] + 1, cap, max_vis});
        for (int s = 0; s < vis; ++s) {
            const uint8_t* ksrc = kp + static_cast<size_t>(s) * kIndexerKeyBytes;
            for (int g = 0; g < 4; ++g) {
                const uint8_t sc_u8 = ksrc[128 + g];
                for (int j = 0; j < 32; ++j) {
                    if (sc_u8 == 0xFFu) {
                        k_row[static_cast<size_t>(g * 32 + j)] = std::numeric_limits<float>::quiet_NaN();
                    } else {
                        const float v = vf::dsv41::quant::e4m3fn_to_f32(ksrc[g * 32 + j]);
                        k_row[static_cast<size_t>(g * 32 + j)] = (sc_u8 == 0u)
                            ? std::ldexp(v, -127)
                            : (v * std::bit_cast<float>(static_cast<uint32_t>(sc_u8) << 23));
                    }
                }
            }
            float total = 0.0f;
            for (int h = 0; h < h_idx; ++h) {
                const float* qh = qp + (static_cast<size_t>(q) * h_idx + h) * kIndexerHeadDim;
                float lanes[32];
                for (int lane = 0; lane < 32; ++lane) {
                    const int c = lane * 4;
                    const float p0 = qh[c + 0] * k_row[c + 0];
                    const float p1 = qh[c + 1] * k_row[c + 1];
                    const float p2 = qh[c + 2] * k_row[c + 2];
                    const float p3 = qh[c + 3] * k_row[c + 3];
                    lanes[lane] = ((p0 + p1) + p2) + p3;
                }
                for (int step = 1; step < 32; step <<= 1) {
                    for (int i = 0; i < 32; i += step * 2) {
                        lanes[i] = lanes[i] + lanes[i + step];
                    }
                }
                const float dot = lanes[0];
                const float relu = dot > 0.0f ? dot : 0.0f;
                total = total + wp[static_cast<size_t>(q) * h_idx + h] * relu;
            }
            scores[static_cast<size_t>(q) * static_cast<size_t>(max_vis) + static_cast<size_t>(s)] =
                total * score_scale;
        }
    }
    return Array(scores.data(), {q_len, max_vis}, mx::float32);
}

void require_strict_ascending_valid(const Array& sel_in, const std::vector<int32_t>& vis_host, const std::string& label) {
    Array sel = mx::contiguous(sel_in);
    mx::eval(sel);
    const int q_len = sel.shape(0);
    const int top_k = sel.shape(1);
    const int32_t* sp = sel.data<int32_t>();
    for (int r = 0; r < q_len; ++r) {
        const int rv = vis_host[static_cast<size_t>(r)];
        int32_t prev = -1;
        for (int i = 0; i < top_k; ++i) {
            const int32_t idx = sp[static_cast<size_t>(r) * top_k + static_cast<size_t>(i)];
            if (idx >= 0) {
                require(idx < rv, label + " index out of visible range");
                require(idx > prev, label + " indices not strictly ascending");
                prev = idx;
            }
        }
    }
}

void test_large_scale_zero_ulp_sweep() {
    std::mt19937 rng(5107);
    const int max_v = 200000;
    const std::vector<int> v_sweep = {
        1, 19, 32, 33, 2047, 2048, 2049, 8191, 8192, 8193, 32768, 65537, 200000
    };
    const std::vector<int> q_sweep = {1, 2, 4, 17, 64};

    // Build deterministic 200K packed key pool once.
    Array k_tile = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({1000, kIndexerHeadDim}, rng, 1.5f));
    Array k_pool_200k = mx::contiguous(mx::tile(k_tile, {max_v / 1000, 1}));
    mx::eval(k_pool_200k);

    for (int h_idx : {4, 8}) {
        Array q_all = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({64, h_idx, kIndexerHeadDim}, rng, 1.5f));
        Array w_all = make_f32({64, h_idx}, rng, 1.0f);
        mx::eval({q_all, w_all});

        for (int v : v_sweep) {
            for (int q_len : q_sweep) {
                const int pos0 = std::max(0, v - q_len);
                const int max_vis = pos0 + q_len;
                const int top_k_eff = std::min(max_vis, kDefaultTopK);
                if (max_vis > max_v) continue;

                Array q_sub = mx::slice(q_all, {0, 0, 0}, {q_len, h_idx, kIndexerKeyBytes});
                Array w_sub = mx::slice(w_all, {0, 0}, {q_len, h_idx});
                std::vector<int32_t> pos_h(static_cast<size_t>(q_len));
                std::vector<int32_t> vis_h(static_cast<size_t>(q_len));
                for (int r = 0; r < q_len; ++r) {
                    pos_h[static_cast<size_t>(r)] = pos0 + r;
                    vis_h[static_cast<size_t>(r)] = pos0 + r + 1;
                }
                Array pos_q(pos_h.data(), {q_len}, mx::int32);
                Array vis_lens(vis_h.data(), {q_len}, mx::int32);
                const std::string tag =
                    "sweep_h" + std::to_string(h_idx) + "_v" + std::to_string(v) + "_q" + std::to_string(q_len);

                // Compare single-row decode scorer vs qtile32 scorer on q_len >= 4.
                Array sc_single = vf_nemochonk_dsa_indexer_score_metal(
                    q_sub, w_sub, k_pool_200k, pos_q, max_vis, true);
                if (q_len >= 4) {
                    Array sc_qtile = vf_nemochonk_dsa_indexer_score_metal(
                        q_sub, w_sub, k_pool_200k, pos_q, max_vis, false);
                    require_exact_bytes(sc_single, sc_qtile, tag + "_score_single_vs_qtile32");
                }

                // Compare fused score_and_topk_tiled vs standalone score + topk.
                Array sel_fused = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
                    q_sub, w_sub, k_pool_200k, pos_q, vis_lens, pos0, kDefaultTopK, 64, false);
                Array sel_standalone = vf_nemochonk_dsa_indexer_topk_metal(sc_single, vis_lens, top_k_eff);
                require_exact_bytes(sel_fused, sel_standalone, tag + "_fused_vs_standalone");
                require_strict_ascending_valid(sel_fused, vis_h, tag);

                // Exact CPU oracle parity on q_len == 1 across all V (and q_len == 2 for V <= 8193).
                if (q_len == 1 || (q_len == 2 && v <= 8193)) {
                    Array sc_ref = host_indexer_score_exact_ref(q_sub, w_sub, k_pool_200k, pos_q, max_vis);
                    require_exact_bytes(sc_single, sc_ref, tag + "_score_gpu_vs_cpu_0ulp");
                    mx::eval({sc_ref, sel_fused});
                    const float* sr = sc_ref.data<float>();
                    const int32_t* sg = sel_fused.data<int32_t>();
                    for (int r = 0; r < q_len; ++r) {
                        auto exp_row = host_exact_topk_row(
                            sr + static_cast<size_t>(r) * static_cast<size_t>(max_vis),
                            vis_h[static_cast<size_t>(r)],
                            top_k_eff);
                        for (int i = 0; i < top_k_eff; ++i) {
                            require(sg[static_cast<size_t>(r) * top_k_eff + static_cast<size_t>(i)] ==
                                        exp_row[static_cast<size_t>(i)],
                                    tag + " topk CPU oracle mismatch at r=" + std::to_string(r) +
                                        " i=" + std::to_string(i));
                        }
                    }
                }
            }
        }
    }
    std::puts("PASS [large_scale_zero_ulp_sweep]: V in {1..200000}, q_len in {1,2,4,17,64}, H_idx in {4,8}, 0-ULP");
}

void test_adversarial_ties_overflow_and_nonfinite_200k() {
    std::mt19937 rng(5108);
    const int V = 200000;
    const int K = kDefaultTopK;

    auto verify_case = [&](const std::vector<float>& row_data, const std::string& name) {
        const auto expected = host_exact_topk_row(row_data.data(), V, K);

        // Test Path A (multi-TG segmented, q_len = 1) and Path B (single-TG, q_len = 6).
        for (int q_len : {1, 6}) {
            std::vector<float> buf(static_cast<size_t>(q_len) * static_cast<size_t>(V));
            for (int r = 0; r < q_len; ++r) {
                std::memcpy(buf.data() + static_cast<size_t>(r) * V,
                            row_data.data(),
                            static_cast<size_t>(V) * sizeof(float));
            }
            std::vector<int32_t> vl_h(static_cast<size_t>(q_len), V);
            Array scores(buf.data(), {q_len, V}, mx::float32);
            Array vis_lens(vl_h.data(), {q_len}, mx::int32);

            Array sel = vf_nemochonk_dsa_indexer_topk_metal(scores, vis_lens, K);
            mx::eval(sel);
            const int32_t* got = sel.data<int32_t>();
            for (int r = 0; r < q_len; ++r) {
                if (std::memcmp(got + static_cast<size_t>(r) * K,
                                expected.data(),
                                static_cast<size_t>(K) * sizeof(int32_t)) != 0) {
                    std::fprintf(stderr, "FAIL [%s] q_len=%d row=%d mismatch\n", name.c_str(), q_len, r);
                    std::exit(1);
                }
            }
        }
    };

    // Case 1: All +0.0f (singleton zero bin zero-overflow fast path, expects 0..2047).
    verify_case(std::vector<float>(V, 0.0f), "all_zero_200k");

    // Case 2: 199,500 zeros + 500 random positive values.
    {
        std::vector<float> v(V, 0.0f);
        std::uniform_int_distribution<int> pos_dist(0, V - 1);
        std::uniform_real_distribution<float> val_dist(0.01f, 100.0f);
        std::set<int> used;
        while (static_cast<int>(used.size()) < 500) {
            const int p = pos_dist(rng);
            if (used.insert(p).second) {
                v[static_cast<size_t>(p)] = val_dist(rng);
            }
        }
        verify_case(v, "sparse_500pos_199500zero_200k");
    }

    // Case 3: All equal non-zero 1.25f (forces non-singleton overflow == 1 fallback path).
    verify_case(std::vector<float>(V, 1.25f), "all_equal_nonzero_overflow_200k");

    // Case 4: All 200,000 values inside the same 15-bit cutoff bin with 17-bit mantissa variation and ties.
    {
        std::vector<float> v(V);
        const uint32_t base_bits = std::bit_cast<uint32_t>(1.5f) & ~0x1FFFFu;
        std::uniform_int_distribution<uint32_t> low_dist(0u, 0x1FFFFu);
        for (int i = 0; i < V; ++i) {
            const uint32_t low = (i % 7 == 0) ? 0x12345u : low_dist(rng);
            v[static_cast<size_t>(i)] = std::bit_cast<float>(base_bits | low);
        }
        verify_case(v, "same_15bit_bin_17bit_mantissa_200k");
    }

    // Case 5: Mixed -0.0f, +0.0f, +INF, -INF, NaN, and negative finite values.
    {
        std::vector<float> v(V, -std::numeric_limits<float>::infinity());
        for (int i = 0; i < V; ++i) {
            if (i % 40000 == 13) {
                v[static_cast<size_t>(i)] = std::numeric_limits<float>::infinity();
            } else if (i % 50000 == 29) {
                v[static_cast<size_t>(i)] = std::numeric_limits<float>::quiet_NaN();
            } else if (i % 5 == 0) {
                v[static_cast<size_t>(i)] = (i % 10 == 0) ? -0.0f : +0.0f;
            } else if (i % 5 == 1) {
                v[static_cast<size_t>(i)] = -0.5f - static_cast<float>(i % 1000) * 1e-4f;
            }
        }
        verify_case(v, "mixed_signed_zero_inf_nan_200k");
    }

    // Case 6: All 200,000 values inside one 25-bit negative finite bin (exercises bit-24 refinement).
    {
        std::vector<float> v(V);
        const uint32_t neg_base = 0xC0000000u;
        std::uniform_int_distribution<uint32_t> low_dist(0u, 0x1FFFFFFu);
        for (int i = 0; i < V; ++i) {
            v[static_cast<size_t>(i)] = std::bit_cast<float>(neg_base | low_dist(rng));
        }
        verify_case(v, "same_negative_25bit_bin_200k");
    }

    // Case 7: Large top_k > 2048 fallback check.
    {
        const int V_lk = 10000;
        const int K_lk = 2500;
        std::vector<float> row(V_lk);
        std::uniform_real_distribution<float> dist(-2.0f, 5.0f);
        for (int i = 0; i < V_lk; ++i) row[static_cast<size_t>(i)] = (i % 3 == 0) ? 0.0f : dist(rng);
        auto exp_lk = host_exact_topk_row(row.data(), V_lk, K_lk);
        Array scores(row.data(), {1, V_lk}, mx::float32);
        const int32_t vl_v = V_lk;
        Array vis_lens(&vl_v, {1}, mx::int32);
        Array sel = vf_nemochonk_dsa_indexer_topk_metal(scores, vis_lens, K_lk);
        mx::eval(sel);
        require(std::memcmp(sel.data<int32_t>(), exp_lk.data(), static_cast<size_t>(K_lk) * sizeof(int32_t)) == 0,
                "top_k > 2048 fallback mismatch");
    }

    std::puts("PASS [adversarial_ties_overflow_and_nonfinite_200k]: 6 x 200K adversarial cases (Path A + Path B) + top_k>2048");
}

void test_large_nan_poisoned_tail_sweep() {
    std::mt19937 rng(5109);
    const std::vector<int> v_sweep = {8191, 8192, 8193, 65535, 65537, 200000};
    const int max_v = 200000;

    Array k_tile = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({1000, kIndexerHeadDim}, rng, 1.5f));
    Array k_valid_all = mx::contiguous(mx::tile(k_tile, {max_v / 1000, 1}));
    mx::eval(k_valid_all);

    for (int v : v_sweep) {
        const int capacity = v + 128;
        Array ik_pool = make_poisoned_pool(
            mx::slice(k_valid_all, {0, 0}, {v, kIndexerKeyBytes}), capacity, kIndexerHeadDim);

        for (int h_idx : {4, 8}) {
            for (int q_len : {1, 4, 33}) {
                const int pos0 = v - q_len;
                Array q_fp8 = vf_nemochonk_dsa_pack_128_ue8m0(
                    make_bf16({q_len, h_idx, kIndexerHeadDim}, rng, 1.5f));
                Array w_idx = make_f32({q_len, h_idx}, rng, 1.0f);
                std::vector<int32_t> pos_h(static_cast<size_t>(q_len));
                std::vector<int32_t> vis_h(static_cast<size_t>(q_len));
                for (int r = 0; r < q_len; ++r) {
                    pos_h[static_cast<size_t>(r)] = pos0 + r;
                    vis_h[static_cast<size_t>(r)] = pos0 + r + 1;
                }
                Array pos_q(pos_h.data(), {q_len}, mx::int32);
                Array vis_lens(vis_h.data(), {q_len}, mx::int32);

                const std::string tag =
                    "poison_v" + std::to_string(v) + "_h" + std::to_string(h_idx) + "_q" + std::to_string(q_len);
                Array sc_single = vf_nemochonk_dsa_indexer_score_metal(
                    q_fp8, w_idx, ik_pool, pos_q, v, true);
                if (q_len >= 4) {
                    Array sc_qtile = vf_nemochonk_dsa_indexer_score_metal(
                        q_fp8, w_idx, ik_pool, pos_q, v, false);
                    require_exact_bytes(sc_single, sc_qtile, tag + "_qtile_vs_single");
                }

                // Verify zero NaN leakage in valid scores and -INF in causal masked tail.
                Array has_nan = mx::any(mx::isnan(sc_single));
                mx::eval(has_nan);
                require(!has_nan.item<bool>(), tag + " NaN leaked from poisoned capacity tail");

                Array sel_fused = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
                    q_fp8, w_idx, ik_pool, pos_q, vis_lens, pos0, kDefaultTopK, 64, false);
                Array sel_sep = vf_nemochonk_dsa_indexer_topk_metal(sc_single, vis_lens, kDefaultTopK);
                require_exact_bytes(sel_fused, sel_sep, tag + "_fused_vs_sep");
                require_strict_ascending_valid(sel_fused, vis_h, tag);
            }
        }
    }
    std::puts("PASS [large_nan_poisoned_tail_sweep]: V in {8191..200000}, cap=V+128 0x7F/0xFF, H_idx in {4,8}, 0 NaN, 0-ULP");
}

void test_prefill_nax_indexer_parity_and_nan_poison() {
    if (mx::default_device() != mx::Device::gpu || !mx::metal::is_nax_available()) {
        std::puts("SKIP [prefill_nax_indexer_and_mqa_parity_and_nan_poison]: NAX GPU unavailable");
        return;
    }

    std::mt19937 rng(5110);

    // 1. NAX Indexer + exact cutoff-band Top-K 0-ULP parity, NaN tail poison, and env toggle.
    const std::vector<std::pair<int, int>> shapes = {
        {16, 19}, {16, 64}, {33, 512}, {64, 2048}, {64, 4096}, {130, 8192}, {64, 16384}
    };
    for (int h_idx : {4, 8}) {
        for (const auto& [q_len, max_vis] : shapes) {
            const int pos0 = max_vis - q_len;
            const int capacity = max_vis + 128;
            const int top_k_eff = std::min(max_vis, kDefaultTopK);

            Array k_valid = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({max_vis, kIndexerHeadDim}, rng, 1.5f));
            Array ik_pool = make_poisoned_pool(k_valid, capacity, kIndexerHeadDim);
            Array q_fp8 = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({q_len, h_idx, kIndexerHeadDim}, rng, 1.5f));
            Array w_idx = make_f32({q_len, h_idx}, rng, 1.0f);

            std::vector<int32_t> pos_h(static_cast<size_t>(q_len));
            std::vector<int32_t> vis_h(static_cast<size_t>(q_len));
            for (int r = 0; r < q_len; ++r) {
                pos_h[static_cast<size_t>(r)] = pos0 + r;
                vis_h[static_cast<size_t>(r)] = pos0 + r + 1;
            }
            Array pos_q(pos_h.data(), {q_len}, mx::int32);
            Array vis_lens(vis_h.data(), {q_len}, mx::int32);

            const std::string tag =
                "nax_idx_h" + std::to_string(h_idx) + "_q" + std::to_string(q_len) + "_v" + std::to_string(max_vis);

            // Check single-tile key16 parity directly when q_len <= 64 and max_vis <= 4096.
            if (q_len <= 64 && max_vis <= 4096) {
                Array q_bf16 = vf_nemochonk_dsa_unpack_q_bf16(q_fp8);
                auto [sc_nax, gh_nax, ks_nax] = vf_nemochonk_dsa_indexer_score_and_hist_nax_metal(
                    q_bf16, w_idx, ik_pool, pos_q, vis_lens, max_vis);
                Array sc_ref = vf_nemochonk_dsa_indexer_score_metal(
                    q_fp8, w_idx, ik_pool, pos_q, max_vis, false);
                require(sc_nax.dtype() == mx::uint16, tag + " NAX scores must be uint16 key16");
                mx::eval({sc_nax, gh_nax, ks_nax, sc_ref});
                const uint16_t* sn = sc_nax.data<uint16_t>();
                const float* sr = sc_ref.data<float>();
                const uint32_t* ghp = gh_nax.data<uint32_t>();
                for (int r = 0; r < q_len; ++r) {
                    const int vis = vis_h[static_cast<size_t>(r)];
                    uint32_t hsum = 0u;
                    for (int b = 0; b < 2048; ++b) {
                        hsum += ghp[static_cast<size_t>(r) * 2048u + static_cast<size_t>(b)];
                    }
                    require(static_cast<int>(hsum) == vis,
                            tag + " global_hist sum mismatch row=" + std::to_string(r));
                    for (int s = 0; s < vis; ++s) {
                        const uint16_t k16 = sn[static_cast<size_t>(r) * static_cast<size_t>(max_vis) + static_cast<size_t>(s)];
                        const float vr = sr[static_cast<size_t>(r) * static_cast<size_t>(max_vis) + static_cast<size_t>(s)];
                        require(k16 >= 0x0080u && k16 <= 0xFF7Fu, tag + " NAX key16 non-finite");
                        const uint32_t rk = host_f32_to_desc_key(vr);
                        const uint16_t rk16 = static_cast<uint16_t>(rk >> 16);
                        const int diff16 = std::abs(static_cast<int>(k16) - static_cast<int>(rk16));
                        require(diff16 <= 1, tag + " NAX key16 drifted by more than 1 bucket");
                    }
                }
                Array sel_gh_exact = vf_nemochonk_dsa_topk_from_global_hist_exact_metal(
                    sc_nax, vis_lens, gh_nax, q_fp8, w_idx, ik_pool, pos_q, ks_nax, top_k_eff);
                Array sel_ref_tk = vf_nemochonk_dsa_indexer_topk_metal(sc_ref, vis_lens, top_k_eff);
                require_exact_bytes(sel_gh_exact, sel_ref_tk, tag + "_global_hist_exact_0ulp");
            }

            Array sel_nax = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
                q_fp8, w_idx, ik_pool, pos_q, vis_lens, pos0, kDefaultTopK, 64, false, true);
            Array sel_exact = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
                q_fp8, w_idx, ik_pool, pos_q, vis_lens, pos0, kDefaultTopK, 64, false, false);
            require_strict_ascending_valid(sel_nax, vis_h, tag + "_nax");
            require_exact_bytes(sel_nax, sel_exact, tag + "_0ulp");

            // Verify env override VESPERFORGE_NEMOCHONK_DSA_PREFILL_NAX=0 forces exact 0-ULP match.
            setenv("VESPERFORGE_NEMOCHONK_DSA_PREFILL_NAX", "0", 1);
            Array sel_off = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
                q_fp8, w_idx, ik_pool, pos_q, vis_lens, pos0, kDefaultTopK, 64, false, true);
            unsetenv("VESPERFORGE_NEMOCHONK_DSA_PREFILL_NAX");
            require_exact_bytes(sel_off, sel_exact, tag + "_env_off_0ulp");
        }
    }

    // 1b. Five adversarial 0-ULP indexer NAX suites covering edge cases and fallback branches.
    {
        auto check_adv_0ulp = [&](
            const Array& q_fp8, const Array& w_idx, const Array& k_pool,
            int pos0, const std::string& label) {
            const int q_len = q_fp8.shape(0);
            std::vector<int32_t> pos_h(static_cast<size_t>(q_len));
            std::vector<int32_t> vis_h(static_cast<size_t>(q_len));
            for (int r = 0; r < q_len; ++r) {
                pos_h[static_cast<size_t>(r)] = pos0 + r;
                vis_h[static_cast<size_t>(r)] = pos0 + r + 1;
            }
            Array pos_q(pos_h.data(), {q_len}, mx::int32);
            Array vis_lens(vis_h.data(), {q_len}, mx::int32);
            Array sel_nax = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
                q_fp8, w_idx, k_pool, pos_q, vis_lens, pos0, kDefaultTopK, 64, false, true);
            Array sel_exact = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
                q_fp8, w_idx, k_pool, pos_q, vis_lens, pos0, kDefaultTopK, 64, false, false);
            require_exact_bytes(sel_nax, sel_exact, "adv_" + label);
        };

        auto make_raw_packed = [&](int rows, uint8_t sc_lo, uint8_t sc_hi) {
            std::vector<uint8_t> buf(static_cast<size_t>(rows) * kIndexerKeyBytes);
            std::uniform_int_distribution<int> byte_dist(0, 255);
            std::uniform_int_distribution<int> sc_dist(sc_lo, sc_hi);
            for (int r = 0; r < rows; ++r) {
                uint8_t* p = buf.data() + static_cast<size_t>(r) * kIndexerKeyBytes;
                for (int c = 0; c < kIndexerHeadDim; ++c) {
                    uint8_t b = static_cast<uint8_t>(byte_dist(rng));
                    if ((b & 0x7Fu) == 0x7Fu) b &= 0xFEu;
                    p[c] = b;
                }
                for (int g = 0; g < kIndexerScaleBytes; ++g) {
                    p[kIndexerHeadDim + g] = static_cast<uint8_t>(sc_dist(rng));
                }
            }
            return buf;
        };

        for (int h_idx : {4, 8}) {
            const std::string htag = "h" + std::to_string(h_idx);

            // Case 1: Full-entropy FP8 keys and queries with mixed-sign w_idx.
            {
                const int q_len = 32;
                const int max_vis = 4096;
                auto kb = make_raw_packed(max_vis, 118, 134);
                auto qb = make_raw_packed(q_len * h_idx, 118, 134);
                Array k_arr(kb.data(), {max_vis, kIndexerKeyBytes}, mx::uint8);
                Array q_arr(qb.data(), {q_len, h_idx, kIndexerKeyBytes}, mx::uint8);
                Array w_arr = make_f32({q_len, h_idx}, rng, 3.0f);
                check_adv_0ulp(q_arr, w_arr, k_arr, max_vis - q_len, "full_entropy_mixed_w_" + htag);
            }

            // Case 2: Heavy ReLU(0) zero-crossing cancellation.
            {
                const int q_len = 16;
                const int max_vis = 4096;
                std::vector<float> k_f32(static_cast<size_t>(max_vis) * kIndexerHeadDim);
                std::uniform_real_distribution<float> base_d(-2.0f, 2.0f);
                std::uniform_real_distribution<float> eps_d(-0.02f, 0.02f);
                for (int r = 0; r < max_vis; ++r) {
                    for (int d = 0; d < 64; ++d) {
                        const float v = base_d(rng);
                        k_f32[static_cast<size_t>(r) * kIndexerHeadDim + d] = v;
                        k_f32[static_cast<size_t>(r) * kIndexerHeadDim + 64 + d] = -v + eps_d(rng);
                    }
                }
                std::vector<float> q_f32(static_cast<size_t>(q_len) * h_idx * kIndexerHeadDim);
                for (int r = 0; r < q_len * h_idx; ++r) {
                    for (int d = 0; d < 64; ++d) {
                        const float v = base_d(rng);
                        q_f32[static_cast<size_t>(r) * kIndexerHeadDim + d] = v;
                        q_f32[static_cast<size_t>(r) * kIndexerHeadDim + 64 + d] = v;
                    }
                }
                Array k_fp8 = vf_nemochonk_dsa_pack_128_ue8m0(
                    mx::astype(Array(k_f32.data(), {max_vis, kIndexerHeadDim}, mx::float32), mx::bfloat16));
                Array q_fp8 = vf_nemochonk_dsa_pack_128_ue8m0(
                    mx::astype(Array(q_f32.data(), {q_len, h_idx, kIndexerHeadDim}, mx::float32), mx::bfloat16));
                Array w_arr = make_f32({q_len, h_idx}, rng, 2.0f);
                check_adv_0ulp(q_fp8, w_arr, k_fp8, max_vis - q_len, "relu0_cancel_" + htag);
            }

            // Case 3: Dense ties >3000 forcing n_band > 2048 fallback.
            {
                const int q_len = 16;
                const int max_vis = 4096;
                auto kb = make_raw_packed(max_vis, 124, 128);
                for (int r = 500; r < 3700; ++r) {
                    std::memcpy(
                        kb.data() + static_cast<size_t>(r) * kIndexerKeyBytes,
                        kb.data() + static_cast<size_t>(500) * kIndexerKeyBytes,
                        kIndexerKeyBytes);
                }
                auto qb = make_raw_packed(q_len * h_idx, 124, 128);
                Array k_arr(kb.data(), {max_vis, kIndexerKeyBytes}, mx::uint8);
                Array q_arr(qb.data(), {q_len, h_idx, kIndexerKeyBytes}, mx::uint8);
                Array w_arr = make_f32({q_len, h_idx}, rng, 1.0f);
                check_adv_0ulp(q_arr, w_arr, k_arr, max_vis - q_len, "dense_ties_gt3000_" + htag);
            }

            // Case 4: Single-bucket overflow and extreme K_max scale spike.
            {
                const int q_len = 16;
                const int max_vis = 4096;
                auto kb = make_raw_packed(max_vis, 124, 126);
                for (int g = 0; g < kIndexerScaleBytes; ++g) {
                    kb[static_cast<size_t>(17) * kIndexerKeyBytes + kIndexerHeadDim + g] = 230u;
                    kb[static_cast<size_t>(18) * kIndexerKeyBytes + kIndexerHeadDim + g] = 254u;
                }
                auto qb = make_raw_packed(q_len * h_idx, 124, 126);
                Array k_arr(kb.data(), {max_vis, kIndexerKeyBytes}, mx::uint8);
                Array q_arr(qb.data(), {q_len, h_idx, kIndexerKeyBytes}, mx::uint8);
                Array w_arr = make_f32({q_len, h_idx}, rng, 1.0f);
                check_adv_0ulp(q_arr, w_arr, k_arr, max_vis - q_len, "extreme_kmax_overflow_" + htag);
            }

            // Case 5: NaN and sc_u8=0 subnormal poisoning at vis <= 2048 and vis = 4096.
            for (int max_vis : {1024, 4096}) {
                const int q_len = 16;
                auto kb = make_raw_packed(max_vis, 124, 128);
                auto qb = make_raw_packed(q_len * h_idx, 124, 128);
                // Inject sc_u8=0 subnormals and sc_u8=0xFF NaN into keys and queries.
                for (int g = 0; g < kIndexerScaleBytes; ++g) {
                    kb[static_cast<size_t>(3) * kIndexerKeyBytes + kIndexerHeadDim + g] = 0u;
                    kb[static_cast<size_t>(11) * kIndexerKeyBytes + kIndexerHeadDim + g] = 0xFFu;
                    qb[static_cast<size_t>(0) * kIndexerKeyBytes + kIndexerHeadDim + g] = 0u;
                }
                Array k_arr(kb.data(), {max_vis, kIndexerKeyBytes}, mx::uint8);
                Array q_arr(qb.data(), {q_len, h_idx, kIndexerKeyBytes}, mx::uint8);
                std::vector<float> wh(static_cast<size_t>(q_len) * h_idx, 0.5f);
                wh[0] = std::numeric_limits<float>::quiet_NaN();
                wh[h_idx] = -0.75f;
                Array w_arr(wh.data(), {q_len, h_idx}, mx::float32);
                check_adv_0ulp(
                    q_arr, w_arr, k_arr, max_vis - q_len,
                    "nan_subnormal_v" + std::to_string(max_vis) + "_" + htag);
            }

            // Case 6: Small normal BF16 key scales (sc_u8 in [45, 62]) with normal and large q scales.
            {
                const int q_len = 16;
                const int max_vis = 4096;
                auto kb = make_raw_packed(max_vis, 45, 62);
                Array k_arr(kb.data(), {max_vis, kIndexerKeyBytes}, mx::uint8);
                auto qb_norm = make_raw_packed(q_len * h_idx, 127, 127);
                Array q_norm(qb_norm.data(), {q_len, h_idx, kIndexerKeyBytes}, mx::uint8);
                Array w_norm = make_f32({q_len, h_idx}, rng, 1.0f);
                check_adv_0ulp(q_norm, w_norm, k_arr, max_vis - q_len, "small_norm_k_normal_q_" + htag);

                auto qb_big = make_raw_packed(q_len * h_idx, 185, 185);
                Array q_big(qb_big.data(), {q_len, h_idx, kIndexerKeyBytes}, mx::uint8);
                std::vector<float> wh_big(static_cast<size_t>(q_len) * h_idx, 2048.0f);
                Array w_big(wh_big.data(), {q_len, h_idx}, mx::float32);
                check_adv_0ulp(q_big, w_big, k_arr, max_vis - q_len, "small_norm_k_large_q_" + htag);
            }

            // Case 7: Near-overflow unscaled score (q_w_norm * K_max > FLT_MAX, +Inf -> -1 0-ULP).
            {
                const int q_len = 16;
                const int max_vis = 4096;
                auto kb = make_raw_packed(max_vis, 185, 185);
                auto qb = make_raw_packed(q_len * h_idx, 185, 185);
                Array k_arr(kb.data(), {max_vis, kIndexerKeyBytes}, mx::uint8);
                Array q_arr(qb.data(), {q_len, h_idx, kIndexerKeyBytes}, mx::uint8);
                std::vector<float> wh(static_cast<size_t>(q_len) * h_idx, 32768.0f);
                Array w_arr(wh.data(), {q_len, h_idx}, mx::float32);
                check_adv_0ulp(q_arr, w_arr, k_arr, max_vis - q_len, "near_overflow_inf_" + htag);
            }

            // Case 8: All non-positive weights (w_idx <= 0.0f) exercising early-exit zero collection.
            {
                const int q_len = 16;
                const int max_vis = 4096;
                auto kb = make_raw_packed(max_vis, 120, 122);
                auto qb = make_raw_packed(q_len * h_idx, 120, 122);
                Array k_arr(kb.data(), {max_vis, kIndexerKeyBytes}, mx::uint8);
                Array q_arr(qb.data(), {q_len, h_idx, kIndexerKeyBytes}, mx::uint8);
                std::uniform_real_distribution<float> neg_d(-2.0f, 0.0f);
                std::vector<float> wh(static_cast<size_t>(q_len) * h_idx);
                for (float& v : wh) v = neg_d(rng);
                wh[0] = 0.0f;
                Array w_arr(wh.data(), {q_len, h_idx}, mx::float32);
                check_adv_0ulp(q_arr, w_arr, k_arr, max_vis - q_len, "all_nonpos_w_" + htag);
            }

            // Case 9: Dense key16 high-16-bit collisions near the cutoff differing only in low 16 bits.
            {
                const int q_len = 32;
                const int max_vis = 6144;
                std::vector<float> k_f32(static_cast<size_t>(max_vis) * kIndexerHeadDim, 0.0f);
                for (int r = 0; r < max_vis; ++r) {
                    float* dst = k_f32.data() + static_cast<size_t>(r) * kIndexerHeadDim;
                    for (int d = 0; d < 32; ++d) dst[d] = 1.0f;
                    // Group 3 holds small perturbations so scores share the same top 16 bits.
                    const float eps = (r < 1800) ? 0.5f : ((r < 4200) ? (static_cast<float>(r - 1800) * 1e-6f) : -0.5f);
                    for (int d = 96; d < 128; ++d) dst[d] = eps;
                }
                std::vector<float> q_f32(static_cast<size_t>(q_len) * h_idx * kIndexerHeadDim, 0.0f);
                for (int r = 0; r < q_len * h_idx; ++r) {
                    float* dst = q_f32.data() + static_cast<size_t>(r) * kIndexerHeadDim;
                    for (int d = 0; d < 32; ++d) dst[d] = 1.0f;
                    for (int d = 96; d < 128; ++d) dst[d] = 1.0f;
                }
                Array k_fp8 = vf_nemochonk_dsa_pack_128_ue8m0(
                    Array(k_f32.data(), {max_vis, kIndexerHeadDim}, mx::float32));
                Array q_fp8 = vf_nemochonk_dsa_pack_128_ue8m0(
                    Array(q_f32.data(), {q_len, h_idx, kIndexerHeadDim}, mx::float32));
                Array w_arr = mx::ones({q_len, h_idx}, mx::float32);
                check_adv_0ulp(q_fp8, w_arr, k_fp8, max_vis - q_len, "key16_shared_hi16_lo16_diff_" + htag);
            }

            // Case 10: u16_lo == 0 and u16_hi == 0xFFFF boundary saturation with extreme weights and NaNs.
            {
                const int q_len = 16;
                const int max_vis = 4096;
                auto kb = make_raw_packed(max_vis, 120, 122);
                auto qb = make_raw_packed(q_len * h_idx, 120, 122);
                Array k_arr(kb.data(), {max_vis, kIndexerKeyBytes}, mx::uint8);
                Array q_arr(qb.data(), {q_len, h_idx, kIndexerKeyBytes}, mx::uint8);
                std::vector<float> wh(static_cast<size_t>(q_len) * h_idx, 1.0f);
                for (int h = 0; h < h_idx; ++h) {
                    wh[0 * h_idx + h] = 1e35f;
                    wh[1 * h_idx + h] = -1e35f;
                    wh[2 * h_idx + h] = 0.0f;
                }
                Array w_arr(wh.data(), {q_len, h_idx}, mx::float32);
                check_adv_0ulp(q_arr, w_arr, k_arr, max_vis - q_len, "key16_u16_0_and_ffff_extremes_" + htag);
            }
        }

        // Case 11: Non-multiple of 64 and 128 query lengths covering NAX and tail tiles.
        for (int q_len : {17, 65, 127, 129, 143, 144, 257}) {
            const int h_idx = 4;
            const int max_vis = 3072 + q_len;
            const int pos0 = max_vis - q_len;
            auto kb = make_raw_packed(max_vis, 120, 122);
            auto qb = make_raw_packed(q_len * h_idx, 120, 122);
            Array k_arr(kb.data(), {max_vis, kIndexerKeyBytes}, mx::uint8);
            Array q_arr(qb.data(), {q_len, h_idx, kIndexerKeyBytes}, mx::uint8);
            Array w_arr = make_f32({q_len, h_idx}, rng, 1.5f);
            std::vector<int32_t> pos_h(static_cast<size_t>(q_len));
            std::vector<int32_t> vis_h(static_cast<size_t>(q_len));
            for (int r = 0; r < q_len; ++r) {
                pos_h[static_cast<size_t>(r)] = pos0 + r;
                vis_h[static_cast<size_t>(r)] = pos0 + r + 1;
            }
            Array pos_q(pos_h.data(), {q_len}, mx::int32);
            Array vis_lens(vis_h.data(), {q_len}, mx::int32);
            Array sel_nax = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
                q_arr, w_arr, k_arr, pos_q, vis_lens, pos0, kDefaultTopK,
                vf::nemochonk::kPrefillIndexerQueryTile, false, true);
            Array sel_exact = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
                q_arr, w_arr, k_arr, pos_q, vis_lens, pos0, kDefaultTopK,
                vf::nemochonk::kPrefillIndexerQueryTile, false, false);
            require_exact_bytes(sel_nax, sel_exact, "adv_tail_q" + std::to_string(q_len));
        }

        // Case 12: Direct top_k > kDefaultTopK guard on exact global-hist kernel with uint16 key16 scores.
        {
            const int q_len = 16;
            const int h_idx = 4;
            const int max_vis = 3000;
            const int pos0 = max_vis - q_len;
            auto kb = make_raw_packed(max_vis, 120, 122);
            auto qb = make_raw_packed(q_len * h_idx, 120, 122);
            Array k_arr(kb.data(), {max_vis, kIndexerKeyBytes}, mx::uint8);
            Array q_arr(qb.data(), {q_len, h_idx, kIndexerKeyBytes}, mx::uint8);
            Array w_arr = make_f32({q_len, h_idx}, rng, 1.0f);
            std::vector<int32_t> pos_h(static_cast<size_t>(q_len));
            std::vector<int32_t> vis_h(static_cast<size_t>(q_len));
            for (int r = 0; r < q_len; ++r) {
                pos_h[static_cast<size_t>(r)] = pos0 + r;
                vis_h[static_cast<size_t>(r)] = pos0 + r + 1;
            }
            Array pos_q(pos_h.data(), {q_len}, mx::int32);
            Array vis_lens(vis_h.data(), {q_len}, mx::int32);
            Array q_bf16 = vf_nemochonk_dsa_unpack_q_bf16(q_arr);
            auto [sc_k16, gh, ks] = vf_nemochonk_dsa_indexer_score_and_hist_nax_metal(
                q_bf16, w_arr, k_arr, pos_q, vis_lens, max_vis);
            Array got = vf_nemochonk_dsa_topk_from_global_hist_exact_metal(
                sc_k16, vis_lens, gh, q_arr, w_arr, k_arr, pos_q, ks, 2500);
            Array sc_ref = vf_nemochonk_dsa_indexer_score_metal(q_arr, w_arr, k_arr, pos_q, max_vis, false);
            Array ref = vf_nemochonk_dsa_indexer_topk_metal(sc_ref, vis_lens, 2500);
            require_exact_bytes(got, ref, "adv_key16_topk_gt_2048_exact");
        }
    }

    // 2. Exact Sparse MQA parity, NaN tail poison, and OOB index immunity.
    for (int h_q : {16, 32}) {
        for (int q_len : {4, 17, 64}) {
            const int vis = 256;
            const int capacity = vis + 128;
            const int k_sel = 64;
            auto [k_valid, v_valid] = vf_nemochonk_dsa_write_kv_ue8m0(
                make_bf16({vis, kHeadDim}, rng, 1.5f),
                make_bf16({vis, kHeadDim}, rng, 1.5f));
            Array k_pool = make_poisoned_pool(k_valid, capacity, kHeadDim);
            Array v_pool = make_poisoned_pool(v_valid, capacity, kHeadDim);
            Array q = make_bf16({q_len, h_q, kHeadDim}, rng, 1.2f);

            std::vector<int32_t> vis_h(static_cast<size_t>(q_len), vis);
            std::vector<int32_t> sel_h(static_cast<size_t>(q_len) * static_cast<size_t>(k_sel), -1);
            std::uniform_int_distribution<int32_t> idx_dist(0, vis - 1);
            for (int r = 0; r < q_len; ++r) {
                const int valid_slots = (r == 0) ? 19 : (r == 1 ? 0 : k_sel - 5);
                for (int i = 0; i < valid_slots; ++i) {
                    sel_h[static_cast<size_t>(r) * static_cast<size_t>(k_sel) + static_cast<size_t>(i)] = idx_dist(rng);
                }
                // Inject OOB index pointing into NaN-poisoned capacity tail in unused slot.
                if (valid_slots < k_sel) {
                    sel_h[static_cast<size_t>(r) * static_cast<size_t>(k_sel) + static_cast<size_t>(valid_slots)] = vis + 17;
                }
            }
            Array vis_lens(vis_h.data(), {q_len}, mx::int32);
            Array sel(sel_h.data(), {q_len, k_sel}, mx::int32);

            DsaAttnConfig acfg_exact;
            acfg_exact.num_heads = h_q;
            acfg_exact.split_k = 1;

            Array out_exact = vf_nemochonk_dsa_sparse_mqa_metal(q, k_pool, v_pool, sel, vis_lens, acfg_exact);
            Array ref_gpu = dsa_sparse_mqa_gpu_ref(q, k_pool, v_pool, sel, vis_lens, acfg_exact);

            const std::string tag = "mqa_h" + std::to_string(h_q) + "_q" + std::to_string(q_len);
            require_exact_bf16(out_exact, ref_gpu, tag + "_exact_clut4_0ulp");
        }

        // Full-width k_sel=2048 and non-multiple-of-16 k_sel with empty middle tiles and vis=0 row.
        for (int k_sel : {37, kDefaultTopK}) {
            const int q_len = 8;
            const int vis = 300;
            const int capacity = vis + 128;
            auto [k_valid, v_valid] = vf_nemochonk_dsa_write_kv_ue8m0(
                make_bf16({vis, kHeadDim}, rng, 1.5f),
                make_bf16({vis, kHeadDim}, rng, 1.5f));
            Array k_pool = make_poisoned_pool(k_valid, capacity, kHeadDim);
            Array v_pool = make_poisoned_pool(v_valid, capacity, kHeadDim);
            Array q = make_bf16({q_len, h_q, kHeadDim}, rng, 1.2f);

            std::vector<int32_t> vis_h(static_cast<size_t>(q_len), vis);
            vis_h[0] = 0;
            std::vector<int32_t> sel_h(static_cast<size_t>(q_len) * static_cast<size_t>(k_sel), -1);
            std::uniform_int_distribution<int32_t> idx_dist(0, vis - 1);
            for (int r = 0; r < q_len; ++r) {
                for (int i = 0; i < k_sel; ++i) {
                    if (r == 1 && i >= 16 && i < 32) {
                        sel_h[static_cast<size_t>(r) * static_cast<size_t>(k_sel) + static_cast<size_t>(i)] =
                            (i == 20) ? (vis + 9) : -1;
                        continue;
                    }
                    sel_h[static_cast<size_t>(r) * static_cast<size_t>(k_sel) + static_cast<size_t>(i)] = idx_dist(rng);
                }
            }
            Array vis_lens(vis_h.data(), {q_len}, mx::int32);
            Array sel(sel_h.data(), {q_len, k_sel}, mx::int32);

            DsaAttnConfig acfg_full;
            acfg_full.num_heads = h_q;
            acfg_full.split_k = 1;

            Array out_full = vf_nemochonk_dsa_sparse_mqa_metal(q, k_pool, v_pool, sel, vis_lens, acfg_full);
            Array ref_full = dsa_sparse_mqa_gpu_ref(q, k_pool, v_pool, sel, vis_lens, acfg_full);
            require(all_finite(out_full), "mqa_single full-width output must be finite");
            const std::string tag = "mqa_full_h" + std::to_string(h_q) + "_k" + std::to_string(k_sel);
            require_exact_bf16(out_full, ref_full, tag + "_0ulp");
        }
    }

    // 3. Verify real Device::cpu fallback on both public APIs at 0-ULP.
    {
        const int q_len = 16;
        const int vis = 48;
        const int pos0 = vis - q_len;
        const int h_idx = 4;
        const int h_q = 16;
        const int k_sel = 24;
        Array q_idx_fp8 = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({q_len, h_idx, kIndexerHeadDim}, rng, 1.2f));
        Array k_idx_fp8 = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({vis, kIndexerHeadDim}, rng, 1.2f));
        Array w_idx = make_f32({q_len, h_idx}, rng, 1.0f);
        auto [k_kv, v_kv] = vf_nemochonk_dsa_write_kv_ue8m0(
            make_bf16({vis, kHeadDim}, rng, 1.2f),
            make_bf16({vis, kHeadDim}, rng, 1.2f));
        Array q_mqa = make_bf16({q_len, h_q, kHeadDim}, rng, 1.0f);
        std::vector<int32_t> pos_h(q_len), vis_h(q_len);
        for (int r = 0; r < q_len; ++r) {
            pos_h[static_cast<size_t>(r)] = pos0 + r;
            vis_h[static_cast<size_t>(r)] = pos0 + r + 1;
        }
        Array pos_q(pos_h.data(), {q_len}, mx::int32);
        Array vis_lens(vis_h.data(), {q_len}, mx::int32);

        Array sel_gpu = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
            q_idx_fp8, w_idx, k_idx_fp8, pos_q, vis_lens, pos0, k_sel, 64, false, false);
        DsaAttnConfig acfg_cpu;
        acfg_cpu.num_heads = h_q;
        acfg_cpu.split_k = 1;
        Array mqa_ref = dsa_sparse_mqa_ref(q_mqa, k_kv, v_kv, sel_gpu, vis_lens, acfg_cpu);
        mx::eval({q_idx_fp8, k_idx_fp8, w_idx, k_kv, v_kv, q_mqa, pos_q, vis_lens, sel_gpu, mqa_ref});

        mx::set_default_device(mx::Device::cpu);
        try {
            Array sel_cpu = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
                q_idx_fp8, w_idx, k_idx_fp8, pos_q, vis_lens, pos0, k_sel, 64, false, true);
            Array mqa_cpu = vf_nemochonk_dsa_sparse_mqa_metal(
                q_mqa, k_kv, v_kv, sel_cpu, vis_lens, acfg_cpu);
            require_exact_bytes(sel_cpu, sel_gpu, "cpu_api_indexer_topk_0ulp");
            require_exact_bf16(mqa_cpu, mqa_ref, "cpu_api_sparse_mqa_0ulp");
        } catch (...) {
            mx::set_default_device(mx::Device::gpu);
            throw;
        }
        mx::set_default_device(mx::Device::gpu);
    }

    mx::synchronize();
    mx::clear_cache();
    std::puts("PASS [prefill_nax_indexer_parity_and_nan_poison]: H_idx in {4,8}, H_q in {16,32}, NaN tail, 3-branch TopK 0-ULP, env toggle, CPU API 0-ULP");
}

int run_bench_prefill() {
    std::mt19937 rng(7835);
    constexpr int layers = 8;
    constexpr int K = kDefaultTopK;

    auto median_ms = [](std::vector<double> xs) {
        std::sort(xs.begin(), xs.end());
        const size_t n = xs.size();
        return (n % 2 == 1) ? xs[n / 2] : 0.5 * (xs[n / 2 - 1] + xs[n / 2]);
    };

    auto make_full_entropy_packed = [&](int rows, int cols_bytes) {
        std::vector<uint8_t> buf(static_cast<size_t>(rows) * static_cast<size_t>(cols_bytes));
        std::uniform_int_distribution<uint32_t> u8_dist(0u, 255u);
        const int dim = (cols_bytes == kIndexerKeyBytes) ? kIndexerHeadDim : kHeadDim;
        for (int r = 0; r < rows; ++r) {
            uint8_t* dst = buf.data() + static_cast<size_t>(r) * static_cast<size_t>(cols_bytes);
            for (int c = 0; c < dim; ++c) {
                uint8_t b = static_cast<uint8_t>(u8_dist(rng));
                if ((b & 0x7Fu) == 0x7Fu) b &= 0xFEu;
                dst[c] = b;
            }
            for (int g = dim; g < cols_bytes; ++g) {
                dst[g] = static_cast<uint8_t>(120u + (u8_dist(rng) & 15u));
            }
        }
        return Array(buf.data(), {rows, cols_bytes}, mx::uint8);
    };

    // Prefill indexer and Top-K q=64 at V=200K and V=524K (8L chain, same-process ABBA).
    for (int V : {200000, 524288}) {
        const int q_len = 64;
        const int H = 4;
        std::vector<Array> k_layers, qs, ws;
        k_layers.reserve(layers);
        qs.reserve(layers);
        ws.reserve(layers);
        for (int l = 0; l < layers; ++l) {
            k_layers.push_back(make_full_entropy_packed(V, kIndexerKeyBytes));
            qs.push_back(mx::reshape(make_full_entropy_packed(q_len * H, kIndexerKeyBytes), {q_len, H, kIndexerKeyBytes}));
            ws.push_back(make_f32({q_len, H}, rng, 1.0f));
        }
        std::vector<int32_t> pq(q_len), vl(q_len);
        for (int i = 0; i < q_len; ++i) {
            pq[static_cast<size_t>(i)] = V - q_len + i;
            vl[static_cast<size_t>(i)] = V - q_len + i + 1;
        }
        Array pos_q(pq.data(), {q_len}, mx::int32);
        Array vis_lens(vl.data(), {q_len}, mx::int32);
        mx::eval({pos_q, vis_lens});
        for (int l = 0; l < layers; ++l) mx::eval({k_layers[l], qs[l], ws[l]});
        mx::synchronize();

        auto run_idx_8l = [&](bool allow_nax) -> double {
            auto t0 = std::chrono::steady_clock::now();
            std::vector<Array> outs;
            outs.reserve(layers);
            for (int l = 0; l < layers; ++l) {
                Array s = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
                    qs[l], ws[l], k_layers[l], pos_q, vis_lens, V - q_len, K, 64, false, allow_nax);
                mx::eval(s);
                outs.push_back(std::move(s));
            }
            mx::synchronize();
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };

        for (int i = 0; i < 2; ++i) {
            run_idx_8l(false);
            run_idx_8l(true);
        }

        const int pairs = (V >= 500000) ? 3 : 4;
        std::vector<double> base_ts, nax_ts;
        for (int i = 0; i < pairs; ++i) {
            base_ts.push_back(run_idx_8l(false));
            nax_ts.push_back(run_idx_8l(true));
            nax_ts.push_back(run_idx_8l(true));
            base_ts.push_back(run_idx_8l(false));
        }
        const double b_med = median_ms(base_ts);
        const double n_med = median_ms(nax_ts);
        std::printf(
            "BENCH [indexer_topk_q64_8L] V=%d H=%d K=%d: base_med=%.3f ms | nax_med=%.3f ms | speedup=%.2fx\n",
            V, H, K, b_med, n_med, b_med / n_med);
        k_layers.clear();
        qs.clear();
        ws.clear();
        mx::synchronize();
        mx::clear_cache();
    }
    return 0;
}

int run_bench() {
    std::mt19937 rng(7701);
    const int V = 200000;
    const int H = 4;
    const int K = kDefaultTopK;
    const int layers = 8;

    auto median_ms = [](std::vector<double> xs) {
        std::sort(xs.begin(), xs.end());
        const size_t n = xs.size();
        return (n % 2 == 1) ? xs[n / 2] : 0.5 * (xs[n / 2 - 1] + xs[n / 2]);
    };

    // Build 8 distinct 200K key caches (211.2 MB total) to model 8 layers streaming from DRAM.
    std::vector<Array> k_layers;
    k_layers.reserve(layers);
    for (int l = 0; l < layers; ++l) {
        Array k_tile = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({1000, kIndexerHeadDim}, rng, 1.5f));
        Array k_full = mx::contiguous(mx::tile(k_tile, {V / 1000, 1}));
        mx::eval(k_full);
        k_layers.push_back(std::move(k_full));
    }

    auto bench_decode_8l = [&](int q_len, int warmup, int iters, const char* label) {
        std::vector<Array> qs, ws;
        qs.reserve(layers);
        ws.reserve(layers);
        for (int l = 0; l < layers; ++l) {
            qs.push_back(vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({q_len, H, kIndexerHeadDim}, rng, 1.5f)));
            ws.push_back(make_f32({q_len, H}, rng, 1.0f));
        }
        std::vector<int32_t> pq(static_cast<size_t>(q_len)), vl(static_cast<size_t>(q_len));
        for (int i = 0; i < q_len; ++i) {
            pq[static_cast<size_t>(i)] = V - q_len + i;
            vl[static_cast<size_t>(i)] = V - q_len + i + 1;
        }
        Array pos_q(pq.data(), {q_len}, mx::int32);
        Array vis_lens(vl.data(), {q_len}, mx::int32);
        mx::eval({pos_q, vis_lens});
        for (int l = 0; l < layers; ++l) mx::eval({qs[l], ws[l]});
        mx::synchronize();

        // Verify 0-ULP match between fused and standalone paths before timing.
        {
            Array sel_f = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
                qs[0], ws[0], k_layers[0], pos_q, vis_lens, V - q_len, K, 64, false);
            Array sc_u = vf_nemochonk_dsa_indexer_score_metal(qs[0], ws[0], k_layers[0], pos_q, V, false);
            Array sel_u = vf_nemochonk_dsa_indexer_topk_metal(sc_u, vis_lens, K);
            require_exact_bytes(sel_f, sel_u, std::string("bench_parity_") + label);
        }

        auto run_fused = [&]() -> double {
            auto t0 = std::chrono::steady_clock::now();
            std::vector<Array> outs;
            outs.reserve(layers);
            for (int l = 0; l < layers; ++l) {
                outs.push_back(vf_nemochonk_dsa_indexer_score_and_topk_tiled(
                    qs[l], ws[l], k_layers[l], pos_q, vis_lens, V - q_len, K, 64, false));
            }
            mx::eval(outs);
            mx::synchronize();
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };

        auto run_unfused = [&](double* sc_ms, double* tk_ms) -> double {
            auto t0 = std::chrono::steady_clock::now();
            std::vector<Array> scs;
            scs.reserve(layers);
            for (int l = 0; l < layers; ++l) {
                scs.push_back(vf_nemochonk_dsa_indexer_score_metal(qs[l], ws[l], k_layers[l], pos_q, V, false));
            }
            mx::eval(scs);
            mx::synchronize();
            auto t1 = std::chrono::steady_clock::now();
            std::vector<Array> sels;
            sels.reserve(layers);
            for (int l = 0; l < layers; ++l) {
                sels.push_back(vf_nemochonk_dsa_indexer_topk_metal(scs[l], vis_lens, K));
            }
            mx::eval(sels);
            mx::synchronize();
            auto t2 = std::chrono::steady_clock::now();
            *sc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            *tk_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            return *sc_ms + *tk_ms;
        };

        for (int i = 0; i < warmup; ++i) {
            double s = 0.0, k = 0.0;
            run_fused();
            run_unfused(&s, &k);
        }

        // ABBA interleaved fused vs unfused timing.
        std::vector<double> fused_ts, sc_ts, tk_ts;
        for (int i = 0; i < iters; ++i) {
            double s1 = 0.0, k1 = 0.0, s2 = 0.0, k2 = 0.0;
            fused_ts.push_back(run_fused());
            run_unfused(&s1, &k1);
            run_unfused(&s2, &k2);
            fused_ts.push_back(run_fused());
            sc_ts.push_back(s1);
            sc_ts.push_back(s2);
            tk_ts.push_back(k1);
            tk_ts.push_back(k2);
        }
        std::printf(
            "BENCH [%s] V=%d H=%d K=%d 8L: fused_med=%.3f ms | unfused_score=%.3f ms + topk=%.3f ms = %.3f ms\n",
            label, V, H, K, median_ms(fused_ts), median_ms(sc_ts), median_ms(tk_ts),
            median_ms(sc_ts) + median_ms(tk_ts));
    };

    bench_decode_8l(1, 3, 10, "q1_8L");
    bench_decode_8l(4, 3, 10, "q4_8L");

    // Prefill 1 tile (q_len = 64).
    {
        const int q_len = 64;
        Array q_fp8 = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({q_len, H, kIndexerHeadDim}, rng, 1.5f));
        Array w_idx = make_f32({q_len, H}, rng, 1.0f);
        std::vector<int32_t> pq(q_len), vl(q_len);
        for (int i = 0; i < q_len; ++i) {
            pq[static_cast<size_t>(i)] = V - q_len + i;
            vl[static_cast<size_t>(i)] = V - q_len + i + 1;
        }
        Array pos_q(pq.data(), {q_len}, mx::int32);
        Array vis_lens(vl.data(), {q_len}, mx::int32);
        mx::eval({q_fp8, w_idx, pos_q, vis_lens});
        mx::synchronize();

        for (int i = 0; i < 2; ++i) {
            Array s = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
                q_fp8, w_idx, k_layers[0], pos_q, vis_lens, V - q_len, K, 64, false);
            mx::eval(s);
            mx::synchronize();
        }
        std::vector<double> tiled_ts, sc_ts, tk_ts;
        for (int i = 0; i < 5; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            Array sel = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
                q_fp8, w_idx, k_layers[0], pos_q, vis_lens, V - q_len, K, 64, false);
            mx::eval(sel);
            mx::synchronize();
            auto t1 = std::chrono::steady_clock::now();
            tiled_ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

            auto t2 = std::chrono::steady_clock::now();
            Array sc = vf_nemochonk_dsa_indexer_score_metal(q_fp8, w_idx, k_layers[0], pos_q, V, false);
            mx::eval(sc);
            mx::synchronize();
            auto t3 = std::chrono::steady_clock::now();
            Array sel2 = vf_nemochonk_dsa_indexer_topk_metal(sc, vis_lens, K);
            mx::eval(sel2);
            mx::synchronize();
            auto t4 = std::chrono::steady_clock::now();
            sc_ts.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
            tk_ts.push_back(std::chrono::duration<double, std::milli>(t4 - t3).count());
        }
        std::printf(
            "BENCH [q64_1tile] V=%d H=%d K=%d: tiled_med=%.3f ms | score=%.3f ms + topk=%.3f ms = %.3f ms\n",
            V, H, K, median_ms(tiled_ts), median_ms(sc_ts), median_ms(tk_ts),
            median_ms(sc_ts) + median_ms(tk_ts));
    }
    return 0;
}

void test_dsa_kv_cache_single_pass_growth_and_slab_retire() {
    auto run_device_growth = [](mx::Device dev, const char* tag) {
        const mx::Device prev = mx::default_device();
        mx::set_default_device(dev);
        try {
            std::mt19937 rng(dev == mx::Device::gpu ? 5201u : 5202u);
            DsaKvCache cache;

            // Verify multi-round growth across power-of-two jumps and 64K paging steps.
            const std::vector<int> growth_targets = {137, 513, 4097, 70000};
            const std::vector<int> write_lens = {100, 300, 1024, 1500};
            std::vector<uint8_t> ref_k;
            std::vector<uint8_t> ref_v;
            std::vector<uint8_t> ref_ik;

            auto require_zero_tail = [&](const Array& slab, int start_row, int end_row, int cols,
                                         const std::string& label) {
                if (start_row >= end_row) return;
                Array tail = mx::contiguous(mx::slice(slab, {start_row, 0}, {end_row, cols}));
                Array any_nz = mx::any(mx::not_equal(tail, Array(uint8_t(0), mx::uint8)));
                mx::eval(any_nz);
                require(!any_nz.item<bool>(), label + " tail must be zero-initialized with no NaN poison");
            };

            for (size_t step = 0; step < growth_targets.size(); ++step) {
                const int target = growth_targets[step];
                const int expected_cap = vf::kv_capacity(target, 0);
                const int prev_len = cache.length;

                // Poison the unused tail of the current slab before growing to verify clean zeroing.
                if (cache.capacity > prev_len) {
                    Array k_vis = mx::slice(cache.k_cache, {0, 0}, {prev_len, kKvPlaneBytes});
                    Array v_vis = mx::slice(cache.v_cache, {0, 0}, {prev_len, kKvPlaneBytes});
                    Array ik_vis = mx::slice(cache.idx_k_cache, {0, 0}, {prev_len, kIndexerKeyBytes});
                    cache.k_cache = make_poisoned_pool(k_vis, cache.capacity, kHeadDim);
                    cache.v_cache = make_poisoned_pool(v_vis, cache.capacity, kHeadDim);
                    cache.idx_k_cache = make_poisoned_pool(ik_vis, cache.capacity, kIndexerHeadDim);
                    mx::eval({cache.k_cache, cache.v_cache, cache.idx_k_cache});
                }

                cache.ensure_capacity(target, 0);
                require(cache.capacity == expected_cap,
                        std::string(tag) + " step " + std::to_string(step) + " capacity mismatch");
                require(mx::get_cache_memory() == 0,
                        std::string(tag) + " step " + std::to_string(step) + " must clear MLX cache");
                require(cache.k_cache.shape() == mx::Shape{expected_cap, kKvPlaneBytes} &&
                        cache.v_cache.shape() == mx::Shape{expected_cap, kKvPlaneBytes} &&
                        cache.idx_k_cache.shape() == mx::Shape{expected_cap, kIndexerKeyBytes},
                        std::string(tag) + " slab shape mismatch");

                if (prev_len > 0) {
                    Array rk(ref_k.data(), {prev_len, kKvPlaneBytes}, mx::uint8);
                    Array rv(ref_v.data(), {prev_len, kKvPlaneBytes}, mx::uint8);
                    Array rik(ref_ik.data(), {prev_len, kIndexerKeyBytes}, mx::uint8);
                    require_exact_bytes(
                        mx::slice(cache.k_cache, {0, 0}, {prev_len, kKvPlaneBytes}), rk,
                        std::string(tag) + "_grow_k_step" + std::to_string(step));
                    require_exact_bytes(
                        mx::slice(cache.v_cache, {0, 0}, {prev_len, kKvPlaneBytes}), rv,
                        std::string(tag) + "_grow_v_step" + std::to_string(step));
                    require_exact_bytes(
                        mx::slice(cache.idx_k_cache, {0, 0}, {prev_len, kIndexerKeyBytes}), rik,
                        std::string(tag) + "_grow_ik_step" + std::to_string(step));
                }
                require_zero_tail(cache.k_cache, prev_len, expected_cap, kKvPlaneBytes,
                                  std::string(tag) + "_k_step" + std::to_string(step));
                require_zero_tail(cache.v_cache, prev_len, expected_cap, kKvPlaneBytes,
                                  std::string(tag) + "_v_step" + std::to_string(step));
                require_zero_tail(cache.idx_k_cache, prev_len, expected_cap, kIndexerKeyBytes,
                                  std::string(tag) + "_ik_step" + std::to_string(step));

                // Append new packed rows into [prev_len..next_len).
                const int next_len = write_lens[step];
                const int add = next_len - prev_len;
                Array k_bf = make_bf16({add, kHeadDim}, rng, 2.0f);
                Array v_bf = make_bf16({add, kHeadDim}, rng, 2.0f);
                Array ik_bf = make_bf16({add, kIndexerHeadDim}, rng, 2.0f);
                auto [kp, vp] = vf_nemochonk_dsa_write_kv_ue8m0(k_bf, v_bf);
                Array ikp = vf_nemochonk_dsa_pack_128_ue8m0(ik_bf);
                mx::eval({kp, vp, ikp});

                cache.k_cache = mx::slice_update(cache.k_cache, kp, {prev_len, 0}, {next_len, kKvPlaneBytes});
                cache.v_cache = mx::slice_update(cache.v_cache, vp, {prev_len, 0}, {next_len, kKvPlaneBytes});
                cache.idx_k_cache = mx::slice_update(
                    cache.idx_k_cache, ikp, {prev_len, 0}, {next_len, kIndexerKeyBytes});
                mx::eval({cache.k_cache, cache.v_cache, cache.idx_k_cache});
                cache.length = next_len;

                const auto* kp_ptr = kp.data<uint8_t>();
                const auto* vp_ptr = vp.data<uint8_t>();
                const auto* ikp_ptr = ikp.data<uint8_t>();
                ref_k.insert(ref_k.end(), kp_ptr, kp_ptr + kp.nbytes());
                ref_v.insert(ref_v.end(), vp_ptr, vp_ptr + vp.nbytes());
                ref_ik.insert(ref_ik.end(), ikp_ptr, ikp_ptr + ikp.nbytes());
            }

            // Verify rollback-then-grow preserves only [0..rolled_len) and zeros the rest.
            const int rolled_len = 257;
            cache.length = rolled_len;
            cache.ensure_capacity(140000, 0);
            require(cache.capacity == vf::kv_capacity(140000, 0),
                    std::string(tag) + " rollback grow capacity mismatch");
            require(mx::get_cache_memory() == 0,
                    std::string(tag) + " rollback grow must clear MLX cache");
            {
                Array rk(ref_k.data(), {rolled_len, kKvPlaneBytes}, mx::uint8);
                Array rv(ref_v.data(), {rolled_len, kKvPlaneBytes}, mx::uint8);
                Array rik(ref_ik.data(), {rolled_len, kIndexerKeyBytes}, mx::uint8);
                require_exact_bytes(
                    mx::slice(cache.k_cache, {0, 0}, {rolled_len, kKvPlaneBytes}), rk,
                    std::string(tag) + "_rollback_k");
                require_exact_bytes(
                    mx::slice(cache.v_cache, {0, 0}, {rolled_len, kKvPlaneBytes}), rv,
                    std::string(tag) + "_rollback_v");
                require_exact_bytes(
                    mx::slice(cache.idx_k_cache, {0, 0}, {rolled_len, kIndexerKeyBytes}), rik,
                    std::string(tag) + "_rollback_ik");
                require_zero_tail(cache.k_cache, rolled_len, cache.capacity, kKvPlaneBytes,
                                  std::string(tag) + "_rollback_k_tail");
                require_zero_tail(cache.v_cache, rolled_len, cache.capacity, kKvPlaneBytes,
                                  std::string(tag) + "_rollback_v_tail");
                require_zero_tail(cache.idx_k_cache, rolled_len, cache.capacity, kIndexerKeyBytes,
                                  std::string(tag) + "_rollback_ik_tail");
            }

            // Verify limit enforcement throws std::length_error without mutating cache.
            bool threw = false;
            try {
                cache.ensure_capacity(cache.capacity + 100, cache.capacity + 50);
            } catch (const std::length_error&) {
                threw = true;
            }
            require(threw, std::string(tag) + " ensure_capacity past limit must throw std::length_error");
        } catch (...) {
            mx::set_default_device(prev);
            throw;
        }
        mx::set_default_device(prev);
    };

    run_device_growth(mx::Device::gpu, "gpu");
    run_device_growth(mx::Device::cpu, "cpu");

    // Verify 8-layer GPU slab growth retires each layer's old slab immediately
    // so peak transient overhead stays bounded to one layer instead of 8x.
    {
        mx::set_default_device(mx::Device::gpu);
        constexpr int kLayers = 8;
        constexpr int kOldCap = 65536;
        constexpr int kNewNeed = 70000;
        const int kNewCap = vf::kv_capacity(kNewNeed, 0);
        const size_t one_layer_old_bytes =
            static_cast<size_t>(kOldCap) * static_cast<size_t>(kKvTotalBytesPerToken + kIndexerKeyBytes);

        std::vector<DsaKvCache> caches(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            caches[static_cast<size_t>(l)].ensure_capacity(kOldCap, 0);
            caches[static_cast<size_t>(l)].length = kOldCap;
        }
        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();

        for (int l = 0; l < kLayers; ++l) {
            caches[static_cast<size_t>(l)].ensure_capacity(kNewNeed, 0);
            require(caches[static_cast<size_t>(l)].capacity == kNewCap, "8L grown capacity mismatch");
            require(mx::get_cache_memory() == 0, "8L per-layer ensure_capacity must flush MLX cache");
        }
        const size_t peak_bytes = mx::get_peak_memory();
        const size_t active_after = mx::get_active_memory();
        const size_t transient_over_steady = peak_bytes > active_after ? (peak_bytes - active_after) : 0;
        require(transient_over_steady < 2 * one_layer_old_bytes,
                "8L slab growth must retire old slabs per layer without 8x accumulation");

        std::printf(
            "PASS [dsa_kv_cache_single_pass_growth_and_slab_retire]: GPU+CPU 0-ULP + 0-tail + 8L peak_over=%.2f MiB (1L_old=%.2f MiB)\n",
            static_cast<double>(transient_over_steady) / (1024.0 * 1024.0),
            static_cast<double>(one_layer_old_bytes) / (1024.0 * 1024.0));
    }
}

void test_batch_decode_single_encoder_zero_ulp_and_env_toggle() {
    struct ScopedEnv {
        std::string key;
        bool had_prev = false;
        std::string prev;
        ScopedEnv(const char* name, const char* value) : key(name) {
            if (const char* cur = std::getenv(name)) {
                had_prev = true;
                prev = cur;
            }
            if (value != nullptr) {
                setenv(name, value, 1);
            } else {
                unsetenv(name);
            }
        }
        ScopedEnv(const ScopedEnv&) = delete;
        ScopedEnv& operator=(const ScopedEnv&) = delete;
        ~ScopedEnv() {
            if (had_prev) {
                setenv(key.c_str(), prev.c_str(), 1);
            } else {
                unsetenv(key.c_str());
            }
        }
    };

    // Verify VESPERFORGE_NEMOCHONK_DSA_BATCH_DECODE RAII toggle behavior.
    {
        ScopedEnv unset_guard("VESPERFORGE_NEMOCHONK_DSA_BATCH_DECODE", nullptr);
        require(dsa_batch_decode_enabled(), "DSA batch decode must be enabled by default");
        {
            ScopedEnv off_guard("VESPERFORGE_NEMOCHONK_DSA_BATCH_DECODE", "0");
            require(!dsa_batch_decode_enabled(), "VESPERFORGE_NEMOCHONK_DSA_BATCH_DECODE=0 must disable batch decode");
        }
        require(dsa_batch_decode_enabled(), "DSA batch decode must restore after RAII guard exit");
        {
            ScopedEnv on_guard("VESPERFORGE_NEMOCHONK_DSA_BATCH_DECODE", "1");
            require(dsa_batch_decode_enabled(), "VESPERFORGE_NEMOCHONK_DSA_BATCH_DECODE=1 must enable batch decode");
        }
    }

    mx::set_default_device(mx::Device::gpu);
    std::mt19937 rng(6401);

    struct BatchCase {
        const char* name;
        int h_q;
        int h_idx;
        std::vector<int> vis_lens;
    };

    const std::vector<BatchCase> cases = {
        {"nano_w2_mixed", 16, 4, {2048, 8192}},
        {"nano_w4_het_128_8192", 16, 4, {128, 1024, 4096, 8192}},
        {"nano_w4_split1_and_splitk", 16, 4, {16, 64, 192, 2049}},
        {"flash_w4_het_128_8192", 32, 8, {128, 1024, 4096, 8192}},
        {"nano_w8_full_mix", 16, 4, {32, 128, 512, 1024, 2048, 2049, 4096, 8192}},
        {"nano_w16_multichunk", 16, 4, {16, 32, 64, 128, 192, 256, 512, 768, 1024, 1536, 2048, 2049, 2500, 3000, 4096, 4200}},
    };

    for (const auto& tc : cases) {
        const int W = static_cast<int>(tc.vis_lens.size());
        std::vector<DsaKvCache> caches_ref(static_cast<size_t>(W));
        std::vector<DsaKvCache> caches_bat(static_cast<size_t>(W));
        std::vector<int> positions(static_cast<size_t>(W));
        std::vector<int> max_contexts(static_cast<size_t>(W), 0);
        std::vector<int> split_ks(static_cast<size_t>(W));

        for (int b = 0; b < W; ++b) {
            const int vis = tc.vis_lens[static_cast<size_t>(b)];
            const int pos = vis - 1;
            const int cap = vf::kv_capacity(vis + 16, 0);
            positions[static_cast<size_t>(b)] = pos;
            split_ks[static_cast<size_t>(b)] = vf::nemochonk::dsa_decode_split_k(std::min(vis, kDefaultTopK));

            auto [kp_pre, vp_pre] = vf_nemochonk_dsa_write_kv_ue8m0(
                make_bf16({pos, kHeadDim}, rng, 1.5f),
                make_bf16({pos, kHeadDim}, rng, 1.5f));
            Array ik_pre = vf_nemochonk_dsa_pack_128_ue8m0(
                make_bf16({pos, kIndexerHeadDim}, rng, 1.5f));

            // Fill [pos..cap) with FP8/UE8M0 NaN poison to verify tail isolation.
            Array k_pool = make_poisoned_pool(kp_pre, cap, kHeadDim);
            Array v_pool = make_poisoned_pool(vp_pre, cap, kHeadDim);
            Array ik_pool = make_poisoned_pool(ik_pre, cap, kIndexerHeadDim);
            mx::eval({k_pool, v_pool, ik_pool});

            caches_ref[static_cast<size_t>(b)].k_cache = k_pool;
            caches_ref[static_cast<size_t>(b)].v_cache = v_pool;
            caches_ref[static_cast<size_t>(b)].idx_k_cache = ik_pool;
            caches_ref[static_cast<size_t>(b)].capacity = cap;
            caches_ref[static_cast<size_t>(b)].length = pos;

            caches_bat[static_cast<size_t>(b)].k_cache = mx::copy(k_pool);
            caches_bat[static_cast<size_t>(b)].v_cache = mx::copy(v_pool);
            caches_bat[static_cast<size_t>(b)].idx_k_cache = mx::copy(ik_pool);
            caches_bat[static_cast<size_t>(b)].capacity = cap;
            caches_bat[static_cast<size_t>(b)].length = pos;
            mx::eval({
                caches_bat[static_cast<size_t>(b)].k_cache,
                caches_bat[static_cast<size_t>(b)].v_cache,
                caches_bat[static_cast<size_t>(b)].idx_k_cache,
            });
        }

        Array q = make_bf16({W, tc.h_q, kHeadDim}, rng, 1.5f);
        auto [k_plane, v_plane] = vf_nemochonk_dsa_write_kv_ue8m0(
            make_bf16({W, kHeadDim}, rng, 1.5f),
            make_bf16({W, kHeadDim}, rng, 1.5f));
        Array q_idx = vf_nemochonk_dsa_pack_128_ue8m0(
            make_bf16({W, tc.h_idx, kIndexerHeadDim}, rng, 1.5f));
        Array w_idx = make_f32({W, tc.h_idx}, rng, 1.0f);
        Array k_idx = vf_nemochonk_dsa_pack_128_ue8m0(
            make_bf16({W, kIndexerHeadDim}, rng, 1.5f));
        mx::eval({q, k_plane, v_plane, q_idx, w_idx, k_idx});

        // Hold an extra reference to lane 0 before batched update to verify copy-on-write safety.
        Array snap_k0 = caches_bat[0].k_cache;
        Array snap_k0_orig = mx::copy(snap_k0);
        mx::eval(snap_k0_orig);

        std::vector<DsaKvCache*> ptrs_bat(static_cast<size_t>(W));
        for (int b = 0; b < W; ++b) ptrs_bat[static_cast<size_t>(b)] = &caches_bat[static_cast<size_t>(b)];

        const uint64_t calls_before = dsa_batch_decode_calls.load(std::memory_order_relaxed);
        Array out_bat = vf_nemochonk_dsa_batch_decode_metal(
            q, k_plane, v_plane, q_idx, w_idx, k_idx,
            ptrs_bat, positions, max_contexts, split_ks, kDefaultTopK, kDefaultAttnScale);
        mx::eval(out_bat);
        require(dsa_batch_decode_calls.load(std::memory_order_relaxed) == calls_before + 1u,
                "batched decode call counter must increment");
        require_exact_bytes(snap_k0, snap_k0_orig, std::string(tc.name) + "_snapshot_unmutated");

        // Serial reference lane by lane.
        std::vector<Array> ref_lanes;
        ref_lanes.reserve(static_cast<size_t>(W));
        for (int b = 0; b < W; ++b) {
            auto& c = caches_ref[static_cast<size_t>(b)];
            const int pos = positions[static_cast<size_t>(b)];
            const int vis = pos + 1;
            Array kr = mx::slice(k_plane, {b, 0}, {b + 1, kKvPlaneBytes});
            Array vr = mx::slice(v_plane, {b, 0}, {b + 1, kKvPlaneBytes});
            Array ikr = mx::slice(k_idx, {b, 0}, {b + 1, kIndexerKeyBytes});
            c.k_cache = mx::slice_update(c.k_cache, kr, {pos, 0}, {vis, kKvPlaneBytes});
            c.v_cache = mx::slice_update(c.v_cache, vr, {pos, 0}, {vis, kKvPlaneBytes});
            c.idx_k_cache = mx::slice_update(c.idx_k_cache, ikr, {pos, 0}, {vis, kIndexerKeyBytes});
            c.length = vis;

            Array qb = mx::slice(q, {b, 0, 0}, {b + 1, tc.h_q, kHeadDim});
            Array qib = mx::slice(q_idx, {b, 0, 0}, {b + 1, tc.h_idx, kIndexerKeyBytes});
            Array wib = mx::slice(w_idx, {b, 0}, {b + 1, tc.h_idx});
            Array pq(&pos, {1}, mx::int32);
            Array vl(&vis, {1}, mx::int32);

            Array sel = vf_nemochonk_dsa_indexer_score_and_topk_tiled(
                qib, wib, c.idx_k_cache, pq, vl, pos, kDefaultTopK, 128);
            DsaAttnConfig acfg{};
            acfg.num_heads = tc.h_q;
            acfg.num_kv_heads = 1;
            acfg.head_dim = kHeadDim;
            acfg.scale = kDefaultAttnScale;
            acfg.split_k = split_ks[static_cast<size_t>(b)];
            ref_lanes.push_back(vf_nemochonk_dsa_sparse_mqa_metal(
                qb, c.k_cache, c.v_cache, sel, vl, acfg));
        }
        Array out_ref = mx::concatenate(std::move(ref_lanes), 0);
        require(all_finite(out_bat), std::string(tc.name) + " batched output must be finite");
        require_exact_bf16(out_bat, out_ref, std::string(tc.name) + "_attn_zero_ulp");

        for (int b = 0; b < W; ++b) {
            const int vis = tc.vis_lens[static_cast<size_t>(b)];
            require(caches_bat[static_cast<size_t>(b)].length == vis,
                    std::string(tc.name) + " updated cache length mismatch");
            require_exact_bytes(
                mx::slice(caches_bat[static_cast<size_t>(b)].k_cache, {0, 0}, {vis, kKvPlaneBytes}),
                mx::slice(caches_ref[static_cast<size_t>(b)].k_cache, {0, 0}, {vis, kKvPlaneBytes}),
                std::string(tc.name) + "_k_cache_lane" + std::to_string(b));
            require_exact_bytes(
                mx::slice(caches_bat[static_cast<size_t>(b)].v_cache, {0, 0}, {vis, kKvPlaneBytes}),
                mx::slice(caches_ref[static_cast<size_t>(b)].v_cache, {0, 0}, {vis, kKvPlaneBytes}),
                std::string(tc.name) + "_v_cache_lane" + std::to_string(b));
            require_exact_bytes(
                mx::slice(caches_bat[static_cast<size_t>(b)].idx_k_cache, {0, 0}, {vis, kIndexerKeyBytes}),
                mx::slice(caches_ref[static_cast<size_t>(b)].idx_k_cache, {0, 0}, {vis, kIndexerKeyBytes}),
                std::string(tc.name) + "_ik_cache_lane" + std::to_string(b));
        }
    }

    // Verify single-layer transient peak stays strictly under 8 MiB at W=4 8K.
    {
        const int W = 4;
        const int vis = 8192;
        const int cap = vf::kv_capacity(vis + 16, 0);
        std::vector<DsaKvCache> caches(static_cast<size_t>(W));
        std::vector<DsaKvCache*> ptrs(static_cast<size_t>(W));
        std::vector<int> positions(static_cast<size_t>(W), vis - 1);
        std::vector<int> max_ctx(static_cast<size_t>(W), 0);
        std::vector<int> split_ks(static_cast<size_t>(W), vf::nemochonk::dsa_decode_split_k(kDefaultTopK));
        for (int b = 0; b < W; ++b) {
            caches[static_cast<size_t>(b)].ensure_capacity(cap, 0);
            caches[static_cast<size_t>(b)].length = vis - 1;
            ptrs[static_cast<size_t>(b)] = &caches[static_cast<size_t>(b)];
        }
        Array q = make_bf16({W, 32, kHeadDim}, rng, 1.0f);
        auto [kp, vp] = vf_nemochonk_dsa_write_kv_ue8m0(
            make_bf16({W, kHeadDim}, rng, 1.0f), make_bf16({W, kHeadDim}, rng, 1.0f));
        Array qi = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({W, 8, kIndexerHeadDim}, rng, 1.0f));
        Array wi = make_f32({W, 8}, rng, 1.0f);
        Array ki = vf_nemochonk_dsa_pack_128_ue8m0(make_bf16({W, kIndexerHeadDim}, rng, 1.0f));
        mx::eval({q, kp, vp, qi, wi, ki});
        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();
        const size_t base_active = mx::get_active_memory();
        Array out = vf_nemochonk_dsa_batch_decode_metal(
            q, kp, vp, qi, wi, ki, ptrs, positions, max_ctx, split_ks, kDefaultTopK, kDefaultAttnScale);
        mx::eval(out);
        mx::synchronize();
        const size_t peak = mx::get_peak_memory();
        const size_t transient = (peak > base_active) ? (peak - base_active) : 0;
        require(transient < 8u * 1024u * 1024u,
                "single-layer DSA batch decode transient must stay under 8 MiB");
    }

    std::puts("PASS [batch_decode_single_encoder_zero_ulp_and_env_toggle]: W=2/4/8/16 Nano+Flash het+poison+COW 0-ULP + transient < 8 MiB");
}

}  // namespace

int main(int argc, char** argv) {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        return run_bench();
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench-prefill") == 0) {
        return run_bench_prefill();
    }
    test_ue8m0_kv_and_indexer_roundtrip();
    test_indexer_layernorm_and_topk_exactness();
    test_nan_poisoned_pool_adversarial();
    test_q_tiled_and_query_tile64_zero_ulp();
    test_large_max_vis_transient_peak_bound();
    test_decode_split_k_schedule_accuracy_and_cross_width_zero_ulp();
    test_large_scale_zero_ulp_sweep();
    test_adversarial_ties_overflow_and_nonfinite_200k();
    test_large_nan_poisoned_tail_sweep();
    test_prefill_nax_indexer_parity_and_nan_poison();
    test_dsa_kv_cache_single_pass_growth_and_slab_retire();
    test_batch_decode_single_encoder_zero_ulp_and_env_toggle();
    std::puts("ALL native_nemochonk_dsa TESTS PASSED");
    return 0;
}
