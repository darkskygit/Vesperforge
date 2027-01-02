// Inkling-2 attention (1-SG Split-K decode/verify, tiled FlashAttention prefill)
// and DSpark MTP (Split-K noncausal + monotonic fused Markov argmax) parity and
// ABBA microbenchmark suite on real Inkling-2-Mini geometry (H=24, H_kv=8, D=128,
// D_rel=16, V=200058, rank=256).
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     native/inkling2.cpp tests/native_inkling2_attn.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_inkling2_attn
//   /tmp/native_inkling2_attn [--bench] [--200k]
//   /tmp/native_inkling2_attn --global-probe [--1m]
//   /tmp/native_inkling2_attn --mtp-probe

#include "inkling2.hpp"
#include "inkling2_attention.hpp"
#include "inkling2_mtp.hpp"

#include <mlx/config.h>
#include <mlx/fast_primitives.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace vf;
using namespace vf::inkling2;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

struct EnvGuard {
    const char* name;
    bool had_prev = false;
    std::string prev;
    EnvGuard(const char* key, const char* value) : name(key) {
        if (const char* cur = std::getenv(name)) {
            had_prev = true;
            prev = cur;
        }
        if (value) {
            setenv(name, value, 1);
        } else {
            unsetenv(name);
        }
    }
    ~EnvGuard() {
        if (had_prev) {
            setenv(name, prev.c_str(), 1);
        } else {
            unsetenv(name);
        }
    }
};

Array rand_f32(const mx::Shape& shape, std::mt19937& rng, float scale = 0.25f) {
    size_t count = 1;
    for (int d : shape) count *= static_cast<size_t>(d);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> buf(count);
    for (size_t i = 0; i < count; ++i) buf[i] = dist(rng);
    return Array(buf.data(), shape, mx::float32);
}

Array rand_bf16(const mx::Shape& shape, std::mt19937& rng, float scale = 0.25f) {
    return mx::astype(rand_f32(shape, rng, scale), mx::bfloat16);
}

bool bits_equal(const Array& a, const Array& b) {
    Array ac = mx::contiguous(a);
    Array bc = mx::contiguous(b);
    mx::eval({ac, bc});
    if (ac.shape() != bc.shape() || ac.dtype() != bc.dtype()) return false;
    if (ac.dtype() == mx::float32) {
        return mx::array_equal(mx::view(ac, mx::uint32), mx::view(bc, mx::uint32)).item<bool>();
    }
    if (ac.dtype() == mx::bfloat16) {
        return mx::array_equal(mx::view(ac, mx::uint16), mx::view(bc, mx::uint16)).item<bool>();
    }
    return mx::array_equal(ac, bc).item<bool>();
}

float max_abs_diff(const Array& a, const Array& b) {
    Array diff = mx::max(mx::abs(mx::astype(a, mx::float32) - mx::astype(b, mx::float32)));
    mx::eval(diff);
    return diff.item<float>();
}

// ---------------------------------------------------------------------------
// Reference scalar kernels for exact numerical parity and ABBA benchmarks
// ---------------------------------------------------------------------------

Array ref_swa_attention(const Array& q, const Array& r, const Array& sink,
                           const Array& rel_proj_t, const SwaRingKvCache& ring,
                           int start_pos, int window_size, int rel_extent,
                           int head_dim, int d_rel) {
    static const auto kernel = vf::metal_kernel(
        "vf_ref_swa_attn",
        {"q", "r", "sink", "rel_proj_t", "k_ring", "v_ring", "params"},
        {"out"},
        R"metal(
        constexpr int ELEMS = HEAD_DIM / 32;
        const int t_len = params[0];
        const int num_q_heads = params[1];
        const int num_kv_heads = params[2];
        const int start_pos = params[3];
        const int window_size = params[4];
        const int ring_cap = params[5];
        const int rel_extent = params[6];

        const int lid = int(thread_index_in_simdgroup);
        const int sg_id = int(simdgroup_index_in_threadgroup);
        const int kv_h = int(threadgroup_position_in_grid.y);
        const int qi = int(threadgroup_position_in_grid.z);
        if (qi >= t_len || kv_h >= num_kv_heads) return;

        const int h_q = kv_h * GQA_RATIO + sg_id;
        const int p_q = start_pos + qi;
        const int k_begin = max(0, p_q - window_size + 1);
        const int k_end = p_q;

        float q_reg[ELEMS];
        const device bfloat16_t* q_ptr = q + (size_t(qi) * num_q_heads + h_q) * HEAD_DIM;
        for (int e = 0; e < ELEMS; ++e) q_reg[e] = float(q_ptr[lid + e * 32]);

        float r_reg[D_REL];
        const device bfloat16_t* r_ptr = r + (size_t(qi) * num_q_heads + h_q) * D_REL;
        for (int m = 0; m < D_REL; ++m) r_reg[m] = float(r_ptr[m]);

        const float inv_sqrt_d = rsqrt(float(HEAD_DIM));
        float m_run = float(sink[size_t(qi) * num_q_heads + h_q]);
        float l_run = 1.0f;
        float acc[ELEMS];
        for (int e = 0; e < ELEMS; ++e) acc[e] = 0.0f;

        threadgroup float tg_k[HEAD_DIM];
        threadgroup float tg_v[HEAD_DIM];

        for (int p_k = k_begin; p_k <= k_end; ++p_k) {
            const int slot = p_k % ring_cap;
            if (sg_id == 0) {
                const size_t kv_off = (size_t(slot) * num_kv_heads + kv_h) * HEAD_DIM;
                for (int e = 0; e < ELEMS; ++e) {
                    const int d_idx = lid + e * 32;
                    tg_k[d_idx] = float(k_ring[kv_off + d_idx]);
                    tg_v[d_idx] = float(v_ring[kv_off + d_idx]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float qk = 0.0f;
            for (int e = 0; e < ELEMS; ++e) qk += q_reg[e] * tg_k[lid + e * 32];
            qk = simd_sum(qk) * inv_sqrt_d;

            const int dist = p_q - p_k;
            if (dist >= 0 && dist < rel_extent) {
                const device bfloat16_t* rp = rel_proj_t + size_t(dist) * D_REL;
                float bias = 0.0f;
                for (int m = 0; m < D_REL; ++m) bias += r_reg[m] * float(rp[m]);
                qk += bias;
            }

            const float m_new = max(m_run, qk);
            const float alpha = exp(m_run - m_new);
            const float p_w = exp(qk - m_new);
            l_run = l_run * alpha + p_w;
            for (int e = 0; e < ELEMS; ++e) acc[e] = acc[e] * alpha + p_w * tg_v[lid + e * 32];
            m_run = m_new;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float inv_l = 1.0f / l_run;
        device bfloat16_t* out_ptr = out + (size_t(qi) * num_q_heads + h_q) * HEAD_DIM;
        for (int e = 0; e < ELEMS; ++e) out_ptr[lid + e * 32] = bfloat16_t(acc[e] * inv_l);
        )metal",
        "", true);

    const int t_len = q.shape(0);
    const int num_q_heads = q.shape(1);
    const int num_kv_heads = ring.num_kv_heads();
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int32_t params_buf[] = {
        t_len, num_q_heads, num_kv_heads, start_pos, window_size, ring.ring_capacity(), rel_extent
    };
    Array params(params_buf, {7}, mx::int32);
    return kernel(
        {q, r, sink, rel_proj_t, ring.raw_k(), ring.raw_v(), params},
        {{t_len, num_q_heads, head_dim}}, {mx::bfloat16},
        {32, gqa_ratio * num_kv_heads, t_len}, {32, gqa_ratio, 1},
        {{"HEAD_DIM", head_dim}, {"D_REL", d_rel}, {"GQA_RATIO", gqa_ratio}},
        std::nullopt, false, {})[0];
}

Array ref_global_attention(const Array& q, const Array& r, const Array& sink,
                              const Array& rel_proj_t, const PagedKvPool& pool,
                              int start_pos, int total_len, int rel_extent,
                              int head_dim, int d_rel) {
    static const auto kernel = vf::metal_kernel(
        "vf_ref_global_step",
        {"q", "r", "sink", "rel_proj_t", "k_page", "v_page", "m_in", "l_in", "acc_in", "params"},
        {"m_out", "l_out", "acc_out", "out_bf16"},
        R"metal(
        constexpr int ELEMS = HEAD_DIM / 32;
        const int t_len = params[0];
        const int num_q_heads = params[1];
        const int num_kv_heads = params[2];
        const int start_pos = params[3];
        const int page_start = params[4];
        const int valid_rows = params[5];
        const int rel_extent = params[6];

        const int lid = int(thread_index_in_simdgroup);
        const int sg_id = int(simdgroup_index_in_threadgroup);
        const int kv_h = int(threadgroup_position_in_grid.y);
        const int qi = int(threadgroup_position_in_grid.z);
        if (qi >= t_len || kv_h >= num_kv_heads) return;

        const int h_q = kv_h * GQA_RATIO + sg_id;
        const int p_q = start_pos + qi;
        const int max_local = min(valid_rows - 1, p_q - page_start);

        float q_reg[ELEMS];
        const device bfloat16_t* q_ptr = q + (size_t(qi) * num_q_heads + h_q) * HEAD_DIM;
        for (int e = 0; e < ELEMS; ++e) q_reg[e] = float(q_ptr[lid + e * 32]);

        float r_reg[D_REL];
        if constexpr (HAS_REL_BIAS) {
            const device bfloat16_t* r_ptr = r + (size_t(qi) * num_q_heads + h_q) * D_REL;
            for (int m = 0; m < D_REL; ++m) r_reg[m] = float(r_ptr[m]);
        }

        const size_t qh_idx = size_t(qi) * num_q_heads + h_q;
        float m_run;
        float l_run;
        float acc[ELEMS];
        if constexpr (FIRST_PAGE) {
            m_run = float(sink[qh_idx]);
            l_run = 1.0f;
            for (int e = 0; e < ELEMS; ++e) acc[e] = 0.0f;
        } else {
            m_run = m_in[qh_idx];
            l_run = l_in[qh_idx];
            const size_t acc_base = qh_idx * HEAD_DIM;
            for (int e = 0; e < ELEMS; ++e) acc[e] = acc_in[acc_base + lid + e * 32];
        }

        const float inv_sqrt_d = rsqrt(float(HEAD_DIM));
        threadgroup float tg_k[HEAD_DIM];
        threadgroup float tg_v[HEAD_DIM];

        for (int local_k = 0; local_k <= max_local; ++local_k) {
            if (sg_id == 0) {
                const size_t kv_off = (size_t(local_k) * num_kv_heads + kv_h) * HEAD_DIM;
                for (int e = 0; e < ELEMS; ++e) {
                    const int d_idx = lid + e * 32;
                    tg_k[d_idx] = float(k_page[kv_off + d_idx]);
                    tg_v[d_idx] = float(v_page[kv_off + d_idx]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float qk = 0.0f;
            for (int e = 0; e < ELEMS; ++e) qk += q_reg[e] * tg_k[lid + e * 32];
            qk = simd_sum(qk) * inv_sqrt_d;

            if constexpr (HAS_REL_BIAS) {
                const int dist = p_q - (page_start + local_k);
                if (dist >= 0 && dist < rel_extent) {
                    const device bfloat16_t* rp = rel_proj_t + size_t(dist) * D_REL;
                    float bias = 0.0f;
                    for (int m = 0; m < D_REL; ++m) bias += r_reg[m] * float(rp[m]);
                    qk += bias;
                }
            }

            const float m_new = max(m_run, qk);
            const float alpha = exp(m_run - m_new);
            const float p_w = exp(qk - m_new);
            l_run = l_run * alpha + p_w;
            for (int e = 0; e < ELEMS; ++e) acc[e] = acc[e] * alpha + p_w * tg_v[lid + e * 32];
            m_run = m_new;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if constexpr (FINALIZE) {
            const float inv_l = 1.0f / l_run;
            device bfloat16_t* out_ptr = out_bf16 + qh_idx * HEAD_DIM;
            for (int e = 0; e < ELEMS; ++e) out_ptr[lid + e * 32] = bfloat16_t(acc[e] * inv_l);
        } else {
            if (lid == 0) {
                m_out[qh_idx] = m_run;
                l_out[qh_idx] = l_run;
            }
            device float* acc_ptr = acc_out + qh_idx * HEAD_DIM;
            for (int e = 0; e < ELEMS; ++e) acc_ptr[lid + e * 32] = acc[e];
        }
        )metal",
        "", true);

    const int t_len = q.shape(0);
    const int num_q_heads = q.shape(1);
    const int num_kv_heads = pool.num_kv_heads();
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int max_q_pos = start_pos + t_len - 1;
    const int page_rows = pool.page_rows();
    const int active_pages = (std::min(total_len, max_q_pos + 1) + page_rows - 1) / page_rows;

    Array dummy_f32 = mx::zeros({1}, mx::float32);
    Array m_cur = dummy_f32;
    Array l_cur = dummy_f32;
    Array acc_cur = dummy_f32;
    for (int p = 0; p < active_pages; ++p) {
        const int page_start = p * page_rows;
        const int valid_rows = pool.page_valid_rows(static_cast<size_t>(p), total_len);
        const int page_end = page_start + valid_rows - 1;
        const bool first_page = (p == 0);
        const bool last_page = (p + 1 == active_pages);
        const bool is_remote = (page_end <= start_pos - rel_extent);
        const auto& raw = pool.raw_page(static_cast<size_t>(p));
        const int32_t params_buf[] = {
            t_len, num_q_heads, num_kv_heads, start_pos, page_start, valid_rows, rel_extent
        };
        Array params(params_buf, {7}, mx::int32);
        const mx::Shape state_ml = last_page ? mx::Shape{1} : mx::Shape{t_len, num_q_heads};
        const mx::Shape state_acc = last_page ? mx::Shape{1} : mx::Shape{t_len, num_q_heads, head_dim};
        const mx::Shape out_shape = last_page ? mx::Shape{t_len, num_q_heads, head_dim} : mx::Shape{1};
        auto outs = kernel(
            {q, r, sink, rel_proj_t, raw.k, raw.v, m_cur, l_cur, acc_cur, params},
            {state_ml, state_ml, state_acc, out_shape},
            {mx::float32, mx::float32, mx::float32, mx::bfloat16},
            {32, gqa_ratio * num_kv_heads, t_len}, {32, gqa_ratio, 1},
            {{"HEAD_DIM", head_dim}, {"D_REL", d_rel}, {"GQA_RATIO", gqa_ratio},
             {"FIRST_PAGE", first_page}, {"HAS_REL_BIAS", !is_remote}, {"FINALIZE", last_page}},
            std::nullopt, false, {});
        if (last_page) return outs[3];
        m_cur = outs[0];
        l_cur = outs[1];
        acc_cur = outs[2];
    }
    return mx::zeros({t_len, num_q_heads, head_dim}, mx::bfloat16);
}

Array ref_mtp_noncausal(const Array& q,
                           const std::vector<std::pair<Array, Array>>& kv_chunks,
                           int num_q_heads, int num_kv_heads, int head_dim) {
    const int b_len = q.shape(0);
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int q_rows = gqa_ratio * b_len;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    Array q_f = mx::reshape(
        mx::transpose(mx::reshape(mx::astype(q, mx::float32), {b_len, num_kv_heads, gqa_ratio, head_dim}),
                      {1, 2, 0, 3}),
        {num_kv_heads, q_rows, head_dim});
    Array m_run = mx::full({num_kv_heads, q_rows, 1}, -1e30f, mx::float32);
    Array l_run = mx::zeros({num_kv_heads, q_rows, 1}, mx::float32);
    Array acc = mx::zeros({num_kv_heads, q_rows, head_dim}, mx::float32);
    for (const auto& [k_chunk, v_chunk] : kv_chunks) {
        if (k_chunk.shape(0) <= 0) continue;
        Array k_h = mx::transpose(mx::astype(k_chunk, mx::float32), {1, 0, 2});
        Array v_h = mx::transpose(mx::astype(v_chunk, mx::float32), {1, 0, 2});
        Array scores = mx::matmul(q_f, mx::transpose(k_h, {0, 2, 1})) * Array(scale, mx::float32);
        Array m_blk = mx::max(scores, -1, true);
        Array m_new = mx::maximum(m_run, m_blk);
        Array alpha = mx::exp(m_run - m_new);
        Array probs = mx::exp(scores - m_new);
        l_run = l_run * alpha + mx::sum(probs, -1, true);
        acc = acc * alpha + mx::matmul(probs, v_h);
        m_run = m_new;
    }
    Array out = acc / mx::maximum(l_run, Array(1e-20f, mx::float32));
    Array out_4d = mx::transpose(mx::reshape(out, {num_kv_heads, gqa_ratio, b_len, head_dim}), {2, 0, 1, 3});
    return mx::astype(mx::reshape(out_4d, {b_len, num_q_heads, head_dim}), mx::bfloat16);
}

// ---------------------------------------------------------------------------
// Correctness & 0-ULP Tests (real Inkling-2-Mini geometry)
// ---------------------------------------------------------------------------

void test_swa_1040_real_geometry() {
    std::mt19937 rng(1001);
    const int num_q = 24;
    const int num_kv = 8;
    const int hd = 128;
    const int d_rel = 16;
    const int window = 1024;
    const int rel_extent = 1024;
    const int total = 2048;

    Array q_all = rand_bf16({total, num_q, hd}, rng, 0.25f);
    Array k_all = rand_bf16({total, num_kv, hd}, rng, 0.25f);
    Array v_all = rand_bf16({total, num_kv, hd}, rng, 0.25f);
    Array r_all = rand_bf16({total, num_q, d_rel}, rng, 0.25f);
    Array s_all = rand_bf16({total, num_q}, rng, 0.3f);
    Array rel_proj_t = rand_bf16({rel_extent, d_rel}, rng, 0.15f);

    // Uncorrupted full-capacity ring for true causal SWA reference across all 2048 tokens.
    SwaRingKvCache ref_ring(num_kv, hd, window, total);
    ref_ring.append(k_all, v_all);

    // Production 1040-slot ring populated through pos = 1043 (1044 tokens: 1024 window + 20 wrapped).
    const int verify_end = 1044;
    SwaRingKvCache ring(num_kv, hd, window, 16);
    ring.append(mx::slice(k_all, {0, 0, 0}, {verify_end, num_kv, hd}),
                mx::slice(v_all, {0, 0, 0}, {verify_end, num_kv, hd}));

    // 1. Verify (q_len = 8) across ring wraparound (pos = 1036..1043) vs W=1 and uncorrupted ref.
    const int v_pos = 1036;
    Array q_ver = mx::slice(q_all, {v_pos, 0, 0}, {v_pos + 8, num_q, hd});
    Array r_ver = mx::slice(r_all, {v_pos, 0, 0}, {v_pos + 8, num_q, d_rel});
    Array s_ver = mx::slice(s_all, {v_pos, 0}, {v_pos + 8, num_q});

    Array out_ver = inkling2_swa_attention_metal(
        q_ver, r_ver, s_ver, rel_proj_t, ring, v_pos, window, rel_extent, hd, d_rel);
    Array ref_ver = ref_swa_attention(
        q_ver, r_ver, s_ver, rel_proj_t, ref_ring, v_pos, window, rel_extent, hd, d_rel);
    const float diff_ver = max_abs_diff(out_ver, ref_ver);
    check(diff_ver < 1e-4f, "SWA-1040 verify max_abs_diff >= 1e-4: " + std::to_string(diff_ver));

    std::vector<Array> w1_rows;
    for (int i = 0; i < 8; ++i) {
        w1_rows.push_back(inkling2_swa_attention_metal(
            mx::slice(q_ver, {i, 0, 0}, {i + 1, num_q, hd}),
            mx::slice(r_ver, {i, 0, 0}, {i + 1, num_q, d_rel}),
            mx::slice(s_ver, {i, 0}, {i + 1, num_q}),
            rel_proj_t, ring, v_pos + i, window, rel_extent, hd, d_rel));
    }
    check(bits_equal(out_ver, mx::concatenate(w1_rows, 0)),
          "SWA-1040 Verify (q=8) vs W=1 must match at 0 ULP");

    // 1b. Verify (q_len = 8) straddling the 256-row Split-K boundary (pos = 252..259) vs W=1 (0 ULP).
    {
        SwaRingKvCache ring_256(num_kv, hd, window, 16);
        ring_256.append(mx::slice(k_all, {0, 0, 0}, {260, num_kv, hd}),
                        mx::slice(v_all, {0, 0, 0}, {260, num_kv, hd}));
        Array q_252 = mx::slice(q_all, {252, 0, 0}, {260, num_q, hd});
        Array r_252 = mx::slice(r_all, {252, 0, 0}, {260, num_q, d_rel});
        Array s_252 = mx::slice(s_all, {252, 0}, {260, num_q});
        Array out_252 = inkling2_swa_attention_metal(
            q_252, r_252, s_252, rel_proj_t, ring_256, 252, window, rel_extent, hd, d_rel);
        std::vector<Array> w1_252;
        for (int i = 0; i < 8; ++i) {
            w1_252.push_back(inkling2_swa_attention_metal(
                mx::slice(q_252, {i, 0, 0}, {i + 1, num_q, hd}),
                mx::slice(r_252, {i, 0, 0}, {i + 1, num_q, d_rel}),
                mx::slice(s_252, {i, 0}, {i + 1, num_q}),
                rel_proj_t, ring_256, 252 + i, window, rel_extent, hd, d_rel));
        }
        check(bits_equal(out_252, mx::concatenate(w1_252, 0)),
              "SWA-1040 Verify crossing pos=256 (splits=1 vs splits=2) must match W=1 at 0 ULP");
    }

    // 2. Multi-lane W=4 batched SWA decode mixing splits=1 (pos=100,255) and splits>=2 (256,1039) vs W=1 (0 ULP).
    std::vector<SwaRingKvCache> rings;
    std::vector<int> pos_vec = {100, 255, 256, 1039};
    std::vector<Array> qb, rb, sb, w1b;
    for (int i = 0; i < 4; ++i) {
        rings.emplace_back(num_kv, hd, window, 16);
        const int len = pos_vec[static_cast<size_t>(i)] + 1;
        rings.back().append(mx::slice(k_all, {0, 0, 0}, {len, num_kv, hd}),
                            mx::slice(v_all, {0, 0, 0}, {len, num_kv, hd}));
        Array qi = mx::slice(q_all, {pos_vec[static_cast<size_t>(i)], 0, 0},
                             {pos_vec[static_cast<size_t>(i)] + 1, num_q, hd});
        Array ri = mx::slice(r_all, {pos_vec[static_cast<size_t>(i)], 0, 0},
                             {pos_vec[static_cast<size_t>(i)] + 1, num_q, d_rel});
        Array si = mx::slice(s_all, {pos_vec[static_cast<size_t>(i)], 0},
                             {pos_vec[static_cast<size_t>(i)] + 1, num_q});
        qb.push_back(qi);
        rb.push_back(ri);
        sb.push_back(si);
        w1b.push_back(inkling2_swa_attention_decode(
            qi, ri, si, rel_proj_t, rings.back(),
            pos_vec[static_cast<size_t>(i)], window, rel_extent, hd, d_rel));
    }
    std::vector<const SwaRingKvCache*> ring_ptrs = {&rings[0], &rings[1], &rings[2], &rings[3]};
    Array out_w4 = inkling2_swa_attention_batch(
        mx::concatenate(qb, 0), mx::concatenate(rb, 0), mx::concatenate(sb, 0),
        rel_proj_t, ring_ptrs, pos_vec, window, rel_extent, hd, d_rel);
    check(bits_equal(out_w4, mx::concatenate(w1b, 0)),
          "SWA-1040 W=4 batched decode (mixed splits=1/5) vs W=1 must match at 0 ULP");

    // 3. Linear SWA FlashAttention Prefill exceeding ring slack (chunk 1: 0..1023, chunk 2: 1024..2047)
    //    plus crossing ring_cap (start_pos = 996, len = 64) vs uncorrupted causal reference.
    SwaRingKvCache chunk_ring(num_kv, hd, window, 16);
    chunk_ring.append(mx::slice(k_all, {0, 0, 0}, {1024, num_kv, hd}),
                      mx::slice(v_all, {0, 0, 0}, {1024, num_kv, hd}));
    auto [hk2, hv2] = chunk_ring.read_window(1024);
    Array k_c2 = mx::slice(k_all, {1024, 0, 0}, {2048, num_kv, hd});
    Array v_c2 = mx::slice(v_all, {1024, 0, 0}, {2048, num_kv, hd});
    Array k_lin2 = mx::concatenate({hk2, k_c2}, 0);
    Array v_lin2 = mx::concatenate({hv2, v_c2}, 0);
    Array q_c2 = mx::slice(q_all, {1024, 0, 0}, {2048, num_q, hd});
    Array r_c2 = mx::slice(r_all, {1024, 0, 0}, {2048, num_q, d_rel});
    Array s_c2 = mx::slice(s_all, {1024, 0}, {2048, num_q});
    Array out_c2 = inkling2_swa_attention_linear(
        q_c2, r_c2, s_c2, rel_proj_t, k_lin2, v_lin2,
        1024, 1024 - hk2.shape(0), window, rel_extent, hd, d_rel);
    Array ref_c2 = ref_swa_attention(
        q_c2, r_c2, s_c2, rel_proj_t, ref_ring, 1024, window, rel_extent, hd, d_rel);
    Array finite_c2 = mx::all(mx::isfinite(out_c2));
    mx::eval(finite_c2);
    check(finite_c2.item<bool>(), "SWA-1040 chunk-2 linear prefill output must be finite");
    const float diff_c2 = max_abs_diff(out_c2, ref_c2);
    check(diff_c2 < 2e-3f, "SWA-1040 chunk-2 (1024..2047) prefill max_abs_diff >= 2e-3: " + std::to_string(diff_c2));

    SwaRingKvCache wrap_ring(num_kv, hd, window, 16);
    wrap_ring.append(mx::slice(k_all, {0, 0, 0}, {996, num_kv, hd}),
                     mx::slice(v_all, {0, 0, 0}, {996, num_kv, hd}));
    auto [hkw, hvw] = wrap_ring.read_window(996);
    const int p_pos = 996;
    const int p_len = 64;
    Array q_pf = mx::slice(q_all, {p_pos, 0, 0}, {p_pos + p_len, num_q, hd});
    Array r_pf = mx::slice(r_all, {p_pos, 0, 0}, {p_pos + p_len, num_q, d_rel});
    Array s_pf = mx::slice(s_all, {p_pos, 0}, {p_pos + p_len, num_q});
    Array k_linw = mx::concatenate({hkw, mx::slice(k_all, {p_pos, 0, 0}, {p_pos + p_len, num_kv, hd})}, 0);
    Array v_linw = mx::concatenate({hvw, mx::slice(v_all, {p_pos, 0, 0}, {p_pos + p_len, num_kv, hd})}, 0);
    Array out_pf = inkling2_swa_attention_linear(
        q_pf, r_pf, s_pf, rel_proj_t, k_linw, v_linw,
        p_pos, p_pos - hkw.shape(0), window, rel_extent, hd, d_rel);
    Array ref_pf = ref_swa_attention(
        q_pf, r_pf, s_pf, rel_proj_t, ref_ring, p_pos, window, rel_extent, hd, d_rel);
    Array finite = mx::all(mx::isfinite(out_pf));
    mx::eval(finite);
    check(finite.item<bool>(), "SWA-1040 prefill output must be finite");
    const float diff_pf = max_abs_diff(out_pf, ref_pf);
    check(diff_pf < 2e-3f, "SWA-1040 prefill max_abs_diff >= 2e-3: " + std::to_string(diff_pf));

    std::cout << "PASS: swa_1040_real_geometry (verify_diff=" << diff_ver
              << " prefill_diff=" << diff_pf << " chunk2_diff=" << diff_c2
              << " w4_0ulp=1 cross256_0ulp=1)\n";
}

void test_prefill_v_tail_nan_regression() {
    std::mt19937 rng(4004);
    const int num_q = 24;
    const int num_kv = 8;
    const int hd = 128;
    const int d_rel = 16;
    const int rel_extent = 1024;
    const int window = 1024;

    Array rel_proj_t = rand_bf16({rel_extent, d_rel}, rng, 0.15f);
    Array dummy = mx::zeros({1}, mx::float32);

    // 1. Direct V-tail NaN sweep across partial and exact-32/64 tile extents.
    float worst_step_diff = 0.0f;
    for (int step : {1, 15, 16, 17, 31, 32, 33, 48, 63, 64}) {
        const int sp = std::max(0, step - 16);
        const int q_len = std::min(16, step);
        Array q = rand_bf16({q_len, num_q, hd}, rng, 0.2f);
        Array r = rand_bf16({q_len, num_q, d_rel}, rng, 0.2f);
        Array sink = rand_bf16({q_len, num_q}, rng, 0.3f);
        Array k_ok = rand_bf16({step, num_kv, hd}, rng, 0.2f);
        Array v_ok = rand_bf16({step, num_kv, hd}, rng, 0.2f);
        Array nan_tail = mx::full({64 - step, num_kv, hd},
                                  std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
        Array k_buf = (step < 64) ? mx::concatenate({k_ok, nan_tail}, 0) : k_ok;
        Array v_buf = (step < 64) ? mx::concatenate({v_ok, nan_tail}, 0) : v_ok;
        mx::eval({q, r, sink, k_buf, v_buf});

        Array out = attn_prefill_detail::prefill_flash_step_metal(
            q, r, sink, rel_proj_t, k_buf, v_buf, dummy, dummy, dummy,
            sp, 0, step, 0, window, rel_extent, d_rel, num_q / num_kv,
            false, true, true, true)[3];
        Array fin = mx::all(mx::isfinite(out));
        mx::eval({out, fin});
        check(fin.item<bool>(), "prefill V-tail NaN leaked at step=" + std::to_string(step));

        SwaRingKvCache ref_ring(num_kv, hd, window, 16);
        ref_ring.append(k_ok, v_ok);
        Array ref = ref_swa_attention(q, r, sink, rel_proj_t, ref_ring, sp, window, rel_extent, hd, d_rel);
        const float d = max_abs_diff(out, ref);
        worst_step_diff = std::max(worst_step_diff, d);
        check(d < 2e-3f, "prefill V-tail accuracy diff >= 2e-3 at step=" +
                             std::to_string(step) + ": " + std::to_string(d));
    }

    // 2. Recycled Metal buffer pool NaN-poison sweep across short/medium lengths (including 32, 33, 39).
    {
        std::vector<Array> poison;
        for (int n : {16, 24, 32, 33, 39, 40, 48, 64, 128}) {
            Array a = mx::full({n, num_kv, hd}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
            Array b = mx::full({n, num_q, hd}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
            mx::eval({a, b});
            poison.push_back(std::move(a));
            poison.push_back(std::move(b));
        }
        poison.clear();
        mx::synchronize();

        float worst_seq_diff = 0.0f;
        for (int seq_q : {17, 24, 31, 32, 33, 39, 43, 64, 65}) {
            Array q = rand_bf16({seq_q, num_q, hd}, rng, 0.2f);
            Array k = rand_bf16({seq_q, num_kv, hd}, rng, 0.2f);
            Array v = rand_bf16({seq_q, num_kv, hd}, rng, 0.2f);
            Array r = rand_bf16({seq_q, num_q, d_rel}, rng, 0.2f);
            Array sink = rand_bf16({seq_q, num_q}, rng, 0.3f);
            mx::eval({q, k, v, r, sink});

            Array out = inkling2_swa_attention_linear(
                q, r, sink, rel_proj_t, k, v, 0, 0, window, rel_extent, hd, d_rel);
            Array fin = mx::all(mx::isfinite(out));
            mx::eval({out, fin});
            check(fin.item<bool>(), "recycled-pool NaN leaked at seq_q=" + std::to_string(seq_q));

            SwaRingKvCache ref_ring(num_kv, hd, window, 16);
            ref_ring.append(k, v);
            Array ref = ref_swa_attention(q, r, sink, rel_proj_t, ref_ring, 0, window, rel_extent, hd, d_rel);
            const float d = max_abs_diff(out, ref);
            worst_seq_diff = std::max(worst_seq_diff, d);
            check(d < 2e-3f, "recycled-pool prefill accuracy diff >= 2e-3 at seq_q=" +
                                 std::to_string(seq_q) + ": " + std::to_string(d));
        }
        std::cout << "PASS: prefill_v_tail_nan_regression (worst_step_diff=" << worst_step_diff
                  << " worst_seq_diff=" << worst_seq_diff << ")\n";
    }
}

void test_global_prefill_relative_tile_boundary() {
    if (!mx::metal::is_nax_available()) return;
    constexpr int heads = 24, kv_heads = 8, hd = 128, d_rel = 16;
    constexpr int rel_extent = 1024, last_full_key = 63;
    const auto rel = mx::slice_update(
        mx::zeros({rel_extent, d_rel}, mx::bfloat16), mx::full({1, d_rel}, 0.25f, mx::bfloat16),
        {rel_extent - 1, 0}, {rel_extent, d_rel});
    const auto dummy = mx::zeros({1}, mx::float32);

    for (int q_len : {15, 16}) {
        const auto q = mx::zeros({q_len, heads, hd}, mx::bfloat16);
        const auto r = mx::ones({q_len, heads, d_rel}, mx::bfloat16);
        const auto sink = mx::zeros({q_len, heads}, mx::bfloat16);
        for (int distance : {rel_extent - 1, rel_extent, rel_extent + 1}) {
            const int valid = distance > rel_extent ? 97 : 96;
            const auto poison = mx::full({128 - valid, kv_heads, hd},
                                         std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
            const auto zeros = mx::zeros({valid, kv_heads, hd}, mx::bfloat16);
            const auto k = mx::concatenate({zeros, poison}, 0);
            const auto v = mx::concatenate({mx::slice_update(
                zeros, mx::ones({1, kv_heads, hd}, mx::bfloat16),
                {last_full_key, 0, 0}, {last_full_key + 1, kv_heads, hd}), poison}, 0);
            const int start = last_full_key + distance;
            const auto run = [&](int window) {
                return attn_prefill_detail::prefill_flash_step_metal(
                    q, r, sink, rel, k, v, dummy, dummy, dummy,
                    start, 0, valid, 0, window, rel_extent, d_rel, heads / kv_heads,
                    false, true, true, true)[3];
            };
            const auto out = run(0);
            // The window includes every causal key and forces the masked path.
            const auto masked = run(start + q_len);
            const auto label = " at distance=" + std::to_string(distance) + " q=" + std::to_string(q_len);
            check(mx::all(mx::isfinite(out)).item<bool>(), "poisoned global prefill tail" + label);
            check(bits_equal(out, masked), "global prefill differs from masked path" + label);
            // Only key 63 has a nonzero value, so boosting that key raises the first output.
            const float first = mx::astype(mx::slice(out, {0, 0, 0}, {1, 1, 1}), mx::float32).item<float>();
            check((first > 0.125f) == (distance == rel_extent - 1), "wrong relative bias boundary" + label);
        }
    }
    std::cout << "PASS: global_prefill_relative_tile_boundary (max_ulp=0)\n";
}

void test_prefill_window_specialization() {
    if (!mx::metal::is_nax_available()) return;
    constexpr int rows = 16, heads = 24, kv_heads = 8, hd = 128, d_rel = 16;
    constexpr int window = kDefaultSwaWindow, extent = 1024, start = kDefaultSwaRingCapacity - 2;
    constexpr int lin_base = start - window, spike = 512;
    static_assert(lin_base == start + rows - kDefaultSwaRingCapacity);
    const auto q = mx::zeros({rows, heads, hd}, mx::bfloat16);
    const auto r = mx::ones({rows, heads, d_rel}, mx::bfloat16);
    const auto sink = mx::zeros({rows, heads}, mx::bfloat16);
    const auto rel = mx::slice_update(
        mx::zeros({extent, d_rel}, mx::bfloat16), mx::full({1, d_rel}, 0.25f, mx::bfloat16),
        {extent - 1, 0}, {extent, d_rel});

    const auto k = mx::zeros({start + rows, kv_heads, hd}, mx::bfloat16);
    const auto v = mx::slice_update(
        mx::ones(k.shape(), mx::bfloat16), mx::full({1, kv_heads, hd}, spike, mx::bfloat16),
        {lin_base, 0, 0}, {lin_base + 1, kv_heads, hd});
    SwaRingKvCache ring(kv_heads, hd, window, kDefaultSwaRingSlack);
    ring.append(k, v);
    const auto k_lin = mx::slice(k, {lin_base, 0, 0}, {start + rows, kv_heads, hd});
    const auto v_lin = mx::slice(v, {lin_base, 0, 0}, {start + rows, kv_heads, hd});

    // The ring retains the spike at lin_base. Positive windows exclude it.
    // Use zero relative weights so each visible key and the sink have weight one.
    const auto no_rel = mx::zeros(rel.shape(), mx::bfloat16);
    const auto visible = mx::reshape(mx::arange(rows, mx::float32) + float(window + 1), {rows, 1, 1});
    const auto unlimited = mx::astype(
        mx::broadcast_to((visible + float(spike - 1)) / (visible + 1.0f), q.shape()), mx::bfloat16);
    for (int width : {0, window, 17, window, 0}) {
        const auto linear = inkling2_swa_attention_linear_prefill(
            q, r, sink, no_rel, k_lin, v_lin, start, lin_base, width, extent, d_rel);
        const auto expected = width == 0 ? unlimited : mx::full(
            q.shape(), float(width) / float(width + 1), mx::bfloat16);
        const auto label = " at window width " + std::to_string(width);
        check(bits_equal(linear, expected), "linear prefill used the wrong window" + label);
        if (width > 0) {
            const auto wrapped = inkling2_swa_attention_prefill(
                q, r, sink, no_rel, ring, start, width, extent, d_rel);
            check(bits_equal(wrapped, expected), "ring prefill used the wrong window" + label);
        }
    }

    // The first K64 tile is distant while the second tile still has relative bias.
    constexpr int page_rows = 1088, total = page_rows + rows;
    static_assert(page_rows - 63 >= extent && page_rows - 127 < extent);
    const auto history_k = mx::zeros({page_rows, kv_heads, hd}, mx::bfloat16);
    const auto tail = mx::zeros({rows, kv_heads, hd}, mx::bfloat16);
    PagedKvPool pool(kv_heads, hd, page_rows, page_rows * 2);
    pool.append(history_k, mx::ones(history_k.shape(), mx::bfloat16));
    pool.append(tail, tail);
    check(pool.page_count() == 2 && pool.page_valid_rows(0, total) == page_rows &&
          pool.page_valid_rows(1, total) == rows, "unexpected global prefill page layout");
    const auto dummy = mx::zeros({1}, mx::float32);
    const auto first = [&](int width) {
        const auto& page = pool.raw_page(0);
        return attn_prefill_detail::prefill_flash_step_metal(
            q, r, sink, rel, page.k, page.v, dummy, dummy, dummy,
            page_rows, 0, page_rows, 0, width, extent, d_rel, heads / kv_heads,
            false, true, true, false);
    };
    const auto state = first(0);
    // This window covers every causal key and forces the original masked path.
    const auto masked = first(total);
    check(mx::min(masked[0]).item<float>() > 0.0f, "first page missed the near relative bias");
    check(bits_equal(state[0], masked[0]) && bits_equal(state[1], masked[1]) &&
          bits_equal(state[2], masked[2]), "global prefill changed the first page's state");

    const auto& last = pool.raw_page(1);
    const auto expected = attn_prefill_detail::prefill_flash_step_metal(
        q, r, sink, rel, last.k, last.v, masked[0], masked[1], masked[2],
        page_rows, page_rows, rows, 0, total, extent, d_rel, heads / kv_heads,
        false, false, true, true)[3];
    const auto global = inkling2_global_attention_prefill(
        q, r, sink, rel, pool, page_rows, total, extent, d_rel);
    check(bits_equal(global, expected), "global prefill changed the final output");
    // The last page contains only zero values. Losing the carry would make the output zero.
    check(mx::min(mx::astype(global, mx::float32)).item<float>() > 0.5f,
          "global prefill lost the first page's state");
    std::cout << "PASS: prefill_window_specialization (max_ulp=0)\n";
}

void test_global_prefill_remote_batch_0ulp() {
    std::mt19937 rng(4096);
    constexpr int num_q = 24;
    constexpr int num_kv = 8;
    constexpr int hd = 128;
    constexpr int d_rel = 16;
    constexpr int rel_extent = 1024;
    const Array rel_proj_t = rand_bf16({rel_extent, d_rel}, rng, 0.2f);

    // Page counts exercising odd/even remote pairs, near/remote rel_extent boundaries,
    // non-64-aligned page_rows, partial q_len, and qk32/qk64 tail steps (31, 32, 33).
    struct Case {
        int page_rows;
        int total_len;
        int seq_q;
        int start_pos;
    };
    const std::vector<Case> cases = {
        {256, 256 * 5 + 37, 17, 256 * 5 + 37 - 17},               // 1 remote page + near pages
        {256, 256 * 10 + 19, 31, 256 * 10 + 19 - 31},             // even remote pairs (6) + near pages
        {256, 256 * 11 + 33, 33, 256 * 11 + 33 - 33},             // odd remote pages (7 = 3*2 + 1) + near pages
        {300, 300 * 7 + 45, 24, 300 * 7 + 45 - 24},               // non-64-multiple page_rows (300 % 64 = 44)
        {256, 256 + 31, 19, 256 + 31 + rel_extent + 64},          // first-pair finalize, tail step=31 (qk32)
        {256, 256 + 32, 19, 256 + 32 + rel_extent + 64},          // first-pair finalize, tail step=32 (qk32)
        {256, 256 + 33, 19, 256 + 33 + rel_extent + 64},          // first-pair finalize, tail step=33 (qk64)
        {256, 3 * 256 + 32, 21, 3 * 256 + 32 + rel_extent + 64},  // carry-in second pair finalize, tail step=32 (qk32)
        {256, 256 * 5 + 45, 21, 256 * 5 + 45 + rel_extent + 64},  // odd remote-only finalize (2*2 + 1)
        // Exact rel_extent boundary on second page's last key (key 511):
        // distance == rel_extent (remote pair) vs rel_extent - 1 (second page has relative bias).
        {256, 256 * 2 + rel_extent + 16, 16, 256 * 2 - 1 + rel_extent},
        {256, 256 * 2 + rel_extent + 15, 16, 256 * 2 - 1 + rel_extent - 1},
    };

    std::vector<bool> backends{false};
    if (mx::metal::is_nax_available()) {
        backends.push_back(true);
    }

    for (const auto& tc : cases) {
        PagedKvPool pool(num_kv, hd, tc.page_rows, tc.total_len + tc.page_rows);
        for (int off = 0; off < tc.total_len; off += tc.page_rows) {
            const int n = std::min(tc.page_rows, tc.total_len - off);
            pool.append(rand_bf16({n, num_kv, hd}, rng, 0.25f),
                        rand_bf16({n, num_kv, hd}, rng, 0.25f));
        }
        // Poison the unused tail of the final page with NaN to prove unread tail safety.
        const int rem_tail = tc.page_rows - (tc.total_len % tc.page_rows);
        if (rem_tail > 0 && rem_tail < tc.page_rows) {
            const Array nan_tail = mx::full({rem_tail, num_kv, hd},
                                            std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
            pool.append(nan_tail, nan_tail);
        }
        const Array q = rand_bf16({tc.seq_q, num_q, hd}, rng, 0.25f);
        const Array r = rand_bf16({tc.seq_q, num_q, d_rel}, rng, 0.2f);
        const Array sink = rand_bf16({tc.seq_q, num_q}, rng, 0.3f);
        mx::eval({q, r, sink});

        for (bool use_nax : backends) {
            const Array ref = inkling2_global_attention_prefill(
                q, r, sink, rel_proj_t, pool, tc.start_pos, tc.total_len, rel_extent, d_rel, 1, use_nax);
            const Array got = inkling2_global_attention_prefill(
                q, r, sink, rel_proj_t, pool, tc.start_pos, tc.total_len, rel_extent, d_rel, 2, use_nax);
            const std::string label =
                std::string(use_nax ? "nax " : "simd ") +
                "page_rows=" + std::to_string(tc.page_rows) +
                " total=" + std::to_string(tc.total_len) +
                " start_pos=" + std::to_string(tc.start_pos) +
                " seq_q=" + std::to_string(tc.seq_q);
            check(mx::all(mx::isfinite(got)).item<bool>(), "batched remote prefill NaN: " + label);
            check(bits_equal(got, ref), "batched remote prefill broke 0-ULP: " + label);
        }
    }
    std::cout << "PASS: global_prefill_remote_batch_0ulp (max_ulp=0, backends="
              << (backends.size() == 2 ? "simd+nax" : "simd") << ")\n";
}

void test_global_prefill_pipe_gate_and_0ulp() {
    using namespace attn_prefill_detail;
    constexpr const char* kPipeEnv = "VESPERFORGE_INKLING2_GLOBAL_PREFILL_PIPE";
    constexpr uint64_t kGiB = 1ULL << 30;
    constexpr uint64_t kMiB = 1ULL << 20;
    constexpr int num_q = 24;
    constexpr int num_kv = 8;
    constexpr int hd = 128;
    constexpr int d_rel = 16;
    constexpr int rel_extent = 1024;

    // 1. Tri-state env switch x working-set tier x t_len stride boundary matrix.
    const std::array<std::pair<const char*, int>, 5> env_modes{{
        {"0", 0}, {"1", 1}, {nullptr, -1}, {"auto", -1}, {"other", -1},
    }};
    for (const auto& [env_val, expected_mode] : env_modes) {
        EnvGuard guard(kPipeEnv, env_val);
        check(global_prefill_pipe_mode() == expected_mode, "global_prefill_pipe_mode mismatch");
    }

    const std::array<uint64_t, 8> working_sets{
        0ULL,
        16ULL * kGiB,
        static_cast<uint64_t>(35.9 * static_cast<double>(kGiB)),
        36ULL * kGiB,
        48ULL * kGiB,
        static_cast<uint64_t>(63.9 * static_cast<double>(kGiB)),
        64ULL * kGiB,
        256ULL * kGiB,
    };
    const std::array<int, 6> t_lens{128, 256, 512, 1024, 2048, 4096};
    const std::array<int, 3> modes{-1, 0, 1};

    for (uint64_t ws : working_sets) {
        const uint64_t expected_budget =
            ws < (36ULL * kGiB) ? (48ULL * kMiB)
            : (ws < (64ULL * kGiB) ? (128ULL * kMiB) : (256ULL * kMiB));
        check(global_prefill_pipe_budget_bytes(ws) == expected_budget,
              "global_prefill_pipe_budget_bytes mismatch for ws=" + std::to_string(ws));
        for (int t_len : t_lens) {
            for (int mode : modes) {
                // active_pages <= 2 always returns 0.
                check(global_prefill_pipe_stride(t_len, num_q, 1, mode, ws) == 0,
                      "active_pages=1 must return stride 0");
                check(global_prefill_pipe_stride(t_len, num_q, 2, mode, ws) == 0,
                      "active_pages=2 must return stride 0");

                const int got = global_prefill_pipe_stride(t_len, num_q, 16, mode, ws);
                int expected = 0;
                if (mode == 0 || t_len < 256) {
                    expected = 0;
                } else if (mode == 1) {
                    expected = 1;
                } else {
                    const uint64_t state_bytes =
                        static_cast<uint64_t>(t_len) * static_cast<uint64_t>(num_q) *
                        130ULL * sizeof(float);
                    expected = static_cast<int>(
                        std::clamp<uint64_t>(expected_budget / state_bytes, 1ULL, 32ULL));
                }
                check(got == expected,
                      "global_prefill_pipe_stride mismatch ws=" + std::to_string(ws) +
                          " t_len=" + std::to_string(t_len) + " mode=" + std::to_string(mode) +
                          " got=" + std::to_string(got) + " expected=" + std::to_string(expected));
            }
        }
    }

    // 2. Dynamic in-process switching (=1 / auto / =0) with submission/fence counts,
    //    NaN-poisoned tail page, max_remote_batch in {1, 2}, and simd/nax backends.
    std::mt19937 rng(6580);
    constexpr int page_rows = 256;
    constexpr int active_pages = 16;
    constexpr int valid_tail_rows = 173;
    constexpr int total_len = (active_pages - 1) * page_rows + valid_tail_rows;
    constexpr int t_len = 512;
    constexpr int start_pos = total_len - t_len;

    const Array rel_proj_t = rand_bf16({rel_extent, d_rel}, rng, 0.2f);
    PagedKvPool pool(num_kv, hd, page_rows, active_pages * page_rows);
    for (int p = 0; p < active_pages; ++p) {
        const int rows = (p + 1 == active_pages) ? valid_tail_rows : page_rows;
        pool.append(rand_bf16({rows, num_kv, hd}, rng, 0.25f),
                    rand_bf16({rows, num_kv, hd}, rng, 0.25f));
    }
    const int poison_rows = page_rows - valid_tail_rows;
    const Array nan_tail = mx::full(
        {poison_rows, num_kv, hd}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
    pool.append(nan_tail, nan_tail);

    const Array q = rand_bf16({t_len, num_q, hd}, rng, 0.25f);
    const Array r = rand_bf16({t_len, num_q, d_rel}, rng, 0.2f);
    const Array sink = rand_bf16({t_len, num_q}, rng, 0.3f);
    mx::eval({q, r, sink, rel_proj_t});

    std::vector<bool> backends{false};
    if (mx::metal::is_nax_available()) {
        backends.push_back(true);
    }

    const uint64_t host_ws = global_prefill_pipe_working_set_bytes();
    const int auto_stride = global_prefill_pipe_stride(t_len, num_q, active_pages, -1, host_ws);

    auto count_non_last_steps = [&](int max_remote_batch) -> int {
        int steps = 0;
        int p = 0;
        const int clamped_len = std::min(total_len, start_pos + t_len);
        while (p < active_pages) {
            const int page_start = p * page_rows;
            const int valid_rows = pool.page_valid_rows(static_cast<size_t>(p), clamped_len);
            const int page_end = page_start + valid_rows - 1;
            const bool is_remote = (page_end <= start_pos - rel_extent);
            if (is_remote && max_remote_batch >= 2 && p + 1 < active_pages) {
                const int np = p + 1;
                const int np_valid = pool.page_valid_rows(static_cast<size_t>(np), clamped_len);
                const int np_end = np * page_rows + np_valid - 1;
                if (np_end <= start_pos - rel_extent) {
                    if (p + 2 < active_pages) ++steps;
                    p += 2;
                    continue;
                }
            }
            if (p + 1 < active_pages) ++steps;
            ++p;
        }
        return steps;
    };

    for (bool use_nax : backends) {
        for (int max_remote_batch : {1, 2}) {
            const int non_last_steps = count_non_last_steps(max_remote_batch);
            const std::string tag =
                std::string(use_nax ? "nax " : "simd ") + "batch=" + std::to_string(max_remote_batch);

            auto run_mode = [&](const char* env_val, uint64_t& subs_out, uint64_t& fences_out) {
                EnvGuard guard(kPipeEnv, env_val);
                const uint64_t s0 = global_prefill_pipe_submissions;
                const uint64_t f0 = global_prefill_pipe_fences;
                Array out = inkling2_global_attention_prefill(
                    q, r, sink, rel_proj_t, pool, start_pos, total_len,
                    rel_extent, d_rel, max_remote_batch, use_nax);
                mx::eval(out);
                subs_out = global_prefill_pipe_submissions - s0;
                fences_out = global_prefill_pipe_fences - f0;
                return out;
            };

            uint64_t subs_1 = 0, fences_1 = 0;
            uint64_t subs_auto = 0, fences_auto = 0;
            uint64_t subs_0 = 0, fences_0 = 0;

            const Array out_1 = run_mode("1", subs_1, fences_1);
            const Array out_auto = run_mode(nullptr, subs_auto, fences_auto);
            const Array out_0 = run_mode("0", subs_0, fences_0);

            const uint64_t exp_subs_1 = static_cast<uint64_t>(non_last_steps);
            const uint64_t exp_subs_auto =
                auto_stride > 0 ? static_cast<uint64_t>(non_last_steps / auto_stride) : 0ULL;

            check(subs_1 == exp_subs_1 && fences_1 == exp_subs_1,
                  "PIPE=1 submission/fence count mismatch " + tag);
            check(subs_auto == exp_subs_auto && fences_auto == exp_subs_auto,
                  "PIPE=auto submission/fence count mismatch " + tag);
            check(subs_0 == 0 && fences_0 == 0,
                  "PIPE=0 must emit 0 submissions and 0 fences " + tag);

            check(mx::all(mx::isfinite(out_1)).item<bool>(), "PIPE=1 NaN " + tag);
            check(mx::all(mx::isfinite(out_auto)).item<bool>(), "PIPE=auto NaN " + tag);
            check(mx::all(mx::isfinite(out_0)).item<bool>(), "PIPE=0 NaN " + tag);
            check(bits_equal(out_auto, out_1), "PIPE=auto vs PIPE=1 broke 0-ULP " + tag);
            check(bits_equal(out_0, out_1), "PIPE=0 vs PIPE=1 broke 0-ULP " + tag);
        }
    }

    std::cout << "PASS: global_prefill_pipe_gate_and_0ulp (max_ulp=0, host_ws=" << host_ws
              << ", auto_stride_t512=" << auto_stride << ", backends="
              << (backends.size() == 2 ? "simd+nax" : "simd") << ")\n";
}

void test_global_prefill_alpha_skip_0ulp() {
    using namespace attn_prefill_detail;
    constexpr const char* kAlphaSkipEnv = "VESPERFORGE_INKLING2_PREFILL_ALPHA_SKIP";
    constexpr int num_q = 24;
    constexpr int num_kv = 8;
    constexpr int hd = 128;
    constexpr int d_rel = 16;
    constexpr int rel_extent = 1024;
    constexpr int window = kDefaultSwaWindow;

    // 1. Environment switch parsing.
    const std::array<std::pair<const char*, bool>, 4> env_cases{{
        {"0", false}, {"1", true}, {nullptr, true}, {"auto", true},
    }};
    for (const auto& [env_val, expected] : env_cases) {
        EnvGuard guard(kAlphaSkipEnv, env_val);
        check(prefill_alpha_skip_enabled() == expected, "prefill_alpha_skip_enabled mismatch");
    }

    if (!mx::metal::is_nax_available()) {
        std::cout << "PASS: global_prefill_alpha_skip_0ulp (env only, no NAX)\n";
        return;
    }

    std::mt19937 rng(4242);
    const Array rel_proj_t = rand_bf16({rel_extent, d_rel}, rng, 0.2f);
    const Array dummy = mx::zeros({1}, mx::float32);

    // 2. 99% alpha==1 long chain across remote 2-page and single-page paths
    //    (exercising FIRST_PAGE=true/false and FINALIZE=true/false).
    {
        constexpr int page_rows = 256;
        constexpr int num_pages = 8;
        constexpr int total_len = page_rows * num_pages;
        constexpr int seq_q = 33;
        constexpr int start_pos = total_len + rel_extent + 64;

        PagedKvPool pool(num_kv, hd, page_rows, total_len + page_rows);
        for (int p = 0; p < num_pages; ++p) {
            Array k = rand_bf16({page_rows, num_kv, hd}, rng, 0.2f);
            if (p == 0) {
                k = mx::slice_update(k, mx::full({64, num_kv, hd}, 2.0f, mx::bfloat16),
                                     {0, 0, 0}, {64, num_kv, hd});
            }
            Array v = rand_bf16({page_rows, num_kv, hd}, rng, 0.25f);
            pool.append(k, v);
        }
        const Array q = mx::full({seq_q, num_q, hd}, 0.25f, mx::bfloat16);
        const Array r = rand_bf16({seq_q, num_q, d_rel}, rng, 0.2f);
        const Array sink = mx::full({seq_q, num_q}, 4.0f, mx::bfloat16);
        mx::eval({q, r, sink});

        for (int max_batch : {1, 2}) {
            const Array out0 = [&]() {
                EnvGuard g(kAlphaSkipEnv, "0");
                Array o = inkling2_global_attention_prefill(
                    q, r, sink, rel_proj_t, pool, start_pos, total_len, rel_extent, d_rel, max_batch, true);
                mx::eval(o);
                return o;
            }();
            const Array out1 = [&]() {
                EnvGuard g(kAlphaSkipEnv, "1");
                Array o = inkling2_global_attention_prefill(
                    q, r, sink, rel_proj_t, pool, start_pos, total_len, rel_extent, d_rel, max_batch, true);
                mx::eval(o);
                return o;
            }();
            check(mx::all(mx::isfinite(out1)).item<bool>(), "alpha_skip long chain NaN");
            check(bits_equal(out0, out1),
                  "alpha_skip long chain 0-ULP mismatch max_batch=" + std::to_string(max_batch));
        }

        // Direct step checks for FIRST_PAGE x FINALIZE combinations (intermediate m/l/acc and final bf16).
        const auto& raw0 = pool.raw_page(0);
        const auto& raw1 = pool.raw_page(1);
        for (bool finalize : {false, true}) {
            const auto run_pair = [&](const char* env_val, bool first_page,
                                      const Array& m_in, const Array& l_in, const Array& acc_in) {
                EnvGuard g(kAlphaSkipEnv, env_val);
                auto res = prefill_flash_remote_pair_metal(
                    q, sink, raw0.k, raw0.v, raw1.k, raw1.v, m_in, l_in, acc_in,
                    page_rows, 2 * page_rows, num_q / num_kv, first_page, finalize, true);
                mx::eval(res);
                return res;
            };
            const auto r0 = run_pair("0", true, dummy, dummy, dummy);
            const auto r1 = run_pair("1", true, dummy, dummy, dummy);
            if (finalize) {
                check(bits_equal(r0[3], r1[3]), "alpha_skip remote_2p first+finalize 0-ULP mismatch");
            } else {
                check(bits_equal(r0[0], r1[0]) && bits_equal(r0[1], r1[1]) && bits_equal(r0[2], r1[2]),
                      "alpha_skip remote_2p first+nonfinalize 0-ULP mismatch");
                const auto c0 = run_pair("0", false, r0[0], r0[1], r0[2]);
                const auto c1 = run_pair("1", false, r1[0], r1[1], r1[2]);
                check(bits_equal(c0[0], c1[0]) && bits_equal(c0[1], c1[1]) && bits_equal(c0[2], c1[2]),
                      "alpha_skip remote_2p carry+nonfinalize 0-ULP mismatch");
            }
        }
    }

    // 3. Mixed rows within a 16-row BQ block: 15 rows stay alpha==1 while 1 row
    //    has monotonically increasing logits so simd_all(...) == false.
    {
        constexpr int page_rows = 256;
        constexpr int total_len = 512;
        constexpr int seq_q = 16;
        constexpr int start_pos = total_len + rel_extent + 64;

        std::vector<float> q_buf(static_cast<size_t>(seq_q) * num_q * hd, 0.0f);
        for (int h = 0; h < num_q; ++h) {
            for (int d = 0; d < hd; ++d) {
                // Row 7 gets positive Q so ascending K increases its logits every tile.
                q_buf[(static_cast<size_t>(7) * num_q + h) * hd + d] = 0.5f;
            }
        }
        const Array q = mx::astype(Array(q_buf.data(), {seq_q, num_q, hd}, mx::float32), mx::bfloat16);
        const Array r = rand_bf16({seq_q, num_q, d_rel}, rng, 0.2f);
        const Array sink = mx::full({seq_q, num_q}, 1.0f, mx::bfloat16);

        PagedKvPool pool(num_kv, hd, page_rows, total_len + page_rows);
        for (int p = 0; p < 2; ++p) {
            std::vector<float> k_buf(static_cast<size_t>(page_rows) * num_kv * hd, 0.0f);
            for (int row = 0; row < page_rows; ++row) {
                const int tile = (p * page_rows + row) / 64;
                const float val = 0.5f * static_cast<float>(tile + 1);
                for (int h = 0; h < num_kv; ++h) {
                    for (int d = 0; d < hd; ++d) {
                        k_buf[(static_cast<size_t>(row) * num_kv + h) * hd + d] = val;
                    }
                }
            }
            const Array k = mx::astype(Array(k_buf.data(), {page_rows, num_kv, hd}, mx::float32), mx::bfloat16);
            const Array v = rand_bf16({page_rows, num_kv, hd}, rng, 0.25f);
            pool.append(k, v);
        }
        mx::eval({q, r, sink});

        for (int max_batch : {1, 2}) {
            const Array out0 = [&]() {
                EnvGuard g(kAlphaSkipEnv, "0");
                Array o = inkling2_global_attention_prefill(
                    q, r, sink, rel_proj_t, pool, start_pos, total_len, rel_extent, d_rel, max_batch, true);
                mx::eval(o);
                return o;
            }();
            const Array out1 = [&]() {
                EnvGuard g(kAlphaSkipEnv, "1");
                Array o = inkling2_global_attention_prefill(
                    q, r, sink, rel_proj_t, pool, start_pos, total_len, rel_extent, d_rel, max_batch, true);
                mx::eval(o);
                return o;
            }();
            check(bits_equal(out0, out1),
                  "alpha_skip mixed-row simd_all==false 0-ULP mismatch max_batch=" + std::to_string(max_batch));
        }
    }

    // 4. Signed zero (-0.0f) accumulator preservation across alpha==1 skip.
    {
        constexpr int page_rows = 128;
        constexpr int seq_q = 16;
        const Array q = mx::zeros({seq_q, num_q, hd}, mx::bfloat16);
        const Array r = mx::zeros({seq_q, num_q, d_rel}, mx::bfloat16);
        const Array sink = mx::zeros({seq_q, num_q}, mx::bfloat16);
        const Array k = mx::zeros({page_rows, num_kv, hd}, mx::bfloat16);
        const Array v = mx::zeros({page_rows, num_kv, hd}, mx::bfloat16);
        const Array m_in = mx::full({seq_q, num_q}, 10.0f, mx::float32);
        const Array l_in = mx::ones({seq_q, num_q}, mx::float32);
        const Array acc_in = mx::full({seq_q, num_q, hd}, -0.0f, mx::float32);
        mx::eval({q, r, sink, k, v, m_in, l_in, acc_in});

        for (bool finalize : {false, true}) {
            const auto run_step = [&](const char* env_val) {
                EnvGuard g(kAlphaSkipEnv, env_val);
                auto res = prefill_flash_step_metal(
                    q, r, sink, rel_proj_t, k, v, m_in, l_in, acc_in,
                    page_rows + rel_extent + 64, 0, page_rows, 0, 0, rel_extent,
                    d_rel, num_q / num_kv, false, false, false, finalize, true);
                mx::eval(res);
                return res;
            };
            const auto s0 = run_step("0");
            const auto s1 = run_step("1");
            if (finalize) {
                check(bits_equal(s0[3], s1[3]), "alpha_skip step -0.0 finalize 0-ULP mismatch");
            } else {
                check(bits_equal(s0[2], s1[2]), "alpha_skip step -0.0 nonfinalize 0-ULP mismatch");
            }

            const auto run_2p = [&](const char* env_val) {
                EnvGuard g(kAlphaSkipEnv, env_val);
                auto res = prefill_flash_remote_pair_metal(
                    q, sink, k, v, k, v, m_in, l_in, acc_in,
                    page_rows, 2 * page_rows, num_q / num_kv, false, finalize, true);
                mx::eval(res);
                return res;
            };
            const auto p0 = run_2p("0");
            const auto p1 = run_2p("1");
            if (finalize) {
                check(bits_equal(p0[3], p1[3]), "alpha_skip remote_2p -0.0 finalize 0-ULP mismatch");
            } else {
                check(bits_equal(p0[2], p1[2]), "alpha_skip remote_2p -0.0 nonfinalize 0-ULP mismatch");
            }
        }
    }

    // 5. HAS_REL_BIAS=true (global near pages + SWA linear/ring prefill) 0-ULP.
    {
        constexpr int swa_total = 1056;
        constexpr int swa_q = 49;
        constexpr int swa_start = 1007;
        const Array k_swa = rand_bf16({swa_total, num_kv, hd}, rng, 0.25f);
        const Array v_swa = rand_bf16({swa_total, num_kv, hd}, rng, 0.25f);
        const Array q_swa = rand_bf16({swa_q, num_q, hd}, rng, 0.25f);
        const Array r_swa = rand_bf16({swa_q, num_q, d_rel}, rng, 0.2f);
        const Array s_swa = mx::full({swa_q, num_q}, 4.0f, mx::bfloat16);
        SwaRingKvCache ring(num_kv, hd, window, 16);
        ring.append(mx::slice(k_swa, {0, 0, 0}, {1024, num_kv, hd}),
                    mx::slice(v_swa, {0, 0, 0}, {1024, num_kv, hd}));
        const Array q_ring = mx::slice(q_swa, {0, 0, 0}, {16, num_q, hd});
        const Array r_ring = mx::slice(r_swa, {0, 0, 0}, {16, num_q, d_rel});
        const Array s_ring = mx::slice(s_swa, {0, 0}, {16, num_q});
        mx::eval({k_swa, v_swa, q_swa, r_swa, s_swa});

        const auto run_swa = [&](const char* env_val) -> std::pair<Array, Array> {
            EnvGuard g(kAlphaSkipEnv, env_val);
            Array lin = inkling2_swa_attention_linear_prefill(
                q_swa, r_swa, s_swa, rel_proj_t, k_swa, v_swa, swa_start, 0, window, rel_extent, d_rel);
            Array rng_out = inkling2_swa_attention_prefill(
                q_ring, r_ring, s_ring, rel_proj_t, ring, 1008, window, rel_extent, d_rel);
            mx::eval({lin, rng_out});
            return {lin, rng_out};
        };
        const auto [lin0, rng0] = run_swa("0");
        const auto [lin1, rng1] = run_swa("1");
        check(bits_equal(lin0, lin1), "alpha_skip SWA linear HAS_REL_BIAS 0-ULP mismatch");
        check(bits_equal(rng0, rng1), "alpha_skip SWA ring HAS_REL_BIAS 0-ULP mismatch");

        // Global mixed remote + near pages (HAS_REL_BIAS=false then true).
        constexpr int page_rows = 256;
        constexpr int total_len = 256 * 7 + 19;
        constexpr int g_q = 31;
        constexpr int g_start = total_len - g_q;
        PagedKvPool g_pool(num_kv, hd, page_rows, total_len + page_rows);
        for (int off = 0; off < total_len; off += page_rows) {
            const int n = std::min(page_rows, total_len - off);
            g_pool.append(rand_bf16({n, num_kv, hd}, rng, 0.25f),
                          rand_bf16({n, num_kv, hd}, rng, 0.25f));
        }
        const Array gq = rand_bf16({g_q, num_q, hd}, rng, 0.25f);
        const Array gr = rand_bf16({g_q, num_q, d_rel}, rng, 0.2f);
        const Array gs = mx::full({g_q, num_q}, 3.0f, mx::bfloat16);
        mx::eval({gq, gr, gs});

        const Array g0 = [&]() {
            EnvGuard g(kAlphaSkipEnv, "0");
            Array o = inkling2_global_attention_prefill(
                gq, gr, gs, rel_proj_t, g_pool, g_start, total_len, rel_extent, d_rel, 2, true);
            mx::eval(o);
            return o;
        }();
        const Array g1 = [&]() {
            EnvGuard g(kAlphaSkipEnv, "1");
            Array o = inkling2_global_attention_prefill(
                gq, gr, gs, rel_proj_t, g_pool, g_start, total_len, rel_extent, d_rel, 2, true);
            mx::eval(o);
            return o;
        }();
        check(bits_equal(g0, g1), "alpha_skip global remote+near HAS_REL_BIAS 0-ULP mismatch");
    }

    std::cout << "PASS: global_prefill_alpha_skip_0ulp (max_ulp=0, remote+near+SWA)\n";
}

void run_prefill_remote_probe() {
    std::mt19937 rng(777);
    constexpr int num_q = 24;
    constexpr int num_kv = 8;
    constexpr int hd = 128;
    constexpr int d_rel = 16;
    constexpr int rel_extent = 1024;
    constexpr int page_rows = kDefaultKvPageRows;  // 4096

    const Array rel_proj_t = rand_bf16({rel_extent, d_rel}, rng, 0.15f);
    // 128 MiB SLC thrash buffer to guarantee cold SLC before every timed call.
    const Array slc_buf = mx::ones({64 * 1024 * 1024}, mx::bfloat16);
    mx::eval({rel_proj_t, slc_buf});
    mx::synchronize();

    auto thrash_slc = [&]() {
        Array s = mx::sum(slc_buf);
        mx::eval(s);
        mx::synchronize();
    };

    for (int pages : {16, 32}) {
        const int total_len = pages * page_rows;  // 64K (16p) and 128K (32p)
        PagedKvPool pool(num_kv, hd, page_rows, total_len);
        for (int p = 0; p < pages; ++p) {
            pool.append(rand_bf16({page_rows, num_kv, hd}, rng, 0.2f),
                        rand_bf16({page_rows, num_kv, hd}, rng, 0.2f));
            const auto& raw = pool.raw_page(static_cast<size_t>(p));
            mx::eval({raw.k, raw.v});
        }
        mx::synchronize();

        for (int seq_q : {2048, 4096}) {
            const int start_pos = total_len - seq_q;
            const Array q = rand_bf16({seq_q, num_q, hd}, rng, 0.2f);
            const Array r = rand_bf16({seq_q, num_q, d_rel}, rng, 0.2f);
            const Array sink = rand_bf16({seq_q, num_q}, rng, 0.3f);
            mx::eval({q, r, sink});
            mx::synchronize();

            // Warmup & strict 0-ULP verification
            const Array out1 = inkling2_global_attention_prefill(
                q, r, sink, rel_proj_t, pool, start_pos, total_len, rel_extent, d_rel, 1);
            const Array out2 = inkling2_global_attention_prefill(
                q, r, sink, rel_proj_t, pool, start_pos, total_len, rel_extent, d_rel, 2);
            mx::eval({out1, out2});
            mx::synchronize();
            check(bits_equal(out2, out1), "probe 2p != 1p at 0-ULP");

            // Cold-SLC ABBA timing: 5 rounds of [1, 2, 2, 1] = 10 samples per variant
            constexpr int kRounds = 5;
            std::vector<double> t1, t2;
            size_t peak1 = 0, peak2 = 0;
            auto measure_one = [&](int batch, std::vector<double>& out_ms, size_t& peak_bytes) {
                thrash_slc();
                mx::reset_peak_memory();
                const auto t0 = std::chrono::steady_clock::now();
                Array res = inkling2_global_attention_prefill(
                    q, r, sink, rel_proj_t, pool, start_pos, total_len, rel_extent, d_rel, batch);
                mx::eval(res);
                mx::synchronize();
                const auto t1_tp = std::chrono::steady_clock::now();
                out_ms.push_back(std::chrono::duration<double, std::milli>(t1_tp - t0).count());
                peak_bytes = std::max(peak_bytes, mx::get_peak_memory());
            };
            for (int r_idx = 0; r_idx < kRounds; ++r_idx) {
                measure_one(1, t1, peak1);
                measure_one(2, t2, peak2);
                measure_one(2, t2, peak2);
                measure_one(1, t1, peak1);
            }
            auto median = [](std::vector<double> v) {
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };
            const double m1 = median(t1);
            const double m2 = median(t2);
            std::printf(
                "PREFILL_PROBE ctx=%dK (%dp) seq_q=%d | 0-ULP=PASS | "
                "1p=%.3f ms (peak=%.1f MiB) | 2p=%.3f ms (%+.2f%%, %.3fx, peak=%.1f MiB)\n",
                total_len / 1024, pages, seq_q,
                m1, peak1 / (1024.0 * 1024.0),
                m2, (m1 - m2) / m1 * 100.0, m1 / m2, peak2 / (1024.0 * 1024.0));
        }
    }
}

void test_split_merge_prefetch() {
    constexpr int heads = 6;
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float inf = std::numeric_limits<float>::infinity();
    std::mt19937 rng(2005);
    std::uniform_real_distribution<float> value(-4.0f, 4.0f);
    for (int t : {1, 8}) {
        const auto sink = rand_f32({t, heads}, rng, 2.0f);
        for (int n : {0, 1, 7, 8, 9, 15, 16, 17}) {
            constexpr int hd = 128;
            // Pad with positive mass and poisoned values to expose a read past the logical end.
            const int stored = n + 8;
            const int rows = stored * t * heads;
            std::vector<float> m(rows, nan), l(rows, 1.0f), acc(rows * hd, nan);
            for (int i = 0; i < n * t * heads; ++i) {
                const int s = i / (t * heads);
                const int h = i % heads;
                if (h == 0 || (h == 1 && s != n - 1) || (h == 2 && s == n / 2)
                    || (h == 3 && s >= 4 && s < 12)) {
                    l[i] = s % 3 == 0 ? 0.0f : (s % 3 == 1 ? -1.0f : -inf);
                    continue;
                }
                m[i] = value(rng);
                l[i] = 1.0f + std::abs(value(rng));
                for (int d = 0; d < hd; ++d) acc[i * hd + d] = value(rng);
            }
            const auto compare = [&](bool finite) {
                const Array maxima(m.data(), {stored, t, heads}, mx::float32);
                const Array mass(l.data(), {stored, t, heads}, mx::float32);
                const Array partials(acc.data(), {stored, t, heads, hd}, mx::float32);
                for (bool has_sink : {false, true}) {
                    const auto stock = attn_decode_detail::decode_split_pass2_metal(
                        maxima, mass, partials, sink, n, t, heads, hd, has_sink);
                    const auto prefetched = attn_decode_detail::decode_split_pass2_metal<true>(
                        maxima, mass, partials, sink, n, t, heads, hd, has_sink);
                    const auto label = "splits=" + std::to_string(n) + " t=" + std::to_string(t)
                                     + " sink=" + std::to_string(has_sink);
                    check(bits_equal(stock, prefetched), "split merge changed bits at " + label);
                    if (finite) {
                        check(mx::all(mx::isfinite(prefetched)).item<bool>(), "empty split leaked at " + label);
                    } else {
                        const auto live = mx::slice(prefetched, {0, 2, 0}, {1, 3, 1});
                        check(mx::isnan(live).item<bool>(), "live NaN missing at " + label);
                    }
                }
            };
            compare(true);
            if (n == 17) {
                // Preserve the original <= 0 test for unordered and infinite mass.
                l[4] = nan;
                l[5] = inf;
                acc[(7 * t * heads + 2) * hd] = nan;
                compare(false);
            }
        }
    }
    std::cout << "PASS: split_merge_prefetch (max_ulp=0)\n";
}

void test_bound_merge_prefetch() {
    constexpr int heads = 6, padding = 8;
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float inf = std::numeric_limits<float>::infinity();
    std::mt19937 rng(2007);
    std::uniform_real_distribution<float> value(-4.0f, 4.0f);
    const std::array counts{8, 1, 7, 9, 15, 16, 17, 32};
    std::vector<int> mixed;
    for (size_t i = 0; i < 30; ++i) mixed.push_back(counts[i % counts.size()]);
    struct Case {
        std::vector<int> sizes;
        bool empty = false;
        bool nonfinite = false;
    };
    const std::vector<Case> cases{
        {{1}}, {{7}}, {{8}}, {{9}}, {{17}}, {{7, 9}}, {mixed}, {mixed, true}, {mixed, false, true},
    };
    for (int hd : {32, 128}) {
        const int stride = hd + 4;
        for (int t : {1, 4}) {
            const auto sink = rand_f32({t, heads}, rng, 2.0f);
            for (size_t trial = 0; trial < cases.size(); ++trial) {
                const auto& fixture = cases[trial];
                std::vector<Array> parts;
                std::vector<float> maxima, mass, acc;
                int total = 0;
                for (size_t part = 0; part < fixture.sizes.size(); ++part) {
                    const int n = fixture.sizes[part];
                    const int stored = n + padding;
                    std::vector<float> data(size_t(stored) * t * heads * stride, nan);
                    for (int s = 0; s < stored; ++s) {
                        for (int row = 0; row < t * heads; ++row) {
                            auto* slot = data.data() + (size_t(s) * t * heads + row) * stride;
                            slot[hd + 1] = 1.0f;
                            if (s >= n) continue;
                            const int h = row % heads;
                            const bool skip = fixture.empty || h == 0 || (h == 3 && s % 3 != 0);
                            if (skip) {
                                slot[hd + 1] = !fixture.empty && s % 2 ? -1.0f : 0.0f;
                            } else {
                                slot[hd] = value(rng);
                                slot[hd + 1] = 1.0f + std::abs(value(rng));
                                for (int d = 0; d < hd; ++d) slot[d] = value(rng);
                                if (fixture.nonfinite && ((part == 0 && s == 2) || (part == 26 && s == 0))) {
                                    if (h == 2) slot[0] = nan;
                                    if (h == 4) slot[hd + 1] = nan;
                                    if (h == 5) slot[hd + 1] = inf;
                                }
                            }
                            maxima.push_back(slot[hd]);
                            mass.push_back(slot[hd + 1]);
                            acc.insert(acc.end(), slot, slot + hd);
                        }
                    }
                    const Array backing(data.data(), {stored, t, heads, stride}, mx::float32);
                    Array live({n, t, heads, stride}, mx::float32, nullptr, {});
                    live.copy_shared_buffer(backing, backing.strides(), backing.flags(), live.size());
                    live.set_status(Array::available);
                    check(live.data_shared_ptr() == backing.data_shared_ptr() && live.offset() == 0,
                          "bound merge poison suffix lost its physical backing");
                    parts.push_back(std::move(live));
                    total += n;
                }
                const Array m(maxima.data(), {total, t, heads}, mx::float32);
                const Array l(mass.data(), {total, t, heads}, mx::float32);
                const Array a(acc.data(), {total, t, heads, hd}, mx::float32);
                for (bool has_sink : {false, true}) {
                    const auto scalar = attn_decode_detail::decode_split_pass2_metal(
                        m, l, a, sink, total, t, heads, hd, has_sink);
                    const auto bound = attn_decode_detail::merge_bound_partials(parts, sink, t, heads, hd, has_sink);
                    const auto label = "case=" + std::to_string(trial) + " t=" + std::to_string(t)
                                     + " hd=" + std::to_string(hd) + " sink=" + std::to_string(has_sink);
                    check(bits_equal(bound, scalar), "bound merge differs from scalar at " + label);
                    if (fixture.empty) {
                        check(bits_equal(bound, mx::zeros({t, heads, hd}, mx::bfloat16)),
                              "empty bound merge returned live values at " + label);
                    } else if (fixture.nonfinite) {
                        const auto live_nan = mx::slice(bound, {0, 2, 0}, {t, 3, 1});
                        check(mx::all(mx::isnan(live_nan)).item<bool>(), "bound merge lost a live NaN at " + label);
                    } else {
                        check(mx::all(mx::isfinite(bound)).item<bool>(), "bound merge read poisoned values at " + label);
                    }
                }
            }
        }
    }
    std::cout << "PASS: bound_merge_prefetch (max_ulp=0)\n";
}

void test_global_4096_real_geometry() {
    std::mt19937 rng(2002);
    const int num_q = 24;
    const int num_kv = 8;
    const int hd = 128;
    const int d_rel = 16;
    const int rel_extent = 1024;
    const int total = 9000;  // 3 pages: [0..4095] remote, [4096..8191] mixed, [8192..8999] near

    Array k_all = rand_bf16({total, num_kv, hd}, rng, 0.2f);
    Array v_all = rand_bf16({total, num_kv, hd}, rng, 0.2f);
    Array q_sub = rand_bf16({64, num_q, hd}, rng, 0.2f);
    Array r_sub = rand_bf16({64, num_q, d_rel}, rng, 0.2f);
    Array s_sub = rand_bf16({64, num_q}, rng, 0.3f);
    Array rel_proj_t = rand_bf16({rel_extent, d_rel}, rng, 0.15f);

    PagedKvPool pool(num_kv, hd, 4096, 1048576);
    pool.append(k_all, v_all);
    check(pool.page_count() == 3, "expected 3 global KV pages for 9000 tokens");

    // 1. Verify (q_len = 8) at start_pos = 8992 vs W=1 (0 ULP) and baseline ref (< 1e-4).
    const int v_pos = 8992;
    Array q_ver = mx::slice(q_sub, {0, 0, 0}, {8, num_q, hd});
    Array r_ver = mx::slice(r_sub, {0, 0, 0}, {8, num_q, d_rel});
    Array s_ver = mx::slice(s_sub, {0, 0}, {8, num_q});

    Array out_ver = inkling2_global_attention_paged(
        q_ver, r_ver, s_ver, rel_proj_t, pool, v_pos, total, rel_extent, hd, d_rel);
    Array ref_ver = ref_global_attention(
        q_ver, r_ver, s_ver, rel_proj_t, pool, v_pos, total, rel_extent, hd, d_rel);
    const float diff_ver = max_abs_diff(out_ver, ref_ver);
    check(diff_ver < 1e-4f, "Global-9K verify max_abs_diff >= 1e-4: " + std::to_string(diff_ver));

    std::vector<Array> w1_rows;
    for (int i = 0; i < 8; ++i) {
        w1_rows.push_back(inkling2_global_attention_paged(
            mx::slice(q_ver, {i, 0, 0}, {i + 1, num_q, hd}),
            mx::slice(r_ver, {i, 0, 0}, {i + 1, num_q, d_rel}),
            mx::slice(s_ver, {i, 0}, {i + 1, num_q}),
            rel_proj_t, pool, v_pos + i, total, rel_extent, hd, d_rel));
    }
    check(bits_equal(out_ver, mx::concatenate(w1_rows, 0)),
          "Global-9K Verify (q=8) vs W=1 must match at 0 ULP");

    // 1b. Global Verify (q_len = 8) straddling pos = 252..259 (splits=1 vs splits=2) vs W=1 (0 ULP).
    {
        PagedKvPool pool_256(num_kv, hd, 4096, 1048576);
        pool_256.append(mx::slice(k_all, {0, 0, 0}, {260, num_kv, hd}),
                        mx::slice(v_all, {0, 0, 0}, {260, num_kv, hd}));
        Array out_g252 = inkling2_global_attention_paged(
            q_ver, r_ver, s_ver, rel_proj_t, pool_256, 252, 260, rel_extent, hd, d_rel);
        std::vector<Array> w1_g252;
        for (int i = 0; i < 8; ++i) {
            w1_g252.push_back(inkling2_global_attention_paged(
                mx::slice(q_ver, {i, 0, 0}, {i + 1, num_q, hd}),
                mx::slice(r_ver, {i, 0, 0}, {i + 1, num_q, d_rel}),
                mx::slice(s_ver, {i, 0}, {i + 1, num_q}),
                rel_proj_t, pool_256, 252 + i, 260, rel_extent, hd, d_rel));
        }
        check(bits_equal(out_g252, mx::concatenate(w1_g252, 0)),
              "Global Verify crossing pos=256 (splits=1 vs splits=2) must match W=1 at 0 ULP");
    }

    // 2. W=4 batched Global decode vs W=1 (0 ULP).
    std::vector<const PagedKvPool*> pool_ptrs = {&pool, &pool, &pool, &pool};
    std::vector<int> pos_vec = {8992, 8993, 8994, 8995};
    std::vector<int> len_vec = {total, total, total, total};
    Array out_w4 = inkling2_global_attention_batch(
        mx::slice(q_ver, {0, 0, 0}, {4, num_q, hd}),
        mx::slice(r_ver, {0, 0, 0}, {4, num_q, d_rel}),
        mx::slice(s_ver, {0, 0}, {4, num_q}),
        rel_proj_t, pool_ptrs, pos_vec, len_vec, rel_extent, hd, d_rel);
    check(bits_equal(out_w4, mx::slice(out_ver, {0, 0, 0}, {4, num_q, hd})),
          "Global-9K W=4 batched decode vs W=1 must match at 0 ULP");

    // 3. Tiled FlashAttention Prefill (q_len = 64 at start_pos = 8936) vs baseline ref (< 2e-3).
    const int p_pos = 8936;
    Array out_pf = inkling2_global_attention_paged(
        q_sub, r_sub, s_sub, rel_proj_t, pool, p_pos, total, rel_extent, hd, d_rel);
    Array ref_pf = ref_global_attention(
        q_sub, r_sub, s_sub, rel_proj_t, pool, p_pos, total, rel_extent, hd, d_rel);
    Array finite = mx::all(mx::isfinite(out_pf));
    mx::eval(finite);
    check(finite.item<bool>(), "Global-9K prefill output must be finite");
    const float diff_pf = max_abs_diff(out_pf, ref_pf);
    check(diff_pf < 2e-3f, "Global-9K prefill max_abs_diff >= 2e-3: " + std::to_string(diff_pf));

    std::cout << "PASS: global_4096_real_geometry (verify_diff=" << diff_ver
              << " prefill_diff=" << diff_pf << " w4_0ulp=1)\n";
}

void test_global_decode_boundaries() {
    constexpr int hd = 128, heads = 24, kv_heads = 8, d_rel = 16, extent = 1024;
    std::mt19937 rng(2003);
    const std::array starts{4093, 5118, 8191, 252};
    const std::array lengths{4101, 5126, 8195, 260};
    const auto rel = rand_bf16({extent, d_rel}, rng, 0.8f);
    std::vector<PagedKvPool> pools;
    std::vector<const PagedKvPool*> sources;
    for (int len : lengths) {
        pools.emplace_back(kv_heads, hd, 4096, 32768);
        pools.back().append(rand_bf16({len, kv_heads, hd}, rng, 0.9f),
                            rand_bf16({len, kv_heads, hd}, rng, 0.9f));
        const auto poison = mx::full({16, kv_heads, hd},
                                    std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
        pools.back().append(poison, poison);
        std::vector<Array> roots;
        pools.back().retain_append_roots(0, roots);
        mx::eval(roots);
        pools.back().truncate(len);
    }
    for (const auto& pool : pools) sources.push_back(&pool);
    for (int width : {1, 4}) {
        for (int t : {1, 2, 4, 8}) {
            const auto q = rand_bf16({width * t, heads, hd}, rng, 0.8f);
            const auto r = rand_bf16({width * t, heads, d_rel}, rng, 0.8f);
            const auto sink = rand_f32({width * t, heads}, rng, 2.0f);
            const auto out = inkling2_global_attention_batch(
                q, r, sink, rel, std::span(sources).first(width), std::span(starts).first(width),
                std::span(lengths).first(width), extent, hd, d_rel);
            std::vector<Array> one;
            for (int i = 0; i < width * t; ++i) {
                const int lane = i / t;
                one.push_back(inkling2_global_attention_decode(
                    mx::slice(q, {i, 0, 0}, {i + 1, heads, hd}),
                    mx::slice(r, {i, 0, 0}, {i + 1, heads, d_rel}),
                    mx::slice(sink, {i, 0}, {i + 1, heads}), rel, pools[lane],
                    starts[lane] + i % t, lengths[lane], extent, hd, d_rel));
            }
            check(mx::all(mx::isfinite(out)).item<bool>(), "poisoned KV tail reached the global output");
            check(bits_equal(out, mx::concatenate(one, 0)),
                  "batched KV differs from single-row decode, W=" + std::to_string(width)
                  + " t=" + std::to_string(t));
        }
    }
    check(attn_decode_detail::global_block_rows(8192 * 4, 8, 64) == 256,
          "8K on 64 cores must have at least sixteen threadgroups per core");
    check(attn_decode_detail::global_block_rows(32768 * 4, 8, 16) == 512,
          "long dispatch must grow blocks while keeping enough threadgroups per core");
    check(attn_decode_detail::global_block_rows(1048576 * 4, 8, 64) == 512,
          "global block scheduling must remain capped on a 64-core GPU");
    std::cout << "PASS: global_decode_boundaries (max_ulp=0)\n";
}

void test_w1_global_page_binding() {
    constexpr int hd = 128, heads = 24, kv_heads = 8, d_rel = 16, extent = 1024;
    constexpr int page_rows = kDefaultKvPageRows;
    constexpr int live_rows = 9 * page_rows + 257;
    constexpr int poison_rows = 16;
    constexpr int pool_rows = live_rows + poison_rows;
    std::mt19937 rng(2005);
    PagedKvPool pool(kv_heads, hd, page_rows, pool_rows);
    for (int first = 0; first < live_rows; first += page_rows) {
        const int n = std::min(page_rows, live_rows - first);
        const auto k = rand_bf16({n, kv_heads, hd}, rng);
        const auto v = rand_bf16({n, kv_heads, hd}, rng);
        pool.append(k, v);
        const auto& page = pool.raw_page(first / page_rows);
        mx::eval({page.k, page.v});
    }

    const auto q = rand_bf16({1, heads, hd}, rng);
    const auto r = rand_bf16({1, heads, d_rel}, rng);
    const auto sink = rand_f32({1, heads}, rng);
    const auto rel = rand_bf16({extent, d_rel}, rng);
    const auto run = [&](int start, int length) {
        const auto actual = inkling2_global_attention_decode<true>(
            q, r, sink, rel, pool, start, length, extent, hd, d_rel);
        const auto control = inkling2_global_attention_decode<false>(
            q, r, sink, rel, pool, start, length, extent, hd, d_rel);
        check(bits_equal(actual, control),
              "W1 page binding differs at position " + std::to_string(start)
              + " and KV length " + std::to_string(length));
        return actual;
    };
    for (int length : {255, 256, 257, page_rows, page_rows + 1, page_rows + extent - 1,
                       page_rows + extent, page_rows + extent + 1, 8 * page_rows + 1, live_rows}) {
        check(mx::all(mx::isfinite(run(length - 1, length))).item<bool>(),
              "W1 page binding returned non-finite attention for finite inputs");
    }

    const int start = live_rows - 1;
    for (const auto& [first, pages, rows, relative] :
         {std::tuple{0, 8, 8 * page_rows, false}, std::tuple{8, 2, page_rows + 257, true}}) {
        const int splits = (rows + kDecodeSplitBlockK - 1) / kDecodeSplitBlockK;
        const auto bound = attn_decode_detail::paged_decode_split_pass1(
            q, r, rel, pool, first, pages, rows, start, extent, splits, hd, d_rel,
            heads / kv_heads, relative);
        std::array<std::vector<Array>, 3> parts;
        for (int i = 0; i < pages; ++i) {
            const int page = first + i;
            const int base = page * page_rows;
            const int valid = pool.page_valid_rows(page, live_rows);
            const int page_splits = (valid + kDecodeSplitBlockK - 1) / kDecodeSplitBlockK;
            const auto& kv = pool.raw_page(page);
            const auto stock = attn_decode_detail::decode_split_pass1_metal(
                q, r, sink, rel, kv.k, kv.v, start, base, base, valid, 0, 0, extent, page_splits,
                hd, d_rel, heads / kv_heads, false, true, relative, true, false);
            for (size_t j = 0; j < parts.size(); ++j) parts[j].push_back(stock[j]);
        }
        const auto bound_m = mx::squeeze(mx::slice(bound, {0, 0, 0, hd}, {splits, 1, heads, hd + 1}), -1);
        const auto bound_l = mx::squeeze(mx::slice(bound, {0, 0, 0, hd + 1}, {splits, 1, heads, hd + 2}), -1);
        const auto bound_acc = mx::slice(bound, {0, 0, 0, 0}, {splits, 1, heads, hd});
        check(bits_equal(bound_m, mx::concatenate(parts[0], 0)), "W1 binding changed FP32 split maxima");
        check(bits_equal(bound_l, mx::concatenate(parts[1], 0)), "W1 binding changed FP32 split masses");
        check(bits_equal(bound_acc, mx::concatenate(parts[2], 0)), "W1 binding changed FP32 split accumulators");
    }

    const auto clean = run(live_rows - 1, live_rows);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const auto poison = mx::full({poison_rows, kv_heads, hd}, nan, mx::bfloat16);
    pool.append(poison, poison);
    check(bits_equal(run(live_rows - 1, pool.length()), clean), "W1 page binding read the poisoned causal tail");

    pool.truncate(live_rows - 1);
    const auto k = rand_bf16({1, kv_heads, hd}, rng);
    const auto v = rand_bf16({1, kv_heads, hd}, rng);
    pool.append(k, mx::slice_update(v, mx::full({1, 1, 1}, nan, mx::bfloat16), {0, 0, 0}, {1, 1, 1}));
    const auto live_nan = run(live_rows - 1, live_rows);
    const auto nan_mask = mx::isnan(live_nan);
    const auto expected_heads = mx::less(mx::arange(heads), Array(heads / kv_heads));
    const auto expected_dims = mx::equal(mx::arange(hd), Array(0));
    const auto expected_nan = mx::logical_and(mx::reshape(expected_heads, {1, heads, 1}),
                                             mx::reshape(expected_dims, {1, 1, hd}));
    check(mx::array_equal(nan_mask, expected_nan).item<bool>(),
          "W1 page binding lost a live NaN or propagated it to unrelated coordinates");
    std::cout << "PASS: w1_global_page_binding (max_ulp=0)\n";
}

void test_global_decode_merge_routes() {
    constexpr int page_rows = 4096, heads = 6, kv_heads = 2, extent = 1024;
    constexpr int start = 2 * page_rows - 1, live = start + 8, poison_rows = 16;
    std::mt19937 rng(2006);
    for (int hd : {32, 128}) {
        const int d_rel = hd == 32 ? 8 : 16;
        PagedKvPool pool(kv_heads, hd, page_rows, live + poison_rows);
        pool.append(rand_bf16({live, kv_heads, hd}, rng), rand_bf16({live, kv_heads, hd}, rng));
        const auto r = rand_bf16({8, heads, d_rel}, rng);
        const auto q = rand_bf16({8, heads, hd}, rng);
        const auto sink = rand_f32({8, heads}, rng);
        const auto rel = rand_bf16({extent, d_rel}, rng);
        const auto run = [&](int t, int offset, int limit, bool bind) {
            const auto qt = mx::slice(q, {offset, 0, 0}, {offset + t, heads, hd});
            const auto rt = mx::slice(r, {offset, 0, 0}, {offset + t, heads, d_rel});
            const auto st = mx::slice(sink, {offset, 0}, {offset + t, heads});
            if (bind) {
                return inkling2_global_attention_decode<true>(
                    qt, rt, st, rel, pool, start + offset, limit, extent, hd, d_rel);
            }
            return inkling2_global_attention_decode<false>(
                qt, rt, st, rel, pool, start + offset, limit, extent, hd, d_rel);
        };
        const auto kernel_name = [](const Array& out) {
            check(out.primitive().name() == std::string("CustomKernel"), "expected a custom Metal kernel");
            return std::get<0>(static_cast<const mx::fast::CustomKernel&>(out.primitive()).state());
        };
        const auto check_unbound_merge = [&](const Array& out, int splits, size_t partial_inputs) {
            const auto& in = out.inputs();
            check(in.size() == 5 && in[0].shape(0) == splits &&
                  in[0].inputs().size() == partial_inputs, "unexpected global split graph");
            const auto scalar = attn_decode_detail::decode_split_pass2_metal(
                in[0], in[1], in[2], in[3], splits, out.shape(0), heads, hd, true);
            const auto prefetch = attn_decode_detail::decode_split_pass2_metal<true>(
                in[0], in[1], in[2], in[3], splits, out.shape(0), heads, hd, true);
            const auto scalar_name = kernel_name(scalar);
            const auto prefetch_name = kernel_name(prefetch);
            check((prefetch_name != scalar_name) == (hd == 128) &&
                  kernel_name(out) == prefetch_name, "unexpected global P2 specialization");
            check(bits_equal(out, scalar), "global merge differs from scalar P2");
        };
        const auto check_bound_merge = [&](const Array& out, int splits, size_t bound_parts) {
            const auto name = kernel_name(out);
            check(name.find("vf_inkling2_global_merge_") != std::string::npos,
                  "expected direct bound merge kernel, got " + name);
            // Inputs: sink, carry, params, then every part slot. Spare slots repeat the first part.
            const auto& in = out.inputs();
            check(in.size() == 3 + 26, "unexpected bound merge input count");
            int total_splits = 0;
            for (size_t i = 0; i < bound_parts; ++i) {
                check(in[3 + i].primitive().name() == std::string("CustomKernel"),
                      "bound merge input must come directly from pass 1 without concatenation");
                total_splits += in[3 + i].shape(0);
            }
            check(total_splits == splits, "unexpected bound merge split count");
            for (size_t i = 3 + bound_parts; i < in.size(); ++i) {
                check(in[i].id() == in[3].id(), "a spare merge slot must repeat the first part");
            }
        };

        std::vector<Array> rows;
        for (int offset = 0; offset < 8; ++offset) {
            auto out = run(1, offset, live, true);
            if (offset == 0) {
                // Two active pages stay on the direct per-page pass 2 route to avoid short-window overhead.
                check_unbound_merge(out, 32, 2);
            } else {
                // Three active pages (page 0 remote, pages 1..2 near) bind into 2 packed dispatches and merge directly.
                check_bound_merge(out, 33, 2);
            }
            check(bits_equal(out, run(1, offset, live, false)),
                  "bound W1 differs from unbound control across page boundary");
            rows.push_back(std::move(out));
        }
        const auto expected = mx::concatenate(rows, 0);
        std::vector<Array> verify;
        for (int t = 2; t <= 8; ++t) {
            auto unbound = run(t, 0, live, false);
            // Three inputs to the per-page partial concatenation.
            check_unbound_merge(unbound, 33, 3);
            auto bound = run(t, 0, live, true);
            check_bound_merge(bound, 33, 2);
            check(bits_equal(unbound, mx::slice(expected, {0, 0, 0}, {t, heads, hd})),
                  "unbound verify differs from W1 across the page boundary");
            check(bits_equal(bound, unbound),
                  "bound verify differs from unbound verify across the page boundary");
            const auto paged = inkling2_global_attention_paged(
                mx::slice(q, {0, 0, 0}, {t, heads, hd}), mx::slice(r, {0, 0, 0}, {t, heads, d_rel}),
                mx::slice(sink, {0, 0}, {t, heads}), rel, pool, start, live, extent, hd, d_rel, true);
            check_bound_merge(paged, 33, 2);
            check(bits_equal(paged, unbound),
                  "paged verify differs from unbound verify across the page boundary");
            verify.push_back(std::move(bound));
        }
        const std::array<const PagedKvPool*, 4> pools{&pool, &pool, &pool, &pool};
        const std::array starts{start, start + 1, start + 2, start + 3};
        const std::array ends{live, live, live, live};
        for (int width : {2, 3, 4}) {
            const auto batch = inkling2_global_attention_batch(
                mx::slice(q, {0, 0, 0}, {width, heads, hd}), mx::slice(r, {0, 0, 0}, {width, heads, d_rel}),
                mx::slice(sink, {0, 0}, {width, heads}), rel,
                std::span(pools).first(width), std::span(starts).first(width), std::span(ends).first(width),
                extent, hd, d_rel);
            check(bits_equal(batch, verify[width - 2]),
                  "W" + std::to_string(width) + " differs from W1 and verify across the page boundary");
        }

        const auto poison = mx::full({poison_rows, kv_heads, hd},
                                     std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
        pool.append(poison, poison);
        for (int offset = 0; offset < 8; ++offset) {
            check(bits_equal(run(1, offset, pool.length(), true), rows[offset]),
                  "W1 read the poisoned causal tail");
        }
        for (int t = 2; t <= 8; ++t) {
            check(bits_equal(run(t, 0, pool.length(), false), verify[t - 2]),
                  "unbound verify read the poisoned causal tail");
            check(bits_equal(run(t, 0, pool.length(), true), verify[t - 2]),
                  "bound verify read the poisoned causal tail");
        }
    }
    std::cout << "PASS: global_decode_merge_routes (max_ulp=0)\n";
}

void test_global_merge_carry() {
    constexpr int hd = 32, heads = 6, kv_heads = 2, d_rel = 8, extent = 1024;
    constexpr int page_rows = 256, width = 4;
    // Two pages per stream in each dispatch. More than 26 dispatches needs a carry.
    constexpr int rows = 52 * page_rows + 1;
    std::mt19937 rng(2004);
    std::vector<PagedKvPool> pools;
    for (int lane = 0; lane < width; ++lane) {
        pools.emplace_back(kv_heads, hd, page_rows, rows);
        pools.back().append(rand_bf16({rows - lane, kv_heads, hd}, rng),
                            rand_bf16({rows - lane, kv_heads, hd}, rng));
    }
    const auto q = rand_bf16({width, heads, hd}, rng);
    const auto r = rand_bf16({width, heads, d_rel}, rng);
    const auto sink = rand_f32({width, heads}, rng);
    const auto rel = rand_bf16({extent, d_rel}, rng);
    std::vector<const PagedKvPool*> sources;
    std::vector<int> starts, lengths;
    std::vector<Array> expected;
    for (int i = 0; i < width; ++i) {
        sources.push_back(&pools[i]);
        starts.push_back(rows - i - 1);
        lengths.push_back(rows - i);
        expected.push_back(inkling2_global_attention_decode(
            mx::slice(q, {i, 0, 0}, {i + 1, heads, hd}),
            mx::slice(r, {i, 0, 0}, {i + 1, heads, d_rel}),
            mx::slice(sink, {i, 0}, {i + 1, heads}), rel, pools[i], starts[i],
            lengths[i], extent, hd, d_rel));
    }
    const auto actual = inkling2_global_attention_batch(
        q, r, sink, rel, sources, starts, lengths, extent, hd, d_rel);
    check(bits_equal(actual, mx::concatenate(expected, 0)), "cross-dispatch carry changed merge order");
    std::cout << "PASS: global_merge_carry (max_ulp=0)\n";
}

void test_global_verify_bound_merge_carry() {
    constexpr int heads = 6, kv_heads = 2, extent = 1024;
    // 26 full 8-page remote dispatches (208 pages) plus remote/near transition and partial tail.
    constexpr int page_rows = 256;
    constexpr int live_rows = 215 * page_rows + 37;
    constexpr int poison_rows = 16;
    std::mt19937 rng(2007);
    for (int hd : {32, 128}) {
        const int d_rel = hd == 32 ? 8 : 16;
        PagedKvPool pool(kv_heads, hd, page_rows, live_rows + poison_rows);
        pool.append(rand_bf16({live_rows, kv_heads, hd}, rng),
                    rand_bf16({live_rows, kv_heads, hd}, rng));
        const auto rel = rand_bf16({extent, d_rel}, rng);

        // Multi-token T=1,2,3,4,9 across remote/near boundary, non-page-aligned tail, and >26 dispatches.
        const auto kernel_name = [](const Array& node) {
            check(node.primitive().name() == std::string("CustomKernel"), "expected a custom Metal kernel");
            return std::get<0>(static_cast<const mx::fast::CustomKernel&>(node.primitive()).state());
        };
        for (int t : {1, 2, 3, 4, 9}) {
            const auto q = rand_bf16({t, heads, hd}, rng);
            const auto r = rand_bf16({t, heads, d_rel}, rng);
            const auto sink = rand_f32({t, heads}, rng);
            for (int start : {live_rows - t, 208 * page_rows + extent - 1}) {
                const int end = std::min(live_rows, start + t);
                const auto bound = inkling2_global_attention_decode<true>(
                    q, r, sink, rel, pool, start, end, extent, hd, d_rel);
                const auto unbound = inkling2_global_attention_decode<false>(
                    q, r, sink, rel, pool, start, end, extent, hd, d_rel);
                if (t > 8) {
                    check(bound.inputs().size() == unbound.inputs().size() && bound.inputs().size() == 2,
                          "expected two chunks for t=9");
                    for (size_t c = 0; c < bound.inputs().size(); ++c) {
                        const auto bn = kernel_name(bound.inputs()[c]);
                        const auto un = kernel_name(unbound.inputs()[c]);
                        check(bn.find("vf_inkling2_global_merge_") != std::string::npos &&
                                  un.find("vf_inkling2_decode_split_p2") != std::string::npos && bn != un,
                              "t=9 chunks must exercise distinct bound vs unbound graphs");
                    }
                } else {
                    const auto bn = kernel_name(bound);
                    const auto un = kernel_name(unbound);
                    check(bn.find("vf_inkling2_global_merge_") != std::string::npos &&
                              un.find("vf_inkling2_decode_split_p2") != std::string::npos && bn != un,
                          "bound and unbound decode must exercise distinct merge kernels");
                }
                check(mx::all(mx::isfinite(bound)).item<bool>(),
                      "bound multi-token decode returned non-finite output");
                check(bits_equal(bound, unbound),
                      "bound multi-token decode differs from unbound control at t=" + std::to_string(t) +
                      " hd=" + std::to_string(hd) + " start=" + std::to_string(start));
            }
        }

        // Non-256-aligned page_rows falls back safely to the unbound per-page path.
        constexpr int odd_page_rows = 300;
        constexpr int odd_live = 2 * odd_page_rows + 55;
        PagedKvPool odd_pool(kv_heads, hd, odd_page_rows, odd_live);
        odd_pool.append(rand_bf16({odd_live, kv_heads, hd}, rng),
                        rand_bf16({odd_live, kv_heads, hd}, rng));
        const auto q3 = rand_bf16({3, heads, hd}, rng);
        const auto r3 = rand_bf16({3, heads, d_rel}, rng);
        const auto s3 = rand_f32({3, heads}, rng);
        const auto odd_bound = inkling2_global_attention_decode<true>(
            q3, r3, s3, rel, odd_pool, odd_live - 3, odd_live, extent, hd, d_rel);
        const auto odd_unbound = inkling2_global_attention_decode<false>(
            q3, r3, s3, rel, odd_pool, odd_live - 3, odd_live, extent, hd, d_rel);
        check(bits_equal(odd_bound, odd_unbound),
              "non-256-aligned page fallback differs from unbound control at hd=" + std::to_string(hd));

        // Poisoned causal tail must not leak into >26-dispatch carry merge for T=3.
        const auto clean = inkling2_global_attention_decode<true>(
            q3, r3, s3, rel, pool, live_rows - 3, live_rows, extent, hd, d_rel);
        const auto poison = mx::full({poison_rows, kv_heads, hd},
                                     std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
        pool.append(poison, poison);
        const auto after_poison = inkling2_global_attention_decode<true>(
            q3, r3, s3, rel, pool, live_rows - 3, pool.length(), extent, hd, d_rel);
        check(bits_equal(after_poison, clean),
              "bound multi-token carry merge read poisoned causal tail at hd=" + std::to_string(hd));
    }
    std::cout << "PASS: global_verify_bound_merge_carry (max_ulp=0)\n";
}

void test_global_decode_pipe() {
    using namespace attn_decode_detail;
    constexpr int heads = 24, kv_heads = 8, hd = 128, d_rel = 16;
    constexpr int page_rows = 4096, extent = 1024, max_pages = 64;
    constexpr const char* kPipeEnv = "VESPERFORGE_INKLING2_GLOBAL_DECODE_PIPE";
    constexpr size_t kGiB = 1024ull * 1024 * 1024;
    constexpr size_t kLowBytes = 48ull * 1024 * 1024;
    constexpr size_t kHighBytes = 256ull * 1024 * 1024;
    constexpr size_t kTightWs = 36ull * kGiB;

    // 1. Tri-state env switch x working_set_bytes threshold matrix.
    const auto threshold_query = mx::zeros({1, 1, 60}, mx::bfloat16);
    const auto q_1m_t3 = mx::zeros({3, heads, hd}, mx::bfloat16);
    constexpr int threshold_48m = static_cast<int>(kLowBytes / 256);
    constexpr int threshold_256m = static_cast<int>(kHighBytes / 256);
    constexpr int splits_1m_t3 = 3914;  // 148.8 MiB temp buffer (48 MiB < 148.8 MiB < 256 MiB)
    const std::array<size_t, 6> working_sets{
        0, 24 * kGiB, kTightWs - 1, kTightWs, 48 * kGiB, 192 * kGiB};
    const std::array<std::pair<const char*, int>, 4> env_modes{{
        {"0", 0}, {"1", 1}, {nullptr, -1}, {"auto", -1}
    }};
    for (const auto& [env_val, expected_mode] : env_modes) {
        EnvGuard guard(kPipeEnv, env_val);
        check(global_decode_pipe_mode() == expected_mode, "global_decode_pipe_mode mismatch");
        for (size_t ws : working_sets) {
            const size_t expected_min =
                (expected_mode == 1 || (expected_mode < 0 && ws > 0 && ws < kTightWs))
                    ? kLowBytes
                    : kHighBytes;
            check(global_decode_pipe_min_bytes(expected_mode, ws) == expected_min,
                  "global_decode_pipe_min_bytes mismatch");
            const auto tag = " mode=" + std::to_string(expected_mode) + " ws=" + std::to_string(ws);
            if (expected_mode == 0) {
                check(bound_global_decode_group_size(threshold_query, 60, threshold_48m, 128, ws) == 0,
                      "mode=0 must disable pipe at 48 MiB" + tag);
                check(bound_global_decode_group_size(threshold_query, 60, threshold_256m, 128, ws) == 0,
                      "mode=0 must disable pipe at 256 MiB" + tag);
                check(bound_global_decode_group_size(q_1m_t3, hd, splits_1m_t3, 32, ws) == 0,
                      "mode=0 must disable pipe at 1:1M t=3" + tag);
            } else if (expected_min == kLowBytes) {
                check(bound_global_decode_group_size(threshold_query, 60, threshold_48m - 1, 128, ws) == 0,
                      "global decode chained below 48 MiB" + tag);
                check(bound_global_decode_group_size(threshold_query, 60, threshold_48m, 128, ws) == 22,
                      "global decode missed inclusive 48 MiB threshold" + tag);
                check(bound_global_decode_group_size(q_1m_t3, hd, splits_1m_t3, 32, ws) == 6,
                      "1:1M t=3 must chain under 48 MiB threshold" + tag);
            } else {
                check(bound_global_decode_group_size(threshold_query, 60, threshold_48m, 128, ws) == 0,
                      "global decode chained at 48 MiB under 256 MiB threshold" + tag);
                check(bound_global_decode_group_size(threshold_query, 60, threshold_256m - 1, 128, ws) == 0,
                      "global decode chained below 256 MiB" + tag);
                check(bound_global_decode_group_size(threshold_query, 60, threshold_256m, 128, ws) == 22,
                      "global decode missed inclusive 256 MiB threshold" + tag);
                check(bound_global_decode_group_size(q_1m_t3, hd, splits_1m_t3, 32, ws) == 0,
                      "1:1M t=3 must stay unchained at >=36 GiB working set" + tag);
            }
        }
    }

    // 2. End-to-end 0-ULP parity and fence count checks across PIPE="1", auto, and PIPE="0".
    std::mt19937 rng(572);
    const auto rel = rand_bf16({extent, d_rel}, rng);
    PagedKvPool pool(kv_heads, hd, page_rows, max_pages * page_rows);
    for (int i = 0; i < max_pages; ++i) {
        const auto k = mx::random::uniform(-0.2f, 0.2f, {page_rows, kv_heads, hd},
                                           mx::bfloat16, mx::random::key(2 * i));
        const auto v = mx::random::uniform(-0.2f, 0.2f, {page_rows, kv_heads, hd},
                                           mx::bfloat16, mx::random::key(2 * i + 1));
        pool.append(k, v);
        const auto& page = pool.raw_page(i);
        mx::eval(page.k, page.v);
    }
    {
        EnvGuard force_low(kPipeEnv, "1");
        for (int width : {1, 4}) {
            const int t = width == 1 ? 8 : 4;
            const int rows = width * t;
            const int q_elements = rows * heads * hd;
            const auto backing = rand_bf16({q_elements + 2}, rng);
            const auto q = mx::reshape(mx::slice(backing, {2}, {q_elements + 2}), {rows, heads, hd});
            const auto r = rand_bf16({rows, heads, d_rel}, rng);
            const auto sink = rand_f32({rows, heads}, rng);
            mx::eval(q, r, sink, rel);
            check(q.offset() == 4, "global decode query must retain its 4-byte offset");
            const std::vector<const PagedKvPool*> sources(width, &pool);
            for (int pages : {1, 8, 16, 17, 33, 64}) {
                const int context = pages * page_rows;
                const std::vector<int> starts(width, context - t), lengths(width, context);
                const auto run = [&] {
                    return inkling2_global_attention_batch(q, r, sink, rel, sources, starts, lengths,
                                                           extent, hd, d_rel);
                };
                global_decode_pipe_enabled = false;
                const auto expected = run();
                global_decode_pipe_enabled = true;
                const auto fences = global_decode_pipe_fences;
                const auto actual = run();
                const uint64_t expected_fences = width == 1 ? (pages == 33 ? 2 : pages == 64 ? 3 : 0)
                                                            : (pages == 64 ? 12 : 0);
                const auto label = " pages=" + std::to_string(pages) + " width=" + std::to_string(width);
                check(global_decode_pipe_fences - fences == expected_fences, "global decode wait count" + label);
                check(bits_equal(actual, expected), "global decode pipe changed output bits" + label);
            }
        }
    }

    // Verify width=1, t=8, pages=64 (< 256 MiB) uses 0 fences in auto (>= 36 GiB) and PIPE="0"
    // while matching PIPE="1" and global_decode_pipe_enabled=false at 0 ULP.
    {
        constexpr int t = 8;
        const int context = max_pages * page_rows;
        const auto q = rand_bf16({t, heads, hd}, rng);
        const auto r = rand_bf16({t, heads, d_rel}, rng);
        const auto sink = rand_f32({t, heads}, rng);
        mx::eval(q, r, sink);
        const std::vector<const PagedKvPool*> sources{&pool};
        const std::vector<int> starts{context - t}, lengths{context};
        const auto run = [&] {
            return inkling2_global_attention_batch(q, r, sink, rel, sources, starts, lengths,
                                                   extent, hd, d_rel);
        };
        global_decode_pipe_enabled = false;
        const auto ref_disabled = run();
        global_decode_pipe_enabled = true;

        Array ref_pipe1 = ref_disabled;
        {
            EnvGuard g1(kPipeEnv, "1");
            const auto f0 = global_decode_pipe_fences;
            ref_pipe1 = run();
            check(global_decode_pipe_fences - f0 == 3, "PIPE=1 must emit 3 fences at w=1 t=8 pages=64");
            check(bits_equal(ref_pipe1, ref_disabled), "PIPE=1 must match disabled at 0 ULP");
        }
        {
            EnvGuard g0(kPipeEnv, "0");
            const auto f0 = global_decode_pipe_fences;
            const auto out0 = run();
            check(global_decode_pipe_fences - f0 == 0, "PIPE=0 must emit 0 fences at w=1 t=8 pages=64");
            check(bits_equal(out0, ref_pipe1) && bits_equal(out0, ref_disabled),
                  "PIPE=0 must match PIPE=1 and disabled at 0 ULP");
        }
        {
            EnvGuard ga(kPipeEnv, nullptr);
            const auto f0 = global_decode_pipe_fences;
            const auto out_auto = run();
            const size_t host_ws = global_decode_working_set_bytes();
            const uint64_t expected_auto_fences = (host_ws > 0 && host_ws < kTightWs) ? 3 : 0;
            check(global_decode_pipe_fences - f0 == expected_auto_fences,
                  "auto mode fence count mismatch at w=1 t=8 pages=64");
            check(bits_equal(out_auto, ref_pipe1) && bits_equal(out_auto, ref_disabled),
                  "auto mode must match PIPE=1 and disabled at 0 ULP");
        }
    }

    // 3. CPU and empty-query guards.
    {
        EnvGuard force_low(kPipeEnv, "1");
        const auto empty_query = mx::zeros({0, heads, hd}, mx::bfloat16);
        const auto empty_sink = mx::zeros({0, heads}, mx::float32);
        const auto fences = global_decode_pipe_fences;
        mx::set_default_device(mx::Device::cpu);
        check(bound_global_decode_group_size(threshold_query, 60, threshold_48m, 128) == 0,
              "CPU decode must use the lazy path");
        BoundGlobalDecodeMerge empty(empty_query, empty_sink, hd, threshold_48m, 128);
        check(empty.finish().size() == 0 && global_decode_pipe_fences == fences,
              "empty decode must finish without a GPU fence");
        mx::set_default_device(mx::Device::gpu);
        check(bound_global_decode_group_size(empty_query, hd, threshold_48m, 128) == 0,
              "empty GPU query must bypass chaining");
    }
    std::cout << "PASS: global_decode_pipe (max_ulp=0)\n";
}

void test_global_pipe_special_rows() {
    using namespace attn_decode_detail;
    constexpr int heads = 6, hd = 32, stride = hd + 4;
    const auto q = mx::zeros({1, heads, hd}, mx::bfloat16);
    const auto sink = mx::zeros({1, heads}, mx::float32);
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const auto inf = std::numeric_limits<float>::infinity();
    const std::array special{nan, inf, -inf, std::numeric_limits<float>::denorm_min(), -0.0f, 0.0f};
    std::vector<Array> clean, poisoned;
    for (int batch = 0; batch < 9; ++batch) {
        std::array<float, heads * stride> normal{};
        for (int head = 0; head < heads; ++head) {
            normal[head * stride] = 1.0f + static_cast<float>(batch);
            normal[head * stride + hd + 1] = 1.0f;
        }
        clean.emplace_back(normal.data(), mx::Shape{1, 1, heads, stride}, mx::float32);
        for (int head = 0; head + 1 < heads; ++head) {
            if (batch == 3 || batch == 4) normal[head * stride] = special[head];
        }
        poisoned.emplace_back(normal.data(), mx::Shape{1, 1, heads, stride}, mx::float32);
    }
    const auto reference = merge_bound_partials(poisoned, sink, 1, heads, hd);
    BoundGlobalDecodeMerge merge(q, sink, hd, 320000, poisoned.size());
    const auto fences = global_decode_pipe_fences;
    for (const auto& part : poisoned) {
        merge.query();
        merge.push(part);
    }
    const auto out = merge.finish();
    check(global_decode_pipe_fences - fences == 3, "special-row merge must cross three groups");
    check(bits_equal(out, reference), "chaining changed NaN, infinity, subnormal or signed zero bits");
    const auto last_head = [](const Array& a) { return mx::slice(a, {0, heads - 1, 0}, {1, heads, hd}); };
    check(bits_equal(last_head(out), last_head(merge_bound_partials(clean, sink, 1, heads, hd))),
          "a poisoned head changed an adjacent clean head");
    std::cout << "PASS: global_pipe_special_rows (max_ulp=0)\n";
}

void test_mtp_ring_wrap_and_rope() {
    constexpr int hd = 32, kv_heads = 2, heads = 6, t_len = 8;
    constexpr int long_pos = 20000, window = 16384;
    auto cfg = Inkling2Config::mini_synthetic();
    cfg.max_position_embeddings = 1048576;
    Inkling2Session session(cfg);
    std::mt19937 rng(3005);
    constexpr int tail = 24;
    const auto k = rand_bf16({long_pos + tail, kv_heads, hd}, rng, 0.9f);
    const auto v = rand_bf16({long_pos + tail, kv_heads, hd}, rng, 0.9f);
    const auto q = rand_bf16({t_len, heads, hd}, rng, 1.0f);
    const auto kb = rand_bf16({t_len, kv_heads, hd}, rng);
    const auto vb = rand_bf16({t_len, kv_heads, hd}, rng);
    const auto slice = [&](const Array& x, int begin, int end) {
        return mx::slice(x, {begin, 0, 0}, {end, kv_heads, hd});
    };
    for (int layer = 0; layer < 3; ++layer) {
        auto& ring = session.mtp_kv(layer).swa_ring;
        const int layer_window = cfg.mtp_window_size(layer);
        check(ring.ring_capacity() == layer_window + 16, "MTP has the wrong capacity");
        const int short_pos = 8192;
        int previous = 0;
        for (int pos : {short_pos, long_pos}) {
            ring.append(slice(k, previous, pos), slice(v, previous, pos));
            previous = pos;
            const int begin = std::max(0, pos - layer_window);
            const int origin = pos <= window ? 0 : begin;
            const auto rq = mtp_apply_rope(q, pos - origin, cfg.mtp_rope_theta);
            const auto rkb = mtp_apply_rope(kb, pos - origin, cfg.mtp_rope_theta);
            auto actual = mtp_context_attention(q, kb, vb, ring, pos, cfg.mtp_rope_theta);
            auto ref = mtp_noncausal_attention(rq, {
                {mtp_apply_rope(slice(k, begin, pos), begin - origin, cfg.mtp_rope_theta), slice(v, begin, pos)},
                {rkb, vb}}, heads, kv_heads, hd);
            check(bits_equal(actual, ref), "raw MTP ring RoPE output differs at layer "
                  + std::to_string(layer) + " position " + std::to_string(pos));
        }
    }

    const auto match = [&] {
        for (int layer = 0; layer < 3; ++layer) {
            const auto& ring = session.mtp_kv(layer).swa_ring;
            check(ring.length() == long_pos, "MTP rollback restored the wrong position");
            const int begin = long_pos - ring.window_size();
            auto [actual_k, actual_v] = ring.read_window(long_pos);
            check(bits_equal(actual_k, slice(k, begin, long_pos))
                  && bits_equal(actual_v, slice(v, begin, long_pos)), "MTP rollback changed live KV");
        }
    };
    const auto append = [&](int count) {
        for (int layer = 0; layer < 3; ++layer) {
            session.mtp_kv(layer).append(slice(k, long_pos, long_pos + count),
                                         slice(v, long_pos, long_pos + count));
        }
    };
    session.set_position(long_pos);
    match();
    auto mark = session.capture_step_mark();
    append(8);
    session.restore_step_mark(mark);
    match();
    auto savepoint = session.savepoint();
    append(tail);
    session.rollback(savepoint);
    match();
    session.commit(savepoint);
    check(session.mtp_kv(1).swa_ring.ring_capacity() == 16400, "MTP L1 does not have 16K + slack");
    std::cout << "PASS: mtp_ring_wrap_and_rope (max_ulp=0)\n";
}

void test_mtp_noncausal_and_fused_markov_argmax() {
    std::mt19937 rng(3003);
    const int num_q = 24;
    const int num_kv = 8;
    const int hd = 128;

    // 1. MTP non-causal Split-K over 9K paged global + 8-token draft block.
    Array q_blk = rand_bf16({8, num_q, hd}, rng, 0.2f);
    Array k_p0 = rand_bf16({4096, num_kv, hd}, rng, 0.2f);
    Array v_p0 = rand_bf16({4096, num_kv, hd}, rng, 0.2f);
    Array k_p1 = rand_bf16({4096, num_kv, hd}, rng, 0.2f);
    Array v_p1 = rand_bf16({4096, num_kv, hd}, rng, 0.2f);
    Array k_p2 = rand_bf16({808, num_kv, hd}, rng, 0.2f);
    Array v_p2 = rand_bf16({808, num_kv, hd}, rng, 0.2f);
    Array k_blk = rand_bf16({8, num_kv, hd}, rng, 0.2f);
    Array v_blk = rand_bf16({8, num_kv, hd}, rng, 0.2f);
    std::vector<std::pair<Array, Array>> chunks = {
        {k_p0, v_p0}, {k_p1, v_p1}, {k_p2, v_p2}, {k_blk, v_blk}
    };

    Array out_m2 = mtp_noncausal_attention(q_blk, chunks, num_q, num_kv, hd);
    Array ref_mtp = ref_mtp_noncausal(q_blk, chunks, num_q, num_kv, hd);
    const float mtp_diff = max_abs_diff(out_m2, ref_mtp);
    check(mtp_diff < 1e-4f, "MTP Split-K noncausal max_abs_diff >= 1e-4: " + std::to_string(mtp_diff));

    // 2. Monotonic fused fold_w argmax on real V=200058, rank=256 (7 steps) vs baseline softcap+argmax.
    const int vocab = 200058;
    const int rank = 256;
    const float softcap = 30.0f;
    Array fold_w = rand_bf16({vocab, rank}, rng, 0.2f);
    Array fold_b = rand_f32({vocab}, rng, 0.5f);
    mx::eval({fold_w, fold_b});

    for (int step = 0; step < 7; ++step) {
        Array base_k = rand_f32({1, vocab}, rng, 2.0f);
        Array latent = rand_bf16({1, rank}, rng, 0.5f);

        Array tok_m2 = inkling2_markov_fused_argmax_metal(base_k, fold_b, latent, fold_w);
        Array delta_ref = linear_project(latent, fold_w, true, mx::float32);
        Array raw_ref = base_k + mx::reshape(fold_b, {1, vocab}) + delta_ref;
        Array capped_ref = Array(softcap, mx::float32) * mx::tanh(raw_ref / Array(softcap, mx::float32));
        Array tok_m1 = mx::argmax(capped_ref, -1);
        mx::eval({tok_m2, tok_m1});

        const int32_t id_m2 = tok_m2.item<int32_t>();
        const int32_t id_m1 = static_cast<int32_t>(tok_m1.item<uint32_t>());
        check(id_m2 == id_m1,
              "Markov fused argmax mismatch at step " + std::to_string(step) +
                  ": got " + std::to_string(id_m2) + " expected " + std::to_string(id_m1));
    }

    // 3. Deterministic lowest-ID tie-breaking check.
    {
        Array zeros_base = mx::zeros({1, 64}, mx::float32);
        Array zeros_fb = mx::zeros({64}, mx::float32);
        Array zeros_lat = mx::zeros({1, 32}, mx::bfloat16);
        Array zeros_fw = mx::zeros({64, 32}, mx::bfloat16);
        Array tie_tok = inkling2_markov_fused_argmax_metal(zeros_base, zeros_fb, zeros_lat, zeros_fw);
        mx::eval(tie_tok);
        check(tie_tok.item<int32_t>() == 0, "tie-breaking must select lowest vocab ID 0");
    }

    std::cout << "PASS: mtp_noncausal_and_fused_markov_argmax (mtp_diff=" << mtp_diff
              << " markov_7step_0ulp=1)\n";
}

void test_markov_shortlist_and_fused_rnn() {
    std::mt19937 rng(4707);
    constexpr int vocab = 2048;
    constexpr int padded_vocab = 2112;
    constexpr int rank = 256;
    constexpr int d = 512;
    constexpr int w_lanes = 4;

    // Helper: produce an evaluated 1D flat 4B-offset slice (offset() == 4u) reshaped to `shape`.
    auto make_offset4 = [](const Array& src) -> Array {
        const size_t elem_bytes = src.itemsize();
        const int pad_elems = static_cast<int>(4u / elem_bytes);
        Array flat = mx::reshape(src, {static_cast<int>(src.size())});
        Array pad = mx::zeros({pad_elems}, src.dtype());
        Array big = mx::concatenate({pad, flat}, 0);
        mx::eval(big);
        Array sliced = mx::slice(big, {pad_elems}, {pad_elems + static_cast<int>(src.size())});
        Array shaped = mx::reshape(sliced, src.shape());
        mx::eval(shaped);
        check(shaped.offset() == 4u, "expected 4-byte slice offset");
        return shaped;
    };

    auto bit_equal = [](const Array& a, const Array& b) -> bool {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval({ac, bc});
        if (ac.shape() != bc.shape() || ac.dtype() != bc.dtype()) return false;
        return std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
    };

    // 1. Real evaluated 1D flat 4B slice (offset() == 4u) + padded_vocab > vocab zero-copy 0-ULP.
    {
        std::normal_distribution<float> nd(0.0f, 1.5f);
        std::vector<float> base_buf(static_cast<size_t>(w_lanes) * padded_vocab);
        for (float& v : base_buf) v = nd(rng);
        for (int w = 0; w < w_lanes; ++w) {
            base_buf[static_cast<size_t>(w) * padded_vocab + 100 + w * 400] = 24.0f;
        }
        Array base_pad = make_offset4(Array(base_buf.data(), {w_lanes, padded_vocab}, mx::float32));
        Array fold_b = make_offset4(rand_f32({vocab}, rng, 0.4f));
        Array fold_w = make_offset4(rand_bf16({vocab, rank}, rng, 0.04f));
        Array latent = make_offset4(rand_bf16({w_lanes, rank}, rng, 0.3f));

        Array s_rnn = make_offset4(rand_f32({w_lanes, rank}, rng, 0.5f));
        Array markov_w1 = make_offset4(rand_bf16({vocab, rank}, rng, 0.05f));
        Array h_draft = make_offset4(rand_bf16({w_lanes * 2, d}, rng, 0.2f));
        Array f_rnn = make_offset4(rand_bf16({w_lanes, d}, rng, 0.2f));
        Array rnn_proj_w = make_offset4(rand_bf16({3 * rank, 2 * rank + 2 * d}, rng, 0.03f));
        Array rnn_bias = make_offset4(rand_f32({3 * rank}, rng, 0.1f));
        const int32_t tok_vals[w_lanes] = {0, 17, vocab - 1, -1};
        Array prev_tok(tok_vals, {w_lanes}, mx::int32);
        mx::eval(prev_tok);

        // Verify fused pack + pack_proj + rnn_step + step_shortlist_winner against stock MLX at 0-ULP.
        Array w1_tok_ref = mx::take(markov_w1, prev_tok, 0);
        Array hk_ref = mx::slice(h_draft, {w_lanes, 0}, {2 * w_lanes, d});
        Array inp_ref = mx::concatenate({mx::astype(s_rnn, mx::bfloat16), w1_tok_ref, hk_ref, f_rnn}, -1);
        Array proj_raw_ref = linear_project(inp_ref, rnn_proj_w, true, mx::float32);
        Array proj_ref = proj_raw_ref + mx::reshape(rnn_bias, {1, 3 * rank});
        Array g_ref = mx::slice(proj_ref, {0, 0}, {w_lanes, rank});
        Array c_ref = mx::slice(proj_ref, {0, rank}, {w_lanes, 2 * rank});
        Array o_ref = mx::slice(proj_ref, {0, 2 * rank}, {w_lanes, 3 * rank});
        Array gate_ref = mx::sigmoid(g_ref);
        Array s_next_ref = gate_ref * s_rnn + (Array(1.0f, mx::float32) - gate_ref) * mx::tanh(c_ref);
        Array lat_ref = mx::astype(mx::tanh(o_ref), mx::bfloat16);

        const uint64_t rnn_before = markov_rnn_fused_calls;
        Array inp_got = inkling2_markov_rnn_pack_metal(s_rnn, markov_w1, prev_tok, h_draft, w_lanes, f_rnn);
        check(bit_equal(inp_got, inp_ref), "markov_rnn_pack offset()==4u 0-ULP mismatch");

        Array proj_got = inkling2_markov_rnn_pack_proj_metal(
            s_rnn, markov_w1, prev_tok, h_draft, w_lanes, f_rnn, rnn_proj_w);
        check(bit_equal(proj_got, proj_raw_ref), "markov_rnn_pack_proj offset()==4u 0-ULP mismatch");

        auto [s_step_got, lat_step_got] = inkling2_markov_rnn_step_metal(proj_got, rnn_bias, s_rnn);
        check(bit_equal(s_step_got, s_next_ref), "markov_rnn_step s_next offset()==4u 0-ULP mismatch");
        check(bit_equal(lat_step_got, lat_ref), "markov_rnn_step latent offset()==4u 0-ULP mismatch");

        auto sl = inkling2_markov_shortlist(base_pad, fold_b, fold_w, vocab);
        check(sl.has_value(), "expected shortlist to be active for vocab=2048 rank=256");
        check(sl->base_stride == padded_vocab, "shortlist must keep padded base_stride without copy");
        check(sl->base_logits.offset() == 4u, "shortlist must keep zero-copy offset()==4u base_logits");

        auto [s_sl_got, lat_sl_got, cand_got] = inkling2_markov_rnn_step_shortlist_winner_metal(
            proj_got, rnn_bias, s_rnn, fold_b, fold_w, *sl, 0);
        check(bit_equal(s_sl_got, s_next_ref), "markov_rnn_step_shortlist s_next 0-ULP mismatch");
        check(bit_equal(lat_sl_got, lat_ref), "markov_rnn_step_shortlist latent 0-ULP mismatch");
        check(markov_rnn_fused_calls > rnn_before, "markov_rnn_fused_calls did not increment");

        mx::eval(cand_got);
        const uint32_t* cptr = cand_got.data<uint32_t>();
        for (int w = 0; w < w_lanes; ++w) {
            check(cptr[w * 4] == 1u, "expected shortlist certification on peaked lane " + std::to_string(w));
        }

        const uint64_t sl_before = markov_shortlist_calls;
        Array tok_sl = inkling2_markov_fused_argmax_metal(
            sl->base_logits, fold_b, lat_sl_got, fold_w, &*sl, 0, &cand_got);
        check(markov_shortlist_calls == sl_before + 1, "markov_shortlist_calls did not increment by 1");
        Array base_unpad = mx::slice(base_pad, {0, 0}, {w_lanes, vocab});
        Array tok_full = inkling2_markov_fused_argmax_metal(base_unpad, fold_b, lat_sl_got, fold_w);
        check(bit_equal(tok_sl, tok_full), "shortlist argmax offset()==4u 0-ULP mismatch vs full scan");
    }

    // 2. Non-finite isolation (qNaN, +Inf, -Inf, -0.0f) and exact cross-interval tie-breaking.
    {
        std::vector<float> base_buf(static_cast<size_t>(w_lanes) * vocab, -1.0f);
        // Lane 0: finite clear peak at 311.
        base_buf[0 * vocab + 311] = 20.0f;
        // Lane 1: qNaN injected at 700, finite peak at 500.
        base_buf[1 * vocab + 500] = 18.0f;
        base_buf[1 * vocab + 700] = std::numeric_limits<float>::quiet_NaN();
        // Lane 2: +Inf at 900 and 1200 (lowest-ID +Inf must win), -Inf at 42.
        base_buf[2 * vocab + 900] = std::numeric_limits<float>::infinity();
        base_buf[2 * vocab + 1200] = std::numeric_limits<float>::infinity();
        base_buf[2 * vocab + 42] = -std::numeric_limits<float>::infinity();
        // Lane 3: exact tie across intervals with -0.0f vs +0.0f (lowest ID 13 must win).
        for (int v = 0; v < vocab; ++v) base_buf[3 * vocab + v] = -5.0f;
        base_buf[3 * vocab + 13] = -0.0f;
        base_buf[3 * vocab + 14] = 0.0f;
        base_buf[3 * vocab + 1025] = 0.0f;

        Array base_nf(base_buf.data(), {w_lanes, vocab}, mx::float32);
        Array fold_b = mx::zeros({vocab}, mx::float32);
        Array fold_w = mx::zeros({vocab, rank}, mx::bfloat16);
        Array latent = mx::zeros({w_lanes, rank}, mx::bfloat16);
        mx::eval({base_nf, fold_b, fold_w, latent});

        auto sl = inkling2_markov_shortlist(base_nf, fold_b, fold_w, vocab);
        check(sl.has_value(), "shortlist build failed on non-finite isolation test");
        Array cand = inkling2_markov_shortlist_winner_metal(
            sl->base_logits, fold_b, latent, fold_w, *sl, 0, w_lanes);
        Array tok_sl = inkling2_markov_fused_argmax_metal(
            sl->base_logits, fold_b, latent, fold_w, &*sl, 0, &cand);
        Array tok_full = inkling2_markov_fused_argmax_metal(base_nf, fold_b, latent, fold_w);
        mx::eval({cand, tok_sl, tok_full});

        const uint32_t* cptr = cand.data<uint32_t>();
        check(cptr[0 * 4] == 1u, "lane 0 finite peak must certify without cross-lane contamination");
        check(cptr[1 * 4] == 0u, "lane 1 qNaN must reject shortlist certification");
        check(cptr[2 * 4] == 0u, "lane 2 +-Inf must reject shortlist certification");
        check(cptr[3 * 4] == 2u, "lane 3 exact tie must not certify shortlist");
        check(bit_equal(tok_sl, tok_full), "non-finite/tie shortlist fallback mismatch vs full scan");
        const int32_t* tptr = tok_sl.data<int32_t>();
        check(tptr[0] == 311, "lane 0 expected 311");
        check(tptr[2] == 900, "lane 2 expected lowest-ID +Inf 900");
        check(tptr[3] == 13, "lane 3 expected lowest-ID tie 13 (-0.0f == +0.0f)");
    }

    // 3. Fallback guards: W=0, vocab < 512, VESPERFORGE_INKLING2_MARKOV_SHORTLIST=0, CPU device.
    {
        Array empty_base = mx::zeros({0, vocab}, mx::float32);
        Array empty_lat = mx::zeros({0, rank}, mx::bfloat16);
        Array empty_s = mx::zeros({0, rank}, mx::float32);
        Array empty_tok = mx::zeros({0}, mx::int32);
        Array empty_h = mx::zeros({0, d}, mx::bfloat16);
        Array empty_f = mx::zeros({0, d}, mx::bfloat16);
        Array empty_proj = mx::zeros({0, 3 * rank}, mx::float32);
        Array fb = mx::zeros({vocab}, mx::float32);
        Array fw = mx::zeros({vocab, rank}, mx::bfloat16);
        Array pw = mx::zeros({3 * rank, 2 * rank + 2 * d}, mx::bfloat16);
        Array rb = mx::zeros({3 * rank}, mx::float32);

        check(inkling2_markov_fused_argmax_metal(empty_base, fb, empty_lat, fw).shape(0) == 0,
              "W=0 argmax must return empty");
        check(inkling2_markov_rnn_pack_metal(empty_s, fw, empty_tok, empty_h, 0, empty_f).shape(0) == 0,
              "W=0 rnn_pack must return empty");
        check(inkling2_markov_rnn_pack_proj_metal(empty_s, fw, empty_tok, empty_h, 0, empty_f, pw).shape(0) == 0,
              "W=0 rnn_pack_proj must return empty");
        check(inkling2_markov_rnn_step_metal(empty_proj, rb, empty_s).first.shape(0) == 0,
              "W=0 rnn_step must return empty");

        // vocab < 512 must return nullopt shortlist.
        Array small_b = mx::zeros({1, 256}, mx::float32);
        Array small_fb = mx::zeros({256}, mx::float32);
        Array small_fw = mx::zeros({256, rank}, mx::bfloat16);
        check(!inkling2_markov_shortlist(small_b, small_fb, small_fw, 256).has_value(),
              "vocab < 512 must disable shortlist");

        // VESPERFORGE_INKLING2_MARKOV_SHORTLIST=0 must disable shortlist.
        Array b1 = mx::zeros({1, vocab}, mx::float32);
        setenv("VESPERFORGE_INKLING2_MARKOV_SHORTLIST", "0", 1);
        check(!inkling2_markov_shortlist(b1, fb, fw, vocab).has_value(),
              "VESPERFORGE_INKLING2_MARKOV_SHORTLIST=0 must disable shortlist");
        unsetenv("VESPERFORGE_INKLING2_MARKOV_SHORTLIST");

        // CPU device guard.
        {
            mx::Device prev_dev = mx::default_device();
            mx::set_default_device(mx::Device::cpu);
            check(!inkling2_markov_shortlist(b1, fb, fw, vocab).has_value(),
                  "CPU device must disable shortlist");
            Array lat1 = mx::zeros({1, rank}, mx::bfloat16);
            Array cpu_tok = inkling2_markov_fused_argmax_metal(b1, fb, lat1, fw);
            mx::eval(cpu_tok);
            check(cpu_tok.item<int32_t>() == 0, "CPU fallback argmax expected 0");
            mx::set_default_device(prev_dev);
        }
    }

    std::cout << "PASS: markov_shortlist_and_fused_rnn (offset4=0ulp, nan_tie=0ulp, guards=ok)\n";
}

// ---------------------------------------------------------------------------
// Same-process ABBA Microbenchmark (--bench [--200k])
// ---------------------------------------------------------------------------

template <typename FnA, typename FnB>
void run_abba(const std::string& label, int warmup, int iters, FnA&& fn_a, FnB&& fn_b) {
    auto measure = [&](auto&& fn) -> double {
        for (int i = 0; i < warmup; ++i) {
            Array out = fn();
            mx::eval(out);
        }
        mx::synchronize();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            Array out = fn();
            mx::eval(out);
        }
        mx::synchronize();
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    };
    const double a1 = measure(fn_a);
    const double b1 = measure(fn_b);
    const double b2 = measure(fn_b);
    const double a2 = measure(fn_a);
    const double avg_a = 0.5 * (a1 + a2);
    const double avg_b = 0.5 * (b1 + b2);
    const double speedup = avg_a / std::max(avg_b, 1e-9);
    std::printf("BENCH %-34s | ref=%8.3f ms | opt=%8.3f ms | speedup=%6.2fx  (A1=%.3f B1=%.3f B2=%.3f A2=%.3f)\n",
                label.c_str(), avg_a, avg_b, speedup, a1, b1, b2, a2);
}

void run_benchmarks(bool include_200k) {
    std::cout << "\n=== Inkling-2 Attention & MTP ABBA Microbenchmarks (NAX="
              << (mx::metal::is_nax_available() ? "1" : "0") << ") ===\n";
    std::mt19937 rng(4242);
    const int num_q = 24;
    const int num_kv = 8;
    const int hd = 128;
    const int d_rel = 16;
    const int window = 1024;
    const int rel_extent = 1024;

    Array rel_proj_t = rand_bf16({rel_extent, d_rel}, rng, 0.15f);
    mx::eval(rel_proj_t);

    // 1. SWA-1040 benchmarks.
    {
        Array k_swa = rand_bf16({1040, num_kv, hd}, rng, 0.2f);
        Array v_swa = rand_bf16({1040, num_kv, hd}, rng, 0.2f);
        SwaRingKvCache ring(num_kv, hd, window, 16);
        ring.append(k_swa, v_swa);
        std::vector<SwaRingKvCache> rings4;
        for (int i = 0; i < 4; ++i) {
            rings4.emplace_back(num_kv, hd, window, 16);
            rings4.back().append(k_swa, v_swa);
        }
        std::vector<const SwaRingKvCache*> rptrs = {&rings4[0], &rings4[1], &rings4[2], &rings4[3]};
        std::vector<int> pos4 = {1039, 1039, 1039, 1039};

        Array q1024 = rand_bf16({1024, num_q, hd}, rng, 0.2f);
        Array r1024 = rand_bf16({1024, num_q, d_rel}, rng, 0.2f);
        Array s1024 = rand_bf16({1024, num_q}, rng, 0.2f);
        Array q8 = mx::slice(q1024, {0, 0, 0}, {8, num_q, hd});
        Array r8 = mx::slice(r1024, {0, 0, 0}, {8, num_q, d_rel});
        Array s8 = mx::slice(s1024, {0, 0}, {8, num_q});
        Array q4 = mx::slice(q1024, {0, 0, 0}, {4, num_q, hd});
        Array r4 = mx::slice(r1024, {0, 0, 0}, {4, num_q, d_rel});
        Array s4 = mx::slice(s1024, {0, 0}, {4, num_q});
        Array q1 = mx::slice(q1024, {0, 0, 0}, {1, num_q, hd});
        Array r1 = mx::slice(r1024, {0, 0, 0}, {1, num_q, d_rel});
        Array s1 = mx::slice(s1024, {0, 0}, {1, num_q});
        mx::eval({q1024, r1024, s1024, ring.raw_k(), ring.raw_v()});

        run_abba("SWA-1040 Prefill T=1024", 2, 5,
                 [&] { return ref_swa_attention(q1024, r1024, s1024, rel_proj_t, ring, 0, window, rel_extent, hd, d_rel); },
                 [&] { return inkling2_swa_attention_metal(q1024, r1024, s1024, rel_proj_t, ring, 0, window, rel_extent, hd, d_rel); });
        run_abba("SWA-1040 Decode W=1", 4, 20,
                 [&] { return ref_swa_attention(q1, r1, s1, rel_proj_t, ring, 1039, window, rel_extent, hd, d_rel); },
                 [&] { return inkling2_swa_attention_metal(q1, r1, s1, rel_proj_t, ring, 1039, window, rel_extent, hd, d_rel); });
        run_abba("SWA-1040 Decode W=4 batch", 4, 20,
                 [&] {
                     std::vector<Array> out;
                     for (int i = 0; i < 4; ++i) {
                         out.push_back(ref_swa_attention(
                             mx::slice(q4, {i, 0, 0}, {i + 1, num_q, hd}),
                             mx::slice(r4, {i, 0, 0}, {i + 1, num_q, d_rel}),
                             mx::slice(s4, {i, 0}, {i + 1, num_q}),
                             rel_proj_t, rings4[static_cast<size_t>(i)], 1039, window, rel_extent, hd, d_rel));
                     }
                     return mx::concatenate(out, 0);
                 },
                 [&] { return inkling2_swa_attention_batch(q4, r4, s4, rel_proj_t, rptrs, pos4, window, rel_extent, hd, d_rel); });
        run_abba("SWA-1040 Verify q=8", 4, 20,
                 [&] { return ref_swa_attention(q8, r8, s8, rel_proj_t, ring, 1032, window, rel_extent, hd, d_rel); },
                 [&] { return inkling2_swa_attention_metal(q8, r8, s8, rel_proj_t, ring, 1032, window, rel_extent, hd, d_rel); });
    }

    // 2. Global 9K benchmarks (and optional 200K).
    mx::random::seed(8081);
    std::vector<int> ctx_list = {9216};
    if (include_200k) ctx_list.push_back(200704);
    for (int ctx : ctx_list) {
        const std::string tag = (ctx < 20000) ? "Global-9K" : "Global-200K";
        std::vector<PagedKvPool> pools;
        std::vector<const PagedKvPool*> pptrs;
        for (int lane = 0; lane < 4; ++lane) {
            pools.emplace_back(num_kv, hd, 4096, 1048576);
            for (int pos = 0; pos < ctx; pos += 4096) {
                const mx::Shape shape{std::min(4096, ctx - pos), num_kv, hd};
                pools.back().append(
                    mx::random::uniform(-0.2f, 0.2f, shape, mx::bfloat16),
                    mx::random::uniform(-0.2f, 0.2f, shape, mx::bfloat16));
                const auto& page = pools.back().raw_page(pos / 4096);
                mx::eval({page.k, page.v});
            }
        }
        for (const auto& pool : pools) pptrs.push_back(&pool);
        const auto& pool = pools[0];

        Array q1024 = rand_bf16({1024, num_q, hd}, rng, 0.2f);
        Array r1024 = rand_bf16({1024, num_q, d_rel}, rng, 0.2f);
        Array s1024 = rand_bf16({1024, num_q}, rng, 0.2f);
        Array q8 = mx::slice(q1024, {0, 0, 0}, {8, num_q, hd});
        Array r8 = mx::slice(r1024, {0, 0, 0}, {8, num_q, d_rel});
        Array s8 = mx::slice(s1024, {0, 0}, {8, num_q});
        Array q4 = mx::slice(q1024, {0, 0, 0}, {4, num_q, hd});
        Array r4 = mx::slice(r1024, {0, 0, 0}, {4, num_q, d_rel});
        Array s4 = mx::slice(s1024, {0, 0}, {4, num_q});
        Array q1 = mx::slice(q1024, {0, 0, 0}, {1, num_q, hd});
        Array r1 = mx::slice(r1024, {0, 0, 0}, {1, num_q, d_rel});
        Array s1 = mx::slice(s1024, {0, 0}, {1, num_q});
        mx::eval({q1024, r1024, s1024});

        const int pf_iters = (ctx < 20000) ? 4 : 2;
        const int dec_iters = (ctx < 20000) ? 16 : 6;
        run_abba(tag + " Prefill T=1024", 1, pf_iters,
                 [&] { return ref_global_attention(q1024, r1024, s1024, rel_proj_t, pool, ctx - 1024, ctx, rel_extent, hd, d_rel); },
                 [&] { return inkling2_global_attention_paged(q1024, r1024, s1024, rel_proj_t, pool, ctx - 1024, ctx, rel_extent, hd, d_rel); });
        run_abba(tag + " Decode W=1", 2, dec_iters,
                 [&] { return ref_global_attention(q1, r1, s1, rel_proj_t, pool, ctx - 1, ctx, rel_extent, hd, d_rel); },
                 [&] { return inkling2_global_attention_paged(q1, r1, s1, rel_proj_t, pool, ctx - 1, ctx, rel_extent, hd, d_rel); });
        std::vector<int> pos4 = {ctx - 1, ctx - 1, ctx - 1, ctx - 1};
        std::vector<int> len4 = {ctx, ctx, ctx, ctx};
        run_abba(tag + " Decode W=4", 2, dec_iters,
                 [&] {
                     std::vector<Array> out;
                     for (int i = 0; i < 4; ++i) {
                         out.push_back(ref_global_attention(
                             mx::slice(q4, {i, 0, 0}, {i + 1, num_q, hd}),
                             mx::slice(r4, {i, 0, 0}, {i + 1, num_q, d_rel}),
                             mx::slice(s4, {i, 0}, {i + 1, num_q}),
                             rel_proj_t, *pptrs[static_cast<size_t>(i)], ctx - 1, ctx, rel_extent, hd, d_rel));
                     }
                     return mx::concatenate(out, 0);
                 },
                 [&] { return inkling2_global_attention_batch(q4, r4, s4, rel_proj_t, pptrs, pos4, len4, rel_extent, hd, d_rel); });
        run_abba(tag + " Verify q=8", 2, dec_iters,
                 [&] { return ref_global_attention(q8, r8, s8, rel_proj_t, pool, ctx - 8, ctx, rel_extent, hd, d_rel); },
                 [&] { return inkling2_global_attention_paged(q8, r8, s8, rel_proj_t, pool, ctx - 8, ctx, rel_extent, hd, d_rel); });
    }

    // 3. MTP 9K noncausal + 7-step Markov RNN benchmarks.
    {
        Array q_blk = rand_bf16({8, num_q, hd}, rng, 0.2f);
        Array kp0 = rand_bf16({4096, num_kv, hd}, rng, 0.2f);
        Array vp0 = rand_bf16({4096, num_kv, hd}, rng, 0.2f);
        Array kp1 = rand_bf16({4096, num_kv, hd}, rng, 0.2f);
        Array vp1 = rand_bf16({4096, num_kv, hd}, rng, 0.2f);
        Array kp2 = rand_bf16({1024, num_kv, hd}, rng, 0.2f);
        Array vp2 = rand_bf16({1024, num_kv, hd}, rng, 0.2f);
        Array kb = rand_bf16({8, num_kv, hd}, rng, 0.2f);
        Array vb = rand_bf16({8, num_kv, hd}, rng, 0.2f);
        mx::eval({q_blk, kp0, vp0, kp1, vp1, kp2, vp2, kb, vb});
        std::vector<std::pair<Array, Array>> chunks = {{kp0, vp0}, {kp1, vp1}, {kp2, vp2}, {kb, vb}};
        run_abba("MTP-9K NonCausal Attn q=8", 4, 20,
                 [&] { return ref_mtp_noncausal(q_blk, chunks, num_q, num_kv, hd); },
                 [&] { return mtp_noncausal_attention(q_blk, chunks, num_q, num_kv, hd); });

        const int vocab = 200058;
        const int rank = 256;
        Array fold_w = rand_bf16({vocab, rank}, rng, 0.2f);
        Array fold_b = rand_f32({vocab}, rng, 0.5f);
        Array base7 = rand_f32({7, vocab}, rng, 2.0f);
        Array lat7 = rand_bf16({7, rank}, rng, 0.5f);
        mx::eval({fold_w, fold_b, base7, lat7});
        run_abba("MTP Markov 7-step Head V=200058", 2, 10,
                 [&] {
                     std::vector<Array> outs;
                     for (int k = 0; k < 7; ++k) {
                         Array bk = mx::slice(base7, {k, 0}, {k + 1, vocab});
                         Array lk = mx::slice(lat7, {k, 0}, {k + 1, rank});
                         Array delta = linear_project(lk, fold_w, true, mx::float32);
                         Array raw = bk + mx::reshape(fold_b, {1, vocab}) + delta;
                         Array capped = Array(30.0f, mx::float32) * mx::tanh(raw / Array(30.0f, mx::float32));
                         Array arg = mx::argmax(capped, -1);
                         mx::eval(arg);
                         outs.push_back(arg);
                     }
                     return mx::concatenate(outs, 0);
                 },
                 [&] {
                     std::vector<Array> outs;
                     for (int k = 0; k < 7; ++k) {
                         Array bk = mx::slice(base7, {k, 0}, {k + 1, vocab});
                         Array lk = mx::slice(lat7, {k, 0}, {k + 1, rank});
                         outs.push_back(inkling2_markov_fused_argmax_metal(bk, fold_b, lk, fold_w));
                     }
                     return mx::concatenate(outs, 0);
                 });
    }
}

void run_global_decode_probe(bool long_context) {
    constexpr int heads = 24, kv_heads = 8, dim = 128, d_rel = 16, extent = 1024;
    constexpr int page_rows = 4096;
    mx::random::seed(3550);
    const auto random = [](const mx::Shape& shape) {
        return mx::random::uniform(-0.2f, 0.2f, shape, mx::bfloat16);
    };
    const auto rel = random({extent, d_rel});
    const int cores = attn_decode_detail::global_gpu_cores();
    std::cout << "Scheduling core bound " << cores << "\n";
    for (const auto& [context, width] : {std::pair{8192, 1}, {8192, 4}, {200704, 1},
                                        {200704, 4}, {1003520, 1}}) {
        if (context > 200704 && !long_context) continue;
        // Rotate independently allocated layers on each iteration to avoid SLC reuse.
        const int layers = context > 200704 ? 2 : 8;
        std::vector<PagedKvPool> pools;
        for (int i = 0; i < layers * width; ++i) {
            pools.emplace_back(kv_heads, dim, page_rows, context);
            for (int pos = 0; pos < context; pos += page_rows) {
                const int rows = std::min(page_rows, context - pos);
                pools.back().append(random({rows, kv_heads, dim}), random({rows, kv_heads, dim}));
                const auto& page = pools.back().raw_page(pos / page_rows);
                mx::eval({page.k, page.v});
            }
        }
        for (int t : {1, 2, 4, 8}) {
            const auto q = random({width * t, heads, dim});
            const auto r = random({width * t, heads, d_rel});
            const auto sink = mx::astype(random({width * t, heads}), mx::float32);
            mx::eval({q, r, sink, rel});
            std::vector<int> starts(width, context - t);
            std::vector<int> lengths(width, context);
            const auto run = [&](bool candidate, int layer) {
                std::vector<const PagedKvPool*> sources;
                for (int lane = 0; lane < width; ++lane) sources.push_back(&pools[layer * width + lane]);
                if (candidate) {
                    return inkling2_global_attention_batch(q, r, sink, rel, sources, starts, lengths,
                                                           extent, dim, d_rel);
                }
                std::vector<Array> rows;
                for (int lane = 0; lane < width; ++lane) {
                    rows.push_back(inkling2_global_attention_decode(
                        mx::slice(q, {lane * t, 0, 0}, {(lane + 1) * t, heads, dim}),
                        mx::slice(r, {lane * t, 0, 0}, {(lane + 1) * t, heads, d_rel}),
                        mx::slice(sink, {lane * t, 0}, {(lane + 1) * t, heads}),
                        rel, *sources[lane], starts[lane], context, extent, dim, d_rel));
                }
                return width == 1 ? rows[0] : mx::concatenate(rows, 0);
            };
            check(bits_equal(run(false, 0), run(true, 0)), "probe failed 0 ULP");
            const int iters = context < 20000 ? 32 : context > 200704 ? 4 : 16;
            const auto measure = [&](bool candidate) {
                const auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) mx::eval(run(candidate, i % layers));
                mx::synchronize();
                return std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count() / iters;
            };
            for (int i = 0; i < layers; ++i) {
                mx::eval(run(false, i));
                mx::eval(run(true, i));
            }
            const double a1 = measure(false);
            const double b1 = measure(true);
            const double b2 = measure(true);
            const double a2 = measure(false);
            const double a = (a1 + a2) / 2.0;
            const double b = (b1 + b2) / 2.0;
            const double gb = double(context) * width * kv_heads * dim * 4 / 1e9;
            std::printf("Global rows=%d W=%d t=%d | %.3f -> %.3f ms/layer | %.1f -> %.1f GB/s | "
                        "ABBA %.3f %.3f %.3f %.3f ms | max_ulp=0\n",
                        context, width, t, a, b, gb * 1000.0 / a, gb * 1000.0 / b, a1, b1, b2, a2);
            std::fflush(stdout);
        }
        pools.clear();
        mx::synchronize();
        mx::clear_cache();
    }
}

void run_mtp_window_probe() {
    constexpr int heads = 24, kv_heads = 8, dim = 128, page_rows = 4096, t = 8;
    constexpr float theta = 1000000.0f;
    mx::random::seed(3560);
    const auto random = [](const mx::Shape& shape) {
        return mx::random::uniform(-0.3f, 0.3f, shape, mx::bfloat16);
    };
    const auto q = random({t, heads, dim});
    const auto kb = random({t, kv_heads, dim});
    const auto vb = random({t, kv_heads, dim});
    mx::eval({q, kb, vb});
    for (int context : {8192, 200000, 1000000}) {
        PagedKvPool pool(kv_heads, dim, page_rows, 1048576);
        SwaRingKvCache ring(kv_heads, dim, kMtpLongWindow, 16);
        for (int pos = 0; pos < context; pos += page_rows) {
            const int rows = std::min(page_rows, context - pos);
            const auto k = random({rows, kv_heads, dim});
            const auto v = random({rows, kv_heads, dim});
            pool.append(mtp_apply_rope(k, pos, theta), v);
            ring.append(k, v);
            const auto& page = pool.raw_page(pos / page_rows);
            mx::eval({page.k, page.v, ring.raw_k(), ring.raw_v()});
        }
        size_t aliased_bytes = 0;
        size_t bytes_to_read = 0;
        for (size_t i = 0; i < pool.page_count(); ++i) {
            const auto& raw = pool.raw_page(i);
            auto [k, v] = pool.read_page(i, pool.page_valid_rows(i, context));
            mx::eval({k, v});
            if (k.data<uint16_t>() == raw.k.data<uint16_t>()) aliased_bytes += k.nbytes();
            if (v.data<uint16_t>() == raw.v.data<uint16_t>()) aliased_bytes += v.nbytes();
            bytes_to_read += k.nbytes() + v.nbytes();
        }
        const auto legacy = [&] {
            std::vector<std::pair<Array, Array>> chunks;
            for (size_t i = 0; i < pool.page_count(); ++i) {
                chunks.push_back(pool.read_page(i, pool.page_valid_rows(i, context)));
            }
            chunks.emplace_back(mtp_apply_rope(kb, context, theta), vb);
            return mtp_noncausal_attention(mtp_apply_rope(q, context, theta), chunks, heads, kv_heads, dim);
        };
        const auto bounded = [&] { return mtp_context_attention(q, kb, vb, ring, context, theta); };
        if (context <= kMtpLongWindow) check(bits_equal(legacy(), bounded()), "full-shape MTP parity failed");
        std::printf("MTP rows=%d old_alloc=%zu ring_alloc=%zu read_page_alias=%zu/%zu bytes\n",
                    context, pool.allocated_bytes(), ring.allocated_bytes(), aliased_bytes, bytes_to_read);
        run_abba("MTP L1 " + std::to_string(context), 2, context > 20000 ? 4 : 20, legacy, bounded);
        std::fflush(stdout);
    }
}

}  // namespace

// The NAX remote-page candidate: full remote 256-row splits in groups of up to eight pages,
// folded online on each flush via `decode_split_pass2_step_metal`, gated to `t_len >= 4`,
// with the crossing page split between NAX and the SIMT pass 1.
void test_nax_remote_decode() {
    constexpr int hd = 128, heads = 24, kv_heads = 8, d_rel = 16, extent = 1024;
    std::mt19937 rng(2026);
    const auto rel = rand_bf16({extent, d_rel}, rng);
    const auto rel_wide = rand_bf16({extent + kDecodeSplitBlockK, d_rel}, rng);
    const auto max_abs = [](const Array& a, const Array& b) {
        return mx::max(mx::abs(mx::astype(a, mx::float32) - mx::astype(b, mx::float32))).item<float>();
    };

    // 1. Self-check: gating (t_len < 4 -> 0 NAX launches & 0 ULP vs SIMT), multi-flush
    //    grouping, crossing-page split, poisoned tail, and W=1..4 width self-consistency.
    for (const auto& [page_rows, live_rows] : {std::pair{512, 10 * 512 + 1024 + 300},
                                               std::pair{kDefaultKvPageRows, 9 * kDefaultKvPageRows + 257}}) {
        constexpr int poison_rows = 64;
        PagedKvPool pool(kv_heads, hd, page_rows, live_rows + poison_rows);
        for (int first = 0; first < live_rows; first += page_rows) {
            const int n = std::min(page_rows, live_rows - first);
            pool.append(rand_bf16({n, kv_heads, hd}, rng), rand_bf16({n, kv_heads, hd}, rng));
            const auto& page = pool.raw_page(first / page_rows);
            mx::eval({page.k, page.v});
        }
        for (int t_len : {1, 2, 3, 4, 5, 6, 7, 8}) {
            const auto q = rand_bf16({t_len, heads, hd}, rng, 1.0f);
            const auto r = rand_bf16({t_len, heads, d_rel}, rng);
            const auto sink = rand_bf16({t_len, heads}, rng);
            const int start = live_rows - t_len;
            const auto stock = inkling2_global_attention_decode(q, r, sink, rel, pool, start, live_rows, extent, hd,
                                                                d_rel, false);
            const uint64_t before = attn_decode_detail::nax_remote_launches;
            const auto nax = inkling2_global_attention_decode(q, r, sink, rel, pool, start, live_rows, extent, hd,
                                                              d_rel, true);
            mx::eval({stock, nax});
            if (t_len < 4) {
                check(attn_decode_detail::nax_remote_launches == before,
                      "t_len < 4 must stay on SIMT with zero NAX launches (T=" + std::to_string(t_len) + ")");
                check(bits_equal(nax, stock),
                      "t_len < 4 under nax_sdpa=true must match SIMT at 0 ULP (T=" + std::to_string(t_len) + ")");
                continue;
            }
            // Full remote pages, then the crossing page: one launch per 8 full pages plus one.
            const int remote_end = start - extent;
            const int full_pages = (remote_end + 1) / page_rows;
            const uint64_t expected = static_cast<uint64_t>((full_pages + 7) / 8) +
                ((remote_end + 1 - full_pages * page_rows) / kDecodeSplitBlockK > 0 ? 1 : 0);
            check(attn_decode_detail::nax_remote_launches - before == expected,
                  "NAX remote decode must batch eight full pages per launch (T=" + std::to_string(t_len) + ")");
            check(mx::all(mx::isfinite(nax)).item<bool>(), "NAX remote decode returned non-finite attention");
            const float error = max_abs(nax, stock);
            check(error < 5e-3f, "NAX remote decode drifted " + std::to_string(error) + " at T=" +
                  std::to_string(t_len) + " page_rows=" + std::to_string(page_rows));
            // The crossing page keeps relative bias and causal clip on the SIMT pass: moving
            // rel_extent by one split changes only which splits NAX takes.
            const auto shifted = inkling2_global_attention_decode(q, r, sink, rel_wide, pool, start, live_rows,
                                                                  extent + kDecodeSplitBlockK, hd, d_rel, true);
            const auto shifted_stock = inkling2_global_attention_decode(
                q, r, sink, rel_wide, pool, start, live_rows, extent + kDecodeSplitBlockK, hd, d_rel, false);
            check(max_abs(shifted, shifted_stock) < 5e-3f, "NAX crossing page split drifted");
        }

        // Width self-consistency: W=1..4 batched decode under nax_sdpa=true matches per-lane
        // decode at 0 ULP for both narrow t=1 (batched SIMT merge, zero NAX launches) and wide
        // t=4,8 (NAX active on every lane).
        for (int t_len : {1, 4, 8}) {
            constexpr int width = 4;
            const auto qb = rand_bf16({width * t_len, heads, hd}, rng, 1.0f);
            const auto rb = rand_bf16({width * t_len, heads, d_rel}, rng);
            const auto sb = rand_bf16({width * t_len, heads}, rng);
            const std::array<const PagedKvPool*, width> pools{&pool, &pool, &pool, &pool};
            const std::array<int, width> starts{live_rows - t_len, live_rows - t_len,
                                                live_rows - t_len, live_rows - t_len};
            const std::array<int, width> ends{live_rows, live_rows, live_rows, live_rows};
            const uint64_t before = attn_decode_detail::nax_remote_launches;
            const auto batched = inkling2_global_attention_batch(
                qb, rb, sb, rel, pools, starts, ends, extent, hd, d_rel, true);
            if (t_len < 4) {
                check(batched.primitive().name() == std::string("CustomKernel"),
                      "W=4 t=1 batch under nax_sdpa=true must run batched CustomKernel");
                const auto name = std::get<0>(
                    static_cast<const mx::fast::CustomKernel&>(batched.primitive()).state());
                check(name.find("vf_inkling2_global_merge_") != std::string::npos,
                      "W=4 t=1 batch under nax_sdpa=true must use vf_inkling2_global_merge_, got " + name);
            }
            mx::eval(batched);
            if (t_len < 4) {
                check(attn_decode_detail::nax_remote_launches == before,
                      "W=4 t=1 batch under nax_sdpa=true must stay on batched SIMT");
            } else {
                const int remote_end = starts[0] - extent;
                const int full_pages = (remote_end + 1) / page_rows;
                const uint64_t expected_per_lane = static_cast<uint64_t>((full_pages + 7) / 8) +
                    ((remote_end + 1 - full_pages * page_rows) / kDecodeSplitBlockK > 0 ? 1 : 0);
                check(attn_decode_detail::nax_remote_launches - before == width * expected_per_lane,
                      "W=4 t=" + std::to_string(t_len) + " batch must launch NAX on every lane");
            }
            std::vector<Array> per_lane;
            for (int lane = 0; lane < width; ++lane) {
                per_lane.push_back(inkling2_global_attention_decode(
                    mx::slice(qb, {lane * t_len, 0, 0}, {(lane + 1) * t_len, heads, hd}),
                    mx::slice(rb, {lane * t_len, 0, 0}, {(lane + 1) * t_len, heads, d_rel}),
                    mx::slice(sb, {lane * t_len, 0}, {(lane + 1) * t_len, heads}),
                    rel, pool, starts[lane], ends[lane], extent, hd, d_rel, true));
            }
            check(bits_equal(batched, mx::concatenate(per_lane, 0)),
                  "W=4 batched NAX decode differs from per-lane decode at t=" + std::to_string(t_len));
        }

        // Poisoned rows past the live length stay unread.
        const auto q = rand_bf16({5, heads, hd}, rng, 1.0f);
        const auto r = rand_bf16({5, heads, d_rel}, rng);
        const auto sink = rand_bf16({5, heads}, rng);
        const int start = live_rows - 5;
        const auto clean = inkling2_global_attention_decode(q, r, sink, rel, pool, start, live_rows, extent, hd, d_rel,
                                                            true);
        const auto poison = mx::full({poison_rows, kv_heads, hd}, std::numeric_limits<float>::quiet_NaN(),
                                     mx::bfloat16);
        pool.append(poison, poison);
        const auto poisoned = inkling2_global_attention_decode(q, r, sink, rel, pool, start, live_rows, extent, hd,
                                                               d_rel, true);
        check(bits_equal(poisoned, clean), "NAX remote decode read the poisoned tail");
    }

    // Flush boundary cases: 0 full pages (crossing page only), 3 full pages, exact 8 full pages
    // with zero crossing remote splits, exact 16 full pages, total_len=0, and a small rel_extent
    // where nax_remote_pass1 binds a physical page carrying a NaN tail.
    {
        constexpr int page_rows = 512, t_len = 4;
        const auto q = rand_bf16({t_len, heads, hd}, rng, 1.0f);
        const auto r = rand_bf16({t_len, heads, d_rel}, rng);
        const auto sink = rand_bf16({t_len, heads}, rng);
        struct FlushCase {
            int live_rows;
            int total_len;
            uint64_t expected_launches;
        };
        const std::array<FlushCase, 5> cases{{
            {extent + 300, extent + 300, 1},                    // full_pages=0, crossing remote_splits=1
            {3 * page_rows + extent + 300, 3 * page_rows + extent + 300, 2},  // full_pages=3 + crossing
            {8 * page_rows + extent + t_len, 8 * page_rows + extent + t_len, 1},  // exact 8 full pages, crossing remote_splits=0
            {16 * page_rows + extent + 300, 16 * page_rows + extent + 300, 3},    // exact 16 full pages + crossing
            {page_rows, 0, 0},                                  // total_len=0
        }};
        for (const auto& tc : cases) {
            PagedKvPool pool(kv_heads, hd, page_rows, tc.live_rows);
            for (int first = 0; first < tc.live_rows; first += page_rows) {
                const int n = std::min(page_rows, tc.live_rows - first);
                pool.append(rand_bf16({n, kv_heads, hd}, rng), rand_bf16({n, kv_heads, hd}, rng));
            }
            const int start = std::max(0, tc.live_rows - t_len);
            const uint64_t before = attn_decode_detail::nax_remote_launches;
            const auto nax = inkling2_global_attention_decode(q, r, sink, rel, pool, start, tc.total_len,
                                                              extent, hd, d_rel, true);
            const auto stock = inkling2_global_attention_decode(q, r, sink, rel, pool, start, tc.total_len,
                                                                extent, hd, d_rel, false);
            mx::eval({nax, stock});
            check(attn_decode_detail::nax_remote_launches - before == tc.expected_launches,
                  "unexpected NAX launch count for flush boundary live=" + std::to_string(tc.live_rows) +
                  " total=" + std::to_string(tc.total_len));
            check(mx::all(mx::isfinite(nax)).item<bool>(), "NAX flush boundary returned non-finite output");
            if (tc.total_len == 0) {
                check(bits_equal(nax, stock), "total_len=0 must match stock at 0 ULP");
            } else {
                check(max_abs(nax, stock) < 5e-3f, "NAX flush boundary drifted");
            }
        }

        // Small rel_extent=64: crossing page has 1 remote split (rows 0..255) and a poisoned tail
        // starting at row 330 in the same physical page bound by nax_remote_pass1.
        constexpr int small_extent = 64, live_small = page_rows + 330, poison_small = 64;
        const auto rel_small = rand_bf16({small_extent, d_rel}, rng);
        PagedKvPool pool_small(kv_heads, hd, page_rows, live_small + poison_small);
        pool_small.append(rand_bf16({page_rows, kv_heads, hd}, rng), rand_bf16({page_rows, kv_heads, hd}, rng));
        pool_small.append(rand_bf16({330, kv_heads, hd}, rng), rand_bf16({330, kv_heads, hd}, rng));
        const int start_small = live_small - t_len;
        const uint64_t before_small = attn_decode_detail::nax_remote_launches;
        const auto clean_small = inkling2_global_attention_decode(q, r, sink, rel_small, pool_small, start_small,
                                                                  live_small, small_extent, hd, d_rel, true);
        mx::eval(clean_small);
        check(attn_decode_detail::nax_remote_launches - before_small == 2,
              "small extent crossing page must launch NAX for full page and crossing split");
        const auto nan_tail = mx::full({poison_small, kv_heads, hd}, std::numeric_limits<float>::quiet_NaN(),
                                       mx::bfloat16);
        pool_small.append(nan_tail, nan_tail);
        const auto poisoned_small = inkling2_global_attention_decode(q, r, sink, rel_small, pool_small, start_small,
                                                                     live_small, small_extent, hd, d_rel, true);
        check(bits_equal(poisoned_small, clean_small),
              "nax_remote_pass1 read poisoned NaN tail on bound crossing physical page");
    }

    // 2. Self-check: online Pass 2 step (`decode_split_pass2_step_metal`) matches single-shot
    //    concatenated `decode_split_pass2_metal<true>` at 0 ULP across multi-flush chunkings,
    //    empty splits (l <= 0), poisoned physical tails, cross-step NaN propagation, large-span m
    //    underflow, first chunk < 8, and invalid-argument guards.
    {
        constexpr float nan = std::numeric_limits<float>::quiet_NaN();
        constexpr float inf = std::numeric_limits<float>::infinity();
        const Array dummy = mx::zeros({1}, mx::float32);

        // Guard checks on invalid dimensions.
        for (const auto& [bad_splits, bad_t, bad_h] : {std::tuple{-1, 4, heads},
                                                       std::tuple{1, 0, heads},
                                                       std::tuple{1, 4, 0}}) {
            bool threw = false;
            try {
                (void)attn_decode_detail::decode_split_pass2_step_metal(
                    dummy, dummy, dummy, dummy, dummy, dummy, dummy, bad_splits, bad_t, bad_h, hd, true, true);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            check(threw, "decode_split_pass2_step_metal must reject invalid dimensions");
        }

        const std::vector<std::vector<int>> split_groups_list = {
            {3},
            {1, 8, 3},
            {16},
            {16, 16, 16},
            {16, 7, 13, 1, 9},
            {128, 128, 3, 5},
        };
        for (int t_len : {4, 5, 8}) {
            const auto sink = rand_bf16({t_len, heads}, rng);
            for (const auto& groups : split_groups_list) {
                std::vector<Array> ms_logical, ls_logical, accs_logical;
                std::vector<Array> ms_padded, ls_padded, accs_padded;
                int total_splits = 0;
                for (int n : groups) {
                    const int stored = n + 8;
                    const int row_count = stored * t_len * heads;
                    std::vector<float> mv(row_count, nan), lv(row_count, 1.0f), av(row_count * hd, nan);
                    std::uniform_real_distribution<float> val(-4.0f, 4.0f);
                    for (int s = 0; s < n; ++s) {
                        for (int q_i = 0; q_i < t_len; ++q_i) {
                            for (int h = 0; h < heads; ++h) {
                                const int idx = (s * t_len + q_i) * heads + h;
                                // Mix empty splits (l = 0, -1, -inf) with poisoned m/acc into live splits.
                                if (h == 0 || (h == 1 && s % 2 == 0) || (h == 2 && s == n - 1)) {
                                    lv[idx] = (s % 3 == 0) ? 0.0f : ((s % 3 == 1) ? -1.0f : -inf);
                                    mv[idx] = nan;
                                    continue;
                                }
                                mv[idx] = val(rng);
                                lv[idx] = 0.1f + std::abs(val(rng));
                                for (int d = 0; d < hd; ++d) av[idx * hd + d] = val(rng);
                            }
                        }
                    }
                    Array mp(mv.data(), {stored, t_len, heads}, mx::float32);
                    Array lp(lv.data(), {stored, t_len, heads}, mx::float32);
                    Array ap(av.data(), {stored, t_len, heads, hd}, mx::float32);
                    ms_logical.push_back(mx::slice(mp, {0, 0, 0}, {n, t_len, heads}));
                    ls_logical.push_back(mx::slice(lp, {0, 0, 0}, {n, t_len, heads}));
                    accs_logical.push_back(mx::slice(ap, {0, 0, 0, 0}, {n, t_len, heads, hd}));
                    ms_padded.push_back(std::move(mp));
                    ls_padded.push_back(std::move(lp));
                    accs_padded.push_back(std::move(ap));
                    total_splits += n;
                }
                Array m_run = dummy, l_run = dummy, acc_run = dummy, online_out = dummy;
                for (size_t i = 0; i < groups.size(); ++i) {
                    const bool first = (i == 0);
                    const bool last = (i + 1 == groups.size());
                    auto step = attn_decode_detail::decode_split_pass2_step_metal(
                        m_run, l_run, acc_run, ms_padded[i], ls_padded[i], accs_padded[i],
                        sink, groups[i], t_len, heads, hd, first, last);
                    if (last) {
                        online_out = std::move(step[3]);
                    } else {
                        m_run = std::move(step[0]);
                        l_run = std::move(step[1]);
                        acc_run = std::move(step[2]);
                    }
                }
                const Array m_all = ms_logical.size() == 1 ? ms_logical[0] : mx::concatenate(ms_logical, 0);
                const Array l_all = ls_logical.size() == 1 ? ls_logical[0] : mx::concatenate(ls_logical, 0);
                const Array acc_all = accs_logical.size() == 1 ? accs_logical[0] : mx::concatenate(accs_logical, 0);
                const Array single_shot = attn_decode_detail::decode_split_pass2_metal<true>(
                    m_all, l_all, acc_all, sink, total_splits, t_len, heads, hd, true);
                check(mx::all(mx::isfinite(online_out)).item<bool>(),
                      "empty split or poisoned tail leaked into online Pass 2 output");
                check(bits_equal(online_out, single_shot),
                      "online Pass 2 step must match single-shot Pass 2 at 0 ULP (t=" +
                      std::to_string(t_len) + " total_splits=" + std::to_string(total_splits) + ")");
            }
        }

        // All-empty splits with sink = -inf must output exact 0.0f without NaN.
        {
            constexpr int t_len = 4;
            const Array neg_inf_sink = mx::full({t_len, heads}, -inf, mx::bfloat16);
            const Array m_empty = mx::full({9, t_len, heads}, nan, mx::float32);
            const Array l_empty = mx::zeros({9, t_len, heads}, mx::float32);
            const Array acc_empty = mx::full({9, t_len, heads, hd}, nan, mx::float32);
            const auto step0 = attn_decode_detail::decode_split_pass2_step_metal(
                dummy, dummy, dummy, m_empty, l_empty, acc_empty, neg_inf_sink, 9, t_len, heads, hd, true, false);
            const auto out = attn_decode_detail::decode_split_pass2_step_metal(
                step0[0], step0[1], step0[2], m_empty, l_empty, acc_empty, neg_inf_sink, 9, t_len, heads, hd,
                false, true)[3];
            check(bits_equal(out, mx::zeros({t_len, heads, hd}, mx::bfloat16)),
                  "all-empty splits with sink=-inf must output exact zeros");
        }

        // Cross-step live NaN propagation: live NaN in acc_part and isolated NaN in l_part.
        {
            constexpr int t_len = 4;
            const auto sink = rand_bf16({t_len, heads}, rng);
            const auto m0 = rand_f32({9, t_len, heads}, rng, 1.0f);
            const auto l0 = mx::ones({9, t_len, heads}, mx::float32);
            auto a0 = rand_f32({9, t_len, heads, hd}, rng, 1.0f);
            a0 = mx::slice_update(a0, mx::full({1, 1, 1, 1}, nan, mx::float32), {2, 1, 3, 0}, {3, 2, 4, 1});
            const auto m1 = rand_f32({5, t_len, heads}, rng, 1.0f);
            const auto l1 = mx::ones({5, t_len, heads}, mx::float32);
            const auto a1 = rand_f32({5, t_len, heads, hd}, rng, 1.0f);
            const auto s0 = attn_decode_detail::decode_split_pass2_step_metal(
                dummy, dummy, dummy, m0, l0, a0, sink, 9, t_len, heads, hd, true, false);
            const auto out_acc_nan = attn_decode_detail::decode_split_pass2_step_metal(
                s0[0], s0[1], s0[2], m1, l1, a1, sink, 5, t_len, heads, hd, false, true)[3];
            const auto ref_acc_nan = attn_decode_detail::decode_split_pass2_metal<true>(
                mx::concatenate({m0, m1}, 0), mx::concatenate({l0, l1}, 0), mx::concatenate({a0, a1}, 0),
                sink, 14, t_len, heads, hd, true);
            check(mx::isnan(mx::slice(out_acc_nan, {1, 3, 0}, {2, 4, 1})).item<bool>(),
                  "cross-step live acc NaN must propagate to final output");
            check(bits_equal(out_acc_nan, ref_acc_nan),
                  "cross-step live acc NaN must match single-shot Pass 2");

            // Isolated l_part = NaN in step 1 must stay NaN (not swallowed to 0.0f by inv_l guard).
            const auto l1_nan = mx::slice_update(l1, mx::full({1, 1, 1}, nan, mx::float32),
                                                 {1, 2, 5}, {2, 3, 6});
            const auto s0_clean = attn_decode_detail::decode_split_pass2_step_metal(
                dummy, dummy, dummy, m0, l0, rand_f32({9, t_len, heads, hd}, rng, 1.0f),
                sink, 9, t_len, heads, hd, true, false);
            const auto out_l_nan = attn_decode_detail::decode_split_pass2_step_metal(
                s0_clean[0], s0_clean[1], s0_clean[2], m1, l1_nan, a1, sink, 5, t_len, heads, hd,
                false, true)[3];
            check(mx::all(mx::isnan(mx::slice(out_l_nan, {2, 5, 0}, {3, 6, hd}))).item<bool>(),
                  "isolated l_part=NaN must propagate as NaN through inv_l");
        }

        // Large-span m (+120 vs -120 across carry in both directions) underflows cleanly at 0 ULP.
        for (const auto& [m_first, m_second] : {std::pair{-120.0f, 120.0f}, std::pair{120.0f, -120.0f}}) {
            constexpr int t_len = 5;
            const auto sink = mx::full({t_len, heads}, -120.0f, mx::bfloat16);
            const auto m0 = mx::full({8, t_len, heads}, m_first, mx::float32);
            const auto l0 = mx::ones({8, t_len, heads}, mx::float32);
            const auto a0 = rand_f32({8, t_len, heads, hd}, rng, 1.0f);
            const auto m1 = mx::full({4, t_len, heads}, m_second, mx::float32);
            const auto l1 = mx::ones({4, t_len, heads}, mx::float32);
            const auto a1 = rand_f32({4, t_len, heads, hd}, rng, 1.0f);
            const auto s0 = attn_decode_detail::decode_split_pass2_step_metal(
                dummy, dummy, dummy, m0, l0, a0, sink, 8, t_len, heads, hd, true, false);
            const auto out_span = attn_decode_detail::decode_split_pass2_step_metal(
                s0[0], s0[1], s0[2], m1, l1, a1, sink, 4, t_len, heads, hd, false, true)[3];
            const auto ref_span = attn_decode_detail::decode_split_pass2_metal<true>(
                mx::concatenate({m0, m1}, 0), mx::concatenate({l0, l1}, 0), mx::concatenate({a0, a1}, 0),
                sink, 12, t_len, heads, hd, true);
            check(mx::all(mx::isfinite(out_span)).item<bool>(), "large-span m carry produced non-finite output");
            check(bits_equal(out_span, ref_span), "large-span m carry must match single-shot Pass 2 at 0 ULP");
        }
    }

    // 3. Self-check: multi-flush peak memory stays at or below the SIMT baseline.
    //    At 32 pages (131072 rows) and T=8, eliminating split concatenation keeps the single
    //    lazy MLX graph peak at or below SIMT (about 49.3 MiB vs 49.5 MiB, delta <= 2 MiB)
    //    without inserting mid-graph synchronous eval stalls.
    {
        constexpr int page_rows = kDefaultKvPageRows;
        constexpr int pages = 32;
        constexpr int live_rows = pages * page_rows;
        constexpr int t_len = 8;
        PagedKvPool pool(kv_heads, hd, page_rows, live_rows);
        for (int p = 0; p < pages; ++p) {
            pool.append(rand_bf16({page_rows, kv_heads, hd}, rng),
                        rand_bf16({page_rows, kv_heads, hd}, rng));
            const auto& raw = pool.raw_page(static_cast<size_t>(p));
            mx::eval({raw.k, raw.v});
        }
        const auto q = rand_bf16({t_len, heads, hd}, rng, 1.0f);
        const auto r = rand_bf16({t_len, heads, d_rel}, rng);
        const auto sink = rand_bf16({t_len, heads}, rng);
        mx::eval({q, r, sink});

        // Warm up both paths once before resetting peak counters.
        mx::eval(inkling2_global_attention_decode(q, r, sink, rel, pool, live_rows - t_len, live_rows,
                                                  extent, hd, d_rel, false));
        mx::eval(inkling2_global_attention_decode(q, r, sink, rel, pool, live_rows - t_len, live_rows,
                                                  extent, hd, d_rel, true));
        mx::synchronize();
        mx::clear_cache();

        mx::reset_peak_memory();
        const size_t base_simt = mx::get_active_memory();
        {
            Array out_simt = inkling2_global_attention_decode(q, r, sink, rel, pool, live_rows - t_len,
                                                              live_rows, extent, hd, d_rel, false);
            mx::eval(out_simt);
        }
        mx::synchronize();
        const size_t peak_simt = mx::get_peak_memory();
        mx::clear_cache();

        mx::reset_peak_memory();
        const size_t base_nax = mx::get_active_memory();
        const uint64_t launches_before = attn_decode_detail::nax_remote_launches;
        {
            Array out_nax = inkling2_global_attention_decode(q, r, sink, rel, pool, live_rows - t_len,
                                                             live_rows, extent, hd, d_rel, true);
            mx::eval(out_nax);
            check(mx::all(mx::isfinite(out_nax)).item<bool>(),
                  "NAX online peak test returned non-finite output");
        }
        mx::synchronize();
        const size_t peak_nax = mx::get_peak_memory();
        mx::clear_cache();
        check(attn_decode_detail::nax_remote_launches - launches_before == 5,
              "32-page T=8 peak test must execute 5 NAX launches (4 full 8-page groups + 1 crossing page)");

        const double simt_temp_mib = double(peak_simt > base_simt ? peak_simt - base_simt : 0) / (1024.0 * 1024.0);
        const double nax_temp_mib = double(peak_nax > base_nax ? peak_nax - base_nax : 0) / (1024.0 * 1024.0);
        const double delta_mib = nax_temp_mib - simt_temp_mib;
        std::cout << "  NAX online peak (32p T=8): simt_temp=" << simt_temp_mib
                  << " MiB, nax_temp=" << nax_temp_mib << " MiB, delta=" << delta_mib << " MiB\n";
        check(delta_mib <= 2.0,
              "NAX online reduction peak must stay at or below SIMT peak (delta <= 2 MiB), got delta=" +
              std::to_string(delta_mib) + " MiB");
    }

    // 4. Self-check: short contexts without a full remote split keep the SIMT path bit for bit,
    //    plus FP32 reference tolerance (< 5e-5 relative L2), process self-test, and env-off guard.
    {
        constexpr int page_rows = 512, live_rows = extent + 200;
        PagedKvPool pool(kv_heads, hd, page_rows, live_rows);
        for (int first = 0; first < live_rows; first += page_rows) {
            const int n = std::min(page_rows, live_rows - first);
            pool.append(rand_bf16({n, kv_heads, hd}, rng), rand_bf16({n, kv_heads, hd}, rng));
        }
        const auto q = rand_bf16({5, heads, hd}, rng, 1.0f);
        const auto r = rand_bf16({5, heads, d_rel}, rng);
        const auto sink = rand_bf16({5, heads}, rng);
        const uint64_t before = attn_decode_detail::nax_remote_launches;
        const auto nax = inkling2_global_attention_decode(q, r, sink, rel, pool, live_rows - 5, live_rows, extent, hd,
                                                          d_rel, true);
        const auto stock = inkling2_global_attention_decode(q, r, sink, rel, pool, live_rows - 5, live_rows, extent,
                                                            hd, d_rel, false);
        check(attn_decode_detail::nax_remote_launches == before, "short context must not launch NAX");
        check(bits_equal(nax, stock), "short context must keep the SIMT path");
    }

    // BF16 + BF16 probabilities: the FP32 attention of the NAX pass 1 stays within 5e-5
    // relative L2 of the SIMT pass 1 on a real 4096-row page with a long tail of large logits.
    if (mx::metal::is_nax_available()) {
        constexpr int rows = kDefaultKvPageRows;
        constexpr int splits = rows / kDecodeSplitBlockK;
        constexpr int gqa = heads / kv_heads;
        auto k = mx::astype(rand_bf16({rows, kv_heads, hd}, rng, 1.0f), mx::float32);
        std::vector<float> loud(rows, 1.0f);
        for (int row = 0; row < rows; row += 97) loud[static_cast<size_t>(row)] = 4.0f;
        k = mx::astype(k * mx::reshape(Array(loud.data(), {rows}, mx::float32), {rows, 1, 1}), mx::bfloat16);
        const auto v = rand_bf16({rows, kv_heads, hd}, rng, 1.0f);
        mx::eval({k, v});
        for (int t_len : {4, 5, 8}) {
            const auto q = rand_bf16({t_len, heads, hd}, rng, 1.5f);
            const auto r = mx::zeros({t_len, heads, d_rel}, mx::bfloat16);
            const auto sink = rand_bf16({t_len, heads}, rng);
            const Array keys[] = {k};
            const Array values[] = {v};
            const auto nax = attn_decode_detail::nax_remote_pass1(q, keys, values, rows, splits, hd, gqa);
            const auto simt = attn_decode_detail::decode_split_pass1_metal(
                q, r, sink, rel, k, v, rows + extent, 0, 0, rows, 0, 0, extent, splits, hd, d_rel, gqa,
                false, true, false, true, false);
            const auto exact = attn_decode_detail::merge_partials_fp32(simt[0], simt[1], simt[2], sink);
            const auto got = attn_decode_detail::merge_partials_fp32(nax[0], nax[1], nax[2], sink);
            const float drift = (mx::sqrt(mx::sum(mx::square(got - exact))) /
                                 mx::sqrt(mx::sum(mx::square(exact)))).item<float>();
            std::cout << "  NAX remote T=" << t_len << ": FP32 relative L2 " << drift << "\n";
            check(drift < 5e-5f, "NAX remote FP32 attention drifted " + std::to_string(drift) + " at T=" +
                  std::to_string(t_len));
        }
    }

    // The process self check runs the same kernels against the SIMT pass on any Metal 4 GPU
    // and restores the thread-local launch counter.
    const uint64_t self_test_before = attn_decode_detail::nax_remote_launches;
    check(nax_sdpa_self_test(), "NAX remote self check must pass");
    check(attn_decode_detail::nax_remote_launches == self_test_before,
          "NAX remote self check must not perturb nax_remote_launches");

    // `VESPERFORGE_INKLING2_NAX_SDPA=0` and GPUs without NAX keep the candidate off.
    setenv("VESPERFORGE_INKLING2_NAX_SDPA", "0", 1);
    check(!nax_sdpa_available(), "VESPERFORGE_INKLING2_NAX_SDPA=0 must disable the NAX candidate");
    unsetenv("VESPERFORGE_INKLING2_NAX_SDPA");
    if (!mx::metal::is_nax_available()) {
        check(!nax_sdpa_available(), "a GPU without NAX must keep the NAX candidate off");
    }
    std::cout << "PASS: nax_remote_decode (nax_available=" << nax_sdpa_available() << ")\n";
}

void run_nax_remote_probe() {
    constexpr int heads = 24, kv_heads = 8, dim = 128, d_rel = 16, extent = 1024;
    constexpr int page_rows = kDefaultKvPageRows;
    constexpr int context = 200704;
    constexpr int layers = 4;
    mx::random::seed(3570);
    const auto random = [](const mx::Shape& shape) {
        return mx::random::uniform(-0.2f, 0.2f, shape, mx::bfloat16);
    };
    const auto rel = random({extent, d_rel});
    mx::eval(rel);

    std::vector<PagedKvPool> pools;
    for (int i = 0; i < layers; ++i) {
        pools.emplace_back(kv_heads, dim, page_rows, context);
        for (int pos = 0; pos < context; pos += page_rows) {
            const int rows = std::min(page_rows, context - pos);
            pools.back().append(random({rows, kv_heads, dim}), random({rows, kv_heads, dim}));
            const auto& page = pools.back().raw_page(pos / page_rows);
            mx::eval({page.k, page.v});
        }
    }
    mx::synchronize();

    std::cout << "=== NAX Remote Decode ABBA + Peak Probe (ctx=" << context
              << ", nax_available=" << nax_sdpa_available() << ") ===\n";
    for (int t_len : {1, 4, 8}) {
        const auto q = random({t_len, heads, dim});
        const auto r = random({t_len, heads, d_rel});
        const auto sink = random({t_len, heads});
        mx::eval({q, r, sink});

        const auto run = [&](bool nax, int layer) {
            return inkling2_global_attention_decode(
                q, r, sink, rel, pools[static_cast<size_t>(layer)],
                context - t_len, context, extent, dim, d_rel, nax);
        };

        // Warmup
        for (int i = 0; i < layers; ++i) {
            mx::eval(run(false, i));
            mx::eval(run(true, i));
        }
        mx::synchronize();

        // Peak memory check on single layer
        mx::clear_cache();
        mx::reset_peak_memory();
        const size_t base_a = mx::get_active_memory();
        { Array out = run(false, 0); mx::eval(out); }
        mx::synchronize();
        const size_t peak_a = mx::get_peak_memory();
        mx::clear_cache();

        mx::reset_peak_memory();
        const size_t base_b = mx::get_active_memory();
        { Array out = run(true, 0); mx::eval(out); }
        mx::synchronize();
        const size_t peak_b = mx::get_peak_memory();
        mx::clear_cache();

        const double temp_a_mib = double(peak_a > base_a ? peak_a - base_a : 0) / (1024.0 * 1024.0);
        const double temp_b_mib = double(peak_b > base_b ? peak_b - base_b : 0) / (1024.0 * 1024.0);

        constexpr int iters = 16;
        const auto measure = [&](bool nax) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) mx::eval(run(nax, i % layers));
            mx::synchronize();
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count() / iters;
        };
        const double a1 = measure(false);
        const double b1 = measure(true);
        const double b2 = measure(true);
        const double a2 = measure(false);
        const double avg_a = 0.5 * (a1 + a2);
        const double avg_b = 0.5 * (b1 + b2);
        const double speedup = avg_a / std::max(avg_b, 1e-9);
        const Array out_a = run(false, 0);
        const Array out_b = run(true, 0);
        const bool exact_bits = bits_equal(out_a, out_b);
        const float max_err = max_abs_diff(out_a, out_b);
        std::printf("NAX-Probe ctx=%d rows=%d | simt=%.3f ms | nax=%.3f ms | speedup=%.3fx | "
                    "temp=%.1f->%.1f MiB (delta=%+.1f MiB) | 0ulp=%d max_abs=%.6f | "
                    "ABBA %.3f %.3f %.3f %.3f\n",
                    context, t_len, avg_a, avg_b, speedup,
                    temp_a_mib, temp_b_mib, temp_b_mib - temp_a_mib,
                    exact_bits ? 1 : 0, max_err, a1, b1, b2, a2);
        std::fflush(stdout);
    }
}

void run_global_decode_pipe_bench() {
    using namespace attn_decode_detail;
    constexpr int heads = 24, kv_heads = 8, dim = 128, d_rel = 16, extent = 1024;
    constexpr int page_rows = kDefaultKvPageRows;
    constexpr const char* kPipeEnv = "VESPERFORGE_INKLING2_GLOBAL_DECODE_PIPE";
    constexpr int kAbbaRounds = 8;
    constexpr int kWarmupSteps = 2;

    mx::random::seed(6320);
    const auto random_bf16 = [](const mx::Shape& shape) {
        return mx::random::uniform(-0.2f, 0.2f, shape, mx::bfloat16);
    };
    const auto rel = random_bf16({extent, d_rel});
    mx::eval(rel);

    struct Cell {
        const char* name;
        int width;
        int pages;
        int t_len;
        int visits;
    };
    const std::array<Cell, 4> cells{{
        {"C1_1M_t3", 1, 245, 3, 8},
        {"C2_512K_t3", 1, 128, 3, 8},
        {"C3_256K_t8", 1, 64, 8, 8},
        {"C4_4x200K_t4", 4, 49, 4, 4},
    }};

    std::printf("# working_set_bytes=%zu\n", global_decode_working_set_bytes());
    std::printf("cell,width,pages,t_len,visits,fences_a,fences_b,zero_ulp,"
                "a_median_ms,b_median_ms,a_mean_ms,b_mean_ms,speedup_pct,"
                "peak_a_bytes,peak_b_bytes,delta_peak_bytes,temp_a_bytes,temp_b_bytes\n");
    std::fflush(stdout);

    for (const auto& cell : cells) {
        const int context = cell.pages * page_rows;
        const int layers = 2;
        std::vector<PagedKvPool> pools;
        pools.reserve(static_cast<size_t>(layers * cell.width));
        for (int i = 0; i < layers * cell.width; ++i) {
            pools.emplace_back(kv_heads, dim, page_rows, context);
            for (int pos = 0; pos < context; pos += page_rows) {
                const int rows = std::min(page_rows, context - pos);
                pools.back().append(random_bf16({rows, kv_heads, dim}),
                                    random_bf16({rows, kv_heads, dim}));
                const auto& page = pools.back().raw_page(static_cast<size_t>(pos / page_rows));
                mx::eval({page.k, page.v});
            }
        }
        const int rows = cell.width * cell.t_len;
        const auto q = random_bf16({rows, heads, dim});
        const auto r = random_bf16({rows, heads, d_rel});
        const auto sink = mx::astype(random_bf16({rows, heads}), mx::float32);
        mx::eval({q, r, sink});
        mx::synchronize();

        const std::vector<int> starts(static_cast<size_t>(cell.width), context - cell.t_len);
        const std::vector<int> lengths(static_cast<size_t>(cell.width), context);

        const auto run_step = [&](const char* env_val, uint64_t* fence_delta) -> std::vector<Array> {
            EnvGuard guard(kPipeEnv, env_val);
            const uint64_t f0 = global_decode_pipe_fences;
            std::vector<Array> outs;
            outs.reserve(static_cast<size_t>(cell.visits));
            for (int v = 0; v < cell.visits; ++v) {
                const int layer = v % layers;
                std::vector<const PagedKvPool*> sources;
                sources.reserve(static_cast<size_t>(cell.width));
                for (int lane = 0; lane < cell.width; ++lane) {
                    sources.push_back(&pools[static_cast<size_t>(layer * cell.width + lane)]);
                }
                const Array q_in = outs.empty() ? q : mx::depends({q}, {outs.back()})[0];
                outs.push_back(inkling2_global_attention_batch(
                    q_in, r, sink, rel, sources, starts, lengths, extent, dim, d_rel));
            }
            mx::eval(outs.back());
            mx::synchronize();
            if (fence_delta) *fence_delta = global_decode_pipe_fences - f0;
            return outs;
        };

        // Warmup + 0-ULP + fence count verification.
        uint64_t fences_a = 0, fences_b = 0;
        for (int w = 0; w < kWarmupSteps; ++w) {
            (void)run_step("1", nullptr);
            (void)run_step(nullptr, nullptr);
        }
        const auto outs_a = run_step("1", &fences_a);
        const auto outs_b = run_step(nullptr, &fences_b);
        bool exact = outs_a.size() == outs_b.size();
        for (size_t i = 0; exact && i < outs_a.size(); ++i) {
            exact = bits_equal(outs_a[i], outs_b[i]);
        }
        check(exact, std::string("bench-global-decode-pipe 0-ULP mismatch on ") + cell.name);

        // Peak memory check for A (PIPE="1") vs B (auto/unset).
        const auto measure_peak = [&](const char* env_val, size_t& peak_out, size_t& temp_out) {
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            const size_t base = mx::get_active_memory();
            {
                auto outs = run_step(env_val, nullptr);
                (void)outs;
            }
            mx::synchronize();
            peak_out = mx::get_peak_memory();
            temp_out = peak_out > base ? peak_out - base : 0;
            mx::clear_cache();
        };
        size_t peak_a = 0, temp_a = 0, peak_b = 0, temp_b = 0;
        measure_peak("1", peak_a, temp_a);
        measure_peak(nullptr, peak_b, temp_b);

        // 8 x ABBA timing.
        const auto time_step = [&](const char* env_val) -> double {
            const auto t0 = std::chrono::steady_clock::now();
            (void)run_step(env_val, nullptr);
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                .count();
        };
        std::vector<double> samples_a, samples_b;
        samples_a.reserve(static_cast<size_t>(kAbbaRounds * 2));
        samples_b.reserve(static_cast<size_t>(kAbbaRounds * 2));
        for (int round = 0; round < kAbbaRounds; ++round) {
            samples_a.push_back(time_step("1"));
            samples_b.push_back(time_step(nullptr));
            samples_b.push_back(time_step(nullptr));
            samples_a.push_back(time_step("1"));
        }
        auto median = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            const size_t n = v.size();
            return (n % 2 == 0) ? 0.5 * (v[n / 2 - 1] + v[n / 2]) : v[n / 2];
        };
        auto mean = [](const std::vector<double>& v) {
            double s = 0.0;
            for (double x : v) s += x;
            return s / static_cast<double>(v.size());
        };
        const double a_med = median(samples_a);
        const double b_med = median(samples_b);
        const double a_avg = mean(samples_a);
        const double b_avg = mean(samples_b);
        const double speedup_pct = (a_med / std::max(b_med, 1e-9) - 1.0) * 100.0;
        const int64_t delta_peak = static_cast<int64_t>(peak_b) - static_cast<int64_t>(peak_a);

        std::printf("%s,%d,%d,%d,%d,%llu,%llu,%d,%.3f,%.3f,%.3f,%.3f,%+.2f,%zu,%zu,%lld,%zu,%zu\n",
                    cell.name, cell.width, cell.pages, cell.t_len, cell.visits,
                    static_cast<unsigned long long>(fences_a),
                    static_cast<unsigned long long>(fences_b),
                    exact ? 1 : 0, a_med, b_med, a_avg, b_avg, speedup_pct,
                    peak_a, peak_b, static_cast<long long>(delta_peak), temp_a, temp_b);
        std::fflush(stdout);
    }
}

void run_prefill_pipe_gate_bench(const std::string& cell_filter) {
    using namespace attn_prefill_detail;
    constexpr int num_q = 24;
    constexpr int num_kv = 8;
    constexpr int hd = 128;
    constexpr int d_rel = 16;
    constexpr int rel_extent = 1024;
    constexpr int page_rows = kDefaultKvPageRows;
    constexpr const char* kPipeEnv = "VESPERFORGE_INKLING2_GLOBAL_PREFILL_PIPE";
    constexpr int kAbbaRounds = 8;
    constexpr int kWarmupSteps = 2;

    struct Cell {
        const char* name;
        int pages;
        int t_len;
        int layers;
    };
    const std::array<Cell, 10> cells{{
        {"200K_t512_8L", 49, 512, 8},
        {"200K_t1024_8L", 49, 1024, 8},
        {"200K_t2048_1L", 49, 2048, 1},
        {"200K_t4096_1L", 49, 4096, 1},
        {"512K_t1024_1L", 128, 1024, 1},
        {"512K_t2048_1L", 128, 2048, 1},
        {"1M_t512_1L", 256, 512, 1},
        {"1M_t1024_1L", 256, 1024, 1},
        {"1M_t2048_1L", 256, 2048, 1},
        {"1M_t4096_1L", 256, 4096, 1},
    }};

    const uint64_t host_ws = global_prefill_pipe_working_set_bytes();
    const uint64_t budget_bytes = global_prefill_pipe_budget_bytes(host_ws);
    mx::random::seed(6581);
    const auto random_bf16 = [](const mx::Shape& shape) {
        return mx::random::uniform(-0.2f, 0.2f, shape, mx::bfloat16);
    };
    const Array rel = random_bf16({rel_extent, d_rel});
    mx::eval(rel);

    std::printf("# working_set_bytes=%llu budget_bytes=%llu nax=%d\n",
                static_cast<unsigned long long>(host_ws),
                static_cast<unsigned long long>(budget_bytes),
                mx::metal::is_nax_available() ? 1 : 0);
    std::printf("cell,pages,context,t_len,layers,stride_auto,"
                "fences_p1,fences_auto,fences_p0,zero_ulp_auto,zero_ulp_p0,"
                "p1_med_ms,auto_med_ms,auto_delta_pct,p0_med_ms,p0_delta_pct,"
                "peak_p1_bytes,peak_auto_bytes,delta_peak_auto_mib,"
                "peak_p0_bytes,delta_peak_p0_mib,temp_p1_mib,temp_auto_mib,temp_p0_mib\n");
    std::fflush(stdout);

    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        return (n % 2 == 0) ? 0.5 * (v[n / 2 - 1] + v[n / 2]) : v[n / 2];
    };

    for (const auto& cell : cells) {
        if (!cell_filter.empty() && std::string(cell.name).find(cell_filter) == std::string::npos) {
            continue;
        }
        const int context = cell.pages * page_rows;
        const int start_pos = context - cell.t_len;
        const int stride_auto = global_prefill_pipe_stride(
            cell.t_len, num_q, cell.pages, -1, host_ws);

        std::vector<PagedKvPool> pools;
        pools.reserve(static_cast<size_t>(cell.layers));
        for (int l = 0; l < cell.layers; ++l) {
            pools.emplace_back(num_kv, hd, page_rows, context);
            for (int pos = 0; pos < context; pos += page_rows) {
                const int rows = std::min(page_rows, context - pos);
                pools.back().append(random_bf16({rows, num_kv, hd}),
                                    random_bf16({rows, num_kv, hd}));
                const auto& page = pools.back().raw_page(static_cast<size_t>(pos / page_rows));
                mx::eval({page.k, page.v});
            }
        }
        const Array q = random_bf16({cell.t_len, num_q, hd});
        const Array r = random_bf16({cell.t_len, num_q, d_rel});
        const Array sink = random_bf16({cell.t_len, num_q});
        mx::eval({q, r, sink});
        mx::synchronize();

        const auto run_step = [&](const char* env_val, uint64_t* fence_delta) -> std::vector<Array> {
            EnvGuard guard(kPipeEnv, env_val);
            const uint64_t f0 = global_prefill_pipe_fences;
            std::vector<Array> outs;
            outs.reserve(static_cast<size_t>(cell.layers));
            for (int l = 0; l < cell.layers; ++l) {
                const Array q_in = outs.empty() ? q : mx::depends({q}, {outs.back()})[0];
                outs.push_back(inkling2_global_attention_prefill(
                    q_in, r, sink, rel, pools[static_cast<size_t>(l)],
                    start_pos, context, rel_extent, d_rel));
            }
            mx::eval(outs.back());
            mx::synchronize();
            if (fence_delta) *fence_delta = global_prefill_pipe_fences - f0;
            return outs;
        };

        // Warmup + 0-ULP + fence count verification.
        for (int w = 0; w < kWarmupSteps; ++w) {
            (void)run_step("1", nullptr);
            (void)run_step(nullptr, nullptr);
            (void)run_step("0", nullptr);
        }
        uint64_t fences_p1 = 0, fences_auto = 0, fences_p0 = 0;
        const auto outs_p1 = run_step("1", &fences_p1);
        const auto outs_auto = run_step(nullptr, &fences_auto);
        const auto outs_p0 = run_step("0", &fences_p0);
        bool exact_auto = outs_p1.size() == outs_auto.size();
        bool exact_p0 = outs_p1.size() == outs_p0.size();
        for (size_t i = 0; i < outs_p1.size(); ++i) {
            if (exact_auto) exact_auto = bits_equal(outs_p1[i], outs_auto[i]);
            if (exact_p0) exact_p0 = bits_equal(outs_p1[i], outs_p0[i]);
        }
        check(exact_auto, std::string("bench-prefill-pipe-gate auto 0-ULP mismatch on ") + cell.name);
        check(exact_p0, std::string("bench-prefill-pipe-gate p0 0-ULP mismatch on ") + cell.name);

        // Peak memory measurement for =1, auto, and =0.
        const auto measure_peak = [&](const char* env_val, size_t& peak_out, double& temp_mib_out) {
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            const size_t base = mx::get_active_memory();
            {
                auto outs = run_step(env_val, nullptr);
                (void)outs;
            }
            mx::synchronize();
            peak_out = mx::get_peak_memory();
            const size_t temp = peak_out > base ? peak_out - base : 0;
            temp_mib_out = static_cast<double>(temp) / (1024.0 * 1024.0);
            mx::clear_cache();
        };
        size_t peak_p1 = 0, peak_auto = 0, peak_p0 = 0;
        double temp_p1_mib = 0.0, temp_auto_mib = 0.0, temp_p0_mib = 0.0;
        measure_peak("1", peak_p1, temp_p1_mib);
        measure_peak(nullptr, peak_auto, temp_auto_mib);
        measure_peak("0", peak_p0, temp_p0_mib);

        // 8 x symmetric ABCCBA timing (=1, auto, =0, =0, auto, =1).
        const auto time_step = [&](const char* env_val) -> double {
            const auto t0 = std::chrono::steady_clock::now();
            (void)run_step(env_val, nullptr);
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                .count();
        };
        std::vector<double> samples_p1, samples_auto, samples_p0;
        samples_p1.reserve(static_cast<size_t>(kAbbaRounds * 2));
        samples_auto.reserve(static_cast<size_t>(kAbbaRounds * 2));
        samples_p0.reserve(static_cast<size_t>(kAbbaRounds * 2));
        for (int round = 0; round < kAbbaRounds; ++round) {
            samples_p1.push_back(time_step("1"));
            samples_auto.push_back(time_step(nullptr));
            samples_p0.push_back(time_step("0"));
            samples_p0.push_back(time_step("0"));
            samples_auto.push_back(time_step(nullptr));
            samples_p1.push_back(time_step("1"));
        }

        const double p1_med = median(samples_p1);
        const double auto_med = median(samples_auto);
        const double p0_med = median(samples_p0);
        const double auto_delta_pct = (p1_med / std::max(auto_med, 1e-9) - 1.0) * 100.0;
        const double p0_delta_pct = (p1_med / std::max(p0_med, 1e-9) - 1.0) * 100.0;
        const double delta_peak_auto_mib =
            (static_cast<double>(peak_auto) - static_cast<double>(peak_p1)) / (1024.0 * 1024.0);
        const double delta_peak_p0_mib =
            (static_cast<double>(peak_p0) - static_cast<double>(peak_p1)) / (1024.0 * 1024.0);

        std::printf("%s,%d,%d,%d,%d,%d,%llu,%llu,%llu,%d,%d,"
                    "%.3f,%.3f,%+.2f,%.3f,%+.2f,"
                    "%zu,%zu,%+.2f,%zu,%+.2f,%.2f,%.2f,%.2f\n",
                    cell.name, cell.pages, context, cell.t_len, cell.layers, stride_auto,
                    static_cast<unsigned long long>(fences_p1),
                    static_cast<unsigned long long>(fences_auto),
                    static_cast<unsigned long long>(fences_p0),
                    exact_auto ? 1 : 0, exact_p0 ? 1 : 0,
                    p1_med, auto_med, auto_delta_pct, p0_med, p0_delta_pct,
                    peak_p1, peak_auto, delta_peak_auto_mib,
                    peak_p0, delta_peak_p0_mib,
                    temp_p1_mib, temp_auto_mib, temp_p0_mib);
        std::fflush(stdout);

        pools.clear();
        mx::synchronize();
        mx::clear_cache();
    }
}

void run_alpha_skip_bench() {
    using namespace attn_prefill_detail;
    constexpr const char* kAlphaSkipEnv = "VESPERFORGE_INKLING2_PREFILL_ALPHA_SKIP";
    constexpr int num_q = 24;
    constexpr int num_kv = 8;
    constexpr int hd = 128;
    constexpr int d_rel = 16;
    constexpr int rel_extent = 1024;
    constexpr int page_rows = kDefaultKvPageRows;  // 4096
    constexpr int kWarmupSteps = 2;
    constexpr int kAbbaRounds = 8;

    check(mx::metal::is_nax_available(), "bench-alpha-skip requires Metal 4 NAX");

    struct Cell {
        const char* name;
        int seq_q;
        int pages;
        bool worst_case_ascending;
    };
    const std::vector<Cell> cells = {
        {"q2048_p2_skip99", 2048, 2, false},
        {"q2048_p4_skip99", 2048, 4, false},
        {"q2048_p8_skip99", 2048, 8, false},
        {"q4096_p2_skip99", 4096, 2, false},
        {"q4096_p4_skip99", 4096, 4, false},
        {"q4096_p8_skip99", 4096, 8, false},
        {"q2048_p2_skip0_sentinel", 2048, 2, true},
        {"q4096_p2_skip0_sentinel", 4096, 2, true},
    };

    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        return (n % 2 == 0) ? 0.5 * (v[n / 2 - 1] + v[n / 2]) : v[n / 2];
    };

    std::printf("cell,seq_q,pages,page_rows,pattern,base_ms,skip_ms,speedup_pct,"
                "peak_base_bytes,peak_skip_bytes,delta_peak_bytes,exact_0ulp\n");
    std::fflush(stdout);

    std::mt19937 rng(4243);
    const Array rel_proj_t = rand_bf16({rel_extent, d_rel}, rng, 0.15f);
    mx::eval(rel_proj_t);

    for (const auto& cell : cells) {
        const int total_len = cell.pages * page_rows;
        const int start_pos = total_len + rel_extent + 64;

        PagedKvPool pool(num_kv, hd, page_rows, total_len + page_rows);
        if (cell.worst_case_ascending) {
            const int total_tiles = total_len / 64;
            const float tile_step = 16.0f / static_cast<float>(total_tiles);
            for (int p = 0; p < cell.pages; ++p) {
                std::vector<float> k_buf(static_cast<size_t>(page_rows) * num_kv * hd);
                for (int row = 0; row < page_rows; ++row) {
                    const int tile = (p * page_rows + row) / 64;
                    const float val = static_cast<float>(tile + 1) * tile_step;
                    const size_t row_off = static_cast<size_t>(row) * num_kv * hd;
                    std::fill(k_buf.begin() + row_off,
                              k_buf.begin() + row_off + static_cast<size_t>(num_kv * hd), val);
                }
                Array k = mx::astype(Array(k_buf.data(), {page_rows, num_kv, hd}, mx::float32), mx::bfloat16);
                Array v = rand_bf16({page_rows, num_kv, hd}, rng, 0.25f);
                pool.append(k, v);
            }
        } else {
            for (int p = 0; p < cell.pages; ++p) {
                Array k = rand_bf16({page_rows, num_kv, hd}, rng, 0.2f);
                if (p == 0) {
                    k = mx::slice_update(k, mx::full({64, num_kv, hd}, 2.0f, mx::bfloat16),
                                         {0, 0, 0}, {64, num_kv, hd});
                }
                Array v = rand_bf16({page_rows, num_kv, hd}, rng, 0.25f);
                pool.append(k, v);
            }
        }

        const Array q = mx::full({cell.seq_q, num_q, hd},
                                 cell.worst_case_ascending ? 0.5f : 0.25f, mx::bfloat16);
        const Array r = rand_bf16({cell.seq_q, num_q, d_rel}, rng, 0.15f);
        const Array sink = mx::full({cell.seq_q, num_q},
                                    cell.worst_case_ascending ? -8.0f : 4.0f, mx::bfloat16);
        mx::eval({q, r, sink});
        mx::synchronize();

        const auto run_once = [&](const char* env_val) -> Array {
            EnvGuard guard(kAlphaSkipEnv, env_val);
            Array out = inkling2_global_attention_prefill(
                q, r, sink, rel_proj_t, pool, start_pos, total_len, rel_extent, d_rel, 2, true);
            mx::eval(out);
            mx::synchronize();
            return out;
        };

        for (int w = 0; w < kWarmupSteps; ++w) {
            (void)run_once("0");
            (void)run_once("1");
        }

        const Array ref_out = run_once("0");
        const Array skip_out = run_once("1");
        const bool exact = bits_equal(ref_out, skip_out);
        check(exact, std::string("bench-alpha-skip 0-ULP mismatch on ") + cell.name);

        const auto measure_peak = [&](const char* env_val) -> size_t {
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            {
                Array out = run_once(env_val);
                (void)out;
            }
            mx::synchronize();
            const size_t peak = mx::get_peak_memory();
            mx::clear_cache();
            return peak;
        };
        const size_t peak_base = measure_peak("0");
        const size_t peak_skip = measure_peak("1");
        const int64_t delta_peak =
            static_cast<int64_t>(peak_skip) - static_cast<int64_t>(peak_base);

        const auto time_once = [&](const char* env_val) -> double {
            const auto t0 = std::chrono::steady_clock::now();
            (void)run_once(env_val);
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                .count();
        };

        std::vector<double> samples_base, samples_skip;
        samples_base.reserve(static_cast<size_t>(kAbbaRounds * 2));
        samples_skip.reserve(static_cast<size_t>(kAbbaRounds * 2));
        for (int round = 0; round < kAbbaRounds; ++round) {
            samples_base.push_back(time_once("0"));
            samples_skip.push_back(time_once("1"));
            samples_skip.push_back(time_once("1"));
            samples_base.push_back(time_once("0"));
        }

        const double base_ms = median(samples_base);
        const double skip_ms = median(samples_skip);
        const double speedup_pct = (base_ms / std::max(skip_ms, 1e-9) - 1.0) * 100.0;

        std::printf("%s,%d,%d,%d,%s,%.3f,%.3f,%+.2f,%zu,%zu,%lld,%d\n",
                    cell.name, cell.seq_q, cell.pages, page_rows,
                    cell.worst_case_ascending ? "skip0" : "skip99",
                    base_ms, skip_ms, speedup_pct,
                    peak_base, peak_skip, static_cast<long long>(delta_peak),
                    exact ? 1 : 0);
        std::fflush(stdout);

        mx::synchronize();
        mx::clear_cache();
    }
}

static void test_rot4_kv_kernels_nan_and_prefill() {
    check(rot4_kv_self_test(), "rot4_kv_self_test must pass on Apple Silicon GPU");
    check(rot4_kv_available(), "rot4_kv_available must be true on Apple Silicon GPU");

    std::mt19937 rng(87101);
    constexpr int page_rows = 512;
    constexpr int kv_heads = 8;
    constexpr int gqa = 3;
    constexpr int q_heads = kv_heads * gqa;
    constexpr int hd = 128;
    constexpr int d_rel = 16;
    constexpr int rel_extent = 128;

    // Build 4 pages (2048 rows): Page 0 BF16, Pages 1..2 sealed rot4, Page 3 BF16 tail.
    // Poison unused tail rows [1800, 2048) with NaN to verify Metal 4 NAX and SIMT safety.
    PagedKvPool pool(kv_heads, hd, page_rows, 8192);
    const Array k_all = rand_bf16({1800, kv_heads, hd}, rng, 0.5f);
    const Array v_all = rand_bf16({1800, kv_heads, hd}, rng, 0.5f);
    pool.append(k_all, v_all);
    mx::eval({k_all, v_all});

    // Inject NaN into the unreferenced tail rows of Page 3.
    {
        auto& p3 = const_cast<KvPage&>(pool.raw_page(3));
        const int tail_valid = 1800 - 3 * page_rows;
        const Array nan_tail = mx::full({page_rows - tail_valid, kv_heads, hd},
                                        std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
        p3.k = mx::slice_update(p3.k, nan_tail, {tail_valid, 0, 0}, {page_rows, kv_heads, hd});
        p3.v = mx::slice_update(p3.v, nan_tail, {tail_valid, 0, 0}, {page_rows, kv_heads, hd});
        mx::eval({p3.k, p3.v});
    }

    const size_t bytes_before = pool.allocated_bytes();
    pool.seal_eligible_remote_pages(1800, rel_extent);
    const size_t bytes_after = pool.allocated_bytes();
    check(pool.has_rot4_pages(), "expected sealed rot4 pages");
    check(pool.rot4_page_count() == 2, "expected Pages 1 and 2 sealed");
    check(!pool.raw_page(0).is_rot4(), "Page 0 must remain BF16");
    check(pool.raw_page(1).is_rot4() && pool.raw_page(2).is_rot4(), "Pages 1 and 2 must be rot4");
    check(!pool.raw_page(3).is_rot4(), "tail Page 3 must remain BF16");
    check(bytes_after < bytes_before, "sealing must release BF16 pages immediately");

    // Reference BF16 pool reconstructed from the dequantized sealed pages + original BF16 pages.
    PagedKvPool ref_pool(kv_heads, hd, page_rows, 8192);
    auto [k_rec, v_rec] = pool.read_all(1800);
    ref_pool.append(k_rec, v_rec);
    mx::eval({k_rec, v_rec});

    const Array rel_proj_t = rand_bf16({rel_extent, d_rel}, rng, 0.25f);
    for (int t : {1, 2, 4, 8}) {
        const Array q = rand_bf16({t, q_heads, hd}, rng, 0.5f);
        const Array r = rand_bf16({t, q_heads, d_rel}, rng, 0.25f);
        const Array sink = rand_bf16({t, q_heads}, rng, 0.5f);
        const int start_pos = 1800 - t;

        const uint64_t simt_before = rot4_decode_simt_calls;
        const uint64_t nax_before = rot4_decode_nax_calls;
        const Array got = inkling2_global_attention_decode<true>(
            q, r, sink, rel_proj_t, pool, start_pos, 1800, rel_extent, hd, d_rel, false, true);
        const uint64_t simt_delta = rot4_decode_simt_calls - simt_before;
        const uint64_t nax_delta = rot4_decode_nax_calls - nax_before;

        const int m_rows = t * gqa;
        if (m_rows <= 6 || !mx::metal::is_nax_available()) {
            check(simt_delta == 1 && nax_delta == 0, "expected single SIMT rot4 pass 1 dispatch");
        } else {
            check(nax_delta == 1 && simt_delta == 0, "expected single NAX rot4 pass 1 dispatch");
        }

        const Array ref = inkling2_global_attention_decode<true>(
            q, r, sink, rel_proj_t, ref_pool, start_pos, 1800, rel_extent, hd, d_rel, false, true);
        const Array got_f = mx::astype(got, mx::float32);
        const Array ref_f = mx::astype(ref, mx::float32);
        const Array fin = mx::all(mx::isfinite(got_f));
        const Array rel = mx::sqrt(mx::sum(mx::square(got_f - ref_f))) /
                          mx::maximum(mx::sqrt(mx::sum(mx::square(ref_f))), Array(1e-6f));
        mx::eval({fin, rel});
        check(fin.item<bool>(), "rot4 decode output must be finite on NaN-poisoned pool");
        check(rel.item<float>() < 0.02f, "rot4 decode relative L2 error too large");
    }

    // Verify batched W=4 single-token decode matches per-lane decode.
    {
        const std::array<const PagedKvPool*, 4> pools{&pool, &pool, &pool, &pool};
        const std::array<int, 4> starts{1799, 1790, 1750, 1700};
        const std::array<int, 4> lens{1800, 1791, 1751, 1701};
        const Array qb = rand_bf16({4, q_heads, hd}, rng, 0.5f);
        const Array rb = rand_bf16({4, q_heads, d_rel}, rng, 0.25f);
        const Array sb = rand_bf16({4, q_heads}, rng, 0.5f);
        const Array got_b = inkling2_global_attention_batch(
            qb, rb, sb, rel_proj_t, pools, starts, lens, rel_extent, hd, d_rel, false, true);
        std::vector<Array> refs;
        for (int i = 0; i < 4; ++i) {
            refs.push_back(inkling2_global_attention_decode<true>(
                mx::slice(qb, {i, 0, 0}, {i + 1, q_heads, hd}),
                mx::slice(rb, {i, 0, 0}, {i + 1, q_heads, d_rel}),
                mx::slice(sb, {i, 0}, {i + 1, q_heads}),
                rel_proj_t, pool, starts[static_cast<size_t>(i)],
                lens[static_cast<size_t>(i)], rel_extent, hd, d_rel, false, true));
        }
        const Array ref_b = mx::concatenate(refs, 0);
        const Array fin = mx::all(mx::isfinite(got_b));
        const Array max_diff = mx::max(mx::abs(mx::astype(got_b, mx::float32) - mx::astype(ref_b, mx::float32)));
        mx::eval({fin, max_diff});
        check(fin.item<bool>(), "batched rot4 decode must be finite");
        check(max_diff.item<float>() < 1e-2f, "batched rot4 decode diverged from per-lane decode");
    }

    // Verify Turn-2+ streaming prefill over sealed rot4 pages.
    {
        const int q_len = 64;
        const Array qp = rand_bf16({q_len, q_heads, hd}, rng, 0.5f);
        const Array rp = rand_bf16({q_len, q_heads, d_rel}, rng, 0.25f);
        const Array sp = rand_bf16({q_len, q_heads}, rng, 0.5f);
        const uint64_t deq_before = rot4_prefill_dequant_pages;
        const Array got_p = inkling2_global_attention_prefill(
            qp, rp, sp, rel_proj_t, pool, 1800 - q_len, 1800, rel_extent, d_rel);
        const Array ref_p = inkling2_global_attention_prefill(
            qp, rp, sp, rel_proj_t, ref_pool, 1800 - q_len, 1800, rel_extent, d_rel);
        const Array fin = mx::all(mx::isfinite(got_p));
        const Array rel = mx::sqrt(mx::sum(mx::square(mx::astype(got_p, mx::float32) - mx::astype(ref_p, mx::float32)))) /
                          mx::maximum(mx::sqrt(mx::sum(mx::square(mx::astype(ref_p, mx::float32)))), Array(1e-6f));
        mx::eval({fin, rel});
        check(rot4_prefill_dequant_pages - deq_before == 2, "expected streaming dequant of 2 sealed pages");
        check(fin.item<bool>(), "streaming rot4 prefill output must be finite");
        check(rel.item<float>() < 1e-2f, "streaming rot4 prefill must match dequantized BF16 reference");
    }

    // Verify NaN propagation through NAX pass 1 first tile and fused pass 2 merge.
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        // Direct pass 2 merge with NaN mass or max in a rot4 split must stay non-finite.
        {
            const Array m_bad = mx::full({1, 1, q_heads}, qnan, mx::float32);
            const Array l_bad = mx::full({1, 1, q_heads}, qnan, mx::float32);
            const Array acc_ok = mx::ones({1, 1, q_heads, hd}, mx::float32);
            const Array m_bf = mx::zeros({1, 1, q_heads}, mx::float32);
            const Array l_bf = mx::ones({1, 1, q_heads}, mx::float32);
            const Array acc_bf = mx::ones({1, 1, q_heads, hd}, mx::float32);
            const Array sink_ok = mx::zeros({1, q_heads}, mx::bfloat16);
            const Array out_l_nan = rot4_decode_merge_pass2(
                m_bf, l_bad, acc_ok, 1, m_bf, l_bf, acc_bf, 1, sink_ok, 1, q_heads);
            const Array out_m_nan = rot4_decode_merge_pass2(
                m_bad, l_bf, acc_ok, 1, m_bf, l_bf, acc_bf, 1, sink_ok, 1, q_heads);
            const Array l_all_nan = mx::all(mx::isnan(out_l_nan));
            const Array m_all_nan = mx::all(mx::isnan(out_m_nan));
            mx::eval({l_all_nan, m_all_nan});
            check(l_all_nan.item<bool>(), "pass 2 merge must propagate NaN l_rot4");
            check(m_all_nan.item<bool>(), "pass 2 merge must propagate NaN m_rot4");
        }
        // NAX pass 1 first tile with NaN query row 0 must propagate NaN into m, l, and merged output.
        if (mx::metal::is_nax_available()) {
            const Array q_nan_row = mx::full({1, q_heads, hd}, qnan, mx::bfloat16);
            const Array q_ok_rows = rand_bf16({3, q_heads, hd}, rng, 0.5f);
            const Array q_mix = mx::concatenate({q_nan_row, q_ok_rows}, 0);
            const Array r_mix = rand_bf16({4, q_heads, d_rel}, rng, 0.25f);
            const Array s_mix = rand_bf16({4, q_heads}, rng, 0.5f);
            std::vector<Array> blobs;
            std::vector<int> caps, valids;
            for (const auto& ch : pool.rot4_chunks()) {
                blobs.push_back(ch.blob);
                caps.push_back(ch.cap_rows);
                valids.push_back(ch.cap_rows);
            }
            auto p1 = rot4_decode_nax_pass1(q_mix, blobs, caps, valids, kv_heads, gqa);
            const Array m_row0_nan = mx::all(mx::isnan(mx::slice(p1[0], {0, 0, 0}, {1, 1, q_heads})));
            const Array l_row0_nan = mx::all(mx::isnan(mx::slice(p1[1], {0, 0, 0}, {1, 1, q_heads})));
            const Array out_mix = inkling2_global_attention_decode<true>(
                q_mix, r_mix, s_mix, rel_proj_t, pool, 1796, 1800, rel_extent, hd, d_rel, false, true);
            const Array out_row0_nonfin = mx::all(mx::logical_not(mx::isfinite(
                mx::slice(out_mix, {0, 0, 0}, {1, q_heads, hd}))));
            const Array out_rest_fin = mx::all(mx::isfinite(
                mx::slice(out_mix, {1, 0, 0}, {4, q_heads, hd})));
            mx::eval({m_row0_nan, l_row0_nan, out_row0_nonfin, out_rest_fin});
            check(m_row0_nan.item<bool>(), "NAX pass 1 must propagate NaN into m_part on first tile");
            check(l_row0_nan.item<bool>(), "NAX pass 1 must propagate NaN into l_part on first tile");
            check(out_row0_nonfin.item<bool>(), "NAX merged output must stay non-finite for NaN query row");
            check(out_rest_fin.item<bool>(), "healthy query rows must remain finite alongside NaN row");
        }
    }

    // Verify W=4 batched decode with 3 unsealed BF16 pages per lane (12 total > 10) stays on batched fast path.
    {
        constexpr int total_12 = 2100;
        std::vector<PagedKvPool> batch_pools;
        batch_pools.reserve(4);
        std::array<const PagedKvPool*, 4> pool_ptrs{};
        for (int i = 0; i < 4; ++i) {
            batch_pools.emplace_back(kv_heads, hd, page_rows, 4096);
            batch_pools.back().append(
                rand_bf16({total_12, kv_heads, hd}, rng, 0.4f),
                rand_bf16({total_12, kv_heads, hd}, rng, 0.4f));
            batch_pools.back().seal_eligible_remote_pages(total_12, rel_extent);
            // Pages 0, 3, 4 are BF16 (3 unsealed per lane), Pages 1..2 are rot4.
            int unsealed = 0;
            for (size_t p = 0; p < batch_pools.back().page_count(); ++p) {
                if (!batch_pools.back().raw_page(p).is_rot4()) {
                    ++unsealed;
                }
            }
            check(unsealed == 3, "expected 3 unsealed BF16 pages per lane for 12-page batch test");
        }
        for (int i = 0; i < 4; ++i) {
            pool_ptrs[static_cast<size_t>(i)] = &batch_pools[static_cast<size_t>(i)];
        }
        const std::array<int, 4> starts{2099, 2098, 2097, 2096};
        const std::array<int, 4> lens{2100, 2099, 2098, 2097};
        const Array qb = rand_bf16({4, q_heads, hd}, rng, 0.5f);
        const Array rb = rand_bf16({4, q_heads, d_rel}, rng, 0.25f);
        const Array sb = rand_bf16({4, q_heads}, rng, 0.5f);
        const uint64_t simt_before = rot4_decode_simt_calls;
        const Array got_12 = inkling2_global_attention_batch(
            qb, rb, sb, rel_proj_t, pool_ptrs, starts, lens, rel_extent, hd, d_rel, false, true);
        const uint64_t simt_delta = rot4_decode_simt_calls - simt_before;
        check(simt_delta == 1, "W=4 with 12 unsealed BF16 pages must stay on batched rot4 fast path");
        std::vector<Array> refs;
        for (int i = 0; i < 4; ++i) {
            refs.push_back(inkling2_global_attention_decode<true>(
                mx::slice(qb, {i, 0, 0}, {i + 1, q_heads, hd}),
                mx::slice(rb, {i, 0, 0}, {i + 1, q_heads, d_rel}),
                mx::slice(sb, {i, 0}, {i + 1, q_heads}),
                rel_proj_t, batch_pools[static_cast<size_t>(i)], starts[static_cast<size_t>(i)],
                lens[static_cast<size_t>(i)], rel_extent, hd, d_rel, false, true));
        }
        const Array ref_12 = mx::concatenate(refs, 0);
        const Array fin_12 = mx::all(mx::isfinite(got_12));
        const Array diff_12 = mx::max(mx::abs(mx::astype(got_12, mx::float32) - mx::astype(ref_12, mx::float32)));
        mx::eval({fin_12, diff_12});
        check(fin_12.item<bool>(), "W=4 12-unsealed-page batched rot4 decode must be finite");
        check(diff_12.item<float>() < 1e-2f, "W=4 12-unsealed-page batched rot4 decode diverged from serial");
    }

    // Verify large finite unclipped V (> 500,000) saturates FP16 scale cleanly without NaN.
    {
        const Array k_hi = rand_bf16({page_rows, kv_heads, hd}, rng, 0.5f);
        const Array v_hi = mx::full({page_rows, kv_heads, hd}, 600000.0f, mx::bfloat16);
        const Array ks[] = {k_hi};
        const Array vs[] = {v_hi};
        const Array blob_hi = seal_pages_rot4_metal(ks, vs, page_rows, kv_heads, hd);
        auto [kd_hi, vd_hi] = dequant_page_rot4_to_bf16_metal(blob_hi, page_rows, 0, page_rows, kv_heads, hd);
        const Array blobs[] = {blob_hi};
        const int caps[] = {page_rows};
        const int valids[] = {page_rows};
        const Array dummy_f32 = mx::zeros({1}, mx::float32);
        const Array q1 = rand_bf16({1, q_heads, hd}, rng, 0.5f);
        const Array s1 = rand_bf16({1, q_heads}, rng, 0.5f);
        auto p1_s = rot4_decode_simt_pass1(q1, blobs, caps, valids, kv_heads, gqa);
        const Array out_s = rot4_decode_merge_pass2(
            p1_s[0], p1_s[1], p1_s[2], page_rows / kRot4DecodeSplitRows,
            dummy_f32, dummy_f32, dummy_f32, 0, s1, 1, q_heads);
        const Array fin_kd = mx::all(mx::isfinite(kd_hi));
        const Array fin_vd = mx::all(mx::isfinite(vd_hi));
        const Array fin_out = mx::all(mx::isfinite(out_s));
        mx::eval({fin_kd, fin_vd, fin_out});
        check(fin_kd.item<bool>() && fin_vd.item<bool>(),
              "large finite V > 500000 must stay finite after rot4 quant and dequant");
        check(fin_out.item<bool>(), "large finite V > 500000 must produce finite rot4 attention output");
    }

    std::cout << "PASS: rot4_kv_kernels_nan_and_prefill\n";
}

static void test_streamed_embedding_bounds() {
    Inkling2Model model;
    model.config.unpadded_vocab_size = 8;
    model.embed_norm = mx::ones({4}, mx::bfloat16);
    auto& source = model.streamed_embed;
    source.vocab_size = 8;
    source.hidden_size = 4;
    source.bits = 0;
    source.stream_tables = &model;
    source.stream_lookup = [](const void*, const uint32_t*, size_t count,
                              uint8_t* weights, uint8_t*, uint8_t*) {
        std::fill_n(weights, count * 4 * 2, 0);
        return true;
    };
    for (const int32_t id : {-1, source.vocab_size}) {
        bool rejected = false;
        try {
            (void)embed_tokens_norm(model, {&id, 1});
        } catch (const std::out_of_range& error) {
            rejected = std::string_view(error.what()) == "Inkling 2 token is outside the unpadded vocabulary";
        }
        if (!rejected) throw std::runtime_error("invalid Inkling 2 embedding ID was accepted");
    }
    const int32_t last = source.vocab_size - 1;
    mx::eval(embed_tokens_norm(model, {&last, 1}));
}

int main(int argc, char** argv) {
    test_streamed_embedding_bounds();
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    bool global_probe = false;
    bool bench_global_decode_pipe = false;
    bool bench_prefill_pipe_gate = false;
    bool bench_alpha_skip = false;
    std::string cell_filter;
    bool prefill_remote_probe = false;
    bool nax_remote_probe = false;
    bool mtp_probe = false;
    bool long_context = false;
    bool bench = false;
    bool include_200k = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mtp-probe") == 0) mtp_probe = true;
        if (std::strcmp(argv[i], "--global-probe") == 0) global_probe = true;
        if (std::strcmp(argv[i], "--bench-global-decode-pipe") == 0) bench_global_decode_pipe = true;
        if (std::strcmp(argv[i], "--bench-prefill-pipe-gate") == 0) bench_prefill_pipe_gate = true;
        if (std::strcmp(argv[i], "--bench-alpha-skip") == 0) bench_alpha_skip = true;
        if (std::strcmp(argv[i], "--cell") == 0 && i + 1 < argc) cell_filter = argv[++i];
        if (std::strcmp(argv[i], "--prefill-remote-probe") == 0) prefill_remote_probe = true;
        if (std::strcmp(argv[i], "--nax-remote-probe") == 0) nax_remote_probe = true;
        if (std::strcmp(argv[i], "--1m") == 0) long_context = true;
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
        if (std::strcmp(argv[i], "--200k") == 0) include_200k = true;
    }
    if (bench_global_decode_pipe) {
        run_global_decode_pipe_bench();
        return 0;
    }
    if (bench_prefill_pipe_gate) {
        run_prefill_pipe_gate_bench(cell_filter);
        return 0;
    }
    if (bench_alpha_skip) {
        run_alpha_skip_bench();
        return 0;
    }
    if (mtp_probe) {
        run_mtp_window_probe();
        return 0;
    }
    if (global_probe) {
        run_global_decode_probe(long_context);
        return 0;
    }
    if (prefill_remote_probe) {
        run_prefill_remote_probe();
        return 0;
    }
    if (nax_remote_probe) {
        run_nax_remote_probe();
        return 0;
    }
    test_swa_1040_real_geometry();
    test_prefill_v_tail_nan_regression();
    test_global_prefill_relative_tile_boundary();
    test_prefill_window_specialization();
    test_global_prefill_remote_batch_0ulp();
    test_global_prefill_pipe_gate_and_0ulp();
    test_global_prefill_alpha_skip_0ulp();
    test_split_merge_prefetch();
    test_bound_merge_prefetch();
    test_global_4096_real_geometry();
    test_global_decode_boundaries();
    test_w1_global_page_binding();
    test_global_decode_merge_routes();
    test_global_merge_carry();
    test_global_verify_bound_merge_carry();
    test_global_decode_pipe();
    test_global_pipe_special_rows();
    test_nax_remote_decode();
    test_rot4_kv_kernels_nan_and_prefill();
    test_mtp_ring_wrap_and_rope();
    test_mtp_noncausal_and_fused_markov_argmax();
    test_markov_shortlist_and_fused_rnn();
    std::cout << "ALL INKLING2 ATTENTION & MTP TESTS PASSED\n";
    if (bench) {
        run_benchmarks(include_200k);
    }
    return 0;
}
