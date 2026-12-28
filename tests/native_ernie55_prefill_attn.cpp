// Synthetic parity for ERNIE 5.5 paged attention.
#include "ernie55_attn.hpp"
#include "ernie55_prefill_attn.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace {

namespace e = vf::ernie55;
namespace mx = mlx::core;
using mx::array;

array random(const mx::Shape& shape, uint64_t seed) {
    return mx::random::normal(shape, mx::bfloat16, 0.0f, 0.3f, mx::random::key(seed));
}

e::PagedBf16Pool pages(int rows, int page_rows, int dim, bool poison = false) {
    e::PagedBf16Pool pool(dim, page_rows, ((rows + page_rows - 1) / page_rows) * page_rows);
    for (int i = 0; i < rows; i += page_rows) {
        const int live = std::min(page_rows, rows - i);
        auto page = random({live, dim}, 100 + i);
        if (poison && live < page_rows) {
            auto tail = mx::full({page_rows - live, dim}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
            page = mx::concatenate({page, tail}, 0);
        }
        mx::eval(page);
        pool.append(page);
    }
    if (poison) pool.truncate(rows);
    std::vector<array> roots;
    pool.collect_roots(roots);
    mx::eval(roots);
    mx::synchronize();
    return pool;
}

struct Case {
    bool mla;
    int seq, start, ratio, window, base;
    float scale;
    e::PagedBf16Pool pool;
    array q, rope, sink, swa, selected;
};

Case make_case(bool mla, int seq, int start, int page_rows, int width, int heads = 64) {
    const int ratio = mla ? 1 : 128;
    const int base = std::max(0, start - 127);
    auto pool = pages((start + seq) / ratio, page_rows, mla ? 576 : 512);
    std::vector<int> ids(seq * width);
    for (int t = 0; t < seq && width > 0; ++t) {
        const int pos = start + t;
        for (int k = 0; k < width; ++k) {
            const int old = std::max(1, pos - 127);
            ids[t * width + k] = k >= width - 128 ? pos - (width - 1 - k)
                : (k * 65537 + t * 997) % old;
        }
        if (width < 2176) {
            ids[t * width] = -1;
            ids[t * width + 1] = pos + 1;
        }
    }
    Case c{mla, seq, start, ratio, 128, base, 1.0f / std::sqrt(mla ? 256.0f : 512.0f),
        std::move(pool), random({seq, heads, 512}, 1), random({seq, heads, 64}, 2),
        mx::astype(random({heads}, 3), mx::float32), random({start + seq - base, 512}, 4),
        width ? array(ids.data(), {seq, width}, mx::int32) : mx::zeros({1, 0}, mx::int32)};
    mx::eval(c.q, c.rope, c.sink, c.swa, c.selected);
    return c;
}

// Reference for the feaffbf0 attention equations: completed global rows, inclusive
// causal SWA or selected latent rows, and an extra zero-value softmax sink.
array reference(const Case& c) {
    const int length = c.pool.length();
    const auto prefix = c.pool.read_prefix_eval(length);
    const auto kv = c.mla ? prefix : mx::concatenate({prefix, c.swa}, 0);
    const int selected = c.selected.shape(1);
    const int width = c.mla ? (selected ? selected : length) : length + c.window;
    std::vector<int> ids(c.seq * width, -1);
    for (int t = 0; t < c.seq; ++t) {
        const int pos = c.start + t;
        for (int i = 0; i < width; ++i) {
            int id = i;
            if (c.mla) {
                if (selected) id = c.selected.data<int>()[t * selected + i];
                if (id > pos || id >= length) id = -1;
            } else if (i < length) {
                if (id >= (pos + 1) / c.ratio) id = -1;
            } else {
                const int token = pos - (width - i - 1);
                id = token >= 0 ? length + token - c.base : -1;
            }
            ids[t * width + i] = id;
        }
    }
    const auto idx = array(ids.data(), {c.seq, width}, mx::int32);
    const auto keys = mx::astype(mx::take(kv, mx::maximum(idx, array(0)), 0), mx::float32);
    const auto q = mx::astype(c.mla ? mx::concatenate({c.q, c.rope}, 2) : c.q, mx::float32);
    const auto logits = mx::where(mx::expand_dims(idx >= array(0), 1),
        mx::matmul(q, mx::transpose(keys, {0, 2, 1})) * array(c.scale), array(-INFINITY));
    const auto sink = mx::broadcast_to(mx::reshape(c.sink, {1, c.q.shape(1), 1}), {c.seq, c.q.shape(1), 1});
    const auto prob = mx::softmax(mx::concatenate({logits, sink}, 2), -1, true);
    return mx::astype(mx::matmul(mx::slice(prob, {0, 0, 0}, logits.shape()),
        mx::slice(keys, {0, 0, 0}, {c.seq, width, 512})), mx::bfloat16);
}

array candidate(const Case& c) {
    if (mx::metal::is_nax_available()) {
        return c.mla ? e::mla_prefill_attention(c.q, c.rope, c.sink, c.pool, c.selected,
                                               c.start, c.scale, c.selected.shape(1) == 0)
                     : e::hca_prefill_attention(c.q, c.sink, c.pool, c.swa,
                                               c.start, c.ratio, c.window, c.base);
    }
    // Exercise the MPP kernel through Metal emulation on supported pre-NAX GPUs.
    return e::prefill_detail::run(c.q, c.rope, c.sink, c.swa, c.selected, c.pool,
        c.start, c.ratio, c.window, c.base, 0, c.scale, c.mla, c.selected.shape(1));
}

void parity(const Case& c) {
    const auto expected = mx::astype(reference(c), mx::float32);
    const auto actual = mx::astype(candidate(c), mx::float32);
    const auto error = actual - expected;
    const auto max_abs = mx::max(mx::abs(error));
    const auto rel_rms = mx::sqrt(mx::sum(mx::square(error)) / mx::sum(mx::square(expected)));
    mx::eval(max_abs, rel_rms);
    const float abs = max_abs.item<float>(), rel = rel_rms.item<float>();
    std::printf("%s seq=%d start=%d keys=%d max_abs=%.7g rel_rms=%.7g\n",
                c.mla ? "MLA" : "HCA", c.seq, c.start, c.pool.length(), abs, rel);
    if (!(abs <= 0.002f && rel <= 0.005f)) throw std::runtime_error("attention parity");
}

void poisoned_tails() {
    for (bool mla : {false, true}) {
        auto c = make_case(mla, 16, 128 * 64, 128, 0, 16);
        for (int step = 1; step <= 64; ++step) {
            c.pool = pages(step, 128, mla ? 576 : 512, true);
            const auto finite = mx::all(mx::isfinite(candidate(c)));
            mx::eval(finite);
            if (!finite.item<bool>()) throw std::runtime_error("masked Metal tile consumed a poisoned KV row");
        }
        std::printf("%s poisoned tails 1 through 64 are finite\n", mla ? "MLA" : "HCA");
    }
}

void empty_attention_and_negative_infinity_sink() {
    auto c = make_case(true, 16, 127, 64, 0, 16);
    c.sink = mx::full({16}, -INFINITY, mx::float32);
    c.selected = mx::full({c.seq, 32}, -1, mx::int32);
    const auto zero = mx::all(candidate(c) == array(0));
    mx::eval(zero);
    if (!zero.item<bool>()) throw std::runtime_error("fully masked attention must return zero");
    c.selected = mx::concatenate({c.selected, mx::zeros({c.seq, 1}, mx::int32)}, 1);
    mx::eval(c.selected);
    parity(c);
}

struct ScopedEnvVar {
    std::string name;
    bool had_old = false;
    std::string old_val;
    ScopedEnvVar(const char* k, const char* v) : name(k) {
        if (const char* cur = std::getenv(k)) {
            had_old = true;
            old_val = cur;
        }
        if (v != nullptr) {
            setenv(k, v, 1);
        } else {
            unsetenv(k);
        }
    }
    ~ScopedEnvVar() {
        if (had_old) {
            setenv(name.c_str(), old_val.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

bool bitwise_equal(const array& a, const array& b) {
    array ac = mx::contiguous(a);
    array bc = mx::contiguous(b);
    mx::eval(ac, bc);
    mx::synchronize();
    if (ac.shape() != bc.shape() || ac.dtype() != bc.dtype()) return false;
    if (ac.nbytes() == 0) return true;
    return std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
}

e::Ernie55HcaWeights make_hca_weights(const e::Ernie55AttnConfig& cfg, uint64_t seed) {
    e::Ernie55HcaWeights w;
    auto dense = [&](int out_d, int in_d, uint64_t s) {
        return vf::bailing::LinearWeight::make_dense(
            mx::random::normal({out_d, in_d}, mx::bfloat16, 0.0f, 0.05f, mx::random::key(s)));
    };
    w.linear_q_down_proj = dense(cfg.q_lora_rank, cfg.hidden_size, seed + 1);
    w.q_layernorm = mx::random::normal({cfg.q_lora_rank}, mx::bfloat16, 1.0f, 0.1f, mx::random::key(seed + 2));
    w.linear_q_up_proj = dense(cfg.num_attention_heads * cfg.head_dim, cfg.q_lora_rank, seed + 3);
    w.linear_kv_proj = dense(cfg.head_dim, cfg.hidden_size, seed + 4);
    w.kv_layernorm = mx::random::normal({cfg.head_dim}, mx::bfloat16, 1.0f, 0.1f, mx::random::key(seed + 5));
    w.attn_sink = mx::random::normal({cfg.num_attention_heads}, mx::float32, 0.0f, 0.2f, mx::random::key(seed + 6));
    w.compressor_ape = mx::random::normal({cfg.compress_ratio, cfg.head_dim}, mx::bfloat16, 0.0f, 0.4f, mx::random::key(seed + 7));
    w.compressor_linear_wgate = dense(cfg.head_dim, cfg.hidden_size, seed + 8);
    w.compressor_linear_wkv = dense(cfg.head_dim, cfg.hidden_size, seed + 9);
    w.compressor_norm = mx::random::normal({cfg.head_dim}, mx::bfloat16, 1.0f, 0.1f, mx::random::key(seed + 10));
    w.vha_postmix_U = mx::random::normal({cfg.num_attention_heads, cfg.vha_rank}, mx::bfloat16, 0.0f, 0.2f, mx::random::key(seed + 11));
    w.vha_postmix_V = mx::random::normal({cfg.num_attention_heads, cfg.vha_rank}, mx::bfloat16, 0.0f, 0.2f, mx::random::key(seed + 12));
    w.linear_o_group_proj = dense(cfg.o_groups * cfg.o_lora_rank, cfg.hca_o_group_in_dim(), seed + 13);
    w.gate_proj = dense(cfg.o_groups * cfg.o_lora_rank, cfg.q_lora_rank, seed + 14);
    w.o_proj = dense(cfg.hidden_size, cfg.o_groups * cfg.o_lora_rank, seed + 15);
    return w;
}

void hca_compressor_fused_parity() {
    e::Ernie55AttnConfig cfg;
    e::Ernie55HcaWeights w;
    w.compressor_ape = mx::random::normal({128, 512}, mx::bfloat16, 0.0f, 0.5f, mx::random::key(901));
    w.compressor_norm = mx::random::normal({512}, mx::bfloat16, 1.0f, 0.2f, mx::random::key(902));
    const array yarn_freqs = e::detail::yarn_inv_freqs_gpu(
        cfg.qk_rope_head_dim, cfg.compress_rope_theta,
        cfg.original_max_position_embeddings, cfg.yarn_factor,
        cfg.yarn_beta_fast, cfg.yarn_beta_slow);
    mx::eval(w.compressor_ape, w.compressor_norm, yarn_freqs);

    // 1. Multi-step cohort with unaligned row slices, cross-chunk boundaries, and truncate rollback.
    {
        std::vector<e::Ernie55HcaState> sf, ss;
        for (int i = 0; i < 4; ++i) {
            sf.emplace_back(cfg);
            ss.emplace_back(cfg);
        }
        const std::vector<std::vector<int>> steps = {
            {256, 128, 300, 15},
            {73, 129, 200, 120},
            {0, 128, 0, 1},
        };
        for (size_t si = 0; si < steps.size(); ++si) {
            int tot = 0;
            for (int c : steps[si]) tot += c;
            // Offset slices by 3 rows to exercise non-4-row-aligned views.
            array v_big = mx::random::normal({tot + 5, 512}, mx::float32, 0.0f, 1.0f, mx::random::key(910 + si));
            array g_big = mx::random::normal({tot + 5, 512}, mx::float32, 0.0f, 1.0f, mx::random::key(920 + si));
            array swa_big = mx::random::normal({tot + 5, 512}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(930 + si));
            array v = mx::slice(v_big, {3, 0}, {3 + tot, 512});
            array g = mx::slice(g_big, {3, 0}, {3 + tot, 512});
            array swa = mx::slice(swa_big, {3, 0}, {3 + tot, 512});
            mx::eval(v, g, swa);

            std::vector<e::Ernie55HcaState*> pf{&sf[0], &sf[1], &sf[2], &sf[3]};
            std::vector<e::Ernie55HcaState*> ps{&ss[0], &ss[1], &ss[2], &ss[3]};
            std::vector<int> starts_f, starts_s;
            for (int i = 0; i < 4; ++i) {
                starts_f.push_back(sf[i].total_tokens);
                starts_s.push_back(ss[i].total_tokens);
            }
            {
                ScopedEnvVar env_on("VESPERFORGE_ERNIE55_HCA_COMPRESS_FUSED", "1");
                const uint64_t before = e::hca_compress_fused_dispatch_count();
                e::hca_update_states_from_proj_cohort(cfg, w, pf, v, g, swa, yarn_freqs, starts_f, steps[si]);
                if (e::hca_compress_fused_dispatch_count() != before + 1u) {
                    throw std::runtime_error("HCA compressor cohort must dispatch fused kernel exactly once");
                }
            }
            {
                ScopedEnvVar env_off("VESPERFORGE_ERNIE55_HCA_COMPRESS_FUSED", "0");
                const uint64_t before = e::hca_compress_fused_dispatch_count();
                e::hca_update_states_from_proj_cohort(cfg, w, ps, v, g, swa, yarn_freqs, starts_s, steps[si]);
                if (e::hca_compress_fused_dispatch_count() != before) {
                    throw std::runtime_error("HCA compressor ENV=0 must not dispatch fused kernel");
                }
            }
            for (int i = 0; i < 4; ++i) {
                if (sf[i].global_count() != ss[i].global_count()) {
                    throw std::runtime_error("HCA compressor global_count mismatch");
                }
                if (sf[i].global_count() > 0 &&
                    !bitwise_equal(sf[i].global_pool.read_prefix_eval(sf[i].global_count()),
                                   ss[i].global_pool.read_prefix_eval(ss[i].global_count()))) {
                    throw std::runtime_error("HCA compressor global_pool 0-ULP mismatch");
                }
                if ((sf[i].prev_completed != nullptr) != (ss[i].prev_completed != nullptr)) {
                    throw std::runtime_error("HCA compressor prev_completed presence mismatch");
                }
                if (sf[i].prev_completed &&
                    (!bitwise_equal(sf[i].prev_completed->kv_f32, ss[i].prev_completed->kv_f32) ||
                     !bitwise_equal(sf[i].prev_completed->gate_f32, ss[i].prev_completed->gate_f32))) {
                    throw std::runtime_error("HCA compressor prev_completed 0-ULP mismatch");
                }
            }
        }
        // Rollback lane 1 across its last completed block boundary and append again.
        const int target = sf[1].total_tokens - 10;
        sf[1].truncate(target);
        ss[1].truncate(target);
        array v_rb = mx::random::normal({140, 512}, mx::float32, 0.0f, 1.0f, mx::random::key(940));
        array g_rb = mx::random::normal({140, 512}, mx::float32, 0.0f, 1.0f, mx::random::key(941));
        array s_rb = mx::random::normal({140, 512}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(942));
        mx::eval(v_rb, g_rb, s_rb);
        {
            ScopedEnvVar env_on("VESPERFORGE_ERNIE55_HCA_COMPRESS_FUSED", "1");
            e::hca_update_state_from_proj(cfg, w, sf[1], v_rb, g_rb, s_rb, yarn_freqs, target, 140);
        }
        {
            ScopedEnvVar env_off("VESPERFORGE_ERNIE55_HCA_COMPRESS_FUSED", "0");
            e::hca_update_state_from_proj(cfg, w, ss[1], v_rb, g_rb, s_rb, yarn_freqs, target, 140);
        }
        if (!bitwise_equal(sf[1].global_pool.read_prefix_eval(sf[1].global_count()),
                           ss[1].global_pool.read_prefix_eval(ss[1].global_count()))) {
            throw std::runtime_error("HCA compressor post-truncate 0-ULP mismatch");
        }
    }

    // 2. Empty sequence (size == 0) and 1M position boundary (2D grid).
    {
        e::Ernie55HcaState st_empty(cfg);
        array v0 = mx::zeros({0, 512}, mx::float32);
        array g0 = mx::zeros({0, 512}, mx::float32);
        array s0 = mx::zeros({0, 512}, mx::bfloat16);
        const uint64_t before = e::hca_compress_fused_dispatch_count();
        ScopedEnvVar env_on("VESPERFORGE_ERNIE55_HCA_COMPRESS_FUSED", "1");
        e::hca_update_state_from_proj(cfg, w, st_empty, v0, g0, s0, yarn_freqs, 0, 0);
        if (e::hca_compress_fused_dispatch_count() != before || st_empty.total_tokens != 0) {
            throw std::runtime_error("HCA compressor size==0 must be a no-op");
        }

        e::Ernie55HcaState st_1m_f(cfg), st_1m_s(cfg);
        st_1m_f.total_tokens = 1000064;
        st_1m_s.total_tokens = 1000064;
        array v1 = mx::random::normal({256, 512}, mx::float32, 0.0f, 1.0f, mx::random::key(950));
        array g1 = mx::random::normal({256, 512}, mx::float32, 0.0f, 1.0f, mx::random::key(951));
        array s1 = mx::random::normal({256, 512}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(952));
        mx::eval(v1, g1, s1);
        e::hca_update_state_from_proj(cfg, w, st_1m_f, v1, g1, s1, yarn_freqs, 1000064, 256);
        {
            ScopedEnvVar env_off("VESPERFORGE_ERNIE55_HCA_COMPRESS_FUSED", "0");
            e::hca_update_state_from_proj(cfg, w, st_1m_s, v1, g1, s1, yarn_freqs, 1000064, 256);
        }
        if (!bitwise_equal(st_1m_f.global_pool.read_prefix_eval(st_1m_f.global_pool.length()),
                           st_1m_s.global_pool.read_prefix_eval(st_1m_s.global_pool.length()))) {
            throw std::runtime_error("HCA compressor 1M position 0-ULP mismatch");
        }
    }

    // 3. Isolated special values across separate 128-row blocks: normal, qNaN, +Inf, -Inf, subnormal, -0.0f.
    {
        const int blocks = 6;
        const int rows = blocks * 128;
        std::vector<float> vh(static_cast<size_t>(rows) * 512u, 0.25f);
        std::vector<float> gh(static_cast<size_t>(rows) * 512u, 0.1f);
        for (size_t i = 0; i < vh.size(); ++i) {
            vh[i] = std::sin(static_cast<float>(i) * 0.017f) * 0.7f;
            gh[i] = std::cos(static_cast<float>(i) * 0.013f) * 0.5f;
        }
        // Block 1: isolated qNaN in gate and kv on distinct columns.
        gh[(1 * 128 + 5) * 512 + 7] = std::numeric_limits<float>::quiet_NaN();
        vh[(1 * 128 + 9) * 512 + 460] = std::numeric_limits<float>::quiet_NaN();
        // Block 2: +Inf.
        gh[(2 * 128 + 3) * 512 + 12] = std::numeric_limits<float>::infinity();
        // Block 3: -Inf.
        gh[(3 * 128 + 4) * 512 + 13] = -std::numeric_limits<float>::infinity();
        // Block 4: subnormal values.
        for (int r = 0; r < 128; ++r) {
            vh[(4 * 128 + r) * 512 + 14] = 1e-40f;
            gh[(4 * 128 + r) * 512 + 14] = 1e-40f;
        }
        // Block 5: -0.0f values.
        for (int r = 0; r < 128; ++r) {
            vh[(5 * 128 + r) * 512 + 15] = -0.0f;
            gh[(5 * 128 + r) * 512 + 15] = -0.0f;
        }
        array v_sp(vh.data(), {rows, 512}, mx::float32);
        array g_sp(gh.data(), {rows, 512}, mx::float32);
        array s_sp = mx::zeros({rows, 512}, mx::bfloat16);
        e::Ernie55HcaState st_f(cfg), st_s(cfg);
        {
            ScopedEnvVar env_on("VESPERFORGE_ERNIE55_HCA_COMPRESS_FUSED", "1");
            e::hca_update_state_from_proj(cfg, w, st_f, v_sp, g_sp, s_sp, yarn_freqs, 0, rows);
        }
        {
            ScopedEnvVar env_off("VESPERFORGE_ERNIE55_HCA_COMPRESS_FUSED", "0");
            e::hca_update_state_from_proj(cfg, w, st_s, v_sp, g_sp, s_sp, yarn_freqs, 0, rows);
        }
        if (!bitwise_equal(st_f.global_pool.read_prefix_eval(blocks),
                           st_s.global_pool.read_prefix_eval(blocks))) {
            throw std::runtime_error("HCA compressor isolated special values 0-ULP mismatch");
        }
    }

    // 4. Real production call chain (hca_forward_cohort) + negative fallbacks (ratio!=128, bf16 v_all, CPU).
    {
        e::Ernie55AttnConfig small_cfg;
        small_cfg.hidden_size = 64;
        small_cfg.num_attention_heads = 64;
        small_cfg.q_lora_rank = 64;
        small_cfg.o_groups = 8;
        small_cfg.o_lora_rank = 64;
        auto hw = make_hca_weights(small_cfg, 960);
        array x = mx::random::normal({256, small_cfg.hidden_size}, mx::bfloat16, 0.0f, 0.3f, mx::random::key(999));
        mx::eval(x);
        e::Ernie55HcaState st0_f(small_cfg), st1_f(small_cfg), st0_s(small_cfg), st1_s(small_cfg);
        const std::array<int, 2> starts{0, 0};
        const std::array<int, 2> counts{128, 128};
        array out_f(0.0f), out_s(0.0f);
        {
            ScopedEnvVar env_on("VESPERFORGE_ERNIE55_HCA_COMPRESS_FUSED", "1");
            const uint64_t before = e::hca_compress_fused_dispatch_count();
            out_f = e::hca_forward_cohort(small_cfg, hw, {&st0_f, &st1_f}, x, starts, counts, true);
            if (e::hca_compress_fused_dispatch_count() != before + 1u) {
                throw std::runtime_error("hca_forward_cohort must dispatch fused HCA compressor once");
            }
        }
        {
            ScopedEnvVar env_off("VESPERFORGE_ERNIE55_HCA_COMPRESS_FUSED", "0");
            const uint64_t before = e::hca_compress_fused_dispatch_count();
            out_s = e::hca_forward_cohort(small_cfg, hw, {&st0_s, &st1_s}, x, starts, counts, true);
            if (e::hca_compress_fused_dispatch_count() != before) {
                throw std::runtime_error("hca_forward_cohort ENV=0 must not dispatch fused HCA compressor");
            }
        }
        if (!bitwise_equal(out_f, out_s)) {
            throw std::runtime_error("hca_forward_cohort end-to-end 0-ULP mismatch");
        }

        // Negative fallback 1: compress_ratio != 128.
        {
            ScopedEnvVar env_on("VESPERFORGE_ERNIE55_HCA_COMPRESS_FUSED", "1");
            e::Ernie55AttnConfig cfg64;
            cfg64.compress_ratio = 64;
            e::Ernie55HcaWeights w64;
            w64.compressor_ape = mx::random::normal({64, 512}, mx::bfloat16, 0.0f, 0.5f, mx::random::key(970));
            w64.compressor_norm = w.compressor_norm;
            e::Ernie55HcaState st64(cfg64);
            array v64 = mx::random::normal({64, 512}, mx::float32, 0.0f, 1.0f, mx::random::key(971));
            array g64 = mx::random::normal({64, 512}, mx::float32, 0.0f, 1.0f, mx::random::key(972));
            array s64 = mx::random::normal({64, 512}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(973));
            const uint64_t before = e::hca_compress_fused_dispatch_count();
            e::hca_update_state_from_proj(cfg64, w64, st64, v64, g64, s64, yarn_freqs, 0, 64);
            if (e::hca_compress_fused_dispatch_count() != before || st64.global_count() != 1) {
                throw std::runtime_error("compress_ratio!=128 must fall back to stock path");
            }
        }
        // Negative fallback 2: non-float32 v_all dtype.
        {
            ScopedEnvVar env_on("VESPERFORGE_ERNIE55_HCA_COMPRESS_FUSED", "1");
            e::Ernie55HcaState st_bf(cfg);
            array v_bf = mx::random::normal({128, 512}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(974));
            array g_f = mx::random::normal({128, 512}, mx::float32, 0.0f, 1.0f, mx::random::key(975));
            array s_bf = mx::random::normal({128, 512}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(976));
            const uint64_t before = e::hca_compress_fused_dispatch_count();
            e::hca_update_state_from_proj(cfg, w, st_bf, v_bf, g_f, s_bf, yarn_freqs, 0, 128);
            if (e::hca_compress_fused_dispatch_count() != before || st_bf.global_count() != 1) {
                throw std::runtime_error("non-float32 v_all must fall back to stock path");
            }
        }
        // Negative fallback 3: CPU device.
        {
            ScopedEnvVar env_on("VESPERFORGE_ERNIE55_HCA_COMPRESS_FUSED", "1");
            mx::set_default_device(mx::Device::cpu);
            e::Ernie55HcaState st_cpu(cfg);
            array vc = mx::zeros({128, 512}, mx::float32);
            array gc = mx::zeros({128, 512}, mx::float32);
            array sc = mx::zeros({128, 512}, mx::bfloat16);
            const uint64_t before = e::hca_compress_fused_dispatch_count();
            e::hca_update_state_from_proj(cfg, w, st_cpu, vc, gc, sc, yarn_freqs, 0, 128);
            mx::set_default_device(mx::Device::gpu);
            if (e::hca_compress_fused_dispatch_count() != before || st_cpu.global_count() != 1) {
                throw std::runtime_error("CPU device must fall back to stock path");
            }
        }
    }
    std::printf("HCA compressor fused parity, special values, and negative fallbacks passed\n");
}

void prefill_dedup_parity_and_peak() {
    auto make_4b_slice_3d = [](int d0, int d1, int d2, uint64_t seed) -> array {
        const size_t n = static_cast<size_t>(d0) * static_cast<size_t>(d1) * static_cast<size_t>(d2);
        array flat = random({static_cast<int>(n + 4)}, seed);
        mx::eval(flat);
        array sl = mx::reshape(mx::slice(flat, {2}, {static_cast<int>(n + 2)}), {d0, d1, d2});
        mx::eval(sl);
        if (!sl.flags().row_contiguous || sl.offset() != 4u ||
            (reinterpret_cast<uintptr_t>(sl.data<uint8_t>()) % 16u) != 4u) {
            throw std::runtime_error("4B slice must be row_contiguous with offset()==4u and %16u==4u");
        }
        return sl;
    };

    // 1. Non-contiguous lazy transpose q_abs parity (1-page and 16-page multi-batch) + peak drop.
    {
        auto c1 = make_case(true, 256, 0, 512, 0, 64);
        array q_hm = random({64, 256, 512}, 501);
        mx::eval(q_hm);
        auto run_case = [&](bool dedup, size_t* peak_out) -> array {
            ScopedEnvVar env("VESPERFORGE_ERNIE55_PREFILL_DEDUP", dedup ? "1" : "0");
            if (peak_out) {
                mx::synchronize();
                mx::clear_cache();
                mx::reset_peak_memory();
            }
            array q_lazy = mx::transpose(q_hm, {1, 0, 2});
            c1.q = q_lazy;
            array out = candidate(c1);
            mx::eval(out);
            mx::synchronize();
            if (peak_out) *peak_out = mx::get_peak_memory();
            return out;
        };
        array ref = run_case(false, nullptr);
        array got = run_case(true, nullptr);
        if (!bitwise_equal(ref, got)) {
            throw std::runtime_error("MLA prefill dedup 1-page 0-ULP mismatch");
        }
        ref = array(0.0f);
        got = array(0.0f);
        mx::synchronize();
        mx::clear_cache();
        const size_t active_before = mx::get_active_memory();
        size_t peak_off = 0, peak_on = 0;
        { array o = run_case(false, &peak_off); (void)o; }
        { array o = run_case(true, &peak_on); (void)o; }
        mx::synchronize();
        mx::clear_cache();
        const size_t active_after = mx::get_active_memory();
        if (active_after != active_before) {
            throw std::runtime_error("MLA prefill dedup leaked active memory");
        }
        // 15 redundant copies of [256, 64, 512] bf16 = 240 MiB saved; assert >= 128 MiB.
        if (peak_on + (128ull << 20) > peak_off) {
            throw std::runtime_error("MLA prefill dedup did not save expected >= 128 MiB peak");
        }
    }

    // 2. Multi-batch (16 pages -> 2 batches) non-contiguous lazy transpose q_abs 0-ULP.
    {
        auto c2 = make_case(true, 33, 15 * 64 - 1, 64, 137, 64);
        array q_hm = random({64, 33, 512}, 502);
        mx::eval(q_hm);
        array ref(0.0f), got(0.0f);
        {
            ScopedEnvVar env("VESPERFORGE_ERNIE55_PREFILL_DEDUP", "0");
            c2.q = mx::transpose(q_hm, {1, 0, 2});
            ref = candidate(c2);
        }
        {
            ScopedEnvVar env("VESPERFORGE_ERNIE55_PREFILL_DEDUP", "1");
            c2.q = mx::transpose(q_hm, {1, 0, 2});
            got = candidate(c2);
        }
        if (!bitwise_equal(ref, got)) {
            throw std::runtime_error("MLA prefill dedup multi-batch 0-ULP mismatch");
        }
    }

    // 3. HCA non-contiguous lazy transpose + 4B-sliced MLA/HCA 0-ULP.
    for (bool mla : {false, true}) {
        auto c = make_case(mla, 32, mla ? 127 : 128 * 4 - 15, 64, mla ? 137 : 0, 64);
        c.q = make_4b_slice_3d(32, 64, 512, mla ? 503 : 504);
        if (mla) {
            c.rope = make_4b_slice_3d(32, 64, 64, 505);
        }
        array ref(0.0f), got(0.0f);
        {
            ScopedEnvVar env("VESPERFORGE_ERNIE55_PREFILL_DEDUP", "0");
            ref = candidate(c);
        }
        {
            ScopedEnvVar env("VESPERFORGE_ERNIE55_PREFILL_DEDUP", "1");
            got = candidate(c);
        }
        if (!bitwise_equal(ref, got)) {
            throw std::runtime_error("4B-sliced prefill dedup 0-ULP mismatch");
        }
    }
    std::printf("Prefill dedup 0-ULP, 4B-slice, and peak savings passed\n");
}

void prefill_pipe_parity() {
    using namespace e::prefill_detail;
    {
        ScopedEnvVar env("VESPERFORGE_ERNIE55_PREFILL_PIPE", nullptr);
        if (prefill_pipe_active(255, 64, 2) ||
            prefill_pipe_active(256, 64, 1) ||
            !prefill_pipe_active(256, 64, 2)) {
            throw std::runtime_error("prefill pipeline eligibility at the state size or batch threshold");
        }
    }

    constexpr int seq = 511;
    constexpr int heads = 64;
    constexpr int page_rows = 64;
    const int start = 44 * page_rows - 64;
    auto c = make_case(true, seq, start, page_rows, 137);
    const int count = seq * heads * 512;
    auto padded = random({count + 2}, 601);
    mx::eval(padded);
    c.q = mx::reshape(mx::slice(padded, {2}, {count + 2}), {seq, heads, 512});
    mx::eval(c.q);
    if (c.q.offset() != 4u || !c.q.flags().row_contiguous) {
        throw std::runtime_error("prefill pipe query must have a 4-byte offset");
    }

    // Mask one query entirely, with an empty sink for every head.
    auto ids = mx::concatenate({
        mx::full({1, c.selected.shape(1)}, -1, mx::int32),
        mx::slice(c.selected, {1, 0}, c.selected.shape())
    }, 0);
    c.selected = ids;
    c.sink = mx::full({heads}, -INFINITY, mx::float32);
    mx::eval(c.q, c.selected, c.sink);
    array baseline(0.0f), actual(0.0f);
    const auto before = prefill_pipe_submissions;
    {
        ScopedEnvVar env("VESPERFORGE_ERNIE55_PREFILL_PIPE", "0");
        baseline = candidate(c);
        if (prefill_pipe_submissions != before) {
            throw std::runtime_error("prefill pipe ENV=0 must disable eager submits");
        }
    }
    {
        ScopedEnvVar env("VESPERFORGE_ERNIE55_PREFILL_PIPE", nullptr);
        actual = candidate(c);
        if (prefill_pipe_submissions != before + 2 || actual.is_available()) {
            throw std::runtime_error("three page batches must submit two states and return a lazy output");
        }
    }
    const auto untimed_wide = run_batches<kWidePageBindings>(c.q, c.rope, c.sink, c.q, c.selected, c.pool,
        c.start, c.ratio, 0, 0, 0, c.scale, true, c.selected.shape(1), c.pool.length(), false);
    if (!bitwise_equal(untimed_wide, actual)) {
        throw std::runtime_error("prefill pipe must be bit-exact at the same page binding count");
    }
    const auto a = mx::astype(actual, mx::float32);
    const auto b = mx::astype(baseline, mx::float32);
    const auto error = a - b;
    const auto max_abs = mx::max(mx::abs(error));
    const auto rel_l2 = mx::sqrt(mx::sum(mx::square(error)) / mx::sum(mx::square(b)));
    const auto masked = mx::all(mx::slice(a, {0, 0, 0}, {1, heads, 512}) == array(0.0f));
    const auto finite = mx::all(mx::isfinite(a));
    mx::eval(max_abs, rel_l2, masked, finite);
    if (!masked.item<bool>() || !finite.item<bool>() ||
        !(max_abs.item<float>() <= 0.002f && rel_l2.item<float>() <= 0.005f)) {
        throw std::runtime_error("wide prefill changed masked rows or exceeded the Auto tolerance");
    }
    c.q = mx::slice(c.q, {0, 0, 0}, {0, heads, 512});
    const auto empty = candidate(c);
    if (empty.shape() != mx::Shape{0, heads, 512} || empty.dtype() != mx::bfloat16 ||
        prefill_pipe_submissions != before + 2) {
        throw std::runtime_error("empty prefill must preserve shape and avoid state submits");
    }
    std::printf("Prefill pipe gate, dispatch count, lazy output, exact scheduling and Auto parity passed\n");
}

void prefill_hg2_and_wide_parity() {
    using namespace e::prefill_detail;
    auto make_offset_slice_3d = [](int d0, int d1, int d2, int elem_off, uint64_t seed) -> array {
        const size_t n = static_cast<size_t>(d0) * static_cast<size_t>(d1) * static_cast<size_t>(d2);
        array flat = random({static_cast<int>(n) + elem_off + 4}, seed);
        mx::eval(flat);
        array sl = mx::reshape(
            mx::slice(flat, {elem_off}, {static_cast<int>(n) + elem_off}), {d0, d1, d2});
        mx::eval(sl);
        const int64_t expected_bytes = static_cast<int64_t>(elem_off) * 2;
        if (!sl.flags().row_contiguous || static_cast<int64_t>(sl.offset()) != expected_bytes) {
            throw std::runtime_error("offset slice must preserve row_contiguous and byte offset");
        }
        return sl;
    };

    auto check_hg2_0ulp = [](const Case& c, bool expect_hg2, const char* label) {
        array out_off(0.0f), out_on(0.0f);
        {
            ScopedEnvVar env("VESPERFORGE_ERNIE55_PREFILL_HG2", "0");
            const uint64_t before = prefill_hg2_dispatches;
            out_off = candidate(c);
            if (prefill_hg2_dispatches != before) {
                throw std::runtime_error(std::string(label) + ": HG2=0 must not dispatch HG=2 kernel");
            }
        }
        {
            ScopedEnvVar env("VESPERFORGE_ERNIE55_PREFILL_HG2", nullptr);
            const uint64_t before = prefill_hg2_dispatches;
            out_on = candidate(c);
            const bool dispatched = prefill_hg2_dispatches > before;
            if (expect_hg2 != dispatched) {
                throw std::runtime_error(std::string(label) + ": default entry HG=2 dispatch mismatch");
            }
        }
        if (!bitwise_equal(out_off, out_on)) {
            throw std::runtime_error(std::string(label) + ": HG2=1 vs HG2=0 0-ULP mismatch");
        }
    };

    // 1. Head counts covering <=16 fallback, 32-divisible, and non-32-divisible tail head groups.
    for (int heads : {16, 32, 35, 48, 51, 64}) {
        const bool expect_hg2 = heads > 16;
        check_hg2_0ulp(make_case(false, 24, 128 * 18 - 5, 32, 0, heads), expect_hg2, "HCA heads");
        check_hg2_0ulp(make_case(true, 24, 127, 64, 137, heads), expect_hg2, "Sparse MLA heads");
        check_hg2_0ulp(make_case(true, 24, 15 * 64 + 17, 64, 0, heads), expect_hg2, "Dense MLA heads");
    }

    // 2. +2B and +4B offset slices on q, rope, and swa.
    auto make_offset_slice_2d = [](int d0, int d1, int elem_off, uint64_t seed) -> array {
        const size_t n = static_cast<size_t>(d0) * static_cast<size_t>(d1);
        array flat = random({static_cast<int>(n) + elem_off + 4}, seed);
        mx::eval(flat);
        array sl = mx::reshape(
            mx::slice(flat, {elem_off}, {static_cast<int>(n) + elem_off}), {d0, d1});
        mx::eval(sl);
        const int64_t expected_bytes = static_cast<int64_t>(elem_off) * 2;
        if (!sl.flags().row_contiguous || static_cast<int64_t>(sl.offset()) != expected_bytes) {
            throw std::runtime_error("2d offset slice must preserve row_contiguous and byte offset");
        }
        return sl;
    };
    for (int elem_off : {1, 2}) {
        for (bool mla : {false, true}) {
            auto c = make_case(mla, 24, mla ? 127 : 128 * 4 - 7, 64, mla ? 137 : 0, 48);
            c.q = make_offset_slice_3d(24, 48, 512, elem_off, 710 + elem_off + (mla ? 10 : 0));
            if (mla) {
                c.rope = make_offset_slice_3d(24, 48, 64, elem_off, 730 + elem_off);
            } else {
                c.swa = make_offset_slice_2d(c.swa.shape(0), 512, elem_off, 740 + elem_off);
            }
            check_hg2_0ulp(c, true, elem_off == 1 ? "+2B offset slice" : "+4B offset slice");
            if (!mla) parity(c);
        }
    }

    // 3. Multi-batch Sparse MLA with all-empty intermediate page batches (Warp-0 zero-barrier skip).
    {
        auto c = make_case(true, 32, 46 * 64 - 32, 64, 160, 64);
        std::vector<int> ids(static_cast<size_t>(c.seq) * 160u, -1);
        for (int t = 0; t < c.seq; ++t) {
            const int pos = c.start + t;
            // First 32 keys in page 0 (batch 0); batch 1 (pages 22..43) is 100% empty; last 32 keys in batch 2.
            for (int k = 0; k < 32; ++k) ids[static_cast<size_t>(t) * 160u + k] = k;
            for (int k = 0; k < 32; ++k) ids[static_cast<size_t>(t) * 160u + 128 + k] = pos - 31 + k;
        }
        c.selected = array(ids.data(), {c.seq, 160}, mx::int32);
        mx::eval(c.selected);
        check_hg2_0ulp(c, true, "Sparse MLA all-empty middle batch");
        parity(c);
    }

    // 4. Boundary page counts (15, 16, 22, 23, 44, 45) + non-32-divisible page_rows=24 fallback.
    for (int npages : {15, 16, 22, 23, 44, 45}) {
        auto c_mla = make_case(true, 16, npages * 32 - 16, 32, 0, 64);
        check_hg2_0ulp(c_mla, true, "Dense MLA boundary pages");
        // Verify 22-page vs 15-page is 0-ULP on sequential keys (page_rows % 32 == 0).
        const int total = std::min(c_mla.pool.length(), c_mla.start + c_mla.seq);
        const array ref15 = run_batches<kPageBindings>(
            c_mla.q, c_mla.rope, c_mla.sink, c_mla.q, c_mla.selected, c_mla.pool,
            c_mla.start, 1, 0, 0, 0, c_mla.scale, true, 0, total, false);
        if (!bitwise_equal(ref15, candidate(c_mla))) {
            throw std::runtime_error("Dense MLA 22-page vs 15-page 0-ULP mismatch");
        }
    }
    {
        auto c_odd = make_case(true, 16, 17 * 24 - 16, 24, 0, 48);
        check_hg2_0ulp(c_odd, true, "Non-32-divisible page_rows=24");
        parity(c_odd);
    }

    // 5. Cross-ring SWA wraparound for HCA (direct + non-direct ring boundary).
    {
        const int ring = 128;
        const int seq = 32;
        const int start = 128 * 3 - 10;
        auto pool = pages((start + seq) / 128, 32, 512);
        array q = random({seq, 64, 512}, 801);
        array sink = mx::astype(random({64}, 802), mx::float32);
        array swa_ring = random({ring, 512}, 803);
        mx::eval(q, sink, swa_ring);
        array out_off(0.0f), out_on(0.0f);
        {
            ScopedEnvVar env("VESPERFORGE_ERNIE55_PREFILL_HG2", "0");
            out_off = e::hca_prefill_attention(q, sink, pool, swa_ring, start, 128, 128, 0, ring);
        }
        {
            ScopedEnvVar env("VESPERFORGE_ERNIE55_PREFILL_HG2", nullptr);
            out_on = e::hca_prefill_attention(q, sink, pool, swa_ring, start, 128, 128, 0, ring);
        }
        if (!bitwise_equal(out_off, out_on)) {
            throw std::runtime_error("HCA cross-ring SWA wraparound HG2 0-ULP mismatch");
        }
    }

    // 6. Isolated special values (qNaN, +Inf, -Inf, -0.0f, subnormal) across distinct query rows.
    {
        auto c = make_case(true, 16, 95, 64, 64, 64);
        array q_f32 = mx::astype(mx::contiguous(c.q), mx::float32);
        mx::eval(q_f32);
        std::vector<float> qh(q_f32.data<float>(), q_f32.data<float>() + q_f32.size());
        const size_t row_stride = 64u * 512u;
        qh[1u * row_stride + 7u] = std::numeric_limits<float>::quiet_NaN();
        qh[2u * row_stride + 11u] = std::numeric_limits<float>::infinity();
        qh[3u * row_stride + 13u] = -std::numeric_limits<float>::infinity();
        for (size_t j = 0; j < 512u; ++j) {
            qh[4u * row_stride + j] = -0.0f;
            qh[5u * row_stride + j] = 1e-40f;
        }
        c.q = mx::astype(array(qh.data(), {16, 64, 512}, mx::float32), mx::bfloat16);
        mx::eval(c.q);
        check_hg2_0ulp(c, true, "Isolated special values");
        // Verify unaffected normal rows (row 0 and rows 6..15) stay finite.
        array out = candidate(c);
        const auto ok0 = mx::all(mx::isfinite(mx::slice(out, {0, 0, 0}, {1, 64, 512})));
        const auto ok_tail = mx::all(mx::isfinite(mx::slice(out, {6, 0, 0}, {16, 64, 512})));
        mx::eval(ok0, ok_tail);
        if (!ok0.item<bool>() || !ok_tail.item<bool>()) {
            throw std::runtime_error("Isolated special values leaked across query rows");
        }
    }

    // 7. NaN-poisoned page tails with heads=64 (exercising HG=2).
    {
        auto c = make_case(true, 16, 128 * 64, 128, 0, 64);
        for (int step : {1, 31, 32, 33, 63, 64}) {
            c.pool = pages(step, 128, 576, true);
            const auto finite = mx::all(mx::isfinite(candidate(c)));
            mx::eval(finite);
            if (!finite.item<bool>()) {
                throw std::runtime_error("HG=2 consumed a NaN-poisoned KV tail row");
            }
        }
    }

    // 8. Multi-batch HCA 22-page 1-lag pipeline submission count + 0-ULP vs 15-page no-pipe.
    {
        constexpr int seq = 256;
        constexpr int heads = 64;
        auto c = make_case(false, seq, 128 * 24 * 32 - seq, 32, 0, heads);
        const uint64_t before = prefill_pipe_submissions;
        array actual(0.0f);
        {
            ScopedEnvVar env("VESPERFORGE_ERNIE55_PREFILL_PIPE", nullptr);
            actual = candidate(c);
        }
        if (prefill_pipe_submissions != before + 1u || actual.is_available()) {
            throw std::runtime_error("2-batch HCA >=32MiB must submit 1-lag state and return lazy output");
        }
        const int total = std::min(c.pool.length(), (c.start + c.seq) / c.ratio);
        const array ref15 = run_batches<kPageBindings>(
            c.q, c.q, c.sink, c.swa, mx::zeros({1, 8}, mx::int32), c.pool,
            c.start, c.ratio, c.window, c.base, 0, 1.0f / std::sqrt(512.0f), false, 0, total, false);
        if (!bitwise_equal(ref15, actual)) {
            throw std::runtime_error("Multi-batch HCA 22-page 1-lag vs 15-page no-pipe 0-ULP mismatch");
        }
    }

    // 9. Multi-batch Sparse MLA empty-middle-batch peak regression guard (must stay within 3 state buffers).
    {
        constexpr int seq = 256;
        constexpr int heads = 64;
        constexpr int page_rows = 32;
        constexpr int num_pages = 6 * kWidePageBindings; // 6 batches of 22 pages
        auto c = make_case(true, seq, num_pages * page_rows - seq, page_rows, 160, heads);
        std::vector<int> ids(static_cast<size_t>(seq) * 160u, -1);
        for (int t = 0; t < seq; ++t) {
            const int pos = c.start + t;
            // Batch 0 active, batches 1..4 100% empty, batch 5 active.
            for (int k = 0; k < 32; ++k) ids[static_cast<size_t>(t) * 160u + k] = k;
            for (int k = 0; k < 32; ++k) ids[static_cast<size_t>(t) * 160u + 128 + k] = pos - 31 + k;
        }
        c.selected = array(ids.data(), {seq, 160}, mx::int32);
        mx::eval(c.selected);
        mx::synchronize();
        {
            ScopedEnvVar env("VESPERFORGE_ERNIE55_PREFILL_PIPE", nullptr);
            array warm = candidate(c);
            mx::eval(warm);
            mx::synchronize();
        }
        const size_t state_bytes = static_cast<size_t>(seq) * static_cast<size_t>(heads) * 514u * sizeof(float);
        const size_t out_bytes = static_cast<size_t>(seq) * static_cast<size_t>(heads) * 512u * 2u;
        const size_t max_delta = 3u * state_bytes + out_bytes + (4ull << 20);
        for (int iter = 0; iter < 5; ++iter) {
            mx::synchronize();
            mx::clear_cache();
            const size_t base_active = mx::get_active_memory();
            mx::reset_peak_memory();
            {
                ScopedEnvVar env("VESPERFORGE_ERNIE55_PREFILL_PIPE", nullptr);
                array out = candidate(c);
                mx::eval(out);
                mx::synchronize();
            }
            const size_t peak = mx::get_peak_memory();
            const size_t delta = peak > base_active ? (peak - base_active) : 0u;
            if (delta > max_delta) {
                throw std::runtime_error(
                    "Sparse MLA empty-middle-batch 1-lag pipeline allocated >3 state buffers");
            }
        }
    }

    std::printf("Prefill HG=2, +2B/+4B slices, empty batches, boundary pages, SWA ring, special values, HCA 22-page 1-lag, and empty-batch peak guard passed\n");
}

} // namespace

int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        for (int seq : {16, 32, 33, 64, 128, 256}) {
            parity(make_case(false, seq, 128 * 34 - 15, 32, 0));
            parity(make_case(true, seq, 127, 64, 137));
        }
        parity(make_case(true, 33, 15 * 64 - 1, 64, 0));
        parity(make_case(true, 33, 15 * 64 - 1, 64, 137));
        parity(make_case(true, 16, 200000 - 16, 4096, 2176));
        auto partial_heads = make_case(false, 16, 17, 128, 0, 3);
        partial_heads.sink = mx::astype(partial_heads.sink, mx::bfloat16);
        parity(partial_heads);
        const auto empty = candidate(make_case(false, 0, 17, 128, 0, 3));
        if (empty.shape() != mx::Shape{0, 3, 512} || empty.dtype() != mx::bfloat16)
            throw std::runtime_error("empty prefill must preserve the output shape and dtype");
        poisoned_tails();
        empty_attention_and_negative_infinity_sink();
        hca_compressor_fused_parity();
        prefill_dedup_parity_and_peak();
        prefill_pipe_parity();
        prefill_hg2_and_wide_parity();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
