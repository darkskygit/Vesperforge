// DeepSeek-V4.1 fused decode KV path 0-ULP parity suite: the RMSNorm route after split-K Trellis
// projections, `kv_norm` fused into the SWA ring write, in-place query tail RoPE, and the ragged
// cohort owner KV append against per-lane appends and one-row decode.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     native/deepseek41.cpp tests/native_dsv41_kv_swa_fused.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_dsv41_kv_swa_fused
//   /tmp/native_dsv41_kv_swa_fused

#include "deepseek41.hpp"
#include "deepseek41_fixture.hpp"
#include "deepseek41_snapshot.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using namespace vf;
using namespace vf::dsv41;
using vf::test::build_mini_model;
using vf::test::synth_array;

void require_true(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "ASSERTION FAILED: %s\n", msg.c_str());
        throw std::runtime_error(msg);
    }
}

struct ScopedEnv {
    std::string key;
    std::optional<std::string> prev;
    ScopedEnv(std::string k, const char* val) : key(std::move(k)) {
        if (const char* old = std::getenv(key.c_str())) prev = std::string(old);
        if (val) {
            setenv(key.c_str(), val, 1);
        } else {
            unsetenv(key.c_str());
        }
    }
    ~ScopedEnv() {
        if (prev) {
            setenv(key.c_str(), prev->c_str(), 1);
        } else {
            unsetenv(key.c_str());
        }
    }
};

void require_same_bytes(const Array& got, const Array& want, const std::string& label) {
    auto g = mx::contiguous(got);
    auto w = mx::contiguous(want);
    mx::eval(g, w);
    require_true(g.shape() == w.shape() && g.dtype() == w.dtype(), label + " shape or dtype mismatch");
    const auto* gp = g.data<uint8_t>();
    const auto* wp = w.data<uint8_t>();
    for (size_t i = 0; i < g.nbytes(); ++i) {
        if (gp[i] != wp[i]) {
            require_true(false, label + " differs at byte " + std::to_string(i) + " of " + std::to_string(g.nbytes()));
        }
    }
}

// Walk single-input view and cast nodes down to the producing primitive.
std::string producer_name(const Array& x) {
    Array cur = x;
    while (cur.has_primitive()) {
        const std::string name(cur.primitive().name());
        if ((name == "Reshape" || name == "AsType" || name == "Slice") && !cur.inputs().empty()) {
            cur = cur.inputs()[0];
            continue;
        }
        return name;
    }
    return "";
}

void test_trellis_rows_split_rms_route() {
    if (!mx::metal::is_nax_available()) {
        std::printf("[rms route] SKIP: no NAX GPU\n");
        return;
    }
    uint32_t rng_state = 7151u;
    const auto rng = [&] {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 17;
        rng_state ^= rng_state << 5;
        return rng_state;
    };
    bool saw_split = false;
    for (const auto& [n, k] : std::array{std::pair{512, 4096}, std::pair{1024, 7168}, std::pair{512, 8192}}) {
        Weights weights;
        const std::string key = "layer.wq_a";
        const int width = static_cast<int>(vf::TrellisCode::T3);
        std::vector<uint32_t> words(static_cast<size_t>(n / 16) * static_cast<size_t>(k / 16) * width);
        for (auto& w : words) w = rng();
        std::vector<float> rscale(static_cast<size_t>(n));
        for (auto& s : rscale) s = 0.015f + 0.005f * static_cast<float>(rng() % 7);
        std::vector<uint32_t> isign(static_cast<size_t>(k / 32));
        for (auto& s : isign) s = rng();
        std::vector<uint32_t> osign(static_cast<size_t>(n / 32));
        for (auto& s : osign) s = rng();
        insert_tensor(weights, key + ".tq_words", Array(words.data(), {n, (k * width) / 256}, mx::uint32));
        insert_tensor(weights, key + ".tq_rscale", Array(rscale.data(), {n}, mx::float32));
        insert_tensor(weights, key + ".tq_isign", Array(isign.data(), {k / 128, 4}, mx::uint32));
        insert_tensor(weights, key + ".tq_osign", Array(osign.data(), {n / 128, 4}, mx::uint32));
        const std::array<const char*, 1> keys{key.c_str()};
        const std::array<uint32_t, 1> widths{static_cast<uint32_t>(width)};
        weights.register_trellis_codes(keys, widths);
        weights.finalize_trellis();
        const auto* tr = weights.trellis_linear(key);
        require_true(tr != nullptr, "trellis entry registered");
        const Array weight = synth_array({n}, mx::bfloat16, 7200u + static_cast<uint32_t>(n), 1.0f);
        for (const int rows : {1, 3, 4, 8}) {
            const Array x = synth_array({rows, k}, mx::bfloat16, 7300u + static_cast<uint32_t>(rows * k), 0.3f);
            mx::eval(x);
            const Array y = trellis::project_linear(*tr, x);
            const std::string label = "n=" + std::to_string(n) + " k=" + std::to_string(k) +
                                      " rows=" + std::to_string(rows);
            // A compressor projection on BF16 rows matches the FP32 input route it replaced.
            require_same_bytes(linear_f32_quant_aware(x, weights, key, true),
                               trellis::project_linear(*tr, mx::astype(x, mx::float32)),
                               label + " Trellis compressor projection");
            if (producer_name(y) != "TrellisNaxRowsSplit") continue;
            saw_split = true;
            require_true(rms_norm_row_reduction(y), label + " split-K Trellis rows must qualify for the fused RMSNorm");
            const Array fused = rms_norm(y, weight, 1e-6f);
            require_true(producer_name(fused) == "CustomKernel", label + " RMSNorm must run as one kernel");
            require_same_bytes(fused, rms_norm_stock(y, weight, 1e-6f), label + " RMSNorm");
        }
    }
    require_true(saw_split, "no shape produced a split-K Trellis projection");
    std::printf("[rms route] split-K Trellis rows use the one-kernel RMSNorm and BF16 compressor input at 0 ULP\n");
}

std::vector<uint8_t> host_bytes(const Array& x) {
    auto c = mx::contiguous(x);
    mx::eval(c);
    return {c.data<uint8_t>(), c.data<uint8_t>() + c.nbytes()};
}

struct SwaCase {
    const char* name;
    int ring_size;
    std::vector<int> starts;
    std::vector<int> lengths;
};

// Norm weights as stored, read through a stride of two, and broadcast from one value.
std::vector<std::pair<std::string, Array>> norm_weight_layouts(int dim, mx::Dtype dtype) {
    const Array dense = synth_array({dim}, dtype, 7400u, 1.5f);
    const Array wide = synth_array({2 * dim}, dtype, 7401u, 1.5f);
    const Array strided = mx::slice(wide, {0}, {2 * dim}, {2});
    const Array broadcast = mx::broadcast_to(synth_array({1}, dtype, 7402u, 1.5f), {dim});
    mx::eval(dense, strided, broadcast);
    return {{"dense", dense}, {"stride-2", strided}, {"broadcast", broadcast}};
}

void test_swa_write_fused_kv_norm() {
    const Config cfg = Config::production_40();
    const int head_dim = cfg.head_dim;
    const int rope_dim = cfg.rope_head_dim;
    const int swa_gs = cfg.swa_main_group_size;
    const int swa_stride = head_dim + head_dim / swa_gs;
    const int window = 128;
    const rope::LayerInvFreqs freqs(cfg);
    const Array& inv_freqs = freqs.regular;

    std::vector<SwaCase> cases{
        {"ragged 3,2,1,2", 256, {7, 128, 255, 40}, {3, 2, 1, 2}},
        {"single W=4", 256, {0, 1, 255, 1024}, {1, 1, 1, 1}},
        {"single W=30 across lane chunks", 256, {}, {}},
        {"one lane of 300 rows across row chunks", 512, {700}, {300}},
        {"rows past 255 across lanes", 256, {}, {}},
    };
    for (int i = 0; i < 30; ++i) {
        cases[2].starts.push_back(i * 37 + 5);
        cases[2].lengths.push_back(1);
    }
    for (int i = 0; i < 3; ++i) {
        cases[4].starts.push_back(1000 + i * 300);
        cases[4].lengths.push_back(100);
    }

    for (const auto weight_dtype : {mx::bfloat16, mx::float32}) {
        for (const auto& [layout, weight] : norm_weight_layouts(head_dim, weight_dtype)) {
            const float eps = 1e-6f;
            for (size_t c = 0; c < cases.size(); ++c) {
                const auto& tc = cases[c];
                // Weight layouts and a transposed `wkv` run on the ragged case only.
                for (const bool transposed : {false, true}) {
                    if ((layout != "dense" || transposed) && c != 0) continue;
                    const int width = static_cast<int>(tc.starts.size());
                    const int rows = std::accumulate(tc.lengths.begin(), tc.lengths.end(), 0);
                    const std::string label = std::string(tc.name) +
                                              (weight_dtype == mx::bfloat16 ? " bf16 " : " f32 ") + layout +
                                              (transposed ? " transposed wkv" : "");
                    std::vector<PagedSwaRing> stock_rings, mlx_rings, fused_rings;
                    stock_rings.reserve(static_cast<size_t>(width));
                    mlx_rings.reserve(static_cast<size_t>(width));
                    fused_rings.reserve(static_cast<size_t>(width));
                    std::vector<PagedSwaRing*> stock_ptrs, mlx_ptrs, fused_ptrs;
                    std::vector<SwaRingMark> marks;
                    std::vector<std::vector<uint8_t>> before;
                    for (int i = 0; i < width; ++i) {
                        const Array init = quant::pack_fp8_ue8m0_gpu(
                            synth_array({tc.ring_size, head_dim}, mx::bfloat16, 7500u + static_cast<uint32_t>(i), 0.7f),
                            swa_gs);
                        mx::eval(init);
                        for (auto* rings : {&stock_rings, &mlx_rings, &fused_rings}) {
                            rings->emplace_back(tc.ring_size, window, swa_stride);
                            rings->back().write_rows_gpu(0, init);
                            mx::eval(rings->back().ring_array());
                        }
                        if ((i % 2) == 0) {
                            marks.push_back(fused_rings.back().capture_cow());
                            before.push_back(host_bytes(fused_rings.back().ring_array()));
                        }
                        stock_ptrs.push_back(&stock_rings.back());
                        mlx_ptrs.push_back(&mlx_rings.back());
                        fused_ptrs.push_back(&fused_rings.back());
                    }
                    Array raw = synth_array({rows, head_dim}, mx::bfloat16, 7600u + static_cast<uint32_t>(c), 2.0f);
                    if (transposed) raw = mx::transpose(mx::contiguous(mx::transpose(raw)));
                    mx::eval(raw);
                    require_true(raw.flags().row_contiguous != transposed, label + " wkv layout");
                    const SwaKvNorm kv_norm{weight, eps};
                    auto stock = swa_write_cohort_stock(rms_norm(raw, weight, eps), inv_freqs, tc.starts, tc.lengths,
                                                        stock_ptrs, rope_dim, swa_gs);
                    auto from_mlx = swa_write_cohort_stock(rms_norm_stock(raw, weight, eps), inv_freqs, tc.starts,
                                                           tc.lengths, mlx_ptrs, rope_dim, swa_gs);
                    auto fused = swa_write_cohort_gpu(raw, inv_freqs, tc.starts, tc.lengths, fused_ptrs, rope_dim,
                                                      swa_gs, &kv_norm);
                    for (int i = 0; i < width; ++i) {
                        const std::string lane = label + " lane=" + std::to_string(i);
                        require_same_bytes(fused[static_cast<size_t>(i)], stock[static_cast<size_t>(i)], lane + " ring");
                        if (!transposed) {
                            require_same_bytes(fused[static_cast<size_t>(i)], from_mlx[static_cast<size_t>(i)],
                                               lane + " ring against the MLX RMSNorm graph");
                        }
                        require_true(fused_rings[static_cast<size_t>(i)].length() ==
                                         stock_rings[static_cast<size_t>(i)].length(),
                                     lane + " ring length");
                    }
                    for (size_t m = 0; m < marks.size(); ++m) {
                        fused_rings[m * 2].restore_cow(marks[m]);
                        require_true(host_bytes(fused_rings[m * 2].ring_array()) == before[m],
                                     label + " COW restore");
                    }
                }
            }
        }
    }

    // A head dimension outside the one-simdgroup RMSNorm normalizes first and keeps the same bytes.
    {
        const int dim = 64;
        const int stride = dim + dim / 32;
        const Array weight = synth_array({dim}, mx::float32, 7700u, 1.0f);
        const Array raw = synth_array({4, dim}, mx::bfloat16, 7701u, 1.0f);
        PagedSwaRing a(64, 32, stride), b(64, 32, stride);
        mx::eval(a.ring_array(), b.ring_array(), raw);
        const SwaKvNorm kv_norm{weight, 1e-6f};
        auto want = swa_write_cohort_gpu(rms_norm(raw, weight, 1e-6f), inv_freqs, {3, 9, 17, 40}, {1, 1, 1, 1},
                                         {&a, &a, &a, &a}, 16, 32);
        auto got = swa_write_cohort_gpu(raw, inv_freqs, {3, 9, 17, 40}, {1, 1, 1, 1}, {&b, &b, &b, &b}, 16, 32,
                                        &kv_norm);
        require_same_bytes(got.back(), want.back(), "unfused head dimension ring");
    }
    std::printf("[swa kv_norm] fused RMSNorm + RoPE + FP8 ring write 0-ULP across ragged, chunked, COW, "
                "weight layouts and transposed rows\n");
}

void test_q_tail_rope() {
    const Config cfg = Config::production_40();
    const rope::LayerInvFreqs freqs(cfg);
    const Array& inv = freqs.regular;
    const Array one(1.0f, mx::bfloat16);
    for (const int rows : {1, 4, 8, 33}) {
        std::vector<int32_t> pos(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) pos[static_cast<size_t>(r)] = r * 997 + 3 + (r % 3) * 131072;
        const Array positions(pos.data(), {rows}, mx::int32);
        const Array base = synth_array({rows, cfg.num_heads, cfg.head_dim}, mx::bfloat16,
                                       7800u + static_cast<uint32_t>(rows), 3.0f);
        mx::eval(base, positions);
        const Array want = rope::apply_partial_traditional_gpu(base, inv, positions, cfg.rope_head_dim, false);
        mx::eval(want);
        const std::string label = "rows=" + std::to_string(rows);

        // A held input keeps its bytes, so the kernel copies the NOPE channels first.
        const Array held = mx::multiply(base, one);
        mx::eval(held);
        const Array copied = rope::apply_q_tail_rope_gpu(held, cfg.num_heads, inv, positions, cfg.rope_head_dim);
        require_same_bytes(copied, want, label + " copied");
        require_same_bytes(held, base, label + " held input mutated");
        require_true(copied.buffer().raw_ptr() != held.buffer().raw_ptr(), label + " held input was donated");

        // A flat projection that nothing else holds is rotated in its own buffer.
        const void* flat_ptr = nullptr;
        const Array donated = [&] {
            Array q = mx::multiply(mx::reshape(base, {rows, -1}), one);
            mx::eval(q);
            mx::synchronize();
            flat_ptr = q.buffer().raw_ptr();
            return rope::apply_q_tail_rope_gpu(q, cfg.num_heads, inv, positions, cfg.rope_head_dim);
        }();
        mx::eval(donated);
        require_true(donated.buffer().raw_ptr() == flat_ptr, label + " donatable projection was copied");
        require_same_bytes(donated, want, label + " donated");
        // The 3D output gets its own layout flags, so column-major operands broadcast against it correctly.
        require_true(donated.flags().row_contiguous, label + " donated output row layout");
        require_true(donated.flags().col_contiguous == (donated.size() <= 1), label + " donated output column flag");
        const Array col_major = mx::transpose(
            mx::contiguous(mx::transpose(synth_array({rows, cfg.num_heads, cfg.head_dim}, mx::bfloat16, 7850u, 1.0f),
                                         {2, 1, 0})),
            {2, 1, 0});
        mx::eval(col_major);
        require_true(col_major.flags().col_contiguous, label + " column-major operand");
        require_same_bytes(mx::add(donated, col_major), mx::add(want, col_major), label + " donated plus column-major");
        require_same_bytes(mx::transpose(donated, {1, 0, 2}), mx::transpose(want, {1, 0, 2}), label + " donated per head");

        // A lazy projection, flat or viewed per head, keeps the same bytes.
        require_same_bytes(rope::apply_q_tail_rope_gpu(mx::multiply(mx::reshape(base, {rows, -1}), one),
                                                       cfg.num_heads, inv, positions, cfg.rope_head_dim),
                           want, label + " lazy");
        require_same_bytes(rope::apply_q_tail_rope_gpu(
                               mx::reshape(mx::multiply(mx::reshape(base, {rows, -1}), one),
                                           {rows, cfg.num_heads, cfg.head_dim}),
                               cfg.num_heads, inv, positions, cfg.rope_head_dim),
                           want, label + " lazy view");

        // A strided view with a nonzero offset is read through its strides.
        const Array wide = synth_array({rows + 2, cfg.num_heads, 2 * cfg.head_dim}, mx::bfloat16,
                                       7900u + static_cast<uint32_t>(rows), 3.0f);
        const Array sliced = mx::slice(wide, {1, 0, 0}, {rows + 1, cfg.num_heads, cfg.head_dim});
        mx::eval(sliced);
        require_true(!sliced.flags().row_contiguous && sliced.offset() > 0 &&
                         sliced.strides()[1] == 2 * static_cast<int64_t>(cfg.head_dim),
                     label + " strided query layout");
        const Array sliced_want =
            rope::apply_partial_traditional_gpu(mx::contiguous(sliced), inv, positions, cfg.rope_head_dim, false);
        require_same_bytes(rope::apply_q_tail_rope_gpu(sliced, cfg.num_heads, inv, positions, cfg.rope_head_dim),
                           sliced_want, label + " strided with offset");
        const Array transposed_in = mx::transpose(mx::contiguous(mx::transpose(base, {1, 0, 2})), {1, 0, 2});
        require_same_bytes(rope::apply_q_tail_rope_gpu(transposed_in, cfg.num_heads, inv, positions,
                                                       cfg.rope_head_dim),
                           want, label + " transposed");
    }

    // Prefill chunk lengths (aligned, unaligned and full 4096) with qNaN pool poisoning.
    for (const int rows : {1024, 1027, 4096}) {
        std::vector<int32_t> pos(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) pos[static_cast<size_t>(r)] = 65536 + r;
        const Array positions(pos.data(), {rows}, mx::int32);
        const Array base = synth_array({rows, cfg.num_heads, cfg.head_dim}, mx::bfloat16,
                                       8000u + static_cast<uint32_t>(rows), 3.0f);
        mx::eval(base, positions);
        const Array want = rope::apply_partial_traditional_gpu(base, inv, positions, cfg.rope_head_dim, false);
        mx::eval(want);
        const std::string label = "prefill rows=" + std::to_string(rows);

        // Poison the Metal buffer pool with BF16 qNaN (0x7FC0) before donating a flat projection.
        {
            const Array nan_pool = mx::view(
                mx::full({rows * cfg.num_heads * cfg.head_dim}, uint16_t(0x7FC0u), mx::uint16),
                mx::bfloat16);
            mx::eval(nan_pool);
            mx::synchronize();
        }
        const void* flat_ptr = nullptr;
        const Array donated = [&] {
            Array q = mx::multiply(mx::reshape(base, {rows, -1}), one);
            mx::eval(q);
            mx::synchronize();
            flat_ptr = q.buffer().raw_ptr();
            return rope::apply_q_tail_rope_gpu(q, cfg.num_heads, inv, positions, cfg.rope_head_dim);
        }();
        mx::eval(donated);
        require_true(donated.buffer().raw_ptr() == flat_ptr, label + " donatable projection was copied");
        const Array any_nan = mx::any(mx::isnan(mx::astype(donated, mx::float32)));
        mx::eval(any_nan);
        require_true(!any_nan.item<bool>(), label + " leaked NaN from poisoned pool");
        require_same_bytes(donated, want, label + " donated");

        if (rows == 1027) {
            const Array held_in = mx::multiply(mx::reshape(base, {rows, -1}), one);
            mx::eval(held_in);
            mx::synchronize();
            {
                const Array nan_pool = mx::view(
                    mx::full({rows * cfg.num_heads * cfg.head_dim}, uint16_t(0x7FC0u), mx::uint16),
                    mx::bfloat16);
                mx::eval(nan_pool);
                mx::synchronize();
            }
            const Array copied = rope::apply_q_tail_rope_gpu(held_in, cfg.num_heads, inv, positions, cfg.rope_head_dim);
            mx::eval(copied);
            require_true(copied.buffer().raw_ptr() != held_in.buffer().raw_ptr(),
                         label + " held input aliased output");
            const Array copy_nan = mx::any(mx::isnan(mx::astype(copied, mx::float32)));
            mx::eval(copy_nan);
            require_true(!copy_nan.item<bool>(), label + " copy kernel leaked NaN from poisoned pool");
            require_same_bytes(copied, want, label + " held copy");
        }
    }
    std::printf("[q tail rope] donated, held, lazy, offset, strided and prefill (1024/1027/4096 + qNaN) queries 0-ULP\n");
}

void test_fused_owner_kernels() {
    const Config cfg = Config::production_40();
    const int dim = cfg.head_dim;
    const Array weight = synth_array({dim}, mx::bfloat16, 7900u, 1.3f);
    for (const int rows : {1, 5, 17}) {
        const int src_rows = rows * 2 + 3;
        Array kv = synth_array({src_rows, dim}, mx::float32, 7901u + static_cast<uint32_t>(rows), 1.0f);
        Array sc = synth_array({src_rows, dim}, mx::float32, 7951u + static_cast<uint32_t>(rows), 6.0f);
        // Adversarial rows: signed zeros, equal scores and a dominant score.
        auto adversarial = [&](Array& arr, uint32_t salt, bool scores) {
            mx::eval(arr);
            std::vector<float> host(arr.data<float>(), arr.data<float>() + arr.size());
            for (int c = 0; c < dim; ++c) {
                host[static_cast<size_t>(c)] = scores ? 0.25f : -0.0f;
                host[static_cast<size_t>(dim + c)] = scores ? 0.25f : ((c + salt) % 3 == 0 ? -0.0f : 0.5f);
                host[static_cast<size_t>(2 * dim + c)] = scores ? (c % 2 ? 80.0f : -80.0f) : 1e-30f;
            }
            arr = Array(host.data(), arr.shape(), mx::float32);
        };
        adversarial(kv, 1u, false);
        adversarial(sc, 2u, true);
        std::vector<int32_t> pair_rows;
        for (int r = 0; r < rows; ++r) {
            pair_rows.push_back((r * 7) % src_rows);
            pair_rows.push_back((r * 7 + 1 + r % 3) % src_rows);
        }
        pair_rows[0] = 0;
        pair_rows[1] = 1;
        const Array pairs(pair_rows.data(), {rows, 2}, mx::int32);
        const std::string label = "pool rows=" + std::to_string(rows);
        const Array pooled = ratio2_pool_norm_gpu(kv, sc, pairs, weight, cfg.norm_eps);
        require_same_bytes(pooled, ratio2_pool_norm_stock(kv, sc, pairs, weight, cfg.norm_eps), label);

        const Array idx_raw = synth_array({rows, cfg.index_head_dim}, mx::bfloat16, 7990u + static_cast<uint32_t>(rows), 2.0f);
        std::vector<int32_t> pos(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) pos[static_cast<size_t>(r)] = r * 2 + (r % 4) * 65536;
        const Array positions(pos.data(), {rows}, mx::int32);
        const rope::LayerInvFreqs freqs(cfg);
        const Array k_norm = synth_array({cfg.index_head_dim}, mx::float32, 7999u, 1.0f);
        const auto fused = owner_rope_pack_fp4_gpu(pooled, idx_raw, k_norm, cfg.norm_eps, freqs.compressed, positions,
                                                   cfg.rope_head_dim, cfg.global_kv_group_size, cfg.index_k_group_size);
        const auto idx_k = rope::apply_partial_traditional_gpu(rms_norm(idx_raw, k_norm, cfg.norm_eps),
                                                               freqs.compressed, positions, cfg.rope_head_dim, false);
        const auto main_kv = rope::apply_partial_traditional_gpu(pooled, freqs.compressed, positions,
                                                                 cfg.rope_head_dim, false);
        require_same_bytes(fused.main, quant::pack_fp4_e4m3_gpu(main_kv, cfg.global_kv_group_size), label + " main pack");
        require_same_bytes(fused.index, quant::pack_fp4_ue8m0_gpu(idx_k, cfg.index_k_group_size), label + " index pack");
    }

    // Row-isolated special values: qNaN, +Inf, -Inf, subnormal and -0.0f live on distinct rows
    // so a NaN row reduction never masks bugs on finite special-value rows.
    {
        constexpr int kRows = 6;
        std::vector<float> kv_h(static_cast<size_t>(kRows * 2) * static_cast<size_t>(dim), 0.25f);
        std::vector<float> sc_h(static_cast<size_t>(kRows * 2) * static_cast<size_t>(dim), 0.125f);
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        const float ninf = -std::numeric_limits<float>::infinity();
        const auto fill_pair = [&](int pair_idx, float k0, float k1, float s0, float s1) {
            for (int c = 0; c < dim; ++c) {
                kv_h[static_cast<size_t>(pair_idx * 2) * dim + c] = k0;
                kv_h[static_cast<size_t>(pair_idx * 2 + 1) * dim + c] = k1;
                sc_h[static_cast<size_t>(pair_idx * 2) * dim + c] = s0;
                sc_h[static_cast<size_t>(pair_idx * 2 + 1) * dim + c] = s1;
            }
        };
        fill_pair(0, -0.0f, -0.0f, 0.0f, 0.0f);
        // Same-sign subnormals avoid equal-weight cancellation to 0.0f.
        fill_pair(1, 1e-39f, 1e-39f, -0.0f, 0.0f);
        fill_pair(2, pinf, 1.0f, 1.0f, -1.0f);
        fill_pair(3, ninf, 0.5f, -2.0f, 2.0f);
        fill_pair(4, qnan, 0.25f, 0.5f, 0.5f);
        fill_pair(5, 0.5f, -0.5f, qnan, 1.0f);
        const Array kv_sp(kv_h.data(), {kRows * 2, dim}, mx::float32);
        const Array sc_sp(sc_h.data(), {kRows * 2, dim}, mx::float32);
        std::vector<int32_t> p_idx(static_cast<size_t>(kRows) * 2u);
        for (int r = 0; r < kRows; ++r) {
            p_idx[static_cast<size_t>(r) * 2u] = r * 2;
            p_idx[static_cast<size_t>(r) * 2u + 1u] = r * 2 + 1;
        }
        const Array pairs_sp(p_idx.data(), {kRows, 2}, mx::int32);
        const Array pooled_sp = ratio2_pool_norm_gpu(kv_sp, sc_sp, pairs_sp, weight, cfg.norm_eps);
        require_same_bytes(pooled_sp, ratio2_pool_norm_stock(kv_sp, sc_sp, pairs_sp, weight, cfg.norm_eps),
                           "special values ratio2_pool_norm");

        // Separate row-isolated BF16 latent and idx inputs so main (E4M3) and index (UE8M0) both
        // exercise -0.0, subnormal, +Inf, -Inf, qNaN and finite values without cross-row taint.
        std::vector<float> lat_h(static_cast<size_t>(kRows) * static_cast<size_t>(dim), 0.5f);
        for (int c = 0; c < dim; ++c) {
            lat_h[0 * dim + c] = -0.0f;
            lat_h[1 * dim + c] = 1e-39f;
            lat_h[2 * dim + c] = pinf;
            lat_h[3 * dim + c] = ninf;
            lat_h[4 * dim + c] = qnan;
            lat_h[5 * dim + c] = (c % 2 == 0) ? 3.5f : -3.5f;
        }
        const Array lat_sp = mx::astype(Array(lat_h.data(), {kRows, dim}, mx::float32), mx::bfloat16);
        std::vector<float> idx_h(static_cast<size_t>(kRows) * static_cast<size_t>(cfg.index_head_dim), 0.5f);
        for (int c = 0; c < cfg.index_head_dim; ++c) {
            idx_h[0 * cfg.index_head_dim + c] = -0.0f;
            idx_h[1 * cfg.index_head_dim + c] = 1e-39f;
            idx_h[2 * cfg.index_head_dim + c] = pinf;
            idx_h[3 * cfg.index_head_dim + c] = ninf;
            idx_h[4 * cfg.index_head_dim + c] = qnan;
            idx_h[5 * cfg.index_head_dim + c] = (c % 2 == 0) ? 3.5f : -3.5f;
        }
        const Array idx_sp = mx::astype(Array(idx_h.data(), {kRows, cfg.index_head_dim}, mx::float32), mx::bfloat16);
        const Array pos_sp(std::array<int32_t, kRows>{0, 2, 1024, 65536, 131072, 262144}.data(), {kRows}, mx::int32);
        const rope::LayerInvFreqs freqs(cfg);
        const Array k_norm = synth_array({cfg.index_head_dim}, mx::float32, 7998u, 1.0f);
        const auto fused_sp = owner_rope_pack_fp4(cfg, lat_sp, idx_sp, k_norm, freqs.compressed, pos_sp);
        const auto idx_k_sp = rope::apply_partial_traditional_gpu(rms_norm(idx_sp, k_norm, cfg.norm_eps),
                                                                  freqs.compressed, pos_sp, cfg.rope_head_dim, false);
        const auto main_kv_sp = rope::apply_partial_traditional_gpu(lat_sp, freqs.compressed, pos_sp,
                                                                    cfg.rope_head_dim, false);
        require_same_bytes(fused_sp.main, quant::pack_fp4_e4m3_gpu(main_kv_sp, cfg.global_kv_group_size),
                           "special values owner_rope_pack main");
        require_same_bytes(fused_sp.index, quant::pack_fp4_ue8m0_gpu(idx_k_sp, cfg.index_k_group_size),
                           "special values owner_rope_pack index");
    }

    // Negative / fallback checks: unsupported dtype, ineligible head_dim, and CPU device must
    // bypass the fused GPU kernels without incrementing dispatch counters and match stock bytes.
    {
        const uint64_t r0 = owner_fused_stats().ratio2_pool_norm_calls.load();
        const uint64_t p0 = owner_fused_stats().owner_rope_pack_calls.load();
        const Array kv_bf16 = synth_array({4, dim}, mx::bfloat16, 7910u, 1.0f);
        const Array sc_f32 = synth_array({4, dim}, mx::float32, 7911u, 1.0f);
        const Array pairs(std::array<int32_t, 4>{0, 1, 2, 3}.data(), {2, 2}, mx::int32);
        require_true(!ratio2_pool_norm_fusable(kv_bf16, sc_f32, pairs, weight),
                     "bf16 kv must not be fusable for ratio2_pool_norm");

        // Wrong dtype for owner_rope_pack_fp4 falls back to stock chain with 0-ULP bytes.
        const Array lat_f32 = synth_array({2, dim}, mx::float32, 7915u, 1.0f);
        const Array idx_f32 = synth_array({2, cfg.index_head_dim}, mx::float32, 7916u, 1.0f);
        const Array k_norm = synth_array({cfg.index_head_dim}, mx::float32, 7917u, 1.0f);
        const Array pos(std::array<int32_t, 2>{0, 2}.data(), {2}, mx::int32);
        const rope::LayerInvFreqs freqs(cfg);
        const auto fb = owner_rope_pack_fp4(cfg, lat_f32, idx_f32, k_norm, freqs.compressed, pos);
        const auto want_idx = quant::pack_fp4_ue8m0_gpu(
            rope::apply_partial_traditional_gpu(rms_norm(idx_f32, k_norm, cfg.norm_eps), freqs.compressed, pos,
                                                cfg.rope_head_dim, false),
            cfg.index_k_group_size);
        const auto want_main = quant::pack_fp4_e4m3_gpu(
            rope::apply_partial_traditional_gpu(lat_f32, freqs.compressed, pos, cfg.rope_head_dim, false),
            cfg.global_kv_group_size);
        require_same_bytes(fb.main, want_main, "float32 fallback owner_rope_pack main");
        require_same_bytes(fb.index, want_idx, "float32 fallback owner_rope_pack index");
        require_true(owner_fused_stats().owner_rope_pack_calls.load() == p0,
                     "float32 fallback must not increment owner_rope_pack_calls");

        // Ineligible head_dim=64 through real append_owner_projection and append_owner_projection_cohort.
        {
            Config cfg64 = Config::mini_4();
            cfg64.head_dim = 64;
            cfg64.index_head_dim = 64;
            cfg64.rope_head_dim = 32;
            cfg64.hidden_size = 64;
            Weights w64;
            uint32_t s64 = 7920u;
            for (const int layer : {1, 2}) {
                const std::string ap = "language_model.layers." + std::to_string(layer) + ".attn";
                const bool r2 = cfg64.compress_ratio(layer) == 2;
                insert_tensor(w64, ap + ".compressor.wkv.weight",
                              synth_array({64, 64}, r2 ? mx::float32 : mx::bfloat16, s64 += 7u, 0.1f));
                if (r2) insert_tensor(w64, ap + ".compressor.wgate.weight", synth_array({64, 64}, mx::float32, s64 += 7u, 0.1f));
                insert_tensor(w64, ap + ".compressor.norm.weight", synth_array({64}, mx::bfloat16, s64 += 7u, 1.0f));
                insert_tensor(w64, ap + ".indexer.wk.weight", synth_array({64, 64}, mx::bfloat16, s64 += 7u, 0.1f));
                insert_tensor(w64, ap + ".indexer.k_norm.weight", synth_array({64}, mx::float32, s64 += 7u, 1.0f));
            }
            const rope::LayerInvFreqs f64(cfg64);
            const Array x64 = synth_array({8, 64}, mx::bfloat16, 7960u, 0.35f);
            mx::eval(x64);
            Session s_st(cfg64), s_fu(cfg64), c_st0(cfg64), c_st1(cfg64), c_fu0(cfg64), c_fu1(cfg64);
            const std::vector<Session*> p_st{&c_st0, &c_st1}, p_fu{&c_fu0, &c_fu1};
            for (const int layer : {1, 2}) {
                const std::string ap = "language_model.layers." + std::to_string(layer) + ".attn";
                const auto& inv = f64.for_ratio(cfg64.compress_ratio(layer));
                append_owner_projection_cohort(x64, {0, 0}, {4, 4}, layer, p_st, w64, ap, false, inv, nullptr, false);
                append_owner_projection_cohort(x64, {0, 0}, {4, 4}, layer, p_fu, w64, ap, false, inv, nullptr, true);
                if (cfg64.compress_ratio(layer) == 2) {
                    auto [kv, sc] = compressor_projections(x64, w64, ap + ".compressor", false);
                    append_owner_projection(kv, &sc, 0, layer, s_st, w64, ap, false, inv, nullptr, false);
                    append_owner_projection(kv, &sc, 0, layer, s_fu, w64, ap, false, inv, nullptr, true);
                } else {
                    auto kv = decode_linear(w64, x64, ap + ".compressor.wkv", false);
                    append_owner_projection(kv, nullptr, 0, layer, s_st, w64, ap, false, inv, nullptr, false);
                    append_owner_projection(kv, nullptr, 0, layer, s_fu, w64, ap, false, inv, nullptr, true);
                }
            }
            for (const int layer : {1, 2}) {
                const int oidx = cfg64.kv_source_index(layer);
                require_same_bytes(mx::slice(c_fu0.global_pools[oidx].page_ptr(0)->main_bytes, {0, 0},
                                             {c_fu0.global_pools[oidx].length(), c_fu0.global_pools[oidx].main_stride()}),
                                   mx::slice(c_st0.global_pools[oidx].page_ptr(0)->main_bytes, {0, 0},
                                             {c_st0.global_pools[oidx].length(), c_st0.global_pools[oidx].main_stride()}),
                                   "dim=64 cohort fallback main");
                require_same_bytes(mx::slice(s_fu.global_pools[oidx].page_ptr(0)->index_bytes, {0, 0},
                                             {s_fu.global_pools[oidx].length(), s_fu.global_pools[oidx].index_stride()}),
                                   mx::slice(s_st.global_pools[oidx].page_ptr(0)->index_bytes, {0, 0},
                                             {s_st.global_pools[oidx].length(), s_st.global_pools[oidx].index_stride()}),
                                   "dim=64 single fallback index");
            }
        }

        // CPU default device must bypass GPU fused kernels and match stock outputs on CPU.
        mx::set_default_device(mx::Device::cpu);
        const bool cpu_r2 = ratio2_pool_norm_fusable(sc_f32, sc_f32, pairs, weight);
        const bool cpu_rp = owner_rope_pack_fusable(dim, cfg.index_head_dim, cfg.rope_head_dim,
                                                    cfg.global_kv_group_size, cfg.index_k_group_size);
        const Array cpu_out = ratio2_pool_norm_stock(sc_f32, sc_f32, pairs, weight, cfg.norm_eps);
        mx::eval(cpu_out);
        mx::set_default_device(mx::Device::gpu);
        require_true(!cpu_r2 && !cpu_rp, "CPU default device must not be fusable");
        require_true(owner_fused_stats().ratio2_pool_norm_calls.load() == r0,
                     "negative checks must not increment ratio2_pool_norm_calls");
        require_true(owner_fused_stats().owner_rope_pack_calls.load() == p0,
                     "negative checks must not increment owner_rope_pack_calls");
    }
    std::printf("[owner kernels] ratio-2 pool RMSNorm and RoPE FP4 packing 0-ULP with adversarial, special-value and negative cases\n");
}

Config owner_config() {
    Config cfg = Config::mini_4();
    cfg.hidden_size = 512;
    cfg.head_dim = 512;
    cfg.rope_head_dim = 64;
    cfg.index_head_dim = 128;
    cfg.global_page_rows = 4;
    cfg.max_position_embeddings = 1 << 20;
    return cfg;
}

Weights owner_weights(const Config& cfg, bool mxfp8) {
    Weights weights;
    uint32_t seed = 8101u;
    const auto add = [&](const std::string& key, const mx::Shape& shape, mx::Dtype dtype, float scale) {
        insert_tensor(weights, key, synth_array(shape, dtype, seed += 97u, scale));
    };
    const auto add_linear = [&](const std::string& key, const mx::Shape& shape, mx::Dtype dtype) {
        if (!mxfp8) {
            add(key + ".weight", shape, dtype, 0.08f);
            return;
        }
        auto packed = mx::quantize(synth_array(shape, mx::bfloat16, seed += 97u, 0.08f), 32, 8, "mxfp8");
        mx::eval(packed);
        weights.tensors.insert_or_assign(key + ".weight", std::move(packed[0]));
        weights.tensors.insert_or_assign(key + ".scales", std::move(packed[1]));
        weights.overrides.insert_or_assign(key, vf::Quant{32, 8});
        weights.modes.insert_or_assign(key, vf::QuantMode::mxfp8);
    };
    for (const int layer : {1, 2}) {
        const std::string ap = "language_model.layers." + std::to_string(layer) + ".attn";
        const bool ratio2 = cfg.compress_ratio(layer) == 2;
        add_linear(ap + ".compressor.wkv", {cfg.head_dim, cfg.hidden_size}, ratio2 ? mx::float32 : mx::bfloat16);
        if (ratio2) add_linear(ap + ".compressor.wgate", {cfg.head_dim, cfg.hidden_size}, mx::float32);
        add(ap + ".compressor.norm.weight", {cfg.head_dim}, mx::bfloat16, 1.0f);
        add_linear(ap + ".indexer.wk", {cfg.index_head_dim, cfg.head_dim}, mx::bfloat16);
        add(ap + ".indexer.k_norm.weight", {cfg.index_head_dim}, mx::float32, 1.0f);
    }
    return weights;
}

struct OwnerLanes {
    std::vector<Session> sessions;
    std::vector<Session*> ptrs;
};

// Lanes whose pools hold every compressed row before their start, with a pending ratio-2 row at
// odd starts and an open step that records the ratio-2 tape.
OwnerLanes make_owner_lanes(const Config& cfg, const std::vector<int>& starts) {
    OwnerLanes lanes;
    lanes.sessions.reserve(starts.size());
    for (size_t i = 0; i < starts.size(); ++i) {
        lanes.sessions.emplace_back(cfg);
        auto& s = lanes.sessions.back();
        for (const int layer : {1, 2}) {
            const int oidx = cfg.kv_source_index(layer);
            const int pre_rows = starts[i] / cfg.compress_ratio(layer);
            auto pre_main = synth_array({pre_rows, s.global_pools[oidx].main_stride()}, mx::uint8,
                                        8300u + static_cast<uint32_t>(i * 11 + oidx), 100.0f);
            auto pre_idx = synth_array({pre_rows, s.global_pools[oidx].index_stride()}, mx::uint8,
                                       8400u + static_cast<uint32_t>(i * 11 + oidx), 100.0f);
            mx::eval(pre_main, pre_idx);
            s.global_pools[oidx].append_gpu(pre_main, pre_idx);
            if (cfg.compress_ratio(layer) == 2 && (starts[i] % 2) != 0) {
                auto pkv = synth_array({1, cfg.head_dim}, mx::float32, 8500u + static_cast<uint32_t>(i), 0.5f);
                auto psc = synth_array({1, cfg.head_dim}, mx::float32, 8600u + static_cast<uint32_t>(i), 2.0f);
                mx::eval(pkv, psc);
                s.ratio2_pending[oidx] = {true, starts[i] - 1, pkv, psc};
            }
        }
        s.cursor = starts[i];
        s.save_step_mark();
        lanes.ptrs.push_back(&s);
    }
    return lanes;
}

void require_same_owner_state(const Config& cfg, const Session& got, const Session& want, const std::string& label,
                              bool with_tape) {
    for (const int layer : {1, 2}) {
        const int oidx = cfg.kv_source_index(layer);
        const auto& gp = got.global_pools[oidx];
        const auto& wp = want.global_pools[oidx];
        require_true(gp.length() == wp.length(), label + " pool length");
        if (gp.length() > 0) {
            require_same_bytes(mx::slice(gp.page_ptr(0)->main_bytes, {0, 0}, {gp.length(), gp.main_stride()}),
                               mx::slice(wp.page_ptr(0)->main_bytes, {0, 0}, {wp.length(), wp.main_stride()}),
                               label + " main bytes");
            require_same_bytes(mx::slice(gp.page_ptr(0)->index_bytes, {0, 0}, {gp.length(), gp.index_stride()}),
                               mx::slice(wp.page_ptr(0)->index_bytes, {0, 0}, {wp.length(), wp.index_stride()}),
                               label + " index bytes");
        }
        if (cfg.compress_ratio(layer) != 2) continue;
        const auto& gpend = got.ratio2_pending[oidx];
        const auto& wpend = want.ratio2_pending[oidx];
        require_true(gpend.has_pending == wpend.has_pending && gpend.pending_pos == wpend.pending_pos,
                     label + " pending position");
        if (gpend.has_pending) {
            require_same_bytes(*gpend.kv_f32, *wpend.kv_f32, label + " pending kv");
            require_same_bytes(*gpend.score_f32, *wpend.score_f32, label + " pending score");
        }
        if (!with_tape) continue;
        const auto& gtape = got.active_step->ratio2_tape[oidx];
        const auto& wtape = want.active_step->ratio2_tape[oidx];
        require_true(gtape.size() == wtape.size(), label + " tape size");
        for (size_t t = 0; t < gtape.size(); ++t) {
            require_true(gtape[t].pos == wtape[t].pos, label + " tape position");
            require_same_bytes(gtape[t].kv_f32, wtape[t].kv_f32, label + " tape kv");
            require_same_bytes(gtape[t].score_f32, wtape[t].score_f32, label + " tape score");
        }
    }
}

void test_ragged_owner_append() {
    const Config cfg = owner_config();
    const rope::LayerInvFreqs freqs(cfg);
    struct Case {
        const char* name;
        std::vector<int> starts;
        std::vector<int> lengths;
    };
    const std::array cases{
        Case{"ragged 3,2,1,2 mixed parity", {6, 9, 12, 15}, {3, 2, 1, 2}},
        Case{"ragged 3,2,1,2 all odd", {7, 9, 11, 13}, {3, 2, 1, 2}},
        Case{"ragged 3,2,1,2 all even", {6, 8, 10, 12}, {3, 2, 1, 2}},
        Case{"ragged 2,2,1,1", {33, 8, 5, 10}, {2, 2, 1, 1}},
        Case{"single lane of 5", {7}, {5}},
        Case{"singles W=6", {6, 7, 8, 9, 10, 11}, {1, 1, 1, 1, 1, 1}},
        Case{"long lanes 9,4", {5, 20}, {9, 4}},
    };
    for (const bool mxfp8 : {false, true}) {
        const Weights weights = owner_weights(cfg, mxfp8);
        for (const auto& tc : cases) {
            const int rows = std::accumulate(tc.lengths.begin(), tc.lengths.end(), 0);
            const std::string label = std::string(tc.name) + (mxfp8 ? " mxfp8" : " dense");
            const Array x = synth_array({rows, cfg.hidden_size}, mx::bfloat16, 8700u + static_cast<uint32_t>(rows), 0.35f);
            mx::eval(x);
            auto per_lane = make_owner_lanes(cfg, tc.starts);
            auto batched = make_owner_lanes(cfg, tc.starts);
            auto alone = make_owner_lanes(cfg, tc.starts);
            for (const int layer : {1, 2}) {
                const std::string ap = "language_model.layers." + std::to_string(layer) + ".attn";
                const auto& inv = freqs.for_ratio(cfg.compress_ratio(layer));
                append_owner_projection_cohort(x, tc.starts, tc.lengths, layer, per_lane.ptrs, weights, ap, true, inv,
                                               nullptr, false);
                append_owner_projection_cohort(x, tc.starts, tc.lengths, layer, batched.ptrs, weights, ap, true, inv,
                                               nullptr, true);
                int offset = 0;
                for (size_t i = 0; i < tc.starts.size(); ++i) {
                    const int len = tc.lengths[i];
                    append_owner_projection_cohort(mx::slice(x, {offset, 0}, {offset + len, cfg.hidden_size}),
                                                   {tc.starts[i]}, {len}, layer, {alone.ptrs[i]}, weights, ap, true,
                                                   inv, nullptr, true);
                    offset += len;
                }
            }
            std::unordered_set<const void*> pending_buffers;
            for (size_t i = 0; i < tc.starts.size(); ++i) {
                const std::string lane = label + " lane=" + std::to_string(i);
                require_same_owner_state(cfg, batched.sessions[i], per_lane.sessions[i], lane + " vs per-lane", true);
                require_same_owner_state(cfg, batched.sessions[i], alone.sessions[i], lane + " vs W=1", true);
                const auto& pend = batched.sessions[i].ratio2_pending[cfg.kv_source_index(1)];
                if (pend.has_pending) {
                    require_true(pend.kv_f32->buffer_size() <= 2 * pend.kv_f32->nbytes(),
                                 lane + " pending row retains the cohort projection");
                    require_true(pending_buffers.insert(pend.kv_f32->buffer().raw_ptr()).second,
                                 lane + " pending rows share a buffer");
                }
            }

        }
    }
    std::printf("[owner append] ragged cohort pools, pending rows and step tape 0-ULP vs per-lane and W=1\n");
}

enum class PrefillWeightKind { trellis_t3, affine_q4, affine_q8, mxfp8, dense };

const char* prefill_kind_name(PrefillWeightKind kind) {
    switch (kind) {
        case PrefillWeightKind::trellis_t3: return "trellis_t3";
        case PrefillWeightKind::affine_q4: return "affine_q4";
        case PrefillWeightKind::affine_q8: return "affine_q8";
        case PrefillWeightKind::mxfp8: return "mxfp8";
        case PrefillWeightKind::dense: return "dense";
    }
    return "unknown";
}

Weights make_prefill_owner_weights(const Config& cfg, PrefillWeightKind kind) {
    Weights weights;
    uint32_t seed = 9301u + static_cast<uint32_t>(kind) * 500u;
    uint32_t tr_rng = 7151u + static_cast<uint32_t>(kind) * 333u;
    const auto add_trellis = [&](const std::string& key, int n, int k) {
        const auto rng = [&] {
            tr_rng ^= tr_rng << 13;
            tr_rng ^= tr_rng >> 17;
            tr_rng ^= tr_rng << 5;
            return tr_rng;
        };
        const int width = static_cast<int>(vf::TrellisCode::T3);
        std::vector<uint32_t> words(static_cast<size_t>(n / 16) * static_cast<size_t>(k / 16) * width);
        for (auto& w : words) w = rng();
        std::vector<float> rscale(static_cast<size_t>(n));
        for (auto& s : rscale) s = 0.015f + 0.005f * static_cast<float>(rng() % 7);
        std::vector<uint32_t> isign(static_cast<size_t>(k / 32));
        for (auto& s : isign) s = rng();
        std::vector<uint32_t> osign(static_cast<size_t>(n / 32));
        for (auto& s : osign) s = rng();
        insert_tensor(weights, key + ".tq_words", Array(words.data(), {n, (k * width) / 256}, mx::uint32));
        insert_tensor(weights, key + ".tq_rscale", Array(rscale.data(), {n}, mx::float32));
        insert_tensor(weights, key + ".tq_isign", Array(isign.data(), {k / 128, 4}, mx::uint32));
        insert_tensor(weights, key + ".tq_osign", Array(osign.data(), {n / 128, 4}, mx::uint32));
        const std::array<const char*, 1> keys{key.c_str()};
        const std::array<uint32_t, 1> widths{static_cast<uint32_t>(width)};
        weights.register_trellis_codes(keys, widths);
    };
    const auto add_linear = [&](const std::string& key, int out_d, int in_d, mx::Dtype dense_dt) {
        if (kind == PrefillWeightKind::dense) {
            insert_tensor(weights, key + ".weight", synth_array({out_d, in_d}, dense_dt, seed += 97u, 0.08f));
        } else if (kind == PrefillWeightKind::affine_q4 || kind == PrefillWeightKind::affine_q8) {
            const int bits = kind == PrefillWeightKind::affine_q4 ? 4 : 8;
            auto packed = mx::quantize(synth_array({out_d, in_d}, mx::bfloat16, seed += 97u, 0.08f), 64, bits, "affine");
            mx::eval(packed);
            weights.tensors.insert_or_assign(key + ".weight", std::move(packed[0]));
            weights.tensors.insert_or_assign(key + ".scales", std::move(packed[1]));
            weights.tensors.insert_or_assign(key + ".biases", std::move(packed[2]));
            weights.overrides.insert_or_assign(key, vf::Quant{64, bits});
            weights.modes.insert_or_assign(key, vf::QuantMode::affine);
        } else if (kind == PrefillWeightKind::mxfp8) {
            auto packed = mx::quantize(synth_array({out_d, in_d}, mx::bfloat16, seed += 97u, 0.08f), 32, 8, "mxfp8");
            mx::eval(packed);
            weights.tensors.insert_or_assign(key + ".weight", std::move(packed[0]));
            weights.tensors.insert_or_assign(key + ".scales", std::move(packed[1]));
            weights.overrides.insert_or_assign(key, vf::Quant{32, 8});
            weights.modes.insert_or_assign(key, vf::QuantMode::mxfp8);
        } else {
            add_trellis(key, out_d, in_d);
        }
    };
    for (const int layer : {1, 2}) {
        const std::string ap = "language_model.layers." + std::to_string(layer) + ".attn";
        const bool ratio2 = cfg.compress_ratio(layer) == 2;
        add_linear(ap + ".compressor.wkv", cfg.head_dim, cfg.hidden_size, ratio2 ? mx::float32 : mx::bfloat16);
        if (ratio2) add_linear(ap + ".compressor.wgate", cfg.head_dim, cfg.hidden_size, mx::float32);
        insert_tensor(weights, ap + ".compressor.norm.weight",
                      synth_array({cfg.head_dim}, mx::bfloat16, seed += 97u, 1.0f));
        add_linear(ap + ".indexer.wk", cfg.index_head_dim, cfg.head_dim, mx::bfloat16);
        insert_tensor(weights, ap + ".indexer.k_norm.weight",
                      synth_array({cfg.index_head_dim}, mx::float32, seed += 97u, 1.0f));
    }
    if (kind == PrefillWeightKind::trellis_t3) weights.finalize_trellis();
    return weights;
}

void test_prefill_owner_append_cohort_and_single() {
    Config cfg = owner_config();
    cfg.global_page_rows = 4096;
    const rope::LayerInvFreqs freqs(cfg);

    struct PrefillCase {
        const char* name;
        std::vector<int> starts;
        std::vector<int> lengths;
        bool with_tape;
    };
    const std::array cases{
        PrefillCase{"aligned 128x4 (c=64)", {0, 0, 0, 0}, {128, 128, 128, 128}, false},
        PrefillCase{"aligned 1024x4 (c=512)", {0, 256, 512, 1024}, {1024, 1024, 1024, 1024}, false},
        PrefillCase{"last-lane unaligned >=64", {0, 0, 0, 0}, {256, 256, 256, 200}, false},
        PrefillCase{"preunpacked >=1024 unaligned last", {0, 0, 0, 0}, {1024, 1024, 1024, 200}, false},
        PrefillCase{"last-lane <64", {0, 0, 0, 0}, {256, 256, 256, 30}, false},
        PrefillCase{"ragged mixed parity", {0, 1, 3, 2}, {2050, 1999, 131, 512}, false},
        PrefillCase{"ragged with step tape", {0, 1, 3, 2}, {9, 6, 5, 4}, true},
        PrefillCase{"all completed == 0 (ratio2)", {0, 2, 4, 6}, {1, 1, 1, 1}, false},
        PrefillCase{"last_active != width - 1", {0, 0, 0, 2}, {128, 128, 128, 1}, false},
        PrefillCase{"width > 1 active_lanes == 1", {0, 2, 4, 6}, {10, 1, 1, 1}, false},
        PrefillCase{"single-lane 2051", {1}, {2051}, false},
    };

    const auto expected_layer_counts = [&](PrefillWeightKind kind, const PrefillCase& tc, int layer) {
        const int ratio = cfg.compress_ratio(layer);
        int active = 0;
        int last_active = -1;
        int total_completed = 0;
        std::vector<int> comp(tc.starts.size(), 0);
        for (size_t i = 0; i < tc.starts.size(); ++i) {
            const int c = ratio == 1 ? tc.lengths[i] : (tc.lengths[i] + (tc.starts[i] % 2)) / 2;
            comp[i] = c;
            total_completed += c;
            if (c > 0) {
                ++active;
                last_active = static_cast<int>(i);
            }
        }
        bool want_wk = false;
        if (total_completed > 0) {
            if (active <= 1) {
                want_wk = true;
            } else if (kind == PrefillWeightKind::trellis_t3) {
                want_wk = true;
                for (size_t i = 0; i < tc.starts.size(); ++i) {
                    if (comp[i] <= 0) continue;
                    if (comp[i] < 64 || (static_cast<int>(i) != last_active && (comp[i] % 64) != 0)) {
                        want_wk = false;
                        break;
                    }
                }
            }
        }
        return std::pair<int, bool>{total_completed, want_wk};
    };

    for (const PrefillWeightKind kind : {PrefillWeightKind::trellis_t3, PrefillWeightKind::affine_q4,
                                         PrefillWeightKind::affine_q8, PrefillWeightKind::mxfp8,
                                         PrefillWeightKind::dense}) {
        const Weights weights = make_prefill_owner_weights(cfg, kind);
        for (const auto& tc : cases) {
            const int total = std::accumulate(tc.lengths.begin(), tc.lengths.end(), 0);
            const Array x = synth_array({total, cfg.hidden_size}, mx::bfloat16,
                                        9400u + static_cast<uint32_t>(total), 0.35f);
            mx::eval(x);
            std::vector<Session> stock, batched;
            std::vector<Session*> stock_ptrs, batched_ptrs;
            stock.reserve(tc.starts.size());
            batched.reserve(tc.starts.size());
            for (size_t i = 0; i < tc.starts.size(); ++i) {
                stock.emplace_back(cfg);
                batched.emplace_back(cfg);
                if ((tc.starts[i] % 2) != 0) {
                    const int oidx = cfg.kv_source_index(1);
                    auto pkv = synth_array({1, cfg.head_dim}, mx::float32, 9500u + static_cast<uint32_t>(i), 0.5f);
                    auto psc = synth_array({1, cfg.head_dim}, mx::float32, 9600u + static_cast<uint32_t>(i), 2.0f);
                    mx::eval(pkv, psc);
                    stock.back().ratio2_pending[oidx] = {true, tc.starts[i] - 1, pkv, psc};
                    batched.back().ratio2_pending[oidx] = {true, tc.starts[i] - 1, pkv, psc};
                }
                if (tc.with_tape) {
                    stock.back().cursor = tc.starts[i];
                    batched.back().cursor = tc.starts[i];
                    stock.back().save_step_mark();
                    batched.back().save_step_mark();
                }
                stock_ptrs.push_back(&stock.back());
                batched_ptrs.push_back(&batched.back());
            }

            for (const int layer : {1, 2}) {
                const std::string ap = "language_model.layers." + std::to_string(layer) + ".attn";
                const auto& inv = freqs.for_ratio(cfg.compress_ratio(layer));
                const std::string tag = std::string(prefill_kind_name(kind)) + " " + tc.name + " L" +
                                        std::to_string(layer);
                const auto [total_completed, want_wk] = expected_layer_counts(kind, tc, layer);

                const uint64_t b0 = owner_fused_stats().cohort_batched_calls.load();
                const uint64_t wk0 = owner_fused_stats().cohort_batched_idx_wk_calls.load();
                const uint64_t r0 = owner_fused_stats().ratio2_pool_norm_calls.load();
                const uint64_t p0 = owner_fused_stats().owner_rope_pack_calls.load();

                append_owner_projection_cohort(x, tc.starts, tc.lengths, layer, stock_ptrs, weights, ap, false, inv,
                                               nullptr, false);
                require_true(owner_fused_stats().cohort_batched_calls.load() == b0 &&
                                 owner_fused_stats().cohort_batched_idx_wk_calls.load() == wk0 &&
                                 owner_fused_stats().ratio2_pool_norm_calls.load() == r0 &&
                                 owner_fused_stats().owner_rope_pack_calls.load() == p0,
                             tag + " stock control must not increment fused counters");

                append_owner_projection_cohort(x, tc.starts, tc.lengths, layer, batched_ptrs, weights, ap, false, inv,
                                               nullptr, true);
                require_true(owner_fused_stats().cohort_batched_calls.load() == b0 + 1,
                             tag + " cohort_batched_calls did not increment");
                const uint64_t want_r = (layer == 1 && total_completed > 0) ? 1u : 0u;
                const uint64_t want_p = total_completed > 0 ? 1u : 0u;
                const uint64_t want_w = want_wk ? 1u : 0u;
                require_true(owner_fused_stats().ratio2_pool_norm_calls.load() == r0 + want_r,
                             tag + " ratio2_pool_norm_calls mismatch");
                require_true(owner_fused_stats().owner_rope_pack_calls.load() == p0 + want_p,
                             tag + " owner_rope_pack_calls mismatch");
                require_true(owner_fused_stats().cohort_batched_idx_wk_calls.load() == wk0 + want_w,
                             tag + " cohort_batched_idx_wk_calls mismatch");
            }
            for (size_t i = 0; i < tc.starts.size(); ++i) {
                require_same_owner_state(cfg, batched[i], stock[i],
                                         std::string(prefill_kind_name(kind)) + " " + tc.name + " lane=" +
                                             std::to_string(i),
                                         tc.with_tape);
            }
        }

        // Single-lane compress_and_append_owner fuses both ratio-2 pool+norm and RoPE+FP4 pack,
        // and VESPERFORGE_DSV41_BATCH_KV_APPEND=0 through default arguments keeps all counters at 0.
        for (const auto& [start, len] : std::array{std::pair{0, 128}, std::pair{1, 255}, std::pair{0, 1}, std::pair{1, 1}}) {
            const Array x1 = synth_array({len, cfg.hidden_size}, mx::bfloat16,
                                         9700u + static_cast<uint32_t>(len + start * 13), 0.35f);
            mx::eval(x1);
            Session s_env0(cfg), s_fused(cfg);
            if ((start % 2) != 0) {
                const int oidx = cfg.kv_source_index(1);
                auto pkv = synth_array({1, cfg.head_dim}, mx::float32, 9800u, 0.5f);
                auto psc = synth_array({1, cfg.head_dim}, mx::float32, 9801u, 2.0f);
                mx::eval(pkv, psc);
                s_env0.ratio2_pending[oidx] = {true, start - 1, pkv, psc};
                s_fused.ratio2_pending[oidx] = {true, start - 1, pkv, psc};
            }
            for (const int layer : {1, 2}) {
                const std::string ap = "language_model.layers." + std::to_string(layer) + ".attn";
                const auto& inv = freqs.for_ratio(cfg.compress_ratio(layer));
                {
                    ScopedEnv env_off("VESPERFORGE_DSV41_BATCH_KV_APPEND", "0");
                    const uint64_t r0 = owner_fused_stats().ratio2_pool_norm_calls.load();
                    const uint64_t p0 = owner_fused_stats().owner_rope_pack_calls.load();
                    compress_and_append_owner(x1, start, layer, s_env0, weights, ap, false, inv);
                    require_true(owner_fused_stats().ratio2_pool_norm_calls.load() == r0 &&
                                     owner_fused_stats().owner_rope_pack_calls.load() == p0,
                                 "ENV=0 single-lane compress_and_append_owner must not increment fused counters");
                }
                {
                    ScopedEnv env_default("VESPERFORGE_DSV41_BATCH_KV_APPEND", nullptr);
                    const uint64_t r0 = owner_fused_stats().ratio2_pool_norm_calls.load();
                    const uint64_t p0 = owner_fused_stats().owner_rope_pack_calls.load();
                    compress_and_append_owner(x1, start, layer, s_fused, weights, ap, false, inv);
                    const int completed = cfg.compress_ratio(layer) == 1 ? len : (len + (start % 2)) / 2;
                    const uint64_t want_p = completed > 0 ? 1u : 0u;
                    const uint64_t want_r = (cfg.compress_ratio(layer) == 2 && completed > 0) ? 1u : 0u;
                    require_true(owner_fused_stats().owner_rope_pack_calls.load() == p0 + want_p,
                                 "single-lane compress_and_append_owner owner_rope_pack_calls mismatch");
                    require_true(owner_fused_stats().ratio2_pool_norm_calls.load() == r0 + want_r,
                                 "single-lane compress_and_append_owner ratio2_pool_norm_calls mismatch");
                }
            }
            require_same_owner_state(cfg, s_fused, s_env0,
                                     std::string(prefill_kind_name(kind)) + " single-lane start=" +
                                         std::to_string(start) + " len=" + std::to_string(len),
                                     false);
        }
    }
    std::printf("[prefill owner append] exact_lanes=false cohort, single-lane, ENV=0, tape and boundary counters 0-ULP across 5 weight kinds\n");
}

// End-to-end W=4 forward_prefill_cohort parity (use_cone=false and use_cone=true) verifying
// production wiring of run_layer_cohort and DS_CONE midpoint against VESPERFORGE_DSV41_BATCH_KV_APPEND=0.
void test_model_prefill_cohort_e2e() {
    auto cfg = Config::mini_4();
    cfg.num_heads = 16;
    cfg.head_dim = 128;
    cfg.rope_head_dim = 64;
    cfg.index_n_heads = 32;
    cfg.index_head_dim = 128;
    cfg.engram_layers.clear();
    cfg.prefill_chunk_rows = 256;
    cfg.global_page_rows = 256;
    cfg.cone_rows = cfg.default_cone_rows();
    auto model = build_mini_model(cfg, 9913u);

    // Replace owner layers' indexer.wk with Trellis weights so aligned W=4 prefill also exercises
    // cohort_batched_idx_wk_calls end to end through forward_prefill_cohort.
    uint32_t tr_rng = 8821u;
    const auto rng = [&] {
        tr_rng ^= tr_rng << 13;
        tr_rng ^= tr_rng >> 17;
        tr_rng ^= tr_rng << 5;
        return tr_rng;
    };
    const int twidth = static_cast<int>(vf::TrellisCode::T3);
    for (const int layer : {1, 2}) {
        const std::string key = "language_model.layers." + std::to_string(layer) + ".attn.indexer.wk";
        model.weights.tensors.erase(key + ".weight");
        const int n = cfg.index_head_dim;
        const int k = cfg.head_dim;
        std::vector<uint32_t> words(static_cast<size_t>(n / 16) * static_cast<size_t>(k / 16) * twidth);
        for (auto& w : words) w = rng();
        std::vector<float> rscale(static_cast<size_t>(n));
        for (auto& s : rscale) s = 0.015f + 0.005f * static_cast<float>(rng() % 7);
        std::vector<uint32_t> isign(static_cast<size_t>(k / 32));
        for (auto& s : isign) s = rng();
        std::vector<uint32_t> osign(static_cast<size_t>(n / 32));
        for (auto& s : osign) s = rng();
        insert_tensor(model.weights, key + ".tq_words", Array(words.data(), {n, (k * twidth) / 256}, mx::uint32));
        insert_tensor(model.weights, key + ".tq_rscale", Array(rscale.data(), {n}, mx::float32));
        insert_tensor(model.weights, key + ".tq_isign", Array(isign.data(), {k / 128, 4}, mx::uint32));
        insert_tensor(model.weights, key + ".tq_osign", Array(osign.data(), {n / 128, 4}, mx::uint32));
        const std::array<const char*, 1> keys{key.c_str()};
        const std::array<uint32_t, 1> widths{static_cast<uint32_t>(twidth)};
        model.weights.register_trellis_codes(keys, widths);
    }
    model.weights.finalize_trellis();

    const SnapshotIdentity id{9913u, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
    constexpr int kWidth = 4;
    // Two chunks: chunk 0 is 128 tokens/lane (64 completed ratio-2 pairs -> aligned Trellis idx.wk);
    // chunk 1 is ragged tail [73, 64, 51, 80] and flushes DS_CONE.
    const std::array<std::array<int, kWidth>, 2> chunk_lens{
        std::array<int, kWidth>{128, 128, 128, 128},
        std::array<int, kWidth>{73, 64, 51, 80},
    };
    const auto make_segments = [&](int chunk_idx, bool final_chunk) {
        std::vector<PrefillSegment> segs;
        segs.reserve(kWidth);
        for (int lane = 0; lane < kWidth; ++lane) {
            const int len = chunk_lens[static_cast<size_t>(chunk_idx)][static_cast<size_t>(lane)];
            std::vector<int32_t> toks(static_cast<size_t>(len));
            for (int t = 0; t < len; ++t) {
                toks[static_cast<size_t>(t)] =
                    ((chunk_idx * 128 + t) * 19 + lane * 29 + 5) % cfg.vocab_size;
            }
            segs.push_back({std::move(toks), {}, final_chunk, false, final_chunk});
        }
        return segs;
    };

    for (const bool use_cone : {false, true}) {
        const std::string label = use_cone ? "W=4 prefill use_cone=true" : "W=4 prefill use_cone=false";
        std::vector<Session> s_env0, s_fused;
        std::vector<Session*> p_env0, p_fused;
        s_env0.reserve(kWidth);
        s_fused.reserve(kWidth);
        for (int i = 0; i < kWidth; ++i) {
            p_env0.push_back(&s_env0.emplace_back(cfg));
            p_fused.push_back(&s_fused.emplace_back(cfg));
        }
        std::vector<Array> logits_env0, logits_fused;

        {
            ScopedEnv env_off("VESPERFORGE_DSV41_BATCH_KV_APPEND", "0");
            const uint64_t b0 = owner_fused_stats().cohort_batched_calls.load();
            const uint64_t wk0 = owner_fused_stats().cohort_batched_idx_wk_calls.load();
            const uint64_t r0 = owner_fused_stats().ratio2_pool_norm_calls.load();
            const uint64_t p0 = owner_fused_stats().owner_rope_pack_calls.load();
            forward_prefill_cohort(model, p_env0, make_segments(0, false), nullptr, vf::precision::exact, use_cone,
                                   logits_env0);
            forward_prefill_cohort(model, p_env0, make_segments(1, true), nullptr, vf::precision::exact, use_cone,
                                   logits_env0);
            require_true(owner_fused_stats().cohort_batched_calls.load() == b0 &&
                             owner_fused_stats().cohort_batched_idx_wk_calls.load() == wk0 &&
                             owner_fused_stats().ratio2_pool_norm_calls.load() == r0 &&
                             owner_fused_stats().owner_rope_pack_calls.load() == p0,
                         label + " ENV=0 must keep all fused counters at 0");
        }
        {
            ScopedEnv env_default("VESPERFORGE_DSV41_BATCH_KV_APPEND", nullptr);
            const uint64_t b0 = owner_fused_stats().cohort_batched_calls.load();
            const uint64_t wk0 = owner_fused_stats().cohort_batched_idx_wk_calls.load();
            const uint64_t r0 = owner_fused_stats().ratio2_pool_norm_calls.load();
            const uint64_t p0 = owner_fused_stats().owner_rope_pack_calls.load();
            forward_prefill_cohort(model, p_fused, make_segments(0, false), nullptr, vf::precision::exact, use_cone,
                                   logits_fused);
            forward_prefill_cohort(model, p_fused, make_segments(1, true), nullptr, vf::precision::exact, use_cone,
                                   logits_fused);
            require_true(owner_fused_stats().cohort_batched_calls.load() > b0,
                         label + " default must hit cohort_batched_calls");
            require_true(owner_fused_stats().cohort_batched_idx_wk_calls.load() > wk0,
                         label + " default must hit cohort_batched_idx_wk_calls on aligned Trellis chunk");
            require_true(owner_fused_stats().ratio2_pool_norm_calls.load() > r0,
                         label + " default must hit ratio2_pool_norm_calls");
            require_true(owner_fused_stats().owner_rope_pack_calls.load() > p0,
                         label + " default must hit owner_rope_pack_calls");
        }

        require_true(logits_fused.size() == kWidth && logits_env0.size() == kWidth, label + " logits count");
        for (int lane = 0; lane < kWidth; ++lane) {
            require_same_bytes(logits_fused[static_cast<size_t>(lane)], logits_env0[static_cast<size_t>(lane)],
                               label + " logits lane=" + std::to_string(lane));
            require_true(export_anchor(s_fused[static_cast<size_t>(lane)], id) ==
                             export_anchor(s_env0[static_cast<size_t>(lane)], id),
                         label + " anchor lane=" + std::to_string(lane));
        }
    }
    std::printf("[model prefill e2e] W=4 forward_prefill_cohort (use_cone=false/true, Trellis idx.wk) 0-ULP vs ENV=0 + counters\n");
}

// Ragged cohort verify through the full model against one-row decode, with a rejected draft
// suffix that rolls ratio-2 tape and SWA rings back before the next step.
void test_model_ragged_verify() {
    auto cfg = Config::mini_4();
    cfg.num_heads = 16;
    cfg.head_dim = 128;
    cfg.rope_head_dim = 64;
    cfg.index_n_heads = 32;
    cfg.index_head_dim = 128;
    cfg.engram_layers.clear();
    auto model = build_mini_model(cfg, 9211u);
    const SnapshotIdentity id{9211u, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
    const std::array<int, 4> prompt_lens{21, 30, 17, 26};
    std::array<std::vector<std::vector<uint8_t>>, 4> blocks;
    std::array<std::vector<uint8_t>, 4> anchors;
    for (size_t i = 0; i < prompt_lens.size(); ++i) {
        Session s(cfg);
        std::vector<Session*> lanes{&s};
        std::vector<Array> logits;
        std::vector<int32_t> prompt(static_cast<size_t>(prompt_lens[i]));
        for (int t = 0; t < prompt_lens[i]; ++t) prompt[static_cast<size_t>(t)] = (t * 11 + static_cast<int>(i) * 5 + 3) % cfg.vocab_size;
        forward_prefill_cohort(model, lanes, {{prompt, {}, true, false, false}}, nullptr, vf::precision::exact, false,
                               logits);
        blocks[i] = export_blocks(s, id);
        anchors[i] = export_anchor(s, id);
    }
    const auto restore = [&](Session& s, size_t i) { import_snapshot(s, blocks[i], anchors[i], id); };
    const std::array<int, 4> lens{3, 2, 1, 2};

    for (const bool reject : {false, true}) {
        const std::string label = reject ? "rejected drafts" : "accepted drafts";
        std::vector<Session> serial, cohort;
        serial.reserve(4);
        cohort.reserve(4);
        std::vector<std::vector<int32_t>> inputs(4);
        std::vector<VerifyCohortLane> lanes;
        std::vector<Array> oracle;
        std::vector<size_t> accepted(4);
        std::vector<uint64_t> turn_marks;
        for (size_t i = 0; i < 4; ++i) {
            serial.emplace_back(cfg);
            restore(serial.back(), i);
            std::vector<Session*> single{&serial.back()};
            int32_t token = static_cast<int32_t>((41 + i * 13) % static_cast<size_t>(cfg.vocab_size));
            for (int r = 0; r < lens[i]; ++r) {
                inputs[i].push_back(token);
                if (reject && r > 0) continue;
                Array logits(0.0f);
                forward_decode_batch(model, single, {token}, nullptr, nullptr, vf::precision::exact, logits);
                token = mx::argmax(logits, -1).item<int32_t>();
                if (reject) token = (token + 1) % cfg.vocab_size;
                oracle.push_back(std::move(logits));
            }
            accepted[i] = reject ? 1u : static_cast<size_t>(lens[i]);
            cohort.emplace_back(cfg);
            restore(cohort.back(), i);
            turn_marks.push_back(cohort.back().save_turn_mark());
            lanes.push_back({&cohort.back(), inputs[i], {}, lens[i], {}});
        }
        Array logits(0.0f);
        const auto steps = forward_verify_cohort(model, lanes, nullptr, vf::precision::exact, &logits);
        int row = 0;
        int oracle_row = 0;
        for (size_t i = 0; i < 4; ++i) {
            for (size_t r = 0; r < accepted[i]; ++r) {
                require_same_bytes(mx::slice(logits, {row + static_cast<int>(r), 0},
                                             {row + static_cast<int>(r) + 1, cfg.vocab_size}),
                                   oracle[static_cast<size_t>(oracle_row++)], label + " logits");
            }
            row += lens[i];
            require_true(steps[i].count >= 1u, label + " lane emitted nothing");
        }
        // The next decode step reads every ring, pool and pending row the verify step kept.
        std::vector<Session*> cohort_ptrs;
        std::vector<int32_t> next;
        for (size_t i = 0; i < 4; ++i) {
            if (reject) {
                require_true(steps[i].count == 1u, label + " a wrong draft was accepted");
            }
            cohort_ptrs.push_back(&cohort[i]);
            next.push_back(static_cast<int32_t>(steps[i].emitted[steps[i].count - 1]));
            require_true(export_anchor(cohort[i], id) == export_anchor(serial[i], id),
                         label + " anchor after verify lane=" + std::to_string(i));
        }
        Array got(0.0f);
        forward_decode_batch(model, cohort_ptrs, next, nullptr, nullptr, vf::precision::exact, got);
        for (size_t i = 0; i < 4; ++i) {
            std::vector<Session*> single{&serial[i]};
            Array want(0.0f);
            forward_decode_batch(model, single, {next[i]}, nullptr, nullptr, vf::precision::exact, want);
            require_same_bytes(mx::slice(got, {static_cast<int>(i), 0}, {static_cast<int>(i) + 1, cfg.vocab_size}),
                               want, label + " next decode lane=" + std::to_string(i));
            // The outer turn mark drops the verify and decode steps together.
            cohort[i].rollback_turn(turn_marks[i]);
            require_true(export_anchor(cohort[i], id) == anchors[i], label + " turn rollback lane=" + std::to_string(i));
        }
    }
    std::printf("[model verify] W=4 ragged 3,2,1,2 verify 0-ULP vs one-row decode with accepted and rejected drafts and turn rollback\n");
}

}  // namespace

int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        test_trellis_rows_split_rms_route();
        test_swa_write_fused_kv_norm();
        test_q_tail_rope();
        test_fused_owner_kernels();
        test_ragged_owner_append();
        test_prefill_owner_append_cohort_and_single();
        test_model_prefill_cohort_e2e();
        test_model_ragged_verify();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
    std::printf("native_dsv41_kv_swa_fused: all passed\n");
    return 0;
}
