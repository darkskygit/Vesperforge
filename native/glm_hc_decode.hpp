#pragma once

// GLM-5.3 decode hyper connections for one to four lanes.
//
// The stock decode site runs seven dependent dispatches: the FP32 residual cast,
// the RMS + 24-column mix GEMV, Sinkhorn, the pre-weighted four-stream collapse,
// its BF16 cast, rms_norm, and after the branch the comb product plus the write.
// This path runs two dispatches before the branch and none after it:
//
//   mix      : the expand of the previous site (comb^T . residual + post * y, BF16)
//              recomputed by every mix threadgroup and stored as this site's
//              residual, then the hc_mix RMS + GEMV for its columns in the
//              vf_glm53_hc_mix_rms_gemv order (one 256-thread slice per column);
//   collapse : glm_hc_prefill::collapse (Sinkhorn, pre-weighted sum in MLX
//              col_reduce_small order, BF16 rms_single_row), read-only reuse.
//
// The branch output stays pending until the next site's mix folds it in. A pending
// site is flushed by one expand dispatch before anything else reads the hidden state
// (final norm, MTP raw hidden, a stock site).
//
// The first use runs a bitwise probe on its own GPU stream against the stock decode
// operators (glm53 prepare_hyper / finish_hyper on the G6 path) for one and four
// rows on the real layer weights, choosing the collapse order and the expand
// arithmetic. A failed probe keeps the stock path. VESPERFORGE_GLM_DECODE_HC_V2=0
// keeps the stock path without probing.

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "glm_decode_profile.hpp"
#include "glm_g6.hpp"
#include "glm_hc_mix.hpp"
#include "glm_hc_prefill.hpp"
#include "precision.hpp"
#include "text_weights.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

namespace vf::glm_hc_decode {

inline constexpr int streams = 4;
inline constexpr int hidden = 4096;
inline constexpr int width = streams * hidden;
inline constexpr int mixes = streams * (streams + 2);
// Mix columns per threadgroup (256 threads each), 24 / columns threadgroups per row.
// Four columns (1,024 threads, six threadgroups) measured fastest on M5 Max: 90 fold
// dispatches 1.54 ms against 1.80 ms (two columns) and 2.93 ms (one column).
inline constexpr int default_columns = 4;

struct Status {
    bool probed = false;
    bool enabled = false;
    int collapse_order = 0; // glm_hc_prefill::collapse ORDER
    int expand_mode = 0;    // 0: 8x8 simdgroup product, 1: sequential scalar sum
    int expand_fused = 0;   // 1: post * branch contracted into the add
    std::string failure;
};

struct Counts {
    uint64_t sites = 0;
    uint64_t deferred = 0;
    uint64_t flushes = 0;
    uint64_t rows = 0;
    std::array<uint64_t, 5> sites_by_width{};
    uint64_t probes = 0;
    uint64_t probe_failures = 0;
};
inline thread_local Counts counts;

// A half-layer whose write is still pending: residual_next =
// astype(comb^T . fp32(residual) + post[..., None] * fp32(y)[:, None], BF16).
struct Pending {
    Array y;        // [rows, 4096] branch output
    Array residual; // [rows, 4, 4096] this site's residual
    Array post;     // [rows, 4] FP32
    Array comb;     // [rows, 4, 4] FP32
};

struct Site {
    Array branch;   // [rows, 4096] normalized branch input
    Array residual; // [rows, 4, 4096] residual of this site
    Array post;
    Array comb;
};

inline constexpr auto metal_header = R"metal(
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

// astype(comb^T . fp32(x) + post[s] * fp32(branch), T) for one row, NSG simdgroups.
// MODE 0 places the operands as the steel GEMM fragment does for K = 4 (zero-padded
// 8x8 FP32 simdgroup product); MODE 1 sums the four products in order.
// Small post / comb inputs may arrive in the constant address space.
template <typename T, int MODE, int FUSE, uint NSG, typename CP, typename PP>
inline void vf_hc_expand_row(CP c, PP post_row,
                             const device T* xr, const device T* br, device T* yr,
                             uint sg, uint lane) {
  constexpr uint D = 4096;
  if (MODE == 0) {
    const uint qid = lane / 4;
    const uint fm = (qid & 4) + (lane / 2) % 4;
    const uint fc = (qid & 2) * 2 + (lane % 2) * 2;
    float2 a_values = 0.0f;
    if (fm < 4) {
      for (uint e = 0; e < 2; ++e) {
        if (fc + e < 4) a_values[e] = c[(fc + e) * 4 + fm];
      }
    }
    simdgroup_matrix<float, 8, 8> a_matrix;
    reinterpret_cast<thread float2&>(a_matrix.thread_elements()) = a_values;
    const float p = fm < 4 ? post_row[fm] : 0.0f;
    for (uint tile = sg; tile < D / 8; tile += NSG) {
      const uint c0 = tile * 8 + fc;
      float2 b_values = 0.0f;
      if (fm < 4) {
        b_values = float2(xr[fm * D + c0], xr[fm * D + c0 + 1]);
      }
      simdgroup_matrix<float, 8, 8> b_matrix;
      simdgroup_matrix<float, 8, 8> d_matrix;
      reinterpret_cast<thread float2&>(b_matrix.thread_elements()) = b_values;
      simdgroup_multiply_accumulate(d_matrix, a_matrix, b_matrix,
                                    simdgroup_matrix<float, 8, 8>(0.0f));
      const float2 carried = reinterpret_cast<thread float2&>(d_matrix.thread_elements());
      if (fm < 4) {
        if (FUSE) {
          yr[fm * D + c0] = static_cast<T>(fma(p, static_cast<float>(br[c0]), carried.x));
          yr[fm * D + c0 + 1] = static_cast<T>(fma(p, static_cast<float>(br[c0 + 1]), carried.y));
        } else {
          #pragma clang fp contract(off)
          const float injected0 = p * static_cast<float>(br[c0]);
          const float injected1 = p * static_cast<float>(br[c0 + 1]);
          const float value0 = carried.x + injected0;
          const float value1 = carried.y + injected1;
          yr[fm * D + c0] = static_cast<T>(value0);
          yr[fm * D + c0 + 1] = static_cast<T>(value1);
        }
      }
    }
  } else {
    #pragma clang fp contract(off)
    const uint tid = sg * 32 + lane;
    for (uint i = tid; i < 4 * D; i += NSG * 32) {
      const uint s = i / D;
      const uint d = i % D;
      float carried = 0.0f;
      for (uint t = 0; t < 4; ++t) {
        const float product = c[t * 4 + s] * static_cast<float>(xr[t * D + d]);
        carried = carried + product;
      }
      if (FUSE) {
        yr[i] = static_cast<T>(fma(post_row[s], static_cast<float>(br[d]), carried));
      } else {
        const float injected = post_row[s] * static_cast<float>(br[d]);
        const float value = carried + injected;
        yr[i] = static_cast<T>(value);
      }
    }
  }
}
)metal";

inline Array expand(const Pending& pending, int mode, int fused) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm_hc_decode_expand", {"x", "y", "post", "comb"}, {"h"},
        R"metal(
        const uint tok = threadgroup_position_in_grid.y;
        vf_hc_expand_row<T, MODE, FUSE, 32>(comb + size_t(tok) * 16, post + size_t(tok) * 4,
                                            x + size_t(tok) * 16384, y + size_t(tok) * 4096,
                                            h + size_t(tok) * 16384,
                                            simdgroup_index_in_threadgroup,
                                            thread_index_in_simdgroup);
        )metal", metal_header);
    const int rows = pending.residual.shape(0);
    return kernel({pending.residual, pending.y, pending.post, pending.comb},
                  {pending.residual.shape()}, {pending.residual.dtype()},
                  {1024, rows, 1}, {1024, 1, 1},
                  {{"T", pending.residual.dtype()}, {"MODE", mode}, {"FUSE", fused}},
                  std::nullopt, false, {})[0];
}

// Expand of the previous site, then the 24-column RMS + mix GEMV of the result.
// At rows == 1 a single threadgroup fuses expand and mix (256 * COLS threads);
// at rows >= 2 a single expand plus tiled hc_mix reuses each fn weight across up
// to four rows without redundant per-block expands or scratch buffers.
inline Array fold_mix(const Pending& pending, const Array& fn, float eps, int mode, int fused,
                      int columns, Array* residual_out) {
    const int rows = pending.residual.shape(0);
    if (rows >= 2) {
        Array next = expand(pending, mode, fused);
        *residual_out = next;
        return glm_hc_mix::dispatch_project(next, fn, eps);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_glm_hc_decode_fold_mix",
        {"x", "y", "post", "comb", "fn", "eps"}, {"mixes", "h", "scratch"},
        R"metal(
        constexpr int KSZ = 16384;
        constexpr uint NSG = COLS * 8;
        const uint lid = thread_position_in_threadgroup.x;
        const uint simd_lid = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tok = threadgroup_position_in_grid.y;
        const uint block = threadgroup_position_in_grid.x;

        // Block 0 materializes the persistent residual `h`; blocks 1..GROUPS-1 write
        // disjoint L1/SLC scratch slices so no two threadgroups ever race or invalidate
        // each other's cache lines across dual-die UltraFusion.
        device T* dst = (block == 0)
            ? (h + size_t(tok) * KSZ)
            : (scratch + size_t(tok * (GROUPS > 1 ? GROUPS - 1 : 1) + (block > 0 ? block - 1 : 0)) * KSZ);
        vf_hc_expand_row<T, MODE, FUSE, NSG>(comb + size_t(tok) * 16, post + size_t(tok) * 4,
                                             x + size_t(tok) * KSZ, y + size_t(tok) * 4096,
                                             dst, sg, simd_lid);
        threadgroup_barrier(mem_flags::mem_device);

        const uint q = lid / 256;
        const uint l = lid % 256;
        const uint simd_gid = sg % 8;
        const int row = int(block * COLS + q);
        const device T* xr = dst;

        threadgroup float local_inv_mean[COLS];
        threadgroup float local_sums[COLS][32];
        threadgroup float partial[COLS][8];
        for (int v = 0; v < 4; v++) {
          const uint vt = uint(v) * 256 + l;
          float acc = 0;
          for (uint r = 0; r < uint(KSZ); r += 1024 * 4) {
            for (int i = 0; i < 4; i++) {
              float xi = static_cast<float>(xr[r + vt * 4 + i]);
              acc += xi * xi;
            }
          }
          acc = simd_sum(acc);
          if (simd_lid == 0) {
            local_sums[q][v * 8 + int(simd_gid)] = acc;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_gid == 0) {
          float acc = simd_sum(local_sums[q][simd_lid]);
          if (simd_lid == 0) {
            local_inv_mean[q] = metal::precise::rsqrt(acc / KSZ + eps[0]);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = local_inv_mean[q];

        const int sgN = int(simd_gid);
        float result = 0;
        const device auto* mrow = fn + size_t(row) * KSZ;
        int bn = (32 * sgN + int(simd_lid)) * 4;
        for (int i = 0; i < KSZ / 1024; ++i) {
          float v_coeff[4];
          float inter[4];
          for (int tn = 0; tn < 4; tn++) {
            v_coeff[tn] = static_cast<float>(xr[bn + tn]) * inv;
          }
          for (int tn = 0; tn < 4; tn++) {
            inter[tn] = static_cast<float>(mrow[bn + tn]);
          }
          for (int tn = 0; tn < 4; tn++) {
            result += inter[tn] * v_coeff[tn];
          }
          bn += 1024;
        }
        for (ushort sn = 16; sn >= 1; sn >>= 1) {
          result += simd_shuffle_down(result, sn);
        }
        if (simd_lid == 0) {
          partial[q][sgN] = result;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgN == 0 && simd_lid == 0) {
          float total = partial[q][0];
          for (int s = 1; s < 8; s++) {
            total += partial[q][s];
          }
          mixes[size_t(tok) * 24 + row] = total;
        }
        )metal", metal_header);
    const int groups = mixes / columns;
    const int scratch_groups = std::max(1, groups - 1);
    auto out = kernel({pending.residual, pending.y, pending.post, pending.comb, fn,
                       mx::reshape(Array(eps), {1})},
                      {{rows, mixes}, {rows, streams, hidden}, {rows, scratch_groups, streams * hidden}},
                      {mx::float32, pending.residual.dtype(), pending.residual.dtype()},
                      {256 * columns * groups, rows, 1}, {256 * columns, 1, 1},
                      {{"T", pending.residual.dtype()}, {"MODE", mode}, {"FUSE", fused},
                       {"COLS", columns}, {"GROUPS", groups}},
                      std::nullopt, false, {});
    *residual_out = out[1];
    return out[0];
}

struct Weights4 {
    const Array& fn;
    Array scale; // FP32
    Array base;  // FP32
    const Array& norm;
};

// One site before its branch. `pending` is the previous site, or null when
// `residual` is already materialized.
inline Site pre(const Weights4& w, const Array& residual, const Pending* pending, float eps,
                const Status& on, int columns = default_columns) {
    const int rows = pending ? pending->residual.shape(0) : residual.shape(0);
    std::optional<Array> scores;
    std::optional<Array> h;
    if (pending) {
        Array next = pending->residual;
        scores = fold_mix(*pending, w.fn, eps, on.expand_mode, on.expand_fused, columns, &next);
        h = next;
        ++counts.deferred;
        // The pre-score receipt counts one projection per lane and site.
        glm_hc_mix::calls += rows;
        if (rows >= 0 && rows < static_cast<int>(glm_hc_mix::dispatches_by_width.size())) {
            ++glm_hc_mix::dispatches_by_width.at(rows);
        }
    } else {
        h = mx::contiguous(residual);
        scores = glm_hc_mix::project(*h, w.fn, eps);
    }
    auto collapsed = glm_hc_prefill::collapse(*scores, *h, w.scale, w.base, w.norm, eps,
                                              on.collapse_order);
    --glm_hc_prefill::counts.collapse;
    ++counts.sites;
    counts.rows += rows;
    if (rows >= 0 && rows < static_cast<int>(counts.sites_by_width.size())) {
        ++counts.sites_by_width.at(rows);
    }
    return {collapsed.branch, *h, collapsed.post, collapsed.comb};
}

inline Array flush(const Pending& pending, const Status& on) {
    ++counts.flushes;
    return expand(pending, on.expand_mode, on.expand_fused);
}

inline bool same_bits(const Array& lhs, const Array& rhs) {
    return glm_hc_prefill::same_bits(lhs, rhs);
}

struct StatusKey {
    uint64_t generation = 0;
    int fn_dtype = 0;
    int scale_dtype = 0;
    int base_dtype = 0;
    int norm_dtype = 0;
    uint32_t env_bits = 0;

    bool operator==(const StatusKey&) const = default;
};

struct StatusKeyHash {
    size_t operator()(const StatusKey& key) const noexcept {
        size_t h = std::hash<uint64_t>{}(key.generation);
        auto mix = [&](uint64_t v) {
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(static_cast<uint64_t>(key.fn_dtype));
        mix(static_cast<uint64_t>(key.scale_dtype));
        mix(static_cast<uint64_t>(key.base_dtype));
        mix(static_cast<uint64_t>(key.norm_dtype));
        mix(static_cast<uint64_t>(key.env_bits));
        return h;
    }
};

inline Status& last_status() {
    static thread_local Status last;
    return last;
}

inline uint64_t& last_generation() {
    static thread_local uint64_t gen = 0;
    return gen;
}

inline Status& status_slot() {
    static thread_local Status unprobed;
    const uint64_t current = vf::precision::current().model_generation;
    if (current != 0 && current != last_generation()) {
        unprobed = Status{};
        return unprobed;
    }
    return last_status();
}

inline void purge_tls_state() {
    last_status() = Status{};
    last_generation() = 0;
}

inline std::unordered_map<StatusKey, std::unique_ptr<Status>, StatusKeyHash>& status_cache() {
    static std::unordered_map<StatusKey, std::unique_ptr<Status>, StatusKeyHash> cache;
    return cache;
}

inline std::mutex& probe_mutex() {
    static std::mutex mutex;
    return mutex;
}

inline void erase_generation(uint64_t generation) {
    if (generation == 0) {
        return;
    }
    std::lock_guard lock(probe_mutex());
    std::erase_if(status_cache(), [generation](const auto& entry) {
        return entry.first.generation == generation;
    });
}

inline bool supports(const Array& residual, const Array& fn, const Array& scale,
                     const Array& base, const Array& norm) {
    return glm_hc_mix::supports_residual(residual) && residual.shape(0) >= 1 &&
        residual.shape(0) <= 4 && glm_hc_mix::supports_weight(fn) &&
        scale.size() == 3 && base.size() == mixes &&
        norm.dtype() == residual.dtype() && norm.shape() == mx::Shape{hidden};
}

// StockPre(row [1,4,4096]) -> input with {branch, post, comb}; StockFinish(input, out)
// -> next residual row. Both run the stock decode path.
template<class StockPre, class StockFinish>
const Status& status(const Weights4& w, float eps, StockPre&& stock_pre, StockFinish&& stock_finish,
                     uint64_t generation = 0) {
    static const Status ineligible{};
    const uint64_t active_gen = generation ? generation : vf::precision::current().model_generation;
    if (mx::default_device() != mx::Device::gpu ||
        !glm_hc_mix::supports_weight(w.fn) ||
        w.scale.size() != 3 || w.base.size() != mixes ||
        w.norm.dtype() != mx::bfloat16 || w.norm.shape() != mx::Shape{hidden}) {
        last_status() = ineligible;
        last_generation() = active_gen;
        return ineligible;
    }
    const uint32_t env_bits = glm_decode_profile::hc_v2_widths();
    const StatusKey cache_key{
        active_gen,
        static_cast<int>(w.fn.dtype().val()),
        static_cast<int>(w.scale.dtype().val()),
        static_cast<int>(w.base.dtype().val()),
        static_cast<int>(w.norm.dtype().val()),
        env_bits,
    };
    std::lock_guard lock(probe_mutex());
    auto& slot = status_cache()[cache_key];
    if (!slot) {
        slot = std::make_unique<Status>();
    }
    auto& status = *slot;
    if (status.probed) {
        last_status() = status;
        last_generation() = active_gen;
        return status;
    }
    status.probed = true;
    ++counts.probes;
    const auto probe_stream = vf::new_stream(mx::Device::gpu);
    mx::StreamContext context(probe_stream);
    const auto saved_mix_calls = glm_hc_mix::calls;
    const auto saved_mix_widths = glm_hc_mix::dispatches_by_width;
    const auto saved_prefill = glm_hc_prefill::counts;
    const auto saved_g6 = glm_g6::counts;
    const auto saved = counts;
    std::string failed;
    bool chosen = false;
    try {
        for (int rows : {1, 4}) {
            auto normal = [](mx::Shape shape, uint64_t seed) {
                return mx::astype(mx::random::normal(shape, mx::float32, 0.f, 1.f,
                                                     mx::random::key(seed)), mx::bfloat16);
            };
            const auto residual = normal({rows, streams, hidden}, 0x68637632u + rows);
            const auto y0 = normal({rows, hidden}, 0x68637642u + rows);
            const auto y1 = normal({rows, hidden}, 0x68637652u + rows);
            mx::eval(residual, y0, y1);
            // Stock, one lane at a time.
            std::vector<Array> s0_branch, s0_post, s0_comb, h1, s1_branch, h2;
            for (int r = 0; r < rows; ++r) {
                auto row = mx::slice(residual, {r, 0, 0}, {r + 1, streams, hidden});
                auto lane = [r](const Array& a) {
                    return mx::slice(a, {r, 0}, {r + 1, a.shape(1)});
                };
                auto first = stock_pre(row);
                auto next = stock_finish(first, lane(y0));
                auto second = stock_pre(next);
                s0_branch.push_back(first.branch);
                s0_post.push_back(first.post);
                s0_comb.push_back(first.comb);
                h1.push_back(next);
                s1_branch.push_back(second.branch);
                h2.push_back(stock_finish(second, lane(y1)));
            }
            const auto ref_branch0 = mx::concatenate(s0_branch, 0);
            const auto ref_post0 = mx::concatenate(s0_post, 0);
            const auto ref_comb0 = mx::concatenate(s0_comb, 0);
            const auto ref_h1 = mx::concatenate(h1, 0);
            const auto ref_branch1 = mx::concatenate(s1_branch, 0);
            const auto ref_h2 = mx::concatenate(h2, 0);
            mx::eval(ref_branch0, ref_post0, ref_comb0, ref_h1, ref_branch1, ref_h2);

            if (!chosen) {
                bool collapse_ok = false;
                for (int order : {0, 1}) {
                    Status trial = status;
                    trial.collapse_order = order;
                    auto site = pre(w, residual, nullptr, eps, trial);
                    mx::eval(site.branch, site.post, site.comb);
                    if (same_bits(site.branch, ref_branch0) && same_bits(site.post, ref_post0) &&
                        same_bits(site.comb, ref_comb0)) {
                        status.collapse_order = order;
                        collapse_ok = true;
                        break;
                    }
                }
                if (!collapse_ok) {
                    failed += " collapse";
                    break;
                }
                bool expand_ok = false;
                for (int fused : {0, 1}) {
                    for (int mode : {0, 1}) {
                        auto out = expand(Pending{y0, residual, ref_post0, ref_comb0}, mode, fused);
                        if (same_bits(out, ref_h1)) {
                            status.expand_mode = mode;
                            status.expand_fused = fused;
                            expand_ok = true;
                            break;
                        }
                    }
                    if (expand_ok) break;
                }
                if (!expand_ok) {
                    failed += " expand";
                    break;
                }
                chosen = true;
            }
            // The full chain at this width with the chosen variants.
            auto site0 = pre(w, residual, nullptr, eps, status);
            Pending pending0{y0, site0.residual, site0.post, site0.comb};
            for (int columns : {1, 2, 4}) {
                auto site1 = pre(w, residual, &pending0, eps, status, columns);
                Pending pending1{y1, site1.residual, site1.post, site1.comb};
                auto out = expand(pending1, status.expand_mode, status.expand_fused);
                mx::eval(site0.branch, site1.branch, site1.residual, out);
                if (!same_bits(site0.branch, ref_branch0) || !same_bits(site1.residual, ref_h1) ||
                    !same_bits(site1.branch, ref_branch1) || !same_bits(out, ref_h2)) {
                    failed += " chain(rows=" + std::to_string(rows) + ",columns=" +
                              std::to_string(columns) + ")";
                }
            }
            if (!failed.empty()) {
                break;
            }
        }
    } catch (const std::exception& error) {
        failed += std::string(" error: ") + error.what();
    }
    glm_hc_mix::calls = saved_mix_calls;
    glm_hc_mix::dispatches_by_width = saved_mix_widths;
    glm_hc_prefill::counts = saved_prefill;
    glm_g6::counts = saved_g6;
    counts = saved;
    status.enabled = chosen && failed.empty();
    status.failure = failed;
    if (!status.enabled) {
        ++counts.probe_failures;
        std::fprintf(stderr,
                     "vesperforge: GLM HC decode v2 probe failed (%s); decode keeps the stock "
                     "hyper-connection path.\n", failed.c_str());
    }
    last_status() = status;
    last_generation() = active_gen;
    return status;
}

} // namespace vf::glm_hc_decode
