#pragma once

// Stateless position-keyed sampling readout: Philox4x32-10(seed, abs_pos, vocab_idx) +
// optional grammar bitmap + temperature / top-k / top-p + Gumbel-max, reduced on the device
// so only {ok, token} (8 bytes per lane) returns instead of the FP32 vocabulary row.
//
// Semantics (shared bit for bit with `src/sampling.rs::reference_sample`):
//   * candidates: tokens the mask allows (bit `i & 31` of word `i >> 5`); an allowed
//     non-finite logit or an empty set fails the lane (ok = 0);
//   * temperature <= 0: lowest-index argmax over the candidates;
//   * top-k: keep keys >= the largest key t with count(key >= t) >= k (ties at the k-th
//     logit stay); key is the monotone u32 image of the FP32 logit;
//   * top-p: masses q_i = uint(exp((z_i - z_max) / T) * 2^24 + 0.5); keep keys >= the largest
//     t with sum(q, key >= t) * 2^20 >= top_p_q20 * sum(q, top-k set) (exact integers);
//   * token: argmax over the kept set of (z_i - z_max) / T - log(-log(u_i)), ties to the lower
//     index, u_i = ((philox(...)[0] >> 8) + 0.5) * 2^-24.
// Thresholds come from bisection over the key space (at most 32 rounds each), so no sort and
// no host round trip is needed. The device bisects over a compacted candidate list: tokens
// with (z - z_max) / T < -20.5 have mass 0 and can never outdraw the top token, so they are
// dropped after the first pass without changing any result. One threadgroup per lane.

#include "metal_kernel.hpp"
#include "precision.hpp"
#include "text_readout.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <mlx/mlx.h>

namespace vf::sampling {

// Mirrors `SampleParams` in src/sampling.rs (40 bytes, little endian words).
struct Params {
    uint64_t seed;
    uint64_t abs_pos;
    float temperature;
    uint32_t top_p_q20;
    uint32_t top_k;
    uint32_t flags;
    float presence_penalty = 0.0f;
    uint32_t padding = 0;
};
static_assert(sizeof(Params) == 40, "sampling params layout");

constexpr uint32_t flag_mask = 1;
constexpr uint32_t flag_seen = 2;
constexpr uint32_t top_p_one = 1u << 20;
constexpr float mass_one = 16777216.0f;
constexpr uint32_t domain_bonus = 0u;
constexpr uint32_t domain_draft = 1u;
constexpr uint32_t domain_accept = 2u;
constexpr uint32_t domain_residual = 3u;
constexpr uint32_t no_extra_seen = 0xffffffffu;

inline std::atomic<uint64_t> v2_calls{0};

// Set VESPERFORGE_SAMPLING_READOUT_V2=0 to select the stock 256-thread readout kernel.
inline bool v2_enabled() {
    const auto* value = std::getenv("VESPERFORGE_SAMPLING_READOUT_V2");
    return !value || std::string_view(value) != "0";
}

inline std::array<uint32_t, 4> philox4x32_10(std::array<uint32_t, 4> c, std::array<uint32_t, 2> k) {
    for (int round = 0; round < 10; ++round) {
        if (round > 0) {
            k[0] += 0x9E3779B9u;
            k[1] += 0xBB67AE85u;
        }
        const uint64_t p0 = uint64_t{0xD2511F53u} * c[0];
        const uint64_t p1 = uint64_t{0xCD9E8D57u} * c[2];
        c = {static_cast<uint32_t>(p1 >> 32) ^ c[1] ^ k[0], static_cast<uint32_t>(p1),
             static_cast<uint32_t>(p0 >> 32) ^ c[3] ^ k[1], static_cast<uint32_t>(p0)};
    }
    return c;
}

inline float uniform(uint64_t seed, uint64_t abs_pos, uint32_t vocab_idx,
                     uint32_t domain = domain_bonus) {
    const auto word = philox4x32_10({static_cast<uint32_t>(abs_pos), static_cast<uint32_t>(abs_pos >> 32),
                                     vocab_idx, domain},
                                    {static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)})[0];
    return (static_cast<float>(word >> 8) + 0.5f) * (1.0f / mass_one);
}

inline uint32_t order_key(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, 4);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

inline bool allowed(std::span<const uint32_t> mask, size_t id) {
    return mask.empty() || ((id >> 5) < mask.size() && ((mask[id >> 5] >> (id & 31)) & 1u));
}

inline bool is_seen(std::span<const uint32_t> seen, size_t id) {
    return !seen.empty() && (id >> 5) < seen.size() && ((seen[id >> 5] >> (id & 31)) & 1u);
}

inline float adjusted_logit(float raw, std::span<const uint32_t> seen, float presence_penalty, size_t id) {
    return is_seen(seen, id) ? (raw - presence_penalty) : raw;
}

inline uint64_t fixed_mass(float z, float z_max, float temperature) {
    return static_cast<uint64_t>(std::exp((z - z_max) / temperature) * mass_one + 0.5f);
}

inline float gumbel_score(float z, float z_max, float temperature, float u) {
    return (z - z_max) / temperature - std::log(-std::log(u));
}

template <class Pred>
inline uint32_t bisect(uint32_t lo, uint32_t hi, Pred&& pred) {
    while (lo < hi) {
        const uint32_t mid = lo + static_cast<uint32_t>((uint64_t{hi - lo} + 1) >> 1);
        if (pred(mid)) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

// Host FP32 reference. Returns nullopt for a non-finite allowed logit or an empty set.
inline std::optional<uint32_t> reference_sample(std::span<const float> logits, const Params& p,
                                                std::span<const uint32_t> mask_words,
                                                std::span<const uint32_t> seen_words = {}) {
    const auto mask = (p.flags & flag_mask) ? mask_words : std::span<const uint32_t>{};
    const size_t words = (logits.size() + 31) / 32;
    if ((p.flags & flag_seen) && seen_words.size() != words) {
        return std::nullopt;
    }
    const auto seen = ((p.flags & flag_seen) && p.presence_penalty != 0.0f) ? seen_words
                                                                             : std::span<const uint32_t>{};
    if (!seen.empty() && !std::isfinite(p.presence_penalty)) {
        return std::nullopt;
    }
    std::optional<size_t> best;
    float z_max = 0.0f;
    uint64_t count = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (!allowed(mask, i)) {
            continue;
        }
        const float raw = logits[i];
        if (!std::isfinite(raw)) {
            return std::nullopt;
        }
        const float z = adjusted_logit(raw, seen, p.presence_penalty, i);
        if (!std::isfinite(z)) {
            return std::nullopt;
        }
        ++count;
        if (!best || z > z_max) {
            best = i;
            z_max = z;
        }
    }
    if (!best) {
        return std::nullopt;
    }
    if (!(p.temperature > 0.0f)) {
        return static_cast<uint32_t>(*best);
    }
    const float t = p.temperature;
    const uint32_t top = order_key(z_max);
    auto for_candidates = [&](uint32_t threshold, auto&& visit) {
        for (size_t i = 0; i < logits.size(); ++i) {
            if (!allowed(mask, i)) {
                continue;
            }
            const float z = adjusted_logit(logits[i], seen, p.presence_penalty, i);
            if (order_key(z) >= threshold) {
                visit(i, z);
            }
        }
    };
    uint32_t threshold = 0;
    if (p.top_k > 0 && p.top_k < count) {
        threshold = bisect(0, top, [&](uint32_t key) {
            uint64_t n = 0;
            for_candidates(key, [&](size_t, float) { ++n; });
            return n >= p.top_k;
        });
    }
    if (p.top_p_q20 < top_p_one) {
        auto mass = [&](uint32_t key) {
            uint64_t sum = 0;
            for_candidates(key, [&](size_t, float z) { sum += fixed_mass(z, z_max, t); });
            return sum;
        };
        const uint64_t target = mass(threshold) * p.top_p_q20;
        threshold = bisect(threshold, top, [&](uint32_t key) { return mass(key) * top_p_one >= target; });
    }
    std::optional<size_t> pick;
    float pick_score = 0.0f;
    for_candidates(threshold, [&](size_t i, float z) {
        const float score = gumbel_score(z, z_max, t, uniform(p.seed, p.abs_pos, static_cast<uint32_t>(i)));
        if (!pick || score > pick_score) {
            pick = i;
            pick_score = score;
        }
    });
    return static_cast<uint32_t>(*pick);
}

// Host FP32 normalized distribution after mask, presence penalty, temperature, top-k and top-p.
// Returns false on non-finite logits, non-finite parameters, non-positive temperature or empty set.
inline bool reference_distribution(std::span<const float> logits, const Params& p,
                                   std::span<const uint32_t> mask_words,
                                   std::span<const uint32_t> seen_words,
                                   std::vector<float>& probs,
                                   uint32_t extra_seen = no_extra_seen) {
    probs.assign(logits.size(), 0.0f);
    if (!std::isfinite(p.temperature) || !(p.temperature > 0.0f)) {
        return false;
    }
    const auto mask = (p.flags & flag_mask) ? mask_words : std::span<const uint32_t>{};
    const size_t words = (logits.size() + 31) / 32;
    if ((p.flags & flag_mask) && mask_words.size() != words) {
        return false;
    }
    if ((p.flags & flag_seen) && seen_words.size() != words) {
        return false;
    }
    const bool penalty_nonzero = p.presence_penalty != 0.0f;
    const auto seen = ((p.flags & flag_seen) && penalty_nonzero) ? seen_words : std::span<const uint32_t>{};
    const bool penalty_active = !seen.empty() || (extra_seen != no_extra_seen && penalty_nonzero);
    if (penalty_active && !std::isfinite(p.presence_penalty)) {
        return false;
    }
    auto adj = [&](float raw, size_t id) {
        if (penalty_nonzero && (is_seen(seen, id) || (extra_seen != no_extra_seen && id == extra_seen))) {
            return raw - p.presence_penalty;
        }
        return raw;
    };
    std::optional<size_t> best;
    float z_max = 0.0f;
    uint64_t count = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (!allowed(mask, i)) {
            continue;
        }
        const float raw = logits[i];
        if (!std::isfinite(raw)) {
            return false;
        }
        const float z = adj(raw, i);
        if (!std::isfinite(z)) {
            return false;
        }
        ++count;
        if (!best || z > z_max) {
            best = i;
            z_max = z;
        }
    }
    if (!best) {
        return false;
    }
    const float t = p.temperature;
    struct Cand {
        size_t id;
        uint32_t key;
        uint64_t mass;
        float z;
    };
    std::vector<Cand> cands;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (!allowed(mask, i)) {
            continue;
        }
        const float z = adj(logits[i], i);
        const float scaled = (z - z_max) / t;
        if (scaled >= -20.5f) {
            cands.push_back({i, order_key(z), fixed_mass(z, z_max, t), z});
        }
    }
    const uint32_t top = order_key(z_max);
    uint32_t threshold = 0;
    if (p.top_k > 0 && p.top_k < count && p.top_k <= cands.size()) {
        threshold = bisect(0, top, [&](uint32_t key) {
            uint64_t n = 0;
            for (const auto& c : cands) {
                if (c.key >= key) ++n;
            }
            return n >= p.top_k;
        });
    }
    if (p.top_p_q20 < top_p_one) {
        auto mass = [&](uint32_t key) {
            uint64_t sum = 0;
            for (const auto& c : cands) {
                if (c.key >= key) sum += c.mass;
            }
            return sum;
        };
        const uint64_t target = mass(threshold) * p.top_p_q20;
        threshold = bisect(threshold, top, [&](uint32_t key) { return mass(key) * top_p_one >= target; });
    }
    float sum = 0.0f;
    float comp = 0.0f;
    for (const auto& c : cands) {
        if (c.key < threshold) continue;
        const float w = std::exp((c.z - z_max) / t);
        const float next = sum + w;
        if (std::fabs(sum) >= std::fabs(w)) {
            comp += (sum - next) + w;
        } else {
            comp += (w - next) + sum;
        }
        sum = next;
    }
    const float norm = sum + comp;
    if (!(norm > 0.0f) || !std::isfinite(norm)) {
        return false;
    }
    for (const auto& c : cands) {
        if (c.key < threshold) continue;
        probs[c.id] = std::exp((c.z - z_max) / t) / norm;
    }
    return true;
}

struct ReferenceRejectionResult {
    bool ok = false;
    bool accepted = false;
    uint32_t token = 0;
};

// Host FP32 reference for drawing a draft token and normalized draft probabilities q.
inline std::optional<uint32_t> reference_sample_draft_probs(
    std::span<const float> logits, const Params& p, std::span<const uint32_t> mask_words,
    std::span<const uint32_t> seen_words, std::vector<float>& q_probs,
    uint32_t extra_seen = no_extra_seen, uint32_t step_index = 0) {
    if (!reference_distribution(logits, p, mask_words, seen_words, q_probs, extra_seen)) {
        return std::nullopt;
    }
    const uint32_t draft_domain = (step_index << 2) | domain_draft;
    std::optional<size_t> pick;
    float pick_score = 0.0f;
    for (size_t i = 0; i < q_probs.size(); ++i) {
        if (!(q_probs[i] > 0.0f)) continue;
        const float u = uniform(p.seed, p.abs_pos, static_cast<uint32_t>(i), draft_domain);
        const float score = std::log(q_probs[i]) - std::log(-std::log(u));
        if (!pick || score > pick_score) {
            pick = i;
            pick_score = score;
        }
    }
    if (!pick) {
        return std::nullopt;
    }
    return static_cast<uint32_t>(*pick);
}

// Host FP32 reference for exact rejection sampling on row 0 against draft distribution q.
inline ReferenceRejectionResult reference_rejection_verify_row0(
    std::span<const float> logits, std::span<const float> q_probs, uint32_t draft_token,
    const Params& p, std::span<const uint32_t> mask_words,
    std::span<const uint32_t> seen_words, uint32_t extra_seen = no_extra_seen,
    uint32_t step_index = 0) {
    if (q_probs.size() != logits.size()) {
        return {};
    }
    std::vector<float> p_probs;
    if (!reference_distribution(logits, p, mask_words, seen_words, p_probs, extra_seen)) {
        return {};
    }
    const float p_d = draft_token < p_probs.size() ? p_probs[draft_token] : 0.0f;
    const float q_d = draft_token < q_probs.size() ? q_probs[draft_token] : 0.0f;
    if (!std::isfinite(q_d) || q_d < 0.0f) {
        return {};
    }
    const uint32_t accept_domain = (step_index << 2) | domain_accept;
    const uint32_t residual_domain = (step_index << 2) | domain_residual;
    const float u_acc = uniform(p.seed, p.abs_pos, 0u, accept_domain);
    if (q_d > 0.0f && p_d > 0.0f && (p_d >= q_d || u_acc * q_d < p_d)) {
        return {true, true, draft_token};
    }
    std::optional<size_t> res_pick;
    float res_score = 0.0f;
    std::optional<size_t> fb_pick;
    float fb_score = 0.0f;
    for (size_t i = 0; i < p_probs.size(); ++i) {
        if (!(p_probs[i] > 0.0f)) continue;
        const float q_i = q_probs[i];
        if (!std::isfinite(q_i) || q_i < 0.0f) {
            return {};
        }
        const float u = uniform(p.seed, p.abs_pos, static_cast<uint32_t>(i), residual_domain);
        const float gumbel = -std::log(-std::log(u));
        const float res = p_probs[i] - q_i;
        if (res > 0.0f) {
            const float score = std::log(res) + gumbel;
            if (!res_pick || score > res_score) {
                res_pick = i;
                res_score = score;
            }
        }
        const float fb = std::log(p_probs[i]) + gumbel;
        if (!fb_pick || fb > fb_score) {
            fb_pick = i;
            fb_score = fb;
        }
    }
    const auto chosen = res_pick ? res_pick : fb_pick;
    if (!chosen) {
        return {};
    }
    return {true, false, static_cast<uint32_t>(*chosen)};
}

namespace detail {
constexpr int threads = 256;

inline const char* kernel_header() {
    return R"metal(
constant constexpr uint VF_SAMPLE_TPG = 256;

inline uint vf_sample_key(float v) {
    const uint b = as_type<uint>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

#pragma clang fp reassociate(off) contract(off)
template <typename SeenPtr>
inline float vf_sample_logit(float raw, bool has_seen, SeenPtr seen, size_t sbase, uint col,
                             float presence_penalty) {
    if (has_seen && ((seen[sbase + (col >> 5)] >> (col & 31u)) & 1u) != 0) {
        return raw - presence_penalty;
    }
    return raw;
}

inline uint vf_sample_philox0(uint c0, uint c1, uint c2, uint c3, uint k0, uint k1) {
    for (uint round = 0; round < 10; ++round) {
        if (round > 0) {
            k0 += 0x9E3779B9u;
            k1 += 0xBB67AE85u;
        }
        const uint hi0 = metal::mulhi(0xD2511F53u, c0);
        const uint lo0 = 0xD2511F53u * c0;
        const uint hi1 = metal::mulhi(0xCD9E8D57u, c2);
        const uint lo1 = 0xCD9E8D57u * c2;
        const uint n0 = hi1 ^ c1 ^ k0;
        const uint n2 = hi0 ^ c3 ^ k1;
        c0 = n0;
        c1 = lo1;
        c2 = n2;
        c3 = lo0;
    }
    return c0;
}

inline uint vf_sample_sum_u(threadgroup uint* buf, uint v, uint tid) {
    buf[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = VF_SAMPLE_TPG / 2; s > 0; s >>= 1) {
        if (tid < s) {
            buf[tid] += buf[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint r = buf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

inline ulong vf_sample_sum_l(threadgroup ulong* buf, ulong v, uint tid) {
    buf[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = VF_SAMPLE_TPG / 2; s > 0; s >>= 1) {
        if (tid < s) {
            buf[tid] += buf[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const ulong r = buf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// Larger value wins; equal values keep the lower index. Result in slot 0.
inline void vf_sample_argmax(threadgroup float* fv, threadgroup uint* iv, float v, uint idx, uint tid) {
    fv[tid] = v;
    iv[tid] = idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = VF_SAMPLE_TPG / 2; s > 0; s >>= 1) {
        if (tid < s) {
            const float ov = fv[tid + s];
            const uint oi = iv[tid + s];
            if (oi != 0xffffffffu && (iv[tid] == 0xffffffffu || ov > fv[tid] || (ov == fv[tid] && oi < iv[tid]))) {
                fv[tid] = ov;
                iv[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
)metal";
}

inline const char* kernel_source() {
    return R"metal(
    #pragma clang fp reassociate(off) contract(off)
    const uint lane = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const size_t base = size_t(lane) * size_t(V);
    const size_t mbase = size_t(lane) * size_t(W);
    const size_t sbase = size_t(lane) * size_t(SW);
    const uint seed_lo = params[lane * 10 + 0];
    const uint seed_hi = params[lane * 10 + 1];
    const uint pos_lo = params[lane * 10 + 2];
    const uint pos_hi = params[lane * 10 + 3];
    const float temp = as_type<float>(params[lane * 10 + 4]);
    const uint p20 = params[lane * 10 + 5];
    const uint top_k = params[lane * 10 + 6];
    const uint flags = params[lane * 10 + 7];
    const float presence_penalty = as_type<float>(params[lane * 10 + 8]);
    const bool has_mask = (flags & 1u) != 0;
    const bool penalty_nonzero = (as_type<uint>(presence_penalty) & 0x7fffffffu) != 0u;
    const bool has_seen = (flags & 2u) != 0 && penalty_nonzero;

    threadgroup float tf[VF_SAMPLE_TPG];
    threadgroup uint tu[VF_SAMPLE_TPG];
    threadgroup ulong tl[VF_SAMPLE_TPG];

    float m = 0.0f;
    uint best = 0xffffffffu;
    uint n = 0;
    uint bad = (has_seen && (as_type<uint>(presence_penalty) & 0x7f800000u) == 0x7f800000u) ? 1u : 0u;
    for (uint col = tid; col < uint(V); col += VF_SAMPLE_TPG) {
        if (has_mask && ((mask[mbase + (col >> 5)] >> (col & 31u)) & 1u) == 0) {
            continue;
        }
        const float raw = float(inp[base + col]);
        if ((as_type<uint>(raw) & 0x7f800000u) == 0x7f800000u) {
            bad = 1;
            continue;
        }
        const float z = vf_sample_logit(raw, has_seen, seen, sbase, col, presence_penalty);
        if ((as_type<uint>(z) & 0x7f800000u) == 0x7f800000u) {
            bad = 1;
            continue;
        }
        n += 1;
        if (best == 0xffffffffu || z > m) {
            m = z;
            best = col;
        }
    }
    vf_sample_argmax(tf, tu, m, best, tid);
    const float zmax = tf[0];
    const uint arg = tu[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_n = vf_sample_sum_u(tu, n, tid);
    const uint total_bad = vf_sample_sum_u(tu, bad, tid);
    if (total_bad != 0 || total_n == 0) {
        if (tid == 0) {
            out[2 * lane] = 0u;
            out[2 * lane + 1] = 0u;
        }
        return;
    }
    if (!(temp > 0.0f)) {
        if (tid == 0) {
            out[2 * lane] = 1u;
            out[2 * lane + 1] = arg;
        }
        return;
    }

    // Candidates: allowed tokens with (z - zmax) / T >= -20.5. Every other token has a
    // fixed-point mass of exactly 0 (exp(-20.5) * 2^24 + 0.5 < 1) and a Gumbel score below
    // -20.5 + 17.33 < -2.85, the lowest score the top token can draw, so dropping it changes
    // no top-k count at or above the cut, no top-p sum and no draw (see the header comment).
    // Thresholds then bisect over this list instead of the whole row.
    threadgroup atomic_uint cand_count;
    if (tid == 0) {
        atomic_store_explicit(&cand_count, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint col = tid; col < uint(V); col += VF_SAMPLE_TPG) {
        if (has_mask && ((mask[mbase + (col >> 5)] >> (col & 31u)) & 1u) == 0) {
            continue;
        }
        const float z = vf_sample_logit(float(inp[base + col]), has_seen, seen, sbase, col, presence_penalty);
        if (metal::precise::divide(z - zmax, temp) >= -20.5f) {
            cand[base + atomic_fetch_add_explicit(&cand_count, 1u, memory_order_relaxed)] = col;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    const uint nc = atomic_load_explicit(&cand_count, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint top = vf_sample_key(zmax);
    uint thr = 0;
    // With fewer candidates than k the k-th key lies below the cut: every candidate stays.
    if (top_k > 0 && top_k < total_n && top_k <= nc) {
        uint lo = 0;
        uint hi = top;
        while (lo < hi) {
            const uint mid = lo + uint((ulong(hi - lo) + 1ul) >> 1);
            uint c = 0;
            for (uint i = tid; i < nc; i += VF_SAMPLE_TPG) {
                const uint col = cand[base + i];
                const float z = vf_sample_logit(float(inp[base + col]), has_seen, seen, sbase, col, presence_penalty);
                c += uint(vf_sample_key(z) >= mid);
            }
            if (vf_sample_sum_u(tu, c, tid) >= top_k) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        thr = lo;
    }
    if (p20 < 1048576u) {
        ulong own = 0;
        for (uint i = tid; i < nc; i += VF_SAMPLE_TPG) {
            const uint col = cand[base + i];
            const float z = vf_sample_logit(float(inp[base + col]), has_seen, seen, sbase, col, presence_penalty);
            if (vf_sample_key(z) >= thr) {
                own += ulong(uint(metal::precise::exp(metal::precise::divide(z - zmax, temp)) * 16777216.0f + 0.5f));
            }
        }
        const ulong target = vf_sample_sum_l(tl, own, tid) * ulong(p20);
        uint lo = thr;
        uint hi = top;
        while (lo < hi) {
            const uint mid = lo + uint((ulong(hi - lo) + 1ul) >> 1);
            ulong mass = 0;
            for (uint i = tid; i < nc; i += VF_SAMPLE_TPG) {
                const uint col = cand[base + i];
                const float z = vf_sample_logit(float(inp[base + col]), has_seen, seen, sbase, col, presence_penalty);
                if (vf_sample_key(z) >= mid) {
                    mass += ulong(uint(metal::precise::exp(metal::precise::divide(z - zmax, temp)) * 16777216.0f + 0.5f));
                }
            }
            if (vf_sample_sum_l(tl, mass, tid) * 1048576ul >= target) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        thr = lo;
    }

    float bs = 0.0f;
    uint bi = 0xffffffffu;
    for (uint i = tid; i < nc; i += VF_SAMPLE_TPG) {
        const uint col = cand[base + i];
        const float z = vf_sample_logit(float(inp[base + col]), has_seen, seen, sbase, col, presence_penalty);
        if (vf_sample_key(z) < thr) {
            continue;
        }
        const uint word = vf_sample_philox0(pos_lo, pos_hi, col, 0u, seed_lo, seed_hi);
        const float u = (float(word >> 8) + 0.5f) * (1.0f / 16777216.0f);
        const float score = metal::precise::divide(z - zmax, temp) - metal::precise::log(-metal::precise::log(u));
        // The list order is not deterministic: ties go to the lower index explicitly.
        if (bi == 0xffffffffu || score > bs || (score == bs && col < bi)) {
            bs = score;
            bi = col;
        }
    }
    vf_sample_argmax(tf, tu, bs, bi, tid);
    if (tid == 0) {
        out[2 * lane] = 1u;
        out[2 * lane + 1] = tu[0];
    }
    )metal";
}

constexpr int threads_v2 = 1024;

inline const char* kernel_v2_header() {
    return R"metal(
constant constexpr uint VF_S2_TPG = 1024;
constant constexpr uint VF_S2_SGS = 32;

template <typename T> struct vf_packed4 { using type = packed_float4; };
template <> struct vf_packed4<half> { using type = packed_half4; };
template <> struct vf_packed4<bfloat> { using type = packed_bfloat4; };

inline uint vf_s2_key(float v) {
    const uint b = as_type<uint>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

#pragma clang fp reassociate(off) contract(off)
template <typename SeenPtr>
inline float vf_s2_logit(float raw, bool has_seen, SeenPtr seen, size_t sbase, uint col,
                         float presence_penalty) {
    if (has_seen && ((seen[sbase + (col >> 5)] >> (col & 31u)) & 1u) != 0) {
        return raw - presence_penalty;
    }
    return raw;
}

inline uint vf_s2_philox0(uint c0, uint c1, uint c2, uint c3, uint k0, uint k1) {
    for (uint round = 0; round < 10; ++round) {
        if (round > 0) {
            k0 += 0x9E3779B9u;
            k1 += 0xBB67AE85u;
        }
        const uint hi0 = metal::mulhi(0xD2511F53u, c0);
        const uint lo0 = 0xD2511F53u * c0;
        const uint hi1 = metal::mulhi(0xCD9E8D57u, c2);
        const uint lo1 = 0xCD9E8D57u * c2;
        const uint n0 = hi1 ^ c1 ^ k0;
        const uint n2 = hi0 ^ c3 ^ k1;
        c0 = n0;
        c1 = lo1;
        c2 = n2;
        c3 = lo0;
    }
    return c0;
}

inline ulong vf_s2_simd_sum_l(ulong v) {
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        const uint lo = simd_shuffle_down(uint(v & 0xfffffffful), offset);
        const uint hi = simd_shuffle_down(uint(v >> 32), offset);
        v += (ulong(hi) << 32) | ulong(lo);
    }
    return v;
}

inline uint vf_s2_sum_u(threadgroup uint* buf, uint v, uint tid) {
    v = simd_sum(v);
    const uint sg = tid >> 5;
    const uint sgl = tid & 31u;
    if (sgl == 0) {
        buf[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint s = (sgl < VF_S2_SGS) ? buf[sgl] : 0u;
        s = simd_sum(s);
        if (sgl == 0) {
            buf[0] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = buf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

inline ulong vf_s2_sum_l(threadgroup ulong* buf, ulong v, uint tid) {
    v = vf_s2_simd_sum_l(v);
    const uint sg = tid >> 5;
    const uint sgl = tid & 31u;
    if (sgl == 0) {
        buf[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        ulong s = (sgl < VF_S2_SGS) ? buf[sgl] : 0ul;
        s = vf_s2_simd_sum_l(s);
        if (sgl == 0) {
            buf[0] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong r = buf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// Larger value wins, equal values keep the lower index. Result in slot 0.
inline void vf_s2_argmax(threadgroup float* fv, threadgroup uint* iv, float v, uint idx, uint tid) {
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        const float ov = simd_shuffle_down(v, offset);
        const uint oi = simd_shuffle_down(idx, offset);
        if (oi != 0xffffffffu && (idx == 0xffffffffu || ov > v || (ov == v && oi < idx))) {
            v = ov;
            idx = oi;
        }
    }
    const uint sg = tid >> 5;
    const uint sgl = tid & 31u;
    if (sgl == 0) {
        fv[sg] = v;
        iv[sg] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float bv = (sgl < VF_S2_SGS) ? fv[sgl] : 0.0f;
        uint bi = (sgl < VF_S2_SGS) ? iv[sgl] : 0xffffffffu;
        for (ushort offset = 16; offset > 0; offset >>= 1) {
            const float ov = simd_shuffle_down(bv, offset);
            const uint oi = simd_shuffle_down(bi, offset);
            if (oi != 0xffffffffu && (bi == 0xffffffffu || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (sgl == 0) {
            fv[0] = bv;
            iv[0] = bi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#pragma clang fp reassociate(off) contract(off)
template <typename SeenPtr>
inline float vf_s2_logit_ext(float raw, bool has_seen, SeenPtr seen, size_t sbase, uint col,
                             float presence_penalty, uint extra_seen, bool penalty_nonzero) {
    if (penalty_nonzero &&
        ((has_seen && ((seen[sbase + (col >> 5)] >> (col & 31u)) & 1u) != 0) ||
         (extra_seen != 0xffffffffu && col == extra_seen))) {
        return raw - presence_penalty;
    }
    return raw;
}

#pragma clang fp reassociate(off) contract(off)
inline void vf_s2_neumaier_add(thread float& sum, thread float& comp, float x) {
    const float t = sum + x;
    if (metal::fabs(sum) >= metal::fabs(x)) {
        comp += (sum - t) + x;
    } else {
        comp += (x - t) + sum;
    }
    sum = t;
}

#pragma clang fp reassociate(off) contract(off)
inline float vf_s2_neumaier_sum_f(threadgroup float* sf, threadgroup float* cf,
                                  float sum, float comp, uint tid) {
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        const float os = simd_shuffle_down(sum, offset);
        const float oc = simd_shuffle_down(comp, offset);
        vf_s2_neumaier_add(sum, comp, os);
        comp += oc;
    }
    const uint sg = tid >> 5;
    const uint sgl = tid & 31u;
    if (sgl == 0) {
        sf[sg] = sum;
        cf[sg] = comp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = (sgl < VF_S2_SGS) ? sf[sgl] : 0.0f;
        float c = (sgl < VF_S2_SGS) ? cf[sgl] : 0.0f;
        for (ushort offset = 16; offset > 0; offset >>= 1) {
            const float os = simd_shuffle_down(s, offset);
            const float oc = simd_shuffle_down(c, offset);
            vf_s2_neumaier_add(s, c, os);
            c += oc;
        }
        if (sgl == 0) {
            sf[0] = s + c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = sf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}
)metal";
}

inline const char* draft_probs_kernel_source() {
    return R"metal(
    #pragma clang fp reassociate(off) contract(off)
    const uint tid = thread_position_in_threadgroup.x;
    const uint sgl = thread_index_in_simdgroup;
    const uint seed_lo = params[0];
    const uint seed_hi = params[1];
    const uint pos_lo = params[2];
    const uint pos_hi = params[3];
    const float temp = as_type<float>(params[4]);
    const uint p20 = params[5];
    const uint top_k = params[6];
    const uint flags = params[7];
    const float presence_penalty = as_type<float>(params[8]);
    const uint extra = meta[0];
    const uint draft_domain = (meta[1] << 2) | 1u;
    const bool has_mask = (flags & 1u) != 0;
    const bool penalty_nonzero = (as_type<uint>(presence_penalty) & 0x7fffffffu) != 0u;
    const bool has_seen = (flags & 2u) != 0 && penalty_nonzero;
    const bool penalty_active = has_seen || (extra != 0xffffffffu && penalty_nonzero);
    const bool temp_bad = (as_type<uint>(temp) & 0x7f800000u) == 0x7f800000u || !(temp > 0.0f);

    threadgroup float tf[VF_S2_SGS];
    threadgroup float tc[VF_S2_SGS];
    threadgroup uint tu[VF_S2_SGS];
    threadgroup ulong tl[VF_S2_SGS];

    float m = 0.0f;
    uint best = 0xffffffffu;
    uint n = 0;
    uint bad = (temp_bad || (penalty_active && (as_type<uint>(presence_penalty) & 0x7f800000u) == 0x7f800000u))
        ? 1u : 0u;
    if constexpr ((V & 3) == 0 && V >= 8) {
        using Packed4 = typename vf_packed4<T>::type;
        const device Packed4* inp4 = reinterpret_cast<const device Packed4*>(inp);
        const uint n4 = uint(V / 4);
        for (uint c4 = tid; c4 < n4; c4 += VF_S2_TPG) {
            const Packed4 rv = inp4[c4];
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint col = c4 * 4u + j;
                q_probs[col] = 0.0f;
                if (has_mask && ((mask[col >> 5] >> (col & 31u)) & 1u) == 0) {
                    continue;
                }
                const float raw = float(rv[j]);
                if ((as_type<uint>(raw) & 0x7f800000u) == 0x7f800000u) {
                    bad = 1;
                    continue;
                }
                const float z = vf_s2_logit_ext(raw, has_seen, seen, 0ul, col,
                                                presence_penalty, extra, penalty_nonzero);
                if ((as_type<uint>(z) & 0x7f800000u) == 0x7f800000u) {
                    bad = 1;
                    continue;
                }
                n += 1;
                if (best == 0xffffffffu || z > m) {
                    m = z;
                    best = col;
                }
            }
        }
    } else {
        for (uint col = tid; col < uint(V); col += VF_S2_TPG) {
            q_probs[col] = 0.0f;
            if (has_mask && ((mask[col >> 5] >> (col & 31u)) & 1u) == 0) {
                continue;
            }
            const float raw = float(inp[col]);
            if ((as_type<uint>(raw) & 0x7f800000u) == 0x7f800000u) {
                bad = 1;
                continue;
            }
            const float z = vf_s2_logit_ext(raw, has_seen, seen, 0ul, col,
                                            presence_penalty, extra, penalty_nonzero);
            if ((as_type<uint>(z) & 0x7f800000u) == 0x7f800000u) {
                bad = 1;
                continue;
            }
            n += 1;
            if (best == 0xffffffffu || z > m) {
                m = z;
                best = col;
            }
        }
    }
    vf_s2_argmax(tf, tu, m, best, tid);
    const float zmax = tf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_n = vf_s2_sum_u(tu, n, tid);
    const uint total_bad = vf_s2_sum_u(tu, bad, tid);
    if (total_bad != 0 || total_n == 0) {
        if (tid == 0) {
            out[0] = 0u;
            out[1] = 0u;
        }
        return;
    }

    threadgroup atomic_uint cand_count;
    if (tid == 0) {
        atomic_store_explicit(&cand_count, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr ((V & 3) == 0 && V >= 8) {
        using Packed4 = typename vf_packed4<T>::type;
        const device Packed4* inp4 = reinterpret_cast<const device Packed4*>(inp);
        const uint n4 = uint(V / 4);
        for (uint blk = 0; blk < n4; blk += VF_S2_TPG) {
            const uint c4 = blk + tid;
            const bool active = c4 < n4;
            Packed4 rv = Packed4(0);
            if (active) {
                rv = inp4[c4];
            }
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint col = c4 * 4u + j;
                bool keep = false;
                uint key = 0u;
                uint mass = 0u;
                if (active) {
                    const bool ok_mask = !has_mask || ((mask[col >> 5] >> (col & 31u)) & 1u) != 0;
                    if (ok_mask) {
                        const float z = vf_s2_logit_ext(float(rv[j]), has_seen, seen, 0ul, col,
                                                        presence_penalty, extra, penalty_nonzero);
                        const float scaled = metal::precise::divide(z - zmax, temp);
                        if (scaled >= -20.5f) {
                            keep = true;
                            key = vf_s2_key(z);
                            mass = uint(metal::precise::exp(scaled) * 16777216.0f + 0.5f);
                        }
                    }
                }
                const uint mask32 = uint(static_cast<uint64_t>(simd_ballot(keep)) & 0xffffffffull);
                const uint sg_cnt = popcount(mask32);
                uint sg_base = 0u;
                if (sgl == 0 && sg_cnt > 0u) {
                    sg_base = atomic_fetch_add_explicit(&cand_count, sg_cnt, memory_order_relaxed);
                }
                sg_base = simd_broadcast_first(sg_base);
                if (keep) {
                    const uint rank = popcount(mask32 & ((1u << sgl) - 1u));
                    const size_t dst = size_t(sg_base + rank) * 3ul;
                    cand[dst] = col;
                    cand[dst + 1ul] = key;
                    cand[dst + 2ul] = mass;
                }
            }
        }
    } else {
        for (uint blk = 0; blk < uint(V); blk += VF_S2_TPG) {
            const uint col = blk + tid;
            bool keep = false;
            uint key = 0u;
            uint mass = 0u;
            if (col < uint(V)) {
                const bool ok_mask = !has_mask || ((mask[col >> 5] >> (col & 31u)) & 1u) != 0;
                if (ok_mask) {
                    const float z = vf_s2_logit_ext(float(inp[col]), has_seen, seen, 0ul, col,
                                                    presence_penalty, extra, penalty_nonzero);
                    const float scaled = metal::precise::divide(z - zmax, temp);
                    if (scaled >= -20.5f) {
                        keep = true;
                        key = vf_s2_key(z);
                        mass = uint(metal::precise::exp(scaled) * 16777216.0f + 0.5f);
                    }
                }
            }
            const uint mask32 = uint(static_cast<uint64_t>(simd_ballot(keep)) & 0xffffffffull);
            const uint sg_cnt = popcount(mask32);
            uint sg_base = 0u;
            if (sgl == 0 && sg_cnt > 0u) {
                sg_base = atomic_fetch_add_explicit(&cand_count, sg_cnt, memory_order_relaxed);
            }
            sg_base = simd_broadcast_first(sg_base);
            if (keep) {
                const uint rank = popcount(mask32 & ((1u << sgl) - 1u));
                const size_t dst = size_t(sg_base + rank) * 3ul;
                cand[dst] = col;
                cand[dst + 1ul] = key;
                cand[dst + 2ul] = mass;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    const uint nc = atomic_load_explicit(&cand_count, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint top = vf_s2_key(zmax);
    uint thr = 0;
    if (top_k > 0 && top_k < total_n && top_k <= nc) {
        uint lo = 0;
        uint hi = top;
        while (lo < hi) {
            const uint mid = lo + uint((ulong(hi - lo) + 1ul) >> 1);
            uint c = 0;
            for (uint i = tid; i < nc; i += VF_S2_TPG) {
                c += uint(cand[size_t(i) * 3ul + 1ul] >= mid);
            }
            if (vf_s2_sum_u(tu, c, tid) >= top_k) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        thr = lo;
    }
    if (p20 < 1048576u) {
        ulong own = 0;
        for (uint i = tid; i < nc; i += VF_S2_TPG) {
            const size_t off = size_t(i) * 3ul;
            if (cand[off + 1ul] >= thr) {
                own += ulong(cand[off + 2ul]);
            }
        }
        const ulong target = vf_s2_sum_l(tl, own, tid) * ulong(p20);
        uint lo = thr;
        uint hi = top;
        while (lo < hi) {
            const uint mid = lo + uint((ulong(hi - lo) + 1ul) >> 1);
            ulong mass = 0;
            for (uint i = tid; i < nc; i += VF_S2_TPG) {
                const size_t off = size_t(i) * 3ul;
                if (cand[off + 1ul] >= mid) {
                    mass += ulong(cand[off + 2ul]);
                }
            }
            if (vf_s2_sum_l(tl, mass, tid) * 1048576ul >= target) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        thr = lo;
    }

    float sum = 0.0f;
    float comp = 0.0f;
    float bs = 0.0f;
    uint bi = 0xffffffffu;
    for (uint i = tid; i < nc; i += VF_S2_TPG) {
        const size_t off = size_t(i) * 3ul;
        if (cand[off + 1ul] < thr) {
            continue;
        }
        const uint col = cand[off];
        const float z = vf_s2_logit_ext(float(inp[col]), has_seen, seen, 0ul, col,
                                        presence_penalty, extra, penalty_nonzero);
        const float scaled = metal::precise::divide(z - zmax, temp);
        const float w = metal::precise::exp(scaled);
        vf_s2_neumaier_add(sum, comp, w);
        const uint word = vf_s2_philox0(pos_lo, pos_hi, col, draft_domain, seed_lo, seed_hi);
        const float u = (float(word >> 8) + 0.5f) * (1.0f / 16777216.0f);
        const float score = scaled - metal::precise::log(-metal::precise::log(u));
        if (bi == 0xffffffffu || score > bs || (score == bs && col < bi)) {
            bs = score;
            bi = col;
        }
    }
    const float norm = vf_s2_neumaier_sum_f(tf, tc, sum, comp, tid);
    vf_s2_argmax(tf, tu, bs, bi, tid);
    const uint pick = tu[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!(norm > 0.0f) || (as_type<uint>(norm) & 0x7f800000u) == 0x7f800000u || pick == 0xffffffffu) {
        if (tid == 0) {
            out[0] = 0u;
            out[1] = 0u;
        }
        return;
    }
    for (uint i = tid; i < nc; i += VF_S2_TPG) {
        const size_t off = size_t(i) * 3ul;
        if (cand[off + 1ul] < thr) {
            continue;
        }
        const uint col = cand[off];
        const float z = vf_s2_logit_ext(float(inp[col]), has_seen, seen, 0ul, col,
                                        presence_penalty, extra, penalty_nonzero);
        const float scaled = metal::precise::divide(z - zmax, temp);
        q_probs[col] = metal::precise::divide(metal::precise::exp(scaled), norm);
    }
    if (tid == 0) {
        out[0] = 1u;
        out[1] = pick;
    }
    )metal";
}

inline const char* rejection_verify_kernel_source() {
    return R"metal(
    #pragma clang fp reassociate(off) contract(off)
    const uint tid = thread_position_in_threadgroup.x;
    const uint sgl = thread_index_in_simdgroup;
    const uint seed_lo = params[0];
    const uint seed_hi = params[1];
    const uint pos_lo = params[2];
    const uint pos_hi = params[3];
    const float temp = as_type<float>(params[4]);
    const uint p20 = params[5];
    const uint top_k = params[6];
    const uint flags = params[7];
    const float presence_penalty = as_type<float>(params[8]);
    const uint draft_tok = meta[0];
    const uint extra = meta[1];
    const uint accept_domain = (meta[2] << 2) | 2u;
    const uint residual_domain = (meta[2] << 2) | 3u;
    const bool has_mask = (flags & 1u) != 0;
    const bool penalty_nonzero = (as_type<uint>(presence_penalty) & 0x7fffffffu) != 0u;
    const bool has_seen = (flags & 2u) != 0 && penalty_nonzero;
    const bool penalty_active = has_seen || (extra != 0xffffffffu && penalty_nonzero);
    const bool temp_bad = (as_type<uint>(temp) & 0x7f800000u) == 0x7f800000u || !(temp > 0.0f);

    threadgroup float tf[VF_S2_SGS];
    threadgroup float tc[VF_S2_SGS];
    threadgroup uint tu[VF_S2_SGS];
    threadgroup ulong tl[VF_S2_SGS];

    float m = 0.0f;
    uint best = 0xffffffffu;
    uint n = 0;
    uint bad = (temp_bad || (penalty_active && (as_type<uint>(presence_penalty) & 0x7f800000u) == 0x7f800000u))
        ? 1u : 0u;
    if constexpr ((V & 3) == 0 && V >= 8) {
        using Packed4 = typename vf_packed4<T>::type;
        const device Packed4* inp4 = reinterpret_cast<const device Packed4*>(inp);
        const uint n4 = uint(V / 4);
        for (uint c4 = tid; c4 < n4; c4 += VF_S2_TPG) {
            const Packed4 rv = inp4[c4];
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint col = c4 * 4u + j;
                if (has_mask && ((mask[col >> 5] >> (col & 31u)) & 1u) == 0) {
                    continue;
                }
                const float raw = float(rv[j]);
                if ((as_type<uint>(raw) & 0x7f800000u) == 0x7f800000u) {
                    bad = 1;
                    continue;
                }
                const float z = vf_s2_logit_ext(raw, has_seen, seen, 0ul, col,
                                                presence_penalty, extra, penalty_nonzero);
                if ((as_type<uint>(z) & 0x7f800000u) == 0x7f800000u) {
                    bad = 1;
                    continue;
                }
                n += 1;
                if (best == 0xffffffffu || z > m) {
                    m = z;
                    best = col;
                }
            }
        }
    } else {
        for (uint col = tid; col < uint(V); col += VF_S2_TPG) {
            if (has_mask && ((mask[col >> 5] >> (col & 31u)) & 1u) == 0) {
                continue;
            }
            const float raw = float(inp[col]);
            if ((as_type<uint>(raw) & 0x7f800000u) == 0x7f800000u) {
                bad = 1;
                continue;
            }
            const float z = vf_s2_logit_ext(raw, has_seen, seen, 0ul, col,
                                            presence_penalty, extra, penalty_nonzero);
            if ((as_type<uint>(z) & 0x7f800000u) == 0x7f800000u) {
                bad = 1;
                continue;
            }
            n += 1;
            if (best == 0xffffffffu || z > m) {
                m = z;
                best = col;
            }
        }
    }
    vf_s2_argmax(tf, tu, m, best, tid);
    const float zmax = tf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_n = vf_s2_sum_u(tu, n, tid);
    const uint total_bad = vf_s2_sum_u(tu, bad, tid);
    if (total_bad != 0 || total_n == 0) {
        if (tid == 0) {
            out[0] = 0u;
            out[1] = 0u;
            out[2] = 0u;
        }
        return;
    }

    threadgroup atomic_uint cand_count;
    if (tid == 0) {
        atomic_store_explicit(&cand_count, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr ((V & 3) == 0 && V >= 8) {
        using Packed4 = typename vf_packed4<T>::type;
        const device Packed4* inp4 = reinterpret_cast<const device Packed4*>(inp);
        const uint n4 = uint(V / 4);
        for (uint blk = 0; blk < n4; blk += VF_S2_TPG) {
            const uint c4 = blk + tid;
            const bool active = c4 < n4;
            Packed4 rv = Packed4(0);
            if (active) {
                rv = inp4[c4];
            }
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint col = c4 * 4u + j;
                bool keep = false;
                uint key = 0u;
                uint mass = 0u;
                if (active) {
                    const bool ok_mask = !has_mask || ((mask[col >> 5] >> (col & 31u)) & 1u) != 0;
                    if (ok_mask) {
                        const float z = vf_s2_logit_ext(float(rv[j]), has_seen, seen, 0ul, col,
                                                        presence_penalty, extra, penalty_nonzero);
                        const float scaled = metal::precise::divide(z - zmax, temp);
                        if (scaled >= -20.5f) {
                            keep = true;
                            key = vf_s2_key(z);
                            mass = uint(metal::precise::exp(scaled) * 16777216.0f + 0.5f);
                        }
                    }
                }
                const uint mask32 = uint(static_cast<uint64_t>(simd_ballot(keep)) & 0xffffffffull);
                const uint sg_cnt = popcount(mask32);
                uint sg_base = 0u;
                if (sgl == 0 && sg_cnt > 0u) {
                    sg_base = atomic_fetch_add_explicit(&cand_count, sg_cnt, memory_order_relaxed);
                }
                sg_base = simd_broadcast_first(sg_base);
                if (keep) {
                    const uint rank = popcount(mask32 & ((1u << sgl) - 1u));
                    const size_t dst = size_t(sg_base + rank) * 3ul;
                    cand[dst] = col;
                    cand[dst + 1ul] = key;
                    cand[dst + 2ul] = mass;
                }
            }
        }
    } else {
        for (uint blk = 0; blk < uint(V); blk += VF_S2_TPG) {
            const uint col = blk + tid;
            bool keep = false;
            uint key = 0u;
            uint mass = 0u;
            if (col < uint(V)) {
                const bool ok_mask = !has_mask || ((mask[col >> 5] >> (col & 31u)) & 1u) != 0;
                if (ok_mask) {
                    const float z = vf_s2_logit_ext(float(inp[col]), has_seen, seen, 0ul, col,
                                                    presence_penalty, extra, penalty_nonzero);
                    const float scaled = metal::precise::divide(z - zmax, temp);
                    if (scaled >= -20.5f) {
                        keep = true;
                        key = vf_s2_key(z);
                        mass = uint(metal::precise::exp(scaled) * 16777216.0f + 0.5f);
                    }
                }
            }
            const uint mask32 = uint(static_cast<uint64_t>(simd_ballot(keep)) & 0xffffffffull);
            const uint sg_cnt = popcount(mask32);
            uint sg_base = 0u;
            if (sgl == 0 && sg_cnt > 0u) {
                sg_base = atomic_fetch_add_explicit(&cand_count, sg_cnt, memory_order_relaxed);
            }
            sg_base = simd_broadcast_first(sg_base);
            if (keep) {
                const uint rank = popcount(mask32 & ((1u << sgl) - 1u));
                const size_t dst = size_t(sg_base + rank) * 3ul;
                cand[dst] = col;
                cand[dst + 1ul] = key;
                cand[dst + 2ul] = mass;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    const uint nc = atomic_load_explicit(&cand_count, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint top = vf_s2_key(zmax);
    uint thr = 0;
    if (top_k > 0 && top_k < total_n && top_k <= nc) {
        uint lo = 0;
        uint hi = top;
        while (lo < hi) {
            const uint mid = lo + uint((ulong(hi - lo) + 1ul) >> 1);
            uint c = 0;
            for (uint i = tid; i < nc; i += VF_S2_TPG) {
                c += uint(cand[size_t(i) * 3ul + 1ul] >= mid);
            }
            if (vf_s2_sum_u(tu, c, tid) >= top_k) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        thr = lo;
    }
    if (p20 < 1048576u) {
        ulong own = 0;
        for (uint i = tid; i < nc; i += VF_S2_TPG) {
            const size_t off = size_t(i) * 3ul;
            if (cand[off + 1ul] >= thr) {
                own += ulong(cand[off + 2ul]);
            }
        }
        const ulong target = vf_s2_sum_l(tl, own, tid) * ulong(p20);
        uint lo = thr;
        uint hi = top;
        while (lo < hi) {
            const uint mid = lo + uint((ulong(hi - lo) + 1ul) >> 1);
            ulong mass = 0;
            for (uint i = tid; i < nc; i += VF_S2_TPG) {
                const size_t off = size_t(i) * 3ul;
                if (cand[off + 1ul] >= mid) {
                    mass += ulong(cand[off + 2ul]);
                }
            }
            if (vf_s2_sum_l(tl, mass, tid) * 1048576ul >= target) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        thr = lo;
    }

    threadgroup float tg_w_draft;
    if (tid == 0) {
        tg_w_draft = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    float comp = 0.0f;
    for (uint i = tid; i < nc; i += VF_S2_TPG) {
        const size_t off = size_t(i) * 3ul;
        if (cand[off + 1ul] < thr) {
            continue;
        }
        const uint col = cand[off];
        const float z = vf_s2_logit_ext(float(inp[col]), has_seen, seen, 0ul, col,
                                        presence_penalty, extra, penalty_nonzero);
        const float scaled = metal::precise::divide(z - zmax, temp);
        const float w = metal::precise::exp(scaled);
        vf_s2_neumaier_add(sum, comp, w);
        if (col == draft_tok) {
            tg_w_draft = w;
        }
    }
    const float norm = vf_s2_neumaier_sum_f(tf, tc, sum, comp, tid);
    if (!(norm > 0.0f) || (as_type<uint>(norm) & 0x7f800000u) == 0x7f800000u) {
        if (tid == 0) {
            out[0] = 0u;
            out[1] = 0u;
            out[2] = 0u;
        }
        return;
    }
    const float p_d = (tg_w_draft > 0.0f) ? metal::precise::divide(tg_w_draft, norm) : 0.0f;
    const float q_d = (draft_tok < uint(V)) ? q_probs[draft_tok] : 0.0f;
    if ((as_type<uint>(q_d) & 0x7f800000u) == 0x7f800000u || q_d < 0.0f) {
        if (tid == 0) {
            out[0] = 0u;
            out[1] = 0u;
            out[2] = 0u;
        }
        return;
    }
    const uint acc_word = vf_s2_philox0(pos_lo, pos_hi, 0u, accept_domain, seed_lo, seed_hi);
    const float u_acc = (float(acc_word >> 8) + 0.5f) * (1.0f / 16777216.0f);
    const bool accepted = (q_d > 0.0f) && (p_d > 0.0f) &&
                          ((p_d >= q_d) || (u_acc * q_d < p_d));
    if (accepted) {
        if (tid == 0) {
            out[0] = 1u;
            out[1] = 1u;
            out[2] = draft_tok;
        }
        return;
    }

    float res_bs = 0.0f;
    uint res_bi = 0xffffffffu;
    float fb_bs = 0.0f;
    uint fb_bi = 0xffffffffu;
    uint q_bad = 0u;
    for (uint i = tid; i < nc; i += VF_S2_TPG) {
        const size_t off = size_t(i) * 3ul;
        if (cand[off + 1ul] < thr) {
            continue;
        }
        const uint col = cand[off];
        const float z = vf_s2_logit_ext(float(inp[col]), has_seen, seen, 0ul, col,
                                        presence_penalty, extra, penalty_nonzero);
        const float scaled = metal::precise::divide(z - zmax, temp);
        const float p_i = metal::precise::divide(metal::precise::exp(scaled), norm);
        const float q_i = q_probs[col];
        if ((as_type<uint>(q_i) & 0x7f800000u) == 0x7f800000u || q_i < 0.0f) {
            q_bad = 1u;
            continue;
        }
        const uint word = vf_s2_philox0(pos_lo, pos_hi, col, residual_domain, seed_lo, seed_hi);
        const float u = (float(word >> 8) + 0.5f) * (1.0f / 16777216.0f);
        const float gumbel = -metal::precise::log(-metal::precise::log(u));
        const float res = p_i - q_i;
        if (res > 0.0f) {
            const float r_score = metal::precise::log(res) + gumbel;
            if (res_bi == 0xffffffffu || r_score > res_bs || (r_score == res_bs && col < res_bi)) {
                res_bs = r_score;
                res_bi = col;
            }
        }
        if (p_i > 0.0f) {
            const float fb_score = metal::precise::log(p_i) + gumbel;
            if (fb_bi == 0xffffffffu || fb_score > fb_bs || (fb_score == fb_bs && col < fb_bi)) {
                fb_bs = fb_score;
                fb_bi = col;
            }
        }
    }
    const uint total_q_bad = vf_s2_sum_u(tu, q_bad, tid);
    if (total_q_bad != 0u) {
        if (tid == 0) {
            out[0] = 0u;
            out[1] = 0u;
            out[2] = 0u;
        }
        return;
    }
    vf_s2_argmax(tf, tu, res_bs, res_bi, tid);
    uint pick = tu[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (pick == 0xffffffffu) {
        vf_s2_argmax(tf, tu, fb_bs, fb_bi, tid);
        pick = tu[0];
    }
    if (tid == 0) {
        if (pick == 0xffffffffu) {
            out[0] = 0u;
            out[1] = 0u;
            out[2] = 0u;
        } else {
            out[0] = 1u;
            out[1] = 0u;
            out[2] = pick;
        }
    }
    )metal";
}

inline const char* kernel_v2_source() {
    return R"metal(
    #pragma clang fp reassociate(off) contract(off)
    const uint lane = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sgl = thread_index_in_simdgroup;
    const size_t base = size_t(lane) * size_t(V);
    const size_t mbase = size_t(lane) * size_t(W);
    const size_t sbase = size_t(lane) * size_t(SW);
    const size_t cbase = size_t(lane) * size_t(V) * 3ul;
    const uint seed_lo = params[lane * 10 + 0];
    const uint seed_hi = params[lane * 10 + 1];
    const uint pos_lo = params[lane * 10 + 2];
    const uint pos_hi = params[lane * 10 + 3];
    const float temp = as_type<float>(params[lane * 10 + 4]);
    const uint p20 = params[lane * 10 + 5];
    const uint top_k = params[lane * 10 + 6];
    const uint flags = params[lane * 10 + 7];
    const float presence_penalty = as_type<float>(params[lane * 10 + 8]);
    const bool has_mask = (flags & 1u) != 0;
    const bool penalty_nonzero = (as_type<uint>(presence_penalty) & 0x7fffffffu) != 0u;
    const bool has_seen = (flags & 2u) != 0 && penalty_nonzero;

    threadgroup float tf[VF_S2_SGS];
    threadgroup uint tu[VF_S2_SGS];
    threadgroup ulong tl[VF_S2_SGS];

    float m = 0.0f;
    uint best = 0xffffffffu;
    uint n = 0;
    uint bad = (has_seen && (as_type<uint>(presence_penalty) & 0x7f800000u) == 0x7f800000u) ? 1u : 0u;
    if constexpr ((V & 3) == 0 && V >= 8) {
        using Packed4 = typename vf_packed4<T>::type;
        const device Packed4* inp4 = reinterpret_cast<const device Packed4*>(inp + base);
        const uint n4 = uint(V / 4);
        for (uint c4 = tid; c4 < n4; c4 += VF_S2_TPG) {
            const Packed4 rv = inp4[c4];
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint col = c4 * 4u + j;
                if (has_mask && ((mask[mbase + (col >> 5)] >> (col & 31u)) & 1u) == 0) {
                    continue;
                }
                const float raw = float(rv[j]);
                if ((as_type<uint>(raw) & 0x7f800000u) == 0x7f800000u) {
                    bad = 1;
                    continue;
                }
                const float z = vf_s2_logit(raw, has_seen, seen, sbase, col, presence_penalty);
                if ((as_type<uint>(z) & 0x7f800000u) == 0x7f800000u) {
                    bad = 1;
                    continue;
                }
                n += 1;
                if (best == 0xffffffffu || z > m) {
                    m = z;
                    best = col;
                }
            }
        }
    } else {
        for (uint col = tid; col < uint(V); col += VF_S2_TPG) {
            if (has_mask && ((mask[mbase + (col >> 5)] >> (col & 31u)) & 1u) == 0) {
                continue;
            }
            const float raw = float(inp[base + col]);
            if ((as_type<uint>(raw) & 0x7f800000u) == 0x7f800000u) {
                bad = 1;
                continue;
            }
            const float z = vf_s2_logit(raw, has_seen, seen, sbase, col, presence_penalty);
            if ((as_type<uint>(z) & 0x7f800000u) == 0x7f800000u) {
                bad = 1;
                continue;
            }
            n += 1;
            if (best == 0xffffffffu || z > m) {
                m = z;
                best = col;
            }
        }
    }
    vf_s2_argmax(tf, tu, m, best, tid);
    const float zmax = tf[0];
    const uint arg = tu[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_n = vf_s2_sum_u(tu, n, tid);
    const uint total_bad = vf_s2_sum_u(tu, bad, tid);
    if (total_bad != 0 || total_n == 0) {
        if (tid == 0) {
            out[2 * lane] = 0u;
            out[2 * lane + 1] = 0u;
        }
        return;
    }
    if (!(temp > 0.0f)) {
        if (tid == 0) {
            out[2 * lane] = 1u;
            out[2 * lane + 1] = arg;
        }
        return;
    }

    // Compact allowed tokens with (z - zmax) / T >= -20.5 into (col, key, mass) triples so
    // top-k and top-p bisections avoid random logit reloads and repeated precise exp calls.
    threadgroup atomic_uint cand_count;
    if (tid == 0) {
        atomic_store_explicit(&cand_count, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr ((V & 3) == 0 && V >= 8) {
        using Packed4 = typename vf_packed4<T>::type;
        const device Packed4* inp4 = reinterpret_cast<const device Packed4*>(inp + base);
        const uint n4 = uint(V / 4);
        for (uint blk = 0; blk < n4; blk += VF_S2_TPG) {
            const uint c4 = blk + tid;
            const bool active = c4 < n4;
            Packed4 rv = Packed4(0);
            if (active) {
                rv = inp4[c4];
            }
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint col = c4 * 4u + j;
                bool keep = false;
                uint key = 0u;
                uint mass = 0u;
                if (active) {
                    const bool ok_mask = !has_mask || ((mask[mbase + (col >> 5)] >> (col & 31u)) & 1u) != 0;
                    if (ok_mask) {
                        const float z = vf_s2_logit(float(rv[j]), has_seen, seen, sbase, col, presence_penalty);
                        const float scaled = metal::precise::divide(z - zmax, temp);
                        if (scaled >= -20.5f) {
                            keep = true;
                            key = vf_s2_key(z);
                            mass = uint(metal::precise::exp(scaled) * 16777216.0f + 0.5f);
                        }
                    }
                }
                const uint mask32 = uint(static_cast<uint64_t>(simd_ballot(keep)) & 0xffffffffull);
                const uint sg_cnt = popcount(mask32);
                uint sg_base = 0u;
                if (sgl == 0 && sg_cnt > 0u) {
                    sg_base = atomic_fetch_add_explicit(&cand_count, sg_cnt, memory_order_relaxed);
                }
                sg_base = simd_broadcast_first(sg_base);
                if (keep) {
                    const uint rank = popcount(mask32 & ((1u << sgl) - 1u));
                    const size_t dst = cbase + size_t(sg_base + rank) * 3ul;
                    cand[dst] = col;
                    cand[dst + 1ul] = key;
                    cand[dst + 2ul] = mass;
                }
            }
        }
    } else {
        for (uint blk = 0; blk < uint(V); blk += VF_S2_TPG) {
            const uint col = blk + tid;
            bool keep = false;
            uint key = 0u;
            uint mass = 0u;
            if (col < uint(V)) {
                const bool ok_mask = !has_mask || ((mask[mbase + (col >> 5)] >> (col & 31u)) & 1u) != 0;
                if (ok_mask) {
                    const float z = vf_s2_logit(float(inp[base + col]), has_seen, seen, sbase, col, presence_penalty);
                    const float scaled = metal::precise::divide(z - zmax, temp);
                    if (scaled >= -20.5f) {
                        keep = true;
                        key = vf_s2_key(z);
                        mass = uint(metal::precise::exp(scaled) * 16777216.0f + 0.5f);
                    }
                }
            }
            const uint mask32 = uint(static_cast<uint64_t>(simd_ballot(keep)) & 0xffffffffull);
            const uint sg_cnt = popcount(mask32);
            uint sg_base = 0u;
            if (sgl == 0 && sg_cnt > 0u) {
                sg_base = atomic_fetch_add_explicit(&cand_count, sg_cnt, memory_order_relaxed);
            }
            sg_base = simd_broadcast_first(sg_base);
            if (keep) {
                const uint rank = popcount(mask32 & ((1u << sgl) - 1u));
                const size_t dst = cbase + size_t(sg_base + rank) * 3ul;
                cand[dst] = col;
                cand[dst + 1ul] = key;
                cand[dst + 2ul] = mass;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    const uint nc = atomic_load_explicit(&cand_count, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint top = vf_s2_key(zmax);
    uint thr = 0;
    if (top_k > 0 && top_k < total_n && top_k <= nc) {
        uint lo = 0;
        uint hi = top;
        while (lo < hi) {
            const uint mid = lo + uint((ulong(hi - lo) + 1ul) >> 1);
            uint c = 0;
            for (uint i = tid; i < nc; i += VF_S2_TPG) {
                c += uint(cand[cbase + size_t(i) * 3ul + 1ul] >= mid);
            }
            if (vf_s2_sum_u(tu, c, tid) >= top_k) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        thr = lo;
    }
    if (p20 < 1048576u) {
        ulong own = 0;
        for (uint i = tid; i < nc; i += VF_S2_TPG) {
            const size_t off = cbase + size_t(i) * 3ul;
            if (cand[off + 1ul] >= thr) {
                own += ulong(cand[off + 2ul]);
            }
        }
        const ulong target = vf_s2_sum_l(tl, own, tid) * ulong(p20);
        uint lo = thr;
        uint hi = top;
        while (lo < hi) {
            const uint mid = lo + uint((ulong(hi - lo) + 1ul) >> 1);
            ulong mass = 0;
            for (uint i = tid; i < nc; i += VF_S2_TPG) {
                const size_t off = cbase + size_t(i) * 3ul;
                if (cand[off + 1ul] >= mid) {
                    mass += ulong(cand[off + 2ul]);
                }
            }
            if (vf_s2_sum_l(tl, mass, tid) * 1048576ul >= target) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        thr = lo;
    }

    float bs = 0.0f;
    uint bi = 0xffffffffu;
    for (uint i = tid; i < nc; i += VF_S2_TPG) {
        const size_t off = cbase + size_t(i) * 3ul;
        if (cand[off + 1ul] < thr) {
            continue;
        }
        const uint col = cand[off];
        const float z = vf_s2_logit(float(inp[base + col]), has_seen, seen, sbase, col, presence_penalty);
        const uint word = vf_s2_philox0(pos_lo, pos_hi, col, 0u, seed_lo, seed_hi);
        const float u = (float(word >> 8) + 0.5f) * (1.0f / 16777216.0f);
        const float score = metal::precise::divide(z - zmax, temp) - metal::precise::log(-metal::precise::log(u));
        if (bi == 0xffffffffu || score > bs || (score == bs && col < bi)) {
            bs = score;
            bi = col;
        }
    }
    vf_s2_argmax(tf, tu, bs, bi, tid);
    if (tid == 0) {
        out[2 * lane] = 1u;
        out[2 * lane + 1] = tu[0];
    }
    )metal";
}
} // namespace detail

// Device readout of `scores` ([lanes, V] or [V]) with one Params per lane, optional
// `mask_words` of lanes * ceil(V / 32) words when any lane sets flag_mask, and optional
// `seen_words` of lanes * ceil(V / 32) words when any lane sets flag_seen. Returns [lanes, 2]
// uint32 {ok, token}. Off the GPU the host reference runs on an FP32 copy.
inline mlx::core::array sample_readout(const mlx::core::array& scores, std::span<const Params> params,
                                       std::span<const uint32_t> mask_words,
                                       std::span<const uint32_t> seen_words = {}) {
    namespace mx = mlx::core;
    const int vocab = scores.shape(-1);
    const int lanes = vocab > 0 ? static_cast<int>(scores.size()) / vocab : 0;
    if (lanes < 1 || static_cast<size_t>(lanes) != params.size()) {
        throw std::invalid_argument("sampling readout needs one parameter block per lane");
    }
    const int words = (vocab + 31) / 32;
    const bool any_mask = std::any_of(params.begin(), params.end(),
                                      [](const Params& p) { return (p.flags & flag_mask) != 0; });
    if (any_mask && mask_words.size() != static_cast<size_t>(lanes) * words) {
        throw std::invalid_argument("sampling mask has the wrong number of words");
    }
    const bool any_seen = std::any_of(params.begin(), params.end(),
                                      [](const Params& p) { return (p.flags & flag_seen) != 0; });
    if (any_seen && seen_words.size() != static_cast<size_t>(lanes) * words) {
        throw std::invalid_argument("sampling seen bitmap has the wrong number of words");
    }
    const bool device = mx::default_device() == mx::Device::gpu &&
        (scores.dtype() == mx::float32 || scores.dtype() == mx::bfloat16 || scores.dtype() == mx::float16);
    if (!device) {
        auto host = mx::astype(mx::reshape(scores, {lanes, vocab}), mx::float32);
        mx::eval(host);
        const float* rows = host.data<float>();
        std::vector<uint32_t> result(2 * lanes);
        for (int lane = 0; lane < lanes; ++lane) {
            const auto lane_mask = any_mask ? mask_words.subspan(static_cast<size_t>(lane) * words, words)
                                            : std::span<const uint32_t>{};
            const auto lane_seen = any_seen ? seen_words.subspan(static_cast<size_t>(lane) * words, words)
                                            : std::span<const uint32_t>{};
            const auto token = reference_sample({rows + static_cast<size_t>(lane) * vocab, static_cast<size_t>(vocab)},
                                                params[lane], lane_mask, lane_seen);
            result[2 * lane] = token ? 1u : 0u;
            result[2 * lane + 1] = token.value_or(0u);
        }
        return mx::array(result.data(), {lanes, 2}, mx::uint32);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_sampling_readout", {"inp", "mask", "seen", "params"}, {"out", "cand"}, detail::kernel_source(),
        detail::kernel_header());
    static const auto kernel_v2 = vf::metal_kernel(
        "vf_sampling_readout_v2", {"inp", "mask", "seen", "params"}, {"out", "cand"},
        detail::kernel_v2_source(), detail::kernel_v2_header());
    auto flat = mx::reshape(scores, {lanes, vocab});
    if (!flat.flags().row_contiguous) {
        flat = mx::contiguous(flat);
    }
    std::vector<uint32_t> param_words(10 * lanes);
    std::memcpy(param_words.data(), params.data(), sizeof(Params) * static_cast<size_t>(lanes));
    const int mask_width = any_mask ? words : 1;
    const int seen_width = any_seen ? words : 1;
    auto mask = any_mask ? mx::array(mask_words.data(), {lanes, words}, mx::uint32)
                         : mx::zeros({lanes, 1}, mx::uint32);
    auto seen = any_seen ? mx::array(seen_words.data(), {lanes, words}, mx::uint32)
                         : mx::zeros({lanes, 1}, mx::uint32);
    auto param_arr = mx::array(param_words.data(), {lanes, 10}, mx::uint32);
    static const bool v2_launchable = vf::launches("sampling_readout_v2", [&] {
        auto probe_inp = mx::zeros({1, 8}, mx::float32);
        auto probe_zero = mx::zeros({1, 1}, mx::uint32);
        auto probe_params = mx::zeros({1, 10}, mx::uint32);
        auto probe_out = kernel_v2({probe_inp, probe_zero, probe_zero, probe_params}, {{1, 2}, {8}},
                                   {mx::uint32, mx::uint32}, {detail::threads_v2, 1, 1},
                                   {detail::threads_v2, 1, 1},
                                   {{"T", mx::float32}, {"V", 8}, {"W", 1}, {"SW", 1}},
                                   std::nullopt, false, {})[0];
        mx::eval(probe_out);
    });
    if (v2_enabled() && v2_launchable) {
        const bool all_greedy = std::all_of(params.begin(), params.end(),
                                            [](const Params& p) { return !(p.temperature > 0.0f); });
        // Keep dummy candidate scratch at least 8 elements so MLX binds a device pointer.
        const mx::Shape cand_shape = all_greedy ? mx::Shape{8} : mx::Shape{lanes, vocab, 3};
        v2_calls.fetch_add(1, std::memory_order_relaxed);
        return kernel_v2({flat, mask, seen, param_arr}, {{lanes, 2}, cand_shape},
                         {mx::uint32, mx::uint32}, {detail::threads_v2, lanes, 1},
                         {detail::threads_v2, 1, 1},
                         {{"T", flat.dtype()}, {"V", vocab}, {"W", mask_width}, {"SW", seen_width}},
                         std::nullopt, false, {})[0];
    }
    // `cand` is per-lane scratch for the candidate list (never read back).
    return kernel({flat, mask, seen, param_arr}, {{lanes, 2}, {lanes, vocab}},
                  {mx::uint32, mx::uint32}, {detail::threads, lanes, 1}, {detail::threads, 1, 1},
                  {{"V", vocab}, {"W", mask_width}, {"SW", seen_width}}, std::nullopt, false, {})[0];
}

// One-lane readout in place of `read_text_scores`: draws the token on the device, fills a
// health record when the call context has one and copies the FP32 row when `logits` is
// non-empty. `eval` materializes the readout together with the caller's pending roots.
template <class Eval>
inline uint32_t read_sampled(const mlx::core::array& scores, const Params& params,
                             std::span<const uint32_t> mask_words, std::span<const uint32_t> seen_words,
                             std::span<float> logits, Eval&& eval) {
    namespace mx = mlx::core;
    const auto& context = precision::current();
    if (context.scores) {
        *context.scores = scores;
    }
    auto readout = sample_readout(scores, {&params, 1}, mask_words, seen_words);
    std::optional<mx::array> host;
    if (!logits.empty()) {
        host = mx::astype(scores, mx::float32);
    }
    if (context.health) {
        auto health = health_arrays(scores);
        if (host) {
            eval(readout, *host, health.top1, health.margin, health.lse, health.finite);
        } else {
            eval(readout, health.top1, health.margin, health.lse, health.finite);
        }
        store_health(health, context.health, context.health_lanes);
    } else if (host) {
        eval(readout, *host);
    } else {
        eval(readout);
    }
    if (host) {
        std::copy_n(host->data<float>(), logits.size(), logits.data());
    }
    const auto* words = readout.data<uint32_t>();
    if (!words[0]) {
        throw std::runtime_error((params.flags & flag_mask) ? "sampling found no finite allowed token"
                                                            : "non-finite text logits");
    }
    return words[1];
}

struct SampleDraftResult {
    mlx::core::array readout;  // [1, 2] uint32 {ok, draft_token}
    mlx::core::array q_probs;  // [V] float32 normalized draft distribution
};

// Draw a sampled draft token from `scores` ([1, V] or [V]) using the step draft domain and return
// both the [1, 2] uint32 readout and the normalized FP32 draft probability vector q_probs.
inline SampleDraftResult sample_draft_probs(const mlx::core::array& scores, const Params& params,
                                            std::span<const uint32_t> mask_words = {},
                                            std::span<const uint32_t> seen_words = {},
                                            uint32_t extra_seen = no_extra_seen,
                                            uint32_t step_index = 0) {
    namespace mx = mlx::core;
    const int vocab = scores.shape(-1);
    const int lanes = vocab > 0 ? static_cast<int>(scores.size()) / vocab : 0;
    if (lanes != 1 || vocab < 1) {
        throw std::invalid_argument("sampled draft readout requires a single vocabulary row");
    }
    const int words = (vocab + 31) / 32;
    const bool has_mask = (params.flags & flag_mask) != 0;
    if (has_mask && mask_words.size() != static_cast<size_t>(words)) {
        throw std::invalid_argument("sampling mask has the wrong number of words");
    }
    const bool has_seen = (params.flags & flag_seen) != 0;
    if (has_seen && seen_words.size() != static_cast<size_t>(words)) {
        throw std::invalid_argument("sampling seen bitmap has the wrong number of words");
    }
    const bool device = mx::default_device() == mx::Device::gpu &&
        (scores.dtype() == mx::float32 || scores.dtype() == mx::bfloat16 || scores.dtype() == mx::float16);
    if (!device) {
        auto host = mx::astype(mx::reshape(scores, {vocab}), mx::float32);
        mx::eval(host);
        std::vector<float> q_probs;
        const auto token = reference_sample_draft_probs(
            {host.data<float>(), static_cast<size_t>(vocab)}, params,
            has_mask ? mask_words : std::span<const uint32_t>{},
            has_seen ? seen_words : std::span<const uint32_t>{}, q_probs, extra_seen, step_index);
        const uint32_t out_words[2] = {token ? 1u : 0u, token.value_or(0u)};
        return {mx::array(out_words, {1, 2}, mx::uint32),
                mx::array(q_probs.data(), {vocab}, mx::float32)};
    }
    static const auto kernel = vf::metal_kernel(
        "vf_sampling_draft_probs", {"inp", "mask", "seen", "params", "meta"},
        {"out", "q_probs", "cand"}, detail::draft_probs_kernel_source(), detail::kernel_v2_header());
    auto flat = mx::reshape(scores, {1, vocab});
    if (!flat.flags().row_contiguous) {
        flat = mx::contiguous(flat);
    }
    uint32_t param_words[10];
    std::memcpy(param_words, &params, sizeof(Params));
    const uint32_t meta_words[2] = {extra_seen, step_index};
    const int mask_width = has_mask ? words : 1;
    const int seen_width = has_seen ? words : 1;
    auto mask = has_mask ? mx::array(mask_words.data(), {1, words}, mx::uint32)
                         : mx::zeros({1, 1}, mx::uint32);
    auto seen = has_seen ? mx::array(seen_words.data(), {1, words}, mx::uint32)
                         : mx::zeros({1, 1}, mx::uint32);
    auto param_arr = mx::array(param_words, {1, 10}, mx::uint32);
    auto meta_arr = mx::array(meta_words, {2}, mx::uint32);
    auto outputs = kernel({flat, mask, seen, param_arr, meta_arr},
                          {{1, 2}, {vocab}, {vocab, 3}},
                          {mx::uint32, mx::float32, mx::uint32},
                          {detail::threads_v2, 1, 1}, {detail::threads_v2, 1, 1},
                          {{"T", flat.dtype()}, {"V", vocab}, {"W", mask_width}, {"SW", seen_width}},
                          std::nullopt, false, {});
    return {std::move(outputs[0]), std::move(outputs[1])};
}

// Verify row 0 logits against cached draft distribution `q_probs` ([V] FP32) and `draft_token`.
// Returns [1, 3] uint32 {ok, accepted, token}.
inline mlx::core::array rejection_verify_row0(const mlx::core::array& scores,
                                              const mlx::core::array& q_probs,
                                              uint32_t draft_token, const Params& params,
                                              std::span<const uint32_t> mask_words = {},
                                              std::span<const uint32_t> seen_words = {},
                                              uint32_t extra_seen = no_extra_seen,
                                              uint32_t step_index = 0) {
    namespace mx = mlx::core;
    const int vocab = scores.shape(-1);
    const int lanes = vocab > 0 ? static_cast<int>(scores.size()) / vocab : 0;
    if (lanes != 1 || vocab < 1) {
        throw std::invalid_argument("rejection verification requires a single vocabulary row");
    }
    if (q_probs.ndim() != 1 || q_probs.shape(0) != vocab || q_probs.dtype() != mx::float32) {
        throw std::invalid_argument("rejection verification requires [V] float32 draft probabilities");
    }
    const int words = (vocab + 31) / 32;
    const bool has_mask = (params.flags & flag_mask) != 0;
    if (has_mask && mask_words.size() != static_cast<size_t>(words)) {
        throw std::invalid_argument("sampling mask has the wrong number of words");
    }
    const bool has_seen = (params.flags & flag_seen) != 0;
    if (has_seen && seen_words.size() != static_cast<size_t>(words)) {
        throw std::invalid_argument("sampling seen bitmap has the wrong number of words");
    }
    const bool device = mx::default_device() == mx::Device::gpu &&
        (scores.dtype() == mx::float32 || scores.dtype() == mx::bfloat16 || scores.dtype() == mx::float16);
    if (!device) {
        auto host_scores = mx::astype(mx::reshape(scores, {vocab}), mx::float32);
        auto host_q = mx::contiguous(q_probs);
        mx::eval(host_scores, host_q);
        const auto res = reference_rejection_verify_row0(
            {host_scores.data<float>(), static_cast<size_t>(vocab)},
            {host_q.data<float>(), static_cast<size_t>(vocab)},
            draft_token, params,
            has_mask ? mask_words : std::span<const uint32_t>{},
            has_seen ? seen_words : std::span<const uint32_t>{}, extra_seen, step_index);
        const uint32_t out_words[3] = {res.ok ? 1u : 0u, res.accepted ? 1u : 0u, res.token};
        return mx::array(out_words, {1, 3}, mx::uint32);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_sampling_rejection_verify_row0",
        {"inp", "q_probs", "mask", "seen", "params", "meta"},
        {"out", "cand"}, detail::rejection_verify_kernel_source(), detail::kernel_v2_header());
    auto flat = mx::reshape(scores, {1, vocab});
    if (!flat.flags().row_contiguous) {
        flat = mx::contiguous(flat);
    }
    auto q_flat = q_probs.flags().row_contiguous ? q_probs : mx::contiguous(q_probs);
    uint32_t param_words[10];
    std::memcpy(param_words, &params, sizeof(Params));
    const uint32_t meta_words[3] = {draft_token, extra_seen, step_index};
    const int mask_width = has_mask ? words : 1;
    const int seen_width = has_seen ? words : 1;
    auto mask = has_mask ? mx::array(mask_words.data(), {1, words}, mx::uint32)
                         : mx::zeros({1, 1}, mx::uint32);
    auto seen = has_seen ? mx::array(seen_words.data(), {1, words}, mx::uint32)
                         : mx::zeros({1, 1}, mx::uint32);
    auto param_arr = mx::array(param_words, {1, 10}, mx::uint32);
    auto meta_arr = mx::array(meta_words, {3}, mx::uint32);
    return kernel({flat, q_flat, mask, seen, param_arr, meta_arr},
                  {{1, 3}, {vocab, 3}}, {mx::uint32, mx::uint32},
                  {detail::threads_v2, 1, 1}, {detail::threads_v2, 1, 1},
                  {{"T", flat.dtype()}, {"V", vocab}, {"W", mask_width}, {"SW", seen_width}},
                  std::nullopt, false, {})[0];
}
} // namespace vf::sampling
