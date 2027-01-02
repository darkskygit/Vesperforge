// Lossless rejection-sampling MTP verification suite on GPU.
//
// Verifies four statistical scenarios (vanilla, top-k + top-p, presence penalty with row-1
// seen update, and grammar masks with out-of-mask draft mass), 4-domain Philox independence,
// deterministic multi-step rollouts, and atomic rollback on stop tokens and non-finite logits.

#define main flash_batch_mtp_main
#include "native_flash_batch_mtp.cpp"
#undef main

#include "sampling_readout.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" void vf_text_session_set_stops(void* session, const uint32_t* ids, size_t count) noexcept;
extern "C" int vf_text_mtp_draft_sampled(void* session, uint32_t token,
                                         const vf::sampling::Params* sample,
                                         const uint32_t* mask, size_t mask_words,
                                         const uint32_t* seen, size_t seen_words,
                                         uint32_t* draft, char* error, size_t capacity) noexcept;
extern "C" int vf_text_verify_mtp2_sampled(void* session, uint32_t tok0, uint32_t draft1, int32_t position,
                                           uint32_t max_rows, const vf::sampling::Params* sample,
                                           const uint32_t* seen0, size_t seen0_words,
                                           const vf::GreedyGrammarOracle* grammar, uint32_t plan,
                                           vf::MtpStep* step, char* error, size_t capacity) noexcept;

namespace {
namespace sampling = vf::sampling;

uint32_t q20(float top_p) {
    if (!(top_p < 1.0f)) {
        return sampling::top_p_one;
    }
    return std::clamp(static_cast<uint32_t>(std::lround(top_p * 1048576.0f)), 1u, sampling::top_p_one);
}

// Wilson-Hilferty upper-tail chi-squared threshold at p = 1e-4 (z = 3.719016485).
double chi2_threshold_1e4(int df) {
    if (df <= 0) return 0.0;
    if (df == 1) return 15.1367;
    if (df == 2) return 18.4207;
    const double d = static_cast<double>(df);
    const double z = 3.7190164854556808;
    const double term = 1.0 - 2.0 / (9.0 * d) + z * std::sqrt(2.0 / (9.0 * d));
    return d * term * term * term;
}

struct DistStats {
    double tvd = 0.0;
    double chi2 = 0.0;
    int df = 0;
    uint64_t illegal = 0;
};

DistStats evaluate_distribution(const std::vector<uint64_t>& counts, const std::vector<float>& expected) {
    DistStats s;
    const uint64_t total = std::accumulate(counts.begin(), counts.end(), uint64_t{0});
    if (total == 0) {
        throw std::runtime_error("empty sample histogram");
    }
    const double inv_n = 1.0 / static_cast<double>(total);
    double l1 = 0.0;
    double tail_obs = 0.0;
    double tail_exp = 0.0;
    int bins = 0;
    for (size_t i = 0; i < counts.size(); ++i) {
        const double p = static_cast<double>(expected[i]);
        if (p <= 0.0) {
            s.illegal += counts[i];
            l1 += static_cast<double>(counts[i]) * inv_n;
            continue;
        }
        const double phat = static_cast<double>(counts[i]) * inv_n;
        l1 += std::fabs(phat - p);
        const double exp_c = p * static_cast<double>(total);
        if (exp_c >= 5.0) {
            const double diff = static_cast<double>(counts[i]) - exp_c;
            s.chi2 += (diff * diff) / exp_c;
            ++bins;
        } else {
            tail_obs += static_cast<double>(counts[i]);
            tail_exp += exp_c;
        }
    }
    if (tail_exp >= 5.0) {
        const double diff = tail_obs - tail_exp;
        s.chi2 += (diff * diff) / tail_exp;
        ++bins;
    }
    s.tvd = 0.5 * l1;
    s.df = std::max(1, bins - 1);
    return s;
}

double exact_tvd(const std::vector<float>& p, const std::vector<float>& q) {
    double l1 = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        l1 += std::fabs(static_cast<double>(p[i]) - static_cast<double>(q[i]));
    }
    return 0.5 * l1;
}

void require_stat_pass(const std::string& label, const DistStats& s) {
    const double limit = chi2_threshold_1e4(s.df);
    if (s.illegal != 0) {
        throw std::runtime_error(label + ": emitted illegal token count = " + std::to_string(s.illegal));
    }
    if (!(s.tvd < 0.008)) {
        throw std::runtime_error(label + ": TVD too large = " + std::to_string(s.tvd));
    }
    if (!(s.chi2 < limit)) {
        throw std::runtime_error(label + ": chi2 " + std::to_string(s.chi2) +
                                 " exceeded threshold " + std::to_string(limit) +
                                 " (df=" + std::to_string(s.df) + ")");
    }
}

void run_statistical_suite() {
    constexpr int V = 64;
    constexpr int W = (V + 31) / 32;
    constexpr uint64_t N = 100000;
    constexpr uint64_t BATCH = 500;

    std::mt19937_64 rng(0x51a71571c0de1234ull);
    std::normal_distribution<float> norm(0.0f, 2.2f);
    std::vector<float> target0_host(V), target1_host(V), draft_host(V);
    for (int i = 0; i < V; ++i) {
        target0_host[i] = norm(rng);
        target1_host[i] = 0.75f * target0_host[i] + 0.65f * norm(rng);
    }
    // Inject non-constant bias so TVD(p0, q) is around 0.30 to 0.45 across all scenarios.
    for (int i = 0; i < V; ++i) {
        const float bias = 1.35f * std::sin(static_cast<float>(i) * 1.7f + 0.3f);
        draft_host[i] = target0_host[i] + bias;
    }

    auto make_arr = [](const std::vector<float>& v) {
        return mx::array(v.data(), {1, V}, mx::float32);
    };
    const auto target0_arr = make_arr(target0_host);
    const auto target1_arr = make_arr(target1_host);

    struct Scenario {
        const char* name;
        float temp;
        uint32_t top_k;
        float top_p;
        float penalty;
        bool use_seen;
        bool use_masks;
    };
    const std::array<Scenario, 4> scenarios{{
        {"vanilla", 0.8f, 0u, 1.0f, 0.0f, false, false},
        {"topk_topp", 1.1f, 12u, 0.85f, 0.0f, false, false},
        {"presence_penalty", 0.9f, 0u, 1.0f, 1.5f, true, false},
        {"grammar_masks", 0.85f, 0u, 1.0f, 0.0f, false, true},
    }};

    for (size_t si = 0; si < scenarios.size(); ++si) {
        const auto& sc = scenarios[si];
        std::vector<float> sc_draft = draft_host;
        std::vector<uint32_t> mask0(W, 0xffffffffu);
        std::vector<uint32_t> mask1(W, 0xffffffffu);
        std::vector<uint32_t> draft_mask(W, 0xffffffffu);
        if (sc.use_masks) {
            // Forbid even tokens in mask0 and forbid upper half in mask1.
            // Tune even-token draft boost so q puts 45% to 55% mass on mask0-forbidden tokens.
            mask0.assign(W, 0u);
            mask1.assign(W, 0u);
            for (int i = 0; i < V; ++i) {
                if ((i & 1) == 1) mask0[i >> 5] |= 1u << (i & 31);
                if (i < 40) mask1[i >> 5] |= 1u << (i & 31);
            }
            float boost = 0.0f;
            for (int iter = 0; iter < 16; ++iter) {
                double even_w = 0.0, odd_w = 0.0;
                for (int i = 0; i < V; ++i) {
                    const float z = target0_host[i] + ((i & 1) == 0 ? boost : 0.0f);
                    const double w = std::exp(static_cast<double>(z) / static_cast<double>(sc.temp));
                    if ((i & 1) == 0) even_w += w;
                    else odd_w += w;
                }
                const double frac = even_w / (even_w + odd_w);
                if (frac >= 0.45 && frac <= 0.55) break;
                boost += (frac < 0.45) ? 0.35f : -0.35f;
            }
            for (int i = 0; i < V; ++i) {
                sc_draft[i] = target0_host[i] + ((i & 1) == 0 ? boost : 0.0f);
            }
        }
        std::vector<uint32_t> seen0(W, 0u);
        if (sc.use_seen) {
            // Mark several high-logit tokens as already seen.
            std::vector<int> order(V);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return target0_host[a] > target0_host[b];
            });
            // Keep the top token unseen in seen0 so accepting it flips its seen bit in row 1.
            for (int k = 1; k < 5; ++k) {
                const int tok = order[k];
                seen0[tok >> 5] |= 1u << (tok & 31);
            }
        }

        sampling::Params base{};
        base.seed = 0x1000000000000001ull + si * 1009ull;
        base.temperature = sc.temp;
        base.top_p_q20 = q20(sc.top_p);
        base.top_k = sc.top_k;
        base.flags = (sc.use_masks ? sampling::flag_mask : 0u) | (sc.use_seen ? sampling::flag_seen : 0u);
        base.presence_penalty = sc.penalty;

        sampling::Params draft_base = base;
        if (sc.use_masks) {
            // Deliberately let draft ignore mask0 so q places >40% mass on mask0-forbidden tokens.
            draft_base.flags &= ~sampling::flag_mask;
        }

        std::vector<float> p0_exact, q_exact;
        if (!sampling::reference_distribution(
                target0_host, base, sc.use_masks ? std::span<const uint32_t>(mask0) : std::span<const uint32_t>{},
                sc.use_seen ? std::span<const uint32_t>(seen0) : std::span<const uint32_t>{}, p0_exact)) {
            throw std::runtime_error("failed to compute reference p0");
        }
        if (!sampling::reference_distribution(
                sc_draft, draft_base, {},
                sc.use_seen ? std::span<const uint32_t>(seen0) : std::span<const uint32_t>{}, q_exact)) {
            throw std::runtime_error("failed to compute reference q");
        }
        if (sc.use_masks) {
            double forbidden_mass = 0.0;
            for (int i = 0; i < V; ++i) {
                if (((mask0[i >> 5] >> (i & 31)) & 1u) == 0u) forbidden_mass += q_exact[i];
            }
            if (!(forbidden_mass > 0.40)) {
                throw std::runtime_error("grammar scenario failed to put >40% draft mass on forbidden tokens");
            }
        }
        const double expected_accept = 1.0 - exact_tvd(p0_exact, q_exact);

        const auto draft_arr = make_arr(sc_draft);
        if (sc.use_masks) {
            // Cross-check GPU vs host FP32 reference on the first 64 draws.
            for (uint64_t pos = 1; pos <= 64; ++pos) {
                sampling::Params dp = draft_base;
                dp.abs_pos = pos;
                std::vector<float> ref_q;
                const auto ref_d = sampling::reference_sample_draft_probs(sc_draft, dp, {}, {}, ref_q);
                if (!ref_d) throw std::runtime_error("host reference draft failed");
                auto gpu_d = sampling::sample_draft_probs(draft_arr, dp);
                mx::eval(gpu_d.readout, gpu_d.q_probs);
                if (gpu_d.readout.data<uint32_t>()[0] != 1u || gpu_d.readout.data<uint32_t>()[1] != *ref_d) {
                    throw std::runtime_error("GPU vs host draft token mismatch");
                }
                sampling::Params vp = base;
                vp.abs_pos = pos;
                const auto ref_v = sampling::reference_rejection_verify_row0(
                    target0_host, ref_q, *ref_d, vp, mask0, {});
                auto gpu_v = sampling::rejection_verify_row0(
                    target0_arr, gpu_d.q_probs, *ref_d, vp, mask0);
                mx::eval(gpu_v);
                const auto* vw = gpu_v.data<uint32_t>();
                if (!ref_v.ok || vw[0] != 1u || (vw[1] != 0u) != ref_v.accepted || vw[2] != ref_v.token) {
                    throw std::runtime_error("GPU vs host rejection verify mismatch");
                }
            }
        }
        std::vector<uint64_t> rs_counts(V, 0);
        std::vector<uint64_t> plain_counts(V, 0);
        std::vector<uint64_t> row1_counts(V, 0);
        std::vector<double> row1_expected(V, 0.0);
        uint64_t accepted_total = 0;

        // Precompute exact row-1 distributions conditional on each accepted draft token d.
        std::vector<std::vector<float>> p1_given_d(V);
        std::vector<float> p1_unupdated;
        if (sc.use_seen || sc.use_masks) {
            sampling::Params p1_params = base;
            if (sc.use_seen) {
                sampling::reference_distribution(target1_host, p1_params, {}, seen0, p1_unupdated);
            }
            for (int d = 0; d < V; ++d) {
                std::vector<uint32_t> seen1 = seen0;
                if (sc.use_seen) {
                    seen1[d >> 5] |= 1u << (d & 31);
                }
                sampling::reference_distribution(
                    target1_host, p1_params,
                    sc.use_masks ? std::span<const uint32_t>(mask1) : std::span<const uint32_t>{},
                    sc.use_seen ? std::span<const uint32_t>(seen1) : std::span<const uint32_t>{},
                    p1_given_d[d]);
            }
        }

        // Batched GPU execution: 200 batches of 500 draws = 100,000 samples.
        std::vector<sampling::SampleDraftResult> draft_batch;
        std::vector<mx::array> eval_list;
        std::vector<mx::array> verify_batch;
        std::vector<uint32_t> draft_tokens(BATCH);
        std::vector<sampling::Params> plain_params(BATCH);
        std::vector<uint32_t> plain_masks_flat;
        std::vector<uint32_t> plain_seens_flat;
        if (sc.use_masks) {
            plain_masks_flat.resize(BATCH * W);
            for (uint64_t b = 0; b < BATCH; ++b) {
                std::copy(mask0.begin(), mask0.end(), plain_masks_flat.begin() + b * W);
            }
        }
        if (sc.use_seen) {
            plain_seens_flat.resize(BATCH * W);
            for (uint64_t b = 0; b < BATCH; ++b) {
                std::copy(seen0.begin(), seen0.end(), plain_seens_flat.begin() + b * W);
            }
        }
        const auto target0_batched = mx::broadcast_to(target0_arr, {static_cast<int>(BATCH), V});

        for (uint64_t start = 0; start < N; start += BATCH) {
            draft_batch.clear();
            draft_batch.reserve(BATCH);
            eval_list.clear();
            eval_list.reserve(BATCH * 2);
            for (uint64_t b = 0; b < BATCH; ++b) {
                sampling::Params dp = draft_base;
                dp.abs_pos = start + b + 1;
                draft_batch.push_back(sampling::sample_draft_probs(
                    draft_arr, dp, {},
                    sc.use_seen ? std::span<const uint32_t>(seen0) : std::span<const uint32_t>{}));
                eval_list.push_back(draft_batch.back().readout);
                eval_list.push_back(draft_batch.back().q_probs);
                plain_params[b] = base;
                plain_params[b].abs_pos = start + b + 1;
            }
            auto plain_out = sampling::sample_readout(
                target0_batched, plain_params, plain_masks_flat, plain_seens_flat);
            eval_list.push_back(plain_out);
            mx::eval(eval_list);

            const auto* plain_words = plain_out.data<uint32_t>();
            verify_batch.clear();
            verify_batch.reserve(BATCH);
            for (uint64_t b = 0; b < BATCH; ++b) {
                if (!plain_words[2 * b]) {
                    throw std::runtime_error("plain sample_readout failed");
                }
                plain_counts[plain_words[2 * b + 1]]++;
                const auto* dw = draft_batch[b].readout.data<uint32_t>();
                if (!dw[0]) {
                    throw std::runtime_error("sample_draft_probs failed");
                }
                draft_tokens[b] = dw[1];
                sampling::Params vp = base;
                vp.abs_pos = start + b + 1;
                verify_batch.push_back(sampling::rejection_verify_row0(
                    target0_arr, draft_batch[b].q_probs, draft_tokens[b], vp,
                    sc.use_masks ? std::span<const uint32_t>(mask0) : std::span<const uint32_t>{},
                    sc.use_seen ? std::span<const uint32_t>(seen0) : std::span<const uint32_t>{}));
            }
            mx::eval(verify_batch);

            std::vector<sampling::Params> row1_params;
            std::vector<uint32_t> row1_masks_flat;
            std::vector<uint32_t> row1_seens_flat;
            for (uint64_t b = 0; b < BATCH; ++b) {
                const auto* vw = verify_batch[b].data<uint32_t>();
                if (!vw[0]) {
                    throw std::runtime_error("rejection_verify_row0 failed");
                }
                const uint32_t emitted0 = vw[2];
                rs_counts[emitted0]++;
                if (vw[1]) {
                    ++accepted_total;
                    if (sc.use_seen || sc.use_masks) {
                        sampling::Params p1 = base;
                        p1.abs_pos = start + b + 2;
                        row1_params.push_back(p1);
                        if (sc.use_masks) {
                            row1_masks_flat.insert(row1_masks_flat.end(), mask1.begin(), mask1.end());
                        }
                        if (sc.use_seen) {
                            std::vector<uint32_t> seen1 = seen0;
                            seen1[draft_tokens[b] >> 5] |= 1u << (draft_tokens[b] & 31);
                            row1_seens_flat.insert(row1_seens_flat.end(), seen1.begin(), seen1.end());
                        }
                        for (int k = 0; k < V; ++k) {
                            row1_expected[k] += static_cast<double>(p1_given_d[draft_tokens[b]][k]);
                        }
                    }
                }
            }
            if (!row1_params.empty()) {
                const int acc_n = static_cast<int>(row1_params.size());
                auto r1_out = sampling::sample_readout(
                    mx::broadcast_to(target1_arr, {acc_n, V}),
                    row1_params, row1_masks_flat, row1_seens_flat);
                mx::eval(r1_out);
                const auto* r1w = r1_out.data<uint32_t>();
                for (int k = 0; k < acc_n; ++k) {
                    if (!r1w[2 * k]) {
                        throw std::runtime_error("row 1 sample_readout failed");
                    }
                    row1_counts[r1w[2 * k + 1]]++;
                }
            }
        }

        const auto rs_stats = evaluate_distribution(rs_counts, p0_exact);
        const auto plain_stats = evaluate_distribution(plain_counts, p0_exact);
        const double actual_accept = static_cast<double>(accepted_total) / static_cast<double>(N);
        std::cout << "  [" << sc.name << "] TVD=" << rs_stats.tvd
                  << " (plain=" << plain_stats.tvd << ")"
                  << " chi2=" << rs_stats.chi2 << "/" << chi2_threshold_1e4(rs_stats.df)
                  << " (plain_chi2=" << plain_stats.chi2 << ")"
                  << " accept=" << actual_accept << " (expected " << expected_accept << ")\n";
        require_stat_pass(std::string(sc.name) + "_row0_rs", rs_stats);
        require_stat_pass(std::string(sc.name) + "_row0_plain", plain_stats);

        if (!(std::fabs(actual_accept - expected_accept) < 0.006)) {
            throw std::runtime_error(std::string(sc.name) + ": accept rate " +
                                     std::to_string(actual_accept) + " vs expected " +
                                     std::to_string(expected_accept));
        }

        if (sc.use_seen || sc.use_masks) {
            std::vector<float> expected_r1(V, 0.0f);
            for (int k = 0; k < V; ++k) {
                expected_r1[k] = static_cast<float>(row1_expected[k] / static_cast<double>(accepted_total));
            }
            const auto r1_stats = evaluate_distribution(row1_counts, expected_r1);
            require_stat_pass(std::string(sc.name) + "_row1_accepted", r1_stats);
            if (sc.use_seen) {
                // Confirm row 1 diverges from un-updated p1(. | seen0) so the check is non-vacuous.
                const auto stale_stats = evaluate_distribution(row1_counts, p1_unupdated);
                const double stale_limit = chi2_threshold_1e4(stale_stats.df);
                if (!(stale_stats.chi2 > stale_limit)) {
                    throw std::runtime_error("presence_penalty row 1 failed to distinguish seen1 from seen0");
                }
            }
        }
    }
}

void run_rng_independence_suite() {
    constexpr size_t N = 100000;
    constexpr uint64_t seed = 0xfeedfacecafebeefull;
    std::array<std::vector<double>, 4> streams;
    for (uint32_t d = 0; d < 4; ++d) {
        streams[d].resize(N);
        for (size_t i = 0; i < N; ++i) {
            streams[d][i] = static_cast<double>(sampling::uniform(seed, i + 1, static_cast<uint32_t>(i & 63u), d));
        }
    }
    for (uint32_t a = 0; a < 4; ++a) {
        for (uint32_t b = a + 1; b < 4; ++b) {
            double ma = 0.0, mb = 0.0;
            for (size_t i = 0; i < N; ++i) {
                ma += streams[a][i];
                mb += streams[b][i];
            }
            ma /= static_cast<double>(N);
            mb /= static_cast<double>(N);
            double cov = 0.0, va = 0.0, vb = 0.0;
            for (size_t i = 0; i < N; ++i) {
                const double da = streams[a][i] - ma;
                const double db = streams[b][i] - mb;
                cov += da * db;
                va += da * da;
                vb += db * db;
            }
            const double r = cov / std::sqrt(va * vb);
            if (!(std::fabs(r) < 0.01)) {
                throw std::runtime_error("RNG domain correlation too high: r=" + std::to_string(r));
            }
        }
    }
    std::cout << "  [rng_domains] all 6 pairs |r| < 0.01\n";
}

void run_session_determinism_and_rollback_suite() {
    trunk_layers = 2;
    layer_pattern = "GQ";
    ple_index = 1;
    mx::set_cache_limit(size_t{512} << 20);
    auto* handle = make_model(geometry("a3b"), true);
    const auto prompt_ids = prompt(32, 77);
    const int P = static_cast<int>(prompt_ids.size());
    const int context = P + 128;
    std::vector<float> logits(vf::vocabulary);

    auto open_session = [&](bool mtp) {
        void* s = nullptr;
        ok(vf_text_session_new_bounded(handle, context, &s, error_buffer, sizeof(error_buffer)), "session");
        if (mtp) ok(vf_text_mtp_enable(s, error_buffer, sizeof(error_buffer)), "mtp enable");
        return s;
    };

    auto rollout = [&](uint64_t seed, int steps) {
        void* session = open_session(true);
        const uint32_t seed_tok = prefill(session, prompt_ids, logits);
        std::vector<uint32_t> out{seed_tok};
        std::vector<uint32_t> counts;
        sampling::Params params{};
        params.seed = seed;
        params.temperature = 0.85f;
        params.top_p_q20 = q20(0.95f);
        params.top_k = 32u;
        params.presence_penalty = 0.0f;

        int32_t pos = P;
        uint32_t tok = seed_tok;
        uint32_t draft = UINT32_MAX;
        char err[256] = {};
        while (static_cast<int>(out.size()) < steps) {
            const uint32_t rem = static_cast<uint32_t>(steps - static_cast<int>(out.size()) + 1);
            params.abs_pos = static_cast<uint64_t>(pos) + 1u;
            if (draft == UINT32_MAX) {
                if (vf_text_mtp_draft_sampled(session, tok, &params, nullptr, 0, nullptr, 0,
                                              &draft, err, sizeof(err)) != 0) {
                    vf_text_session_free(session);
                    throw std::runtime_error(std::string("draft failed: ") + err);
                }
            }
            vf::MtpStep step{};
            if (vf_text_verify_mtp2_sampled(session, tok, draft, pos, std::max<uint32_t>(2u, rem),
                                            &params, nullptr, 0, nullptr, vf::precision::exact,
                                            &step, err, sizeof(err)) != 0) {
                vf_text_session_free(session);
                throw std::runtime_error(std::string("verify failed: ") + err);
            }
            if (step.count == 0) {
                vf_text_session_free(session);
                throw std::runtime_error("unexpected zero-count verify in finite rollout");
            }
            counts.push_back(step.count);
            for (uint32_t k = 0; k < step.count; ++k) {
                out.push_back(step.tokens[k]);
            }
            tok = step.tokens[step.count - 1];
            pos += static_cast<int32_t>(step.count);
            draft = step.draft;
        }
        vf_text_session_free(session);
        return std::pair{out, counts};
    };

    const auto r1 = rollout(424242ull, 64);
    const auto r2 = rollout(424242ull, 64);
    const auto r3 = rollout(424242ull, 64);
    const auto r_diff = rollout(999999ull, 64);
    if (r1 != r2 || r1 != r3) {
        vf_text_model_free(handle);
        throw std::runtime_error("sampled MTP rollout is not bit-deterministic across 3 runs");
    }
    if (r1.first == r_diff.first) {
        vf_text_model_free(handle);
        throw std::runtime_error("changing seed did not change sampled MTP rollout");
    }

    // Atomic rollback on draft mismatch (fail-closed count == 0) leaves trunk state intact.
    {
        void* s_mtp = open_session(true);
        void* s_ref = open_session(false);
        const uint32_t t0 = prefill(s_mtp, prompt_ids, logits);
        const uint32_t t0_ref = prefill(s_ref, prompt_ids, logits);
        if (t0 != t0_ref) throw std::runtime_error("prefill seed mismatch");

        sampling::Params params{};
        params.seed = 777ull;
        params.abs_pos = static_cast<uint64_t>(P) + 1u;
        params.temperature = 0.8f;
        params.top_p_q20 = sampling::top_p_one;
        char err[256] = {};
        uint32_t draft = 0;
        if (vf_text_mtp_draft_sampled(s_mtp, t0, &params, nullptr, 0, nullptr, 0,
                                      &draft, err, sizeof(err)) != 0) {
            throw std::runtime_error(std::string("draft failed: ") + err);
        }
        const uint32_t wrong_draft = (draft + 1u) % static_cast<uint32_t>(vf::vocabulary);
        vf::MtpStep step{};
        if (vf_text_verify_mtp2_sampled(s_mtp, t0, wrong_draft, P,
                                        4u, &params, nullptr, 0, nullptr, vf::precision::exact,
                                        &step, err, sizeof(err)) != 0) {
            throw std::runtime_error(std::string("mismatch verify threw: ") + err);
        }
        if (step.count != 0 || step.draft != UINT32_MAX) {
            throw std::runtime_error("draft mismatch did not fail closed with count == 0");
        }
        std::vector<float> l_mtp(vf::vocabulary), l_ref(vf::vocabulary);
        const uint32_t next_mtp = decode(s_mtp, t0, P, l_mtp);
        const uint32_t next_ref = decode(s_ref, t0_ref, P, l_ref);
        vf_text_session_free(s_mtp);
        vf_text_session_free(s_ref);
        if (next_mtp != next_ref || std::memcmp(l_mtp.data(), l_ref.data(), 4 * l_mtp.size()) != 0) {
            throw std::runtime_error("trunk state diverged after fail-closed rollback");
        }
    }

    // Stop-token S1 rollback: if draft1 is a stop token, count must be 1 and
    // the trunk state must match a single plain decode of tok0 bit for bit.
    {
        void* s_mtp = open_session(true);
        void* s_ref = open_session(false);
        const uint32_t t0 = prefill(s_mtp, prompt_ids, logits);
        const uint32_t t0_ref = prefill(s_ref, prompt_ids, logits);
        sampling::Params params{};
        params.seed = 12345ull;
        params.abs_pos = static_cast<uint64_t>(P) + 1u;
        params.temperature = 0.8f;
        params.top_p_q20 = sampling::top_p_one;
        char err[256] = {};
        uint32_t draft = 0;
        if (vf_text_mtp_draft_sampled(s_mtp, t0, &params, nullptr, 0, nullptr, 0,
                                      &draft, err, sizeof(err)) != 0) {
            throw std::runtime_error(std::string("draft failed: ") + err);
        }
        vf_text_session_set_stops(s_mtp, &draft, 1);
        vf::MtpStep step{};
        if (vf_text_verify_mtp2_sampled(s_mtp, t0, draft, P,
                                        4u, &params, nullptr, 0, nullptr, vf::precision::exact,
                                        &step, err, sizeof(err)) != 0) {
            throw std::runtime_error(std::string("stop verify failed: ") + err);
        }
        if (step.count != 1) {
            throw std::runtime_error("stop token on row 0 did not force count == 1");
        }
        std::vector<float> l_tmp(vf::vocabulary), l_mtp(vf::vocabulary), l_ref(vf::vocabulary);
        (void)decode(s_ref, t0_ref, P, l_tmp);
        const uint32_t cont = 7u;
        const uint32_t next_mtp = decode(s_mtp, cont, P + 1, l_mtp);
        const uint32_t next_ref = decode(s_ref, cont, P + 1, l_ref);
        vf_text_session_free(s_mtp);
        vf_text_session_free(s_ref);
        if (next_mtp != next_ref || std::memcmp(l_mtp.data(), l_ref.data(), 4 * l_mtp.size()) != 0) {
            throw std::runtime_error("S1 stop rollback diverged from plain decode");
        }
    }
    vf_text_model_free(handle);

    // Non-finite kernel guard: NaN in target logits or q_probs returns ok == 0.
    {
        std::vector<float> bad_logits(64, 0.0f);
        bad_logits[5] = std::numeric_limits<float>::quiet_NaN();
        auto bad_arr = mx::array(bad_logits.data(), {1, 64}, mx::float32);
        auto good_q = mx::full({64}, 1.0f / 64.0f, mx::float32);
        sampling::Params params{};
        params.seed = 1u;
        params.abs_pos = 1u;
        params.temperature = 0.8f;
        params.top_p_q20 = sampling::top_p_one;
        auto d = sampling::sample_draft_probs(bad_arr, params);
        auto v = sampling::rejection_verify_row0(bad_arr, good_q, 0u, params);
        mx::eval(d.readout, v);
        if (d.readout.data<uint32_t>()[0] != 0u || v.data<uint32_t>()[0] != 0u) {
            throw std::runtime_error("NaN logits did not fail closed");
        }
    }

    std::cout << "  [session] 3x determinism, mismatch rollback, S1 stop rollback, NaN guard OK\n";
}
} // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    std::cout << "Running native_mtp_rejection_sampling...\n";
    run_statistical_suite();
    run_rng_independence_suite();
    run_session_determinism_and_rollback_suite();
    std::cout << "PASS native_mtp_rejection_sampling\n";
    return 0;
}
