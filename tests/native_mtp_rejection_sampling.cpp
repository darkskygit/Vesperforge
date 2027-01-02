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
extern "C" int vf_text_verify_mtp2_sampled_batch(const vf::SampledMtpLane* lanes, size_t count,
                                                 uint32_t plan, vf::MtpStep* steps,
                                                 char* error, size_t capacity) noexcept;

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

struct Qwen27BatchFixture {
    vf::Model model{false, true};
    uint64_t seed = 31;
    static constexpr int hidden = vf::qwen35::hidden_size;
    static constexpr int vocab = 1024;
    static constexpr int group = 64;

    mx::array uniform(const mx::Shape& shape, float bound) {
        return mx::astype(mx::random::uniform(mx::array(-bound), mx::array(bound), shape, mx::float32,
                                              mx::random::key(seed++)), mx::bfloat16);
    }

    void tensor(const std::string& name, mx::array value) {
        model.weights.tensors.emplace(name, std::move(value));
    }

    void gamma(const std::string& name, int size) {
        tensor(name, uniform({size}, 0.2f) + mx::array(1.0f, mx::bfloat16));
    }

    void quant(const std::string& name, int out, int in, int bits, float gain = 1.0f) {
        const float levels = static_cast<float>((1 << bits) - 1);
        const float scale = gain * std::sqrt(12.0f / static_cast<float>(in)) / levels;
        auto scales = uniform({out, in / group}, 0.4f * scale) + mx::array(scale, mx::bfloat16);
        tensor(name + ".weight", mx::view(mx::random::bits({out, in * bits / 32}, 4,
                                                           mx::random::key(seed++)), mx::uint32));
        tensor(name + ".scales", scales);
        tensor(name + ".biases", scales * mx::array(-0.5f * levels, mx::bfloat16));
        model.weights.overrides.emplace(name, vf::Quant{group, bits});
    }

    void block(const std::string& prefix, bool linear, int bits, int intermediate) {
        gamma(prefix + ".input_layernorm.weight", hidden);
        gamma(prefix + ".post_attention_layernorm.weight", hidden);
        quant(prefix + ".mlp.gate_proj", intermediate, hidden, bits);
        quant(prefix + ".mlp.up_proj", intermediate, hidden, bits);
        quant(prefix + ".mlp.down_proj", hidden, intermediate, bits, 0.5f);
        if (linear) {
            const auto name = prefix + ".linear_attn";
            constexpr int channels = (2 * 16 + 48) * 128;
            quant(name + ".in_proj_qkv", channels, hidden, bits);
            quant(name + ".in_proj_z", 48 * 128, hidden, bits);
            quant(name + ".in_proj_a", 48, hidden, bits);
            quant(name + ".in_proj_b", 48, hidden, bits);
            quant(name + ".out_proj", hidden, 48 * 128, bits, 0.5f);
            tensor(name + ".conv1d.weight", uniform({channels, 4, 1}, 0.4f));
            tensor(name + ".A_log", uniform({48}, 0.8f));
            tensor(name + ".dt_bias", uniform({48}, 0.4f));
            gamma(name + ".norm.weight", 128);
        } else {
            const auto name = prefix + ".self_attn";
            quant(name + ".q_proj", 2 * vf::qwen35::query_width, hidden, bits);
            quant(name + ".k_proj", 4 * 256, hidden, bits);
            quant(name + ".v_proj", 4 * 256, hidden, bits);
            quant(name + ".o_proj", hidden, vf::qwen35::query_width, bits, 0.5f);
            gamma(name + ".q_norm.weight", 256);
            gamma(name + ".k_norm.weight", 256);
        }
    }

    Qwen27BatchFixture() {
        model.eos = vocab - 1;
        model.mtp_requested = true;
        model.weights.pair_exact_four = true;
        constexpr int bits = 4;
        constexpr int intermediate = 1024;
        quant("language_model.model.embed_tokens", vocab, hidden, bits, 8.0f);
        quant("language_model.lm_head", vocab, hidden, bits, 4.0f);
        gamma(vf::qwen35::norm_name, hidden);
        for (int i = 0; i < 2; ++i) {
            auto prefix = "language_model.model.layers." + std::to_string(i);
            block(prefix, i == 0, bits, intermediate);
            model.layers.push_back({std::move(prefix), i == 0, false});
        }
        const std::string mtp = "language_model.mtp";
        gamma(mtp + ".norm.weight", hidden);
        gamma(mtp + ".pre_fc_norm_embedding.weight", hidden);
        gamma(mtp + ".pre_fc_norm_hidden.weight", hidden);
        tensor(mtp + ".fc.weight", uniform({hidden, 2 * hidden}, std::sqrt(3.0f / (2.0f * hidden))));
        block(mtp + ".layers.0", false, bits, intermediate);
        std::vector<mx::array> roots;
        for (const auto& [name, value] : model.weights.tensors) {
            roots.push_back(value);
        }
        mx::eval(std::move(roots));
    }
};

void run_sampled_batch_parity_for_model(const std::string& label, void* handle, int vocab_size) {
    const size_t word_count = (static_cast<size_t>(vocab_size) + 31u) / 32u;
    std::vector<float> logits(static_cast<size_t>(vocab_size));
    char err[256] = {};

    auto open_session = [&](int context, bool mtp) {
        void* s = nullptr;
        ok(vf_text_session_new_bounded(handle, context, &s, error_buffer, sizeof(error_buffer)), "session");
        if (mtp) ok(vf_text_mtp_enable(s, error_buffer, sizeof(error_buffer)), "mtp enable");
        return s;
    };

    auto prefill_bounded = [&](void* session, const std::vector<uint32_t>& ids) {
        return prefill(session, ids, logits);
    };

    auto decode_bounded = [&](void* session, uint32_t tok, int32_t pos, std::vector<float>& out_logits) {
        return decode(session, tok, pos, out_logits);
    };

    auto make_prompt = [&](int len, uint32_t seed_val) {
        std::vector<uint32_t> ids(static_cast<size_t>(len));
        for (int i = 0; i < len; ++i) {
            ids[static_cast<size_t>(i)] =
                (seed_val * 131u + static_cast<uint32_t>(i) * 37u + 5u) % static_cast<uint32_t>(vocab_size - 2);
        }
        return ids;
    };

    auto set_seen = [](std::vector<uint32_t>& seen, uint32_t tok) {
        if ((tok >> 5) < seen.size()) {
            seen[tok >> 5] |= 1u << (tok & 31u);
        }
    };

    // 1. W = 2..4 multi-step bit-exact parity against single-lane vf_text_verify_mtp2_sampled
    //    with heterogeneous sampling settings including presence_penalty.
    for (int width = 2; width <= 4; ++width) {
        std::vector<void*> batch_sessions(static_cast<size_t>(width), nullptr);
        std::vector<void*> ref_sessions(static_cast<size_t>(width), nullptr);
        std::vector<uint32_t> batch_tok(static_cast<size_t>(width), 0u);
        std::vector<uint32_t> ref_tok(static_cast<size_t>(width), 0u);
        std::vector<int32_t> batch_pos(static_cast<size_t>(width), 0);
        std::vector<int32_t> ref_pos(static_cast<size_t>(width), 0);
        std::vector<uint32_t> batch_draft(static_cast<size_t>(width), UINT32_MAX);
        std::vector<uint32_t> ref_draft(static_cast<size_t>(width), UINT32_MAX);
        std::vector<sampling::Params> lane_params(static_cast<size_t>(width));
        std::vector<std::vector<uint32_t>> batch_seen(static_cast<size_t>(width),
                                                      std::vector<uint32_t>(word_count, 0u));
        std::vector<std::vector<uint32_t>> ref_seen(static_cast<size_t>(width),
                                                    std::vector<uint32_t>(word_count, 0u));

        for (int n = 0; n < width; ++n) {
            const int prompt_len = 16 + n * 5;
            const auto ids = make_prompt(prompt_len, static_cast<uint32_t>(101 + width * 17 + n * 13));
            const int context = prompt_len + 96;
            batch_sessions[static_cast<size_t>(n)] = open_session(context, true);
            ref_sessions[static_cast<size_t>(n)] = open_session(context, true);
            batch_tok[static_cast<size_t>(n)] = prefill_bounded(batch_sessions[static_cast<size_t>(n)], ids);
            ref_tok[static_cast<size_t>(n)] = prefill_bounded(ref_sessions[static_cast<size_t>(n)], ids);
            batch_pos[static_cast<size_t>(n)] = prompt_len;
            ref_pos[static_cast<size_t>(n)] = prompt_len;

            sampling::Params p{};
            p.seed = 0x55550000ull + static_cast<uint64_t>(width) * 100ull + static_cast<uint64_t>(n) * 19ull;
            p.temperature = 0.75f + 0.15f * static_cast<float>(n);
            p.top_p_q20 = (n % 2 == 0) ? q20(0.92f) : sampling::top_p_one;
            p.top_k = (n == 1) ? 24u : 0u;
            p.presence_penalty = (n % 2 == 1) ? 1.25f : 0.0f;
            p.flags = (p.presence_penalty != 0.0f) ? sampling::flag_seen : 0u;
            lane_params[static_cast<size_t>(n)] = p;
        }

        for (int step_idx = 0; step_idx < 8; ++step_idx) {
            std::vector<vf::SampledMtpLane> batch_inputs(static_cast<size_t>(width));
            std::vector<std::vector<uint32_t>> batch_seen0(static_cast<size_t>(width));
            std::vector<vf::MtpStep> batch_steps(static_cast<size_t>(width));
            std::vector<vf::MtpStep> ref_steps(static_cast<size_t>(width));

            for (int n = 0; n < width; ++n) {
                const size_t u = static_cast<size_t>(n);
                sampling::Params p = lane_params[u];
                p.abs_pos = static_cast<uint64_t>(batch_pos[u]) + 1u;
                const bool use_seen = p.presence_penalty != 0.0f;
                batch_seen0[u] = batch_seen[u];
                if (use_seen) {
                    set_seen(batch_seen0[u], batch_tok[u]);
                }
                const uint32_t* seen_ptr = use_seen ? batch_seen0[u].data() : nullptr;
                const size_t seen_len = use_seen ? word_count : 0u;
                if (batch_draft[u] == UINT32_MAX) {
                    if (vf_text_mtp_draft_sampled(batch_sessions[u], batch_tok[u], &p,
                                                  nullptr, 0, seen_ptr, seen_len,
                                                  &batch_draft[u], err, sizeof(err)) != 0) {
                        throw std::runtime_error(label + " batch draft failed: " + err);
                    }
                }
                batch_inputs[u] = vf::SampledMtpLane{
                    static_cast<vf::Session*>(batch_sessions[u]),
                    batch_tok[u],
                    batch_draft[u],
                    batch_pos[u],
                    16u,
                    p,
                    seen_ptr,
                    seen_len,
                };

                std::vector<uint32_t> ref_seen0 = ref_seen[u];
                if (use_seen) {
                    set_seen(ref_seen0, ref_tok[u]);
                }
                const uint32_t* ref_seen_ptr = use_seen ? ref_seen0.data() : nullptr;
                if (ref_draft[u] == UINT32_MAX) {
                    if (vf_text_mtp_draft_sampled(ref_sessions[u], ref_tok[u], &p,
                                                  nullptr, 0, ref_seen_ptr, seen_len,
                                                  &ref_draft[u], err, sizeof(err)) != 0) {
                        throw std::runtime_error(label + " ref draft failed: " + err);
                    }
                }
                if (vf_text_verify_mtp2_sampled(ref_sessions[u], ref_tok[u], ref_draft[u], ref_pos[u],
                                                16u, &p, ref_seen_ptr, seen_len, nullptr,
                                                vf::precision::exact, &ref_steps[u], err, sizeof(err)) != 0) {
                    throw std::runtime_error(label + " ref verify failed: " + err);
                }
            }

            if (vf_text_verify_mtp2_sampled_batch(batch_inputs.data(), static_cast<size_t>(width),
                                                  vf::precision::exact, batch_steps.data(),
                                                  err, sizeof(err)) != 0) {
                throw std::runtime_error(label + " batch verify failed: " + err);
            }

            for (int n = 0; n < width; ++n) {
                const size_t u = static_cast<size_t>(n);
                const auto& bs = batch_steps[u];
                const auto& rs = ref_steps[u];
                if (bs.count == 0 || bs.count != rs.count || bs.draft != rs.draft ||
                    bs.tokens[0] != rs.tokens[0] || bs.tokens[1] != rs.tokens[1]) {
                    throw std::runtime_error(label + " W=" + std::to_string(width) +
                                             " lane " + std::to_string(n) +
                                             " step " + std::to_string(step_idx) + " mismatch");
                }
                if (lane_params[u].presence_penalty != 0.0f) {
                    set_seen(batch_seen[u], batch_tok[u]);
                    set_seen(ref_seen[u], ref_tok[u]);
                    if (bs.count == 2u) {
                        set_seen(batch_seen[u], batch_draft[u]);
                        set_seen(ref_seen[u], ref_draft[u]);
                    }
                }
                batch_tok[u] = bs.tokens[bs.count - 1u];
                ref_tok[u] = rs.tokens[rs.count - 1u];
                batch_pos[u] += static_cast<int32_t>(bs.count);
                ref_pos[u] += static_cast<int32_t>(rs.count);
                batch_draft[u] = bs.draft;
                ref_draft[u] = rs.draft;
            }
        }

        // Verify post-rollout trunk states produce bit-identical FP32 logits per lane.
        for (int n = 0; n < width; ++n) {
            const size_t u = static_cast<size_t>(n);
            std::vector<float> lb(static_cast<size_t>(vocab_size));
            std::vector<float> lr(static_cast<size_t>(vocab_size));
            const uint32_t tb = decode_bounded(batch_sessions[u], batch_tok[u], batch_pos[u], lb);
            const uint32_t tr = decode_bounded(ref_sessions[u], ref_tok[u], ref_pos[u], lr);
            vf_text_session_free(batch_sessions[u]);
            vf_text_session_free(ref_sessions[u]);
            if (tb != tr || std::memcmp(lb.data(), lr.data(), 4 * lb.size()) != 0) {
                throw std::runtime_error(label + " W=" + std::to_string(width) +
                                         " lane " + std::to_string(n) + " post-rollout logits diverged");
            }
        }
    }

    // 2. W=3 independent S1 stop rollback: lane 1 hits stop on draft1, rolls back to S1,
    //    while neighbor lanes 0 and 2 remain bit-exact with single-lane reference.
    {
        constexpr int W = 3;
        std::array<void*, W> bs{}, rs{};
        void* s1_plain = nullptr;
        std::array<uint32_t, W> tok{}, draft{};
        std::array<int32_t, W> pos{};
        std::array<sampling::Params, W> params{};
        for (int n = 0; n < W; ++n) {
            const int len = 18 + n * 4;
            const auto ids = make_prompt(len, static_cast<uint32_t>(300 + n * 29));
            bs[static_cast<size_t>(n)] = open_session(len + 64, true);
            rs[static_cast<size_t>(n)] = open_session(len + 64, true);
            tok[static_cast<size_t>(n)] = prefill_bounded(bs[static_cast<size_t>(n)], ids);
            const uint32_t rt = prefill_bounded(rs[static_cast<size_t>(n)], ids);
            if (rt != tok[static_cast<size_t>(n)]) throw std::runtime_error(label + " stop prefill mismatch");
            if (n == 1) {
                s1_plain = open_session(len + 64, false);
                (void)prefill_bounded(s1_plain, ids);
            }
            pos[static_cast<size_t>(n)] = len;
            params[static_cast<size_t>(n)] = sampling::Params{};
            params[static_cast<size_t>(n)].seed = 9001ull + static_cast<uint64_t>(n);
            params[static_cast<size_t>(n)].abs_pos = static_cast<uint64_t>(len) + 1u;
            params[static_cast<size_t>(n)].temperature = 0.85f;
            params[static_cast<size_t>(n)].top_p_q20 = sampling::top_p_one;
            if (vf_text_mtp_draft_sampled(bs[static_cast<size_t>(n)], tok[static_cast<size_t>(n)],
                                          &params[static_cast<size_t>(n)], nullptr, 0, nullptr, 0,
                                          &draft[static_cast<size_t>(n)], err, sizeof(err)) != 0) {
                throw std::runtime_error(label + " stop batch draft failed: " + err);
            }
            uint32_t rdraft = 0;
            if (vf_text_mtp_draft_sampled(rs[static_cast<size_t>(n)], tok[static_cast<size_t>(n)],
                                          &params[static_cast<size_t>(n)], nullptr, 0, nullptr, 0,
                                          &rdraft, err, sizeof(err)) != 0 || rdraft != draft[static_cast<size_t>(n)]) {
                throw std::runtime_error(label + " stop ref draft mismatch");
            }
        }
        vf_text_session_set_stops(bs[1], &draft[1], 1);
        vf_text_session_set_stops(rs[1], &draft[1], 1);

        std::array<vf::SampledMtpLane, W> inputs{};
        std::array<vf::MtpStep, W> bsteps{}, rsteps{};
        for (int n = 0; n < W; ++n) {
            const size_t u = static_cast<size_t>(n);
            inputs[u] = vf::SampledMtpLane{
                static_cast<vf::Session*>(bs[u]), tok[u], draft[u], pos[u], 8u, params[u], nullptr, 0};
            if (vf_text_verify_mtp2_sampled(rs[u], tok[u], draft[u], pos[u], 8u, &params[u],
                                            nullptr, 0, nullptr, vf::precision::exact,
                                            &rsteps[u], err, sizeof(err)) != 0) {
                throw std::runtime_error(label + " stop ref verify failed: " + err);
            }
        }
        if (vf_text_verify_mtp2_sampled_batch(inputs.data(), W, vf::precision::exact,
                                              bsteps.data(), err, sizeof(err)) != 0) {
            throw std::runtime_error(label + " stop batch verify failed: " + err);
        }
        if (bsteps[1].count != 1u) {
            throw std::runtime_error(label + " stop lane did not force count == 1");
        }
        for (int n = 0; n < W; ++n) {
            const size_t u = static_cast<size_t>(n);
            if (bsteps[u].count != rsteps[u].count || bsteps[u].draft != rsteps[u].draft ||
                bsteps[u].tokens[0] != rsteps[u].tokens[0] || bsteps[u].tokens[1] != rsteps[u].tokens[1]) {
                throw std::runtime_error(label + " stop batch lane " + std::to_string(n) + " mismatch");
            }
        }
        // Check lane 1 S1 trunk state against plain decode of tok[1].
        std::vector<float> ltmp(static_cast<size_t>(vocab_size));
        std::vector<float> lb1(static_cast<size_t>(vocab_size));
        std::vector<float> lp1(static_cast<size_t>(vocab_size));
        (void)decode_bounded(s1_plain, tok[1], pos[1], ltmp);
        const uint32_t cont = 9u;
        const uint32_t nb1 = decode_bounded(bs[1], cont, pos[1] + 1, lb1);
        const uint32_t np1 = decode_bounded(s1_plain, cont, pos[1] + 1, lp1);
        if (nb1 != np1 || std::memcmp(lb1.data(), lp1.data(), 4 * lb1.size()) != 0) {
            throw std::runtime_error(label + " stop lane S1 trunk state diverged");
        }
        // Check neighbor lanes 0 and 2 trunk states match ref.
        for (int n : {0, 2}) {
            const size_t u = static_cast<size_t>(n);
            std::vector<float> lb(static_cast<size_t>(vocab_size));
            std::vector<float> lr(static_cast<size_t>(vocab_size));
            const int32_t next_pos = pos[u] + static_cast<int32_t>(bsteps[u].count);
            const uint32_t next_tok = bsteps[u].tokens[bsteps[u].count - 1u];
            const uint32_t tb = decode_bounded(bs[u], next_tok, next_pos, lb);
            const uint32_t tr = decode_bounded(rs[u], next_tok, next_pos, lr);
            if (tb != tr || std::memcmp(lb.data(), lr.data(), 4 * lb.size()) != 0) {
                throw std::runtime_error(label + " neighbor lane " + std::to_string(n) + " diverged on stop rollback");
            }
        }
        for (int n = 0; n < W; ++n) {
            vf_text_session_free(bs[static_cast<size_t>(n)]);
            vf_text_session_free(rs[static_cast<size_t>(n)]);
        }
        vf_text_session_free(s1_plain);
    }

    // 3. W=3 single-lane draft mismatch atomic rollback (count == 0) leaves lane 1 untouched
    //    and neighbor lanes 0 and 2 bit-exact.
    {
        constexpr int W = 3;
        std::array<void*, W> bs{}, rs{};
        std::array<uint32_t, W> tok{}, draft{};
        std::array<int32_t, W> pos{};
        std::array<sampling::Params, W> params{};
        for (int n = 0; n < W; ++n) {
            const int len = 20 + n * 3;
            const auto ids = make_prompt(len, static_cast<uint32_t>(500 + n * 31));
            bs[static_cast<size_t>(n)] = open_session(len + 64, true);
            rs[static_cast<size_t>(n)] = open_session(len + 64, n != 1);
            tok[static_cast<size_t>(n)] = prefill_bounded(bs[static_cast<size_t>(n)], ids);
            (void)prefill_bounded(rs[static_cast<size_t>(n)], ids);
            pos[static_cast<size_t>(n)] = len;
            params[static_cast<size_t>(n)] = sampling::Params{};
            params[static_cast<size_t>(n)].seed = 4242ull + static_cast<uint64_t>(n);
            params[static_cast<size_t>(n)].abs_pos = static_cast<uint64_t>(len) + 1u;
            params[static_cast<size_t>(n)].temperature = 0.8f;
            params[static_cast<size_t>(n)].top_p_q20 = sampling::top_p_one;
            if (vf_text_mtp_draft_sampled(bs[static_cast<size_t>(n)], tok[static_cast<size_t>(n)],
                                          &params[static_cast<size_t>(n)], nullptr, 0, nullptr, 0,
                                          &draft[static_cast<size_t>(n)], err, sizeof(err)) != 0) {
                throw std::runtime_error(label + " mismatch batch draft failed: " + err);
            }
            if (n != 1) {
                uint32_t rdraft = 0;
                if (vf_text_mtp_draft_sampled(rs[static_cast<size_t>(n)], tok[static_cast<size_t>(n)],
                                              &params[static_cast<size_t>(n)], nullptr, 0, nullptr, 0,
                                              &rdraft, err, sizeof(err)) != 0) {
                    throw std::runtime_error(label + " mismatch ref draft failed: " + err);
                }
            }
        }
        const uint32_t wrong_draft = (draft[1] + 1u) % static_cast<uint32_t>(vocab_size);
        std::array<vf::SampledMtpLane, W> inputs{};
        std::array<vf::MtpStep, W> bsteps{}, rsteps{};
        for (int n = 0; n < W; ++n) {
            const size_t u = static_cast<size_t>(n);
            inputs[u] = vf::SampledMtpLane{
                static_cast<vf::Session*>(bs[u]),
                tok[u],
                n == 1 ? wrong_draft : draft[u],
                pos[u],
                8u,
                params[u],
                nullptr,
                0,
            };
            if (n != 1) {
                if (vf_text_verify_mtp2_sampled(rs[u], tok[u], draft[u], pos[u], 8u, &params[u],
                                                nullptr, 0, nullptr, vf::precision::exact,
                                                &rsteps[u], err, sizeof(err)) != 0) {
                    throw std::runtime_error(label + " mismatch ref verify failed: " + err);
                }
            }
        }
        // Reject greedy NAX flags before running the valid call.
        if (vf_text_verify_mtp2_sampled_batch(inputs.data(), W, vf::precision::c_verify_nax_qmv,
                                              bsteps.data(), err, sizeof(err)) == 0) {
            throw std::runtime_error(label + " batch verify accepted c_verify_nax_qmv");
        }
        if (vf_text_verify_mtp2_sampled_batch(inputs.data(), W, vf::precision::c_verify_nax_sdpa,
                                              bsteps.data(), err, sizeof(err)) == 0) {
            throw std::runtime_error(label + " batch verify accepted c_verify_nax_sdpa");
        }
        if (vf_text_verify_mtp2_sampled_batch(inputs.data(), W, vf::precision::exact,
                                              bsteps.data(), err, sizeof(err)) != 0) {
            throw std::runtime_error(label + " mismatch batch verify failed: " + err);
        }
        if (bsteps[1].count != 0u || bsteps[1].draft != UINT32_MAX) {
            throw std::runtime_error(label + " mismatched lane did not return count == 0");
        }
        // Lane 1 trunk state must match untouched prefilled session rs[1].
        std::vector<float> lb1(static_cast<size_t>(vocab_size));
        std::vector<float> lr1(static_cast<size_t>(vocab_size));
        const uint32_t nb1 = decode_bounded(bs[1], tok[1], pos[1], lb1);
        const uint32_t nr1 = decode_bounded(rs[1], tok[1], pos[1], lr1);
        if (nb1 != nr1 || std::memcmp(lb1.data(), lr1.data(), 4 * lb1.size()) != 0) {
            throw std::runtime_error(label + " mismatched lane trunk state diverged");
        }
        for (int n : {0, 2}) {
            const size_t u = static_cast<size_t>(n);
            if (bsteps[u].count != rsteps[u].count || bsteps[u].draft != rsteps[u].draft ||
                bsteps[u].tokens[0] != rsteps[u].tokens[0] || bsteps[u].tokens[1] != rsteps[u].tokens[1]) {
                throw std::runtime_error(label + " neighbor lane " + std::to_string(n) + " diverged on mismatch");
            }
        }
        for (int n = 0; n < W; ++n) {
            vf_text_session_free(bs[static_cast<size_t>(n)]);
            vf_text_session_free(rs[static_cast<size_t>(n)]);
        }
    }

    std::cout << "  [" << label << "_batch] W=2..4 bit-exact parity, presence_penalty, S1 stop rollback, mismatch rollback OK\n";
}

void run_batch_parity_suite() {
    trunk_layers = 2;
    layer_pattern = "GQ";
    ple_index = 1;
    mx::set_cache_limit(size_t{512} << 20);
    void* flash_handle = make_model(geometry("a3b"), true);
    run_sampled_batch_parity_for_model("flash", flash_handle, vf::vocabulary);
    vf_text_model_free(flash_handle);

    Qwen27BatchFixture qwen27;
    run_sampled_batch_parity_for_model("qwen27", &qwen27.model, Qwen27BatchFixture::vocab);
}

void run_step_index_multistep_suite() {
    constexpr int V = 16;
    constexpr int K = 4;
    constexpr uint64_t N = 20000;
    constexpr uint64_t BATCH = 250;

    // 1. GPU vs CPU reference 0-ULP parity across step_index 0..4, and default == step_index 0.
    std::mt19937_64 rng(0x7a115e0d41c3b2a1ull);
    std::normal_distribution<float> dist(0.0f, 1.8f);
    std::vector<float> draft_logits(V), target_logits(V);
    for (int i = 0; i < V; ++i) {
        draft_logits[static_cast<size_t>(i)] = dist(rng);
        target_logits[static_cast<size_t>(i)] = dist(rng);
    }
    const auto draft_arr = mx::array(draft_logits.data(), {1, V}, mx::float32);
    const auto target_arr = mx::array(target_logits.data(), {1, V}, mx::float32);

    sampling::Params base{};
    base.seed = 0xfeedface12345678ull;
    base.abs_pos = 100;
    base.temperature = 0.85f;
    base.top_p_q20 = q20(0.9f);
    base.top_k = 8;

    {
        auto def_d = sampling::sample_draft_probs(draft_arr, base);
        auto zero_d = sampling::sample_draft_probs(draft_arr, base, {}, {}, sampling::no_extra_seen, 0u);
        mx::eval({def_d.readout, def_d.q_probs, zero_d.readout, zero_d.q_probs});
        if (std::memcmp(def_d.readout.data<uint32_t>(), zero_d.readout.data<uint32_t>(), 8) != 0 ||
            std::memcmp(def_d.q_probs.data<float>(), zero_d.q_probs.data<float>(), V * sizeof(float)) != 0) {
            throw std::runtime_error("step_index == 0 draft readout diverged from default");
        }
        const uint32_t tok = def_d.readout.data<uint32_t>()[1];
        auto def_v = sampling::rejection_verify_row0(target_arr, def_d.q_probs, tok, base);
        auto zero_v = sampling::rejection_verify_row0(
            target_arr, zero_d.q_probs, tok, base, {}, {}, sampling::no_extra_seen, 0u);
        mx::eval({def_v, zero_v});
        if (std::memcmp(def_v.data<uint32_t>(), zero_v.data<uint32_t>(), 12) != 0) {
            throw std::runtime_error("step_index == 0 verify readout diverged from default");
        }
    }

    for (uint32_t step = 0; step <= 4; ++step) {
        for (uint64_t pos = 1; pos <= 32; ++pos) {
            sampling::Params p = base;
            p.abs_pos = pos;
            std::vector<float> ref_q;
            const auto ref_d = sampling::reference_sample_draft_probs(
                draft_logits, p, {}, {}, ref_q, sampling::no_extra_seen, step);
            if (!ref_d) throw std::runtime_error("host reference_sample_draft_probs failed");
            auto gpu_d = sampling::sample_draft_probs(draft_arr, p, {}, {}, sampling::no_extra_seen, step);
            mx::eval({gpu_d.readout, gpu_d.q_probs});
            const uint32_t* dw = gpu_d.readout.data<uint32_t>();
            if (dw[0] != 1u || dw[1] != *ref_d) {
                throw std::runtime_error("GPU vs CPU draft mismatch at step_index " + std::to_string(step));
            }
            const auto ref_v = sampling::reference_rejection_verify_row0(
                target_logits, ref_q, *ref_d, p, {}, {}, sampling::no_extra_seen, step);
            auto gpu_v = sampling::rejection_verify_row0(
                target_arr, gpu_d.q_probs, *ref_d, p, {}, {}, sampling::no_extra_seen, step);
            mx::eval(gpu_v);
            const uint32_t* vw = gpu_v.data<uint32_t>();
            if (!ref_v.ok || vw[0] != 1u || (vw[1] != 0u) != ref_v.accepted || vw[2] != ref_v.token) {
                throw std::runtime_error("GPU vs CPU verify mismatch at step_index " + std::to_string(step));
            }
        }
    }

    // 2. Multi-step K=4 GPU chi-squared and TVD equivalence across 3 distinct distributions.
    struct MultiScenario {
        const char* name;
        float temp;
        float top_p;
        uint32_t top_k;
        float draft_noise;
    };
    const std::array<MultiScenario, 3> scenarios{{
        {"high_accept_t07", 0.7f, 0.85f, 6u, 0.35f},
        {"low_accept_t11", 1.1f, 0.85f, 6u, 1.80f},
        {"balanced_t09", 0.9f, 0.92f, 8u, 0.90f},
    }};
    for (size_t si = 0; si < scenarios.size(); ++si) {
        const auto& sc = scenarios[si];
        std::mt19937_64 srng(0x2027010200001000ull + si * 97ull);
        std::normal_distribution<float> base_d(0.0f, 1.6f);
        std::normal_distribution<float> noise_d(0.0f, sc.draft_noise);

        // Conditional logits depend on the previous emitted token to verify 2-gram joint law.
        std::array<std::vector<float>, K> target_step;
        std::array<std::vector<float>, K> draft_step;
        std::array<mx::array, K> target_arrs{
            mx::zeros({1, V}, mx::float32), mx::zeros({1, V}, mx::float32),
            mx::zeros({1, V}, mx::float32), mx::zeros({1, V}, mx::float32)};
        std::array<mx::array, K> draft_arrs{
            mx::zeros({1, V}, mx::float32), mx::zeros({1, V}, mx::float32),
            mx::zeros({1, V}, mx::float32), mx::zeros({1, V}, mx::float32)};
        std::array<std::vector<float>, K> expected_p;

        sampling::Params sp{};
        sp.seed = 0xabcdef0100000000ull + si * 1009ull;
        sp.temperature = sc.temp;
        sp.top_p_q20 = q20(sc.top_p);
        sp.top_k = sc.top_k;

        for (int r = 0; r < K; ++r) {
            target_step[static_cast<size_t>(r)].resize(V);
            draft_step[static_cast<size_t>(r)].resize(V);
            for (int v = 0; v < V; ++v) {
                const float tl = base_d(srng);
                target_step[static_cast<size_t>(r)][static_cast<size_t>(v)] = tl;
                draft_step[static_cast<size_t>(r)][static_cast<size_t>(v)] = tl + noise_d(srng);
            }
            target_arrs[static_cast<size_t>(r)] =
                mx::array(target_step[static_cast<size_t>(r)].data(), {1, V}, mx::float32);
            draft_arrs[static_cast<size_t>(r)] =
                mx::array(draft_step[static_cast<size_t>(r)].data(), {1, V}, mx::float32);
            if (!sampling::reference_distribution(
                    target_step[static_cast<size_t>(r)], sp, {}, {}, expected_p[static_cast<size_t>(r)])) {
                throw std::runtime_error("reference_distribution failed in multistep scenario");
            }
        }

        std::array<std::vector<uint64_t>, K> step_counts;
        for (int r = 0; r < K; ++r) {
            step_counts[static_cast<size_t>(r)].assign(V, 0);
        }
        std::vector<uint64_t> joint01_counts(static_cast<size_t>(V * V), 0);
        std::vector<float> joint01_expected(static_cast<size_t>(V * V), 0.0f);
        for (int a = 0; a < V; ++a) {
            for (int b = 0; b < V; ++b) {
                joint01_expected[static_cast<size_t>(a * V + b)] =
                    expected_p[0][static_cast<size_t>(a)] * expected_p[1][static_cast<size_t>(b)];
            }
        }

        for (uint64_t start = 0; start < N; start += BATCH) {
            const uint64_t cur = std::min(BATCH, N - start);
            std::vector<sampling::SampleDraftResult> drafts;
            drafts.reserve(cur * K);
            std::vector<mx::array> eval_drafts;
            eval_drafts.reserve(cur * K * 2);
            for (uint64_t b = 0; b < cur; ++b) {
                for (int r = 0; r < K; ++r) {
                    sampling::Params dp = sp;
                    dp.seed = sp.seed + start + b;
                    dp.abs_pos = 10 + static_cast<uint64_t>(r);
                    drafts.push_back(sampling::sample_draft_probs(
                        draft_arrs[static_cast<size_t>(r)], dp, {}, {}, sampling::no_extra_seen,
                        static_cast<uint32_t>(r)));
                    eval_drafts.push_back(drafts.back().readout);
                    eval_drafts.push_back(drafts.back().q_probs);
                }
            }
            mx::eval(eval_drafts);

            std::vector<mx::array> verify_all;
            verify_all.reserve(cur * K);
            for (uint64_t b = 0; b < cur; ++b) {
                for (int r = 0; r < K; ++r) {
                    const auto& dr = drafts[b * K + static_cast<size_t>(r)];
                    const uint32_t* dw = dr.readout.data<uint32_t>();
                    if (!dw[0]) throw std::runtime_error("multistep draft failed");
                    sampling::Params vp = sp;
                    vp.seed = sp.seed + start + b;
                    vp.abs_pos = 10 + static_cast<uint64_t>(r);
                    verify_all.push_back(sampling::rejection_verify_row0(
                        target_arrs[static_cast<size_t>(r)],
                        dr.q_probs,
                        dw[1], vp, {}, {}, sampling::no_extra_seen, static_cast<uint32_t>(r)));
                }
            }
            mx::eval(verify_all);

            for (uint64_t b = 0; b < cur; ++b) {
                uint32_t y0 = 0;
                uint32_t y1 = 0;
                for (int r = 0; r < K; ++r) {
                    const uint32_t* vw = verify_all[b * K + static_cast<size_t>(r)].data<uint32_t>();
                    if (!vw[0]) throw std::runtime_error("multistep verify failed");
                    const uint32_t tok = vw[2];
                    step_counts[static_cast<size_t>(r)][tok]++;
                    if (r == 0) y0 = tok;
                    if (r == 1) y1 = tok;
                }
                joint01_counts[static_cast<size_t>(y0 * V + y1)]++;
            }
        }

        for (int r = 0; r < K; ++r) {
            const auto st = evaluate_distribution(
                step_counts[static_cast<size_t>(r)], expected_p[static_cast<size_t>(r)]);
            const double limit = chi2_threshold_1e4(st.df);
            if (st.illegal != 0 || !(st.tvd < 0.015) || !(st.chi2 < limit)) {
                throw std::runtime_error(std::string("multistep ") + sc.name + " step " +
                                         std::to_string(r) + " failed: tvd=" + std::to_string(st.tvd) +
                                         " chi2=" + std::to_string(st.chi2) + "/" + std::to_string(limit));
            }
        }
        const auto jst = evaluate_distribution(joint01_counts, joint01_expected);
        const double jlimit = chi2_threshold_1e4(jst.df);
        if (jst.illegal != 0 || !(jst.tvd < 0.015) || !(jst.chi2 < jlimit)) {
            throw std::runtime_error(std::string("multistep ") + sc.name + " joint(Y0,Y1) failed: tvd=" +
                                     std::to_string(jst.tvd) + " chi2=" + std::to_string(jst.chi2) +
                                     "/" + std::to_string(jlimit));
        }
    }
    std::cout << "  [step_index_multistep] step_index=0..4 GPU==CPU 0-ULP and K=4 chi2/TVD OK\n";
}
} // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    std::cout << "Running native_mtp_rejection_sampling...\n";
    run_statistical_suite();
    run_rng_independence_suite();
    run_session_determinism_and_rollback_suite();
    run_batch_parity_suite();
    run_step_index_multistep_suite();
    std::cout << "PASS native_mtp_rejection_sampling\n";
    return 0;
}
