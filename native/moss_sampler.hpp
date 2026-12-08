#pragma once

// Clean-room Euler and UniPC-style second-order flow-matching samplers.
// The multistep predictor-corrector formulation adapts Zhao et al. (NeurIPS 2023,
// UniPC bh2, MIT) to rectified-flow sigma schedules with step-independent limiting
// second-order corrector weights, without referencing third-party implementation code.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>

#ifndef VF_MOSS_SAMPLER_NO_MLX
#include "moss.hpp"
#endif

namespace vf::moss {

enum class Sampler : int32_t {
    euler = 0,
    unipc = 1,
};

inline bool is_valid_sampler(int32_t raw) noexcept {
    return raw == static_cast<int32_t>(Sampler::euler)
        || raw == static_cast<int32_t>(Sampler::unipc);
}

inline Sampler sampler_from_raw(int32_t raw) {
    if (!is_valid_sampler(raw)) {
        throw std::invalid_argument("Invalid MOSS sampler code");
    }
    return static_cast<Sampler>(raw);
}

// Log-SNR coordinate for flow matching x_t = (1 - sigma) * x_0 + sigma * eps.
// Only finite for strictly interior sigmas in (0, 1).
inline bool has_finite_flow_lambda(double sigma) noexcept {
    return std::isfinite(sigma) && sigma > 0.0 && sigma < 1.0;
}

inline double flow_lambda(double sigma) noexcept {
    return std::log((1.0 - sigma) / sigma);
}

struct UnipcPredictorCoeffs {
    float cx = 0.0f;
    float c0 = 0.0f;
    float c1 = 0.0f;
    bool use_second_order = false;
};

struct UnipcCorrectorCoeffs {
    float cx = 0.0f;
    float c0 = 0.0f;
    float c1 = 0.0f;
    float c2 = 0.0f;
    bool use_second_order = false;
};

// UniPC-Flow bh2 predictor coefficients in data-prediction form.
// Steps from (sigma, lam) to (next_sigma, lam_next) with optional previous point lam_prev.
inline UnipcPredictorCoeffs compute_unipc_bh2_predictor(
    double sigma,
    double next_sigma,
    double lam,
    double lam_next,
    bool has_prev_lam,
    double lam_prev) noexcept {
    const double h = lam_next - lam;
    const double alpha_next = 1.0 - next_sigma;
    const double bh = -std::expm1(-h);
    const double cx = next_sigma / sigma;
    const double scale = alpha_next * bh;

    constexpr double min_ratio = 1e-6;
    if (has_prev_lam && h > 0.0) {
        const double h_prev = lam - lam_prev;
        const double r = h_prev / h;
        if (std::isfinite(r) && r > min_ratio) {
            const double half_inv_r = 0.5 / r;
            const double w0 = 1.0 + half_inv_r;
            const double w1 = -half_inv_r;
            return UnipcPredictorCoeffs{
                static_cast<float>(cx),
                static_cast<float>(scale * w0),
                static_cast<float>(scale * w1),
                true,
            };
        }
    }

    return UnipcPredictorCoeffs{
        static_cast<float>(cx),
        static_cast<float>(scale),
        0.0f,
        false,
    };
}

// UniPC-Flow bh2 corrector coefficients in data-prediction form.
// Corrects step (sigma_prev, lam_prev) -> (sigma, lam) using newly evaluated x0_hat at sigma.
inline UnipcCorrectorCoeffs compute_unipc_bh2_corrector(
    double sigma_prev,
    double sigma,
    double lam_prev,
    double lam,
    bool has_prev2_lam,
    double lam_prev2) noexcept {
    const double h_prev = lam - lam_prev;
    const double alpha = 1.0 - sigma;
    const double bh = -std::expm1(-h_prev);
    const double cx = sigma / sigma_prev;
    const double scale = alpha * bh;

    constexpr double min_ratio = 1e-6;
    if (has_prev2_lam && h_prev > 0.0) {
        const double h_prev2 = lam_prev - lam_prev2;
        const double r = h_prev2 / h_prev;
        if (std::isfinite(r) && r > min_ratio) {
            const double denom = 6.0 * (1.0 + r);
            const double w0 = (3.0 * r + 2.0) / denom;
            const double w1 = (3.0 * r + 1.0) / (6.0 * r);
            const double w2 = -1.0 / (6.0 * r * (1.0 + r));
            return UnipcCorrectorCoeffs{
                static_cast<float>(cx),
                static_cast<float>(scale * w0),
                static_cast<float>(scale * w1),
                static_cast<float>(scale * w2),
                true,
            };
        }
    }

    return UnipcCorrectorCoeffs{
        static_cast<float>(cx),
        static_cast<float>(scale * 0.5),
        static_cast<float>(scale * 0.5),
        0.0f,
        false,
    };
}

// Clean-room flow-matching sampler with transactional step commit and rollback.
// Replaying step k after a numerical fallback never duplicates history entries.
template <typename Tensor, typename Ops>
class FlowSampler {
public:
    explicit FlowSampler(Sampler kind = Sampler::euler) : kind_(kind) {}

    Sampler kind() const noexcept { return kind_; }
    size_t history_size() const noexcept { return history_size_; }

    void reset() {
        history_size_ = 0;
        history_[0].reset();
        history_[1].reset();
        prev_corrected_x_.reset();
        pending_.reset();
    }

    void begin_step(size_t step_index) {
        pending_.reset();
        active_step_ = step_index;
    }

    void rollback_step() {
        pending_.reset();
    }

    Tensor step(size_t step_index, const Tensor& x, const Tensor& flow, float sigma, float next_sigma) {
        if (kind_ == Sampler::euler) {
            pending_.reset();
            return Ops::euler_update(x, flow, next_sigma - sigma);
        }

        pending_.reset();
        active_step_ = step_index;

        const double s = static_cast<double>(sigma);
        const double sn = static_cast<double>(next_sigma);
        const bool has_lam = has_finite_flow_lambda(s);
        const double lam = has_lam ? flow_lambda(s) : 0.0;
        const Tensor x0_hat = Ops::data_prediction(x, sigma, flow);

        // Exact terminal update at sigma_N = 0.0 avoids log(0), NaN/Inf and dead corrector work.
        if (sn <= 0.0) {
            pending_.emplace(PendingUpdate{
                step_index,
                x,
                HistoryEntry{s, lam, has_lam, x0_hat},
            });
            return x0_hat;
        }

        // Corrector refines x at sigma using the newly evaluated x0_hat before stepping forward.
        Tensor x_corr = x;
        if (step_index >= 1 && has_lam && history_size_ >= 1
            && history_[0].has_value() && history_[0]->has_lam && prev_corrected_x_.has_value()) {
            const auto& prev = *history_[0];
            const double h_prev = lam - prev.lam;
            if (h_prev > 0.0 && prev.sigma > 0.0) {
                const bool has_prev2 = history_size_ >= 2
                    && history_[1].has_value()
                    && history_[1]->has_lam;
                const double lam_prev2 = has_prev2 ? history_[1]->lam : 0.0;
                const auto cc = compute_unipc_bh2_corrector(
                    prev.sigma, s, prev.lam, lam, has_prev2, lam_prev2);
                if (cc.use_second_order) {
                    x_corr = Ops::linear_comb4(
                        cc.cx, *prev_corrected_x_,
                        cc.c0, x0_hat,
                        cc.c1, prev.x0_hat,
                        cc.c2, history_[1]->x0_hat);
                } else {
                    x_corr = Ops::linear_comb3(
                        cc.cx, *prev_corrected_x_,
                        cc.c0, x0_hat,
                        cc.c1, prev.x0_hat);
                }
            }
        }

        // Stage the candidate history update without mutating committed state until commit_step().
        pending_.emplace(PendingUpdate{
            step_index,
            x_corr,
            HistoryEntry{s, lam, has_lam, x0_hat},
        });

        // At sigma_0 = 1.0 (lambda = -inf), take a first-order Euler step and record x0_hat.
        if (!has_lam) {
            return Ops::euler_update(x_corr, flow, next_sigma - sigma);
        }

        const double lam_next = flow_lambda(sn);
        const bool has_prev_lam = history_size_ >= 1
            && history_[0].has_value()
            && history_[0]->has_lam;
        const double lam_prev = has_prev_lam ? history_[0]->lam : 0.0;
        const auto pc = compute_unipc_bh2_predictor(
            s, sn, lam, lam_next, has_prev_lam, lam_prev);
        if (pc.use_second_order) {
            return Ops::linear_comb3(
                pc.cx, x_corr,
                pc.c0, x0_hat,
                pc.c1, history_[0]->x0_hat);
        }
        return Ops::linear_comb2(pc.cx, x_corr, pc.c0, x0_hat);
    }

    void commit_step() {
        if (kind_ == Sampler::euler || !pending_.has_value()) {
            pending_.reset();
            return;
        }
        if (history_size_ >= 1) {
            history_[1] = std::move(history_[0]);
        }
        history_[0] = std::move(pending_->entry);
        history_size_ = std::min<size_t>(history_size_ + 1, 2);
        prev_corrected_x_ = std::move(pending_->prev_corrected_x);
        pending_.reset();
    }

    template <typename EvalFn>
    void for_each_state_tensor(EvalFn&& fn) const {
        if (prev_corrected_x_.has_value()) {
            fn(*prev_corrected_x_);
        }
        for (size_t i = 0; i < history_size_; ++i) {
            if (history_[i].has_value()) {
                fn(history_[i]->x0_hat);
            }
        }
    }

private:
    struct HistoryEntry {
        double sigma = 0.0;
        double lam = 0.0;
        bool has_lam = false;
        Tensor x0_hat;
    };

    struct PendingUpdate {
        size_t step_index = 0;
        Tensor prev_corrected_x;
        HistoryEntry entry;
    };

    Sampler kind_ = Sampler::euler;
    size_t active_step_ = 0;
    size_t history_size_ = 0;
    std::array<std::optional<HistoryEntry>, 2> history_;
    std::optional<Tensor> prev_corrected_x_;
    std::optional<PendingUpdate> pending_;
};

#ifndef VF_MOSS_SAMPLER_NO_MLX
struct MlxSamplerOps {
    static Array euler_update(const Array& x, const Array& flow, float dt) {
        return x + dt * flow;
    }

    static Array data_prediction(const Array& x, float sigma, const Array& flow) {
        return x - sigma * flow;
    }

    static Array linear_comb2(float a, const Array& x, float b, const Array& y) {
        return a * x + b * y;
    }

    static Array linear_comb3(
        float a, const Array& x,
        float b, const Array& y,
        float c, const Array& z) {
        return a * x + b * y + c * z;
    }

    static Array linear_comb4(
        float a, const Array& x,
        float b, const Array& y,
        float c, const Array& z,
        float d, const Array& w) {
        return a * x + b * y + c * z + d * w;
    }
};

using MossSampler = FlowSampler<Array, MlxSamplerOps>;

inline void eval_moss_sampler_state(const MossSampler& sampler, const Array& latent) {
    std::vector<Array> tensors;
    tensors.reserve(4);
    tensors.push_back(latent);
    sampler.for_each_state_tensor([&](const Array& t) {
        tensors.push_back(t);
    });
    mx::eval(tensors);
}
#endif

} // namespace vf::moss
