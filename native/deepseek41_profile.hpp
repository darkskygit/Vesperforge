#pragma once

#include "dsv41_bf16_gemv.hpp"
#include "dsv41_mxfp8_gemv.hpp"
#include "text_weights.hpp"

#include <array>
#include <chrono>
#include <initializer_list>
#include <map>
#include <memory>
#include <tuple>

namespace vf::dsv41 {

enum class DecodePhase {
    engram, dense, swa, indexer, sparse, ffn_prep, routed, shared, ffn_post, readout, count,
};

class DecodeProfile {
public:
    using Clock = std::chrono::steady_clock;
    explicit DecodeProfile(int width);
    ~DecodeProfile();

    void roots(DecodePhase phase, std::initializer_list<Array> arrays);
    void submit_layer();
    void finish(const Array& logits);

    void projection(const Weights& weights, const std::string& key, const Array& x,
                    const char* routing);

    double engram_wait_ms = 0;

private:
    struct GpuSpan;
    void submit(DecodePhase phase, std::vector<Array> arrays);

    int width_;
    Clock::time_point start_ = Clock::now();
    double encode_ms_ = 0;
    std::array<std::vector<Array>, static_cast<size_t>(DecodePhase::count)> roots_;
    std::vector<std::pair<DecodePhase, std::shared_ptr<GpuSpan>>> spans_;
    using Projection = std::tuple<std::string, std::string, std::string, std::string,
                                  int, int, int, int>;
    std::map<Projection, size_t> projections_;
};

inline thread_local DecodeProfile* decode_profile = nullptr;

inline Array decode_linear(const Weights& weights, const Array& x, const std::string& key,
                           bool exact_lanes) {
    const bool fast_companion = x.ndim() == 2 && x.shape(0) <= 6 && weights.has_fast(key);
    if (exact_lanes && !fast_companion && !weights.is_iq4_nl(key)) {
        if (!weights.has(key + ".scales")) {
            if (auto shared = bf16_gemv::project(x, weights.get(key + ".weight"))) {
                if (auto* profile = decode_profile) {
                    profile->projection(weights, key, x, "dsv41_bf16_gemv");
                }
                return *shared;
            }
        } else if (!weights.affine(key) && !weights.global_scale(key)) {
            if (auto shared = mxfp8_gemv::project(x, weights.get(key + ".weight"),
                                                  weights.get(key + ".scales"),
                                                  weights.quant(key), weights.mode(key))) {
                if (auto* profile = decode_profile) {
                    profile->projection(weights, key, x, "dsv41_mxfp8_gemv");
                }
                return *shared;
            }
        }
    }
    if (auto* profile = decode_profile) {
        const auto row_calls = row_exact_qmv::calls;
        auto result = weights.linear(x, key, exact_lanes);
        profile->projection(weights, key, x,
            row_calls != row_exact_qmv::calls ? "row_exact_qmv" :
            !weights.has(key + ".scales") ? "matmul" :
            weights.global_scale(key) ? "gather_qmm" : "stock_qmv");
        return result;
    }
    return weights.linear(x, key, exact_lanes);
}

inline Array decode_expert(const Weights& weights, const Array& x, const Array& ids,
                           const std::string& key, bool sorted = false) {
    if (auto* profile = decode_profile) {
        profile->projection(weights, key, x, weights.has(key + ".scales") ? "gather_qmm" : "gather_mm");
    }
    return weights.expert(x, ids, key, sorted);
}

}  // namespace vf::dsv41
