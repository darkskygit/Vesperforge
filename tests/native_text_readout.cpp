#include "text_readout.hpp"

#include <cassert>
#include <cmath>
#include <optional>
#include <limits>
#include <string_view>
#include <vector>

namespace mx = mlx::core;

int main() {
    mx::set_default_device(mx::Device::cpu);

    // Match the Flash Next vocabulary. Put tied maxima far apart and test the tail.
    std::vector<float> scores(248320, -9.0F);
    for (auto dtype : {mx::float32, mx::float16, mx::bfloat16}) {
        auto read = [&](uint32_t expected) {
            auto row = mx::astype(mx::array(scores.data(), {1, static_cast<int>(scores.size())}), dtype);
            std::vector<float> logits(scores.size());
            assert(vf::read_text_scores(row, {}) == expected);
            assert(vf::read_text_scores(row, logits) == expected);
            assert(logits == scores);
        };

        scores[17] = scores.back() = -1.0F;
        read(17);
        scores.back() = 2.0F;
        read(static_cast<uint32_t>(scores.size() - 1));

        for (float invalid : {std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity()}) {
            scores[975] = invalid;
            auto row = mx::astype(mx::array(scores.data(), {1, static_cast<int>(scores.size())}), dtype);
            std::vector<float> logits(scores.size());
            for (auto output : {std::span<float>{}, std::span<float>{logits}}) {
                bool rejected = false;
                try {
                    vf::read_text_scores(row, output);
                } catch (const std::runtime_error& error) {
                    rejected = std::string_view(error.what()) == "non-finite text logits";
                }
                assert(rejected);
            }
        }
        scores[975] = -9.0F;
    }

    auto zeros = mx::array({-0.0F, 0.0F});
    assert(vf::read_text_scores(zeros, {}) == 0);

    // A health record reports the device-side summary and replaces the non-finite error.
    for (auto dev : {mx::Device::cpu, mx::Device::gpu}) {
        mx::set_default_device(dev);
        for (auto dtype : {mx::float32, mx::bfloat16, mx::float16}) {
            std::vector<float> row(1024, -4.0F);
            row[3] = 6.0F;
            row[700] = 5.0F;
            vf::precision::Health health{};
            vf::precision::Context context;
            context.health = &health;
            context.health_lanes = 1;
            std::optional<mx::array> captured;
            context.scores = &captured;
            vf::precision::Scope scope(context);
            auto scores = mx::astype(mx::array(row.data(), {1, 1024}), dtype);
            std::vector<float> logits(row.size());
            for (auto output : {std::span<float>{}, std::span<float>{logits}}) {
                assert(vf::read_text_scores(scores, output) == 3);
                assert(health.finite == 1);
                assert(std::abs(health.top1_logit - 6.0F) < 1e-6F);
                assert(std::abs(health.margin - 1.0F) < 1e-6F);
                float expected = 0;
                for (float value : row) {
                    expected += std::exp(value - 6.0F);
                }
                assert(std::abs(health.lse - (6.0F + std::log(expected))) < 2e-4F);
                assert(captured && captured->size() == 1024);
            }
            for (float invalid : {std::numeric_limits<float>::quiet_NaN(),
                                  std::numeric_limits<float>::infinity(),
                                  -std::numeric_limits<float>::infinity()}) {
                row[11] = invalid;
                auto bad = mx::astype(mx::array(row.data(), {1, 1024}), dtype);
                vf::read_text_scores(bad, {});
                assert(health.finite == 0);
            }

            // Full 248,320-vocab multi-chunk tie-breaking and margin check.
            std::vector<float> big(248320, -9.0F);
            big[17] = -1.0F;
            big.back() = -1.0F;
            auto big_ties = mx::astype(mx::array(big.data(), {1, 248320}), dtype);
            assert(vf::read_text_scores(big_ties, {}) == 17);
            assert(health.finite == 1);
            assert(std::abs(health.margin) < 1e-6F);
            big.back() = 2.0F;
            auto big_tail = mx::astype(mx::array(big.data(), {1, 248320}), dtype);
            assert(vf::read_text_scores(big_tail, {}) == 248319);
            assert(std::abs(health.margin - 3.0F) < 1e-6F);
        }
    }
}
