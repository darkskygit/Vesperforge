#include "text_readout.hpp"

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace mx = mlx::core;

namespace {

struct ScopedEnv {
    std::string name;
    std::optional<std::string> prev;

    ScopedEnv(const char* key, const char* value) : name(key) {
        if (const char* old = std::getenv(key)) {
            prev = old;
        }
        if (value) {
            setenv(key, value, 1);
        } else {
            unsetenv(key);
        }
    }

    ~ScopedEnv() {
        if (prev) {
            setenv(name.c_str(), prev->c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

struct ScopedDevice {
    mx::Device prev;
    explicit ScopedDevice(mx::Device dev) : prev(mx::default_device()) { mx::set_default_device(dev); }
    ~ScopedDevice() { mx::set_default_device(prev); }
};

void poison_u32_pool() {
    std::vector<mx::array> blocks;
    blocks.reserve(8);
    for (int i = 0; i < 8; ++i) {
        blocks.push_back(mx::full({16, 2}, static_cast<uint32_t>(0x7fc00000u), mx::uint32));
    }
    mx::eval(blocks);
}

void check_verify_readout_parity(const mx::array& scores, const std::vector<uint32_t>& exp_ok,
                                 const std::vector<uint32_t>& exp_idx) {
    const size_t lanes = exp_ok.size();
    for (const char* flag : {"1", "0"}) {
        ScopedEnv env("VESPERFORGE_VERIFY_READOUT_V2", flag);
        poison_u32_pool();
        auto out = vf::verify_readout(scores);
        mx::eval(out);
        assert(out.shape(0) == static_cast<int>(lanes) && out.shape(1) == 2);
        const auto* data = out.data<uint32_t>();
        for (size_t l = 0; l < lanes; ++l) {
            assert(data[2 * l] == exp_ok[l]);
            if (exp_ok[l] != 0u) {
                assert(data[2 * l + 1] == exp_idx[l]);
            }
        }
    }
}

void test_verify_readout_edge_cases() {
    ScopedDevice gpu(mx::Device::gpu);

    // 1. Call counter and env toggle across GPU fallback, GPU v2, and CPU.
    {
        auto row = mx::zeros({1, 64}, mx::bfloat16);
        mx::eval(row);
        {
            ScopedEnv env("VESPERFORGE_VERIFY_READOUT_V2", "0");
            const uint64_t before = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
            auto out = vf::verify_readout(row);
            mx::eval(out);
            const uint64_t after = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
            assert(after == before);
            assert(out.data<uint32_t>()[0] == 1u && out.data<uint32_t>()[1] == 0u);
        }
        {
            ScopedEnv env("VESPERFORGE_VERIFY_READOUT_V2", "1");
            assert(vf::verify_readout_v2_launchable());
            const uint64_t before = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
            auto out = vf::verify_readout(row);
            mx::eval(out);
            const uint64_t after = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
            assert(after == before + 1);
            assert(out.data<uint32_t>()[0] == 1u && out.data<uint32_t>()[1] == 0u);
        }
        {
            ScopedDevice cpu(mx::Device::cpu);
            ScopedEnv env("VESPERFORGE_VERIFY_READOUT_V2", "1");
            const uint64_t before = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
            auto out = vf::verify_readout(row);
            mx::eval(out);
            const uint64_t after = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
            assert(after == before);
            assert(out.data<uint32_t>()[0] == 1u && out.data<uint32_t>()[1] == 0u);
        }
    }

    // 1b. Direct parity against stock mx::argmax and mx::all(mx::isfinite) on V >= 8 (including V % 4 == 2)
    // with extreme, subnormal, signed-zero, and non-finite inputs, plus GPU NonFiniteTextLogits throw check.
    for (auto dtype : {mx::float32, mx::float16, mx::bfloat16}) {
        const float max_fin = dtype == mx::float16 ? 65504.0F : 3.38953139e38F;
        const float subnormal = dtype == mx::float16 ? 5.96046448e-8F : 1.0e-40F;
        for (int vocab : {10, 4098}) {
            std::vector<float> rows(4 * static_cast<size_t>(vocab), -max_fin);
            // Lane 0: finite subnormal peak with tie at tail.
            rows[0 * vocab + 3] = subnormal;
            rows[0 * vocab + vocab - 1] = subnormal;
            // Lane 1: finite max_fin at tail (V % 4 == 2 tail element).
            rows[1 * vocab + vocab - 1] = max_fin;
            // Lane 2: non-finite NaN at tail.
            rows[2 * vocab + vocab - 1] = std::numeric_limits<float>::quiet_NaN();
            // Lane 3: non-finite +Inf at interior.
            rows[3 * vocab + 5] = std::numeric_limits<float>::infinity();

            auto mat = mx::astype(mx::array(rows.data(), {4, vocab}), dtype);
            mx::eval(mat);
            auto stock_finite = mx::astype(mx::all(mx::isfinite(mat), -1), mx::uint32);
            auto stock_argmax = mx::astype(mx::argmax(mat, -1), mx::uint32);
            mx::eval(stock_finite, stock_argmax);
            const auto* sf = stock_finite.data<uint32_t>();
            const auto* sa = stock_argmax.data<uint32_t>();

            auto check_mat = [&](const char* env_val, uint64_t expected_delta) {
                ScopedEnv env("VESPERFORGE_VERIFY_READOUT_V2", env_val);
                const uint64_t before = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
                auto got = vf::verify_readout(mat);
                mx::eval(got);
                const uint64_t after = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
                assert(after == before + expected_delta);
                const auto* gd = got.data<uint32_t>();
                for (int l = 0; l < 4; ++l) {
                    assert(gd[2 * l] == sf[l]);
                    if (sf[l] != 0u) {
                        assert(gd[2 * l + 1] == sa[l]);
                    }
                }
            };
            check_mat(nullptr, 1u);
            check_mat("0", 0u);
        }

        // GPU !observe non-finite single row must throw NonFiniteTextLogits via read_text_scores.
        for (float invalid : {std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity()}) {
            std::vector<float> bad_vals(4098, -1.0F);
            bad_vals[4097] = invalid;
            auto bad = mx::astype(mx::array(bad_vals.data(), {1, 4098}), dtype);
            mx::eval(bad);
            auto check_bad = [&](const char* env_val, uint64_t expected_delta) {
                ScopedEnv env("VESPERFORGE_VERIFY_READOUT_V2", env_val);
                const uint64_t before = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
                bool threw = false;
                try {
                    vf::read_text_scores(bad, {});
                } catch (const vf::NonFiniteTextLogits& err) {
                    threw = std::string_view(err.what()) == "non-finite text logits";
                }
                const uint64_t after = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
                assert(threw);
                assert(after == before + expected_delta);
            };
            check_bad(nullptr, 1u);
            check_bad("0", 0u);
        }
    }

    // 2. Non-4-multiple and tiny vocabularies, ties, +0/-0, all -Inf, NaN, +Inf.
    for (auto dtype : {mx::float32, mx::float16, mx::bfloat16}) {
        for (int vocab : {1, 3, 7, 8, 9, 151937, 151939}) {
            std::vector<float> vals(static_cast<size_t>(vocab), -5.0F);
            const uint32_t first_tie = vocab > 1 ? 1u : 0u;
            vals[first_tie] = 3.0F;
            vals.back() = 3.0F;
            auto row = mx::astype(mx::array(vals.data(), {1, vocab}), dtype);
            mx::eval(row);
            check_verify_readout_parity(row, {1u}, {first_tie});
            assert(vf::read_text_scores(row, {}) == first_tie);

            vals.back() = 4.0F;
            auto row_tail = mx::astype(mx::array(vals.data(), {1, vocab}), dtype);
            mx::eval(row_tail);
            check_verify_readout_parity(row_tail, {1u}, {static_cast<uint32_t>(vocab - 1)});
            assert(vf::read_text_scores(row_tail, {}) == static_cast<uint32_t>(vocab - 1));
        }

        // +0.0 and -0.0 tie must pick the lowest index.
        std::vector<float> zeros(32, -1.0F);
        zeros[5] = -0.0F;
        zeros[19] = 0.0F;
        auto zrow = mx::astype(mx::array(zeros.data(), {1, 32}), dtype);
        mx::eval(zrow);
        check_verify_readout_parity(zrow, {1u}, {5u});

        // Multi-lane mixed finite, all -Inf, NaN, and +Inf.
        constexpr int lanes = 4;
        constexpr int vocab = 4099;
        std::vector<float> batch(lanes * vocab, -2.0F);
        batch[0 * vocab + 77] = 5.0F;
        batch[0 * vocab + 4098] = 5.0F;
        std::fill_n(batch.begin() + 1 * vocab, vocab, -std::numeric_limits<float>::infinity());
        batch[2 * vocab + 1234] = std::numeric_limits<float>::quiet_NaN();
        batch[3 * vocab + 4098] = std::numeric_limits<float>::infinity();
        auto brow = mx::astype(mx::array(batch.data(), {lanes, vocab}), dtype);
        mx::eval(brow);
        check_verify_readout_parity(brow, {1u, 0u, 0u, 0u}, {77u, 0u, 0u, 0u});
    }

    // 3. 1D offset-1 slice with row_contiguous && (ptr % 8) == 2 for 16-bit types.
    for (auto dtype : {mx::bfloat16, mx::float16}) {
        constexpr int n = 4099;
        std::vector<float> buf(n + 1, -3.0F);
        buf[0] = 99.0F;
        buf[1 + 2051] = 7.0F;
        buf[1 + n - 1] = 7.0F;
        auto base = mx::astype(mx::array(buf.data(), {n + 1}), dtype);
        mx::eval(base);
        auto sliced = mx::slice(base, {1}, {n + 1});
        mx::eval(sliced);
        assert(sliced.flags().row_contiguous);
        const auto ptr_val = reinterpret_cast<uintptr_t>(sliced.data<uint16_t>());
        assert((ptr_val % 8u) == 2u);
        check_verify_readout_parity(sliced, {1u}, {2051u});
        assert(vf::read_text_scores(sliced, {}) == 2051u);
    }

    // 4. Independent factory lambda producing a lazy non-contiguous strided slice.
    for (auto dtype : {mx::float32, mx::bfloat16, mx::float16}) {
        auto make_lazy_strided = [dtype]() {
            std::vector<float> vals(2 * 64, -4.0F);
            vals[0 * 64 + 2 * 13] = 8.0F;
            vals[1 * 64 + 2 * 29] = 9.0F;
            auto mat = mx::astype(mx::array(vals.data(), {2, 64}), dtype);
            mx::eval(mat);
            return mx::slice(mat, {0, 0}, {2, 64}, {1, 2});
        };
        for (const char* flag : {"1", "0"}) {
            ScopedEnv env("VESPERFORGE_VERIFY_READOUT_V2", flag);
            poison_u32_pool();
            auto lazy = make_lazy_strided();
            assert(!lazy.is_available());
            auto out = vf::verify_readout(lazy);
            mx::eval(out);
            assert(out.data<uint32_t>()[0] == 1u && out.data<uint32_t>()[1] == 13u);
            assert(out.data<uint32_t>()[2] == 1u && out.data<uint32_t>()[3] == 29u);
            mx::eval(lazy);
            assert(!lazy.flags().row_contiguous && lazy.strides().size() == 2 &&
                   lazy.strides()[1] == 2);
        }
    }
}

}  // namespace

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

    test_verify_readout_edge_cases();
}
