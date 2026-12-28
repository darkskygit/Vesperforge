#include "sampling_readout.hpp"
#include "text_readout.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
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

void test_lazy_constrained_readout_and_mechanical_checks() {
    ScopedDevice gpu(mx::Device::gpu);

    // Check 1: 4B-offset 1D flat slice -> reshape -> eval hard-asserting
    // flags().row_contiguous && offset() == 4u + call counter +1 + ENV=0 stock 0-ULP parity.
    for (auto dtype : {mx::bfloat16, mx::float16}) {
        constexpr int lanes = 4;
        constexpr int vocab = 4098;
        constexpr int total = lanes * vocab;
        std::vector<float> buf(static_cast<size_t>(2 + total), -6.0F);
        buf[0] = 999.0F;
        buf[1] = std::numeric_limits<float>::quiet_NaN();
        buf[2 + 0 * vocab + 19] = 4.5F;
        buf[2 + 0 * vocab + 4097] = 4.5F;
        buf[2 + 1 * vocab + 4097] = 7.25F;
        buf[2 + 2 * vocab + 513] = std::numeric_limits<float>::quiet_NaN();
        buf[2 + 3 * vocab + 1025] = std::numeric_limits<float>::infinity();

        auto flat = mx::astype(mx::array(buf.data(), {2 + total}), dtype);
        mx::eval(flat);
        auto sliced = mx::reshape(mx::slice(flat, {2}, {2 + total}), {lanes, vocab});
        mx::eval(sliced);
        assert(sliced.flags().row_contiguous && sliced.offset() == 4u);
        assert((reinterpret_cast<uintptr_t>(sliced.data<uint16_t>()) % 16u) == 4u);

        mx::array out_v2 = mx::zeros({lanes, 2}, mx::uint32);
        {
            ScopedEnv env("VESPERFORGE_VERIFY_READOUT_V2", "1");
            const uint64_t before = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
            out_v2 = vf::verify_readout(sliced);
            mx::eval(out_v2);
            const uint64_t after = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
            assert(after == before + 1u);
        }
        mx::array out_stock = mx::zeros({lanes, 2}, mx::uint32);
        {
            ScopedEnv env("VESPERFORGE_VERIFY_READOUT_V2", "0");
            const uint64_t before = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
            out_stock = vf::verify_readout(sliced);
            mx::eval(out_stock);
            const uint64_t after = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
            assert(after == before);
        }
        const auto* v2 = out_v2.data<uint32_t>();
        const auto* st = out_stock.data<uint32_t>();
        const uint32_t exp_ok[lanes] = {1u, 1u, 0u, 0u};
        const uint32_t exp_idx[lanes] = {19u, 4097u, 0u, 0u};
        for (int l = 0; l < lanes; ++l) {
            assert(v2[2 * l] == st[2 * l] && v2[2 * l] == exp_ok[l]);
            if (exp_ok[l]) {
                assert(v2[2 * l + 1] == st[2 * l + 1] && v2[2 * l + 1] == exp_idx[l]);
            }
        }
    }

    // Check 2: Row-isolated qNaN / +Inf / -Inf / smallest positive subnormal (0x0001) / -0.0.
    for (auto dtype : {mx::float32, mx::bfloat16, mx::float16}) {
        constexpr int lanes = 6;
        constexpr int vocab = 4098;
        std::vector<float> rows(lanes * vocab, -10.0F);
        // Row 0: -0.0 vs +0.0 tie keeps lower index.
        rows[0 * vocab + 11] = -0.0F;
        rows[0 * vocab + 200] = 0.0F;
        // Row 1: smallest positive subnormal (0x0001) beats negative finite background.
        uint32_t sub_f32_bits = 0x00000001u;
        float sub_f32 = 0.0F;
        std::memcpy(&sub_f32, &sub_f32_bits, sizeof(sub_f32));
        float sub_val = sub_f32;
        if (dtype == mx::float16) {
            sub_val = std::ldexp(1.0F, -24);  // fp16 0x0001
        } else if (dtype == mx::bfloat16) {
            sub_val = std::ldexp(1.0F, -133); // bf16 0x0001
        }
        rows[1 * vocab + 5] = -1.0F;
        rows[1 * vocab + 3001] = sub_val;
        // Row 2: isolated qNaN.
        rows[2 * vocab + 77] = std::numeric_limits<float>::quiet_NaN();
        // Row 3: isolated +Inf.
        rows[3 * vocab + 88] = std::numeric_limits<float>::infinity();
        // Row 4: isolated -Inf.
        rows[4 * vocab + 99] = -std::numeric_limits<float>::infinity();
        // Row 5: finite normal row unaffected by neighboring non-finite rows.
        rows[5 * vocab + 4097] = 3.5F;

        auto mat = mx::astype(mx::array(rows.data(), {lanes, vocab}), dtype);
        mx::eval(mat);
        check_verify_readout_parity(mat, {1u, 1u, 0u, 0u, 0u, 1u}, {11u, 3001u, 0u, 0u, 0u, 4097u});
    }

    // Check 3: Empty input / CPU / ENV=0 negative cases.
    {
        auto empty = mx::zeros({0, 64}, mx::bfloat16);
        mx::eval(empty);
        ScopedEnv env("VESPERFORGE_VERIFY_READOUT_V2", "1");
        const uint64_t before = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
        auto out = vf::verify_readout(empty);
        mx::eval(out);
        const uint64_t after = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
        assert(out.shape(0) == 0 && out.shape(1) == 2 && after == before);
    }
    {
        ScopedDevice cpu(mx::Device::cpu);
        auto row = mx::array({-2.0F, 5.0F, 1.0F, 5.0F}, {1, 4});
        mx::eval(row);
        ScopedEnv env("VESPERFORGE_VERIFY_READOUT_V2", "1");
        const uint64_t before = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
        auto out = vf::verify_readout(row);
        mx::eval(out);
        assert(vf::verify_readout_v2_calls.load(std::memory_order_relaxed) == before);
        assert(out.data<uint32_t>()[0] == 1u && out.data<uint32_t>()[1] == 1u);
    }

    // Check 4: Lazy constrained 0-ULP parity on 248,320 vocab (31 KB TokenMask) across:
    // (a) all-allowed fast path (0 mask uploads),
    // (b) first violation at row 3 (single-row slice fallback),
    // (c) artificial qNaN injected at an ALLOWED position (must reject as non-finite),
    // (d) artificial qNaN/+Inf/-Inf injected at a DISALLOWED position (must succeed with exact allowed argmax).
    constexpr int vocab = 248320;
    constexpr int rows = 8;
    constexpr size_t words = (vocab + 31) / 32;

    struct RowMasks {
        std::vector<std::vector<uint32_t>> masks;
        std::vector<uint32_t> advanced;
        uint64_t fill_calls = 0;
    };
    auto make_oracle = [](RowMasks& state) {
        vf::GreedyGrammarOracle oracle{};
        oracle.ctx = &state;
        oracle.check_and_advance = [](void* ctx, int row, uint32_t tok) -> bool {
            auto& s = *static_cast<RowMasks*>(ctx);
            const auto& m = s.masks[static_cast<size_t>(row)];
            const bool ok = (tok >> 5) < m.size() && ((m[tok >> 5] >> (tok & 31u)) & 1u) != 0u;
            if (ok) {
                s.advanced.push_back(tok);
            }
            return ok;
        };
        oracle.fill_mask = [](void* ctx, int row, uint32_t* out, size_t n) -> bool {
            auto& s = *static_cast<RowMasks*>(ctx);
            ++s.fill_calls;
            const auto& m = s.masks[static_cast<size_t>(row)];
            std::copy_n(m.data(), std::min(m.size(), n), out);
            return true;
        };
        oracle.advance_token = [](void* ctx, int, uint32_t tok) -> bool {
            auto& s = *static_cast<RowMasks*>(ctx);
            s.advanced.push_back(tok);
            return true;
        };
        return oracle;
    };
    auto masked_row_fn = [](const mx::array& row_scores, std::span<const uint32_t> mask_words)
        -> std::pair<bool, uint32_t> {
        vf::sampling::Params p{};
        p.temperature = 0.0F;
        p.flags = vf::sampling::flag_mask;
        auto out = vf::sampling::sample_readout(row_scores, {&p, 1}, mask_words);
        mx::eval(out);
        const auto* w = out.data<uint32_t>();
        return {w[0] != 0u, w[1]};
    };
    auto make_mask = [&](std::initializer_list<uint32_t> allowed_ids) {
        std::vector<uint32_t> m(words, 0u);
        for (uint32_t id : allowed_ids) {
            m[id >> 5] |= (1u << (id & 31u));
        }
        return m;
    };

    // Case 4a & 4b: 8 rows, rows 0..2 fast-path allowed, row 3 violates grammar (fallback to allowed 248319).
    {
        std::vector<float> logits(static_cast<size_t>(rows) * vocab, -5.0F);
        RowMasks rm;
        rm.masks.resize(rows);
        for (int r = 0; r < rows; ++r) {
            const uint32_t peak = static_cast<uint32_t>(100 + r * 37);
            logits[static_cast<size_t>(r) * vocab + peak] = 9.0F;
            if (r == 3) {
                // Disallow global peak 211; allow 42 (logit 4.0) and 248319 (logit 6.5).
                logits[static_cast<size_t>(r) * vocab + 42] = 4.0F;
                logits[static_cast<size_t>(r) * vocab + 248319] = 6.5F;
                rm.masks[r] = make_mask({42u, 248319u});
            } else {
                rm.masks[r] = make_mask({peak, 7u});
            }
        }
        auto scores = mx::astype(mx::array(logits.data(), {rows, vocab}), mx::bfloat16);
        auto readout = vf::verify_readout(scores);
        mx::eval(readout, scores);
        const auto* w = readout.data<uint32_t>();
        auto oracle = make_oracle(rm);
        std::vector<uint32_t> scratch;
        const uint64_t fast0 = vf::lazy_mask_fast_hits.load(std::memory_order_relaxed);
        const uint64_t fb0 = vf::lazy_mask_fallback_calls.load(std::memory_order_relaxed);
        for (int r = 0; r < 4; ++r) {
            auto res = vf::resolve_greedy_constrained_row(
                scores, 0, r, w[2 * r] != 0u, w[2 * r + 1], oracle, scratch, masked_row_fn);
            assert(res.ok);
            // Compare bit-for-bit against eager plain masked readout on row r.
            auto row_slice = mx::slice(scores, {r, 0}, {r + 1, vocab});
            auto [ref_ok, ref_tok] = masked_row_fn(row_slice, rm.masks[r]);
            assert(ref_ok && res.token == ref_tok);
            assert(res.used_mask == (r == 3));
        }
        assert(rm.fill_calls == 1u);
        assert(vf::lazy_mask_fast_hits.load(std::memory_order_relaxed) == fast0 + 3u);
        assert(vf::lazy_mask_fallback_calls.load(std::memory_order_relaxed) == fb0 + 1u);
    }

    // Case 4c: Artificial qNaN injected at ALLOWED token while another allowed token is global finite max.
    {
        std::vector<float> logits(vocab, -5.0F);
        logits[100] = 12.0F; // allowed & highest finite
        logits[200] = std::numeric_limits<float>::quiet_NaN(); // ALSO allowed!
        auto scores = mx::astype(mx::array(logits.data(), {1, vocab}), mx::bfloat16);
        auto readout = vf::verify_readout(scores);
        mx::eval(readout, scores);
        const auto* w = readout.data<uint32_t>();
        assert(w[0] == 0u); // verify_readout detects NaN -> never takes unconstrained fast path
        RowMasks rm;
        rm.masks.push_back(make_mask({100u, 200u}));
        auto oracle = make_oracle(rm);
        std::vector<uint32_t> scratch;
        auto res = vf::resolve_greedy_constrained_row(
            scores, 0, 0, w[0] != 0u, w[1], oracle, scratch, masked_row_fn);
        auto [ref_ok, ref_tok] = masked_row_fn(scores, rm.masks[0]);
        assert(!ref_ok && !res.ok && res.used_mask && rm.fill_calls == 1u);
    }

    // Case 4d: Artificial qNaN / +Inf / -Inf injected at DISALLOWED token while allowed tokens are finite.
    for (float bad_val : {std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity()}) {
        std::vector<float> logits(vocab, -5.0F);
        logits[100] = 8.0F;
        logits[200] = 11.0F;
        logits[300] = bad_val; // disallowed
        auto scores = mx::astype(mx::array(logits.data(), {1, vocab}), mx::bfloat16);
        auto readout = vf::verify_readout(scores);
        mx::eval(readout, scores);
        const auto* w = readout.data<uint32_t>();
        assert(w[0] == 0u);
        RowMasks rm;
        rm.masks.push_back(make_mask({100u, 200u}));
        auto oracle = make_oracle(rm);
        std::vector<uint32_t> scratch;
        auto res = vf::resolve_greedy_constrained_row(
            scores, 0, 0, w[0] != 0u, w[1], oracle, scratch, masked_row_fn);
        auto [ref_ok, ref_tok] = masked_row_fn(scores, rm.masks[0]);
        assert(ref_ok && res.ok && res.token == 200u && res.token == ref_tok && res.used_mask);
    }

    // Case 4e: row_offset > 0, vocab == 0 vs empty batch, and 1D/OOB guards on resolve_greedy_constrained_row.
    {
        auto empty_zero = vf::verify_readout(mx::zeros({0, 0}, mx::float32));
        mx::eval(empty_zero);
        assert(empty_zero.shape() == (mx::Shape{0, 2}));

        bool threw_vocab_zero = false;
        try {
            (void)vf::verify_readout(mx::zeros({2, 0}, mx::float32));
        } catch (const std::invalid_argument&) {
            threw_vocab_zero = true;
        }
        assert(threw_vocab_zero);

        std::vector<float> multi(6 * static_cast<size_t>(vocab), -4.0F);
        multi[2 * vocab + 77] = 10.0F;
        multi[3 * vocab + 88] = 12.0F;
        multi[3 * vocab + 99] = 9.0F;
        auto mscores = mx::astype(mx::array(multi.data(), {6, vocab}), mx::bfloat16);
        auto mread = vf::verify_readout(mscores);
        mx::eval(mread, mscores);
        const auto* mw = mread.data<uint32_t>();

        RowMasks rm;
        rm.masks.push_back(make_mask({77u, 99u})); // row 0 (offset 2): fast hit on 77
        rm.masks.push_back(make_mask({99u}));      // row 1 (offset 3): fallback from 88 -> 99
        auto oracle = make_oracle(rm);
        std::vector<uint32_t> scratch;
        const auto r0 = vf::resolve_greedy_constrained_row(
            mscores, 2, 0, mw[2 * 2] != 0u, mw[2 * 2 + 1], oracle, scratch, masked_row_fn);
        assert(r0.ok && !r0.used_mask && r0.token == 77u);
        const auto r1 = vf::resolve_greedy_constrained_row(
            mscores, 2, 1, mw[3 * 2] != 0u, mw[3 * 2 + 1], oracle, scratch, masked_row_fn);
        assert(r1.ok && r1.used_mask && r1.token == 99u);

        // Out-of-bounds row_offset and 1D scores must return ok=false without crashing.
        const auto oob = vf::resolve_greedy_constrained_row(
            mscores, 5, 1, true, 0u, oracle, scratch, masked_row_fn);
        assert(!oob.ok);
        auto one_d = mx::zeros({vocab}, mx::bfloat16);
        const auto bad_ndim = vf::resolve_greedy_constrained_row(
            one_d, 0, 0, true, 0u, oracle, scratch, masked_row_fn);
        assert(!bad_ndim.ok);
    }

    // Microbenchmark: 8-row lazy verify_readout (0 KB mask upload) vs eager 8-row masked sample_readout (248 KB).
    {
        std::vector<float> logits(static_cast<size_t>(rows) * vocab, -2.0F);
        for (int r = 0; r < rows; ++r) {
            logits[static_cast<size_t>(r) * vocab + 100 + r] = 9.0F;
        }
        auto scores = mx::astype(mx::array(logits.data(), {rows, vocab}), mx::bfloat16);
        mx::eval(scores);
        std::vector<uint32_t> eager_masks(static_cast<size_t>(rows) * words, 0xffffffffu);
        std::vector<vf::sampling::Params> eager_params(rows);
        for (int r = 0; r < rows; ++r) {
            eager_params[r].temperature = 0.0F;
            eager_params[r].flags = vf::sampling::flag_mask;
        }
        // Warmup
        for (int i = 0; i < 5; ++i) {
            auto a = vf::verify_readout(scores);
            auto b = vf::sampling::sample_readout(scores, eager_params, eager_masks);
            mx::eval(a, b);
        }
        constexpr int iters = 50;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            auto a = vf::verify_readout(scores);
            mx::eval(a);
        }
        const auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            auto b = vf::sampling::sample_readout(scores, eager_params, eager_masks);
            mx::eval(b);
        }
        const auto t2 = std::chrono::steady_clock::now();
        const double lazy_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        const double eager_us = std::chrono::duration<double, std::micro>(t2 - t1).count() / iters;
        std::printf(
            "PASS lazy_constrained_readout_and_mechanical_checks (4B_offset=PASS row_iso=PASS neg=PASS qNaN_boundary=PASS lazy_8x248k=%.1fus eager_8x248k=%.1fus speedup=%.2fx)\n",
            lazy_us, eager_us, eager_us / std::max(lazy_us, 0.1));
    }
}

void test_batch_text_scores() {
    auto eval_fn = [](const auto&... outputs) { mx::eval(outputs...); };

    // 1. Parity across W=1..4, BF16/FP16/FP32, V=151936/248320/256000,
    //    lowest-index tie-breaking, +0.0/-0.0 ties, margins, and counter increment.
    {
        ScopedDevice gpu(mx::Device::gpu);
        for (int vocab : {151936, 248320, 256000}) {
            for (auto dtype : {mx::bfloat16, mx::float16, mx::float32}) {
                for (int width = 1; width <= 4; ++width) {
                    std::vector<float> host(static_cast<size_t>(width) * static_cast<size_t>(vocab), -7.0F);
                    std::vector<uint32_t> expected(static_cast<size_t>(width), 0u);
                    for (int lane = 0; lane < width; ++lane) {
                        const size_t base = static_cast<size_t>(lane) * static_cast<size_t>(vocab);
                        if (lane == 0) {
                            // Lowest-index tie between interior and tail.
                            host[base + 17] = 3.5F;
                            host[base + static_cast<size_t>(vocab - 1)] = 3.5F;
                            expected[static_cast<size_t>(lane)] = 17u;
                        } else if (lane == 1) {
                            // Tail peak with distinct second-best for margin check.
                            host[base + 42] = 4.0F;
                            host[base + static_cast<size_t>(vocab - 1)] = 6.5F;
                            expected[static_cast<size_t>(lane)] = static_cast<uint32_t>(vocab - 1);
                        } else if (lane == 2) {
                            // -0.0 and +0.0 tie picks lower index.
                            host[base + 1023] = -0.0F;
                            host[base + 4099] = 0.0F;
                            expected[static_cast<size_t>(lane)] = 1023u;
                        } else {
                            // Interior peak near chunk boundary.
                            host[base + 65537] = 5.0F;
                            host[base + 65536] = 2.0F;
                            expected[static_cast<size_t>(lane)] = 65537u;
                        }
                    }
                    auto scores = mx::astype(mx::array(host.data(), {width, vocab}), dtype);
                    mx::eval(scores);

                    std::vector<uint32_t> got_fused(static_cast<size_t>(width), 0u);
                    std::vector<uint32_t> got_stock(static_cast<size_t>(width), 0u);
                    {
                        ScopedEnv env("VESPERFORGE_BATCH_VERIFY_READOUT", nullptr);
                        const uint64_t before = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
                        vf::read_batch_text_scores(scores, got_fused, {}, eval_fn, vocab, "test");
                        const uint64_t after = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
                        assert(after == before + 1u);
                    }
                    {
                        ScopedEnv env("VESPERFORGE_BATCH_VERIFY_READOUT", "0");
                        const uint64_t before = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
                        vf::read_batch_text_scores(scores, got_stock, {}, eval_fn, vocab, "test");
                        const uint64_t after = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
                        assert(after == before);
                    }
                    assert(got_fused == expected);
                    assert(got_fused == got_stock);

                    // Non-empty margins must match stock bit-for-bit on both next and margins.
                    if (width == 4 && vocab == 248320) {
                        std::vector<uint32_t> m_fused_next(static_cast<size_t>(width), 0u);
                        std::vector<uint32_t> m_stock_next(static_cast<size_t>(width), 0u);
                        std::vector<float> m_fused(static_cast<size_t>(width), -1.0F);
                        std::vector<float> m_stock(static_cast<size_t>(width), -1.0F);
                        {
                            ScopedEnv env("VESPERFORGE_BATCH_VERIFY_READOUT", nullptr);
                            const uint64_t before = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
                            vf::read_batch_text_scores(scores, m_fused_next, m_fused, eval_fn, vocab, "test");
                            assert(vf::verify_readout_v2_calls.load(std::memory_order_relaxed) == before + 1u);
                        }
                        {
                            ScopedEnv env("VESPERFORGE_BATCH_VERIFY_READOUT", "0");
                            vf::read_batch_text_scores(scores, m_stock_next, m_stock, eval_fn, vocab, "test");
                        }
                        assert(m_fused_next == expected);
                        assert(m_fused_next == m_stock_next);
                        assert(m_fused == m_stock);
                        assert(std::abs(m_fused[0] - 0.0F) < 1e-6F);
                        assert(std::abs(m_fused[1] - 2.5F) < 1e-6F);
                        assert(std::abs(m_fused[2] - 0.0F) < 1e-6F);
                        assert(std::abs(m_fused[3] - 3.0F) < 1e-6F);
                    }
                }
            }
        }

        // 2. Non-finite injection in lane 0 and lane 2 across +Inf/-Inf/qNaN:
        //    must throw and leave `next` completely untouched (exception safety).
        constexpr int width = 4;
        constexpr int vocab = 4098;
        for (auto dtype : {mx::bfloat16, mx::float16, mx::float32}) {
            for (int bad_lane : {0, 2}) {
                for (float invalid : {std::numeric_limits<float>::infinity(),
                                      -std::numeric_limits<float>::infinity(),
                                      std::numeric_limits<float>::quiet_NaN()}) {
                    std::vector<float> host(static_cast<size_t>(width) * vocab, -3.0F);
                    for (int lane = 0; lane < width; ++lane) {
                        host[static_cast<size_t>(lane) * vocab + static_cast<size_t>(10 + lane)] = 5.0F;
                    }
                    host[static_cast<size_t>(bad_lane) * vocab + 2049] = invalid;
                    auto scores = mx::astype(mx::array(host.data(), {width, vocab}), dtype);
                    mx::eval(scores);

                    for (const char* env_val : {static_cast<const char*>(nullptr), "0"}) {
                        ScopedEnv env("VESPERFORGE_BATCH_VERIFY_READOUT", env_val);
                        const std::vector<uint32_t> sentinel = {0xdead0001u, 0xdead0002u, 0xdead0003u, 0xdead0004u};
                        std::vector<uint32_t> next = sentinel;
                        bool threw = false;
                        try {
                            vf::read_batch_text_scores(scores, next, {}, eval_fn, vocab, "batch");
                        } catch (const std::runtime_error& err) {
                            threw = std::string_view(err.what()) == "non-finite batch logits";
                        }
                        assert(threw);
                        assert(next == sentinel);
                    }
                }
            }
        }

        // 3. Invalid shape check.
        {
            auto bad_shape = mx::zeros({2, 64}, mx::bfloat16);
            std::vector<uint32_t> next(3, 0u);
            bool threw = false;
            try {
                vf::read_batch_text_scores(bad_shape, next, {}, eval_fn, 64, "shape");
            } catch (const std::runtime_error& err) {
                threw = std::string_view(err.what()) == "invalid shape logits shape";
            }
            assert(threw);
        }

        // 4. Observe path (context.health != nullptr) stays on health_arrays and captures context.scores.
        {
            constexpr int w = 2;
            constexpr int v = 1024;
            std::vector<float> host(static_cast<size_t>(w) * v, -4.0F);
            host[0 * v + 9] = 6.0F;
            host[0 * v + 100] = 5.0F;
            host[1 * v + 77] = std::numeric_limits<float>::quiet_NaN();
            auto scores = mx::astype(mx::array(host.data(), {w, v}), mx::bfloat16);
            mx::eval(scores);

            vf::precision::Health health[w]{};
            std::optional<mx::array> captured;
            vf::precision::Context ctx;
            ctx.health = health;
            ctx.health_lanes = w;
            ctx.scores = &captured;
            vf::precision::Scope scope(ctx);

            std::vector<uint32_t> next(w, 0u);
            const uint64_t before = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
            vf::read_batch_text_scores(scores, next, {}, eval_fn, v, "obs");
            assert(vf::verify_readout_v2_calls.load(std::memory_order_relaxed) == before);
            assert(captured && captured->shape() == (mx::Shape{w, v}));
            assert(next[0] == 9u);
            assert(health[0].finite == 1 && std::abs(health[0].margin - 1.0F) < 1e-6F);
            assert(health[1].finite == 0);
        }
    }

    // 5. CPU fallback does not invoke GPU verify_readout_v2 and matches stock 0-ULP.
    {
        ScopedDevice cpu(mx::Device::cpu);
        constexpr int w = 3;
        constexpr int v = 256;
        std::vector<float> host(static_cast<size_t>(w) * v, -2.0F);
        host[0 * v + 5] = 4.0F;
        host[0 * v + 200] = 4.0F;
        host[1 * v + 255] = 7.0F;
        host[2 * v + 11] = -0.0F;
        host[2 * v + 99] = 0.0F;
        auto scores = mx::array(host.data(), {w, v});
        mx::eval(scores);

        std::vector<uint32_t> next(w, 0u);
        const uint64_t before = vf::verify_readout_v2_calls.load(std::memory_order_relaxed);
        vf::read_batch_text_scores(scores, next, {}, eval_fn, v, "cpu");
        assert(vf::verify_readout_v2_calls.load(std::memory_order_relaxed) == before);
        assert(next == (std::vector<uint32_t>{5u, 255u, 11u}));
    }

    std::printf("PASS test_batch_text_scores\n");
}

void bench_batch_readout() {
    ScopedDevice gpu(mx::Device::gpu);
    auto eval_fn = [](const auto&... outputs) { mx::eval(outputs...); };

    struct GridCell {
        const char* name;
        int width;
        int vocab;
        mx::Dtype dtype;
        const char* dtype_name;
    };
    const GridCell cells[] = {
        {"G1", 4, 248320, mx::bfloat16, "BF16"},
        {"G2", 4, 256000, mx::float32, "FP32"},
        {"G3", 4, 163840, mx::bfloat16, "BF16"},
        {"G4", 4, 151936, mx::bfloat16, "BF16"},
        {"G5", 2, 248320, mx::bfloat16, "BF16"},
        {"G6", 1, 248320, mx::bfloat16, "BF16"},
    };

    auto median_of = [](std::vector<double> xs) {
        std::sort(xs.begin(), xs.end());
        const size_t n = xs.size();
        return (n % 2 == 1) ? xs[n / 2] : 0.5 * (xs[n / 2 - 1] + xs[n / 2]);
    };

    std::printf("cell,W,V,dtype,a_median_us,b_median_us,speedup_pct,a_peak_bytes,b_peak_bytes,delta_peak_bytes,zero_ulp\n");
    constexpr int abba_rounds = 8;
    constexpr int warmup_iters = 20;
    constexpr int measure_iters = 80;

    for (const auto& cell : cells) {
        std::vector<float> host(static_cast<size_t>(cell.width) * static_cast<size_t>(cell.vocab), -4.0F);
        for (int lane = 0; lane < cell.width; ++lane) {
            const size_t base = static_cast<size_t>(lane) * static_cast<size_t>(cell.vocab);
            const size_t peak = static_cast<size_t>((lane * 37991 + 12345) % cell.vocab);
            host[base + peak] = 8.5F;
            host[base + static_cast<size_t>(cell.vocab - 1)] = 3.0F;
        }
        auto scores = mx::astype(mx::array(host.data(), {cell.width, cell.vocab}), cell.dtype);
        mx::eval(scores);
        mx::synchronize();

        std::vector<uint32_t> ref_a(static_cast<size_t>(cell.width), 0u);
        std::vector<uint32_t> ref_b(static_cast<size_t>(cell.width), 0u);
        {
            ScopedEnv env("VESPERFORGE_BATCH_VERIFY_READOUT", "0");
            for (int i = 0; i < warmup_iters; ++i) {
                vf::read_batch_text_scores(scores, ref_a, {}, eval_fn, cell.vocab, "bench");
            }
        }
        {
            ScopedEnv env("VESPERFORGE_BATCH_VERIFY_READOUT", nullptr);
            for (int i = 0; i < warmup_iters; ++i) {
                vf::read_batch_text_scores(scores, ref_b, {}, eval_fn, cell.vocab, "bench");
            }
        }
        const bool zero_ulp = (ref_a == ref_b);
        assert(zero_ulp);

        std::vector<double> samples_a;
        std::vector<double> samples_b;
        samples_a.reserve(abba_rounds * 2);
        samples_b.reserve(abba_rounds * 2);
        size_t peak_a = 0;
        size_t peak_b = 0;

        auto run_slot = [&](bool use_fused) -> std::pair<double, size_t> {
            ScopedEnv env("VESPERFORGE_BATCH_VERIFY_READOUT", use_fused ? nullptr : "0");
            std::vector<uint32_t> out(static_cast<size_t>(cell.width), 0u);
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < measure_iters; ++i) {
                vf::read_batch_text_scores(scores, out, {}, eval_fn, cell.vocab, "bench");
            }
            const auto t1 = std::chrono::steady_clock::now();
            const size_t peak = mx::get_peak_memory();
            assert(out == ref_a);
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / measure_iters;
            return {us, peak};
        };

        for (int r = 0; r < abba_rounds; ++r) {
            const auto [a1, pa1] = run_slot(false);
            const auto [b1, pb1] = run_slot(true);
            const auto [b2, pb2] = run_slot(true);
            const auto [a2, pa2] = run_slot(false);
            samples_a.push_back(a1);
            samples_a.push_back(a2);
            samples_b.push_back(b1);
            samples_b.push_back(b2);
            peak_a = std::max(peak_a, std::max(pa1, pa2));
            peak_b = std::max(peak_b, std::max(pb1, pb2));
        }

        const double med_a = median_of(samples_a);
        const double med_b = median_of(samples_b);
        const double speedup_pct = (med_a / med_b - 1.0) * 100.0;
        const int64_t delta_peak = static_cast<int64_t>(peak_b) - static_cast<int64_t>(peak_a);
        std::printf("%s,%d,%d,%s,%.2f,%.2f,%.2f,%zu,%zu,%lld,%s\n",
                    cell.name, cell.width, cell.vocab, cell.dtype_name,
                    med_a, med_b, speedup_pct, peak_a, peak_b,
                    static_cast<long long>(delta_peak), zero_ulp ? "true" : "false");
        std::fflush(stdout);
    }
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench-batch-readout") {
            bench_batch_readout();
            return 0;
        }
    }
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
    test_lazy_constrained_readout_and_mechanical_checks();
    test_batch_text_scores();
}
