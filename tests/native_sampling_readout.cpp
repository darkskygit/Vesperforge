// Stateless sampling readout and MTP S1 stop rollback (GPU).
//
//   readout   device Philox + Gumbel-max readout == host FP32 reference (FP32 and BF16 rows,
//             one and four lanes, masks, temperature / top-k / top-p, 64-bit positions)
//             and the native batch readout callback across two to four lanes
//   s1 [--layers L]
//             an MTP verification whose row 0 is a request stop token commits only row 0:
//             the next turn continued from that session matches a plain-decode session
//             bit for bit (one-lane and batched verification), while the same step without
//             the stop rule commits the terminal input and diverges
//   (no command runs both)
//
// c++ -std=c++20 -O2 -Inative -Itests -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" native/deepseek41.cpp tests/native_sampling_readout.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -framework Foundation \
//   -framework Metal -o target/native_sampling_readout

// The synthetic Flash-Next trunk and MTP head builders (and text.cpp) come from the batch MTP
// test; its command-line driver is renamed out of the way.
#define main flash_batch_mtp_main
#include "native_flash_batch_mtp.cpp"
#undef main

#include "sampling_readout.hpp"

#include <unordered_set>

extern "C" void vf_text_session_set_stops(void* session, const uint32_t* ids, size_t count) noexcept;

namespace {
namespace sampling = vf::sampling;

struct ScopedEnv {
    const char* name;
    bool had_prev = false;
    std::string prev;

    ScopedEnv(const char* key, const char* value) : name(key) {
        if (const char* old = std::getenv(name)) {
            had_prev = true;
            prev = old;
        }
        setenv(name, value, 1);
    }

    ~ScopedEnv() {
        if (had_prev) {
            setenv(name, prev.c_str(), 1);
        } else {
            unsetenv(name);
        }
    }
};

struct ScopedDevice {
    mx::Device prev;
    explicit ScopedDevice(mx::Device target) : prev(mx::default_device()) {
        mx::set_default_device(target);
    }
    ~ScopedDevice() { mx::set_default_device(prev); }
};

bool memcmp_u32(const mx::array& actual, const mx::array& expected) {
    if (actual.shape() != expected.shape() || actual.dtype() != expected.dtype()) {
        return false;
    }
    auto a = mx::contiguous(actual);
    auto b = mx::contiguous(expected);
    mx::eval(a, b);
    return std::memcmp(a.data<uint8_t>(), b.data<uint8_t>(), a.nbytes()) == 0;
}

std::unordered_set<const void*> poison_u32_pool(const mx::Shape& shape, int count = 8) {
    mx::synchronize();
    mx::clear_cache();
    size_t elems = 1;
    for (const int dim : shape) {
        elems *= static_cast<size_t>(dim);
    }
    std::vector<uint32_t> host(elems, 0x7fc00000u);
    std::unordered_set<const void*> addrs;
    {
        std::vector<mx::array> junk;
        junk.reserve(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            auto buf = mx::array(host.data(), shape, mx::uint32);
            mx::eval(buf);
            addrs.insert(buf.data<void>());
            junk.push_back(std::move(buf));
        }
        mx::synchronize();
    }
    mx::synchronize();
    return addrs;
}

uint32_t q20(float top_p) {
    if (!(top_p < 1.0f)) {
        return sampling::top_p_one;
    }
    return std::clamp(static_cast<uint32_t>(std::lround(top_p * 1048576.0f)), 1u, sampling::top_p_one);
}

struct Case {
    float temperature;
    uint32_t top_k;
    float top_p;
    int mask;  // 0 none, 1 dense random, 2 sparse random, 3 single token
    float presence_penalty;
    int seen;  // 0 none, 1 sparse random (includes top tokens), 2 dense random
};

std::vector<uint32_t> make_mask(int kind, int vocab, std::mt19937_64& rng, uint32_t& single) {
    const int words = (vocab + 31) / 32;
    std::vector<uint32_t> mask(words, 0);
    auto set = [&](int id) { mask[id >> 5] |= 1u << (id & 31); };
    if (kind == 1) {
        for (int id = 0; id < vocab; ++id) {
            if (rng() % 10 < 3) set(id);
        }
    } else if (kind == 2) {
        for (int i = 0; i < 17; ++i) set(static_cast<int>(rng() % vocab));
    } else if (kind == 3) {
        single = static_cast<uint32_t>(rng() % vocab);
        set(static_cast<int>(single));
    }
    return mask;
}

int run_readout() {
    ScopedEnv v2_on("VESPERFORGE_SAMPLING_READOUT_V2", "1");
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(size_t{64} << 20);
    const std::vector<Case> cases{
        {0.0f, 0, 1.0f, 0, 0.0f, 0}, {0.0f, 0, 1.0f, 1, 0.0f, 0}, {1.0f, 0, 1.0f, 0, 0.0f, 0},
        {0.7f, 0, 1.0f, 0, 0.0f, 0}, {0.7f, 40, 1.0f, 0, 0.0f, 0}, {1.0f, 0, 0.9f, 0, 0.0f, 0},
        {0.6f, 20, 0.95f, 0, 0.0f, 0}, {1.6f, 0, 0.5f, 1, 0.0f, 0}, {1.0f, 1, 1.0f, 0, 0.0f, 0},
        {0.8f, 0, 1.0f, 1, 0.0f, 0}, {1.2f, 50, 0.8f, 2, 0.0f, 0}, {1.0f, 0, 1.0f, 3, 0.0f, 0},
        {0.9f, 0, 1e-6f, 0, 0.0f, 0}, {1.0f, 5000, 1.0f, 0, 0.0f, 0}, {0.3f, 3000, 0.9f, 1, 0.0f, 0},
        {0.25f, 0, 0.97f, 0, 0.0f, 0}, {0.25f, 7, 1.0f, 0, 0.0f, 0}, {4.0f, 100000, 0.99f, 0, 0.0f, 0},
        // presence_penalty coverage: temp=0 penalized greedy, positive/negative penalty, mask + top-k/top-p.
        {0.0f, 0, 1.0f, 0, 1.5f, 1}, {0.0f, 0, 1.0f, 1, -1.5f, 1}, {0.7f, 40, 1.0f, 0, 1.25f, 1},
        {1.0f, 0, 0.9f, 0, -1.0f, 2}, {1.6f, 0, 0.5f, 1, 2.0f, 1}, {0.8f, 0, 1.0f, 1, 0.75f, 2},
        {1.2f, 50, 0.8f, 2, -2.0f, 1}, {0.3f, 3000, 0.9f, 1, 1.5f, 1},
    };
    const std::vector<uint64_t> positions{0, 1, 4097, 262143, 1048575, 1048577, uint64_t{1} << 40,
                                          ~uint64_t{0} - 3};
    uint64_t checked = 0, device_rows = 0, differ = 0;
    std::mt19937_64 rng(2026);
    for (const int vocab : {1000, 151936, 248320}) {
        for (const bool bf16 : {false, true}) {
            for (size_t c = 0; c < cases.size(); ++c) {
                const auto& kase = cases[c];
                // Logits with a peaked head, ties and a long tail (scaled normal, a few repeats).
                std::normal_distribution<float> normal(0.0f, 2.5f);
                std::vector<float> row(vocab);
                for (auto& v : row) v = normal(rng);
                for (int i = 0; i < 8; ++i) row[rng() % vocab] = 14.0f + 0.25f * (i % 3);
                auto scores = mx::array(row.data(), {1, vocab}, mx::float32);
                if (bf16) {
                    scores = mx::astype(scores, mx::bfloat16);
                    auto back = mx::astype(scores, mx::float32);
                    mx::eval(back);
                    std::copy_n(back.data<float>(), vocab, row.data());
                }
                uint32_t single = 0;
                const auto mask = make_mask(kase.mask, vocab, rng, single);
                uint32_t seen_unused = 0;
                auto seen = make_mask(kase.seen, vocab, rng, seen_unused);
                if (kase.seen) {
                    const size_t top_id = static_cast<size_t>(
                        std::max_element(row.begin(), row.end()) - row.begin());
                    seen[top_id >> 5] |= 1u << (top_id & 31);
                }
                for (const auto pos : positions) {
                    const uint32_t flags = (kase.mask ? sampling::flag_mask : 0u) |
                                           (kase.seen ? sampling::flag_seen : 0u);
                    sampling::Params p{0x5eed0000ull + c, pos, kase.temperature, q20(kase.top_p), kase.top_k,
                                       flags, kase.presence_penalty, 0u};
                    const auto mask_span = kase.mask ? std::span<const uint32_t>(mask)
                                                     : std::span<const uint32_t>{};
                    const auto seen_span = kase.seen ? std::span<const uint32_t>(seen)
                                                     : std::span<const uint32_t>{};
                    const auto want = sampling::reference_sample(row, p, mask_span, seen_span);
                    auto out = sampling::sample_readout(scores, {&p, 1}, mask_span, seen_span);
                    mx::eval(out);
                    const auto* words = out.data<uint32_t>();
                    ++device_rows;
                    CHECK(want.has_value() && words[0] == 1u && words[1] == *want,
                          "vocab %d %s case %zu pos %llu: device {%u,%u} reference %d", vocab,
                          bf16 ? "bf16" : "f32", c, (unsigned long long)pos, words[0], words[1],
                          want ? static_cast<int>(*want) : -1);
                    if (kase.mask == 3) {
                        CHECK(words[1] == single, "single-token mask picked %u, not %u", words[1], single);
                    }
                    if (kase.mask) {
                        CHECK((mask[words[1] >> 5] >> (words[1] & 31)) & 1u, "picked a masked-out token");
                    }
                    differ += words[1] != static_cast<uint32_t>(
                        std::max_element(row.begin(), row.end()) - row.begin());
                    ++checked;
                }
            }
        }
        // Four lanes in one dispatch, each with its own parameters and mask.
        constexpr int lanes = 4;
        std::vector<float> rows(static_cast<size_t>(lanes) * vocab);
        std::normal_distribution<float> normal(0.0f, 3.0f);
        for (auto& v : rows) v = normal(rng);
        std::vector<sampling::Params> params;
        std::vector<uint32_t> masks;
        std::vector<uint32_t> seens;
        for (int lane = 0; lane < lanes; ++lane) {
            uint32_t single = 0;
            const auto m = make_mask(lane == 2 ? 1 : 0, vocab, rng, single);
            masks.insert(masks.end(), m.begin(), m.end());
            if (lane != 2) {
                std::fill(masks.end() - m.size(), masks.end(), 0u);
            }
            const bool use_seen = lane == 0 || lane == 2;
            uint32_t seen_unused = 0;
            auto s = make_mask(use_seen ? 1 : 0, vocab, rng, seen_unused);
            if (!use_seen) {
                std::fill(s.begin(), s.end(), 0u);
            } else {
                const auto lane_row = std::span(rows).subspan(static_cast<size_t>(lane) * vocab, vocab);
                const size_t top_id = static_cast<size_t>(
                    std::max_element(lane_row.begin(), lane_row.end()) - lane_row.begin());
                s[top_id >> 5] |= 1u << (top_id & 31);
            }
            seens.insert(seens.end(), s.begin(), s.end());
            const uint32_t flags = (lane == 2 ? sampling::flag_mask : 0u) |
                                   (use_seen ? sampling::flag_seen : 0u);
            const float penalty = lane == 0 ? 1.75f : (lane == 2 ? -1.25f : 0.0f);
            params.push_back({uint64_t(lane) * 77, uint64_t(1000 + lane), lane == 0 ? 0.0f : 0.9f,
                              q20(lane == 3 ? 0.7f : 1.0f), lane == 1 ? 30u : 0u, flags, penalty, 0u});
        }
        const size_t words = (vocab + 31) / 32;
        const std::array<const uint32_t*, lanes> lane_masks{nullptr, nullptr, masks.data() + 2 * words, masks.data() + 3 * words};
        const std::array<size_t, lanes> lengths{0, 0, words, words};
        const std::array<const uint32_t*, lanes> lane_seens{seens.data(), nullptr, seens.data() + 2 * words, nullptr};
        const std::array<size_t, lanes> seen_lengths{words, 0, words, 0};
        std::array<uint32_t, lanes> expected{};
        for (int lane = 0; lane < lanes; ++lane) {
            const auto mask = lane == 2 ? std::span<const uint32_t>(lane_masks[lane], words)
                                        : std::span<const uint32_t>{};
            const auto seen = (lane == 0 || lane == 2) ? std::span<const uint32_t>(lane_seens[lane], words)
                                                       : std::span<const uint32_t>{};
            const auto row = std::span(rows).subspan(static_cast<size_t>(lane) * vocab, vocab);
            auto scores = mx::array(row.data(), {1, vocab}, mx::float32);
            const auto want = sampling::reference_sample(row, params[lane], mask, seen);
            expected[lane] = sampling::read_sampled(
                scores, params[lane], mask, seen, {}, [](const auto&... out) { mx::eval(out...); });
            ++device_rows;
            CHECK(want == expected[lane], "vocab %d lane %d: singleton differs from reference", vocab, lane);
        }
        for (int width : {2, 3, 4}) {
            std::array<uint32_t, lanes> tokens{};
            std::array<uint8_t, lanes> good{};
            const vf::BatchSampling sample{
                params.data(), lane_masks.data(), lengths.data(), lane_seens.data(), seen_lengths.data(), good.data()};
            auto read = [&] {
                const auto scores = mx::array(rows.data(), {width, vocab}, mx::float32);
                int evals = 0;
                vf::read_batch_scores(scores, std::span(tokens).first(width), {}, [&](const auto&... out) {
                    ++evals;
                    mx::eval(out...);
                }, vocab, "test", &sample);
                CHECK(evals == 1, "expected one readout evaluation");
            };
            read();
            for (int lane = 0; lane < width; ++lane) {
                CHECK(good[lane] && tokens[lane] == expected[lane],
                      "vocab %d width %d lane %d differs from singleton", vocab, width, lane);
                ++checked;
                ++device_rows;
            }
            if (width == 4) {
                params[3].flags = sampling::flag_mask; // All-zero mask.
                rows[vocab] = std::numeric_limits<float>::quiet_NaN();
                read();
                CHECK(!good[1] && !good[3], "non-finite and empty-mask lanes must fail");
                CHECK(good[0] && tokens[0] == expected[0] && good[2] && tokens[2] == expected[2],
                      "a failed lane changed a healthy lane's token");
            }
        }
        mx::synchronize();
        mx::clear_cache();
    }
    // Failure rows: a non-finite allowed logit and an empty mask both report ok = 0.
    {
        std::vector<float> row(4096, 0.5f);
        row[17] = std::numeric_limits<float>::quiet_NaN();
        sampling::Params p{1, 2, 1.0f, sampling::top_p_one, 0, 0, 0.0f, 0};
        row.resize(8192, 0.5f);
        const std::array params{p, p};
        auto out = sampling::sample_readout(mx::array(row.data(), {2, 4096}, mx::float32), params, {});
        mx::eval(out);
        CHECK(out.data<uint32_t>()[0] == 0u, "a NaN logit was sampled");
        CHECK(out.data<uint32_t>()[2] == 1u, "a NaN logit failed the healthy lane");
        std::vector<uint32_t> empty(128, 0);
        row[17] = 0.0f;
        p.flags = sampling::flag_mask;
        out = sampling::sample_readout(mx::array(row.data(), {1, 4096}, mx::float32), {&p, 1}, empty);
        mx::eval(out);
        CHECK(out.data<uint32_t>()[0] == 0u, "an empty mask produced a token");
        // A NaN outside the mask does not matter.
        std::vector<uint32_t> some(128, 0);
        some[0] = 0b1000;
        row[17] = std::numeric_limits<float>::quiet_NaN();
        out = sampling::sample_readout(mx::array(row.data(), {1, 4096}, mx::float32), {&p, 1}, some);
        mx::eval(out);
        CHECK(out.data<uint32_t>()[0] == 1u && out.data<uint32_t>()[1] == 3u, "masked NaN broke the readout");
    }
    // Hardening checks: raw uint16 BF16 extremes, non-4 vocab tail, ties, mask and seen,
    // qNaN pool reuse, lazy strided slice, hit counter, env switch, CPU and dtype fallback.
    {
        constexpr int lanes = 4;
        constexpr int vocab = 1029;
        constexpr int words = (vocab + 31) / 32;
        std::vector<uint16_t> raw_bits(static_cast<size_t>(lanes) * vocab, 0x3f80u);
        // Lane 0: raw extremes with ties at -0.0, +0.0, 0x0001 and 0x7f7f.
        raw_bits[0] = 0x8000u;
        raw_bits[1] = 0x0000u;
        raw_bits[2] = 0x0001u;
        raw_bits[17] = 0x7f7fu;
        raw_bits[513] = 0x7f7fu;
        raw_bits[1028] = 0x7f7fu;
        // Lane 1: masked-out qNaN and ties with presence penalty.
        raw_bits[vocab + 5] = 0x7fc0u;
        raw_bits[vocab + 11] = 0x4120u;
        raw_bits[vocab + 12] = 0x4120u;
        raw_bits[vocab + 1028] = 0x4120u;
        // Lane 2: unmasked qNaN must fail only lane 2.
        raw_bits[2 * vocab + 77] = 0x7fc0u;
        // Lane 3: negative-zero and subnormal extremes in sampled mode.
        for (int c = 0; c < vocab; ++c) {
            raw_bits[3 * vocab + c] = (c & 1) ? 0x8000u : 0x0001u;
        }
        raw_bits[3 * vocab + 1025] = 0x3f80u;
        raw_bits[3 * vocab + 1028] = 0x3f80u;

        auto bf16_scores = mx::view(mx::array(raw_bits.data(), {lanes, vocab}, mx::uint16), mx::bfloat16);
        auto f32_copy = mx::astype(bf16_scores, mx::float32);
        mx::eval(bf16_scores, f32_copy);

        std::vector<uint32_t> masks(static_cast<size_t>(lanes) * words, ~uint32_t{0});
        masks[words + (5 >> 5)] &= ~(1u << (5 & 31));
        std::vector<uint32_t> seens(static_cast<size_t>(lanes) * words, 0u);
        seens[words + (11 >> 5)] |= 1u << (11 & 31);
        seens[3 * words + (1025 >> 5)] |= 1u << (1025 & 31);

        const std::array<sampling::Params, lanes> ext_params{{
            {0x101ull, 17ull, 0.0f, sampling::top_p_one, 0u, 0u, 0.0f, 0u},
            {0x202ull, 19ull, 0.7f, q20(0.95f), 20u, sampling::flag_mask | sampling::flag_seen, 1.5f, 0u},
            {0x303ull, 23ull, 0.8f, q20(0.90f), 10u, 0u, 0.0f, 0u},
            {0x404ull, 29ull, 1.0f, q20(0.95f), 0u, sampling::flag_seen, -1.5f, 0u},
        }};

        mx::array stock_out = mx::zeros({lanes, 2}, mx::uint32);
        {
            ScopedEnv off("VESPERFORGE_SAMPLING_READOUT_V2", "0");
            const auto before = sampling::v2_calls.load(std::memory_order_relaxed);
            stock_out = sampling::sample_readout(bf16_scores, ext_params, masks, seens);
            mx::eval(stock_out);
            CHECK(sampling::v2_calls.load(std::memory_order_relaxed) == before,
                  "VESPERFORGE_SAMPLING_READOUT_V2=0 still incremented v2_calls");
        }
        {
            const auto before = sampling::v2_calls.load(std::memory_order_relaxed);
            auto v2_out = sampling::sample_readout(bf16_scores, ext_params, masks, seens);
            mx::eval(v2_out);
            CHECK(sampling::v2_calls.load(std::memory_order_relaxed) - before == 1u,
                  "sampling v2 did not increment v2_calls");
            CHECK(memcmp_u32(v2_out, stock_out), "sampling v2 extremes differ from stock");
            const auto* out_w = v2_out.data<uint32_t>();
            CHECK(out_w[0] == 1u && out_w[1] == 17u, "lane 0 tie or 0x7f7f extreme mismatch");
            CHECK(out_w[2] == 1u && out_w[4] == 0u && out_w[6] == 1u,
                  "masked or unmasked qNaN status mismatch");
            for (int l = 0; l < lanes; ++l) {
                const auto ref = sampling::reference_sample(
                    {f32_copy.data<float>() + static_cast<size_t>(l) * vocab, vocab}, ext_params[l],
                    std::span<const uint32_t>(masks).subspan(static_cast<size_t>(l) * words, words),
                    std::span<const uint32_t>(seens).subspan(static_cast<size_t>(l) * words, words));
                CHECK(ref.has_value() == (out_w[2 * l] == 1u) &&
                          (!ref || out_w[2 * l + 1] == *ref),
                      "sampling v2 extremes lane %d differs from host reference", l);
            }
        }
        // 8-block qNaN pool reuse for greedy and sampled modes.
        for (const float temp : {0.0f, 0.7f}) {
            std::array<sampling::Params, lanes> pool_params = ext_params;
            for (auto& pp : pool_params) {
                pp.temperature = temp;
                pp.top_k = temp > 0.0f ? 20u : 0u;
                pp.top_p_q20 = temp > 0.0f ? q20(0.95f) : sampling::top_p_one;
            }
            mx::array pool_ref = mx::zeros({lanes, 2}, mx::uint32);
            {
                ScopedEnv off("VESPERFORGE_SAMPLING_READOUT_V2", "0");
                pool_ref = sampling::sample_readout(bf16_scores, pool_params, masks, seens);
                mx::eval(pool_ref);
            }
            const auto poisoned = poison_u32_pool({lanes, 2});
            const auto before = sampling::v2_calls.load(std::memory_order_relaxed);
            auto pool_got = sampling::sample_readout(bf16_scores, pool_params, masks, seens);
            mx::eval(pool_got);
            CHECK(sampling::v2_calls.load(std::memory_order_relaxed) - before == 1u,
                  "qNaN pool check did not dispatch v2");
            CHECK(poisoned.contains(pool_got.data<void>()),
                  "qNaN pool check did not reuse poisoned buffer");
            CHECK(memcmp_u32(pool_got, pool_ref), "qNaN pool check output mismatch");
        }
        // Lazy non-contiguous slice with stride {vocab * 2, 2}.
        {
            std::vector<uint16_t> wide_bits(static_cast<size_t>(lanes) * vocab * 2, 0x7fc0u);
            for (int l = 0; l < lanes; ++l) {
                for (int c = 0; c < vocab; ++c) {
                    wide_bits[(static_cast<size_t>(l) * vocab + c) * 2] =
                        raw_bits[static_cast<size_t>(l) * vocab + c];
                }
            }
            auto wide = mx::view(mx::array(wide_bits.data(), {lanes, vocab * 2}, mx::uint16), mx::bfloat16);
            mx::eval(wide);
            auto lazy_slice = mx::slice(wide, {0, 0}, {lanes, vocab * 2}, {1, 2});
            CHECK(!lazy_slice.is_available(), "expected unevaluated lazy slice for sampling");
            const auto before = sampling::v2_calls.load(std::memory_order_relaxed);
            auto got = sampling::sample_readout(lazy_slice, ext_params, masks, seens);
            mx::eval(got);
            CHECK(sampling::v2_calls.load(std::memory_order_relaxed) - before == 1u,
                  "lazy slice did not dispatch v2");
            CHECK(memcmp_u32(got, stock_out), "lazy slice sampling mismatch");
            mx::eval(lazy_slice);
            CHECK(!lazy_slice.flags().row_contiguous && lazy_slice.strides().size() == 2 &&
                      lazy_slice.strides()[1] == 2,
                  "lazy slice was not non-contiguous with stride 2");
        }
        // Row-contiguous offset-1 slices ([1:9] -> [1, 8] and [1:1025] -> [1, 1024]) test
        // scalar-aligned packed4 loads when the base pointer is shifted by one element.
        for (const int slice_v : {8, 1024}) {
            for (const bool use_bf16 : {false, true}) {
                std::vector<float> buf(static_cast<size_t>(slice_v) + 1);
                for (size_t i = 0; i < buf.size(); ++i) {
                    buf[i] = std::sin(static_cast<float>(i) * 0.137f) * 3.0f;
                }
                auto base = mx::array(buf.data(), {slice_v + 1}, mx::float32);
                if (use_bf16) {
                    base = mx::astype(base, mx::bfloat16);
                }
                mx::eval(base);
                auto shifted = mx::reshape(mx::slice(base, {1}, {slice_v + 1}), {1, slice_v});
                mx::eval(shifted);
                CHECK(shifted.flags().row_contiguous, "expected row-contiguous offset-1 slice");
                for (const float temp : {0.0f, 0.7f}) {
                    sampling::Params sp{0x99ull, 31ull, temp, temp > 0.0f ? q20(0.95f) : sampling::top_p_one,
                                        temp > 0.0f ? 20u : 0u, 0u, 0.0f, 0u};
                    mx::array ref_out = mx::zeros({1, 2}, mx::uint32);
                    {
                        ScopedEnv off("VESPERFORGE_SAMPLING_READOUT_V2", "0");
                        ref_out = sampling::sample_readout(shifted, {&sp, 1}, {});
                        mx::eval(ref_out);
                    }
                    const auto before = sampling::v2_calls.load(std::memory_order_relaxed);
                    auto got_out = sampling::sample_readout(shifted, {&sp, 1}, {});
                    mx::eval(got_out);
                    CHECK(sampling::v2_calls.load(std::memory_order_relaxed) - before == 1u,
                          "offset-1 slice did not dispatch v2");
                    CHECK(memcmp_u32(got_out, ref_out),
                          "offset-1 slice parity mismatch v=%d bf16=%d temp=%.1f", slice_v,
                          int(use_bf16), temp);
                }
            }
        }
        // Tiny vocab (numel < 8, where MLX binds inp in constant address space) must work on v2.
        {
            const std::array<float, 4> tiny_row{1.0f, 3.5f, 2.0f, 3.5f};
            const std::array<uint32_t, 1> tiny_seen{0b0010u};
            sampling::Params tp{7, 11, 0.0f, sampling::top_p_one, 0u, sampling::flag_seen, 2.0f, 0u};
            const auto before = sampling::v2_calls.load(std::memory_order_relaxed);
            auto tiny_out = sampling::sample_readout(
                mx::array(tiny_row.data(), {1, 4}, mx::float32), {&tp, 1}, {}, tiny_seen);
            mx::eval(tiny_out);
            CHECK(sampling::v2_calls.load(std::memory_order_relaxed) - before == 1u,
                  "tiny vocab did not dispatch v2");
            CHECK(tiny_out.data<uint32_t>()[0] == 1u && tiny_out.data<uint32_t>()[1] == 3u,
                  "tiny vocab constant-address-space readout mismatch");
        }
        // CPU and unsupported dtype fallback must not increment v2_calls.
        {
            ScopedDevice cpu(mx::Device::cpu);
            const auto before = sampling::v2_calls.load(std::memory_order_relaxed);
            auto cpu_out = sampling::sample_readout(bf16_scores, ext_params, masks, seens);
            mx::eval(cpu_out);
            CHECK(sampling::v2_calls.load(std::memory_order_relaxed) == before,
                  "CPU fallback incremented v2_calls");
            CHECK(memcmp_u32(cpu_out, stock_out), "CPU fallback output mismatch");
        }
        {
            std::vector<int32_t> int_row(64, 1);
            int_row[9] = 42;
            sampling::Params ip{1, 2, 0.0f, sampling::top_p_one, 0, 0, 0.0f, 0};
            const auto before = sampling::v2_calls.load(std::memory_order_relaxed);
            auto int_out = sampling::sample_readout(mx::array(int_row.data(), {1, 64}, mx::int32), {&ip, 1}, {});
            mx::eval(int_out);
            CHECK(sampling::v2_calls.load(std::memory_order_relaxed) == before,
                  "int32 fallback incremented v2_calls");
            CHECK(int_out.data<uint32_t>()[0] == 1u && int_out.data<uint32_t>()[1] == 9u,
                  "int32 fallback output mismatch");
        }
    }
    // Timing of the one-lane readout at a 248K vocabulary (FP32 logits stay on the device).
    {
        const int vocab = 248320;
        std::vector<float> row(vocab);
        std::normal_distribution<float> normal(0.0f, 2.5f);
        for (auto& v : row) v = normal(rng);
        auto scores = mx::astype(mx::array(row.data(), {1, vocab}, mx::float32), mx::bfloat16);
        mx::eval(scores);
        uint32_t single = 0;
        const auto mask = make_mask(1, vocab, rng, single);
        for (const bool masked : {false, true}) {
            sampling::Params p{9, 0, 0.8f, q20(0.95f), 0, masked ? sampling::flag_mask : 0u, 0.0f, 0u};
            double total = 0;
            const int reps = 40;
            for (int rep = 0; rep < reps + 5; ++rep) {
                p.abs_pos = rep;
                const auto t0 = Clock::now();
                auto out = sampling::sample_readout(scores, {&p, 1},
                    masked ? std::span<const uint32_t>(mask) : std::span<const uint32_t>{});
                mx::eval(out);
                if (rep >= 5) total += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            }
            std::printf("   one-lane readout, V=248320 BF16, top_p 0.95%s: %.3f ms\n",
                        masked ? ", mask" : "", total / reps);
        }
    }
    std::printf("   readout: %llu rows checked against the FP32 reference (%llu device rows, "
                "%llu draws differ from argmax)\n",
                (unsigned long long)checked, (unsigned long long)device_rows, (unsigned long long)differ);
    return 0;
}

// Plain-decode logits of `tokens` fed one by one from `position`.
std::vector<std::vector<float>> continue_turn(void* session, const std::vector<uint32_t>& tokens, int position) {
    std::vector<std::vector<float>> rows;
    for (size_t i = 0; i < tokens.size(); ++i) {
        std::vector<float> logits(vf::vocabulary);
        decode(session, tokens[i], position + static_cast<int>(i), logits);
        rows.push_back(std::move(logits));
    }
    return rows;
}

bool same_rows(const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].size() != b[i].size() || std::memcmp(a[i].data(), b[i].data(), 4 * a[i].size()) != 0) {
            return false;
        }
    }
    return true;
}

int run_s1(const Geo& g) {
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(size_t{512} << 20);
    auto* handle = make_model(g, true);
    std::vector<float> logits(vf::vocabulary);
    const auto ids = prompt(300, 77);
    const int P = static_cast<int>(ids.size());
    const int context = P + 64;
    auto session = [&](bool mtp) {
        void* s = nullptr;
        ok(vf_text_session_new_bounded(handle, context, &s, error_buffer, sizeof(error_buffer)), "session");
        if (mtp) ok(vf_text_mtp_enable(s, error_buffer, sizeof(error_buffer)), "mtp enable");
        return s;
    };
    // Greedy reference: seed g0, then g1 = decode(g0).
    void* plain = session(false);
    const uint32_t g0 = prefill(plain, ids, logits);
    const uint32_t g1 = decode(plain, g0, P, logits);
    // `plain` has consumed the prompt and g0: the state a turn that stops at g1 leaves.
    // The next turn feeds g1 (the turn-end token in the transcript) and new tokens.
    std::vector<uint32_t> next_turn{g1, 1201, 88000, 3, 151000, 7, 240001, 42};
    const auto expected = continue_turn(plain, next_turn, P + 1);
    std::printf("   prompt %d tokens, g0 %u, g1 %u (the stop token)\n", P, g0, g1);

    auto drafted = [&](bool stop) {
        void* s = session(true);
        CHECK(prefill(s, ids, logits) == g0, "MTP seed differs");
        if (stop) vf_text_session_set_stops(s, &g1, 1);
        uint32_t d = 0;
        ok(vf_text_mtp_draft(s, g0, &d, error_buffer, sizeof(error_buffer)), "draft");
        return s;
    };

    // One-lane verification of [g0, g1]: the draft matches, row 0 is the stop token.
    void* stopped = drafted(true);
    vf::MtpStep step{};
    ok(vf_text_verify_mtp2(stopped, g0, g1, P, 2, &step, nullptr, vf::vocabulary, 0, nullptr, error_buffer,
                           sizeof(error_buffer)), "verify (stop)");
    CHECK(step.count == 1 && step.tokens[0] == g1, "stop verify committed %u rows (token %u)", step.count,
          step.tokens[0]);
    const auto got = continue_turn(stopped, next_turn, P + 1);
    CHECK(same_rows(got, expected), "next turn after an S1 stop differs from the plain-decode session");

    // Control: without the stop rule the draft is accepted and the terminal input is committed.
    void* control = drafted(false);
    ok(vf_text_verify_mtp2(control, g0, g1, P, 2, &step, nullptr, vf::vocabulary, 0, nullptr, error_buffer,
                           sizeof(error_buffer)), "verify (control)");
    CHECK(step.count == 2, "control verify committed %u rows", step.count);
    const auto polluted = continue_turn(control, next_turn, P + 1);
    CHECK(!same_rows(polluted, expected), "control continuation unexpectedly matches (test is not sensitive)");

    // Batched verification: one lane with the stop rule, one without, same step.
    void* lane_stop = drafted(true);
    void* lane_free = drafted(false);
    std::vector<vf::MtpLane> lanes{{static_cast<vf::Session*>(lane_stop), g0, g1, P},
                                   {static_cast<vf::Session*>(lane_free), g0, g1, P}};
    std::vector<vf::MtpStep> steps(2);
    ok(vf_flash_verify_mtp2_batch(lanes.data(), lanes.size(), steps.data(), 0, nullptr, error_buffer, sizeof(error_buffer)),
       "batch verify");
    CHECK(steps[0].count == 1 && steps[0].tokens[0] == g1, "batched stop lane committed %u rows", steps[0].count);
    CHECK(steps[1].count == 2 && steps[1].tokens[0] == g1, "batched free lane committed %u rows", steps[1].count);
    CHECK(same_rows(continue_turn(lane_stop, next_turn, P + 1), expected),
          "next turn after a batched S1 stop differs from the plain-decode session");

    std::printf("   S1 stop: one-lane and W=2 batched verification keep row 0 only; %zu next-turn rows "
                "match plain decode bit for bit; control (no stop rule) diverges: %s\n",
                next_turn.size(), same_rows(polluted, expected) ? "no" : "yes");
    for (auto* s : {plain, stopped, control, lane_stop, lane_free}) vf_text_session_free(s);
    vf_text_model_free(handle);
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string command = argc > 1 && argv[1][0] != '-' ? argv[1] : "all";
    trunk_layers = 2;
    layer_pattern = "GQ";
    ple_index = 1;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--layers") trunk_layers = std::atoi(argv[i + 1]);
    }
    try {
        mx::set_default_device(mx::Device::gpu);
        if (command == "readout" || command == "all") {
            std::printf("readout\n");
            run_readout();
        }
        if (command == "s1" || command == "all") {
            std::printf("s1 (layers %d, pattern %s, PLE layer %d)\n", trunk_layers, layer_pattern.c_str(),
                        ple_index);
            run_s1(geometry("a3b"));
        }
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("%s: %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
