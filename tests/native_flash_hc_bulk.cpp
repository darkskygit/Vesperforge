#include "flash_hc_bulk.hpp"

#include <array>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <unordered_set>
#include <vector>

namespace {

bool memcmp_equal(const vf::Array& actual, const vf::Array& expected) {
    namespace mx = vf::mx;
    if (actual.shape() != expected.shape() || actual.dtype() != expected.dtype()) {
        return false;
    }
    auto a = mx::contiguous(actual);
    auto b = mx::contiguous(expected);
    mx::eval(a, b);
    return std::memcmp(a.data<uint8_t>(), b.data<uint8_t>(), a.nbytes()) == 0;
}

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
    vf::mx::Device prev;
    explicit ScopedDevice(vf::mx::Device target) : prev(vf::mx::default_device()) {
        vf::mx::set_default_device(target);
    }
    ~ScopedDevice() { vf::mx::set_default_device(prev); }
};

vf::Array isolated_extreme_bf16(int rows, int cols, uint16_t fill_bits, int stride) {
    namespace mx = vf::mx;
    constexpr std::array<uint16_t, 7> extremes{
        0x0000u, 0x8000u, 0x7f80u, 0xff80u, 0x7fc0u, 0x0001u, 0x7f7fu
    };
    std::vector<uint16_t> host(static_cast<size_t>(rows) * cols, fill_bits);
    for (int r = 0; r < static_cast<int>(extremes.size()) && r < rows; ++r) {
        host[static_cast<size_t>(r) * cols + static_cast<size_t>(r * stride % cols)] = extremes[r];
    }
    auto out = mx::view(vf::Array(host.data(), {rows, cols}, mx::uint16), mx::bfloat16);
    mx::eval(out);
    return out;
}

std::unordered_set<const void*> poison_bf16_pool(const vf::mx::Shape& shape, int count = 8) {
    namespace mx = vf::mx;
    mx::synchronize();
    mx::clear_cache();
    size_t elems = 1;
    for (const int dim : shape) {
        elems *= static_cast<size_t>(dim);
    }
    std::vector<uint16_t> host(elems, uint16_t{0x7fc0u});
    std::unordered_set<const void*> addrs;
    {
        std::vector<vf::Array> junk;
        junk.reserve(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            auto buf = mx::view(vf::Array(host.data(), shape, mx::uint16), mx::bfloat16);
            mx::eval(buf);
            addrs.insert(buf.data<void>());
            junk.push_back(std::move(buf));
        }
        mx::synchronize();
    }
    mx::synchronize();
    return addrs;
}

} // namespace

bool check_up_mix() {
    namespace hc = vf::flash_hc_bulk;
    namespace mx = vf::mx;
    constexpr int rows = 65;
    const auto sample = [](const mx::Shape& shape, int seed, float scale) {
        return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale,
                                            mx::random::key(seed)), mx::bfloat16);
    };
    const bool nax = mx::metal::is_nax_available();
    int bitwise = 0, dispatched = 0, nax_bitwise = 0, total_cases = 0;
    for (int hidden : {2048, 2560}) {
        const int rank = hidden / 8;
        const auto input = sample({rows, rank}, 9443, 0.4f);
        const auto normed = sample({rows, 4 * hidden}, 8269, 1.f);
        const auto weight = sample({4 * hidden, rank}, 5051, 0.05f);
        for (int bits : {4, 5, 6, 8}) {
            for (int group : {32, 64, 128}) {
                if (rank % group != 0) {
                    // Reject non-divisible group sizes such as H=2560 rank=320 with g128.
                    if (hc::up_mix_qualified(hidden, group, bits, hc::mix_mode(hidden))) {
                        std::cerr << "up_mix_qualified accepted non-divisible group size\n";
                        return false;
                    }
                    vf::Weights bad;
                    bad.overrides.emplace("up", vf::Quant{group, bits});
                    bad.tensors.emplace("up.weight", mx::zeros({4 * hidden, rank * bits / 32}, mx::uint32));
                    bad.tensors.emplace("up.scales", mx::zeros({4 * hidden, rank / group}, mx::bfloat16));
                    bad.tensors.emplace("up.biases", mx::zeros({4 * hidden, rank / group}, mx::bfloat16));
                    const auto before = hc::mix_calls;
                    const auto declined = hc::project_up_mix(bad, "up", input, normed);
                    if (declined.has_value() || hc::mix_calls != before) {
                        std::cerr << "up_mix non-divisible group size did not decline\n";
                        return false;
                    }
                    continue;
                }
                const auto packed = mx::quantize(weight, group, bits);
                vf::Weights weights;
                weights.overrides.emplace("up", vf::Quant{group, bits});
                weights.tensors.emplace("up.weight", packed[0]);
                weights.tensors.emplace("up.scales", packed[1]);
                weights.tensors.emplace("up.biases", packed[2]);
                const auto up = weights.linear(input, "up");
                const auto before = hc::mix_calls;
                const auto fused = hc::project_up_mix(weights, "up", input, normed);
                assert(hc::mix_calls - before == static_cast<unsigned>(fused.has_value()));
                assert(nax || !fused);
                dispatched += fused.has_value();
                const auto expected = hc::reference_mix_up_mean(up, normed, {});
                const auto mixed = fused ? *fused : hc::mix_up_mean(up, normed);
                bitwise += memcmp_equal(mixed, expected);
                if (nax) {
                    const auto direct = vf::flash_hc_nax::up_mix(input, normed, packed[0], packed[1],
                                                                 packed[2], group, hc::mix_mode(hidden), {}, bits);
                    nax_bitwise += memcmp_equal(direct, expected);
                }
                ++total_cases;
            }
        }
    }

    // Check dynamic env switch, CPU fallback, unsupported shapes, lazy slice,
    // isolated per-row extremes, qNaN buffer pool reuse, and 8-layer peak memory drop.
    {
        constexpr int hidden = 2048;
        constexpr int rank = 256;
        const auto weight = sample({4 * hidden, rank}, 5099, 0.05f);
        const auto packed = mx::quantize(weight, 128, 5);
        mx::eval(packed);
        vf::Weights weights;
        weights.overrides.emplace("up", vf::Quant{128, 5});
        weights.tensors.emplace("up.weight", packed[0]);
        weights.tensors.emplace("up.scales", packed[1]);
        weights.tensors.emplace("up.biases", packed[2]);

        const auto input = sample({rows, rank}, 5101, 0.4f);
        const auto normed = sample({rows, 4 * hidden}, 5102, 1.f);
        mx::eval(input, normed);

        {
            ScopedEnv off("VESPERFORGE_FLASH_HC_UP_MIX", "0");
            const auto before = hc::mix_calls;
            const auto disabled = hc::project_up_mix(weights, "up", input, normed);
            if (disabled.has_value() || hc::mix_calls != before) {
                std::cerr << "up_mix env switch failed\n";
                return false;
            }
        }
        {
            ScopedDevice cpu(mx::Device::cpu);
            const auto before = hc::mix_calls;
            const auto on_cpu = hc::project_up_mix(weights, "up", input, normed);
            if (on_cpu.has_value() || hc::mix_calls != before) {
                std::cerr << "up_mix CPU fallback failed\n";
                return false;
            }
        }
        {
            const auto short_in = sample({32, rank}, 5103, 0.4f);
            const auto short_norm = sample({32, 4 * hidden}, 5104, 1.f);
            const auto before = hc::mix_calls;
            const auto declined = hc::project_up_mix(weights, "up", short_in, short_norm);
            if (declined.has_value() || hc::mix_calls != before) {
                std::cerr << "up_mix short-row fallback failed\n";
                return false;
            }
        }

        // Unevaluated column-strided non-contiguous lazy slice parity against an independent reference view.
        {
            const auto pad_in = sample({rows, rank * 2}, 5110, 0.4f);
            const auto pad_norm = sample({rows, 4 * hidden * 2}, 5111, 1.f);
            mx::eval(pad_in, pad_norm);
            const auto lazy_in = mx::slice(pad_in, {0, 0}, {rows, rank * 2}, {1, 2});
            const auto lazy_norm = mx::slice(pad_norm, {0, 0}, {rows, 4 * hidden * 2}, {1, 2});
            const auto ref_in = mx::slice(pad_in, {0, 0}, {rows, rank * 2}, {1, 2});
            const auto ref_norm = mx::slice(pad_norm, {0, 0}, {rows, 4 * hidden * 2}, {1, 2});
            if (lazy_in.is_available() || lazy_norm.is_available() ||
                ref_in.is_available() || ref_norm.is_available()) {
                std::cerr << "expected unevaluated lazy slice inputs for up_mix\n";
                return false;
            }
            const auto before = hc::mix_calls;
            const auto fused = hc::project_up_mix(weights, "up", lazy_in, lazy_norm);
            if (nax != fused.has_value() || hc::mix_calls != before + (nax ? 1u : 0u)) {
                std::cerr << "up_mix lazy slice dispatch mismatch\n";
                return false;
            }
            const auto up = weights.linear(ref_in, "up");
            const auto expected = hc::reference_mix_up_mean(up, ref_norm);
            if (fused && !memcmp_equal(*fused, expected)) {
                std::cerr << "up_mix lazy slice parity mismatch\n";
                return false;
            }
            mx::eval(lazy_in, lazy_norm, ref_in, ref_norm);
            if (lazy_in.flags().row_contiguous || lazy_norm.flags().row_contiguous ||
                ref_in.flags().row_contiguous || ref_norm.flags().row_contiguous) {
                std::cerr << "expected non-contiguous column-strided slice flags for up_mix\n";
                return false;
            }
        }

        // Single-row isolated extremes on down and normed separately.
        {
            const auto ext_down = isolated_extreme_bf16(64, rank, 0x3e80u, 5);
            const auto clean_norm = sample({64, 4 * hidden}, 5120, 1.f);
            mx::eval(clean_norm);
            const auto up_d = weights.linear(ext_down, "up");
            const auto ref_d = hc::reference_mix_up_mean(up_d, clean_norm);
            const auto calls_d = hc::mix_calls;
            const auto got_d = hc::project_up_mix(weights, "up", ext_down, clean_norm);
            if (got_d.has_value() != nax || hc::mix_calls != calls_d + (nax ? 1u : 0u)) {
                std::cerr << "up_mix isolated down extremes dispatch mismatch\n";
                return false;
            }
            if (got_d && !memcmp_equal(*got_d, ref_d)) {
                std::cerr << "up_mix isolated down extremes mismatch\n";
                return false;
            }

            const auto clean_down = sample({64, rank}, 5121, 0.4f);
            const auto ext_norm = isolated_extreme_bf16(64, 4 * hidden, 0x3f80u, 7);
            mx::eval(clean_down);
            const auto up_n = weights.linear(clean_down, "up");
            const auto ref_n = hc::reference_mix_up_mean(up_n, ext_norm);
            const auto calls_n = hc::mix_calls;
            const auto got_n = hc::project_up_mix(weights, "up", clean_down, ext_norm);
            if (got_n.has_value() != nax || hc::mix_calls != calls_n + (nax ? 1u : 0u)) {
                std::cerr << "up_mix isolated normed extremes dispatch mismatch\n";
                return false;
            }
            if (got_n && !memcmp_equal(*got_n, ref_n)) {
                std::cerr << "up_mix isolated normed extremes mismatch\n";
                return false;
            }

            // Force all four stream products in one column to negative zero with finite projections.
            const auto up_z = weights.linear(clean_down, "up");
            std::vector<uint16_t> norm_z_bits(static_cast<size_t>(64) * static_cast<size_t>(4 * hidden), 0x3f80u);
            constexpr int neg_zero_col = 3;
            for (int s = 0; s < 4; ++s) {
                norm_z_bits[static_cast<size_t>(s * hidden + neg_zero_col)] = 0x8000u;
            }
            auto norm_z = mx::view(vf::Array(norm_z_bits.data(), {64, 4 * hidden}, mx::uint16), mx::bfloat16);
            mx::eval(norm_z);
            const auto ref_z = hc::reference_mix_up_mean(up_z, norm_z);
            auto ref_z_bits = mx::view(mx::contiguous(ref_z), mx::uint16);
            mx::eval(ref_z_bits);
            if (ref_z_bits.data<uint16_t>()[neg_zero_col] != 0x0000u) {
                std::cerr << "up_mix all negative zero reference bit pattern mismatch\n";
                return false;
            }
            const auto standalone_calls_z = hc::mix_calls;
            const auto standalone_z = hc::mix_up_mean(up_z, norm_z);
            if (nax && hc::mix_calls != standalone_calls_z + 1u) {
                std::cerr << "up_mix standalone all negative zero dispatch mismatch\n";
                return false;
            }
            const auto calls_z = hc::mix_calls;
            const auto got_z = hc::project_up_mix(weights, "up", clean_down, norm_z);
            if (got_z.has_value() != nax || hc::mix_calls != calls_z + (nax ? 1u : 0u)) {
                std::cerr << "up_mix all negative zero dispatch mismatch\n";
                return false;
            }
            if (!memcmp_equal(standalone_z, ref_z)) {
                std::cerr << "up_mix standalone all negative zero sign mismatch\n";
                return false;
            }
            if (got_z && (!memcmp_equal(*got_z, ref_z) || !memcmp_equal(*got_z, standalone_z))) {
                std::cerr << "up_mix fused all negative zero sign mismatch\n";
                return false;
            }
        }

        // True qNaN buffer pool poisoning reuse and M=2048 16 synthetic calls peak memory drop.
        if (nax) {
            const auto up_ref = weights.linear(input, "up");
            const auto expected = hc::reference_mix_up_mean(up_ref, normed);
            mx::eval(expected);
            const auto poisoned = poison_bf16_pool({rows, hidden});
            auto got = hc::project_up_mix(weights, "up", input, normed);
            if (!got) {
                std::cerr << "up_mix pool reuse expected fused dispatch\n";
                return false;
            }
            mx::eval(*got);
            if (!poisoned.contains(got->data<void>()) || !memcmp_equal(*got, expected)) {
                std::cerr << "up_mix qNaN pool reuse verification failed\n";
                return false;
            }

            constexpr int m_peak = 2048;
            constexpr int group_calls = 16;
            const auto down_p = sample({m_peak, rank}, 5200, 0.4f);
            const auto norm_p = sample({m_peak, 4 * hidden}, 5201, 1.f);
            const auto ref_truth = hc::reference_mix_up_mean(weights.linear(down_p, "up"), norm_p);
            mx::eval(down_p, norm_p, ref_truth);

            size_t stock_peak = 0;
            {
                // Measure peak memory on the real disabled production path of 16 synthetic calls.
                ScopedEnv disable_up_mix("VESPERFORGE_FLASH_HC_UP_MIX", "0");
                mx::synchronize();
                mx::clear_cache();
                mx::reset_peak_memory();
                std::vector<vf::Array> stock_outs;
                stock_outs.reserve(group_calls);
                for (int i = 0; i < group_calls; ++i) {
                    if (hc::project_up_mix(weights, "up", down_p, norm_p).has_value()) {
                        std::cerr << "up_mix disabled peak baseline unexpectedly fused\n";
                        return false;
                    }
                    auto up = weights.linear(down_p, "up");
                    stock_outs.push_back(hc::mix_up_mean(up, norm_p));
                }
                mx::eval(stock_outs);
                mx::synchronize();
                stock_peak = mx::get_peak_memory();
                for (int i = 0; i < group_calls; ++i) {
                    if (!memcmp_equal(stock_outs[static_cast<size_t>(i)], ref_truth)) {
                        std::cerr << "up_mix disabled baseline mismatch at call " << i << '\n';
                        return false;
                    }
                }
            }

            size_t fused_peak = 0;
            {
                mx::synchronize();
                mx::clear_cache();
                mx::reset_peak_memory();
                const auto calls_before = hc::mix_calls;
                std::vector<vf::Array> fused_outs;
                fused_outs.reserve(group_calls);
                for (int i = 0; i < group_calls; ++i) {
                    auto out = hc::project_up_mix(weights, "up", down_p, norm_p);
                    if (!out) {
                        std::cerr << "up_mix peak test declined fusion\n";
                        return false;
                    }
                    fused_outs.push_back(std::move(*out));
                }
                mx::eval(fused_outs);
                mx::synchronize();
                fused_peak = mx::get_peak_memory();
                const size_t drop_mib = stock_peak > fused_peak
                    ? (stock_peak - fused_peak) / (1024u * 1024u) : 0u;
                if (hc::mix_calls - calls_before != group_calls || drop_mib < 128u) {
                    std::cerr << "up_mix M=2048 peak check failed drop_mib=" << drop_mib << '\n';
                    return false;
                }
                for (int i = 0; i < group_calls; ++i) {
                    if (!memcmp_equal(fused_outs[static_cast<size_t>(i)], ref_truth)) {
                        std::cerr << "up_mix M=2048 fused output mismatch at call " << i << '\n';
                        return false;
                    }
                }
                std::cout << "{\"up_mix_b5_g128_peak_drop_mib\":" << drop_mib
                          << ",\"group_calls\":" << group_calls << "}\n";
            }
        }
    }

    std::cout << "{\"up_mix_cases\":" << total_cases << ",\"bitwise\":" << bitwise
              << ",\"nax_available\":" << (nax ? "true" : "false")
              << ",\"nax_dispatches\":" << dispatched
              << ",\"nax_bitwise\":" << nax_bitwise << "}\n";
    return bitwise == total_cases && (!nax || (dispatched == total_cases && nax_bitwise == total_cases));
}

bool check_narrow_row_qmv() {
    namespace mx = vf::mx;
    namespace nq = vf::narrow_row_qmv;
    const auto sample = [](const mx::Shape& shape, uint64_t seed, float scale) {
        auto a = mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale,
                                               mx::random::key(seed)), mx::bfloat16);
        mx::eval(a);
        return a;
    };

    for (int group : {32, 64}) {
        for (int bits : {4, 8}) {
            for (const auto [n, k] : std::array<std::pair<int, int>, 2>{{{4, 8192}, {1, 2048}}}) {
                const auto w = sample({n, k}, 8000u + group + bits * 10 + n, 0.05f);
                const auto packed = mx::quantize(w, group, bits);
                mx::eval(packed);
                vf::Weights weights;
                weights.overrides.emplace("p", vf::Quant{group, bits});
                weights.tensors.emplace("p.weight", packed[0]);
                weights.tensors.emplace("p.scales", packed[1]);
                weights.tensors.emplace("p.biases", packed[2]);

                for (int rows : {16, 65, 256}) {
                    const auto x = sample({rows, k}, 8100u + rows + bits, 1.5f);
                    const auto before = nq::calls;
                    const auto got = weights.linear_rows(x, "p");
                    if (nq::calls - before != 1u) {
                        std::cerr << "narrow_row_qmv did not dispatch g=" << group << " b=" << bits << '\n';
                        return false;
                    }
                    const auto ref = nq::stock(x, packed[0], packed[1], packed[2], {group, bits});
                    if (!memcmp_equal(got, ref)) {
                        std::cerr << "narrow_row_qmv parity mismatch g=" << group << " b=" << bits << '\n';
                        return false;
                    }
                }
            }
        }
    }

    // Dynamic env switch, CPU fallback, unsupported shapes, lazy slice,
    // isolated per-row extremes, and qNaN buffer pool reuse on g=32.
    constexpr int n = 4, k = 8192;
    const auto w = sample({n, k}, 8500u, 0.05f);
    const auto packed = mx::quantize(w, 32, 4);
    mx::eval(packed);
    vf::Weights weights;
    weights.overrides.emplace("p", vf::Quant{32, 4});
    weights.tensors.emplace("p.weight", packed[0]);
    weights.tensors.emplace("p.scales", packed[1]);
    weights.tensors.emplace("p.biases", packed[2]);

    const auto x = sample({65, k}, 8501u, 1.5f);
    {
        ScopedEnv off("VESPERFORGE_NARROW_ROW_QMV", "0");
        const auto before = nq::calls;
        const auto got = weights.linear_rows(x, "p");
        const auto ref = nq::stock(x, packed[0], packed[1], packed[2], {32, 4});
        if (nq::calls != before || !memcmp_equal(got, ref)) {
            std::cerr << "narrow_row_qmv env switch failed\n";
            return false;
        }
    }
    {
        ScopedDevice cpu(mx::Device::cpu);
        const auto before = nq::calls;
        const auto got = weights.linear_rows(x, "p");
        mx::eval(got);
        if (nq::calls != before) {
            std::cerr << "narrow_row_qmv CPU fallback failed\n";
            return false;
        }
    }
    {
        const auto short_x = sample({15, k}, 8502u, 1.5f);
        const auto before = nq::calls;
        const auto got = weights.linear_rows(short_x, "p");
        mx::eval(got);
        if (nq::calls != before) {
            std::cerr << "narrow_row_qmv short-row fallback failed\n";
            return false;
        }
    }
    {
        const auto padded = sample({65, k + 32}, 8503u, 1.5f);
        const auto lazy_x = mx::slice(padded, {0, 0}, {65, k});
        if (lazy_x.is_available()) {
            std::cerr << "expected unevaluated lazy slice for narrow_row_qmv\n";
            return false;
        }
        const auto before = nq::calls;
        const auto got = weights.linear_rows(lazy_x, "p");
        const auto ref = nq::stock(lazy_x, packed[0], packed[1], packed[2], {32, 4});
        if (nq::calls - before != 1u || !memcmp_equal(got, ref)) {
            std::cerr << "narrow_row_qmv lazy slice parity failed\n";
            return false;
        }
    }
    {
        const auto ext_x = isolated_extreme_bf16(16, k, 0x3f80u, 13);
        const auto before = nq::calls;
        const auto got = weights.linear_rows(ext_x, "p");
        const auto ref = nq::stock(ext_x, packed[0], packed[1], packed[2], {32, 4});
        if (nq::calls - before != 1u || !memcmp_equal(got, ref)) {
            std::cerr << "narrow_row_qmv isolated extremes failed\n";
            return false;
        }
    }
    {
        const auto ref = nq::stock(x, packed[0], packed[1], packed[2], {32, 4});
        mx::eval(ref);
        const auto poisoned = poison_bf16_pool({65, n});
        const auto before = nq::calls;
        auto got = weights.linear_rows(x, "p");
        mx::eval(got);
        if (nq::calls - before != 1u || !poisoned.contains(got.data<void>()) ||
            !memcmp_equal(got, ref)) {
            std::cerr << "narrow_row_qmv qNaN pool reuse failed\n";
            return false;
        }
    }
    std::cout << "{\"narrow_row_qmv_g32_g64_ok\":true}\n";
    return true;
}

namespace {

namespace hc = vf::flash_hc_bulk;
namespace mx = vf::mx;

mx::array boundary_bf16(int rows, int cols, uint32_t seed, float scale) {
    constexpr std::array edges{0.0f, -0.0f, 0x1p-126f, -0x1p-126f, 0x1p-133f, -0x1p-133f,
                               0x1p-8f, -0x1p-8f, 1.0f, -1.0f, 32.0f, -32.0f, 128.0f, -128.0f};
    std::vector<float> values(static_cast<size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            seed = 1664525u * seed + 1013904223u;
            const int sample = static_cast<int>((seed >> 16) & 1023u) - 512;
            float v = float(sample) * (scale / 512.0f);
            if ((c == 0 || c == cols - 1 || c % 31 == 0) && (r < 2 || r % 31 == 0 || r == rows - 1)) {
                v = edges[(static_cast<size_t>(r) + c + (seed >> 27)) % edges.size()];
            }
            values[static_cast<size_t>(r) * cols + c] = v;
        }
    }
    return mx::array(values.begin(), {rows, cols}, mx::bfloat16);
}

bool check_dense_up_mix() {
    constexpr std::array rows_to_test{64, 65, 96, 127, 128, 256, 512, 1024, 2048, 4096};
    const auto sample = [](const mx::Shape& shape, uint64_t seed, float scale) {
        return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale,
                                            mx::random::key(seed)), mx::bfloat16);
    };
    const bool nax = mx::metal::is_nax_available();
    size_t cases = 0;
    size_t bitwise = 0;
    size_t dispatched = 0;
    size_t threshold_fallbacks = 0;
    for (const int hidden : {2048, 2560}) {
        const int rank = hidden / 8;
        const int width = hc::streams * hidden;
        for (const bool edge : {false, true}) {
            const auto weight = edge ? boundary_bf16(width, rank, 651u, 0.10f)
                                     : sample({width, rank}, 652u, 0.18f);
            mx::eval(weight);
            vf::Weights weights;
            weights.tensors.emplace("up.weight", weight);
            for (const int rows : rows_to_test) {
                const auto input = edge ? boundary_bf16(rows, rank, 649u, 0.12f)
                                        : sample({rows, rank}, 650u, 0.25f);
                const auto normed = edge ? boundary_bf16(rows, width, 653u, 0.8f)
                                         : sample({rows, width}, 654u, 1.15f);
                const auto before = hc::dense_up_mix_calls;
                const auto mix_before = hc::mix_calls;
                const auto fused = hc::project_up_mix(weights, "up", input, normed);
                const bool expect_fused = nax && rows != 64;
                if (fused.has_value() != expect_fused ||
                    hc::dense_up_mix_calls - before != static_cast<uint64_t>(expect_fused) ||
                    hc::mix_calls - mix_before != static_cast<uint64_t>(expect_fused)) {
                    std::cerr << "dense up-mix dispatch mismatch H=" << hidden << " rows=" << rows
                              << " edge=" << edge << '\n';
                    return false;
                }
                const auto up = mx::matmul(input, mx::transpose(weight));
                const auto expected = hc::reference_mix_up_mean(up, normed);
                const auto mixed = fused ? *fused : hc::mix_up_mean(up, normed);
                const bool exact = hc::equal_bits(mixed, expected, {});
                if (!exact) {
                    std::cerr << "dense up-mix bits differ H=" << hidden << " rows=" << rows
                              << " edge=" << edge << '\n';
                }
                ++cases;
                bitwise += exact;
                dispatched += fused.has_value();
                threshold_fallbacks += rows == 64 && !fused && exact;
            }
        }
    }
    std::cout << "{\"dense_up_mix_cases\":" << cases << ",\"bitwise\":" << bitwise
              << ",\"nax_available\":" << (nax ? "true" : "false")
              << ",\"dense_up_mix_calls\":" << dispatched
              << ",\"threshold_fallbacks_64\":" << threshold_fallbacks << "}\n";
    return cases == 40 && bitwise == cases && threshold_fallbacks == 4 &&
           dispatched == (nax ? 36u : 0u);
}

} // namespace

int main() {
    try {
        vf::mx::set_default_device(vf::mx::Device::gpu);
        const bool exact = vf::flash_hc_bulk::exact_probe(vf::mx::new_stream(vf::mx::Device::gpu));
        std::cout << "{\"norm_residual_and_next_norm_bitwise\":" << (exact ? "true" : "false")
                  << ",\"rows\":1024,\"weight_dtypes\":2}\n";
        return check_up_mix() && check_narrow_row_qmv() && check_dense_up_mix() && exact ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
