// Synthetic FITQ tile streams, oQh tensor layouts and reference projections.
// Tile checksums follow FITQ FORMAT.md section 6 (CC BY 4.0).
// Packing and decode scale handling follow oMLX codes.py and gemv.py (Apache-2.0).
//
// Run with python3 tools/run_native_tests.py --suite native_trellis_reference.

#include "../native/trellis_reference.hpp"

#include <bit>
#include <iostream>

namespace {
namespace ref = vf::trellis_reference;
namespace mx = mlx::core;
using vf::TrellisCode;

void require(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

struct Vector {
    TrellisCode code;
    int coarse_words;
    int fine_words;
    uint32_t checksum;
};

constexpr Vector vectors[] = {
    {TrellisCode::T2, 16, 0, 0x0043d88e},
    {TrellisCode::T2p5, 20, 0, 0x003f11f1},
    {TrellisCode::T3, 24, 0, 0x0040ff36},
    {TrellisCode::T3p5, 12, 16, 0x000a6906},
    {TrellisCode::T4, 16, 16, 0x000e8e63},
    {TrellisCode::T5, 16, 24, 0x00395cea},
    {TrellisCode::T6, 16, 32, 0x0038d490},
};

uint32_t next_word(uint32_t& x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

// Write the four leading words from each row group first, followed by the surplus
// words. Each packet of four words is stored across a group of at most 32 tiles.
std::vector<uint32_t> repack(const Vector& format, int n, int k, std::span<const uint32_t> source) {
    const int width = format.coarse_words + format.fine_words;
    std::vector<int> lead, rest;
    for (int group = 0; group < 4; ++group) {
        std::vector<int> order;
        for (int i = 0; i < format.fine_words / 4; ++i) {
            order.push_back(format.coarse_words + group * (format.fine_words / 4) + i);
        }
        for (int i = 0; i < format.coarse_words / 4; ++i) {
            order.push_back(group * (format.coarse_words / 4) + i);
        }
        lead.insert(lead.end(), order.begin(), order.begin() + 4);
        rest.insert(rest.end(), order.begin() + 4, order.end());
    }
    lead.insert(lead.end(), rest.begin(), rest.end());
    std::vector<uint32_t> packed;
    for (int row = 0; row < n / 16; ++row) {
        for (int first = 0; first < k / 16; first += 32) {
            for (int w = 0; w < width; w += 4) {
                for (int col = first; col < std::min(first + 32, k / 16); ++col) {
                    const size_t base = (size_t(row) * (k / 16) + col) * width;
                    for (int i = 0; i < 4; ++i) {
                        packed.push_back(source[base + lead[w + i]]);
                    }
                }
            }
        }
    }
    return packed;
}

void test_tiles() {
    for (const auto& format : vectors) {
        const int width = format.coarse_words + format.fine_words;
        std::vector<uint32_t> tile(width);
        uint32_t seed = 0x12345678;
        for (auto& word : tile) {
            word = next_word(seed);
        }
        const auto q = ref::unpack(format.code, 16, 16, repack(format, 16, 16, tile));
        uint32_t check = 0;
        for (size_t i = 0; i < q.size(); ++i) {
            check += uint32_t(i + 1) * q[i];
        }
        require(check == format.checksum, "FITQ section 6.8 tile checksum");

        for (const int k : {1280, 2304, 5120}) {
            const int n = 128;
            std::vector<uint32_t> source(size_t(n / 16) * (k / 16) * width);
            for (auto& word : source) {
                word = next_word(seed);
            }
            const auto packed = repack(format, n, k, source);
            const auto decoded = ref::unpack(format.code, n, k, packed);
            const auto spec = ref::code_spec(format.code);
            for (int row = 0; row < n / 16; ++row) {
                for (int col = 0; col < k / 16; ++col) {
                    const size_t start = (size_t(row) * (k / 16) + col) * width;
                    ref::read_tile(packed, tile, spec, k, row, col);
                    require(std::equal(tile.begin(), tile.end(), source.begin() + start), "repacked tile round trip");
                    const auto single = ref::unpack(format.code, 16, 16, repack(format, 16, 16, tile));
                    for (int i = 0; i < 16; ++i) {
                        require(std::equal(single.begin() + 16 * i, single.begin() + 16 * (i + 1),
                                           decoded.begin() + (16 * row + i) * k + 16 * col),
                                "decoded tile placement");
                    }
                }
            }
        }
    }
}

int sign(std::span<const uint32_t> bits, int i) {
    return (bits[i / 32] >> (i % 32)) & 1u ? -1 : 1;
}

int hadamard_sign(int a, int b) {
    return std::popcount(static_cast<unsigned>(a & b)) % 2 ? -1 : 1;
}

void check_projection(const vf::TrellisLinearEntry& entry, int expert) {
    const int k = entry.k;
    const int n = entry.n;
    const int rot = entry.rot_in;
    const int is_expert = entry.isign.ndim() == 3 ? expert : 0;
    const std::span<const uint32_t> is(entry.isign.data<uint32_t>() + is_expert * (k / 32), k / 32);
    const std::span<const uint32_t> os(entry.osign.data<uint32_t>() + expert * (n / 32), n / 32);
    const auto code = ref::unpack(entry, expert);
    std::vector<float> x(k);
    // Sparse integral inputs keep the explicit matrix sum and the butterfly
    // identical in FP32. The rounding regression below uses a fractional input.
    for (int base = 0; base < k; base += rot) {
        x[base] = 8.0f;
        x[base + 5] = -1.0f;
        x[base + 31] = 2.0f;
    }
    std::vector<float> rotated(k);
    for (int base = 0; base < k; base += rot) {
        for (int i = 0; i < rot; ++i) {
            float value = 0.0f;
            for (const int j : {0, 5, 31}) {
                value += float(hadamard_sign(i, j) * sign(is, base + j)) * x[base + j];
            }
            rotated[base + i] = static_cast<float>(static_cast<_Float16>(value / 64.0f)) * 64.0f;
        }
    }
    const auto* disk_scale = entry.rscale.data<float>() + expert * n;
    const double centre = ref::code_spec(entry.code).centre;
    const float norm = static_cast<float>(1 / std::sqrt(double(rot) * 128));
    double sum = 0.0;
    for (int base = 0; base < k; base += rot) {
        sum += double(rot) * x[base] * sign(is, base);
    }
    std::vector<double> reference(n);
    for (int row = 0; row < n; ++row) {
        double dot = 0.0;
        for (int col = 0; col < k; ++col) {
            dot += double(code[size_t(row) * k + col]) * rotated[col];
        }
        reference[row] = (dot - centre * sum) * float(disk_scale[row] * norm);
    }
    const auto out = ref::project(entry, x, expert);
    for (int base = 0; base < n; base += 128) {
        for (int i = 0; i < 128; ++i) {
            double sum = 0.0;
            for (int j = 0; j < 128; ++j) {
                sum += hadamard_sign(i, j) * reference[base + j];
            }
            const auto want = mx::bfloat16_t(float(sum * sign(os, base + i)));
            require(std::bit_cast<uint16_t>(out[base + i]) == std::bit_cast<uint16_t>(want),
                    "BF16 projection against explicit signed Hadamard matrices");
        }
    }
}

void add_projection(vf::Weights& weights, const std::string& prefix, const Vector& format,
                    int n, int k, int rot, int experts = 0, bool shared = false) {
    const int width = format.coarse_words + format.fine_words;
    const int stride = k * width / 256;
    const int copies = std::max(experts, 1);
    const int sign_copies = shared ? 1 : copies;
    std::vector<uint32_t> codes, raw(size_t(n) * stride);
    std::vector<float> scale(copies * n);
    std::vector<uint32_t> isign(sign_copies * k / 32), osign(copies * n / 32);
    uint32_t seed = 0xa04c9931;
    for (int expert = 0; expert < copies; ++expert) {
        for (auto& word : raw) {
            word = next_word(seed);
        }
        const auto packed = repack(format, n, k, raw);
        codes.insert(codes.end(), packed.begin(), packed.end());
    }
    const float norm = static_cast<float>(1 / std::sqrt(double(rot) * 128));
    float unity = std::sqrt(float(rot * 128));
    if (unity * norm != 1.0f) {
        unity = std::nextafter(unity, unity * norm < 1.0f ? unity * 2 : 0.0f);
    }
    for (int row = 0; row < copies * n; ++row) {
        scale[row] = std::ldexp(unity, (row % 3) - 10);
    }
    for (auto* mask : {&isign, &osign}) {
        for (auto& word : *mask) {
            word = next_word(seed);
        }
    }
    const auto store = [&](const char* suffix, const auto& data, mx::Shape shape, mx::Dtype dtype) {
        weights.tensors.emplace(prefix + suffix, vf::Array(data.data(), std::move(shape), dtype));
    };
    store(".tq_words", codes, experts ? mx::Shape{experts, n, stride} : mx::Shape{n, stride}, mx::uint32);
    store(".tq_rscale", scale, experts ? mx::Shape{experts, n} : mx::Shape{n}, mx::float32);
    store(".tq_isign", isign, experts && !shared ? mx::Shape{experts, k / rot, rot / 32}
                                                : mx::Shape{k / rot, rot / 32}, mx::uint32);
    store(".tq_osign", osign, experts ? mx::Shape{experts, n / 128, 4} : mx::Shape{n / 128, 4}, mx::uint32);
}

void test_projections() {
    for (const auto& format : vectors) {
        for (const auto& [k, rot] : {std::pair{1280, 256}, {2304, 256}, {5120, 1024}}) {
            vf::Weights weights;
            add_projection(weights, "proj", format, 128, k, rot);
            const char* names[] = {"proj"};
            const uint32_t widths[] = {static_cast<uint32_t>(format.code)};
            weights.register_trellis_codes(names, widths);
            weights.finalize_trellis();
            const auto* p = weights.trellis_linear("proj");
            require(p && p->k == k && p->rot_in == rot, "dense metadata");
            check_projection(*p, 0);
        }
    }
}

void test_decode_centre_uses_unrounded_input() {
    constexpr int n = 128;
    constexpr int k = 1280;
    constexpr int rot = 256;
    std::vector<uint32_t> words(n * k * 48 / 256), isign(k / 32), osign(n / 32);
    std::vector<float> scale(n, 1.0f), input(k);
    input[0] = 0x1p-12f;
    input[1] = 1.0f;
    const auto out = ref::project(TrellisCode::T6, n, k, rot, words, scale, isign, osign, input);
    require(float(out.front()) == -4.96875f, "centre term survives half rounding");
    require(std::all_of(out.begin() + 1, out.end(), [](auto value) { return float(value) == 0.0f; }),
            "constant rotated output reaches only the first Hadamard component");
}

void test_decode_dot_scales_before_half_rounding() {
    constexpr int n = 128;
    constexpr int k = 128;
    const auto& format = vectors[6];
    std::vector<uint32_t> raw(n * k * 48 / 256), isign(k / 32), osign(n / 32);
    uint32_t seed = 0x12345678;
    for (auto& word : raw) {
        word = next_word(seed);
    }
    const auto words = repack(format, n, k, raw);
    std::vector<float> scale(n, 1.0f), input(k);
    input[1] = 0x1p-20f;
    const auto out = ref::project(format.code, n, k, k, words, scale, isign, osign, input);
    require(std::all_of(out.begin(), out.end(), [](auto value) { return float(value) == 0.0f; }),
            "rotated inputs underflow only after scaling by 1/64");
}

void test_experts() {
    const auto& gu = vectors[1];
    const auto& dn = vectors[2];
    const char* names[] = {"bank.gate_up_proj", "bank.down_proj"};
    const uint32_t widths[] = {20, 24};
    vf::Weights weights;
    add_projection(weights, names[0], gu, 256, 256, 256, 2, true);
    add_projection(weights, names[1], dn, 256, 128, 128, 2);
    weights.register_trellis_codes(names, widths);
    weights.finalize_trellis();
    const auto* bank = weights.trellis_experts("bank");
    require(bank && bank->num_experts == 2 && bank->hidden == 256 && bank->inter == 128 &&
            bank->shared_gu_isign && bank->dn.isign.ndim() == 3 &&
            bank->gu.code == gu.code && bank->dn.code == dn.code, "fused expert metadata");
    for (int expert : {0, 1}) {
        check_projection(bank->gu, expert);
        check_projection(bank->dn, expert);
    }

    vf::Weights invalid;
    add_projection(invalid, names[0], gu, 256, 256, 256, 2, true);
    add_projection(invalid, names[1], dn, 256, 128, 128, 2, true);
    invalid.register_trellis_codes(names, widths);
    try {
        invalid.finalize_trellis();
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("accepted shared input signs for the down bank");
}
void test_h1_dot_sensitivity() {
    #pragma clang fp reassociate(off) contract(off)
    std::array<float, 16> a = {};
    std::array<uint8_t, 16> b = {};
    b.fill(1u);
    // 1024.0 has ULP 2^-13. Two stride-8 half-ULP terms (2^-14 each) round away
    // individually in ascending FMA, but sum to 1 full ULP under H1 stride-8 pairing.
    a[0] = 1024.0f;
    a[8] = 0x1p-14f;
    a[9] = 0x1p-14f;
    float fma_dot = 0.0f;
    for (int i = 0; i < 16; ++i) {
        fma_dot = std::fma(a[i], float(b[i]), fma_dot);
    }
    const float h1 = ref::h1_dot(a, b);
    require(std::bit_cast<uint32_t>(fma_dot) == std::bit_cast<uint32_t>(1024.0f),
            "ascending FMA rounds away two half-ULP stride-8 terms");
    require(std::bit_cast<uint32_t>(h1) == std::bit_cast<uint32_t>(1024.0f + 0x1p-13f),
            "H1 stride-8 pairing preserves the combined 1-ULP contribution");
    require(std::bit_cast<uint32_t>(h1) != std::bit_cast<uint32_t>(fma_dot),
            "H1 and ascending FMA must differ on non-associative stride-8 input");
}

void test_project_h1_matches_project() {
    for (const auto& format : vectors) {
        for (const auto& [k, rot] : {std::pair{1280, 256}, {2304, 256}, {5120, 1024}}) {
            vf::Weights weights;
            add_projection(weights, "proj", format, 128, k, rot);
            const char* names[] = {"proj"};
            const uint32_t widths[] = {static_cast<uint32_t>(format.code)};
            weights.register_trellis_codes(names, widths);
            weights.finalize_trellis();
            const auto& p = *weights.trellis_linear("proj");
            std::vector<float> input(k);
            uint32_t seed = 0x51a7c309u ^ static_cast<uint32_t>(format.code) ^ uint32_t(k);
            for (auto& v : input) {
                v = float(int(next_word(seed) % 2047u) - 1023) / 16384.0f;
            }
            const auto serial = ref::project(p, input);
            const auto h1 = ref::project_h1(p, input);
            require(serial.size() == h1.size(), "project_h1 output size");
            double signal = 0.0, error = 0.0;
            for (size_t i = 0; i < serial.size(); ++i) {
                const double expected = float(serial[i]);
                const double delta = float(h1[i]) - expected;
                signal += expected * expected;
                error += delta * delta;
            }
            const double rel_l2 = std::sqrt(error / signal);
            require(rel_l2 <= 5e-4, "project_h1 vs project rel_L2 <= 5e-4");
        }
    }

    // Fixed sparse-integer input vector: exact H1 projection must match explicit signed Hadamard matrix.
    {
        vf::Weights weights;
        add_projection(weights, "fixed", vectors[4], 128, 256, 256);
        const char* names[] = {"fixed"};
        const uint32_t widths[] = {static_cast<uint32_t>(vectors[4].code)};
        weights.register_trellis_codes(names, widths);
        weights.finalize_trellis();
        const auto& p = *weights.trellis_linear("fixed");
        const auto unpacked = ref::unpack(p);
        std::vector<float> input(256, 0.0f);
        input[0] = 8.0f;
        input[5] = -1.0f;
        input[31] = 2.0f;
        const auto out_words = ref::project_h1(p, input);
        const auto out_unpacked = ref::project_h1(p, unpacked, input);
        const auto serial = ref::project(p, input);
        require(out_words.size() == 128 && out_unpacked.size() == 128, "fixed project_h1 output size");
        for (size_t i = 0; i < 128; ++i) {
            require(std::bit_cast<uint16_t>(out_words[i]) == std::bit_cast<uint16_t>(out_unpacked[i]),
                    "project_h1 packed vs unpacked bit match");
            require(std::bit_cast<uint16_t>(out_words[i]) == std::bit_cast<uint16_t>(serial[i]),
                    "fixed integral input project_h1 vs serial bit match");
        }
        bool threw_neg = false;
        try {
            (void)ref::project_h1(p, unpacked, input, -1);
        } catch (const std::out_of_range&) {
            threw_neg = true;
        }
        require(threw_neg, "project_h1 unpacked must reject negative expert index");
        bool threw_oob = false;
        try {
            (void)ref::project_h1(p, unpacked, input, 1);
        } catch (const std::out_of_range&) {
            threw_oob = true;
        }
        require(threw_oob, "project_h1 unpacked must reject out-of-range expert index");
    }
}

void test_trellis_rejects_strided_weights() {
    vf::Weights weights;
    add_projection(weights, "proj", vectors[0], 128, 128, 128);
    const auto& packed = weights.get("proj.tq_words");
    const auto strided = mx::transpose(mx::reshape(packed, {8, 128}));
    mx::eval(strided);
    require(!strided.flags().row_contiguous, "fixture has strided trellis words");
    weights.tensors.insert_or_assign("proj.tq_words", strided);
    const char* names[] = {"proj"};
    const uint32_t widths[] = {16};
    weights.register_trellis_codes(names, widths);
    try {
        weights.finalize_trellis();
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("accepted strided trellis words");
}
} // namespace

int main() {
    try {
        mx::set_default_device(mx::Device::cpu);
        test_tiles();
        test_projections();
        test_h1_dot_sensitivity();
        test_project_h1_matches_project();
        test_decode_centre_uses_unrounded_input();
        test_decode_dot_scales_before_half_rounding();
        test_experts();
        test_trellis_rejects_strided_weights();
        std::cout << "trellis reference: seven codes, packed tails and signed projections passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
