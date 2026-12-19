#pragma once

// The FITQ value arithmetic follows FORMAT.md section 6 (CC BY 4.0).
// Tile addressing and decode scale handling follow oMLX codes.py and gemv.py (Apache-2.0).

#include "text_weights.hpp"

#include <array>
#include <bit>

namespace vf::trellis_reference {

struct CodeSpec {
    int step;
    int fine;
    int coarse_scale;
    int fine_scale;
    float centre;
};

inline CodeSpec code_spec(TrellisCode code) {
    constexpr float syav_centre = 32347.0f / 256.0f;
    switch (code) {
        case TrellisCode::T2:   return {8, 0, 0, 0, syav_centre};
        case TrellisCode::T2p5: return {10, 0, 0, 0, syav_centre};
        case TrellisCode::T3:   return {12, 0, 0, 0, syav_centre};
        case TrellisCode::T3p5: return {6, 2, 1, 4, 21.0f};
        case TrellisCode::T4:   return {8, 2, 1, 4, 28.5f};
        case TrellisCode::T5:   return {8, 3, 4, 7, 114.5f};
        case TrellisCode::T6:   return {8, 4, 4, 3, 112.5f};
    }
    throw std::invalid_argument("unknown trellis code");
}

inline uint32_t value_word(std::span<const uint32_t> tile, CodeSpec spec, int quad) {
    constexpr uint32_t syav[] = {0x229c08b7, 0x1721c301, 0x1cbe79b1, 0xef93fded};
    constexpr uint32_t k0[] = {0xa4b0a0d3, 0x56a38bfb, 0x67bc822d, 0xed744423};
    constexpr uint32_t k1[] = {0xca260199, 0xe0a3bae7, 0x30541ca5, 0x6764aa37};
    constexpr uint32_t nibbles = 0x0f0f0f0f;
    const int coarse_words = 2 * spec.step;
    // The window ends at this step and wraps back to the end of the tile at step zero.
    const int end = (quad + 1) * spec.step;
    const int high = (end / 32 + coarse_words - 1) % coarse_words;
    const int shift = end % 32;
    uint32_t state = tile[high];
    if (shift != 0) {
        state = (state << shift) | (tile[(high + 1) % coarse_words] >> (32 - shift));
    }
    const int phase = quad % 4;
    if (spec.fine == 0) {
        const uint32_t r = state * syav[phase];
        return r + (r & 0x87878787u) * 17u;
    }
    if (spec.step == 6) {
        state &= 0x00ffffff;
    }
    const uint32_t a = state * k0[phase];
    uint32_t coarse = (a & nibbles) + ((a >> 4) & nibbles);
    if (spec.step != 6) {
        coarse += (state * k1[phase]) & nibbles;
    }
    const auto fine_words = tile.subspan(coarse_words);
    uint32_t fine = 0;
    switch (spec.fine) {
        case 2:
            fine = (fine_words[quad / 4] >> (2 * phase)) & 0x03030303;
            break;
        case 3: {
            constexpr uint32_t low_three = 0x07070707;
            const int first = 3 * (quad / 8);
            const int lane = quad % 8;
            if (lane < 6) {
                fine = (fine_words[first + lane / 2] >> (3 * (lane % 2))) & low_three;
            } else if (lane == 6) {
                fine = ((fine_words[first] >> 6) & 0x03030303) |
                       ((fine_words[first + 1] >> 4) & 0x04040404);
            } else {
                fine = ((fine_words[first + 1] >> 7) & 0x01010101) |
                       ((fine_words[first + 2] >> 5) & 0x06060606);
            }
            break;
        }
        case 4:
            fine = (fine_words[quad / 2] >> (4 * (quad % 2))) & nibbles;
            break;
        default:
            throw std::invalid_argument("invalid trellis fine width");
    }
    return spec.coarse_scale * coarse + spec.fine_scale * fine;
}

// Read one canonical FITQ tile from the on-disk group order without modifying the input.
inline void read_tile(std::span<const uint32_t> packed, std::span<uint32_t> tile, CodeSpec spec,
                      int k, int row_tile, int col_tile) {
    const int tile_words = static_cast<int>(tile.size());
    const int tiles = k / 16;
    const int start = col_tile / 32 * 32;
    const int stride = std::min(32, tiles - start);
    const int lane = col_tile - start;
    const size_t base = (size_t(row_tile) * tiles + start) * tile_words;
    const int group_words = tile_words / 4;
    const int coarse_in_group = spec.step / 2;
    const int fine_in_group = spec.fine * 2;
    for (int group = 0; group < 4; ++group) {
        for (int w = 0; w < group_words; ++w) {
            const int in_tile = spec.fine == 0 ? group * group_words + w
                : w < fine_in_group ? 2 * spec.step + group * fine_in_group + w
                                    : group * coarse_in_group + w - fine_in_group;
            // Extra words are adjacent across groups before forming the final uint4 packets.
            const int ordered = w < 4 ? 4 * group + w
                : 16 + group * (group_words - 4) + w - 4;
            tile[in_tile] = packed[base + (size_t(ordered / 4) * stride + lane) * 4 + ordered % 4];
        }
    }
}

inline std::vector<uint8_t> unpack(TrellisCode code, int n, int k, std::span<const uint32_t> words) {
    const auto tile_words = static_cast<uint32_t>(code);
    const auto spec = code_spec(code);
    if (n <= 0 || k <= 0 || n % 16 != 0 || k % 16 != 0 ||
        words.size() != size_t(n / 16) * (k / 16) * tile_words) {
        throw std::invalid_argument("invalid trellis matrix size");
    }
    std::vector<uint8_t> q(size_t(n) * k);
    std::array<uint32_t, 48> storage;
    auto tile = std::span(storage).first(tile_words);
    for (int row = 0; row < n / 16; ++row) {
        for (int col = 0; col < k / 16; ++col) {
            read_tile(words, tile, spec, k, row, col);
            for (int quad = 0; quad < 64; ++quad) {
                const auto value = value_word(tile, spec, quad);
                const size_t offset = (size_t(16) * row + quad / 4) * k + 16 * col + 4 * (quad % 4);
                for (int i = 0; i < 4; ++i) {
                    q[offset + i] = static_cast<uint8_t>(value >> (8 * i));
                }
            }
        }
    }
    return q;
}

inline void fwht(std::span<float> values, size_t block) {
    #pragma clang fp reassociate(off) contract(off)
    for (size_t start = 0; start < values.size(); start += block) {
        for (size_t half = 1; half < block; half *= 2) {
            for (size_t i = start; i < start + block; i += 2 * half) {
                for (size_t j = i; j < i + half; ++j) {
                    const float a = values[j];
                    const float b = values[j + half];
                    values[j] = a + b;
                    values[j + half] = a - b;
                }
            }
        }
    }
}

inline void apply_signs(std::span<float> values, std::span<const uint32_t> signs) {
    for (size_t i = 0; i < values.size(); ++i) {
        const uint32_t bit = ((signs[i / 32] >> (i % 32)) & 1u) << 31;
        values[i] = std::bit_cast<float>(std::bit_cast<uint32_t>(values[i]) ^ bit);
    }
}

inline float h1_dot(std::span<const float> a, std::span<const uint8_t> b) {
    #pragma clang fp reassociate(off) contract(off)
    if (a.size() != b.size() || a.size() % 16 != 0) {
        throw std::invalid_argument("invalid h1_dot size");
    }
    float acc = 0.0f;
    const size_t k = a.size();
    for (size_t k0 = 0; k0 < k; k0 += 16) {
        for (int g = 0; g < 4; ++g) {
            const float s0 = a[k0 + 2 * g] * float(b[k0 + 2 * g])
                           + a[k0 + 2 * g + 1] * float(b[k0 + 2 * g + 1]);
            const float s1 = a[k0 + 8 + 2 * g] * float(b[k0 + 8 + 2 * g])
                           + a[k0 + 8 + 2 * g + 1] * float(b[k0 + 8 + 2 * g + 1]);
            acc = acc + (s0 + s1);
        }
    }
    return acc;
}

// Project one input row with the decode convention. The disk scales absorb the weight
// unit. Fold the two Hadamard normalizers into those scales after rounding the input.
inline std::vector<mx::bfloat16_t> project(
    TrellisCode code, int n, int k, int rot_in, std::span<const uint32_t> words,
    std::span<const float> rscale, std::span<const uint32_t> isign,
    std::span<const uint32_t> osign, std::span<const float> input) {
    if (n <= 0 || n % 128 != 0 || k <= 0 || rot_in < 128 || rot_in > 8192 ||
        (rot_in & (rot_in - 1)) != 0 || k % rot_in != 0 || input.size() != size_t(k) ||
        rscale.size() != size_t(n) || isign.size() != size_t(k / 32) || osign.size() != size_t(n / 32)) {
        throw std::invalid_argument("invalid trellis projection size");
    }
    const auto q = unpack(code, n, k, words);
    std::vector<float> x(input.begin(), input.end());
    apply_signs(x, isign);
    // Each unrounded Hadamard block sums to its signed first input times its width.
    float sum = 0.0f;
    for (int start = 0; start < k; start += rot_in) {
        sum += float(rot_in) * x[start];
    }
    fwht(x, rot_in);
    for (auto& v : x) {
        v = static_cast<float>(mx::float16_t(v / 64.0f));
    }
    const float offset = code_spec(code).centre * sum;
    const auto normalizer = static_cast<float>(1 / std::sqrt(double(rot_in) * 128));
    std::vector<float> y(n);
    for (int row = 0; row < n; ++row) {
        const auto* weights = q.data() + size_t(row) * k;
        float dot = 0.0f;
        for (int col = 0; col < k; ++col) {
            dot = std::fma(x[col], float(weights[col]), dot);
        }
        const float scale = rscale[row] * normalizer;
        y[row] = (dot * 64.0f - offset) * scale;
    }
    fwht(y, 128);
    apply_signs(y, osign);
    return {y.begin(), y.end()};
}

inline std::vector<mx::bfloat16_t> project_h1_unpacked(
    TrellisCode code, int n, int k, int rot_in, std::span<const uint8_t> unpacked,
    std::span<const float> rscale, std::span<const uint32_t> isign,
    std::span<const uint32_t> osign, std::span<const float> input) {
    #pragma clang fp reassociate(off) contract(off)
    if (n <= 0 || n % 128 != 0 || k <= 0 || rot_in < 128 || rot_in > 8192 ||
        (rot_in & (rot_in - 1)) != 0 || k % rot_in != 0 || unpacked.size() != size_t(n) * k ||
        input.size() != size_t(k) || rscale.size() != size_t(n) ||
        isign.size() != size_t(k / 32) || osign.size() != size_t(n / 32)) {
        throw std::invalid_argument("invalid trellis projection size");
    }
    const int xg = std::min(rot_in, 512);
    const int splits = k / xg;
    const float centre = code_spec(code).centre;
    const auto normalizer = static_cast<float>(1.0 / std::sqrt(double(rot_in) * 128.0));
    std::vector<float> x(input.begin(), input.end());
    apply_signs(x, isign);
    std::vector<float> sums(splits);
    for (int s = 0; s < splits; ++s) {
        sums[s] = x[size_t(s) * xg];
    }
    fwht(sums, rot_in / xg);
    for (auto& s : sums) {
        s *= float(xg);
    }
    fwht(x, rot_in);
    for (auto& v : x) {
        v = static_cast<float>(mx::float16_t(v / 64.0f));
    }
    std::vector<float> y(n);
    const std::span<const float> x_span(x);
    for (int row = 0; row < n; ++row) {
        const auto w_row = unpacked.subspan(size_t(row) * k, size_t(k));
        float total = 0.0f;
        for (int s = 0; s < splits; ++s) {
            const float dot = h1_dot(x_span.subspan(size_t(s) * xg, size_t(xg)),
                                     w_row.subspan(size_t(s) * xg, size_t(xg)));
            const float scaled_dot = dot * 64.0f;
            const float offset = centre * sums[s];
            const float partial = scaled_dot - offset;
            total = total + partial;
        }
        const float scale = rscale[row] * normalizer;
        y[row] = total * scale;
    }
    fwht(y, 128);
    apply_signs(y, osign);
    return {y.begin(), y.end()};
}

inline std::vector<mx::bfloat16_t> project_h1(
    TrellisCode code, int n, int k, int rot_in, std::span<const uint32_t> words,
    std::span<const float> rscale, std::span<const uint32_t> isign,
    std::span<const uint32_t> osign, std::span<const float> input) {
    const auto q = unpack(code, n, k, words);
    return project_h1_unpacked(code, n, k, rot_in, q, rscale, isign, osign, input);
}

inline std::span<const uint32_t> expert_words(const TrellisLinearEntry& entry, int expert) {
    const int experts = entry.words.ndim() == 3 ? entry.words.shape(0) : 1;
    if (expert < 0 || expert >= experts) {
        throw std::out_of_range("invalid trellis expert index");
    }
    const size_t count = size_t(entry.n) * entry.words.shape(-1);
    return {entry.words.data<uint32_t>() + size_t(expert) * count, count};
}

inline std::vector<uint8_t> unpack(const TrellisLinearEntry& entry, int expert = 0) {
    mx::eval(entry.words);
    return unpack(entry.code, entry.n, entry.k, expert_words(entry, expert));
}

inline std::vector<mx::bfloat16_t> project(
    const TrellisLinearEntry& entry, std::span<const float> input, int expert = 0) {
    mx::eval({entry.words, entry.rscale, entry.isign, entry.osign});
    const auto words = expert_words(entry, expert);
    const int sign_expert = entry.isign.ndim() == 3 ? expert : 0;
    return project(entry.code, entry.n, entry.k, entry.rot_in, words,
                   {entry.rscale.data<float>() + size_t(expert) * entry.n, size_t(entry.n)},
                   {entry.isign.data<uint32_t>() + size_t(sign_expert) * (entry.k / 32), size_t(entry.k / 32)},
                   {entry.osign.data<uint32_t>() + size_t(expert) * (entry.n / 32), size_t(entry.n / 32)},
                   input);
}

inline std::vector<mx::bfloat16_t> project_h1(
    const TrellisLinearEntry& entry, std::span<const uint8_t> unpacked,
    std::span<const float> input, int expert = 0) {
    const int experts = entry.words.ndim() == 3 ? entry.words.shape(0) : 1;
    if (expert < 0 || expert >= experts) {
        throw std::out_of_range("invalid trellis expert index");
    }
    mx::eval({entry.rscale, entry.isign, entry.osign});
    const int sign_expert = entry.isign.ndim() == 3 ? expert : 0;
    return project_h1_unpacked(
        entry.code, entry.n, entry.k, entry.rot_in, unpacked,
        {entry.rscale.data<float>() + size_t(expert) * entry.n, size_t(entry.n)},
        {entry.isign.data<uint32_t>() + size_t(sign_expert) * (entry.k / 32), size_t(entry.k / 32)},
        {entry.osign.data<uint32_t>() + size_t(expert) * (entry.n / 32), size_t(entry.n / 32)},
        input);
}

inline std::vector<mx::bfloat16_t> project_h1(
    const TrellisLinearEntry& entry, std::span<const float> input, int expert = 0) {
    mx::eval({entry.words, entry.rscale, entry.isign, entry.osign});
    const auto words = expert_words(entry, expert);
    const int sign_expert = entry.isign.ndim() == 3 ? expert : 0;
    return project_h1(entry.code, entry.n, entry.k, entry.rot_in, words,
                      {entry.rscale.data<float>() + size_t(expert) * entry.n, size_t(entry.n)},
                      {entry.isign.data<uint32_t>() + size_t(sign_expert) * (entry.k / 32), size_t(entry.k / 32)},
                      {entry.osign.data<uint32_t>() + size_t(expert) * (entry.n / 32), size_t(entry.n / 32)},
                      input);
}

} // namespace vf::trellis_reference
