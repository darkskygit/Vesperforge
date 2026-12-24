// 50-layer single-stream DiT backbone for MiniMax-H3-Image.
// Numerical reference: huggingface/diffusers@9e047a04 (Apache-2.0) and
// sgl-project/sglang@4c7038ea (Apache-2.0, AdaLN precomputation cache).

#include "h3_dit.hpp"
#include "metal_kernel.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace vf::h3 {
namespace {

std::atomic<uint64_t> g_h3_rms_adaln_hits{0};
std::atomic<uint64_t> g_h3_gated_residual_hits{0};
std::atomic<uint64_t> g_h3_gated_residual_rms_adaln_hits{0};
std::atomic<uint64_t> g_h3_qk_norm_partial_rope_hits{0};
std::atomic<uint64_t> g_h3_packed_swiglu_hits{0};
thread_local std::optional<bool> g_h3_rms_adaln_wide_qualified_override;

bool is_h3_row_contiguous(const Array& a) {
    if (a.status() != Array::Status::unscheduled) {
        return a.flags().row_contiguous;
    }
    if (!a.has_primitive()) {
        return false;
    }
    const std::string_view op = a.primitive().name();
    if (op == "Reshape" || op == "Squeeze" || op == "ExpandDims" || op == "AsType" ||
        op == "Copy" || op == "Abs" || op == "ErfInv" || op == "Sqrt") {
        return a.inputs().size() == 1 && is_h3_row_contiguous(a.inputs()[0]);
    }
    if (op == "Slice") {
        // Single-row modulation slices (all leading dims == 1, full last dim, unit stride) are packed.
        if (a.inputs().size() != 1 || !is_h3_row_contiguous(a.inputs()[0]) ||
            a.ndim() < 1 || a.inputs()[0].ndim() < 1 ||
            a.size() != static_cast<size_t>(a.shape(-1)) ||
            a.shape(-1) != a.inputs()[0].shape(-1)) {
            return false;
        }
        const auto* sl = static_cast<const mx::Slice*>(&a.primitive());
        const auto [starts, ends, step] = sl->state();
        (void)starts;
        (void)ends;
        if (step.size() != static_cast<size_t>(a.ndim())) {
            return false;
        }
        for (const auto s : step) {
            if (s != 1) {
                return false;
            }
        }
        return true;
    }
    if (op == "Add" || op == "Subtract" || op == "Multiply" || op == "Divide" ||
        op == "Maximum" || op == "Minimum" || op == "BitwiseBinary") {
        if (a.inputs().empty()) {
            return false;
        }
        for (const auto& raw_in : a.inputs()) {
            const Array& in = (raw_in.status() == Array::Status::unscheduled &&
                               raw_in.has_primitive() &&
                               std::string_view(raw_in.primitive().name()) == "Broadcast" &&
                               raw_in.inputs().size() == 1)
                                  ? raw_in.inputs()[0]
                                  : raw_in;
            if (in.size() == 1) {
                continue;
            }
            if (in.shape() == a.shape()) {
                if (!is_h3_row_contiguous(in)) {
                    return false;
                }
            } else if (a.ndim() >= 1 && in.size() == static_cast<size_t>(a.shape(-1)) &&
                       in.shape(-1) == a.shape(-1)) {
                if (!is_h3_row_contiguous(in)) {
                    return false;
                }
            } else {
                return false;
            }
        }
        return true;
    }
    return op == "Matmul" || op == "QuantizedMatmul" || op == "GatherQMM" ||
           op == "CustomKernel" || op == "Compiled" || op == "Concatenate" || op == "Load" ||
           op == "AddMM" || op == "Full" || op == "RandomBits";
}

// Set VESPERFORGE_H3_DIT_FUSED=0 to disable fused H3 DiT Metal kernels and
// compiled SwiGLU for A/B runs.
bool h3_dit_fused_enabled() {
    const char* v = std::getenv("VESPERFORGE_H3_DIT_FUSED");
    return !(v && v[0] == '0' && v[1] == '\0');
}

bool h3_rms_adaln_width_supported(int d) noexcept {
    return d >= 128 && d <= 8192 && (d % 128 == 0);
}

bool is_h3_mod_vec(const Array& m, int d) noexcept {
    return (m.ndim() == 1 && m.shape(0) == d) ||
           (m.ndim() == 2 && m.shape(0) == 1 && m.shape(1) == d);
}

inline constexpr auto kH3RmsAdalnDualSrc = R"metal(
    #pragma clang fp contract(off)
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const size_t row_base = row * size_t(D);
    const size_t stride = size_t(TG_SIZE) * 4ul;

    float squares = 0.0f;
    for (size_t base = size_t(tid) * 4ul; base < size_t(D); base += stride) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4u; ++i) {
            const float xi = float(x[row_base + base + size_t(i)]);
            squares = metal::fma(xi, xi, squares);
        }
    }
    const float sg_squares = simd_sum(squares);
    threadgroup float sums[32];
    if (lane == 0u) {
        sums[sg] = sg_squares;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v = (lane < uint(SG_COUNT)) ? sums[lane] : 0.0f;
    const float sum = simd_sum(v);
    const float inv_rms = metal::precise::rsqrt(sum / float(D) + eps);

    const bool is_img = (row >= size_t(n_txt));
    const device bfloat* g_ptr = is_img ? g_img : g_txt;
    const device bfloat* b_ptr = is_img ? b_img : b_txt;

    for (size_t base = size_t(tid) * 4ul; base < size_t(D); base += stride) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4u; ++i) {
            const size_t col = base + size_t(i);
            const float xi = float(x[row_base + col]);
            const bfloat h = bfloat(xi * inv_rms) * norm_w[col];
            const bfloat sc = bfloat(1.0f + float(g_ptr[col]));
            const bfloat prod = bfloat(float(h) * float(sc));
            out[row_base + col] = bfloat(float(prod) + float(b_ptr[col]));
        }
    }
)metal";

inline constexpr auto kH3GatedResidualDualSrc = R"metal(
    #pragma clang fp contract(off)
    const size_t col0 = size_t(thread_position_in_grid.x) * 4ul;
    const size_t row = size_t(thread_position_in_grid.y);
    if (col0 >= size_t(D) || row >= size_t(N)) return;
    const size_t base = row * size_t(D) + col0;
    const device bfloat* a_ptr = (row >= size_t(n_txt)) ? a_img : a_txt;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {
        const size_t idx = base + size_t(i);
        const size_t c = col0 + size_t(i);
        const bfloat prod = bfloat(float(a_ptr[c]) * float(delta[idx]));
        out[idx] = bfloat(float(x[idx]) + float(prod));
    }
)metal";

inline constexpr auto kH3GatedResidualRmsAdalnDualSrc = R"metal(
    #pragma clang fp contract(off)
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr size_t D4 = size_t(D) >> 2;
    const size_t row_base4 = row * D4;

    const bool is_img = (row >= size_t(n_txt));
    const device packed_bfloat4* x4 = (const device packed_bfloat4*)x + row_base4;
    const device packed_bfloat4* d4 = (const device packed_bfloat4*)delta + row_base4;
    const device packed_bfloat4* a4 = (const device packed_bfloat4*)(is_img ? a_img : a_txt);
    device packed_bfloat4* xo4 = (device packed_bfloat4*)x_out + row_base4;

    float4 xv[MAX_ITERS];
    float squares = 0.0f;
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
        const size_t col4 = size_t(tid) + size_t(it) * size_t(TG_SIZE);
        if (col4 < D4) {
            const float4 bx = float4(x4[col4]);
            const float4 bd = float4(d4[col4]);
            const float4 ba = float4(a4[col4]);
            const bfloat4 prod = bfloat4(ba * bd);
            const bfloat4 xnew = bfloat4(bx + float4(prod));
            xo4[col4] = packed_bfloat4(xnew);
            const float4 fx = float4(xnew);
            xv[it] = fx;
            squares = metal::fma(fx.x, fx.x, squares);
            squares = metal::fma(fx.y, fx.y, squares);
            squares = metal::fma(fx.z, fx.z, squares);
            squares = metal::fma(fx.w, fx.w, squares);
        }
    }
    const float sg_squares = simd_sum(squares);
    threadgroup float sums[32];
    if (lane == 0u) {
        sums[sg] = sg_squares;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v = (lane < uint(SG_COUNT)) ? sums[lane] : 0.0f;
    const float sum = simd_sum(v);
    const float inv_rms = metal::precise::rsqrt(sum / float(D) + eps);

    const device packed_bfloat4* nw4 = (const device packed_bfloat4*)norm_w;
    const device packed_bfloat4* g4 = (const device packed_bfloat4*)(is_img ? g_img : g_txt);
    const device packed_bfloat4* b4 = (const device packed_bfloat4*)(is_img ? b_img : b_txt);
    device packed_bfloat4* ho4 = (device packed_bfloat4*)h_out + row_base4;

    #pragma clang loop unroll(full)
    for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
        const size_t col4 = size_t(tid) + size_t(it) * size_t(TG_SIZE);
        if (col4 < D4) {
            const bfloat4 nw = bfloat4(nw4[col4]);
            const float4 gv = float4(g4[col4]);
            const float4 bv = float4(b4[col4]);
            const bfloat4 h = nw * bfloat4(xv[it] * inv_rms);
            const bfloat4 sc = bfloat4(1.0f + gv);
            const bfloat4 prod = bfloat4(float4(h) * float4(sc));
            ho4[col4] = packed_bfloat4(bfloat4(float4(prod) + bv));
        }
    }
)metal";

inline constexpr auto kH3QkNormPartialRopePackSrc = R"metal(
    #pragma clang fp contract(off)
    const size_t head = size_t(threadgroup_position_in_grid.x);
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const uint lane = thread_index_in_simdgroup;

    const size_t in_base = (row * size_t(H) + head) * 128ul;
    float x_vals[4];
    float sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {
        const float xi = float(x[in_base + size_t(lane) * 4ul + size_t(i)]);
        x_vals[i] = xi;
        sq = metal::fma(xi, xi, sq);
    }
    const float sum = simd_sum(sq);
    const float inv_rms = metal::precise::rsqrt(sum / 128.0f + eps);

    threadgroup bfloat smem[128];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {
        const uint col = lane * 4u + i;
        smem[col] = bfloat(x_vals[i] * inv_rms) * norm_w[col];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const size_t out_base = (head * size_t(N) + row) * 128ul;
    const size_t cs_base = row * 48ul;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {
        const uint col = lane * 4u + i;
        if (col < 48u) {
            const float x1 = float(smem[col]);
            const float x2 = float(smem[col + 48u]);
            const float c = cos_t[cs_base + size_t(col)];
            const float s = sin_t[cs_base + size_t(col)];
            out[out_base + size_t(col)] = bfloat(x1 * c - x2 * s);
        } else if (col < 96u) {
            const uint f = col - 48u;
            const float x1 = float(smem[f]);
            const float x2 = float(smem[col]);
            const float c = cos_t[cs_base + size_t(f)];
            const float s = sin_t[cs_base + size_t(f)];
            out[out_base + size_t(col)] = bfloat(x2 * c + x1 * s);
        } else {
            out[out_base + size_t(col)] = smem[col];
        }
    }
)metal";

Array h3_rms_adaln_dual_launch(const Array& x, const Array& norm_w,
                               const Array& g_txt, const Array& b_txt,
                               const Array& g_img, const Array& b_img,
                               int n_txt, float eps) {
    const int rows = x.shape(0);
    const int d = x.shape(1);
    const int tg_size = (d >= 4096) ? 1024 : (d / 4);
    const int sg_count = tg_size / 32;
    static const auto kernel = vf::metal_kernel(
        "vf_h3_rms_adaln_dual",
        {"x", "norm_w", "g_txt", "b_txt", "g_img", "b_img", "n_txt", "eps"},
        {"out"},
        kH3RmsAdalnDualSrc,
        "",
        true,
        false);
    return kernel(
        {x, norm_w, g_txt, b_txt, g_img, b_img, Array(n_txt, mx::int32), Array(eps, mx::float32)},
        {x.shape()},
        {mx::bfloat16},
        {tg_size, rows, 1},
        {tg_size, 1, 1},
        {{"D", d}, {"TG_SIZE", tg_size}, {"SG_COUNT", sg_count}},
        std::nullopt,
        false,
        {})[0];
}

// Verify once per width above 4096 that the active GPU matches stock MLX
// looped BF16 RMSNorm reduction order bit for bit across all 31 sub-1024 SIMD
// threadgroup caps before admitting wide fused paths.
bool h3_rms_adaln_wide_qualified(int d) {
    if (!h3_rms_adaln_width_supported(d)) {
        return false;
    }
    if (d <= 4096) {
        return true;
    }
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    if (g_h3_rms_adaln_wide_qualified_override.has_value()) {
        return *g_h3_rms_adaln_wide_qualified_override;
    }
    static std::mutex cache_mu;
    static std::unordered_map<int, bool> cache;
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        if (const auto it = cache.find(d); it != cache.end()) {
            return it->second;
        }
    }
    bool ok = false;
    try {
        constexpr int kCapRows = 31;
        constexpr int kRowA = 31;
        constexpr int kRowB = 32;
        constexpr int kProbeRows = 33;
        constexpr float kProbeEps = 1e-5f;
        constexpr size_t kWitnessStart = 8;
        constexpr size_t kWitnessCount = 120; // col in [8..127], strictly below k=0 stride_col 128

        auto bf16_to_f32 = [](uint16_t b) -> float {
            const uint32_t u = static_cast<uint32_t>(b) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
        };
        auto f32_to_bits = [](float f) -> uint32_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            return u;
        };
        auto f32_to_bf16_rne = [&](float f) -> uint16_t {
            const uint32_t u = f32_to_bits(f);
            const uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
            return static_cast<uint16_t>((u + rounding) >> 16);
        };
        auto shift_ulp = [&](float f, int delta) -> float {
            const uint32_t u = static_cast<uint32_t>(
                static_cast<int64_t>(f32_to_bits(f)) + static_cast<int64_t>(delta));
            float out = 0.0f;
            std::memcpy(&out, &u, sizeof(out));
            return out;
        };

        struct ProbeCandidate {
            float big = 0.0f;
            float bal = 0.0f;
            float inv_a = 0.0f;
            bool valid = false;
        };
        constexpr int kTargetOffsets[9] = {0, -1, 1, -2, 2, -3, 3, -4, 4};
        constexpr int kCandidateSlots = 9;
        ProbeCandidate candidates[kCandidateSlots]{};
        int found_slots = 0;

        float witness_vals[128];
        for (int m = 0; m < 128; ++m) {
            witness_vals[m] = bf16_to_f32(static_cast<uint16_t>(0x3300u | static_cast<uint16_t>(m)));
        }

        const float fd = static_cast<float>(d);
        for (uint16_t b1 = 0x4580u; b1 <= 0x4590u && found_slots < kCandidateSlots; ++b1) {
            const float big = bf16_to_f32(b1);
            const float big2 = big * big;
            for (uint16_t b2 = 0x4400u; b2 <= 0x4560u && found_slots < kCandidateSlots; ++b2) {
                const float bal = bf16_to_f32(b2);
                const float s_fma = std::fmaf(bal, bal, big2);
                const float s_add = big2 + bal * bal;
                if (s_fma != s_add || s_fma < 16777216.0f || s_fma >= 33554432.0f) {
                    continue;
                }
                if ((f32_to_bits(s_fma) & 1u) != 0u) {
                    continue;
                }
                const float mean_a = s_fma / fd + kProbeEps;
                const float mean_b = (s_fma + 4.0f) / fd + kProbeEps;
                const float inv_a = static_cast<float>(1.0 / std::sqrt(static_cast<double>(mean_a)));
                const float inv_b = static_cast<float>(1.0 / std::sqrt(static_cast<double>(mean_b)));
                bool pair_used = false;
                for (int m = 0; m < 128 && found_slots < kCandidateSlots && !pair_used; ++m) {
                    const float pa = witness_vals[m] * inv_a;
                    const float pb = witness_vals[m] * inv_b;
                    for (int slot = 0; slot < kCandidateSlots; ++slot) {
                        if (!candidates[slot].valid &&
                            f32_to_bf16_rne(shift_ulp(pa, kTargetOffsets[slot])) !=
                                f32_to_bf16_rne(shift_ulp(pb, kTargetOffsets[slot]))) {
                            candidates[slot] = {big, bal, inv_a, true};
                            ++found_slots;
                            pair_used = true;
                            break;
                        }
                    }
                }
            }
        }

        const Array nw_bf16 = mx::ones({d}, mx::bfloat16);
        const Array zeros_bf16 = mx::zeros({1, d}, mx::bfloat16);
        const size_t stride_d = static_cast<size_t>(d);

        for (const auto& cand : candidates) {
            if (!cand.valid) {
                continue;
            }
            std::vector<int> order(128);
            for (int m = 0; m < 128; ++m) {
                order[static_cast<size_t>(m)] = m;
            }
            std::sort(order.begin(), order.end(), [&](int lhs, int rhs) {
                const int dl = std::abs(
                    static_cast<int>(f32_to_bits(witness_vals[lhs] * cand.inv_a) & 0xFFFFu) - 0x8000);
                const int dr = std::abs(
                    static_cast<int>(f32_to_bits(witness_vals[rhs] * cand.inv_a) & 0xFFFFu) - 0x8000);
                return dl < dr;
            });

            std::vector<float> x_vals(static_cast<size_t>(kProbeRows) * stride_d, 0.0f);
            auto fill_base = [&](size_t row_off) {
                x_vals[row_off + 0] = cand.big;
                x_vals[row_off + 1] = cand.bal;
                for (size_t w = 0; w < kWitnessCount; ++w) {
                    x_vals[row_off + kWitnessStart + w] = witness_vals[order[w]];
                }
            };
            for (int k = 0; k < kCapRows; ++k) {
                const int cap_threads = 32 * (k + 1);
                const size_t row_off = static_cast<size_t>(k) * stride_d;
                fill_base(row_off);
                const size_t stride_col = static_cast<size_t>(4 * cap_threads);
                for (size_t j = 0; j < 4; ++j) {
                    x_vals[row_off + stride_col + j] = 1.0f;
                }
            }
            fill_base(static_cast<size_t>(kRowA) * stride_d);
            fill_base(static_cast<size_t>(kRowB) * stride_d);
            x_vals[static_cast<size_t>(kRowB) * stride_d + 4] = 2.0f;

            const Array x_probe = mx::astype(
                Array(x_vals.data(), {kProbeRows, d}, mx::float32), mx::bfloat16);
            const Array ref_bf16 = mx::contiguous(mx::fast::rms_norm(x_probe, nw_bf16, kProbeEps));
            const Array ref_raw = mx::view(ref_bf16, mx::uint16);
            mx::eval(ref_raw);
            mx::synchronize();

            const uint16_t* ref_ptr = ref_raw.data<uint16_t>();
            size_t witness_col = stride_d;
            uint16_t bits_b = 0;
            for (size_t w = 0; w < kWitnessCount; ++w) {
                const size_t col = kWitnessStart + w;
                const uint16_t ba = ref_ptr[static_cast<size_t>(kRowA) * stride_d + col];
                const uint16_t bb = ref_ptr[static_cast<size_t>(kRowB) * stride_d + col];
                if (ba != bb) {
                    witness_col = col;
                    bits_b = bb;
                    break;
                }
            }
            if (witness_col == stride_d) {
                continue;
            }

            bool all_caps_full = true;
            for (int k = 0; k < kCapRows; ++k) {
                if (ref_ptr[static_cast<size_t>(k) * stride_d + witness_col] != bits_b) {
                    all_caps_full = false;
                    break;
                }
            }
            if (!all_caps_full) {
                ok = false;
                break;
            }

            const Array one = mx::astype(Array(1.0f), mx::bfloat16);
            const Array ref_out = mx::contiguous(ref_bf16 * (one + zeros_bf16) + zeros_bf16);
            const Array got_out = mx::contiguous(
                h3_rms_adaln_dual_launch(
                    x_probe, nw_bf16, zeros_bf16, zeros_bf16, zeros_bf16, zeros_bf16, 16, kProbeEps));
            mx::eval(ref_out, got_out);
            mx::synchronize();
            ok = ref_out.shape() == got_out.shape() &&
                 ref_out.dtype() == got_out.dtype() &&
                 ref_out.nbytes() == got_out.nbytes() &&
                 std::memcmp(ref_out.data<void>(), got_out.data<void>(), ref_out.nbytes()) == 0;
            break;
        }
    } catch (...) {
        ok = false;
    }
    std::lock_guard<std::mutex> lock(cache_mu);
    cache[d] = ok;
    return ok;
}

Array stock_h3_rms_adaln_dual(const Array& x, const Array& norm_w,
                              const Array& g_txt, const Array& b_txt,
                              const Array& g_img, const Array& b_img,
                              int n_txt, float eps) {
    const int n = x.shape(0);
    const int d = x.shape(1);
    const auto h = mx::fast::rms_norm(x, norm_w, eps);
    const auto h_txt = mx::slice(h, {0, 0}, {n_txt, d});
    const auto h_img = mx::slice(h, {n_txt, 0}, {n, d});
    const auto one = mx::astype(Array(1.0f), mx::bfloat16);
    const auto out_txt = h_txt * (one + g_txt) + b_txt;
    const auto out_img = h_img * (one + g_img) + b_img;
    return mx::concatenate({out_txt, out_img}, 0);
}

Array stock_h3_gated_residual_dual(const Array& x, const Array& delta,
                                   const Array& a_txt, const Array& a_img, int n_txt) {
    const int n = x.shape(0);
    const int d = x.shape(1);
    const auto d_txt = mx::slice(delta, {0, 0}, {n_txt, d});
    const auto d_img = mx::slice(delta, {n_txt, 0}, {n, d});
    return x + mx::concatenate({a_txt * d_txt, a_img * d_img}, 0);
}

Array stock_h3_qk_norm_partial_rope_pack(const Array& x, const Array& norm_w,
                                         const Array& cos_t, const Array& sin_t, float eps) {
    const int n = x.shape(0);
    const int h = x.shape(1);
    const int dim = x.shape(2);
    const int half_rot = cos_t.shape(2);
    const int rot_dim = 2 * half_rot;
    auto q = mx::fast::rms_norm(x, norm_w, eps);
    const auto x1 = mx::astype(mx::slice(q, {0, 0, 0}, {n, h, half_rot}), mx::float32);
    const auto x2 = mx::astype(mx::slice(q, {0, 0, half_rot}, {n, h, rot_dim}), mx::float32);
    const auto r1 = mx::astype(x1 * cos_t - x2 * sin_t, q.dtype());
    const auto r2 = mx::astype(x2 * cos_t + x1 * sin_t, q.dtype());
    Array rot(0.0f);
    if (rot_dim == dim) {
        rot = mx::concatenate({r1, r2}, -1);
    } else {
        const auto pass = mx::slice(q, {0, 0, rot_dim}, {n, h, dim});
        rot = mx::concatenate({r1, r2, pass}, -1);
    }
    return mx::transpose(mx::expand_dims(rot, 0), {0, 2, 1, 3});
}

Array silu(const Array& x) {
    return x * mx::sigmoid(x);
}

Array affine_rms(const Weights& w, const Array& x, const std::string& prefix, float eps) {
    return mx::fast::rms_norm(x, w.get(prefix + ".weight"), eps);
}

Array linear_bias_fp32(const Weights& w, const Array& x, const std::string& prefix) {
    const auto x32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    const auto& wt = w.get(prefix + ".weight");
    const auto wt32 = wt.dtype() == mx::float32 ? wt : mx::astype(wt, mx::float32);
    auto y = mx::matmul(x32, mx::transpose(wt32));
    if (w.has(prefix + ".bias")) {
        const auto& b = w.get(prefix + ".bias");
        y = y + (b.dtype() == mx::float32 ? b : mx::astype(b, mx::float32));
    }
    return y;
}

Array linear_with_optional_bias(const Weights& w, const Array& x, const std::string& prefix) {
    auto y = w.linear(x, prefix);
    if (w.has(prefix + ".bias")) {
        const auto& b = w.get(prefix + ".bias");
        y = y + (b.dtype() == y.dtype() ? b : mx::astype(b, y.dtype()));
    }
    return y;
}

std::string block_prefix(int index) {
    return "transformer_blocks." + std::to_string(index);
}

std::string refiner_block_prefix(int index) {
    return "token_refiner.refiner_blocks." + std::to_string(index);
}

Array sdpa_bidirectional(const Array& q, const Array& k, const Array& v, float scale) {
    // q/k/v: [N, H, D_h] -> [1, H, N, D_h], never materializing [H, N, N].
    const auto pack = [](const Array& a) {
        return mx::transpose(mx::expand_dims(a, 0), {0, 2, 1, 3});
    };
    const auto y = mx::fast::scaled_dot_product_attention(pack(q), pack(k), pack(v), scale, -1, "");
    return mx::reshape(mx::transpose(y, {0, 2, 1, 3}), {q.shape(0), q.shape(1) * q.shape(2)});
}

// Diffusers SwiGLU FFN: ff.net.0.proj is [value, gate], bias=False.
Array swiglu_ffn(const Weights& w, const Array& x, const std::string& ff_prefix, int ffn_size) {
    const auto uv = w.linear(x, ff_prefix + ".net.0.proj");
    return w.linear(h3_packed_swiglu(uv, ffn_size), ff_prefix + ".net.2");
}

Array block_attention(const Weights& w, const Array& x, const std::string& attn_prefix,
                      const H3RopeTable* rope, const H3DitConfig& cfg) {
    const int n = x.shape(0);
    auto q = mx::reshape(w.linear(x, attn_prefix + ".to_q"), {n, cfg.num_heads, cfg.head_dim});
    auto k = mx::reshape(w.linear(x, attn_prefix + ".to_k"), {n, cfg.num_heads, cfg.head_dim});
    const auto v = mx::reshape(w.linear(x, attn_prefix + ".to_v"), {n, cfg.num_heads, cfg.head_dim});

    const auto& q_norm_w = w.get(attn_prefix + ".norm_q.weight");
    const auto& k_norm_w = w.get(attn_prefix + ".norm_k.weight");
    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    if (rope && h3_dit_fused_enabled() && mx::default_device() == mx::Device::gpu &&
        cfg.head_dim == 128 && cfg.rope_axes_freqs == 16 &&
        q.dtype() == mx::bfloat16 && k.dtype() == mx::bfloat16 &&
        q_norm_w.dtype() == mx::bfloat16 && k_norm_w.dtype() == mx::bfloat16) {
        const auto q_packed = h3_qk_norm_partial_rope_pack(q, q_norm_w, rope->cos, rope->sin, cfg.rms_eps);
        const auto k_packed = h3_qk_norm_partial_rope_pack(k, k_norm_w, rope->cos, rope->sin, cfg.rms_eps);
        const auto v_packed = mx::transpose(mx::expand_dims(v, 0), {0, 2, 1, 3});
        const auto y = mx::fast::scaled_dot_product_attention(q_packed, k_packed, v_packed, scale, -1, "");
        const auto attended = mx::reshape(mx::transpose(y, {0, 2, 1, 3}), {n, cfg.num_heads * cfg.head_dim});
        return w.linear(attended, attn_prefix + ".to_out.0");
    }

    q = mx::fast::rms_norm(q, q_norm_w, cfg.rms_eps);
    k = mx::fast::rms_norm(k, k_norm_w, cfg.rms_eps);

    if (rope) {
        q = apply_h3_partial_rope(q, *rope, cfg);
        k = apply_h3_partial_rope(k, *rope, cfg);
    }

    const auto attended = sdpa_bidirectional(q, k, v, scale);
    return w.linear(attended, attn_prefix + ".to_out.0");
}

Array patchify_latent(const Array& latent, int patch_size) {
    // latent: [1, C, H_lat, W_lat] -> [H_p * W_p, C * p * p]
    const int c = latent.shape(1);
    const int h_lat = latent.shape(2);
    const int w_lat = latent.shape(3);
    if (h_lat % patch_size != 0 || w_lat % patch_size != 0) {
        throw std::runtime_error("Latent dimensions must be divisible by patch_size");
    }
    const int hp = h_lat / patch_size;
    const int wp = w_lat / patch_size;
    auto x = mx::reshape(latent, {c, hp, patch_size, wp, patch_size});
    x = mx::transpose(x, {1, 3, 0, 2, 4});
    return mx::reshape(x, {hp * wp, c * patch_size * patch_size});
}

Array unpatchify_latent(const Array& tokens, int c, int lat_h, int lat_w, int patch_size) {
    // tokens: [H_p * W_p, C * p * p] -> [1, C, lat_h, lat_w]
    const int hp = lat_h / patch_size;
    const int wp = lat_w / patch_size;
    auto x = mx::reshape(tokens, {hp, wp, c, patch_size, patch_size});
    x = mx::transpose(x, {2, 0, 3, 1, 4});
    return mx::reshape(x, {1, c, lat_h, lat_w});
}

std::vector<std::filesystem::path> collect_shards(const std::filesystem::path& path) {
    if (std::filesystem::is_regular_file(path)) {
        return {path};
    }
    if (!std::filesystem::is_directory(path)) {
        throw std::runtime_error("H3 DiT path does not exist: " + path.string());
    }
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(path)) {
        if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
        throw std::runtime_error("No .safetensors files found in " + path.string());
    }
    return files;
}

} // namespace

H3DitFusedHitCounts h3_dit_fused_hit_counts() noexcept {
    return H3DitFusedHitCounts{
        .rms_adaln = g_h3_rms_adaln_hits.load(std::memory_order_relaxed),
        .gated_residual = g_h3_gated_residual_hits.load(std::memory_order_relaxed),
        .gated_residual_rms_adaln = g_h3_gated_residual_rms_adaln_hits.load(std::memory_order_relaxed),
        .qk_norm_partial_rope = g_h3_qk_norm_partial_rope_hits.load(std::memory_order_relaxed),
        .packed_swiglu = g_h3_packed_swiglu_hits.load(std::memory_order_relaxed),
    };
}

void reset_h3_dit_fused_hit_counts() noexcept {
    g_h3_rms_adaln_hits.store(0, std::memory_order_relaxed);
    g_h3_gated_residual_hits.store(0, std::memory_order_relaxed);
    g_h3_gated_residual_rms_adaln_hits.store(0, std::memory_order_relaxed);
    g_h3_qk_norm_partial_rope_hits.store(0, std::memory_order_relaxed);
    g_h3_packed_swiglu_hits.store(0, std::memory_order_relaxed);
}

void set_h3_rms_adaln_wide_qualified_override_for_test(std::optional<bool> value) noexcept {
    g_h3_rms_adaln_wide_qualified_override = value;
}

bool h3_rms_adaln_wide_qualified_for_test(int d) {
    return h3_rms_adaln_wide_qualified(d);
}

Array h3_rms_adaln_dual(const Array& x, const Array& norm_w,
                        const Array& g_txt, const Array& b_txt,
                        const Array& g_img, const Array& b_img,
                        int n_txt, float eps) {
    if (h3_dit_fused_enabled() && mx::default_device() == mx::Device::gpu &&
        x.ndim() == 2 && x.shape(0) > 0 && x.shape(1) >= 8 && n_txt >= 0 && n_txt <= x.shape(0) &&
        x.dtype() == mx::bfloat16 && norm_w.dtype() == mx::bfloat16 &&
        g_txt.dtype() == mx::bfloat16 && b_txt.dtype() == mx::bfloat16 &&
        g_img.dtype() == mx::bfloat16 && b_img.dtype() == mx::bfloat16 &&
        norm_w.ndim() == 1 && norm_w.shape(0) == x.shape(1) &&
        is_h3_mod_vec(g_txt, x.shape(1)) &&
        is_h3_mod_vec(b_txt, x.shape(1)) &&
        is_h3_mod_vec(g_img, x.shape(1)) &&
        is_h3_mod_vec(b_img, x.shape(1)) &&
        h3_rms_adaln_wide_qualified(x.shape(1))) {
        g_h3_rms_adaln_hits.fetch_add(1, std::memory_order_relaxed);
        return h3_rms_adaln_dual_launch(x, norm_w, g_txt, b_txt, g_img, b_img, n_txt, eps);
    }
    return stock_h3_rms_adaln_dual(x, norm_w, g_txt, b_txt, g_img, b_img, n_txt, eps);
}

Array h3_gated_residual_dual(const Array& x, const Array& delta,
                             const Array& a_txt, const Array& a_img, int n_txt) {
    if (h3_dit_fused_enabled() && mx::default_device() == mx::Device::gpu &&
        x.ndim() == 2 && delta.ndim() == 2 && x.shape() == delta.shape() &&
        x.shape(0) > 0 && x.shape(1) >= 8 && (x.shape(1) % 4 == 0) &&
        n_txt >= 0 && n_txt <= x.shape(0) &&
        x.dtype() == mx::bfloat16 && delta.dtype() == mx::bfloat16 &&
        a_txt.dtype() == mx::bfloat16 && a_img.dtype() == mx::bfloat16 &&
        is_h3_mod_vec(a_txt, x.shape(1)) &&
        is_h3_mod_vec(a_img, x.shape(1))) {
        g_h3_gated_residual_hits.fetch_add(1, std::memory_order_relaxed);
        const int n = x.shape(0);
        const int d = x.shape(1);
        const int cols4 = d / 4;
        static const auto kernel = vf::metal_kernel(
            "vf_h3_gated_residual_dual",
            {"x", "delta", "a_txt", "a_img", "n_txt"},
            {"out"},
            kH3GatedResidualDualSrc,
            "",
            true,
            false);
        return kernel(
            {x, delta, a_txt, a_img, Array(n_txt, mx::int32)},
            {x.shape()},
            {mx::bfloat16},
            {cols4, n, 1},
            {64, 1, 1},
            {{"N", n}, {"D", d}},
            std::nullopt,
            false,
            {})[0];
    }
    return stock_h3_gated_residual_dual(x, delta, a_txt, a_img, n_txt);
}

std::pair<Array, Array> h3_gated_residual_rms_adaln_dual(
    const Array& x, const Array& delta,
    const Array& a_txt, const Array& a_img,
    const Array& norm_w,
    const Array& g_txt, const Array& b_txt,
    const Array& g_img, const Array& b_img,
    int n_txt, float eps) {
    const bool d_ok = x.ndim() == 2 &&
                      (x.shape(1) >= 4096 ? (x.shape(1) % 4 == 0)
                                          : (x.shape(1) >= 128 && x.shape(1) % 128 == 0));
    const bool shape_ok = d_ok && delta.ndim() == 2 && x.shape() == delta.shape() &&
                          x.shape(0) > 0 && n_txt >= 0 && n_txt <= x.shape(0) &&
                          x.dtype() == mx::bfloat16 && delta.dtype() == mx::bfloat16 &&
                          a_txt.dtype() == mx::bfloat16 && a_img.dtype() == mx::bfloat16 &&
                          norm_w.dtype() == mx::bfloat16 &&
                          g_txt.dtype() == mx::bfloat16 && b_txt.dtype() == mx::bfloat16 &&
                          g_img.dtype() == mx::bfloat16 && b_img.dtype() == mx::bfloat16 &&
                          norm_w.ndim() == 1 && norm_w.shape(0) == x.shape(1) &&
                          is_h3_mod_vec(a_txt, x.shape(1)) && is_h3_mod_vec(a_img, x.shape(1)) &&
                          is_h3_mod_vec(g_txt, x.shape(1)) && is_h3_mod_vec(b_txt, x.shape(1)) &&
                          is_h3_mod_vec(g_img, x.shape(1)) && is_h3_mod_vec(b_img, x.shape(1)) &&
                          is_h3_row_contiguous(x) && is_h3_row_contiguous(delta) &&
                          is_h3_row_contiguous(a_txt) && is_h3_row_contiguous(a_img) &&
                          is_h3_row_contiguous(norm_w) &&
                          is_h3_row_contiguous(g_txt) && is_h3_row_contiguous(b_txt) &&
                          is_h3_row_contiguous(g_img) && is_h3_row_contiguous(b_img) &&
                          mx::default_device() == mx::Device::gpu;
    if (shape_ok && h3_dit_fused_enabled() && h3_rms_adaln_wide_qualified(x.shape(1))) {
        g_h3_gated_residual_rms_adaln_hits.fetch_add(1, std::memory_order_relaxed);
        const int rows = x.shape(0);
        const int d = x.shape(1);
        const int tg_size = (d >= 4096) ? 1024 : (d / 4);
        const int sg_count = tg_size / 32;
        const int max_iters = ((d / 4) + tg_size - 1) / tg_size;
        static const auto kernel = vf::metal_kernel(
            "vf_h3_gated_residual_rms_adaln_dual",
            {"x", "delta", "a_txt", "a_img", "norm_w", "g_txt", "b_txt", "g_img", "b_img", "n_txt", "eps"},
            {"x_out", "h_out"},
            kH3GatedResidualRmsAdalnDualSrc,
            "",
            true);
        auto outs = kernel(
            {x, delta, a_txt, a_img, norm_w, g_txt, b_txt, g_img, b_img,
             Array(n_txt, mx::int32), Array(eps, mx::float32)},
            {x.shape(), x.shape()},
            {mx::bfloat16, mx::bfloat16},
            {tg_size, rows, 1},
            {tg_size, 1, 1},
            {{"D", d}, {"TG_SIZE", tg_size}, {"SG_COUNT", sg_count}, {"MAX_ITERS", max_iters}},
            std::nullopt,
            false,
            {});
        return {std::move(outs[0]), std::move(outs[1])};
    }
    auto x_new = h3_gated_residual_dual(x, delta, a_txt, a_img, n_txt);
    auto h_new = h3_rms_adaln_dual(x_new, norm_w, g_txt, b_txt, g_img, b_img, n_txt, eps);
    return {std::move(x_new), std::move(h_new)};
}

Array h3_qk_norm_partial_rope_pack(const Array& x, const Array& norm_w,
                                   const Array& cos_t, const Array& sin_t, float eps) {
    const bool grid_safe = x.ndim() == 3 && x.shape(1) > 0 &&
        static_cast<int64_t>(x.shape(1)) * 32LL <= static_cast<int64_t>(std::numeric_limits<int>::max());
    if (h3_dit_fused_enabled() && mx::default_device() == mx::Device::gpu &&
        grid_safe && x.shape(0) > 0 && x.shape(2) == 128 &&
        norm_w.ndim() == 1 && norm_w.shape(0) == 128 &&
        cos_t.ndim() == 3 && cos_t.shape(0) == x.shape(0) && cos_t.shape(1) == 1 && cos_t.shape(2) == 48 &&
        sin_t.ndim() == 3 && sin_t.shape(0) == x.shape(0) && sin_t.shape(1) == 1 && sin_t.shape(2) == 48 &&
        x.dtype() == mx::bfloat16 && norm_w.dtype() == mx::bfloat16 &&
        cos_t.dtype() == mx::float32 && sin_t.dtype() == mx::float32) {
        g_h3_qk_norm_partial_rope_hits.fetch_add(1, std::memory_order_relaxed);
        const int n = x.shape(0);
        const int h = x.shape(1);
        const int grid_x = static_cast<int>(static_cast<int64_t>(h) * 32LL);
        static const auto kernel = vf::metal_kernel(
            "vf_h3_qk_norm_partial_rope_pack",
            {"x", "norm_w", "cos_t", "sin_t", "eps"},
            {"out"},
            kH3QkNormPartialRopePackSrc,
            "",
            true,
            false);
        return kernel(
            {x, norm_w, cos_t, sin_t, Array(eps, mx::float32)},
            {{1, h, n, 128}},
            {mx::bfloat16},
            {grid_x, n, 1},
            {32, 1, 1},
            {{"N", n}, {"H", h}},
            std::nullopt,
            false,
            {})[0];
    }
    return stock_h3_qk_norm_partial_rope_pack(x, norm_w, cos_t, sin_t, eps);
}

Array h3_packed_swiglu(const Array& uv, int ffn_size) {
    if (uv.ndim() != 2 || uv.shape(0) <= 0 || ffn_size <= 0 ||
        static_cast<int64_t>(uv.shape(1)) != 2LL * static_cast<int64_t>(ffn_size)) {
        throw std::invalid_argument("Invalid H3 packed SwiGLU input shape or ffn_size");
    }
    const int rows = uv.shape(0);
    const int two_ffn = static_cast<int>(2LL * static_cast<int64_t>(ffn_size));
    const auto value = mx::slice(uv, {0, 0}, {rows, ffn_size});
    const auto gate = mx::slice(uv, {0, ffn_size}, {rows, two_ffn});
    if (h3_dit_fused_enabled() && mx::default_device() == mx::Device::gpu &&
        uv.dtype() == mx::bfloat16) {
        g_h3_packed_swiglu_hits.fetch_add(1, std::memory_order_relaxed);
        static const auto compiled = mx::compile([](const std::vector<Array>& inputs) {
            return std::vector<Array>{inputs[0] * (inputs[1] * mx::sigmoid(inputs[1]))};
        }, true);
        return compiled({value, gate})[0];
    }
    return value * silu(gate);
}

int H3AdalnTable::find_timestep(float t) const {
    for (size_t i = 0; i < timesteps.size(); ++i) {
        if (std::fabs(timesteps[i] - t) <= 1e-6f) {
            return static_cast<int>(i);
        }
    }
    throw std::runtime_error("Timestep not found in precomputed H3AdalnTable");
}

Weights load_h3_dit_weights(const std::filesystem::path& path) {
    Weights weights;
    for (const auto& shard : collect_shards(path)) {
        auto [tensors, metadata] = mx::load_safetensors(shard.string());
        (void)metadata;
        for (auto& [name, tensor] : tensors) {
            // Keep BF16 and FP32 weights verbatim without FP32 precasting.
            weights.tensors.emplace(name, std::move(tensor));
        }
    }
    return weights;
}

Array h3_timestep_sinusoidal(const std::vector<float>& timesteps, int freq_dim) {
    if (timesteps.empty() || freq_dim <= 0 || freq_dim % 2 != 0) {
        throw std::runtime_error("Invalid timesteps or time_freq_dim");
    }
    const int half = freq_dim / 2;
    const int u = static_cast<int>(timesteps.size());
    std::vector<float> out(static_cast<size_t>(u * freq_dim));
    for (int i = 0; i < u; ++i) {
        const double t = static_cast<double>(timesteps[static_cast<size_t>(i)]);
        for (int k = 0; k < half; ++k) {
            const double omega = std::pow(10000.0, -static_cast<double>(k) / static_cast<double>(half));
            const double angle = t * omega;
            // cos first, sin second (flip_sin_to_cos=True, downscale_freq_shift=0).
            out[static_cast<size_t>(i * freq_dim + k)] = static_cast<float>(std::cos(angle));
            out[static_cast<size_t>(i * freq_dim + half + k)] = static_cast<float>(std::sin(angle));
        }
    }
    return Array(out.data(), {u, freq_dim}, mx::float32);
}

Array h3_time_embed(const Weights& w, const std::vector<float>& timesteps, const H3DitConfig& cfg) {
    const auto sinu = h3_timestep_sinusoidal(timesteps, cfg.time_freq_dim);
    const auto h = silu(linear_bias_fp32(w, sinu, "time_embedder.linear_1"));
    return linear_bias_fp32(w, h, "time_embedder.linear_2");
}

H3AdalnTable precompute_h3_adaln(Weights& w, const std::vector<float>& unique_timesteps,
                                 const H3DitConfig& cfg, bool unload_projections) {
    H3AdalnTable table;
    table.timesteps = unique_timesteps;
    const int u = static_cast<int>(unique_timesteps.size());
    const auto emb = h3_time_embed(w, unique_timesteps, cfg);
    const auto silu_emb = mx::astype(silu(emb), mx::bfloat16);

    table.blocks.reserve(static_cast<size_t>(cfg.num_layers));
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string prefix = block_prefix(i) + ".adaln_proj.linear";
        auto mod = linear_with_optional_bias(w, silu_emb, prefix);
        mod = mx::reshape(mod, {u, 3, 6, cfg.hidden_size});
        mx::eval(mod);
        table.blocks.push_back(std::move(mod));
        if (unload_projections) {
            w.tensors.erase(prefix + ".weight");
            w.tensors.erase(prefix + ".bias");
        }
    }

    const std::string norm_out_prefix = "norm_out.linear";
    auto norm_mod = linear_with_optional_bias(w, silu_emb, norm_out_prefix);
    norm_mod = mx::reshape(norm_mod, {u, 2, cfg.hidden_size});
    mx::eval(norm_mod);
    table.norm_out = std::move(norm_mod);
    if (unload_projections) {
        w.tensors.erase(norm_out_prefix + ".weight");
        w.tensors.erase(norm_out_prefix + ".bias");
        mx::clear_cache();
    }
    return table;
}

H3RopeTable build_h3_mm_rope(int text_len, int lat_h, int lat_w, const H3DitConfig& cfg) {
    if (lat_h % cfg.patch_size != 0 || lat_w % cfg.patch_size != 0) {
        throw std::runtime_error("Latent dimensions must be divisible by patch_size");
    }
    const int hp = lat_h / cfg.patch_size;
    const int wp = lat_w / cfg.patch_size;
    const int n_img = hp * wp;
    const int total = text_len + n_img;
    const int f = cfg.rope_axes_freqs;
    const int half_rot = 3 * f;

    const double area = std::sqrt(static_cast<double>(lat_h) * static_cast<double>(lat_w));
    const double r_h = static_cast<double>(lat_h) / area;
    const double r_w = static_cast<double>(lat_w) / area;
    const double o_h = (1.0 - r_h) * 0.5;
    const double o_w = (1.0 - r_w) * 0.5;

    std::vector<double> ys(static_cast<size_t>(hp));
    std::vector<double> xs(static_cast<size_t>(wp));
    for (int i = 0; i < hp; ++i) {
        ys[static_cast<size_t>(i)] = 32.0 * (o_h + (static_cast<double>(i) / static_cast<double>(hp)) * r_h);
    }
    for (int j = 0; j < wp; ++j) {
        xs[static_cast<size_t>(j)] = 32.0 * (o_w + (static_cast<double>(j) / static_cast<double>(wp)) * r_w);
    }

    std::vector<double> inv_freq(static_cast<size_t>(f));
    for (int m = 0; m < f; ++m) {
        inv_freq[static_cast<size_t>(m)] = std::pow(
            cfg.rope_theta, -static_cast<double>(m) / static_cast<double>(f));
    }

    std::vector<float> cos_host(static_cast<size_t>(total * half_rot));
    std::vector<float> sin_host(static_cast<size_t>(total * half_rot));
    auto fill_row = [&](int row, double pt, double ph, double pw) {
        const size_t base = static_cast<size_t>(row * half_rot);
        for (int m = 0; m < f; ++m) {
            const double at = pt * inv_freq[static_cast<size_t>(m)];
            const double ah = ph * inv_freq[static_cast<size_t>(m)];
            const double aw = pw * inv_freq[static_cast<size_t>(m)];
            cos_host[base + m] = static_cast<float>(std::cos(at));
            sin_host[base + m] = static_cast<float>(std::sin(at));
            cos_host[base + f + m] = static_cast<float>(std::cos(ah));
            sin_host[base + f + m] = static_cast<float>(std::sin(ah));
            cos_host[base + 2 * f + m] = static_cast<float>(std::cos(aw));
            sin_host[base + 2 * f + m] = static_cast<float>(std::sin(aw));
        }
    };

    for (int k = 0; k < text_len; ++k) {
        fill_row(k, static_cast<double>(k), 0.0, 0.0);
    }
    int idx = text_len;
    for (int i = 0; i < hp; ++i) {
        for (int j = 0; j < wp; ++j) {
            fill_row(idx++, static_cast<double>(text_len), ys[static_cast<size_t>(i)], xs[static_cast<size_t>(j)]);
        }
    }

    return H3RopeTable{
        .cos = Array(cos_host.data(), {total, 1, half_rot}, mx::float32),
        .sin = Array(sin_host.data(), {total, 1, half_rot}, mx::float32),
    };
}

Array apply_h3_partial_rope(const Array& x, const H3RopeTable& rope, const H3DitConfig& cfg) {
    const int n = x.shape(0);
    const int heads = x.shape(1);
    const int dim = x.shape(2);
    const int half_rot = 3 * cfg.rope_axes_freqs;
    const int rot_dim = 2 * half_rot;
    if (rot_dim > dim) {
        throw std::runtime_error("Partial RoPE dimension exceeds head_dim");
    }

    const auto x1 = mx::astype(mx::slice(x, {0, 0, 0}, {n, heads, half_rot}), mx::float32);
    const auto x2 = mx::astype(mx::slice(x, {0, 0, half_rot}, {n, heads, rot_dim}), mx::float32);
    const auto r1 = mx::astype(x1 * rope.cos - x2 * rope.sin, x.dtype());
    const auto r2 = mx::astype(x2 * rope.cos + x1 * rope.sin, x.dtype());
    if (rot_dim == dim) {
        return mx::concatenate({r1, r2}, -1);
    }
    const auto pass = mx::slice(x, {0, 0, rot_dim}, {n, heads, dim});
    return mx::concatenate({r1, r2, pass}, -1);
}

Array run_h3_token_refiner(const Weights& w, const Array& prompt_embeds, const H3DitConfig& cfg) {
    auto x = linear_with_optional_bias(w, mx::astype(prompt_embeds, mx::bfloat16), "context_embedder");
    for (int i = 0; i < cfg.num_refiner_layers; ++i) {
        const std::string blk = refiner_block_prefix(i);
        const auto h1 = affine_rms(w, x, blk + ".norm1", cfg.rms_eps);
        x = x + block_attention(w, h1, blk + ".attn", nullptr, cfg);
        const auto h2 = affine_rms(w, x, blk + ".norm2", cfg.rms_eps);
        x = x + swiglu_ffn(w, h2, blk + ".ff", cfg.ffn_size);
        mx::eval(x);
    }
    x = affine_rms(w, x, "token_refiner.final_norm", cfg.rms_eps);
    mx::eval(x);
    return x;
}

Array h3_dit_forward_step(const Weights& w, const Array& latent, const Array& refined_text,
                          const H3RopeTable& rope, float t_img, float t_text, int step_index,
                          const H3AdalnTable* adaln_table, const H3DitConfig& cfg) {
    const int lat_c = latent.shape(1);
    const int lat_h = latent.shape(2);
    const int lat_w = latent.shape(3);
    const int n_txt = refined_text.shape(0);

    // FP32 proj_in + bias, then enter the BF16 single-stream trunk.
    const auto patches = patchify_latent(latent, cfg.patch_size);
    const auto img_tokens = mx::astype(linear_bias_fp32(w, patches, "proj_in"), mx::bfloat16);
    const int n_img = img_tokens.shape(0);
    auto x = mx::concatenate({mx::astype(refined_text, mx::bfloat16), img_tokens}, 0);

    // Prepare online SiLU(time_embed) only when no precomputed table is passed.
    std::optional<Array> online_silu_emb;
    int u_img = 0;
    int u_txt = 0;
    if (adaln_table) {
        u_img = adaln_table->find_timestep(t_img);
        u_txt = adaln_table->find_timestep(t_text);
    } else {
        std::vector<float> ts = {t_img};
        u_img = 0;
        if (std::fabs(t_text - t_img) <= 1e-6f) {
            u_txt = 0;
        } else {
            ts.push_back(t_text);
            u_txt = 1;
        }
        online_silu_emb = mx::astype(silu(h3_time_embed(w, ts, cfg)), mx::bfloat16);
    }

    auto slice_mod = [&](const Array& mod_u36d, int u_idx, int g_idx, int chunk) {
        auto s = mx::reshape(
            mx::slice(mod_u36d, {u_idx, g_idx, chunk, 0},
                      {u_idx + 1, g_idx + 1, chunk + 1, cfg.hidden_size}),
            {1, cfg.hidden_size});
        return s.dtype() == mx::bfloat16 ? s : mx::astype(s, mx::bfloat16);
    };

    auto apply_rms_mod = [&](const Array& in_x, const std::string& norm_prefix,
                             const Array& mod_u36d, int beta_c, int gamma_c) {
        const auto b_txt = slice_mod(mod_u36d, u_txt, 1, beta_c);
        const auto g_txt = slice_mod(mod_u36d, u_txt, 1, gamma_c);
        const auto b_img = slice_mod(mod_u36d, u_img, 0, beta_c);
        const auto g_img = slice_mod(mod_u36d, u_img, 0, gamma_c);
        return h3_rms_adaln_dual(
            in_x, w.get(norm_prefix + ".weight"), g_txt, b_txt, g_img, b_img, n_txt, cfg.rms_eps);
    };

    auto apply_gated_residual = [&](const Array& in_x, const Array& delta,
                                    const Array& mod_u36d, int alpha_c) {
        const auto a_txt = slice_mod(mod_u36d, u_txt, 1, alpha_c);
        const auto a_img = slice_mod(mod_u36d, u_img, 0, alpha_c);
        return h3_gated_residual_dual(in_x, delta, a_txt, a_img, n_txt);
    };

    auto apply_gated_residual_rms_mod = [&](const Array& in_x, const Array& delta,
                                            const Array& res_mod, int alpha_c,
                                            const std::string& norm_prefix,
                                            const Array& norm_mod, int beta_c, int gamma_c) {
        const auto a_txt = slice_mod(res_mod, u_txt, 1, alpha_c);
        const auto a_img = slice_mod(res_mod, u_img, 0, alpha_c);
        const auto b_txt = slice_mod(norm_mod, u_txt, 1, beta_c);
        const auto g_txt = slice_mod(norm_mod, u_txt, 1, gamma_c);
        const auto b_img = slice_mod(norm_mod, u_img, 0, beta_c);
        const auto g_img = slice_mod(norm_mod, u_img, 0, gamma_c);
        return h3_gated_residual_rms_adaln_dual(
            in_x, delta, a_txt, a_img, w.get(norm_prefix + ".weight"),
            g_txt, b_txt, g_img, b_img, n_txt, cfg.rms_eps);
    };

    auto load_block_mod = [&](int layer_idx) -> Array {
        const std::string blk = block_prefix(layer_idx);
        return adaln_table
            ? adaln_table->blocks[static_cast<size_t>(layer_idx)]
            : mx::reshape(linear_with_optional_bias(w, *online_silu_emb, blk + ".adaln_proj.linear"),
                          {online_silu_emb->shape(0), 3, 6, cfg.hidden_size});
    };

    if (cfg.num_layers > 0) {
        Array mod_u36d = load_block_mod(0);
        Array h1 = apply_rms_mod(x, block_prefix(0) + ".norm1", mod_u36d, 0, 1);
        for (int i = 0; i < cfg.num_layers; ++i) {
            const std::string blk = block_prefix(i);
            const auto attn_out = block_attention(w, h1, blk + ".attn", &rope, cfg);
            auto [x_mid, h2] = apply_gated_residual_rms_mod(
                x, attn_out, mod_u36d, 2, blk + ".norm2", mod_u36d, 3, 4);
            x = std::move(x_mid);

            const auto ffn_out = swiglu_ffn(w, h2, blk + ".ff", cfg.ffn_size);
            if (i + 1 < cfg.num_layers) {
                Array next_mod = load_block_mod(i + 1);
                auto [x_next, h1_next] = apply_gated_residual_rms_mod(
                    x, ffn_out, mod_u36d, 5, block_prefix(i + 1) + ".norm1", next_mod, 0, 1);
                x = std::move(x_next);
                h1 = std::move(h1_next);
                mod_u36d = std::move(next_mod);
                mx::eval(x, h1);
            } else {
                x = apply_gated_residual(x, ffn_out, mod_u36d, 5);
                mx::eval(x);
            }
        }
    }

    // Read out image tokens through affine norm_out.norm + (shift, scale) -> FP32 PDD head.
    const auto x_img = mx::slice(x, {n_txt, 0}, {n_txt + n_img, cfg.hidden_size});
    const Array norm_mod = adaln_table
        ? adaln_table->norm_out
        : mx::reshape(linear_with_optional_bias(w, *online_silu_emb, "norm_out.linear"),
                      {online_silu_emb->shape(0), 2, cfg.hidden_size});
    const auto shift = mx::reshape(
        mx::slice(norm_mod, {u_img, 0, 0}, {u_img + 1, 1, cfg.hidden_size}), {1, cfg.hidden_size});
    const auto scale = mx::reshape(
        mx::slice(norm_mod, {u_img, 1, 0}, {u_img + 1, 2, cfg.hidden_size}), {1, cfg.hidden_size});
    const auto normed_img = affine_rms(w, x_img, "norm_out.norm", cfg.rms_eps)
        * (mx::astype(Array(1.0f), mx::bfloat16) + scale) + shift;

    if (step_index < 0 || step_index >= cfg.num_pdd_heads) {
        throw std::runtime_error("H3 PDD step_index out of range for pdd_proj_out heads");
    }
    const std::string head_prefix = "pdd_proj_out." + std::to_string(step_index);
    const auto vel_tokens = linear_bias_fp32(w, normed_img, head_prefix);
    return unpatchify_latent(vel_tokens, lat_c, lat_h, lat_w, cfg.patch_size);
}

} // namespace vf::h3
