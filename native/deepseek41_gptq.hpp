#pragma once

// Batched GPTQ for DeepSeek-V4.1 routed experts: MLX affine 2- and 3-bit weights in groups
// of 64 columns with BF16 scales and biases, from FP32 weights and one input Hessian per
// expert.
//
// The CPU factors each damped Hessian with Accelerate (AMX). The Cholesky factor of the
// reversed matrix A = J H J (J reverses the order) gives the upper factor U of the inverse
// with U^T U = H^-1 as J L^-1 J, so a factorization and a triangular inverse replace the
// explicit inverse and its second factorization. The GPU then sweeps the columns in panels
// of 128: one kernel quantizes a panel row by row, rounding each group's scale and bias to
// BF16 before it quantizes, and spreads every column's error over the rest of the panel.
// One batched matmul applies the panel's error to the remaining columns.
//
// Rows below `split` take `lo_bits`, the others `hi_bits`, so the 2- and 3-bit candidates
// of gate and up share one factor and one sweep. With `act_order` the columns are solved
// in descending Hessian diagonal order while each column keeps the scale and bias of its
// natural group, bound from the unquantized weights before the sweep. The codes return to
// natural order and pack like `mx::quantize`. With BF16 scales `mx::dequantize` computes
// in BF16, so the sweep rounds each dequantized value to BF16 too, and
// `mx::dequantize(..., 64, bits, "affine")` returns the exact values the sweep propagated
// errors against.
//
// Experts without samples or with a vanishing Hessian take round to nearest (U = I). The
// damping starts at 0.10 of the mean diagonal and rises to 0.25, 0.50 and 1.0 when the
// factorization fails, after which the expert also takes round to nearest.

#include <mlx/mlx.h>

#include <cstdint>
#include <vector>

namespace vf::dsv41_gptq {

namespace mx = mlx::core;

inline constexpr int group_size = 64;
inline constexpr int panel_cols = 128;
inline constexpr float damping[] = {0.10f, 0.25f, 0.50f, 1.0f};

// How an expert was solved.
enum class Path : uint8_t {
    gptq,    // damping 0.10 of the mean diagonal
    damped,  // a higher damping step
    rtn,     // round to nearest: no samples, a vanishing Hessian or no damping that factors
};

struct Factor {
    // Row-major [batch, d, d] upper factors.
    std::vector<float> u;
    std::vector<Path> paths;
    std::vector<float> damping;
};

// Upper factors of the damped inverse Hessians. `h` holds `batch` row-major [d, d] matrices.
Factor inverse_factor(const std::vector<float>& h, int batch, int d, const std::vector<int64_t>& samples);

struct Timings {
    double factor_ms = 0;
    double panel_ms = 0;
    double trail_ms = 0;
    double pack_ms = 0;
};

struct Options {
    int split = 0;
    int lo_bits = 2;
    int hi_bits = 3;
    bool act_order = false;
    // False gives the round-to-nearest baseline with the same group rule.
    bool feedback = true;
    // Keep the dequantized values the sweep used, in natural column order.
    bool record = false;
};

struct Part {
    int bits;
    int first_row;
    int rows;
    mx::array packed;  // uint32 [batch, rows, d * bits / 32]
    mx::array scales;  // bfloat16 [batch, rows, d / 64]
    mx::array biases;  // bfloat16 [batch, rows, d / 64]
};

struct Result {
    std::vector<Part> parts;
    std::vector<Path> paths;
    // float32 [batch, rows, d] when recorded, else empty.
    std::vector<mx::array> recorded;
};

// Quantize `w` (float32 [batch, rows, d]) against `h` (`batch` row-major [d, d] Hessians).
Result solve(const mx::array& w, const std::vector<float>& h, const std::vector<int64_t>& samples,
             const Options& options, Timings* timings = nullptr);

// `mx::dequantize` of one part, float32 [batch, rows, d].
mx::array dequantize(const Part& part);

// Per expert sum over rows of (w - q) H (w - q)^T, the change of the squared layer output
// summed over the calibration rows. `q` and `w` are float32 [batch, rows, d].
std::vector<double> output_error(const mx::array& w, const mx::array& q, const std::vector<float>& h);

}  // namespace vf::dsv41_gptq
