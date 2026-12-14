#pragma once

// Batched GPTQ for DeepSeek-V4.1 routed experts: MLX affine 2- and 3-bit weights in groups
// of 64 columns with BF16 scales and biases, from FP32 weights and one input Hessian per
// expert.
//
// The CPU factors each damped Hessian with Accelerate (AMX), one expert per thread. The
// Cholesky factor of the reversed matrix A = J H J (J reverses the order) gives the upper
// factor U of the inverse with U^T U = H^-1 as J L^-1 J, so a factorization and a triangular
// inverse replace the explicit inverse and its second factorization. A factor with a
// non-finite entry takes the next damping step. `prepare` returns the factors of a batch,
// so a caller can factor the next batch while the GPU sweeps this one.
//
// The GPU sweeps the columns in panels of 128, or 64 when the width is not a multiple of
// 128: one kernel quantizes a panel row by row, rounding each group's scale and bias to BF16
// before it quantizes, and spreads every column's error over the rest of the panel. One
// batched matmul applies the panel's error to the remaining columns.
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
// Experts factor in parallel on the CPU. A factor with a non-finite entry takes the next
// damping step.
Factor inverse_factor(const std::vector<float>& h, int batch, int d, const std::vector<int64_t>& samples);

// Factors and column order of one batch, computed on the CPU. `prepare` can run for the next
// batch while the GPU sweeps the current one.
struct Prepared {
    int batch = 0;
    int d = 0;
    bool act_order = false;
    // False for `identity`: the sweep then skips the error feedback.
    bool feedback = true;
    std::vector<int32_t> perm;  // [batch, d] solve order of the columns
    Factor factor;              // of the Hessians in that order
};

Prepared prepare(const std::vector<float>& h, int batch, int d, const std::vector<int64_t>& samples,
                 bool act_order);

// Round to nearest with the same group rule (U = I). Act order needs the Hessians for the order.
Prepared identity(int batch, int d, const std::vector<float>* act_order_h);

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
    // False gives the round-to-nearest baseline with the same group rule. Only the solve from
    // Hessians reads it. A solve from `Prepared` follows `Prepared::feedback`.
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

// Quantize `w` ([batch, rows, d], cast to float32) against `h` (`batch` row-major [d, d]
// Hessians). The width needs a multiple of 64: panels take 128 columns, or 64 when the width
// is not a multiple of 128.
Result solve(const mx::array& w, const std::vector<float>& h, const std::vector<int64_t>& samples,
             const Options& options, Timings* timings = nullptr);

// The same with factors from `prepare` or `identity`. `Prepared::feedback` decides the
// error feedback.
Result solve(const mx::array& w, const Prepared& prepared, const Options& options, Timings* timings = nullptr);

// `mx::dequantize` of one part, float32 [batch, rows, d].
mx::array dequantize(const Part& part);

// Per expert sum over rows of (w - q) H (w - q)^T, the change of the squared layer output
// summed over the calibration rows. `q` and `w` are float32 [batch, rows, d].
std::vector<double> output_error(const mx::array& w, const mx::array& q, const std::vector<float>& h);

}  // namespace vf::dsv41_gptq
