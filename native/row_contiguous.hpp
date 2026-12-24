#pragma once

#include <mlx/mlx.h>
#include <mlx/primitives.h>

#include <cstddef>
#include <string_view>

namespace vf {

// Returns true only when `a` is row contiguous now or is certain to be after evaluation.
// An evaluated array reports its flags. A lazy array is classified from its graph, and an
// unlisted primitive counts as unknown. `depth` bounds the walk through lazy inputs.
inline bool is_known_row_contiguous(const mlx::core::array& a, int depth = 0) {
    using mlx::core::array;
    if (depth > 16) {
        return false;
    }
    if (a.status() != array::Status::unscheduled) {
        return a.flags().row_contiguous;
    }
    if (!a.has_primitive()) {
        return false;
    }
    const std::string_view op = a.primitive().name();
    if (op == "Reshape" || op == "Squeeze" || op == "ExpandDims" || op == "AsType" ||
        op == "Copy" || op == "Abs" || op == "Sqrt" || op == "Cos" || op == "Sin") {
        return a.inputs().size() == 1 && is_known_row_contiguous(a.inputs()[0], depth + 1);
    }
    // RMSNorm keeps the strides of an input whose rows are dense, even when the outer axes
    // are permuted. Its output is row contiguous only when the normalized input is.
    if (op == "RMSNorm") {
        return a.inputs().size() >= 1 && is_known_row_contiguous(a.inputs()[0], depth + 1);
    }
    if (op.starts_with("Compiled")) {
        if (a.inputs().empty()) {
            return false;
        }
        for (const auto& in : a.inputs()) {
            if (in.size() == 1) {
                continue;
            }
            if (!is_known_row_contiguous(in, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    if (op == "Add" || op == "Subtract" || op == "Multiply" || op == "Divide" ||
        op == "Maximum" || op == "Minimum") {
        if (a.inputs().empty()) {
            return false;
        }
        for (const auto& raw_in : a.inputs()) {
            const array& in = (raw_in.status() == array::Status::unscheduled &&
                               raw_in.has_primitive() &&
                               std::string_view(raw_in.primitive().name()) == "Broadcast" &&
                               raw_in.inputs().size() == 1)
                                  ? raw_in.inputs()[0]
                                  : raw_in;
            if (in.size() == 1) {
                continue;
            }
            const bool same_shape = in.shape() == a.shape();
            const bool last_axis_vector = a.ndim() >= 1 && in.ndim() >= 1 &&
                in.size() == static_cast<size_t>(a.shape(-1)) && in.shape(-1) == a.shape(-1);
            if (!(same_shape || last_axis_vector) || !is_known_row_contiguous(in, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    return op == "Convolution" || op == "Matmul" || op == "QuantizedMatmul" ||
           op == "GatherQMM" || op == "CustomKernel" || op == "Concatenate" ||
           op == "Load" || op == "AddMM" || op == "Full" || op == "RandomBits" ||
           op == "Gather";
}

} // namespace vf
