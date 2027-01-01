#pragma once

#include <mlx/mlx.h>
#include <mlx/primitives.h>

#include <cstddef>
#include <cstdlib>
#include <string_view>
#include <tuple>

namespace vf {

inline bool lazy_custom_row_contiguous_enabled() {
    // Set VESPERFORGE_LAZY_CUSTOM_ROW_CONTIG=0 to treat custom row-major primitives
    // other than TrellisNaxRowsSplit as unknown for A/B comparisons.
    const char* env = std::getenv("VESPERFORGE_LAZY_CUSTOM_ROW_CONTIG");
    return env == nullptr || std::string_view(env) != "0";
}

// Returns true when `a` is a lazy fill whose source holds one element.
inline bool is_single_element_fill(const mlx::core::array& a) {
    using mlx::core::array;
    const array* source = &a;
    while (source->size() != 1 && source->status() == array::Status::unscheduled &&
           source->has_primitive() && source->inputs().size() == 1) {
        const std::string_view op = source->primitive().name();
        if (op != "Broadcast" && op != "AsType") {
            return false;
        }
        source = &source->inputs()[0];
    }
    return source->size() == 1 ||
           (source->status() != array::Status::unscheduled && source->data_size() == 1);
}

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
    const auto& inputs = a.inputs();
    if (op == "Reshape" || op == "Squeeze" || op == "ExpandDims" || op == "AsType" ||
        op == "Copy" || op == "Abs" || op == "Sqrt" || op == "Cos" || op == "Sin" ||
        op == "Exp" || op == "Tanh" || op == "Sigmoid" || op == "ErfInv") {
        return inputs.size() == 1 && is_known_row_contiguous(inputs[0], depth + 1);
    }
    // RMSNorm and LayerNorm can keep the strides of an input with packed rows, even when an
    // outer axis is broadcast or permuted. Only a row contiguous input proves the output.
    if (op == "RMSNorm" || op == "LayerNorm") {
        return inputs.size() >= 1 && is_known_row_contiguous(inputs[0], depth + 1);
    }
    // Full copies the layout of a source that holds more than one element.
    if (op == "Full") {
        return inputs.size() == 1 &&
               (is_single_element_fill(inputs[0]) || is_known_row_contiguous(inputs[0], depth + 1));
    }
    // Contiguous shares a column-major input when it is built with `allow_col_major`.
    if (op == "Contiguous") {
        static const auto row_major = mlx::core::contiguous(array(0.0f), false).primitive_ptr();
        return a.primitive().is_equivalent(*row_major) ||
               (inputs.size() == 1 && is_known_row_contiguous(inputs[0], depth + 1));
    }
    // A 3D convolution can return a slice of an output padded to a multiple of 16 channels.
    if (op == "Convolution") {
        return a.ndim() != 5 || a.shape(-1) % 16 == 0;
    }
    // AddMM with an empty inner dimension scales its third input and can keep that layout.
    if (op == "AddMM") {
        return inputs.size() == 3 && inputs[0].ndim() >= 1 &&
               (inputs[0].shape(-1) > 0 || is_known_row_contiguous(inputs[2], depth + 1));
    }
    // A slice stays packed when only its first axis longer than one is partial.
    if (op == "Slice") {
        if (inputs.size() != 1 || inputs[0].ndim() != a.ndim()) {
            return false;
        }
        const auto step = std::get<2>(static_cast<const mlx::core::Slice&>(a.primitive()).state());
        if (step.size() != a.ndim()) {
            return false;
        }
        bool leading = true;
        for (int axis = 0; axis < static_cast<int>(a.ndim()); ++axis) {
            if (!leading && a.shape(axis) != inputs[0].shape(axis)) {
                return false;
            }
            if (a.shape(axis) > 1) {
                if (step[static_cast<size_t>(axis)] != 1) {
                    return false;
                }
                leading = false;
            }
        }
        return is_known_row_contiguous(inputs[0], depth + 1);
    }
    if (op.starts_with("Compiled")) {
        if (inputs.empty()) {
            return false;
        }
        for (const auto& in : inputs) {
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
        // A broadcast operand paired with a scalar leaves a broadcast result, so one operand
        // must cover the whole output.
        bool covers_output = false;
        for (const auto& raw_in : inputs) {
            const array& in = (raw_in.status() == array::Status::unscheduled &&
                               raw_in.has_primitive() &&
                               std::string_view(raw_in.primitive().name()) == "Broadcast" &&
                               raw_in.inputs().size() == 1)
                                  ? raw_in.inputs()[0]
                                  : raw_in;
            covers_output |= in.size() == a.size();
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
        return covers_output;
    }
    if (op == "Matmul" || op == "QuantizedMatmul" || op == "GatherQMM" ||
        op == "CustomKernel" || op == "Concatenate" || op == "Load" || op == "RandomBits" ||
        op == "Gather" || op == "Pad" || op == "RoPE" || op == "TrellisNaxRowsSplit") {
        return true;
    }
    if (!lazy_custom_row_contiguous_enabled()) {
        return false;
    }
    return op == "TrellisFoldedMoE" || op == "NemoChonkTrellisFoldedMoE" ||
           op == "TrellisNaxRowsGroup" ||
           op == "TrellisNaxPairedSwiglu" || op == "TrellisMoePrefillNax" ||
           op == "Metal41NAXMatmul" ||
           op == "Metal41NAXFp8Scaled" || op == "Metal41NAXFp8Block128" ||
           op == "Metal41NAXMxfp4Block32";
}

} // namespace vf
