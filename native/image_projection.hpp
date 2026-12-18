#pragma once

// Shared image linear projection and Conference-4 W8A8 INT8 engine.
// Supports dense BF16/FP32 layers, per-layer dynamic dispatch on external
// int8_convrot checkpoints (.weight + .weight_scale + .comfy_quant),
// Conference-4 H_256 = (1/16) H_4^{\otimes 4} orthogonal rotation,
// per-row symmetric int8 activation quantization, and unrotated FP16/BF16 LoRA bypass.

#include "text_weights.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace vf::image_proj {

struct ConvRotSpec {
    int group_size = 256;
};

struct RotatedQuantActivation {
    Array x_q;      // int8 [..., K]
    Array x_scale;  // float32 [..., 1] per-row symmetric scale
    Array x_orig;   // original unrotated input for FP16/BF16 LoRA bypass

    RotatedQuantActivation() : x_q(0), x_scale(0.0f), x_orig(0.0f) {}
};

struct LoraBypass {
    Array down;     // [rank, K] unrotated weight
    Array up;       // [N, rank] unrotated weight
    float coeff = 1.0f;

    LoraBypass() : down(0.0f), up(0.0f), coeff(1.0f) {}
    LoraBypass(Array d, Array u, float c) : down(std::move(d)), up(std::move(u)), coeff(c) {}
};

// Parses a .comfy_quant UTF-8 uint8 tensor and validates that it specifies
// format == "int8_tensorwise", convrot == true, and convrot_groupsize == 256.
// Throws std::runtime_error on malformed JSON or unsupported quantization specs.
ConvRotSpec parse_comfy_quant(const Array& comfy_quant_u8, const std::string& key_ctx);

// Normalizes raw .weight_scale to 1D float32 [out_features], accepting [N, 1],
// [N], or scalar []/[1] broadcast to [N]. Throws std::runtime_error otherwise.
Array normalize_weight_scale(const Array& raw_scale, int out_features, const std::string& key_ctx);

// Returns true when `w` contains an int8_convrot layer at `prefix`
// (`prefix + ".weight"` is int8 and `prefix + ".comfy_quant"` exists).
bool is_int8_convrot_layer(const Weights& w, const std::string& prefix);

// Batch-evaluates and validates all int8_convrot metadata in `w` and normalizes
// `.weight_scale` tensors in place to contiguous 1D float32 [out_features].
// Throws std::runtime_error on orphan metadata or invalid shapes/specs.
// Returns the number of int8_convrot layers prepared.
int prepare_convrot_weights(Weights& w);

// Infers the float activation dtype from a weight tensor, defaulting to
// bfloat16 when the tensor is stored as int8.
mx::Dtype infer_activation_dtype(const Array& weight);

// Applies symmetric orthogonal Conference-4 H_256 = (1/16) H_4^{\otimes 4}
// along the last dimension (must be divisible by 256). Returns float32.
Array apply_conference_h256(const Array& x_f32);

// Applies fused Conference-4 H_256 rotation and per-row symmetric int8
// quantization ([-127, 127]) along the last dimension. Reusable across sibling
// projections that consume the same input activation.
RotatedQuantActivation rotate_quantize_h256(const Array& x);

RotatedQuantActivation rms_modulate_rotate_quantize_h256(
    const Array& x, const Array& weight, const Array& gain, const Array& shift, float eps,
    const Array& modulated);

// Applies fused SwiGLU (silu(gate) * up, truncated to out_dtype) followed by
// Conference-4 H_256 rotation and per-row symmetric int8 quantization.
// Leaves x_orig unpopulated, so callers with LoRA bypasses must use the unfused path.
RotatedQuantActivation swiglu_rotate_quantize_h256(
    const Array& gate, const Array& up, mx::Dtype out_dtype);

// Applies fused gated multiplication (attn * sig_gate, truncated to out_dtype)
// followed by Conference-4 H_256 rotation and per-row symmetric int8 quantization.
// Leaves x_orig unpopulated, so callers with LoRA bypasses must use the unfused path.
RotatedQuantActivation mul_gate_rotate_quantize_h256(
    const Array& attn, const Array& sig_gate, mx::Dtype out_dtype);

// Returns true when the active GPU passed the W8A8 Metal 4 NAX qualification probe.
bool w8a8_nax_available(mx::Device device = mx::Device::gpu);

// Dequantizes selected token rows [L] from an int8_convrot embedding table
// (`prefix + ".weight"`, `prefix + ".weight_scale"`, `prefix + ".comfy_quant"`)
// via row-wise scale and inverse Conference-4 H_256, returning out_dtype [L, D]
// without dequantizing the full vocabulary table.
Array take_dequant_embed_h256(const Weights& w, const std::string& prefix,
                              const Array& token_ids, mx::Dtype out_dtype);

// Projects a pre-rotated activation against an int8_convrot layer at `prefix`
// (plus optional bias and unrotated LoRA bypass list), returning `out_dtype`.
// Set `VESPERFORGE_W8A8_REF=1` to force the exact FP32 reference path.
Array linear_w8a8(const RotatedQuantActivation& qx, const Weights& w,
                  const std::string& prefix, mx::Dtype out_dtype,
                  std::span<const LoraBypass> loras = {});

// Dynamic per-layer linear projection: routes int8_convrot layers through
// linear_w8a8 and dense BF16/FP32 layers through w.linear, applying any
// optional unrotated LoRA bypass entries.
Array linear_auto(const Array& x, const Weights& w, const std::string& prefix,
                  std::span<const LoraBypass> loras = {});

// Same as linear_auto, reusing a caller-prepared RotatedQuantActivation when
// non-null and the target layer is int8_convrot.
Array linear_auto_shared(const Array& x, const RotatedQuantActivation* shared_qx,
                         const Weights& w, const std::string& prefix,
                         std::span<const LoraBypass> loras = {});

} // namespace vf::image_proj
