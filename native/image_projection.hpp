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

enum class StorageKind : int {
    Dense = 0,
    Int8ConvRot = 1,
    Fp8Scaled = 2,
    Fp8PerRow = 3,
    Fp8Block128 = 4,
    Mxfp4 = 5,
    Nvfp4 = 6,
};

struct ConvRotSpec {
    int group_size = 256;
};

struct RotatedQuantActivation {
    Array x_q;      // int8 [..., K]
    Array x_scale;  // float32 [..., 1] per-row symmetric scale
    Array x_orig;   // original unrotated input for FP16/BF16 LoRA bypass

    RotatedQuantActivation() : x_q(0), x_scale(0.0f), x_orig(0.0f) {}
};

struct Fp8QuantActivation {
    Array x_q;      // uint8 [..., K] OCP FP8 E4M3FN
    Array x_scale;  // float32 [..., 1] (per-row) or [..., ceil(K/128)] (block-128)
    Array x_orig;   // original unquantized input for FP16/BF16 LoRA bypass
    bool block128 = false;

    Fp8QuantActivation() : x_q(0), x_scale(0.0f), x_orig(0.0f) {}
};

struct Mxfp4QuantActivation {
    Array x_q;      // uint8 [..., K/2] packed OCP FP4 E2M1FN (low nibble even, high nibble odd)
    Array x_scale;  // uint8 [..., K/32] OCP E8M0 per-32 block scales
    Array x_orig;   // original unquantized input for FP16/BF16 LoRA bypass

    Mxfp4QuantActivation() : x_q(0), x_scale(0), x_orig(0.0f) {}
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
bool parse_int8_comfy_quant_kind(const Array& comfy_quant_u8, const std::string& key_ctx,
                                 bool allow_plain_tensorwise = false);

// Normalizes raw .weight_scale to 1D float32 [out_features], accepting [N, 1],
// [N], or scalar []/[1] broadcast to [N]. Throws std::runtime_error otherwise.
Array normalize_weight_scale(const Array& raw_scale, int out_features, const std::string& key_ctx);

// Returns true when `w` contains an int8_convrot layer at `prefix`
// (`prefix + ".weight"` is int8 and `prefix + ".comfy_quant"` specifies convrot).
bool is_int8_convrot_layer(const Weights& w, const std::string& prefix);

// Returns true when `w` contains a plain non-rotated int8_tensorwise embedding
// table at `prefix` (only supported for `embed_tokens`).
bool is_int8_tensorwise_embed(const Weights& w, const std::string& prefix);

// Classifies the weight storage kind at `prefix` (Dense, Int8ConvRot, Fp8Scaled,
// Fp8PerRow, Fp8Block128, Mxfp4, or Nvfp4). Throws std::runtime_error on malformed metadata.
StorageKind classify_layer(const Weights& w, const std::string& prefix);

// Returns true when `w` contains a supported scaled FP8 E4M3FN layer at `prefix`.
bool is_fp8_layer(const Weights& w, const std::string& prefix);

// Returns true when `w` contains a supported MXFP4 (G=32) or NVFP4 (G=16) layer at `prefix`.
bool is_fp4_layer(const Weights& w, const std::string& prefix);

// Returns the logical input feature width K for the weight at `prefix`
// (2 * shape(1) for packed FP4 layers, shape(1) otherwise).
int logical_in_features(const Weights& w, const std::string& prefix);

// Batch-evaluates and validates all int8_convrot metadata in `w` and normalizes
// `.weight_scale` tensors in place to contiguous 1D float32 [out_features].
// Throws std::runtime_error on orphan metadata or invalid shapes/specs.
// Returns the number of int8_convrot layers prepared.
int prepare_convrot_weights(Weights& w);

// Batch-evaluates and validates all scaled FP8 E4M3FN layers in `w` (per-tensor,
// per-row, and 128x128 block-scaled) and normalizes scale tensors to contiguous
// float32. Rejects MXFP8 and unknown FP8 specs fail-closed.
// Returns the number of FP8 layers prepared.
int prepare_fp8_weights(Weights& w);

// Batch-evaluates and validates all MXFP4 (G=32) and NVFP4 (G=16) layers in `w`,
// unswizzling cuBLAS-blocked NVFP4 scales to logical [N, K/16] and caching scale
// and `.comfy_quant` validity without forcing eager evaluation of lazy `.weight` loads.
// Returns the number of FP4 layers prepared.
int prepare_fp4_weights(Weights& w);

// Swaps the low and high nibbles of each byte in a packed NVFP4 weight tensor
// (`((b & 0x0F) << 4) | (b >> 4)`) to convert ComfyUI hi_first packing to MLX lo_first.
Array swap_nvfp4_nibbles(const Array& packed_u8);

// Unswizzles a cuBLAS-blocked NVFP4 scale tensor of shape
// [roundup(out_features, 128), roundup(k_blocks, 4)] back to logical row-major
// [out_features, k_blocks].
Array from_blocked_nvfp4_scale(const Array& blocked_u8, int out_features, int k_blocks);

// Materializes nibble-swapped resident NVFP4 `.weight` tensors in place one layer at a
// time so steady-state projections avoid per-step nibble swaps and extra weight copies.
int finalize_nvfp4_weights(Weights& w);

// Materializes nibble-swapped NVFP4 `.weight` tensors matching `prefix` in place,
// evaluating and overwriting each entry immediately to release the unswapped buffer.
int finalize_nvfp4_weights_for_prefix(Weights& w, const std::string& prefix);

// Infers the float activation dtype from a weight tensor, defaulting to
// bfloat16 when the tensor is stored as int8 or uint8 (FP8 or FP4).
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

// Applies fused sigmoid-gated multiplication (attn * sigmoid(gate_raw), truncated
// to out_dtype) followed by Conference-4 H_256 rotation and per-row symmetric int8
// quantization. Leaves x_orig unpopulated, so callers with LoRA bypasses must use
// the unfused path. Set VESPERFORGE_KREA2_FUSED_SIG_ROT_QUANT=0 to fall back to
// mul_gate_rotate_quantize_h256(attn, mx::sigmoid(gate_raw), out_dtype).
RotatedQuantActivation sig_gate_rotate_quantize_h256(
    const Array& attn, const Array& gate_raw, mx::Dtype out_dtype);
uint64_t sig_gate_rotate_quantize_h256_dispatch_count() noexcept;

// Returns true when the active GPU passed the W8A8 Metal 4 NAX qualification probe.
bool w8a8_nax_available(mx::Device device = mx::Device::gpu);

// Dequantizes selected token rows [L] from an int8_convrot embedding table
// (`prefix + ".weight"`, `prefix + ".weight_scale"`, `prefix + ".comfy_quant"`)
// via row-wise scale and inverse Conference-4 H_256, returning out_dtype [L, D]
// without dequantizing the full vocabulary table.
Array take_dequant_embed_h256(const Weights& w, const std::string& prefix,
                              const Array& token_ids, mx::Dtype out_dtype);

// Dequantizes selected token rows [L] from a plain non-rotated int8_tensorwise
// `embed_tokens` table via `take(weight, ids, 0) * take(scale, ids, 0)`,
// returning out_dtype [L, D] without H_256 rotation.
Array take_dequant_embed_i8(const Weights& w, const std::string& prefix,
                            const Array& token_ids, mx::Dtype out_dtype);

// Dynamically quantizes activation `x` per row to OCP FP8 E4M3FN using
// `absmax / 448.0f` with RNE rounding. Propagates NaN/Inf to x_scale = NaN.
Fp8QuantActivation quantize_fp8_per_row(const Array& x);

// Dynamically quantizes activation `x` per row and per 128-element K block to
// OCP FP8 E4M3FN using `absmax / 448.0f` with RNE rounding and 0 KB TG-SRAM.
Fp8QuantActivation quantize_fp8_block128(const Array& x);

// Decodes an OCP FP8 E4M3FN uint8 array to float32.
Array decode_fp8_e4m3fn_array(const Array& x_u8);

// Decodes a packed OCP FP4 E2M1FN uint8 array [..., K/2] to float32 [..., K].
Array decode_fp4_e2m1fn_array(const Array& x_u8);

// Decodes an OCP E8M0 uint8 exponent array to float32 (0xFF -> NaN).
Array decode_e8m0_array(const Array& e_u8);

// Dynamically quantizes activation `x` per row and per 32-element K block to
// packed OCP FP4 E2M1FN (`uint8 [..., K/2]`) and OCP E8M0 scales (`uint8 [..., K/32]`)
// with 0 KB TG-SRAM. Propagates NaN/Inf to E8M0 scale = 0xFF.
Mxfp4QuantActivation quantize_mxfp4_block32(const Array& x);

// Projects a quantized FP8 activation against an Fp8Scaled, Fp8PerRow, or
// Fp8Block128 layer at `prefix` (plus optional bias and high-precision LoRA
// bypasses), returning `out_dtype`. Uses Apple11 Metal 4.1 NAX tensor_inline
// kernels when available and aligned, and falls back to exact dequantized FP32
// reference on Apple10/non-Apple11 GPUs or when `VESPERFORGE_FP8_REF=1`.
Array linear_fp8(const Fp8QuantActivation& qx, const Weights& w,
                 const std::string& prefix, mx::Dtype out_dtype,
                 std::span<const LoraBypass> loras = {});

// Projects a quantized MXFP4 activation against an Mxfp4 (G=32) layer at `prefix`
// (plus optional bias and high-precision LoRA bypasses), returning `out_dtype`.
// Uses Apple11 Metal 4.1 NAX tensor_inline when available and aligned, and falls
// back to exact decoded FP32 reference otherwise or when `VESPERFORGE_FP4_REF=1`.
Array linear_mxfp4(const Mxfp4QuantActivation& qx, const Weights& w,
                   const std::string& prefix, mx::Dtype out_dtype,
                   std::span<const LoraBypass> loras = {});

// Projects a pre-rotated activation against an int8_convrot layer at `prefix`
// (plus optional bias and unrotated LoRA bypass list), returning `out_dtype`.
// Set `VESPERFORGE_W8A8_REF=1` to force the exact FP32 reference path.
Array linear_w8a8(const RotatedQuantActivation& qx, const Weights& w,
                  const std::string& prefix, mx::Dtype out_dtype,
                  std::span<const LoraBypass> loras = {});

// Dynamic per-layer linear projection: routes int8_convrot layers through
// linear_w8a8, scaled FP8 layers through linear_fp8, and dense BF16/FP32 layers
// through w.linear, applying any optional high-precision LoRA bypass entries.
Array linear_auto(const Array& x, const Weights& w, const std::string& prefix,
                  std::span<const LoraBypass> loras = {});

// Same as linear_auto, reusing a caller-prepared RotatedQuantActivation when
// non-null and the target layer is int8_convrot.
Array linear_auto_shared(const Array& x, const RotatedQuantActivation* shared_qx,
                         const Weights& w, const std::string& prefix,
                         std::span<const LoraBypass> loras = {});

} // namespace vf::image_proj
