//! Mixed-precision quantization calibration, memory budget verification, and blockwise
//! FP8 E4M3 to MLX affine Q2/Q3/Q4/Q8 (group_size = 64) conversion for Bailing V3.

use std::collections::BTreeMap;

use crate::{
    bailing_loader::{BailingConfig, BailingVariant, ExpertProjection},
    quant_config::{Mode, QuantSpec},
};

pub const GIB: u64 = 1 << 30;
pub const SAFE_WIRED_CEILING_256G: u64 = 218 * GIB;
pub const CALIBRATED_FLASH_CEILING: u64 = 214 * GIB;
pub const CALIBRATED_AIR_1M_CEILING: u64 = 165 * GIB;
pub const HOST_CEILING_64G: u64 = 64 * GIB;
pub const RUNTIME_SCRATCH_BYTES: u64 = (5 * GIB) / 2;
pub const DEFAULT_AFFINE_GROUP_SIZE: i32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BailingQuantProfile {
    /// Retain official native FP8 [128, 128] + BF16/F32 + BF16 MLA KV (Ling-3.2-air 256 GiB).
    LosslessMother,
    /// Lock spine + sensitive L=34..41 to native FP8, compress L=2..33 routed experts to Q4_g64.
    Air64Q4,
    /// Lock spine + sensitive L=34..41 to native FP8, compress L=2..33 routed experts to Q2/Q3 mix.
    Air64OQ3,
    /// Lock 2.95% spine to native FP8/BF16, L=64..71 ~3.17 bpw, L=4..63 Q2_g64, Q8_0 MLA KV.
    Flash1MW4,
    /// Lock 2.95% spine to native FP8/BF16, L=64..71 3.50 bpw, L=4..63 ~2.83 bpw, Q8_0 MLA KV.
    Flash200KW4,
}

impl BailingQuantProfile {
    pub fn label(self) -> &'static str {
        match self {
            Self::LosslessMother => "lossless-mother-fp8",
            Self::Air64Q4 => "air-64g-q4",
            Self::Air64OQ3 => "air-64g-oq3",
            Self::Flash1MW4 => "oQ2.7h-spine8",
            Self::Flash200KW4 => "oQ3.08h-spine8",
        }
    }

    pub fn uses_q8_kv(self) -> bool {
        !matches!(self, Self::LosslessMother)
    }

    pub fn default_budget_bytes(self) -> u64 {
        match self {
            Self::LosslessMother => CALIBRATED_AIR_1M_CEILING,
            Self::Air64Q4 => 96 * GIB,
            Self::Air64OQ3 => HOST_CEILING_64G,
            Self::Flash1MW4 | Self::Flash200KW4 => CALIBRATED_FLASH_CEILING,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorPrecision {
    /// Retain original native storage (FP8 [128, 128] with F32 scales, or BF16/F32).
    NativeMother,
    /// MLX affine quantized tensor (group_size = 64, bits in 2/3/4/8).
    Affine(QuantSpec),
}

impl TensorPrecision {
    pub fn effective_bpw(self) -> f64 {
        match self {
            // 8-bit FP8 + F32 scale per 128x128 block = 8 + 32/16384 = 8.001953125 bpw.
            Self::NativeMother => 8.0 + 32.0 / (128.0 * 128.0),
            // Packed integer bits + 2 x BF16 (scale + bias = 32 bits) per group_size.
            Self::Affine(spec) => spec.bits as f64 + 32.0 / spec.group_size as f64,
        }
    }

    pub fn byte_size(self, num_elements: u64) -> u64 {
        match self {
            Self::NativeMother => {
                // Approximate block scale overhead conservatively for arbitrary element counts.
                num_elements.saturating_add(num_elements.div_ceil(512))
            }
            Self::Affine(spec) => {
                let packed = (num_elements.saturating_mul(spec.bits as u64)).div_ceil(8);
                let groups = num_elements.div_ceil(spec.group_size as u64);
                let meta = groups.saturating_mul(4);
                packed.saturating_add(meta)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerExpertPlan {
    pub gate: TensorPrecision,
    pub up: TensorPrecision,
    pub down: TensorPrecision,
}

impl LayerExpertPlan {
    pub fn uniform(precision: TensorPrecision) -> Self {
        Self {
            gate: precision,
            up: precision,
            down: precision,
        }
    }

    pub fn avg_bpw(self) -> f64 {
        (self.gate.effective_bpw() + self.up.effective_bpw() + self.down.effective_bpw()) / 3.0
    }

    pub fn precision_for(self, proj: ExpertProjection) -> TensorPrecision {
        match proj {
            ExpertProjection::Gate => self.gate,
            ExpertProjection::Up => self.up,
            ExpertProjection::Down => self.down,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BailingQuantPlan {
    pub profile: BailingQuantProfile,
    pub variant: BailingVariant,
    pub spine_locked_native: bool,
    pub q8_kv_cache: bool,
    pub layer_routed_plans: BTreeMap<usize, LayerExpertPlan>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BailingBudgetReport {
    pub spine_bytes: u64,
    pub routed_bytes: u64,
    pub weight_bytes: u64,
    pub mla_kv_bytes: u64,
    pub kda_state_bytes: u64,
    pub runtime_scratch_bytes: u64,
    pub total_resident_bytes: u64,
    pub budget_limit_bytes: u64,
    pub avg_routed_bpw: f64,
    pub sensitive_routed_bpw: f64,
    pub base_routed_bpw: f64,
}

impl BailingQuantPlan {
    pub fn build(config: &BailingConfig, profile: BailingQuantProfile) -> Result<Self, String> {
        match (config.variant, profile) {
            (BailingVariant::Flash, BailingQuantProfile::LosslessMother) => {
                return Err("Ling-3.2-flash native FP8 exceeds 256 GiB host capacity".into());
            }
            (
                BailingVariant::Flash,
                BailingQuantProfile::Air64Q4 | BailingQuantProfile::Air64OQ3,
            ) => {
                return Err("Air64 profiles apply only to Ling-3.2-air".into());
            }
            (
                BailingVariant::Air,
                BailingQuantProfile::Flash1MW4 | BailingQuantProfile::Flash200KW4,
            ) => {
                return Err("Flash profiles apply only to Ling-3.2-flash".into());
            }
            _ => {}
        }

        let q2 = TensorPrecision::Affine(QuantSpec::affine(DEFAULT_AFFINE_GROUP_SIZE, 2));
        let q3 = TensorPrecision::Affine(QuantSpec::affine(DEFAULT_AFFINE_GROUP_SIZE, 3));
        let q4 = TensorPrecision::Affine(QuantSpec::affine(DEFAULT_AFFINE_GROUP_SIZE, 4));
        let native = TensorPrecision::NativeMother;

        if let TensorPrecision::Affine(spec) = q2 {
            spec.validate()?;
        }
        if let TensorPrecision::Affine(spec) = q3 {
            spec.validate()?;
        }
        if let TensorPrecision::Affine(spec) = q4 {
            spec.validate()?;
        }

        let mut layer_routed_plans = BTreeMap::new();
        for layer in 0..config.total_layers() {
            if !config.is_moe_layer(layer) {
                continue;
            }
            let plan = match (config.variant, profile) {
                (BailingVariant::Air, BailingQuantProfile::LosslessMother) => {
                    LayerExpertPlan::uniform(native)
                }
                (BailingVariant::Air, BailingQuantProfile::Air64Q4) => {
                    if layer >= 34 && layer < config.num_hidden_layers {
                        LayerExpertPlan::uniform(native)
                    } else {
                        LayerExpertPlan::uniform(q4)
                    }
                }
                (BailingVariant::Air, BailingQuantProfile::Air64OQ3) => {
                    if layer >= 34 && layer < config.num_hidden_layers {
                        LayerExpertPlan::uniform(native)
                    } else if layer < 34 {
                        LayerExpertPlan {
                            gate: q2,
                            up: q2,
                            down: q3,
                        }
                    } else {
                        LayerExpertPlan::uniform(q2)
                    }
                }
                (BailingVariant::Flash, BailingQuantProfile::Flash1MW4) => {
                    if (64..72).contains(&layer) {
                        LayerExpertPlan {
                            gate: q3,
                            up: q2,
                            down: q3,
                        }
                    } else {
                        LayerExpertPlan::uniform(q2)
                    }
                }
                (BailingVariant::Flash, BailingQuantProfile::Flash200KW4) => {
                    if (64..72).contains(&layer) {
                        LayerExpertPlan::uniform(q3)
                    } else if layer < 64 {
                        LayerExpertPlan {
                            gate: q2,
                            up: q2,
                            down: q3,
                        }
                    } else {
                        LayerExpertPlan::uniform(q2)
                    }
                }
                _ => unreachable!(),
            };
            layer_routed_plans.insert(layer, plan);
        }

        Ok(Self {
            profile,
            variant: config.variant,
            spine_locked_native: true,
            q8_kv_cache: profile.uses_q8_kv(),
            layer_routed_plans,
        })
    }

    pub fn routed_precision(&self, layer: usize, proj: ExpertProjection) -> Option<TensorPrecision> {
        self.layer_routed_plans
            .get(&layer)
            .map(|p| p.precision_for(proj))
    }
}

fn fp8_matrix_bytes(rows: usize, cols: usize, block: [usize; 2]) -> u64 {
    let weights = (rows as u64).saturating_mul(cols as u64);
    let scales = (rows.div_ceil(block[0]) as u64)
        .saturating_mul(cols.div_ceil(block[1]) as u64)
        .saturating_mul(4);
    weights.saturating_add(scales)
}

/// Deterministic spine bytes locked at native FP8/BF16/F32 precision (KDA, MLA, W_UK/W_UV,
/// dense MLP, shared experts, embeddings, lm_head, norms, routers, and MTP eh_proj).
pub fn spine_native_bytes(config: &BailingConfig, include_mtp: bool) -> u64 {
    let d = config.hidden_size as u64;
    let h = config.num_attention_heads as u64;
    let hd = config.head_dim as u64;
    let p_kda = (h * hd) as usize;
    let b = config.fp8_block_size;

    let n_kda = config.kda_layer_count() as u64;
    let n_mla_trunk = config.mla_layer_count(false) as u64;
    let n_mla_total = config.mla_layer_count(include_mtp) as u64;
    let n_mla_mtp = n_mla_total.saturating_sub(n_mla_trunk);
    let n_dense = config.first_k_dense_replace as u64;
    let n_total_layers = if include_mtp {
        config.total_layers() as u64
    } else {
        config.num_hidden_layers as u64
    };
    let n_moe = n_total_layers.saturating_sub(n_dense);

    let embed_lm_norm = (2 * (config.vocab_size as u64) * d + d) * 2;
    let layer_norms = n_total_layers * 2 * d * 2;

    let kda_f8 = 5 * fp8_matrix_bytes(p_kda, config.hidden_size, b)
        + fp8_matrix_bytes(config.hidden_size, p_kda, b);
    let kda_bf16 = (h * d + 3 * (p_kda as u64) * (config.short_conv_kernel_size as u64) + hd) * 2;
    let kda_f32 = (h + p_kda as u64) * 4;
    let kda_total = n_kda * (kda_f8 + kda_bf16 + kda_f32);

    let qk_dim = config.num_attention_heads * (config.qk_nope_head_dim + config.qk_rope_head_dim);
    let kv_a_dim = config.kv_lora_rank + config.qk_rope_head_dim;
    let kv_b_dim = config.num_attention_heads * (config.qk_nope_head_dim + config.v_head_dim);
    let q_bytes = match config.q_lora_rank {
        Some(rank) => {
            fp8_matrix_bytes(rank, config.hidden_size, b)
                + fp8_matrix_bytes(qk_dim, rank, b)
                + (rank as u64) * 2
        }
        None => fp8_matrix_bytes(qk_dim, config.hidden_size, b),
    };
    let mla_common = q_bytes
        + fp8_matrix_bytes(kv_a_dim, config.hidden_size, b)
        + fp8_matrix_bytes(kv_b_dim, config.kv_lora_rank, b)
        + fp8_matrix_bytes(
            config.hidden_size,
            config.num_attention_heads * config.v_head_dim,
            b,
        )
        + (config.kv_lora_rank as u64) * 2;
    let mla_g_bf16 = h * d * 2;
    let mla_g_fp8 = fp8_matrix_bytes(config.num_attention_heads, config.hidden_size, b);
    let mla_total = n_mla_trunk * (mla_common + mla_g_bf16) + n_mla_mtp * (mla_common + mla_g_fp8);

    let dense_one = 2 * fp8_matrix_bytes(config.intermediate_size, config.hidden_size, b)
        + fp8_matrix_bytes(config.hidden_size, config.intermediate_size, b);
    let dense_total = n_dense * dense_one;

    let shared_one = (config.num_shared_experts as u64)
        * (2 * fp8_matrix_bytes(config.moe_shared_expert_intermediate_size, config.hidden_size, b)
            + fp8_matrix_bytes(config.hidden_size, config.moe_shared_expert_intermediate_size, b));
    let router_one = (config.num_experts as u64) * d * 2 + (config.num_experts as u64) * 4;
    let moe_spine_total = n_moe * (shared_one + router_one);

    let mtp_layers = if include_mtp {
        config.num_nextn_predict_layers as u64
    } else {
        0
    };
    let mtp_fusion = mtp_layers * (3 * d + d * 2 * d) * 2;

    embed_lm_norm + layer_norms + kda_total + mla_total + dense_total + moe_spine_total + mtp_fusion
}

fn routed_layer_bytes(
    config: &BailingConfig,
    precision: LayerExpertPlan,
) -> u64 {
    let e = config.num_experts as u64;
    let d = config.hidden_size;
    let m = config.moe_intermediate_size;
    let b = config.fp8_block_size;
    let calc = |tp: TensorPrecision, rows: usize, cols: usize| match tp {
        TensorPrecision::NativeMother => e * fp8_matrix_bytes(rows, cols, b),
        TensorPrecision::Affine(spec) => e * TensorPrecision::Affine(spec).byte_size((rows as u64) * (cols as u64)),
    };
    calc(precision.gate, m, d) + calc(precision.up, m, d) + calc(precision.down, d, m)
}

/// Compute exact memory budget and fail closed if `total_resident_bytes > budget_limit_bytes`.
pub fn estimate_budget(
    config: &BailingConfig,
    plan: &BailingQuantPlan,
    context_tokens: usize,
    concurrency: usize,
    include_mtp: bool,
    budget_limit_bytes: u64,
) -> Result<BailingBudgetReport, String> {
    if context_tokens == 0 || concurrency == 0 {
        return Err("context_tokens and concurrency must be positive".into());
    }
    if !plan.spine_locked_native {
        return Err("Bailing calibration requires locking the non-routed spine".into());
    }
    let spine_bytes = spine_native_bytes(config, include_mtp);
    let mut routed_bytes = 0u64;
    let mut base_bpw_sum = 0.0f64;
    let mut base_count = 0usize;
    let mut sens_bpw_sum = 0.0f64;
    let mut sens_count = 0usize;
    let mut all_bpw_sum = 0.0f64;
    let mut all_count = 0usize;

    let sens_range = match config.variant {
        BailingVariant::Air => 34..config.num_hidden_layers,
        BailingVariant::Flash => 64..config.num_hidden_layers,
    };
    let limit = if include_mtp {
        config.total_layers()
    } else {
        config.num_hidden_layers
    };

    for layer in 0..limit {
        if !config.is_moe_layer(layer) {
            continue;
        }
        let lp = plan
            .layer_routed_plans
            .get(&layer)
            .copied()
            .ok_or_else(|| format!("missing quantization plan for MoE layer {layer}"))?;
        routed_bytes = routed_bytes.saturating_add(routed_layer_bytes(config, lp));
        let bpw = lp.avg_bpw();
        all_bpw_sum += bpw;
        all_count += 1;
        if sens_range.contains(&layer) {
            sens_bpw_sum += bpw;
            sens_count += 1;
        } else if layer < config.num_hidden_layers {
            base_bpw_sum += bpw;
            base_count += 1;
        }
    }

    let kv_per_tok = if plan.q8_kv_cache {
        config.mla_kv_q8_bytes_per_token(include_mtp)
    } else {
        config.mla_kv_bf16_bytes_per_token(include_mtp)
    };
    let mla_kv_bytes = (concurrency as u64)
        .saturating_mul(context_tokens as u64)
        .saturating_mul(kv_per_tok);
    let kda_state_bytes = (concurrency as u64).saturating_mul(config.kda_state_bytes_per_seq());
    let weight_bytes = spine_bytes.saturating_add(routed_bytes);
    let total_resident_bytes = weight_bytes
        .saturating_add(mla_kv_bytes)
        .saturating_add(kda_state_bytes)
        .saturating_add(RUNTIME_SCRATCH_BYTES);

    let report = BailingBudgetReport {
        spine_bytes,
        routed_bytes,
        weight_bytes,
        mla_kv_bytes,
        kda_state_bytes,
        runtime_scratch_bytes: RUNTIME_SCRATCH_BYTES,
        total_resident_bytes,
        budget_limit_bytes,
        avg_routed_bpw: if all_count > 0 { all_bpw_sum / all_count as f64 } else { 0.0 },
        sensitive_routed_bpw: if sens_count > 0 { sens_bpw_sum / sens_count as f64 } else { 0.0 },
        base_routed_bpw: if base_count > 0 { base_bpw_sum / base_count as f64 } else { 0.0 },
    };

    if total_resident_bytes > budget_limit_bytes {
        return Err(format!(
            "{} ({}) exceeds budget: {:.2} GiB > {:.2} GiB",
            config.variant.as_str(),
            plan.profile.label(),
            total_resident_bytes as f64 / GIB as f64,
            budget_limit_bytes as f64 / GIB as f64
        ));
    }
    Ok(report)
}

/// Decode one OCP/Hugging Face `F8_E4M3` byte (`S=1, E=4, M=3, bias=7`).
/// Returns `None` on E4M3 NaN (`0x7F` or `0xFF`).
pub fn decode_fp8_e4m3(byte: u8) -> Option<f32> {
    let exp = (byte >> 3) & 0x0f;
    let mant = byte & 0x07;
    if exp == 0x0f && mant == 0x07 {
        return None;
    }
    let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    if exp == 0 {
        if mant == 0 {
            return Some(if (byte & 0x80) != 0 { -0.0 } else { 0.0 });
        }
        return Some(sign * (mant as f32 / 8.0) * 2.0f32.powi(-6));
    }
    let val = sign * (1.0 + mant as f32 / 8.0) * 2.0f32.powi(exp as i32 - 7);
    Some(val)
}

/// Dequantize block-scaled `[rows, cols]` `F8_E4M3` weights with `[ceil(rows/bn), ceil(cols/bk)]`
/// `F32` `weight_scale_inv`. Fails closed on mismatched scale shape, NaN codes, or zero/non-finite
/// scales.
pub fn dequantize_fp8_block(
    weight_fp8: &[u8],
    scale_inv: &[f32],
    rows: usize,
    cols: usize,
    block_size: [usize; 2],
) -> Result<Vec<f32>, String> {
    let [bn, bk] = block_size;
    if rows == 0 || cols == 0 || bn == 0 || bk == 0 {
        return Err("FP8 dequantization dimensions and block size must be positive".into());
    }
    let expected_weights = rows
        .checked_mul(cols)
        .ok_or("FP8 weight dimensions overflow")?;
    if weight_fp8.len() != expected_weights {
        return Err(format!(
            "FP8 weight byte count mismatch: expected {expected_weights}, got {}",
            weight_fp8.len()
        ));
    }
    let srows = rows.div_ceil(bn);
    let scols = cols.div_ceil(bk);
    let expected_scales = srows
        .checked_mul(scols)
        .ok_or("FP8 scale dimensions overflow")?;
    if scale_inv.len() != expected_scales {
        return Err(format!(
            "FP8 scale shape mismatch: expected [{srows}, {scols}] ({expected_scales}), got {}",
            scale_inv.len()
        ));
    }
    for (idx, &s) in scale_inv.iter().enumerate() {
        if !s.is_finite() || s <= 0.0 {
            return Err(format!(
                "invalid zero or non-finite FP8 block scale at index {idx}: {s}"
            ));
        }
    }

    let mut out = vec![0.0f32; expected_weights];
    for r in 0..rows {
        let br = r / bn;
        let row_off = r * cols;
        for c in 0..cols {
            let code = weight_fp8[row_off + c];
            let decoded = decode_fp8_e4m3(code)
                .ok_or_else(|| format!("non-finite F8_E4M3 code 0x{code:02x} at ({r}, {c})"))?;
            let scale = scale_inv[br * scols + (c / bk)];
            out[row_off + c] = decoded * scale;
        }
    }
    Ok(out)
}

#[inline]
fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    if val.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let round_bias = 0x7fffu32 + ((bits >> 16) & 1);
    ((bits.wrapping_add(round_bias)) >> 16) as u16
}

#[inline]
fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[derive(Clone, Debug, PartialEq)]
pub struct AffineQuantizedMatrix {
    pub rows: usize,
    pub cols: usize,
    pub spec: QuantSpec,
    pub packed_u32: Vec<u32>,
    pub scales_bf16: Vec<u16>,
    pub biases_bf16: Vec<u16>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantErrorStats {
    pub max_abs_err: f32,
    pub rmse: f64,
    pub rel_l2: f64,
    pub sqnr_db: f64,
}

/// Quantize a row-major `[rows, cols]` f32 tensor into MLX affine Q2/Q3/Q4/Q8 (`group_size=64`).
pub fn quantize_affine_g64(
    values: &[f32],
    rows: usize,
    cols: usize,
    bits: i32,
) -> Result<AffineQuantizedMatrix, String> {
    if !matches!(bits, 2 | 3 | 4 | 8) {
        return Err(format!("unsupported affine bit width {bits}; expected 2, 3, 4 or 8"));
    }
    let spec = QuantSpec {
        group_size: DEFAULT_AFFINE_GROUP_SIZE,
        bits,
        mode: Mode::Affine,
    };
    spec.validate()?;
    let g = spec.group_size as usize;
    if rows == 0 || cols == 0 || !cols.is_multiple_of(g) {
        return Err(format!(
            "affine group_size={g} requires non-zero cols divisible by {g}, got [{rows}, {cols}]"
        ));
    }
    if values.len() != rows * cols {
        return Err(format!(
            "affine input length {} does not match [{rows}, {cols}]",
            values.len()
        ));
    }
    if let Some((idx, &v)) = values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(format!("non-finite value at index {idx}: {v}"));
    }

    let groups_per_row = cols / g;
    let words_per_group = (g * bits as usize).div_ceil(32);
    let mut packed_u32 = vec![0u32; rows * groups_per_row * words_per_group];
    let mut scales_bf16 = Vec::with_capacity(rows * groups_per_row);
    let mut biases_bf16 = Vec::with_capacity(rows * groups_per_row);
    let q_max = ((1u32 << bits as u32) - 1) as f32;

    for r in 0..rows {
        for grp in 0..groups_per_row {
            let start = r * cols + grp * g;
            let slice = &values[start..start + g];
            let mut w_min = f32::INFINITY;
            let mut w_max = f32::NEG_INFINITY;
            for &v in slice {
                w_min = w_min.min(v);
                w_max = w_max.max(v);
            }
            let bias_bits = f32_to_bf16_bits(w_min);
            let bias_q = bf16_bits_to_f32(bias_bits);
            let span = (w_max - bias_q).max(0.0);
            let raw_scale = if span == 0.0 { 1.0 } else { span / q_max };
            let scale_bits = f32_to_bf16_bits(raw_scale);
            let scale_q = bf16_bits_to_f32(scale_bits);
            let inv_scale = if scale_q > 0.0 && scale_q.is_finite() {
                1.0 / scale_q
            } else {
                1.0
            };

            scales_bf16.push(scale_bits);
            biases_bf16.push(bias_bits);

            let out_base = (r * groups_per_row + grp) * words_per_group;
            let b_u = bits as usize;
            for (i, &v) in slice.iter().enumerate() {
                let q = ((v - bias_q) * inv_scale).round().clamp(0.0, q_max) as u32;
                let bit_pos = i * b_u;
                let w_idx = bit_pos / 32;
                let bit_off = bit_pos % 32;
                packed_u32[out_base + w_idx] |= q << bit_off;
                if bit_off + b_u > 32 {
                    let spill = 32 - bit_off;
                    packed_u32[out_base + w_idx + 1] |= q >> spill;
                }
            }
        }
    }

    Ok(AffineQuantizedMatrix {
        rows,
        cols,
        spec,
        packed_u32,
        scales_bf16,
        biases_bf16,
    })
}

pub fn quantize_fp8_to_affine_g64(
    weight_fp8: &[u8],
    scale_inv: &[f32],
    rows: usize,
    cols: usize,
    block_size: [usize; 2],
    bits: i32,
) -> Result<AffineQuantizedMatrix, String> {
    let f32_vals = dequantize_fp8_block(weight_fp8, scale_inv, rows, cols, block_size)?;
    quantize_affine_g64(&f32_vals, rows, cols, bits)
}

pub fn dequantize_affine_g64(mat: &AffineQuantizedMatrix) -> Result<Vec<f32>, String> {
    mat.spec.validate()?;
    let g = mat.spec.group_size as usize;
    let bits = mat.spec.bits as usize;
    if mat.rows == 0 || mat.cols == 0 || !mat.cols.is_multiple_of(g) {
        return Err("invalid affine matrix dimensions".into());
    }
    let groups_per_row = mat.cols / g;
    let words_per_group = (g * bits).div_ceil(32);
    if mat.scales_bf16.len() != mat.rows * groups_per_row
        || mat.biases_bf16.len() != mat.rows * groups_per_row
        || mat.packed_u32.len() != mat.rows * groups_per_row * words_per_group
    {
        return Err("affine buffer length mismatch".into());
    }
    let mask = (1u32 << bits) - 1;
    let mut out = vec![0.0f32; mat.rows * mat.cols];
    for r in 0..mat.rows {
        for grp in 0..groups_per_row {
            let g_idx = r * groups_per_row + grp;
            let scale = bf16_bits_to_f32(mat.scales_bf16[g_idx]);
            let bias = bf16_bits_to_f32(mat.biases_bf16[g_idx]);
            let in_base = g_idx * words_per_group;
            let out_base = r * mat.cols + grp * g;
            for i in 0..g {
                let bit_pos = i * bits;
                let w_idx = bit_pos / 32;
                let bit_off = bit_pos % 32;
                let mut q = mat.packed_u32[in_base + w_idx] >> bit_off;
                if bit_off + bits > 32 {
                    let spill = 32 - bit_off;
                    q |= mat.packed_u32[in_base + w_idx + 1] << spill;
                }
                q &= mask;
                out[out_base + i] = (q as f32) * scale + bias;
            }
        }
    }
    Ok(out)
}

pub fn quantization_error(reference: &[f32], quantized: &[f32]) -> Result<QuantErrorStats, String> {
    if reference.len() != quantized.len() || reference.is_empty() {
        return Err("reference and quantized slices must be non-empty and equal length".into());
    }
    let mut max_abs_err = 0.0f32;
    let mut err_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&r, &q) in reference.iter().zip(quantized) {
        if !r.is_finite() || !q.is_finite() {
            return Err("non-finite value in quantization error calculation".into());
        }
        let d = (r - q) as f64;
        max_abs_err = max_abs_err.max((r - q).abs());
        err_sq += d * d;
        ref_sq += (r as f64) * (r as f64);
    }
    let rmse = (err_sq / reference.len() as f64).sqrt();
    let rel_l2 = if ref_sq > 0.0 {
        (err_sq / ref_sq).sqrt()
    } else {
        0.0
    };
    let sqnr_db = if err_sq > 0.0 && ref_sq > 0.0 {
        10.0 * (ref_sq / err_sq).log10()
    } else {
        f64::INFINITY
    };
    Ok(QuantErrorStats {
        max_abs_err,
        rmse,
        rel_l2,
        sqnr_db,
    })
}
