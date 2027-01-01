use super::*;
use std::{
    collections::BTreeSet,
    mem::MaybeUninit,
    os::fd::AsRawFd,
};
use crate::nemochonk_loader::{
    self, FoldedBlock, NemoChonkManifest, QscaleStorage, RoutedExpertStorage, RouterBiasSpace,
};
use crate::quant_config::OqhConfig;

#[repr(C)]
struct TensorView<'a> {
    data: *const u8,
    bytes: usize,
    dims: *const i32,
    rank: usize,
    dtype: u32,
    borrowed: std::marker::PhantomData<(&'a [u8], &'a [i32])>,
}

#[repr(C)]
struct FoldedBlockSpec {
    kind: i32,
    primary_sublayer: i32,
    secondary_sublayer: i32,
}

#[repr(C)]
struct NativeConfig {
    vocab_size: i32,
    dim: i32,
    n_layers: i32,
    num_blocks: i32,
    max_position_embeddings: i32,
    norm_eps: f32,
    wide_n_streams: i32,
    wide_max_forget: f32,
    clamp_scale: f32,
    shortcut_moe_pos1: i32,
    unemb_logits_in_fp32: i32,

    dense_hidden_dim: i32,

    gdp_n_qk_heads: i32,
    gdp_n_v_heads: i32,
    gdp_qk_head_dim: i32,
    gdp_v_head_dim: i32,
    gdp_num_householder: i32,
    gdp_conv_kernel_size: i32,
    gdp_l2_eps: f32,
    gdp_beta_scale: f32,
    gdp_decay_lower_bound: f32,
    gdp_has_decay_lower_bound: i32,

    dsa_n_heads: i32,
    dsa_head_dim: i32,
    dsa_idx_n_heads: i32,
    dsa_idx_head_dim: i32,
    dsa_idx_topk: i32,
    dsa_layernorm_eps: f32,
    dsa_softmax_scale: f32,

    moe_num_experts: i32,
    moe_top_k: i32,
    moe_n_groups: i32,
    moe_topk_groups: i32,
    moe_route_scale: f32,
    moe_norm_topk_prob: i32,
    moe_router_bias_space: i32,
    moe_unbiased_renorm: i32,
    moe_latent_dim: i32,
    moe_latent_rms_norm: i32,
    moe_expert_hidden_dim: i32,
    moe_num_shared_experts: i32,
    moe_shared_hidden_dim: i32,

    default_affine_bits: i32,
    default_affine_group_size: i32,
    oqh_rot_block_in: i32,

    blocks: *const FoldedBlockSpec,
}

fn build_block_specs(blocks: &[FoldedBlock]) -> Result<Vec<FoldedBlockSpec>, TextError> {
    let to_i32 = |v: usize| {
        i32::try_from(v).map_err(|_| TextError::other("NemoChonk sublayer index overflow".into()))
    };
    blocks
        .iter()
        .map(|&block| {
            let (kind, primary, secondary) = match block {
                FoldedBlock::GdpDense {
                    gdp_sublayer,
                    ffn_sublayer,
                } => (0, to_i32(gdp_sublayer)?, to_i32(ffn_sublayer)?),
                FoldedBlock::GdpOnly { gdp_sublayer } => (1, to_i32(gdp_sublayer)?, -1),
                FoldedBlock::DsaMoe {
                    sublayer,
                    empty_e_sublayer,
                } => (2, to_i32(sublayer)?, to_i32(empty_e_sublayer)?),
                FoldedBlock::GdpMoe {
                    sublayer,
                    empty_e_sublayer,
                } => (3, to_i32(sublayer)?, to_i32(empty_e_sublayer)?),
            };
            Ok(FoldedBlockSpec {
                kind,
                primary_sublayer: primary,
                secondary_sublayer: secondary,
            })
        })
        .collect()
}

fn build_native_config(
    manifest: &NemoChonkManifest,
    blocks: &[FoldedBlockSpec],
) -> Result<NativeConfig, TextError> {
    let p = &manifest.params;
    let dim = |v: usize| {
        i32::try_from(v).map_err(|_| TextError::other("NemoChonk geometry exceeds native range".into()))
    };
    let (default_bits, default_gs) = manifest
        .companion_quantization
        .as_ref()
        .and_then(|q| q.defaults)
        .map_or((3, 128), |spec| (spec.bits, spec.group_size));
    let rot_block = match &manifest.companion_oqh {
        Some(OqhConfig::V1 { tensors }) => tensors.values().next().map_or(256, |t| t.block),
        _ => 256,
    };
    let dsa_head_dim = 256usize;
    let dsa_n_heads = manifest.dsa_n_heads();
    let shared_hidden_dim = manifest.shared_hidden_dim();
    let unbiased_renorm = matches!(p.moe.renorm_strategy.as_str(), "before_bias" | "unbiased")
        || (p.moe.renorm_strategy.eq_ignore_ascii_case("NORMALIZED_SIGMOID")
            && p.moe.router_bias_space == RouterBiasSpace::Logit);

    Ok(NativeConfig {
        vocab_size: dim(p.vocab_size)?,
        dim: dim(p.dim)?,
        n_layers: dim(p.n_layers)?,
        num_blocks: dim(blocks.len())?,
        max_position_embeddings: dim(p.max_position_embeddings)?,
        norm_eps: p.norm_eps,
        wide_n_streams: dim(p.residual.wide_residual.num_residuals)?,
        wide_max_forget: p.residual.wide_residual.retention.max_forget,
        clamp_scale: p.squared_relu_tanh_clamp_scale,
        shortcut_moe_pos1: i32::from(p.moe.shortcut_moe_pos1),
        unemb_logits_in_fp32: i32::from(p.unemb_logits_in_fp32),

        dense_hidden_dim: dim(p.hidden_dim)?,

        gdp_n_qk_heads: dim(p.gdp.n_qk_heads)?,
        gdp_n_v_heads: dim(p.gdp.n_v_heads)?,
        gdp_qk_head_dim: dim(p.gdp.qk_head_dim)?,
        gdp_v_head_dim: dim(p.gdp.v_head_dim)?,
        gdp_num_householder: dim(p.gdp.num_householder)?,
        gdp_conv_kernel_size: dim(p.gdp.conv_kernel_size)?,
        gdp_l2_eps: 1e-6,
        gdp_beta_scale: 1.0,
        gdp_decay_lower_bound: p.gdp.decay.lower_bound.unwrap_or(0.0),
        gdp_has_decay_lower_bound: i32::from(p.gdp.decay.lower_bound.is_some()),

        dsa_n_heads: dim(dsa_n_heads)?,
        dsa_head_dim: dim(dsa_head_dim)?,
        dsa_idx_n_heads: dim(p.dsa.n_heads)?,
        dsa_idx_head_dim: dim(p.dsa.head_dim)?,
        dsa_idx_topk: dim(p.dsa.topk)?,
        dsa_layernorm_eps: p.dsa.norm_eps,
        dsa_softmax_scale: 1.0 / (dsa_head_dim as f32).sqrt(),

        moe_num_experts: dim(p.moe.num_experts)?,
        moe_top_k: dim(p.moe.num_experts_per_tok)?,
        moe_n_groups: dim(p.moe.num_expert_groups)?,
        moe_topk_groups: dim(p.moe.num_expert_groups_per_tok)?,
        moe_route_scale: p.moe.routed_scale,
        moe_norm_topk_prob: 1,
        moe_router_bias_space: match p.moe.router_bias_space {
            RouterBiasSpace::Score => 0,
            RouterBiasSpace::Logit => 1,
        },
        moe_unbiased_renorm: i32::from(unbiased_renorm),
        moe_latent_dim: dim(p.moe.expert_latent_dim)?,
        moe_latent_rms_norm: i32::from(p.moe.expert_latent_rms_norm),
        moe_expert_hidden_dim: dim(p.moe.expert_hidden_dim)?,
        moe_num_shared_experts: dim(p.moe.num_shared_experts)?,
        moe_shared_hidden_dim: dim(shared_hidden_dim)?,

        default_affine_bits: default_bits,
        default_affine_group_size: default_gs,
        oqh_rot_block_in: rot_block,

        blocks: blocks.as_ptr(),
    })
}

async fn load_weights(
    native: *mut c_void,
    manifest: &NemoChonkManifest,
    stream_embedding: bool,
) -> Result<(), String> {
    let mut scratch = crate::aligned_io::AlignedScratch::new();
    let mut data = Vec::new();
    let mut aux_a = Vec::new();
    let mut aux_b = Vec::new();

    // Keys handled via dedicated loaders (qscale companions, 2D affine companions, MXFP4 expert banks).
    let mut deferred_keys: BTreeSet<&str> = BTreeSet::new();
    for binding in &manifest.key_plan.qscale_bindings {
        deferred_keys.insert(binding.qscale_key.as_str());
    }
    for key in manifest.tensors().keys() {
        if manifest.affine_2d(key).is_some()
            && let Some(prefix) = key.strip_suffix(".weight")
        {
            if let Some((k, _)) = manifest.tensors().get_key_value(&format!("{prefix}.scales")) {
                deferred_keys.insert(k.as_str());
            }
            if let Some((k, _)) = manifest.tensors().get_key_value(&format!("{prefix}.biases")) {
                deferred_keys.insert(k.as_str());
            }
        }
    }
    for bank in &manifest.key_plan.expert_banks {
        if bank.storage == RoutedExpertStorage::NativeMxfp4 {
            for k in &bank.w1_keys {
                deferred_keys.insert(k.as_str());
            }
            for k in &bank.w2_keys {
                deferred_keys.insert(k.as_str());
            }
        }
    }

    let mut ordered: Vec<_> = manifest
        .tensors()
        .iter()
        .filter(|(name, _)| {
            !nemochonk_loader::is_skipped_non_trunk_key(name)
                && !deferred_keys.contains(name.as_str())
                && !(stream_embedding && name.as_str() == "tok_embeddings.weight")
        })
        .collect();
    ordered.sort_by_key(|(_, tensor)| (tensor.shard, tensor.range.start));

    let mut last_shard = None;
    for (name, tensor) in ordered {
        if last_shard
            .replace(tensor.shard)
            .is_some_and(|prev| prev != tensor.shard)
        {
            yield_load_step().await;
        }

        // 1. 2-pass FD-streamed packed output.weight.
        if name == "output.weight" && tensor.dtype == nemochonk_loader::SafetensorDType::Bf16 {
            let mut packed = false;
            manifest.with_tensor_file(name, |file, offset| {
                native_call(|err, cap| unsafe {
                    vf_nemochonk_load_packed_lm_head(
                        native,
                        file.as_raw_fd(),
                        offset,
                        &mut packed,
                        err,
                        cap,
                    )
                })
                .map_err(|err| format!("{name}: {err}"))
            })?;
            if packed {
                record_loaded_bytes(tensor.bytes as u64);
                continue;
            }
        }

        // 2. Dual-path MXFP8 (.qscale_weight) projections.
        if let Some(plan) = manifest.qscale_plan(name) {
            let w_key_c = CString::new(name.as_str()).map_err(|err| err.to_string())?;
            match plan.storage {
                QscaleStorage::PrepackedMxfp8 => {
                    let qs_tensor = &manifest.tensors()[&plan.qscale_key];
                    data.resize(tensor.bytes, 0);
                    manifest.read_tensor_into_with_scratch(name, &mut data, &mut scratch)?;
                    aux_a.resize(qs_tensor.bytes, 0);
                    manifest.read_tensor_into_with_scratch(&plan.qscale_key, &mut aux_a, &mut scratch)?;
                    let w_dims = [plan.rows as i32, (plan.cols / 4) as i32];
                    let s_dims = [plan.rows as i32, (plan.cols / 32) as i32];
                    let w_view = TensorView {
                        data: data.as_ptr(),
                        bytes: data.len(),
                        dims: w_dims.as_ptr(),
                        rank: 2,
                        dtype: 2, // U32
                        borrowed: std::marker::PhantomData,
                    };
                    let s_view = TensorView {
                        data: aux_a.as_ptr(),
                        bytes: aux_a.len(),
                        dims: s_dims.as_ptr(),
                        rank: 2,
                        dtype: 3, // U8
                        borrowed: std::marker::PhantomData,
                    };
                    native_call(|err, cap| unsafe {
                        vf_nemochonk_load_mxfp8_linear(
                            native,
                            w_key_c.as_ptr(),
                            &w_view,
                            &s_view,
                            err,
                            cap,
                        )
                    })
                    .map_err(|err| format!("{name}: {err}"))?;
                    record_loaded_bytes((data.len() + aux_a.len()) as u64);
                }
                QscaleStorage::PrescaledBf16 { qscale_is_bf16 } => {
                    let qs_tensor = &manifest.tensors()[&plan.qscale_key];
                    data.resize(tensor.bytes, 0);
                    manifest.read_tensor_into_with_scratch(name, &mut data, &mut scratch)?;
                    aux_a.resize(qs_tensor.bytes, 0);
                    manifest.read_tensor_into_with_scratch(&plan.qscale_key, &mut aux_a, &mut scratch)?;

                    let weight_u16: Vec<u16> = data
                        .chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    let qscale_f32: Vec<f32> = if qscale_is_bf16 {
                        aux_a
                            .chunks_exact(2)
                            .map(|c| nemochonk_loader::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                            .collect()
                    } else {
                        aux_a
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect()
                    };
                    let (packed_u8, scales_u8) = nemochonk_loader::pack_block_fp8_to_mxfp8(
                        &weight_u16,
                        &qscale_f32,
                        plan.rows,
                        plan.cols,
                    )
                    .map_err(|err| format!("{name}: {err}"))?;

                    let w_dims = [plan.rows as i32, (plan.cols / 4) as i32];
                    let s_dims = [plan.rows as i32, (plan.cols / 32) as i32];
                    let w_view = TensorView {
                        data: packed_u8.as_ptr(),
                        bytes: packed_u8.len(),
                        dims: w_dims.as_ptr(),
                        rank: 2,
                        dtype: 2, // U32
                        borrowed: std::marker::PhantomData,
                    };
                    let s_view = TensorView {
                        data: scales_u8.as_ptr(),
                        bytes: scales_u8.len(),
                        dims: s_dims.as_ptr(),
                        rank: 2,
                        dtype: 3, // U8
                        borrowed: std::marker::PhantomData,
                    };
                    native_call(|err, cap| unsafe {
                        vf_nemochonk_load_mxfp8_linear(
                            native,
                            w_key_c.as_ptr(),
                            &w_view,
                            &s_view,
                            err,
                            cap,
                        )
                    })
                    .map_err(|err| format!("{name}: {err}"))?;
                    record_loaded_bytes((packed_u8.len() + scales_u8.len()) as u64);
                }
            }
            continue;
        }

        // 3. Optional 2D affine trunk linear overrides.
        if let Some((bits, group_size)) = manifest.affine_2d(name) {
            let prefix = name.strip_suffix(".weight").expect("affine weight suffix");
            let sc_key = format!("{prefix}.scales");
            let bi_key = format!("{prefix}.biases");
            let sc_t = &manifest.tensors()[&sc_key];
            let bi_t = &manifest.tensors()[&bi_key];
            data.resize(tensor.bytes, 0);
            manifest.read_tensor_into_with_scratch(name, &mut data, &mut scratch)?;
            aux_a.resize(sc_t.bytes, 0);
            manifest.read_tensor_into_with_scratch(&sc_key, &mut aux_a, &mut scratch)?;
            aux_b.resize(bi_t.bytes, 0);
            manifest.read_tensor_into_with_scratch(&bi_key, &mut aux_b, &mut scratch)?;

            let w_dims: Vec<i32> = tensor.shape.iter().map(|&d| d as i32).collect();
            let s_dims: Vec<i32> = sc_t.shape.iter().map(|&d| d as i32).collect();
            let b_dims: Vec<i32> = bi_t.shape.iter().map(|&d| d as i32).collect();
            let w_dtype = tensor
                .dtype
                .native_code()
                .ok_or_else(|| format!("{name}: unsupported affine weight dtype"))?;
            let s_dtype = sc_t
                .dtype
                .native_code()
                .ok_or_else(|| format!("{sc_key}: unsupported affine scale dtype"))?;
            let b_dtype = bi_t
                .dtype
                .native_code()
                .ok_or_else(|| format!("{bi_key}: unsupported affine bias dtype"))?;
            let w_view = TensorView {
                data: data.as_ptr(),
                bytes: data.len(),
                dims: w_dims.as_ptr(),
                rank: w_dims.len(),
                dtype: w_dtype,
                borrowed: std::marker::PhantomData,
            };
            let s_view = TensorView {
                data: aux_a.as_ptr(),
                bytes: aux_a.len(),
                dims: s_dims.as_ptr(),
                rank: s_dims.len(),
                dtype: s_dtype,
                borrowed: std::marker::PhantomData,
            };
            let b_view = TensorView {
                data: aux_b.as_ptr(),
                bytes: aux_b.len(),
                dims: b_dims.as_ptr(),
                rank: b_dims.len(),
                dtype: b_dtype,
                borrowed: std::marker::PhantomData,
            };
            let w_key_c = CString::new(name.as_str()).map_err(|err| err.to_string())?;
            native_call(|err, cap| unsafe {
                vf_nemochonk_load_affine_linear(
                    native,
                    w_key_c.as_ptr(),
                    &w_view,
                    &s_view,
                    &b_view,
                    bits,
                    group_size,
                    err,
                    cap,
                )
            })
            .map_err(|err| format!("{name}: {err}"))?;
            record_loaded_bytes((data.len() + aux_a.len() + aux_b.len()) as u64);
            continue;
        }

        // 4. Generic trunk tensor (norms, logits, conv1d, GDP/DSA BF16, oQ3e/oQ3h stacked banks).
        let dtype = tensor
            .dtype
            .native_code()
            .ok_or_else(|| format!("{name}: unsupported tensor dtype {:?}", tensor.dtype))?;
        data.resize(tensor.bytes, 0);
        manifest.read_tensor_into_with_scratch(name, &mut data, &mut scratch)?;
        let dims: Vec<i32> = tensor.shape.iter().map(|&d| d as i32).collect();
        let view = TensorView {
            data: data.as_ptr(),
            bytes: data.len(),
            dims: dims.as_ptr(),
            rank: dims.len(),
            dtype,
            borrowed: std::marker::PhantomData,
        };
        let key_c = CString::new(name.as_str()).map_err(|err| err.to_string())?;
        native_call(|err, cap| unsafe { vf_nemochonk_load_tensor(native, key_c.as_ptr(), &view, err, cap) })
            .map_err(|err| format!("{name}: {err}"))?;
        record_loaded_bytes(data.len() as u64);
    }

    drop(data);
    drop(aux_a);
    drop(aux_b);
    yield_load_step().await;

    // 5. Stream per-expert MXFP4 slices directly into model-owned contiguous 3D banks.
    let num_experts = manifest.params.moe.num_experts;
    for bank in &manifest.key_plan.expert_banks {
        if bank.storage != RoutedExpertStorage::NativeMxfp4 {
            continue;
        }
        let layer = bank.layer;
        for matrix_idx in 0..2 {
            let proj = if matrix_idx == 0 { "w1" } else { "w2" };
            let mut words_ptr = std::ptr::null_mut();
            let mut scales_ptr = std::ptr::null_mut();
            let mut word_count = 0usize;
            let mut scale_bytes = 0usize;
            native_call(|err, cap| unsafe {
                vf_nemochonk_alloc_mxfp4_expert_bank(
                    native,
                    layer as i32,
                    matrix_idx,
                    &mut words_ptr,
                    &mut scales_ptr,
                    &mut word_count,
                    &mut scale_bytes,
                    err,
                    cap,
                )
            })
            .map_err(|err| format!("layers.{layer}.experts.{proj}: {err}"))?;

            let total_w_bytes = word_count
                .checked_mul(4)
                .ok_or_else(|| "MXFP4 expert bank byte size overflow".to_owned())?;
            let w_per_expert = total_w_bytes / num_experts;
            let s_per_expert = scale_bytes / num_experts;

            // Sort per-expert reads by (shard, offset) for sequential disk streaming.
            let mut parts: Vec<(usize, usize, u64, String, String)> = Vec::with_capacity(num_experts);
            for e in 0..num_experts {
                let wk = format!("layers.{layer}.experts.{e}.{proj}.weight");
                let sk = format!("layers.{layer}.experts.{e}.{proj}.weight_scale");
                let wt = manifest
                    .tensors()
                    .get(&wk)
                    .ok_or_else(|| format!("missing MXFP4 weight {wk}"))?;
                parts.push((e, wt.shard, wt.range.start, wk, sk));
            }
            parts.sort_unstable_by_key(|(_, shard, off, _, _)| (*shard, *off));

            let mut bank_shard = None;
            for (e, shard, _, wk, sk) in parts {
                if bank_shard.replace(shard).is_some_and(|prev| prev != shard) {
                    yield_load_step().await;
                }
                // SAFETY: The native model owns two disjoint buffers of exact sizes `total_w_bytes`
                // and `scale_bytes`, and each expert `e` writes to its non-overlapping slot.
                let w_dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        words_ptr.cast::<MaybeUninit<u8>>().add(e * w_per_expert),
                        w_per_expert,
                    )
                };
                let s_dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        scales_ptr.cast::<MaybeUninit<u8>>().add(e * s_per_expert),
                        s_per_expert,
                    )
                };
                manifest.read_tensor_uninit_with_scratch(&wk, w_dst, &mut scratch)?;
                manifest.read_tensor_uninit_with_scratch(&sk, s_dst, &mut scratch)?;
            }
            record_loaded_bytes((total_w_bytes + scale_bytes) as u64);
            yield_load_step().await;
        }
    }

    native_call(|err, cap| unsafe { vf_nemochonk_finish(native, err, cap) })
        .map_err(|err| err.to_string())
}

impl TextModel {
    /// Load a NemoChonk checkpoint with wired admission for `streams` lanes and `requested` context.
    pub fn load_nemochonk_for_context(
        path: &Path,
        streams: usize,
        requested: usize,
        wired_limit: Option<u64>,
    ) -> Result<Self, TextError> {
        Self::load_nemochonk_for_context_admitted(path, streams, requested, wired_limit, true, false)
    }

    /// Load a NemoChonk checkpoint with optional wired lease and forced embedding streaming.
    pub fn load_nemochonk_for_context_admitted(
        path: &Path,
        streams: usize,
        requested: usize,
        wired_limit: Option<u64>,
        apply_wired: bool,
        force_stream_tables: bool,
    ) -> Result<Self, TextError> {
        finish_steps(Self::nemochonk_weight_steps(
            path,
            streams,
            requested,
            wired_limit,
            apply_wired,
            force_stream_tables,
        ))
    }

    /// Begin cooperative loading of a NemoChonk checkpoint after server admission.
    pub fn load_nemochonk_admitted_steps(
        path: &Path,
        streams: usize,
        wired_limit: Option<u64>,
        force_stream_tables: bool,
    ) -> TextModelLoader<'_> {
        TextModelLoader::new(Self::nemochonk_weight_steps(
            path,
            streams,
            0,
            wired_limit,
            false,
            force_stream_tables,
        ))
    }

    pub(super) async fn nemochonk_weight_steps(
        path: &Path,
        streams: usize,
        requested: usize,
        wired_limit: Option<u64>,
        apply_wired: bool,
        force_stream_tables: bool,
    ) -> Result<Self, TextError> {
        let manifest = NemoChonkManifest::inspect(path).map_err(|err| file_error(path, err))?;
        let params = &manifest.params;
        if requested > params.max_position_embeddings {
            return Err(TextError::context_limit(
                "requested context exceeds the NemoChonk checkpoint window".into(),
            ));
        }
        let limits = crate::bench_memory::wired_limits().ok_or_else(|| {
            TextError::wired_admission("Metal memory limits unavailable for NemoChonk".into())
        })?;
        let (wired, stream) = load_policy::plan_nemochonk_embedding(
            &manifest,
            requested,
            streams.max(1),
            limits,
            wired_limit,
            force_stream_tables,
        )?;
        let lease = if apply_wired {
            Some(load_policy::wired_lease(wired, "NemoChonk")?)
        } else {
            None
        };

        let block_specs = build_block_specs(&manifest.key_plan.blocks)?;
        let mut native = std::ptr::null_mut();
        {
            let cfg = build_native_config(&manifest, &block_specs)?;
            native_call(|err, cap| unsafe { vf_nemochonk_model_new(&cfg, &mut native, err, cap) })?;
        }

        let mut effective = crate::moss_lora::Sha256::new();
        effective.update(b"vesperforge/nemochonk/effective-weights/v1");
        effective.update(&(params.vocab_size as u64).to_le_bytes());
        effective.update(&(params.dim as u64).to_le_bytes());
        effective.update(&(params.n_layers as u64).to_le_bytes());
        effective.update(params.hybrid_layer_pattern.as_bytes());
        if let Some(oqh) = &manifest.companion_oqh {
            effective.update(format!("{oqh:?}").as_bytes());
        } else if let Some(q) = &manifest.companion_quantization {
            effective.update(format!("{q:?}").as_bytes());
        }

        let mut model = Self {
            native: NonNull::new(native).expect("successful native NemoChonk model creation"),
            routing: KernelRouting::from_env(),
            vocab_size: params.vocab_size,
            max_context: params.max_position_embeddings,
            spatial_merge_size: 2,
            kind: ModelKind::NemoChonk,
            ple_tables: None,
            ple_table_meta: None,
            glm_embedding: None,
            text_embedding: None,
            deepseek_engram: None,
            stream_mode: StreamMode::from_env(),
            low_watermark_bytes: engram_stream::low_watermark_bytes(recommended_working_set()),
            #[cfg(test)]
            ignore_live_host_pressure: false,
            has_standby_tables: false,
            resident_tables_evicted: Arc::new(AtomicBool::new(true)),
            loaded_weight_bytes: 0,
            streamed_table_bytes: 0,
            evicted_table_bytes: AtomicU64::new(0),
            last_memory_probe_ns: AtomicU64::new(0),
            last_kv_probe_bucket: AtomicU64::new(0),
            glm_prefill_width: None,
            streams: streams.max(1),
            mtp: false,
            source_weight_fingerprint: None,
            _allocator_lease: lease,
            source: None,
            effective_weight_fingerprint: effective.finalize(),
            has_bos_sink_guard: false,
            defers_prefill: false,
            policy_cap_bytes: None,
        };
        model.source = Some(Arc::new(
            manifest.pin_source(path).map_err(|err| file_error(path, err))?,
        ));
        if model.stream_mode != StreamMode::Never {
            let table = manifest
                .open_embedding(load_policy::embed_cache_limit_bytes())
                .map_err(|err| file_error(path, err))?;
            model.install_text_embedding("tok_embeddings", table, stream)?;
        }
        load_weights(native, &manifest, stream)
            .await
            .map_err(|err| file_error(path, err))?;
        model.loaded_weight_bytes =
            unsafe { vf_text_model_weight_bytes(native) } + model.streamed_table_bytes;
        Ok(model)
    }
}

unsafe extern "C" {
    fn vf_nemochonk_model_new(
        config: *const NativeConfig,
        out: *mut *mut c_void,
        error: *mut c_char,
        cap: usize,
    ) -> i32;
    fn vf_nemochonk_load_packed_lm_head(
        model: *mut c_void,
        fd: i32,
        offset: u64,
        packed: *mut bool,
        error: *mut c_char,
        cap: usize,
    ) -> i32;
    fn vf_nemochonk_load_tensor(
        model: *mut c_void,
        name: *const c_char,
        view: *const TensorView<'_>,
        error: *mut c_char,
        cap: usize,
    ) -> i32;
    fn vf_nemochonk_load_mxfp8_linear(
        model: *mut c_void,
        weight_name: *const c_char,
        packed_u32: *const TensorView<'_>,
        scales_u8: *const TensorView<'_>,
        error: *mut c_char,
        cap: usize,
    ) -> i32;
    fn vf_nemochonk_load_affine_linear(
        model: *mut c_void,
        weight_name: *const c_char,
        packed_u32: *const TensorView<'_>,
        scales_bf16: *const TensorView<'_>,
        biases_bf16: *const TensorView<'_>,
        bits: i32,
        group_size: i32,
        error: *mut c_char,
        cap: usize,
    ) -> i32;
    fn vf_nemochonk_alloc_mxfp4_expert_bank(
        model: *mut c_void,
        sublayer: i32,
        matrix_idx: i32,
        out_words: *mut *mut u32,
        out_scales: *mut *mut u8,
        word_count: *mut usize,
        scale_bytes: *mut usize,
        error: *mut c_char,
        cap: usize,
    ) -> i32;
    fn vf_nemochonk_finish(model: *mut c_void, error: *mut c_char, cap: usize) -> i32;
}
