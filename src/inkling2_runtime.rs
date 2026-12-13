use super::*;
use crate::inkling2_loader::{Inkling2Config, Inkling2Manifest, Inkling2Tensor};

const NVFP4_LAYERS: usize = 20;

#[repr(C)]
struct NativeConfig {
    vocab_size: i32,
    unpadded_vocab_size: i32,
    hidden_size: i32,
    num_hidden_layers: i32,
    max_position_embeddings: i32,
    num_attention_heads: i32,
    num_key_value_heads: i32,
    head_dim: i32,
    sliding_window_size: i32,
    swa_ring_slack: i32,
    sconv_kernel_size: i32,
    d_rel: i32,
    rel_extent: i32,
    log_scaling_n_floor: i32,
    n_layers_per_attn_res_block: i32,
    core_start: i32,
    core_end: i32,
    num_passes: i32,
    gate_rank: i32,
    n_routed_experts: i32,
    num_experts_per_tok: i32,
    intermediate_size: i32,
    nvfp4_layer_count: i32,
    kv_page_rows: i32,
    has_mtp: i32,
    mtp_num_layers: i32,
    mtp_intermediate_size: i32,
    mtp_block_size: i32,
    mtp_markov_rank: i32,
    mtp_target_layer_ids: [i32; 4],
    rms_norm_eps: f32,
    final_logit_softcapping: f32,
    qk_l2_clip_threshold: f32,
    rel_l2_clip_threshold: f32,
    log_scaling_alpha: f32,
    route_scale: f32,
    mlp_gate_softcap: f32,
    mlp_up_softcap: f32,
    mtp_rope_theta: f32,
}

impl NativeConfig {
    fn new(config: &Inkling2Config, mtp: bool) -> Result<Self, TextError> {
        let text = &config.text_config;
        let topology = &text.loop_config;
        let draft = config.mtp_config.as_ref().filter(|_| mtp);
        let integer = |value: usize| {
            i32::try_from(value)
                .map_err(|_| TextError::other("Inkling 2 dimension exceeds native range".into()))
        };
        let float = |value: f64| {
            let narrowed = value as f32;
            if narrowed.is_finite() && narrowed > 0.0 {
                Ok(narrowed)
            } else {
                Err(TextError::other(
                    "Inkling 2 coefficient exceeds native range".into(),
                ))
            }
        };
        Ok(Self {
            vocab_size: integer(text.vocab_size)?,
            unpadded_vocab_size: integer(text.unpadded_vocab_size)?,
            hidden_size: integer(text.hidden_size)?,
            num_hidden_layers: integer(text.num_hidden_layers)?,
            max_position_embeddings: integer(text.model_max_length)?,
            num_attention_heads: integer(text.num_attention_heads)?,
            num_key_value_heads: integer(text.num_key_value_heads)?,
            head_dim: integer(text.head_dim)?,
            sliding_window_size: integer(text.sliding_window_size)?,
            swa_ring_slack: 16,
            sconv_kernel_size: integer(text.sconv_kernel_size)?,
            d_rel: integer(text.d_rel)?,
            rel_extent: integer(text.rel_extent)?,
            log_scaling_n_floor: integer(text.log_scaling_n_floor)?,
            n_layers_per_attn_res_block: integer(text.n_layers_per_attn_res_block)?,
            core_start: integer(topology.core_start)?,
            core_end: integer(topology.core_end)?,
            num_passes: integer(topology.num_passes)?,
            gate_rank: integer(topology.gate_rank)?,
            n_routed_experts: integer(text.n_routed_experts)?,
            num_experts_per_tok: integer(text.num_experts_per_tok)?,
            intermediate_size: integer(text.intermediate_size)?,
            nvfp4_layer_count: NVFP4_LAYERS as i32,
            kv_page_rows: 4096,
            has_mtp: i32::from(mtp),
            mtp_num_layers: draft.map_or(0, |draft| draft.num_hidden_layers as i32),
            mtp_intermediate_size: draft.map_or(0, |draft| draft.intermediate_size as i32),
            mtp_block_size: draft.map_or(0, |draft| draft.block_size as i32),
            mtp_markov_rank: draft.map_or(0, |draft| draft.markov_rank as i32),
            mtp_target_layer_ids: draft.map_or([0; 4], |draft| {
                std::array::from_fn(|i| draft.target_layer_ids[i] as i32)
            }),
            rms_norm_eps: float(text.rms_norm_eps)?,
            final_logit_softcapping: float(text.final_logit_softcapping)?,
            qk_l2_clip_threshold: float(text.qk_l2_clip_threshold)?,
            rel_l2_clip_threshold: float(text.rel_l2_clip_threshold)?,
            log_scaling_alpha: float(text.log_scaling_alpha)?,
            route_scale: float(text.route_scale)?,
            mlp_gate_softcap: float(text.mlp_gate_softcap)?,
            mlp_up_softcap: float(text.mlp_up_softcap)?,
            mtp_rope_theta: draft
                .map(|draft| float(draft.rope_theta))
                .transpose()?
                .unwrap_or(0.0),
        })
    }
}

#[repr(C)]
struct TensorView<'a> {
    data: *const u8,
    bytes: usize,
    dims: *const i32,
    rank: usize,
    dtype: u32,
    borrowed: std::marker::PhantomData<(&'a [u8], &'a [i32])>,
}

struct Weight<'a> {
    data: &'a [u8],
    shape: Vec<i32>,
    dtype: u32,
}

impl<'a> Weight<'a> {
    fn new(tensor: &Inkling2Tensor, data: &'a [u8]) -> Result<Self, String> {
        let dtype = match tensor.dtype.as_str() {
            "BF16" => 0,
            "F32" => 1,
            "U8" | "F8_E4M3" => 2,
            dtype => return Err(format!("unsupported Inkling 2 tensor dtype {dtype}")),
        };
        let shape = tensor
            .shape
            .iter()
            .map(|&dim| i32::try_from(dim))
            .collect::<Result<_, _>>()
            .map_err(|_| format!("invalid shape for {}", tensor.name))?;
        Ok(Self { data, shape, dtype })
    }

    fn view(&self) -> TensorView<'_> {
        TensorView {
            data: self.data.as_ptr(),
            bytes: self.data.len(),
            dims: self.shape.as_ptr(),
            rank: self.shape.len(),
            dtype: self.dtype,
            borrowed: std::marker::PhantomData,
        }
    }
}

async fn load_weights(
    native: *mut c_void,
    manifest: &Inkling2Manifest,
    mtp: bool,
) -> Result<(), String> {
    let cfg = &manifest.config.text_config;
    let mapped = manifest.map_tensors(mtp)?;
    mapped
        .stream_steps(|tensor, data, draft| {
            if tensor.name.contains(".mlp.experts.") {
                return Ok(());
            }
            let name =
                std::ffi::CString::new(tensor.name.as_str()).map_err(|err| err.to_string())?;
            let mut weight = Weight::new(tensor, data)?;
            if tensor.name == "model.llm.unembed.weight" {
                weight.data = &data[..cfg.unpadded_vocab_size * cfg.hidden_size * 2];
                weight.shape[0] = cfg.unpadded_vocab_size as i32;
            }
            let load = if draft {
                vf_inkling2_text_load_mtp_tensor
            } else {
                vf_inkling2_text_load_tensor
            };
            native_call(|err, cap| unsafe { load(native, name.as_ptr(), &weight.view(), err, cap) })
                .map_err(|err| format!("{}: {err}", tensor.name))?;
            record_loaded_bytes(weight.data.len() as u64);
            Ok(())
        })
        .await?;
    for layer in 0..cfg.num_hidden_layers {
        for (projection, suffix) in ["w13", "w2"].into_iter().enumerate() {
            let prefix = format!("model.llm.layers.{layer}.mlp.experts.{suffix}_weight");
            let get = |name: &str| {
                let (tensor, data) = mapped.get(name, false)?;
                Weight::new(tensor, data)
            };
            let weight = get(&prefix)?;
            let scale = get(&format!("{prefix}_scale"))?;
            let (layer_i, projection) = (layer as i32, projection as i32);
            if layer < NVFP4_LAYERS {
                let amax = get(&format!("{prefix}_amax"))?;
                let (_, bytes) = mapped.get(&format!("{prefix}_outer_scale_denominator"), false)?;
                let denominator = f32::from_le_bytes(
                    bytes
                        .try_into()
                        .map_err(|_| "invalid NVFP4 denominator size")?,
                );
                if !denominator.is_finite() || denominator <= 0.0 {
                    return Err(format!("invalid NVFP4 denominator for {prefix}"));
                }
                native_call(|err, cap| unsafe {
                    vf_inkling2_text_load_expert_nvfp4(
                        native,
                        layer_i,
                        projection,
                        &weight.view(),
                        &scale.view(),
                        &amax.view(),
                        denominator,
                        err,
                        cap,
                    )
                })
            } else {
                native_call(|err, cap| unsafe {
                    vf_inkling2_text_load_expert_mxfp8(
                        native,
                        layer_i,
                        projection,
                        &weight.view(),
                        &scale.view(),
                        err,
                        cap,
                    )
                })
            }
            .map_err(|err| format!("{prefix}: {err}"))?;
            record_loaded_bytes((weight.data.len() + scale.data.len()) as u64);
            yield_load_step().await;
        }
    }
    mapped.verify()?;
    native_call(|err, cap| unsafe { vf_inkling2_finish(native, err, cap) })
        .map_err(|err| err.to_string())
}

impl TextModel {
    /// Load Inkling 2 with an optional draft head and the caller's starting context reservation.
    pub fn load_inkling2_for_context(
        path: &Path,
        streams: usize,
        mtp: bool,
        requested: usize,
        wired_limit: Option<u64>,
    ) -> Result<Self, TextError> {
        Self::load_inkling2_for_context_admitted(path, streams, mtp, requested, wired_limit, true)
    }

    /// Load Inkling 2, optionally skipping direct wired-limit writes when an arbiter manages
    /// the Metal wired limit.
    pub fn load_inkling2_for_context_admitted(
        path: &Path,
        streams: usize,
        mtp: bool,
        requested: usize,
        wired_limit: Option<u64>,
        apply_wired: bool,
    ) -> Result<Self, TextError> {
        finish_steps(Self::inkling2_weight_steps(
            path,
            streams,
            mtp,
            requested,
            wired_limit,
            apply_wired,
        ))
    }

    /// Begin loading an Inkling 2 checkpoint after server admission.
    pub fn load_inkling2_admitted_steps(
        path: &Path,
        streams: usize,
        mtp: bool,
        wired_limit: Option<u64>,
    ) -> TextModelLoader<'_> {
        TextModelLoader::new(Self::inkling2_weight_steps(
            path,
            streams,
            mtp,
            0,
            wired_limit,
            false,
        ))
    }

    pub(super) async fn inkling2_weight_steps(
        path: &Path,
        streams: usize,
        mtp: bool,
        requested: usize,
        wired_limit: Option<u64>,
        apply_wired: bool,
    ) -> Result<Self, TextError> {
        let manifest = Inkling2Manifest::inspect(path).map_err(|err| file_error(path, err))?;
        let mtp_enabled = mtp && crate::load_policy::inkling2_mtp_enabled();
        let budget = if apply_wired {
            crate::load_policy::configure_inkling2_wired(
                &manifest,
                streams,
                mtp_enabled,
                requested,
                wired_limit,
            )?
        } else {
            let limits = crate::bench_memory::wired_limits().ok_or_else(|| {
                TextError::other("Inkling 2 checkpoint exceeds available unified memory".into())
            })?;
            crate::load_policy::plan_inkling2_wired(
                &manifest,
                limits,
                streams,
                mtp_enabled,
                requested,
                wired_limit,
            )?
            .1
        };
        let cfg = &manifest.config.text_config;
        let mtp_cfg = manifest.config.mtp_config.as_ref();
        let native_config = NativeConfig::new(&manifest.config, budget.with_mtp)?;
        let source = Arc::new(PinnedSource::open(path).map_err(|err| file_error(path, err))?);
        let mut native = std::ptr::null_mut();
        native_call(|err, cap| unsafe {
            vf_inkling2_model_new(&native_config, &mut native, err, cap)
        })?;
        let effective_weight_fingerprint = {
            let mut hasher = crate::moss_lora::Sha256::new();
            hasher.update(b"inkling2-effective-v1");
            hasher.update(&[u8::from(budget.with_mtp)]);
            for v in [
                cfg.vocab_size,
                cfg.unpadded_vocab_size,
                cfg.hidden_size,
                cfg.num_hidden_layers,
                cfg.loop_config.core_start,
                cfg.loop_config.core_end,
                cfg.loop_config.num_passes,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.sliding_window_size,
                cfg.sconv_kernel_size,
                cfg.model_max_length,
                mtp_cfg.map_or(0, |m| m.num_hidden_layers),
                mtp_cfg.map_or(0, |m| m.block_size),
            ] {
                hasher.update(&(v as u64).to_le_bytes());
            }
            hasher.finalize()
        };
        let mut model = Self {
            native: NonNull::new(native).expect("successful native Inkling 2 model creation"),
            routing: KernelRouting::from_env(),
            vocab_size: cfg.unpadded_vocab_size,
            max_context: cfg.model_max_length,
            spatial_merge_size: 2,
            kind: ModelKind::Inkling2,
            ple_tables: None,
            ple_table_meta: None,
            glm_embedding: None,
            deepseek_engram: None,
            stream_mode: StreamMode::Always,
            low_watermark_bytes: 0,
            has_standby_tables: false,
            resident_tables_evicted: Arc::new(AtomicBool::new(true)),
            loaded_weight_bytes: 0,
            streamed_table_bytes: 0,
            evicted_table_bytes: AtomicU64::new(0),
            last_memory_probe_ns: AtomicU64::new(0),
            last_kv_probe_bucket: AtomicU64::new(0),
            glm_prefill_width: None,
            air_fp8_bf16: false,
            streams,
            mtp: budget.with_mtp,
            policy_cap_bytes: None,
            source_weight_fingerprint: None,
            source: Some(source),
            effective_weight_fingerprint,
        };
        load_weights(native, &manifest, budget.with_mtp)
            .await
            .map_err(|err| file_error(path, err))?;
        model.loaded_weight_bytes = unsafe { vf_text_model_weight_bytes(native) };
        Ok(model)
    }
}

pub(super) struct PrefillRemainingGuard;

impl PrefillRemainingGuard {
    pub(super) fn new(remaining: &[i32]) -> Self {
        // SAFETY: `remaining` is valid for the duration of the FFI copy into thread-local storage.
        unsafe { vf_inkling2_set_prefill_remaining(remaining.as_ptr(), remaining.len()) };
        Self
    }

    pub(super) fn single(remaining: i32) -> Self {
        Self::new(&[remaining])
    }
}

impl Drop for PrefillRemainingGuard {
    fn drop(&mut self) {
        // SAFETY: clearing the thread-local hint with null and zero length is always safe.
        unsafe { vf_inkling2_set_prefill_remaining(std::ptr::null(), 0) };
    }
}

unsafe extern "C" {
    fn vf_inkling2_set_prefill_remaining(remaining: *const i32, count: usize);
    fn vf_inkling2_model_new(
        config: *const NativeConfig,
        out: *mut *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_inkling2_text_load_tensor(
        model: *mut c_void,
        name: *const c_char,
        tensor: *const TensorView<'_>,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_inkling2_text_load_mtp_tensor(
        model: *mut c_void,
        name: *const c_char,
        tensor: *const TensorView<'_>,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_inkling2_text_load_expert_nvfp4(
        model: *mut c_void,
        layer: i32,
        projection: i32,
        weight: *const TensorView<'_>,
        scale: *const TensorView<'_>,
        amax: *const TensorView<'_>,
        denominator: f32,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_inkling2_text_load_expert_mxfp8(
        model: *mut c_void,
        layer: i32,
        projection: i32,
        weight: *const TensorView<'_>,
        scale: *const TensorView<'_>,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_inkling2_finish(model: *mut c_void, error: *mut c_char, capacity: usize) -> i32;
    pub(super) fn vf_inkling2_dspark_ready(session: *const c_void) -> bool;
    pub(super) fn vf_inkling2_dspark_step(
        session: *mut c_void,
        token: u32,
        max_emit: i32,
        plan: u32,
        out: *mut u32,
        count: *mut usize,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    pub(super) fn vf_inkling2_dspark_batch_step(
        lanes: *const crate::text::NativeDeepSeekCopyBatchLane,
        count: usize,
        plan: u32,
        out: *mut crate::text::DeepSeekCopyBatchStep,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    pub(super) fn vf_inkling2_dspark_stats(session: *const c_void, out: *mut u64);
    pub(super) fn vf_text_session_cache_bytes(session: *const c_void) -> u64;
}
