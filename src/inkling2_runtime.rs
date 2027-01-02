use super::*;
use crate::aligned_io::AlignedScratch;
use crate::inkling2_loader::{Inkling2Config, Inkling2Manifest, Inkling2Mapped, Inkling2Tensor};

const NVFP4_LAYERS: usize = 20;
const UNEMBED: &str = "model.llm.unembed.weight";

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

fn load_unembed(
    native: *mut c_void,
    mapped: &Inkling2Mapped<'_>,
    padded: usize,
    vocab: usize,
    hidden: usize,
) -> Result<(), String> {
    mapped.with_tensor_fd(UNEMBED, false, |tensor, fd| {
        if tensor.dtype != "BF16"
            || tensor.shape != [padded, hidden]
            || vocab > padded
            || tensor.range.len() != padded * hidden * 2
        {
            return Err(format!("invalid Inkling 2 {UNEMBED}"));
        }
        native_call(|err, cap| unsafe {
            vf_inkling2_load_unembed_from_fd(native, fd, tensor.range.start as u64, err, cap)
        })
        .map_err(|err| format!("{UNEMBED}: {err}"))
    })?;
    record_loaded_bytes((vocab * hidden * 2) as u64);
    Ok(())
}

async fn load_weights(
    native: *mut c_void,
    manifest: &Inkling2Manifest,
    mtp: bool,
    stream_embedding: bool,
) -> Result<(), String> {
    let cfg = &manifest.config.text_config;
    let mapped = manifest.map_tensors(mtp)?;
    mapped
        .stream_steps_filtered(
            |tensor, _| {
                tensor.name != UNEMBED
                    && !tensor.name.contains(".mlp.experts.")
                    && !(stream_embedding && tensor.name == "model.llm.embed.weight")
            },
            |tensor, data, draft| {
                let name =
                    std::ffi::CString::new(tensor.name.as_str()).map_err(|err| err.to_string())?;
                let weight = Weight::new(tensor, data)?;
                let load = if draft {
                    vf_inkling2_text_load_mtp_tensor
                } else {
                    vf_inkling2_text_load_tensor
                };
                native_call(|err, cap| unsafe {
                    load(native, name.as_ptr(), &weight.view(), err, cap)
                })
                .map_err(|err| format!("{}: {err}", tensor.name))?;
                record_loaded_bytes(weight.data.len() as u64);
                Ok(())
            },
        )
        .await?;
    let mut scratch = AlignedScratch::new();
    let (mut w_buf, mut s_buf, mut a_buf, mut d_buf) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for layer in 0..cfg.num_hidden_layers {
        for (projection, suffix) in ["w13", "w2"].into_iter().enumerate() {
            let prefix = format!("model.llm.layers.{layer}.mlp.experts.{suffix}_weight");
            let w_tensor = mapped.read_into(&prefix, false, &mut scratch, &mut w_buf)?;
            let weight = Weight::new(w_tensor, &w_buf)?;
            let s_tensor =
                mapped.read_into(&format!("{prefix}_scale"), false, &mut scratch, &mut s_buf)?;
            let scale = Weight::new(s_tensor, &s_buf)?;
            let (layer_i, projection) = (layer as i32, projection as i32);
            if layer < NVFP4_LAYERS {
                let a_tensor =
                    mapped.read_into(&format!("{prefix}_amax"), false, &mut scratch, &mut a_buf)?;
                let amax = Weight::new(a_tensor, &a_buf)?;
                mapped.read_into(
                    &format!("{prefix}_outer_scale_denominator"),
                    false,
                    &mut scratch,
                    &mut d_buf,
                )?;
                let denominator = f32::from_le_bytes(
                    d_buf
                        .as_slice()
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
    drop((scratch, w_buf, s_buf, a_buf, d_buf));
    load_unembed(
        native,
        &mapped,
        cfg.vocab_size,
        cfg.unpadded_vocab_size,
        cfg.hidden_size,
    )?;
    yield_load_step().await;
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
        Self::load_inkling2_for_context_with_draft(path, streams, mtp, requested, wired_limit, 0)
    }

    /// Load Inkling 2 reserving additional wired memory for an external DFlash2 draft model.
    pub fn load_inkling2_for_context_with_draft(
        path: &Path,
        streams: usize,
        mtp: bool,
        requested: usize,
        wired_limit: Option<u64>,
        external_draft_bytes: u64,
    ) -> Result<Self, TextError> {
        finish_steps(Self::inkling2_weight_steps(
            path,
            streams,
            mtp,
            requested,
            wired_limit,
            true,
            external_draft_bytes,
            false,
            None,
        ))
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
            0,
            false,
            None,
        ))
    }

    /// Begin loading an Inkling 2 checkpoint after server admission.
    pub fn load_inkling2_admitted_steps(
        path: &Path,
        streams: usize,
        mtp: bool,
        wired_limit: Option<u64>,
        force_stream_tables: bool,
        cache_limit_bytes: u64,
    ) -> TextModelLoader<'_> {
        TextModelLoader::new(Self::inkling2_weight_steps(
            path,
            streams,
            mtp,
            0,
            wired_limit,
            false,
            0,
            force_stream_tables,
            Some(cache_limit_bytes),
        ))
    }

    pub(super) async fn inkling2_weight_steps(
        path: &Path,
        streams: usize,
        mtp: bool,
        requested: usize,
        wired_limit: Option<u64>,
        apply_wired: bool,
        external_draft_bytes: u64,
        force_stream_tables: bool,
        cache_limit_bytes: Option<u64>,
    ) -> Result<Self, TextError> {
        let manifest = Inkling2Manifest::inspect(path).map_err(|err| file_error(path, err))?;
        let mtp_enabled = mtp && crate::load_policy::inkling2_mtp_enabled();
        let (budget, allocator_lease) = if apply_wired {
            let (budget, lease) = crate::load_policy::configure_inkling2_wired_for_load(
                &manifest,
                external_draft_bytes,
                streams,
                mtp_enabled,
                requested,
                wired_limit,
                force_stream_tables,
                cache_limit_bytes,
            )?;
            (budget, Some(lease))
        } else {
            let limits = crate::bench_memory::wired_limits().ok_or_else(|| {
                TextError::other("Inkling 2 checkpoint exceeds available unified memory".into())
            })?;
            let (_, budget) = crate::load_policy::plan_inkling2_wired_with_extras(
                &manifest,
                0,
                external_draft_bytes,
                0,
                limits,
                streams,
                mtp_enabled,
                requested,
                wired_limit,
                cache_limit_bytes.unwrap_or_else(|| load_policy::text_cache_limit_for_host(host_memory_bytes().unwrap_or(0))),
                force_stream_tables,
            )?;
            (budget, None)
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
            streams,
            mtp: budget.with_mtp,
            policy_cap_bytes: None,
            source_weight_fingerprint: None,
            _allocator_lease: allocator_lease,
            source: Some(source),
            effective_weight_fingerprint,
            has_bos_sink_guard: false,
            defers_prefill: false,
        };
        let stream = budget.streamed_embedding;
        if model.stream_mode != StreamMode::Never {
            let table = manifest.open_embedding(load_policy::embed_cache_limit_bytes())
                .map_err(|err| file_error(path, err))?;
            model.install_text_embedding("model.llm.embed", table, stream)?;
        }
        load_weights(native, &manifest, budget.with_mtp, stream)
            .await
            .map_err(|err| file_error(path, err))?;
        model.loaded_weight_bytes = unsafe { vf_text_model_weight_bytes(native) } + model.streamed_table_bytes;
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
    fn vf_inkling2_load_unembed_from_fd(
        model: *mut c_void,
        fd: std::os::fd::RawFd,
        byte_offset: u64,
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
    pub(super) fn vf_inkling2_dspark_sampled_step(
        session: *mut c_void,
        token: u32,
        max_emit: i32,
        plan: u32,
        sample: *const crate::sampling::SampleParams,
        allow_dspark: bool,
        out: *mut u32,
        count: *mut usize,
        out_verify_rows: *mut usize,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    pub(super) fn vf_inkling2_dspark_batch_sampled_step(
        lanes: *const crate::text::NativeSampledDeepSeekCopyBatchLane,
        count: usize,
        plan: u32,
        allow_dspark: bool,
        out: *mut crate::text::DeepSeekCopyBatchStep,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    pub(super) fn vf_inkling2_dspark_stats(session: *const c_void, out: *mut u64);
}

#[cfg(test)]
#[derive(Clone, Copy)]
struct CheckpointUnembed {
    stream: bool,
    refuse_pack: bool,
}

#[cfg(test)]
impl TextModel {
    /// Builds a tiny 4-layer synthetic Inkling-2 model (MXFP8 experts, non-identity `embed_norm`)
    /// directly through the native C ABI for fast GPU multimodal end-to-end tests on 16 GiB hosts.
    pub(super) fn synthetic_inkling2_for_test(mtp: bool) -> Self {
        Self::synthetic_inkling2_with_embedding(mtp, None)
    }

    pub(super) fn synthetic_inkling2_with_embedding(mtp: bool, fixture: Option<(&Path, StreamMode)>) -> Self {
        Self::synthetic_inkling2(mtp, fixture, None)
    }

    fn synthetic_inkling2(
        mtp: bool,
        fixture: Option<(&Path, StreamMode)>,
        checkpoint_unembed: Option<CheckpointUnembed>,
    ) -> Self {
        let d = 128i32;
        let vocab = 256i32;
        let unpadded = 240i32;
        let layers = 4i32;
        let block = 2i32;
        let core_start = 2i32;
        let core_end = 4i32;
        let passes = 2i32;
        let gate_rank = 16i32;
        let heads = 4i32;
        let kv_heads = 2i32;
        let head_dim = 32i32;
        let d_rel = 8i32;
        let rel_extent = 16i32;
        let experts = 16i32;
        let topk = 4i32;
        let inter = 64i32;
        let (mtp_layers, mtp_inter, mtp_rank) = if mtp { (3, 64, 16) } else { (0, 0, 0) };
        let cfg = NativeConfig {
            vocab_size: vocab,
            unpadded_vocab_size: unpadded,
            hidden_size: d,
            num_hidden_layers: layers,
            max_position_embeddings: 256,
            num_attention_heads: heads,
            num_key_value_heads: kv_heads,
            head_dim,
            sliding_window_size: 16,
            swa_ring_slack: 16,
            sconv_kernel_size: 4,
            d_rel,
            rel_extent,
            log_scaling_n_floor: 8,
            n_layers_per_attn_res_block: block,
            core_start,
            core_end,
            num_passes: passes,
            gate_rank,
            n_routed_experts: experts,
            num_experts_per_tok: topk,
            intermediate_size: inter,
            nvfp4_layer_count: 0,
            kv_page_rows: 16,
            has_mtp: mtp.into(),
            mtp_num_layers: mtp_layers,
            mtp_intermediate_size: mtp_inter,
            mtp_block_size: if mtp { 8 } else { 0 },
            mtp_markov_rank: mtp_rank,
            mtp_target_layer_ids: if mtp { [1, 3, 5, 6] } else { [0; 4] },
            rms_norm_eps: 1e-6,
            final_logit_softcapping: 30.0,
            qk_l2_clip_threshold: 22.627417,
            rel_l2_clip_threshold: 8.0,
            log_scaling_alpha: 0.1,
            route_scale: 8.0,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            mtp_rope_theta: if mtp { 10000.0 } else { 0.0 },
        };
        let mut native = std::ptr::null_mut();
        native_call(|err, cap| unsafe { vf_inkling2_model_new(&cfg, &mut native, err, cap) })
            .expect("vf_inkling2_model_new");

        let seed = std::cell::Cell::new(1337u32);
        let next_u = || -> f32 {
            let s = seed.get().wrapping_mul(1664525).wrapping_add(1013904223);
            seed.set(s);
            ((s >> 8) & 0xFFFF) as f32 / 32768.0 - 1.0
        };
        let mut model = Self {
            native: NonNull::new(native).unwrap(),
            routing: KernelRouting::from_env(),
            vocab_size: unpadded as usize,
            max_context: 256,
            spatial_merge_size: 2,
            kind: ModelKind::Inkling2,
            ple_tables: None,
            ple_table_meta: None,
            glm_embedding: None,
            text_embedding: None,
            deepseek_engram: None,
            stream_mode: fixture.map_or(StreamMode::Always, |(_, mode)| mode),
            low_watermark_bytes: 0,
            #[cfg(test)]
            ignore_live_host_pressure: fixture.is_some(),
            has_standby_tables: false,
            resident_tables_evicted: Arc::new(AtomicBool::new(true)),
            loaded_weight_bytes: 0,
            streamed_table_bytes: 0,
            evicted_table_bytes: AtomicU64::new(0),
            last_memory_probe_ns: AtomicU64::new(0),
            last_kv_probe_bucket: AtomicU64::new(0),
            glm_prefill_width: None,
            streams: 1,
            mtp,
            policy_cap_bytes: None,
            source_weight_fingerprint: None,
            _allocator_lease: None,
            source: None,
            effective_weight_fingerprint: [0u8; 32],
            has_bos_sink_guard: false,
            defers_prefill: false,
        };
        let pending_embed = std::cell::RefCell::new(None);
        let pending_unembed = std::cell::RefCell::new(None);
        let push_bf16 = |name: &str, shape: &[i32], scale: f32, bias: f32| {
            let elems: usize = shape.iter().map(|&x| x as usize).product();
            let mut bytes = Vec::with_capacity(elems * 2);
            for _ in 0..elems {
                let v = bias + next_u() * scale;
                bytes.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
            }
            if let Some(checkpoint) = checkpoint_unembed.filter(|_| name == UNEMBED) {
                for (i, word) in bytes.chunks_exact_mut(2).enumerate() {
                    let bits = u16::from_le_bytes(word.try_into().unwrap());
                    let encoded: u16 = if checkpoint.refuse_pack && i < d as usize {
                        0
                    } else {
                        0x3c00 | (bits & 0x81ff)
                    };
                    word.copy_from_slice(&encoded.to_le_bytes());
                }
                if checkpoint.stream {
                    // A nonfinite padding sentinel catches accidental inclusion in packing.
                    for _ in unpadded * d..vocab * d {
                        bytes.extend_from_slice(&0x7fc0u16.to_le_bytes());
                    }
                    pending_unembed.replace(Some(bytes));
                    return;
                }
            }
            if let Some((path, mode)) = fixture && name == "model.llm.embed.weight" {
                let table = synthetic_bf16_embedding(path, name, vocab as usize, d as usize, &bytes, mode);
                // Move the source into the model after all synthetic weights are registered.
                pending_embed.replace(table);
                if mode == StreamMode::Always { return; }
            }
            let cname = std::ffi::CString::new(name).unwrap();
            let view = TensorView {
                data: bytes.as_ptr(),
                bytes: bytes.len(),
                dims: shape.as_ptr(),
                rank: shape.len(),
                dtype: 0,
                borrowed: std::marker::PhantomData,
            };
            let load = if name.starts_with("model.llm.") {
                vf_inkling2_text_load_tensor
            } else {
                vf_inkling2_text_load_mtp_tensor
            };
            native_call(|err, cap| unsafe { load(native, cname.as_ptr(), &view, err, cap) })
                .unwrap_or_else(|e| panic!("load {name}: {e}"));
        };
        let push_f32 = |name: &str, shape: &[i32], scale: f32| {
            let elems: usize = shape.iter().map(|&x| x as usize).product();
            let mut bytes = Vec::with_capacity(elems * 4);
            for _ in 0..elems {
                bytes.extend_from_slice(&(next_u() * scale).to_le_bytes());
            }
            let cname = std::ffi::CString::new(name).unwrap();
            let view = TensorView {
                data: bytes.as_ptr(),
                bytes: bytes.len(),
                dims: shape.as_ptr(),
                rank: shape.len(),
                dtype: 1,
                borrowed: std::marker::PhantomData,
            };
            native_call(|err, cap| unsafe {
                vf_inkling2_text_load_tensor(native, cname.as_ptr(), &view, err, cap)
            })
            .unwrap_or_else(|e| panic!("load {name}: {e}"));
        };

        push_bf16("model.llm.embed.weight", &[vocab, d], 0.15, 0.0);
        // Strongly non-identity embed_norm to verify vision embeddings bypass embed_norm (C4).
        push_bf16("model.llm.embed_norm.weight", &[d], 0.5, 2.5);
        push_bf16("model.llm.norm.weight", &[d], 0.05, 1.0);
        push_bf16("model.llm.unembed.weight", &[unpadded, d], 0.1, 0.0);
        push_f32("model.llm.attn_res.output_query", &[d], 0.1);
        let cross_rows = 2 * (core_end - core_start);
        push_f32("model.llm.middle_cycle_cross_pass_queries", &[cross_rows, d], 0.1);
        push_f32("model.llm.middle_cycle_cross_pass_kv_queries", &[cross_rows, d], 0.1);

        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        for layer in 0..layers {
            let prefix = format!("model.llm.layers.{layer}.");
            let is_global = ((layer + 1) % block) == 0;
            if layer > 0 {
                let qshape: &[i32] = if is_global { &[3, d] } else { &[d] };
                push_f32(&format!("model.llm.attn_res.attn_queries.{}", layer - 1), qshape, 0.1);
            }
            push_f32(&format!("model.llm.attn_res.mlp_queries.{layer}"), &[d], 0.1);
            push_f32(&format!("{prefix}mlp.gate.bias"), &[experts], 0.05);
            push_bf16(&format!("{prefix}attn.wq_du.weight"), &[q_dim, d], 0.05, 0.0);
            push_bf16(&format!("{prefix}attn.wk_dv.weight"), &[kv_dim, d], 0.05, 0.0);
            push_bf16(&format!("{prefix}attn.wv_dv.weight"), &[kv_dim, d], 0.05, 0.0);
            push_bf16(&format!("{prefix}attn.wr_du.weight"), &[heads * d_rel, d], 0.05, 0.0);
            push_bf16(&format!("{prefix}attn.gate_attn.weight"), &[q_dim, d], 0.05, 0.0);
            push_bf16(&format!("{prefix}attn.attn_sink_proj.weight"), &[heads, d], 0.05, 0.0);
            push_bf16(&format!("{prefix}attn.wo_ud.weight"), &[d, q_dim], 0.05, 0.0);
            push_bf16(&format!("{prefix}attn.q_l2_clip.scale"), &[heads, head_dim], 0.05, 1.0);
            push_bf16(&format!("{prefix}attn.rel_l2_clip.scale"), &[heads, d_rel], 0.05, 1.0);
            push_bf16(&format!("{prefix}attn.rel_logits_proj.proj"), &[d_rel, rel_extent], 0.05, 0.0);
            push_bf16(&format!("{prefix}attn_sconv.weight"), &[d, 1, 4], 0.05, 0.1);
            push_bf16(&format!("{prefix}mlp_sconv.weight"), &[d, 1, 4], 0.05, 0.1);
            push_bf16(&format!("{prefix}mlp.gate.weight"), &[experts, d], 0.05, 0.0);
            push_bf16(&format!("{prefix}mlp_norm.weight"), &[d], 0.05, 1.0);
            if !is_global {
                push_bf16(&format!("{prefix}attn_norm.weight"), &[d], 0.05, 1.0);
                push_bf16(&format!("{prefix}attn.k_sconv.weight"), &[kv_dim, 1, 4], 0.05, 0.1);
                push_bf16(&format!("{prefix}attn.v_sconv.weight"), &[kv_dim, 1, 4], 0.05, 0.1);
            } else {
                push_bf16(&format!("{prefix}q_input_norm.weight"), &[d], 0.05, 1.0);
                push_bf16(&format!("{prefix}k_input_norm.weight"), &[d], 0.05, 1.0);
                push_bf16(&format!("{prefix}v_input_norm.weight"), &[d], 0.05, 1.0);
                push_bf16(&format!("{prefix}attn.k_sconv.static_w"), &[4, kv_dim], 0.05, 0.1);
                push_bf16(&format!("{prefix}attn.v_sconv.static_w"), &[4, kv_dim], 0.05, 0.1);
                push_bf16(&format!("{prefix}attn.k_sconv.weight_proj"), &[4 * kv_heads, d], 0.02, 0.0);
                push_bf16(&format!("{prefix}attn.v_sconv.weight_proj"), &[4 * kv_heads, d], 0.02, 0.0);
            }
            if (core_start..core_end).contains(&layer) {
                for branch in ["attn", "k", "v", "mlp"] {
                    push_bf16(&format!("{prefix}controllers.{branch}.down_weight"), &[gate_rank, d * 2], 0.02, 0.0);
                    push_bf16(&format!("{prefix}controllers.{branch}.gain_weight"), &[d, gate_rank], 0.02, 0.0);
                    push_bf16(&format!("{prefix}controllers.{branch}.forget_weight"), &[d, gate_rank], 0.02, 0.0);
                }
            }
            for (proj_idx, (out_dim, in_dim)) in [(inter * 2, d), (d, inter)].into_iter().enumerate() {
                let w_shape = [experts, out_dim, in_dim];
                let s_shape = [experts, out_dim, in_dim / 32];
                let w_bytes: Vec<u8> = (0..(experts * out_dim * in_dim) as usize)
                    .map(|k| ((k * 17 + layer as usize * 31) & 0x3F) as u8)
                    .collect();
                let s_bytes = vec![125u8; (experts * out_dim * (in_dim / 32)) as usize];
                let w_view = TensorView {
                    data: w_bytes.as_ptr(),
                    bytes: w_bytes.len(),
                    dims: w_shape.as_ptr(),
                    rank: 3,
                    dtype: 2,
                    borrowed: std::marker::PhantomData,
                };
                let s_view = TensorView {
                    data: s_bytes.as_ptr(),
                    bytes: s_bytes.len(),
                    dims: s_shape.as_ptr(),
                    rank: 3,
                    dtype: 2,
                    borrowed: std::marker::PhantomData,
                };
                native_call(|err, cap| unsafe {
                    vf_inkling2_text_load_expert_mxfp8(
                        native,
                        layer,
                        proj_idx as i32,
                        &w_view,
                        &s_view,
                        err,
                        cap,
                    )
                })
                .expect("load_expert_mxfp8");
            }
        }
        if mtp {
            push_bf16("fuse_weight", &[4, 4], 0.3, 0.0);
            push_bf16("mask_embed", &[d], 0.2, 0.0);
            push_bf16("norm.weight", &[d], 0.05, 1.0);
            push_bf16("markov_head.dflare_norm.weight", &[d], 0.05, 1.0);
            push_bf16("markov_head.markov_w1.weight", &[vocab, mtp_rank], 0.2, 0.0);
            push_bf16("markov_head.rnn_proj.weight", &[3 * mtp_rank, 2 * mtp_rank + 2 * d], 0.05, 0.0);
            push_bf16("markov_head.rnn_proj.bias", &[3 * mtp_rank], 0.05, 0.0);
            push_bf16("markov_head.hidden_out.weight", &[d, mtp_rank], 0.05, 0.0);
            push_bf16("markov_head.hidden_out.bias", &[d], 0.05, 0.0);
        }
        for layer in 0..mtp_layers {
            let prefix = format!("layers.{layer}.");
            for norm in ["dflare_norm", "input_layernorm", "post_attention_layernorm"] {
                push_bf16(&format!("{prefix}{norm}.weight"), &[d], 0.05, 1.0);
            }
            for norm in ["q_norm", "k_norm", "k_norm_ctx"] {
                push_bf16(&format!("{prefix}self_attn.{norm}.weight"), &[head_dim], 0.05, 1.0);
            }
            push_bf16(&format!("{prefix}self_attn.q_proj.weight"), &[q_dim, d], 0.05, 0.0);
            for proj in ["k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx"] {
                push_bf16(&format!("{prefix}self_attn.{proj}.weight"), &[kv_dim, d], 0.05, 0.0);
            }
            push_bf16(&format!("{prefix}self_attn.o_proj.weight"), &[d, q_dim], 0.05, 0.0);
            push_bf16(&format!("{prefix}mlp.gate_proj.weight"), &[mtp_inter, d], 0.05, 0.0);
            push_bf16(&format!("{prefix}mlp.up_proj.weight"), &[mtp_inter, d], 0.05, 0.0);
            push_bf16(&format!("{prefix}mlp.down_proj.weight"), &[d, mtp_inter], 0.05, 0.0);
        }
        if let Some(table) = pending_embed.into_inner() {
            model.install_text_embedding("model.llm.embed", table, model.stream_mode == StreamMode::Always).unwrap();
        }
        if let Some(bytes) = pending_unembed.into_inner() {
            crate::inkling2_loader::with_unembed_fixture(
                [vocab as usize, d as usize],
                &bytes,
                |mapped, _| {
                    load_unembed(
                        native,
                        mapped,
                        vocab as usize,
                        unpadded as usize,
                        d as usize,
                    )
                },
            )
            .expect("stream unembed checkpoint fixture");
        }
        native_call(|err, cap| unsafe { vf_inkling2_finish(native, err, cap) })
            .expect("vf_inkling2_finish");

        model.loaded_weight_bytes = unsafe { vf_text_model_weight_bytes(native) } + model.streamed_table_bytes;
        model
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling2_checkpoint_load_unembed_from_fd_0ulp_and_env_matrix() {
        const CHILD: &str = "VF_TEST_INKLING2_UNEMBED_CHILD";
        let Some(mode) = std::env::var_os(CHILD) else {
            for (mode, flag) in [
                ("packed", None),
                ("generic-disabled", Some("VESPERFORGE_PACKED_HEAD")),
                ("backend-disabled", Some("VESPERFORGE_DSV41_PACKED_HEAD")),
                ("refused", None),
            ] {
                let mut child = std::process::Command::new(std::env::current_exe().unwrap());
                child
                    .args([
                        "--exact",
                        "text::inkling2_runtime::tests::inkling2_checkpoint_load_unembed_from_fd_0ulp_and_env_matrix",
                        "--nocapture",
                    ])
                    .env(CHILD, mode)
                    .env_remove("VESPERFORGE_PACKED_HEAD")
                    .env_remove("VESPERFORGE_DSV41_PACKED_HEAD")
                    .env("VESPERFORGE_SKIP_DECODE_PREWARM", "1")
                    .env("VESPERFORGE_COPY_DRAFT", "0");
                if let Some(flag) = flag {
                    child.env(flag, "0");
                }
                let output = child.output().unwrap();
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success() && stdout.contains("1 passed"),
                    "{mode}: {}\n{stdout}\n{}",
                    output.status,
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            return;
        };
        for mtp in [false, true] {
            let load = |stream| {
                TextModel::synthetic_inkling2(
                    mtp,
                    None,
                    Some(CheckpointUnembed {
                        stream,
                        refuse_pack: mode == "refused",
                    }),
                )
            };
            let baseline = load(false);
            let streamed = load(true);
            assert_eq!(baseline.loaded_weight_bytes, streamed.loaded_weight_bytes);
            let mut a = baseline.session(128).unwrap();
            let mut b = streamed.session(128).unwrap();
            a.set_plan(Plan::EXACT).unwrap();
            b.set_plan(Plan::EXACT).unwrap();
            let prompt = [2, 19, 31, 67, 107, 53, 131, 151];
            let mut token = a.prefill_capture(&prompt, 0).unwrap();
            assert_eq!(token, b.prefill_capture(&prompt, 0).unwrap());
            let compare = |a: &mut TextSession<'_>, b: &mut TextSession<'_>| {
                let bits = |session: &mut TextSession<'_>| {
                    session
                        .take_captured_logits(0)
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect::<Vec<_>>()
                };
                let a = bits(a);
                assert_eq!(a.len(), baseline.vocab_size);
                assert_eq!(a, bits(b));
            };
            compare(&mut a, &mut b);
            if mtp {
                let step = a.copy_step(token, 4).unwrap();
                assert_eq!(step.committed(), b.copy_step(token, 4).unwrap().committed());
                assert!(a.dspark_stats().draft_tokens > 0);
                assert_eq!(a.dspark_stats().draft_tokens, b.dspark_stats().draft_tokens);
                token = *step.committed().last().unwrap();
            }
            assert_eq!(
                a.decode_greedy_capture(token, 0).unwrap(),
                b.decode_greedy_capture(token, 0).unwrap()
            );
            compare(&mut a, &mut b);
        }
    }

    #[test]
    fn inkling2_dspark_sampled_solo_batch_and_gates() {
        let model = TextModel::synthetic_inkling2_for_test(true);
        assert!(model.supports_sampled_copy());

        let sampled = SamplingSpec {
            temperature: 0.85,
            top_p: 0.92,
            top_k: Some(16),
            seed: 4242,
            ..Default::default()
        };
        let greedy = SamplingSpec::default();
        let penalized = SamplingSpec {
            presence_penalty: 0.25,
            ..sampled.clone()
        };

        // PrecisionMode::Exact disables sampled DSpark to preserve exact baseline behavior.
        let prompt = [2u32, 19, 31, 67, 107, 53, 131, 151];
        let mut exact_sess = model.session(128).unwrap();
        exact_sess.set_precision_mode(PrecisionMode::Exact);
        exact_sess.set_plan(Plan::EXACT).unwrap();
        let anchor = exact_sess.prefill(&prompt).unwrap().token_id;
        assert!(!exact_sess.copy_sampled_ready());
        assert!(exact_sess.copy_step_sampled(anchor, 8, &sampled).unwrap().is_none());

        // Non-exact decode plans and unsupported sampling parameters must return None.
        let mut gated = model.session(128).unwrap();
        gated.set_precision_mode(PrecisionMode::Auto);
        gated.set_plan(Plan::C_VERIFY_NAX_SDPA).unwrap();
        let _ = gated.prefill(&prompt).unwrap();
        assert!(!gated.copy_sampled_ready());
        assert!(gated.copy_step_sampled(anchor, 8, &sampled).unwrap().is_none());
        gated.set_plan(Plan::EXACT).unwrap();
        assert!(gated.copy_sampled_ready());
        assert!(gated.copy_step_sampled(anchor, 8, &greedy).unwrap().is_none());
        assert!(gated.copy_step_sampled(anchor, 8, &penalized).unwrap().is_none());

        // W=2..4 batched sampled DSpark must match W=1 solo sampled DSpark bit for bit.
        for width in 2..=4usize {
            let mut single_sessions = Vec::with_capacity(width);
            let mut batch_sessions = Vec::with_capacity(width);
            let mut anchors = Vec::with_capacity(width);
            let mut specs = Vec::with_capacity(width);
            for lane in 0..width {
                let lane_prompt: Vec<u32> = (0..(6 + lane * 2))
                    .map(|idx| ((idx * 13 + lane * 7 + 5) % 230) as u32)
                    .collect();
                let mut s1 = model.session(128).unwrap();
                let mut sb = model.session(128).unwrap();
                s1.set_precision_mode(PrecisionMode::Auto);
                sb.set_precision_mode(PrecisionMode::Auto);
                s1.set_plan(Plan::EXACT).unwrap();
                sb.set_plan(Plan::EXACT).unwrap();
                let a1 = s1.prefill(&lane_prompt).unwrap().token_id;
                let ab = sb.prefill(&lane_prompt).unwrap().token_id;
                assert_eq!(a1, ab);
                single_sessions.push(s1);
                batch_sessions.push(sb);
                anchors.push(a1);
                specs.push(SamplingSpec {
                    temperature: 0.75 + 0.1 * lane as f32,
                    top_p: 0.9,
                    top_k: Some(12 + lane as u32 * 2),
                    seed: 9001 + lane as u64 * 131,
                    ..Default::default()
                });
            }

            let mut single_steps = Vec::with_capacity(width);
            let max_rows = (16 / width).min(8);
            for lane in 0..width {
                let step = single_sessions[lane]
                    .copy_step_sampled(anchors[lane], max_rows, &specs[lane])
                    .unwrap()
                    .expect("solo sampled DSpark step");
                assert!(step.count >= 1);
                assert!(single_sessions[lane].dspark_stats().draft_tokens > 0);
                single_steps.push(step);
            }

            let mut batch_inputs: Vec<(&mut TextSession<'_>, u32, usize, &SamplingSpec)> = batch_sessions
                .iter_mut()
                .enumerate()
                .map(|(lane, sess)| (sess, anchors[lane], max_rows, &specs[lane]))
                .collect();
            let batch_steps = model.decode_copy_sampled_batch(&mut batch_inputs).unwrap();
            drop(batch_inputs);

            for lane in 0..width {
                assert_eq!(batch_steps[lane].committed(), single_steps[lane].committed());
                let next_tok = *single_steps[lane].committed().last().unwrap();
                let next_single = single_sessions[lane]
                    .decode_sampled(next_tok, &specs[lane], None, None)
                    .unwrap();
                let next_batch = batch_sessions[lane]
                    .decode_sampled(next_tok, &specs[lane], None, None)
                    .unwrap();
                assert_eq!(next_single, next_batch);
            }
        }
    }
}
