use super::*;
use crate::load_policy::BailingLoadOptions;
use crate::bailing_loader::{
    BailingConfig, BailingManifest, BailingTensor, ExpertProjection, ShardReader, fp8_scale_name,
    parse_expert_key, parse_layer_index,
};

#[repr(C)]
struct NativeConfig {
    vocab_size: i32,
    hidden_size: i32,
    num_hidden_layers: i32,
    num_nextn_layers: i32,
    layer_group_size: i32,
    first_k_dense_replace: i32,
    num_heads: i32,
    head_dim: i32,
    dense_inter_size: i32,
    moe_inter_size: i32,
    shared_inter_size: i32,
    num_experts: i32,
    top_k: i32,
    n_group: i32,
    topk_group: i32,
    num_shared_experts: i32,
    q_lora_rank: i32,
    kv_lora_rank: i32,
    qk_nope_dim: i32,
    qk_rope_dim: i32,
    v_head_dim: i32,
    short_conv_kernel_size: i32,
    max_position_embeddings: i32,
    original_max_position_embeddings: i32,
    routed_scaling_factor: f32,
    kda_lower_bound: f32,
    rms_norm_eps: f32,
    rope_theta: f32,
    yarn_factor: f32,
    yarn_mscale: f32,
    yarn_mscale_all_dim: f32,
    routed_limits: *const f32,
    routed_count: usize,
    shared_limits: *const f32,
    shared_count: usize,
    q3_draft_head: u32,
    mrope_section: [i32; 3],
    tie_word_embeddings: u32,
}

impl NativeConfig {
    fn new(c: &BailingConfig) -> Result<Self, TextError> {
        let unsupported = |field: &str, got: &dyn std::fmt::Display, expected: &dyn std::fmt::Display| {
            TextError::other(format!(
                "unsupported Bailing checkpoint geometry: {field} is {got}, expected {expected}"
            ))
        };
        if c.fp8_block_size != [128, 128] {
            return Err(unsupported(
                "fp8_block_size",
                &format_args!("{:?}", c.fp8_block_size),
                &"[128, 128]",
            ));
        }
        if c.num_attention_heads != c.num_key_value_heads {
            return Err(unsupported(
                "num_attention_heads",
                &c.num_attention_heads,
                &c.num_key_value_heads,
            ));
        }
        if c.num_shared_experts != 1 {
            return Err(unsupported("num_shared_experts", &c.num_shared_experts, &1));
        }
        if !c.norm_topk_prob {
            return Err(unsupported("norm_topk_prob", &c.norm_topk_prob, &true));
        }
        if !c.no_kda_lora {
            return Err(unsupported("no_kda_lora", &c.no_kda_lora, &true));
        }
        if !c.kda_safe_gate {
            return Err(unsupported("kda_safe_gate", &c.kda_safe_gate, &true));
        }
        if c.intermediate_size == 0 {
            return Err(unsupported("intermediate_size", &c.intermediate_size, &"> 0"));
        }
        if c.moe_intermediate_size == 0 {
            return Err(unsupported("moe_intermediate_size", &c.moe_intermediate_size, &"> 0"));
        }
        if c.rotary_dim != c.qk_rope_head_dim {
            return Err(unsupported("rotary_dim", &c.rotary_dim, &c.qk_rope_head_dim));
        }
        let yarn = c.rope_scaling.as_ref();
        let int = |value| {
            i32::try_from(value)
                .map_err(|_| TextError::other("Bailing dimension exceeds i32".into()))
        };
        Ok(Self {
            vocab_size: int(c.vocab_size)?,
            hidden_size: int(c.hidden_size)?,
            num_hidden_layers: int(c.num_hidden_layers)?,
            num_nextn_layers: int(c.num_nextn_predict_layers)?,
            layer_group_size: int(c.layer_group_size)?,
            first_k_dense_replace: int(c.first_k_dense_replace)?,
            num_heads: int(c.num_attention_heads)?,
            head_dim: int(c.head_dim)?,
            dense_inter_size: int(c.intermediate_size)?,
            moe_inter_size: int(c.moe_intermediate_size)?,
            shared_inter_size: int(c.moe_shared_expert_intermediate_size)?,
            num_experts: int(c.num_experts)?,
            top_k: int(c.num_experts_per_tok)?,
            n_group: int(c.n_group)?,
            topk_group: int(c.topk_group)?,
            num_shared_experts: int(c.num_shared_experts)?,
            q_lora_rank: int(c.q_lora_rank.unwrap_or(0))?,
            kv_lora_rank: int(c.kv_lora_rank)?,
            qk_nope_dim: int(c.qk_nope_head_dim)?,
            qk_rope_dim: int(c.qk_rope_head_dim)?,
            v_head_dim: int(c.v_head_dim)?,
            short_conv_kernel_size: int(c.short_conv_kernel_size)?,
            max_position_embeddings: int(c.max_position_embeddings)?,
            original_max_position_embeddings: int(yarn
                .map_or(c.native_max_position_embeddings, |y| {
                    y.original_max_position_embeddings
                }))?,
            routed_scaling_factor: c.routed_scaling_factor as f32,
            kda_lower_bound: c.kda_lower_bound,
            rms_norm_eps: c.rms_norm_eps as f32,
            rope_theta: c.rope_theta as f32,
            yarn_factor: yarn.map_or(1.0, |y| y.factor) as f32,
            yarn_mscale: yarn.map_or(1.0, |y| y.mscale) as f32,
            yarn_mscale_all_dim: yarn.map_or(0.0, |y| y.mscale_all_dim) as f32,
            routed_limits: c.routed_swiglu_limits.as_ptr(),
            routed_count: c.routed_swiglu_limits.len(),
            shared_limits: c.shared_swiglu_limits.as_ptr(),
            shared_count: c.shared_swiglu_limits.len(),
            q3_draft_head: 0,
            mrope_section: [
                int(c.mrope_section[0])?,
                int(c.mrope_section[1])?,
                int(c.mrope_section[2])?,
            ],
            tie_word_embeddings: u32::from(c.tie_word_embeddings),
        })
    }
}

#[repr(C)]
struct TensorView<'a> {
    data: *const c_void,
    bytes: usize,
    dims: *const i32,
    rank: usize,
    dtype: u32,
    borrowed: std::marker::PhantomData<&'a ()>,
}

impl<'a> TensorView<'a> {
    fn new<T>(data: &'a [T], dims: &'a [i32], dtype: u32) -> Self {
        Self {
            data: data.as_ptr().cast(),
            bytes: std::mem::size_of_val(data),
            dims: dims.as_ptr(),
            rank: dims.len(),
            dtype,
            borrowed: std::marker::PhantomData,
        }
    }
}

#[cfg(test)]
thread_local! {
    static LM_HEAD_HOST_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct HostTensor {
    data: Vec<u8>,
    shape: Vec<i32>,
    dtype: u32,
}

impl HostTensor {
    fn read(tensor: &BailingTensor, file: &mut ShardReader) -> Result<Self, String> {
        #[cfg(test)]
        if tensor.name.rsplit('.').nth(1) == Some("lm_head") && tensor.name.ends_with(".weight") {
            LM_HEAD_HOST_READS.set(LM_HEAD_HOST_READS.get() + 1);
        }
        let dtype = match tensor.dtype.as_str() {
            "BF16" => 0,
            "F32" => 1,
            "F8_E4M3" => 2,
            "U32" => 3,
            "F16" => 4,
            dtype => return Err(format!("unsupported dtype {dtype} in {}", tensor.name)),
        };
        let shape = tensor
            .shape
            .iter()
            .map(|&dim| i32::try_from(dim))
            .collect::<Result<_, _>>()
            .map_err(|_| format!("invalid shape in {}", tensor.name))?;
        let mut data = Vec::new();
        file.read(tensor, &mut data)?;
        Ok(Self { data, shape, dtype })
    }

    fn view(&self) -> TensorView<'_> {
        TensorView::new(&self.data, &self.shape, self.dtype)
    }
}

fn checkpoint_slot(name: &str) -> Result<Option<(i32, &str)>, String> {
    if parse_expert_key(name).is_some() {
        return Ok(None);
    }
    if let Some((layer, name)) = parse_layer_index(name) {
        let layer = i32::try_from(layer).map_err(|_| "Bailing layer index exceeds i32")?;
        let name = match name {
            "mlp.expert_bias" => "mlp.gate.expert_bias",
            "attention.o_norm" => "attention.o_norm.weight",
            name => name,
        };
        return Ok(Some((layer, name)));
    }
    let name = name.strip_prefix("model.").unwrap_or(name);
    Ok(match name {
        "word_embeddings.weight" | "embed_tokens.weight" => Some((-1, "word_embeddings.weight")),
        "norm.weight" => Some((-1, name)),
        "lm_head.weight" => Some((-1, name)),
        _ => None,
    })
}

fn projection_id(projection: ExpertProjection) -> i32 {
    match projection {
        ExpertProjection::Gate => 0,
        ExpertProjection::Up => 1,
        ExpertProjection::Down => 2,
    }
}

const BAILING_LOAD_CACHE_CEILING_BYTES: u64 = 512 << 20;

async fn load_weights(
    handle: *mut c_void, manifest: &BailingManifest, source: &PinnedSource, streamed: bool,
) -> Result<(), String> {
    let arbiter = crate::governor::WiredLimitArbiter::global();
    let cooperative = crate::text::cooperative_load();
    let mut load_cache = Some(arbiter.cache_ceiling_lease(BAILING_LOAD_CACHE_CEILING_BYTES)?);
    let packed_head = manifest.lm_head_packed_eligible();
    let paired_scales: std::collections::BTreeSet<_> = manifest
        .tensors
        .iter()
        .filter(|(_, tensor)| tensor.dtype == "F8_E4M3")
        .filter_map(|(name, _)| fp8_scale_name(&manifest.tensors, name))
        .collect();
    let mut by_shard = vec![Vec::new(); manifest.shards.len()];
    for (key, tensor) in &manifest.tensors {
        if paired_scales.contains(key) {
            continue;
        }
        if let Some((layer, name)) = checkpoint_slot(key)? {
            if streamed && layer == -1 && name == "word_embeddings.weight" { continue; }
            by_shard[tensor.shard_idx].push((key, tensor, layer, name));
        }
    }
    for (index, tensors) in by_shard.into_iter().enumerate() {
        if tensors.is_empty() {
            continue;
        }
        let mut file = manifest.shard_reader(index, Some(source))?;
        let read = |tensor: &BailingTensor, file: &mut ShardReader| {
            if tensor.shard_idx == index {
                HostTensor::read(tensor, file)
            } else {
                let mut other = manifest.shard_reader(tensor.shard_idx, Some(source))?;
                let value = HostTensor::read(tensor, &mut other)?;
                other.verify_unchanged()?;
                Ok(value)
            }
        };
        for (offset, (key, tensor, layer, name)) in tensors.into_iter().enumerate() {
            if manifest.shards.len() == 1 && offset > 0 && offset % LOAD_TENSORS_PER_STEP == 0 {
                crate::bailing_loader::yield_with_cache_ceiling(
                    arbiter,
                    &mut load_cache,
                    cooperative,
                    BAILING_LOAD_CACHE_CEILING_BYTES,
                )
                .await?;
            }
            if let Some(packed) = name.strip_prefix("mlp.experts.") {
                let Some(projection) = packed
                    .strip_suffix(".weight")
                    .and_then(ExpertProjection::from_suffix)
                else {
                    if packed.ends_with(".scales") || packed.ends_with(".biases") {
                        continue;
                    }
                    return Err(format!("unknown packed Bailing expert key {key}"));
                };
                let value = read(tensor, &mut file)?;
                let base = key.strip_suffix(".weight").expect("weight suffix");
                let mut read_companion = |key: String| {
                    let t = manifest
                        .tensors
                        .get(&key)
                        .ok_or_else(|| format!("missing {key}"))?;
                    read(t, &mut file)
                };
                let scales = read_companion(format!("{base}.scales"))?;
                let biases = read_companion(format!("{base}.biases"))?;
                let input = if projection == ExpertProjection::Down {
                    manifest.config.moe_intermediate_size
                } else {
                    manifest.config.hidden_size
                };
                let packed_width = value
                    .shape
                    .get(2)
                    .copied()
                    .ok_or("invalid packed Bailing expert shape")?;
                let packed_bits = usize::try_from(packed_width)
                    .ok()
                    .and_then(|width| width.checked_mul(32))
                    .filter(|&bits| bits > 0 && bits.is_multiple_of(input))
                    .ok_or_else(|| format!("invalid packed Bailing expert width in {key}"))?;
                let bits = i32::try_from(packed_bits / input)
                    .map_err(|_| "invalid Bailing expert bits")?;
                native_call(|err, cap| unsafe {
                    vf_bailing_load_expert_bank(
                        handle,
                        layer,
                        projection_id(projection),
                        bits,
                        &value.view(),
                        &scales.view(),
                        &biases.view(),
                        err,
                        cap,
                    )
                })
                .map_err(|e| format!("{key}: {e}"))?;
                record_loaded_bytes((value.data.len() + scales.data.len() + biases.data.len()) as u64);
                continue;
            }
            if packed_head && layer == -1 && name == "lm_head.weight" {
                let mut loaded = false;
                let result = native_call(|err, cap| unsafe {
                    vf_bailing_load_packed_lm_head(
                        handle, file.as_raw_fd(), tensor.range.start, &mut loaded, err, cap,
                    )
                });
                file.verify_unchanged()?;
                result.map_err(|err| format!("{key}: {err}"))?;
                if loaded {
                    record_loaded_bytes(tensor.bytes());
                    continue;
                }
            }
            let value = read(tensor, &mut file)?;
            let scale = fp8_scale_name(&manifest.tensors, key)
                .filter(|_| value.dtype == 2)
                .map(|name| {
                    let tensor = &manifest.tensors[&name];
                    read(tensor, &mut file)
                })
                .transpose()?;
            let scale_view = scale.as_ref().map(HostTensor::view);
            let name = CString::new(name).map_err(|_| "Bailing tensor name contains a NUL")?;
            native_call(|err, cap| unsafe {
                vf_bailing_load_tensor(
                    handle,
                    layer,
                    name.as_ptr(),
                    &value.view(),
                    scale_view
                        .as_ref()
                        .map_or(std::ptr::null(), std::ptr::from_ref),
                    err,
                    cap,
                )
            })
            .map_err(|e| format!("{key}: {e}"))?;
            record_loaded_bytes((value.data.len() + scale.as_ref().map_or(0, |s| s.data.len())) as u64);
        }
        file.verify_unchanged()?;
        crate::bailing_loader::yield_with_cache_ceiling(
            arbiter,
            &mut load_cache,
            cooperative,
            BAILING_LOAD_CACHE_CEILING_BYTES,
        )
        .await?;
    }
    manifest
        .stream_expert_bank_steps(
            Some(source),
            Some((
                arbiter,
                &mut load_cache,
                cooperative,
                BAILING_LOAD_CACHE_CEILING_BYTES,
            )),
            |bank| {
            // The native call copies directly into the resident Metal arrays.
            let dims = |shape: [usize; 3]| {
                shape
                    .map(i32::try_from)
                    .into_iter()
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| "Bailing bank dimension overflows i32")
            };
            let shape = dims([bank.num_experts, bank.out_dim, bank.in_dim])?;
            let scale_shape = dims(bank.scale_shape())?;
            let weight = TensorView::new(&bank.weight_fp8, &shape, 2);
            let scales = TensorView::new(&bank.scale_inv_f32, &scale_shape, 1);
            let layer = i32::try_from(bank.layer).map_err(|_| "Bailing layer index exceeds i32")?;
            native_call(|err, cap| unsafe {
                vf_bailing_load_expert_bank(
                    handle,
                    layer,
                    projection_id(bank.projection),
                    0,
                    &weight,
                    &scales,
                    std::ptr::null(),
                    err,
                    cap,
                )
            })
            .map_err(|e| format!("layer {layer} {}: {e}", bank.projection.as_str()))?;
            record_loaded_bytes((weight.bytes + scales.bytes) as u64);
            Ok(())
        })
        .await?;
    native_call(|err, cap| unsafe { vf_bailing_finish(handle, err, cap) })
        .map_err(|e| e.to_string())?;
    if let Some(mut lease) = load_cache.take() {
        lease.finish()?;
    }
    Ok(())
}

impl TextModel {
    /// Load the Bailing checkpoint for the advertised or requested text context.
    pub fn load_bailing_for_context(
        path: &Path,
        streams: usize,
        mtp: bool,
        requested: usize,
        wired_limit: Option<u64>,
    ) -> Result<Self, TextError> {
        Self::load_bailing_for_context_with_options(
            path,
            streams,
            mtp,
            requested,
            wired_limit,
            true,
            BailingLoadOptions { allow_draft_head: streams == 1, policy_cap_bytes: wired_limit },
        )
    }

    /// Load the Bailing checkpoint, optionally skipping direct wired-limit writes and waits
    /// when a process-wide arbiter already manages the Metal wired limit.
    pub fn load_bailing_for_context_admitted(
        path: &Path,
        streams: usize,
        mtp: bool,
        requested: usize,
        wired_limit: Option<u64>,
        apply_wired: bool,
    ) -> Result<Self, TextError> {
        finish_steps(Self::bailing_admitted_steps(
            path,
            streams,
            mtp,
            requested,
            wired_limit,
            apply_wired,
        ))
    }

    /// Begin loading a Bailing checkpoint after server admission.
    #[allow(clippy::too_many_arguments)]
    pub fn load_bailing_admitted_steps(
        path: &Path,
        streams: usize,
        mtp: bool,
        metal_cap: Option<u64>,
        policy_cap: Option<u64>,
        cache_limit: Option<u64>,
        limits: [u64; 4],
        force_stream_tables: bool,
    ) -> TextModelLoader<'_> {
        TextModelLoader::new(Self::bailing_weight_steps(
            path,
            streams,
            mtp,
            0,
            metal_cap,
            false,
            BailingLoadOptions { policy_cap_bytes: policy_cap, ..BailingLoadOptions::default() },
            Some((cache_limit, limits)),
            force_stream_tables,
        ))
    }

    pub(super) async fn bailing_admitted_steps(
        path: &Path,
        streams: usize,
        mtp: bool,
        requested: usize,
        wired_limit: Option<u64>,
        apply_wired: bool,
    ) -> Result<Self, TextError> {
        // The caller owns the wired limit when it has admitted the checkpoint.
        // It must also opt in to budgeting the derived head through the options API.
        let allow_draft_head = apply_wired
            && std::env::var_os("VESPERFORGE_BAILING_Q3_DRAFT_HEAD").is_some_and(|mode| mode == "1");
        Self::bailing_weight_steps(
            path,
            streams,
            mtp,
            requested,
            wired_limit,
            apply_wired,
            BailingLoadOptions {
                allow_draft_head,
                policy_cap_bytes: wired_limit,
            },
            None,
            false,
        )
        .await
    }

    /// Load with caller-provided admission for the optional NextN draft projection.
    pub fn load_bailing_for_context_with_options(
        path: &Path,
        streams: usize,
        mtp: bool,
        requested: usize,
        wired_limit: Option<u64>,
        apply_wired: bool,
        options: BailingLoadOptions,
    ) -> Result<Self, TextError> {
        finish_steps(Self::bailing_weight_steps(
            path,
            streams,
            mtp,
            requested,
            wired_limit,
            apply_wired,
            options,
            None,
            false,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn bailing_weight_steps(
        path: &Path,
        streams: usize,
        mtp: bool,
        requested: usize,
        wired_limit: Option<u64>,
        apply_wired: bool,
        mut options: BailingLoadOptions,
        serve_admission: Option<(Option<u64>, [u64; 4])>,
        force_stream_tables: bool,
    ) -> Result<Self, TextError> {
        let want_mtp = mtp && crate::load_policy::bailing_mtp_enabled();
        let mut manifest =
            BailingManifest::inspect(path, want_mtp)
                .map_err(|err| file_error(path, err))?;
        #[cfg(not(test))]
        if want_mtp && !manifest.has_mtp_weights() && !crate::quant_convert::is_quiet() {
            eprintln!(
                "vesperforge: note: Bailing NextN draft head disabled (checkpoint has no NextN weights)"
            );
        }
        manifest
            .config
            .apply_runtime_context(requested)
            .map_err(|err| file_error(path, err))?;
        let cfg = &manifest.config;
        let kv_q8 = crate::load_policy::bailing_kv_q8();
        let mut native_config = NativeConfig::new(cfg)?;
        let (applied, streamed, allocator_lease) = if apply_wired {
            let (applied, streamed, lease) = crate::load_policy::configure_bailing_wired_bytes(
                &manifest, streams, kv_q8, wired_limit, force_stream_tables,
            )?;
            (applied, streamed, Some(lease))
        } else {
            let (cache_limit, limits) = match serve_admission {
                Some((cache, limits)) => (cache, Some(limits)),
                None => (None, crate::bench_memory::wired_limits()),
            };
            #[cfg(test)]
            let limits = GGUF_TEST_MEMORY.with(|fixture| fixture.get().map(|m| m.limits)).or(limits);
            let limits = limits.ok_or_else(|| {
                TextError::wired_admission("Bailing checkpoint exceeds available unified memory".into())
            })?;
            let (applied, streamed) = crate::load_policy::plan_bailing_embedding(
                &manifest, 0, limits, streams, kv_q8, wired_limit,
                serve_admission.and(options.policy_cap_bytes), cache_limit, force_stream_tables,
            )?;
            (applied, streamed, None)
        };
        options.policy_cap_bytes = Some(options.policy_cap_bytes.map_or(applied, |cap| cap.min(applied)));
        native_config.q3_draft_head = u32::from(crate::load_policy::bailing_mtp_draft_head_admitted(
            &manifest, streams, kv_q8, options, streamed,
        ));
        #[cfg(not(test))]
        if native_config.q3_draft_head == 0
            && streams == 1
            && options.allow_draft_head
            && manifest.q3_draft_head_bytes().is_some()
            && std::env::var_os("VESPERFORGE_BAILING_Q3_DRAFT_HEAD").is_none_or(|mode| mode != "0")
            && !crate::quant_convert::is_quiet()
        {
            eprintln!(
                "vesperforge: note: Bailing Q3 draft head disabled (insufficient unified memory headroom), using BF16 draft head"
            );
        }
        let source = Arc::new(PinnedSource::open(path).map_err(|err| file_error(path, err))?);
        manifest.verify_source(&source).map_err(|err| file_error(path, err))?;
        let mut native = std::ptr::null_mut();
        native_call(|err, cap| unsafe {
            vf_bailing_model_new(&native_config, u32::from(kv_q8), &mut native, err, cap)
        })?;
        let mut model = Self {
            native: NonNull::new(native).expect("successful native Bailing model creation"),
            routing: KernelRouting::from_env(),
            vocab_size: cfg.vocab_size,
            max_context: cfg.max_position_embeddings,
            spatial_merge_size: 2,
            kind: ModelKind::Bailing,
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
            mtp: manifest.has_mtp_weights(),
            policy_cap_bytes: None,
            source_weight_fingerprint: None,
            _allocator_lease: allocator_lease,
            source: Some(source.clone()),
            has_bos_sink_guard: false,
            defers_prefill: false,
            effective_weight_fingerprint: {
                let mut hasher = crate::moss_lora::Sha256::new();
                hasher.update(b"bailing-effective-v1");
                hasher.update(&[u8::from(kv_q8), u8::from(manifest.has_mtp_weights())]);
                hasher.update(&(cfg.max_position_embeddings as u64).to_le_bytes());
                hasher.update(&(native_config.original_max_position_embeddings as u64).to_le_bytes());
                hasher.update(&native_config.yarn_factor.to_le_bytes());
                hasher.update(&native_config.yarn_mscale.to_le_bytes());
                hasher.update(&native_config.yarn_mscale_all_dim.to_le_bytes());
                hasher.finalize()
            },
        };
        if model.stream_mode != StreamMode::Never
            && let Some(table) = manifest.open_embedding(&source, crate::load_policy::embed_cache_limit_bytes())
                .map_err(|err| file_error(path, err))?
        {
            model.install_text_embedding("word_embeddings", table, streamed)?;
        }
        load_weights(native, &manifest, &source, streamed)
            .await
            .map_err(|err| file_error(path, err))?;
        manifest.verify_source(&source).map_err(|err| file_error(path, err))?;
        model.loaded_weight_bytes = unsafe { vf_text_model_weight_bytes(native) }
            .saturating_add(manifest.mla_expansion_bytes())
            .saturating_add(model.streamed_table_bytes);
        Ok(model)
    }
}

unsafe extern "C" {
    fn vf_bailing_model_new(
        config: *const NativeConfig,
        kv_mode: u32,
        out: *mut *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_bailing_load_packed_lm_head(
        model: *mut c_void, fd: i32, offset: u64, loaded: *mut bool, err: *mut c_char, cap: usize,
    ) -> i32;
    fn vf_bailing_load_tensor(
        model: *mut c_void,
        layer: i32,
        name: *const c_char,
        tensor: *const TensorView<'_>,
        scales: *const TensorView<'_>,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_bailing_load_expert_bank(
        model: *mut c_void,
        layer: i32,
        projection: i32,
        bits: i32,
        weight: *const TensorView<'_>,
        scales: *const TensorView<'_>,
        biases: *const TensorView<'_>,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_bailing_finish(model: *mut c_void, error: *mut c_char, capacity: usize) -> i32;
    pub(super) fn vf_bailing_mtp_ready(
        session: *const c_void,
        ready: *mut bool,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    pub(super) fn vf_bailing_mtp_step(
        session: *mut c_void,
        token: u32,
        draft: u32,
        pos: i32,
        max_rows: u32,
        step: *mut NativeMtpStep,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    pub(super) fn vf_bailing_mtp_draft_batch(
        sessions: *const *mut c_void,
        tokens: *const u32,
        count: usize,
        drafts: *mut u32,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    pub(super) fn vf_bailing_mtp_verify_batch(
        lanes: *const crate::text::NativeMtpLane,
        count: usize,
        out: *mut NativeMtpStep,
        plan: u32,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    pub(super) fn vf_bailing_mtp_stats(
        session: *const c_void,
        out: *mut u64,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_loader_stream_packs_bailing_head_with_q3() {
        const CONTROL: &str = "VESPERFORGE_PACKED_HEAD";
        const CHILD: &str = "VF_TEST_BAILING_PACKED_CHECKPOINT";
        const N: usize = 32;
        const K: usize = 128;
        if std::env::var_os(CHILD).is_none() {
            let bytes = |mode, input| {
                let output = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "text::bailing_runtime::tests::checkpoint_loader_stream_packs_bailing_head_with_q3", "--nocapture"])
                    .envs([(CONTROL, mode), ("VESPERFORGE_DSV41_PACKED_HEAD", "1"), (CHILD, input)])
                    .output()
                    .unwrap();
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(output.status.success() && stdout.contains("1 passed"),
                    "{stdout}{}", String::from_utf8_lossy(&output.stderr));
                stdout.lines().find_map(|line| line.strip_prefix("weight bytes = "))
                    .unwrap().parse::<u64>().unwrap()
            };
            let sample = (4 * K * 2).min(4096);
            let packed = N * K * 3 / 2 + (N + 1) * 4 + 2 * 8 * 2 + 8 * 4 + sample;
            assert_eq!(bytes("0", "packable") - bytes("1", "packable"), (N * K * 2 - packed) as u64);
            for input in ["zero", "rare", "nan", "inf"] {
                assert_eq!(bytes("0", input), bytes("1", input), "dense fallback for {input}");
            }
            return;
        }

        use std::os::unix::fs::FileExt;
        let fixture = super::super::bailing_fixture::session_fixture("packed-checkpoint", true, false);
        let manifest = BailingManifest::inspect(fixture.root(), true).unwrap();
        let head = &manifest.tensors["lm_head.weight"];
        assert_eq!(head.shape, [N, K]);
        let input = std::env::var(CHILD).unwrap();
        let mut data: Vec<_> = (0..N * K).flat_map(|i| (0x3e00 | (i % 127) as u16).to_le_bytes()).collect();
        match input.as_str() {
            "packable" => {}
            "zero" => data.fill(0),
            "rare" => data[..2 * (N * K / 1000 + 1)].fill(0),
            "nan" => data[..2].copy_from_slice(&0x7fc0u16.to_le_bytes()),
            "inf" => data[..2].copy_from_slice(&0x7f80u16.to_le_bytes()),
            _ => panic!("unknown test input {input}"),
        }
        std::fs::File::options().write(true).open(&head.path).unwrap()
            .write_all_at(&data, head.range.start).unwrap();
        let manifest = BailingManifest::inspect(fixture.root(), true).unwrap();
        assert!(manifest.has_mtp_weights());
        let mut config = NativeConfig::new(&manifest.config).unwrap();
        config.q3_draft_head = 1;
        let source = PinnedSource::open(fixture.root()).unwrap();
        manifest.verify_source(&source).unwrap();

        struct Model(*mut c_void);
        impl Drop for Model {
            fn drop(&mut self) {
                unsafe { vf_text_model_free(self.0) };
            }
        }
        let mut model = Model(std::ptr::null_mut());
        native_call(|err, cap| unsafe { vf_bailing_model_new(&config, 0, &mut model.0, err, cap) }).unwrap();
        LM_HEAD_HOST_READS.set(0);
        finish_steps(load_weights(model.0, &manifest, &source, false)).unwrap();
        assert_eq!(LM_HEAD_HOST_READS.get(), usize::from(std::env::var(CONTROL).unwrap() == "0"));
        println!("weight bytes = {}", unsafe { vf_text_model_weight_bytes(model.0) });
    }

    #[test]
    fn bailing_native_config_error_names_mismatched_field_and_values() {
        let raw = serde_json::json!({
            "model_type": "bailing_moe_v3",
            "vocab_size": 157184,
            "hidden_size": 4096,
            "num_hidden_layers": 40,
            "layer_group_size": 4,
            "first_k_dense_replace": 1,
            "num_attention_heads": 32,
            "num_key_value_heads": 16,
            "head_dim": 128,
            "intermediate_size": 12288,
            "moe_intermediate_size": 1024,
            "moe_shared_expert_intermediate_size": 2048,
            "num_experts": 512,
            "num_experts_per_tok": 8,
            "n_group": 8,
            "topk_group": 4,
            "routed_scaling_factor": 2.5,
            "num_shared_experts": 1,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "rotary_dim": 64,
            "v_head_dim": 128,
            "short_conv_kernel_size": 4,
            "max_position_embeddings": 262144,
            "norm_topk_prob": true,
            "no_kda_lora": true,
            "kda_safe_gate": true
        });
        let cfg = BailingConfig::from_value(&raw).unwrap();
        let err = NativeConfig::new(&cfg).err().expect("expected error").to_string();
        assert!(err.contains("num_attention_heads"), "{err}");
        assert!(err.contains("32"), "{err}");
        assert!(err.contains("16"), "{err}");
    }

    #[test]
    fn cooperative_yield_releases_and_reacquires_load_cache_ceiling() {
        use std::sync::Mutex;
        use std::task::{Context, Poll, Waker};

        const BASE_CACHE: u64 = 4 << 30;
        let cache_state = Arc::new(Mutex::new(BASE_CACHE));
        struct TrackedLimits {
            wired: Mutex<u64>,
            cache: Arc<Mutex<u64>>,
        }
        impl crate::governor::LimitBackend for TrackedLimits {
            fn exchange_wired_limit(&self, requested: u64) -> Result<u64, String> {
                Ok(std::mem::replace(&mut *self.wired.lock().unwrap(), requested))
            }
            fn exchange_cache_limit(&self, requested: u64) -> Result<u64, String> {
                Ok(std::mem::replace(&mut *self.cache.lock().unwrap(), requested))
            }
            fn purge_tls_caches(&self) {}
            fn sync_all_streams(&self) -> Result<(), String> {
                Ok(())
            }
            fn clear_cache(&self) -> Result<(), String> {
                Ok(())
            }
            fn memory_counters(&self) -> Option<crate::governor::UnloadBarrierSnapshot> {
                Some(crate::governor::UnloadBarrierSnapshot::default())
            }
        }

        let arbiter = crate::governor::WiredLimitArbiter::with_backend(
            TrackedLimits {
                wired: Mutex::new(16 << 30),
                cache: Arc::clone(&cache_state),
            },
            None,
            None,
        );
        let mut lease = Some(
            arbiter
                .cache_ceiling_lease(BAILING_LOAD_CACHE_CEILING_BYTES)
                .unwrap(),
        );
        assert_eq!(arbiter.current_limits().1, Some(BAILING_LOAD_CACHE_CEILING_BYTES));
        assert_eq!(*cache_state.lock().unwrap(), BAILING_LOAD_CACHE_CEILING_BYTES);

        {
            let mut fut = std::pin::pin!(crate::bailing_loader::yield_with_cache_ceiling(
                &arbiter,
                &mut lease,
                true,
                BAILING_LOAD_CACHE_CEILING_BYTES,
            ));
            let waker = Waker::noop();
            let mut cx = Context::from_waker(waker);
            assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
            assert_eq!(arbiter.current_limits().1, None);
            assert_eq!(*cache_state.lock().unwrap(), BASE_CACHE);
            assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Ready(Ok(()))));
            assert_eq!(arbiter.current_limits().1, Some(BAILING_LOAD_CACHE_CEILING_BYTES));
            assert_eq!(*cache_state.lock().unwrap(), BAILING_LOAD_CACHE_CEILING_BYTES);
        }
        lease.take().unwrap().finish().unwrap();
        assert_eq!(arbiter.current_limits().1, None);
        assert_eq!(*cache_state.lock().unwrap(), BASE_CACHE);
    }
}
