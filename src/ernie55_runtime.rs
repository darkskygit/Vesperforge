use super::*;
use std::os::fd::AsRawFd;
use crate::ernie55_loader::{DType, Ernie55Config, Ernie55Manifest, Owner, Projection};

#[repr(C)]
struct TensorView<'a> {
    data: *const u8,
    bytes: usize,
    dims: *const i32,
    rank: usize,
    dtype: u32,
    borrowed: std::marker::PhantomData<(&'a [u8], &'a [i32])>,
}

/// Checkpoint geometry that `vf::ernie55::NativeConfig` mirrors.
#[repr(C)]
struct NativeConfig {
    vocab_size: i32,
    hidden_size: i32,
    num_hidden_layers: i32,
    intermediate_size: i32,
    max_position_embeddings: i32,
    num_attention_heads: i32,
    head_dim: i32,
    v_head_dim: i32,
    q_lora_rank: i32,
    kv_lora_rank: i32,
    qk_nope_head_dim: i32,
    qk_rope_head_dim: i32,
    sliding_window: i32,
    o_groups: i32,
    o_lora_rank: i32,
    hybrid_mla_num_attention_heads: i32,
    hybrid_mla_num_key_value_heads: i32,
    hybrid_mla_q_lora_rank: i32,
    hybrid_mla_kv_lora_rank: i32,
    hybrid_mla_qk_nope_head_dim: i32,
    hybrid_mla_qk_rope_head_dim: i32,
    hybrid_mla_v_head_dim: i32,
    index_n_heads: i32,
    index_head_dim: i32,
    index_topk: i32,
    moe_latent_size: i32,
    moe_intermediate_size: i32,
    n_routed_experts: i32,
    num_experts_per_tok: i32,
    dspark_block_size: i32,
    dspark_markov_rank: i32,
    dspark_noise_token_id: i32,
    dspark_target_layer_ids: [i32; 3],
    compress_ratios: *const i32,
}

impl NativeConfig {
    /// `compress_ratios` borrows from `cfg`, which must outlive the native call.
    fn new(cfg: &Ernie55Config) -> Result<Self, TextError> {
        let dim = |value: usize| {
            i32::try_from(value).map_err(|_| TextError::other("ERNIE 5.5 geometry exceeds native range".into()))
        };
        let &[first, second, third] = cfg.dspark_target_layer_ids.as_slice() else {
            return Err(TextError::other("ERNIE 5.5 needs three DSpark target layers".into()));
        };
        Ok(Self {
            vocab_size: dim(cfg.vocab_size)?,
            hidden_size: dim(cfg.hidden_size)?,
            num_hidden_layers: dim(cfg.num_hidden_layers)?,
            intermediate_size: dim(cfg.intermediate_size)?,
            max_position_embeddings: dim(cfg.max_position_embeddings)?,
            num_attention_heads: dim(cfg.num_attention_heads)?,
            head_dim: dim(cfg.head_dim)?,
            v_head_dim: dim(cfg.v_head_dim)?,
            q_lora_rank: dim(cfg.q_lora_rank)?,
            kv_lora_rank: dim(cfg.kv_lora_rank)?,
            qk_nope_head_dim: dim(cfg.qk_nope_head_dim)?,
            qk_rope_head_dim: dim(cfg.qk_rope_head_dim)?,
            sliding_window: dim(cfg.sliding_window)?,
            o_groups: dim(cfg.o_groups)?,
            o_lora_rank: dim(cfg.o_lora_rank)?,
            hybrid_mla_num_attention_heads: dim(cfg.hybrid_mla_num_attention_heads)?,
            hybrid_mla_num_key_value_heads: dim(cfg.hybrid_mla_num_key_value_heads)?,
            hybrid_mla_q_lora_rank: dim(cfg.hybrid_mla_q_lora_rank)?,
            hybrid_mla_kv_lora_rank: dim(cfg.hybrid_mla_kv_lora_rank)?,
            hybrid_mla_qk_nope_head_dim: dim(cfg.hybrid_mla_qk_nope_head_dim)?,
            hybrid_mla_qk_rope_head_dim: dim(cfg.hybrid_mla_qk_rope_head_dim)?,
            hybrid_mla_v_head_dim: dim(cfg.hybrid_mla_v_head_dim)?,
            index_n_heads: dim(cfg.index_n_heads)?,
            index_head_dim: dim(cfg.index_head_dim)?,
            index_topk: dim(cfg.index_topk)?,
            moe_latent_size: dim(cfg.moe_latent_size)?,
            moe_intermediate_size: dim(cfg.moe_intermediate_size)?,
            n_routed_experts: dim(cfg.n_routed_experts)?,
            num_experts_per_tok: dim(cfg.num_experts_per_tok)?,
            dspark_block_size: dim(cfg.dspark_block_size)?,
            dspark_markov_rank: dim(cfg.dspark_markov_rank)?,
            dspark_noise_token_id: dim(cfg.dspark_noise_token_id)?,
            dspark_target_layer_ids: [dim(first)?, dim(second)?, dim(third)?],
            compress_ratios: cfg.compress_ratios.as_ptr(),
        })
    }
}

const ERNIE55_LOAD_CACHE_CEILING_BYTES: u64 = 512 << 20;

async fn load_weights(
    native: *mut c_void,
    manifest: &Ernie55Manifest,
    with_dspark: bool,
    stream_embedding: bool,
) -> Result<(), String> {
    let arbiter = crate::governor::WiredLimitArbiter::global();
    let cooperative = crate::text::cooperative_load();
    let mut load_cache = Some(arbiter.cache_ceiling_lease(ERNIE55_LOAD_CACHE_CEILING_BYTES)?);
    let mut scratch = crate::aligned_io::AlignedScratch::new();
    let mut data = Vec::new();
    let mut tensors: Vec<_> = manifest.tensors().iter().collect();
    tensors.sort_by_key(|(_, tensor)| tensor.shard);
    let mut last_shard = None;
    for (name, tensor) in tensors {
        let spec = &tensor.spec;
        if spec.expert.is_some() || (stream_embedding && name == "model.embed_tokens.weight") {
            continue;
        }
        let wanted = match spec.owner {
            Owner::TrunkGlobal | Owner::Trunk(_) => true,
            Owner::DraftGlobal | Owner::Draft(_) => with_dspark,
            Owner::FlashIndexer(_) => false,
        };
        if !wanted {
            continue;
        }
        if last_shard
            .replace(tensor.shard)
            .is_some_and(|last| last != tensor.shard)
        {
            crate::bailing_loader::yield_with_cache_ceiling(
                arbiter,
                &mut load_cache,
                cooperative,
                ERNIE55_LOAD_CACHE_CEILING_BYTES,
            )
            .await?;
        }
        let dtype = match spec.dtype {
            DType::Bf16 => 0,
            DType::F32 => 1,
            DType::Fp8 => 2,
            _ => return Err(format!("unexpected ERNIE 5.5 tensor dtype in {name}")),
        };
        if name == "lm_head.weight" && spec.dtype == DType::Bf16 && !manifest.config.tie_word_embeddings {
            let mut packed = false;
            manifest.with_tensor_file(tensor, |file| {
                native_call(|err, cap| unsafe {
                    vf_ernie55_load_packed_lm_head(
                        native, file.as_raw_fd(), tensor.range.start, &mut packed, err, cap,
                    )
                })
                .map_err(|err| format!("{name}: {err}"))
            })?;
            if packed {
                record_loaded_bytes(spec.bytes() as u64);
                continue;
            }
        }
        data.resize(spec.bytes(), 0);
        manifest.read_tensor_into_with_scratch(name, &mut data, &mut scratch)?;
        let dims: Vec<_> = spec.shape.iter().map(|&dim| dim as i32).collect();
        let view = TensorView {
            data: data.as_ptr(),
            bytes: data.len(),
            dims: dims.as_ptr(),
            rank: dims.len(),
            dtype,
            borrowed: std::marker::PhantomData,
        };
        let key = CString::new(name.as_str()).map_err(|err| err.to_string())?;
        native_call(|err, cap| unsafe {
            vf_ernie55_load_tensor(native, key.as_ptr(), &view, err, cap)
        })
        .map_err(|err| format!("{name}: {err}"))?;
        record_loaded_bytes(data.len() as u64);
    }
    drop(data);
    // Release the cache ceiling lease before streaming expert banks into permanent resident
    // allocations so internal cooperative yields never cap concurrent models.
    if let Some(mut lease) = load_cache.take() {
        lease.finish()?;
    }
    yield_load_step().await;
    manifest
        .stream_expert_banks_into(
            with_dspark,
            async |owner, projection, words, bytes, bank| {
                let (layer, draft) = match owner {
                    Owner::Trunk(layer) => (layer, false),
                    Owner::Draft(stage) if with_dspark => (stage, true),
                    _ => return Err("unexpected ERNIE 5.5 draft bank".into()),
                };
                let projection = match projection {
                    Projection::Gate => 0,
                    Projection::Down => 1,
                    Projection::Up => 2,
                };
                let mut weight = std::ptr::null_mut();
                let mut scale = std::ptr::null_mut();
                native_call(|err, cap| unsafe {
                    vf_ernie55_load_expert_bank(
                        native,
                        layer as i32,
                        projection,
                        draft,
                        &mut weight,
                        &mut scale,
                        err,
                        cap,
                    )
                })
                .map_err(|err| {
                    let scope = if draft { "draft stage" } else { "layer" };
                    format!("{scope} {layer} projection {projection}: {err}")
                })?;
                // The native loader lends two disjoint, model-owned MLX allocations until
                // this callback returns. Pass them as MaybeUninit slices so the reader
                // can fill every byte without zeroing the full bank first.
                unsafe {
                    bank.fill_with_scratch(
                        std::slice::from_raw_parts_mut(
                            weight.cast::<std::mem::MaybeUninit<u32>>(),
                            words,
                        ),
                        std::slice::from_raw_parts_mut(
                            scale.cast::<std::mem::MaybeUninit<u8>>(),
                            bytes,
                        ),
                        &mut scratch,
                    )
                    .await?;
                }
                record_loaded_bytes((words as u64) * 4 + bytes as u64);
                Ok(())
            },
        )
        .await?;
    let mut finish_cache = Some(arbiter.cache_ceiling_lease(ERNIE55_LOAD_CACHE_CEILING_BYTES)?);
    native_call(|err, cap| unsafe { vf_ernie55_finish(native, err, cap) })
        .map_err(|err| err.to_string())?;
    if let Some(mut lease) = finish_cache.take() {
        lease.finish()?;
    }
    Ok(())
}

impl TextModel {
    /// Load the ERNIE 5.5 trunk with optional DSpark draft weights and context reservation.
    pub fn load_ernie55_for_context(
        path: &Path,
        streams: usize,
        with_dspark: bool,
        requested: usize,
        wired_limit: Option<u64>,
    ) -> Result<Self, TextError> {
        Self::load_ernie55_for_context_admitted(path, streams, with_dspark, requested, wired_limit, true)
    }

    /// Load the ERNIE 5.5 trunk after the caller or `WiredLimitArbiter` has admitted the wired pool.
    pub fn load_ernie55_for_context_admitted(
        path: &Path,
        streams: usize,
        with_dspark: bool,
        requested: usize,
        wired_limit: Option<u64>,
        apply_wired: bool,
    ) -> Result<Self, TextError> {
        finish_steps(Self::ernie55_weight_steps(
            path,
            streams,
            with_dspark,
            requested,
            wired_limit,
            apply_wired,
            false,
        ))
    }

    /// Begin loading an ERNIE 5.5 checkpoint after server admission.
    pub fn load_ernie55_admitted_steps(
        path: &Path,
        streams: usize,
        with_dspark: bool,
        wired_limit: Option<u64>,
        force_stream_tables: bool,
    ) -> TextModelLoader<'_> {
        TextModelLoader::new(Self::ernie55_weight_steps(
            path,
            streams,
            with_dspark,
            0,
            wired_limit,
            false,
            force_stream_tables,
        ))
    }

    pub(super) async fn ernie55_weight_steps(
        path: &Path,
        streams: usize,
        with_dspark: bool,
        requested: usize,
        wired_limit: Option<u64>,
        apply_wired: bool,
        force_stream_tables: bool,
    ) -> Result<Self, TextError> {
        let manifest = Ernie55Manifest::inspect(path).map_err(|err| file_error(path, err))?;
        let cfg = &manifest.config;
        if requested > cfg.max_position_embeddings {
            return Err(TextError::other(
                "requested context exceeds the ERNIE 5.5 checkpoint window".into(),
            ));
        }
        let with_dspark = with_dspark && crate::load_policy::ernie55_mtp_enabled();
        let limits = crate::bench_memory::wired_limits().ok_or_else(||
            TextError::wired_admission("Metal memory limits unavailable for ERNIE 5.5".into()))?;
        let (wired, stream) = load_policy::plan_ernie55_embedding(
            with_dspark, requested, streams, limits, wired_limit, force_stream_tables,
        )?;
        let lease = if apply_wired {
            Some(load_policy::wired_lease(wired, "ERNIE 5.5")?)
        } else { None };
        let mut native = std::ptr::null_mut();
        {
            let config = NativeConfig::new(cfg)?;
            native_call(|err, cap| unsafe {
                vf_ernie55_model_new(&config, with_dspark, &mut native, err, cap)
            })?;
        }
        let mut effective = crate::moss_lora::Sha256::new();
        effective.update(b"vesperforge/ernie55/effective-weights/v1");
        effective.update(&[u8::from(with_dspark)]);
        for ratio in &cfg.compress_ratios {
            effective.update(&ratio.to_le_bytes());
        }
        let mut model = Self {
            native: NonNull::new(native).expect("successful native ERNIE 5.5 model creation"),
            routing: KernelRouting::from_env(),
            vocab_size: cfg.vocab_size,
            max_context: cfg.max_position_embeddings,
            spatial_merge_size: 2,
            kind: ModelKind::Ernie55,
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
            mtp: with_dspark,
            source_weight_fingerprint: None,
            _allocator_lease: lease,
            source: None,
            effective_weight_fingerprint: effective.finalize(),
            has_bos_sink_guard: false,
            defers_prefill: false,
            policy_cap_bytes: None,
        };
        model.source = Some(Arc::new(manifest.pin_source(path).map_err(|err| file_error(path, err))?));
        if model.stream_mode != StreamMode::Never {
            let table = manifest.open_embedding(load_policy::embed_cache_limit_bytes())
                .map_err(|err| file_error(path, err))?;
            model.install_text_embedding("model.embed_tokens", table, stream)?;
        }
        load_weights(native, &manifest, with_dspark, stream)
            .await
            .map_err(|err| file_error(path, err))?;
        model.loaded_weight_bytes = unsafe { vf_text_model_weight_bytes(native) } + model.streamed_table_bytes;
        Ok(model)
    }
}

unsafe extern "C" {
    fn vf_ernie55_model_new(
        config: *const NativeConfig,
        with_dspark: bool,
        out: *mut *mut c_void,
        error: *mut c_char,
        cap: usize,
    ) -> i32;
    fn vf_ernie55_load_packed_lm_head(
        model: *mut c_void, fd: i32, offset: u64, packed: *mut bool, err: *mut c_char, cap: usize,
    ) -> i32;
    fn vf_ernie55_load_tensor(
        model: *mut c_void,
        name: *const c_char,
        view: *const TensorView<'_>,
        error: *mut c_char,
        cap: usize,
    ) -> i32;
    fn vf_ernie55_load_expert_bank(
        model: *mut c_void,
        layer: i32,
        projection: i32,
        draft: bool,
        weight: *mut *mut u32,
        scale: *mut *mut u8,
        error: *mut c_char,
        cap: usize,
    ) -> i32;
    fn vf_ernie55_finish(model: *mut c_void, error: *mut c_char, cap: usize) -> i32;
    pub(super) fn vf_ernie55_dspark_ready(session: *const c_void) -> bool;
    pub(super) fn vf_ernie55_dspark_step(
        session: *mut c_void,
        token: u32,
        max_emit: i32,
        plan: u32,
        out: *mut u32,
        count: *mut usize,
        error: *mut c_char,
        cap: usize,
    ) -> i32;
    pub(super) fn vf_ernie55_dspark_batch_step(
        lanes: *const crate::text::NativeDeepSeekCopyBatchLane,
        count: usize,
        plan: u32,
        out: *mut crate::text::DeepSeekCopyBatchStep,
        error: *mut c_char,
        cap: usize,
    ) -> i32;
    pub(super) fn vf_ernie55_dspark_stats(session: *const c_void, out: *mut u64);
}

#[cfg(test)]
impl TextModel {
    /// Build a tiny synthetic ERNIE 5.5 model with three HCA layers, one MLA-DSA layer and a
    /// DSpark head.
    pub(super) fn synthetic_ernie55_for_test(with_dspark: bool) -> Self {
        Self::synthetic_ernie55_with_embedding(with_dspark, None)
    }

    pub(super) fn synthetic_ernie55_with_embedding(with_dspark: bool, fixture: Option<(&Path, StreamMode)>) -> Self {
        const D: i32 = 64;
        const VOCAB: i32 = 96;
        const CONTEXT: i32 = 2048;
        const RATIOS: [i32; 4] = [128, 128, 128, -2];
        let cfg = NativeConfig {
            vocab_size: VOCAB,
            hidden_size: D,
            num_hidden_layers: 4,
            intermediate_size: 128,
            max_position_embeddings: CONTEXT,
            num_attention_heads: 4,
            head_dim: 64,
            v_head_dim: 64,
            q_lora_rank: 64,
            kv_lora_rank: 64,
            qk_nope_head_dim: 32,
            qk_rope_head_dim: 32,
            sliding_window: 12,
            o_groups: 2,
            o_lora_rank: 128,
            hybrid_mla_num_attention_heads: 4,
            hybrid_mla_num_key_value_heads: 4,
            hybrid_mla_q_lora_rank: 64,
            hybrid_mla_kv_lora_rank: 64,
            hybrid_mla_qk_nope_head_dim: 32,
            hybrid_mla_qk_rope_head_dim: 32,
            hybrid_mla_v_head_dim: 32,
            index_n_heads: 4,
            index_head_dim: 64,
            index_topk: 4,
            moe_latent_size: 64,
            moe_intermediate_size: 64,
            n_routed_experts: 4,
            num_experts_per_tok: 2,
            dspark_block_size: 7,
            dspark_markov_rank: 16,
            dspark_noise_token_id: 3,
            dspark_target_layer_ids: [1, 2, 3],
            compress_ratios: RATIOS.as_ptr(),
        };
        let mut native = std::ptr::null_mut();
        native_call(|err, cap| unsafe { vf_ernie55_model_new(&cfg, with_dspark, &mut native, err, cap) })
            .expect("vf_ernie55_model_new");

        let mut model = Self {
            native: NonNull::new(native).unwrap(),
            routing: KernelRouting::from_env(),
            vocab_size: VOCAB as usize,
            max_context: CONTEXT as usize,
            spatial_merge_size: 2,
            kind: ModelKind::Ernie55,
            ple_tables: None,
            ple_table_meta: None,
            glm_embedding: None,
            text_embedding: None,
            deepseek_engram: None,
            stream_mode: fixture.map_or(StreamMode::Always, |(_, mode)| mode),
            low_watermark_bytes: 0,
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
            mtp: with_dspark,
            source_weight_fingerprint: None,
            _allocator_lease: None,
            source: None,
            effective_weight_fingerprint: [0; 32],
            has_bos_sink_guard: false,
            defers_prefill: false,
            policy_cap_bytes: None,
        };
        let seed = std::cell::Cell::new(81u32);
        let next = || {
            seed.set(seed.get().wrapping_mul(1664525).wrapping_add(1013904223));
            seed.get() >> 8
        };
        let load = |name: &str, dims: &[i32], dtype: u32, data: &[u8]| {
            let key = CString::new(name).unwrap();
            let view = TensorView {
                data: data.as_ptr(),
                bytes: data.len(),
                dims: dims.as_ptr(),
                rank: dims.len(),
                dtype,
                borrowed: std::marker::PhantomData,
            };
            native_call(|err, cap| unsafe { vf_ernie55_load_tensor(native, key.as_ptr(), &view, err, cap) })
                .unwrap_or_else(|err| panic!("load {name}: {err}"));
        };
        let count = |dims: &[i32]| dims.iter().product::<i32>();
        let noise = || ((next() % 1025) as f32 - 512.0) * (0.11 / 512.0);
        let bf16 = |value: f32| ((value.to_bits() >> 16) as u16).to_le_bytes();
        let raw = |name: &str, dims: &[i32]| {
            load(name, dims, 0, &(0..count(dims)).flat_map(|_| bf16(noise())).collect::<Vec<_>>());
        };
        let raw_f32 = |name: &str, dims: &[i32]| {
            load(name, dims, 1, &(0..count(dims)).flat_map(|_| noise().to_le_bytes()).collect::<Vec<_>>());
        };
        let values = |name: &str, values: &[f32]| {
            let data: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
            load(name, &[values.len() as i32], 1, &data);
        };
        let ones = |name: &str, dim: i32| load(name, &[dim], 0, &bf16(1.0).repeat(dim as usize));
        let fp8 = |name: &str, dims: [i32; 2]| {
            const CODES: [u8; 8] = [0x14, 0x18, 0x20, 0x22, 0x94, 0x98, 0xA0, 0xA2];
            let blocks = dims.map(|dim| (dim + 127) / 128);
            let scales = 0.3f32.to_le_bytes().repeat(count(&blocks) as usize);
            load(&format!("{name}_scale_inv"), &blocks, 1, &scales);
            let data: Vec<u8> = (0..count(&dims)).map(|_| CODES[next() as usize % CODES.len()]).collect();
            load(name, &dims, 2, &data);
        };
        let contract = |prefix: &str| {
            raw_f32(&format!("{prefix}mhc_contract.hc_head_fn"), &[4 * D, 4]);
            raw_f32(&format!("{prefix}mhc_contract.hc_head_base"), &[4]);
            values(&format!("{prefix}mhc_contract.hc_head_scale"), &[0.8]);
            ones(&format!("{prefix}norm.weight"), D);
        };
        let block = |prefix: &str, layer: usize, ratio: i32, draft: bool| {
            for branch in ["self_attention", "mlp"] {
                let mix = format!("{prefix}{branch}_hyper_connection.");
                raw_f32(&format!("{mix}mapping_proj.weight"), &[4 * D, 24]);
                raw_f32(&format!("{mix}bias"), &[24]);
                for alpha in ["alpha_pre", "alpha_post", "alpha_res"] {
                    values(&format!("{mix}{alpha}"), &[1.0]);
                }
            }
            ones(&format!("{prefix}input_layernorm.weight"), D);
            ones(&format!("{prefix}post_attention_layernorm.weight"), D);
            let attn = format!("{prefix}self_attn.");
            let core = format!("{attn}core_attention.");
            raw(&format!("{attn}vha_postmix_U"), &[4, 16]);
            raw(&format!("{attn}vha_postmix_V"), &[4, 16]);
            if ratio > 0 {
                raw(&format!("{attn}linear_q_down_proj.weight"), &[64, D]);
                ones(&format!("{attn}q_layernorm.weight"), 64);
                fp8(&format!("{attn}linear_q_up_proj.weight"), [256, 64]);
                raw(&format!("{attn}linear_kv_proj.weight"), &[64, D]);
                ones(&format!("{attn}kv_layernorm.weight"), 64);
                raw_f32(&format!("{core}attn_sink"), &[4]);
                if !draft {
                    raw_f32(&format!("{core}compressor.ape"), &[128, 64]);
                    raw(&format!("{core}compressor.linear_wkv.weight"), &[64, D]);
                    raw(&format!("{core}compressor.linear_wgate.weight"), &[64, D]);
                    ones(&format!("{core}compressor.norm.weight"), 64);
                }
                fp8(&format!("{attn}linear_o_group_proj"), [256, 128]);
                raw(&format!("{attn}gate_proj.weight"), &[256, 64]);
                raw(&format!("{attn}o_proj.weight"), &[D, 256]);
            } else {
                raw(&format!("{attn}q_a_proj.weight"), &[64, D]);
                ones(&format!("{attn}q_a_layernorm.weight"), 64);
                raw(&format!("{attn}q_b_proj.weight"), &[256, 64]);
                fp8(&format!("{attn}kv_a_proj_with_mqa.weight"), [96, D]);
                ones(&format!("{attn}kv_a_layernorm.weight"), 64);
                fp8(&format!("{attn}kv_b_proj.weight"), [256, 64]);
                raw(&format!("{core}softmax_offset"), &[4]);
                raw(&format!("{core}indexer.wq_b.weight"), &[256, 64]);
                raw(&format!("{core}indexer.wk.weight"), &[64, D]);
                ones(&format!("{core}indexer.k_norm.weight"), 64);
                raw(&format!("{core}indexer.k_norm.bias"), &[64]);
                raw(&format!("{core}indexer.weights_proj.weight"), &[4, D]);
                raw(&format!("{attn}gate_proj.weight"), &[128, 64]);
                raw(&format!("{attn}o_proj.weight"), &[D, 128]);
            }
            if layer == 0 && !draft {
                fp8(&format!("{prefix}mlp.gate_proj.weight"), [128, D]);
                raw(&format!("{prefix}mlp.up_proj.weight"), &[128, D]);
                raw(&format!("{prefix}mlp.down_proj.weight"), &[D, 128]);
                return;
            }
            let moe = format!("{prefix}block_sparse_moe.");
            raw(&format!("{moe}gate.weight"), &[4, D]);
            raw(&format!("{moe}gate.weight_1"), &[4, D]);
            raw_f32(&format!("{moe}e_score_correction_bias"), &[4]);
            values(&format!("{moe}gate.routed_scaling_factor_param"), &[1.0, 1.7, 2.1, 3.0]);
            raw(&format!("{moe}fc1_latent_proj.weight"), &[64, D]);
            raw(&format!("{moe}fc2_latent_proj.weight"), &[D, 64]);
            ones(&format!("{moe}latent_norm.weight"), 64);
            raw(&format!("{moe}shared_experts.w1.weight"), &[64, D]);
            raw(&format!("{moe}shared_experts.w2.weight"), &[D, 64]);
            raw(&format!("{moe}shared_experts.w3.weight"), &[64, D]);
            for projection in 0..3 {
                let (mut packed, mut scales) = (std::ptr::null_mut(), std::ptr::null_mut());
                native_call(|err, cap| unsafe {
                    vf_ernie55_load_expert_bank(
                        native, layer as i32, projection, draft, &mut packed, &mut scales, err, cap,
                    )
                })
                .expect("vf_ernie55_load_expert_bank");
                // SAFETY: the native bank holds 4 experts of 64 rows with 8 words and 2 scales each.
                unsafe {
                    for i in 0..4 * 64 * 8 {
                        packed.add(i).write((next() << 16) ^ next());
                    }
                    scales.write_bytes(122, 4 * 64 * 2);
                }
            }
        };

        // Large embeddings let the current token decide most of the next one, so greedy decode
        // enters a cycle that a history copy can follow.
        let embeddings: Vec<u8> = (0..VOCAB * D).flat_map(|_| bf16(32.0 * noise())).collect();
        if let Some((path, mode)) = fixture {
            if let Some(table) = synthetic_bf16_embedding(
                path, "model.embed_tokens.weight", VOCAB as usize, D as usize, &embeddings, mode,
            ) {
                model.install_text_embedding("model.embed_tokens", table, mode == StreamMode::Always).unwrap();
            }
        }
        if model.stream_mode != StreamMode::Always || fixture.is_none() {
            load("model.embed_tokens.weight", &[VOCAB, D], 0, &embeddings);
        }
        raw("lm_head.weight", &[VOCAB, D]);
        contract("model.");
        for (name, terms) in [
            ("multimax_ranges", [0.1, 0.25, 0.3, 0.0]),
            ("multimax_ts", [-0.13, 0.28, -0.10, -0.03]),
        ] {
            load(&format!("model.lm_head.{name}"), &[4], 0, &terms.map(bf16).concat());
        }
        for (layer, &ratio) in RATIOS.iter().enumerate() {
            block(&format!("model.layers.{layer}."), layer, ratio, false);
        }
        if with_dspark {
            fp8("model.mtp.feature_projection.weight", [D, 3 * D]);
            ones("model.mtp.feature_norm.weight", D);
            contract("model.mtp.");
            raw("model.mtp.markov_head.markov_w1.weight", &[16, VOCAB]);
            raw("model.mtp.markov_head.markov_w2.weight", &[VOCAB, 16]);
            raw("model.mtp.confidence_head.projection.weight", &[1, D + 16]);
            for stage in 0..3 {
                block(&format!("model.mtp.{stage}."), stage, 128, true);
            }
        }
        native_call(|err, cap| unsafe { vf_ernie55_finish(native, err, cap) }).expect("vf_ernie55_finish");

        model.loaded_weight_bytes = unsafe { vf_text_model_weight_bytes(native) } + model.streamed_table_bytes;
        model
    }
}
