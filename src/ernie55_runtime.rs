use super::*;
use crate::ernie55_loader::{DType, Ernie55Manifest, Owner, Projection};

#[repr(C)]
struct TensorView<'a> {
    data: *const u8,
    bytes: usize,
    dims: *const i32,
    rank: usize,
    dtype: u32,
    borrowed: std::marker::PhantomData<(&'a [u8], &'a [i32])>,
}

async fn load_weights(
    native: *mut c_void,
    manifest: &Ernie55Manifest,
    with_dspark: bool,
) -> Result<(), String> {
    let mut data = Vec::new();
    let mut tensors: Vec<_> = manifest.tensors().iter().collect();
    tensors.sort_by_key(|(_, tensor)| tensor.shard);
    let mut last_shard = None;
    for (name, tensor) in tensors {
        let spec = &tensor.spec;
        if spec.expert.is_some() {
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
            yield_load_step().await;
        }
        let dtype = match spec.dtype {
            DType::Bf16 => 0,
            DType::F32 => 1,
            DType::Fp8 => 2,
            _ => return Err(format!("unexpected ERNIE 5.5 tensor dtype in {name}")),
        };
        data.resize(spec.bytes(), 0);
        manifest.read_tensor_into(name, &mut data)?;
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
                // this callback returns. Pass them as MaybeUninit slices so pread fills
                // every byte directly without zeroing the full bank first.
                unsafe {
                    bank.fill(
                        std::slice::from_raw_parts_mut(
                            weight.cast::<std::mem::MaybeUninit<u32>>(),
                            words,
                        ),
                        std::slice::from_raw_parts_mut(
                            scale.cast::<std::mem::MaybeUninit<u8>>(),
                            bytes,
                        ),
                    )
                    .await?;
                }
                record_loaded_bytes((words as u64) * 4 + bytes as u64);
                Ok(())
            },
        )
        .await?;
    native_call(|err, cap| unsafe { vf_ernie55_finish(native, err, cap) })
        .map_err(|err| err.to_string())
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
        ))
    }

    /// Begin loading an ERNIE 5.5 checkpoint after server admission.
    pub fn load_ernie55_admitted_steps(
        path: &Path,
        streams: usize,
        with_dspark: bool,
        wired_limit: Option<u64>,
    ) -> TextModelLoader<'_> {
        TextModelLoader::new(Self::ernie55_weight_steps(
            path,
            streams,
            with_dspark,
            0,
            wired_limit,
            false,
        ))
    }

    pub(super) async fn ernie55_weight_steps(
        path: &Path,
        streams: usize,
        with_dspark: bool,
        requested: usize,
        wired_limit: Option<u64>,
        apply_wired: bool,
    ) -> Result<Self, TextError> {
        let manifest = Ernie55Manifest::inspect(path).map_err(|err| file_error(path, err))?;
        let cfg = &manifest.config;
        let max_context = i32::try_from(cfg.max_position_embeddings)
            .map_err(|_| TextError::other("ERNIE 5.5 context exceeds native range".into()))?;
        if requested > cfg.max_position_embeddings {
            return Err(TextError::other(
                "requested context exceeds the ERNIE 5.5 checkpoint window".into(),
            ));
        }
        let with_dspark = with_dspark && crate::load_policy::ernie55_mtp_enabled();
        let wired = if apply_wired {
            Some(crate::load_policy::configure_ernie55_wired(
                with_dspark,
                requested,
                streams,
                wired_limit,
            )?)
        } else {
            None
        };
        let mut native = std::ptr::null_mut();
        native_call(|err, cap| unsafe {
            vf_ernie55_model_new(max_context, with_dspark, &mut native, err, cap)
        })?;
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
            deepseek_engram: None,
            stream_mode: StreamMode::Always,
            low_watermark_bytes: 0,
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
            _allocator_lease: wired,
            source: None,
            effective_weight_fingerprint: [0; 32],
            has_bos_sink_guard: false,
            defers_prefill: false,
            policy_cap_bytes: None,
        };
        load_weights(native, &manifest, with_dspark)
            .await
            .map_err(|err| file_error(path, err))?;
        model.loaded_weight_bytes = unsafe { vf_text_model_weight_bytes(native) };
        Ok(model)
    }
}

unsafe extern "C" {
    fn vf_ernie55_model_new(
        context: i32,
        with_dspark: bool,
        out: *mut *mut c_void,
        error: *mut c_char,
        cap: usize,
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
    pub(super) fn vf_ernie55_dspark_stats(session: *const c_void, out: *mut u64);
}
