//! Native execution adapters binding text dialects/sampling/streaming, dual-track
//! `F_NOCACHE` context caches, MOSS-Image block-yielding diffusion with FP32 LoRA
//! fusion, and GPU-resident super-resolution pipelines into `vf-serve`.

use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    ffi::CString,
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek},
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::fs::{MetadataExt, OpenOptionsExt},
    },
    path::{Component, Path, PathBuf},
    rc::Rc,
    sync::{Arc, Condvar, Mutex, OnceLock, RwLock, atomic::{AtomicBool, AtomicU64, Ordering}},
    time::Duration,
};

use base64::{
    Engine,
    engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;
use vesperforge::{
    chat::{Chat, CliResult, GenerationDefaults},
    context_store::{BlockKey, ContextStore, EphemeralColdPolicy, EphemeralStore, MemoryStore},
    session_cache::{BlockChain, CacheScope, Domain, SessionCache},
    dialect::{
        self, AssistantTurn, Codec, ContentPart, ControlIds, Dialect, DialectKind, HistoryItem,
        RenderOptions, ToolCallItem, ToolDef,
    },
    gguf,
    grammar::{Constraint, Grammar, GrammarSpec, JsonReasoning, TokenMask, Vocabulary},
    image_job::{
        CapabilityError, ControlInput, ControlKind, EncodeFormat, ImageFrame, ImageInput,
        ImageJobSpec, ImagePipeline, MaskInput, ModelCapabilities, ProcessorSpec, ReferenceImage,
        ReferenceRole, UpscaleSpec,
    },
    load_policy::{self, Checkpoint, EnvKnobs, LoadPolicyInput},
    precision::{self, ImagePrecision, Plan, PrecisionMode},
    moss::{
        DEFAULT_MOSS_MAX_BLOCKS, DenoiseOptions, DenoisePrecision, DenoiseRoute, ImagePlan, MossConditioning,
        MOSS_SHIFT, MossModel, MossRunRequest, MossSampler, MossTextStepper, OwnedMossRun, encode_prompt,
    },
    moss_lora::{
        PreparedLoras, PRISTINE_MAX_SLAB_BYTES, PRISTINE_PAGE_SIZE, PristineSource,
        SafetensorsDType, SafetensorsHeader, TargetModel, normalize_lora_layers, prepare_lora_layers,
    },
    protocol::{MossLoraLayer, OutputContract, ReplaySeg, ReplaySegKind, SemanticEvent, StopReason},
    sampling::{Stop, StopRules},
    stream_parser::{THINK_OPEN, THINK_CLOSE, ThinkParser, ParserConfig, Step, StreamParser},
    text::{
        CohortPrefill, CopyStep, MtpStep, SNAPSHOT_BLOCK, StreamingWeights, TextError, TextLayout,
        TextModel, qsa_projected_cold_kv_bytes, qsa_serve_required_pool_pages,
    },
    text_engine::{
        self, Device, Facts, LaneSpec, MediaAttachment, ModelDevice, Opened, QsaPagingPolicy,
        Readout, SessionOpen, Snapshots,
    },
    upscale::{self, RunOptions, Tiling},
    vision::{
        DEFAULT_MAX_IMAGE_PIXELS, DecodedImageInput, VisionFlavor, VisionSpec,
        decode_data_url,
    },
};

use crate::{
    backend::{
        Asset, CacheProbe, ContextScope, ContextStoreBackend, Fault, HandoffFrame, HandoffPixels,
        ImageDetails, ImageDevice, ImageEngineBackend, ImageIssue, ImageJob, ImageRun, ImageStage,
        ImageStageOutput, LaneBudget, LoraListing, Memory, Model,
        NoContextStore, Prepared, PreparedImage, PreparedPipeline, PreparedStage, PreparedText,
        PreparedUpscaleStage, QsaPagedBudget, Result, TextEngineBackend, TextRequest, TextRun,
        TextStep, Turn,
    },
    config::{ImageModelConfig, ModelEntryConfig, TextModelConfig},
    governor::DualGateBudget,
    moss_cond_cache::{DEFAULT_MAX_BYTES as MOSS_COND_DEFAULT_MAX_BYTES, MossCondCache, MossCondKey},
    registry::{DiskFingerprint, ModelKind, ModelSpec, ResidencyMode, StagedImagePaths},
};

mod staged_images;
use staged_images::{ANIMA_CFG, ANIMA_STEPS, STAGED_MAX_STEPS, StagedImage, StagedImageDevice};

type ImageStart = Box<dyn FnOnce(
    &mut dyn ImageDevice, &[ProcessorSpec], bool,
) -> Result<Box<dyn ImageRun>> + Send>;

struct ChatCodec<'a>(&'a Chat);

impl Codec for ChatCodec<'_> {
    fn encode_text(&self, text: &str) -> Vec<u32> {
        self.0.encode_dialect_text(text).unwrap_or_default()
    }

    fn try_encode_text(&self, text: &str) -> std::result::Result<Vec<u32>, String> {
        self.0.encode_dialect_text(text).map_err(|err| err.to_string())
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.0.tokenizer.decode(ids, false).unwrap_or_default()
    }
}

// ---------------------------------------------------------------------------
// Dual-track F_NOCACHE context cache adapter.

pub struct NativeContextStore {
    cache: Arc<SessionCache>,
    policy: EphemeralColdPolicy,
    ephemeral: Mutex<HashMap<String, Arc<EphemeralStore>>>,
}

impl NativeContextStore {
    pub fn open(dir: &Path, encrypted_ephemeral: bool) -> Result<Self> {
        let policy = if encrypted_ephemeral {
            EphemeralColdPolicy::Encrypted
        } else {
            EphemeralColdPolicy::MemoryOnly
        };
        let cache = SessionCache::open(dir).map_err(|error| {
            Fault::new(
                "storage_unavailable",
                format!("Context store initialization failed: {error}"),
            )
        })?;
        Ok(Self {
            cache: Arc::new(cache),
            policy,
            ephemeral: Mutex::new(HashMap::new()),
        })
    }

    pub fn durable(&self) -> &ContextStore {
        self.cache.store()
    }

    pub fn scope_ephemeral(&self, id: &str) -> Result<Arc<EphemeralStore>> {
        let mut guard = self.ephemeral.lock().unwrap();
        if let Some(existing) = guard.get(id) {
            return Ok(existing.clone());
        }
        let created = Arc::new(self.durable().ephemeral(self.policy).map_err(|error| {
            Fault::new(
                "storage_unavailable",
                format!("Ephemeral context store failed: {error}"),
            )
        })?);
        guard.insert(id.to_owned(), created.clone());
        Ok(created)
    }
}

impl ContextStoreBackend for NativeContextStore {
    fn contains_tip(&self, scope: &ContextScope, key: &[u8; 32]) -> bool {
        let block = BlockKey(*key);
        match scope {
            ContextScope::Durable => self.durable().lease(block).is_some(),
            ContextScope::Ephemeral(id) => {
                let store = self.ephemeral.lock().unwrap().get(id).cloned();
                store.is_some_and(|store| store.lease(block).is_some())
            }
        }
    }

    fn session_scope(&self, scope: &ContextScope) -> Option<CacheScope> {
        match scope {
            ContextScope::Durable => Some(CacheScope::durable(self.cache.clone())),
            ContextScope::Ephemeral(id) => {
                let store = self.scope_ephemeral(id).ok()?;
                Some(CacheScope::ephemeral(self.cache.clone(), store))
            }
        }
    }

    fn collect_gc(&self, max_bytes: u64) -> Result<()> {
        self.durable().collect_maintenance(vesperforge::context_store::gc::Watermarks {
            high_bytes: max_bytes,
            low_bytes: ((u128::from(max_bytes) * 4) / 5) as u64,
            keep_generations: 2,
        }).map_err(|err| Fault::new("storage_unavailable", format!("Context store collection failed: {err}")))
    }

    fn release_scope(&self, scope: &ContextScope) {
        if let ContextScope::Ephemeral(id) = scope
            && let Some(store) = self.ephemeral.lock().unwrap().remove(id)
        {
            std::thread::spawn(move || {
                let _ = store.disconnect();
            });
        }
    }
}

/// Bounded in-memory snapshot records for a server without a context store directory.
/// Nothing is allocated at startup, and a capture that does not fit only skips the record.
pub struct MemoryContextStore {
    store: Arc<MemoryStore>,
    scopes: Mutex<HashMap<String, u64>>,
}

impl MemoryContextStore {
    pub fn new(limit_bytes: u64) -> Self {
        Self { store: MemoryStore::process(limit_bytes), scopes: Mutex::default() }
    }

    #[cfg(test)]
    fn isolated(limit_bytes: u64) -> Self {
        Self { store: MemoryStore::new(limit_bytes), scopes: Mutex::default() }
    }

    pub fn store(&self) -> &Arc<MemoryStore> {
        &self.store
    }

    fn scope_id(&self, scope: &ContextScope) -> u64 {
        match scope {
            ContextScope::Durable => vesperforge::context_store::memory::SHARED_SCOPE,
            ContextScope::Ephemeral(id) => {
                *self.scopes.lock().unwrap().entry(id.clone()).or_insert_with(|| self.store.open_scope())
            }
        }
    }
}

impl ContextStoreBackend for MemoryContextStore {
    fn contains_tip(&self, scope: &ContextScope, key: &[u8; 32]) -> bool {
        let id = match scope {
            ContextScope::Durable => vesperforge::context_store::memory::SHARED_SCOPE,
            ContextScope::Ephemeral(id) => match self.scopes.lock().unwrap().get(id) {
                Some(&id) => id,
                None => return false,
            },
        };
        self.store.contains(id, BlockKey(*key))
    }

    fn session_scope(&self, scope: &ContextScope) -> Option<CacheScope> {
        Some(CacheScope::memory_scope(self.store.clone(), self.scope_id(scope)))
    }

    fn release_scope(&self, scope: &ContextScope) {
        if let ContextScope::Ephemeral(id) = scope
            && let Some(id) = self.scopes.lock().unwrap().remove(id)
        {
            self.store.release_scope(id);
        }
    }
}

/// Open the snapshot store. A directory keeps disk segments. Without one, a positive
/// `memory_limit_bytes` keeps a bounded memory store and zero keeps no snapshots.
pub fn open_context_store(
    dir: Option<&Path>,
    encrypted_ephemeral: bool,
    memory_limit_bytes: u64,
) -> Result<Arc<dyn ContextStoreBackend>> {
    match dir {
        Some(path) => Ok(Arc::new(NativeContextStore::open(
            path,
            encrypted_ephemeral,
        )?)),
        None if memory_limit_bytes > 0 => Ok(Arc::new(MemoryContextStore::new(memory_limit_bytes))),
        None => Ok(Arc::new(NoContextStore)),
    }
}

// ---------------------------------------------------------------------------
// Text engine adapter (Dialect + ReplaySeg + StreamParser + Grammar + Gumbel).

struct LoadedMeta {
    resident: Memory,
    layout: TextLayout,
    width: usize,
    streaming_weights: StreamingWeights,
    dflash2_loaded: bool,
    has_qwen27_dflash2_nax_qmv: bool,
    has_nax_sdpa: bool,
    has_inkling2_rot4_kv: bool,
}

#[derive(Clone, Copy, Debug)]
struct Inkling2Rot4LaneMemory {
    rot4_base: u64,
    rot4_per_token: u64,
    bf16_delta_per_token: u64,
}

fn apply_inkling2_rot4_budget(
    budget: &mut LaneBudget,
    rot4: Inkling2Rot4LaneMemory,
    prompt_len: usize,
    restored_v2_tokens: usize,
) {
    let unrestored_prompt = prompt_len.saturating_sub(restored_v2_tokens) as u64;
    budget.per_token = rot4.rot4_per_token;
    budget.base = rot4
        .rot4_base
        .saturating_add(unrestored_prompt.saturating_mul(rot4.bf16_delta_per_token));
    budget.growth_peak_per_token = 0;
}

struct ExternalDraftSpec {
    manifest: vesperforge::dflash2::DFlash2Manifest,
    quant: vesperforge::dflash2::DraftQuant,
    target: vesperforge::dflash2::TargetArchSpec,
    budget: vesperforge::dflash2::DraftMemoryBudget,
}

impl ExternalDraftSpec {
    fn lane_base_bytes(&self) -> u64 {
        self.budget
            .ring_kv_bytes_per_stream
            .saturating_add(self.budget.tap_buf_bytes)
    }
}

impl LoadedMeta {
    /// The weights digest of every snapshot key this model writes.
    fn snapshot_weights(&self) -> Option<[u8; 32]> {
        let source = self.layout.source_weight_fingerprint()?;
        Some(self.layout.session_cache_domain(source, Plan::EXACT, false, false).weights())
    }
}

/// Bounded HTTP-side concurrency and in-flight byte gate for image decoding.
struct ImageDecodeGate {
    state: Mutex<(usize, usize)>,
    cv: Condvar,
    max_concurrent: usize,
    max_bytes: usize,
}

impl ImageDecodeGate {
    fn new(max_concurrent: usize, max_bytes: usize) -> Self {
        Self {
            state: Mutex::new((0, 0)),
            cv: Condvar::new(),
            max_concurrent,
            max_bytes,
        }
    }

    fn acquire(&self, bytes: usize) -> ImageDecodePermit<'_> {
        let charge = bytes.min(self.max_bytes);
        let mut guard = self.state.lock().unwrap();
        while guard.0 >= self.max_concurrent
            || (guard.0 > 0 && guard.1.saturating_add(charge) > self.max_bytes)
        {
            guard = self.cv.wait(guard).unwrap();
        }
        guard.0 += 1;
        guard.1 = guard.1.saturating_add(charge);
        ImageDecodePermit { gate: self, charge }
    }
}

struct ImageDecodePermit<'a> {
    gate: &'a ImageDecodeGate,
    charge: usize,
}

impl Drop for ImageDecodePermit<'_> {
    fn drop(&mut self) {
        let mut guard = self.gate.state.lock().unwrap();
        guard.0 = guard.0.saturating_sub(1);
        guard.1 = guard.1.saturating_sub(self.charge);
        self.gate.cv.notify_all();
    }
}

/// Small bounded CPU-side cache so repeated `prepare` entries on the same request never re-decode
/// the same inline base64 payload twice.
struct DecodedInputCache {
    max_entries: usize,
    entries: HashMap<([u8; 32], usize), DecodedImageInput>,
    order: VecDeque<([u8; 32], usize)>,
}

impl DecodedInputCache {
    fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get(&self, key: &([u8; 32], usize)) -> Option<DecodedImageInput> {
        self.entries.get(key).cloned()
    }

    fn insert(&mut self, key: ([u8; 32], usize), value: DecodedImageInput) {
        if self.entries.contains_key(&key) {
            return;
        }
        while self.entries.len() >= self.max_entries {
            if let Some(evict) = self.order.pop_front() {
                self.entries.remove(&evict);
            } else {
                break;
            }
        }
        self.entries.insert(key, value);
        self.order.push_back(key);
    }
}

const MAX_IMAGE_TOKENS_LOW: usize = 512;
const MAX_IMAGE_TOKENS_DEFAULT: usize = 1_280;
const MAX_VIDEO_FRAMES: usize = 32;
const MAX_VIDEO_TOTAL_BASE64_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_VIDEO_FPS: f64 = 24.0;
const MAX_VIDEO_TOKENS_PER_PAIR_LOW: usize = 128;
const MAX_VIDEO_TOKENS_PER_PAIR_DEFAULT: usize = 256;
const MAX_VIDEO_TOKENS_TOTAL: usize = 4_096;
const MAX_REQUEST_VISUAL_TOKENS: usize = 16_384;

fn prompt_fingerprint(tokens: &[u32]) -> (u64, u64) {
    let mut h1 = 0xcbf2_9ce4_8422_2325_u64 ^ (tokens.len() as u64);
    let mut h2 = 0x9e37_79b9_7f4a_7c15_u64.wrapping_mul((tokens.len() as u64).wrapping_add(1));
    for &tok in tokens {
        let v = u64::from(tok);
        h1 = (h1 ^ v).wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2.rotate_left(13).wrapping_add(v.wrapping_mul(0x517c_c1b7_2722_0a95));
    }
    (h1, h2)
}

struct CachedProbeChains {
    token: u64,
    loaded_gen: u64,
    mode: PrecisionMode,
    plan: Plan,
    mtp: bool,
    prompt_len: usize,
    prompt_fingerprint: (u64, u64),
    canonical: Domain,
    ragged: Domain,
    canonical_chain: BlockChain,
    ragged_chain: BlockChain,
}

#[derive(Default)]
struct ProbeChainCache {
    next_token: u64,
    entries: HashMap<usize, CachedProbeChains>,
}

struct ProbeCacheGuard {
    cache: Arc<Mutex<ProbeChainCache>>,
    key: usize,
    token: u64,
}

impl Drop for ProbeCacheGuard {
    fn drop(&mut self) {
        let mut cache = self.cache.lock().unwrap();
        if cache.entries.get(&self.key).is_some_and(|entry| entry.token == self.token) {
            cache.entries.remove(&self.key);
        }
    }
}

pub struct NativeText {
    config: TextModelConfig,
    revision: u64,
    checkpoint: PathBuf,
    /// Where the weight fingerprint keeps its digest cache.
    digest_cache: Option<PathBuf>,
    convert_options: vesperforge::quant_convert::Options,
    model: Model,
    chat: Arc<Chat>,
    dialect: Option<Dialect>,
    vision_spec: Option<Arc<VisionSpec>>,
    /// Whether this checkpoint supports multimodal input.
    vision_active: Arc<AtomicBool>,
    vision_resident_bytes: Arc<AtomicU64>,
    decode_gate: Arc<ImageDecodeGate>,
    decoded_cache: Arc<Mutex<DecodedInputCache>>,
    probe_cache: Arc<Mutex<ProbeChainCache>>,
    vocab: OnceLock<Arc<Vocabulary>>,
    vocab_size: usize,
    lane_base_bytes: u64,
    lane_bytes_per_token: u64,
    lane_growth_peak_per_token: u64,
    qsa_paged_lane_memory: Option<load_policy::QsaPagedLaneMemory>,
    deepseek41_lane_memory: Option<load_policy::DeepSeek41LaneMemory>,
    deepseek41_prefill_streams: usize,
    deepseek41_shared_cone_bytes: u64,
    /// Peak memory of prefill steps above the lane peaks, charged once for the model.
    deepseek41_step_surplus_bytes: u64,
    deepseek41_dspark: bool,
    inkling2_mtp: Option<bool>,
    inkling2_plain_lane_memory: Option<(u64, u64)>,
    inkling2_rot4_lane_memory: Option<Inkling2Rot4LaneMemory>,
    inkling2_rot4_plain_lane_memory: Option<Inkling2Rot4LaneMemory>,
    host_cache_bytes: u64,
    lane_reserve_tokens: u64,
    precision: PrecisionMode,
    policy_cap_bytes: Option<u64>,
    metal_cap_bytes: Option<u64>,
    startup_wired_cap: Option<u64>,
    startup_streamed_tables: bool,
    checkpoint_bytes: u64,
    vision_cold_bytes: u64,
    startup_memory: Memory,
    #[cfg(test)]
    device_limits: Option<[u64; 4]>,
    streamable_table_bytes: u64,
    draft: Option<ExternalDraftSpec>,
    /// Per-load generation metadata cleared on L2 unload so reloaded checkpoints replace it cleanly.
    loaded: Arc<RwLock<(u64, Option<LoadedMeta>)>>,
}

pub struct NoText;
pub struct NoImages;

impl TextEngineBackend for NoText {
    fn models(&self) -> Vec<Model> {
        Vec::new()
    }
    fn prepare(&self, _: TextRequest) -> Result<PreparedText> {
        Err(unavailable())
    }
}

/// Multi-model native text catalog and device loader backed by `[models.<id>]`.
pub struct NativeMultiText {
    models: RwLock<BTreeMap<String, Arc<NativeText>>>,
    wired_limit: Option<u64>,
    cache_limit: Option<u64>,
    max_active_lanes: usize,
}

impl NativeMultiText {
    pub fn new(
        models: BTreeMap<String, Arc<NativeText>>,
        wired_limit: Option<u64>,
        cache_limit: Option<u64>,
        max_active_lanes: usize,
    ) -> Self {
        Self {
            models: RwLock::new(models),
            wired_limit,
            cache_limit,
            max_active_lanes,
        }
    }

    pub fn get(&self, id: &str) -> Option<Arc<NativeText>> {
        self.models.read().unwrap().get(id).cloned()
    }

    fn refresh_spec_with_host(
        &self, spec: &mut ModelSpec, budget: &DualGateBudget,
        hardware_limits: impl Fn() -> Option<[u64; 4]>,
    ) -> Result<()> {
        let current = self.get(&spec.id).ok_or_else(unavailable)?;
        let mut next = NativeText::load_with_host(
            current.config.clone(),
            Some(budget.policy_cap_bytes),
            Some(budget.metal_cap_bytes),
            self.max_active_lanes,
            self.cache_limit,
            hardware_limits,
        )?;
        if spec
            .disk_fingerprint
            .as_ref()
            .is_some_and(|fp| fp.has_changed())
        {
            return Err(unavailable());
        }
        next.revision = current.revision + 1;
        next.apply_preflight(spec);
        self.models
            .write()
            .unwrap()
            .insert(spec.id.clone(), Arc::new(next));
        Ok(())
    }
}

impl TextEngineBackend for NativeMultiText {
    fn models(&self) -> Vec<Model> {
        self.models
            .read()
            .unwrap()
            .values()
            .flat_map(|model| model.models())
            .collect()
    }

    fn input_modalities(&self, model_id: &str) -> Vec<&'static str> {
        self.get(model_id)
            .map_or_else(|| vec!["text"], |model| model.input_modalities(model_id))
    }

    fn resident_memory(&self, model_id: &str) -> (Memory, &'static str) {
        self.get(model_id).map_or((Memory::default(), "estimated"), |model| {
            <NativeText as TextEngineBackend>::resident_memory(&model, model_id)
        })
    }

    fn supports_numeric_reasoning_effort(&self, model_id: &str) -> bool {
        self.get(model_id).is_some_and(|model| model.supports_numeric_reasoning_effort(model_id))
    }

    fn generation_defaults(&self, model_id: &str) -> GenerationDefaults {
        self.get(model_id)
            .map_or_else(GenerationDefaults::default, |model| {
                model.generation_defaults(model_id)
            })
    }

    fn default_precision(&self, model_id: &str) -> PrecisionMode {
        self.get(model_id)
            .map_or(PrecisionMode::Auto, |model| model.default_precision(model_id))
    }

    fn checkpoint_revision(&self, model_id: &str) -> Option<u64> {
        self.get(model_id).map(|model| model.revision)
    }

    fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
        self.prepare_retained(&request)
    }

    fn prepare_retained(&self, request: &TextRequest) -> Result<PreparedText> {
        let Some(model) = self.get(&request.model.id) else {
            return Err(Fault::new(
                "model_not_found",
                format!("Text model `{}` is unavailable", request.model.id),
            ));
        };
        model.prepare_retained(request)
    }

    fn finalize_loaded(
        &self,
        model_id: &str,
        scope: &ContextScope,
        context_store: &dyn ContextStoreBackend,
        prepared: &mut PreparedText,
    ) -> Result<()> {
        let Some(model) = self.get(model_id) else {
            return Err(Fault::new(
                "model_not_found",
                format!("Text model `{model_id}` is unavailable"),
            ));
        };
        model.finalize_loaded(model_id, scope, context_store, prepared)
    }

    fn probe_cache(&self, request: &TextRequest) -> Result<CacheProbe> {
        self.get(&request.model.id)
            .ok_or_else(|| Fault::new(
                "model_not_found",
                format!("Text model `{}` is unavailable", request.model.id),
            ))?
            .probe_cache(request)
    }
}

struct NativeTextLoader {
    model: Arc<NativeText>,
    loaded_bytes: Arc<AtomicU64>,
    device: std::pin::Pin<Box<dyn std::future::Future<Output = Result<Box<dyn Device>>>>>,
}

impl crate::coordinator::ShardLoader for NativeTextLoader {
    fn advance(&mut self) -> Result<crate::coordinator::LoadStep> {
        use crate::coordinator::LoadStep;
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        let (step, waiting_io) =
            vesperforge::text::poll_load_io(|| self.device.as_mut().poll(&mut context));
        match step {
            std::task::Poll::Pending => {
                let budget = self.model.checkpoint_bytes;
                let bytes = self.loaded_bytes.load(Ordering::Relaxed).min(budget);
                let pct = (u128::from(bytes) * 100).div_ceil(u128::from(budget)).min(99) as u8;
                Ok(if waiting_io { LoadStep::WaitingIo(pct) } else { LoadStep::Progress(pct) })
            }
            std::task::Poll::Ready(device) => {
                let device = device?;
                let resident = self.model.resident_memory();
                Ok(LoadStep::Ready {
                    device,
                    resident_wired: resident.wired,
                    resident_peak: resident.peak,
                })
            }
        }
    }
}

impl crate::coordinator::ModelLoader for NativeMultiText {
    fn refresh_spec(&self, spec: &mut ModelSpec, budget: &DualGateBudget) -> Result<()> {
        self.refresh_spec_with_host(spec, budget, vesperforge::bench_memory::wired_limits)
    }

    fn start_load(
        &self,
        spec: &crate::registry::ModelSpec,
    ) -> Result<Box<dyn crate::coordinator::ShardLoader>> {
        let Some(model) = self.get(&spec.id) else {
            return Err(Fault::new(
                "model_not_found",
                format!("Text model `{}` is unavailable", spec.id),
            ));
        };
        let (wired, cache, lanes) = (self.wired_limit, self.cache_limit, self.max_active_lanes);
        let loading = model.clone();
        let loaded_bytes = Arc::new(AtomicU64::new(0));
        let progress = loaded_bytes.clone();
        let device = Box::pin(async move {
            loading.start_device_steps(wired, cache, lanes, &progress, true).await
        });
        Ok(Box::new(NativeTextLoader { model, device, loaded_bytes }))
    }
}

impl ImageEngineBackend for NoImages {
    fn available(&self) -> bool {
        false
    }
    fn prepare(&self, _: ImageJob) -> Result<Prepared<dyn ImageRun>> {
        Err(Fault::new(
            "unsupported_backend",
            "No fence-capable image backend is configured",
        ))
    }
}

/// The model keeps failing until a restart loads the checkpoint again.
pub(crate) fn weights_changed(error: &TextError) -> Fault {
    Fault::new("device_unavailable", error.to_string())
}

fn unavailable() -> Fault {
    Fault::new(
        "device_unavailable",
        "The checkpoint could not be initialized or evaluated",
    )
}

fn unsupported(message: &str) -> Fault {
    Fault::new("unsupported_backend", message)
}

/// Precision plan of one lane. It keys on the full prompt plus generation budget that admission
/// reserves for the lane, the same cell the batch CLI checks.
fn supports_greedy_constrained_spec(
    kind: vesperforge::precision::ModelKind,
    spec: &vesperforge::protocol::SamplingSpec,
) -> bool {
    spec.temperature.is_finite()
        && spec.temperature == 0.0
        && spec.presence_penalty == 0.0
        && matches!(
            kind,
            vesperforge::precision::ModelKind::Qwen27
                | vesperforge::precision::ModelKind::Qwen4Moe35B
                | vesperforge::precision::ModelKind::FlashNext
        )
}

fn supports_sampled_mtp_spec(
    kind: vesperforge::precision::ModelKind,
    mode: PrecisionMode,
    spec: &vesperforge::protocol::SamplingSpec,
) -> bool {
    mode.allows_certified_defaults()
        && spec.temperature.is_finite()
        && spec.temperature > 0.0
        && spec.presence_penalty.is_finite()
        && matches!(
            kind,
            vesperforge::precision::ModelKind::Qwen27
                | vesperforge::precision::ModelKind::Qwen4Moe35B
                | vesperforge::precision::ModelKind::FlashNext
                | vesperforge::precision::ModelKind::Glm53
        )
}

fn request_lane_plan(
    kind: precision::ModelKind,
    mode: PrecisionMode,
    budget: &LaneBudget,
    width: usize,
    greedy: bool,
) -> Result<Plan> {
    let context = budget.max_tokens as usize;
    let plan = text_engine::try_lane_plan(kind, mode, context, if greedy { width } else { 1 })
        .map_err(crate::text_api::invalid)?;
    Ok(if greedy { plan } else { plan.for_sampled_decode() })
}

#[allow(clippy::too_many_arguments)]
fn select_lane_plan(
    kind: precision::ModelKind,
    mtp_loaded: bool,
    mode: PrecisionMode,
    width: usize,
    budget: &LaneBudget,
    greedy: bool,
    sampled_mtp: bool,
    has_media: bool,
    (dflash2_loaded, has_qwen27_dflash2_nax_qmv, has_nax_sdpa, has_inkling2_rot4_kv): (
        bool,
        bool,
        bool,
        bool,
    ),
) -> Result<(Plan, bool, bool)> {
    if has_media {
        return Ok((Plan::EXACT, false, false));
    }
    if dflash2_loaded && greedy {
        let context = budget.max_tokens as usize;
        let mut plan = vesperforge::precision::try_resolve_for_draft(
            mode,
            kind,
            context,
            1,
            true,
        )
        .map_err(crate::text_api::invalid)?;
        let explicit_bits = if mode == PrecisionMode::Exact {
            Plan::EXACT
        } else {
            vesperforge::precision::candidate_plan_override()
                .map_err(crate::text_api::invalid)?
                .unwrap_or(Plan::EXACT)
        };
        if plan.contains(Plan::C_VERIFY_NAX_QMV) {
            if !plan.allows_single_dflash2(kind) {
                return Err(crate::text_api::invalid(format!(
                    "external DFlash2 does not support precision plan {plan:?} for {kind:?}"
                )));
            }
            plan = vesperforge::precision::admit_dflash2_nax_with_explicit(
                plan,
                explicit_bits,
                (1, false, false),
                || has_qwen27_dflash2_nax_qmv,
                || has_nax_sdpa,
            )
            .map_err(crate::text_api::invalid)?;
        } else if !plan.allows_dflash2(kind) {
            return Err(crate::text_api::invalid(format!(
                "external DFlash2 does not support precision plan {plan:?} for {kind:?}"
            )));
        } else if plan.contains(Plan::C_VERIFY_NAX_SDPA) && !has_nax_sdpa {
            plan = plan.without(Plan::C_VERIFY_NAX_SDPA);
        }
        return Ok((plan, false, true));
    }
    let mut plan = request_lane_plan(kind, mode, budget, width, greedy)?;
    if dflash2_loaded && plan.contains(Plan::K_INKLING2_ROT4_KV) {
        return Err(crate::text_api::invalid(format!(
            "external DFlash2 does not support precision plan {plan:?} for {kind:?}"
        )));
    }
    plan = plan.admit_inkling2_rot4_kv(kind, has_inkling2_rot4_kv);
    let mtp = !dflash2_loaded
        && !matches!(
            kind,
            vesperforge::precision::ModelKind::Inkling2
                | vesperforge::precision::ModelKind::Ernie55
                | vesperforge::precision::ModelKind::NemoChonk
        )
        && text_engine::session_mtp(kind, mtp_loaded, plan, greedy || sampled_mtp);
    Ok((plan, mtp, false))
}

/// Bind a QSA live-paged lane budget and execution policy when all 6 gating conditions hold.
/// Returns the original monolithic budget with `QsaPagingPolicy::Disabled` otherwise so the
/// device never silently opens a paged pool on a monolithic grant.
fn select_qsa_paged_budget(
    budget: LaneBudget,
    geometry: Option<load_policy::QsaPagedLaneMemory>,
    has_media: bool,
    scope: Option<&vesperforge::session_cache::CacheScope>,
    prompt_tokens: u64,
    chunk_rows: usize,
) -> (LaneBudget, QsaPagingPolicy) {
    let env_disabled = std::env::var("VESPERFORGE_QSA_PAGED").as_deref() == Ok("0");
    let pool_pages = geometry.map_or(0, |g| qsa_serve_required_pool_pages(g.full_layers, chunk_rows));
    select_qsa_paged_budget_with(
        budget,
        geometry,
        has_media,
        env_disabled,
        scope,
        prompt_tokens,
        pool_pages,
        |scope, bytes| scope.should_use_paged_prefill(bytes),
    )
}

#[allow(clippy::too_many_arguments)]
fn select_qsa_paged_budget_with(
    budget: LaneBudget,
    geometry: Option<load_policy::QsaPagedLaneMemory>,
    has_media: bool,
    env_disabled: bool,
    scope: Option<&vesperforge::session_cache::CacheScope>,
    prompt_tokens: u64,
    pool_pages: usize,
    should_use_paged: impl FnOnce(&vesperforge::session_cache::CacheScope, u64) -> bool,
) -> (LaneBudget, QsaPagingPolicy) {
    let Some(geometry) = geometry else {
        return (budget, QsaPagingPolicy::Disabled);
    };
    if has_media || env_disabled || pool_pages == 0 || prompt_tokens < SNAPSHOT_BLOCK as u64 {
        return (budget, QsaPagingPolicy::Disabled);
    }
    let Some(scope) = scope.filter(|scope| scope.can_persist_cold_blocks()) else {
        return (budget, QsaPagingPolicy::Disabled);
    };
    let projected_cold_kv_bytes =
        qsa_projected_cold_kv_bytes(geometry.full_layers, prompt_tokens as usize);
    if projected_cold_kv_bytes == 0 || !should_use_paged(scope, projected_cold_kv_bytes) {
        return (budget, QsaPagingPolicy::Disabled);
    }
    let initial_reserve = budget.reserve(prompt_tokens);
    let paged_budget = LaneBudget {
        qsa_paged: Some(QsaPagedBudget {
            geometry,
            pool_pages,
            prompt_tokens,
        }),
        ..budget
    };
    let (Some(paged_mem), Some(mono_mem)) = (
        paged_budget.memory(initial_reserve),
        budget.memory(initial_reserve),
    ) else {
        return (budget, QsaPagingPolicy::Disabled);
    };
    if paged_mem.wired < mono_mem.wired && paged_mem.peak < mono_mem.peak {
        (paged_budget, QsaPagingPolicy::Required { pages: pool_pages })
    } else {
        (budget, QsaPagingPolicy::Disabled)
    }
}

#[cfg(test)]
fn budget_of(max_tokens: u64) -> LaneBudget {
    LaneBudget {
        base: 0,
        per_token: 0,
        step_tokens: 0,
        max_tokens,
        growth_peak_per_token: 0,
        deepseek41: None,
        qsa_paged: None,
    }
}

#[test]
fn request_lane_plan_applies_readout_width_and_candidate_errors() {
    use precision::ModelKind::*;

    let candidate = precision::candidate_plan_override();
    let budget = budget_of(8192);
    for model in [Qwen27, Qwen4Moe35B, FlashNext] {
        for (greedy, width) in [(true, 1), (true, 2), (true, 3), (true, 4), (true, 5), (false, 4)] {
            let default_plan = match (model, greedy, width) {
                (Qwen27, true, 1) => Plan::C_VERIFY_NAX_SDPA,
                (Qwen27, true, 2..=4) => Plan::C_VERIFY_NAX_QMV | Plan::C_VERIFY_NAX_SDPA,
                (Qwen4Moe35B, true, 2..=4) => Plan::C_VERIFY_NAX_QMV,
                _ => Plan::EXACT,
            };
            let result = request_lane_plan(model, PrecisionMode::Auto, &budget, width, greedy);
            match &candidate {
                Ok(plan) => {
                    let expected = match plan {
                        Some(extra) => default_plan | *extra,
                        None => default_plan,
                    };
                    let expected = if greedy { expected } else { expected.for_sampled_decode() };
                    assert_eq!(result.unwrap(), expected, "{model:?} width {width} greedy {greedy}");
                }
                Err(message) => {
                    let fault = result.unwrap_err();
                    assert_eq!(fault.code, "invalid_request");
                    assert_eq!(&fault.message, message);
                }
            }
            assert_eq!(request_lane_plan(model, PrecisionMode::Exact, &budget, width, greedy).unwrap(), Plan::EXACT);
        }
    }
}

fn text_load_width(lanes: usize, deepseek41: bool) -> usize {
    let max_width = if deepseek41 {
        vesperforge::scheduler::decode_width(precision::ModelKind::DeepSeek41)
    } else {
        text_engine::MAX_BATCH
    };
    lanes.clamp(1, max_width)
}

impl NativeText {
    pub fn load(config: TextModelConfig) -> Result<Self> {
        Self::load_with_limits(config, None, None, 1)
    }

    pub fn load_with_limits(
        config: TextModelConfig,
        policy_cap_bytes: Option<u64>,
        metal_cap_bytes: Option<u64>,
        lanes: usize,
    ) -> Result<Self> {
        Self::load_with_cache_limit(config, policy_cap_bytes, metal_cap_bytes, lanes, None)
    }

    pub(crate) fn load_with_cache_limit(
        config: TextModelConfig, policy_cap_bytes: Option<u64>, metal_cap_bytes: Option<u64>,
        lanes: usize, mlx_cache_limit_bytes: Option<u64>,
    ) -> Result<Self> {
        Self::load_with_host(
            config, policy_cap_bytes, metal_cap_bytes, lanes, mlx_cache_limit_bytes,
            vesperforge::bench_memory::wired_limits,
        )
    }

    fn load_with_host(
        config: TextModelConfig,
        policy_cap_bytes: Option<u64>,
        metal_cap_bytes: Option<u64>,
        lanes: usize,
        mlx_cache_limit_bytes: Option<u64>,
        hardware_limits: impl Fn() -> Option<[u64; 4]>,
    ) -> Result<Self> {
        if config.id.is_empty()
            || config.lane_base_bytes == Some(0)
            || config.lane_bytes_per_token == Some(0)
            || config.lane_reserve_tokens < 2
        {
            return Err(Fault::new(
                "invalid_config",
                "A model ID, nonzero lane estimates and a lane reserve of two or more tokens are required",
            ));
        }
        // Registry admission uses configured and device caps. Device load checks live headroom.
        let static_limits = |[recommended, _, _, override_limit]: [u64; 4]| {
            [recommended, u64::MAX, 1, override_limit]
        };
        let target = match config.convert_target.as_deref() {
            None => vesperforge::quant_convert::Target::Auto,
            Some(target) => target
                .parse()
                .map_err(|error: String| Fault::new("invalid_config", &error))?,
        };
        let convert_options = vesperforge::quant_convert::Options {
            target,
            cache: config.quant_cache_dir.clone(),
        };
        let checkpoint = config
            .checkpoint
            .canonicalize()
            .map_err(|_| unavailable())?;
        let draft = if let Some(draft_dir) = &config.draft_model {
            let draft_dir = draft_dir.canonicalize().map_err(|err| {
                Fault::new(
                    "invalid_config",
                    format!("Cannot open draft_model {}: {err}", draft_dir.display()),
                )
            })?;
            let (_, target) = TextModel::probe_dflash2_target(&checkpoint)
                .map_err(|err| Fault::new("invalid_config", err.to_string()))?;
            let manifest = vesperforge::dflash2::load_and_validate_manifest(&draft_dir, false)
                .map_err(|err| Fault::new("invalid_config", err))?;
            vesperforge::dflash2::check_target_compatibility(&manifest.config, &target)
                .map_err(|err| Fault::new("invalid_config", err))?;
            let quant = config.draft_quant.unwrap_or(vesperforge::dflash2::DraftQuant::Q4);
            let budget = vesperforge::dflash2::estimate_memory_budget(&manifest.config, quant)
                .map_err(|err| Fault::new("invalid_config", err))?;
            Some(ExternalDraftSpec { manifest, quant, target, budget })
        } else {
            if config.draft_quant.is_some() {
                return Err(Fault::new(
                    "invalid_config",
                    "draft_quant requires draft_model",
                ));
            }
            None
        };
        let draft_weights_bytes = draft.as_ref().map_or(0, |d| d.budget.weights_bytes);
        let draft_lane_base_bytes = draft.as_ref().map_or(0, ExternalDraftSpec::lane_base_bytes);
        let gguf = gguf::is_gguf(&checkpoint)
            .then(|| gguf::Checkpoint::open(&checkpoint))
            .transpose()
            .map_err(|error| {
                eprintln!("GGUF initialization failed: {error}");
                unavailable()
            })?;
        let raw: Value = match &gguf {
            Some(gguf) => gguf.config().map_err(|error| {
                eprintln!("GGUF configuration failed: {error}");
                unavailable()
            })?,
            None => std::fs::read(checkpoint.join("config.json"))
                .or_else(|_| std::fs::read(checkpoint.join("params.json")))
                .ok()
                .and_then(|data| serde_json::from_slice(&data).ok())
                .ok_or_else(unavailable)?,
        };
        let nemochonk = if gguf.is_none() && Checkpoint::probe(&checkpoint).nemochonk {
            Some(
                vesperforge::nemochonk_loader::NemoChonkManifest::inspect(&checkpoint)
                    .map_err(|err| Fault::new("invalid_config", &err.to_string()))?,
            )
        } else {
            None
        };
        let ernie55 = if vesperforge::ernie55_loader::Ernie55Config::recognizes(&raw) {
            Some(vesperforge::ernie55_loader::Ernie55Manifest::inspect(&checkpoint)
                .map_err(|err| Fault::new("invalid_config", &err))?)
        } else {
            None
        };
        let inkling2 = if vesperforge::inkling2_loader::Inkling2Config::recognizes(&raw) {
            Some(vesperforge::inkling2_loader::Inkling2Manifest::inspect(&checkpoint)
                .map_err(|err| Fault::new("invalid_config", &err))?)
        } else {
            None
        };
        let (max_position_embeddings, vocab_size) = if let Some(manifest) = &nemochonk {
            (manifest.params.max_position_embeddings as u64, manifest.params.vocab_size)
        } else if let Some(manifest) = &ernie55 {
            (manifest.config.max_position_embeddings as u64, manifest.config.vocab_size)
        } else if let Some(manifest) = &inkling2 {
            (manifest.config.text_config.model_max_length as u64, manifest.config.text_config.unpadded_vocab_size)
        } else {
            let context = raw["text_config"]["max_position_embeddings"]
                .as_u64().or_else(|| raw["max_position_embeddings"].as_u64())
                .filter(|&n| n > 0).ok_or_else(unavailable)?;
            let vocab = raw["text_config"]["vocab_size"]
                .as_u64().or_else(|| raw["vocab_size"].as_u64())
                .filter(|&n| n > 0).unwrap_or(262_144) as usize;
            (context, vocab)
        };
        let chat = match &gguf {
            Some(gguf) => Chat::from_gguf(&checkpoint, gguf),
            None => Chat::load(&checkpoint),
        };
        let chat = Arc::new(chat.map_err(|error| {
            eprintln!("Tokenizer initialization failed: {error}");
            unavailable()
        })?);
        let dialect = [raw["text_config"]["model_type"].as_str(), raw["model_type"].as_str()]
            .into_iter()
            .flatten()
            .find_map(DialectKind::from_model_type)
            .or_else(|| DialectKind::detect(raw["text_config"]["model_type"].as_str(), chat.template_source()))
            .or_else(|| chat.dialect_kind())
            .and_then(|kind| {
                let ids = ControlIds::resolve(
                    kind,
                    |token| chat.tokenizer.token_to_id(token),
                    &chat.eos_token_ids,
                )
                .ok()?;
                Dialect::new(kind, ids).ok()
            });
        let kind = gguf.as_ref().map_or_else(|| Checkpoint::probe(&checkpoint), Checkpoint::from_gguf);
        let policy = load_policy::resolve_for_host(
            &LoadPolicyInput::serve_with_options(config.precision, draft.is_some()),
            &kind,
            &EnvKnobs::from_env(),
            vesperforge::text::host_memory_bytes().unwrap_or(0),
        );
        if nemochonk.is_some() && dialect.as_ref().is_none_or(|dialect| dialect.kind != DialectKind::Mistral5) {
            return Err(Fault::new("invalid_config", "NemoChonk tokenizer lacks its chat control tokens"));
        }
        if ernie55.is_some() && dialect.as_ref().is_none_or(|dialect| dialect.kind != DialectKind::Ernie55) {
            return Err(Fault::new("invalid_config", "ERNIE 5.5 tokenizer lacks its chat control tokens"));
        }
        if inkling2.is_some() && dialect.as_ref().is_none_or(|dialect| dialect.kind != DialectKind::Inkling2) {
            return Err(Fault::new("invalid_config", "Inkling 2 tokenizer lacks its chat control tokens"));
        }
        let vision_spec = gguf
            .is_none()
            .then(|| {
                VisionSpec::load(&checkpoint)
                    .ok()
                    .filter(|spec| {
                        matches!(
                            spec.flavor(),
                            VisionFlavor::Qwen
                                | VisionFlavor::Bailing
                                | VisionFlavor::Inkling2
                                | VisionFlavor::DeepSeek41
                        )
                    })
                    .map(|spec| Arc::new(spec.pin_shard_identities()))
            })
            .flatten();
        let mut dialect = dialect;
        if let (Some(spec), Some(d)) = (&vision_spec, dialect.as_mut()) {
            let v = spec.vision_control_tokens();
            if spec.flavor() == VisionFlavor::Inkling2 {
                let content_image = d.ids.inkling2.as_ref().and_then(|i| i.image).unwrap_or(0);
                let end_message = d.ids.turn_end.unwrap_or(0);
                d.ids.vision = Some(dialect::VisionControlIds {
                    vision_start: content_image,
                    vision_end: end_message,
                    image_pad: v.image_pad,
                    video_start: content_image,
                    video_end: end_message,
                    video_pad: v.video_pad,
                });
            } else {
                d.ids.vision = Some(dialect::VisionControlIds {
                    vision_start: v.vision_start,
                    vision_end: v.vision_end,
                    image_pad: v.image_pad,
                    video_start: v.video_start,
                    video_end: v.video_end,
                    video_pad: v.video_pad,
                });
            }
        }
        let inkling2_budget = inkling2.as_ref().map(|manifest| {
            let limits = hardware_limits().ok_or_else(unavailable)?;
            let cap = policy_cap_bytes.into_iter().chain(metal_cap_bytes).min();
            load_policy::inkling2_preflight_with_extras(
                manifest,
                0,
                draft_weights_bytes,
                draft_lane_base_bytes,
                lanes.clamp(1, text_engine::MAX_BATCH),
                matches!(policy.load, load_policy::ModelLoad::Mtp),
                limits,
                cap,
                load_policy::resolve_serve_cache_limit(&kind, mlx_cache_limit_bytes, &policy)
                    .unwrap_or(load_policy::TEXT_CACHE_LIMIT_BYTES),
            )
            .map_err(|err| Fault::new("invalid_config", &err.to_string()))
        }).transpose()?;
        let bailing = if vesperforge::bailing_loader::BailingConfig::recognizes(&raw) {
            let mut manifest = vesperforge::bailing_loader::BailingManifest::inspect(
                &checkpoint, matches!(policy.load, load_policy::ModelLoad::Mtp),
            ).map_err(|error| {
                eprintln!("Checkpoint resident weight estimation failed: {error}");
                unavailable()
            })?;
            manifest.config.apply_runtime_context(0).map_err(|err| Fault::new("invalid_config", &err))?;
            Some(manifest)
        } else {
            None
        };
        let max_position_embeddings = bailing.as_ref().map_or(max_position_embeddings,
            |manifest| manifest.config.max_position_embeddings as u64);
        let deepseek41 = vesperforge::deepseek41_loader::DeepSeek41Config::recognizes(&raw);
        let streams = text_load_width(lanes, deepseek41);
        let (deepseek, deepseek41_lane_memory, deepseek41_shared_cone_bytes) = if deepseek41 {
            let mut manifest = vesperforge::deepseek41_loader::DeepSeek41Manifest::inspect(
                &checkpoint, load_policy::deepseek41_dspark_enabled_env(),
            ).map_err(|error| {
                eprintln!("Checkpoint resident weight estimation failed: {error}");
                unavailable()
            })?;
            let memory = load_policy::deepseek41_lane_memory_for_manifest(
                &manifest, load_policy::deepseek41_cone_enabled(), streams,
            );
            let shared_cone = if streams > text_engine::MAX_BATCH {
                memory.prefill_cone_bytes(streams)
            } else {
                0
            };
            if policy_cap_bytes.is_some_and(|cap| cap < shared_cone) {
                manifest.drop_mtp();
            } else {
                load_policy::select_deepseek41_dspark(
                    &mut manifest,
                    hardware_limits().map(static_limits),
                    streams,
                    policy_cap_bytes.map(|cap| cap - shared_cone),
                    metal_cap_bytes,
                );
            }
            (Some(manifest), Some(memory), shared_cone)
        } else {
            (None, None, 0)
        };
        let vision_cold_bytes = vision_spec.as_ref().map_or(0, |spec| match spec.flavor() {
            VisionFlavor::Inkling2 => inkling2.as_ref().map_or(0, |manifest| manifest.vision_bytes()),
            VisionFlavor::DeepSeek41 => deepseek.as_ref().map_or(0, |manifest| manifest.vision_bytes()),
            VisionFlavor::Bailing => bailing.as_ref().map_or(0, |manifest| manifest.vision_bytes()),
            VisionFlavor::Qwen => spec.qwen_weight_bytes().unwrap_or(0),
            VisionFlavor::Glm => 0,
        });
        let ernie55_mtp = ernie55.is_some() && matches!(policy.load, load_policy::ModelLoad::Mtp);
        let mut planned_mtp = vesperforge::text::resolves_mtp(&checkpoint, &raw, policy.load, gguf.as_ref());
        let mut direct_conversion = false;
        let checkpoint_bytes = if let Some(budget) = inkling2_budget {
            budget.resident_bytes + if budget.streamed_embedding { inkling2.as_ref().unwrap().embed_table_bytes() } else { 0 }
        } else {
            (if let Some(manifest) = &nemochonk {
                manifest.resident_weight_bytes()
            } else if ernie55.is_some() {
                load_policy::ernie55_weight_bytes(ernie55_mtp)
            } else if let Some(manifest) = &bailing {
                manifest.resident_bytes()
            } else if let Some(manifest) = &deepseek {
                manifest.device_projection_bytes(false, false, 0)
            } else if let Some(gguf) = &gguf {
                let mut load = policy.load;
                loop {
                    match gguf.resident_bytes_for(planned_mtp) {
                        Ok(bytes) => break bytes,
                        Err(error) => match load.degrade() {
                            Some(next) => {
                                load = next;
                                planned_mtp = vesperforge::text::resolves_mtp(&checkpoint, &raw, load, Some(gguf));
                            }
                            None => {
                                eprintln!("GGUF resident weight estimation failed: {error}");
                                return Err(unavailable());
                            }
                        },
                    }
                }
            } else {
                let host = vesperforge::text::host_memory_bytes().unwrap_or(0);
                let accepts = vesperforge::text::checkpoint_accepts(&raw, planned_mtp);
                match vesperforge::quant_convert::estimated_resident_bytes(
                    &checkpoint,
                    &raw,
                    &*accepts,
                    target,
                    host,
                ) {
                    Ok(Some(bytes)) => {
                        direct_conversion = true;
                        bytes
                    }
                    Ok(None) => vesperforge::text::safetensors_checkpoint_bytes(&checkpoint, &raw, &*accepts)
                        .map_err(|error| {
                            eprintln!("Checkpoint resident weight estimation failed: {error}");
                            unavailable()
                        })?,
                    Err(error) => {
                        eprintln!("Checkpoint conversion size estimation failed: {error}");
                        return Err(unavailable());
                    }
                }
            })
            .saturating_add(draft_weights_bytes)
        };
        if checkpoint_bytes == 0 {
            return Err(unavailable());
        }
        let specialized_embed = deepseek.as_ref().map(|m| m.embed_table_bytes())
            .or_else(|| inkling2.as_ref().map(|m| m.embed_table_bytes()))
            .or_else(|| nemochonk.as_ref().map(|m| m.embed_table_bytes()))
            .or_else(|| ernie55.as_ref().map(|_| load_policy::ERNIE55_EMBED_BYTES))
            .or_else(|| bailing.as_ref().map(|m| m.embed_table_bytes()));
        let streamable_table_bytes = if direct_conversion {
            0
        } else if let Some(bytes) = specialized_embed {
            load_policy::eligible_embed_bytes(bytes)
        } else {
            vesperforge::text::streamable_table_bytes(&checkpoint).min(checkpoint_bytes)
        };
        let (base, per_token) = load_policy::text_lane_memory(&raw, planned_mtp).unwrap_or_else(|| {
            (crate::config::default_lane_base_bytes(), crate::config::default_lane_bytes_per_token())
        });
        let (lane_base_bytes, lane_bytes_per_token) = deepseek41_lane_memory.map_or(
            (config.lane_base_bytes.unwrap_or(base), config.lane_bytes_per_token.unwrap_or(per_token)),
            |lane| {
                let base = if streams > text_engine::MAX_BATCH { lane.decode_base_bytes() } else { lane.base };
                (base, lane.per_token)
            },
        );
        let (lane_base_bytes, lane_bytes_per_token) = bailing.as_ref().map_or(
            (lane_base_bytes, lane_bytes_per_token),
            |manifest| load_policy::bailing_lane_memory(
                &manifest.config, manifest.has_mtp_weights(), load_policy::bailing_kv_q8(),
            ),
        );
        let (lane_base_bytes, lane_bytes_per_token) = if let Some(manifest) = &nemochonk {
            (manifest.params.recurrent_state_bytes_per_lane(), manifest.params.kv_bytes_per_token())
        } else if ernie55.is_some() {
            load_policy::ernie55_lane_memory(ernie55_mtp)
        } else if let Some((manifest, budget)) = inkling2.as_ref().zip(inkling2_budget) {
            load_policy::inkling2_lane_memory_with_external_draft(
                manifest,
                budget.with_mtp,
                draft.is_some(),
            )
            .map_err(|err| Fault::new("invalid_config", &err.to_string()))?
        } else {
            (lane_base_bytes, lane_bytes_per_token)
        };
        let lane_growth_peak_per_token = if config.lane_bytes_per_token.is_some()
            || deepseek41_lane_memory.is_some()
            || bailing.is_some()
            || nemochonk.is_some()
            || ernie55.is_some()
            || inkling2.is_some()
        {
            0
        } else {
            load_policy::text_lane_growth_peak_per_token(&raw)
        };
        let lane_base_bytes = lane_base_bytes.saturating_add(draft_lane_base_bytes);
        let qsa_paged_lane_memory = if config.lane_base_bytes.is_none()
            && config.lane_bytes_per_token.is_none()
            && deepseek41_lane_memory.is_none()
            && bailing.is_none()
            && nemochonk.is_none()
            && ernie55.is_none()
            && inkling2.is_none()
        {
            load_policy::qwen4_qsa_paged_lane_memory(&raw, planned_mtp).map(|mut geometry| {
                geometry.base = geometry.base.saturating_add(draft_lane_base_bytes);
                geometry
            })
        } else {
            None
        };
        let inkling2_plain_lane_memory = inkling2.as_ref().map(|manifest| {
            load_policy::inkling2_lane_memory_with_external_draft(manifest, false, draft.is_some())
                .map(|(base, per_token)| (base.saturating_add(draft_lane_base_bytes), per_token))
                .map_err(|err| Fault::new("invalid_config", &err.to_string()))
        }).transpose()?;
        let build_inkling2_rot4 = |manifest: &vesperforge::inkling2_loader::Inkling2Manifest, mtp: bool| -> Result<Inkling2Rot4LaneMemory> {
            let (_, bf16_per_token) = load_policy::inkling2_lane_memory_with_external_draft(
                manifest,
                mtp,
                draft.is_some(),
            )
            .map_err(|err| Fault::new("invalid_config", &err.to_string()))?;
            let (rot4_base, rot4_per_token) = load_policy::inkling2_lane_memory_for_plan(
                manifest,
                mtp,
                draft.is_some(),
                0,
                Plan::K_INKLING2_ROT4_KV,
            )
            .map_err(|err| Fault::new("invalid_config", &err.to_string()))?;
            Ok(Inkling2Rot4LaneMemory {
                rot4_base: rot4_base.saturating_add(draft_lane_base_bytes),
                rot4_per_token,
                bf16_delta_per_token: bf16_per_token.saturating_sub(rot4_per_token),
            })
        };
        let inkling2_rot4_lane_memory = inkling2
            .as_ref()
            .zip(inkling2_budget)
            .map(|(manifest, budget)| build_inkling2_rot4(manifest, budget.with_mtp))
            .transpose()?;
        let inkling2_rot4_plain_lane_memory = inkling2
            .as_ref()
            .map(|manifest| build_inkling2_rot4(manifest, false))
            .transpose()?;
        let host = vesperforge::text::host_memory_bytes().unwrap_or(0);
        let limits = hardware_limits();
        let limits = if specialized_embed.is_some() { limits.map(static_limits) } else { limits };
        let effective_cap = match (metal_cap_bytes, policy_cap_bytes) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let planned_wired = limits.and_then(|limits| {
            load_policy::plan_text_wired(
                policy.wired_candidates_gib?, limits, host, checkpoint_bytes,
                streamable_table_bytes, streams,
            ).map(|plan| plan.selected().0)
        }).unwrap_or(0);
        let startup_wired = match (planned_wired, effective_cap) {
            (0, Some(cap)) => cap,
            (wired, Some(cap)) => wired.min(cap),
            (wired, None) => wired,
        };
        let engram_cache = deepseek.as_ref().map_or(0, load_policy::deepseek41_engram_cache_bytes);
        let deepseek41_step_surplus_bytes = deepseek41_lane_memory
            .map_or(0, |memory| memory.wide_step_surplus_bytes());
        let mut startup_weights = load_policy::startup_resident_weight_bytes(
            checkpoint_bytes, streamable_table_bytes, streams, limits, startup_wired,
        );
        let mut startup_streamed_tables = startup_weights < checkpoint_bytes;
        if let Some(budget) = inkling2_budget {
            startup_streamed_tables = budget.streamed_embedding;
        } else if deepseek.is_some() || ernie55.is_some() || nemochonk.is_some() {
            let plan = limits.map(|limits| {
                if let Some(manifest) = &deepseek {
                    let peak = checkpoint_bytes.saturating_add(engram_cache)
                        .saturating_add(deepseek41_shared_cone_bytes).saturating_add(deepseek41_step_surplus_bytes);
                    let force = policy_cap_bytes.is_some_and(|cap| peak > cap);
                    let plan = load_policy::plan_deepseek41_embedding(
                        manifest, 0, limits, streams, metal_cap_bytes, force,
                    );
                    if let Ok((_, streamed)) = plan
                        && streamed && policy_cap_bytes.is_some_and(|cap|
                            peak.saturating_sub(streamable_table_bytes)
                                .saturating_add(load_policy::embed_cache_limit_bytes() as u64) > cap)
                    {
                        return Err(Fault::new("invalid_config", "DeepSeek checkpoint exceeds the memory policy cap"));
                    }
                    plan.map_err(|err| Fault::new("invalid_config", &err.to_string()))
                } else if let Some(manifest) = &nemochonk {
                    load_policy::plan_nemochonk_embedding(manifest, 0, streams, limits, effective_cap, false)
                        .map_err(|err| Fault::new("invalid_config", &err.to_string()))
                } else {
                    load_policy::plan_ernie55_embedding(ernie55_mtp, 0, streams, limits, effective_cap, false)
                        .map_err(|err| Fault::new("invalid_config", &err.to_string()))
                }
            });
            let stream = if effective_cap.is_some() {
                plan.ok_or_else(unavailable)??.1
            } else {
                plan.and_then(Result::ok).map_or_else(
                    || load_policy::startup_resident_weight_bytes(
                        checkpoint_bytes, streamable_table_bytes, streams, None, 0,
                    ) < checkpoint_bytes,
                    |(_, streamed)| streamed,
                )
            };
            startup_streamed_tables = stream;
            startup_weights = checkpoint_bytes - if stream { streamable_table_bytes } else { 0 };
        }
        let host_cache_bytes = engram_cache + if streamable_table_bytes == 0 {
                0
            } else if specialized_embed.is_some() {
                load_policy::embed_cache_limit_bytes() as u64
            } else if kind.glm {
                load_policy::glm_cache_limit_bytes() as u64
            } else {
                vesperforge::text::streamable_table_budget(&checkpoint, host, planned_wired, checkpoint_bytes).1
            };
        let startup_memory = if let Some(budget) = inkling2_budget {
            Memory { wired: budget.resident_bytes, peak: budget.peak_bytes }
        } else if let Some(manifest) = &bailing {
            let cache_limit = load_policy::resolve_serve_cache_limit(&kind, mlx_cache_limit_bytes, &policy);
            let (_, streamed) = load_policy::plan_bailing_embedding(
                manifest, 0, limits.ok_or_else(unavailable)?, streams, load_policy::bailing_kv_q8(),
                metal_cap_bytes, policy_cap_bytes, cache_limit, false,
            )
            .map_err(|err| Fault::new("invalid_config", &err.to_string()))?;
            startup_streamed_tables = streamed;
            Memory {
                wired: checkpoint_bytes - if streamed { streamable_table_bytes } else { 0 },
                peak: load_policy::bailing_embedding_load_peak(manifest, streamed, cache_limit),
            }
        } else {
            let cache = if startup_streamed_tables { host_cache_bytes } else { engram_cache };
            let wired = startup_weights.saturating_add(deepseek41_shared_cone_bytes);
            Memory { wired, peak: wired.saturating_add(cache) }
        };
        let vision_active = Arc::new(AtomicBool::new(vision_spec.is_some()));
        Ok(Self {
            config: config.clone(),
            revision: 0,
            checkpoint,
            digest_cache: config.quant_cache_dir.clone(),
            convert_options,
            model: Model {
                id: config.id,
                max_position_embeddings,
            },
            chat,
            dialect,
            vision_spec,
            vision_active,
            vision_resident_bytes: Arc::new(AtomicU64::new(0)),
            decode_gate: Arc::new(ImageDecodeGate::new(4, 64 * 1024 * 1024)),
            decoded_cache: Arc::new(Mutex::new(DecodedInputCache::new(32))),
            probe_cache: Arc::new(Mutex::new(ProbeChainCache::default())),
            vocab: OnceLock::new(),
            vocab_size,
            lane_base_bytes,
            lane_bytes_per_token,
            lane_growth_peak_per_token,
            qsa_paged_lane_memory,
            deepseek41_lane_memory,
            deepseek41_prefill_streams: streams,
            deepseek41_shared_cone_bytes,
            deepseek41_step_surplus_bytes,
            deepseek41_dspark: deepseek.as_ref().is_some_and(|manifest| manifest.has_dspark_weights()),
            inkling2_mtp: inkling2_budget.map(|budget| budget.with_mtp),
            inkling2_plain_lane_memory,
            inkling2_rot4_lane_memory,
            inkling2_rot4_plain_lane_memory,
            host_cache_bytes,
            lane_reserve_tokens: config.lane_reserve_tokens,
            precision: config.precision,
            policy_cap_bytes,
            metal_cap_bytes,
            startup_wired_cap: (startup_wired > 0).then_some(startup_wired),
            startup_streamed_tables,
            checkpoint_bytes,
            vision_cold_bytes,
            startup_memory,
            #[cfg(test)]
            device_limits: None,
            streamable_table_bytes,
            draft,
            loaded: Arc::new(RwLock::new((0, None))),
        })
    }

    pub fn apply_preflight(&self, spec: &mut ModelSpec) {
        let full = self.resident_memory();
        let min = self.minimum_resident_memory();
        let load_peak = self.startup_preflight_memory();
        spec.max_position_embeddings = self.max_position_embeddings();
        spec.full_wired_bytes = full.wired;
        spec.full_peak_bytes = full.peak;
        spec.min_wired_bytes = min.wired;
        spec.min_peak_bytes = min.peak;
        spec.load_peak_wired_bytes = load_peak.wired;
        spec.load_peak_bytes = load_peak.peak;
        spec.l1_reclaimable_bytes = self.streamable_table_bytes();
        spec.lane_base_bytes = self.lane_base_bytes();
        spec.lane_bytes_per_token = self.lane_bytes_per_token();
    }

    pub fn resident_memory(&self) -> Memory {
        self.loaded
            .read()
            .unwrap()
            .1
            .as_ref()
            .map(|meta| meta.resident)
            .unwrap_or(Memory {
                wired: self.checkpoint_bytes.saturating_add(self.deepseek41_shared_cone_bytes),
                peak: self.checkpoint_bytes.saturating_add(self.host_cache_bytes)
                    .saturating_add(self.deepseek41_shared_cone_bytes)
                    .saturating_add(self.deepseek41_step_surplus_bytes),
            })
    }

    pub fn minimum_resident_memory(&self) -> Memory {
        self.loaded
            .read()
            .unwrap()
            .1
            .as_ref()
            .map(|meta| meta.resident)
            .unwrap_or_else(|| {
                let bytes = self.checkpoint_bytes.saturating_sub(self.streamable_table_bytes)
                    .saturating_add(self.deepseek41_shared_cone_bytes);
                Memory {
                    wired: bytes,
                    peak: bytes.saturating_add(self.host_cache_bytes)
                        .saturating_add(self.deepseek41_step_surplus_bytes),
                }
            })
    }

    pub fn startup_preflight_memory(&self) -> Memory {
        Memory {
            peak: self.startup_memory.peak.saturating_add(self.deepseek41_step_surplus_bytes),
            ..self.startup_memory
        }
    }

    pub fn streamable_table_bytes(&self) -> u64 {
        self.streamable_table_bytes
    }

    pub fn lane_base_bytes(&self) -> u64 {
        self.lane_base_bytes
    }

    pub fn lane_bytes_per_token(&self) -> u64 {
        self.lane_bytes_per_token
    }

    pub fn max_position_embeddings(&self) -> u64 {
        self.model.max_position_embeddings
    }

    fn vocabulary(&self) -> Arc<Vocabulary> {
        self.vocab
            .get_or_init(|| {
                let bytes = (0..self.vocab_size as u32)
                    .map(|id| self.chat.tokenizer.raw_token_bytes(id))
                    .collect();
                Arc::new(Vocabulary::new(bytes))
            })
            .clone()
    }

    fn draft_head_cap_bytes(&self, wired_limit: Option<u64>) -> Option<u64> {
        self.policy_cap_bytes
            .into_iter()
            .chain(self.metal_cap_bytes)
            .chain(self.startup_wired_cap)
            .chain(wired_limit)
            .min()
    }

    /// Called on the device owner before any session is created. Limits left open by the
    /// configuration take the checkpoint's defaults without blocking or direct MLX writes.
    pub fn start_device(
        &self,
        wired_limit: Option<u64>,
        cache_limit: Option<u64>,
        lanes: usize,
    ) -> Result<Box<dyn Device>> {
        let progress = AtomicU64::new(0);
        let mut load = std::pin::pin!(self.start_device_steps(wired_limit, cache_limit, lanes, &progress, false));
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        loop {
            if let std::task::Poll::Ready(result) =
                std::future::Future::poll(load.as_mut(), &mut context)
            {
                return result;
            }
        }
    }

    /// DeepSeek-V4.1 sizes prefill chunks and lane memory once during `load_with_limits`.
    /// Reuse that preflight stream count at device startup so loaded chunk width and
    /// admission budgets always agree.
    pub fn resolved_device_streams(&self, lanes: usize) -> usize {
        if self.deepseek41_lane_memory.is_some() {
            self.deepseek41_prefill_streams
        } else {
            text_load_width(lanes, false)
        }
    }

    async fn start_device_steps(
        &self,
        wired_limit: Option<u64>,
        cache_limit: Option<u64>,
        lanes: usize,
        progress: &AtomicU64,
        cooperative: bool,
    ) -> Result<Box<dyn Device>> {
        let checkpoint = Checkpoint::probe(&self.checkpoint);
        let draft_weights_bytes = self.draft.as_ref().map_or(0, |d| d.budget.weights_bytes);
        let policy = load_policy::resolve_for_host(
            &LoadPolicyInput::serve_with_options(self.precision, self.draft.is_some()),
            &checkpoint,
            &EnvKnobs::from_env(),
            vesperforge::text::host_memory_bytes().unwrap_or(0),
        );
        let deepseek41 = self.deepseek41_lane_memory.is_some();
        let streams = self.resolved_device_streams(lanes);
        let pre_load_limits = vesperforge::bench_memory::wired_limits();
        #[cfg(test)]
        let pre_load_limits = self.device_limits.or(pre_load_limits);
        let cache_limit = load_policy::resolve_serve_cache_limit(&checkpoint, cache_limit, &policy);
        let inkling_cache_limit = cache_limit.unwrap_or(load_policy::TEXT_CACHE_LIMIT_BYTES);
        let mut inkling2_live_mtp = self.inkling2_mtp;
        let mut force_stream_tables = self.startup_streamed_tables;
        let device_metal_cap = wired_limit.into_iter().chain(self.metal_cap_bytes).min();
        let planned_wired = if checkpoint.nemochonk {
            let limits = pre_load_limits.ok_or_else(unavailable)?;
            let manifest = vesperforge::nemochonk_loader::NemoChonkManifest::inspect(&self.checkpoint)
                .map_err(|err| Fault::new("invalid_config", &err.to_string()))?;
            let (wired, streamed) = load_policy::plan_nemochonk_embedding(
                &manifest,
                0,
                streams,
                limits,
                self.draft_head_cap_bytes(wired_limit),
                force_stream_tables,
            )
            .map_err(|err| Fault::new("invalid_config", &err.to_string()))?;
            force_stream_tables = streamed;
            Some(wired)
        } else if checkpoint.ernie55 {
            let limits = pre_load_limits.ok_or_else(unavailable)?;
            let with_dspark = matches!(policy.load, load_policy::ModelLoad::Mtp)
                && load_policy::ernie55_mtp_enabled();
            let (wired, streamed) = load_policy::plan_ernie55_embedding(
                with_dspark,
                0,
                streams,
                limits,
                self.draft_head_cap_bytes(wired_limit),
                force_stream_tables,
            )
            .map_err(|err| Fault::new("invalid_config", &err.to_string()))?;
            force_stream_tables = streamed;
            Some(wired)
        } else if checkpoint.inkling2 {
            let limits = pre_load_limits.ok_or_else(unavailable)?;
            let manifest = vesperforge::inkling2_loader::Inkling2Manifest::inspect(&self.checkpoint)
                .map_err(|err| Fault::new("invalid_config", &err))?;
            let draft_lane_base_bytes = self
                .draft
                .as_ref()
                .map_or(0, |d| d.budget.ring_kv_bytes_per_stream.saturating_add(d.budget.tap_buf_bytes));
            let (wired, budget) = load_policy::plan_inkling2_wired_with_extras(
                &manifest,
                0,
                draft_weights_bytes,
                draft_lane_base_bytes,
                limits,
                streams,
                self.inkling2_mtp == Some(true) && self.draft.is_none(),
                0,
                self.draft_head_cap_bytes(wired_limit),
                inkling_cache_limit,
                force_stream_tables,
            )
            .map_err(|err| Fault::new("invalid_config", &err.to_string()))?;
            inkling2_live_mtp = Some(budget.with_mtp);
            force_stream_tables = budget.streamed_embedding;
            Some(wired)
        } else if checkpoint.bailing {
            let limits = pre_load_limits.ok_or_else(unavailable)?;
            let mut manifest = vesperforge::bailing_loader::BailingManifest::inspect(
                &self.checkpoint,
                matches!(policy.load, load_policy::ModelLoad::Mtp),
            )
            .map_err(|_| unavailable())?;
            manifest
                .config
                .apply_runtime_context(0)
                .map_err(|err| Fault::new("invalid_config", &err))?;
            let (wired, streamed) = load_policy::plan_bailing_embedding(
                &manifest, 0, limits, streams, load_policy::bailing_kv_q8(),
                device_metal_cap, self.policy_cap_bytes, cache_limit, force_stream_tables,
            )
            .map_err(|err| Fault::new("invalid_config", &err.to_string()))?;
            force_stream_tables = streamed;
            Some(wired)
        } else if deepseek41 {
            let limits = pre_load_limits.ok_or_else(unavailable)?;
            let manifest = vesperforge::deepseek41_loader::DeepSeek41Manifest::inspect(
                &self.checkpoint, self.deepseek41_dspark,
            ).map_err(|_| unavailable())?;
            let (wired, streamed) = load_policy::plan_deepseek41_embedding(
                &manifest, 0, limits, streams,
                wired_limit.into_iter().chain(self.metal_cap_bytes).min(), force_stream_tables,
            ).map_err(|err| Fault::new("invalid_config", &err.to_string()))?;
            force_stream_tables = streamed;
            Some(wired)
        } else {
            let auto_wired = pre_load_limits.and_then(|limits| {
                let host = vesperforge::text::host_memory_bytes().unwrap_or(0);
                load_policy::plan_text_wired(
                    policy.wired_candidates_gib?, limits, host, self.checkpoint_bytes,
                    self.streamable_table_bytes, streams,
                ).map(|plan| plan.selected().0)
            });
            wired_limit
                .into_iter()
                .chain(auto_wired)
                .chain(self.startup_wired_cap)
                .chain(self.policy_cap_bytes)
                .chain(self.metal_cap_bytes)
                .min()
        };
        let planned_wired = clamp_auto_wired_target(planned_wired, wired_limit, pre_load_limits);
        let arbiter = vesperforge::governor::WiredLimitArbiter::global();
        let slot = arbiter
            .acquire_slot(vesperforge::governor::WiredDemand {
                resident_wired_bytes: self.minimum_resident_memory().wired,
                target_wired_bytes: planned_wired,
                cache_limit_bytes: cache_limit,
            })
            .map_err(|_| Fault::new("invalid_config", "MLX rejected an allocator limit"))?;

        let mut slot = TextLoadSlot(Some(slot));
        let mut load = policy.load;
        let mut model = loop {
            let with_mtp = matches!(load, load_policy::ModelLoad::Mtp);
            let mut loading = if checkpoint.nemochonk {
                TextModel::load_nemochonk_admitted_steps(
                    &self.checkpoint,
                    streams,
                    planned_wired,
                    force_stream_tables,
                )
            } else if checkpoint.ernie55 {
                TextModel::load_ernie55_admitted_steps(
                    &self.checkpoint,
                    streams,
                    with_mtp,
                    planned_wired,
                    force_stream_tables,
                )
            } else if checkpoint.inkling2 {
                TextModel::load_inkling2_admitted_steps(
                    &self.checkpoint,
                    streams,
                    inkling2_live_mtp == Some(true),
                    planned_wired,
                    force_stream_tables,
                    inkling_cache_limit,
                )
            } else if checkpoint.bailing {
                TextModel::load_bailing_admitted_steps(
                    &self.checkpoint,
                    streams,
                    with_mtp,
                    device_metal_cap,
                    self.policy_cap_bytes,
                    cache_limit,
                    pre_load_limits.ok_or_else(unavailable)?,
                    force_stream_tables,
                )
            } else if deepseek41 {
                TextModel::load_deepseek41_admitted_steps_with_vision(
                    &self.checkpoint,
                    streams,
                    self.deepseek41_dspark,
                    self.checkpoint_bytes,
                    0,
                    force_stream_tables,
                )
            } else {
                let load_cap = self.draft_head_cap_bytes(planned_wired.or(wired_limit));
                let target_wired_cap = load_cap
                    .map(|cap| cap.saturating_sub(draft_weights_bytes).max(1));
                TextModel::load_served_steps(
                    &self.checkpoint,
                    streams,
                    load,
                    &self.convert_options,
                    vesperforge::text::TextLoadOptions {
                        policy_cap_bytes: load_cap,
                        wired_model_limit_bytes: target_wired_cap,
                        force_stream_tables: self.startup_streamed_tables,
                    },
                )
            };
            let loaded = if cooperative {
                let mut attempt_bytes = 0u64;
                std::future::poll_fn(|_| {
                    let (step, bytes) = loading.step_with_progress();
                    if step.is_pending() {
                        attempt_bytes = attempt_bytes.saturating_add(bytes).min(self.checkpoint_bytes);
                        progress.fetch_max(attempt_bytes, Ordering::Relaxed);
                    }
                    step
                })
                .await
            } else {
                loading.finish()
            };
            match loaded {
                Ok(model) => {
                    progress.fetch_max(self.checkpoint_bytes, Ordering::Relaxed);
                    break model;
                }
                Err(error) => match if deepseek41
                    || checkpoint.bailing
                    || checkpoint.inkling2
                    || checkpoint.ernie55
                    || checkpoint.nemochonk
                {
                    None
                } else {
                    load.degrade()
                } {
                    Some(next) => {
                        eprintln!("vesperforge: {load:?} load failed ({error}); trying {next:?}");
                        load = next;
                    }
                    None => {
                        eprintln!("Checkpoint initialization failed: {error}");
                        return Err(unavailable());
                    }
                },
            }
        };
        let loaded_tier = load;
        if let Some(draft) = &self.draft
            && let Err(error) = model.load_dflash2(draft.manifest.clone(), draft.quant, &draft.target)
        {
            eprintln!("External DFlash2 draft initialization failed: {error}");
            drop(model);
            return Err(Fault::new("invalid_config", error.to_string()));
        }
        match model.flash_moe_routes() {
            Ok(Some(routes)) => eprintln!("Flash MoE {routes}"),
            Ok(None) => {}
            Err(error) => eprintln!("Flash MoE route summary unavailable ({error})"),
        }
        let resident = model.resident_weight_bytes();
        let actual_wired = if loaded_tier != policy.load
            && wired_limit.is_none()
            && !checkpoint.ernie55
            && !checkpoint.nemochonk
            && !checkpoint.inkling2
            && !checkpoint.bailing
            && !deepseek41
        {
            let candidates = match loaded_tier {
                load_policy::ModelLoad::Mtp
                    if checkpoint.glm && checkpoint.glm_nextn =>
                {
                    Some(load_policy::GLM_NEXTN_WIRED_GIB)
                }
                _ if checkpoint.glm => Some(load_policy::GLM_WIRED_GIB),
                _ => policy.wired_candidates_gib,
            };
            let limits = pre_load_limits.or_else(|| {
                let mut limits = vesperforge::bench_memory::wired_limits()?;
                limits[1] = limits[1].saturating_add(resident);
                Some(limits)
            });
            limits.and_then(|limits| {
                let host = vesperforge::text::host_memory_bytes().unwrap_or(0);
                load_policy::plan_wired_bytes(candidates?, limits, host, resident)
            })
        } else {
            planned_wired
        };
        if checkpoint.bailing && (resident > self.checkpoint_bytes
            || model.max_context() as u64 != self.model.max_position_embeddings)
        {
            drop(model);
            return Err(Fault::new("invalid_config", "Bailing checkpoint changed during startup"));
        }
        if deepseek41 && resident > self.checkpoint_bytes {
            drop(model);
            return Err(Fault::new("invalid_config", "DeepSeek checkpoint changed during startup"));
        }
        if checkpoint.ernie55 && (resident > self.checkpoint_bytes
            || model.max_context() as u64 != self.model.max_position_embeddings
            || model.vocab_size() != self.vocab_size)
        {
            drop(model);
            return Err(Fault::new("invalid_config", "ERNIE 5.5 checkpoint changed during startup"));
        }
        if checkpoint.nemochonk && (resident > self.checkpoint_bytes
            || model.max_context() as u64 != self.model.max_position_embeddings
            || model.vocab_size() != self.vocab_size)
        {
            drop(model);
            return Err(Fault::new("invalid_config", "NemoChonk checkpoint changed during startup"));
        }
        if checkpoint.inkling2 && (resident > self.checkpoint_bytes
            || model.max_context() as u64 != self.model.max_position_embeddings
            || model.vocab_size() != self.vocab_size)
        {
            drop(model);
            return Err(Fault::new("invalid_config", "Inkling 2 checkpoint changed during startup"));
        }
        let resident = resident.saturating_add(self.deepseek41_shared_cone_bytes);
        if arbiter
            .update_slot(
                slot.0.unwrap(),
                vesperforge::governor::WiredDemand {
                    resident_wired_bytes: resident,
                    target_wired_bytes: actual_wired,
                    cache_limit_bytes: cache_limit,
                },
            )
            .is_err()
        {
            drop(model);
            return Err(Fault::new("invalid_config", "MLX rejected an allocator limit"));
        }
        // Snapshots name the weights by the files this model loaded, never by the paths.
        if let Err(error) = model.fingerprint_source_weights_steps(self.digest_cache.as_deref(), cooperative).await {
            eprintln!("Checkpoint weights changed during startup: {error}");
            drop(model);
            return Err(unavailable());
        }
        progress.store(self.checkpoint_bytes, Ordering::Relaxed);
        let host_cache = model.host_cache_memory().map_or(0, |(limit, _)| limit);
        let generation = {
            let mut guard = self.loaded.write().unwrap();
            guard.0 = guard.0.saturating_add(1);
            let next_gen = guard.0;
            self.vision_resident_bytes.store(0, Ordering::Release);
            guard.1 = Some(LoadedMeta {
                resident: Memory {
                    wired: resident,
                    peak: resident.saturating_add(host_cache)
                        .saturating_add(self.deepseek41_step_surplus_bytes),
                },
                layout: model.layout(),
                width: streams,
                streaming_weights: model.streaming_weights(),
                dflash2_loaded: model.dflash2_loaded(),
                has_qwen27_dflash2_nax_qmv: model.has_qwen27_dflash2_nax_qmv(),
                has_nax_sdpa: model.has_nax_sdpa(),
                has_inkling2_rot4_kv: model.has_inkling2_rot4_kv(),
            });
            next_gen
        };
        let vision_spec = self.vision_spec.clone();
        Ok(Box::new(ArbiterDevice {
            inner: Some(OwnedDevice::new(Rc::new(model), move |model| {
                ModelDevice::with_lazy_vision(model, vision_spec)
            })),
            slot: slot.0.take(),
            loaded: Arc::clone(&self.loaded),
            generation,
            extra_resident_bytes: self.deepseek41_shared_cone_bytes,
            vision_cold_bytes: self.vision_cold_bytes,
            vision_resident_bytes: Arc::clone(&self.vision_resident_bytes),
            wired_target: actual_wired,
            auto_wired_ceiling: auto_wired_working_set_ceiling(wired_limit, pre_load_limits),
            cache_limit,
            extra_peak_bytes: self.deepseek41_step_surplus_bytes,
        }))
    }
}

fn text_parts(value: &Value) -> Result<String> {
    if let Some(text) = value.as_str() {
        return Ok(text.into());
    }
    let parts = value
        .as_array()
        .ok_or_else(|| crate::text_api::invalid("A message requires content"))?;
    let mut text = String::new();
    for part in parts {
        match part["type"].as_str() {
            Some("input_text" | "output_text" | "text" | "reasoning_text" | "summary_text") => {
                text.push_str(
                    part["text"]
                        .as_str()
                        .ok_or_else(|| crate::text_api::invalid("A text part requires text"))?,
                );
            }
            Some("input_image") => {
                return Err(crate::text_api::invalid(
                    "This model does not support image inputs",
                ));
            }
            Some("input_audio") => {
                return Err(crate::text_api::invalid(
                    "Audio input is not supported by this checkpoint",
                ));
            }
            Some("input_video" | "video_url") => {
                return Err(crate::text_api::invalid(
                    "This model does not support video inputs",
                ));
            }
            _ => {
                return Err(unsupported(
                    "The input part is unavailable in the checkpoint adapter",
                ));
            }
        }
    }
    Ok(text)
}

struct MediaCollector<'a> {
    vision_spec: Option<&'a VisionSpec>,
    decode_gate: &'a ImageDecodeGate,
    decoded_cache: &'a Mutex<DecodedInputCache>,
    images: Vec<Arc<DecodedImageInput>>,
    total_visual_tokens: usize,
}

impl<'a> MediaCollector<'a> {
    fn new(
        vision_spec: Option<&'a VisionSpec>,
        decode_gate: &'a ImageDecodeGate,
        decoded_cache: &'a Mutex<DecodedInputCache>,
    ) -> Self {
        Self {
            vision_spec,
            decode_gate,
            decoded_cache,
            images: Vec::new(),
            total_visual_tokens: 0,
        }
    }

    fn ingest_image_part(&mut self, part: &Value) -> Result<(usize, usize)> {
        let spec = self.vision_spec.ok_or_else(|| {
            crate::text_api::invalid("This model does not support image inputs")
        })?;
        let url = part["image_url"]
            .as_str()
            .or_else(|| part["image_url"]["url"].as_str())
            .ok_or_else(|| crate::text_api::invalid("An input_image part requires image_url"))?;
        if url.starts_with("http://") || url.starts_with("https://") {
            return Err(crate::text_api::invalid(
                "Remote image URLs are not supported, use inline data: URLs",
            ));
        }
        if !url.starts_with("data:") {
            return Err(crate::text_api::invalid(
                "Only inline data: image URLs are supported",
            ));
        }
        let detail_val = if !part["detail"].is_null() {
            &part["detail"]
        } else {
            &part["image_url"]["detail"]
        };
        let max_image_tokens = if detail_val.is_null() {
            MAX_IMAGE_TOKENS_DEFAULT
        } else {
            match detail_val.as_str() {
                Some("low") => MAX_IMAGE_TOKENS_LOW,
                Some("auto" | "high") => MAX_IMAGE_TOKENS_DEFAULT,
                Some(other) => {
                    return Err(crate::text_api::invalid(format!(
                        "Unsupported image detail level: {other}"
                    )));
                }
                None => {
                    return Err(crate::text_api::invalid(
                        "Image detail level must be a string (low, auto, or high)",
                    ));
                }
            }
        };

        let mut url_hasher = Sha256::new();
        url_hasher.update(url.as_bytes());
        let url_digest: [u8; 32] = url_hasher.finalize().into();
        let cache_key = (url_digest, max_image_tokens);

        let decoded = if let Some(cached) = self.decoded_cache.lock().unwrap().get(&cache_key) {
            cached
        } else {
            let _permit = self.decode_gate.acquire(url.len());
            let raw_bytes = decode_data_url(url).map_err(crate::text_api::invalid)?;
            let prepared = spec
                .prepare_input_bytes(&raw_bytes, DEFAULT_MAX_IMAGE_PIXELS, Some(max_image_tokens))
                .map_err(crate::text_api::invalid)?;
            drop(raw_bytes);
            self.decoded_cache
                .lock()
                .unwrap()
                .insert(cache_key, prepared.clone());
            prepared
        };

        if decoded.rows > max_image_tokens {
            return Err(crate::text_api::invalid(format!(
                "Image exceeds per-image visual token limit ({} > {max_image_tokens})",
                decoded.rows
            )));
        }
        let new_total = self.total_visual_tokens.saturating_add(decoded.rows);
        if new_total > MAX_REQUEST_VISUAL_TOKENS {
            return Err(crate::text_api::invalid(format!(
                "Request exceeds total visual token limit ({new_total} > {MAX_REQUEST_VISUAL_TOKENS})"
            )));
        }
        self.total_visual_tokens = new_total;
        let idx = self.images.len();
        let rows = decoded.rows;
        self.images.push(Arc::new(decoded));
        Ok((idx, rows))
    }

    fn ingest_video_part(&mut self, part: &Value) -> Result<(usize, usize, Vec<String>)> {
        let spec = self.vision_spec.ok_or_else(|| {
            crate::text_api::invalid("This model does not support video inputs")
        })?;
        if !spec.supports_video() {
            return Err(crate::text_api::invalid(
                "This model does not support video inputs",
            ));
        }
        let frames = part["frames"]
            .as_array()
            .or_else(|| part["video_url"]["frames"].as_array())
            .or_else(|| part["input_video"]["frames"].as_array())
            .ok_or_else(|| crate::text_api::invalid("An input_video part requires a frames array"))?;
        if frames.is_empty() {
            return Err(crate::text_api::invalid("Video frames array must not be empty"));
        }
        if frames.len() > MAX_VIDEO_FRAMES {
            return Err(crate::text_api::invalid(format!(
                "Video exceeds maximum frame count ({} > {MAX_VIDEO_FRAMES})",
                frames.len()
            )));
        }
        let fps_val = if !part["fps"].is_null() {
            &part["fps"]
        } else if !part["video_url"]["fps"].is_null() {
            &part["video_url"]["fps"]
        } else {
            &part["input_video"]["fps"]
        };
        let fps = if fps_val.is_null() {
            DEFAULT_VIDEO_FPS
        } else {
            fps_val
                .as_f64()
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| {
                    crate::text_api::invalid("Video fps must be a positive finite number")
                })?
        };
        let mut urls = Vec::with_capacity(frames.len());
        let mut total_url_bytes = 0usize;
        for frame in frames {
            let url = frame
                .as_str()
                .ok_or_else(|| crate::text_api::invalid("Each video frame must be a data: URL string"))?;
            if url.starts_with("http://") || url.starts_with("https://") {
                return Err(crate::text_api::invalid(
                    "Remote video frame URLs are not supported, use inline data: URLs",
                ));
            }
            if !url.starts_with("data:") {
                return Err(crate::text_api::invalid(
                    "Only inline data: URLs are supported for video frames",
                ));
            }
            total_url_bytes = total_url_bytes.saturating_add(url.len());
            if total_url_bytes > MAX_VIDEO_TOTAL_BASE64_BYTES {
                return Err(crate::text_api::invalid(format!(
                    "Video payload exceeds maximum total size of {MAX_VIDEO_TOTAL_BASE64_BYTES} bytes"
                )));
            }
            urls.push(url);
        }
        let detail_val = if !part["detail"].is_null() {
            &part["detail"]
        } else if !part["video_url"]["detail"].is_null() {
            &part["video_url"]["detail"]
        } else {
            &part["input_video"]["detail"]
        };
        let max_tokens_per_pair = if detail_val.is_null() {
            MAX_VIDEO_TOKENS_PER_PAIR_DEFAULT
        } else {
            match detail_val.as_str() {
                Some("low") => MAX_VIDEO_TOKENS_PER_PAIR_LOW,
                Some("auto" | "high") => MAX_VIDEO_TOKENS_PER_PAIR_DEFAULT,
                Some(other) => {
                    return Err(crate::text_api::invalid(format!(
                        "Unsupported video detail level: {other}"
                    )));
                }
                None => {
                    return Err(crate::text_api::invalid(
                        "Video detail level must be a string (low, auto, or high)",
                    ));
                }
            }
        };

        let mut url_hasher = Sha256::new();
        url_hasher.update(b"video-urls-v1");
        url_hasher.update(&(urls.len() as u64).to_le_bytes());
        for url in &urls {
            url_hasher.update(&(url.len() as u64).to_le_bytes());
            url_hasher.update(url.as_bytes());
        }
        let url_digest: [u8; 32] = url_hasher.finalize().into();
        let cache_key = (url_digest, max_tokens_per_pair);

        let decoded = if let Some(cached) = self.decoded_cache.lock().unwrap().get(&cache_key) {
            cached
        } else {
            let _permit = self.decode_gate.acquire(total_url_bytes);
            let prepared = spec
                .prepare_video_frames_stream(
                    urls.len(),
                    urls.iter().map(|url| decode_data_url(url)),
                    DEFAULT_MAX_IMAGE_PIXELS,
                    max_tokens_per_pair,
                    MAX_VIDEO_TOKENS_TOTAL,
                )
                .map_err(crate::text_api::invalid)?;
            self.decoded_cache
                .lock()
                .unwrap()
                .insert(cache_key, prepared.clone());
            prepared
        };

        if decoded.rows > MAX_VIDEO_TOKENS_TOTAL {
            return Err(crate::text_api::invalid(format!(
                "Video exceeds per-video visual token limit ({} > {MAX_VIDEO_TOKENS_TOTAL})",
                decoded.rows
            )));
        }
        let new_total = self.total_visual_tokens.saturating_add(decoded.rows);
        if new_total > MAX_REQUEST_VISUAL_TOKENS {
            return Err(crate::text_api::invalid(format!(
                "Request exceeds total visual token limit ({new_total} > {MAX_REQUEST_VISUAL_TOKENS})"
            )));
        }
        self.total_visual_tokens = new_total;
        let idx = self.images.len();
        let pair_rows = decoded.rows / decoded.grid_thw[0].max(1);
        let timestamps = vesperforge::dialect::video_pair_timestamps(urls.len(), fps);
        self.images.push(Arc::new(decoded));
        Ok((idx, pair_rows, timestamps))
    }

    fn parse_content_parts(&mut self, value: &Value, allow_images: bool) -> Result<Option<Vec<ContentPart>>> {
        if value.is_string() {
            return Ok(None);
        }
        let parts = value
            .as_array()
            .ok_or_else(|| crate::text_api::invalid("A message requires content"))?;
        let mut out = Vec::with_capacity(parts.len());
        let mut has_images = false;
        for part in parts {
            match part["type"].as_str() {
                Some("input_text" | "output_text" | "text" | "reasoning_text" | "summary_text") => {
                    let text = part["text"]
                        .as_str()
                        .ok_or_else(|| crate::text_api::invalid("A text part requires text"))?;
                    out.push(ContentPart::Text(text.to_owned()));
                }
                Some("input_image") => {
                    if !allow_images {
                        return Err(crate::text_api::invalid(
                            "Image inputs are only allowed in user and tool messages",
                        ));
                    }
                    has_images = true;
                    let (index, rows) = self.ingest_image_part(part)?;
                    out.push(ContentPart::Image { index, rows });
                }
                Some("input_audio") => {
                    return Err(crate::text_api::invalid(
                        "Audio input is not supported by this checkpoint",
                    ));
                }
                Some("input_video" | "video_url") => {
                    if !allow_images {
                        return Err(crate::text_api::invalid(
                            "Video inputs are only allowed in user and tool messages",
                        ));
                    }
                    has_images = true;
                    let (index, pair_rows, timestamps) = self.ingest_video_part(part)?;
                    out.push(ContentPart::Video { index, pair_rows, timestamps });
                }
                _ => {
                    return Err(unsupported(
                        "The input part is unavailable in the checkpoint adapter",
                    ));
                }
            }
        }
        if has_images {
            Ok(Some(out))
        } else {
            Ok(None)
        }
    }
}

fn messages(input: &Value, out: &mut Vec<Value>) -> Result<()> {
    if let Some(text) = input.as_str() {
        out.push(json!({"role":"user","content":text}));
        return Ok(());
    }
    let mut reasoning = String::new();
    for item in input
        .as_array()
        .ok_or_else(|| crate::text_api::invalid("Invalid input items"))?
    {
        if item["type"] == "reasoning" {
            if let Some(parts) = ["content", "summary"].iter()
                .map(|field| &item[*field]).find(|value| value.is_array())
            {
                reasoning.push_str(&text_parts(parts)?);
            }
            continue;
        }
        if item["type"].as_str().is_some_and(|kind| kind != "message") {
            return Err(unsupported(
                "The input item is unavailable in the checkpoint adapter",
            ));
        }
        let role = match item["role"].as_str() {
            Some("developer" | "system") => "system",
            Some("assistant") => "assistant",
            Some("user") => "user",
            _ => return Err(crate::text_api::invalid("Unsupported input role")),
        };
        let mut message = json!({"role":role,"content":text_parts(&item["content"])?});
        if !reasoning.is_empty() {
            if role == "assistant" {
                message["reasoning_content"] = json!(std::mem::take(&mut reasoning));
            } else {
                out.push(json!({"role":"assistant","content":"","reasoning_content":std::mem::take(&mut reasoning)}));
            }
        }
        out.push(message);
    }
    if !reasoning.is_empty() {
        out.push(json!({"role":"assistant","content":"","reasoning_content":reasoning}));
    }
    Ok(())
}

fn append_history_items_with_media(
    input: &Value,
    out: &mut Vec<HistoryItem>,
    media: &mut MediaCollector<'_>,
) -> Result<()> {
    if let Some(text) = input.as_str() {
        out.push(HistoryItem::User(text.into()));
        return Ok(());
    }
    let items = input
        .as_array()
        .ok_or_else(|| crate::text_api::invalid("Invalid input items"))?;
    let mut pending_assistant: Option<AssistantTurn> = None;
    let flush_assistant = |pending: &mut Option<AssistantTurn>, out: &mut Vec<HistoryItem>| {
        if let Some(turn) = pending.take() {
            out.push(HistoryItem::Assistant(turn));
        }
    };
    for item in items {
        match item["type"].as_str() {
            None | Some("message") => {
                let role = item["role"].as_str().unwrap_or("user");
                match role {
                    "developer" | "system" => {
                        let _ = media.parse_content_parts(&item["content"], false)?;
                        let text = text_parts(&item["content"])?;
                        flush_assistant(&mut pending_assistant, out);
                        out.push(HistoryItem::System(text));
                    }
                    "user" => {
                        flush_assistant(&mut pending_assistant, out);
                        if let Some(parts) = media.parse_content_parts(&item["content"], true)? {
                            out.push(HistoryItem::UserParts(parts));
                        } else {
                            let text = text_parts(&item["content"])?;
                            out.push(HistoryItem::User(text));
                        }
                    }
                    "assistant" => {
                        let _ = media.parse_content_parts(&item["content"], false)?;
                        let text = text_parts(&item["content"])?;
                        let turn = pending_assistant.get_or_insert_with(AssistantTurn::default);
                        turn.content.push_str(&text);
                    }
                    _ => return Err(crate::text_api::invalid("Unsupported input role")),
                }
            }
            Some("reasoning") => {
                let turn = pending_assistant.get_or_insert_with(AssistantTurn::default);
                let text = if item["content"].is_array() {
                    text_parts(&item["content"])?
                } else if item["summary"].is_array() {
                    text_parts(&item["summary"])?
                } else {
                    String::new()
                };
                if !text.is_empty() {
                    turn.reasoning
                        .get_or_insert_with(String::new)
                        .push_str(&text);
                }
            }
            Some("function_call") => {
                let call_id = item["call_id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| crate::text_api::invalid("function_call requires call_id"))?;
                let name = item["name"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| crate::text_api::invalid("function_call requires name"))?;
                let arguments_json = item["arguments"]
                    .as_str()
                    .ok_or_else(|| crate::text_api::invalid("function_call requires arguments"))?;
                let turn = pending_assistant.get_or_insert_with(AssistantTurn::default);
                turn.tool_calls.push(ToolCallItem {
                    call_id: call_id.into(),
                    name: name.into(),
                    arguments_json: arguments_json.into(),
                });
            }
            Some("function_call_output") => {
                flush_assistant(&mut pending_assistant, out);
                let call_id = item["call_id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        crate::text_api::invalid("function_call_output requires call_id")
                    })?;
                match &item["output"] {
                    Value::String(s) => {
                        out.push(HistoryItem::ToolResult {
                            call_id: call_id.into(),
                            output: s.clone(),
                        });
                    }
                    parts @ Value::Array(_) => {
                        if let Some(structured) = media.parse_content_parts(parts, true)? {
                            out.push(HistoryItem::ToolResultParts {
                                call_id: call_id.into(),
                                parts: structured,
                            });
                        } else {
                            out.push(HistoryItem::ToolResult {
                                call_id: call_id.into(),
                                output: text_parts(parts)?,
                            });
                        }
                    }
                    other if !other.is_null() => {
                        out.push(HistoryItem::ToolResult {
                            call_id: call_id.into(),
                            output: other.to_string(),
                        });
                    }
                    _ => {
                        return Err(crate::text_api::invalid(
                            "function_call_output requires output",
                        ));
                    }
                }
            }
            _ => {
                return Err(unsupported(
                    "The input item is unavailable in the checkpoint adapter",
                ));
            }
        }
    }
    flush_assistant(&mut pending_assistant, out);
    Ok(())
}

fn append_history_items(input: &Value, out: &mut Vec<HistoryItem>) -> Result<()> {
    let gate = ImageDecodeGate::new(1, 1);
    let cache = Mutex::new(DecodedInputCache::new(1));
    let mut media = MediaCollector::new(None, &gate, &cache);
    append_history_items_with_media(input, out, &mut media)
}

fn stored_turn_assistant(turn: &Turn) -> Result<AssistantTurn> {
    let mut items = Vec::new();
    append_history_items(&Value::Array(turn.output.clone()), &mut items)?;
    let mut out = AssistantTurn {
        replay: turn.replay.clone(),
        ..AssistantTurn::default()
    };
    for item in items {
        if let HistoryItem::Assistant(part) = item {
            if let Some(r) = part.reasoning {
                out.reasoning.get_or_insert_with(String::new).push_str(&r);
            }
            out.content.push_str(&part.content);
            out.tool_calls.extend(part.tool_calls);
        }
    }
    Ok(out)
}

fn resolve_tool_choice(
    mut tools: Vec<ToolDef>,
    choice: &Value,
) -> Result<(Vec<ToolDef>, bool, bool)> {
    if let Some(mode) = choice.as_str() {
        return match mode {
            "none" => Ok((tools, false, false)),
            "auto" => {
                let enabled = !tools.is_empty();
                Ok((tools, enabled, false))
            }
            "required" => {
                if tools.is_empty() {
                    return Err(crate::text_api::invalid(
                        "tool_choice=required needs at least one declared tool",
                    ));
                }
                Ok((tools, true, true))
            }
            _ => Err(crate::text_api::invalid("Unsupported tool_choice")),
        };
    }
    if let Some(kind) = choice["type"].as_str() {
        return match kind {
            "none" => Ok((tools, false, false)),
            "auto" => {
                let enabled = !tools.is_empty();
                Ok((tools, enabled, false))
            }
            "required" => {
                if tools.is_empty() {
                    return Err(crate::text_api::invalid(
                        "tool_choice=required needs at least one declared tool",
                    ));
                }
                Ok((tools, true, true))
            }
            "function" => {
                let name = choice["name"]
                    .as_str()
                    .or_else(|| choice["function"]["name"].as_str())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        crate::text_api::invalid("function tool_choice requires a name")
                    })?;
                tools.retain(|t| t.name == name);
                if tools.is_empty() {
                    return Err(crate::text_api::invalid(format!(
                        "tool_choice names undeclared function `{name}`"
                    )));
                }
                Ok((tools, true, true))
            }
            _ => Err(crate::text_api::invalid("Unsupported tool_choice.type")),
        };
    }
    Err(crate::text_api::invalid("Invalid tool_choice"))
}

fn reasoning_enabled(reasoning: &Value) -> bool {
    if let Some(flag) = reasoning.as_bool() {
        return flag;
    }
    if let Some(effort) = reasoning["effort"].as_str() {
        return !matches!(effort, "none" | "off");
    }
    true
}

fn render_dialect_prompt(
    dialect: &Dialect,
    history: &[HistoryItem],
    tools: Vec<dialect::ToolDef>,
    reasoning: &Value,
    parallel_tool_calls: bool,
    codec: &dyn Codec,
) -> Result<dialect::PromptPlan> {
    let options = RenderOptions { tools, thinking: reasoning_enabled(reasoning), ..RenderOptions::default() };
    let effort = reasoning["effort"].as_str()
        .filter(|&effort| dialect.kind == DialectKind::Inkling2 || effort != "off");
    let mut systems: Vec<&str> = history.iter().filter_map(|item| match item {
        HistoryItem::System(text) => Some(text.as_str()),
        _ => None,
    }).collect();
    let explicit_off = !options.thinking;
    let qwen4_off = explicit_off && dialect.kind == DialectKind::Qwen4;
    if qwen4_off {
        systems.insert(0, "Reasoning effort is set to off.");
    }
    let merged;
    let history = if systems.len() > 1 || qwen4_off {
        merged = std::iter::once(HistoryItem::System(systems.join("\n\n")))
            .chain(history.iter().filter(|item| !matches!(item, HistoryItem::System(_))).cloned())
            .collect::<Vec<_>>();
        &merged
    } else {
        history
    };
    let mut plan = dialect.assemble_with_tool_mode(history, &options, effort, Some(parallel_tool_calls), codec)
        .map_err(|err| crate::text_api::invalid(&err.to_string()))?;
    if explicit_off {
        match dialect.kind {
            DialectKind::Qwen4 | DialectKind::Qwen38 => {
                plan.ids.extend([dialect.ids.think_open, dialect.ids.think_close]);
            }
            DialectKind::Glm53 => {
                // The shared renderer opens a reasoning frame by default.
                plan.ids.push(dialect.ids.think_close);
                plan.starts_in_reasoning = false;
                plan.reasoning_prefix.clear();
            }
            _ => {}
        }
    }
    Ok(plan)
}

impl TextEngineBackend for NativeText {
    fn models(&self) -> Vec<Model> {
        vec![self.model.clone()]
    }

    fn input_modalities(&self, _: &str) -> Vec<&'static str> {
        match self.active_vision_spec() {
            Some(spec) if spec.supports_video() => vec!["text", "image", "video"],
            Some(_) => vec!["text", "image"],
            None => vec!["text"],
        }
    }

    fn resident_memory(&self, model_id: &str) -> (Memory, &'static str) {
        if model_id != self.model.id {
            return (Memory::default(), "estimated");
        }
        let guard = self.loaded.read().unwrap();
        if let Some(meta) = guard.1.as_ref() {
            (meta.resident, "measured")
        } else {
            drop(guard);
            (self.minimum_resident_memory(), "estimated")
        }
    }

    fn supports_numeric_reasoning_effort(&self, _: &str) -> bool {
        self.dialect.as_ref().is_some_and(|dialect| dialect.kind == DialectKind::DeepSeek41)
    }

    fn generation_defaults(&self, model_id: &str) -> GenerationDefaults {
        (model_id == self.model.id)
            .then_some(self.chat.generation_defaults)
            .unwrap_or_default()
    }

    fn default_precision(&self, _model_id: &str) -> PrecisionMode {
        self.precision
    }

    fn prepare(&self, request: TextRequest) -> Result<PreparedText> {
        self.prepare_retained(&request)
    }

    fn prepare_retained(&self, request: &TextRequest) -> Result<PreparedText> {
        self.prepare_inner(request)
    }

    fn finalize_loaded(
        &self,
        _model_id: &str,
        scope: &ContextScope,
        context_store: &dyn ContextStoreBackend,
        prepared: &mut PreparedText,
    ) -> Result<()> {
        let (loaded_gen, layout, width, streaming, dflash2_caps) =
            self.loaded_lane_with_gen().ok_or_else(unavailable)?;
        streaming.verify().map_err(|error| weights_changed(&error))?;
        let greedy = prepared.lane.readout.spec.is_greedy_unconstrained()
            || (prepared.lane.readout.mask.is_some()
                && supports_greedy_constrained_spec(layout.kind(), &prepared.lane.readout.spec));
        let has_media = !prepared.lane.open.media.is_empty();
        let mode = if has_media {
            PrecisionMode::Exact
        } else {
            prepared.lane.open.mode
        };
        prepared.lane.open.mode = mode;
        let sampled_mtp = !greedy
            && supports_sampled_mtp_spec(layout.kind(), mode, &prepared.lane.readout.spec);
        let (plan, mtp, dflash2) = self.lane_plan(
            layout,
            mode,
            width,
            &prepared.budget,
            greedy,
            sampled_mtp,
            has_media,
            dflash2_caps,
        )?;
        prepared.lane.open.plan = plan;
        prepared.lane.open.mtp = mtp;
        prepared.lane.open.dflash2 = dflash2;
        let prompt_key = prepared.lane.open.prompt.as_ptr() as usize;
        let had_snapshots = prepared.lane.open.snapshots.is_some();
        let cached = self.probe_cache.lock().unwrap().entries.remove(&prompt_key);
        prepared.lane.open.snapshots = if has_media {
            None
        } else {
            let cache = context_store.session_scope(scope);
            let reusable = cached.filter(|entry| {
                had_snapshots
                    && entry.loaded_gen == loaded_gen
                    && entry.mode == mode
                    && entry.plan == plan
                    && entry.mtp == mtp
                    && entry.prompt_len == prepared.lane.open.prompt.len()
                    && entry.prompt_fingerprint == prompt_fingerprint(&prepared.lane.open.prompt)
            });
            self.pick_snapshot_reusing(
                layout,
                &streaming,
                mode,
                plan,
                mtp,
                &prepared.lane.open.prompt,
                cache,
                reusable,
            )
        };
        if layout.kind() == precision::ModelKind::Inkling2 && !has_media {
            if plan.contains(Plan::K_INKLING2_ROT4_KV) {
                let rot4 = if layout.mtp_loaded() {
                    self.inkling2_rot4_lane_memory
                } else {
                    self.inkling2_rot4_plain_lane_memory
                        .or(self.inkling2_rot4_lane_memory)
                };
                if let Some(rot4) = rot4 {
                    apply_inkling2_rot4_budget(
                        &mut prepared.budget,
                        rot4,
                        prepared.lane.open.prompt.len(),
                        0,
                    );
                }
            } else {
                prepared.budget = self.lane_budget(Some(layout), prepared.budget.max_tokens);
            }
        }
        if matches!(prepared.lane.open.qsa_paging, QsaPagingPolicy::Required { .. })
            || prepared.budget.qsa_paged.is_some()
        {
            let can_fulfill = !has_media
                && layout.qsa_layer_count() > 0
                && prepared
                    .lane
                    .open
                    .snapshots
                    .as_ref()
                    .is_some_and(|snapshots| snapshots.scope.can_persist_cold_blocks());
            if !can_fulfill {
                prepared.lane.open.qsa_paging = QsaPagingPolicy::Disabled;
                prepared.budget = prepared.budget.monolithic();
            } else if let Some(mut paged) = prepared.budget.qsa_paged {
                let actual_pool_pages =
                    qsa_serve_required_pool_pages(paged.geometry.full_layers, layout.max_chunk_rows());
                if actual_pool_pages != paged.pool_pages {
                    paged.pool_pages = actual_pool_pages;
                    let candidate = LaneBudget {
                        qsa_paged: Some(paged),
                        ..prepared.budget
                    };
                    let initial_reserve = candidate.reserve(paged.prompt_tokens);
                    let cheaper = candidate
                        .memory(initial_reserve)
                        .zip(candidate.monolithic().memory(initial_reserve))
                        .is_some_and(|(pm, mm)| pm.wired < mm.wired && pm.peak < mm.peak);
                    if cheaper {
                        prepared.budget = candidate;
                        prepared.lane.open.qsa_paging = QsaPagingPolicy::Required {
                            pages: actual_pool_pages,
                        };
                    } else {
                        prepared.budget = prepared.budget.monolithic();
                        prepared.lane.open.qsa_paging = QsaPagingPolicy::Disabled;
                    }
                }
            } else {
                prepared.lane.open.qsa_paging = QsaPagingPolicy::Disabled;
            }
        }
        Ok(())
    }

    fn probe_cache(&self, request: &TextRequest) -> Result<CacheProbe> {
        // Render and check the request like a real one, but read only known state: no
        // weight check, grammar compile or snapshot payload, and no record touched.
        let rendered = self.render(request)?;
        let has_grammar = grammar_spec(request, &rendered.tools, rendered.strict_tools, rendered.starts_in_reasoning)?.is_some();
        let Some(cache) = request.context_store.session_scope(&request.scope) else {
            return Ok(CacheProbe::disabled(rendered.count));
        };
        let Some((layout, width, streaming, dflash2_caps)) = self.loaded_lane() else {
            return Ok(CacheProbe::unknown(rendered.count));
        };
        let greedy = request.sampling.is_greedy_unconstrained()
            || (has_grammar && supports_greedy_constrained_spec(layout.kind(), &request.sampling));
        let has_media = !rendered.media.is_empty();
        if has_media {
            return Ok(CacheProbe::disabled(rendered.count));
        }
        let mode = request.precision.unwrap_or(self.precision);
        let budget = self.lane_budget(Some(layout), rendered.size);
        let sampled_mtp = !greedy
            && supports_sampled_mtp_spec(layout.kind(), mode, &request.sampling);
        let (plan, mtp, _) =
            self.lane_plan(layout, mode, width, &budget, greedy, sampled_mtp, false, dflash2_caps)?;
        let snapshots =
            self.pick_snapshot(layout, &streaming, mode, plan, mtp, &rendered.ids, Some(cache.read_only()));
        Ok(match snapshots {
            Some(snapshots) => CacheProbe::estimated(
                rendered.count,
                snapshots.plan.map_or(0, |(plan, _)| plan.end as u64),
            ),
            None => CacheProbe::disabled(rendered.count),
        })
    }
}

/// A request rendered to prompt tokens and checked against the context window.
struct Rendered {
    ids: Vec<u32>,
    count: u64,
    limit: u64,
    size: u64,
    tools: Vec<ToolDef>,
    tools_enabled: bool,
    strict_tools: bool,
    starts_in_reasoning: bool,
    reasoning_prefix: Vec<u32>,
    media: Vec<MediaAttachment>,
}

/// The output grammar a request needs, if any.
fn grammar_spec(
    request: &TextRequest,
    tools: &[ToolDef],
    strict_tools: bool,
    starts_in_reasoning: bool,
) -> Result<Option<GrammarSpec>> {
    Ok(match &request.sampling.contract {
        OutputContract::Unconstrained if strict_tools => Some(GrammarSpec::ToolCalls {
            tools: tools.to_vec(),
            parallel: request.parallel_tool_calls,
            starts_in_reasoning,
        }),
        OutputContract::Unconstrained => None,
        OutputContract::JsonObject => Some(GrammarSpec::Json {
            schema: None,
            strict: true,
        }),
        OutputContract::JsonSchema {
            canonical_schema_json,
            strict,
            ..
        } => Some(GrammarSpec::Json {
            schema: Some(
                serde_json::from_str(canonical_schema_json)
                    .map_err(|_| crate::text_api::invalid("Invalid JSON Schema"))?,
            ),
            strict: *strict,
        }),
    })
}

impl NativeText {
    fn prepare_inner(&self, request: &TextRequest) -> Result<PreparedText> {
        let Rendered {
            ids,
            count,
            limit,
            size,
            tools,
            tools_enabled,
            strict_tools,
            starts_in_reasoning,
            reasoning_prefix,
            media,
        } = self.render(request)?;
        let has_media = !media.is_empty();
        let requested_mode = request.precision.unwrap_or(self.precision);
        let effective_mode = if has_media {
            PrecisionMode::Exact
        } else {
            requested_mode
        };

        let think_ids = (self.chat.tokenizer.token_to_id(THINK_OPEN), self.chat.tokenizer.token_to_id(THINK_CLOSE));
        let generic_thinking = self.dialect.is_none()
            && (matches!(think_ids, (Some(_), Some(_)))
                || self.chat.template_source().is_some_and(|template| template.contains(THINK_OPEN) && template.contains(THINK_CLOSE)));
        let generic_prefix = generic_thinking && self.chat.tokenizer.decode(&ids[ids.len().saturating_sub(32)..], false)
            .is_ok_and(|text| text.trim_end().ends_with(THINK_OPEN));
        let json_reasoning = if generic_thinking {
            JsonReasoning::ThinkTags { starts_in_reasoning: generic_prefix, open: think_ids.0, close: think_ids.1 }
        } else if starts_in_reasoning {
            JsonReasoning::DialectPrefix
        } else {
            JsonReasoning::None
        };

        let stop_rules = StopRules::from_spec(&request.sampling, &self.chat.eos_token_ids);
        let terminal = stop_rules.terminal_ids();
        let grammar_spec = grammar_spec(request, &tools, strict_tools, starts_in_reasoning)?;
        let grammar = grammar_spec
            .map(|spec| {
                Grammar::compile_with_reasoning(&spec, self.dialect.as_ref(), self.vocabulary(), &terminal, json_reasoning)
                    .map(Arc::new)
            })
            .transpose()
            .map_err(|e| crate::text_api::invalid(e.to_string()))?;
        let reasoning_prefix_tokens = reasoning_prefix.len() as u64;
        let parser = self.dialect.as_ref().map(|dialect| {
            StreamParser::new(ParserConfig {
                dialect: dialect.clone(),
                tools: if tools_enabled { tools } else { Vec::new() },
                starts_in_reasoning,
                reasoning_prefix,
                parallel_tool_calls: request.parallel_tool_calls,
                tools_enabled,
                call_id_prefix: tool_call_prefix(),
            })
        });

        let loaded_snapshot = self.loaded_lane_with_gen();
        let loaded_layout = loaded_snapshot.as_ref().map(|(_, layout, _, _, _)| *layout);
        let mut budget = self.lane_budget(loaded_layout, size);
        if has_media
            && let Some(spec) = self.active_vision_spec()
        {
            let vit_scratch = media
                .iter()
                .map(|m| spec.transient_vit_scratch_bytes(m.input.rows, m.input.grid_thw[0]))
                .max()
                .unwrap_or(0);
            budget.base = budget.base.saturating_add(vit_scratch);
        }
        let vision_bytes = if has_media { self.vision_cold_bytes } else { 0 };
        let mut probe_guard = None;
        let (plan, mtp, dflash2, snapshots, qsa_paging) =
            if let Some((loaded_gen, layout, width, streaming, dflash2_caps)) = loaded_snapshot {
                let greedy = request.sampling.is_greedy_unconstrained()
                    || (grammar.is_some()
                        && supports_greedy_constrained_spec(layout.kind(), &request.sampling));
                let sampled_mtp = !greedy
                    && supports_sampled_mtp_spec(layout.kind(), effective_mode, &request.sampling);
                let (plan, mtp, dflash2) = self.lane_plan(
                    layout,
                    effective_mode,
                    width,
                    &budget,
                    greedy,
                    sampled_mtp,
                    has_media,
                    dflash2_caps,
                )?;
                // A changed checkpoint is an error here, never a snapshot miss. Verify weights
                // before opening any temporary cache scope.
                streaming.verify().map_err(|error| weights_changed(&error))?;
                let cache = (!has_media)
                    .then(|| request.context_store.session_scope(&request.scope))
                    .flatten();
                let (selected_budget, qsa_paging) = select_qsa_paged_budget(
                    budget,
                    self.qsa_paged_lane_memory,
                    has_media,
                    cache.as_ref(),
                    count,
                    layout.max_chunk_rows(),
                );
                budget = selected_budget;
                if layout.kind() == precision::ModelKind::Inkling2
                    && plan.contains(Plan::K_INKLING2_ROT4_KV)
                    && !has_media
                {
                    let rot4 = if layout.mtp_loaded() {
                        self.inkling2_rot4_lane_memory
                    } else {
                        self.inkling2_rot4_plain_lane_memory
                            .or(self.inkling2_rot4_lane_memory)
                    };
                    if let Some(rot4) = rot4 {
                        apply_inkling2_rot4_budget(&mut budget, rot4, ids.len(), 0);
                    }
                }
                let snapshots = if has_media {
                    None
                } else {
                    let mut canonical_chain = BlockChain::default();
                    let mut ragged_chain = BlockChain::default();
                    let snapshots = self.pick_snapshot_with_chains(
                        layout,
                        &streaming,
                        effective_mode,
                        plan,
                        mtp,
                        &ids,
                        cache,
                        &mut canonical_chain,
                        &mut ragged_chain,
                    );
                    if let Some(ref snap) = snapshots
                        && !ids.is_empty()
                    {
                        let key = ids.as_ptr() as usize;
                        let mut guard = self.probe_cache.lock().unwrap();
                        guard.next_token = guard.next_token.wrapping_add(1);
                        let token = guard.next_token;
                        guard.entries.insert(
                            key,
                            CachedProbeChains {
                                token,
                                loaded_gen,
                                mode: effective_mode,
                                plan,
                                mtp,
                                prompt_len: ids.len(),
                                prompt_fingerprint: prompt_fingerprint(&ids),
                                canonical: snap.canonical.clone(),
                                ragged: snap.ragged.clone(),
                                canonical_chain,
                                ragged_chain,
                            },
                        );
                        probe_guard = Some(ProbeCacheGuard {
                            cache: Arc::clone(&self.probe_cache),
                            key,
                            token,
                        });
                    }
                    snapshots
                };
                (plan, mtp, dflash2, snapshots, qsa_paging)
            } else {
                // Model is currently Cold in Phase A. Bind QSA paged admission if eligible,
                // and defer layout/plan/MTP/snapshot binding to Phase C `finalize_loaded`.
                let cache = (!has_media
                    && self.qsa_paged_lane_memory.is_some()
                    && count >= SNAPSHOT_BLOCK as u64)
                    .then(|| request.context_store.session_scope(&request.scope))
                    .flatten();
                let (selected_budget, qsa_paging) = select_qsa_paged_budget(
                    budget,
                    self.qsa_paged_lane_memory,
                    has_media,
                    cache.as_ref(),
                    count,
                    4096,
                );
                budget = selected_budget;
                if !has_media
                    && self.draft.is_none()
                    && effective_mode != PrecisionMode::Exact
                    && let Some(rot4) = self.inkling2_rot4_lane_memory
                {
                    let candidate = vesperforge::precision::candidate_plan_override()
                        .map_err(crate::text_api::invalid)?;
                    if candidate.is_some_and(|plan| plan.contains(Plan::K_INKLING2_ROT4_KV)) {
                        apply_inkling2_rot4_budget(&mut budget, rot4, ids.len(), 0);
                    }
                }
                (vesperforge::precision::Plan::EXACT, false, false, None, qsa_paging)
            };
        let constraint = grammar.map(Constraint::new);
        let readout = Readout {
            mask: constraint.as_ref().map(Constraint::mask),
            spec: request.sampling.clone(),
        };
        let chat = self.chat.clone();
        let decoder = Decoder::new(chat.clone(), |chat| {
            let mut decoder = chat.tokenizer.decode_stream(true);
            Box::new(move |id| decoder.step(id))
        });
        Ok(PreparedText {
            lane: LaneSpec {
                open: SessionOpen {
                    prompt: ids,
                    context: Some(budget.reserve(count) as usize),
                    stop_ids: terminal,
                    mode: effective_mode,
                    plan,
                    mtp,
                    dflash2,
                    snapshots,
                    media,
                    qsa_paging,
                },
                readout,
                limit,
            },
            budget,
            vision_bytes,
            run: Box::new(NativeRun {
                revision: self.revision,
                chat,
                vocab: self.vocab.get().cloned(),
                _probe_guard: probe_guard,
                decoder,
                parser,
                think_parser: generic_thinking.then(|| (ThinkParser::new(generic_prefix), think_ids)),
                reasoning_prefix_tokens,
                inkling_controls: self.dialect.as_ref()
                    .filter(|dialect| dialect.kind == DialectKind::Inkling2)
                    .map(|dialect| dialect.ids.clone()),
                constraint,
                stop_rules,
                id: request.id.clone(),
                input_tokens: count,
                cached_tokens: 0,
                tip: None,
                limit,
                tokens: Vec::new(),
                text: String::new(),
            }),
        })
    }

    fn active_vision_spec(&self) -> Option<&VisionSpec> {
        self.vision_active
            .load(Ordering::Relaxed)
            .then(|| self.vision_spec.as_deref())
            .flatten()
    }

    fn render(&self, request: &TextRequest) -> Result<Rendered> {
        let parsed_tools = dialect::canonical_tools(&request.tools)
            .map_err(|e| crate::text_api::invalid(e.to_string()))?;
        let (tools, tools_enabled, strict_tools) =
            resolve_tool_choice(parsed_tools, &request.tool_choice)?;

        let active_vision = self.active_vision_spec();
        let (ids, starts_in_reasoning, reasoning_prefix, media) =
            if let Some(dialect) = &self.dialect {
                let mut collector = MediaCollector::new(
                    active_vision,
                    &self.decode_gate,
                    &self.decoded_cache,
                );
                let mut items = Vec::new();
                if let Some(instructions) = &request.instructions {
                    items.push(HistoryItem::System(instructions.clone()));
                }
                for turn in &request.history {
                    append_history_items_with_media(&turn.input, &mut items, &mut collector)?;
                    items.push(HistoryItem::Assistant(stored_turn_assistant(turn)?));
                }
                append_history_items_with_media(&request.input, &mut items, &mut collector)?;
                let plan = render_dialect_prompt(
                    dialect,
                    &items,
                    tools.clone(),
                    &request.reasoning,
                    request.parallel_tool_calls,
                    &ChatCodec(&self.chat),
                )?;
                let attachments: Vec<MediaAttachment> = plan
                    .media
                    .into_iter()
                    .map(|placement| MediaAttachment {
                        input: Arc::clone(&collector.images[placement.image_index]),
                        offset: placement.offset,
                        first_row: placement.first_row,
                        rows: placement.rows,
                    })
                    .collect();
                (plan.ids, plan.starts_in_reasoning, plan.reasoning_prefix, attachments)
            } else {
                if tools_enabled {
                    return Err(unsupported(
                        "The checkpoint has no tool-calling dialect binding",
                    ));
                }
                let mut transcript = Vec::new();
                if let Some(instructions) = &request.instructions {
                    transcript.push(json!({"role":"system","content":instructions}));
                }
                for turn in &request.history {
                    messages(&turn.input, &mut transcript)?;
                    messages(&json!(turn.output), &mut transcript)?;
                }
                messages(&request.input, &mut transcript)?;
                let systems: Vec<_> = transcript.iter()
                    .filter(|item| item["role"] == "system")
                    .filter_map(|item| item["content"].as_str())
                    .collect();
                if systems.len() > 1 {
                    let content = systems.join("\n\n");
                    transcript.retain(|item| item["role"] != "system");
                    transcript.insert(0, json!({"role":"system","content":content}));
                }
                let ids = self.chat.transcript(&transcript, reasoning_enabled(&request.reasoning)).map_err(|_| {
                    crate::text_api::invalid("The checkpoint could not render the input")
                })?;
                (ids, false, Vec::new(), Vec::new())
            };

        if !media.is_empty() {
            let Some(spec) = active_vision else {
                return Err(crate::text_api::invalid(
                    "This model does not support image inputs",
                ));
            };
            if spec.flavor() == VisionFlavor::Inkling2 {
                let Some(dialect) = &self.dialect else {
                    return Err(crate::text_api::invalid(
                        "Inkling 2 vision requires an Inkling 2 dialect",
                    ));
                };
                let Some(content_image_id) = dialect.ids.inkling2.as_ref().and_then(|i| i.image)
                else {
                    return Err(crate::text_api::invalid(
                        "Inkling 2 tokenizer lacks <|content_image|> control token",
                    ));
                };
                let Some(end_message_id) = dialect.ids.turn_end else {
                    return Err(crate::text_api::invalid(
                        "Inkling 2 tokenizer lacks <|end_message|> control token",
                    ));
                };
                let image_pad = spec.vision_control_tokens().image_pad;
                if media.iter().any(|m| m.input.is_video) {
                    return Err(crate::text_api::invalid(
                        "This model does not support video inputs",
                    ));
                }
                let n_content_image = ids.iter().filter(|&&id| id == content_image_id).count();
                let n_img_pad = ids.iter().filter(|&&id| id == image_pad).count();
                let expected_img_pads: usize = media.iter().map(|m| m.rows).sum();
                let spans_ok = media.iter().all(|m| {
                    m.offset > 0
                        && m.offset.checked_add(m.rows).is_some_and(|end| end < ids.len())
                        && ids[m.offset - 1] == content_image_id
                        && ids[m.offset + m.rows] == end_message_id
                        && ids[m.offset..m.offset + m.rows].iter().all(|&id| id == image_pad)
                });
                if !spans_ok || n_content_image != media.len() || n_img_pad != expected_img_pads {
                    return Err(crate::text_api::invalid(
                        "Multimodal prompt contains unexpected vision control tokens",
                    ));
                }
            } else if spec.flavor() == VisionFlavor::DeepSeek41 {
                if media.iter().any(|m| m.input.is_video) {
                    return Err(crate::text_api::invalid(
                        "This model does not support video inputs",
                    ));
                }
                let image_pad = spec.vision_control_tokens().image_pad;
                let n_img_pad = ids.iter().filter(|&&id| id == image_pad).count();
                let expected_img_pads: usize = media.iter().map(|m| m.rows).sum();
                let mut prev_end = 0usize;
                let mut spans_ok = true;
                for m in &media {
                    let Some(end) = m.offset.checked_add(m.rows) else {
                        spans_ok = false;
                        break;
                    };
                    if m.first_row != 0
                        || m.rows < 4
                        || m.offset < prev_end
                        || end > ids.len()
                        || !ids[m.offset..end].iter().all(|&id| id == image_pad)
                    {
                        spans_ok = false;
                        break;
                    }
                    prev_end = end;
                }
                if !spans_ok || n_img_pad != expected_img_pads {
                    return Err(crate::text_api::invalid(
                        "Multimodal prompt contains unexpected vision control tokens",
                    ));
                }
            } else {
                let v = spec.vision_control_tokens();
                let mut n_vis_start = 0usize;
                let mut n_vis_end = 0usize;
                let mut n_vid_start = 0usize;
                let mut n_vid_end = 0usize;
                let mut n_img_pad = 0usize;
                let mut n_vid_pad = 0usize;
                let distinct_video_delims = v.video_start != v.vision_start || v.video_end != v.vision_end;
                for &id in &ids {
                    if id == v.vision_start {
                        n_vis_start += 1;
                    } else if id == v.vision_end {
                        n_vis_end += 1;
                    } else if distinct_video_delims && id == v.video_start {
                        n_vid_start += 1;
                    } else if distinct_video_delims && id == v.video_end {
                        n_vid_end += 1;
                    } else if id == v.image_pad {
                        n_img_pad += 1;
                    } else if id == v.video_pad {
                        n_vid_pad += 1;
                    }
                }
                let total_visual_blocks = media.len();
                let unique_videos = media
                    .iter()
                    .filter(|m| m.input.is_video && m.first_row == 0)
                    .count();
                let expected_img_pads: usize = media
                    .iter()
                    .filter(|m| !m.input.is_video)
                    .map(|m| m.rows)
                    .sum();
                let expected_vid_pads: usize = media
                    .iter()
                    .filter(|m| m.input.is_video)
                    .map(|m| m.rows)
                    .sum();
                let delims_ok = n_vis_start == total_visual_blocks
                    && n_vis_end == total_visual_blocks
                    && (!distinct_video_delims
                        || (n_vid_start == unique_videos && n_vid_end == unique_videos));
                if !delims_ok || n_img_pad != expected_img_pads || n_vid_pad != expected_vid_pads {
                    return Err(crate::text_api::invalid(
                        "Multimodal prompt contains unexpected vision control tokens",
                    ));
                }
            }
        }

        let count = ids.len() as u64;
        let context = self.model.max_position_embeddings;
        let limit = if request.generate {
            request
                .sampling
                .max_output_tokens
                .unwrap_or_else(|| context.saturating_sub(count))
        } else {
            0
        };
        let size = count
            .checked_add(limit)
            .filter(|&n| n <= context && n != 0)
            .ok_or_else(crate::backend::context_length_exceeded)?;
        if count == 0 || request.generate && limit == 0 {
            return Err(crate::backend::context_length_exceeded());
        }
        Ok(Rendered {
            ids,
            count,
            limit,
            size,
            tools,
            tools_enabled,
            strict_tools,
            starts_in_reasoning,
            reasoning_prefix,
            media,
        })
    }

    fn loaded_lane(&self) -> Option<(TextLayout, usize, StreamingWeights, (bool, bool, bool, bool))> {
        self.loaded_lane_with_gen()
            .map(|(_, layout, width, streaming, caps)| (layout, width, streaming, caps))
    }

    fn loaded_lane_with_gen(&self) -> Option<(u64, TextLayout, usize, StreamingWeights, (bool, bool, bool, bool))> {
        let guard = self.loaded.read().unwrap();
        guard.1.as_ref().map(|meta| {
            (
                guard.0,
                meta.layout,
                meta.width,
                meta.streaming_weights.clone(),
                (
                    meta.dflash2_loaded,
                    meta.has_qwen27_dflash2_nax_qmv,
                    meta.has_nax_sdpa,
                    meta.has_inkling2_rot4_kv,
                ),
            )
        })
    }

    /// Memory of one lane of `size` tokens, on the loaded layout when there is one.
    fn lane_budget(&self, layout: Option<TextLayout>, size: u64) -> LaneBudget {
        let (lane_base_bytes, lane_bytes_per_token) = match layout {
            Some(layout) => self
                .inkling2_plain_lane_memory
                .filter(|_| !layout.mtp_loaded())
                .unwrap_or((self.lane_base_bytes, self.lane_bytes_per_token)),
            None => (self.lane_base_bytes, self.lane_bytes_per_token),
        };
        LaneBudget {
            base: lane_base_bytes,
            per_token: lane_bytes_per_token,
            step_tokens: self.lane_reserve_tokens,
            max_tokens: size,
            growth_peak_per_token: self.lane_growth_peak_per_token,
            deepseek41: self.deepseek41_lane_memory,
            qsa_paged: None,
        }
    }

    /// Precision plan, native MTP and external DFlash2 selection for a lane.
    /// Media lanes always run on `Plan::EXACT` with `mtp = false` and `dflash2 = false`.
    #[allow(clippy::too_many_arguments)]
    fn lane_plan(
        &self,
        layout: TextLayout,
        mode: PrecisionMode,
        width: usize,
        budget: &LaneBudget,
        greedy: bool,
        sampled_mtp: bool,
        has_media: bool,
        dflash2_caps: (bool, bool, bool, bool),
    ) -> Result<(Plan, bool, bool)> {
        select_lane_plan(
            layout.kind(),
            layout.mtp_loaded(),
            mode,
            width,
            budget,
            greedy,
            sampled_mtp,
            has_media,
            dflash2_caps,
        )
    }

    /// Snapshot keys of a lane and the snapshot `cache` holds for its prompt. It reads only the
    /// cache index and checks no weights.
    #[allow(clippy::too_many_arguments)]
    fn pick_snapshot(
        &self,
        layout: TextLayout,
        streaming: &StreamingWeights,
        mode: PrecisionMode,
        plan: Plan,
        mtp: bool,
        ids: &[u32],
        cache: Option<CacheScope>,
    ) -> Option<Snapshots> {
        let mut canonical_chain = BlockChain::default();
        let mut ragged_chain = BlockChain::default();
        self.pick_snapshot_with_chains(
            layout,
            streaming,
            mode,
            plan,
            mtp,
            ids,
            cache,
            &mut canonical_chain,
            &mut ragged_chain,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn pick_snapshot_reusing(
        &self,
        layout: TextLayout,
        streaming: &StreamingWeights,
        mode: PrecisionMode,
        plan: Plan,
        mtp: bool,
        ids: &[u32],
        cache: Option<CacheScope>,
        cached: Option<CachedProbeChains>,
    ) -> Option<Snapshots> {
        let Some(weights) = layout.source_weight_fingerprint() else {
            return None;
        };
        let canonical = layout.session_cache_domain_for_mode(weights, plan, mode, mtp, false);
        let ragged = layout.session_cache_domain_for_mode(weights, plan, mode, mtp, true);
        let (mut canonical_chain, mut ragged_chain) = match cached {
            Some(entry) if entry.canonical == canonical && entry.ragged == ragged => {
                (entry.canonical_chain, entry.ragged_chain)
            }
            _ => (BlockChain::default(), BlockChain::default()),
        };
        self.pick_snapshot_with_chains(
            layout,
            streaming,
            mode,
            plan,
            mtp,
            ids,
            cache,
            &mut canonical_chain,
            &mut ragged_chain,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn pick_snapshot_with_chains(
        &self,
        layout: TextLayout,
        streaming: &StreamingWeights,
        mode: PrecisionMode,
        plan: Plan,
        mtp: bool,
        ids: &[u32],
        cache: Option<CacheScope>,
        canonical_chain: &mut BlockChain,
        ragged_chain: &mut BlockChain,
    ) -> Option<Snapshots> {
        let vision_pads: Vec<u32> = self
            .active_vision_spec()
            .map_or_else(Vec::new, |spec| spec.vision_pad_tokens().to_vec());
        layout
            .source_weight_fingerprint()
            .zip(cache)
            .map(|(weights, scope)| {
                let scope = if vision_pads.is_empty() {
                    scope
                } else {
                    scope.with_vision_pad_tokens(vision_pads.clone())
                };
                let canonical = layout.session_cache_domain_for_mode(weights, plan, mode, mtp, false);
                let ragged = layout.session_cache_domain_for_mode(weights, plan, mode, mtp, true);
                let boundaries = layout.prefill_boundaries(ids.len());
                let picked = text_engine::pick_snapshot(
                    mode,
                    scope.probe_with_chain(&canonical, canonical_chain, ids, &boundaries),
                    || scope.probe_ragged_with_chains(&canonical, &ragged, canonical_chain, ragged_chain, ids, &boundaries),
                    |plan| plan.end,
                );
                Snapshots {
                    scope,
                    canonical,
                    ragged,
                    plan: picked,
                    restored: None,
                    weights: streaming.clone(),
                }
            })
    }
}

// The parser appends an underscore and a decimal u32 item index.
fn tool_call_prefix() -> String {
    format!("call_{}", URL_SAFE_NO_PAD.encode(uuid::Uuid::new_v4().as_bytes()))
}

self_cell::self_cell! {
    /// The loaded model and the sessions of every text lane, on the device thread.
    struct OwnedDevice {
        owner: Rc<TextModel>,
        #[not_covariant]
        dependent: ModelDevice,
    }
}

impl Device for OwnedDevice {
    fn decode_width(&self) -> usize {
        self.with_dependent(|_, device| device.decode_width())
    }

    fn allows_mtp(&self, plan: vesperforge::precision::Plan) -> bool {
        self.with_dependent(|_, device| device.allows_mtp(plan))
    }

    fn allows_dflash2(&self, plan: vesperforge::precision::Plan, width: usize) -> bool {
        self.with_dependent(|_, device| device.allows_dflash2(plan, width))
    }

    fn batch_mtp(&self) -> bool {
        self.with_dependent(|_, device| device.batch_mtp())
    }

    fn defers_prefill(&self) -> bool {
        self.with_dependent(|_, device| device.defers_prefill())
    }

    fn batch_copy(&self) -> bool {
        self.with_dependent(|_, device| device.batch_copy())
    }

    fn open(&mut self, slot: usize, open: SessionOpen) -> std::result::Result<Opened, TextError> {
        self.with_dependent_mut(|_, device| device.open(slot, open))
    }
    fn close(&mut self, slot: usize) {
        self.with_dependent_mut(|_, device| device.close(slot));
    }
    fn retire(&mut self, slot: usize) -> bool {
        self.with_dependent_mut(|_, device| device.retire(slot))
    }
    fn retired_due(&self, slots: &[usize]) -> Option<&'static str> {
        self.with_dependent(|_, device| device.retired_due(slots))
    }
    fn release_retired(&mut self, reason: &'static str) {
        self.with_dependent_mut(|_, device| device.release_retired(reason));
    }
    fn set_context_limit(&mut self, slot: usize, context_len: usize) -> std::result::Result<(), TextError> {
        self.with_dependent_mut(|_, device| device.set_context_limit(slot, context_len))
    }
    fn facts(&self, slot: usize) -> Facts {
        self.with_dependent(|_, device| device.facts(slot))
    }
    fn prefill(&mut self, slot: usize, readout: &Readout) -> std::result::Result<Option<u32>, TextError> {
        self.with_dependent_mut(|_, device| device.prefill(slot, readout))
    }
    fn prefill_cohort(&mut self, slots: &[usize], readouts: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> {
        self.with_dependent_mut(|_, device| device.prefill_cohort(slots, readouts))
    }
    fn prefill_until(
        &mut self, slots: &[usize], readouts: &[Readout], stop: &mut dyn FnMut(Duration) -> bool,
    ) -> Option<Vec<std::result::Result<CohortPrefill, TextError>>> {
        self.with_dependent_mut(|_, device| device.prefill_until(slots, readouts, stop))
    }
    fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
        self.with_dependent_mut(|_, device| device.decode(lanes))
    }
    fn decode_sampled(&mut self, lanes: &[(usize, u32, Readout)]) -> Vec<std::result::Result<u32, TextError>> {
        self.with_dependent_mut(|_, device| device.decode_sampled(lanes))
    }
    fn decode_one(&mut self, slot: usize, token: u32, readout: &Readout) -> std::result::Result<u32, TextError> {
        self.with_dependent_mut(|_, device| device.decode_one(slot, token, readout))
    }
    fn mtp_draft(&mut self, slot: usize, token: u32) -> std::result::Result<u32, TextError> {
        self.with_dependent_mut(|_, device| device.mtp_draft(slot, token))
    }
    fn mtp_draft_batch(&mut self, lanes: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
        self.with_dependent_mut(|_, device| device.mtp_draft_batch(lanes))
    }
    fn mtp_verify(&mut self, lanes: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> {
        self.with_dependent_mut(|_, device| device.mtp_verify(lanes))
    }
    fn mtp_verify_constrained(
        &mut self,
        slot: usize,
        token: u32,
        draft: u32,
        max_rows: usize,
        constraint: &mut Constraint,
    ) -> std::result::Result<MtpStep, TextError> {
        self.with_dependent_mut(|_, device| {
            device.mtp_verify_constrained(slot, token, draft, max_rows, constraint)
        })
    }
    fn supports_sampled_mtp(&self) -> bool {
        self.with_dependent(|_, device| device.supports_sampled_mtp())
    }
    fn mtp_draft_sampled(
        &mut self,
        slot: usize,
        token: u32,
        readout: &Readout,
    ) -> std::result::Result<u32, TextError> {
        self.with_dependent_mut(|_, device| device.mtp_draft_sampled(slot, token, readout))
    }
    fn mtp_verify_sampled(
        &mut self,
        slot: usize,
        token: u32,
        draft: u32,
        max_rows: usize,
        readout: &Readout,
        constraint: Option<&mut Constraint>,
    ) -> std::result::Result<MtpStep, TextError> {
        self.with_dependent_mut(|_, device| {
            device.mtp_verify_sampled(slot, token, draft, max_rows, readout, constraint)
        })
    }
    fn mtp_verify_sampled_batch(
        &mut self,
        lanes: &[(usize, u32, u32, usize, Readout)],
    ) -> Vec<std::result::Result<MtpStep, TextError>> {
        self.with_dependent_mut(|_, device| device.mtp_verify_sampled_batch(lanes))
    }
    fn dflash2_propose(
        &mut self,
        slot: usize,
        token: u32,
        readout: &Readout,
    ) -> std::result::Result<bool, TextError> {
        self.with_dependent_mut(|_, device| device.dflash2_propose(slot, token, readout))
    }
    fn dflash2_verify(
        &mut self,
        slot: usize,
        token: u32,
        max_rows: usize,
        readout: &Readout,
    ) -> std::result::Result<vesperforge::text::DFlash2Step, TextError> {
        self.with_dependent_mut(|_, device| device.dflash2_verify(slot, token, max_rows, readout))
    }
    fn dflash2_verify_constrained(
        &mut self,
        slot: usize,
        token: u32,
        max_rows: usize,
        readout: &Readout,
        constraint: &mut Constraint,
    ) -> std::result::Result<vesperforge::text::DFlash2Step, TextError> {
        self.with_dependent_mut(|_, device| {
            device.dflash2_verify_constrained(slot, token, max_rows, readout, constraint)
        })
    }
    fn replay_exact(&mut self, slot: usize, token: u32) -> std::result::Result<u32, TextError> {
        self.with_dependent_mut(|_, device| device.replay_exact(slot, token))
    }
    fn copy_step(&mut self, slot: usize, token: u32, max_rows: usize) -> std::result::Result<CopyStep, TextError> {
        self.with_dependent_mut(|_, device| device.copy_step(slot, token, max_rows))
    }
    fn copy_batch(&mut self, lanes: &[(usize, u32, usize)]) -> std::result::Result<Vec<vesperforge::text::DeepSeekCopyStep>, TextError> {
        self.with_dependent_mut(|_, device| device.copy_batch(lanes))
    }
    fn supports_sampled_copy(&self) -> bool {
        self.with_dependent(|_, device| device.supports_sampled_copy())
    }
    fn copy_sampled_ready(&self, slot: usize) -> bool {
        self.with_dependent(|_, device| device.copy_sampled_ready(slot))
    }
    fn copy_step_sampled(
        &mut self,
        slot: usize,
        token: u32,
        max_rows: usize,
        readout: &Readout,
    ) -> std::result::Result<Option<vesperforge::text::DeepSeekCopyStep>, TextError> {
        self.with_dependent_mut(|_, device| device.copy_step_sampled(slot, token, max_rows, readout))
    }
    fn copy_batch_sampled(
        &mut self,
        lanes: &[(usize, u32, usize, Readout)],
    ) -> std::result::Result<Vec<vesperforge::text::DeepSeekCopyStep>, TextError> {
        self.with_dependent_mut(|_, device| device.copy_batch_sampled(lanes))
    }
    fn restart_snapshot_prefill(&mut self, slot: usize) -> std::result::Result<(), TextError> {
        self.with_dependent_mut(|_, device| device.restart_snapshot_prefill(slot))
    }
    fn can_suspend_slot(&self, slot: usize) -> bool {
        self.with_dependent(|_, device| device.can_suspend_slot(slot))
    }
    fn suspend_slot(
        &mut self,
        slot: usize,
        ragged: bool,
        deadline: std::time::Instant,
    ) -> std::result::Result<Option<vesperforge::text_engine::SuspendedDeviceState>, TextError> {
        self.with_dependent_mut(|_, device| device.suspend_slot(slot, ragged, deadline))
    }
    fn resume_slot(
        &mut self,
        slot: usize,
        state: vesperforge::text_engine::SuspendedDeviceState,
        context: Option<usize>,
    ) -> std::result::Result<Opened, TextError> {
        self.with_dependent_mut(|_, device| device.resume_slot(slot, state, context))
    }
    fn capture(&mut self, slot: usize, ragged: bool) -> std::result::Result<Option<[u8; 32]>, TextError> {
        self.with_dependent_mut(|_, device| device.capture(slot, ragged))
    }
    fn host_cache_memory(&self) -> Option<(u64, u64)> {
        self.with_dependent(|_, device| device.host_cache_memory())
    }
    fn resident_weight_bytes(&self) -> Option<u64> {
        self.with_dependent(|_, device| device.resident_weight_bytes())
    }
    fn streamed_table_bytes(&self) -> u64 {
        self.with_dependent(|_, device| device.streamed_table_bytes())
    }
    fn take_evicted_table_bytes(&mut self) -> u64 {
        self.with_dependent_mut(|_, device| device.take_evicted_table_bytes())
    }
    fn needs_vision_load(&self, open: &SessionOpen) -> bool {
        self.with_dependent(|_, device| device.needs_vision_load(open))
    }
    fn vision_resident_bytes(&self) -> u64 {
        self.with_dependent(|_, device| device.vision_resident_bytes())
    }
    fn evict_idle_vision(&mut self, idle_for: Duration) -> u64 {
        self.with_dependent_mut(|_, device| device.evict_idle_vision(idle_for))
    }
    fn evict_tables_only(&mut self) -> u64 {
        self.with_dependent_mut(|_, device| device.evict_tables_only())
    }
    fn evict(&mut self) -> u64 {
        self.with_dependent_mut(|_, device| device.evict())
    }
    fn now(&self) -> Duration {
        self.with_dependent(|_, device| device.now())
    }
}

// Drop after the partially loaded model so the unload barrier returns its memory.
struct TextLoadSlot(Option<vesperforge::governor::WiredSlotId>);

impl Drop for TextLoadSlot {
    fn drop(&mut self) {
        if let Some(slot) = self.0.take() {
            let _ =
                vesperforge::governor::WiredLimitArbiter::global().retire_slot(slot);
        }
    }
}

struct ArbiterDevice<D: Device = OwnedDevice> {
    inner: Option<D>,
    slot: Option<vesperforge::governor::WiredSlotId>,
    loaded: Arc<RwLock<(u64, Option<LoadedMeta>)>>,
    generation: u64,
    extra_resident_bytes: u64,
    extra_peak_bytes: u64,
    vision_cold_bytes: u64,
    vision_resident_bytes: Arc<AtomicU64>,
    wired_target: Option<u64>,
    auto_wired_ceiling: Option<u64>,
    cache_limit: Option<u64>,
}

fn auto_wired_working_set_ceiling(
    explicit_wired_limit: Option<u64>,
    limits: Option<[u64; 4]>,
) -> Option<u64> {
    if explicit_wired_limit.is_some() {
        return None;
    }
    limits.map(|values| values[0]).filter(|&recommended| recommended > 0)
}

fn clamp_auto_wired_target(
    planned_wired: Option<u64>,
    explicit_wired_limit: Option<u64>,
    limits: Option<[u64; 4]>,
) -> Option<u64> {
    match (planned_wired, auto_wired_working_set_ceiling(explicit_wired_limit, limits)) {
        (Some(target), Some(recommended)) => Some(target.min(recommended)),
        (planned, _) => planned,
    }
}

impl<D: Device> ArbiterDevice<D> {
    fn inner(&self) -> &D {
        self.inner.as_ref().expect("active arbiter device")
    }

    fn inner_mut(&mut self) -> &mut D {
        self.inner.as_mut().expect("active arbiter device")
    }

    fn update_vision_demand(&self, vision: u64) -> std::result::Result<(), String> {
        let slot = self.slot.ok_or("missing text allocator slot")?;
        let resident = self.inner().resident_weight_bytes().unwrap_or(0);
        vesperforge::governor::WiredLimitArbiter::global().update_slot(
            slot,
            vesperforge::governor::WiredDemand {
                resident_wired_bytes: resident.saturating_add(self.extra_resident_bytes).saturating_add(vision),
                target_wired_bytes: self.wired_target.map(|target| {
                    let total = target.saturating_add(vision);
                    self.auto_wired_ceiling.map_or(total, |cap| total.min(cap))
                }),
                cache_limit_bytes: self.cache_limit,
            },
        )
    }

    fn sync_vision_demand(&self, previous: u64) {
        let actual = self.vision_resident_bytes();
        if let Err(error) = self.update_vision_demand(actual).and_then(|()| {
            vesperforge::governor::WiredLimitArbiter::global().settle_wired_limit()
        }) {
            eprintln!("vesperforge: vision allocator demand update failed: {error}");
        }
        let mut guard = self.loaded.write().unwrap();
        if guard.0 == self.generation && let Some(meta) = &mut guard.1 {
            meta.resident.wired = meta.resident.wired.saturating_sub(previous).saturating_add(actual);
            meta.resident.peak = meta.resident.peak.saturating_sub(previous).saturating_add(actual);
            self.vision_resident_bytes.store(actual, Ordering::Release);
        }
    }

}

impl<D: Device> Drop for ArbiterDevice<D> {
    fn drop(&mut self) {
        if let Err(error) = self.unload() {
            if let Some(slot) = self.slot.take() {
                let _ = vesperforge::governor::WiredLimitArbiter::global().retire_slot(slot);
            }
            eprintln!("vesperforge: text unload failed: {error}");
        }
    }
}

impl<D: Device> Device for ArbiterDevice<D> {
    fn decode_width(&self) -> usize {
        self.inner().decode_width()
    }

    fn unload(&mut self) -> std::result::Result<(), String> {
        let arbiter = vesperforge::governor::WiredLimitArbiter::global();
        if let Some(slot) = self.slot {
            arbiter.sync_before_unload()?;
            self.inner.take();
            {
                let mut guard = self.loaded.write().unwrap();
                if guard.0 == self.generation {
                    if let Some(weights) = guard.1.as_ref().and_then(|meta| meta.snapshot_weights()) {
                        vesperforge::context_store::memory::clear_weights_all(weights);
                    }
                    guard.1 = None;
                    self.vision_resident_bytes.store(0, Ordering::Release);
                }
            }
            arbiter.complete_unload_barrier(slot)?;
            self.slot = None;
        }
        Ok(())
    }

    fn allows_mtp(&self, plan: vesperforge::precision::Plan) -> bool {
        self.inner().allows_mtp(plan)
    }

    fn allows_dflash2(&self, plan: vesperforge::precision::Plan, width: usize) -> bool {
        self.inner().allows_dflash2(plan, width)
    }

    fn open(&mut self, slot: usize, open: SessionOpen) -> std::result::Result<Opened, TextError> {
        if !self.inner().needs_vision_load(&open) {
            return self.inner_mut().open(slot, open);
        }
        if self.vision_cold_bytes == 0 {
            return Err(TextError::wired_admission("Vision weight size is unavailable".into()));
        }
        self.update_vision_demand(self.vision_cold_bytes).map_err(TextError::wired_admission)?;
        let result = self.inner_mut().open(slot, open);
        self.sync_vision_demand(0);
        result
    }
    fn close(&mut self, slot: usize) {
        self.inner_mut().close(slot)
    }
    fn retire(&mut self, slot: usize) -> bool {
        self.inner_mut().retire(slot)
    }
    fn retired_due(&self, slots: &[usize]) -> Option<&'static str> {
        self.inner().retired_due(slots)
    }
    fn release_retired(&mut self, reason: &'static str) {
        self.inner_mut().release_retired(reason)
    }
    fn set_context_limit(&mut self, slot: usize, context_len: usize) -> std::result::Result<(), TextError> {
        self.inner_mut().set_context_limit(slot, context_len)
    }
    fn facts(&self, slot: usize) -> Facts {
        self.inner().facts(slot)
    }
    fn batch_mtp(&self) -> bool {
        self.inner().batch_mtp()
    }
    fn defers_prefill(&self) -> bool {
        self.inner().defers_prefill()
    }
    fn batch_copy(&self) -> bool {
        self.inner().batch_copy()
    }
    fn prefill(&mut self, slot: usize, readout: &Readout) -> std::result::Result<Option<u32>, TextError> {
        self.inner_mut().prefill(slot, readout)
    }
    fn prefill_cohort(&mut self, slots: &[usize], readouts: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> {
        self.inner_mut().prefill_cohort(slots, readouts)
    }
    fn prefill_until(
        &mut self, slots: &[usize], readouts: &[Readout], stop: &mut dyn FnMut(Duration) -> bool,
    ) -> Option<Vec<std::result::Result<CohortPrefill, TextError>>> {
        self.inner_mut().prefill_until(slots, readouts, stop)
    }
    fn decode(&mut self, lanes: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
        self.inner_mut().decode(lanes)
    }
    fn decode_sampled(&mut self, lanes: &[(usize, u32, Readout)]) -> Vec<std::result::Result<u32, TextError>> {
        self.inner_mut().decode_sampled(lanes)
    }
    fn decode_one(&mut self, slot: usize, token: u32, readout: &Readout) -> std::result::Result<u32, TextError> {
        self.inner_mut().decode_one(slot, token, readout)
    }
    fn mtp_draft(&mut self, slot: usize, token: u32) -> std::result::Result<u32, TextError> {
        self.inner_mut().mtp_draft(slot, token)
    }
    fn mtp_draft_batch(&mut self, lanes: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
        self.inner_mut().mtp_draft_batch(lanes)
    }
    fn mtp_verify(&mut self, lanes: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> {
        self.inner_mut().mtp_verify(lanes)
    }
    fn mtp_verify_constrained(
        &mut self,
        slot: usize,
        token: u32,
        draft: u32,
        max_rows: usize,
        constraint: &mut Constraint,
    ) -> std::result::Result<MtpStep, TextError> {
        self.inner_mut().mtp_verify_constrained(slot, token, draft, max_rows, constraint)
    }
    fn supports_sampled_mtp(&self) -> bool {
        self.inner().supports_sampled_mtp()
    }
    fn mtp_draft_sampled(
        &mut self,
        slot: usize,
        token: u32,
        readout: &Readout,
    ) -> std::result::Result<u32, TextError> {
        self.inner_mut().mtp_draft_sampled(slot, token, readout)
    }
    fn mtp_verify_sampled(
        &mut self,
        slot: usize,
        token: u32,
        draft: u32,
        max_rows: usize,
        readout: &Readout,
        constraint: Option<&mut Constraint>,
    ) -> std::result::Result<MtpStep, TextError> {
        self.inner_mut()
            .mtp_verify_sampled(slot, token, draft, max_rows, readout, constraint)
    }
    fn mtp_verify_sampled_batch(
        &mut self,
        lanes: &[(usize, u32, u32, usize, Readout)],
    ) -> Vec<std::result::Result<MtpStep, TextError>> {
        self.inner_mut().mtp_verify_sampled_batch(lanes)
    }
    fn dflash2_propose(
        &mut self,
        slot: usize,
        token: u32,
        readout: &Readout,
    ) -> std::result::Result<bool, TextError> {
        self.inner_mut().dflash2_propose(slot, token, readout)
    }
    fn dflash2_verify(
        &mut self,
        slot: usize,
        token: u32,
        max_rows: usize,
        readout: &Readout,
    ) -> std::result::Result<vesperforge::text::DFlash2Step, TextError> {
        self.inner_mut().dflash2_verify(slot, token, max_rows, readout)
    }
    fn dflash2_verify_constrained(
        &mut self,
        slot: usize,
        token: u32,
        max_rows: usize,
        readout: &Readout,
        constraint: &mut Constraint,
    ) -> std::result::Result<vesperforge::text::DFlash2Step, TextError> {
        self.inner_mut().dflash2_verify_constrained(slot, token, max_rows, readout, constraint)
    }
    fn replay_exact(&mut self, slot: usize, token: u32) -> std::result::Result<u32, TextError> {
        self.inner_mut().replay_exact(slot, token)
    }
    fn copy_step(&mut self, slot: usize, token: u32, max_rows: usize) -> std::result::Result<CopyStep, TextError> {
        self.inner_mut().copy_step(slot, token, max_rows)
    }
    fn copy_batch(&mut self, lanes: &[(usize, u32, usize)]) -> std::result::Result<Vec<vesperforge::text::DeepSeekCopyStep>, TextError> {
        self.inner_mut().copy_batch(lanes)
    }
    fn supports_sampled_copy(&self) -> bool {
        self.inner().supports_sampled_copy()
    }
    fn copy_sampled_ready(&self, slot: usize) -> bool {
        self.inner().copy_sampled_ready(slot)
    }
    fn copy_step_sampled(
        &mut self,
        slot: usize,
        token: u32,
        max_rows: usize,
        readout: &Readout,
    ) -> std::result::Result<Option<vesperforge::text::DeepSeekCopyStep>, TextError> {
        self.inner_mut().copy_step_sampled(slot, token, max_rows, readout)
    }
    fn copy_batch_sampled(
        &mut self,
        lanes: &[(usize, u32, usize, Readout)],
    ) -> std::result::Result<Vec<vesperforge::text::DeepSeekCopyStep>, TextError> {
        self.inner_mut().copy_batch_sampled(lanes)
    }
    fn restart_snapshot_prefill(&mut self, slot: usize) -> std::result::Result<(), TextError> {
        self.inner_mut().restart_snapshot_prefill(slot)
    }
    fn can_suspend_slot(&self, slot: usize) -> bool {
        self.inner().can_suspend_slot(slot)
    }
    fn suspend_slot(
        &mut self,
        slot: usize,
        ragged: bool,
        deadline: std::time::Instant,
    ) -> std::result::Result<Option<vesperforge::text_engine::SuspendedDeviceState>, TextError> {
        self.inner_mut().suspend_slot(slot, ragged, deadline)
    }
    fn resume_slot(
        &mut self,
        slot: usize,
        state: vesperforge::text_engine::SuspendedDeviceState,
        context: Option<usize>,
    ) -> std::result::Result<Opened, TextError> {
        self.inner_mut().resume_slot(slot, state, context)
    }
    fn capture(&mut self, slot: usize, ragged: bool) -> std::result::Result<Option<[u8; 32]>, TextError> {
        self.inner_mut().capture(slot, ragged)
    }
    fn host_cache_memory(&self) -> Option<(u64, u64)> {
        // The coordinator rebuilds the resident peak from this limit.
        self.inner().host_cache_memory()
            .map(|(limit, allocated)| (limit.saturating_add(self.extra_peak_bytes), allocated))
    }
    fn resident_weight_bytes(&self) -> Option<u64> {
        self.inner().resident_weight_bytes()
            .map(|weight_bytes| weight_bytes.saturating_add(self.extra_resident_bytes).saturating_add(self.vision_resident_bytes()))
    }
    fn streamed_table_bytes(&self) -> u64 {
        self.inner().streamed_table_bytes()
    }
    fn take_evicted_table_bytes(&mut self) -> u64 {
        self.inner_mut().take_evicted_table_bytes()
    }
    fn vision_resident_bytes(&self) -> u64 {
        self.inner.as_ref().map_or(0, Device::vision_resident_bytes)
    }
    fn unloaded_vision_bytes(&self, open: &SessionOpen) -> u64 {
        if self.inner.as_ref().is_some_and(|device| device.needs_vision_load(open)) {
            self.vision_cold_bytes
        } else {
            0
        }
    }
    fn evict_idle_vision(&mut self, idle_for: Duration) -> u64 {
        let freed = self.inner.as_mut().map_or(0, |device| device.evict_idle_vision(idle_for));
        if freed > 0 {
            self.sync_vision_demand(freed);
        }
        freed
    }
    fn evict_tables_only(&mut self) -> u64 {
        self.inner.as_mut().map_or(0, Device::evict_tables_only)
    }
    fn evict(&mut self) -> u64 {
        let previous = self.vision_resident_bytes();
        let freed = self.inner.as_mut().map_or(0, Device::evict);
        if previous != self.vision_resident_bytes() {
            self.sync_vision_demand(previous);
        }
        freed
    }
    fn now(&self) -> Duration {
        self.inner().now()
    }
}

type Decode<'a> = Box<dyn FnMut(u32) -> CliResult<Option<String>> + Send + 'a>;

self_cell::self_cell! {
    struct Decoder {
        owner: Arc<Chat>,
        #[not_covariant]
        dependent: Decode,
    }
}

/// The protocol state of one text response: stop rules, the output grammar, the dialect
/// parser and the detokenizer.
struct NativeRun {
    revision: u64,
    chat: Arc<Chat>,
    vocab: Option<Arc<Vocabulary>>,
    _probe_guard: Option<ProbeCacheGuard>,
    decoder: Decoder,
    parser: Option<StreamParser>,
    think_parser: Option<(ThinkParser, (Option<u32>, Option<u32>))>,
    reasoning_prefix_tokens: u64,
    inkling_controls: Option<ControlIds>,
    constraint: Option<Constraint>,
    stop_rules: StopRules,
    id: String,
    input_tokens: u64,
    /// Prompt tokens restored from a snapshot instead of prefilled.
    cached_tokens: u64,
    tip: Option<[u8; 32]>,
    limit: u64,
    tokens: Vec<u32>,
    text: String,
}

impl NativeRun {
    fn finish(
        &mut self,
        stop_token: Option<u32>,
        reason: StopReason,
        mut events: Vec<SemanticEvent>,
    ) -> Result<TextStep> {
        let output_tokens = self.tokens.len() as u64;
        let (stop_reason, replay) = if let Some(parser) = self.parser.as_mut() {
            let outcome = parser.finish(stop_token, reason);
            events.extend(parser.take_events());
            let truncated = matches!(reason, StopReason::MaxOutputTokens | StopReason::MemoryPressure);
            if let Some(message) = outcome.errors.into_iter().find(|message| {
                !truncated || !incomplete_tool_call_error(message)
            }) {
                return Ok(TextStep::Finished {
                    events,
                    terminal: SemanticEvent::Failed { code: "output_parse_error".into(), message },
                });
            }
            (outcome.stop_reason, outcome.replay)
        } else if let Some((parser, _)) = &mut self.think_parser {
            events.extend(parser.finish());
            (reason, Vec::new())
        } else {
            let replay = if self.tokens.is_empty() {
                Vec::new()
            } else {
                vec![ReplaySeg {
                    kind: ReplaySegKind::Content,
                    token_ids: std::mem::take(&mut self.tokens),
                    item_hash: Sha256::digest(self.text.as_bytes()).into(),
                }]
            };
            (reason, replay)
        };
        Ok(TextStep::Finished {
            events,
            terminal: SemanticEvent::Completed {
                output_tokens,
                stop_reason,
                replay_segments: replay,
                tip_block_key: self.tip,
            },
        })
    }
}

fn incomplete_tool_call_error(message: &str) -> bool {
    ((message.starts_with("tool call ") || message.starts_with("Inkling 2 tool call "))
        && message.contains(" ended before "))
        || message.starts_with("trailing incomplete DSML framing:")
        || message == "incomplete ERNIE 5.5 tool call block"
}

// Inkling drops unterminated analysis frames from replay. Count their generated text
// directly from the committed token IDs, including when the response reaches its limit.
fn inkling_reasoning_tokens(tokens: &[u32], controls: &ControlIds) -> u64 {
    let mut header = false;
    let mut thinking = false;
    let mut count = 0;
    for &token in tokens {
        if controls.is_control(token) {
            thinking = header && token == controls.think_open;
            header = controls.role_assistant == Some(token);
        } else if thinking {
            count += 1;
        }
    }
    count
}

impl TextRun for NativeRun {
    fn reasoning_tokens(&self, replay: &[ReplaySeg]) -> u64 {
        if let Some((parser, _)) = &self.think_parser {
            return parser.reasoning_tokens();
        }
        if let Some(controls) = &self.inkling_controls {
            return inkling_reasoning_tokens(&self.tokens, controls);
        }
        crate::backend::replay_reasoning_tokens(replay).saturating_sub(self.reasoning_prefix_tokens)
    }

    fn checkpoint_revision(&self) -> Option<u64> {
        Some(self.revision)
    }

    fn snapshot_miss(&mut self) {
        self.tip = None;
    }

    fn start(&mut self, opened: Opened, token: u32) -> Result<TextStep> {
        self.cached_tokens = opened.cached_tokens as u64;
        self.tip = self.tip.or(opened.tip);
        let started = SemanticEvent::ResponseStarted {
            response_id: self.id.clone(),
            input_tokens: self.input_tokens,
            cached_tokens: self.cached_tokens,
        };
        if self.limit == 0 {
            return self.finish(None, StopReason::EndTurn, vec![started]);
        }
        Ok(match self.accept(token)? {
            TextStep::Decode(events) => TextStep::Decode([vec![started], events].concat()),
            TextStep::Finished { events, terminal } => TextStep::Finished {
                events: [vec![started], events].concat(),
                terminal,
            },
        })
    }

    fn accept(&mut self, token: u32) -> Result<TextStep> {
        let produced = self.tokens.len() as u64;
        if let Some(Stop::Token(stop_id)) = self.stop_rules.check(token, produced) {
            let reason = if self.chat.is_eos(stop_id) {
                StopReason::EndTurn
            } else {
                StopReason::StopSequence
            };
            let mut step = self.finish((reason == StopReason::EndTurn).then_some(stop_id), reason, Vec::new())?;
            if self.stop_rules.stop_token_ids.contains(&stop_id)
                && let TextStep::Finished { terminal: SemanticEvent::Completed { stop_reason, .. }, .. } = &mut step
            {
                *stop_reason = StopReason::StopSequence;
            }
            return Ok(step);
        }

        if let Some(constraint) = self.constraint.as_mut() {
            constraint
                .advance(token)
                .map_err(|e| Fault::new("grammar_violation", e.to_string()))?;
        }
        self.tokens.push(token);

        let mut events = Vec::new();
        let mut parser_stop = None;
        if let Some(parser) = self.parser.as_mut() {
            let owned;
            let raw: &[u8] = if let Some(vocab) = &self.vocab {
                vocab.token_bytes(token).unwrap_or(&[])
            } else {
                owned = self.chat.tokenizer.raw_token_bytes(token).unwrap_or_default();
                &owned
            };
            if parser.push(token, raw) == Step::StopAfterFirstCall {
                parser_stop = Some(StopReason::ToolCalls);
            } else if parser.hit_literal_stop() {
                parser_stop = Some(StopReason::StopSequence);
            }
            events.extend(parser.take_events());
        } else if let Some((parser, (open, close))) = &mut self.think_parser {
            if Some(token) == *open {
                events.extend(parser.push(THINK_OPEN.as_bytes()));
            } else if Some(token) == *close {
                events.extend(parser.push(THINK_CLOSE.as_bytes()));
            } else if let Some(text) = self.decoder.with_dependent_mut(|_, decode| decode(token))
                .map_err(|_| unavailable())?
            {
                events.extend(parser.push(text.as_bytes()));
            }
        } else {
            let delta = self
                .decoder
                .with_dependent_mut(|_, decode| decode(token))
                .map_err(|_| unavailable())?;
            if let Some(text) = delta {
                self.text.push_str(&text);
                events.push(SemanticEvent::OutputTextDelta {
                    item_index: 0,
                    text,
                });
            }
        }

        if let Some(reason) = parser_stop {
            return self.finish(None, reason, events);
        }
        if self.tokens.len() as u64 >= self.limit {
            return self.finish(None, StopReason::MaxOutputTokens, events);
        }
        Ok(TextStep::Decode(events))
    }

    fn captured(&mut self, tip: [u8; 32]) {
        self.tip = Some(tip);
    }

    fn mask(&self) -> Option<Arc<TokenMask>> {
        self.constraint.as_ref().map(Constraint::mask)
    }

    fn constraint(&self) -> Option<Constraint> {
        self.constraint.clone()
    }

    fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep> {
        if self.tokens.is_empty() {
            return Err(fault);
        }
        self.finish(None, StopReason::MemoryPressure, Vec::new())
    }

    fn interrupt(&mut self) -> SemanticEvent {
        SemanticEvent::Interrupted {
            output_tokens: self.tokens.len() as u64,
            rolled_back_to_turn_start: true,
        }
    }
}

// ---------------------------------------------------------------------------
// Image & Super-Resolution engine adapter (device-owned MOSS + Upscaler).

struct ConfiguredMoss {
    config: ImageModelConfig,
    disk_fingerprint: Option<DiskFingerprint>,
    tokenizer: Arc<Tokenizer>,
    precision: PrecisionMode,
    residency: ResidencyMode,
    lane_memory: Memory,
    exact_lane_memory: Memory,
}

impl ConfiguredMoss {
    fn open(mut entry: CatalogImageEntry, disk_fingerprint: Option<DiskFingerprint>) -> Result<Self> {
        if entry.config.id.is_empty()
            || entry.config.lane_wired_bytes == 0
            || entry.config.lane_peak_bytes == 0
        {
            return Err(Fault::new(
                "invalid_config",
                "An image model ID and nonzero memory estimates are required",
            ));
        }
        for path in [&entry.config.transformer, &entry.config.text_encoder, &entry.config.vae] {
            path.canonicalize().map_err(|_| unavailable())?;
        }
        if let Some(dir) = &entry.config.lora_dir {
            entry.config.lora_dir = Some(dir.canonicalize().map_err(|_| unavailable())?);
        }
        if !entry.config.tokenizer.is_file() {
            return Err(Fault::new(
                "invalid_config",
                format!("MOSS model `{}` requires a tokenizer.json file", entry.config.id),
            ));
        }
        let mut tokenizer =
            Tokenizer::from_file(&entry.config.tokenizer).map_err(|_| unavailable())?;
        tokenizer.with_padding(None);
        tokenizer.with_truncation(None).map_err(|_| unavailable())?;
        let exact_lane_memory = Memory {
            wired: entry.config.lane_wired_bytes.max(entry.lane_memory.wired),
            peak: entry.config.lane_peak_bytes.max(entry.lane_memory.peak),
        };
        Ok(Self {
            config: entry.config,
            disk_fingerprint,
            tokenizer: Arc::new(tokenizer),
            precision: entry.precision,
            residency: entry.residency,
            lane_memory: entry.lane_memory,
            exact_lane_memory,
        })
    }
}

pub struct CatalogImageEntry {
    pub config: ImageModelConfig,
    pub precision: PrecisionMode,
    pub residency: ResidencyMode,
    pub lane_memory: Memory,
}

pub struct NativeImages {
    moss_models: Arc<RwLock<BTreeMap<String, Arc<ConfiguredMoss>>>>,
    staged_models: Arc<RwLock<BTreeMap<String, Arc<StagedImage>>>>,
    staged_entries: BTreeMap<String, ModelEntryConfig>,
    moss_entries: BTreeMap<String, ModelEntryConfig>,
    upscale_paths: BTreeMap<String, PathBuf>,
    lora_cache: Mutex<HashMap<LoraFileId, LoraInfo>>,
    upscale_aliases: BTreeMap<String, String>,
    upscale_lane_memory: BTreeMap<String, Memory>,
    wired_limit: Option<u64>,
    cache_limit: Option<u64>,
    budget: RwLock<Option<DualGateBudget>>,
    native_working_set_bytes: RwLock<Option<u64>>,
    live_specs: RwLock<BTreeMap<String, (ResidencyMode, Memory, Memory)>>,
}

/// The host state of one image model checkpoint.
enum OpenedImage {
    Staged(Arc<StagedImage>),
    Moss(Arc<ConfiguredMoss>),
}

/// Unified multi-model loader dispatching text, image, and upscale loads on `vf-device`.
pub struct NativeModelLoader {
    text: Option<Arc<NativeMultiText>>,
    images: Option<Arc<NativeImages>>,
}

impl NativeModelLoader {
    pub fn new(text: Option<Arc<NativeMultiText>>, images: Option<Arc<NativeImages>>) -> Self {
        Self { text, images }
    }
}

impl crate::coordinator::ModelLoader for NativeModelLoader {
    fn start_load(&self, spec: &ModelSpec) -> Result<Box<dyn crate::coordinator::ShardLoader>> {
        // In-memory snapshots are the cheapest memory, so a load frees them first.
        vesperforge::context_store::memory::clear_all();
        match spec.kind {
            ModelKind::Text => {
                let Some(text) = &self.text else {
                    return Err(Fault::new(
                        "model_not_found",
                        format!("Text model `{}` is unavailable", spec.id),
                    ));
                };
                text.start_load(spec)
            }
            ModelKind::Image | ModelKind::Upscale => {
                let Some(images) = &self.images else {
                    return Err(Fault::new(
                        "model_not_found",
                        format!("Image model `{}` is unavailable", spec.id),
                    ));
                };
                images.start_load(spec)
            }
        }
    }

    fn start_load_with_budget(
        &self,
        spec: &ModelSpec,
        budget: &DualGateBudget,
    ) -> Result<Box<dyn crate::coordinator::ShardLoader>> {
        match spec.kind {
            ModelKind::Text => self.start_load(spec),
            ModelKind::Image | ModelKind::Upscale => {
                vesperforge::context_store::memory::clear_all();
                let Some(images) = &self.images else {
                    return Err(Fault::new(
                        "model_not_found",
                        format!("Image model `{}` is unavailable", spec.id),
                    ));
                };
                images.start_load_with_budget(spec, budget)
            }
        }
    }

    fn refresh_spec(&self, spec: &mut ModelSpec, budget: &DualGateBudget) -> Result<()> {
        match spec.kind {
            ModelKind::Text => {
                if let Some(text) = &self.text {
                    text.refresh_spec(spec, budget)?;
                }
            }
            ModelKind::Image => {
                if let Some(images) = &self.images {
                    images.refresh_image_spec(spec, budget)?;
                }
            }
            ModelKind::Upscale => {}
        }
        Ok(())
    }

    fn sync_spec(&self, spec: &ModelSpec) {
        if let Some(images) = &self.images {
            images.sync_spec(spec);
        }
    }
}

impl NativeImages {
    pub fn load(
        image_model: Option<ImageModelConfig>,
        upscale_models: BTreeMap<String, PathBuf>,
    ) -> Result<Self> {
        let mut image_catalog = BTreeMap::new();
        if let Some(cfg) = image_model {
            let act_wired = (64 << 20).min(cfg.lane_wired_bytes);
            let lane_memory = Memory {
                wired: act_wired,
                peak: cfg
                    .lane_peak_bytes
                    .saturating_sub(cfg.lane_wired_bytes)
                    .max(act_wired),
            };
            image_catalog.insert(
                cfg.id.clone(),
                CatalogImageEntry {
                    config: cfg,
                    precision: PrecisionMode::Auto,
                    residency: ResidencyMode::ResidentDit,
                    lane_memory,
                },
            );
        }
        let mut upscale_catalog = BTreeMap::new();
        for (name, path) in upscale_models {
            upscale_catalog.insert(
                name,
                (
                    path,
                    Memory {
                        wired: 256 << 20,
                        peak: 512 << 20,
                    },
                ),
            );
        }
        Self::from_catalog(image_catalog, upscale_catalog, None, None)
    }

    pub fn from_catalog(
        image_models: BTreeMap<String, CatalogImageEntry>,
        upscale_models: BTreeMap<String, (PathBuf, Memory)>,
        wired_limit: Option<u64>,
        cache_limit: Option<u64>,
    ) -> Result<Self> {
        let mut moss_models = BTreeMap::new();
        let mut live_specs = BTreeMap::new();
        for (id, entry) in image_models {
            let model = ConfiguredMoss::open(entry, None)?;
            live_specs.insert(id.clone(), (model.residency, model.lane_memory, model.exact_lane_memory));
            moss_models.insert(id, Arc::new(model));
        }
        let mut upscale_paths = BTreeMap::new();
        let mut upscale_aliases = BTreeMap::new();
        let mut upscale_lane_memory = BTreeMap::new();
        for (id, (path, lane_mem)) in upscale_models {
            let canonical = path.canonicalize().map_err(|_| unavailable())?;
            upscale_aliases.insert(upscale_key(&id), id.clone());
            upscale_paths.insert(id.clone(), canonical);
            live_specs.insert(id.clone(), (ResidencyMode::ResidentDit, lane_mem, lane_mem));
            upscale_lane_memory.insert(id, lane_mem);
        }
        Ok(Self {
            moss_models: Arc::new(RwLock::new(moss_models)),
            staged_models: Arc::new(RwLock::new(BTreeMap::new())),
            staged_entries: BTreeMap::new(),
            moss_entries: BTreeMap::new(),
            upscale_paths,
            lora_cache: Mutex::default(),
            upscale_aliases,
            upscale_lane_memory,
            wired_limit,
            cache_limit,
            budget: RwLock::new(None),
            native_working_set_bytes: RwLock::new(None),
            live_specs: RwLock::new(live_specs),
        })
    }

    pub fn set_native_working_set_bytes(&self, native_working_set_bytes: Option<u64>) {
        *self.native_working_set_bytes.write().unwrap() = native_working_set_bytes;
    }

    pub fn add_moss_model(
        &mut self,
        spec: &ModelSpec,
        entry: &ModelEntryConfig,
        budget: &DualGateBudget,
    ) -> Result<()> {
        let config = entry.to_image_model_config(&spec.id)?;
        let native_ws = *self.native_working_set_bytes.read().unwrap();
        let model = Self::open_moss_model(spec, budget, native_ws, config)?;
        self.moss_models.write().unwrap().insert(spec.id.clone(), Arc::new(model));
        self.moss_entries.insert(spec.id.clone(), entry.clone());
        Ok(())
    }

    fn open_moss_model(
        spec: &ModelSpec,
        budget: &DualGateBudget,
        native_working_set_bytes: Option<u64>,
        mut config: ImageModelConfig,
    ) -> Result<ConfiguredMoss> {
        let residency = spec.effective_residency_mode(budget);
        let lane_memory = spec.image_lane_memory_for_budget_with_working_set(
            residency,
            Some(budget),
            native_working_set_bytes,
        );
        config.lane_wired_bytes = spec.full_wired_bytes;
        config.lane_peak_bytes = spec.full_peak_bytes;
        let mut moss = ConfiguredMoss::open(
            CatalogImageEntry { config, precision: spec.precision, residency, lane_memory },
            spec.disk_fingerprint.clone(),
        )?;
        moss.exact_lane_memory = spec.image_lane_memory_for_budget_with_working_set_and_precision(
            residency, Some(budget), native_working_set_bytes, PrecisionMode::Exact,
        );
        Ok(moss)
    }

    pub fn add_staged_model(
        &mut self,
        spec: &ModelSpec,
        entry: &ModelEntryConfig,
        budget: &DualGateBudget,
    ) -> Result<()> {
        let native_ws = *self.native_working_set_bytes.read().unwrap();
        let model = Self::open_staged_model(spec, entry, budget, native_ws)?;
        self.staged_models.write().unwrap().insert(spec.id.clone(), Arc::new(model));
        self.staged_entries.insert(spec.id.clone(), entry.clone());
        Ok(())
    }

    fn open_staged_model(
        spec: &ModelSpec,
        entry: &ModelEntryConfig,
        budget: &DualGateBudget,
        native_working_set_bytes: Option<u64>,
    ) -> Result<StagedImage> {
        let paths = StagedImagePaths::resolve(&spec.family, &spec.path, entry)
            .map_err(|err| Fault::new("invalid_config", err))?
            .ok_or_else(Fault::internal)?;
        let lane_memory = spec.image_lane_memory_for_budget_with_working_set(
            spec.effective_residency_mode(budget),
            Some(budget),
            native_working_set_bytes,
        );
        let stages = spec.staged_image_stages(budget, native_working_set_bytes);
        let (anima_dit, explicit_wired, explicit_peak, explicit_lane_base_bytes) = spec.image_profile.as_ref()
            .map(|p| (
                p.anima_dit.clone(), p.explicit_wired_override, p.explicit_peak_override,
                if p.explicit_lane_base { spec.lane_base_bytes } else { 0 },
            ))
            .unwrap_or((None, false, false, 0));
        StagedImage::new(
            paths, entry.lora_dir.as_deref(), lane_memory, stages, spec.disk_fingerprint.clone(),
            anima_dit, explicit_wired, explicit_peak, explicit_lane_base_bytes,
        )
    }

    /// Open the checkpoint that `spec` describes without publishing it.
    fn open_image_model(&self, spec: &ModelSpec, budget: &DualGateBudget) -> Result<OpenedImage> {
        let native_ws = *self.native_working_set_bytes.read().unwrap();
        if let Some(entry) = self.staged_entries.get(&spec.id) {
            return Ok(OpenedImage::Staged(Arc::new(Self::open_staged_model(
                spec, entry, budget, native_ws,
            )?)));
        }
        let config = match self.moss_entries.get(&spec.id) {
            Some(entry) => entry.to_image_model_config(&spec.id)?,
            None => self.resolve_moss(&spec.id)?.1.config.clone(),
        };
        Ok(OpenedImage::Moss(Arc::new(Self::open_moss_model(
            spec, budget, native_ws, config,
        )?)))
    }

    fn refresh_image_spec(&self, spec: &ModelSpec, budget: &DualGateBudget) -> Result<()> {
        match self.open_image_model(spec, budget)? {
            OpenedImage::Staged(model) => {
                self.staged_models.write().unwrap().insert(spec.id.clone(), model);
            }
            OpenedImage::Moss(model) => {
                self.moss_models.write().unwrap().insert(spec.id.clone(), model);
            }
        }
        Ok(())
    }

    pub fn configure_budget<'a>(
        &self,
        budget: DualGateBudget,
        specs: impl IntoIterator<Item = &'a ModelSpec>,
    ) {
        *self.budget.write().unwrap() = Some(budget);
        for spec in specs {
            if matches!(spec.kind, ModelKind::Image | ModelKind::Upscale) {
                self.sync_spec(spec);
            }
        }
    }

    pub fn sync_spec(&self, spec: &ModelSpec) {
        if !matches!(spec.kind, ModelKind::Image | ModelKind::Upscale) {
            return;
        }
        let budget = *self.budget.read().unwrap();
        let native_ws = *self.native_working_set_bytes.read().unwrap();
        let effective = match budget {
            Some(budget) => spec.effective_residency_mode(&budget),
            None => spec.residency_mode,
        };
        let lane_memory = spec.image_lane_memory_for_budget_with_working_set(
            effective,
            budget.as_ref(),
            native_ws,
        );
        let exact_lane_memory = spec.image_lane_memory_for_budget_with_working_set_and_precision(
            effective, budget.as_ref(), native_ws, PrecisionMode::Exact,
        );
        self.live_specs
            .write()
            .unwrap()
            .insert(spec.id.clone(), (effective, lane_memory, exact_lane_memory));
    }

    fn current_residency_and_lane(
        &self,
        model_id: &str,
        fallback_residency: ResidencyMode,
        fallback_lane: Memory,
    ) -> (ResidencyMode, Memory) {
        self.live_specs
            .read()
            .unwrap()
            .get(model_id)
            .map(|&(residency, lane, _)| (residency, lane))
            .unwrap_or((fallback_residency, fallback_lane))
    }

    fn resolve_moss(&self, model: &str) -> Result<(String, Arc<ConfiguredMoss>)> {
        let models = self.moss_models.read().unwrap();
        if models.is_empty() {
            return Err(Fault::new(
                "unsupported_backend",
                "MOSS image synthesis is not configured on this server",
            ));
        }
        if let Some(cfg) = models.get(model) {
            return Ok((model.to_owned(), cfg.clone()));
        }
        if model == "moss-image" && models.len() == 1 {
            let (id, cfg) = models.iter().next().unwrap();
            return Ok((id.clone(), cfg.clone()));
        }
        Err(Fault::new(
            "model_not_found",
            format!("Image model `{model}` is unavailable"),
        ))
    }

    fn resolve_upscale_entry(
        &self,
        model: &str,
    ) -> Result<(String, Option<crate::protocol::UpscaleModelKind>, PathBuf, Memory)> {
        let kind = upscale::parse_kind(model);
        if let Some(path) = self.upscale_paths.get(model) {
            let (_, mem) = self.current_residency_and_lane(
                model,
                ResidencyMode::ResidentDit,
                self.upscale_lane_memory[model],
            );
            return Ok((model.to_owned(), kind, path.clone(), mem));
        }
        let key = upscale_key(model);
        if let Some(id) = self.upscale_aliases.get(&key)
            && let Some(path) = self.upscale_paths.get(id)
        {
            let (_, mem) = self.current_residency_and_lane(
                id,
                ResidencyMode::ResidentDit,
                self.upscale_lane_memory[id],
            );
            return Ok((id.clone(), kind, path.clone(), mem));
        }
        if let Some(parsed) = kind {
            let canonical = serde_json::to_value(parsed)
                .ok()
                .and_then(|v| v.as_str().map(upscale_key));
            if let Some(canon_key) = canonical
                && let Some(id) = self.upscale_aliases.get(&canon_key)
                && let Some(path) = self.upscale_paths.get(id)
            {
                let (_, mem) = self.current_residency_and_lane(
                    id,
                    ResidencyMode::ResidentDit,
                    self.upscale_lane_memory[id],
                );
                return Ok((id.clone(), Some(parsed), path.clone(), mem));
            }
        }
        Err(Fault::new(
            "model_not_found",
            format!("Upscale model `{model}` is not configured"),
        ))
    }

    fn resolve_processors(
        &self,
        specs: &[ProcessorSpec],
    ) -> Result<Vec<(ProcessorSpec, Option<(String, Memory)>)>> {
        let mut out = Vec::with_capacity(specs.len());
        for spec in specs {
            match spec {
                ProcessorSpec::Upscale(u) => {
                    let (model_id, kind, weights, mem) = if u.weights.as_os_str().is_empty() {
                        let Some(kind) = u.model else {
                            return Err(crate::text_api::invalid(
                                "upscale post-processor requires a configured model",
                            ));
                        };
                        let name = serde_json::to_value(kind)
                            .ok()
                            .and_then(|v| v.as_str().map(str::to_owned))
                            .unwrap_or_default();
                        self.resolve_upscale_entry(&name)?
                    } else if let Some(name) = u.weights.to_str()
                        && let Ok(found) = self.resolve_upscale_entry(name)
                    {
                        found
                    } else if let Some((id, _)) =
                        self.upscale_paths.iter().find(|(_, p)| *p == &u.weights)
                    {
                        let (_, mem) = self.current_residency_and_lane(
                            id,
                            ResidencyMode::ResidentDit,
                            self.upscale_lane_memory[id],
                        );
                        (id.clone(), u.model, u.weights.clone(), mem)
                    } else {
                        return Err(crate::text_api::invalid(
                            "upscale post-processor weights must match a configured upscale model",
                        ));
                    };
                    out.push((
                        ProcessorSpec::Upscale(UpscaleSpec {
                            model: kind.or(u.model),
                            weights,
                            ..u.clone()
                        }),
                        Some((model_id, mem)),
                    ));
                }
                other => out.push((other.clone(), None)),
            }
        }
        Ok(out)
    }
}

impl NativeImages {
    fn start_load_with_budget(
        &self,
        spec: &ModelSpec,
        budget: &DualGateBudget,
    ) -> Result<Box<dyn crate::coordinator::ShardLoader>> {
        self.sync_spec(spec);
        match spec.kind {
            ModelKind::Image => {
                if self.staged_models.read().unwrap().contains_key(&spec.id) {
                    return Ok(Box::new(StagedImageDevice));
                }
                let (_, moss) = self.resolve_moss(&spec.id)?;
                Ok(Box::new(MossLoader::new(
                    moss,
                    spec.clone(),
                    *budget,
                    self.wired_limit,
                    self.cache_limit,
                )))
            }
            ModelKind::Upscale => {
                let (_, kind, weights, _) = self.resolve_upscale_entry(&spec.id)?;
                Ok(Box::new(UpscaleLoader::new(
                    weights,
                    kind,
                    spec.clone(),
                    self.wired_limit,
                    self.cache_limit,
                )))
            }
            ModelKind::Text => Err(Fault::new(
                "model_kind_mismatch",
                format!("Model `{}` is not an image or upscale model", spec.id),
            )),
        }
    }
}

impl crate::coordinator::ModelLoader for NativeImages {
    fn start_load(&self, spec: &ModelSpec) -> Result<Box<dyn crate::coordinator::ShardLoader>> {
        let budget = self
            .budget
            .read()
            .unwrap()
            .unwrap_or_else(|| DualGateBudget::for_host_memory(u64::MAX / 2));
        self.start_load_with_budget(spec, &budget)
    }

    fn start_load_with_budget(
        &self,
        spec: &ModelSpec,
        budget: &DualGateBudget,
    ) -> Result<Box<dyn crate::coordinator::ShardLoader>> {
        NativeImages::start_load_with_budget(self, spec, budget)
    }

    fn refresh_spec(&self, spec: &mut ModelSpec, budget: &DualGateBudget) -> Result<()> {
        if spec.kind == ModelKind::Image {
            self.refresh_image_spec(spec, budget)?;
        }
        Ok(())
    }

    fn sync_spec(&self, spec: &ModelSpec) {
        NativeImages::sync_spec(self, spec);
    }
}

/// Load options of a configured model. Each request passes its own schedule and numeric route.
fn moss_load_options(precision: PrecisionMode) -> DenoiseOptions {
    DenoiseOptions {
        route: DenoiseRoute::Environment,
        precision: ImagePlan::new(precision.into()).route,
        ..DenoiseOptions::default()
    }
}

fn precision_tag(mode: PrecisionMode) -> u8 {
    match mode {
        PrecisionMode::Exact => 0,
        PrecisionMode::Auto => 1,
        PrecisionMode::Fast => 2,
        PrecisionMode::VeryFast => 3,
    }
}

fn sample_mlx_active_bytes() -> u64 {
    vesperforge::governor::WiredLimitArbiter::global()
        .memory_counters()
        .map_or(0, |snap| snap.active_bytes)
}

fn clamp_measured_wired(accum_wired: u64, spec: &ModelSpec) -> u64 {
    let cap = spec.full_peak_bytes.max(spec.full_wired_bytes);
    accum_wired.max(spec.full_wired_bytes).min(cap)
}

// Drop after any partially loaded image model so GPU memory returns before retiring the slot.
struct ImageLoadSlot(Option<vesperforge::governor::WiredSlotId>);

impl ImageLoadSlot {
    fn empty() -> Self {
        Self(None)
    }

    fn new(slot: vesperforge::governor::WiredSlotId) -> Self {
        Self(Some(slot))
    }

    fn id(&self) -> Option<vesperforge::governor::WiredSlotId> {
        self.0
    }

    fn take(&mut self) -> Option<vesperforge::governor::WiredSlotId> {
        self.0.take()
    }

    fn retire(&mut self) {
        if let Some(slot) = self.0.take() {
            let _ = vesperforge::governor::WiredLimitArbiter::global().retire_slot(slot);
            vesperforge::moss::clear_cache();
        }
    }
}

impl Drop for ImageLoadSlot {
    fn drop(&mut self) {
        self.retire();
    }
}

struct MossLoader {
    // Dropped before slot so any partial MossModel and load_io cancel guard release first.
    future: Option<std::pin::Pin<Box<dyn std::future::Future<Output = Result<MossModel>>>>>,
    slot: ImageLoadSlot,
    moss: Arc<ConfiguredMoss>,
    spec: ModelSpec,
    budget: DualGateBudget,
    wired_limit: Option<u64>,
    cache_limit: Option<u64>,
    progress_pct: Arc<std::sync::atomic::AtomicU8>,
    accum_wired: u64,
}

impl MossLoader {
    fn new(
        moss: Arc<ConfiguredMoss>,
        spec: ModelSpec,
        budget: DualGateBudget,
        wired_limit: Option<u64>,
        cache_limit: Option<u64>,
    ) -> Self {
        Self {
            future: None,
            slot: ImageLoadSlot::empty(),
            moss,
            spec,
            budget,
            wired_limit,
            cache_limit,
            progress_pct: Arc::new(std::sync::atomic::AtomicU8::new(0)),
            accum_wired: 0,
        }
    }
}

impl crate::coordinator::ShardLoader for MossLoader {
    fn advance(&mut self) -> Result<crate::coordinator::LoadStep> {
        use crate::coordinator::LoadStep;
        let effective = self.spec.effective_residency_mode(&self.budget);
        if effective == ResidencyMode::StagedStreaming {
            return Ok(LoadStep::ReadyImage {
                device: Box::new(MossStagedDevice {
                    wired_limit: self.wired_limit,
                    cache_limit: self.cache_limit,
                }),
                resident_wired: 0,
                resident_peak: 0,
            });
        }

        let arbiter = vesperforge::governor::WiredLimitArbiter::global();
        let demand_cache = self.cache_limit.or(Some(4 << 30));
        if self.future.is_none() {
            let slot = arbiter
                .acquire_slot(vesperforge::governor::WiredDemand {
                    resident_wired_bytes: self.spec.full_wired_bytes,
                    target_wired_bytes: self.wired_limit,
                    cache_limit_bytes: demand_cache,
                })
                .map_err(|_| Fault::new("invalid_config", "MLX rejected an allocator limit"))?;
            self.slot = ImageLoadSlot::new(slot);
            let transformer = self.moss.config.transformer.clone();
            let vae = Some(self.moss.config.vae.clone());
            let options = moss_load_options(self.moss.precision);
            let progress = self.progress_pct.clone();
            self.future = Some(Box::pin(async move {
                MossModel::open_steps(transformer, vae, options, Some(progress))
                    .await
                    .map_err(|e| {
                        eprintln!("MOSS model initialization failed: {e}");
                        unavailable()
                    })
            }));
        }

        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        let step_before = sample_mlx_active_bytes();
        let (step, waiting_io) = vesperforge::text::poll_load_io(|| {
            self.future.as_mut().expect("active MOSS load future").as_mut().poll(&mut context)
        });
        let step_after = sample_mlx_active_bytes();
        self.accum_wired = self
            .accum_wired
            .saturating_add(step_after.saturating_sub(step_before));

        match step {
            std::task::Poll::Pending => {
                let pct = self.progress_pct.load(Ordering::Relaxed).min(99);
                Ok(if waiting_io { LoadStep::WaitingIo(pct) } else { LoadStep::Progress(pct) })
            }
            std::task::Poll::Ready(Err(err)) => {
                self.future = None;
                self.slot.retire();
                Err(err)
            }
            std::task::Poll::Ready(Ok(loaded)) => {
                self.future = None;
                let measured_wired = clamp_measured_wired(self.accum_wired, &self.spec);
                let measured_peak = measured_wired;
                let slot_id = self.slot.id().expect("active MOSS wired slot");
                if arbiter
                    .update_slot(
                        slot_id,
                        vesperforge::governor::WiredDemand {
                            resident_wired_bytes: measured_wired,
                            target_wired_bytes: self.wired_limit,
                            cache_limit_bytes: demand_cache,
                        },
                    )
                    .is_err()
                {
                    drop(loaded);
                    self.slot.retire();
                    return Err(Fault::new("invalid_config", "MLX rejected an allocator limit"));
                }
                let dev = MossResidentDevice::from_loaded(
                    loaded,
                    precision_tag(self.moss.precision),
                    self.slot.take(),
                    self.wired_limit,
                    demand_cache,
                    measured_wired,
                    measured_peak,
                );
                Ok(LoadStep::ReadyImage {
                    resident_wired: measured_wired,
                    resident_peak: measured_peak,
                    device: Box::new(dev),
                })
            }
        }
    }

    fn abort(&mut self) {
        self.future = None;
        self.slot.retire();
    }
}

struct UpscaleLoader {
    // Dropped before slot so any load_io cancel guard releases before retiring the slot.
    future: Option<
        std::pin::Pin<Box<dyn std::future::Future<Output = Result<upscale::PreparedWeights>>>>,
    >,
    slot: ImageLoadSlot,
    weights: PathBuf,
    kind: Option<crate::protocol::UpscaleModelKind>,
    spec: ModelSpec,
    wired_limit: Option<u64>,
    cache_limit: Option<u64>,
    accum_wired: u64,
}

impl UpscaleLoader {
    fn new(
        weights: PathBuf,
        kind: Option<crate::protocol::UpscaleModelKind>,
        spec: ModelSpec,
        wired_limit: Option<u64>,
        cache_limit: Option<u64>,
    ) -> Self {
        Self {
            future: None,
            slot: ImageLoadSlot::empty(),
            weights,
            kind,
            spec,
            wired_limit,
            cache_limit,
            accum_wired: 0,
        }
    }
}

impl crate::coordinator::ShardLoader for UpscaleLoader {
    fn advance(&mut self) -> Result<crate::coordinator::LoadStep> {
        use crate::coordinator::LoadStep;
        let arbiter = vesperforge::governor::WiredLimitArbiter::global();
        if self.future.is_none() {
            let slot = arbiter
                .acquire_slot(vesperforge::governor::WiredDemand {
                    resident_wired_bytes: self.spec.full_wired_bytes,
                    target_wired_bytes: self.wired_limit,
                    cache_limit_bytes: self.cache_limit,
                })
                .map_err(|_| Fault::new("invalid_config", "MLX rejected an allocator limit"))?;
            self.slot = ImageLoadSlot::new(slot);
            let weights = self.weights.clone();
            let kind = self.kind;
            self.future = Some(Box::pin(async move {
                upscale::prepare_path_io(weights, kind, true)
                    .await
                    .map_err(|e| Fault::new("device_unavailable", format!("Upscaler load failed: {e}")))
            }));
        }

        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        let (step, waiting_io) = vesperforge::text::poll_load_io(|| {
            self.future.as_mut().expect("active upscale load future").as_mut().poll(&mut context)
        });

        match step {
            std::task::Poll::Pending => {
                Ok(if waiting_io { LoadStep::WaitingIo(0) } else { LoadStep::Progress(0) })
            }
            std::task::Poll::Ready(Err(err)) => {
                self.future = None;
                self.slot.retire();
                Err(err)
            }
            std::task::Poll::Ready(Ok(prepared)) => {
                self.future = None;
                let precision = if self.spec.precision == PrecisionMode::Exact {
                    upscale::Precision::Fp32
                } else {
                    upscale::Precision::Fp16
                };
                let step_before = sample_mlx_active_bytes();
                let upscaler = match upscale::Upscaler::from_prepared(&prepared, precision) {
                    Ok(u) => u,
                    Err(e) => {
                        self.slot.retire();
                        return Err(Fault::new(
                            "device_unavailable",
                            format!("Upscaler load failed: {e}"),
                        ));
                    }
                };
                let step_after = sample_mlx_active_bytes();
                self.accum_wired = self
                    .accum_wired
                    .saturating_add(step_after.saturating_sub(step_before));
                let measured_wired = clamp_measured_wired(self.accum_wired, &self.spec);
                let measured_peak = measured_wired;
                let slot_id = self.slot.id().expect("active upscale wired slot");
                if arbiter
                    .update_slot(
                        slot_id,
                        vesperforge::governor::WiredDemand {
                            resident_wired_bytes: measured_wired,
                            target_wired_bytes: self.wired_limit,
                            cache_limit_bytes: self.cache_limit,
                        },
                    )
                    .is_err()
                {
                    drop(upscaler);
                    self.slot.retire();
                    return Err(Fault::new("invalid_config", "MLX rejected an allocator limit"));
                }
                let dev = UpscaleResidentDevice {
                    upscaler: Some(Arc::new(upscaler)),
                    slot: self.slot.take(),
                    measured_wired,
                    measured_peak,
                };
                Ok(LoadStep::ReadyImage {
                    resident_wired: dev.measured_wired,
                    resident_peak: dev.measured_peak,
                    device: Box::new(dev),
                })
            }
        }
    }

    fn abort(&mut self) {
        self.future = None;
        self.slot.retire();
    }
}

fn open_upscale_resident_device(
    weights: &Path,
    kind: Option<crate::protocol::UpscaleModelKind>,
    spec: &ModelSpec,
    wired_limit: Option<u64>,
    cache_limit: Option<u64>,
) -> Result<UpscaleResidentDevice> {
    let arbiter = vesperforge::governor::WiredLimitArbiter::global();
    let slot = arbiter
        .acquire_slot(vesperforge::governor::WiredDemand {
            resident_wired_bytes: spec.full_wired_bytes,
            target_wired_bytes: wired_limit,
            cache_limit_bytes: cache_limit,
        })
        .map_err(|_| Fault::new("invalid_config", "MLX rejected an allocator limit"))?;
    let before_active = sample_mlx_active_bytes();
    let precision = if spec.precision == PrecisionMode::Exact {
        upscale::Precision::Fp32
    } else {
        upscale::Precision::Fp16
    };
    let upscaler = upscale::Upscaler::load(weights, kind, precision).map_err(|e| {
        let _ = arbiter.retire_slot(slot);
        Fault::new("device_unavailable", format!("Upscaler load failed: {e}"))
    })?;
    let after_active = sample_mlx_active_bytes();
    let measured_wired = after_active
        .saturating_sub(before_active)
        .max(spec.full_wired_bytes);
    let measured_peak = measured_wired;
    if arbiter
        .update_slot(
            slot,
            vesperforge::governor::WiredDemand {
                resident_wired_bytes: measured_wired,
                target_wired_bytes: wired_limit,
                cache_limit_bytes: cache_limit,
            },
        )
        .is_err()
    {
        drop(upscaler);
        let _ = arbiter.retire_slot(slot);
        return Err(Fault::new("invalid_config", "MLX rejected an allocator limit"));
    }
    Ok(UpscaleResidentDevice {
        upscaler: Some(Arc::new(upscaler)),
        slot: Some(slot),
        measured_wired,
        measured_peak,
    })
}

struct MossResidentOpenFlight {
    // Dropped before slot so any load_io cancel guard releases before retiring the slot.
    future: Option<std::pin::Pin<Box<dyn std::future::Future<Output = Result<MossModel>>>>>,
    slot: ImageLoadSlot,
    accum_wired: u64,
    progress_pct: Arc<std::sync::atomic::AtomicU8>,
    waiters: usize,
    flight_id: u64,
    spec: ModelSpec,
    moss: Arc<ConfiguredMoss>,
}

struct MossResidentState {
    model: Option<Rc<RefCell<MossModel>>>,
    cond_cache: MossCondCache<Rc<MossConditioning>>,
    cond_disabled: bool,
    precision_tag: u8,
    slot: Option<vesperforge::governor::WiredSlotId>,
    wired_limit: Option<u64>,
    demand_cache: Option<u64>,
    base_cache_max_bytes: usize,
    l1_budget_cap_bytes: usize,
    measured_wired: u64,
    measured_peak: u64,
    open_flight: Option<MossResidentOpenFlight>,
    pending_single: Option<(Arc<ConfiguredMoss>, ModelSpec)>,
    next_flight_id: u64,
}

impl MossResidentState {
    fn sync_arbiter_slot(&self) -> Result<()> {
        let Some(slot) = self.slot else {
            return Ok(());
        };
        let total_wired = self
            .measured_wired
            .saturating_add(self.cond_cache.bytes_resident() as u64);
        vesperforge::governor::WiredLimitArbiter::global()
            .update_slot(
                slot,
                vesperforge::governor::WiredDemand {
                    resident_wired_bytes: total_wired,
                    target_wired_bytes: self.wired_limit,
                    cache_limit_bytes: self.demand_cache,
                },
            )
            .map_err(|_| Fault::new("invalid_config", "MLX rejected an allocator limit"))
    }

    fn ensure_open_flight(&mut self) -> Result<u64> {
        if let Some(flight) = self.open_flight.as_mut() {
            flight.waiters += 1;
            return Ok(flight.flight_id);
        }
        let Some((moss, spec)) = self.pending_single.clone() else {
            return Err(Fault::new("device_unavailable", "MOSS model is unloaded"));
        };
        self.next_flight_id = self.next_flight_id.wrapping_add(1).max(1);
        let flight_id = self.next_flight_id;
        self.open_flight = Some(MossResidentOpenFlight {
            future: None,
            slot: ImageLoadSlot::empty(),
            accum_wired: 0,
            progress_pct: Arc::new(std::sync::atomic::AtomicU8::new(0)),
            waiters: 1,
            flight_id,
            spec,
            moss,
        });
        Ok(flight_id)
    }

    fn release_open_waiter(&mut self, flight_id: Option<u64>) {
        let Some(id) = flight_id else {
            return;
        };
        let should_abort = match self.open_flight.as_mut() {
            Some(flight) if flight.flight_id == id => {
                flight.waiters = flight.waiters.saturating_sub(1);
                flight.waiters == 0
            }
            _ => false,
        };
        if should_abort {
            if let Some(mut flight) = self.open_flight.take() {
                flight.future = None;
                flight.slot.retire();
            }
        }
    }

    fn poll_open_flight(
        &mut self,
        flight_id: u64,
        wake: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Result<(bool, bool)> {
        let Some(flight) = self.open_flight.as_mut() else {
            return Err(unavailable());
        };
        if flight.flight_id != flight_id {
            return Err(unavailable());
        }
        let arbiter = vesperforge::governor::WiredLimitArbiter::global();
        if flight.future.is_none() {
            let slot = arbiter
                .acquire_slot(vesperforge::governor::WiredDemand {
                    resident_wired_bytes: flight.spec.full_wired_bytes,
                    target_wired_bytes: self.wired_limit,
                    cache_limit_bytes: self.demand_cache,
                })
                .map_err(|_| Fault::new("invalid_config", "MLX rejected an allocator limit"))?;
            flight.slot = ImageLoadSlot::new(slot);
            let transformer = flight.moss.config.transformer.clone();
            let vae = Some(flight.moss.config.vae.clone());
            let options = moss_load_options(flight.moss.precision);
            let progress = flight.progress_pct.clone();
            flight.future = Some(Box::pin(async move {
                MossModel::open_steps(transformer, vae, options, Some(progress))
                    .await
                    .map_err(|e| {
                        eprintln!("MOSS model initialization failed: {e}");
                        unavailable()
                    })
            }));
        }

        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        let step_before = sample_mlx_active_bytes();
        let (step, waiting_io) = vesperforge::text::poll_load_io_with_wake(wake, || {
            flight
                .future
                .as_mut()
                .expect("active MOSS single-model load future")
                .as_mut()
                .poll(&mut context)
        });
        let step_after = sample_mlx_active_bytes();
        flight.accum_wired = flight
            .accum_wired
            .saturating_add(step_after.saturating_sub(step_before));

        match step {
            std::task::Poll::Pending => Ok((false, waiting_io)),
            std::task::Poll::Ready(Err(err)) => {
                if let Some(mut failed) = self.open_flight.take() {
                    failed.future = None;
                    failed.slot.retire();
                }
                Err(err)
            }
            std::task::Poll::Ready(Ok(loaded)) => {
                let mut finished = self.open_flight.take().expect("active MOSS open flight");
                finished.future = None;
                let measured_wired = clamp_measured_wired(finished.accum_wired, &finished.spec);
                let measured_peak = measured_wired;
                let slot_id = finished.slot.id().expect("active MOSS wired slot");
                if arbiter
                    .update_slot(
                        slot_id,
                        vesperforge::governor::WiredDemand {
                            resident_wired_bytes: measured_wired,
                            target_wired_bytes: self.wired_limit,
                            cache_limit_bytes: self.demand_cache,
                        },
                    )
                    .is_err()
                {
                    drop(loaded);
                    finished.slot.retire();
                    return Err(Fault::new("invalid_config", "MLX rejected an allocator limit"));
                }
                self.model = Some(Rc::new(RefCell::new(loaded)));
                self.slot = finished.slot.take();
                self.measured_wired = measured_wired;
                self.measured_peak = measured_peak;
                self.pending_single = None;
                Ok((true, false))
            }
        }
    }

    fn lookup_cached_cond(&mut self, key: Option<&MossCondKey>) -> Option<Rc<MossConditioning>> {
        if self.cond_disabled {
            return None;
        }
        let eff_cap = self.base_cache_max_bytes.min(self.l1_budget_cap_bytes);
        self.cond_cache.set_max_bytes_and_trim(eff_cap);
        key.and_then(|k| self.cond_cache.get(k))
    }

    fn store_cached_cond(
        &mut self,
        key: Option<MossCondKey>,
        cond: Rc<MossConditioning>,
        approx_bytes: usize,
    ) {
        if self.cond_disabled || self.slot.is_none() {
            return;
        }
        let Some(key) = key else {
            return;
        };
        let eff_cap = self.base_cache_max_bytes.min(self.l1_budget_cap_bytes);
        self.cond_cache.set_max_bytes_and_trim(eff_cap);
        let prev_l1 = self.cond_cache.bytes_resident();
        self.cond_cache.insert(key, cond, approx_bytes);
        if self.cond_cache.bytes_resident() != prev_l1 && self.sync_arbiter_slot().is_err() {
            self.cond_cache.clear();
            let _ = self.sync_arbiter_slot();
        }
    }
}

struct MossResidentDevice {
    state: Rc<RefCell<MossResidentState>>,
}

impl MossResidentDevice {
    fn from_loaded(
        model: MossModel,
        precision_tag: u8,
        slot: Option<vesperforge::governor::WiredSlotId>,
        wired_limit: Option<u64>,
        demand_cache: Option<u64>,
        measured_wired: u64,
        measured_peak: u64,
    ) -> Self {
        Self {
            state: Rc::new(RefCell::new(MossResidentState {
                model: Some(Rc::new(RefCell::new(model))),
                cond_cache: MossCondCache::default(),
                cond_disabled: false,
                precision_tag,
                slot,
                wired_limit,
                demand_cache,
                base_cache_max_bytes: MOSS_COND_DEFAULT_MAX_BYTES,
                l1_budget_cap_bytes: MOSS_COND_DEFAULT_MAX_BYTES,
                measured_wired,
                measured_peak,
                open_flight: None,
                pending_single: None,
                next_flight_id: 0,
            })),
        }
    }

    fn pending_single(
        moss: Arc<ConfiguredMoss>,
        spec: ModelSpec,
        wired_limit: Option<u64>,
        cache_limit: Option<u64>,
    ) -> Self {
        Self {
            state: Rc::new(RefCell::new(MossResidentState {
                model: None,
                cond_cache: MossCondCache::default(),
                cond_disabled: false,
                precision_tag: precision_tag(moss.precision),
                slot: None,
                wired_limit,
                demand_cache: cache_limit.or(Some(4 << 30)),
                base_cache_max_bytes: MOSS_COND_DEFAULT_MAX_BYTES,
                l1_budget_cap_bytes: MOSS_COND_DEFAULT_MAX_BYTES,
                measured_wired: 0,
                measured_peak: 0,
                open_flight: None,
                pending_single: Some((moss, spec)),
                next_flight_id: 0,
            })),
        }
    }
}

impl ImageDevice for MossResidentDevice {
    fn unload(&mut self) -> std::result::Result<(), String> {
        let arbiter = vesperforge::governor::WiredLimitArbiter::global();
        let mut state = self.state.borrow_mut();
        state.pending_single = None;
        if let Some(mut flight) = state.open_flight.take() {
            flight.future = None;
            flight.slot.retire();
        }
        if let Some(slot) = state.slot {
            arbiter.sync_before_unload()?;
            state.cond_cache.clear();
            state.model.take();
            arbiter.complete_unload_barrier(slot)?;
            state.slot = None;
        }
        Ok(())
    }

    fn evict_l1(&mut self) -> u64 {
        let mut state = self.state.borrow_mut();
        let reclaimed = state.cond_cache.bytes_resident() as u64;
        state.cond_cache.clear();
        state.cond_disabled = true;
        let _ = state.sync_arbiter_slot();
        let _ = vesperforge::governor::WiredLimitArbiter::global().purge_and_sync();
        reclaimed
    }

    fn l1_resident_bytes(&self) -> u64 {
        self.state.borrow().cond_cache.bytes_resident() as u64
    }

    fn set_l1_budget_bytes(&mut self, max_bytes: u64) {
        let mut state = self.state.borrow_mut();
        state.l1_budget_cap_bytes = usize::try_from(max_bytes).unwrap_or(usize::MAX);
        let eff = state.base_cache_max_bytes.min(state.l1_budget_cap_bytes);
        if state.cond_cache.set_max_bytes_and_trim(eff) > 0 {
            let _ = state.sync_arbiter_slot();
        }
    }

    fn resident_memory(&self) -> Memory {
        let state = self.state.borrow();
        let l1 = state.cond_cache.bytes_resident() as u64;
        if state.model.is_none() {
            if let Some(flight) = state.open_flight.as_ref() {
                return Memory {
                    wired: flight.spec.full_wired_bytes.saturating_add(l1),
                    peak: flight.spec.full_peak_bytes.saturating_add(l1),
                };
            }
        }
        Memory {
            wired: state.measured_wired.saturating_add(l1),
            peak: state.measured_peak.saturating_add(l1),
        }
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

impl Drop for MossResidentDevice {
    fn drop(&mut self) {
        if let Err(error) = self.unload() {
            let mut state = self.state.borrow_mut();
            if let Some(slot) = state.slot.take() {
                let _ = vesperforge::governor::WiredLimitArbiter::global().retire_slot(slot);
            }
            eprintln!("vesperforge: image unload failed: {error}");
        }
    }
}

struct MossStagedDevice {
    wired_limit: Option<u64>,
    cache_limit: Option<u64>,
}

impl ImageDevice for MossStagedDevice {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

struct UpscaleResidentDevice {
    upscaler: Option<Arc<upscale::Upscaler>>,
    slot: Option<vesperforge::governor::WiredSlotId>,
    measured_wired: u64,
    measured_peak: u64,
}

impl ImageDevice for UpscaleResidentDevice {
    fn unload(&mut self) -> std::result::Result<(), String> {
        let arbiter = vesperforge::governor::WiredLimitArbiter::global();
        if let Some(slot) = self.slot {
            arbiter.sync_before_unload()?;
            self.upscaler.take();
            arbiter.complete_unload_barrier(slot)?;
            self.slot = None;
        }
        Ok(())
    }

    fn resident_memory(&self) -> Memory {
        Memory {
            wired: self.measured_wired,
            peak: self.measured_peak,
        }
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

impl Drop for UpscaleResidentDevice {
    fn drop(&mut self) {
        if let Err(error) = self.unload() {
            if let Some(slot) = self.slot.take() {
                let _ = vesperforge::governor::WiredLimitArbiter::global().retire_slot(slot);
            }
            eprintln!("vesperforge: image unload failed: {error}");
        }
    }
}

fn upscale_key(name: &str) -> String {
    name.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect::<String>()
        .to_ascii_lowercase()
}

fn decode_image_data(encoded: &str) -> Result<Vec<u8>> {
    let payload = match encoded.split_once(";base64,") {
        Some((prefix, rest)) if prefix.starts_with("data:") => rest,
        _ => encoded,
    };
    STANDARD
        .decode(payload.trim())
        .map_err(|_| crate::text_api::invalid("Invalid base64 image payload"))
}

const MOSS_CFG: f32 = 3.0;
const H3_PROMPT_TOKENS: usize = 4096;

pub(crate) fn image_limits(family: &str) -> ModelCapabilities {
    let caps = ModelCapabilities::moss_image();
    match family {
        "anima" | "krea2" | "h3-image" => {
            let h3 = family == "h3-image";
            let multiple = if h3 { 32 } else { 16 };
            ModelCapabilities {
                model: family.to_owned(),
                min_side: multiple,
                max_side: 4096,
                max_pixels: 4096 * 4096,
                size_multiple: multiple,
                negative_prompt: !h3,
                loras: !h3,
                max_loras: if h3 { 0 } else { caps.max_loras },
                ..caps
            }
        }
        _ => caps,
    }
}

fn moss_sampler_name(sampler: MossSampler) -> &'static str {
    match sampler {
        MossSampler::Euler => "flow_euler",
        MossSampler::UniPc => "unipc",
    }
}

pub(crate) fn image_capabilities(
    family: &str,
    digest: &str,
    krea_defaults: Option<vesperforge::krea2::Krea2Options>,
    moss_precision: ImagePrecision,
) -> Value {
    use vesperforge::{
        anima::ANIMA_MAX_TEXT_TOKENS, h3_image::H3_PDD_SIGMAS,
        image_manifest::Krea2Variant, krea2::{KREA2_MAX_USER_TOKENS, Krea2Options},
    };
    let caps = image_limits(family);
    let mut precision = Value::Null;
    let (steps, cfg, max_prompt_tokens, samplers) = match family {
        "anima" | "krea2" => {
            let (steps, cfg, min_cfg, tokens) = if family == "anima" {
                (ANIMA_STEPS, ANIMA_CFG, 0.0, ANIMA_MAX_TEXT_TOKENS)
            } else {
                let defaults = krea_defaults.unwrap_or_else(|| Krea2Options::for_variant(Krea2Variant::Raw));
                (defaults.steps, defaults.cfg, 1.0, KREA2_MAX_USER_TOKENS)
            };
            let mut cfg = json!({"default": cfg, "min": min_cfg, "max": f32::MAX, "negative_effective_above": 1.0,
            });
            if family == "anima" {
                cfg["negative_effective_below"] = json!(1.0);
            }
            (
                json!({"default": steps, "min": 1, "max": STAGED_MAX_STEPS, "fixed": null}),
                cfg,
                Some(tokens), json!(["euler", "er_sde"]),
            )
        }
        "h3-image" => {
            let steps = H3_PDD_SIGMAS.len() - 1;
            (json!({"default":steps,"min":steps,"max":steps,"fixed":steps}),
                Value::Null, Some(H3_PROMPT_TOKENS), json!(["pdd"]),
            )
        }
        _ => {
            let modes = ImagePrecision::ALL.map(|precision| {
                let plan = ImagePlan::new(precision);
                json!({
                    "name": precision, "steps": plan.steps, "sampler": moss_sampler_name(plan.sampler),
                    "preview": false,
                })
            });
            precision = json!({"default": moss_precision, "modes": modes});
            let ImagePlan { steps, sampler, .. } = ImagePlan::new(moss_precision);
            (
                json!({"default":steps,"min":steps,"max":steps,"fixed":steps}),
                json!({"default":MOSS_CFG,"min":MOSS_CFG,"max":MOSS_CFG,"fixed":MOSS_CFG,"negative_effective_above":1.0}),
                None, json!([moss_sampler_name(sampler)]),
            )
        }
    };
    json!({
        "operations": ["generate"],
        "min_side": caps.min_side, "max_side": caps.max_side,
        "max_pixels": caps.max_pixels, "size_multiple": caps.size_multiple,
        "aspect_presets": ["1:1", "4:3", "3:4", "16:9", "9:16"],
        "steps": steps, "cfg": cfg, "samplers": samplers, "precision": precision,
        "supports_negative_prompt": caps.negative_prompt, "supports_loras": caps.loras,
        "max_loras": caps.max_loras, "max_prompt_tokens": max_prompt_tokens,
        "weights_digest": digest,
    })
}

type LoraFileId = (u64, u64, u64, i64, i64);

#[derive(Clone)]
struct LoraInfo {
    sha256: String,
    bytes: u64,
    trigger_words: Vec<String>,
}

fn lora_file_id(file: &File) -> io::Result<LoraFileId> {
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Expected a regular adapter file",
        ));
    }
    Ok((meta.dev(), meta.ino(), meta.len(), meta.mtime(), meta.mtime_nsec(),
    ))
}

fn lora_trigger_words(file: &mut File, bytes: u64) -> Option<Vec<String>> {
    let mut length = [0; 8];
    file.read_exact(&mut length).ok()?;
    let length = u64::from_le_bytes(length);
    if length > bytes.saturating_sub(8) || length > 1024 * 1024 {
        return None;
    }
    let mut header = vec![0; length as usize];
    file.read_exact(&mut header).ok()?;
    let header: Value = serde_json::from_slice(&header).ok()?;
    let metadata = &header["__metadata__"];
    let words = ["trigger_words", "activation_text", "trigger_word"]
        .into_iter().find_map(|key| metadata[key].as_str())?;
    if let Ok(words) = serde_json::from_str::<Vec<String>>(words) {
        return Some(words);
    }
    Some(words.split(',').map(str::trim).filter(|word| !word.is_empty()).map(str::to_owned).collect(),
    )
}

impl NativeImages {
    fn lora_info(&self, mut file: File) -> io::Result<(LoraFileId, LoraInfo)> {
        let key = lora_file_id(&file)?;
        if let Some(info) = self.lora_cache.lock().unwrap().get(&key).cloned() {
            return Ok((key, info));
        }
        let trigger_words = lora_trigger_words(&mut file, key.2).unwrap_or_default();
        file.rewind()?;
        let mut hash = Sha256::new();
        io::copy(&mut file, &mut hash)?;
        if lora_file_id(&file)? != key {
            return Err(io::Error::other("Adapter file changed while reading it"));
        }
        let info = LoraInfo { sha256: format!("{:x}", hash.finalize()), bytes: key.2, trigger_words,
        };
        self.lora_cache.lock().unwrap().insert(key, info.clone());
        Ok((key, info))
    }

    fn record_loras(
        &self, details: &mut ImageDetails, root: Option<&Path>, loras: &[MossLoraLayer],
        prepared_loras: Option<&PreparedLoras>,
    ) -> Result<()> {
        self.record_loras_with_digests(details, root, loras, prepared_loras, None)
    }

    fn record_loras_with_digests(
        &self, details: &mut ImageDetails, root: Option<&Path>, loras: &[MossLoraLayer],
        prepared_loras: Option<&PreparedLoras>, precomputed_digests: Option<&[String]>,
    ) -> Result<()> {
        let mut effective = Vec::new();
        for (index, layer) in loras.iter().enumerate() {
            let path = Path::new(&layer.path);
            let name = root.and_then(|root| path.strip_prefix(root).ok())
                .ok_or_else(Fault::internal)?;
            let sha256 = if let Some(prepared) = prepared_loras {
                prepared.plan().files[index].sha256.clone()
            } else if let Some(digests) = precomputed_digests {
                digests[index].clone()
            } else {
                let (_, info) = OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                    .open(path)
                    .and_then(|file| self.lora_info(file))
                    .map_err(|_| crate::text_api::invalid("Cannot read the LoRA adapter").at("/loras"))?;
                info.sha256
            };
            effective.push(json!({"path": name, "scale": layer.scale}));
            details.loras.push(json!({"name": name, "sha256": sha256, "scale": layer.scale}));
        }
        details.effective["loras"] = json!(effective);
        Ok(())
    }
}

fn prompt_warning(details: &mut ImageDetails, pointer: &str, kept_byte_len: Option<usize>, limit: usize) {
    if let Some(kept_byte_len) = kept_byte_len {
        details.warnings.push(ImageIssue {
            pointer: pointer.into(), severity: "warning", code: "prompt_truncated",
            message: format!("Prompt exceeds {limit} tokens and will be truncated"),
            kept_byte_len: Some(kept_byte_len),
        });
    }
}

fn resolve_lora_layers(
    loras: &[MossLoraLayer],
    lora_dir: Option<&Path>,
) -> Result<Vec<MossLoraLayer>> {
    let mut resolved = Vec::with_capacity(loras.len());
    for layer in loras {
        let raw = Path::new(&layer.path);
        if raw.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(crate::text_api::invalid(
                "LoRA path must not contain parent directory traversal",
            ));
        }
        let root = lora_dir.ok_or_else(|| crate::text_api::invalid("LoRA requires a configured lora_dir"))?;
        if !layer.scale.is_finite() {
            return Err(crate::text_api::invalid("LoRA requires a finite scale"));
        }
        let candidate = if raw.is_relative() { root.join(raw) } else { raw.to_path_buf() };
        let unavailable = || crate::text_api::invalid("LoRA requires a regular file within lora_dir");
        if !candidate.starts_with(root) {
            return Err(unavailable());
        }
        let full = candidate.canonicalize().map_err(|_| unavailable())?;
        if !full.starts_with(root) || !full.is_file() {
            return Err(unavailable());
        }
        resolved.push(MossLoraLayer {
            path: full.to_string_lossy().into_owned(),
            scale: layer.scale,
        });
    }
    Ok(resolved)
}

// The old table remains live until fusion commits. A checkpoint-sized copy also
// bounds an online INT8 replacement, including its scale and quant metadata.
fn moss_staged_lora_memory(header: &SafetensorsHeader, prepared: &PreparedLoras) -> Result<Memory> {
    let plan = prepared.plan();
    let read_slab = |bytes: u64| {
        bytes.saturating_add(2 * PRISTINE_PAGE_SIZE as u64).min(PRISTINE_MAX_SLAB_BYTES as u64)
    };

    let mut replacement_bytes = 0u64;
    let mut scratch = BTreeMap::new();
    for name in &plan.touched_tensors {
        let tensor = header.tensors.get(name).ok_or_else(unavailable)?;
        let bytes = tensor.file_offset_end - tensor.file_offset_start;
        let (_, width) = SafetensorsDType::from_raw(&tensor.raw_dtype);
        let fp32 = bytes.checked_div(width as u64).ok_or_else(unavailable)?.saturating_mul(4);
        replacement_bytes = replacement_bytes.saturating_add(bytes);
        // Pristine host and GPU copies, FP32 base, and room for the online rotation.
        let temporary = bytes.saturating_mul(6).saturating_add(fp32).saturating_add(read_slab(bytes));
        scratch.insert(name.as_str(), (temporary, fp32));
    }
    for op in &plan.ops {
        let (temporary, fp32) = scratch.get_mut(op.target_tensor.as_str()).ok_or_else(unavailable)?;
        // Allow the delta, scale, addition and a full output for a slice update per op.
        *temporary = temporary.saturating_add(fp32.saturating_mul(4));
        for name in [&op.down_tensor, &op.up_tensor, &op.diff_tensor].into_iter().flatten() {
            let tensor = prepared.source_header(&op.source_path)
                .and_then(|header| header.tensors.get(name)).ok_or_else(unavailable)?;
            let bytes = tensor.file_offset_end - tensor.file_offset_start;
            let (_, width) = SafetensorsDType::from_raw(&tensor.raw_dtype);
            let fp32 = bytes.checked_div(width as u64).ok_or_else(unavailable)?.saturating_mul(4);
            // The call retains all host factors and builds GPU uploads, casts and slices.
            *temporary = temporary
                .saturating_add(bytes.saturating_mul(2))
                .saturating_add(fp32.saturating_mul(2))
                .saturating_add(read_slab(bytes));
        }
    }
    let scratch_peak = scratch.values().map(|&(temporary, _)| temporary).max().unwrap_or(0);
    Ok(Memory {
        wired: replacement_bytes,
        peak: replacement_bytes.saturating_add(scratch_peak),
    })
}

fn anima_staged_lora_memory(
    paths: &vesperforge::image_manifest::AnimaPaths, loras: &[MossLoraLayer], image_rows: u64,
) -> Result<crate::registry::AnimaLoraMemory> {
    let refs: Vec<&Path> = loras.iter().map(|l| Path::new(&l.path)).collect();
    crate::registry::inspect_anima_lora_memory(paths, &refs, image_rows).map_err(crate::text_api::invalid)
}

#[allow(clippy::too_many_arguments)]
fn adjust_anima_staged_request_memory(
    base_memory: Memory, stages: crate::registry::StagedImageStages,
    anima_dit: Option<&crate::registry::AnimaDitMeta>,
    explicit_wired: bool, explicit_peak: bool, explicit_lane_base_bytes: u64,
    width: u32, height: u32,
    lora: &crate::registry::AnimaLoraMemory, env_override: Option<&str>,
) -> Result<Memory> {
    match crate::registry::parse_anima_resident_layers_env(env_override, anima_dit.map(|d| d.num_layers)) {
        Some(crate::registry::AnimaResidentLayers::OutOfRange { requested, num_layers }) => {
            return Err(Fault::new("invalid_config", format!("VESPERFORGE_ANIMA_RESIDENT_LAYERS={requested} exceeds Anima layer count {num_layers}")));
        }
        Some(crate::registry::AnimaResidentLayers::Invalid) => {
            return Err(Fault::new("invalid_config", "VESPERFORGE_ANIMA_RESIDENT_LAYERS must be a non-negative integer"));
        }
        _ => {}
    }
    let image_rows = (u64::from(width) / 16).saturating_mul(u64::from(height) / 16);
    let dit_stage = if let Some(dit) = anima_dit {
        let req_act = crate::registry::anima_dit_activation_bytes(image_rows, dit.hidden_size, dit.ffn_size);
        let req_rope = crate::registry::anima_dit_rope_bytes(image_rows, dit.head_dim);
        let rope_delta = req_rope.saturating_sub(dit.rope_1024_bytes);
        let dit_wired_no_lora = stages.dit.wired.saturating_add(rope_delta);
        let dit_margin = (dit_wired_no_lora / 4).clamp(64 << 20, 2 << 30).max(req_act);
        let dit_peak_no_lora = stages.dit.peak.saturating_add(rope_delta).max(dit_wired_no_lora.saturating_add(dit_margin));
        Memory { wired: dit_wired_no_lora.saturating_add(lora.dit.wired), peak: dit_peak_no_lora.saturating_add(lora.dit.peak) }
    } else {
        Memory { wired: stages.dit.wired.saturating_add(lora.dit.wired), peak: stages.dit.peak.saturating_add(lora.dit.peak) }
    };
    let aux_stage = Memory { wired: stages.aux.wired.saturating_add(lora.aux.wired), peak: stages.aux.peak.saturating_add(lora.aux.peak) };
    let combined = stages.non_dit.max(aux_stage).max(dit_stage);
    let wired = if explicit_wired { base_memory.wired } else { combined.wired.max(64 << 20) };
    let peak = if explicit_peak { base_memory.peak } else { combined.peak.max(explicit_lane_base_bytes) };
    Ok(Memory { wired, peak: peak.max(wired) })
}

fn capability_fault(error: CapabilityError) -> Fault {
    let pointer = match &error {
        CapabilityError::UnsupportedSlot { slot, .. } => {
            format!("/{}", serde_json::to_value(slot).unwrap().as_str().unwrap())
        }
        CapabilityError::UnsupportedControl { .. } => "/controls".into(),
        CapabilityError::InvalidField { field, .. } => format!("/{field}"),
    };
    let fault = match error {
        CapabilityError::UnsupportedSlot { message, .. }
        | CapabilityError::UnsupportedControl { message, .. } => unsupported(&message),
        CapabilityError::InvalidField { message, .. } => crate::text_api::invalid(message),
    };
    fault.at(pointer)
}

fn build_non_upscale_pipeline(specs: &[ProcessorSpec]) -> Result<ImagePipeline> {
    ImagePipeline::from_specs_with(specs, |_| {
        Err(vesperforge::image_job::ImageError::Invalid(
            "unexpected upscale processor inside non-upscale pipeline".into(),
        ))
    })
    .map_err(|e| crate::text_api::invalid(e.to_string()))
}

fn handoff_to_image_frame(frame: HandoffFrame) -> Result<ImageFrame> {
    match frame.data {
        HandoffPixels::RgbF32(values) => {
            ImageFrame::from_f32(frame.width, frame.height, frame.channels, &values)
                .map_err(|e| Fault::new("invalid_asset", format!("Frame upload failed: {e}")))
        }
        HandoffPixels::U8(bytes) => match frame.channels {
            3 => ImageFrame::from_rgb8(frame.width, frame.height, bytes)
                .map_err(|e| Fault::new("invalid_asset", format!("Invalid RGB frame: {e}"))),
            4 => ImageFrame::from_rgba8(frame.width, frame.height, bytes)
                .map_err(|e| Fault::new("invalid_asset", format!("Invalid RGBA frame: {e}"))),
            _ => Err(Fault::new("invalid_asset", "Unsupported channel count")),
        },
    }
}

fn image_frame_to_handoff(frame: ImageFrame) -> Result<HandoffFrame> {
    let w = frame.width();
    let h = frame.height();
    let c = frame.channels();
    let pixels = frame
        .to_f32()
        .map_err(|e| Fault::new("invalid_asset", format!("Frame download failed: {e}")))?;
    Ok(HandoffFrame {
        width: w,
        height: h,
        channels: c,
        data: HandoffPixels::RgbF32(pixels),
    })
}

fn start_upscale_run_on_device(
    device: &mut dyn ImageDevice,
    frame: ImageFrame,
    scale: Option<u32>,
    options: RunOptions,
    post_processors: Vec<ProcessorSpec>,
    model_name: &str,
    handoff_only: bool,
) -> Result<Box<dyn ImageRun>> {
    let Some(up_dev) = device.as_any_mut().downcast_mut::<UpscaleResidentDevice>() else {
        return Err(Fault::new(
            "device_unavailable",
            format!("Model `{model_name}` is not an upscale device"),
        ));
    };
    let upscaler = up_dev
        .upscaler
        .as_ref()
        .cloned()
        .ok_or_else(|| Fault::new("device_unavailable", "Upscaler is unloaded"))?;
    if let Some(want) = scale
        && want != upscaler.scale()
    {
        return Err(crate::text_api::invalid(format!(
            "Model `{model_name}` has native scale {}x, not {want}x",
            upscaler.scale()
        )));
    }
    let pipeline = build_non_upscale_pipeline(&post_processors)?;
    let handle = upscaler.start_run(frame, &options).map_err(upscale_fault)?;
    Ok(Box::new(UpscaleRun {
        handle: Some(handle),
        pipeline,
        handoff_only,
    }))
}

#[allow(clippy::too_many_arguments)]
fn start_moss_run_on_device(
    device: &mut dyn ImageDevice,
    moss: Arc<ConfiguredMoss>,
    positive: &[u32],
    negative: &[u32],
    width: u32,
    height: u32,
    loras: &[MossLoraLayer],
    prepared_loras: Option<PreparedLoras>,
    request_wired: u64,
    plan: ImagePlan,
    seed: u64,
    pre_upscale_processors: &[ProcessorSpec],
    handoff_only: bool,
) -> Result<Box<dyn ImageRun>> {
    if let Some(loras) = &prepared_loras {
        loras.validate().map_err(|err| crate::text_api::invalid(err.to_string()).at("/loras"))?;
    }
    let pipeline = build_non_upscale_pipeline(pre_upscale_processors)?;
    let sigmas = plan.sigmas(MOSS_SHIFT);
    let load_precision = if plan.route == DenoisePrecision::Exact {
        PrecisionMode::Exact
    } else {
        moss.precision
    };
    if let Some(resident) = device.as_any_mut().downcast_mut::<MossResidentDevice>() {
        if prepared_loras.is_some() {
            return Err(image_checkpoint_changed());
        }
        let state_rc = resident.state.clone();
        let mut state = state_rc.borrow_mut();
        let cond_key = MossCondKey::from_paths(
            &moss.config.text_encoder,
            &moss.config.tokenizer,
            positive.to_vec(),
            negative.to_vec(),
            MOSS_CFG,
            state.precision_tag,
        )
        .ok();
        let approx_cond_bytes = estimate_moss_cond_bytes(positive, negative, MOSS_CFG);
        let params = MossStartParams {
            sigmas,
            seed,
            width: width as i32,
            height: height as i32,
            loras: loras.to_vec(),
            prepared_loras: None,
            moss,
            positive: positive.to_vec(),
            negative: negative.to_vec(),
            load_precision,
        };
        let phase = if let Some(model) = state.model.as_ref().cloned() {
            if let Some(cond) = state.lookup_cached_cond(cond_key.as_ref()) {
                MossRunPhase::StartRun {
                    model,
                    cond,
                    params,
                    staged: false,
                }
            } else {
                MossRunPhase::EncodeText {
                    stepper: None,
                    target: MossRunTarget::Resident {
                        state: state_rc.clone(),
                        cond_key,
                        approx_cond_bytes,
                        open_waiter: None,
                    },
                    params,
                }
            }
        } else {
            let flight_id = state.ensure_open_flight()?;
            MossRunPhase::OpenResidentModel {
                target: MossRunTarget::Resident {
                    state: state_rc.clone(),
                    cond_key,
                    approx_cond_bytes,
                    open_waiter: Some(MossOpenWaiterGuard::new(state_rc.clone(), flight_id)),
                },
                params,
            }
        };
        return Ok(Box::new(MossImageRun::new(
            phase,
            plan,
            pipeline,
            handoff_only,
            None,
        )));
    }
    if let Some(staged) = device.as_any_mut().downcast_mut::<MossStagedDevice>() {
        if prepared_loras.is_none() && !loras.is_empty() {
            return Err(image_checkpoint_changed());
        }
        require_unchanged_image(moss.disk_fingerprint.as_ref())?;
        let arbiter = vesperforge::governor::WiredLimitArbiter::global();
        let demand_cache = staged.cache_limit.or(Some(4 << 30));
        let slot = arbiter
            .acquire_slot(vesperforge::governor::WiredDemand {
                resident_wired_bytes: moss.config.lane_wired_bytes
                    .max(moss.lane_memory.wired)
                    .max(request_wired),
                target_wired_bytes: staged.wired_limit,
                cache_limit_bytes: demand_cache,
            })
            .map_err(|_| Fault::new("invalid_config", "MLX rejected an allocator limit"))?;
        let params = MossStartParams {
            sigmas,
            seed,
            width: width as i32,
            height: height as i32,
            loras: Vec::new(),
            prepared_loras,
            moss,
            positive: positive.to_vec(),
            negative: negative.to_vec(),
            load_precision,
        };
        return Ok(Box::new(MossImageRun::new(
            MossRunPhase::EncodeText {
                stepper: None,
                target: MossRunTarget::Staged,
                params,
            },
            plan,
            pipeline,
            handoff_only,
            Some(slot),
        )));
    }
    Err(Fault::new(
        "device_unavailable",
        "Device is not a MOSS image model",
    ))
}

#[allow(clippy::too_many_arguments)]
fn single_model_spec(
    id: String,
    kind: ModelKind,
    path: PathBuf,
    residency_mode: ResidencyMode,
    precision: PrecisionMode,
    wired_bytes: u64,
    peak_bytes: u64,
    lane_base_bytes: u64,
) -> ModelSpec {
    let family = match kind {
        ModelKind::Text => "text",
        ModelKind::Image => "moss-image",
        ModelKind::Upscale => "upscale",
    };
    ModelSpec {
        id,
        kind,
        family: family.into(),
        path,
        max_position_embeddings: 0,
        weights_digest: String::new(),
        disk_fingerprint: None,
        precision,
        convert_target: "auto".into(),
        quant_cache_dir: None,
        residency_mode,
        preload: false,
        pinned: false,
        idle_ttl_ms: 0,
        switch_aging_ms: 15_000,
        queue_wait_timeout_ms: 60_000,
        load_timeout_ms: 180_000,
        min_residency_override_ms: None,
        estimate_available: true,
        full_wired_bytes: wired_bytes,
        full_peak_bytes: peak_bytes,
        min_wired_bytes: wired_bytes,
        min_peak_bytes: peak_bytes,
        load_peak_wired_bytes: wired_bytes,
        load_peak_bytes: peak_bytes,
        l1_reclaimable_bytes: 0,
        lane_base_bytes,
        lane_bytes_per_token: 0,
        lane_reserve_tokens: 0,
        default_for: Vec::new(),
        image_profile: None,
    }
}

fn upscale_factor(kind: Option<crate::protocol::UpscaleModelKind>) -> u64 {
    use crate::protocol::UpscaleModelKind as K;
    match kind {
        Some(K::RealEsrganX2Plus | K::RealCugan2x | K::RealCuganPro2x) => 2,
        Some(K::RealCugan3x | K::RealCuganPro3x) => 3,
        Some(
            K::RealEsrganX4Plus
            | K::RealEsrganAnime6B
            | K::RealEsrganGeneralX4V3
            | K::RealCugan4x,
        )
        | None => 4,
    }
}

fn advance_proc_dims(w: &mut u64, h: &mut u64, procs: &[ProcessorSpec]) {
    for proc_spec in procs {
        match proc_spec {
            ProcessorSpec::ResizeFit(r) => {
                let cw = (*w).min(u32::MAX as u64).max(1) as u32;
                let ch = (*h).min(u32::MAX as u64).max(1) as u32;
                let (nw, nh) = r.target(cw, ch);
                *w = u64::from(nw);
                *h = u64::from(nh);
            }
            ProcessorSpec::PadMultiple(p) if p.multiple > 0 => {
                let m = u64::from(p.multiple);
                *w = w.div_ceil(m).saturating_mul(m);
                *h = h.div_ceil(m).saturating_mul(m);
            }
            _ => {}
        }
    }
}

fn handoff_upper_bytes(w: u64, h: u64) -> usize {
    usize::try_from(w)
        .ok()
        .and_then(|wv| usize::try_from(h).ok().map(|hv| (wv, hv)))
        .and_then(|(wv, hv)| wv.checked_mul(hv))
        .and_then(|px| px.checked_mul(4))
        .and_then(|ch| ch.checked_mul(std::mem::size_of::<f32>()))
        .unwrap_or(usize::MAX)
}

fn estimate_pipeline_handoff_bounds(
    width: u32,
    height: u32,
    pre_upscale: &[ProcessorSpec],
    upscale_groups: &[(UpscaleSpec, String, Memory, Vec<ProcessorSpec>)],
) -> (usize, Vec<usize>) {
    let mut w = u64::from(width);
    let mut h = u64::from(height);
    advance_proc_dims(&mut w, &mut h, pre_upscale);
    let mut peak_bytes = handoff_upper_bytes(w, h);
    let total = upscale_groups.len();
    let mut stage_caps = Vec::with_capacity(total);
    for (idx, (u, _, _, trailing)) in upscale_groups.iter().enumerate() {
        if idx + 1 == total {
            stage_caps.push(0);
            continue;
        }
        let factor = upscale_factor(u.model);
        w = w.saturating_mul(factor);
        h = h.saturating_mul(factor);
        advance_proc_dims(&mut w, &mut h, trailing);
        let stage_upper = handoff_upper_bytes(w, h);
        peak_bytes = peak_bytes.max(stage_upper);
        stage_caps.push(stage_upper);
    }
    (peak_bytes, stage_caps)
}

impl ImageEngineBackend for NativeImages {
    fn available(&self) -> bool {
        !self.moss_models.read().unwrap().is_empty()
            || !self.staged_models.read().unwrap().is_empty()
            || !self.upscale_paths.is_empty()
    }

    fn prepare(&self, request: ImageJob) -> Result<Prepared<dyn ImageRun>> {
        match self.prepare_on_device(request)? {
            PreparedImage::Standalone(prepared) => Ok(prepared),
            PreparedImage::Device(_) | PreparedImage::GenThenUpscale(_) => Err(unsupported(
                "Device-owned image jobs require prepare_on_device",
            )),
        }
    }

    fn image_capabilities(&self, id: &str, family: &str, digest: &str) -> Value {
        // Release each lock before taking the next, so this never waits on one while holding the other.
        let krea = self.staged_models.read().unwrap().get(id).and_then(|model| model.krea_defaults());
        let moss = self.moss_models.read().unwrap().get(id).map(|model| model.precision.into());
        image_capabilities(family, digest, krea, moss.unwrap_or_default())
    }

    fn loras(&self, requested: Option<&str>) -> LoraListing {
        // Only a full listing can prune the cache. Keep entries added during the scan.
        let mut stale = requested.is_none().then(|| {
            self.lora_cache
                .lock()
                .unwrap()
                .keys()
                .copied()
                .collect::<HashSet<_>>()
        });
        let mut roots = BTreeMap::new();
        for (id, model) in self.moss_models.read().unwrap().iter() {
            if let Some(root) = &model.config.lora_dir {
                roots.insert(id.clone(), root.clone());
            }
        }
        for (id, model) in self.staged_models.read().unwrap().iter() {
            if let Some(root) = model.lora_dir() {
                roots.insert(id.clone(), root.to_owned());
            }
        }
        let mut records = Vec::new();
        let mut complete = true;
        for (id, root) in roots {
            if requested.is_some_and(|model| model != id) {
                continue;
            }
            let opened = (root.canonicalize().as_ref().ok() == Some(&root))
                .then(|| {
                    OpenOptions::new()
                        .read(true)
                        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
                        .open(&root)
                        .ok()
                })
                .flatten()
                .zip(fs::read_dir(&root).ok());
            let Some((dir, entries)) = opened else {
                complete = false;
                continue;
            };
            let mut names = std::collections::BTreeSet::new();
            for entry in entries {
                let Ok(entry) = entry else {
                    complete = false;
                    continue;
                };
                if entry.path().extension().is_none_or(|ext| ext != "safetensors") {
                    continue;
                }
                match entry.file_type() {
                    Ok(kind) if kind.is_file() => {
                        names.insert(entry.file_name());
                    }
                    Ok(_) => {}
                    Err(_) => complete = false,
                }
            }
            for name in names {
                let Some((name, entry)) = name.to_str().and_then(|name| Some((name, CString::new(name).ok()?))) else {
                    complete = false;
                    continue;
                };
                // The directory descriptor confines reads even if a listed file is replaced.
                let fd = unsafe {
                    libc::openat(
                        dir.as_raw_fd(),
                        entry.as_ptr(),
                        libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK,
                    )
                };
                if fd < 0 {
                    complete = false;
                    continue;
                }
                let Ok((key, info)) = self.lora_info(unsafe { File::from_raw_fd(fd) }) else {
                    complete = false;
                    continue;
                };
                if let Some(stale) = &mut stale {
                    stale.remove(&key);
                }
                records.push(json!({
                    "model": id, "name": name, "sha256": info.sha256,
                    "bytes": info.bytes, "trigger_words": info.trigger_words,
                }));
            }
        }
        // A partial scan cannot tell a removed file from one it failed to read.
        if complete && let Some(stale) = stale.filter(|keys| !keys.is_empty()) {
            let mut cache = self.lora_cache.lock().unwrap();
            for key in stale {
                cache.remove(&key);
            }
            if cache.len() < cache.capacity() / 2 {
                cache.shrink_to_fit();
            }
        }
        LoraListing { data: records, complete }
    }

    fn prepare_on_device(&self, request: ImageJob) -> Result<PreparedImage> {
        self.prepare_with_details(request).map(|(prepared, _)| prepared)
    }

    fn prepare_with_details(&self, request: ImageJob) -> Result<(PreparedImage, ImageDetails)> {
        self.prepare_opened(request, None, true, None)
    }

    fn prepare_with_details_cancellable(
        &self,
        request: ImageJob,
        cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    ) -> Result<(PreparedImage, ImageDetails)> {
        self.prepare_opened(request, None, true, cancel.as_deref())
    }

    fn plan(
        &self,
        request: ImageJob,
        changed: Option<(&ModelSpec, &DualGateBudget)>,
    ) -> Result<(PreparedImage, ImageDetails)> {
        // An upscale job opens its weights by path.
        let opened = changed.filter(|(spec, _)| spec.kind == ModelKind::Image)
            .map(|(spec, budget)| self.open_image_model(spec, budget)).transpose()?;
        self.prepare_opened(request, opened, false, None)
    }
}

impl NativeImages {
    /// Prepare `request` against `opened`, or against the published checkpoint without it.
    fn prepare_opened(
        &self,
        request: ImageJob,
        opened: Option<OpenedImage>,
        precompute_adaln: bool,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<(PreparedImage, ImageDetails)> {
        match request {
            ImageJob::Upscale {
                model,
                input,
                scale,
                tile_size,
            } => {
                let (model_id, kind, weights, memory) = self.resolve_upscale_entry(&model)
                    .map_err(|fault| fault.at("/model"))?;
                let bytes = decode_image_data(&input).map_err(|fault| fault.at("/input"))?;
                let frame = ImageFrame::decode(&bytes)
                    .map_err(|e| crate::text_api::invalid(format!("Invalid input image: {e}")).at("/input"))?;
                let native_scale = if let Some(kind) = kind {
                    Some(upscale::arch_of(kind).scale())
                } else if scale.is_some() {
                    let checkpoint = upscale::pth::load(&weights).map_err(|_| {
                        crate::text_api::invalid("Cannot inspect the upscale checkpoint")
                            .at("/model")
                    })?;
                    Some(
                        upscale::prepare(&checkpoint, None)
                            .map_err(|_| {
                                crate::text_api::invalid("Invalid upscale checkpoint").at("/model")
                            })?
                            .arch
                            .scale(),
                    )
                } else {
                    None
                };
                if let (Some(native), Some(want)) = (native_scale, scale)
                    && native != want
                {
                    return Err(crate::text_api::invalid(format!("Model has native scale {native}x, not {want}x"))
                        .at("/scale"));
                }
                let tile = tile_size.unwrap_or(512).max(16);
                let details = ImageDetails { effective: json!({
                    "model": model_id, "scale": native_scale.or(scale), "tile_size": tile,
                    "width": native_scale.map(|scale| frame.width().saturating_mul(scale)),
                    "height": native_scale.map(|scale| frame.height().saturating_mul(scale)),
                }), ..Default::default() };
                let options = RunOptions {
                    tiling: Tiling::Exact,
                    tile,
                    clamp: true,
                };
                let wired_limit = self.wired_limit;
                let cache_limit = self.cache_limit;
                let load_weights = weights.clone();
                let single_id = model_id.clone();
                let load_if_single: Box<dyn FnOnce() -> Result<Box<dyn ImageDevice>> + Send> =
                    Box::new(move || {
                        let est_wired = std::fs::metadata(&load_weights)
                            .map(|m| m.len().max(64 << 20))
                            .unwrap_or(64 << 20);
                        let dummy_spec = single_model_spec(
                            single_id,
                            ModelKind::Upscale,
                            load_weights.clone(),
                            ResidencyMode::ResidentDit,
                            PrecisionMode::Auto,
                            est_wired,
                            est_wired,
                            memory.wired,
                        );
                        let dev = open_upscale_resident_device(
                            &load_weights,
                            kind,
                            &dummy_spec,
                            wired_limit,
                            cache_limit,
                        )?;
                        Ok(Box::new(dev))
                    });
                let model_for_err = model.clone();
                let stage = PreparedStage {
                    model_id,
                    memory,
                    load_if_single: Some(load_if_single),
                    start: Box::new(move |device| {
                        start_upscale_run_on_device(
                            device,
                            frame,
                            scale,
                            options,
                            Vec::new(),
                            &model_for_err,
                            false,
                        )
                    }),
                };
                Ok((PreparedImage::Device(stage), details))
            }
            ImageJob::Generate {
                model,
                prompt,
                negative_prompt,
                size,
                base,
                mask,
                controls,
                references,
                strength,
                loras,
                post_processors,
                seed,
                options,
            } => {
                let resolved_processors = self.resolve_processors(&post_processors)
                    .map_err(|fault| fault.at("/post_processors"))?;
                build_non_upscale_pipeline(&post_processors.iter().filter(|p| !matches!(p, ProcessorSpec::Upscale(_))).cloned().collect::<Vec<_>>(),
                ).map_err(|fault| fault.at("/post_processors"))?;
                let seed = seed.unwrap_or_else(crate::random_seed);
                let spec = ImageJobSpec {
                    model: model.clone(),
                    prompt: prompt.clone(),
                    negative_prompt: negative_prompt.clone(),
                    base: base.map(|id| ImageInput::Asset { id }),
                    mask: mask.map(|id| MaskInput {
                        image: ImageInput::Asset { id },
                        invert: false,
                    }),
                    references: references
                        .into_iter()
                        .map(|id| ReferenceImage {
                            image: ImageInput::Asset { id },
                            role: ReferenceRole::Style,
                            weight: 1.0,
                        })
                        .collect(),
                    controls: controls
                        .iter()
                        .map(|c| {
                            let kind = c["kind"]
                                .as_str()
                                .and_then(|k| serde_json::from_value(json!(k)).ok())
                                .unwrap_or(ControlKind::Canny);
                            ControlInput {
                                kind,
                                image: ImageInput::Asset { id: "ctrl".into() },
                                strength: 1.0,
                            }
                        })
                        .collect(),
                    strength,
                    size,
                    loras,
                    seed: Some(seed),
                    count: 1,
                    pre_processors: Vec::new(),
                    post_processors,
                };
                let opened = match opened {
                    Some(opened) => Some(opened),
                    None => self.staged_models.read().unwrap().get(&model).cloned().map(OpenedImage::Staged),
                };
                if let Some(OpenedImage::Staged(staged)) = opened {
                    let staged_images::Preparation {
                        width, height, mut prepared, mut details,
                        loras,
                    } = staged.prepare(&spec, &options, precompute_adaln, cancel)?;
                    let mut memory = staged.memory;
                    if let Some(anima_paths) = staged.anima_paths() {
                        let image_rows = (u64::from(width) / 16).saturating_mul(u64::from(height) / 16);
                        let lora = if loras.is_empty() {
                            self.record_loras(&mut details, staged.lora_dir(), &loras, None)?;
                            crate::registry::AnimaLoraMemory::default()
                        } else {
                            let mut res = anima_staged_lora_memory(anima_paths, &loras, image_rows)
                                .map_err(|fault| fault.at("/loras"))?;
                            let digests: Vec<String> = res.fingerprints.iter().map(|fp| fp.sha256_hex()).collect();
                            self.record_loras_with_digests(&mut details, staged.lora_dir(), &loras, None, Some(&digests))?;
                            if let staged_images::PreparedStaged::Anima { lora_fingerprints, .. } = &mut prepared {
                                *lora_fingerprints = std::mem::take(&mut res.fingerprints);
                            }
                            res
                        };
                        let env_val = std::env::var("VESPERFORGE_ANIMA_RESIDENT_LAYERS").ok();
                        memory = adjust_anima_staged_request_memory(
                            memory, staged.stages(), staged.anima_dit(), staged.explicit_wired_override(),
                            staged.explicit_peak_override(), staged.explicit_lane_base_bytes(),
                            width, height, &lora, env_val.as_deref(),
                        )?;
                    } else {
                        self.record_loras(&mut details, staged.lora_dir(), &loras, None)?;
                    }
                    let wired_limit = self.wired_limit;
                    let cache_limit = self.cache_limit;
                    let models = self.staged_models.clone();
                    let run_id = model.clone();
                    return self.prepare_generation_pipeline(
                        model, memory, width, height, resolved_processors,
                        Box::new(|| Ok(Box::new(StagedImageDevice))),
                        Box::new(move |device, processors, handoff_only| {
                            require_current_image(&models, &run_id, &staged)?;
                            staged.start(device, prepared, width, height, seed,
                                memory, wired_limit, cache_limit, processors, handoff_only,
                                )
                        }),
                    ).map(|prepared| (prepared, details));
                }

                let (model_id, moss) = match opened {
                    Some(OpenedImage::Moss(moss)) => (model, moss),
                    _ => self.resolve_moss(&model).map_err(|fault| fault.at("/model"))?,
                };
                let precision = options.precision.unwrap_or(moss.precision.into());
                let plan = ImagePlan::new(precision);
                let sampler = moss_sampler_name(plan.sampler);
                if options.steps.is_some_and(|steps| steps != plan.steps) {
                    return Err(crate::text_api::invalid(format!(
                        "MOSS-Image precision {precision} requires exactly {} steps", plan.steps,
                    )).at("/steps"));
                }
                if options.cfg.is_some_and(|cfg| cfg != MOSS_CFG) {
                    return Err(crate::text_api::invalid("MOSS-Image requires CFG 3.0").at("/cfg"));
                }
                if options.sampler.as_deref().is_some_and(|s| !s.trim().eq_ignore_ascii_case(sampler)) {
                    return Err(crate::text_api::invalid(format!(
                        "MOSS-Image precision {precision} requires the {sampler} sampler",
                    )).at("/sampler"));
                }
                let caps = ModelCapabilities::moss_image();
                caps.validate(&spec).map_err(capability_fault)?;
                let (width, height) = spec.pixels(&caps).map_err(|err| capability_fault(err).at("/size"))?;

                let loras = resolve_lora_layers(&spec.loras, moss.config.lora_dir.as_deref())
                    .map_err(|fault| fault.at("/loras"))?;
                let fallback = (moss.residency, moss.lane_memory, moss.exact_lane_memory);
                let (effective_residency, lane_memory, exact_lane_memory) =
                    if moss.disk_fingerprint.is_some() {
                        fallback
                    } else {
                        self.live_specs.read().unwrap().get(&model_id).copied().unwrap_or(fallback)
                    };
                let (lora_memory, prepared_loras) = if loras.is_empty() {
                    (Memory::default(), None)
                } else {
                    let pristine = PristineSource::open(&moss.config.transformer)
                        .map_err(|_| unavailable())?;
                    let target =
                        TargetModel::from_header(pristine.header()).map_err(|_| unavailable())?;
                    if effective_residency == ResidencyMode::StagedStreaming {
                        let loras = prepare_lora_layers(&loras, &target)
                            .map_err(|e| crate::text_api::invalid(e.to_string()).at("/loras"))?;
                        let memory = moss_staged_lora_memory(pristine.header(), &loras)
                            .map_err(|fault| fault.at("/loras"))?;
                        (memory, Some(loras))
                    } else {
                        normalize_lora_layers(&loras, &target)
                            .map_err(|e| crate::text_api::invalid(e.to_string()).at("/loras"))?;
                        (Memory::default(), None)
                    }
                };
                let base_memory = if effective_residency != ResidencyMode::StagedStreaming {
                    lane_memory
                } else if plan.route == DenoisePrecision::Exact {
                    exact_lane_memory
                } else if !loras.is_empty() {
                    exact_lane_memory.max(lane_memory)
                } else {
                    lane_memory
                };
                let memory = Memory {
                    wired: base_memory.wired.saturating_add(lora_memory.wired),
                    peak: base_memory.peak.saturating_add(lora_memory.peak),
                };
                let positive = encode_prompt(&moss.tokenizer, &prompt)
                    .map_err(|_| crate::text_api::invalid("Failed to tokenize image prompt").at("/prompt"))?;
                let negative = encode_prompt(&moss.tokenizer, negative_prompt.as_deref().unwrap_or(""))
                    .map_err(|_| crate::text_api::invalid("Failed to tokenize image prompt").at("/negative_prompt"))?;
                let mut details = ImageDetails { effective: json!({
                    "model": model_id, "width": width, "height": height, "seed": seed,
                    "precision": precision, "steps": plan.steps, "cfg": MOSS_CFG, "sampler": sampler,
                    "prompt_tokens": positive.len(), "max_prompt_tokens": null,
                    "weights_digest": moss.disk_fingerprint.as_ref().map(|disk| &disk.weights_digest),
                }), ..Default::default() };
                self.record_loras(
                    &mut details, moss.config.lora_dir.as_deref(), &loras, prepared_loras.as_ref(),
                )?;
                let wired_limit = self.wired_limit;
                let cache_limit = self.cache_limit;
                let single_moss = moss.clone();
                let single_id = model_id.clone();
                let load_if_single: Box<dyn FnOnce() -> Result<Box<dyn ImageDevice>> + Send> =
                    Box::new(move || {
                        if effective_residency == ResidencyMode::StagedStreaming {
                            return Ok(Box::new(MossStagedDevice {
                                wired_limit,
                                cache_limit,
                            }));
                        }
                        let dummy_spec = single_model_spec(
                            single_id,
                            ModelKind::Image,
                            single_moss.config.transformer.clone(),
                            effective_residency,
                            single_moss.precision,
                            single_moss.config.lane_wired_bytes,
                            single_moss.config.lane_peak_bytes,
                            memory.wired,
                        );
                        Ok(Box::new(MossResidentDevice::pending_single(
                            single_moss,
                            dummy_spec,
                            wired_limit,
                            cache_limit,
                        )))
                    });

                let models = self.moss_models.clone();
                let run_id = model_id.clone();
                self.prepare_generation_pipeline(
                    model_id, memory, width, height, resolved_processors, load_if_single,
                    Box::new(move |device, processors, handoff_only| {
                        require_current_image(&models, &run_id, &moss)?;
                        start_moss_run_on_device(
                            device, moss.clone(), &positive, &negative, width, height,
                            &loras, prepared_loras, memory.wired, plan, seed, processors, handoff_only,
                        )
                    }),
                ).map(|prepared| (prepared, details))
            }
        }
    }
}

fn require_unchanged_image(fingerprint: Option<&DiskFingerprint>) -> Result<()> {
    if fingerprint.is_some_and(DiskFingerprint::has_changed) {
        return Err(image_checkpoint_changed());
    }
    Ok(())
}

fn image_checkpoint_changed() -> Fault {
    Fault::new("device_unavailable", "Image checkpoint changed during request preparation")
}

fn require_current_image<T>(
    models: &RwLock<BTreeMap<String, Arc<T>>>,
    id: &str,
    prepared: &Arc<T>,
) -> Result<()> {
    if models.read().unwrap().get(id).is_some_and(|current| Arc::ptr_eq(current, prepared)) {
        Ok(())
    } else {
        Err(image_checkpoint_changed())
    }
}

impl NativeImages {
    fn prepare_generation_pipeline(
        &self,
        model_id: String,
        memory: Memory,
        width: u32,
        height: u32,
        resolved_processors: Vec<(ProcessorSpec, Option<(String, Memory)>)>,
        load_if_single: Box<dyn FnOnce() -> Result<Box<dyn ImageDevice>> + Send>,
        start: ImageStart,
    ) -> Result<PreparedImage> {
        let has_upscale = resolved_processors.iter()
            .any(|(p, _)| matches!(p, ProcessorSpec::Upscale(_)));
        if !has_upscale {
            let processors: Vec<_> = resolved_processors.into_iter().map(|(p, _)| p).collect();
            return Ok(PreparedImage::Device(PreparedStage {
                model_id,
                memory,
                load_if_single: Some(load_if_single),
                start: Box::new(move |device| start(device, &processors, false)),
            }));
        }
        let mut pre_upscale = Vec::new();
        let mut upscale_groups: Vec<(UpscaleSpec, String, Memory, Vec<ProcessorSpec>)> = Vec::new();
        for (processor, resolved) in resolved_processors {
            match (processor, resolved) {
                (ProcessorSpec::Upscale(up), Some((id, memory))) => {
                    upscale_groups.push((up, id, memory, Vec::new()));
                }
                (other, _) => {
                    if let Some(last) = upscale_groups.last_mut() {
                        last.3.push(other);
                    } else {
                        pre_upscale.push(other);
                    }
                }
            }
        }
        let (handoff_bytes, stage_caps) =
            estimate_pipeline_handoff_bounds(width, height, &pre_upscale, &upscale_groups);
        let gen_stage = PreparedStage {
            model_id,
            memory,
            load_if_single: Some(load_if_single),
            start: Box::new(move |device| start(device, &pre_upscale, true)),
        };
        let wired_limit = self.wired_limit;
        let cache_limit = self.cache_limit;
        let mut upscale_stages = Vec::with_capacity(upscale_groups.len());
        for ((u, up_id, up_mem, trailing), max_following_handoff_bytes) in
            upscale_groups.into_iter().zip(stage_caps)
        {
            let options = u.run_options();
            let up_weights = u.weights.clone();
            let up_kind = u.model;
            let up_id_for_load = up_id.clone();
            let up_id_for_err = up_id.clone();
            let up_load_if_single: Box<dyn FnOnce() -> Result<Box<dyn ImageDevice>> + Send> =
                Box::new(move || {
                    let dummy_spec = single_model_spec(
                        up_id_for_load,
                        ModelKind::Upscale,
                        up_weights.clone(),
                        ResidencyMode::ResidentDit,
                        PrecisionMode::Auto,
                        up_mem.wired,
                        up_mem.peak,
                        up_mem.wired,
                    );
                    let dev = open_upscale_resident_device(
                        &up_weights,
                        up_kind,
                        &dummy_spec,
                        wired_limit,
                        cache_limit,
                    )?;
                    Ok(Box::new(dev))
                });
            upscale_stages.push(PreparedUpscaleStage {
                model_id: up_id,
                memory: up_mem,
                max_following_handoff_bytes,
                load_if_single: Some(up_load_if_single),
                start: Box::new(move |device, handoff, is_last| {
                    let frame = handoff_to_image_frame(handoff)?;
                    start_upscale_run_on_device(
                        device,
                        frame,
                        None,
                        options,
                        trailing,
                        &up_id_for_err,
                        !is_last,
                    )
                }),
            });
        }
        Ok(PreparedImage::GenThenUpscale(PreparedPipeline {
            gen_stage,
            handoff_bytes,
            upscale_stages,
        }))
    }
}

const MOSS_COND_BYTES_PER_TOKEN: usize = 4096 * 4;
const MOSS_COND_MIN_APPROX_BYTES: usize = 64 * 1024;

fn estimate_moss_cond_bytes(positive: &[u32], negative: &[u32], guidance: f32) -> usize {
    let neg_tokens = if guidance == 1.0 || positive == negative {
        0
    } else {
        negative.len()
    };
    positive
        .len()
        .saturating_add(neg_tokens)
        .saturating_mul(MOSS_COND_BYTES_PER_TOKEN)
        .max(MOSS_COND_MIN_APPROX_BYTES)
}

fn upscale_fault(error: upscale::UpscaleError) -> Fault {
    Fault::new("device_unavailable", format!("Upscale failed: {error}"))
}

struct UpscaleRun {
    handle: Option<upscale::UpscaleRunHandle>,
    pipeline: ImagePipeline,
    handoff_only: bool,
}

impl ImageRun for UpscaleRun {
    fn stage(&self) -> ImageStage {
        ImageStage::Upscaling
    }

    fn advance(&mut self) -> Result<Option<Asset>> {
        match self.advance_stage()? {
            Some(ImageStageOutput::Asset(asset)) => Ok(Some(asset)),
            Some(ImageStageOutput::Handoff(_)) => Err(Fault::internal()),
            None => Ok(None),
        }
    }

    fn advance_stage(&mut self) -> Result<Option<ImageStageOutput>> {
        let handle = self.handle.as_mut().ok_or_else(Fault::internal)?;
        if !handle.step().map_err(upscale_fault)? {
            return Ok(None);
        }
        let out = self.handle.take().unwrap().finish().map_err(upscale_fault)?;
        let out = self
            .pipeline
            .run(out, &mut || {})
            .map_err(|e| Fault::new("device_unavailable", format!("Post-processor failed: {e}")))?;
        if self.handoff_only {
            return Ok(Some(ImageStageOutput::Handoff(image_frame_to_handoff(out)?)));
        }
        let bytes = out
            .encode(EncodeFormat::Png, 1.0)
            .map_err(|e| Fault::new("invalid_asset", format!("PNG encode failed: {e}")))?;
        Ok(Some(ImageStageOutput::Asset(Asset {
            media_type: "image/png",
            bytes,
        })))
    }

    fn abort(&mut self) {
        self.handle.take();
    }
}

#[cfg(test)]
mod upscale_tests {
    use super::*;

    #[test]
    fn tiled_upscale_yields_and_aborts_on_the_calling_thread() {
        let archs = [
            upscale::Arch::Rrdb { blocks: 2, features: 8, growth: 4, unshuffle: 1 },
            upscale::Arch::Compact { convs: 2, features: 8, scale: 2 },
            upscale::Arch::Cugan { scale: 2, pro: false },
        ];
        let pixels: Vec<_> = (0..32 * 32 * 3).map(|i| (i % 127) as f32 / 127.0).collect();
        let image = || ImageFrame::from_f32_rgb(32, 32, &pixels).unwrap();
        let options = RunOptions { tile: 16, ..RunOptions::default() };
        for arch in archs {
            let checkpoint = upscale::synthetic_checkpoint(arch, 23, upscale::pth::DType::F32);
            let model = upscale::Upscaler::from_checkpoint(&checkpoint, None, upscale::Precision::Fp32).unwrap();
            let (expected, stats) = model.run(image(), &options, &mut || {}).unwrap();
            let start = || UpscaleRun {
                handle: Some(model.start_run(image(), &options).unwrap()),
                pipeline: build_non_upscale_pipeline(&[]).unwrap(),
                handoff_only: true,
            };

            let mut run = start();
            for _ in 0..stats.tiles {
                assert!(run.advance_stage().unwrap().is_none(), "{arch:?}");
            }
            let Some(ImageStageOutput::Handoff(frame)) = run.advance_stage().unwrap() else {
                panic!("upscale output missing after {} tiles for {arch:?}", stats.tiles);
            };
            let HandoffPixels::RgbF32(actual) = frame.data else {
                panic!("upscale handoff must retain full precision");
            };
            assert!(stats.tiles >= 4, "{arch:?}");
            let expected = expected.to_f32().unwrap();
            assert_eq!(actual.len(), expected.len());
            assert!(actual.iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits()), "{arch:?}");

            let mut cancelled = start();
            assert!(cancelled.advance_stage().unwrap().is_none());
            ImageRun::abort(&mut cancelled);
            assert!(cancelled.handle.is_none());
            assert!(cancelled.advance_stage().is_err());
        }
    }
}

const MOSS_TEXT_LAYERS_PER_TICK: i32 = 2;

struct MossStartParams {
    sigmas: Vec<f32>,
    seed: u64,
    width: i32,
    height: i32,
    loras: Vec<MossLoraLayer>,
    prepared_loras: Option<PreparedLoras>,
    moss: Arc<ConfiguredMoss>,
    positive: Vec<u32>,
    negative: Vec<u32>,
    load_precision: PrecisionMode,
}

struct MossOpenWaiterGuard {
    state: Rc<RefCell<MossResidentState>>,
    flight_id: Option<u64>,
}

impl MossOpenWaiterGuard {
    fn new(state: Rc<RefCell<MossResidentState>>, flight_id: u64) -> Self {
        Self {
            state,
            flight_id: Some(flight_id),
        }
    }

    fn flight_id(&self) -> Option<u64> {
        self.flight_id
    }

    fn disarm(&mut self) {
        self.flight_id = None;
    }
}

impl Drop for MossOpenWaiterGuard {
    fn drop(&mut self) {
        if let Some(id) = self.flight_id.take() {
            self.state.borrow_mut().release_open_waiter(Some(id));
        }
    }
}

enum MossRunTarget {
    Resident {
        state: Rc<RefCell<MossResidentState>>,
        cond_key: Option<MossCondKey>,
        approx_cond_bytes: usize,
        open_waiter: Option<MossOpenWaiterGuard>,
    },
    Staged,
}

enum MossRunPhase {
    OpenResidentModel {
        target: MossRunTarget,
        params: MossStartParams,
    },
    EncodeText {
        stepper: Option<MossTextStepper>,
        target: MossRunTarget,
        params: MossStartParams,
    },
    OpenStagedModel {
        // Dropped before staged_slot so any load_io cancel guard releases first.
        future: std::pin::Pin<Box<dyn std::future::Future<Output = Result<MossModel>>>>,
        cond: Rc<MossConditioning>,
        params: MossStartParams,
    },
    StartRun {
        model: Rc<RefCell<MossModel>>,
        cond: Rc<MossConditioning>,
        params: MossStartParams,
        staged: bool,
    },
    Denoising {
        run: OwnedMossRun,
        _staged_model: Option<Rc<RefCell<MossModel>>>,
    },
    Done,
    Cancelled,
}

struct MossImageRun {
    // Phase owns GPU runs, open_steps futures, text steppers, and staged models.
    // Keep it before staged_slot so GPU resources and cancel guards drop before retiring the slot.
    phase: MossRunPhase,
    step: u32,
    waiting_io: bool,
    cancelled: bool,
    wake: Arc<Mutex<Option<Arc<dyn Fn() + Send + Sync>>>>,
    plan: ImagePlan,
    pipeline: ImagePipeline,
    handoff_only: bool,
    staged_slot: Option<vesperforge::governor::WiredSlotId>,
}

impl MossImageRun {
    fn new(
        phase: MossRunPhase,
        plan: ImagePlan,
        pipeline: ImagePipeline,
        handoff_only: bool,
        staged_slot: Option<vesperforge::governor::WiredSlotId>,
    ) -> Self {
        Self {
            phase,
            step: 0,
            waiting_io: false,
            cancelled: false,
            wake: Arc::new(Mutex::new(None)),
            plan,
            pipeline,
            handoff_only,
            staged_slot,
        }
    }

    fn advance_stage_inner(&mut self) -> Result<Option<ImageStageOutput>> {
        self.waiting_io = false;
        let current = std::mem::replace(&mut self.phase, MossRunPhase::Cancelled);
        match current {
            MossRunPhase::OpenResidentModel { mut target, params } => {
                let wake = self.wake.lock().unwrap().clone();
                let MossRunTarget::Resident {
                    state: state_rc,
                    cond_key,
                    open_waiter,
                    ..
                } = &mut target
                else {
                    return Err(Fault::internal());
                };
                let (ready, waiting_io, cached) = {
                    let mut state = state_rc.borrow_mut();
                    if let Some(model) = state.model.as_ref().cloned() {
                        if let Some(guard) = open_waiter.as_mut() {
                            guard.disarm();
                        }
                        *open_waiter = None;
                        let cond = state.lookup_cached_cond(cond_key.as_ref());
                        (true, false, Some((model, cond)))
                    } else {
                        let fid = open_waiter
                            .as_ref()
                            .and_then(MossOpenWaiterGuard::flight_id)
                            .ok_or_else(unavailable)?;
                        let (done, wio) = state.poll_open_flight(fid, wake)?;
                        if done {
                            if let Some(guard) = open_waiter.as_mut() {
                                guard.disarm();
                            }
                            *open_waiter = None;
                            let model = state.model.as_ref().cloned().ok_or_else(unavailable)?;
                            let cond = state.lookup_cached_cond(cond_key.as_ref());
                            (true, false, Some((model, cond)))
                        } else {
                            (false, wio, None)
                        }
                    }
                };
                if !ready {
                    self.waiting_io = waiting_io;
                    self.phase = MossRunPhase::OpenResidentModel { target, params };
                    return Ok(None);
                }
                let (model, cached_cond) = cached.expect("ready resident model");
                self.phase = if let Some(cond) = cached_cond {
                    MossRunPhase::StartRun {
                        model,
                        cond,
                        params,
                        staged: false,
                    }
                } else {
                    MossRunPhase::EncodeText {
                        stepper: None,
                        target,
                        params,
                    }
                };
                Ok(None)
            }
            MossRunPhase::EncodeText {
                mut stepper,
                target,
                params,
            } => {
                if stepper.is_none() {
                    let created = MossTextStepper::create(
                        &params.moss.config.text_encoder,
                        &params.positive,
                        &params.negative,
                        MOSS_CFG,
                    )
                    .map_err(|e| {
                        Fault::new("device_unavailable", format!("MOSS conditioning failed: {e}"))
                    })?;
                    self.phase = MossRunPhase::EncodeText {
                        stepper: Some(created),
                        target,
                        params,
                    };
                    return Ok(None);
                }
                let done = stepper
                    .as_mut()
                    .unwrap()
                    .step(MOSS_TEXT_LAYERS_PER_TICK)
                    .map_err(|e| {
                        Fault::new("device_unavailable", format!("MOSS conditioning failed: {e}"))
                    })?;
                if !done {
                    self.phase = MossRunPhase::EncodeText {
                        stepper,
                        target,
                        params,
                    };
                    return Ok(None);
                }
                let cond = stepper
                    .take()
                    .unwrap()
                    .take_conditioning()
                    .map_err(|e| {
                        Fault::new("device_unavailable", format!("MOSS conditioning failed: {e}"))
                    })?;
                let cond = Rc::new(cond);
                match target {
                    MossRunTarget::Resident {
                        state,
                        cond_key,
                        approx_cond_bytes,
                        ..
                    } => {
                        vesperforge::moss::clear_cache();
                        let mut st = state.borrow_mut();
                        let model = st
                            .model
                            .as_ref()
                            .cloned()
                            .ok_or_else(|| Fault::new("device_unavailable", "MOSS model is unloaded"))?;
                        st.store_cached_cond(cond_key, cond.clone(), approx_cond_bytes);
                        self.phase = MossRunPhase::StartRun {
                            model,
                            cond,
                            params,
                            staged: false,
                        };
                        Ok(None)
                    }
                    MossRunTarget::Staged => {
                        let _ = vesperforge::governor::WiredLimitArbiter::global().purge_and_sync();
                        let transformer = params.moss.config.transformer.clone();
                        let vae = Some(params.moss.config.vae.clone());
                        let options = DenoiseOptions {
                            route: DenoiseRoute::StagedEnvironment,
                            ..moss_load_options(params.load_precision)
                        };
                        let future = Box::pin(async move {
                            MossModel::open_steps(transformer, vae, options, None)
                                .await
                                .map_err(|e| {
                                    eprintln!("MOSS staged initialization failed: {e}");
                                    unavailable()
                                })
                        });
                        self.phase = MossRunPhase::OpenStagedModel {
                            future,
                            cond,
                            params,
                        };
                        Ok(None)
                    }
                }
            }
            MossRunPhase::OpenStagedModel {
                mut future,
                cond,
                params,
            } => {
                let wake = self.wake.lock().unwrap().clone();
                let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
                let (poll, waiting_io) =
                    vesperforge::text::poll_load_io_with_wake(wake, || future.as_mut().poll(&mut cx));
                match poll {
                    std::task::Poll::Pending => {
                        self.waiting_io = waiting_io;
                        self.phase = MossRunPhase::OpenStagedModel {
                            future,
                            cond,
                            params,
                        };
                        Ok(None)
                    }
                    std::task::Poll::Ready(Err(err)) => Err(err),
                    std::task::Poll::Ready(Ok(loaded)) => {
                        let model = Rc::new(RefCell::new(loaded));
                        self.phase = MossRunPhase::StartRun {
                            model,
                            cond,
                            params,
                            staged: true,
                        };
                        Ok(None)
                    }
                }
            }
            MossRunPhase::StartRun {
                model,
                cond,
                params,
                staged,
            } => {
                let run_req = MossRunRequest {
                    sigmas: Some(&params.sigmas),
                    sampler: self.plan.sampler,
                    precision: self.plan.route,
                    seed: params.seed,
                    width: params.width,
                    height: params.height,
                    guidance: MOSS_CFG,
                    noise: None,
                    dump: None,
                    loras: if staged { &[] } else { &params.loras },
                };
                let started = if staged {
                    match params.prepared_loras {
                        Some(loras) => MossModel::start_owned_single_run_with_loras(
                            model.clone(),
                            &run_req,
                            &cond,
                            loras,
                        ),
                        None => MossModel::start_owned_single_run(model.clone(), &run_req, &cond),
                    }
                } else {
                    MossModel::start_owned_run(model.clone(), &run_req, &cond)
                };
                let run = started.map_err(|e| {
                    Fault::new("device_unavailable", format!("MOSS run start failed: {e}"))
                })?;
                self.phase = MossRunPhase::Denoising {
                    run,
                    _staged_model: staged.then_some(model),
                };
                Ok(None)
            }
            MossRunPhase::Denoising {
                mut run,
                _staged_model,
            } => {
                let allow_exact_replay =
                    moss_allows_exact_replay(self.staged_slot.is_some(), self.plan.route);
                let progress = run
                    .advance_with_exact_replay(DEFAULT_MOSS_MAX_BLOCKS, allow_exact_replay)
                    .map_err(|e| Fault::new("device_unavailable", format!("MOSS step failed: {e}")))?;
                self.step = progress.current_step as u32;
                if !progress.done {
                    self.phase = MossRunPhase::Denoising { run, _staged_model };
                    return Ok(None);
                }
                let (w, h, rgb_f32) = run.take_rgb_f32().map_err(|e| {
                    Fault::new("device_unavailable", format!("MOSS frame readout failed: {e}"))
                })?;
                drop(run);
                drop(_staged_model);
                let stage_out = if self.handoff_only && self.pipeline.is_empty() {
                    ImageStageOutput::Handoff(HandoffFrame {
                        width: w,
                        height: h,
                        channels: 3,
                        data: HandoffPixels::RgbF32(rgb_f32),
                    })
                } else {
                    let frame = ImageFrame::from_f32_rgb(w, h, &rgb_f32).map_err(|e| {
                        Fault::new("invalid_asset", format!("Frame upload failed: {e}"))
                    })?;
                    let frame = self.pipeline.run(frame, &mut || {}).map_err(|e| {
                        Fault::new("device_unavailable", format!("Post-processor failed: {e}"))
                    })?;
                    if self.handoff_only {
                        ImageStageOutput::Handoff(image_frame_to_handoff(frame)?)
                    } else {
                        let bytes = frame.encode(EncodeFormat::Png, 1.0).map_err(|e| {
                            Fault::new("invalid_asset", format!("PNG encode failed: {e}"))
                        })?;
                        ImageStageOutput::Asset(Asset {
                            media_type: "image/png",
                            bytes,
                        })
                    }
                };
                self.phase = MossRunPhase::Done;
                if let Some(slot) = self.staged_slot.take() {
                    let _ = vesperforge::governor::WiredLimitArbiter::global().retire_slot(slot);
                }
                Ok(Some(stage_out))
            }
            MossRunPhase::Done | MossRunPhase::Cancelled => Err(Fault::internal()),
        }
    }
}

impl Drop for MossImageRun {
    fn drop(&mut self) {
        self.cancel();
    }
}

fn moss_allows_exact_replay(staged: bool, precision: DenoisePrecision) -> bool {
    !staged || precision == DenoisePrecision::Exact
}

impl ImageRun for MossImageRun {
    fn step_progress(&self) -> Option<(u32, u32)> {
        match &self.phase {
            MossRunPhase::OpenResidentModel { .. }
            | MossRunPhase::EncodeText { .. }
            | MossRunPhase::OpenStagedModel { .. }
            | MossRunPhase::StartRun { .. } => Some((0, self.plan.steps as u32)),
            MossRunPhase::Denoising { .. } | MossRunPhase::Done | MossRunPhase::Cancelled => {
                Some((self.step, self.plan.steps as u32))
            }
        }
    }

    fn stage(&self) -> ImageStage {
        match &self.phase {
            MossRunPhase::OpenResidentModel { .. } | MossRunPhase::OpenStagedModel { .. } => {
                ImageStage::LoadingModel
            }
            MossRunPhase::EncodeText { .. } => ImageStage::EncodingPrompt,
            MossRunPhase::StartRun { staged, .. } => {
                if *staged {
                    ImageStage::LoadingModel
                } else {
                    ImageStage::EncodingPrompt
                }
            }
            MossRunPhase::Denoising { .. } | MossRunPhase::Done | MossRunPhase::Cancelled => {
                if self.step == self.plan.steps as u32 {
                    ImageStage::DecodingVae
                } else {
                    ImageStage::Denoising
                }
            }
        }
    }

    fn waiting_io(&self) -> bool {
        !self.cancelled && self.waiting_io
    }

    fn set_wake(&mut self, wake: Arc<dyn Fn() + Send + Sync>) {
        *self.wake.lock().unwrap() = Some(wake);
    }

    fn advance(&mut self) -> Result<Option<Asset>> {
        match self.advance_stage()? {
            Some(ImageStageOutput::Asset(asset)) => Ok(Some(asset)),
            Some(ImageStageOutput::Handoff(_)) => Err(Fault::internal()),
            None => Ok(None),
        }
    }

    fn advance_stage(&mut self) -> Result<Option<ImageStageOutput>> {
        if self.cancelled {
            return Err(Fault::new("request_cancelled", "The image job was cancelled"));
        }
        match self.advance_stage_inner() {
            Ok(out) => Ok(out),
            Err(err) => {
                self.cancel();
                Err(err)
            }
        }
    }

    fn cancel(&mut self) {
        self.cancelled = true;
        self.waiting_io = false;
        let old_phase = std::mem::replace(&mut self.phase, MossRunPhase::Cancelled);
        drop(old_phase);
        if let Some(slot) = self.staged_slot.take() {
            let _ = vesperforge::governor::WiredLimitArbiter::global().retire_slot(slot);
        }
    }
}

#[cfg(target_os = "macos")]
pub fn host_total_bytes() -> std::io::Result<u64> {
    let mut bytes = 0_u64;
    let mut size = std::mem::size_of_val(&bytes);
    let status = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&mut bytes as *mut u64).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if status == 0 && size == std::mem::size_of_val(&bytes) {
        Ok(bytes)
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(test)]
static GLOBAL_ARBITER_TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[cfg(test)]
pub(crate) fn global_arbiter_test_lock() -> tokio::sync::MutexGuard<'static, ()> {
    GLOBAL_ARBITER_TEST_LOCK.blocking_lock()
}

#[cfg(test)]
pub(crate) async fn global_arbiter_test_lock_async() -> tokio::sync::MutexGuard<'static, ()> {
    GLOBAL_ARBITER_TEST_LOCK.lock().await
}

#[cfg(test)]
#[path = "../../../tests/support/inkling2.rs"]
mod inkling2_fixture;

#[cfg(test)]
#[test]
fn native_inkling2_preflight_resolves_window_vocabulary_and_memory() {
    let _arbiter_guard = crate::native::global_arbiter_test_lock();
    let fixture = inkling2_fixture::session_fixture();
    let config = || TextModelConfig {
        id: "inkling2-test".into(),
        checkpoint: fixture.0.clone(),
        lane_base_bytes: Some(1),
        lane_bytes_per_token: Some(1),
        lane_reserve_tokens: 16,
        precision: PrecisionMode::Exact,
        convert_target: None,
        quant_cache_dir: None, draft_model: None, draft_quant: None,
    };
    let gib = 1u64 << 30;
    let limits = || Some([64 * gib, 56 * gib, 1, 0]);
    let native = NativeText::load_with_host(config(), None, None, 4, None, limits).unwrap();
    assert_eq!(native.models()[0].max_position_embeddings, 1048576);
    assert_eq!(native.vocab_size, 200058);
    assert_eq!(native.dialect.as_ref().unwrap().kind, DialectKind::Inkling2);
    assert_eq!(native.startup_preflight_memory().wired, native.resident_memory().wired);
    assert!(native.startup_preflight_memory().peak > native.resident_memory().peak);
    assert!(native.minimum_resident_memory().wired > 17 * gib);
    assert!(native.lane_base_bytes > (162 << 20));
    let draft = load_policy::inkling2_mtp_enabled();
    assert_eq!(native.inkling2_mtp, Some(draft));
    assert_eq!(native.lane_bytes_per_token, 8 * 4096);
    assert_eq!(native.policy_cap_bytes, None);
    assert_eq!(native.draft_head_cap_bytes(None), None);
    assert_eq!(native.draft_head_cap_bytes(Some(32 * gib)), Some(32 * gib));
    let capped = NativeText::load_with_host(config(), Some(30 * gib), None, 4, None, limits).unwrap();
    assert_eq!(capped.policy_cap_bytes, Some(30 * gib));
    assert_eq!(capped.draft_head_cap_bytes(None), Some(30 * gib));
    assert_eq!(capped.draft_head_cap_bytes(Some(48 * gib)), Some(30 * gib));
    assert_eq!(capped.draft_head_cap_bytes(Some(24 * gib)), Some(24 * gib));
    let head_bytes = load_policy::flash_mtp_draft_head_bytes(248_320, 2048, 3);
    assert!(!load_policy::flash_mtp_draft_head_admitted(
        29 * gib, head_bytes, 1, limits(), Some((29 * gib, 48 * gib)),
        capped.draft_head_cap_bytes(Some(48 * gib)), false,
    ));
    assert!(!load_policy::flash_mtp_draft_head_admitted(
        29 * gib, head_bytes, 4, limits(), Some((29 * gib, 48 * gib)), None, false,
    ));
    assert!(!load_policy::flash_mtp_draft_head_admitted(
        29 * gib, head_bytes, 1, limits(), Some((29 * gib, 48 * gib)), None, true,
    ));
    assert!(NativeText::load_with_host(config(), Some(16 * gib), None, 1, None, limits).is_err());
}

#[cfg(test)]
#[test]
fn native_inkling2_reasoning_controls_prompt_effort() {
    let fixture = inkling2_fixture::session_fixture();
    let chat = Chat::load(&fixture.0).unwrap();
    let kind = DialectKind::Inkling2;
    let ids = ControlIds::resolve(kind, |token| chat.tokenizer.token_to_id(token), chat.eos_ids()).unwrap();
    let dialect = Dialect::new(kind, ids).unwrap();
    let grammar = Grammar::compile_with_reasoning(
        &GrammarSpec::Json { schema: None, strict: true },
        Some(&dialect),
        Arc::new(Vocabulary::new(Vec::new())),
        chat.eos_ids(),
        JsonReasoning::DialectPrefix,
    ).unwrap();
    let mut state = grammar.start();
    let extra = dialect.ids.inkling2.as_ref().unwrap();
    let assistant = dialect.ids.role_assistant.unwrap();
    for id in [assistant, dialect.ids.think_open] {
        state = grammar.step_special(&state, id).unwrap();
    }
    assert!(grammar.step_byte(&state, b'x').is_some());
    for id in [dialect.ids.think_close, assistant, extra.text] {
        state = grammar.step_special(&state, id).unwrap();
    }
    assert!(matches!(state, vesperforge::grammar::GrammarState::Json { .. }));
    assert!(grammar.step_byte(&state, b'[').is_none());
    for byte in b"{}" {
        state = grammar.step_byte(&state, *byte).unwrap();
    }
    state = grammar.step_special(&state, dialect.ids.think_close).unwrap();
    assert!(grammar.step_special(&state, extra.eos).is_some());

    let codec = ChatCodec(&chat);
    let items = [HistoryItem::User("test".into())];
    for (reasoning, expected) in [
        (Value::Null, "0.9"),
        (json!(false), "0"),
        (json!({"effort": "off"}), "0"),
        (json!(true), "0.9"),
        (json!({"effort": "high"}), "0.9"),
    ] {
        let prompt = render_dialect_prompt(&dialect, &items, vec![], &reasoning, true, &codec).unwrap();
        let text = codec.decode(&prompt.ids);
        assert!(text.contains(&format!("Thinking effort level: {expected}<|end_message|>")), "{reasoning}: {text}");
    }
}

#[cfg(test)]
#[test]
fn native_requested_stop_token_ends_before_parsing_or_visible_output() {
    let fixture = inkling2_fixture::session_fixture();
    let chat = Arc::new(Chat::load(&fixture.0).unwrap());
    let decoder = Decoder::new(chat.clone(), |chat| {
        let mut stream = chat.tokenizer.decode_stream(true);
        Box::new(move |id| stream.step(id))
    });
    let stop = 77;
    let mut run = NativeRun {
        revision: 0,
        chat: chat.clone(),
        vocab: None,
        _probe_guard: None,
        decoder,
        parser: None,
        think_parser: None,
        reasoning_prefix_tokens: 0,
        inkling_controls: None,
        constraint: None,
        stop_rules: StopRules {
            eos: chat.eos_ids().to_vec(),
            stop_token_ids: vec![stop],
            ..Default::default()
        },
        id: "fixture".into(),
        input_tokens: 1,
        cached_tokens: 0,
        tip: None,
        limit: 8,
        tokens: Vec::new(),
        text: String::new(),
    };
    let TextStep::Finished { events, terminal } = run.accept(stop).unwrap() else {
        panic!("request stop token must end the lane");
    };
    assert!(events.is_empty());
    assert!(matches!(terminal, SemanticEvent::Completed {
        stop_reason: StopReason::StopSequence, output_tokens: 0, ref replay_segments, ..
    } if replay_segments.is_empty()));
}

#[cfg(test)]
#[tokio::test]
async fn incomplete_tools_fail_at_eos_and_finish_at_token_or_memory_limits() {
    let fixture = inkling2_fixture::session_fixture();
    let chat = Arc::new(Chat::load(&fixture.0).unwrap());
    let eos = chat.eos_ids()[0];
    for kind in [DialectKind::Inkling2, DialectKind::Qwen4] {
        let ids = ControlIds::resolve(kind, |token| {
            match token {
                "<think>" => Some(300_000),
                "</think>" => Some(300_001),
                "<tool_call>" => Some(300_002),
                "</tool_call>" => Some(300_003),
                "<|im_start|>" => Some(300_004),
                "<|im_end|>" => Some(300_005),
                _ => chat.tokenizer.token_to_id(token),
            }
        }, &[eos]).unwrap();
        let tool = ToolDef::from_value(&json!({"name":"lookup", "strict":false})).unwrap();
        let parser = || {
            let mut parser = StreamParser::new(ParserConfig {
                dialect: Dialect::new(kind, ids.clone()).unwrap(),
                tools: vec![tool.clone()],
                starts_in_reasoning: false,
                reasoning_prefix: vec![],
                parallel_tool_calls: true,
                tools_enabled: true,
                call_id_prefix: "call".into(),
            });
            if kind == DialectKind::Inkling2 {
                parser.push(ids.role_assistant.unwrap(), b"");
                parser.push(300_010, b"lookup");
                parser.push(ids.tool_open, b"");
                parser.push(300_011, br#"{"name":"lookup","args":{"query":"unfinished"#);
            } else {
                parser.push(ids.tool_open, b"");
                parser.push(300_010, b"<function=lookup><parameter=query>unfinished");
            }
            parser
        };
        let outcome = parser().finish(Some(eos), StopReason::EndTurn);
        assert!(!outcome.errors.is_empty(), "{kind:?}");
        assert!(outcome.tool_calls.is_empty(), "{kind:?}");
        assert!(outcome.replay.iter().all(|segment| !matches!(segment.kind, ReplaySegKind::ToolCall { .. })), "{kind:?}");

        let decoder = Decoder::new(chat.clone(), |chat| {
            let mut stream = chat.tokenizer.decode_stream(true);
            Box::new(move |id| stream.step(id))
        });
        let mut run = NativeRun {
            revision: 0,
            chat: chat.clone(),
            vocab: None,
            _probe_guard: None,
            decoder,
            parser: Some(parser()),
            think_parser: None,
            reasoning_prefix_tokens: 0,
            inkling_controls: None,
            constraint: None,
            stop_rules: StopRules::from_spec(&Default::default(), &[eos]),
            id: "test".into(),
            input_tokens: 1,
            cached_tokens: 0,
            tip: None,
            limit: 100,
            tokens: vec![300_010],
            text: String::new(),
        };
        let TextStep::Finished { events, terminal } = run.accept(eos).unwrap() else {
            panic!("EOS must end the response");
        };
        let frames = crate::text_api::stream_test_response(events, terminal).await;
        assert!(frames.iter().any(|frame| frame["type"] == "response.output_item.added"
            && frame["item"]["type"] == "function_call"), "{kind:?}");
        if kind == DialectKind::Inkling2 {
            assert!(frames.iter().any(|frame| frame["type"] == "response.function_call_arguments.delta"));
        }
        assert!(frames.iter().all(|frame| !matches!(frame["type"].as_str(),
            Some("response.function_call_arguments.done" | "response.output_item.done" | "response.completed"))),
            "{kind:?}: {frames:?}");
        let last = frames.last().unwrap();
        assert_eq!(last["type"], "response.failed");
        assert_eq!(last["response"]["error"]["code"], "output_parse_error");
        assert_eq!(last["response"]["output"], json!([]));

        for reason in [StopReason::MaxOutputTokens, StopReason::MemoryPressure] {
            run.parser = Some(parser());
            let visible = SemanticEvent::OutputTextDelta { item_index: 9, text: "Before the tool".into() };
            let TextStep::Finished { events, terminal } = run.finish(None, reason, vec![visible]).unwrap() else {
                panic!("A truncated call must finish the response");
            };
            let frames = crate::text_api::stream_test_response(events, terminal).await;
            let last = frames.last().unwrap();
            assert_eq!(last["type"], "response.incomplete", "{kind:?}");
            assert_eq!(last["response"]["output"].as_array().unwrap().len(), 1);
            assert_eq!(last["response"]["output"][0]["content"][0]["text"], "Before the tool");
        }
    }
}

#[cfg(test)]
#[allow(dead_code)]
#[path = "../../../tests/support/bailing.rs"]
mod bailing_fixture;

#[cfg(test)]
#[test]
fn ling_and_inkling_startup_reserve_fails_before_loading_weights() {
    let _arbiter_guard = crate::native::global_arbiter_test_lock();
    use crate::coordinator::{Coordinator, TextOptions};
    use vesperforge::governor::DualGateBudget;

    let ling = bailing_fixture::session_fixture("serve-reserve", false, false);
    let inkling = inkling2_fixture::session_fixture();
    let gib = 1_u64 << 30;
    let available = 56 * gib;
    let budget = DualGateBudget {
        metal_cap_bytes: 64 * gib,
        policy_cap_bytes: 64 * gib,
        os_reserve_bytes: 16 * gib,
        max_active_lanes: 1,
    };
    for checkpoint in [ling.root(), inkling.0.as_path()] {
        let native = NativeText::load_with_host(TextModelConfig {
            id: "test".into(),
            checkpoint: checkpoint.into(),
            lane_base_bytes: Some(1),
            lane_bytes_per_token: Some(1),
            lane_reserve_tokens: 16,
            precision: PrecisionMode::Auto,
            convert_target: None,
            quant_cache_dir: None, draft_model: None, draft_quant: None,
        }, Some(budget.policy_cap_bytes), Some(budget.metal_cap_bytes), 1,
            None,
            || Some([64 * gib, available, 1, 0]),
        ).unwrap();
        let resident = native.resident_memory();
        let preflight = native.startup_preflight_memory();
        assert!(preflight.peak > resident.peak);
        assert!(budget.check_admission(preflight.wired, preflight.peak, preflight.peak, available).is_ok());
        let configured = DualGateBudget { os_reserve_bytes: available - resident.peak + 1, ..budget };
        let error = Coordinator::with_text(
            configured, Duration::ZERO, move || available, resident, preflight,
            TextOptions { stall_limit: Duration::ZERO },
            || panic!("startup must reject before loading weights"),
        ).err().expect("the checkpoint must leave the configured OS reserve");
        assert_eq!(error.to_string(), "The model load exceeds current memory headroom");
    }
}

#[cfg(test)]
#[test]
fn native_text_load_progress_keeps_an_orphan_through_grace() {
    let _arbiter_guard = crate::native::global_arbiter_test_lock();
    use crate::admission::{Action, AdmissionConfig, AdmissionEngine, ORPHAN_GRACE_MS, QueueRequest};
    use crate::coordinator::{LoadStep, ModelLoader};
    use crate::registry::ModelRegistry;

    let fixture = bailing_fixture::session_fixture("serve-progress", false, true);
    let id = "progress-test";
    let path = fixture.root().to_path_buf();
    let limits = [5 << 30, 5 << 30, 1, 0];
    let mut model = NativeText::load_with_host(TextModelConfig {
        id: id.into(),
        checkpoint: path.clone(),
        lane_base_bytes: Some(1),
        lane_bytes_per_token: Some(1),
        lane_reserve_tokens: 16,
        precision: PrecisionMode::Exact,
        convert_target: None,
        quant_cache_dir: None, draft_model: None, draft_quant: None,
    }, None, None, 1, Some(0), || Some(limits)).unwrap();
    model.device_limits = Some(limits);
    let model = Arc::new(model);
    let mem = model.startup_preflight_memory();
    let mut spec = single_model_spec(
        id.into(), ModelKind::Text, path, ResidencyMode::Auto,
        PrecisionMode::Exact, mem.wired, mem.peak, 1,
    );
    model.apply_preflight(&mut spec);
    let backend = NativeMultiText::new(BTreeMap::from([(id.into(), model)]), None, Some(0), 1);
    let registry = ModelRegistry::new(vec![spec.clone()]).unwrap();
    let available = 8 << 30;
    let mut engine = AdmissionEngine::new(AdmissionConfig {
        budget: DualGateBudget {
            metal_cap_bytes: available,
            policy_cap_bytes: available,
            os_reserve_bytes: 0,
            max_active_lanes: 1,
        },
        max_queued: 8,
        max_queue_bytes: 1024,
        max_stall_ms: 60_000,
        native_working_set_bytes: None,
    }, registry).unwrap();
    let (ticket, actions) = engine.enqueue(QueueRequest {
        model_id: id.into(),
        lane_memory: Memory { wired: 1, peak: 1 },
        payload_bytes: 1,
        enqueued_at_ms: 0,
    }, 0, available).unwrap();
    let (generation, op_id) = actions.iter().find_map(|action| match action {
        Action::StartLoad { generation, op_id, .. } => Some((*generation, *op_id)),
        _ => None,
    }).unwrap();

    let mut loader = backend.start_load(&spec).unwrap();
    let mut previous = 0;
    loop {
        let LoadStep::Progress(pct) = loader.advance().unwrap() else {
            panic!("native load completed without reporting more than half of its weight budget");
        };
        assert!((previous..100).contains(&pct));
        assert!(engine.on_load_progress(id, generation, op_id, pct));
        if pct > 50 {
            break;
        }
        previous = pct;
    }
    assert!(engine.cancel_ticket(ticket, 1, available).is_empty());
    assert!(engine.tick(ORPHAN_GRACE_MS, available, 0).is_empty());
    assert!(engine.tick(1 + ORPHAN_GRACE_MS, available, 0).iter().any(
        |action| matches!(action, Action::AbortLoad { model_id, .. } if model_id == id),
    ));
    drop(loader);
    assert!(backend.get(id).unwrap().loaded.read().unwrap().1.is_none());
    let model = backend.get(id).unwrap();
    let progress = AtomicU64::new(0);
    let mut load = std::pin::pin!(model.start_device_steps(None, Some(0), 1, &progress, true));
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        // Clear earlier steps so completing the final step must publish the full budget.
        progress.store(0, Ordering::Relaxed);
        if let std::task::Poll::Ready(device) = load.as_mut().poll(&mut context) {
            let _device = device.unwrap();
            assert_eq!(progress.load(Ordering::Relaxed), model.checkpoint_bytes);
            break;
        }
    }
}

#[cfg(test)]
#[test]
fn native_bailing_stream_stops_at_the_literal_marker() {
    let _arbiter_guard = crate::native::global_arbiter_test_lock();
    let fixture = bailing_fixture::session_fixture("serve-stop", false, true);
    let limits = [5 << 30, 5 << 30, 1, 0];
    let mut native = NativeText::load_with_host(TextModelConfig {
        id: "bailing-test".into(),
        checkpoint: fixture.root().into(),
        lane_base_bytes: Some(1),
        lane_bytes_per_token: Some(1),
        lane_reserve_tokens: 16,
        precision: PrecisionMode::Exact,
        convert_target: None,
        quant_cache_dir: None, draft_model: None, draft_quant: None,
    }, None, None, 1, Some(0), || Some(limits)).unwrap();
    native.device_limits = Some(limits);
    assert_eq!(native.dialect.as_ref().unwrap().kind, DialectKind::Bailing);
    assert!(native.minimum_resident_memory().wired > 0);
    assert_eq!(native.startup_preflight_memory().wired, native.resident_memory().wired);
    let mut device = native.start_device(None, Some(0), 1).unwrap();
    let mut prepared = native.prepare(TextRequest {
        scope: ContextScope::Durable,
        context_store: Arc::new(NoContextStore),
        id: "bailing-test".into(),
        model: native.models().remove(0),
        input: json!("prompt"),
        instructions: None,
        reasoning: json!(false),
        history: Vec::new(),
        tools: Vec::new(),
        tool_choice: json!("none"),
        parallel_tool_calls: true,
        sampling: vesperforge::protocol::SamplingSpec {
            max_output_tokens: Some(5),
            ..Default::default()
        },
        precision: None,
        generate: true,
    }).unwrap();
    let opened = device.open(0, prepared.lane.open).unwrap();
    let seed = device.prefill(0, &prepared.lane.readout).unwrap().unwrap();
    assert_eq!(seed, 2, "synthetic checkpoint must choose the marker token");
    let TextStep::Finished { events, terminal } = prepared.run.start(opened, seed).unwrap() else {
        panic!("the literal stop must close the stream at the seed");
    };
    let visible: String = events.iter().filter_map(|event| match event {
        SemanticEvent::OutputTextDelta { text, .. } => Some(text.as_str()),
        _ => None,
    }).collect();
    assert_eq!(visible, "visible");
    assert!(matches!(terminal, SemanticEvent::Completed {
        output_tokens: 1, stop_reason: StopReason::StopSequence, ..
    }));
}

#[cfg(test)]
mod gguf_tests {
    use super::*;

    #[test]
    fn serve_initializes_gguf_metadata_and_embedded_transcript() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        fn string(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend((value.len() as u64).to_le_bytes());
            bytes.extend(value.as_bytes());
        }

        let numbers = [
            ("qwen35.embedding_length", 5120u32),
            ("qwen35.block_count", 64),
            ("qwen35.context_length", 2_097_152),
            ("qwen35.attention.head_count", 24),
            ("qwen35.attention.head_count_kv", 4),
            ("qwen35.rope.dimension_count", 64),
            ("qwen35.ssm.group_count", 16),
            ("qwen35.ssm.state_size", 128),
            ("qwen35.ssm.inner_size", 6144),
            ("qwen35.ssm.time_step_rank", 48),
            ("qwen35.ssm.conv_kernel", 4),
            ("tokenizer.ggml.eos_token_id", 1),
        ];
        let strings = [
            ("general.architecture", "qwen35"),
            ("tokenizer.ggml.model", "gpt2"),
            ("tokenizer.chat_template", "{{ messages[0].content }}{{ eos_token }}"),
        ];
        let floats = [
            ("qwen35.attention.layer_norm_rms_epsilon", 1e-6f32),
            ("qwen35.rope.freq_base", 1e7),
        ];
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(((numbers.len() + strings.len() + floats.len() + 3) as u64).to_le_bytes());
        for (key, value) in numbers {
            string(&mut bytes, key);
            bytes.extend(4u32.to_le_bytes());
            bytes.extend(value.to_le_bytes());
        }
        for (key, value) in strings {
            string(&mut bytes, key);
            bytes.extend(8u32.to_le_bytes());
            string(&mut bytes, value);
        }
        for (key, value) in floats {
            string(&mut bytes, key);
            bytes.extend(6u32.to_le_bytes());
            bytes.extend(value.to_le_bytes());
        }
        let vocabulary = [
            "a", "<eos>", "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<|im_start|>", "<|im_end|>",
        ];
        for (key, values) in [
            ("tokenizer.ggml.tokens", vocabulary.as_slice()),
            ("tokenizer.ggml.merges", [].as_slice()),
        ] {
            string(&mut bytes, key);
            bytes.extend(9u32.to_le_bytes());
            bytes.extend(8u32.to_le_bytes());
            bytes.extend((values.len() as u64).to_le_bytes());
            for value in values {
                string(&mut bytes, value);
            }
        }
        string(&mut bytes, "tokenizer.ggml.token_type");
        bytes.extend(9u32.to_le_bytes());
        bytes.extend(4u32.to_le_bytes());
        bytes.extend((vocabulary.len() as u64).to_le_bytes());
        bytes.extend(1u32.to_le_bytes());
        for _ in vocabulary.iter().skip(1) {
            bytes.extend(3u32.to_le_bytes());
        }
        string(&mut bytes, "token_embd.weight");
        bytes.extend(2u32.to_le_bytes());
        bytes.extend(256u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(12u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        let header_end = bytes.len();
        bytes.resize(header_end.next_multiple_of(32) + 144, 0);
        let dir = tempfile::tempdir().unwrap();
        let checkpoint = dir.path().join("test.gguf");
        std::fs::write(&checkpoint, &bytes).unwrap();
        let model = NativeText::load(TextModelConfig {
            id: "test".to_owned(),
            checkpoint,
            lane_base_bytes: Some(1),
            lane_bytes_per_token: Some(1),
            lane_reserve_tokens: 4096,
            precision: PrecisionMode::Auto,
            convert_target: None,
            quant_cache_dir: Some(dir.path().to_path_buf()), draft_model: None, draft_quant: None,
        }).unwrap();
        assert_eq!(model.models()[0].max_position_embeddings, 2_097_152);
        assert_eq!(model.resident_memory().wired, 160);
        assert_eq!(model.minimum_resident_memory().wired, 160);
        assert!(model.dialect.is_some());
        assert_eq!(model.streamable_table_bytes(), 0);

        bytes.truncate(header_end);
        bytes[8..16].copy_from_slice(&2u64.to_le_bytes());
        string(&mut bytes, "output.weight");
        bytes.extend(2u32.to_le_bytes());
        bytes.extend(256u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(30u32.to_le_bytes());
        bytes.extend(160u64.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(32) + 160 + 512, 0);
        let untied = dir.path().join("untied.gguf");
        std::fs::write(&untied, bytes).unwrap();

        let gib = 1u64 << 30;
        for (host, wired, cache) in [(16 * gib, 12 * gib, 32 << 20), (32 * gib, 24 * gib, 64 << 20)] {
            assert_eq!(vesperforge::text::streamable_table_budget(&untied, host, wired, 672), (160, cache));
            assert_eq!(vesperforge::text::streamable_table_budget(&model.checkpoint, host, wired, 160), (0, 0));
        }
        let untied = NativeText::load_with_host(TextModelConfig {
            id: "untied".to_owned(),
            checkpoint: untied,
            lane_base_bytes: Some(1),
            lane_bytes_per_token: Some(1),
            lane_reserve_tokens: 4096,
            precision: PrecisionMode::Auto,
            convert_target: None,
            quant_cache_dir: None, draft_model: None, draft_quant: None,
        }, Some(512), Some(512), 1, None, || None).unwrap();
        assert!(untied.startup_streamed_tables);
        assert_eq!(untied.streamable_table_bytes(), 160);
        let startup = untied.startup_preflight_memory();
        assert_eq!(startup.wired, 512);
        let host = vesperforge::text::host_memory_bytes().unwrap_or(0);
        let expected_cache = if (1..=16 * gib).contains(&host) { 32 << 20 } else { 64 << 20 };
        assert_eq!(untied.host_cache_bytes, expected_cache);
        assert_eq!(startup.peak, 512 + expected_cache);
        assert_eq!(untied.minimum_resident_memory(), startup);
        let messages = [json!({"role": "user", "content": "a"})];
        assert_eq!(model.chat.transcript(&messages, false).unwrap(), [0, 1]);

        let decoder = Decoder::new(model.chat.clone(), |chat| {
            let mut stream = chat.tokenizer.decode_stream(true);
            Box::new(move |id| stream.step(id))
        });
        let mut run = NativeRun {
            revision: 0,
            chat: model.chat.clone(),
            vocab: None,
            _probe_guard: None,
            decoder,
            parser: None,
            think_parser: None,
            reasoning_prefix_tokens: 0,
            inkling_controls: None,
            constraint: None,
            stop_rules: StopRules::default(),
            id: "resp_mem".to_owned(),
            input_tokens: 2,
            cached_tokens: 0,
            tip: None,
            limit: 8,
            tokens: Vec::new(),
            text: String::new(),
        };
        let Err(err) = run.finish_on_memory_pressure(Fault::new("memory_pressure", "cap")) else {
            panic!("zero-token memory pressure must fail");
        };
        assert_eq!(err.code, "memory_pressure");

        let opened = Opened { cached_tokens: 0, tip: None, ragged: false };
        assert!(matches!(run.start(opened, 1).unwrap(), TextStep::Decode(_)));
        let step = run
            .finish_on_memory_pressure(Fault::new("memory_pressure", "cap"))
            .unwrap();
        match step {
            TextStep::Finished { terminal, .. } => match terminal {
                SemanticEvent::Completed { output_tokens, stop_reason, .. } => {
                    assert_eq!(output_tokens, 1);
                    assert_eq!(stop_reason, StopReason::MemoryPressure);
                }
                other => panic!("expected Completed, got {other:?}"),
            },
            TextStep::Decode(_) => panic!("expected Finished"),
        }
    }

    #[test]
    fn gguf_dual_table_admission_sums_ple_and_embedding_caches() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("dual.gguf");
        fn string(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend((value.len() as u64).to_le_bytes());
            bytes.extend(value.as_bytes());
        }

        let numbers = [
            ("qwen4exp.block_count", 1u32), ("qwen4exp.embedding_length", 2048),
            ("qwen4exp.context_length", 4096), ("qwen4exp.attention.head_count", 16),
            ("qwen4exp.attention.head_count_kv", 2), ("qwen4exp.attention.key_length", 256),
            ("qwen4exp.rope.dimension_count", 64), ("qwen4exp.ssm.time_step_rank", 16),
            ("qwen4exp.ssm.group_count", 4), ("qwen4exp.ssm.state_size", 128),
            ("qwen4exp.ssm.inner_size", 2048), ("qwen4exp.ssm.conv_kernel", 4),
            ("qwen4exp.hyper_connection.count", 4), ("qwen4exp.hyper_connection.low_rank", 64),
            ("qwen4exp.expert_count", 16), ("qwen4exp.expert_used_count", 2),
            ("qwen4exp.expert_feed_forward_length", 256), ("qwen4exp.ple.ngram_size", 3),
            ("qwen4exp.ple.heads_per_ngram", 8), ("qwen4exp.ple.conv_kernel", 4),
            ("qwen4exp.attention.indexer.top_k", 16), ("qwen4exp.attention.indexer.key_length", 64),
            ("qwen4exp.attention.indexer.head_count", 4), ("tokenizer.ggml.eos_token_id", 1),
        ];
        let strings = [
            ("general.architecture", "qwen4exp"), ("tokenizer.ggml.model", "gpt2"),
            ("tokenizer.chat_template", "{{ messages[0].content }}{{ eos_token }}"),
        ];
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(3u64.to_le_bytes());
        bytes.extend(((numbers.len() + strings.len() + 5) as u64).to_le_bytes());
        for (key, value) in numbers {
            string(&mut bytes, key);
            bytes.extend(4u32.to_le_bytes());
            bytes.extend(value.to_le_bytes());
        }
        for (key, value) in strings {
            string(&mut bytes, key);
            bytes.extend(8u32.to_le_bytes());
            string(&mut bytes, value);
        }
        string(&mut bytes, "qwen4exp.attention.layer_norm_rms_epsilon");
        bytes.extend(6u32.to_le_bytes());
        bytes.extend(1e-6f32.to_le_bytes());
        for (key, items) in [
            ("qwen4exp.ple.layers", &[0u32][..]),
            ("tokenizer.ggml.token_type", &[1u32, 3][..]),
        ] {
            string(&mut bytes, key);
            bytes.extend(9u32.to_le_bytes());
            bytes.extend(4u32.to_le_bytes());
            bytes.extend((items.len() as u64).to_le_bytes());
            for item in items { bytes.extend(item.to_le_bytes()); }
        }
        for (key, items) in [
            ("tokenizer.ggml.tokens", &["a", "<eos>"][..]),
            ("tokenizer.ggml.merges", &[][..]),
        ] {
            string(&mut bytes, key);
            bytes.extend(9u32.to_le_bytes());
            bytes.extend(8u32.to_le_bytes());
            bytes.extend((items.len() as u64).to_le_bytes());
            for item in items { string(&mut bytes, item); }
        }

        let embedding = 2048 * 2u64;
        let ple = 128 * 128 * 2u64;
        for (name, width, rows, offset) in [
            ("token_embd.weight", 2048u64, 1u64, 0u64),
            ("per_layer_token_embd.weight", 128, 128, embedding),
            ("output.weight", 2048, 1, embedding + ple),
        ] {
            string(&mut bytes, name);
            bytes.extend(2u32.to_le_bytes());
            bytes.extend(width.to_le_bytes());
            bytes.extend(rows.to_le_bytes());
            bytes.extend(30u32.to_le_bytes());
            bytes.extend(offset.to_le_bytes());
        }
        let total = 2 * embedding + ple;
        bytes.resize(bytes.len().next_multiple_of(32) + total as usize, 0);
        std::fs::write(&path, bytes).unwrap();
        let gib = 1u64 << 30;
        for (host, wired, cache_mib) in [(16 * gib, 12 * gib, 288), (32 * gib, 24 * gib, 320)] {
            assert_eq!(
                vesperforge::text::streamable_table_budget(&path, host, wired, total),
                (embedding + ple, cache_mib << 20),
            );
        }

        let model = NativeText::load_with_host(TextModelConfig {
            id: "dual".to_owned(),
            checkpoint: path,
            lane_base_bytes: Some(1),
            lane_bytes_per_token: Some(1),
            lane_reserve_tokens: 4096,
            precision: PrecisionMode::Auto,
            convert_target: None,
            quant_cache_dir: None, draft_model: None, draft_quant: None,
        }, Some(embedding), Some(embedding), 1, None, || None).unwrap();
        let host = vesperforge::text::host_memory_bytes().unwrap_or(0);
        let expected_cache_mib = if (1..=16 * gib).contains(&host) {
            288
        } else if host >= 96 * gib {
            1088
        } else {
            320
        };
        let expected_cache = expected_cache_mib << 20;
        assert!(model.startup_streamed_tables);
        assert_eq!(model.streamable_table_bytes(), embedding + ple);
        assert_eq!(model.host_cache_bytes, expected_cache);
        assert_eq!(model.startup_preflight_memory(), Memory { wired: embedding, peak: embedding + expected_cache });
    }

    struct CalibrationDummyDevice(Option<u64>);
    impl vesperforge::text_engine::Device for CalibrationDummyDevice {
        fn defers_prefill(&self) -> bool {
            false
        }
        fn open(
            &mut self,
            _: usize,
            _: vesperforge::text_engine::SessionOpen,
        ) -> std::result::Result<vesperforge::text_engine::Opened, vesperforge::text::TextError> {
            unreachable!()
        }
        fn close(&mut self, _: usize) {}
        fn set_context_limit(
            &mut self,
            _: usize,
            _: usize,
        ) -> std::result::Result<(), vesperforge::text::TextError> {
            Ok(())
        }
        fn facts(&self, _: usize) -> vesperforge::text_engine::Facts {
            unreachable!()
        }
        fn prefill(
            &mut self,
            _: usize,
            _: &vesperforge::text_engine::Readout,
        ) -> std::result::Result<Option<u32>, vesperforge::text::TextError> {
            unreachable!()
        }
        fn prefill_cohort(
            &mut self,
            _: &[usize],
            _: &[Readout],
        ) -> Vec<std::result::Result<vesperforge::text::CohortPrefill, vesperforge::text::TextError>> {
            unreachable!()
        }
        fn decode(
            &mut self,
            _: &[(usize, u32)],
        ) -> Vec<std::result::Result<u32, vesperforge::text::TextError>> {
            unreachable!()
        }
        fn decode_one(
            &mut self,
            _: usize,
            _: u32,
            _: &vesperforge::text_engine::Readout,
        ) -> std::result::Result<u32, vesperforge::text::TextError> {
            unreachable!()
        }
        fn mtp_draft(
            &mut self,
            _: usize,
            _: u32,
        ) -> std::result::Result<u32, vesperforge::text::TextError> {
            unreachable!()
        }
        fn mtp_verify(
            &mut self,
            _: &[(usize, u32, u32, usize)],
        ) -> Vec<std::result::Result<vesperforge::text::MtpStep, vesperforge::text::TextError>> {
            unreachable!()
        }
        fn mtp_verify_constrained(
            &mut self,
            _: usize,
            _: u32,
            _: u32,
            _: usize,
            _: &mut vesperforge::grammar::Constraint,
        ) -> std::result::Result<vesperforge::text::MtpStep, vesperforge::text::TextError> {
            unreachable!()
        }
        fn dflash2_verify_constrained(
            &mut self,
            _: usize,
            _: u32,
            _: usize,
            _: &vesperforge::text_engine::Readout,
            _: &mut vesperforge::grammar::Constraint,
        ) -> std::result::Result<vesperforge::text::DFlash2Step, vesperforge::text::TextError> {
            unreachable!()
        }
        fn copy_step(
            &mut self,
            _: usize,
            _: u32,
            _: usize,
        ) -> std::result::Result<vesperforge::text::CopyStep, vesperforge::text::TextError> {
            unreachable!()
        }
        fn capture(
            &mut self,
            _: usize,
            _: bool,
        ) -> std::result::Result<Option<[u8; 32]>, vesperforge::text::TextError> {
            Ok(None)
        }
        fn resident_weight_bytes(&self) -> Option<u64> {
            self.0
        }
        fn evict(&mut self) -> u64 {
            0
        }
        fn now(&self) -> Duration {
            Duration::ZERO
        }
    }

    pub(super) fn write_minimal_tokenizer(ckpt: &std::path::Path) {
        std::fs::write(ckpt.join("tokenizer_config.json"), "{}").unwrap();
        std::fs::write(ckpt.join("chat_template.jinja"), "{{ messages[0].content }}").unwrap();
        std::fs::write(
            ckpt.join("tokenizer.json"),
            serde_json::to_vec(&json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": null,
                "post_processor": null,
                "decoder": null,
                "model": {
                    "type": "WordLevel",
                    "vocab": { "hello": 0 },
                    "unk_token": "hello"
                }
            }))
            .unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn prepared_budget_keys_the_lane_plan_across_the_32k_bucket_edge() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        if precision::candidate_plan_override() != Ok(None) {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let ckpt = dir.path();
        std::fs::write(
            ckpt.join("config.json"),
            json!({
                "model_type": "qwen3_5",
                "max_position_embeddings": 65536,
                "vocab_size": 16,
                "eos_token_id": 0
            }).to_string(),
        ).unwrap();
        write_minimal_tokenizer(ckpt);
        // One token per word, so the prompt length follows the input.
        let path = ckpt.join("tokenizer.json");
        let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        tokenizer["pre_tokenizer"] = json!({"type": "WhitespaceSplit"});
        std::fs::write(&path, tokenizer.to_string()).unwrap();
        let mut header = json!({
            "language_model.model.embed_tokens.weight": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}
        }).to_string().into_bytes();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut shard = (header.len() as u64).to_le_bytes().to_vec();
        shard.extend(header);
        shard.extend([0; 4]);
        std::fs::write(ckpt.join("model.safetensors"), shard).unwrap();
        let native = NativeText::load(TextModelConfig {
            id: "budget-test".to_owned(),
            checkpoint: ckpt.to_path_buf(),
            lane_base_bytes: Some(1),
            lane_bytes_per_token: Some(1),
            lane_reserve_tokens: 4096,
            precision: PrecisionMode::Auto,
            convert_target: None,
            quant_cache_dir: None, draft_model: None, draft_quant: None,
        }).unwrap();
        let prepare = |words: usize, limit: u64, temperature: f32| {
            native.prepare(TextRequest {
                scope: ContextScope::Durable,
                context_store: Arc::new(NoContextStore),
                id: "budget-test".into(),
                model: native.models().remove(0),
                input: json!(vec!["hello"; words].join(" ")),
                instructions: None,
                reasoning: Value::Null,
                history: Vec::new(),
                tools: Vec::new(),
                tool_choice: json!("none"),
                parallel_tool_calls: true,
                sampling: vesperforge::protocol::SamplingSpec {
                    max_output_tokens: Some(limit),
                    temperature,
                    ..Default::default()
                },
                precision: None,
                generate: true,
            }).unwrap()
        };
        // Template tokens around the input, measured once.
        let overhead = prepare(1, 1, 0.0).lane.open.prompt.len() - 1;
        // The plan the loaded model binds for a prompt of `count` tokens and 128 output tokens.
        let plan = |count: usize, temperature: f32| {
            let prepared = prepare(count - overhead, 128, temperature);
            assert_eq!(prepared.lane.open.prompt.len(), count);
            let readout = &prepared.lane.readout;
            let greedy = readout.spec.is_greedy_unconstrained() && readout.mask.is_none();
            let lane = request_lane_plan(precision::ModelKind::Qwen27, PrecisionMode::Auto, &prepared.budget, 4, greedy);
            (prepared.budget.max_tokens, lane.unwrap())
        };
        let nax = Plan::C_VERIFY_NAX_QMV | Plan::C_VERIFY_NAX_SDPA;
        let (short_budget, short) = plan(1_024, 0.0);
        assert_eq!((short_budget, short), (1_152, nax));
        assert_eq!(plan(1_024, 0.7).1, Plan::EXACT);
        // Full budgets 32,767 to 32,770: the certified plan keeps the lane on both sides of the edge.
        for count in [32_639, 32_640, 32_641, 32_642] {
            let (max_tokens, lane) = plan(count, 0.0);
            assert_eq!(max_tokens, count as u64 + 128);
            assert_eq!(lane, nax, "count {count}");
            assert_eq!(precision::effective_decode_plans(&[short, short, short, lane]), vec![nax; 4], "count {count}");
        }
    }

    #[test]
    fn native_qwen27_budget_does_not_charge_linear_layers_per_token() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        let dir = tempfile::tempdir().unwrap();
        let checkpoint = dir.path();
        let layer_types: Vec<_> = (1..=64).map(|layer| {
            if layer % 4 == 0 { "full_attention" } else { "linear_attention" }
        }).collect();
        let model_config = json!({
            "model_type": "qwen3_5",
            "eos_token_id": 0,
            "text_config": {
                "model_type": "qwen3_5_text", "dtype": "bfloat16", "vocab_size": 16,
                "max_position_embeddings": 262144, "num_hidden_layers": 64,
                "num_key_value_heads": 4, "head_dim": 256, "layer_types": layer_types,
                "linear_num_key_heads": 16, "linear_num_value_heads": 48,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4
            }
        });
        std::fs::write(checkpoint.join("config.json"), model_config.to_string()).unwrap();
        write_minimal_tokenizer(checkpoint);
        let mut header = br#"{"language_model.model.embed_tokens.weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#.to_vec();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut weights = (header.len() as u64).to_le_bytes().to_vec();
        weights.extend(header);
        weights.extend([0; 4]);
        std::fs::write(checkpoint.join("model.safetensors"), weights).unwrap();

        let entry = crate::config::ModelEntryConfig {
            path: Some(checkpoint.to_owned()),
            kind: crate::config::ModelKindConfig::Text,
            ..Default::default()
        };
        let load = |entry: &crate::config::ModelEntryConfig| {
            NativeText::load_with_host(
                entry.to_text_model_config("qwen").unwrap(), None, None, 1, None, || None,
            )
        };
        let native = load(&entry).unwrap();
        let policy = load_policy::resolve(
            &LoadPolicyInput::serve_with_precision(entry.precision),
            &Checkpoint::probe(checkpoint),
            &EnvKnobs::from_env(),
        );
        let with_mtp = vesperforge::text::resolves_mtp(checkpoint, &model_config, policy.load, None);
        let (base, per_token) = load_policy::qwen_dense_lane_memory(&model_config, with_mtp).unwrap();
        let expected_wired_slope = if with_mtp { 69_632 } else { 65_536 };
        let expected_growth = if std::env::var_os("VESPERFORGE_KV_FUSED_GROW")
            .is_some_and(|value| value == "0")
        {
            69_632
        } else {
            4_096
        };
        let expected_base = if with_mtp { 528_941_056 } else { 374_996_992 };
        let retained_tail = if std::env::var_os("VESPERFORGE_OWN_PREFILL_TAIL").is_some_and(|value| value == "0") {
            1_009_582_080
        } else {
            0
        };
        let budget = native.lane_budget(None, 31_000);
        assert_eq!(base, expected_base + retained_tail);
        assert_eq!(per_token, expected_wired_slope);
        for tokens in [0, 15_000, 31_000] {
            let memory = budget.memory(tokens).unwrap();
            assert_eq!(memory.wired, base + tokens * expected_wired_slope);
            assert_eq!(memory.peak, base + tokens * (expected_wired_slope + expected_growth));
        }
        let config = crate::config::Config {
            models: [("qwen".into(), entry.clone())].into(),
            ..Default::default()
        };
        let registry = crate::registry::ModelRegistry::from_config(&config).unwrap();
        let mut spec = (*registry.get("qwen").unwrap()).clone();
        let conservative = load_policy::qwen_dense_lane_memory(&model_config, true).unwrap();
        assert_eq!((spec.lane_base_bytes, spec.lane_bytes_per_token), conservative);
        native.apply_preflight(&mut spec);
        assert_eq!((spec.lane_base_bytes, spec.lane_bytes_per_token), (base, per_token));

        for (settings, expected) in [
            ("lane_base_bytes = 123", Some((123, per_token))),
            ("lane_bytes_per_token = 456", Some((base, 456))),
            ("lane_base_bytes = 123\nlane_bytes_per_token = 456", Some((123, 456))),
            ("lane_base_bytes = 0", None),
            ("lane_bytes_per_token = 0", None),
        ] {
            let mut config = crate::config::Config::parse_toml(&format!("[models.qwen]\n{settings}")).unwrap();
            let mut configured = config.models.remove("qwen").unwrap();
            configured.path = entry.path.clone();
            match expected {
                Some(expected) => {
                    let budget = load(&configured).unwrap().lane_budget(None, 31_000);
                    assert_eq!((budget.base, budget.per_token), expected);
                }
                None => assert_eq!(load(&configured).err().unwrap().code, "invalid_config"),
            }
        }
    }

    #[test]
    fn native_qwen4_flash_next_and_glm53_use_geometry_lane_memory_and_ple_streaming() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        let write_checkpoint = |dir: &Path, model_config: &serde_json::Value, tensor_name: &str| {
            std::fs::write(dir.join("config.json"), model_config.to_string()).unwrap();
            write_minimal_tokenizer(dir);
            let header_json = format!(
                r#"{{"{tensor_name}":{{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}}}"#
            );
            let mut header = header_json.into_bytes();
            header.resize(header.len().next_multiple_of(8), b' ');
            let mut weights = (header.len() as u64).to_le_bytes().to_vec();
            weights.extend(header);
            weights.extend([0; 4]);
            std::fs::write(dir.join("model.safetensors"), weights).unwrap();
            if model_config["model_type"] == "glm5_next" {
                let index = json!({
                    "weight_map": { tensor_name: "model.safetensors" }
                });
                std::fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
            }
        };

        let qwen4_layers: Vec<_> = (1..=40)
            .map(|layer| if layer % 4 == 0 { "full_attention" } else { "linear_attention" })
            .collect();
        let qwen4_config = json!({
            "model_type": "qwen4_moe",
            "eos_token_id": 0,
            "text_config": {
                "model_type": "qwen4_moe_text", "dtype": "bfloat16", "vocab_size": 16,
                "max_position_embeddings": 1_048_576, "num_hidden_layers": 40,
                "num_key_value_heads": 2, "head_dim": 256, "layer_types": qwen4_layers,
                "indexer_kv_heads": 1, "indexer_head_dim": 128, "indexer_compress_ratio": 4,
                "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4
            }
        });
        let flash_layers: Vec<_> = (1..=48)
            .map(|layer| if layer % 4 == 0 { "full_attention" } else { "linear_attention" })
            .collect();
        let flash_config = json!({
            "model_type": "qwen4_exp",
            "eos_token_id": 0,
            "text_config": {
                "model_type": "qwen4_exp_text", "dtype": "bfloat16", "vocab_size": 16,
                "max_position_embeddings": 1_000_000, "num_hidden_layers": 48,
                "num_key_value_heads": 2, "head_dim": 256, "layer_types": flash_layers,
                "indexer_kv_heads": 1, "indexer_head_dim": 128, "indexer_compress_ratio": 4,
                "linear_num_key_heads": 16, "linear_num_value_heads": 48,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4
            }
        });
        let glm_layers: Vec<_> = (0..45)
            .map(|layer| if layer % 4 == 3 { "deepseek_sparse_attention" } else { "linear_attention" })
            .collect();
        let glm_config = json!({
            "model_type": "glm5_next",
            "eos_token_id": 0,
            "text_config": {
                "model_type": "glm5_next_text", "dtype": "bfloat16", "vocab_size": 16,
                "max_position_embeddings": 1_048_576, "num_hidden_layers": 45,
                "layer_types": glm_layers, "kv_lora_rank": 512,
                "index_head_dim": 128, "index_kpool": 4,
                "linear_attn_config": {
                    "num_heads": 64, "head_dim": 128, "short_conv_kernel_size": 4
                }
            }
        });

        let env_on = |name: &str| std::env::var_os(name).is_none_or(|value| value != "0");
        let qsa_linear_f32 = env_on("VESPERFORGE_FLASH_QSA_F32_BANK")
            && env_on("VESPERFORGE_FLASH_QSA_INDEX_BANK")
            && (!env_on("VESPERFORGE_QSA_FUSED_KEYS")
                || !env_on("VESPERFORGE_FLASH_QSA_SINGLETON")
                || !load_policy::qsa_fused_scorer_qualified());
        let qsa_extra = if qsa_linear_f32 { 128u64 } else { 0 };
        for (name, cfg, tensor, expected_per_token_no_mtp, expected_per_token_mtp) in [
            ("qwen4", &qwen4_config, "model.language_model.embed_tokens.weight", 21_120u64 + 10 * qsa_extra, 23_232u64 + 11 * qsa_extra),
            ("flash", &flash_config, "model.language_model.embed_tokens.weight", 25_344u64 + 12 * qsa_extra, 27_456u64 + 13 * qsa_extra),
            ("glm53", &glm_config, "model.language_model.embed_tokens.weight", 11_968u64, 13_056u64),
        ] {
            let dir = tempfile::tempdir().unwrap();
            write_checkpoint(dir.path(), cfg, tensor);
            let entry = crate::config::ModelEntryConfig {
                path: Some(dir.path().to_path_buf()),
                kind: crate::config::ModelKindConfig::Text,
                ..Default::default()
            };
            let native = NativeText::load_with_host(
                entry.to_text_model_config(name).unwrap(), None, None, 1, None, || None,
            ).unwrap();
            let policy = load_policy::resolve(
                &LoadPolicyInput::serve_with_precision(entry.precision),
                &Checkpoint::probe(dir.path()),
                &EnvKnobs::from_env(),
            );
            let with_mtp = vesperforge::text::resolves_mtp(dir.path(), cfg, policy.load, None);
            let expected = load_policy::text_lane_memory(cfg, with_mtp).unwrap();
            assert_eq!(
                expected.1,
                if with_mtp { expected_per_token_mtp } else { expected_per_token_no_mtp },
                "{name}",
            );
            assert_eq!((native.lane_base_bytes(), native.lane_bytes_per_token()), expected, "{name}");
            assert!(native.lane_bytes_per_token() < crate::config::default_lane_bytes_per_token(), "{name}");

            // Explicit overrides keep working.
            let mut override_entry = entry.clone();
            override_entry.lane_base_bytes = Some(1234);
            override_entry.lane_bytes_per_token = Some(5678);
            let overridden = NativeText::load_with_host(
                override_entry.to_text_model_config(name).unwrap(), None, None, 1, None, || None,
            ).unwrap();
            assert_eq!((overridden.lane_base_bytes(), overridden.lane_bytes_per_token()), (1234, 5678), "{name}");

            // Registry pre-load spec matches geometry (conservative with_mtp=true).
            let server_cfg = crate::config::Config {
                models: [(name.to_owned(), entry)].into(),
                ..Default::default()
            };
            let registry = crate::registry::ModelRegistry::from_config(&server_cfg).unwrap();
            let mut spec = (*registry.get(name).unwrap()).clone();
            assert_eq!(
                (spec.lane_base_bytes, spec.lane_bytes_per_token),
                load_policy::text_lane_memory(cfg, true).unwrap(),
                "{name}",
            );
            native.apply_preflight(&mut spec);
            assert_eq!((spec.lane_base_bytes, spec.lane_bytes_per_token), expected, "{name}");
        }

        // Unknown architecture preserves default 256 KiB/token fallback.
        let unknown_dir = tempfile::tempdir().unwrap();
        let unknown_cfg = json!({
            "model_type": "unknown_family",
            "eos_token_id": 0,
            "max_position_embeddings": 32768
        });
        write_checkpoint(unknown_dir.path(), &unknown_cfg, "model.embed_tokens.weight");
        let unknown_entry = crate::config::ModelEntryConfig {
            path: Some(unknown_dir.path().to_path_buf()),
            kind: crate::config::ModelKindConfig::Text,
            ..Default::default()
        };
        let unknown_native = NativeText::load_with_host(
            unknown_entry.to_text_model_config("unknown").unwrap(), None, None, 1, None, || None,
        ).unwrap();
        assert_eq!(
            (unknown_native.lane_base_bytes(), unknown_native.lane_bytes_per_token()),
            (crate::config::default_lane_base_bytes(), crate::config::default_lane_bytes_per_token()),
        );

        // Simulated 64G admission for Qwen4 1M with PLE streaming (18 GiB backbone + 12 GiB PLE):
        // fits within 48 GiB cap instead of rejecting at 256 GiB.
        let gib = 1u64 << 30;
        let (qwen4_base, qwen4_per_token) = load_policy::text_lane_memory(&qwen4_config, true).unwrap();
        let mut qwen4_spec = crate::registry::ModelSpec {
            id: "qwen4".into(),
            kind: crate::registry::ModelKind::Text,
            family: "text".into(),
            path: PathBuf::from("/tmp/qwen4"),
            max_position_embeddings: 1_048_576,
            weights_digest: String::new(),
            disk_fingerprint: None,
            precision: PrecisionMode::Auto,
            convert_target: "auto".into(),
            quant_cache_dir: None,
            residency_mode: crate::registry::ResidencyMode::Auto,
            preload: false,
            pinned: false,
            idle_ttl_ms: 0,
            switch_aging_ms: 0,
            queue_wait_timeout_ms: 1000,
            load_timeout_ms: 1000,
            min_residency_override_ms: None,
            estimate_available: true,
            full_wired_bytes: 30 * gib,
            full_peak_bytes: 30 * gib,
            min_wired_bytes: 18 * gib,
            min_peak_bytes: 18 * gib + (256 << 20),
            load_peak_wired_bytes: 30 * gib,
            load_peak_bytes: 30 * gib,
            l1_reclaimable_bytes: 12 * gib,
            lane_base_bytes: qwen4_base,
            lane_bytes_per_token: qwen4_per_token,
            lane_reserve_tokens: 4096,
            default_for: Vec::new(),
            image_profile: None,
        };
        let budget_64g = DualGateBudget {
            metal_cap_bytes: 48 * gib,
            policy_cap_bytes: 48 * gib,
            os_reserve_bytes: 0,
            max_active_lanes: 4,
        };
        let qwen4_growth = load_policy::text_lane_growth_peak_per_token(&qwen4_config);
        assert_eq!(qwen4_growth, 2_112 + qsa_extra);
        let qwen4_budget = crate::backend::LaneBudget {
            base: qwen4_base,
            per_token: qwen4_per_token,
            step_tokens: 4096,
            max_tokens: 1_048_576,
            growth_peak_per_token: qwen4_growth,
            deepseek41: None,
            qsa_paged: None,
        };
        let lane_1m = qwen4_budget.memory(1_048_576).unwrap();
        assert_eq!(lane_1m.peak - lane_1m.wired, 1_048_576 * qwen4_growth);
        // Lease renewal from 512K to 1M reserves both persistent KV and single-layer growth overlap.
        let lane_512k = qwen4_budget.memory(524_288).unwrap();
        assert_eq!(lane_1m.wired - lane_512k.wired, 524_288 * qwen4_per_token);
        assert_eq!(lane_1m.peak - lane_512k.peak, 524_288 * (qwen4_per_token + qwen4_growth));
        let reg_64g = crate::registry::ModelRegistry::new(vec![qwen4_spec.clone()]).unwrap();
        let mut engine_64g = crate::admission::AdmissionEngine::new(
            crate::admission::AdmissionConfig {
                budget: budget_64g,
                max_queued: 16,
                max_queue_bytes: 16 << 20,
                max_stall_ms: 5_000,
                native_working_set_bytes: None,
            },
            reg_64g,
        )
        .unwrap();
        assert!(engine_64g.validate_envelope("qwen4", lane_1m).is_ok());

        // 32G host (24 GiB cap) with startup PLE streaming admits Qwen4 128K.
        qwen4_spec.load_peak_wired_bytes = 18 * gib;
        qwen4_spec.load_peak_bytes = 18 * gib + (256 << 20);
        let budget_32g = DualGateBudget {
            metal_cap_bytes: 24 * gib,
            policy_cap_bytes: 24 * gib,
            os_reserve_bytes: 0,
            max_active_lanes: 4,
        };
        let lane_128k = qwen4_budget.memory(131_072).unwrap();
        let reg_32g = crate::registry::ModelRegistry::new(vec![qwen4_spec]).unwrap();
        let mut engine_32g = crate::admission::AdmissionEngine::new(
            crate::admission::AdmissionConfig {
                budget: budget_32g,
                max_queued: 16,
                max_queue_bytes: 16 << 20,
                max_stall_ms: 5_000,
                native_working_set_bytes: None,
            },
            reg_32g,
        )
        .unwrap();
        assert!(engine_32g.validate_envelope("qwen4", lane_128k).is_ok());

        // 64G Metal=52 GiB / policy=56 GiB with 54 GiB weights (12 GiB streamable):
        // preflight and load share the same effective_cap (52 GiB) and both stream to 42 GiB.
        let dir_cap = tempfile::tempdir().unwrap();
        write_checkpoint(dir_cap.path(), &qwen4_config, "model.language_model.embed_tokens.weight");
        let cap_entry = crate::config::ModelEntryConfig {
            path: Some(dir_cap.path().to_path_buf()),
            kind: crate::config::ModelKindConfig::Text,
            ..Default::default()
        };
        let cap_native = NativeText::load_with_host(
            cap_entry.to_text_model_config("qwen4-cap").unwrap(),
            Some(56 * gib),
            Some(52 * gib),
            1,
            None,
            || None,
        )
        .unwrap();
        let effective_cap = cap_native.draft_head_cap_bytes(None).unwrap();
        assert_eq!(effective_cap, 52 * gib);
        let preflight_resident = load_policy::startup_resident_weight_bytes(
            54 * gib,
            12 * gib,
            1,
            Some([56 * gib, 56 * gib, 1, 0]),
            effective_cap,
        );
        assert_eq!(preflight_resident, 42 * gib);
        let load_resident = load_policy::startup_resident_weight_bytes(
            54 * gib,
            12 * gib,
            1,
            Some([56 * gib, 56 * gib, 1, 0]),
            cap_native.draft_head_cap_bytes(Some(56 * gib)).unwrap(),
        );
        assert_eq!(load_resident, preflight_resident);

        // host=128G / limits=[112,126,1,0] / metal=108G / policy=120G / weights=105G / streamable=12G:
        // preflight automatic pool (104G) caps load even when wired_limit=Some(108G), so both stream to 93G.
        let limits_128g = [112 * gib, 126 * gib, 1, 0];
        let auto_pool_128g = load_policy::plan_text_wired(
            &[], limits_128g, 128 * gib, 105 * gib, 12 * gib, 1,
        )
        .unwrap()
        .selected()
        .0;
        assert_eq!(auto_pool_128g, 104 * gib);
        let mut cap_128g = NativeText::load_with_host(
            cap_entry.to_text_model_config("qwen4-cap-128g").unwrap(),
            Some(120 * gib),
            Some(108 * gib),
            1,
            None,
            || Some(limits_128g),
        )
        .unwrap();
        cap_128g.startup_wired_cap = Some(auto_pool_128g.min(108 * gib));
        let load_cap_128g = cap_128g.draft_head_cap_bytes(Some(108 * gib)).unwrap();
        assert_eq!(load_cap_128g, 104 * gib);
        assert_eq!(
            load_policy::startup_resident_weight_bytes(105 * gib, 12 * gib, 1, Some(limits_128g), load_cap_128g),
            93 * gib,
        );

        // GLM host cache budget matches load_policy::glm_cache_limit_bytes().
        let glm_stream_dir = tempfile::tempdir().unwrap();
        let mut glm_stream_cfg = glm_config.clone();
        glm_stream_cfg["quantization"] = json!({"group_size": 64, "bits": 8, "mode": "affine"});
        std::fs::write(glm_stream_dir.path().join("config.json"), glm_stream_cfg.to_string()).unwrap();
        write_minimal_tokenizer(glm_stream_dir.path());
        let rows = 154_880u64;
        let w_len = rows * 1024 * 4;
        let s_len = rows * 64 * 2;
        let b_len = rows * 64 * 2;
        let total_glm_table = w_len + s_len + b_len;
        let glm_header_json = format!(
            concat!(
                r#"{{"model.language_model.embed_tokens.weight":{{"dtype":"U32","shape":[154880,1024],"data_offsets":[0,{}]}},"#,
                r#""model.language_model.embed_tokens.scales":{{"dtype":"BF16","shape":[154880,64],"data_offsets":[{},{}]}},"#,
                r#""model.language_model.embed_tokens.biases":{{"dtype":"BF16","shape":[154880,64],"data_offsets":[{},{}]}}}}"#,
            ),
            w_len,
            w_len,
            w_len + s_len,
            w_len + s_len,
            total_glm_table,
        );
        let mut glm_header = glm_header_json.into_bytes();
        glm_header.resize(glm_header.len().next_multiple_of(8), b' ');
        let mut glm_shard = std::fs::File::create(glm_stream_dir.path().join("model.safetensors")).unwrap();
        use std::io::Write as _;
        glm_shard.write_all(&(glm_header.len() as u64).to_le_bytes()).unwrap();
        glm_shard.write_all(&glm_header).unwrap();
        glm_shard.set_len(8 + glm_header.len() as u64 + total_glm_table).unwrap();
        drop(glm_shard);
        std::fs::write(
            glm_stream_dir.path().join("model.safetensors.index.json"),
            json!({
                "weight_map": {
                    "model.language_model.embed_tokens.weight": "model.safetensors",
                    "model.language_model.embed_tokens.scales": "model.safetensors",
                    "model.language_model.embed_tokens.biases": "model.safetensors",
                }
            }).to_string(),
        ).unwrap();
        let glm_stream_entry = crate::config::ModelEntryConfig {
            path: Some(glm_stream_dir.path().to_path_buf()),
            kind: crate::config::ModelKindConfig::Text,
            ..Default::default()
        };
        let glm_stream_native = NativeText::load_with_host(
            glm_stream_entry.to_text_model_config("glm53-stream").unwrap(),
            None,
            None,
            1,
            None,
            || None,
        ).unwrap();
        assert_eq!(glm_stream_native.streamable_table_bytes(), total_glm_table);
        assert_eq!(glm_stream_native.host_cache_bytes, load_policy::glm_cache_limit_bytes() as u64);

        // Preflight streaming decision sets startup_streamed_tables when cap forces streaming.
        let glm_pressured_native = NativeText::load_with_host(
            glm_stream_entry.to_text_model_config("glm53-pressured").unwrap(),
            Some(total_glm_table / 2),
            Some(total_glm_table / 2),
            1,
            None,
            || None,
        ).unwrap();
        assert!(glm_pressured_native.startup_streamed_tables);

        // Internal L1 eviction of 12G table activating 256 MiB host cache updates wired=18G, peak=18.25G.
        let load_actions = engine_64g.request_manual_load("qwen4", 0, 48 * gib).unwrap();
        let (load_gen, load_op) = load_actions
            .iter()
            .find_map(|action| match action {
                crate::admission::Action::StartLoad { generation, op_id, .. } => {
                    Some((*generation, *op_id))
                }
                _ => None,
            })
            .expect("expected StartLoad");
        let (ok, _) = engine_64g.on_load_complete(
            "qwen4",
            load_gen,
            load_op,
            30 * gib,
            30 * gib,
            0,
            0,
            48 * gib,
        );
        assert!(ok);
        engine_64g.record_internal_l1_eviction_with_host_cache("qwen4", 12 * gib, 256 << 20);
        let stats = engine_64g.stats();
        assert_eq!(stats.reserved_model_wired, 18 * gib);
        assert_eq!(stats.reserved_model_peak, 18 * gib + (256 << 20));
    }

    #[test]
    fn native_text_preflight_counts_only_indexed_and_accepted_safetensors() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        use crate::coordinator::{Coordinator, TextOptions};
        use crate::governor::DualGateBudget;
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let ckpt = dir.path();
        std::fs::write(
            ckpt.join("config.json"),
            json!({
                "model_type": "qwen3_5",
                "max_position_embeddings": 4096,
                "vocab_size": 16,
                "eos_token_id": 0
            }).to_string(),
        ).unwrap();
        write_minimal_tokenizer(ckpt);

        let text = "language_model.model.embed_tokens.weight";
        let vision = "vision_tower.projection.weight";
        let text_bytes = 4096_u64;
        let extra_bytes = 1 << 20;
        let write_shard = |filename: &str, tensors: &[(&str, u64)]| {
            let mut offset = 0;
            let mut header = serde_json::Map::new();
            for &(name, len) in tensors {
                header.insert(name.to_owned(), json!({
                    "dtype": "BF16", "shape": [len / 2], "data_offsets": [offset, offset + len]
                }));
                offset += len;
            }
            let mut header = Value::Object(header).to_string().into_bytes();
            header.resize(header.len().next_multiple_of(8), b' ');
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header);
            bytes.resize(bytes.len() + offset as usize, 0);
            std::fs::write(ckpt.join(filename), bytes).unwrap();
        };
        let inspect = |expected: u64, cap: u64| {
            let native = NativeText::load(TextModelConfig {
                id: "safetensors-test".to_owned(),
                checkpoint: ckpt.to_path_buf(),
                lane_base_bytes: Some(1),
                lane_bytes_per_token: Some(1),
                lane_reserve_tokens: 4096,
                precision: PrecisionMode::Auto,
                convert_target: None,
                quant_cache_dir: None, draft_model: None, draft_quant: None,
            }).unwrap();
            let min = native.minimum_resident_memory();
            assert_eq!((min.wired, min.peak), (expected, expected));
            Coordinator::with_text(
                DualGateBudget {
                    metal_cap_bytes: 16 << 30,
                    policy_cap_bytes: cap,
                    os_reserve_bytes: 0,
                    max_active_lanes: 4,
                },
                Duration::from_millis(50),
                || 16 << 30,
                native.resident_memory(),
                min,
                TextOptions { stall_limit: Duration::from_secs(5) },
                move || {
                    assert!(expected <= cap, "preflight must reject before loading weights");
                    Ok(Box::new(CalibrationDummyDevice(Some(expected))))
                },
            )
        };

        // No index: only the accepted contents of model.safetensors count.
        write_shard("model.safetensors", &[(text, text_bytes)]);
        assert!(inspect(text_bytes, text_bytes).is_ok());
        write_shard("sidecar.safetensors", &[(text, extra_bytes)]);
        write_shard("model.safetensors", &[(text, text_bytes), (vision, extra_bytes)]);
        assert!(inspect(text_bytes, text_bytes).is_ok());

        // With an index: only the referenced and accepted tensors count.
        let index = ckpt.join("model.safetensors.index.json");
        write_shard("text.safetensors", &[(text, text_bytes)]);
        std::fs::write(&index, json!({"weight_map": {(text): "text.safetensors"}}).to_string()).unwrap();
        assert!(inspect(text_bytes, text_bytes).is_ok());
        write_shard("vision.safetensors", &[(vision, extra_bytes)]);
        std::fs::write(&index, json!({
            "weight_map": {(text): "text.safetensors", (vision): "vision.safetensors"}
        }).to_string()).unwrap();
        assert!(inspect(text_bytes, text_bytes).is_ok());

        let err = inspect(text_bytes, text_bytes - 1).err().expect("text exceeds the cap");
        assert!(err.to_string().contains("memory headroom"), "{err}");
    }

    #[test]
    fn hf_fp8_bf16_resident_accounting_and_post_load_calibration_enforce_policy_cap() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        use crate::coordinator::{Coordinator, TextOptions};
        use crate::governor::DualGateBudget;
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let ckpt = dir.path();
        std::fs::write(
            ckpt.join("config.json"),
            serde_json::to_vec(&json!({
                "model_type": "qwen3_5",
                "max_position_embeddings": 4096,
                "vocab_size": 16,
                "eos_token_id": 0,
                "quantization_config": {
                    "quant_method": "fp8",
                    "weight_block_size": [128, 128]
                }
            }))
            .unwrap(),
        )
        .unwrap();
        write_minimal_tokenizer(ckpt);

        let kept_bytes = vec![0u8; 16 * 64 * 2]; // BF16 embed_tokens: 2,048 B
        let fp8_elems = 512usize * 512; // 262,144 elements (262,144 B FP8 -> 524,288 B BF16)
        let fp8_bytes = vec![0u8; fp8_elems];
        let scale_bytes = vec![0u8; 4 * 4 * 4]; // F32 [4, 4]: 64 B
        let mut header = serde_json::Map::new();
        let mut off = 0usize;
        for (name, dtype, shape, data) in [
            ("model.embed_tokens.weight", "BF16", vec![16usize, 64], &kept_bytes),
            ("model.layers.0.self_attn.q_proj.weight", "F8_E4M3", vec![512, 512], &fp8_bytes),
            ("model.layers.0.self_attn.q_proj.weight_scale_inv", "F32", vec![4, 4], &scale_bytes),
        ] {
            header.insert(
                name.to_owned(),
                json!({ "dtype": dtype, "shape": shape, "data_offsets": [off, off + data.len()] }),
            );
            off += data.len();
        }
        let mut header_json = Value::Object(header).to_string().into_bytes();
        while header_json.len() % 8 != 0 {
            header_json.push(b' ');
        }
        let mut shard = (header_json.len() as u64).to_le_bytes().to_vec();
        shard.extend_from_slice(&header_json);
        shard.extend_from_slice(&kept_bytes);
        shard.extend_from_slice(&fp8_bytes);
        shard.extend_from_slice(&scale_bytes);
        let shard_path = ckpt.join("model.safetensors");
        std::fs::write(&shard_path, &shard).unwrap();
        let raw_bytes = std::fs::metadata(&shard_path).unwrap().len();

        let expected_bf16 = kept_bytes.len() as u64 + fp8_elems as u64 * 2;
        assert!(raw_bytes < expected_bf16);

        let load_with = |target: &str| {
            NativeText::load(TextModelConfig {
                id: "fp8-test".to_owned(),
                checkpoint: ckpt.to_path_buf(),
                lane_base_bytes: Some(1),
                lane_bytes_per_token: Some(1),
                lane_reserve_tokens: 4096,
                precision: PrecisionMode::Auto,
                convert_target: Some(target.to_owned()),
                quant_cache_dir: None, draft_model: None, draft_quant: None,
            })
            .unwrap()
        };

        let bf16 = load_with("bf16");
        assert_eq!(bf16.resident_memory().wired, expected_bf16);
        assert_eq!(bf16.minimum_resident_memory().wired, expected_bf16);

        let q8 = load_with("q8");
        let expected_q8 = kept_bytes.len() as u64 + fp8_elems as u64 + (fp8_elems as u64) / 16;
        assert_eq!(q8.resident_memory().wired, expected_q8);
        assert!(q8.resident_memory().wired < bf16.resident_memory().wired);

        // Policy cap strictly between compressed FP8 file size and converted BF16 resident size:
        // startup must reject before loading weights.
        let between_cap = (raw_bytes + expected_bf16) / 2;
        let budget = DualGateBudget {
            metal_cap_bytes: 16 << 30,
            policy_cap_bytes: between_cap,
            os_reserve_bytes: 0,
            max_active_lanes: 4,
        };
        let err = Coordinator::with_text(
            budget,
            Duration::from_millis(50),
            || 16 << 30,
            bf16.resident_memory(),
            bf16.minimum_resident_memory(),
            TextOptions { stall_limit: Duration::from_secs(5) },
            || panic!("coordinator must reject before loading weights"),
        )
        .err()
        .expect("BF16 resident size must exceed policy_cap");
        assert!(err.to_string().contains("memory headroom"), "{err}");

        // Post-load calibration: even if a caller passed the smaller raw size before load,
        // recording the actual converted resident bytes during startup enforces policy_cap.
        let raw_mem = Memory { wired: raw_bytes, peak: raw_bytes };
        let err = Coordinator::with_text(
            budget,
            Duration::from_millis(50),
            || 16 << 30,
            raw_mem,
            raw_mem,
            TextOptions { stall_limit: Duration::from_secs(5) },
            move || Ok(Box::new(CalibrationDummyDevice(Some(expected_bf16)))),
        )
        .err()
        .expect("post-load calibrated BF16 bytes must be rejected by policy_cap");
        assert!(err.to_string().contains("memory"), "{err}");

        // When policy_cap allows loading with 64 KiB headroom above the calibrated BF16 resident
        // size, a 128 KiB lease must be rejected even though raw_bytes + 128 KiB would fit.
        let tight_cap = expected_bf16 + (64 << 10);
        assert!(raw_bytes + (128 << 10) <= tight_cap);
        let coordinator = Coordinator::with_text(
            DualGateBudget {
                metal_cap_bytes: 16 << 30,
                policy_cap_bytes: tight_cap,
                os_reserve_bytes: 0,
                max_active_lanes: 4,
            },
            Duration::from_millis(50),
            || 16 << 30,
            raw_mem,
            raw_mem,
            TextOptions { stall_limit: Duration::from_secs(5) },
            move || Ok(Box::new(CalibrationDummyDevice(Some(expected_bf16)))),
        )
        .unwrap();
        let lease_err = coordinator
            .reserve_text(Memory { wired: 128 << 10, peak: 128 << 10 })
            .err()
            .expect("calibrated resident base must reject over-cap lease");
        assert_eq!(lease_err.code, "memory_pressure");
    }

    #[test]
    fn gptq_and_gguf_startup_admission_matches_actual_adopted_weights() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        use crate::coordinator::{Coordinator, TextOptions};
        use crate::governor::DualGateBudget;

        // Write a GPTQ SafeTensors checkpoint with a 4096x4096 4-bit group-128
        // geometry (F16 scales) plus an unaccepted vision_tower layer.
        let (n, k, group) = (4096usize, 4096usize, 128usize);
        let groups = k / group;
        let qweight = vec![0u8; (k / 8) * n * 4]; // 8.000 MiB
        let qzeros = vec![0u8; groups * (n / 8) * 4]; // 0.0625 MiB
        let scales = vec![0u8; groups * n * 2]; // 0.250 MiB
        let ordered_gidx: Vec<u8> = (0..k as i32)
            .flat_map(|i| (i / group as i32).to_le_bytes())
            .collect();
        let unordered_gidx: Vec<u8> = (0..k as i32)
            .flat_map(|i| ((groups as i32 - 1) - (i / group as i32)).to_le_bytes())
            .collect();
        let packed_bytes: u64 = 8_912_896; // 8.500 MiB
        let decoded_bf16_bytes: u64 = 33_554_432; // 32.000 MiB

        let build_gptq = |dir: &Path, gidx: Option<&[u8]>| {
            std::fs::write(
                dir.join("config.json"),
                serde_json::to_vec(&json!({
                    "model_type": "qwen3_5",
                    "max_position_embeddings": 4096,
                    "vocab_size": 16,
                    "eos_token_id": 0,
                    "quantization_config": {
                        "quant_method": "gptq",
                        "bits": 4,
                        "group_size": group,
                        "desc_act": true
                    }
                }))
                .unwrap(),
            )
            .unwrap();
            std::fs::write(dir.join("tokenizer_config.json"), "{}").unwrap();
            std::fs::write(dir.join("chat_template.jinja"), "{{ messages[0].content }}").unwrap();
            std::fs::write(
                dir.join("tokenizer.json"),
                serde_json::to_vec(&json!({
                    "version": "1.0",
                    "truncation": null,
                    "padding": null,
                    "added_tokens": [],
                    "normalizer": null,
                    "pre_tokenizer": null,
                    "post_processor": null,
                    "decoder": null,
                    "model": {
                        "type": "WordLevel",
                        "vocab": { "hello": 0 },
                        "unk_token": "hello"
                    }
                }))
                .unwrap(),
            )
            .unwrap();
            let mut entries: Vec<(&str, &str, Vec<usize>, &[u8])> = vec![
                ("model.layers.0.self_attn.q_proj.qweight", "I32", vec![k / 8, n], &qweight),
                ("model.layers.0.self_attn.q_proj.qzeros", "I32", vec![groups, n / 8], &qzeros),
                ("model.layers.0.self_attn.q_proj.scales", "F16", vec![groups, n], &scales),
                ("vision_tower.blocks.0.q_proj.qweight", "I32", vec![k / 8, n], &qweight),
                ("vision_tower.blocks.0.q_proj.qzeros", "I32", vec![groups, n / 8], &qzeros),
                ("vision_tower.blocks.0.q_proj.scales", "F16", vec![groups, n], &scales),
            ];
            if let Some(g) = gidx {
                entries.push(("model.layers.0.self_attn.q_proj.g_idx", "I32", vec![k], g));
                entries.push(("vision_tower.blocks.0.q_proj.g_idx", "I32", vec![k], g));
            }
            let mut header = serde_json::Map::new();
            let mut off = 0usize;
            for (name, dtype, shape, data) in &entries {
                header.insert(
                    (*name).to_owned(),
                    json!({ "dtype": dtype, "shape": shape, "data_offsets": [off, off + data.len()] }),
                );
                off += data.len();
            }
            let mut header_json = Value::Object(header).to_string().into_bytes();
            while header_json.len() % 8 != 0 {
                header_json.push(b' ');
            }
            let mut shard = Vec::with_capacity(8 + header_json.len() + off);
            shard.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
            shard.extend_from_slice(&header_json);
            for (_, _, _, data) in &entries {
                shard.extend_from_slice(data);
            }
            std::fs::write(dir.join("model.safetensors"), shard).unwrap();
            NativeText::load(TextModelConfig {
                id: "gptq-test".to_owned(),
                checkpoint: dir.to_path_buf(),
                lane_base_bytes: Some(1),
                lane_bytes_per_token: Some(1),
                lane_reserve_tokens: 4096,
                precision: PrecisionMode::Auto,
                convert_target: Some("bf16".to_owned()),
                quant_cache_dir: None, draft_model: None, draft_quant: None,
            })
            .unwrap()
        };

        // Case 1: ordered g_idx. Budget 16 MiB sits between true 8.500 MiB and old 40.328 MiB.
        let ordered_dir = tempfile::tempdir().unwrap();
        let ordered = build_gptq(ordered_dir.path(), Some(&ordered_gidx));
        assert_eq!(ordered.resident_memory().wired, packed_bytes);
        let coord = Coordinator::with_text(
            DualGateBudget {
                metal_cap_bytes: 16 << 30,
                policy_cap_bytes: 16 << 20,
                os_reserve_bytes: 0,
                max_active_lanes: 4,
            },
            Duration::from_millis(50),
            || 16 << 30,
            ordered.resident_memory(),
            ordered.minimum_resident_memory(),
            TextOptions { stall_limit: Duration::from_secs(5) },
            move || Ok(Box::new(CalibrationDummyDevice(Some(packed_bytes)))),
        )
        .expect("ordered GPTQ must be admitted between 8.500 MiB truth and 40.328 MiB old estimate");
        drop(coord);

        // Case 2: unordered g_idx. Budget 36 MiB sits between 32.000 MiB truth and 40.328 MiB old
        // estimate -> admitted, and calibrated to 32.000 MiB. Budget 20 MiB (< 32 MiB) -> rejected
        // on post-load calibration.
        let unordered_dir = tempfile::tempdir().unwrap();
        let unordered = build_gptq(unordered_dir.path(), Some(&unordered_gidx));
        assert_eq!(unordered.resident_memory().wired, packed_bytes);
        let coord = Coordinator::with_text(
            DualGateBudget {
                metal_cap_bytes: 16 << 30,
                policy_cap_bytes: 36 << 20,
                os_reserve_bytes: 0,
                max_active_lanes: 4,
            },
            Duration::from_millis(50),
            || 16 << 30,
            unordered.resident_memory(),
            unordered.minimum_resident_memory(),
            TextOptions { stall_limit: Duration::from_secs(5) },
            move || Ok(Box::new(CalibrationDummyDevice(Some(decoded_bf16_bytes)))),
        )
        .expect("unordered GPTQ must be admitted at 36 MiB");
        assert_eq!(
            coord
                .reserve_text(Memory { wired: 5 << 20, peak: 5 << 20 })
                .err()
                .expect("32 + 5 MiB must exceed 36 MiB cap")
                .code,
            "memory_pressure"
        );
        drop(coord);
        let err = Coordinator::with_text(
            DualGateBudget {
                metal_cap_bytes: 16 << 30,
                policy_cap_bytes: 20 << 20,
                os_reserve_bytes: 0,
                max_active_lanes: 4,
            },
            Duration::from_millis(50),
            || 16 << 30,
            unordered.resident_memory(),
            unordered.minimum_resident_memory(),
            TextOptions { stall_limit: Duration::from_secs(5) },
            move || Ok(Box::new(CalibrationDummyDevice(Some(decoded_bf16_bytes)))),
        )
        .err()
        .expect("unordered GPTQ calibrated to 32 MiB must be rejected at 20 MiB cap");
        assert!(err.to_string().contains("memory"), "{err}");

        // Uncapped single slot (target_wired_bytes = None) loads unordered GPTQ without an explicit
        // cap and updates its arbiter slot to the actual 32.000 MiB decoded resident bytes.
        // Use a mock backend so parallel --lib tests never mutate the process Metal wired limit.
        struct MockLimitBackend;
        impl vesperforge::governor::LimitBackend for MockLimitBackend {
            fn exchange_wired_limit(&self, _: u64) -> std::result::Result<u64, String> {
                Ok(0)
            }
            fn exchange_cache_limit(&self, _: u64) -> std::result::Result<u64, String> {
                Ok(0)
            }
            fn purge_tls_caches(&self) {}
            fn sync_all_streams(&self) -> std::result::Result<(), String> {
                Ok(())
            }
            fn clear_cache(&self) -> std::result::Result<(), String> {
                Ok(())
            }
            fn memory_counters(&self) -> Option<vesperforge::governor::UnloadBarrierSnapshot> {
                None
            }
        }
        let arbiter = vesperforge::governor::WiredLimitArbiter::with_backend(
            MockLimitBackend,
            None,
            None,
        );
        let slot = arbiter
            .acquire_slot(vesperforge::governor::WiredDemand {
                resident_wired_bytes: unordered.minimum_resident_memory().wired,
                target_wired_bytes: None,
                cache_limit_bytes: None,
            })
            .expect("uncapped single slot must acquire at pre-load lower bound");
        assert_eq!(arbiter.current_limits().0, Some(packed_bytes));
        arbiter
            .update_slot(
                slot,
                vesperforge::governor::WiredDemand {
                    resident_wired_bytes: decoded_bf16_bytes,
                    target_wired_bytes: None,
                    cache_limit_bytes: None,
                },
            )
            .expect("uncapped single slot must calibrate to actual decoded resident bytes");
        assert_eq!(arbiter.active_slot_count(), 1);
        assert_eq!(arbiter.current_limits().0, Some(decoded_bf16_bytes));
        assert_eq!(unordered.draft_head_cap_bytes(None), None);
        let mut capped_unordered = unordered;
        capped_unordered.policy_cap_bytes = Some(20 << 20);
        assert_eq!(capped_unordered.draft_head_cap_bytes(None), Some(20 << 20));
        assert_eq!(capped_unordered.draft_head_cap_bytes(Some(32 << 20)), Some(20 << 20));
        assert_eq!(capped_unordered.draft_head_cap_bytes(Some(12 << 20)), Some(12 << 20));

        // Case 3: no g_idx. Old estimate was 8.313 MiB; true packed output is 8.500 MiB.
        // Budget 8,800,000 B sits strictly between 8.313 MiB and 8.500 MiB -> hard-reject before load.
        let nogidx_dir = tempfile::tempdir().unwrap();
        let nogidx = build_gptq(nogidx_dir.path(), None);
        assert_eq!(nogidx.resident_memory().wired, packed_bytes);
        let err = Coordinator::with_text(
            DualGateBudget {
                metal_cap_bytes: 16 << 30,
                policy_cap_bytes: 8_800_000,
                os_reserve_bytes: 0,
                max_active_lanes: 4,
            },
            Duration::from_millis(50),
            || 16 << 30,
            nogidx.resident_memory(),
            nogidx.minimum_resident_memory(),
            TextOptions { stall_limit: Duration::from_secs(5) },
            || panic!("no-g_idx GPTQ over 8.500 MiB cap must reject before loading"),
        )
        .err()
        .expect("no-g_idx GPTQ must reject between 8.313 MiB old estimate and 8.500 MiB truth");
        assert!(err.to_string().contains("memory headroom"), "{err}");

        // Case 4: GGUF with Q6_K output.weight (6-bit/g32 = 224 B/256, NOT 272 B/256), F32
        // blk.0.attn_q.weight (repacks to BF16 = 2 B/elem, NOT 4 B/elem), and skipped IQ4_NL draft
        // layer (degrades to Plain / mtp=false). Budget sandwiched strictly between true repacked
        // bytes and old source-encoding overestimate must admit.
        let gguf_dir = tempfile::tempdir().unwrap();
        let gguf_path = gguf_dir.path().join("model.gguf");
        let mut bytes = b"GGUF".to_vec();
        let push_u32 = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
        let push_u64 = |out: &mut Vec<u8>, v: u64| out.extend_from_slice(&v.to_le_bytes());
        let push_f32 = |out: &mut Vec<u8>, v: f32| out.extend_from_slice(&v.to_le_bytes());
        let push_str = |out: &mut Vec<u8>, s: &str| {
            push_u64(out, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        };
        let mut spare = 256u32;
        let vocab: Vec<String> = (0u32..=255)
            .map(|b| {
                let code = if matches!(b, 33..=126 | 161..=172 | 174..=255) {
                    b
                } else {
                    let c = spare;
                    spare += 1;
                    c
                };
                char::from_u32(code).unwrap().to_string()
            })
            .collect();
        let q_f32_data = vec![0u8; 256 * 256 * 4]; // F32 [256, 256] -> repacks to BF16 = 131,072 B
        let out_q6k_data = vec![0u8; (256 * 256 / 256) * 210]; // Q6_K [256, 256] output -> 6-bit/g32 = 57,344 B (old 69,632 B)
        let draft_data = vec![0u8; (256 * 256 / 32) * 18]; // IQ4_NL [256, 256] = 36,864 B (skipped on mtp=false)
        let expected_gguf_repacked: u64 = 131_072 + 57_344; // 188,416 B
        let old_gguf_overestimate: u64 = 262_144 + 69_632 + 36_864; // 368,640 B
        push_u32(&mut bytes, 3);
        push_u64(&mut bytes, 3); // 3 tensors
        push_u64(&mut bytes, 19); // 19 metadata keys
        let kv_str = |out: &mut Vec<u8>, k: &str, v: &str| {
            push_str(out, k);
            push_u32(out, 8);
            push_str(out, v);
        };
        let kv_u32 = |out: &mut Vec<u8>, k: &str, v: u32| {
            push_str(out, k);
            push_u32(out, 4);
            push_u32(out, v);
        };
        let kv_f32 = |out: &mut Vec<u8>, k: &str, v: f32| {
            push_str(out, k);
            push_u32(out, 6);
            push_f32(out, v);
        };
        kv_str(&mut bytes, "general.architecture", "qwen35");
        kv_u32(&mut bytes, "qwen35.context_length", 4096);
        kv_u32(&mut bytes, "qwen35.block_count", 4);
        kv_u32(&mut bytes, "qwen35.embedding_length", 256);
        kv_u32(&mut bytes, "qwen35.attention.head_count", 4);
        kv_u32(&mut bytes, "qwen35.attention.head_count_kv", 2);
        kv_f32(&mut bytes, "qwen35.attention.layer_norm_rms_epsilon", 1e-6);
        kv_u32(&mut bytes, "qwen35.rope.dimension_count", 16);
        kv_u32(&mut bytes, "qwen35.ssm.time_step_rank", 4);
        kv_u32(&mut bytes, "qwen35.ssm.group_count", 4);
        kv_u32(&mut bytes, "qwen35.ssm.state_size", 16);
        kv_u32(&mut bytes, "qwen35.ssm.inner_size", 64);
        kv_u32(&mut bytes, "qwen35.ssm.conv_kernel", 4);
        kv_u32(&mut bytes, "tokenizer.ggml.eos_token_id", 0);
        kv_str(&mut bytes, "tokenizer.ggml.model", "gpt2");
        kv_str(&mut bytes, "tokenizer.chat_template", "{{ messages[0].content }}");
        push_str(&mut bytes, "tokenizer.ggml.tokens");
        push_u32(&mut bytes, 9);
        push_u32(&mut bytes, 8);
        push_u64(&mut bytes, vocab.len() as u64);
        for tok in &vocab {
            push_str(&mut bytes, tok);
        }
        push_str(&mut bytes, "tokenizer.ggml.merges");
        push_u32(&mut bytes, 9);
        push_u32(&mut bytes, 8);
        push_u64(&mut bytes, 0);
        push_str(&mut bytes, "tokenizer.ggml.token_type");
        push_u32(&mut bytes, 9);
        push_u32(&mut bytes, 4);
        push_u64(&mut bytes, vocab.len() as u64);
        for _ in &vocab {
            push_u32(&mut bytes, 1);
        }
        // Tensor headers: GGUF stores dims reversed (cols, rows).
        let mut t_off = 0usize;
        for (name, kind, data) in [
            ("blk.0.attn_q.weight", 0u32, q_f32_data.as_slice()), // F32
            ("output.weight", 14u32, out_q6k_data.as_slice()),    // Q6_K
            ("blk.4.ffn_gate.weight", 20u32, draft_data.as_slice()), // IQ4_NL
        ] {
            push_str(&mut bytes, name);
            push_u32(&mut bytes, 2);
            push_u64(&mut bytes, 256);
            push_u64(&mut bytes, 256);
            push_u32(&mut bytes, kind);
            push_u64(&mut bytes, t_off as u64);
            t_off += data.len().next_multiple_of(32);
        }
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        for data in [&q_f32_data, &out_q6k_data, &draft_data] {
            bytes.extend_from_slice(data);
            bytes.resize(bytes.len().next_multiple_of(32), 0);
        }
        std::fs::write(&gguf_path, bytes).unwrap();

        let cp = vesperforge::gguf::Checkpoint::open(&gguf_path).unwrap();
        assert_eq!(cp.resident_bytes(), old_gguf_overestimate);
        assert_eq!(cp.resident_bytes_for(false).unwrap(), expected_gguf_repacked);
        assert!(cp.resident_bytes_for(true).is_err());
        let raw = cp.config().unwrap();
        let entry = crate::config::ModelEntryConfig {
            path: Some(gguf_path.clone()), kind: crate::config::ModelKindConfig::Text, ..Default::default()
        };
        let config = crate::config::Config {
            models: [("gguf-repack-admission".into(), entry)].into(), ..Default::default()
        };
        let registry = crate::registry::ModelRegistry::from_config(&config).unwrap();
        let mut spec = (*registry.get("gguf-repack-admission").unwrap()).clone();
        assert_eq!(
            (spec.lane_base_bytes, spec.lane_bytes_per_token),
            load_policy::qwen_dense_lane_memory(&raw, true).unwrap(),
        );

        let loaded_gguf = NativeText::load(TextModelConfig {
            id: "gguf-repack-admission".to_owned(),
            checkpoint: gguf_path,
            lane_base_bytes: None,
            lane_bytes_per_token: None,
            lane_reserve_tokens: 4096,
            precision: PrecisionMode::Auto,
            convert_target: None,
            quant_cache_dir: None, draft_model: None, draft_quant: None,
        })
        .unwrap();
        loaded_gguf.apply_preflight(&mut spec);
        assert_eq!(
            (spec.lane_base_bytes, spec.lane_bytes_per_token),
            load_policy::qwen_dense_lane_memory(&raw, false).unwrap(),
        );
        assert_eq!(loaded_gguf.resident_memory().wired, expected_gguf_repacked);
        // Budget 220,000 B sits strictly between true repacked 188,416 B and old 368,640 B.
        let gguf_coord = Coordinator::with_text(
            DualGateBudget {
                metal_cap_bytes: 16 << 30,
                policy_cap_bytes: 220_000,
                os_reserve_bytes: 0,
                max_active_lanes: 4,
            },
            Duration::from_millis(50),
            || 16 << 30,
            loaded_gguf.resident_memory(),
            loaded_gguf.minimum_resident_memory(),
            TextOptions { stall_limit: Duration::from_secs(5) },
            move || Ok(Box::new(CalibrationDummyDevice(Some(expected_gguf_repacked)))),
        )
        .expect("Q6_K output + F32->BF16 + skipped draft GGUF must be admitted at 220,000 B");
        drop(gguf_coord);
    }
}

#[cfg(test)]
#[path = "../../../tests/support/ernie55.rs"]
mod ernie55_fixture;

#[cfg(test)]
#[test]
fn native_ernie55_selects_checkpoint_budget_and_typed_chat() {
    let _arbiter_guard = crate::native::global_arbiter_test_lock();
    let directory = ernie55_fixture::Fixture::new();
    ernie55_fixture::write_chat(directory.path());
    ernie55_fixture::write_sparse_weights(directory.path());
    let native = NativeText::load(TextModelConfig {
        id: "ernie-fixture".into(),
        checkpoint: directory.path().to_owned(),
        lane_base_bytes: Some(1),
        lane_bytes_per_token: Some(1),
        lane_reserve_tokens: 16,
        precision: PrecisionMode::Exact,
        convert_target: None,
        quant_cache_dir: None, draft_model: None, draft_quant: None,
    }).unwrap();
    assert_eq!(native.models()[0].max_position_embeddings, 1_048_576);
    assert_eq!(native.vocab_size, 201_216);
    let with_dspark = load_policy::ernie55_mtp_enabled();
    assert_eq!(native.minimum_resident_memory().wired,
        load_policy::ernie55_weight_bytes(with_dspark) - load_policy::eligible_embed_bytes(load_policy::ERNIE55_EMBED_BYTES));
    assert_eq!((native.lane_base_bytes, native.lane_bytes_per_token), load_policy::ernie55_lane_memory(with_dspark));
    let dialect = native.dialect.as_ref().unwrap();
    assert_eq!(dialect.kind, DialectKind::Ernie55);
    let prompt = render_dialect_prompt(
        dialect, &[HistoryItem::User("Test".into())], vec![], &json!({"effort":"low"}),
        true, &ChatCodec(&native.chat),
    ).unwrap();
    assert!(prompt.starts_in_reasoning);
    assert_eq!(prompt.reasoning_prefix, [vesperforge::ernie55_chat::Control::ThinkOpen as u32]);
}

#[cfg(test)]
#[test]
fn native_nemochonk_selects_checkpoint_budget_and_mistral5_chat() {
    let _arbiter_guard = crate::native::global_arbiter_test_lock();
    const GIB: u64 = 1 << 30;
    const PATTERN: &str = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    let dir = std::env::temp_dir().join(format!(
        "vf_serve_nemochonk_preflight_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let sharing = PATTERN
        .chars()
        .map(|c| if c == '*' { "full" } else { "off" })
        .collect::<Vec<_>>()
        .join(",");
    let params = json!({
        "dim": 3072,
        "n_layers": 72,
        "head_dim": 128,
        "hidden_dim": 12288,
        "n_heads": 32,
        "n_kv_heads": 2,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "tied_embeddings": false,
        "max_position_embeddings": 1048576,
        "nope": "true",
        "hybrid_layer_pattern": PATTERN,
        "layer_naming_convention": "v2",
        "ffn_type": "clamped_relu_squared",
        "squared_relu_tanh_clamp_scale": 10.0,
        "unemb_logits_in_fp32": true,
        "dsa": {
            "topk": 2048,
            "n_heads": 4,
            "head_dim": 128,
            "rope_head_dim": 64,
            "match_nope": true,
            "ssmax_scaling": true,
            "norm_eps": 1e-5,
            "sharing": sharing,
            "fp8_indexer": true,
            "fp8_kv_cache": true
        },
        "gdp": {
            "n_qk_heads": 24,
            "n_v_heads": 24,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "sigmoid",
            "decay": {"activation": "softplus", "lower_bound": null},
            "num_householder": 3
        },
        "moe": {
            "num_experts": 16,
            "num_experts_per_tok": 4,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 2.5,
            "expert_hidden_dim": 2048,
            "num_shared_experts": 1,
            "expert_latent_dim": 768,
            "expert_latent_rms_norm": true,
            "shortcut_moe_pos1": true,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "after_bias",
            "use_load_balancing_bias": true,
            "router_bias_space": "score"
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": true,
                "write_init_scale": 0.1,
                "retention": {"init": 0.9, "max_forget": 0.999}
            }
        }
    });
    std::fs::write(dir.join("params.json"), serde_json::to_vec(&params).unwrap()).unwrap();

    let special_tokens = vec![
        json!({"rank": 0, "token_str": "<unk>", "is_control": true}),
        json!({"rank": 1, "token_str": "<s>", "is_control": true}),
        json!({"rank": 2, "token_str": "</s>", "is_control": true}),
        json!({"rank": 3, "token_str": "[INST]", "is_control": true}),
        json!({"rank": 4, "token_str": "[/INST]", "is_control": true}),
        json!({"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": true}),
        json!({"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": true}),
        json!({"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": true}),
        json!({"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": true}),
        json!({"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true}),
        json!({"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true}),
        json!({"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true}),
        json!({"rank": 19, "token_str": "[TOOL_CONTENT]", "is_control": true}),
        json!({"rank": 32, "token_str": "[ARGS]", "is_control": true}),
        json!({"rank": 33, "token_str": "[CALL_ID]", "is_control": true}),
        json!({"rank": 34, "token_str": "[THINK]", "is_control": false}),
        json!({"rank": 35, "token_str": "[/THINK]", "is_control": false}),
        json!({"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": true}),
        json!({"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": true}),
    ];
    let b64_byte = |b: u8| -> String {
        const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(4);
        out.push(TABLE[(b >> 2) as usize] as char);
        out.push(TABLE[((b & 0x03) << 4) as usize] as char);
        out.push('=');
        out.push('=');
        out
    };
    let vocab: Vec<Value> = (0u8..=255)
        .map(|b| json!({"rank": b as u32, "token_bytes": b64_byte(b)}))
        .collect();
    let tekken = json!({
        "config": {"version": "v15", "default_vocab_size": 262144, "default_num_special_tokens": 1000},
        "special_tokens": special_tokens,
        "vocab": vocab
    });
    std::fs::write(dir.join("tekken.json"), serde_json::to_vec(&tekken).unwrap()).unwrap();

    // Build a sparse SafeTensors file representing an oQ3e g=128 Nano-95B footprint (~44.04 GiB total, 1.50 GiB embed).
    use vesperforge::nemochonk_loader::{
        DENSE_FFN_SUBLAYER_SUFFIXES, DSA_SUBLAYER_SUFFIXES, FoldedBlock, GDP_SUBLAYER_SUFFIXES,
        MOE_CORE_SUFFIXES, NemoChonkParams, REQUIRED_TRUNK_TOP_LEVEL_KEYS,
    };
    let parsed_params = NemoChonkParams::from_file(&dir.join("params.json")).unwrap();
    let blocks = parsed_params.fold_blocks().unwrap();
    let mut header = serde_json::Map::new();
    let mut cursor = 0u64;
    let mut push_entry = |name: String, dtype: &str, shape: Vec<u64>, byte_len: u64| {
        let end = cursor + byte_len;
        header.insert(
            name,
            json!({"dtype": dtype, "shape": shape, "data_offsets": [cursor, end]}),
        );
        cursor = end;
    };
    // Embed = 1.50 GiB, output.weight = 1.50 GiB BF16 (packs to ~1.13 GiB), rest ~41.4 GiB across 28 MoE banks.
    let embed_bytes: u64 = 262_144 * 3072 * 2;
    for key in REQUIRED_TRUNK_TOP_LEVEL_KEYS {
        match key {
            "tok_embeddings.weight" => push_entry(key.into(), "BF16", vec![262_144, 3072], embed_bytes),
            "output.weight" => push_entry(key.into(), "BF16", vec![262_144, 3072], embed_bytes),
            "norm.weight" => push_entry(key.into(), "BF16", vec![3072], 3072 * 2),
            _ => push_entry(key.into(), "F32", vec![3], 12),
        }
    }
    let push_suffix = |name: String, s: &str, push: &mut dyn FnMut(String, &str, Vec<u64>, u64)| {
        if s.ends_with(".qscale_weight") {
            push(name, "F32", vec![32, 1], 32 * 4);
        } else {
            push(name, "BF16", vec![32, 32], 2048);
        }
    };
    let bank_bytes: u64 = 1_550_000_000;
    for block in blocks {
        match block {
            FoldedBlock::GdpDense { gdp_sublayer, ffn_sublayer } => {
                for s in GDP_SUBLAYER_SUFFIXES {
                    push_suffix(format!("layers.{gdp_sublayer}.{s}"), s, &mut push_entry);
                }
                for s in DENSE_FFN_SUBLAYER_SUFFIXES {
                    push_suffix(format!("layers.{ffn_sublayer}.{s}"), s, &mut push_entry);
                }
            }
            FoldedBlock::GdpOnly { gdp_sublayer } => {
                for s in GDP_SUBLAYER_SUFFIXES {
                    push_suffix(format!("layers.{gdp_sublayer}.{s}"), s, &mut push_entry);
                }
            }
            FoldedBlock::DsaMoe { sublayer, .. } => {
                for s in DSA_SUBLAYER_SUFFIXES {
                    push_suffix(format!("layers.{sublayer}.{s}"), s, &mut push_entry);
                }
                for s in MOE_CORE_SUFFIXES {
                    push_suffix(format!("layers.{sublayer}.{s}"), s, &mut push_entry);
                }
                push_entry(format!("layers.{sublayer}.experts.w1.weight"), "U32", vec![16, 2048, 72], bank_bytes / 2);
                push_entry(format!("layers.{sublayer}.experts.w1.scales"), "BF16", vec![16, 2048, 6], 16 * 2048 * 6 * 2);
                push_entry(format!("layers.{sublayer}.experts.w1.biases"), "BF16", vec![16, 2048, 6], 16 * 2048 * 6 * 2);
                push_entry(format!("layers.{sublayer}.experts.w2.weight"), "U32", vec![16, 768, 192], bank_bytes / 2);
                push_entry(format!("layers.{sublayer}.experts.w2.scales"), "BF16", vec![16, 768, 16], 16 * 768 * 16 * 2);
                push_entry(format!("layers.{sublayer}.experts.w2.biases"), "BF16", vec![16, 768, 16], 16 * 768 * 16 * 2);
            }
            FoldedBlock::GdpMoe { sublayer, .. } => {
                for s in GDP_SUBLAYER_SUFFIXES {
                    push_suffix(format!("layers.{sublayer}.{s}"), s, &mut push_entry);
                }
                for s in MOE_CORE_SUFFIXES {
                    push_suffix(format!("layers.{sublayer}.{s}"), s, &mut push_entry);
                }
                push_entry(format!("layers.{sublayer}.experts.w1.weight"), "U32", vec![16, 2048, 72], bank_bytes / 2);
                push_entry(format!("layers.{sublayer}.experts.w1.scales"), "BF16", vec![16, 2048, 6], 16 * 2048 * 6 * 2);
                push_entry(format!("layers.{sublayer}.experts.w1.biases"), "BF16", vec![16, 2048, 6], 16 * 2048 * 6 * 2);
                push_entry(format!("layers.{sublayer}.experts.w2.weight"), "U32", vec![16, 768, 192], bank_bytes / 2);
                push_entry(format!("layers.{sublayer}.experts.w2.scales"), "BF16", vec![16, 768, 16], 16 * 768 * 16 * 2);
                push_entry(format!("layers.{sublayer}.experts.w2.biases"), "BF16", vec![16, 768, 16], 16 * 768 * 16 * 2);
            }
        }
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
    let shard_path = dir.join("consolidated.safetensors");
    let shard_file = std::fs::File::create(&shard_path).unwrap();
    use std::os::unix::fs::FileExt;
    shard_file.write_all_at(&(header_bytes.len() as u64).to_le_bytes(), 0).unwrap();
    shard_file.write_all_at(&header_bytes, 8).unwrap();
    shard_file.set_len(8 + header_bytes.len() as u64 + cursor).unwrap();

    let native = NativeText::load(TextModelConfig {
        id: "nemochonk-fixture".into(),
        checkpoint: dir.clone(),
        lane_base_bytes: None,
        lane_bytes_per_token: None,
        lane_reserve_tokens: 16,
        precision: PrecisionMode::Exact,
        convert_target: None,
        quant_cache_dir: None,
        draft_model: None,
        draft_quant: None,
    })
    .unwrap();
    assert_eq!(native.models()[0].max_position_embeddings, 1_048_576);
    assert_eq!(native.vocab_size, 262_144);
    assert_eq!(native.lane_base_bytes, 28_409_856);
    assert_eq!(native.lane_bytes_per_token, 5_280);
    assert_eq!(native.dialect.as_ref().unwrap().kind, DialectKind::Mistral5);

    // Simulated 64 GiB host (48 GiB Metal working set, 64 GiB unified memory) admits 1M W=1 via streamed embeddings.
    let manifest = vesperforge::nemochonk_loader::NemoChonkManifest::inspect(&dir).unwrap();
    let limits_64g = [48 * GIB, 64 * GIB, 1, 0];
    let (wired, streamed) =
        load_policy::plan_nemochonk_embedding(&manifest, 1_048_576, 1, limits_64g, None, false).unwrap();
    assert!(streamed, "64 GiB host must enable disk-streamed embeddings at 1M W=1");
    assert!(wired <= 48 * GIB);

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(test)]
#[test]
fn bailing_embedding_preflight_and_device_agree_at_cache_boundaries() {
    let _arbiter_guard = crate::native::global_arbiter_test_lock();
    const TEST: &str = "native::bailing_embedding_preflight_and_device_agree_at_cache_boundaries";
    let Ok(mode) = std::env::var("VF_TEST_BAILING_AT_BOUNDARY") else {
        for (mode, row_cache) in [("auto", "0"), ("always", "1"), ("never", "1")] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", TEST, "--nocapture"])
                .env("VF_TEST_BAILING_AT_BOUNDARY", mode)
                .env("VESPERFORGE_ENGRAM_STREAM", mode)
                .env("VESPERFORGE_STREAM_CACHE_MIB", row_cache)
                .env("VESPERFORGE_MTP", "0")
                .env("VESPERFORGE_BAILING_KV_Q8", "0")
                .output().unwrap();
            assert!(output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                "{mode}: {}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        }
        return;
    };
    let fixture = bailing_fixture::session_fixture("serve-bailing-cache", false, false);
    let path = fixture.root();
    let manifest = vesperforge::bailing_loader::BailingManifest::inspect(path, false).unwrap();
    let table = manifest.embed_table_bytes();
    assert!(table > 0);
    let streamed = mode != "never";
    let row_cache = if mode == "always" { 1 << 20 } else { 0 };
    let wired = manifest.resident_bytes() - if streamed { table } else { 0 };
    let lane = load_policy::bailing_lane_memory(&manifest.config, false, false).0;
    let id = "bailing-cache";
    let register = |limits, lanes, cache, metal_cap, policy_cap| NativeText::load_with_host(TextModelConfig {
        id: id.into(),
        checkpoint: path.to_owned(),
        lane_base_bytes: None, lane_bytes_per_token: None, lane_reserve_tokens: 16,
        precision: PrecisionMode::Exact, convert_target: None, quant_cache_dir: None,
        draft_model: None, draft_quant: None,
    }, policy_cap, metal_cap, lanes, cache, || Some(limits));
    let plan = |limits, lanes, cache, metal_cap, policy_cap, force| load_policy::plan_bailing_embedding(
        &manifest, 0, limits, lanes, false, metal_cap, policy_cap, cache, force,
    );
    for limits in [[5 << 30, 5 << 30, 1, 0], [48 << 30, 48 << 30, 1, 0]] {
        if mode == "always" {
            let lanes = 4;
            let floor = wired + lane * lanes as u64;
            let runtime = floor + row_cache;
            let peak = manifest.load_peak_bytes_for(true) + row_cache;
            assert!(runtime > peak);
            let needed = runtime + load_policy::scaled_host_reserve(limits[0]);
            assert!(plan([limits[0], needed - 1, 1, 0], lanes, Some(0), Some(floor), None, false).is_err());
            assert_eq!(plan([limits[0], needed, 1, 0], lanes, Some(0), Some(floor), None, false)
                .unwrap(), (floor, true));

            // The run-time lanes and row cache exceed the load peak on this checkpoint.
            assert!(register(limits, lanes, Some(0), Some(floor), Some(runtime - 1)).is_err());
            assert!(plan(limits, lanes, Some(0), Some(floor), Some(runtime - 1), false).is_err());
            let registered = register(limits, lanes, Some(0), Some(floor), Some(runtime)).unwrap();
            assert!(registered.startup_streamed_tables);
            assert_eq!(registered.startup_memory, Memory { wired, peak });
            assert_eq!(plan(limits, lanes, Some(0), Some(floor), Some(runtime), false).unwrap(), (floor, true));
        }
        for cache in [0, 5 << 30] {
            let floor = wired + lane;
            let peak = manifest.load_peak_bytes_for(streamed) + row_cache + cache;
            let host_bytes = peak.max(floor + row_cache);
            let cache = Some(cache);
            if mode == "always" && cache == Some(0) {
                assert!(floor < peak);
            }
            assert!(register(limits, 1, cache, Some(floor), Some(host_bytes - 1)).is_err());
            assert!(plan(limits, 1, cache, Some(floor), Some(host_bytes - 1), false).is_err());
            let registered = register(limits, 1, cache, Some(floor), Some(host_bytes)).unwrap();
            assert_eq!(registered.startup_streamed_tables, streamed);
            assert_eq!(registered.startup_memory, Memory { wired, peak });
            assert!(register(limits, 1, cache, Some(floor - 1), Some(host_bytes)).is_err());
            if limits[0] == 5 << 30 && cache == Some(5 << 30) {
                assert!(plan(limits, 1, cache, Some(floor), Some(host_bytes), streamed).is_err());
                assert!(plan(limits, 1, cache, None, None, false).is_err());
            } else {
                assert_eq!(plan(limits, 1, cache, Some(floor), Some(host_bytes), streamed).unwrap(), (floor, streamed));
            }

            let uncapped = register(limits, 1, cache, None, None).unwrap();
            let static_limits = [limits[0], u64::MAX, 1, 0];
            assert_eq!(uncapped.startup_streamed_tables, plan(static_limits, 1, cache, None, None, false).unwrap().1);
            let memory = uncapped.startup_preflight_memory();
            let mut spec = single_model_spec(id.into(), ModelKind::Text, path.to_owned(), ResidencyMode::Auto,
                PrecisionMode::Exact, memory.wired, memory.peak, 1);
            uncapped.apply_preflight(&mut spec);
            let backend = NativeMultiText::new(BTreeMap::from([(id.into(), Arc::new(uncapped))]), None, cache, 1);
            let budget = DualGateBudget {
                metal_cap_bytes: floor,
                policy_cap_bytes: host_bytes,
                os_reserve_bytes: 0,
                max_active_lanes: 1,
            };
            let short = DualGateBudget { policy_cap_bytes: host_bytes - 1, ..budget };
            assert!(backend.refresh_spec_with_host(&mut spec, &short, || Some(limits)).is_err());
            assert_eq!(backend.get(id).unwrap().revision, 0);
            assert_eq!(spec.load_peak_memory(), memory);
            backend.refresh_spec_with_host(&mut spec, &budget, || Some(limits)).unwrap();
            let refreshed = backend.get(id).unwrap();
            assert_eq!(refreshed.revision, 1);
            assert_eq!(spec.load_peak_memory(), registered.startup_memory);
            assert_eq!(refreshed.startup_streamed_tables, streamed);
        }
    }
}

#[test]
fn specialized_embedding_preflight_keeps_loader_placement_at_the_fit_boundary() {
    let _arbiter_guard = crate::native::global_arbiter_test_lock();
    const TEST: &str = "native::specialized_embedding_preflight_keeps_loader_placement_at_the_fit_boundary";
    let Ok(mode) = std::env::var("VF_TEST_SPECIALIZED_EMBED_POLICY") else {
        for mode in ["auto", "never", "auto-cache"] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", TEST])
                .env("VF_TEST_SPECIALIZED_EMBED_POLICY", mode)
                .env("VESPERFORGE_ENGRAM_STREAM", if mode == "never" { "never" } else { "auto" })
                .env("VESPERFORGE_STREAM_CACHE_MIB", if mode == "auto-cache" { "1" } else { "0" })
                .env("VESPERFORGE_DSV41_ENGRAM_CACHE_MIB", if mode == "auto-cache" { "1" } else { "0" })
                .env("VESPERFORGE_MTP", "0")
                .output().unwrap();
            assert!(output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                "{mode}: {}", String::from_utf8_lossy(&output.stdout).lines()
                    .filter(|line| line.len() < 4096).collect::<Vec<_>>().join("\n"));
        }
        return;
    };
    let inkling = inkling2_fixture::session_fixture();
    let ernie = ernie55_fixture::Fixture::new();
    ernie55_fixture::write_chat(ernie.path());
    ernie55_fixture::write_sparse_weights(ernie.path());
    let (deepseek, _) = deepseek41_fixture::Fixture::new();
    let manifest = vesperforge::deepseek41_loader::DeepSeek41Manifest::inspect(&deepseek.0, false).unwrap();
    let limits = [512 << 30, 512 << 30, 1, 0];
    let pressured = [limits[0], 1, 3, 0];
    assert!(load_policy::plan_deepseek41_embedding(&manifest, 0, pressured, 1, None, false).is_err());
    assert!(load_policy::plan_ernie55_embedding(false, 0, 1, pressured, None, false).is_err());
    let cache = if mode == "auto-cache" { 1 << 20 } else { 0 };
    let first_fit = |fits: &dyn Fn(u64) -> bool| {
        let (mut low, mut high) = (0, 256 << 30);
        assert!(fits(high));
        while high - low > 1 {
            let mid = (low + high) / 2;
            if fits(mid) { high = mid; } else { low = mid; }
        }
        high
    };
    let ernie_floor = first_fit(&|cap| load_policy::plan_ernie55_embedding(
        false, 0, 1, limits, Some(cap), false,
    ).is_ok()) + if mode != "never" { load_policy::ERNIE55_EMBED_BYTES - cache } else { 0 };
    let inkling_table = vesperforge::inkling2_loader::Inkling2Manifest::inspect(&inkling.0).unwrap().embed_table_bytes();
    for (path, table, floor) in [
        (deepseek.0.as_path(), manifest.embed_table_bytes(), None),
        (inkling.0.as_path(), inkling_table, None),
        (ernie.path(), load_policy::ERNIE55_EMBED_BYTES, Some(ernie_floor)),
    ] {
        let load_with_cache = |cap, cache_limit| NativeText::load_with_host(TextModelConfig {
            id: "embedding-budget".into(),
            checkpoint: path.to_owned(),
            lane_base_bytes: None,
            lane_bytes_per_token: None,
            lane_reserve_tokens: 16,
            precision: PrecisionMode::Exact,
            convert_target: None,
            quant_cache_dir: None, draft_model: None, draft_quant: None,
        }, Some(cap), None, 1, cache_limit, || Some(pressured));
        let load = |cap| load_with_cache(cap, None);
        if path == inkling.0 && mode == "auto" {
            let manifest = vesperforge::inkling2_loader::Inkling2Manifest::inspect(path).unwrap();
            let plain_peak = load_with_cache(256 << 30, Some(0)).unwrap().startup_memory.peak;
            for cache_limit in [0, load_policy::TEXT_CACHE_LIMIT_BYTES + (1 << 30)] {
                let boundary = plain_peak - table + cache_limit;
                assert!(load_with_cache(boundary - 1, Some(cache_limit)).is_err());
                let registered = load_with_cache(boundary, Some(cache_limit)).unwrap();
                assert!(registered.startup_streamed_tables);
                let plan = |cap| load_policy::plan_inkling2_wired_with_extras(
                    &manifest, 0, 0, 0, limits, 1, false, 0, Some(cap), cache_limit, true,
                );
                assert!(plan(boundary - 1).is_err());
                let (_, device) = plan(registered.draft_head_cap_bytes(None).unwrap()).unwrap();
                assert_eq!(device.peak_bytes, registered.startup_memory.peak);
                assert_eq!(device.resident_bytes, registered.startup_memory.wired);
                assert!(device.streamed_embedding);
            }
        }
        if path == deepseek.0 && mode == "auto" {
            let small_host = NativeText::load_with_host(TextModelConfig {
                id: "embedding-budget-small-host".into(),
                checkpoint: path.to_owned(),
                lane_base_bytes: None,
                lane_bytes_per_token: None,
                lane_reserve_tokens: 16,
                precision: PrecisionMode::Exact,
                convert_target: None,
                quant_cache_dir: None, draft_model: None, draft_quant: None,
            }, None, None, 1, None, || Some([5 << 30, 5 << 30, 1, 0])).unwrap();
            assert!(!small_host.startup_streamed_tables);
        }
        let roomy = load(256 << 30).unwrap();
        let resident_peak = floor.unwrap_or_else(|| roomy.startup_preflight_memory().peak);
        let boundary = resident_peak - table + cache;
        assert_eq!(roomy.streamable_table_bytes(), if mode == "never" { 0 } else { table });
        assert!(!roomy.startup_streamed_tables);
        if cache >= table {
            assert!(load(resident_peak - 1).is_err());
            assert!(!load(resident_peak).unwrap().startup_streamed_tables);
            continue;
        }
        assert!(load(boundary - 1).is_err());
        if mode == "never" {
            assert!(load(boundary).is_err());
        } else {
            let fit = load(boundary).unwrap();
            assert!(fit.startup_streamed_tables);
            assert_eq!(fit.startup_preflight_memory().wired + table, roomy.startup_preflight_memory().wired);
        }
    }
}

#[cfg(test)]
#[test]
fn tool_call_identifiers_keep_the_full_uuid_and_fit_the_wire_limit() {
    let first = tool_call_prefix();
    let second = tool_call_prefix();
    assert_ne!(first, second);
    let encoded = first.strip_prefix("call_").unwrap();
    let bytes = URL_SAFE_NO_PAD.decode(encoded).unwrap();
    assert_eq!(uuid::Uuid::from_slice(&bytes).unwrap().get_version_num(), 4);
    assert!(format!("{first}_{}", u32::MAX).len() <= 40);
}

#[cfg(test)]
#[test]
fn moss_staged_auto_disallows_exact_replay_even_with_full_lane_memory() {
    for (case, staged, precision, expected) in [
        ("staged Auto with LoRA", true, DenoisePrecision::Auto, false),
        ("staged Auto with equal TE and Exact envelopes", true, DenoisePrecision::Auto, false),
        ("resident Auto", false, DenoisePrecision::Auto, true),
        ("staged Exact", true, DenoisePrecision::Exact, true),
    ] {
        assert_eq!(moss_allows_exact_replay(staged, precision), expected, "{case}");
    }
}

#[cfg(test)]
#[test]
fn staged_moss_catalog_reserves_lora_copies_and_peak_scratch_without_budget_sync() {
    use std::io::Write as _;

    fn write_fixture(path: &Path, weights: &[(String, [u64; 2])]) -> u64 {
        let mut offset = 0u64;
        let mut header = serde_json::Map::new();
        for (name, shape) in weights {
            let end = offset + shape[0] * shape[1] * 2;
            header.insert(name.clone(), json!({
                "dtype": "BF16", "shape": shape, "data_offsets": [offset, end],
            }));
            offset = end;
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut file = File::create(path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&header).unwrap();
        file.set_len(8 + header.len() as u64 + offset).unwrap();
        offset
    }

    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let transformer = root.join("dit.safetensors");
    let lora_dir = root.join("adapters");
    fs::create_dir(&lora_dir).unwrap();
    let tokenizer = root.join("tokenizer.json");
    let mut projections = Vec::new();
    for layer in 0..42 {
        for (name, shape) in [
            ("qkv", [9216, 3072]),
            ("o", [3072, 3072]),
            ("ffn_up_gate", [16384, 3072]),
            ("ffn_down", [3072, 8192]),
        ] {
            projections.push((format!("layers.{layer}.proj.{name}.weight"), shape));
        }
    }
    let all_weights = write_fixture(&transformer, &projections);
    let write_adapter = |name, weights: &[(String, [u64; 2])]| {
        let mut factors = Vec::new();
        for (name, [out, input]) in weights {
            let target = name.strip_suffix(".weight").unwrap();
            factors.push((format!("{target}.lora_down.weight"), [1, *input]));
            factors.push((format!("{target}.lora_up.weight"), [*out, 1]));
        }
        write_fixture(&lora_dir.join(name), &factors);
    };
    write_adapter("all.safetensors", &projections);
    write_adapter("small.safetensors", &projections[1..2]);
    fs::write(&tokenizer, r#"{
        "version":"1.0", "truncation":null, "padding":null, "added_tokens":[],
        "normalizer":null, "pre_tokenizer":null, "post_processor":null, "decoder":null,
        "model":{"type":"WordLevel","vocab":{"hello":0},"unk_token":"hello"}
    }"#).unwrap();

    let lane = Memory { wired: 6 << 30, peak: 8 << 30 };
    let full = Memory { wired: 9 << 30, peak: 11 << 30 };
    let images = NativeImages::from_catalog(
        BTreeMap::from([("moss".into(), CatalogImageEntry {
            config: ImageModelConfig {
                id: "moss".into(),
                transformer,
                text_encoder: root.to_path_buf(),
                vae: root.to_path_buf(),
                tokenizer,
                lora_dir: Some(lora_dir.clone()),
                lane_wired_bytes: full.wired,
                lane_peak_bytes: full.peak,
            },
            precision: PrecisionMode::Auto,
            residency: ResidencyMode::StagedStreaming,
            lane_memory: lane,
        })]),
        BTreeMap::new(), None, None,
    ).unwrap();
    assert_eq!(images.resolve_moss("moss").unwrap().1.exact_lane_memory, full);
    let prepare = |precision, adapter: Option<&str>| {
        let loras = adapter.into_iter()
            .map(|path| MossLoraLayer { path: path.into(), scale: 1.0 })
            .collect();
        let PreparedImage::Device(stage) = images.prepare_on_device(ImageJob::Generate {
            model: "moss".into(),
            prompt: "hello".into(),
            negative_prompt: None,
            size: vesperforge::protocol::ImageSizeSpec::Exact { width: 512, height: 512 },
            base: None,
            mask: None,
            controls: Vec::new(),
            references: Vec::new(),
            strength: None,
            loras,
            post_processors: Vec::new(),
            seed: Some(0),
            options: crate::backend::GenerationOptions { precision: Some(precision), ..Default::default() },
        }).unwrap() else {
            panic!("expected a prepared MOSS device stage");
        };
        stage
    };
    assert_eq!(prepare(ImagePrecision::Auto, None).memory, lane);
    assert_eq!(prepare(ImagePrecision::Exact, None).memory, full);

    let max_block_bytes = 16384 * 3072 * 2;
    let entire = prepare(ImagePrecision::Exact, Some("all.safetensors")).memory;
    assert_eq!(entire.wired, full.wired + all_weights);
    assert!(entire.peak >= full.peak + all_weights + 2 * max_block_bytes);
    assert_eq!(prepare(ImagePrecision::Auto, Some("all.safetensors")).memory, entire);

    let small_bytes = 3072 * 3072 * 2;
    let mut queued = prepare(ImagePrecision::Exact, Some("small.safetensors"));
    assert_eq!(queued.memory.wired, full.wired + small_bytes);
    assert!(queued.memory.peak >= full.peak + small_bytes * 3);
    assert!(queued.memory.peak < full.peak + max_block_bytes * 4);

    // The prepared request pins the single-projection file in the separate adapter directory.
    // Replacing the path with the full adapter must fail before attempting text conditioning.
    fs::rename(lora_dir.join("all.safetensors"), lora_dir.join("small.safetensors")).unwrap();
    let mut device = queued.load_if_single.take().unwrap()().unwrap();
    let Err(error) = (queued.start)(device.as_mut()) else {
        panic!("staged MOSS accepted a replaced LoRA after admission");
    };
    assert!(error.message.contains("LoRA adapter changed"), "{}", error.message);
    assert_eq!(prepare(ImagePrecision::Exact, Some("small.safetensors")).memory, entire);
}

#[cfg(test)]
#[test]
fn lora_catalog_reuses_large_cache_and_prunes_removed_adapters() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let tokenizer = root.join("tokenizer.json");
    Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default())
        .save(&tokenizer, false)
        .unwrap();
    let images = NativeImages::load(
        Some(ImageModelConfig {
            id: "moss-image".into(),
            transformer: root.clone(),
            text_encoder: root.clone(),
            vae: root.clone(),
            tokenizer,
            lora_dir: Some(root.clone()),
            lane_wired_bytes: 1,
            lane_peak_bytes: 2,
        }),
        Default::default(),
    )
    .unwrap();

    for i in 0..1025 {
        fs::write(root.join(format!("adapter-{i:04}.safetensors")), [0u8; 8]).unwrap();
    }
    let removed = root.join("adapter-0000.safetensors");
    let removed_key = lora_file_id(&File::open(&removed).unwrap()).unwrap();
    assert_eq!(images.loras(None).data.len(), 1025);
    {
        let mut cache = images.lora_cache.lock().unwrap();
        assert_eq!(cache.len(), 1025);
        // Mark cached values so rehashing any file is observable.
        for info in cache.values_mut() {
            info.sha256 = "cached".into();
        }
    }
    let warm = images.loras(None);
    assert!(warm.complete);
    assert_eq!(warm.data.len(), 1025);
    assert!(warm.data.iter().all(|entry| entry["sha256"] == "cached"));
    fs::remove_file(removed).unwrap();

    assert_eq!(images.loras(Some("moss-image")).data.len(), 1024);
    assert!(images.lora_cache.lock().unwrap().contains_key(&removed_key));
    assert_eq!(images.loras(None).data.len(), 1024);
    let cache = images.lora_cache.lock().unwrap();
    assert_eq!(cache.len(), 1024);
    assert!(!cache.contains_key(&removed_key));
}

#[cfg(test)]
#[test]
fn lora_catalog_reports_a_partial_scan_and_keeps_cached_adapters() {
    use std::os::unix::fs::PermissionsExt;
    let temp = tempfile::tempdir().unwrap();
    let base = temp.path().canonicalize().unwrap();
    let root = base.join("adapters");
    fs::create_dir(&root).unwrap();
    let tokenizer = base.join("tokenizer.json");
    Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default())
        .save(&tokenizer, false)
        .unwrap();
    let images = NativeImages::load(
        Some(ImageModelConfig {
            id: "moss-image".into(),
            transformer: base.clone(),
            text_encoder: base.clone(),
            vae: base.clone(),
            tokenizer,
            lora_dir: Some(root.clone()),
            lane_wired_bytes: 1,
            lane_peak_bytes: 2,
        }),
        Default::default(),
    )
    .unwrap();
    let locked = root.join("locked.safetensors");
    fs::write(root.join("open.safetensors"), [0u8; 8]).unwrap();
    fs::write(&locked, [1u8; 8]).unwrap();
    let full = images.loras(None);
    assert!(full.complete);
    assert_eq!(full.data.len(), 2);
    let locked_key = lora_file_id(&File::open(&locked).unwrap()).unwrap();

    fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
    assert!(File::open(&locked).is_err(), "file modes must restrict this test user");
    let partial = images.loras(None);
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o600)).unwrap();
    assert!(!partial.complete);
    assert_eq!(partial.data.len(), 1);
    assert_eq!(partial.data[0]["name"], "open.safetensors");
    assert!(images.lora_cache.lock().unwrap().contains_key(&locked_key), "a partial scan keeps the cache");

    fs::rename(&root, base.join("moved")).unwrap();
    let missing = images.loras(None);
    assert!(!missing.complete, "a directory that cannot be opened is not listed");
    assert!(missing.data.is_empty());
    assert_eq!(images.lora_cache.lock().unwrap().len(), 2);
}

#[cfg(test)]
#[test]
fn lora_paths_cannot_probe_outside_the_configured_root() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().canonicalize().unwrap();
    let root = base.join("loras");
    std::fs::create_dir(&root).unwrap();
    let existing = base.join("outside.safetensors");
    let missing = base.join("missing.safetensors");
    std::fs::write(&existing, []).unwrap();
    std::fs::write(root.join("inside.safetensors"), []).unwrap();
    std::os::unix::fs::symlink(&existing, root.join("escape.safetensors")).unwrap();
    std::os::unix::fs::symlink(&missing, root.join("dangling.safetensors")).unwrap();

    let layer = |path: &Path| [MossLoraLayer { path: path.to_str().unwrap().into(), scale: 1.0 }];
    for path in [&existing, &missing, &root.join("inside.safetensors")] {
        let error = resolve_lora_layers(&layer(path), None).unwrap_err();
        assert_eq!(error.message, "LoRA requires a configured lora_dir");
    }
    for path in [&existing, &missing, Path::new("escape.safetensors"), Path::new("dangling.safetensors")] {
        let error = resolve_lora_layers(&layer(path), Some(&root)).unwrap_err();
        assert_eq!(error.message, "LoRA requires a regular file within lora_dir");
    }
    assert!(resolve_lora_layers(&layer(Path::new("../outside.safetensors")), Some(&root)).is_err());
    let resolved = resolve_lora_layers(&layer(Path::new("inside.safetensors")), Some(&root)).unwrap();
    assert_eq!(Path::new(&resolved[0].path), root.join("inside.safetensors"));
}

#[cfg(test)]
#[test]
fn dialect_renderer_merges_instructions_and_system_roles_in_order() {
    struct ByteCodec;
    impl Codec for ByteCodec {
        fn encode_text(&self, text: &str) -> Vec<u32> {
            text.bytes().map(u32::from).collect()
        }
        fn decode(&self, tokens: &[u32]) -> String {
            tokens.iter().filter_map(|&token| u8::try_from(token).ok().map(char::from)).collect()
        }
    }
    let kind = DialectKind::Qwen4;
    let next = std::cell::Cell::new(300);
    let ids = ControlIds::resolve(kind, |_| {
        next.set(next.get() + 1);
        Some(next.get())
    }, &[500]).unwrap();
    let dialect = Dialect::new(kind, ids).unwrap();
    let mut history = vec![HistoryItem::System("Request instructions".into())];
    append_history_items(&json!([
        {"role":"developer","content":"Developer policy"},
        {"role":"user","content":"Question"},
        {"role":"system","content":"Later system policy"},
        {"role":"user","content":"Another question"},
    ]), &mut history).unwrap();
    let plan = render_dialect_prompt(&dialect, &history, vec![], &json!(false), true, &ByteCodec).unwrap();
    let prompt = ByteCodec.decode(&plan.ids);
    assert!(prompt.contains("Request instructions\n\nDeveloper policy\n\nLater system policy"));
    assert!(plan.ids.ends_with(&[dialect.ids.think_open, dialect.ids.think_close]));
    assert!(!plan.starts_in_reasoning);
}

#[cfg(test)]
#[test]
fn omitted_reasoning_keeps_the_model_default_thinking() {
    struct ByteCodec;
    impl Codec for ByteCodec {
        fn encode_text(&self, text: &str) -> Vec<u32> {
            text.bytes().map(u32::from).collect()
        }
        fn decode(&self, tokens: &[u32]) -> String {
            tokens.iter().filter_map(|&token| u8::try_from(token).ok().map(char::from)).collect()
        }
    }
    let kind = DialectKind::Qwen38;
    let next = std::cell::Cell::new(300);
    let ids = ControlIds::resolve(kind, |_| {
        next.set(next.get() + 1);
        Some(next.get())
    }, &[500]).unwrap();
    let dialect = Dialect::new(kind, ids).unwrap();
    let history = [HistoryItem::User("Question".into())];
    let think = [dialect.ids.think_open, u32::from(b'\n')];
    let off = [dialect.ids.think_open, dialect.ids.think_close];
    for (reasoning, thinking) in [
        (Value::Null, true),
        (json!({}), true),
        (json!({"summary": "auto"}), true),
        (json!(true), true),
        (json!(false), false),
        (json!({"effort": "none"}), false),
        (json!({"effort": "off"}), false),
    ] {
        assert_eq!(reasoning_enabled(&reasoning), thinking, "{reasoning}");
        let plan = render_dialect_prompt(&dialect, &history, vec![], &reasoning, true, &ByteCodec).unwrap();
        assert_eq!(plan.starts_in_reasoning, thinking, "{reasoning}");
        let tail = if thinking { think } else { off };
        assert!(plan.ids.ends_with(&tail), "{reasoning}: {:?}", &plan.ids[plan.ids.len() - 4..]);
        if thinking {
            assert_eq!(plan.reasoning_prefix, think, "{reasoning}");
        }
    }
}

#[cfg(test)]
#[test]
fn inkling_reasoning_usage_counts_unterminated_reasoning_text() {
    let fixture = inkling2_fixture::session_fixture();
    let chat = Chat::load(&fixture.0).unwrap();
    let controls = ControlIds::resolve(
        DialectKind::Inkling2, |token| chat.tokenizer.token_to_id(token), chat.eos_ids(),
    ).unwrap();
    let assistant = controls.role_assistant.unwrap();
    let text = controls.inkling2.as_ref().unwrap().text;
    let generated = [
        assistant, text, 1, controls.tool_close,
        assistant, controls.think_open, 2, controls.tool_close,
        assistant, controls.think_open, 3, 4,
    ];
    assert_eq!(inkling_reasoning_tokens(&generated, &controls), 3);
}

#[cfg(test)]
#[allow(dead_code)]
#[path = "../../../tests/support/deepseek41.rs"]
mod deepseek41_fixture;

#[cfg(test)]
mod cache_probe_tests {
    use super::*;
    use crate::{App, config::Config, coordinator::Coordinator, store::{HistoryAccess, StoredTurn}};
    use std::{fs::File, os::unix::fs::FileExt};
    use vesperforge::{protocol::SamplingSpec, session_cache::Domain, text::SnapshotRecord};

    const TOKEN: &str = "probe-token";

    fn load(checkpoint: &Path, precision: PrecisionMode) -> NativeText {
        NativeText::load(TextModelConfig {
            id: "probe".into(),
            checkpoint: checkpoint.into(),
            lane_base_bytes: Some(1),
            lane_bytes_per_token: Some(1),
            lane_reserve_tokens: 32,
            precision,
            convert_target: None,
            quant_cache_dir: Some(checkpoint.join("cache")), draft_model: None, draft_quant: None,
        }).unwrap()
    }

    fn prompt() -> String {
        (0..1100).map(|i| format!("token{}", 9 + i % 200)).collect::<Vec<_>>().join(" ")
    }

    /// The text request that an HTTP body of `prompt()` with `max_output_tokens: 8` resolves to.
    fn request(native: &NativeText, context_store: Arc<dyn ContextStoreBackend>) -> TextRequest {
        TextRequest {
            scope: ContextScope::Durable,
            context_store,
            id: "probe".into(),
            model: native.models().remove(0),
            input: json!(prompt()),
            instructions: None,
            reasoning: Value::Null,
            history: Vec::new(),
            tools: Vec::new(),
            tool_choice: json!("auto"),
            parallel_tool_calls: true,
            sampling: SamplingSpec { max_output_tokens: Some(8), ..Default::default() },
            precision: None,
            generate: true,
        }
    }

    /// The prompt, snapshot domains and restore boundaries of `request` on the loaded model.
    fn keys(native: &NativeText, scope: CacheScope) -> (Vec<u32>, Domain, Domain, Vec<usize>) {
        let prepared = native.prepare(request(native, Arc::new(NoContextStore))).unwrap();
        let ids = prepared.lane.open.prompt.clone();
        let greedy = prepared.lane.readout.spec.is_greedy_unconstrained() && prepared.lane.readout.mask.is_none();
        let (layout, width, streaming, dflash2_caps) = native.loaded_lane().unwrap();
        let boundaries = layout.prefill_boundaries(ids.len());
        assert!(boundaries.len() >= 3, "{boundaries:?}");
        let (plan, mtp, _) = native.lane_plan(layout, native.precision, width, &prepared.budget, greedy, false, false, dflash2_caps).unwrap();
        assert_eq!(
            native.lane_plan(layout, native.precision, width, &prepared.budget, true, false, true, dflash2_caps).unwrap(),
            (Plan::EXACT, false, false)
        );
        let snapshots = native.pick_snapshot(layout, &streaming, native.precision, plan, mtp, &ids, Some(scope))
            .expect("the checkpoint keys its snapshots");
        (ids, snapshots.canonical, snapshots.ragged, boundaries)
    }

    fn export(at: usize) -> impl FnOnce(&[u64], &mut dyn FnMut(SnapshotRecord<'_>) -> bool) -> bool {
        move |missing, sink| {
            missing.iter().all(|&end| sink(SnapshotRecord::Block { end: end as usize, bytes: b"block", cells: 0 }))
                && sink(SnapshotRecord::Anchor { end: at, bytes: b"anchor" })
        }
    }

    /// Wait until the writer has indexed every queued record.
    fn settle(cache: &SessionCache) {
        let ring = cache.ring();
        assert!(ring.wait_for_space(ring.capacity_bytes() as usize));
    }

    /// The reuse the request gets once admitted: Phase C binds its plan in `scope`.
    fn ready_reuse(native: &NativeText, scope: &ContextScope, store: &dyn ContextStoreBackend) -> u64 {
        let mut ready = native.prepare(request(native, Arc::new(NoContextStore))).unwrap();
        native.finalize_loaded("probe", scope, store, &mut ready).unwrap();
        ready.lane.open.snapshots.unwrap().plan.map_or(0, |(plan, _)| plan.end as u64)
    }

    async fn serve(native: Arc<NativeText>, ctx: Arc<NativeContextStore>, dir: &Path) -> (Arc<App>, String) {
        let device = Coordinator::new(
            DualGateBudget::for_host_memory(64 << 30),
            Duration::from_secs(1),
            || 64 << 30,
        ).unwrap();
        serve_with(native, ctx, dir, device, Config::default()).await
    }

    async fn serve_with(
        native: Arc<NativeText>,
        ctx: Arc<NativeContextStore>,
        dir: &Path,
        device: Coordinator,
        config: Config,
    ) -> (Arc<App>, String) {
        let config = Config { database: dir.join("probe.db"), ..config };
        let app = App::with_context(config, Some(TOKEN), native, Arc::new(NoImages), device, ctx).await.unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/vf/v1/cache/probe", listener.local_addr().unwrap());
        let router = app.router();
        tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        (app, url)
    }

    async fn post(url: &str, token: Option<&str>, body: Value) -> (u16, Value) {
        let mut request = reqwest::Client::new().post(url).json(&body);
        if let Some(token) = token {
            request = request.bearer_auth(token);
        }
        let response = request.send().await.unwrap();
        (response.status().as_u16(), response.json().await.unwrap())
    }

    #[test]
    fn finalize_loaded_preserves_per_request_precision_from_cold_to_loaded() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let store: Arc<dyn ContextStoreBackend> = Arc::new(NoContextStore);

        // Auto server + single request overriding to Exact stays Exact across Cold -> Loaded.
        let auto_server = load(&fixture.0, PrecisionMode::Auto);
        let mut exact_req = request(&auto_server, store.clone());
        exact_req.precision = Some(PrecisionMode::Exact);
        let mut prepared_exact = auto_server.prepare(exact_req).unwrap();
        assert_eq!(prepared_exact.lane.open.mode, PrecisionMode::Exact);
        let _auto_device = auto_server.start_device(None, Some(8 << 20), 1).unwrap();
        auto_server
            .finalize_loaded("probe", &ContextScope::Durable, store.as_ref(), &mut prepared_exact)
            .unwrap();
        assert_eq!(prepared_exact.lane.open.mode, PrecisionMode::Exact);
        assert_eq!(prepared_exact.lane.open.plan, Plan::EXACT);

        // Exact server + single request overriding to Auto/Fast preserves requested mode & plan.
        for override_mode in [PrecisionMode::Auto, PrecisionMode::Fast] {
            let exact_server = load(&fixture.0, PrecisionMode::Exact);
            let mut override_req = request(&exact_server, store.clone());
            override_req.precision = Some(override_mode);
            let mut prepared = exact_server.prepare(override_req).unwrap();
            assert_eq!(prepared.lane.open.mode, override_mode);
            let _exact_device = exact_server.start_device(None, Some(8 << 20), 1).unwrap();
            exact_server
                .finalize_loaded("probe", &ContextScope::Durable, store.as_ref(), &mut prepared)
                .unwrap();
            let (layout, width, _, dflash2_caps) = exact_server.loaded_lane().unwrap();
            let (expected_plan, _, _) = exact_server
                .lane_plan(layout, override_mode, width, &prepared.budget, true, false, false, dflash2_caps)
                .unwrap();
            assert_eq!(prepared.lane.open.mode, override_mode);
            assert_eq!(prepared.lane.open.plan, expected_plan);
        }
    }

    #[test]
    fn per_request_precision_isolates_snapshot_domains_and_probe_chain_cache() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let native = load(&fixture.0, PrecisionMode::Auto);
        let _device = native.start_device(None, Some(8 << 20), 1).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let ctx = Arc::new(NativeContextStore::open(dir.path(), false).unwrap());
        let store: Arc<dyn ContextStoreBackend> = ctx.clone();
        let scope = CacheScope::durable(ctx.cache.clone());

        let (ids, auto_canonical, auto_ragged, boundaries) = keys(&native, scope.clone());
        let auto_canonical_end = boundaries[0];
        let auto_ragged_end = boundaries[2];
        assert!(scope.store(&auto_canonical, &ids, auto_canonical_end, export(auto_canonical_end)).is_some());
        assert!(
            scope
                .store_ragged(&auto_canonical, &auto_ragged, auto_canonical_end, &ids, auto_ragged_end, export(auto_ragged_end))
                .is_some()
        );
        settle(&ctx.cache);

        let mut auto_req = request(&native, store.clone());
        auto_req.precision = Some(PrecisionMode::Auto);
        let mut exact_req = request(&native, store.clone());
        exact_req.precision = Some(PrecisionMode::Exact);

        // probe_cache respects per-request precision: Auto sees ragged end, Exact does not.
        assert_eq!(
            native.probe_cache(&auto_req).unwrap(),
            CacheProbe::estimated(ids.len() as u64, auto_ragged_end as u64)
        );
        assert_eq!(
            native.probe_cache(&exact_req).unwrap(),
            CacheProbe::estimated(ids.len() as u64, 0)
        );

        // prepare_retained + finalize_loaded keeps Exact isolated from Auto/ragged snapshots.
        let mut prep_auto = native.prepare_retained(&auto_req).unwrap();
        native
            .finalize_loaded("probe", &ContextScope::Durable, store.as_ref(), &mut prep_auto)
            .unwrap();
        assert_eq!(
            prep_auto.lane.open.snapshots.as_ref().unwrap().plan.as_ref().map(|(p, _)| p.end),
            Some(auto_ragged_end)
        );

        let mut prep_exact = native.prepare_retained(&exact_req).unwrap();
        native
            .finalize_loaded("probe", &ContextScope::Durable, store.as_ref(), &mut prep_exact)
            .unwrap();
        assert_eq!(prep_exact.lane.open.mode, PrecisionMode::Exact);
        assert_eq!(prep_exact.lane.open.plan, Plan::EXACT);
        assert!(prep_exact.lane.open.snapshots.as_ref().unwrap().plan.is_none());

        // CachedProbeChains.mode mismatch must invalidate the cached entry during finalize_loaded
        // even when plan, mtp, domains, prompt_len and prompt_fingerprint are all identical.
        let exact_snapshots = prep_exact.lane.open.snapshots.as_ref().unwrap();
        let exact_canonical = exact_snapshots.canonical.clone();
        let exact_ragged = exact_snapshots.ragged.clone();
        let exact_mtp = prep_exact.lane.open.mtp;
        let mut alt_ids = ids.clone();
        for tok in alt_ids.iter_mut().take(32) {
            *tok = tok.wrapping_add(1);
        }
        assert!(scope.store(&exact_canonical, &alt_ids, boundaries[0], export(boundaries[0])).is_some());
        settle(&ctx.cache);
        let mut poisoned_chain = BlockChain::default();
        assert!(
            scope
                .probe_with_chain(&exact_canonical, &mut poisoned_chain, &alt_ids, &boundaries)
                .is_some()
        );

        let mut mutated = native.prepare_retained(&exact_req).unwrap();
        let key = mutated.lane.open.prompt.as_ptr() as usize;
        {
            let mut cache = native.probe_cache.lock().unwrap();
            let entry = cache.entries.get_mut(&key).expect("cached probe entry");
            entry.mode = PrecisionMode::Auto;
            entry.plan = Plan::EXACT;
            entry.mtp = exact_mtp;
            entry.canonical = exact_canonical;
            entry.ragged = exact_ragged;
            entry.canonical_chain = poisoned_chain;
        }
        native
            .finalize_loaded("probe", &ContextScope::Durable, store.as_ref(), &mut mutated)
            .unwrap();
        assert!(native.probe_cache.lock().unwrap().entries.is_empty());
        assert_eq!(mutated.lane.open.mode, PrecisionMode::Exact);
        assert_eq!(mutated.lane.open.plan, Plan::EXACT);
        assert!(
            mutated.lane.open.snapshots.as_ref().unwrap().plan.is_none(),
            "entry.mode == mode must reject a cached Auto chain when finalizing Exact with Plan::EXACT"
        );
    }

    #[test]
    fn cache_probe_matches_ready_plan() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        // Boundary indexes of a stored canonical and ragged snapshot.
        let cases = [(None, None), (Some(1), None), (Some(0), Some(2)), (None, Some(1)), (Some(2), Some(0))];
        for precision in [PrecisionMode::Exact, PrecisionMode::Auto] {
            let native = load(&fixture.0, precision);
            let _device = native.start_device(None, Some(8 << 20), 1).unwrap();
            for (canonical_at, ragged_at) in cases {
                let dir = tempfile::tempdir().unwrap();
                let ctx = Arc::new(NativeContextStore::open(dir.path(), false).unwrap());
                let scope = CacheScope::durable(ctx.cache.clone());
                let (ids, canonical, ragged, boundaries) = keys(&native, scope.clone());
                let canonical_end = canonical_at.map(|at: usize| boundaries[at]);
                let ragged_end = ragged_at.map(|at: usize| boundaries[at]);
                if let Some(end) = canonical_end {
                    assert!(scope.store(&canonical, &ids, end, export(end)).is_some());
                }
                if let Some(end) = ragged_end {
                    let prefix = canonical_end.filter(|&prefix| prefix < end).unwrap_or(0);
                    assert!(scope.store_ragged(&canonical, &ragged, prefix, &ids, end, export(end)).is_some());
                }
                settle(&ctx.cache);
                let store: Arc<dyn ContextStoreBackend> = ctx.clone();
                let expected = match precision {
                    PrecisionMode::Exact => canonical_end,
                    _ => canonical_end.max(ragged_end),
                }.unwrap_or(0) as u64;
                let case = format!("{precision:?} canonical {canonical_end:?} ragged {ragged_end:?}");
                let probe = native.probe_cache(&request(&native, store.clone())).unwrap();
                assert_eq!(probe, CacheProbe::estimated(ids.len() as u64, expected), "{case}");
                assert_eq!(ready_reuse(&native, &ContextScope::Durable, store.as_ref()), expected, "{case}");
            }
        }
    }

    #[test]
    fn prepare_retained_protects_prefix_across_memory_reclaim_and_reuses_chains_in_finalize_loaded() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let native = load(&fixture.0, PrecisionMode::Auto);
        let _device = native.start_device(None, Some(8 << 20), 1).unwrap();
        let ctx = Arc::new(MemoryContextStore::isolated(1 << 26));
        let store: Arc<dyn ContextStoreBackend> = ctx.clone();
        let scope = store.session_scope(&ContextScope::Durable).unwrap();

        let make_prompt = |offset: usize| {
            (0..1100)
                .map(|i| format!("token{}", 9 + (i + offset) % 200))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let make_req = |text: String| TextRequest {
            scope: ContextScope::Durable,
            context_store: store.clone(),
            id: "reclaim-probe".into(),
            model: native.models().remove(0),
            input: json!(text),
            instructions: None,
            reasoning: Value::Null,
            history: Vec::new(),
            tools: Vec::new(),
            tool_choice: json!("auto"),
            parallel_tool_calls: true,
            sampling: SamplingSpec { max_output_tokens: Some(8), ..Default::default() },
            precision: None,
            generate: true,
        };

        let req_a = make_req(make_prompt(0));
        let req_b = make_req(make_prompt(17));
        let prep_a = native.prepare(req_a.clone()).unwrap();
        let prep_b = native.prepare(req_b.clone()).unwrap();
        let ids_a = prep_a.lane.open.prompt.clone();
        let ids_b = prep_b.lane.open.prompt.clone();
        let canonical = prep_a.lane.open.snapshots.as_ref().unwrap().canonical.clone();
        let (layout, _, _, _) = native.loaded_lane().unwrap();
        let boundaries_a = layout.prefill_boundaries(ids_a.len());
        let boundaries_b = layout.prefill_boundaries(ids_b.len());
        let end_a = boundaries_a[1];
        let end_b = boundaries_b[1];
        drop(prep_a);
        drop(prep_b);

        // Store older session A first, then newer session B so A starts as the LRU victim.
        assert!(scope.store(&canonical, &ids_a, end_a, export(end_a)).is_some());
        let bytes_one = ctx.store().stats().bytes;
        assert!(bytes_one > 0);
        assert!(scope.store(&canonical, &ids_b, end_b, export(end_b)).is_some());
        assert!(ctx.store().stats().bytes >= bytes_one * 2);

        // Phase A refreshes A's MRU ahead of B and caches the derived BlockChain for Phase C.
        let mut retained_a = native.prepare_retained(&req_a).unwrap();
        assert_eq!(
            retained_a.lane.open.snapshots.as_ref().unwrap().plan.as_ref().unwrap().0.end,
            end_a,
        );
        assert_eq!(native.probe_cache.lock().unwrap().entries.len(), 1);

        // Admission pressure reclaims one snapshot's worth of memory: B is evicted, A survives.
        let reclaimed = ctx.store().reclaim(bytes_one);
        assert!(reclaimed >= bytes_one);
        assert!(scope.probe(&canonical, &ids_b, &boundaries_b).is_none());

        // Phase C consumes the cached BlockChain without rehashing and still binds A's prefix.
        native.finalize_loaded("probe", &ContextScope::Durable, store.as_ref(), &mut retained_a).unwrap();
        assert!(native.probe_cache.lock().unwrap().entries.is_empty());
        let final_end = retained_a.lane.open.snapshots.unwrap().plan.map_or(0, |(plan, _)| plan.end);
        assert_eq!(final_end, end_a);
    }

    #[test]
    fn finalize_loaded_recomputes_when_prompt_mutated_in_place() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let native = load(&fixture.0, PrecisionMode::Auto);
        let _device = native.start_device(None, Some(8 << 20), 1).unwrap();
        let ctx = Arc::new(MemoryContextStore::isolated(1 << 26));
        let store: Arc<dyn ContextStoreBackend> = ctx.clone();
        let scope = store.session_scope(&ContextScope::Durable).unwrap();

        let make_req = |text: String| TextRequest {
            scope: ContextScope::Durable,
            context_store: store.clone(),
            id: "mutate-probe".into(),
            model: native.models().remove(0),
            input: json!(text),
            instructions: None,
            reasoning: Value::Null,
            history: Vec::new(),
            tools: Vec::new(),
            tool_choice: json!("auto"),
            parallel_tool_calls: true,
            sampling: SamplingSpec { max_output_tokens: Some(8), ..Default::default() },
            precision: None,
            generate: true,
        };
        let req_a = make_req(prompt());
        let prep_a = native.prepare(req_a.clone()).unwrap();
        let ids_a = prep_a.lane.open.prompt.clone();
        let canonical = prep_a.lane.open.snapshots.as_ref().unwrap().canonical.clone();
        let (layout, _, _, _) = native.loaded_lane().unwrap();
        let boundaries = layout.prefill_boundaries(ids_a.len());
        let end = boundaries[1];
        drop(prep_a);

        // Build an alternate prompt of identical length with distinct tokens in block 0.
        let mut ids_b = ids_a.clone();
        for token in ids_b.iter_mut().take(32) {
            *token = token.wrapping_add(1);
        }
        assert_ne!(ids_a, ids_b);
        let tip_a = scope.store(&canonical, &ids_a, end, export(end)).unwrap();
        let tip_b = scope.store(&canonical, &ids_b, end, export(end)).unwrap();
        assert_ne!(tip_a, tip_b);

        let mut retained = native.prepare_retained(&req_a).unwrap();
        let orig_ptr = retained.lane.open.prompt.as_ptr();
        assert_eq!(retained.lane.open.snapshots.as_ref().unwrap().plan.as_ref().unwrap().0.tip, tip_a);

        // Mutate prompt tokens in place without reallocating so pointer and length are unchanged.
        retained.lane.open.prompt.copy_from_slice(&ids_b);
        assert_eq!(retained.lane.open.prompt.as_ptr(), orig_ptr);

        native.finalize_loaded("probe", &ContextScope::Durable, store.as_ref(), &mut retained).unwrap();
        let final_plan = retained.lane.open.snapshots.unwrap().plan.unwrap().0;
        assert_eq!(final_plan.end, end);
        assert_eq!(final_plan.tip, tip_b);
    }

    #[test]
    fn finalize_loaded_downgrades_required_qsa_paging_when_scope_cannot_persist() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let native = load(&fixture.0, PrecisionMode::Auto);
        let _device = native.start_device(None, Some(8 << 20), 1).unwrap();
        let store: Arc<dyn ContextStoreBackend> = Arc::new(NoContextStore);
        let req = TextRequest {
            scope: ContextScope::Durable,
            context_store: store.clone(),
            id: "phase-c-downgrade".into(),
            model: native.models().remove(0),
            input: json!(prompt()),
            instructions: None,
            reasoning: Value::Null,
            history: Vec::new(),
            tools: Vec::new(),
            tool_choice: json!("auto"),
            parallel_tool_calls: true,
            sampling: SamplingSpec { max_output_tokens: Some(8), ..Default::default() },
            precision: None,
            generate: true,
        };
        let mut prepared = native.prepare(req).unwrap();
        // Simulate Phase A having bound QsaPagedBudget + Required before losing persistable scope.
        prepared.budget.qsa_paged = Some(QsaPagedBudget {
            geometry: load_policy::QsaPagedLaneMemory {
                base: 64 << 20,
                full_layers: 10,
                kv_per_layer_per_token: 2048,
                index_per_layer_per_token: 192,
                with_mtp: true,
            },
            pool_pages: 640,
            prompt_tokens: 131_072,
        });
        prepared.lane.open.qsa_paging = QsaPagingPolicy::Required { pages: 640 };

        native
            .finalize_loaded("probe", &ContextScope::Durable, store.as_ref(), &mut prepared)
            .unwrap();
        assert!(
            prepared.budget.qsa_paged.is_none(),
            "finalize_loaded must clear qsa_paged when scope cannot persist cold blocks"
        );
        assert_eq!(prepared.lane.open.qsa_paging, QsaPagingPolicy::Disabled);
    }

    #[tokio::test]
    async fn cache_probe_cold_has_no_side_effects() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock_async().await;
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let native = Arc::new(load(&fixture.0, PrecisionMode::Auto));
        let dir = tempfile::tempdir().unwrap();
        let kv = dir.path().join("kv");
        let ctx = Arc::new(NativeContextStore::open(&kv, false).unwrap());
        let (app, url) = serve(native.clone(), ctx.clone(), dir.path()).await;
        let turn = Turn {
            input: json!([{"type":"message", "role":"user", "content":"token10"}]),
            output: vec![json!({"type":"function_call", "call_id":"lookup-1", "name":"lookup", "arguments":"{}"})],
            replay: Vec::new(),
            tip: None,
        };
        let stored = StoredTurn { model: "probe".into(), parent: None, weights_digest: None, turn };
        app.store.put_turn("resp_parent".into(), stored, json!({"id":"resp_parent"}), Duration::from_secs(60), 1 << 20)
            .await.unwrap();
        let rows = || {
            let db = rusqlite::Connection::open(dir.path().join("probe.db")).unwrap();
            let mut query = db.prepare("SELECT id, last_access, expires FROM responses ORDER BY id").unwrap();
            query.query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?, row.get::<_, i64>(2)?)))
                .unwrap().collect::<std::result::Result<Vec<_>, _>>().unwrap()
        };
        let files = || {
            let mut files: Vec<_> = std::fs::read_dir(&kv).unwrap().map(|entry| {
                let entry = entry.unwrap();
                let meta = entry.metadata().unwrap();
                (entry.file_name(), meta.len(), meta.modified().unwrap())
            }).collect();
            files.sort();
            files
        };
        let state = || (
            rows(),
            files(),
            ctx.ephemeral.lock().unwrap().len(),
            native.loaded.read().map(|loaded| (loaded.0, loaded.1.is_some())).unwrap(),
            app.device.ticks(),
            app.device.active_lanes(),
            app.preparations.available_permits(),
            app.probes.available_permits(),
        );
        let before = state();
        assert!(!before.3.1, "the model starts cold");

        let body = json!({"api":"responses", "request":{
            "model":"probe", "previous_response_id":"resp_parent", "max_output_tokens":8,
            "input":[{"type":"function_call_output", "call_id":"lookup-1", "output":"token12"}],
            "tools":[{"type":"function", "name":"lookup", "parameters":{"type":"object", "properties":{}}}],
        }});
        let (status, probe) = post(&url, Some(TOKEN), body).await;
        assert_eq!(status, 200, "{probe}");
        assert_eq!(probe["status"], "unknown");
        assert!(probe["input_tokens"].as_u64().is_some_and(|tokens| tokens > 0), "{probe}");
        assert!(probe["reusable_tokens"].is_null());
        assert!(before == state(), "a cold probe changed the server state");

        // A real request reads the same chain as a use, so the history check above can fail.
        app.store.chain("resp_parent".into(), "probe".into(), None, 1 << 20, HistoryAccess::Use).await.unwrap();
        assert_ne!(rows(), before.0);
    }

    #[tokio::test]
    async fn cache_probe_scope_isolation() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock_async().await;
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let native = Arc::new(load(&fixture.0, PrecisionMode::Exact));
        let _device = native.start_device(None, Some(8 << 20), 1).unwrap();
        let dir = tempfile::tempdir().unwrap();
        // Temporary scopes spill to encrypted files, so a connection can store a snapshot.
        let ctx = Arc::new(NativeContextStore::open(&dir.path().join("kv"), true).unwrap());
        // A connection stores a snapshot in its own temporary scope.
        let connection = ContextScope::Ephemeral("connection".into());
        let ContextScope::Ephemeral(id) = &connection else { unreachable!() };
        let temporary = CacheScope::ephemeral(ctx.cache.clone(), ctx.scope_ephemeral(id).unwrap());
        let (ids, canonical, _, boundaries) = keys(&native, temporary.clone());
        assert!(temporary.store(&canonical, &ids, boundaries[1], export(boundaries[1])).is_some());
        settle(&ctx.cache);
        assert_eq!(ready_reuse(&native, &connection, ctx.as_ref()), boundaries[1] as u64);

        let (_app, url) = serve(native.clone(), ctx.clone(), dir.path()).await;
        let responses = |store: bool| json!({"api":"responses", "request":{
            "model":"probe", "input":prompt(), "max_output_tokens":8, "store":store,
        }});
        let chat = json!({"api":"chat_completions", "request":{
            "model":"probe", "messages":[{"role":"user", "content":prompt()}], "max_tokens":8,
        }});
        let estimated = |reusable: usize| json!({
            "status":"estimated", "input_tokens":ids.len(), "reusable_tokens":reusable,
        });
        // An HTTP probe sees only durable records, never another connection's temporary ones.
        for store in [true, false] {
            assert_eq!(post(&url, Some(TOKEN), responses(store)).await, (200, estimated(0)));
        }
        assert_eq!(ctx.ephemeral.lock().unwrap().keys().collect::<Vec<_>>(), [id]);

        let durable = CacheScope::durable(ctx.cache.clone());
        assert!(durable.store(&canonical, &ids, boundaries[0], export(boundaries[0])).is_some());
        settle(&ctx.cache);
        for body in [responses(true), responses(false), chat] {
            let (status, probe) = post(&url, Some(TOKEN), body).await;
            assert_eq!(status, 200, "{probe}");
            assert_eq!(probe["status"], "estimated");
            assert_eq!(probe["reusable_tokens"], boundaries[0]);
        }
        assert_eq!(ready_reuse(&native, &ContextScope::Durable, ctx.as_ref()), boundaries[0] as u64);

        // Authentication and history visibility match a real request.
        let (status, error) = post(&url, None, responses(true)).await;
        assert_eq!((status, &error["error"]["code"]), (401, &json!("invalid_api_key")));
        let temporary_parent = json!({"api":"responses", "request":{
            "model":"probe", "input":"token9", "store":false, "previous_response_id":"resp_temporary",
        }});
        let (status, error) = post(&url, Some(TOKEN), temporary_parent).await;
        assert_eq!((status, &error["error"]["code"]), (400, &json!("previous_response_not_found")));
    }

    /// A real request keeps its check order: a changed streamed shard fails it before it
    /// opens a temporary cache scope.
    #[test]
    fn cache_probe_keeps_real_request_check_order() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        let (fixture, offset) = deepseek41_fixture::Fixture::new();
        let native = load(&fixture.0, PrecisionMode::Exact);
        let _device = native.start_device(None, Some(8 << 20), 1).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let ctx = Arc::new(NativeContextStore::open(dir.path(), true).unwrap());
        let temporary = |id: &str| TextRequest {
            scope: ContextScope::Ephemeral(id.into()),
            ..request(&native, ctx.clone())
        };
        assert!(native.prepare(temporary("before")).is_ok());
        let mut admitted = native.prepare(request(&native, Arc::new(NoContextStore))).unwrap();
        File::options().write(true).open(fixture.0.join("engram/1.safetensors")).unwrap()
            .write_all_at(&[0x5a], offset).unwrap();
        let fault = native.prepare(temporary("after")).err().expect("a changed shard");
        assert_eq!(fault.code, "device_unavailable");
        // Phase C of an admitted request checks the weights before it opens its scope too.
        let finalizing = ContextScope::Ephemeral("finalize".into());
        let fault = native.finalize_loaded("probe", &finalizing, ctx.as_ref(), &mut admitted)
            .err().expect("a changed shard");
        assert_eq!(fault.code, "device_unavailable");
        let scopes = ctx.ephemeral.lock().unwrap();
        assert!(!scopes.contains_key("after") && !scopes.contains_key("finalize"));
    }

    /// A probe never compiles an output grammar, so it leaves the shared vocabulary unbuilt.
    #[test]
    fn cache_probe_compiles_no_output_grammar() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let native = load(&fixture.0, PrecisionMode::Exact);
        let _device = native.start_device(None, Some(8 << 20), 1).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let ctx: Arc<dyn ContextStoreBackend> = Arc::new(NativeContextStore::open(dir.path(), false).unwrap());
        let json = || {
            let mut request = request(&native, ctx.clone());
            request.sampling.contract = OutputContract::JsonObject;
            request
        };
        assert_eq!(native.probe_cache(&json()).unwrap().status, crate::backend::CacheStatus::Estimated);
        assert!(native.vocab.get().is_none());
        assert!(native.prepare(json()).is_ok());
        assert!(native.vocab.get().is_some());
    }

    /// A cancelled probe stops before its blocking part.
    #[tokio::test]
    async fn cache_probe_stops_when_cancelled() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock_async().await;
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let native = Arc::new(load(&fixture.0, PrecisionMode::Exact));
        let dir = tempfile::tempdir().unwrap();
        let ctx = Arc::new(NativeContextStore::open(&dir.path().join("kv"), false).unwrap());
        let (app, url) = serve(native, ctx, dir.path()).await;
        app.abort_inflight.cancel();
        let body = json!({"api":"responses", "request":{"model":"probe", "input":prompt(), "max_output_tokens":8}});
        let (status, error) = post(&url, Some(TOKEN), body).await;
        assert_eq!((status, &error["error"]["code"]), (409, &json!("request_cancelled")));
        assert_eq!(app.probes.available_permits(), app.config.max_preparations);
    }

    /// A probe never checks streamed weight files, so it neither latches a change nor fails on
    /// one. The real request that follows still finds the change and fails.
    #[test]
    fn cache_probe_leaves_streamed_weight_checks_to_real_requests() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        let (fixture, offset) = deepseek41_fixture::Fixture::new();
        let native = load(&fixture.0, PrecisionMode::Exact);
        let _device = native.start_device(None, Some(8 << 20), 1).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let ctx: Arc<dyn ContextStoreBackend> = Arc::new(NativeContextStore::open(dir.path(), false).unwrap());
        assert!(native.prepare(request(&native, ctx.clone())).is_ok());
        File::options().write(true).open(fixture.0.join("engram/1.safetensors")).unwrap()
            .write_all_at(&[0x5a], offset).unwrap();
        let probe = native.probe_cache(&request(&native, ctx.clone())).unwrap();
        assert_eq!(probe.status, crate::backend::CacheStatus::Estimated);
        let fault = native.prepare(request(&native, ctx)).err().expect("a changed shard");
        assert_eq!(fault.code, "device_unavailable");
    }

    /// The step surplus raises each resident peak by one fixed amount, before and after the load,
    /// and never the wired bytes. The coordinator keeps it when it refreshes the host cache.
    #[test]
    fn deepseek_step_surplus_is_charged_once_to_every_resident_peak() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        const SURPLUS: u64 = 3 << 20;
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let plain = load(&fixture.0, PrecisionMode::Exact);
        assert_eq!(plain.deepseek41_step_surplus_bytes, 0);
        let mut native = load(&fixture.0, PrecisionMode::Exact);
        native.deepseek41_step_surplus_bytes = SURPLUS;
        let memory = |native: &NativeText| {
            [native.resident_memory(), native.minimum_resident_memory(), native.startup_preflight_memory()]
        };
        let check = |with: &NativeText, without: &NativeText| {
            for (with, without) in memory(with).into_iter().zip(memory(without)) {
                assert_eq!((with.wired, with.peak), (without.wired, without.peak + SURPLUS));
            }
        };
        check(&native, &plain);
        let plain_device = plain.start_device(None, Some(8 << 20), 4).unwrap();
        let (plain_limit, _) = plain_device.host_cache_memory().unwrap();
        let native = Arc::new(native);
        let device = native.start_device(None, Some(8 << 20), 4).unwrap();
        let (limit, _) = device.host_cache_memory().unwrap();
        assert_eq!(limit, plain_limit + SURPLUS);
        check(&native, &plain);
        let resident = native.resident_memory();
        assert_eq!(resident.peak, resident.wired + limit);
    }

    /// Probes have their own limit: they neither wait for real preparations nor take one, and
    /// a full probe limit rejects at once.
    #[tokio::test]
    async fn cache_probe_runs_beside_real_preparations() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock_async().await;
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let native = Arc::new(load(&fixture.0, PrecisionMode::Exact));
        let _device = native.start_device(None, Some(8 << 20), 1).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let ctx = Arc::new(NativeContextStore::open(&dir.path().join("kv"), false).unwrap());
        let device = Coordinator::new(
            DualGateBudget::for_host_memory(64 << 30),
            Duration::from_secs(1),
            || 64 << 30,
        ).unwrap();
        let config = Config { max_preparations: 1, ..Config::default() };
        let (app, url) = serve_with(native.clone(), ctx, dir.path(), device, config).await;
        let body = json!({"api":"responses", "request":{"model":"probe", "input":prompt(), "max_output_tokens":8}});

        let preparing = app.preparations.clone().try_acquire_owned().unwrap();
        let probe = tokio::time::timeout(Duration::from_secs(10), post(&url, Some(TOKEN), body.clone())).await
            .expect("a probe waited for a real preparation");
        assert_eq!(probe.0, 200, "{}", probe.1);
        drop(preparing);

        let probing = app.probes.clone().try_acquire_owned().unwrap();
        let (status, error) = tokio::time::timeout(Duration::from_secs(10), post(&url, Some(TOKEN), body)).await
            .expect("a full probe limit must reject at once");
        assert_eq!((status, &error["error"]["code"]), (429, &json!("queue_full")));
        assert!(app.preparations.clone().try_acquire_owned().is_ok());
        drop(probing);
    }

    /// A probe of a real captured snapshot equals the reuse a later request reports, and an
    /// unreadable snapshot that is still indexed makes that request fall back to zero.
    #[tokio::test]
    async fn cache_probe_matches_captured_reuse_and_falls_back() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock_async().await;
        use crate::coordinator::TextOptions;

        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let native = Arc::new(load(&fixture.0, PrecisionMode::Exact));
        let dir = tempfile::tempdir().unwrap();
        let kv = dir.path().join("kv");
        let ctx = Arc::new(NativeContextStore::open(&kv, false).unwrap());
        let init = native.clone();
        let device = Coordinator::with_text(
            DualGateBudget {
                metal_cap_bytes: 512 << 30,
                policy_cap_bytes: 512 << 30,
                os_reserve_bytes: 0,
                max_active_lanes: 4,
            },
            Duration::from_millis(200),
            || 512 << 30,
            native.resident_memory(),
            native.minimum_resident_memory(),
            TextOptions { stall_limit: Duration::from_secs(30) },
            move || init.start_device(None, Some(8 << 20), 4),
        ).unwrap();
        let (_app, url) = serve_with(native.clone(), ctx.clone(), dir.path(), device, Config::default()).await;
        let respond = |url: String| async move {
            let url = url.replace("/vf/v1/cache/probe", "/v1/responses");
            let (status, response) = post(&url, Some(TOKEN), json!({
                "model":"probe", "input":prompt(), "max_output_tokens":1,
            })).await;
            assert_eq!(status, 200, "{response}");
            response["usage"]["input_tokens_details"]["cached_tokens"].as_u64().unwrap()
        };
        let probe = |url: String| async move {
            let (status, probe) = post(&url, Some(TOKEN), json!({"api":"responses", "request":{
                "model":"probe", "input":prompt(), "max_output_tokens":1,
            }})).await;
            assert_eq!(status, 200, "{probe}");
            assert_eq!(probe["status"], "estimated");
            probe["reusable_tokens"].as_u64().unwrap()
        };

        assert_eq!(respond(url.clone()).await, 0);
        settle(&ctx.cache);
        let estimate = probe(url.clone()).await;
        assert!(estimate > 0);
        assert_eq!(respond(url.clone()).await, estimate);

        // Damage every stored record but keep the index: the probe still finds the snapshot,
        // and the request that reads it restores nothing.
        settle(&ctx.cache);
        for entry in std::fs::read_dir(&kv).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|ext| ext != "seg") {
                continue;
            }
            let file = File::options().write(true).open(&path).unwrap();
            let len = file.metadata().unwrap().len().min(64 << 20);
            let page = vesperforge::context_store::segment::PAGE_BYTES as u64;
            for at in (page..len).step_by(page as usize) {
                file.write_all_at(&[0xa5], at).unwrap();
            }
        }
        assert_eq!(probe(url.clone()).await, estimate);
        assert_eq!(respond(url).await, 0);
    }
}

#[cfg(test)]
mod multimodal_tests {
    use super::*;
    use vesperforge::vision::VisionSpec;

    fn make_qwen_vision_spec(tag: &str) -> VisionSpec {
        let dir = std::env::temp_dir().join(format!(
            "vf-serve-mm-spec-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen4_moe","vision_config":{"depth":27,"hidden_size":1152,"intermediate_size":4304,"num_heads":16,"out_hidden_size":2048}}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("preprocessor_config.json"),
            r#"{"patch_size":16,"temporal_patch_size":2,"merge_size":2,"size":{"shortest_edge":1024,"longest_edge":262144},"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"vision_tower.patch_embed.proj.weight":"s1.safetensors"}}"#,
        )
        .unwrap();
        let spec = VisionSpec::load(&dir).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        spec
    }

    #[test]
    fn multimodal_guardrails_and_cache_dedup() {
        let spec = make_qwen_vision_spec("guardrails");
        let gate = ImageDecodeGate::new(2, 16 * 1024 * 1024);
        let cache = Mutex::new(DecodedInputCache::new(8));
        // Minimal valid 1x1 red PNG.
        let png_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

        // 1. Model without VisionSpec returns 400 invalid_request_error (not 501).
        {
            let mut collector = MediaCollector::new(None, &gate, &cache);
            let mut out = Vec::new();
            let err = append_history_items_with_media(
                &json!([{"role":"user","content":[{"type":"input_image","image_url":png_url}]}]),
                &mut out,
                &mut collector,
            )
            .unwrap_err();
            assert_eq!(err.code, "invalid_request");
        }

        // 2. System message with image returns 400 invalid_request_error.
        {
            let mut collector = MediaCollector::new(Some(&spec), &gate, &cache);
            let mut out = Vec::new();
            let err = append_history_items_with_media(
                &json!([{"role":"system","content":[{"type":"input_image","image_url":png_url}]}]),
                &mut out,
                &mut collector,
            )
            .unwrap_err();
            assert_eq!(err.code, "invalid_request");
        }

        // 3. Remote http/https URL rejected with 400 invalid_request_error.
        {
            let mut collector = MediaCollector::new(Some(&spec), &gate, &cache);
            let mut out = Vec::new();
            let err = append_history_items_with_media(
                &json!([{"role":"user","content":[{"type":"input_image","image_url":"https://example.com/a.png"}]}]),
                &mut out,
                &mut collector,
            )
            .unwrap_err();
            assert_eq!(err.code, "invalid_request");
        }

        // 4. Pure-text request containing literal <|image_pad|> succeeds without 400 drift.
        {
            let mut collector = MediaCollector::new(Some(&spec), &gate, &cache);
            let mut out = Vec::new();
            append_history_items_with_media(
                &json!([{"role":"user","content":"reading source <|image_pad|> ok"}]),
                &mut out,
                &mut collector,
            )
            .unwrap();
            assert!(collector.images.is_empty());
        }

        // 4b. Non-string detail returns 400 invalid_request.
        {
            let mut collector = MediaCollector::new(Some(&spec), &gate, &cache);
            let mut out = Vec::new();
            let err = append_history_items_with_media(
                &json!([{"role":"user","content":[{"type":"input_image","image_url":png_url,"detail":123}]}]),
                &mut out,
                &mut collector,
            )
            .unwrap_err();
            assert_eq!(err.code, "invalid_request");
        }

        // 5. Valid inline PNG in user + tool result decodes once and populates structured parts.
        {
            let mut collector = MediaCollector::new(Some(&spec), &gate, &cache);
            let mut out = Vec::new();
            append_history_items_with_media(
                &json!([
                    {"role":"user","content":[{"type":"input_text","text":"look"},{"type":"input_image","image_url":png_url,"detail":"low"}]},
                    {"type":"function_call","call_id":"call_1","name":"snap","arguments":"{}"},
                    {"type":"function_call_output","call_id":"call_1","output":[{"type":"input_text","text":"screen"},{"type":"input_image","image_url":png_url,"detail":"low"}]}
                ]),
                &mut out,
                &mut collector,
            )
            .unwrap();
            assert_eq!(collector.images.len(), 2);
            assert_eq!(collector.images[0].sha256, collector.images[1].sha256);
            assert!(collector.images[0].rows >= 1 && collector.images[0].rows <= MAX_IMAGE_TOKENS_LOW);
            assert!(matches!(out[0], HistoryItem::UserParts(_)));
            assert!(matches!(out[2], HistoryItem::ToolResultParts { .. }));
        }
    }

    #[test]
    fn responses_rejects_input_audio_with_bad_request_across_roles() {
        let spec = make_qwen_vision_spec("audio-reject");
        let gate = ImageDecodeGate::new(2, 16 * 1024 * 1024);
        let cache = Mutex::new(DecodedInputCache::new(4));
        let audio_part = json!({"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}});

        let cases = [
            json!([{"role": "user", "content": [audio_part]}]),
            json!([{"role": "system", "content": [audio_part]}]),
            json!([{"role": "developer", "content": [audio_part]}]),
            json!([{"role": "assistant", "content": [audio_part]}]),
            json!([
                {"type": "function_call", "call_id": "call_1", "name": "rec", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": [audio_part]}
            ]),
        ];
        for input in &cases {
            for vision in [None, Some(&spec)] {
                let mut collector = MediaCollector::new(vision, &gate, &cache);
                let mut out = Vec::new();
                let err = append_history_items_with_media(input, &mut out, &mut collector).unwrap_err();
                assert_eq!(err.status(), axum::http::StatusCode::BAD_REQUEST);
                assert_eq!(err.code, "invalid_request");
                assert_eq!(err.message, "Audio input is not supported by this checkpoint");
            }
        }
        // Plain text_parts / messages path (non-dialect checkpoints) also returns 400, not 501.
        for role in ["user", "system", "developer", "assistant"] {
            let mut out = Vec::new();
            let err = messages(&json!([{"role": role, "content": [audio_part]}]), &mut out).unwrap_err();
            assert_eq!(err.status(), axum::http::StatusCode::BAD_REQUEST);
            assert_eq!(err.code, "invalid_request");
            assert_eq!(err.message, "Audio input is not supported by this checkpoint");
        }
    }

    #[test]
    fn video_frame_guardrails_cache_dedup_and_block_diagonal_scratch() {
        let spec = make_qwen_vision_spec("video-guardrails");
        let gate = ImageDecodeGate::new(2, 16 * 1024 * 1024);
        let cache = Mutex::new(DecodedInputCache::new(8));
        // Minimal valid 1x1 red PNG and 2x1 PNG (mismatched dimensions).
        let png_1x1 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        let png_2x1 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAAD0lEQVR4nGP4z8DAwMDAwAABAAH/aW7RAAAAAElFTkSuQmCC";

        // 1. Model without VisionSpec returns 400 invalid_request.
        {
            let mut collector = MediaCollector::new(None, &gate, &cache);
            let mut out = Vec::new();
            let err = append_history_items_with_media(
                &json!([{"role":"user","content":[{"type":"input_video","frames":[png_1x1, png_1x1]}]}]),
                &mut out,
                &mut collector,
            )
            .unwrap_err();
            assert_eq!(err.status(), axum::http::StatusCode::BAD_REQUEST);
            assert_eq!(err.code, "invalid_request");
        }

        // 2. System, developer, and assistant video inputs return 400 invalid_request.
        for role in ["system", "developer", "assistant"] {
            let mut collector = MediaCollector::new(Some(&spec), &gate, &cache);
            let mut out = Vec::new();
            let err = append_history_items_with_media(
                &json!([{"role":role,"content":[{"type":"input_video","frames":[png_1x1]}]}]),
                &mut out,
                &mut collector,
            )
            .unwrap_err();
            assert_eq!(err.status(), axum::http::StatusCode::BAD_REQUEST);
            assert_eq!(err.code, "invalid_request");
        }

        // 3. Empty frames, > 32 frames, remote URLs, invalid detail/fps, and mismatched frame dims return 400.
        let too_many: Vec<&str> = vec![png_1x1; MAX_VIDEO_FRAMES + 1];
        for bad_part in [
            json!({"type":"input_video","frames":[]}),
            json!({"type":"input_video","frames":too_many}),
            json!({"type":"input_video","frames":["https://example.com/frame.png"]}),
            json!({"type":"input_video","frames":[png_1x1],"detail":42}),
            json!({"type":"input_video","frames":[png_1x1],"fps":0.0}),
            json!({"type":"input_video","frames":[png_1x1],"fps":-5.0}),
            json!({"type":"input_video","frames":[png_1x1],"fps":"fast"}),
            json!({"type":"input_video","frames":[png_1x1, png_2x1]}),
        ] {
            let mut collector = MediaCollector::new(Some(&spec), &gate, &cache);
            let mut out = Vec::new();
            let err = append_history_items_with_media(
                &json!([{"role":"user","content":[bad_part]}]),
                &mut out,
                &mut collector,
            )
            .unwrap_err();
            assert_eq!(err.status(), axum::http::StatusCode::BAD_REQUEST);
            assert_eq!(err.code, "invalid_request");
        }

        // 4. Valid odd (3 frames -> grid_t=2, default fps=24) video in user + tool with timestamps.
        {
            let mut collector = MediaCollector::new(Some(&spec), &gate, &cache);
            let mut out = Vec::new();
            append_history_items_with_media(
                &json!([
                    {"role":"user","content":[{"type":"input_text","text":"watch"},{"type":"input_video","frames":[png_1x1, png_1x1, png_1x1],"detail":"low"}]},
                    {"type":"function_call","call_id":"call_v","name":"clip","arguments":"{}"},
                    {"type":"function_call_output","call_id":"call_v","output":[{"type":"input_video","frames":[png_1x1, png_1x1, png_1x1],"detail":"low","fps":2.0}]}
                ]),
                &mut out,
                &mut collector,
            )
            .unwrap();
            assert_eq!(collector.images.len(), 2);
            assert!(collector.images[0].is_video);
            assert_eq!(collector.images[0].grid_thw[0], 2);
            assert_eq!(collector.images[0].sha256, collector.images[1].sha256);
            match &out[0] {
                HistoryItem::UserParts(parts) => match &parts[1] {
                    ContentPart::Video { timestamps, .. } => {
                        assert_eq!(timestamps, &["<0.0 seconds>", "<0.1 seconds>"]);
                    }
                    other => panic!("expected Video part, got {other:?}"),
                },
                other => panic!("expected UserParts, got {other:?}"),
            }
            match &out[2] {
                HistoryItem::ToolResultParts { parts, .. } => match &parts[0] {
                    ContentPart::Video { timestamps, .. } => {
                        // fps=2.0: pair 0 = (0+1)/4 = 0.25 -> 0.2s, pair 1 = (2+2)/4 = 1.0s.
                        assert_eq!(timestamps, &["<0.2 seconds>", "<1.0 seconds>"]);
                    }
                    other => panic!("expected Video part, got {other:?}"),
                },
                other => panic!("expected ToolResultParts, got {other:?}"),
            }
        }

        // 5. transient_vit_scratch_bytes scales linearly with grid_t (block-diagonal), not quadratically.
        let one_slice = MediaAttachment {
            offset: 0,
            first_row: 0,
            rows: 16,
            input: Arc::new(vesperforge::vision::DecodedImageInput {
                width: 128,
                height: 128,
                rgb: Arc::from(vec![0u8; 128 * 128 * 3]),
                sha256: [1; 32],
                grid_thw: [1, 8, 8],
                rows: 16,
                is_video: false,
            }),
        };
        let sixteen_slices = MediaAttachment {
            offset: 0,
            first_row: 0,
            rows: 16,
            input: Arc::new(vesperforge::vision::DecodedImageInput {
                width: 128,
                height: 128,
                rgb: Arc::from(vec![0u8; 128 * 128 * 3]),
                sha256: [2; 32],
                grid_thw: [16, 8, 8],
                rows: 256,
                is_video: true,
            }),
        };
        assert_eq!(
            spec.transient_vit_scratch_bytes(sixteen_slices.input.rows, sixteen_slices.input.grid_thw[0]),
            spec.transient_vit_scratch_bytes(one_slice.input.rows, one_slice.input.grid_thw[0]) * 16
        );
        // 1,280-token Qwen image keeps full quadratic attention scratch (~1.77 GB).
        assert_eq!(spec.transient_vit_scratch_bytes(1280, 1), 1_772_093_440);
    }

    #[test]
    fn native_inkling2_multimodal_modalities_guardrails_and_render_boundaries() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        let fixture = inkling2_fixture::session_fixture();
        // Extend synthetic Inkling-2 config with vision_config and <|content_image|> in tokenizer.
        let mut cfg: Value = serde_json::from_slice(&std::fs::read(fixture.0.join("config.json")).unwrap()).unwrap();
        cfg["image_token_id"] = json!(200054);
        cfg["vision_config"] = json!({
            "model_type": "inkling2_vision",
            "num_hidden_layers": 23,
            "hidden_size": 1024,
            "mlp_ratio": 4.0,
            "num_attention_heads": 16,
            "native_patch_size": 20,
            "adapter_merge_size": 2,
            "posemb_grid_size": 32,
            "projection_hidden_dim": 4096,
            "text_hidden_size": 2304,
            "layer_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "projector_bias": false
        });
        std::fs::write(fixture.0.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

        let mut tok: Value = serde_json::from_slice(&std::fs::read(fixture.0.join("tokenizer.json")).unwrap()).unwrap();
        tok["added_tokens"].as_array_mut().unwrap().push(json!({
            "id": 200016, "content": "<|content_image|>", "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false, "special": true
        }));
        tok["model"]["vocab"]["<|content_image|>"] = json!(200016);
        std::fs::write(fixture.0.join("tokenizer.json"), serde_json::to_vec(&tok).unwrap()).unwrap();

        let original_vision = vesperforge::inkling2_loader::Inkling2Manifest::inspect(&fixture.0)
            .unwrap().vision_bytes();
        let mut text = inkling2_fixture::text_tensors();
        text.add("model.visual.probe.weight".into(), &[48], "BF16", Some("BF16"));
        text.write(&fixture.0.join(inkling2_fixture::MAIN));
        fixture.json("hf_quant_config.json", &json!({
            "quant_method": "inkling2",
            "model": {"parameter_groups": text.groups()},
            "mtp": {"parameter_groups": inkling2_fixture::mtp_tensors().groups()},
        }));
        let config = TextModelConfig {
            id: "inkling2-mm-test".into(),
            checkpoint: fixture.0.clone(),
            lane_base_bytes: Some(1),
            lane_bytes_per_token: Some(1),
            lane_reserve_tokens: 16,
            precision: PrecisionMode::Exact,
            convert_target: None,
            quant_cache_dir: None, draft_model: None, draft_quant: None,
        };
        let gib = 1u64 << 30;
        let limits = || Some([64 * gib, 56 * gib, 1, 0]);
        let native = NativeText::load_with_host(config, None, None, 4, None, limits).unwrap();

        // 1. /v1/models reports ["text", "image"] (no "video"), and Inkling-2 transient scratch is linear.
        assert_eq!(native.input_modalities("inkling2-mm-test"), vec!["text", "image"]);
        let inkling_spec = native.active_vision_spec().unwrap();
        assert_eq!(
            inkling_spec.transient_vit_scratch_bytes(1280, 1),
            (1280 * 4 + 1) * 1024 * 32
        );

        // 2. Valid user image renders with exact <|content_image|> + 200054*rows + <|end_message|> boundaries.
        let png_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        let req = |input: Value| TextRequest {
            scope: ContextScope::Durable,
            context_store: Arc::new(NoContextStore),
            id: "inkling2-mm-req".into(),
            model: native.models().remove(0),
            input,
            instructions: None,
            history: Vec::new(),
            tools: Vec::new(),
            tool_choice: json!("auto"),
            parallel_tool_calls: true,
            reasoning: Value::Null,
            sampling: vesperforge::protocol::SamplingSpec::default(),
            precision: None,
            generate: true,
        };
        let input = json!([{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "describe"},
                    {"type": "input_image", "image_url": png_url}
                ]
            }]);
        let prepared = native.prepare(req(input.clone())).unwrap();
        assert_eq!(native.vision_cold_bytes, original_vision + 96);
        assert_eq!(prepared.vision_bytes, original_vision + 96);
        let rendered = native.render(&req(input)).unwrap();
        assert_eq!(rendered.media.len(), 1);
        let m = &rendered.media[0];
        assert_eq!(rendered.ids[m.offset - 1], 200016);
        assert!(rendered.ids[m.offset..m.offset + m.rows].iter().all(|&id| id == 200054));
        assert_eq!(
            rendered.ids[m.offset + m.rows],
            native.dialect.as_ref().unwrap().ids.turn_end.unwrap()
        );

        // 3. Video input is rejected with 400 invalid_request before frame decoding.
        let err = native
            .render(&req(json!([{
                "role": "user",
                "content": [{"type": "input_video", "frames": ["not-even-decoded"]}]
            }])))
            .err()
            .expect("video must be rejected on Inkling-2");
        assert_eq!(err.code, "invalid_request");

        // 4. Image in non-user/tool role (system / assistant) returns 400 invalid_request.
        for role in ["system", "assistant"] {
            let err = native
                .render(&req(json!([{
                    "role": role,
                    "content": [{"type": "input_image", "image_url": png_url}]
                }])))
                .err()
                .expect("non-user/tool image must be rejected");
            assert_eq!(err.code, "invalid_request");
        }

        // 5. Pure-text literal <|unused_200054|> succeeds without 400 drift.
        assert!(native
            .render(&req(json!([{
                "role": "user",
                "content": "reading source <|unused_200054|> ok"
            }])))
            .is_ok());
    }

    #[test]
    fn native_deepseek41_multimodal_modalities_guardrails_and_render_boundaries() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let mut cfg: Value =
            serde_json::from_slice(&std::fs::read(fixture.0.join("config.json")).unwrap()).unwrap();
        cfg["image_token_id"] = json!(250);
        cfg["text_config"]["hidden_size"] = json!(64);
        cfg["vision_config"] = json!({
            "model_type": "deepseek_v41_vision",
            "num_hidden_layers": 1,
            "hidden_size": 1024,
            "intermediate_size": 2816,
            "num_attention_heads": 16,
            "patch_size": 14,
            "downsample_ratio": 3,
            "rope_theta": 10000.0
        });
        std::fs::write(fixture.0.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

        // Write a tiny valid safetensors shard with all 5 required vision prefixes so VisionSpec and DeepSeek41Manifest verify it.
        let vision_shard = fixture.0.join("vision.safetensors");
        let vision_keys = [
            "vision.norm.weight",
            "aligner.w1.bias",
            "image_start",
            "image_newline",
            "image_end",
        ];
        {
            let mut map = serde_json::Map::new();
            let mut off = 0usize;
            for key in vision_keys {
                let end = off + 128;
                map.insert(key.into(), json!({"dtype": "BF16", "shape": [64], "data_offsets": [off, end]}));
                off = end;
            }
            let mut hdr = serde_json::to_vec(&Value::Object(map)).unwrap();
            while hdr.len() % 8 != 0 {
                hdr.push(b' ');
            }
            let mut buf = Vec::with_capacity(8 + hdr.len() + off);
            buf.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
            buf.extend_from_slice(&hdr);
            buf.resize(buf.len() + off, 0);
            std::fs::write(&vision_shard, &buf).unwrap();
        }
        let index_path = fixture.0.join("model.safetensors.index.json");
        let mut index: Value = serde_json::from_slice(&std::fs::read(&index_path).unwrap()).unwrap();
        let wmap = index["weight_map"].as_object_mut().unwrap();
        for key in vision_keys {
            wmap.insert(key.into(), json!("vision.safetensors"));
        }
        std::fs::write(&index_path, serde_json::to_vec(&index).unwrap()).unwrap();

        let config = TextModelConfig {
            id: "deepseek41-mm-test".into(),
            checkpoint: fixture.0.clone(),
            lane_base_bytes: Some(1),
            lane_bytes_per_token: Some(1),
            lane_reserve_tokens: 16,
            precision: PrecisionMode::Exact,
            convert_target: None,
            quant_cache_dir: None, draft_model: None, draft_quant: None,
        };
        let gib = 1u64 << 30;
        let limits = || Some([64 * gib, 56 * gib, 1, 0]);
        let native = NativeText::load_with_host(config, None, None, 4, None, limits).unwrap();

        // 1. /v1/models reports ["text", "image"] (no "video").
        assert_eq!(native.input_modalities("deepseek41-mm-test"), vec!["text", "image"]);

        // 2. Valid user image renders with exact image_token_id span (rows >= 4, first_row == 0).
        let png_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        let req = |input: Value| TextRequest {
            scope: ContextScope::Durable,
            context_store: Arc::new(NoContextStore),
            id: "deepseek41-mm-req".into(),
            model: native.models().remove(0),
            input,
            instructions: None,
            history: Vec::new(),
            tools: Vec::new(),
            tool_choice: json!("auto"),
            parallel_tool_calls: true,
            reasoning: Value::Null,
            sampling: vesperforge::protocol::SamplingSpec::default(),
            precision: None,
            generate: true,
        };
        let rendered = native
            .render(&req(json!([{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "describe"},
                    {"type": "input_image", "image_url": png_url}
                ]
            }])))
            .unwrap();
        assert_eq!(rendered.media.len(), 1);
        let m = &rendered.media[0];
        assert_eq!(m.first_row, 0);
        assert!(m.rows >= 4);
        assert!(rendered.ids[m.offset..m.offset + m.rows].iter().all(|&id| id == 250));
        assert_eq!(rendered.ids.iter().filter(|&&id| id == 250).count(), m.rows);

        // 3. Video and audio inputs are rejected with 400 invalid_request.
        let vid_err = native
            .render(&req(json!([{
                "role": "user",
                "content": [{"type": "input_video", "frames": ["not-even-decoded"]}]
            }])))
            .err()
            .expect("video must be rejected on DeepSeek-V4.1");
        assert_eq!(vid_err.code, "invalid_request");
        let aud_err = native
            .render(&req(json!([{
                "role": "user",
                "content": [{"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}}]
            }])))
            .err()
            .expect("audio must be rejected on DeepSeek-V4.1");
        assert_eq!(aud_err.code, "invalid_request");

        // 4. Image in non-user/tool role returns 400 invalid_request.
        for role in ["system", "assistant"] {
            let err = native
                .render(&req(json!([{
                    "role": role,
                    "content": [{"type": "input_image", "image_url": png_url}]
                }])))
                .err()
                .expect("non-user/tool image must be rejected");
            assert_eq!(err.code, "invalid_request");
        }

        // 5. Pure-text literal <｜deepseek_image｜> succeeds without 400 drift and adds no image token.
        let literal = native
            .render(&req(json!([{
                "role": "user",
                "content": "reading source <｜deepseek_image｜> ok"
            }])));
        assert!(literal.is_ok());
        assert_eq!(literal.unwrap().ids.iter().filter(|&&id| id == 250).count(), 0);
    }

    #[test]
    fn native_deepseek41_multimodal_start_device_defers_vision_cold_bytes() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        use std::io::Write;

        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let root = &fixture.0;
        let mut cfg: Value =
            serde_json::from_slice(&std::fs::read(root.join("config.json")).unwrap()).unwrap();
        cfg["image_token_id"] = json!(250);
        cfg["text_config"]["hidden_size"] = json!(64);
        cfg["vision_config"] = json!({
            "model_type": "deepseek_v41_vision",
            "num_hidden_layers": 1,
            "hidden_size": 1024,
            "intermediate_size": 2816,
            "num_attention_heads": 16,
            "patch_size": 14,
            "downsample_ratio": 3,
            "rope_theta": 10000.0
        });
        std::fs::write(root.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

        let (vh, vi, d) = (1024usize, 2816usize, 64usize);
        let specs: Vec<(&str, Vec<usize>)> = vec![
            ("vision.patch_embed.proj.weight", vec![vh, 588]),
            ("vision.patch_embed.proj.bias", vec![vh]),
            ("vision.blocks.0.norm1.weight", vec![vh]),
            ("vision.blocks.0.norm2.weight", vec![vh]),
            ("vision.blocks.0.attn.wqkv.weight", vec![vh * 3, vh]),
            ("vision.blocks.0.attn.wqkv.bias", vec![vh * 3]),
            ("vision.blocks.0.attn.wo.weight", vec![vh, vh]),
            ("vision.blocks.0.attn.wo.bias", vec![vh]),
            ("vision.blocks.0.ffn.w1.weight", vec![vi * 2, vh]),
            ("vision.blocks.0.ffn.w2.weight", vec![vh, vi]),
            ("vision.norm.weight", vec![vh]),
            ("aligner.w1.weight", vec![d, 9216]),
            ("aligner.w1.bias", vec![d]),
            ("aligner.w2.weight", vec![d, d]),
            ("aligner.w2.bias", vec![d]),
            ("image_start", vec![d]),
            ("image_newline", vec![d]),
            ("image_end", vec![d]),
        ];
        let shard = root.join("vision.safetensors");
        {
            let mut header = serde_json::Map::new();
            let mut offset = 0u64;
            for (name, shape) in &specs {
                let elems: u64 = shape.iter().map(|&x| x as u64).product();
                let end = offset + elems * 2;
                header.insert(
                    (*name).to_owned(),
                    json!({ "dtype": "BF16", "shape": shape, "data_offsets": [offset, end] }),
                );
                offset = end;
            }
            let mut hbytes = Value::Object(header).to_string().into_bytes();
            while hbytes.len() % 8 != 0 {
                hbytes.push(b' ');
            }
            let mut out =
                std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&shard).unwrap());
            out.write_all(&(hbytes.len() as u64).to_le_bytes()).unwrap();
            out.write_all(&hbytes).unwrap();
            let zeros = vec![0u8; 65536];
            let mut left = offset as usize;
            while left > 0 {
                let take = left.min(zeros.len());
                out.write_all(&zeros[..take]).unwrap();
                left -= take;
            }
            out.flush().unwrap();
        }
        let index_path = root.join("model.safetensors.index.json");
        let mut index: Value = serde_json::from_slice(&std::fs::read(&index_path).unwrap()).unwrap();
        let wmap = index["weight_map"].as_object_mut().unwrap();
        for (name, _) in &specs {
            wmap.insert((*name).to_owned(), json!("vision.safetensors"));
        }
        std::fs::write(&index_path, serde_json::to_vec(&index).unwrap()).unwrap();

        let config = TextModelConfig {
            id: "deepseek41-mm-start".into(),
            checkpoint: root.clone(),
            lane_base_bytes: Some(1),
            lane_bytes_per_token: Some(1),
            lane_reserve_tokens: 16,
            precision: PrecisionMode::Exact,
            convert_target: None,
            quant_cache_dir: None, draft_model: None, draft_quant: None,
        };
        let native = NativeText::load_with_limits(config, None, None, 1).unwrap();
        assert!(native.vision_cold_bytes > 0);
        let mut device = native.start_device(None, Some(8 << 20), 1).unwrap();
        let manifest = vesperforge::deepseek41_loader::DeepSeek41Manifest::inspect(root, false).unwrap();
        let expected_wired = manifest.woa8_candidate_bytes();
        let (mem, source) =
            <NativeText as TextEngineBackend>::resident_memory(&native, "deepseek41-mm-start");
        assert_eq!(source, "measured");
        assert_eq!(mem.wired, expected_wired);
        assert!(mem.wired <= native.checkpoint_bytes);
        assert_eq!(device.vision_resident_bytes(), 0);
        assert_eq!(native.vision_resident_bytes.load(Ordering::Acquire), 0);
        assert_eq!(native.resident_memory().wired, mem.wired);
        assert_eq!(native.input_modalities("deepseek41-mm-start"), vec!["text", "image"]);

        let request = |input| TextRequest {
            scope: ContextScope::Durable,
            context_store: Arc::new(NoContextStore),
            id: "deepseek41-mm-request".into(),
            model: native.models().remove(0),
            input,
            instructions: None,
            history: Vec::new(),
            tools: Vec::new(),
            tool_choice: json!("auto"),
            parallel_tool_calls: true,
            reasoning: Value::Null,
            sampling: vesperforge::protocol::SamplingSpec::default(),
            precision: None,
            generate: true,
        };
        let text = native.prepare(request(json!("describe"))).unwrap();
        let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        let image_request = || request(json!([{
            "role": "user",
            "content": [
                {"type": "input_text", "text": "describe"},
                {"type": "input_image", "image_url": png}
            ]
        }]));
        let mut image = native.prepare(image_request()).unwrap();
        assert_eq!(image.vision_bytes, native.vision_cold_bytes);
        assert_eq!(text.vision_bytes, 0);

        // Multimodal request asking for Fast precision must clamp to Exact + Plan::EXACT.
        let mut fast_image_req = image_request();
        fast_image_req.precision = Some(PrecisionMode::Fast);
        let mut fast_image = native.prepare(fast_image_req).unwrap();
        assert_eq!(fast_image.lane.open.mode, PrecisionMode::Exact);
        assert_eq!(fast_image.lane.open.plan, Plan::EXACT);
        native
            .finalize_loaded("deepseek41-mm-start", &ContextScope::Durable, &NoContextStore, &mut fast_image)
            .unwrap();
        assert_eq!(fast_image.lane.open.mode, PrecisionMode::Exact);
        assert_eq!(fast_image.lane.open.plan, Plan::EXACT);

        use crate::admission::{Action, AdmissionConfig, AdmissionEngine, QueueRequest};
        use crate::registry::ModelRegistry;
        use vesperforge::governor::DualGateBudget;
        let conf = crate::config::Config::parse_toml(
            "[models.deepseek41-mm-start]\npath = \"/example/deepseek\"\nkind = \"text\"\n",
        ).unwrap();
        let registry = ModelRegistry::from_config(&conf).unwrap();
        let mut spec = (**registry.specs().next().unwrap()).clone();
        spec.estimate_available = true;
        spec.full_wired_bytes = mem.wired;
        spec.min_wired_bytes = mem.wired;
        spec.full_peak_bytes = mem.peak;
        spec.min_peak_bytes = mem.peak;
        spec.load_peak_wired_bytes = mem.wired;
        spec.load_peak_bytes = mem.peak;
        let request_memory = |prepared: &PreparedText| {
            prepared.budget.memory(prepared.budget.reserve(prepared.lane.open.prompt.len() as u64)).unwrap()
        };
        let text_memory = request_memory(&text);
        let available = 1 << 30;
        let mut admission = AdmissionEngine::new(
            AdmissionConfig {
                budget: DualGateBudget {
                    metal_cap_bytes: mem.wired + text_memory.wired,
                    policy_cap_bytes: available,
                    os_reserve_bytes: 0,
                    max_active_lanes: 2,
                },
                max_queued: 2, max_queue_bytes: 1024, max_stall_ms: 1000,
                native_working_set_bytes: None,
            },
            ModelRegistry::new(vec![spec]).unwrap(),
        ).unwrap();
        admission.mark_preloaded("deepseek41-mm-start", mem.wired, mem.peak, 0, 0, 0).unwrap();
        let enqueue = |engine: &mut AdmissionEngine, lane_memory, vision_bytes| {
            engine.enqueue_with_vision(QueueRequest {
                model_id: "deepseek41-mm-start".into(), lane_memory, payload_bytes: 1, enqueued_at_ms: 0,
            }, vision_bytes, 0, 0, available)
        };
        assert!(enqueue(&mut admission, request_memory(&image), image.vision_bytes).is_err());
        assert!(matches!(enqueue(&mut admission, text_memory, 0).unwrap().1.as_slice(), [Action::Admit(_)]));
        device.open(0, text.lane.open).unwrap();
        device.close(0);
        assert_eq!(device.vision_resident_bytes(), 0);

        // A failed media open must discard the newly loaded encoder and the temporary demand.
        Arc::make_mut(&mut image.lane.open.media[0].input).rgb = Arc::from([]);
        assert!(device.open(0, image.lane.open).is_err());
        assert_eq!(device.vision_resident_bytes(), 0);
        assert_eq!(native.resident_memory(), mem);

        let image = native.prepare(image_request()).unwrap();
        device.open(0, image.lane.open).unwrap();
        device.close(0);
        let resident = device.vision_resident_bytes();
        assert!(resident > 0 && resident <= native.vision_cold_bytes);
        assert_eq!(native.resident_memory().wired, mem.wired + resident);
        assert_eq!(native.vision_resident_bytes.load(Ordering::Acquire), resident);
        let cached = native.prepare(image_request()).unwrap();
        assert_eq!(cached.vision_bytes, native.vision_cold_bytes);
        assert_eq!(device.evict_idle_vision(Duration::ZERO), resident);
        assert_eq!(native.resident_memory(), mem);
        device.open(0, cached.lane.open).unwrap();
        device.close(0);
        assert_eq!(device.vision_resident_bytes(), 0);
        assert_eq!(native.input_modalities("deepseek41-mm-start"), vec!["text", "image"]);

        let replacement = root.join("replacement");
        std::fs::copy(&shard, &replacement).unwrap();
        std::fs::rename(replacement, &shard).unwrap();
        let mut miss = native.prepare(image_request()).unwrap();
        Arc::make_mut(&mut miss.lane.open.media[0].input).sha256[0] ^= 1;
        let error = device.open(0, miss.lane.open).unwrap_err();
        assert!(error.to_string().contains("changed after checkpoint inspection"), "{error}");
        assert_eq!(device.vision_resident_bytes(), 0);
        device.open(0, native.prepare(image_request()).unwrap().lane.open).unwrap();
        assert_eq!(device.vision_resident_bytes(), 0);
        device.close(0);

    }

    #[test]
    fn tool_choice_none_preserves_tool_prompt_prefix_and_disables_tool_parsing() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        let (fixture, _) = deepseek41_fixture::Fixture::new();
        let config = TextModelConfig {
            id: "tool-choice-none-test".into(),
            checkpoint: fixture.0.clone(),
            lane_base_bytes: Some(1),
            lane_bytes_per_token: Some(1),
            lane_reserve_tokens: 16,
            precision: PrecisionMode::Exact,
            convert_target: None,
            quant_cache_dir: None, draft_model: None, draft_quant: None,
        };
        let gib = 1u64 << 30;
        let native = NativeText::load_with_host(config, None, None, 1, None, || Some([64 * gib, 56 * gib, 1, 0])).unwrap();

        let declared_tools = vec![json!({
            "type": "function",
            "name": "get_weather",
            "description": "Look up current weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        })];
        let make_req = |tools: Vec<Value>, tool_choice: Value| TextRequest {
            scope: ContextScope::Durable,
            context_store: Arc::new(NoContextStore),
            id: "tool-choice-none-req".into(),
            model: native.models().remove(0),
            input: json!("hello"),
            instructions: Some("be concise".into()),
            history: Vec::new(),
            tools,
            tool_choice,
            parallel_tool_calls: true,
            reasoning: json!(false),
            sampling: vesperforge::protocol::SamplingSpec::default(),
            precision: None,
            generate: true,
        };

        let rendered_no_tools = native.render(&make_req(Vec::new(), json!("none"))).unwrap();
        let rendered_auto = native.render(&make_req(declared_tools.clone(), json!("auto"))).unwrap();
        let rendered_none = native.render(&make_req(declared_tools.clone(), json!("none"))).unwrap();
        let rendered_none_obj = native
            .render(&make_req(declared_tools.clone(), json!({"type": "none"})))
            .unwrap();

        assert!(rendered_no_tools.tools.is_empty());
        assert!(!rendered_no_tools.tools_enabled);
        assert!(rendered_auto.tools_enabled);
        assert!(!rendered_auto.strict_tools);
        assert!(rendered_auto.ids.len() > rendered_no_tools.ids.len());

        // Prompt token IDs match token-for-token with tool_choice="auto" for KV prefix cache hits.
        assert_eq!(rendered_none.ids, rendered_auto.ids);
        assert_eq!(rendered_none_obj.ids, rendered_auto.ids);
        assert!(!rendered_none.tools_enabled);
        assert!(!rendered_none.strict_tools);
        assert!(!rendered_none_obj.tools_enabled);
        assert!(!rendered_none_obj.strict_tools);

        // No tool grammar is compiled and StreamParser does not parse tool calls when tools_enabled=false.
        let req_none = make_req(declared_tools, json!("none"));
        assert!(grammar_spec(&req_none, &rendered_none.tools, rendered_none.strict_tools, rendered_none.starts_in_reasoning)
            .unwrap()
            .is_none());
        let dialect = native.dialect.as_ref().unwrap().clone();
        let mut parser = StreamParser::new(ParserConfig {
            dialect,
            tools: rendered_none.tools.clone(),
            starts_in_reasoning: false,
            reasoning_prefix: Vec::new(),
            parallel_tool_calls: true,
            tools_enabled: rendered_none.tools_enabled,
            call_id_prefix: "call_".into(),
        });
        let raw_call = "<｜DSML｜ calls><｜DSML｜ invoke name=\"get_weather\"><｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
        let _ = parser.push(200, raw_call.as_bytes());
        let outcome = parser.finish(None, StopReason::EndTurn);
        assert!(
            outcome.tool_calls.is_empty(),
            "tool_choice=none must never parse tool calls"
        );
        assert_eq!(outcome.content, raw_call);
    }

    #[test]
    fn native_lane_plan_dflash2_covers_media_exact_and_qwen27_auto() {
        use vesperforge::precision::{ModelKind, Plan, PrecisionMode};

        let budget = budget_of(4096);
        // Media lanes always use Plan::EXACT with both MTP and DFlash2 disabled.
        assert_eq!(
            select_lane_plan(
                ModelKind::Qwen27,
                false,
                PrecisionMode::Auto,
                4,
                &budget,
                true,
                false,
                true,
                (true, true, true, false),
            )
            .unwrap(),
            (Plan::EXACT, false, false)
        );
        // Exact precision keeps Plan::EXACT for 0-ULP greedy DFlash2 verification.
        assert_eq!(
            select_lane_plan(
                ModelKind::Qwen27,
                false,
                PrecisionMode::Exact,
                4,
                &budget,
                true,
                false,
                false,
                (true, true, true, false),
            )
            .unwrap(),
            (Plan::EXACT, false, true)
        );
        // Qwen27 Auto with NAX hardware admits DFLASH2_NAX_VERIFY on greedy lanes.
        assert_eq!(
            select_lane_plan(
                ModelKind::Qwen27,
                false,
                PrecisionMode::Auto,
                4,
                &budget,
                true,
                false,
                false,
                (true, true, true, false),
            )
            .unwrap(),
            (Plan::DFLASH2_NAX_VERIFY, false, true)
        );
        // Without NAX hardware, Qwen27 Auto falls back cleanly to Plan::EXACT while keeping DFlash2.
        assert_eq!(
            select_lane_plan(
                ModelKind::Qwen27,
                false,
                PrecisionMode::Auto,
                4,
                &budget,
                true,
                false,
                false,
                (true, false, false, false),
            )
            .unwrap(),
            (Plan::EXACT, false, true)
        );
        // Non-greedy lanes keep dflash2 = false and never enable native MTP when DFlash2 is loaded.
        let (_, mtp, dflash2) = select_lane_plan(
            ModelKind::Qwen27,
            true,
            PrecisionMode::Auto,
            4,
            &budget,
            false,
            true,
            false,
            (true, true, true, false),
        )
        .unwrap();
        assert!(!mtp);
        assert!(!dflash2);
    }

    #[test]
    fn native_lane_plan_glm_uses_exact_and_respects_media() {
        use vesperforge::precision::{ModelKind, Plan, PrecisionMode};

        if vesperforge::precision::candidate_plan_override() != Ok(None) {
            return;
        }
        let budget = budget_of(65_536);
        for mode in [PrecisionMode::Auto, PrecisionMode::Fast, PrecisionMode::Exact] {
            for greedy in [true, false] {
                assert_eq!(
                    select_lane_plan(
                        ModelKind::Glm53,
                        true,
                        mode,
                        4,
                        &budget,
                        greedy,
                        false,
                        false,
                        (false, false, false, false),
                    )
                    .unwrap(),
                    (Plan::EXACT, greedy, false)
                );
            }
            assert_eq!(
                select_lane_plan(
                    ModelKind::Glm53,
                    true,
                    mode,
                    4,
                    &budget,
                    true,
                    false,
                    true,
                    (false, false, false, false),
                )
                .unwrap(),
                (Plan::EXACT, false, false)
            );
        }
    }

    #[test]
    fn arbiter_device_rejects_vision_with_a_retired_slot_and_forwards_suspend_resume() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        use vesperforge::context_store::memory::MemoryStore;
        use vesperforge::session_cache::{CacheScope, Domain};
        use vesperforge::text::{SnapshotRecord, SNAPSHOT_BLOCK};
        use vesperforge::text_engine::SuspendedDeviceState;

        struct SpyDevice {
            suspend_calls: usize,
            resume_calls: usize,
        }

        impl Device for SpyDevice {
            fn needs_vision_load(&self, open: &SessionOpen) -> bool {
                !open.media.is_empty()
            }
            fn open(&mut self, _: usize, _: SessionOpen) -> std::result::Result<Opened, TextError> {
                Ok(Opened::default())
            }
            fn close(&mut self, _: usize) {}
            fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> {
                Ok(())
            }
            fn facts(&self, _: usize) -> Facts {
                Facts {
                    plan: Plan::EXACT,
                    plain_plan: Plan::EXACT,
                    guard_nax_width: false,
                    mode: PrecisionMode::Exact,
                    context_left: 8,
                    prefill_remaining: 1,
                    mtp_ready: false,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: false,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn defers_prefill(&self) -> bool {
                false
            }
            fn prefill(&mut self, _: usize, _: &Readout) -> std::result::Result<Option<u32>, TextError> {
                Ok(None)
            }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> {
                Vec::new()
            }
            fn decode(&mut self, _: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
                Vec::new()
            }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> std::result::Result<u32, TextError> {
                Ok(0)
            }
            fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> {
                Ok(0)
            }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> {
                Vec::new()
            }
            fn mtp_verify_constrained(
                &mut self,
                _: usize,
                _: u32,
                _: u32,
                _: usize,
                _: &mut vesperforge::grammar::Constraint,
            ) -> std::result::Result<MtpStep, TextError> {
                unreachable!()
            }
            fn dflash2_verify_constrained(
                &mut self,
                _: usize,
                _: u32,
                _: usize,
                _: &Readout,
                _: &mut vesperforge::grammar::Constraint,
            ) -> std::result::Result<vesperforge::text::DFlash2Step, TextError> {
                unreachable!()
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> std::result::Result<CopyStep, TextError> {
                unreachable!()
            }
            fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> {
                Ok(None)
            }
            fn evict(&mut self) -> u64 {
                0
            }
            fn now(&self) -> Duration {
                Duration::ZERO
            }
            fn can_suspend_slot(&self, slot: usize) -> bool {
                slot == 7
            }
            fn suspend_slot(
                &mut self,
                slot: usize,
                ragged: bool,
                _deadline: std::time::Instant,
            ) -> std::result::Result<Option<SuspendedDeviceState>, TextError> {
                self.suspend_calls += 1;
                if slot == 7 && !ragged {
                    let scope = CacheScope::memory(MemoryStore::new(1 << 20));
                    let domain = Domain::new([4; 32], b"arbiter-test".to_vec());
                    let prompt: Vec<u32> = (0..(SNAPSHOT_BLOCK + 1) as u32).collect();
                    scope
                        .store(&domain, &prompt, SNAPSHOT_BLOCK, |ends, sink| {
                            ends.iter().all(|&end| {
                                sink(SnapshotRecord::Block {
                                    end: end as usize,
                                    bytes: b"b",
                                    cells: 0,
                                })
                            }) && sink(SnapshotRecord::Anchor {
                                end: SNAPSHOT_BLOCK,
                                bytes: b"a",
                            })
                        })
                        .unwrap();
                    let plan = scope.probe(&domain, &prompt, &[SNAPSHOT_BLOCK]).unwrap();
                    Ok(Some(SuspendedDeviceState {
                        plan,
                        prompt,
                        mode: PrecisionMode::Exact,
                        scheduled_plan: Plan::EXACT,
                        stop_ids: Vec::new(),
                        mtp: false,
                        dflash2: false,
                        scope,
                        canonical: domain.clone(),
                        ragged_domain: domain,
                        anchor_at: Some(SNAPSHOT_BLOCK),
                        from_ragged: false,
                        live_qsa_paging_disabled: false,
                        qsa_paging: Default::default(),
                    }))
                } else {
                    Ok(None)
                }
            }
            fn resume_slot(
                &mut self,
                slot: usize,
                state: SuspendedDeviceState,
                context: Option<usize>,
            ) -> std::result::Result<Opened, TextError> {
                self.resume_calls += 1;
                assert_eq!(slot, 7);
                assert_eq!(state.anchor_at, Some(SNAPSHOT_BLOCK));
                assert_eq!(context, Some(512));
                Ok(Opened {
                    cached_tokens: SNAPSHOT_BLOCK,
                    ..Opened::default()
                })
            }
        }

        let mut arbiter = ArbiterDevice {
            inner: Some(SpyDevice {
                suspend_calls: 0,
                resume_calls: 0,
            }),
            slot: None,
            loaded: Arc::new(RwLock::new((1, None))),
            generation: 1,
            extra_resident_bytes: 0,
            extra_peak_bytes: 0,
            vision_cold_bytes: 0,
            vision_resident_bytes: Arc::default(),
            wired_target: None,
            auto_wired_ceiling: None,
            cache_limit: None,
        };
        let global = vesperforge::governor::WiredLimitArbiter::global();
        let retired = global.acquire_slot(vesperforge::governor::WiredDemand::default()).unwrap();
        global.retire_slot(retired).unwrap();
        arbiter.slot = Some(retired);
        arbiter.vision_cold_bytes = 1024;
        let media_open = || SessionOpen {
            prompt: vec![250],
            context: Some(16),
            mode: PrecisionMode::Exact,
            plan: Plan::EXACT,
            mtp: false,
            dflash2: false,
            stop_ids: Vec::new(),
            snapshots: None,
            media: vec![MediaAttachment {
                offset: 0, first_row: 0, rows: 1,
                input: Arc::new(DecodedImageInput {
                    width: 1, height: 1, rgb: Arc::from([0; 3]), sha256: [0; 32],
                    grid_thw: [1, 1, 1], rows: 1, is_video: false,
                }),
            }],
            qsa_paging: QsaPagingPolicy::Disabled,
        };
        let error = arbiter.open(0, media_open()).unwrap_err();
        assert!(error.is_wired_admission());
        assert!(error.to_string().contains("unknown wired arbiter slot"));
        assert_eq!(arbiter.vision_resident_bytes.load(Ordering::Acquire), 0);
        arbiter.slot = None;
        assert!(arbiter.can_suspend_slot(7));
        assert!(!arbiter.can_suspend_slot(2));
        let state = arbiter
            .suspend_slot(7, false, std::time::Instant::now() + Duration::from_secs(5))
            .unwrap()
            .expect("forwarded suspend");
        assert_eq!(state.anchor_at, Some(SNAPSHOT_BLOCK));
        let opened = arbiter.resume_slot(7, state, Some(512)).unwrap();
        assert_eq!(opened.cached_tokens, SNAPSHOT_BLOCK);
        assert_eq!(arbiter.inner().suspend_calls, 1);
        assert_eq!(arbiter.inner().resume_calls, 1);

        arbiter.slot = Some(retired);
        assert_eq!(arbiter.unload().unwrap_err(), "unknown wired arbiter slot");
        assert!(arbiter.inner.is_none());
        assert_eq!(arbiter.vision_resident_bytes(), 0);
        assert_eq!(arbiter.unloaded_vision_bytes(&media_open()), 0);
        assert_eq!(arbiter.evict_idle_vision(Duration::from_secs(60)), 0);
        assert_eq!(arbiter.evict(), 0);
        arbiter.slot = None;
    }

    #[test]
    fn arbiter_device_forwards_sampled_mtp_and_lane_plan_enables_sampled_mtp() {
        use vesperforge::precision::{ModelKind, Plan, PrecisionMode};
        use vesperforge::protocol::SamplingSpec;
        use vesperforge::text::MTP_VERIFY_ROWS;

        struct SampledMtpSpy {
            draft_calls: usize,
            verify_calls: usize,
            batch_verify_calls: usize,
            batch_verify_widths: Vec<usize>,
        }

        impl Device for SampledMtpSpy {
            fn open(&mut self, _: usize, _: SessionOpen) -> std::result::Result<Opened, TextError> {
                Ok(Opened::default())
            }
            fn close(&mut self, _: usize) {}
            fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> {
                Ok(())
            }
            fn facts(&self, _: usize) -> Facts {
                Facts {
                    plan: Plan::EXACT,
                    plain_plan: Plan::EXACT,
                    guard_nax_width: false,
                    mode: PrecisionMode::Auto,
                    context_left: 16,
                    prefill_remaining: 0,
                    mtp_ready: true,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: false,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn defers_prefill(&self) -> bool {
                false
            }
            fn prefill(&mut self, _: usize, _: &Readout) -> std::result::Result<Option<u32>, TextError> {
                Ok(None)
            }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> {
                Vec::new()
            }
            fn decode(&mut self, _: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> {
                Vec::new()
            }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> std::result::Result<u32, TextError> {
                Ok(0)
            }
            fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> {
                Ok(0)
            }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> {
                Vec::new()
            }
            fn mtp_verify_constrained(
                &mut self,
                _: usize,
                _: u32,
                _: u32,
                _: usize,
                _: &mut vesperforge::grammar::Constraint,
            ) -> std::result::Result<MtpStep, TextError> {
                unreachable!()
            }
            fn supports_sampled_mtp(&self) -> bool {
                true
            }
            fn mtp_draft_sampled(
                &mut self,
                slot: usize,
                token: u32,
                readout: &Readout,
            ) -> std::result::Result<u32, TextError> {
                self.draft_calls += 1;
                assert_eq!(slot, 3);
                assert_eq!(token, 17);
                assert!((readout.spec.temperature - 0.7).abs() < 1e-6);
                Ok(42)
            }
            fn mtp_verify_sampled(
                &mut self,
                slot: usize,
                token: u32,
                draft: u32,
                max_rows: usize,
                readout: &Readout,
                constraint: Option<&mut vesperforge::grammar::Constraint>,
            ) -> std::result::Result<MtpStep, TextError> {
                self.verify_calls += 1;
                assert_eq!(slot, 3);
                assert_eq!(token, 17);
                assert_eq!(draft, 42);
                assert_eq!(max_rows, 4);
                assert!((readout.spec.temperature - 0.7).abs() < 1e-6);
                assert!(constraint.is_none());
                let mut tokens = [0u32; MTP_VERIFY_ROWS];
                tokens[0] = 42;
                tokens[1] = 99;
                Ok(MtpStep { tokens, count: 2, draft: 100 })
            }
            fn mtp_verify_sampled_batch(
                &mut self,
                lanes: &[(usize, u32, u32, usize, Readout)],
            ) -> Vec<std::result::Result<MtpStep, TextError>> {
                self.batch_verify_calls += 1;
                self.batch_verify_widths.push(lanes.len());
                lanes
                    .iter()
                    .map(|&(_, _, draft, max_rows, ref readout)| {
                        assert_eq!(max_rows, 4);
                        assert!((readout.spec.temperature - 0.7).abs() < 1e-6);
                        assert!(readout.mask.is_none());
                        let mut tokens = [0u32; MTP_VERIFY_ROWS];
                        tokens[0] = draft;
                        tokens[1] = draft + 1;
                        Ok(MtpStep {
                            tokens,
                            count: 2,
                            draft: draft + 2,
                        })
                    })
                    .collect()
            }
            fn dflash2_verify_constrained(
                &mut self,
                _: usize,
                _: u32,
                _: usize,
                _: &Readout,
                _: &mut vesperforge::grammar::Constraint,
            ) -> std::result::Result<vesperforge::text::DFlash2Step, TextError> {
                unreachable!()
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> std::result::Result<CopyStep, TextError> {
                unreachable!()
            }
            fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> {
                Ok(None)
            }
            fn evict(&mut self) -> u64 {
                0
            }
            fn now(&self) -> Duration {
                Duration::ZERO
            }
        }

        let mut arbiter = ArbiterDevice {
            inner: Some(SampledMtpSpy {
                draft_calls: 0,
                verify_calls: 0,
                batch_verify_calls: 0,
                batch_verify_widths: Vec::new(),
            }),
            slot: None,
            loaded: Arc::new(RwLock::new((1, None))),
            generation: 1,
            extra_resident_bytes: 0,
            extra_peak_bytes: 0,
            vision_cold_bytes: 0,
            vision_resident_bytes: Arc::default(),
            wired_target: None,
            auto_wired_ceiling: None,
            cache_limit: None,
        };
        let readout = Readout {
            spec: SamplingSpec {
                temperature: 0.7,
                ..Default::default()
            },
            mask: None,
        };
        assert!(arbiter.supports_sampled_mtp());
        assert_eq!(arbiter.mtp_draft_sampled(3, 17, &readout).unwrap(), 42);
        let step = arbiter
            .mtp_verify_sampled(3, 17, 42, 4, &readout, None)
            .unwrap();
        assert_eq!(step.committed(), &[42, 99]);
        assert_eq!(step.proposal(), Some(100));
        assert_eq!(arbiter.inner().draft_calls, 1);
        assert_eq!(arbiter.inner().verify_calls, 1);
        assert_eq!(arbiter.inner().batch_verify_calls, 0);

        let batch_lanes = vec![
            (1, 10, 20, 4, readout.clone()),
            (2, 11, 21, 4, readout.clone()),
            (3, 12, 22, 4, readout.clone()),
        ];
        let batch_steps = arbiter.mtp_verify_sampled_batch(&batch_lanes);
        assert_eq!(batch_steps.len(), 3);
        for (idx, outcome) in batch_steps.into_iter().enumerate() {
            let step = outcome.unwrap();
            let draft = 20 + idx as u32;
            assert_eq!(step.committed(), &[draft, draft + 1]);
            assert_eq!(step.proposal(), Some(draft + 2));
        }
        assert_eq!(arbiter.inner().verify_calls, 1);
        assert_eq!(arbiter.inner().batch_verify_calls, 1);
        assert_eq!(arbiter.inner().batch_verify_widths, vec![3]);

        let budget = budget_of(4096);
        let sampled_spec = SamplingSpec {
            temperature: 0.7,
            ..Default::default()
        };
        let greedy_spec = SamplingSpec::default();
        for kind in [
            ModelKind::Qwen27,
            ModelKind::Qwen4Moe35B,
            ModelKind::FlashNext,
            ModelKind::Glm53,
        ] {
            assert!(supports_sampled_mtp_spec(kind, PrecisionMode::Auto, &sampled_spec));
            assert!(!supports_sampled_mtp_spec(kind, PrecisionMode::Exact, &sampled_spec));
            assert!(!supports_sampled_mtp_spec(kind, PrecisionMode::Auto, &greedy_spec));
            let (plan, mtp, dflash2) = select_lane_plan(
                kind,
                true,
                PrecisionMode::Auto,
                4,
                &budget,
                false,
                true,
                false,
                (false, false, false, false),
            )
            .unwrap();
            assert!(plan.for_decode().is_exact());
            assert!(mtp);
            assert!(!dflash2);
            let (_, exact_mtp, _) = select_lane_plan(
                kind,
                true,
                PrecisionMode::Exact,
                4,
                &budget,
                false,
                false,
                false,
                (false, false, false, false),
            )
            .unwrap();
            assert!(!exact_mtp);
        }
        assert!(!supports_greedy_constrained_spec(ModelKind::Glm53, &greedy_spec));
        assert!(!supports_sampled_mtp_spec(ModelKind::Bailing, PrecisionMode::Auto, &sampled_spec));
        assert!(!supports_sampled_mtp_spec(ModelKind::DeepSeek41, PrecisionMode::Auto, &sampled_spec));
    }

    #[test]
    fn arbiter_forwards_sampled_copy_and_selects_exact_decode_plan() {
        use vesperforge::precision::ModelKind;
        use vesperforge::protocol::SamplingSpec;
        use vesperforge::text::DeepSeekCopyStep;

        struct SampledCopySpy {
            ready_calls: usize,
            solo_calls: usize,
            batch_calls: usize,
            batch_widths: Vec<usize>,
        }

        impl Device for SampledCopySpy {
            fn open(&mut self, _: usize, _: SessionOpen) -> std::result::Result<Opened, TextError> {
                Ok(Opened::default())
            }
            fn close(&mut self, _: usize) {}
            fn set_context_limit(&mut self, _: usize, _: usize) -> std::result::Result<(), TextError> {
                Ok(())
            }
            fn facts(&self, _: usize) -> Facts {
                Facts {
                    plan: Plan::EXACT,
                    plain_plan: Plan::EXACT,
                    guard_nax_width: false,
                    mode: PrecisionMode::Auto,
                    context_left: 16,
                    prefill_remaining: 0,
                    mtp_ready: false,
                    dflash2_ready: false,
                    copy_ready: false,
                    capture_due: false,
                    prefill_cohort: None,
                    has_media: false,
                }
            }
            fn defers_prefill(&self) -> bool { false }
            fn prefill(&mut self, _: usize, _: &Readout) -> std::result::Result<Option<u32>, TextError> { Ok(None) }
            fn prefill_cohort(&mut self, _: &[usize], _: &[Readout]) -> Vec<std::result::Result<CohortPrefill, TextError>> { Vec::new() }
            fn decode(&mut self, _: &[(usize, u32)]) -> Vec<std::result::Result<u32, TextError>> { Vec::new() }
            fn decode_one(&mut self, _: usize, _: u32, _: &Readout) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_draft(&mut self, _: usize, _: u32) -> std::result::Result<u32, TextError> { Ok(0) }
            fn mtp_verify(&mut self, _: &[(usize, u32, u32, usize)]) -> Vec<std::result::Result<MtpStep, TextError>> { Vec::new() }
            fn mtp_verify_constrained(
                &mut self, _: usize, _: u32, _: u32, _: usize, _: &mut vesperforge::grammar::Constraint,
            ) -> std::result::Result<MtpStep, TextError> {
                unreachable!()
            }
            fn dflash2_verify_constrained(
                &mut self, _: usize, _: u32, _: usize, _: &Readout, _: &mut vesperforge::grammar::Constraint,
            ) -> std::result::Result<vesperforge::text::DFlash2Step, TextError> {
                unreachable!()
            }
            fn copy_step(&mut self, _: usize, _: u32, _: usize) -> std::result::Result<CopyStep, TextError> {
                unreachable!()
            }
            fn supports_sampled_copy(&self) -> bool { true }
            fn copy_sampled_ready(&self, slot: usize) -> bool {
                slot == 2
            }
            fn copy_step_sampled(
                &mut self,
                slot: usize,
                token: u32,
                max_rows: usize,
                readout: &Readout,
            ) -> std::result::Result<Option<DeepSeekCopyStep>, TextError> {
                self.ready_calls += 1;
                self.solo_calls += 1;
                assert_eq!(slot, 2);
                assert_eq!(token, 19);
                assert_eq!(max_rows, 6);
                assert!((readout.spec.temperature - 0.7).abs() < 1e-6);
                let mut tokens = [0u32; 16];
                tokens[0] = 31;
                tokens[1] = 32;
                Ok(Some(DeepSeekCopyStep { tokens, count: 2 }))
            }
            fn copy_batch_sampled(
                &mut self,
                lanes: &[(usize, u32, usize, Readout)],
            ) -> std::result::Result<Vec<DeepSeekCopyStep>, TextError> {
                self.batch_calls += 1;
                self.batch_widths.push(lanes.len());
                Ok(lanes.iter().map(|&(_, tok, max_rows, ref readout)| {
                    assert_eq!(max_rows, 6);
                    assert!((readout.spec.temperature - 0.7).abs() < 1e-6);
                    let mut tokens = [0u32; 16];
                    tokens[0] = tok + 1;
                    tokens[1] = tok + 2;
                    DeepSeekCopyStep { tokens, count: 2 }
                }).collect())
            }
            fn capture(&mut self, _: usize, _: bool) -> std::result::Result<Option<[u8; 32]>, TextError> { Ok(None) }
            fn evict(&mut self) -> u64 { 0 }
            fn now(&self) -> Duration { Duration::ZERO }
        }

        let mut arbiter = ArbiterDevice {
            inner: Some(SampledCopySpy {
                ready_calls: 0,
                solo_calls: 0,
                batch_calls: 0,
                batch_widths: Vec::new(),
            }),
            slot: None,
            loaded: Arc::new(RwLock::new((1, None))),
            generation: 1,
            extra_resident_bytes: 0,
            extra_peak_bytes: 0,
            vision_cold_bytes: 0,
            vision_resident_bytes: Arc::default(),
            wired_target: None,
            auto_wired_ceiling: None,
            cache_limit: None,
        };
        let readout = Readout {
            spec: SamplingSpec {
                temperature: 0.7,
                ..Default::default()
            },
            mask: None,
        };
        assert!(arbiter.supports_sampled_copy());
        assert!(arbiter.copy_sampled_ready(2));
        assert!(!arbiter.copy_sampled_ready(1));
        let step = arbiter.copy_step_sampled(2, 19, 6, &readout).unwrap().unwrap();
        assert_eq!(step.committed(), &[31, 32]);
        let batch = arbiter.copy_batch_sampled(&[
            (1, 10, 6, readout.clone()),
            (2, 20, 6, readout.clone()),
            (3, 30, 6, readout.clone()),
        ]).unwrap();
        assert_eq!(batch.len(), 3);
        assert_eq!(batch[0].committed(), &[11, 12]);
        assert_eq!(batch[1].committed(), &[21, 22]);
        assert_eq!(batch[2].committed(), &[31, 32]);
        assert_eq!(arbiter.inner().ready_calls, 1);
        assert_eq!(arbiter.inner().solo_calls, 1);
        assert_eq!(arbiter.inner().batch_calls, 1);
        assert_eq!(arbiter.inner().batch_widths, vec![3]);

        let budget = budget_of(4096);
        for mode in [PrecisionMode::Auto, PrecisionMode::VeryFast, PrecisionMode::Exact] {
            let (plan, mtp, dflash2) = select_lane_plan(
                ModelKind::DeepSeek41,
                false,
                mode,
                4,
                &budget,
                false,
                false,
                false,
                (false, false, false, false),
            )
            .unwrap();
            assert!(plan.for_decode().is_exact(), "mode {mode:?} must keep exact decode plan");
            assert!(!mtp);
            assert!(!dflash2);
            if mode == PrecisionMode::VeryFast {
                assert!(plan.contains(Plan::K_DS41_PREFILL_INT8));
            }
        }
    }

    #[test]
    fn qsa_paged_budget_gating_zero_regression_matrix() {
        use vesperforge::context_store::memory::MemoryStore;
        use vesperforge::context_store::{ContextStore, EphemeralColdPolicy};
        use vesperforge::load_policy::QsaPagedLaneMemory;
        use vesperforge::session_cache::{CacheScope, SessionCache};

        let geometry = QsaPagedLaneMemory {
            base: 256 << 20,
            full_layers: 10,
            kv_per_layer_per_token: 2048,
            index_per_layer_per_token: 192,
            with_mtp: true,
        };
        let per_layer = geometry.kv_per_layer_per_token + geometry.index_per_layer_per_token;
        let mono_budget = LaneBudget {
            base: geometry.base,
            per_token: (geometry.full_layers + 1) * per_layer,
            step_tokens: 2048,
            max_tokens: 1_048_576,
            growth_peak_per_token: per_layer,
            deepseek41: None,
            qsa_paged: None,
        };

        let dir = tempfile::tempdir().unwrap();
        let disk_store = ContextStore::open(dir.path()).unwrap();
        let disk_cache = Arc::new(SessionCache::new(disk_store).unwrap());
        let durable_scope = CacheScope::durable(disk_cache.clone());
        let readonly_scope = durable_scope.clone().read_only();
        let memory_only_ephemeral =
            Arc::new(disk_cache.store().ephemeral(EphemeralColdPolicy::MemoryOnly).unwrap());
        let memory_only_scope = CacheScope::ephemeral(disk_cache.clone(), memory_only_ephemeral);
        let mem_store = MemoryStore::new(1 << 24);
        let mem_scope = CacheScope::memory(mem_store);

        let long_prompt = 131_072u64;
        let pool_pages = 640usize;

        // 1. Plenty-of-RAM host (should_use_paged = false) stays on monolithic fast path with Disabled.
        let (b, p) = select_qsa_paged_budget_with(
            mono_budget, Some(geometry), false, false, Some(&durable_scope), long_prompt, pool_pages, |_, _| false,
        );
        assert!(b.qsa_paged.is_none());
        assert_eq!(p, QsaPagingPolicy::Disabled);

        // 2. Non-QSA model stays monolithic with Disabled.
        let (b, p) = select_qsa_paged_budget_with(
            mono_budget, None, false, false, Some(&durable_scope), long_prompt, pool_pages, |_, _| true,
        );
        assert!(b.qsa_paged.is_none());
        assert_eq!(p, QsaPagingPolicy::Disabled);

        // 3. Multimodal prompt stays monolithic with Disabled.
        let (b, p) = select_qsa_paged_budget_with(
            mono_budget, Some(geometry), true, false, Some(&durable_scope), long_prompt, pool_pages, |_, _| true,
        );
        assert!(b.qsa_paged.is_none());
        assert_eq!(p, QsaPagingPolicy::Disabled);

        // 4. VESPERFORGE_QSA_PAGED=0 stays monolithic with Disabled.
        let (b, p) = select_qsa_paged_budget_with(
            mono_budget, Some(geometry), false, true, Some(&durable_scope), long_prompt, pool_pages, |_, _| true,
        );
        assert!(b.qsa_paged.is_none());
        assert_eq!(p, QsaPagingPolicy::Disabled);

        // 5. Non-persistable scopes (None, MemoryStore, MemoryOnly, read_only) stay monolithic with Disabled.
        for scope in [None, Some(&mem_scope), Some(&memory_only_scope), Some(&readonly_scope)] {
            let (b, p) = select_qsa_paged_budget_with(
                mono_budget, Some(geometry), false, false, scope, long_prompt, pool_pages, |_, _| true,
            );
            assert!(b.qsa_paged.is_none());
            assert_eq!(p, QsaPagingPolicy::Disabled);
        }

        // 6. Short prompt (< SNAPSHOT_BLOCK, or where paged >= monolithic like 4096) stays monolithic with Disabled.
        for short_prompt in [128u64, 4096u64] {
            let (b, p) = select_qsa_paged_budget_with(
                mono_budget, Some(geometry), false, false, Some(&durable_scope), short_prompt, pool_pages, |_, _| true,
            );
            assert!(b.qsa_paged.is_none());
            assert_eq!(p, QsaPagingPolicy::Disabled);
        }

        // 7. All 6 conditions satisfied activates QsaPagedBudget + Required { pages }.
        let (b, p) = select_qsa_paged_budget_with(
            mono_budget, Some(geometry), false, false, Some(&durable_scope), long_prompt, pool_pages, |_, _| true,
        );
        assert!(b.qsa_paged.is_some());
        assert_eq!(p, QsaPagingPolicy::Required { pages: pool_pages });
        let reserve = b.reserve(long_prompt);
        assert!(b.memory(reserve).unwrap().wired < mono_budget.memory(reserve).unwrap().wired);
        assert!(b.memory(reserve).unwrap().peak < mono_budget.memory(reserve).unwrap().peak);
    }

    #[test]
    fn qwen27_streamed_embed_16g_host_cache_is_32mib_and_deducts_wired() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        use std::io::Write as _;
        let gib = 1u64 << 30;
        let dir = tempfile::tempdir().unwrap();
        let vocab = 248_320u64;
        let hidden = 5120u64;
        let embed_bytes = vocab * hidden * 2;
        let dummy_bytes = 64u64 << 20;
        let cfg = serde_json::json!({
            "model_type": "qwen3_5",
            "quantization": {
                "group_size": 64, "bits": 4, "mode": "affine",
                "language_model.model.embed_tokens": false
            },
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": hidden, "num_hidden_layers": 64,
                "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256,
                "linear_num_key_heads": 16, "linear_num_value_heads": 48,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4, "vocab_size": vocab, "eos_token_id": 248044,
                "max_position_embeddings": 262_144, "rms_norm_eps": 1e-6,
                "tie_word_embeddings": false, "intermediate_size": 17_408,
                "full_attention_interval": 4, "attn_output_gate": true,
                "output_gate_type": "swish",
                "rope_parameters": {
                    "rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25,
                    "mrope_interleaved": true, "mrope_section": [11, 11, 10]
                },
                "layer_types": (0..64).map(|i| if (i + 1) % 4 == 0 { "full_attention" } else { "linear_attention" }).collect::<Vec<_>>()
            }
        });
        std::fs::write(dir.path().join("config.json"), cfg.to_string()).unwrap();
        gguf_tests::write_minimal_tokenizer(dir.path());
        let hdr_json = format!(
            concat!(
                r#"{{"language_model.model.embed_tokens.weight":{{"dtype":"BF16","shape":[248320,5120],"data_offsets":[0,{}]}},"#,
                r#""language_model.lm_head.weight":{{"dtype":"BF16","shape":[65536,512],"data_offsets":[{},{}]}}}}"#,
            ),
            embed_bytes, embed_bytes, embed_bytes + dummy_bytes,
        );
        let mut hdr = hdr_json.into_bytes();
        hdr.resize(hdr.len().next_multiple_of(8), b' ');
        let mut f = std::fs::File::create(dir.path().join("model.safetensors")).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hdr).unwrap();
        f.set_len(8 + hdr.len() as u64 + embed_bytes + dummy_bytes).unwrap();
        drop(f);

        // 16 GiB host counts 32 MiB host cache (not 256 MiB PLE default); 32 GiB counts 64 MiB.
        let total_bytes = embed_bytes + dummy_bytes;
        assert_eq!(
            vesperforge::text::streamable_table_budget(dir.path(), 16 * gib, 12 * gib, total_bytes),
            (embed_bytes, 32 << 20),
        );
        assert_eq!(
            vesperforge::text::streamable_table_budget(dir.path(), 32 * gib, 24 * gib, total_bytes),
            (embed_bytes, 64 << 20),
        );

        let entry = crate::config::ModelEntryConfig {
            path: Some(dir.path().to_path_buf()),
            kind: crate::config::ModelKindConfig::Text,
            ..Default::default()
        };
        let native = NativeText::load_with_host(
            entry.to_text_model_config("qwen27-stream").unwrap(),
            Some(embed_bytes / 2),
            Some(embed_bytes / 2),
            1,
            None,
            || None,
        ).unwrap();
        assert_eq!(native.streamable_table_bytes(), embed_bytes);
        assert!(native.startup_streamed_tables);
        assert_eq!(native.startup_memory.wired, native.checkpoint_bytes - embed_bytes);
        assert!(native.host_cache_bytes <= (64 << 20), "unexpected host_cache_bytes={}", native.host_cache_bytes);

        // Aliased MTP head (`model.language_model.mtp.fc.weight`) triggers direct HF normalization
        // when planned_mtp is true: must report streamable=0, host_cache=0, and keep wired undeducted.
        let mtp_dir = tempfile::tempdir().unwrap();
        std::fs::write(mtp_dir.path().join("config.json"), cfg.to_string()).unwrap();
        gguf_tests::write_minimal_tokenizer(mtp_dir.path());
        let mtp_fc_bytes = 5120u64 * 1280 * 4;
        let mtp_hdr_json = format!(
            concat!(
                r#"{{"language_model.model.embed_tokens.weight":{{"dtype":"BF16","shape":[248320,5120],"data_offsets":[0,{}]}},"#,
                r#""language_model.lm_head.weight":{{"dtype":"BF16","shape":[65536,512],"data_offsets":[{},{}]}},"#,
                r#""model.language_model.mtp.fc.weight":{{"dtype":"U32","shape":[5120,1280],"data_offsets":[{},{}]}}}}"#,
            ),
            embed_bytes, embed_bytes, embed_bytes + dummy_bytes,
            embed_bytes + dummy_bytes, embed_bytes + dummy_bytes + mtp_fc_bytes,
        );
        let mut mtp_hdr = mtp_hdr_json.into_bytes();
        mtp_hdr.resize(mtp_hdr.len().next_multiple_of(8), b' ');
        let mut mf = std::fs::File::create(mtp_dir.path().join("model.safetensors")).unwrap();
        mf.write_all(&(mtp_hdr.len() as u64).to_le_bytes()).unwrap();
        mf.write_all(&mtp_hdr).unwrap();
        mf.set_len(8 + mtp_hdr.len() as u64 + embed_bytes + dummy_bytes + mtp_fc_bytes).unwrap();
        drop(mf);

        let host_now = vesperforge::text::host_memory_bytes().unwrap_or(64 * gib);
        let acc_mtp = vesperforge::text::checkpoint_accepts(&cfg, true);
        let acc_plain = vesperforge::text::checkpoint_accepts(&cfg, false);
        assert!(vesperforge::quant_convert::estimated_resident_bytes(
            mtp_dir.path(), &cfg, &*acc_mtp, vesperforge::quant_convert::Target::Auto, host_now,
        ).unwrap().is_some());
        assert!(vesperforge::quant_convert::estimated_resident_bytes(
            mtp_dir.path(), &cfg, &*acc_plain, vesperforge::quant_convert::Target::Auto, host_now,
        ).unwrap().is_none());

        let mtp_entry = crate::config::ModelEntryConfig {
            path: Some(mtp_dir.path().to_path_buf()),
            kind: crate::config::ModelKindConfig::Text,
            ..Default::default()
        };
        let mtp_native = NativeText::load_with_host(
            mtp_entry.to_text_model_config("qwen27-aliased-mtp").unwrap(),
            Some(embed_bytes / 2),
            Some(embed_bytes / 2),
            1,
            None,
            || None,
        ).unwrap();
        assert_eq!(mtp_native.streamable_table_bytes(), 0);
        assert_eq!(mtp_native.host_cache_bytes, 0);
        assert_eq!(mtp_native.startup_memory.wired, mtp_native.checkpoint_bytes);
        assert_eq!(vesperforge::text::streamable_table_bytes(mtp_dir.path()), embed_bytes);
    }

    #[test]
    fn anima_staged_request_memory_resolution_override_and_isolation() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let dit = crate::registry::AnimaDitMeta {
            streamable: true,
            num_layers: 40,
            hidden_size: 3072,
            ffn_size: 12288,
            head_dim: 128,
            non_streamable_bytes: 512 * MIB,
            cross_kv_bytes: 2 * GIB,
            rope_1024_bytes: crate::registry::anima_dit_rope_bytes(4096, 128),
            max_released_cross_kv_layer: 64 * MIB,
            stream_floor_no_rope_bytes: 3 * GIB,
            layer_streamable: vec![50 * MIB; 40],
        };
        let stages = crate::registry::StagedImageStages {
            non_dit: Memory { wired: 1 * GIB, peak: 2 * GIB },
            aux: Memory { wired: 512 * MIB, peak: 768 * MIB },
            dit: Memory { wired: 3 * GIB, peak: 4 * GIB + 64 * MIB },
        };
        let base_memory = Memory { wired: 3 * GIB, peak: 4 * GIB + 64 * MIB };
        let empty_lora = crate::registry::AnimaLoraMemory::default();

        // 4096x4096 charges 8960 MiB activation + RoPE delta (21 MiB - rope_1024) into DiT stage wired & peak.
        let rope_4k = crate::registry::anima_dit_rope_bytes(65_536, 128);
        assert_eq!(rope_4k, 21 * MIB);
        let rope_delta = rope_4k - dit.rope_1024_bytes;
        let hi_res = adjust_anima_staged_request_memory(
            base_memory, stages, Some(&dit), false, false, 0, 4096, 4096, &empty_lora, None,
        ).unwrap();
        assert_eq!(hi_res.wired, base_memory.wired + rope_delta);
        assert_eq!(hi_res.peak, hi_res.wired + 8960 * MIB);

        // Fallback full-resident (streamable == false) still charges 4096x4096 activation + RoPE delta.
        let mut fallback_dit = dit.clone();
        fallback_dit.streamable = false;
        let fb_hi_res = adjust_anima_staged_request_memory(
            base_memory, stages, Some(&fallback_dit), false, false, 0, 4096, 4096, &empty_lora, None,
        ).unwrap();
        assert_eq!(fb_hi_res.peak, fb_hi_res.wired + 8960 * MIB);

        // VESPERFORGE_ANIMA_RESIDENT_LAYERS=41 (> 40 layers) and invalid strings ("bogus", "-1") are rejected.
        for bad_env in ["41", "bogus", "-1"] {
            assert!(adjust_anima_staged_request_memory(
                base_memory, stages, Some(&dit), false, false, 0, 1024, 1024, &empty_lora, Some(bad_env),
            ).is_err(), "expected error for env={bad_env}");
        }

        // Stage separation: TE 8 GiB (peak 9 GiB) + DiT 2 GiB (peak 4 GiB) -> peak 9 GiB, NOT 12 GiB.
        let te_heavy_stages = crate::registry::StagedImageStages {
            non_dit: Memory { wired: 8 * GIB, peak: 9 * GIB },
            aux: Memory::default(),
            dit: Memory { wired: 2 * GIB, peak: 4 * GIB },
        };
        let te_heavy = adjust_anima_staged_request_memory(
            Memory { wired: 8 * GIB, peak: 9 * GIB }, te_heavy_stages, Some(&dit),
            false, false, 0, 1024, 1024, &empty_lora, None,
        ).unwrap();
        assert_eq!(te_heavy.wired, 8 * GIB);
        assert_eq!(te_heavy.peak, 9 * GIB);

        // Explicit lane_base_bytes (14 GiB) acts as peak floor when all stages max at 9 GiB.
        let floored = adjust_anima_staged_request_memory(
            Memory { wired: 8 * GIB, peak: 14 * GIB }, te_heavy_stages, Some(&dit),
            false, false, 14 * GIB, 1024, 1024, &empty_lora, None,
        ).unwrap();
        assert_eq!(floored.wired, 8 * GIB);
        assert_eq!(floored.peak, 14 * GIB);

        // Split overrides: explicit_wired_override still adds LoRA peak; explicit_peak_override still adds LoRA wired.
        let dit_lora = crate::registry::AnimaLoraMemory {
            dit: Memory { wired: 100 * MIB, peak: 500 * MIB },
            ..Default::default()
        };
        let wired_only = adjust_anima_staged_request_memory(
            base_memory, stages, Some(&dit), true, false, 0, 1024, 1024, &dit_lora, None,
        ).unwrap();
        assert_eq!(wired_only.wired, base_memory.wired);
        assert_eq!(wired_only.peak, base_memory.peak + 500 * MIB);

        let peak_only = adjust_anima_staged_request_memory(
            base_memory, stages, Some(&dit), false, true, 0, 1024, 1024, &dit_lora, None,
        ).unwrap();
        assert_eq!(peak_only.wired, base_memory.wired + 100 * MIB);
        assert_eq!(peak_only.peak, base_memory.peak);

        // Interleaved LoRA and non-LoRA requests never pollute base_memory.
        let with_lora = adjust_anima_staged_request_memory(
            base_memory, stages, Some(&dit), false, false, 0, 1024, 1024, &dit_lora, None,
        ).unwrap();
        let after_plain = adjust_anima_staged_request_memory(
            base_memory, stages, Some(&dit), false, false, 0, 1024, 1024, &empty_lora, None,
        ).unwrap();
        assert_eq!(with_lora.wired, base_memory.wired + 100 * MIB);
        assert_eq!(after_plain.wired, base_memory.wired);
        assert_eq!(after_plain.peak, base_memory.peak);
    }

    fn write_synthetic_moss_dit_for_loader(path: &Path, num_layers: usize) {
        let hidden = 256usize;
        let ffn = 512usize;
        let head_dim = 64usize;
        let text_in = 64usize;
        let latent_ch = 16usize;
        let mut seed = 4242u64;
        let mut next_bf16 = |len: usize, scale: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(len * 2);
            for _ in 0..len {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
                let v = (u * 2.0 - 1.0) * scale;
                let bits = v.to_bits();
                let lsb = (bits >> 16) & 1;
                let bf16 = (bits.wrapping_add(0x7fff + lsb) >> 16) as u16;
                out.extend_from_slice(&bf16.to_le_bytes());
            }
            out
        };
        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push = |name: String, shape: Vec<usize>, scale: f32| {
            let len: usize = shape.iter().product();
            tensors.push((name, shape, next_bf16(len, scale)));
        };
        for l in 0..num_layers {
            push(format!("layers.{l}.proj.qkv.weight"), vec![3 * hidden, hidden], 0.03);
            push(format!("layers.{l}.proj.o.weight"), vec![hidden, hidden], 0.03);
            push(format!("layers.{l}.proj.ffn_up_gate.weight"), vec![2 * ffn, hidden], 0.03);
            push(format!("layers.{l}.proj.ffn_down.weight"), vec![hidden, ffn], 0.03);
            push(format!("layers.{l}.norm1.weight"), vec![hidden], 1.0);
            push(format!("layers.{l}.norm2.weight"), vec![hidden], 1.0);
            push(format!("layers.{l}.q_norm.weight"), vec![head_dim], 1.0);
            push(format!("layers.{l}.k_norm.weight"), vec![head_dim], 1.0);
        }
        push("text_embedder.proj.weight".into(), vec![hidden, text_in], 0.03);
        push("text_embedder.proj.bias".into(), vec![hidden], 0.01);
        push("time_embedding.0.weight".into(), vec![hidden, 256], 0.03);
        push("time_embedding.0.bias".into(), vec![hidden], 0.01);
        push("time_embedding.2.weight".into(), vec![hidden, hidden], 0.03);
        push("time_embedding.2.bias".into(), vec![hidden], 0.01);
        push("shared_block_modulation.weight".into(), vec![6 * hidden, hidden], 0.02);
        push("shared_block_modulation.bias".into(), vec![6 * hidden], 0.01);
        push("video_embedder.weight".into(), vec![hidden, latent_ch], 0.03);
        push("video_embedder.bias".into(), vec![hidden], 0.01);
        push("video_head_modulation.weight".into(), vec![2 * hidden, hidden], 0.02);
        push("video_head_modulation.bias".into(), vec![2 * hidden], 0.01);
        push("final_norm_video.weight".into(), vec![hidden], 1.0);
        push("final_linear_video.weight".into(), vec![latent_ch, hidden], 0.03);

        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut body = Vec::new();
        for (name, shape, bytes) in tensors {
            let end = offset + bytes.len();
            header.insert(
                name,
                serde_json::json!({
                    "dtype": "BF16",
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            body.extend_from_slice(&bytes);
            offset = end;
        }
        let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        let mut file = std::fs::File::create(path).unwrap();
        use std::io::Write;
        file.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(&body).unwrap();
        file.sync_all().unwrap();
    }

    fn write_synthetic_upscale_weights(path: &Path) {
        let arch = upscale::Arch::Compact { convs: 2, features: 8, scale: 4 };
        let ckpt = upscale::synthetic_checkpoint(arch, 7, upscale::pth::DType::F16);
        let bytes = upscale::pth::write_safetensors(&ckpt, &std::collections::BTreeMap::new());
        std::fs::write(path, bytes).unwrap();
    }

    fn test_image_spec(
        id: &str,
        kind: ModelKind,
        path: PathBuf,
        wired: u64,
        peak: u64,
        residency_mode: ResidencyMode,
    ) -> ModelSpec {
        ModelSpec {
            id: id.into(),
            kind,
            family: "test".into(),
            path,
            max_position_embeddings: 0,
            weights_digest: format!("digest-{id}"),
            disk_fingerprint: None,
            precision: PrecisionMode::Auto,
            convert_target: "auto".into(),
            quant_cache_dir: None,
            residency_mode,
            preload: false,
            pinned: false,
            idle_ttl_ms: 0,
            switch_aging_ms: 15_000,
            queue_wait_timeout_ms: 60_000,
            load_timeout_ms: 300_000,
            min_residency_override_ms: None,
            estimate_available: true,
            full_wired_bytes: wired,
            full_peak_bytes: peak,
            min_wired_bytes: wired,
            min_peak_bytes: peak,
            load_peak_wired_bytes: peak,
            load_peak_bytes: peak,
            l1_reclaimable_bytes: 0,
            lane_base_bytes: 0,
            lane_bytes_per_token: 0,
            lane_reserve_tokens: 0,
            default_for: Vec::new(),
            image_profile: None,
        }
    }

    #[test]
    fn upscale_loader_runs_pth_parse_off_device_thread() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        use crate::coordinator::{LoadStep, ShardLoader};
        const MIB: u64 = 1 << 20;

        let dir = tempfile::tempdir().unwrap();
        let weights = dir.path().join("upscale.safetensors");
        write_synthetic_upscale_weights(&weights);

        let arbiter = vesperforge::governor::WiredLimitArbiter::global();
        let baseline_slots = arbiter.active_slot_count();

        let spec = test_image_spec(
            "upscale-test",
            ModelKind::Upscale,
            weights.clone(),
            16 * MIB,
            64 * MIB,
            ResidencyMode::Auto,
        );
        let mut loader = UpscaleLoader::new(weights, None, spec.clone(), None, None);

        let first = loader.advance().unwrap();
        assert!(
            matches!(first, LoadStep::WaitingIo(_)),
            "first UpscaleLoader::advance must return WaitingIo"
        );
        assert_eq!(arbiter.active_slot_count(), baseline_slots + 1);

        let (mut device, wired, peak) = loop {
            match loader.advance().unwrap() {
                LoadStep::WaitingIo(_) => std::thread::yield_now(),
                LoadStep::Progress(_) => {}
                LoadStep::ReadyImage { device, resident_wired, resident_peak } => {
                    break (device, resident_wired, resident_peak);
                }
                LoadStep::Ready { .. } => panic!("upscale loader must yield ReadyImage"),
            }
        };
        assert!(wired >= spec.full_wired_bytes);
        assert!(wired <= spec.full_peak_bytes);
        assert_eq!(peak, wired);
        device.unload().unwrap();
        drop(device);
        drop(loader);
        assert_eq!(arbiter.active_slot_count(), baseline_slots);
    }

    #[test]
    fn moss_and_upscale_loader_abort_mid_flight_retires_wired_slot_and_clears_cache() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        use crate::coordinator::{LoadStep, ShardLoader};
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        let dir = tempfile::tempdir().unwrap();
        let dit_path = dir.path().join("dit.safetensors");
        let vae_path = dir.path().join("vae.safetensors");
        let te_path = dir.path().join("te.safetensors");
        let tok_path = dir.path().join("tokenizer.json");
        let upscale_path = dir.path().join("upscale.safetensors");
        write_synthetic_moss_dit_for_loader(&dit_path, 4);
        std::fs::write(&vae_path, b"").unwrap();
        std::fs::write(&te_path, b"").unwrap();
        std::fs::write(&tok_path, b"").unwrap();
        write_synthetic_upscale_weights(&upscale_path);

        let arbiter = vesperforge::governor::WiredLimitArbiter::global();
        let baseline_cache = 2u64 << 30;
        let _baseline = arbiter
            .lease(vesperforge::governor::WiredDemand {
                cache_limit_bytes: Some(baseline_cache),
                ..Default::default()
            })
            .unwrap();
        let baseline_slots = arbiter.active_slot_count();
        let expected_cache = arbiter.current_limits().1;

        let budget = DualGateBudget::for_host_memory(64 * GIB);
        let moss_spec = test_image_spec(
            "moss-abort",
            ModelKind::Image,
            dit_path.clone(),
            64 * MIB,
            256 * MIB,
            ResidencyMode::ResidentDit,
        );
        let tokenizer = Arc::new(Tokenizer::new(
            tokenizers::models::wordlevel::WordLevel::default(),
        ));
        let moss = Arc::new(ConfiguredMoss {
            config: ImageModelConfig {
                id: "moss-abort".into(),
                transformer: dit_path.clone(),
                text_encoder: te_path.clone(),
                vae: vae_path.clone(),
                tokenizer: tok_path,
                lora_dir: None,
                lane_wired_bytes: 64 * MIB,
                lane_peak_bytes: 256 * MIB,
            },
            disk_fingerprint: None,
            tokenizer,
            precision: PrecisionMode::Exact,
            residency: ResidencyMode::ResidentDit,
            lane_memory: Memory { wired: 64 * MIB, peak: 256 * MIB },
            exact_lane_memory: Memory { wired: 64 * MIB, peak: 256 * MIB },
        });

        // Abort MossLoader during WaitingIo.
        let mut moss_wait_loader =
            MossLoader::new(moss.clone(), moss_spec.clone(), budget, None, None);
        let first = moss_wait_loader.advance().unwrap();
        assert!(matches!(first, LoadStep::WaitingIo(_)));
        assert_eq!(arbiter.active_slot_count(), baseline_slots + 1);
        moss_wait_loader.abort();
        drop(moss_wait_loader);
        assert_eq!(arbiter.active_slot_count(), baseline_slots);
        assert_eq!(arbiter.current_limits().1, expected_cache);

        // Abort MossLoader during Progress after MLX steps have started.
        let mut moss_prog_loader =
            MossLoader::new(moss, moss_spec, budget, None, None);
        loop {
            match moss_prog_loader.advance().unwrap() {
                LoadStep::WaitingIo(_) => std::thread::yield_now(),
                LoadStep::Progress(_) => break,
                LoadStep::ReadyImage { .. } | LoadStep::Ready { .. } => {
                    panic!("expected Progress step before ReadyImage");
                }
            }
        }
        assert_eq!(arbiter.active_slot_count(), baseline_slots + 1);
        moss_prog_loader.abort();
        drop(moss_prog_loader);
        assert_eq!(arbiter.active_slot_count(), baseline_slots);
        assert_eq!(arbiter.current_limits().1, expected_cache);

        // Abort UpscaleLoader during WaitingIo.
        let upscale_spec = test_image_spec(
            "upscale-abort",
            ModelKind::Upscale,
            upscale_path.clone(),
            16 * MIB,
            64 * MIB,
            ResidencyMode::Auto,
        );
        let mut up_loader = UpscaleLoader::new(upscale_path, None, upscale_spec, None, None);
        let first_up = up_loader.advance().unwrap();
        assert!(matches!(first_up, LoadStep::WaitingIo(_)));
        assert_eq!(arbiter.active_slot_count(), baseline_slots + 1);
        up_loader.abort();
        drop(up_loader);
        assert_eq!(arbiter.active_slot_count(), baseline_slots);
        assert_eq!(arbiter.current_limits().1, expected_cache);
    }

    #[test]
    fn ephemeral_contains_tip_uses_index_without_decrypt_restore() {
        use std::io::{Seek, SeekFrom, Write};
        use vesperforge::session_cache::{BlockChain, Domain};
        use vesperforge::text::{SNAPSHOT_BLOCK, SnapshotRecord};

        let dir = tempfile::tempdir().unwrap();
        let store = NativeContextStore::open(dir.path(), true).unwrap();
        let scope_id = ContextScope::Ephemeral("ephem-index-only".to_owned());
        let cache_scope = store.session_scope(&scope_id).expect("ephemeral session scope");
        let domain = Domain::new([91; 32], b"ephemeral-contains-tip".to_vec());
        let tokens: Vec<u32> = (0..SNAPSHOT_BLOCK as u32).collect();
        let mut chain = BlockChain::default();
        let plan = cache_scope
            .store_durable_with_chains(
                &domain,
                Some(&mut chain),
                None,
                &tokens,
                SNAPSHOT_BLOCK,
                Duration::from_secs(5),
                |ends, sink| {
                    ends.iter().all(|&end| {
                        sink(SnapshotRecord::Block {
                            end: end as usize,
                            bytes: &[0x42u8; 128],
                            cells: 0,
                        })
                    }) && sink(SnapshotRecord::Anchor {
                        end: SNAPSHOT_BLOCK,
                        bytes: b"ephemeral-anchor-payload",
                    })
                },
            )
            .expect("durable ephemeral snapshot");

        assert!(store.contains_tip(&scope_id, &plan.tip.0));
        assert!(!store.contains_tip(&scope_id, &[0xEE; 32]));
        assert!(!store.contains_tip(
            &ContextScope::Ephemeral("unknown-scope".to_owned()),
            &plan.tip.0,
        ));

        // Corrupt every encrypted ephemeral segment on disk so restore fails AEAD decryption.
        let mut corrupted = 0usize;
        for entry in std::fs::read_dir(dir.path()).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.starts_with("ephemeral-") && name.ends_with(".seg") {
                let mut bytes = std::fs::read(&path).unwrap();
                assert!(bytes.len() > 64);
                for byte in &mut bytes[64..] {
                    *byte ^= 0xFF;
                }
                let mut file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
                file.seek(SeekFrom::Start(0)).unwrap();
                file.write_all(&bytes).unwrap();
                file.sync_all().unwrap();
                corrupted += 1;
            }
        }
        assert!(corrupted >= 1, "expected at least one encrypted ephemeral segment file");

        // Index lookup via lease must still report hit without reading or decrypting disk data.
        assert!(
            store.contains_tip(&scope_id, &plan.tip.0),
            "contains_tip must use the in-memory index instead of decrypting from disk"
        );

        // Confirm that a full restore actually fails against the corrupted ciphertext.
        let ephem_handle = store.scope_ephemeral("ephem-index-only").unwrap();
        assert!(
            ephem_handle.restore(plan.tip).ok().flatten().is_none(),
            "full restore must fail on corrupted encrypted segment"
        );

        store.release_scope(&scope_id);
        assert!(!store.contains_tip(&scope_id, &plan.tip.0));
    }

    #[test]
    fn clamp_auto_wired_target_respects_working_set_and_explicit_override() {
        let gib = 1u64 << 30;
        let working_set_64g = 55_662_788_608_u64;
        let limits = |recommended| Some([recommended, 48 * gib, 1, 0]);
        let cases = [
            (Some(52 * gib), None, limits(working_set_64g), Some(working_set_64g)),
            (Some(52 * gib), None, limits(0), Some(52 * gib)),
            (Some(52 * gib), None, None, Some(52 * gib)),
            (Some(52 * gib), None, limits(60 * gib), Some(52 * gib)),
            (Some(58 * gib), Some(58 * gib), limits(working_set_64g), Some(58 * gib)),
            (None, None, limits(working_set_64g), None),
        ];
        for (planned, explicit, hw_limits, expected) in cases {
            assert_eq!(clamp_auto_wired_target(planned, explicit, hw_limits), expected);
        }
    }

    fn write_synthetic_moss_text_encoder_for_test(path: &Path) {
        use std::io::Write;
        fn bf16_bytes(len: usize, seed: &mut u64, scale: f32, offset: f32) -> Vec<u8> {
            let mut out = Vec::with_capacity(len * 2);
            for _ in 0..len {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let unit = ((*seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                let v = offset + unit * scale;
                let bits = (v.to_bits() >> 16) as u16;
                out.extend_from_slice(&bits.to_le_bytes());
            }
            out
        }

        let vocab = 32usize;
        let hidden = 64usize;
        let mlp_dim = 64usize;
        let key_width = 16 * 128usize;
        let value_width = 32 * 128usize;
        let conv_width = 2 * key_width + value_width;
        let attn_q_out = 16 * 2 * 256usize;
        let attn_kv_out = 4 * 256usize;
        let attn_o_in = 16 * 256usize;

        let mut seed = 202u64;
        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push = |name: String, shape: Vec<usize>, scale: f32, offset: f32| {
            let count: usize = shape.iter().product();
            tensors.push((name, shape, bf16_bytes(count, &mut seed, scale, offset)));
        };

        let root = "model.language_model.";
        push(format!("{root}embed_tokens.weight"), vec![vocab, hidden], 0.1, 0.0);
        push(format!("{root}norm.weight"), vec![hidden], 0.05, 0.0);
        for i in 0..32usize {
            let p = format!("{root}layers.{i}.");
            push(format!("{p}input_layernorm.weight"), vec![hidden], 0.05, 0.0);
            push(format!("{p}post_attention_layernorm.weight"), vec![hidden], 0.05, 0.0);
            if i % 4 == 3 {
                let a = format!("{p}self_attn.");
                push(format!("{a}q_proj.weight"), vec![attn_q_out, hidden], 0.02, 0.0);
                push(format!("{a}k_proj.weight"), vec![attn_kv_out, hidden], 0.02, 0.0);
                push(format!("{a}v_proj.weight"), vec![attn_kv_out, hidden], 0.02, 0.0);
                push(format!("{a}o_proj.weight"), vec![hidden, attn_o_in], 0.02, 0.0);
                push(format!("{a}q_norm.weight"), vec![256], 0.05, 0.0);
                push(format!("{a}k_norm.weight"), vec![256], 0.05, 0.0);
            } else {
                let l = format!("{p}linear_attn.");
                push(format!("{l}in_proj_qkv.weight"), vec![conv_width, hidden], 0.02, 0.0);
                push(format!("{l}in_proj_z.weight"), vec![value_width, hidden], 0.02, 0.0);
                push(format!("{l}in_proj_a.weight"), vec![32, hidden], 0.02, 0.0);
                push(format!("{l}in_proj_b.weight"), vec![32, hidden], 0.02, 0.0);
                push(format!("{l}out_proj.weight"), vec![hidden, value_width], 0.02, 0.0);
                push(format!("{l}conv1d.weight"), vec![conv_width, 1, 4], 0.02, 0.0);
                push(format!("{l}A_log"), vec![32], 0.1, -2.0);
                push(format!("{l}dt_bias"), vec![32], 0.1, 0.0);
                push(format!("{l}norm.weight"), vec![128], 0.05, 1.0);
            }
            push(format!("{p}mlp.gate_proj.weight"), vec![mlp_dim, hidden], 0.02, 0.0);
            push(format!("{p}mlp.up_proj.weight"), vec![mlp_dim, hidden], 0.02, 0.0);
            push(format!("{p}mlp.down_proj.weight"), vec![hidden, mlp_dim], 0.02, 0.0);
        }

        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut body = Vec::new();
        for (name, shape, bytes) in tensors {
            let end = offset + bytes.len();
            header.insert(
                name,
                serde_json::json!({
                    "dtype": "BF16",
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            body.extend_from_slice(&bytes);
            offset = end;
        }
        let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        let mut file = std::fs::File::create(path).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(&body).unwrap();
        file.sync_all().unwrap();
    }

    fn make_synthetic_configured_moss(
        dir: &Path,
        residency: ResidencyMode,
        precision: PrecisionMode,
    ) -> Arc<ConfiguredMoss> {
        const MIB: u64 = 1 << 20;
        let dit_path = dir.join("dit.safetensors");
        let te_path = dir.join("te.safetensors");
        let vae_path = dir.join("vae.safetensors");
        let tok_path = dir.join("tokenizer.json");
        write_synthetic_moss_dit_for_loader(&dit_path, 4);
        write_synthetic_moss_text_encoder_for_test(&te_path);
        std::fs::write(&vae_path, b"").unwrap();
        std::fs::write(
            &tok_path,
            r#"{
                "version":"1.0", "truncation":null, "padding":null, "added_tokens":[],
                "normalizer":null, "pre_tokenizer":null, "post_processor":null, "decoder":null,
                "model":{"type":"WordLevel","vocab":{"hello":1,"world":2,"neg":3},"unk_token":"hello"}
            }"#,
        )
        .unwrap();
        let tokenizer = Arc::new(Tokenizer::from_file(&tok_path).unwrap());
        Arc::new(ConfiguredMoss {
            config: ImageModelConfig {
                id: "moss-test".into(),
                transformer: dit_path,
                text_encoder: te_path,
                vae: vae_path,
                tokenizer: tok_path,
                lora_dir: None,
                lane_wired_bytes: 64 * MIB,
                lane_peak_bytes: 256 * MIB,
            },
            disk_fingerprint: None,
            tokenizer,
            precision,
            residency,
            lane_memory: Memory { wired: 64 * MIB, peak: 256 * MIB },
            exact_lane_memory: Memory { wired: 64 * MIB, peak: 256 * MIB },
        })
    }

    #[test]
    fn moss_staged_run_yields_bounded_ticks_normalizes_progress_and_releases_lease() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        const MIB: u64 = 1 << 20;
        let dir = tempfile::tempdir().unwrap();
        let moss = make_synthetic_configured_moss(
            dir.path(),
            ResidencyMode::StagedStreaming,
            PrecisionMode::Exact,
        );
        let arbiter = vesperforge::governor::WiredLimitArbiter::global();
        let baseline_cache = 2u64 << 30;
        let _baseline = arbiter
            .lease(vesperforge::governor::WiredDemand {
                cache_limit_bytes: Some(baseline_cache),
                ..Default::default()
            })
            .unwrap();
        let baseline_slots = arbiter.active_slot_count();
        let expected_cache = arbiter.current_limits().1;
        assert_ne!(expected_cache, Some(vesperforge::moss::MOSS_LOAD_CACHE_CEILING_BYTES));

        let mut dev = MossStagedDevice {
            wired_limit: None,
            cache_limit: Some(baseline_cache),
        };
        let plan = ImagePlan {
            precision: ImagePrecision::Exact,
            steps: 4,
            sampler: MossSampler::Euler,
            route: DenoisePrecision::Exact,
        };
        let mut run = start_moss_run_on_device(
            &mut dev,
            moss,
            &[1, 2],
            &[3],
            64,
            64,
            &[],
            None,
            64 * MIB,
            plan,
            42,
            &[],
            true,
        )
        .unwrap();

        assert!(run.stage() == ImageStage::EncodingPrompt);
        assert_eq!(run.step_progress(), Some((0, 4)));
        assert!(!run.waiting_io());
        assert_eq!(arbiter.active_slot_count(), baseline_slots + 1);
        assert_eq!(arbiter.current_limits().1, expected_cache);

        let wake_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let wake_hits_cb = wake_hits.clone();
        run.set_wake(Arc::new(move || {
            wake_hits_cb.fetch_add(1, Ordering::Relaxed);
        }));

        let mut encode_ticks = 0usize;
        while run.stage() == ImageStage::EncodingPrompt {
            assert!(!run.waiting_io());
            assert_eq!(run.step_progress(), Some((0, 4)));
            assert!(run.advance_stage().unwrap().is_none());
            assert_eq!(
                arbiter.current_limits().1,
                expected_cache,
                "512 MiB cache ceiling must not leak across EncodeText yield"
            );
            encode_ticks += 1;
            assert!(encode_ticks <= 20);
        }
        // Tick 0 creates the encoder and 16 ticks step 32 layers at 2 layers per tick.
        assert_eq!(encode_ticks, 17);
        assert!(run.stage() == ImageStage::LoadingModel);
        assert_eq!(run.step_progress(), Some((0, 4)));

        let mut waiting_io_ticks = 0usize;
        let mut loading_progress_ticks = 0usize;
        while run.stage() == ImageStage::LoadingModel {
            assert_eq!(run.step_progress(), Some((0, 4)));
            assert!(run.advance_stage().unwrap().is_none());
            if run.stage() == ImageStage::LoadingModel {
                assert_eq!(
                    arbiter.current_limits().1,
                    expected_cache,
                    "512 MiB cache ceiling must not leak across OpenStagedModel yield"
                );
            }
            if run.waiting_io() {
                waiting_io_ticks += 1;
                std::thread::yield_now();
            } else {
                loading_progress_ticks += 1;
            }
        }
        assert!(waiting_io_ticks >= 1, "expected WaitingIo during OpenStagedModel");
        assert!(loading_progress_ticks >= 1, "expected Progress ticks during OpenStagedModel");
        assert!(wake_hits.load(Ordering::Relaxed) >= 1, "expected load_io wake callback");
        assert!(!run.waiting_io());
        assert!(run.stage() == ImageStage::Denoising);
        assert_eq!(run.step_progress(), Some((0, 4)));

        run.abort();
        drop(run);
        assert_eq!(arbiter.active_slot_count(), baseline_slots);
        assert_eq!(arbiter.current_limits().1, expected_cache);
    }

    #[test]
    fn moss_staged_run_abort_mid_encode_and_mid_waiting_io_retires_slot_immediately() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        const MIB: u64 = 1 << 20;
        let dir = tempfile::tempdir().unwrap();
        let moss = make_synthetic_configured_moss(
            dir.path(),
            ResidencyMode::StagedStreaming,
            PrecisionMode::Exact,
        );
        let arbiter = vesperforge::governor::WiredLimitArbiter::global();
        let baseline_cache = 2u64 << 30;
        let _baseline = arbiter
            .lease(vesperforge::governor::WiredDemand {
                cache_limit_bytes: Some(baseline_cache),
                ..Default::default()
            })
            .unwrap();
        let baseline_slots = arbiter.active_slot_count();
        let expected_cache = arbiter.current_limits().1;
        let plan = ImagePlan {
            precision: ImagePrecision::Exact,
            steps: 4,
            sampler: MossSampler::Euler,
            route: DenoisePrecision::Exact,
        };
        let mut dev = MossStagedDevice {
            wired_limit: None,
            cache_limit: Some(baseline_cache),
        };

        let make_run = |dev: &mut MossStagedDevice| {
            start_moss_run_on_device(
                dev,
                moss.clone(),
                &[1, 2],
                &[3],
                64,
                64,
                &[],
                None,
                64 * MIB,
                plan,
                7,
                &[],
                true,
            )
            .unwrap()
        };

        // Case A: abort during EncodeText after tick 2.
        let mut run_a = make_run(&mut dev);
        assert!(run_a.advance_stage().unwrap().is_none());
        assert!(run_a.advance_stage().unwrap().is_none());
        assert!(run_a.stage() == ImageStage::EncodingPrompt);
        assert_eq!(arbiter.active_slot_count(), baseline_slots + 1);
        run_a.abort();
        assert!(!run_a.waiting_io());
        assert_eq!(arbiter.active_slot_count(), baseline_slots);
        assert_eq!(arbiter.current_limits().1, expected_cache);
        let Err(err) = run_a.advance_stage() else {
            panic!("cancelled run must reject advance_stage");
        };
        assert_eq!(err.code, "request_cancelled");
        run_a.abort();
        drop(run_a);
        assert_eq!(arbiter.active_slot_count(), baseline_slots);

        // Case B: abort during OpenStagedModel WaitingIo.
        let mut run_b = make_run(&mut dev);
        while run_b.stage() == ImageStage::EncodingPrompt {
            assert!(run_b.advance_stage().unwrap().is_none());
        }
        assert!(run_b.stage() == ImageStage::LoadingModel);
        assert!(run_b.advance_stage().unwrap().is_none());
        assert!(run_b.waiting_io());
        run_b.abort();
        assert!(!run_b.waiting_io());
        assert_eq!(arbiter.active_slot_count(), baseline_slots);
        assert_eq!(arbiter.current_limits().1, expected_cache);
        let Err(err_b) = run_b.advance_stage() else {
            panic!("cancelled run must reject advance_stage");
        };
        assert_eq!(err_b.code, "request_cancelled");
        run_b.abort();
        drop(run_b);
        assert_eq!(arbiter.active_slot_count(), baseline_slots);

        // Case C: abort during OpenStagedModel MLX Progress.
        let mut run_c = make_run(&mut dev);
        while run_c.stage() == ImageStage::EncodingPrompt {
            assert!(run_c.advance_stage().unwrap().is_none());
        }
        loop {
            assert!(run_c.advance_stage().unwrap().is_none());
            if !run_c.waiting_io() {
                break;
            }
            std::thread::yield_now();
        }
        assert!(run_c.stage() == ImageStage::LoadingModel);
        run_c.abort();
        assert!(!run_c.waiting_io());
        assert_eq!(arbiter.active_slot_count(), baseline_slots);
        assert_eq!(arbiter.current_limits().1, expected_cache);
        let Err(err_c) = run_c.advance_stage() else {
            panic!("cancelled run must reject advance_stage");
        };
        assert_eq!(err_c.code, "request_cancelled");
        drop(run_c);
        assert_eq!(arbiter.active_slot_count(), baseline_slots);
    }

    #[test]
    fn moss_resident_cond_miss_encodes_cooperatively_and_populates_l1_cache() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        use crate::coordinator::{LoadStep, ShardLoader};
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        let dir = tempfile::tempdir().unwrap();
        let moss = make_synthetic_configured_moss(
            dir.path(),
            ResidencyMode::ResidentDit,
            PrecisionMode::Exact,
        );
        let arbiter = vesperforge::governor::WiredLimitArbiter::global();
        let baseline_cache = 2u64 << 30;
        let _baseline = arbiter
            .lease(vesperforge::governor::WiredDemand {
                cache_limit_bytes: Some(baseline_cache),
                ..Default::default()
            })
            .unwrap();
        let baseline_slots = arbiter.active_slot_count();
        let expected_cache = arbiter.current_limits().1;

        let budget = DualGateBudget::for_host_memory(64 * GIB);
        let spec = test_image_spec(
            "moss-res-l1",
            ModelKind::Image,
            moss.config.transformer.clone(),
            64 * MIB,
            256 * MIB,
            ResidencyMode::ResidentDit,
        );
        let mut loader = MossLoader::new(moss.clone(), spec, budget, None, Some(baseline_cache));
        let mut dev = loop {
            match loader.advance().unwrap() {
                LoadStep::WaitingIo(_) => std::thread::yield_now(),
                LoadStep::Progress(_) => {}
                LoadStep::ReadyImage { device, .. } => break device,
                LoadStep::Ready { .. } => panic!("expected ReadyImage"),
            }
        };
        assert_eq!(dev.l1_resident_bytes(), 0);

        let plan = ImagePlan {
            precision: ImagePrecision::Exact,
            steps: 4,
            sampler: MossSampler::Euler,
            route: DenoisePrecision::Exact,
        };
        let mut run1 = start_moss_run_on_device(
            dev.as_mut(),
            moss.clone(),
            &[1, 2],
            &[3],
            64,
            64,
            &[],
            None,
            64 * MIB,
            plan,
            11,
            &[],
            true,
        )
        .unwrap();
        assert!(run1.stage() == ImageStage::EncodingPrompt);
        let mut encode_ticks = 0usize;
        while run1.stage() == ImageStage::EncodingPrompt {
            assert_eq!(run1.step_progress(), Some((0, 4)));
            assert!(run1.advance_stage().unwrap().is_none());
            if run1.stage() == ImageStage::EncodingPrompt {
                assert_eq!(arbiter.current_limits().1, expected_cache);
            }
            encode_ticks += 1;
            // After EncodeText finishes it enters StartRun (also EncodingPrompt) for 1 tick before Denoising.
            if encode_ticks > 25 {
                panic!("resident run did not leave EncodingPrompt");
            }
        }
        assert_eq!(encode_ticks, 18);
        assert!(run1.stage() == ImageStage::Denoising);
        assert!(dev.l1_resident_bytes() > 0, "completed EncodeText must populate L1 cache");
        run1.abort();
        drop(run1);
        assert_eq!(arbiter.current_limits().1, expected_cache);

        // Second request with identical prompt hits L1 cache and skips EncodeText (only 1 StartRun tick).
        let mut run2 = start_moss_run_on_device(
            dev.as_mut(),
            moss.clone(),
            &[1, 2],
            &[3],
            64,
            64,
            &[],
            None,
            64 * MIB,
            plan,
            12,
            &[],
            true,
        )
        .unwrap();
        assert!(run2.advance_stage().unwrap().is_none());
        assert!(run2.stage() == ImageStage::Denoising);
        run2.abort();
        drop(run2);

        // Evicting L1 mid-encoding sets cond_disabled so finishing EncodeText must not repopulate L1.
        let mut run3 = start_moss_run_on_device(
            dev.as_mut(),
            moss,
            &[2, 1],
            &[3],
            64,
            64,
            &[],
            None,
            64 * MIB,
            plan,
            13,
            &[],
            true,
        )
        .unwrap();
        assert!(run3.advance_stage().unwrap().is_none());
        let _ = dev.evict_l1();
        assert_eq!(dev.l1_resident_bytes(), 0);
        while run3.stage() == ImageStage::EncodingPrompt {
            assert!(run3.advance_stage().unwrap().is_none());
        }
        assert!(run3.stage() == ImageStage::Denoising);
        assert_eq!(
            dev.l1_resident_bytes(),
            0,
            "evict_l1 during EncodeText must prevent L1 repopulation"
        );
        run3.abort();
        drop(run3);

        dev.unload().unwrap();
        drop(dev);
        assert_eq!(arbiter.active_slot_count(), baseline_slots);
    }

    #[test]
    fn moss_resident_single_model_open_is_cooperative_single_flight_and_cancellable() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        const MIB: u64 = 1 << 20;
        let dir = tempfile::tempdir().unwrap();
        let moss = make_synthetic_configured_moss(
            dir.path(),
            ResidencyMode::ResidentDit,
            PrecisionMode::Exact,
        );
        let arbiter = vesperforge::governor::WiredLimitArbiter::global();
        let baseline_cache = 2u64 << 30;
        let _baseline = arbiter
            .lease(vesperforge::governor::WiredDemand {
                cache_limit_bytes: Some(baseline_cache),
                ..Default::default()
            })
            .unwrap();
        let baseline_slots = arbiter.active_slot_count();

        let spec = test_image_spec(
            "moss-single",
            ModelKind::Image,
            moss.config.transformer.clone(),
            64 * MIB,
            256 * MIB,
            ResidencyMode::ResidentDit,
        );
        let mut dev = MossResidentDevice::pending_single(
            moss.clone(),
            spec,
            None,
            Some(baseline_cache),
        );
        assert_eq!(arbiter.active_slot_count(), baseline_slots);
        assert_eq!(dev.resident_memory().wired, 0);

        let plan = ImagePlan {
            precision: ImagePrecision::Exact,
            steps: 4,
            sampler: MossSampler::Euler,
            route: DenoisePrecision::Exact,
        };
        let mut run1 = start_moss_run_on_device(
            &mut dev,
            moss.clone(),
            &[1, 2],
            &[3],
            64,
            64,
            &[],
            None,
            64 * MIB,
            plan,
            21,
            &[],
            true,
        )
        .unwrap();
        let mut run2 = start_moss_run_on_device(
            &mut dev,
            moss.clone(),
            &[2, 1],
            &[3],
            64,
            64,
            &[],
            None,
            64 * MIB,
            plan,
            22,
            &[],
            true,
        )
        .unwrap();
        assert!(run1.stage() == ImageStage::LoadingModel);
        assert!(run2.stage() == ImageStage::LoadingModel);
        assert_eq!(dev.state.borrow().open_flight.as_ref().unwrap().waiters, 2);
        assert_eq!(dev.resident_memory().wired, 64 * MIB);
        assert_eq!(dev.resident_memory().peak, 256 * MIB);

        // First tick acquires exactly one slot and starts the shared open_steps flight.
        assert!(run1.advance_stage().unwrap().is_none());
        assert!(run1.waiting_io());
        assert_eq!(arbiter.active_slot_count(), baseline_slots + 1);
        assert_eq!(dev.resident_memory().wired, 64 * MIB);

        // Cancelling run1 keeps the shared flight alive for run2.
        run1.abort();
        drop(run1);
        assert_eq!(dev.state.borrow().open_flight.as_ref().unwrap().waiters, 1);
        assert_eq!(arbiter.active_slot_count(), baseline_slots + 1);
        assert_eq!(dev.resident_memory().wired, 64 * MIB);

        // Cancelling run2 drops waiters to zero and retires the slot immediately.
        run2.abort();
        drop(run2);
        assert!(dev.state.borrow().open_flight.is_none());
        assert_eq!(arbiter.active_slot_count(), baseline_slots);
        assert_eq!(dev.resident_memory().wired, 0);
        assert_eq!(dev.resident_memory().peak, 0);

        // Starting two fresh runs and cancelling one lets the other finish loading the single model.
        let mut run3 = start_moss_run_on_device(
            &mut dev,
            moss.clone(),
            &[1, 2],
            &[3],
            64,
            64,
            &[],
            None,
            64 * MIB,
            plan,
            23,
            &[],
            true,
        )
        .unwrap();
        let mut run4 = start_moss_run_on_device(
            &mut dev,
            moss,
            &[2, 1],
            &[3],
            64,
            64,
            &[],
            None,
            64 * MIB,
            plan,
            24,
            &[],
            true,
        )
        .unwrap();
        assert!(run3.advance_stage().unwrap().is_none());
        run3.abort();
        drop(run3);
        while run4.stage() == ImageStage::LoadingModel {
            assert!(run4.advance_stage().unwrap().is_none());
            if run4.waiting_io() {
                std::thread::yield_now();
            }
        }
        assert!(run4.stage() == ImageStage::EncodingPrompt);
        assert!(dev.state.borrow().model.is_some());
        assert!(dev.resident_memory().wired >= 64 * MIB);
        assert_eq!(arbiter.active_slot_count(), baseline_slots + 1);
        run4.abort();
        drop(run4);

        dev.unload().unwrap();
        drop(dev);
        assert_eq!(arbiter.active_slot_count(), baseline_slots);

        // Error path during OpenResidentModel must release open_flight waiters and wired slot.
        let bad_dir = tempfile::tempdir().unwrap();
        let bad_moss = make_synthetic_configured_moss(
            bad_dir.path(),
            ResidencyMode::ResidentDit,
            PrecisionMode::Exact,
        );
        std::fs::remove_file(&bad_moss.config.transformer).unwrap();
        let bad_spec = test_image_spec(
            "moss-single-err",
            ModelKind::Image,
            bad_moss.config.transformer.clone(),
            64 * MIB,
            256 * MIB,
            ResidencyMode::ResidentDit,
        );
        let mut bad_dev = MossResidentDevice::pending_single(
            bad_moss.clone(),
            bad_spec,
            None,
            Some(baseline_cache),
        );
        let mut err_run1 = start_moss_run_on_device(
            &mut bad_dev,
            bad_moss.clone(),
            &[1, 2],
            &[3],
            64,
            64,
            &[],
            None,
            64 * MIB,
            plan,
            25,
            &[],
            true,
        )
        .unwrap();
        let mut err_run2 = start_moss_run_on_device(
            &mut bad_dev,
            bad_moss,
            &[2, 1],
            &[3],
            64,
            64,
            &[],
            None,
            64 * MIB,
            plan,
            26,
            &[],
            true,
        )
        .unwrap();
        assert_eq!(bad_dev.state.borrow().open_flight.as_ref().unwrap().waiters, 2);
        assert_eq!(bad_dev.resident_memory().wired, 64 * MIB);
        loop {
            match err_run1.advance_stage() {
                Ok(None) => {
                    if err_run1.waiting_io() {
                        std::thread::yield_now();
                    }
                }
                Ok(Some(_)) => panic!("missing transformer must fail OpenResidentModel"),
                Err(_) => break,
            }
        }
        assert!(bad_dev.state.borrow().open_flight.is_none());
        assert_eq!(bad_dev.resident_memory().wired, 0);
        assert_eq!(arbiter.active_slot_count(), baseline_slots);
        assert!(err_run2.advance_stage().is_err());
        drop(err_run1);
        drop(err_run2);
        assert!(bad_dev.state.borrow().open_flight.is_none());
        assert_eq!(arbiter.active_slot_count(), baseline_slots);

        // Verify RAII waiter guard decrements waiters and clears open_flight on drop even if
        // open_flight was not taken (for example when acquire_slot fails before spawning).
        {
            let fid1 = bad_dev.state.borrow_mut().ensure_open_flight().unwrap();
            let guard1 = MossOpenWaiterGuard::new(bad_dev.state.clone(), fid1);
            let fid2 = bad_dev.state.borrow_mut().ensure_open_flight().unwrap();
            let guard2 = MossOpenWaiterGuard::new(bad_dev.state.clone(), fid2);
            assert_eq!(fid1, fid2);
            assert_eq!(bad_dev.state.borrow().open_flight.as_ref().unwrap().waiters, 2);
            assert_eq!(bad_dev.resident_memory().wired, 64 * MIB);
            drop(guard1);
            assert_eq!(bad_dev.state.borrow().open_flight.as_ref().unwrap().waiters, 1);
            drop(guard2);
        }
        assert!(bad_dev.state.borrow().open_flight.is_none());
        assert_eq!(bad_dev.resident_memory().wired, 0);
        assert_eq!(arbiter.active_slot_count(), baseline_slots);
    }

    #[test]
    fn moss_plan_remains_read_only_without_disk_scan_or_gpu_alloc() {
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        const MIB: u64 = 1 << 20;
        let dir = tempfile::tempdir().unwrap();
        let moss = make_synthetic_configured_moss(
            dir.path(),
            ResidencyMode::StagedStreaming,
            PrecisionMode::Auto,
        );
        let arbiter = vesperforge::governor::WiredLimitArbiter::global();
        let baseline_slots = arbiter.active_slot_count();

        let images = NativeImages::from_catalog(
            BTreeMap::from([(
                "moss-plan".into(),
                CatalogImageEntry {
                    config: moss.config.clone(),
                    precision: PrecisionMode::Auto,
                    residency: ResidencyMode::StagedStreaming,
                    lane_memory: Memory { wired: 64 * MIB, peak: 256 * MIB },
                },
            )]),
            BTreeMap::new(),
            None,
            None,
        )
        .unwrap();

        // Remove weight bodies after catalog construction so any full weight scan in plan() would fail.
        std::fs::remove_file(&moss.config.text_encoder).unwrap();
        std::fs::remove_file(&moss.config.transformer).unwrap();

        let (PreparedImage::Device(stage), _details) = images
            .plan(
                ImageJob::Generate {
                    model: "moss-plan".into(),
                    prompt: "hello world".into(),
                    negative_prompt: Some("neg".into()),
                    size: vesperforge::protocol::ImageSizeSpec::Exact { width: 512, height: 512 },
                    base: None,
                    mask: None,
                    controls: Vec::new(),
                    references: Vec::new(),
                    strength: None,
                    loras: Vec::new(),
                    post_processors: Vec::new(),
                    seed: Some(1),
                    options: crate::backend::GenerationOptions::default(),
                },
                None,
            )
            .unwrap()
        else {
            panic!("expected device stage from moss plan");
        };
        assert_eq!(stage.model_id, "moss-plan");
        assert_eq!(arbiter.active_slot_count(), baseline_slots);
    }

    #[test]
    fn inkling2_rot4_budget_bills_prompt_bf16_and_decode_growth_rot4() {
        let global_slots = 8u64;
        let bf16_per_token = global_slots * load_policy::INKLING2_BF16_KV_BYTES_PER_SLOT_TOKEN;
        let rot4_per_token = global_slots * load_policy::INKLING2_ROT4_KV_BYTES_PER_SLOT_TOKEN;
        let bf16_delta_per_token = bf16_per_token - rot4_per_token;
        let fixed_rings_and_sconv = 256u64 << 20;
        let bf16_base = fixed_rings_and_sconv + 4095 * bf16_per_token;
        let rot4_base = fixed_rings_and_sconv
            + 4095 * rot4_per_token
            + 3 * 4096 * bf16_delta_per_token
            + load_policy::INKLING2_ROT4_SEAL_STAGING_BYTES;
        let rot4 = Inkling2Rot4LaneMemory {
            rot4_base,
            rot4_per_token,
            bf16_delta_per_token,
        };
        let prompt_1m = 1_048_576usize;
        let gen_4k = 4_096u64;

        let bf16_budget = LaneBudget {
            base: bf16_base,
            per_token: bf16_per_token,
            step_tokens: 4096,
            max_tokens: prompt_1m as u64 + gen_4k,
            growth_peak_per_token: 0,
            deepseek41: None,
            qsa_paged: None,
        };
        let bf16_1m = bf16_budget.memory(prompt_1m as u64).unwrap();

        // Conservative billing (restored_v2_tokens = 0): both wired and peak bill every
        // prompt token at 100% BF16 while decode growth beyond the prompt pays 8,448 B/tok.
        let mut rot4_budget = bf16_budget;
        apply_inkling2_rot4_budget(&mut rot4_budget, rot4, prompt_1m, 0);
        let rot4_1m = rot4_budget.memory(prompt_1m as u64).unwrap();
        assert_eq!(rot4_1m.wired, rot4_1m.peak);
        assert!(rot4_1m.wired >= bf16_1m.wired);
        assert!(rot4_1m.peak >= bf16_1m.peak);
        let rot4_1m_4k = rot4_budget.memory(prompt_1m as u64 + gen_4k).unwrap();
        assert_eq!(rot4_1m_4k.wired - rot4_1m.wired, gen_4k * 8_448);
        assert_eq!(rot4_1m_4k.peak - rot4_1m.peak, gen_4k * 8_448);
    }

    #[test]
    fn inkling2_rot4_prepare_and_finalize_loaded_cover_phase_a_and_bf16_fallback() {
        struct EnvGuard(&'static str, Option<std::ffi::OsString>);
        impl Drop for EnvGuard {
            fn drop(&mut self) {
                match self.1.take() {
                    Some(val) => unsafe { std::env::set_var(self.0, val) },
                    None => unsafe { std::env::remove_var(self.0) },
                }
            }
        }
        let _arbiter_guard = crate::native::global_arbiter_test_lock();
        let prev_plan = std::env::var_os("VESPERFORGE_CANDIDATE_PLAN");
        let _plan_guard = EnvGuard("VESPERFORGE_CANDIDATE_PLAN", prev_plan);
        unsafe { std::env::set_var("VESPERFORGE_CANDIDATE_PLAN", "0x100") };

        let fixture = inkling2_fixture::session_fixture();
        let gib = 1u64 << 30;
        let limits = || Some([64 * gib, 56 * gib, 1, 0]);
        let config = TextModelConfig {
            id: "inkling2-rot4-test".into(),
            checkpoint: fixture.0.clone(),
            lane_base_bytes: None,
            lane_bytes_per_token: None,
            lane_reserve_tokens: 4096,
            precision: PrecisionMode::Auto,
            convert_target: None,
            quant_cache_dir: None,
            draft_model: None,
            draft_quant: None,
        };
        let native = NativeText::load_with_host(config, None, None, 1, None, limits).unwrap();
        let store: Arc<dyn ContextStoreBackend> = Arc::new(NoContextStore);
        let make_req = |max_output_tokens: u64| TextRequest {
            scope: ContextScope::Durable,
            context_store: Arc::clone(&store),
            id: "inkling2-rot4-test".into(),
            model: native.models().remove(0),
            input: json!("hello"),
            instructions: None,
            reasoning: Value::Null,
            history: Vec::new(),
            tools: Vec::new(),
            tool_choice: json!("auto"),
            parallel_tool_calls: true,
            sampling: vesperforge::protocol::SamplingSpec {
                max_output_tokens: Some(max_output_tokens),
                ..Default::default()
            },
            precision: Some(PrecisionMode::Auto),
            generate: true,
        };

        // Phase A (Cold): short output already includes the +132 MiB seal staging overhead.
        let mut cold_short = native.prepare(make_req(64)).unwrap();
        let prompt_len = cold_short.lane.open.prompt.len() as u64;
        assert_eq!(cold_short.budget.per_token, 8_448);
        let bf16_short_budget = native.lane_budget(None, cold_short.budget.max_tokens);
        let reserved_short = cold_short.budget.reserve(prompt_len);
        let cold_short_mem = cold_short.budget.memory(reserved_short).unwrap();
        let bf16_short_mem = bf16_short_budget.memory(reserved_short).unwrap();
        assert!(
            cold_short_mem.wired
                >= bf16_short_mem.wired + load_policy::INKLING2_ROT4_SEAL_STAGING_BYTES
        );

        // Phase A (Cold): long generation bills decode growth at 8,448 B/tok.
        let cold_long = native.prepare(make_req(65_536)).unwrap();
        assert_eq!(cold_long.budget.per_token, 8_448);
        let reserved_long = cold_long.budget.reserve(prompt_len);
        let cold_long_mem = cold_long.budget.memory(reserved_long).unwrap();
        let bf16_long_mem = native
            .lane_budget(None, cold_long.budget.max_tokens)
            .memory(reserved_long)
            .unwrap();
        assert!(cold_long_mem.wired > bf16_long_mem.wired || reserved_long > prompt_len + 16_384);
        assert_eq!(
            cold_long.budget.memory(prompt_len + 65_536).unwrap().wired
                - cold_long.budget.memory(prompt_len).unwrap().wired,
            65_536 * 8_448
        );

        // Populate loaded Inkling-2 metadata and verify Phase A Loaded and Phase C BF16 fallback.
        {
            let mut guard = native.loaded.write().unwrap();
            guard.0 = 1;
            guard.1 = Some(LoadedMeta {
                resident: Memory::default(),
                layout: TextLayout::synthetic_for_kind(vesperforge::precision::ModelKind::Inkling2),
                width: 1,
                streaming_weights: StreamingWeights::default(),
                dflash2_loaded: false,
                has_qwen27_dflash2_nax_qmv: false,
                has_nax_sdpa: true,
                has_inkling2_rot4_kv: true,
            });
        }
        let mut loaded_rot4 = native.prepare(make_req(64)).unwrap();
        assert_eq!(loaded_rot4.budget.per_token, 8_448);
        assert!(loaded_rot4.lane.open.plan.contains(Plan::K_INKLING2_ROT4_KV));
        native
            .finalize_loaded("inkling2-rot4-test", &ContextScope::Durable, store.as_ref(), &mut loaded_rot4)
            .unwrap();
        assert_eq!(loaded_rot4.budget.per_token, 8_448);
        assert!(loaded_rot4.lane.open.plan.contains(Plan::K_INKLING2_ROT4_KV));

        // Simulate fallback when device lacks rotated 4-bit KV: Phase C restores full BF16 budget.
        {
            let mut guard = native.loaded.write().unwrap();
            guard.1.as_mut().unwrap().has_inkling2_rot4_kv = false;
        }
        native
            .finalize_loaded("inkling2-rot4-test", &ContextScope::Durable, store.as_ref(), &mut cold_short)
            .unwrap();
        assert!(!cold_short.lane.open.plan.contains(Plan::K_INKLING2_ROT4_KV));
        assert_eq!(cold_short.budget.per_token, 8 * 4_096);
    }
}
