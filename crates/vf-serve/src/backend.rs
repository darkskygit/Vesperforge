use crate::governor::DualGateBudget;
use crate::protocol::{ImageSizeSpec, MossLoraLayer, ReplaySeg, ReplaySegKind, SamplingSpec, SemanticEvent};
use crate::registry::ModelSpec;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;
use vesperforge::{
    chat::GenerationDefaults,
    grammar::TokenMask,
    image_job::ProcessorSpec,
    precision::ImagePrecision,
    text_engine::{LaneSpec, Opened},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FaultStage {
    AdmissionPreflight,
    L3Exhausted,
    QueueWait,
    QueueFull,
    ModelLoad,
    UnloadBarrier,
    LaneGrowth,
    ServerDraining,
    DeviceFault,
    RuntimeExecution,
}

#[derive(Clone, Debug)]
pub struct Fault {
    pub code: &'static str,
    pub message: String,
    pub(crate) pointer: String,
    pub retryable: Option<bool>,
    pub retry_after_seconds: Option<u64>,
    pub stage: Option<FaultStage>,
}

impl Fault {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            pointer: String::new(),
            retryable: None,
            retry_after_seconds: None,
            stage: None,
        }
    }

    pub fn with_retry(
        mut self,
        retryable: bool,
        retry_after_seconds: Option<u64>,
        stage: FaultStage,
    ) -> Self {
        self.retryable = Some(retryable);
        self.retry_after_seconds = if retryable { retry_after_seconds } else { None };
        self.stage = Some(stage);
        self
    }

    pub(crate) fn at(mut self, pointer: impl Into<String>) -> Self {
        self.pointer = pointer.into();
        self
    }

    pub(crate) fn internal() -> Self {
        Self::new(
            "internal_error",
            "The server could not complete the operation",
        )
    }
}

pub(crate) fn context_length_exceeded() -> Fault {
    Fault::new(
        "context_length_exceeded",
        "Input and generation exceed the checkpoint context window",
    )
}

pub type Result<T> = std::result::Result<T, Fault>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    pub wired: u64,
    pub peak: u64,
}

impl Memory {
    /// The smallest budget that covers either of two amounts.
    pub(crate) fn max(self, other: Self) -> Self {
        Self { wired: self.wired.max(other.wired), peak: self.peak.max(other.peak) }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Model {
    pub id: String,
    pub max_position_embeddings: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Turn {
    pub input: Value,
    pub output: Vec<Value>,
    pub replay: Vec<ReplaySeg>,
    pub tip: Option<[u8; 32]>,
}

/// A context hint may be reused only within the same scope unless it is durable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContextScope {
    Durable,
    Ephemeral(String),
}

/// Optional accelerator for replay. SQLite remains authoritative when a tip is missing.
pub trait ContextStoreBackend: Send + Sync + 'static {
    fn contains_tip(&self, scope: &ContextScope, key: &[u8; 32]) -> bool;

    /// The session snapshots a request in `scope` reads and writes, when the backend keeps them.
    fn session_scope(&self, _scope: &ContextScope) -> Option<vesperforge::session_cache::CacheScope> {
        None
    }

    /// Collect durable snapshots on a blocking maintenance worker.
    fn collect_gc(&self, _max_bytes: u64) -> Result<()> {
        Ok(())
    }

    /// Enqueue eviction of an ephemeral scope. This must not block the transport.
    fn release_scope(&self, scope: &ContextScope);
}

pub struct NoContextStore;

impl ContextStoreBackend for NoContextStore {
    fn contains_tip(&self, _: &ContextScope, _: &[u8; 32]) -> bool {
        false
    }
    fn release_scope(&self, _: &ContextScope) {}
}

#[derive(Clone)]
pub struct TextRequest {
    pub scope: ContextScope,
    pub context_store: Arc<dyn ContextStoreBackend>,
    pub id: String,
    pub model: Model,
    pub input: Value,
    pub instructions: Option<String>,
    pub reasoning: Value,
    pub history: Vec<Turn>,
    pub tools: Vec<Value>,
    pub tool_choice: Value,
    pub parallel_tool_calls: bool,
    pub sampling: SamplingSpec,
    pub generate: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GenerationOptions {
    pub steps: Option<usize>,
    pub cfg: Option<f32>,
    pub sampler: Option<String>,
    // Omit an absent value so the request hash behind an idempotency key stays the same.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub precision: Option<ImagePrecision>,
}

impl GenerationOptions {
    fn is_empty(&self) -> bool {
        self.steps.is_none() && self.cfg.is_none() && self.sampler.is_none() && self.precision.is_none()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case")]
pub enum ImageJob {
    Generate {
        model: String,
        prompt: String,
        #[serde(default)]
        negative_prompt: Option<String>,
        size: ImageSizeSpec,
        base: Option<String>,
        mask: Option<String>,
        controls: Vec<Value>,
        references: Vec<String>,
        strength: Option<f32>,
        #[serde(default)]
        loras: Vec<MossLoraLayer>,
        #[serde(default)]
        post_processors: Vec<ProcessorSpec>,
        seed: Option<u64>,
        #[serde(flatten, default, skip_serializing_if = "GenerationOptions::is_empty")]
        options: GenerationOptions,
    },
    Upscale {
        model: String,
        input: String,
        scale: Option<u32>,
        #[serde(default)]
        tile_size: Option<u32>,
    },
}

#[derive(Serialize)]
pub struct ImageIssue {
    pub pointer: String,
    pub severity: &'static str,
    pub code: &'static str,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kept_byte_len: Option<usize>,
}

#[derive(Default)]
pub struct ImageDetails {
    pub effective: Value,
    pub loras: Vec<Value>,
    pub warnings: Vec<ImageIssue>,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[repr(u8)]
#[serde(rename_all = "snake_case")]
pub enum ImageStage {
    Queued,
    LoadingModel,
    EncodingPrompt,
    Denoising,
    DecodingVae,
    Upscaling,
}

pub struct Asset {
    pub media_type: &'static str,
    pub bytes: Vec<u8>,
}

/// Host-resident intermediate image frame transferred between `gen` and `upscale`
/// stages via the bounded `HandoffPool` without holding two models on the GPU.
pub enum HandoffPixels {
    RgbF32(Vec<f32>),
    U8(Vec<u8>),
}

pub struct HandoffFrame {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub data: HandoffPixels,
}

impl HandoffFrame {
    pub fn byte_len(&self) -> usize {
        match &self.data {
            HandoffPixels::RgbF32(values) => values.len().saturating_mul(std::mem::size_of::<f32>()),
            HandoffPixels::U8(bytes) => bytes.len(),
        }
    }
}

pub enum ImageStageOutput {
    Asset(Asset),
    Handoff(HandoffFrame),
}

/// Explicit device-thread-owned resident image or upscale model handle.
pub trait ImageDevice: 'static {
    fn unload(&mut self) -> std::result::Result<(), String> {
        Ok(())
    }

    /// Release L1 caches (for example prompt conditioning) and return reclaimed bytes.
    fn evict_l1(&mut self) -> u64 {
        0
    }
    /// Current L1 cache bytes held by this device.
    fn l1_resident_bytes(&self) -> u64 {
        0
    }
    /// Enforce a dynamic L1 byte ceiling derived from remaining server headroom.
    fn set_l1_budget_bytes(&mut self, _max_bytes: u64) {}
    /// Total persistent resident footprint charged while cached on `vf-device`.
    fn resident_memory(&self) -> Memory {
        Memory::default()
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
}

/// Device-backed image or upscale stage ready for execution on `vf-device`.
pub struct PreparedStage {
    pub model_id: String,
    pub memory: Memory,
    pub load_if_single: Option<Box<dyn FnOnce() -> Result<Box<dyn ImageDevice>> + Send>>,
    pub start: Box<dyn FnOnce(&mut dyn ImageDevice) -> Result<Box<dyn ImageRun>> + Send>,
}

/// Downstream upscale stage consuming a host `HandoffFrame` produced by stage 1.
pub struct PreparedUpscaleStage {
    pub model_id: String,
    pub memory: Memory,
    pub max_following_handoff_bytes: usize,
    pub load_if_single: Option<Box<dyn FnOnce() -> Result<Box<dyn ImageDevice>> + Send>>,
    pub start:
        Box<dyn FnOnce(&mut dyn ImageDevice, HandoffFrame, bool) -> Result<Box<dyn ImageRun>> + Send>,
}

/// Multi-stage `gen -> upscale` pipeline exchanging only bounded host frames between stages.
pub struct PreparedPipeline {
    pub gen_stage: PreparedStage,
    pub handoff_bytes: usize,
    pub upscale_stages: Vec<PreparedUpscaleStage>,
}

pub enum PreparedImage {
    Standalone(Prepared<dyn ImageRun>),
    Device(PreparedStage),
    GenThenUpscale(PreparedPipeline),
}

/// Build device-thread-local work. Preparation must not allocate GPU state.
pub struct Prepared<T: ?Sized> {
    pub memory: Memory,
    pub start: Box<dyn FnOnce() -> Result<Box<T>> + Send>,
}

/// Memory of one text lane: fixed bytes plus bytes per context token. A lane reserves its
/// prompt and up to `step_tokens` more, and reserves the next step when it grows past that.
#[derive(Clone, Copy, Debug)]
pub struct LaneBudget {
    pub base: u64,
    pub per_token: u64,
    pub step_tokens: u64,
    /// The most context tokens the lane can hold: its prompt and output limit.
    pub max_tokens: u64,
    /// Transient extra peak per token while one attention layer replaces its KV and index slab.
    pub growth_peak_per_token: u64,
    /// DeepSeek slab growth and Engram staging for this lane.
    pub deepseek41: Option<vesperforge::load_policy::DeepSeek41LaneMemory>,
}

impl LaneBudget {
    /// Tokens to reserve for a lane that holds `tokens`.
    pub fn reserve(&self, tokens: u64) -> u64 {
        tokens.saturating_add(self.step_tokens).min(self.max_tokens).max(tokens)
    }

    pub fn memory(&self, tokens: u64) -> Option<Memory> {
        let wired = self.per_token.checked_mul(tokens)?.checked_add(self.base)?;
        let peak = match self.deepseek41 {
            Some(deepseek) => wired
                .checked_add(deepseek.copy_history_host_bytes())?
                .checked_add(deepseek.slab_growth_peak_bytes(tokens))?
                .checked_add(deepseek.cold_read_peak_bytes(tokens))?
                .checked_add(deepseek.forward_workspace_peak_bytes(tokens))?,
            None => wired.checked_add(self.growth_peak_per_token.checked_mul(tokens)?)?,
        };
        Some(Memory { wired, peak })
    }
}

/// A text request ready for the device thread. Preparation renders and tokenizes the input,
/// compiles grammars and reads any prompt snapshot on a worker thread.
pub struct PreparedText {
    pub lane: LaneSpec,
    pub budget: LaneBudget,
    pub run: Box<dyn TextRun>,
}

/// Whether a probe could estimate the snapshot reuse of a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheStatus {
    /// The cache index gave the reuse that the request would restore if it ran now.
    Estimated,
    /// The request cannot restore snapshots: no context store or no snapshot keys.
    Disabled,
    /// The model is not resident, so its snapshot keys are not known.
    Unknown,
}

/// The snapshot reuse a request would get if it ran now. The cache and the resident model
/// can change before it runs, so this is a hint and not a promise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct CacheProbe {
    pub status: CacheStatus,
    pub input_tokens: Option<u64>,
    pub reusable_tokens: Option<u64>,
}

impl CacheProbe {
    pub fn estimated(input_tokens: u64, reusable_tokens: u64) -> Self {
        Self { status: CacheStatus::Estimated, input_tokens: Some(input_tokens), reusable_tokens: Some(reusable_tokens) }
    }

    pub fn disabled(input_tokens: u64) -> Self {
        Self { status: CacheStatus::Disabled, input_tokens: Some(input_tokens), reusable_tokens: Some(0) }
    }

    pub fn unknown(input_tokens: u64) -> Self {
        Self { status: CacheStatus::Unknown, input_tokens: Some(input_tokens), reusable_tokens: None }
    }
}

pub trait TextEngineBackend: Send + Sync + 'static {
    fn models(&self) -> Vec<Model>;
    fn input_modalities(&self, _model_id: &str) -> Vec<&'static str> {
        vec!["text"]
    }
    /// Resident memory footprint `(memory, measurement)` for `model_id` in single-model mode,
    /// where `measurement` is `"measured"` or `"estimated"`.
    fn resident_memory(&self, _model_id: &str) -> (Memory, &'static str) {
        (Memory::default(), "estimated")
    }
    fn supports_numeric_reasoning_effort(&self, _model_id: &str) -> bool {
        false
    }
    fn generation_defaults(&self, _model_id: &str) -> GenerationDefaults {
        GenerationDefaults::default()
    }
    fn prepare(&self, request: TextRequest) -> Result<PreparedText>;
    /// Prepare a request whose input may need to be rendered again after admission.
    fn prepare_retained(&self, request: &TextRequest) -> Result<PreparedText> {
        self.prepare(request.clone())
    }
    /// Bind resident-generation device layout, precision plan, MTP eligibility, and
    /// snapshot metadata during Phase C after the model is guaranteed to be loaded.
    fn finalize_loaded(
        &self,
        _model_id: &str,
        _scope: &ContextScope,
        _context_store: &dyn ContextStoreBackend,
        _prepared: &mut PreparedText,
    ) -> Result<()> {
        Ok(())
    }
    /// Estimate the snapshot reuse of `request` from the cache index alone. It must not load a
    /// model, read snapshot payloads, reserve memory or change what the cache keeps.
    fn probe_cache(&self, _request: &TextRequest) -> Result<CacheProbe> {
        Ok(CacheProbe { status: CacheStatus::Unknown, input_tokens: None, reusable_tokens: None })
    }
    fn checkpoint_revision(&self, _model_id: &str) -> Option<u64> {
        None
    }
    fn weights_digest(&self, _model_id: &str) -> Option<String> {
        None
    }
}

pub trait ImageEngineBackend: Send + Sync + 'static {
    fn available(&self) -> bool {
        true
    }
    fn prepare(&self, request: ImageJob) -> Result<Prepared<dyn ImageRun>>;
    fn prepare_on_device(&self, request: ImageJob) -> Result<PreparedImage> {
        self.prepare(request).map(PreparedImage::Standalone)
    }
    fn prepare_with_details(&self, request: ImageJob) -> Result<(PreparedImage, ImageDetails)> {
        let (model, seed) = match &request {
            ImageJob::Generate { model, seed, .. } => (model, *seed),
            ImageJob::Upscale { model, .. } => (model, None),
        };
        let effective = serde_json::json!({"model": model, "seed": seed});
        Ok((self.prepare_on_device(request)?, ImageDetails { effective, ..Default::default() },
        ))
    }

    /// Validate and prepare `request` for a plan that never runs. `changed` describes the
    /// requested model when its checkpoint changed on disk and the device has not taken it over.
    /// Prepare against that checkpoint without publishing it.
    fn plan(
        &self,
        request: ImageJob,
        _changed: Option<(&ModelSpec, &DualGateBudget)>,
    ) -> Result<(PreparedImage, ImageDetails)> {
        self.prepare_with_details(request)
    }

    fn image_capabilities(&self, _id: &str, family: &str, digest: &str) -> Value {
        crate::native::image_capabilities(family, digest, None, ImagePrecision::default())
    }

    fn loras(&self, _model: Option<&str>) -> LoraListing {
        LoraListing { data: Vec::new(), complete: true }
    }
}

/// Adapter files an image backend found. `complete` is false when part of a directory could not be read.
#[derive(Debug)]
pub struct LoraListing {
    pub data: Vec<Value>,
    pub complete: bool,
}

pub(crate) fn replay_reasoning_tokens(replay: &[ReplaySeg]) -> u64 {
    replay.iter()
        .filter(|segment| segment.kind == ReplaySegKind::Reasoning)
        .map(|segment| segment.token_ids.len() as u64)
        .sum()
}

pub enum TextStep {
    Decode(Vec<SemanticEvent>),
    Finished {
        events: Vec<SemanticEvent>,
        terminal: SemanticEvent,
    },
}

/// The protocol state of one text request on the device thread. The scheduler feeds it the
/// tokens its lane commits, in order, and it decides the events and the end of the response.
/// Interrupting closes the lane, which leaves nothing to roll back.
pub trait TextRun: Send {
    /// Count generated reasoning tokens, excluding the prompt's reasoning prefix.
    fn reasoning_tokens(&self, replay: &[ReplaySeg]) -> u64 {
        replay_reasoning_tokens(replay)
    }

    fn checkpoint_revision(&self) -> Option<u64> {
        None
    }
    /// The prompt is in the lane and `token` is its first output token.
    fn start(&mut self, opened: Opened, token: u32) -> Result<TextStep>;
    /// The next committed output token.
    fn accept(&mut self, token: u32) -> Result<TextStep>;
    /// Prefill restarted after reading a damaged snapshot.
    fn snapshot_miss(&mut self) {}

    /// A complete prompt snapshot is stored or queued under `tip`.
    fn captured(&mut self, _tip: [u8; 32]) {}
    /// Tokens the output grammar allows next.
    fn mask(&self) -> Option<Arc<TokenMask>> {
        None
    }
    /// Optional multi-step grammar constraint for greedy constrained speculative verification.
    fn constraint(&self) -> Option<vesperforge::grammar::Constraint> {
        None
    }
    /// Finish a partially generated response when its memory lease cannot grow.
    fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep>;
    fn interrupt(&mut self) -> SemanticEvent;
}

pub trait ImageRun {
    fn step_progress(&self) -> Option<(u32, u32)> {
        None
    }
    fn stage(&self) -> ImageStage {
        ImageStage::Denoising
    }

    fn advance(&mut self) -> Result<Option<Asset>>;
    fn advance_stage(&mut self) -> Result<Option<ImageStageOutput>> {
        Ok(self.advance()?.map(ImageStageOutput::Asset))
    }
    fn cancel(&mut self) {}
    fn abort(&mut self) {
        self.cancel();
    }
}
