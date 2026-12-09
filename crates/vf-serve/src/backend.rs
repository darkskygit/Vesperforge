use crate::protocol::{ImageSizeSpec, MossLoraLayer, ReplaySeg, SamplingSpec, SemanticEvent};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;
use vesperforge::{
    grammar::TokenMask,
    image_job::ProcessorSpec,
    text_engine::{LaneSpec, Opened},
};

#[derive(Clone, Debug)]
pub struct Fault {
    pub code: &'static str,
    pub message: String,
}

impl Fault {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    pub(crate) fn internal() -> Self {
        Self::new(
            "internal_error",
            "The server could not complete the operation",
        )
    }
}

pub type Result<T> = std::result::Result<T, Fault>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    pub wired: u64,
    pub peak: u64,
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
    },
    Upscale {
        model: String,
        input: String,
        scale: Option<u32>,
        #[serde(default)]
        tile_size: Option<u32>,
    },
}

pub struct Asset {
    pub media_type: &'static str,
    pub bytes: Vec<u8>,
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
            None => wired,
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

pub trait TextEngineBackend: Send + Sync + 'static {
    fn models(&self) -> Vec<Model>;
    fn prepare(&self, request: TextRequest) -> Result<PreparedText>;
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
    fn weights_digest(&self, _model_id: &str) -> Option<String> {
        None
    }
}

pub trait ImageEngineBackend: Send + Sync + 'static {
    fn available(&self) -> bool {
        true
    }
    fn prepare(&self, request: ImageJob) -> Result<Prepared<dyn ImageRun>>;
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
    /// The prompt is in the lane and `token` is its first output token.
    fn start(&mut self, opened: Opened, token: u32) -> Result<TextStep>;
    /// The next committed output token.
    fn accept(&mut self, token: u32) -> Result<TextStep>;
    /// A complete prompt snapshot is stored or queued under `tip`.
    fn captured(&mut self, _tip: [u8; 32]) {}
    /// Tokens the output grammar allows next.
    fn mask(&self) -> Option<Arc<TokenMask>> {
        None
    }
    /// Finish a partially generated response when its memory lease cannot grow.
    fn finish_on_memory_pressure(&mut self, fault: Fault) -> Result<TextStep>;
    fn interrupt(&mut self) -> SemanticEvent;
}

pub trait ImageRun {
    fn advance(&mut self) -> Result<Option<Asset>>;
    fn cancel(&mut self) {}
}
