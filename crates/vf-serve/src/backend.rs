use crate::protocol::{ImageSizeSpec, MossLoraLayer, ReplaySeg, SamplingSpec, SemanticEvent};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;
use vesperforge::image_job::ProcessorSpec;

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

#[derive(Clone, Copy, Debug, Default)]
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

/// Build a device-thread-local session. Preparation must not allocate GPU state.
pub struct Prepared<T: ?Sized> {
    pub memory: Memory,
    pub start: Box<dyn FnOnce() -> Result<Box<T>> + Send>,
}

pub trait TextEngineBackend: Send + Sync + 'static {
    fn models(&self) -> Vec<Model>;
    fn prepare(&self, request: TextRequest) -> Result<Prepared<dyn TextRun>>;
}

pub trait ImageEngineBackend: Send + Sync + 'static {
    fn available(&self) -> bool {
        true
    }
    fn prepare(&self, request: ImageJob) -> Result<Prepared<dyn ImageRun>>;
}

pub enum TextStep {
    Prefill,
    Decode(Vec<SemanticEvent>),
    Finished {
        events: Vec<SemanticEvent>,
        terminal: SemanticEvent,
    },
}

/// Each call returns after its device completion fence. Events cross the commit
/// frontier before they leave the backend. Interrupt must release or restore the turn.
pub trait TextRun {
    fn advance(&mut self) -> Result<TextStep>;
    fn interrupt(&mut self) -> SemanticEvent;
    fn commit(&mut self) -> Result<()> {
        Ok(())
    }
}

pub trait ImageRun {
    fn advance(&mut self) -> Result<Option<Asset>>;
    fn cancel(&mut self) {}
}
