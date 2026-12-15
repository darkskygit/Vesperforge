//! Transport independent model contract and the pure context projector.

pub(crate) mod usage;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use vf_harness_proto::events::RunProgressStage;
use vf_harness_proto::models::{ModelCatalogStatus, ModelStatus};
use vf_harness_proto::tree::{BlobRef, Node, NodeKind};

use super::{KernelError, SessionKernel};
use crate::builtin::rules_skills;
use crate::ext::{BoxFuture, ToolSpec};

/// One projected conversation message.
#[derive(Clone, Debug, PartialEq)]
pub enum Message {
    System {
        text: String,
    },
    User {
        text: String,
        steered: bool,
        /// Images attached to this message, in attachment order.
        images: Vec<ImagePart>,
    },
    Assistant {
        reasoning: String,
        opaque: Option<Vec<u8>>,
        text: String,
        tool_calls: Vec<ToolCallReq>,
    },
    ToolResult {
        call_id: String,
        content: String,
        is_error: bool,
    },
}

/// One image a user attached, with the bytes read from the blob store.
#[derive(Clone, Debug, PartialEq)]
pub struct ImagePart {
    pub mime: String,
    pub data: Arc<[u8]>,
}

/// A tool call the model asked for.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCallReq {
    pub call_id: String,
    pub name: String,
    pub args: Value,
    /// Provider thought signature carried by the call itself. It must go back verbatim.
    pub thought: Option<String>,
}

pub use vf_harness_proto::models::{Effort, ModelSelection};

/// A requested change of the selection. A model change without an effort resets it to `Auto`.
/// An effort without a model change keeps the current model.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ModelChoice {
    pub model: Option<String>,
    pub effort: Option<Effort>,
}

pub(crate) const MODEL_SELECTION_SOURCE: &str = "model_selection";

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct ModelOption {
    pub id: String,
    /// Encodable named values. A nonempty list also permits Auto.
    #[serde(default)]
    pub efforts: Vec<Effort>,
    /// What the inference server last reported for the model. Empty for a server without a
    /// model lifecycle.
    #[serde(flatten, default)]
    pub status: ModelStatus,
}

/// Advertised context windows in tokens, keyed by public catalog ID.
pub type ModelWindows = BTreeMap<String, Option<u64>>;

/// One read of the server's model list: the windows and the runtime status of each model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelMetadata {
    pub windows: ModelWindows,
    pub status: ModelCatalogStatus,
}

/// Published model metadata and its background fetch, shared by kernel clones.
#[derive(Default)]
pub(super) struct ModelWindowCache {
    windows: Option<Arc<ModelWindows>>,
    status: Option<Arc<ModelCatalogStatus>>,
    worker: Option<tokio::task::JoinHandle<()>>,
}

impl ModelWindowCache {
    fn store(&mut self, metadata: Option<ModelMetadata>) {
        match metadata {
            Some(metadata) => {
                self.windows = Some(Arc::new(metadata.windows));
                self.status = Some(Arc::new(metadata.status));
            }
            None => {
                self.windows = None;
                self.status = None;
            }
        }
    }
}

impl Drop for ModelWindowCache {
    fn drop(&mut self) {
        if let Some(worker) = &self.worker {
            worker.abort();
        }
    }
}

/// Whether the catalog was pinned on the command line or discovered dynamically from the backend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CatalogMode {
    Pinned,
    Dynamic,
}

#[derive(Clone, Debug, Default)]
struct CatalogState {
    models: Vec<ModelOption>,
    default_id: Option<String>,
}

/// Model choices for the kernel, either pinned at startup or refreshed dynamically from `/models`.
pub struct ModelCatalog {
    state: RwLock<CatalogState>,
    mode: CatalogMode,
    public: bool,
}

impl ModelCatalog {
    pub fn new(
        models: Vec<String>,
        efforts: impl Fn(&str) -> Vec<Effort>,
    ) -> Result<Self, &'static str> {
        if models.is_empty() {
            return Err("a model is required");
        }
        let multiple = models.len() > 1;
        let mut seen = HashSet::new();
        let models: Vec<_> = models
            .into_iter()
            .filter(|id| seen.insert(id.clone()))
            .collect();
        let public = models.iter().all(|id| is_public_model_id(id));
        if !public && multiple {
            return Err("multiple models require public model IDs");
        }
        let default_id = models.first().cloned();
        Ok(Self {
            state: RwLock::new(CatalogState {
                models: models
                    .into_iter()
                    .map(|id| ModelOption {
                        efforts: if public { efforts(&id) } else { Vec::new() },
                        id,
                        status: ModelStatus::default(),
                    })
                    .collect(),
                default_id,
            }),
            mode: CatalogMode::Pinned,
            public,
        })
    }

    /// Creates an empty dynamic catalog populated from `{base_url}/models`.
    pub fn dynamic() -> Self {
        Self {
            state: RwLock::new(CatalogState::default()),
            mode: CatalogMode::Dynamic,
            public: true,
        }
    }

    pub fn mode(&self) -> CatalogMode {
        self.mode
    }

    pub fn is_dynamic(&self) -> bool {
        self.mode == CatalogMode::Dynamic
    }

    /// Replaces the dynamic catalog options and default model ID. No-op in pinned mode.
    pub fn update_dynamic(&self, models: Vec<ModelOption>, default_id: Option<String>) {
        if self.mode != CatalogMode::Dynamic {
            return;
        }
        let mut guard = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.models = models;
        guard.default_id = default_id;
    }

    pub fn options(&self) -> Vec<ModelOption> {
        if !self.public {
            return Vec::new();
        }
        self.state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .models
            .clone()
    }

    /// Projects endpoint metadata onto the public catalog, retaining unknown windows.
    pub fn model_windows(
        &self,
        mut reported_window: impl FnMut(&str) -> Option<u64>,
    ) -> ModelWindows {
        self.options()
            .iter()
            .map(|option| (option.id.clone(), reported_window(&option.id)))
            .collect()
    }

    pub fn default_selection(&self) -> Option<ModelSelection> {
        let guard = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let model = guard
            .default_id
            .clone()
            .or_else(|| guard.models.first().map(|option| option.id.clone()))?;
        Some(ModelSelection {
            model,
            effort: Effort::Auto,
        })
    }

    pub fn accepts(&self, selection: &ModelSelection) -> bool {
        let guard = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.models.iter().any(|option| {
            option.id == selection.model
                && (selection.effort == Effort::Auto || option.efforts.contains(&selection.effort))
        })
    }

    pub fn is_public(&self) -> bool {
        self.public
    }
}

pub(crate) fn is_public_model_id(model: &str) -> bool {
    fn id_part(part: &str) -> bool {
        let bytes = part.as_bytes();
        bytes.first().is_some_and(u8::is_ascii_alphanumeric)
            && !matches!(bytes, [drive, b':', ..] if drive.is_ascii_alphabetic())
            && bytes
                .iter()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':' | b'@'))
    }

    let mut parts = model.split('/');
    if !parts.next().is_some_and(id_part)
        || !parts.next().is_none_or(id_part)
        || parts.next().is_some()
    {
        return false;
    }
    matches!(std::fs::symlink_metadata(model), Err(err) if err.kind() == std::io::ErrorKind::NotFound)
}

/// The exact destination that can consume a generation's continuation data.
pub struct ModelIdentity {
    pub provider: String,
    pub protocol: String,
    pub model: String,
}

/// One model request.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelRequest {
    pub selection: Option<ModelSelection>,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
    /// Stable per session key that routes requests sharing a prefix to one provider cache.
    pub cache_key: Option<String>,
    /// Sends the same `tools` with `tool_choice: "none"`, so the prompt prefix stays the one a
    /// run step renders while the model answers in text only.
    pub disable_tool_calls: bool,
    /// Asks the backend not to keep the request or its context (`store: false`).
    pub ephemeral_store: bool,
}

/// Volatile streaming output. It never touches the tree.
#[derive(Clone, Debug, PartialEq)]
pub enum Delta {
    Text(String),
    Reasoning(String),
    /// A stage the backend reported, with only the counts it reported.
    Progress(Progress),
}

/// Backend progress of one model call.
#[derive(Clone, Debug, PartialEq)]
pub struct Progress {
    pub stage: RunProgressStage,
    pub completed: Option<u64>,
    pub total: Option<u64>,
    pub percent: Option<f32>,
    pub detail: Option<String>,
}

impl Progress {
    /// A stage with no counts.
    pub fn stage(stage: RunProgressStage) -> Self {
        Self {
            stage,
            completed: None,
            total: None,
            percent: None,
            detail: None,
        }
    }
}

/// Token accounting of one model call. Unknown counts stay `None`. The prompt size is
/// `input + cache_read + cache_write`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Usage {
    /// Prompt tokens neither read from nor written to the provider prompt cache.
    pub input: Option<u64>,
    pub output: Option<u64>,
    pub cache_read: Option<u64>,
    pub cache_write: Option<u64>,
    /// Reasoning tokens the provider reported, a part of the output it bills.
    pub reasoning: Option<u64>,
    pub prefill_tokens: Option<u64>,
    pub prefill_ms: Option<u64>,
    pub prefill_tok_s: Option<f32>,
    pub decode_ms: Option<u64>,
    pub decode_tok_s: Option<f32>,
}

/// Why the provider ended a model turn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    ToolCalls,
    Length,
    ContentFilter,
    #[default]
    Unknown,
}

/// Final output of one model call.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelTurn {
    pub provider: String,
    pub protocol: String,
    pub model: String,
    pub response_id: Option<String>,
    pub reasoning: String,
    /// Provider continuation state for the reasoning block, replayed only to the originating model identity.
    pub opaque: Option<Vec<u8>>,
    pub text: String,
    pub tool_calls: Vec<ToolCallReq>,
    pub usage: Usage,
    pub finish_reason: FinishReason,
}

/// Structured model failure. `kind` is stable: `auth`, `rate_limit`, `network`, `model`, `config`.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelError {
    pub kind: String,
    pub message: String,
}

/// Result status of a read-only prompt cache probe.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheProbeStatus {
    Estimated,
    Disabled,
    #[default]
    Unknown,
}

/// Read-only prompt cache estimate returned by a model backend.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct CacheProbe {
    pub status: CacheProbeStatus,
    pub input_tokens: Option<u64>,
    pub reusable_tokens: Option<u64>,
}

impl CacheProbe {
    pub const fn unknown() -> Self {
        Self {
            status: CacheProbeStatus::Unknown,
            input_tokens: None,
            reusable_tokens: None,
        }
    }
}

/// Optional preview target for a read-only context cache probe.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ContextProbeQuery {
    /// Preview a fork or rollback ending at this node on the branch path.
    pub head: Option<i64>,
    /// Preview the handoff request that compaction would send from the target head.
    #[serde(default)]
    pub handoff: bool,
}

/// Read-only cache probe result tagged with the branch state it measured, so a client can
/// discard stale answers when the branch moves or the model changes.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct ContextProbe {
    pub status: CacheProbeStatus,
    pub input_tokens: Option<u64>,
    pub reusable_tokens: Option<u64>,
    pub head_node_id: Option<i64>,
    pub branch_rev: u64,
    pub model: Option<String>,
}

/// A model backend. It owns its transport. The kernel only sees requests, deltas and turns.
pub trait Model: Send + Sync {
    /// Provider family whose opaque continuation state this backend accepts.
    fn family(&self) -> &str;

    fn catalog(&self) -> Option<&ModelCatalog> {
        None
    }

    /// Queries window metadata. `None` means the lookup failed and can be retried.
    fn model_windows(&self) -> BoxFuture<'_, Option<ModelWindows>> {
        Box::pin(async {
            Some(
                self.catalog()
                    .map_or_else(ModelWindows::new, |catalog| catalog.model_windows(|_| None)),
            )
        })
    }

    /// Queries windows and runtime status in one read. A backend without a model lifecycle
    /// reports its windows and an empty status. `None` means the lookup failed.
    fn model_metadata(&self) -> BoxFuture<'_, Option<ModelMetadata>> {
        Box::pin(async {
            self.model_windows().await.map(|windows| ModelMetadata {
                windows,
                status: ModelCatalogStatus::default(),
            })
        })
    }

    /// Queries windows and runtime status with a diagnostic message on failure.
    fn model_metadata_result(&self) -> BoxFuture<'_, Result<ModelMetadata, String>> {
        Box::pin(async {
            self.model_metadata()
                .await
                .ok_or_else(|| "could not reach the model endpoint".to_owned())
        })
    }

    /// Backends without an identity do not receive stored signatures.
    fn identity(&self, _selection: Option<&ModelSelection>) -> Option<ModelIdentity> {
        None
    }

    fn complete<'a>(
        &'a self,
        req: ModelRequest,
        sink: &'a (dyn Fn(Delta) + Send + Sync),
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>>;

    fn image_backend(&self) -> Option<Box<dyn super::jobs::ImageBackend + '_>> {
        None
    }

    /// The backend that names sessions, or `None` when it cannot.
    fn titles(&self) -> Option<&dyn TitleGenerator> {
        None
    }

    /// Estimates prompt cache reuse for `req` without running inference or mutating server state.
    /// Backends without a probe route return `CacheProbe::unknown()`.
    fn probe_context<'a>(&'a self, _req: ModelRequest) -> BoxFuture<'a, CacheProbe> {
        Box::pin(async { CacheProbe::unknown() })
    }

    /// Asks the backend to make `model` resident before the next request needs it.
    fn warm<'a>(&'a self, _model: &'a str) -> BoxFuture<'a, ResidencyOutcome> {
        Box::pin(async { ResidencyOutcome::unsupported() })
    }

    /// Asks the backend to unload `model` once its running requests finish.
    fn evict<'a>(&'a self, _model: &'a str) -> BoxFuture<'a, ResidencyOutcome> {
        Box::pin(async { ResidencyOutcome::unsupported() })
    }

    /// Sanitized display URL of the configured model endpoint (no userinfo or query), if HTTP.
    fn endpoint_display(&self) -> Option<String> {
        None
    }

    /// Whether the configured model endpoint points at loopback (`127.0.0.1`, `::1`, `localhost`).
    fn is_loopback_endpoint(&self) -> bool {
        false
    }
}

fn default_true() -> bool {
    true
}

/// The launch catalog with each model's status and the server's wired memory limit.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct ModelCatalogView {
    pub models: Vec<ModelOption>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wired_limit_bytes: Option<u64>,
    #[serde(default = "default_true")]
    pub reachable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_path: Option<String>,
}

/// Answer to a request to load or unload a model.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ResidencyOutcome {
    /// Whether the backend can load or unload a model on request.
    pub supported: bool,
    /// The backend's model state, such as `loading` or `loaded`, `unsupported` when the backend
    /// has no such control and `failed` when the request did not succeed.
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_progress_pct: Option<f32>,
}

impl ResidencyOutcome {
    pub fn unsupported() -> Self {
        Self {
            supported: false,
            status: "unsupported".to_owned(),
            load_progress_pct: None,
        }
    }

    pub fn failed() -> Self {
        Self {
            supported: true,
            status: "failed".to_owned(),
            load_progress_pct: None,
        }
    }
}

/// One question of a conversation and the answer the person saw.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TitleTurn {
    pub question: String,
    pub answer: String,
}

/// The visible start of a conversation a title is made from.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TitleInput {
    pub turns: Vec<TitleTurn>,
}

/// Makes the title of a session from the visible start of its conversation. It is the one place
/// a title request starts, so a host can swap it.
pub trait TitleGenerator: Send + Sync {
    /// Returns the whole turn of the request. The kernel cleans its text before it commits the
    /// title, and records the provider, model and usage like any other model call. The future
    /// sends nothing before it is first polled, since the kernel admits the request first.
    fn generate<'a>(
        &'a self,
        selection: Option<&'a ModelSelection>,
        input: &'a TitleInput,
    ) -> BoxFuture<'a, Result<ModelTurn, ModelError>>;
}

/// The system instruction of a title request.
pub const TITLE_INSTRUCTION: &str = "Write a short title for the conversation the user shows you, \
    in at most eight words and in the language of the person. Reply with the title only.";

/// The messages of a plain title request: an instruction and the start of the conversation, with
/// no tools and no earlier response to continue.
pub fn title_messages(input: &TitleInput) -> Vec<Message> {
    let mut conversation = String::new();
    for turn in &input.turns {
        conversation.push_str("Person: ");
        conversation.push_str(&turn.question);
        conversation.push_str("\nAssistant: ");
        conversation.push_str(&turn.answer);
        conversation.push_str("\n\n");
    }
    vec![
        Message::System {
            text: TITLE_INSTRUCTION.to_owned(),
        },
        Message::User {
            text: conversation.trim_end().to_owned(),
            steered: false,
            images: Vec::new(),
        },
    ]
}

impl SessionKernel {
    pub(crate) fn model_catalog(&self) -> Option<&ModelCatalog> {
        self.inner.model.catalog()
    }

    /// Reads published windows and starts the background query when a runtime is available.
    pub(super) fn cached_model_windows(&self) -> Option<Arc<ModelWindows>> {
        if !self.model_catalog().is_some_and(ModelCatalog::is_public) {
            return None;
        }
        let mut cache = super::lock(&self.model_windows);
        if cache
            .worker
            .as_ref()
            .is_none_or(tokio::task::JoinHandle::is_finished)
            && let Ok(runtime) = tokio::runtime::Handle::try_current()
        {
            let model = self.inner.model.clone();
            let cache_ref = Arc::downgrade(&self.model_windows);
            cache.worker = Some(runtime.spawn(async move {
                loop {
                    let metadata = model.model_metadata().await;
                    let interval = if metadata.is_some() {
                        Duration::from_secs(60)
                    } else {
                        Duration::from_secs(5)
                    };
                    {
                        let Some(cache) = cache_ref.upgrade() else { return };
                        super::lock(&cache).store(metadata);
                    }
                    tokio::time::sleep(interval).await;
                }
            }));
        }
        cache.windows.clone()
    }

    /// The launch catalog with the status the server last reported for each model.
    pub(crate) fn model_options(&self) -> Vec<ModelOption> {
        let Some(catalog) = self.model_catalog() else {
            return Vec::new();
        };
        let status = self.cached_model_windows().and_then(|_| {
            super::lock(&self.model_windows).status.clone()
        });
        catalog
            .options()
            .iter()
            .map(|option| ModelOption {
                status: status
                    .as_ref()
                    .and_then(|status| status.models.get(&option.id).cloned())
                    .unwrap_or_default(),
                ..option.clone()
            })
            .collect()
    }

    /// The server's wired memory limit, when it reported one.
    pub(crate) fn wired_limit_bytes(&self) -> Option<u64> {
        self.cached_model_windows()?;
        super::lock(&self.model_windows)
            .status
            .as_ref()
            .and_then(|status| status.wired_limit_bytes)
    }

    fn loopback_config_path(&self) -> Option<String> {
        if !self.inner.model.is_loopback_endpoint() {
            return None;
        }
        self.vesperforge_home()
            .map(|home| home.join("vesperforge.toml").to_string_lossy().into_owned())
    }

    /// Populates an empty dynamic catalog once before an action needs a model selection.
    pub(crate) async fn ensure_dynamic_models(&self) {
        if self
            .model_catalog()
            .is_some_and(|catalog| catalog.is_dynamic() && catalog.default_selection().is_none())
        {
            let _ = self.refresh_models().await;
        }
    }

    /// Reads the server's model list now and publishes it, so a reader sees the effect of a
    /// load or an unload at once. A failed read keeps the last published list and reports
    /// `reachable: false` with the error message.
    pub async fn refresh_models(&self) -> ModelCatalogView {
        let endpoint = self.inner.model.endpoint_display();
        let loopback = self.inner.model.is_loopback_endpoint();
        if self.model_catalog().is_some_and(ModelCatalog::is_public) {
            match self.inner.model.model_metadata_result().await {
                Ok(metadata) => {
                    let models_dir = metadata.status.models_dir.clone();
                    let config_path = if loopback {
                        metadata
                            .status
                            .config_path
                            .clone()
                            .or_else(|| self.loopback_config_path())
                    } else {
                        None
                    };
                    super::lock(&self.model_windows).store(Some(metadata));
                    return ModelCatalogView {
                        models: self.model_options(),
                        wired_limit_bytes: self.wired_limit_bytes(),
                        reachable: true,
                        error: None,
                        models_dir,
                        endpoint,
                        config_path,
                    };
                }
                Err(err) => {
                    return ModelCatalogView {
                        models: self.model_options(),
                        wired_limit_bytes: self.wired_limit_bytes(),
                        reachable: false,
                        error: Some(err),
                        models_dir: None,
                        endpoint,
                        config_path: self.loopback_config_path(),
                    };
                }
            }
        }
        ModelCatalogView {
            models: self.model_options(),
            wired_limit_bytes: self.wired_limit_bytes(),
            reachable: true,
            error: None,
            models_dir: None,
            endpoint,
            config_path: self.loopback_config_path(),
        }
    }

    pub(crate) fn model_selection(
        &self,
        path: &[Node],
    ) -> Result<Option<ModelSelection>, KernelError> {
        let catalog = self.model_catalog();
        for node in path
            .iter()
            .rev()
            .filter(|node| node.kind == NodeKind::Config)
        {
            let Some(meta) = node
                .meta
                .as_ref()
                .filter(|meta| meta["source"] == MODEL_SELECTION_SOURCE)
            else {
                continue;
            };
            let selection = serde_json::from_value::<ModelSelection>(meta.clone()).ok();
            return selection
                .filter(|selection| {
                    catalog.is_some_and(|catalog| catalog.is_public() && catalog.accepts(selection))
                })
                .map(Some)
                .ok_or(KernelError::Rejected {
                    code: "model_config_unavailable",
                    message: "restore a compatible startup model list and protocol",
                });
        }
        match catalog {
            Some(catalog) => match catalog.default_selection() {
                Some(selection) => Ok(Some(selection)),
                None => Err(KernelError::Rejected {
                    code: "no_model_available",
                    message: "The model endpoint lists no models",
                }),
            },
            None => Ok(None),
        }
    }
}

impl SessionKernel {
    /// The messages a model sees for the committed path that ends at `tail`, built the same way
    /// for a run step and for a handoff note. Signatures and continuation state go only to the
    /// model identity that produced them. The caller asks the backend for `family` and
    /// `identity` before it takes the database lock.
    pub(super) fn project_path(
        &self,
        conn: &rusqlite::Connection,
        addr: &vf_harness_proto::tree::SessionAddr,
        session_id: i64,
        tail: Option<i64>,
        (family, identity): (&str, Option<ModelIdentity>),
        sections: &[(String, String)],
        memory_enabled: bool,
    ) -> Result<Vec<Message>, KernelError> {
        use rusqlite::{OptionalExtension, params};

        let mut path = super::tree::model_path(conn, addr, tail)?;
        super::rollback::project_records(conn, &mut path)?;
        let mut opaque = HashMap::new();
        let mut replayable = HashSet::new();
        let selected = identity.as_ref().map(|target| target.model.clone())
            .or_else(|| self.model_selection(&path).ok().flatten().map(|selection| selection.model));
        let image_model = selected.is_some_and(|model| self.model_options().iter().any(|option| {
            option.id == model && option.status.reads_images() == Some(true)
        }));
        let tool_images = if image_model { tool_images(conn, &path)? } else { HashMap::new() };
        if let Some(target) = identity.filter(|target| {
            !target.provider.is_empty() && !target.protocol.is_empty() && !target.model.is_empty()
        }) {
            let mut generation_counts = HashMap::<i64, i64>::new();
            for generation in path.iter().filter_map(|node| node.gen_id) {
                *generation_counts.entry(generation).or_default() += 1;
            }
            let mut generation = conn.prepare_cached(
                "SELECT (SELECT COUNT(*) FROM node WHERE gen_id = g.id)
                 FROM generation g WHERE g.id = ?1 AND g.session_id = ?2
                 AND g.provider = ?3 AND g.protocol = ?4 AND g.model = ?5",
            )?;
            for (id, count) in generation_counts {
                let stored = generation
                    .query_row(
                        params![
                            id,
                            session_id,
                            target.provider,
                            target.protocol,
                            target.model
                        ],
                        |row| row.get::<_, i64>(0),
                    )
                    .optional()?;
                if stored == Some(count) {
                    replayable.insert(id);
                }
            }
            let mut signature = conn.prepare_cached(
                "SELECT opaque_blob FROM provider_opaque WHERE node_id = ?1 AND provider_family = ?2",
            )?;
            for node in path.iter().filter(|node| {
                node.kind == NodeKind::Reasoning
                    && node.gen_id.is_some_and(|id| replayable.contains(&id))
            }) {
                if let Some(bytes) = signature
                    .query_row(params![node.id, family], |row| row.get(0))
                    .optional()?
                {
                    opaque.insert(node.id, bytes);
                }
            }
        }
        let mut images: HashMap<String, Arc<[u8]>> = HashMap::new();
        for image in live_images(&path) {
            if !images.contains_key(&image.content_hash) {
                let (bytes, _) = super::blob::get(conn, &image.content_hash)?.ok_or_else(|| {
                    KernelError::Blob(format!("blob {} is missing", image.content_hash))
                })?;
                images.insert(image.content_hash.clone(), Arc::from(bytes));
            }
        }
        let workspace: String = conn.query_row(
            "SELECT workspace_root FROM session WHERE id = ?1",
            [session_id],
            |row| row.get(0),
        )?;
        let mut rules = workspace_rules(conn, Path::new(&workspace), tail)?;
        if let Some(text) = self.memory_projection_in(conn, session_id, memory_enabled)? {
            let pos = rules.partition_point(|r| r.call.is_none());
            rules.insert(pos, RuleNote { call: None, text });
        }
        let role_notes = super::team::role_notes(conn, session_id)?;
        let pos = rules.partition_point(|r| r.call.is_none());
        rules.splice(
            pos..pos,
            role_notes
                .system
                .into_iter()
                .map(|text| RuleNote { call: None, text }),
        );
        Ok(project(&ProjectionInput {
            path: &path,
            opaque: &opaque,
            replayable: &replayable,
            sections,
            images: &images,
            tool_images: &tool_images,
            rules: &rules,
            user_prefix: role_notes.member_identity.as_deref(),
        }))
    }

    /// Probes the model backend's prompt cache for the authorized projection of `addr` at the
    /// current head or an optional ancestor node on the same branch. Reads only committed state
    /// and never mutates the session or branch.
    /// Asks the model backend to load `model`.
    pub async fn warm_model(&self, model: &str) -> ResidencyOutcome {
        self.inner.model.warm(model).await
    }

    /// Asks the model backend to unload `model` after its running requests, then reads the
    /// model list again so the next snapshot shows the result.
    pub async fn evict_model(&self, model: &str) -> (ResidencyOutcome, ModelCatalogView) {
        let outcome = self.inner.model.evict(model).await;
        (outcome, self.refresh_models().await)
    }

    /// Keeps full tool results when the window is known and usage is below the hard line.
    pub(super) fn handoff_bounds_results(
        &self,
        conn: &rusqlite::Connection,
        addr: &vf_harness_proto::tree::SessionAddr,
        head: Option<i64>,
        selection: Option<&ModelSelection>,
    ) -> Result<bool, KernelError> {
        let Some(model) = selection.map(|s| s.model.as_str()) else {
            return Ok(true);
        };
        let Some(window) = self
            .cached_model_windows()
            .and_then(|w| w.get(model).copied().flatten())
        else {
            return Ok(true);
        };
        let (user, _) = self.user_limits(model);
        let full = super::tree::path(conn, &addr.session, head)?;
        let policy = super::context::resolve_policy(&[
            (super::context::LimitSource::User, user),
            (super::context::LimitSource::Branch, super::branch_limits(&full)),
        ]);
        let lines = super::context::lines(Some(window), policy.cap, policy.ratio, policy.reserve);
        let (used, _) = super::path_input(conn, addr, head)?;
        Ok(!matches!((lines.hard, used), (Some(hard), Some(u)) if u < hard))
    }

    pub async fn probe_context(
        &self,
        addr: &vf_harness_proto::tree::SessionAddr,
        query: ContextProbeQuery,
    ) -> Result<ContextProbe, KernelError> {
        let family = self.inner.model.family().to_owned();
        let (session_id, target_head, branch_rev, selection, tools, snap) = self.with_db(|conn| {
            let session = super::tree::session(conn, &addr.session)?;
            let branch = super::tree::branch(conn, session.id, addr)?;
            let mut full = super::tree::path(conn, &addr.session, branch.head)?;
            let target_head = match query.head {
                Some(at) => {
                    let pos = full.iter().position(|node| node.id == at).ok_or_else(|| {
                        KernelError::NotFound(format!(
                            "node {at} is not on branch {}",
                            addr.branch
                        ))
                    })?;
                    full.truncate(pos + 1);
                    Some(at)
                }
                None => branch.head,
            };
            let selection = self.model_selection(&full).ok().flatten();
            let snap = self.pin_workspace_in(conn, addr)?;
            let mut tools = snap.tools();
            super::driver::retain_session_tools(conn, session.id, &mut tools, &snap)?;
            Ok((session.id, target_head, branch.rev, selection, tools, snap))
        })?;
        let model = selection.as_ref().map(|selected| selected.model.clone());
        if self.model_catalog().is_some() && selection.is_none() {
            return Ok(ContextProbe {
                status: CacheProbeStatus::Unknown,
                input_tokens: None,
                reusable_tokens: None,
                head_node_id: target_head,
                branch_rev,
                model: None,
            });
        }
        let identity = self.inner.model.identity(selection.as_ref());
        let sections = snap.sections();
        let memory_enabled = self.inner.registry.has_core_tool(super::memory::MEMORY_READ);
        let messages = self.with_db(|conn| {
            self.project_path(
                conn,
                addr,
                session_id,
                target_head,
                (&family, identity),
                &sections,
                memory_enabled,
            )
        })?;
        let mut request = ModelRequest {
            selection,
            messages,
            tools,
            cache_key: Some(addr.session.clone()),
            disable_tool_calls: false,
            ephemeral_store: false,
        };
        if query.handoff {
            let bound = self.with_db(|conn| {
                self.handoff_bounds_results(conn, addr, target_head, request.selection.as_ref())
            })?;
            request = super::handoff::build_handoff(request, bound);
        }
        let probe = self.inner.model.probe_context(request).await;
        Ok(ContextProbe {
            status: probe.status,
            input_tokens: probe.input_tokens,
            reusable_tokens: probe.reusable_tokens,
            head_node_id: target_head,
            branch_rev,
            model,
        })
    }
}

/// Tail text sent for a tool call that has no result on the path.
pub const SKIPPED_TEXT: &str = "[Skipped: user branched before execution]";
/// Tail text sent for a tool call whose process died while it ran. It is never run again.
pub const UNKNOWN_TEXT: &str =
    "[Unknown: the process stopped while this tool ran. It was not run again]";

/// Core tools whose `path` argument leads to the rule files of its directories.
const RULE_TOOLS: [&str; 3] = ["read", "edit", "write"];

/// One workspace rule file a request carries as a system message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuleNote {
    /// The tool call that first reached the file's directory. The text rides at the end of that
    /// call's result while the call is on the projected path. A rule without one, or whose call
    /// a compaction left behind, is a system message right after the sections, so no compaction
    /// drops it.
    pub call: Option<i64>,
    pub text: String,
}

/// The rule file of the workspace root, then the rule files of every directory a `read`,
/// `edit` or `write` call on the whole path to `tail` reached, before or after any compaction.
fn workspace_rules(
    conn: &rusqlite::Connection,
    workspace: &Path,
    tail: Option<i64>,
) -> Result<Vec<RuleNote>, KernelError> {
    let Ok(root) = workspace.canonicalize() else {
        return Ok(Vec::new());
    };
    let mut out: Vec<RuleNote> = rules_skills::rule_file(&root, &root)
        .map(|rule| RuleNote {
            call: None,
            text: rule.message(),
        })
        .into_iter()
        .collect();
    let Some(tail) = tail else {
        return Ok(out);
    };
    let mut stmt = conn.prepare_cached(
        "WITH RECURSIVE up(id) AS (
             SELECT ?1
             UNION ALL SELECT node.parent_id FROM node JOIN up ON node.id = up.id WHERE node.parent_id IS NOT NULL
         )
         SELECT n.id, n.meta_json FROM node n JOIN up ON n.id = up.id
         WHERE n.kind = 'tool_call' ORDER BY n.id",
    )?;
    let calls: Vec<(i64, String)> = stmt
        .query_map([tail], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, Option<String>>(1)?))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?
        .into_iter()
        .filter_map(|(id, meta)| {
            let meta: Value = serde_json::from_str(&meta?).ok()?;
            let tool = meta.get("tool")?.as_str()?;
            let path = meta.get("args")?.get("path")?.as_str()?;
            RULE_TOOLS.contains(&tool).then(|| (id, path.to_owned()))
        })
        .collect();
    let touched = rules_skills::touched_rules(&root, calls.iter().map(|(_, path)| path.as_str()));
    out.extend(touched.into_iter().map(|(index, rule)| RuleNote {
        call: Some(calls[index].0),
        text: rule.message(),
    }));
    Ok(out)
}

/// Per-node facts the projector needs from storage.
pub struct ProjectionInput<'a> {
    pub path: &'a [Node],
    /// Opaque continuation blobs of reasoning nodes for the target family.
    pub opaque: &'a HashMap<i64, Vec<u8>>,
    /// Complete generations on this path from the same session and model identity.
    pub replayable: &'a HashSet<i64>,
    pub sections: &'a [(String, String)],
    /// Image bytes by content hash. A user image is sent only when its bytes are here.
    pub images: &'a HashMap<String, Arc<[u8]>>,
    /// Selected model-visible tool images, already limited to the active image budget.
    pub tool_images: &'a HashMap<i64, Vec<ImagePart>>,
    /// Workspace rule files, in the order they were reached.
    pub rules: &'a [RuleNote],
    /// Optional reminder prefixed to the first user message so system prefixes stay shared.
    pub user_prefix: Option<&'a str>,
}

/// Index of the first path node after the last compaction node, or 0 without one. Images
/// before it stay out of requests, so the prefix cache keeps hitting.
fn compaction_start(path: &[Node]) -> usize {
    path.iter()
        .rposition(|n| n.kind == NodeKind::Compaction)
        .map_or(0, |i| i + 1)
}

fn is_image(blob: &BlobRef) -> bool {
    blob.mime.to_ascii_lowercase().starts_with("image/")
}

/// Image blobs a request must send: those on user nodes after the last compaction node.
pub fn live_images(path: &[Node]) -> impl Iterator<Item = &BlobRef> {
    path.get(compaction_start(path)..)
        .unwrap_or_default()
        .iter()
        .filter(|n| n.kind == NodeKind::User)
        .flat_map(|n| &n.blobs)
        .filter(|b| is_image(b))
}

pub const MAX_TOOL_RESULT_IMAGES: usize = 4;

fn tool_images(conn: &rusqlite::Connection, path: &[Node]) -> Result<HashMap<i64, Vec<ImagePart>>, KernelError> {
    let mut images = HashMap::new();
    let mut seen = HashSet::new();
    let mut remaining = MAX_TOOL_RESULT_IMAGES;
    let mut select = conn.prepare_cached(
        "SELECT lower(hex(content_hash)), mime FROM node_blob WHERE node_id=?1
         AND audience IN ('model_only','both') AND lower(mime) LIKE 'image/%' ORDER BY slot LIMIT ?2",
    )?;
    for node in path[compaction_start(path)..].iter().rev() {
        if !matches!(node.kind, NodeKind::ToolResult | NodeKind::SkippedToolResult)
            || !seen.insert(node.call_node_id.unwrap_or(node.id))
        {
            continue;
        }
        for row in select.query_map(rusqlite::params![node.id, remaining as i64], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })? {
            let (hash, mime) = row?;
            let (bytes, _) = super::blob::get(conn, &hash)?.ok_or_else(|| KernelError::Blob("tool image missing".into()))?;
            images.entry(node.id).or_insert_with(Vec::new).push(ImagePart { mime, data: bytes.into() });
            remaining -= 1;
        }
        if remaining == 0 { break; }
    }
    Ok(images)
}

/// Builds model messages from a root to head path. Pure: same input, same output.
pub fn project(input: &ProjectionInput<'_>) -> Vec<Message> {
    let mut out: Vec<Message> = input
        .sections
        .iter()
        .map(|(_, text)| Message::System { text: text.clone() })
        .collect();
    let overrides: HashMap<i64, &Node> = input
        .path
        .iter()
        .filter(|n| n.kind == NodeKind::Override)
        .filter_map(|n| n.meta.as_ref()?.get("target")?.as_i64().map(|t| (t, n)))
        .collect();
    let latest_results: HashMap<i64, i64> = input
        .path
        .iter()
        .filter(|node| {
            matches!(
                node.kind,
                NodeKind::ToolResult | NodeKind::SkippedToolResult
            )
        })
        .filter_map(|node| Some((node.call_node_id?, node.id)))
        .collect();
    // A rule rides at the end of the result of the call that reached it, so every token before
    // that result stays as it was and a prompt cache keeps its prefix. Backends merge system
    // messages into the first one, so only a rule without such a result on the path joins the
    // system messages at the start.
    let anchored = |rule: &RuleNote| rule.call.filter(|call| latest_results.contains_key(call));
    out.extend(
        input
            .rules
            .iter()
            .filter(|rule| anchored(rule).is_none())
            .map(|rule| Message::System {
                text: rule.text.clone(),
            }),
    );
    let live_start = compaction_start(input.path);
    let mut open_gen: Option<i64> = None;
    let mut call_order = Vec::new();
    let mut pending_results: Vec<(Option<i64>, Message, i64)> = Vec::new();
    let flush = |out: &mut Vec<Message>, pending: &mut Vec<(Option<i64>, Message, i64)>, order: &[i64]| {
        pending.sort_by_key(|(call, _, _)| {
            call.and_then(|id| order.iter().position(|&c| c == id))
                .unwrap_or(usize::MAX)
        });
        let mut images = Vec::new();
        for (_, message, id) in pending.drain(..) {
            out.push(message);
            if let Some(parts) = input.tool_images.get(&id) { images.extend_from_slice(parts); }
        }
        if !images.is_empty() {
            out.push(Message::User { text: "Images returned by the tool results above.".into(), steered: false, images });
        }
    };
    for (index, node) in input.path.iter().enumerate() {
        let same_gen = node.gen_id == open_gen;
        match node.kind {
            NodeKind::Reasoning | NodeKind::Assistant | NodeKind::ToolCall => {
                flush(&mut out, &mut pending_results, &call_order);
                if !same_gen || !matches!(out.last(), Some(Message::Assistant { .. })) {
                    call_order.clear();
                    out.push(Message::Assistant {
                        reasoning: String::new(),
                        opaque: None,
                        text: String::new(),
                        tool_calls: Vec::new(),
                    });
                    open_gen = node.gen_id;
                }
                let Some(Message::Assistant {
                    reasoning,
                    opaque,
                    text,
                    tool_calls,
                }) = out.last_mut()
                else {
                    continue;
                };
                if node.kind == NodeKind::ToolCall {
                    call_order.push(node.id);
                }
                let replay = node.gen_id.is_some_and(|g| input.replayable.contains(&g));
                match node.kind {
                    NodeKind::Reasoning => {
                        reasoning.push_str(&node.body);
                        if replay {
                            *opaque = input.opaque.get(&node.id).cloned();
                        }
                    }
                    NodeKind::Assistant => text.push_str(&node.body),
                    _ => tool_calls.push(ToolCallReq {
                        call_id: node.call_id.clone().unwrap_or_default(),
                        name: meta_str(node, "tool"),
                        args: node
                            .meta
                            .as_ref()
                            .and_then(|m| m.get("args"))
                            .cloned()
                            .unwrap_or(Value::Null),
                        thought: node
                            .meta
                            .as_ref()
                            .filter(|_| replay)
                            .and_then(|m| m.get("thought"))
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                    }),
                }
            }
            NodeKind::ToolResult | NodeKind::SkippedToolResult => {
                open_gen = None;
                if node
                    .call_node_id
                    .is_some_and(|call| latest_results.get(&call) != Some(&node.id))
                {
                    continue;
                }
                let shown = overrides.get(&node.id).copied().unwrap_or(node);
                let mut content = shown.body.clone();
                for rule in input.rules.iter().filter(|rule| {
                    node.call_node_id.is_some() && anchored(rule) == node.call_node_id
                }) {
                    content.push_str(&format!(
                        "\n\n<system-reminder>\n{}\n</system-reminder>",
                        rule.text
                    ));
                }
                let message = Message::ToolResult {
                    call_id: node.call_id.clone().unwrap_or_default(),
                    content,
                    is_error: shown
                        .meta
                        .as_ref()
                        .and_then(|m| m.get("is_error"))
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                };
                pending_results.push((node.call_node_id, message, node.id));
            }
            NodeKind::User
            | NodeKind::Inject
            | NodeKind::Summary
            | NodeKind::Compaction
            | NodeKind::FileRollback => {
                flush(&mut out, &mut pending_results, &call_order);
                call_order.clear();
                open_gen = None;
                let steered = node
                    .meta
                    .as_ref()
                    .and_then(|m| m.get("steered"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let live = index >= live_start && node.kind == NodeKind::User;
                let images = node
                    .blobs
                    .iter()
                    .filter(|b| live && is_image(b))
                    .filter_map(|b| {
                        Some(ImagePart {
                            mime: b.mime.clone(),
                            data: input.images.get(&b.content_hash)?.clone(),
                        })
                    })
                    .collect();
                out.push(Message::User {
                    text: node.body.clone(),
                    steered,
                    images,
                });
            }
            NodeKind::System => {
                flush(&mut out, &mut pending_results, &call_order);
                call_order.clear();
                open_gen = None;
                out.push(Message::System {
                    text: node.body.clone(),
                });
            }
            NodeKind::Config | NodeKind::Override | NodeKind::PluginStatePatch => {}
        }
    }
    flush(&mut out, &mut pending_results, &call_order);
    if let Some(prefix) = input.user_prefix.filter(|p| !p.is_empty()) {
        let block = format!("<system-reminder>\n{prefix}\n</system-reminder>");
        if let Some(Message::User { text, .. }) = out.iter_mut().find(|m| matches!(m, Message::User { .. })) {
            *text = if text.is_empty() { block } else { format!("{block}\n\n{text}") };
        } else {
            out.push(Message::User { text: block, steered: false, images: Vec::new() });
        }
    }
    out
}

pub(crate) fn meta_str(node: &Node, key: &str) -> String {
    node.meta
        .as_ref()
        .and_then(|m| m.get(key))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn node(
        id: i64,
        gen_id: Option<i64>,
        kind: NodeKind,
        call_id: Option<&str>,
        body: &str,
        meta: Option<Value>,
    ) -> Node {
        Node {
            id,
            session_uid: "s".to_owned(),
            parent_id: if id > 1 { Some(id - 1) } else { None },
            gen_id,
            kind,
            call_node_id: None,
            call_id: call_id.map(str::to_owned),
            body: body.to_owned(),
            body_bytes: None,
            body_truncated: false,
            meta,
            blobs: Vec::new(),
            created_ms: 0,
        }
    }

    #[test]
    fn projector_groups_generation_and_drops_opaque_of_truncated_generation() {
        let path = vec![
            node(1, None, NodeKind::User, None, "hi", None),
            node(2, Some(1), NodeKind::Reasoning, None, "think", None),
            node(
                3,
                Some(1),
                NodeKind::ToolCall,
                Some("c1"),
                "",
                Some(json!({ "tool": "read", "args": { "path": "a" }, "thought": "sig-call" })),
            ),
            node(
                4,
                None,
                NodeKind::ToolResult,
                Some("c1"),
                "A",
                Some(json!({ "is_error": false })),
            ),
            node(
                5,
                None,
                NodeKind::Override,
                None,
                "A edited",
                Some(json!({ "target": 4 })),
            ),
        ];
        let mut opaque = HashMap::new();
        opaque.insert(2, b"sig".to_vec());
        let sections = vec![("core".to_owned(), "be brief".to_owned())];
        let intact = project(&ProjectionInput {
            path: &path,
            opaque: &opaque,
            replayable: &HashSet::from([1]),
            sections: &sections,
            images: &HashMap::new(),
            tool_images: &HashMap::new(),
            rules: &[],
            user_prefix: None,
        });
        assert_eq!(
            intact,
            vec![
                Message::System {
                    text: "be brief".to_owned()
                },
                Message::User {
                    text: "hi".to_owned(),
                    steered: false,
                    images: Vec::new(),
                },
                Message::Assistant {
                    reasoning: "think".to_owned(),
                    opaque: Some(b"sig".to_vec()),
                    text: String::new(),
                    tool_calls: vec![ToolCallReq {
                        call_id: "c1".to_owned(),
                        name: "read".to_owned(),
                        args: json!({ "path": "a" }),
                        thought: Some("sig-call".to_owned()),
                    }],
                },
                Message::ToolResult {
                    call_id: "c1".to_owned(),
                    content: "A edited".to_owned(),
                    is_error: false
                },
            ]
        );
        let truncated = project(&ProjectionInput {
            path: &path,
            opaque: &opaque,
            replayable: &HashSet::new(),
            sections: &[],
            images: &HashMap::new(),
            tool_images: &HashMap::new(),
            rules: &[],
            user_prefix: None,
        });
        assert!(matches!(
            &truncated[1],
            Message::Assistant { opaque: None, tool_calls, .. } if tool_calls[0].thought.is_none()
        ));
    }

    #[test]
    fn projection_orders_results_by_call_with_overrides_and_reminders() {
        let call = |id, name| node(id, Some(1), NodeKind::ToolCall, Some(name), "", None);
        let result = |id, call, name| Node {
            call_node_id: call,
            ..node(id, None, NodeKind::ToolResult, Some(name), name, None)
        };
        let prefix = [call(1, "c1"), call(2, "c2")];
        let first = result(4, Some(1), "c1");
        let second = result(3, Some(2), "c2");
        let override_node = node(
            5,
            None,
            NodeKind::Override,
            None,
            "edited",
            Some(json!({"target": 4})),
        );
        let config = node(6, None, NodeKind::Config, None, "", None);
        let patch = node(7, None, NodeKind::PluginStatePatch, None, "", None);
        let unknown = result(8, Some(42), "unknown");
        let missing = result(9, None, "missing");
        let rules = [RuleNote {
            call: Some(1),
            text: "workspace rule".into(),
        }];
        let render = |suffix| {
            let path: Vec<Node> = prefix.iter().cloned().chain(suffix).collect();
            project(&ProjectionInput {
                path: &path,
                opaque: &HashMap::new(),
                replayable: &HashSet::new(),
                sections: &[],
                images: &HashMap::new(),
                tool_images: &HashMap::new(),
                rules: &rules,
                user_prefix: None,
            })
        };
        let expected = render([
            first.clone(),
            second.clone(),
            override_node.clone(),
            config.clone(),
            unknown.clone(),
            patch.clone(),
            missing.clone(),
        ]);
        let reversed = render([
            second,
            override_node,
            config,
            unknown,
            patch,
            missing,
            first,
        ]);
        assert_eq!(expected, reversed);
        let results: Vec<_> = reversed
            .iter()
            .filter_map(|message| match message {
                Message::ToolResult {
                    call_id, content, ..
                } => Some((call_id.as_str(), content.as_str())),
                _ => None,
            })
            .collect();
        assert_eq!(
            results,
            [
                (
                    "c1",
                    "edited\n\n<system-reminder>\nworkspace rule\n</system-reminder>"
                ),
                ("c2", "c2"),
                ("unknown", "unknown"),
                ("missing", "missing"),
            ]
        );
    }

    fn blob(hash: &str, mime: &str) -> BlobRef {
        BlobRef {
            slot: "attachment:0".to_owned(),
            recipe_hash: String::new(),
            content_hash: hash.to_owned(),
            mime: mime.to_owned(),
            byte_len: 1,
            audience: None,
            image_size: None,
        }
    }

    #[test]
    fn images_ride_on_their_user_node_only_after_the_last_compaction() {
        // The same image before and after the compaction: only the later node carries it.
        let mut old = node(1, None, NodeKind::User, None, "old", None);
        old.blobs = vec![blob("a", "image/png")];
        let compaction = node(2, None, NodeKind::Compaction, None, "summary", None);
        let mut new = node(3, None, NodeKind::User, None, "new", None);
        new.blobs = vec![
            blob("a", "IMAGE/PNG"),
            blob("b", "image/jpeg"),
            blob("c", "application/pdf"),
        ];
        let path = vec![old, compaction, new];
        let live: Vec<&str> = live_images(&path)
            .map(|b| b.content_hash.as_str())
            .collect();
        assert_eq!(live, vec!["a", "b"]);
        let all: Vec<&str> = live_images(&path[..1])
            .map(|b| b.content_hash.as_str())
            .collect();
        assert_eq!(all, vec!["a"]);

        let png: Arc<[u8]> = Arc::from(b"png".as_slice());
        let jpg: Arc<[u8]> = Arc::from(b"jpg".as_slice());
        let images = HashMap::from([("a".to_owned(), png.clone()), ("b".to_owned(), jpg.clone())]);
        let messages = project(&ProjectionInput {
            path: &path,
            opaque: &HashMap::new(),
            replayable: &HashSet::new(),
            sections: &[],
            images: &images,
            tool_images: &HashMap::new(),
            rules: &[],
            user_prefix: None,
        });
        let user = |text: &str, images: Vec<ImagePart>| Message::User {
            text: text.to_owned(),
            steered: false,
            images,
        };
        assert_eq!(
            messages,
            vec![
                user("old", Vec::new()),
                user("summary", Vec::new()),
                user(
                    "new",
                    vec![
                        ImagePart {
                            mime: "IMAGE/PNG".to_owned(),
                            data: png,
                        },
                        ImagePart {
                            mime: "image/jpeg".to_owned(),
                            data: jpg,
                        },
                    ]
                ),
            ]
        );
    }

    #[test]
    fn rules_ride_on_the_result_of_their_call_or_lead_without_one() {
        let call = |id, call_id: &str| {
            node(
                id,
                Some(1),
                NodeKind::ToolCall,
                Some(call_id),
                "",
                Some(json!({ "tool": "read", "args": { "path": "a/x" } })),
            )
        };
        let result = |id, call_node, call_id: &str| Node {
            call_node_id: Some(call_node),
            ..node(id, None, NodeKind::ToolResult, Some(call_id), "r", None)
        };
        let path = vec![
            node(1, None, NodeKind::User, None, "go", None),
            call(2, "c1"),
            call(3, "c2"),
            result(4, 2, "c1"),
            result(5, 3, "c2"),
            node(6, Some(2), NodeKind::Assistant, None, "done", None),
        ];
        let rule = |call: Option<i64>, text: &str| RuleNote {
            call,
            text: text.to_owned(),
        };
        let project_with = |rules: &[RuleNote]| {
            project(&ProjectionInput {
                path: &path,
                opaque: &HashMap::new(),
                replayable: &HashSet::new(),
                sections: &[("core".to_owned(), "core".to_owned())],
                images: &HashMap::new(),
                tool_images: &HashMap::new(),
                rules,
                user_prefix: None,
            })
        };
        let render = |messages: &[Message]| -> Vec<String> {
            messages
                .iter()
                .map(|message| match message {
                    Message::System { text } => format!("system {text}"),
                    Message::User { text, .. } => format!("user {text}"),
                    Message::Assistant { text, .. } => format!("assistant {text}"),
                    Message::ToolResult { call_id, content, .. } => {
                        format!("result {call_id} {content}")
                    }
                })
                .collect()
        };
        let root = [rule(None, "root rules")];
        let before = render(&project_with(&root));
        let reached = [
            rule(None, "root rules"),
            rule(Some(2), "a rules"),
            rule(Some(1), "left behind by a compaction"),
        ];
        let after = render(&project_with(&reached));
        assert_eq!(
            after,
            [
                "system core",
                "system root rules",
                "system left behind by a compaction",
                "user go",
                "assistant ",
                "result c1 r\n\n<system-reminder>\na rules\n</system-reminder>",
                "result c2 r",
                "assistant done",
            ]
        );
        // A rule reached mid-path leaves every system message and earlier message unchanged.
        let reached_live = [rule(None, "root rules"), rule(Some(2), "a rules")];
        let live = render(&project_with(&reached_live));
        assert_eq!(live[..4], before[..4]);
        assert_eq!(live[5..], before[5..]);
        assert!(live[4].ends_with("</system-reminder>"));
    }
}
