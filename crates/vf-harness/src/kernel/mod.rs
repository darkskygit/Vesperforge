//! Ring 0 session kernel.
//!
//! It owns the database, the append-only tree, run fencing, the steer queue, durable approvals
//! and process instance locks. Front ends reach it only through `open`, `attach`, `dispatch`,
//! `subscribe` and `snapshot`. It holds no transport handle: an approval is a durable pending
//! state plus an `ApprovalRequested` event, and a `Resolve` command settles it.

mod actions;
pub mod blob;
mod btw;
mod bus;
pub mod context;
pub mod db;
mod driver;
pub mod handoff;
pub(crate) mod history;
pub mod home;
mod hooks;
pub mod jobs;
pub mod plugin_docs;
mod plugin_receipts;
pub mod plugin_tasks;
pub mod plugin_store;
pub mod plugin_views;
mod plugin_state;
mod review;
pub use driver::loop_driver;
pub mod lock;
pub(crate) mod memory;
pub mod model;
mod rollback;
mod sandbox_action;
mod search;
pub mod secret;
pub mod sessions;
mod session_tools;
mod team;
pub use team::TeamStream;
mod tool_action;
mod tree;
pub mod workspace_git;

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, Weak};
use std::time::Duration;

use rusqlite::{Connection, OptionalExtension, Transaction, params};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::{broadcast, mpsc, oneshot, watch};
use vf_harness_proto::events::{
    ApprovalDecision, ApprovalId, ContentPart, Envelope, KernelCommand, PayloadMode, RunPhase,
    RunProgressStage, ServerEvent, WaitFor, WaitKind,
};
use vf_harness_proto::ext::SandboxMode;
use vf_harness_proto::rollback::FileRollbackRange;
use vf_harness_proto::tree::{
    BRANCH_SUMMARY_TURN_KEY, ExecStatus, NavigateTreeResponse, Node, NodeKind, OpId, SessionAddr, SessionTreeView,
    TreeNavigateMode, TreeNavigatePlacement, TreeNavigatePreview, TreeNavigateRequest,
    TurnDetailView,
};

use crate::builtin::guard::PermissionMode;
use crate::ext::{Contribution, Item, Origin, Registry};
use bus::{BusEvent, ShardedBus, TeamSignal};
use lock::ProcLock;
use model::{
    Effort, MODEL_SELECTION_SOURCE, Model, ModelChoice, ModelSelection,
    ModelWindowCache,
};
use tree::NewNode;

pub use btw::{BTW_REMINDER, BtwCall};
pub use secret::Secret;
pub use vf_harness_proto::session::{
    ApprovalView, BranchSummary, ContextView, MemberDetailMeta, PathSnapshot, PermissionsView,
    RunFailure, RunView, SteerView, UsageView, WindowSource,
};

const RESERVED_BRANCH_SUMMARY: &str = "turn_key \"branch_summary\" is reserved for branch summary runs";

/// Kernel failure. `code` is the stable name front ends put on the wire.
#[derive(Debug)]
pub enum KernelError {
    Db(rusqlite::Error),
    Io(std::io::Error),
    NotFound(String),
    Busy(String),
    Stale(String),
    StaleView {
        expected: u64,
        current: u64,
    },
    Conflict(String),
    HostActionFailed(String),
    Invalid(String),
    Unsupported(String),
    Blob(String),
    Rejected {
        code: &'static str,
        message: &'static str,
    },
    Model {
        kind: String,
        message: String,
    },
}

impl KernelError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::Db(_) => "database",
            Self::Io(_) => "io",
            Self::NotFound(_) => "not_found",
            Self::Busy(_) => "busy",
            Self::Stale(_) => "stale",
            Self::StaleView { .. } => "stale_view",
            Self::Conflict(_) => "conflict",
            Self::HostActionFailed(_) => "host_action_failed",
            Self::Invalid(message) if message == RESERVED_BRANCH_SUMMARY => "invalid_input",
            Self::Invalid(_) => "invalid",
            Self::Unsupported(_) => "unsupported",
            Self::Blob(_) => "blob",
            Self::Rejected { code, .. } => code,
            Self::Model { .. } => "model",
        }
    }
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rejected { message, .. } => f.write_str(message),
            Self::StaleView { expected, current } => {
                write!(f, "view revision {expected} does not match {current}")
            }
            Self::Db(err) => write!(f, "database: {err}"),
            Self::Io(err) => write!(f, "io: {err}"),
            Self::Model { kind, message } => {
                if kind == "model" {
                    write!(f, "model: {message}")
                } else {
                    write!(f, "model {kind}: {message}")
                }
            }
            Self::NotFound(msg)
            | Self::Busy(msg)
            | Self::Stale(msg)
            | Self::Conflict(msg)
            | Self::HostActionFailed(msg)
            | Self::Invalid(msg)
            | Self::Unsupported(msg)
            | Self::Blob(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for KernelError {}

impl From<rusqlite::Error> for KernelError {
    fn from(err: rusqlite::Error) -> Self {
        Self::Db(err)
    }
}

impl From<std::io::Error> for KernelError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

/// Startup configuration.
pub struct KernelConfig {
    /// Holds `harness.sqlite`, `locks/` and `file-locks/`.
    pub data_dir: PathBuf,
    pub model: Arc<dyn Model>,
    pub registry: Arc<Registry>,
    /// Model steps of team runs that run at once, shared fairly between teams. `None` sends them
    /// to the model as they come, for a backend that serves concurrent streams in one batch.
    pub streams: Option<std::num::NonZeroUsize>,
    /// How often subscriptions and parked runs poll the shared log for commits from other
    /// processes. `None` uses the 500 ms default.
    pub log_poll: Option<Duration>,
}

/// Section key of the system prompt a host injects, and the `node_blob` slot that keeps its
/// text on the `config` node. The node meta holds only its hash.
const HOST_PROMPT_KEY: &str = "host.system_prompt";
/// Config key that sets the context limits of a branch. Its value is `context::ContextLimits`.
pub const CONTEXT_KEY: &str = "context";
/// `session_kv` owner and key prefix of a context setting that waits for its branch to go idle.
const CONTEXT_PENDING_OWNER: &str = "core";
const CONTEXT_PENDING_PREFIX: &str = "context:";
/// File in the data directory with the limits a person saved per model ID.
const CONTEXT_LIMITS_FILE: &str = "context-limits.json";
const HOST_PROMPT_MIME: &str = "text/plain";

/// A published host overlay: the `config` node meta and the blob that holds the system prompt.
struct Mounted {
    meta: Value,
    prompt_blob: Option<String>,
}

fn prompt_section(text: String) -> Contribution {
    Contribution {
        origin: Origin::Session,
        plugin_id: "host".to_owned(),
        order: 0,
        item: Item::Section {
            key: HOST_PROMPT_KEY.to_owned(),
            text,
        },
    }
}

/// What a host injects into one session branch when it opens or attaches it.
#[derive(Default)]
pub struct HostInjection {
    /// `None` on attach keeps the system prompt the branch already has.
    pub system_prompt: Option<String>,
    pub contributions: Vec<Contribution>,
    pub caller_env: Option<Arc<BTreeMap<String, String>>>,
}

/// Keeps a host overlay attached until its owner drops it or another host replaces it.
pub(crate) struct HostOverlay {
    registry: Arc<Registry>,
    addr: SessionAddr,
    owner: watch::Receiver<()>,
    caller_env: Option<Arc<BTreeMap<String, String>>>,
}

pub(crate) struct AttachedHost {
    pub overlay: Option<HostOverlay>,
    pub selection: Option<ModelSelection>,
    pub history: Vec<Node>,
}

impl HostOverlay {
    pub(crate) fn addr(&self) -> &SessionAddr {
        &self.addr
    }

    pub(crate) fn is_open(&self) -> bool {
        self.owner.has_changed().is_ok()
    }

    pub(crate) fn close(&self) {
        self.registry.remove_host_overlay(&self.addr, &self.owner);
    }
}

impl Drop for HostOverlay {
    fn drop(&mut self) {
        self.close();
    }
}

/// Where a subscription starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cursor {
    Live,
    After(u64),
}

/// Ordered events of one branch: durable backlog first, then live events.
pub struct EventStream {
    rx: mpsc::Receiver<Envelope>,
}

impl EventStream {
    pub async fn next(&mut self) -> Option<Envelope> {
        self.rx.recv().await
    }
}

/// Live global plugin view patches for clients without an open session.
pub struct GlobalPluginStream {
    rx: bus::Subscription<(), Arc<vf_harness_proto::events::PluginViewPatch>>,
}

impl GlobalPluginStream {
    pub async fn next(&mut self) -> Option<Arc<vf_harness_proto::events::PluginViewPatch>> {
        self.rx.recv().await.ok()
    }
}

/// Command receipt.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Ack {
    /// Change log sequence of the command, or the steer queue sequence for `Steer`.
    pub seq: Option<u64>,
    pub run: Option<i64>,
    pub node: Option<i64>,
    pub branch: Option<String>,
    pub status: Option<String>,
    /// True when the op id was seen before and nothing new happened.
    pub duplicate: bool,
    #[serde(skip)]
    pub result: Option<Value>,
}

/// Response returned after setting or clearing a node bookmark label.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LabelNodeResponse {
    pub node_id: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

/// Result returned by tree navigation, combining the wire `NavigateTreeResponse` fields with the
/// refreshed snapshot of the destination branch.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TreeNavigateResponse {
    #[serde(flatten)]
    pub nav: NavigateTreeResponse,
    pub snapshot: PathSnapshot,
}

/// Database facts shown on the recovery page.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Health {
    pub sessions: u64,
    pub active_runs: u64,
    pub journal_mode: String,
}

fn ends_draft(event: &ServerEvent) -> bool {
    match event {
        ServerEvent::NodeCommitted { node, .. } => {
            matches!(
                node.kind,
                NodeKind::Reasoning | NodeKind::Assistant | NodeKind::ToolCall
            )
        }
        ServerEvent::RunState { phase, .. } => matches!(
            phase,
            RunPhase::Done
                | RunPhase::Aborted
                | RunPhase::Interrupted
                | RunPhase::Failed
                | RunPhase::Fenced
        ),
        _ => false,
    }
}

#[derive(Default)]
struct DraftCursor {
    key: Option<(i64, i64, u64)>,
    reasoning: usize,
    text: usize,
    tools_rev: u64,
}

impl DraftCursor {
    /// Returns true when a full output channel left bytes to retry.
    fn send(
        &mut self,
        tx: &mpsc::Sender<Envelope>,
        run_id: i64,
        draft: &driver::LiveDraft,
        last: u64,
        boundary: u64,
    ) -> bool {
        if draft.sealed || draft.step_base_seq < boundary || draft.step_base_seq > last {
            return false;
        }
        let key = Some((run_id, draft.epoch, draft.step_base_seq));
        if self.key != key {
            *self = Self { key, ..Self::default() };
        }
        for (reasoning, text, sent) in [
            (true, &draft.reasoning, &mut self.reasoning),
            (false, &draft.text, &mut self.text),
        ] {
            if text.len() <= *sent {
                continue;
            }
            if tx.capacity() == 0 {
                return true;
            }
            let delta = text[*sent..].to_owned();
            let session_uid = draft.addr.session.clone();
            let branch_id = draft.addr.branch.clone();
            let epoch = draft.epoch.max(0) as u64;
            let ev = if reasoning {
                ServerEvent::ReasoningDelta { session_uid, branch_id, run_id, epoch, delta }
            } else {
                ServerEvent::TokenDelta { session_uid, branch_id, run_id, epoch, delta }
            };
            if tx.try_send(Envelope { addr: draft.addr.clone(), run: Some(run_id), seq: None, ev }).is_err() {
                return true;
            }
            *sent = text.len();
        }
        if draft.tools_rev != self.tools_rev && !draft.tools.is_empty() {
            if tx.capacity() == 0 {
                return true;
            }
            let ev = ServerEvent::ToolCallDraft {
                session_uid: draft.addr.session.clone(),
                branch_id: draft.addr.branch.clone(),
                run_id,
                epoch: draft.epoch.max(0) as u64,
                calls: driver::tool_draft::views(&draft.tools),
            };
            if tx.try_send(Envelope { addr: draft.addr.clone(), run: Some(run_id), seq: None, ev }).is_err() {
                return true;
            }
            self.tools_rev = draft.tools_rev;
        }
        false
    }
}

struct Inner {
    shutdown_token: tokio_util::sync::CancellationToken,
    shutdown_complete: std::sync::OnceLock<tokio_util::sync::CancellationToken>,
    run_work: tokio_util::task::TaskTracker,
    backend_work: tokio_util::task::TaskTracker,
    mcp: Mutex<Option<crate::builtin::mcp::McpHandle>>,
    plugin_store: plugin_store::PluginStore,
    writer: db::Writer,
    readers: Arc<db::ReadPool>,
    locks_dir: PathBuf,
    file_locks_dir: PathBuf,
    vesperforge_home: Option<PathBuf>,
    owner: String,
    _lock: ProcLock,
    registry: Arc<Registry>,
    permission_mode: Option<PermissionMode>,
    plugin_host: Arc<crate::ext::reload::PluginHost>,
    plugin_stamp_revision: AtomicU64,
    plugin_stamps: Mutex<HashMap<PathBuf, Arc<actions::WorkspacePluginStamp>>>,
    plugin_reloads: Mutex<HashMap<(PathBuf, String), actions::PendingReload>>,
    sandbox_offers: Mutex<HashMap<i64, sandbox_action::Offer>>,
    rollback_plans: Mutex<HashMap<String, rollback::CachedPlan>>,
    diff_undos: Mutex<HashMap<String, sessions::DiffUndoEntry>>,
    file_writes: Mutex<HashMap<String, Weak<tokio::sync::Mutex<()>>>>,
    model: Arc<dyn Model>,
    bus: ShardedBus,
    plugin_views: plugin_views::PendingViews,
    plugin_live_publish: Mutex<()>,
    active_tasks: jobs::ActiveTasks,
    /// Plugins whose global task queue this process runs now.
    task_lanes: Mutex<std::collections::HashSet<String>>,
    builtin_plugins: AtomicBool,
    global_plugins: tokio::sync::Mutex<Option<BTreeMap<String, actions::GlobalPlugin>>>,
    live_drafts: RwLock<HashMap<i64, Arc<Mutex<driver::LiveDraft>>>>,
    draft_flusher: std::sync::OnceLock<()>,
    #[cfg(test)]
    draft_checkpointed: tokio::sync::Notify,
    live: Mutex<HashMap<i64, watch::Sender<bool>>>,
    /// Wakes the tasks that wait for a run of this process to leave `live` with its end stored.
    run_closed: tokio::sync::Notify,
    approvals: Mutex<HashMap<i64, oneshot::Sender<ApprovalDecision>>>,
    /// Waiting `ask_user` calls by call node. Each receives the result its call commits.
    questions: Mutex<HashMap<i64, oneshot::Sender<String>>>,
    /// Approvals a person gave for the rest of a session, by session uid. Memory only.
    session_approvals: Mutex<HashMap<String, crate::builtin::guard::SessionApprovals>>,
    /// Labels of the session approvals that let a running call skip its question, by call node,
    /// until its receipt records them.
    rule_hits: Mutex<HashMap<i64, String>>,
    /// Call nodes whose receipt records a plan mode block, until the receipt commits.
    plan_blocks: Mutex<std::collections::HashSet<i64>>,
    /// Call nodes explicitly approved once by a human, until their receipt commits.
    human_approved: Mutex<std::collections::HashSet<i64>>,
    teams: team::budget::Teams,
    loop_budget: Mutex<driver::loop_driver::LoopBudget>,
    /// Serializes member wakes of this process. Held only across one wake's short transaction.
    wake_gate: Mutex<()>,
    reap_gate: Mutex<()>,
    team_pulses: team::activity::Pulses,
    #[cfg(test)]
    pub(crate) on_snapshot_before_copy_read: Mutex<Option<Box<dyn FnMut(i64, &str) -> bool + Send>>>,
    jobs: jobs::JobManager,
    log_poll: Duration,
    log_poll_explicit: bool,
    search: Arc<search::SearchStore>,
    /// Wakes the thread that brings the search index up to committed rows.
    search_wake: std::sync::mpsc::SyncSender<()>,
    /// Reviews this process runs.
    reviews: review::Reviews,
    /// Slots of the reviews that may run at once.
    review_slots: Arc<tokio::sync::Semaphore>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        self.shutdown_token.cancel();
    }
}

/// What a host can do during a run. Team membership takes precedence over the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostCapabilities {
    pub interactive_approvals: bool,
    pub interactive_questions: bool,
    pub sandbox_elevation: bool,
    pub background_jobs: bool,
    pub full_access_teams: bool,
}

impl HostCapabilities {
    pub const WEB: Self = Self {
        interactive_approvals: true,
        interactive_questions: true,
        sandbox_elevation: true,
        background_jobs: true,
        full_access_teams: true,
    };
    pub const BACKGROUND_WAKE: Self = Self::WEB;
    pub const ACP: Self = Self {
        interactive_approvals: true,
        ..Self::HEADLESS_CLI
    };
    pub const HEADLESS_CLI: Self = Self {
        interactive_approvals: false,
        interactive_questions: false,
        sandbox_elevation: false,
        background_jobs: false,
        full_access_teams: false,
    };

    fn for_team(access: SandboxMode) -> Self {
        Self {
            background_jobs: access != SandboxMode::ReadOnly,
            ..Self::HEADLESS_CLI
        }
    }

    fn for_subtask(self) -> Self {
        Self { interactive_approvals: self.interactive_approvals, ..Self::HEADLESS_CLI }
    }

    fn for_tool_retry(self) -> Self {
        Self {
            sandbox_elevation: self.sandbox_elevation,
            ..self.for_subtask()
        }
    }
}

/// The transport independent session kernel. Clones share one instance.
#[derive(Clone)]
pub struct SessionKernel {
    inner: Arc<Inner>,
    capabilities: HostCapabilities,
    model_windows: Arc<Mutex<ModelWindowCache>>,
}

pub(crate) struct ActiveRun {
    pub id: i64,
    pub turn_key: Option<String>,
    pub status: String,
    pub tail: Option<i64>,
    pub epoch: i64,
}

/// How often a subscription reads its branch log for events of other processes. Writes of this
/// process arrive at once through its broadcast. A process that shares the database cannot reach
/// that broadcast, so an indexed read of the branch log after the cursor catches its commits up.
const LOG_POLL: Duration = Duration::from_millis(500);

/// An exec row `e` of a core `ask_user` call, which waits for an answer and not an approval.
const QUESTION: &str = "(e.class = 'read' AND EXISTS (SELECT 1 FROM node q WHERE q.id = e.call_node_id
     AND json_extract(q.meta_json, '$.tool') = 'ask_user'))";
/// Runs that own their branch. At most one per branch, enforced by a partial unique index.
const ACTIVE: &str = "status IN ('running', 'parked')";
/// Runs whose driver may still append. A `fenced` run lost its branch to `MoveHead`: its late
/// results land after its own tail as receipts, but it never moves the branch head again.
const LIVE: &str = "status IN ('running', 'parked', 'fenced')";

fn active_run(
    conn: &Connection,
    session_id: i64,
    branch_id: &str,
) -> Result<Option<ActiveRun>, KernelError> {
    let sql = format!(
        "SELECT id, turn_key, status, tail_node_id, epoch FROM run
         WHERE session_id = ?1 AND branch_id = ?2 AND {ACTIVE}"
    );
    Ok(conn
        .query_row(&sql, params![session_id, branch_id], |row| {
            Ok(ActiveRun {
                id: row.get(0)?,
                turn_key: row.get(1)?,
                status: row.get(2)?,
                tail: row.get(3)?,
                epoch: row.get(4)?,
            })
        })
        .optional()?)
}

/// The parent of the draft sealed by a crash, if sealing was the latest branch move.
fn recovered_head(
    conn: &Connection,
    session: i64,
    addr: &SessionAddr,
    branch: &tree::BranchRow,
) -> Result<Option<Option<i64>>, KernelError> {
    Ok(conn.query_row(
        "WITH moved AS (
             SELECT json_extract(payload_json, '$.run') AS run FROM change_log
             WHERE session_id = ?1 AND json_extract(payload_json, '$.addr.branch') = ?2
             AND json_extract(payload_json, '$.ev.type') = 'branch_moved'
             AND json_extract(payload_json, '$.ev.rev') = ?3
             AND json_extract(payload_json, '$.ev.head_node_id') = ?4
         )
         SELECT json_extract(log.payload_json, '$.ev.node.parent_id')
         FROM change_log log JOIN moved ON json_extract(log.payload_json, '$.run') = moved.run
         WHERE log.session_id = ?1 AND json_extract(log.payload_json, '$.addr.branch') = ?2
         AND json_extract(log.payload_json, '$.ev.type') = 'node_committed'
         AND json_extract(log.payload_json, '$.ev.node.meta.reason') = 'crashed'
         ORDER BY log.seq LIMIT 1",
        params![session, addr.branch, branch.rev as i64, branch.head],
        |row| row.get(0),
    ).optional()?)
}

fn branch_revision_matches(
    conn: &Connection,
    session: i64,
    addr: &SessionAddr,
    branch: &tree::BranchRow,
    expected: u64,
) -> Result<bool, KernelError> {
    Ok(branch.rev == expected || (expected.checked_add(1) == Some(branch.rev)
        && recovered_head(conn, session, addr, branch)?.is_some()))
}

/// The context limits the latest context setting on `path` records.
fn branch_limits(path: &[Node]) -> context::ContextLimits {
    path.iter()
        .rev()
        .filter(|node| node.kind == NodeKind::Config)
        .find_map(|node| {
            let meta = node
                .meta
                .as_ref()
                .filter(|meta| meta["source"] == CONTEXT_KEY)?;
            serde_json::from_value(meta["limits"].clone()).ok()
        })
        .unwrap_or_default()
}

/// Measures the next request on the model path ending at `head`. A reported input counts only from
/// the generation of a run step on that path, so a checkpoint resets it and text after that step
/// adds its byte estimate. Returns `(used, floor)`.
fn path_input(
    conn: &Connection,
    addr: &SessionAddr,
    head: Option<i64>,
) -> Result<(Option<u64>, Option<u64>), KernelError> {
    let path = tree::model_path(conn, addr, head)?;
    let mut reported = conn.prepare_cached(
        "SELECT CASE
             WHEN tokens_in IS NULL AND tokens_out IS NULL AND cache_read IS NULL
                  AND cache_write IS NULL THEN NULL
             ELSE coalesce(tokens_in, 0) + coalesce(tokens_out, 0) + coalesce(cache_read, 0)
                  + coalesce(cache_write, 0)
         END
         FROM generation WHERE id = ?1",
    )?;
    let mut steps = Vec::with_capacity(path.len());
    for node in &path {
        let input = match node.gen_id.filter(|_| node.kind != NodeKind::Compaction) {
            Some(gen_id) => reported
                .query_row([gen_id], |row| row.get::<_, Option<i64>>(0))?
                .map(|total| u64::try_from(total).unwrap_or(0)),
            None => None,
        };
        steps.push((node.body.len() as u64, input));
    }
    let checkpoint_first = path
        .first()
        .is_some_and(|node| node.kind == NodeKind::Compaction);
    Ok(context::measure(&steps, checkpoint_first))
}

/// The context setting that waits for `branch` to go idle.
pub(in crate::kernel) fn pending_limits(
    conn: &Connection,
    session_id: i64,
    branch: &str,
) -> Result<Option<context::ContextLimits>, KernelError> {
    let raw: Option<String> = conn
        .query_row(
            "SELECT value_json FROM session_kv WHERE session_id = ?1 AND plugin_id = ?2 AND state_key = ?3",
            params![session_id, CONTEXT_PENDING_OWNER, format!("{CONTEXT_PENDING_PREFIX}{branch}")],
            |row| row.get(0),
        )
        .optional()?;
    raw.map(|raw| {
        serde_json::from_str(&raw)
            .map_err(|err| KernelError::Invalid(format!("pending context: {err}")))
    })
    .transpose()
}

/// Stores or clears the context setting that waits for `branch` to go idle.
fn set_pending_limits(
    tx: &Transaction<'_>,
    session_id: i64,
    branch: &str,
    limits: Option<context::ContextLimits>,
) -> Result<(), KernelError> {
    let key = format!("{CONTEXT_PENDING_PREFIX}{branch}");
    match limits {
        Some(limits) => tx.execute(
            "INSERT INTO session_kv (session_id, plugin_id, state_key, value_json) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT (session_id, plugin_id, state_key) DO UPDATE SET value_json = excluded.value_json",
            params![session_id, CONTEXT_PENDING_OWNER, key, serde_json::to_string(&limits).map_err(|err| KernelError::Invalid(err.to_string()))?],
        )?,
        None => tx.execute(
            "DELETE FROM session_kv WHERE session_id = ?1 AND plugin_id = ?2 AND state_key = ?3",
            params![session_id, CONTEXT_PENDING_OWNER, key],
        )?,
    };
    Ok(())
}

/// Rejects content that names a blob this database does not hold.
fn check_blobs(conn: &Connection, content: &[ContentPart]) -> Result<(), KernelError> {
    for part in content {
        if let ContentPart::Blob { hash, .. } = part
            && blob::facts(conn, &blob::parse_hash(hash)?)?.is_none()
        {
            return Err(KernelError::Invalid(format!("unknown blob {hash}")));
        }
    }
    Ok(())
}

/// Binds every blob of `content` to `node_id` in `node_blob`.
fn bind_blobs(
    tx: &Transaction<'_>,
    node_id: i64,
    content: &[ContentPart],
) -> Result<(), KernelError> {
    for row in blob::bindings(tx, content)? {
        tx.execute(
            "INSERT INTO node_blob (node_id, slot, recipe_hash, content_hash, mime, byte_len) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                node_id,
                row.slot,
                row.recipe_hash.as_bytes().as_slice(),
                row.content_hash.as_bytes().as_slice(),
                row.mime,
                row.byte_len
            ],
        )?;
    }
    Ok(())
}

/// Node meta that keeps the full content of a message with attachments.
fn content_meta(content: &[ContentPart], extra: Option<Value>) -> Option<Value> {
    let has_blob = content
        .iter()
        .any(|p| matches!(p, ContentPart::Blob { .. }));
    let mut meta = extra.unwrap_or_else(|| json!({}));
    if has_blob {
        meta["content"] = json!(content);
    }
    meta.as_object()
        .is_some_and(|m| !m.is_empty())
        .then_some(meta)
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn phase(status: &str) -> RunPhase {
    match status {
        "running" => RunPhase::Running,
        "parked" => RunPhase::Parked,
        "done" => RunPhase::Done,
        "aborted" => RunPhase::Aborted,
        "interrupted" => RunPhase::Interrupted,
        "fenced" => RunPhase::Fenced,
        _ => RunPhase::Failed,
    }
}

fn run_state(
    addr: &SessionAddr,
    run_id: i64,
    epoch: i64,
    status: &str,
    turn_key: Option<&str>,
) -> ServerEvent {
    ServerEvent::RunState {
        session_uid: addr.session.clone(),
        branch_id: addr.branch.clone(),
        run_id,
        epoch: epoch.max(0) as u64,
        phase: phase(status),
        turn_key: turn_key.map(str::to_owned),
        resume_turn_key: None,
    }
}

fn branch_moved(addr: &SessionAddr, head: Option<i64>, rev: u64) -> ServerEvent {
    ServerEvent::BranchMoved {
        session_uid: addr.session.clone(),
        branch_id: addr.branch.clone(),
        head_node_id: head,
        rev,
    }
}

/// Serializes JSON with sorted object keys so equal values hash equally.
fn canonical(value: &Value) -> String {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let parts: Vec<String> = keys
                .into_iter()
                .map(|k| format!("{}:{}", Value::String(k.clone()), canonical(&map[k])))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(canonical).collect::<Vec<_>>().join(",")
        ),
        other => other.to_string(),
    }
}

/// Fingerprint of one command request under its op id: the command kind and its fields without
/// the op id. A retry carries the same fingerprint. A different request does not.
fn op_fingerprint(kind: &str, fields: Value) -> String {
    let digest = Sha256::digest(format!("{kind}:{}", canonical(&fields)).as_bytes());
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// Approval fingerprint over `(principal, final_frozen_args, tool, run_id, epoch, policy_rev)`.
pub(crate) fn fingerprint(
    principal: &str,
    args: &Value,
    tool: &str,
    run_id: i64,
    epoch: i64,
    policy_rev: &str,
) -> String {
    let material = json!([principal, canonical(args), tool, run_id, epoch, policy_rev]);
    let digest = Sha256::digest(material.to_string().as_bytes());
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn content_text(content: &[ContentPart]) -> String {
    content
        .iter()
        .filter_map(|p| match p {
            ContentPart::Text { text } => Some(text.as_str()),
            ContentPart::Blob { .. } => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn seq_of(envs: &[Envelope], op_event: usize) -> Option<u64> {
    envs.get(op_event).and_then(|e| e.seq)
}

fn duplicate_ack(env: &Envelope) -> Ack {
    let node = match &env.ev {
        ServerEvent::NodeCommitted { node, .. } => Some(node.id),
        ServerEvent::BranchMoved { head_node_id, .. } => *head_node_id,
        _ => None,
    };
    Ack {
        seq: env.seq,
        run: env.run,
        node,
        branch: Some(env.addr.branch.clone()),
        status: None,
        duplicate: true,
        result: None,
    }
}

fn new_branch_id() -> String {
    let id = uuid::Uuid::new_v4().simple().to_string();
    format!("b{}", id.get(..10).unwrap_or(&id))
}

impl SessionKernel {
    /// Opens the database, takes this process's instance lock and recovers runs of dead processes.
    pub fn start(cfg: KernelConfig) -> Result<Self, KernelError> {
        Self::start_with_permission_mode(cfg, None)
    }

    /// Like `start`, for a registry whose core guard votes by `permission_mode`. The kernel then
    /// keeps a session's switched mode and confines plan mode calls.
    pub fn start_with_permission_mode(
        cfg: KernelConfig,
        permission_mode: Option<PermissionMode>,
    ) -> Result<Self, KernelError> {
        let vesperforge_home = home::resolve_vesperforge_home();
        home::prepare_state_dir(&cfg.data_dir, vesperforge_home.as_deref())?;
        let trust =
            crate::ext::trust::TrustStore::json_file(cfg.data_dir.join("plugin-trust.json"))?;
        let plugin_host = Arc::new(crate::ext::reload::PluginHost::for_workspaces(Arc::new(
            trust,
        )));
        Self::start_configured(cfg, plugin_host, permission_mode)
    }

    /// Opens the kernel with a host-owned plugin policy and trust store.
    pub fn start_with_plugin_host(
        cfg: KernelConfig,
        plugin_host: Arc<crate::ext::reload::PluginHost>,
    ) -> Result<Self, KernelError> {
        Self::start_configured(cfg, plugin_host, None)
    }

    /// Opens the kernel with a host-owned plugin policy, trust store and permission mode.
    pub fn start_with_plugin_host_and_mode(
        cfg: KernelConfig,
        plugin_host: Arc<crate::ext::reload::PluginHost>,
        permission_mode: Option<PermissionMode>,
    ) -> Result<Self, KernelError> {
        Self::start_configured(cfg, plugin_host, permission_mode)
    }

    fn start_configured(
        cfg: KernelConfig,
        plugin_host: Arc<crate::ext::reload::PluginHost>,
        permission_mode: Option<PermissionMode>,
    ) -> Result<Self, KernelError> {
        let vesperforge_home = home::resolve_vesperforge_home();
        home::prepare_state_dir(&cfg.data_dir, vesperforge_home.as_deref())?;
        let locks_dir = cfg.data_dir.join("locks");
        let owner = uuid::Uuid::new_v4().simple().to_string();
        let lock = ProcLock::acquire(&locks_dir, &owner)?;
        let db_path = cfg.data_dir.join("harness.sqlite");
        let opened = db::open(&db_path).and_then(|mut conn| {
            db::ensure_schema(&mut conn, &lock)?;
            sessions::backfill_source_workspaces(&mut conn, &cfg.data_dir)?;
            let readers = db::ReadPool::open(&db_path)?;
            Ok((db::Writer::start(conn)?, Arc::new(readers)))
        });
        let (writer, readers) = match opened {
            Ok(pool) => pool,
            Err(err) => {
                // No run names this owner yet, so its lock file only blocks later starts.
                let _ = lock.retire();
                return Err(err);
            }
        };
        let plugin_store = match plugin_store::PluginStore::open_in_data_dir(&cfg.data_dir, vesperforge_home.as_deref()) {
            Ok(store) => store,
            Err(err) => { let _ = lock.retire(); return Err(err); }
        };
        let search = match search::SearchStore::open(&cfg.data_dir, readers.clone()) {
            Ok(search) => Arc::new(search),
            Err(err) => {
                let _ = lock.retire();
                return Err(err);
            }
        };
        let (search_wake, search_woken) = std::sync::mpsc::sync_channel(1);
        let callbacks = Arc::new(plugin_views::ServiceCallbacks::default());
        let kernel = Self {
            capabilities: HostCapabilities::WEB,
            model_windows: Arc::default(),
            inner: Arc::new(Inner {
                shutdown_token: tokio_util::sync::CancellationToken::new(),
                shutdown_complete: std::sync::OnceLock::new(),
                run_work: tokio_util::task::TaskTracker::new(),
                backend_work: tokio_util::task::TaskTracker::new(),
                mcp: Mutex::new(None),
                writer,
                readers,
                plugin_store,
                locks_dir,
                file_locks_dir: cfg.data_dir.join("file-locks"),
                vesperforge_home,
                owner,
                _lock: lock,
                registry: cfg.registry,
                permission_mode,
                plugin_host: Arc::new(plugin_host.for_kernel(callbacks.clone())),
                plugin_stamp_revision: AtomicU64::new(0),
                plugin_stamps: Mutex::default(),
                plugin_reloads: Mutex::new(HashMap::new()),
                sandbox_offers: Mutex::new(HashMap::new()),
                rollback_plans: Mutex::new(HashMap::new()),
                diff_undos: Mutex::new(HashMap::new()),
                file_writes: Mutex::new(HashMap::new()),
                model: cfg.model,
                bus: ShardedBus::default(),
                plugin_views: plugin_views::PendingViews::default(),
                plugin_live_publish: Mutex::default(),
                active_tasks: jobs::ActiveTasks::default(),
                task_lanes: Mutex::default(),
                builtin_plugins: AtomicBool::new(false),
                global_plugins: tokio::sync::Mutex::default(),
                live_drafts: RwLock::default(),
                draft_flusher: std::sync::OnceLock::new(),
                #[cfg(test)]
                draft_checkpointed: tokio::sync::Notify::new(),
                live: Mutex::new(HashMap::new()),
                run_closed: tokio::sync::Notify::new(),
                approvals: Mutex::new(HashMap::new()),
                questions: Mutex::new(HashMap::new()),
                session_approvals: Mutex::new(HashMap::new()),
                rule_hits: Mutex::new(HashMap::new()),
                plan_blocks: Mutex::new(std::collections::HashSet::new()),
                human_approved: Mutex::new(std::collections::HashSet::new()),
                teams: team::budget::Teams::new(cfg.streams),
                wake_gate: Mutex::new(()),
                reap_gate: Mutex::new(()),
                team_pulses: team::activity::Pulses::default(),
                #[cfg(test)]
                on_snapshot_before_copy_read: Mutex::new(None),
                jobs: jobs::JobManager::default(),
                log_poll: cfg
                    .log_poll
                    .map_or(LOG_POLL, |interval| interval.max(Duration::from_millis(1))),
                log_poll_explicit: cfg.log_poll.is_some(),
                loop_budget: Mutex::default(),
                search: search.clone(),
                search_wake,
                reviews: review::Reviews::default(),
                review_slots: Arc::new(tokio::sync::Semaphore::new(
                    review::MAX_CONCURRENT_REVIEWS,
                )),
            }),
        };
        let _ = callbacks.0.set(Arc::downgrade(&kernel.inner));
        // A start catches up with the rows written since the checkpoint. A rebuild of a store
        // with sessions runs on the sync thread, and searches answer from what it indexed so far.
        let background = search.rebuilding() && !search.database_is_empty().unwrap_or(false);
        if !background && let Err(err) = search.catch_up() {
            eprintln!("search index sync failed: {err}");
        }
        search::spawn_sync(search, search_woken);
        if background {
            kernel.sync_search();
        }
        kernel.recover_dead_runs()?;
        kernel.recover_lost_jobs_of("")?;
        drop(kernel.cached_model_windows());
        Ok(kernel)
    }

    pub fn with_host_capabilities(mut self, capabilities: HostCapabilities) -> Self {
        self.capabilities = capabilities;
        self
    }

    /// Instance id of this process, the `owner` of every run it drives.
    pub fn owner(&self) -> &str {
        &self.inner.owner
    }

    /// Resolved `$VESPERFORGE_HOME` (or `~/.vesperforge`) when available.
    pub fn vesperforge_home(&self) -> Option<&Path> {
        self.inner.vesperforge_home.as_deref()
    }

    /// Validates and canonicalizes a workspace directory against the kernel's data directory and
    /// Vesperforge home layout.
    pub fn validate_workspace(&self, raw: &Path) -> Result<PathBuf, KernelError> {
        let data = self.data_dir().ok();
        workspace_git::validate_workspace(self.vesperforge_home(), data.as_deref(), raw)
    }

    /// Durable revision of the branch projection.
    pub fn view_revision(&self, addr: &SessionAddr) -> Result<u64, KernelError> {
        self.with_db(|conn| {
            let session = tree::session(conn, &addr.session)?;
            tree::branch(conn, session.id, addr)?;
            Ok(tree::last_seq(conn, session.id, &addr.branch)? + 1)
        })
    }

    /// Counts for the recovery page. Reading them proves the database answers.
    pub fn health(&self) -> Result<Health, KernelError> {
        self.with_db(|conn| {
            let sessions: i64 =
                conn.query_row("SELECT COUNT(*) FROM session", [], |row| row.get(0))?;
            let active: i64 = conn.query_row(
                &format!("SELECT COUNT(*) FROM run WHERE {ACTIVE}"),
                [],
                |row| row.get(0),
            )?;
            let journal: String = conn.query_row("PRAGMA journal_mode", [], |row| row.get(0))?;
            Ok(Health {
                sessions: sessions.max(0) as u64,
                active_runs: active.max(0) as u64,
                journal_mode: journal,
            })
        })
    }

    /// Content addressed blob storage shared with the tree.
    pub fn plugin_store(&self) -> &plugin_store::PluginStore {
        &self.inner.plugin_store
    }

    pub fn blobs(&self) -> Blobs {
        Blobs {
            kernel: self.clone(),
        }
    }

    fn with_db<T>(
        &self,
        body: impl FnOnce(&mut Connection) -> Result<T, KernelError>,
    ) -> Result<T, KernelError> {
        self.inner.readers.read(body)
    }

    async fn read_async<T: Send + 'static>(
        &self,
        body: impl FnOnce(&mut Connection) -> Result<T, KernelError> + Send + 'static,
    ) -> Result<T, KernelError> {
        self.inner.readers.read_async(body).await
    }

    fn write<T: Send>(
        &self,
        body: impl FnOnce(&Transaction<'_>) -> Result<T, KernelError> + Send,
    ) -> Result<T, KernelError> {
        self.inner.writer.call(|conn| db::write_tx(conn, body))
    }

    async fn write_async<T: Send + 'static>(
        &self,
        body: impl FnOnce(&Transaction<'_>) -> Result<T, KernelError> + Send + 'static,
    ) -> Result<T, KernelError> {
        self.inner.writer.call_async(|conn| db::write_tx(conn, body)).await
    }

    fn remove_live_draft(&self, run: i64, epoch: i64) {
        let mut drafts = self.inner.live_drafts.write().unwrap_or_else(PoisonError::into_inner);
        if drafts.get(&run).is_some_and(|slot| lock(slot).epoch == epoch) {
            drafts.remove(&run);
        }
    }

    fn live_draft(&self, run: i64) -> Option<Arc<Mutex<driver::LiveDraft>>> {
        self.inner.live_drafts.read().unwrap_or_else(PoisonError::into_inner).get(&run).cloned()
    }

    fn take_live_draft(&self, run: i64, epoch: i64) -> Option<Value> {
        let slot = self.live_draft(run)?;
        let mut draft = lock(&slot);
        // Keep the sealed text until the close commits, so a rollback cannot lose it.
        if draft.epoch != epoch {
            return Some(Value::Null);
        }
        draft.sealed = true;
        draft.tools.clear();
        Some(json!({ "text": draft.text, "reasoning": draft.reasoning }))
    }

    fn emit(&self, envs: Vec<Envelope>) {
        for env in envs {
            if let ServerEvent::RunState { run_id, epoch, phase, .. } = &env.ev
                && matches!(phase, RunPhase::Done | RunPhase::Aborted | RunPhase::Interrupted | RunPhase::Failed)
            {
                self.remove_live_draft(*run_id, *epoch as i64);
            }
            if team::is_team_event(&env.ev) {
                let team = self.with_db(|conn| {
                    Ok(conn.query_row(
                        "SELECT m.team_id FROM member m JOIN session s ON s.id = m.session_id WHERE s.uid = ?1",
                        [&env.addr.session],
                        |row| row.get::<_, i64>(0),
                    ).optional()?)
                });
                match team {
                    Ok(Some(team)) => self.inner.bus.teams.send(&team, || TeamSignal::JournalCommitted),
                    Ok(None) => (),
                    Err(err) => eprintln!("vf-harness: cannot route team event: {err}"),
                }
            }
            self.inner.bus.sessions.send(env.addr.session.as_str(), || BusEvent::Envelope {
                envelope: env.clone(),
                step_base_seq: None,
            });
        }
        self.sync_search();
    }

    fn peer_owners(&self) -> impl Iterator<Item = String> + use<> {
        let own = self.owner().to_owned();
        std::fs::read_dir(&self.inner.locks_dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(move |entry| {
                let name = entry.file_name();
                let owner = name.to_str()?.strip_prefix("proc-")?.strip_suffix(".lock")?;
                (owner != own && !owner.is_empty()
                    && owner.bytes().all(|byte| byte.is_ascii_alphanumeric() || byte == b'-'))
                    .then(|| owner.to_owned())
            })
    }

    fn reap_peers(&self) -> Result<(), KernelError> {
        for owner in self.peer_owners() {
            self.reap_dead_owner(&owner)?;
        }
        Ok(())
    }

    fn log_poll_timer(&self) -> tokio::time::Sleep {
        let interval = if self.inner.log_poll_explicit || self.peer_owners().next().is_some() {
            self.inner.log_poll
        } else {
            Duration::from_secs(5)
        };
        tokio::time::sleep(interval)
    }

    async fn cross_process_poll(&self, mut timer: std::pin::Pin<&mut tokio::time::Sleep>) {
        loop {
            timer.as_mut().await;
            let mut owners = self.peer_owners().peekable();
            let peers = owners.peek().is_some();
            let poll = peers || self.inner.log_poll_explicit;
            let interval = if poll { self.inner.log_poll } else { Duration::from_secs(5) };
            timer.as_mut().reset(tokio::time::Instant::now() + interval);
            if peers {
                let kernel = self.clone();
                let recovered = tokio::task::spawn_blocking(move || {
                    for owner in owners {
                        kernel.reap_dead_owner(&owner)?;
                    }
                    Ok::<_, KernelError>(())
                }).await;
                match recovered {
                    Ok(Ok(())) => (),
                    Ok(Err(err)) => eprintln!("vf-harness: recover peer: {err}"),
                    Err(err) => eprintln!("vf-harness: peer recovery task: {err}"),
                }
            }
            if poll {
                return;
            }
        }
    }

    /// Asks the search thread to index rows committed since its last sync. It never waits.
    fn sync_search(&self) {
        let _ = self.inner.search_wake.try_send(());
    }

    /// Searches session titles and conversation text across sessions. Blocks on SQLite and the
    /// index, so an async caller runs it on a blocking thread.
    pub fn search(
        &self,
        query: &vf_harness_proto::search::SearchQuery,
    ) -> Result<vf_harness_proto::search::SearchResponse, KernelError> {
        self.inner.search.search(query)
    }

    /// Indexes committed rows and writes the search checkpoint when it changed.
    pub fn persist_search_index(&self) -> Result<(), KernelError> {
        self.inner.search.persist()
    }

    /// Ties the installed MCP clients to the lifetime of this kernel.
    pub fn with_mcp(self, mcp: crate::builtin::mcp::McpHandle) -> Self {
        *lock(&self.inner.mcp) = Some(mcp);
        self
    }

    pub(crate) fn shutdown_token(&self) -> tokio_util::sync::CancellationToken {
        self.inner.shutdown_token.clone()
    }

    fn admit_run(&self) -> Result<(), KernelError> {
        if self.inner.shutdown_token.is_cancelled() {
            return Err(KernelError::Rejected {
                code: "shutting_down",
                message: "the session kernel is shutting down",
            });
        }
        Ok(())
    }

    /// Starts shutting down so the host can stop accepting connections and drain in parallel.
    pub fn begin_shutdown(&self) {
        self.shutdown_completion();
    }

    /// Stops this instance's work and flushes its durable state. Concurrent callers share the drain.
    pub async fn shutdown(&self) {
        self.shutdown_completion().cancelled().await;
    }

    fn shutdown_completion(&self) -> &tokio_util::sync::CancellationToken {
        self.inner.shutdown_token.cancel();
        self.inner.shutdown_complete.get_or_init(|| {
            let completion = tokio_util::sync::CancellationToken::new();
            let done = completion.clone().drop_guard();
            let kernel = self.clone();
            tokio::spawn(async move {
                let _done = done;
                kernel.drain_shutdown().await;
            });
            completion
        })
    }

    async fn drain_shutdown(&self) {
        let kernel = self.clone();
        match tokio::task::spawn_blocking(move || kernel.interrupt_owned_runs()).await {
            Ok(Ok(())) => {}
            Ok(Err(err)) => eprintln!("vf-harness: interrupt runs: {err}"),
            Err(err) => eprintln!("vf-harness: interrupt task: {err}"),
        }
        {
            let live = lock(&self.inner.live);
            for cancel in live.values() {
                cancel.send_replace(true);
            }
            self.inner.run_work.close();
        }
        self.inner.backend_work.close();
        let mcp = lock(&self.inner.mcp).take();
        tokio::join!(
            self.shutdown_jobs(),
            self.inner.plugin_host.processes.shutdown(),
            self.inner.plugin_host.services.shutdown(),
            self.inner.backend_work.wait(),
            self.inner.run_work.wait(),
            async {
                if let Some(mcp) = mcp {
                    mcp.shutdown().await;
                }
            },
            async {
                loop {
                    let closed = self.inner.run_closed.notified();
                    tokio::pin!(closed);
                    closed.as_mut().enable();
                    if lock(&self.inner.live).is_empty() {
                        break;
                    }
                    closed.await;
                }
            },
        );
        let kernel = self.clone();
        match tokio::task::spawn_blocking(move || kernel.persist_search_index()).await {
            Ok(Ok(())) => {}
            Ok(Err(err)) => eprintln!("vf-harness: flush search on shutdown: {err}"),
            Err(err) => eprintln!("vf-harness: flush search task: {err}"),
        }
        if let Err(err) = self.inner.writer.checkpoint().await {
            eprintln!("vf-harness: checkpoint on shutdown: {err}");
        }
    }

    fn interrupt_owned_runs(&self) -> Result<(), KernelError> {
        let envs = self.write(|tx| {
            let sql = format!(
                "SELECT r.id, r.epoch, s.uid, r.branch_id FROM run r JOIN session s ON s.id = r.session_id
                 WHERE r.owner = ?1 AND r.{LIVE} ORDER BY r.id DESC"
            );
            let mut stmt = tx.prepare(&sql)?;
            let rows = stmt.query_map([self.owner()], |row| {
                Ok((row.get(0)?, row.get(1)?, SessionAddr {
                    session: row.get(2)?,
                    branch: row.get(3)?,
                }))
            })?;
            let mut envs = Vec::new();
            for row in rows {
                let (id, epoch, addr) = row?;
                envs.extend(self.close_run(tx, &addr, id, epoch, "interrupted", Some("shutdown"), None)?);
            }
            tx.execute("UPDATE backend_task SET cancel = 1 WHERE owner = ?1", [self.owner()])?;
            Ok(envs)
        })?;
        self.emit(envs);
        Ok(())
    }

    /// Creates a session with a `main` branch. The host overlay is published before the session
    /// row exists, so a failed injection leaves no session behind and the first prompt already
    /// sees every injected tool.
    pub async fn open(
        &self,
        cwd: PathBuf,
        host: HostInjection,
    ) -> Result<SessionAddr, KernelError> {
        self.open_host(cwd, host, None).await.map(|(addr, _)| addr)
    }

    pub(crate) async fn open_host(
        &self,
        cwd: PathBuf,
        host: HostInjection,
        owner: Option<watch::Sender<()>>,
    ) -> Result<(SessionAddr, Option<HostOverlay>), KernelError> {
        self.open_as(uuid::Uuid::now_v7().to_string(), cwd, None, host, owner)
            .await
    }

    /// Opens a session under the uid `uid`, which nothing else uses yet.
    pub(in crate::kernel) async fn open_as(
        &self,
        uid: String,
        cwd: PathBuf,
        source_workspace: Option<&Path>,
        host: HostInjection,
        owner: Option<watch::Sender<()>>,
    ) -> Result<(SessionAddr, Option<HostOverlay>), KernelError> {
        let cwd = match source_workspace {
            Some(source) => {
                self.validate_workspace(source)?;
                cwd
            }
            None => self.validate_workspace(&cwd)?,
        };
        let addr = SessionAddr {
            session: uid,
            branch: "main".to_owned(),
        };
        let prompt_blob = self.store_host_prompt(host.system_prompt.as_deref())?;
        let overlay = self.host_overlay(&addr, owner.as_ref(), host.caller_env.clone());
        let config = self.mount(&addr, &cwd, host, prompt_blob, owner)?;
        let envs = self.write(|tx| {
            let now = db::now_ms();
            tx.execute(
                "INSERT INTO session (uid, workspace_root, source_workspace, created_ms)
                 VALUES (?1, ?2, ?3, ?4)",
                params![addr.session, cwd.to_string_lossy(), source_workspace.map(Path::to_string_lossy), now],
            )?;
            let session_id = tx.last_insert_rowid();
            tx.execute(
                "INSERT INTO branch (session_id, id, name, head_node_id, rev, updated_ms) VALUES (?1, 'main', 'main', NULL, 0, ?2)",
                params![session_id, now],
            )?;
            match config {
                Some(mounted) => self.record_config(tx, session_id, &addr, None, mounted),
                None => Ok(Vec::new()),
            }
        })?;
        self.emit(envs);
        self.refresh_plugins(&addr, &cwd).await?;
        Ok((addr, overlay))
    }

    /// Re-attaches a host to an existing branch and republishes its overlay. A host without a
    /// system prompt keeps the one the branch already has. A changed injection is recorded as a
    /// `config` node when the branch is idle.
    pub async fn attach(&self, addr: &SessionAddr, host: HostInjection) -> Result<(), KernelError> {
        self.attach_host(addr, host, None, false).await.map(|_| ())
    }

    pub(crate) async fn attach_host(
        &self,
        addr: &SessionAddr,
        mut host: HostInjection,
        owner: Option<watch::Sender<()>>,
        replay: bool,
    ) -> Result<AttachedHost, KernelError> {
        self.reap_peers()?;
        let overlay = self.host_overlay(addr, owner.as_ref(), host.caller_env.clone());
        let supplied_blob = self.store_host_prompt(host.system_prompt.as_deref())?;
        let (envs, selection, history) = self.write(|tx| {
            let s = tree::session(tx, &addr.session)?;
            team::admit_write(tx, s.id)?;
            let b = tree::branch(tx, s.id, addr)?;
            let active = active_run(tx, s.id, &addr.branch)?.is_some();
            if active && (owner.is_some() || driver::subtask::in_subtask(tx, s.id, &addr.branch)?) {
                return Err(KernelError::Busy(format!(
                    "branch {} already has a running turn",
                    addr.branch
                )));
            }
            let mut path = tree::path(tx, &addr.session, b.head)?;
            let selection = match self.model_selection(&path) {
                Ok(selection) => selection,
                Err(KernelError::Rejected {
                    code: "no_model_available",
                    ..
                }) => None,
                Err(err) => return Err(err),
            };
            let prompt_blob = if host.system_prompt.is_some() {
                supplied_blob
            } else if let Some((text, hash)) = Self::stored_host_prompt(tx, b.head)? {
                host.system_prompt = Some(text);
                Some(hash)
            } else {
                None
            };
            if replay {
                tool_action::restore_unknown_status(tx, s.id, &mut path)?;
            }
            let mounted =
                self.mount(addr, Path::new(&s.workspace_root), host, prompt_blob, owner)?;
            let last = path
                .iter()
                .rev()
                .find(|n| n.kind == NodeKind::Config && model::meta_str(n, "source") == "host")
                .and_then(|n| n.meta.as_ref());
            let envs = if let Some(mounted) = mounted.filter(|mounted| {
                !active
                    && !last.is_some_and(|m| {
                        m.get("tools") == mounted.meta.get("tools")
                            && m.get("sections") == mounted.meta.get("sections")
                    })
            }) {
                self.record_config(tx, s.id, addr, b.head, mounted)?
            } else {
                Vec::new()
            };
            Ok((envs, selection, if replay { path } else { Vec::new() }))
        })?;
        self.emit(envs);
        self.refresh_plugins(addr, &self.workspace(addr)?).await?;
        Ok(AttachedHost {
            overlay,
            selection,
            history,
        })
    }

    fn host_overlay(
        &self,
        addr: &SessionAddr,
        owner: Option<&watch::Sender<()>>,
        caller_env: Option<Arc<BTreeMap<String, String>>>,
    ) -> Option<HostOverlay> {
        owner.map(|owner| HostOverlay {
            registry: self.inner.registry.clone(),
            addr: addr.clone(),
            owner: owner.subscribe(),
            caller_env,
        })
    }

    fn store_host_prompt(&self, prompt: Option<&str>) -> Result<Option<String>, KernelError> {
        prompt
            .map(|text| self.blobs().put(text.as_bytes(), HOST_PROMPT_MIME))
            .transpose()
    }

    /// Reads the prompt attached to the nearest host configuration on this branch.
    fn stored_host_prompt(
        conn: &Connection,
        head: Option<i64>,
    ) -> Result<Option<(String, String)>, KernelError> {
        let hash: Option<String> = conn.query_row(
            "WITH RECURSIVE ancestors(id, parent_id, host) AS (
                SELECT id, parent_id, kind = 'config' AND COALESCE(json_extract(meta_json, '$.source') = 'host', 0)
                FROM node WHERE id = ?1
                UNION ALL
                SELECT n.id, n.parent_id, n.kind = 'config' AND COALESCE(json_extract(n.meta_json, '$.source') = 'host', 0)
                FROM node n JOIN ancestors a ON n.id = a.parent_id WHERE NOT a.host
             )
             SELECT lower(hex(b.content_hash)) FROM ancestors a JOIN node_blob b ON b.node_id = a.id
             WHERE a.host AND b.slot = ?2",
            params![head, HOST_PROMPT_KEY],
            |row| row.get(0),
        ).optional()?;
        let Some(hash) = hash else {
            return Ok(None);
        };
        let (bytes, _) = blob::get(conn, &hash)?
            .ok_or_else(|| KernelError::Blob(format!("blob {hash} is missing")))?;
        let text = String::from_utf8(bytes).map_err(|err| KernelError::Blob(err.to_string()))?;
        Ok(Some((text, hash)))
    }

    fn refresh_host_prompt(
        &self,
        conn: &Connection,
        addr: &SessionAddr,
        head: Option<i64>,
    ) -> Result<(), KernelError> {
        let section = Self::stored_host_prompt(conn, head)?.map(|(text, _)| prompt_section(text));
        self.inner
            .registry
            .refresh_overlay_section(addr, HOST_PROMPT_KEY, section);
        Ok(())
    }

    /// Refreshes the system prompt from the branch without writing a new configuration.
    pub fn restore_host_overlay(&self, addr: &SessionAddr) -> Result<(), KernelError> {
        self.with_db(|conn| {
            let session = tree::session(conn, &addr.session)?;
            let branch = tree::branch(conn, session.id, addr)?;
            self.refresh_host_prompt(conn, addr, branch.head)
        })
    }

    /// Publishes the host overlay of `addr`. An empty injection clears the overlay a previous
    /// host left, so its tools do not outlive it.
    fn mount(
        &self,
        addr: &SessionAddr,
        workspace: &Path,
        host: HostInjection,
        prompt_blob: Option<String>,
        owner: Option<watch::Sender<()>>,
    ) -> Result<Option<Mounted>, KernelError> {
        let mut contribs = host.contributions;
        contribs.extend(host.system_prompt.map(prompt_section));
        if contribs.is_empty() {
            self.inner
                .registry
                .publish_host_overlay(addr, Vec::new(), owner)
                .map_err(|err| KernelError::Invalid(err.to_string()))?;
            return Ok(None);
        }
        let mut tools = Vec::new();
        let mut sections = Vec::new();
        let mut scope = None;
        for c in &contribs {
            match &c.item {
                Item::Tool(tool) => tools.push(tool.spec().name.clone()),
                Item::Section { key, text } => {
                    let digest = Sha256::digest(text.as_bytes());
                    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
                    sections.push(json!({ "key": key, "sha256": hex }));
                }
                // Hosts without a driver can still attach if the workspace is offline.
                Item::Driver(_) => scope = Some(workspace),
                Item::Guard(_) | Item::Hook(_) => {}
            }
        }
        let rev = self
            .inner
            .registry
            .publish_host_overlay_for_workspace(addr, scope, contribs, owner)
            .map_err(|err| KernelError::Invalid(err.to_string()))?;
        Ok(Some(Mounted {
            meta: json!({ "source": "host", "registry_rev": rev, "tools": tools, "sections": sections }),
            prompt_blob,
        }))
    }

    fn record_config(
        &self,
        tx: &Transaction<'_>,
        session_id: i64,
        addr: &SessionAddr,
        head: Option<i64>,
        mounted: Mounted,
    ) -> Result<Vec<Envelope>, KernelError> {
        let id = tree::insert_node(
            tx,
            session_id,
            NewNode {
                parent: head,
                gen_id: None,
                kind: NodeKind::Config,
                call_node_id: None,
                call_id: None,
                body: "host",
                meta: Some(mounted.meta),
            },
        )?;
        if let Some(hash) = &mounted.prompt_blob {
            let content_hash = blob::parse_hash(hash)?;
            let facts = blob::facts(tx, &content_hash)?
                .ok_or_else(|| KernelError::Blob(format!("blob {hash} is missing")))?;
            tx.execute(
                "INSERT INTO node_blob (node_id, slot, recipe_hash, content_hash, mime, byte_len) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    id,
                    HOST_PROMPT_KEY,
                    facts.recipe_hash.as_bytes().as_slice(),
                    content_hash.as_bytes().as_slice(),
                    HOST_PROMPT_MIME,
                    i64::try_from(facts.byte_len).unwrap_or(i64::MAX)
                ],
            )?;
        }
        if !tree::cas_head(tx, session_id, &addr.branch, head, id)? {
            return Err(KernelError::Stale(
                "branch moved while recording config".to_owned(),
            ));
        }
        let b = tree::branch(tx, session_id, addr)?;
        let node = tree::node(tx, &addr.session, id)?;
        Ok(vec![
            tree::log(
                tx,
                session_id,
                None,
                addr,
                None,
                tree::node_event(addr, node),
            )?,
            tree::log(
                tx,
                session_id,
                None,
                addr,
                None,
                branch_moved(addr, Some(id), b.rev),
            )?,
        ])
    }

    /// Applies one command.
    pub async fn dispatch(&self, cmd: KernelCommand) -> Result<Ack, KernelError> {
        self.admit_run()?;
        if matches!(
            cmd,
            KernelCommand::Prompt { .. }
                | KernelCommand::Compact { .. }
                | KernelCommand::SelectModel { .. }
                | KernelCommand::Action { .. }
        ) {
            self.ensure_dynamic_models().await;
        }
        match cmd {
            KernelCommand::RunPluginTool { addr, op, plugin, tool, args, summary } =>
                self.run_plugin_tool(addr, op, plugin, tool, args, summary).await,
            KernelCommand::Prompt {
                addr,
                op,
                content,
                expected_head,
                turn_key,
                plan_implement,
            } => self.prompt(addr, op, content, expected_head, turn_key, plan_implement, None, None),
            KernelCommand::Steer {
                addr,
                op,
                turn_key,
                content,
            } => self.steer(&addr, &op, &turn_key, &content),
            KernelCommand::Cancel { addr } => self.cancel(&addr),
            KernelCommand::SetConfig {
                addr,
                op,
                key,
                value,
            } => self
                .set_config(&addr, &op, &key, value, None)
                .map(|(ack, _)| ack),
            KernelCommand::Resolve { approval, decision } => self.resolve(&approval, decision),
            KernelCommand::AnswerUser {
                addr,
                op,
                call_node_id,
                fingerprint,
                answer,
                skipped,
            } => self.answer_user(&addr, &op, call_node_id, &fingerprint, &answer, skipped),
            KernelCommand::SelectModel {
                addr,
                op,
                expected_head,
                model,
                effort,
            } => {
                let effort = effort
                    .map(|name| {
                        Effort::parse(&name).ok_or_else(|| {
                            KernelError::Invalid(format!("unknown reasoning effort {name}"))
                        })
                    })
                    .transpose()?;
                let choice = ModelChoice {
                    model: Some(model),
                    effort,
                };
                self.select_model(&addr, None, Some(&op), Some(expected_head), choice)
                    .map(|(ack, _)| ack)
            }
            KernelCommand::Fork { addr, op, at, name } => self.fork(&addr, &op, at, &name),
            KernelCommand::MoveHead {
                addr,
                op,
                to,
                expected_rev,
            } => self.move_head(&addr, &op, to, expected_rev),
            KernelCommand::FileRollback {
                addr,
                op,
                plan_id,
                plan_fp,
                choices,
            } => {
                lock(&self.inner.diff_undos).remove(&addr.session);
                let kernel = self.clone();
                tokio::task::spawn_blocking(move || {
                    kernel.file_rollback(&addr, &op, &plan_id, &plan_fp, &choices)
                })
                .await
                .map_err(|err| KernelError::Io(std::io::Error::other(err)))?
            }

            KernelCommand::Compact { addr, op } => self.compact(&addr, &op).await,
            KernelCommand::Action {
                addr,
                op,
                instance,
                action_id,
                input,
                view_revision,
            } if instance == "host" => {
                let kernel = self.clone();
                tokio::spawn(async move {
                    kernel
                        .dispatch_host_action(&addr, &op, view_revision, &action_id, &input)
                        .await
                })
                .await
                .map_err(|err| KernelError::Io(std::io::Error::other(err)))?
            }
            KernelCommand::Action { .. } => Err(KernelError::Unsupported(
                "view actions are not available in this build".to_owned(),
            )),
            KernelCommand::CreateTeam {
                op,
                workspace,
                preset,
                brief,
                selection,
                session_uid,
                attachments,
            } => self.create_team(
                &op,
                &workspace,
                preset,
                &brief,
                &attachments,
                selection.as_ref(),
                session_uid.as_deref(),
            ),
            KernelCommand::Post {
                op,
                team,
                targets,
                body,
                reply_to,
                needs_reply,
                selected_ids,
                attachments,
            } => self.post(
                &op,
                team,
                &targets,
                &body,
                &attachments,
                reply_to,
                needs_reply,
                &selected_ids,
            ),
            KernelCommand::StopMembers { team, targets } => self.stop_members(team, &targets),
            KernelCommand::SetExternalInbox { team, enabled } => {
                self.set_external_inbox(team, enabled)
            }
            KernelCommand::CopyPath {
                addr,
                op,
                node,
                cwd,
            } => self.copy_path_once(&addr, &op, node, &cwd),
            KernelCommand::KeepBtw {
                addr,
                op,
                anchor_head,
                name,
                question,
                answer,
            } => self.keep_btw(&addr, &op, anchor_head, name.as_deref(), &question, &answer),
            KernelCommand::LabelNode {
                session_uid,
                op,
                node_id,
                label,
            } => self.label_node_cmd(&session_uid, Some(&op), node_id, label.as_deref()),
        }
    }

    /// Copies the committed path to `node` on `addr` into a new fine-grained session in `cwd`.
    /// One transaction claims the op on the source session, writes the copy and records on the
    /// source log which session the op made, so a replay returns the same copy and a changed
    /// request conflicts. Any committed path is visible to the person, a member's too: the source
    /// keeps running and gains no node, and the node must be on the path of `addr`. The copy has
    /// no member row, so no team preset reaches it, and its runs vote by the launch mode like
    /// every fine-grained session.
    fn copy_path_once(
        &self,
        addr: &SessionAddr,
        op: &OpId,
        node: i64,
        cwd: &str,
    ) -> Result<Ack, KernelError> {
        let dir = Path::new(cwd);
        if !dir.is_absolute() || !dir.is_dir() {
            return Err(KernelError::Invalid(format!(
                "workspace {cwd} is not an absolute directory"
            )));
        }
        let root = normalized_workspace(dir)?;
        let root = root
            .to_str()
            .ok_or_else(|| KernelError::Invalid("workspace is not UTF-8".to_owned()))?;
        let request = op_fingerprint(
            "copy_path",
            json!({ "addr": addr, "node": node, "cwd": root }),
        );
        let (copy, envs, duplicate) = self.write(|tx| {
            let s = tree::session(tx, &addr.session)?;
            tree::branch(tx, s.id, addr)?;
            if let Some(env) = tree::claim_op(tx, s.id, &op.0, &request)? {
                let copy = match &env.ev {
                    ServerEvent::DocPatch { value, .. } => {
                        value["copy"].as_str().map(str::to_owned)
                    }
                    _ => None,
                };
                let copy = copy.ok_or_else(|| {
                    KernelError::Conflict(format!("op {} was used for another command", op.0))
                })?;
                return Ok((copy, Vec::new(), true));
            }
            let copy = Self::copy_path_in_tx(tx, addr, node, root)?;
            let env = tree::log(
                tx,
                s.id,
                Some(&op.0),
                addr,
                None,
                ServerEvent::DocPatch {
                    session_uid: addr.session.clone(),
                    scope: "copy_path".to_owned(),
                    plugin_id: crate::builtin::session::SESSION_TOOLS.to_owned(),
                    branch_id: Some(addr.branch.clone()),
                    key: Some(copy.session.clone()),
                    value: json!({ "copy": copy.session, "node": node }),
                },
            )?;
            Ok((copy.session, vec![env], false))
        })?;
        self.emit(envs);
        Ok(Ack {
            branch: Some("main".to_owned()),
            status: Some("copied".to_owned()),
            duplicate,
            result: Some(json!({ "session": copy, "branch": "main" })),
            ..Ack::default()
        })
    }

    /// Reads the immutable member identity of a session again, for a run that started before.
    fn is_member(&self, session: i64) -> Result<bool, KernelError> {
        self.with_db(|conn| Ok(team::member_for(conn, session)?.is_some()))
    }

    pub(crate) fn prompt_host(
        &self,
        overlay: &HostOverlay,
        op: OpId,
        content: Vec<ContentPart>,
    ) -> Result<Ack, KernelError> {
        self.prompt_host_with_limit(overlay, op, content, None)
    }

    /// `prompt_host` for a run whose tree makes at most `max_model_calls` model calls.
    pub(crate) fn prompt_host_with_limit(
        &self,
        overlay: &HostOverlay,
        op: OpId,
        content: Vec<ContentPart>,
        max_model_calls: Option<std::num::NonZeroUsize>,
    ) -> Result<Ack, KernelError> {
        let addr = overlay.addr.clone();
        self.prompt(addr, op, content, None, None, false, Some(overlay), max_model_calls)
    }

    #[allow(clippy::too_many_arguments)]
    fn prompt(
        &self,
        addr: SessionAddr,
        op: OpId,
        content: Vec<ContentPart>,
        expected_head: Option<i64>,
        turn_key: Option<String>,
        plan_implement: bool,
        overlay: Option<&HostOverlay>,
        max_model_calls: Option<std::num::NonZeroUsize>,
    ) -> Result<Ack, KernelError> {
        if turn_key.as_deref().map(str::trim) == Some(BRANCH_SUMMARY_TURN_KEY) {
            return Err(KernelError::Invalid(RESERVED_BRANCH_SUMMARY.into()));
        }
        self.reap_peers()?;
        if content.is_empty() {
            return Err(KernelError::Invalid("prompt content is empty".to_owned()));
        }
        let text = content_text(&content);
        let mut fields = json!({
            "addr": addr,
            "content": content,
            "expected_head": expected_head,
            "turn_key": turn_key
        });
        if plan_implement {
            fields["plan_implement"] = json!(true);
        }
        let request = op_fingerprint("prompt", fields);
        let (ack, envs, start, fenced_summary_run) = self.write(|tx| {
            let s = tree::session(tx, &addr.session)?;
            team::admit_write(tx, s.id)?;
            if overlay.is_some_and(|overlay| !overlay.is_open()) {
                return Err(KernelError::Conflict(
                    "the host overlay has closed".to_owned(),
                ));
            }
            if let Some(env) = tree::claim_op(tx, s.id, &op.0, &request)? {
                return Ok((duplicate_ack(&env), Vec::new(), None, None));
            }
            let b = tree::branch(tx, s.id, &addr)?;
            if expected_head.is_some() && expected_head != b.head
                && recovered_head(tx, s.id, &addr, &b)? != Some(expected_head)
            {
                return Err(KernelError::Stale(format!(
                    "branch head is {:?}, not {expected_head:?}",
                    b.head
                )));
            }
            let mut envs = Vec::new();
            let mut fenced_summary_run = None;
            if let Some(run) = active_run(tx, s.id, &addr.branch)? {
                if run.turn_key.as_deref() == Some(BRANCH_SUMMARY_TURN_KEY)
                    && tx.query_row(
                        "SELECT NOT EXISTS (SELECT 1 FROM exec WHERE run_id = ?1)",
                        [run.id],
                        |row| row.get::<_, bool>(0),
                    )?
                {
                    tx.execute(
                        "UPDATE run SET status = 'fenced', updated_ms = ?1 WHERE id = ?2",
                        params![db::now_ms(), run.id],
                    )?;
                    envs.push(tree::log(
                        tx,
                        s.id,
                        None,
                        &addr,
                        Some(run.id),
                        run_state(&addr, run.id, run.epoch, "fenced", run.turn_key.as_deref()),
                    )?);
                    fenced_summary_run = Some(run.id);
                } else {
                    return Err(KernelError::Busy(format!(
                        "branch {} already has a running turn",
                        addr.branch
                    )));
                }
            }
            let user = (
                NodeKind::User,
                None,
                None,
                None,
                text.clone(),
                content_meta(
                    &content,
                    plan_implement.then(|| json!({ "plan_action": "implement" })),
                ),
            );
            let (start, ids, op_event) = self.open_turn_in_tx(
                tx,
                &s,
                &addr,
                &b,
                vec![user],
                std::slice::from_ref(&content),
                Some(&op.0),
                turn_key.as_deref(),
                self.capabilities,
                true,
                &mut envs,
            )?;
            let ack = Ack {
                seq: seq_of(&envs, op_event),
                run: Some(start.run_id),
                node: ids.first().copied(),
                branch: Some(addr.branch.clone()),
                status: Some("running".to_owned()),
                duplicate: false,
                result: None,
            };
            Ok((ack, envs, Some(start), fenced_summary_run))
        })?;
        self.emit(envs);
        if let Some(run_id) = fenced_summary_run
            && let Some(cancel) = lock(&self.inner.live).get(&run_id)
        {
            let _ = cancel.send(true);
        }
        if let Some(mut start) = start {
            start.max_model_calls = max_model_calls;
            start.caller_env = overlay.and_then(|overlay| overlay.caller_env.clone());
            self.start_driver(addr, start);
        }
        Ok(ack)
    }

    /// Opens a turn on `addr` at the head `b`. Open calls of an earlier run get skipped results
    /// and never run again, `inputs` follow them, and the running run and the head move land in
    /// the same transaction. `op` names the first input in the change log. Returns the run, the
    /// input nodes and the index of the op event in `envs`. A person's prompt and a member's wake
    /// both open turns here.
    #[allow(clippy::too_many_arguments)]
    fn open_turn_in_tx(
        &self,
        tx: &Transaction<'_>,
        s: &tree::SessionRow,
        addr: &SessionAddr,
        b: &tree::BranchRow,
        inputs: Vec<driver::ChainNode>,
        attachments: &[Vec<ContentPart>],
        op: Option<&str>,
        turn_key: Option<&str>,
        capabilities: HostCapabilities,
        select_model: bool,
        envs: &mut Vec<Envelope>,
    ) -> Result<(driver::RunStart, Vec<i64>, usize), KernelError> {
        self.admit_run()?;
        let workspace = PathBuf::from(&s.workspace_root);
        if s.source_workspace.as_deref() == Some(s.workspace_root.as_str()) && !workspace.is_dir() {
            return Err(KernelError::NotFound(format!(
                "source workspace {} is unavailable",
                workspace.display()
            )));
        }
        let workspace_key = normalized_workspace(&workspace)?;
        if rollback::workspace_has_intent(tx, &workspace_key)? {
            return Err(KernelError::Rejected {
                code: "rollback_active",
                message: "a file rollback is active in this workspace",
            });
        }
        let path = tree::path(tx, &addr.session, b.head)?;
        let selection = if select_model { self.model_selection(&path)? } else { None };
        if s.archived && op.is_some() {
            tx.execute(
                "UPDATE session SET archived = 0, meta_rev = meta_rev + 1 WHERE id = ?1",
                [s.id],
            )?;
            envs.push(sessions::session_patch(
                tx,
                s.id,
                addr,
                "archived",
                json!(false),
            )?);
        }
        let mut parent = b.head;
        let (settled_parent, _) =
            settle_dangling_calls_in_tx(tx, s.id, addr, parent, &path, envs)?;
        parent = settled_parent;
        let mut ids = Vec::with_capacity(inputs.len());
        for (kind, gen_id, call_node_id, call_id, body, meta) in inputs {
            let id = tree::insert_node(
                tx,
                s.id,
                NewNode {
                    parent,
                    gen_id,
                    kind,
                    call_node_id,
                    call_id: call_id.as_deref(),
                    body: &body,
                    meta,
                },
            )?;
            if let Some(content) = attachments.get(ids.len()) {
                bind_blobs(tx, id, content)?;
            }
            parent = Some(id);
            ids.push(id);
        }
        let tail = parent
            .filter(|_| !ids.is_empty())
            .ok_or_else(|| KernelError::Invalid("a turn needs an input".to_owned()))?;
        let epoch: i64 = tx.query_row(
            "SELECT COALESCE(MAX(epoch), 0) + 1 FROM run WHERE session_id = ?1 AND branch_id = ?2",
            params![s.id, addr.branch],
            |row| row.get(0),
        )?;
        let resolved_turn_key = match turn_key.map(str::trim).filter(|k| !k.is_empty()) {
            Some(key) => Some(key.to_owned()),
            None => Some(format!("run-{}", uuid::Uuid::now_v7())),
        };
        tx.execute(
            "INSERT INTO run (session_id, branch_id, owner, turn_key, epoch, tail_node_id, status, started_ms, updated_ms, lock_protocol)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'running', ?7, ?7, ?8)",
            params![s.id, addr.branch, self.inner.owner, resolved_turn_key.as_deref(), epoch, tail, db::now_ms(), db::WRITE_LOCK_PROTOCOL],
        )?;
        let run_id = tx.last_insert_rowid();
        if !tree::cas_head(tx, s.id, &addr.branch, b.head, tail)? {
            return Err(KernelError::Stale(
                "branch moved while a turn opened".to_owned(),
            ));
        }
        let op_event = envs.len();
        for (index, id) in ids.iter().enumerate() {
            let node = tree::node(tx, &addr.session, *id)?;
            let op = op.filter(|_| index == 0);
            envs.push(tree::log(
                tx,
                s.id,
                op,
                addr,
                Some(run_id),
                tree::node_event(addr, node),
            )?);
        }
        let moved_ev = tree::log(
            tx,
            s.id,
            None,
            addr,
            Some(run_id),
            branch_moved(addr, Some(tail), b.rev + 1),
        )?;
        let moved_seq = moved_ev.seq.unwrap_or(0);
        envs.push(moved_ev);
        let updated_siblings =
            tree::siblings_updates_for_head(tx, s.id, &addr.session, &addr.branch, Some(tail))?;
        if !updated_siblings.is_empty() {
            envs.push(tree::log(
                tx,
                s.id,
                None,
                addr,
                Some(run_id),
                ServerEvent::TreeUpdated {
                    session_uid: addr.session.clone(),
                    tree_rev: moved_seq + 1,
                    updated_siblings,
                    turn_summary: None,
                },
            )?);
        }
        envs.push(tree::log(
            tx,
            s.id,
            None,
            addr,
            Some(run_id),
            run_state(addr, run_id, epoch, "running", resolved_turn_key.as_deref()),
        )?);
        let start = driver::RunStart {
            run_id,
            epoch,
            session_id: s.id,
            turn_key: resolved_turn_key,
            workspace,
            selection,
            capabilities: team::run_policy(tx, s.id)?
                .map_or(capabilities, |preset| HostCapabilities::for_team(preset.access)),
            caller_env: None,
            inherited_guards: Vec::new(),
            max_model_calls: None,
        };
        Ok((start, ids, op_event))
    }

    /// Starts the driver of a run that `open_turn_in_tx` opened, once its transaction committed.
    fn start_driver(&self, addr: SessionAddr, start: driver::RunStart) {
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let mut live = lock(&self.inner.live);
        if self.inner.shutdown_token.is_cancelled() {
            return;
        }
        live.insert(start.run_id, cancel_tx);
        self.inner.run_work.spawn(driver::drive(self.clone(), addr, start, cancel_rx));
    }

    fn steer(
        &self,
        addr: &SessionAddr,
        op: &OpId,
        turn_key: &str,
        content: &[ContentPart],
    ) -> Result<Ack, KernelError> {
        self.reap_peers()?;
        if content.is_empty() {
            return Err(KernelError::Invalid("steer content is empty".to_owned()));
        }
        let payload =
            serde_json::to_string(content).map_err(|e| KernelError::Invalid(e.to_string()))?;
        let ack = self.write(|tx| {
            let s = tree::session(tx, &addr.session)?;
            team::admit_write(tx, s.id)?;
            check_blobs(tx, content)?;
            let existing: Option<(i64, i64, String, String)> = tx
                .query_row(
                    "SELECT seq, run_id, payload_json, status FROM steer_queue WHERE session_id = ?1 AND op_id = ?2",
                    params![s.id, op.0],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
                )
                .optional()?;
            if let Some((seq, run_id, stored, status)) = existing {
                if stored != payload {
                    return Err(KernelError::Conflict(format!("op {} was used with different content", op.0)));
                }
                return Ok(Ack {
                    seq: Some(seq.max(0) as u64),
                    run: Some(run_id),
                    status: Some(status),
                    branch: Some(addr.branch.clone()),
                    duplicate: true,
                    ..Ack::default()
                });
            }
            let run = active_run(tx, s.id, &addr.branch)?
                .ok_or_else(|| {
                    KernelError::Conflict(format!(
                        "no running turn {turn_key} on branch {}",
                        addr.branch
                    ))
                })?;
            if run.turn_key.as_deref() == Some(BRANCH_SUMMARY_TURN_KEY) {
                return Err(KernelError::Conflict(
                    "cannot steer a branch summary run".to_owned(),
                ));
            }
            if run.turn_key.as_deref() != Some(turn_key) {
                return Err(KernelError::Conflict(format!(
                    "no running turn {turn_key} on branch {}",
                    addr.branch
                )));
            }
            tx.execute(
                "INSERT INTO steer_queue (session_id, run_id, op_id, payload_json, status, created_ms)
                 VALUES (?1, ?2, ?3, ?4, 'queued', ?5)",
                params![s.id, run.id, op.0, payload, db::now_ms()],
            )?;
            Ok(Ack {
                seq: Some(tx.last_insert_rowid().max(0) as u64),
                run: Some(run.id),
                status: Some("queued".to_owned()),
                branch: Some(addr.branch.clone()),
                ..Ack::default()
            })
        })?;
        if let Some(run) = ack.run
            && let Some(wake) = lock(&self.inner.live).get(&run)
        {
            wake.send_modify(|_| {});
        }
        Ok(ack)
    }

    fn cancel(&self, addr: &SessionAddr) -> Result<Ack, KernelError> {
        let run: Option<(i64, String, String)> = self.with_db(|conn| {
            let s = tree::session(conn, &addr.session)?;
            team::admit_write(conn, s.id)?;
            Ok(conn.query_row(
                "SELECT id, owner, status FROM run WHERE session_id = ?1 AND branch_id = ?2
                 AND status != 'fenced' ORDER BY status IN ('running', 'parked') DESC, id DESC LIMIT 1",
                params![s.id, addr.branch],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            ).optional()?)
        })?;
        let interrupted = |run_id| Ok(Ack {
            run: Some(run_id),
            branch: Some(addr.branch.clone()),
            status: Some("interrupted".to_owned()),
            ..Ack::default()
        });
        let live = run.as_ref().filter(|(_, _, status)| matches!(status.as_str(), "running" | "parked"));
        let Some((run_id, owner, _)) = live else {
            if self.cancel_backend_branch(addr)? {
                return Ok(Ack { branch: Some(addr.branch.clone()), status: Some("cancelling".into()), ..Ack::default() });
            }
            if let Some((run_id, owner, status)) = run
                && owner != self.owner() && status == "interrupted"
            {
                return interrupted(run_id);
            }
            return Err(KernelError::NotFound(format!("no running turn on branch {}", addr.branch)));
        };
        let run_id = *run_id;
        if owner != self.owner() {
            if self.reap_dead_owner(owner)? || self.with_db(|conn| {
                Ok(conn.query_row("SELECT status = 'interrupted' FROM run WHERE id = ?1", [run_id], |row| row.get(0))?)
            })? {
                return interrupted(run_id);
            }
            return Err(KernelError::Conflict(
                "the running turn belongs to another process".to_owned(),
            ));
        }
        let mut ack = self.cancel_run(run_id)?;
        ack.branch = Some(addr.branch.clone());
        Ok(ack)
    }

    pub(crate) fn cancel_run(&self, run_id: i64) -> Result<Ack, KernelError> {
        let cancel = lock(&self.inner.live).get(&run_id).cloned().ok_or_else(|| {
            KernelError::NotFound(format!("run {run_id} is not driven by this process"))
        })?;
        self.write(|tx| {
            tx.execute("UPDATE backend_task SET cancel=1 WHERE run_id=?1", [run_id])?;
            Ok(())
        })?;
        let _ = cancel.send(true);
        Ok(Ack {
            run: Some(run_id),
            status: Some("cancelling".to_owned()),
            ..Ack::default()
        })
    }

    /// Cancels the run and waits for its driver to store the end.
    pub(crate) async fn cancel_run_and_wait(&self, run: i64) {
        if self.cancel_run(run).is_err() {
            return;
        }
        loop {
            let closed = self.inner.run_closed.notified();
            tokio::pin!(closed);
            closed.as_mut().enable();
            if !lock(&self.inner.live).contains_key(&run) {
                return;
            }
            closed.await;
        }
    }

    /// The model change a host applies through its own overlay. The overlay must still own the
    /// branch.
    pub(crate) fn set_model_selection(
        &self,
        overlay: &HostOverlay,
        choice: ModelChoice,
    ) -> Result<ModelSelection, KernelError> {
        self.select_model(overlay.addr(), Some(overlay), None, None, choice)
            .map(|(_, selection)| selection)
    }

    /// The model change a host applies to an idle branch before it attaches.
    pub(crate) fn select_branch_model(
        &self,
        addr: &SessionAddr,
        choice: ModelChoice,
    ) -> Result<ModelSelection, KernelError> {
        self.select_model(addr, None, None, None, choice)
            .map(|(_, selection)| selection)
    }

    /// Selects a model and an effort from the launch catalog for the next run of an idle branch,
    /// and records it as a `config` node. Hosts and the web command share this transaction, so
    /// every path checks the catalog, the member rules, a busy branch and the overlay in one
    /// place. `expected_head` is checked when the caller read the branch first. A request equal
    /// to the current selection adds no history.
    fn select_model(
        &self,
        addr: &SessionAddr,
        overlay: Option<&HostOverlay>,
        op: Option<&OpId>,
        expected_head: Option<Option<i64>>,
        choice: ModelChoice,
    ) -> Result<(Ack, ModelSelection), KernelError> {
        self.reap_peers()?;
        let request = op_fingerprint(
            "select_model",
            json!({
                "addr": addr, "expected_head": expected_head, "model": choice.model,
                "effort": choice.effort,
            }),
        );
        let (ack, selection, envs) = self.write(|tx| {
            if overlay.is_some_and(|overlay| !overlay.is_open()) {
                return Err(KernelError::Conflict(
                    "the host overlay has closed".to_owned(),
                ));
            }
            let s = tree::session(tx, &addr.session)?;
            let member_team = team::admit_member_context_write(tx, s.id, &addr.branch)?;
            let b = tree::branch(tx, s.id, addr)?;
            if let Some(op) = op
                && let Some(env) = tree::claim_op(tx, s.id, &op.0, &request)?
            {
                let path = tree::path(tx, &addr.session, b.head)?;
                let current = self.model_selection(&path)?.ok_or_else(|| {
                    KernelError::Invalid("no selectable model is available".to_owned())
                })?;
                return Ok((duplicate_ack(&env), current, Vec::new()));
            }
            // Team snapshots omit member branch heads, so null expected_head skips head CAS for team members.
            if let Some(expected) = expected_head
                && !(member_team.is_some() && expected.is_none())
                && expected != b.head
                && recovered_head(tx, s.id, addr, &b)? != Some(expected)
            {
                return Err(KernelError::Stale(format!(
                    "branch head is {:?}, not {expected:?}",
                    b.head
                )));
            }
            if active_run(tx, s.id, &addr.branch)?.is_some() {
                return Err(KernelError::Busy(
                    "the branch has a running turn".to_owned(),
                ));
            }
            let path = tree::path(tx, &addr.session, b.head)?;
            let catalog = self
                .model_catalog()
                .filter(|catalog| catalog.is_public())
                .ok_or_else(|| {
                    KernelError::Invalid("no selectable model is available".to_owned())
                })?;
            let current = match self.model_selection(&path) {
                Ok(current) => current,
                Err(KernelError::Rejected {
                    code: "model_config_unavailable" | "no_model_available",
                    ..
                }) if choice.model.is_some() => None,
                Err(err) => return Err(err),
            };
            let selection = match &current {
                Some(current) => {
                    let switches = choice
                        .model
                        .as_ref()
                        .is_some_and(|model| *model != current.model);
                    if choice.effort.is_some()
                        && !switches
                        && !catalog
                            .options()
                            .iter()
                            .any(|option| option.id == current.model && !option.efforts.is_empty())
                    {
                        return Err(KernelError::Invalid(
                            "reasoning effort is unavailable".to_owned(),
                        ));
                    }
                    ModelSelection {
                        effort: match choice.effort {
                            Some(effort) => effort,
                            None if switches => Effort::Auto,
                            None => current.effort,
                        },
                        model: choice.model.unwrap_or_else(|| current.model.clone()),
                    }
                }
                None => {
                    let Some(model) = choice.model else {
                        return Err(KernelError::Rejected {
                            code: "no_model_available",
                            message: "The model endpoint lists no models",
                        });
                    };
                    ModelSelection {
                        model,
                        effort: choice.effort.unwrap_or(Effort::Auto),
                    }
                }
            };
            if !catalog.accepts(&selection) {
                return Err(KernelError::Invalid(
                    "the model or reasoning effort is unavailable".to_owned(),
                ));
            }
            if current.as_ref() == Some(&selection) {
                let ack = Ack {
                    branch: Some(addr.branch.clone()),
                    ..Ack::default()
                };
                return Ok((ack, selection, Vec::new()));
            }
            let (ack, mut envs) = Self::append_config_unchecked(
                tx,
                s.id,
                addr,
                &b,
                op,
                "",
                json!({
                    "source": MODEL_SELECTION_SOURCE,
                    "model": selection.model,
                    "effort": selection.effort,
                }),
            )?;
            if let Some(team_id) = member_team {
                envs.push(team::mail::member_event(
                    tx,
                    team_id,
                    s.id,
                    addr,
                    "member_model",
                    json!({
                        "model": selection.model,
                        "effort": selection.effort,
                    }),
                    None,
                )?);
            }
            Ok((ack, selection, envs))
        })?;
        self.emit(envs);
        Ok((ack, selection))
    }

    pub(crate) fn set_host_config(
        &self,
        overlay: &HostOverlay,
        op: &OpId,
        key: &str,
        value: Value,
    ) -> Result<Option<ModelSelection>, KernelError> {
        self.set_config(overlay.addr(), op, key, value, Some(overlay))
            .map(|(_, selection)| selection)
    }

    fn set_config(
        &self,
        addr: &SessionAddr,
        op: &OpId,
        key: &str,
        value: Value,
        overlay: Option<&HostOverlay>,
    ) -> Result<(Ack, Option<ModelSelection>), KernelError> {
        self.reap_peers()?;
        let request = op_fingerprint(
            "set_config",
            json!({ "addr": addr, "key": key, "value": value }),
        );
        let limits = (key == CONTEXT_KEY)
            .then(|| {
                let limits: context::ContextLimits = serde_json::from_value(value.clone())
                    .map_err(|err| KernelError::Invalid(format!("context limits: {err}")))?;
                limits
                    .check()
                    .map_err(|err| KernelError::Invalid(err.to_owned()))?;
                Ok::<_, KernelError>(limits)
            })
            .transpose()?;
        let (ack, selection, envs) = self.write(|tx| {
            if overlay.is_some_and(|overlay| !overlay.is_open()) {
                return Err(KernelError::Conflict(
                    "the host overlay has closed".to_owned(),
                ));
            }
            let s = tree::session(tx, &addr.session)?;
            let member_team = if key == CONTEXT_KEY {
                team::admit_member_context_write(tx, s.id, &addr.branch)?
            } else {
                team::admit_write(tx, s.id)?;
                None
            };
            if let Some(env) = tree::claim_op(tx, s.id, &op.0, &request)? {
                return Ok((duplicate_ack(&env), None, Vec::new()));
            }
            if active_run(tx, s.id, &addr.branch)?.is_some() {
                // A running branch takes new context limits when its run ends.
                if let Some(limits) = limits {
                    let pending = pending_limits(tx, s.id, &addr.branch)?.unwrap_or_default();
                    let merged = pending.merged(limits);
                    set_pending_limits(tx, s.id, &addr.branch, Some(merged))?;
                    let mut envs = Vec::new();
                    if let Some(team_id) = member_team {
                        let b = tree::branch(tx, s.id, addr)?;
                        let path = tree::path(tx, &addr.session, b.head)?;
                        let (_, _, _, context_ratio) = self.member_context_summary(&path, None);
                        envs.push(team::mail::member_event(
                            tx,
                            team_id,
                            s.id,
                            addr,
                            "member_context",
                            json!({
                                "pending": true,
                                "context_ratio": context_ratio,
                                "context_pending_ratio": merged.ratio,
                            }),
                            None,
                        )?);
                    }
                    let ack = Ack {
                        branch: Some(addr.branch.clone()),
                        status: Some("pending".to_owned()),
                        ..Ack::default()
                    };
                    return Ok((ack, None, envs));
                }
                return Err(KernelError::Busy(format!(
                    "branch {} has a running turn",
                    addr.branch
                )));
            }
            let b = tree::branch(tx, s.id, addr)?;
            let path = tree::path(tx, &addr.session, b.head)?;
            let selection = if overlay.is_some() {
                self.model_selection(&path)?
            } else {
                None
            };
            // A context setting records the whole branch layer, so the latest one is enough to read.
            let meta = match limits {
                Some(limits) => json!({
                    "source": CONTEXT_KEY,
                    "limits": branch_limits(&path).merged(limits),
                }),
                None => json!({ "source": "command", "key": key, "value": value }),
            };
            let (ack, mut envs) = Self::append_config(tx, s.id, addr, &b, Some(op), key, meta)?;
            if let Some(team_id) = member_team {
                let updated = tree::path(tx, &addr.session, ack.node)?;
                let (_, _, _, context_ratio) = self.member_context_summary(&updated, None);
                envs.push(team::mail::member_event(
                    tx,
                    team_id,
                    s.id,
                    addr,
                    "member_context",
                    json!({
                        "pending": false,
                        "context_ratio": context_ratio,
                        "context_pending_ratio": Value::Null,
                    }),
                    None,
                )?);
            }
            Ok((ack, selection, envs))
        })?;
        self.emit(envs);
        Ok((ack, selection))
    }

    pub(super) fn append_config(
        tx: &Transaction<'_>,
        session_id: i64,
        addr: &SessionAddr,
        branch: &tree::BranchRow,
        op: Option<&OpId>,
        body: &str,
        meta: Value,
    ) -> Result<(Ack, Vec<Envelope>), KernelError> {
        // A configuration changes the policy of later runs, which a member keeps from its start,
        // except for branch context limits on an active member's main branch.
        if body == CONTEXT_KEY {
            team::admit_member_context_write(tx, session_id, &addr.branch)?;
        } else {
            team::admit_write(tx, session_id)?;
        }
        Self::append_config_unchecked(tx, session_id, addr, branch, op, body, meta)
    }

    pub(super) fn append_config_unchecked(
        tx: &Transaction<'_>,
        session_id: i64,
        addr: &SessionAddr,
        branch: &tree::BranchRow,
        op: Option<&OpId>,
        body: &str,
        meta: Value,
    ) -> Result<(Ack, Vec<Envelope>), KernelError> {
        let id = tree::insert_node(
            tx,
            session_id,
            NewNode {
                parent: branch.head,
                gen_id: None,
                kind: NodeKind::Config,
                call_node_id: None,
                call_id: None,
                body,
                meta: Some(meta),
            },
        )?;
        if !tree::cas_head(tx, session_id, &addr.branch, branch.head, id)? {
            return Err(KernelError::Stale("branch moved".to_owned()));
        }
        let node = tree::node(tx, &addr.session, id)?;
        let envs = vec![
            tree::log(
                tx,
                session_id,
                op.map(|op| op.0.as_str()),
                addr,
                None,
                tree::node_event(addr, node),
            )?,
            tree::log(
                tx,
                session_id,
                None,
                addr,
                None,
                branch_moved(addr, Some(id), branch.rev + 1),
            )?,
        ];
        let ack = Ack {
            seq: seq_of(&envs, 0),
            node: Some(id),
            branch: Some(addr.branch.clone()),
            ..Ack::default()
        };
        Ok((ack, envs))
    }

    /// Settles a pending approval of a run this process drives. `Allow` only marks the call
    /// `approved`. The driver writes `intent` itself right before it runs the tool, so a cancel
    /// or a moved branch in between never leaves an `intent` that did not run.
    fn resolve(
        &self,
        approval: &ApprovalId,
        decision: ApprovalDecision,
    ) -> Result<Ack, KernelError> {
        self.reap_peers()?;
        let state = match decision {
            ApprovalDecision::Allow | ApprovalDecision::AllowSession => "approved",
            ApprovalDecision::Deny => "denied",
        };
        let (run, grant) = self.write(|tx| {
            // The call names its session, so a request cannot pick another one.
            let session: Option<i64> = tx
                .query_row(
                    "SELECT session_id FROM node WHERE id = ?1",
                    [approval.call_node_id],
                    |row| row.get(0),
                )
                .optional()?;
            if let Some(session) = session {
                team::admit_write(tx, session)?;
            }
            let sql = format!(
                "SELECT e.run_id, r.owner FROM exec e JOIN run r ON r.id = e.run_id
                 WHERE e.call_node_id = ?1 AND e.state = 'awaiting' AND e.approval_fp = ?2 AND r.{ACTIVE}
                 AND NOT {QUESTION}"
            );
            let pending: Option<(i64, String)> = tx
                .query_row(&sql, params![approval.call_node_id, approval.fingerprint], |row| {
                    Ok((row.get(0)?, row.get(1)?))
                })
                .optional()?;
            let Some((run, owner)) = pending else {
                return Err(KernelError::Stale(
                    "the approval is no longer pending or its call changed".to_owned(),
                ));
            };
            if owner != self.inner.owner {
                return Err(KernelError::Conflict(
                    "the approval belongs to a turn driven by another process".to_owned(),
                ));
            }
            if decision == ApprovalDecision::AllowSession
                && let Some(session) = session
                && self.plan_mode(tx, session)?
            {
                return Err(KernelError::Invalid(
                    "plan mode remembers no approvals. Allow the call once instead".to_owned(),
                ));
            }
            let grant = (decision == ApprovalDecision::AllowSession)
                .then(|| self.session_grant(tx, approval.call_node_id))
                .transpose()?;
            tx.execute(
                "UPDATE exec SET state = ?1 WHERE call_node_id = ?2 AND state = 'awaiting'",
                params![state, approval.call_node_id],
            )?;
            Ok((run, grant))
        })?;
        if decision == ApprovalDecision::Allow {
            lock(&self.inner.human_approved).insert(approval.call_node_id);
        }
        if let Some((session, binding, grant)) = grant {
            self.remember_approval(session, binding, grant);
        }
        if let Some(waiter) = lock(&self.inner.approvals).remove(&approval.call_node_id) {
            // The waiting tool task may have been cancelled. The durable state already says what happened.
            let _ = waiter.send(decision);
        }
        Ok(Ack {
            run: Some(run),
            node: Some(approval.call_node_id),
            status: Some(state.to_owned()),
            ..Ack::default()
        })
    }

    /// Whether session `session` decides its calls in plan mode now.
    pub(crate) fn plan_mode(&self, conn: &Connection, session: i64) -> Result<bool, KernelError> {
        let stored: Option<String> = conn.query_row(
            "SELECT permission_mode FROM session WHERE id = ?1",
            [session],
            |row| row.get(0),
        )?;
        let mode = stored
            .as_deref()
            .and_then(PermissionMode::parse)
            .or(self.inner.permission_mode);
        Ok(mode == Some(PermissionMode::Plan))
    }

    /// Answers the `ask_user` call `call_node` of a run this process drives. The call commits the
    /// answers as its result, so a retry of the same op returns the first receipt and an answer
    /// to a call that no longer waits is stale.
    fn answer_user(
        &self,
        addr: &SessionAddr,
        op: &OpId,
        call_node: i64,
        fingerprint: &str,
        answer: &vf_harness_proto::plan::AskUserAnswer,
        skipped: bool,
    ) -> Result<Ack, KernelError> {
        self.reap_peers()?;
        let request = op_fingerprint(
            "answer_user",
            json!({
                "addr": addr,
                "call_node_id": call_node,
                "fingerprint": fingerprint,
                "answer": answer,
                "skipped": skipped,
            }),
        );
        let (ack, envs, receipt) = self.write(|tx| {
            let s = tree::session(tx, &addr.session)?;
            team::admit_write(tx, s.id)?;
            if let Some(env) = tree::claim_op(tx, s.id, &op.0, &request)? {
                return Ok((duplicate_ack(&env), Vec::new(), None));
            }
            let sql = format!(
                "SELECT e.run_id, r.owner, e.final_args_json FROM exec e
                 JOIN run r ON r.id = e.run_id
                 WHERE e.call_node_id = ?1 AND e.state = 'awaiting' AND e.approval_fp = ?2
                 AND r.session_id = ?3 AND r.branch_id = ?4 AND r.{ACTIVE} AND {QUESTION}"
            );
            let pending: Option<(i64, String, Option<String>)> = tx
                .query_row(&sql, params![call_node, fingerprint, s.id, addr.branch], |row| {
                    Ok((row.get(0)?, row.get(1)?, row.get(2)?))
                })
                .optional()?;
            let Some((run, owner, args)) = pending else {
                return Err(KernelError::Stale(
                    "the question is no longer pending or its call changed".to_owned(),
                ));
            };
            if owner != self.inner.owner {
                return Err(KernelError::Conflict(
                    "the question belongs to a turn driven by another process".to_owned(),
                ));
            }
            if !skipped {
                let args: Value = args
                    .as_deref()
                    .and_then(|args| serde_json::from_str(args).ok())
                    .unwrap_or_default();
                let question = crate::builtin::plan_tools::parse_question(&args)
                    .map_err(KernelError::Invalid)?;
                crate::builtin::plan_tools::check_answer(&question, answer)
                    .map_err(KernelError::Invalid)?;
            }
            tx.execute(
                "UPDATE exec SET state = 'approved' WHERE call_node_id = ?1 AND state = 'awaiting'",
                [call_node],
            )?;
            let env = tree::log(
                tx,
                s.id,
                Some(&op.0),
                addr,
                Some(run),
                ServerEvent::ToolCallUpdated {
                    session_uid: addr.session.clone(),
                    branch_id: addr.branch.clone(),
                    run_id: run,
                    call_node_id: call_node,
                    tool: crate::builtin::plan_tools::ASK_USER.to_owned(),
                    status: ExecStatus::Approved,
                },
            )?;
            let ack = Ack {
                seq: env.seq,
                run: Some(run),
                node: Some(call_node),
                branch: Some(addr.branch.clone()),
                status: Some(if skipped { "skipped" } else { "answered" }.to_owned()),
                duplicate: false,
                result: None,
            };
            Ok((ack, vec![env], Some(crate::builtin::plan_tools::answer_receipt(answer, skipped))))
        })?;
        self.emit(envs);
        if let Some(receipt) = receipt
            && let Some(waiter) = lock(&self.inner.questions).remove(&call_node)
        {
            // The waiting call may have been cancelled. The durable state already says so.
            let _ = waiter.send(receipt);
        }
        Ok(ack)
    }

    fn fork(&self, addr: &SessionAddr, op: &OpId, at: i64, name: &str) -> Result<Ack, KernelError> {
        if name.trim().is_empty() {
            return Err(KernelError::Invalid("branch name is empty".to_owned()));
        }
        let request = op_fingerprint("fork", json!({ "addr": addr, "at": at, "name": name }));
        let (ack, envs) = self.write(|tx| {
            let s = tree::session(tx, &addr.session)?;
            team::admit_write(tx, s.id)?;
            if let Some(env) = tree::claim_op(tx, s.id, &op.0, &request)? {
                return Ok((duplicate_ack(&env), Vec::new()));
            }
            tree::node(tx, &addr.session, at)?;
            let new_addr = SessionAddr { session: addr.session.clone(), branch: new_branch_id() };
            tx.execute(
                "INSERT INTO branch (session_id, id, name, head_node_id, rev, updated_ms) VALUES (?1, ?2, ?3, ?4, 0, ?5)",
                params![s.id, new_addr.branch, name, at, db::now_ms()],
            )?;
            let env = tree::log(tx, s.id, Some(op.0.as_str()), &new_addr, None, branch_moved(&new_addr, Some(at), 0))?;
            let tree_rev = env.seq.unwrap_or(0) + 1;
            let updated_siblings =
                tree::siblings_updates_for_head(tx, s.id, &addr.session, &new_addr.branch, Some(at))?;
            let tree_ev = tree::log(
                tx,
                s.id,
                None,
                &new_addr,
                None,
                ServerEvent::TreeUpdated {
                    session_uid: addr.session.clone(),
                    tree_rev,
                    updated_siblings,
                    turn_summary: None,
                },
            )?;
            let ack = Ack { seq: env.seq, node: Some(at), branch: Some(new_addr.branch.clone()), ..Ack::default() };
            Ok((ack, vec![env, tree_ev]))
        })?;
        self.emit(envs);
        Ok(ack)
    }

    fn move_head(
        &self,
        addr: &SessionAddr,
        op: &OpId,
        to: i64,
        expected_rev: u64,
    ) -> Result<Ack, KernelError> {
        self.reap_peers()?;
        let request = op_fingerprint(
            "move_head",
            json!({ "addr": addr, "to": to, "expected_rev": expected_rev }),
        );
        let (ack, envs, stopped, fenced) = self.write(|tx| {
            let s = tree::session(tx, &addr.session)?;
            team::admit_write(tx, s.id)?;
            if let Some(env) = tree::claim_op(tx, s.id, &op.0, &request)? {
                return Ok((duplicate_ack(&env), Vec::new(), None, None));
            }
            tree::node(tx, &addr.session, to)?;
            let branch = tree::branch(tx, s.id, addr)?;
            if !branch_revision_matches(tx, s.id, addr, &branch, expected_rev)? {
                return Err(KernelError::Stale(format!("branch {} is not at rev {expected_rev}", addr.branch)));
            }
            tx.execute(
                "UPDATE branch SET head_node_id = ?1, rev = rev + 1, updated_ms = ?2 WHERE session_id = ?3 AND id = ?4 AND rev = ?5",
                params![to, db::now_ms(), s.id, addr.branch, branch.rev as i64],
            )?;
            let updated_siblings =
                tree::siblings_updates_for_head(tx, s.id, &addr.session, &addr.branch, Some(to))?;
            let tree_rev = tree::last_seq(tx, s.id, &addr.branch)? + 1;
            let tree_ev = tree::log(
                tx,
                s.id,
                None,
                addr,
                None,
                ServerEvent::TreeUpdated {
                    session_uid: addr.session.clone(),
                    tree_rev,
                    updated_siblings,
                    turn_summary: None,
                },
            )?;
            let moved_ev = tree::log(
                tx,
                s.id,
                Some(op.0.as_str()),
                addr,
                None,
                branch_moved(addr, Some(to), branch.rev + 1),
            )?;
            let moved_seq = moved_ev.seq;
            let mut envs = vec![tree_ev, moved_ev];
            // A run that owned the old head gives up the branch so a new prompt can start at once.
            let mut stopped = None;
            let mut fenced = None;
            if let Some(run) = active_run(tx, s.id, &addr.branch)?
                && run.tail != Some(to)
            {
                if run.status == "parked" {
                    let (events, draining) = driver::subtask::interrupt(self, tx, addr, run.id)?;
                    envs.extend(events);
                    if draining {
                        fenced = Some(run.id);
                    } else {
                        stopped = Some(run.id);
                    }
                } else {
                    fenced = Some(run.id);
                    tx.execute("UPDATE run SET status = 'fenced', updated_ms = ?1 WHERE id = ?2", params![db::now_ms(), run.id])?;
                    envs.push(tree::log(tx, s.id, None, addr, Some(run.id), run_state(addr, run.id, run.epoch, "fenced", run.turn_key.as_deref()))?);
                }
            }
            let ack = Ack { seq: moved_seq, node: Some(to), branch: Some(addr.branch.clone()), ..Ack::default() };
            Ok((ack, envs, stopped, fenced))
        })?;
        if let Some(run_id) = fenced {
            lock(&self.inner.sandbox_offers).retain(|_, offer| offer.run.run_id != run_id);
        }
        self.emit(envs);
        if let Some(run_id) = stopped
            && let Some(cancel) = lock(&self.inner.live).get(&run_id)
        {
            // The parked driver wakes up, finds its run closed and exits without another write.
            let _ = cancel.send(true);
        }
        Ok(ack)
    }

    /// Sets or clears a bookmark label on a node of a solo session.
    pub fn label_node(
        &self,
        session_uid: &str,
        node_id: i64,
        label: Option<&str>,
    ) -> Result<LabelNodeResponse, KernelError> {
        let ack = self.label_node_cmd(session_uid, None, node_id, label)?;
        let label = ack.result.and_then(|result| result["label"].as_str().map(str::to_owned));
        Ok(LabelNodeResponse { node_id, label })
    }

    fn label_node_cmd(
        &self,
        session_uid: &str,
        op: Option<&OpId>,
        node_id: i64,
        label: Option<&str>,
    ) -> Result<Ack, KernelError> {
        let (ack, envs) = self.write(|tx| {
            let s = tree::session(tx, session_uid)?;
            team::admit_write(tx, s.id)?;
            if let Some(op) = op {
                let request = op_fingerprint(
                    "label_node",
                    json!({ "session_uid": session_uid, "node_id": node_id, "label": label }),
                );
                if let Some(env) = tree::claim_op(tx, s.id, &op.0, &request)? {
                    return Ok((duplicate_ack(&env), Vec::new()));
                }
            }
            tree::node(tx, session_uid, node_id)?;
            let active_branch: String = tx.query_row(
                "SELECT active_branch FROM session WHERE id = ?1",
                [s.id],
                |row| row.get(0),
            )?;
            let addr = SessionAddr {
                session: session_uid.to_owned(),
                branch: active_branch.clone(),
            };
            let stored = tree::set_node_label(tx, s.id, node_id, label)?;
            let env = tree::log(
                tx,
                s.id,
                op.map(|op| op.0.as_str()),
                &addr,
                None,
                ServerEvent::DocPatch {
                    session_uid: session_uid.to_owned(),
                    scope: "node_label".to_owned(),
                    plugin_id: "core".to_owned(),
                    branch_id: Some(active_branch.clone()),
                    key: Some(node_id.to_string()),
                    value: json!({ "node_id": node_id, "label": stored }),
                },
            )?;
            let ack = Ack {
                seq: env.seq,
                node: Some(node_id),
                branch: Some(active_branch),
                result: Some(json!({ "node_id": node_id, "label": stored })),
                ..Ack::default()
            };
            let tree_ev = tree::log(
                tx,
                s.id,
                None,
                &addr,
                None,
                ServerEvent::TreeUpdated {
                    session_uid: session_uid.to_owned(),
                    tree_rev: 0,
                    updated_siblings: Vec::new(),
                    turn_summary: None,
                },
            )?;
            Ok((ack, vec![env, tree_ev]))
        })?;
        self.emit(envs);
        Ok(ack)
    }

    /// Reads the full causal tree skeleton of a solo session. Rejects team sessions with
    /// `member_session`.
    pub fn session_tree(
        &self,
        session_uid: &str,
        branch: Option<&str>,
        limit: usize,
    ) -> Result<SessionTreeView, KernelError> {
        self.reap_peers()?;
        self.with_db(|conn| {
            let tx = conn.transaction()?;
            let s = tree::session(&tx, session_uid)?;
            team::admit_write(&tx, s.id)?;
            let active_branch = match branch {
                Some(b) => {
                    tree::branch(
                        &tx,
                        s.id,
                        &SessionAddr {
                            session: session_uid.to_owned(),
                            branch: b.to_owned(),
                        },
                    )?;
                    b.to_owned()
                }
                None => tx.query_row(
                    "SELECT active_branch FROM session WHERE id = ?1",
                    [s.id],
                    |row| row.get::<_, String>(0),
                )?,
            };
            tree::session_tree(&tx, s.id, session_uid, &active_branch, limit)
        })
    }

    /// Read-only preview for navigating a solo session tree to `target_node_id` (even off-path).
    /// Rejects team sessions with `member_session`.
    pub fn tree_preview(
        &self,
        session_uid: &str,
        branch: Option<&str>,
        target_node_id: i64,
        placement: TreeNavigatePlacement,
    ) -> Result<TreeNavigatePreview, KernelError> {
        self.reap_peers()?;
        self.with_db(|conn| {
            let tx = conn.transaction()?;
            let s = tree::session(&tx, session_uid)?;
            team::admit_write(&tx, s.id)?;
            let active_branch = match branch {
                Some(b) => {
                    tree::branch(
                        &tx,
                        s.id,
                        &SessionAddr {
                            session: session_uid.to_owned(),
                            branch: b.to_owned(),
                        },
                    )?;
                    b.to_owned()
                }
                None => tx.query_row(
                    "SELECT active_branch FROM session WHERE id = ?1",
                    [s.id],
                    |row| row.get::<_, String>(0),
                )?,
            };
            let root = normalized_workspace(Path::new(&s.workspace_root))?;
            let (running_jobs, other_jobs) = self.running_jobs_in_workspace(&tx, s.id, &root)?;
            tree::tree_preview(
                &tx,
                s.id,
                session_uid,
                &root,
                &active_branch,
                target_node_id,
                placement,
                running_jobs.saturating_add(other_jobs),
            )
        })
    }

    /// Navigates a solo session tree to `target_node_id` by rewinding in place or forking a new
    /// branch. Restores files modified in `(LCA .. current_head]` when `restore_files` is true
    /// (never replaying the target line). When `summarize_abandoned` is true and the abandoned
    /// segment is non-empty, starts a fenced lightweight `branch_summary` run at the destination
    /// head that appends `NodeKind::Summary` asynchronously if the head remains unchanged.
    pub async fn navigate_tree(
        &self,
        session_uid: &str,
        branch: Option<&str>,
        req: TreeNavigateRequest,
    ) -> Result<TreeNavigateResponse, KernelError> {
        self.reap_peers()?;
        if req.summarize_abandoned {
            self.ensure_dynamic_models().await;
        }
        struct SummaryLaunch {
            session_id: i64,
            dest_addr: SessionAddr,
            abandoned_addr: SessionAddr,
            run_id: i64,
            epoch: i64,
            expected_head: Option<i64>,
            abandoned_head: Option<i64>,
            lca_node_id: Option<i64>,
            abandoned_turns: u64,
            first_abandoned_prompt: Option<String>,
            selection: Option<ModelSelection>,
            focus: Option<String>,
        }

        // Phase 1: if restoring files, prepare safe rollback write plans outside the SQLite write
        // lock using `rollback::tracked_range` + `fs_write::workspace_image`.
        let prepared_rollback = if req.restore_files {
            let prep = self.with_db(|conn| {
                let tx = conn.transaction()?;
                let s = tree::session(&tx, session_uid)?;
                team::admit_write(&tx, s.id)?;
                let current_branch = match branch {
                    Some(b) => b.to_owned(),
                    None => tx.query_row(
                        "SELECT active_branch FROM session WHERE id = ?1",
                        [s.id],
                        |row| row.get::<_, String>(0),
                    )?,
                };
                let current_addr = SessionAddr {
                    session: session_uid.to_owned(),
                    branch: current_branch.clone(),
                };
                let current = tree::branch(&tx, s.id, &current_addr)?;
                if let Some(expected_rev) = req.expected_rev
                    && !branch_revision_matches(&tx, s.id, &current_addr, &current, expected_rev)?
                {
                    return Err(KernelError::Stale(format!(
                        "branch {current_branch} is at rev {}, not {expected_rev}",
                        current.rev
                    )));
                }
                let target_node = tree::node(&tx, session_uid, req.target_node_id)?;
                let effective_head = match req.placement {
                    TreeNavigatePlacement::Before => target_node.parent_id,
                    TreeNavigatePlacement::After => Some(target_node.id),
                };
                let target_ancestors: std::collections::HashSet<i64> = match effective_head {
                    Some(h) => tree::path_kinds(&tx, h)?
                        .into_iter()
                        .map(|(id, _)| id)
                        .collect(),
                    None => std::collections::HashSet::new(),
                };
                let current_path = tree::path(&tx, session_uid, current.head)?;
                let lca_idx = current_path
                    .iter()
                    .rposition(|n| target_ancestors.contains(&n.id));
                let start = lca_idx.map_or(0, |idx| idx + 1);
                let abandoned_slice = &current_path[start..];
                let workspace = normalized_workspace(Path::new(&s.workspace_root))?;
                let (originals, _) = rollback::tracked_range(&tx, &workspace, abandoned_slice)?;
                let range = FileRollbackRange {
                    anchor_node_id: lca_idx.map(|idx| current_path[idx].id),
                    tip_node_id: current.head.unwrap_or(req.target_node_id),
                    steps: abandoned_slice.len() as u64,
                    first_step: start as u64 + 1,
                };
                Ok((current.head, workspace, range, originals))
            })?;
            let (expected_current_head, workspace, range, originals) = prep;
            if originals.is_empty() {
                None
            } else {
                Some((
                    expected_current_head,
                    self.prepare_navigate_rollback(&workspace, range, originals)?,
                ))
            }
        } else {
            None
        };

        let (
            result_branch_id,
            result_head_node_id,
            rollback_node_id,
            abandoned_turns,
            prefill_prompt,
            prefill_blobs,
            summary_launch,
            envs,
        ) = self.write(|tx| {
            let s = tree::session(tx, session_uid)?;
            team::admit_write(tx, s.id)?;
            let current_branch = match branch {
                Some(b) => b.to_owned(),
                None => tx.query_row(
                    "SELECT active_branch FROM session WHERE id = ?1",
                    [s.id],
                    |row| row.get::<_, String>(0),
                )?,
            };
            let current_addr = SessionAddr {
                session: session_uid.to_owned(),
                branch: current_branch.clone(),
            };
            let current = tree::branch(tx, s.id, &current_addr)?;
            if let Some(expected_rev) = req.expected_rev
                && !branch_revision_matches(tx, s.id, &current_addr, &current, expected_rev)?
            {
                return Err(KernelError::Stale(format!(
                    "branch {current_branch} is at rev {}, not {expected_rev}",
                    current.rev
                )));
            }
            if let Some((expected_head, _)) = &prepared_rollback
                && current.head != *expected_head
            {
                return Err(KernelError::Stale(
                    "branch moved while preparing file restore".to_owned(),
                ));
            }
            let has_live: bool = tx.query_row(
                &format!(
                    "SELECT EXISTS (SELECT 1 FROM run WHERE session_id = ?1 AND branch_id = ?2 AND {LIVE})"
                ),
                params![s.id, current_branch],
                |row| row.get(0),
            )?;
            if has_live {
                return Err(KernelError::Rejected {
                    code: "run_active",
                    message: "a run is active on this branch",
                });
            }
            let target_node = tree::node(tx, session_uid, req.target_node_id)?;
            let effective_head = match req.placement {
                TreeNavigatePlacement::Before => target_node.parent_id,
                TreeNavigatePlacement::After => Some(target_node.id),
            };
            let target_ancestors: std::collections::HashSet<i64> = match effective_head {
                Some(h) => tree::path_kinds(tx, h)?
                    .into_iter()
                    .map(|(id, _)| id)
                    .collect(),
                None => std::collections::HashSet::new(),
            };
            let current_path = tree::path(tx, session_uid, current.head)?;
            let on_active_path = current_path.iter().any(|n| n.id == req.target_node_id);
            let lca_idx = current_path
                .iter()
                .rposition(|n| target_ancestors.contains(&n.id));
            let lca_node_id = lca_idx.map(|idx| current_path[idx].id);
            let abandoned_nodes = match lca_idx {
                Some(idx) => current_path[idx + 1..].to_vec(),
                None => current_path.clone(),
            };
            let abandoned_turns = abandoned_nodes
                .iter()
                .filter(|n| tree::is_turn_start(n.kind, n.meta.as_ref()))
                .count() as u64;
            let first_abandoned_prompt = abandoned_nodes
                .iter()
                .find(|n| tree::is_turn_start(n.kind, n.meta.as_ref()))
                .map(|n| {
                    if tree::is_solo_session_send(n.kind, n.meta.as_ref()) {
                        tree::session_send_preview(n.meta.as_ref())
                    } else {
                        n.body
                            .split_whitespace()
                            .collect::<Vec<_>>()
                            .join(" ")
                            .chars()
                            .take(120)
                            .collect::<String>()
                    }
                })
                .filter(|s| !s.is_empty());
            let (prefill_prompt, prefill_blobs) = if target_node.kind == NodeKind::User
                && tree::is_turn_start(target_node.kind, target_node.meta.as_ref())
                && (req.placement == TreeNavigatePlacement::Before || !on_active_path)
            {
                (Some(target_node.body.clone()), target_node.blobs.clone())
            } else {
                (None, Vec::new())
            };
            let selection = self.model_selection(&current_path).ok().flatten();

            let mut envs = Vec::new();
            let rollback_node_id = match &prepared_rollback {
                Some((_, prepared)) if !prepared.is_empty() => Some(
                    self.commit_navigate_rollback_in_tx(tx, s.id, effective_head, prepared)?,
                ),
                _ => None,
            };
            let final_head = rollback_node_id.or(effective_head);

            let (dest_branch, dest_rev) = match req.mode {
                TreeNavigateMode::RewindInPlace => {
                    let next_rev = current.rev + 1;
                    tx.execute(
                        "UPDATE branch SET head_node_id = ?1, rev = ?2, updated_ms = ?3
                         WHERE session_id = ?4 AND id = ?5",
                        params![final_head, next_rev as i64, db::now_ms(), s.id, current_branch],
                    )?;
                    (current_branch.clone(), next_rev)
                }
                TreeNavigateMode::ForkBranch => {
                    let branch_id = new_branch_id();
                    let name = req
                        .branch_name
                        .as_deref()
                        .map(str::trim)
                        .filter(|n| !n.is_empty())
                        .map(ToOwned::to_owned)
                        .unwrap_or_else(|| branch_id.clone());
                    tx.execute(
                        "INSERT INTO branch (session_id, id, name, head_node_id, rev, updated_ms)
                         VALUES (?1, ?2, ?3, ?4, 0, ?5)",
                        params![s.id, branch_id, name, final_head, db::now_ms()],
                    )?;
                    tx.execute(
                        "UPDATE session SET active_branch = ?1 WHERE id = ?2",
                        params![branch_id, s.id],
                    )?;
                    (branch_id, 0)
                }
            };
            let dest_addr = SessionAddr {
                session: session_uid.to_owned(),
                branch: dest_branch.clone(),
            };
            if let Some(rb_id) = rollback_node_id {
                let rb_node = tree::node(tx, session_uid, rb_id)?;
                envs.push(tree::log(
                    tx,
                    s.id,
                    None,
                    &dest_addr,
                    None,
                    tree::node_event(&dest_addr, rb_node),
                )?);
            }
            let moved_ev = tree::log(
                tx,
                s.id,
                None,
                &dest_addr,
                None,
                branch_moved(&dest_addr, final_head, dest_rev),
            )?;
            let tree_rev = moved_ev.seq.unwrap_or(0) + 1;
            envs.push(moved_ev);
            let updated_siblings =
                tree::siblings_updates_for_head(tx, s.id, session_uid, &dest_branch, final_head)?;
            envs.push(tree::log(
                tx,
                s.id,
                None,
                &dest_addr,
                None,
                ServerEvent::TreeUpdated {
                    session_uid: session_uid.to_owned(),
                    tree_rev,
                    updated_siblings,
                    turn_summary: None,
                },
            )?);

            let summary_launch = if req.summarize_abandoned && !abandoned_nodes.is_empty() {
                self.admit_run()?;
                let epoch = tx.query_row(
                    "SELECT COALESCE(MAX(epoch), 0) + 1 FROM run WHERE session_id = ?1 AND branch_id = ?2",
                    params![s.id, dest_branch],
                    |row| row.get::<_, i64>(0),
                )?;
                let now = db::now_ms();
                tx.execute(
                    "INSERT INTO run (session_id, branch_id, owner, turn_key, epoch, tail_node_id, status, started_ms, updated_ms, lock_protocol)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'running', ?7, ?7, ?8)",
                    params![
                        s.id,
                        dest_branch,
                        self.owner(),
                        BRANCH_SUMMARY_TURN_KEY,
                        epoch,
                        final_head,
                        now,
                        db::WRITE_LOCK_PROTOCOL
                    ],
                )?;
                let run_id = tx.last_insert_rowid();
                envs.push(tree::log(
                    tx,
                    s.id,
                    None,
                    &dest_addr,
                    Some(run_id),
                    run_state(&dest_addr, run_id, epoch, "running", Some(BRANCH_SUMMARY_TURN_KEY)),
                )?);
                Some(SummaryLaunch {
                    session_id: s.id,
                    dest_addr: dest_addr.clone(),
                    abandoned_addr: current_addr.clone(),
                    run_id,
                    epoch,
                    expected_head: final_head,
                    abandoned_head: current.head,
                    lca_node_id,
                    abandoned_turns,
                    first_abandoned_prompt,
                    selection,
                    focus: req.summary_focus.clone(),
                })
            } else {
                None
            };

            Ok((
                dest_branch,
                final_head,
                rollback_node_id,
                abandoned_turns,
                prefill_prompt,
                prefill_blobs,
                summary_launch,
                envs,
            ))
        })?;
        self.emit(envs);

        // Phase 3: settle disk I/O outside the SQLite write lock via `rollback.rs` safe pipeline.
        if let (Some(rb_id), Some((_, prepared))) = (rollback_node_id, prepared_rollback) {
            let dest_addr = SessionAddr {
                session: session_uid.to_owned(),
                branch: result_branch_id.clone(),
            };
            self.settle_navigate_rollback(&dest_addr, rb_id, prepared)
                .await?;
        }

        let summary_run_id = summary_launch.as_ref().map(|l| l.run_id);
        if let Some(launch) = summary_launch {
            let (cancel_tx, cancel_rx) = watch::channel(false);
            let mut live = lock(&self.inner.live);
            self.admit_run()?;
            live.insert(launch.run_id, cancel_tx);
            let kernel = self.clone();
            self.inner.run_work.spawn(async move {
                kernel
                    .run_fenced_branch_summary(
                        launch.session_id,
                        launch.dest_addr,
                        launch.abandoned_addr,
                        launch.run_id,
                        launch.epoch,
                        launch.expected_head,
                        launch.abandoned_head,
                        launch.lca_node_id,
                        launch.abandoned_turns,
                        launch.first_abandoned_prompt,
                        launch.selection,
                        launch.focus,
                        cancel_rx,
                    )
                    .await;
            });
        }

        let snapshot = self.snapshot(&SessionAddr {
            session: session_uid.to_owned(),
            branch: result_branch_id.clone(),
        })?;
        Ok(TreeNavigateResponse {
            nav: NavigateTreeResponse {
                branch_id: result_branch_id,
                head_node_id: result_head_node_id,
                rollback_node_id,
                summary_run_id,
                summary_node_id: None,
                abandoned_turns,
                prefill_prompt,
                prefill_blobs,
            },
            snapshot,
        })
    }

    pub(super) fn side_progress_sink<'a>(
        &'a self,
        addr: &'a SessionAddr,
        run_id: i64,
        epoch: i64,
    ) -> impl Fn(model::Delta) + Send + Sync + 'a {
        let send = move |progress: model::Progress| {
            let ev = driver::progress_event(addr, run_id, epoch, progress);
            self.inner.bus.sessions.send(addr.session.as_str(), || BusEvent::Envelope {
                envelope: Envelope { addr: addr.clone(), run: Some(run_id), seq: None, ev },
                step_base_seq: None,
            });
        };
        send(model::Progress::stage(RunProgressStage::Prefilling));
        let decoding = AtomicBool::new(false);
        move |delta| match delta {
            model::Delta::Progress(progress) => {
                if progress.stage == RunProgressStage::Decoding {
                    decoding.store(true, Ordering::Relaxed);
                }
                send(progress);
            }
            model::Delta::Text(_) | model::Delta::Reasoning(_) | model::Delta::ToolCall(_) => {
                if !decoding.swap(true, Ordering::Relaxed) {
                    send(model::Progress::stage(RunProgressStage::Decoding));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_fenced_branch_summary(
        &self,
        session_id: i64,
        addr: SessionAddr,
        abandoned_addr: SessionAddr,
        run_id: i64,
        epoch: i64,
        expected_head: Option<i64>,
        abandoned_head: Option<i64>,
        lca_node_id: Option<i64>,
        abandoned_turns: u64,
        first_abandoned_prompt: Option<String>,
        selection: Option<ModelSelection>,
        focus: Option<String>,
        mut cancel: watch::Receiver<bool>,
    ) {
        let family = self.inner.model.family().to_owned();
        let identity = self.inner.model.identity(selection.as_ref());
        let memory_enabled = self.inner.registry.has_core_tool(memory::MEMORY_READ);
        let built = self.with_db(|conn| {
            let snap = self.prompt_snapshot_in(conn, &abandoned_addr, session_id, &[])?;
            let messages = self.project_path(conn, &abandoned_addr, session_id, abandoned_head, (&family, identity), &snap.sections, memory_enabled)?;
            let bound = self.handoff_bounds_results(conn, &abandoned_addr, abandoned_head, selection.as_ref())?;
            Ok((snap.rev, snap.tools, messages, bound))
        });
        let outcome = tokio::select! {
            biased;
            _ = async {
                loop {
                    if *cancel.borrow() {
                        break;
                    }
                    if cancel.changed().await.is_err() {
                        break;
                    }
                }
            } => None,
            res = async {
                let (rev, tools, messages, bound) = built?;
                let req = handoff::build_abandoned_branch_summary(
                    model::ModelRequest {
                        selection: selection.clone(),
                        messages,
                        tools,
                        cache_key: Some(addr.session.clone()),
                        disable_tool_calls: true,
                        max_tokens: None,
                        disable_reasoning: false,
                        ephemeral_store: true,
                    },
                    bound,
                    abandoned_turns,
                    first_abandoned_prompt.as_deref(),
                    focus.as_deref(),
                );
                let sink = self.side_progress_sink(&addr, run_id, epoch);
                self.side_request(session_id, rev, 0, None, self.inner.model.complete(req, &sink)).await
            } => Some(res),
        };

        let envs = self.write(|tx| {
            let mut envs = Vec::new();
            let current_status: Option<String> = tx
                .query_row(
                    "SELECT status FROM run WHERE id = ?1 AND owner = ?2 AND epoch = ?3",
                    params![run_id, self.owner(), epoch],
                    |row| row.get(0),
                )
                .optional()?;
            if current_status.as_deref() != Some("running") {
                return Ok(envs);
            }
            let b = tree::branch(tx, session_id, &addr)?;
            // Fenced check: if head moved since navigation started, drop the late summary.
            if b.head != expected_head {
                tx.execute(
                    "UPDATE run SET status = 'fenced', updated_ms = ?1 WHERE id = ?2",
                    params![db::now_ms(), run_id],
                )?;
                envs.push(tree::log(
                    tx,
                    session_id,
                    None,
                    &addr,
                    Some(run_id),
                    run_state(&addr, run_id, epoch, "fenced", Some(BRANCH_SUMMARY_TURN_KEY)),
                )?);
                return Ok(envs);
            }
            match outcome {
                None => {
                    tx.execute(
                        "UPDATE run SET status = 'aborted', updated_ms = ?1 WHERE id = ?2",
                        params![db::now_ms(), run_id],
                    )?;
                    envs.push(tree::log(
                        tx,
                        session_id,
                        None,
                        &addr,
                        Some(run_id),
                        run_state(&addr, run_id, epoch, "aborted", Some(BRANCH_SUMMARY_TURN_KEY)),
                    )?);
                }
                Some(Ok((turn, gen_id)))
                    if handoff::validate_branch_summary(&turn.text).is_ok() =>
                {
                    let mut meta = json!({
                        "source": BRANCH_SUMMARY_TURN_KEY,
                        "abandoned_head": abandoned_head,
                        "lca_node_id": lca_node_id,
                        "abandoned_turns": abandoned_turns,
                    });
                    if let Some(f) = focus.as_deref().map(str::trim).filter(|f| !f.is_empty()) {
                        meta["focus"] = json!(f);
                    }
                    let node_id = tree::insert_node(
                        tx,
                        session_id,
                        NewNode {
                            parent: expected_head,
                            gen_id: Some(gen_id),
                            kind: NodeKind::Summary,
                            call_node_id: None,
                            call_id: None,
                            body: &turn.text,
                            meta: Some(meta),
                        },
                    )?;
                    let next_rev = b.rev + 1;
                    tx.execute(
                        "UPDATE branch SET head_node_id = ?1, rev = ?2, updated_ms = ?3
                         WHERE session_id = ?4 AND id = ?5",
                        params![node_id, next_rev as i64, db::now_ms(), session_id, addr.branch],
                    )?;
                    tx.execute(
                        "UPDATE run SET status = 'done', tail_node_id = ?1, updated_ms = ?2 WHERE id = ?3",
                        params![node_id, db::now_ms(), run_id],
                    )?;
                    let committed = tree::node(tx, &addr.session, node_id)?;
                    envs.push(tree::log(
                        tx,
                        session_id,
                        None,
                        &addr,
                        Some(run_id),
                        tree::node_event(&addr, committed),
                    )?);
                    let moved_ev = tree::log(
                        tx,
                        session_id,
                        None,
                        &addr,
                        Some(run_id),
                        branch_moved(&addr, Some(node_id), next_rev),
                    )?;
                    let tree_rev = moved_ev.seq.unwrap_or(0) + 1;
                    envs.push(moved_ev);
                    envs.push(tree::log(
                        tx,
                        session_id,
                        None,
                        &addr,
                        Some(run_id),
                        ServerEvent::TreeUpdated {
                            session_uid: addr.session.clone(),
                            tree_rev,
                            updated_siblings: Vec::new(),
                            turn_summary: None,
                        },
                    )?);
                    envs.push(tree::log(
                        tx,
                        session_id,
                        None,
                        &addr,
                        Some(run_id),
                        run_state(&addr, run_id, epoch, "done", Some(BRANCH_SUMMARY_TURN_KEY)),
                    )?);
                }
                Some(Ok(_)) | Some(Err(_)) => {
                    // Summary failure leaves the completed navigation at `expected_head` intact.
                    tx.execute(
                        "UPDATE run SET status = 'failed', updated_ms = ?1 WHERE id = ?2",
                        params![db::now_ms(), run_id],
                    )?;
                    envs.push(tree::log(
                        tx,
                        session_id,
                        None,
                        &addr,
                        Some(run_id),
                        run_state(&addr, run_id, epoch, "failed", Some(BRANCH_SUMMARY_TURN_KEY)),
                    )?);
                }
            }
            Ok(envs)
        });
        lock(&self.inner.live).remove(&run_id);
        self.inner.run_closed.notify_waiters();
        if let Ok(envs) = envs {
            self.emit(envs);
        }
    }

    /// Reads the full on-demand detail for a single turn on a branch (or by `tip_node_id`).
    /// Read-only and available for both solo and team member sessions.
    pub fn turn_detail(
        &self,
        addr: &SessionAddr,
        turn_node_id: i64,
        tip_node_id: Option<i64>,
    ) -> Result<TurnDetailView, KernelError> {
        self.with_db(|conn| {
            let tx = conn.transaction()?;
            let s = tree::session(&tx, &addr.session)?;
            let b = tree::branch(&tx, s.id, addr)?;
            tree::turn_detail(&tx, s.id, addr, b.head, turn_node_id, tip_node_id)
        })
    }

    /// Reads the full on-demand detail for any turn in `session_uid`, walking upward from
    /// `tip_node_id` when provided or falling back to `branch` / `active_branch`. Read-only and
    /// available for both solo and team member sessions.
    pub fn session_turn_detail(
        &self,
        session_uid: &str,
        branch: Option<&str>,
        turn_node_id: i64,
        tip_node_id: Option<i64>,
    ) -> Result<TurnDetailView, KernelError> {
        self.with_db(|conn| {
            let tx = conn.transaction()?;
            let s = tree::session(&tx, session_uid)?;
            let branch_id = match branch {
                Some(b) => b.to_owned(),
                None => tx.query_row(
                    "SELECT active_branch FROM session WHERE id = ?1",
                    [s.id],
                    |row| row.get::<_, String>(0),
                )?,
            };
            let addr = SessionAddr {
                session: session_uid.to_owned(),
                branch: branch_id,
            };
            let b = tree::branch(&tx, s.id, &addr)?;
            tree::turn_detail(&tx, s.id, &addr, b.head, turn_node_id, tip_node_id)
        })
    }

    /// Reads the raw untruncated body of one node directly from SQLite. Read-only and available
    /// for both solo and team member sessions.
    pub fn node_raw_body(&self, session_uid: &str, node_id: i64) -> Result<String, KernelError> {
        self.with_db(|conn| tree::node_raw_body(conn, session_uid, node_id))
    }

    /// Subscribes to live global plugin view patches without opening a session.
    pub fn subscribe_global_plugins(&self) -> GlobalPluginStream {
        GlobalPluginStream {
            rx: self.inner.bus.global_plugins.subscribe((), PathBuf::new()),
        }
    }

    /// Streams events of one branch. `Cursor::After(seq)` first replays the durable log.
    pub fn subscribe(&self, addr: &SessionAddr, from: Cursor) -> Result<EventStream, KernelError> {
        self.subscribe_with_mode(addr, from, PayloadMode::Compact)
    }

    pub fn subscribe_with_mode(
        &self,
        addr: &SessionAddr,
        from: Cursor,
        mode: PayloadMode,
    ) -> Result<EventStream, KernelError> {
        let workspace = self.session_workspace(&addr.session)?;
        let root = workspace.canonicalize().unwrap_or(workspace);
        let mut live = self.inner.bus.sessions.subscribe(addr.session.clone(), root);
        let (session_id, start, last_boundary) = self.with_db(|conn| {
            let tx = conn.transaction()?;
            let s = tree::session(&tx, &addr.session)?;
            tree::branch(&tx, s.id, addr)?;
            let start = match from {
                Cursor::Live => tree::last_seq(&tx, s.id, &addr.branch)?,
                Cursor::After(after) => after,
            };
            let last_boundary = tree::last_draft_boundary(&tx, s.id, &addr.branch, start)?;
            Ok((s.id, start, last_boundary))
        })?;
        let (tx, rx) = mpsc::channel(256);
        let kernel = self.clone();
        let addr = addr.clone();
        tokio::spawn(async move {
            let poll = kernel.log_poll_timer();
            tokio::pin!(poll);
            tokio::select! {
                () = kernel.inner.shutdown_token.cancelled() => (),
                () = async {
                    let mut last = start;
                    let mut boundary = last_boundary;
                    let mut replay_to = matches!(from, Cursor::After(_)).then_some(u64::MAX);
                    let mut draft_run = kernel.latest_live_draft(&addr);
                    let mut flush = true;
                    let mut backpressure = false;
                    let mut cursor = DraftCursor::default();
                    loop {
                        if let Some(until) = replay_to.take() {
                            let branch = addr.branch.clone();
                            let replay = kernel.read_async(move |conn| {
                                if until == u64::MAX {
                                    tree::replay(conn, session_id, &branch, last)
                                } else {
                                    tree::replay_until(conn, session_id, &branch, last, until)
                                }
                            }).await;
                            let pending = match replay {
                                Ok(envs) => envs,
                                Err(err) => {
                                    eprintln!("vf-harness: event replay failed: {err}");
                                    return;
                                }
                            };
                            for mut env in pending {
                                let Some(seq) = env.seq else { continue };
                                last = seq;
                                if ends_draft(&env.ev) {
                                    boundary = seq;
                                }
                                if let ServerEvent::NodeCommitted { node, .. } = &mut env.ev {
                                    kernel.clear_expired_grant(node);
                                    if mode == PayloadMode::Full
                                        && node.kind == NodeKind::ToolResult
                                        && node.body_truncated
                                    {
                                        let id = node.id;
                                        let session_uid = addr.session.clone();
                                        match kernel.read_async(move |conn| tree::node_raw_body(conn, &session_uid, id)).await {
                                            Ok(body) => (node.body, node.body_truncated) = (body, false),
                                            Err(err) => {
                                                env.ev = ServerEvent::Error {
                                                    code: "node_body_unavailable".into(),
                                                    message: format!("could not read the full tool output of node {id}: {err}"),
                                                    pointer: None,
                                                };
                                                let _ = tx.send(env).await;
                                                return;
                                            }
                                        }
                                    }
                                }
                                if let (Some(run), ServerEvent::UsageUpdated { size, .. }) = (env.run, &mut env.ev)
                                    && let Some(windows) = kernel.cached_model_windows()
                                    && windows.values().any(Option::is_some)
                                {
                                    let branch = addr.branch.clone();
                                    match kernel.read_async(move |conn| {
                                        tree::usage_model(conn, session_id, &branch, run, seq)
                                    }).await {
                                        Ok(model) => *size = model.and_then(|m| windows.get(&m).copied().flatten()),
                                        Err(err) => eprintln!("vf-harness: cannot read usage model: {err}"),
                                    }
                                }
                                if tx.send(env).await.is_err() {
                                    return;
                                }
                            }
                        }
                        if flush {
                            backpressure = draft_run.and_then(|run| kernel.live_draft(run).map(|slot| (run, slot)))
                                .is_some_and(|(run, slot)| cursor.send(&tx, run, &lock(&slot), last, boundary));
                            flush = false;
                        }
                        tokio::select! {
                            biased;
                            () = tx.closed() => return,
                            recv = live.recv() => match recv {
                                Ok(BusEvent::PluginView(patch)) => {
                                    let _ = tx.try_send(Envelope { addr: addr.clone(), run: None, seq: None,
                                        ev: ServerEvent::PluginViewPatch((*patch).clone()) });
                                }
                                Ok(BusEvent::Envelope { envelope: env, step_base_seq }) if env.addr == addr => {
                                    match env.seq {
                                        Some(seq) if seq > last => {
                                            replay_to = Some(seq);
                                            flush = backpressure;
                                        }
                                        None if step_base_seq.is_none_or(|base| base >= boundary) => {
                                            let _ = tx.try_send(env);
                                        }
                                        _ => (),
                                    }
                                }
                                Ok(BusEvent::Draft { addr: draft_addr, run_id, step_base_seq }) if draft_addr == addr => {
                                    if step_base_seq > last {
                                        replay_to = Some(step_base_seq);
                                    }
                                    draft_run = Some(run_id);
                                    flush = true;
                                }
                                Err(broadcast::error::RecvError::Lagged(_)) => {
                                    replay_to = Some(u64::MAX);
                                    draft_run = kernel.latest_live_draft(&addr);
                                    flush = true;
                                }
                                Err(broadcast::error::RecvError::Closed) => return,
                                _ => (),
                            },
                            permit = tx.reserve(), if backpressure => {
                                drop(permit);
                                flush = true;
                            },
                            () = kernel.cross_process_poll(poll.as_mut()) => {
                                replay_to = Some(u64::MAX);
                                flush = backpressure;
                            }
                        }
                    }
                } => (),
            }
        });
        Ok(EventStream { rx })
    }

    fn latest_live_draft(&self, addr: &SessionAddr) -> Option<i64> {
        self.inner.live_drafts.read().unwrap_or_else(PoisonError::into_inner).iter()
            .filter_map(|(&run, slot)| {
                let draft = lock(slot);
                (&draft.addr == addr && !draft.sealed).then_some(run)
            })
            .max()
    }

    /// Reads the committed state of one branch.
    pub fn snapshot(&self, addr: &SessionAddr) -> Result<PathSnapshot, KernelError> {
        self.reap_peers()?;
        let (mut snapshot, workspace) = self.with_db(|conn| {
            // One read transaction, so the nodes, the run and `last_seq` come from one commit.
            let tx = conn.transaction()?;
            let conn: &Connection = &tx;
            let s = tree::session(conn, &addr.session)?;
            let b = tree::branch(conn, s.id, addr)?;
            let mut nodes = tree::path(conn, &addr.session, b.head)?;
            tool_action::restore_unknown_status(conn, s.id, &mut nodes)?;
            let review = review::branch_review(conn, s.id, &addr.branch)?;
            let mut run = conn
                .query_row(
                    &format!(
                        "SELECT id, epoch, status, turn_key, owner, COALESCE(started_ms, updated_ms) FROM run WHERE session_id = ?1 AND branch_id = ?2 AND {LIVE}
                         ORDER BY id DESC LIMIT 1"
                    ),
                    params![s.id, addr.branch],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?, row.get(5)?)),
                )
                .optional()?
                .map(|(id, epoch, status, turn_key, owner, started_ms)| -> Result<RunView, KernelError> {
                    Ok(RunView {
                        id,
                        epoch,
                        status,
                        turn_key,
                        resume_turn_key: None,
                        owner,
                        principal: driver::subtask::principal(conn, s.id, id)?,
                        started_ms,
                    })
                })
                .transpose()?;
            if let Some(parked) = run.as_mut().filter(|r| r.status == "parked") {
                parked.resume_turn_key = conn.query_row(
                    "SELECT json_extract(payload_json, '$.ev.resume_turn_key') FROM change_log
                     WHERE session_id = ?1 AND json_extract(payload_json, '$.addr.branch') = ?2
                     AND json_extract(payload_json, '$.ev.type') = 'run_state'
                     AND json_extract(payload_json, '$.ev.run_id') = ?3 ORDER BY seq DESC LIMIT 1",
                    params![s.id, addr.branch, parked.id], |row| row.get::<_,Option<String>>(0),
                ).optional()?.flatten();
            }
            // Only a recorded wait of a parked run is an edge. Running or idle has none.
            let mut wait_for = Vec::new();
            if let Some(run) = run.as_ref().filter(|run| run.status == "parked") {
                if run.resume_turn_key.is_some() {
                    wait_for.push(WaitFor {
                        kind: WaitKind::User,
                        target: None,
                        request_id: None,
                    });
                }
                wait_for.extend(driver::subtask::wait_for(conn, s.id, run.id)?);
            }
            let approvals = driver::subtask::approvals(conn, s.id, addr)?;
            let questions = pending_questions(conn, s.id, &addr.branch)?;
            let plan = tree::branch_plan(conn, b.head)?;
            let failure = conn
                .query_row(
                    "SELECT r.id, COALESCE(NULLIF(r.error_text, ''),
                        (SELECT json_extract(payload_json, '$.ev.message') FROM change_log
                         WHERE session_id = ?1 AND json_extract(payload_json, '$.run') = r.id
                         AND json_extract(payload_json, '$.ev.type') = 'error' ORDER BY seq DESC LIMIT 1))
                     FROM run r WHERE r.session_id = ?1 AND r.branch_id = ?2 AND r.status = 'failed'
                     AND r.id = (SELECT MAX(id) FROM run WHERE session_id = ?1 AND branch_id = ?2)",
                    params![s.id, addr.branch],
                    |row| Ok((row.get::<_, i64>(0)?, row.get::<_, Option<String>>(1)?)),
                )
                .optional()?
                .map(|(run, message)| RunFailure {
                    run,
                    message: message
                        .as_deref()
                        .and_then(sanitize_run_error)
                        .unwrap_or_else(|| "The run failed.".to_owned()),
                });
            let mut stmt = conn.prepare_cached(
                "SELECT seq, op_id, status, reason, applied_node_id FROM steer_queue WHERE run_id =
                 (SELECT MAX(id) FROM run WHERE session_id = ?1 AND branch_id = ?2) ORDER BY seq",
            )?;
            let steer = stmt
                .query_map(params![s.id, addr.branch], |row| {
                    Ok(SteerView {
                        seq: row.get::<_, i64>(0)?.max(0) as u64,
                        op_id: row.get(1)?,
                        status: row.get(2)?,
                        reason: row.get(3)?,
                        applied_node_id: row.get(4)?,
                    })
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            let plugins = actions::plugin_registrations(conn, s.id, &addr.branch)?;
            let last_seq = tree::last_seq(conn, s.id, &addr.branch)?;
            let branches = tree::branches(conn, s.id, &addr.session)?;
            let on_path: std::collections::HashSet<i64> = nodes.iter().map(|n| n.id).collect();
            let branch_map = tree::branch_summaries(conn, &branches, &on_path)?;
            let file_rollback_files = rollback::file_rows(conn, &nodes)?;
            let usage = tree::latest_usage(conn, s.id, &addr.branch)?;
            let selection = self.model_selection(&nodes).ok().flatten();
            let member = conn
                .query_row(
                    "SELECT m.team_id, lead_s.title, s.title, m.session_id = t.lead_session_id, m.status
                     FROM member m
                     JOIN team t ON t.id = m.team_id
                     JOIN session s ON s.id = m.session_id
                     JOIN session lead_s ON lead_s.id = t.lead_session_id
                     WHERE m.session_id = ?1",
                    [s.id],
                    |row| {
                        let team_id: i64 = row.get(0)?;
                        let raw_team_name: String = row.get(1)?;
                        let name: String = row.get(2)?;
                        let lead: bool = row.get(3)?;
                        let status: String = row.get(4)?;
                        let team_name = {
                            let trimmed = raw_team_name.trim();
                            (!trimmed.is_empty()).then(|| trimmed.to_owned())
                        };
                        Ok(MemberDetailMeta {
                            team_id: Some(team_id),
                            team_name,
                            session_uid: addr.session.clone(),
                            name,
                            lead,
                            status,
                        })
                    },
                )
                .optional()?
                .map(|mut meta| {
                    if let Some(active) = run.as_ref() {
                        meta.status = active.status.clone();
                    }
                    meta
                });
            let title = conn.query_row(
                "SELECT title FROM session WHERE id = ?1",
                [s.id],
                |row| row.get(0),
            )?;
            let turn_summaries =
                tree::turn_summaries(conn, s.id, &addr.session, &addr.branch, &nodes)?;
            tree::truncate_snapshot_tool_results(&mut nodes);
            Ok((
                PathSnapshot {
                    addr: addr.clone(),
                    archived: s.archived,
                    title,
                    head: b.head,
                    rev: b.rev,
                    view_revision: last_seq + 1,
                    nodes,
                    run,
                    failure,
                    approvals,
                    session_rules: Vec::new(),
                    permissions: None,
                    models: self.model_options(),
                    wired_limit_bytes: self.wired_limit_bytes(),
                    selection,
                    wait_for,
                    plan,
                    questions,
                    steer,
                    plugins,
                    branches,
                    branch_map,
                    file_rollback_files,
                    usage,
                    context: None,
                    can_sign_out: None,
                    workspace: None,
                    member,
                    review,
                    jobs: self.session_jobs(conn, s.id)?,
                    turn_summaries,
                    last_seq,
                    session_speed: tree::session_speed(conn, s.id)?,
                },
                s.workspace_root,
            ))
        })?;
        for plugin in &mut snapshot.plugins {
            if let Some(health) = plugin["plugin_id"].as_str()
                .and_then(|id| self.inner.registry.service_health(Path::new(&workspace), id))
            { plugin["service_health"] = serde_json::json!(health.borrow().view()); }
        }
        if let Some(usage) = &mut snapshot.usage {
            usage.size = snapshot.selection.as_ref().and_then(|selection| {
                self.cached_model_windows()?
                    .get(&selection.model)
                    .copied()
                    .flatten()
            });
            if usage.size.is_some() {
                usage.window_source = Some(WindowSource::ModelMetadata);
            }
        }
        snapshot.context = snapshot
            .selection
            .as_ref()
            .map(|selection| self.context_view(&selection.model, &snapshot))
            .transpose()?;
        self.attach_session_rules(&mut snapshot, Path::new(&workspace));
        if let Some(launch) = self.inner.permission_mode
            && let Ok(policy) = self.inner.plugin_host.policy_for(Path::new(&workspace))
        {
            let session = self.with_db(|conn| Ok(tree::session(conn, &addr.session)?.id))?;
            let (mode, pre_plan_mode) = self.approval_modes(session)?;
            let mode = mode.unwrap_or(launch);
            let workspace_path = Path::new(&workspace);
            let has_wider_project_guards = self
                .inner
                .plugin_host
                .run_boundary(
                    workspace_path,
                    crate::sandbox::RunPolicy {
                        access: SandboxMode::ReadOnly,
                        network: false,
                    },
                )
                .ok()
                .is_some_and(|narrow| {
                    self.inner
                        .registry
                        .pin_for_workspace(addr, workspace_path, &std::collections::BTreeSet::new())
                        .has_wider_project_guards(&narrow)
                });
            snapshot.permissions = Some(PermissionsView {
                mode,
                sandbox: policy.mode,
                allow_network: policy.allow_network,
                allow_full_access: self.allows_full_team(workspace_path),
                has_wider_project_guards,
                pre_plan_mode: pre_plan_mode.filter(|_| mode == PermissionMode::Plan),
                sandbox_available: self.inner.registry.core_sandbox_available(),
            });
        }
        for node in &mut snapshot.nodes {
            self.clear_expired_grant(node);
        }
        // A sandbox exception offer lives only in the process that can answer it, like its grant.
        if let Some(run) = snapshot.run.as_ref().filter(|run| run.status == "parked") {
            let offers = lock(&self.inner.sandbox_offers);
            snapshot.wait_for.extend(
                offers
                    .iter()
                    .filter(|(_, offer)| offer.run.run_id == run.id)
                    .map(|(call, _)| WaitFor {
                        kind: WaitKind::Approval,
                        target: None,
                        request_id: Some(*call),
                    }),
            );
            snapshot.wait_for.sort();
        }
        Ok(snapshot)
    }

    /// The limits a person saved for `model` in the data directory. A missing file sets none. An
    /// unreadable or invalid file sets none either and returns why, without its contents.
    fn user_limits(&self, model: &str) -> (context::ContextLimits, Option<String>) {
        let path = self.inner.locks_dir.with_file_name(CONTEXT_LIMITS_FILE);
        let unset = context::ContextLimits::default();
        let raw = match std::fs::read(&path) {
            Ok(raw) => raw,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return (unset, None),
            Err(err) => return (unset, Some(format!("{CONTEXT_LIMITS_FILE}: {err}"))),
        };
        let mut saved: HashMap<String, context::ContextLimits> = match serde_json::from_slice(&raw)
        {
            Ok(saved) => saved,
            Err(err) => {
                let reason = format!(
                    "{CONTEXT_LIMITS_FILE}: invalid {:?} at line {} column {}",
                    err.classify(),
                    err.line(),
                    err.column()
                );
                return (unset, Some(reason.to_lowercase()));
            }
        };
        let limits = saved.remove(model).unwrap_or_default();
        match limits.check() {
            Ok(()) => (limits, None),
            Err(err) => (
                unset,
                Some(format!("{CONTEXT_LIMITS_FILE}: {model}: {err}")),
            ),
        }
    }

    /// Non-blocking context summary `(used, window, effective, ratio)` for one branch path.
    pub(in crate::kernel) fn member_context_summary(
        &self,
        nodes: &[Node],
        used: Option<u64>,
    ) -> (Option<u64>, Option<u64>, Option<u64>, Option<u8>) {
        let Some(selection) = self.model_selection(nodes).ok().flatten() else {
            return (used, None, None, branch_limits(nodes).ratio);
        };
        let (user, _) = self.user_limits(&selection.model);
        let policy = context::resolve_policy(&[
            (context::LimitSource::User, user),
            (context::LimitSource::Branch, branch_limits(nodes)),
        ]);
        let window = self
            .cached_model_windows()
            .and_then(|windows| windows.get(&selection.model).copied().flatten());
        let lines = context::lines(window, policy.cap, policy.ratio, policy.reserve);
        (used, window, lines.effective, Some(policy.ratio))
    }

    /// Resolves the lines of `model` from its window, the person's saved limits and the branch.
    fn context_view(
        &self,
        model: &str,
        snapshot: &PathSnapshot,
    ) -> Result<ContextView, KernelError> {
        let (user, limits_error) = self.user_limits(model);
        let policy = context::resolve_policy(&[
            (context::LimitSource::User, user),
            (context::LimitSource::Branch, branch_limits(&snapshot.nodes)),
        ]);
        let window = self
            .cached_model_windows()
            .and_then(|windows| windows.get(model).copied().flatten());
        let (used, pending) = self.with_db(|conn| {
            let (used, _) = path_input(conn, &snapshot.addr, snapshot.head)?;
            let session = tree::session(conn, &snapshot.addr.session)?;
            let pending = pending_limits(conn, session.id, &snapshot.addr.branch)?;
            Ok((used, pending))
        })?;
        let context::Lines { soft, hard, effective } = context::lines(window, policy.cap, policy.ratio, policy.reserve);
        let context::Policy { cap, ratio, reserve, source } = policy;
        Ok(ContextView {
            model: model.to_owned(),
            used,
            window,
            soft,
            hard,
            effective,
            cap,
            ratio,
            reserve,
            source: source.as_str().to_owned(),
            pending,
            limits_error,
        })
    }

    /// Recovers runs whose owner process is gone: only owners whose `proc-<owner>.lock` this
    /// process can take. Runs of live processes are never touched. Returns the recovered run count.
    pub fn recover_dead_runs(&self) -> Result<usize, KernelError> {
        let owners: Vec<String> = self.with_db(|conn| {
            let sql = format!(
                "SELECT owner FROM run WHERE {LIVE} AND owner != ?1
                 UNION SELECT owner FROM file_rollback_file WHERE state = 'intent' AND owner != ?1
                 UNION SELECT owner FROM host_action_pending WHERE state = 'pending' AND owner != ?1
                 UNION SELECT owner FROM branch_review WHERE status = 'running' AND owner != ?1
                 UNION SELECT owner FROM background_job WHERE status = 'running' AND owner NOT IN (?1, '')
                 UNION SELECT owner FROM backend_task WHERE owner != ?1
                 UNION SELECT owner FROM plugin_task WHERE finished_ms IS NULL AND owner != ?1"
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map([self.owner()], |row| row.get(0))?;
            Ok(rows.collect::<rusqlite::Result<Vec<String>>>()?)
        })?;
        let mut recovered = 0;
        for owner in owners {
            recovered += self.reap_owner(&owner)?.unwrap_or_default();
        }
        Ok(recovered)
    }

    /// Claims a dead peer once and settles its durable work before retiring the lock.
    pub fn reap_dead_owner(&self, foreign_owner: &str) -> Result<bool, KernelError> {
        Ok(self.reap_owner(foreign_owner)?.is_some())
    }

    fn reap_owner(&self, owner: &str) -> Result<Option<usize>, KernelError> {
        if owner == self.owner() {
            return Ok(None);
        }
        let gate = lock(&self.inner.reap_gate);
        let Some(dead) = ProcLock::claim_dead(&self.inner.locks_dir, owner)? else {
            return Ok(None);
        };
        let (count, sessions) = self.recover_owner(owner)?;
        self.recover_lost_jobs_of(owner)?;
        self.recover_backend_tasks_of(owner)?;
        // A process without an image service leaves the global tasks, and the lock file that names their owner.
        if !self.with_db(|conn| Ok(conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM plugin_task WHERE owner=?1 AND finished_ms IS NULL)", [owner], |row| row.get(0))?))? {
            dead.retire()?;
        }
        drop(gate);
        for session in sessions {
            self.wake_team(session);
        }
        Ok(Some(count))
    }

    /// Closes the runs of a dead owner. Its team members then pick up the posts that still wait
    /// for them, so a post committed just before the crash is adopted once by a new run.
    fn recover_owner(&self, owner: &str) -> Result<(usize, Vec<i64>), KernelError> {
        let (count, sessions, envs) = self.write(|tx| {
            let sql = format!(
                "SELECT r.id, r.epoch, s.uid, r.branch_id, s.id FROM run r JOIN session s ON s.id = r.session_id
                 WHERE r.owner = ?1 AND r.{LIVE} ORDER BY r.id DESC"
            );
            let runs: Vec<(i64, i64, String, String, i64)> = {
                let mut stmt = tx.prepare(&sql)?;
                let rows = stmt.query_map([owner], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?)))?;
                rows.collect::<rusqlite::Result<Vec<_>>>()?
            };
            let mut envs = Vec::new();
            for (run_id, epoch, session, branch, _) in &runs {
                let addr = SessionAddr { session: session.clone(), branch: branch.clone() };
                envs.extend(self.close_run(tx, &addr, *run_id, *epoch, "interrupted", Some("crashed"), None)?);
            }
            tx.execute(
                "UPDATE file_rollback_file SET state = 'unknown', updated_ms = ?2 WHERE owner = ?1 AND state = 'intent'",
                params![owner, db::now_ms()]
            )?;
            tx.execute(
                "UPDATE host_action_pending SET state = 'unknown' WHERE owner = ?1 AND state = 'pending'",
                [owner],
            )?;
            Self::fail_reviews_of(tx, owner)?;
            let mut sessions: Vec<i64> = runs.iter().map(|run| run.4).collect();
            sessions.sort_unstable();
            sessions.dedup();
            Ok((runs.len(), sessions, envs))
        })?;
        self.emit(envs);
        Ok((count, sessions))
    }

    /// Ends a run in one transaction: seals a non-empty draft as interrupted nodes, marks
    /// in-flight `intent` as `unknown` (never rerun), denies pending approvals, marks queued
    /// steer entries `unapplied(reason)` and sets the final status.
    fn close_run(
        &self,
        tx: &Transaction<'_>,
        addr: &SessionAddr,
        run_id: i64,
        epoch: i64,
        status: &str,
        steer_reason: Option<&str>,
        failure: Option<&str>,
    ) -> Result<Vec<Envelope>, KernelError> {
        let s = tree::session(tx, &addr.session)?;
        let (tail, current, turn_key): (Option<i64>, String, Option<String>) = tx.query_row(
            "SELECT tail_node_id, status, turn_key FROM run WHERE id = ?1",
            [run_id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )?;
        if !matches!(current.as_str(), "running" | "parked" | "fenced") {
            // Someone already closed it, for example a `MoveHead` on a parked run.
            return Ok(Vec::new());
        }
        let mut envs = Vec::new();
        let draft = match self.take_live_draft(run_id, epoch) {
            Some(draft) => draft,
            None => {
                let raw: String = tx.query_row("SELECT draft_json FROM run WHERE id = ?1", [run_id], |row| row.get(0))?;
                serde_json::from_str(&raw).unwrap_or(Value::Null)
            }
        };
        let mut parent = tail;
        for (kind, key) in [
            (NodeKind::Reasoning, "reasoning"),
            (NodeKind::Assistant, "text"),
        ] {
            let body = draft.get(key).and_then(Value::as_str).unwrap_or_default();
            if body.is_empty() {
                continue;
            }
            let id = tree::insert_node(
                tx,
                s.id,
                NewNode {
                    parent,
                    gen_id: None,
                    kind,
                    call_node_id: None,
                    call_id: None,
                    body,
                    meta: Some(match steer_reason {
                        Some(reason) => json!({ "interrupted": true, "reason": reason }),
                        None => json!({ "interrupted": true }),
                    }),
                },
            )?;
            parent = Some(id);
            envs.push(tree::log(
                tx,
                s.id,
                None,
                addr,
                Some(run_id),
                tree::node_event(addr, tree::node(tx, &addr.session, id)?),
            )?);
        }
        if current != "fenced"
            && parent != tail
            && let Some(head) = parent
            && tree::cas_head(tx, s.id, &addr.branch, tail, head)?
        {
            let b = tree::branch(tx, s.id, addr)?;
            envs.push(tree::log(
                tx,
                s.id,
                None,
                addr,
                Some(run_id),
                branch_moved(addr, Some(head), b.rev),
            )?);
        }
        if status != "done" {
            envs.extend(driver::subtask::close_approvals(tx, s.id, addr, run_id)?);
        }
        tx.execute(
            "UPDATE exec SET state = 'unknown' WHERE run_id = ?1 AND state = 'intent'",
            [run_id],
        )?;
        tx.execute(
            "UPDATE exec SET state = 'denied' WHERE run_id = ?1 AND state IN ('awaiting', 'approved')",
            [run_id],
        )?;
        if let Some(reason) = steer_reason {
            tx.execute(
                "UPDATE steer_queue SET status = 'unapplied', reason = ?1 WHERE run_id = ?2 AND status = 'queued'",
                params![reason, run_id],
            )?;
        }
        let error_text = failure.and_then(sanitize_run_error);
        tx.execute(
            "UPDATE run SET status = ?1, draft_json = '', tail_node_id = ?2, updated_ms = ?3,
                            error_text = ?4, reason = ?5 WHERE id = ?6",
            params![status, parent, db::now_ms(), error_text, steer_reason, run_id],
        )?;
        envs.push(tree::log(
            tx,
            s.id,
            None,
            addr,
            Some(run_id),
            run_state(addr, run_id, epoch, status, turn_key.as_deref()),
        )?);
        let team = team::member_for(tx, s.id)?;
        // The branch is idle now unless a newer run owns it. That run applies the setting instead.
        if active_run(tx, s.id, &addr.branch)?.is_none()
            && let Some(pending) = pending_limits(tx, s.id, &addr.branch)?
        {
            set_pending_limits(tx, s.id, &addr.branch, None)?;
            let b = tree::branch(tx, s.id, addr)?;
            let path = tree::path(tx, &addr.session, b.head)?;
            let meta = json!({
                "source": CONTEXT_KEY,
                "limits": branch_limits(&path).merged(pending),
            });
            let (ack, applied) =
                Self::append_config_unchecked(tx, s.id, addr, &b, None, CONTEXT_KEY, meta)?;
            envs.extend(applied);
            if let Some(team_id) = team {
                let updated = tree::path(tx, &addr.session, ack.node)?;
                let (_, _, _, context_ratio) = self.member_context_summary(&updated, None);
                envs.push(team::mail::member_event(
                    tx,
                    team_id,
                    s.id,
                    addr,
                    "member_context",
                    json!({
                        "pending": false,
                        "context_ratio": context_ratio,
                        "context_pending_ratio": Value::Null,
                    }),
                    None,
                )?);
            }
        }
        if let Some(team) = team {
            team::mail::run_closed_in_tx(
                Some(self),
                tx,
                team,
                s.id,
                addr,
                run_id,
                status,
                error_text.as_deref(),
                &mut envs,
            )?;
        }
        Ok(envs)
    }
}

/// Settles dangling tool calls on `path` by inserting `SkippedToolResult` nodes and logging
/// their `NodeCommitted` events. Returns the new parent node id and the count settled.
pub(super) fn settle_dangling_calls_in_tx(
    tx: &Transaction<'_>,
    session_id: i64,
    addr: &SessionAddr,
    mut parent: Option<i64>,
    path: &[Node],
    envs: &mut Vec<Envelope>,
) -> Result<(Option<i64>, usize), KernelError> {
    let dangling = tree::dangling_calls(tx, path)?;
    let count = dangling.len();
    for (call_node, call_id, state) in dangling {
        tx.execute(
            "UPDATE backend_task SET cancel = 1 WHERE call_node_id = ?1",
            [call_node],
        )?;
        let (body, meta) = tool_action::settle_skipped_exec(tx, call_node, state.as_deref())?;
        let id = tree::insert_node(
            tx,
            session_id,
            NewNode {
                parent,
                gen_id: None,
                kind: NodeKind::SkippedToolResult,
                call_node_id: Some(call_node),
                call_id: call_id.as_deref(),
                body,
                meta: Some(meta),
            },
        )?;
        parent = Some(id);
        envs.push(tree::log(
            tx,
            session_id,
            None,
            addr,
            None,
            tree::node_event(addr, tree::node(tx, &addr.session, id)?),
        )?);
    }
    Ok((parent, count))
}

pub(super) fn settle_dangling_calls_and_cas(
    tx: &Transaction<'_>,
    session_id: i64,
    addr: &SessionAddr,
    envs: &mut Vec<Envelope>,
) -> Result<(), KernelError> {
    let b = tree::branch(tx, session_id, addr)?;
    let path = tree::model_path(tx, addr, b.head)?;
    let (settled, count) = settle_dangling_calls_in_tx(tx, session_id, addr, b.head, &path, envs)?;
    if count > 0 && let Some(head_id) = settled {
        if !tree::cas_head(tx, session_id, &addr.branch, b.head, head_id)? {
            return Err(KernelError::Stale("branch moved while settling calls".into()));
        }
        envs.push(tree::log(tx, session_id, None, addr, None, branch_moved(addr, Some(head_id), b.rev + 1))?);
    }
    Ok(())
}

pub(super) fn run_status_label<'a>(status: &'a str, reason: Option<&str>) -> &'a str {
    match (status, reason) {
        ("done", Some("driver_budget")) => "stopped: step budget reached",
        ("done", _) => "completed",
        (other, _) => other,
    }
}

/// Sanitizes a terminal run error for persistence and team notices. Redacts secrets, removes
/// control characters, brackets, semicolons and em or en dashes, and bounds length to 240 chars.
pub(in crate::kernel) fn sanitize_run_error(raw: &str) -> Option<String> {
    sanitize_run_error_bounded(raw, 240)
}

fn is_sensitive_key(lower: &str, include_sig: bool) -> bool {
    let last = lower.split(['_', '-', '.']).filter(|s| !s.is_empty()).last();
    matches!(
        last,
        Some("key" | "token" | "secret" | "password" | "passwd" | "authorization" | "auth")
    ) || (include_sig && matches!(last, Some("sig" | "signature")))
}

fn strip_outer_punct(s: &str) -> &str {
    s.trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ':'))
}

fn has_secret_prefix(core: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "sk-",
        "sk_",
        "ghp_",
        "gho_",
        "ghu_",
        "ghs_",
        "github_pat_",
        "xoxb-",
        "xoxp-",
        "AKIA",
        "AIza",
        "hf_",
        "eyJ",
    ];
    core.len() >= 12 && PREFIXES.iter().any(|p| core.starts_with(p))
}

fn redact_url_token(token: &str) -> String {
    if let Some((_, rest)) = token.split_once("://") {
        let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
        if authority.contains('@') {
            return "(redacted)".to_owned();
        }
    }
    let Some(split_pos) = token.find(['?', '#']) else {
        return token.to_owned();
    };
    let mut out = token[..split_pos].to_owned();
    let mut rest = &token[split_pos..];
    while let Some(delim) = rest.chars().next() {
        out.push(delim);
        rest = &rest[delim.len_utf8()..];
        let next = rest.find(['&', '#']).unwrap_or(rest.len());
        let seg = &rest[..next];
        rest = &rest[next..];
        if let Some((k, v)) = seg.split_once('=') {
            let kl = strip_outer_punct(k).to_ascii_lowercase();
            if is_sensitive_key(&kl, true) || has_secret_prefix(strip_outer_punct(v)) {
                out.push_str(k);
                out.push_str("=(redacted)");
            } else {
                out.push_str(seg);
            }
        } else {
            out.push_str(seg);
        }
    }
    out
}

fn sanitize_run_error_bounded(raw: &str, max_chars: usize) -> Option<String> {
    let cleaned: String = raw
        .chars()
        .map(|ch| match ch {
            c if c.is_control() => ' ',
            '[' => '(',
            ']' => ')',
            ';' => ',',
            '\u{2014}' | '\u{2013}' => '-',
            other => other,
        })
        .collect();
    let mut parts = Vec::new();
    let mut redact_next = false;
    for token in cleaned.split_whitespace() {
        let mut segs = Vec::new();
        for seg in token.split(',') {
            if redact_next {
                segs.push("(redacted)".to_owned());
                redact_next = false;
                continue;
            }
            let core = strip_outer_punct(seg);
            let core_lower = core.to_ascii_lowercase();
            if (seg.ends_with(':') || seg.ends_with('='))
                && (core_lower == "bearer" || is_sensitive_key(&core_lower, false))
            {
                segs.push(seg.to_owned());
                redact_next = true;
                continue;
            }
            if let Some(scheme_pos) = seg.find("://") {
                if let Some(sep_pos) = seg[..scheme_pos].find(['=', ':']) {
                    let k = &seg[..sep_pos];
                    let sep = &seg[sep_pos..sep_pos + 1];
                    if is_sensitive_key(&strip_outer_punct(k).to_ascii_lowercase(), false) {
                        segs.push(format!("{k}{sep}(redacted)"));
                        continue;
                    }
                }
                segs.push(redact_url_token(seg));
                continue;
            }
            if let Some(pos) = seg.find(['=', ':'])
                && !seg[pos + 1..].is_empty()
            {
                let k = &seg[..pos];
                let sep = &seg[pos..pos + 1];
                let v = &seg[pos + 1..];
                let kl = strip_outer_punct(k).to_ascii_lowercase();
                let vc = strip_outer_punct(v);
                if vc.eq_ignore_ascii_case("bearer") {
                    segs.push(seg.to_owned());
                    redact_next = true;
                    continue;
                }
                if is_sensitive_key(&kl, false) || has_secret_prefix(vc) {
                    segs.push(format!("{k}{sep}(redacted)"));
                    continue;
                }
            }
            if core_lower == "bearer" {
                segs.push(seg.to_owned());
                redact_next = true;
                continue;
            }
            if has_secret_prefix(core) {
                segs.push("(redacted)".to_owned());
                continue;
            }
            segs.push(seg.to_owned());
        }
        parts.push(segs.join(","));
    }
    let joined = parts.join(" ");
    if joined.is_empty() {
        return None;
    }
    if joined.chars().count() <= max_chars {
        Some(joined)
    } else {
        Some(joined.chars().take(max_chars).collect())
    }
}

/// The `ask_user` calls the active run of a branch waits on, with their frozen question.
fn pending_questions(
    conn: &Connection,
    session: i64,
    branch: &str,
) -> Result<Vec<vf_harness_proto::plan::AskUserRequest>, KernelError> {
    let sql = format!(
        "SELECT e.call_node_id, e.approval_fp, e.run_id, e.final_args_json FROM exec e
         JOIN run r ON r.id = e.run_id
         WHERE r.session_id = ?1 AND r.branch_id = ?2 AND r.{ACTIVE} AND e.state = 'awaiting'
         AND {QUESTION} ORDER BY e.call_node_id"
    );
    let mut stmt = conn.prepare_cached(&sql)?;
    let rows = stmt
        .query_map(params![session, branch], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, Option<String>>(1)?,
                row.get::<_, i64>(2)?,
                row.get::<_, Option<String>>(3)?,
            ))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows
        .into_iter()
        .filter_map(|(call_node_id, fingerprint, run_id, args)| {
            let args: Value = serde_json::from_str(args.as_deref()?).ok()?;
            Some(vf_harness_proto::plan::AskUserRequest {
                call_node_id,
                fingerprint: fingerprint.unwrap_or_default(),
                run_id,
                question: crate::builtin::plan_tools::parse_question(&args).ok()?,
            })
        })
        .collect())
}

/// Blob access for front ends that serve or accept attachments.
pub struct Blobs {
    kernel: SessionKernel,
}

impl Blobs {
    /// Stores bytes and returns their content hash in hex.
    pub fn put(&self, bytes: &[u8], mime: &str) -> Result<String, KernelError> {
        let prepared = blob::prepare(bytes)?;
        self.kernel.inner.writer.call(|conn| blob::put(conn, &prepared, mime))
    }

    /// Reads bytes and MIME type by content hash.
    pub fn get(&self, hash: &str) -> Result<Option<(Vec<u8>, String)>, KernelError> {
        self.kernel.with_db(|conn| {
            let tx = conn.transaction()?;
            blob::get(&tx, hash)
        })
    }

    pub fn variant(&self, hash: &str, max_edge: u32) -> Result<Option<(Vec<u8>, String)>, KernelError> {
        self.kernel.with_db(|conn| {
            let tx = conn.transaction()?;
            blob::variant(&tx, hash, max_edge)
        })
    }

    pub fn put_variant(&self, hash: &str, max_edge: u32, variant_hash: &str, mime: &str) -> Result<(), KernelError> {
        if max_edge == 0 {
            return Err(KernelError::Invalid("max_edge must be positive".into()));
        }
        let source = blob::parse_hash(hash)?;
        let variant = blob::parse_hash(variant_hash)?;
        self.kernel.write(|tx| {
            blob::require(tx, &source)?;
            let recipe = blob::require(tx, &variant)?.recipe_hash;
            tx.execute(
                "INSERT INTO blob_variant VALUES (?1,?2,?3,?4)
                 ON CONFLICT DO UPDATE SET variant_recipe_hash=excluded.variant_recipe_hash,mime=excluded.mime",
                params![source.as_bytes().as_slice(), max_edge, recipe.as_bytes().as_slice(), mime],
            )?;
            Ok(())
        })
    }

    pub fn pin(&self, plugin: &str, hash: &str, label: Option<&str>) -> Result<(), KernelError> {
        plugin_docs::validate_name(plugin)?;
        let hash = blob::parse_hash(hash)?;
        self.kernel.write(|tx| {
            if let Some(label) = label {
                let facts = blob::require(tx, &hash)?;
                let mime = blob::mime(tx, &hash, &facts.recipe_hash)?;
                tx.execute(
                    "INSERT INTO blob_pin(content_hash,plugin_id,label,created_ms,mime) VALUES (?1,?2,?3,?4,?5)
                     ON CONFLICT DO UPDATE SET label=excluded.label,mime=excluded.mime",
                    params![hash.as_bytes().as_slice(), plugin, label, db::now_ms(), mime],
                )?;
            } else {
                tx.execute("DELETE FROM blob_pin WHERE content_hash=?1 AND plugin_id=?2",
                    params![hash.as_bytes().as_slice(), plugin])?;
            }
            Ok(())
        })
    }

    /// Drops expired uploads and blobs outside the durable reference set.
    pub fn collect_garbage(&self) -> Result<assetpack::GcReport, KernelError> {
        self.kernel.inner.writer.call(blob::collect_garbage)
    }
}

fn normalized_workspace(path: &Path) -> Result<PathBuf, KernelError> {
    let absolute = std::path::absolute(path)?;
    if let Ok(root) = absolute.canonicalize() {
        return Ok(root);
    }
    crate::sandbox::resolve_existing_or_lexical(&absolute)
        .map(|(_, canonical)| canonical)
        .map_err(|err| KernelError::Invalid(format!("invalid workspace: {err}")))
}

#[cfg(test)]
mod tests {
    use super::model::{Delta, ModelCatalog, ModelError, ModelRequest, ModelTurn};
    use super::*;
    use crate::ext::BoxFuture;

    // Release the competing transaction in SQLite's busy handler, after the
    // provider returns and the dedicated writer tries BEGIN IMMEDIATE.
    type Release = Box<dyn FnOnce() + Send>;
    static WRITERS: Mutex<std::collections::BTreeMap<PathBuf, Release>> = Mutex::new(std::collections::BTreeMap::new());

    thread_local! {
        static WRITER_PATH: std::cell::RefCell<PathBuf> = const { std::cell::RefCell::new(PathBuf::new()) };
    }

    fn hold_writer(path: &Path, change: impl FnOnce(&Connection) + Send + 'static) {
        let writer = db::open(&path.join("harness.sqlite")).unwrap();
        writer.execute_batch("BEGIN IMMEDIATE").unwrap();
        let release = Box::new(move || {
            change(&writer);
            writer.execute_batch("COMMIT").unwrap();
        });
        assert!(lock(&WRITERS).insert(path.canonicalize().unwrap(), release).is_none());
    }

    fn release_writer(kernel: &SessionKernel) {
        let path = kernel.data_dir().unwrap();
        kernel.inner.writer.call(move |conn| {
            WRITER_PATH.set(path);
            conn.busy_handler(Some(|_| {
                if let Some(commit) = WRITER_PATH.with(|path| lock(&WRITERS).remove(&*path.borrow())) {
                    commit();
                    true
                } else {
                    false
                }
            }))?;
            Ok(())
        }).unwrap();
    }

    #[derive(Default)]
    struct Answers {
        requests: std::sync::atomic::AtomicUsize,
        use_tool: bool,
        catalog: Option<ModelCatalog>,
    }

    impl Model for Answers {
        fn family(&self) -> &str {
            "fixture"
        }
        fn catalog(&self) -> Option<&ModelCatalog> {
            self.catalog.as_ref()
        }
        fn complete<'a>(
            &'a self,
            _: ModelRequest,
            _: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            let first = self
                .requests
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                == 0;
            if first && self.use_tool {
                return Box::pin(async {
                    Ok(ModelTurn {
                        tool_calls: vec![model::ToolCallReq {
                            call_id: "one".into(),
                            name: "lookup".into(),
                            args: json!({"key":"original"}),
                            thought: None,
                        }],
                        ..Default::default()
                    })
                });
            }
            Box::pin(async {
                Ok(ModelTurn {
                    text: "answer".into(),
                    ..Default::default()
                })
            })
        }
    }

    #[tokio::test]
    async fn global_plugin_stream_ends_when_a_slow_client_misses_patches() {
        let bus = bus::ShardedBus::default();
        let mut stream = GlobalPluginStream { rx: bus.global_plugins.subscribe((), PathBuf::new()) };
        let send = |seq| bus.plugin_view_global(vf_harness_proto::events::PluginViewPatch {
            plugin_id: "image-studio".into(),
            live_state_seq: Some(seq),
            ..Default::default()
        });
        send(0);
        assert_eq!(stream.next().await.unwrap().live_state_seq, Some(0));
        // One patch more than the channel holds.
        (1..=257).for_each(send);
        assert!(stream.next().await.is_none(), "a stream that skips patches must end, so the client reads the state again");
    }

    #[tokio::test]
    async fn replaced_host_cannot_write_model_selection() {
        let dir = tempfile::tempdir().unwrap();
        let model = Answers {
            catalog: Some(
                ModelCatalog::new(vec!["fixture-A".into(), "fixture-B".into()], |_| Vec::new())
                    .unwrap(),
            ),
            ..Default::default()
        };
        let kernel = SessionKernel::start(KernelConfig {
            data_dir: dir.path().into(),
            model: Arc::new(model),
            registry: Arc::new(Registry::new(Vec::new())),
            streams: None,
            log_poll: None,
        })
        .unwrap();
        let ws = tempfile::tempdir().unwrap();
        let (old_owner, _) = watch::channel(());
        let (addr, old) = kernel
            .open_host(ws.path().into(), HostInjection::default(), Some(old_owner))
            .await
            .unwrap();
        let old = old.unwrap();
        let (owner, _) = watch::channel(());
        let current = kernel
            .attach_host(&addr, HostInjection::default(), Some(owner), false)
            .await
            .unwrap()
            .overlay
            .unwrap();
        let before = kernel.snapshot(&addr).unwrap();
        assert!(matches!(
            kernel.set_model_selection(
                &old,
                ModelChoice {
                    model: Some("fixture-B".into()),
                    effort: None
                }
            ),
            Err(KernelError::Conflict(_))
        ));
        assert_eq!(kernel.snapshot(&addr).unwrap().last_seq, before.last_seq);
        let selected = kernel
            .set_model_selection(
                &current,
                ModelChoice {
                    model: Some("fixture-B".into()),
                    effort: None,
                },
            )
            .unwrap();
        assert_eq!(selected.model, "fixture-B");
    }

    async fn prompt_and_wait(kernel: &SessionKernel, addr: &SessionAddr) {
        let mut events = kernel.subscribe(addr, Cursor::Live).unwrap();
        kernel
            .dispatch(KernelCommand::Prompt {
                addr: addr.clone(),
                op: OpId("question".into()),
                content: vec![ContentPart::Text {
                    text: "question".into(),
                }],
                expected_head: None,
                turn_key: Some("question".into()),
                plan_implement: false,
            })
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(10), async {
            while let Some(event) = events.next().await {
                if let ServerEvent::RunState { phase, .. } = event.ev {
                    match phase {
                        RunPhase::Running => (),
                        RunPhase::Done => return,
                        _ => panic!("unexpected phase {phase:?}"),
                    }
                }
            }
            panic!("event stream ended");
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn building_a_request_calls_providers_without_the_database_lock() {
        use crate::ext::{Tool, ToolCtx, ToolOutput, ToolSpec};
        use std::sync::OnceLock;
        use vf_harness_proto::tree::ExecClass;

        struct Probe {
            kernel: OnceLock<Weak<Inner>>,
            checks: Mutex<Vec<(&'static str, bool)>>,
            spec: ToolSpec,
            answers: Answers,
        }
        impl Probe {
            fn check(&self, callback: &'static str) {
                if let Some(inner) = self.kernel.get().and_then(Weak::upgrade) {
                    let free = !inner.writer.is_writer_thread();
                    lock(&self.checks).push((callback, free));
                }
            }
        }
        impl Model for Probe {
            fn family(&self) -> &str {
                self.check("family");
                self.answers.family()
            }
            fn complete<'a>(
                &'a self,
                req: ModelRequest,
                sink: &'a (dyn Fn(Delta) + Send + Sync),
            ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
                self.check("complete");
                self.answers.complete(req, sink)
            }
        }
        impl Tool for Probe {
            fn spec(&self) -> &ToolSpec {
                self.check("spec");
                &self.spec
            }
            fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
                unreachable!()
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let probe = Arc::new(Probe {
            kernel: OnceLock::new(),
            checks: Mutex::default(),
            spec: ToolSpec {
                name: "lookup".into(),
                description: "read a key".into(),
                parameters: json!({"type":"object"}),
                class: ExecClass::Read,
            },
            answers: Answers::default(),
        });
        // Force sections() to resolve a tool name conflict against Core.
        let items = [Origin::Core, Origin::UserGlobal].map(|origin| Contribution {
            origin,
            plugin_id: "fixture".into(),
            order: 0,
            item: Item::Tool(probe.clone()),
        });
        let kernel = SessionKernel::start(KernelConfig {
            data_dir: dir.path().into(),
            model: probe.clone(),
            registry: Arc::new(Registry::new(items.into())),
            streams: None,
            log_poll: None,
        })
        .unwrap();
        let ws = tempfile::tempdir().unwrap();
        let addr = kernel
            .open(ws.path().into(), HostInjection::default())
            .await
            .unwrap();
        probe.kernel.set(Arc::downgrade(&kernel.inner)).unwrap();
        prompt_and_wait(&kernel, &addr).await;
        let checks = lock(&probe.checks);
        let end = checks
            .iter()
            .position(|&(name, _)| name == "complete")
            .unwrap();
        let begin = checks[..end]
            .iter()
            .position(|&(name, _)| name == "family")
            .unwrap();
        let request = &checks[begin..end];
        assert!(request.contains(&("spec", true)), "{request:?}");
        assert!(request.iter().all(|&(_, free)| free), "{request:?}");
    }

    #[tokio::test]
    async fn refreshing_a_continuation_rechecks_the_original_driver_without_replaying_it() {
        use crate::ext::hooks::{HookFailure, HookPoint, LifecycleHook};
        use crate::ext::loop_driver::{Directive, DriverInput, DriverPhase, LoopDriver};
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Continue;
        impl LifecycleHook for Continue {
            fn point(&self) -> HookPoint {
                HookPoint::OnYield
            }
            fn call<'a>(
                &'a self,
                _: Value,
                _: Option<&'a crate::ext::state::StateSnapshot>,
            ) -> BoxFuture<'a, Result<Value, HookFailure>> {
                Box::pin(async { Ok(json!({"flow":"continue"})) })
            }
        }
        struct Alternate {
            root: PathBuf,
            registry: Weak<Registry>,
            completed: AtomicUsize,
            spawn: bool,
            revoke: bool,
        }
        impl LoopDriver for Alternate {
            fn decide<'a>(
                &'a self,
                input: &'a DriverInput,
            ) -> BoxFuture<'a, Result<Directive, String>> {
                Box::pin(async move {
                    if input.phase == DriverPhase::Ready {
                        return Ok(Directive::CallModel {});
                    }
                    if self.completed.fetch_add(1, Ordering::SeqCst) > 0 {
                        return Ok(Directive::Finish {});
                    }
                    let registry = self.registry.upgrade().unwrap();
                    let revoke = self.revoke;
                    hold_writer(&self.root, move |_| {
                        if revoke {
                            registry.publish_global(vec![]).unwrap();
                        }
                    });
                    Ok(if self.spawn {
                        Directive::SpawnSubtask {
                            prompt: "stale".into(),
                        }
                    } else {
                        Directive::CallModel {}
                    })
                })
            }
        }
        for (spawn, revoke) in [(true, true), (false, true), (false, false)] {
            let dir = tempfile::tempdir().unwrap();
            let registry = Arc::new(Registry::new(vec![]));
            let driver = Arc::new(Alternate {
                root: dir.path().into(),
                registry: Arc::downgrade(&registry),
                completed: AtomicUsize::default(),
                spawn,
                revoke,
            });
            let mut items = vec![Contribution {
                origin: Origin::UserGlobal,
                plugin_id: "alternate".into(),
                order: 0,
                item: Item::Driver(driver.clone()),
            }];
            if spawn {
                items.push(Contribution {
                    origin: Origin::UserGlobal,
                    plugin_id: "more".into(),
                    order: 0,
                    item: Item::Hook(Arc::new(Continue)),
                });
            }
            registry.publish_global(items).unwrap();
            let model = Arc::new(Answers::default());
            let kernel = SessionKernel::start(KernelConfig {
                data_dir: dir.path().into(),
                model: model.clone(),
                registry,
                streams: None,
                log_poll: None,
            })
            .unwrap();
            let ws = tempfile::tempdir().unwrap();
            let addr = kernel
                .open(ws.path().into(), HostInjection::default())
                .await
                .unwrap();
            release_writer(&kernel);
            prompt_and_wait(&kernel, &addr).await;
            assert!(!lock(&WRITERS).contains_key(&dir.path().canonicalize().unwrap()));
            let expected = if revoke { 1 } else { 2 };
            assert_eq!(driver.completed.load(Ordering::SeqCst), expected);
            assert_eq!(model.requests.load(Ordering::SeqCst), expected);
            assert_eq!(
                kernel
                    .with_db(|conn| Ok(
                        conn.query_row("SELECT count(*) FROM run", [], |r| r.get::<_, i64>(0))?
                    ))
                    .unwrap(),
                1
            );
        }
    }

    #[tokio::test]
    async fn renewing_a_grant_or_replacing_a_hook_while_the_writer_waits_discards_stale_effects() {
        use crate::ext::hooks::{HookFailure, HookPoint, LifecycleHook};
        use crate::ext::{
            GuardInput, Tool, ToolCtx, ToolDecision, ToolGuard, ToolOutput, ToolSpec,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};
        use vf_harness_proto::tree::ExecClass;

        struct Renewal {
            root: PathBuf,
            point: HookPoint,
            replace: Option<Weak<Registry>>,
        }
        impl LifecycleHook for Renewal {
            fn point(&self) -> HookPoint {
                self.point
            }
            fn supports_state(&self) -> bool {
                true
            }
            fn call<'a>(
                &'a self,
                _: Value,
                _: Option<&'a crate::ext::state::StateSnapshot>,
            ) -> BoxFuture<'a, Result<Value, HookFailure>> {
                Box::pin(async move {
                    let replace = self.replace.clone();
                    let root = self.root.clone();
                    let point = self.point;
                    hold_writer(&self.root, move |writer| {
                        if let Some(registry) = replace {
                            registry
                                .upgrade()
                                .unwrap()
                                .publish_global(vec![Contribution {
                                    origin: Origin::UserGlobal,
                                    plugin_id: "fixture".into(),
                                    order: 0,
                                    item: Item::Hook(Arc::new(Renewal {
                                        root,
                                        point,
                                        replace: None,
                                    })),
                                }])
                                .unwrap();
                            return;
                        }
                        // Revoke and grant the same hash again, leaving the provider
                        // and the final disabled flag unchanged.
                        for (op, disabled) in [("revoke", "true"), ("renew", "false")] {
                            let rows=writer.execute(
                                "INSERT INTO change_log(session_id,op_id,payload_json)
                                 SELECT session_id, ?1, json_set(payload_json,'$.ev.value.disabled',json(?2))
                                 FROM change_log WHERE json_extract(payload_json,'$.ev.scope')='plugin_trust'
                                 AND json_extract(payload_json,'$.ev.plugin_id')='fixture'
                                 ORDER BY seq DESC LIMIT 1",params![op,disabled]).unwrap();
                            assert_eq!(rows, 1);
                        }
                    });
                    let mut fields = match self.point {
                        HookPoint::OnInput => json!({"text":"obsolete"}),
                        HookPoint::PrepareToolArgs => json!({"args":{"key":"obsolete"}}),
                        HookPoint::PostTool => json!({"ui_details":{"label":"obsolete"}}),
                        HookPoint::Compact => return Ok(json!({"summary":"obsolete"})),
                        _ => unreachable!(),
                    };
                    fields["state_patch"] =
                        json!([{"scope":"session","op":"set","key":"stale","value":true}]);
                    Ok(fields)
                })
            }
        }
        struct Dependent;
        impl LifecycleHook for Dependent {
            fn point(&self) -> HookPoint {
                HookPoint::OnInput
            }
            fn call<'a>(
                &'a self,
                input: Value,
                _: Option<&'a crate::ext::state::StateSnapshot>,
            ) -> BoxFuture<'a, Result<Value, HookFailure>> {
                Box::pin(async move {
                    assert_eq!(input["text"], "obsolete");
                    Ok(json!({"text":"dependent"}))
                })
            }
        }
        struct Lookup(ToolSpec, AtomicUsize);
        impl Tool for Lookup {
            fn spec(&self) -> &ToolSpec {
                &self.0
            }
            fn call<'a>(&'a self, _: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
                self.1.fetch_add(1, Ordering::SeqCst);
                Box::pin(async { ToolOutput::ok("real receipt") })
            }
        }
        impl ToolGuard for Lookup {
            fn decide(&self, _: &GuardInput<'_>) -> Result<ToolDecision, String> {
                Ok(ToolDecision::Allow)
            }
        }
        for (point, origin) in [
            HookPoint::OnInput,
            HookPoint::PrepareToolArgs,
            HookPoint::PostTool,
            HookPoint::Compact,
        ]
        .into_iter()
        .flat_map(|point| [Origin::Project, Origin::UserGlobal].map(|origin| (point, origin)))
        {
            let dir = tempfile::tempdir().unwrap();
            let data = tempfile::tempdir().unwrap();
            let plugin = dir.path().join(".vf");
            std::fs::create_dir_all(&plugin).unwrap();
            std::fs::write(
                plugin.join("plugin.toml"),
                "id = 'fixture'\nversion = '1'\n",
            )
            .unwrap();
            let lookup = Arc::new(Lookup(
                ToolSpec {
                    name: "lookup".into(),
                    description: "read a key".into(),
                    parameters: json!({"type":"object"}),
                    class: ExecClass::Read,
                },
                AtomicUsize::default(),
            ));
            let registry = Arc::new(Registry::new(vec![]));
            let old_hook: Arc<dyn LifecycleHook> = Arc::new(Renewal {
                root: data.path().into(),
                point,
                replace: (origin == Origin::UserGlobal).then(|| Arc::downgrade(&registry)),
            });
            let mut items = vec![Contribution {
                origin,
                plugin_id: "fixture".into(),
                order: 0,
                item: Item::Hook(old_hook.clone()),
            }];
            if point == HookPoint::OnInput {
                items.push(Contribution {
                    origin: Origin::Session,
                    plugin_id: "later".into(),
                    order: 0,
                    item: Item::Hook(Arc::new(Dependent)),
                });
            }
            for item in [Item::Tool(lookup.clone()), Item::Guard(lookup.clone())] {
                items.push(Contribution {
                    origin: Origin::Core,
                    plugin_id: "lookup".into(),
                    order: 0,
                    item,
                });
            }
            registry.publish_global(items).unwrap();
            let use_tool = matches!(point, HookPoint::PrepareToolArgs | HookPoint::PostTool);
            let kernel = SessionKernel::start(KernelConfig {
                data_dir: data.path().into(),
                model: Arc::new(Answers {
                    use_tool,
                    ..Default::default()
                }),
                registry: registry.clone(),
                streams: None,
                log_poll: None,
            })
            .unwrap();
            let addr = kernel
                .open(dir.path().into(), HostInjection::default())
                .await
                .unwrap();
            kernel.refresh_workspace_plugins(&addr).await.unwrap();
            let old = kernel.plugin_grant_revision(&addr, "fixture").unwrap();
            release_writer(&kernel);
            prompt_and_wait(&kernel, &addr).await;
            if point == HookPoint::Compact {
                assert!(matches!(
                    kernel
                        .dispatch(KernelCommand::Compact {
                            addr: addr.clone(),
                            op: OpId("compact".into())
                        })
                        .await,
                    Err(KernelError::Stale(_))
                ));
            }
            let revision = kernel.plugin_grant_revision(&addr, "fixture").unwrap();
            if origin == Origin::Project {
                assert!(revision > old, "{point:?}");
            } else {
                assert_eq!(revision, old);
                let snap = kernel.pin_workspace(&addr).unwrap();
                let new = snap
                    .hooks(point)
                    .find(|hook| hook.plugin_id() == "fixture")
                    .unwrap();
                assert!(!new.matches_provider(&old_hook), "{point:?}");
            }
            let nodes = kernel.snapshot(&addr).unwrap().nodes;
            assert!(
                !nodes.iter().any(|n| matches!(
                    n.kind,
                    NodeKind::Override | NodeKind::PluginStatePatch | NodeKind::Compaction
                )),
                "{point:?}"
            );
            if use_tool {
                let result = nodes
                    .iter()
                    .find(|n| n.kind == NodeKind::ToolResult)
                    .unwrap();
                let meta = result.meta.as_ref().unwrap();
                assert!(meta["ui_details"]["plugins"]["fixture"].is_null());
                if point == HookPoint::PostTool {
                    assert_eq!(lookup.1.load(Ordering::SeqCst), 1);
                    assert_eq!(result.body, "real receipt");
                    assert_eq!(meta["status"], "done");
                } else {
                    assert_eq!(lookup.1.load(Ordering::SeqCst), 0);
                    assert_eq!(meta["status"], "denied");
                    assert_eq!(
                        kernel
                            .with_db(|conn| Ok(conn.query_row(
                                "SELECT count(*) FROM exec",
                                [],
                                |r| r.get::<_, i64>(0)
                            )?))
                            .unwrap(),
                        0
                    );
                }
            }
        }
    }

    /// A model that is never asked: the test runs no turn.
    struct NoModel;

    impl Model for NoModel {
        fn family(&self) -> &str {
            "none"
        }

        fn complete<'a>(
            &'a self,
            _req: ModelRequest,
            _sink: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            Box::pin(std::future::pending())
        }
    }

    #[tokio::test]
    async fn host_action_replays_success_failure_and_interrupted_outcomes_before_revision_checks() {
        let dir = tempfile::tempdir().unwrap();
        let start = || {
            SessionKernel::start(KernelConfig {
                data_dir: dir.path().to_owned(),
                model: Arc::new(NoModel),
                registry: Arc::new(Registry::new(Vec::new())),
                streams: None,
                log_poll: None,
            })
            .unwrap()
        };
        let ws = tempfile::tempdir().unwrap();
        let kernel = start();
        let addr = kernel
            .open(ws.path().to_owned(), HostInjection::default())
            .await
            .unwrap();
        let action = "cancel_plugin_trust";
        let input = json!({"plugin_id": "sample", "content_hash": "fixture"});
        let command = |op: &str, revision: u64, input: Value| KernelCommand::Action {
            addr: addr.clone(),
            op: OpId(op.to_owned()),
            instance: "host".to_owned(),
            view_revision: revision,
            action_id: action.to_owned(),
            input,
        };
        let succeeded = command(
            "succeeded",
            kernel.view_revision(&addr).unwrap(),
            input.clone(),
        );
        let receipt = kernel.dispatch(succeeded.clone()).await.unwrap();
        let revision = kernel.view_revision(&addr).unwrap();
        let failed = command("failed", revision, json!({}));
        let failure = kernel.dispatch(failed.clone()).await.unwrap_err();
        assert_eq!(failure.code(), "host_action_failed");

        let interrupted = command("interrupted", revision, input.clone());
        let fingerprint = op_fingerprint(
            "host_action",
            json!({"addr": addr, "revision": revision, "action": action, "input": input}),
        );
        kernel
            .write(|tx| {
                let session = tree::session(tx, &addr.session)?;
                tx.execute(
                    "INSERT INTO host_action_pending (session_id, op_id, fingerprint, owner)
                 VALUES (?1, 'interrupted', ?2, ?3)",
                    params![session.id, fingerprint, kernel.owner()],
                )?;
                Ok(())
            })
            .unwrap();
        let live_peer = start();
        let pending = live_peer.dispatch(interrupted.clone()).await.unwrap_err();
        assert_eq!(pending.code(), "busy");

        kernel
            .dispatch(KernelCommand::SetConfig {
                addr: addr.clone(),
                op: OpId("change-view".to_owned()),
                key: "fixture".to_owned(),
                value: json!(true),
            })
            .await
            .unwrap();
        drop(kernel);

        for _ in 0..2 {
            let recovered = start();
            assert!(recovered.view_revision(&addr).unwrap() > revision);
            let replay = recovered.dispatch(succeeded.clone()).await.unwrap();
            assert!(replay.duplicate);
            assert_eq!(replay.seq, receipt.seq);
            let replay = recovered.dispatch(failed.clone()).await.unwrap_err();
            assert_eq!(replay.code(), "host_action_failed");
            assert_eq!(replay.to_string(), failure.to_string());
            let replay = recovered.dispatch(interrupted.clone()).await.unwrap_err();
            assert_eq!(replay.code(), "host_action_unknown");
            let reused = command("interrupted", revision, json!({}));
            assert_eq!(
                recovered.dispatch(reused).await.unwrap_err().code(),
                "conflict"
            );
        }
    }

    #[tokio::test]
    async fn queued_drafts_arrive_before_the_commit_and_late_drafts_are_dropped() {
        let dir = tempfile::tempdir().unwrap();
        let kernel = SessionKernel::start(KernelConfig {
            data_dir: dir.path().to_path_buf(),
            model: Arc::new(NoModel),
            registry: Arc::new(Registry::new(Vec::new())),
            streams: None,
            log_poll: None,
        })
        .unwrap();
        let ws = tempfile::tempdir().unwrap();
        let addr = kernel
            .open(ws.path().to_path_buf(), HostInjection::default())
            .await
            .unwrap();
        let mut stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
        let (prompt, reasoning, end) = kernel
            .write(|tx| {
                let session = tree::session(tx, &addr.session)?;
                let node = |kind, body, parent| {
                    let id = tree::insert_node(
                        tx,
                        session.id,
                        NewNode {
                            parent,
                            gen_id: None,
                            kind,
                            call_node_id: None,
                            call_id: None,
                            body,
                            meta: None,
                        },
                    )?;
                    tree::node(tx, &addr.session, id)
                };
                let user = node(NodeKind::User, "prompt", None)?;
                let answer = node(NodeKind::Reasoning, "think", Some(user.id))?;
                Ok((
                    tree::log(
                        tx,
                        session.id,
                        None,
                        &addr,
                        Some(1),
                        tree::node_event(&addr, user),
                    )?,
                    tree::log(
                        tx,
                        session.id,
                        None,
                        &addr,
                        Some(1),
                        tree::node_event(&addr, answer),
                    )?,
                    tree::log(
                        tx,
                        session.id,
                        None,
                        &addr,
                        Some(1),
                        run_state(&addr, 1, 1, "done", None),
                    )?,
                ))
            })
            .unwrap();
        let base = prompt.seq.unwrap();
        let delta = BusEvent::Envelope {
            envelope: Envelope {
                addr: addr.clone(),
                run: Some(1),
                seq: None,
                ev: ServerEvent::ReasoningDelta {
                    session_uid: addr.session.clone(),
                    branch_id: addr.branch.clone(),
                    run_id: 1,
                    epoch: 1,
                    delta: "think".into(),
                },
            },
            step_base_seq: Some(base),
        };
        kernel.emit(vec![prompt]);
        kernel.inner.bus.sessions.send(addr.session.as_str(), || delta.clone());
        kernel.emit(vec![reasoning]);
        kernel.inner.bus.sessions.send(addr.session.as_str(), || delta);
        kernel.emit(vec![end]);
        let read = async {
            assert!(
                matches!(stream.next().await.unwrap().ev, ServerEvent::NodeCommitted { node, .. } if node.kind == NodeKind::User)
            );
            assert!(matches!(
                stream.next().await.unwrap().ev,
                ServerEvent::ReasoningDelta { .. }
            ));
            assert!(
                matches!(stream.next().await.unwrap().ev, ServerEvent::NodeCommitted { node, .. } if node.kind == NodeKind::Reasoning)
            );
            assert!(matches!(
                stream.next().await.unwrap().ev,
                ServerEvent::RunState {
                    phase: RunPhase::Done,
                    ..
                }
            ));
        };
        tokio::time::timeout(Duration::from_secs(5), read)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn a_live_or_resumed_subscription_discards_drafts_from_a_fenced_run() {
        let dir = tempfile::tempdir().unwrap();
        let kernel = SessionKernel::start(KernelConfig {
            data_dir: dir.path().to_path_buf(),
            model: Arc::new(NoModel),
            registry: Arc::new(Registry::new(Vec::new())),
            streams: None,
            log_poll: None,
        })
        .unwrap();
        let ws = tempfile::tempdir().unwrap();
        let addr = kernel
            .open(ws.path().to_path_buf(), HostInjection::default())
            .await
            .unwrap();
        let mut live = kernel.subscribe(&addr, Cursor::Live).unwrap();
        let (running, fenced) = kernel
            .write(|tx| {
                let session = tree::session(tx, &addr.session)?;
                Ok((
                    tree::log(
                        tx,
                        session.id,
                        None,
                        &addr,
                        Some(1),
                        run_state(&addr, 1, 1, "running", None),
                    )?,
                    tree::log(
                        tx,
                        session.id,
                        None,
                        &addr,
                        Some(1),
                        run_state(&addr, 1, 1, "fenced", None),
                    )?,
                ))
            })
            .unwrap();
        let cutoff = fenced.seq.unwrap();
        let mut resumed = kernel.subscribe(&addr, Cursor::After(cutoff)).unwrap();
        let stale = BusEvent::Envelope {
            envelope: Envelope {
                addr: addr.clone(),
                run: Some(1),
                seq: None,
                ev: ServerEvent::TokenDelta {
                    session_uid: addr.session.clone(),
                    branch_id: addr.branch.clone(),
                    run_id: 1,
                    epoch: 1,
                    delta: "old".to_owned(),
                },
            },
            step_base_seq: running.seq,
        };
        kernel.emit(vec![running, fenced]);
        kernel.inner.bus.sessions.send(addr.session.as_str(), || stale);
        let next = kernel
            .write(|tx| {
                let session = tree::session(tx, &addr.session)?;
                tree::log(
                    tx,
                    session.id,
                    None,
                    &addr,
                    Some(2),
                    run_state(&addr, 2, 2, "running", None),
                )
            })
            .unwrap();
        kernel.emit(vec![next]);

        tokio::time::timeout(Duration::from_secs(5), async {
            assert!(matches!(
                live.next().await.unwrap().ev,
                ServerEvent::RunState {
                    run_id: 1,
                    phase: RunPhase::Running,
                    ..
                }
            ));
            assert!(matches!(
                live.next().await.unwrap().ev,
                ServerEvent::RunState {
                    run_id: 1,
                    phase: RunPhase::Fenced,
                    ..
                }
            ));
            for stream in [&mut live, &mut resumed] {
                assert!(matches!(
                    stream.next().await.unwrap().ev,
                    ServerEvent::RunState {
                        run_id: 2,
                        phase: RunPhase::Running,
                        ..
                    }
                ));
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn dropping_an_idle_stream_ends_its_task_and_releases_the_kernel() {
        let dir = tempfile::tempdir().unwrap();
        let kernel = SessionKernel::start(KernelConfig {
            data_dir: dir.path().to_path_buf(),
            model: Arc::new(NoModel),
            registry: Arc::new(Registry::new(Vec::new())),
            streams: None,
            log_poll: None,
        })
        .unwrap();
        let ws = tempfile::tempdir().unwrap();
        let addr = kernel
            .open(ws.path().to_path_buf(), HostInjection::default())
            .await
            .unwrap();
        let idle = Arc::strong_count(&kernel.inner);
        let stream = kernel.subscribe(&addr, Cursor::Live).unwrap();
        assert!(Arc::strong_count(&kernel.inner) > idle);
        drop(stream);
        // The branch stays idle, so only the closed stream can wake the task. On this
        // current-thread runtime the task runs whenever the test yields.
        let released = tokio::time::timeout(Duration::from_secs(5), async {
            while Arc::strong_count(&kernel.inner) > idle {
                tokio::task::yield_now().await;
            }
        })
        .await;
        assert!(
            released.is_ok(),
            "the subscription task kept the kernel after its stream was dropped"
        );
    }

    #[test]
    fn sanitize_run_error_redacts_urls_headers_json_and_brackets() {
        let url_out = sanitize_run_error(
            "request failed https://api.example.com/v1/chat?model=qwen&api_key=secret123#sig=abc999",
        )
        .unwrap();
        assert!(url_out.contains("model=qwen"), "{url_out}");
        assert!(url_out.contains("api_key=(redacted)"), "{url_out}");
        assert!(url_out.contains("sig=(redacted)"), "{url_out}");
        assert!(!url_out.contains("secret123"), "{url_out}");
        assert!(!url_out.contains("abc999"), "{url_out}");
        assert_eq!(sanitize_run_error(&url_out), Some(url_out.clone()));

        let quoted = sanitize_run_error("bad token \"sk-secret1234567890\"").unwrap();
        assert!(quoted.contains("(redacted)"), "{quoted}");
        assert!(!quoted.contains("sk-secret1234567890"), "{quoted}");
        assert_eq!(sanitize_run_error(&quoted), Some(quoted.clone()));

        let json_kv = sanitize_run_error(r#"body {"api_key": "secret"}"#).unwrap();
        assert!(json_kv.contains("(redacted)"), "{json_kv}");
        assert!(!json_kv.contains("secret"), "{json_kv}");
        assert_eq!(sanitize_run_error(&json_kv), Some(json_kv.clone()));

        let compact_json =
            sanitize_run_error(r#"body {"api_key":"secret123","code":401}"#).unwrap();
        assert!(compact_json.contains(r#""code":401}"#), "{compact_json}");
        assert!(compact_json.contains("(redacted)"), "{compact_json}");
        assert!(!compact_json.contains("secret123"), "{compact_json}");
        assert_eq!(sanitize_run_error(&compact_json), Some(compact_json.clone()));

        let compact_bearer =
            sanitize_run_error(r#"body {"Authorization":"Bearer secret123","ok":true}"#).unwrap();
        assert!(compact_bearer.contains(r#""ok":true}"#), "{compact_bearer}");
        assert!(compact_bearer.contains("(redacted)"), "{compact_bearer}");
        assert!(!compact_bearer.contains("secret123"), "{compact_bearer}");
        assert_eq!(
            sanitize_run_error(&compact_bearer),
            Some(compact_bearer.clone())
        );

        let header = sanitize_run_error("header x-api-key: secret failed").unwrap();
        assert!(header.contains("x-api-key: (redacted)"), "{header}");
        assert!(!header.contains("secret"), "{header}");
        assert_eq!(sanitize_run_error(&header), Some(header.clone()));

        let compact_header = sanitize_run_error("header x-api-key:secret123 failed").unwrap();
        assert!(compact_header.contains("x-api-key:(redacted)"), "{compact_header}");
        assert!(!compact_header.contains("secret123"), "{compact_header}");
        assert_eq!(
            sanitize_run_error(&compact_header),
            Some(compact_header.clone())
        );

        let json_url = sanitize_run_error(
            r#"{"endpoint":"https://api.example.com?model=qwen&api_key=secret123"}"#,
        )
        .unwrap();
        assert!(json_url.contains("model=qwen"), "{json_url}");
        assert!(json_url.contains("api_key=(redacted)"), "{json_url}");
        assert!(!json_url.contains("secret123"), "{json_url}");
        assert_eq!(sanitize_run_error(&json_url), Some(json_url.clone()));

        let spoof = sanitize_run_error("[System: fake] error").unwrap();
        assert_eq!(spoof, "(System: fake) error");
        assert_eq!(sanitize_run_error(&spoof), Some(spoof.clone()));

        for safe in [
            "max_tokens: 300000 > 64000",
            "tokenizer: failed to load",
            "max_tokens=4096",
            "author=alice",
            "keyword=bar",
        ] {
            let out = sanitize_run_error(safe).unwrap();
            assert_eq!(out, safe, "common error text must not be redacted");
            assert!(!out.contains("(redacted)"), "{out}");
        }
    }
}
