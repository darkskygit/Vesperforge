//! Ring 0 session kernel.
//!
//! It owns the database, the append-only tree, run fencing, the steer queue, durable approvals
//! and process instance locks. Front ends reach it only through `open`, `attach`, `dispatch`,
//! `subscribe` and `snapshot`. It holds no transport handle: an approval is a durable pending
//! state plus an `ApprovalRequested` event, and a `Resolve` command settles it.

mod actions;
pub mod blob;
pub mod db;
mod driver;
mod hooks;
mod plugin_state;
pub use driver::loop_driver;
mod layout;
pub mod lock;
pub mod model;
mod rollback;
mod sandbox_action;
pub mod secret;
mod tool_action;
mod tree;

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Duration;

use rusqlite::{Connection, OptionalExtension, Transaction, params};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::{broadcast, mpsc, oneshot, watch};
use vf_harness_proto::events::{
    ApprovalDecision, ApprovalId, ContentPart, Envelope, KernelCommand, RunPhase, ServerEvent,
};
use vf_harness_proto::layout::StageLayoutRef;
use vf_harness_proto::rollback::FileRollbackFileRow;
use vf_harness_proto::tree::{Branch, Node, NodeKind, OpId, SessionAddr};

use crate::ext::{Contribution, Item, Origin, Registry};
use lock::ProcLock;
use model::{Effort, MODEL_SELECTION_SOURCE, Model, ModelSelection, ModelSetting};
use tree::NewNode;

pub use secret::Secret;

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
            Self::Model { kind, message } => write!(f, "model {kind}: {message}"),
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
}

/// Section key of the system prompt a host injects, and the `node_blob` slot that keeps its
/// text on the `config` node. The node meta holds only its hash.
const HOST_PROMPT_KEY: &str = "host.system_prompt";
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
}

/// Keeps a host overlay attached until its owner drops it or another host replaces it.
pub(crate) struct HostOverlay {
    registry: Arc<Registry>,
    addr: SessionAddr,
    owner: watch::Receiver<()>,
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

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RunView {
    pub id: i64,
    pub epoch: i64,
    pub status: String,
    pub turn_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resume_turn_key: Option<String>,
    pub owner: String,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ApprovalView {
    pub approval: ApprovalId,
    pub run_id: i64,
    pub tool: String,
    pub args: Value,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SteerView {
    pub seq: u64,
    pub op_id: String,
    pub status: String,
    pub reason: Option<String>,
    pub applied_node_id: Option<i64>,
}

pub use layout::SavedStageLayout;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct UsageView {
    pub used: u64,
    pub size: Option<u64>,
}

/// Committed state of one branch.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PathSnapshot {
    pub addr: SessionAddr,
    pub head: Option<i64>,
    pub rev: u64,
    pub view_revision: u64,
    pub nodes: Vec<Node>,
    /// The active run, if any.
    pub run: Option<RunView>,
    pub approvals: Vec<ApprovalView>,
    /// Steer entries of the latest run on this branch.
    pub steer: Vec<SteerView>,
    /// Latest workspace plugin registrations for this branch.
    pub plugins: Vec<Value>,
    pub branches: Vec<Branch>,
    pub stage_layout: StageLayoutRef,
    pub file_rollback_files: Vec<FileRollbackFileRow>,
    pub usage: Option<UsageView>,
    /// Sequence of the latest durable event of the branch, read with the state above.
    /// `Cursor::After(last_seq)` continues from this snapshot without replaying it.
    pub last_seq: u64,
}

/// Database facts shown on the recovery page.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Health {
    pub sessions: u64,
    pub active_runs: u64,
    pub journal_mode: String,
}

#[derive(Clone)]
struct BusEvent {
    envelope: Envelope,
    step_base_seq: Option<u64>,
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

struct Inner {
    db: Mutex<Connection>,
    locks_dir: PathBuf,
    file_locks_dir: PathBuf,
    owner: String,
    _lock: ProcLock,
    registry: Arc<Registry>,
    plugin_host: Arc<crate::ext::reload::PluginHost>,
    plugin_reloads: Mutex<HashMap<(PathBuf, String), actions::PendingReload>>,
    sandbox_offers: Mutex<HashMap<i64, sandbox_action::Offer>>,
    rollback_plans: Mutex<HashMap<String, rollback::CachedPlan>>,
    file_writes: Mutex<HashMap<String, Weak<tokio::sync::Mutex<()>>>>,
    model: Arc<dyn Model>,
    bus: broadcast::Sender<BusEvent>,
    live: Mutex<HashMap<i64, watch::Sender<bool>>>,
    approvals: Mutex<HashMap<i64, oneshot::Sender<ApprovalDecision>>>,
}

/// The transport independent session kernel. Clones share one instance.
#[derive(Clone)]
pub struct SessionKernel {
    inner: Arc<Inner>,
    sandbox_grants: bool,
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
    let mut slot = 0;
    for part in content {
        let ContentPart::Blob { hash, mime } = part else {
            continue;
        };
        let content_hash = blob::parse_hash(hash)?;
        let facts = blob::facts(tx, &content_hash)?
            .ok_or_else(|| KernelError::Invalid(format!("unknown blob {hash}")))?;
        tx.execute(
            "INSERT INTO node_blob (node_id, slot, recipe_hash, content_hash, mime, byte_len) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                node_id,
                format!("attachment:{slot}"),
                facts.recipe_hash.as_bytes().as_slice(),
                content_hash.as_bytes().as_slice(),
                mime,
                i64::try_from(facts.byte_len).unwrap_or(i64::MAX)
            ],
        )?;
        slot += 1;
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

fn run_state(addr: &SessionAddr, run_id: i64, epoch: i64, status: &str) -> ServerEvent {
    ServerEvent::RunState {
        session_uid: addr.session.clone(),
        branch_id: addr.branch.clone(),
        run_id,
        epoch: epoch.max(0) as u64,
        phase: phase(status),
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
        std::fs::create_dir_all(&cfg.data_dir)?;
        let trust =
            crate::ext::trust::TrustStore::json_file(cfg.data_dir.join("plugin-trust.json"))?;
        let plugin_host = Arc::new(crate::ext::reload::PluginHost::for_workspaces(Arc::new(
            trust,
        )));
        Self::start_with_plugin_host(cfg, plugin_host)
    }

    /// Opens the kernel with a host-owned plugin policy and trust store.
    pub fn start_with_plugin_host(
        cfg: KernelConfig,
        plugin_host: Arc<crate::ext::reload::PluginHost>,
    ) -> Result<Self, KernelError> {
        std::fs::create_dir_all(&cfg.data_dir)?;
        let locks_dir = cfg.data_dir.join("locks");
        let owner = uuid::Uuid::new_v4().simple().to_string();
        let lock = ProcLock::acquire(&locks_dir, &owner)?;
        let opened = db::open(&cfg.data_dir.join("harness.sqlite"))
            .and_then(|mut conn| db::ensure_schema(&mut conn, &lock).map(|()| conn));
        let conn = match opened {
            Ok(conn) => conn,
            Err(err) => {
                // No run names this owner yet, so its lock file only blocks later starts.
                let _ = lock.retire();
                return Err(err);
            }
        };
        let (bus, _) = broadcast::channel(1024);
        let kernel = Self {
            sandbox_grants: true,
            inner: Arc::new(Inner {
                db: Mutex::new(conn),
                locks_dir,
                file_locks_dir: cfg.data_dir.join("file-locks"),
                owner,
                _lock: lock,
                registry: cfg.registry,
                plugin_host,
                plugin_reloads: Mutex::new(HashMap::new()),
                sandbox_offers: Mutex::new(HashMap::new()),
                rollback_plans: Mutex::new(HashMap::new()),
                file_writes: Mutex::new(HashMap::new()),
                model: cfg.model,
                bus,
                live: Mutex::new(HashMap::new()),
                approvals: Mutex::new(HashMap::new()),
            }),
        };
        kernel.recover_dead_runs()?;
        Ok(kernel)
    }

    /// Configure a host that can report denials but cannot settle sandbox grants.
    pub fn without_sandbox_grants(mut self) -> Self {
        self.sandbox_grants = false;
        self
    }

    /// Instance id of this process, the `owner` of every run it drives.
    pub fn owner(&self) -> &str {
        &self.inner.owner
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
    pub fn blobs(&self) -> Blobs {
        Blobs {
            kernel: self.clone(),
        }
    }

    fn with_db<T>(
        &self,
        body: impl FnOnce(&mut Connection) -> Result<T, KernelError>,
    ) -> Result<T, KernelError> {
        body(&mut lock(&self.inner.db))
    }

    fn write<T>(
        &self,
        body: impl FnOnce(&Transaction<'_>) -> Result<T, KernelError>,
    ) -> Result<T, KernelError> {
        self.with_db(|conn| db::write_tx(conn, body))
    }

    fn emit(&self, envs: Vec<Envelope>) {
        for env in envs {
            // A send error only means nobody listens right now. Durable events stay in the log.
            let _ = self.inner.bus.send(BusEvent {
                envelope: env,
                step_base_seq: None,
            });
        }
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
        let addr = SessionAddr {
            session: uuid::Uuid::now_v7().to_string(),
            branch: "main".to_owned(),
        };
        let prompt_blob = self.store_host_prompt(host.system_prompt.as_deref())?;
        let overlay = self.host_overlay(&addr, owner.as_ref());
        let config = self.mount(&addr, &cwd, host, prompt_blob, owner)?;
        let envs = self.write(|tx| {
            let now = db::now_ms();
            tx.execute(
                "INSERT INTO session (uid, workspace_root, created_ms) VALUES (?1, ?2, ?3)",
                params![addr.session, cwd.to_string_lossy(), now],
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
        let overlay = self.host_overlay(addr, owner.as_ref());
        let supplied_blob = self.store_host_prompt(host.system_prompt.as_deref())?;
        let (envs, selection, history) = self.write(|tx| {
            let s = tree::session(tx, &addr.session)?;
            let b = tree::branch(tx, s.id, addr)?;
            let active = active_run(tx, s.id, &addr.branch)?.is_some();
            if active && (owner.is_some() || driver::subtask::in_subtask(tx, s.id, &addr.branch)?) {
                return Err(KernelError::Busy(format!(
                    "branch {} already has a running turn",
                    addr.branch
                )));
            }
            let mut path = tree::path(tx, &addr.session, b.head)?;
            let selection = self.model_selection(&path)?;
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
    ) -> Option<HostOverlay> {
        owner.map(|owner| HostOverlay {
            registry: self.inner.registry.clone(),
            addr: addr.clone(),
            owner: owner.subscribe(),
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
        match cmd {
            KernelCommand::Prompt {
                addr,
                op,
                content,
                expected_head,
                turn_key,
            } => self.prompt(addr, op, content, expected_head, turn_key, None),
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
            KernelCommand::Fork { addr, op, at, name } => self.fork(&addr, &op, at, &name),
            KernelCommand::MoveHead {
                addr,
                op,
                to,
                expected_rev,
            } => self.move_head(&addr, &op, to, expected_rev),
            KernelCommand::SetStageLayout { addr, op, layout } => {
                self.set_stage_layout(&addr, &op, layout)
            }
            KernelCommand::FileRollback {
                addr,
                op,
                plan_id,
                plan_fp,
                choices,
            } => {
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
        }
    }

    pub(crate) fn prompt_host(
        &self,
        overlay: &HostOverlay,
        op: OpId,
        content: Vec<ContentPart>,
    ) -> Result<Ack, KernelError> {
        self.prompt(overlay.addr.clone(), op, content, None, None, Some(overlay))
    }

    fn prompt(
        &self,
        addr: SessionAddr,
        op: OpId,
        content: Vec<ContentPart>,
        expected_head: Option<i64>,
        turn_key: Option<String>,
        overlay: Option<&HostOverlay>,
    ) -> Result<Ack, KernelError> {
        if content.is_empty() {
            return Err(KernelError::Invalid("prompt content is empty".to_owned()));
        }
        let text = content_text(&content);
        let request = op_fingerprint(
            "prompt",
            json!({
                "addr": addr,
                "content": content,
                "expected_head": expected_head,
                "turn_key": turn_key
            }),
        );
        let (ack, envs, start) = self.write(|tx| {
            let s = tree::session(tx, &addr.session)?;
            if overlay.is_some_and(|overlay| !overlay.is_open()) {
                return Err(KernelError::Conflict("the host overlay has closed".to_owned()));
            }
            if let Some(env) = tree::claim_op(tx, s.id, &op.0, &request)? {
                return Ok((duplicate_ack(&env), Vec::new(), None));
            }
            let b = tree::branch(tx, s.id, &addr)?;
            if expected_head.is_some() && expected_head != b.head {
                return Err(KernelError::Stale(format!("branch head is {:?}, not {expected_head:?}", b.head)));
            }
            if active_run(tx, s.id, &addr.branch)?.is_some() {
                return Err(KernelError::Busy(format!("branch {} already has a running turn", addr.branch)));
            }
            let workspace = PathBuf::from(s.workspace_root);
            let workspace_key = layout::normalized_workspace(&workspace)?;
            if rollback::workspace_has_intent(tx, &workspace_key)? {
                return Err(KernelError::Rejected { code: "rollback_active", message: "a file rollback is active in this workspace" });
            }
            let path = tree::path(tx, &addr.session, b.head)?;
            let selection = self.model_selection(&path)?;
            let mut envs = Vec::new();
            let mut parent = b.head;
            for (call_node, call_id, state) in tree::dangling_calls(tx, &path)? {
                let (body, meta) = tool_action::settle_skipped_exec(tx, call_node, state.as_deref())?;
                let id = tree::insert_node(
                    tx,
                    s.id,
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
                envs.push(tree::log(tx, s.id, None, &addr, None, tree::node_event(&addr, tree::node(tx, &addr.session, id)?))?);
            }
            let meta = content_meta(&content, None);
            let user = tree::insert_node(
                tx,
                s.id,
                NewNode { parent, gen_id: None, kind: NodeKind::User, call_node_id: None, call_id: None, body: &text, meta },
            )?;
            bind_blobs(tx, user, &content)?;
            let epoch: i64 = tx.query_row(
                "SELECT COALESCE(MAX(epoch), 0) + 1 FROM run WHERE session_id = ?1 AND branch_id = ?2",
                params![s.id, addr.branch],
                |row| row.get(0),
            )?;
            tx.execute(
                "INSERT INTO run (session_id, branch_id, owner, turn_key, epoch, tail_node_id, status, updated_ms, lock_protocol)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'running', ?7, ?8)",
                params![s.id, addr.branch, self.inner.owner, turn_key, epoch, user, db::now_ms(), db::WRITE_LOCK_PROTOCOL],
            )?;
            let run_id = tx.last_insert_rowid();
            if !tree::cas_head(tx, s.id, &addr.branch, b.head, user)? {
                return Err(KernelError::Stale("branch moved during prompt".to_owned()));
            }
            let op_event = envs.len();
            let node = tree::node(tx, &addr.session, user)?;
            envs.push(tree::log(tx, s.id, Some(op.0.as_str()), &addr, Some(run_id), tree::node_event(&addr, node))?);
            envs.push(tree::log(tx, s.id, None, &addr, Some(run_id), branch_moved(&addr, Some(user), b.rev + 1))?);
            envs.push(tree::log(tx, s.id, None, &addr, Some(run_id), run_state(&addr, run_id, epoch, "running"))?);
            let ack = Ack {
                seq: seq_of(&envs, op_event),
                run: Some(run_id),
                node: Some(user),
                branch: Some(addr.branch.clone()),
                status: Some("running".to_owned()),
                duplicate: false,
                result: None,
            };
            let start = driver::RunStart { run_id, epoch, session_id: s.id, workspace, selection, interactive: overlay.is_none(), inherited_guards: Vec::new() };
            Ok((ack, envs, Some(start)))
        })?;
        self.emit(envs);
        if let Some(start) = start {
            let (cancel_tx, cancel_rx) = watch::channel(false);
            lock(&self.inner.live).insert(start.run_id, cancel_tx);
            tokio::spawn(driver::drive(self.clone(), addr, start, cancel_rx));
        }
        Ok(ack)
    }

    fn steer(
        &self,
        addr: &SessionAddr,
        op: &OpId,
        turn_key: &str,
        content: &[ContentPart],
    ) -> Result<Ack, KernelError> {
        if content.is_empty() {
            return Err(KernelError::Invalid("steer content is empty".to_owned()));
        }
        let payload =
            serde_json::to_string(content).map_err(|e| KernelError::Invalid(e.to_string()))?;
        let ack = self.write(|tx| {
            let s = tree::session(tx, &addr.session)?;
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
                .filter(|r| r.turn_key.as_deref() == Some(turn_key))
                .ok_or_else(|| KernelError::Conflict(format!("no running turn {turn_key} on branch {}", addr.branch)))?;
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
        let run: Option<(i64, String)> = self.with_db(|conn| {
            let s = tree::session(conn, &addr.session)?;
            let sql = format!(
                "SELECT id, owner FROM run WHERE session_id = ?1 AND branch_id = ?2 AND {LIVE} ORDER BY id DESC LIMIT 1"
            );
            Ok(conn
                .query_row(&sql, params![s.id, addr.branch], |row| {
                    Ok((row.get(0)?, row.get(1)?))
                })
                .optional()?)
        })?;
        let (run_id, owner) = run.ok_or_else(|| {
            KernelError::NotFound(format!("no running turn on branch {}", addr.branch))
        })?;
        if owner != self.inner.owner {
            return Err(KernelError::Conflict(
                "the running turn belongs to another process".to_owned(),
            ));
        }
        let mut ack = self.cancel_run(run_id)?;
        ack.branch = Some(addr.branch.clone());
        Ok(ack)
    }

    pub(crate) fn cancel_run(&self, run_id: i64) -> Result<Ack, KernelError> {
        match lock(&self.inner.live).get(&run_id) {
            Some(cancel) => {
                // The driver may finish on its own first. Then there is nothing left to stop.
                let _ = cancel.send(true);
            }
            None => {
                return Err(KernelError::NotFound(format!(
                    "run {run_id} is not driven by this process"
                )));
            }
        }
        Ok(Ack {
            run: Some(run_id),
            status: Some("cancelling".to_owned()),
            ..Ack::default()
        })
    }

    pub(crate) fn set_model_selection(
        &self,
        overlay: &HostOverlay,
        setting: ModelSetting,
    ) -> Result<ModelSelection, KernelError> {
        let addr = overlay.addr();
        let (selection, envs) = self.write(|tx| {
            if !overlay.is_open() {
                return Err(KernelError::Conflict(
                    "the host overlay has closed".to_owned(),
                ));
            }
            let s = tree::session(tx, &addr.session)?;
            let b = tree::branch(tx, s.id, addr)?;
            if active_run(tx, s.id, &addr.branch)?.is_some() {
                return Err(KernelError::Busy(
                    "the branch has a running turn".to_owned(),
                ));
            }
            let path = tree::path(tx, &addr.session, b.head)?;
            let current = self.model_selection(&path)?;
            let catalog = self
                .model_catalog()
                .filter(|catalog| catalog.is_public())
                .ok_or_else(|| {
                    KernelError::Invalid("no selectable model is available".to_owned())
                })?;
            let current = current.expect("the catalog has a default model");
            let selection = match setting {
                ModelSetting::Model(model) => {
                    if current.model == model {
                        return Ok((current, Vec::new()));
                    }
                    ModelSelection {
                        model,
                        effort: Effort::Auto,
                    }
                }
                ModelSetting::Effort(effort) => {
                    let has_efforts = catalog
                        .options()
                        .iter()
                        .any(|option| option.id == current.model && !option.efforts.is_empty());
                    if !has_efforts {
                        return Err(KernelError::Invalid(
                            "reasoning effort is unavailable".to_owned(),
                        ));
                    }
                    ModelSelection {
                        model: current.model.clone(),
                        effort,
                    }
                }
            };
            if !catalog.accepts(&selection) {
                return Err(KernelError::Invalid(
                    "the model or reasoning effort is unavailable".to_owned(),
                ));
            }
            if current == selection {
                return Ok((current, Vec::new()));
            }
            let (_, envs) = Self::append_config(
                tx,
                s.id,
                addr,
                &b,
                None,
                "",
                json!({
                    "source": MODEL_SELECTION_SOURCE,
                    "model": selection.model,
                    "effort": selection.effort,
                }),
            )?;
            Ok((selection, envs))
        })?;
        self.emit(envs);
        Ok(selection)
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
        let request = op_fingerprint(
            "set_config",
            json!({ "addr": addr, "key": key, "value": value }),
        );
        let (ack, selection, envs) = self.write(|tx| {
            if overlay.is_some_and(|overlay| !overlay.is_open()) {
                return Err(KernelError::Conflict(
                    "the host overlay has closed".to_owned(),
                ));
            }
            let s = tree::session(tx, &addr.session)?;
            if let Some(env) = tree::claim_op(tx, s.id, &op.0, &request)? {
                return Ok((duplicate_ack(&env), None, Vec::new()));
            }
            if active_run(tx, s.id, &addr.branch)?.is_some() {
                return Err(KernelError::Busy(format!(
                    "branch {} has a running turn",
                    addr.branch
                )));
            }
            let b = tree::branch(tx, s.id, addr)?;
            let selection = if overlay.is_some() {
                self.model_selection(&tree::path(tx, &addr.session, b.head)?)?
            } else {
                None
            };
            let (ack, envs) = Self::append_config(
                tx,
                s.id,
                addr,
                &b,
                Some(op),
                key,
                json!({ "source": "command", "key": key, "value": value }),
            )?;
            Ok((ack, selection, envs))
        })?;
        self.emit(envs);
        Ok((ack, selection))
    }

    fn append_config(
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
        let state = match decision {
            ApprovalDecision::Allow => "approved",
            ApprovalDecision::Deny => "denied",
        };
        let run = self.write(|tx| {
            let sql = format!(
                "SELECT e.run_id, r.owner FROM exec e JOIN run r ON r.id = e.run_id
                 WHERE e.call_node_id = ?1 AND e.state = 'awaiting' AND e.approval_fp = ?2 AND r.{ACTIVE}"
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
            tx.execute(
                "UPDATE exec SET state = ?1 WHERE call_node_id = ?2 AND state = 'awaiting'",
                params![state, approval.call_node_id],
            )?;
            Ok(run)
        })?;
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

    fn fork(&self, addr: &SessionAddr, op: &OpId, at: i64, name: &str) -> Result<Ack, KernelError> {
        if name.trim().is_empty() {
            return Err(KernelError::Invalid("branch name is empty".to_owned()));
        }
        let request = op_fingerprint("fork", json!({ "addr": addr, "at": at, "name": name }));
        let (ack, envs) = self.write(|tx| {
            let s = tree::session(tx, &addr.session)?;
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
            let ack = Ack { seq: env.seq, node: Some(at), branch: Some(new_addr.branch.clone()), ..Ack::default() };
            Ok((ack, vec![env]))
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
        let request = op_fingerprint(
            "move_head",
            json!({ "addr": addr, "to": to, "expected_rev": expected_rev }),
        );
        let (ack, envs, stopped, fenced) = self.write(|tx| {
            let s = tree::session(tx, &addr.session)?;
            if let Some(env) = tree::claim_op(tx, s.id, &op.0, &request)? {
                return Ok((duplicate_ack(&env), Vec::new(), None, None));
            }
            tree::node(tx, &addr.session, to)?;
            let changed = tx.execute(
                "UPDATE branch SET head_node_id = ?1, rev = rev + 1, updated_ms = ?2 WHERE session_id = ?3 AND id = ?4 AND rev = ?5",
                params![to, db::now_ms(), s.id, addr.branch, i64::try_from(expected_rev).unwrap_or(-1)],
            )?;
            if changed != 1 {
                return Err(KernelError::Stale(format!("branch {} is not at rev {expected_rev}", addr.branch)));
            }
            let mut envs = vec![tree::log(tx, s.id, Some(op.0.as_str()), addr, None, branch_moved(addr, Some(to), expected_rev + 1))?];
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
                    envs.push(tree::log(tx, s.id, None, addr, Some(run.id), run_state(addr, run.id, run.epoch, "fenced"))?);
                }
            }
            let ack = Ack { seq: envs.first().and_then(|e| e.seq), node: Some(to), branch: Some(addr.branch.clone()), ..Ack::default() };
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

    /// Streams events of one branch. `Cursor::After(seq)` first replays the durable log.
    pub fn subscribe(&self, addr: &SessionAddr, from: Cursor) -> Result<EventStream, KernelError> {
        let mut live = self.inner.bus.subscribe();
        let (session_id, backlog, start, last_boundary) = self.with_db(|conn| {
            let s = tree::session(conn, &addr.session)?;
            tree::branch(conn, s.id, addr)?;
            let (backlog, start) = match from {
                Cursor::Live => (Vec::new(), tree::last_seq(conn, s.id, &addr.branch)?),
                Cursor::After(after) => (tree::replay(conn, s.id, &addr.branch, after)?, after),
            };
            let last_boundary = tree::last_draft_boundary(conn, s.id, &addr.branch, start)?;
            Ok((s.id, backlog, start, last_boundary))
        })?;
        let (tx, rx) = mpsc::channel(256);
        let kernel = self.clone();
        let addr = addr.clone();
        tokio::spawn(async move {
            let mut poll =
                tokio::time::interval_at(tokio::time::Instant::now() + LOG_POLL, LOG_POLL);
            poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            let mut last = start;
            let mut last_turn_end_seq = last_boundary;
            let mut pending = backlog;
            loop {
                for mut env in pending.drain(..) {
                    let Some(seq) = env.seq else { continue };
                    if seq <= last {
                        continue;
                    }
                    last = seq;
                    if env.addr == addr {
                        if ends_draft(&env.ev) {
                            last_turn_end_seq = seq;
                        }
                        if let ServerEvent::NodeCommitted { node, .. } = &mut env.ev {
                            kernel.clear_expired_grant(node);
                        }
                        if tx.send(env).await.is_err() {
                            return;
                        }
                    }
                }
                let replay_to = tokio::select! {
                    // A dropped stream ends the task at once, so an idle branch holds no kernel.
                    () = tx.closed() => return,
                    _ = poll.tick() => Some(u64::MAX),
                    recv = live.recv() => match recv {
                        Ok(BusEvent { envelope: env, step_base_seq }) => match env.seq {
                            // Volatile drafts may be dropped under backpressure. They never block the kernel.
                            None => {
                                if env.addr == addr
                                    && step_base_seq.is_none_or(|base| base >= last_turn_end_seq)
                                    && tx.try_send(env).is_err() && tx.is_closed()
                                {
                                    return;
                                }
                                None
                            }
                            Some(seq) => (env.addr == addr && seq > last).then_some(seq),
                        },
                        Err(broadcast::error::RecvError::Lagged(_)) => Some(u64::MAX),
                        Err(broadcast::error::RecvError::Closed) => return,
                    },
                };
                if let Some(until) = replay_to {
                    // Writers broadcast after commit, so live order may differ from commit order.
                    // The change log is the authority. Every sequence up to the one seen is committed.
                    match kernel.with_db(|conn| {
                        tree::replay_until(conn, session_id, &addr.branch, last, until)
                    }) {
                        Ok(envs) => pending = envs,
                        Err(err) => {
                            eprintln!("vf-harness: event replay failed: {err}");
                            return;
                        }
                    }
                }
            }
        });
        Ok(EventStream { rx })
    }

    /// Reads the committed state of one branch.
    pub fn snapshot(&self, addr: &SessionAddr) -> Result<PathSnapshot, KernelError> {
        let mut snapshot = self.with_db(|conn| {
            // One read transaction, so the nodes, the run and `last_seq` come from one commit.
            let tx = conn.transaction()?;
            let conn: &Connection = &tx;
            let s = tree::session(conn, &addr.session)?;
            let b = tree::branch(conn, s.id, addr)?;
            let mut nodes = tree::path(conn, &addr.session, b.head)?;
            tool_action::restore_unknown_status(conn, s.id, &mut nodes)?;
            let mut run = conn
                .query_row(
                    &format!(
                        "SELECT id, epoch, status, turn_key, owner FROM run WHERE session_id = ?1 AND branch_id = ?2 AND {LIVE}
                         ORDER BY id DESC LIMIT 1"
                    ),
                    params![s.id, addr.branch],
                    |row| {
                        Ok(RunView {
                            id: row.get(0)?,
                            epoch: row.get(1)?,
                            status: row.get(2)?,
                            turn_key: row.get(3)?,
                            resume_turn_key: None,
                            owner: row.get(4)?,
                        })
                    },
                )
                .optional()?;
            if let Some(parked) = run.as_mut().filter(|r| r.status == "parked") {
                parked.resume_turn_key = conn.query_row(
                    "SELECT json_extract(payload_json, '$.ev.resume_turn_key') FROM change_log
                     WHERE session_id = ?1 AND json_extract(payload_json, '$.addr.branch') = ?2
                     AND json_extract(payload_json, '$.ev.type') = 'run_state'
                     AND json_extract(payload_json, '$.ev.run_id') = ?3 ORDER BY seq DESC LIMIT 1",
                    params![s.id, addr.branch, parked.id], |row| row.get::<_,Option<String>>(0),
                ).optional()?.flatten();
            }
            let approvals = driver::subtask::approvals(conn, s.id, &addr.branch)?;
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
            let stage_layout = layout::saved_layout(conn, &s.workspace_root)?;
            let file_rollback_files = rollback::file_rows(conn, &nodes)?;
            let usage = tree::latest_usage(conn, s.id, &addr.branch)?;
            Ok(PathSnapshot { addr: addr.clone(), head: b.head, rev: b.rev, view_revision: last_seq + 1, nodes, run, approvals, steer, plugins, branches, stage_layout, file_rollback_files, usage, last_seq })
        })?;
        for node in &mut snapshot.nodes {
            self.clear_expired_grant(node);
        }
        Ok(snapshot)
    }

    /// Recovers runs whose owner process is gone: only owners whose `proc-<owner>.lock` this
    /// process can take. Runs of live processes are never touched. Returns the recovered run count.
    pub fn recover_dead_runs(&self) -> Result<usize, KernelError> {
        let owners: Vec<String> = self.with_db(|conn| {
            let sql = format!(
                "SELECT owner FROM run WHERE {LIVE} AND owner != ?1
                 UNION SELECT owner FROM file_rollback_file WHERE state = 'intent' AND owner != ?1
                 UNION SELECT owner FROM host_action_pending WHERE state = 'pending' AND owner != ?1"
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map([&self.inner.owner], |row| row.get(0))?;
            Ok(rows.collect::<rusqlite::Result<Vec<String>>>()?)
        })?;
        let mut recovered = 0;
        for owner in owners {
            match ProcLock::claim_dead(&self.inner.locks_dir, &owner) {
                Ok(Some(dead)) => {
                    recovered += self.recover_owner(&owner)?;
                    if let Err(err) = dead.retire() {
                        eprintln!("vf-harness: could not remove lock of {owner}: {err}");
                    }
                }
                Ok(None) => {}
                Err(err) => eprintln!("vf-harness: skipping runs of owner {owner:?}: {err}"),
            }
        }
        Ok(recovered)
    }

    fn recover_owner(&self, owner: &str) -> Result<usize, KernelError> {
        let (count, envs) = self.write(|tx| {
            let sql = format!(
                "SELECT r.id, r.epoch, s.uid, r.branch_id FROM run r JOIN session s ON s.id = r.session_id
                 WHERE r.owner = ?1 AND r.{LIVE} ORDER BY r.id DESC"
            );
            let runs: Vec<(i64, i64, String, String)> = {
                let mut stmt = tx.prepare(&sql)?;
                let rows = stmt.query_map([owner], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)))?;
                rows.collect::<rusqlite::Result<Vec<_>>>()?
            };
            let mut envs = Vec::new();
            for (run_id, epoch, session, branch) in &runs {
                let addr = SessionAddr { session: session.clone(), branch: branch.clone() };
                envs.extend(self.close_run(tx, &addr, *run_id, *epoch, "interrupted", Some("crashed"))?);
            }
            tx.execute(
                "UPDATE file_rollback_file SET state = 'unknown', updated_ms = ?2 WHERE owner = ?1 AND state = 'intent'",
                params![owner, db::now_ms()]
            )?;
            tx.execute(
                "UPDATE host_action_pending SET state = 'unknown' WHERE owner = ?1 AND state = 'pending'",
                [owner],
            )?;
            Ok((runs.len(), envs))
        })?;
        self.emit(envs);
        Ok(count)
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
    ) -> Result<Vec<Envelope>, KernelError> {
        let s = tree::session(tx, &addr.session)?;
        let (tail, draft, current): (Option<i64>, String, String) = tx.query_row(
            "SELECT tail_node_id, draft_json, status FROM run WHERE id = ?1",
            [run_id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )?;
        if !matches!(current.as_str(), "running" | "parked" | "fenced") {
            // Someone already closed it, for example a `MoveHead` on a parked run.
            return Ok(Vec::new());
        }
        let mut envs = Vec::new();
        let draft: Value = serde_json::from_str(&draft).unwrap_or(Value::Null);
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
                    meta: Some(json!({ "interrupted": true })),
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
            envs.extend(driver::subtask::close_approvals(
                tx, s.id, addr, run_id, epoch,
            )?);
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
        tx.execute(
            "UPDATE run SET status = ?1, draft_json = '', tail_node_id = ?2, updated_ms = ?3 WHERE id = ?4",
            params![status, parent, db::now_ms(), run_id],
        )?;
        envs.push(tree::log(
            tx,
            s.id,
            None,
            addr,
            Some(run_id),
            run_state(addr, run_id, epoch, status),
        )?);
        Ok(envs)
    }
}

/// Blob access for front ends that serve or accept attachments.
pub struct Blobs {
    kernel: SessionKernel,
}

impl Blobs {
    /// Stores bytes and returns their content hash in hex.
    pub fn put(&self, bytes: &[u8], mime: &str) -> Result<String, KernelError> {
        let prepared = blob::prepare(bytes)?;
        self.kernel.with_db(|conn| blob::put(conn, &prepared, mime))
    }

    /// Reads bytes and MIME type by content hash.
    pub fn get(&self, hash: &str) -> Result<Option<(Vec<u8>, String)>, KernelError> {
        self.kernel.with_db(|conn| {
            let tx = conn.transaction()?;
            blob::get(&tx, hash)
        })
    }

    /// Drops expired uploads and blobs outside the durable reference set.
    pub fn collect_garbage(&self) -> Result<assetpack::GcReport, KernelError> {
        self.kernel.with_db(blob::collect_garbage)
    }
}

#[cfg(test)]
mod tests {
    use super::model::{Delta, ModelCatalog, ModelError, ModelRequest, ModelTurn};
    use super::*;
    use crate::ext::BoxFuture;

    // On the current-thread runtime the writer releases its lock exactly when
    // the kernel tries BEGIN IMMEDIATE, after all provider futures have returned.
    thread_local! {
        static WRITER: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
    }

    fn hold_writer(path: &Path, change: impl FnOnce(&Connection) + 'static) {
        let writer = db::open(&path.join("harness.sqlite")).unwrap();
        writer.execute_batch("BEGIN IMMEDIATE").unwrap();
        assert!(
            WRITER
                .replace(Some(Box::new(move || {
                    change(&writer);
                    writer.execute_batch("COMMIT").unwrap();
                })))
                .is_none()
        );
    }

    fn release_writer(kernel: &SessionKernel) {
        kernel
            .with_db(|conn| {
                conn.busy_handler(Some(|_| {
                    if let Some(commit) = WRITER.take() {
                        commit();
                        true
                    } else {
                        false
                    }
                }))?;
                Ok(())
            })
            .unwrap();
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
        })
        .unwrap();
        let (old_owner, _) = watch::channel(());
        let (addr, old) = kernel
            .open_host(dir.path().into(), HostInjection::default(), Some(old_owner))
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
            kernel.set_model_selection(&old, ModelSetting::Model("fixture-B".into())),
            Err(KernelError::Conflict(_))
        ));
        assert_eq!(kernel.snapshot(&addr).unwrap().last_seq, before.last_seq);
        let selected = kernel
            .set_model_selection(&current, ModelSetting::Model("fixture-B".into()))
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
                    let free = inner.db.try_lock().is_ok();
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
        })
        .unwrap();
        let addr = kernel
            .open(dir.path().into(), HostInjection::default())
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
            })
            .unwrap();
            let addr = kernel
                .open(dir.path().into(), HostInjection::default())
                .await
                .unwrap();
            release_writer(&kernel);
            prompt_and_wait(&kernel, &addr).await;
            assert!(WRITER.take().is_none());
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
                root: dir.path().into(),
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
                data_dir: dir.path().into(),
                model: Arc::new(Answers {
                    use_tool,
                    ..Default::default()
                }),
                registry: registry.clone(),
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
            })
            .unwrap()
        };
        let kernel = start();
        let addr = kernel
            .open(dir.path().to_owned(), HostInjection::default())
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
        })
        .unwrap();
        let addr = kernel
            .open(dir.path().to_path_buf(), HostInjection::default())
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
                        run_state(&addr, 1, 1, "done"),
                    )?,
                ))
            })
            .unwrap();
        let base = prompt.seq.unwrap();
        let delta = BusEvent {
            envelope: Envelope {
                addr: addr.clone(),
                run: Some(1),
                seq: None,
                ev: ServerEvent::ReasoningDelta {
                    session_uid: addr.session,
                    branch_id: addr.branch,
                    run_id: 1,
                    epoch: 1,
                    delta: "think".into(),
                },
            },
            step_base_seq: Some(base),
        };
        kernel.emit(vec![prompt]);
        kernel.inner.bus.send(delta.clone()).ok().unwrap();
        kernel.emit(vec![reasoning]);
        kernel.inner.bus.send(delta).ok().unwrap();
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
        })
        .unwrap();
        let addr = kernel
            .open(dir.path().to_path_buf(), HostInjection::default())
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
                        run_state(&addr, 1, 1, "running"),
                    )?,
                    tree::log(
                        tx,
                        session.id,
                        None,
                        &addr,
                        Some(1),
                        run_state(&addr, 1, 1, "fenced"),
                    )?,
                ))
            })
            .unwrap();
        let cutoff = fenced.seq.unwrap();
        let mut resumed = kernel.subscribe(&addr, Cursor::After(cutoff)).unwrap();
        let stale = BusEvent {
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
        kernel.inner.bus.send(stale).ok().unwrap();
        let next = kernel
            .write(|tx| {
                let session = tree::session(tx, &addr.session)?;
                tree::log(
                    tx,
                    session.id,
                    None,
                    &addr,
                    Some(2),
                    run_state(&addr, 2, 2, "running"),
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
        })
        .unwrap();
        let addr = kernel
            .open(dir.path().to_path_buf(), HostInjection::default())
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
}
