use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use vf_gpui::boundary::{ReloadReport, SlotBoundaryRegistry, SlotDiagnostic};
use vf_harness_proto::events::{
    ActionResponse, ApprovalDecision, ApprovalId, ApprovalSource, RunPhase,
    RunProgressStage, ServerEvent, ServerEventEnvelope, SessionRuleView, WaitFor, WaitKind,
};
use vf_harness_proto::ext::{Origin, SandboxMode, SandboxPolicy};
use vf_harness_proto::layout::StageLayoutRef;
pub use vf_harness_proto::plan::PermissionMode;
use vf_harness_proto::plan::{AskUserAnswer, AskUserRequest, PlanSnapshot};
use vf_harness_proto::models::Effort;
#[cfg(test)]
pub use vf_harness_proto::session::RunView as PathRunView;
pub use vf_harness_proto::session::{
    CacheProbeStatus, ContextLimits as PathContextLimits, ContextProbeResult, ContextView as PathContext,
    FsDirEntry, FsDirsResponse, ManifestDiagnostic, MemberDetailMeta, ModelCatalogPage,
    ModelOption as PathModelOption, ModelSelection as PathModelSelection, PermissionRisk, PermissionsView,
    PluginPermission, PluginTier, PreviousTrustInfo,
    SessionPage, SessionStatus, SessionSummary,
    SkillEntry, TeamListing, TrustRequest, UsageView as PathUsage, permission_label,
};
use vf_harness_proto::rollback::{
    FileRollbackFileRow, FileRollbackFileState, FileRollbackMeta, FileRollbackOutcome,
    FileRollbackOutcomeEntry, FileRollbackSelection, FileRollbackVersion,
};
use vf_harness_proto::tree::{
    Branch, ExecClass, ExecRecord, ExecStatus, Node, NodeKind, SessionAddr, SessionMeta,
    TurnSummary,
};
use vf_harness_proto::view::{PluginView, ViewKind, valid_canvas_entry, validate_view_spec, validate_view_title};

/// Where a receipt stands in a list. A global task has a task ID and no call, and in one
/// millisecond the calls of chats come first.
pub(crate) fn receipt_place(receipt: &Value) -> Option<(i64, Option<i64>, Option<String>)> {
    let (call, task) = (receipt["call_node_id"].as_i64(), receipt["task_id"].as_str());
    (call.is_some() || task.is_some()).then(|| Some((receipt["created_ms"].as_i64()?, call, task.map(str::to_owned))))?
}

pub(crate) fn merge_receipts(current: &mut Value, incoming: Value) {
    let mut receipts = BTreeMap::new();
    for receipt in incoming.as_array().into_iter().flatten().chain(current.as_array().into_iter().flatten()) {
        if let Some(place) = receipt_place(receipt) { receipts.insert(place, receipt.clone()); }
    }
    *current = Value::Array(receipts.into_values().rev().collect());
}

/// Browser input capabilities from pointer and hover media queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputModality {
    pub coarse_pointer: bool,
    pub can_hover: bool,
}

impl Default for InputModality {
    fn default() -> Self {
        Self {
            coarse_pointer: false,
            can_hover: true,
        }
    }
}

/// Transport and history synchronization state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ConnectionStatus {
    LoadingHistory,
    Connected,
    Reconnecting { retry_in_s: u32 },
    AuthRequired,
    Unavailable { target: UnavailableTarget },
    Error { message: String },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnavailableTarget {
    Session,
    Team,
}

impl ConnectionStatus {
    pub fn is_offline(&self) -> bool {
        !matches!(self, Self::Connected | Self::LoadingHistory)
    }
}

/// Branch head pointer state machine (`IDLE -> SWITCHING -> IDLE | CONFLICT`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HeadState {
    Idle,
    Switching { target_branch: String },
    Conflict { message: String },
}

/// Transient feedback toast rendered above the bottom status bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToastTone {
    Default,
    Success,
    Warning,
    Danger,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToastMessage {
    pub text: String,
    pub tone: ToastTone,
}

/// Optional action button (`Undo`) and auto-dismiss deadline attached to a toast.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToastAction {
    pub label: String,
    pub action: String,
    pub payload: String,
    pub expires_at_ms: u64,
}

/// What a parked run waits for, as the Composer needs it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunWait {
    /// The driver parked for a reply. `Steer` with this key continues the run.
    User { resume_turn_key: String },
    /// A tool call waits for a human decision.
    Approval,
    /// An `ask_user` call waits for a person's answer.
    Question,
    /// The run waits for the subtask on `branch`.
    Join { branch: String },
}

/// Latest volatile progress snapshot reported by the harness or upstream engine.
#[derive(Clone, Debug, PartialEq)]
pub struct RunProgressState {
    pub stage: RunProgressStage,
    pub completed: Option<u64>,
    pub total: Option<u64>,
    pub percent: Option<f32>,
    pub detail: Option<String>,
}

/// Active or recently stopped run fenced by `(run_id, epoch)` on one branch.
#[derive(Clone, Debug, PartialEq)]
pub struct ActiveRunState {
    pub run_id: i64,
    pub epoch: u64,
    pub phase: RunPhase,
    /// The key the run was started with, when this client knows it. Only a known key can steer.
    pub turn_key: Option<String>,
    pub resume_turn_key: Option<String>,
    pub started_ms: i64,
    pub elapsed_s: u32,
    pub streaming_text: String,
    pub streaming_reasoning: String,
    pub reasoning_collapsed: bool,
    pub active_tool_count: usize,
    pub progress: Option<RunProgressState>,
}

/// Sandbox backend wire identifier.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SandboxBackendKind {
    Seatbelt,
    LandlockSeccomp,
    Container,
    Ssh,
    Vm,
    #[default]
    Unavailable,
}

impl SandboxBackendKind {
    pub fn display_name(self) -> &'static str {
        match self {
            Self::Seatbelt => "Seatbelt",
            Self::LandlockSeccomp => "Landlock with seccomp",
            Self::Container => "Container",
            Self::Ssh => "SSH",
            Self::Vm => "VM",
            Self::Unavailable => "Unavailable",
        }
    }
}

/// Failure category for a sandbox runner failure.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxFailureKind {
    #[default]
    Unavailable,
    PolicyInvalid,
    RunnerCrashed,
}

/// Single refusal item reported inside `ui_details.sandbox.denials`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxDenialItem {
    #[serde(default)]
    pub backend: SandboxBackendKind,
    #[serde(default)]
    pub denied_op: String,
    #[serde(default)]
    pub access: Option<String>,
    #[serde(default)]
    pub target_hint: Option<String>,
    #[serde(default)]
    pub exit_code: Option<i32>,
    #[serde(default)]
    pub stderr_excerpt: String,
    #[serde(default)]
    pub protected: bool,
}

/// Single permission addition proposed by a kernel sandbox grant.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxGrantAdd {
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

/// Single-use elevation grant computed by the kernel for one refused call.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxGrant {
    #[serde(default)]
    pub adds: Vec<SandboxGrantAdd>,
    pub fingerprint: String,
}

/// Structured sandbox outcome delivered in `ui_details.sandbox`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SandboxUiDetails {
    PolicyDenied {
        policy: SandboxPolicy,
        #[serde(default)]
        denials: Vec<SandboxDenialItem>,
        #[serde(default)]
        grant: Option<SandboxGrant>,
    },
    SandboxFailure {
        error: SandboxFailureKind,
        message: String,
        #[serde(default)]
        backend: SandboxBackendKind,
    },
}

/// User decision state recorded on a sandbox-denied tool card.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum SandboxDecisionState {
    #[default]
    None,
    KeptDenied,
    AllowedOnce,
}

/// A pending approval whose stream card is outside the viewport, as the Pulse Bar shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct HiddenApproval {
    pub approval: ApprovalId,
    /// The shell command to preview, empty for other tools.
    pub command: String,
    /// Whether the bar may offer `Allow once` when the whole command fits.
    pub allow_inline: bool,
}

/// Combined execution ledger and UI display details for one tool call.
#[derive(Clone, Debug, PartialEq)]
pub struct ExecOverlay {
    pub record: ExecRecord,
    pub tool_name: String,
    pub duration_ms: Option<u64>,
    pub elapsed_s: Option<u32>,
    pub ui_details: Value,
    pub raw_output: String,
    pub is_error: bool,
    pub needs_approval: bool,
    pub denial_reason: Option<String>,
    pub sandbox_blocked: Option<String>,
    pub sandbox_failure: Option<String>,
    pub sandbox_details: Option<SandboxUiDetails>,
    /// The answer sent for a grant. It disables the card buttons until the kernel drops the grant.
    pub sandbox_decision: SandboxDecisionState,
    /// The kernel reran the call under its grant.
    pub sandbox_allowed_once: bool,
    pub had_approval: bool,
    pub interrupted: bool,
    pub adopted_from_branch: Option<String>,
    pub pending_approval: Option<ApprovalId>,
    pub approval_reason: Option<String>,
    pub approval_source: Option<ApprovalSource>,
    pub session_rule: Option<SessionRuleView>,
    pub approved_by_rule: Option<String>,
    pub policy_blocked: Option<String>,
}

/// Status of an unsettled parallel tool call relative to other branches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParallelCallBranchStatus {
    SettledOnActive,
    ResultReadyOnOther {
        branch_name: String,
        duration_ms: Option<u64>,
    },
    RunningOnOther {
        branch_name: String,
    },
    FailedOrDeniedOnOther {
        branch_name: String,
        denied: bool,
    },
    NotRun,
}

/// Snapshot payload pushed into `ClientState` on initial session load or reload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SessionSnapshot {
    pub session: SessionMeta,
    #[serde(default)]
    pub branches: Vec<Branch>,
    #[serde(default)]
    pub nodes: Vec<Node>,
    #[serde(default)]
    pub execs: Vec<ExecRecord>,
    #[serde(default)]
    pub last_seq: u64,
    #[serde(default)]
    pub view_revision: u64,
    #[serde(default)]
    pub plugins: Vec<PluginRegistration>,
    #[serde(default)]
    pub models: Vec<String>,
}

pub type PathSnapshot = vf_harness_proto::session::PathSnapshot<PluginRegistration>;

/// User-selected theme preference in the host menu.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThemePreference {
    #[default]
    System,
    Light,
    Dark,
}

/// Prompt usage includes uncached input and both cache counts.
pub(crate) fn prompt_token_total(input: Option<u64>, read: Option<u64>, write: Option<u64>) -> u64 {
    input.unwrap_or(0)
        .saturating_add(read.unwrap_or(0))
        .saturating_add(write.unwrap_or(0))
}

/// The turn key of the run that writes a branch summary after a rewind.
pub const BRANCH_SUMMARY_TURN_KEY: &str = "branch_summary";

/// Run ids kept after a terminal state so a late delta cannot revive the run.
const TERMINAL_RUNS_KEPT: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttachmentBlobRef {
    pub hash: String,
    pub mime: String,
}

/// The uploaded files of a team brief or post, as the kernel command carries them.
fn blob_parts(attachments: &[AttachmentBlobRef]) -> Vec<vf_harness_proto::events::ContentPart> {
    attachments
        .iter()
        .map(|blob| vf_harness_proto::events::ContentPart::Blob { hash: blob.hash.clone(), mime: blob.mime.clone() })
        .collect()
}

/// Plugin metadata and declared views loaded from the harness registry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PluginRegistration {
    pub plugin_id: String,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    pub content_hash: String,
    pub origin: Origin,
    #[serde(default)]
    pub disabled: bool,
    #[serde(default)]
    pub service_health: Option<vf_harness_proto::events::ServiceHealthView>,
    #[serde(default)]
    pub views: Vec<PluginView>,
    #[serde(flatten)]
    pub declarations: PluginDeclarations,
    #[serde(default)]
    pub tier: PluginTier,
    #[serde(default)]
    pub manifest_path: Option<String>,
    #[serde(default)]
    pub plugin_path: Option<String>,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub permissions: Vec<PluginPermission>,
    #[serde(default)]
    pub sandbox_summary: Option<String>,
    #[serde(default)]
    pub needs_trust: bool,
    #[serde(default)]
    pub previous_trust: Option<PreviousTrustInfo>,
    #[serde(default)]
    pub reload_report: Option<ReloadReport>,
    #[serde(default)]
    pub diagnostic: Option<ManifestDiagnostic>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PluginDeclarations {
    #[serde(default)]
    pub commands: Vec<DeclaredCommand>,
    #[serde(default)]
    pub theme: Option<DeclaredTheme>,
    #[serde(default)]
    pub keybindings: Vec<DeclaredKeybinding>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeclaredCommand {
    pub name: String,
    pub description: String,
    pub template: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeclaredTheme {
    pub colors: BTreeMap<String, String>,
    pub geometry: BTreeMap<String, f32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "vf_harness_proto::session::KeybindingSpec")]
pub struct DeclaredKeybinding {
    pub chord: vf_gpui::input::KeyChord,
    pub command: String,
}

impl From<vf_harness_proto::session::KeybindingSpec> for DeclaredKeybinding {
    fn from(binding: vf_harness_proto::session::KeybindingSpec) -> Self {
        let chord = binding.chord;
        Self {
            command: binding.command,
            chord: vf_gpui::input::KeyChord {
                mod_primary: chord.mod_primary,
                ctrl: chord.ctrl,
                alt: chord.alt,
                shift: chord.shift,
                key: chord.key,
            },
        }
    }
}

impl PluginRegistration {
    pub(crate) fn title(&self) -> &str { self.title.as_deref().unwrap_or(&self.plugin_id) }
    pub fn into_trust_request(&self) -> TrustRequest {
        let mut perms = self.permissions.clone();
        perms.sort_by_key(|p| p.risk);
        TrustRequest {
            plugin_id: self.plugin_id.clone(),
            content_hash: self.content_hash.clone(),
            manifest_path: self
                .manifest_path
                .clone()
                .unwrap_or_else(|| format!(".vf/plugins/{}/plugin.toml", self.plugin_id)),
            tier: self.tier,
            capabilities: self.capabilities.clone(),
            permissions: perms,
            sandbox_summary: self
                .sandbox_summary
                .clone()
                .unwrap_or_else(|| match self.tier {
                    PluginTier::B => "Runs in a JS worker.".to_owned(),
                    PluginTier::C1 => "Runs inside the OS sandbox.".to_owned(),
                    PluginTier::A | PluginTier::C2 => "Declarative or global plugin.".to_owned(),
                }),
            previous_trust: self.previous_trust.clone(),
        }
    }
}

impl Default for PluginRegistration {
    fn default() -> Self {
        Self {
            plugin_id: String::new(),
            title: None,
            version: None,
            content_hash: String::new(),
            origin: Origin::Project,
            disabled: false,
            service_health: None,
            views: Vec::new(),
            declarations: PluginDeclarations::default(),
            tier: PluginTier::A,
            manifest_path: None,
            plugin_path: None,
            capabilities: Vec::new(),
            permissions: Vec::new(),
            sandbox_summary: None,
            needs_trust: false,
            previous_trust: None,
            reload_report: None,
            diagnostic: None,
        }
    }
}

/// Kernel command a Composer send becomes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubmitKind {
    Prompt,
    PlanImplement,
    Steer,
}

/// Outbound command emitted by UI interactions for `boot.js` or server transport.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ClientIntent {
    ClearSessionAddress,
    SetGlobalRoute { route: Option<crate::global_stage::GlobalRoute> },
    ReturnFromGlobal,
    SetGlobalPluginEnabled { plugin_id: String, enabled: bool },
    ReloadGlobalPlugin { plugin_id: String },
    ComposeNewSession { cwd: String, text: String, submit: bool },
    /// Runs a tool of a global page without a session. The host runs one `op_id` once.
    SubmitGlobalPluginTask { plugin_id: String, op_id: String, tool: String, args: Value },
    /// Stops one image of a task, or all of them without `slot_id`.
    CancelGlobalPluginTask { plugin_id: String, task_id: String, slot_id: Option<String> },
    RunPluginTool {
        session_uid: String,
        branch_id: String,
        command: vf_harness_proto::events::KernelCommand,
    },
    SessionTree { request: crate::bridge::tree::Request },
    SaveTreeSummary { enabled: bool },
    FocusComposer,
    /// Focuses the composer with the caret after the last character.
    FocusComposerAtEnd,
    BlurComposer,
    /// One message from the Composer. `submit` picks the kernel command. Every send carries a
    /// nonempty `turn_key`: a new key starts a turn, the run's key steers it.
    Submit {
        session_uid: String,
        branch_id: String,
        submit: SubmitKind,
        turn_key: String,
        /// The head a new turn appends to. A steer does not move the head.
        head_node_id: Option<i64>,
        text: String,
        attachment_blobs: Vec<AttachmentBlobRef>,
        op_id: String,
    },
    /// Opens the file picker for Composer attachments.
    PickAttachments,
    StopRun {
        session_uid: String,
        branch_id: String,
        run_id: i64,
    },
    StopJobs {
        session_uid: String,
        job_id: Option<String>,
    },
    RefreshJobs {
        session_uid: String,
        branch_id: String,
        revision: u64,
    },
    /// Answers a pending `ask_user` question (or skips it).
    AnswerUser {
        session_uid: String,
        branch_id: String,
        op_id: String,
        call_node_id: i64,
        fingerprint: String,
        answer: AskUserAnswer,
        skipped: bool,
    },
    CheckoutBranch {
        session_uid: String,
        branch_id: String,
    },
    /// Reads the first page of the session list.
    LoadSessions,
    LoadArchivedSessions,
    SaveCollapsedGroups {
        groups: Vec<String>,
    },
    /// Opens a new session in `cwd` and switches to it.
    NewSession { cwd: String },
    NewTeamLaunchpad { cwd: String },
    CheckArchiveTeam { team_id: i64, lead: String, meta_rev: u64 },
    ArchiveTeam {
        team_id: i64,
        lead: String,
        meta_rev: u64,
        archived: bool,
        force: bool,
        stop: Vec<vf_harness_proto::events::StopTarget>,
    },
    RetireTeamMember { team_id: i64, session_uid: String, apply_first: bool },
    SaveTeamActivity { team_id: i64, open: bool },
    /// Shows a title field over `rect`, filled with `title`.
    EditSessionTitle {
        session_uid: String,
        rect: vf_gpui::layout::Rect,
        title: String,
    },
    /// Sends `PATCH /v1/sessions/{session_uid}`.
    UpdateSession {
        session_uid: String,
        expected_meta_rev: u64,
        title: Option<String>,
        archived: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cwd: Option<String>,
    },
    /// Sends `GET /v1/fs/dirs?prefix=...&limit=20`.
    FetchFsDirs {
        seq: u64,
        prefix: String,
    },
    ForkBranch {
        session_uid: String,
        branch_id: String,
        node_id: i64,
        new_branch_name: String,
        op_id: String,
    },
    AdoptReceipt {
        session_uid: String,
        branch_id: String,
        call_node_id: i64,
        source_branch: String,
        op_id: String,
    },
    RunToolHere {
        session_uid: String,
        branch_id: String,
        call_node_id: i64,
        op_id: String,
    },
    MarkToolSkipped {
        session_uid: String,
        branch_id: String,
        call_node_id: i64,
        op_id: String,
    },
    ResolveUnknownExec {
        session_uid: String,
        branch_id: String,
        call_node_id: i64,
        mark_done: bool,
        op_id: String,
    },
    ResolveApproval {
        approval: ApprovalId,
        decision: ApprovalDecision,
    },
    RevokeSessionRule {
        session_uid: String,
        rule_id: String,
        label: String,
    },
    RestoreSessionRule {
        session_uid: String,
        rule_id: String,
    },
    FetchWorkspaceFiles {
        session_uid: String,
        query: String,
    },
    FetchWorkspaceSkills {
        session_uid: String,
    },
    PluginQuery { session_uid: String, plugin_id: String, request: String, tool: String, args: Value },
    PluginUiCall { session_uid: String, plugin_id: String, op_id: String, tool: String, args: Value, confirmed: bool },
    PluginViewState { session_uid: String, plugin_id: String, request: String },
    /// Reads the receipts older than one, which is a call of a chat or a global task.
    PluginReceipts { session_uid: String, plugin_id: String, request: String, before_ms: String,
        before_node_id: Option<String>, before_task_id: Option<String> },
    OpenTarget {
        target_kind: String,
        target: String,
    },
    CopyText {
        text: String,
    },
    /// Asks the model backend to load `model` before the first prompt needs it.
    WarmModel {
        model: String,
    },
    /// `POST /v1/models/{model}/evict`: unloads `model` after its running requests.
    EvictModel {
        model: String,
    },
    /// `GET /v1/models`: reads fresh model status for the model menu.
    RefreshModels,
    /// Uploads the file of a failed attachment again.
    RetryAttachment {
        id: String,
    },
    /// `POST /v1/sessions/{uid}/permissions`: switches the session's approval mode.
    SetPermissionMode {
        session_uid: String,
        mode: PermissionMode,
    },
    NavigateUrl {
        url: String,
    },
    RetryPlugin {
        plugin_id: String,
        content_hash: String,
    },
    TogglePluginDisabled {
        plugin_id: String,
        disabled: bool,
    },
    TrustPlugin {
        plugin_id: String,
        content_hash: String,
        op_id: String,
    },
    CancelPluginTrust {
        plugin_id: String,
        content_hash: String,
        op_id: String,
    },
    ReloadPlugin {
        plugin_id: String,
        content_hash: String,
        op_id: String,
    },
    SandboxAllowOnce {
        session_uid: String,
        branch_id: String,
        call_node_id: i64,
        grant: SandboxGrant,
        op_id: String,
    },
    SandboxKeepDenied {
        session_uid: String,
        branch_id: String,
        call_node_id: i64,
        op_id: String,
    },
    RollbackPreflight {
        session_uid: String,
        branch_id: String,
        anchor: Option<i64>,
        tip: i64,
    },
    RollbackUndoPreflight {
        session_uid: String,
        branch_id: String,
        record: i64,
    },
    RollbackDiff {
        session_uid: String,
        branch_id: String,
        plan_id: String,
        path: String,
        from: FileRollbackVersion,
        to: FileRollbackVersion,
    },
    FileRollback {
        session_uid: String,
        branch_id: String,
        plan_id: String,
        plan_fp: String,
        choices: Vec<FileRollbackSelection>,
        op_id: String,
    },
    DownloadBlob {
        hash: String,
        file_name: String,
    },
    /// Writes the image blob `hash` to the clipboard as PNG.
    CopyImage {
        hash: String,
    },
    /// Saves `text` as a file named `file_name` without a dialog.
    DownloadText {
        file_name: String,
        text: String,
    },
    /// Reads a branch of another session so its conversation can be copied or saved as Markdown.
    /// The shell hands the snapshot back with `UiEvent::ExportSnapshotLoaded`.
    FetchExportSnapshot {
        session_uid: String,
        branch_id: String,
        title: String,
        copy: bool,
        file_name: String,
    },
    /// Turns `Notify when away` on or off. Turning it on asks the browser for permission the
    /// first time.
    SetNotifyAway {
        enabled: bool,
    },
    /// Shows a system notification while the page is hidden.
    NotifyAway {
        title: String,
    },
    SelectModel {
        session_uid: String,
        branch_id: String,
        expected_head: Option<i64>,
        model: String,
        effort: Option<String>,
        op_id: String,
    },
    SetContextConfig {
        session_uid: String,
        branch_id: String,
        limits: PathContextLimits,
        op_id: String,
    },
    Compact {
        session_uid: String,
        branch_id: String,
        op_id: String,
    },
    SetTheme {
        preference: ThemePreference,
    },
    SignOut,
    ReconnectStream,
    OpenTeam {
        team_id: i64,
    },
    CreateTeam {
        op_id: String,
        workspace: String,
        preset: vf_harness_proto::events::TeamPreset,
        brief: String,
        selection: Option<vf_harness_proto::models::ModelSelection>,
        session_uid: Option<String>,
        attachments: Vec<AttachmentBlobRef>,
    },
    TeamPost {
        op_id: String,
        team_id: i64,
        targets: Vec<String>,
        body: String,
        reply_to: Option<i64>,
        needs_reply: bool,
        selected_ids: Vec<String>,
        attachments: Vec<AttachmentBlobRef>,
    },
    StopTeamMembers {
        team_id: i64,
        targets: Vec<vf_harness_proto::events::StopTarget>,
    },
    SetTeamExternalInbox {
        team_id: i64,
        enabled: bool,
    },
    LoadMemberPatch {
        team_id: i64,
        session_uid: String,
    },
    ProbeContextCache {
        session_uid: String,
        branch_id: String,
        head_node_id: Option<i64>,
        handoff: bool,
    },
    NewWorktreeSession {
        cwd: String,
    },
    FetchSessionDiff {
        session_uid: String,
    },
    FetchWorktreeInfo {
        session_uid: String,
    },
    LoadMemberPeek {
        session_uid: String,
    },
    ApplyWorktree {
        session_uid: String,
        dry_run: bool,
    },
    ApplyTeamMemberPatch {
        team_id: i64,
        session_uid: String,
        dry_run: bool,
    },
    CheckArchiveWorktree {
        session_uid: String,
        expected_meta_rev: u64,
    },
    RemoveWorktreeAndArchive {
        session_uid: String,
        expected_meta_rev: u64,
    },
    RevertSessionDiff {
        session_uid: String,
        request: vf_harness_proto::workspace::RevertDiffRequest,
    },
    UndoSessionDiffRevert {
        session_uid: String,
        undo_id: String,
    },
    /// `POST .../review`: starts a clean-context review of the branch's workspace changes.
    StartReview {
        session_uid: String,
        branch_id: String,
        focus: Option<String>,
    },
    /// `POST .../review/{review_id}/cancel`.
    CancelReview {
        session_uid: String,
        branch_id: String,
        review_id: String,
    },
    /// `PATCH .../review/findings/{finding_id}`. `seq` comes back with the answer, so the page
    /// knows which of its changes the server settled.
    SetReviewFinding {
        session_uid: String,
        branch_id: String,
        finding_id: String,
        status: vf_harness_proto::review::ReviewFindingStatus,
        seq: u64,
    },
    /// `GET .../review`: reads the latest review after the event stream may have missed its end.
    FetchReview {
        session_uid: String,
        branch_id: String,
    },
    /// `POST /v1/sessions/{session_uid}/branches/{branch_id}/btw`: asks a side question that never
    /// writes the branch. The shell hands each frame back with `UiEvent::BtwFrame` and a broken
    /// stream with `UiEvent::BtwFailed`.
    AskBtw {
        req: u64,
        session_uid: String,
        branch_id: String,
        question: String,
        head: Option<i64>,
    },
    /// Closes the stream of side question `req`, which ends the model call.
    CancelBtw {
        req: u64,
    },
    /// Sends `KeepBtw`: keeps a side question and its answer as a new branch at `anchor_head`. The
    /// branch of the view keeps its head. The shell answers with `UiEvent::BtwKept`.
    KeepBtw {
        req: u64,
        session_uid: String,
        branch_id: String,
        op_id: String,
        anchor_head: Option<i64>,
        name: String,
        question: String,
        answer: String,
    },
    /// `GET /v1/search`: searches messages across sessions. The shell answers with
    /// `UiEvent::MessageSearchLoaded` and the same `seq`.
    SearchMessages {
        seq: u64,
        query: String,
    },
}

/// Version fence binding a context cache probe to one exact `(session, branch, head, rev, model)`.
/// A hand off this client asked for on `branch_id`, whose head was `head` at the request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandoffRequest {
    pub session_uid: String,
    pub branch_id: String,
    pub head: Option<i64>,
    /// Why the request failed. The row offers `Retry`.
    pub failed: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextProbeFence {
    pub session_uid: String,
    pub branch_id: String,
    pub head_node_id: Option<i64>,
    pub branch_rev: u64,
    pub model: Option<String>,
}

impl ClientIntent {
    pub fn project(&self, state: &mut ClientState) -> serde_json::Result<Value> {
        use vf_harness_proto::events::{ContentPart, HostAction, KernelCommand};
        use vf_harness_proto::tree::OpId;

        let (action, target, op) = match self {
            Self::Submit {
                session_uid,
                branch_id,
                submit,
                turn_key,
                head_node_id,
                text,
                attachment_blobs,
                op_id,
            } => {
                let addr = SessionAddr {
                    session: session_uid.clone(),
                    branch: branch_id.clone(),
                };
                let mut content = Vec::new();
                if !text.is_empty() {
                    content.push(ContentPart::Text { text: text.clone() });
                }
                content.extend(attachment_blobs.iter().map(|blob| ContentPart::Blob {
                    hash: blob.hash.clone(),
                    mime: blob.mime.clone(),
                }));
                let op = OpId(op_id.clone());
                let command = match submit {
                    SubmitKind::Prompt | SubmitKind::PlanImplement => KernelCommand::Prompt {
                        addr,
                        op,
                        content,
                        expected_head: *head_node_id,
                        turn_key: Some(turn_key.clone()),
                        plan_implement: *submit == SubmitKind::PlanImplement,
                    },
                    SubmitKind::Steer => KernelCommand::Steer {
                        addr,
                        op,
                        turn_key: turn_key.clone(),
                        content,
                    },
                };
                return Ok(json!({ "kind": "submit", "command": command }));
            }
            Self::AnswerUser {
                session_uid,
                branch_id,
                op_id,
                call_node_id,
                fingerprint,
                answer,
                skipped,
            } => {
                let command = KernelCommand::AnswerUser {
                    addr: SessionAddr {
                        session: session_uid.clone(),
                        branch: branch_id.clone(),
                    },
                    op: OpId(op_id.clone()),
                    call_node_id: *call_node_id,
                    fingerprint: fingerprint.clone(),
                    answer: answer.clone(),
                    skipped: *skipped,
                };
                return Ok(json!({ "kind": "answer_user", "command": command }));
            }
            Self::SelectModel {
                session_uid,
                branch_id,
                expected_head,
                model,
                effort,
                op_id,
            } => {
                let command = KernelCommand::SelectModel {
                    addr: SessionAddr {
                        session: session_uid.clone(),
                        branch: branch_id.clone(),
                    },
                    op: OpId(op_id.clone()),
                    expected_head: *expected_head,
                    model: model.clone(),
                    effort: effort.clone(),
                };
                return Ok(json!({
                    "kind": "select_model",
                    "session_uid": session_uid,
                    "branch_id": branch_id,
                    "command": command,
                }));
            }
            Self::SetContextConfig {
                session_uid,
                branch_id,
                limits,
                op_id,
            } => {
                let value = serde_json::to_value(limits)?;
                let command = KernelCommand::SetConfig {
                    addr: SessionAddr {
                        session: session_uid.clone(),
                        branch: branch_id.clone(),
                    },
                    op: OpId(op_id.clone()),
                    key: "context".to_owned(),
                    value,
                };
                return Ok(json!({
                    "kind": "set_context_config",
                    "session_uid": session_uid,
                    "branch_id": branch_id,
                    "command": command,
                }));
            }
            Self::Compact {
                session_uid,
                branch_id,
                op_id,
            } => {
                let command = KernelCommand::Compact {
                    addr: SessionAddr {
                        session: session_uid.clone(),
                        branch: branch_id.clone(),
                    },
                    op: OpId(op_id.clone()),
                };
                return Ok(json!({
                    "kind": "compact",
                    "session_uid": session_uid,
                    "branch_id": branch_id,
                    "command": command,
                }));
            }
            Self::SetTheme { preference } => {
                return Ok(json!({
                    "kind": "set_theme",
                    "preference": preference,
                }));
            }
            Self::SignOut => {
                return Ok(json!({
                    "kind": "sign_out",
                }));
            }
            Self::ReconnectStream => {
                return Ok(json!({
                    "kind": "reconnect_stream",
                }));
            }
            Self::OpenTeam { team_id } => {
                return Ok(json!({
                    "kind": "open_team",
                    "team_id": team_id,
                }));
            }
            Self::CreateTeam {
                op_id,
                workspace,
                preset,
                brief,
                selection,
                session_uid,
                attachments,
            } => {
                let command = KernelCommand::CreateTeam {
                    op: OpId(op_id.clone()),
                    workspace: workspace.clone(),
                    preset: *preset,
                    brief: brief.clone(),
                    selection: selection.clone(),
                    session_uid: session_uid.clone(),
                    attachments: blob_parts(attachments),
                };
                return Ok(json!({
                    "kind": "create_team",
                    "command": command,
                }));
            }
            Self::TeamPost {
                op_id,
                team_id,
                targets,
                body,
                reply_to,
                needs_reply,
                selected_ids,
                attachments,
            } => {
                let command = KernelCommand::Post {
                    op: OpId(op_id.clone()),
                    team: *team_id,
                    targets: targets.clone(),
                    body: body.clone(),
                    reply_to: *reply_to,
                    needs_reply: *needs_reply,
                    selected_ids: selected_ids.clone(),
                    attachments: blob_parts(attachments),
                };
                return Ok(json!({
                    "kind": "team_post",
                    "team_id": team_id,
                    "command": command,
                }));
            }
            Self::StopTeamMembers { team_id, targets } => {
                let command = KernelCommand::StopMembers {
                    team: *team_id,
                    targets: targets.clone(),
                };
                return Ok(json!({
                    "kind": "team_command",
                    "team_id": team_id,
                    "command": command,
                }));
            }
            Self::SetTeamExternalInbox { team_id, enabled } => {
                let command = KernelCommand::SetExternalInbox {
                    team: *team_id,
                    enabled: *enabled,
                };
                return Ok(json!({
                    "kind": "team_command",
                    "team_id": team_id,
                    "command": command,
                }));
            }
            Self::LoadMemberPatch {
                team_id,
                session_uid,
            } => {
                return Ok(json!({
                    "kind": "load_member_patch",
                    "team_id": team_id,
                    "session_uid": session_uid,
                }));
            }
            Self::ProbeContextCache {
                session_uid,
                branch_id,
                head_node_id,
                handoff,
            } => {
                return Ok(json!({
                    "kind": "probe_context_cache",
                    "session_uid": session_uid,
                    "branch_id": branch_id,
                    "query": {
                        "head": head_node_id,
                        "handoff": handoff,
                    },
                }));
            }
            Self::AdoptReceipt {
                session_uid,
                branch_id,
                op_id,
                ..
            } => (
                HostAction::AdoptReceipt,
                Some((session_uid, branch_id)),
                Some(op_id),
            ),
            Self::RunToolHere {
                session_uid,
                branch_id,
                op_id,
                ..
            } => (
                HostAction::RunToolHere,
                Some((session_uid, branch_id)),
                Some(op_id),
            ),
            Self::MarkToolSkipped {
                session_uid,
                branch_id,
                op_id,
                ..
            } => (
                HostAction::MarkToolSkipped,
                Some((session_uid, branch_id)),
                Some(op_id),
            ),
            Self::ResolveUnknownExec {
                session_uid,
                branch_id,
                op_id,
                ..
            } => (
                HostAction::ResolveUnknownExec,
                Some((session_uid, branch_id)),
                Some(op_id),
            ),
            Self::SandboxAllowOnce {
                session_uid,
                branch_id,
                op_id,
                ..
            } => (
                HostAction::SandboxAllowOnce,
                Some((session_uid, branch_id)),
                Some(op_id),
            ),
            Self::SandboxKeepDenied {
                session_uid,
                branch_id,
                op_id,
                ..
            } => (
                HostAction::SandboxKeepDenied,
                Some((session_uid, branch_id)),
                Some(op_id),
            ),
            Self::TogglePluginDisabled { .. } => (HostAction::TogglePluginDisabled, None, None),
            Self::RetryPlugin { .. } => (HostAction::RetryPlugin, None, None),
            Self::TrustPlugin { op_id, .. } => (HostAction::TrustPlugin, None, Some(op_id)),
            Self::CancelPluginTrust { .. } => (HostAction::CancelPluginTrust, None, None),
            Self::ReloadPlugin { op_id, .. } => (HostAction::ReloadPlugin, None, Some(op_id)),
            Self::ClearSessionAddress
            | Self::SetGlobalRoute { .. }
            | Self::ReturnFromGlobal
            | Self::SetGlobalPluginEnabled { .. }
            | Self::ReloadGlobalPlugin { .. }
            | Self::ComposeNewSession { .. }
            | Self::FocusComposer
            | Self::FocusComposerAtEnd
            | Self::BlurComposer
            | Self::PickAttachments
            | Self::StopRun { .. }
            | Self::StopJobs { .. }
            | Self::RefreshJobs { .. }
            | Self::CheckoutBranch { .. }
            | Self::LoadSessions
            | Self::LoadArchivedSessions
            | Self::SaveCollapsedGroups { .. }
            | Self::NewSession { .. }
            | Self::NewTeamLaunchpad { .. }
            | Self::CheckArchiveTeam { .. }
            | Self::ArchiveTeam { .. }
            | Self::RetireTeamMember { .. }
            | Self::SaveTeamActivity { .. }
            | Self::NewWorktreeSession { .. }
            | Self::FetchSessionDiff { .. }
            | Self::FetchWorktreeInfo { .. }
            | Self::LoadMemberPeek { .. }
            | Self::ApplyWorktree { .. }
            | Self::ApplyTeamMemberPatch { .. }
            | Self::CheckArchiveWorktree { .. }
            | Self::RemoveWorktreeAndArchive { .. }
            | Self::EditSessionTitle { .. }
            | Self::UpdateSession { .. }
            | Self::FetchFsDirs { .. }
            | Self::ForkBranch { .. }
            | Self::SessionTree { .. }
            | Self::SaveTreeSummary { .. }
            | Self::ResolveApproval { .. }
            | Self::PluginQuery { .. }
            | Self::PluginUiCall { .. }
            | Self::PluginViewState { .. }
            | Self::PluginReceipts { .. }
            | Self::OpenTarget { .. }
            | Self::CopyText { .. }
            | Self::WarmModel { .. }
            | Self::EvictModel { .. }
            | Self::RefreshModels
            | Self::RetryAttachment { .. }
            | Self::SetPermissionMode { .. }
            | Self::NavigateUrl { .. }
            | Self::RollbackPreflight { .. }
            | Self::RollbackUndoPreflight { .. }
            | Self::RollbackDiff { .. }
            | Self::FileRollback { .. }
            | Self::DownloadBlob { .. }
            | Self::CopyImage { .. }
            | Self::RevokeSessionRule { .. }
            | Self::RestoreSessionRule { .. }
            | Self::FetchWorkspaceFiles { .. }
            | Self::FetchWorkspaceSkills { .. }
            | Self::DownloadText { .. }
            | Self::FetchExportSnapshot { .. }
            | Self::SetNotifyAway { .. }
            | Self::NotifyAway { .. }
            | Self::RevertSessionDiff { .. }
            | Self::UndoSessionDiffRevert { .. }
            | Self::StartReview { .. }
            | Self::CancelReview { .. }
            | Self::SetReviewFinding { .. }
            | Self::FetchReview { .. }
            | Self::AskBtw { .. }
            | Self::CancelBtw { .. }
            | Self::KeepBtw { .. }
            | Self::SearchMessages { .. }
            | Self::SubmitGlobalPluginTask { .. }
            | Self::RunPluginTool { .. } => return serde_json::to_value(self),
            Self::CancelGlobalPluginTask { task_id, slot_id, .. } => {
                let mut intent = serde_json::to_value(self)?;
                if let Some(slot) = slot_id { intent["request"] = json!(format!("{task_id}/{slot}")); }
                return Ok(intent);
            }
        };
        let Some(session) = state.session.as_ref().filter(|session| {
            !session.uid.is_empty()
                && !session.active_branch.is_empty()
                && target
                    .is_none_or(|(sid, bid)| *sid == session.uid && *bid == session.active_branch)
        }) else {
            if matches!(self, Self::SandboxAllowOnce { .. } | Self::SandboxKeepDenied { .. }) {
                state.release_sandbox_ops();
            }
            return Ok(json!({ "kind": "stale_host_view" }));
        };
        let addr = SessionAddr {
            session: session.uid.clone(),
            branch: session.active_branch.clone(),
        };
        let input = serde_json::to_value(self)?;
        let command = KernelCommand::Action {
            addr,
            op: OpId(op.cloned().unwrap_or_else(|| state.next_op_id())),
            instance: "host".to_owned(),
            view_revision: state.view_revision,
            action_id: action.as_str().to_owned(),
            input,
        };
        Ok(json!({ "kind": "host_command", "command": command }))
    }
}

/// Core client state machine synchronizing causal tree, runs, execs, and UI slots.
#[derive(Clone, Debug)]
pub struct ClientState {
    pub session: Option<SessionMeta>,
    pub branches: BTreeMap<String, Branch>,
    pub(crate) tree_rev: u64,
    pub(crate) turn_summaries: BTreeMap<i64, TurnSummary>,
    /// Speed sums over every model call of the session, as the kernel reports them.
    pub(crate) session_speed: Option<vf_harness_proto::session::SpeedTotals>,
    pub nodes: BTreeMap<i64, Node>,
    pub execs: BTreeMap<i64, ExecOverlay>,
    external_approval_call: Option<i64>,
    pub(crate) approval_scope_tags: BTreeMap<i64, Vec<String>>,
    pub(crate) jobs: BTreeMap<String, vf_harness_proto::jobs::JobView>,
    pub(crate) job_revision: u64,
    pub(crate) live_output: BTreeMap<i64, crate::proc_popover::OutputTail>,
    /// Reasoning step node ids whose body is currently open or closing, so `bridge/stream.rs`
    /// only materializes `ThoughtText::Open` for those nodes and avoids cloning collapsed text.
    pub open_thought_nodes: BTreeSet<i64>,
    pub active_runs: BTreeMap<String, ActiveRunState>,
    /// Wait edges of the run the last snapshot showed, by run id.
    pub wait_for: Option<(i64, Vec<WaitFor>)>,
    /// Turn keys of runs this client started, from the prompt acknowledgement.
    pub run_turn_keys: BTreeMap<i64, String>,
    pub pending_summary_branch: Option<String>,
    /// The hand off asked for here, from the request until its checkpoint lands or it fails.
    pub handoff: Option<HandoffRequest>,
    pub plugin_docs: BTreeMap<(String, String, Option<String>, Option<String>), Value>,
    pub plugin_view_data: BTreeMap<String, Value>,
    plugin_live_state_seq: HashMap<String, u64>,
    pub local_states: BTreeMap<String, Value>,
    pub raw_toggles: BTreeSet<i64>,
    pub card_expand_overrides: BTreeMap<i64, bool>,
    pub reasoning_expand_overrides: BTreeMap<i64, bool>,
    pub show_original_overrides: BTreeSet<i64>,
    pub last_seq: u64,
    pub view_revision: u64,
    pub usage: Option<(u64, Option<u64>)>,
    pub usage_detail: Option<PathUsage>,
    pub context: Option<PathContext>,
    pub context_probe: Option<(ContextProbeFence, ContextProbeResult)>,
    pub expanded_compactions: BTreeSet<i64>,
    pub models: Vec<PathModelOption>,
    /// The inference server's wired memory limit, when it reports one.
    pub wired_limit_bytes: Option<u64>,
    /// Whether the inference endpoint answered the last `/v1/models` read.
    pub models_reachable: bool,
    /// Failure reason reported by `/v1/models` when unreachable.
    pub models_error: Option<String>,
    /// Auto-scanned checkpoint directory when the endpoint reports one.
    pub models_dir: Option<String>,
    /// Sanitized model endpoint URL reported by `/v1/models`.
    pub models_endpoint: Option<String>,
    /// Loopback server config path reported by `/v1/models`.
    pub models_config_path: Option<String>,
    /// True once `/v1/models` has answered at least once (or a fixture set the catalog state).
    pub models_checked: bool,
    /// Last known `meta_rev` of the open session, used as fallback before the session list loads.
    pub session_meta_rev: Option<u64>,
    pub model_selection: Option<PathModelSelection>,
    pub permissions: Option<PermissionsView>,
    pub session_rules: Vec<SessionRuleView>,
    pub plan: Option<PlanSnapshot>,
    pub pending_questions: BTreeMap<i64, AskUserRequest>,
    pub question_out_of_view: Option<(i64, String)>,
    /// The pending approval whose stream card sits outside the viewport.
    pub approval_out_of_view: Option<HiddenApproval>,
    pub workspace_skills: Vec<SkillEntry>,
    pub skills_loaded: bool,
    pub workspace_files: Vec<String>,
    pub workspace_files_query: String,
    pub toast_action: Option<ToastAction>,
    /// Branches placed against the loaded path, from the last snapshot.
    pub can_sign_out: bool,
    pub member_view: Option<MemberDetailMeta>,
    pub theme_preference: ThemePreference,
    /// Show a system notification when a run needs the reader or ends while the page is hidden.
    pub notify_when_away: bool,
    pub stream_fenced: bool,
    pub connection: ConnectionStatus,
    pub head_state: HeadState,
    pub toast: Option<ToastMessage>,
    /// Optional UTF-8 byte cap for smooth typewriter reveal of the active streaming reply.
    pub streaming_reveal_bytes: Option<usize>,
    /// Optional pulsing alpha (`0.0..=1.0`) for the active streaming caret.
    pub streaming_caret_alpha: Option<f32>,
    pub safe_mode: bool,
    pub boundary: SlotBoundaryRegistry,
    pub plugin_registrations: BTreeMap<String, PluginRegistration>,
    plugin_registration_order: Vec<String>,
    pub pending_trust_requests: BTreeMap<String, TrustRequest>,
    pub trusted_hashes: BTreeSet<(String, String)>,
    pub prompted_trust_keys: BTreeSet<(String, String)>,
    pub reload_dismissed_hashes: BTreeSet<(String, String)>,
    pub reload_reloading: BTreeSet<String>,
    pub reload_details_open: bool,
    pub reload_success: Option<(String, String, u64)>,
    pub popover_expanded_details: BTreeSet<String>,
    pub popover_overflow_plugin: Option<String>,
    /// Sandbox answers in flight, as `op_id -> call_node_id`.
    pub pending_sandbox_ops: BTreeMap<String, i64>,
    pub raw_scroll_offsets: BTreeMap<i64, usize>,
    pub pending_trust_op: Option<(String, String, String)>,
    pub last_trust_error: Option<(String, String, String)>,
    pub pending_reload_ops: BTreeMap<String, (String, String)>,
    pub stage_layout_saved: StageLayoutRef,
    pub rollback_rows: BTreeMap<i64, Vec<FileRollbackFileRow>>,
    pub compare_shared: Option<(i64, usize)>,
    pub card_menu_open: Option<i64>,
    pub rollback_checking: Option<i64>,
    pub rollback_save_open: BTreeSet<i64>,
    pub clock_offset_ms: i64,
    pub terminal_runs: BTreeSet<i64>,
    /// Why the last run of a branch failed, as `branch -> (run_id, message)`. The failure card
    /// at the end of the work stream reads it. A new run on the branch clears it.
    pub run_failures: BTreeMap<String, (i64, String)>,
    pub workspace_diff: Option<vf_harness_proto::workspace::GitDiffView>,
    /// The latest review of the active branch, replaced whole by each `review_updated` event.
    pub review: Option<vf_harness_proto::review::ReviewView>,
    pub worktree_info: Option<vf_harness_proto::workspace::WorktreeInfo>,
    /// True on Linux/Windows where `Control` is the primary shortcut modifier.
    pub control_is_mod: bool,
    op_prefix: String,
    next_op_counter: u64,
    next_branch_counter: u64,
}

fn default_op_prefix() -> String {
    static INSTANCE_SEQ: AtomicU64 = AtomicU64::new(1);
    let seq = INSTANCE_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u64(seq);
    hasher.write_usize(std::ptr::from_ref(&seq) as usize);
    #[cfg(not(target_arch = "wasm32"))]
    {
        hasher.write_u32(std::process::id());
        if let Ok(dur) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
            hasher.write_u128(dur.as_nanos());
        }
    }
    format!("{:016x}-{seq}", hasher.finish())
}

impl Default for ClientState {
    fn default() -> Self {
        Self::new(false)
    }
}

impl ClientState {
    pub fn new(safe_mode: bool) -> Self {
        Self {
            session: None,
            branches: BTreeMap::new(),
            tree_rev: 0,
            turn_summaries: BTreeMap::new(),
            session_speed: None,
            nodes: BTreeMap::new(),
            execs: BTreeMap::new(),
            approval_scope_tags: BTreeMap::new(),
            jobs: BTreeMap::new(),
            job_revision: 0,
            live_output: BTreeMap::new(),
            open_thought_nodes: BTreeSet::new(),
            external_approval_call: None,
            active_runs: BTreeMap::new(),
            wait_for: None,
            run_turn_keys: BTreeMap::new(),
            pending_summary_branch: None,
            handoff: None,
            plugin_docs: BTreeMap::new(),
            plugin_view_data: BTreeMap::new(),
            plugin_live_state_seq: HashMap::new(),
            local_states: BTreeMap::new(),
            raw_toggles: BTreeSet::new(),
            card_expand_overrides: BTreeMap::new(),
            reasoning_expand_overrides: BTreeMap::new(),
            show_original_overrides: BTreeSet::new(),
            last_seq: 0,
            view_revision: 1,
            usage: None,
            usage_detail: None,
            context: None,
            context_probe: None,
            expanded_compactions: BTreeSet::new(),
            models: Vec::new(),
            wired_limit_bytes: None,
            models_reachable: true,
            models_error: None,
            models_dir: None,
            models_endpoint: None,
            models_config_path: None,
            models_checked: false,
            session_meta_rev: None,
            model_selection: None,
            permissions: None,
            session_rules: Vec::new(),
            plan: None,
            pending_questions: BTreeMap::new(),
            question_out_of_view: None,
            approval_out_of_view: None,
            workspace_skills: Vec::new(),
            skills_loaded: false,
            workspace_files: Vec::new(),
            workspace_files_query: String::new(),
            toast_action: None,
            can_sign_out: false,
            member_view: None,
            theme_preference: ThemePreference::System,
            notify_when_away: false,
            stream_fenced: false,
            connection: ConnectionStatus::LoadingHistory,
            head_state: HeadState::Idle,
            toast: None,
            streaming_reveal_bytes: None,
            streaming_caret_alpha: None,
            safe_mode,
            boundary: SlotBoundaryRegistry::new(),
            plugin_registrations: BTreeMap::new(),
            plugin_registration_order: Vec::new(),
            pending_trust_requests: BTreeMap::new(),
            trusted_hashes: BTreeSet::new(),
            prompted_trust_keys: BTreeSet::new(),
            reload_dismissed_hashes: BTreeSet::new(),
            reload_reloading: BTreeSet::new(),
            reload_details_open: false,
            reload_success: None,
            popover_expanded_details: BTreeSet::new(),
            popover_overflow_plugin: None,
            pending_sandbox_ops: BTreeMap::new(),
            raw_scroll_offsets: BTreeMap::new(),
            pending_trust_op: None,
            last_trust_error: None,
            pending_reload_ops: BTreeMap::new(),
            stage_layout_saved: StageLayoutRef::default(),
            rollback_rows: BTreeMap::new(),
            compare_shared: None,
            card_menu_open: None,
            rollback_checking: None,
            rollback_save_open: BTreeSet::new(),
            clock_offset_ms: 0,
            terminal_runs: BTreeSet::new(),
            run_failures: BTreeMap::new(),
            workspace_diff: None,
            review: None,
            worktree_info: None,
            control_is_mod: false,
            op_prefix: default_op_prefix(),
            next_op_counter: 1,
            next_branch_counter: 1,
        }
    }

    pub fn with_op_prefix(safe_mode: bool, prefix: impl Into<String>) -> Self {
        let mut state = Self::new(safe_mode);
        state.set_op_prefix(prefix);
        state
    }

    pub fn set_op_prefix(&mut self, prefix: impl Into<String>) {
        let raw = prefix.into();
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            self.op_prefix = trimmed.to_owned();
        }
    }

    pub fn next_op_id(&mut self) -> String {
        let id = self.next_op_counter;
        self.next_op_counter = self.next_op_counter.saturating_add(1);
        format!("op-{}-{id}", self.op_prefix)
    }

    /// Generates a fresh, non-empty key for a new turn started from the Composer.
    pub fn next_turn_key(&mut self) -> String {
        let id = self.next_op_counter;
        self.next_op_counter = self.next_op_counter.saturating_add(1);
        format!("turn-{}-{id}", self.op_prefix)
    }

    pub fn active_branch_id(&self) -> Option<&str> {
        self.session.as_ref().map(|s| s.active_branch.as_str())
    }

    pub fn active_branch(&self) -> Option<&Branch> {
        let bid = self.active_branch_id()?;
        self.branches.get(bid)
    }

    /// True once `/v1/models` has confirmed the catalog is empty or the engine is unreachable.
    pub fn model_catalog_unavailable(&self) -> bool {
        self.models_checked && (!self.models_reachable || self.models.is_empty())
    }

    /// Applies a completed `/v1/models` response.
    pub fn apply_model_catalog(&mut self, page: ModelCatalogPage) {
        self.models = page.models;
        self.wired_limit_bytes = page.wired_limit_bytes;
        self.models_reachable = page.reachable;
        self.models_error = page.error;
        self.models_dir = page.models_dir;
        self.models_endpoint = page.endpoint;
        self.models_config_path = page.config_path;
        self.models_checked = true;
        if self.models_reachable
            && !self.models.is_empty()
            && self.model_selection.is_none()
            && let Some(first) = self.models.first()
        {
            self.model_selection = Some(PathModelSelection {
                model: first.id.clone(),
                effort: Effort::Auto,
            });
        }
    }

    pub fn has_pending_approval(&self) -> bool {
        self.execs
            .values()
            .any(|ov| ov.needs_approval && ov.pending_approval.is_some())
    }

    pub fn has_pending_question(&self) -> bool {
        !self.pending_questions.is_empty()
    }

    pub fn active_question(&self) -> Option<&AskUserRequest> {
        self.pending_questions.values().next()
    }

    /// Recomputes the branch plan from the latest successful `update_plan` receipt on the active
    /// branch path (matching kernel `branch_plan` projection).
    pub fn derive_plan_from_path(&self) -> Option<PlanSnapshot> {
        let path = self.active_branch_path();
        let plan_val = path.iter().rev().find_map(|node| {
            let meta = node.meta.as_ref()?;
            (node.kind == NodeKind::ToolResult
                && meta.get("tool").and_then(Value::as_str) == Some("update_plan")
                && meta.get("is_error").and_then(Value::as_bool) != Some(true))
                .then(|| meta.get("plan"))
                .flatten()
        })?;
        let plan: PlanSnapshot = serde_json::from_value(plan_val.clone()).ok()?;
        (!plan.items.is_empty() || plan.title.is_some() || plan.summary.is_some()).then_some(plan)
    }

    /// Pending Plan card projection rule:
    /// `plan.ready_to_implement && plan.branch_id == current_branch && active_run == Idle
    ///  && no newer User turn after plan.updated_node_id && !is_read_only_member`.
    pub fn plan_is_pending(&self) -> bool {
        if self.is_read_only_member() {
            return false;
        }
        let Some(plan) = self.plan.as_ref() else {
            return false;
        };
        if !plan.ready_to_implement {
            return false;
        }
        let Some(bid) = self.active_branch_id() else {
            return false;
        };
        if plan.branch_id != bid {
            return false;
        }
        if self
            .active_runs
            .get(bid)
            .is_some_and(|r| matches!(r.phase, RunPhase::Running | RunPhase::Parked))
        {
            return false;
        }
        let path = self.active_branch_path();
        let Some(pos) = path.iter().position(|n| n.id == plan.updated_node_id) else {
            return false;
        };
        !path
            .get(pos + 1..)
            .unwrap_or_default()
            .iter()
            .any(|n| n.kind == NodeKind::User)
    }

    /// Loads a full session snapshot (resets tree & branch views cleanly).
    pub fn load_snapshot(&mut self, snap: SessionSnapshot) {
        self.pending_summary_branch = None;
        let switching_session = self
            .session
            .as_ref()
            .is_some_and(|prev| prev.uid != snap.session.uid);
        if switching_session {
            self.handoff = None;
        }
        let same_plugin_scope = self.session.as_ref().is_some_and(|prev| {
            prev.uid == snap.session.uid && prev.workspace_root == snap.session.workspace_root
        });
        if switching_session {
            self.trusted_hashes.clear();
            self.prompted_trust_keys.clear();
            self.terminal_runs.clear();
        }
        if !same_plugin_scope {
            let globals: BTreeSet<_> = self.global_plugins().map(|plugin| plugin.plugin_id.clone()).collect();
            self.plugin_view_data.retain(|plugin, data| {
                if !globals.contains(plugin) { return false; }
                if let Some(object) = data.as_object_mut() { object.remove("recent_ui_calls"); }
                true
            });
            self.plugin_live_state_seq.retain(|plugin, _| globals.contains(plugin));
            self.plugin_registration_order.clear();
            self.local_states.retain(|instance, _|
                instance.split_once('/').is_some_and(|(plugin, _)| globals.contains(plugin)));
        }
        self.session = Some(snap.session);
        self.branches = snap
            .branches
            .into_iter()
            .map(|b| (b.id.clone(), b))
            .collect();
        self.nodes.clear();
        self.tree_rev = 0;
        self.turn_summaries.clear();
        self.session_speed = None;
        self.wait_for = None;
        self.plan = None;
        self.pending_questions.clear();
        self.question_out_of_view = None;
        self.approval_out_of_view = None;
        self.execs.clear();
        self.approval_scope_tags.clear();
        self.jobs.clear();
        self.job_revision = self.job_revision.wrapping_add(1);
        self.live_output.clear();
        self.external_approval_call = None;
        self.active_runs.clear();
        self.plugin_docs.clear();
        self.raw_toggles.clear();
        self.card_expand_overrides.clear();
        self.reasoning_expand_overrides.clear();
        self.show_original_overrides.clear();
        self.usage = None;
        self.usage_detail = None;
        self.context = None;
        self.expanded_compactions.clear();
        self.models.clear();
        self.model_selection = None;
        self.permissions = None;
        self.can_sign_out = false;
        self.member_view = None;
        self.stream_fenced = false;
        self.toast = None;
        self.toast_action = None;
        self.session_rules.clear();
        self.workspace_skills.clear();
        self.skills_loaded = false;
        self.workspace_files.clear();
        self.workspace_files_query.clear();
        self.boundary = SlotBoundaryRegistry::new();
        let global_plugins: Vec<_> = self.plugin_registrations.values()
            .filter(|plugin| plugin.origin == Origin::UserGlobal).cloned().collect();
        self.plugin_registrations.clear();
        self.pending_trust_requests.clear();
        self.reload_dismissed_hashes.clear();
        self.reload_reloading.clear();
        self.reload_details_open = false;
        self.reload_success = None;
        self.popover_expanded_details.clear();
        self.popover_overflow_plugin = None;
        self.pending_sandbox_ops.clear();
        self.raw_scroll_offsets.clear();
        self.pending_trust_op = None;
        self.last_trust_error = None;
        self.pending_reload_ops.clear();
        self.rollback_rows.clear();
        self.compare_shared = None;
        self.card_menu_open = None;
        self.rollback_checking = None;
        self.rollback_save_open.clear();

        for node in snap.nodes {
            self.ingest_node_metadata(&node);
            self.nodes.insert(node.id, node);
        }
        for rec in snap.execs {
            self.ingest_exec_record(rec);
        }
        self.last_seq = snap.last_seq;
        self.view_revision = snap.view_revision.max(1);
        self.connection = ConnectionStatus::Connected;
        self.head_state = HeadState::Idle;

        for plugin in global_plugins.into_iter().chain(snap.plugins) {
            self.register_plugin_entry(plugin);
        }
        self.plugin_registration_order.retain(|id| self.plugin_registrations.contains_key(id));
    }

    pub fn register_plugin_entry(&mut self, mut plugin: PluginRegistration) {
        if plugin.origin != Origin::UserGlobal && self.plugin_registrations.get(&plugin.plugin_id)
            .is_some_and(|current| current.origin == Origin::UserGlobal)
        {
            return;
        }
        if !self.plugin_registration_order.contains(&plugin.plugin_id) {
            self.plugin_registration_order.push(plugin.plugin_id.clone());
        }
        if plugin.disabled || plugin.needs_trust || self.plugin_registrations.get(&plugin.plugin_id)
            .is_some_and(|old| old.content_hash != plugin.content_hash)
        {
            self.plugin_view_data.remove(&plugin.plugin_id);
            self.plugin_live_state_seq.remove(&plugin.plugin_id);
        }
        self.boundary.register_plugin_with_path(
            &plugin.plugin_id,
            &plugin.content_hash,
            plugin.plugin_path.clone(),
        );
        self.boundary
            .set_disabled(&plugin.plugin_id, plugin.disabled);
        let key = (plugin.plugin_id.clone(), plugin.content_hash.clone());
        if plugin.needs_trust {
            self.trusted_hashes.remove(&key);
        }
        let needs_trust = plugin.needs_trust && !plugin.disabled;
        self.boundary
            .set_needs_trust(&plugin.plugin_id, &plugin.content_hash, needs_trust);
        if let Some(health) = &plugin.service_health {
            self.boundary.service_health(&plugin.plugin_id, health.clone());
        }
        if needs_trust {
            self.pending_trust_requests
                .insert(plugin.plugin_id.clone(), plugin.into_trust_request());
        } else {
            self.pending_trust_requests.remove(&plugin.plugin_id);
        }
        if let Some(diagnostic) = &plugin.diagnostic {
            self.boundary.record_degraded(
                &plugin.plugin_id,
                &plugin.content_hash,
                SlotDiagnostic {
                    stage: "validate".to_owned(),
                    code: "invalid_manifest".to_owned(),
                    message: diagnostic.message.clone(),
                    pointer: Some(diagnostic.pointer.clone()),
                },
            );
        }
        if let Some(report) = &plugin.reload_report {
            self.boundary.record_reload_failure(
                &plugin.plugin_id,
                &plugin.content_hash,
                report.clone(),
            );
        }
        plugin.views.retain(|view| {
            let error = validate_view_title(&view.title, view.param.is_some()).err().map(str::to_owned)
                .or_else(|| match (view.kind, &view.spec, &view.entrypoint) {
                    (ViewKind::Spec, Some(spec), None) => validate_view_spec(spec).err().map(|e| e.to_string()),
                    (ViewKind::Canvas, None, Some(entry)) if valid_canvas_entry(entry) => None,
                    _ => Some("invalid page presentation".to_owned()),
                });
            if let Some(message) = error {
                self.boundary.record_failure(&plugin.plugin_id, &plugin.content_hash, SlotDiagnostic {
                    stage: "validate".to_owned(), code: "invalid_view_spec".to_owned(), message, pointer: None,
                });
                return false;
            }
            true
        });
        self.plugin_registrations.insert(plugin.plugin_id.clone(), plugin);
    }

    pub fn plugin_pages(&self) -> impl Iterator<Item = (&PluginRegistration, &PluginView)> {
        self.plugin_registration_order.iter().filter(|id| self.plugin_enabled(id))
            .filter_map(|id| self.plugin_registrations.get(id))
            .filter(|plugin| plugin.origin != Origin::UserGlobal)
            .flat_map(|plugin| plugin.views.iter().map(move |view| (plugin, view)))
    }

    /// The unfinished tasks a global plugin runs without a session, in queue order.
    pub(crate) fn global_tasks(&self, plugin: &str) -> impl Iterator<Item = &Value> {
        self.plugin_view_data.get(plugin).and_then(|data| data["active_tasks"].as_array()).into_iter().flatten()
            .filter(|task| task["task_id"].is_string())
    }

    pub(crate) fn global_plugins(&self) -> impl Iterator<Item = &PluginRegistration> {
        self.plugin_registrations.values().filter(|plugin| plugin.origin == Origin::UserGlobal)
    }

    pub(crate) fn plugin_enabled(&self, plugin: &str) -> bool {
        !self.safe_mode && self.plugin_registrations.get(plugin).is_some_and(|entry| {
            !entry.disabled && !entry.needs_trust && (!self.boundary.is_blocked(plugin, &entry.content_hash)
                || self.boundary.record(plugin, &entry.content_hash).is_some_and(|record| {
                    !record.disabled && matches!(record.service_health, Some(vf_harness_proto::events::ServiceHealthView::Quarantined { .. }))
                }))
        })
    }

    pub(crate) fn retain_plugin_view_data(&mut self, enabled: &BTreeSet<String>) {
        self.plugin_view_data.retain(|plugin, _| enabled.contains(plugin));
        self.plugin_live_state_seq.retain(|plugin, _| enabled.contains(plugin));
    }

    pub(crate) fn plugin_live_state_is_current(&self, plugin: &str, incoming: Option<u64>) -> bool {
        incoming.is_none_or(|seq| self.plugin_live_state_seq.get(plugin).is_none_or(|applied| seq >= *applied))
    }

    pub(crate) fn accept_plugin_live_state(&mut self, plugin: &str, incoming: Option<u64>) -> bool {
        if !self.plugin_live_state_is_current(plugin, incoming) { return false; }
        if let Some(seq) = incoming {
            self.plugin_live_state_seq.insert(plugin.to_owned(), seq);
        }
        true
    }

    pub(crate) fn apply_plugin_view_patch(&mut self, patch: vf_harness_proto::events::PluginViewPatch) {
        if !self.plugin_enabled(&patch.plugin_id) { return; }
        if let Some(health) = patch.service_health { self.boundary.service_health(&patch.plugin_id, health); }
        let live = !patch.live_state.is_empty() && self.accept_plugin_live_state(&patch.plugin_id, patch.live_state_seq);
        let data = self.plugin_view_data.entry(patch.plugin_id).or_insert_with(|| json!({}));
        if let Some(tasks) = patch.active_tasks { data["active_tasks"] = json!(tasks); }
        if live {
            for (key, value) in patch.live_state { data["live_state"][key] = value; }
        }
        for (key, value) in patch.records { data["recent_records"][key] = json!(value); }
        for (scope, collections) in [("workspace_docs", patch.docs), ("user_docs", patch.user_docs)] {
            for (collection, entries) in collections {
                for (key, doc) in entries {
                    let slot = &mut data[scope][&collection][&key];
                    if slot["rev"].as_u64().is_none_or(|old| old < doc.rev) {
                        *slot = json!(doc);
                    }
                }
            }
        }
        let uid = self.session.as_ref().map(|s| s.uid.as_str());
        if !patch.receipt_appended.is_empty() {
            let receipts = data["recent_ui_calls"].as_array().cloned().unwrap_or_default();
            data["recent_ui_calls"] = json!(patch.receipt_appended.into_iter()
                .filter(|receipt| receipt["session_uid"].as_str() == uid)
                .chain(receipts).take(64).collect::<Vec<_>>());
        }
        if !patch.task_receipts.is_empty() {
            let old = std::mem::replace(&mut data["recent_receipts"], json!(patch.task_receipts));
            merge_receipts(&mut data["recent_receipts"], old);
        }
        let changed: Vec<_> = patch.media_receipts.iter().map(|row| json!(row))
            .chain(patch.task_receipts.iter().map(|row| json!(row))).collect();
        if !changed.is_empty() {
            let mut rows = std::mem::take(&mut data["recent_media_receipts"]).as_array().cloned().unwrap_or_default();
            rows.retain(|row| !changed.iter().any(|new|
                (&new["call_node_id"], &new["task_id"]) == (&row["call_node_id"], &row["task_id"])));
            rows.extend(changed.into_iter().filter(|row| {
                let task = &row["summary"]["task"];
                row["attachments"].as_array().is_some_and(|images| !images.is_empty())
                    || task["cancelled"] == true || task["error"].is_string()
            }));
            rows.sort_by_cached_key(|row| std::cmp::Reverse(receipt_place(row)));
            rows.truncate(64);
            data["recent_media_receipts"] = Value::Array(rows);
        }
    }

    /// Removes a workspace plugin and all of its host state on tombstone delivery.
    pub fn remove_plugin_entry(&mut self, plugin_id: &str) {
        self.plugin_registrations.remove(plugin_id);
        self.plugin_registration_order.retain(|id| id != plugin_id);
        self.plugin_view_data.remove(plugin_id);
        self.plugin_live_state_seq.remove(plugin_id);
        self.plugin_docs
            .retain(|(_, pid, _, _), _| pid != plugin_id);
        self.pending_trust_requests.remove(plugin_id);
        self.prompted_trust_keys.retain(|(pid, _)| pid != plugin_id);
        self.reload_reloading.remove(plugin_id);
        self.reload_dismissed_hashes
            .retain(|(pid, _)| pid != plugin_id);
        if self
            .reload_success
            .as_ref()
            .is_some_and(|(pid, _, _)| pid == plugin_id)
        {
            self.reload_success = None;
        }
        if self
            .pending_trust_op
            .as_ref()
            .is_some_and(|(_, pid, _)| pid == plugin_id)
        {
            self.pending_trust_op = None;
        }
        if self
            .last_trust_error
            .as_ref()
            .is_some_and(|(pid, _, _)| pid == plugin_id)
        {
            self.last_trust_error = None;
        }
        self.pending_reload_ops
            .retain(|_, (pid, _)| pid != plugin_id);
        self.popover_expanded_details.remove(plugin_id);
        if self.popover_overflow_plugin.as_deref() == Some(plugin_id) {
            self.popover_overflow_plugin = None;
        }
        self.boundary.remove_plugin(plugin_id);
    }

    /// Loads a branch path snapshot returned by `GET /v1/sessions/{s}/branches/{b}`.
    pub fn load_path_snapshot(&mut self, snap: PathSnapshot) {
        let session_uid = snap.addr.session.clone();
        let branch_id = snap.addr.branch.clone();
        let same_session = self.session.as_ref().is_some_and(|s| s.uid == session_uid);
        let prev_pre_plan = if same_session {
            self.permissions.as_ref().and_then(|p| p.pre_plan_mode)
        } else {
            None
        };
        if !same_session {
            self.run_failures.clear();
        }
        match &snap.failure {
            Some(failure) => {
                self.run_failures
                    .insert(branch_id.clone(), (failure.run, failure.message.clone()));
            }
            None => {
                self.run_failures.remove(&branch_id);
            }
        }
        let listed = snap.branches.iter().find(|b| b.id == branch_id);
        let active = Branch {
            session_uid: session_uid.clone(),
            id: branch_id.clone(),
            name: listed.map_or_else(|| branch_id.clone(), |b| b.name.clone()),
            head_node_id: snap.head,
            rev: snap.rev,
            updated_ms: listed.map_or(0, |b| b.updated_ms),
        };
        let mut branches: Vec<Branch> = snap
            .branches
            .iter()
            .filter(|b| b.id != branch_id)
            .cloned()
            .collect();
        branches.insert(0, active);
        let stage_layout = snap.stage_layout;
        let rollback_files = snap.file_rollback_files;
        let usage = snap.usage;
        let context = snap.context;
        let mut permissions = snap.permissions;
        if let Some(perms) = permissions.as_mut()
            && perms.mode == PermissionMode::Plan
            && perms.pre_plan_mode.is_none()
        {
            perms.pre_plan_mode = prev_pre_plan;
        }
        let can_sign_out = snap.can_sign_out.unwrap_or_default();
        let workspace_root = snap.workspace.unwrap_or_default();
        let member = snap.member;
        let models = snap.models;
        let wired_limit_bytes = snap.wired_limit_bytes;
        let selection = snap.selection;
        let session_rules = snap.session_rules;
        let plan = snap.plan;
        let questions = snap.questions;
        let review = snap.review;
        let turn_summaries = snap.turn_summaries;
        let session_speed = snap.session_speed;
        self.load_snapshot(SessionSnapshot {
            session: SessionMeta {
                uid: session_uid.clone(),
                workspace_root,
                title: snap.title,
                active_branch: branch_id.clone(),
                created_ms: 0,
                archived: snap.archived,
            },
            branches,
            nodes: snap.nodes,
            execs: Vec::new(),
            last_seq: snap.last_seq,
            view_revision: snap.view_revision,
            plugins: snap.plugins,
            models: Vec::new(),
        });
        self.turn_summaries = turn_summaries.into_iter().map(|s| (s.turn_node_id, s)).collect();
        self.session_speed = session_speed;
        self.jobs = snap.jobs.into_iter().map(|job| (job.job_id.clone(), job)).collect();
        self.stage_layout_saved = stage_layout;
        self.usage = context
            .as_ref()
            .and_then(|ctx| ctx.used.map(|used| (used, ctx.window)))
            .or_else(|| usage.as_ref().map(|u| (u.used, u.size)));
        self.usage_detail = usage;
        self.context = context;
        self.models = models;
        self.wired_limit_bytes = wired_limit_bytes;
        self.model_selection = selection;
        self.permissions = permissions;
        self.can_sign_out = can_sign_out;
        self.member_view = member;
        if !same_session {
            self.session_meta_rev = None;
        }
        self.stream_fenced = false;
        for row in rollback_files {
            self.rollback_rows.entry(row.node_id).or_default().push(row);
        }
        self.wait_for = snap.run.as_ref().map(|run| (run.id, snap.wait_for.clone()));
        // A snapshot path has no run ids. A fork shares the denied call, so only the wait says whose it is.
        if let Some((run_id, edges)) = &self.wait_for {
            for call in edges.iter().filter(|edge| edge.kind == WaitKind::Approval).filter_map(|edge| edge.request_id) {
                if let Some(overlay) = self.execs.get_mut(&call).filter(|overlay| overlay.sandbox_offer().is_some()) {
                    overlay.record.run_id = *run_id;
                }
            }
        }
        if let Some(run) = snap.run {
            let phase = match run.status.as_str() {
                "running" => RunPhase::Running,
                "parked" => RunPhase::Parked,
                "aborted" => RunPhase::Aborted,
                "interrupted" => RunPhase::Interrupted,
                "failed" => RunPhase::Failed,
                "fenced" => RunPhase::Fenced,
                _ => RunPhase::Done,
            };
            if !matches!(phase, RunPhase::Running | RunPhase::Parked) {
                self.mark_run_terminal(run.id);
            }
            if phase == RunPhase::Failed {
                self.run_failures
                    .entry(branch_id.clone())
                    .or_insert_with(|| (run.id, "The run failed.".to_owned()));
            }
            if matches!(phase, RunPhase::Running | RunPhase::Parked) {
                self.active_runs.insert(
                    branch_id,
                    ActiveRunState {
                        run_id: run.id,
                        epoch: run.epoch.max(0) as u64,
                        phase,
                        turn_key: run.turn_key,
                        resume_turn_key: run.resume_turn_key,
                        started_ms: run.started_ms,
                        elapsed_s: 0,
                        streaming_text: String::new(),
                        streaming_reasoning: String::new(),
                        reasoning_collapsed: false,
                        active_tool_count: 0,
                        progress: None,
                    },
                );
            }
        }
        self.session_rules = session_rules;
        self.review = review;
        self.plan = plan.or_else(|| self.derive_plan_from_path());
        self.pending_questions = questions
            .into_iter()
            .map(|q| (q.call_node_id, q))
            .collect();
        for av in snap.approvals {
            self.approval_scope_tags.insert(av.approval.call_node_id, av.scope_tags);
            self.register_approval(av.source, av.approval, av.tool, av.args, av.session_rule, av.reason);
        }
        self.settle_handoff();
    }

    pub(crate) fn apply_job_update(&mut self, job: vf_harness_proto::jobs::JobView) {
        use vf_harness_proto::jobs::JobStatus;
        if job.status == JobStatus::Running {
            // A stop response can settle before a replayed start reaches this browser.
            if self.jobs.contains_key(&job.job_id) {
                return;
            }
        } else {
            self.live_output.remove(&job.call_node_id);
        }
        self.jobs.insert(job.job_id.clone(), job);
        self.job_revision = self.job_revision.wrapping_add(1);
    }

    pub(crate) fn running_jobs(&self) -> usize {
        self.jobs.values().filter(|job| job.status == vf_harness_proto::jobs::JobStatus::Running).count()
    }

    pub(crate) fn waiting_job(&self) -> Option<(&Node, &ExecOverlay)> {
        let run = self.active_runs.get(self.active_branch_id()?)?;
        if run.phase != RunPhase::Running
            || run.progress.as_ref().is_some_and(|p| !matches!(
                p.stage, RunProgressStage::RunningTool | RunProgressStage::WaitingJob { .. }
            ))
        {
            return None;
        }
        self.execs.iter().rev().find_map(|(&id, exec)| {
            (exec.tool_name == "job_wait"
                && (exec.record.run_id == 0 || exec.record.run_id == run.run_id)
                && matches!(exec.record.status, ExecStatus::Intent | ExecStatus::Approved))
                .then(|| self.nodes.get(&id).map(|node| (node, exec)))
                .flatten()
        })
    }

    /// Applies an ordered `ServerEventEnvelope` with epoch fencing and zero panics.
    pub fn apply_server_event(&mut self, env: ServerEventEnvelope) {
        if self.stream_fenced {
            return;
        }
        if env.seq > 0 && env.seq <= self.last_seq {
            return;
        }
        if env.seq > 0 {
            self.last_seq = env.seq;
            self.view_revision = self.view_revision.max(env.seq + 1);
        }
        self.connection = ConnectionStatus::Connected;

        match env.event {
            ServerEvent::PluginViewPatch(patch) => {
                self.apply_plugin_view_patch(patch);
            }
            ServerEvent::TokenDelta {
                session_uid,
                branch_id,
                run_id,
                epoch,
                delta,
            } => {
                if !self.matches_session(&session_uid) || self.terminal_runs.contains(&run_id) {
                    return;
                }
                let run = self.ensure_run_epoch(&branch_id, run_id, epoch);
                if let Some(active) = run {
                    active.streaming_text.push_str(&delta);
                    active.reasoning_collapsed = true;
                }
            }
            ServerEvent::ReasoningDelta {
                session_uid,
                branch_id,
                run_id,
                epoch,
                delta,
            } => {
                if !self.matches_session(&session_uid) || self.terminal_runs.contains(&run_id) {
                    return;
                }
                let run = self.ensure_run_epoch(&branch_id, run_id, epoch);
                if let Some(active) = run {
                    active.streaming_reasoning.push_str(&delta);
                    active.reasoning_collapsed = false;
                }
            }
            ServerEvent::NodeCommitted {
                session_uid,
                branch_id,
                node,
            } => {
                if !self.matches_session(&session_uid) {
                    return;
                }
                self.ingest_node_metadata(&node);
                let node_id = node.id;
                let parent_id = node.parent_id;
                let kind = node.kind;
                let call_node_id = node.call_node_id;
                self.nodes.insert(node_id, node);
                if matches!(kind, NodeKind::ToolResult | NodeKind::SkippedToolResult)
                    && let Some(cid) = call_node_id
                {
                    self.pending_questions.remove(&cid);
                    self.approval_scope_tags.remove(&cid);
                    if !self.jobs.values().any(|job| job.call_node_id == cid) {
                        self.live_output.remove(&cid);
                    }
                }
                if let Some(branch) = self.branches.get_mut(&branch_id) {
                    let should_advance =
                        branch.head_node_id.is_none() || parent_id == branch.head_node_id;
                    if should_advance {
                        branch.head_node_id = Some(node_id);
                    }
                }
                if let Some(run) = self.active_runs.get_mut(&branch_id) {
                    if matches!(
                        kind,
                        NodeKind::Reasoning | NodeKind::ToolCall | NodeKind::Assistant
                    ) {
                        run.streaming_reasoning.clear();
                    }
                    if kind == NodeKind::Assistant {
                        run.streaming_text.clear();
                    }
                }
                self.settle_handoff();
            }
            ServerEvent::BranchMoved {
                session_uid,
                branch_id,
                head_node_id,
                rev,
            } => {
                if !self.matches_session(&session_uid) {
                    return;
                }
                if let Some(branch) = self.branches.get_mut(&branch_id)
                    && rev >= branch.rev
                {
                    branch.head_node_id = head_node_id;
                    branch.rev = rev;
                }
                if self.active_branch_id() == Some(branch_id.as_str()) {
                    self.plan = self.derive_plan_from_path();
                }
                if matches!(&self.head_state, HeadState::Switching { target_branch } if target_branch == &branch_id)
                {
                    self.head_state = HeadState::Idle;
                }
                self.settle_handoff();
            }
            ServerEvent::DocPatch {
                session_uid,
                scope,
                plugin_id,
                branch_id,
                key,
                value,
            } => {
                if !self.matches_session(&session_uid) {
                    return;
                }
                if scope == "tool_live"
                    && let Some(call_id_str) = &key
                    && let Ok(call_node_id) = call_id_str.parse::<i64>()
                    && let Some(overlay) = self.execs.get_mut(&call_node_id)
                {
                    merge_json_object(&mut overlay.ui_details, &value);
                    overlay.sync_sandbox();
                    if overlay.sandbox_decision == SandboxDecisionState::None {
                        self.pending_sandbox_ops.retain(|_, call| *call != call_node_id);
                    }
                    return;
                }
                if scope == "plugin_trust" {
                    if branch_id
                        .as_deref()
                        .is_some_and(|branch| self.active_branch_id() != Some(branch))
                    {
                        return;
                    }
                    if value.get("removed").and_then(Value::as_bool) == Some(true) {
                        let target_id = value
                            .get("plugin_id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .unwrap_or(plugin_id.as_str());
                        self.remove_plugin_entry(target_id);
                        return;
                    }
                    if let Ok(reg) = serde_json::from_value::<PluginRegistration>(value.clone()) {
                        self.register_plugin_entry(reg);
                        return;
                    }
                }
                if scope == "plugin_reload" {
                    self.apply_plugin_reload_patch(&plugin_id, &value, 0);
                    return;
                }
                if scope == "stage_layout" {
                    if key.as_deref() == Some("saved")
                        && let Ok(layout) = serde_json::from_value::<StageLayoutRef>(value)
                    {
                        self.stage_layout_saved = layout;
                    }
                    return;
                }
                self.plugin_docs
                    .insert((scope, plugin_id, branch_id, key), value);
            }
            ServerEvent::UiRegistryUpdated {
                view_revision,
                slots: _,
            } => {
                self.view_revision = self.view_revision.max(view_revision);
            }
            ServerEvent::RunState {
                session_uid,
                branch_id,
                run_id,
                epoch,
                phase,
                turn_key,
                resume_turn_key,
            } => {
                if !self.matches_session(&session_uid) {
                    return;
                }
                let terminal = !matches!(phase, RunPhase::Running | RunPhase::Parked);
                if phase == RunPhase::Running
                    && self.run_failures.get(&branch_id).is_some_and(|(id, _)| *id != run_id)
                {
                    self.run_failures.remove(&branch_id);
                }
                if phase == RunPhase::Failed {
                    self.run_failures
                        .entry(branch_id.clone())
                        .or_insert_with(|| (run_id, "The run failed.".to_owned()));
                }
                if !terminal && self.terminal_runs.contains(&run_id) {
                    return;
                }
                if terminal {
                    self.mark_run_terminal(run_id);
                }
                let pending_summary = phase == RunPhase::Running && self.pending_summary_branch.as_deref() == Some(&branch_id);
                let mut cleared_wait = false;
                let mut current = false;
                if let Some(active) = self.ensure_run_epoch(&branch_id, run_id, epoch) {
                    current = true;
                    active.phase = phase;
                    if matches!(phase, RunPhase::Running | RunPhase::Parked)
                        && let Some(key) = turn_key
                    {
                        active.turn_key = Some(key);
                    }
                    active.resume_turn_key = if phase == RunPhase::Parked {
                        resume_turn_key
                    } else {
                        None
                    };
                    cleared_wait = phase != RunPhase::Parked;
                    if matches!(phase, RunPhase::Done | RunPhase::Failed | RunPhase::Fenced) {
                        active.streaming_text.clear();
                        active.streaming_reasoning.clear();
                    } else if matches!(phase, RunPhase::Aborted | RunPhase::Interrupted) {
                        active.streaming_reasoning.clear();
                    }
                    if pending_summary {
                        if active.turn_key.is_none() {
                            active.turn_key = Some(BRANCH_SUMMARY_TURN_KEY.to_owned());
                        }
                        self.pending_summary_branch = None;
                    }
                }
                if cleared_wait && self.wait_for.as_ref().is_some_and(|(id, _)| *id == run_id) {
                    self.wait_for = None;
                }
                if matches!(
                    phase,
                    RunPhase::Done
                        | RunPhase::Aborted
                        | RunPhase::Interrupted
                        | RunPhase::Failed
                        | RunPhase::Fenced
                ) {
                    self.pending_questions.retain(|_, q| q.run_id != run_id);
                    if current {
                        self.end_sandbox_offers(run_id);
                    }
                    for overlay in self.execs.values_mut() {
                        if overlay.record.run_id == run_id
                            && (overlay.needs_approval
                                || overlay.record.status == ExecStatus::Awaiting)
                        {
                            overlay.needs_approval = false;
                            overlay.pending_approval = None;
                            overlay.record.status = match phase {
                                RunPhase::Aborted | RunPhase::Interrupted | RunPhase::Fenced => {
                                    ExecStatus::Denied
                                }
                                RunPhase::Failed => ExecStatus::Failed,
                                RunPhase::Done => ExecStatus::Done,
                                RunPhase::Running | RunPhase::Parked => ExecStatus::Awaiting,
                            };
                            if matches!(
                                overlay.record.status,
                                ExecStatus::Failed | ExecStatus::Denied
                            ) {
                                overlay.is_error = true;
                            }
                        }
                    }
                }
                if matches!(phase, RunPhase::Done | RunPhase::Fenced) {
                    self.active_runs.remove(&branch_id);
                }
            }
            ServerEvent::ToolCallUpdated {
                session_uid,
                branch_id: _,
                run_id,
                call_node_id,
                tool,
                status,
            } => {
                if !self.matches_session(&session_uid) {
                    return;
                }
                let class = infer_exec_class(&tool);
                let overlay = self
                    .execs
                    .entry(call_node_id)
                    .or_insert_with(|| ExecOverlay {
                        record: ExecRecord {
                            call_node_id,
                            run_id,
                            class,
                            status,
                            final_args: None,
                            file_path: None,
                            before_recipe: None,
                            after_recipe: None,
                            receipt_recipe: None,
                        },
                        tool_name: tool.clone(),
                        duration_ms: None,
                        elapsed_s: None,
                        ui_details: json!({}),
                        raw_output: String::new(),
                        is_error: matches!(status, ExecStatus::Failed | ExecStatus::Denied),
                        needs_approval: status == ExecStatus::Awaiting,
                        denial_reason: None,
                        sandbox_blocked: None,
                        sandbox_failure: None,
                        sandbox_details: None,
                        sandbox_decision: SandboxDecisionState::None,
                        sandbox_allowed_once: false,
                        had_approval: status == ExecStatus::Awaiting,
                        interrupted: false,
                        adopted_from_branch: None,
                        pending_approval: None,
                        approval_reason: None,
                        approval_source: None,
                        session_rule: None,
                        approved_by_rule: None,
                        policy_blocked: None,
                    });
                overlay.tool_name = tool;
                overlay.record.run_id = run_id;
                overlay.record.class = class;
                overlay.record.status = status;
                overlay.needs_approval = status == ExecStatus::Awaiting;
                if status == ExecStatus::Awaiting {
                    overlay.had_approval = true;
                }
                overlay.is_error = matches!(status, ExecStatus::Failed | ExecStatus::Denied);
                if status != ExecStatus::Awaiting {
                    overlay.pending_approval = None;
                }
            }
            ServerEvent::UsageUpdated {
                session_uid,
                branch_id,
                used,
                size,
                input_tokens,
                output_tokens,
                cache_read_tokens,
                cache_write_tokens,
                session_speed,
                ..
            } => {
                if !self.matches_session(&session_uid) {
                    return;
                }
                // The sums cover the whole session, so a call on any branch moves them.
                if session_speed.is_some() {
                    self.session_speed = session_speed;
                }
                if self.active_branch_id() != Some(branch_id.as_str()) {
                    return;
                }
                self.usage = Some((used, size));
                if let Some(ctx) = self.context.as_mut() {
                    ctx.used = Some(used);
                    if ctx.window.is_none() && size.is_some() {
                        ctx.window = size;
                    }
                }
                self.usage_detail = Some(PathUsage {
                    used,
                    size,
                    window_source: self
                        .usage_detail
                        .as_ref()
                        .and_then(|u| u.window_source),
                    input_tokens,
                    output_tokens,
                    cache_read_tokens,
                    cache_write_tokens,
                    ..PathUsage::default()
                });
            }
            ServerEvent::ApprovalRequested {
                session_uid,
                branch_id,
                run_id,
                approval,
                tool,
                args,
                principal,
                session_rule,
                reason,
                scope_tags,
            } => {
                if !self.matches_session(&session_uid) {
                    return;
                }
                let source = ApprovalSource {
                    addr: SessionAddr {
                        session: session_uid,
                        branch: branch_id,
                    },
                    run_id,
                    principal,
                };
                self.approval_scope_tags.insert(approval.call_node_id, scope_tags);
                self.register_approval(source, approval, tool, args, session_rule, reason);
            }
            ServerEvent::RunProgress {
                session_uid,
                branch_id,
                run_id,
                epoch,
                stage,
                completed,
                total,
                percent,
                detail,
            } => {
                if !self.matches_session(&session_uid) || self.terminal_runs.contains(&run_id) {
                    return;
                }
                if let Some(active) = self.ensure_run_epoch(&branch_id, run_id, epoch) {
                    active.progress = Some(RunProgressState {
                        stage,
                        completed,
                        total,
                        percent,
                        detail,
                    });
                }
            }
            ServerEvent::FileRollbackSettled {
                session_uid,
                branch_id: _,
                node_id,
                outcomes,
            } => {
                if !self.matches_session(&session_uid) {
                    return;
                }
                self.apply_rollback_outcomes(node_id, &outcomes);
            }
            ServerEvent::ReviewUpdated {
                session_uid,
                branch_id,
                review,
            } => {
                if self.matches_session(&session_uid)
                    && self.active_branch_id() == Some(branch_id.as_str())
                {
                    self.review = Some(review);
                }
            }
            ServerEvent::TreeUpdated { session_uid, tree_rev, updated_siblings, turn_summary }
                if self.matches_session(&session_uid) =>
            {
                self.tree_rev = self.tree_rev.max(tree_rev);
                if let Some(summary) = turn_summary {
                    self.turn_summaries.insert(summary.turn_node_id, summary);
                }
                for update in updated_siblings {
                    let summary = self.turn_summaries.entry(update.turn_node_id).or_default();
                    summary.turn_node_id = update.turn_node_id;
                    summary.siblings = update.siblings;
                }
            }
            ServerEvent::TreeUpdated { .. } => {}
            ServerEvent::PlanUpdated {
                session_uid,
                branch_id,
                run_id: _,
                plan,
            } => {
                if !self.matches_session(&session_uid)
                    || self.active_branch_id() != Some(branch_id.as_str())
                {
                    return;
                }
                self.plan = (!plan.items.is_empty() || plan.title.is_some() || plan.summary.is_some())
                    .then_some(plan);
            }
            ServerEvent::UserQuestionRequested {
                session_uid,
                branch_id,
                run_id: _,
                request,
            } => {
                if !self.matches_session(&session_uid)
                    || self.active_branch_id() != Some(branch_id.as_str())
                {
                    return;
                }
                self.pending_questions.insert(request.call_node_id, request);
            }
            ServerEvent::JobUpdated { session_uid, job, .. } => {
                if self.matches_session(&session_uid) {
                    self.apply_job_update(job);
                }
            }
            ServerEvent::ExecOutputDelta { session_uid, branch_id, call_node_id, job_id, chunk } => {
                if !self.matches_session(&session_uid)
                    || self.active_branch_id() != Some(branch_id.as_str())
                {
                    return;
                }
                if let Some(id) = job_id {
                    let Some(job) = self.jobs.get(&id).filter(|job| {
                        job.call_node_id == call_node_id
                            && job.status == vf_harness_proto::jobs::JobStatus::Running
                    }) else { return };
                    self.live_output.entry(call_node_id)
                        .or_insert_with(|| crate::proc_popover::OutputTail::from_lines(&job.tail_lines, 200))
                        .push(&chunk);
                } else if self.execs.get(&call_node_id).is_some_and(|exec| {
                    exec.tool_name == "bash"
                        && matches!(exec.record.status, ExecStatus::Intent | ExecStatus::Approved)
                }) {
                    self.live_output.entry(call_node_id)
                        .or_insert_with(|| crate::proc_popover::OutputTail::from_lines(&[], 5))
                        .push(&chunk);
                }
            }
            ServerEvent::Error {
                code,
                message,
                pointer: _,
            } => {
                if code == "cas_conflict" || code == "stale_head" {
                    self.head_state = HeadState::Conflict {
                        message: message.clone(),
                    };
                    self.toast = Some(ToastMessage {
                        text: "This branch moved elsewhere. The tree is up to date.".to_owned(),
                        tone: ToastTone::Warning,
                    });
                } else if let Some((branch, run_id)) = self
                    .active_branch_id()
                    .and_then(|b| self.active_runs.get(b).map(|r| (b.to_owned(), r)))
                    .filter(|(_, r)| r.phase == RunPhase::Running)
                    .map(|(b, r)| (b, r.run_id))
                {
                    // The kernel logs a run's error just before it closes the run. The failure
                    // card shows it in full, so no toast repeats it.
                    self.run_failures.insert(branch, (run_id, message));
                } else {
                    self.toast = Some(ToastMessage {
                        text: message,
                        tone: ToastTone::Danger,
                    });
                }
            }
        }
    }

    /// Handles server `ActionResponse` including `stale_view` feedback.
    pub fn handle_action_response(&mut self, resp: ActionResponse) {
        match resp {
            ActionResponse::Accepted { op_id, rev } => {
                self.view_revision = self.view_revision.max(rev);
                self.pending_sandbox_ops.remove(&op_id);
                if let Some((pending_op, pid, hash)) = &self.pending_trust_op
                    && pending_op == &op_id
                {
                    let pid = pid.clone();
                    let hash = hash.clone();
                    self.pending_trust_op = None;
                    self.commit_plugin_trust(&pid, &hash);
                }
                if let Some((pid, target_hash)) = self.pending_reload_ops.remove(&op_id) {
                    self.reload_reloading.remove(&pid);
                    self.boundary.clear_reload_failure(&pid, &target_hash);
                    self.reload_success = Some((pid, target_hash, 0));
                }
            }
            ActionResponse::StaleView {
                expected_revision,
                current_revision,
            } => {
                self.view_revision = self.view_revision.max(current_revision);
                self.release_sandbox_ops();
                let msg = format!(
                    "View updated (rev {expected_revision} -> {current_revision}). Refresh and retry."
                );
                if self.fail_handoff(&msg) {
                    return;
                }
                if let Some((_, pid, _)) = self.pending_trust_op.take() {
                    self.last_trust_error = Some((pid, "stale_view".to_owned(), msg.clone()));
                }
                self.reload_reloading.clear();
                self.pending_reload_ops.clear();
                self.toast = Some(ToastMessage {
                    text: msg,
                    tone: ToastTone::Warning,
                });
            }
            ActionResponse::Rejected { code, message } => {
                self.release_sandbox_ops();
                if self.fail_handoff(&message) {
                    return;
                }
                if let Some((_, pid, _)) = self.pending_trust_op.take() {
                    let stage = if code.is_empty() {
                        "reload".to_owned()
                    } else {
                        code
                    };
                    self.last_trust_error = Some((pid, stage, message.clone()));
                }
                self.reload_reloading.clear();
                self.pending_reload_ops.clear();
                self.toast = Some(ToastMessage {
                    text: message,
                    tone: ToastTone::Danger,
                });
            }
        }
    }

    pub fn commit_plugin_trust(&mut self, plugin_id: &str, content_hash: &str) {
        self.trusted_hashes
            .insert((plugin_id.to_owned(), content_hash.to_owned()));
        self.pending_trust_requests.remove(plugin_id);
        self.boundary
            .set_needs_trust(plugin_id, content_hash, false);
        self.boundary.clear_reload_failure(plugin_id, content_hash);
        if let Some(reg) = self.plugin_registrations.get_mut(plugin_id) {
            reg.needs_trust = false;
            reg.reload_report = None;
        }
    }

    pub fn apply_plugin_reload_patch(&mut self, plugin_id: &str, value: &Value, now_ms: u64) {
        let status = value.get("status").and_then(Value::as_str).unwrap_or("");
        match status {
            "reloading" => {
                self.reload_reloading.insert(plugin_id.to_owned());
            }
            "succeeded" => {
                self.reload_reloading.remove(plugin_id);
                self.pending_reload_ops
                    .retain(|_, (pid, _)| pid != plugin_id);
                let new_hash = value
                    .get("content_hash")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                self.boundary.register_plugin(plugin_id, &new_hash);
                self.boundary.clear_reload_failure(plugin_id, &new_hash);
                self.reload_success = Some((plugin_id.to_owned(), new_hash, now_ms));
            }
            "failed" => {
                self.reload_reloading.remove(plugin_id);
                self.pending_reload_ops
                    .retain(|_, (pid, _)| pid != plugin_id);
                if let Ok(report) = serde_json::from_value::<ReloadReport>(
                    value.get("report").cloned().unwrap_or(Value::Null),
                ) {
                    let good_hash = value
                        .get("good_hash")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned)
                        .or_else(|| {
                            self.plugin_registrations
                                .get(plugin_id)
                                .map(|r| r.content_hash.clone())
                        })
                        .unwrap_or_default();
                    self.boundary
                        .record_reload_failure(plugin_id, &good_hash, report);
                }
            }
            "cancelled" => {
                self.reload_reloading.remove(plugin_id);
                self.pending_reload_ops
                    .retain(|_, (pid, _)| pid != plugin_id);
            }
            _ => {}
        }
    }

    /// Walks the causal path `root -> head_node_id` for `branch_id` in $O(\text{depth})$.
    pub fn branch_path(&self, branch_id: &str) -> Vec<&Node> {
        let Some(head_id) = self.branches.get(branch_id).and_then(|b| b.head_node_id) else {
            return Vec::new();
        };
        self.path_to_node(head_id)
    }

    /// Walks the causal path `root -> node_id` with a cycle guard.
    pub fn path_to_node(&self, node_id: i64) -> Vec<&Node> {
        let mut rev_path = Vec::new();
        let mut seen = BTreeSet::new();
        let mut cur = Some(node_id);
        while let Some(id) = cur {
            if !seen.insert(id) {
                break;
            }
            let Some(node) = self.nodes.get(&id) else {
                break;
            };
            rev_path.push(node);
            cur = node.parent_id;
        }
        rev_path.reverse();
        rev_path
    }

    pub fn active_branch_path(&self) -> Vec<&Node> {
        let Some(bid) = self.active_branch_id() else {
            return Vec::new();
        };
        self.branch_path(bid)
    }

    /// Switches `session.active_branch` in O(1) without inserting nodes or starting runs.
    pub fn checkout_branch(&mut self, branch_id: &str) -> Option<ClientIntent> {
        let branch_name = self.branches.get(branch_id)?.name.clone();
        let session = self.session.as_mut()?;
        session.active_branch = branch_id.to_owned();
        let session_uid = session.uid.clone();
        self.head_state = HeadState::Idle;
        self.toast = Some(ToastMessage {
            text: format!("On {branch_name}. Nothing was rerun."),
            tone: ToastTone::Default,
        });
        Some(ClientIntent::CheckoutBranch {
            session_uid,
            branch_id: branch_id.to_owned(),
        })
    }

    /// Requests a fork from the current branch. The server assigns its branch ID.
    pub fn fork_at_node(&mut self, node_id: i64) -> Option<ClientIntent> {
        let session = self.session.as_ref()?;
        let session_uid = session.uid.clone();
        let branch_id = session.active_branch.clone();
        let new_branch_name = loop {
            let name = format!("branch-{}", self.next_branch_counter);
            self.next_branch_counter = self.next_branch_counter.checked_add(1)?;
            if !self.branches.values().any(|branch| branch.name == name) {
                break name;
            }
        };
        let op_id = self.next_op_id();
        Some(ClientIntent::ForkBranch {
            session_uid,
            branch_id,
            node_id,
            new_branch_name,
            op_id,
        })
    }

    /// Checks whether a `ToolCall` on the active path is settled or waiting across sibling branches.
    pub fn parallel_call_status(&self, call_node_id: i64) -> ParallelCallBranchStatus {
        let active_path = self.active_branch_path();
        if active_path.iter().any(|n| {
            matches!(n.kind, NodeKind::ToolResult | NodeKind::SkippedToolResult)
                && n.call_node_id == Some(call_node_id)
        }) {
            return ParallelCallBranchStatus::SettledOnActive;
        }

        let active_bid = self.active_branch_id().unwrap_or("");
        if let Some(ov) = self.execs.get(&call_node_id) {
            let active_run_owns = self.active_runs.get(active_bid).is_some_and(|r| {
                r.run_id == ov.record.run_id
                    && matches!(r.phase, RunPhase::Running | RunPhase::Parked)
            });
            if (ov.needs_approval && ov.pending_approval.is_some())
                || active_run_owns
                || matches!(ov.record.status, ExecStatus::Unknown | ExecStatus::Approved)
            {
                return ParallelCallBranchStatus::SettledOnActive;
            }
        }
        for (bid, branch) in &self.branches {
            if bid == active_bid {
                continue;
            }
            let path = self.branch_path(bid);
            if let Some(res_node) = path
                .iter()
                .find(|n| n.kind == NodeKind::ToolResult && n.call_node_id == Some(call_node_id))
            {
                let overlay = self.execs.get(&call_node_id);
                let is_err = overlay.is_some_and(|o| {
                    o.is_error || o.denial_reason.is_some() || o.sandbox_blocked.is_some()
                }) || res_node
                    .meta
                    .as_ref()
                    .and_then(|m| m.get("is_error"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if is_err {
                    let denied = overlay
                        .is_some_and(|o| o.denial_reason.is_some() || o.sandbox_blocked.is_some());
                    return ParallelCallBranchStatus::FailedOrDeniedOnOther {
                        branch_name: branch.name.clone(),
                        denied,
                    };
                }
                return ParallelCallBranchStatus::ResultReadyOnOther {
                    branch_name: branch.name.clone(),
                    duration_ms: overlay.and_then(|o| o.duration_ms),
                };
            }
            if path.iter().any(|n| n.id == call_node_id)
                && self
                    .active_runs
                    .get(bid)
                    .is_some_and(|r| r.phase == RunPhase::Running)
            {
                return ParallelCallBranchStatus::RunningOnOther {
                    branch_name: branch.name.clone(),
                };
            }
        }

        if self.execs.get(&call_node_id).is_some_and(|ov| {
            ov.sandbox_details.is_some()
                || ov.sandbox_blocked.is_some()
                || ov.sandbox_failure.is_some()
                || ov.had_approval
        }) {
            return ParallelCallBranchStatus::SettledOnActive;
        }

        ParallelCallBranchStatus::NotRun
    }

    /// Adopts a completed `exec` receipt from `source_branch` without re-executing the tool.
    pub fn adopt_receipt(
        &mut self,
        call_node_id: i64,
        source_branch: &str,
    ) -> Option<ClientIntent> {
        let session_uid = self.session.as_ref()?.uid.clone();
        let branch_id = self.session.as_ref()?.active_branch.clone();
        let op_id = self.next_op_id();
        Some(ClientIntent::AdoptReceipt {
            session_uid,
            branch_id,
            call_node_id,
            source_branch: source_branch.to_owned(),
            op_id,
        })
    }

    /// Returns any late completed `ToolResult` branch name if `call_node_id` was skipped on active.
    pub fn late_receipt_branch(&self, call_node_id: i64) -> Option<String> {
        let active_bid = self.active_branch_id().unwrap_or("");
        for (bid, branch) in &self.branches {
            if bid == active_bid {
                continue;
            }
            if self
                .branch_path(bid)
                .iter()
                .any(|n| n.kind == NodeKind::ToolResult && n.call_node_id == Some(call_node_id))
            {
                return Some(branch.name.clone());
            }
        }
        None
    }

    /// True when the client is inspecting a team member session in strictly read-only mode.
    pub fn is_read_only_member(&self) -> bool {
        self.member_view.is_some()
    }

    /// Exits the read-only member detail view back to the team or normal view.
    pub fn close_member_view(&mut self) {
        self.member_view = None;
    }

    /// True when the active branch is idle and ready for fork-and-edit actions.
    pub fn can_fork_edit(&self) -> bool {
        if self.is_read_only_member() {
            return false;
        }
        let Some(branch_id) = self.active_branch_id() else {
            return false;
        };
        !self.active_runs.contains_key(branch_id)
            && self
                .wait_for
                .as_ref()
                .is_none_or(|(_, items)| items.is_empty())
            && self.active_approval().is_none()
    }

    /// Requests a model or reasoning-effort change for the next run of an idle branch.
    /// Switching to a different model clears any cached context window denominator so the UI
    /// never displays the previous model's window size.
    pub fn select_model(&mut self, model: String, effort: Option<String>) -> Option<ClientIntent> {
        let session_uid = self.session.as_ref()?.uid.clone();
        let branch_id = self.active_branch_id()?.to_owned();
        if self.active_runs.contains_key(&branch_id) {
            self.toast = Some(ToastMessage {
                text: "Wait for the current run to finish before switching models.".to_owned(),
                tone: ToastTone::Warning,
            });
            return None;
        }
        let expected_head = self.branches.get(&branch_id).and_then(|b| b.head_node_id);
        let model_changed = self
            .model_selection
            .as_ref()
            .is_none_or(|sel| sel.model != model);
        if model_changed {
            self.usage = self.usage.map(|(used, _)| (used, None));
            if let Some(detail) = self.usage_detail.as_mut() {
                detail.size = None;
                detail.window_source = None;
            }
            if let Some(ctx) = self.context.as_mut() {
                ctx.window = None;
                ctx.soft = None;
                ctx.hard = None;
                ctx.effective = None;
            }
        }
        let op_id = self.next_op_id();
        Some(ClientIntent::SelectModel {
            session_uid,
            branch_id,
            expected_head,
            model,
            effort,
            op_id,
        })
    }

    /// Returns `(used, window, effective_line)` preferring `context.used` over branch `usage.used`
    /// so a post-handoff reset is never masked by older usage records.
    pub fn effective_context_meter(&self) -> Option<(u64, Option<u64>, Option<u64>)> {
        if let Some(ctx) = &self.context {
            if let Some(used) = ctx.used {
                let effective = ctx.effective.or_else(|| {
                    ctx.window.map(|w| {
                        u64::try_from(u128::from(w) * u128::from(ctx.ratio.min(100)) / 100)
                            .unwrap_or(w)
                    })
                });
                return Some((used, ctx.window, effective));
            }
        }
        self.usage.map(|(used, size)| (used, size, None))
    }

    /// Updates the branch context threshold policy via `KernelCommand::SetConfig("context")`.
    /// When a run is active, the kernel queues the limits for the next safe step and `pending`
    /// shows them until then.
    pub fn set_context_limits(&mut self, limits: PathContextLimits) -> Option<ClientIntent> {
        if let Some(ratio) = limits.ratio {
            if !(1..=100).contains(&ratio) {
                self.toast = Some(ToastMessage {
                    text: "Context threshold ratio must be between 1% and 100%.".to_owned(),
                    tone: ToastTone::Warning,
                });
                return None;
            }
        }
        if limits.cap == Some(0) {
            self.toast = Some(ToastMessage {
                text: "Context token cap must be greater than zero.".to_owned(),
                tone: ToastTone::Warning,
            });
            return None;
        }
        let session_uid = self.session.as_ref()?.uid.clone();
        let branch_id = self.active_branch_id()?.to_owned();
        if self.active_runs.contains_key(&branch_id) {
            if let Some(ctx) = self.context.as_mut() {
                let prev = ctx.pending.clone().unwrap_or_default();
                ctx.pending = Some(PathContextLimits {
                    cap: limits.cap.or(prev.cap),
                    ratio: limits.ratio.or(prev.ratio),
                    reserve: limits.reserve.or(prev.reserve),
                });
            }
        }
        let op_id = self.next_op_id();
        Some(ClientIntent::SetContextConfig {
            session_uid,
            branch_id,
            limits,
            op_id,
        })
    }

    /// Requests a manual handoff compaction checkpoint on an idle branch. The stream shows the
    /// hand off at once and keeps it until its checkpoint lands or the request fails.
    pub fn request_handoff(&mut self) -> Option<ClientIntent> {
        let session_uid = self.session.as_ref()?.uid.clone();
        let branch = self.active_branch()?;
        let (branch_id, head) = (branch.id.clone(), branch.head_node_id);
        if self.active_runs.contains_key(&branch_id) {
            self.toast = Some(ToastMessage {
                text: "Wait for the current run to finish before handing off.".to_owned(),
                tone: ToastTone::Warning,
            });
            return None;
        }
        if self.handoff_writing() {
            return None;
        }
        self.handoff = Some(HandoffRequest { session_uid: session_uid.clone(), branch_id: branch_id.clone(), head, failed: None });
        let op_id = self.next_op_id();
        Some(ClientIntent::Compact {
            session_uid,
            branch_id,
            op_id,
        })
    }

    /// The hand off of the active branch while its checkpoint has not landed: `Some(None)` while
    /// it is written, `Some(Some(reason))` after it failed.
    pub fn visible_handoff(&self) -> Option<Option<&str>> {
        let request = self.handoff.as_ref()?;
        let branch = self.active_branch()?;
        let current = self.session.as_ref().is_some_and(|s| s.uid == request.session_uid) && branch.id == request.branch_id;
        (current && !self.handoff_landed(request)).then_some(request.failed.as_deref())
    }

    pub fn handoff_writing(&self) -> bool {
        self.visible_handoff() == Some(None)
    }

    fn handoff_landed(&self, request: &HandoffRequest) -> bool {
        self.branch_path(&request.branch_id).iter()
            .any(|node| node.kind == NodeKind::Compaction && request.head.is_none_or(|head| node.id > head))
    }

    /// Forgets the request once its checkpoint is on the branch, or once a failed request's
    /// branch moved on, so a later rewind cannot bring the row back.
    fn settle_handoff(&mut self) {
        let moved = |request: &HandoffRequest| request.failed.is_some()
            && self.branches.get(&request.branch_id).is_some_and(|branch| branch.head_node_id != request.head);
        if self.handoff.as_ref().is_some_and(|request| self.handoff_landed(request) || moved(request)) {
            self.handoff = None;
        }
    }

    /// Drops late events and probes when the stream can no longer update this address.
    pub fn fence_stream(&mut self, status: ConnectionStatus) {
        self.stream_fenced = true;
        self.release_sandbox_ops();
        self.context_probe = None;
        self.plugin_live_state_seq.clear();
        self.connection = status;
    }

    /// Captures the current `(session, branch, head, rev, model)` version fence for context probing.
    pub fn current_probe_fence(&self) -> Option<ContextProbeFence> {
        let session_uid = self.session.as_ref()?.uid.clone();
        let branch = self.active_branch()?;
        let model = self
            .model_selection
            .as_ref()
            .map(|m| m.model.clone())
            .or_else(|| self.context.as_ref().map(|c| c.model.clone()))
            .filter(|m| !m.is_empty());
        Some(ContextProbeFence {
            session_uid,
            branch_id: branch.id.clone(),
            head_node_id: branch.head_node_id,
            branch_rev: branch.rev,
            model,
        })
    }

    /// Applies an on-demand context cache probe response only when the active session, branch,
    /// head node, branch revision, and selected model still match and the stream is not fenced.
    pub fn apply_context_probe(
        &mut self,
        session_uid: &str,
        branch_id: &str,
        probe: ContextProbeResult,
    ) -> bool {
        if self.stream_fenced {
            return false;
        }
        let Some(cur) = self.current_probe_fence() else {
            return false;
        };
        if cur.session_uid != session_uid
            || cur.branch_id != branch_id
            || cur.head_node_id != probe.head_node_id
            || cur.branch_rev != probe.branch_rev
        {
            return false;
        }
        if let Some(expected_model) = cur.model.as_deref()
            && probe.model.as_deref() != Some(expected_model)
        {
            return false;
        }
        self.context_probe = Some((cur, probe));
        true
    }

    /// Returns the cached probe result only when it is still valid for the current fence and
    /// carries an explicit `Estimated` reusable token count (unknown/disabled results are omitted).
    pub fn visible_context_probe(&self) -> Option<&ContextProbeResult> {
        if self.stream_fenced {
            return None;
        }
        let (fence, probe) = self.context_probe.as_ref()?;
        if self.current_probe_fence().as_ref() != Some(fence) {
            return None;
        }
        if probe.status != CacheProbeStatus::Estimated || probe.reusable_tokens.is_none() {
            return None;
        }
        Some(probe)
    }

    /// Marks the hand off in flight as failed. The branch keeps its context, and the stream row
    /// shows `reason` with `Retry`. Returns false when no hand off was waiting.
    fn fail_handoff(&mut self, reason: &str) -> bool {
        let Some(request) = self.handoff.as_mut().filter(|request| request.failed.is_none()) else { return false };
        request.failed = Some(if reason.trim().is_empty() { "Hand off failed".to_owned() } else { reason.trim().to_owned() });
        true
    }

    /// Returns true when the ancestor prefix up to `parent_node_id` already reaches or exceeds
    /// the resolved hard context line, so fork-and-edit can warn before submitting.
    pub fn prefix_exceeds_hard_line(&self, parent_node_id: Option<i64>) -> bool {
        let Some(ctx) = &self.context else {
            return false;
        };
        let Some(hard) = ctx.hard.filter(|&h| h > 0) else {
            return false;
        };
        let Some(target) = parent_node_id else {
            return false;
        };
        let active_head = self
            .active_branch_id()
            .and_then(|bid| self.branches.get(bid))
            .and_then(|b| b.head_node_id);
        if active_head == Some(target) {
            if let Some(used) = ctx.used {
                return used >= hard;
            }
        }
        let mut cursor = Some(target);
        let mut bytes: u64 = 0;
        let mut hops = 0usize;
        while let Some(id) = cursor {
            if hops > 4096 {
                break;
            }
            hops += 1;
            let Some(node) = self.nodes.get(&id) else {
                break;
            };
            bytes = bytes.saturating_add(node.body.len() as u64);
            if node.kind == NodeKind::Compaction {
                break;
            }
            cursor = node.parent_id;
        }
        bytes.div_ceil(4) >= hard
    }

    /// Updates a `$local` key for `instance_id` at zero network round-trip latency.
    pub fn set_local_value(&mut self, instance_id: &str, key: &str, value: Value) {
        let entry = self
            .local_states
            .entry(instance_id.to_owned())
            .or_insert_with(|| Value::Object(Map::new()));
        if let Value::Object(map) = entry {
            map.insert(key.to_owned(), value);
        } else {
            let mut map = Map::new();
            map.insert(key.to_owned(), value);
            *entry = Value::Object(map);
        }
    }

    pub fn toggle_local_bool(&mut self, instance_id: &str, key: &str, default_val: bool) {
        let cur = self
            .local_states
            .get(instance_id)
            .and_then(|v| v.get(key))
            .and_then(Value::as_bool)
            .unwrap_or(default_val);
        self.set_local_value(instance_id, key, json!(!cur));
    }

    /// Notes one failed instance in the open render pass.
    pub fn record_slot_failure(
        &mut self,
        plugin_id: &str,
        content_hash: &str,
        diag: SlotDiagnostic,
    ) {
        self.boundary.note_failure(plugin_id, content_hash, diag);
    }

    /// Remembers a run that reached a terminal state. Late volatile deltas for it are dropped.
    pub fn mark_run_terminal(&mut self, run_id: i64) {
        self.terminal_runs.insert(run_id);
        while self.terminal_runs.len() > TERMINAL_RUNS_KEPT {
            let Some(oldest) = self.terminal_runs.iter().next().copied() else {
                break;
            };
            self.terminal_runs.remove(&oldest);
        }
    }

    /// Notes one evaluated instance in the open render pass.
    pub fn note_slot_evaluated(&mut self, plugin_id: &str, content_hash: &str) {
        self.boundary.note_evaluated(plugin_id, content_hash);
    }

    /// Merges kernel outcomes into the projected rows of one rollback record.
    pub fn apply_rollback_outcomes(&mut self, node_id: i64, outcomes: &[FileRollbackOutcomeEntry]) {
        let rows = self.rollback_rows.entry(node_id).or_default();
        for entry in outcomes {
            let state = if entry.outcome == FileRollbackOutcome::Pending {
                FileRollbackFileState::Intent
            } else {
                FileRollbackFileState::Done
            };
            if let Some(row) = rows.iter_mut().find(|r| r.path == entry.path) {
                // The settlement event can arrive before the command response.
                if state == FileRollbackFileState::Intent && row.state != state {
                    continue;
                }
                row.state = state;
                row.outcome = Some(entry.outcome);
                if entry.saved_blob_hash.is_some() {
                    row.saved_blob_hash = entry.saved_blob_hash.clone();
                }
                row.error = entry.error.clone();
                if !entry.preserved.is_empty() {
                    row.preserved = entry.preserved.clone();
                }
            } else {
                rows.push(FileRollbackFileRow {
                    node_id,
                    path: entry.path.clone(),
                    state,
                    outcome: Some(entry.outcome),
                    saved_blob_hash: entry.saved_blob_hash.clone(),
                    error: entry.error.clone(),
                    preserved: entry.preserved.clone(),
                });
            }
        }
    }

    /// Parses the immutable metadata of a rollback record node.
    pub fn rollback_meta(&self, node_id: i64) -> Option<FileRollbackMeta> {
        let node = self.nodes.get(&node_id)?;
        if node.kind != NodeKind::FileRollback {
            return None;
        }
        serde_json::from_value(node.meta.clone()?).ok()
    }

    /// Maps each step on the active path that a rollback record covers to that record.
    pub fn rolled_back_steps(&self) -> BTreeMap<i64, i64> {
        let path = self.active_branch_path();
        let mut out = BTreeMap::new();
        for node in &path {
            if node.kind != NodeKind::FileRollback {
                continue;
            }
            let Some(meta) = self.rollback_meta(node.id) else {
                continue;
            };
            let start = meta
                .range
                .anchor_node_id
                .and_then(|a| path.iter().position(|n| n.id == a))
                .map_or(0, |p| p + 1);
            let Some(end) = path.iter().position(|n| n.id == meta.range.tip_node_id) else {
                continue;
            };
            for step in path.iter().take(end + 1).skip(start) {
                out.insert(step.id, node.id);
            }
        }
        out
    }

    /// Step number of a node on the active path, counting from 1.
    pub fn step_index(&self, node_id: i64) -> Option<u64> {
        self.active_branch_path()
            .iter()
            .filter(|n| n.kind != NodeKind::System)
            .position(|n| n.id == node_id)
            .map(|p| p as u64 + 1)
    }

    /// Whether rolling back to before `node_id` would touch a file: an `fs_write` call sits on the
    /// active path from that node to the head.
    pub fn range_has_fs_write(&self, node_id: i64) -> bool {
        let path = self.active_branch_path();
        let Some(pos) = path.iter().position(|n| n.id == node_id) else {
            return false;
        };
        path.iter().skip(pos).any(|n| {
            n.kind == NodeKind::ToolCall
                && self
                    .execs
                    .get(&n.id)
                    .is_some_and(|e| e.record.class == ExecClass::FsWrite)
        })
    }

    /// Distinct files that `fs_write` calls after `node_id` up to `tip` changed.
    pub fn files_changed_between(&self, node_id: i64, tip: i64) -> usize {
        let path = self.path_to_node(tip);
        let Some(pos) = path.iter().position(|n| n.id == node_id) else {
            return 0;
        };
        let files: BTreeSet<String> = path
            .iter()
            .skip(pos + 1)
            .filter(|n| n.kind == NodeKind::ToolCall)
            .filter_map(|n| self.execs.get(&n.id))
            .filter(|e| e.record.class == ExecClass::FsWrite)
            .filter_map(|e| e.record.file_path.clone())
            .collect();
        files.len()
    }

    /// Whether any run of this workspace is running or parked, so a rollback must wait.
    pub fn run_blocks_rollback(&self) -> bool {
        self.active_runs
            .values()
            .any(|r| matches!(r.phase, RunPhase::Running | RunPhase::Parked))
    }

    /// Whether a branch has a run that is still running or parked. A stopped or failed run stays in
    /// `active_runs` for display and must not hold back a new run.
    pub fn branch_has_live_run(&self, branch_id: &str) -> bool {
        self.active_runs
            .get(branch_id)
            .is_some_and(|r| matches!(r.phase, RunPhase::Running | RunPhase::Parked))
    }

    pub(crate) fn matches_session(&self, session_uid: &str) -> bool {
        self.session.as_ref().is_some_and(|s| s.uid == session_uid)
    }

    fn ensure_run_epoch(
        &mut self,
        branch_id: &str,
        run_id: i64,
        epoch: u64,
    ) -> Option<&mut ActiveRunState> {
        if let Some(existing) = self.active_runs.get(branch_id)
            && existing.epoch > epoch
        {
            return None;
        }
        let entry = self
            .active_runs
            .entry(branch_id.to_owned())
            .or_insert_with(|| ActiveRunState {
                run_id,
                epoch,
                phase: RunPhase::Running,
                turn_key: None,
                resume_turn_key: None,
                started_ms: 0,
                elapsed_s: 0,
                streaming_text: String::new(),
                streaming_reasoning: String::new(),
                reasoning_collapsed: false,
                active_tool_count: 0,
                progress: None,
            });
        if epoch > entry.epoch || run_id != entry.run_id {
            if run_id != entry.run_id {
                entry.turn_key = None;
            }
            entry.run_id = run_id;
            entry.epoch = epoch;
            entry.phase = RunPhase::Running;
            entry.resume_turn_key = None;
            entry.streaming_text.clear();
            entry.streaming_reasoning.clear();
            entry.reasoning_collapsed = false;
        }
        Some(entry)
    }

    /// Applies the actionable values carried by a live or restored approval receipt.
    fn register_approval(
        &mut self,
        source: ApprovalSource,
        approval: ApprovalId,
        tool: String,
        args: Value,
        session_rule: Option<SessionRuleView>,
        reason: Option<String>,
    ) {
        let call_id = approval.call_node_id;
        let run_id = source.run_id;
        let class = infer_exec_class(&tool);
        let file_path = args.get("path").and_then(Value::as_str).map(str::to_owned);
        if !self.execs.contains_key(&call_id) {
            self.ingest_exec_record(ExecRecord {
                call_node_id: call_id,
                run_id,
                class,
                status: ExecStatus::Awaiting,
                final_args: None,
                file_path: None,
                before_recipe: None,
                after_recipe: None,
                receipt_recipe: None,
            });
        }
        if let Some(overlay) = self.execs.get_mut(&call_id) {
            overlay.tool_name = tool;
            overlay.record.run_id = run_id;
            overlay.record.class = class;
            overlay.record.status = ExecStatus::Awaiting;
            overlay.record.file_path = file_path;
            overlay.needs_approval = true;
            overlay.had_approval = true;
            overlay.pending_approval = Some(approval);
            overlay.approval_source = Some(source);
            overlay.session_rule = session_rule;
            overlay.approval_reason = reason;
            overlay.is_error = false;
            overlay.ui_details = synthesize_tool_ui_details(
                &overlay.tool_name,
                &args,
                &overlay.raw_output,
                false,
                overlay.duration_ms,
            );
            overlay.record.final_args = Some(args);
        }
    }

    /// All currently awaiting approvals across the active branch and its child tasks.
    pub fn pending_approvals(&self) -> Vec<(i64, &ExecOverlay)> {
        self.execs
            .iter()
            .filter_map(|(&call_id, overlay)| {
                (overlay.needs_approval && overlay.pending_approval.is_some())
                    .then_some((call_id, overlay))
            })
            .collect()
    }

    /// The primary pending approval targeted by composer actions such as `Deny and steer`.
    pub fn active_approval(&self) -> Option<(i64, &ExecOverlay)> {
        if self.is_read_only_member() {
            return None;
        }
        self.external_approval().or_else(|| {
            self.execs.iter().find_map(|(&call_id, overlay)| {
                (overlay.needs_approval
                    && overlay.pending_approval.is_some()
                    && self.nodes.contains_key(&call_id))
                .then_some((call_id, overlay))
            })
        })
    }

    pub fn external_approval(&self) -> Option<(i64, &ExecOverlay)> {
        if self.is_read_only_member() {
            return None;
        }
        if let Some(call_id) = self.external_approval_call
            && let Some(overlay) = self.execs.get(&call_id)
            && self.is_external_approval(call_id, overlay)
        {
            return Some((call_id, overlay));
        }
        self.execs.iter().find_map(|(&call_id, overlay)| {
            self.is_external_approval(call_id, overlay)
                .then_some((call_id, overlay))
        })
    }

    fn is_external_approval(&self, call_id: i64, overlay: &ExecOverlay) -> bool {
        overlay.needs_approval
            && overlay.pending_approval.is_some()
            && !self.nodes.contains_key(&call_id)
    }

    pub(crate) fn keep_external_approval(&mut self, previous: Option<i64>) {
        self.external_approval_call = previous;
        self.external_approval_call = self.external_approval().map(|(call_id, _)| call_id);
    }

    /// What the Pulse Bar may show for a pending approval whose card is out of view. Only a shell
    /// call previews its command. Only a plain `bash` call of this branch, with no reason and no
    /// scope beyond its tool, may be allowed from the bar.
    pub(crate) fn hidden_approval(&self, approval: &ApprovalId) -> Option<HiddenApproval> {
        let call_id = approval.call_node_id;
        if self.visible_approval(call_id) != Some(approval) {
            // A sandbox denial has no command to show and is answered on its card.
            return Some(HiddenApproval { approval: approval.clone(), command: String::new(), allow_inline: false });
        }
        let approval = approval.clone();
        let exec = self.execs.get(&call_id)?;
        let tool = exec.tool_name.as_str();
        let command = if matches!(tool, "bash" | "job_start") {
            let meta_args = self.nodes.get(&call_id).and_then(|node| node.meta.as_ref()?.get("args"));
            let args = exec.record.final_args.as_ref().filter(|v| !v.is_null()).or(meta_args).unwrap_or(&exec.ui_details);
            args.get("command").or_else(|| args.get("cmd")).and_then(Value::as_str).unwrap_or_default().to_owned()
        } else {
            String::new()
        };
        let active = self.active_branch_id().unwrap_or("main");
        let allow_inline = tool == "bash"
            && exec.approval_source.as_ref().is_none_or(|source| source.addr.branch == active)
            && exec.approval_reason.as_deref().is_none_or(|reason| reason.trim().is_empty())
            && self.approval_scope_tags.get(&call_id).is_none_or(|tags| tags.iter().all(|tag| tag == tool));
        Some(HiddenApproval { approval, command, allow_inline })
    }

    /// Whether a run of `branch_id` is running or parked, apart from a branch summary run.
    pub(crate) fn turn_run_alive(&self, branch_id: &str) -> bool {
        self.active_runs.get(branch_id).is_some_and(|run| matches!(run.phase, RunPhase::Running | RunPhase::Parked))
            && !self.run_is_summary(branch_id)
    }

    /// Whether the live run of `branch_id` itself waits on the sandbox denial of `call`. A fork
    /// keeps the denied call on its path, but its own runs never wait on it.
    pub(crate) fn sandbox_waits(&self, branch_id: &str, call: i64) -> bool {
        self.turn_run_alive(branch_id)
            && self.active_runs.get(branch_id).zip(self.execs.get(&call)).is_some_and(|(run, overlay)| {
                overlay.sandbox_offer().is_some() && overlay.record.run_id == run.run_id
            })
    }

    /// Calls of `branch_id` whose sandbox denial waits for the reader. The grant never enters
    /// `pending_approval`, so approval shortcuts cannot answer it.
    pub(crate) fn branch_sandbox_denials(&self, branch_id: &str) -> Vec<i64> {
        let waits = |call: &i64| self.sandbox_waits(branch_id, *call);
        if self.is_read_only_member() || !self.execs.keys().any(waits) {
            return Vec::new();
        }
        self.branch_path(branch_id).iter().map(|node| node.id).filter(waits).collect()
    }

    pub(crate) fn branch_has_sandbox_grant(&self, branch_id: &str) -> bool {
        !self.branch_sandbox_denials(branch_id).is_empty()
    }

    pub(crate) fn active_sandbox_denials(&self) -> Vec<i64> {
        self.branch_sandbox_denials(self.active_branch_id().unwrap_or("main"))
    }

    pub(crate) fn has_pending_sandbox_grant(&self) -> bool {
        !self.active_sandbox_denials().is_empty()
    }

    /// Whether the reader may answer the sandbox denial of `call`: it waits and no answer is on its way.
    pub(crate) fn sandbox_answerable(&self, call: i64) -> bool {
        self.active_sandbox_denials().contains(&call)
            && self.execs.get(&call).is_some_and(|overlay| overlay.sandbox_decision == SandboxDecisionState::None)
    }

    /// Drops the offers of an ended run. The kernel drops them with the run and sends no patch.
    fn end_sandbox_offers(&mut self, run_id: i64) {
        for (call, overlay) in &mut self.execs {
            if overlay.record.run_id == run_id && overlay.sandbox_offer().is_some() {
                overlay.ui_details["sandbox"]["grant"] = Value::Null;
                overlay.sync_sandbox();
                self.pending_sandbox_ops.retain(|_, pending| pending != call);
            }
        }
    }

    /// Records an answer to a waiting sandbox denial. Returns false when it takes no answer.
    pub(crate) fn record_sandbox_op(&mut self, op_id: &str, call: i64, decision: SandboxDecisionState) -> bool {
        if !self.sandbox_answerable(call) {
            return false;
        }
        if let Some(overlay) = self.execs.get_mut(&call) {
            overlay.sandbox_decision = decision;
        }
        self.pending_sandbox_ops.insert(op_id.to_owned(), call);
        true
    }

    /// Makes the buttons of every unanswered sandbox command work again.
    fn release_sandbox_ops(&mut self) {
        for call in std::mem::take(&mut self.pending_sandbox_ops).into_values() {
            if let Some(overlay) = self.execs.get_mut(&call) {
                overlay.sandbox_decision = SandboxDecisionState::None;
            }
        }
    }

    pub(crate) fn visible_approval(&self, call_id: i64) -> Option<&ApprovalId> {
        let overlay = self.execs.get(&call_id)?;
        if !overlay.needs_approval
            || (!self.nodes.contains_key(&call_id)
                && self
                    .external_approval()
                    .is_none_or(|(visible, _)| visible != call_id))
        {
            return None;
        }
        overlay.pending_approval.as_ref()
    }

    /// The key that steers the active run of `branch_id`. `None` when this client does not know
    /// how the run was started, so nothing guesses a key.
    pub fn run_turn_key(&self, branch_id: &str) -> Option<&str> {
        let run = self.active_runs.get(branch_id)?;
        run.turn_key
            .as_deref()
            .or_else(|| self.run_turn_keys.get(&run.run_id).map(String::as_str))
    }

    /// Whether the running run of `branch_id` writes a branch summary, which cannot be steered.
    pub fn run_is_summary(&self, branch_id: &str) -> bool {
        self.active_runs.get(branch_id).is_some_and(|run| run.phase == RunPhase::Running)
            && self.run_turn_key(branch_id) == Some(BRANCH_SUMMARY_TURN_KEY)
    }

    /// Records the key of a run this client started.
    pub fn remember_run_turn_key(&mut self, run_id: i64, turn_key: String) {
        if self.run_turn_keys.len() >= TERMINAL_RUNS_KEPT {
            self.run_turn_keys.pop_first();
        }
        self.run_turn_keys.insert(run_id, turn_key);
    }

    /// What the parked run of `branch_id` waits for. A driver park carries its resume key. Other
    /// waits come from the snapshot's edges for the same run, or from a subtask on the path that
    /// has not reported back.
    pub fn run_wait(&self, branch_id: &str) -> Option<RunWait> {
        let run = self
            .active_runs
            .get(branch_id)
            .filter(|run| run.phase == RunPhase::Parked)?;
        if let Some(key) = run.resume_turn_key.clone() {
            return Some(RunWait::User {
                resume_turn_key: key,
            });
        }
        let edges = self
            .wait_for
            .as_ref()
            .filter(|(id, _)| *id == run.run_id)
            .map(|(_, edges)| edges.as_slice())
            .unwrap_or_default();
        if let Some(target) = edges
            .iter()
            .find(|edge| edge.kind == WaitKind::Join)
            .and_then(|edge| edge.target.clone())
            .or_else(|| self.open_subtask_branch(branch_id))
        {
            return Some(RunWait::Join { branch: target });
        }
        if edges.iter().any(|edge| edge.kind == WaitKind::Question) || self.has_pending_question() {
            return Some(RunWait::Question);
        }
        if edges.iter().any(|edge| edge.kind == WaitKind::Approval)
            || self.has_pending_approval()
            || self.branch_has_sandbox_grant(branch_id)
        {
            return Some(RunWait::Approval);
        }
        None
    }

    /// The newest subtask on `branch_id`'s path that has not reported a result.
    fn open_subtask_branch(&self, branch_id: &str) -> Option<String> {
        let path = self.branch_path(branch_id);
        let mut done = BTreeSet::new();
        let mut open = None;
        for node in path {
            let Some(meta) = node.meta.as_ref() else {
                continue;
            };
            let Some(branch) = meta.get("subtask_branch").and_then(Value::as_str) else {
                continue;
            };
            if meta.get("status").and_then(Value::as_str).is_some() {
                done.insert(branch.to_owned());
            } else {
                open = Some(branch.to_owned());
            }
        }
        open.filter(|branch| !done.contains(branch))
    }

    /// Whether `branch_id`'s head has no child nodes in the loaded tree.
    pub fn head_is_at_tip(&self, branch_id: &str) -> bool {
        let Some(head_id) = self.branches.get(branch_id).and_then(|b| b.head_node_id) else {
            return true;
        };
        !self.nodes.values().any(|n| n.parent_id == Some(head_id))
    }

    pub fn resume_turn_key(&self, branch_id: &str) -> Option<&str> {
        self.active_runs
            .get(branch_id)
            .filter(|run| run.phase == RunPhase::Parked)
            .and_then(|run| run.resume_turn_key.as_deref())
    }

    pub fn is_archived_rollback(&self, node_id: i64) -> bool {
        self.nodes
            .get(&node_id)
            .and_then(|node| node.meta.as_ref())
            .is_some_and(|meta| meta.get("archived_rollback").is_some())
    }

    pub fn is_archived_unknown(&self, call_id: i64) -> bool {
        self.nodes
            .get(&call_id)
            .and_then(|node| node.meta.as_ref())
            .is_some_and(|meta| {
                meta.pointer("/archived_exec/state").and_then(Value::as_str) == Some("unknown")
            })
    }

    pub(crate) fn has_unknown_skip(&self, call_id: i64) -> bool {
        self.active_branch_path()
            .iter()
            .any(|node| node.call_node_id == Some(call_id) && is_unknown_skip(node))
    }

    pub(crate) fn is_read_only_unknown(&self, call_id: i64) -> bool {
        self.is_archived_unknown(call_id) || self.has_unknown_skip(call_id)
    }

    fn ingest_exec_record(&mut self, rec: ExecRecord) {
        let call_id = rec.call_node_id;
        let tool_name = match rec.class {
            ExecClass::Read => "read",
            ExecClass::FsWrite => "edit",
            ExecClass::Shell => "bash",
            ExecClass::Plugin => "plugin",
            ExecClass::Mcp => "mcp",
        }
        .to_owned();
        let entry = self.execs.entry(call_id).or_insert_with(|| ExecOverlay {
            record: rec.clone(),
            tool_name,
            duration_ms: None,
            elapsed_s: None,
            ui_details: rec.final_args.clone().unwrap_or_else(|| json!({})),
            raw_output: String::new(),
            is_error: matches!(rec.status, ExecStatus::Failed | ExecStatus::Denied),
            needs_approval: rec.status == ExecStatus::Awaiting,
            denial_reason: None,
            sandbox_blocked: None,
            sandbox_failure: None,
            sandbox_details: None,
            sandbox_decision: SandboxDecisionState::None,
            sandbox_allowed_once: false,
            had_approval: rec.status == ExecStatus::Awaiting,
            interrupted: false,
            adopted_from_branch: None,
            pending_approval: None,
            approval_reason: None,
            approval_source: None,
            session_rule: None,
            approved_by_rule: None,
            policy_blocked: None,
        });
        entry.record = rec;
    }

    fn ingest_node_metadata(&mut self, node: &Node) {
        let Some(meta) = &node.meta else {
            return;
        };
        match node.kind {
            NodeKind::ToolCall => {
                let tool_name = meta
                    .get("tool_name")
                    .or_else(|| meta.get("tool"))
                    .and_then(Value::as_str)
                    .unwrap_or("tool")
                    .to_owned();
                let archived_args = meta
                    .pointer("/archived_exec/final_args")
                    .filter(|args| !args.is_null());
                let explicit_ui = if archived_args.is_some() {
                    None
                } else {
                    meta.get("ui_details").cloned()
                };
                let args = archived_args
                    .or_else(|| meta.get("args"))
                    .cloned()
                    .or_else(|| serde_json::from_str::<Value>(&node.body).ok())
                    .unwrap_or_else(|| json!({}));
                let duration_ms = meta.get("duration_ms").and_then(Value::as_u64);
                let ui_details = explicit_ui.clone().unwrap_or_else(|| {
                    synthesize_tool_ui_details(&tool_name, &args, "", false, duration_ms)
                });
                let status = parse_exec_status(
                    meta.pointer("/archived_exec/state")
                        .or_else(|| meta.get("status"))
                        .and_then(Value::as_str),
                );
                let entry = self.execs.entry(node.id).or_insert_with(|| ExecOverlay {
                    record: ExecRecord {
                        call_node_id: node.id,
                        run_id: 0,
                        class: infer_exec_class(&tool_name),
                        status,
                        final_args: if explicit_ui.is_some() {
                            meta.get("args").cloned()
                        } else {
                            Some(args.clone())
                        },
                        file_path: args
                            .get("path")
                            .or_else(|| ui_details.get("path"))
                            .and_then(Value::as_str)
                            .map(ToOwned::to_owned),
                        before_recipe: None,
                        after_recipe: None,
                        receipt_recipe: None,
                    },
                    tool_name: tool_name.clone(),
                    duration_ms,
                    elapsed_s: meta
                        .get("elapsed_s")
                        .and_then(Value::as_u64)
                        .map(|v| v as u32),
                    ui_details: ui_details.clone(),
                    raw_output: String::new(),
                    is_error: false,
                    needs_approval: meta
                        .get("needs_approval")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    denial_reason: meta
                        .get("denial_reason")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned),
                    sandbox_blocked: meta
                        .get("sandbox_blocked")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned),
                    sandbox_failure: meta
                        .get("sandbox_failure")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned),
                    sandbox_details: parse_sandbox_details(&ui_details),
                    sandbox_decision: SandboxDecisionState::None,
                    sandbox_allowed_once: false,
                    had_approval: status == ExecStatus::Awaiting
                        || meta
                            .get("needs_approval")
                            .and_then(Value::as_bool)
                            .unwrap_or(false),
                    interrupted: meta
                        .get("interrupted")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    adopted_from_branch: meta
                        .get("adopted_from")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned),
                    pending_approval: None,
                    approval_reason: None,
                    approval_source: None,
                    session_rule: None,
                    approved_by_rule: None,
                    policy_blocked: None,
                });
                entry.tool_name = tool_name;
                entry.record.status = status;
                if let Some(d) = duration_ms {
                    entry.duration_ms = Some(d);
                }
                if let Some(e) = meta.get("elapsed_s").and_then(Value::as_u64) {
                    entry.elapsed_s = Some(e as u32);
                }
                if explicit_ui.is_some() {
                    entry.ui_details = ui_details;
                } else if entry.record.final_args.is_none() {
                    entry.record.final_args = Some(args);
                    entry.ui_details = ui_details;
                }
                if let Some(sb) = parse_sandbox_details(&entry.ui_details) {
                    entry.sandbox_details = Some(sb);
                }
            }
            NodeKind::ToolResult => {
                let Some(call_id) = node.call_node_id else {
                    return;
                };
                let meta_tool = meta
                    .get("tool_name")
                    .or_else(|| meta.get("tool"))
                    .and_then(Value::as_str);
                let overlay = self.execs.entry(call_id).or_insert_with(|| ExecOverlay {
                    record: ExecRecord {
                        call_node_id: call_id,
                        run_id: 0,
                        class: infer_exec_class(meta_tool.unwrap_or("tool")),
                        status: ExecStatus::Done,
                        final_args: None,
                        file_path: None,
                        before_recipe: None,
                        after_recipe: None,
                        receipt_recipe: None,
                    },
                    tool_name: meta_tool.unwrap_or("tool").to_owned(),
                    duration_ms: None,
                    elapsed_s: None,
                    ui_details: json!({}),
                    raw_output: String::new(),
                    is_error: false,
                    needs_approval: false,
                    denial_reason: None,
                    sandbox_blocked: None,
                    sandbox_failure: None,
                    sandbox_details: None,
                    sandbox_decision: SandboxDecisionState::None,
                    sandbox_allowed_once: false,
                    had_approval: false,
                    interrupted: false,
                    adopted_from_branch: None,
                    pending_approval: None,
                    approval_reason: None,
                    approval_source: None,
                    session_rule: None,
                    approved_by_rule: None,
                    policy_blocked: None,
                });
                if overlay.tool_name == "tool"
                    && let Some(t) = meta_tool
                {
                    overlay.tool_name = t.to_owned();
                    overlay.record.class = infer_exec_class(t);
                }
                overlay.raw_output = node.body.clone();
                overlay.is_error = meta
                    .get("is_error")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                overlay.record.status = meta
                    .get("status")
                    .and_then(Value::as_str)
                    .and_then(ExecStatus::parse)
                    .unwrap_or_else(|| {
                        if meta.get("denial_reason").is_some() {
                            ExecStatus::Denied
                        } else if overlay.is_error {
                            ExecStatus::Failed
                        } else {
                            ExecStatus::Done
                        }
                    });
                overlay.is_error |= matches!(
                    overlay.record.status,
                    ExecStatus::Denied | ExecStatus::Failed
                );
                overlay.needs_approval = false;
                overlay.pending_approval = None;
                if let Some(d) = meta.get("duration_ms").and_then(Value::as_u64) {
                    overlay.duration_ms = Some(d);
                }
                if let Some(rule) = meta.get("approved_by_rule").and_then(Value::as_str) {
                    overlay.approved_by_rule = Some(rule.to_owned());
                }
                if let Some(blocked) = meta.get("policy_blocked").and_then(Value::as_str) {
                    overlay.policy_blocked = Some(blocked.to_owned());
                }
                if let Some(args) = meta.get("final_args") {
                    overlay.record.final_args = Some(args.clone());
                    overlay.record.file_path =
                        args.get("path").and_then(Value::as_str).map(str::to_owned);
                }
                let ui = meta.get("ui_details").and_then(Value::as_object);
                if let Some(details) =
                    ui.filter(|details| details.keys().any(|key| key != "plugins"))
                {
                    overlay.ui_details = Value::Object(details.clone());
                } else {
                    let args = meta
                        .get("final_args")
                        .or_else(|| meta.get("args"))
                        .or(overlay.record.final_args.as_ref());
                    if args.is_some() || overlay.ui_details == json!({}) {
                        let mut synthesized = synthesize_tool_ui_details(
                            &overlay.tool_name,
                            args.unwrap_or(&Value::Null),
                            &overlay.raw_output,
                            overlay.is_error,
                            overlay.duration_ms,
                        );
                        if meta.get("final_args").is_some() {
                            for key in ["sandbox", "sandbox_allowed_once"] {
                                if let Some(value) = overlay.ui_details.get(key)
                                    && let Some(details) = synthesized.as_object_mut()
                                {
                                    details.insert(key.to_owned(), value.clone());
                                }
                            }
                            overlay.ui_details = synthesized;
                        } else {
                            merge_json_object(&mut overlay.ui_details, &synthesized);
                        }
                    }
                    if let Some(plugins) = ui.and_then(|details| details.get("plugins")) {
                        merge_json_object(&mut overlay.ui_details, &json!({"plugins": plugins}));
                    }
                }
                if let Some(branch) = meta.get("adopted_from").and_then(Value::as_str) {
                    overlay.adopted_from_branch = Some(branch.to_owned());
                }
                if let Some(r) = meta.get("denial_reason").and_then(Value::as_str) {
                    overlay.denial_reason = Some(r.to_owned());
                }
                if let Some(r) = meta.get("sandbox_blocked").and_then(Value::as_str) {
                    overlay.sandbox_blocked = Some(r.to_owned());
                }
                if let Some(r) = meta.get("sandbox_failure").and_then(Value::as_str) {
                    overlay.sandbox_failure = Some(r.to_owned());
                }
                overlay.sync_sandbox();
                if meta
                    .get("interrupted")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                {
                    overlay.interrupted = true;
                }
            }
            _ => {}
        }
    }
}

pub(crate) fn is_unknown_skip(node: &Node) -> bool {
    node.kind == NodeKind::SkippedToolResult
        && node
            .meta
            .as_ref()
            .and_then(|meta| meta.get("status"))
            .and_then(Value::as_str)
            == Some("unknown")
}



fn infer_exec_class(tool_name: &str) -> ExecClass {
    match tool_name {
        "read" | "glob" | "grep" => ExecClass::Read,
        "edit" | "write" => ExecClass::FsWrite,
        "bash" => ExecClass::Shell,
        name if name.starts_with("mcp__") || name == "mcp" => ExecClass::Mcp,
        _ => ExecClass::Plugin,
    }
}

fn parse_exec_status(raw: Option<&str>) -> ExecStatus {
    raw.and_then(ExecStatus::parse)
        .unwrap_or(ExecStatus::Intent)
}

fn synthesize_tool_ui_details(
    tool_name: &str,
    args: &Value,
    body: &str,
    is_error: bool,
    duration_ms: Option<u64>,
) -> Value {
    match tool_name {
        "read" => {
            let path = args.get("path").and_then(Value::as_str).unwrap_or("");
            let total_lines = body.lines().count();
            json!({
                "path": path,
                "language": infer_language_from_path(path),
                "start": 1,
                "end": total_lines,
                "total_lines": total_lines,
                "content": body,
                "truncated": false
            })
        }
        "bash" => {
            let command = args.get("command").and_then(Value::as_str).unwrap_or("");
            let policy = args
                .get("policy")
                .and_then(Value::as_str)
                .unwrap_or("workspace-write");
            let (trimmed_body, parsed_exit) = parse_bash_exit(body);
            let (stdout, stderr) = parse_bash_streams(trimmed_body);
            let exit_code = parsed_exit.unwrap_or(if is_error { 1 } else { 0 });
            let ok = !is_error && exit_code == 0;
            json!({
                "command": command,
                "exit_code": exit_code,
                "ok": ok,
                "duration_ms": duration_ms.unwrap_or(0),
                "stdout": stdout,
                "stderr": stderr,
                "has_stderr": !stderr.is_empty(),
                "truncated": false,
                "policy": policy
            })
        }
        "write" => {
            let path = args.get("path").and_then(Value::as_str).unwrap_or("");
            let after = args.get("content").and_then(Value::as_str).unwrap_or("");
            json!({
                "path": path,
                "language": infer_language_from_path(path),
                "bytes": after.len(),
                "after": after,
                "before_unavailable": true
            })
        }
        "edit" => {
            let path = args.get("path").and_then(Value::as_str).unwrap_or("");
            let before = args.get("old").and_then(Value::as_str).unwrap_or("");
            let after = args.get("new").and_then(Value::as_str).unwrap_or("");
            json!({
                "path": path,
                "language": infer_language_from_path(path),
                "before": before,
                "after": after,
                "added": after.lines().count(),
                "removed": before.lines().count()
            })
        }
        _ => {
            if args.is_null() {
                json!({})
            } else {
                args.clone()
            }
        }
    }
}

fn parse_bash_exit(body: &str) -> (&str, Option<i64>) {
    if let Some((rest, tail)) = body.rsplit_once("\n[exit ")
        && let Some(code_str) = tail.strip_suffix(']')
    {
        return (rest, code_str.parse::<i64>().ok());
    }
    if let Some(tail) = body.strip_prefix("[exit ")
        && let Some(code_str) = tail.strip_suffix(']')
    {
        return ("", code_str.parse::<i64>().ok());
    }
    (body, None)
}

fn parse_bash_streams(body: &str) -> (&str, &str) {
    if let Some((out, err)) = body.split_once("\n[stderr]\n") {
        return (out, err);
    }
    if let Some(err) = body.strip_prefix("[stderr]\n") {
        return ("", err);
    }
    (body, "")
}

fn infer_language_from_path(path: &str) -> &'static str {
    let ext = path.rsplit('.').next().unwrap_or("");
    match ext.to_ascii_lowercase().as_str() {
        "rs" => "rust",
        "js" | "mjs" | "cjs" | "jsx" => "javascript",
        "ts" | "tsx" => "typescript",
        "py" => "python",
        "json" => "json",
        "toml" => "toml",
        "yaml" | "yml" => "yaml",
        "md" => "markdown",
        "html" | "htm" => "html",
        "css" => "css",
        "sh" | "bash" | "zsh" => "shell",
        "sql" => "sql",
        "c" | "h" => "c",
        "cc" | "cpp" | "hpp" => "cpp",
        _ => "text",
    }
}

fn merge_json_object(target: &mut Value, patch: &Value) {
    if let (Value::Object(dst), Value::Object(src)) = (target, patch) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
}

impl ExecOverlay {
    /// The single-use grant the kernel offers for this call.
    pub(crate) fn sandbox_offer(&self) -> Option<&SandboxGrant> {
        match &self.sandbox_details {
            Some(SandboxUiDetails::PolicyDenied { grant, .. }) => grant.as_ref(),
            _ => None,
        }
    }

    /// Reads the sandbox outcome from `ui_details`. An answer settles once the grant is gone.
    fn sync_sandbox(&mut self) {
        self.sandbox_details = parse_sandbox_details(&self.ui_details);
        self.sandbox_allowed_once = self.ui_details.get("sandbox_allowed_once") == Some(&Value::Bool(true));
        if self.sandbox_offer().is_none() {
            self.sandbox_decision = SandboxDecisionState::None;
        }
    }
}

/// Parses structured `ui_details.sandbox` into `SandboxUiDetails`.
pub fn parse_sandbox_details(ui_details: &Value) -> Option<SandboxUiDetails> {
    let raw = ui_details.get("sandbox")?;
    serde_json::from_value::<SandboxUiDetails>(raw.clone()).ok()
}

/// Checks whether a `PolicyDenied` card may offer `Allow once...`.
pub fn grant_allows_elevation(
    policy: &SandboxPolicy,
    denials: &[SandboxDenialItem],
    grant: Option<&SandboxGrant>,
) -> bool {
    let Some(grant) = grant else {
        return false;
    };
    if grant.adds.is_empty() {
        return false;
    }
    if denials.iter().all(|d| d.denied_op == "unknown") {
        return false;
    }
    if policy.mode == SandboxMode::ReadOnly
        && (grant
            .adds
            .iter()
            .any(|a| a.kind == "write" || a.kind == "write_path")
            || denials
                .iter()
                .any(|d| d.access.as_deref() == Some("write") || d.denied_op == "write"))
    {
        return false;
    }
    true
}

/// Formats a path with `~` for home directory segments.
pub fn abbreviate_home(path: &str, policy: Option<&SandboxPolicy>) -> String {
    if let Some(pol) = policy {
        for denied in &pol.denied_read_paths {
            for suffix in ["/.ssh", "/.aws", "/.gnupg"] {
                if let Some(home) = denied.strip_suffix(suffix)
                    && !home.is_empty()
                    && (path == home || path.starts_with(&format!("{home}/")))
                {
                    let rest = path.strip_prefix(home).unwrap_or("");
                    return if rest.is_empty() {
                        "~".to_owned()
                    } else {
                        format!("~{rest}")
                    };
                }
            }
        }
    }
    for prefix in ["/home/", "/Users/"] {
        if let Some(after) = path.strip_prefix(prefix) {
            if let Some(idx) = after.find('/') {
                let tail = after.get(idx..).unwrap_or("");
                return format!("~{tail}");
            }
            if !after.is_empty() {
                return "~".to_owned();
            }
        }
    }
    path.to_owned()
}

/// Formats a SHA-256 hex string as `sha256 xxxx xxxx xxxx xxxx`.
pub fn format_fingerprint_16(hex: &str) -> String {
    let clean: String = hex
        .chars()
        .filter(|c| c.is_ascii_hexdigit())
        .take(16)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if clean.is_empty() {
        return "sha256 0000".to_owned();
    }
    let mut groups = Vec::new();
    let chars: Vec<char> = clean.chars().collect();
    for chunk in chars.chunks(4) {
        groups.push(chunk.iter().collect::<String>());
    }
    format!("sha256 {}", groups.join(" "))
}

#[cfg(test)]
mod tests {
    #[test]
    fn media_receipts_replace_the_same_call_and_preserve_ui_receipts() {
        use vf_harness_proto::{events::PluginViewPatch, tree::PluginReceipt};
        let mut state = ClientState::default();
        state.register_plugin_entry(PluginRegistration { plugin_id: "audio".into(), ..Default::default() });
        state.plugin_view_data.insert("audio".into(), json!({"recent_ui_calls":[{"call_node_id":17}]}));
        let receipt = |call_node_id, created_ms, status: &str| PluginReceipt {
            call_node_id, created_ms, status: status.into(), session_uid: "review".into(),
            branch_id: "main".into(), tool_name: "analyze".into(), summary: Value::Null,
            attachments: vec![serde_json::from_value(json!({"blob_hash": "aa", "mime": "image/png", "byte_len": 1, "pinned": false})).unwrap()],
        };
        for media_receipts in [vec![receipt(1, 1, "queued"), receipt(2, 3, "succeeded")],
            vec![receipt(1, 2, "succeeded")]]
        {
            state.apply_plugin_view_patch(PluginViewPatch { plugin_id: "audio".into(), media_receipts, ..Default::default() });
        }
        let data = &state.plugin_view_data["audio"];
        assert_eq!(data["recent_ui_calls"], json!([{"call_node_id":17}]));
        assert_eq!(data["recent_media_receipts"].as_array().unwrap().len(), 2);
        assert_eq!(data["recent_media_receipts"][0]["call_node_id"], 2);
        assert_eq!(data["recent_media_receipts"][1]["status"], "succeeded");
    }

    #[test]
    fn task_receipts_join_the_recent_images_by_task_id() {
        let mut state = ClientState::default();
        state.register_plugin_entry(PluginRegistration { plugin_id: "audio".into(), ..Default::default() });
        let image = json!([{"blob_hash":"aa","mime":"image/png","pinned":false,"meta":null}]);
        let chat = json!({"call_node_id":7,"session_uid":"review","branch_id":"main","tool_name":"analyze","status":"done",
            "created_ms":5,"summary":{},"attachments":image});
        let task = |id: &str, attachments: &Value| json!({"task_id":id,"tool_name":"analyze","status":"done","created_ms":5,
            "summary":{"task":{"total":1,"done":1,"cancelled":false}},"attachments":attachments});
        let mut shown = |patch: Value| {
            state.apply_plugin_view_patch(serde_json::from_value(patch).unwrap());
            let rows = state.plugin_view_data["audio"]["recent_media_receipts"].clone();
            (rows[1]["attachments"][0]["pinned"] == true, rows.as_array().unwrap().iter()
                .map(|row| row["task_id"].as_str().unwrap_or("chat").to_owned()).collect::<Vec<_>>())
        };
        assert_eq!(shown(json!({"plugin_id":"audio","task_receipts":[task("t1", &image), task("t2", &image)]})), (false, vec!["t2".into(), "t1".into()]));
        assert_eq!(shown(json!({"plugin_id":"audio","media_receipts":[chat]})).1, ["chat", "t2", "t1"]);
        let mut kept = image.clone();
        kept[0]["pinned"] = json!(true);
        assert_eq!(shown(json!({"plugin_id":"audio","task_receipts":[task("t2", &kept)]})), (true, vec!["chat".into(), "t2".into(), "t1".into()]));
        assert_eq!(shown(json!({"plugin_id":"audio","task_receipts":[task("t2", &json!([]))]})).1, ["chat", "t1"], "a task without images leaves");
        let all = state.plugin_view_data["audio"]["recent_receipts"].as_array().unwrap();
        assert_eq!(all.iter().map(|row| (&row["task_id"], row["attachments"].as_array().unwrap().len())).collect::<Vec<_>>(),
            [(&json!("t2"), 0), (&json!("t1"), 1)], "the list of all receipts keeps it");

        let mut rows = json!([{"created_ms":4,"task_id":"t0"}, {"created_ms":5,"task_id":"t1"}]);
        merge_receipts(&mut rows, json!([{"created_ms":5,"task_id":"t1"}, {"created_ms":5,"call_node_id":7}, {"created_ms":9}]));
        assert_eq!(rows, json!([{"created_ms":5,"call_node_id":7}, {"created_ms":5,"task_id":"t1"}, {"created_ms":4,"task_id":"t0"}]));
    }

    #[test]
    fn search_tools_infer_read_execution() {
        for tool in ["glob", "grep"] {
            assert_eq!(super::infer_exec_class(tool), super::ExecClass::Read);
        }
    }

    use super::*;
    use vf_harness_proto::view::ViewSpec;

    #[test]
    fn session_list_accepts_pages_from_older_hosts() {
        let page: SessionPage = serde_json::from_value(json!({
            "sessions": [{
                "uid": "lead", "workspace": "/repo", "title": "Release", "archived": false,
                "meta_rev": 0, "branch_count": 1, "preview": "", "status": "idle", "updated_ms": 1,
                "team": {"id": 1, "members": 2}
            }]
        }))
        .unwrap();
        let row = &page.sessions[0];
        assert_eq!(page.archived_count, 0);
        assert_eq!(row.source_workspace, None);
        assert_eq!(row.running_jobs, 0);
        assert_eq!(row.run_started_ms, None);
        assert_eq!(row.team.as_ref().unwrap().running_members, 0);
    }

    #[test]
    fn host_intents_keep_the_exact_command_and_original_input() {
        use vf_harness_proto::events::HostAction;

        let mut state = ClientState::new(false);
        state.set_op_prefix("test-tab");
        state.session = Some(SessionMeta {
            uid: "session".to_owned(),
            workspace_root: "/workspace".to_owned(),
            title: "Sample workspace".to_owned(),
            active_branch: "topic".to_owned(),
            created_ms: 1,
            archived: false,
        });
        state.view_revision = 42;
        let cases = [
            (
                json!({"kind":"toggle_plugin_disabled", "plugin_id":"demo", "disabled":false}),
                "op-test-tab-1",
            ),
            (
                json!({"kind":"adopt_receipt", "session_uid":"session", "branch_id":"topic", "call_node_id":8, "source_branch":"main", "op_id":"adopt"}),
                "adopt",
            ),
            (
                json!({"kind":"run_tool_here", "session_uid":"session", "branch_id":"topic", "call_node_id":8, "op_id":"run"}),
                "run",
            ),
            (
                json!({"kind":"mark_tool_skipped", "session_uid":"session", "branch_id":"topic", "call_node_id":8, "op_id":"skip"}),
                "skip",
            ),
            (
                json!({"kind":"resolve_unknown_exec", "session_uid":"session", "branch_id":"topic", "call_node_id":8, "mark_done":true, "op_id":"resolve"}),
                "resolve",
            ),
            (
                json!({"kind":"sandbox_allow_once", "session_uid":"session", "branch_id":"topic", "call_node_id":8, "grant":{"adds":[{"kind":"read_path","path":"notes.txt"}],"fingerprint":"example"}, "op_id":"allow"}),
                "allow",
            ),
            (
                json!({"kind":"sandbox_keep_denied", "session_uid":"session", "branch_id":"topic", "call_node_id":8, "op_id":"deny"}),
                "deny",
            ),
            (
                json!({"kind":"cancel_plugin_trust", "plugin_id":"demo", "content_hash":"hash", "op_id":"trust"}),
                "op-test-tab-2",
            ),
            (
                json!({"kind":"trust_plugin", "plugin_id":"demo", "content_hash":"hash", "op_id":"trust"}),
                "trust",
            ),
            (
                json!({"kind":"reload_plugin", "plugin_id":"demo", "content_hash":"", "op_id":"reload"}),
                "reload",
            ),
            (
                json!({"kind":"retry_plugin", "plugin_id":"demo", "content_hash":"hash"}),
                "op-test-tab-3",
            ),
        ];
        let mut covered = BTreeSet::new();
        for (input, op) in cases {
            let name = input.get("kind").and_then(Value::as_str).unwrap();
            assert!(covered.insert(name.to_owned()));
            let intent: ClientIntent = serde_json::from_value(input.clone()).unwrap();
            assert_eq!(
                intent.project(&mut state).unwrap(),
                json!({
                    "kind":"host_command",
                    "command":{
                        "type":"action", "addr":{"session":"session","branch":"topic"},
                        "op":op, "instance":"host", "view_revision":42,
                        "action_id":name, "input":input,
                    },
                })
            );
        }
        assert_eq!(
            covered,
            HostAction::ALL
                .iter()
                .map(|action| action.as_str().to_owned())
                .collect()
        );

        let old_address = ClientIntent::RunToolHere {
            session_uid: "session".to_owned(),
            branch_id: "main".to_owned(),
            call_node_id: 8,
            op_id: "old".to_owned(),
        };
        assert_eq!(
            old_address.project(&mut state).unwrap(),
            json!({"kind":"stale_host_view"})
        );
        state.session = None;
        let retry = ClientIntent::RetryPlugin {
            plugin_id: "demo".to_owned(),
            content_hash: "hash".to_owned(),
        };
        assert_eq!(
            retry.project(&mut state).unwrap(),
            json!({"kind":"stale_host_view"})
        );
        let plugin_action = json!({
            "kind":"plugin_ui_call", "session_uid":"session", "plugin_id":"demo",
            "tool":"check", "op_id":"plugin-action", "args":{"value":1},
            "confirmed":false,
        });
        let intent: ClientIntent = serde_json::from_value(plugin_action.clone()).unwrap();
        assert_eq!(intent.project(&mut state).unwrap(), plugin_action);
    }

    fn sample_node(id: i64, parent_id: Option<i64>, kind: NodeKind, body: &str) -> Node {
        Node {
            id,
            session_uid: "s1".to_owned(),
            parent_id,
            gen_id: Some(1),
            kind,
            call_node_id: None,
            call_id: None,
            body: body.to_owned(),
            body_bytes: None,
            body_truncated: false,
            meta: None,
            blobs: Vec::new(),
            created_ms: id * 1000,
        }
    }

    #[test]
    fn higher_epoch_clears_streams_without_changing_the_turn() {
        let mut state = ClientState::new(false);
        state.session = Some(SessionMeta {
            uid: "s1".to_owned(),
            workspace_root: "/repo".to_owned(),
            title: "Sample session".to_owned(),
            active_branch: "main".to_owned(),
            created_ms: 1,
            archived: false,
        });
        let apply = |state: &mut ClientState, event| {
            state.apply_server_event(ServerEventEnvelope {
                seq: state.last_seq + 1,
                event,
            });
        };
        let running = |epoch| ServerEvent::RunState {
            session_uid: "s1".to_owned(),
            branch_id: "main".to_owned(),
            run_id: 10,
            epoch,
            phase: RunPhase::Running,
            turn_key: None,
            resume_turn_key: None,
        };
        let token = |epoch, delta: &str| ServerEvent::TokenDelta {
            session_uid: "s1".to_owned(),
            branch_id: "main".to_owned(),
            run_id: 10,
            epoch,
            delta: delta.to_owned(),
        };
        let thought = |epoch, delta: &str| ServerEvent::ReasoningDelta {
            session_uid: "s1".to_owned(),
            branch_id: "main".to_owned(),
            run_id: 10,
            epoch,
            delta: delta.to_owned(),
        };
        apply(&mut state, running(1));
        state.active_runs.get_mut("main").unwrap().turn_key = Some("turn".to_owned());
        apply(&mut state, thought(1, "Half a thought"));
        apply(&mut state, token(1, "Half a reply"));
        assert_eq!(state.active_runs["main"].streaming_text, "Half a reply");
        assert_eq!(
            state.active_runs["main"].streaming_reasoning,
            "Half a thought"
        );

        apply(&mut state, running(2));
        let run = &state.active_runs["main"];
        assert_eq!(
            (run.run_id, run.epoch, run.phase),
            (10, 2, RunPhase::Running)
        );
        assert_eq!(run.turn_key.as_deref(), Some("turn"));
        assert!(run.streaming_text.is_empty());
        assert!(run.streaming_reasoning.is_empty());

        apply(&mut state, thought(1, "late thought"));
        apply(&mut state, token(1, "late reply"));
        assert!(state.active_runs["main"].streaming_text.is_empty());
        assert!(state.active_runs["main"].streaming_reasoning.is_empty());

        apply(&mut state, thought(2, "New thought"));
        apply(&mut state, token(2, "New reply"));
        assert_eq!(state.active_runs["main"].streaming_text, "New reply");
        assert_eq!(state.active_runs["main"].streaming_reasoning, "New thought");
    }

    #[test]
    fn epoch_fencing_drops_stale_deltas_and_checkout_is_zero_rerun() {
        let mut st = ClientState::new(false);
        st.load_snapshot(SessionSnapshot {
            session: SessionMeta {
                uid: "s1".to_owned(),
                workspace_root: "/repo".to_owned(),
                title: "Fix fetch".to_owned(),
                active_branch: "main".to_owned(),
                created_ms: 1,
                archived: false,
            },
            branches: vec![
                Branch {
                    session_uid: "s1".to_owned(),
                    id: "main".to_owned(),
                    name: "main".to_owned(),
                    head_node_id: Some(1),
                    rev: 1,
                    updated_ms: 1,
                },
                Branch {
                    session_uid: "s1".to_owned(),
                    id: "exp".to_owned(),
                    name: "exp".to_owned(),
                    head_node_id: Some(1),
                    rev: 1,
                    updated_ms: 1,
                },
            ],
            nodes: vec![sample_node(1, None, NodeKind::User, "Hello")],
            execs: Vec::new(),
            last_seq: 1,
            view_revision: 1,
            plugins: Vec::new(),
            models: vec!["qwen4".to_owned()],
        });

        st.apply_server_event(ServerEventEnvelope {
            seq: 2,
            event: ServerEvent::ReasoningDelta {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 10,
                epoch: 2,
                delta: "thinking...".to_owned(),
            },
        });
        st.apply_server_event(ServerEventEnvelope {
            seq: 3,
            event: ServerEvent::TokenDelta {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 9,
                epoch: 1,
                delta: "STALE".to_owned(),
            },
        });
        let run = st.active_runs.get("main");
        assert_eq!(run.map(|r| r.streaming_text.as_str()), Some(""));
        assert_eq!(run.map(|r| r.reasoning_collapsed), Some(false));

        st.apply_server_event(ServerEventEnvelope {
            seq: 4,
            event: ServerEvent::TokenDelta {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 10,
                epoch: 2,
                delta: "Done.".to_owned(),
            },
        });
        let run = st.active_runs.get("main");
        assert_eq!(run.map(|r| r.streaming_text.as_str()), Some("Done."));
        assert_eq!(run.map(|r| r.reasoning_collapsed), Some(true));

        let node_count_before = st.nodes.len();
        let intent = st.checkout_branch("exp");
        assert!(matches!(intent, Some(ClientIntent::CheckoutBranch { .. })));
        assert_eq!(st.nodes.len(), node_count_before);
        assert_eq!(st.active_branch_id(), Some("exp"));
        assert!(
            st.toast
                .as_ref()
                .is_some_and(|t| t.text.contains("Nothing was rerun"))
        );
    }

    #[test]
    fn load_snapshot_clears_transient_state_and_validates_plugin_views() {
        let mut st = ClientState::new(false);
        st.raw_toggles.insert(99);
        st.set_local_value("inst", "k", json!(1));

        let invalid_spec = ViewSpec { layout: Default::default(), sections: Vec::new(), sidebar: Vec::new(), footer: None };

        st.load_snapshot(SessionSnapshot {
            session: SessionMeta {
                uid: "s2".to_owned(),
                workspace_root: "/repo".to_owned(),
                title: "Session 2".to_owned(),
                active_branch: "main".to_owned(),
                created_ms: 2,
                archived: false,
            },
            branches: vec![Branch {
                session_uid: "s2".to_owned(),
                id: "main".to_owned(),
                name: "main".to_owned(),
                head_node_id: None,
                rev: 1,
                updated_ms: 2,
            }],
            nodes: Vec::new(),
            execs: Vec::new(),
            last_seq: 0,
            view_revision: 1,
            plugins: vec![PluginRegistration {
                plugin_id: "bad.bar".to_owned(),
                content_hash: "abc1234".to_owned(),
                service_health: None,
                origin: Origin::Project,
                disabled: false,
                views: vec![vf_harness_proto::view::PluginView {
                    id: "invalid-spec".to_owned(),
                    title: "Test view".to_owned(),
                    spec: Some(invalid_spec),
                    kind: Default::default(), param: None, data: Default::default(), entrypoint: None,
                }],
                ..PluginRegistration::default()
            }],
            models: Vec::new(),
        });

        assert!(st.raw_toggles.is_empty());
        assert!(st.local_states.is_empty());
        assert!(st.plugin_pages().next().is_none());
        assert_eq!(st.boundary.summary().degraded, 1);
    }

    #[test]
    fn node_committed_checks_parent_and_clears_reasoning_stream_and_fork_skips_existing() {
        let mut st = ClientState::new(false);
        st.load_snapshot(SessionSnapshot {
            session: SessionMeta {
                uid: "s1".to_owned(),
                workspace_root: "/repo".to_owned(),
                title: "Consistency".to_owned(),
                active_branch: "main".to_owned(),
                created_ms: 1,
                archived: false,
            },
            branches: vec![
                Branch {
                    session_uid: "s1".to_owned(),
                    id: "main".to_owned(),
                    name: "main".to_owned(),
                    head_node_id: Some(1),
                    rev: 1,
                    updated_ms: 1,
                },
                Branch {
                    session_uid: "s1".to_owned(),
                    id: "branch-1".to_owned(),
                    name: "branch-1".to_owned(),
                    head_node_id: Some(1),
                    rev: 1,
                    updated_ms: 1,
                },
            ],
            nodes: vec![sample_node(1, None, NodeKind::User, "hi")],
            execs: Vec::new(),
            last_seq: 1,
            view_revision: 1,
            plugins: Vec::new(),
            models: Vec::new(),
        });

        st.apply_server_event(ServerEventEnvelope {
            seq: 2,
            event: ServerEvent::ReasoningDelta {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 1,
                epoch: 1,
                delta: "draft thought".to_owned(),
            },
        });
        st.apply_server_event(ServerEventEnvelope {
            seq: 3,
            event: ServerEvent::NodeCommitted {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                node: sample_node(99, Some(777), NodeKind::Assistant, "other branch"),
            },
        });
        assert_eq!(st.active_branch().and_then(|b| b.head_node_id), Some(1));

        st.apply_server_event(ServerEventEnvelope {
            seq: 4,
            event: ServerEvent::NodeCommitted {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                node: sample_node(2, Some(1), NodeKind::Reasoning, "committed thought"),
            },
        });
        assert_eq!(st.active_branch().and_then(|b| b.head_node_id), Some(2));
        assert_eq!(
            st.active_runs
                .get("main")
                .map(|r| r.streaming_reasoning.as_str()),
            Some("")
        );

        let fork_intent = st.fork_at_node(1);
        assert!(matches!(
            fork_intent,
            Some(ClientIntent::ForkBranch { ref branch_id, ref new_branch_name, .. })
                if branch_id == "main" && new_branch_name == "branch-2"
        ));
        assert!(st.branches.contains_key("branch-1"));
        assert!(!st.branches.contains_key("branch-2"));
        assert_eq!(st.active_branch_id(), Some("main"));
    }

    #[test]
    fn handles_h0c_tool_call_updated_approval_usage_and_fenced_events() {
        let mut st = ClientState::new(false);
        st.load_path_snapshot(PathSnapshot {
            archived: false,
            title: String::new(),
            addr: SessionAddr {
                session: "s1".to_owned(),
                branch: "main".to_owned(),
            },
            head: Some(1),
            rev: 4,
            view_revision: 1,
            last_seq: 0,
            nodes: vec![sample_node(1, None, NodeKind::Config, "model=qwen4")],
            run: Some(PathRunView {
                id: 7,
                epoch: 2,
                status: "running".to_owned(),
                turn_key: None,
                resume_turn_key: None,
                ..PathRunView::default()
            }),
            failure: None,
            approvals: Vec::new(),
            session_rules: Vec::new(),
            wait_for: Vec::new(),
            plan: None,
            questions: Vec::new(),
            plugins: Vec::new(),
            branches: Vec::new(),
            stage_layout: vf_harness_proto::layout::StageLayoutRef::default(),
            file_rollback_files: Vec::new(),
            usage: None,
            permissions: None,
            models: Vec::new(),
            wired_limit_bytes: None,
            selection: None,
            context: None,
            steer: Vec::new(),            branch_map: Vec::new(),            can_sign_out: None,
            workspace: None,
            member: None,
            jobs: Vec::new(),
            review: None,
            turn_summaries: Vec::new(),
            session_speed: None,
        });
        assert_eq!(
            st.active_runs.get("main").map(|r| r.phase),
            Some(RunPhase::Running)
        );

        st.apply_server_event(ServerEventEnvelope {
            seq: 2,
            event: ServerEvent::ApprovalRequested {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 7,
                approval: ApprovalId {
                    call_node_id: 10,
                    fingerprint: "fp1".to_owned(),
                },
                tool: "bash".to_owned(),
                args: json!({"command": "rm -rf /tmp/x"}),
                principal: "agent".to_owned(),
                reason: None,
                session_rule: None,
                scope_tags: Vec::new(),
            },
        });
        assert_eq!(
            st.execs
                .get(&10)
                .map(|o| (o.record.status, o.needs_approval)),
            Some((ExecStatus::Awaiting, true))
        );

        st.apply_server_event(ServerEventEnvelope {
            seq: 3,
            event: ServerEvent::ToolCallUpdated {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 7,
                call_node_id: 10,
                tool: "bash".to_owned(),
                status: ExecStatus::Denied,
            },
        });
        assert_eq!(
            st.execs
                .get(&10)
                .map(|o| (o.record.status, o.is_error, o.needs_approval)),
            Some((ExecStatus::Denied, true, false))
        );

        st.apply_server_event(ServerEventEnvelope {
            seq: 4,
            event: ServerEvent::UsageUpdated {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                used: 1200,
                size: Some(8192),
                input_tokens: None,
                output_tokens: None,
                cache_read_tokens: None,
                cache_write_tokens: None,
                prefill_tokens: None,
                prefill_ms: None,
                prefill_tok_s: None,
                decode_ms: None,
                decode_tok_s: None,
                session_speed: None,
            },
        });
        assert_eq!(st.usage, Some((1200, Some(8192))));

        st.apply_server_event(ServerEventEnvelope {
            seq: 5,
            event: ServerEvent::RunState {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 7,
                epoch: 2,
                phase: RunPhase::Fenced,
                turn_key: None,
                resume_turn_key: None,
            },
        });
        assert!(!st.active_runs.contains_key("main"));
    }

    #[test]
    fn parses_kernel_path_snapshot_and_envelope_wire_json() {
        use vf_harness_proto::events::{Envelope, ServerEventEnvelope};

        let raw_snapshot = json!({
            "addr": { "session": "s-wire", "branch": "main" },
            "head": 4,
            "rev": 3,
            "nodes": [
                {
                    "id": 1,
                    "session_uid": "s-wire",
                    "parent_id": null,
                    "gen_id": null,
                    "kind": "user",
                    "call_node_id": null,
                    "call_id": null,
                    "body": "write note",
                    "meta": null,
                    "blobs": [],
                    "created_ms": 10
                },
                {
                    "id": 2,
                    "session_uid": "s-wire",
                    "parent_id": 1,
                    "gen_id": 1,
                    "kind": "tool_call",
                    "call_node_id": null,
                    "call_id": "call_1",
                    "body": "{\"content\":\"hi\",\"path\":\"note.txt\"}",
                    "meta": { "tool": "write", "args": { "path": "note.txt", "content": "hi" }, "thought": null },
                    "blobs": [],
                    "created_ms": 11
                },
                {
                    "id": 3,
                    "session_uid": "s-wire",
                    "parent_id": 2,
                    "gen_id": null,
                    "kind": "tool_result",
                    "call_node_id": 2,
                    "call_id": "call_1",
                    "body": "wrote 2 bytes",
                    "meta": { "tool": "write", "is_error": false },
                    "blobs": [],
                    "created_ms": 12
                },
                {
                    "id": 4,
                    "session_uid": "s-wire",
                    "parent_id": 3,
                    "gen_id": 2,
                    "kind": "assistant",
                    "call_node_id": null,
                    "call_id": null,
                    "body": "done",
                    "meta": null,
                    "blobs": [],
                    "created_ms": 13
                }
            ],
            "run": { "id": 1, "epoch": 1, "status": "parked", "turn_key": "t1", "owner": "proc1" },
            "approvals": [{
                "approval": { "call_node_id": 2, "fingerprint": "ab" },
                "tool": "write",
                "args": { "path": "note.txt", "content": "hi" },
                "source": {
                    "addr": { "session": "s1", "branch": "main" },
                    "run_id": 1,
                    "principal": "main"
                }
            }],
            "steer": []
        });

        let snap: PathSnapshot = serde_json::from_value(raw_snapshot)
            .unwrap_or_else(|e| panic!("deserialize path snapshot: {e}"));
        let mut st = ClientState::new(false);
        st.load_path_snapshot(snap);

        assert_eq!(st.active_branch_id(), Some("main"));
        assert_eq!(
            st.execs.get(&2).map(|o| o.tool_name.as_str()),
            Some("write")
        );
        assert_eq!(
            st.execs
                .get(&2)
                .and_then(|o| o.ui_details.get("path"))
                .and_then(Value::as_str),
            Some("note.txt")
        );
        assert!(st.execs.get(&2).is_some_and(|o| o.needs_approval));

        let raw_env = json!({
            "addr": { "session": "s-wire", "branch": "main" },
            "run": 1,
            "seq": 9,
            "ev": {
                "type": "run_state",
                "session_uid": "s-wire",
                "branch_id": "main",
                "run_id": 1,
                "epoch": 1,
                "phase": "done"
            }
        });
        let env: Envelope =
            serde_json::from_value(raw_env).unwrap_or_else(|e| panic!("deserialize envelope: {e}"));
        st.apply_server_event(ServerEventEnvelope {
            seq: env.seq.unwrap_or(0),
            event: env.ev,
        });
        assert_eq!(st.last_seq, 9);
        assert!(!st.active_runs.contains_key("main"));
    }

    #[test]
    fn terminal_run_state_clears_stale_pending_approvals_on_replay() {
        let mut st = ClientState::new(false);
        st.load_path_snapshot(PathSnapshot {
            archived: false,
            title: String::new(),
            addr: SessionAddr {
                session: "s-replay".to_owned(),
                branch: "main".to_owned(),
            },
            head: None,
            rev: 0,
            view_revision: 1,
            last_seq: 0,
            nodes: Vec::new(),
            run: None,
            failure: None,
            approvals: Vec::new(),
            session_rules: Vec::new(),
            wait_for: Vec::new(),
            plan: None,
            questions: Vec::new(),
            plugins: Vec::new(),
            branches: Vec::new(),
            stage_layout: vf_harness_proto::layout::StageLayoutRef::default(),
            file_rollback_files: Vec::new(),
            usage: None,
            permissions: None,
            models: Vec::new(),
            wired_limit_bytes: None,
            selection: None,
            context: None,
            steer: Vec::new(),            branch_map: Vec::new(),            can_sign_out: None,
            workspace: None,
            member: None,
            jobs: Vec::new(),
            review: None,
            turn_summaries: Vec::new(),
            session_speed: None,
        });

        st.apply_server_event(ServerEventEnvelope {
            seq: 1,
            event: ServerEvent::NodeCommitted {
                session_uid: "s-replay".to_owned(),
                branch_id: "main".to_owned(),
                node: Node {
                    id: 2,
                    session_uid: "s-replay".to_owned(),
                    parent_id: None,
                    gen_id: Some(1),
                    kind: NodeKind::ToolCall,
                    call_node_id: None,
                    call_id: Some("c1".to_owned()),
                    body: "{\"command\":\"false\"}".to_owned(),
                    body_bytes: None,
                    body_truncated: false,
                    meta: Some(json!({ "tool": "bash", "args": { "command": "false" } })),
                    blobs: Vec::new(),
                    created_ms: 100,
                },
            },
        });
        st.apply_server_event(ServerEventEnvelope {
            seq: 2,
            event: ServerEvent::ApprovalRequested {
                session_uid: "s-replay".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 7,
                approval: ApprovalId {
                    call_node_id: 2,
                    fingerprint: "fp-aborted".to_owned(),
                },
                tool: "bash".to_owned(),
                args: json!({ "command": "false" }),
                principal: "root:7".to_owned(),
                reason: None,
                session_rule: None,
                scope_tags: Vec::new(),
            },
        });
        assert!(st.has_pending_approval());

        st.apply_server_event(ServerEventEnvelope {
            seq: 3,
            event: ServerEvent::RunState {
                session_uid: "s-replay".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 7,
                epoch: 1,
                phase: RunPhase::Aborted,
                turn_key: None,
                resume_turn_key: None,
            },
        });
        assert!(!st.has_pending_approval());
        assert_eq!(
            st.execs.get(&2).map(|o| (
                o.needs_approval,
                o.pending_approval.is_some(),
                o.record.status,
                o.is_error
            )),
            Some((false, false, ExecStatus::Denied, true))
        );

        st.apply_server_event(ServerEventEnvelope {
            seq: 4,
            event: ServerEvent::NodeCommitted {
                session_uid: "s-replay".to_owned(),
                branch_id: "main".to_owned(),
                node: Node {
                    id: 3,
                    session_uid: "s-replay".to_owned(),
                    parent_id: Some(2),
                    gen_id: Some(1),
                    kind: NodeKind::ToolResult,
                    call_node_id: Some(2),
                    call_id: Some("c1".to_owned()),
                    body: "\n[stderr]\nboom\n[exit 2]".to_owned(),
                    body_bytes: None,
                    body_truncated: false,
                    meta: Some(json!({ "tool": "bash", "is_error": true })),
                    blobs: Vec::new(),
                    created_ms: 101,
                },
            },
        });
        let Some(ov) = st.execs.get(&2) else {
            panic!("missing exec overlay for call node 2");
        };
        assert_eq!(
            ov.ui_details.get("stdout").and_then(Value::as_str),
            Some("")
        );
        assert_eq!(
            ov.ui_details.get("stderr").and_then(Value::as_str),
            Some("boom")
        );
        assert_eq!(
            ov.ui_details.get("exit_code").and_then(Value::as_i64),
            Some(2)
        );
        assert_eq!(
            ov.ui_details.get("ok").and_then(Value::as_bool),
            Some(false)
        );
        assert_eq!(
            ov.ui_details.get("has_stderr").and_then(Value::as_bool),
            Some(true)
        );
    }

    #[test]
    fn unique_op_ids_across_instances_and_deterministic_prefix_override() {
        let mut client_a = ClientState::new(false);
        let mut client_b = ClientState::new(false);
        let a1 = client_a.next_op_id();
        let a2 = client_a.next_op_id();
        let b1 = client_b.next_op_id();
        assert_ne!(a1, a2);
        assert_ne!(a1, b1);

        let mut deterministic = ClientState::with_op_prefix(false, "tab-alpha");
        assert_eq!(deterministic.next_op_id(), "op-tab-alpha-1");
        deterministic.set_op_prefix("tab-beta");
        assert_eq!(deterministic.next_op_id(), "op-tab-beta-2");
    }

    #[test]
    fn load_path_snapshot_preserves_last_seq_for_incremental_sse() {
        let with_seq: PathSnapshot = serde_json::from_value(json!({
            "addr": { "session": "s-seq", "branch": "main" },
            "head": null,
            "rev": 3,
            "last_seq": 42,
            "nodes": [],
            "run": null,
            "approvals": [],
            "plugins": []
        }))
        .unwrap_or_else(|e| panic!("deserialize path snapshot with last_seq: {e}"));
        let mut st = ClientState::new(false);
        st.load_path_snapshot(with_seq);
        assert_eq!(st.last_seq, 42);

        let without_seq: PathSnapshot = serde_json::from_value(json!({
            "addr": { "session": "s-seq", "branch": "main" },
            "head": null,
            "rev": 1,
            "nodes": []
        }))
        .unwrap_or_else(|e| panic!("deserialize legacy path snapshot: {e}"));
        st.load_path_snapshot(without_seq);
        assert_eq!(st.last_seq, 0);
    }

    #[test]
    fn plugin_trust_tombstone_removes_plugin_and_same_hash_reenable_restores() {
        let mut st = ClientState::new(false);
        st.load_path_snapshot(PathSnapshot {
            archived: false,
            title: String::new(),
            addr: SessionAddr {
                session: "s-plugin".to_owned(),
                branch: "main".to_owned(),
            },
            head: None,
            rev: 1,
            view_revision: 1,
            last_seq: 1,
            nodes: Vec::new(),
            run: None,
            failure: None,
            approvals: Vec::new(),
            session_rules: Vec::new(),
            wait_for: Vec::new(),
            plan: None,
            questions: Vec::new(),
            plugins: Vec::new(),
            branches: Vec::new(),
            stage_layout: vf_harness_proto::layout::StageLayoutRef::default(),
            file_rollback_files: Vec::new(),
            usage: None,
            permissions: None,
            models: Vec::new(),
            wired_limit_bytes: None,
            selection: None,
            context: None,
            steer: Vec::new(),            branch_map: Vec::new(),            can_sign_out: None,
            workspace: None,
            member: None,
            jobs: Vec::new(),
            review: None,
            turn_summaries: Vec::new(),
            session_speed: None,
        });

        let view_json = json!({"id": "bar", "title": "Bar", "spec": {
            "sections": [{ "kind": "section", "title": "Plugin item" }]
        }});
        st.apply_server_event(ServerEventEnvelope {
            seq: 2,
            event: ServerEvent::DocPatch {
                session_uid: "s-plugin".to_owned(),
                scope: "plugin_trust".to_owned(),
                plugin_id: "p.demo".to_owned(),
                branch_id: Some("main".to_owned()),
                key: None,
                value: json!({
                    "plugin_id": "p.demo",
                    "content_hash": "hash-same",
                    "origin": "project",
                    "disabled": false,
                    "needs_trust": false,
                    "views": [view_json.clone()],
                }),
            },
        });
        assert!(st.plugin_registrations.contains_key("p.demo"));
        assert_eq!(st.plugin_pages().count(), 1);
        assert!(!st.boundary.is_blocked("p.demo", "hash-same"));

        st.apply_server_event(ServerEventEnvelope {
            seq: 3,
            event: ServerEvent::DocPatch {
                session_uid: "s-plugin".to_owned(),
                scope: "plugin_trust".to_owned(),
                plugin_id: "p.demo".to_owned(),
                branch_id: Some("main".to_owned()),
                key: None,
                value: json!({
                    "plugin_id": "p.demo",
                    "content_hash": "hash-same",
                    "origin": "project",
                    "disabled": true,
                    "needs_trust": false,
                    "views": [view_json.clone()],
                }),
            },
        });
        assert!(st.boundary.is_blocked("p.demo", "hash-same"));

        st.apply_server_event(ServerEventEnvelope {
            seq: 4,
            event: ServerEvent::DocPatch {
                session_uid: "s-plugin".to_owned(),
                scope: "plugin_trust".to_owned(),
                plugin_id: "p.demo".to_owned(),
                branch_id: Some("main".to_owned()),
                key: None,
                value: json!({
                    "plugin_id": "p.demo",
                    "content_hash": "hash-same",
                    "origin": "project",
                    "disabled": false,
                    "needs_trust": false,
                    "views": [view_json.clone()],
                }),
            },
        });
        assert!(!st.boundary.is_blocked("p.demo", "hash-same"));
        assert_eq!(st.plugin_pages().count(), 1);

        st.apply_server_event(ServerEventEnvelope {
            seq: 5,
            event: ServerEvent::DocPatch {
                session_uid: "s-plugin".to_owned(),
                scope: "plugin_trust".to_owned(),
                plugin_id: "p.demo".to_owned(),
                branch_id: Some("main".to_owned()),
                key: None,
                value: json!({
                    "plugin_id": "p.demo",
                    "content_hash": "hash-same",
                    "origin": "project",
                    "removed": true,
                    "disabled": true,
                    "needs_trust": false,
                    "views": [],
                }),
            },
        });
        assert!(!st.plugin_registrations.contains_key("p.demo"));
        assert!(st.plugin_pages().next().is_none());
        assert!(st.boundary.records().is_empty());

        st.apply_server_event(ServerEventEnvelope {
            seq: 6,
            event: ServerEvent::DocPatch {
                session_uid: "s-plugin".to_owned(),
                scope: "plugin_trust".to_owned(),
                plugin_id: "p.demo".to_owned(),
                branch_id: Some("main".to_owned()),
                key: None,
                value: json!({
                    "plugin_id": "p.demo",
                    "content_hash": "hash-same",
                    "origin": "project",
                    "disabled": false,
                    "needs_trust": false,
                    "views": [view_json],
                }),
            },
        });
        assert!(st.plugin_registrations.contains_key("p.demo"));
        assert!(!st.boundary.is_blocked("p.demo", "hash-same"));
        assert_eq!(st.plugin_pages().count(), 1);
    }

    #[test]
    fn authoritative_needs_trust_and_session_switch_clear_stale_trust_cache() {
        let mut st = ClientState::new(false);
        st.load_snapshot(SessionSnapshot {
            session: SessionMeta {
                uid: "s-one".to_owned(),
                workspace_root: "/repo".to_owned(),
                title: "Session 1".to_owned(),
                active_branch: "main".to_owned(),
                created_ms: 1,
                archived: false,
            },
            branches: vec![Branch {
                session_uid: "s-one".to_owned(),
                id: "main".to_owned(),
                name: "main".to_owned(),
                head_node_id: None,
                rev: 1,
                updated_ms: 1,
            }],
            nodes: Vec::new(),
            execs: Vec::new(),
            last_seq: 1,
            view_revision: 1,
            plugins: Vec::new(),
            models: Vec::new(),
        });

        st.trusted_hashes
            .insert(("p.auth".to_owned(), "hash-1".to_owned()));
        st.prompted_trust_keys
            .insert(("p.auth".to_owned(), "hash-1".to_owned()));
        st.register_plugin_entry(PluginRegistration {
            plugin_id: "p.auth".to_owned(),
            content_hash: "hash-1".to_owned(),
            service_health: None,
            origin: Origin::Project,
            tier: PluginTier::C1,
            needs_trust: true,
            ..PluginRegistration::default()
        });
        assert!(
            !st.trusted_hashes
                .contains(&("p.auth".to_owned(), "hash-1".to_owned()))
        );
        assert!(st.pending_trust_requests.contains_key("p.auth"));

        st.trusted_hashes
            .insert(("p.auth".to_owned(), "hash-1".to_owned()));
        st.load_snapshot(SessionSnapshot {
            session: SessionMeta {
                uid: "s-two".to_owned(),
                workspace_root: "/repo".to_owned(),
                title: "Session 2".to_owned(),
                active_branch: "main".to_owned(),
                created_ms: 2,
                archived: false,
            },
            branches: vec![Branch {
                session_uid: "s-two".to_owned(),
                id: "main".to_owned(),
                name: "main".to_owned(),
                head_node_id: None,
                rev: 1,
                updated_ms: 2,
            }],
            nodes: Vec::new(),
            execs: Vec::new(),
            last_seq: 1,
            view_revision: 1,
            plugins: Vec::new(),
            models: Vec::new(),
        });
        assert!(st.trusted_hashes.is_empty());
        assert!(st.prompted_trust_keys.is_empty());
    }
}
