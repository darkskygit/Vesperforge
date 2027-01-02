use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::jobs::JobView;
use crate::plan::{AskUserAnswer, AskUserRequest, PlanSnapshot};
use crate::review::ReviewView;
use crate::session::SpeedTotals;
use crate::rollback::{FileRollbackOutcomeEntry, FileRollbackSelection};
use crate::tree::{ExecStatus, Node, OpId, SessionAddr, TurnSiblingsUpdate, TurnSummary};

/// Lifecycle state reported for a fenced run on a branch.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunPhase {
    Running,
    Parked,
    Done,
    Aborted,
    Interrupted,
    Failed,
    Fenced,
}

/// What a running step is doing now. A stage comes from an event the harness saw, never from
/// elapsed time.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunProgressStage {
    Queued,
    LoadingWeights,
    Prefilling,
    Decoding,
    RunningTool,
    WaitingJob {
        job_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pattern: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        backend_stage: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        queue_position: Option<u64>,
    },
}

/// Where a plugin task came from. A chat task keeps the fields its clients already read.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PluginTaskOrigin {
    ChatNode { session_uid: String, call_node_id: i64 },
    GlobalTask {
        task_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        op_id: Option<String>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActivePluginTask {
    #[serde(flatten)]
    pub origin: PluginTaskOrigin,
    pub started_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item_index: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue_position: Option<u32>,
    /// One pending entry per batch item, so a view can hold each result's place until it lands.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub items: Vec<Value>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PluginViewPatch {
    pub plugin_id: String,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub live_state: std::collections::BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_state_seq: Option<u64>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub records: std::collections::BTreeMap<String, Vec<crate::ext::Record>>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub docs: std::collections::BTreeMap<String, std::collections::BTreeMap<String, crate::ext::PluginDocument>>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub user_docs: std::collections::BTreeMap<String, std::collections::BTreeMap<String, crate::ext::PluginDocument>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_health: Option<ServiceHealthView>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub receipt_appended: Vec<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub media_receipts: Vec<crate::tree::PluginReceipt>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub task_receipts: Vec<crate::tree::PluginTaskReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_tasks: Option<Vec<ActivePluginTask>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ServiceHealthView {
    Starting,
    Running,
    Restarting { crash_count: usize, reason: String, stderr: String },
    Quarantined { crash_count: usize, span_s: u64, reason: String, stderr: String },
    Stopped,
}

fn is_zero_u64(value: &u64) -> bool {
    *value == 0
}

/// One in-flight tool call whose arguments are still streaming from the model.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallDraftView {
    pub call_id: String,
    pub tool: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub summary: String,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub arg_bytes: u64,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub done: bool,
}

/// Incremental server-sent event payload for browser and headless clients.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerEvent {
    PluginViewPatch(PluginViewPatch),
    TokenDelta {
        session_uid: String,
        branch_id: String,
        run_id: i64,
        epoch: u64,
        delta: String,
    },
    ReasoningDelta {
        session_uid: String,
        branch_id: String,
        run_id: i64,
        epoch: u64,
        delta: String,
    },
    ToolCallDraft {
        session_uid: String,
        branch_id: String,
        run_id: i64,
        epoch: u64,
        calls: Vec<ToolCallDraftView>,
    },
    NodeCommitted {
        session_uid: String,
        branch_id: String,
        node: Node,
    },
    BranchMoved {
        session_uid: String,
        branch_id: String,
        #[serde(default)]
        head_node_id: Option<i64>,
        rev: u64,
    },
    DocPatch {
        session_uid: String,
        scope: String,
        plugin_id: String,
        #[serde(default)]
        branch_id: Option<String>,
        #[serde(default)]
        key: Option<String>,
        value: Value,
    },
    UiRegistryUpdated {
        view_revision: u64,
        #[serde(default)]
        slots: Vec<String>,
    },
    RunState {
        session_uid: String,
        branch_id: String,
        run_id: i64,
        epoch: u64,
        phase: RunPhase,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        turn_key: Option<String>,
        /// Only a driver waiting for input can resume with this key.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resume_turn_key: Option<String>,
    },
    /// Volatile stage of a running step. `completed` of `total` and `percent` are set only
    /// when the backend reported them. A client shows what is set and nothing else.
    RunProgress {
        session_uid: String,
        branch_id: String,
        run_id: i64,
        epoch: u64,
        stage: RunProgressStage,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        completed: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        total: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        percent: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cached_tokens: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        generated_tokens: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        elapsed_ms: Option<f64>,
    },
    ToolCallUpdated {
        session_uid: String,
        branch_id: String,
        run_id: i64,
        call_node_id: i64,
        tool: String,
        status: ExecStatus,
    },
    UsageUpdated {
        session_uid: String,
        branch_id: String,
        used: u64,
        #[serde(default)]
        size: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        input_tokens: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_tokens: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_read_tokens: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_write_tokens: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prefill_tokens: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prefill_ms: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prefill_tok_s: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        decode_ms: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        decode_tok_s: Option<f32>,
        /// Speed sums over every model call of the session, this one included.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_speed: Option<SpeedTotals>,
    },
    ApprovalRequested {
        session_uid: String,
        branch_id: String,
        run_id: i64,
        approval: ApprovalId,
        tool: String,
        args: Value,
        principal: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_rule: Option<SessionRuleView>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        scope_tags: Vec<String>,
    },
    /// Durable state update for a managed background job.
    JobUpdated {
        session_uid: String,
        branch_id: String,
        job: JobView,
    },
    /// Volatile live output chunk from a foreground shell command or managed background job.
    ExecOutputDelta {
        session_uid: String,
        branch_id: String,
        call_node_id: i64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        job_id: Option<String>,
        chunk: String,
    },
    /// A committed `update_plan` call changed the plan of the branch.
    PlanUpdated {
        session_uid: String,
        branch_id: String,
        run_id: i64,
        plan: PlanSnapshot,
    },
    /// An interactive run waits for a person to answer `request` with `AnswerUser`.
    UserQuestionRequested {
        session_uid: String,
        branch_id: String,
        run_id: i64,
        request: AskUserRequest,
    },
    FileRollbackSettled {
        session_uid: String,
        branch_id: String,
        node_id: i64,
        outcomes: Vec<FileRollbackOutcomeEntry>,
    },
    /// The review of a branch started, reported a finding, changed a finding's status or ended.
    /// It carries the whole review, so the latest event replaces what a client shows.
    ReviewUpdated {
        session_uid: String,
        branch_id: String,
        review: ReviewView,
    },
    /// The session causal tree structure or a node bookmark changed. Clients invalidate cached
    /// tree views when `tree_rev` advances, and apply incremental sibling or turn summary updates
    /// without reloading the page.
    TreeUpdated {
        session_uid: String,
        tree_rev: u64,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        updated_siblings: Vec<TurnSiblingsUpdate>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        turn_summary: Option<TurnSummary>,
    },
    Error {
        code: String,
        message: String,
        #[serde(default)]
        pointer: Option<String>,
    },
}

/// Pending approval handle. The fingerprint binds the decision to the frozen call it was shown for.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ApprovalId {
    pub call_node_id: i64,
    pub fingerprint: String,
}

/// The run that asked for an approval. A subtask approval also shows on its parked ancestors,
/// so the source names the branch, run and principal of the actual call.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ApprovalSource {
    pub addr: SessionAddr,
    pub run_id: i64,
    pub principal: String,
}

/// Why a branch's run cannot go on. Each kind comes from a wait the kernel recorded, never from idle time.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaitKind {
    /// The driver parked the run until the user replies.
    User,
    /// A tool call waits for a human decision. `request_id` is the call node.
    Approval,
    /// An `ask_user` call waits for a person's answer. `request_id` is the call node.
    Question,
    /// The run waits for the subtask on branch `target`.
    Join,
}

/// One wait edge from the branch's run. An idle branch has none.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct WaitFor {
    pub kind: WaitKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<i64>,
}

/// Human decision on a pending approval.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalDecision {
    Allow,
    /// Allows this call and, for the rest of the session, later calls with the same program and
    /// subcommand or file writes under the same directory. The host refuses it for a call it
    /// cannot remember safely, and the approval stays pending.
    AllowSession,
    Deny,
}

/// What a remembered session approval covers.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionRuleKind {
    /// A shell command by program and subcommand.
    Command,
    /// File writes under a directory of the workspace.
    Dir,
    /// File writes to one file in the workspace root.
    File,
}

impl SessionRuleKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Command => "command",
            Self::Dir => "dir",
            Self::File => "file",
        }
    }
}

/// One approval a person can give, or gave, for the rest of a session. `label` is what it
/// covers, such as `cargo test` or `crates/vf-web/`. `id` names it for revoking.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SessionRuleView {
    pub id: String,
    pub kind: SessionRuleKind,
    pub label: String,
}

/// One part of user supplied content.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    Blob { hash: String, mime: String },
}

macro_rules! host_actions {
    ($($variant:ident => $name:literal),+ $(,)?) => {
        /// Action names reserved for the host instance.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub enum HostAction {
            $($variant),+
        }

        impl HostAction {
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];

            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $name),+
                }
            }

            pub fn parse(name: &str) -> Option<Self> {
                match name {
                    $($name => Some(Self::$variant),)+
                    _ => None,
                }
            }
        }
    };
}

host_actions! {
    TogglePluginDisabled => "toggle_plugin_disabled",
    SandboxAllowOnce => "sandbox_allow_once",
    SandboxKeepDenied => "sandbox_keep_denied",
    CancelPluginTrust => "cancel_plugin_trust",
    TrustPlugin => "trust_plugin",
    ReloadPlugin => "reload_plugin",
    RetryPlugin => "retry_plugin",
}

/// The access every run of a team works under. Read-only and workspace write keep the network
/// off. Full access needs a host that opens it.
#[derive(Default, Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TeamPreset {
    ReadOnly,
    #[default]
    WorkspaceWrite,
    Full,
}

impl TeamPreset {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "read_only",
            Self::WorkspaceWrite => "workspace_write",
            Self::Full => "full",
        }
    }
}

/// One run a person stops, as the team snapshot showed it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StopTarget {
    pub session: String,
    pub run: i64,
    pub epoch: i64,
}

/// Transport independent command accepted by the session kernel. It carries no credentials.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum KernelCommand {
    RunPluginTool {
        addr: SessionAddr,
        op: OpId,
        plugin: String,
        tool: String,
        args: Value,
        summary: String,
    },
    Prompt {
        addr: SessionAddr,
        op: OpId,
        content: Vec<ContentPart>,
        #[serde(default)]
        expected_head: Option<i64>,
        #[serde(default)]
        turn_key: Option<String>,
        /// Marks the prompt as the person's go-ahead for the branch plan. The user node records
        /// `plan_action: "implement"`, so a client can hide it.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        plan_implement: bool,
    },
    Steer {
        addr: SessionAddr,
        op: OpId,
        turn_key: String,
        content: Vec<ContentPart>,
    },
    Cancel {
        addr: SessionAddr,
    },
    SetConfig {
        addr: SessionAddr,
        op: OpId,
        key: String,
        value: Value,
    },
    Resolve {
        approval: ApprovalId,
        decision: ApprovalDecision,
    },
    /// Answers the `ask_user` call `call_node_id` that waits with `fingerprint`. `skipped` returns
    /// no answer, and the run goes on with its own assumptions.
    AnswerUser {
        addr: SessionAddr,
        op: OpId,
        call_node_id: i64,
        fingerprint: String,
        #[serde(flatten)]
        answer: AskUserAnswer,
        #[serde(default)]
        skipped: bool,
    },
    /// Picks a model of the launch catalog and a reasoning effort for the next run of an idle
    /// branch. `effort` names one of the model's efforts or `auto`. Without it a model change
    /// resets the effort to `auto` and the same model keeps its effort. `expected_head` is the
    /// head the caller read, so a change made from a stale view fails.
    SelectModel {
        addr: SessionAddr,
        op: OpId,
        expected_head: Option<i64>,
        model: String,
        #[serde(default)]
        effort: Option<String>,
    },
    Compact {
        addr: SessionAddr,
        op: OpId,
    },
    Fork {
        addr: SessionAddr,
        op: OpId,
        at: i64,
        name: String,
    },
    MoveHead {
        addr: SessionAddr,
        op: OpId,
        to: i64,
        expected_rev: u64,
    },
    FileRollback {
        addr: SessionAddr,
        op: OpId,
        plan_id: String,
        plan_fp: String,
        choices: Vec<FileRollbackSelection>,
    },
    Action {
        addr: SessionAddr,
        op: OpId,
        instance: String,
        view_revision: u64,
        action_id: String,
        #[serde(default)]
        input: Value,
    },
    /// Starts a team in `workspace`: its lead, the preset of all its runs and the person's first
    /// post to the lead, in one commit.
    CreateTeam {
        op: OpId,
        workspace: String,
        preset: TeamPreset,
        brief: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        selection: Option<crate::models::ModelSelection>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_uid: Option<String>,
        /// Blobs that ride with the brief. Each part is a `ContentPart::Blob`.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        attachments: Vec<ContentPart>,
    },
    /// A person's post from the chat of `team`. A target is `lead`, `everyone`, the session of one
    /// member or the lead session of another team. The recipients are fixed when the post commits,
    /// and each one gets its own delivery status.
    Post {
        op: OpId,
        team: i64,
        targets: Vec<String>,
        body: String,
        #[serde(default)]
        reply_to: Option<i64>,
        #[serde(default)]
        needs_reply: bool,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        selected_ids: Vec<String>,
        /// Blobs that ride with the post. Each part is a `ContentPart::Blob`.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        attachments: Vec<ContentPart>,
    },
    /// Stops the runs a person saw in the snapshot of `team`. A target whose run ended or that a
    /// newer turn replaced is skipped.
    StopMembers {
        team: i64,
        targets: Vec<StopTarget>,
    },
    /// Turns on or off whether `team` takes posts from other teams. Setting the same value again
    /// changes nothing, and the last setting wins.
    SetExternalInbox {
        team: i64,
        enabled: bool,
    },
    /// Copies the committed path from the root to `node` on `addr` into a new fine-grained session
    /// in the workspace `cwd`. The copy holds history only, and the source goes on.
    CopyPath {
        addr: SessionAddr,
        op: OpId,
        node: i64,
        cwd: String,
    },
    /// Keeps a side question and its answer as a new named branch under `anchor_head`, the
    /// complete turn boundary the side question answered from. The branch of `addr` keeps its head.
    KeepBtw {
        addr: SessionAddr,
        op: OpId,
        /// Exact `anchor_node_id` returned by `BtwFrame::Done`.
        anchor_head: Option<i64>,
        /// Branch display name. Defaults to `btw-<short id>`.
        #[serde(default)]
        name: Option<String>,
        question: String,
        answer: String,
    },
    /// Sets or clears a bookmark label on any immutable session node without mutating the node row.
    LabelNode {
        session_uid: String,
        op: OpId,
        node_id: i64,
        #[serde(default)]
        label: Option<String>,
    },
}

/// A side question about a branch. It never writes the branch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BtwRequest {
    pub question: String,
    /// Branch head the client saw. The kernel moves back to the nearest complete turn boundary.
    #[serde(default)]
    pub head: Option<i64>,
}

/// One frame of a side question stream.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BtwFrame {
    Started {
        /// Complete turn boundary the answer reads up to. `KeepBtw` needs it.
        anchor_node_id: Option<i64>,
        model: String,
    },
    ReasoningDelta {
        delta: String,
    },
    TokenDelta {
        delta: String,
    },
    Done {
        anchor_node_id: Option<i64>,
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cached_tokens: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_tokens: Option<u64>,
    },
    Error {
        code: String,
        message: String,
    },
}

/// Kernel event addressed to one branch. `seq` is set when the event is durable in the change log
/// and is `None` for volatile draft deltas that a slow reader may drop.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Envelope {
    pub addr: SessionAddr,
    #[serde(default)]
    pub run: Option<i64>,
    #[serde(default)]
    pub seq: Option<u64>,
    pub ev: ServerEvent,
}

/// Ordered event stream envelope carrying a monotonic change-log sequence cursor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ServerEventEnvelope {
    pub seq: u64,
    pub event: ServerEvent,
}

/// Client semantic action command dispatched to mutate server-owned state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionRequest {
    pub instance: String,
    pub view_revision: u64,
    pub action_id: String,
    pub op_id: String,
    #[serde(default)]
    pub input: Value,
}

/// Outcome returned by the server for a semantic action command.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ActionResponse {
    Accepted {
        op_id: String,
        rev: u64,
    },
    StaleView {
        expected_revision: u64,
        current_revision: u64,
    },
    Rejected {
        code: String,
        message: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::NodeKind;
    use serde_json::json;

    #[test]
    fn host_actions_have_unique_exact_wire_names() {
        let mut names = std::collections::BTreeSet::new();
        for &action in HostAction::ALL {
            let name = action.as_str();
            assert!(names.insert(name));
            assert_eq!(HostAction::parse(name), Some(action));
            assert_eq!(HostAction::parse(&name.to_uppercase()), None);
            assert_eq!(HostAction::parse(&format!(" {name}")), None);
            assert_eq!(HostAction::parse(&format!("{name} ")), None);
        }
        for name in ["", "unknown"] {
            assert_eq!(HostAction::parse(name), None);
        }
    }

    fn must<T, E: std::fmt::Display>(res: Result<T, E>) -> T {
        match res {
            Ok(val) => val,
            Err(err) => panic!("unexpected error: {err}"),
        }
    }

    #[test]
    fn run_progress_writes_only_the_reported_fields() -> Result<(), serde_json::Error> {
        let progress = |stage, completed, total, percent, detail: Option<&str>| {
            ServerEvent::RunProgress {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 7,
                epoch: 2,
                stage,
                completed,
                total,
                percent,
                detail: detail.map(ToOwned::to_owned),
                cached_tokens: None,
                generated_tokens: None,
                elapsed_ms: None,
            }
        };
        let head = json!({"type": "run_progress", "session_uid": "s1", "branch_id": "main", "run_id": 7, "epoch": 2});
        let with = |extra: Value| {
            let mut wire = head.clone();
            wire.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            wire
        };
        let cases = [
            (
                progress(RunProgressStage::Queued, None, None, None, Some("Waiting for memory")),
                with(json!({"stage": "queued", "detail": "Waiting for memory"})),
            ),
            (
                progress(RunProgressStage::LoadingWeights, None, None, Some(74.0), None),
                with(json!({"stage": "loading_weights", "percent": 74.0})),
            ),
            (
                progress(RunProgressStage::Prefilling, Some(64_000), Some(140_000), None, None),
                with(json!({"stage": "prefilling", "completed": 64_000, "total": 140_000})),
            ),
            (
                progress(RunProgressStage::Decoding, None, None, None, None),
                with(json!({"stage": "decoding"})),
            ),
            (
                progress(RunProgressStage::RunningTool, None, None, None, Some("bash")),
                with(json!({"stage": "running_tool", "detail": "bash"})),
            ),
        ];
        for (event, wire) in cases {
            assert_eq!(serde_json::to_value(&event)?, wire);
            assert_eq!(serde_json::from_value::<ServerEvent>(wire)?, event);
        }
        Ok(())
    }

    #[test]
    fn usage_without_token_details_keeps_its_wire_shape() -> Result<(), serde_json::Error> {
        let legacy = json!({
            "type": "usage_updated",
            "session_uid": "s1",
            "branch_id": "main",
            "used": 42,
            "size": null,
        });
        let event: ServerEvent = serde_json::from_value(legacy.clone())?;
        assert_eq!(serde_json::to_value(event)?, legacy);
        Ok(())
    }

    #[test]
    fn events_and_action_roundtrip_json() {
        let events = vec![
            ServerEvent::TokenDelta {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 1,
                epoch: 2,
                delta: "hello".to_owned(),
            },
            ServerEvent::ReasoningDelta {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 1,
                epoch: 2,
                delta: "thinking".to_owned(),
            },
            ServerEvent::NodeCommitted {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                node: Node {
                    id: 10,
                    session_uid: "s1".to_owned(),
                    parent_id: Some(9),
                    gen_id: Some(1),
                    kind: NodeKind::Assistant,
                    call_node_id: None,
                    call_id: None,
                    body: "done".to_owned(),
                    body_bytes: None,
                    body_truncated: false,
                    meta: None,
                    blobs: Vec::new(),
                    created_ms: 100,
                },
            },
            ServerEvent::BranchMoved {
                session_uid: "s1".to_owned(),
                branch_id: "exp".to_owned(),
                head_node_id: Some(10),
                rev: 4,
            },
            ServerEvent::DocPatch {
                session_uid: "s1".to_owned(),
                scope: "branch".to_owned(),
                plugin_id: "repo.check".to_owned(),
                branch_id: Some("main".to_owned()),
                key: Some("summary".to_owned()),
                value: json!({ "passed": 12 }),
            },
            ServerEvent::UiRegistryUpdated {
                view_revision: 5,
                slots: vec!["page".to_owned()],
            },
            ServerEvent::RunState {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 1,
                epoch: 2,
                phase: RunPhase::Done,
                turn_key: None,
                resume_turn_key: None,
            },
            ServerEvent::ToolCallUpdated {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 1,
                call_node_id: 12,
                tool: "bash".to_owned(),
                status: ExecStatus::Intent,
            },
            ServerEvent::UsageUpdated {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                used: 5120,
                size: Some(131_072),
                input_tokens: Some(4_096),
                output_tokens: Some(1_024),
                cache_read_tokens: None,
                cache_write_tokens: None,
                prefill_tokens: Some(4_096),
                prefill_ms: Some(320),
                prefill_tok_s: Some(12_800.0),
                decode_ms: Some(10_240),
                decode_tok_s: Some(100.0),
                session_speed: None,
            },
            ServerEvent::ApprovalRequested {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 1,
                approval: ApprovalId {
                    call_node_id: 12,
                    fingerprint: "ab".repeat(32),
                },
                tool: "bash".to_owned(),
                args: json!({ "command": "ls" }),
                principal: "root:1".to_owned(),
                reason: None,
                session_rule: Some(SessionRuleView {
                    id: "cmd:ls".to_owned(),
                    kind: SessionRuleKind::Command,
                    label: "ls".to_owned(),
                }),
                scope_tags: vec!["background".to_owned()],
            },
            ServerEvent::JobUpdated {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                job: JobView {
                    job_id: "job_1".to_owned(),
                    branch_id: "main".to_owned(),
                    call_node_id: 12,
                    command: "cargo watch".to_owned(),
                    status: crate::jobs::JobStatus::Running,
                    started_ms: 100,
                    ended_ms: None,
                    tail_lines: vec!["ready".to_owned()],
                },
            },
            ServerEvent::ExecOutputDelta {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                call_node_id: 12,
                job_id: Some("job_1".to_owned()),
                chunk: "ready\n".to_owned(),
            },
            ServerEvent::Error {
                code: "stale_view".to_owned(),
                message: "View revision mismatch".to_owned(),
                pointer: Some("/view_revision".to_owned()),
            },
        ];

        for (idx, event) in events.into_iter().enumerate() {
            let env = ServerEventEnvelope {
                seq: idx as u64 + 1,
                event,
            };
            let encoded = must(serde_json::to_string(&env));
            let decoded: ServerEventEnvelope = must(serde_json::from_str(&encoded));
            assert_eq!(env, decoded);
        }

        let req = ActionRequest {
            instance: "card-7".to_owned(),
            view_revision: 5,
            action_id: "rerun_checks".to_owned(),
            op_id: "op-99".to_owned(),
            input: json!({ "filter": "unit" }),
        };
        let req_back: ActionRequest =
            must(serde_json::from_str(&must(serde_json::to_string(&req))));
        assert_eq!(req, req_back);

        let responses = [
            ActionResponse::Accepted {
                op_id: "op-99".to_owned(),
                rev: 6,
            },
            ActionResponse::StaleView {
                expected_revision: 5,
                current_revision: 6,
            },
            ActionResponse::Rejected {
                code: "forbidden".to_owned(),
                message: "Read-only mode".to_owned(),
            },
        ];
        for resp in responses {
            let back: ActionResponse =
                must(serde_json::from_str(&must(serde_json::to_string(&resp))));
            assert_eq!(resp, back);
        }
    }

    #[test]
    fn wait_edges_and_approval_source_keep_their_wire_shape() -> Result<(), serde_json::Error> {
        let edges = vec![
            WaitFor {
                kind: WaitKind::User,
                target: None,
                request_id: None,
            },
            WaitFor {
                kind: WaitKind::Approval,
                target: None,
                request_id: Some(12),
            },
            WaitFor {
                kind: WaitKind::Question,
                target: None,
                request_id: Some(13),
            },
            WaitFor {
                kind: WaitKind::Join,
                target: Some("b1".to_owned()),
                request_id: None,
            },
        ];
        let wire = json!([
            {"kind": "user"},
            {"kind": "approval", "request_id": 12},
            {"kind": "question", "request_id": 13},
            {"kind": "join", "target": "b1"},
        ]);
        assert_eq!(serde_json::to_value(&edges)?, wire);
        assert_eq!(serde_json::from_value::<Vec<WaitFor>>(wire)?, edges);
        let source = ApprovalSource {
            addr: SessionAddr {
                session: "s1".to_owned(),
                branch: "b1".to_owned(),
            },
            run_id: 2,
            principal: "child:1>2".to_owned(),
        };
        let wire = json!({
            "addr": {"session": "s1", "branch": "b1"},
            "run_id": 2,
            "principal": "child:1>2",
        });
        assert_eq!(serde_json::to_value(&source)?, wire);
        assert_eq!(serde_json::from_value::<ApprovalSource>(wire)?, source);
        Ok(())
    }

    #[test]
    fn session_rules_keep_their_wire_shape() -> Result<(), serde_json::Error> {
        let rules = [
            (SessionRuleKind::Command, "command:cargo test", "cargo test"),
            (SessionRuleKind::Dir, "dir:crates/vf-web/", "crates/vf-web/"),
            (SessionRuleKind::File, "file:README.md", "README.md"),
        ];
        for (kind, id, label) in rules {
            let rule = SessionRuleView {
                id: id.to_owned(),
                kind,
                label: label.to_owned(),
            };
            let wire = json!({"id": id, "kind": kind.as_str(), "label": label});
            assert_eq!(serde_json::to_value(&rule)?, wire);
            assert_eq!(serde_json::from_value::<SessionRuleView>(wire)?, rule);
        }
        assert_eq!(
            serde_json::to_value(ApprovalDecision::AllowSession)?,
            json!("allow_session")
        );
        Ok(())
    }

    #[test]
    fn kernel_commands_and_envelope_roundtrip_json() {
        let addr = SessionAddr {
            session: "s1".to_owned(),
            branch: "main".to_owned(),
        };
        let op = || OpId("op-1".to_owned());
        let commands = vec![
            KernelCommand::Prompt {
                addr: addr.clone(),
                op: op(),
                content: vec![
                    ContentPart::Text {
                        text: "hi".to_owned(),
                    },
                    ContentPart::Blob {
                        hash: "cd".repeat(32),
                        mime: "image/png".to_owned(),
                    },
                ],
                expected_head: Some(3),
                turn_key: Some("t1".to_owned()),
                plan_implement: false,
            },
            KernelCommand::Steer {
                addr: addr.clone(),
                op: op(),
                turn_key: "t1".to_owned(),
                content: vec![ContentPart::Text {
                    text: "also".to_owned(),
                }],
            },
            KernelCommand::Cancel { addr: addr.clone() },
            KernelCommand::SetConfig {
                addr: addr.clone(),
                op: op(),
                key: "model".to_owned(),
                value: json!("local"),
            },
            KernelCommand::Resolve {
                approval: ApprovalId {
                    call_node_id: 9,
                    fingerprint: "ef".repeat(32),
                },
                decision: ApprovalDecision::Deny,
            },
            KernelCommand::Resolve {
                approval: ApprovalId {
                    call_node_id: 10,
                    fingerprint: "ab".repeat(32),
                },
                decision: ApprovalDecision::AllowSession,
            },
            KernelCommand::SelectModel {
                addr: addr.clone(),
                op: op(),
                expected_head: None,
                model: "org/alternate".to_owned(),
                effort: Some("high".to_owned()),
            },
            KernelCommand::Compact {
                addr: addr.clone(),
                op: op(),
            },
            KernelCommand::Fork {
                addr: addr.clone(),
                op: op(),
                at: 7,
                name: "retry".to_owned(),
            },
            KernelCommand::MoveHead {
                addr: addr.clone(),
                op: op(),
                to: 5,
                expected_rev: 2,
            },
            KernelCommand::Action {
                addr: addr.clone(),
                op: op(),
                instance: "card-1".to_owned(),
                view_revision: 4,
                action_id: "rerun".to_owned(),
                input: json!({}),
            },
            KernelCommand::CreateTeam {
                op: op(),
                workspace: "/work".to_owned(),
                preset: TeamPreset::WorkspaceWrite,
                brief: "plan the release".to_owned(),
                selection: None,
                session_uid: None,
                attachments: Vec::new(),
            },
            KernelCommand::Post {
                op: op(),
                team: 1,
                targets: vec!["lead".to_owned(), "member-1".to_owned()],
                body: "go on".to_owned(),
                reply_to: Some(4),
                needs_reply: false,
                selected_ids: Vec::new(),
                attachments: vec![ContentPart::Blob {
                    hash: "ab".repeat(32),
                    mime: "image/png".to_owned(),
                }],
            },
            KernelCommand::StopMembers {
                team: 1,
                targets: vec![StopTarget {
                    session: "member-1".to_owned(),
                    run: 7,
                    epoch: 2,
                }],
            },
            KernelCommand::SetExternalInbox {
                team: 1,
                enabled: false,
            },
            KernelCommand::CopyPath {
                addr: addr.clone(),
                op: op(),
                node: 9,
                cwd: "/elsewhere".to_owned(),
            },
            KernelCommand::KeepBtw {
                addr: addr.clone(),
                op: op(),
                anchor_head: Some(4),
                name: None,
                question: "why?".to_owned(),
                answer: "because".to_owned(),
            },
        ];
        for cmd in commands {
            let back: KernelCommand =
                must(serde_json::from_str(&must(serde_json::to_string(&cmd))));
            assert_eq!(cmd, back);
        }

        let env = Envelope {
            addr,
            run: Some(1),
            seq: None,
            ev: ServerEvent::TokenDelta {
                session_uid: "s1".to_owned(),
                branch_id: "main".to_owned(),
                run_id: 1,
                epoch: 1,
                delta: "x".to_owned(),
            },
        };
        let back: Envelope = must(serde_json::from_str(&must(serde_json::to_string(&env))));
        assert_eq!(env, back);
    }
}

/// Controls whether branch events include full committed tool output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PayloadMode {
    #[default]
    Compact,
    Full,
}
