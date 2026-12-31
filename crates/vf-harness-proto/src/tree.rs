use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::workspace::{GitFileDiff, GitFileStatus};

pub const BRANCH_SUMMARY_TURN_KEY: &str = "branch_summary";

/// Session-level metadata stored for a causal conversation tree.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionMeta {
    pub uid: String,
    pub workspace_root: String,
    #[serde(default)]
    pub title: String,
    #[serde(default = "default_branch")]
    pub active_branch: String,
    pub created_ms: i64,
    #[serde(default)]
    pub archived: bool,
}

fn default_branch() -> String {
    "main".to_owned()
}

/// Address of one branch of one session. Every command and event names its branch explicitly.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SessionAddr {
    pub session: String,
    pub branch: String,
}

/// Client idempotency key of a command, unique per session.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct OpId(pub String);

/// Named branch pointer into an append-only session node tree.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Branch {
    pub session_uid: String,
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub head_node_id: Option<i64>,
    pub rev: u64,
    pub updated_ms: i64,
}

/// Causal node kind in the append-only conversation tree.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
    System,
    User,
    Assistant,
    Reasoning,
    ToolCall,
    ToolResult,
    SkippedToolResult,
    Compaction,
    Summary,
    PluginStatePatch,
    Config,
    Inject,
    Override,
    FileRollback,
}

impl NodeKind {
    /// Returns the stored and wire name of the kind.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Reasoning => "reasoning",
            Self::ToolCall => "tool_call",
            Self::ToolResult => "tool_result",
            Self::SkippedToolResult => "skipped_tool_result",
            Self::Compaction => "compaction",
            Self::Summary => "summary",
            Self::PluginStatePatch => "plugin_state_patch",
            Self::Config => "config",
            Self::Inject => "inject",
            Self::Override => "override",
            Self::FileRollback => "file_rollback",
        }
    }

    /// Parses a stored kind name.
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|kind| kind.as_str() == name)
    }

    const ALL: [Self; 14] = [
        Self::System,
        Self::User,
        Self::Assistant,
        Self::Reasoning,
        Self::ToolCall,
        Self::ToolResult,
        Self::SkippedToolResult,
        Self::Compaction,
        Self::Summary,
        Self::PluginStatePatch,
        Self::Config,
        Self::Inject,
        Self::Override,
        Self::FileRollback,
    ];
}

/// Content-addressed blob attachment reference bound to a node slot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlobRef {
    pub slot: String,
    pub recipe_hash: String,
    pub content_hash: String,
    pub mime: String,
    pub byte_len: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audience: Option<AttachmentAudience>,
    /// Width and height in pixels as a browser shows the image, after its EXIF orientation.
    /// `None` when the content is not a readable image or was stored before sizes were kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_size: Option<[u32; 2]>,
}

/// Maximum inline byte length kept for `NodeKind::ToolResult` bodies in a path snapshot.
pub const SNAPSHOT_TOOL_RESULT_PREVIEW_BYTES: usize = 4 * 1024;

/// Maximum inline byte length kept for raw tool output in a turn detail response.
pub const TURN_DETAIL_RAW_OUTPUT_LIMIT_BYTES: usize = 2 * 1024 * 1024;

/// Immutable node entry in a session tree.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Node {
    pub id: i64,
    pub session_uid: String,
    #[serde(default)]
    pub parent_id: Option<i64>,
    #[serde(default)]
    pub gen_id: Option<i64>,
    pub kind: NodeKind,
    #[serde(default)]
    pub call_node_id: Option<i64>,
    #[serde(default)]
    pub call_id: Option<String>,
    #[serde(default)]
    pub body: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub body_truncated: bool,
    #[serde(default)]
    pub meta: Option<Value>,
    #[serde(default)]
    pub blobs: Vec<BlobRef>,
    pub created_ms: i64,
}

/// Execution domain classification for tool intent tracking.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecClass {
    Read,
    FsWrite,
    Shell,
    Plugin,
    Mcp,
}

/// Durable execution state recorded around external side effects.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecStatus {
    Awaiting,
    Approved,
    Intent,
    Done,
    Unknown,
    Failed,
    Denied,
}

impl ExecClass {
    /// Returns the stored name of the class.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::FsWrite => "fs_write",
            Self::Shell => "shell",
            Self::Plugin => "plugin",
            Self::Mcp => "mcp",
        }
    }
}

impl ExecStatus {
    /// Returns the stored name of the state.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Awaiting => "awaiting",
            Self::Approved => "approved",
            Self::Intent => "intent",
            Self::Done => "done",
            Self::Unknown => "unknown",
            Self::Failed => "failed",
            Self::Denied => "denied",
        }
    }

    /// Parses a stored state name.
    pub fn parse(name: &str) -> Option<Self> {
        [
            Self::Awaiting,
            Self::Approved,
            Self::Intent,
            Self::Done,
            Self::Unknown,
            Self::Failed,
            Self::Denied,
        ]
        .into_iter()
        .find(|state| state.as_str() == name)
    }
}

/// Tool execution ledger record capturing intent, frozen arguments, and file images.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExecRecord {
    pub call_node_id: i64,
    pub run_id: i64,
    pub class: ExecClass,
    pub status: ExecStatus,
    #[serde(default)]
    pub final_args: Option<Value>,
    #[serde(default)]
    pub file_path: Option<String>,
    #[serde(default)]
    pub before_recipe: Option<String>,
    #[serde(default)]
    pub after_recipe: Option<String>,
    #[serde(default)]
    pub receipt_recipe: Option<String>,
}

/// One sibling branch choice sharing the same parent node as a turn on the active path.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SiblingTurnRef {
    pub turn_node_id: i64,
    pub leaf_node_id: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_id: Option<String>,
}

/// Updated sibling turn choices emitted when a fork, branch move, or new turn changes a branch point.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnSiblingsUpdate {
    pub turn_node_id: i64,
    pub siblings: Vec<SiblingTurnRef>,
}

/// Aggregated telemetry and change summary for one user turn on a branch path.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TurnSummary {
    pub turn_node_id: i64,
    pub tip_node_id: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// Total prompt tokens across all model calls in this turn (`uncached_in + cache_read + cache_write`).
    pub prompt_tokens: u64,
    pub uncached_in: u64,
    pub tokens_out: u64,
    pub cache_read: u64,
    pub cache_write: u64,
    /// Time to first token of the first model call in this turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_tok_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_tok_s: Option<f64>,
    /// The speed sums behind `prefill_tok_s` and `decode_tok_s`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<crate::session::SpeedTotals>,
    pub duration_ms: u64,
    pub tool_count: u32,
    #[serde(default)]
    pub changed_files: Vec<String>,
    /// All sibling user turns sharing this turn's parent node, ordered by `turn_node_id ASC`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub siblings: Vec<SiblingTurnRef>,
}

/// Compact intra-turn skeleton item (`Assistant` or `ToolCall`) embedded in `TreeTurnNode`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TreeItemSkeleton {
    pub node_id: i64,
    pub kind: NodeKind,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bookmark_label: Option<String>,
}

fn default_turn_kind() -> NodeKind { NodeKind::User }

/// Lightweight turn skeleton node in a full session causal tree view.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TreeTurnNode {
    #[serde(default = "default_turn_kind")]
    pub kind: NodeKind,
    pub turn_node_id: i64,
    pub tip_node_id: i64,
    #[serde(default)]
    pub parent_node_id: Option<i64>,
    #[serde(default)]
    pub user_parent_node_id: Option<i64>,
    /// Zero-based turn nesting depth from the session root.
    pub depth: u32,
    #[serde(default)]
    pub branch_ids: Vec<String>,
    pub is_detached_tip: bool,
    pub on_active_path: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bookmark_label: Option<String>,
    pub prompt_preview: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_reply_node_id: Option<i64>,
    pub reply_preview: String,
    #[serde(default)]
    pub tool_names: Vec<String>,
    #[serde(default)]
    pub changed_files: Vec<String>,
    /// Number of distinct model generations recorded in this turn. Zero means no generation ran yet.
    pub steps: u32,
    /// Total output tokens across all generations in this turn. Zero means no token data was recorded.
    pub tokens_out: u64,
    /// Total generation duration in milliseconds across this turn. Zero means no timing data was recorded.
    pub duration_ms: u64,
    pub has_compaction: bool,
    pub has_file_checkpoint: bool,
    pub created_ms: i64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub items: Vec<TreeItemSkeleton>,
}

/// Full session causal tree skeleton covering named branches and detached tips.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionTreeView {
    pub session_uid: String,
    pub active_branch: String,
    #[serde(default)]
    pub active_head_node_id: Option<i64>,
    pub tree_rev: u64,
    #[serde(default)]
    pub branches: Vec<Branch>,
    #[serde(default)]
    pub nodes: Vec<TreeTurnNode>,
    pub total_nodes: u64,
    pub truncated: bool,
}

/// How tree navigation moves or creates a branch head at a target node.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TreeNavigateMode {
    RewindInPlace,
    ForkBranch,
}

/// Whether navigation lands before or after the target node.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TreeNavigatePlacement {
    Before,
    #[default]
    After,
}

/// Request payload for tree navigation with optional file restore and abandoned branch summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TreeNavigateRequest {
    pub target_node_id: i64,
    pub mode: TreeNavigateMode,
    #[serde(default)]
    pub placement: TreeNavigatePlacement,
    #[serde(default)]
    pub branch_name: Option<String>,
    #[serde(default)]
    pub expected_rev: Option<u64>,
    #[serde(default)]
    pub restore_files: bool,
    #[serde(default)]
    pub summarize_abandoned: bool,
    #[serde(default)]
    pub summary_focus: Option<String>,
}

/// Wire result returned by tree navigation, including optional prefill, file rollback, and async
/// branch summary handles.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NavigateTreeResponse {
    pub branch_id: String,
    #[serde(default)]
    pub head_node_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rollback_node_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary_run_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary_node_id: Option<i64>,
    pub abandoned_turns: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prefill_blobs: Vec<BlobRef>,
}

/// Read-only preview summary for navigating to any node in a solo session tree.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TreeNavigatePreview {
    pub target_node_id: i64,
    #[serde(default)]
    pub effective_head_node_id: Option<i64>,
    #[serde(default)]
    pub lca_node_id: Option<i64>,
    pub leaves_turns: u64,
    pub leaves_has_reply: bool,
    pub joins_other_line: bool,
    pub restore_files: u64,
    pub conflicted_files: u64,
    pub other_line_modified_files: bool,
    pub running_jobs: u32,
}

/// Structured approval outcome recorded for a tool call.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ToolApprovalSource {
    Auto,
    ApprovedOnce,
    AllowedByRule { rule: String },
    Denied,
    BlockedInPlan,
}

/// Per-step generation telemetry inside a turn detail view.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TurnStepTelemetry {
    /// Total prompt tokens for this call (`uncached_in + cache_read + cache_write`).
    pub prompt_tokens: u64,
    pub uncached_in: u64,
    pub tokens_out: u64,
    pub cache_read: u64,
    pub cache_write: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_tok_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_tok_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
}

/// Compact file change reference attached to a write or edit tool step.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnStepFileRef {
    pub path: String,
    pub status: GitFileStatus,
    pub added: u64,
    pub removed: u64,
}

/// Full tool call and output detail inside a single turn step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TurnToolCallDetail {
    pub call_node_id: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_node_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    pub tool: String,
    pub args: Value,
    pub output: String,
    pub output_total_bytes: u64,
    pub output_truncated: bool,
    pub is_error: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approval_source: Option<ToolApprovalSource>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub changed_file: Option<TurnStepFileRef>,
}

/// One model generation step inside a turn detail view.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TurnStepDetail {
    pub step_index: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gen_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_node_id: Option<i64>,
    pub reasoning: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_node_id: Option<i64>,
    pub text: String,
    pub telemetry: TurnStepTelemetry,
    #[serde(default)]
    pub tool_calls: Vec<TurnToolCallDetail>,
}

/// Historical file diff reconstructed from stored before and after file blobs for one turn.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnFileDiff {
    pub diff: GitFileDiff,
    #[serde(default)]
    pub call_node_ids: Vec<i64>,
}

/// On-demand full detail payload for one turn in a session.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TurnDetailView {
    pub turn_node_id: i64,
    pub tip_node_id: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_id: Option<String>,
    pub prompt: String,
    pub created_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bookmark_label: Option<String>,
    pub summary: TurnSummary,
    #[serde(default)]
    pub steps: Vec<TurnStepDetail>,
    #[serde(default)]
    pub files: Vec<TurnFileDiff>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn must<T, E: std::fmt::Display>(res: Result<T, E>) -> T {
        match res {
            Ok(val) => val,
            Err(err) => panic!("unexpected error: {err}"),
        }
    }

    fn assert_wire<T>(value: &T, wire: Value)
    where
        T: Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
    {
        assert_eq!(must(serde_json::to_value(value)), wire);
        assert_eq!(&must(serde_json::from_value::<T>(wire)), value);
    }

    #[test]
    fn tree_dtos_match_the_wire_format() {
        let meta = SessionMeta {
            uid: "0194f000-0000-7000-8000-000000000001".to_owned(),
            workspace_root: "/workspace/repo".to_owned(),
            title: "Harness prototype".to_owned(),
            active_branch: "main".to_owned(),
            created_ms: 1_700_000_000_000,
            archived: false,
        };
        assert_wire(&meta, json!({
            "uid": "0194f000-0000-7000-8000-000000000001",
            "workspace_root": "/workspace/repo",
            "title": "Harness prototype",
            "active_branch": "main",
            "created_ms": 1_700_000_000_000i64,
            "archived": false
        }));

        let branch = Branch {
            session_uid: meta.uid.clone(),
            id: "main".to_owned(),
            name: "Main".to_owned(),
            head_node_id: Some(42),
            rev: 7,
            updated_ms: 1_700_000_001_000,
        };
        assert_wire(&branch, json!({
            "session_uid": "0194f000-0000-7000-8000-000000000001",
            "id": "main", "name": "Main", "head_node_id": 42, "rev": 7,
            "updated_ms": 1_700_000_001_000i64
        }));

        let node = Node {
            id: 42,
            session_uid: meta.uid,
            parent_id: Some(41),
            gen_id: Some(9),
            kind: NodeKind::SkippedToolResult,
            call_node_id: Some(40),
            call_id: Some("call_c".to_owned()),
            body: "[Skipped: user branched before execution]".to_owned(),
            body_bytes: None,
            body_truncated: false,
            meta: Some(json!({ "is_error": true })),
            blobs: vec![BlobRef {
                slot: "attachment:0".to_owned(),
                recipe_hash: "aa".repeat(32),
                content_hash: "bb".repeat(32),
                mime: "image/png".to_owned(),
                byte_len: 1024,
                audience: None,
                image_size: Some([640, 480]),
            }],
            created_ms: 1_700_000_002_000,
        };
        let mut blob_wire = json!({
            "slot": "attachment:0",
            "recipe_hash": "aa".repeat(32),
            "content_hash": "bb".repeat(32),
            "mime": "image/png",
            "byte_len": 1024,
            "image_size": [640, 480]
        });
        assert_wire(&node, json!({
            "id": 42, "session_uid": "0194f000-0000-7000-8000-000000000001",
            "parent_id": 41, "gen_id": 9, "kind": "skipped_tool_result",
            "call_node_id": 40, "call_id": "call_c",
            "body": "[Skipped: user branched before execution]",
            "meta": {"is_error": true}, "blobs": [blob_wire],
            "created_ms": 1_700_000_002_000i64
        }));
        // Snapshots written before image dimensions omit the field.
        blob_wire.as_object_mut().unwrap().remove("image_size");
        let mut sizeless = node.blobs[0].clone();
        sizeless.image_size = None;
        assert_wire(&sizeless, blob_wire);

        let exec = ExecRecord {
            call_node_id: 40,
            run_id: 3,
            class: ExecClass::FsWrite,
            status: ExecStatus::Done,
            final_args: Some(json!({ "path": "src/main.rs" })),
            file_path: Some("src/main.rs".to_owned()),
            before_recipe: Some("cc".repeat(32)),
            after_recipe: Some("dd".repeat(32)),
            receipt_recipe: None,
        };
        assert_wire(&exec, json!({
            "call_node_id": 40, "run_id": 3, "class": "fs_write", "status": "done",
            "final_args": {"path": "src/main.rs"}, "file_path": "src/main.rs",
            "before_recipe": "cc".repeat(32), "after_recipe": "dd".repeat(32),
            "receipt_recipe": null
        }));

        let addr = SessionAddr {
            session: "0194f000-0000-7000-8000-000000000001".to_owned(),
            branch: "alt1".to_owned(),
        };
        assert_wire(&addr, json!({
            "session": "0194f000-0000-7000-8000-000000000001", "branch": "alt1"
        }));
        assert_wire(&OpId("op-1".to_owned()), json!("op-1"));
        for kind in NodeKind::ALL {
            assert_eq!(
                must(serde_json::to_string(&kind)),
                format!("\"{}\"", kind.as_str())
            );
            assert_eq!(NodeKind::parse(kind.as_str()), Some(kind));
        }
        for state in [
            ExecStatus::Awaiting,
            ExecStatus::Approved,
            ExecStatus::Intent,
            ExecStatus::Done,
            ExecStatus::Unknown,
            ExecStatus::Failed,
            ExecStatus::Denied,
        ] {
            assert_eq!(
                must(serde_json::to_string(&state)),
                format!("\"{}\"", state.as_str())
            );
            assert_eq!(ExecStatus::parse(state.as_str()), Some(state));
        }
        for (kind, wire) in [
            (NodeKind::Config, "\"config\""),
            (NodeKind::Inject, "\"inject\""),
            (NodeKind::Override, "\"override\""),
        ] {
            assert_eq!(must(serde_json::to_string(&kind)), wire);
        }
    }
}

/// Who receives a tool's attachment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttachmentAudience {
    #[default]
    UserOnly,
    ModelOnly,
    Both,
}

impl AttachmentAudience {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UserOnly => "user_only",
            Self::ModelOnly => "model_only",
            Self::Both => "both",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolAttachment {
    pub blob_hash: String,
    pub mime: String,
    #[serde(default)]
    pub audience: AttachmentAudience,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<Value>,
    /// What lists and view patches show of `meta`. Without it the host outlines `meta`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<Value>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReceiptQuery {
    pub before_ms: Option<i64>,
    pub before_node_id: Option<i64>,
    /// Continues after this global task, whose rows follow the chat rows of the same millisecond.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before_task_id: Option<String>,
    pub tool_name: Option<String>,
    pub status: Option<String>,
    #[serde(default)]
    pub pinned_only: bool,
    #[serde(default)]
    pub with_attachments: bool,
    #[serde(default = "default_receipt_limit")]
    pub limit: u32,
    /// Limits the page to receipts of this session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_uid: Option<String>,
    /// Adds the finished global tasks when no session limits the list.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub include_global: bool,
}

fn default_receipt_limit() -> u32 { 64 }

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginReceipt {
    pub call_node_id: i64,
    pub session_uid: String,
    pub branch_id: String,
    pub tool_name: String,
    pub status: String,
    pub created_ms: i64,
    pub summary: Value,
    pub attachments: Vec<ReceiptAttachment>,
}

/// Receipt of a finished global task, which belongs to no session. `created_ms` is when it finished.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginTaskReceipt {
    pub task_id: String, pub tool_name: String, pub status: String,
    pub created_ms: i64, pub summary: Value, pub attachments: Vec<ReceiptAttachment>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReceiptAttachment {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_node_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    pub blob_hash: String,
    pub mime: String,
    pub pinned: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    pub meta: Option<Value>,
}
