use serde::{Deserialize, Serialize};
use serde_json::Value;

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
    /// Width and height in pixels as a browser shows the image, after its EXIF orientation.
    /// `None` when the content is not a readable image or was stored before sizes were kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_size: Option<[u32; 2]>,
}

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

    #[test]
    fn tree_dtos_roundtrip_json() {
        let meta = SessionMeta {
            uid: "0194f000-0000-7000-8000-000000000001".to_owned(),
            workspace_root: "/workspace/repo".to_owned(),
            title: "Harness prototype".to_owned(),
            active_branch: "main".to_owned(),
            created_ms: 1_700_000_000_000,
            archived: false,
        };
        let meta_back: SessionMeta =
            must(serde_json::from_str(&must(serde_json::to_string(&meta))));
        assert_eq!(meta, meta_back);

        let branch = Branch {
            session_uid: meta.uid.clone(),
            id: "main".to_owned(),
            name: "Main".to_owned(),
            head_node_id: Some(42),
            rev: 7,
            updated_ms: 1_700_000_001_000,
        };
        let branch_back: Branch = must(serde_json::from_str(&must(serde_json::to_string(&branch))));
        assert_eq!(branch, branch_back);

        let node = Node {
            id: 42,
            session_uid: meta.uid,
            parent_id: Some(41),
            gen_id: Some(9),
            kind: NodeKind::SkippedToolResult,
            call_node_id: Some(40),
            call_id: Some("call_c".to_owned()),
            body: "[Skipped: user branched before execution]".to_owned(),
            meta: Some(json!({ "is_error": true })),
            blobs: vec![BlobRef {
                slot: "attachment:0".to_owned(),
                recipe_hash: "aa".repeat(32),
                content_hash: "bb".repeat(32),
                mime: "image/png".to_owned(),
                byte_len: 1024,
                image_size: Some([640, 480]),
            }],
            created_ms: 1_700_000_002_000,
        };
        let node_back: Node = must(serde_json::from_str(&must(serde_json::to_string(&node))));
        assert_eq!(node, node_back);
        // A blob without a size leaves the field out, and JSON from before the field reads as
        // no size.
        let mut sizeless = node.blobs[0].clone();
        sizeless.image_size = None;
        let wire = must(serde_json::to_value(&sizeless));
        assert!(wire.get("image_size").is_none(), "{wire}");
        assert_eq!(wire["byte_len"], 1024);
        let old: BlobRef = must(serde_json::from_value(wire));
        assert_eq!(old, sizeless);
        assert_eq!(
            must(serde_json::to_value(&node.blobs[0]))["image_size"],
            json!([640, 480])
        );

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
        let exec_back: ExecRecord = must(serde_json::from_str(&must(serde_json::to_string(&exec))));
        assert_eq!(exec, exec_back);

        let addr = SessionAddr {
            session: "0194f000-0000-7000-8000-000000000001".to_owned(),
            branch: "alt1".to_owned(),
        };
        let addr_back: SessionAddr =
            must(serde_json::from_str(&must(serde_json::to_string(&addr))));
        assert_eq!(addr, addr_back);
        assert_eq!(
            must(serde_json::to_string(&OpId("op-1".to_owned()))),
            "\"op-1\""
        );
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
