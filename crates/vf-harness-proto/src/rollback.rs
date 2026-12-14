use serde::{Deserialize, Serialize};

use crate::tree::SessionAddr;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileRollbackChange {
    Modified,
    Added,
    Deleted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileRollbackStatus {
    Clean,
    Conflict,
    AlreadyRestored,
    NoSavedCopy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileRollbackConflict {
    EditedAfter,
    EditedBetween,
    Recreated,
    Removed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileRollbackChoice {
    RestoreBefore,
    KeepCurrent,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRollbackSelection {
    pub path: String,
    pub choice: FileRollbackChoice,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRollbackRange {
    pub anchor_node_id: Option<i64>,
    pub tip_node_id: i64,
    pub steps: u64,
    pub first_step: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRollbackImage {
    pub hash: String,
    pub bytes: u64,
    pub lines: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modified_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRollbackPlanFile {
    pub path: String,
    pub change: FileRollbackChange,
    pub status: FileRollbackStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub conflict: Option<FileRollbackConflict>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_choice: Option<FileRollbackChoice>,
    pub call_node_ids: Vec<i64>,
    pub binary: bool,
    pub before: Option<FileRollbackImage>,
    pub after: Option<FileRollbackImage>,
    pub current: Option<FileRollbackImage>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRollbackUntrackedCall {
    pub call_node_id: i64,
    pub tool: String,
    pub summary: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileRollbackBlocked {
    RunActive,
    BackgroundJobRunning,
    NoTrackedFiles,
}

/// A run that keeps a file rollback from starting. Its workspace overlaps the rollback root, or
/// it is writing one of the files the rollback would restore.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRollbackBlocker {
    pub addr: SessionAddr,
    pub run_id: i64,
    pub epoch: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRollbackPreflight {
    pub anchor: Option<i64>,
    pub tip: i64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRollbackUndoPreflight {
    pub record: i64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename = "file_rollback_plan")]
pub struct FileRollbackPlan {
    pub plan_id: String,
    pub plan_fp: String,
    pub range: FileRollbackRange,
    pub files: Vec<FileRollbackPlanFile>,
    pub untracked: Vec<FileRollbackUntrackedCall>,
    pub blocked: Option<FileRollbackBlocked>,
    /// The runs behind `RunActive`. The apply step checks again and cancels none of them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blockers: Vec<FileRollbackBlocker>,
    /// Managed background jobs currently running in this session.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub running_jobs: u32,
    /// Managed background jobs currently running in other sessions with an overlapping workspace.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub other_session_running_jobs: u32,
}

fn is_zero_u32(value: &u32) -> bool {
    *value == 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileRollbackVersion {
    Before,
    After,
    Current,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRollbackDiffRequest {
    pub plan: String,
    pub path: String,
    pub from: FileRollbackVersion,
    pub to: FileRollbackVersion,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FileRollbackDiffLine {
    Context {
        old_ln: u64,
        new_ln: u64,
        text: String,
    },
    Add {
        new_ln: u64,
        text: String,
    },
    Del {
        old_ln: u64,
        text: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FileRollbackDiff {
    Lines { lines: Vec<FileRollbackDiffLine> },
    TooLarge { too_large: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileRollbackOutcome {
    Restored,
    Deleted,
    Recreated,
    Kept,
    Stale,
    Failed,
    Pending,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRollbackOutcomeEntry {
    pub path: String,
    pub outcome: FileRollbackOutcome,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub saved_blob_hash: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub preserved: Vec<FileRollbackImage>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRollbackResult {
    pub record_node_id: i64,
    pub outcomes: Vec<FileRollbackOutcomeEntry>,
}

/// Immutable metadata carried by a rollback record node.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRollbackMeta {
    pub range: FileRollbackRange,
    pub plan_fp: String,
    pub files: Vec<FileRollbackRecordFile>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRollbackRecordFile {
    pub path: String,
    pub change: FileRollbackChange,
    pub choice: FileRollbackChoice,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub saved_blob_hash: Option<String>,
}

/// Durable state of a rollback file. Use Unknown when the writer dies with pending work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileRollbackFileState {
    Intent,
    Done,
    Unknown,
}

/// File state projected into a branch snapshot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRollbackFileRow {
    pub node_id: i64,
    pub path: String,
    pub state: FileRollbackFileState,
    pub outcome: Option<FileRollbackOutcome>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub saved_blob_hash: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub preserved: Vec<FileRollbackImage>,
}
