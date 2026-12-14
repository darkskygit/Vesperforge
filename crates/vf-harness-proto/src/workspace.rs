//! Workspace views: the changes of a workspace against its base, the isolated copy a session or
//! member works in, and the outcome of applying a patch.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// The changes of a workspace against its base. `git` is false when the workspace is not in a
/// Git repository, and `has_baseline` is true whenever the workspace has a Git or copy baseline.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitDiffView {
    pub git: bool,
    /// True when the workspace has a baseline to compare against (Git repository or copy).
    #[serde(default)]
    pub has_baseline: bool,
    /// True when the workspace has an active run or an unfinished rollback intent.
    #[serde(default)]
    pub workspace_busy: bool,
    /// The commit the changes are against.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<String>,
    pub files: Vec<GitFileDiff>,
    /// Some file lost its lines because the view reached its byte limit.
    pub truncated: bool,
    /// The SHA-256 of each file's diff by path. A review finding names the hash it read, so a
    /// client can tell which findings a later change made stale.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub file_hashes: BTreeMap<String, String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GitFileStatus {
    Added,
    Modified,
    Deleted,
    /// A file turned into a link or back.
    TypeChanged,
    /// A new file Git does not track yet.
    Untracked,
}

/// One changed file. A binary file has counts of zero and no hunks. A truncated file keeps its
/// counts and loses some or all of its lines.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitFileDiff {
    /// Relative to the workspace root, with `/` separators.
    pub path: String,
    pub status: GitFileStatus,
    pub added: u64,
    pub removed: u64,
    pub binary: bool,
    pub truncated: bool,
    #[serde(default)]
    pub can_revert: bool,
    pub hunks: Vec<GitDiffHunk>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitDiffHunk {
    pub old_start: u64,
    pub old_lines: u64,
    pub new_start: u64,
    pub new_lines: u64,
    #[serde(default)]
    pub can_revert: bool,
    pub lines: Vec<GitDiffLine>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GitLineKind {
    Context,
    Added,
    Removed,
}

/// One line of a hunk without its end of line. A removed line has no new number and an added
/// line has no old number.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitDiffLine {
    pub kind: GitLineKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub old_line: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_line: Option<u64>,
    pub text: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub no_newline: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IsolationKind {
    /// A Git worktree of the source repository. It shares the object store.
    Worktree,
    /// A copy of a directory outside Git, with a `base` copy to compare against.
    Copy,
}

/// The isolated workspace a session or member works in.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorktreeInfo {
    pub kind: IsolationKind,
    /// The directory the session works in.
    pub root: String,
    /// The workspace it was made from.
    pub source: String,
    /// The commit that holds the source as it was, uncommitted changes included. Only a worktree
    /// has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<String>,
    /// The branch the source had checked out, or `worktree` for a detached source. Only a
    /// worktree has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_label: Option<String>,
}

/// The outcome of applying a patch to a workspace. Nothing is written unless `applied` is true.
/// A dry run checks only: it never applies, and empty `conflicts` and `message` mean the patch
/// would apply.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApplyPatchResult {
    pub applied: bool,
    #[serde(default)]
    pub dry_run: bool,
    /// The files the patch touches.
    pub files: Vec<String>,
    /// The touched files that have uncommitted changes or that the patch does not fit.
    pub conflicts: Vec<String>,
    /// Why the patch was refused, empty when it applied.
    pub message: String,
}

/// What a request to apply a patch may ask. An empty body applies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApplyPatchRequest {
    #[serde(default)]
    pub dry_run: bool,
}

/// A request to revert one file or one hunk in a session workspace against its baseline.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "scope", rename_all = "snake_case", deny_unknown_fields)]
pub enum RevertDiffRequest {
    /// Reverts an entire changed or untracked file to its baseline.
    File {
        path: String,
        #[serde(default)]
        confirm_irreversible: bool,
    },
    /// Reverts one exact hunk. Fails with a conflict when truncated or surrounding lines shifted.
    Hunk {
        path: String,
        hunk: GitDiffHunk,
        #[serde(default)]
        confirm_irreversible: bool,
    },
}

/// The outcome of reverting one file or one hunk in a session workspace.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevertDiffResult {
    pub reverted: bool,
    pub path: String,
    #[serde(default)]
    pub needs_confirm: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undo_id: Option<String>,
    /// Fresh diff view read immediately after the revert.
    pub diff: GitDiffView,
}

/// A request to restore the single-slot in-memory snapshot captured before the last diff revert.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UndoRevertRequest {
    pub undo_id: String,
}
