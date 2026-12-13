//! Workspace views: the changes of a workspace against its base, the isolated copy a session or
//! member works in, and the outcome of applying a patch.

use serde::{Deserialize, Serialize};

/// The changes of a workspace against its base. `git` is false when the workspace is not in a
/// Git repository, and then `files` is empty.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitDiffView {
    pub git: bool,
    /// The commit the changes are against.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<String>,
    pub files: Vec<GitFileDiff>,
    /// Some file lost its lines because the view reached its byte limit.
    pub truncated: bool,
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
    pub hunks: Vec<GitDiffHunk>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitDiffHunk {
    pub old_start: u64,
    pub old_lines: u64,
    pub new_start: u64,
    pub new_lines: u64,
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
