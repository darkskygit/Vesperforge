//! Member copies. A team that lets its members write at the same time gives each member its own
//! copy of the shared workspace instead of one shared root with one writer at a time.
//!
//! A copy lives in the data directory under the member session uid and is made by
//! `workspace_git::isolate`. In a Git repository it is a detached worktree whose base commit holds
//! the shared root as it was, uncommitted changes included, so neither the object store nor
//! ignored build output is copied. Outside Git it is a `base` copy and a `root` copy. The member's
//! changes leave the copy only as a patch against its base, which `apply_team_member_patch`
//! applies to the shared root only when it applies whole and touches no uncommitted change. A copy
//! separates results only. It adds no sandbox: full access still reaches every other directory,
//! and a symbolic link keeps its target.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use vf_harness_proto::workspace::{ApplyPatchResult, GitFileStatus, IsolationKind};

use crate::kernel::workspace_git::{self, Record};
use crate::kernel::{KernelError, SessionKernel};

const COPIES: &str = "team-copies";
const CONTEXT: usize = 3;

impl SessionKernel {
    /// The data directory of this kernel.
    pub(in crate::kernel) fn data_dir(&self) -> Result<PathBuf, KernelError> {
        let data = self
            .inner
            .file_locks_dir
            .parent()
            .ok_or_else(|| KernelError::Invalid("data directory has no parent".into()))?;
        Ok(data.canonicalize()?)
    }

    fn copy_of(&self, member: &str) -> Result<PathBuf, KernelError> {
        uuid::Uuid::parse_str(member)
            .map_err(|_| KernelError::Invalid("a member copy is named by a session uid".into()))?;
        Ok(self.data_dir()?.join(COPIES).join(member))
    }

    /// The record of the copy of `member`, or `None` when it has none.
    pub(in crate::kernel) fn copy_record(&self, member: &str) -> Result<Option<Record>, KernelError> {
        workspace_git::record(&self.copy_of(member)?)
    }

    /// Copies the shared workspace for the member session `member` before it starts and returns
    /// the root the member works in. It holds the writer lease of the shared root while it reads,
    /// so no harness write lands halfway. It never writes to the shared root. Any failure removes
    /// what it made and returns the error, and the member must not start: a member of a team with
    /// copies never falls back to the shared root.
    pub async fn prepare_copy(&self, member: &str, shared: &Path) -> Result<PathBuf, KernelError> {
        let shared = shared.canonicalize()?;
        let dir = self.copy_of(member)?;
        workspace_git::refuse_overlap(&self.data_dir()?, &shared)?;
        if dir.exists() {
            return Err(KernelError::Conflict(format!("member {member} already has a copy")));
        }
        let lease = self.writer_lease(&shared).await?;
        let made = tokio::task::spawn_blocking(move || workspace_git::isolate(&shared, &dir))
            .await
            .map_err(|err| KernelError::Invalid(format!("copy task failed: {err}")))
            .flatten();
        drop(lease);
        Ok(made?.root)
    }

    /// The changes in the copy of `member` against its base, as a Git style unified diff with
    /// `a/` and `b/` prefixes that `git apply` takes in the shared root. A worktree copy encodes
    /// binary files. A plain copy names a binary change, or one over `TEXT_LIMIT` on either side,
    /// without encoding it, so copy that file from the member root. Files of equal length are
    /// compared in chunks. `.git` directories stay out.
    pub fn export_patch(&self, member: &str) -> Result<Vec<u8>, KernelError> {
        let dir = self.copy_of(member)?;
        if !dir.is_dir() {
            return Err(KernelError::NotFound(format!("member {member} has no copy")));
        }
        isolation_patch(&dir)
    }

    /// Applies the patch of the isolated workspace in `dir` to `target` under the writer lease of
    /// `target`, whole or not at all.
    pub(in crate::kernel) async fn apply_isolation_patch(
        &self,
        dir: PathBuf,
        target: PathBuf,
        dry_run: bool,
    ) -> Result<ApplyPatchResult, KernelError> {
        let lease = self.writer_lease(&target).await?;
        let result = tokio::task::spawn_blocking(move || {
            let patch = isolation_patch(&dir)?;
            workspace_git::apply_patch(&target, &patch, dry_run)
        })
        .await
        .map_err(|err| KernelError::Invalid(format!("apply task failed: {err}")))
        .flatten();
        drop(lease);
        result
    }

    /// The shared root of `team` when the database records `member` as a member of it. Returns
    /// `NotFound` when the team or member does not exist or when `member` belongs to another team.
    fn member_of_team(&self, team: i64, member: &str) -> Result<PathBuf, KernelError> {
        let shared: Option<String> = self.with_db(|conn| {
            Ok(rusqlite::OptionalExtension::optional(conn.query_row(
                "SELECT lead.workspace_root FROM member m
                 JOIN session s ON s.id = m.session_id
                 JOIN team t ON t.id = m.team_id
                 JOIN session lead ON lead.id = t.lead_session_id
                 WHERE m.team_id = ?1 AND s.uid = ?2",
                rusqlite::params![team, member],
                |row| row.get(0),
            ))?)
        })?;
        shared.map(PathBuf::from).ok_or_else(|| {
            KernelError::NotFound(format!("member {member} not found in team {team}"))
        })
    }

    /// Exports the patch of `member` only when the database records `member` as a member of
    /// `team`. Returns `NotFound` when the team or member does not exist, when `member` belongs
    /// to another team, or when `member` has no copy.
    pub fn export_team_member_patch(&self, team: i64, member: &str) -> Result<Vec<u8>, KernelError> {
        self.member_of_team(team, member)?;
        self.export_patch(member)
    }

    /// Applies the patch of `member` to the shared root of `team` under its writer lease. The
    /// patch applies whole or not at all: a touched file with uncommitted changes, one the patch
    /// does not fit, or a binary change a plain copy cannot encode refuses it with those files
    /// named and nothing written. A dry run only checks.
    pub async fn apply_team_member_patch(
        &self,
        team: i64,
        member: &str,
        dry_run: bool,
    ) -> Result<ApplyPatchResult, KernelError> {
        let shared = self.member_of_team(team, member)?;
        let dir = self.copy_of(member)?;
        if !dir.is_dir() {
            return Err(KernelError::NotFound(format!("member {member} has no copy")));
        }
        self.apply_isolation_patch(dir, shared, dry_run).await
    }

    /// Lists changed `(path, kind)` pairs in the copy of `member` against its base, or `None`
    /// when `member` has no workspace copy on disk.
    pub(super) fn copy_changes(
        &self,
        member: &str,
    ) -> Result<Option<Vec<(String, &'static str)>>, KernelError> {
        let Ok(dir) = self.copy_of(member) else {
            return Ok(None);
        };
        if !dir.is_dir() {
            return Ok(None);
        }
        if let Some(record) = workspace_git::record(&dir)?
            && record.kind == IsolationKind::Worktree
        {
            let Some(files) = workspace_git::changed_files(&record.root, record.base.as_deref())?
            else {
                return Ok(Some(Vec::new()));
            };
            let kind = |status| match status {
                GitFileStatus::Added | GitFileStatus::Untracked => "added",
                GitFileStatus::Deleted => "deleted",
                GitFileStatus::Modified | GitFileStatus::TypeChanged => "modified",
            };
            return Ok(Some(files.into_iter().map(|(path, status)| (path, kind(status))).collect()));
        }
        let mut base = BTreeMap::new();
        let mut root = BTreeMap::new();
        entries(&dir.join("base"), "", &mut base)?;
        entries(&dir.join("root"), "", &mut root)?;
        let mut paths: Vec<&String> = base.keys().chain(root.keys()).collect();
        paths.sort();
        paths.dedup();
        let mut out = Vec::new();
        for path in paths {
            match (base.get(path), root.get(path)) {
                (None, Some(_)) => out.push((path.clone(), "added")),
                (Some(_), None) => out.push((path.clone(), "deleted")),
                (Some(old), Some(new)) => {
                    if old.mode != new.mode || !same_bytes(old, new)? {
                        out.push((path.clone(), "modified"));
                    }
                }
                (None, None) => {}
            }
        }
        Ok(Some(out))
    }

    /// Removes the copy of `member` if it exists, and for a worktree its own entry in the
    /// repository and nothing else.
    pub(in crate::kernel) fn remove_copy(&self, member: &str) -> Result<(), KernelError> {
        workspace_git::remove(&self.copy_of(member)?)
    }
}

/// The changes of the isolated workspace in `dir` against its base as a Git style patch. A
/// worktree encodes binary files. A plain copy names a binary change, or one over `TEXT_LIMIT`
/// on either side, without encoding it, and applying refuses such a patch.
pub(in crate::kernel) fn isolation_patch(dir: &Path) -> Result<Vec<u8>, KernelError> {
    if let Some(record) = workspace_git::record(dir)?
        && record.kind == IsolationKind::Worktree
    {
        let base = record
            .base
            .ok_or_else(|| KernelError::Invalid("the worktree has no base".into()))?;
        return workspace_git::export_patch(&record.root, &base, dir);
    }
    let mut base = BTreeMap::new();
    let mut root = BTreeMap::new();
    entries(&dir.join("base"), "", &mut base)?;
    entries(&dir.join("root"), "", &mut root)?;
    let mut paths: Vec<&String> = base.keys().chain(root.keys()).collect();
    paths.sort();
    paths.dedup();
    let mut patch = String::new();
    for path in paths {
        file_patch(&mut patch, path, base.get(path), root.get(path))?;
    }
    Ok(patch.into_bytes())
}

#[cfg(unix)]
fn executable(meta: &fs::Metadata) -> bool {
    use std::os::unix::fs::PermissionsExt;
    meta.permissions().mode() & 0o111 != 0
}

#[cfg(not(unix))]
fn executable(_: &fs::Metadata) -> bool {
    false
}

/// Text larger than this on either side counts as a binary change. A file this large is not merged
/// line by line, and the limit bounds an export to two such files in memory at a time.
pub(super) const TEXT_LIMIT: u64 = 4 * 1024 * 1024;
/// Equal lengths are compared in chunks of this size, so a large file is never held whole.
const CHUNK: usize = 64 * 1024;

/// A file as Git records it: its mode, its length and where its bytes are.
pub(in crate::kernel) struct Entry {
    pub(in crate::kernel) mode: &'static str,
    pub(in crate::kernel) len: u64,
    pub(in crate::kernel) content: Content,
}

pub(in crate::kernel) enum Content {
    File(PathBuf),
    Link(Vec<u8>),
}

impl Entry {
    fn read(&self) -> Result<Vec<u8>, KernelError> {
        Ok(match &self.content {
            Content::File(path) => fs::read(path)?,
            Content::Link(target) => target.clone(),
        })
    }
}

pub(in crate::kernel) fn entries(
    dir: &Path,
    prefix: &str,
    out: &mut BTreeMap<String, Entry>,
) -> Result<(), KernelError> {
    for child in fs::read_dir(dir)? {
        let child = child?;
        let name = child.file_name();
        let name = name
            .to_str()
            .ok_or_else(|| KernelError::Invalid("a copied file name is not UTF-8".into()))?;
        let path = format!("{prefix}{name}");
        let kind = child.file_type()?;
        if kind.is_dir() {
            if name != ".git" {
                entries(&child.path(), &format!("{path}/"), out)?;
            }
        } else if kind.is_symlink() {
            let target = fs::read_link(child.path())?;
            let bytes = target.as_os_str().as_encoded_bytes().to_vec();
            let len = bytes.len() as u64;
            out.insert(path, Entry { mode: "120000", len, content: Content::Link(bytes) });
        } else if kind.is_file() {
            let meta = child.metadata()?;
            let mode = if executable(&meta) { "100755" } else { "100644" };
            let content = Content::File(child.path());
            out.insert(path, Entry { mode, len: meta.len(), content });
        }
    }
    Ok(())
}

/// Reads until `buf` is full or the file ends.
fn fill(file: &mut fs::File, buf: &mut [u8]) -> Result<usize, KernelError> {
    let mut filled = 0;
    while filled < buf.len() {
        match file.read(&mut buf[filled..])? {
            0 => break,
            n => filled += n,
        }
    }
    Ok(filled)
}

/// Whether two entries hold the same bytes. Only equal lengths are read, chunk by chunk.
pub(in crate::kernel) fn same_bytes(a: &Entry, b: &Entry) -> Result<bool, KernelError> {
    if a.len != b.len {
        return Ok(false);
    }
    match (&a.content, &b.content) {
        (Content::Link(a), Content::Link(b)) => Ok(a == b),
        (Content::File(a), Content::File(b)) => {
            let (mut a, mut b) = (fs::File::open(a)?, fs::File::open(b)?);
            let (mut left, mut right) = (vec![0; CHUNK], vec![0; CHUNK]);
            loop {
                let (n, m) = (fill(&mut a, &mut left)?, fill(&mut b, &mut right)?);
                if left[..n] != right[..m] {
                    return Ok(false);
                }
                if n == 0 {
                    return Ok(true);
                }
            }
        }
        _ => Ok(false),
    }
}

/// The text of one side, or `None` when it is too large, not UTF-8 or holds a NUL byte.
pub(in crate::kernel) fn text(entry: Option<&Entry>) -> Result<Option<String>, KernelError> {
    let Some(entry) = entry else {
        return Ok(Some(String::new()));
    };
    if entry.len > TEXT_LIMIT {
        return Ok(None);
    }
    Ok(String::from_utf8(entry.read()?)
        .ok()
        .filter(|text| !text.contains('\0')))
}

fn file_patch(
    patch: &mut String,
    path: &str,
    old: Option<&Entry>,
    new: Option<&Entry>,
) -> Result<(), KernelError> {
    let same = match (old, new) {
        (Some(old), Some(new)) => same_bytes(old, new)?,
        _ => false,
    };
    if same && old.map(|e| e.mode) == new.map(|e| e.mode) {
        return Ok(());
    }
    let _ = writeln!(patch, "diff --git a/{path} b/{path}");
    match (old, new) {
        (None, Some(new)) => {
            let _ = writeln!(patch, "new file mode {}", new.mode);
        }
        (Some(old), None) => {
            let _ = writeln!(patch, "deleted file mode {}", old.mode);
        }
        (Some(old), Some(new)) if old.mode != new.mode => {
            let _ = writeln!(patch, "old mode {}\nnew mode {}", old.mode, new.mode);
        }
        _ => {}
    }
    if same || (old.map_or(0, |e| e.len) == 0 && new.map_or(0, |e| e.len) == 0) {
        return Ok(());
    }
    let (Some(before), Some(after)) = (text(old)?, text(new)?) else {
        let _ = writeln!(patch, "Binary files a/{path} and b/{path} differ");
        return Ok(());
    };
    let side = |entry: Option<&Entry>, prefix: &str| match entry {
        Some(_) => format!("{prefix}/{path}"),
        None => "/dev/null".to_owned(),
    };
    let _ = writeln!(patch, "--- {}\n+++ {}", side(old, "a"), side(new, "b"));
    hunk(patch, &before, &after);
    Ok(())
}

/// One hunk from the first to the last changed line, with up to three lines of context.
pub(in crate::kernel) fn hunk(patch: &mut String, before: &str, after: &str) {
    let old: Vec<&str> = before.split_inclusive('\n').collect();
    let new: Vec<&str> = after.split_inclusive('\n').collect();
    let prefix = old.iter().zip(&new).take_while(|(a, b)| a == b).count();
    let suffix = old[prefix..]
        .iter()
        .rev()
        .zip(new[prefix..].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    let start = prefix.saturating_sub(CONTEXT);
    let tail = suffix.min(CONTEXT);
    let (old_end, new_end) = (old.len() - suffix + tail, new.len() - suffix + tail);
    let range = |len: usize| {
        let count = len - start;
        let first = if count == 0 { start } else { start + 1 };
        format!("{first},{count}")
    };
    let _ = writeln!(patch, "@@ -{} +{} @@", range(old_end), range(new_end));
    let mut line = |mark: char, text: &str| {
        patch.push(mark);
        patch.push_str(text);
        if !text.ends_with('\n') {
            patch.push_str("\n\\ No newline at end of file\n");
        }
    };
    for text in &old[start..prefix] {
        line(' ', text);
    }
    for text in &old[prefix..old.len() - suffix] {
        line('-', text);
    }
    for text in &new[prefix..new.len() - suffix] {
        line('+', text);
    }
    for text in &old[old.len() - suffix..old_end] {
        line(' ', text);
    }
}
