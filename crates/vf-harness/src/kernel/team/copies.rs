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

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::io::Read as _;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rusqlite::{Connection, OptionalExtension, Transaction, params};
use sha2::{Digest, Sha256};
use vf_harness_proto::team::{TeamDiffStats, TeamPatchState};
use vf_harness_proto::workspace::{ApplyPatchResult, GitDiffView, GitFileStatus, IsolationKind};

use crate::builtin::team::MemberDiffArgs;
use crate::kernel::workspace_git::{self, Record};
use crate::kernel::{KernelError, SessionKernel};

const COPIES: &str = "team-copies";
const CONTEXT: usize = 3;

impl SessionKernel {
    /// The data directory of this kernel.
    pub(crate) fn data_dir(&self) -> Result<PathBuf, KernelError> {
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
    pub(in crate::kernel) fn copy_record(
        &self,
        member: &str,
    ) -> Result<Option<Record>, KernelError> {
        let Some(dir) = self.existing_copy_dir(member)? else {
            return Ok(None);
        };
        workspace_git::record(&dir)
    }

    pub async fn prepare_copy(&self, member: &str, shared: &Path) -> Result<PathBuf, KernelError> {
        Ok(self.prepare_copies_for_members(shared, &[member.to_owned()], None).await?.remove(0).1)
    }

    /// Prepares `count` isolated workspace copies of `shared` in one batch.
    pub async fn prepare_copies_batch(&self, shared: &Path, count: usize) -> Result<Vec<(String, PathBuf)>, KernelError> {
        self.prepare_copies_batch_cancellable(shared, count, None).await
    }

    pub(in crate::kernel) async fn prepare_copies_batch_cancellable(
        &self, shared: &Path, count: usize, cancel: Option<Arc<AtomicBool>>,
    ) -> Result<Vec<(String, PathBuf)>, KernelError> {
        if count == 0 { return Ok(Vec::new()); }
        let members: Vec<String> = (0..count).map(|_| uuid::Uuid::now_v7().to_string()).collect();
        self.prepare_copies_for_members(shared, &members, cancel).await
    }

    async fn prepare_copies_for_members(
        &self, shared: &Path, members: &[String], cancel: Option<Arc<AtomicBool>>,
    ) -> Result<Vec<(String, PathBuf)>, KernelError> {
        let shared = self.validate_workspace(shared)?;
        let copies_dir = self.data_dir()?.join(COPIES);
        let mut dirs = Vec::with_capacity(members.len());
        for member in members {
            let dir = self.copy_of(member)?;
            if dir.exists() { return Err(KernelError::Conflict(format!("member {member} already has a copy"))); }
            dirs.push(dir);
        }
        let is_cancelled = || cancel.as_ref().is_some_and(|c| c.load(Ordering::Relaxed));
        if is_cancelled() { return Err(KernelError::Invalid("copy cancelled".into())); }

        let (s, c) = (shared.clone(), copies_dir.clone());
        let seed = tokio::task::spawn_blocking(move || workspace_git::prepare_clean_seed(&s, &c))
            .await.map_err(|err| KernelError::Invalid(format!("seed task failed: {err}")))??;

        if let Some(seed) = seed {
            if is_cancelled() { return Err(KernelError::Invalid("copy cancelled".into())); }
            let lease = self.writer_lease(&shared).await?;
            let first_dir = dirs[0].clone();
            let template = tokio::task::spawn_blocking(move || {
                let res = workspace_git::sample_and_prepare_template(seed, &first_dir);
                if res.is_err() { let _ = workspace_git::remove(&first_dir); }
                res
            }).await.map_err(|err| KernelError::Invalid(format!("copy task failed: {err}")))?;
            drop(lease);
            let template = template?;
            let had_first = template.first_record.is_some();
            let remaining = if had_first { dirs[1..].to_vec() } else { dirs.clone() };
            let cancel_w = cancel.clone();
            let rest = tokio::task::spawn_blocking(move || {
                workspace_git::materialize_batch_members(&template, &remaining, cancel_w.as_deref())
                    .map(|recs| (template.first_record, recs))
            }).await.map_err(|err| KernelError::Invalid(format!("copy task failed: {err}")))?;
            let (first_record, rest_records) = match rest {
                Ok(pair) => pair,
                Err(err) => {
                    if had_first { let _ = workspace_git::remove(&dirs[0]); }
                    return Err(err);
                }
            };
            let mut roots = Vec::with_capacity(members.len());
            if let Some(first) = first_record { roots.push(first.root); }
            roots.extend(rest_records.into_iter().map(|r| r.root));
            return Ok(members.iter().cloned().zip(roots).collect());
        }

        let lease = self.writer_lease(&shared).await?;
        let (first_shared, first_dir) = (shared.clone(), dirs[0].clone());
        let first = tokio::task::spawn_blocking(move || workspace_git::isolate(&first_shared, &first_dir))
            .await.map_err(|err| KernelError::Invalid(format!("copy task failed: {err}")))?;
        drop(lease);
        let first = first?;
        let mut roots = vec![first.root.clone()];
        if dirs.len() > 1 {
            let base = first.base_dir().ok_or_else(|| KernelError::Invalid("plain copy missing base dir".into()))?;
            let (rest_dirs, shared_copy, cancel_w) = (dirs[1..].to_vec(), shared.clone(), cancel.clone());
            let rest = tokio::task::spawn_blocking(move || -> Result<Vec<PathBuf>, KernelError> {
                std::thread::scope(|scope| {
                    let handles: Vec<_> = rest_dirs.iter().map(|dir| {
                        let (s, b, c) = (shared_copy.as_path(), base.as_path(), cancel_w.as_deref());
                        scope.spawn(move || {
                            if c.is_some_and(|c| c.load(Ordering::Relaxed)) { return Err(KernelError::Invalid("copy cancelled".into())); }
                            workspace_git::isolate_plain_copy(s, b, dir).map(|rec| rec.root)
                        })
                    }).collect();
                    handles.into_iter().map(|h| h.join().map_err(|_| KernelError::Invalid("copy worker panicked".into()))?).collect()
                })
            }).await.map_err(|err| KernelError::Invalid(format!("copy task failed: {err}")))?;
            match rest {
                Ok(more) => roots.extend(more),
                Err(err) => { for dir in &dirs { let _ = workspace_git::remove(dir); } return Err(err); }
            }
        }
        Ok(members.iter().cloned().zip(roots).collect())
    }

    /// Returns the copy directory of `member` if it exists, or `None` when absent or blocked by a non-directory.
    fn existing_copy_dir(&self, member: &str) -> Result<Option<PathBuf>, KernelError> {
        let dir = self.copy_of(member)?;
        match fs::metadata(&dir) {
            Ok(meta) if meta.is_dir() => Ok(Some(dir)),
            Ok(_) => Ok(None),
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                ) =>
            {
                Ok(None)
            }
            Err(err) => Err(err.into()),
        }
    }

    /// The changes in the copy of `member` against its base, as a Git style unified diff with
    /// `a/` and `b/` prefixes that `git apply` takes in the shared root. A worktree copy encodes
    /// binary files. A plain copy names a binary change, or one over `TEXT_LIMIT` on either side,
    /// without encoding it, so copy that file from the member root. Files of equal length are
    /// compared in chunks. `.git` directories stay out.
    pub fn export_patch(&self, member: &str) -> Result<Vec<u8>, KernelError> {
        let dir = self.existing_copy_dir(member)?.ok_or_else(|| {
            KernelError::NotFound(format!("member {member} has no copy"))
        })?;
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
    pub fn export_team_member_patch(
        &self,
        team: i64,
        member: &str,
    ) -> Result<Vec<u8>, KernelError> {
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
        let lease = self.writer_lease(&shared).await?;
        let kernel = self.clone();
        let uid = member.to_owned();
        tokio::task::spawn_blocking(move || {
            let _lease = lease;
            let admission = kernel.try_member_admission(&uid)?.ok_or_else(|| {
                KernelError::Busy("the member is opening a turn or updating its workspace".into())
            })?;
            let outcome = (|| {
                let id = kernel.with_db(|conn| {
                    let id = super::commands::member_id(conn, team, &uid)?;
                    check_patch_admission(conn, id)?;
                    Ok(id)
                })?;
                let (patch, _) = kernel.read_member_patch(&uid)?.ok_or_else(|| {
                    KernelError::NotFound(format!("member {uid} has no copy"))
                })?;
                let ledger = kernel.with_db(|conn| applied_patch(conn, id))?;
                let (result, applied) = patch.apply(&shared, &ledger, dry_run)?;
                if result.applied {
                    let env = kernel.write(|tx| {
                        check_patch_admission(tx, id)?;
                        if let Some(applied) = &applied {
                            applied.record(tx, id)?;
                        }
                        let addr = vf_harness_proto::tree::SessionAddr {
                            session: uid.clone(), branch: "main".to_owned(),
                        };
                        super::mail::member_event(
                            tx, team, id, &addr, "patch_state",
                            serde_json::json!({"patch_state": TeamPatchState::Applied, "diff_stats": patch.stats}),
                            None,
                        )
                    })?;
                    kernel.emit(vec![env]);
                }
                Ok(result)
            })();
            drop(admission);
            if let Ok(lead) = kernel.with_db(|conn| super::feed::lead_id(conn, team)) {
                kernel.wake_team(lead);
            }
            outcome
        }).await.map_err(|err| KernelError::Io(std::io::Error::other(err)))?
    }

    pub(in crate::kernel) fn inspect_team_member_diff(
        &self,
        team: i64,
        args: &MemberDiffArgs,
    ) -> Result<String, KernelError> {
        use super::commands::{member_id, retirement_of};
        let filter = args.path.as_deref().map(|p| p.strip_prefix(".").unwrap_or(p));
        if filter.is_some_and(|p| p.as_os_str().as_encoded_bytes().contains(&0)
            || p.components().any(|c| matches!(c, Component::Prefix(_) | Component::RootDir | Component::ParentDir))) {
            return Err(KernelError::Invalid("path must be workspace-relative and contain no parent directory".into()));
        }
        let (id, uid, name) = self.with_db(|conn| {
            let id = member_id(conn, team, args.member.trim())?;
            let (uid, name) = conn.query_row("SELECT uid, title FROM session WHERE id = ?1", [id],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)))?;
            Ok((id, uid, name))
        })?;
        let header = format!("Member {name} ({uid}):");
        let retirement = || self.with_db(|conn| retirement_of(conn, id, &uid));
        let mut retired = retirement()?;
        let mut patch = Ok(None);
        if retired.is_none() {
            patch = self.read_member_patch(&uid);
            retired = retirement()?;
        }
        if let Some(retired) = retired {
            let stats = retired.stats;
            return Ok(format!(
                "{header} retired, applied={}, files={} (+{} -{}). Workspace copy was removed at retirement.",
                retired.applied, stats.files, stats.added, stats.removed
            ));
        }
        let Some((patch, diff)) = patch? else {
            return Ok(format!("{header} shared workspace (copy: false), no isolated patch."));
        };
        let ledger = self.with_db(|conn| applied_patch(conn, id))?;
        let (check, _) = patch.apply(&self.member_of_team(team, &uid)?, &ledger, true)?;
        let TeamDiffStats { files, added, removed } = patch.stats;
        let (state, merge_check) = if ledger.0.as_ref() == Some(&patch.hash) {
            ("applied", "already_applied")
        } else if !check.message.is_empty() || !check.conflicts.is_empty() {
            ("pending", "conflict")
        } else {
            (if files == 0 { "clean" } else { "pending" }, "clean")
        };
        let mut out = format!("{header} state={state}, files={files} (+{added} -{removed}), merge_check={merge_check}\n");
        if merge_check == "conflict" {
            let _ = writeln!(out, "{}\nconflicts: {}", check.message, check.conflicts.join(", "));
        }
        let mut headers = HashSet::new();
        for file in diff.files.into_iter().filter(|f| filter.is_none_or(|p| Path::new(&f.path).starts_with(p))) {
            if filter.is_some() {
                headers.insert(format!("diff --git a/{0} b/{0}", file.path));
                if let Some(quoted) = quote_diff_path(&file.path) {
                    headers.insert(format!("diff --git \"a/{quoted}\" \"b/{quoted}\""));
                }
            }
            let _ = writeln!(out, "{} {} (+{} -{})", file_kind(file.status), file.path, file.added, file.removed);
        }
        let diff = String::from_utf8_lossy(&patch.bytes);
        let mut include = filter.is_none();
        let headers = &headers;
        let lines = diff.split_inclusive('\n').filter(move |line| {
            if filter.is_some() && line.starts_with("diff --git ") {
                include = headers.contains(line.strip_suffix('\n').unwrap_or(line));
            }
            include
        });
        append_diff_page(&mut out, lines, args);
        Ok(out)
    }

    pub(super) fn read_member_patch(&self, uid: &str) -> Result<Option<(MemberPatch, GitDiffView)>, KernelError> {
        let Some(diff) = self.member_copy_diff(uid)? else {
            return Ok(None);
        };
        let bytes = self.export_patch(uid)?;
        let hash = patch_hash(&bytes);
        Ok(Some((MemberPatch { bytes, hash, stats: diff_stats(&diff) }, diff)))
    }

    pub(in crate::kernel) fn member_copy_diff(
        &self,
        member: &str,
    ) -> Result<Option<GitDiffView>, KernelError> {
        let Some(dir) = self.existing_copy_dir(member)? else {
            return Ok(None);
        };
        if let Some(record) = workspace_git::record(&dir)?
            && record.kind == IsolationKind::Worktree
        {
            return workspace_git::worktree_diff(&record).map(Some);
        }
        workspace_git::copy_diff(&dir.join("base"), &dir.join("root")).map(Some)
    }

    pub(super) fn copy_summary(
        &self,
        member: &str,
        applied: Option<&str>,
    ) -> Result<(TeamPatchState, TeamDiffStats, Vec<(String, &'static str)>), KernelError> {
        let Some(diff) = self.member_copy_diff(member)? else {
            let state = if applied.is_some() {
                TeamPatchState::Applied
            } else {
                TeamPatchState::Clean
            };
            return Ok((state, TeamDiffStats::default(), Vec::new()));
        };
        let stats = diff_stats(&diff);
        let state = if diff.files.is_empty() {
            TeamPatchState::Clean
        } else if let Some(applied) = applied
            && patch_hash(&self.export_patch(member)?) == applied
        {
            TeamPatchState::Applied
        } else {
            TeamPatchState::Pending
        };
        let files = diff
            .files
            .into_iter()
            .map(|file| (file.path, file_kind(file.status)))
            .collect();
        Ok((state, stats, files))
    }

    pub(in crate::kernel) fn was_member_copy(&self, uid: &str, root: &Path) -> bool {
        self.copy_of(uid)
            .is_ok_and(|directory| root.starts_with(directory))
    }

    pub(in crate::kernel) fn unapplied_member_copy(
        &self,
        uid: &str,
        applied: Option<&str>,
    ) -> Result<bool, KernelError> {
        if self.copy_record(uid)?.is_none() {
            return Ok(false);
        }
        let patch = self.export_patch(uid)?;
        Ok(!patch.is_empty() && applied != Some(&patch_hash(&patch)))
    }

    pub(in crate::kernel) fn restore_member_copy(
        &self,
        uid: &str,
        shared: &Path,
    ) -> Result<PathBuf, KernelError> {
        let dir = self.copy_of(uid)?;
        match workspace_git::record(&dir)? {
            Some(record) => Ok(record.root),
            None => Ok(workspace_git::isolate(shared, &dir)?.root),
        }
    }

    /// Removes the copy of `member` if it exists, and for a worktree its own entry in the
    /// repository and nothing else.
    pub(in crate::kernel) fn remove_copy(&self, member: &str) -> Result<(), KernelError> {
        workspace_git::remove(&self.copy_of(member)?)
    }
}

fn file_kind(status: GitFileStatus) -> &'static str {
    match status {
        GitFileStatus::Added | GitFileStatus::Untracked => "added",
        GitFileStatus::Deleted => "deleted",
        GitFileStatus::Modified | GitFileStatus::TypeChanged => "modified",
    }
}

fn quote_diff_path(path: &str) -> Option<String> {
    let mut quoted = String::new();
    for c in path.chars() {
        match c {
            '\x07' => quoted.push_str("\\a"),
            '\x08' => quoted.push_str("\\b"),
            '\x0b' => quoted.push_str("\\v"),
            '\x0c' => quoted.push_str("\\f"),
            '\t' | '\n' | '\r' | '\\' | '"' => quoted.extend(c.escape_default()),
            c if c.is_ascii_control() => { let _ = write!(quoted, "\\{:03o}", c as u8); }
            _ => quoted.push(c),
        }
    }
    (quoted != path).then_some(quoted)
}

fn append_diff_page<'a>(out: &mut String, lines: impl Iterator<Item = &'a str> + Clone, args: &MemberDiffArgs) {
    let start = args.offset.map_or(0, |offset| offset.get() - 1);
    let limit = args.limit.map_or(500, |limit| limit.get());
    let mut budget = if args.limit.is_some() { 64 * 1024 } else { 32 * 1024 };
    let total = lines.clone().count();
    let mut shown = 0;
    let mut clipped = false;
    for line in lines.skip(start).take(limit) {
        if line.len() > budget {
            if shown == 0 {
                clipped = true;
                let _ = writeln!(out, "{}", &line[..line.floor_char_boundary(budget - 1)]);
                shown = 1;
            }
            break;
        }
        out.push_str(line);
        budget -= line.len();
        shown += 1;
    }
    if shown > 0 && (clipped || start + shown < total) {
        let end = start + shown;
        let _ = writeln!(out, "[Showing diff lines {}-{end} of {total}. Call member_diff with offset: {} to read more.]", start + 1, end + 1);
    }
}

/// A copy and its return patch read under the member admission and shared writer locks.
pub(super) struct MemberPatch {
    bytes: Vec<u8>,
    pub hash: String,
    pub stats: TeamDiffStats,
}

pub(super) struct AppliedPatch {
    hash: String,
    paths: Vec<String>,
}

impl MemberPatch {
    pub(super) fn apply(
        &self,
        shared: &Path,
        ledger: &(Option<String>, Vec<String>),
        dry_run: bool,
    ) -> Result<(ApplyPatchResult, Option<AppliedPatch>), KernelError> {
        let (previous, paths) = ledger;
        if previous.as_ref() == Some(&self.hash) {
            return Ok((
                ApplyPatchResult {
                    applied: !dry_run,
                    dry_run,
                    files: paths.clone(),
                    ..ApplyPatchResult::default()
                },
                None,
            ));
        }
        let result = workspace_git::apply_patch(shared, &self.bytes, dry_run)?;
        let record = if result.applied {
            let mut paths = paths.clone();
            paths.extend_from_slice(&result.files);
            paths.sort();
            paths.dedup();
            Some(AppliedPatch {
                hash: self.hash.clone(),
                paths,
            })
        } else {
            None
        };
        Ok((result, record))
    }
}

impl AppliedPatch {
    pub(super) fn record(&self, tx: &Transaction<'_>, session: i64) -> Result<(), KernelError> {
        let paths = serde_json::to_string(&self.paths)
            .map_err(|err| KernelError::Invalid(err.to_string()))?;
        tx.execute(
            "INSERT INTO team_member_profile (session_id, applied_sha256, applied_paths)
             VALUES (?1, ?2, ?3) ON CONFLICT(session_id) DO UPDATE SET
             applied_sha256 = excluded.applied_sha256, applied_paths = excluded.applied_paths",
            params![session, self.hash, paths],
        )?;
        Ok(())
    }
}

pub(super) fn check_patch_admission(conn: &Connection, session: i64) -> Result<(), KernelError> {
    let (archived, exited): (bool, bool) = conn.query_row(
        "SELECT s.archived, m.status = 'exited' FROM session s JOIN member m ON m.session_id = s.id
         WHERE s.id = ?1",
        [session],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    if archived || exited {
        return Err(KernelError::Rejected {
            code: if archived {
                "session_archived"
            } else {
                "member_session"
            },
            message: "patches apply only from active team members",
        });
    }
    check_member_idle(conn, session)?;
    let reaping: bool = conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM background_job WHERE session_id = ?1 AND status = 'running')",
        [session],
        |row| row.get(0),
    )?;
    if reaping {
        return Err(KernelError::Rejected {
            code: "run_active",
            message: "wait for the member's jobs to stop before applying its patch",
        });
    }
    Ok(())
}

pub(super) fn check_member_idle(conn: &Connection, session: i64) -> Result<(), KernelError> {
    let busy: bool = conn.query_row(
        &format!(
            "SELECT EXISTS (SELECT 1 FROM run WHERE session_id = ?1 AND {})",
            crate::kernel::LIVE
        ),
        [session],
        |row| row.get(0),
    )?;
    if busy {
        return Err(KernelError::Rejected {
            code: "run_active",
            message: "stop the member before changing its workspace",
        });
    }
    Ok(())
}

pub(super) fn diff_stats(diff: &GitDiffView) -> TeamDiffStats {
    TeamDiffStats {
        files: diff.files.len() as u64,
        added: diff.files.iter().map(|file| file.added).sum(),
        removed: diff.files.iter().map(|file| file.removed).sum(),
    }
}

pub(super) fn patch_hash(patch: &[u8]) -> String {
    format!("{:x}", Sha256::digest(patch))
}

pub(in crate::kernel) fn applied_patch(
    conn: &Connection,
    session: i64,
) -> Result<(Option<String>, Vec<String>), KernelError> {
    let stored: Option<(Option<String>, Option<String>)> = conn
        .query_row(
            "SELECT applied_sha256, applied_paths FROM team_member_profile WHERE session_id = ?1",
            [session],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    let (hash, paths) = stored.unwrap_or_default();
    let paths = paths
        .map(|raw| serde_json::from_str(&raw).map_err(|err| KernelError::Invalid(err.to_string())))
        .transpose()?
        .unwrap_or_default();
    Ok((hash, paths))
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
pub(super) use vf_harness_proto::limits::MAX_WORKSPACE_TEXT_BYTES as TEXT_LIMIT;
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
            out.insert(
                path,
                Entry {
                    mode: "120000",
                    len,
                    content: Content::Link(bytes),
                },
            );
        } else if kind.is_file() {
            let meta = child.metadata()?;
            let mode = if executable(&meta) {
                "100755"
            } else {
                "100644"
            };
            let content = Content::File(child.path());
            out.insert(
                path,
                Entry {
                    mode,
                    len: meta.len(),
                    content,
                },
            );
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
