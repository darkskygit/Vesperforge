//! Plans reversible file writes from a single branch path and records their settlement.

use std::collections::{BTreeMap, HashMap};
use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use rusqlite::{Connection, OptionalExtension, params};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use vf_harness_proto::events::ServerEvent;
use vf_harness_proto::rollback::*;
use vf_harness_proto::tree::{Node, NodeKind, OpId, SessionAddr};

use crate::builtin::fs_write::{self, FileImage, Image, Replacement, Target};

use super::{
    Ack, KernelError, SessionKernel, blob, branch_moved, db, duplicate_ack, layout, lock,
    op_fingerprint, tree,
};

const PLAN_TTL: Duration = Duration::from_secs(600);
const DIFF_BYTES: u64 = 2_000_000;
const DIFF_LINES: u64 = 20_000;

type SavedImage = Image<FileRollbackImage>;

struct FileRange {
    before: SavedImage,
    after: SavedImage,
    calls: Vec<i64>,
    edited_between: bool,
}

pub(super) struct CachedPlan {
    created: Instant,
    addr: SessionAddr,
    workspace: PathBuf,
    head: Option<i64>,
    plan: FileRollbackPlan,
    originals: BTreeMap<String, FileRange>,
    current: BTreeMap<String, SavedImage>,
}

pub(super) struct WriteCapture {
    relative: String,
    root: PathBuf,
    before: Image<FileImage>,
}

fn encode(value: &impl Serialize) -> Result<String, KernelError> {
    serde_json::to_string(value).map_err(|err| KernelError::Invalid(err.to_string()))
}

fn decode<T: DeserializeOwned>(raw: &str) -> Result<T, KernelError> {
    serde_json::from_str(raw).map_err(|err| KernelError::Invalid(err.to_string()))
}

fn rejected(code: &'static str, message: &'static str) -> KernelError {
    KernelError::Rejected { code, message }
}

fn plan_expired() -> KernelError {
    rejected("plan_expired", "the file rollback plan has expired")
}

fn plan_mismatch() -> KernelError {
    rejected(
        "plan_mismatch",
        "the request does not match the file rollback plan",
    )
}

fn run_active() -> KernelError {
    rejected("run_active", "a run is active in this workspace")
}

fn projection(image: &SavedImage) -> Option<&FileRollbackImage> {
    match image {
        Image::Present(image) => Some(image),
        Image::Missing | Image::Unavailable => None,
    }
}

fn same(left: &SavedImage, right: &SavedImage) -> bool {
    match (left, right) {
        (Image::Missing, Image::Missing) => true,
        (Image::Present(left), Image::Present(right)) => same_facts(left, right),
        _ => false,
    }
}

fn same_facts(left: &FileRollbackImage, right: &FileRollbackImage) -> bool {
    left.hash == right.hash
        && (left.mode.is_none() || right.mode.is_none() || left.mode == right.mode)
}

fn change(before: &SavedImage, after: &SavedImage) -> FileRollbackChange {
    match (before, after) {
        (Image::Missing, _) => FileRollbackChange::Added,
        (_, Image::Missing) => FileRollbackChange::Deleted,
        _ => FileRollbackChange::Modified,
    }
}

fn current(root: &Path, path: &str) -> SavedImage {
    match fs_write::capture(root, Path::new(path)) {
        Image::Present(image) => Image::Present(image.describe()),
        Image::Missing => Image::Missing,
        Image::Unavailable => Image::Unavailable,
    }
}

fn plan_file(path: &str, range: &FileRange, current: &SavedImage) -> FileRollbackPlanFile {
    use FileRollbackChoice::{KeepCurrent, RestoreBefore};
    use FileRollbackStatus::{AlreadyRestored, Clean, Conflict, NoSavedCopy};

    let change = change(&range.before, &range.after);
    let (status, conflict, default_choice) = if matches!(range.before, Image::Unavailable) {
        (NoSavedCopy, None, Some(KeepCurrent))
    } else if same(&range.before, current) {
        (AlreadyRestored, None, None)
    } else if !range.edited_between && same(&range.after, current) {
        (Clean, None, Some(RestoreBefore))
    } else {
        use FileRollbackConflict::*;
        let kind = match (change, current, range.edited_between) {
            (FileRollbackChange::Deleted, Image::Present(_), _) => Recreated,
            (FileRollbackChange::Modified | FileRollbackChange::Added, Image::Missing, _) => {
                Removed
            }
            (_, _, true) => EditedBetween,
            _ => EditedAfter,
        };
        (Conflict, Some(kind), Some(KeepCurrent))
    };
    let before = projection(&range.before).cloned();
    let after = projection(&range.after).cloned();
    let current = projection(current).cloned();
    let binary = [&before, &after, &current]
        .into_iter()
        .flatten()
        .any(|image| image.lines.is_none());
    FileRollbackPlanFile {
        path: path.to_owned(),
        change,
        status,
        conflict,
        default_choice,
        call_node_ids: range.calls.clone(),
        binary,
        before,
        after,
        current,
    }
}

fn workspace_matches(conn: &Connection, root: &Path, sql: &str) -> Result<bool, KernelError> {
    let mut stmt = conn.prepare_cached(sql)?;
    let roots = stmt.query_map([], |row| row.get::<_, String>(0))?;
    for path in roots {
        let path = path?;
        if layout::normalized_workspace(Path::new(&path)).is_ok_and(|path| path == root) {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(super) fn workspace_has_intent(conn: &Connection, root: &Path) -> Result<bool, KernelError> {
    Ok(conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM file_rollback_file WHERE state = 'intent' AND workspace_root = ?1)",
        [root.to_string_lossy()], |row| row.get(0),
    )?)
}

fn workspace_has_run(conn: &Connection, root: &Path) -> Result<bool, KernelError> {
    workspace_matches(conn, root,
        "SELECT DISTINCT s.workspace_root FROM run r JOIN session s ON s.id = r.session_id
         WHERE r.status IN ('running', 'parked')
         OR (r.status = 'fenced' AND EXISTS (
             SELECT 1 FROM exec e WHERE e.run_id = r.id AND e.class = 'fs_write' AND e.state = 'intent'
         ))")
}

pub(super) fn file_rows(
    conn: &Connection,
    path: &[Node],
) -> Result<Vec<FileRollbackFileRow>, KernelError> {
    let mut stmt = conn.prepare_cached(
        "SELECT file_path, state, outcome, saved_blob_hash, error, preserved_json FROM file_rollback_file
         WHERE node_id = ?1 ORDER BY file_path",
    )?;
    let mut out = Vec::new();
    for node in path
        .iter()
        .filter(|node| node.kind == NodeKind::FileRollback)
    {
        let mut rows = stmt.query([node.id])?;
        while let Some(row) = rows.next()? {
            let state = match row.get::<_, String>(1)?.as_str() {
                "intent" => FileRollbackFileState::Intent,
                "done" => FileRollbackFileState::Done,
                "unknown" => FileRollbackFileState::Unknown,
                _ => return Err(KernelError::Invalid("invalid stored rollback state".into())),
            };
            let outcome: Option<String> = row.get(2)?;
            out.push(FileRollbackFileRow {
                node_id: node.id,
                path: row.get(0)?,
                state,
                outcome: outcome.as_deref().map(parse_outcome).transpose()?,
                saved_blob_hash: row.get(3)?,
                error: row.get(4)?,
                preserved: decode(&row.get::<_, String>(5)?)?,
            });
        }
    }
    Ok(out)
}

pub(super) fn project_records(conn: &Connection, path: &mut [Node]) -> Result<(), KernelError> {
    let rows = file_rows(conn, path)?;
    for node in path
        .iter_mut()
        .filter(|node| node.kind == NodeKind::FileRollback)
    {
        if let Some(meta) = &node.meta {
            let meta: FileRollbackMeta = serde_json::from_value(meta.clone())
                .map_err(|err| KernelError::Invalid(err.to_string()))?;
            node.body = format!(
                "File rollback for steps {} through {}.",
                meta.range.first_step,
                meta.range.first_step.saturating_sub(1) + meta.range.steps,
            );
        }
        for row in rows.iter().filter(|row| row.node_id == node.id) {
            let outcome = row.outcome.map(outcome_name).unwrap_or(match row.state {
                FileRollbackFileState::Unknown => "unknown after a crash",
                _ => "pending",
            });
            node.body.push_str(&format!("\n{}: {outcome}", row.path));
        }
    }
    Ok(())
}

fn outcome_name(outcome: FileRollbackOutcome) -> &'static str {
    match outcome {
        FileRollbackOutcome::Restored => "restored",
        FileRollbackOutcome::Deleted => "deleted",
        FileRollbackOutcome::Recreated => "recreated",
        FileRollbackOutcome::Kept => "kept",
        FileRollbackOutcome::Stale => "stale",
        FileRollbackOutcome::Failed => "failed",
        FileRollbackOutcome::Pending => "pending",
    }
}

fn parse_outcome(raw: &str) -> Result<FileRollbackOutcome, KernelError> {
    use FileRollbackOutcome::*;
    match raw {
        "restored" => Ok(Restored),
        "deleted" => Ok(Deleted),
        "recreated" => Ok(Recreated),
        "kept" => Ok(Kept),
        "stale" => Ok(Stale),
        "failed" => Ok(Failed),
        "pending" => Ok(Pending),
        _ => Err(KernelError::Invalid(
            "invalid stored rollback outcome".into(),
        )),
    }
}

fn relative_to(root: &Path, target: &Path) -> Option<String> {
    let relative = target.strip_prefix(root).ok()?;
    let mut parts = relative.components();
    if !parts.all(|part| matches!(part, std::path::Component::Normal(_))) {
        return None;
    }
    let text = relative.to_str()?;
    (!text.is_empty() && !fs_write::denied(root, relative)).then(|| text.to_owned())
}

pub(super) fn begin_capture(workspace: &Path, target: &Path) -> Option<WriteCapture> {
    let root = layout::normalized_workspace(workspace).ok()?;
    let relative = relative_to(&root, target)?;
    let before = fs_write::capture(&root, Path::new(&relative));
    Some(WriteCapture {
        relative,
        root,
        before,
    })
}

pub(super) struct FileWriteGuard {
    locks: Option<(File, tokio::sync::OwnedMutexGuard<()>)>,
    runtime: tokio::runtime::Handle,
}

impl Drop for FileWriteGuard {
    fn drop(&mut self) {
        let locks = self.locks.take();
        self.runtime.spawn_blocking(move || drop(locks));
    }
}

#[cfg(unix)]
fn flock_write(file: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    loop {
        // SAFETY: The file descriptor remains open throughout the call.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) } == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

#[cfg(not(unix))]
fn flock_write(file: &File) -> io::Result<()> {
    file.lock()
}

impl SessionKernel {
    pub(super) async fn lock_file_write(
        &self,
        workspace: &Path,
        target: &Path,
    ) -> Result<FileWriteGuard, KernelError> {
        let workspace = layout::normalized_workspace(workspace)?;
        let relative: PathBuf = target
            .strip_prefix(&workspace)
            .unwrap_or(target)
            .components()
            .collect();
        let mut key = workspace.as_os_str().as_encoded_bytes().to_vec();
        key.push(0);
        key.extend_from_slice(relative.as_os_str().as_encoded_bytes());
        let key = assetpack::Hash32::sha3_256(&key).to_hex();
        let dir = self.inner.file_locks_dir.clone();
        let path = dir.join(format!("{key}.lock"));
        let gate = {
            let mut files = lock(&self.inner.file_writes);
            files.retain(|_, gate| gate.strong_count() > 0);
            match files.get(&key).and_then(std::sync::Weak::upgrade) {
                Some(gate) => gate,
                None => {
                    let gate = std::sync::Arc::new(tokio::sync::Mutex::new(()));
                    files.insert(key, std::sync::Arc::downgrade(&gate));
                    gate
                }
            }
        };
        let local = gate.lock_owned().await;
        let runtime = tokio::runtime::Handle::current();
        let locks = tokio::task::spawn_blocking(move || -> io::Result<_> {
            std::fs::create_dir_all(dir)?;
            // A lock file stays at the same inode across holders.
            let file = OpenOptions::new()
                .create(true)
                .truncate(false)
                .write(true)
                .open(path)?;
            flock_write(&file)?;
            Ok((file, local))
        })
        .await
        .map_err(io::Error::other)??;
        Ok(FileWriteGuard {
            locks: Some(locks),
            runtime,
        })
    }

    pub(super) fn finish_capture(
        &self,
        call: i64,
        capture: WriteCapture,
        actual_path: Option<&str>,
        succeeded: bool,
    ) -> Result<(), KernelError> {
        if actual_path != capture.root.join(&capture.relative).to_str() {
            return Ok(());
        }
        let after = fs_write::capture(&capture.root, Path::new(&capture.relative));
        let before = self.save_image(capture.before)?;
        let after = self.save_image(after)?;
        if !succeeded && same(&before, &after) {
            return Ok(());
        }
        self.write(|tx| {
            tx.execute(
                "INSERT INTO fs_write_file (call_node_id, file_path, before_blob_hash, after_blob_hash, before_json, after_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT (call_node_id, file_path) DO UPDATE SET
                     after_blob_hash = excluded.after_blob_hash, after_json = excluded.after_json",
                params![call, capture.relative, projection(&before).map(|image| &image.hash),
                    projection(&after).map(|image| &image.hash), encode(&before)?, encode(&after)?],
            )?;
            Ok(())
        })
    }

    fn save_image(&self, image: Image<FileImage>) -> Result<SavedImage, KernelError> {
        match image {
            Image::Present(image) => {
                let facts = image.describe();
                self.blobs().put(&image.bytes, "application/octet-stream")?;
                Ok(Image::Present(facts))
            }
            Image::Missing => Ok(Image::Missing),
            Image::Unavailable => Ok(Image::Unavailable),
        }
    }
}

fn branch_tip(
    conn: &Connection,
    addr: &SessionAddr,
    session: i64,
    head: Option<i64>,
    tip: i64,
) -> Result<(), KernelError> {
    tree::node(conn, &addr.session, tip)?;
    if tree::path(conn, &addr.session, head)?
        .iter()
        .any(|node| node.id == tip)
    {
        return Ok(());
    }
    let old: bool = conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM change_log WHERE session_id = ?1
         AND json_extract(payload_json, '$.addr.branch') = ?2
         AND json_extract(payload_json, '$.ev.type') = 'branch_moved'
         AND json_extract(payload_json, '$.ev.head_node_id') = ?3)",
        params![session, addr.branch, tip],
        |row| row.get(0),
    )?;
    if old { Ok(()) } else { Err(plan_mismatch()) }
}

fn tool_summary(node: &Node, tool: &str) -> String {
    let args = node.meta.as_ref().and_then(|meta| meta.get("args"));
    let field = if tool == "bash" { "command" } else { "path" };
    let summary = args
        .and_then(|args| args.get(field))
        .and_then(Value::as_str)
        .unwrap_or(tool);
    summary.chars().take(160).collect()
}

fn tracked_range(
    conn: &Connection,
    root: &Path,
    nodes: &[Node],
) -> Result<(BTreeMap<String, FileRange>, Vec<FileRollbackUntrackedCall>), KernelError> {
    let mut files: BTreeMap<String, FileRange> = BTreeMap::new();
    let mut untracked = Vec::new();
    let mut exec =
        conn.prepare_cached("SELECT class, state, file_path FROM exec WHERE call_node_id = ?1")?;
    let mut changes = conn.prepare_cached(
        "SELECT file_path, before_json, after_json FROM fs_write_file WHERE call_node_id = ?1 ORDER BY file_path",
    )?;
    let mut settled = conn.prepare_cached(
        "SELECT file_path, saved_blob_hash, restore_json, replaced_mode FROM file_rollback_file
         WHERE node_id = ?1 AND state = 'done' AND outcome IN ('restored', 'deleted', 'recreated')",
    )?;
    for node in nodes {
        if node.kind == NodeKind::FileRollback {
            let mut rows = settled.query([node.id])?;
            while let Some(row) = rows.next()? {
                let path: String = row.get(0)?;
                let Some(range) = files.get_mut(&path) else {
                    continue;
                };
                let replaced: Option<String> = row.get(1)?;
                let mode: Option<u32> = row.get(3)?;
                let previously_expected = match &range.after {
                    Image::Present(image) => replaced.as_deref() == Some(image.hash.as_str())
                        && (mode.is_none() || image.mode.is_none() || mode == image.mode),
                    Image::Missing => replaced.is_none(),
                    Image::Unavailable => false,
                };
                range.edited_between |= !previously_expected;
                range.after = decode(&row.get::<_, String>(2)?)?;
            }
            continue;
        }
        if node.kind != NodeKind::ToolCall {
            continue;
        }
        let tool = node
            .meta
            .as_ref()
            .and_then(|meta| meta.get("tool"))
            .and_then(Value::as_str)
            .unwrap_or("tool");
        let Some((class, state, path)) = exec
            .query_row([node.id], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, Option<String>>(2)?,
                ))
            })
            .optional()?
        else {
            continue;
        };
        let mut tracked = false;
        if class == "fs_write" {
            let mut rows = changes.query([node.id])?;
            while let Some(row) = rows.next()? {
                let path: String = row.get(0)?;
                if relative_to(root, &root.join(&path)).as_deref() != Some(path.as_str()) {
                    continue;
                }
                let before = decode(&row.get::<_, String>(1)?)?;
                let after = decode(&row.get::<_, String>(2)?)?;
                add_change(&mut files, path, node.id, before, after);
                tracked = true;
            }
            if !tracked
                && state == "done"
                && let Some(relative) = path
                    .as_deref()
                    .and_then(|path| relative_to(root, Path::new(path)))
            {
                add_change(
                    &mut files,
                    relative,
                    node.id,
                    Image::Unavailable,
                    Image::Unavailable,
                );
                tracked = true;
            }
        }
        let report_untracked = match class.as_str() {
            "fs_write" => matches!(state.as_str(), "done" | "unknown"),
            "shell" | "plugin" | "mcp" => matches!(state.as_str(), "done" | "unknown" | "failed"),
            _ => false,
        };
        if !tracked && report_untracked {
            untracked.push(FileRollbackUntrackedCall {
                call_node_id: node.id,
                tool: tool.to_owned(),
                summary: tool_summary(node, tool),
            });
        }
    }
    Ok((files, untracked))
}

fn add_change(
    files: &mut BTreeMap<String, FileRange>,
    path: String,
    call: i64,
    before: SavedImage,
    after: SavedImage,
) {
    use std::collections::btree_map::Entry;
    match files.entry(path) {
        Entry::Occupied(mut entry) => {
            let range = entry.get_mut();
            range.edited_between |= !same(&range.after, &before);
            range.after = after;
            range.calls.push(call);
        }
        Entry::Vacant(entry) => {
            entry.insert(FileRange {
                before,
                after,
                calls: vec![call],
                edited_between: false,
            });
        }
    }
}

impl SessionKernel {
    pub fn rollback_preflight(
        &self,
        addr: &SessionAddr,
        query: FileRollbackPreflight,
    ) -> Result<FileRollbackPlan, KernelError> {
        let (root, head, range, originals, untracked, busy) = self.with_db(|conn| {
            let tx = conn.transaction()?;
            let session = tree::session(&tx, &addr.session)?;
            let branch = tree::branch(&tx, session.id, addr)?;
            let root = layout::normalized_workspace(Path::new(&session.workspace_root))?;
            branch_tip(&tx, addr, session.id, branch.head, query.tip)?;
            let path = tree::path(&tx, &addr.session, Some(query.tip))?;
            let start = match query.anchor {
                Some(anchor) => {
                    path.iter()
                        .position(|node| node.id == anchor)
                        .ok_or_else(plan_mismatch)?
                        + 1
                }
                None => 0,
            };
            let range = FileRollbackRange {
                anchor_node_id: query.anchor,
                tip_node_id: query.tip,
                steps: (path.len() - start) as u64,
                first_step: start as u64 + 1,
            };
            let busy = workspace_has_run(&tx, &root)?;
            let (originals, untracked) = if busy {
                Default::default()
            } else {
                tracked_range(&tx, &root, &path[start..])?
            };
            Ok((root, branch.head, range, originals, untracked, busy))
        })?;
        self.cache_plan(addr, root, head, range, originals, untracked, busy)
    }

    pub fn rollback_undo_preflight(
        &self,
        addr: &SessionAddr,
        query: FileRollbackUndoPreflight,
    ) -> Result<FileRollbackPlan, KernelError> {
        let (root, head, range, originals, busy) = self.with_db(|conn| {
            let tx = conn.transaction()?;
            let session = tree::session(&tx, &addr.session)?;
            let branch = tree::branch(&tx, session.id, addr)?;
            let root = layout::normalized_workspace(Path::new(&session.workspace_root))?;
            let path = tree::path(&tx, &addr.session, branch.head)?;
            let index = path.iter().position(|node| node.id == query.record && node.kind == NodeKind::FileRollback)
                .ok_or_else(|| KernelError::NotFound("rollback record is not on this path".to_owned()))?;
            let range = FileRollbackRange {
                anchor_node_id: path[index].parent_id,
                tip_node_id: query.record,
                steps: 1,
                first_step: index as u64 + 1,
            };
            let busy = workspace_has_run(&tx, &root)?;
            let mut originals = BTreeMap::new();
            if !busy {
                let mut stmt = tx.prepare_cached(
                    "SELECT file_path, saved_blob_hash, restore_json, replaced_mode FROM file_rollback_file
                     WHERE node_id = ?1 AND state = 'done' AND outcome IN ('restored', 'deleted', 'recreated')",
                )?;
                let mut rows = stmt.query([query.record])?;
                while let Some(row) = rows.next()? {
                    let path: String = row.get(0)?;
                    if relative_to(&root, &root.join(&path)).as_deref() != Some(path.as_str()) {
                        continue;
                    }
                    let saved: Option<String> = row.get(1)?;
                    let mode: Option<u32> = row.get(3)?;
                    let before = match saved {
                        Some(hash) => blob::get(&tx, &hash)?.map_or(Image::Unavailable, |(bytes, _)| {
                            let mut image = fs_write::describe(&bytes);
                            image.mode = mode;
                            Image::Present(image)
                        }),
                        None => Image::Missing,
                    };
                    let after = decode(&row.get::<_, String>(2)?)?;
                    originals.insert(path, FileRange { before, after, calls: Vec::new(), edited_between: false });
                }
            }
            Ok((root, branch.head, range, originals, busy))
        })?;
        self.cache_plan(addr, root, head, range, originals, Vec::new(), busy)
    }

    #[allow(clippy::too_many_arguments)]
    fn cache_plan(
        &self,
        addr: &SessionAddr,
        workspace: PathBuf,
        head: Option<i64>,
        range: FileRollbackRange,
        originals: BTreeMap<String, FileRange>,
        untracked: Vec<FileRollbackUntrackedCall>,
        busy: bool,
    ) -> Result<FileRollbackPlan, KernelError> {
        let blocked = if busy {
            Some(FileRollbackBlocked::RunActive)
        } else if originals.is_empty() {
            Some(FileRollbackBlocked::NoTrackedFiles)
        } else {
            None
        };
        let current: BTreeMap<_, _> = originals
            .keys()
            .map(|path| (path.clone(), current(&workspace, path)))
            .collect();
        let files: Vec<_> = originals
            .iter()
            .map(|(path, range)| plan_file(path, range, &current[path]))
            .collect();
        let hashes: Vec<_> = files
            .iter()
            .map(|file| {
                json!([
                    file.path,
                    file.before.as_ref().map(|image| (&image.hash, image.mode)),
                    file.after.as_ref().map(|image| (&image.hash, image.mode)),
                    file.current.as_ref().map(|image| (&image.hash, image.mode)),
                ])
            })
            .collect();
        let plan_fp = op_fingerprint(
            "file_rollback_plan",
            json!({
                "addr": addr, "range": range, "head": head, "hashes": hashes,
            }),
        );
        let plan_id = format!("rbp_{}", uuid::Uuid::new_v4().simple());
        let plan = FileRollbackPlan {
            plan_id,
            plan_fp,
            range,
            files,
            untracked,
            blocked,
        };
        if blocked != Some(FileRollbackBlocked::NoTrackedFiles) {
            let mut plans = lock(&self.inner.rollback_plans);
            plans.retain(|_, cached| cached.created.elapsed() < PLAN_TTL);
            plans.insert(
                plan.plan_id.clone(),
                CachedPlan {
                    created: Instant::now(),
                    addr: addr.clone(),
                    workspace,
                    head,
                    plan: plan.clone(),
                    originals,
                    current,
                },
            );
        }
        Ok(plan)
    }

    pub fn rollback_diff(
        &self,
        addr: &SessionAddr,
        query: FileRollbackDiffRequest,
    ) -> Result<FileRollbackDiff, KernelError> {
        let (file, workspace, unavailable) = {
            let plans = lock(&self.inner.rollback_plans);
            let cached = plans
                .get(&query.plan)
                .filter(|cached| cached.created.elapsed() < PLAN_TTL)
                .ok_or_else(plan_expired)?;
            if cached.addr != *addr {
                return Err(plan_mismatch());
            }
            let file = cached
                .plan
                .files
                .iter()
                .find(|file| file.path == query.path)
                .ok_or_else(plan_mismatch)?;
            let originals = &cached.originals[&query.path];
            let unavailable = |side| match side {
                FileRollbackVersion::Before => matches!(&originals.before, Image::Unavailable),
                FileRollbackVersion::After => matches!(&originals.after, Image::Unavailable),
                FileRollbackVersion::Current => {
                    matches!(&cached.current[&query.path], Image::Unavailable)
                }
            };
            (
                file.clone(),
                cached.workspace.clone(),
                unavailable(query.from) || unavailable(query.to),
            )
        };
        let too_large = FileRollbackDiff::TooLarge { too_large: true };
        if unavailable {
            return Ok(too_large);
        }
        let version = |version| match version {
            FileRollbackVersion::Before => &file.before,
            FileRollbackVersion::After => &file.after,
            FileRollbackVersion::Current => &file.current,
        };
        for image in [version(query.from), version(query.to)]
            .into_iter()
            .flatten()
        {
            if image.bytes > DIFF_BYTES || image.lines.is_none_or(|lines| lines > DIFF_LINES) {
                return Ok(too_large);
            }
        }
        let read = |selected| -> Result<Vec<u8>, KernelError> {
            if selected == FileRollbackVersion::Current {
                let actual = fs_write::workspace_image(&workspace, Path::new(&file.path))?;
                let actual_hash = actual
                    .as_ref()
                    .map(|image| image.describe().hash);
                if actual_hash.as_ref() != file.current.as_ref().map(|image| &image.hash) {
                    return Err(plan_mismatch());
                }
                return Ok(actual.map_or_else(Vec::new, |image| image.bytes));
            }
            match version(selected) {
                Some(image) => self.blob_bytes(&image.hash),
                None => Ok(Vec::new()),
            }
        };
        let from = read(query.from)?;
        let to = read(query.to)?;
        let (Ok(from), Ok(to)) = (std::str::from_utf8(&from), std::str::from_utf8(&to)) else {
            return Ok(too_large);
        };
        Ok(FileRollbackDiff::Lines {
            lines: diff_lines(from, to),
        })
    }

    fn blob_bytes(&self, hash: &str) -> Result<Vec<u8>, KernelError> {
        self.blobs()
            .get(hash)?
            .map(|(bytes, _)| bytes)
            .ok_or_else(|| KernelError::Blob(format!("rollback image {hash} is missing")))
    }
}

struct WritePlan {
    initial: FileRollbackOutcomeEntry,
    choice: FileRollbackChoice,
    restore: SavedImage,
    replaced: Option<FileRollbackImage>,
    error: Option<String>,
}

impl SessionKernel {
    pub(super) fn file_rollback(
        &self,
        addr: &SessionAddr,
        op: &OpId,
        plan_id: &str,
        plan_fp: &str,
        choices: &[FileRollbackSelection],
    ) -> Result<Ack, KernelError> {
        let request = op_fingerprint(
            "file_rollback",
            json!({
                "addr": addr, "plan_id": plan_id, "plan_fp": plan_fp, "choices": choices,
            }),
        );
        // Serialize lookup and consumption with the receipt claim. A concurrent retry can see
        // the first receipt even while its writer is settling the files.
        let mut plans = lock(&self.inner.rollback_plans);
        let existing = self.with_db(|conn| {
            let session = tree::session(conn, &addr.session)?;
            tree::find_op(conn, session.id, &op.0, &request)?
                .map(|env| initial_ack(conn, &env))
                .transpose()
        })?;
        if let Some(ack) = existing {
            return Ok(ack);
        }
        let cached = plans
            .get(plan_id)
            .filter(|cached| cached.created.elapsed() < PLAN_TTL)
            .ok_or_else(plan_expired)?;
        if cached.addr != *addr || cached.plan.plan_fp != plan_fp {
            return Err(plan_mismatch());
        }
        let cached = plans.remove(plan_id).ok_or_else(plan_expired)?;
        if cached.plan.blocked == Some(FileRollbackBlocked::RunActive) {
            return Err(run_active());
        }
        let selected: HashMap<_, _> = choices
            .iter()
            .map(|item| (item.path.as_str(), item.choice))
            .collect();
        if selected.len() != choices.len()
            || selected
                .keys()
                .any(|path| !cached.originals.contains_key(*path))
        {
            return Err(plan_mismatch());
        }
        let mut writes = Vec::new();
        for file in &cached.plan.files {
            let restore = cached.originals[&file.path].before.clone();
            let choice = selected
                .get(file.path.as_str())
                .copied()
                .unwrap_or(FileRollbackChoice::KeepCurrent);
            let mut initial = FileRollbackOutcomeEntry {
                path: file.path.clone(),
                outcome: FileRollbackOutcome::Kept,
                saved_blob_hash: None,
                error: None,
                preserved: Vec::new(),
            };
            let mut replaced = None;
            let mut error = None;
            if choice == FileRollbackChoice::RestoreBefore {
                if matches!(
                    file.status,
                    FileRollbackStatus::AlreadyRestored | FileRollbackStatus::NoSavedCopy
                ) {
                    return Err(plan_mismatch());
                }
                initial.outcome = FileRollbackOutcome::Pending;
                match fs_write::workspace_image(&cached.workspace, Path::new(&file.path)) {
                    Ok(on_disk) => {
                        let facts = on_disk.as_ref().map(FileImage::describe);
                        let matches = match (&cached.current[&file.path], &facts) {
                            (Image::Present(expected), Some(image)) => same_facts(expected, image),
                            (Image::Missing, None) => true,
                            _ => false,
                        };
                        if !matches {
                            initial.outcome = FileRollbackOutcome::Stale;
                        } else if let Some(image) = on_disk {
                            initial.saved_blob_hash =
                                Some(self.blobs().put(&image.bytes, "application/octet-stream")?);
                            replaced = facts;
                        }
                    }
                    Err(err) => error = Some(fs_write::error_code(&err)),
                }
            }
            writes.push(WritePlan {
                initial,
                choice,
                restore,
                replaced,
                error,
            });
        }
        let (ack, envs) = self.write(|tx| {
            let session = tree::session(tx, &addr.session)?;
            if let Some(env) = tree::claim_op(tx, session.id, &op.0, &request)? {
                return Ok((initial_ack(tx, &env)?, Vec::new()));
            }
            let branch = tree::branch(tx, session.id, addr)?;
            if branch.head != cached.head || layout::normalized_workspace(Path::new(&session.workspace_root))? != cached.workspace {
                return Err(plan_mismatch());
            }
            if workspace_has_run(tx, &cached.workspace)? {
                return Err(run_active());
            }
            if workspace_has_intent(tx, &cached.workspace)? {
                return Err(rejected("rollback_active", "a file rollback is active in this workspace"));
            }
            let meta = FileRollbackMeta {
                range: cached.plan.range.clone(),
                plan_fp: plan_fp.to_owned(),
                files: cached.plan.files.iter().zip(&writes).map(|(file, write)| FileRollbackRecordFile {
                    path: file.path.clone(), change: file.change, choice: write.choice,
                    saved_blob_hash: write.initial.saved_blob_hash.clone(),
                }).collect(),
            };
            let body = format!("File rollback through step {}.", meta.range.first_step.saturating_sub(1) + meta.range.steps);
            let node_id = tree::insert_node(tx, session.id, tree::NewNode {
                parent: branch.head, gen_id: None, kind: NodeKind::FileRollback, call_node_id: None, call_id: None,
                body: &body, meta: Some(json!(meta)),
            })?;
            if !tree::cas_head(tx, session.id, &addr.branch, branch.head, node_id)? {
                return Err(plan_mismatch());
            }
            for write in &writes {
                let pending = write.initial.outcome == FileRollbackOutcome::Pending;
                let outcome = outcome_name(write.initial.outcome);
                tx.execute(
                    "INSERT INTO file_rollback_file (node_id, file_path, owner, workspace_root, state, outcome,
                        initial_outcome, saved_blob_hash, updated_ms, restore_json, replaced_mode)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                    params![node_id, write.initial.path, self.inner.owner, cached.workspace.to_string_lossy(),
                        if pending { "intent" } else { "done" }, (!pending).then_some(outcome), outcome,
                        write.initial.saved_blob_hash, db::now_ms(), encode(&write.restore)?,
                        write.replaced.as_ref().and_then(|image| image.mode)],
                )?;
            }
            let event = tree::node_event(addr, tree::node(tx, &addr.session, node_id)?);
            let committed = tree::log(tx, session.id, Some(&op.0), addr, None, event)?;
            let moved = tree::log(tx, session.id, None, addr, None, branch_moved(addr, Some(node_id), branch.rev + 1))?;
            let result = FileRollbackResult { record_node_id: node_id, outcomes: writes.iter().map(|write| write.initial.clone()).collect() };
            let ack = Ack { seq: committed.seq, node: Some(node_id), branch: Some(addr.branch.clone()), result: Some(json!(result)), ..Ack::default() };
            Ok((ack, vec![committed, moved]))
        })?;
        drop(plans);
        self.emit(envs);
        if !ack.duplicate
            && let Some(node_id) = ack.node
        {
            let kernel = self.clone();
            let addr = addr.clone();
            let workspace = cached.workspace;
            tokio::spawn(async move {
                if let Err(err) = kernel.settle_rollback(&addr, node_id, &workspace, writes).await {
                    eprintln!("vf-harness: file rollback {node_id} settlement failed: {err}");
                }
            });
        }
        Ok(ack)
    }

    async fn settle_rollback(
        &self,
        addr: &SessionAddr,
        node_id: i64,
        root: &Path,
        writes: Vec<WritePlan>,
    ) -> Result<(), KernelError> {
        let mut outcomes = Vec::new();
        for write in writes {
            if write.initial.outcome != FileRollbackOutcome::Pending {
                outcomes.push(write.initial);
                continue;
            }
            let gate = self
                .lock_file_write(root, &root.join(&write.initial.path))
                .await;
            let kernel = self.clone();
            let root = root.to_owned();
            let entry = tokio::task::spawn_blocking(move || -> Result<_, KernelError> {
                let mut entry = write.initial.clone();
                let result = match &gate {
                    Ok(_guard) => kernel.write_rollback_file(node_id, &root, &write, &mut entry),
                    Err(err) => Err(err.to_string()),
                };
                if let Err(error) = result {
                    entry.outcome = FileRollbackOutcome::Failed;
                    entry.error = Some(error);
                }
                kernel.write(|tx| {
                    tx.execute(
                        "UPDATE file_rollback_file SET state = 'done', outcome = ?3, error = ?4, updated_ms = ?5
                         WHERE node_id = ?1 AND file_path = ?2 AND state = 'intent' AND owner = ?6",
                        params![node_id, entry.path, outcome_name(entry.outcome), entry.error, db::now_ms(), kernel.inner.owner],
                    )?;
                    Ok(())
                })?;
                Ok(entry)
            })
            .await
            .map_err(io::Error::other)??;
            outcomes.push(entry);
        }
        let events = self.write(|tx| {
            let session = tree::session(tx, &addr.session)?;
            let ev = ServerEvent::FileRollbackSettled {
                session_uid: addr.session.clone(),
                branch_id: addr.branch.clone(),
                node_id,
                outcomes,
            };
            Ok(vec![tree::log(tx, session.id, None, addr, None, ev)?])
        })?;
        self.emit(events);
        Ok(())
    }

    fn write_rollback_file(
        &self,
        node_id: i64,
        root: &Path,
        write: &WritePlan,
        entry: &mut FileRollbackOutcomeEntry,
    ) -> Result<(), String> {
        use FileRollbackOutcome::*;
        if let Some(error) = &write.error {
            return Err(error.clone());
        }
        let restore = match &write.restore {
            Image::Present(image) => Some((
                self.blob_bytes(&image.hash).map_err(|err| err.to_string())?,
                image.mode,
            )),
            Image::Missing => None,
            Image::Unavailable => return Err("no saved copy".to_owned()),
        };
        let path = Path::new(&write.initial.path);
        let expected = write.replaced.as_ref();
        let create_parents = restore.is_some() && expected.is_none();
        let target = match Target::open_for_write(root, path, create_parents) {
            Ok(target) => target,
            Err(err) if err.kind() == io::ErrorKind::NotFound && !create_parents => {
                entry.outcome = Stale;
                return Ok(());
            }
            Err(err) => return Err(fs_write::error_code(&err)),
        };
        let replacement = target
            .replace(
                restore.as_ref().map(|(bytes, mode)| (bytes.as_slice(), *mode)),
                expected,
                |image| {
                    let facts = self
                        .preserve_rollback_image(node_id, &entry.path, image)
                        .map_err(io::Error::other)?;
                    entry.preserved.push(facts);
                    Ok(())
                },
            )
            .map_err(|err| fs_write::error_code(&err))?;
        entry.outcome = match replacement {
            Replacement::Stale => Stale,
            Replacement::Conflict(error) => {
                entry.error = Some(error);
                Stale
            }
            Replacement::Applied => match (expected.is_some(), restore.is_some()) {
                (_, false) => Deleted,
                (true, true) => Restored,
                (false, true) => Recreated,
            },
        };
        Ok(())
    }

    fn preserve_rollback_image(
        &self,
        node_id: i64,
        path: &str,
        image: FileImage,
    ) -> Result<FileRollbackImage, KernelError> {
        let facts = image.describe();
        self.blobs().put(&image.bytes, "application/octet-stream")?;
        self.write(|tx| {
            let updated = tx.execute(
                "UPDATE file_rollback_file SET preserved_json = json_insert(preserved_json, '$[#]', json(?3))
                 WHERE node_id = ?1 AND file_path = ?2 AND state = 'intent' AND owner = ?4",
                params![node_id, path, encode(&facts)?, self.inner.owner],
            )?;
            if updated != 1 {
                return Err(KernelError::Stale("file rollback intent is gone".to_owned()));
            }
            Ok(())
        })?;
        Ok(facts)
    }

}

fn initial_ack(
    conn: &Connection,
    env: &vf_harness_proto::events::Envelope,
) -> Result<Ack, KernelError> {
    let ServerEvent::NodeCommitted { node, .. } = &env.ev else {
        return Err(KernelError::Invalid(
            "invalid file rollback receipt".to_owned(),
        ));
    };
    let mut stmt = conn.prepare_cached(
        "SELECT file_path, initial_outcome, saved_blob_hash FROM file_rollback_file WHERE node_id = ?1 ORDER BY file_path",
    )?;
    let mut rows = stmt.query([node.id])?;
    let mut outcomes = Vec::new();
    while let Some(row) = rows.next()? {
        outcomes.push(FileRollbackOutcomeEntry {
            path: row.get(0)?,
            outcome: parse_outcome(&row.get::<_, String>(1)?)?,
            saved_blob_hash: row.get(2)?,
            error: None,
            preserved: Vec::new(),
        });
    }
    let result = FileRollbackResult {
        record_node_id: node.id,
        outcomes,
    };
    Ok(Ack {
        result: Some(json!(result)),
        ..duplicate_ack(env)
    })
}

fn diff_lines(from: &str, to: &str) -> Vec<FileRollbackDiffLine> {
    use FileRollbackDiffLine::*;
    let old: Vec<_> = from.split_inclusive('\n').collect();
    let new: Vec<_> = to.split_inclusive('\n').collect();
    let mut prefix = old.iter().zip(&new).take_while(|(a, b)| a == b).count();
    let suffix = old[prefix..]
        .iter()
        .rev()
        .zip(new[prefix..].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    let old_end = old.len() - suffix;
    let new_end = new.len() - suffix;
    let width = new_end - prefix + 1;
    let cells = (old_end - prefix + 1) * width;
    let mut lcs = if cells <= 2_000_000 {
        vec![0u16; cells]
    } else {
        Vec::new()
    };
    let context = |i: usize, j: usize| Context {
        old_ln: i as u64 + 1,
        new_ln: j as u64 + 1,
        text: old[i].strip_suffix('\n').unwrap_or(old[i]).to_owned(),
    };
    let mut lines: Vec<_> = (0..prefix).map(|i| context(i, i)).collect();
    let base = prefix;
    if !lcs.is_empty() {
        for i in (base..old_end).rev() {
            for j in (base..new_end).rev() {
                let index = (i - base) * width + (j - base);
                lcs[index] = if old[i] == new[j] {
                    lcs[index + width + 1] + 1
                } else {
                    lcs[index + width].max(lcs[index + 1])
                };
            }
        }
    }
    let mut j = base;
    while prefix < old_end || j < new_end {
        let i = prefix;
        if i < old_end && j < new_end && old[i] == new[j] {
            lines.push(context(i, j));
            prefix += 1;
            j += 1;
            continue;
        }
        let index = (i - base) * width + (j - base);
        if i < old_end && (j == new_end || lcs.is_empty() || lcs[index + width] >= lcs[index + 1]) {
            lines.push(Del {
                old_ln: i as u64 + 1,
                text: old[i].strip_suffix('\n').unwrap_or(old[i]).to_owned(),
            });
            prefix += 1;
        } else {
            lines.push(Add {
                new_ln: j as u64 + 1,
                text: new[j].strip_suffix('\n').unwrap_or(new[j]).to_owned(),
            });
            j += 1;
        }
    }
    lines.extend((0..suffix).map(|i| context(old_end + i, new_end + i)));
    lines
}
