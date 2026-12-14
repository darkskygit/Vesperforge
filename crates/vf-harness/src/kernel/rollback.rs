//! Plans reversible file writes from a single branch path and records their settlement.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{File, OpenOptions};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use rusqlite::{Connection, OptionalExtension, Transaction, params};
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

pub(super) struct FileRange {
    before: SavedImage,
    after: SavedImage,
    calls: Vec<i64>,
    edited_between: bool,
}

/// Prepared safe rollback payload for `navigate_tree(restore_files: true)`, keeping all disk
/// capture and settlement outside the SQLite write lock.
pub(super) struct PreparedNavigateRollback {
    pub workspace: PathBuf,
    pub range: FileRollbackRange,
    files: Vec<(String, FileRollbackChange)>,
    writes: Vec<WritePlan>,
    targets: Vec<FileIdentity>,
}

impl PreparedNavigateRollback {
    pub(super) fn is_empty(&self) -> bool {
        self.writes.is_empty()
    }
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

/// Largest before or after file text embedded directly in a tool receipt.
pub(super) const RECEIPT_TEXT_LIMIT: usize = 64 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ReceiptText {
    Text(String),
    TooLarge,
    Binary,
    Unavailable,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct WriteReceipt {
    pub created: Option<bool>,
    pub before: ReceiptText,
    pub before_bytes: Option<u64>,
    pub before_lines: Option<u64>,
}

impl WriteReceipt {
    pub(super) fn unavailable() -> Self {
        Self {
            created: None,
            before: ReceiptText::Unavailable,
            before_bytes: None,
            before_lines: None,
        }
    }
}

pub(super) struct WriteCapture {
    relative: String,
    root: PathBuf,
    before: Image<FileImage>,
    before_existing_file: Option<u64>,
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

fn overlapping_workspace(root: &Path, other: &str) -> bool {
    layout::normalized_workspace(Path::new(other))
        .is_ok_and(|other| root.starts_with(&other) || other.starts_with(root))
}

pub(super) fn workspace_has_intent(conn: &Connection, root: &Path) -> Result<bool, KernelError> {
    rollback_intent_conflicts(conn, root, &[])
}

/// Whether a rollback intent covers the workspace of a retried call, or the file that call last
/// locked for writing. The file check reaches a hard link in another workspace.
pub(super) fn retry_has_intent(
    conn: &Connection,
    root: &Path,
    call: i64,
) -> Result<bool, KernelError> {
    let target: Option<String> = conn
        .query_row(
            "SELECT write_target FROM exec WHERE call_node_id = ?1",
            [call],
            |row| row.get(0),
        )
        .optional()?
        .flatten();
    let targets = match target {
        Some(target) => write_identities(Path::new(&target), true)?,
        None => Vec::new(),
    };
    rollback_intent_conflicts(conn, root, &targets)
}

fn rollback_intent_conflicts(
    conn: &Connection,
    root: &Path,
    targets: &[FileIdentity],
) -> Result<bool, KernelError> {
    let mut stmt = conn.prepare_cached(
        "SELECT workspace_root, file_path FROM file_rollback_file WHERE state = 'intent'",
    )?;
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        let other: String = row.get(0)?;
        if overlapping_workspace(root, &other) {
            return Ok(true);
        }
        let relative: String = row.get(1)?;
        if !targets.is_empty()
            && FileIdentity::read(&Path::new(&other).join(relative))
                .is_ok_and(|identity| targets.iter().any(|target| target.overlaps(&identity)))
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Active runs whose workspace overlaps `root`, or that are writing one of `targets`, by run ID.
fn workspace_runs(
    conn: &Connection,
    root: &Path,
    targets: &[FileIdentity],
) -> Result<Vec<FileRollbackBlocker>, KernelError> {
    let mut stmt = conn.prepare_cached(
        "SELECT DISTINCT r.id, r.epoch, s.uid, r.branch_id, s.workspace_root, e.write_target, e.write_inode
         FROM run r JOIN session s ON s.id = r.session_id
         LEFT JOIN exec e ON e.run_id = r.id AND e.class = 'fs_write' AND e.state = 'intent'
         WHERE r.status IN ('running', 'parked') OR (r.status = 'fenced' AND e.call_node_id IS NOT NULL)
         ORDER BY r.id",
    )?;
    let mut rows = stmt.query([])?;
    let mut blockers: Vec<FileRollbackBlocker> = Vec::new();
    while let Some(row) = rows.next()? {
        let run_id: i64 = row.get(0)?;
        if blockers.last().is_some_and(|last| last.run_id == run_id) {
            continue;
        }
        let other: String = row.get(4)?;
        let writing: Option<String> = row.get(5)?;
        let blocks = overlapping_workspace(root, &other)
            || match writing {
                Some(path) => {
                    let active = FileIdentity::keyed(path.into(), row.get(6)?);
                    targets.iter().any(|target| target.overlaps(&active))
                        || (!targets.is_empty()
                            && FileIdentity::read(&active.path).is_ok_and(|live| {
                                targets.iter().any(|target| target.overlaps(&live))
                            }))
                }
                None => false,
            };
        if blocks {
            blockers.push(FileRollbackBlocker {
                addr: SessionAddr {
                    session: row.get(2)?,
                    branch: row.get(3)?,
                },
                run_id,
                epoch: row.get::<_, i64>(1)?.max(0) as u64,
            });
        }
    }
    Ok(blockers)
}

fn rollback_targets<'a>(
    root: &Path,
    paths: impl IntoIterator<Item = &'a String>,
) -> Vec<FileIdentity> {
    paths
        .into_iter()
        .filter_map(|path| FileIdentity::read(&root.join(path)).ok())
        .collect()
}

pub(super) fn file_rows(
    conn: &Connection,
    path: &[Node],
) -> Result<Vec<FileRollbackFileRow>, KernelError> {
    let mut out = Vec::new();
    for node in path
        .iter()
        .filter(|node| node.kind == NodeKind::FileRollback)
    {
        if let Some(archived) = node.meta.as_ref().and_then(|m| m.get("archived_rollback")) {
            // Imported history is visible to snapshots and model projection only.
            let rows: Vec<FileRollbackFileRow> = serde_json::from_value(archived.clone())
                .map_err(|err| KernelError::Invalid(err.to_string()))?;
            out.extend(rows);
        } else {
            out.extend(stored_file_rows(conn, node.id)?);
        }
    }
    Ok(out)
}

/// Only the local ledger can supply live records for archive export.
pub(super) fn stored_file_rows(
    conn: &Connection,
    node_id: i64,
) -> Result<Vec<FileRollbackFileRow>, KernelError> {
    let mut stmt = conn.prepare_cached(
        "SELECT file_path, state, outcome, saved_blob_hash, error, preserved_json FROM file_rollback_file
         WHERE node_id = ?1 ORDER BY file_path",
    )?;
    let mut out = Vec::new();
    let mut rows = stmt.query([node_id])?;
    while let Some(row) = rows.next()? {
        let state = match row.get::<_, String>(1)?.as_str() {
            "intent" => FileRollbackFileState::Intent,
            "done" => FileRollbackFileState::Done,
            "unknown" => FileRollbackFileState::Unknown,
            _ => return Err(KernelError::Invalid("invalid stored rollback state".into())),
        };
        let outcome: Option<String> = row.get(2)?;
        out.push(FileRollbackFileRow {
            node_id,
            path: row.get(0)?,
            state,
            outcome: outcome.as_deref().map(parse_outcome).transpose()?,
            saved_blob_hash: row.get(3)?,
            error: row.get(4)?,
            preserved: decode(&row.get::<_, String>(5)?)?,
        });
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
    let before_existing_file = if matches!(before, Image::Unavailable) {
        std::fs::symlink_metadata(root.join(&relative))
            .ok()
            .filter(|meta| meta.is_file())
            .map(|meta| meta.len())
    } else {
        None
    };
    Some(WriteCapture {
        relative,
        root,
        before,
        before_existing_file,
    })
}

/// Inspect a write target outside the workspace without following links or blocking on special files.
pub(super) fn probe_write_before(target: &Path) -> WriteReceipt {
    let meta = match std::fs::symlink_metadata(target) {
        Ok(meta) => meta,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            return WriteReceipt {
                created: Some(true),
                before: ReceiptText::Text(String::new()),
                before_bytes: None,
                before_lines: None,
            };
        }
        Err(_) => return WriteReceipt::unavailable(),
    };
    if !meta.is_file() {
        return WriteReceipt::unavailable();
    }
    if meta.len() > RECEIPT_TEXT_LIMIT as u64 {
        return WriteReceipt {
            created: Some(false),
            before: ReceiptText::TooLarge,
            before_bytes: Some(meta.len()),
            before_lines: None,
        };
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC);
    }
    let Ok(file) = options.open(target) else {
        return WriteReceipt::unavailable();
    };
    let Ok(fd_meta) = file.metadata() else {
        return WriteReceipt::unavailable();
    };
    if !fd_meta.is_file() {
        return WriteReceipt::unavailable();
    }
    let mut bytes = Vec::new();
    if file
        .take((RECEIPT_TEXT_LIMIT + 1) as u64)
        .read_to_end(&mut bytes)
        .is_err()
    {
        return WriteReceipt {
            created: Some(false),
            before: ReceiptText::Unavailable,
            before_bytes: Some(fd_meta.len()),
            before_lines: None,
        };
    }
    if bytes.len() > RECEIPT_TEXT_LIMIT {
        return WriteReceipt {
            created: Some(false),
            before: ReceiptText::TooLarge,
            before_bytes: Some(fd_meta.len()),
            before_lines: None,
        };
    }
    receipt_from_bytes(&bytes)
}

fn receipt_from_bytes(bytes: &[u8]) -> WriteReceipt {
    let len = bytes.len() as u64;
    match std::str::from_utf8(bytes)
        .ok()
        .filter(|text| !text.contains('\0'))
    {
        None => WriteReceipt {
            created: Some(false),
            before: ReceiptText::Binary,
            before_bytes: Some(len),
            before_lines: None,
        },
        Some(text) => {
            let lines = Some(text.lines().count() as u64);
            let before = if bytes.len() <= RECEIPT_TEXT_LIMIT {
                ReceiptText::Text(text.to_owned())
            } else {
                ReceiptText::TooLarge
            };
            WriteReceipt {
                created: Some(false),
                before,
                before_bytes: Some(len),
                before_lines: lines,
            }
        }
    }
}

fn receipt_from_capture(before: &Image<FileImage>, existing_file_len: Option<u64>) -> WriteReceipt {
    match before {
        Image::Missing => WriteReceipt {
            created: Some(true),
            before: ReceiptText::Text(String::new()),
            before_bytes: None,
            before_lines: None,
        },
        Image::Present(image) => receipt_from_bytes(&image.bytes),
        Image::Unavailable => match existing_file_len {
            Some(len) => WriteReceipt {
                created: Some(false),
                before: if len > RECEIPT_TEXT_LIMIT as u64 {
                    ReceiptText::TooLarge
                } else {
                    ReceiptText::Unavailable
                },
                before_bytes: Some(len),
                before_lines: None,
            },
            None => WriteReceipt::unavailable(),
        },
    }
}

struct FileIdentity {
    path: PathBuf,
    /// Lock and overlap key of `path` from `name_key`, so every spelling that names one entry
    /// shares it even before the entry exists.
    key: Vec<u8>,
    inode: Option<String>,
}

/// Whether the volume that holds `path` tells names apart by case. A volume that cannot answer
/// counts as case-insensitive, which only adds shared locks.
#[cfg(target_os = "macos")]
fn volume_is_case_sensitive(path: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    let Some(existing) = existing_ancestor(path) else {
        return false;
    };
    let Ok(raw) = std::ffi::CString::new(existing.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: `raw` is a NUL-terminated path that outlives the call.
    unsafe { libc::pathconf(raw.as_ptr(), libc::_PC_CASE_SENSITIVE) == 1 }
}

#[cfg(not(target_os = "macos"))]
fn volume_is_case_sensitive(_: &Path) -> bool {
    true
}

#[cfg(target_os = "macos")]
fn existing_ancestor(path: &Path) -> Option<&Path> {
    path.ancestors()
        .find(|ancestor| std::fs::symlink_metadata(ancestor).is_ok())
}

/// Bytes that two spellings of `path` share exactly when the volume resolves them to one entry.
///
/// macOS volumes match names under Unicode canonical equivalence, so the key takes the
/// decomposed form there, and a case-insensitive volume also folds case. Elsewhere only a
/// case-insensitive volume changes the bytes.
fn name_key(path: &Path, case_sensitive: bool) -> Vec<u8> {
    let raw = path.as_os_str().as_encoded_bytes();
    let Some(text) = path.to_str() else {
        return if case_sensitive {
            raw.to_vec()
        } else {
            raw.to_ascii_lowercase()
        };
    };
    #[cfg(target_os = "macos")]
    if let Some(key) = core_foundation::decomposed(text, !case_sensitive) {
        return key;
    }
    if case_sensitive {
        raw.to_vec()
    } else {
        text.to_lowercase().into_bytes()
    }
}

/// Unicode decomposition and case folding through CoreFoundation, the library that applies
/// the same rules as the macOS volumes.
#[cfg(target_os = "macos")]
mod core_foundation {
    use std::ffi::c_void;
    use std::ptr;

    type Index = isize;
    type StringRef = *mut c_void;

    const ENCODING_UTF8: u32 = 0x0800_0100;
    const NORMALIZATION_FORM_D: Index = 0;
    const COMPARE_CASE_INSENSITIVE: usize = 1;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Range {
        location: Index,
        length: Index,
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFStringCreateWithBytes(
            alloc: *const c_void,
            bytes: *const u8,
            len: Index,
            encoding: u32,
            external: u8,
        ) -> StringRef;
        fn CFStringCreateMutableCopy(
            alloc: *const c_void,
            max: Index,
            text: StringRef,
        ) -> StringRef;
        fn CFStringNormalize(text: StringRef, form: Index);
        fn CFStringFold(text: StringRef, options: usize, locale: *const c_void);
        fn CFStringGetLength(text: StringRef) -> Index;
        fn CFStringGetBytes(
            text: StringRef,
            range: Range,
            encoding: u32,
            loss: u8,
            external: u8,
            buffer: *mut u8,
            max: Index,
            used: *mut Index,
        ) -> Index;
        fn CFRelease(object: *const c_void);
    }

    /// Releases a created CoreFoundation object when dropped.
    struct Owned(StringRef);

    impl Drop for Owned {
        fn drop(&mut self) {
            // SAFETY: `Owned` holds the only reference that this module created.
            unsafe { CFRelease(self.0) }
        }
    }

    fn owned(text: StringRef) -> Option<Owned> {
        (!text.is_null()).then_some(Owned(text))
    }

    /// Canonical decomposed UTF-8 of `text`, case folded when `fold` is set. `None` when
    /// CoreFoundation cannot convert the text.
    pub(super) fn decomposed(text: &str, fold: bool) -> Option<Vec<u8>> {
        if text.is_empty() {
            return Some(Vec::new());
        }
        let len = Index::try_from(text.len()).ok()?;
        // SAFETY: every pointer passed below is either null where CoreFoundation allows it or
        // points at memory that outlives the call, and each created object is released once.
        unsafe {
            let source = owned(CFStringCreateWithBytes(
                ptr::null(),
                text.as_ptr(),
                len,
                ENCODING_UTF8,
                0,
            ))?;
            let name = owned(CFStringCreateMutableCopy(ptr::null(), 0, source.0))?;
            CFStringNormalize(name.0, NORMALIZATION_FORM_D);
            if fold {
                CFStringFold(name.0, COMPARE_CASE_INSENSITIVE, ptr::null());
                // Folding can yield precomposed characters.
                CFStringNormalize(name.0, NORMALIZATION_FORM_D);
            }
            let range = Range {
                location: 0,
                length: CFStringGetLength(name.0),
            };
            let mut size: Index = 0;
            let read = |buffer: *mut u8, max: Index, used: &mut Index| {
                CFStringGetBytes(name.0, range, ENCODING_UTF8, 0, 0, buffer, max, used)
            };
            if read(ptr::null_mut(), 0, &mut size) != range.length {
                return None;
            }
            let mut bytes = vec![0; usize::try_from(size).ok()?];
            let mut used: Index = 0;
            if read(bytes.as_mut_ptr(), size, &mut used) != range.length || used != size {
                return None;
            }
            Some(bytes)
        }
    }
}

impl FileIdentity {
    fn read(target: &Path) -> io::Result<Self> {
        let parent = target
            .parent()
            .ok_or_else(|| io::Error::other("missing file parent"))?;
        let name = target
            .file_name()
            .ok_or_else(|| io::Error::other("missing file name"))?;
        let (_, canonical) =
            crate::sandbox::resolve_existing_or_lexical(parent).map_err(io::Error::other)?;
        let path = canonical.join(name);
        #[cfg(unix)]
        let inode = {
            use std::os::unix::fs::MetadataExt;
            match std::fs::symlink_metadata(&path) {
                Ok(meta) => Some(format!("inode:{}:{}", meta.dev(), meta.ino())),
                Err(err) if err.kind() == io::ErrorKind::NotFound => None,
                Err(err) => return Err(err),
            }
        };
        #[cfg(not(unix))]
        let inode = None;
        Ok(Self::keyed(path, inode))
    }

    /// Keys an absolute path whose existing directories are already canonical.
    fn keyed(path: PathBuf, inode: Option<String>) -> Self {
        let case_sensitive = volume_is_case_sensitive(&path);
        Self::with_keys(path, inode, case_sensitive)
    }

    fn with_keys(path: PathBuf, inode: Option<String>, case_sensitive: bool) -> Self {
        Self {
            key: name_key(&path, case_sensitive),
            path,
            inode,
        }
    }

    fn overlaps(&self, other: &Self) -> bool {
        self.key == other.key || self.inode.is_some() && self.inode == other.inode
    }
}

fn write_identities(target: &Path, follow_final_link: bool) -> io::Result<Vec<FileIdentity>> {
    let target = std::path::absolute(target)?;
    let entry = FileIdentity::read(&target)?;
    // Tool writes can follow an in-workspace link. Rollback operates on the entry itself.
    if follow_final_link {
        match entry.path.canonicalize() {
            Ok(path) if path != entry.path => return Ok(vec![FileIdentity::read(&path)?, entry]),
            Ok(_) => {}
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
    }
    Ok(vec![entry])
}

fn write_keys(identities: &[FileIdentity]) -> BTreeSet<Vec<u8>> {
    let mut keys = BTreeSet::new();
    for identity in identities {
        let mut path = b"path:".to_vec();
        path.extend_from_slice(&identity.key);
        keys.insert(path);
        if let Some(inode) = &identity.inode {
            keys.insert(inode.as_bytes().to_vec());
        }
    }
    keys
}

pub(super) struct FileWriteGuard {
    identities: Vec<FileIdentity>,
    // Field drop order closes the OS lock before waking a local waiter.
    _locks: Vec<(File, tokio::sync::OwnedMutexGuard<()>)>,
}

impl Drop for FileWriteGuard {
    fn drop(&mut self) {
        for (file, _) in &self._locks {
            let _ = file.unlock();
        }
    }
}

impl SessionKernel {
    pub(super) async fn lock_tool_write(
        &self,
        target: &Path,
    ) -> Result<FileWriteGuard, KernelError> {
        self.lock_file_write(target, true).await
    }

    /// Bind the locked target in the transaction that records the intent. A conflict
    /// blocks execution but the caller must commit the target for retry checks.
    pub(super) fn bind_tool_write(
        tx: &Transaction<'_>,
        workspace: &Path,
        call: i64,
        guard: &FileWriteGuard,
    ) -> Result<bool, KernelError> {
        let identity = &guard.identities[0];
        let root = layout::normalized_workspace(workspace)?;
        let updated = tx.execute(
            "UPDATE exec SET write_target = ?2, write_inode = ?3
             WHERE call_node_id = ?1 AND state = 'intent'",
            params![call, identity.path.to_string_lossy(), identity.inode],
        )?;
        if updated != 1 {
            return Err(KernelError::Stale("file write intent is gone".to_owned()));
        }
        rollback_intent_conflicts(tx, &root, &guard.identities)
    }

    async fn lock_file_write(
        &self,
        target: &Path,
        follow_final_link: bool,
    ) -> Result<FileWriteGuard, KernelError> {
        let mut identities = write_identities(target, follow_final_link)?;
        for _ in 0..4 {
            let keys = write_keys(&identities);
            let mut locks = Vec::with_capacity(keys.len());
            for key in &keys {
                let key = assetpack::Hash32::sha3_256(key).to_hex();
                let gate = {
                    let mut files = lock(&self.inner.file_writes);
                    files.retain(|_, gate| gate.strong_count() > 0);
                    match files.get(&key).and_then(std::sync::Weak::upgrade) {
                        Some(gate) => gate,
                        None => {
                            let gate = std::sync::Arc::new(tokio::sync::Mutex::new(()));
                            files.insert(key.clone(), std::sync::Arc::downgrade(&gate));
                            gate
                        }
                    }
                };
                let local = gate.lock_owned().await;
                let file = super::lock::wait_for_lock(
                    self.inner.file_locks_dir.join(format!("{key}.lock")),
                    false,
                )
                .await?;
                locks.push((file, local));
            }
            identities = write_identities(target, follow_final_link)?;
            if write_keys(&identities).is_subset(&keys) {
                return Ok(FileWriteGuard {
                    identities,
                    _locks: locks,
                });
            }
            // Drop the entire set before adding a key that could sort before a held lock.
        }
        Err(KernelError::Stale(
            "file identity changed while acquiring write locks".into(),
        ))
    }

    pub(super) fn finish_capture(
        &self,
        call: i64,
        capture: WriteCapture,
        actual_path: Option<&str>,
        succeeded: bool,
    ) -> Result<Option<WriteReceipt>, KernelError> {
        if actual_path != capture.root.join(&capture.relative).to_str() {
            return Ok(None);
        }
        let receipt = receipt_from_capture(&capture.before, capture.before_existing_file);
        let after = fs_write::capture(&capture.root, Path::new(&capture.relative));
        let before = self.save_image(capture.before)?;
        let after = self.save_image(after)?;
        if !succeeded && same(&before, &after) {
            return Ok(Some(receipt));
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
        })?;
        Ok(Some(receipt))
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

fn tool_summary(tool: &str, args: Option<&Value>) -> String {
    let field = if tool == "bash" { "command" } else { "path" };
    let summary = args
        .and_then(|args| args.get(field))
        .and_then(Value::as_str)
        .unwrap_or(tool);
    summary.chars().take(160).collect()
}

pub(super) fn tracked_range(
    conn: &Connection,
    root: &Path,
    nodes: &[Node],
) -> Result<(BTreeMap<String, FileRange>, Vec<FileRollbackUntrackedCall>), KernelError> {
    let mut files: BTreeMap<String, FileRange> = BTreeMap::new();
    let mut untracked = Vec::new();
    // Spellings that name one entry, such as `Foo.txt` and `foo.txt` on a case-insensitive
    // volume, form one range under the first spelling, so the range keeps the oldest before image.
    let case_sensitive = volume_is_case_sensitive(root);
    let mut spellings: HashMap<Vec<u8>, String> = HashMap::new();
    let mut name = |path: String| -> String {
        spellings
            .entry(name_key(Path::new(&path), case_sensitive))
            .or_insert(path)
            .clone()
    };
    let mut exec = conn.prepare_cached(
        "SELECT class, state, file_path, final_args_json FROM exec WHERE call_node_id = ?1",
    )?;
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
                let path = name(row.get(0)?);
                let Some(range) = files.get_mut(&path) else {
                    continue;
                };
                let replaced: Option<String> = row.get(1)?;
                let mode: Option<u32> = row.get(3)?;
                let previously_expected = match &range.after {
                    Image::Present(image) => {
                        replaced.as_deref() == Some(image.hash.as_str())
                            && (mode.is_none() || image.mode.is_none() || mode == image.mode)
                    }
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
        let mut executions = exec.query([node.id])?;
        let Some(execution) = executions.next()? else {
            continue;
        };
        let class: String = execution.get(0)?;
        let state: String = execution.get(1)?;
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
                add_change(&mut files, name(path), node.id, before, after);
                tracked = true;
            }
            if !tracked
                && state == "done"
                && let Some(relative) = execution
                    .get::<_, Option<String>>(2)?
                    .as_deref()
                    .and_then(|path| relative_to(root, Path::new(path)))
            {
                add_change(
                    &mut files,
                    name(relative),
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
            // Only older rows without frozen arguments use the model's original request.
            let frozen = execution
                .get::<_, Option<String>>(3)?
                .as_deref()
                .map(decode::<Value>)
                .transpose()?;
            let args = frozen.as_ref().or_else(|| node.meta.as_ref()?.get("args"));
            untracked.push(FileRollbackUntrackedCall {
                call_node_id: node.id,
                tool: tool.to_owned(),
                summary: tool_summary(tool, args),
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
        let (
            root,
            head,
            range,
            originals,
            untracked,
            blockers,
            running_jobs,
            other_session_running_jobs,
        ) = self.with_db(|conn| {
            let tx = conn.transaction()?;
            let session = tree::session(&tx, &addr.session)?;
            super::team::admit_write(&tx, session.id)?;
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
            let (mut originals, mut untracked) = tracked_range(&tx, &root, &path[start..])?;
            let blockers = workspace_runs(&tx, &root, &rollback_targets(&root, originals.keys()))?;
            let (running_jobs, other_session_running_jobs) =
                self.running_jobs_in_workspace(&tx, session.id, &root)?;
            if !blockers.is_empty() || running_jobs > 0 || other_session_running_jobs > 0 {
                originals.clear();
                untracked.clear();
            }
            Ok((
                root,
                branch.head,
                range,
                originals,
                untracked,
                blockers,
                running_jobs,
                other_session_running_jobs,
            ))
        })?;
        self.cache_plan(
            addr,
            root,
            head,
            range,
            originals,
            untracked,
            blockers,
            running_jobs,
            other_session_running_jobs,
        )
    }

    pub fn rollback_undo_preflight(
        &self,
        addr: &SessionAddr,
        query: FileRollbackUndoPreflight,
    ) -> Result<FileRollbackPlan, KernelError> {
        let (root, head, range, originals, blockers, running_jobs, other_session_running_jobs) =
            self.with_db(|conn| {
            let tx = conn.transaction()?;
            let session = tree::session(&tx, &addr.session)?;
            super::team::admit_write(&tx, session.id)?;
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
            let mut originals = BTreeMap::new();
            {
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
            let blockers = workspace_runs(&tx, &root, &rollback_targets(&root, originals.keys()))?;
            let (running_jobs, other_session_running_jobs) =
                self.running_jobs_in_workspace(&tx, session.id, &root)?;
            if !blockers.is_empty() || running_jobs > 0 || other_session_running_jobs > 0 {
                originals.clear();
            }
            Ok((
                root,
                branch.head,
                range,
                originals,
                blockers,
                running_jobs,
                other_session_running_jobs,
            ))
        })?;
        self.cache_plan(
            addr,
            root,
            head,
            range,
            originals,
            Vec::new(),
            blockers,
            running_jobs,
            other_session_running_jobs,
        )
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
        blockers: Vec<FileRollbackBlocker>,
        running_jobs: u32,
        other_session_running_jobs: u32,
    ) -> Result<FileRollbackPlan, KernelError> {
        let blocked = if !blockers.is_empty() {
            Some(FileRollbackBlocked::RunActive)
        } else if running_jobs > 0 || other_session_running_jobs > 0 {
            Some(FileRollbackBlocked::BackgroundJobRunning)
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
            blockers,
            running_jobs,
            other_session_running_jobs,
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
                let actual_hash = actual.as_ref().map(|image| image.describe().hash);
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
            super::team::admit_write(conn, session.id)?;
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
        let has_running_jobs = cached.plan.blocked
            == Some(FileRollbackBlocked::BackgroundJobRunning)
            || self.with_db(|conn| {
                let session = tree::session(conn, &addr.session)?;
                let (own, other) =
                    self.running_jobs_in_workspace(conn, session.id, &cached.workspace)?;
                Ok(own > 0 || other > 0)
            })?;
        if has_running_jobs {
            return Err(KernelError::Rejected {
                code: "background_job_running",
                message: "stop running background jobs before rolling back files",
            });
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
            let targets = rollback_targets(&cached.workspace, cached.originals.keys());
            if !workspace_runs(tx, &cached.workspace, &targets)?.is_empty() {
                return Err(run_active());
            }
            if rollback_intent_conflicts(tx, &cached.workspace, &targets)? {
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
                        initial_outcome, saved_blob_hash, updated_ms, restore_json, replaced_mode, lock_protocol)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
                    params![node_id, write.initial.path, self.inner.owner, cached.workspace.to_string_lossy(),
                        if pending { "intent" } else { "done" }, (!pending).then_some(outcome), outcome,
                        write.initial.saved_blob_hash, db::now_ms(), encode(&write.restore)?,
                        write.replaced.as_ref().and_then(|image| image.mode), db::WRITE_LOCK_PROTOCOL],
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
                if let Err(err) = kernel
                    .settle_rollback(&addr, node_id, &workspace, writes)
                    .await
                {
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
                .lock_file_write(&root.join(&write.initial.path), false)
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
                self.blob_bytes(&image.hash)
                    .map_err(|err| err.to_string())?,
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
                restore
                    .as_ref()
                    .map(|(bytes, mode)| (bytes.as_slice(), *mode)),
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

/// Computes read-only file restore counts and conflict status for `tree_preview` using the same
/// `before_json`/`after_json` decoding and `NodeKind::FileRollback` folding as `file_rollback`.
pub(super) fn preview_segment_files(
    conn: &Connection,
    root: &Path,
    abandoned: &[Node],
    target_after_lca: &[Node],
) -> Result<(u64, u64, bool), KernelError> {
    let (abandoned_files, _) = tracked_range(conn, root, abandoned)?;
    let (target_files, _) = tracked_range(conn, root, target_after_lca)?;
    let mut conflicted = 0u64;
    for (rel_path, range) in &abandoned_files {
        if matches!(range.before, Image::Unavailable) || target_files.contains_key(rel_path) {
            conflicted += 1;
            continue;
        }
        let on_disk = match fs_write::workspace_image(root, Path::new(rel_path)) {
            Ok(img) => img.as_ref().map(FileImage::describe),
            Err(_) => {
                conflicted += 1;
                continue;
            }
        };
        let matches_after = match (&range.after, &on_disk) {
            (Image::Present(expected), Some(actual)) => same_facts(expected, actual),
            (Image::Missing, None) => true,
            _ => false,
        };
        if !matches_after {
            conflicted += 1;
        }
    }
    Ok((
        abandoned_files.len() as u64,
        conflicted,
        !target_files.is_empty(),
    ))
}

impl SessionKernel {
    /// Prepares safe file rollback write plans outside the SQLite write lock for
    /// `navigate_tree(restore_files: true)`. Never treats `Image::Unavailable` as `Missing`.
    pub(super) fn prepare_navigate_rollback(
        &self,
        workspace: &Path,
        range: FileRollbackRange,
        originals: BTreeMap<String, FileRange>,
    ) -> Result<PreparedNavigateRollback, KernelError> {
        let targets = rollback_targets(workspace, originals.keys());
        let mut files = Vec::with_capacity(originals.len());
        let mut writes = Vec::with_capacity(originals.len());
        for (path, file_range) in originals {
            let file_change = change(&file_range.before, &file_range.after);
            files.push((path.clone(), file_change));
            let mut initial = FileRollbackOutcomeEntry {
                path: path.clone(),
                outcome: FileRollbackOutcome::Kept,
                saved_blob_hash: None,
                error: None,
                preserved: Vec::new(),
            };
            let mut replaced = None;
            let mut error = None;
            let choice;
            if matches!(file_range.before, Image::Unavailable) {
                choice = FileRollbackChoice::KeepCurrent;
                initial.error = Some("no saved copy".to_owned());
            } else {
                match fs_write::workspace_image(workspace, Path::new(&path)) {
                    Ok(on_disk) => {
                        let facts = on_disk.as_ref().map(FileImage::describe);
                        let already_restored = match (&file_range.before, &facts) {
                            (Image::Present(before), Some(cur)) => same_facts(before, cur),
                            (Image::Missing, None) => true,
                            _ => false,
                        };
                        if already_restored {
                            choice = FileRollbackChoice::KeepCurrent;
                        } else {
                            choice = FileRollbackChoice::RestoreBefore;
                            initial.outcome = FileRollbackOutcome::Pending;
                            if let Some(image) = on_disk {
                                initial.saved_blob_hash = Some(
                                    self.blobs()
                                        .put(&image.bytes, "application/octet-stream")?,
                                );
                                replaced = facts;
                            }
                        }
                    }
                    Err(err) => {
                        choice = FileRollbackChoice::RestoreBefore;
                        initial.outcome = FileRollbackOutcome::Pending;
                        error = Some(fs_write::error_code(&err));
                    }
                }
            }
            writes.push(WritePlan {
                initial,
                choice,
                restore: file_range.before,
                replaced,
                error,
            });
        }
        Ok(PreparedNavigateRollback {
            workspace: workspace.to_path_buf(),
            range,
            files,
            writes,
            targets,
        })
    }

    /// Validates workspace concurrency guards and records the `NodeKind::FileRollback` audit node
    /// and `file_rollback_file` intent rows inside the caller's write transaction.
    pub(super) fn commit_navigate_rollback_in_tx(
        &self,
        tx: &rusqlite::Transaction<'_>,
        session_id: i64,
        parent: Option<i64>,
        prepared: &PreparedNavigateRollback,
    ) -> Result<i64, KernelError> {
        let (own_jobs, other_jobs) =
            self.running_jobs_in_workspace(tx, session_id, &prepared.workspace)?;
        if own_jobs > 0 || other_jobs > 0 {
            return Err(rejected(
                "background_job_running",
                "stop running background jobs before rolling back files",
            ));
        }
        if !workspace_runs(tx, &prepared.workspace, &prepared.targets)?.is_empty() {
            return Err(run_active());
        }
        if rollback_intent_conflicts(tx, &prepared.workspace, &prepared.targets)? {
            return Err(rejected(
                "rollback_active",
                "a file rollback is active in this workspace",
            ));
        }
        let meta = FileRollbackMeta {
            range: prepared.range.clone(),
            plan_fp: String::new(),
            files: prepared
                .files
                .iter()
                .zip(&prepared.writes)
                .map(|((path, change), write)| FileRollbackRecordFile {
                    path: path.clone(),
                    change: *change,
                    choice: write.choice,
                    saved_blob_hash: write.initial.saved_blob_hash.clone(),
                })
                .collect(),
        };
        let body = format!(
            "File rollback through step {}.",
            meta.range.first_step.saturating_sub(1) + meta.range.steps
        );
        let node_id = tree::insert_node(
            tx,
            session_id,
            tree::NewNode {
                parent,
                gen_id: None,
                kind: NodeKind::FileRollback,
                call_node_id: None,
                call_id: None,
                body: &body,
                meta: Some(json!(meta)),
            },
        )?;
        for write in &prepared.writes {
            let pending = write.initial.outcome == FileRollbackOutcome::Pending;
            let outcome = outcome_name(write.initial.outcome);
            tx.execute(
                "INSERT INTO file_rollback_file (node_id, file_path, owner, workspace_root, state, outcome,
                    initial_outcome, saved_blob_hash, updated_ms, restore_json, replaced_mode, lock_protocol)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
                params![
                    node_id,
                    write.initial.path,
                    self.inner.owner,
                    prepared.workspace.to_string_lossy(),
                    if pending { "intent" } else { "done" },
                    (!pending).then_some(outcome),
                    outcome,
                    write.initial.saved_blob_hash,
                    db::now_ms(),
                    encode(&write.restore)?,
                    write.replaced.as_ref().and_then(|image| image.mode),
                    db::WRITE_LOCK_PROTOCOL
                ],
            )?;
        }
        Ok(node_id)
    }

    /// Settles disk writes for a committed navigation file rollback outside the SQLite write lock.
    pub(super) async fn settle_navigate_rollback(
        &self,
        addr: &SessionAddr,
        node_id: i64,
        prepared: PreparedNavigateRollback,
    ) -> Result<(), KernelError> {
        self.settle_rollback(addr, node_id, &prepared.workspace, prepared.writes)
            .await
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

pub(super) fn diff_lines(from: &str, to: &str) -> Vec<FileRollbackDiffLine> {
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

#[cfg(test)]
mod tests {
    use std::fs::OpenOptions;
    use std::future::{Future, poll_fn};
    use std::pin::pin;
    use std::sync::Arc;
    use std::task::Poll;

    use super::*;
    use crate::ext::{BoxFuture, Registry};
    use crate::kernel::KernelConfig;
    use crate::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};

    struct NoModel;

    impl Model for NoModel {
        fn family(&self) -> &str {
            "none"
        }

        fn complete<'a>(
            &'a self,
            _: ModelRequest,
            _: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            Box::pin(std::future::pending())
        }
    }

    fn start(data: &Path) -> SessionKernel {
        SessionKernel::start(KernelConfig {
            data_dir: data.to_owned(),
            model: Arc::new(NoModel),
            registry: Arc::new(Registry::new(Vec::new())),
            streams: None,
            log_poll: None,
        })
        .unwrap()
    }

    #[tokio::test]
    async fn untracked_summaries_use_the_arguments_frozen_for_approval() {
        let dir = tempfile::tempdir().unwrap();
        let ws = tempfile::tempdir().unwrap();
        let kernel = start(dir.path());
        let addr = kernel
            .open(ws.path().into(), Default::default())
            .await
            .unwrap();
        kernel.write(|tx| {
            tx.execute_batch(&r#"
                INSERT INTO node (id, session_id, parent_id, kind, call_id, meta_json, created_ms) VALUES
                    (10,1,NULL,'tool_call','a','{"tool":"bash","args":{"command":"echo proposed"}}',1),
                    (11,1,10,'tool_call','b','{"tool":"write","args":{"path":"proposed.txt"}}',2),
                    (12,1,11,'tool_call','c','{"tool":"plugin","args":{"path":"removed.txt"}}',3),
                    (13,1,12,'tool_call','d','{"tool":"bash","args":{"command":"echo legacy"}}',4);
                UPDATE branch SET head_node_id = 13;
                INSERT INTO run (id, session_id, branch_id, owner, epoch, status, updated_ms, lock_protocol)
                    VALUES (1,1,'main','fixture',1,'done',5,@protocol);
                INSERT INTO exec (call_node_id,run_id,class,state,approval_fp,final_args_json,lock_protocol) VALUES
                    (10,1,'shell','done','a','{"command":"echo approved"}',@protocol),
                    (11,1,'fs_write','unknown','b','{"path":"approved.txt"}',@protocol),
                    (12,1,'plugin','failed','c','{}',@protocol),
                    (13,1,'shell','done',NULL,NULL,@protocol);
            "#.replace("@protocol", &db::WRITE_LOCK_PROTOCOL.to_string()))?;
            Ok(())
        }).unwrap();
        let plan = kernel
            .rollback_preflight(
                &addr,
                FileRollbackPreflight {
                    anchor: None,
                    tip: 13,
                },
            )
            .unwrap();
        let summaries: Vec<_> = plan
            .untracked
            .iter()
            .map(|call| call.summary.as_str())
            .collect();
        assert_eq!(
            summaries,
            ["echo approved", "approved.txt", "plugin", "echo legacy"]
        );
    }

    #[test]
    fn spellings_of_one_entry_share_write_keys() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let keyed = |relative: &str, case_sensitive: bool| {
            FileIdentity::with_keys(root.join(relative), None, case_sensitive)
        };
        for (left, right) in [("Foo.txt", "foo.txt"), ("Sub/Foo.txt", "sub/FOO.txt")] {
            let (a, b) = (keyed(left, false), keyed(right, false));
            assert!(a.overlaps(&b), "{left} and {right} name one entry");
            assert_eq!(write_keys(&[a]), write_keys(&[b]));
            let (a, b) = (keyed(left, true), keyed(right, true));
            assert!(!a.overlaps(&b), "{left} and {right} stay apart");
            assert!(write_keys(&[a]).is_disjoint(&write_keys(&[b])));
        }
        // A pending inode key never splits a created entry from a pending one.
        let created =
            FileIdentity::with_keys(root.join("Foo.txt"), Some("inode:1:2".into()), false);
        assert!(created.overlaps(&keyed("foo.txt", false)));
        assert!(write_keys(&[keyed("foo.txt", false)]).is_subset(&write_keys(&[created])));

        // Composed and decomposed spellings name one entry on macOS, at any depth and whether or
        // not their directories exist yet.
        let pairs = [
            ("\u{e9}.txt", "e\u{301}.txt"),
            ("\u{e9}/\u{e9}.txt", "e\u{301}/e\u{301}.txt"),
        ];
        for created in [false, true] {
            if created {
                std::fs::create_dir(root.join("\u{e9}")).unwrap();
            }
            for (composed, decomposed) in pairs {
                for case_sensitive in [false, true] {
                    let (a, b) = (
                        keyed(composed, case_sensitive),
                        keyed(decomposed, case_sensitive),
                    );
                    assert_eq!(
                        a.overlaps(&b),
                        cfg!(target_os = "macos"),
                        "{composed:?} {created}"
                    );
                    assert_eq!(
                        write_keys(&[a]) == write_keys(&[b]),
                        cfg!(target_os = "macos"),
                        "{composed:?} {created}",
                    );
                }
            }
        }
        let (upper, lower) = (keyed("\u{c9}/X.txt", false), keyed("e\u{301}/x.txt", false));
        assert_eq!(upper.overlaps(&lower), cfg!(target_os = "macos"));
        assert!(!keyed("\u{c9}.txt", true).overlaps(&keyed("\u{e9}.txt", true)));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn write_lock_rechecks_an_inode_created_while_waiting() {
        let data = tempfile::tempdir().unwrap();
        let target = data.path().join("new");
        let kernel = start(data.path());
        let other = start(data.path());
        let first = kernel.lock_file_write(&target, false).await.unwrap();
        let mut acquire = pin!(other.lock_file_write(&target, false));
        poll_fn(|cx| {
            assert!(acquire.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        std::fs::write(&target, b"new file").unwrap();
        drop(first);

        let guard = tokio::time::timeout(Duration::from_secs(5), acquire)
            .await
            .unwrap()
            .unwrap();
        let alias = data.path().join("alias");
        std::fs::hard_link(&target, &alias).unwrap();
        let inode = FileIdentity::read(&alias).unwrap().inode.unwrap();
        let hash = assetpack::Hash32::sha3_256(inode.as_bytes()).to_hex();
        let file = OpenOptions::new()
            .write(true)
            .open(data.path().join("file-locks").join(format!("{hash}.lock")))
            .unwrap();
        assert!(matches!(
            file.try_lock(),
            Err(std::fs::TryLockError::WouldBlock)
        ));
        drop(guard);
        file.try_lock().unwrap();
    }

    #[test]
    fn write_lock_waiters_leave_the_tokio_blocking_pool_free() {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let data = tempfile::tempdir().unwrap();
        let target = data.path().join("file");
        std::fs::write(&target, b"before").unwrap();
        let owner = start(data.path());
        let others: Vec<_> = (0..3).map(|_| start(data.path())).collect();

        let result = runtime.block_on(async {
            tokio::time::timeout(Duration::from_secs(5), async {
                let guard = owner.lock_file_write(&target, false).await.unwrap();
                let mut tasks = Vec::new();
                for other in others {
                    let (ready, waiting) = tokio::sync::oneshot::channel();
                    let path = target.clone();
                    tasks.push(tokio::spawn(async move {
                        let mut acquire = pin!(other.lock_file_write(&path, false));
                        let mut ready = Some(ready);
                        let _guard = poll_fn(|cx| {
                            let state = acquire.as_mut().poll(cx);
                            if let Some(ready) = ready.take() {
                                assert!(matches!(state, Poll::Pending));
                                ready.send(()).unwrap();
                            }
                            state
                        })
                        .await
                        .unwrap();
                        tokio::fs::read(&path).await.unwrap()
                    }));
                    waiting.await.unwrap();
                }
                assert_eq!(tokio::fs::read(&target).await.unwrap(), b"before");
                tokio::fs::write(&target, b"after").await.unwrap();
                drop(guard);
                for task in tasks {
                    assert_eq!(task.await.unwrap(), b"after");
                }
                for entry in std::fs::read_dir(data.path().join("file-locks")).unwrap() {
                    let file = OpenOptions::new()
                        .write(true)
                        .open(entry.unwrap().path())
                        .unwrap();
                    file.try_lock().expect("every OS lock must release on drop");
                }
            })
            .await
        });
        runtime.shutdown_timeout(Duration::from_secs(1));
        result.expect("file writes and lock acquisition must finish with one blocking thread");
    }

    #[test]
    fn probe_write_before_skips_links_directories_and_fifos() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.txt");
        assert_eq!(
            probe_write_before(&missing),
            WriteReceipt {
                created: Some(true),
                before: ReceiptText::Text(String::new()),
                before_bytes: None,
                before_lines: None,
            }
        );

        let text = dir.path().join("note.txt");
        std::fs::write(&text, "a\nb\n").unwrap();
        assert_eq!(
            probe_write_before(&text),
            WriteReceipt {
                created: Some(false),
                before: ReceiptText::Text("a\nb\n".to_owned()),
                before_bytes: Some(4),
                before_lines: Some(2),
            }
        );

        let big = dir.path().join("big.txt");
        let big_bytes = vec![b'x'; RECEIPT_TEXT_LIMIT + 1];
        std::fs::write(&big, &big_bytes).unwrap();
        assert_eq!(
            probe_write_before(&big),
            WriteReceipt {
                created: Some(false),
                before: ReceiptText::TooLarge,
                before_bytes: Some((RECEIPT_TEXT_LIMIT + 1) as u64),
                before_lines: None,
            }
        );

        let bin = dir.path().join("bin.dat");
        std::fs::write(&bin, [0xff, 0x00, 0xfe]).unwrap();
        assert_eq!(
            probe_write_before(&bin),
            WriteReceipt {
                created: Some(false),
                before: ReceiptText::Binary,
                before_bytes: Some(3),
                before_lines: None,
            }
        );

        assert_eq!(probe_write_before(dir.path()), WriteReceipt::unavailable());

        #[cfg(unix)]
        {
            use std::ffi::CString;
            use std::os::unix::ffi::OsStrExt;
            use std::os::unix::fs::symlink;

            let link = dir.path().join("link.txt");
            symlink(&text, &link).unwrap();
            assert_eq!(probe_write_before(&link), WriteReceipt::unavailable());

            let fifo = dir.path().join("pipe.fifo");
            let raw = CString::new(fifo.as_os_str().as_bytes()).unwrap();
            // SAFETY: `raw` is a valid NUL-terminated path in the temporary directory.
            assert_eq!(unsafe { libc::mkfifo(raw.as_ptr(), 0o600) }, 0);
            assert_eq!(probe_write_before(&fifo), WriteReceipt::unavailable());
        }
    }
}
