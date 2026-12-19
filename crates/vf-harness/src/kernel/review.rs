//! Clean-context review of a branch's workspace changes (`/review`).
//!
//! A review reads the diff of the session's workspace, the rule files of the workspace root and
//! of each changed directory, and an optional focus note. It never reads the conversation, never
//! writes a node, a run or the change log, and shares no prompt cache key with the branch. The
//! model may call `read`, a read-only `bash` without network and `report_finding`. Each finding
//! commits to `branch_review_finding` at once and goes out as a volatile `ReviewUpdated` event.
//! Only the latest review of a branch is kept.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, watch};
use vf_harness_proto::events::{Envelope, ServerEvent};
use vf_harness_proto::review::{
    ReviewFinding, ReviewFindingStatus, ReviewRequest, ReviewSeverity, ReviewStarted, ReviewStatus,
    ReviewView,
};
use vf_harness_proto::tree::{ExecClass, SessionAddr};
use vf_harness_proto::workspace::{GitDiffView, GitFileDiff, GitFileStatus};

use super::model::{Message, ModelRequest, ModelSelection, ToolCallReq};
use super::{BusEvent, KernelError, SessionKernel, db, lock, tree, workspace_git};
use crate::builtin::guard::PermissionMode;
use crate::builtin::rules_skills;
use crate::ext::{GuardInput, Origin, Principal, Tool, ToolCtx, ToolDecision, ToolSpec};
use crate::sandbox::RunPolicy;

/// Reviews that run at once in one process.
pub const MAX_CONCURRENT_REVIEWS: usize = 2;
/// Model calls of one review.
pub const MAX_REVIEW_STEPS: usize = 6;
/// The tool a review model reports a finding with.
pub const REPORT_FINDING: &str = "report_finding";
/// Bytes of diff text one review prompt holds.
const DIFF_BUDGET: usize = 192 * 1024;
/// Least diff text each file keeps when many files share the budget.
const FILE_FLOOR: usize = 4 * 1024;
/// Findings one review keeps.
const MAX_FINDINGS: usize = 64;
/// Bytes of one finding body.
const MAX_BODY: usize = 8 * 1024;
/// Reply that says the change has no defect.
const NO_FINDINGS: &str = "NO_FINDINGS";
/// Longest a review shell command runs, so a command that never ends frees its review slot.
const MAX_REVIEW_BASH_MS: u64 = 15_000;
/// Error of a review whose steps ran out before it reported or concluded.
const STEP_LIMIT: &str = "review reached the step limit before concluding";
/// Note before the last step, which can only report.
const LAST_STEP: &str = "This is the last step and only `report_finding` is left. Report each \
finding you confirmed now, or reply NO_FINDINGS.";

/// The boundary of every review tool call: reads only, no network.
const REVIEW_RUN: RunPolicy = RunPolicy {
    access: vf_harness_proto::ext::SandboxMode::ReadOnly,
    network: false,
};

const REVIEW_PROMPT: &str = "You review a code change. You see only the diff below, the rules of \
the workspace and the workspace itself, not the conversation that made the change. Use `read` to \
read a file and `bash` to run a read-only command such as `git log` or `grep`. The shell has no \
network and cannot write. Report each defect with one `report_finding` call as soon as you find \
it. Use severity `issue` for a bug, a broken workspace rule or a missing test, and `suggestion` \
for an optional improvement. Give `path` relative to the workspace root and `line` in the new \
file when the finding is about one place. Keep each body short and concrete and never repeat a \
finding. When you are done, reply with a one line summary, or with NO_FINDINGS when the change \
has no defect.";

/// Volatile state of the reviews this process runs, by review id.
#[derive(Default)]
pub(super) struct Reviews {
    cancels: std::sync::Mutex<std::collections::HashMap<String, watch::Sender<bool>>>,
}

/// One review ready to run.
struct Job {
    addr: SessionAddr,
    session_id: i64,
    review_id: String,
    root: PathBuf,
    registry_rev: u64,
    selection: Option<ModelSelection>,
    messages: Vec<Message>,
    specs: Vec<ToolSpec>,
    tools: Vec<Arc<dyn Tool>>,
    snap: crate::ext::RegistrySnapshot,
    files: BTreeSet<String>,
    hashes: BTreeMap<String, String>,
}

/// How a review loop ended.
enum Ending {
    /// The model replied without a tool call.
    Concluded,
    /// The steps ran out. `reported` findings landed.
    StepLimit { reported: usize },
}

/// Why a review loop stopped before its end.
enum Stop {
    /// The review is no longer running, because a person cancelled it.
    Gone,
    Failed(KernelError),
}

impl From<KernelError> for Stop {
    fn from(err: KernelError) -> Self {
        Self::Failed(err)
    }
}

fn report_spec() -> ToolSpec {
    ToolSpec {
        name: REPORT_FINDING.to_owned(),
        description: "Report one finding of the review.".to_owned(),
        parameters: json!({
            "type": "object",
            "properties": {
                "severity": { "type": "string", "enum": ["issue", "suggestion"] },
                "path": { "type": "string", "description": "File path relative to the workspace root" },
                "line": { "type": "integer", "minimum": 1, "description": "First line in the new file" },
                "end_line": { "type": "integer", "minimum": 1, "description": "Last line in the new file" },
                "body": { "type": "string" }
            },
            "required": ["severity", "body"]
        }),
        class: ExecClass::Read,
    }
}

/// The rows of one finding a model reported, checked.
struct NewFinding {
    severity: ReviewSeverity,
    path: Option<String>,
    line: Option<u32>,
    end_line: Option<u32>,
    body: String,
}

/// Checks the arguments of a `report_finding` call. A path must stay inside the workspace and
/// name a changed file or a file that exists.
fn parse_finding(
    args: &Value,
    root: &Path,
    files: &BTreeSet<String>,
) -> Result<NewFinding, String> {
    let severity = args
        .get("severity")
        .and_then(Value::as_str)
        .and_then(ReviewSeverity::parse)
        .ok_or("severity must be \"issue\" or \"suggestion\"")?;
    let body = args
        .get("body")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|body| !body.is_empty())
        .ok_or("body must not be empty")?;
    if body.len() > MAX_BODY {
        return Err(format!("body is longer than {MAX_BODY} bytes"));
    }
    let path = match args.get("path") {
        None | Some(Value::Null) => None,
        Some(Value::String(raw)) if raw.trim().is_empty() => None,
        Some(Value::String(raw)) => {
            let outside = || format!("path {raw:?} is not a file of the workspace");
            let rel = normal_rel(raw.trim()).ok_or_else(outside)?;
            let inside = files.contains(&rel)
                || workspace_git::join_inside(root, &rel)
                    .is_some_and(|path| path.symlink_metadata().is_ok_and(|meta| !meta.is_dir()));
            if !inside {
                return Err(outside());
            }
            Some(rel)
        }
        Some(_) => return Err("path must be a string".to_owned()),
    };
    let number = |key: &str| -> Result<Option<u32>, String> {
        match args.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_u64()
                .and_then(|line| u32::try_from(line).ok())
                .filter(|line| *line >= 1)
                .map(Some)
                .ok_or_else(|| format!("{key} must be a positive line number")),
        }
    };
    let line = number("line")?;
    let end_line = number("end_line")?;
    if line.is_some() && path.is_none() {
        return Err("a line needs a path".to_owned());
    }
    if let Some(end) = end_line
        && line.is_none_or(|line| end < line)
    {
        return Err("end_line needs a line at or before it".to_owned());
    }
    Ok(NewFinding {
        severity,
        path,
        line,
        end_line,
        body: body.to_owned(),
    })
}

/// `raw` as a workspace path with `/` between its parts, the form diff paths take. A path that
/// leaves the workspace, starts at a root or names `.git` has none.
fn normal_rel(raw: &str) -> Option<String> {
    let mut parts = Vec::new();
    for part in Path::new(raw).components() {
        match part {
            Component::Normal(part) => parts.push(part.to_str()?),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    (parts.first().is_some_and(|first| *first != ".git")).then(|| parts.join("/"))
}

/// Gives a review shell command a timeout of at most `MAX_REVIEW_BASH_MS`.
fn bound_bash(args: &mut Value) {
    if let Some(args) = args.as_object_mut() {
        let asked = args.get("timeout_ms").and_then(Value::as_u64);
        let bounded = asked.map_or(MAX_REVIEW_BASH_MS, |ms| ms.clamp(1, MAX_REVIEW_BASH_MS));
        args.insert("timeout_ms".to_owned(), json!(bounded));
    }
}

/// Whether a final reply says the change has no defect.
fn says_nothing_found(text: &str) -> bool {
    let text = text.trim();
    text.is_empty() || text.to_ascii_uppercase().contains(NO_FINDINGS)
}

/// The diff of every changed file as unified text, each file within its share of the budget,
/// and whether any file lost lines. A file past the budget is named without lines.
fn diff_text(files: &[GitFileDiff]) -> (String, bool) {
    let share = (DIFF_BUDGET / files.len().max(1)).max(FILE_FLOOR);
    let mut left = DIFF_BUDGET;
    let mut out = String::new();
    let mut truncated = false;
    for file in files {
        let path = &file.path;
        out.push_str(&format!("diff --git a/{path} b/{path}\n"));
        match file.status {
            GitFileStatus::Added | GitFileStatus::Untracked => out.push_str("new file\n"),
            GitFileStatus::Deleted => out.push_str("deleted file\n"),
            GitFileStatus::TypeChanged => out.push_str("type changed\n"),
            GitFileStatus::Modified => {}
        }
        if file.binary {
            out.push_str("binary file\n");
            continue;
        }
        let hunks = workspace_git::unified_hunks(file);
        let keep = share.min(left);
        if hunks.len() > keep {
            let cut = hunks.floor_char_boundary(keep);
            out.push_str(&hunks[..cut]);
            out.push_str("\n[diff cut here: read the file for the rest]\n");
            left -= cut;
            truncated = true;
        } else {
            out.push_str(&hunks);
            left -= hunks.len();
            if file.truncated {
                out.push_str("[diff cut here: read the file for the rest]\n");
                truncated = true;
            }
        }
    }
    (out, truncated)
}

/// The rule files of the workspace root and of each changed file's directories.
fn rules(root: &Path, files: &[GitFileDiff]) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(rule) = rules_skills::rule_file(root, root) {
        out.push(rule.message());
    }
    out.extend(
        rules_skills::touched_rules(root, files.iter().map(|file| file.path.as_str()))
            .into_iter()
            .map(|(_, rule)| rule.message()),
    );
    out
}

/// The prompt of a review and whether its diff lost lines.
fn messages(root: &Path, view: &GitDiffView, focus: Option<&str>) -> (Vec<Message>, bool) {
    let mut system = REVIEW_PROMPT.to_owned();
    for rule in rules(root, &view.files) {
        system.push_str("\n\n");
        system.push_str(&rule);
    }
    let against = view
        .base
        .as_deref()
        .map_or_else(|| "its base".to_owned(), |base| format!("`{base}`"));
    let mut user = format!("Review the changes of the workspace against {against}.\n");
    if let Some(focus) = focus {
        user.push_str(&format!("\nFocus: {focus}\n"));
    }
    let (diff, truncated) = diff_text(&view.files);
    user.push_str(&format!("\n```diff\n{diff}```"));
    let messages = vec![
        Message::System { text: system },
        Message::User {
            text: user,
            steered: false,
            images: Vec::new(),
        },
    ];
    (messages, truncated || view.truncated)
}

fn read_review(conn: &Connection, review_id: &str) -> Result<Option<ReviewView>, KernelError> {
    let row = conn
        .query_row(
            "SELECT status, model, base, error, started_ms, ended_ms, file_hashes_json,
                 diff_truncated
             FROM branch_review WHERE review_id = ?1",
            [review_id],
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, Option<String>>(2)?,
                    row.get::<_, Option<String>>(3)?,
                    row.get::<_, i64>(4)?,
                    row.get::<_, Option<i64>>(5)?,
                    row.get::<_, String>(6)?,
                    row.get::<_, bool>(7)?,
                ))
            },
        )
        .optional()?;
    let Some((status, model, base, error, started_ms, ended_ms, hashes, diff_truncated)) = row
    else {
        return Ok(None);
    };
    let mut stmt = conn.prepare_cached(
        "SELECT id, severity, path, line, end_line, body, file_diff_hash, status
         FROM branch_review_finding WHERE review_id = ?1 ORDER BY seq",
    )?;
    let findings = stmt
        .query_map([review_id], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, Option<String>>(2)?,
                row.get::<_, Option<u32>>(3)?,
                row.get::<_, Option<u32>>(4)?,
                row.get::<_, String>(5)?,
                row.get::<_, Option<String>>(6)?,
                row.get::<_, String>(7)?,
            ))
        })?
        .map(|row| {
            let (id, severity, path, line, end_line, body, file_diff_hash, status) = row?;
            Ok(ReviewFinding {
                id,
                severity: ReviewSeverity::parse(&severity).ok_or_else(|| {
                    KernelError::Invalid(format!("unknown finding severity {severity}"))
                })?,
                path,
                line,
                end_line,
                body,
                file_diff_hash,
                status: ReviewFindingStatus::parse(&status).ok_or_else(|| {
                    KernelError::Invalid(format!("unknown finding status {status}"))
                })?,
            })
        })
        .collect::<Result<Vec<_>, KernelError>>()?;
    Ok(Some(ReviewView {
        review_id: review_id.to_owned(),
        status: ReviewStatus::parse(&status)
            .ok_or_else(|| KernelError::Invalid(format!("unknown review status {status}")))?,
        model,
        base,
        error,
        started_ms,
        ended_ms,
        findings,
        file_hashes: serde_json::from_str(&hashes)
            .map_err(|err| KernelError::Invalid(format!("review file hashes: {err}")))?,
        diff_truncated,
    }))
}

/// The latest review of one branch.
pub(super) fn branch_review(
    conn: &Connection,
    session_id: i64,
    branch: &str,
) -> Result<Option<ReviewView>, KernelError> {
    let id: Option<String> = conn
        .query_row(
            "SELECT review_id FROM branch_review WHERE session_id = ?1 AND branch_id = ?2",
            params![session_id, branch],
            |row| row.get(0),
        )
        .optional()?;
    match id {
        Some(id) => read_review(conn, &id),
        None => Ok(None),
    }
}

/// The review `review_id` of the branch at `addr`.
fn addressed_review(
    conn: &Connection,
    addr: &SessionAddr,
    review_id: &str,
) -> Result<(i64, ReviewView), KernelError> {
    let session = tree::session(conn, &addr.session)?;
    let owned: bool = conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM branch_review
         WHERE review_id = ?1 AND session_id = ?2 AND branch_id = ?3)",
        params![review_id, session.id, addr.branch],
        |row| row.get(0),
    )?;
    let review = owned
        .then(|| read_review(conn, review_id))
        .transpose()?
        .flatten()
        .ok_or_else(|| {
            KernelError::NotFound(format!(
                "review {review_id} is not on branch {}",
                addr.branch
            ))
        })?;
    Ok((session.id, review))
}

/// Ends a running review. A review that already ended keeps its state.
fn finish(
    tx: &rusqlite::Transaction<'_>,
    review_id: &str,
    status: ReviewStatus,
    error: Option<&str>,
) -> Result<bool, KernelError> {
    Ok(tx.execute(
        "UPDATE branch_review SET status = ?2, error = ?3, ended_ms = ?4
         WHERE review_id = ?1 AND status = 'running'",
        params![review_id, status.as_str(), error, db::now_ms()],
    )? > 0)
}

/// What became of one finding a model reported.
enum Inserted {
    /// The review ended, so nothing more lands.
    Ended,
    /// The review holds `MAX_FINDINGS` already.
    Full,
    Added,
}

/// Inserts one finding of a running review.
fn insert_finding(
    tx: &rusqlite::Transaction<'_>,
    review_id: &str,
    finding: &NewFinding,
    hash: Option<&String>,
) -> Result<Inserted, KernelError> {
    let status: Option<String> = tx
        .query_row(
            "SELECT status FROM branch_review WHERE review_id = ?1",
            [review_id],
            |row| row.get(0),
        )
        .optional()?;
    if status.as_deref() != Some(ReviewStatus::Running.as_str()) {
        return Ok(Inserted::Ended);
    }
    let count: i64 = tx.query_row(
        "SELECT count(*) FROM branch_review_finding WHERE review_id = ?1",
        [review_id],
        |row| row.get(0),
    )?;
    if usize::try_from(count).is_ok_and(|count| count >= MAX_FINDINGS) {
        return Ok(Inserted::Full);
    }
    tx.execute(
        "INSERT INTO branch_review_finding
             (id, review_id, seq, severity, path, line, end_line, body, file_diff_hash, status)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 'open')",
        params![
            format!("f{}", uuid::Uuid::now_v7().simple()),
            review_id,
            count,
            finding.severity.as_str(),
            finding.path,
            finding.line,
            finding.end_line,
            finding.body,
            hash,
        ],
    )?;
    Ok(Inserted::Added)
}

impl SessionKernel {
    /// Starts a clean-context review of the workspace changes of `addr`. It refuses while a run
    /// of the session is running or a review of the branch runs. Without changes it calls no
    /// model and keeps the latest review as it is. A new review replaces the branch's latest one.
    /// Call it from a blocking thread inside the runtime: it reads Git and spawns the review.
    pub fn start_review(
        &self,
        addr: &SessionAddr,
        request: ReviewRequest,
    ) -> Result<ReviewStarted, KernelError> {
        self.reap_peers()?;
        let focus = request
            .focus
            .as_deref()
            .map(str::trim)
            .filter(|focus| !focus.is_empty())
            .map(str::to_owned);
        let (session_id, root, selection) = self.with_db(|conn| {
            let session = tree::session(conn, &addr.session)?;
            let branch = tree::branch(conn, session.id, addr)?;
            let root = PathBuf::from(session.workspace_root);
            admit_review(conn, session.id, &addr.branch, &root)?;
            let path = tree::path(conn, &addr.session, branch.head)?;
            Ok((session.id, root, self.model_selection(&path)?))
        })?;
        let view = self.session_diff(&addr.session)?;
        if !view.has_baseline || view.files.is_empty() {
            return Ok(ReviewStarted {
                review_id: None,
                status: ReviewStatus::Completed,
                empty_diff: true,
                review: None,
            });
        }
        let Ok(permit) = self.inner.review_slots.clone().try_acquire_owned() else {
            return Err(KernelError::Rejected {
                code: "rate_limit",
                message: "too many reviews run at once",
            });
        };
        let root = root.canonicalize()?;
        let snap = self.pin_workspace(addr)?;
        let mut specs = Vec::new();
        let mut tools = Vec::new();
        for name in ["read", "bash"] {
            if let Some((_, Origin::Core, tool)) = snap.tool_with_origin(name) {
                specs.push(tool.spec().clone());
                tools.push(tool);
            }
        }
        specs.push(report_spec());
        let model = selection
            .as_ref()
            .map(|selected| selected.model.clone())
            .unwrap_or_default();
        let review_id = format!("r{}", uuid::Uuid::now_v7().simple());
        let hashes = view.file_hashes.clone();
        let hashes_json =
            serde_json::to_string(&hashes).map_err(|err| KernelError::Invalid(err.to_string()))?;
        let (messages, diff_truncated) = messages(&root, &view, focus.as_deref());
        // A cancel that comes before the review task starts still finds the review.
        let (cancel, cancelled) = watch::channel(false);
        lock(&self.inner.reviews.cancels).insert(review_id.clone(), cancel);
        let written = self.write(|tx| {
            admit_review(tx, session_id, &addr.branch, &root)?;
            tx.execute(
                "DELETE FROM branch_review WHERE session_id = ?1 AND branch_id = ?2",
                params![session_id, addr.branch],
            )?;
            tx.execute(
                "INSERT INTO branch_review (review_id, session_id, branch_id, owner, status, model,
                     base, started_ms, file_hashes_json, diff_truncated)
                 VALUES (?1, ?2, ?3, ?4, 'running', ?5, ?6, ?7, ?8, ?9)",
                params![
                    review_id,
                    session_id,
                    addr.branch,
                    self.inner.owner,
                    model,
                    view.base,
                    db::now_ms(),
                    hashes_json,
                    diff_truncated,
                ],
            )?;
            read_review(tx, &review_id)?
                .ok_or_else(|| KernelError::NotFound(format!("review {review_id}")))
        });
        let review = match written {
            Ok(review) => review,
            Err(err) => {
                lock(&self.inner.reviews.cancels).remove(&review_id);
                return Err(err);
            }
        };
        let job = Job {
            addr: addr.clone(),
            session_id,
            review_id: review_id.clone(),
            messages,
            root,
            registry_rev: snap.rev,
            selection,
            specs,
            tools,
            snap,
            files: view.files.iter().map(|file| file.path.clone()).collect(),
            hashes,
        };
        self.emit_review(addr, review.clone());
        let kernel = self.clone();
        tokio::spawn(async move { kernel.drive_review(job, cancelled, permit).await });
        Ok(ReviewStarted {
            review_id: Some(review_id),
            status: ReviewStatus::Running,
            empty_diff: false,
            review: Some(review),
        })
    }

    /// The latest review of the branch at `addr`.
    pub fn review(&self, addr: &SessionAddr) -> Result<Option<ReviewView>, KernelError> {
        self.with_db(|conn| {
            let session = tree::session(conn, &addr.session)?;
            tree::branch(conn, session.id, addr)?;
            branch_review(conn, session.id, &addr.branch)
        })
    }

    /// Cancels every running review of session `uid`, when it is archived or loses its
    /// worktree.
    pub(super) fn cancel_session_reviews(&self, uid: &str) {
        let running: Result<Vec<(String, String)>, KernelError> = self.with_db(|conn| {
            let mut stmt = conn.prepare(
                "SELECT r.review_id, r.branch_id FROM branch_review r JOIN session s
                     ON s.id = r.session_id
                 WHERE s.uid = ?1 AND r.status = 'running'",
            )?;
            let rows = stmt.query_map([uid], |row| Ok((row.get(0)?, row.get(1)?)))?;
            Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
        });
        let running = running.unwrap_or_else(|err| {
            eprintln!("vf-harness: cannot read the reviews of {uid}: {err}");
            Vec::new()
        });
        for (review_id, branch) in running {
            let addr = SessionAddr {
                session: uid.to_owned(),
                branch,
            };
            if let Err(err) = self.cancel_review(&addr, &review_id) {
                eprintln!("vf-harness: cannot cancel review {review_id}: {err}");
            }
        }
    }

    /// Cancels a running review. Its findings stay. Cancelling an ended review changes nothing.
    pub fn cancel_review(
        &self,
        addr: &SessionAddr,
        review_id: &str,
    ) -> Result<ReviewView, KernelError> {
        let (changed, review) = self.write(|tx| {
            addressed_review(tx, addr, review_id)?;
            let changed = finish(tx, review_id, ReviewStatus::Cancelled, None)?;
            let (_, review) = addressed_review(tx, addr, review_id)?;
            Ok((changed, review))
        })?;
        if let Some(cancel) = lock(&self.inner.reviews.cancels).remove(review_id) {
            let _ = cancel.send(true);
        }
        if changed {
            self.emit_review(addr, review.clone());
        }
        Ok(review)
    }

    /// Sets the status of one finding of the branch's latest review.
    pub fn set_review_finding(
        &self,
        addr: &SessionAddr,
        finding_id: &str,
        status: ReviewFindingStatus,
    ) -> Result<ReviewView, KernelError> {
        let (changed, review) = self.write(|tx| {
            let session = tree::session(tx, &addr.session)?;
            let found: Option<(String, String)> = tx
                .query_row(
                    "SELECT f.review_id, f.status FROM branch_review_finding f
                     JOIN branch_review r ON r.review_id = f.review_id
                     WHERE f.id = ?1 AND r.session_id = ?2 AND r.branch_id = ?3",
                    params![finding_id, session.id, addr.branch],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()?;
            let (review_id, current) = found.ok_or_else(|| {
                KernelError::NotFound(format!(
                    "finding {finding_id} is not on branch {}",
                    addr.branch
                ))
            })?;
            let changed = current != status.as_str();
            if changed {
                tx.execute(
                    "UPDATE branch_review_finding SET status = ?2 WHERE id = ?1",
                    params![finding_id, status.as_str()],
                )?;
            }
            let (_, review) = addressed_review(tx, addr, &review_id)?;
            Ok((changed, review))
        })?;
        if changed {
            self.emit_review(addr, review.clone());
        }
        Ok(review)
    }

    /// Marks the running reviews of a dead process as failed.
    pub(super) fn fail_reviews_of(
        tx: &rusqlite::Transaction<'_>,
        owner: &str,
    ) -> Result<(), KernelError> {
        tx.execute(
            "UPDATE branch_review SET status = 'failed', error = 'the review process stopped',
                 ended_ms = ?2
             WHERE owner = ?1 AND status = 'running'",
            params![owner, db::now_ms()],
        )?;
        Ok(())
    }

    fn emit_review(&self, addr: &SessionAddr, review: ReviewView) {
        // Volatile: the table holds the review and a snapshot reads it again.
        self.inner.bus.sessions.send(addr.session.as_str(), || BusEvent::Envelope {
            envelope: Envelope {
                addr: addr.clone(),
                run: None,
                seq: None,
                ev: ServerEvent::ReviewUpdated {
                    session_uid: addr.session.clone(),
                    branch_id: addr.branch.clone(),
                    review,
                },
            },
            step_base_seq: None,
        });
    }

    fn emit_current_review(&self, job: &Job) {
        match self.with_db(|conn| read_review(conn, &job.review_id)) {
            Ok(Some(review)) => self.emit_review(&job.addr, review),
            Ok(None) => {}
            Err(err) => eprintln!("vf-harness: cannot read review {}: {err}", job.review_id),
        }
    }

    async fn drive_review(
        self,
        job: Job,
        mut cancelled: watch::Receiver<bool>,
        _permit: OwnedSemaphorePermit,
    ) {
        if *cancelled.borrow() {
            return;
        }
        let outcome = tokio::select! {
            biased;
            Ok(_) = cancelled.wait_for(|cancelled| *cancelled) => Err(Stop::Gone),
            outcome = self.review_loop(&job) => outcome,
        };
        lock(&self.inner.reviews.cancels).remove(&job.review_id);
        let (status, error) = match outcome {
            Err(Stop::Gone) => return,
            Ok(Ending::Concluded) => (ReviewStatus::Completed, None),
            Ok(Ending::StepLimit { reported }) if reported > 0 => (ReviewStatus::Completed, None),
            Ok(Ending::StepLimit { .. }) => (ReviewStatus::Failed, Some(STEP_LIMIT.to_owned())),
            Err(Stop::Failed(err)) => (ReviewStatus::Failed, Some(err.to_string())),
        };
        match self.write(|tx| finish(tx, &job.review_id, status, error.as_deref())) {
            Ok(true) => self.emit_current_review(&job),
            Ok(false) => {}
            Err(err) => eprintln!("vf-harness: cannot end review {}: {err}", job.review_id),
        }
    }

    /// Runs the model and its read-only tools until the model stops calling tools or the steps
    /// run out. The last step offers only `report_finding`, so no tool result goes unread.
    async fn review_loop(&self, job: &Job) -> Result<Ending, Stop> {
        let mut messages = job.messages.clone();
        let mut reported = 0;
        for step in 0..MAX_REVIEW_STEPS {
            let last = step + 1 == MAX_REVIEW_STEPS;
            if last {
                messages.push(Message::User {
                    text: LAST_STEP.to_owned(),
                    steered: false,
                    images: Vec::new(),
                });
            }
            let request = ModelRequest {
                selection: job.selection.clone(),
                messages: messages.clone(),
                tools: if last {
                    vec![report_spec()]
                } else {
                    job.specs.clone()
                },
                cache_key: Some(format!("review:{}:{}", job.addr.session, job.review_id)),
                disable_tool_calls: false,
                max_tokens: None,
                disable_reasoning: false,
                ephemeral_store: true,
            };
            let (turn, _) = self
                .side_request(
                    job.session_id,
                    job.registry_rev,
                    0,
                    None,
                    self.inner.model.complete(request, &|_| {}),
                )
                .await?;
            if turn.tool_calls.is_empty() {
                if reported == 0 && !says_nothing_found(&turn.text) {
                    let mut body = turn.text.trim().to_owned();
                    body.truncate(body.floor_char_boundary(MAX_BODY));
                    let finding = NewFinding {
                        severity: ReviewSeverity::Suggestion,
                        path: None,
                        line: None,
                        end_line: None,
                        body,
                    };
                    self.commit_finding(job, &finding)?;
                }
                return Ok(Ending::Concluded);
            }
            let mut results = Vec::with_capacity(turn.tool_calls.len());
            for call in &turn.tool_calls {
                let (content, is_error) = if call.name == REPORT_FINDING {
                    match parse_finding(&call.args, &job.root, &job.files) {
                        Ok(finding) => {
                            if self.commit_finding(job, &finding)? {
                                reported += 1;
                                ("Recorded".to_owned(), false)
                            } else {
                                let full =
                                    format!("Not recorded: a review keeps {MAX_FINDINGS} findings");
                                (full, true)
                            }
                        }
                        Err(reason) => (format!("Not recorded: {reason}"), true),
                    }
                } else if last {
                    (format!("Unknown tool {}", call.name), true)
                } else {
                    let out = self.review_tool(job, call).await;
                    (out.content, out.is_error)
                };
                results.push(Message::ToolResult {
                    call_id: call.call_id.clone(),
                    content,
                    is_error,
                });
            }
            messages.push(Message::Assistant {
                reasoning: turn.reasoning,
                opaque: turn.opaque,
                text: turn.text,
                tool_calls: turn.tool_calls,
            });
            messages.extend(results);
        }
        Ok(Ending::StepLimit { reported })
    }

    /// Commits one finding and tells the branch's listeners. Returns false when the review
    /// holds `MAX_FINDINGS` already.
    fn commit_finding(&self, job: &Job, finding: &NewFinding) -> Result<bool, Stop> {
        let hash = finding.path.as_ref().and_then(|path| job.hashes.get(path));
        match self.write(|tx| insert_finding(tx, &job.review_id, finding, hash))? {
            Inserted::Ended => Err(Stop::Gone),
            Inserted::Full => Ok(false),
            Inserted::Added => {
                self.emit_current_review(job);
                Ok(true)
            }
        }
    }

    /// Runs `read` or `bash` read-only in the workspace. Every guard still votes, and only an
    /// allowed call runs.
    async fn review_tool(&self, job: &Job, call: &ToolCallReq) -> crate::ext::ToolOutput {
        use crate::ext::ToolOutput;
        let Some(tool) = job.tools.iter().find(|tool| tool.spec().name == call.name) else {
            return ToolOutput::error(format!("Unknown tool {}", call.name));
        };
        let mut args = match tool.freeze_args(call.args.clone()) {
            Ok(args) => args,
            Err(_) => return ToolOutput::error("Rejected invalid tool arguments"),
        };
        if call.name == "bash" {
            bound_bash(&mut args);
        }
        let principal = Principal::root(0);
        let verdict = job.snap.decide(&GuardInput {
            actuate_reason: None,
            principal: &principal,
            tool: &call.name,
            origin: crate::ext::Origin::Core,
            class: tool.spec().class,
            args: &args,
            preset: None,
            approval: Some(PermissionMode::Plan),
            workspace: &job.root,
            sandbox_available: job.snap.core_sandbox_available(),
        });
        if verdict.decision != ToolDecision::Allow {
            return ToolOutput::error(format!("Denied by policy ({})", verdict.reason));
        }
        let ctx = ToolCtx {
            caller_env: None,
            workspace: job.root.clone(),
            run: REVIEW_RUN,
            session_uid: None,
        };
        tool.call(args, &ctx).await
    }
}

/// Refuses a review while a run of the session runs or still writes, a file rollback writes
/// the workspace, or a review of the branch runs.
fn admit_review(
    conn: &Connection,
    session_id: i64,
    branch: &str,
    root: &Path,
) -> Result<(), KernelError> {
    let running: bool = conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM run WHERE session_id = ?1 AND status IN ('running', 'fenced'))",
        [session_id],
        |row| row.get(0),
    )?;
    if running {
        return Err(KernelError::Rejected {
            code: "session_running",
            message: "a run of the session is running",
        });
    }
    if let Ok(root) = root.canonicalize()
        && super::rollback::workspace_has_intent(conn, &root)?
    {
        return Err(KernelError::Rejected {
            code: "rollback_active",
            message: "a file rollback is writing the workspace",
        });
    }
    let reviewing: bool = conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM branch_review
         WHERE session_id = ?1 AND branch_id = ?2 AND status = 'running')",
        params![session_id, branch],
        |row| row.get(0),
    )?;
    if reviewing {
        return Err(KernelError::Rejected {
            code: "review_running",
            message: "a review of the branch is running",
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{MAX_REVIEW_BASH_MS, bound_bash, normal_rel};

    #[test]
    fn normal_rel_joins_parts_with_slashes_and_refuses_escapes() {
        let cases = [
            ("src/lib.rs", Some("src/lib.rs")),
            ("./src/./lib.rs", Some("src/lib.rs")),
            ("src//lib.rs", Some("src/lib.rs")),
            ("../etc/passwd", None),
            ("src/../../x", None),
            ("/etc/passwd", None),
            (".git/config", None),
            ("./.git/HEAD", None),
            ("", None),
            (".", None),
        ];
        for (raw, expected) in cases {
            assert_eq!(normal_rel(raw).as_deref(), expected, "{raw}");
        }
    }

    #[test]
    fn bound_bash_caps_every_review_command() {
        let cases = [
            (json!({"command": "ls"}), MAX_REVIEW_BASH_MS),
            (json!({"command": "ls", "timeout_ms": 0}), 1),
            (json!({"command": "ls", "timeout_ms": 500}), 500),
            (
                json!({"command": "ls", "timeout_ms": 3_600_000}),
                MAX_REVIEW_BASH_MS,
            ),
            (
                json!({"command": "ls", "timeout_ms": "x"}),
                MAX_REVIEW_BASH_MS,
            ),
        ];
        for (mut args, expected) in cases {
            bound_bash(&mut args);
            assert_eq!(args["timeout_ms"], json!(expected), "{args}");
        }
    }
}
