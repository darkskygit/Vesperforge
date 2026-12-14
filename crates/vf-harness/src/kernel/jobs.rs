//! Managed background job lifecycle, bounded output ring buffers, and exit wakeups.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};
use tokio::sync::{Notify, watch};
use vf_harness_proto::events::{ContentPart, Envelope, RunProgressStage, ServerEvent};
use vf_harness_proto::ext::{SandboxMode, SandboxPolicy};
use vf_harness_proto::jobs::{JobStatus, JobView, JobWakeMeta};
use vf_harness_proto::tree::{NodeKind, SessionAddr};

use crate::builtin::job_tools::{JobStartArgs, JobStopArgs, JobWaitArgs};
use crate::builtin::tools::{
    CREDENTIAL_ENV, CoalescingSink, OutputSink, kill_process_group, stream_pipe,
};
use crate::ext::{ToolCtx, ToolOutput};
use crate::sandbox::{SandboxBackend, default_backend, effective_run_policy, prepare_command};

use super::driver::RunStart;
use super::model::Progress;
use super::{BusEvent, KernelError, SessionKernel, db, layout, lock, team, tree};

/// Maximum concurrent running background jobs per session.
pub const MAX_JOBS_PER_SESSION: usize = 4;
/// Maximum consecutive automatic job wake turns without a human message in between.
pub const MAX_CONSECUTIVE_JOB_WAKES: usize = 3;
/// Maximum finished jobs returned in `PathSnapshot.jobs` alongside all running jobs.
const SNAPSHOT_FINISHED_LIMIT: usize = 20;

/// Active in-memory ring buffer limits.
const ACTIVE_TAIL_LINES: usize = 200;
const ACTIVE_TAIL_BYTES: usize = 32 * 1024;
/// Persisted SQLite tail limits on exit/stop.
const PERSISTED_TAIL_LINES: usize = 50;
const PERSISTED_TAIL_BYTES: usize = 8 * 1024;
/// Tail summary attached to an automatic wake user node.
const WAKE_SUMMARY_LINES: usize = 10;
const WAKE_SUMMARY_BYTES: usize = 2 * 1024;
/// Maximum byte length stored for a single output line.
const MAX_LINE_BYTES: usize = 4096;
/// Grace period for pipe readers after `child.wait()` returns in case a detached grandchild still
/// holds stdout or stderr open.
const REAPER_PIPE_GRACE: Duration = Duration::from_millis(100);
/// Fallback cap for waiting on a killed job reaper before returning from `stop_job`.
const STOP_REAP_GRACE: Duration = Duration::from_millis(500);

/// Truncates `text` to at most `max_bytes` on a UTF-8 char boundary.
fn truncate_utf8(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text.get(..end).unwrap_or("")
}

/// Bounded ring buffer of output lines.
#[derive(Debug, Default)]
struct TailBuffer {
    lines: VecDeque<String>,
    bytes: usize,
    partial: String,
}

impl TailBuffer {
    fn push_chunk(&mut self, chunk: &str) {
        for part in chunk.split_inclusive('\n') {
            if let Some(finished) = part.strip_suffix('\n') {
                let finished = finished.strip_suffix('\r').unwrap_or(finished);
                self.append_partial(finished);
                let line = std::mem::take(&mut self.partial);
                self.push_line(line);
            } else {
                self.append_partial(part);
            }
        }
    }

    fn append_partial(&mut self, text: &str) {
        if self.partial.len() >= MAX_LINE_BYTES || text.is_empty() {
            return;
        }
        let room = MAX_LINE_BYTES.saturating_sub(self.partial.len());
        self.partial.push_str(truncate_utf8(text, room));
    }

    fn push_line(&mut self, line: String) {
        self.bytes = self.bytes.saturating_add(line.len());
        self.lines.push_back(line);
        while self.lines.len() > ACTIVE_TAIL_LINES
            || (self.bytes > ACTIVE_TAIL_BYTES && self.lines.len() > 1)
        {
            if let Some(old) = self.lines.pop_front() {
                self.bytes = self.bytes.saturating_sub(old.len());
            } else {
                break;
            }
        }
    }

    fn snapshot_lines(&self) -> Vec<String> {
        let mut out: Vec<String> = self.lines.iter().cloned().collect();
        if !self.partial.is_empty() {
            out.push(self.partial.clone());
        }
        trim_tail(out, ACTIVE_TAIL_LINES, ACTIVE_TAIL_BYTES)
    }

    fn persisted_lines(&self) -> Vec<String> {
        trim_tail(
            self.snapshot_lines(),
            PERSISTED_TAIL_LINES,
            PERSISTED_TAIL_BYTES,
        )
    }

    fn wake_summary_lines(&self) -> Vec<String> {
        trim_tail(
            self.snapshot_lines(),
            WAKE_SUMMARY_LINES,
            WAKE_SUMMARY_BYTES,
        )
    }

    fn contains_pattern(&self, pattern: &str) -> bool {
        self.lines.iter().any(|line| line.contains(pattern)) || self.partial.contains(pattern)
    }
}

fn trim_tail(mut lines: Vec<String>, max_lines: usize, max_bytes: usize) -> Vec<String> {
    if lines.len() > max_lines {
        let drop = lines.len() - max_lines;
        lines.drain(..drop);
    }
    let mut total: usize = lines.iter().map(String::len).sum();
    while total > max_bytes && lines.len() > 1 {
        let removed = lines.remove(0);
        total = total.saturating_sub(removed.len());
    }
    if total > max_bytes
        && let Some(only) = lines.first_mut()
    {
        *only = truncate_utf8(only, max_bytes).to_owned();
    }
    lines
}

struct JobMutableState {
    status: JobStatus,
    ended_ms: Option<i64>,
    tail: TailBuffer,
    stop_requested: bool,
    observed_exit: bool,
    reaped: bool,
}

pub(super) struct JobEntry {
    pub job_id: String,
    pub session_id: i64,
    run_id: i64,
    pub session_uid: String,
    pub branch_id: String,
    pub call_node_id: i64,
    pub command: String,
    pub started_ms: i64,
    pub pgid: Option<u32>,
    state: Mutex<JobMutableState>,
    changed: watch::Sender<u64>,
    reaped_notify: Arc<Notify>,
}

impl JobEntry {
    fn view(&self) -> JobView {
        let state = lock(&self.state);
        JobView {
            job_id: self.job_id.clone(),
            branch_id: self.branch_id.clone(),
            call_node_id: self.call_node_id,
            command: self.command.clone(),
            status: state.status,
            started_ms: self.started_ms,
            ended_ms: state.ended_ms,
            tail_lines: state.tail.snapshot_lines(),
        }
    }

    fn push_chunk(&self, chunk: &str) {
        let mut state = lock(&self.state);
        state.tail.push_chunk(chunk);
        drop(state);
        let next = self.changed.borrow().wrapping_add(1);
        let _ = self.changed.send(next);
    }

    fn request_stop(&self) {
        let pgid = {
            let mut state = lock(&self.state);
            state.stop_requested = true;
            state.observed_exit = true;
            (!state.reaped).then_some(self.pgid).flatten()
        };
        if let Some(pgid) = pgid {
            kill_process_group(pgid);
        }
    }
}

impl Drop for JobEntry {
    fn drop(&mut self) {
        let pgid = {
            let state = lock(&self.state);
            (!state.reaped).then_some(self.pgid).flatten()
        };
        if let Some(pgid) = pgid {
            kill_process_group(pgid);
        }
    }
}

#[derive(Clone)]
struct PendingWake {
    meta: JobWakeMeta,
    tail_summary: Vec<String>,
}

/// Process-local registry of live background jobs and queued branch wakeups.
pub(super) struct JobManager {
    entries: Mutex<HashMap<String, Arc<JobEntry>>>,
    pending_wakes: Mutex<HashMap<SessionAddr, VecDeque<PendingWake>>>,
}

impl Default for JobManager {
    fn default() -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
            pending_wakes: Mutex::new(HashMap::new()),
        }
    }
}

impl Drop for JobManager {
    fn drop(&mut self) {
        let entries: Vec<Arc<JobEntry>> = {
            let mut map = lock(&self.entries);
            map.drain().map(|(_, entry)| entry).collect()
        };
        for entry in entries {
            entry.request_stop();
        }
    }
}

fn job_view_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<JobView> {
    let job_id: String = row.get(0)?;
    let branch_id: String = row.get(1)?;
    let call_node_id: i64 = row.get(2)?;
    let command: String = row.get(3)?;
    let status_raw: String = row.get(4)?;
    let exit_code: Option<i32> = row.get(5)?;
    let started_ms: i64 = row.get(6)?;
    let ended_ms: Option<i64> = row.get(7)?;
    let tail_json: String = row.get(8)?;
    let status = JobStatus::from_stored(&status_raw, exit_code).unwrap_or(JobStatus::Lost);
    let tail_lines: Vec<String> = serde_json::from_str(&tail_json).unwrap_or_default();
    Ok(JobView {
        job_id,
        branch_id,
        call_node_id,
        command,
        status,
        started_ms,
        ended_ms,
        tail_lines,
    })
}

fn workspaces_overlap(a: &Path, b: &Path) -> bool {
    a == b || a.starts_with(b) || b.starts_with(a)
}

fn format_wake_body(meta: &JobWakeMeta, tail_summary: &[String]) -> String {
    let mut body = format!(
        "Background job {} ({}) {}.",
        meta.job_id, meta.command, meta.reason
    );
    if !tail_summary.is_empty() {
        body.push_str("\n\nRecent output:\n");
        body.push_str(&tail_summary.join("\n"));
    }
    body
}

impl SessionKernel {
    /// Emits a volatile event (`seq: None`) directly to live subscribers without writing SQLite.
    pub(super) fn emit_volatile(&self, addr: &SessionAddr, run: Option<i64>, ev: ServerEvent) {
        let _ = self.inner.bus.send(BusEvent {
            envelope: Envelope {
                addr: addr.clone(),
                run,
                seq: None,
                ev,
            },
            step_base_seq: None,
        });
    }

    /// Sweeps any stale `running` background job rows from dead owners to `lost` on startup.
    pub(super) fn recover_lost_jobs(&self) -> Result<usize, KernelError> {
        let now = db::now_ms();
        let owner = self.owner().to_owned();
        let locks_dir = self.inner.locks_dir.clone();
        let (count, envs) = self.write(|tx| {
            let mut stmt = tx.prepare(
                "SELECT j.job_id, j.session_id, s.uid, j.branch_id, j.call_node_id, j.owner,
                        j.command, j.started_ms, j.tail_json
                 FROM background_job j
                 JOIN session s ON s.id = j.session_id
                 WHERE j.status = 'running'",
            )?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, i64>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                        row.get::<_, i64>(4)?,
                        row.get::<_, String>(5)?,
                        row.get::<_, String>(6)?,
                        row.get::<_, i64>(7)?,
                        row.get::<_, String>(8)?,
                    ))
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            drop(stmt);

            let mut envs = Vec::new();
            let mut swept = 0usize;
            for (
                job_id,
                session_id,
                session_uid,
                branch_id,
                call_node_id,
                job_owner,
                command,
                started_ms,
                tail_json,
            ) in rows
            {
                let alive = if job_owner.is_empty() {
                    false
                } else if job_owner == owner {
                    true
                } else {
                    match super::lock::ProcLock::claim_dead(&locks_dir, &job_owner) {
                        Ok(Some(claim)) => {
                            let _ = claim.retire();
                            false
                        }
                        Ok(None) => true,
                        Err(_) => false,
                    }
                };
                if alive {
                    continue;
                }
                tx.execute(
                    "UPDATE background_job
                     SET status = 'lost', ended_ms = COALESCE(ended_ms, ?2)
                     WHERE job_id = ?1 AND status = 'running'",
                    params![job_id, now],
                )?;
                let addr = SessionAddr {
                    session: session_uid.clone(),
                    branch: branch_id.clone(),
                };
                let tail_lines: Vec<String> = serde_json::from_str(&tail_json).unwrap_or_default();
                let job = JobView {
                    job_id,
                    branch_id: branch_id.clone(),
                    call_node_id,
                    command,
                    status: JobStatus::Lost,
                    started_ms,
                    ended_ms: Some(now),
                    tail_lines,
                };
                envs.push(tree::log(
                    tx,
                    session_id,
                    None,
                    &addr,
                    None,
                    ServerEvent::JobUpdated {
                        session_uid,
                        branch_id,
                        job,
                    },
                )?);
                swept += 1;
            }
            Ok((swept, envs))
        })?;
        self.emit(envs);
        Ok(count)
    }

    /// Reads all running jobs plus the most recent finished jobs of `session_id`, overlaying live
    /// in-memory ring buffers for running jobs.
    pub(super) fn session_jobs(
        &self,
        conn: &Connection,
        session_id: i64,
    ) -> Result<Vec<JobView>, KernelError> {
        let mut stmt = conn.prepare_cached(
            "SELECT job_id, branch_id, call_node_id, command, status, exit_code, started_ms, ended_ms, tail_json
             FROM (
                 SELECT job_id, branch_id, call_node_id, command, status, exit_code, started_ms, ended_ms, tail_json
                 FROM background_job
                 WHERE session_id = ?1 AND status = 'running'
                 UNION ALL
                 SELECT * FROM (
                     SELECT job_id, branch_id, call_node_id, command, status, exit_code, started_ms, ended_ms, tail_json
                     FROM background_job
                     WHERE session_id = ?1 AND status <> 'running'
                     ORDER BY COALESCE(ended_ms, started_ms) DESC, job_id DESC
                     LIMIT ?2
                 )
             )
             ORDER BY started_ms ASC, job_id ASC",
        )?;
        let mut rows = stmt
            .query_map(
                params![session_id, SNAPSHOT_FINISHED_LIMIT as i64],
                job_view_from_row,
            )?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let live: HashMap<String, JobView> = {
            let entries = lock(&self.inner.jobs.entries);
            entries
                .values()
                .filter(|entry| entry.session_id == session_id)
                .map(|entry| (entry.job_id.clone(), entry.view()))
                .collect()
        };
        for job in &mut rows {
            if let Some(active) = live.get(&job.job_id) {
                *job = active.clone();
            }
        }
        Ok(rows)
    }

    /// Counts running background jobs in `session_id` and in other sessions whose workspace
    /// overlaps `canonical_root`. Returns `(own_session_jobs, other_session_jobs)`.
    pub(super) fn running_jobs_in_workspace(
        &self,
        conn: &Connection,
        session_id: i64,
        canonical_root: &Path,
    ) -> Result<(u32, u32), KernelError> {
        let mut stmt = conn.prepare_cached(
            "SELECT j.session_id, s.workspace_root
             FROM background_job j
             JOIN session s ON s.id = j.session_id
             WHERE j.status = 'running'",
        )?;
        let rows = stmt
            .query_map([], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let mut own = 0u32;
        let mut other = 0u32;
        for (job_session, raw) in rows {
            let root = layout::normalized_workspace(Path::new(&raw))
                .unwrap_or_else(|_| PathBuf::from(&raw));
            if workspaces_overlap(&root, canonical_root) {
                if job_session == session_id {
                    own = own.saturating_add(1);
                } else {
                    other = other.saturating_add(1);
                }
            }
        }
        Ok((own, other))
    }

    fn effective_job_policy(
        &self,
        workspace: &Path,
        ctx: &ToolCtx,
        shell_sandbox: Option<&(Option<SandboxPolicy>, Arc<dyn SandboxBackend>)>,
    ) -> Result<SandboxPolicy, String> {
        let host_policy = self.inner.plugin_host.policy_for(workspace).ok();
        let mut policy = effective_run_policy(host_policy.as_ref(), ctx.run, workspace)
            .map_err(|err| err.to_string())?;
        if let Some((Some(shell_policy), _)) = shell_sandbox {
            let shell_eff = effective_run_policy(Some(shell_policy), ctx.run, workspace)
                .map_err(|err| err.to_string())?;
            policy = policy.tighten(&shell_eff);
        }
        Ok(policy)
    }

    /// Returns whether `job_start` is refused due to a read-only sandbox boundary.
    pub(super) fn job_start_readonly(
        &self,
        workspace: &Path,
        ctx: &ToolCtx,
        shell_sandbox: Option<&(Option<SandboxPolicy>, Arc<dyn SandboxBackend>)>,
    ) -> bool {
        match self.effective_job_policy(workspace, ctx, shell_sandbox) {
            Ok(policy) => policy.mode == SandboxMode::ReadOnly,
            Err(_) => ctx.run.access == SandboxMode::ReadOnly,
        }
    }

    /// Executes `job_start` inside the session sandbox and returns its `job_id` immediately.
    pub(super) async fn tool_job_start(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        call_node: i64,
        args: &Value,
        ctx: &ToolCtx,
        shell_sandbox: Option<(Option<SandboxPolicy>, Arc<dyn SandboxBackend>)>,
    ) -> Result<ToolOutput, KernelError> {
        let parsed = match JobStartArgs::parse(args) {
            Ok(parsed) => parsed,
            Err(msg) => return Ok(ToolOutput::error(msg)),
        };
        let policy = match self.effective_job_policy(&start.workspace, ctx, shell_sandbox.as_ref())
        {
            Ok(policy) => policy,
            Err(err) => return Ok(ToolOutput::error(format!("sandbox policy error: {err}"))),
        };
        if policy.mode == SandboxMode::ReadOnly {
            return Ok(ToolOutput::error(
                "background jobs require a writable workspace sandbox",
            ));
        }
        let backend: Arc<dyn SandboxBackend> = shell_sandbox
            .map(|(_, backend)| backend)
            .unwrap_or_else(|| Arc::from(default_backend()));
        if backend.kind().is_provider() {
            return Ok(ToolOutput::error(
                "background jobs are not supported with an external provider sandbox backend",
            ));
        }

        let running_count: usize = self.with_db(|conn| {
            let count: i64 = conn.query_row(
                "SELECT COUNT(*) FROM background_job WHERE session_id = ?1 AND status = 'running'",
                [start.session_id],
                |row| row.get(0),
            )?;
            Ok(count.max(0) as usize)
        })?;
        let live_count = lock(&self.inner.jobs.entries)
            .values()
            .filter(|e| e.session_id == start.session_id)
            .count();
        if running_count.max(live_count) >= MAX_JOBS_PER_SESSION {
            return Ok(ToolOutput::error(format!(
                "job_limit_reached: at most {MAX_JOBS_PER_SESSION} background jobs may run per session"
            )));
        }

        let args_for_shell = ["-c".to_owned(), parsed.command.clone()];
        let mut cmd = match prepare_command(
            backend.as_ref(),
            Path::new("/bin/sh"),
            &args_for_shell,
            &ctx.workspace,
            &CREDENTIAL_ENV,
            &policy,
        )
        .and_then(|prepared| prepared.into_command())
        {
            Ok(cmd) => cmd,
            Err(err) => return Ok(ToolOutput::error(format!("prepare background job: {err}"))),
        };
        let mut child = match cmd.spawn() {
            Ok(child) => child,
            Err(err) => return Ok(ToolOutput::error(format!("spawn background job: {err}"))),
        };
        drop(cmd);

        let pgid = child.id();
        let job_id = {
            let raw = uuid::Uuid::new_v4().simple().to_string();
            format!("job_{}", raw.get(..12).unwrap_or(&raw))
        };
        let started_ms = db::now_ms();
        let (changed, _) = watch::channel(0u64);
        let entry = Arc::new(JobEntry {
            job_id: job_id.clone(),
            session_id: start.session_id,
            run_id: start.run_id,
            session_uid: addr.session.clone(),
            branch_id: addr.branch.clone(),
            call_node_id: call_node,
            command: parsed.command.clone(),
            started_ms,
            pgid,
            state: Mutex::new(JobMutableState {
                status: JobStatus::Running,
                ended_ms: None,
                tail: TailBuffer::default(),
                stop_requested: false,
                observed_exit: false,
                reaped: false,
            }),
            changed,
            reaped_notify: Arc::new(Notify::new()),
        });

        // Re-check per-session limit under the entries lock to prevent concurrent TOCTOU races.
        let admitted = {
            let mut map = lock(&self.inner.jobs.entries);
            let live_for_session = map
                .values()
                .filter(|e| e.session_id == start.session_id)
                .count();
            if live_for_session >= MAX_JOBS_PER_SESSION {
                false
            } else {
                map.insert(job_id.clone(), entry.clone());
                true
            }
        };
        if !admitted {
            entry.request_stop();
            let _ = child.wait().await;
            return Ok(ToolOutput::error(format!(
                "job_limit_reached: at most {MAX_JOBS_PER_SESSION} background jobs may run per session"
            )));
        }

        let initial_view = entry.view();
        let owner = self.owner().to_owned();
        let persisted = self.write(|tx| {
            tx.execute(
                "INSERT INTO background_job
                 (job_id, session_id, branch_id, call_node_id, owner, command, status, exit_code, started_ms, ended_ms, tail_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'running', NULL, ?7, NULL, '[]')",
                params![
                    job_id,
                    start.session_id,
                    addr.branch,
                    call_node,
                    owner,
                    parsed.command,
                    started_ms
                ],
            )?;
            let env = tree::log(
                tx,
                start.session_id,
                None,
                addr,
                Some(start.run_id),
                ServerEvent::JobUpdated {
                    session_uid: addr.session.clone(),
                    branch_id: addr.branch.clone(),
                    job: initial_view.clone(),
                },
            )?;
            Ok(vec![env])
        });
        match persisted {
            Ok(envs) => self.emit(envs),
            Err(err) => {
                lock(&self.inner.jobs.entries).remove(&job_id);
                entry.request_stop();
                let _ = child.wait().await;
                return Err(err);
            }
        }

        // Spawn background output reader + reaper holding a Weak<Inner> so dropping SessionKernel
        // drops Inner -> JobManager::drop -> kills all live job process groups.
        let weak_inner = Arc::downgrade(&self.inner);
        let sandbox_grants = self.sandbox_grants;
        let model_windows = self.model_windows.clone();
        let task_entry = entry.clone();
        let task_addr = addr.clone();
        tokio::spawn(async move {
            let stdout = child.stdout.take();
            let stderr = child.stderr.take();
            let emit_weak = weak_inner.clone();
            let emit_addr = task_addr.clone();
            let emit_uid = task_entry.session_uid.clone();
            let emit_branch = task_entry.branch_id.clone();
            let emit_call = task_entry.call_node_id;
            let emit_job = task_entry.job_id.clone();
            let coalesced = CoalescingSink::new(Arc::new(move |chunk: String| {
                if let Some(inner) = emit_weak.upgrade() {
                    let _ = inner.bus.send(BusEvent {
                        envelope: Envelope {
                            addr: emit_addr.clone(),
                            run: None,
                            seq: None,
                            ev: ServerEvent::ExecOutputDelta {
                                session_uid: emit_uid.clone(),
                                branch_id: emit_branch.clone(),
                                call_node_id: emit_call,
                                job_id: Some(emit_job.clone()),
                                chunk,
                            },
                        },
                        step_base_seq: None,
                    });
                }
            }));

            let sink_entry = task_entry.clone();
            let sink_coalesced = coalesced.clone();
            let sink: OutputSink = Arc::new(move |chunk: String| {
                // Feed the in-memory ring buffer immediately so `job_wait` wakes with 0ms latency.
                sink_entry.push_chunk(&chunk);
                // Coalesce volatile broadcast frames to prevent channel overflow under output floods.
                sink_coalesced.push(&chunk);
            });

            let out_sink = sink.clone();
            let mut out_task = tokio::spawn(async move {
                let _ = stream_pipe(stdout, 0, Some(&out_sink)).await;
            });
            let err_sink = sink;
            let mut err_task = tokio::spawn(async move {
                let _ = stream_pipe(stderr, 0, Some(&err_sink)).await;
            });

            let status = child.wait().await;
            // Give pipe readers a short grace window to drain buffered bytes, then abort if a
            // detached grandchild still holds stdout or stderr open.
            let drain_pipes = async {
                let _ = (&mut out_task).await;
                let _ = (&mut err_task).await;
            };
            if tokio::time::timeout(REAPER_PIPE_GRACE, drain_pipes)
                .await
                .is_err()
            {
                out_task.abort();
                err_task.abort();
            }
            // Unconditionally reap any same-process-group orphans left behind after the leader
            // shell exits (whether or not they still hold stdio pipes open).
            if let Some(pgid) = task_entry.pgid {
                kill_process_group(pgid);
            }
            coalesced.flush();

            let exit_code = status.ok().and_then(|s| s.code());
            let ended_ms = db::now_ms();
            let (final_status, persisted_tail, wake_summary, final_view) = {
                let mut state = lock(&task_entry.state);
                let final_status = if state.stop_requested {
                    JobStatus::Stopped
                } else {
                    JobStatus::Exited { exit_code }
                };
                state.status = final_status;
                state.ended_ms = Some(ended_ms);
                state.reaped = true;
                let persisted_tail = state.tail.persisted_lines();
                let wake_summary = state.tail.wake_summary_lines();
                let view = JobView {
                    job_id: task_entry.job_id.clone(),
                    branch_id: task_entry.branch_id.clone(),
                    call_node_id: task_entry.call_node_id,
                    command: task_entry.command.clone(),
                    status: final_status,
                    started_ms: task_entry.started_ms,
                    ended_ms: Some(ended_ms),
                    tail_lines: persisted_tail.clone(),
                };
                (final_status, persisted_tail, wake_summary, view)
            };
            let next = task_entry.changed.borrow().wrapping_add(1);
            let _ = task_entry.changed.send(next);

            if let Some(inner) = weak_inner.upgrade() {
                let kernel = SessionKernel {
                    inner,
                    sandbox_grants,
                    model_windows,
                };
                let tail_json =
                    serde_json::to_string(&persisted_tail).unwrap_or_else(|_| "[]".to_owned());
                // Keep the entry live until the row is final, so `job_wait`, `job_list` and
                // `job_stop` never fall back to the stale `running` row.
                let updated = kernel.write(|tx| {
                    let changed = tx.execute(
                        "UPDATE background_job
                         SET status = ?2, exit_code = ?3, ended_ms = ?4, tail_json = ?5
                         WHERE job_id = ?1 AND status = 'running'",
                        params![
                            task_entry.job_id,
                            final_status.as_str(),
                            final_status.exit_code(),
                            ended_ms,
                            tail_json,
                        ],
                    )?;
                    if changed == 0 {
                        return Ok(Vec::new());
                    }
                    let env = tree::log(
                        tx,
                        task_entry.session_id,
                        None,
                        &task_addr,
                        None,
                        ServerEvent::JobUpdated {
                            session_uid: task_entry.session_uid.clone(),
                            branch_id: task_entry.branch_id.clone(),
                            job: final_view.clone(),
                        },
                    )?;
                    Ok(vec![env])
                });
                lock(&kernel.inner.jobs.entries).remove(&task_entry.job_id);
                if let Ok(envs) = updated {
                    kernel.emit(envs);
                }
                task_entry.reaped_notify.notify_waiters();

                // A `job_wait` that saw the exit during persistence already took the result.
                let should_wake = matches!(final_status, JobStatus::Exited { .. })
                    && !lock(&task_entry.state).observed_exit;
                if should_wake {
                    let reason = match exit_code {
                        Some(code) => format!("exited {code}"),
                        None => "terminated by signal".to_owned(),
                    };
                    let wake = PendingWake {
                        meta: JobWakeMeta {
                            job_id: task_entry.job_id.clone(),
                            call_node_id: task_entry.call_node_id,
                            command: task_entry.command.clone(),
                            reason,
                        },
                        tail_summary: wake_summary,
                    };
                    kernel.deliver_job_wakes(task_addr, vec![wake]);
                }
            } else {
                task_entry.reaped_notify.notify_waiters();
            }
        });

        let body = serde_json::to_string(&json!({
            "job_id": job_id,
            "status": initial_view.status,
        }))
        .unwrap_or_else(|_| job_id);
        Ok(ToolOutput::ok(body))
    }

    /// Executes `job_wait` using zero-polling `watch` notifications. Returns `Ok(None)` when
    /// cancelled (without killing the background job).
    pub(super) async fn tool_job_wait(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        args: &Value,
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<Option<ToolOutput>, KernelError> {
        let parsed = match JobWaitArgs::parse(args) {
            Ok(parsed) => parsed,
            Err(msg) => return Ok(Some(ToolOutput::error(msg))),
        };
        let timeout_ms = parsed.effective_timeout_ms();

        let live = lock(&self.inner.jobs.entries)
            .get(&parsed.job_id)
            .filter(|entry| entry.session_id == start.session_id)
            .cloned();

        let Some(entry) = live else {
            let stored = self.with_db(|conn| {
                conn.query_row(
                    "SELECT job_id, branch_id, call_node_id, command, status, exit_code, started_ms, ended_ms, tail_json
                     FROM background_job
                     WHERE job_id = ?1 AND session_id = ?2",
                    params![parsed.job_id, start.session_id],
                    job_view_from_row,
                )
                .optional()
                .map_err(KernelError::from)
            })?;
            let Some(view) = stored else {
                return Ok(Some(ToolOutput::error(format!(
                    "unknown background job {}",
                    parsed.job_id
                ))));
            };
            self.remove_pending_wake(addr, &view.job_id);
            let matched = parsed
                .until_output
                .as_deref()
                .is_some_and(|pat| view.tail_lines.iter().any(|line| line.contains(pat)));
            return Ok(Some(ToolOutput::ok(
                serde_json::to_string(&json!({
                    "job_id": view.job_id,
                    "status": view.status,
                    "matched": matched,
                    "timed_out": false,
                    "tail_lines": view.tail_lines,
                }))
                .unwrap_or_default(),
            )));
        };

        self.send_progress(
            addr,
            start,
            None,
            Progress::stage(RunProgressStage::WaitingJob {
                job_id: parsed.job_id.clone(),
                pattern: parsed.until_output.clone(),
            }),
        );

        let mut rx = entry.changed.subscribe();
        let deadline = tokio::time::sleep(Duration::from_millis(timeout_ms));
        tokio::pin!(deadline);

        let (matched, timed_out, observed_exit) = loop {
            let (is_running, has_match) = {
                let mut state = lock(&entry.state);
                let is_running = matches!(state.status, JobStatus::Running);
                let has_match = parsed
                    .until_output
                    .as_deref()
                    .is_some_and(|pat| state.tail.contains_pattern(pat));
                if !is_running {
                    state.observed_exit = true;
                }
                (is_running, has_match)
            };
            if !is_running {
                break (has_match, false, true);
            }
            if has_match {
                break (true, false, false);
            }
            tokio::select! {
                biased;
                () = wait_cancelled(cancel) => return Ok(None),
                changed = rx.changed() => {
                    if changed.is_err() {
                        let mut state = lock(&entry.state);
                        let is_running = matches!(state.status, JobStatus::Running);
                        if !is_running {
                            state.observed_exit = true;
                        }
                        let has_match = parsed
                            .until_output
                            .as_deref()
                            .is_some_and(|pat| state.tail.contains_pattern(pat));
                        break (has_match, false, !is_running);
                    }
                }
                () = &mut deadline => {
                    let mut state = lock(&entry.state);
                    let is_running = matches!(state.status, JobStatus::Running);
                    if !is_running {
                        state.observed_exit = true;
                    }
                    let has_match = parsed
                        .until_output
                        .as_deref()
                        .is_some_and(|pat| state.tail.contains_pattern(pat));
                    break (has_match, !has_match && is_running, !is_running);
                }
            }
        };

        if observed_exit {
            self.remove_pending_wake(addr, &entry.job_id);
        }

        let view = entry.view();
        Ok(Some(ToolOutput::ok(
            serde_json::to_string(&json!({
                "job_id": view.job_id,
                "status": view.status,
                "matched": matched,
                "timed_out": timed_out,
                "tail_lines": view.tail_lines,
            }))
            .unwrap_or_default(),
        )))
    }

    /// Executes `job_stop` for a job owned by the current session.
    pub(super) async fn tool_job_stop(
        &self,
        addr: &SessionAddr,
        args: &Value,
    ) -> Result<ToolOutput, KernelError> {
        let parsed = match JobStopArgs::parse(args) {
            Ok(parsed) => parsed,
            Err(msg) => return Ok(ToolOutput::error(msg)),
        };
        match self.stop_job(&addr.session, &parsed.job_id).await {
            Ok(view) => Ok(ToolOutput::ok(
                serde_json::to_string(&json!({
                    "job_id": view.job_id,
                    "status": view.status,
                    "tail_lines": view.tail_lines,
                }))
                .unwrap_or_default(),
            )),
            Err(KernelError::NotFound(msg)) => Ok(ToolOutput::error(msg)),
            Err(err) => Err(err),
        }
    }

    /// Stops one background job of session `uid` (idempotent).
    pub async fn stop_job(&self, uid: &str, job_id: &str) -> Result<JobView, KernelError> {
        let session = self.with_db(|conn| tree::session(conn, uid))?;
        let live = lock(&self.inner.jobs.entries)
            .get(job_id)
            .filter(|entry| entry.session_id == session.id)
            .cloned();
        if let Some(entry) = live {
            let addr = SessionAddr {
                session: entry.session_uid.clone(),
                branch: entry.branch_id.clone(),
            };
            self.remove_pending_wake(&addr, &entry.job_id);
            let notified = entry.reaped_notify.notified();
            entry.request_stop();
            if !lock(&entry.state).reaped {
                let _ = tokio::time::timeout(STOP_REAP_GRACE, notified).await;
            }
            return Ok(entry.view());
        }
        // Check persisted job row (idempotent when already stopped/exited/lost).
        let stored = self.with_db(|conn| {
            conn.query_row(
                "SELECT job_id, branch_id, call_node_id, command, status, exit_code, started_ms, ended_ms, tail_json
                 FROM background_job
                 WHERE job_id = ?1 AND session_id = ?2",
                params![job_id, session.id],
                job_view_from_row,
            )
            .optional()
            .map_err(KernelError::from)
        })?;
        stored.ok_or_else(|| KernelError::NotFound(format!("background job {job_id}")))
    }

    /// Stops all live background jobs of session `uid` concurrently (idempotent).
    pub async fn stop_all_jobs(&self, uid: &str) -> Result<Vec<JobView>, KernelError> {
        let session = self.with_db(|conn| tree::session(conn, uid))?;
        let job_ids: Vec<String> = {
            let entries = lock(&self.inner.jobs.entries);
            entries
                .values()
                .filter(|entry| entry.session_id == session.id)
                .map(|entry| entry.job_id.clone())
                .collect()
        };
        let futures = job_ids
            .into_iter()
            .map(|job_id| async move { self.stop_job(uid, &job_id).await.ok() });
        let results = futures_util::future::join_all(futures).await;
        Ok(results.into_iter().flatten().collect())
    }

    /// Cleans up the closed turn's jobs without touching a newer turn of the session.
    pub(super) async fn stop_run_jobs(&self, addr: &SessionAddr, start: &RunStart) -> bool {
        let jobs: Vec<String> = lock(&self.inner.jobs.entries).values()
            .filter(|entry| entry.session_id == start.session_id && entry.run_id == start.run_id)
            .map(|entry| entry.job_id.clone()).collect();
        let stopped = !jobs.is_empty();
        let _ = futures_util::future::join_all(jobs.iter().map(|job| self.stop_job(&addr.session, job))).await;
        stopped
    }

    /// Synchronously stops all live background jobs of session `uid` (used by archive and worktree
    /// removal paths). Marks `stop_requested = true`, sends `SIGKILL` to `pgid > 1`, updates DB
    /// to `stopped`, and emits `JobUpdated`.
    pub(super) fn stop_all_jobs_sync(&self, uid: &str) {
        let entries: Vec<Arc<JobEntry>> = {
            let mut map = lock(&self.inner.jobs.entries);
            let ids: Vec<String> = map
                .values()
                .filter(|entry| entry.session_uid == uid && !lock(&entry.state).reaped)
                .map(|entry| entry.job_id.clone())
                .collect();
            ids.into_iter().filter_map(|id| map.remove(&id)).collect()
        };
        if entries.is_empty() {
            return;
        }
        let now = db::now_ms();
        let mut updates = Vec::with_capacity(entries.len());
        for entry in entries {
            let addr = SessionAddr {
                session: entry.session_uid.clone(),
                branch: entry.branch_id.clone(),
            };
            self.remove_pending_wake(&addr, &entry.job_id);
            entry.request_stop();
            let (persisted_tail, view) = {
                let mut state = lock(&entry.state);
                state.status = JobStatus::Stopped;
                state.ended_ms = Some(now);
                let persisted_tail = state.tail.persisted_lines();
                let view = JobView {
                    job_id: entry.job_id.clone(),
                    branch_id: entry.branch_id.clone(),
                    call_node_id: entry.call_node_id,
                    command: entry.command.clone(),
                    status: JobStatus::Stopped,
                    started_ms: entry.started_ms,
                    ended_ms: Some(now),
                    tail_lines: persisted_tail.clone(),
                };
                (persisted_tail, view)
            };
            let next = entry.changed.borrow().wrapping_add(1);
            let _ = entry.changed.send(next);
            updates.push((entry, persisted_tail, view));
        }
        let persisted = self.write(|tx| {
            let mut envs = Vec::new();
            for (entry, persisted_tail, view) in updates {
                let tail_json =
                    serde_json::to_string(&persisted_tail).unwrap_or_else(|_| "[]".to_owned());
                let changed = tx.execute(
                    "UPDATE background_job
                     SET status = 'stopped', exit_code = NULL, ended_ms = ?2, tail_json = ?3
                     WHERE job_id = ?1 AND status = 'running'",
                    params![entry.job_id, now, tail_json],
                )?;
                if changed > 0 {
                    let addr = SessionAddr {
                        session: entry.session_uid.clone(),
                        branch: entry.branch_id.clone(),
                    };
                    envs.push(tree::log(
                        tx,
                        entry.session_id,
                        None,
                        &addr,
                        None,
                        ServerEvent::JobUpdated {
                            session_uid: entry.session_uid.clone(),
                            branch_id: entry.branch_id.clone(),
                            job: view,
                        },
                    )?);
                }
            }
            Ok(envs)
        });
        if let Ok(envs) = persisted {
            self.emit(envs);
        }
    }

    fn remove_pending_wake(&self, addr: &SessionAddr, job_id: &str) {
        let mut wakes = lock(&self.inner.jobs.pending_wakes);
        if let Some(queue) = wakes.get_mut(addr) {
            queue.retain(|item| item.meta.job_id != job_id);
            if queue.is_empty() {
                wakes.remove(addr);
            }
        }
    }

    /// Drops all queued job wakeups for `addr` (used when a run ends via Cancel, Fence, or Error).
    pub(super) fn clear_pending_job_wakes(&self, addr: &SessionAddr) {
        lock(&self.inner.jobs.pending_wakes).remove(addr);
    }

    /// Commits one or more `NodeKind::User` wake inputs with `node.meta.job_wake` in a single turn
    /// if the branch is idle, or queues them for when the active run finishes.
    fn deliver_job_wakes(&self, addr: SessionAddr, wakes: Vec<PendingWake>) {
        if wakes.is_empty() {
            return;
        }
        let opened = self.write(|tx| {
            let Ok(s) = tree::session(tx, &addr.session) else {
                return Ok((Vec::new(), None));
            };
            if s.archived || team::admit_write(tx, s.id).is_err() {
                return Ok((Vec::new(), None));
            }
            if self.plan_mode(tx, s.id)? {
                return Ok((Vec::new(), None));
            }
            if super::active_run(tx, s.id, &addr.branch)?.is_some() {
                let mut queue = lock(&self.inner.jobs.pending_wakes);
                let branch_q = queue.entry(addr.clone()).or_default();
                for wake in wakes {
                    if !branch_q
                        .iter()
                        .any(|existing| existing.meta.job_id == wake.meta.job_id)
                    {
                        branch_q.push_back(wake);
                    }
                }
                return Ok((Vec::new(), None));
            }
            let Ok(b) = tree::branch(tx, s.id, &addr) else {
                return Ok((Vec::new(), None));
            };
            let path = tree::path(tx, &addr.session, b.head)?;
            // Count consecutive trailing wake turns without an intervening human turn. Adjacent
            // `User(job_wake)` nodes committed in the same batched turn count as one wake turn.
            let mut consecutive_wake_turns = 0usize;
            let mut in_wake_turn = false;
            for node in path.iter().rev() {
                if node.kind == NodeKind::User {
                    if node.meta.as_ref().and_then(|m| m.get("job_wake")).is_some() {
                        if !in_wake_turn {
                            consecutive_wake_turns += 1;
                            in_wake_turn = true;
                        }
                    } else {
                        break;
                    }
                } else {
                    in_wake_turn = false;
                }
            }
            if consecutive_wake_turns >= MAX_CONSECUTIVE_JOB_WAKES {
                return Ok((Vec::new(), None));
            }
            // Drop stale wakes whose launching tool call is no longer on the branch path.
            let valid: Vec<PendingWake> = wakes
                .into_iter()
                .filter(|wake| path.iter().any(|node| node.id == wake.meta.call_node_id))
                .collect();
            if valid.is_empty() {
                return Ok((Vec::new(), None));
            }
            let mut inputs = Vec::with_capacity(valid.len());
            let mut attachments = Vec::with_capacity(valid.len());
            for wake in valid {
                let body = format_wake_body(&wake.meta, &wake.tail_summary);
                let meta = json!({ "job_wake": wake.meta });
                attachments.push(vec![ContentPart::Text { text: body.clone() }]);
                inputs.push((NodeKind::User, None, None, None, body, Some(meta)));
            }
            let mut envs = Vec::new();
            let (start, _, _) = self.open_turn_in_tx(
                tx,
                &s,
                &addr,
                &b,
                inputs,
                &attachments,
                None,
                None,
                true,
                &mut envs,
            )?;
            Ok((envs, Some(start)))
        });
        if let Ok((envs, start)) = opened {
            self.emit(envs);
            if let Some(start) = start {
                self.start_driver(addr, start);
            }
        }
    }

    /// Drains all queued job wakeups for `addr` and delivers them in a single turn.
    pub(super) fn drain_pending_job_wake(&self, addr: &SessionAddr) {
        let queued: Vec<PendingWake> = {
            let mut wakes = lock(&self.inner.jobs.pending_wakes);
            wakes
                .remove(addr)
                .map(|q| q.into_iter().collect())
                .unwrap_or_default()
        };
        if !queued.is_empty() {
            self.deliver_job_wakes(addr.clone(), queued);
        }
    }
}

async fn wait_cancelled(rx: &mut watch::Receiver<bool>) {
    loop {
        if *rx.borrow_and_update() {
            return;
        }
        if rx.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtin::{self, guard::PermissionMode};
    use crate::ext::BoxFuture;
    use crate::kernel::HostInjection;
    use crate::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};

    struct IdleModel;

    impl Model for IdleModel {
        fn family(&self) -> &str {
            "idle"
        }

        fn complete<'a>(
            &'a self,
            _: ModelRequest,
            _: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            Box::pin(async { Ok(ModelTurn::default()) })
        }
    }

    #[tokio::test]
    async fn queued_mail_preserves_jobs_and_retirement_reclaims_them() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir(&workspace).unwrap();
        let kernel = builtin::start_kernel(
            dir.path().join("data"), Arc::new(IdleModel), PermissionMode::Ask, None,
        ).unwrap();
        let lead = kernel.open(workspace.clone(), HostInjection::default()).await.unwrap();
        let member = kernel.open(workspace, HostInjection::default()).await.unwrap();
        let (session_id, call_node_id, run_id) = kernel.write(|tx| {
            let lead = tree::session(tx, &lead.session)?.id;
            let member = tree::session(tx, &member.session)?.id;
            tx.execute("INSERT INTO team (id, lead_session_id, preset, budget)
                VALUES (1, ?1, 'workspace_write', '{}')", [lead])?;
            tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [lead])?;
            tx.execute("INSERT INTO node (session_id, kind, body, created_ms)
                VALUES (?1, 'tool_call', '', 0)", [lead])?;
            let start = tx.last_insert_rowid();
            tx.execute("INSERT INTO member (session_id, team_id, started_by, source_node)
                VALUES (?1, 1, ?2, ?3)", params![member, lead, start])?;
            tx.execute("INSERT INTO node (session_id, kind, body, created_ms)
                VALUES (?1, 'tool_call', '', 0)", [member])?;
            let call = tx.last_insert_rowid();
            tx.execute("INSERT INTO background_job
                (job_id, session_id, branch_id, call_node_id, owner, command, status, started_ms, tail_json)
                VALUES ('job_fixture', ?1, 'main', ?2, ?3, 'fixture', 'running', 0, '[]')",
                params![member, call, kernel.owner()])?;
            tx.execute(
                "INSERT INTO run (session_id, branch_id, owner, epoch, status, updated_ms, lock_protocol)
                 VALUES (?1, 'main', ?2, 1, 'running', 0, ?3)",
                params![member, kernel.owner(), db::WRITE_LOCK_PROTOCOL],
            )?;
            let run_id = tx.last_insert_rowid();
            tx.execute(
                "INSERT INTO message (sender_scope, op, body, target, created_ms)
                 VALUES ('person:1', 'queued', 'queued input', 'member', 0)", [],
            )?;
            let message = tx.last_insert_rowid();
            tx.execute("INSERT INTO delivery (message_id, recipient, status)
                        VALUES (?1, ?2, 'delivered')", params![message, member])?;
            Ok((member, call, run_id))
        }).unwrap();

        let entry = Arc::new(JobEntry {
            job_id: "job_fixture".to_owned(),
            session_id,
            run_id,
            session_uid: member.session.clone(),
            branch_id: "main".to_owned(),
            call_node_id,
            command: "fixture".to_owned(),
            started_ms: 0,
            pgid: None,
            state: Mutex::new(JobMutableState {
                status: JobStatus::Running,
                ended_ms: None,
                tail: TailBuffer::default(),
                stop_requested: false,
                observed_exit: false,
                reaped: false,
            }),
            changed: watch::channel(0).0,
            reaped_notify: Arc::new(Notify::new()),
        });
        lock(&kernel.inner.jobs.entries).insert(entry.job_id.clone(), entry.clone());

        let start = RunStart {
            run_id, epoch: 1, session_id,
            workspace: dir.path().join("workspace"),
            selection: None, interactive: false, inherited_guards: Vec::new(), max_model_calls: None,
        };
        assert!(matches!(
            kernel.finish_if_idle(&member, &start, None, true).unwrap(),
            super::super::driver::IdleFinish::Busy
        ));
        assert!(!lock(&entry.state).stop_requested);
        kernel.write(|tx| {
            tx.execute("UPDATE run SET status = 'done' WHERE id = ?1", [run_id])?;
            Ok(())
        }).unwrap();
        kernel.retire_team_member(1, &member.session, false).await.unwrap();
        assert!(lock(&entry.state).stop_requested);
        assert!(lock(&kernel.inner.jobs.entries).is_empty());
        let jobs = kernel.with_db(|conn| kernel.session_jobs(conn, session_id)).unwrap();
        assert_eq!(jobs[0].status, JobStatus::Stopped);
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread")]
    async fn job_wait_reads_final_state_while_reaper_persists() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir(&workspace).unwrap();
        let gate = workspace.join("exit.gate");
        assert!(std::process::Command::new("mkfifo").arg(&gate).status().unwrap().success());
        let kernel = builtin::start_kernel(
            dir.path().join("data"), Arc::new(IdleModel), PermissionMode::Ask, None,
        ).unwrap();
        let addr = kernel.open(workspace.clone(), HostInjection::default()).await.unwrap();
        let (session_id, call_node, run_id) = kernel.write(|tx| {
            let session = tree::session(tx, &addr.session)?.id;
            tx.execute("INSERT INTO node (session_id, kind, body, created_ms)
                VALUES (?1, 'tool_call', '', 0)", [session])?;
            let call = tx.last_insert_rowid();
            tx.execute(
                "INSERT INTO run (session_id, branch_id, owner, epoch, status, updated_ms, lock_protocol)
                 VALUES (?1, 'main', ?2, 1, 'running', 0, ?3)",
                params![session, kernel.owner(), db::WRITE_LOCK_PROTOCOL],
            )?;
            Ok((session, call, tx.last_insert_rowid()))
        }).unwrap();
        let start = RunStart {
            run_id, epoch: 1, session_id,
            workspace: workspace.clone(),
            selection: None, interactive: false, inherited_guards: Vec::new(), max_model_calls: None,
        };
        let ctx = ToolCtx { workspace: workspace.clone(), run: crate::sandbox::RunPolicy::HOST };
        let command = format!("cat '{}' > /dev/null; printf ready", gate.display());
        let started = kernel
            .tool_job_start(&addr, &start, call_node, &json!({"command": command}), &ctx, None)
            .await
            .unwrap();
        assert!(!started.is_error, "{}", started.content);
        let job_id = serde_json::from_str::<Value>(&started.content).unwrap()["job_id"]
            .as_str().unwrap().to_owned();
        let entry = lock(&kernel.inner.jobs.entries).get(&job_id).cloned().unwrap();
        let mut changed = entry.changed.subscribe();
        let persisted = entry.reaped_notify.notified();

        // Hold the database so the reaper stops inside its final write.
        let (locked_tx, locked_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let holder = {
            let kernel = kernel.clone();
            std::thread::spawn(move || {
                let _db = lock(&kernel.inner.db);
                locked_tx.send(()).unwrap();
                release_rx.recv().unwrap();
            })
        };
        locked_rx.recv().unwrap();
        drop(std::fs::OpenOptions::new().write(true).open(&gate).unwrap());
        while !lock(&entry.state).reaped {
            changed.changed().await.unwrap();
        }

        assert!(lock(&kernel.inner.jobs.entries).contains_key(&job_id));
        let (_cancel_tx, mut cancel) = watch::channel(false);
        let waited = kernel
            .tool_job_wait(&addr, &start, &json!({"job_id": job_id}), &mut cancel)
            .await
            .unwrap()
            .unwrap();
        let waited: Value = serde_json::from_str(&waited.content).unwrap();
        assert_eq!(waited["status"], json!({"state": "exited", "exit_code": 0}));
        assert_eq!(waited["tail_lines"], json!(["ready"]));

        release_tx.send(()).unwrap();
        holder.join().unwrap();
        persisted.await;
        assert!(!lock(&kernel.inner.jobs.entries).contains_key(&job_id));
        let jobs = kernel.with_db(|conn| kernel.session_jobs(conn, session_id)).unwrap();
        assert_eq!(jobs[0].status, JobStatus::Exited { exit_code: Some(0) });
        assert_eq!(jobs[0].tail_lines, vec!["ready".to_owned()]);
    }
}
