//! Managed background job lifecycle, bounded output ring buffers, and exit wakeups.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::{Engine, engine::general_purpose::STANDARD};
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};
use tokio::sync::{Notify, watch};
use vf_harness_proto::events::{ActivePluginTask, ContentPart, Envelope, PluginTaskOrigin, PluginViewPatch, RunProgressStage, ServerEvent};
use vf_harness_proto::ext::{SandboxMode, SandboxPolicy};
use vf_harness_proto::jobs::{BackendProgress, JobStatus, JobView, JobWakeMeta};
use vf_harness_proto::tree::{NodeKind, SessionAddr};

use crate::builtin::job_tools::{JobStartArgs, JobStopArgs, JobWaitArgs};
use crate::builtin::tools::{
    CREDENTIAL_ENV, CoalescingSink, OutputSink, PROCESS_GROUP_GRACE, kill_process_group,
    stream_pipe, terminate_process_group,
};
use crate::ext::{ToolCtx, ToolOutput};
use crate::sandbox::{SandboxBackend, default_backend, effective_run_policy, prepare_command};

use super::driver::RunStart;
use super::model::Progress;
use super::{BusEvent, KernelError, SessionKernel, db, lock, normalized_workspace, team, tree};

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

/// Returns the identity only for our UID's leader of this process group.
#[cfg(target_os = "linux")]
fn process_start_id(pgid: u32) -> Option<String> {
    use std::io::Read as _;
    use std::os::unix::fs::MetadataExt as _;

    if pgid <= 1 {
        return None;
    }
    let mut file = std::fs::File::open(format!("/proc/{pgid}/stat")).ok()?;
    // SAFETY: geteuid reads this process's effective UID.
    if file.metadata().ok()?.uid() != unsafe { libc::geteuid() } {
        return None;
    }
    let mut stat = String::new();
    file.read_to_string(&mut stat).ok()?;
    // The command name can contain spaces and closing parentheses. Field 3 follows its last one.
    let mut fields = stat.rsplit_once(')')?.1.split_ascii_whitespace();
    fields.next()?;
    fields.next()?;
    if fields.next()?.parse::<u32>().ok()? != pgid {
        return None;
    }
    let ticks = fields.nth(16)?.parse::<u64>().ok()?;
    let boot = std::fs::read_to_string("/proc/sys/kernel/random/boot_id").ok()?;
    Some(format!("{}:{ticks}", boot.trim()))
}

#[cfg(target_os = "macos")]
fn process_start_id(pgid: u32) -> Option<String> {
    let pid = i32::try_from(pgid).ok().filter(|&id| id > 1)?;
    // SAFETY: proc_pidinfo fills this buffer on success. Read it only after an exact size match.
    let mut info = std::mem::MaybeUninit::<libc::proc_bsdinfo>::uninit();
    let size = std::mem::size_of::<libc::proc_bsdinfo>() as libc::c_int;
    let len = unsafe {
        libc::proc_pidinfo(pid, libc::PROC_PIDTBSDINFO, 0, info.as_mut_ptr().cast(), size)
    };
    if len != size {
        return None;
    }
    let info = unsafe { info.assume_init() };
    // SAFETY: geteuid reads this process's effective UID.
    if info.pbi_pid != pgid || info.pbi_pgid != pgid || info.pbi_uid != unsafe { libc::geteuid() }
    {
        return None;
    }
    Some(format!("{}:{}", info.pbi_start_tvsec, info.pbi_start_tvusec))
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn process_start_id(_pgid: u32) -> Option<String> {
    None
}

#[cfg(unix)]
fn signal_orphan(pgid: u32, start_id: &str, signal: libc::c_int) -> bool {
    process_start_id(pgid).as_deref() == Some(start_id)
        && crate::builtin::tools::signal_process_group(pgid, signal)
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
    graceful_stop: tokio_util::sync::CancellationToken,
}

impl JobEntry {
    fn view(&self) -> JobView {
        self.view_with_state(&lock(&self.state))
    }

    fn view_with_state(&self, state: &JobMutableState) -> JobView {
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

    fn request_graceful_stop(&self) {
        let mut state = lock(&self.state);
        if !state.reaped {
            state.stop_requested = true;
            state.observed_exit = true;
            self.graceful_stop.cancel();
        }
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

impl JobManager {
    fn finish(&self, addr: &SessionAddr, entry: &JobEntry, tail_summary: Vec<String>) -> bool {
        // Publish the wake before a waiter can fall back to the stored exit. A waiter
        // with a live entry can either mark the exit observed or remove the queued wake.
        let mut entries = lock(&self.entries);
        let state = lock(&entry.state);
        if entries.remove(&entry.job_id).is_none() || state.observed_exit {
            return false;
        }
        let JobStatus::Exited { exit_code } = state.status else {
            return false;
        };
        let reason = match exit_code {
            Some(code) => format!("exited {code}"),
            None => "terminated by signal".to_owned(),
        };
        lock(&self.pending_wakes).entry(addr.clone()).or_default().push_back(PendingWake {
            meta: JobWakeMeta {
                job_id: entry.job_id.clone(),
                call_node_id: entry.call_node_id,
                command: entry.command.clone(),
                reason,
            },
            tail_summary,
        });
        true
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
        self.inner.bus.sessions.send(addr.session.as_str(), || BusEvent::Envelope {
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
    pub(super) fn recover_lost_jobs_of(&self, owner: &str) -> Result<usize, KernelError> {
        let now = db::now_ms();
        let rows = self.with_db(|conn| {
            let mut stmt = conn.prepare(
                "SELECT j.job_id, j.session_id, s.uid, j.branch_id, j.call_node_id,
                        j.command, j.started_ms, j.tail_json, j.pgid, j.proc_start_id
                 FROM background_job j
                 JOIN session s ON s.id = j.session_id
                 WHERE j.status = 'running' AND j.owner = ?1",
            )?;
            Ok(stmt
                .query_map([owner], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, i64>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                        row.get::<_, i64>(4)?,
                        row.get::<_, String>(5)?,
                        row.get::<_, i64>(6)?,
                        row.get::<_, String>(7)?,
                        row.get::<_, Option<i64>>(8)?.and_then(|id| u32::try_from(id).ok()),
                        row.get::<_, Option<String>>(9)?,
                    ))
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?)
        })?;
        if rows.is_empty() {
            return Ok(0);
        }
        #[cfg(unix)]
        {
            let signalled: Vec<_> = rows.iter().filter_map(|row| {
                let (pgid, start_id) = (row.8?, row.9.as_deref()?);
                signal_orphan(pgid, start_id, libc::SIGTERM).then_some((pgid, start_id))
            }).collect();
            if !signalled.is_empty() {
                std::thread::sleep(PROCESS_GROUP_GRACE);
                for (pgid, start_id) in signalled {
                    signal_orphan(pgid, start_id, libc::SIGKILL);
                }
            }
        }
        let (count, envs) = self.write(|tx| {
            let mut envs = Vec::new();
            let mut swept = 0usize;
            for (job_id, session_id, session_uid, branch_id, call_node_id, command,
                 started_ms, tail_json, _, _) in rows
            {
                if tx.execute(
                    "UPDATE background_job
                     SET status = 'lost', ended_ms = COALESCE(ended_ms, ?2)
                     WHERE job_id = ?1 AND status = 'running' AND owner = ?3",
                    params![job_id, now, owner],
                )? == 0 { continue; }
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
                 SELECT 'image-' || b.call_node_id,r.branch_id,b.call_node_id,json_extract(n.meta_json,'$.tool'),'running',NULL,b.started_ms,NULL,'[]'
                 FROM backend_task b JOIN run r ON r.id=b.run_id JOIN node n ON n.id=b.call_node_id WHERE r.session_id=?1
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
            let root = normalized_workspace(Path::new(&raw))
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
        .and_then(|prepared| prepared.into_command_with_env(ctx.caller_env.as_deref()))
        {
            Ok(cmd) => cmd,
            Err(err) => return Ok(ToolOutput::error(format!("prepare background job: {err}"))),
        };
        let (mut child, pgid, start_id, entry, job_id) = {
            let mut entries = lock(&self.inner.jobs.entries);
            if self.inner.shutdown_token.is_cancelled() {
                return Ok(ToolOutput::error("the session kernel is shutting down"));
            }
            if entries.values().filter(|entry| entry.session_id == start.session_id).count()
                >= MAX_JOBS_PER_SESSION
            {
                return Ok(ToolOutput::error(format!(
                    "job_limit_reached: at most {MAX_JOBS_PER_SESSION} background jobs may run per session"
                )));
            }
            let child = match cmd.spawn() {
                Ok(child) => child,
                Err(err) => return Ok(ToolOutput::error(format!("spawn background job: {err}"))),
            };
            drop(cmd);

            let pgid = child.id();
            let start_id = pgid.and_then(process_start_id);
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
                graceful_stop: tokio_util::sync::CancellationToken::new(),
            });
            entries.insert(job_id.clone(), entry.clone());
            (child, pgid, start_id, entry, job_id)
        };

        let initial_view = entry.view();
        let owner = self.owner().to_owned();
        let persisted = self.write(|tx| {
            tx.execute(
                "INSERT INTO background_job
                 (job_id, session_id, branch_id, call_node_id, owner, command, status, exit_code, started_ms, ended_ms, tail_json, pgid, proc_start_id)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'running', NULL, ?7, NULL, '[]', ?8, ?9)",
                params![
                    job_id,
                    start.session_id,
                    addr.branch,
                    call_node,
                    owner,
                    parsed.command,
                    entry.started_ms,
                    pgid,
                    start_id,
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
                entry.request_stop();
                let _ = child.wait().await;
                lock(&entry.state).reaped = true;
                lock(&self.inner.jobs.entries).remove(&job_id);
                entry.reaped_notify.notify_waiters();
                return Err(err);
            }
        }

        // Spawn background output reader + reaper holding a Weak<Inner> so dropping SessionKernel
        // drops Inner -> JobManager::drop -> kills all live job process groups.
        let weak_inner = Arc::downgrade(&self.inner);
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
                    inner.bus.sessions.send(emit_uid.as_str(), || BusEvent::Envelope {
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

            let (status, escalated) = tokio::select! {
                biased;
                _ = task_entry.graceful_stop.cancelled() => {
                    if let Some(pgid) = task_entry.pgid {
                        terminate_process_group(pgid, PROCESS_GROUP_GRACE).await;
                    }
                    let _ = child.start_kill();
                    (child.wait().await, true)
                }
                status = child.wait() => (status, false),
            };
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
            if !escalated && let Some(pgid) = task_entry.pgid
            {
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
                    capabilities: super::HostCapabilities::BACKGROUND_WAKE,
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
                let queued = kernel.inner.jobs.finish(&task_addr, &task_entry, wake_summary);
                if let Ok(envs) = updated {
                    kernel.emit(envs);
                }
                task_entry.reaped_notify.notify_waiters();

                if queued {
                    kernel.drain_pending_job_wake(&task_addr);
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
            let job_addr = SessionAddr { session: addr.session.clone(), branch: view.branch_id.clone() };
            self.remove_pending_wake(&job_addr, &view.job_id);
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
                backend_stage: None,
                queue_position: None,
            }),
        );

        let mut rx = entry.changed.subscribe();
        let deadline = tokio::time::sleep(Duration::from_millis(timeout_ms));
        tokio::pin!(deadline);

        let mut timed_out = false;
        let (view, matched) = loop {
            {
                let mut state = lock(&entry.state);
                let exited = !matches!(state.status, JobStatus::Running);
                let matched = parsed.until_output.as_deref()
                    .is_some_and(|pat| state.tail.contains_pattern(pat));
                if exited || matched || timed_out {
                    state.observed_exit |= exited;
                    timed_out = timed_out && !exited && !matched;
                    break (entry.view_with_state(&state), matched);
                }
            }
            tokio::select! {
                biased;
                () = wait_cancelled(cancel) => return Ok(None),
                // The sender belongs to `entry`, which stays live throughout the wait.
                _ = rx.changed() => (),
                () = &mut deadline => timed_out = true,
            }
        };

        if !matches!(view.status, JobStatus::Running) {
            let job_addr = SessionAddr { session: addr.session.clone(), branch: view.branch_id.clone() };
            self.remove_pending_wake(&job_addr, &view.job_id);
        }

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

    pub(super) async fn shutdown_jobs(&self) {
        let entries: Vec<_> = lock(&self.inner.jobs.entries).values().cloned().collect();
        for entry in &entries {
            entry.request_graceful_stop();
        }
        for entry in entries {
            let notified = entry.reaped_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let pending = lock(&self.inner.jobs.entries).contains_key(&entry.job_id);
            if pending {
                notified.await;
            }
        }
    }

    /// Stops one background job of session `uid` (idempotent).
    pub async fn stop_job(&self, uid: &str, job_id: &str) -> Result<JobView, KernelError> {
        let session = self.with_db(|conn| tree::session(conn, uid))?;
        if let Some(call) = job_id.strip_prefix("image-").and_then(|id| id.parse::<i64>().ok()) {
            return self.write(|tx| {
                let job = self.session_jobs(tx, session.id)?.into_iter().find(|job| job.job_id == job_id)
                    .ok_or_else(|| KernelError::NotFound(format!("image task {job_id}")))?;
                tx.execute("UPDATE backend_task SET cancel=1 WHERE call_node_id=?1", [call])?;
                Ok(job)
            });
        }
        let live = lock(&self.inner.jobs.entries)
            .get(job_id)
            .filter(|entry| entry.session_id == session.id)
            .cloned();
        if let Some(entry) = live {
            let addr = SessionAddr {
                session: entry.session_uid.clone(),
                branch: entry.branch_id.clone(),
            };
            let notified = entry.reaped_notify.notified();
            if self.inner.shutdown_token.is_cancelled() {
                entry.request_graceful_stop();
            } else {
                entry.request_stop();
            }
            self.remove_pending_wake(&addr, &entry.job_id);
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
        let task_ids = self.with_db(|conn| Ok(self.session_jobs(conn, session.id)?.into_iter()
            .filter(|job| job.job_id.starts_with("image-")).map(|job| job.job_id).collect::<Vec<_>>()))?;
        let futures = job_ids
            .into_iter().chain(task_ids)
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

    /// Queues the wake of a job that exited after the call `call_node_id` started it.
    #[cfg(test)]
    pub(in crate::kernel) fn queue_job_wake(&self, addr: &SessionAddr, call_node_id: i64) {
        let meta = JobWakeMeta {
            job_id: "job_fixture".into(),
            call_node_id,
            command: "fixture".into(),
            reason: "exited 0".into(),
        };
        let wake = PendingWake { meta, tail_summary: Vec::new() };
        lock(&self.inner.jobs.pending_wakes).entry(addr.clone()).or_default().push_back(wake);
    }

    /// Commits queued job wake inputs in a single turn once the branch is idle.
    pub(super) fn drain_pending_job_wake(&self, addr: &SessionAddr) {
        if !lock(&self.inner.jobs.pending_wakes).contains_key(addr) {
            return;
        }
        let opened = self.write(|tx| {
            let Ok(s) = tree::session(tx, &addr.session) else {
                self.clear_pending_job_wakes(addr);
                return Ok((Vec::new(), None));
            };
            if s.archived || team::run_policy(tx, s.id)?.is_some_and(|preset| preset.access == SandboxMode::ReadOnly)
                || tx.query_row("SELECT EXISTS (SELECT 1 FROM member WHERE session_id = ?1 AND status = 'exited')",
                    [s.id], |row| row.get::<_, bool>(0))?
                || self.plan_mode(tx, s.id)?
            {
                self.clear_pending_job_wakes(addr);
                return Ok((Vec::new(), None));
            }
            // Keep the queue visible to job_wait while any run can consume it.
            if super::active_run(tx, s.id, &addr.branch)?.is_some() {
                return Ok((Vec::new(), None));
            }
            let Some(wakes) = lock(&self.inner.jobs.pending_wakes).remove(addr) else {
                return Ok((Vec::new(), None));
            };
            let Ok(b) = tree::branch(tx, s.id, addr) else {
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
                addr,
                &b,
                inputs,
                &attachments,
                None,
                None,
                super::HostCapabilities::BACKGROUND_WAKE,
                true,
                &mut envs,
            )?;
            if addr.branch == "main" && team::member_for(tx, s.id)?.is_some() {
                team::mail::acknowledge_closed_recipients(
                    Some(self), tx, Some(s.id), None, team::mail::AckMode::Sweep, &mut envs,
                )?;
                team::mail::adopt_in_tx(tx, addr, &start, &mut envs)?;
            }
            Ok((envs, Some(start)))
        });
        if let Ok((envs, start)) = opened {
            self.emit(envs);
            if let Some(start) = start {
                self.start_driver(addr.clone(), start);
            }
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
            graceful_stop: tokio_util::sync::CancellationToken::new(),
        });
        lock(&kernel.inner.jobs.entries).insert(entry.job_id.clone(), entry.clone());

        let start = RunStart {
            run_id, epoch: 1, session_id, turn_key: None,
            workspace: dir.path().join("workspace"),
            selection: None, capabilities: super::super::HostCapabilities::HEADLESS_CLI, caller_env: None, inherited_guards: Vec::new(), max_model_calls: None,
        };
        assert!(matches!(
            kernel.finish_if_idle(&member, &start, None, true).await.unwrap(),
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

    #[tokio::test]
    async fn team_job_exit_wakes_a_writable_member_that_can_start_another_job() {
        use std::sync::atomic::AtomicBool;
        use crate::kernel::model::ToolCallReq;
        use vf_harness_proto::events::RunPhase;
        struct Restart(AtomicBool);
        impl Model for Restart {
            fn family(&self) -> &str { "fixture" }
            fn complete<'a>(&'a self, _: ModelRequest, _: &'a (dyn Fn(Delta) + Send + Sync))
                -> BoxFuture<'a, Result<ModelTurn, ModelError>>
            {
                Box::pin(async {
                    if self.0.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        return Ok(ModelTurn::default());
                    }
                    Ok(ModelTurn {
                        tool_calls: vec![ToolCallReq {
                            call_id: "restart".into(), name: "job_start".into(),
                            args: json!({"command":"printf fixture"}), thought: None,
                        }],
                        ..ModelTurn::default()
                    })
                })
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir(&workspace).unwrap();
        let kernel = builtin::start_kernel(
            dir.path().join("data"), Arc::new(Restart(AtomicBool::new(false))), PermissionMode::Ask, None,
        ).unwrap();
        let addr = kernel.open(workspace, HostInjection::default()).await.unwrap();
        let call_node_id = kernel.write(|tx| {
            let session = tree::session(tx, &addr.session)?.id;
            tx.execute("INSERT INTO team (id, lead_session_id, preset, budget)
                VALUES (1, ?1, 'workspace_write', '{}')", [session])?;
            tx.execute("INSERT INTO member (session_id, team_id) VALUES (?1, 1)", [session])?;
            tx.execute("INSERT INTO node (session_id, kind, body, call_id, meta_json, created_ms)
                VALUES (?1, 'tool_call', '', 'previous-job', '{\"tool\":\"job_start\",\"args\":{}}', 0)", [session])?;
            let call = tx.last_insert_rowid();
            tx.execute("UPDATE branch SET head_node_id = ?1 WHERE session_id = ?2", params![call, session])?;
            Ok(call)
        }).unwrap();
        let mut stream = kernel.subscribe(&addr, crate::kernel::Cursor::Live).unwrap();
        lock(&kernel.inner.jobs.pending_wakes).entry(addr.clone()).or_default().push_back(PendingWake {
            meta: JobWakeMeta {
                job_id: "job_fixture".into(), call_node_id, command: "fixture".into(), reason: "exited 0".into(),
            },
            tail_summary: Vec::new(),
        });
        kernel.drain_pending_job_wake(&addr);
        let mut restarted = false;
        loop {
            match stream.next().await.unwrap().ev {
                ServerEvent::ApprovalRequested { .. } => panic!("a team job requested approval"),
                ServerEvent::NodeCommitted { node, .. }
                    if node.kind == NodeKind::ToolResult && node.call_id.as_deref() == Some("restart") =>
                {
                    let details: Value = serde_json::from_str(&node.body).unwrap();
                    assert!(details["job_id"].is_string(), "{details}");
                    restarted = true;
                }
                ServerEvent::RunState { phase: RunPhase::Done, .. } => break,
                ServerEvent::RunState { phase: RunPhase::Failed, .. } => panic!("job wake failed"),
                _ => (),
            }
        }
        assert!(restarted);
        kernel.shutdown().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn job_exit_only_wakes_if_the_result_was_not_consumed() {
        for order in [WaitOrder::BeforeWake, WaitOrder::AfterQueue, WaitOrder::Unobserved] {
            check_job_exit_wake(order).await;
        }
    }

    #[cfg(unix)]
    #[derive(Clone, Copy, Debug)]
    enum WaitOrder {
        BeforeWake,
        AfterQueue,
        Unobserved,
    }

    #[cfg(unix)]
    async fn check_job_exit_wake(order: WaitOrder) {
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
            tx.execute("UPDATE branch SET head_node_id = ?1 WHERE session_id = ?2", params![call, session])?;
            tx.execute(
                "INSERT INTO run (session_id, branch_id, owner, epoch, status, updated_ms, lock_protocol)
                 VALUES (?1, 'main', ?2, 1, 'running', 0, ?3)",
                params![session, kernel.owner(), db::WRITE_LOCK_PROTOCOL],
            )?;
            Ok((session, call, tx.last_insert_rowid()))
        }).unwrap();
        let start = RunStart {
            run_id, epoch: 1, session_id, turn_key: None,
            workspace: workspace.clone(),
            selection: None, capabilities: super::super::HostCapabilities::HEADLESS_CLI, caller_env: None, inherited_guards: Vec::new(), max_model_calls: None,
        };
        let ctx = ToolCtx { caller_env: None, workspace: workspace.clone(), run: crate::sandbox::RunPolicy::HOST, session_uid: None };
        // The job holds the gate open for reading and writing, so the test's writer open always
        // finds a reader and the line it writes stays buffered until the job reads it. A writer
        // that only opens and closes the gate can miss a reader that is still inside `open`.
        let command = format!(
            "exec 3<>'{}'; read -r _ <&3; exec 3<&-; printf ready",
            gate.display(),
        );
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

        // Hold the database so the reaper stops inside its final write. The reaper then parks
        // the runtime thread, so the holder observes the exit and consumes it for `BeforeWake`.
        let (locked_tx, locked_rx) = std::sync::mpsc::channel();
        let holder = {
            let kernel = kernel.clone();
            let addr = addr.clone();
            let start = start.clone();
            let job_id = job_id.clone();
            let entry = entry.clone();
            let runtime = tokio::runtime::Handle::current();
            std::thread::spawn(move || {
                kernel.write(|_| {
                    locked_tx.send(()).unwrap();
                    runtime.block_on(async {
                        while !lock(&entry.state).reaped {
                            changed.changed().await.unwrap();
                        }
                        if matches!(order, WaitOrder::BeforeWake) {
                            assert!(lock(&kernel.inner.jobs.entries).contains_key(&job_id));
                            wait_for_exit(&kernel, &addr, &start, &job_id).await;
                        }
                    });
                    Ok(())
                }).unwrap();
            })
        };
        locked_rx.recv().unwrap();
        std::io::Write::write_all(
            &mut std::fs::OpenOptions::new().write(true).open(&gate).unwrap(),
            b"go\n",
        ).unwrap();
        persisted.await;
        holder.join().unwrap();
        assert!(!lock(&kernel.inner.jobs.entries).contains_key(&job_id));
        let jobs = kernel.with_db(|conn| kernel.session_jobs(conn, session_id)).unwrap();
        assert_eq!(jobs[0].status, JobStatus::Exited { exit_code: Some(0) });
        assert_eq!(jobs[0].tail_lines, vec!["ready".to_owned()]);

        let queued = || lock(&kernel.inner.jobs.pending_wakes).get(&addr)
            .map_or(0, VecDeque::len);
        assert_eq!(queued(), usize::from(!matches!(order, WaitOrder::BeforeWake)), "{order:?}");
        if matches!(order, WaitOrder::AfterQueue) {
            wait_for_exit(&kernel, &addr, &start, &job_id).await;
            assert_eq!(queued(), 0);
        }
        kernel.write(|tx| {
            tx.execute("UPDATE run SET status = 'done' WHERE id = ?1", [run_id])?;
            Ok(())
        }).unwrap();
        kernel.drain_pending_job_wake(&addr);
        kernel.drain_pending_job_wake(&addr);
        let wake_nodes = kernel.with_db(|conn| {
            let branch = tree::branch(conn, session_id, &addr)?;
            Ok(tree::path(conn, &addr.session, branch.head)?.into_iter()
                .filter(|node| node.meta.as_ref().and_then(|meta| meta.get("job_wake"))
                    .is_some_and(|wake| wake["job_id"] == job_id))
                .count())
        }).unwrap();
        assert_eq!(wake_nodes, usize::from(matches!(order, WaitOrder::Unobserved)), "{order:?}");
        kernel.shutdown().await;
    }

    #[cfg(unix)]
    async fn wait_for_exit(kernel: &SessionKernel, addr: &SessionAddr, start: &RunStart, job_id: &str) {
        let (_cancel_tx, mut cancel) = watch::channel(false);
        let waited = kernel
            .tool_job_wait(addr, start, &json!({"job_id": job_id}), &mut cancel)
            .await
            .unwrap()
            .unwrap();
        let waited: Value = serde_json::from_str(&waited.content).unwrap();
        assert_eq!(waited["status"], json!({"state": "exited", "exit_code": 0}));
        assert_eq!(waited["tail_lines"], json!(["ready"]));
    }

    fn image_task(call: i64, sizes: &[(u32, u32)]) -> BackendTask {
        BackendTask {
            call, run: 1, epoch: 1, addr: SessionAddr { session: "s".into(), branch: "main".into() },
            tool: "studio.generate".into(), endpoint: "local".into(), plugin: "studio".into(), workspace: None,
            batch: ImageBatch {
                items: sizes.iter().enumerate().map(|(slot, &(width, height))| VfImageItem {
                    label: None, input_blob: None,
                    request: json!({"size": {"mode": "exact", "width": width, "height": height}}),
                    // The second item leaves its pixels to the request.
                    provenance: if slot == 0 {
                        json!({"width": width, "height": height, "title": "Pier",
                            "frozen_request": {"prompt": "a pier"}, "picks": [1, 2]})
                    } else {
                        json!({"title": "Pier", "subtitle": "Coast"})
                    },
                    display: if slot == 0 {
                        Some(json!({"title": "Pier"}))
                    } else {
                        Some(json!({"title": "Pier", "subtitle": "Coast"}))
                    },
                }).collect(),
                summary_header: None, outputs: Vec::new(), global: true,
            },
            job_id: None, started: 5,
        }
    }

    async fn next_patch(
        sub: &mut super::super::bus::Subscription<String, BusEvent>,
    ) -> vf_harness_proto::events::PluginViewPatch {
        match sub.recv().await.unwrap() {
            BusEvent::PluginView(patch) => (*patch).clone(),
            _ => panic!("expected a plugin view patch"),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn backend_task_projects_pending_items_and_hands_off_to_its_receipt_in_one_patch() {
        let dir = tempfile::tempdir().unwrap();
        let kernel = builtin::start_kernel(dir.path().join("data"), Arc::new(IdleModel), PermissionMode::Ask, None).unwrap();
        let mut sub = kernel.inner.bus.sessions.subscribe("viewer".into(), dir.path().to_owned());

        let running = kernel.track_backend_task(&image_task(7, &[(832, 1216), (1024, 1024)]));
        let started = next_patch(&mut sub).await;
        let tasks = started.active_tasks.expect("the task is published");
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].items, vec![
            json!({"call_node_id": 7, "slot": 0, "pending": true, "width": 832, "height": 1216,
                "meta": {"provenance": {"title": "Pier"}}}),
            json!({"call_node_id": 7, "slot": 1, "pending": true, "width": 1024, "height": 1024,
                "meta": {"provenance": {"title": "Pier", "subtitle": "Coast"}}}),
        ]);
        assert!(started.media_receipts.is_empty());

        let other = kernel.track_backend_task(&image_task(8, &[(512, 512)]));
        next_patch(&mut sub).await;
        let receipt = vf_harness_proto::tree::PluginReceipt {
            call_node_id: 7, session_uid: "s".into(), branch_id: "main".into(), tool_name: "studio.generate".into(),
            status: "done".into(), created_ms: 9, summary: json!({}),
            attachments: vec![vf_harness_proto::tree::ReceiptAttachment {
                call_node_id: Some(7), task_id: None, blob_hash: "ab".repeat(32), mime: "image/png".into(), pinned: false,
                width: Some(832), height: Some(1216), meta: None,
            }],
        };
        running.hand_off(|patch| patch.media_receipts.push(receipt.clone()));
        let landed = next_patch(&mut sub).await;
        let left: Vec<_> = landed.active_tasks.expect("the task leaves in the receipt patch")
            .iter().map(|task| task.origin.clone()).collect();
        assert_eq!(left, vec![PluginTaskOrigin::ChatNode { session_uid: "s".into(), call_node_id: 8 }]);
        assert_eq!(landed.media_receipts, vec![receipt]);

        drop(other);
        let cleared = next_patch(&mut sub).await;
        assert_eq!(cleared.active_tasks, Some(Vec::new()));
        assert!(cleared.media_receipts.is_empty());
        assert!(kernel.inner.active_tasks.view(None, "studio").is_empty());
    }
}

/// Transport-neutral interface for the host's configured image worker.
pub trait ImageBackend: Send + Sync {
    fn models(&self) -> crate::ext::BoxFuture<'_, Result<Value, BackendError>> {
        Box::pin(async { Err(BackendError::Failed("image model catalog unavailable".into())) })
    }
    fn loras<'a>(&'a self, _model: Option<&'a str>) -> crate::ext::BoxFuture<'a, Result<Value, BackendError>> {
        Box::pin(async { Err(BackendError::Failed("image adapter catalog unavailable".into())) })
    }
    fn plan<'a>(&'a self, _request: &'a Value) -> crate::ext::BoxFuture<'a, Result<Value, BackendError>> {
        Box::pin(async { Err(BackendError::Failed("image planning unavailable".into())) })
    }

    fn endpoint(&self) -> &str;
    fn job<'a>(&'a self, action: ImageAction<'a>) -> crate::ext::BoxFuture<'a, Result<BackendJob, BackendError>>;
    fn asset<'a>(&'a self, id: &'a str) -> crate::ext::BoxFuture<'a, Result<BackendImage, BackendError>>;
}

pub enum ImageAction<'a> {
    Submit(&'a Value),
    Check(&'a str),
    Cancel(&'a str),
}

#[derive(Debug)]
pub enum BackendError {
    Retry,
    Failed(String),
}

impl std::fmt::Display for BackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Retry => "image service unreachable",
            Self::Failed(message) => message,
        })
    }
}

#[derive(serde::Deserialize)]
pub struct BackendJob {
    pub id: String,
    pub status: String,
    pub progress: Option<vf_harness_proto::jobs::BackendProgress>,
    pub asset_id: Option<String>,
    pub result: Option<Value>,
    pub error: Option<String>,
}

pub struct BackendImage {
    pub mime: String,
    pub bytes: Vec<u8>,
}

use vf_harness_proto::jobs::{
    BackendTaskSpec, MAX_IMAGE_BATCH_BYTES, MAX_IMAGE_PROVENANCE_BYTES, MAX_IMAGE_RESULT_BYTES, VfImageItem,
};
use vf_harness_proto::tree::{ToolAttachment, ExecStatus};

struct BackendTask {
    call: i64,
    run: i64,
    epoch: i64,
    addr: SessionAddr,
    tool: String,
    endpoint: String,
    plugin: String,
    workspace: Option<PathBuf>,
    batch: ImageBatch,
    job_id: Option<String>,
    started: i64,
}

/// A call node of a chat or the `plugin_task` row of a global task.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum TaskKey {
    Chat(i64),
    Global(i64),
}

pub(super) struct ActiveTaskProgress {
    pub plugin: String,
    pub workspace: Option<PathBuf>,
    pub task: ActivePluginTask,
}

#[derive(Default)]
pub(super) struct ActiveTasks(pub(super) Mutex<BTreeMap<TaskKey, ActiveTaskProgress>>);

impl ActiveTasks {
    fn snapshot(tasks: &BTreeMap<TaskKey, ActiveTaskProgress>, root: Option<&Path>, plugin: &str) -> Vec<ActivePluginTask> {
        tasks.values().filter(|entry| entry.workspace.as_deref() == root && entry.plugin == plugin)
            .map(|entry| entry.task.clone()).collect()
    }

    pub(super) fn view(&self, root: Option<&Path>, plugin: &str) -> Vec<ActivePluginTask> {
        Self::snapshot(&lock(&self.0), root, plugin)
    }
}

pub(super) struct ActiveTaskGuard<'a> {
    pub kernel: &'a SessionKernel,
    pub key: TaskKey,
}

impl ActiveTaskGuard<'_> {
    /// Clears the task in the same view patch that `update` fills, so a view never sees neither.
    pub(super) fn hand_off(self, update: impl FnOnce(&mut PluginViewPatch)) {
        let mut tasks = lock(&self.kernel.inner.active_tasks.0);
        let Some(entry) = tasks.remove(&self.key) else { return };
        let root = entry.workspace.as_deref();
        self.kernel.patch_view(root, &entry.plugin, |patch| {
            patch.active_tasks = Some(ActiveTasks::snapshot(&tasks, root, &entry.plugin));
            update(patch);
        });
    }
}

impl SessionKernel {
    pub(super) fn publish_tasks(&self, tasks: &BTreeMap<TaskKey, ActiveTaskProgress>, root: Option<&Path>, plugin: &str) {
        self.patch_view(root, plugin, |patch| {
            patch.active_tasks = Some(ActiveTasks::snapshot(tasks, root, plugin));
        });
    }

    fn stage_task(&self, key: TaskKey, index: usize, stage: &str, progress: Option<&BackendProgress>) {
        let mut tasks = lock(&self.inner.active_tasks.0);
        let Some(entry) = tasks.get_mut(&key) else { return };
        let mut task = entry.task.clone();
        task.stage = Some(stage.into());
        task.item_index = Some((index + 1) as u32);
        task.completed = progress.and_then(|p| p.step).and_then(|n| u32::try_from(n).ok());
        task.total = progress.and_then(|p| p.total_steps).and_then(|n| u32::try_from(n).ok());
        task.queue_position = progress.and_then(|p| p.queue_position).and_then(|n| u32::try_from(n).ok());
        if task != entry.task {
            entry.task = task;
            let entry = &tasks[&key];
            self.publish_tasks(&tasks, entry.workspace.as_deref(), &entry.plugin);
        }
    }
}

impl Drop for ActiveTaskGuard<'_> {
    fn drop(&mut self) {
        let mut tasks = lock(&self.kernel.inner.active_tasks.0);
        if let Some(entry) = tasks.remove(&self.key) {
            self.kernel.publish_tasks(&tasks, entry.workspace.as_deref(), &entry.plugin);
        }
    }
}

/// A finished backend task. `active` keeps the task listed until its receipt is published.
pub(super) struct BackendOutcome<'a> {
    pub output: ToolOutput,
    pub attachments: Vec<ToolAttachment>,
    pub active: Option<ActiveTaskGuard<'a>>,
    pub task: Option<super::plugin_receipts::TaskReceiptSummary>,
}

impl BackendOutcome<'_> {
    fn error(message: &str, total: usize) -> Self {
        Self {
            output: ToolOutput::error(message),
            attachments: Vec::new(),
            active: None,
            task: Some(super::plugin_receipts::TaskReceiptSummary {
                total: total.max(1) as u32,
                done: 0,
                cancelled: false,
                error: Some(message.to_owned()),
            }),
        }
    }
}

#[derive(serde::Deserialize, serde::Serialize)]
struct ImageBatch {
    items: Vec<VfImageItem>,
    summary_header: Option<String>,
    outputs: Vec<(String, ToolAttachment)>,
    #[serde(default)]
    global: bool,
}

impl ImageBatch {
    fn read(value: &str) -> rusqlite::Result<Self> {
        match serde_json::from_str::<Value>(value) {
            Ok(request) if request.get("items").is_none() => Ok(Self {
                items: vec![VfImageItem { label: None, request, input_blob: None, provenance: Value::Null, display: None }],
                summary_header: None,
                outputs: Vec::new(),
                global: false,
            }),
            _ => serde_json::from_str(value).map_err(|error| rusqlite::Error::FromSqlConversionFailure(
                7, rusqlite::types::Type::Text, Box::new(error),
            )),
        }
    }
}

const MAX_IMAGE_SEED: u64 = (1 << 53) - 1;

const IMAGE_RETRY_LIMIT: u32 = 12;
const IMAGE_UNREACHABLE: &str = "image service unreachable";
pub(super) const IMAGE_CANCELLED: &str = "image task cancelled";

fn image_receipt(result: &Value, asset: &str, hash: &str) -> String {
    let mut parts = Vec::new();
    if let (Some(width), Some(height)) = (result["width"].as_u64(), result["height"].as_u64()) {
        parts.push(format!("{width}x{height}"));
    }
    for (value, before, after) in [
        (&result["seed"], "seed ", ""),
        (&result["effective"]["steps"], "", " steps"),
    ] {
        if let Some(number) = value.as_u64() {
            parts.push(format!("{before}{number}{after}"));
        }
    }
    let queued_ms = result["queued_ms"].as_u64().unwrap_or(0);
    if let Some(elapsed_ms) = result["elapsed_ms"].as_u64() {
        parts.push(format!("{} ms", elapsed_ms.saturating_sub(queued_ms)));
        if queued_ms > 1_000 {
            parts.push(format!("queued {queued_ms} ms"));
        }
    }
    parts.push(format!("asset {asset} (blob {})", &hash[..12]));
    if let Some(warnings) = result["warnings"].as_array() {
        parts.extend(warnings.iter().filter_map(|item| item["message"].as_str().or_else(|| item.as_str()))
            .map(|message| message.lines().collect::<Vec<_>>().join(" ")));
    }
    format!("Image generated. {}", parts.join(", "))
}

/// What a view shows of an item before its image lands.
pub(super) fn pending_item(item: &VfImageItem) -> Value {
    let size = |key: &str| item.provenance[key].as_u64().or_else(|| item.request["size"][key].as_u64());
    json!({"pending": true, "width": size("width"), "height": size("height"),
        "meta": {"provenance": item.display.clone().unwrap_or_else(|| json!({}))}})
}

/// Where the state of one image is stored.
#[derive(Clone, Copy)]
pub(super) enum ImageSource<'a> {
    Chat { call: i64, run: i64, epoch: i64, addr: &'a SessionAddr, job: &'a str },
    Global { task: i64, slot: &'a str },
}

impl ImageSource<'_> {
    fn key(self) -> TaskKey {
        match self { Self::Chat { call, .. } => TaskKey::Chat(call), Self::Global { task, .. } => TaskKey::Global(task) }
    }

    /// The cancel flag, or `None` when the task was removed.
    fn cancelled(self, conn: &Connection) -> rusqlite::Result<Option<bool>> {
        match self {
            Self::Chat { call, .. } => conn.query_row(
                "SELECT cancel FROM backend_task WHERE call_node_id=?1", [call], |row| row.get(0)),
            Self::Global { task, slot } => conn.query_row(
                "SELECT cancel FROM plugin_task_slot WHERE task=?1 AND slot_id=?2", params![task, slot], |row| row.get(0)),
        }.optional()
    }

    /// Marks the request as sent. Until it gets an answer the slot keeps its input image, so a restart
    /// can send the same request again.
    fn mark_sent(self, conn: &Connection, plugin: &str, input: Option<(&str, String)>) -> Result<(), KernelError> {
        if let (Self::Global { task, slot }, Some((hash, mime))) = (self, input) {
            SessionKernel::require_plugin_blob(conn, plugin, None, hash)?;
            conn.execute("UPDATE plugin_task_slot SET input_mime=?3 WHERE task=?1 AND slot_id=?2", params![task, slot, mime])?;
        }
        self.save_job(conn, "")?;
        Ok(())
    }

    fn save_job(self, conn: &Connection, job: &str) -> rusqlite::Result<usize> {
        match self {
            Self::Chat { call, .. } => conn.execute("UPDATE backend_task SET job_id=?2 WHERE call_node_id=?1", params![call, job]),
            Self::Global { task, slot } =>
                conn.execute("UPDATE plugin_task_slot SET job_id=?3 WHERE task=?1 AND slot_id=?2", params![task, slot, job]),
        }
    }
}

/// One image of a task on the image service.
pub(super) struct ImageJob<'a> {
    pub source: ImageSource<'a>,
    pub plugin: &'a str, pub workspace: Option<&'a Path>,
    pub index: usize, pub count: usize, pub job_id: Option<String>,
}

pub(super) fn poll_interval() -> tokio::time::Interval {
    let poll = Duration::from_millis(250);
    let mut interval = tokio::time::interval_at(tokio::time::Instant::now() + poll, poll);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    interval
}

fn valid_job_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 128 && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}

impl SessionKernel {
    pub(super) fn cancel_backend_branch(&self, addr: &SessionAddr) -> Result<bool, KernelError> {
        self.write(|tx| Ok(tx.execute(
            "UPDATE backend_task SET cancel=1 WHERE run_id IN (
                SELECT r.id FROM run r JOIN session s ON s.id=r.session_id WHERE s.uid=?1 AND r.branch_id=?2
            )",
            params![addr.session, addr.branch],
        )? != 0))
    }

    pub(super) fn require_plugin_blob(conn: &Connection, plugin: &str, root: Option<&Path>, hash: &str) -> Result<(), KernelError> {
        let hash = super::blob::parse_hash(hash)?;
        let allowed = conn.query_row(
            "SELECT EXISTS (
                SELECT 1 FROM node_blob b JOIN plugin_receipt_index r
                ON b.node_id=json_extract(r.summary_json,'$.result_node_id') JOIN session s ON s.id=r.session_id
                WHERE b.content_hash=?1 AND r.plugin_id=?2 AND b.audience!='model_only'
                AND (?3 IS NULL OR s.workspace_root=?3)
            ) OR EXISTS (
                SELECT 1 FROM plugin_task_blob b JOIN plugin_task t ON t.seq=b.task
                WHERE b.content_hash=?1 AND t.plugin_id=?2 AND ?3 IS NULL
            ) OR EXISTS (
                SELECT 1 FROM plugin_task_input i JOIN plugin_task t ON t.seq=i.task
                WHERE i.content_hash=lower(hex(?1)) AND t.plugin_id=?2 AND ?3 IS NULL
            ) OR EXISTS (
                SELECT 1 FROM blob_pin WHERE content_hash=?1 AND plugin_id=?2 AND ?3 IS NULL
            )",
            params![hash.as_bytes().as_slice(), plugin, root.map(|root| root.to_string_lossy())],
            |row| row.get::<_, bool>(0),
        )?;
        if !allowed { return Err(KernelError::NotFound("plugin image".into())); }
        Ok(())
    }

    /// Puts the input image in the request and returns its type.
    pub(super) fn fill_image_input(&self, plugin: &str, root: Option<&Path>, hash: &str, request: &mut Value)
        -> Result<String, KernelError>
    {
        self.with_db(|conn| Self::require_plugin_blob(conn, plugin, root, hash))?;
        let (bytes, mime) = self.blobs().get(hash)?.filter(|(bytes, mime)|
            bytes.len() <= 64 * 1024 * 1024 && matches!(mime.as_str(), "image/png" | "image/jpeg" | "image/webp" | "image/gif"))
            .ok_or_else(|| KernelError::Invalid("input blob must be a supported image of up to 64 MiB".into()))?;
        let field = if request["operation"] == "upscale" { "input" } else { "base" };
        request[field] = Value::String(format!("data:{mime};base64,{}", STANDARD.encode(bytes)));
        Ok(mime)
    }

    /// Checks an image task before any image work and gives each item its retry key and seed.
    /// `scope` is the workspace, or null for a global plugin.
    pub(super) fn prepare_image_items(plugin: &str, scope: &Option<PathBuf>, spec: BackendTaskSpec)
        -> Result<(Vec<VfImageItem>, Option<String>), &'static str>
    {
        let BackendTaskSpec::VfImage { items, .. } = &spec;
        for item in items {
            if let Some(display) = &item.display {
                if !display.is_object() {
                    return Err("image display metadata must be a JSON object");
                }
                if display.to_string().len() > vf_harness_proto::jobs::MAX_IMAGE_DISPLAY_BYTES {
                    return Err("image display metadata exceeds 1 KiB");
                }
            }
        }
        if !spec.valid() {
            return Err("invalid image task");
        }
        let BackendTaskSpec::VfImage { idempotency_key, mut items, summary_header, .. } = spec;
        let scope = serde_json::to_value(scope).map_err(|_| "the workspace path is not valid UTF-8")?;
        let count = items.len();
        for (index, item) in items.iter_mut().enumerate() {
            if let Some(hash) = &mut item.input_blob { hash.make_ascii_lowercase(); }
            let mut identity = json!([plugin, scope, idempotency_key]);
            if count > 1 {
                identity.as_array_mut().expect("identity array").push(json!(index));
            }
            item.request["idempotency_key"] = Value::String(super::op_fingerprint("image_task", identity));
            if item.request["operation"] != "upscale" && item.request["seed"].is_null() {
                // Derive omitted seeds from the submitted identity so a retry keeps the same request.
                use sha2::{Digest, Sha256};
                let fingerprint = item.request["idempotency_key"].as_str().expect("image identity");
                let seed = Sha256::digest(fingerprint.as_bytes());
                item.request["seed"] = json!(u64::from_be_bytes(seed[..8].try_into().expect("seed bytes")) & MAX_IMAGE_SEED);
            }
            if item.provenance.to_string().len() > MAX_IMAGE_PROVENANCE_BYTES {
                return Err("image provenance exceeds 256 KiB");
            }
        }
        if json!(items).to_string().len() > MAX_IMAGE_BATCH_BYTES {
            return Err("image batch exceeds 4 MiB");
        }
        Ok((items, summary_header))
    }

    pub(super) async fn run_backend_task(
        &self, addr: &SessionAddr, start: &RunStart, call: i64, plugin: &str, tool: &str,
        spec: BackendTaskSpec, global: bool, cancel: watch::Receiver<bool>,
    ) -> Result<BackendOutcome<'_>, KernelError> {
        let _tracked = self.inner.backend_work.token();
        let requested = match &spec {
            BackendTaskSpec::VfImage { items, .. } => items.len(),
        };
        let Some(backend) = self.inner.model.image_backend() else {
            return Ok(BackendOutcome::error("local image service is unavailable", requested));
        };
        let workspace = (!global).then(|| start.workspace.clone());
        let (items, summary_header) = match Self::prepare_image_items(plugin, &workspace, spec) {
            Ok(prepared) => prepared,
            Err(error) => return Ok(BackendOutcome::error(error, requested)),
        };
        let task = BackendTask {
            call, run: start.run_id, epoch: start.epoch, addr: addr.clone(),
            tool: tool.into(), endpoint: backend.endpoint().to_owned(), plugin: plugin.into(), workspace,
            batch: ImageBatch { items, summary_header, outputs: Vec::new(), global },
            job_id: None, started: db::now_ms(),
        };
        self.write(|tx| {
            self.admit_run()?;
            tx.execute(
                "INSERT INTO backend_task(call_node_id,run_id,owner,plugin_id,endpoint,request_json,cancel,started_ms)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
                params![call, task.run, self.owner(), plugin, task.endpoint, serde_json::to_string(&task.batch).map_err(|error| KernelError::Invalid(error.to_string()))?, *cancel.borrow(), task.started],
            )?;
            Ok(())
        })?;
        self.drive_backend_task(backend.as_ref(), task, cancel).await
    }

    fn track_backend_task(&self, task: &BackendTask) -> ActiveTaskGuard<'_> {
        let progress = ActivePluginTask {
            origin: PluginTaskOrigin::ChatNode { session_uid: task.addr.session.clone(), call_node_id: task.call },
            started_ms: task.started,
            stage: Some("queued".into()),
            completed: None,
            total: None,
            item_index: u32::try_from(task.batch.outputs.len() + 1).ok()
                .filter(|_| task.batch.outputs.len() < task.batch.items.len()),
            item_count: Some(task.batch.items.len() as u32),
            queue_position: None,
            items: task.batch.items.iter().enumerate().map(|(slot, item)| {
                let mut shown = pending_item(item);
                shown["call_node_id"] = json!(task.call);
                shown["slot"] = json!(slot);
                shown
            }).collect(),
        };
        let guard = ActiveTaskGuard { kernel: self, key: TaskKey::Chat(task.call) };
        let mut tasks = lock(&self.inner.active_tasks.0);
        tasks.insert(guard.key, ActiveTaskProgress { plugin: task.plugin.clone(), workspace: task.workspace.clone(), task: progress });
        self.publish_tasks(&tasks, task.workspace.as_deref(), &task.plugin);
        guard
    }

    /// Ends after the time a shutdown leaves to a request in flight.
    pub(super) async fn shutdown_drain(&self) {
        self.inner.shutdown_token.cancelled().await;
        tokio::time::sleep(Duration::from_secs(5)).await;
    }

    async fn drive_backend_task(
        &self, backend: &dyn ImageBackend, mut task: BackendTask, mut cancel: watch::Receiver<bool>,
    ) -> Result<BackendOutcome<'_>, KernelError> {
        let mut drain = std::pin::pin!(self.shutdown_drain());
        let mut interval = poll_interval();
        let mut view = JobView {
            job_id: format!("image-{}", task.call), branch_id: task.addr.branch.clone(), call_node_id: task.call,
            command: task.tool.clone(), status: JobStatus::Running, started_ms: task.started, ended_ms: None,
            tail_lines: Vec::new(),
        };
        let (addr, run) = (task.addr.clone(), task.run);
        let publish = |job: &JobView| self.emit_volatile(&addr, Some(run), ServerEvent::JobUpdated {
            session_uid: addr.session.clone(), branch_id: addr.branch.clone(), job: job.clone(),
        });
        let active = self.track_backend_task(&task);
        publish(&view);
        let mut result = Ok(());
        for index in task.batch.outputs.len()..task.batch.items.len() {
            let item = task.batch.items[index].clone();
            let job = ImageJob {
                source: ImageSource::Chat { call: task.call, run: task.run, epoch: task.epoch, addr: &task.addr, job: &view.job_id },
                plugin: &task.plugin, workspace: task.workspace.as_deref(), index, count: task.batch.items.len(), job_id: task.job_id.take(),
            };
            match self.drive_image_item(backend, job, item, task.batch.summary_header.is_none(), &mut cancel, drain.as_mut(), &mut interval).await? {
                Ok(output) => {
                    task.batch.outputs.push(output);
                    let payload = serde_json::to_string(&task.batch).map_err(|error| KernelError::Invalid(error.to_string()))?;
                    self.write(|tx| {
                        tx.execute("UPDATE backend_task SET request_json=?2,job_id=NULL WHERE call_node_id=?1",
                            params![task.call, payload])?;
                        Ok(())
                    })?;
                }
                Err(error) => {
                    result = Err(error);
                    break;
                }
            }
        }
        view.status = match &result {
            Ok(_) => JobStatus::Exited { exit_code: Some(0) },
            Err(error) if error == IMAGE_CANCELLED => JobStatus::Stopped,
            Err(_) => JobStatus::Exited { exit_code: Some(1) },
        };
        view.ended_ms = Some(db::now_ms());
        // A task with results stays listed until its receipt replaces it in one view patch.
        let active = (!task.batch.outputs.is_empty()).then_some(active);
        publish(&view);
        let total = task.batch.items.len() as u32;
        let done = task.batch.outputs.len() as u32;
        let cancelled = matches!(&result, Err(error) if error == IMAGE_CANCELLED);
        let error = match &result {
            Err(error) if !cancelled => Some(error.clone()),
            _ => None,
        };
        let mut lines: Vec<String> = task.batch.summary_header.into_iter().collect();
        let mut attachments = Vec::new();
        for (receipt, attachment) in task.batch.outputs {
            lines.push(receipt);
            attachments.push(attachment);
        }
        let output = if let Err(error) = result {
            lines.push(error);
            ToolOutput::error(lines.join("\n"))
        } else {
            ToolOutput::ok(lines.join("\n"))
        };
        let task = Some(super::plugin_receipts::TaskReceiptSummary { total, done, cancelled, error });
        Ok(BackendOutcome { output, attachments, active, task })
    }

    /// Runs one image to its end. A single `bare` image has no header, so its text describes it in full.
    pub(super) async fn drive_image_item(
        &self, backend: &dyn ImageBackend, mut task: ImageJob<'_>, item: VfImageItem, bare: bool, cancel: &mut watch::Receiver<bool>, mut drain: std::pin::Pin<&mut impl Future<Output = ()>>,
        interval: &mut tokio::time::Interval,
    ) -> Result<Result<(String, ToolAttachment), String>, KernelError> {
        let shutdown = &self.inner.shutdown_token;
        let drain_error = || KernelError::Rejected {
            code: "shutting_down",
            message: "the image task will resume on startup",
        };
        let ImageJob { source, index, count, .. } = task;
        self.stage_task(source.key(), index, "queued", None);
        let mut request = item.request.clone();
        let mut input = item.input_blob.as_deref();
        let mut retries = 0;
        let mut asset_retries = 0;
        let mut harvest_after_cancel = false;
        // A global task frees the queue only when its remote job ended.
        let global = matches!(source, ImageSource::Global { .. });
        // An empty job ID marks a request that was sent and has no answer yet.
        let mut sent = task.job_id.take_if(|id| id.is_empty()).is_some();
        loop {
            if global { self.sync_listed_tasks(task.plugin)?; }
            let stopping = self.with_db(|conn| Ok(source.cancelled(conn)?))?;
            let Some(mut stopping) = stopping else { break Ok(Err("image task was removed".into())); };
            if let ImageSource::Chat { call, .. } = source {
                if !stopping && (*cancel.borrow() || shutdown.is_cancelled()) {
                    self.write(|tx| {
                        tx.execute("UPDATE backend_task SET cancel=1 WHERE call_node_id=?1", [call])?;
                        Ok(())
                    })?;
                    stopping = true;
                }
            } else if shutdown.is_cancelled() {
                // A global task stays queued, and the next start resumes its remote job.
                return Err(drain_error());
            }
            if stopping { self.stage_task(source.key(), index, "stopping", None); }
            if stopping && !sent && task.job_id.is_none() { break Ok(Err(IMAGE_CANCELLED.into())); }
            if stopping && !harvest_after_cancel && let Some(id) = task.job_id.as_deref() {
                let cancelled = tokio::select! {
                    biased;
                    _ = &mut drain => return Err(drain_error()),
                    result = backend.job(ImageAction::Cancel(id)) => result,
                };
                match cancelled {
                    Ok(job) if job.id == id && job.status == "completed" => harvest_after_cancel = true,
                    Err(BackendError::Retry) if shutdown.is_cancelled() => return Err(drain_error()),
                    Ok(job) if global && (job.id != id || job.status != "cancelled") => harvest_after_cancel = true,
                    Err(_) if global => harvest_after_cancel = true,
                    _ => break Ok(Err(IMAGE_CANCELLED.into())),
                }
            }
            let action = match task.job_id.as_deref() {
                Some(id) => ImageAction::Check(id),
                None => {
                    let filled = input.take().map(|hash| self.fill_image_input(task.plugin, task.workspace, hash, &mut request)
                        .map(|mime| (hash, mime))).transpose();
                    let kept = match filled { Ok(kept) => kept, Err(error) => break Ok(Err(error.to_string())) };
                    if global && !sent {
                        self.write(|tx| source.mark_sent(tx, task.plugin, kept))?;
                        sent = true;
                    }
                    // The retry key of the request finds the job of an earlier request that got no answer.
                    ImageAction::Submit(&request)
                }
            };
            let job = tokio::select! {
                biased;
                _ = &mut drain => return Err(drain_error()),
                _ = shutdown.cancelled(), if !stopping && task.job_id.is_some() => continue,
                () = wait_cancelled(cancel), if !stopping && task.job_id.is_some() => continue,
                result = backend.job(action) => result,
            };
            match job {
                Ok(job) => {
                    retries = 0;
                    if !valid_job_id(&job.id) || task.job_id.as_ref().is_some_and(|id| id != &job.id) {
                        break Ok(Err("invalid image job identity".into()));
                    }
                    if task.job_id.is_none() {
                        self.write(|tx| {
                            source.save_job(tx, &job.id)?;
                            Ok(())
                        })?;
                        task.job_id = Some(job.id);
                        continue;
                    }
                    match job.status.as_str() {
                        "completed" => {
                            let Some(asset) = job.asset_id.as_deref().filter(|id| valid_job_id(id)) else {
                                break Ok(Err("image job is missing its asset".into()));
                            };
                            if job.result.as_ref().is_some_and(|value| value.to_string().len() > MAX_IMAGE_RESULT_BYTES) {
                                break Ok(Err("image result metadata exceeds 256 KiB".into()));
                            }
                            let asset_result = tokio::select! {
                                biased;
                                _ = &mut drain => return Err(drain_error()),
                                _ = shutdown.cancelled(), if !stopping => continue,
                                image = backend.asset(asset) => image,
                            };
                            match asset_result {
                                Ok(image) => {
                                    let result = job.result.unwrap_or(Value::Null);
                                    let hash = self.blobs().put(&image.bytes, &image.mime)?;
                                    let ordinal = self.inner.plugin_store.next_image_ordinal(task.plugin)?;
                                    let mut receipt = format!("#{ordinal}");
                                    if let Some(seed) = result["seed"].as_u64().or_else(|| request["seed"].as_u64()) {
                                        receipt.push_str(&format!(" seed {seed}"));
                                    }
                                    if let Some(label) = &item.label { receipt.push_str(&format!(" · {label}")); }
                                    if bare && count == 1 {
                                        receipt = format!("{}\n{receipt}", image_receipt(&result, asset, &hash));
                                    }
                                    let summary = item.display.as_ref()
                                        .map(|display| super::plugin_receipts::image_summary(ordinal, &result, display));
                                    let meta = json!({"ordinal": ordinal, "result": result, "provenance": item.provenance});
                                    break Ok(Ok((receipt, ToolAttachment { blob_hash: hash, mime: image.mime,
                                        audience: Default::default(), meta: Some(meta), summary })));
                                }
                                Err(BackendError::Failed(error)) => break Ok(Err(error)),
                                Err(BackendError::Retry) => {
                                    asset_retries += 1;
                                    if asset_retries == IMAGE_RETRY_LIMIT { break Ok(Err(IMAGE_UNREACHABLE.into())); }
                                }
                            }
                        }
                        "queued" | "running" => {
                            if stopping && !global { break Ok(Err(IMAGE_CANCELLED.into())); }
                            harvest_after_cancel = false;
                            if let Some(progress) = &job.progress && !stopping { self.stage_task(source.key(), index, &progress.stage, Some(progress)); }
                            if let Some(progress) = job.progress && let ImageSource::Chat { run, epoch, addr, job, .. } = source {
                                self.emit_volatile(addr, Some(run), super::driver::progress_event(
                                    addr, run, epoch, Progress {
                                        stage: RunProgressStage::WaitingJob {
                                            job_id: job.to_owned(), pattern: None,
                                            backend_stage: Some(if count == 1 { progress.stage } else {
                                                format!("{}/{count} · {}", index + 1, progress.stage)
                                            }), queue_position: progress.queue_position,
                                        },
                                        completed: progress.step, total: progress.total_steps, percent: None,
                                        detail: None,
                                    },
                                ));
                            }
                        }
                        "cancelled" => break Ok(Err(IMAGE_CANCELLED.into())),
                        "failed" => break Ok(Err(match job.error.as_deref() {
                            Some("server_restarted") => "Image generation stopped because the image service restarted.".into(),
                            Some(error) => format!("Image generation failed ({error})."),
                            None => "Image generation failed.".into(),
                        })),
                        _ => break Ok(Err("invalid image job status".into())),
                    }
                }
                Err(BackendError::Failed(error)) => break Ok(Err(error)),
                Err(BackendError::Retry) => {
                    retries += 1;
                    harvest_after_cancel &= !global;
                    if retries >= IMAGE_RETRY_LIMIT { break Ok(Err(IMAGE_UNREACHABLE.into())); }
                }
            }
            tokio::select! {
                biased;
                _ = &mut drain => return Err(drain_error()),
                _ = shutdown.cancelled(), if !stopping => {}
                () = wait_cancelled(cancel), if !stopping => {}
                _ = interval.tick() => {}
            }
        }
    }

    /// Claims tasks whose harness owner died. An interrupted run stays closed.
    pub(super) fn recover_backend_tasks_of(&self, owner: &str) -> Result<(), KernelError> {
        let Ok(runtime) = tokio::runtime::Handle::try_current() else { return Ok(()); };
        let Some(backend) = self.inner.model.image_backend() else { return Ok(()); };
        let tasks = self.with_db(|conn| {
            let mut stmt = conn.prepare(
                "SELECT b.call_node_id,b.run_id,r.epoch,s.uid,r.branch_id,
                 json_extract(n.meta_json,'$.tool'),b.endpoint,b.request_json,b.job_id,b.started_ms,b.plugin_id,s.workspace_root
                 FROM backend_task b JOIN run r ON r.id=b.run_id JOIN session s ON s.id=r.session_id
                 JOIN node n ON n.id=b.call_node_id WHERE b.endpoint=?1 AND b.owner=?2",
            )?;
            Ok(stmt.query_map([backend.endpoint(), owner], |r| {
                Ok(BackendTask {
                    call: r.get(0)?, run: r.get(1)?, epoch: r.get(2)?,
                    addr: SessionAddr { session: r.get(3)?, branch: r.get(4)? },
                    tool: r.get(5)?, endpoint: r.get(6)?,
                    batch: ImageBatch::read(&r.get::<_, String>(7)?)?,
                    plugin: r.get(10)?,
                    workspace: Some(PathBuf::from(r.get::<_, String>(11)?)),
                    job_id: r.get(8)?, started: r.get(9)?,
                })
            })?.collect::<rusqlite::Result<Vec<_>>>()?)
        })?;
        for task in tasks {
            if !self.write(|tx| Ok(tx.execute(
                "UPDATE backend_task SET owner=?3 WHERE call_node_id=?1 AND owner=?2",
                params![task.call, owner, self.owner()],
            )? != 0))? { continue; }
            let kernel = self.clone();
            self.inner.backend_work.spawn_on(async move {
                if let Err(error) = kernel.finish_recovered_task(task).await {
                    eprintln!("image task recovery failed: {error}");
                }
            }, &runtime);
        }
        self.recover_plugin_tasks_of(owner, backend.endpoint())
    }

    async fn finish_recovered_task(&self, task: BackendTask) -> Result<(), KernelError> {
        let backend = self.inner.model.image_backend().ok_or_else(|| KernelError::HostActionFailed("image service unavailable".into()))?;
        let mut task = task;
        if task.batch.global {
            task.workspace = None;
        }
        let (call, addr, plugin) = (task.call, task.addr.clone(), task.plugin.clone());
        let (_, cancel) = watch::channel(false);
        let BackendOutcome { output, attachments, active, task } = self.drive_backend_task(backend.as_ref(), task, cancel).await?;
        let envs = self.write(|tx| {
            self.settle_detached_backend_task_in_tx(tx, &addr, call, &output, &attachments, task.as_ref())
        })?;
        self.emit(envs);
        if !attachments.is_empty() { self.patch_media_receipt(&plugin, call, active); }
        Ok(())
    }

    /// Settles an owned task after its run ended, if the branch still awaits its result.
    pub(super) fn settle_detached_backend_task_in_tx(
        &self,
        tx: &rusqlite::Transaction<'_>,
        addr: &SessionAddr,
        call: i64,
        out: &ToolOutput,
        attachments: &[ToolAttachment],
        task: Option<&super::plugin_receipts::TaskReceiptSummary>,
    ) -> Result<Vec<Envelope>, KernelError> {
        let Some((run, plugin)) = tx.query_row(
            "DELETE FROM backend_task WHERE call_node_id = ?1 AND owner = ?2
             RETURNING run_id, plugin_id",
            params![call, self.owner()],
            |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)),
        ).optional()? else {
            return Ok(Vec::new());
        };
        let session = tree::session(tx, &addr.session)?.id;
        let branch = tree::branch(tx, session, addr)?;
        if super::active_run(tx, session, &addr.branch)?.is_some()
            || !tree::dangling_calls(tx, &tree::path(tx, &addr.session, branch.head)?)?
                .iter().any(|(id, _, _)| *id == call)
        {
            return Ok(Vec::new());
        }
        // Both commit paths check attachments the same way, so a restart keeps the images a run would keep.
        let failure = super::blob::check_tools(tx, attachments).err().map(|err| err.to_string());
        let failed_out = failure.as_deref().map(ToolOutput::error);
        let out = failed_out.as_ref().unwrap_or(out);
        let attachments = if failure.is_some() { &[][..] } else { attachments };
        let failed_task = failure.map(|err| super::plugin_receipts::TaskReceiptSummary {
            total: task.map_or(1, |summary| summary.total),
            done: 0,
            cancelled: false,
            error: Some(err),
        });
        let task = failed_task.as_ref().or(task);
        let original = tree::node(tx, &addr.session, call)?;
        let tool = super::model::meta_str(&original, "tool");
        let status = if out.is_error { ExecStatus::Failed } else { ExecStatus::Done };
        let mut meta = json!({"tool": tool, "is_error": out.is_error, "status": status.as_str(), "plugin_id": plugin});
        super::plugin_receipts::attach_image_meta(&mut meta, attachments);
        let result = tree::insert_node(tx, session, tree::NewNode {
            parent: branch.head, gen_id: None, kind: NodeKind::ToolResult, call_node_id: Some(call),
            call_id: original.call_id.as_deref(), body: &out.content, meta: Some(meta),
        })?;
        super::blob::bind_tools(tx, result, attachments)?;
        super::plugin_receipts::index(tx, call, &plugin, &tool, session, &addr.branch, status.as_str(), result, task)?;
        tx.execute("UPDATE exec SET state=?2 WHERE call_node_id=?1", params![call, status.as_str()])?;
        let mut envs = vec![tree::log(tx, session, None, addr, Some(run), tree::node_event(addr, tree::node(tx, &addr.session, result)?))?];
        if tree::cas_head(tx, session, &addr.branch, branch.head, result)? {
            let branch = tree::branch(tx, session, addr)?;
            envs.push(tree::log(tx, session, None, addr, Some(run), super::branch_moved(addr, Some(result), branch.rev))?);
        }
        Ok(envs)
    }
}
