//! The core loop driver. One task per run: consume steer, call the model, gate and run tools.

pub mod loop_driver;
pub(super) mod subtask;
pub(super) mod tool_draft;
mod writers;
use super::hooks::{Effects, Hooks};
use crate::ext::hooks::HookPoint;
use crate::ext::loop_driver::{Directive, DriverInput, DriverPhase, LoopDriver};
use loop_driver::{CheckedDirective, Driver, RunBudget};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use writers::{WriterBatch, WriterTurn};

use rusqlite::{OptionalExtension, Transaction, params};
use serde_json::{Value, json};
use tokio::sync::{oneshot, watch};
use tokio::task::JoinSet;
use vf_harness_proto::events::{
    ApprovalDecision, ApprovalId, ContentPart, Envelope, RunPhase, RunProgressStage, ServerEvent,
};
use vf_harness_proto::ext::{SandboxMode, SandboxPolicy};
use vf_harness_proto::team::{TeamActivityKind, TeamLiveStage, TeamLiveTelemetry};
use vf_harness_proto::tree::{ExecClass, ExecStatus, NodeKind, OpId, SessionAddr};

use super::context;
use super::model::{
    Delta, Message, ModelRequest, ModelSelection, ModelTurn, Progress, ToolCallReq, Usage,
};
use super::sandbox_action::{self, Grant, Offer};
use super::team;
use super::team::budget::{self, RunLane, StreamPermit};
use super::sessions::TitleClaim;
use super::tree::{self, NewNode};
use super::{KernelError, SessionKernel, branch_moved, db, fingerprint, lock, run_state};
use crate::builtin::KernelCall;
use crate::builtin::guard::{ApprovalBinding, PermissionMode, SessionApprovals, SessionGrant};
use crate::builtin::plan_tools::{ASK_USER, ASK_USER_UNAVAILABLE};
use vf_harness_proto::events::SessionRuleView;
use crate::builtin::history::HISTORY_TOOLS;
use crate::kernel::memory::{MEMORY_TOOLS, MEMORY_WRITE};
use crate::builtin::job_tools::{JOB_LIST, JOB_START, JOB_STOP, JOB_TOOLS, JOB_WAIT};
use crate::builtin::session::{
    SESSION_ARCHIVE, SESSION_LIST, SESSION_READ, SESSION_SEND, SESSION_TOOLS, SET_TITLE,
};
use crate::builtin::team::{
    HANDOFF_MEMBER, MEMBER_DIFF, MemberDiffArgs, RETIRE_MEMBER, SEND, START_MEMBER, TEAM_TOOLS,
    WAIT_FOR, parse_handoff_member, parse_retire,
};
use crate::builtin::tools::{CoalescingSink, OUTPUT_SINK, OutputSink};
use crate::ext::state::StatePatch;
use crate::ext::{
    GuardInput, Origin, Principal, RegistrySnapshot, ToolCtx, ToolDecision, ToolOutput,
};
use crate::sandbox::RunPolicy;

/// The boundary of a call in plan mode: reads only, no network.
const PLAN_RUN: RunPolicy = RunPolicy {
    access: SandboxMode::ReadOnly,
    network: false,
};

/// The boundary of a call in sandbox auto: workspace writes, no network, whatever the host
/// allows.
const SANDBOX_AUTO_RUN: RunPolicy = RunPolicy {
    access: SandboxMode::WorkspaceWrite,
    network: false,
};

/// How often a streaming draft is written to `run.draft_json` for crash recovery.
const DRAFT_FLUSH_INTERVAL: Duration = Duration::from_secs(2);
const MAX_OUTPUT_PARSE_RETRIES: u8 = 2;

#[derive(Clone)]
pub(crate) struct RunStart {
    pub run_id: i64,
    pub epoch: i64,
    pub session_id: i64,
    pub turn_key: Option<String>,
    pub workspace: PathBuf,
    pub selection: Option<ModelSelection>,
    pub capabilities: super::HostCapabilities,
    pub caller_env: Option<Arc<std::collections::BTreeMap<String, String>>>,
    pub inherited_guards: Vec<crate::ext::Contribution>,
    /// A headless root run limit that also caps the final model call.
    pub max_model_calls: Option<std::num::NonZeroUsize>,
}

const ROLLBACK_BUSY: &str = "a file rollback is active for this target";

enum Denial {
    Guard(ExecClass, String),
    Rejected,
}

/// What a committed call produced: the output of its tool body, or the change of a core tool the
/// kernel commits with the receipt.
enum Outcome {
    /// A tool output and how long the tool ran, when it ran.
    Ran(ToolOutput, Option<u64>),
    Plugin(
        ToolOutput,
        u64,
        String,
        Vec<vf_harness_proto::tree::ToolAttachment>,
        Option<super::plugin_receipts::TaskReceiptSummary>,
    ),
    Commit(KernelCall, ExecClass, String, Vec<Option<Result<team::PreparedCopy, String>>>),
}

enum Admission<'a> {
    Allowed(ExecClass, &'a str),
    Approved(&'a str),
    Sandbox,
}

enum Launch {
    Fenced,
    Busy,
    Started(Option<crate::ext::state::StateSnapshot>),
}

enum End {
    /// The run closed as `done`. The envelopes of the close wait until the run's cleanup ends.
    Done(Option<TitleClaim>, Vec<Envelope>),
    Fenced,
    Cancelled,
}

pub(super) enum IdleFinish {
    Busy,
    /// The run closed as `done`. The caller emits the envelopes of the close.
    Done(Option<TitleClaim>, Vec<Envelope>),
}

/// The shortest decode window a step's output rate is measured over, in seconds.
const MIN_RATE_WINDOW_S: f64 = 0.05;

const LIVE_RATE_WINDOW: Duration = Duration::from_secs(2);
const LIVE_RATE_STALE: Duration = Duration::from_millis(1500);
const PREFILL_FALLBACK_MIN_DELTA: u64 = 64;

/// In-memory 2-second monotonic sliding window for live team telemetry rates.
#[derive(Default)]
struct LiveRateWindow {
    decode_samples: std::collections::VecDeque<(tokio::time::Instant, u64)>,
    engine_decode_samples: std::collections::VecDeque<(tokio::time::Instant, f64, u64)>,
    prefill_samples: std::collections::VecDeque<(tokio::time::Instant, u64)>,
    prefill_base: Option<u64>,
    last_prefill_at: Option<tokio::time::Instant>,
    last_pp_tok_s: Option<f32>,
}

impl LiveRateWindow {
    fn clear(&mut self) {
        *self = Self::default();
    }

    fn record_prefill(
        &mut self,
        completed: u64,
        cached_tokens: Option<u64>,
        elapsed_ms: Option<f64>,
        now: tokio::time::Instant,
    ) -> Option<f32> {
        if let (Some(cached), Some(ms)) = (cached_tokens, elapsed_ms) {
            let uncached = completed.saturating_sub(cached);
            self.last_prefill_at = Some(now);
            self.last_pp_tok_s = (uncached > 0 && ms.is_finite() && ms > 0.0)
                .then(|| uncached as f32 / (ms as f32 / 1000.0));
            return self.last_pp_tok_s;
        }
        if self.prefill_samples.back().is_some_and(|&(_, prev)| completed < prev) {
            self.prefill_samples.clear();
            self.prefill_base = None;
            self.last_prefill_at = None;
            self.last_pp_tok_s = None;
        }
        if self.prefill_samples.back().is_some_and(|&(_, prev)| prev == completed) {
            return self.pp_tok_s(now);
        }
        let base = *self.prefill_base.get_or_insert(completed);
        self.prefill_samples.push_back((now, completed));
        self.last_prefill_at = Some(now);
        while self.prefill_samples.len() > 2
            && self.prefill_samples.front().is_some_and(|&(ts, _)| now.saturating_duration_since(ts) > LIVE_RATE_WINDOW)
        {
            self.prefill_samples.pop_front();
        }
        if completed.saturating_sub(base) < PREFILL_FALLBACK_MIN_DELTA {
            self.last_pp_tok_s = None;
            return None;
        }
        if let (Some(&(oldest_t, oldest_c)), Some(&(newest_t, newest_c))) =
            (self.prefill_samples.front(), self.prefill_samples.back())
            && self.prefill_samples.len() >= 2 && newest_t > oldest_t
        {
            let dt = newest_t.saturating_duration_since(oldest_t).as_secs_f32();
            if dt > 0.0 {
                self.last_pp_tok_s = Some(newest_c.saturating_sub(oldest_c) as f32 / dt);
            }
        }
        self.last_pp_tok_s
    }

    fn pp_tok_s(&self, now: tokio::time::Instant) -> Option<f32> {
        let last = self.last_prefill_at?;
        (now.saturating_duration_since(last) <= LIVE_RATE_STALE).then_some(self.last_pp_tok_s).flatten()
    }

    fn record_decode_engine(&mut self, generated_tokens: u64, elapsed_ms: f64, now: tokio::time::Instant) -> Option<f32> {
        if !elapsed_ms.is_finite() || elapsed_ms < 0.0 {
            return self.tg_tok_s(now);
        }
        if self.engine_decode_samples.back().is_some_and(|&(_, pm, pg)| elapsed_ms < pm || generated_tokens < pg) {
            self.engine_decode_samples.clear();
        }
        if self.engine_decode_samples.is_empty() && generated_tokens > 1 && elapsed_ms > 0.0 {
            self.engine_decode_samples.push_back((now, 0.0, 1));
        }
        self.engine_decode_samples.push_back((now, elapsed_ms, generated_tokens));
        let win_ms = LIVE_RATE_WINDOW.as_secs_f64() * 1000.0;
        while self.engine_decode_samples.len() > 2
            && self.engine_decode_samples.front().is_some_and(|&(_, ms, _)| elapsed_ms - ms > win_ms)
        {
            self.engine_decode_samples.pop_front();
        }
        self.tg_tok_s(now)
    }

    fn record_decode(&mut self, now: tokio::time::Instant) -> Option<f32> {
        self.decode_samples.push_back((now, 1));
        while self.decode_samples.len() > 2
            && self.decode_samples.front().is_some_and(|&(ts, _)| now.saturating_duration_since(ts) > LIVE_RATE_WINDOW)
        {
            self.decode_samples.pop_front();
        }
        self.tg_tok_s(now)
    }

    fn tg_tok_s(&self, now: tokio::time::Instant) -> Option<f32> {
        if let (Some(&(_, old_ms, old_gen)), Some(&(new_t, new_ms, new_gen))) =
            (self.engine_decode_samples.front(), self.engine_decode_samples.back())
        {
            if now.saturating_duration_since(new_t) > LIVE_RATE_STALE {
                return None;
            }
            let (dt_s, d_tok) = ((new_ms - old_ms) / 1000.0, new_gen.saturating_sub(old_gen));
            return (self.engine_decode_samples.len() >= 2 && dt_s > 0.0 && d_tok > 0)
                .then(|| d_tok as f32 / dt_s as f32);
        }
        let (&(oldest_t, first), &(newest_t, _)) = (self.decode_samples.front()?, self.decode_samples.back()?);
        if now.saturating_duration_since(newest_t) > LIVE_RATE_STALE || self.decode_samples.len() < 2 || newest_t <= oldest_t {
            return None;
        }
        let sum: u64 = self.decode_samples.iter().map(|&(_, n)| n).sum();
        let dt = newest_t.saturating_duration_since(oldest_t).as_secs_f32();
        (dt > 0.0).then(|| sum.saturating_sub(first) as f32 / dt)
    }
}

#[derive(Default)]
struct Draft {
    /// Set once the step reported or streamed its first output.
    decoding: bool,
    /// When the first reasoning delta arrived, and when the first text delta ended it.
    thinking: Option<(Instant, Option<Instant>)>,
    /// When the request left, and when its first text or reasoning delta arrived.
    sent: Option<Instant>,
    first_output: Option<Instant>,
    live_rate: LiveRateWindow,
}

pub(super) struct LiveDraft {
    pub addr: SessionAddr,
    pub epoch: i64,
    pub step_base_seq: u64,
    pub reasoning: String,
    pub text: String,
    pub tools: Vec<tool_draft::ToolCallDraft>,
    pub tools_rev: u64,
    pub sealed: bool,
    tail: Option<i64>,
    dirty: bool,
    last_flushed: Option<tokio::time::Instant>,
    timing: Draft,
}

/// Timing metrics captured for one model generation step.
#[derive(Clone, Copy, Debug, Default)]
struct StepTiming {
    ttft_ms: Option<u64>,
    prefill_tokens: Option<u64>,
    prefill_ms: Option<u64>,
    decode_ms: Option<u64>,
    duration_ms: Option<u64>,
}

impl Draft {
    fn sent_now() -> Self {
        Self {
            sent: Some(Instant::now()),
            ..Self::default()
        }
    }

    fn step_timing(&self, usage: &Usage) -> StepTiming {
        let ttft_ms = self.sent.zip(self.first_output).map(|(sent, first)| {
            u64::try_from(first.saturating_duration_since(sent).as_millis()).unwrap_or(u64::MAX)
        });
        let decode_ms = usage.decode_ms.or_else(|| {
            self.first_output.map(|first| {
                u64::try_from(first.elapsed().as_millis()).unwrap_or(u64::MAX)
            })
        });
        let duration_ms = self
            .sent
            .map(|sent| u64::try_from(sent.elapsed().as_millis()).unwrap_or(u64::MAX));
        StepTiming {
            ttft_ms,
            prefill_tokens: usage.prefill_tokens,
            prefill_ms: usage.prefill_ms,
            decode_ms,
            duration_ms,
        }
    }

    /// The meta of the step's reply node: milliseconds to the first output, prefill and decode
    /// timings, and output tokens per second. A value the step cannot measure is left out, and
    /// `None` when nothing is known.
    fn reply_meta(&self, usage: &Usage) -> Option<Value> {
        let mut meta = serde_json::Map::new();
        if let (Some(sent), Some(first)) = (self.sent, self.first_output) {
            let ttft = first.saturating_duration_since(sent).as_millis();
            meta.insert(
                "ttft_ms".to_owned(),
                json!(u64::try_from(ttft).unwrap_or(u64::MAX)),
            );
        }
        let has_authoritative = usage.prefill_ms.is_some()
            || usage.prefill_tok_s.is_some()
            || usage.decode_ms.is_some()
            || usage.decode_tok_s.is_some();
        if self.first_output.is_none() && !has_authoritative {
            return None;
        }
        if let Some(tokens) = usage.prefill_tokens {
            meta.insert("prefill_tokens".to_owned(), json!(tokens));
        }
        if let Some(ms) = usage.prefill_ms {
            meta.insert("prefill_ms".to_owned(), json!(ms));
        }
        if let Some(rate) = usage.prefill_tok_s {
            let rounded = (f64::from(rate) * 10.0).round() / 10.0;
            meta.insert("prefill_tok_s".to_owned(), json!(rounded));
        }
        if let Some(tokens) = usage.output {
            meta.insert("decode_tokens".to_owned(), json!(tokens));
        }
        let decode_ms = usage.decode_ms.or_else(|| {
            self.first_output.map(|first| {
                u64::try_from(first.elapsed().as_millis()).unwrap_or(u64::MAX)
            })
        });
        if let Some(ms) = decode_ms {
            meta.insert("decode_ms".to_owned(), json!(ms));
        }
        // The first token arrived at `first`, so the fallback rate counts the tokens after it.
        // A step too short to measure leaves the rate out instead of a burst figure.
        let decode_tok_s = usage
            .decode_tok_s
            .map(|rate| (f64::from(rate) * 10.0).round() / 10.0)
            .or_else(|| {
                let first = self.first_output?;
                let decode_s = first.elapsed().as_secs_f64();
                let tokens = usage.output.filter(|&t| t >= 2)?;
                (decode_s >= MIN_RATE_WINDOW_S)
                    .then(|| ((tokens - 1) as f64 / decode_s * 10.0).round() / 10.0)
            });
        if let Some(rate) = decode_tok_s {
            meta.insert("decode_tok_s".to_owned(), json!(rate));
            meta.insert("tok_s".to_owned(), json!(rate));
        }
        (!meta.is_empty()).then_some(Value::Object(meta))
    }

    /// Milliseconds the step streamed reasoning, up to its first text or to now.
    fn thought_ms(&self) -> Option<u64> {
        self.thinking.map(|(start, end)| {
            let end = end.unwrap_or_else(Instant::now);
            u64::try_from(end.saturating_duration_since(start).as_millis()).unwrap_or(u64::MAX)
        })
    }
}

pub(crate) async fn drive(
    kernel: SessionKernel,
    addr: SessionAddr,
    start: RunStart,
    mut cancel: watch::Receiver<bool>,
) {
    let mut start = start;
    let outcome = async {
        kernel.freeze_memory_snapshot(start.session_id).await?;
        kernel.freeze_team_models_snapshot(start.session_id).await?;
        let mut driver = pin_driver(&kernel, &addr, &start, None).await?;
        let principal = Principal::root(start.run_id);
        step_loop(&kernel, &addr, &mut start, &mut cancel, principal, &mut driver).await
    }
    .await;
    finish_drive(&kernel, &addr, &start, outcome).await;
}

async fn finish_drive(
    kernel: &SessionKernel,
    addr: &SessionAddr,
    start: &RunStart,
    outcome: Result<End, KernelError>,
) {
    let done = matches!(outcome, Ok(End::Done(..)));
    let (title_claim, mut closed_envs, status, reason, error) = match outcome {
        Ok(End::Done(claim, envs)) => (claim, envs, None, None, None),
        Ok(End::Fenced) => (None, Vec::new(), Some("interrupted"), Some("forked"), None),
        Ok(End::Cancelled) => (None, Vec::new(), Some("aborted"), Some("cancelled"), None),
        Err(err) => (None, Vec::new(), Some("failed"), Some("failed"), Some(err)),
    };
    if let Some(status) = status {
        let (writer, addr, start) = (kernel.clone(), addr.clone(), start.clone());
        let closed = kernel.write_async(move |tx| {
            let mut envs = Vec::new();
            let failure = error
                .as_ref()
                .map(|err| super::sanitize_run_error(&err.to_string()).unwrap_or_else(|| "The run failed.".to_owned()));
            if let (Some(err), Some(message)) = (&error, &failure) {
                envs.push(tree::log(
                    tx,
                    start.session_id,
                    None,
                    &addr,
                    Some(start.run_id),
                    ServerEvent::Error {
                        code: err.code().to_owned(),
                        message: message.clone(),
                        pointer: None,
                    },
                )?);
            }
            envs.extend(writer.close_run(
                tx,
                &addr,
                start.run_id,
                start.epoch,
                status,
                reason,
                failure.as_deref(),
            )?);
            Ok(envs)
        }).await;
        match closed {
            Ok(envs) => closed_envs = envs,
            Err(err) => eprintln!("vf-harness: could not close run {}: {err}", start.run_id),
        }
    }
    lock(&kernel.inner.live).remove(&start.run_id);
    if addr.branch == "main" && kernel.is_member(start.session_id).unwrap_or(false) {
        let stopped = kernel.stop_run_jobs(addr, start).await;
        let stats = if stopped {
            kernel.member_write_stats(addr, start).await
        } else {
            None
        };
        kernel.member_idle(addr, start, stats);
        kernel.wake_team(start.session_id);
    }
    kernel.inner.run_closed.notify_waiters();
    // A listener that sees the run end may act on the team at once, so the end is broadcast
    // only after the run left the live set and woke its team.
    kernel.emit(closed_envs);
    if done {
        kernel.drain_pending_job_wake(addr);
    } else {
        kernel.clear_pending_job_wakes(addr);
    }
    // A finished turn may be the one that earns the session its generated title.
    if let Some(claim) = title_claim {
        kernel.spawn_title(addr, start.session_id, start.selection.as_ref(), claim);
    }
    if let Ok(snap) = kernel
        .pin_workspace(addr)
        .and_then(|snap| kernel.confine(start, snap))
        && snap.hooks(HookPoint::AfterRun).next().is_some()
        && let Ok(status) = kernel.with_db(|conn| {
            Ok(
                conn.query_row("SELECT status FROM run WHERE id=?1", [start.run_id], |r| {
                    r.get::<_, String>(0)
                })?,
            )
        })
        && matches!(
            status.as_str(),
            "done" | "aborted" | "failed" | "interrupted"
        )
    {
        let hooks = Hooks {
            kernel,
            addr,
            start,
            snap: &snap,
        };
        let _ = hooks
            .boundary(HookPoint::AfterRun, json!({"status":status}), None)
            .await;
    }
}

pub(super) fn admit_direct_plugin(
    conn: &rusqlite::Connection, session: &tree::SessionRow, default_mode: Option<PermissionMode>,
) -> Result<(), KernelError> {
    if session.archived {
        return Err(KernelError::Rejected { code: "session_archived", message: "the session is archived" });
    }
    if team::member_for(conn, session.id)?.is_some() || team::leads(conn, session.id)? {
        return Err(KernelError::Rejected { code: "team_session", message: "team sessions cannot run plugin actions" });
    }
    let mode = session.approval_mode.as_deref().map(|mode| {
        PermissionMode::parse(mode).ok_or_else(|| KernelError::Invalid("unknown session approval mode".into()))
    }).transpose()?.or(default_mode);
    if mode == Some(PermissionMode::Plan) {
        return Err(KernelError::Rejected { code: "plan_mode", message: "plan mode sessions cannot run plugin actions" });
    }
    Ok(())
}

impl SessionKernel {
    pub(super) async fn run_plugin_tool(&self, addr: SessionAddr, op: OpId, plugin: String, name: String,
        args: Value, summary: String) -> Result<super::Ack, KernelError>
    {
        self.reap_peers()?;
        if !args.is_object() || summary.trim().is_empty() || summary.len() > 16 * 1024 {
            return Err(KernelError::Invalid("plugin execution needs object arguments and a summary of up to 16 KiB".into()));
        }
        self.with_db(|conn| admit_direct_plugin(conn, &tree::session(conn, &addr.session)?, self.inner.permission_mode))?;
        self.refresh_workspace_plugins(&addr).await?;
        let request = super::op_fingerprint("run_plugin_tool", json!([addr, plugin, name, args, summary]));
        let call = ToolCallReq { call_id: format!("plugin-{}", uuid::Uuid::new_v4().simple()), name, args, thought: None };
        let (ack, events, run) = self.write(|tx| {
            let session = tree::session(tx, &addr.session)?;
            admit_direct_plugin(tx, &session, self.inner.permission_mode)?;
            if let Some(event) = tree::claim_op(tx, session.id, &op.0, &request)? {
                return Ok((super::duplicate_ack(&event), Vec::new(), None));
            }
            let branch = tree::branch(tx, session.id, &addr)?;
            if super::active_run(tx, session.id, &addr.branch)?.is_some() {
                return Err(KernelError::Busy(format!("branch {} already has a running turn", addr.branch)));
            }
            let snap = self.pin_workspace_in(tx, &addr)?;
            if !snap.tool_with_origin(&call.name).is_some_and(|(id, _, _)| id == plugin)
                || !snap.plugin_tool(&plugin, &call.name).is_some_and(|entry| entry.costly() && !entry.confirm())
            {
                return Err(KernelError::NotFound(format!("costly tool {} of plugin {plugin}", call.name)));
            }
            let nodes = vec![
                (NodeKind::User, None, None, None, summary.clone(), Some(json!({"source":"plugin_ui"}))),
                (NodeKind::ToolCall, None, None, Some(call.call_id.clone()), call.args.to_string(),
                    Some(json!({"tool":call.name,"args":call.args,"direct_plugin":plugin}))),
            ];
            let mut events = Vec::new();
            let (start, ids, op_event) = self.open_turn_in_tx(tx, &session, &addr, &branch, nodes,
                &[], Some(&op.0), None, self.capabilities.for_tool_retry(), false, &mut events)?;
            let ack = super::Ack {
                seq: super::seq_of(&events, op_event), run: Some(start.run_id), node: ids.first().copied(),
                branch: Some(addr.branch.clone()), status: Some("running".into()), duplicate: false, result: None,
            };
            let retry = super::tool_action::ToolRetry {
                start, call_node: ids[1], call, direct_plugin: Some(plugin),
            };
            Ok((ack, events, Some(retry)))
        })?;
        self.emit(events);
        if let Some(run) = run { self.start_tool_retry(addr, run); }
        Ok(ack)
    }

    pub(super) fn start_tool_retry(&self, addr: SessionAddr, retry: super::tool_action::ToolRetry) {
        let super::tool_action::ToolRetry {
            start,
            call_node,
            call,
            direct_plugin,
        } = retry;
        let (tx, rx) = watch::channel(false);
        let mut live = lock(&self.inner.live);
        if self.inner.shutdown_token.is_cancelled() {
            return;
        }
        live.insert(start.run_id, tx);
        let kernel = self.clone();
        self.inner.run_work.spawn(async move {
            let outcome = async {
                kernel.refresh_plugins(&addr, &start.workspace).await?;
                let snapshot = kernel.confine(&start, kernel.pin_workspace(&addr)?)?;
                let batch = WriterBatch::new(start.workspace.clone(), 1);
                let fenced = run_tool(
                    kernel.clone(),
                    addr.clone(),
                    start.clone(),
                    Principal::root(start.run_id),
                    snapshot,
                    call_node,
                    call,
                    batch.turn(0),
                    kernel
                        .team_budget(start.session_id)?
                        .map(|budget| Arc::new(SessionKernel::run_lane(&budget))),
                    rx.clone(),
                    direct_plugin.as_deref(),
                )
                .await?;
                drop(batch);
                if *rx.borrow() {
                    Ok(End::Cancelled)
                } else if fenced {
                    Ok(End::Fenced)
                } else if let IdleFinish::Done(claim, envs) =
                    kernel.finish_if_idle(&addr, &start, None, direct_plugin.is_none()).await?
                {
                    Ok(End::Done(claim, envs))
                } else {
                    Ok(End::Fenced)
                }
            }
            .await;
            finish_drive(&kernel, &addr, &start, outcome).await;
        });
    }
}

/// Whole milliseconds since `start`.
fn elapsed_ms(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}

async fn cancelled(rx: &mut watch::Receiver<bool>) {
    loop {
        if *rx.borrow_and_update() {
            return;
        }
        if rx.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
    }
}

enum ModelInterrupt {
    Cancelled,
    Preempted,
}

async fn wait_model_interrupt(
    rx: &mut watch::Receiver<bool>,
    kernel: &SessionKernel,
    run_id: i64,
    session_id: i64,
) -> Result<ModelInterrupt, KernelError> {
    loop {
        if *rx.borrow_and_update() {
            return Ok(ModelInterrupt::Cancelled);
        }
        if kernel.has_pending_human_inbound(run_id, session_id)? {
            return Ok(ModelInterrupt::Preempted);
        }
        if rx.changed().await.is_err() {
            return Ok(ModelInterrupt::Cancelled);
        }
    }
}

enum ApprovalInterrupt {
    Cancelled,
    Steered,
}

async fn wait_approval_interrupt(
    rx: &mut watch::Receiver<bool>,
    kernel: &SessionKernel,
    run_id: i64,
) -> Result<ApprovalInterrupt, KernelError> {
    loop {
        if *rx.borrow_and_update() {
            return Ok(ApprovalInterrupt::Cancelled);
        }
        if kernel.has_human_queued_steer(run_id)? {
            return Ok(ApprovalInterrupt::Steered);
        }
        if rx.changed().await.is_err() {
            return Ok(ApprovalInterrupt::Cancelled);
        }
    }
}

struct PinnedDriver {
    kernel: SessionKernel,
    addr: SessionAddr,
    start: RunStart,
    id: String,
    origin: Origin,
    grant: u64,
    provider: Arc<dyn LoopDriver>,
}

impl LoopDriver for PinnedDriver {
    fn available(&self) -> bool {
        self.provider.available()
            && self
                .kernel
                .pin_workspace(&self.addr)
                .and_then(|snap| self.kernel.confine(&self.start, snap))
                .is_ok_and(|snap| {
                snap.alternate_driver_with_origin()
                    .is_some_and(|(id, origin, provider)| {
                        id == self.id
                            && origin == self.origin
                            && Arc::ptr_eq(&provider, &self.provider)
                            && (origin != Origin::Project
                                || self.kernel.plugin_grant_revision(&self.addr, id).ok()
                                    == Some(self.grant))
                    })
            })
    }

    fn decide<'a>(
        &'a self,
        input: &'a DriverInput,
    ) -> crate::ext::BoxFuture<'a, Result<Directive, String>> {
        self.provider.decide(input)
    }
}

async fn pin_driver(
    kernel: &SessionKernel,
    addr: &SessionAddr,
    start: &RunStart,
    budget: Option<RunBudget>,
) -> Result<Driver, KernelError> {
    kernel.refresh_plugins(addr, &start.workspace).await?;
    let snap = kernel.confine(start, kernel.pin_workspace(addr)?)?;
    let alternate = snap
        .alternate_driver_with_origin()
        .and_then(|(id, origin, provider)| {
            let grant = if origin == Origin::Project {
                kernel.plugin_grant_revision(addr, id).ok()?
            } else {
                0
            };
            Some(Arc::new(PinnedDriver {
                kernel: kernel.clone(),
                addr: addr.clone(),
                start: start.clone(),
                id: id.to_owned(),
                origin,
                grant,
                provider,
            }) as Arc<dyn LoopDriver>)
        });
    let budget = budget.unwrap_or_else(|| RunBudget::root(*lock(&kernel.inner.loop_budget), start.max_model_calls));
    Ok(Driver::with_budget(snap.core_driver(), alternate, budget))
}

pub(super) fn owns_head(
    conn: &rusqlite::Connection,
    owner: &str,
    addr: &SessionAddr,
    start: &RunStart,
) -> Result<bool, KernelError> {
    Ok(conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM run r JOIN branch b ON b.session_id=r.session_id AND b.id=r.branch_id
        WHERE r.id=?1 AND r.epoch=?2 AND r.owner=?3 AND r.session_id=?4 AND r.branch_id=?5
        AND r.status IN ('running','parked') AND r.tail_node_id IS b.head_node_id)",
        params![start.run_id, start.epoch, owner, start.session_id, addr.branch], |r|r.get(0))?)
}

/// What the automatic handoff of a root run carries from one safe step to the next.
#[derive(Default)]
struct Handoffs {
    /// A handoff of this run failed. The run never tries again.
    failed: bool,
    /// The stream a team run took for a handoff, kept for the model step that follows it.
    permit: Option<StreamPermit>,
}

/// The safe step of a root run: its calls have settled and it has not adopted new input. Limits
/// set while it worked land first. Then a handoff checkpoint is written when the next request
/// reaches the effective line, and the run stops when it is past the hard line and no handoff
/// brings it under.
async fn safe_step(
    kernel: &SessionKernel,
    addr: &SessionAddr,
    start: &RunStart,
    snap: &RegistrySnapshot,
    handoffs: &mut Handoffs,
) -> Result<(), KernelError> {
    kernel.land_pending_limits(addr, start)?;
    let Some(gauge) = kernel.gauge(addr, start)? else {
        return Ok(());
    };
    let mut step = context::next_step(gauge.lines, gauge.used, gauge.floor, handoffs.failed);
    if step == context::Step::HandOff {
        let used = gauge.used.unwrap_or_default();
        let budget = kernel.team_budget(start.session_id)?;
        if let Some(budget) = &budget
            && handoffs.permit.is_none()
        {
            handoffs.permit = kernel.teams().stream_turn(budget.team).await;
        }
        let written = kernel
            .hand_off_in_run(addr, start, snap, used, handoffs.permit.as_ref())
            .await;
        step = match written {
            Ok(()) => match kernel.gauge(addr, start)? {
                Some(after) => context::next_step(after.lines, after.used, after.floor, true),
                None => context::Step::Continue,
            },
            Err(err) => {
                handoffs.failed = true;
                // The run goes on below the hard line, so the failure is only reported.
                let envs = kernel.write(|tx| {
                    Ok(vec![tree::log(
                        tx,
                        start.session_id,
                        None,
                        addr,
                        Some(start.run_id),
                        ServerEvent::Error {
                            code: "handoff".to_owned(),
                            message: format!("{}: {err}", err.code()),
                            pointer: None,
                        },
                    )?])
                })?;
                kernel.emit(envs);
                context::next_step(gauge.lines, gauge.used, gauge.floor, true)
            }
        };
    }
    if step == context::Step::Stop {
        return Err(KernelError::Rejected {
            code: "context_full",
            message: "the next request is past the hard context line and a handoff cannot bring it under",
        });
    }
    Ok(())
}

async fn prepare_step(
    kernel: &SessionKernel,
    addr: &SessionAddr,
    start: &RunStart,
    snap: &mut RegistrySnapshot,
    first: bool,
    initial: bool,
    handoffs: Option<&mut Handoffs>,
) -> Result<bool, KernelError> {
    if !first {
        kernel.refresh_plugins(addr, &start.workspace).await?;
        *snap = kernel.confine(
            start,
            kernel
                .pin_workspace(addr)?
                .with_session_guards(&start.inherited_guards),
        )?;
    }
    // New input waits until a handoff it would crowd out is written.
    if let Some(handoffs) = handoffs {
        safe_step(kernel, addr, start, snap, handoffs).await?;
    }
    let mut inputs = Vec::new();
    if initial && snap.hooks(HookPoint::OnInput).next().is_some() {
        inputs.push(kernel.with_db(|conn| {
            conn.query_row(
                "SELECT tail_node_id FROM run WHERE id=?1",
                [start.run_id],
                |r| r.get::<_, i64>(0),
            )
            .map_err(Into::into)
        })?);
    }
    let mut steered = kernel.consume_steer(addr, start).await?;
    // Posts that arrived while the run worked join it here, before the next model step.
    steered.extend(kernel.adopt_posts(addr, start)?);
    let has_steer = !steered.is_empty();
    inputs.extend(steered);
    if snap.hooks(HookPoint::OnInput).next().is_some() {
        let hooks = Hooks {
            kernel,
            addr,
            start,
            snap,
        };
        for id in inputs {
            let user = kernel.with_db(|conn| tree::node(conn, &addr.session, id))?;
            if user.kind != NodeKind::User {
                continue;
            }
            let steered = user.meta.as_ref().is_some_and(|m| m["steered"] == true);
            let input = json!({"text":user.body, "steered":steered});
            hooks.boundary(HookPoint::OnInput, input, Some(id)).await?;
        }
    }
    Ok(has_steer)
}

async fn step_loop(
    kernel: &SessionKernel,
    addr: &SessionAddr,
    start: &mut RunStart,
    cancel: &mut watch::Receiver<bool>,
    principal: Principal,
    driver: &mut Driver,
) -> Result<End, KernelError> {
    let mut phase = DriverPhase::Ready;
    let mut flow: Option<super::hooks::Flow> = None;
    let mut calls: Vec<(i64, ToolCallReq)> = Vec::new();
    let mut step = 0_u64;
    let mut first = true;
    let root_main = principal.is_root() && addr.branch == "main";
    let team_ctx = root_main
        .then(|| kernel.member_team_ctx(start.session_id))
        .flatten();
    // The lane of a team member, found on its first piece of work, and the tokens its last
    // model step used.
    let mut lane: Option<Arc<RunLane>> = None;
    let mut estimate = 0_u64;
    // Only the root run hands off. A subtask works on its own branch inside the parent's turn.
    let mut handoffs = principal.is_root().then(Handoffs::default);
    // A team run that already reported since its last incoming message and then only fails to
    // send again ends instead of looping. The marks reset when a new message comes.
    let (mut inbound, mut reported, mut failed_sends) = (0_i64, false, 0_u8);
    let mut snap = kernel.confine(
        start,
        kernel
            .pin_workspace(addr)?
            .with_session_guards(&start.inherited_guards),
    )?;
    'driver: loop {
        if *cancel.borrow() {
            return Ok(End::Cancelled);
        }
        if !kernel.owns_run(addr, start)? {
            return Ok(End::Fenced);
        }
        if phase == DriverPhase::Ready {
            tokio::select! {
                biased;
                () = cancelled(cancel) => return Ok(End::Cancelled),
                steered = prepare_step(kernel, addr, start, &mut snap, first, first && principal.is_root(), handoffs.as_mut()) => {
                    if steered? {flow=None;}
                }
            }
            first = false;
        }
        let pending = calls.len();
        let mut next = tokio::select! {
            biased;
            () = cancelled(cancel) => return Ok(End::Cancelled),
            next = driver.decide(phase, pending) => next?,
        };
        let override_flow = flow
            .take()
            .filter(|proposal| proposal.current(kernel, addr));
        let original = if let Some(proposal) = &override_flow {
            let checked = driver.check(phase, pending, proposal.directive.clone())?;
            Some(std::mem::replace(&mut next, checked))
        } else {
            None
        };
        if *cancel.borrow() {
            return Ok(End::Cancelled);
        }
        if !kernel.owns_run(addr, start)? {
            return Ok(End::Fenced);
        }
        // A continuation starts a new step even when the driver did not visit Ready.
        // A pending tool batch, in contrast, belongs to the request that produced it.
        if phase == DriverPhase::ModelComplete && matches!(next, CheckedDirective::CallModel) {
            let steered = tokio::select! {
                biased;
                () = cancelled(cancel) => return Ok(End::Cancelled),
                result = prepare_step(kernel, addr, start, &mut snap, false, false, handoffs.as_mut()) => result?,
            };
            // A steer supplies its own reason to continue. Otherwise an expired
            // hook restores the pending driver decision, which may itself be stale.
            if steered {
                next = driver.check(DriverPhase::Ready, pending, Directive::CallModel {})?;
            } else if !override_flow.is_some_and(|proposal| proposal.current(kernel, addr)) {
                next = tokio::select! {
                    biased;
                    () = cancelled(cancel) => return Ok(End::Cancelled),
                    decision = driver.revalidate_decision(phase, pending, original.unwrap_or(next)) => decision?,
                };
            }
            if !kernel.owns_run(addr, start)? {
                return Ok(End::Fenced);
            }
        }
        if matches!(next, CheckedDirective::Park)
            && (!start.capabilities.interactive_questions || kernel.is_member(start.session_id)?)
        {
            driver.disable_alternate();
            next = tokio::select! {
                biased;
                () = cancelled(cancel) => return Ok(End::Cancelled),
                next = driver.decide(phase, pending) => next?,
            };
            if !kernel.owns_run(addr, start)? {
                return Ok(End::Fenced);
            }
            if matches!(next, CheckedDirective::Park) {
                return Err(KernelError::Invalid(
                    "this host cannot resume a parked driver".into(),
                ));
            }
        }
        let hooks = Hooks {
            kernel,
            addr,
            start,
            snap: &snap,
        };
        if let Some(limit) = driver.charge(&next, pending)? {
            for (node, call) in calls.drain(..) {
                let fenced = kernel.commit_result(
                    addr, start, node, &call, ToolOutput::error(limit), Some(Denial::Rejected),
                ).await?;
                if fenced {
                    return Ok(End::Fenced);
                }
            }

            let max_turns = start.max_model_calls.is_some() && limit == loop_driver::MODEL_LIMIT;
            let summary = if principal.is_root() && !max_turns {
                let (request, _, _, registry_rev) = kernel.build_request(addr, start).await?;
                let mut request = super::handoff::build_handoff(request, false);
                if let Some(Message::User { text, .. }) = request.messages.last_mut() {
                    *text = format!("The run reached its budget. {text}");
                }
                let call = kernel.inner.model.complete(request, &|_| {});
                tokio::select! {
                    biased;
                    () = cancelled(cancel) => return Ok(End::Cancelled),
                    result = kernel.side_request(start.session_id, registry_rev, estimate, None, call) => {
                        result.ok().and_then(|(turn, gen_id)| {
                            (!turn.text.trim().is_empty()).then_some((turn.text, gen_id))
                        })
                    }
                }
            } else {
                None
            };

            if *cancel.borrow() {
                return Ok(End::Cancelled);
            }
            let closed = kernel.write(|tx| {
                if !owns_head(tx, kernel.owner(), addr, start)? {
                    return Ok(None);
                }
                let mut envs = Vec::new();
                if max_turns {
                    envs.push(tree::log(
                        tx, start.session_id, None, addr, Some(start.run_id),
                        ServerEvent::Error {
                            code: "driver_budget".into(),
                            message: limit.into(),
                            pointer: None,
                        },
                    )?);
                } else {
                    let (text, gen_id) = match summary {
                        Some((text, gen_id)) => (text, Some(gen_id)),
                        None => ("The run stopped at its budget. Continue from this conversation.".to_owned(), None),
                    };
                    append_chain(tx, addr, start, vec![(
                        NodeKind::Assistant, gen_id, None, None, text,
                        Some(json!({"source":"driver"})),
                    )], &[], &mut envs)?;
                }
                envs.extend(kernel.close_run(
                    tx,
                    addr,
                    start.run_id,
                    start.epoch,
                    if max_turns { "failed" } else { "done" },
                    Some("driver_budget"),
                    max_turns.then_some(limit),
                )?);
                Ok(Some(envs))
            })?;
            return Ok(match closed {
                Some(envs) => End::Done(None, envs),
                None => End::Fenced,
            });
        }
        phase = DriverPhase::Ready;
        // A stream taken for a handoff serves only the model step right after it.
        let handoff_stream = handoffs
            .as_mut()
            .and_then(|handoffs| handoffs.permit.take());
        match next {
            CheckedDirective::CallModel => {
                step += 1;
                let input = json!({"step":step});
                tokio::select! {
                    biased;
                    () = cancelled(cancel) => return Ok(End::Cancelled),
                    outcome = hooks.boundary(HookPoint::PreRequest, input, None) => { outcome?; }
                }
                if !kernel.owns_run(addr, start)? {
                    return Ok(End::Fenced);
                }
                // A team member works in a lane of its team, holds the step's tokens and, when the
                // host bounds the streams, waits for one. A cancel or a failure gives all back.
                let budget = kernel.team_budget(start.session_id)?;
                if lane.is_none() {
                    lane = budget
                        .as_ref()
                        .map(|budget| Arc::new(SessionKernel::run_lane(budget)));
                }
                let _work = match &lane {
                    Some(lane) => Some(tokio::select! {
                        biased;
                        () = cancelled(cancel) => return Ok(End::Cancelled),
                        work = lane.enter(kernel.teams()) => work,
                    }),
                    None => None,
                };
                let hold = budget
                    .as_ref()
                    .map(|budget| kernel.hold_tokens(budget, estimate))
                    .transpose()?;
                let _stream = match (&budget, handoff_stream) {
                    (Some(_), Some(permit)) => Some(permit),
                    (Some(budget), None) => tokio::select! {
                        biased;
                        () = cancelled(cancel) => return Ok(End::Cancelled),
                        permit = kernel.teams().stream_turn(budget.team) => permit,
                    },
                    (None, _) => None,
                };
                if let Some((team, name)) = team_ctx.as_ref() {
                    kernel.member_activity_cached(
                        *team,
                        &addr.session,
                        name,
                        start.run_id,
                        Some((TeamActivityKind::Thinking, "Thinking")),
                        None,
                        false,
                    );
                }
                let mut parse_retry_hint: Option<String> = None;
                let mut attempt = 0;
                let mut overflow_retried = false;
                let (turn, draft) = loop {
                    let (mut req, step_base_seq, tail, _) = kernel.build_request(addr, start).await?;
                    if let Some(hint) = parse_retry_hint.take() {
                        let hint = match hint.trim() {
                            "" | crate::builtin::llm::STREAM_ERROR => String::new(),
                            detail => format!(" ({})", team::sanitize_reminder_tag(detail)),
                        };
                        let reminder = format!(
                            "\n\n<system-reminder>\nYour previous response failed to parse{hint}. Reply again with complete tool framing and arguments that match the JSON schema, using lowercase true or false for booleans.\n</system-reminder>"
                        );
                        match req.messages.last_mut() {
                            Some(Message::ToolResult { content, .. } | Message::User { text: content, .. }) => content.push_str(&reminder),
                            _ => req.messages.push(Message::User { text: reminder, steered: false, images: Vec::new() }),
                        }
                    }
                    let draft = kernel.begin_live_draft(addr, start, step_base_seq, tail);
                    let writing = std::sync::atomic::AtomicBool::new(false);
                    let sink = |delta| {
                        if let Some((team, name)) = team_ctx.as_ref()
                            && matches!(&delta, Delta::Text(text) if !text.is_empty())
                            && !writing.swap(true, std::sync::atomic::Ordering::Relaxed)
                        {
                            kernel.member_activity_cached(
                                *team,
                                &addr.session,
                                name,
                                start.run_id,
                                Some((TeamActivityKind::Writing, "Writing")),
                                None,
                                false,
                            );
                        }
                        kernel.on_delta_with_team(addr, start, &draft, step_base_seq, team_ctx.as_ref(), delta);
                    };
                    kernel.send_progress(addr, start, Some(step_base_seq), Progress::stage(RunProgressStage::Prefilling));
                    if let Some((team, name)) = team_ctx.as_ref() {
                        kernel.member_telemetry(
                            *team,
                            &addr.session,
                            name,
                            start.run_id,
                            Some(TeamLiveTelemetry {
                                stage: Some(TeamLiveStage::Prefilling),
                                ..TeamLiveTelemetry::default()
                            }),
                        );
                    }
                    let result = tokio::select! {
                        biased;
                        interrupt = wait_model_interrupt(cancel, kernel, start.run_id, start.session_id) => {
                            match interrupt? {
                                ModelInterrupt::Cancelled => return Ok(End::Cancelled),
                                ModelInterrupt::Preempted => {
                                    if !kernel.bump_run_epoch(addr, start).await? {
                                        return Ok(End::Fenced);
                                    }
                                    continue 'driver;
                                }
                            }
                        }
                        turn = kernel.inner.model.complete(req, &sink) => turn,
                    };
                    if let Some((team, name)) = team_ctx.as_ref() {
                        kernel.member_telemetry(*team, &addr.session, name, start.run_id, None);
                    }
                    match result {
                        Ok(turn) => break (turn, draft),
                        Err(_) if *cancel.borrow() => return Ok(End::Cancelled),
                        Err(err) if err.kind == "output_parse_error" && attempt < MAX_OUTPUT_PARSE_RETRIES => {
                            if !kernel.bump_run_epoch(addr, start).await? {
                                return Ok(End::Fenced);
                            }
                            parse_retry_hint = Some(err.message);
                            attempt += 1;
                        }
                        Err(err)
                            if handoffs.is_some()
                                && !overflow_retried
                                && super::handoff::is_context_overflow_error(&err) =>
                        {
                            overflow_retried = true;
                            if !kernel.bump_run_epoch(addr, start).await? {
                                return Ok(End::Fenced);
                            }
                            let used = kernel
                                .gauge(addr, start)?
                                .and_then(|g| g.used)
                                .unwrap_or(estimate);
                            kernel
                                .hand_off_in_run_with_options(
                                    addr,
                                    start,
                                    &snap,
                                    used,
                                    _stream.as_ref(),
                                    true,
                                    true,
                                )
                                .await?;
                        }
                        Err(err) => return Err(KernelError::Model { kind: err.kind, message: err.message }),
                    }
                };
                let (thought_ms, reply_meta, step_timing) = {
                    let d = lock(&draft);
                    (
                        d.timing.thought_ms(),
                        d.timing.reply_meta(&turn.usage),
                        d.timing.step_timing(&turn.usage),
                    )
                };
                let (committed, fenced) = kernel.commit_turn(
                    addr,
                    start,
                    &snap,
                    &turn,
                    thought_ms,
                    reply_meta,
                    step_timing,
                ).await?;
                if let Some((team, name)) = team_ctx.as_ref() {
                    kernel.member_refresh_metrics(
                        *team,
                        &addr.session,
                        name,
                        start.run_id,
                        start.session_id,
                        addr,
                    );
                }
                if let Some(hold) = hold {
                    estimate = hold.settle(budget::spent_tokens(&turn.usage));
                }
                if fenced {
                    return Ok(End::Fenced);
                }
                calls = committed;
                if !calls.is_empty()
                    && kernel.has_pending_human_inbound(start.run_id, start.session_id)?
                {
                    if kernel.skip_superseded_calls(addr, start, std::mem::take(&mut calls)).await? {
                        return Ok(End::Fenced);
                    }
                    phase = DriverPhase::Ready;
                    continue 'driver;
                }
                if calls.is_empty() {
                    phase = DriverPhase::ModelComplete;
                    let input = json!({"text":turn.text});
                    let hooks = Hooks { kernel, addr, start, snap: &snap };
                    flow = tokio::select! {
                        biased;
                        () = cancelled(cancel) => return Ok(End::Cancelled),
                        outcome = hooks.boundary(HookPoint::OnYield, input, None) => outcome?,
                    };
                } else {
                    phase = DriverPhase::ToolsPending;
                }
            }
            CheckedDirective::RunTools => {
                let names: Vec<&str> = calls.iter().map(|(_, call)| call.name.as_str()).collect();
                kernel.send_progress(
                    addr,
                    start,
                    None,
                    Progress {
                        detail: Some(names.join(", ")),
                        ..Progress::stage(RunProgressStage::RunningTool)
                    },
                );
                let mut activity = calls
                    .iter()
                    .enumerate()
                    .map(|(index, (_, call))| {
                        let path = call.args.get("path").and_then(Value::as_str);
                        let hint = if let Some(pattern) = call.args.get("pattern").and_then(Value::as_str) {
                            match path.filter(|p| !p.is_empty() && *p != ".") {
                                Some(path) => Some(format!("{pattern} in {path}")),
                                None => Some(pattern.to_owned()),
                            }
                        } else {
                            path.or_else(|| call.args.get("file").and_then(Value::as_str))
                                .or_else(|| call.args.get("command").and_then(Value::as_str))
                                .or_else(|| call.args.get("cmd").and_then(Value::as_str))
                                .map(str::to_owned)
                        };
                        let summary = hint.filter(|hint| !hint.trim().is_empty())
                            .unwrap_or_else(|| call.name.clone());
                        (index, summary)
                    })
                    .collect::<std::collections::BTreeMap<_, _>>();
                if let Some((team, name)) = team_ctx.as_ref() {
                    if let Some((_, summary)) = activity.first_key_value() {
                        kernel.member_activity_cached(
                            *team,
                            &addr.session,
                            name,
                            start.run_id,
                            Some((TeamActivityKind::Tool, summary)),
                            None,
                            true,
                        );
                    } else {
                        kernel.member_telemetry(*team, &addr.session, name, start.run_id, None);
                    }
                }
                let writes = calls.iter().any(|(_, call)| {
                    snap.tool_with_origin(&call.name)
                        .is_some_and(|(_, _, tool)| {
                            matches!(tool.spec().class, ExecClass::FsWrite | ExecClass::Shell)
                        })
                });
                let mut tasks = JoinSet::new();
                let mut batch = Vec::with_capacity(pending);
                let writers = WriterBatch::new(start.workspace.clone(), pending);
                for (index, (call_node, call)) in calls.drain(..).enumerate() {
                    batch.push((call_node, call.call_id.clone(), call.name.clone()));
                    if lane.is_none() {
                        lane = kernel
                            .team_budget(start.session_id)?
                            .map(|budget| Arc::new(SessionKernel::run_lane(&budget)));
                    }
                    let (kernel, addr, start, principal, snap, turn, lane, cancel) = (
                        kernel.clone(),
                        addr.clone(),
                        start.clone(),
                        principal.clone(),
                        snap.clone(),
                        writers.turn(index),
                        lane.clone(),
                        cancel.clone(),
                    );
                    tasks.spawn(async move {
                        let result = run_tool(
                            kernel, addr, start, principal, snap, call_node, call, turn, lane,
                            cancel, None,
                        )
                        .await;
                        (index, result)
                    });
                }
                // Each worker observes cancellation. Drain it so an already completed
                // call can commit its receipt even if a decorator was still waiting.
                let mut fenced = false;
                while let Some(result) = tasks.join_next().await {
                    let (index, result) = result
                        .map_err(|err| KernelError::Invalid(format!("tool task failed: {err}")))?;
                    fenced |= result?;
                    let displayed = activity
                        .first_key_value()
                        .is_some_and(|(key, _)| *key == index);
                    activity.remove(&index);
                    if let Some((team, name)) = team_ctx.as_ref() {
                        if displayed {
                            let next = activity
                                .first_key_value()
                                .map(|(_, summary)| (TeamActivityKind::Tool, summary.as_str()));
                            kernel.member_activity_cached(
                                *team,
                                &addr.session,
                                name,
                                start.run_id,
                                next,
                                None,
                                true,
                            );
                        }
                        kernel.member_refresh_context(*team, &addr.session, name, start.run_id, addr);
                    }
                }
                // The batch has ended, so its writer lease goes before any hook, model step or
                // subtask can make the run wait.
                drop(writers);
                if let Some((team, name)) = team_ctx.as_ref()
                    && writes
                {
                    let stats = kernel.member_write_stats(addr, start).await;
                    kernel.member_activity_cached(
                        *team,
                        &addr.session,
                        name,
                        start.run_id,
                        None,
                        stats,
                        true,
                    );
                }
                if *cancel.borrow() {
                    return Ok(End::Cancelled);
                }
                if fenced || !kernel.owns_run(addr, start)? {
                    return Ok(End::Fenced);
                }
                let waits: Vec<i64> = batch
                    .iter()
                    .filter(|(_, _, name)| name == WAIT_FOR)
                    .map(|(call_node, _, _)| *call_node)
                    .collect();
                let outcomes = if root_main && kernel.is_member(start.session_id)? {
                    Some(kernel.send_outcomes(start.session_id, &batch)?)
                } else {
                    None
                };
                if snap.hooks(HookPoint::AfterTools).next().is_some() {
                    let results = kernel.batch_results(addr, start, batch)?;
                    tokio::select! {
                        biased;
                        () = cancelled(cancel) => return Ok(End::Cancelled),
                        outcome = hooks.boundary(HookPoint::AfterTools, results, None) => flow = outcome?,
                    }
                }
                // A member that asked to wait ends its turn here, unless a post already came.
                if kernel.waited(&waits)?
                    && let IdleFinish::Done(claim, envs) = kernel
                        .finish_if_idle(addr, start, None, principal.is_root()).await?
                {
                    return Ok(End::Done(claim, envs));
                }
                if let Some((last, sent, failed, other)) = outcomes {
                    if last != inbound {
                        (inbound, reported, failed_sends) = (last, false, 0);
                    }
                    if sent || other {
                        failed_sends = 0;
                    } else if failed {
                        failed_sends = failed_sends.saturating_add(1);
                    }
                    reported |= sent;
                    if reported
                        && failed_sends >= 2
                        && let IdleFinish::Done(claim, envs) =
                            kernel.finish_if_idle(addr, start, None, true).await?
                    {
                        return Ok(End::Done(claim, envs));
                    }
                }
            }
            CheckedDirective::Park => {
                if let Some(end) = kernel.park(&hooks, cancel).await? {
                    return Ok(end);
                }
            }
            CheckedDirective::SpawnSubtask { prompt } => {
                if let Some(end) =
                    subtask::run(kernel, addr, start, cancel, &principal, driver, prompt).await?
                {
                    return Ok(end);
                }
            }
            CheckedDirective::Finish | CheckedDirective::AwaitUser { .. } => {
                let question = match next {
                    CheckedDirective::AwaitUser { question } => Some(question),
                    _ => None,
                };
                if let IdleFinish::Done(claim, envs) = kernel
                    .finish_if_idle(addr, start, question, principal.is_root()).await?
                {
                    return Ok(End::Done(claim, envs));
                }
            }
        }
    }
}

/// The context of the next request of a run: its lines, its estimated input and the input a
/// handoff cannot go below.
struct Gauge {
    lines: context::Lines,
    used: Option<u64>,
    floor: Option<u64>,
}

/// The preset a team run works under and the sandbox boundary it gives in the run's workspace.
struct TeamRun {
    preset: RunPolicy,
    boundary: SandboxPolicy,
}

impl SessionKernel {
    /// Measures the next request of the run `start` on its model path. A reported input counts
    /// only from the generation of a model step on that path, so a checkpoint resets it, and the
    /// text after that step adds its estimate. Before any step on the path the whole text is the
    /// estimate. `None` without a selected model.
    fn gauge(&self, addr: &SessionAddr, start: &RunStart) -> Result<Option<Gauge>, KernelError> {
        let Some(selection) = &start.selection else {
            return Ok(None);
        };
        let (user, _) = self.user_limits(&selection.model);
        let window = self
            .cached_model_windows()
            .and_then(|windows| windows.get(&selection.model).copied().flatten());
        self.with_db(|conn| {
            let tail: Option<i64> = conn.query_row(
                "SELECT tail_node_id FROM run WHERE id = ?1",
                [start.run_id],
                |row| row.get(0),
            )?;
            let full = tree::path(conn, &addr.session, tail)?;
            let policy = context::resolve_policy(&[
                (context::LimitSource::User, user),
                (context::LimitSource::Branch, super::branch_limits(&full)),
            ]);
            let (used, floor) = super::path_input(conn, addr, tail)?;
            Ok(Some(Gauge {
                lines: context::lines(window, policy.cap, policy.ratio, policy.reserve),
                used,
                floor,
            }))
        })
    }

    /// Appends the context limits set while the run worked as a setting after its tail, so the
    /// steps that follow use them. Most steps find none, and those only read, so a step never
    /// queues for the write lock without a setting to land.
    fn land_pending_limits(&self, addr: &SessionAddr, start: &RunStart) -> Result<(), KernelError> {
        let waiting = self.with_db(|conn| {
            super::pending_limits(conn, start.session_id, &addr.branch).map(|p| p.is_some())
        })?;
        if !waiting {
            return Ok(());
        }
        let envs = self.write(|tx| {
            let mut envs = Vec::new();
            if !owns_head(tx, self.owner(), addr, start)? {
                return Ok(envs);
            }
            let Some(pending) = super::pending_limits(tx, start.session_id, &addr.branch)? else {
                return Ok(envs);
            };
            super::set_pending_limits(tx, start.session_id, &addr.branch, None)?;
            let (tail, _) = run_tail(tx, start.run_id)?;
            let path = tree::path(tx, &addr.session, tail)?;
            let meta = json!({
                "source": super::CONTEXT_KEY,
                "limits": super::branch_limits(&path).merged(pending),
            });
            let setting = (
                NodeKind::Config,
                None,
                None,
                None,
                super::CONTEXT_KEY.to_owned(),
                Some(meta),
            );
            append_chain(tx, addr, start, vec![setting], &[], &mut envs)?;
            Ok(envs)
        })?;
        self.emit(envs);
        Ok(())
    }

    /// Reads the preset of the run's session. Membership and its team never change, so every
    /// read during the run returns the preset the run started with.
    fn team_run(&self, start: &RunStart) -> Result<Option<TeamRun>, KernelError> {
        let Some(preset) = self.with_db(|conn| team::run_policy(conn, start.session_id))? else {
            return Ok(None);
        };
        let boundary = self
            .inner
            .plugin_host
            .run_boundary(&start.workspace, preset)?;
        Ok(Some(TeamRun { preset, boundary }))
    }

    /// Confines a snapshot to the run. A team run never borrows a plugin published under a
    /// wider boundary than its own. A run in plan mode borrows none published under a boundary
    /// wider than read-only, so their hooks, driver and tools stay out of the run.
    fn confine(
        &self,
        start: &RunStart,
        snap: RegistrySnapshot,
    ) -> Result<RegistrySnapshot, KernelError> {
        Ok(match self.team_run(start)? {
            Some(team) => snap.for_run(&team.boundary),
            None if self.with_db(|conn| self.plan_mode(conn, start.session_id))? => {
                snap.for_run(&SandboxPolicy::read_only())
            }
            None => snap,
        })
    }

    /// What the next request of the run shows the model. Plan mode keeps the same tools and
    /// sections, so the request keeps its prefix when the mode changes. A team run sees only
    /// what its boundary lets it use.
    pub(super) fn prompt_snapshot_in(
        &self,
        conn: &rusqlite::Connection,
        addr: &SessionAddr,
        session_id: i64,
        guards: &[crate::ext::Contribution],
    ) -> Result<PromptSnapshot, KernelError> {
        let mut snap = self.pin_workspace_in(conn, addr)?.with_session_guards(guards);
        if let Some(preset) = team::run_policy(conn, session_id)? {
            let session = tree::session(conn, &addr.session)?;
            let boundary = self.inner.plugin_host.run_boundary(Path::new(&session.workspace_root), preset)?;
            snap = snap.for_run(&boundary);
        }
        let mut tools = snap.tools();
        retain_session_tools(conn, session_id, &mut tools, &snap)?;
        if !self.capabilities.background_jobs {
            tools.retain(|tool| tool.name != SESSION_SEND);
        }
        if addr.branch != "main" {
            tools.retain(|tool| !matches!(tool.name.as_str(), SESSION_SEND | SESSION_ARCHIVE));
        }
        Ok(PromptSnapshot { rev: snap.rev, tools, sections: snap.sections() })
    }

    fn owns_run(&self, addr: &SessionAddr, start: &RunStart) -> Result<bool, KernelError> {
        self.with_db(|conn| owns_head(conn, self.owner(), addr, start))
    }

    // Subscribe first so a move by another process cannot slip between the
    // ownership check and the wait. Running tools still drain their receipts.
    async fn lost_head(&self, addr: &SessionAddr, start: &RunStart) -> Result<(), KernelError> {
        let mut events = self.subscribe(addr, super::Cursor::Live)?;
        if self.owns_run(addr, start)? {
            while let Some(event) = events.next().await {
                if event.run == Some(start.run_id)
                    && matches!(
                        event.ev,
                        ServerEvent::RunState {
                            phase: RunPhase::Fenced | RunPhase::Interrupted,
                            ..
                        }
                    )
                {
                    break;
                }
            }
        }
        Ok(())
    }

    fn batch_results(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        batch: Vec<(i64, String, String)>,
    ) -> Result<Value, KernelError> {
        self.with_db(|conn| {
            let tail = conn.query_row("SELECT tail_node_id FROM run WHERE id=?1", [start.run_id], |r|r.get(0))?;
            let nodes = tree::path(conn, &addr.session, tail)?;
            let results = batch.into_iter().map(|(id, call_id, tool)| {
                let node = nodes.iter().rev().find(|node| node.kind == NodeKind::ToolResult && node.call_node_id == Some(id))
                    .ok_or_else(||KernelError::Invalid("missing tool result".into()))?;
                let is_error = node.meta.as_ref().is_some_and(|m| m["is_error"] == true);
                Ok(json!({"tool":tool,"call_id":call_id,"content":node.body,"is_error":is_error}))
            }).collect::<Result<Vec<_>,KernelError>>()?;
            Ok(json!({"results":results}))
        })
    }

    async fn park(
        &self,
        hooks: &Hooks<'_>,
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<Option<End>, KernelError> {
        let start = hooks.start;
        let addr = hooks.addr;
        let parked = self.write(|tx| {
            if !owns_head(tx,self.owner(),addr,start)? { return Ok(None); }
            let key:String = tx.query_row(
                "UPDATE run SET status='parked', turn_key=COALESCE(turn_key,?1), updated_ms=?2 WHERE id=?3 RETURNING turn_key",
                params![uuid::Uuid::new_v4().to_string(),db::now_ms(),start.run_id],|r|r.get(0))?;
            let event = tree::log(tx,start.session_id,None,addr,Some(start.run_id),ServerEvent::RunState {
                session_uid:addr.session.clone(), branch_id:addr.branch.clone(),
                run_id:start.run_id, epoch:start.epoch.max(0) as u64,
                phase:vf_harness_proto::events::RunPhase::Parked,
                turn_key:Some(key.clone()),
                resume_turn_key:Some(key.clone()),
            })?;
            Ok(Some((key,event)))
        })?;
        let Some((key, event)) = parked else {
            return Ok(Some(End::Fenced));
        };
        self.emit(vec![event]);
        let input = json!({"turn_key":key});
        tokio::select! {
            biased;
            () = cancelled(cancel) => return Ok(Some(End::Cancelled)),
            outcome = hooks.boundary(HookPoint::Park, input, None) => { outcome?; }
        }
        loop {
            if *cancel.borrow_and_update() {
                return Ok(Some(End::Cancelled));
            }
            if !self.owns_run(addr, start)? {
                return Ok(Some(End::Fenced));
            }
            let queued = self.has_any_queued_steer(start.run_id)?;
            if queued {
                self.unpark(addr, start)?;
                return Ok(None);
            }
            // A different process may enqueue input or move the branch.
            tokio::select! {
                _ = tokio::time::sleep(self.inner.log_poll) => (),
                changed = cancel.changed() => if changed.is_err() {return Ok(Some(End::Cancelled));},
            }
        }
    }
}
#[allow(clippy::too_many_arguments)]
async fn run_tool(
    kernel: SessionKernel,
    addr: SessionAddr,
    start: RunStart,
    principal: Principal,
    snap: RegistrySnapshot,
    call_node: i64,
    call: ToolCallReq,
    turn: WriterTurn,
    lane: Option<Arc<RunLane>>,
    mut cancel: watch::Receiver<bool>,
    direct_plugin: Option<&str>,
) -> Result<bool, KernelError> {
    if !kernel.owns_run(&addr, &start)? {
        return Ok(true);
    }
    let team = kernel.team_run(&start)?;
    let capabilities = team.as_ref().map_or(start.capabilities, |team| super::HostCapabilities::for_team(team.preset.access));
    // Read once per call so a mode a person switches during the run governs every later call.
    let approval = kernel.approval_mode(start.session_id)?;
    // Plan mode confines a fine-grained run to reads: a plugin published under a wider boundary
    // stays out of the call and the call runs under a read-only boundary without network.
    let mut plan = team.is_none()
        && approval.or(kernel.inner.permission_mode) == Some(PermissionMode::Plan);
    let snap = if plan {
        snap.for_run(&SandboxPolicy::read_only())
    } else {
        snap
    };
    let hooks = Hooks {
        kernel: &kernel,
        addr: &addr,
        start: &start,
        snap: &snap,
    };
    let Some((tool_id, origin, tool)) = snap.tool_with_origin(&call.name) else {
        let unconfined = kernel.pin_workspace(&addr)?;
        if let Some((id, _, wider)) = unconfined.tool_with_origin(&call.name)
            && (plan || team.is_some()
                && unconfined.plugin_tool(id, &call.name).is_some_and(|tool| tool.class() == vf_harness_proto::ext::PluginToolClass::Actuate))
        {
            let fp = fingerprint(
                &principal.label(),
                &call.args,
                &call.name,
                start.run_id,
                start.epoch,
                &snap.policy_revision(),
            );
            if plan { lock(&kernel.inner.plan_blocks).insert(call_node); }
            return kernel.commit_result(
                &addr,
                &start,
                call_node,
                &call,
                ToolOutput::error(if plan { "Denied by policy (plan mode runs only core read tools)".to_owned() }
                    else { format!("Denied by policy ({})", crate::builtin::guard::TEAM_DEVICE_DENIAL) }),
                Some(Denial::Guard(wider.spec().class, fp.clone())),
            ).await;
        }
        return kernel.commit_result(
            &addr,
            &start,
            call_node,
            &call,
            ToolOutput::error(format!("unknown tool {}", call.name)),
            None,
        ).await;
    };
    let declaration = snap.plugin_tool(tool_id, &call.name);
    if direct_plugin.is_some_and(|plugin| plugin != tool_id || !declaration.is_some_and(|entry| entry.costly() && !entry.confirm()))
        || direct_plugin.is_none() && declaration.is_some_and(|entry| entry.ui_only())
    {
        return kernel.commit_result(&addr, &start, call_node, &call, ToolOutput::error("plugin tool is unavailable"),
            Some(Denial::Rejected)).await;
    }
    let class = tool.spec().class;
    let commits = origin == Origin::Core && KernelCall::commits(tool_id, &call.name);
    let retires = origin == Origin::Core && tool_id == TEAM_TOOLS && call.name == RETIRE_MEMBER;
    let inspects = origin == Origin::Core && tool_id == TEAM_TOOLS && call.name == MEMBER_DIFF;
    let hands_off = origin == Origin::Core && tool_id == TEAM_TOOLS && call.name == HANDOFF_MEMBER;
    let session_write = origin == Origin::Core
        && tool_id == SESSION_TOOLS
        && matches!(call.name.as_str(), SESSION_SEND | SESSION_ARCHIVE);
    // Plan mode denies a call that has side effects by policy below, whoever makes it.
    let refused = match call.name.as_str() {
        _ if plan && class != ExecClass::Read => None,
        SEND if commits && team.is_none() => Some("only a team member can send"),
        WAIT_FOR if commits && team.is_none() => Some("only a team member can wait"),
        START_MEMBER | RETIRE_MEMBER | MEMBER_DIFF | HANDOFF_MEMBER
            if (commits || retires || inspects || hands_off) && (!principal.is_root()
                || addr.branch != "main"
                || !kernel.with_db(|conn| team::leads(conn, start.session_id))?) =>
        {
            Some("only the lead of a team manages members")
        }
        // A synchronous call works for its parent, so it never names the parent's session.
        SET_TITLE if commits && !principal.is_root() => Some("a subtask cannot rename its session"),
        ASK_USER if origin == Origin::Core && !capabilities.interactive_questions => {
            Some(ASK_USER_UNAVAILABLE)
        }
        _ if origin == Origin::Core && tool_id == JOB_TOOLS && !capabilities.background_jobs =>
        {
            Some("background jobs require an interactive root session or a writable team session")
        }
        MEMORY_WRITE if origin == Origin::Core && tool_id == MEMORY_TOOLS
            && (team.is_some() || kernel.is_member(start.session_id)?) =>
            Some("project memory is read-only in team sessions"),
        SESSION_LIST | SESSION_READ
            if origin == Origin::Core
                && tool_id == SESSION_TOOLS
                && kernel.is_member(start.session_id)?
                && !kernel.with_db(|conn| team::leads(conn, start.session_id))? =>
        {
            Some("only a single-agent session or a team lead can inspect other sessions")
        }
        SESSION_SEND | SESSION_ARCHIVE
            if origin == Origin::Core
                && tool_id == SESSION_TOOLS
                && (!principal.is_root() || addr.branch != "main") =>
        {
            Some("only a root session on the main branch can send to or archive another session")
        }
        SESSION_SEND | SESSION_ARCHIVE
            if origin == Origin::Core
                && tool_id == SESSION_TOOLS
                && kernel.is_member(start.session_id)?
                && !kernel.with_db(|conn| team::leads(conn, start.session_id))? =>
        {
            Some("only a single-agent session or a team lead can send to or archive another session")
        }
        SESSION_SEND | SESSION_ARCHIVE
            if origin == Origin::Core
                && tool_id == SESSION_TOOLS
                && team
                    .as_ref()
                    .is_some_and(|t| t.preset.access == SandboxMode::ReadOnly) =>
        {
            Some("a read-only team cannot send to or archive another session")
        }
        SESSION_SEND
            if origin == Origin::Core
                && tool_id == SESSION_TOOLS
                && (!kernel.capabilities.background_jobs || !capabilities.background_jobs) =>
        {
            Some("session_send requires a persistent host with background runs")
        }
        _ => None,
    };
    if let Some(reason) = refused {
        return kernel.commit_result(
            &addr,
            &start,
            call_node,
            &call,
            ToolOutput::error(reason),
            None,
        ).await;
    }
    // A call that will not write lets later calls of its batch write at once. A read-only
    // boundary confines a command to reads, so it does not take the write lease either.
    let turn = (writers::writes(class)
        && !retires
        && !hands_off
        && !session_write
        && !plan
        && team
            .as_ref()
            .is_none_or(|team| team.boundary.mode != SandboxMode::ReadOnly))
    .then_some(turn);
    let mut ctx = ToolCtx {
        caller_env: start.caller_env.clone().filter(|_| origin == Origin::Core),
        workspace: start.workspace.clone(),
        run: match &team {
            Some(team) => team.preset,
            None if plan => PLAN_RUN,
            None if approval == Some(PermissionMode::SandboxAuto) => SANDBOX_AUTO_RUN,
            None => RunPolicy::HOST,
        },
        session_uid: direct_plugin.is_none().then(|| addr.session.clone()),
    };
    let shell_sandbox = snap.core_shell_sandbox();
    if !plan
        && origin == Origin::Core
        && tool_id == JOB_TOOLS
        && call.name == JOB_START
        && kernel.job_start_readonly(&start.workspace, &ctx, shell_sandbox.as_ref())
    {
        return kernel.commit_result(
            &addr,
            &start,
            call_node,
            &call,
            ToolOutput::error("background jobs require a writable workspace sandbox"),
            None,
        ).await;
    }
    let mut effects = Effects::default();
    let tool_grant = if origin == Origin::Project {
        let Ok(grant) = kernel.plugin_grant_revision(&addr, tool_id) else {
            return kernel.commit_result(
                &addr,
                &start,
                call_node,
                &call,
                ToolOutput::error("Tool grant changed"),
                Some(Denial::Rejected),
            ).await;
        };
        effects.require_grant(tool_id, grant);
        grant
    } else {
        0
    };
    let mut request = json!({"tool":call.name, "args":call.args});
    let policy_revision = snap.policy_revision();
    let prepared = tokio::select! {
        biased;
        () = cancelled(&mut cancel) => return Ok(false),
        result = hooks.invoke(HookPoint::PrepareToolArgs, &mut request, Some(&tool.spec().parameters), &mut effects) => result,
    };
    let mut tool_args = Value::Null;
    let args = match prepared.and_then(|()| {
        if !effects.current(&hooks) {
            return Err(KernelError::Invalid("tool rewrite provider changed".into()));
        }
        tool_args = request["args"].take();
        tool.freeze_args(tool_args.clone())
            .map_err(KernelError::Invalid)
    }) {
        Ok(args) => args,
        Err(KernelError::Invalid(_)) => {
            return kernel.commit_result(
                &addr,
                &start,
                call_node,
                &call,
                ToolOutput::error("Rejected invalid tool arguments"),
                Some(Denial::Rejected),
            ).await;
        }
        Err(err) => return Err(err),
    };
    let call = ToolCallReq {
        args: args.clone(),
        ..call
    };
    let fp = fingerprint(
        &principal.label(),
        &args,
        &call.name,
        start.run_id,
        start.epoch,
        &policy_revision,
    );
    if *cancel.borrow() || !kernel.owns_run(&addr, &start)? {
        return Ok(true);
    }
    let current = || -> Result<bool, KernelError> {
        Ok(kernel.pin_workspace(&addr)?.policy_revision() == policy_revision)
    };
    if !current()? {
        return kernel.commit_result(
            &addr,
            &start,
            call_node,
            &call,
            ToolOutput::error("Tool policy changed"),
            Some(Denial::Rejected),
        ).await;
    }
    // No approval can let a session archive itself, so refuse before a person is asked.
    if !plan
        && origin == Origin::Core
        && tool_id == SESSION_TOOLS
        && call.name == SESSION_ARCHIVE
        && args["session"].as_str() == Some(addr.session.as_str())
    {
        return kernel.commit_result(
            &addr,
            &start,
            call_node,
            &call,
            ToolOutput::error("cannot archive the current session"),
            None,
        ).await;
    }
    // Set when the session entered plan mode while the call waited for its approval.
    let mut switched = false;
    let actuation = declaration.filter(|tool| tool.class() == vf_harness_proto::ext::PluginToolClass::Actuate)
        .map(|tool| {
            let target = crate::ext::actuate::extract_actuate_domains(&tool_args);
            let reason = target.reason(tool.confirm_domains());
            let grant = target.single().filter(|_| reason.is_none()).map(|domain| SessionGrant::Actuate {
                plugin: tool_id.to_owned(), tool: call.name.clone(), domain: domain.to_owned(),
            });
            (reason, grant)
        });
    let mut verdict = snap.decide(&GuardInput {
        actuate_reason: actuation.as_ref().map(|(reason, _)| reason),
        principal: &principal,
        tool: &call.name,
        origin,
        class,
        args: &args,
        preset: team.as_ref().map(|team| team.preset),
        approval,
        workspace: &start.workspace,
        sandbox_available: snap.core_sandbox_available(),
    });
    if direct_plugin.is_some() && !plan && verdict.decision == ToolDecision::AskHuman
        && actuation.as_ref().is_none_or(|(reason, _)| reason.is_none())
    {
        verdict.decision = ToolDecision::Allow;
        lock(&kernel.inner.human_approved).insert(call_node);
    }
    // An approval a person gave for the rest of this session answers the same question again.
    // Every guard has voted already, so a deny still stands, and the sandbox still confines it.
    // Plan mode remembers nothing: a rule from before the switch never answers a call in it.
    if verdict.decision == ToolDecision::AskHuman
        && capabilities.interactive_approvals
        && team.is_none()
        && !plan
        && let Some(rule) = kernel.session_allows(&addr.session, &start.workspace,
            if let Some((_, grant)) = &actuation { grant.clone() }
            else { call_session_grant(origin, class, Some(tool_id), &call.name, &args, &start.workspace) })
    {
        verdict.decision = ToolDecision::Allow;
        lock(&kernel.inner.rule_hits).insert(call_node, rule.label);
    }
    // Plan mode runs only core tools. A plugin or server tool that shares a core name never
    // takes its place there.
    if plan && origin != Origin::Core && (origin != Origin::Project || class != ExecClass::Read) {
        verdict.decision = ToolDecision::Deny;
        verdict.reason = "plan mode runs only core read tools".to_owned();
    }
    // A team run never waits for a person, so a final ask denies the call.
    if team.is_some() {
        if actuation.is_some() {
            verdict.decision = ToolDecision::Deny;
            verdict.reason = crate::builtin::guard::TEAM_DEVICE_DENIAL.to_owned();
        } else if verdict.decision == ToolDecision::AskHuman {
            verdict.decision = ToolDecision::Deny;
            verdict.reason = format!("a team run cannot ask for approval: {}", verdict.reason);
        }
    }
    if *cancel.borrow() || !kernel.owns_run(&addr, &start)? {
        return Ok(true);
    }
    match verdict.decision {
        ToolDecision::Deny => {
            if plan {
                lock(&kernel.inner.plan_blocks).insert(call_node);
            }
            let out = ToolOutput::error(format!("Denied by policy ({})", verdict.reason));
            return kernel.commit_result(
                &addr,
                &start,
                call_node,
                &call,
                out,
                Some(Denial::Guard(class, fp.clone())),
            ).await;
        }
        ToolDecision::AskHuman => {
            let (tx, mut rx) = oneshot::channel();
            let _slot = ApprovalSlot::register(&kernel, call_node, tx);
            if !kernel.request_approval(
                &addr, &start, call_node, &call, origin, class, tool_id, &args, &fp, &principal,
                actuation.as_ref().map(|(reason, grant)| (reason, grant, &tool_args)),
            )? {
                return Ok(true);
            }
            let decision = tokio::select! {
                biased;
                interrupt = wait_approval_interrupt(&mut cancel, &kernel, start.run_id) => {
                    match interrupt? {
                        ApprovalInterrupt::Cancelled => return Ok(false),
                        ApprovalInterrupt::Steered => {
                            if kernel.deny_awaiting_approval(call_node)? {
                                drop(_slot);
                                kernel.unpark(&addr, &start)?;
                                return kernel.commit_result(
                                    &addr,
                                    &start,
                                    call_node,
                                    &call,
                                    ToolOutput::error("Denied: superseded by user steer"),
                                    Some(Denial::Rejected),
                                ).await;
                            }
                            tokio::select! {
                                biased;
                                () = cancelled(&mut cancel) => return Ok(false),
                                lost = kernel.lost_head(&addr, &start) => { lost?; return Ok(true); },
                                decision = &mut rx => decision.unwrap_or(ApprovalDecision::Deny),
                            }
                        }
                    }
                }
                lost = kernel.lost_head(&addr, &start) => { lost?; return Ok(true); },
                decision = &mut rx => decision.unwrap_or(ApprovalDecision::Deny),
            };
            kernel.unpark(&addr, &start)?;
            // A person may switch the session while the call waits. In plan mode only a core
            // read or the core shell goes on, and the shell runs read-only. In sandbox auto the
            // call runs in the sandbox auto boundary like every later call.
            let now = if !plan && team.is_none() && decision != ApprovalDecision::Deny {
                kernel.approval_mode(start.session_id)?
            } else {
                None
            };
            if now == Some(PermissionMode::SandboxAuto) {
                ctx.run = SANDBOX_AUTO_RUN;
            }
            if now == Some(PermissionMode::Plan) {
                if origin != Origin::Core || !(class == ExecClass::Read || call.name == "bash") {
                    lock(&kernel.inner.plan_blocks).insert(call_node);
                    return kernel.commit_result(
                        &addr,
                        &start,
                        call_node,
                        &call,
                        ToolOutput::error("Denied by policy (plan mode is read-only)"),
                        Some(Denial::Rejected),
                    ).await;
                }
                plan = true;
                switched = true;
                ctx.run = PLAN_RUN;
            }
            if decision == ApprovalDecision::Deny || !current()? {
                let reason = if decision == ApprovalDecision::Deny {
                    "Denied by the user"
                } else {
                    "Tool policy changed after approval"
                };
                return kernel.commit_result(
                    &addr,
                    &start,
                    call_node,
                    &call,
                    ToolOutput::error(reason),
                    Some(Denial::Rejected),
                ).await;
            }
        }
        ToolDecision::Allow => {}
    }
    if origin == Origin::Core && call.name == ASK_USER {
        return kernel.ask_user(&addr, &start, call_node, &call, &fp, &mut cancel).await;
    }
    if commits {
        // The kernel writes what the call does in the transaction of its receipt, so the call
        // needs no lease, no intent and no tool body.
        let mut committed = KernelCall::parse(&call.name, &args).map_err(KernelError::Invalid)?;
        let prepared_copies = match &mut committed {
            KernelCall::StartMember(request) => {
                let members = match request {
                    crate::builtin::team::StartRequest::Single(member) => std::slice::from_mut(member),
                    crate::builtin::team::StartRequest::Batch(batch) => batch.members.as_mut_slice(),
                };
                for member in members {
                    match kernel.validate_team_selection(member.selection.as_ref()) {
                        Ok(normalized) => member.selection = normalized,
                        Err(err) => {
                            return kernel.commit_result(
                                &addr,
                                &start,
                                call_node,
                                &call,
                                ToolOutput::error(err.to_string()),
                                None,
                            ).await;
                        }
                    }
                }
                let copy_count = request.members().iter().filter(|m| m.copy).count();
                if copy_count == 0 {
                    request.members().iter().map(|_| None).collect()
                } else {
                    let cancel_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(*cancel.borrow()));
                    let (flag_w, mut rx) = (cancel_flag.clone(), cancel.clone());
                    let watcher = tokio::spawn(async move {
                        let _ = rx.wait_for(|v| *v).await;
                        flag_w.store(true, std::sync::atomic::Ordering::Relaxed);
                    });
                    let batch = kernel
                        .prepare_member_copies(start.session_id, call_node, copy_count, Some(cancel_flag))
                        .await;
                    watcher.abort();
                    let mut preps = match batch {
                        Ok(list) => list.into_iter().map(Ok).collect::<Vec<_>>(),
                        Err(err) => {
                            let msg = err.to_string();
                            (0..copy_count).map(|_| Err(msg.clone())).collect()
                        }
                    }
                    .into_iter();
                    request.members().iter().map(|member| {
                        if !member.copy { return None; }
                        match preps.next()? {
                            Ok(team::CopyPrep::Skip) => None,
                            Ok(team::CopyPrep::Prepared(copy)) => Some(Ok(copy)),
                            Ok(team::CopyPrep::Failed(message)) | Err(message) => Some(Err(message)),
                        }
                    }).collect()
                }
            }
            _ => Vec::new(),
        };
        if *cancel.borrow() {
            for copy in prepared_copies
                .iter()
                .flatten()
                .filter_map(|copy| copy.as_ref().ok())
            {
                let _ = kernel.remove_copy(&copy.uid);
            }
            return Ok(false);
        }
        let _work = match &lane {
            Some(lane) => Some(tokio::select! {
                biased;
                () = cancelled(&mut cancel) => {
                    for copy in prepared_copies.iter().flatten().filter_map(|copy| copy.as_ref().ok()) {
                        let _ = kernel.remove_copy(&copy.uid);
                    }
                    return Ok(false);
                }
                work = lane.enter(kernel.teams()) => work,
            }),
            None => None,
        };
        return kernel.commit_tool_output(
            &addr,
            &start,
            call_node,
            &call,
            Outcome::Commit(committed, class, fp, prepared_copies),
            None,
            json!({}),
            false,
            Effects::default(),
            None,
        ).await;
    }
    let target = (class == ExecClass::FsWrite)
        .then(|| tool.file_write_target(&args, &ctx))
        .flatten();
    if let Some(turn) = &turn {
        tokio::select! {
            biased;
            () = cancelled(&mut cancel) => return Ok(false),
            leased = turn.write(&kernel) => leased?,
        }
    }
    let write_gate = match &target {
        Some(target) => Some(tokio::select! {
            biased;
            () = cancelled(&mut cancel) => return Ok(false),
            guard = kernel.lock_tool_write(target) => guard?,
        }),
        None => None,
    };
    // Only now the call works, so a member waiting for the write lease leaves its lane free.
    let _work = match &lane {
        Some(lane) => Some(tokio::select! {
            biased;
            () = cancelled(&mut cancel) => return Ok(false),
            work = lane.enter(kernel.teams()) => work,
        }),
        None => None,
    };
    if *cancel.borrow() {
        return Ok(false);
    }
    if !kernel.owns_run(&addr, &start)? {
        return Ok(true);
    }
    let capture = target
        .as_deref()
        .and_then(|target| super::rollback::begin_capture(&start.workspace, target));
    let external_before = (capture.is_none() && origin == Origin::Core && call.name == "write")
        .then(|| target.as_deref().map(super::rollback::probe_write_before))
        .flatten();
    if !current()? || !effects.current(&hooks) {
        return kernel.commit_result(
            &addr,
            &start,
            call_node,
            &call,
            ToolOutput::error("Tool policy changed"),
            Some(Denial::Rejected),
        ).await;
    }
    if *cancel.borrow() {
        return Ok(false);
    }
    let admission = if verdict.decision == ToolDecision::AskHuman {
        Admission::Approved(&fp)
    } else {
        Admission::Allowed(class, &fp)
    };
    let retry_grants = effects.grants_only();
    let state = match kernel.launch(
        &addr,
        &start,
        call_node,
        &call,
        admission,
        write_gate.as_ref(),
        effects,
        tool.state_owner(),
        &cancel,
    ) {
        Ok(Launch::Fenced) => return Ok(true),
        Ok(Launch::Busy) => {
            return kernel.commit_result(
                &addr,
                &start,
                call_node,
                &call,
                ToolOutput::error(ROLLBACK_BUSY),
                None,
            ).await;
        }
        Ok(Launch::Started(state)) => state,
        Err(err @ KernelError::Rejected { .. }) => {
            return kernel.commit_result(
                &addr,
                &start,
                call_node,
                &call,
                ToolOutput::error(format!("Rejected argument rewrite: {err}")),
                Some(Denial::Rejected),
            ).await;
        }
        Err(err) => return Err(err),
    };
    let started = Instant::now();
    let mut extra = crate::ext::ToolExtras::default();
    let (mut out, patch) = if retires {
        let args = parse_retire(&args).map_err(KernelError::Invalid)?;
        let out = if args.apply_first
            && team.as_ref().is_some_and(|team| team.boundary.mode == SandboxMode::ReadOnly)
        {
            ToolOutput::error("applying a member patch requires a writable team preset")
        } else {
            let team = kernel.with_db(|conn| team::member_for(conn, start.session_id))?
                .ok_or_else(|| KernelError::Invalid("lead has no team".into()))?;
            let retired = kernel
                .retire_team_member_from_lead(team, &args.member, args.apply_first, &mut cancel)
                .await;
            match retired {
                Ok(ack) => ToolOutput::ok(ack.result.unwrap_or_default().to_string()),
                Err(err) => ToolOutput::error(err.to_string()),
            }
        };
        (out, StatePatch::default())
    } else if hands_off {
        let args = parse_handoff_member(&args).map_err(KernelError::Invalid)?;
        let team_id = kernel
            .with_db(|conn| team::member_for(conn, start.session_id))?
            .ok_or_else(|| KernelError::Invalid("lead has no team".into()))?;
        let out = match kernel
            .handoff_team_member_from_lead(team_id, start.session_id, call_node, &args)
            .await
        {
            Ok(receipt) => ToolOutput::ok(receipt.to_string()),
            Err(err) => ToolOutput::error(err.to_string()),
        };
        (out, StatePatch::default())
    } else if inspects {
        let team = kernel.with_db(|conn| team::member_for(conn, start.session_id))?
            .ok_or_else(|| KernelError::Invalid("lead has no team".into()))?;
        let (kernel, parsed) = (kernel.clone(), serde_json::from_value::<MemberDiffArgs>(args.clone()));
        let out = tokio::task::spawn_blocking(move || {
            let parsed = parsed
                .map_err(|err| KernelError::Invalid(err.to_string()))?;
            kernel.inspect_team_member_diff(team, &parsed)
        })
            .await
            .map_err(|err| KernelError::HostActionFailed(format!("member diff failed: {err}")))?;
        let out = match out {
            Ok(text) => ToolOutput::ok(text),
            Err(err) => ToolOutput::error(err.to_string()),
        };
        (out, StatePatch::default())
    } else if origin == Origin::Core && tool_id == HISTORY_TOOLS {
        // Only the kernel knows the path of the call, so it reads the page itself.
        let out = kernel.history(&addr.session, call_node, &args)?;
        (out, StatePatch::default())
    } else if origin == Origin::Core && tool_id == SESSION_TOOLS {
        let (k, a, s, t, v) = (
            kernel.clone(),
            addr.clone(),
            start.clone(),
            call.name.clone(),
            args.clone(),
        );
        let out = tokio::task::spawn_blocking(move || k.run_session_tool(&a, &s, call_node, &t, &v))
            .await
            .map_err(|err| KernelError::HostActionFailed(format!("session tool failed: {err}")))??;
        (out, StatePatch::default())
    } else if origin == Origin::Core && tool_id == MEMORY_TOOLS {
        let (k, a, t, s) = (kernel.clone(), args.clone(), call.name.clone(), start.session_id);
        let out = tokio::task::spawn_blocking(move || k.run_memory_tool(s, &t, &a))
            .await
            .map_err(|err| KernelError::HostActionFailed(format!("memory tool failed: {err}")))??;
        (out, StatePatch::default())
    } else if origin == Origin::Core && tool_id == JOB_TOOLS {
        let out = match call.name.as_str() {
            JOB_START => {
                kernel
                    .tool_job_start(&addr, &start, call_node, &args, &ctx, shell_sandbox)
                    .await?
            }
            JOB_WAIT => {
                match kernel
                    .tool_job_wait(&addr, &start, &args, &mut cancel)
                    .await?
                {
                    Some(out) => out,
                    None => return Ok(false),
                }
            }
            JOB_STOP => kernel.tool_job_stop(&addr, &args).await?,
            JOB_LIST => {
                let jobs = kernel.with_db(|conn| kernel.session_jobs(conn, start.session_id))?;
                ToolOutput::ok(json!({"jobs": jobs}).to_string())
            }
            _ => ToolOutput::error(format!("unknown job tool {}", call.name)),
        };
        (out, StatePatch::default())
    } else if origin == Origin::Core && call.name == "bash" {
        let sink_kernel = kernel.clone();
        let sink_addr = addr.clone();
        let sink_run_id = start.run_id;
        let coalesced = CoalescingSink::new(Arc::new(move |chunk: String| {
            sink_kernel.emit_volatile(
                &sink_addr,
                Some(sink_run_id),
                ServerEvent::ExecOutputDelta {
                    session_uid: sink_addr.session.clone(),
                    branch_id: sink_addr.branch.clone(),
                    call_node_id: call_node,
                    job_id: None,
                    chunk,
                },
            );
        }));
        let sink_ref = coalesced.clone();
        let sink: OutputSink = Arc::new(move |chunk: String| {
            sink_ref.push(&chunk);
        });
        let result = tokio::select! {
            biased;
            result = OUTPUT_SINK.scope(sink, tool.call_with_state(args.clone(), &ctx, state.as_ref())) => result,
            () = cancelled(&mut cancel) => {
                coalesced.flush();
                return Ok(false);
            }
        };
        coalesced.flush();
        result
    } else {
        let (out, patch, supplied) = tokio::select! {
            biased;
            result = async {
                if direct_plugin.is_some() {
                    tool.call_from_plugin_ui(args.clone(), &ctx, state.as_ref()).await
                } else {
                    tool.call_with_extras(args.clone(), &ctx, state.as_ref()).await
                }
            } => result,
            () = cancelled(&mut cancel) => return Ok(false),
        };
        extra = supplied;
        (out, patch)
    };
    let mut active = None;
    let mut task_summary = None;
    if let Some(spec) = extra.backend_task.take() {
        if class == ExecClass::Plugin {
            let global = origin == Origin::UserGlobal && declaration.is_some();
            let finished = kernel.run_backend_task(
                &addr, &start, call_node, tool_id, &call.name, spec, global, cancel.clone(),
            ).await?;
            out = finished.output;
            extra.attachments.extend(finished.attachments);
            active = finished.active;
            task_summary = finished.task;
        } else {
            out = ToolOutput::error("backend tasks require a write tool");
        }
    }
    let ran_ms = Some(elapsed_ms(started));
    let mut effects = Effects::default();
    if !out.is_error
        && let (Some(id), Some(seen)) = (tool.state_owner(), state)
    {
        effects.patch(id, tool_grant, seen, patch);
    }
    let write_receipt = match capture {
        Some(capture) => {
            kernel.finish_capture(call_node, capture, out.file_path.as_deref(), !out.is_error)?
        }
        None => external_before.filter(|_| {
            out.file_path.as_deref() == target.as_deref().and_then(|path| path.to_str())
        }),
    };
    drop(write_gate);
    // Hooks pinned before a switch to plan mode may come from a plugin plan mode keeps out.
    if !switched && kernel.owns_run(&addr, &start)? && current()? {
        hooks
            .decorate(&call, &out, &mut effects, &mut cancel)
            .await?;
    }
    if !current()? {
        effects = Effects::default();
    }
    if declaration.is_some() && out.sandbox.is_none() || class == ExecClass::Plugin && origin != Origin::Core {
        return kernel.commit_tool_output(
            &addr, &start, call_node, &call,
            Outcome::Plugin(out, elapsed_ms(started), tool_id.to_owned(), extra.attachments, task_summary),
            None, json!({}), false, effects, active,
        ).await;
    }
    let sandbox = out.sandbox.as_deref();
    if plan
        && matches!(
            sandbox,
            Some(
                crate::sandbox::ToolSandbox::Denied { .. }
                    | crate::sandbox::ToolSandbox::Failed {
                        error: crate::sandbox::FailureKind::Unavailable,
                        ..
                    }
            )
        )
    {
        lock(&kernel.inner.plan_blocks).insert(call_node);
    }
    // A team run takes no temporary sandbox exception: its preset is the whole boundary. Plan
    // mode takes none either, so a read-only call never asks to write.
    let exception = sandbox
        .filter(|_| capabilities.sandbox_elevation && !plan)
        .and_then(|outcome| {
            sandbox_action::file_exception(outcome, &start.workspace, &call.name, &args)
        });
    let Some(exception) = exception.filter(|_| !*cancel.borrow()) else {
        return kernel.commit_sandbox_result(
            &addr,
            &start,
            call_node,
            &call,
            &out,
            ran_ms,
            None,
            false,
            origin == Origin::Core,
            effects,
            write_receipt.as_ref(),
        ).await;
    };
    if !kernel.owns_run(&addr, &start)? || !current()? {
        return kernel.commit_sandbox_result(
            &addr,
            &start,
            call_node,
            &call,
            &out,
            ran_ms,
            None,
            false,
            origin == Origin::Core,
            Effects::default(),
            None,
        ).await;
    }
    let grant = exception.grant(
        &principal.label(),
        call_node,
        &args,
        &start,
        &policy_revision,
    );
    let (answer, mut response) = oneshot::channel();
    lock(&kernel.inner.sandbox_offers).insert(
        call_node,
        Offer {
            addr: addr.clone(),
            run: start.clone(),
            revision: policy_revision.clone(),
            grant: grant.clone(),
            answer,
        },
    );
    let _slot = SandboxSlot {
        kernel: &kernel,
        call_node,
    };
    if kernel.commit_sandbox_result(
        &addr,
        &start,
        call_node,
        &call,
        &out,
        ran_ms,
        Some(&grant),
        false,
        origin == Origin::Core,
        effects,
        None,
    ).await? {
        return Ok(true);
    }
    // The person may take any time to answer, so the run waits without the lease.
    if let Some(turn) = &turn {
        turn.pause();
    }
    let allow = tokio::select! {
        biased;
        interrupt = wait_approval_interrupt(&mut cancel, &kernel, start.run_id) => {
            match interrupt? {
                ApprovalInterrupt::Cancelled => return Ok(false),
                ApprovalInterrupt::Steered => {
                    if lock(&kernel.inner.sandbox_offers).remove(&call_node).is_some() {
                        false
                    } else {
                        tokio::select! {
                            biased;
                            () = cancelled(&mut cancel) => return Ok(false),
                            lost = kernel.lost_head(&addr, &start) => { lost?; return Ok(true); },
                            response = &mut response => response.unwrap_or(false),
                        }
                    }
                }
            }
        }
        lost = kernel.lost_head(&addr, &start) => { lost?; return Ok(true); },
        response = &mut response => response.unwrap_or(false),
    };
    drop(_slot);
    if !kernel.current_run(&addr, &start)? {
        return Ok(true);
    }
    kernel.doc_patch(
        &addr,
        "tool_live",
        "core",
        Some(call_node.to_string()),
        sandbox_action::details(&out, None),
    )?;
    kernel.unpark(&addr, &start)?;
    if !allow {
        return Ok(false);
    }

    let current = kernel.confine(
        &start,
        kernel
            .pin_workspace(&addr)?
            .with_session_guards(&start.inherited_guards),
    )?;
    let refreshed = sandbox.and_then(|outcome| {
        sandbox_action::file_exception(outcome, &start.workspace, &call.name, &args)
    });
    let current_revision = current.policy_revision();
    let valid = refreshed.filter(|updated| {
        current_revision == policy_revision
            && updated.target == exception.target
            && updated.grant(
                &principal.label(),
                call_node,
                &args,
                &start,
                &current_revision,
            ) == grant
    });
    let guard = current.decide(&GuardInput {
        actuate_reason: None,
        principal: &principal,
        tool: &call.name,
        origin,
        class,
        args: &args,
        preset: None,
        approval: kernel.approval_mode(start.session_id)?,
        workspace: &start.workspace,
        sandbox_available: current.core_sandbox_available(),
    });
    let Some(valid) = valid.filter(|_| {
        guard.decision == ToolDecision::Allow
            || guard.decision == ToolDecision::AskHuman
                && verdict.decision == ToolDecision::AskHuman
    }) else {
        return Ok(false);
    };
    if current.policy_revision() != current_revision {
        return Ok(false);
    }
    if let Some(turn) = &turn {
        tokio::select! {
            biased;
            () = cancelled(&mut cancel) => return Ok(false),
            leased = turn.write(&kernel) => leased?,
        }
    }
    let write_gate = if class == ExecClass::FsWrite {
        Some(tokio::select! {
            biased;
            () = cancelled(&mut cancel) => return Ok(false),
            guard = kernel.lock_tool_write(&valid.target) => guard?,
        })
    } else {
        None
    };
    if *cancel.borrow() {
        return Ok(false);
    }
    if !kernel.owns_run(&addr, &start)? {
        return Ok(true);
    }
    // A grant that expired while waiting for the lock leaves the original
    // failed receipt in place. The run still owns the branch.
    if kernel.pin_workspace(&addr)?.policy_revision() != policy_revision {
        return Ok(false);
    }
    let capture = (class == ExecClass::FsWrite)
        .then(|| super::rollback::begin_capture(&start.workspace, &valid.target))
        .flatten();
    let external_before = (capture.is_none() && origin == Origin::Core && call.name == "write")
        .then(|| super::rollback::probe_write_before(&valid.target));
    match kernel.launch(
        &addr,
        &start,
        call_node,
        &call,
        Admission::Sandbox,
        write_gate.as_ref(),
        retry_grants,
        None,
        &cancel,
    ) {
        Err(KernelError::Rejected {
            code: "plugin_grant_changed",
            ..
        }) => return Ok(false),
        Err(err) => return Err(err),
        Ok(Launch::Fenced) => return Ok(true),
        Ok(Launch::Busy) => {
            return kernel.commit_sandbox_result(
                &addr,
                &start,
                call_node,
                &call,
                &ToolOutput::error(ROLLBACK_BUSY),
                None,
                None,
                true,
                origin == Origin::Core,
                Effects::default(),
                None,
            ).await;
        }
        Ok(Launch::Started(_)) => {}
    }
    let started = Instant::now();
    let out = tokio::select! {
        biased;
        output = tokio::time::timeout(
        Duration::from_secs(30),
        crate::builtin::tools::run_file_once(
            &call.name,
            &args,
            &start.workspace,
            &valid.policy,
            &valid.target,
            valid.exact_read,
        ),
    ) => output.unwrap_or_else(|_| ToolOutput::error("confined file operation timed out")),
        () = cancelled(&mut cancel) => return Ok(false),
    };
    let ran_ms = Some(elapsed_ms(started));
    let write_receipt = match capture {
        Some(capture) => {
            kernel.finish_capture(call_node, capture, out.file_path.as_deref(), !out.is_error)?
        }
        None => external_before.filter(|_| out.file_path.as_deref() == valid.target.to_str()),
    };
    drop(write_gate);
    let mut effects = Effects::default();
    if kernel.owns_run(&addr, &start)?
        && kernel.pin_workspace(&addr)?.policy_revision() == policy_revision
    {
        hooks
            .decorate(&call, &out, &mut effects, &mut cancel)
            .await?;
    }
    kernel.commit_sandbox_result(
        &addr,
        &start,
        call_node,
        &call,
        &out,
        ran_ms,
        None,
        true,
        origin == Origin::Core,
        effects,
        write_receipt.as_ref(),
    ).await
}

impl<'a> Hooks<'a> {
    async fn decorate(
        &self,
        call: &ToolCallReq,
        out: &ToolOutput,
        effects: &mut Effects,
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<(), KernelError> {
        if self.snap.hooks(HookPoint::PostTool).next().is_some() {
            let mut input = json!({"tool":call.name,"args":call.args,"content":out.content,"is_error":out.is_error});
            tokio::select! {
                biased;
                () = cancelled(cancel) => (),
                _ = self.kernel.lost_head(self.addr, self.start) => return Ok(()),
                result = self.invoke(HookPoint::PostTool, &mut input, None, effects) => result?,
            }
        }
        Ok(())
    }
}

struct SandboxSlot<'a> {
    kernel: &'a SessionKernel,
    call_node: i64,
}

impl Drop for SandboxSlot<'_> {
    fn drop(&mut self) {
        lock(&self.kernel.inner.sandbox_offers).remove(&self.call_node);
    }
}

fn run_tail(tx: &Transaction<'_>, run_id: i64) -> Result<(Option<i64>, bool), KernelError> {
    let (tail, status): (Option<i64>, String) = tx.query_row(
        "SELECT tail_node_id, status FROM run WHERE id = ?1",
        [run_id],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    Ok((
        tail,
        matches!(status.as_str(), "running" | "parked" | "fenced"),
    ))
}

/// Registration of one approval waiter. Dropping it removes the waiter, whether the call was
/// answered, failed to ask or was aborted with its task.
struct ApprovalSlot {
    kernel: SessionKernel,
    call_node: i64,
}

impl ApprovalSlot {
    fn register(
        kernel: &SessionKernel,
        call_node: i64,
        waiter: oneshot::Sender<ApprovalDecision>,
    ) -> Self {
        lock(&kernel.inner.approvals).insert(call_node, waiter);
        Self {
            kernel: kernel.clone(),
            call_node,
        }
    }
}

impl Drop for ApprovalSlot {
    fn drop(&mut self) {
        lock(&self.kernel.inner.approvals).remove(&self.call_node);
    }
}

/// Registration of one waiting question. Dropping it removes the waiter, whether the call was
/// answered or aborted with its task.
struct QuestionSlot {
    kernel: SessionKernel,
    call_node: i64,
}

impl Drop for QuestionSlot {
    fn drop(&mut self) {
        lock(&self.kernel.inner.questions).remove(&self.call_node);
    }
}

impl SessionKernel {
    /// Parks the run on the question of an `ask_user` call and commits the answer a person
    /// gives as its result. A cancel or a moved branch ends the wait without a result, and the
    /// next turn settles the call as skipped.
    async fn ask_user(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        call_node: i64,
        call: &ToolCallReq,
        fp: &str,
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<bool, KernelError> {
        let question = crate::builtin::plan_tools::parse_question(&call.args)
            .map_err(KernelError::Invalid)?;
        let (waiter, answer) = oneshot::channel();
        lock(&self.inner.questions).insert(call_node, waiter);
        let _slot = QuestionSlot {
            kernel: self.clone(),
            call_node,
        };
        let envs = self.write(|tx| {
            if !owns_head(tx, self.owner(), addr, start)? {
                return Ok(None);
            }
            tx.execute(
                "INSERT INTO exec (call_node_id, run_id, class, state, final_args_json, approval_fp, lock_protocol)
                 VALUES (?1, ?2, 'read', 'awaiting', ?3, ?4, ?5)",
                params![call_node, start.run_id, call.args.to_string(), fp, db::WRITE_LOCK_PROTOCOL],
            )?;
            let request = vf_harness_proto::plan::AskUserRequest {
                call_node_id: call_node,
                fingerprint: fp.to_owned(),
                run_id: start.run_id,
                question,
            };
            let mut envs = vec![tree::log(
                tx,
                start.session_id,
                None,
                addr,
                Some(start.run_id),
                ServerEvent::UserQuestionRequested {
                    session_uid: addr.session.clone(),
                    branch_id: addr.branch.clone(),
                    run_id: start.run_id,
                    request,
                },
            )?];
            // The run takes no free reply while it waits: only `AnswerUser` resumes it.
            let parked = tx.execute(
                "UPDATE run SET status = 'parked' WHERE id = ?1 AND status = 'running'",
                [start.run_id],
            )?;
            if parked == 1 {
                envs.push(tree::log(
                    tx,
                    start.session_id,
                    None,
                    addr,
                    Some(start.run_id),
                    run_state(addr, start.run_id, start.epoch, "parked", start.turn_key.as_deref()),
                )?);
            }
            Ok(Some(envs))
        })?;
        let Some(envs) = envs else {
            return Ok(true);
        };
        self.emit(envs);
        let receipt = tokio::select! {
            biased;
            () = cancelled(cancel) => return Ok(false),
            lost = self.lost_head(addr, start) => { lost?; return Ok(true); },
            receipt = answer => receipt
                .unwrap_or_else(|_| crate::builtin::plan_tools::answer_receipt(&Default::default(), true)),
        };
        self.unpark(addr, start)?;
        self.commit_result(addr, start, call_node, call, ToolOutput::ok(receipt), None).await
    }
}

/// `(kind, gen_id, call_node_id, call_id, body, meta)` of one node to append.
pub(super) type ChainNode = (
    NodeKind,
    Option<i64>,
    Option<i64>,
    Option<String>,
    String,
    Option<Value>,
);

/// Appends a chain of nodes after the run tail and moves the branch head along if nobody moved
/// it. `attachments[i]` holds the blobs bound to the i-th node. Returns the new node ids and
/// whether the run is fenced off its branch.
pub(super) fn append_chain(
    tx: &Transaction<'_>,
    addr: &SessionAddr,
    start: &RunStart,
    nodes: Vec<ChainNode>,
    attachments: &[Vec<ContentPart>],
    envs: &mut Vec<Envelope>,
) -> Result<(Vec<i64>, bool), KernelError> {
    append_attached_chain(tx, addr, start, nodes, attachments, &[], envs)
}

fn append_attached_chain(
    tx: &Transaction<'_>, addr: &SessionAddr, start: &RunStart, nodes: Vec<ChainNode>,
    attachments: &[Vec<ContentPart>], tool_attachments: &[vf_harness_proto::tree::ToolAttachment],
    envs: &mut Vec<Envelope>,
) -> Result<(Vec<i64>, bool), KernelError> {
    let (tail, active) = run_tail(tx, start.run_id)?;
    if !active {
        return Ok((Vec::new(), true));
    }
    let mut parent = tail;
    let mut ids = Vec::new();
    for (kind, gen_id, call_node_id, call_id, body, meta) in nodes {
        let id = tree::insert_node(
            tx,
            start.session_id,
            NewNode {
                parent,
                gen_id,
                kind,
                call_node_id,
                call_id: call_id.as_deref(),
                body: &body,
                meta,
            },
        )?;
        parent = Some(id);
        if let Some(content) = attachments.get(ids.len()) {
            super::bind_blobs(tx, id, content)?;
        }
        if kind == NodeKind::ToolResult && !tool_attachments.is_empty() {
            super::blob::bind_tools(tx, id, tool_attachments)?;
        }
        ids.push(id);
        let node = tree::node(tx, &addr.session, id)?;
        envs.push(tree::log(
            tx,
            start.session_id,
            None,
            addr,
            Some(start.run_id),
            tree::node_event(addr, node),
        )?);
    }
    let Some(new_tail) = parent.filter(|_| !ids.is_empty()) else {
        return Ok((ids, false));
    };
    tx.execute(
        "UPDATE run SET tail_node_id = ?1, updated_ms = ?2 WHERE id = ?3",
        params![new_tail, db::now_ms(), start.run_id],
    )?;
    let moved = tx.query_row(
        "SELECT status != 'fenced' FROM run WHERE id = ?1",
        [start.run_id],
        |r| r.get::<_, bool>(0),
    )? && tree::cas_head(tx, start.session_id, &addr.branch, tail, new_tail)?;
    if moved {
        let b = tree::branch(tx, start.session_id, addr)?;
        envs.push(tree::log(
            tx,
            start.session_id,
            None,
            addr,
            Some(start.run_id),
            branch_moved(addr, Some(new_tail), b.rev),
        )?);
    }
    Ok((ids, !moved))
}

async fn flush_live_drafts(
    inner: &super::Inner,
    now: tokio::time::Instant,
) -> Result<(), KernelError> {
    let batch: Vec<_> = inner.live_drafts.read()
        .unwrap_or_else(std::sync::PoisonError::into_inner).iter()
        .filter_map(|(&run, slot)| {
            let draft = lock(slot);
            (draft.dirty && !draft.sealed
                && draft.last_flushed.is_none_or(|at| now.duration_since(at) >= DRAFT_FLUSH_INTERVAL))
                .then(|| (run, slot.clone(), draft.epoch, draft.tail, draft.reasoning.clone(), draft.text.clone()))
        })
        .collect();
    if batch.is_empty() {
        return Ok(());
    }
    inner.writer.call_async(move |conn| {
        db::write_tx(conn, |tx| {
            let mut update = tx.prepare_cached(
                "UPDATE run SET draft_json = ?1, updated_ms = ?2
                 WHERE id = ?3 AND epoch = ?4 AND tail_node_id IS ?5 AND status = 'running'",
            )?;
            let at = db::now_ms();
            for (run, _, epoch, tail, reasoning, text) in &batch {
                let body = json!({ "text": text, "reasoning": reasoning }).to_string();
                update.execute(params![body, at, run, epoch, tail])?;
            }
            Ok(())
        })?;
        for (_, slot, _, _, reasoning, text) in batch {
            let mut draft = lock(&slot);
            draft.last_flushed = Some(now);
            draft.dirty = draft.reasoning.len() != reasoning.len() || draft.text.len() != text.len();
        }
        Ok(())
    }).await
}

pub(super) fn progress_event(addr: &SessionAddr, run_id: i64, epoch: i64, progress: Progress) -> ServerEvent {
    ServerEvent::RunProgress {
        session_uid: addr.session.clone(),
        branch_id: addr.branch.clone(),
        run_id,
        epoch: epoch.max(0) as u64,
        stage: progress.stage,
        completed: progress.completed,
        total: progress.total,
        percent: progress.percent,
        detail: progress.detail,
        cached_tokens: progress.cached_tokens,
        generated_tokens: progress.generated_tokens,
        elapsed_ms: progress.elapsed_ms,
    }
}

impl SessionKernel {
    fn begin_live_draft(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        step_base_seq: u64,
        tail: Option<i64>,
    ) -> Arc<Mutex<LiveDraft>> {
        let draft = Arc::new(Mutex::new(LiveDraft {
            addr: addr.clone(),
            epoch: start.epoch,
            step_base_seq,
            reasoning: String::new(),
            text: String::new(),
            tools: Vec::new(),
            tools_rev: 0,
            sealed: false,
            dirty: false,
            tail,
            last_flushed: None,
            timing: Draft::sent_now(),
        }));
        self.inner.live_drafts.write().unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(start.run_id, draft.clone());
        self.inner.draft_flusher.get_or_init(|| {
            let inner = Arc::downgrade(&self.inner);
            let stop = self.inner.shutdown_token.clone();
            let mut tick = tokio::time::interval_at(
                tokio::time::Instant::now() + DRAFT_FLUSH_INTERVAL,
                DRAFT_FLUSH_INTERVAL,
            );
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            self.inner.backend_work.spawn(async move {
                loop {
                    let now = tokio::select! {
                        biased;
                        () = stop.cancelled() => return,
                        at = tick.tick() => at,
                    };
                    let Some(inner) = inner.upgrade() else { return };
                    if let Err(err) = flush_live_drafts(&inner, now).await {
                        eprintln!("vf-harness: cannot checkpoint drafts: {err}");
                    }
                    #[cfg(test)]
                    inner.draft_checkpointed.notify_one();
                }
            });
        });
        draft
    }

    #[cfg(test)]
    fn on_delta(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        draft: &Mutex<LiveDraft>,
        step_base_seq: u64,
        delta: Delta,
    ) {
        self.on_delta_with_team(addr, start, draft, step_base_seq, None, delta);
    }

    fn on_delta_with_team(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        draft: &Mutex<LiveDraft>,
        step_base_seq: u64,
        team_ctx: Option<&(i64, String)>,
        delta: Delta,
    ) {
        let mut d = lock(draft);
        if d.sealed || self.inner.shutdown_token.is_cancelled() {
            return;
        }
        let (text, reasoning) = match delta {
            Delta::Progress(progress) => {
                d.timing.decoding |= progress.stage == RunProgressStage::Decoding;
                let telemetry = match progress.stage {
                    RunProgressStage::Queued => Some(TeamLiveTelemetry {
                        stage: Some(TeamLiveStage::Queued),
                        ..TeamLiveTelemetry::default()
                    }),
                    RunProgressStage::LoadingWeights => Some(TeamLiveTelemetry {
                        stage: Some(TeamLiveStage::LoadingWeights),
                        ..TeamLiveTelemetry::default()
                    }),
                    RunProgressStage::Prefilling => {
                        let now = tokio::time::Instant::now();
                        let pp_tok_s = progress.completed.and_then(|c| {
                            d.timing.live_rate.record_prefill(
                                c,
                                progress.cached_tokens,
                                progress.elapsed_ms,
                                now,
                            )
                        });
                        Some(TeamLiveTelemetry {
                            stage: Some(TeamLiveStage::Prefilling),
                            pp_completed: progress.completed,
                            pp_total: progress.total,
                            pp_tok_s,
                            tg_tok_s: None,
                        })
                    }
                    RunProgressStage::Decoding => {
                        let now = tokio::time::Instant::now();
                        let tg_tok_s = match (progress.generated_tokens, progress.elapsed_ms) {
                            (Some(generated), Some(elapsed_ms)) => d
                                .timing
                                .live_rate
                                .record_decode_engine(generated, elapsed_ms, now),
                            _ => d.timing.live_rate.tg_tok_s(now),
                        };
                        Some(TeamLiveTelemetry {
                            stage: Some(TeamLiveStage::Decoding),
                            pp_completed: None,
                            pp_total: None,
                            pp_tok_s: d.timing.live_rate.last_pp_tok_s,
                            tg_tok_s,
                        })
                    }
                    RunProgressStage::RunningTool | RunProgressStage::WaitingJob { .. } => {
                        d.timing.live_rate.clear();
                        None
                    }
                };
                drop(d);
                self.send_progress(addr, start, Some(step_base_seq), progress);
                if let Some((team, name)) = team_ctx {
                    self.member_telemetry(*team, &addr.session, name, start.run_id, telemetry);
                }
                return;
            }
            Delta::ToolCall(tool_delta) => {
                let now = Instant::now();
                if !d.timing.decoding {
                    d.timing.decoding = true;
                    self.send_progress(
                        addr,
                        start,
                        Some(step_base_seq),
                        Progress::stage(RunProgressStage::Decoding),
                    );
                }
                let tg_tok_s = d.timing.live_rate.record_decode(tokio::time::Instant::now());
                let pp_tok_s = d.timing.live_rate.last_pp_tok_s;
                d.timing.first_output.get_or_insert(now);
                if let Some((_, end)) = &mut d.timing.thinking {
                    end.get_or_insert(now);
                }
                let changed = tool_draft::apply(&mut d.tools, tool_delta);
                if changed {
                    d.tools_rev = d.tools_rev.wrapping_add(1);
                }
                let label = changed.then(|| tool_draft::team_activity_label(&d.tools)).flatten();
                drop(d);
                if let Some((team, name)) = team_ctx {
                    self.member_telemetry(
                        *team,
                        &addr.session,
                        name,
                        start.run_id,
                        Some(TeamLiveTelemetry {
                            stage: Some(TeamLiveStage::Decoding),
                            pp_completed: None,
                            pp_total: None,
                            pp_tok_s,
                            tg_tok_s,
                        }),
                    );
                    if let Some(label) = label {
                        self.member_activity_cached(
                            *team,
                            &addr.session,
                            name,
                            start.run_id,
                            Some((TeamActivityKind::Tool, &label)),
                            None,
                            false,
                        );
                    }
                }
                if changed {
                    self.inner.bus.sessions.send(addr.session.as_str(), || super::BusEvent::Draft {
                        addr: addr.clone(),
                        run_id: start.run_id,
                        step_base_seq,
                    });
                }
                return;
            }
            Delta::Text(text) => (text, false),
            Delta::Reasoning(text) => (text, true),
        };
        let now = Instant::now();
        if !d.timing.decoding {
            d.timing.decoding = true;
            self.send_progress(addr, start, Some(step_base_seq), Progress::stage(RunProgressStage::Decoding));
        }
        let tg_tok_s = d.timing.live_rate.record_decode(tokio::time::Instant::now());
        let pp_tok_s = d.timing.live_rate.last_pp_tok_s;
        d.timing.first_output.get_or_insert(now);
        if reasoning {
            d.timing.thinking.get_or_insert((now, None));
            d.reasoning.push_str(&text);
        } else {
            if let Some((_, end)) = &mut d.timing.thinking {
                end.get_or_insert(now);
            }
            d.text.push_str(&text);
        }
        d.dirty = true;
        drop(d);
        if let Some((team, name)) = team_ctx {
            self.member_telemetry(
                *team,
                &addr.session,
                name,
                start.run_id,
                Some(TeamLiveTelemetry {
                    stage: Some(TeamLiveStage::Decoding),
                    pp_completed: None,
                    pp_total: None,
                    pp_tok_s,
                    tg_tok_s,
                }),
            );
        }
        self.inner.bus.sessions.send(addr.session.as_str(), || super::BusEvent::Draft {
            addr: addr.clone(),
            run_id: start.run_id,
            step_base_seq,
        });
    }

    /// Broadcasts one stage of a running step. It is volatile like a delta.
    pub(super) fn send_progress(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        step_base_seq: Option<u64>,
        progress: Progress,
    ) {
        self.send_volatile(addr, start, step_base_seq, progress_event(addr, start.run_id, start.epoch, progress));
    }

    fn send_volatile(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        step_base_seq: Option<u64>,
        ev: ServerEvent,
    ) {
        self.inner.bus.sessions.send(addr.session.as_str(), || super::BusEvent::Envelope {
            envelope: Envelope {
                addr: addr.clone(),
                run: Some(start.run_id),
                seq: None,
                ev,
            },
            step_base_seq,
        });
    }

    async fn build_request(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
    ) -> Result<(ModelRequest, u64, Option<i64>, u64), KernelError> {
        let family = self.inner.model.family().to_owned();
        let identity = self.inner.model.identity(start.selection.as_ref());
        let memory_enabled = self.inner.registry.has_core_tool(super::memory::MEMORY_READ);
        let (kernel, addr, start) = (self.clone(), addr.clone(), start.clone());
        self.read_async(move |conn| {
            let tx = conn.transaction()?;
            let conn = &tx;
            let mut prompt = kernel.prompt_snapshot_in(conn, &addr, start.session_id, &start.inherited_guards)?;
            if !start.capabilities.background_jobs {
                prompt.tools.retain(|tool| tool.name != SESSION_SEND);
            }
            let step_base_seq = tree::last_seq(conn, start.session_id, &addr.branch)?;
            let tail: Option<i64> = conn.query_row(
                "SELECT tail_node_id FROM run WHERE id = ?1",
                [start.run_id],
                |row| row.get(0),
            )?;
            let messages = kernel.project_path(
                conn,
                &addr,
                start.session_id,
                tail,
                (&family, identity),
                &prompt.sections,
                memory_enabled,
            )?;
            Ok((
                ModelRequest {
                    selection: start.selection.clone(),
                    messages,
                    tools: prompt.tools,
                    cache_key: Some(addr.session.clone()),
                    disable_tool_calls: false,
                    max_tokens: None,
                    disable_reasoning: false,
                    ephemeral_store: false,
                },
                step_base_seq,
                tail,
                prompt.rev,
            ))
        }).await
    }

    /// Whether a human steer waits on `run_id`. Cross-session deliveries carry `meta.from_session`
    /// and never preempt streaming or auto-deny pending approvals.
    fn has_human_queued_steer(&self, run_id: i64) -> Result<bool, KernelError> {
        self.with_db(|conn| {
            Ok(conn.query_row(
                "SELECT EXISTS(
                     SELECT 1 FROM steer_queue
                     WHERE run_id = ?1 AND status = 'queued'
                       AND json_extract(payload_json, '$.meta.from_session') IS NULL
                 )",
                [run_id],
                |row| row.get(0),
            )?)
        })
    }

    /// Whether any queued entry (human steer or cross-session delivery) waits on `run_id`.
    fn has_any_queued_steer(&self, run_id: i64) -> Result<bool, KernelError> {
        self.with_db(|conn| {
            Ok(conn.query_row(
                "SELECT EXISTS(SELECT 1 FROM steer_queue WHERE run_id = ?1 AND status = 'queued')",
                [run_id],
                |row| row.get(0),
            )?)
        })
    }

    fn has_pending_human_inbound(&self, run_id: i64, session_id: i64) -> Result<bool, KernelError> {
        self.with_db(|conn| {
            Ok(conn.query_row(
                "SELECT EXISTS(
                     SELECT 1 FROM steer_queue
                     WHERE run_id = ?1 AND status = 'queued'
                       AND json_extract(payload_json, '$.meta.from_session') IS NULL
                 )
                     OR EXISTS(
                         SELECT 1 FROM delivery d
                         JOIN message m ON m.id = d.message_id
                         WHERE d.recipient = ?2
                           AND d.status = 'delivered'
                           AND m.source_node IS NULL
                     )",
                params![run_id, session_id],
                |row| row.get(0),
            )?)
        })
    }

    pub(in crate::kernel) fn wake_live_human_inbound(&self) -> Result<(), KernelError> {
        let live_ids: Vec<i64> = lock(&self.inner.live).keys().copied().collect();
        if live_ids.is_empty() {
            return Ok(());
        }
        let ready: Vec<i64> = self.with_db(|conn| {
            let mut stmt = conn.prepare_cached(
                "SELECT r.id FROM run r
                 WHERE r.id = ?1 AND r.status IN ('running', 'parked')
                   AND EXISTS (
                       SELECT 1 FROM delivery d
                       JOIN message m ON m.id = d.message_id
                       WHERE d.recipient = r.session_id
                         AND d.status = 'delivered'
                         AND m.source_node IS NULL
                   )",
            )?;
            let mut out = Vec::new();
            for id in live_ids {
                if stmt.query_row([id], |row| row.get::<_, i64>(0)).optional()?.is_some() {
                    out.push(id);
                }
            }
            Ok(out)
        })?;
        let live = lock(&self.inner.live);
        for run_id in ready {
            if let Some(wake) = live.get(&run_id) {
                wake.send_modify(|_| {});
            }
        }
        Ok(())
    }

    async fn bump_run_epoch(&self, addr: &SessionAddr, start: &mut RunStart) -> Result<bool, KernelError> {
        let (owner, retry_addr, retry_start) = (self.owner().to_owned(), addr.clone(), start.clone());
        let Some((epoch, event)) = self.write_async(move |tx| {
            let (addr, start) = (&retry_addr, &retry_start);
            if !owns_head(tx, &owner, addr, start)? {
                return Ok(None);
            }
            let epoch: i64 = tx.query_row(
                "SELECT COALESCE(MAX(epoch), 0) + 1 FROM run WHERE session_id = ?1 AND branch_id = ?2",
                params![start.session_id, addr.branch],
                |row| row.get(0),
            )?;
            if tx.execute(
                "UPDATE run SET epoch = ?1, draft_json = '', updated_ms = ?2 WHERE id = ?3 AND epoch = ?4 AND status = 'running'",
                params![epoch, db::now_ms(), start.run_id, start.epoch],
            )? == 0 {
                return Ok(None);
            }
            let event = run_state(addr, start.run_id, epoch, "running", start.turn_key.as_deref());
            Ok(Some((epoch, tree::log(tx, start.session_id, None, addr, Some(start.run_id), event)?)))
        }).await? else {
            return Ok(false);
        };
        self.remove_live_draft(start.run_id, start.epoch);
        start.epoch = epoch;
        self.emit(vec![event]);
        Ok(true)
    }

    async fn skip_superseded_calls(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        calls: Vec<(i64, ToolCallReq)>,
    ) -> Result<bool, KernelError> {
        if calls.is_empty() {
            return Ok(false);
        }
        let (owner, addr, start) = (self.owner().to_owned(), addr.clone(), start.clone());
        let (fenced, envs) = self.write_async(move |tx| {
            if !owns_head(tx, &owner, &addr, &start)? {
                return Ok((true, Vec::new()));
            }
            let mut envs = Vec::new();
            let nodes: Vec<ChainNode> = calls
                .iter()
                .map(|(call_node, call)| {
                    (
                        NodeKind::SkippedToolResult,
                        None,
                        Some(*call_node),
                        Some(call.call_id.clone()),
                        "Superseded by user steer".to_owned(),
                        Some(json!({ "is_error": true, "reason": "superseded_by_steer" })),
                    )
                })
                .collect();
            append_chain(tx, &addr, &start, nodes, &[], &mut envs)?;
            Ok((false, envs))
        }).await?;
        self.emit(envs);
        Ok(fenced)
    }

    fn deny_awaiting_approval(&self, call_node: i64) -> Result<bool, KernelError> {
        self.write(|tx| {
            let changed = tx.execute(
                "UPDATE exec SET state = 'denied' WHERE call_node_id = ?1 AND state = 'awaiting'",
                [call_node],
            )?;
            Ok(changed == 1)
        })
    }

    async fn consume_steer(&self, addr: &SessionAddr, start: &RunStart) -> Result<Vec<i64>, KernelError> {
        let (owner, addr, start) = (self.owner().to_owned(), addr.clone(), start.clone());
        let (ids, envs) = self.write_async(move |tx| {
            if !owns_head(tx, &owner, &addr, &start)? { return Ok((Vec::new(), Vec::new())); }
            let queued: Vec<(i64, String, String)> = {
                let mut stmt = tx.prepare_cached(
                    "SELECT seq, op_id, payload_json FROM steer_queue WHERE run_id = ?1 AND status = 'queued' ORDER BY seq",
                )?;
                let rows = stmt.query_map([start.run_id], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?;
                rows.collect::<rusqlite::Result<Vec<_>>>()?
            };
            let mut envs = Vec::new();
            if queued.is_empty() {
                return Ok((Vec::new(), envs));
            }
            let mut nodes = Vec::new();
            let mut attachments = Vec::new();
            for (_, op_id, payload) in &queued {
                let raw: Value = serde_json::from_str(payload)
                    .map_err(|e| KernelError::Invalid(e.to_string()))?;
                if let Some(obj) = raw.as_object()
                    && let Some(meta_val) = obj.get("meta")
                    && meta_val.get("from_session").is_some()
                {
                    let content: Vec<ContentPart> = serde_json::from_value(
                        obj.get("content").cloned().unwrap_or(Value::Array(Vec::new())),
                    )
                    .map_err(|e| KernelError::Invalid(e.to_string()))?;
                    let mut meta = meta_val.clone();
                    if let Some(map) = meta.as_object_mut() {
                        map.insert("op_id".to_owned(), json!(op_id));
                    }
                    nodes.push((
                        NodeKind::Inject,
                        None,
                        None,
                        None,
                        super::content_text(&content),
                        super::content_meta(&content, Some(meta)),
                    ));
                    attachments.push(content);
                } else {
                    let content: Vec<ContentPart> = serde_json::from_value(raw)
                        .map_err(|e| KernelError::Invalid(e.to_string()))?;
                    nodes.push((
                        NodeKind::User,
                        None,
                        None,
                        None,
                        super::content_text(&content),
                        super::content_meta(&content, Some(json!({ "steered": true, "op_id": op_id }))),
                    ));
                    attachments.push(content);
                }
            }
            let (ids, _) = append_chain(tx, &addr, &start, nodes, &attachments, &mut envs)?;
            for ((seq, _, _), id) in queued.iter().zip(&ids) {
                tx.execute(
                    "UPDATE steer_queue SET status = 'applied', applied_node_id = ?1 WHERE seq = ?2",
                    params![id, seq],
                )?;
            }
            Ok((ids, envs))
        }).await?;
        self.emit(envs);
        Ok(ids)
    }

    /// Whether one of the `wait_for` calls `calls` recorded its wait.
    fn waited(&self, calls: &[i64]) -> Result<bool, KernelError> {
        if calls.is_empty() {
            return Ok(false);
        }
        self.with_db(|conn| {
            let mut stmt = conn.prepare_cached(
                "SELECT EXISTS (SELECT 1 FROM exec WHERE call_node_id = ?1 AND state = 'done')",
            )?;
            for call in calls {
                if stmt.query_row([call], |row| row.get::<_, bool>(0))? {
                    return Ok(true);
                }
            }
            Ok(false)
        })
    }

    /// What a finished batch of `session` did: the last message it took in, whether a `send`
    /// went out, whether a `send` failed without writing a post and whether any other call ran.
    fn send_outcomes(
        &self,
        session: i64,
        batch: &[(i64, String, String)],
    ) -> Result<(i64, bool, bool, bool), KernelError> {
        self.with_db(|conn| {
            let inbound = conn.query_row(
                "SELECT COALESCE(MAX(id), 0) FROM node WHERE session_id = ?1 AND kind IN ('user', 'inject')",
                [session],
                |row| row.get(0),
            )?;
            // A refused `send` still records its post. Only a `send` that wrote nothing failed.
            let mut stmt = conn.prepare_cached(
                "SELECT e.state, EXISTS (SELECT 1 FROM message WHERE sender_scope = 'call'
                     AND op = CAST(e.call_node_id AS TEXT))
                 FROM exec e WHERE e.call_node_id = ?1",
            )?;
            let (mut sent, mut failed, mut other) = (false, false, false);
            for (call, _, name) in batch {
                let state: Option<(String, bool)> =
                    stmt.query_row([call], |row| Ok((row.get(0)?, row.get(1)?))).optional()?;
                match (name == SEND, state) {
                    (true, Some((state, _))) if state == "done" => sent = true,
                    (true, Some((_, false)) | None) => failed = true,
                    _ => other = true,
                }
            }
            Ok((inbound, sent, failed, other))
        })
    }

    /// Adopts the posts that wait for the session of a team run into it.
    fn adopt_posts(&self, addr: &SessionAddr, start: &RunStart) -> Result<Vec<i64>, KernelError> {
        if !self.with_db(|conn| team::mail::waiting(conn, start.session_id))? {
            return Ok(Vec::new());
        }
        let (ids, envs) = self.write(|tx| {
            if !owns_head(tx, self.owner(), addr, start)? {
                return Ok((Vec::new(), Vec::new()));
            }
            let mut envs = Vec::new();
            let ids = team::mail::adopt_in_tx(tx, addr, start, &mut envs)?;
            Ok((ids, envs))
        })?;
        self.emit(envs);
        Ok(ids)
    }

    /// Starts a run for each idle member that has posts waiting for it: in the team of `session`,
    /// and the leads of other teams this team posted to. A member that works adopts them at its
    /// next step instead, and its run checks for them again before it ends. Without a tokio
    /// runtime no run can start, so the posts wait for the next wake. A failure only delays the
    /// posts, so it is logged and never fails the caller.
    pub(in crate::kernel) fn wake_team(&self, session: i64) {
        if tokio::runtime::Handle::try_current().is_err() {
            return;
        }
        let waiting = self.with_db(|conn| team::members_to_wake(conn, session));
        let members = match waiting {
            Ok(members) => members,
            Err(err) => {
                eprintln!("vf-harness: could not find members with waiting posts: {err}");
                return;
            }
        };
        for member in members {
            if let Err(err) = self.wake(&member) {
                eprintln!("vf-harness: could not start the run of member {member}: {err}");
            }
        }
    }

    /// Opens a turn of an idle member whose inputs are its waiting posts, and adopts them in the
    /// same transaction. Wakes in this process wait for each other, so a wake never skips a
    /// member only because another wake of this process holds its admission. A held admission
    /// then means a long session change, which wakes the team again when it ends.
    fn wake(&self, member: &str) -> Result<(), KernelError> {
        self.reap_peers()?;
        let wake = lock(&self.inner.wake_gate);
        let Some(admission) = self.try_member_admission(member)? else {
            return Ok(());
        };
        let addr = SessionAddr {
            session: member.to_owned(),
            branch: "main".to_owned(),
        };
        let (start, envs) = self.write(|tx| {
            let s = tree::session(tx, &addr.session)?;
            let mut envs = Vec::new();
            let Some(team_id) = team::member_for(tx, s.id)? else {
                return Ok((None, envs));
            };
            if super::active_run(tx, s.id, &addr.branch)?.is_some() {
                return Ok((None, envs));
            }
            let posts = team::mail::waiting_posts(tx, s.id)?;
            if posts.is_empty() {
                return Ok((None, envs));
            }
            if team::mail::archived(tx, s.id)? {
                team::mail::refuse_in_tx(
                    tx,
                    team_id,
                    s.id,
                    &addr,
                    team::mail::ARCHIVED,
                    &mut envs,
                )?;
                return Ok((None, envs));
            }
            // A person's post starts the run like a prompt and lets the members wake each other
            // again. Only posts of members count against the team's wakes.
            if posts.iter().any(team::mail::Waiting::from_person) {
                team::budget::reset_wakes(tx, team_id)?;
            } else if !posts.iter().any(team::mail::Waiting::is_system)
                && let Err(limit) = team::budget::charge_wake(tx, team_id)?
            {
                team::mail::wake_refused_in_tx(tx, team_id, s.id, &addr, limit, &mut envs)?;
                return Ok((None, envs));
            }
            // The wake also reports each request an earlier run sent and broke off from before
            // it waited. The turn adopts those notices with the posts that woke it.
            team::mail::acknowledge_closed_recipients(
                Some(self), tx, Some(s.id), None, team::mail::AckMode::Sweep, &mut envs,
            )?;
            let posts = team::mail::waiting_posts(tx, s.id)?;
            let b = tree::branch(tx, s.id, &addr)?;
            let inputs = team::mail::post_nodes(&posts);
            let attachments = team::mail::post_attachments(&posts);
            let (start, ids, _) = self.open_turn_in_tx(
                tx, &s, &addr, &b, inputs, &attachments, None, None, self.capabilities, true, &mut envs,
            )?;
            team::mail::adopted_in_tx(tx, team_id, s.id, &addr, &posts, &ids, &mut envs)?;
            Ok((Some(start), envs))
        })?;
        drop(admission);
        drop(wake);
        self.emit(envs);
        if let Some(start) = start {
            self.start_driver(addr, start);
        }
        Ok(())
    }

    /// Ends the run as `done` unless steer or a post arrived since the last boundary. Both
    /// serialize with finish on the write lock, so an entry is either consumed or refused, never
    /// lost.
    pub(super) async fn finish_if_idle(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        question: Option<String>,
        is_root: bool,
    ) -> Result<IdleFinish, KernelError> {
        let (kernel, addr, start) = (self.clone(), addr.clone(), start.clone());
        self.write_async(move |tx| {
            let (addr, start) = (&addr, &start);
            if !owns_head(tx, kernel.owner(), addr, start)? {
                return Ok(IdleFinish::Busy);
            }
            let queued: i64 = tx.query_row(
                "SELECT COUNT(*) FROM steer_queue WHERE run_id = ?1 AND status = 'queued'",
                [start.run_id],
                |row| row.get(0),
            )?;
            if queued > 0 || team::mail::waiting(tx, start.session_id)? {
                return Ok(IdleFinish::Busy);
            }
            let mut envs = Vec::new();
            if let Some(question) = question {
                append_chain(
                    tx,
                    addr,
                    start,
                    vec![(
                        NodeKind::Assistant,
                        None,
                        None,
                        None,
                        question,
                        Some(json!({"source":"driver"})),
                    )],
                    &[],
                    &mut envs,
                )?;
            }
            let b = tree::branch(tx, start.session_id, addr)?;
            let turn_summary = tree::latest_turn_summary(
                tx,
                start.session_id,
                &addr.session,
                &addr.branch,
                b.head,
            )?;
            let updated_siblings = tree::siblings_updates_for_head(
                tx,
                start.session_id,
                &addr.session,
                &addr.branch,
                b.head,
            )?;
            if turn_summary.is_some() || !updated_siblings.is_empty() {
                let tree_rev = tree::last_seq(tx, start.session_id, &addr.branch)? + 1;
                envs.push(tree::log(
                    tx,
                    start.session_id,
                    None,
                    addr,
                    Some(start.run_id),
                    ServerEvent::TreeUpdated {
                        session_uid: addr.session.clone(),
                        tree_rev,
                        updated_siblings,
                        turn_summary,
                    },
                )?);
            }
            envs.extend(kernel.close_run(tx, addr, start.run_id, start.epoch, "done", None, None)?);
            let title_claim = if is_root {
                match kernel.claim_title_in_tx(tx, addr, start.session_id) {
                    Ok(claim) => claim,
                    Err(err) => {
                        eprintln!("vf-harness: could not claim a title: {err}");
                        None
                    }
                }
            } else {
                None
            };
            Ok(IdleFinish::Done(title_claim, envs))
        }).await
    }

    #[allow(clippy::too_many_arguments)]
    async fn commit_turn(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        snap: &RegistrySnapshot,
        turn: &ModelTurn,
        thought_ms: Option<u64>,
        reply_meta: Option<Value>,
        timing: StepTiming,
    ) -> Result<(Vec<(i64, ToolCallReq)>, bool), KernelError> {
        let family = self.inner.model.family().to_owned();
        let rev = snap.rev;
        let (addr, run, turn) = (addr.clone(), start.clone(), turn.clone());
        let (calls, fenced, envs) = self.write_async(move |tx| {
            let start = &run;
            let addr = &addr;
            let effort = start.selection.as_ref().map(|s| s.effort.as_str());
            tx.execute(
                "INSERT INTO generation (session_id, registry_rev, provider, protocol, model, response_id,
                     tokens_in, tokens_out, cache_read, cache_write,
                     ttft_ms, prefill_tokens, prefill_ms, decode_ms, duration_ms, effort)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
                params![
                    start.session_id,
                    i64::try_from(rev).unwrap_or(i64::MAX),
                    turn.provider,
                    turn.protocol,
                    turn.model,
                    turn.response_id,
                    turn.usage.input.and_then(|v| i64::try_from(v).ok()),
                    turn.usage.output.and_then(|v| i64::try_from(v).ok()),
                    turn.usage.cache_read.and_then(|v| i64::try_from(v).ok()),
                    turn.usage.cache_write.and_then(|v| i64::try_from(v).ok()),
                    timing.ttft_ms.and_then(|v| i64::try_from(v).ok()),
                    timing.prefill_tokens.and_then(|v| i64::try_from(v).ok()),
                    timing.prefill_ms.and_then(|v| i64::try_from(v).ok()),
                    timing.decode_ms.and_then(|v| i64::try_from(v).ok()),
                    timing.duration_ms.and_then(|v| i64::try_from(v).ok()),
                    effort,
                ],
            )?;
            let gen_id = Some(tx.last_insert_rowid());
            let mut nodes = Vec::new();
            let has_reasoning = !turn.reasoning.is_empty() || turn.opaque.is_some();
            let emit_assistant = !turn.text.is_empty() || turn.tool_calls.is_empty();
            let mut pending_reply_meta = reply_meta;
            if has_reasoning {
                let mut meta = serde_json::Map::new();
                if let Some(ms) = thought_ms {
                    meta.insert("duration_ms".to_owned(), json!(ms));
                }
                if !emit_assistant
                    && let Some(Value::Object(reply)) = pending_reply_meta.take()
                {
                    for (k, v) in reply {
                        meta.entry(k).or_insert(v);
                    }
                }
                let meta = (!meta.is_empty()).then_some(Value::Object(meta));
                nodes.push((NodeKind::Reasoning, gen_id, None, None, turn.reasoning.clone(), meta));
            }
            if emit_assistant {
                let mut meta = pending_reply_meta.take().unwrap_or_else(|| json!({}));
                meta["finish_reason"] = json!(turn.finish_reason);
                nodes.push((NodeKind::Assistant, gen_id, None, None, turn.text.clone(), Some(meta)));
            }
            for call in &turn.tool_calls {
                let mut meta = serde_json::Map::new();
                meta.insert("tool".to_owned(), json!(call.name));
                meta.insert("args".to_owned(), call.args.clone());
                meta.insert("thought".to_owned(), json!(call.thought));
                if let Some(Value::Object(reply)) = pending_reply_meta.take() {
                    meta.insert("reply_meta".to_owned(), Value::Object(reply));
                }
                nodes.push((
                    NodeKind::ToolCall,
                    gen_id,
                    None,
                    Some(call.call_id.clone()),
                    call.args.to_string(),
                    Some(Value::Object(meta)),
                ));
            }
            let mut envs = Vec::new();
            let (ids, fenced) = append_chain(tx, addr, start, nodes, &[], &mut envs)?;
            if let (Some(opaque), true, Some(first)) = (&turn.opaque, has_reasoning, ids.first()) {
                tx.execute(
                    "INSERT INTO provider_opaque (node_id, provider_family, opaque_blob) VALUES (?1, ?2, ?3)",
                    params![first, family, opaque],
                )?;
            }
            tx.execute("UPDATE run SET draft_json = '' WHERE id = ?1", [start.run_id])?;
            let Usage {
                input,
                output,
                cache_read,
                cache_write,
                prefill_tokens,
                prefill_ms,
                prefill_tok_s,
                decode_ms,
                decode_tok_s,
                ..
            } = turn.usage;
            if [input, output, cache_read, cache_write].iter().any(Option::is_some) {
                envs.push(tree::log(
                    tx,
                    start.session_id,
                    None,
                    addr,
                    Some(start.run_id),
                    ServerEvent::UsageUpdated {
                        session_uid: addr.session.clone(),
                        branch_id: addr.branch.clone(),
                        used: input.unwrap_or(0)
                            .saturating_add(output.unwrap_or(0))
                            .saturating_add(cache_read.unwrap_or(0))
                            .saturating_add(cache_write.unwrap_or(0)),
                        size: None,
                        input_tokens: input,
                        output_tokens: output,
                        cache_read_tokens: cache_read,
                        cache_write_tokens: cache_write,
                        prefill_tokens,
                        prefill_ms,
                        prefill_tok_s,
                        decode_ms,
                        decode_tok_s,
                        session_speed: tree::session_speed(tx, start.session_id)?,
                    },
                )?);
            }
            let call_ids = &ids[ids.len() - turn.tool_calls.len().min(ids.len())..];
            let calls: Vec<(i64, ToolCallReq)> = call_ids.iter().copied().zip(turn.tool_calls.iter().cloned()).collect();
            Ok((calls, fenced, envs))
        }).await?;
        self.remove_live_draft(start.run_id, start.epoch);
        self.emit(envs);
        Ok((calls, fenced))
    }

    /// The lock, approval, and frozen policy have been checked. Commit the
    /// intent and all rewrite state together before polling the tool.
    #[allow(clippy::too_many_arguments)]
    fn launch(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        call_node: i64,
        call: &ToolCallReq,
        admission: Admission<'_>,
        guard: Option<&super::rollback::FileWriteGuard>,
        effects: Effects,
        state_owner: Option<&str>,
        cancel: &watch::Receiver<bool>,
    ) -> Result<Launch, KernelError> {
        let (launch,envs)=self.write(|tx| {
            let mut envs=Vec::new();
            if *cancel.borrow() || !owns_head(tx,self.owner(),addr,start)? {
                return Ok((Launch::Fenced,envs));
            }
            let updated=match admission {
                Admission::Allowed(class,fp) => tx.execute(
                    "INSERT INTO exec (call_node_id,run_id,class,state,final_args_json,approval_fp,lock_protocol)
                     VALUES (?1,?2,?3,'intent',?4,?5,?6)",
                    params![call_node,start.run_id,class.as_str(),call.args.to_string(),fp,db::WRITE_LOCK_PROTOCOL],
                )?,
                Admission::Approved(fp) => tx.execute(
                    "UPDATE exec SET state='intent' WHERE call_node_id=?1 AND run_id=?2 AND state='approved' AND approval_fp=?3",
                    params![call_node,start.run_id,fp],
                )?,
                Admission::Sandbox => tx.execute(
                    "UPDATE exec SET state='intent' WHERE call_node_id=?1 AND run_id=?2 AND state='failed'",
                    params![call_node,start.run_id],
                )?,
            };
            if updated!=1 { return Ok((Launch::Fenced,envs)); }
            if let Some(guard)=guard && Self::bind_tool_write(tx,&start.workspace,call_node,guard)? {
                tx.execute("UPDATE exec SET state='failed' WHERE call_node_id=?1",[call_node])?;
                return Ok((Launch::Busy,envs));
            }
            effects.apply(self,tx,addr,start,HookPoint::PrepareToolArgs,&mut envs)?;
            let state=state_owner.map(|plugin|{
                let parent=tree::branch(tx,start.session_id,addr)?.head;
                super::plugin_state::snapshot(tx,start.session_id,parent,plugin)
            }).transpose()?;
            envs.push(tree::log(tx,start.session_id,None,addr,Some(start.run_id),
                tool_event(addr,start,call_node,&call.name,ExecStatus::Intent))?);
            Ok((Launch::Started(state),envs))
        })?;
        self.emit(envs);
        Ok(launch)
    }

    #[allow(clippy::too_many_arguments)]
    fn request_approval(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        call_node: i64,
        call: &ToolCallReq,
        origin: Origin,
        class: ExecClass,
        plugin_id: &str,
        args: &Value,
        fp: &str,
        principal: &Principal,
        actuation: Option<(&Option<String>, &Option<SessionGrant>, &Value)>,
    ) -> Result<bool, KernelError> {
        let envs = self.write(|tx| {
            if !owns_head(tx,self.owner(),addr,start)? {
                return Ok(None);
            }
            tx.execute(
                "INSERT INTO exec (call_node_id, run_id, class, state, final_args_json, approval_fp, lock_protocol)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![call_node, start.run_id, class.as_str(), if start.capabilities.interactive_approvals { "awaiting" } else { "denied" }, args.to_string(), fp, db::WRITE_LOCK_PROTOCOL],
            )?;
            let session_rule = self.approval_binding(&start.workspace).and_then(|binding| {
                match actuation {
                    Some((_, grant, _)) => grant.as_ref().map(|grant| grant.view(&binding.workspace)),
                    None => call_session_grant(origin, class, Some(plugin_id), &call.name, args, &binding.workspace)
                        .map(|grant| grant.view(&binding.workspace)),
                }
            });
            let session_reason = if origin == Origin::Core
                && plugin_id == SESSION_TOOLS
                && matches!(call.name.as_str(), SESSION_SEND | SESSION_ARCHIVE)
            {
                self.session_approval_reason(tx, start.session_id, args)?
            } else {
                None
            };
            let mut envs = subtask::approval(tx,start,addr,
                ServerEvent::ApprovalRequested {
                    session_uid: addr.session.clone(),
                    branch_id: addr.branch.clone(),
                    run_id: start.run_id,
                    approval: ApprovalId { call_node_id: call_node, fingerprint: fp.to_owned() },
                    tool: call.name.clone(),
                    args: actuation.map_or(args, |(_, _, original)| original).clone(),
                    principal: principal.label(),
                    reason: actuation
                        .and_then(|(reason, _, _)| reason.clone())
                        .or(session_reason),
                    session_rule,
                    scope_tags: if call.name == JOB_START {
                        vec!["background".to_owned()]
                    } else {
                        Vec::new()
                    },
                },
            )?;
            if start.capabilities.interactive_approvals
                && tx.execute("UPDATE run SET status = 'parked' WHERE id = ?1 AND status = 'running'", [start.run_id])? == 1
            {
                envs.push(tree::log(tx, start.session_id, None, addr, Some(start.run_id), run_state(addr, start.run_id, start.epoch, "parked", start.turn_key.as_deref()))?);
            }
            Ok(Some(envs))
        })?;
        let asked = envs.is_some();
        self.emit(envs.unwrap_or_default());
        Ok(asked)
    }

    /// The boundary session approvals of `workspace` hold in: its canonical path and the host
    /// sandbox policy there.
    fn approval_binding(&self, workspace: &Path) -> Option<ApprovalBinding> {
        let workspace = workspace.canonicalize().ok()?;
        let policy = self.inner.plugin_host.policy_for(&workspace).ok()?;
        Some(ApprovalBinding { workspace, policy })
    }

    /// What allowing the pending call `call_node` for the rest of its session grants, read
    /// inside the transaction that settles it. A call that cannot be remembered safely fails, so
    /// the approval stays pending and the person can allow it once.
    pub(super) fn session_grant(
        &self,
        tx: &Transaction<'_>,
        call_node: i64,
    ) -> Result<(String, ApprovalBinding, SessionGrant), KernelError> {
        let (session, workspace, meta, args, class): (String, String, Option<String>, Option<String>, Option<String>) = tx
            .query_row(
                "SELECT s.uid, s.workspace_root, n.meta_json, e.final_args_json, e.class
                 FROM node n JOIN session s ON s.id = n.session_id
                 JOIN exec e ON e.call_node_id = n.id WHERE n.id = ?1",
                [call_node],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?)),
            )?;
        let parse = |text: Option<String>| {
            text.and_then(|text| serde_json::from_str::<Value>(&text).ok())
                .unwrap_or(Value::Null)
        };
        let meta = parse(meta);
        let args = parse(args);
        let class = class.as_deref().and_then(parse_exec_class);
        let (rule, _) = approval_metadata(tx, &session, call_node)?;
        let grant = self
            .approval_binding(Path::new(&workspace))
            .and_then(|binding| {
                let tool = meta.get("tool")?.as_str()?;
                let grant = if class == Some(ExecClass::Plugin) {
                    let mut parts = rule.as_ref()?.id.strip_prefix("actuate:")?.split(':');
                    let (plugin, tool, domain) = (parts.next()?, parts.next()?, parts.next()?);
                    SessionGrant::Actuate { plugin: plugin.to_owned(), tool: tool.to_owned(), domain: domain.to_owned() }
                } else { stored_session_grant(class, tool, &args, &binding.workspace)? };
                Some((binding, grant))
            });
        let Some((binding, grant)) = grant else {
            return Err(KernelError::Invalid(
                "this call cannot be allowed for the session. Allow it once instead".to_owned(),
            ));
        };
        Ok((session, binding, grant))
    }

    /// Records an approval for the rest of `session`. A new workspace or sandbox policy drops
    /// the approvals given under the old one.
    pub(super) fn remember_approval(
        &self,
        session: String,
        binding: ApprovalBinding,
        grant: SessionGrant,
    ) {
        let mut all = lock(&self.inner.session_approvals);
        let approvals = all
            .entry(session)
            .or_insert_with(|| SessionApprovals::new(binding.clone()));
        if *approvals.binding() != binding {
            *approvals = SessionApprovals::new(binding);
        }
        approvals.add(grant);
    }

    /// The approval a person gave for the rest of `session` that covers this tool call.
    #[allow(clippy::too_many_arguments)]
    fn session_allows(
        &self,
        session: &str,
        workspace: &Path,
        grant: Option<SessionGrant>,
    ) -> Option<SessionRuleView> {
        let binding = self.approval_binding(workspace)?;
        let grant = grant?;
        let all = lock(&self.inner.session_approvals);
        let covering = all.get(session)?.covering(&binding, &grant)?;
        Some(covering.view(&binding.workspace))
    }

    /// Fills the session approvals of `snapshot` and what each pending approval would remember.
    pub(super) fn attach_session_rules(&self, snapshot: &mut super::PathSnapshot, workspace: &Path) {
        let Some(binding) = self.approval_binding(workspace) else {
            return;
        };
        for approval in &mut snapshot.approvals {
            if approval.class == Some(ExecClass::Plugin) { continue; }
            approval.session_rule =
                stored_session_grant(approval.class, &approval.tool, &approval.args, &binding.workspace)
                    .map(|grant| grant.view(&binding.workspace));
        }
        snapshot.session_rules = lock(&self.inner.session_approvals)
            .get(&snapshot.addr.session)
            .filter(|approvals| *approvals.binding() == binding)
            .map(SessionApprovals::rules)
            .unwrap_or_default();
    }

    /// Revokes the session approval `id` of session `uid` and returns the rules left in force.
    /// `restore_session_rule` can put it back.
    pub fn revoke_session_rule(&self, uid: &str, id: &str) -> Result<Vec<SessionRuleView>, KernelError> {
        self.change_session_rules(uid, id, SessionApprovals::revoke)
    }

    /// Puts back the session approval `id` that `revoke_session_rule` took out, and returns the
    /// rules in force. Only a revoked rule of the same session comes back.
    pub fn restore_session_rule(&self, uid: &str, id: &str) -> Result<Vec<SessionRuleView>, KernelError> {
        self.change_session_rules(uid, id, SessionApprovals::restore)
    }

    fn change_session_rules(
        &self,
        uid: &str,
        id: &str,
        change: fn(&mut SessionApprovals, &str) -> Option<SessionRuleView>,
    ) -> Result<Vec<SessionRuleView>, KernelError> {
        let workspace = self.session_workspace(uid)?;
        let binding = self.approval_binding(&workspace);
        let mut all = lock(&self.inner.session_approvals);
        let approvals = all
            .get_mut(uid)
            .filter(|approvals| Some(approvals.binding()) == binding.as_ref())
            .ok_or_else(|| KernelError::NotFound(format!("session rule {id}")))?;
        change(approvals, id).ok_or_else(|| KernelError::NotFound(format!("session rule {id}")))?;
        Ok(approvals.rules())
    }

    /// The workspace root of session `uid`.
    pub fn session_workspace(&self, uid: &str) -> Result<PathBuf, KernelError> {
        self.with_db(|conn| Ok(PathBuf::from(tree::session(conn, uid)?.workspace_root)))
    }

    fn unpark(&self, addr: &SessionAddr, start: &RunStart) -> Result<(), KernelError> {
        let offers = lock(&self.inner.sandbox_offers);
        if offers
            .values()
            .any(|offer| offer.run.run_id == start.run_id)
        {
            return Ok(());
        }
        let envs = self.write(|tx| {
            let resumed = tx.execute(
                "UPDATE run SET status = 'running' WHERE id = ?1 AND status = 'parked'
                 AND NOT EXISTS (SELECT 1 FROM exec WHERE run_id = ?1 AND state = 'awaiting')",
                [start.run_id],
            )?;
            if resumed == 1 {
                return Ok(vec![tree::log(
                    tx,
                    start.session_id,
                    None,
                    addr,
                    Some(start.run_id),
                    run_state(addr, start.run_id, start.epoch, "running", start.turn_key.as_deref()),
                )?]);
            }
            Ok(Vec::new())
        })?;
        drop(offers);
        self.emit(envs);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn commit_sandbox_result(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        call_node: i64,
        call: &ToolCallReq,
        out: &ToolOutput,
        ran_ms: Option<u64>,
        grant: Option<&Grant>,
        allowed: bool,
        is_core: bool,
        effects: Effects,
        write_receipt: Option<&super::rollback::WriteReceipt>,
    ) -> Result<bool, KernelError> {
        let details = sandbox_action::result_details(
            out,
            grant,
            &call.name,
            &call.args,
            allowed,
            is_core,
            write_receipt,
        );
        self.commit_tool_output(
            addr,
            start,
            call_node,
            call,
            Outcome::Ran(out.clone(), ran_ms),
            None,
            details,
            grant.is_some(),
            effects,
            None,
        ).await
    }

    /// Commits a tool result after the run tail. A result whose run was fenced still lands in the
    /// tree as a receipt but never moves the branch head.
    async fn commit_result(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        call_node: i64,
        call: &ToolCallReq,
        out: ToolOutput,
        denial: Option<Denial>,
    ) -> Result<bool, KernelError> {
        let details =
            sandbox_action::result_details(&out, None, &call.name, &call.args, false, false, None);
        self.commit_tool_output(
            addr,
            start,
            call_node,
            call,
            Outcome::Ran(out, None),
            denial,
            details,
            false,
            Effects::default(),
            None,
        ).await
    }

    #[allow(clippy::too_many_arguments)]
    async fn commit_tool_output(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        call_node: i64,
        call: &ToolCallReq,
        outcome: Outcome,
        denial: Option<Denial>,
        mut details: Value,
        awaiting_grant: bool,
        effects: Effects,
        active: Option<super::jobs::ActiveTaskGuard<'_>>,
    ) -> Result<bool, KernelError> {
        let sends = matches!(
            &outcome,
            Outcome::Commit(
                KernelCall::Send(_) | KernelCall::StartMember(_) | KernelCall::WaitFor(_),
                ..
            )
        );
        let prepared: Vec<_> = match &outcome {
            Outcome::Commit(_, _, _, copies) => copies.iter().flatten()
                .filter_map(|copy| copy.as_ref().ok().map(|copy| copy.uid.clone())).collect(),
            _ => Vec::new(),
        };
        let discard_copies = || {
            for uid in &prepared {
                let _ = self.remove_copy(uid);
            }
        };
        let media_plugin = match &outcome {
            Outcome::Plugin(_, _, plugin, attachments, _)
                if attachments.iter().any(|a| a.audience != vf_harness_proto::tree::AttachmentAudience::ModelOnly) =>
            {
                Some(plugin.clone())
            }
            _ => None,
        };
        let (kernel, branch, run, request) = (self.clone(), addr.clone(), start.clone(), call.clone());
        let written = self.write_async(move |tx| {
            let (addr, start, call, outcome) = (&branch, &run, &request, &outcome);
            let mut envs = Vec::new();
            let active = owns_head(tx,kernel.owner(),addr,start)?;
            // A kernel change commits only while its run still owns the branch.
            if !active && (denial.is_some() || matches!(outcome, Outcome::Commit(..))) {
                lock(&kernel.inner.plan_blocks).remove(&call_node);
                return Ok((true, envs, false));
            }
            let mut used_copy = false;
            let committed;
            let mut ran_ms = None;
            let out = match outcome {
                Outcome::Plugin(out, ms, _, _, _) => {
                    ran_ms = Some(*ms);
                    out
                }
                Outcome::Ran(out, ms) => {
                    ran_ms = *ms;
                    out
                }
                Outcome::Commit(KernelCall::Send(args), ..) => {
                    committed = team::mail::post_in_tx(tx, start.session_id, call_node, Some(start.run_id), args, &mut envs)?;
                    &committed
                }
                Outcome::Commit(KernelCall::StartMember(args), _, _, prepared) => {
                    let (out, used) = team::start_members_in_tx(
                        tx, start.session_id, call_node, args, prepared, start.selection.as_ref().filter(|_| {
                            kernel.model_catalog().is_some_and(super::model::ModelCatalog::is_public)
                        }),
                        &mut envs,
                    )?;
                    used_copy = used;
                    committed = out;
                    &committed
                }
                Outcome::Commit(KernelCall::WaitFor(message), ..) => {
                    committed =
                        team::mail::wait_in_tx(Some(&kernel), tx, start.session_id, addr, *message, &mut envs)?;
                    &committed
                }
                Outcome::Commit(KernelCall::SetTitle(title), ..) => {
                    committed = super::sessions::title_in_tx(tx, start.session_id, addr, title, &mut envs)?;
                    &committed
                }
                Outcome::Commit(KernelCall::UpdatePlan(plan), ..) => {
                    committed = ToolOutput::ok(plan.receipt());
                    &committed
                }
            };
            let (plugin, attachments, task_summary) = match outcome {
                Outcome::Plugin(_, _, plugin, attachments, task) => (Some(plugin.as_str()), attachments.as_slice(), task.as_ref()),
                _ => (None, &[][..], None),
            };
            let attachment_error = super::blob::check_tools(tx, attachments).err();
            let failure = attachment_error.as_ref().map(|err| ToolOutput::error(err.to_string()));
            let out = failure.as_ref().unwrap_or(out);
            // A tool error keeps the attachments it finished. Only a failed attachment check drops them.
            let attachments = if failure.is_some() { &[] } else { attachments };
            let failed_task = attachment_error.as_ref().map(|err| super::plugin_receipts::TaskReceiptSummary {
                total: task_summary.map_or(1, |summary| summary.total),
                done: 0,
                cancelled: false,
                error: Some(err.to_string()),
            });
            let task_summary = failed_task.as_ref().or(task_summary);
            let state = if denial.is_some() {
                ExecStatus::Denied
            } else if out.is_error {
                ExecStatus::Failed
            } else {
                ExecStatus::Done
            };
            if active && attachment_error.is_none() {
                let effects=effects.apply(&kernel,tx,addr,start,HookPoint::PostTool,&mut envs)?;
                if !effects.details.is_empty() {
                    details["plugins"] = Value::Object(effects.details);
                }
            }
            let mut meta = json!({ "tool": call.name, "is_error": out.is_error, "status": state.as_str(), "final_args":call.args });
            if let Some(plugin) = plugin { meta["plugin_id"] = json!(plugin); }
            super::plugin_receipts::attach_image_meta(&mut meta, attachments);
            if let Some(ms) = ran_ms {
                meta["duration_ms"] = Value::from(ms);
            }
            let rule_hit = lock(&kernel.inner.rule_hits).remove(&call_node);
            if let Some(rule) = &rule_hit {
                meta["approved_by_rule"] = Value::String(rule.clone());
            }
            let plan_blocked = lock(&kernel.inner.plan_blocks).remove(&call_node);
            if plan_blocked {
                meta["policy_blocked"] = Value::String("plan".to_owned());
            }
            let human_approved = lock(&kernel.inner.human_approved).remove(&call_node);
            let approval_source = if plan_blocked {
                vf_harness_proto::tree::ToolApprovalSource::BlockedInPlan
            } else if state == ExecStatus::Denied {
                vf_harness_proto::tree::ToolApprovalSource::Denied
            } else if let Some(rule) = rule_hit {
                vf_harness_proto::tree::ToolApprovalSource::AllowedByRule { rule }
            } else if human_approved {
                vf_harness_proto::tree::ToolApprovalSource::ApprovedOnce
            } else {
                vf_harness_proto::tree::ToolApprovalSource::Auto
            };
            if let Ok(val) = serde_json::to_value(&approval_source) {
                meta["approval_source"] = val;
            }
            if call.name == "bash" {
                let parsed_exit = details
                    .get("exit_code")
                    .and_then(Value::as_i64)
                    .and_then(|v| i32::try_from(v).ok())
                    .or_else(|| {
                        out.content
                            .rsplit_once("[exit ")
                            .and_then(|(_, rest)| rest.strip_suffix(']'))
                            .and_then(|code| code.trim().parse::<i32>().ok())
                    });
                if let Some(code) = parsed_exit {
                    meta["exit_code"] = Value::from(code);
                }
            }
            if details.as_object().is_some_and(|fields| !fields.is_empty()) {
                meta["ui_details"] = details;
            }
            // The receipt carries the plan it commits, so a path reads its plan from its own
            // nodes. The receipt is the next node of this transaction.
            let plan = match outcome {
                Outcome::Commit(KernelCall::UpdatePlan(plan), ..) => {
                    let next: i64 = tx.query_row("SELECT COALESCE(MAX(id), 0) + 1 FROM node", [], |row| row.get(0))?;
                    let snapshot = plan.snapshot(&addr.branch, next);
                    meta["plan"] = serde_json::to_value(&snapshot).map_err(|err| KernelError::Invalid(err.to_string()))?;
                    Some(snapshot)
                }
                _ => None,
            };
            let node = (
                NodeKind::ToolResult,
                None,
                Some(call_node),
                Some(call.call_id.clone()),
                out.content.clone(),
                Some(meta),
            );
            let (ids, fenced) = append_attached_chain(tx, addr, start, vec![node], &[], attachments, &mut envs)?;
            if ids.is_empty() {
                if plugin.is_some() {
                    envs.extend(kernel.settle_detached_backend_task_in_tx(tx, addr, call_node, out, attachments, task_summary)?);
                }
                return Ok((true, envs, false));
            }
            if let Some(plan) = plan {
                if ids.first() != Some(&plan.updated_node_id) {
                    return Err(KernelError::Invalid("the plan receipt took another node id".into()));
                }
                envs.push(tree::log(tx, start.session_id, None, addr, Some(start.run_id), ServerEvent::PlanUpdated {
                    session_uid: addr.session.clone(),
                    branch_id: addr.branch.clone(),
                    run_id: start.run_id,
                    plan,
                })?);
            }
            if let Some(Denial::Guard(class,fp))=denial {
                tx.execute(
                    "INSERT INTO exec (call_node_id, run_id, class, state, final_args_json, approval_fp, lock_protocol)
                     VALUES (?1, ?2, ?3, 'denied', ?4, ?5, ?6)",
                    params![call_node,start.run_id,class.as_str(),call.args.to_string(),fp,db::WRITE_LOCK_PROTOCOL],
                )?;
            } else if let Outcome::Commit(_, class, fp, _) = outcome {
                tx.execute(
                    "INSERT INTO exec (call_node_id, run_id, class, state, final_args_json, approval_fp, lock_protocol)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                    params![call_node,start.run_id,class.as_str(),state.as_str(),call.args.to_string(),fp,db::WRITE_LOCK_PROTOCOL],
                )?;
            } else {
                tx.execute(
                    "UPDATE exec SET state = ?1, file_path = COALESCE(?2, file_path)
                     WHERE call_node_id = ?3 AND run_id = ?4",
                    params![state.as_str(),out.file_path,call_node,start.run_id],
                )?;
            }
            if let Some(plugin) = plugin {
                super::plugin_receipts::index(tx, call_node, plugin, &call.name, start.session_id, &addr.branch, state.as_str(), ids[0], task_summary)?;
                tx.execute("DELETE FROM backend_task WHERE call_node_id=?1", [call_node])?;
            }
            envs.extend(subtask::approval(tx,start,addr,tool_event(addr,start,call_node,&call.name,state))?);
            if awaiting_grant && !fenced {
                let parked = tx.execute(
                    "UPDATE run SET status = 'parked' WHERE id = ?1 AND status = 'running'",
                    [start.run_id],
                )?;
                if parked == 1 {
                    envs.push(tree::log(
                        tx, start.session_id, None, addr, Some(start.run_id),
                        run_state(addr, start.run_id, start.epoch, "parked", start.turn_key.as_deref()),
                    )?);
                }
            }
            Ok((fenced, envs, used_copy))
        }).await;
        let (fenced, envs, used_copy) = match written {
            Ok(value) => value,
            Err(err) => {
                discard_copies();
                return Err(err);
            }
        };
        if !used_copy {
            discard_copies();
        }
        self.emit(envs);
        if let Some(plugin) = media_plugin { self.patch_media_receipt(&plugin, call_node, active); }
        if sends && !fenced {
            self.wake_team(start.session_id);
        }
        Ok(fenced)
    }
}

fn tool_event(
    addr: &SessionAddr,
    start: &RunStart,
    call_node: i64,
    tool: &str,
    status: ExecStatus,
) -> ServerEvent {
    ServerEvent::ToolCallUpdated {
        session_uid: addr.session.clone(),
        branch_id: addr.branch.clone(),
        run_id: start.run_id,
        call_node_id: call_node,
        tool: tool.to_owned(),
        status,
    }
}

pub(super) struct PromptSnapshot {
    pub rev: u64,
    pub tools: Vec<crate::ext::ToolSpec>,
    pub sections: Vec<(String, String)>,
}

/// Filters tools by session role for runs and context probes.
pub(super) fn retain_session_tools(
    conn: &rusqlite::Connection,
    session: i64,
    tools: &mut Vec<crate::ext::ToolSpec>,
    snap: &RegistrySnapshot,
) -> Result<(), KernelError> {
    let member = team::member_for(conn, session)?.is_some();
    let leads = team::leads(conn, session)?;
    let names = super::sessions::names_itself(conn, session)?;
    let team_policy = team::run_policy(conn, session)?;
    let mcp = !member || team_policy == Some(RunPolicy::HOST);
    let readonly_team = team_policy.is_some_and(|preset| preset.access == SandboxMode::ReadOnly);
    tools.retain(|tool| match tool.name.as_str() {
        SEND | WAIT_FOR => member,
        START_MEMBER | RETIRE_MEMBER | MEMBER_DIFF | HANDOFF_MEMBER => leads,
        SET_TITLE => names,
        SESSION_LIST | SESSION_READ => !member || leads,
        SESSION_SEND | SESSION_ARCHIVE => !member || (leads && !readonly_team),
        MEMORY_WRITE => !member && !leads,
        _ => (tool.class != ExecClass::Mcp || mcp)
            && !snap.tool_with_origin(&tool.name).and_then(|(id, _, _)| snap.plugin_tool(id, &tool.name))
                .is_some_and(|entry| entry.ui_only() || (member || leads)
                    && entry.class() == vf_harness_proto::ext::PluginToolClass::Actuate),
    });
    Ok(())
}

pub(super) fn parse_exec_class(name: &str) -> Option<ExecClass> {
    match name {
        "read" => Some(ExecClass::Read),
        "fs_write" => Some(ExecClass::FsWrite),
        "shell" => Some(ExecClass::Shell),
        "plugin" => Some(ExecClass::Plugin),
        "mcp" => Some(ExecClass::Mcp),
        _ => None,
    }
}

fn call_session_grant(origin: Origin, class: ExecClass, plugin_id: Option<&str>, tool: &str, args: &Value, workspace: &Path) -> Option<SessionGrant> {
    match origin {
        Origin::Core => SessionGrant::of_call(tool, args, workspace),
        Origin::UserGlobal | Origin::Session => SessionGrant::of_mcp_call(origin, class, plugin_id, tool),
        Origin::Project => None,
    }
}

fn approval_metadata(conn: &rusqlite::Connection, session: &str, call: i64)
    -> Result<(Option<SessionRuleView>, Option<String>), KernelError>
{
    let event = conn.query_row(
        "SELECT payload_json FROM change_log WHERE session_id = (SELECT id FROM session WHERE uid=?1)
         AND json_extract(payload_json, '$.ev.type') = 'approval_requested'
         AND json_extract(payload_json, '$.ev.approval.call_node_id') = ?2
         ORDER BY seq DESC LIMIT 1",
        params![session, call], |row| row.get::<_, String>(0),
    ).optional()?;
    Ok(match event.and_then(|payload| serde_json::from_str::<Envelope>(&payload).ok()).map(|env| env.ev) {
        Some(ServerEvent::ApprovalRequested { session_rule, reason, .. }) => (session_rule, reason),
        _ => (None, None),
    })
}

fn stored_session_grant(class: Option<ExecClass>, tool: &str, args: &Value, workspace: &Path) -> Option<SessionGrant> {
    match class {
        Some(ExecClass::Mcp) => SessionGrant::of_mcp_call(Origin::UserGlobal, ExecClass::Mcp, None, tool),
        _ => SessionGrant::of_call(tool, args, workspace),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::RunStart;
    use super::{Draft, Duration, Instant};
    use crate::builtin::{self, guard::PermissionMode};
    use crate::ext::BoxFuture;
    use crate::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};
    use crate::kernel::{HostInjection, db, tree};

    #[test]
    fn reply_meta_measures_the_rate_after_the_first_token_over_a_real_window() {
        let at = |ago_ms: u64| Instant::now().checked_sub(Duration::from_millis(ago_ms));
        let draft = |sent_ago: u64, first_ago: u64| Draft {
            sent: at(sent_ago),
            first_output: at(first_ago),
            ..Draft::default()
        };
        let out = |tokens: u64| super::Usage {
            output: Some(tokens),
            ..super::Usage::default()
        };
        let long = draft(1_300, 1_000).reply_meta(&out(41)).unwrap();
        let ttft = long["ttft_ms"].as_u64().unwrap();
        assert!((290..=330).contains(&ttft), "{ttft}");
        let rate = long["tok_s"].as_f64().unwrap();
        assert!((35.0..=40.5).contains(&rate), "40 tokens after the first over about 1 s: {rate}");
        assert_eq!(long["decode_tok_s"].as_f64(), Some(rate));
        assert!(draft(500, 400).reply_meta(&out(1)).unwrap().get("tok_s").is_none(), "one token has no rate");
        assert!(draft(10, 0).reply_meta(&out(900)).unwrap().get("tok_s").is_none(), "a burst under 50 ms has no rate");
        assert!(Draft::default().reply_meta(&out(10)).is_none(), "a step that streamed nothing has no meta");

        let authoritative = draft(200, 100)
            .reply_meta(&super::Usage {
                output: Some(50),
                prefill_tokens: Some(1024),
                prefill_ms: Some(80),
                prefill_tok_s: Some(12800.0),
                decode_ms: Some(500),
                decode_tok_s: Some(98.4),
                ..super::Usage::default()
            })
            .unwrap();
        assert_eq!(authoritative["prefill_tokens"], 1024);
        assert_eq!(authoritative["prefill_ms"], 80);
        assert_eq!(authoritative["prefill_tok_s"], 12800.0);
        assert_eq!(authoritative["decode_tokens"], 50);
        assert_eq!(authoritative["decode_ms"], 500);
        assert_eq!(authoritative["decode_tok_s"], 98.4);
        assert_eq!(authoritative["tok_s"], 98.4);
    }

    struct Silent;

    impl Model for Silent {
        fn family(&self) -> &str {
            "silent"
        }

        fn complete<'a>(
            &'a self,
            _: ModelRequest,
            _: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            Box::pin(async { Ok(ModelTurn::default()) })
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum ParseOutcome {
        Recover,
        Exhaust,
        Fence,
        Cancel,
    }

    struct ParseModel {
        outcome: ParseOutcome,
        db_path: std::path::PathBuf,
        kernel: std::sync::OnceLock<std::sync::Weak<crate::kernel::Inner>>,
        attempts: std::sync::Mutex<Vec<(ModelRequest, i64, String)>>,
    }

    impl Model for ParseModel {
        fn family(&self) -> &str {
            "fixture"
        }

        fn complete<'a>(
            &'a self,
            req: ModelRequest,
            sink: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            Box::pin(async move {
                let conn = rusqlite::Connection::open(&self.db_path).unwrap();
                let (id, epoch, draft): (i64, i64, String) = conn
                    .query_row("SELECT id, epoch, draft_json FROM run", [], |row| {
                        Ok((row.get(0)?, row.get(1)?, row.get(2)?))
                    })
                    .unwrap();
                let mut attempts = super::lock(&self.attempts);
                let attempt = attempts.len();
                attempts.push((req, epoch, draft));
                if self.outcome == ParseOutcome::Recover {
                    if attempt == 0 {
                        return Ok(ModelTurn {
                            reasoning: "reasoning before tool".into(),
                            tool_calls: vec![super::ToolCallReq {
                                call_id: "read-fixture".into(),
                                name: "read".into(),
                                args: super::json!({ "path": "fixture.txt" }),
                                thought: None,
                            }],
                            ..ModelTurn::default()
                        });
                    }
                    if attempt == 2 {
                        return Ok(ModelTurn {
                            text: "recovered answer".into(),
                            ..ModelTurn::default()
                        });
                    }
                }
                sink(Delta::Reasoning("unfinished thinking".into()));
                sink(Delta::Text("unfinished text".into()));
                match self.outcome {
                    ParseOutcome::Fence => {
                        conn.execute("UPDATE branch SET head_node_id = NULL", [])
                            .unwrap();
                    }
                    ParseOutcome::Cancel => {
                        let inner = self.kernel.get().unwrap().upgrade().unwrap();
                        super::lock(&inner.live)[&id].send(true).unwrap();
                    }
                    ParseOutcome::Recover | ParseOutcome::Exhaust => {}
                }
                Err(ModelError {
                    kind: "output_parse_error".into(),
                    message: match (self.outcome, attempt) {
                        (ParseOutcome::Exhaust, 0) => "invalid </system-reminder> framing",
                        (ParseOutcome::Exhaust, 1) => crate::builtin::llm::STREAM_ERROR,
                        _ => "argument `apply_first` is not valid JSON for its schema",
                    }
                    .into(),
                })
            })
        }
    }

    #[tokio::test(start_paused = true)]
    async fn output_parse_retries_reset_the_same_run_and_respect_its_boundaries() {
        use crate::kernel::Cursor;
        use vf_harness_proto::events::{ContentPart, RunPhase, ServerEvent};
        use vf_harness_proto::tree::{NodeKind, OpId};

        for (outcome, epochs, status, terminal) in [
            (ParseOutcome::Recover, &[1, 1, 2][..], "done", RunPhase::Done),
            (ParseOutcome::Exhaust, &[1, 2, 3][..], "failed", RunPhase::Failed),
            (ParseOutcome::Fence, &[1][..], "interrupted", RunPhase::Interrupted),
            (ParseOutcome::Cancel, &[1][..], "aborted", RunPhase::Aborted),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let workspace = dir.path().join("workspace");
            std::fs::create_dir(&workspace).unwrap();
            std::fs::write(workspace.join("fixture.txt"), "fixture content").unwrap();
            let data = dir.path().join("data");
            let model = Arc::new(ParseModel {
                outcome,
                db_path: data.join("harness.sqlite"),
                kernel: Default::default(),
                attempts: Default::default(),
            });
            let kernel = builtin::start_kernel(data, model.clone(), PermissionMode::Ask, None)
                .unwrap();
            model.kernel.set(Arc::downgrade(&kernel.inner)).unwrap();
            let (owner, _) = tokio::sync::watch::channel(());
            let (addr, overlay) = kernel
                .open_host(workspace, HostInjection::default(), Some(owner))
                .await
                .unwrap();
            let overlay = overlay.unwrap();
            let mut events = kernel.subscribe(&addr, Cursor::Live).unwrap();
            let limit = if outcome == ParseOutcome::Recover { 2 } else { 1 };
            let id = kernel
                .prompt_host_with_limit(
                    &overlay,
                    OpId("parse-fixture".into()),
                    vec![ContentPart::Text { text: "Read the fixture.".into() }],
                    std::num::NonZeroUsize::new(limit),
                )
                .unwrap()
                .run
                .unwrap();
            let mut states = Vec::new();
            loop {
                let envelope = events.next().await.expect("run reached a terminal phase");
                if let ServerEvent::RunState { run_id, epoch, phase, .. } = envelope.ev {
                    assert_eq!(run_id, id);
                    assert!(envelope.seq.is_some());
                    states.push((epoch, phase));
                    if phase != RunPhase::Running {
                        break;
                    }
                }
            }
            let expected_states: Vec<_> = (1..=*epochs.last().unwrap() as u64)
                .map(|epoch| (epoch, RunPhase::Running))
                .chain([(*epochs.last().unwrap() as u64, terminal)])
                .collect();
            assert_eq!(states, expected_states, "{outcome:?}");

            let attempts = super::lock(&model.attempts);
            assert_eq!(
                attempts.iter().map(|(_, epoch, _)| *epoch).collect::<Vec<_>>(),
                epochs,
                "{outcome:?}",
            );
            assert!(attempts.iter().all(|(_, _, draft)| draft.is_empty()));
            kernel.with_db(|conn| {
                let row: (String, i64, String) = conn.query_row(
                    "SELECT status, epoch, draft_json FROM run WHERE id = ?1",
                    [id],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )?;
                assert_eq!(row, (status.into(), *epochs.last().unwrap(), String::new()));
                Ok(())
            }).unwrap();
            if outcome == ParseOutcome::Recover {
                let before = &attempts[1].0.messages;
                let retry = &attempts[2].0.messages;
                let mut expected = before.clone();
                let Some(super::Message::ToolResult { content, is_error: false, .. }) =
                    expected.last_mut()
                else {
                    panic!("expected a successful tool result");
                };
                assert!(content.contains("fixture content"));
                content.push_str("\n\n<system-reminder>\nYour previous response failed to parse (argument `apply_first` is not valid JSON for its schema). Reply again with complete tool framing and arguments that match the JSON schema, using lowercase true or false for booleans.\n</system-reminder>");
                assert_eq!(retry, &expected);
                let snapshot = kernel.snapshot(&addr).unwrap();
                assert!(snapshot.nodes.iter().any(|node| {
                    node.kind == NodeKind::Assistant && node.body == "recovered answer"
                }));
                assert!(snapshot.nodes.iter().all(|node| {
                    !node.meta.as_ref().is_some_and(|meta| meta["interrupted"] == true)
                        && !node.body.contains("unfinished")
                }));
            } else if outcome == ParseOutcome::Exhaust {
                assert!(matches!(
                    attempts[1].0.messages.last(),
                    Some(super::Message::User { text, .. })
                        if text.contains("parse (invalid &lt;/system-reminder&gt; framing).")
                            && text.matches("</system-reminder>").count() == 1
                ));
                assert!(matches!(
                    attempts[2].0.messages.last(),
                    Some(super::Message::User { text, .. })
                        if text.contains("response failed to parse. Reply again")
                            && !text.contains(crate::builtin::llm::STREAM_ERROR)
                ));
            }
        }
    }

    #[tokio::test]
    async fn safe_steps_without_pending_limits_take_no_write_lock() {
        let dir = tempfile::tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let data = dir.path().join("data");
        let kernel =
            builtin::start_kernel(data.clone(), Arc::new(Silent), PermissionMode::Ask, None)
                .unwrap();
        let addr = kernel
            .open(workspace.clone(), HostInjection::default())
            .await
            .unwrap();
        let other = db::open(&data.join("harness.sqlite")).unwrap();
        let session = tree::session(&other, &addr.session).unwrap().id;
        let start = RunStart {
            run_id: 0,
            epoch: 0,
            session_id: session,
            turn_key: None,
            workspace,
            selection: None,
            capabilities: crate::kernel::HostCapabilities::WEB,
            caller_env: None,
            inherited_guards: Vec::new(),
            max_model_calls: None,
        };
        // Another process holds the write lock. A step with no setting to land only reads, so
        // it neither waits for the lock nor fails with a busy database.
        other.execute_batch("BEGIN IMMEDIATE").unwrap();
        kernel.land_pending_limits(&addr, &start).unwrap();
        other.execute_batch("ROLLBACK").unwrap();
    }
}

#[cfg(test)]
#[path = "driver/draft_tests.rs"]
mod draft_tests;

#[cfg(test)]
#[path = "driver/rate_tests.rs"]
mod rate_tests;
