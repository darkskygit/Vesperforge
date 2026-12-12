//! The core loop driver. One task per run: consume steer, call the model, gate and run tools.

pub mod loop_driver;
pub(super) mod subtask;
use super::hooks::{Effects, Hooks};
use crate::ext::hooks::HookPoint;
use crate::ext::loop_driver::{Directive, DriverInput, DriverPhase, LoopDriver};
use loop_driver::{CheckedDirective, Driver, RunBudget};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rusqlite::{OptionalExtension, Transaction, params};
use serde_json::{Value, json};
use tokio::sync::{oneshot, watch};
use tokio::task::JoinSet;
use vf_harness_proto::events::{
    ApprovalDecision, ApprovalId, ContentPart, Envelope, RunPhase, ServerEvent,
};
use vf_harness_proto::tree::{ExecClass, ExecStatus, NodeKind, SessionAddr};

use super::model::{
    Delta, ModelRequest, ModelSelection, ModelTurn, ProjectionInput, ToolCallReq, Usage,
    live_images, project,
};
use super::sandbox_action::{self, Grant, Offer};
use super::tree::{self, NewNode};
use super::{KernelError, SessionKernel, blob, branch_moved, db, fingerprint, lock, run_state};
use crate::ext::{
    GuardInput, Origin, Principal, RegistrySnapshot, ToolCtx, ToolDecision, ToolOutput,
};

/// How often a streaming draft is written to `run.draft_json` for crash recovery.
const DRAFT_INTERVAL: Duration = Duration::from_millis(500);

#[derive(Clone)]
pub(crate) struct RunStart {
    pub run_id: i64,
    pub epoch: i64,
    pub session_id: i64,
    pub workspace: PathBuf,
    pub selection: Option<ModelSelection>,
    pub interactive: bool,
    pub inherited_guards: Vec<crate::ext::Contribution>,
}

const ROLLBACK_BUSY: &str = "a file rollback is active for this target";

enum Denial<'a> {
    Guard(ExecClass, &'a str),
    Rejected,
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
    Done,
    Fenced,
    Cancelled,
}

#[derive(Default)]
struct Draft {
    text: String,
    reasoning: String,
    written: Option<Instant>,
}

pub(crate) async fn drive(
    kernel: SessionKernel,
    addr: SessionAddr,
    start: RunStart,
    mut cancel: watch::Receiver<bool>,
) {
    let outcome = async {
        let mut driver = pin_driver(&kernel, &addr, &start, None).await?;
        step_loop(
            &kernel,
            &addr,
            &start,
            &mut cancel,
            Principal::root(start.run_id),
            &mut driver,
        )
        .await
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
    let (status, reason, error) = match outcome {
        Ok(End::Done) => (None, None, None),
        Ok(End::Fenced) => (Some("interrupted"), Some("forked"), None),
        Ok(End::Cancelled) => (Some("aborted"), Some("cancelled"), None),
        Err(err) => (Some("failed"), Some("failed"), Some(err)),
    };
    if let Some(status) = status {
        let closed = kernel.write(|tx| {
            let mut envs = Vec::new();
            if let Some(err) = &error {
                envs.push(tree::log(
                    tx,
                    start.session_id,
                    None,
                    addr,
                    Some(start.run_id),
                    ServerEvent::Error {
                        code: err.code().to_owned(),
                        message: err.to_string(),
                        pointer: None,
                    },
                )?);
            }
            envs.extend(kernel.close_run(tx, addr, start.run_id, start.epoch, status, reason)?);
            Ok(envs)
        });
        match closed {
            Ok(envs) => kernel.emit(envs),
            Err(err) => eprintln!("vf-harness: could not close run {}: {err}", start.run_id),
        }
    }
    lock(&kernel.inner.live).remove(&start.run_id);
    if let Ok(snap) = kernel.pin_workspace(addr)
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

impl SessionKernel {
    pub(super) fn start_tool_retry(&self, addr: SessionAddr, retry: super::tool_action::ToolRetry) {
        let super::tool_action::ToolRetry {
            start,
            call_node,
            call,
        } = retry;
        let (tx, rx) = watch::channel(false);
        lock(&self.inner.live).insert(start.run_id, tx);
        let kernel = self.clone();
        tokio::spawn(async move {
            let outcome = async {
                kernel.refresh_plugins(&addr, &start.workspace).await?;
                let snapshot = kernel.pin_workspace(&addr)?;
                let fenced = run_tool(
                    kernel.clone(),
                    addr.clone(),
                    start.clone(),
                    Principal::root(start.run_id),
                    snapshot,
                    call_node,
                    call,
                    rx.clone(),
                )
                .await?;
                if *rx.borrow() {
                    Ok(End::Cancelled)
                } else if fenced || !kernel.finish_if_idle(&addr, &start, None)? {
                    Ok(End::Fenced)
                } else {
                    Ok(End::Done)
                }
            }
            .await;
            finish_drive(&kernel, &addr, &start, outcome).await;
        });
    }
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

struct PinnedDriver {
    kernel: SessionKernel,
    addr: SessionAddr,
    id: String,
    origin: Origin,
    grant: u64,
    provider: Arc<dyn LoopDriver>,
}

impl LoopDriver for PinnedDriver {
    fn available(&self) -> bool {
        self.provider.available()
            && self.kernel.pin_workspace(&self.addr).is_ok_and(|snap| {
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
    let snap = kernel.pin_workspace(addr)?;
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
                id: id.to_owned(),
                origin,
                grant,
                provider,
            }) as Arc<dyn LoopDriver>)
        });
    Ok(match budget {
        Some(budget) => Driver::with_budget(snap.core_driver(), alternate, budget),
        None => Driver::new(snap.core_driver(), alternate),
    })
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

async fn prepare_step(
    kernel: &SessionKernel,
    addr: &SessionAddr,
    start: &RunStart,
    snap: &mut RegistrySnapshot,
    first: bool,
    initial: bool,
) -> Result<bool, KernelError> {
    if !first {
        kernel.refresh_plugins(addr, &start.workspace).await?;
        *snap = kernel
            .pin_workspace(addr)?
            .with_session_guards(&start.inherited_guards);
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
    let steered = kernel.consume_steer(addr, start)?;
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
    start: &RunStart,
    cancel: &mut watch::Receiver<bool>,
    principal: Principal,
    driver: &mut Driver,
) -> Result<End, KernelError> {
    let mut phase = DriverPhase::Ready;
    let mut flow: Option<super::hooks::Flow> = None;
    let mut calls: Vec<(i64, ToolCallReq)> = Vec::new();
    let mut step = 0_u64;
    let mut first = true;
    let mut snap = kernel
        .pin_workspace(addr)?
        .with_session_guards(&start.inherited_guards);
    loop {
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
                steered = prepare_step(kernel, addr, start, &mut snap, first, first && principal.is_root()) => {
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
                result = prepare_step(kernel, addr, start, &mut snap, false, false) => result?,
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
        if !start.interactive && matches!(next, CheckedDirective::Park) {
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
        driver.charge(&next, pending)?;
        phase = DriverPhase::Ready;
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
                let (req, step_base_seq) = kernel.build_request(addr, start, &snap)?;
                let draft = Mutex::new(Draft::default());
                let sink =
                    |delta: Delta| kernel.on_delta(addr, start, &draft, step_base_seq, delta);
                let turn = tokio::select! {
                    biased;
                    () = cancelled(cancel) => return Ok(End::Cancelled),
                    turn = kernel.inner.model.complete(req, &sink) => turn,
                }
                .map_err(|err| KernelError::Model {
                    kind: err.kind,
                    message: err.message,
                })?;
                let (committed, fenced) = kernel.commit_turn(addr, start, &snap, &turn)?;
                if fenced {
                    return Ok(End::Fenced);
                }
                calls = committed;
                if calls.is_empty() {
                    phase = DriverPhase::ModelComplete;
                    let input = json!({"text":turn.text});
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
                let mut tasks = JoinSet::new();
                let mut batch = Vec::with_capacity(pending);
                for (call_node, call) in calls.drain(..) {
                    batch.push((call_node, call.call_id.clone(), call.name.clone()));
                    tasks.spawn(run_tool(
                        kernel.clone(),
                        addr.clone(),
                        start.clone(),
                        principal.clone(),
                        snap.clone(),
                        call_node,
                        call,
                        cancel.clone(),
                    ));
                }
                // Each worker observes cancellation. Drain it so an already completed
                // call can commit its receipt even if a decorator was still waiting.
                let mut fenced = false;
                while let Some(result) = tasks.join_next().await {
                    fenced |= result.map_err(|err| {
                        KernelError::Invalid(format!("tool task failed: {err}"))
                    })??;
                }
                if *cancel.borrow() {
                    return Ok(End::Cancelled);
                }
                if fenced || !kernel.owns_run(addr, start)? {
                    return Ok(End::Fenced);
                }
                if snap.hooks(HookPoint::AfterTools).next().is_some() {
                    let results = kernel.batch_results(addr, start, batch)?;
                    tokio::select! {
                        biased;
                        () = cancelled(cancel) => return Ok(End::Cancelled),
                        outcome = hooks.boundary(HookPoint::AfterTools, results, None) => flow = outcome?,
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
                if kernel.finish_if_idle(addr, start, question)? {
                    return Ok(End::Done);
                }
            }
        }
    }
}

impl SessionKernel {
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
                phase:vf_harness_proto::events::RunPhase::Parked, resume_turn_key:Some(key.clone()),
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
            let queued: bool =
                self.with_db(|conn| {
                    Ok(conn.query_row(
                "SELECT EXISTS(SELECT 1 FROM steer_queue WHERE run_id=?1 AND status='queued')",
                [start.run_id], |r|r.get(0))?)
                })?;
            if queued {
                self.unpark(addr, start)?;
                return Ok(None);
            }
            // A different process may enqueue input or move the branch.
            tokio::select! {
                _ = tokio::time::sleep(super::LOG_POLL) => (),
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
    mut cancel: watch::Receiver<bool>,
) -> Result<bool, KernelError> {
    let hooks = Hooks {
        kernel: &kernel,
        addr: &addr,
        start: &start,
        snap: &snap,
    };
    if !kernel.owns_run(&addr, &start)? {
        return Ok(true);
    }
    let Some((tool_id, origin, tool)) = snap.tool_with_origin(&call.name) else {
        return kernel.commit_result(
            &addr,
            &start,
            call_node,
            &call,
            ToolOutput::error(format!("unknown tool {}", call.name)),
            None,
        );
    };
    let class = tool.spec().class;
    let ctx = ToolCtx {
        workspace: start.workspace.clone(),
    };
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
            );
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
    let args = match prepared.and_then(|()| {
        if !effects.current(&hooks) {
            return Err(KernelError::Invalid("tool rewrite provider changed".into()));
        }
        tool.freeze_args(request["args"].take())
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
            );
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
        );
    }
    let verdict = snap.decide(&GuardInput {
        principal: &principal,
        tool: &call.name,
        class,
        args: &args,
    });
    if *cancel.borrow() || !kernel.owns_run(&addr, &start)? {
        return Ok(true);
    }
    match verdict.decision {
        ToolDecision::Deny => {
            let out = ToolOutput::error(format!("Denied by policy ({})", verdict.reason));
            return kernel.commit_result(
                &addr,
                &start,
                call_node,
                &call,
                out,
                Some(Denial::Guard(class, &fp)),
            );
        }
        ToolDecision::AskHuman => {
            let (tx, rx) = oneshot::channel();
            let _slot = ApprovalSlot::register(&kernel, call_node, tx);
            if !kernel.request_approval(
                &addr, &start, call_node, &call, class, &args, &fp, &principal,
            )? {
                return Ok(true);
            }
            let decision = tokio::select! {
                biased;
                () = cancelled(&mut cancel) => return Ok(false),
                lost = kernel.lost_head(&addr, &start) => { lost?; return Ok(true); },
                decision = rx => decision.unwrap_or(ApprovalDecision::Deny),
            };
            kernel.unpark(&addr, &start)?;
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
                );
            }
        }
        ToolDecision::Allow => {}
    }
    let target = (class == ExecClass::FsWrite)
        .then(|| tool.file_write_target(&args, &ctx))
        .flatten();
    let write_gate = match &target {
        Some(target) => Some(tokio::select! {
            biased;
            () = cancelled(&mut cancel) => return Ok(false),
            guard = kernel.lock_tool_write(target) => guard?,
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
    if !current()? || !effects.current(&hooks) {
        return kernel.commit_result(
            &addr,
            &start,
            call_node,
            &call,
            ToolOutput::error("Tool policy changed"),
            Some(Denial::Rejected),
        );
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
            );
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
            );
        }
        Err(err) => return Err(err),
    };
    let (out, patch) = tokio::select! {
        biased;
        result = tool.call_with_state(args.clone(), &ctx, state.as_ref()) => result,
        () = cancelled(&mut cancel) => return Ok(false),
    };
    let mut effects = Effects::default();
    if !out.is_error
        && let (Some(id), Some(seen)) = (tool.state_owner(), state)
    {
        effects.patch(id, tool_grant, seen, patch);
    }
    if let Some(capture) = capture {
        kernel.finish_capture(call_node, capture, out.file_path.as_deref(), !out.is_error)?;
    }
    drop(write_gate);
    if kernel.owns_run(&addr, &start)? && current()? {
        hooks
            .decorate(&call, &out, &mut effects, &mut cancel)
            .await?;
    }
    if !current()? {
        effects = Effects::default();
    }
    let sandbox = out.sandbox.as_deref();
    let exception = sandbox
        .filter(|_| kernel.sandbox_grants)
        .and_then(|outcome| {
            sandbox_action::file_exception(outcome, &start.workspace, &call.name, &args)
        });
    let Some(exception) = exception.filter(|_| !*cancel.borrow()) else {
        return kernel
            .commit_sandbox_result(&addr, &start, call_node, &call, &out, None, false, effects);
    };
    if !kernel.owns_run(&addr, &start)? || !current()? {
        return kernel.commit_sandbox_result(
            &addr,
            &start,
            call_node,
            &call,
            &out,
            None,
            false,
            Effects::default(),
        );
    }
    let grant = exception.grant(
        &principal.label(),
        call_node,
        &args,
        &start,
        &policy_revision,
    );
    let (answer, response) = oneshot::channel();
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
        Some(&grant),
        false,
        effects,
    )? {
        return Ok(true);
    }
    let allow = tokio::select! {
        biased;
        () = cancelled(&mut cancel) => return Ok(false),
        lost = kernel.lost_head(&addr, &start) => { lost?; return Ok(true); },
        response = response => response.unwrap_or(false),
    };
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

    let current = kernel
        .pin_workspace(&addr)?
        .with_session_guards(&start.inherited_guards);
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
        principal: &principal,
        tool: &call.name,
        class,
        args: &args,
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
                true,
                Effects::default(),
            );
        }
        Ok(Launch::Started(_)) => {}
    }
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
    if let Some(capture) = capture {
        kernel.finish_capture(call_node, capture, out.file_path.as_deref(), !out.is_error)?;
    }
    drop(write_gate);
    let mut effects = Effects::default();
    if kernel.owns_run(&addr, &start)?
        && kernel.pin_workspace(&addr)?.policy_revision() == policy_revision
    {
        hooks
            .decorate(&call, &out, &mut effects, &mut cancel)
            .await?;
    }
    kernel.commit_sandbox_result(&addr, &start, call_node, &call, &out, None, true, effects)
}

impl<'a> Hooks<'a> {
    async fn decorate(
        &self,
        call: &ToolCallReq,
        out: &ToolOutput,
        effects: &mut Effects<'a>,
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

impl SessionKernel {
    fn on_delta(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        draft: &Mutex<Draft>,
        step_base_seq: u64,
        delta: Delta,
    ) {
        let ev = {
            let mut d = lock(draft);
            let ev = match delta {
                Delta::Text(text) => {
                    d.text.push_str(&text);
                    ServerEvent::TokenDelta {
                        session_uid: addr.session.clone(),
                        branch_id: addr.branch.clone(),
                        run_id: start.run_id,
                        epoch: start.epoch.max(0) as u64,
                        delta: text,
                    }
                }
                Delta::Reasoning(text) => {
                    d.reasoning.push_str(&text);
                    ServerEvent::ReasoningDelta {
                        session_uid: addr.session.clone(),
                        branch_id: addr.branch.clone(),
                        run_id: start.run_id,
                        epoch: start.epoch.max(0) as u64,
                        delta: text,
                    }
                }
            };
            if d.written.is_none_or(|at| at.elapsed() >= DRAFT_INTERVAL) {
                d.written = Some(Instant::now());
                let body = json!({ "text": d.text, "reasoning": d.reasoning }).to_string();
                let written = self.write(|tx| {
                    tx.execute(
                        "UPDATE run SET draft_json = ?1, updated_ms = ?2 WHERE id = ?3",
                        params![body, db::now_ms(), start.run_id],
                    )?;
                    Ok(())
                });
                if let Err(err) = written {
                    eprintln!(
                        "vf-harness: draft write failed for run {}: {err}",
                        start.run_id
                    );
                }
            }
            ev
        };
        let _ = self.inner.bus.send(super::BusEvent {
            envelope: Envelope {
                addr: addr.clone(),
                run: Some(start.run_id),
                seq: None,
                ev,
            },
            step_base_seq: Some(step_base_seq),
        });
    }

    fn build_request(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        snap: &RegistrySnapshot,
    ) -> Result<(ModelRequest, u64), KernelError> {
        // Even section visibility can consult a tool's spec during conflict resolution.
        let family = self.inner.model.family().to_owned();
        let identity = self.inner.model.identity(start.selection.as_ref());
        let sections = snap.sections();
        let tools = snap.tools();
        self.with_db(|conn| {
            let step_base_seq = tree::last_seq(conn, start.session_id, &addr.branch)?;
            let tail: Option<i64> = conn.query_row("SELECT tail_node_id FROM run WHERE id = ?1", [start.run_id], |row| row.get(0))?;
            let mut path = tree::model_path(conn, addr, tail)?;
            super::rollback::project_records(conn, &mut path)?;
            let mut opaque = HashMap::new();
            let mut replayable = HashSet::new();
            if let Some(target) = identity.filter(|target| {
                !target.provider.is_empty() && !target.protocol.is_empty() && !target.model.is_empty()
            }) {
                let mut generation_counts = HashMap::<i64, i64>::new();
                for generation in path.iter().filter_map(|node| node.gen_id) {
                    *generation_counts.entry(generation).or_default() += 1;
                }
                let mut generation = conn.prepare_cached(
                    "SELECT (SELECT COUNT(*) FROM node WHERE gen_id = g.id)
                     FROM generation g WHERE g.id = ?1 AND g.session_id = ?2
                     AND g.provider = ?3 AND g.protocol = ?4 AND g.model = ?5",
                )?;
                for (id, count) in generation_counts {
                    let stored = generation.query_row(
                        params![id, start.session_id, target.provider, target.protocol, target.model],
                        |row| row.get::<_, i64>(0),
                    ).optional()?;
                    if stored == Some(count) {
                        replayable.insert(id);
                    }
                }
                let mut signature = conn.prepare_cached(
                    "SELECT opaque_blob FROM provider_opaque WHERE node_id = ?1 AND provider_family = ?2",
                )?;
                for node in path.iter().filter(|node| {
                    node.kind == NodeKind::Reasoning
                        && node.gen_id.is_some_and(|id| replayable.contains(&id))
                }) {
                    if let Some(bytes) = signature
                        .query_row(params![node.id, family], |row| row.get(0))
                        .optional()?
                    {
                        opaque.insert(node.id, bytes);
                    }
                }
            }
            let mut images: HashMap<String, Arc<[u8]>> = HashMap::new();
            for image in live_images(&path) {
                if !images.contains_key(&image.content_hash) {
                    let (bytes, _) = blob::get(conn, &image.content_hash)?
                        .ok_or_else(|| KernelError::Blob(format!("blob {} is missing", image.content_hash)))?;
                    images.insert(image.content_hash.clone(), Arc::from(bytes));
                }
            }
            let messages = project(&ProjectionInput { path: &path, opaque: &opaque, replayable: &replayable, sections: &sections, images: &images });
            Ok((ModelRequest { selection: start.selection.clone(), messages, tools, cache_key: Some(addr.session.clone()) }, step_base_seq))
        })
    }

    /// Moves queued steer entries into the run as `User(steered = true)` nodes. Runs only at a
    /// step boundary: after a tool batch committed and before the next model call.
    fn consume_steer(&self, addr: &SessionAddr, start: &RunStart) -> Result<Vec<i64>, KernelError> {
        let (ids, envs) = self.write(|tx| {
            if !owns_head(tx, self.owner(), addr, start)? { return Ok((Vec::new(), Vec::new())); }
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
                let content: Vec<ContentPart> = serde_json::from_str(payload).map_err(|e| KernelError::Invalid(e.to_string()))?;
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
            let (ids, _) = append_chain(tx, addr, start, nodes, &attachments, &mut envs)?;
            for ((seq, _, _), id) in queued.iter().zip(&ids) {
                tx.execute(
                    "UPDATE steer_queue SET status = 'applied', applied_node_id = ?1 WHERE seq = ?2",
                    params![id, seq],
                )?;
            }
            Ok((ids, envs))
        })?;
        self.emit(envs);
        Ok(ids)
    }

    /// Ends the run as `done` unless steer arrived since the last boundary. Steer and finish
    /// serialize on the write lock, so an entry is either consumed or refused, never lost.
    fn finish_if_idle(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        question: Option<String>,
    ) -> Result<bool, KernelError> {
        let (done, envs) = self.write(|tx| {
            if !owns_head(tx, self.owner(), addr, start)? {
                return Ok((false, Vec::new()));
            }
            let queued: i64 = tx.query_row(
                "SELECT COUNT(*) FROM steer_queue WHERE run_id = ?1 AND status = 'queued'",
                [start.run_id],
                |row| row.get(0),
            )?;
            if queued > 0 {
                return Ok((false, Vec::new()));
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
            envs.extend(self.close_run(tx, addr, start.run_id, start.epoch, "done", None)?);
            Ok((true, envs))
        })?;
        self.emit(envs);
        Ok(done)
    }

    fn commit_turn(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        snap: &RegistrySnapshot,
        turn: &ModelTurn,
    ) -> Result<(Vec<(i64, ToolCallReq)>, bool), KernelError> {
        let family = self.inner.model.family().to_owned();
        let (calls, fenced, envs) = self.write(|tx| {
            tx.execute(
                "INSERT INTO generation (session_id, registry_rev, provider, protocol, model, response_id,
                     tokens_in, tokens_out, cache_read, cache_write)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    start.session_id,
                    i64::try_from(snap.rev).unwrap_or(i64::MAX),
                    turn.provider,
                    turn.protocol,
                    turn.model,
                    turn.response_id,
                    turn.usage.input.and_then(|v| i64::try_from(v).ok()),
                    turn.usage.output.and_then(|v| i64::try_from(v).ok()),
                    turn.usage.cache_read.and_then(|v| i64::try_from(v).ok()),
                    turn.usage.cache_write.and_then(|v| i64::try_from(v).ok()),
                ],
            )?;
            let gen_id = Some(tx.last_insert_rowid());
            let mut nodes = Vec::new();
            let has_reasoning = !turn.reasoning.is_empty() || turn.opaque.is_some();
            if has_reasoning {
                nodes.push((NodeKind::Reasoning, gen_id, None, None, turn.reasoning.clone(), None));
            }
            if !turn.text.is_empty() || (turn.tool_calls.is_empty() && !has_reasoning) {
                nodes.push((NodeKind::Assistant, gen_id, None, None, turn.text.clone(), None));
            }
            for call in &turn.tool_calls {
                nodes.push((
                    NodeKind::ToolCall,
                    gen_id,
                    None,
                    Some(call.call_id.clone()),
                    call.args.to_string(),
                    Some(json!({ "tool": call.name, "args": call.args, "thought": call.thought })),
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
            let Usage { input, output, cache_read, cache_write, .. } = turn.usage;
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
                    },
                )?);
            }
            let call_ids = &ids[ids.len() - turn.tool_calls.len().min(ids.len())..];
            let calls: Vec<(i64, ToolCallReq)> = call_ids.iter().copied().zip(turn.tool_calls.iter().cloned()).collect();
            Ok((calls, fenced, envs))
        })?;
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
        effects: Effects<'_>,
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
        class: ExecClass,
        args: &Value,
        fp: &str,
        principal: &Principal,
    ) -> Result<bool, KernelError> {
        let envs = self.write(|tx| {
            if !owns_head(tx,self.owner(),addr,start)? {
                return Ok(None);
            }
            tx.execute(
                "INSERT INTO exec (call_node_id, run_id, class, state, final_args_json, approval_fp, lock_protocol)
                 VALUES (?1, ?2, ?3, 'awaiting', ?4, ?5, ?6)",
                params![call_node, start.run_id, class.as_str(), args.to_string(), fp, db::WRITE_LOCK_PROTOCOL],
            )?;
            let mut envs = subtask::approval(tx,start,addr,
                ServerEvent::ApprovalRequested {
                    session_uid: addr.session.clone(),
                    branch_id: addr.branch.clone(),
                    run_id: start.run_id,
                    approval: ApprovalId { call_node_id: call_node, fingerprint: fp.to_owned() },
                    tool: call.name.clone(),
                    args: args.clone(),
                    principal: principal.label(),
                },
            )?;
            let parked = tx.execute("UPDATE run SET status = 'parked' WHERE id = ?1 AND status = 'running'", [start.run_id])?;
            if parked == 1 {
                envs.push(tree::log(tx, start.session_id, None, addr, Some(start.run_id), run_state(addr, start.run_id, start.epoch, "parked"))?);
            }
            Ok(Some(envs))
        })?;
        let asked = envs.is_some();
        self.emit(envs.unwrap_or_default());
        Ok(asked)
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
                    run_state(addr, start.run_id, start.epoch, "running"),
                )?]);
            }
            Ok(Vec::new())
        })?;
        drop(offers);
        self.emit(envs);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_sandbox_result(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        call_node: i64,
        call: &ToolCallReq,
        out: &ToolOutput,
        grant: Option<&Grant>,
        allowed: bool,
        effects: Effects<'_>,
    ) -> Result<bool, KernelError> {
        let details = sandbox_action::result_details(out, grant, &call.name, &call.args, allowed);
        self.commit_tool_output(
            addr,
            start,
            call_node,
            call,
            out,
            None,
            details,
            grant.is_some(),
            effects,
        )
    }

    /// Commits a tool result after the run tail. A result whose run was fenced still lands in the
    /// tree as a receipt but never moves the branch head.
    fn commit_result(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        call_node: i64,
        call: &ToolCallReq,
        out: ToolOutput,
        denial: Option<Denial<'_>>,
    ) -> Result<bool, KernelError> {
        let details = sandbox_action::result_details(&out, None, &call.name, &call.args, false);
        self.commit_tool_output(
            addr,
            start,
            call_node,
            call,
            &out,
            denial,
            details,
            false,
            Effects::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_tool_output(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        call_node: i64,
        call: &ToolCallReq,
        out: &ToolOutput,
        denial: Option<Denial<'_>>,
        mut details: Value,
        awaiting_grant: bool,
        effects: Effects<'_>,
    ) -> Result<bool, KernelError> {
        let state = if denial.is_some() {
            ExecStatus::Denied
        } else if out.is_error {
            ExecStatus::Failed
        } else {
            ExecStatus::Done
        };
        let (fenced, envs) = self.write(|tx| {
            let mut envs = Vec::new();
            let active = owns_head(tx,self.owner(),addr,start)?;
            if !active && denial.is_some() {
                return Ok((true,envs));
            }
            if active {
                let effects=effects.apply(self,tx,addr,start,HookPoint::PostTool,&mut envs)?;
                if !effects.details.is_empty() {
                    details["plugins"] = Value::Object(effects.details);
                }
            }
            let mut meta = json!({ "tool": call.name, "is_error": out.is_error, "status": state.as_str(), "final_args":call.args });
            if details.as_object().is_some_and(|fields| !fields.is_empty()) {
                meta["ui_details"] = details;
            }
            let node = (
                NodeKind::ToolResult,
                None,
                Some(call_node),
                Some(call.call_id.clone()),
                out.content.clone(),
                Some(meta),
            );
            let (ids, fenced) = append_chain(tx, addr, start, vec![node], &[], &mut envs)?;
            if ids.is_empty() {
                // Another owner already closed this run. No receipt means no completion event.
                return Ok((true, envs));
            }
            if let Some(Denial::Guard(class,fp))=denial {
                tx.execute(
                    "INSERT INTO exec (call_node_id, run_id, class, state, final_args_json, approval_fp, lock_protocol)
                     VALUES (?1, ?2, ?3, 'denied', ?4, ?5, ?6)",
                    params![call_node,start.run_id,class.as_str(),call.args.to_string(),fp,db::WRITE_LOCK_PROTOCOL],
                )?;
            } else {
                tx.execute(
                    "UPDATE exec SET state = ?1, file_path = COALESCE(?2, file_path)
                     WHERE call_node_id = ?3 AND run_id = ?4",
                    params![state.as_str(),out.file_path,call_node,start.run_id],
                )?;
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
                        run_state(addr, start.run_id, start.epoch, "parked"),
                    )?);
                }
            }
            Ok((fenced, envs))
        })?;
        self.emit(envs);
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
