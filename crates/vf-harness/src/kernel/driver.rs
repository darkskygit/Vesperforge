//! The core loop driver. One task per run: consume steer, call the model, gate and run tools.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rusqlite::{OptionalExtension, Transaction, params};
use serde_json::{Value, json};
use tokio::sync::{oneshot, watch};
use tokio::task::JoinSet;
use vf_harness_proto::events::{ApprovalDecision, ApprovalId, ContentPart, Envelope, ServerEvent};
use vf_harness_proto::tree::{ExecClass, ExecStatus, NodeKind, SessionAddr};

use super::model::{
    Delta, ModelRequest, ModelTurn, ProjectionInput, ToolCallReq, Usage, live_images, project,
};
use super::sandbox_action::{self, Grant, Offer};
use super::tree::{self, NewNode};
use super::{
    KernelError, LIVE, SessionKernel, blob, branch_moved, db, fingerprint, lock, run_state,
};
use crate::ext::{GuardInput, Principal, RegistrySnapshot, ToolCtx, ToolDecision, ToolOutput};

/// How often a streaming draft is written to `run.draft_json` for crash recovery.
const DRAFT_INTERVAL: Duration = Duration::from_millis(500);

#[derive(Clone)]
pub(crate) struct RunStart {
    pub run_id: i64,
    pub epoch: i64,
    pub session_id: i64,
    pub workspace: PathBuf,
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
    let outcome = step_loop(&kernel, &addr, &start, &mut cancel).await;
    finish_drive(&kernel, &addr, &start, outcome);
}

fn finish_drive(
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
                } else if fenced || !kernel.finish_if_idle(&addr, &start)? {
                    Ok(End::Fenced)
                } else {
                    Ok(End::Done)
                }
            }
            .await;
            finish_drive(&kernel, &addr, &start, outcome);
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

async fn step_loop(
    kernel: &SessionKernel,
    addr: &SessionAddr,
    start: &RunStart,
    cancel: &mut watch::Receiver<bool>,
) -> Result<End, KernelError> {
    let principal = Principal::root(start.run_id);
    loop {
        if *cancel.borrow() {
            return Ok(End::Cancelled);
        }
        if kernel.consume_steer(addr, start)? {
            return Ok(End::Fenced);
        }
        kernel.refresh_plugins(addr, &start.workspace).await?;
        let snap = kernel.pin_workspace(addr)?;
        let (req, step_base_seq) = kernel.build_request(addr, start, &snap)?;
        let draft = Mutex::new(Draft::default());
        let sink = |delta: Delta| kernel.on_delta(addr, start, &draft, step_base_seq, delta);
        let turn = tokio::select! {
            turn = kernel.inner.model.complete(req, &sink) => turn,
            () = cancelled(cancel) => return Ok(End::Cancelled),
        };
        let turn = turn.map_err(|err| KernelError::Model {
            kind: err.kind,
            message: err.message,
        })?;
        let (calls, fenced) = kernel.commit_turn(addr, start, &snap, &turn)?;
        if fenced {
            return Ok(End::Fenced);
        }
        if calls.is_empty() {
            if kernel.finish_if_idle(addr, start)? {
                return Ok(End::Done);
            }
            continue;
        }
        let mut tasks = JoinSet::new();
        for (call_node, call) in calls {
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
        let mut any_fenced = false;
        loop {
            tokio::select! {
                joined = tasks.join_next() => match joined {
                    None => break,
                    Some(Ok(Ok(fenced))) => any_fenced |= fenced,
                    Some(Ok(Err(err))) => {
                        tasks.abort_all();
                        return Err(err);
                    }
                    Some(Err(err)) => {
                        tasks.abort_all();
                        return Err(KernelError::Invalid(format!("tool task failed: {err}")));
                    }
                },
                () = cancelled(cancel) => {
                    tasks.abort_all();
                    return Ok(End::Cancelled);
                }
            }
        }
        if any_fenced {
            return Ok(End::Fenced);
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
    let Some(tool) = snap.tool(&call.name) else {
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
    let args = call.args.clone();
    let policy_revision = snap.policy_revision();
    let verdict = snap.decide(&GuardInput {
        principal: &principal,
        tool: &call.name,
        class,
        args: &args,
    });
    let fp = fingerprint(
        &principal.label(),
        &args,
        &call.name,
        start.run_id,
        start.epoch,
        snap.rev,
    );
    match verdict.decision {
        ToolDecision::Deny => {
            kernel.record_exec(
                &addr,
                &start,
                call_node,
                &call.name,
                class,
                ExecStatus::Denied,
                &args,
                &fp,
            )?;
            let out = ToolOutput::error(format!("Denied by policy ({})", verdict.reason));
            return kernel.commit_result(
                &addr,
                &start,
                call_node,
                &call,
                out,
                Some(ExecStatus::Denied),
            );
        }
        ToolDecision::AskHuman => {
            let (tx, rx) = oneshot::channel();
            let _slot = ApprovalSlot::register(&kernel, call_node, tx);
            let asked = kernel.request_approval(
                &addr, &start, call_node, &call, class, &args, &fp, &principal,
            )?;
            if !asked {
                // The run lost its branch before it could ask. Nobody can answer, so refuse.
                kernel.record_exec(
                    &addr,
                    &start,
                    call_node,
                    &call.name,
                    class,
                    ExecStatus::Denied,
                    &args,
                    &fp,
                )?;
                let out = ToolOutput::error("Denied: the branch moved before approval");
                return kernel.commit_result(
                    &addr,
                    &start,
                    call_node,
                    &call,
                    out,
                    Some(ExecStatus::Denied),
                );
            }
            let decision = tokio::select! {
                decision = rx => decision.unwrap_or(ApprovalDecision::Deny),
                () = cancelled(&mut cancel) => return Ok(false),
            };
            kernel.unpark(&addr, &start)?;
            if decision == ApprovalDecision::Deny {
                let out = ToolOutput::error("Denied by the user");
                return kernel.commit_result(
                    &addr,
                    &start,
                    call_node,
                    &call,
                    out,
                    Some(ExecStatus::Denied),
                );
            }
            if *cancel.borrow() || !kernel.start_approved(&addr, &start, call_node, &call.name)? {
                return Ok(false);
            }
        }
        ToolDecision::Allow => {
            kernel.record_exec(
                &addr,
                &start,
                call_node,
                &call.name,
                class,
                ExecStatus::Intent,
                &args,
                &fp,
            )?;
        }
    }
    let target = (class == ExecClass::FsWrite)
        .then(|| tool.file_write_target(&args, &ctx))
        .flatten();
    let write_gate = match &target {
        Some(target) => Some(tokio::select! {
            biased;
            () = cancelled(&mut cancel) => return Ok(false),
            guard = kernel.lock_tool_write(&start.workspace, target, call_node) => match guard {
                Ok(guard) => guard,
                // A busy target fails this call only. Sibling calls and the run go on.
                Err(KernelError::Rejected { code: "rollback_active", message }) => {
                    let out = ToolOutput::error(message);
                    return kernel.commit_result(&addr, &start, call_node, &call, out, None);
                }
                Err(err) => return Err(err),
            },
        }),
        None => None,
    };
    if *cancel.borrow() {
        return Ok(false);
    }
    let capture = target
        .as_deref()
        .and_then(|target| super::rollback::begin_capture(&start.workspace, target));
    let out = tool.call(args.clone(), &ctx).await;
    if let Some(capture) = capture {
        kernel.finish_capture(call_node, capture, out.file_path.as_deref(), !out.is_error)?;
    }
    drop(write_gate);
    if !kernel.sandbox_grants {
        return kernel.commit_result(&addr, &start, call_node, &call, out, None);
    }
    let sandbox = out.sandbox.as_deref();
    let Some(exception) = sandbox.and_then(|outcome| {
        sandbox_action::file_exception(outcome, &start.workspace, &call.name, &args)
    }) else {
        return kernel.commit_result(&addr, &start, call_node, &call, out, None);
    };
    if !kernel.current_run(&addr, &start)? {
        return kernel.commit_result(&addr, &start, call_node, &call, out, None);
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
    if kernel.commit_sandbox_result(&addr, &start, call_node, &call, &out, Some(&grant), false)? {
        return Ok(true);
    }
    let allow = tokio::select! {
        biased;
        () = cancelled(&mut cancel) => return Ok(false),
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

    let current = kernel.pin_workspace(&addr)?;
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
    if *cancel.borrow() || !kernel.start_sandbox_rerun(&addr, &start, call_node, &call.name)? {
        return Ok(true);
    }
    let _write_gate = if class == ExecClass::FsWrite {
        Some(tokio::select! {
            biased;
            () = cancelled(&mut cancel) => return Ok(false),
            guard = kernel.lock_tool_write(&start.workspace, &valid.target, call_node) => match guard {
                Ok(guard) => guard,
                Err(KernelError::Rejected { code: "rollback_active", message }) => {
                    let out = ToolOutput::error(message);
                    return kernel.commit_sandbox_result(&addr, &start, call_node, &call, &out, None, true);
                }
                Err(err) => return Err(err),
            },
        })
    } else {
        None
    };
    if *cancel.borrow() {
        return Ok(false);
    }
    let capture = (class == ExecClass::FsWrite)
        .then(|| super::rollback::begin_capture(&start.workspace, &valid.target))
        .flatten();
    let out = tokio::time::timeout(
        Duration::from_secs(30),
        crate::builtin::tools::run_file_once(
            &call.name,
            &args,
            &start.workspace,
            &valid.policy,
            &valid.target,
            valid.exact_read,
        ),
    )
    .await
    .unwrap_or_else(|_| ToolOutput::error("confined file operation timed out"));
    if let Some(capture) = capture {
        kernel.finish_capture(call_node, capture, out.file_path.as_deref(), !out.is_error)?;
    }
    kernel.commit_sandbox_result(&addr, &start, call_node, &call, &out, None, true)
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
type ChainNode = (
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
fn append_chain(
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
    let moved = tree::cas_head(tx, start.session_id, &addr.branch, tail, new_tail)?;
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
        self.with_db(|conn| {
            let step_base_seq = tree::last_seq(conn, start.session_id, &addr.branch)?;
            let tail: Option<i64> = conn.query_row("SELECT tail_node_id FROM run WHERE id = ?1", [start.run_id], |row| row.get(0))?;
            let mut path = tree::path(conn, &addr.session, tail)?;
            super::rollback::project_records(conn, &mut path)?;
            let family = self.inner.model.family().to_owned();
            let mut opaque = HashMap::new();
            let mut gens: Vec<i64> = Vec::new();
            for node in &path {
                if node.kind == NodeKind::Reasoning {
                    let blob: Option<Vec<u8>> = conn
                        .query_row(
                            "SELECT opaque_blob FROM provider_opaque WHERE node_id = ?1 AND provider_family = ?2",
                            params![node.id, family],
                            |row| row.get(0),
                        )
                        .optional()?;
                    if let Some(blob) = blob {
                        opaque.insert(node.id, blob);
                    }
                }
                if let Some(g) = node.gen_id
                    && !gens.contains(&g)
                {
                    gens.push(g);
                }
            }
            let mut intact = Vec::new();
            for g in gens {
                let stored: i64 = conn.query_row("SELECT COUNT(*) FROM node WHERE gen_id = ?1", [g], |row| row.get(0))?;
                let on_path = path.iter().filter(|n| n.gen_id == Some(g)).count();
                if usize::try_from(stored).is_ok_and(|s| s == on_path) {
                    intact.push(g);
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
            let sections = snap.sections();
            let messages = project(&ProjectionInput { path: &path, opaque: &opaque, intact_gens: &intact, sections: &sections, images: &images });
            Ok((ModelRequest { messages, tools: snap.tools(), cache_key: Some(addr.session.clone()) }, step_base_seq))
        })
    }

    /// Moves queued steer entries into the run as `User(steered = true)` nodes. Runs only at a
    /// step boundary: after a tool batch committed and before the next model call.
    fn consume_steer(&self, addr: &SessionAddr, start: &RunStart) -> Result<bool, KernelError> {
        let (fenced, envs) = self.write(|tx| {
            let queued: Vec<(i64, String, String)> = {
                let mut stmt = tx.prepare_cached(
                    "SELECT seq, op_id, payload_json FROM steer_queue WHERE run_id = ?1 AND status = 'queued' ORDER BY seq",
                )?;
                let rows = stmt.query_map([start.run_id], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?;
                rows.collect::<rusqlite::Result<Vec<_>>>()?
            };
            let mut envs = Vec::new();
            if queued.is_empty() {
                return Ok((false, envs));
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
            let (ids, fenced) = append_chain(tx, addr, start, nodes, &attachments, &mut envs)?;
            for ((seq, _, _), id) in queued.iter().zip(&ids) {
                tx.execute(
                    "UPDATE steer_queue SET status = 'applied', applied_node_id = ?1 WHERE seq = ?2",
                    params![id, seq],
                )?;
            }
            Ok((fenced, envs))
        })?;
        self.emit(envs);
        Ok(fenced)
    }

    /// Ends the run as `done` unless steer arrived since the last boundary. Steer and finish
    /// serialize on the write lock, so an entry is either consumed or refused, never lost.
    fn finish_if_idle(&self, addr: &SessionAddr, start: &RunStart) -> Result<bool, KernelError> {
        let (done, envs) = self.write(|tx| {
            let queued: i64 = tx.query_row(
                "SELECT COUNT(*) FROM steer_queue WHERE run_id = ?1 AND status = 'queued'",
                [start.run_id],
                |row| row.get(0),
            )?;
            if queued > 0 {
                return Ok((false, Vec::new()));
            }
            let envs = self.close_run(tx, addr, start.run_id, start.epoch, "done", None)?;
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

    #[allow(clippy::too_many_arguments)]
    fn record_exec(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        call_node: i64,
        tool: &str,
        class: ExecClass,
        state: ExecStatus,
        args: &Value,
        fp: &str,
    ) -> Result<(), KernelError> {
        let envs = self.write(|tx| {
            tx.execute(
                "INSERT INTO exec (call_node_id, run_id, class, state, final_args_json, approval_fp, lock_protocol)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![call_node, start.run_id, class.as_str(), state.as_str(), args.to_string(), fp, db::WRITE_LOCK_PROTOCOL],
            )?;
            Ok(vec![tree::log(tx, start.session_id, None, addr, Some(start.run_id), tool_event(addr, start, call_node, tool, state))?])
        })?;
        self.emit(envs);
        Ok(())
    }

    /// Moves an approved call to `intent` right before it runs. Fails when the run was closed in
    /// between, so a call never reads `intent` without having started.
    fn start_approved(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        call_node: i64,
        tool: &str,
    ) -> Result<bool, KernelError> {
        let sql = format!(
            "UPDATE exec SET state = 'intent' WHERE call_node_id = ?1 AND state = 'approved'
             AND run_id IN (SELECT id FROM run WHERE {LIVE})"
        );
        let envs = self.write(|tx| {
            if tx.execute(&sql, [call_node])? != 1 {
                return Ok(Vec::new());
            }
            Ok(vec![tree::log(
                tx,
                start.session_id,
                None,
                addr,
                Some(start.run_id),
                tool_event(addr, start, call_node, tool, ExecStatus::Intent),
            )?])
        })?;
        let started = !envs.is_empty();
        self.emit(envs);
        Ok(started)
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
            let status: String =
                tx.query_row("SELECT status FROM run WHERE id = ?1", [start.run_id], |row| row.get(0))?;
            if status != "running" && status != "parked" {
                return Ok(None);
            }
            tx.execute(
                "INSERT INTO exec (call_node_id, run_id, class, state, final_args_json, approval_fp, lock_protocol)
                 VALUES (?1, ?2, ?3, 'awaiting', ?4, ?5, ?6)",
                params![call_node, start.run_id, class.as_str(), args.to_string(), fp, db::WRITE_LOCK_PROTOCOL],
            )?;
            let mut envs = vec![tree::log(
                tx,
                start.session_id,
                None,
                addr,
                Some(start.run_id),
                ServerEvent::ApprovalRequested {
                    session_uid: addr.session.clone(),
                    branch_id: addr.branch.clone(),
                    run_id: start.run_id,
                    approval: ApprovalId { call_node_id: call_node, fingerprint: fp.to_owned() },
                    tool: call.name.clone(),
                    args: args.clone(),
                    principal: principal.label(),
                },
            )?];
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

    fn start_sandbox_rerun(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        call: i64,
        tool: &str,
    ) -> Result<bool, KernelError> {
        let envs = self.write(|tx| {
            let sql = format!(
                "UPDATE exec SET state = 'intent'
                 WHERE call_node_id = ?1 AND state = 'failed' AND run_id = ?2
                 AND EXISTS (SELECT 1 FROM run WHERE id = ?2 AND epoch = ?3 AND {})",
                super::ACTIVE,
            );
            if tx.execute(&sql, params![call, start.run_id, start.epoch])? != 1 {
                return Ok(Vec::new());
            }
            Ok(vec![tree::log(
                tx,
                start.session_id,
                None,
                addr,
                Some(start.run_id),
                tool_event(addr, start, call, tool, ExecStatus::Intent),
            )?])
        })?;
        let started = !envs.is_empty();
        self.emit(envs);
        Ok(started)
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
        state: Option<ExecStatus>,
    ) -> Result<bool, KernelError> {
        let details = sandbox_action::result_details(&out, None, &call.name, &call.args, false);
        self.commit_tool_output(addr, start, call_node, call, &out, state, details, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_tool_output(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        call_node: i64,
        call: &ToolCallReq,
        out: &ToolOutput,
        state: Option<ExecStatus>,
        details: Value,
        awaiting_grant: bool,
    ) -> Result<bool, KernelError> {
        let state = state.unwrap_or(if out.is_error {
            ExecStatus::Failed
        } else {
            ExecStatus::Done
        });
        let (fenced, envs) = self.write(|tx| {
            let mut envs = Vec::new();
            let mut meta = json!({ "tool": call.name, "is_error": out.is_error });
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
            let (_, fenced) = append_chain(tx, addr, start, vec![node], &[], &mut envs)?;
            let sql = format!(
                "UPDATE exec SET state = ?1, file_path = COALESCE(?2, file_path) WHERE call_node_id = ?3
                 AND run_id IN (SELECT id FROM run WHERE {LIVE})"
            );
            tx.execute(&sql, params![state.as_str(), out.file_path, call_node])?;
            envs.push(tree::log(tx, start.session_id, None, addr, Some(start.run_id), tool_event(addr, start, call_node, &call.name, state))?);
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
