use std::path::PathBuf;

use rusqlite::{Connection, OptionalExtension, Transaction, params};
use serde_json::{Value, json};
use vf_harness_proto::events::{Envelope, HostAction};
use vf_harness_proto::tree::{Node, NodeKind, SessionAddr};

use super::driver::RunStart;
use super::model::{SKIPPED_TEXT, ToolCallReq, meta_str};
use super::tree::{self, NewNode};
use super::{Ack, KernelError, SessionKernel, active_run, branch_moved, db, run_state};

pub(super) struct ToolRetry {
    pub start: RunStart,
    pub call_node: i64,
    pub call: ToolCallReq,
    pub direct_plugin: Option<String>,
}

fn exec_state(conn: &Connection, call: i64) -> Result<Option<String>, KernelError> {
    Ok(conn
        .query_row(
            "SELECT state FROM exec WHERE call_node_id = ?1",
            [call],
            |row| row.get(0),
        )
        .optional()?)
}

pub(super) fn restore_unknown_status(
    conn: &Connection,
    session: i64,
    nodes: &mut [Node],
) -> Result<(), KernelError> {
    let mut stmt = conn.prepare_cached(
        "SELECT e.call_node_id FROM exec e JOIN run r ON r.id = e.run_id
         WHERE r.session_id = ?1 AND e.state = 'unknown'",
    )?;
    let mut unknown: std::collections::BTreeSet<i64> = stmt
        .query_map([session], |row| row.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    for call in nodes.iter().filter(|call| tree::archived_unknown(call)) {
        if exec_state(conn, call.id)?.is_none() {
            unknown.insert(call.id);
        }
    }
    if unknown.is_empty() {
        return Ok(());
    }
    let answered: std::collections::BTreeSet<_> = nodes
        .iter()
        .filter(|node| {
            matches!(
                node.kind,
                NodeKind::ToolResult | NodeKind::SkippedToolResult
            )
        })
        .filter_map(|node| node.call_node_id)
        .collect();
    for node in nodes
        .iter_mut()
        .filter(|node| unknown.contains(&node.id) && !answered.contains(&node.id))
    {
        let meta = node.meta.get_or_insert_with(|| json!({}));
        meta["status"] = json!("unknown");
    }
    Ok(())
}

pub(super) fn settle_skipped_exec(
    tx: &Transaction<'_>,
    call: i64,
    state: Option<&str>,
) -> Result<(&'static str, Value), KernelError> {
    if state == Some("unknown") {
        tx.execute(
            "UPDATE exec SET state = 'failed' WHERE call_node_id = ?1 AND state = 'unknown'",
            [call],
        )?;
        Ok((
            super::model::UNKNOWN_TEXT,
            json!({"is_error":true,"status":"unknown"}),
        ))
    } else {
        Ok((SKIPPED_TEXT, json!({"is_error":true})))
    }
}

fn is_result(node: &Node, call: i64) -> bool {
    node.call_node_id == Some(call)
        && matches!(
            node.kind,
            NodeKind::ToolResult | NodeKind::SkippedToolResult
        )
}

fn failed(node: &Node) -> bool {
    node.kind == NodeKind::SkippedToolResult
        || node
            .meta
            .as_ref()
            .is_some_and(|meta| meta["is_error"] == true)
}

fn source_receipt(
    tx: &Transaction<'_>,
    addr: &SessionAddr,
    session: i64,
    source: &str,
    call: i64,
) -> Result<Node, KernelError> {
    if source == addr.branch {
        return Err(KernelError::Invalid(
            "receipt must come from another branch".to_owned(),
        ));
    }
    let source_addr = SessionAddr {
        session: addr.session.clone(),
        branch: source.to_owned(),
    };
    let branch = tree::branch(tx, session, &source_addr)?;
    let mut heads = vec![branch.head];
    let mut stmt = tx.prepare_cached(
        "SELECT r.tail_node_id FROM exec e JOIN run r ON r.id = e.run_id
         WHERE e.call_node_id = ?1 AND e.state = 'done' AND r.session_id = ?2 AND r.branch_id = ?3",
    )?;
    heads.extend(
        stmt.query_map(params![call, session, source], |row| row.get(0))?
            .collect::<rusqlite::Result<Vec<Option<i64>>>>()?,
    );
    if exec_state(tx, call)?.as_deref() == Some("done") {
        for head in heads {
            if let Some(result) = tree::path(tx, &addr.session, head)?
                .into_iter()
                .rev()
                .find(|node| is_result(node, call) && !failed(node))
            {
                return Ok(result);
            }
        }
    }
    Err(KernelError::NotFound(
        "completed tool receipt is missing".to_owned(),
    ))
}

impl SessionKernel {
    pub(super) fn tool_action(
        &self,
        tx: &Transaction<'_>,
        addr: &SessionAddr,
        session: i64,
        workspace: PathBuf,
        action: HostAction,
        input: &Value,
    ) -> Result<(Ack, Vec<Envelope>, Option<ToolRetry>), KernelError> {
        use HostAction::*;
        match action {
            AdoptReceipt | RunToolHere | MarkToolSkipped | ResolveUnknownExec => {}
            TogglePluginDisabled | SandboxAllowOnce | SandboxKeepDenied | CancelPluginTrust
            | TrustPlugin | ReloadPlugin | RetryPlugin => {
                return Err(KernelError::Unsupported("invalid tool action".to_owned()));
            }
        }
        if active_run(tx, session, &addr.branch)?.is_some() {
            return Err(KernelError::Busy("the branch is running a turn".to_owned()));
        }
        let call_id = input["call_node_id"]
            .as_i64()
            .ok_or_else(|| KernelError::Invalid("missing call_node_id".to_owned()))?;
        let branch = tree::branch(tx, session, addr)?;
        let path = tree::path(tx, &addr.session, branch.head)?;
        let call = path
            .iter()
            .find(|node| node.id == call_id && node.kind == NodeKind::ToolCall)
            .ok_or_else(|| {
                KernelError::NotFound("tool call is missing from the branch".to_owned())
            })?;
        let result = path.iter().rev().find(|node| is_result(node, call_id));
        let state = exec_state(tx, call_id)?;
        let mark_done = if action == ResolveUnknownExec {
            input["mark_done"]
                .as_bool()
                .ok_or_else(|| KernelError::Invalid("missing mark_done flag".to_owned()))?
        } else {
            false
        };
        let rerun = action == RunToolHere || action == ResolveUnknownExec && !mark_done;
        if result.is_some_and(|node| !failed(node))
            || action == MarkToolSkipped && result.is_some()
            || action == ResolveUnknownExec
                && (result.is_some() || state.as_deref() != Some("unknown"))
        {
            return Err(KernelError::Stale(
                "tool call is already settled".to_owned(),
            ));
        }
        if !rerun
            && path.iter().any(|node| {
                node.id > call_id
                    && matches!(
                        node.kind,
                        NodeKind::User
                            | NodeKind::Assistant
                            | NodeKind::Compaction
                            | NodeKind::Summary
                    )
            })
        {
            return Err(KernelError::Stale(
                "move to the original tool batch before changing its result".to_owned(),
            ));
        }

        let mut parent = branch.head;
        let mut envs = Vec::new();
        let mut start = None;
        if action == AdoptReceipt || !rerun || result.is_none() {
            let (kind, body, meta, source_id) = if action == AdoptReceipt {
                let source = input["source_branch"]
                    .as_str()
                    .ok_or_else(|| KernelError::Invalid("missing source_branch".to_owned()))?;
                let source_result = source_receipt(tx, addr, session, source, call_id)?;
                let mut meta = source_result.meta.unwrap_or_else(|| json!({}));
                meta["adopted_from"] = json!(source);
                (
                    NodeKind::ToolResult,
                    source_result.body,
                    meta,
                    Some(source_result.id),
                )
            } else if mark_done {
                let changed = tx.execute(
                    "UPDATE exec SET state = 'done' WHERE call_node_id = ?1 AND state = 'unknown'",
                    [call_id],
                )?;
                if changed != 1 {
                    return Err(KernelError::Stale(
                        "execution is no longer unknown".to_owned(),
                    ));
                }
                (
                    NodeKind::ToolResult,
                    "Execution confirmed complete by the user.".to_owned(),
                    json!({ "is_error": false }),
                    None,
                )
            } else {
                let (body, meta) = settle_skipped_exec(
                    tx,
                    call_id,
                    tree::unsettled_state(call, state.as_deref()),
                )?;
                (NodeKind::SkippedToolResult, body.to_owned(), meta, None)
            };
            let id = tree::insert_node(
                tx,
                session,
                NewNode {
                    parent,
                    gen_id: None,
                    kind,
                    call_node_id: Some(call_id),
                    call_id: call.call_id.as_deref(),
                    body: &body,
                    meta: Some(meta),
                },
            )?;
            if let Some(source) = source_id {
                tx.execute(
                    "INSERT INTO node_blob (node_id, slot, recipe_hash, content_hash, mime, byte_len, audience)
                     SELECT ?1, slot, recipe_hash, content_hash, mime, byte_len, audience FROM node_blob WHERE node_id = ?2",
                    params![id, source],
                )?;
                tx.execute(
                    "INSERT INTO node_blob_meta (node_id, slot, summary_json, meta_json)
                     SELECT ?1, slot, summary_json, meta_json FROM node_blob_meta WHERE node_id = ?2",
                    params![id, source],
                )?;
            }
            parent = Some(id);
            envs.push(tree::log(
                tx,
                session,
                None,
                addr,
                None,
                tree::node_event(addr, tree::node(tx, &addr.session, id)?),
            )?);
        }
        if rerun {
            self.admit_run()?;
            let direct_plugin = call.meta.as_ref().and_then(|meta| meta["direct_plugin"].as_str()).map(str::to_owned);
            if direct_plugin.is_some() {
                let row = tree::session(tx, &addr.session)?;
                super::driver::admit_direct_plugin(tx, &row, self.inner.permission_mode)?;
            }
            let selection = if direct_plugin.is_some() { None } else { self.model_selection(&path)? };
            let root = super::layout::normalized_workspace(&workspace)?;
            if super::rollback::retry_has_intent(tx, &root, call_id)? {
                return Err(KernelError::Rejected {
                    code: "rollback_active",
                    message: "a file rollback is active for this workspace or target",
                });
            }
            let args = call
                .meta
                .as_ref()
                .and_then(|meta| meta.get("args"))
                .cloned()
                .unwrap_or(Value::Null);
            let req = ToolCallReq {
                call_id: uuid::Uuid::new_v4().simple().to_string(),
                name: meta_str(call, "tool"),
                args,
                thought: None,
            };
            let id = tree::insert_node(
                tx,
                session,
                NewNode {
                    parent,
                    gen_id: None,
                    kind: NodeKind::ToolCall,
                    call_node_id: None,
                    call_id: Some(&req.call_id),
                    body: "",
                    meta: Some(json!({ "tool": req.name, "args": req.args, "retry_of": call_id, "direct_plugin": direct_plugin })),
                },
            )?;
            parent = Some(id);
            let epoch: i64 = tx.query_row("SELECT COALESCE(MAX(epoch), 0) + 1 FROM run WHERE session_id = ?1 AND branch_id = ?2",
                params![session, addr.branch], |row| row.get(0))?;
            tx.execute(
                "INSERT INTO run (session_id, branch_id, owner, epoch, tail_node_id, status, started_ms, updated_ms, lock_protocol)
                 VALUES (?1, ?2, ?3, ?4, ?5, 'running', ?6, ?6, ?7)",
                 params![session, addr.branch, self.inner.owner, epoch, id, db::now_ms(), db::WRITE_LOCK_PROTOCOL],
            )?;
            let run_id = tx.last_insert_rowid();
            start = Some(ToolRetry {
                start: RunStart {
                    run_id,
                    epoch,
                    session_id: session,
                    turn_key: None,
                    workspace,
                    selection,
                    capabilities: self.capabilities.for_tool_retry(),
                    caller_env: None,
                    inherited_guards: Vec::new(),
                    max_model_calls: None,
                },
                call_node: id,
                call: req,
                direct_plugin,
            });
            envs.push(tree::log(
                tx,
                session,
                None,
                addr,
                Some(run_id),
                tree::node_event(addr, tree::node(tx, &addr.session, id)?),
            )?);
            envs.push(tree::log(
                tx,
                session,
                None,
                addr,
                Some(run_id),
                run_state(addr, run_id, epoch, "running", None),
            )?);
        }
        let head = parent
            .ok_or_else(|| KernelError::Invalid("tool action produced no node".to_owned()))?;
        if !tree::cas_head(tx, session, &addr.branch, branch.head, head)? {
            return Err(KernelError::Stale(
                "branch moved during tool recovery".to_owned(),
            ));
        }
        let run = start.as_ref().map(|retry| retry.start.run_id);
        envs.push(tree::log(
            tx,
            session,
            None,
            addr,
            run,
            branch_moved(addr, Some(head), branch.rev + 1),
        )?);
        Ok((
            Ack {
                node: Some(head),
                run,
                branch: Some(addr.branch.clone()),
                ..Ack::default()
            },
            envs,
            start,
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use serde_json::json;
    use vf_harness_proto::events::{ApprovalDecision, KernelCommand, RunPhase, ServerEvent};
    use vf_harness_proto::ext::Origin;
    use vf_harness_proto::tree::{ExecClass, OpId};

    use crate::ext::{
        BoxFuture, Contribution, Item, Registry, Tool, ToolCtx, ToolOutput, ToolSpec,
    };
    use crate::kernel::model::{Delta, Model, ModelError, ModelRequest, ModelTurn};
    use crate::kernel::{Cursor, HostInjection, KernelConfig};

    use super::*;

    struct NoModel;

    impl Model for NoModel {
        fn family(&self) -> &str {
            "unused"
        }

        fn complete<'a>(
            &'a self,
            _: ModelRequest,
            _: &'a (dyn Fn(Delta) + Send + Sync),
        ) -> BoxFuture<'a, Result<ModelTurn, ModelError>> {
            panic!("explicit tool retry must not call the model")
        }
    }

    struct Counter {
        spec: ToolSpec,
        hits: AtomicUsize,
    }

    impl Tool for Counter {
        fn spec(&self) -> &ToolSpec {
            &self.spec
        }

        fn call<'a>(&'a self, args: Value, _: &'a ToolCtx) -> BoxFuture<'a, ToolOutput> {
            Box::pin(async move {
                assert_eq!(args, json!({"name": "fixture"}));
                self.hits.fetch_add(1, Ordering::SeqCst);
                ToolOutput::ok("fresh execution")
            })
        }
    }

    #[tokio::test]
    async fn tool_recovery_actions_record_branch_results_and_execute_only_an_explicit_retry() {
        let dir = tempfile::tempdir().unwrap();
        let counter = Arc::new(Counter {
            spec: ToolSpec {
                name: "counter".to_owned(),
                description: "Fixture tool".to_owned(),
                parameters: json!({"type": "object"}),
                class: ExecClass::Read,
            },
            hits: AtomicUsize::new(0),
        });
        let kernel = SessionKernel::start(KernelConfig {
            data_dir: dir.path().to_owned(),
            model: Arc::new(NoModel),
            registry: Arc::new(Registry::new(vec![Contribution {
                origin: Origin::Core,
                plugin_id: "core".to_owned(),
                order: 0,
                item: Item::Tool(counter.clone()),
            }])),
            streams: None,
            log_poll: None,
        })
        .unwrap();
        let ws = tempfile::tempdir().unwrap();
        let addr = kernel
            .open(ws.path().to_owned(), HostInjection::default())
            .await
            .unwrap();
        let (completed, unknown, unknown_retry, unknown_skip) = kernel.write(|tx| {
            let session = tree::session(tx, &addr.session)?.id;
            let insert_call = |branch: &str, state: &str| -> Result<i64, KernelError> {
                let call = tree::insert_node(tx, session, NewNode {
                    parent: None, gen_id: None, kind: NodeKind::ToolCall, call_node_id: None,
                    call_id: Some(branch), body: "",
                    meta: Some(json!({"tool": "counter", "args": {"name": "fixture"}})),
                })?;
                tx.execute("INSERT INTO run (session_id, branch_id, owner, epoch, tail_node_id, status, updated_ms, lock_protocol)
                    VALUES (?1, ?2, ?3, 1, ?4, 'done', 0, ?5)", params![session, branch, kernel.owner(), call, db::WRITE_LOCK_PROTOCOL])?;
                let run = tx.last_insert_rowid();
                tx.execute("INSERT INTO exec (call_node_id, run_id, class, state, lock_protocol) VALUES (?1, ?2, 'read', ?3, ?4)",
                    params![call, run, state, db::WRITE_LOCK_PROTOCOL])?;
                let head = if state == "done" {
                    tree::insert_node(tx, session, NewNode {
                        parent: Some(call), gen_id: None, kind: NodeKind::ToolResult, call_node_id: Some(call),
                        call_id: Some(branch), body: "recorded elsewhere", meta: Some(json!({"is_error": false})),
                    })?
                } else { call };
                tx.execute(
                    "INSERT INTO branch (session_id, id, name, head_node_id, rev, updated_ms) VALUES (?1, ?2, ?2, ?3, 1, 0)",
                    params![session, branch, head])?;
                Ok(call)
            };
            let complete = insert_call("source", "done")?;
            let unknown = insert_call("uncertain", "unknown")?;
            Ok((complete, unknown, insert_call("uncertain-retry", "unknown")?, insert_call("uncertain-skip", "unknown")?))
        }).unwrap();

        let archive = |branch: &str| {
            kernel.write(|tx| {
            let session=tree::session(tx,&addr.session)?.id;
            let id=tree::insert_node(tx, session, NewNode {
                parent: None, gen_id: None, kind: NodeKind::ToolCall, call_node_id: None,
                call_id: Some(branch), body: "",
                meta: Some(json!({"tool":"counter","args":{"name":"fixture"},"archived_exec":{"state":"unknown"}})),
            })?;
            tx.execute(
                "INSERT INTO branch (session_id,id,name,head_node_id,rev,updated_ms) VALUES (?1,?2,?2,?3,1,0)",
                params![session,branch,id],
            )?;
            Ok(id)
        }).unwrap()
        };
        let archived_skip = archive("archived-skip");
        let archived_retry = archive("archived-retry");

        let fork = |name: &str| KernelCommand::Fork {
            addr: addr.clone(),
            op: OpId(format!("fork-{name}")),
            at: completed,
            name: name.to_owned(),
        };
        let mut branch = kernel
            .dispatch(fork("adoption"))
            .await
            .unwrap()
            .branch
            .unwrap();
        let action = |branch: &str, op: &str, action_id: &str, input: Value| {
            let addr = SessionAddr {
                session: addr.session.clone(),
                branch: branch.to_owned(),
            };
            KernelCommand::Action {
                view_revision: kernel.view_revision(&addr).unwrap(),
                addr,
                op: OpId(op.to_owned()),
                instance: "host".to_owned(),
                action_id: action_id.to_owned(),
                input,
            }
        };
        let nodes = |branch: &str| {
            kernel
                .snapshot(&SessionAddr {
                    session: addr.session.clone(),
                    branch: branch.to_owned(),
                })
                .unwrap()
                .nodes
        };

        kernel
            .dispatch(action(
                &branch,
                "skip",
                "mark_tool_skipped",
                json!({"call_node_id": completed}),
            ))
            .await
            .unwrap();
        assert_eq!(
            nodes(&branch).last().unwrap().kind,
            NodeKind::SkippedToolResult
        );
        assert_eq!(
            nodes(&branch).last().unwrap().meta,
            Some(json!({"is_error":true}))
        );
        kernel
            .dispatch(action(
                &branch,
                "adopt",
                "adopt_receipt",
                json!({"call_node_id": completed, "source_branch": "source"}),
            ))
            .await
            .unwrap();
        assert_eq!(nodes(&branch).last().unwrap().body, "recorded elsewhere");
        assert_eq!(counter.hits.load(Ordering::SeqCst), 0);

        kernel
            .dispatch(action(
                "uncertain",
                "settle",
                "resolve_unknown_exec",
                json!({"call_node_id": unknown, "mark_done": true}),
            ))
            .await
            .unwrap();
        assert_eq!(
            nodes("uncertain").last().unwrap().kind,
            NodeKind::ToolResult
        );
        assert_eq!(
            kernel
                .with_db(|conn| exec_state(conn, unknown))
                .unwrap()
                .as_deref(),
            Some("done")
        );

        branch = kernel
            .dispatch(fork("retry"))
            .await
            .unwrap()
            .branch
            .unwrap();
        kernel
            .dispatch(action(
                "uncertain-skip",
                "skip-unknown",
                "mark_tool_skipped",
                json!({"call_node_id": unknown_skip}),
            ))
            .await
            .unwrap();
        assert_eq!(
            kernel
                .with_db(|conn| exec_state(conn, unknown_skip))
                .unwrap()
                .as_deref(),
            Some("failed")
        );
        assert_eq!(
            nodes("uncertain-skip").last().unwrap().kind,
            NodeKind::SkippedToolResult
        );

        assert!(matches!(
            kernel
                .dispatch(action(
                    "archived-skip",
                    "cannot-settle",
                    "resolve_unknown_exec",
                    json!({"call_node_id":archived_skip,"mark_done":true})
                ))
                .await,
            Err(KernelError::Stale(_))
        ));
        kernel
            .dispatch(action(
                "archived-skip",
                "skip-archive",
                "mark_tool_skipped",
                json!({"call_node_id":archived_skip}),
            ))
            .await
            .unwrap();

        for (index, (branch, name, call_id)) in [
            (branch.as_str(), "run_tool_here", completed),
            ("uncertain-retry", "resolve_unknown_exec", unknown_retry),
            ("archived-retry", "run_tool_here", archived_retry),
        ]
        .into_iter()
        .enumerate()
        {
            let retry = action(
                branch,
                &format!("retry-{index}"),
                name,
                json!({"call_node_id": call_id, "mark_done": false}),
            );
            let retry_addr = SessionAddr {
                session: addr.session.clone(),
                branch: branch.to_owned(),
            };
            let mut stream = kernel.subscribe(&retry_addr, Cursor::Live).unwrap();
            let first = kernel.dispatch(retry.clone()).await.unwrap();
            let duplicate = kernel.dispatch(retry).await.unwrap();
            assert_eq!(duplicate.seq, first.seq);
            assert!(duplicate.duplicate);
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                let mut approved = false;
                loop {
                    let ev = stream.next().await.expect("retry stream ended");
                    if ev.run != first.run {
                        continue;
                    }
                    match ev.ev {
                        ServerEvent::ApprovalRequested {
                            approval,
                            tool,
                            args,
                            ..
                        } => {
                            assert!(!approved, "retry requested approval twice");
                            assert_eq!(Some(approval.call_node_id), first.node);
                            assert_eq!(tool, "counter");
                            assert_eq!(args, json!({"name": "fixture"}));
                            assert_eq!(counter.hits.load(Ordering::SeqCst), index);
                            let started_ms = kernel
                                .with_db(|conn| {
                                    Ok(conn.query_row(
                                        "SELECT started_ms FROM run WHERE id = ?1",
                                        [first.run.unwrap()],
                                        |row| row.get::<_, i64>(0),
                                    )?)
                                })
                                .unwrap();
                            assert!(started_ms > 0);
                            kernel
                                .dispatch(KernelCommand::Resolve {
                                    approval,
                                    decision: ApprovalDecision::Allow,
                                })
                                .await
                                .unwrap();
                            approved = true;
                        }
                        ServerEvent::RunState {
                            phase: RunPhase::Done,
                            ..
                        } => {
                            assert!(approved, "retry ran before approval");
                            break;
                        }
                        ServerEvent::Error { .. }
                        | ServerEvent::RunState {
                            phase:
                                RunPhase::Aborted
                                | RunPhase::Interrupted
                                | RunPhase::Failed
                                | RunPhase::Fenced,
                            ..
                        } => panic!("retry failed: {:?}", ev.ev),
                        _ => {}
                    }
                }
            })
            .await
            .expect("retry did not request approval and finish");
            assert_eq!(counter.hits.load(Ordering::SeqCst), index + 1);
            assert_eq!(nodes(branch).last().unwrap().body, "fresh execution");
        }
        assert_eq!(
            kernel
                .with_db(|conn| exec_state(conn, unknown_retry))
                .unwrap()
                .as_deref(),
            Some("failed")
        );
        for (branch, call) in [
            ("uncertain-skip", unknown_skip),
            ("uncertain-retry", unknown_retry),
            ("archived-skip", archived_skip),
            ("archived-retry", archived_retry),
        ] {
            assert_eq!(
                kernel
                    .with_db(|conn| exec_state(conn, call))
                    .unwrap()
                    .as_deref(),
                branch.starts_with("uncertain-").then_some("failed")
            );
            let history = nodes(branch);
            let skipped = history
                .iter()
                .find(|node| node.call_node_id == Some(call))
                .unwrap();
            assert_eq!(
                skipped.meta,
                Some(json!({"is_error":true,"status":"unknown"}))
            );
            assert_eq!(skipped.kind, NodeKind::SkippedToolResult);
            assert_eq!(skipped.body, crate::kernel::model::UNKNOWN_TEXT);
        }
        let original = nodes("uncertain-retry")
            .into_iter()
            .find(|node| node.id == unknown_retry)
            .unwrap();
        assert_ne!(original.meta.unwrap()["status"], "unknown");
        assert!(matches!(
            kernel
                .dispatch(action(
                    "uncertain-retry",
                    "settle-after-rerun",
                    "resolve_unknown_exec",
                    json!({"call_node_id": unknown_retry, "mark_done": true}),
                ))
                .await,
            Err(KernelError::Stale(_))
        ));
    }
}
