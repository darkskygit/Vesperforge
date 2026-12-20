//! A parked parent owns one fresh branch until its first run settles.

use rusqlite::{Connection, Transaction, params};
use serde_json::{Value, json};
use tokio::sync::watch;
use vf_harness_proto::events::{
    ApprovalId, ApprovalSource, Envelope, RunPhase, ServerEvent, WaitFor, WaitKind,
};
use vf_harness_proto::tree::{ExecStatus, NodeKind, SessionAddr};

use super::loop_driver::Driver;
use super::{End, RunStart, append_chain, finish_drive, owns_head, pin_driver, step_loop};
use crate::ext::Principal;
use crate::kernel::model::Usage;
use crate::kernel::{
    ApprovalView, Cursor, KernelError, SessionKernel, db, lock, new_branch_id, run_state, tree,
};

// The immutable config at a parked tail is the join point. Later prompts on the
// same branch have a different run ID and never become children of the old run.
const LINKS: &str = "WITH RECURSIVE links(parent,child) AS (
    SELECT p.id, c.id FROM run p JOIN node n ON n.id = p.tail_node_id
    JOIN run c ON c.session_id = p.session_id AND c.owner = p.owner
      AND c.branch_id = json_extract(n.meta_json, '$.subtask_branch')
    WHERE p.session_id = ?1 AND p.status = 'parked' AND n.kind = 'config'
      AND c.id = (SELECT MIN(id) FROM run WHERE session_id = c.session_id AND branch_id = c.branch_id)
      AND c.id > p.id AND c.status IN ('running', 'parked', 'fenced')
)";

pub(in crate::kernel) fn in_subtask(
    conn: &Connection,
    session: i64,
    branch: &str,
) -> Result<bool, KernelError> {
    let sql = format!(
        "{LINKS} SELECT EXISTS(
        SELECT 1 FROM links JOIN run ON id IN (parent, child)
        WHERE branch_id = ?2 AND status IN ('running', 'parked'))"
    );
    Ok(conn.query_row(&sql, params![session, branch], |row| row.get(0))?)
}

/// Interrupt the parked run and its descendants, leaves first. Return true
/// if the moved run itself still owes a receipt and must finish on its old tail.
pub(in crate::kernel) fn interrupt(
    kernel: &SessionKernel,
    tx: &Transaction<'_>,
    addr: &SessionAddr,
    run: i64,
) -> Result<(Vec<Envelope>, bool), KernelError> {
    let session = tree::session(tx, &addr.session)?;
    let sql = format!(
        "{LINKS}, family(id) AS (
        SELECT ?2
        UNION ALL SELECT child FROM links JOIN family ON parent = id
    ) SELECT id, branch_id, epoch, EXISTS(SELECT 1 FROM exec WHERE run_id = run.id AND state = 'intent')
      FROM run JOIN family USING(id) ORDER BY id DESC"
    );
    let rows = tx
        .prepare_cached(&sql)?
        .query_map(params![session.id, run], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, i64>(2)?,
                row.get::<_, bool>(3)?,
            ))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut envs = Vec::new();
    let mut fenced_self = false;
    for (id, branch, epoch, in_flight) in rows {
        let target = SessionAddr {
            session: addr.session.clone(),
            branch,
        };
        if in_flight {
            fenced_self |= id == run;
            // A completed effect may still be waiting for a display hook.
            // Revoke admission now but let its driver drain the receipt.
            envs.extend(retire_approvals(
                tx,
                session.id,
                &target,
                id,
                (id != run).then_some(ExecStatus::Intent),
            )?);
            tx.execute(
                "UPDATE exec SET state = 'denied' WHERE run_id = ?1 AND state IN ('awaiting', 'approved')",
                [id],
            )?;
            tx.execute(
                "UPDATE run SET status = 'fenced', updated_ms = ?1 WHERE id = ?2",
                params![db::now_ms(), id],
            )?;
            envs.push(tree::log(
                tx,
                session.id,
                None,
                &target,
                Some(id),
                run_state(&target, id, epoch, "fenced", None),
            )?);
        } else {
            envs.extend(kernel.close_run(tx, &target, id, epoch, "interrupted", Some("forked"), None)?);
        }
    }
    Ok((envs, fenced_self))
}

/// Deliver the same approval and settlement to the waiting hosts. Only the
/// envelope changes. The event still identifies the actual caller and call.
pub(super) fn approval(
    tx: &Transaction<'_>,
    start: &RunStart,
    addr: &SessionAddr,
    event: ServerEvent,
) -> Result<Vec<Envelope>, KernelError> {
    let mut envs = vec![tree::log(
        tx,
        start.session_id,
        None,
        addr,
        Some(start.run_id),
        event.clone(),
    )?];
    if addr.branch != "main" {
        forward(tx, start.session_id, addr, start.run_id, &event, &mut envs)?;
    }
    Ok(envs)
}

fn forward(
    tx: &Transaction<'_>,
    session: i64,
    addr: &SessionAddr,
    run: i64,
    event: &ServerEvent,
    envs: &mut Vec<Envelope>,
) -> Result<(), KernelError> {
    let sql = format!(
        "{LINKS}, ancestors(id) AS (
            SELECT parent FROM links WHERE child = ?2
            UNION ALL SELECT parent FROM links JOIN ancestors ON child = id
        ) SELECT id, branch_id FROM run JOIN ancestors USING(id)
          WHERE ?3 IS NULL OR (
            SELECT json_extract(payload_json, '$.ev.type') = 'approval_requested'
            FROM change_log WHERE session_id = ?1 AND json_extract(payload_json, '$.addr.branch') = run.branch_id
              AND json_extract(payload_json, '$.run') = run.id
              AND (json_extract(payload_json, '$.ev.type') = 'run_state'
                   OR json_extract(payload_json, '$.ev.approval.call_node_id') = ?3
                   OR json_extract(payload_json, '$.ev.call_node_id') = ?3)
            ORDER BY seq DESC LIMIT 1)"
    );
    let mut stmt = tx.prepare_cached(&sql)?;
    // A fingerprint also exists for automatic votes. Only a previously
    // forwarded request needs a terminal update, and only once per parent.
    // The parked event bounds the search to this wait.
    let settlement = match event {
        ServerEvent::ToolCallUpdated { call_node_id, .. } => Some(*call_node_id),
        _ => None,
    };
    let mut rows = stmt.query(params![session, run, settlement])?;
    while let Some(row) = rows.next()? {
        let parent = SessionAddr {
            session: addr.session.clone(),
            branch: row.get(1)?,
        };
        envs.push(tree::log(
            tx,
            session,
            None,
            &parent,
            Some(row.get(0)?),
            event.clone(),
        )?);
    }
    Ok(())
}

/// Parent subscribers do not receive a child's terminal RunState. Retire
/// their pending approval even when cancellation prevents a tool result.
pub(in crate::kernel) fn close_approvals(
    tx: &Transaction<'_>,
    session: i64,
    addr: &SessionAddr,
    run: i64,
) -> Result<Vec<Envelope>, KernelError> {
    if addr.branch == "main" {
        return Ok(Vec::new());
    }
    retire_approvals(tx, session, addr, run, Some(ExecStatus::Unknown))
}

fn retire_approvals(
    tx: &Transaction<'_>,
    session: i64,
    addr: &SessionAddr,
    run: i64,
    in_flight: Option<ExecStatus>,
) -> Result<Vec<Envelope>, KernelError> {
    let mut envs = Vec::new();
    let mut stmt = tx.prepare_cached(
        "SELECT e.call_node_id, json_extract(n.meta_json, '$.tool'), e.state = 'intent'
             FROM exec e JOIN node n ON n.id = e.call_node_id
             WHERE e.run_id = ?1 AND e.state IN ('awaiting', 'approved', 'intent', 'denied')",
    )?;
    let mut rows = stmt.query([run])?;
    while let Some(row) = rows.next()? {
        let event = ServerEvent::ToolCallUpdated {
            session_uid: addr.session.clone(),
            branch_id: addr.branch.clone(),
            run_id: run,
            call_node_id: row.get(0)?,
            tool: row.get::<_, Option<String>>(1)?.unwrap_or_default(),
            status: if row.get::<_, bool>(2)? {
                // On a direct move the parent remains parked. Forward the
                // actual receipt when it arrives, not an interim status.
                let Some(status) = in_flight else { continue };
                status
            } else {
                ExecStatus::Denied
            },
        };
        forward(tx, session, addr, run, &event, &mut envs)?;
    }
    Ok(envs)
}

/// Pending approvals of the branch's active run and its subtasks. Each one names the
/// branch and run of the exec row that waits, not the branch that shows it.
pub(in crate::kernel) fn approvals(
    conn: &Connection,
    session: i64,
    addr: &SessionAddr,
) -> Result<Vec<ApprovalView>, KernelError> {
    let sql = format!("{LINKS}, waiting(id) AS (
        SELECT id FROM run WHERE session_id = ?1 AND branch_id = ?2 AND status IN ('running', 'parked')
        UNION ALL SELECT child FROM links JOIN waiting ON parent = id
    ) SELECT e.call_node_id, e.approval_fp, e.run_id, n.meta_json, e.final_args_json, r.branch_id, e.class
      FROM waiting w JOIN exec e ON e.run_id = w.id JOIN node n ON n.id = e.call_node_id
      JOIN run r ON r.id = e.run_id
      WHERE e.state = 'awaiting' AND NOT {question} ORDER BY e.call_node_id",
        question = crate::kernel::QUESTION);
    let mut stmt = conn.prepare_cached(&sql)?;
    let rows = stmt.query_map(params![session, addr.branch], |row| {
        let json = |i: usize| -> rusqlite::Result<Value> {
            Ok(row
                .get::<_, Option<String>>(i)?
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or_default())
        };
        let approval = ApprovalId {
            call_node_id: row.get(0)?,
            fingerprint: row.get::<_, Option<String>>(1)?.unwrap_or_default(),
        };
        let tool = json(3)?["tool"].as_str().unwrap_or_default().to_owned();
        let class = row
            .get::<_, Option<String>>(6)?
            .as_deref()
            .and_then(super::parse_exec_class);
        Ok((approval, row.get(2)?, tool, json(4)?, row.get(5)?, class))
    })?;
    let rows = rows.collect::<rusqlite::Result<Vec<_>>>()?;
    rows.into_iter()
        .map(
            |(approval, run_id, tool, args, branch, class)| -> Result<_, KernelError> {
                let scope_tags = if tool == crate::builtin::job_tools::JOB_START {
                    vec!["background".to_owned()]
                } else {
                    Vec::new()
                };
                let (session_rule, reason) = if class == Some(vf_harness_proto::tree::ExecClass::Plugin) {
                    super::approval_metadata(conn, &addr.session, approval.call_node_id)?
                } else { (None, None) };
                Ok(ApprovalView {
                    approval,
                    tool,
                    args,
                    source: ApprovalSource {
                        addr: SessionAddr {
                            session: addr.session.clone(),
                            branch,
                        },
                        run_id,
                        principal: principal(conn, session, run_id)?,
                    },
                    session_rule,
                    reason,
                    scope_tags,
                    class,
                })
            },
        )
        .collect()
}

/// The guard identity of a live run. A subtask run follows its join marker to the parent that
/// waits on it, so the lineage matches the principal its driver used.
pub(in crate::kernel) fn principal(
    conn: &Connection,
    session: i64,
    run: i64,
) -> Result<String, KernelError> {
    // A moved parent turns fenced but keeps its tail on the join marker while children drain.
    let mut stmt = conn.prepare_cached(
        "WITH RECURSIVE up(id, depth) AS (
            SELECT ?2, 0
            UNION ALL
            SELECT p.id, up.depth + 1 FROM up JOIN run c ON c.id = up.id
              AND c.id = (SELECT MIN(id) FROM run WHERE session_id = c.session_id AND branch_id = c.branch_id)
            JOIN run p ON p.session_id = ?1 AND p.owner = c.owner AND p.id < c.id
              AND p.status IN ('parked', 'fenced')
            JOIN node n ON n.id = p.tail_node_id AND n.kind = 'config'
              AND json_extract(n.meta_json, '$.subtask_branch') = c.branch_id
        ) SELECT id FROM up ORDER BY depth DESC",
    )?;
    let lineage = stmt
        .query_map(params![session, run], |row| row.get::<_, i64>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let (root, children) = lineage
        .split_first()
        .ok_or_else(|| KernelError::NotFound(format!("run {run}")))?;
    let principal = children
        .iter()
        .fold(Principal::root(*root), |principal, child| {
            principal.child(*child)
        });
    Ok(principal.label())
}

/// Registered waits of one parked run: its own pending approvals and questions, and the subtask
/// it joins.
pub(in crate::kernel) fn wait_for(
    conn: &Connection,
    session: i64,
    run: i64,
) -> Result<Vec<WaitFor>, KernelError> {
    let sql = format!(
        "SELECT e.call_node_id, {} FROM exec e WHERE e.run_id = ?1 AND e.state = 'awaiting'
         ORDER BY e.call_node_id",
        crate::kernel::QUESTION
    );
    let mut edges = conn
        .prepare_cached(&sql)?
        .query_map([run], |row| {
            Ok(WaitFor {
                kind: if row.get(1)? {
                    WaitKind::Question
                } else {
                    WaitKind::Approval
                },
                target: None,
                request_id: Some(row.get(0)?),
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let sql = format!(
        "{LINKS} SELECT c.branch_id FROM links JOIN run c ON c.id = child
         WHERE parent = ?2 ORDER BY child"
    );
    let joins = conn
        .prepare_cached(&sql)?
        .query_map(params![session, run], |row| {
            Ok(WaitFor {
                kind: WaitKind::Join,
                target: Some(row.get(0)?),
                request_id: None,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    edges.extend(joins);
    Ok(edges)
}

struct Child {
    addr: SessionAddr,
    start: RunStart,
    join: i64,
}

fn spawn(
    kernel: &SessionKernel,
    addr: &SessionAddr,
    parent: &RunStart,
    child: SessionAddr,
    prompt: String,
    cancel: &watch::Receiver<bool>,
) -> Result<Option<(Child, Vec<Envelope>)>, KernelError> {
    kernel.write(|tx| {
        // A member keeps one line of work. Only the lead starts another member.
        crate::kernel::team::admit_write(tx, parent.session_id)?;
        if *cancel.borrow() || !owns_head(tx, kernel.owner(), addr, parent)? {
            return Ok(None);
        }
        let mut envs = Vec::new();
        let meta = json!({"subtask_branch": child.branch});
        let marker = (NodeKind::Config, None, None, None, String::new(), Some(meta));
        let (ids, fenced) = append_chain(tx, addr, parent, vec![marker], &[], &mut envs)?;
        if fenced || tx.execute(
            "UPDATE run SET status = 'parked' WHERE id = ?1 AND status = 'running'",
            [parent.run_id],
        )? != 1 {
            return Err(KernelError::Stale("parent no longer running".to_owned()));
        }
        let join = ids[0];
        envs.push(tree::log(tx, parent.session_id, None, addr, Some(parent.run_id),
            run_state(addr, parent.run_id, parent.epoch, "parked", parent.turn_key.as_deref()))?);
        tx.execute(
            "INSERT INTO branch (session_id, id, name, head_node_id, rev, updated_ms)
             VALUES (?1, ?2, 'Subtask ' || ?2, ?3, 0, ?4)",
            params![parent.session_id, child.branch, join, db::now_ms()],
        )?;
        tx.execute(
            "INSERT INTO run (session_id, branch_id, owner, epoch, tail_node_id, status, started_ms, updated_ms, lock_protocol)
             VALUES (?1, ?2, ?3, 1, ?4, 'running', ?5, ?5, ?6)",
            params![parent.session_id, child.branch, kernel.owner(), join, db::now_ms(), db::WRITE_LOCK_PROTOCOL],
        )?;
        // Inherit guards under the attachment lock. Publishing them on the
        // branch would also restrict a new turn while this one drains.
        let mut inherited_guards = parent.inherited_guards.clone();
        inherited_guards.extend(kernel.inner.registry
            .pin_for_workspace(addr, &parent.workspace, &Default::default()).session_guards());
        let start = RunStart {
            run_id: tx.last_insert_rowid(),
            epoch: 1,
            session_id: parent.session_id,
            turn_key: None,
            workspace: parent.workspace.clone(),
            selection: parent.selection.clone(),
            capabilities: parent.capabilities.for_subtask(),
            caller_env: parent.caller_env.clone(),
            inherited_guards,
            max_model_calls: None,
        };
        let input = (NodeKind::Inject, None, None, None, prompt, None);
        append_chain(tx, &child, &start, vec![input], &[], &mut envs)?;
        envs.push(tree::log(tx, start.session_id, None, &child, Some(start.run_id),
            run_state(&child, start.run_id, start.epoch, "running", start.turn_key.as_deref()))?);
        Ok(Some((Child { addr: child, start, join }, envs)))
    })
}

impl Child {
    /// A move in another process has no local cancellation sender. Subscribe
    /// from the start of this fresh branch so a move before subscribe is visible.
    /// A direct move lets active tools finish. The driver wakes approval and
    /// display waits on a fence. Only a parent move cancels the whole subtree.
    async fn watch_head(
        child_addr: &SessionAddr,
        child_run: i64,
        kernel: &SessionKernel,
        addr: &SessionAddr,
        parent: &RunStart,
    ) -> Result<(), KernelError> {
        let mut events = kernel.subscribe(child_addr, Cursor::After(0))?;
        while let Some(env) = events.next().await {
            if env.run != Some(child_run) {
                continue;
            }
            if let ServerEvent::RunState { phase, .. } = env.ev
                && (phase == RunPhase::Interrupted
                    || phase == RunPhase::Fenced && !kernel.owns_run(addr, parent)?)
            {
                break;
            }
        }
        Ok(())
    }

    /// Only the owner of the exact parked tail may consume this result.
    /// Read from the completed run, never from a later prompt on its branch.
    fn settle(
        &self,
        kernel: &SessionKernel,
        addr: &SessionAddr,
        parent: &RunStart,
        cancel: &watch::Receiver<bool>,
    ) -> Result<Option<End>, KernelError> {
        let (end, envs) = kernel.write(|tx| {
            if !owns_head(tx, kernel.owner(), addr, parent)? {
                return Ok((Some(End::Fenced), vec![]));
            }
            if *cancel.borrow() {
                return Ok((Some(End::Cancelled), vec![]));
            }
            let (status, tail): (String, i64) = tx.query_row(
                "SELECT status, tail_node_id FROM run
                 WHERE id = ?1 AND owner = ?2 AND epoch = ?3 AND session_id = ?4 AND branch_id = ?5",
                params![self.start.run_id, kernel.owner(), self.start.epoch, parent.session_id, self.addr.branch],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?;
            match status.as_str() {
                "done" => {}
                "interrupted" => return Ok((Some(End::Fenced), vec![])),
                "aborted" => return Ok((Some(End::Cancelled), vec![])),
                _ => return Err(KernelError::Rejected {
                    code: "subtask_failed",
                    message: "child run did not finish successfully",
                }),
            }
            if tx.execute(
                "UPDATE run SET status = 'running' WHERE id = ?1 AND status = 'parked' AND tail_node_id = ?2",
                params![parent.run_id, self.join],
            )? != 1 {
                return Ok((Some(End::Fenced), vec![]));
            }
            // A hook may have appended private state after the final response.
            // Never project those nodes, the task instruction or prior turns.
            let mut cursor = tail;
            let text = loop {
                let node = tree::node(tx, &addr.session, cursor)?;
                if matches!(node.kind, NodeKind::Assistant | NodeKind::ToolResult)
                    || node.kind == NodeKind::Inject
                        && node.meta.as_ref().is_some_and(|m| m.get("subtask_branch").is_some())
                {
                    break node.body;
                }
                let Some(previous) = node.parent_id.filter(|id| *id > self.join) else {
                    break String::new();
                };
                cursor = previous;
            };
            let body = format!("Subtask {} completed.\n{text}", self.addr.branch);
            let meta = json!({"subtask_branch": self.addr.branch, "status": status});
            let result = (NodeKind::Inject, None, None, None, body, Some(meta));
            let mut envs = Vec::new();
            let (_, fenced) = append_chain(tx, addr, parent, vec![result], &[], &mut envs)?;
            if fenced {
                return Err(KernelError::Stale("parent moved during subtask settlement".to_owned()));
            }
            envs.push(tree::log(tx, parent.session_id, None, addr, Some(parent.run_id),
                run_state(addr, parent.run_id, parent.epoch, "running", parent.turn_key.as_deref()))?);
            Ok((None, envs))
        })?;
        kernel.emit(envs);
        Ok(end)
    }
}

pub(super) async fn run(
    kernel: &SessionKernel,
    addr: &SessionAddr,
    start: &RunStart,
    cancel: &mut watch::Receiver<bool>,
    principal: &Principal,
    driver: &mut Driver,
    prompt: String,
) -> Result<Option<End>, KernelError> {
    let child_addr = SessionAddr {
        session: addr.session.clone(),
        branch: new_branch_id(),
    };
    // A child is part of the same turn. All active tools see cancellation at
    // once, including an approval racing a cancel on the parent.
    let stop = lock(&kernel.inner.live)
        .get(&start.run_id)
        .cloned()
        .ok_or_else(|| KernelError::Stale("parent driver has stopped".to_owned()))?;
    let Some((mut child, envs)) = spawn(kernel, addr, start, child_addr, prompt, cancel)? else {
        return Ok(Some(if *cancel.borrow() {
            End::Cancelled
        } else {
            End::Fenced
        }));
    };
    lock(&kernel.inner.live).insert(child.start.run_id, stop.clone());
    kernel.emit(envs);
    let outcome = async {
        let mut child_driver = pin_driver(
            &kernel,
            &child.addr,
            &child.start,
            Some(driver.child_budget()),
        )
        .await?;
        let child_run = child.start.run_id;
        let mut child_loop = Box::pin(step_loop(
            &kernel,
            &child.addr,
            &mut child.start,
            cancel,
            principal.child(child_run),
            &mut child_driver,
        ));
        tokio::select! {
            result = &mut child_loop => result,
            moved = Child::watch_head(&child.addr, child_run, &kernel, addr, start) => {
                let _ = stop.send(true);
                let result = child_loop.await;
                moved?;
                result
            }
        }
    }
    .await;
    let outcome = match outcome {
        Ok(End::Cancelled) if !kernel.owns_run(&child.addr, &child.start)? => Ok(End::Fenced),
        other => other,
    };
    let failure = outcome.as_ref().err().map(KernelError::code);
    finish_drive(&kernel, &child.addr, &child.start, outcome).await;
    if let Some(code) = failure {
        return Err(KernelError::Rejected {
            code,
            message: "subtask failed",
        });
    }
    child.settle(&kernel, addr, start, cancel)
}

impl SessionKernel {
    /// Sum only the descendant generations of this turn. A branch's latest
    /// context usage continues to describe its own last model call.
    pub(crate) fn subtask_usage(&self, addr: &SessionAddr, run: i64) -> Result<Usage, KernelError> {
        self.with_db(|conn| {
            let session = tree::session(conn, &addr.session)?;
            usage(conn, session.id, &addr.branch, run)
        })
    }
}

fn usage(conn: &Connection, session: i64, branch: &str, run: i64) -> Result<Usage, KernelError> {
    // Use the original run of each fresh branch, even after its epoch changes.
    let mut stmt = conn.prepare_cached(
        "WITH RECURSIVE family(id, branch, owner) AS (
            SELECT id, branch_id, owner FROM run
            WHERE session_id = ?1 AND branch_id = ?2 AND id = ?3
            UNION
            SELECT c.id, c.branch_id, c.owner FROM family p
            JOIN change_log m ON m.session_id = ?1 AND json_extract(m.payload_json, '$.addr.branch') = p.branch
              AND json_extract(m.payload_json, '$.run') = p.id
              AND json_extract(m.payload_json, '$.ev.type') = 'node_committed'
              AND json_extract(m.payload_json, '$.ev.node.kind') = 'config'
            JOIN run c ON c.session_id = ?1 AND c.owner = p.owner AND c.id > p.id
              AND c.branch_id = json_extract(m.payload_json, '$.ev.node.meta.subtask_branch')
              AND c.id = (SELECT MIN(id) FROM run WHERE session_id = c.session_id AND branch_id = c.branch_id)
        )
        SELECT payload_json FROM family f JOIN change_log
          ON session_id = ?1 AND json_extract(payload_json, '$.addr.branch') = f.branch
          AND json_extract(payload_json, '$.run') = f.id
        WHERE f.id != ?3 AND json_extract(payload_json, '$.ev.type') = 'usage_updated'",
    )?;
    let mut rows = stmt.query(params![session, branch, run])?;
    let mut total = Usage::default();
    while let Some(row) = rows.next()? {
        let env: Envelope = serde_json::from_str(&row.get::<_, String>(0)?)
            .map_err(|err| KernelError::Invalid(err.to_string()))?;
        if let ServerEvent::UsageUpdated {
            input_tokens,
            output_tokens,
            cache_read_tokens,
            cache_write_tokens,
            ..
        } = env.ev
        {
            for (sum, count) in [
                (&mut total.input, input_tokens),
                (&mut total.output, output_tokens),
                (&mut total.cache_read, cache_read_tokens),
                (&mut total.cache_write, cache_write_tokens),
            ] {
                if let Some(count) = count {
                    *sum = Some(sum.unwrap_or_default().saturating_add(count));
                }
            }
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_counts_each_descendant_once_and_excludes_later_turns() {
        let mut conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(db::SCHEMA).unwrap();
        let tx = conn.transaction().unwrap();
        tx.execute(
            "INSERT INTO session (id, uid, workspace_root, created_ms) VALUES (1, 's', '.', 0)",
            [],
        )
        .unwrap();
        for (id, branch, epoch, child, tokens) in [
            (1, "main", 1, Some("a"), 100),
            (2, "a", 1, Some("b"), 2),
            (3, "b", 1, None, 3),
            (4, "a", 2, None, 200),
            (5, "main", 2, Some("c"), 300),
            (6, "c", 1, None, 400),
        ] {
            let addr = SessionAddr {
                session: "s".into(),
                branch: branch.into(),
            };
            tx.execute(
                "INSERT INTO run (id, session_id, branch_id, owner, epoch, status, updated_ms)
                 VALUES (?1, 1, ?2, 'owner', ?3, 'done', 0)",
                params![id, branch, epoch],
            )
            .unwrap();
            if let Some(child) = child {
                let node = tree::insert_node(
                    &tx,
                    1,
                    tree::NewNode {
                        parent: None,
                        kind: NodeKind::Config,
                        gen_id: None,
                        call_node_id: None,
                        call_id: None,
                        body: "",
                        meta: Some(json!({"subtask_branch": child})),
                    },
                )
                .unwrap();
                let event = tree::node_event(&addr, tree::node(&tx, "s", node).unwrap());
                tree::log(&tx, 1, None, &addr, Some(id), event).unwrap();
            }
            for n in [tokens, tokens * 2] {
                tree::log(
                    &tx,
                    1,
                    None,
                    &addr,
                    Some(id),
                    ServerEvent::UsageUpdated {
                        session_uid: "s".into(),
                        branch_id: branch.into(),
                        used: n + 6,
                        size: None,
                        input_tokens: Some(n),
                        output_tokens: Some(1),
                        cache_read_tokens: Some(2),
                        cache_write_tokens: Some(3),
                        prefill_tokens: None,
                        prefill_ms: None,
                        prefill_tok_s: None,
                        decode_ms: None,
                        decode_tok_s: None,
                        session_speed: None,
                    },
                )
                .unwrap();
            }
        }
        let sum = usage(&tx, 1, "main", 1).unwrap();
        assert_eq!(
            (sum.input, sum.output, sum.cache_read, sum.cache_write),
            (Some(15), Some(4), Some(8), Some(12))
        );
        assert_eq!(usage(&tx, 1, "a", 2).unwrap().input, Some(9));
        assert_eq!(usage(&tx, 1, "a", 4).unwrap().input, None);
        assert_eq!(usage(&tx, 1, "main", 5).unwrap().input, Some(1200));
        assert_eq!(usage(&tx, 1, "main", 2).unwrap().input, None);
    }
}
