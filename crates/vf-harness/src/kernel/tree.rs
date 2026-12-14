//! Append-only node tree, branch heads and the change log.

use rusqlite::{Connection, OptionalExtension, Transaction, params};
use serde_json::Value;
use vf_harness_proto::events::{Envelope, ServerEvent};
use vf_harness_proto::tree::{BlobRef, Branch, Node, NodeKind, SessionAddr};

use super::{KernelError, UsageView, WindowSource, db};

pub(crate) struct SessionRow {
    pub id: i64,
    pub workspace_root: String,
    pub source_workspace: Option<String>,
    pub archived: bool,
}

pub(crate) fn session(conn: &Connection, uid: &str) -> Result<SessionRow, KernelError> {
    conn.query_row(
        "SELECT id, workspace_root, source_workspace, archived FROM session WHERE uid = ?1",
        [uid],
        |row| {
            Ok(SessionRow {
                id: row.get(0)?,
                workspace_root: row.get(1)?,
                source_workspace: row.get(2)?,
                archived: row.get(3)?,
            })
        },
    )
    .optional()?
    .ok_or_else(|| KernelError::NotFound(format!("session {uid}")))
}

pub(crate) struct BranchRow {
    pub head: Option<i64>,
    pub rev: u64,
}

pub(crate) fn branch(
    conn: &Connection,
    session_id: i64,
    addr: &SessionAddr,
) -> Result<BranchRow, KernelError> {
    conn.query_row(
        "SELECT head_node_id, rev FROM branch WHERE session_id = ?1 AND id = ?2",
        params![session_id, addr.branch],
        |row| {
            Ok(BranchRow {
                head: row.get(0)?,
                rev: row.get::<_, i64>(1)?.max(0) as u64,
            })
        },
    )
    .optional()?
    .ok_or_else(|| KernelError::NotFound(format!("branch {}/{}", addr.session, addr.branch)))
}

/// Summarizes session branches in display order.
pub(crate) fn branches(
    conn: &Connection,
    session: i64,
    session_uid: &str,
) -> Result<Vec<Branch>, KernelError> {
    let mut stmt = conn.prepare_cached(
        "SELECT id, name, head_node_id, rev, updated_ms FROM branch WHERE session_id = ?1
         ORDER BY (id = 'main') DESC, updated_ms DESC, id ASC",
    )?;
    let rows = stmt.query_map([session], |row| {
        Ok(Branch {
            session_uid: session_uid.to_owned(),
            id: row.get(0)?,
            name: row.get(1)?,
            head_node_id: row.get(2)?,
            rev: row.get::<_, i64>(3)?.max(0) as u64,
            updated_ms: row.get(4)?,
        })
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Where one branch stands against the path a snapshot reads.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct BranchSummary {
    pub id: String,
    pub name: String,
    /// The deepest node this branch shares with the snapshot's path. `None` when it shares
    /// none. For the snapshot's own branch it is the head.
    pub fork_node_id: Option<i64>,
    /// User prompts on the branch.
    pub turns: u64,
    /// User prompts on the branch after `fork_node_id`.
    pub ahead: u64,
    /// First line of the branch's latest user prompt.
    pub latest_prompt: Option<String>,
    pub updated_ms: i64,
}

/// Summarizes every branch against `path`, the node ids of the snapshot's branch.
pub(crate) fn branch_summaries(
    conn: &Connection,
    branches: &[Branch],
    path: &std::collections::HashSet<i64>,
) -> Result<Vec<BranchSummary>, KernelError> {
    let mut stmt = conn.prepare_cached(
        "WITH RECURSIVE up(id, parent_id, kind, body, depth) AS (
             SELECT id, parent_id, kind, body, 0 FROM node WHERE id = ?1
             UNION ALL
             SELECT n.id, n.parent_id, n.kind, n.body, up.depth + 1 FROM node n JOIN up ON n.id = up.parent_id
         )
         SELECT id, kind = 'user', CASE WHEN kind = 'user' THEN substr(body, 1, 400) END FROM up ORDER BY depth",
    )?;
    let mut out = Vec::with_capacity(branches.len());
    for branch in branches {
        let mut fork_node_id = None;
        let mut turns = 0;
        let mut ahead = 0;
        let mut latest_prompt = None;
        if let Some(head) = branch.head_node_id {
            let rows = stmt.query_map([head], |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, bool>(1)?, row.get::<_, Option<String>>(2)?))
            })?;
            for row in rows {
                let (id, user, body) = row?;
                if fork_node_id.is_none() && path.contains(&id) {
                    fork_node_id = Some(id);
                }
                if user {
                    turns += 1;
                    if fork_node_id.is_none() {
                        ahead += 1;
                    }
                    if latest_prompt.is_none() {
                        latest_prompt = body
                            .as_deref()
                            .and_then(|b| b.lines().map(str::trim).find(|l| !l.is_empty()))
                            .map(ToOwned::to_owned);
                    }
                }
            }
        }
        out.push(BranchSummary {
            id: branch.id.clone(),
            name: branch.name.clone(),
            fork_node_id,
            turns,
            ahead,
            latest_prompt,
            updated_ms: branch.updated_ms,
        });
    }
    Ok(out)
}

/// Moves a branch head only if it still points at `expected`. Returns false when someone moved it.
pub(crate) fn cas_head(
    tx: &Transaction<'_>,
    session_id: i64,
    branch_id: &str,
    expected: Option<i64>,
    new_head: i64,
) -> Result<bool, KernelError> {
    let changed = tx.execute(
        "UPDATE branch SET head_node_id = ?1, rev = rev + 1, updated_ms = ?2
         WHERE session_id = ?3 AND id = ?4 AND head_node_id IS ?5",
        params![new_head, db::now_ms(), session_id, branch_id, expected],
    )?;
    Ok(changed == 1)
}

pub(crate) struct NewNode<'a> {
    pub parent: Option<i64>,
    pub gen_id: Option<i64>,
    pub kind: NodeKind,
    pub call_node_id: Option<i64>,
    pub call_id: Option<&'a str>,
    pub body: &'a str,
    pub meta: Option<Value>,
}

pub(crate) fn insert_node(
    tx: &Transaction<'_>,
    session_id: i64,
    node: NewNode<'_>,
) -> Result<i64, KernelError> {
    let meta = node.meta.as_ref().map(Value::to_string);
    tx.execute(
        "INSERT INTO node (session_id, parent_id, gen_id, kind, call_node_id, call_id, body, meta_json, created_ms)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        params![
            session_id,
            node.parent,
            node.gen_id,
            node.kind.as_str(),
            node.call_node_id,
            node.call_id,
            node.body,
            meta,
            db::now_ms()
        ],
    )?;
    Ok(tx.last_insert_rowid())
}

const NODE_COLUMNS: &str = "n.id, n.parent_id, n.gen_id, n.kind, n.call_node_id, n.call_id, n.body, n.meta_json, n.created_ms";

fn node_from_row(row: &rusqlite::Row<'_>, session_uid: &str) -> rusqlite::Result<Node> {
    let kind: String = row.get(3)?;
    let meta: Option<String> = row.get(7)?;
    Ok(Node {
        id: row.get(0)?,
        session_uid: session_uid.to_owned(),
        parent_id: row.get(1)?,
        gen_id: row.get(2)?,
        kind: NodeKind::parse(&kind).unwrap_or(NodeKind::System),
        call_node_id: row.get(4)?,
        call_id: row.get(5)?,
        body: row.get(6)?,
        meta: meta.and_then(|m| serde_json::from_str(&m).ok()),
        blobs: Vec::new(),
        created_ms: row.get(8)?,
    })
}

fn attach_blobs(conn: &Connection, node: &mut Node) -> Result<(), KernelError> {
    // Content stored before sizes were kept has none.
    let mut stmt = conn.prepare_cached(
        "SELECT b.slot, b.recipe_hash, b.content_hash, b.mime, b.byte_len, s.width, s.height
         FROM node_blob b LEFT JOIN blob_image_size s ON s.content_hash = b.content_hash
         WHERE b.node_id = ?1 ORDER BY b.slot",
    )?;
    let rows = stmt.query_map([node.id], |row| {
        let size = |index| -> rusqlite::Result<Option<u32>> {
            Ok(row
                .get::<_, Option<i64>>(index)?
                .and_then(|value| u32::try_from(value).ok()))
        };
        Ok(BlobRef {
            slot: row.get(0)?,
            recipe_hash: hex(&row.get::<_, Vec<u8>>(1)?),
            content_hash: hex(&row.get::<_, Vec<u8>>(2)?),
            mime: row.get(3)?,
            byte_len: row.get::<_, i64>(4)?.max(0) as u64,
            image_size: size(5)?
                .zip(size(6)?)
                .map(|(width, height)| [width, height]),
        })
    })?;
    for blob in rows {
        node.blobs.push(blob?);
    }
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub(crate) fn node(conn: &Connection, session_uid: &str, id: i64) -> Result<Node, KernelError> {
    let sql = format!(
        "SELECT {NODE_COLUMNS} FROM node n JOIN session s ON s.id = n.session_id WHERE n.id = ?1 AND s.uid = ?2"
    );
    let mut node = conn
        .query_row(&sql, params![id, session_uid], |row| {
            node_from_row(row, session_uid)
        })
        .optional()?
        .ok_or_else(|| KernelError::NotFound(format!("node {id} in session {session_uid}")))?;
    attach_blobs(conn, &mut node)?;
    Ok(node)
}

/// Every node from the root to `head`, in tree order.
pub(crate) fn path(
    conn: &Connection,
    session_uid: &str,
    head: Option<i64>,
) -> Result<Vec<Node>, KernelError> {
    let Some(head) = head else {
        return Ok(Vec::new());
    };
    let sql = format!(
        "WITH RECURSIVE up(id) AS (
             SELECT ?1
             UNION ALL SELECT node.parent_id FROM node JOIN up ON node.id = up.id WHERE node.parent_id IS NOT NULL
         )
         SELECT {NODE_COLUMNS} FROM node n JOIN up ON n.id = up.id ORDER BY n.id"
    );
    let mut stmt = conn.prepare_cached(&sql)?;
    let mut nodes = stmt
        .query_map([head], |row| node_from_row(row, session_uid))?
        .collect::<rusqlite::Result<Vec<Node>>>()?;
    for node in &mut nodes {
        attach_blobs(conn, node)?;
    }
    Ok(nodes)
}

/// The latest successful plan receipt on the path to `head`. A clear masks older plans.
pub(super) fn branch_plan(
    conn: &Connection,
    head: Option<i64>,
) -> Result<Option<vf_harness_proto::plan::PlanSnapshot>, KernelError> {
    let Some(head) = head else {
        return Ok(None);
    };
    let plan: Option<String> = conn
        .prepare_cached(
            "WITH RECURSIVE up(id, parent_id) AS (
                 SELECT id, parent_id FROM node WHERE id = ?1
                 UNION ALL
                 SELECT n.id, n.parent_id FROM node n JOIN up ON n.id = up.parent_id
             )
             SELECT n.meta_json -> '$.plan' FROM up JOIN node n ON n.id = up.id
             WHERE n.kind = 'tool_result' AND json_valid(n.meta_json)
                 AND json_extract(n.meta_json, '$.tool') = ?2
                 AND json_type(n.meta_json, '$.is_error') IS NOT 'true'
                 AND json_type(n.meta_json, '$.plan') IS NOT NULL
             ORDER BY n.id DESC LIMIT 1",
        )?
        .query_row(
            params![head, crate::builtin::plan_tools::UPDATE_PLAN],
            |row| row.get(0),
        )
        .optional()?;
    Ok(plan
        .and_then(|plan| serde_json::from_str::<vf_harness_proto::plan::PlanSnapshot>(&plan).ok())
        .filter(|plan| !plan.items.is_empty() || plan.title.is_some() || plan.summary.is_some()))
}

/// A ready plan stays pending on the branch that made it until the next user message.
pub(super) fn branch_has_pending_plan(
    conn: &Connection,
    branch_id: &str,
    head: Option<i64>,
) -> Result<bool, KernelError> {
    let Some(head) = head else {
        return Ok(false);
    };
    let Some(plan) = branch_plan(conn, Some(head))?
        .filter(|plan| plan.ready_to_implement && plan.branch_id == branch_id)
    else {
        return Ok(false);
    };
    let path = path_kinds(conn, head)?;
    Ok(path
        .binary_search_by_key(&plan.updated_node_id, |(id, _)| *id)
        .is_ok_and(|receipt| {
            path[receipt + 1..]
                .iter()
                .all(|(_, kind)| *kind != NodeKind::User)
        }))
}

/// Ids and kinds of every node from the root to `head`, oldest first. It reads no node body.
pub(crate) fn path_kinds(
    conn: &Connection,
    head: i64,
) -> Result<Vec<(i64, NodeKind)>, KernelError> {
    let mut stmt = conn.prepare_cached(
        "WITH RECURSIVE up(id) AS (
             SELECT ?1
             UNION ALL SELECT node.parent_id FROM node JOIN up ON node.id = up.id WHERE node.parent_id IS NOT NULL
         )
         SELECT n.id, n.kind FROM node n JOIN up ON n.id = up.id ORDER BY n.id",
    )?;
    let rows = stmt.query_map([head], |row| {
        let kind: String = row.get(1)?;
        Ok((
            row.get(0)?,
            NodeKind::parse(&kind).unwrap_or(NodeKind::System),
        ))
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Materialize only the text edits and covered history on this path. Keep the
/// original nodes and their attachments available when a branch moves back.
pub(super) fn model_path(
    conn: &Connection,
    addr: &SessionAddr,
    head: Option<i64>,
) -> Result<Vec<Node>, KernelError> {
    let mut nodes = path(conn, &addr.session, head)?;
    if let Some(index) = nodes.iter().rposition(|node| {
        node.kind == NodeKind::Compaction
            && node.parent_id.is_some()
            && node
                .meta
                .as_ref()
                .and_then(|meta| meta["covered_through"].as_i64())
                == node.parent_id
    }) {
        nodes.drain(..index);
    }
    for index in 0..nodes.len() {
        if nodes[index].kind == NodeKind::Override
            && let Some(target) = nodes[index]
                .meta
                .as_ref()
                .and_then(|m| m["target"].as_i64())
            && let Ok(old) = nodes[..index].binary_search_by_key(&target, |n| n.id)
            && nodes[old].kind == NodeKind::User
        {
            nodes[old].body = nodes[index].body.clone();
        }
    }
    Ok(nodes)
}

/// Archive metadata supplies historical uncertainty only. It never grants
/// authority to resolve an execution in the live ledger.
pub(super) fn unsettled_state<'a>(call: &Node, live: Option<&'a str>) -> Option<&'a str> {
    live.or_else(|| archived_unknown(call).then_some("unknown"))
}

pub(super) fn archived_unknown(call: &Node) -> bool {
    call.kind == NodeKind::ToolCall
        && call
            .meta
            .as_ref()
            .is_some_and(|m| m["archived_exec"]["state"] == "unknown")
}

/// `(call_node_id, call_id, exec state)` of a tool call without a result.
pub(crate) type Dangling = (i64, Option<String>, Option<String>);

/// Tool calls on `path` that have no result on `path`, with their exec state.
pub(crate) fn dangling_calls(
    conn: &Connection,
    path: &[Node],
) -> Result<Vec<Dangling>, KernelError> {
    let answered: Vec<i64> = path
        .iter()
        .filter(|n| matches!(n.kind, NodeKind::ToolResult | NodeKind::SkippedToolResult))
        .filter_map(|n| n.call_node_id)
        .collect();
    let mut out = Vec::new();
    for call in path
        .iter()
        .filter(|n| n.kind == NodeKind::ToolCall && !answered.contains(&n.id))
    {
        let state: Option<String> = conn
            .query_row(
                "SELECT state FROM exec WHERE call_node_id = ?1",
                [call.id],
                |row| row.get(0),
            )
            .optional()?;
        let state = unsettled_state(call, state.as_deref()).map(str::to_owned);
        out.push((call.id, call.call_id.clone(), state));
    }
    Ok(out)
}

/// Claims `op_id` for one command request in `tx`. A retry of the same request returns the
/// first event it logged. Another request under a used op id is a conflict, so it never gets the
/// old receipt in place of running. The claim rolls back with `tx` when the command fails.
pub(crate) fn claim_op(
    tx: &Transaction<'_>,
    session_id: i64,
    op_id: &str,
    fingerprint: &str,
) -> Result<Option<Envelope>, KernelError> {
    let existing = find_op(tx, session_id, op_id, fingerprint)?;
    if existing.is_none() {
        tx.execute(
            "INSERT OR REPLACE INTO op_receipt (session_id, op_id, fingerprint) VALUES (?1, ?2, ?3)",
            params![session_id, op_id, fingerprint],
        )?;
    }
    Ok(existing)
}

pub(crate) fn find_op(
    conn: &Connection,
    session_id: i64,
    op_id: &str,
    fingerprint: &str,
) -> Result<Option<Envelope>, KernelError> {
    let row: Option<(i64, String, Option<String>)> = conn
        .query_row(
            "SELECT c.seq, c.payload_json, r.fingerprint FROM change_log c
             LEFT JOIN op_receipt r ON r.session_id = c.session_id AND r.op_id = c.op_id
             WHERE c.session_id = ?1 AND c.op_id = ?2",
            params![session_id, op_id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()?;
    match row {
        Some((seq, payload, stored)) if stored.as_deref() == Some(fingerprint) => {
            envelope(seq, &payload).map(Some)
        }
        Some(_) => Err(KernelError::Conflict(format!(
            "op {op_id} was used with a different request"
        ))),
        None => {
            let action: Option<(String, String, Option<String>)> = conn
                .query_row(
                    "SELECT fingerprint, state, error FROM host_action_pending
                 WHERE session_id = ?1 AND op_id = ?2",
                    params![session_id, op_id],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )
                .optional()?;
            let Some((stored, state, error)) = action else {
                return Ok(None);
            };
            if stored != fingerprint {
                return Err(KernelError::Conflict(format!(
                    "op {op_id} was used with a different request"
                )));
            }
            Err(match (state.as_str(), error) {
                ("pending", _) => KernelError::Busy(format!("op {op_id} is still running")),
                ("unknown", _) => KernelError::Rejected {
                    code: "host_action_unknown",
                    message: "the host process exited before recording the action result",
                },
                ("failed", Some(error)) => KernelError::HostActionFailed(error),
                _ => KernelError::Invalid("invalid stored host action state".to_owned()),
            })
        }
    }
}

fn envelope(seq: i64, payload: &str) -> Result<Envelope, KernelError> {
    let mut env: Envelope =
        serde_json::from_str(payload).map_err(|e| KernelError::Invalid(e.to_string()))?;
    env.seq = Some(seq.max(0) as u64);
    Ok(env)
}

/// Appends a durable event. `op_id` is the command key for the first event of a command and a
/// fresh key otherwise.
pub(crate) fn log(
    tx: &Transaction<'_>,
    session_id: i64,
    op_id: Option<&str>,
    addr: &SessionAddr,
    run: Option<i64>,
    ev: ServerEvent,
) -> Result<Envelope, KernelError> {
    let mut env = Envelope {
        addr: addr.clone(),
        run,
        seq: None,
        ev,
    };
    let payload = serde_json::to_string(&env).map_err(|e| KernelError::Invalid(e.to_string()))?;
    let key = match op_id {
        Some(op) => op.to_owned(),
        None => format!("ev:{}", uuid::Uuid::new_v4().simple()),
    };
    tx.execute(
        "INSERT INTO change_log (session_id, op_id, payload_json) VALUES (?1, ?2, ?3)",
        params![session_id, key, payload],
    )?;
    env.seq = Some(tx.last_insert_rowid().max(0) as u64);
    Ok(env)
}

const REPLAY: &str = "SELECT seq, payload_json FROM change_log
     WHERE session_id = ?1 AND json_extract(payload_json, '$.addr.branch') = ?2 AND seq > ?3 AND seq <= ?4
     ORDER BY seq";

/// A bare `MAX` lets SQLite read one index entry instead of the whole branch.
const LAST_SEQ: &str = "SELECT MAX(seq) FROM change_log
     WHERE session_id = ?1 AND json_extract(payload_json, '$.addr.branch') = ?2";

/// Durable events of one branch after `after`, oldest first. The filter runs in SQL on
/// `idx_change_log_branch`, so a branch never reads the log of its siblings or its own history.
pub(crate) fn replay(
    conn: &Connection,
    session_id: i64,
    branch: &str,
    after: u64,
) -> Result<Vec<Envelope>, KernelError> {
    replay_until(conn, session_id, branch, after, u64::MAX)
}

pub(crate) fn replay_until(
    conn: &Connection,
    session_id: i64,
    branch: &str,
    after: u64,
    until: u64,
) -> Result<Vec<Envelope>, KernelError> {
    let mut stmt = conn.prepare_cached(REPLAY)?;
    let rows = stmt.query_map(
        params![
            session_id,
            branch,
            i64::try_from(after).unwrap_or(i64::MAX),
            i64::try_from(until).unwrap_or(i64::MAX)
        ],
        |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)),
    )?;
    let mut out = Vec::new();
    for row in rows {
        let (seq, payload) = row?;
        out.push(envelope(seq, &payload)?);
    }
    Ok(out)
}

/// Sequence of the latest durable event of one branch, or 0.
pub(crate) fn last_seq(
    conn: &Connection,
    session_id: i64,
    branch: &str,
) -> Result<u64, KernelError> {
    let seq: Option<i64> =
        conn.query_row(LAST_SEQ, params![session_id, branch], |row| row.get(0))?;
    Ok(seq.unwrap_or(0).max(0) as u64)
}

pub(crate) fn last_draft_boundary(
    conn: &Connection,
    session_id: i64,
    branch: &str,
    at: u64,
) -> Result<u64, KernelError> {
    let seq: Option<i64> = conn.query_row(
        "SELECT MAX(seq) FROM change_log WHERE session_id = ?1
         AND json_extract(payload_json, '$.addr.branch') = ?2 AND seq <= ?3
         AND (
             (json_extract(payload_json, '$.ev.type') = 'node_committed'
              AND json_extract(payload_json, '$.ev.node.kind') IN ('reasoning', 'assistant', 'tool_call'))
             OR (json_extract(payload_json, '$.ev.type') = 'run_state'
                 AND json_extract(payload_json, '$.ev.phase') IN ('done', 'aborted', 'interrupted', 'failed', 'fenced'))
         )",
        params![session_id, branch, i64::try_from(at).unwrap_or(i64::MAX)],
        |row| row.get(0),
    )?;
    Ok(seq.unwrap_or(0).max(0) as u64)
}

pub(crate) fn latest_usage(
    conn: &Connection,
    session_id: i64,
    branch: &str,
) -> Result<Option<UsageView>, KernelError> {
    let raw = conn
        .query_row(
            "SELECT payload_json FROM change_log WHERE session_id = ?1
         AND json_extract(payload_json, '$.addr.branch') = ?2
         AND json_extract(payload_json, '$.ev.type') = 'usage_updated'
         ORDER BY seq DESC LIMIT 1",
            params![session_id, branch],
            |row| row.get::<_, String>(0),
        )
        .optional()?;
    let Some(raw) = raw else { return Ok(None) };
    let ServerEvent::UsageUpdated {
        used,
        input_tokens,
        output_tokens,
        cache_read_tokens,
        cache_write_tokens,
        prefill_tokens,
        prefill_ms,
        prefill_tok_s,
        decode_ms,
        decode_tok_s,
        ..
    } = envelope(0, &raw)?.ev
    else {
        return Err(KernelError::Invalid(
            "invalid stored usage update".to_owned(),
        ));
    };
    Ok(Some(UsageView {
        used,
        size: None,
        window_source: WindowSource::Unknown,
        input_tokens,
        output_tokens,
        cache_read_tokens,
        cache_write_tokens,
        prefill_tokens,
        prefill_ms,
        prefill_tok_s,
        decode_ms,
        decode_tok_s,
    }))
}

/// A usage event follows its generation's node events in the same commit.
pub(super) fn usage_model(
    conn: &Connection,
    session_id: i64,
    branch: &str,
    run: i64,
    seq: u64,
) -> Result<Option<String>, KernelError> {
    let mut stmt = conn.prepare_cached(
        "SELECT model FROM generation WHERE session_id = ?1 AND id = (
             SELECT json_extract(payload_json, '$.ev.node.gen_id') FROM change_log
             WHERE session_id = ?1 AND json_extract(payload_json, '$.addr.branch') = ?2
                 AND json_extract(payload_json, '$.run') = ?3 AND seq < ?4
                 AND json_extract(payload_json, '$.ev.type') = 'node_committed'
                 AND json_type(payload_json, '$.ev.node.gen_id') = 'integer'
             ORDER BY seq DESC LIMIT 1
         )",
    )?;
    Ok(stmt
        .query_row(
            params![session_id, branch, run, i64::try_from(seq).unwrap_or(i64::MAX)],
            |row| row.get(0),
        )
        .optional()?)
}

pub(crate) fn node_event(addr: &SessionAddr, node: Node) -> ServerEvent {
    ServerEvent::NodeCommitted {
        session_uid: addr.session.clone(),
        branch_id: addr.branch.clone(),
        node,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn branch_replay_and_last_seq_read_the_branch_index_only() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(db::SCHEMA).unwrap();
        for sql in [REPLAY, LAST_SEQ] {
            let mut stmt = conn.prepare(&format!("EXPLAIN QUERY PLAN {sql}")).unwrap();
            let unbound = std::iter::repeat_n(0, stmt.parameter_count());
            let plan: Vec<String> = stmt
                .query_map(rusqlite::params_from_iter(unbound), |row| {
                    row.get::<_, String>(3)
                })
                .unwrap()
                .collect::<rusqlite::Result<_>>()
                .unwrap();
            let plan = plan.join("\n");
            assert!(plan.contains("idx_change_log_branch"), "{sql}\n{plan}");
            assert!(!plan.contains("SCAN"), "{sql}\n{plan}");
        }
    }
}
