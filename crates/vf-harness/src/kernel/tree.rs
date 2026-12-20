//! Append-only node tree, branch heads and the change log.

use std::collections::{BTreeMap, HashMap, HashSet};

use rusqlite::{Connection, OptionalExtension, Transaction, params};
use serde_json::{Value, json};
use vf_harness_proto::events::{Envelope, ServerEvent};
use vf_harness_proto::rollback::FileRollbackDiffLine;
use vf_harness_proto::session::{BranchSummary, SpeedTotals};
use vf_harness_proto::tree::{
    BlobRef, Branch, Node, NodeKind, SNAPSHOT_TOOL_RESULT_PREVIEW_BYTES, SessionAddr,
    SessionTreeView, SiblingTurnRef, TURN_DETAIL_RAW_OUTPUT_LIMIT_BYTES, ToolApprovalSource,
    TreeItemSkeleton, TreeNavigatePlacement, TreeNavigatePreview, TreeTurnNode, TurnDetailView,
    TurnFileDiff, TurnSiblingsUpdate, TurnStepDetail, TurnStepFileRef, TurnStepTelemetry,
    TurnSummary, TurnToolCallDetail,
};
use vf_harness_proto::workspace::{GitDiffHunk, GitDiffLine, GitFileDiff, GitFileStatus, GitLineKind};

use super::{KernelError, MODEL_SELECTION_SOURCE, UsageView, WindowSource, blob, db, rollback};

pub(crate) struct SessionRow {
    pub id: i64,
    pub workspace_root: String,
    pub source_workspace: Option<String>,
    pub archived: bool,
    pub approval_mode: Option<String>,
}

pub(crate) fn session(conn: &Connection, uid: &str) -> Result<SessionRow, KernelError> {
    conn.query_row(
        "SELECT id, workspace_root, source_workspace, archived, permission_mode FROM session WHERE uid = ?1",
        [uid],
        |row| {
            Ok(SessionRow {
                id: row.get(0)?,
                workspace_root: row.get(1)?,
                source_workspace: row.get(2)?,
                archived: row.get(3)?,
                approval_mode: row.get(4)?,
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
        body_bytes: None,
        body_truncated: false,
        meta: meta.and_then(|m| serde_json::from_str(&m).ok()),
        blobs: Vec::new(),
        created_ms: row.get(8)?,
    })
}

fn attach_blobs(conn: &Connection, node: &mut Node, include_model_only: bool) -> Result<(), KernelError> {
    // Content stored before sizes were kept has none.
    let mut stmt = conn.prepare_cached(
        "SELECT b.slot, b.recipe_hash, b.content_hash, b.mime, b.byte_len, s.width, s.height, b.audience
         FROM node_blob b LEFT JOIN blob_image_size s ON s.content_hash = b.content_hash
         WHERE b.node_id = ?1 AND (?2 OR b.audience != 'model_only') ORDER BY b.slot",
    )?;
    let rows = stmt.query_map(params![node.id, include_model_only], |row| {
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
            audience: match row.get::<_, String>(7)?.as_str() {
                "user_only" => Some(vf_harness_proto::tree::AttachmentAudience::UserOnly),
                "model_only" => Some(vf_harness_proto::tree::AttachmentAudience::ModelOnly),
                _ => None,
            },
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
    node_with_audiences(conn, session_uid, id, false)
}

pub(super) fn node_with_audiences(conn: &Connection, session_uid: &str, id: i64, include_model_only: bool) -> Result<Node, KernelError> {
    let sql = format!(
        "SELECT {NODE_COLUMNS} FROM node n JOIN session s ON s.id = n.session_id WHERE n.id = ?1 AND s.uid = ?2"
    );
    let mut node = conn
        .query_row(&sql, params![id, session_uid], |row| {
            node_from_row(row, session_uid)
        })
        .optional()?
        .ok_or_else(|| KernelError::NotFound(format!("node {id} in session {session_uid}")))?;
    attach_blobs(conn, &mut node, include_model_only)?;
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
        attach_blobs(conn, node, false)?;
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
    let seq = tx.last_insert_rowid();
    env.seq = Some(seq.max(0) as u64);
    if let ServerEvent::TreeUpdated { tree_rev: rev @ 0, .. } = &mut env.ev {
        *rev = seq.max(0) as u64;
        tx.execute(
            "UPDATE change_log SET payload_json = json_set(payload_json, '$.ev.tree_rev', ?1) WHERE seq = ?1",
            [seq],
        )?;
    }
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
        window_source: Some(WindowSource::Unknown),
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

pub(crate) fn node_event(addr: &SessionAddr, mut node: Node) -> ServerEvent {
    truncate_tool_result_node(&mut node);
    ServerEvent::NodeCommitted {
        session_uid: addr.session.clone(),
        branch_id: addr.branch.clone(),
        node,
    }
}

fn truncate_tool_result_node(node: &mut Node) {
    if node.kind == NodeKind::ToolResult && node.body.len() > SNAPSHOT_TOOL_RESULT_PREVIEW_BYTES {
        let full_bytes = node.body.len() as u64;
        let end = node.body.floor_char_boundary(SNAPSHOT_TOOL_RESULT_PREVIEW_BYTES);
        node.body.truncate(end);
        node.body_bytes = Some(full_bytes);
        node.body_truncated = true;
    }
}

/// Reads the full untruncated `node.body` directly from SQLite for `GET /v1/sessions/{s}/nodes/{id}/raw`.
pub(crate) fn node_raw_body(
    conn: &Connection,
    session_uid: &str,
    id: i64,
) -> Result<String, KernelError> {
    conn.query_row(
        "SELECT n.body FROM node n JOIN session s ON s.id = n.session_id
         WHERE n.id = ?1 AND s.uid = ?2",
        params![id, session_uid],
        |row| row.get(0),
    )
    .optional()?
    .ok_or_else(|| KernelError::NotFound(format!("node {id} in session {session_uid}")))
}

/// Maximum character length of a bookmark label.
pub(crate) const MAX_LABEL_CHARS: usize = 64;
/// Default and maximum number of turn nodes returned by `GET /v1/sessions/{s}/tree`.
pub(crate) const MAX_TREE_NODES: usize = 500;
const PROMPT_PREVIEW_CHARS: usize = 120;
const REPLY_PREVIEW_CHARS: usize = 160;
use vf_harness_proto::limits::MAX_DIFF_PAYLOAD_BYTES as MAX_DIFF_BYTES;

/// Whether a node is a single-agent `session_send` `NodeKind::Inject` (excluding team mail).
pub(crate) fn is_solo_session_send(kind: NodeKind, meta: Option<&Value>) -> bool {
    kind == NodeKind::Inject
        && meta.is_some_and(|m| {
            m.get("from_session").is_some_and(Value::is_string)
                && !m.get("message").is_some_and(|v| !v.is_string())
        })
}

/// Formats a single-line XML-free preview for a solo `session_send` `NodeKind::Inject` node.
pub(crate) fn session_send_preview(meta: Option<&Value>) -> String {
    let title = meta
        .and_then(|m| m.get("from_title"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .unwrap_or("another session");
    let first = meta
        .and_then(|m| m.get("message"))
        .and_then(Value::as_str)
        .and_then(|s| s.lines().map(str::trim).find(|l| !l.is_empty()))
        .unwrap_or("");
    let raw = if first.is_empty() {
        format!("From {title}")
    } else {
        format!("From {title}  {first}")
    };
    preview_line(&raw, PROMPT_PREVIEW_CHARS)
}

/// Formats an XML-free detail prompt for a solo `session_send` `NodeKind::Inject` node.
pub(crate) fn session_send_detail(meta: Option<&Value>) -> String {
    let title = meta
        .and_then(|m| m.get("from_title"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .unwrap_or("another session");
    let plain = meta
        .and_then(|m| m.get("message"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if plain.is_empty() {
        format!("From {title}")
    } else {
        format!("From {title}\n{plain}")
    }
}

/// Whether a node is an adopted team mail `NodeKind::Inject`.
pub(crate) fn is_team_mail_inject(kind: NodeKind, meta: Option<&Value>) -> bool {
    kind == NodeKind::Inject
        && meta.is_some_and(|m| m["message"].is_i64() && m.get("from").is_some_and(|v| !v.is_null()))
}

/// Whether a node opens a new turn (excluding mid-run steering and job wakeups).
pub(crate) fn is_turn_start(kind: NodeKind, meta: Option<&Value>) -> bool {
    (kind == NodeKind::User
        && !meta.is_some_and(|m| m["steered"] == true || m.get("job_wake").is_some()))
        || is_solo_session_send(kind, meta)
        || is_team_mail_inject(kind, meta)
}

fn is_turn_boundary(chain: &[Node], idx: usize) -> bool {
    let starts_turn = |n: &Node| is_turn_start(n.kind, n.meta.as_ref()) || n.kind == NodeKind::Summary;
    starts_turn(&chain[idx]) || chain[idx].kind == NodeKind::Compaction && !chain[idx + 1..].iter()
        .take_while(|n| !starts_turn(n) && n.kind != NodeKind::Compaction)
        .any(|n| matches!(n.kind, NodeKind::Reasoning | NodeKind::ToolCall | NodeKind::ToolResult | NodeKind::SkippedToolResult | NodeKind::Assistant))
}

fn turn_end(chain: &[Node], start: usize) -> usize {
    (start + 1..chain.len()).find(|&idx| is_turn_boundary(chain, idx)).unwrap_or(chain.len())
}

/// Truncates inline `ToolResult` bodies over 4 KiB in a path snapshot while recording full byte
/// counts so clients can fetch full output on demand via the turn detail route.
pub(crate) fn truncate_snapshot_tool_results(nodes: &mut [Node]) {
    for node in nodes {
        truncate_tool_result_node(node);
    }
}

/// Sets or clears a bookmark label on `node_id` without modifying the immutable `node` table.
pub(crate) fn set_node_label(
    tx: &Transaction<'_>,
    session_id: i64,
    node_id: i64,
    label: Option<&str>,
) -> Result<Option<String>, KernelError> {
    let trimmed = label.map(str::trim).filter(|s| !s.is_empty());
    if let Some(text) = trimmed {
        if text.chars().count() > MAX_LABEL_CHARS {
            return Err(KernelError::Invalid(format!(
                "label exceeds {MAX_LABEL_CHARS} characters"
            )));
        }
        tx.execute(
            "INSERT INTO node_label (session_id, node_id, label, updated_ms)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT (session_id, node_id) DO UPDATE SET
                 label = excluded.label,
                 updated_ms = excluded.updated_ms",
            params![session_id, node_id, text, db::now_ms()],
        )?;
        Ok(Some(text.to_owned()))
    } else {
        tx.execute(
            "DELETE FROM node_label WHERE session_id = ?1 AND node_id = ?2",
            params![session_id, node_id],
        )?;
        Ok(None)
    }
}

#[derive(Clone, Debug)]
struct GenerationRow {
    model: String,
    effort: Option<String>,
    uncached_in: u64,
    tokens_out: u64,
    cache_read: u64,
    cache_write: u64,
    ttft_ms: Option<u64>,
    prefill_tokens: Option<u64>,
    prefill_ms: Option<u64>,
    decode_ms: Option<u64>,
    duration_ms: Option<u64>,
}

fn load_generations(
    conn: &Connection,
    session_id: i64,
) -> Result<HashMap<i64, GenerationRow>, KernelError> {
    let mut stmt = conn.prepare_cached(
        "SELECT id, model, tokens_in, tokens_out, cache_read, cache_write,
                ttft_ms, prefill_tokens, prefill_ms, decode_ms, duration_ms, effort
         FROM generation WHERE session_id = ?1",
    )?;
    let mut map = HashMap::new();
    let rows = stmt.query_map([session_id], |row| {
        let opt_u64 = |idx: usize| -> rusqlite::Result<Option<u64>> {
            Ok(row.get::<_, Option<i64>>(idx)?.and_then(|v| u64::try_from(v).ok()))
        };
        Ok((
            row.get::<_, i64>(0)?,
            GenerationRow {
                model: row.get(1)?,
                uncached_in: opt_u64(2)?.unwrap_or(0),
                tokens_out: opt_u64(3)?.unwrap_or(0),
                cache_read: opt_u64(4)?.unwrap_or(0),
                cache_write: opt_u64(5)?.unwrap_or(0),
                ttft_ms: opt_u64(6)?,
                prefill_tokens: opt_u64(7)?,
                prefill_ms: opt_u64(8)?,
                decode_ms: opt_u64(9)?,
                duration_ms: opt_u64(10)?,
                effort: row.get(11)?,
            },
        ))
    })?;
    for row in rows {
        let (id, gen_row) = row?;
        map.insert(id, gen_row);
    }
    Ok(map)
}

fn load_labels(conn: &Connection, session_id: i64) -> Result<HashMap<i64, String>, KernelError> {
    let mut stmt = conn.prepare_cached(
        "SELECT node_id, label FROM node_label WHERE session_id = ?1",
    )?;
    let mut map = HashMap::new();
    let rows = stmt.query_map([session_id], |row| {
        Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
    })?;
    for row in rows {
        let (node_id, label) = row?;
        map.insert(node_id, label);
    }
    Ok(map)
}

fn load_changed_files_by_call(
    conn: &Connection,
    session_id: i64,
) -> Result<HashMap<i64, Vec<String>>, KernelError> {
    let mut stmt = conn.prepare_cached(
        "SELECT f.call_node_id, f.file_path
         FROM fs_write_file f
         JOIN node n ON n.id = f.call_node_id
         WHERE n.session_id = ?1
         ORDER BY f.call_node_id, f.file_path",
    )?;
    let mut map: HashMap<i64, Vec<String>> = HashMap::new();
    let rows = stmt.query_map([session_id], |row| {
        Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
    })?;
    for row in rows {
        let (call_id, path) = row?;
        map.entry(call_id).or_default().push(path);
    }
    Ok(map)
}

/// The four `SpeedTotals` sums over `generation g`, paired as `SpeedTotals::add_call` pairs them.
pub(crate) const SPEED_SUMS: &str = "
    COALESCE(SUM(CASE WHEN g.prefill_tokens > 0 AND g.prefill_ms > 0 THEN g.prefill_tokens END), 0),
    COALESCE(SUM(CASE WHEN g.prefill_tokens > 0 AND g.prefill_ms > 0 THEN g.prefill_ms END), 0),
    COALESCE(SUM(CASE WHEN g.tokens_out > 0 AND g.decode_ms > 0 THEN g.tokens_out END), 0),
    COALESCE(SUM(CASE WHEN g.tokens_out > 0 AND g.decode_ms > 0 THEN g.decode_ms END), 0)";

/// Reads the `SPEED_SUMS` columns that start at `first`.
pub(crate) fn speed_columns(row: &rusqlite::Row<'_>, first: usize) -> rusqlite::Result<SpeedTotals> {
    let sum = |at: usize| -> rusqlite::Result<u64> {
        Ok(u64::try_from(row.get::<_, i64>(first + at)?).unwrap_or(0))
    };
    Ok(SpeedTotals {
        prefill_tokens: sum(0)?,
        prefill_ms: sum(1)?,
        decode_tokens: sum(2)?,
        decode_ms: sum(3)?,
    })
}

/// Speed sums over every model call of the session. Compaction and rollback keep generation
/// rows, so the sums cover turns that left the path.
pub(crate) fn session_speed(conn: &Connection, session_id: i64) -> Result<Option<SpeedTotals>, KernelError> {
    let speed = conn
        .prepare_cached(&format!("SELECT {SPEED_SUMS} FROM generation g WHERE g.session_id = ?1"))?
        .query_row([session_id], |row| speed_columns(row, 0))?;
    Ok(speed.nonzero())
}

fn round1(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

fn rate_tok_s(tokens: u64, ms: u64) -> Option<f64> {
    if tokens == 0 || ms == 0 {
        return None;
    }
    Some(round1(tokens as f64 / (ms as f64 / 1000.0)))
}

fn config_effort(node: &Node) -> Option<String> {
    if node.kind != NodeKind::Config {
        return None;
    }
    let meta = node.meta.as_ref()?;
    if meta["source"] != MODEL_SELECTION_SOURCE {
        return None;
    }
    meta.get("effort")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
}

fn summarize_turn_slice(
    turn_node_id: i64,
    slice: &[Node],
    fallback_effort: Option<String>,
    gens: &HashMap<i64, GenerationRow>,
    changed_by_call: &HashMap<i64, Vec<String>>,
) -> TurnSummary {
    let tip_node_id = slice.last().map_or(turn_node_id, |n| n.id);
    let mut model: Option<String> = None;
    let mut effort: Option<String> = None;
    let mut uncached_in = 0u64;
    let mut tokens_out = 0u64;
    let mut cache_read = 0u64;
    let mut cache_write = 0u64;
    let mut ttft_ms: Option<u64> = None;
    let mut speed = SpeedTotals::default();
    let mut duration_ms = 0u64;
    let mut tool_count = 0u32;
    let mut changed_files: Vec<String> = Vec::new();
    let mut seen_files: HashSet<String> = HashSet::new();
    let mut seen_gens: HashSet<i64> = HashSet::new();

    for node in slice {
        if let Some(gen_id) = node.gen_id
            && seen_gens.insert(gen_id)
            && let Some(g) = gens.get(&gen_id)
        {
            model = Some(g.model.clone());
            if g.effort.is_some() {
                effort = g.effort.clone();
            }
            uncached_in = uncached_in.saturating_add(g.uncached_in);
            tokens_out = tokens_out.saturating_add(g.tokens_out);
            cache_read = cache_read.saturating_add(g.cache_read);
            cache_write = cache_write.saturating_add(g.cache_write);
            if ttft_ms.is_none() {
                ttft_ms = g.ttft_ms;
            }
            speed.add_call(
                g.prefill_tokens.unwrap_or(0),
                g.prefill_ms.unwrap_or(0),
                g.tokens_out,
                g.decode_ms.unwrap_or(0),
            );
            let step_dur = g.duration_ms.unwrap_or_else(|| {
                g.prefill_ms
                    .unwrap_or(0)
                    .saturating_add(g.decode_ms.unwrap_or(0))
            });
            duration_ms = duration_ms.saturating_add(step_dur);
        }
        if node.kind == NodeKind::ToolCall {
            tool_count = tool_count.saturating_add(1);
            if let Some(paths) = changed_by_call.get(&node.id) {
                for p in paths {
                    if seen_files.insert(p.clone()) {
                        changed_files.push(p.clone());
                    }
                }
            }
        }
    }

    let prompt_tokens = uncached_in
        .saturating_add(cache_read)
        .saturating_add(cache_write);

    TurnSummary {
        turn_node_id,
        tip_node_id,
        model,
        effort: effort.or(fallback_effort),
        prompt_tokens,
        uncached_in,
        tokens_out,
        cache_read,
        cache_write,
        ttft_ms,
        prefill_tok_s: speed.prefill_tok_s(),
        decode_tok_s: speed.decode_tok_s(),
        speed: speed.nonzero(),
        duration_ms,
        tool_count,
        changed_files,
        siblings: Vec::new(),
    }
}

/// Computes per-turn telemetry, file change summaries, and inline sibling branch refs for every
/// turn on `path`.
pub(crate) fn turn_summaries(
    conn: &Connection,
    session_id: i64,
    session_uid: &str,
    active_branch: &str,
    path: &[Node],
) -> Result<Vec<TurnSummary>, KernelError> {
    let gens = load_generations(conn, session_id)?;
    let changed_by_call = load_changed_files_by_call(conn, session_id)?;
    let mut siblings_map =
        turn_siblings_map(conn, session_id, session_uid, active_branch, path)?;
    let mut out = Vec::new();
    let mut active_effort: Option<String> = None;
    let mut turn_starts: Vec<(usize, Option<String>)> = Vec::new();

    for (idx, node) in path.iter().enumerate() {
        if let Some(effort) = config_effort(node) {
            active_effort = Some(effort);
        }
        if is_turn_start(node.kind, node.meta.as_ref()) {
            turn_starts.push((idx, active_effort.clone()));
        }
    }

    for (pos, (start, effort)) in turn_starts.iter().enumerate() {
        let end = turn_starts
            .get(pos + 1)
            .map_or(path.len(), |(next, _)| *next);
        let end = turn_end(&path[..end], *start);
        let turn_node_id = path[*start].id;
        let mut summary = summarize_turn_slice(
            turn_node_id,
            &path[*start..end],
            effort.clone(),
            &gens,
            &changed_by_call,
        );
        if let Some(sibs) = siblings_map.remove(&turn_node_id) {
            summary.siblings = sibs;
        }
        out.push(summary);
    }
    Ok(out)
}

/// Computes incremental sibling updates for all forked turns on `head`'s path.
pub(crate) fn siblings_updates_for_head(
    conn: &Connection,
    session_id: i64,
    session_uid: &str,
    active_branch: &str,
    head: Option<i64>,
) -> Result<Vec<TurnSiblingsUpdate>, KernelError> {
    let nodes = path(conn, session_uid, head)?;
    let map = turn_siblings_map(conn, session_id, session_uid, active_branch, &nodes)?;
    let mut out: Vec<TurnSiblingsUpdate> = map
        .into_iter()
        .map(|(turn_node_id, siblings)| TurnSiblingsUpdate {
            turn_node_id,
            siblings,
        })
        .collect();
    out.sort_by_key(|u| u.turn_node_id);
    Ok(out)
}

/// Computes the `TurnSummary` of the last turn on `head`'s path for live run completion updates.
pub(crate) fn latest_turn_summary(
    conn: &Connection,
    session_id: i64,
    session_uid: &str,
    active_branch: &str,
    head: Option<i64>,
) -> Result<Option<TurnSummary>, KernelError> {
    let nodes = path(conn, session_uid, head)?;
    let mut summaries = turn_summaries(conn, session_id, session_uid, active_branch, &nodes)?;
    Ok(summaries.pop())
}

fn preview_line(body: &str, max_chars: usize) -> String {
    let first = body
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    let mut out = String::new();
    for (idx, ch) in first.chars().enumerate() {
        if idx >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}

/// Computes sibling branch choices (keyed by `turn_node_id`, ordered by `turn_node_id ASC`) for
/// every turn on `path` that shares its `parent_id` with at least one other turn in the session.
fn turn_siblings_map(
    conn: &Connection,
    session_id: i64,
    session_uid: &str,
    active_branch: &str,
    path: &[Node],
) -> Result<HashMap<i64, Vec<SiblingTurnRef>>, KernelError> {
    let path_turns: Vec<(i64, Option<i64>)> = path
        .iter()
        .filter(|n| is_turn_start(n.kind, n.meta.as_ref()))
        .map(|n| (n.id, n.parent_id))
        .collect();
    if path_turns.is_empty() {
        return Ok(HashMap::new());
    }
    let active_head = path.last().map(|n| n.id);
    let active_path_ids: HashSet<i64> = path.iter().map(|n| n.id).collect();
    let parent_set: HashSet<Option<i64>> = path_turns.iter().map(|(_, p)| *p).collect();

    let mut stmt = conn.prepare_cached(
        "SELECT id, parent_id, kind, meta_json FROM node WHERE session_id = ?1 ORDER BY id ASC",
    )?;
    struct SimpleNode {
        id: i64,
        parent_id: Option<i64>,
        kind: NodeKind,
        meta: Option<Value>,
    }
    let all_nodes: Vec<SimpleNode> = stmt
        .query_map([session_id], |row| {
            let kind_str: String = row.get(2)?;
            let meta_raw: Option<String> = row.get(3)?;
            Ok(SimpleNode {
                id: row.get(0)?,
                parent_id: row.get(1)?,
                kind: NodeKind::parse(&kind_str).unwrap_or(NodeKind::System),
                meta: meta_raw.and_then(|s| serde_json::from_str(&s).ok()),
            })
        })?
        .collect::<rusqlite::Result<_>>()?;

    let mut children_by_parent: HashMap<Option<i64>, Vec<i64>> = HashMap::new();
    let mut turns_by_parent: HashMap<Option<i64>, Vec<i64>> = HashMap::new();
    for n in &all_nodes {
        children_by_parent.entry(n.parent_id).or_default().push(n.id);
        if parent_set.contains(&n.parent_id) && is_turn_start(n.kind, n.meta.as_ref()) {
            turns_by_parent.entry(n.parent_id).or_default().push(n.id);
        }
    }

    let has_any_fork = turns_by_parent.values().any(|list| list.len() > 1);
    if !has_any_fork {
        return Ok(HashMap::new());
    }

    let branches = branches(conn, session_id, session_uid)?;
    let mut branches_by_head: HashMap<i64, Vec<String>> = HashMap::new();
    for b in &branches {
        if let Some(h) = b.head_node_id {
            branches_by_head.entry(h).or_default().push(b.id.clone());
        }
    }

    let find_leaf = |start_id: i64| -> (i64, Option<String>) {
        let mut stack = vec![start_id];
        let mut contains_active = false;
        let mut best_named: Option<(i64, String)> = None;
        let mut max_leaf = start_id;
        while let Some(cur) = stack.pop() {
            if active_path_ids.contains(&cur) {
                contains_active = true;
            }
            if let Some(names) = branches_by_head.get(&cur)
                && let Some(first_name) = names.first()
            {
                let replace = match &best_named {
                    None => true,
                    Some((prev_head, prev_id)) => {
                        cur > *prev_head || (cur == *prev_head && first_name < prev_id)
                    }
                };
                if replace {
                    best_named = Some((cur, first_name.clone()));
                }
            }
            let kids = children_by_parent.get(&Some(cur));
            if kids.is_none_or(Vec::is_empty) && cur > max_leaf {
                max_leaf = cur;
            }
            if cur > max_leaf {
                max_leaf = cur;
            }
            if let Some(kids) = kids {
                stack.extend(kids.iter().copied());
            }
        }
        if contains_active
            && let Some(head) = active_head
        {
            return (head, Some(active_branch.to_owned()));
        }
        if let Some((head, branch_id)) = best_named {
            return (head, Some(branch_id));
        }
        (max_leaf, None)
    };

    let mut out = HashMap::new();
    for (turn_id, parent_id) in path_turns {
        let Some(sib_ids) = turns_by_parent.get(&parent_id) else {
            continue;
        };
        if sib_ids.len() <= 1 {
            continue;
        }
        let mut siblings: Vec<SiblingTurnRef> = sib_ids
            .iter()
            .map(|&sid| {
                let (leaf_node_id, branch_id) = find_leaf(sid);
                SiblingTurnRef {
                    turn_node_id: sid,
                    leaf_node_id,
                    branch_id,
                }
            })
            .collect();
        siblings.sort_by_key(|s| s.turn_node_id);
        out.insert(turn_id, siblings);
    }
    Ok(out)
}

/// Builds the full causal tree skeleton across all named branches and detached tips of a session.
pub(crate) fn session_tree(
    conn: &Connection,
    session_id: i64,
    session_uid: &str,
    active_branch: &str,
    limit: usize,
) -> Result<SessionTreeView, KernelError> {
    let branches = branches(conn, session_id, session_uid)?;
    let active_head_node_id = branches
        .iter()
        .find(|b| b.id == active_branch)
        .and_then(|b| b.head_node_id);
    let active_path: HashSet<i64> = match active_head_node_id {
        Some(head) => path_kinds(conn, head)?.into_iter().map(|(id, _)| id).collect(),
        None => HashSet::new(),
    };
    let tree_rev: u64 = conn
        .query_row(
            "SELECT COALESCE(MAX(seq), 0) FROM change_log WHERE session_id = ?1",
            [session_id],
            |row| row.get::<_, i64>(0),
        )?
        .max(0) as u64;
    let gens = load_generations(conn, session_id)?;
    let labels = load_labels(conn, session_id)?;
    let changed_by_call = load_changed_files_by_call(conn, session_id)?;

    let mut stmt = conn.prepare_cached(
        "SELECT id, parent_id, gen_id, kind,
                CASE WHEN kind IN ('user', 'assistant', 'summary', 'compaction', 'inject') THEN substr(body, 1, 512) ELSE '' END,
                meta_json, created_ms
         FROM node WHERE session_id = ?1 ORDER BY id ASC",
    )?;
    struct LightNode {
        id: i64,
        parent_id: Option<i64>,
        gen_id: Option<i64>,
        kind: NodeKind,
        body_head: String,
        meta: Option<Value>,
        created_ms: i64,
    }
    let light_nodes: Vec<LightNode> = stmt
        .query_map([session_id], |row| {
            let kind_str: String = row.get(3)?;
            let meta_raw: Option<String> = row.get(5)?;
            Ok(LightNode {
                id: row.get(0)?,
                parent_id: row.get(1)?,
                gen_id: row.get(2)?,
                kind: NodeKind::parse(&kind_str).unwrap_or(NodeKind::System),
                body_head: row.get(4)?,
                meta: meta_raw.and_then(|s| serde_json::from_str(&s).ok()),
                created_ms: row.get(6)?,
            })
        })?
        .collect::<rusqlite::Result<_>>()?;

    struct GroupBuilder {
        kind: NodeKind,
        turn_node_id: i64,
        tip_node_id: i64,
        parent_node_id: Option<i64>,
        user_parent_node_id: Option<i64>,
        depth: u32,
        member_ids: Vec<i64>,
        prompt_preview: String,
        last_reply_node_id: Option<i64>,
        reply_preview: String,
        tool_names: Vec<String>,
        seen_tools: HashSet<String>,
        changed_files: Vec<String>,
        seen_files: HashSet<String>,
        seen_gens: HashSet<i64>,
        tokens_out: u64,
        duration_ms: u64,
        has_compaction: bool,
        has_file_checkpoint: bool,
        created_ms: i64,
        items: Vec<TreeItemSkeleton>,
    }

    let mut groups: Vec<GroupBuilder> = Vec::new();
    let mut node_to_group: HashMap<i64, usize> = HashMap::new();
    let mut metadata_tips = HashMap::new();

    let mut mid_turn_compaction = HashSet::new();
    for n in light_nodes.iter().rev() {
        let step = matches!(n.kind, NodeKind::Assistant | NodeKind::Reasoning | NodeKind::ToolCall | NodeKind::ToolResult | NodeKind::SkippedToolResult);
        let continued = matches!(n.kind, NodeKind::Config | NodeKind::FileRollback | NodeKind::PluginStatePatch) && mid_turn_compaction.contains(&n.id);
        if step || continued { mid_turn_compaction.extend(n.parent_id); }
    }
    for n in &light_nodes {
        let standalone = n.kind == NodeKind::Summary || (n.kind == NodeKind::Compaction && !mid_turn_compaction.contains(&n.id));
        let parent_group = n.parent_id.and_then(|pid| node_to_group.get(&pid).copied());
        let parent_tip = n.parent_id.map(|id| metadata_tips.get(&id).copied().unwrap_or(id));
        let starts_new_turn = is_turn_start(n.kind, n.meta.as_ref());
        let is_meta_node = matches!(
            n.kind,
            NodeKind::Config | NodeKind::FileRollback | NodeKind::PluginStatePatch
        );
        // Trailing meta nodes (Config / FileRollback / PluginStatePatch) stay attached to their
        // parent turn so model switches or rollbacks never create empty detached tips.
        let can_extend_parent = !starts_new_turn
            && parent_group.is_some_and(|g_idx| {
                is_meta_node || Some(groups[g_idx].tip_node_id) == parent_tip
            })
            && !standalone;

        let g_idx = if can_extend_parent {
            let idx = parent_group.unwrap();
            let g = &mut groups[idx];
            if !is_meta_node {
                g.tip_node_id = n.id;
            }
            g.member_ids.push(n.id);
            idx
        } else if starts_new_turn || standalone || parent_group.is_some() {
            let (user_parent_node_id, depth) = match parent_group {
                Some(p_idx) => (Some(groups[p_idx].turn_node_id), groups[p_idx].depth + 1),
                None => (None, 0),
            };
            let mut prompt_preview = if is_solo_session_send(n.kind, n.meta.as_ref()) {
                session_send_preview(n.meta.as_ref())
            } else {
                preview_line(&n.body_head, PROMPT_PREVIEW_CHARS)
            };
            if standalone && prompt_preview.is_empty() {
                prompt_preview = if n.kind == NodeKind::Summary { "[Branch summary]" } else { "[Handoff summary]" }.to_owned();
            }
            let idx = groups.len();
            groups.push(GroupBuilder {
                kind: n.kind,
                turn_node_id: n.id,
                tip_node_id: n.id,
                parent_node_id: n.parent_id,
                user_parent_node_id,
                depth,
                member_ids: vec![n.id],
                prompt_preview,
                last_reply_node_id: None,
                reply_preview: String::new(),
                tool_names: Vec::new(),
                seen_tools: HashSet::new(),
                changed_files: Vec::new(),
                seen_files: HashSet::new(),
                seen_gens: HashSet::new(),
                tokens_out: 0,
                duration_ms: 0,
                has_compaction: false,
                has_file_checkpoint: false,
                created_ms: n.created_ms,
                items: Vec::new(),
            });
            idx
        } else {
            // Leading system/config nodes before the first turn do not create a turn node.
            continue;
        };

        if is_meta_node { metadata_tips.extend(parent_tip.map(|tip| (n.id, tip))); }
        node_to_group.insert(n.id, g_idx);
        let g = &mut groups[g_idx];
        if n.kind == NodeKind::Assistant && !n.body_head.trim().is_empty() {
            g.last_reply_node_id = Some(n.id);
            g.reply_preview = preview_line(&n.body_head, REPLY_PREVIEW_CHARS);
            g.items.push(TreeItemSkeleton {
                node_id: n.id,
                kind: n.kind,
                summary: g.reply_preview.clone(),
                bookmark_label: labels.get(&n.id).cloned(),
            });
        }
        if n.kind == NodeKind::Compaction {
            g.has_compaction = true;
        }
        if n.kind == NodeKind::FileRollback {
            g.has_file_checkpoint = true;
        }
        if n.kind == NodeKind::ToolCall {
            if let Some(tool) = n
                .meta
                .as_ref()
                .and_then(|m| m.get("tool"))
                .and_then(Value::as_str)
            {
                if g.seen_tools.insert(tool.to_owned()) {
                    g.tool_names.push(tool.to_owned());
                }
                let arg_hint = n
                    .meta
                    .as_ref()
                    .and_then(|m| m.get("args"))
                    .and_then(|a| {
                        let path = a.get("path").and_then(Value::as_str);
                        if let Some(pattern) = a.get("pattern").and_then(Value::as_str) {
                            return Some(match path.filter(|p| !p.is_empty() && *p != ".") {
                                Some(path) => format!("{pattern} in {path}"),
                                None => pattern.to_owned(),
                            });
                        }
                        path.or_else(|| a.get("file").and_then(Value::as_str))
                            .or_else(|| a.get("command").and_then(Value::as_str))
                            .map(str::to_owned)
                    })
                    .map(|s| preview_line(&s, 80))
                    .unwrap_or_default();
                let summary = if arg_hint.is_empty() {
                    tool.to_owned()
                } else {
                    format!("{tool}: {arg_hint}")
                };
                g.items.push(TreeItemSkeleton {
                    node_id: n.id,
                    kind: n.kind,
                    summary,
                    bookmark_label: labels.get(&n.id).cloned(),
                });
            }
            if let Some(files) = changed_by_call.get(&n.id) {
                if !files.is_empty() {
                    g.has_file_checkpoint = true;
                }
                for file in files {
                    if g.seen_files.insert(file.clone()) {
                        g.changed_files.push(file.clone());
                    }
                }
            }
        }
        if let Some(gen_id) = n.gen_id
            && g.seen_gens.insert(gen_id)
            && let Some(gen_row) = gens.get(&gen_id)
        {
            g.tokens_out = g.tokens_out.saturating_add(gen_row.tokens_out);
            let step_dur = gen_row.duration_ms.unwrap_or_else(|| {
                gen_row
                    .prefill_ms
                    .unwrap_or(0)
                    .saturating_add(gen_row.decode_ms.unwrap_or(0))
            });
            g.duration_ms = g.duration_ms.saturating_add(step_dur);
        }
    }

    let mut has_child_turn: HashSet<i64> = HashSet::new();
    for g in &groups {
        if let Some(parent_turn) = g.user_parent_node_id {
            has_child_turn.insert(parent_turn);
        }
    }

    let mut branch_heads_by_group: HashMap<usize, Vec<String>> = HashMap::new();
    for b in &branches {
        if let Some(head) = b.head_node_id
            && let Some(&g_idx) = node_to_group.get(&head)
        {
            branch_heads_by_group
                .entry(g_idx)
                .or_default()
                .push(b.id.clone());
        }
    }

    let mut tree_nodes: Vec<TreeTurnNode> = groups
        .into_iter()
        .enumerate()
        .map(|(g_idx, g)| {
            let branch_ids = branch_heads_by_group.remove(&g_idx).unwrap_or_default();
            let is_detached_tip =
                !has_child_turn.contains(&g.turn_node_id) && branch_ids.is_empty();
            let on_active_path = active_path.contains(&g.turn_node_id);
            let bookmark_label = labels
                .get(&g.turn_node_id)
                .or_else(|| labels.get(&g.tip_node_id))
                .or_else(|| g.member_ids.iter().rev().find_map(|id| labels.get(id)))
                .cloned();
            TreeTurnNode {
                kind: g.kind,
                turn_node_id: g.turn_node_id,
                tip_node_id: g.tip_node_id,
                parent_node_id: g.parent_node_id,
                user_parent_node_id: g.user_parent_node_id,
                depth: g.depth,
                branch_ids,
                is_detached_tip,
                on_active_path,
                bookmark_label,
                prompt_preview: g.prompt_preview,
                last_reply_node_id: g.last_reply_node_id,
                reply_preview: g.reply_preview,
                tool_names: g.tool_names,
                changed_files: g.changed_files,
                steps: g.seen_gens.len() as u32,
                tokens_out: g.tokens_out,
                duration_ms: g.duration_ms,
                has_compaction: g.has_compaction,
                has_file_checkpoint: g.has_file_checkpoint,
                created_ms: g.created_ms,
                items: g.items,
            }
        })
        .collect();

    let total_nodes = tree_nodes.len() as u64;
    let capped_limit = limit.clamp(1, MAX_TREE_NODES);
    let truncated = tree_nodes.len() > capped_limit;
    if truncated {
        let mut active_indices: Vec<usize> = tree_nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| n.on_active_path.then_some(i))
            .collect();
        if active_indices.len() > capped_limit {
            let drop_count = active_indices.len() - capped_limit;
            active_indices.drain(..drop_count);
        }
        let mut keep: HashSet<usize> = active_indices.into_iter().collect();
        let remaining = capped_limit.saturating_sub(keep.len());
        if remaining > 0 {
            let mut added = 0usize;
            for idx in (0..tree_nodes.len()).rev() {
                if !keep.contains(&idx) {
                    keep.insert(idx);
                    added += 1;
                    if added >= remaining {
                        break;
                    }
                }
            }
        }
        let mut retained = Vec::with_capacity(keep.len());
        for (idx, node) in tree_nodes.into_iter().enumerate() {
            if keep.contains(&idx) {
                retained.push(node);
            }
        }
        let kept_turn_ids: HashSet<i64> = retained.iter().map(|n| n.turn_node_id).collect();
        for node in &mut retained {
            if let Some(parent_turn) = node.user_parent_node_id
                && !kept_turn_ids.contains(&parent_turn)
            {
                node.user_parent_node_id = None;
            }
        }
        tree_nodes = retained;
    }

    Ok(SessionTreeView {
        session_uid: session_uid.to_owned(),
        active_branch: active_branch.to_owned(),
        active_head_node_id,
        tree_rev,
        branches,
        nodes: tree_nodes,
        total_nodes,
        truncated,
    })
}

/// Read-only preview for navigating from `active_branch` to `target_node_id` (even off-path).
pub(crate) fn tree_preview(
    conn: &Connection,
    session_id: i64,
    session_uid: &str,
    workspace_root: &std::path::Path,
    active_branch: &str,
    target_node_id: i64,
    placement: TreeNavigatePlacement,
    running_jobs: u32,
) -> Result<TreeNavigatePreview, KernelError> {
    let target = node(conn, session_uid, target_node_id)?;
    let effective_head_node_id = match placement {
        TreeNavigatePlacement::Before => target.parent_id,
        TreeNavigatePlacement::After => Some(target.id),
    };
    let current_head = branch(
        conn,
        session_id,
        &SessionAddr {
            session: session_uid.to_owned(),
            branch: active_branch.to_owned(),
        },
    )?
    .head;
    let current_path = path(conn, session_uid, current_head)?;
    let target_path = path(conn, session_uid, effective_head_node_id)?;
    let target_ids: HashSet<i64> = target_path.iter().map(|n| n.id).collect();
    let current_ids: HashSet<i64> = current_path.iter().map(|n| n.id).collect();
    let joins_other_line = !current_ids.contains(&target_node_id);

    let lca_idx = current_path.iter().rposition(|n| target_ids.contains(&n.id));
    let lca_node_id = lca_idx.map(|idx| current_path[idx].id);
    let abandoned_slice = match lca_idx {
        Some(idx) => &current_path[idx + 1..],
        None => current_path.as_slice(),
    };
    let leaves_turns = abandoned_slice
        .iter()
        .filter(|n| is_turn_start(n.kind, n.meta.as_ref()))
        .count() as u64;
    let leaves_has_reply = abandoned_slice
        .iter()
        .any(|n| n.kind == NodeKind::Assistant && !n.body.trim().is_empty());

    let target_lca_idx = lca_node_id.and_then(|lca| target_path.iter().position(|n| n.id == lca));
    let target_after_lca = match target_lca_idx {
        Some(idx) => &target_path[idx + 1..],
        None => target_path.as_slice(),
    };
    let (restore_files, conflicted_files, other_line_modified_files) =
        rollback::preview_segment_files(conn, workspace_root, abandoned_slice, target_after_lca)?;

    Ok(TreeNavigatePreview {
        target_node_id,
        effective_head_node_id,
        lca_node_id,
        leaves_turns,
        leaves_has_reply,
        joins_other_line,
        restore_files,
        conflicted_files,
        other_line_modified_files,
        running_jobs,
    })
}

fn format_unified_diff(
    path: &str,
    before_present: bool,
    after_present: bool,
    lines: &[FileRollbackDiffLine],
) -> (String, Vec<GitDiffHunk>, u64, u64) {
    let mut added = 0u64;
    let mut removed = 0u64;
    let mut changed_indices = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        match line {
            FileRollbackDiffLine::Add { .. } => {
                added += 1;
                changed_indices.push(idx);
            }
            FileRollbackDiffLine::Del { .. } => {
                removed += 1;
                changed_indices.push(idx);
            }
            FileRollbackDiffLine::Context { .. } => {}
        }
    }
    if changed_indices.is_empty() {
        return (String::new(), Vec::new(), 0, 0);
    }

    let mut out = String::new();
    if before_present {
        out.push_str(&format!("--- a/{path}\n"));
    } else {
        out.push_str("--- /dev/null\n");
    }
    if after_present {
        out.push_str(&format!("+++ b/{path}\n"));
    } else {
        out.push_str("+++ /dev/null\n");
    }

    let context_lines = 3usize;
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for idx in changed_indices {
        let start = idx.saturating_sub(context_lines);
        let end = (idx + context_lines + 1).min(lines.len());
        if let Some(last) = ranges.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            ranges.push((start, end));
        }
    }

    let mut hunks = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        let slice = &lines[start..end];
        let old_count = slice
            .iter()
            .filter(|l| {
                matches!(
                    l,
                    FileRollbackDiffLine::Context { .. } | FileRollbackDiffLine::Del { .. }
                )
            })
            .count();
        let new_count = slice
            .iter()
            .filter(|l| {
                matches!(
                    l,
                    FileRollbackDiffLine::Context { .. } | FileRollbackDiffLine::Add { .. }
                )
            })
            .count();
        let old_start = slice
            .iter()
            .find_map(|l| match l {
                FileRollbackDiffLine::Context { old_ln, .. }
                | FileRollbackDiffLine::Del { old_ln, .. } => Some(*old_ln),
                FileRollbackDiffLine::Add { .. } => None,
            })
            .unwrap_or(0);
        let new_start = slice
            .iter()
            .find_map(|l| match l {
                FileRollbackDiffLine::Context { new_ln, .. }
                | FileRollbackDiffLine::Add { new_ln, .. } => Some(*new_ln),
                FileRollbackDiffLine::Del { .. } => None,
            })
            .unwrap_or(0);
        out.push_str(&format!(
            "@@ -{old_start},{old_count} +{new_start},{new_count} @@\n"
        ));
        let mut hunk_lines = Vec::with_capacity(slice.len());
        for line in slice {
            match line {
                FileRollbackDiffLine::Context {
                    old_ln,
                    new_ln,
                    text,
                } => {
                    out.push(' ');
                    out.push_str(text);
                    out.push('\n');
                    hunk_lines.push(GitDiffLine {
                        kind: GitLineKind::Context,
                        old_line: Some(*old_ln),
                        new_line: Some(*new_ln),
                        text: text.clone(),
                        no_newline: false,
                    });
                }
                FileRollbackDiffLine::Del { old_ln, text } => {
                    out.push('-');
                    out.push_str(text);
                    out.push('\n');
                    hunk_lines.push(GitDiffLine {
                        kind: GitLineKind::Removed,
                        old_line: Some(*old_ln),
                        new_line: None,
                        text: text.clone(),
                        no_newline: false,
                    });
                }
                FileRollbackDiffLine::Add { new_ln, text } => {
                    out.push('+');
                    out.push_str(text);
                    out.push('\n');
                    hunk_lines.push(GitDiffLine {
                        kind: GitLineKind::Added,
                        old_line: None,
                        new_line: Some(*new_ln),
                        text: text.clone(),
                        no_newline: false,
                    });
                }
            }
        }
        hunks.push(GitDiffHunk {
            old_start,
            old_lines: old_count as u64,
            new_start,
            new_lines: new_count as u64,
            can_revert: false,
            lines: hunk_lines,
        });
    }
    (out, hunks, added, removed)
}

fn compute_file_diff(
    conn: &Connection,
    file_path: &str,
    before_hash: Option<&str>,
    after_hash: Option<&str>,
) -> Result<GitFileDiff, KernelError> {
    let before_present = before_hash.is_some();
    let after_present = after_hash.is_some();
    let status = match (before_present, after_present) {
        (false, true) => GitFileStatus::Added,
        (true, false) => GitFileStatus::Deleted,
        _ => GitFileStatus::Modified,
    };
    let before_bytes = match before_hash {
        Some(hash) => blob::get(conn, hash)?.map(|(b, _)| b).unwrap_or_default(),
        None => Vec::new(),
    };
    let after_bytes = match after_hash {
        Some(hash) => blob::get(conn, hash)?.map(|(b, _)| b).unwrap_or_default(),
        None => Vec::new(),
    };
    if before_bytes.len() > MAX_DIFF_BYTES || after_bytes.len() > MAX_DIFF_BYTES {
        return Ok(GitFileDiff {
            path: file_path.to_owned(),
            status,
            added: 0,
            removed: 0,
            binary: false,
            truncated: true,
            can_revert: false,
            hunks: Vec::new(),
        });
    }
    let before_text = std::str::from_utf8(&before_bytes)
        .ok()
        .filter(|s| !s.contains('\0'));
    let after_text = std::str::from_utf8(&after_bytes)
        .ok()
        .filter(|s| !s.contains('\0'));
    let (Some(before_str), Some(after_str)) = (before_text, after_text) else {
        return Ok(GitFileDiff {
            path: file_path.to_owned(),
            status,
            added: 0,
            removed: 0,
            binary: true,
            truncated: false,
            can_revert: false,
            hunks: Vec::new(),
        });
    };
    let diff_lines = rollback::diff_lines(before_str, after_str);
    let (_, hunks, added, removed) =
        format_unified_diff(file_path, before_present, after_present, &diff_lines);
    Ok(GitFileDiff {
        path: file_path.to_owned(),
        status,
        added,
        removed,
        binary: false,
        truncated: false,
        can_revert: false,
        hunks,
    })
}

/// Loads the turn slice for `turn_node_id` in `session_id`. When `tip_node_id` is provided, walks
/// strictly upward along unique `parent_id` links from `tip_node_id` to `turn_node_id` (zero DAG
/// branching ambiguity). Otherwise checks `addr.branch` and falls back to session-wide lookup.
fn load_turn_slice(
    conn: &Connection,
    session_id: i64,
    addr: &SessionAddr,
    head: Option<i64>,
    turn_node_id: i64,
    tip_node_id: Option<i64>,
) -> Result<(Vec<Node>, Option<String>, Option<String>), KernelError> {
    if let Some(tip) = tip_node_id {
        // Verify tip belongs to this session.
        node(conn, &addr.session, tip)?;
        let chain = path(conn, &addr.session, Some(tip))?;
        let start_idx = chain
            .iter()
            .position(|n| n.id == turn_node_id && is_turn_start(n.kind, n.meta.as_ref()))
            .ok_or_else(|| {
                KernelError::NotFound(format!(
                    "turn {turn_node_id} is not an ancestor of tip {tip} in session {}",
                    addr.session
                ))
            })?;
        let end_idx = turn_end(&chain, start_idx);
        let effort = chain[..=start_idx].iter().rev().find_map(config_effort);
        let resolved_branch = if head == Some(tip) {
            Some(addr.branch.clone())
        } else {
            branches(conn, session_id, &addr.session)?
                .into_iter()
                .find(|b| b.head_node_id == Some(tip))
                .map(|b| b.id)
        };
        return Ok((chain[start_idx..end_idx].to_vec(), effort, resolved_branch));
    }

    let branch_nodes = path(conn, &addr.session, head)?;
    if let Some(start_idx) = branch_nodes
        .iter()
        .position(|n| n.id == turn_node_id && is_turn_start(n.kind, n.meta.as_ref()))
    {
        let end_idx = turn_end(&branch_nodes, start_idx);
        let effort = branch_nodes[..=start_idx]
            .iter()
            .rev()
            .find_map(config_effort);
        return Ok((
            branch_nodes[start_idx..end_idx].to_vec(),
            effort,
            Some(addr.branch.clone()),
        ));
    }

    // Fallback: locate the turn anywhere in the session tree (off-branch or detached tip).
    let root_turn = node(conn, &addr.session, turn_node_id)?;
    if !is_turn_start(root_turn.kind, root_turn.meta.as_ref()) {
        return Err(KernelError::NotFound(format!(
            "turn {turn_node_id} not found in session {}",
            addr.session
        )));
    }
    let ancestors = path(conn, &addr.session, root_turn.parent_id)?;
    let effort = ancestors.iter().rev().find_map(config_effort);

    let sql = format!(
        "WITH RECURSIVE down(id) AS (
             SELECT ?1
             UNION ALL
             SELECT n.id FROM node n JOIN down ON n.parent_id = down.id
             WHERE n.session_id = ?2
               AND NOT (n.kind = 'user' AND COALESCE(json_extract(n.meta_json, '$.steered'), 0) != 1
                        AND json_extract(n.meta_json, '$.job_wake') IS NULL)
               AND NOT (n.kind = 'inject' AND json_type(n.meta_json, '$.from_session') = 'text'
                        AND COALESCE(json_type(n.meta_json, '$.message'), 'text') = 'text')
               AND NOT (n.kind = 'inject' AND json_type(n.meta_json, '$.message') = 'integer'
                        AND json_extract(n.meta_json, '$.from') IS NOT NULL)
               AND n.kind != 'summary'
         )
         SELECT {NODE_COLUMNS} FROM node n JOIN down ON n.id = down.id ORDER BY n.id"
    );
    let mut stmt = conn.prepare_cached(&sql)?;
    let mut nodes = stmt
        .query_map(params![turn_node_id, session_id], |row| {
            node_from_row(row, &addr.session)
        })?
        .collect::<rusqlite::Result<Vec<Node>>>()?;
    nodes.truncate(turn_end(&nodes, 0));
    for n in &mut nodes {
        attach_blobs(conn, n, false)?;
    }
    Ok((nodes, effort, None))
}

/// Builds the full on-demand detail payload for one turn in the session (via `tip_node_id` upward
/// walk, on `addr.branch`, or off-branch/detached), including 2 MiB inline tool output and
/// `Changes`-compatible historical `GitFileDiff`s reconstructed from `fs_write_file`.
pub(crate) fn turn_detail(
    conn: &Connection,
    session_id: i64,
    addr: &SessionAddr,
    head: Option<i64>,
    turn_node_id: i64,
    tip_node_id: Option<i64>,
) -> Result<TurnDetailView, KernelError> {
    let (turn_nodes, active_effort, resolved_branch_id) =
        load_turn_slice(conn, session_id, addr, head, turn_node_id, tip_node_id)?;
    let turn_slice = turn_nodes.as_slice();
    let resolved_tip = turn_slice.last().map_or(turn_node_id, |n| n.id);

    let gens = load_generations(conn, session_id)?;
    let labels = load_labels(conn, session_id)?;
    let changed_by_call = load_changed_files_by_call(conn, session_id)?;
    let summary = summarize_turn_slice(
        turn_node_id,
        turn_slice,
        active_effort.clone(),
        &gens,
        &changed_by_call,
    );

    // Index tool results by call_node_id for O(1) lookup.
    let mut results_by_call: HashMap<i64, &Node> = HashMap::new();
    for node in turn_slice {
        if matches!(node.kind, NodeKind::ToolResult | NodeKind::SkippedToolResult)
            && let Some(call_id) = node.call_node_id
        {
            results_by_call.insert(call_id, node);
        }
    }

    // Preload fs_write_file rows for every ToolCall in this turn so both per-step changed_file
    // links and net turn-level GitFileDiffs are built from the same source.
    let mut file_ranges: BTreeMap<String, (Option<String>, Option<String>, Vec<i64>)> =
        BTreeMap::new();
    let mut step_file_refs: HashMap<i64, TurnStepFileRef> = HashMap::new();
    {
        let mut fs_stmt = conn.prepare_cached(
            "SELECT file_path, before_blob_hash, after_blob_hash
             FROM fs_write_file WHERE call_node_id = ?1 ORDER BY file_path",
        )?;
        for node in turn_slice {
            if node.kind != NodeKind::ToolCall {
                continue;
            }
            let rows = fs_stmt.query_map([node.id], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, Option<String>>(1)?,
                    row.get::<_, Option<String>>(2)?,
                ))
            })?;
            for row in rows {
                let (file_path, before_hash, after_hash) = row?;
                if !step_file_refs.contains_key(&node.id)
                    && let Ok(step_diff) = compute_file_diff(
                        conn,
                        &file_path,
                        before_hash.as_deref(),
                        after_hash.as_deref(),
                    )
                {
                    step_file_refs.insert(
                        node.id,
                        TurnStepFileRef {
                            path: step_diff.path,
                            status: step_diff.status,
                            added: step_diff.added,
                            removed: step_diff.removed,
                        },
                    );
                }
                file_ranges
                    .entry(file_path)
                    .and_modify(|(_, after, calls)| {
                        *after = after_hash.clone();
                        if !calls.contains(&node.id) {
                            calls.push(node.id);
                        }
                    })
                    .or_insert_with(|| (before_hash, after_hash, vec![node.id]));
            }
        }
    }

    let mut exec_stmt = conn.prepare_cached(
        "SELECT state, final_args_json FROM exec WHERE call_node_id = ?1",
    )?;

    let mut steps: Vec<TurnStepDetail> = Vec::new();
    let mut step_by_gen: HashMap<i64, usize> = HashMap::new();

    for node in &turn_slice[1..] {
        if !matches!(
            node.kind,
            NodeKind::Reasoning | NodeKind::Assistant | NodeKind::ToolCall
        ) {
            continue;
        }
        let step_idx = if let Some(gen_id) = node.gen_id {
            if let Some(&idx) = step_by_gen.get(&gen_id) {
                idx
            } else {
                let idx = steps.len();
                let g = gens.get(&gen_id);
                let telemetry = g.map_or_else(TurnStepTelemetry::default, |g| TurnStepTelemetry {
                    prompt_tokens: g
                        .uncached_in
                        .saturating_add(g.cache_read)
                        .saturating_add(g.cache_write),
                    uncached_in: g.uncached_in,
                    tokens_out: g.tokens_out,
                    cache_read: g.cache_read,
                    cache_write: g.cache_write,
                    ttft_ms: g.ttft_ms,
                    prefill_tokens: g.prefill_tokens,
                    prefill_ms: g.prefill_ms,
                    prefill_tok_s: g
                        .prefill_tokens
                        .zip(g.prefill_ms)
                        .and_then(|(t, ms)| rate_tok_s(t, ms)),
                    decode_ms: g.decode_ms,
                    decode_tok_s: g.decode_ms.and_then(|ms| rate_tok_s(g.tokens_out, ms)),
                    duration_ms: g.duration_ms.or_else(|| {
                        if g.prefill_ms.is_some() || g.decode_ms.is_some() {
                            Some(
                                g.prefill_ms
                                    .unwrap_or(0)
                                    .saturating_add(g.decode_ms.unwrap_or(0)),
                            )
                        } else {
                            None
                        }
                    }),
                });
                steps.push(TurnStepDetail {
                    step_index: (idx + 1) as u32,
                    gen_id: Some(gen_id),
                    model: g.map(|row| row.model.clone()),
                    effort: g
                        .and_then(|row| row.effort.clone())
                        .or_else(|| active_effort.clone()),
                    reasoning_node_id: None,
                    reasoning: String::new(),
                    text_node_id: None,
                    text: String::new(),
                    telemetry,
                    tool_calls: Vec::new(),
                });
                step_by_gen.insert(gen_id, idx);
                idx
            }
        } else {
            let idx = steps.len();
            steps.push(TurnStepDetail {
                step_index: (idx + 1) as u32,
                gen_id: None,
                model: None,
                effort: active_effort.clone(),
                reasoning_node_id: None,
                reasoning: String::new(),
                text_node_id: None,
                text: String::new(),
                telemetry: TurnStepTelemetry::default(),
                tool_calls: Vec::new(),
            });
            idx
        };

        let step = &mut steps[step_idx];
        match node.kind {
            NodeKind::Reasoning => {
                if step.reasoning_node_id.is_none() {
                    step.reasoning_node_id = Some(node.id);
                }
                if !step.reasoning.is_empty() && !node.body.is_empty() {
                    step.reasoning.push('\n');
                }
                step.reasoning.push_str(&node.body);
            }
            NodeKind::Assistant => {
                if step.text_node_id.is_none() {
                    step.text_node_id = Some(node.id);
                }
                if !step.text.is_empty() && !node.body.is_empty() {
                    step.text.push('\n');
                }
                step.text.push_str(&node.body);
            }
            NodeKind::ToolCall => {
                let tool = node
                    .meta
                    .as_ref()
                    .and_then(|m| m.get("tool"))
                    .and_then(Value::as_str)
                    .unwrap_or("tool")
                    .to_owned();
                let exec_row: Option<(String, Option<String>)> = exec_stmt
                    .query_row([node.id], |row| Ok((row.get(0)?, row.get(1)?)))
                    .optional()?;
                let args = exec_row
                    .as_ref()
                    .and_then(|(_, raw)| raw.as_deref())
                    .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
                    .or_else(|| node.meta.as_ref().and_then(|m| m.get("args")).cloned())
                    .or_else(|| serde_json::from_str::<Value>(&node.body).ok())
                    .unwrap_or_else(|| json!({}));

                let result_node = results_by_call.get(&node.id).copied();
                let full_output = result_node.map_or("", |r| r.body.as_str());
                let output_total_bytes = full_output.len() as u64;
                let output_truncated = full_output.len() > TURN_DETAIL_RAW_OUTPUT_LIMIT_BYTES;
                let output = if output_truncated {
                    let end = full_output.floor_char_boundary(TURN_DETAIL_RAW_OUTPUT_LIMIT_BYTES);
                    full_output[..end].to_owned()
                } else {
                    full_output.to_owned()
                };
                let result_meta = result_node.and_then(|r| r.meta.as_ref());
                let is_error = result_meta
                    .and_then(|m| m.get("is_error"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let exit_code = result_meta
                    .and_then(|m| {
                        m.get("exit_code")
                            .or_else(|| m.get("ui_details").and_then(|d| d.get("exit_code")))
                    })
                    .and_then(Value::as_i64)
                    .and_then(|v| i32::try_from(v).ok())
                    .or_else(|| {
                        (tool == "bash")
                            .then(|| {
                                full_output
                                    .rsplit_once("[exit ")
                                    .and_then(|(_, rest)| rest.strip_suffix(']'))
                                    .and_then(|code| code.trim().parse::<i32>().ok())
                            })
                            .flatten()
                    });
                let duration_ms = result_meta
                    .and_then(|m| m.get("duration_ms"))
                    .and_then(Value::as_u64);
                let approval_source = result_meta
                    .and_then(|m| m.get("approval_source"))
                    .and_then(|v| serde_json::from_value::<ToolApprovalSource>(v.clone()).ok())
                    .or_else(|| {
                        if result_meta
                            .and_then(|m| m.get("policy_blocked"))
                            .and_then(Value::as_str)
                            == Some("plan")
                        {
                            Some(ToolApprovalSource::BlockedInPlan)
                        } else if let Some(rule) = result_meta
                            .and_then(|m| m.get("approved_by_rule"))
                            .and_then(Value::as_str)
                        {
                            Some(ToolApprovalSource::AllowedByRule {
                                rule: rule.to_owned(),
                            })
                        } else if exec_row.as_ref().is_some_and(|(s, _)| s == "denied")
                            || result_meta.and_then(|m| m.get("status")).and_then(Value::as_str)
                                == Some("denied")
                        {
                            Some(ToolApprovalSource::Denied)
                        } else if exec_row.as_ref().is_some_and(|(s, _)| s == "approved") {
                            Some(ToolApprovalSource::ApprovedOnce)
                        } else if result_node.is_some() {
                            Some(ToolApprovalSource::Auto)
                        } else {
                            None
                        }
                    });

                step.tool_calls.push(TurnToolCallDetail {
                    call_node_id: node.id,
                    result_node_id: result_node.map(|r| r.id),
                    call_id: node.call_id.clone(),
                    tool,
                    args,
                    output,
                    output_total_bytes,
                    output_truncated,
                    is_error,
                    exit_code,
                    duration_ms,
                    approval_source,
                    changed_file: step_file_refs.get(&node.id).cloned(),
                });
            }
            _ => {}
        }
    }

    let mut files = Vec::with_capacity(file_ranges.len());
    for (file_path, (before_hash, after_hash, call_node_ids)) in file_ranges {
        let diff = compute_file_diff(
            conn,
            &file_path,
            before_hash.as_deref(),
            after_hash.as_deref(),
        )?;
        files.push(TurnFileDiff {
            diff,
            call_node_ids,
        });
    }

    let turn_node = &turn_slice[0];
    Ok(TurnDetailView {
        turn_node_id,
        tip_node_id: resolved_tip,
        branch_id: resolved_branch_id,
        prompt: if is_solo_session_send(turn_node.kind, turn_node.meta.as_ref()) {
            session_send_detail(turn_node.meta.as_ref())
        } else {
            turn_node.body.clone()
        },
        created_ms: turn_node.created_ms,
        bookmark_label: labels.get(&turn_node_id).cloned(),
        summary,
        steps,
        files,
    })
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
