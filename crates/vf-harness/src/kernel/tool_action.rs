use rusqlite::{Connection, OptionalExtension, Transaction};
use serde_json::{Value, json};
use vf_harness_proto::tree::{Node, NodeKind};

use super::driver::RunStart;
use super::model::{SKIPPED_TEXT, ToolCallReq};
use super::{KernelError, tree};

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
