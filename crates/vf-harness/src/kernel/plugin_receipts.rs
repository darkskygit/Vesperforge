//! Read-only plugin history derived from committed tool results.

use rusqlite::{Connection, params};
use serde_json::Value;
use vf_harness_proto::tree::{PluginReceipt, ReceiptAttachment, ReceiptQuery};

use super::{KernelError, SessionKernel, db};

pub(super) fn index(
    conn: &Connection,
    call: i64,
    plugin: &str,
    tool: &str,
    session: i64,
    branch: &str,
    status: &str,
    result: i64,
) -> Result<(), KernelError> {
    conn.execute(
        "INSERT INTO plugin_receipt_index VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, json_object('result_node_id', ?8))
         ON CONFLICT(call_node_id) DO UPDATE SET status=excluded.status, created_ms=excluded.created_ms,
             summary_json=excluded.summary_json",
        params![call, plugin, tool, session, branch, status, db::now_ms(), result],
    )?;
    Ok(())
}

fn json(row: &rusqlite::Row<'_>, column: usize) -> rusqlite::Result<Option<Value>> {
    row.get::<_, Option<String>>(column)?
        .map(|serialized| {
            serde_json::from_str(&serialized)
                .map_err(|error| rusqlite::Error::FromSqlConversionFailure(column, rusqlite::types::Type::Text, Box::new(error)))
        })
        .transpose()
}

impl SessionKernel {
    /// The host binds `plugin` to the caller's registered identity.
    pub fn plugin_receipts(&self, plugin: &str, query: &ReceiptQuery) -> Result<Vec<PluginReceipt>, KernelError> {
        self.session_plugin_receipts(plugin, query, None)
    }

    pub(super) fn session_plugin_receipts(&self, plugin: &str, query: &ReceiptQuery, session: Option<&str>) -> Result<Vec<PluginReceipt>, KernelError> {
        super::plugin_docs::validate_name(plugin)?;
        self.with_db(|conn| {
            let tx = conn.transaction()?;
            let mut select = tx.prepare_cached(
                "SELECT r.call_node_id, s.uid, r.branch_id, r.tool_name, r.status, r.created_ms, r.summary_json
                 FROM plugin_receipt_index r JOIN session s ON s.id=r.session_id
                 WHERE r.plugin_id=?1 AND (r.created_ms,r.call_node_id)<(?2,?3)
                 AND (?4 IS NULL OR r.tool_name=?4) AND (?5 IS NULL OR r.status=?5)
                 AND (NOT ?6 OR EXISTS (
                    SELECT 1 FROM node_blob b JOIN blob_pin p ON p.content_hash=b.content_hash AND p.plugin_id=r.plugin_id
                    WHERE b.node_id=json_extract(r.summary_json,'$.result_node_id') AND b.audience!='model_only'
                 ))
                 AND (?8 IS NULL OR s.uid=?8)
                 ORDER BY r.created_ms DESC,r.call_node_id DESC LIMIT ?7",
            )?;
            let mut bindings = tx.prepare_cached(
                "SELECT lower(hex(b.content_hash)), b.mime, p.plugin_id IS NOT NULL, m.meta_json
                 FROM node_blob b LEFT JOIN blob_pin p ON p.content_hash=b.content_hash AND p.plugin_id=?1
                 LEFT JOIN blob_meta m ON m.content_hash=b.content_hash WHERE b.node_id=?2 AND b.audience!='model_only' ORDER BY b.slot",
            )?;
            let rows = select.query_map(params![
                plugin, query.before_ms.unwrap_or(i64::MAX), query.before_node_id.unwrap_or(i64::MAX),
                query.tool_name, query.status, query.pinned_only, query.limit.min(100), session
            ], |row| {
                let summary = json(row, 6)?.unwrap_or_default();
                let attachments = bindings.query_map(params![plugin, summary["result_node_id"].as_i64()], |row| {
                    Ok(ReceiptAttachment { blob_hash: row.get(0)?, mime: row.get(1)?, pinned: row.get(2)?, meta: json(row, 3)? })
                })?.collect::<rusqlite::Result<_>>()?;
                Ok(PluginReceipt {
                    call_node_id: row.get(0)?, session_uid: row.get(1)?, branch_id: row.get(2)?,
                    tool_name: row.get(3)?, status: row.get(4)?, created_ms: row.get(5)?, summary, attachments,
                })
            })?;
            Ok(rows.collect::<rusqlite::Result<_>>()?)
        })
    }
}
