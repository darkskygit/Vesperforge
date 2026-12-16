//! Read-only plugin history derived from committed tool results.

use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};
use vf_harness_proto::tree::{PluginReceipt, ReceiptAttachment, ReceiptQuery, ToolAttachment};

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

pub(super) fn attach_image_meta(result: &mut Value, attachments: &[ToolAttachment]) {
    let snapshots: serde_json::Map<String, Value> = attachments.iter().enumerate().filter_map(|(slot, attachment)| {
        let meta = attachment.meta.as_ref().filter(|value| value["ordinal"].is_u64())?;
        Some((format!("attachment:{slot:03}"), meta.clone()))
    }).collect();
    if !snapshots.is_empty() { result["attachment_meta"] = Value::Object(snapshots); }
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
        self.read_plugin_receipts(plugin, query, session, None)
    }

    fn read_plugin_receipts(&self, plugin: &str, query: &ReceiptQuery, session: Option<&str>, call: Option<i64>)
        -> Result<Vec<PluginReceipt>, KernelError>
    {
        super::plugin_docs::validate_name(plugin)?;
        self.with_db(|conn| {
            let tx = conn.transaction()?;
            let mut select = tx.prepare_cached(
                "SELECT r.call_node_id, s.uid, r.branch_id, r.tool_name, r.status, r.created_ms, r.summary_json,
                        e.final_args_json,s.title,s.archived
                 FROM plugin_receipt_index r JOIN session s ON s.id=r.session_id
                 LEFT JOIN exec e ON e.call_node_id=r.call_node_id
                 WHERE r.plugin_id=?1 AND (r.created_ms,r.call_node_id)<(?2,?3)
                 AND (?4 IS NULL OR r.tool_name=?4) AND (?5 IS NULL OR r.status=?5)
                 AND (NOT ?6 OR EXISTS (
                    SELECT 1 FROM node_blob b JOIN blob_pin p ON p.content_hash=b.content_hash AND p.plugin_id=r.plugin_id
                    WHERE b.node_id=json_extract(r.summary_json,'$.result_node_id') AND b.audience!='model_only'
                 ))
                 AND (?8 IS NULL OR s.uid=?8) AND (?10 IS NULL OR r.call_node_id=?10)
                 AND (NOT ?9 OR EXISTS (SELECT 1 FROM node_blob b
                    WHERE b.node_id=json_extract(r.summary_json,'$.result_node_id') AND b.audience!='model_only'))
                 ORDER BY r.created_ms DESC,r.call_node_id DESC LIMIT ?7",
            )?;
            let mut bindings = tx.prepare_cached(
                "SELECT lower(hex(b.content_hash)), b.mime, p.plugin_id IS NOT NULL,
                    COALESCE(json_extract(n.meta_json,'$.attachment_meta.' || json_quote(b.slot)),m.meta_json),
                    sz.width,sz.height
                 FROM node_blob b JOIN node n ON n.id=b.node_id
                 LEFT JOIN blob_pin p ON p.content_hash=b.content_hash AND p.plugin_id=?1
                 LEFT JOIN blob_meta m ON m.content_hash=b.content_hash
                 LEFT JOIN blob_image_size sz ON sz.content_hash=b.content_hash
                 WHERE b.node_id=?2 AND b.audience!='model_only' ORDER BY b.slot",
            )?;
            let rows = select.query_map(params![
                plugin, query.before_ms.unwrap_or(i64::MAX), query.before_node_id.unwrap_or(i64::MAX),
                query.tool_name, query.status, query.pinned_only, query.limit.min(100), session, query.with_attachments, call
            ], |row| {
                let mut summary = json(row, 6)?.unwrap_or_default();
                summary["args"] = json(row, 7)?.unwrap_or_default();
                summary["session_title"] = json!(row.get::<_, Option<String>>(8)?);
                summary["session_archived"] = json!(row.get::<_, bool>(9)?);
                let attachments = bindings.query_map(params![plugin, summary["result_node_id"].as_i64()], |row| {
                    Ok(ReceiptAttachment { blob_hash: row.get(0)?, mime: row.get(1)?, pinned: row.get(2)?, meta: json(row, 3)?, width: row.get(4)?, height: row.get(5)? })
                })?.collect::<rusqlite::Result<_>>()?;
                Ok(PluginReceipt {
                    call_node_id: row.get(0)?, session_uid: row.get(1)?, branch_id: row.get(2)?,
                    tool_name: row.get(3)?, status: row.get(4)?, created_ms: row.get(5)?, summary, attachments,
                })
            })?;
            Ok(rows.collect::<rusqlite::Result<_>>()?)
        })
    }

    pub(super) fn patch_media_receipt(&self, plugin: &str, call: i64) {
        if !self.inner.registry.is_global_plugin_id(plugin) || !self.inner.bus.has_plugin_subscribers(None) { return; }
        let query = ReceiptQuery { before_ms: None, before_node_id: None, tool_name: None,
            status: None, pinned_only: false, with_attachments: true, limit: 1 };
        if let Ok(receipts) = self.read_plugin_receipts(plugin, &query, None, Some(call)) {
            self.patch_global_view(plugin, |patch| {
                for receipt in receipts {
                    if let Some(previous) = patch.media_receipts.iter_mut()
                        .find(|previous| previous.call_node_id == receipt.call_node_id)
                    {
                        *previous = receipt;
                    } else {
                        patch.media_receipts.push(receipt);
                    }
                }
            });
        }
    }

    pub(super) fn patch_pinned_receipt(&self, plugin: &str, hash: &str) -> Result<(), KernelError> {
        if !self.inner.registry.is_global_plugin_id(plugin) || !self.inner.bus.has_plugin_subscribers(None) {
            return Ok(());
        }
        let hash = super::blob::parse_hash(hash)?;
        let call = self.with_db(|conn| Ok(conn.query_row(
            "SELECT r.call_node_id FROM plugin_receipt_index r
             WHERE r.plugin_id=?1 AND EXISTS (SELECT 1 FROM node_blob b WHERE
                b.node_id=json_extract(r.summary_json,'$.result_node_id') AND b.content_hash=?2
                AND b.audience!='model_only')
             ORDER BY r.created_ms DESC,r.call_node_id DESC LIMIT 1",
            params![plugin, hash.as_bytes().as_slice()], |row| row.get::<_, i64>(0),
        ).optional()?))?;
        if let Some(call) = call { self.patch_media_receipt(plugin, call); }
        Ok(())
    }

}
