//! Plugin history derived from committed tool results and their attachment links.

use std::collections::BTreeSet;
use std::path::Path;

use assetpack::Hash32;
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};
use vf_harness_proto::tree::{PluginReceipt, ReceiptAttachment, ReceiptQuery, ToolAttachment};

use super::jobs::ActiveTaskGuard;
use super::{KernelError, SessionKernel, db};

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub(super) struct TaskReceiptSummary {
    pub total: u32,
    pub done: u32,
    pub cancelled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

pub(super) fn index(
    conn: &Connection,
    call: i64,
    plugin: &str,
    tool: &str,
    session: i64,
    branch: &str,
    status: &str,
    result: i64,
    task: Option<&TaskReceiptSummary>,
) -> Result<(), KernelError> {
    let summary = match task {
        Some(task) => json!({ "result_node_id": result, "task": task }),
        None => json!({ "result_node_id": result }),
    };
    conn.execute(
        "INSERT INTO plugin_receipt_index VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
         ON CONFLICT(call_node_id) DO UPDATE SET status=excluded.status, created_ms=excluded.created_ms,
             summary_json=excluded.summary_json",
        params![call, plugin, tool, session, branch, status, db::now_ms(), summary.to_string()],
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

pub(super) enum ReceiptSelector {
    Ordinal(u64),
    BlobHash(Hash32),
}

const MEDIA_RECEIPT: ReceiptQuery = ReceiptQuery {
    before_ms: None, before_node_id: None, tool_name: None, status: None,
    pinned_only: false, with_attachments: true, limit: 1, session_uid: None,
};

fn receipt_attachments(conn: &Connection) -> rusqlite::Result<rusqlite::CachedStatement<'_>> {
    conn.prepare_cached(
        "SELECT lower(hex(b.content_hash)), b.mime, p.plugin_id IS NOT NULL,
            COALESCE(json_extract(n.meta_json,'$.attachment_meta.' || json_quote(b.slot)),m.meta_json),
            sz.width,sz.height
         FROM node_blob b JOIN node n ON n.id=b.node_id
         LEFT JOIN blob_pin p ON p.content_hash=b.content_hash AND p.plugin_id=?1
         LEFT JOIN blob_meta m ON m.content_hash=b.content_hash
         LEFT JOIN blob_image_size sz ON sz.content_hash=b.content_hash
         WHERE b.node_id=?2 AND b.audience!='model_only' AND (?3 IS NULL OR b.slot=?3)
         AND (NOT ?4 OR p.plugin_id IS NOT NULL)
         ORDER BY b.slot",
    )
}

fn read_attachment(row: &rusqlite::Row<'_>, call: i64) -> rusqlite::Result<ReceiptAttachment> {
    Ok(ReceiptAttachment {
        call_node_id: Some(call), blob_hash: row.get(0)?, mime: row.get(1)?, pinned: row.get(2)?,
        meta: json(row, 3)?, width: row.get(4)?, height: row.get(5)?,
    })
}

struct MatchedAttachment {
    call: i64,
    node: i64,
    slot: String,
    pinned: bool,
}

fn resolve_attachment(conn: &Connection, plugin: &str, workspace: Option<&str>, session: Option<&str>, selector: ReceiptSelector)
    -> Result<Option<MatchedAttachment>, KernelError>
{
    let selector = match selector {
        ReceiptSelector::Ordinal(ordinal) => {
            let Ok(ordinal) = i64::try_from(ordinal) else { return Ok(None) };
            rusqlite::types::Value::Integer(ordinal)
        }
        ReceiptSelector::BlobHash(hash) => rusqlite::types::Value::Blob(hash.as_bytes().to_vec()),
    };
    Ok(conn.prepare_cached(
        "SELECT r.call_node_id, b.node_id, b.slot, p.plugin_id IS NOT NULL
         FROM plugin_receipt_index r JOIN session s ON s.id=r.session_id
         JOIN node_blob b ON b.node_id=json_extract(r.summary_json,'$.result_node_id')
         JOIN node n ON n.id=b.node_id
         LEFT JOIN blob_meta m ON m.content_hash=b.content_hash
         LEFT JOIN blob_pin p ON p.content_hash=b.content_hash AND p.plugin_id=r.plugin_id
         WHERE r.plugin_id=?1 AND (?2 IS NULL OR s.workspace_root=?2) AND (?4 IS NULL OR s.uid=?4)
         AND n.kind='tool_result' AND b.slot GLOB 'attachment:*'
         AND b.audience!='model_only' AND (b.content_hash=?3 OR
            json_extract(COALESCE(json_extract(n.meta_json,'$.attachment_meta.' || json_quote(b.slot)),
                m.meta_json),'$.ordinal')=?3)
         ORDER BY r.created_ms DESC,r.call_node_id DESC,b.slot LIMIT 1",
    )?.query_row(params![plugin, workspace, selector, session], |row| Ok(MatchedAttachment {
        call: row.get(0)?, node: row.get(1)?, slot: row.get(2)?, pinned: row.get(3)?,
    })).optional()?)
}

impl SessionKernel {
    /// The host binds `plugin` to the caller's registered identity.
    pub fn plugin_receipts(&self, plugin: &str, query: &ReceiptQuery) -> Result<Vec<PluginReceipt>, KernelError> {
        self.session_plugin_receipts(plugin, query, None)
    }

    pub(super) fn session_plugin_receipts(&self, plugin: &str, query: &ReceiptQuery, session: Option<&str>) -> Result<Vec<PluginReceipt>, KernelError> {
        self.read_plugin_receipts(plugin, query, session, None, None)
    }

    pub(super) fn workspace_plugin_receipts(&self, plugin: &str, query: &ReceiptQuery, root: Option<&Path>)
        -> Result<Vec<PluginReceipt>, KernelError>
    {
        self.read_plugin_receipts(plugin, query, None, root, None)
    }

    fn read_plugin_receipts(&self, plugin: &str, query: &ReceiptQuery, session: Option<&str>, root: Option<&Path>, call: Option<i64>)
        -> Result<Vec<PluginReceipt>, KernelError>
    {
        super::plugin_docs::validate_name(plugin)?;
        let workspace = root.map(Path::to_string_lossy);
        self.with_db(|conn| {
            let tx = conn.transaction()?;
            Self::query_plugin_receipts(&tx, plugin, query, session, workspace.as_deref(), call)
        })
    }

    fn query_plugin_receipts(tx: &Connection, plugin: &str, query: &ReceiptQuery, session: Option<&str>,
        workspace: Option<&str>, call: Option<i64>,
    ) -> Result<Vec<PluginReceipt>, KernelError> {
        let session = match (session, query.session_uid.as_deref()) {
            (Some(route), Some(asked)) if route != asked => return Ok(Vec::new()),
            (route, asked) => route.or(asked),
        };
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
             AND (?11 IS NULL OR s.workspace_root=?11)
             AND (NOT ?9 OR EXISTS (SELECT 1 FROM node_blob b
                WHERE b.node_id=json_extract(r.summary_json,'$.result_node_id') AND b.audience!='model_only'))
             ORDER BY r.created_ms DESC,r.call_node_id DESC LIMIT ?7",
        )?;
        let mut bindings = receipt_attachments(tx)?;
        let rows = select.query_map(params![
            plugin, query.before_ms.unwrap_or(i64::MAX), query.before_node_id.unwrap_or(i64::MAX),
            query.tool_name, query.status, query.pinned_only, query.limit.min(100), session, query.with_attachments, call, workspace
        ], |row| {
            let call = row.get(0)?;
            let mut summary = json(row, 6)?.unwrap_or_default();
            summary["args"] = json(row, 7)?.unwrap_or_default();
            summary["session_title"] = json!(row.get::<_, Option<String>>(8)?);
            summary["session_archived"] = json!(row.get::<_, bool>(9)?);
            let attachments = bindings.query_map(
                params![plugin, summary["result_node_id"].as_i64(), None::<&str>, query.pinned_only],
                |row| read_attachment(row, call),
            )?.collect::<rusqlite::Result<_>>()?;
            Ok(PluginReceipt {
                call_node_id: call, session_uid: row.get(1)?, branch_id: row.get(2)?,
                tool_name: row.get(3)?, status: row.get(4)?, created_ms: row.get(5)?, summary, attachments,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// A `session` limits the lookup to that session's receipts.
    pub(super) fn lookup_plugin_receipt(&self, plugin: &str, root: Option<&Path>, session: Option<&str>, selector: ReceiptSelector)
        -> Result<Option<(PluginReceipt, ReceiptAttachment)>, KernelError>
    {
        let workspace = root.map(Path::to_string_lossy);
        self.with_db(|conn| {
            let tx = conn.transaction()?;
            let Some(matched) = resolve_attachment(&tx, plugin, workspace.as_deref(), session, selector)? else { return Ok(None) };
            let MatchedAttachment { call, node, slot, .. } = matched;
            let receipt = Self::query_plugin_receipts(&tx, plugin, &MEDIA_RECEIPT, None, workspace.as_deref(), Some(call))?
                .pop().ok_or(rusqlite::Error::QueryReturnedNoRows)?;
            let attachment = receipt_attachments(&tx)?
                .query_row(params![plugin, node, slot, false], |row| read_attachment(row, call))?;
            Ok(Some((receipt, attachment)))
        })
    }

    pub(super) fn delete_receipt_attachments(&self, plugin: &str, root: Option<&Path>, selectors: Vec<(Option<String>, ReceiptSelector)>)
        -> Result<usize, KernelError>
    {
        if !(1..=64).contains(&selectors.len()) {
            return Err(KernelError::Invalid("expected one to 64 attachment selectors".into()));
        }
        let workspace = root.map(Path::to_string_lossy);
        let (deleted, calls) = self.write(|tx| {
            let mut slots = BTreeSet::new();
            let mut calls = BTreeSet::new();
            for (session, selector) in selectors {
                let target = resolve_attachment(tx, plugin, workspace.as_deref(), session.as_deref(), selector)?
                    .ok_or_else(|| KernelError::NotFound("plugin receipt attachment".into()))?;
                if target.pinned {
                    return Err(KernelError::Invalid("kept images cannot be deleted; unkeep them first".into()));
                }
                slots.insert((target.node, target.slot));
                calls.insert(target.call);
            }
            let mut deleted = 0;
            for (node, slot) in slots {
                deleted += tx.execute("DELETE FROM node_blob WHERE node_id=?1 AND slot=?2", params![node, slot])?;
            }
            Ok((deleted, calls))
        })?;
        self.patch_media_receipts(root, plugin, calls, None);
        Ok(deleted)
    }

    /// Publishes the receipt of `call`. A task `active` still lists leaves the view in the same patch.
    pub(super) fn patch_media_receipt(&self, plugin: &str, call: i64, active: Option<ActiveTaskGuard<'_>>) {
        if self.inner.registry.is_global_plugin_id(plugin) {
            self.patch_media_receipts(None, plugin, [call], active);
        }
    }

    fn patch_media_receipts(
        &self, root: Option<&Path>, plugin: &str, calls: impl IntoIterator<Item = i64>, active: Option<ActiveTaskGuard<'_>>,
    ) {
        if !self.inner.bus.has_plugin_subscribers(root) { return; }
        let query = ReceiptQuery { with_attachments: false, ..MEDIA_RECEIPT };
        let refreshed: Vec<_> = calls.into_iter()
            .filter_map(|call| self.read_plugin_receipts(plugin, &query, None, root, Some(call)).ok())
            .flatten().collect();
        if refreshed.is_empty() { return; }
        let update = |patch: &mut vf_harness_proto::events::PluginViewPatch| {
            for receipt in refreshed {
                if let Some(previous) = patch.media_receipts.iter_mut()
                    .find(|previous| previous.call_node_id == receipt.call_node_id)
                {
                    *previous = receipt;
                } else {
                    patch.media_receipts.push(receipt);
                }
            }
        };
        match active {
            Some(active) => active.hand_off(update),
            None => self.patch_view(root, plugin, update),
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
        if let Some(call) = call { self.patch_media_receipt(plugin, call, None); }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_harness_proto::tree::AttachmentAudience;

    #[test]
    fn model_only_attachment_is_visible_only_when_audiences_include_it() {
        let hash = "aa".repeat(32);
        let mut conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(super::super::db::SCHEMA).unwrap();
        let look_result = super::super::db::write_tx(&mut conn, |tx| -> Result<i64, KernelError> {
            tx.execute("INSERT INTO session (id, uid, workspace_root, created_ms) VALUES (1, 's1', '/tmp', 1)", [])?;
            let call = super::super::tree::insert_node(tx, 1, super::super::tree::NewNode {
                parent: None, gen_id: None, kind: vf_harness_proto::tree::NodeKind::ToolCall,
                call_node_id: None, call_id: Some("look-1"), body: "", meta: Some(json!({"tool": "studio.look"})),
            })?;
            let result = super::super::tree::insert_node(tx, 1, super::super::tree::NewNode {
                parent: Some(call), gen_id: None, kind: vf_harness_proto::tree::NodeKind::ToolResult,
                call_node_id: Some(call), call_id: Some("look-1"), body: "Inspected #1",
                meta: Some(json!({"tool": "studio.look", "is_error": false, "plugin_id": "image-studio"})),
            })?;
            let raw_hash = super::super::blob::parse_hash(&hash)?;
            tx.execute(
                "INSERT INTO node_blob (node_id, slot, recipe_hash, content_hash, mime, byte_len, audience)
                 VALUES (?1, 'attachment:000', ?2, ?2, 'image/png', 16, 'model_only')",
                params![result, raw_hash.as_bytes().as_slice()],
            )?;
            index(tx, call, "image-studio", "studio.look", 1, "main", "done", result, None)?;
            Ok(result)
        }).unwrap();

        let hidden = super::super::tree::node(&conn, "s1", look_result).unwrap();
        assert!(hidden.blobs.is_empty());

        let shown = super::super::tree::node_with_audiences(&conn, "s1", look_result, true).unwrap();
        assert_eq!(shown.blobs.len(), 1);
        assert_eq!(shown.blobs[0].content_hash, hash);
        assert_eq!(shown.blobs[0].audience, Some(AttachmentAudience::ModelOnly));

        let media = SessionKernel::query_plugin_receipts(
            &conn, "image-studio", &ReceiptQuery { with_attachments: true, ..MEDIA_RECEIPT }, None, None, None,
        ).unwrap();
        assert!(media.is_empty());
    }
}
