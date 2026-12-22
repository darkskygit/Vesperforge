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

/// Limits what a list or a view patch carries for one attachment.
const SUMMARY_BYTES: usize = 1024;
const SUMMARY_TEXT_BYTES: usize = 96;
/// Encoded receipts fill a page up to this size, so a reply stays far below the service frame limit.
const PAGE_BYTES: usize = 2 * 1024 * 1024;

/// Keeps only the ordinal of each image in its result node. `node_blob_meta` holds the metadata.
pub(super) fn attach_image_meta(result: &mut Value, attachments: &[ToolAttachment]) {
    let ordinals: serde_json::Map<String, Value> = attachments.iter().enumerate().filter_map(|(slot, attachment)| {
        let ordinal = attachment.meta.as_ref()?["ordinal"].as_u64()?;
        Some((format!("attachment:{slot:03}"), json!({"ordinal": ordinal})))
    }).collect();
    if !ordinals.is_empty() { result["attachment_meta"] = Value::Object(ordinals); }
}

/// Summary of an image whose plugin chose the fields its views show.
pub(super) fn image_summary(ordinal: u64, result: &Value, display: &Value) -> Value {
    let pick = |value: &Value, fields: &[&str]| -> serde_json::Map<String, Value> {
        fields.iter().filter_map(|field| Some(((*field).to_owned(), value.get(field)?.clone()))).collect()
    };
    let mut shown = pick(result, &["seed", "width", "height"]);
    let effective = pick(&result["effective"], &["model", "width", "height", "steps", "cfg", "sampler", "scale"]);
    if !effective.is_empty() { shown.insert("effective".into(), Value::Object(effective)); }
    json!({"ordinal": ordinal, "result": shown, "provenance": display})
}

/// Returns `value` unchanged within 1 KiB. A larger value keeps its scalars, shortest first, then
/// those of its nested objects. Long arrays are left out and long strings are cut.
pub(super) fn outline(value: &Value) -> Value {
    fn keep(value: &Value, left: &mut usize) -> Value {
        let Value::Object(members) = value else { return Value::Null };
        let mut members: Vec<_> = members.iter()
            .map(|(key, member)| (member.is_object(), member.to_string().len(), key, member))
            .filter(|(_, len, _, member)| !member.is_array() || *len <= SUMMARY_TEXT_BYTES).collect();
        members.sort_by_key(|(nested, len, key, _)| (*nested, *len, *key));
        let mut objects = members.iter().filter(|(nested, ..)| *nested).count();
        let mut kept = serde_json::Map::new();
        for (nested, _, key, member) in members {
            let shown = match member {
                Value::String(text) if text.len() > SUMMARY_TEXT_BYTES => {
                    let mut end = SUMMARY_TEXT_BYTES;
                    while !text.is_char_boundary(end) { end -= 1; }
                    Value::String(format!("{}…", &text[..end]))
                }
                member if !nested => member.clone(),
                _ => Value::Object(Default::default()),
            };
            // The key, its quotes, a colon and a comma.
            let cost = Value::from(key.as_str()).to_string().len() + shown.to_string().len() + 2;
            if cost > *left { continue; }
            *left -= cost;
            kept.insert(key.clone(), if nested {
                // Objects share the rest, so a long one leaves room for the others.
                let share = *left / objects;
                objects -= 1;
                let mut rest = share;
                let inner = keep(member, &mut rest);
                *left -= share - rest;
                inner
            } else { shown });
        }
        Value::Object(kept)
    }
    if value.to_string().len() <= SUMMARY_BYTES { return value.clone(); }
    keep(value, &mut (SUMMARY_BYTES - 2))
}

/// Which metadata a receipt read returns for its attachments.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Detail { Summary, Full }

/// What one read returns: the metadata detail, the encoded size of a page and the slot to continue after.
#[derive(Clone, Copy)]
pub(super) struct Page<'a> { detail: Detail, bytes: usize, after_slot: Option<&'a str> }

impl<'a> Page<'a> {
    const SUMMARY: Page<'static> = Page { detail: Detail::Summary, bytes: usize::MAX, after_slot: None };

    pub(super) fn new(detail: Detail, after_slot: Option<&'a str>) -> Self {
        Self { detail, bytes: PAGE_BYTES, after_slot }
    }
}

/// Where the next page of receipts starts. `after_slot` continues inside that receipt.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub(super) struct NextReceipts {
    before_ms: i64,
    before_node_id: i64,
    after_slot: Option<String>,
}

/// Bytes of `value` in a JSON list, with the comma after it.
fn encoded_len(value: &impl serde::Serialize) -> Result<usize, KernelError> {
    Ok(serde_json::to_string(value).map_err(|error| KernelError::Invalid(error.to_string()))?.len() + 1)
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

// Joins the metadata of slot `b` as `s`. Only a slot of an older build, which has no row of its own,
// reads `blob_meta` by content hash. Listing, lookup and deletion share this rule.
macro_rules! slot_meta {
    () => {
        "LEFT JOIN node_blob_meta s ON s.node_id=b.node_id AND s.slot=b.slot
         LEFT JOIN blob_meta m ON m.content_hash=b.content_hash AND s.node_id IS NULL"
    };
}

fn receipt_attachments(conn: &Connection) -> rusqlite::Result<rusqlite::CachedStatement<'_>> {
    conn.prepare_cached(
        concat!("SELECT lower(hex(b.content_hash)), b.mime, p.plugin_id IS NOT NULL,
            CASE WHEN ?5 THEN s.meta_json ELSE s.summary_json END,
            CASE WHEN s.node_id IS NULL THEN
                COALESCE(json_extract(n.meta_json,'$.attachment_meta.' || json_quote(b.slot)),m.meta_json) END,
            sz.width,sz.height,b.slot
         FROM node_blob b JOIN node n ON n.id=b.node_id
         ", slot_meta!(), "
         LEFT JOIN blob_pin p ON p.content_hash=b.content_hash AND p.plugin_id=?1
         LEFT JOIN blob_image_size sz ON sz.content_hash=b.content_hash
         WHERE b.node_id=?2 AND b.audience!='model_only' AND (?3 IS NULL OR b.slot=?3)
         AND (NOT ?4 OR p.plugin_id IS NOT NULL) AND (?6 IS NULL OR b.slot>?6)
         ORDER BY b.slot"),
    )
}

fn read_attachment(row: &rusqlite::Row<'_>, call: i64, detail: Detail) -> rusqlite::Result<ReceiptAttachment> {
    let meta = match json(row, 3)? {
        Some(meta) => (!meta.is_null()).then_some(meta),
        // An older build kept the full metadata in the result node or by content hash.
        None if detail == Detail::Summary => json(row, 4)?.as_ref().map(outline),
        None => json(row, 4)?,
    };
    Ok(ReceiptAttachment {
        call_node_id: Some(call), blob_hash: row.get(0)?, mime: row.get(1)?, pinned: row.get(2)?,
        meta, width: row.get(5)?, height: row.get(6)?,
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
        concat!("SELECT r.call_node_id, b.node_id, b.slot, p.plugin_id IS NOT NULL
         FROM plugin_receipt_index r JOIN session s ON s.id=r.session_id
         JOIN node_blob b ON b.node_id=json_extract(r.summary_json,'$.result_node_id')
         JOIN node n ON n.id=b.node_id
         ", slot_meta!(), "
         LEFT JOIN blob_pin p ON p.content_hash=b.content_hash AND p.plugin_id=r.plugin_id
         WHERE r.plugin_id=?1 AND (?2 IS NULL OR s.workspace_root=?2) AND (?4 IS NULL OR s.uid=?4)
         AND n.kind='tool_result' AND b.slot GLOB 'attachment:*'
         AND b.audience!='model_only' AND (b.content_hash=?3 OR
            json_extract(COALESCE(json_extract(n.meta_json,'$.attachment_meta.' || json_quote(b.slot)),
                m.meta_json),'$.ordinal')=?3)
         ORDER BY r.created_ms DESC,r.call_node_id DESC,b.slot LIMIT 1"),
    )?.query_row(params![plugin, workspace, selector, session], |row| Ok(MatchedAttachment {
        call: row.get(0)?, node: row.get(1)?, slot: row.get(2)?, pinned: row.get(3)?,
    })).optional()?)
}

impl SessionKernel {
    /// The first page of receipts with full metadata. The host binds `plugin` to the caller's registered identity.
    pub fn plugin_receipts(&self, plugin: &str, query: &ReceiptQuery) -> Result<Vec<PluginReceipt>, KernelError> {
        Ok(self.read_plugin_receipts(plugin, query, None, None, None, Page::new(Detail::Full, None))?.0)
    }

    pub(super) fn session_plugin_receipts(&self, plugin: &str, query: &ReceiptQuery, session: Option<&str>) -> Result<Vec<PluginReceipt>, KernelError> {
        Ok(self.read_plugin_receipts(plugin, query, session, None, None, Page::SUMMARY)?.0)
    }

    pub(super) fn workspace_plugin_receipts(&self, plugin: &str, query: &ReceiptQuery, root: Option<&Path>, page: Page<'_>)
        -> Result<(Vec<PluginReceipt>, Option<NextReceipts>), KernelError>
    {
        self.read_plugin_receipts(plugin, query, None, root, None, page)
    }

    fn read_plugin_receipts(&self, plugin: &str, query: &ReceiptQuery, session: Option<&str>, root: Option<&Path>, call: Option<i64>, page: Page<'_>)
        -> Result<(Vec<PluginReceipt>, Option<NextReceipts>), KernelError>
    {
        super::plugin_docs::validate_name(plugin)?;
        let workspace = root.map(Path::to_string_lossy);
        self.with_db(|conn| {
            let tx = conn.transaction()?;
            Self::query_plugin_receipts(&tx, plugin, query, session, workspace.as_deref(), call, page)
        })
    }

    fn query_plugin_receipts(tx: &Connection, plugin: &str, query: &ReceiptQuery, session: Option<&str>,
        workspace: Option<&str>, call: Option<i64>, Page { detail, bytes, after_slot }: Page<'_>,
    ) -> Result<(Vec<PluginReceipt>, Option<NextReceipts>), KernelError> {
        let session = match (session, query.session_uid.as_deref()) {
            (Some(route), Some(asked)) if route != asked => return Ok((Vec::new(), None)),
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
        let mut rows = select.query(params![
            plugin, query.before_ms.unwrap_or(i64::MAX), query.before_node_id.unwrap_or(i64::MAX),
            query.tool_name, query.status, query.pinned_only, query.limit.min(100), session, query.with_attachments, call, workspace
        ])?;
        let mut receipts = Vec::new();
        let mut size = 0;
        while let Some(row) = rows.next()? {
            let call: i64 = row.get(0)?;
            let created_ms = row.get(5)?;
            let mut summary = json(row, 6)?.unwrap_or_default();
            let args = json(row, 7)?.unwrap_or_default();
            summary["args"] = if detail == Detail::Summary { outline(&args) } else { args };
            summary["session_title"] = json!(row.get::<_, Option<String>>(8)?);
            summary["session_archived"] = json!(row.get::<_, bool>(9)?);
            let mut last_slot = after_slot.filter(|_| query.before_node_id == call.checked_add(1)).map(str::to_owned);
            let mut receipt = PluginReceipt {
                call_node_id: call, session_uid: row.get(1)?, branch_id: row.get(2)?,
                tool_name: row.get(3)?, status: row.get(4)?, created_ms, summary, attachments: Vec::new(),
            };
            size += encoded_len(&receipt)?;
            let mut slots = bindings.query(params![
                plugin, receipt.summary["result_node_id"].as_i64(), None::<&str>, query.pinned_only, detail == Detail::Full, last_slot,
            ])?;
            // The first attachment always fits, so each page moves forward.
            let mut full = size > bytes && !receipts.is_empty();
            while !full && let Some(slot) = slots.next()? {
                let attachment = read_attachment(slot, call, detail)?;
                size += encoded_len(&attachment)?;
                full = size > bytes && !(receipts.is_empty() && receipt.attachments.is_empty());
                if full { break; }
                receipt.attachments.push(attachment);
                last_slot = Some(slot.get(7)?);
            }
            let next = full.then(|| NextReceipts { before_ms: created_ms, before_node_id: call + 1, after_slot: last_slot });
            if next.is_none() || !receipt.attachments.is_empty() { receipts.push(receipt); }
            if next.is_some() { return Ok((receipts, next)); }
        }
        Ok((receipts, None))
    }

    /// Returns the receipt with summaries and the matching attachment with its full metadata.
    /// A `session` limits the lookup to that session's receipts.
    pub(super) fn lookup_plugin_receipt(&self, plugin: &str, root: Option<&Path>, session: Option<&str>, selector: ReceiptSelector)
        -> Result<Option<(PluginReceipt, ReceiptAttachment)>, KernelError>
    {
        let workspace = root.map(Path::to_string_lossy);
        self.with_db(|conn| {
            let tx = conn.transaction()?;
            let Some(matched) = resolve_attachment(&tx, plugin, workspace.as_deref(), session, selector)? else { return Ok(None) };
            let MatchedAttachment { call, node, slot, .. } = matched;
            let receipt = Self::query_plugin_receipts(&tx, plugin, &MEDIA_RECEIPT, None, workspace.as_deref(), Some(call), Page::SUMMARY)?
                .0.pop().ok_or(rusqlite::Error::QueryReturnedNoRows)?;
            let attachment = receipt_attachments(&tx)?
                .query_row(params![plugin, node, slot, false, true, None::<&str>], |row| read_attachment(row, call, Detail::Full))?;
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
            .filter_map(|call| self.read_plugin_receipts(plugin, &query, None, root, Some(call), Page::SUMMARY).ok())
            .flat_map(|(receipts, _)| receipts).collect();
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
    fn outline_keeps_short_fields_of_large_metadata_within_its_limit() {
        let small = json!({"picks": [1], "text": "雪".repeat(300)});
        assert_eq!(outline(&small), small);

        let large = json!({
            "ordinal": 7,
            "result": {"seed": 9, "effective": {"model": "image-a", "steps": 24}},
            "provenance": {
                "recipe_name": "Portraits", "group_meta": ["", "seed 9"], "picks": vec![json!({"text": "雪".repeat(200)}); 40],
                "frozen_request": {"model": "image-a", "prompt": "雪".repeat(40_000)},
                "notes": (0..200).map(|i| (format!("note-{i}"), json!("n".repeat(80)))).collect::<serde_json::Map<_, _>>(),
            },
        });
        let shown = outline(&large);
        assert!(shown.to_string().len() <= SUMMARY_BYTES, "{shown}");
        assert_eq!((&shown["ordinal"], &shown["result"]), (&large["ordinal"], &large["result"]));
        assert_eq!(shown["provenance"]["recipe_name"], "Portraits");
        assert_eq!(shown["provenance"]["group_meta"], json!(["", "seed 9"]));
        assert_eq!(shown["provenance"]["frozen_request"]["model"], "image-a");
        assert_eq!(shown["provenance"]["frozen_request"]["prompt"], format!("{}…", "雪".repeat(32)));
        assert!(shown["provenance"].get("picks").is_none());
    }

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
            &conn, "image-studio", &ReceiptQuery { with_attachments: true, ..MEDIA_RECEIPT }, None, None, None, Page::new(Detail::Full, None),
        ).unwrap().0;
        assert!(media.is_empty());
    }
}
