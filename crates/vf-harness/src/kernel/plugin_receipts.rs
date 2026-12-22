//! Plugin history derived from committed tool results, finished global tasks and their attachment links.

use std::collections::BTreeSet;
use std::path::Path;

use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};
use vf_harness_proto::tree::{PluginReceipt, PluginTaskReceipt, ReceiptAttachment, ReceiptQuery, ToolAttachment};

use super::jobs::{ActiveTaskGuard, TaskKey};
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
    #[serde(skip_serializing_if = "Option::is_none")]
    before_task_id: Option<String>,
    after_slot: Option<String>,
}

/// A row of the merged history. The fields tell the two kinds apart.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
#[serde(untagged)]
pub enum Receipt {
    Chat(PluginReceipt),
    Task(PluginTaskReceipt),
}

impl Receipt {
    fn attachments(&mut self) -> &mut Vec<ReceiptAttachment> {
        match self { Self::Chat(receipt) => &mut receipt.attachments, Self::Task(receipt) => &mut receipt.attachments }
    }

    /// Where a page continues: after this row, or inside it after `sent`, its last slot on this page.
    fn next(&self, inside: bool, sent: Option<String>) -> NextReceipts {
        match self {
            Self::Chat(chat) => NextReceipts {
                before_ms: chat.created_ms, before_node_id: chat.call_node_id + i64::from(inside), before_task_id: None, after_slot: sent },
            Self::Task(task) => NextReceipts {
                before_ms: task.created_ms, before_node_id: 0, before_task_id: Some(task.task_id.clone()), after_slot: inside.then(|| sent.unwrap_or_default()) },
        }
    }
}

/// Bytes of `value` in a JSON list, with the comma after it.
fn encoded_len(value: &impl serde::Serialize) -> Result<usize, KernelError> {
    Ok(serde_json::to_string(value).map_err(|error| KernelError::Invalid(error.to_string()))?.len() + 1)
}

pub(super) fn json(row: &rusqlite::Row<'_>, column: usize) -> rusqlite::Result<Option<Value>> {
    row.get::<_, Option<String>>(column)?
        .map(|serialized| {
            serde_json::from_str(&serialized)
                .map_err(|error| rusqlite::Error::FromSqlConversionFailure(column, rusqlite::types::Type::Text, Box::new(error)))
        })
        .transpose()
}

/// Names one image by its ordinal or content hash. Global tasks count only with `include_global`.
pub(super) struct ReceiptSelector {
    pub session: Option<String>,
    pub include_global: bool,
    pub image: rusqlite::types::Value,
}

const MEDIA_RECEIPT: ReceiptQuery = ReceiptQuery {
    before_ms: None, before_node_id: None, before_task_id: None, tool_name: None, status: None,
    pinned_only: false, with_attachments: true, limit: 1, session_uid: None, include_global: false,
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

/// `receipt_attachments` for a chat and the same columns and parameters for a global task.
fn attachments_of(conn: &Connection, key: TaskKey) -> rusqlite::Result<rusqlite::CachedStatement<'_>> {
    if let TaskKey::Chat(_) = key { return receipt_attachments(conn); }
    conn.prepare_cached(
        "SELECT lower(hex(b.content_hash)), b.mime, p.plugin_id IS NOT NULL,
            CASE WHEN ?5 THEN b.meta_json ELSE b.summary_json END, NULL, sz.width, sz.height, b.slot_id, t.task_id
         FROM plugin_task_blob b JOIN plugin_task t ON t.seq=b.task
         LEFT JOIN blob_pin p ON p.content_hash=b.content_hash AND p.plugin_id=?1
         LEFT JOIN blob_image_size sz ON sz.content_hash=b.content_hash
         WHERE b.task=?2 AND (?3 IS NULL OR b.slot_id=?3)
         AND (NOT ?4 OR p.plugin_id IS NOT NULL) AND (?6 IS NULL OR b.slot_id>?6)
         ORDER BY b.slot_id",
    )
}

fn read_attachment(row: &rusqlite::Row<'_>, key: TaskKey, detail: Detail) -> rusqlite::Result<ReceiptAttachment> {
    let meta = match json(row, 3)? {
        Some(meta) => (!meta.is_null()).then_some(meta),
        // An older build kept the full metadata in the result node or by content hash.
        None if detail == Detail::Summary => json(row, 4)?.as_ref().map(outline),
        None => json(row, 4)?,
    };
    let (call_node_id, task_id) = match key { TaskKey::Chat(call) => (Some(call), None), TaskKey::Global(_) => (None, Some(row.get(8)?)) };
    Ok(ReceiptAttachment {
        call_node_id, task_id, blob_hash: row.get(0)?, mime: row.get(1)?, pinned: row.get(2)?,
        meta, width: row.get(5)?, height: row.get(6)?,
    })
}

struct MatchedAttachment {
    key: TaskKey,
    created_ms: i64,
    /// The result node of a chat or the row of a global task.
    node: i64,
    slot: String,
    pinned: bool,
}

/// The newest match. A chat row comes first in its millisecond.
fn resolve_attachment(conn: &Connection, plugin: &str, workspace: Option<&str>, selector: &ReceiptSelector)
    -> Result<Option<MatchedAttachment>, KernelError>
{
    let ReceiptSelector { session, include_global, image } = selector;
    let chat = conn.prepare_cached(
        concat!("SELECT r.call_node_id, b.node_id, b.slot, p.plugin_id IS NOT NULL, r.created_ms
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
    )?.query_row(params![plugin, workspace, image, session], |row| Ok(MatchedAttachment {
        key: TaskKey::Chat(row.get(0)?), node: row.get(1)?, slot: row.get(2)?, pinned: row.get(3)?, created_ms: row.get(4)?,
    })).optional()?;
    // A session or a workspace never reaches the images of a global task.
    if !include_global || session.is_some() || workspace.is_some() { return Ok(chat); }
    let task = conn.prepare_cached(
        "SELECT t.seq, b.slot_id, p.plugin_id IS NOT NULL, t.finished_ms
         FROM plugin_task_blob b JOIN plugin_task t ON t.seq=b.task
         LEFT JOIN blob_pin p ON p.content_hash=b.content_hash AND p.plugin_id=t.plugin_id
         WHERE t.plugin_id=?1 AND t.finished_ms IS NOT NULL AND (b.content_hash=?2 OR b.ordinal=?2)
         ORDER BY t.finished_ms DESC, t.task_id DESC, b.slot_id LIMIT 1",
    )?.query_row(params![plugin, image], |row| Ok(MatchedAttachment {
        key: TaskKey::Global(row.get(0)?), node: row.get(0)?, slot: row.get(1)?, pinned: row.get(2)?, created_ms: row.get(3)?,
    })).optional()?;
    Ok(chat.into_iter().chain(task).reduce(|chat, task| if task.created_ms > chat.created_ms { task } else { chat }))
}

impl SessionKernel {
    /// The chat receipts of the first page with full metadata. The host binds `plugin` to the caller's registered identity.
    pub fn plugin_receipts(&self, plugin: &str, query: &ReceiptQuery) -> Result<Vec<PluginReceipt>, KernelError> {
        let query = &ReceiptQuery { include_global: false, ..query.clone() };
        let page = self.read_plugin_receipts(plugin, query, None, None, None, Page::new(Detail::Full, None))?.0;
        Ok(page.into_iter().filter_map(|receipt| if let Receipt::Chat(chat) = receipt { Some(chat) } else { None }).collect())
    }

    pub(super) fn session_plugin_receipts(&self, plugin: &str, query: &ReceiptQuery, session: Option<&str>) -> Result<Vec<Receipt>, KernelError> {
        Ok(self.read_plugin_receipts(plugin, query, session, None, None, Page::SUMMARY)?.0)
    }

    pub(super) fn workspace_plugin_receipts(&self, plugin: &str, query: &ReceiptQuery, root: Option<&Path>, page: Page<'_>)
        -> Result<(Vec<Receipt>, Option<NextReceipts>), KernelError>
    {
        self.read_plugin_receipts(plugin, query, None, root, None, page)
    }

    fn read_plugin_receipts(&self, plugin: &str, query: &ReceiptQuery, session: Option<&str>, root: Option<&Path>, only: Option<TaskKey>, page: Page<'_>)
        -> Result<(Vec<Receipt>, Option<NextReceipts>), KernelError>
    {
        super::plugin_docs::validate_name(plugin)?;
        let workspace = root.map(Path::to_string_lossy);
        self.with_db(|conn| {
            let tx = conn.transaction()?;
            Self::query_plugin_receipts(&tx, plugin, query, session, workspace.as_deref(), only, page)
        })
    }

    fn query_plugin_receipts(tx: &Connection, plugin: &str, query: &ReceiptQuery, session: Option<&str>,
        workspace: Option<&str>, only: Option<TaskKey>, Page { detail, bytes, after_slot }: Page<'_>,
    ) -> Result<(Vec<Receipt>, Option<NextReceipts>), KernelError> {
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
             AND (?11 IS NULL OR s.workspace_root=?11) AND ?12
             AND (NOT ?9 OR EXISTS (SELECT 1 FROM node_blob b
                WHERE b.node_id=json_extract(r.summary_json,'$.result_node_id') AND b.audience!='model_only'))
             ORDER BY r.created_ms DESC,r.call_node_id DESC LIMIT ?7",
        )?;
        let args = |row: &rusqlite::Row<'_>, column| json(row, column).map(Option::unwrap_or_default)
            .map(|args| if detail == Detail::Summary { outline(&args) } else { args });
        let before_ms = query.before_ms.unwrap_or(i64::MAX);
        // Tasks follow the chat rows of their millisecond, so a task cursor leaves those rows out.
        let before_node_id = query.before_node_id.unwrap_or(if query.before_task_id.is_some() { 0 } else { i64::MAX });
        let limit = query.limit.min(100);
        let call = only.and_then(|key| if let TaskKey::Chat(call) = key { Some(call) } else { None });
        let task = only.and_then(|key| if let TaskKey::Global(task) = key { Some(task) } else { None });
        let mut chats = select.query_map(params![
            plugin, before_ms, before_node_id, query.tool_name, query.status, query.pinned_only,
            limit, session, query.with_attachments, call, workspace, task.is_none(),
        ], |row| {
            let mut summary = json(row, 6)?.unwrap_or_default();
            summary["args"] = args(row, 7)?;
            summary["session_title"] = json!(row.get::<_, Option<String>>(8)?);
            summary["session_archived"] = json!(row.get::<_, bool>(9)?);
            let call = row.get(0)?;
            let created_ms: i64 = row.get(5)?;
            Ok((created_ms, TaskKey::Chat(call), summary["result_node_id"].as_i64(), Receipt::Chat(PluginReceipt {
                call_node_id: call, session_uid: row.get(1)?, branch_id: row.get(2)?,
                tool_name: row.get(3)?, status: row.get(4)?, created_ms, summary, attachments: Vec::new(),
            })))
        })?.peekable();
        // A session or a workspace never sees a task.
        let shown = task.is_some() || query.include_global && session.is_none() && workspace.is_none();
        // The page includes the task it continues in, or without a task every one of the millisecond.
        let before_task = match &query.before_task_id {
            Some(id) => id.clone() + if after_slot.is_some() { "\x01" } else { "" },
            None => char::MAX.into(),
        };
        let mut select = tx.prepare_cached(
            "SELECT t.seq, t.task_id, t.tool_name, t.status, t.finished_ms, t.summary_json, t.args_json
             FROM plugin_task t
             WHERE ?1 AND t.plugin_id=?2 AND t.finished_ms IS NOT NULL AND (t.finished_ms,t.task_id)<(?3,?4)
             AND (?5 IS NULL OR t.tool_name=?5) AND (?6 IS NULL OR t.status=?6) AND (?10 IS NULL OR t.seq=?10)
             AND (NOT (?7 OR ?8) OR EXISTS (SELECT 1 FROM plugin_task_blob b
                LEFT JOIN blob_pin p ON p.content_hash=b.content_hash AND p.plugin_id=t.plugin_id
                WHERE b.task=t.seq AND (NOT ?7 OR p.plugin_id IS NOT NULL)))
             ORDER BY t.finished_ms DESC, t.task_id DESC LIMIT ?9",
        )?;
        let mut tasks = select.query_map(params![
            shown, plugin, before_ms, before_task, query.tool_name, query.status, query.pinned_only, query.with_attachments, limit, task,
        ], |row| {
            let mut summary = json(row, 5)?.unwrap_or_default();
            summary["args"] = args(row, 6)?;
            let (seq, created_ms) = (row.get(0)?, row.get::<_, i64>(4)?);
            Ok((created_ms, TaskKey::Global(seq), Some(seq), Receipt::Task(PluginTaskReceipt {
                task_id: row.get(1)?, tool_name: row.get(2)?, status: row.get(3)?, created_ms, summary, attachments: Vec::new(),
            })))
        })?.peekable();
        let mut receipts: Vec<Receipt> = Vec::new();
        let mut size = 0;
        while receipts.len() < limit as usize {
            let task_first = match (chats.peek(), tasks.peek()) {
                (Some(Ok((chat, ..))), Some(Ok((task, ..)))) => task > chat,
                (chat, _) => chat.is_none(),
            };
            let Some(row) = (if task_first { tasks.next() } else { chats.next() }) else { return Ok((receipts, None)) };
            let (_, key, node, mut receipt) = row?;
            let start = receipt.next(true, None);
            let mut last_slot = after_slot.filter(|_| before_node_id == start.before_node_id
                && query.before_task_id == start.before_task_id).map(str::to_owned);
            let mut bindings = attachments_of(tx, key)?;
            size += encoded_len(&receipt)?;
            let mut slots = bindings.query(params![plugin, node, None::<&str>, query.pinned_only, detail == Detail::Full, last_slot])?;
            // The first attachment always fits, so each page moves forward.
            let mut full = size > bytes && !receipts.is_empty();
            while !full && let Some(slot) = slots.next()? {
                let attachment = read_attachment(slot, key, detail)?;
                size += encoded_len(&attachment)?;
                full = size > bytes && !(receipts.is_empty() && receipt.attachments().is_empty());
                if full { break; }
                receipt.attachments().push(attachment);
                last_slot = Some(slot.get(7)?);
            }
            let next = full.then(|| receipt.next(true, last_slot));
            if next.is_none() || !receipt.attachments().is_empty() { receipts.push(receipt); }
            if next.is_some() { return Ok((receipts, next)); }
        }
        // A task row has no node ID to continue from, so its page always says where the next one starts.
        let next = receipts.last().filter(|last| matches!(last, Receipt::Task(_))).map(|last| last.next(false, None));
        Ok((receipts, next))
    }

    /// Returns the receipt with summaries and the matching attachment with its full metadata.
    /// A session in `selector` limits the lookup to that session's receipts.
    pub(super) fn lookup_plugin_receipt(&self, plugin: &str, root: Option<&Path>, selector: &ReceiptSelector)
        -> Result<Option<(Receipt, ReceiptAttachment)>, KernelError>
    {
        let workspace = root.map(Path::to_string_lossy);
        self.with_db(|conn| {
            let tx = conn.transaction()?;
            let Some(MatchedAttachment { key, node, slot, .. }) = resolve_attachment(&tx, plugin, workspace.as_deref(), selector)? else { return Ok(None) };
            let receipt = Self::query_plugin_receipts(&tx, plugin, &MEDIA_RECEIPT, None, workspace.as_deref(), Some(key), Page::SUMMARY)?
                .0.pop().ok_or(rusqlite::Error::QueryReturnedNoRows)?;
            let attachment = attachments_of(&tx, key)?
                .query_row(params![plugin, node, slot, false, true, None::<&str>], |row| read_attachment(row, key, Detail::Full))?;
            Ok(Some((receipt, attachment)))
        })
    }

    pub(super) fn delete_receipt_attachments(&self, plugin: &str, root: Option<&Path>, selectors: Vec<ReceiptSelector>)
        -> Result<usize, KernelError>
    {
        if !(1..=64).contains(&selectors.len()) {
            return Err(KernelError::Invalid("expected one to 64 attachment selectors".into()));
        }
        let workspace = root.map(Path::to_string_lossy);
        let (deleted, keys) = self.write(|tx| {
            let mut slots = BTreeSet::new();
            let mut keys = BTreeSet::new();
            for selector in selectors {
                let target = resolve_attachment(tx, plugin, workspace.as_deref(), &selector)?
                    .ok_or_else(|| KernelError::NotFound("plugin receipt attachment".into()))?;
                if target.pinned {
                    return Err(KernelError::Invalid("kept images cannot be deleted; unkeep them first".into()));
                }
                slots.insert((target.key, target.node, target.slot));
                keys.insert(target.key);
            }
            let mut deleted = 0;
            for (key, node, slot) in slots {
                deleted += tx.execute(match key {
                    TaskKey::Chat(_) => "DELETE FROM node_blob WHERE node_id=?1 AND slot=?2",
                    TaskKey::Global(_) => "DELETE FROM plugin_task_blob WHERE task=?1 AND slot_id=?2",
                }, params![node, slot])?;
            }
            Ok((deleted, keys))
        })?;
        self.patch_media_receipts(root, plugin, keys, None);
        Ok(deleted)
    }

    /// Publishes the receipt of `call`. A task `active` still lists leaves the view in the same patch.
    pub(super) fn patch_media_receipt(&self, plugin: &str, call: i64, active: Option<ActiveTaskGuard<'_>>) {
        if self.inner.registry.is_global_plugin_id(plugin) {
            self.patch_media_receipts(None, plugin, [TaskKey::Chat(call)], active);
        }
    }

    pub(super) fn patch_media_receipts(
        &self, root: Option<&Path>, plugin: &str, keys: impl IntoIterator<Item = TaskKey>, active: Option<ActiveTaskGuard<'_>>,
    ) {
        if !self.inner.bus.has_plugin_subscribers(root) { return; }
        let query = ReceiptQuery { with_attachments: false, ..MEDIA_RECEIPT };
        let refreshed: Vec<_> = keys.into_iter()
            .filter_map(|key| self.read_plugin_receipts(plugin, &query, None, root, Some(key), Page::SUMMARY).ok())
            .flat_map(|(receipts, _)| receipts).collect();
        if refreshed.is_empty() { return; }
        let update = |patch: &mut vf_harness_proto::events::PluginViewPatch| {
            for receipt in refreshed {
                match receipt {
                    Receipt::Chat(receipt) => {
                        patch.media_receipts.retain(|previous| previous.call_node_id != receipt.call_node_id);
                        patch.media_receipts.push(receipt);
                    }
                    Receipt::Task(receipt) => {
                        patch.task_receipts.retain(|previous| previous.task_id != receipt.task_id);
                        patch.task_receipts.push(receipt);
                    }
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
        // A pin belongs to the content, so every receipt with the same pixels changes.
        let keys = self.with_db(|conn| Ok(conn.prepare_cached(
            "SELECT 0, r.call_node_id FROM plugin_receipt_index r JOIN node_blob b ON b.node_id=json_extract(r.summary_json,'$.result_node_id')
             WHERE r.plugin_id=?1 AND b.content_hash=?2 AND b.audience!='model_only'
             UNION SELECT 1, t.seq FROM plugin_task t JOIN plugin_task_blob b ON b.task=t.seq
             WHERE t.plugin_id=?1 AND b.content_hash=?2 AND t.finished_ms IS NOT NULL",
        )?.query_map(params![plugin, hash.as_bytes().as_slice()], |row| Ok(if row.get(0)? { TaskKey::Global(row.get(1)?) } else { TaskKey::Chat(row.get(1)?) }))?
            .collect::<rusqlite::Result<Vec<_>>>()?))?;
        self.patch_media_receipts(None, plugin, keys, None);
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
