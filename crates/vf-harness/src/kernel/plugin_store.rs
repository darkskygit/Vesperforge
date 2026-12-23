//! Current plugin state and bounded time series in their own WAL database.

use std::{collections::{BTreeMap, BTreeSet}, fs::OpenOptions, os::unix::fs::OpenOptionsExt, path::Path, sync::Mutex};

use rusqlite::{Connection, OpenFlags, OptionalExtension, TransactionBehavior, params};
use serde_json::Value;
use sha2::{Digest, Sha256};
use vf_harness_proto::ext::{PluginDocument, Record, RecordQuery};
use vf_harness_proto::limits::MAX_PLUGIN_LIVE_STATE_BYTES;

use super::{KernelError, db, lock, plugin_docs::{DocEdit, DocOperation, validate_name}};

const MAX_DOC_BYTES: usize = 256 * 1024;
const MAX_BATCH_BYTES: usize = 1024 * 1024;
const MAX_PLUGIN_RECORD_BYTES: usize = 64 * 1024;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS plugin_doc (
    plugin_id TEXT NOT NULL, collection TEXT NOT NULL, doc_key TEXT NOT NULL,
    rev INTEGER NOT NULL, deleted INTEGER NOT NULL DEFAULT 0 CHECK (deleted IN (0, 1)),
    updated_ms INTEGER NOT NULL, value_json TEXT NOT NULL,
    PRIMARY KEY (plugin_id, collection, doc_key)
) STRICT, WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS plugin_setting (
    plugin_id TEXT PRIMARY KEY, enabled INTEGER NOT NULL CHECK (enabled IN (0, 1))
) STRICT, WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS plugin_image_ordinal (
    plugin_id TEXT PRIMARY KEY, ordinal INTEGER NOT NULL
) STRICT, WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS plugin_ui_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT, plugin_id TEXT NOT NULL, scope_key TEXT NOT NULL,
    session_uid TEXT NOT NULL, op_id TEXT NOT NULL, fingerprint TEXT NOT NULL, tool_name TEXT NOT NULL,
    domains_json TEXT NOT NULL DEFAULT '[]', status TEXT NOT NULL, created_ms INTEGER NOT NULL,
    summary_json TEXT NOT NULL DEFAULT '{}', UNIQUE(session_uid, op_id)
) STRICT;
CREATE TABLE IF NOT EXISTS plugin_live_state (
    plugin_id TEXT NOT NULL, scope_key TEXT NOT NULL, entity_id TEXT NOT NULL,
    updated_ms INTEGER NOT NULL, state_json TEXT NOT NULL,
    PRIMARY KEY (plugin_id, scope_key, entity_id)
) STRICT, WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS plugin_live_state_seq (
    plugin_id TEXT NOT NULL, scope_key TEXT NOT NULL, seq INTEGER NOT NULL,
    PRIMARY KEY (plugin_id, scope_key)
) STRICT, WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS plugin_record (
    id INTEGER PRIMARY KEY AUTOINCREMENT, plugin_id TEXT NOT NULL, scope_key TEXT NOT NULL,
    stream TEXT NOT NULL, entity_id TEXT NOT NULL DEFAULT '', ts_ms INTEGER NOT NULL,
    byte_len INTEGER NOT NULL, payload_json TEXT NOT NULL
) STRICT;
CREATE INDEX IF NOT EXISTS idx_plugin_record_stream_ts
    ON plugin_record(plugin_id, scope_key, stream, ts_ms DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_plugin_record_entity_ts
    ON plugin_record(plugin_id, scope_key, stream, entity_id, ts_ms DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_plugin_record_retention ON plugin_record(plugin_id, ts_ms DESC, id DESC);
";

#[derive(Clone, Copy, Debug)]
pub struct RecordQuota {
    pub max_rows: u32,
    pub max_bytes: u32,
    pub retention_days: u32,
}

impl Default for RecordQuota {
    fn default() -> Self {
        Self { max_rows: 50_000, max_bytes: 64 * 1024 * 1024, retention_days: 30 }
    }
}

pub struct PluginStore {
    writer: Mutex<Connection>,
    readers: [Mutex<Connection>; 2],
    next: std::sync::atomic::AtomicUsize,
}

impl PluginStore {
    pub(super) fn migrate_legacy_database(path: &Path, home: Option<&Path>) -> Result<(), KernelError> {
        let Some(home) = home.filter(|home| path.parent() == Some(&home.join("state/harness"))) else {
            return Ok(());
        };
        let legacy = home.join("plugin_store.sqlite");
        if path.exists() || !legacy.exists() { return Ok(()); }
        let legacy = home.canonicalize()?.join("plugin_store.sqlite");
        let target = path.parent().expect("plugin data directory").canonicalize()?.join("plugin_store.sqlite");
        let snapshot = target.with_extension(format!("{}.sqlite", uuid::Uuid::new_v4().simple()));
        OpenOptions::new().create_new(true).write(true).mode(0o600).open(&snapshot)?;
        let result: Result<(), KernelError> = (|| {
            let source = Connection::open_with_flags(&legacy, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NOFOLLOW)?;
            source.busy_timeout(std::time::Duration::from_secs(5))?;
            source.execute("VACUUM INTO ?1", [snapshot.to_str().ok_or_else(||
                KernelError::Invalid("plugin store path must be UTF-8".into()))?])?;
            OpenOptions::new().write(true).open(&snapshot)?.sync_all()?;
            match std::fs::hard_link(&snapshot, target) {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
                Err(error) => Err(error.into()),
            }
        })();
        let cleaned = std::fs::remove_file(snapshot);
        result?;
        cleaned?;
        Ok(())
    }

    pub(crate) fn open_in_data_dir(data_dir: &Path, home: Option<&Path>) -> Result<Self, KernelError> {
        let path = data_dir.join("plugin_store.sqlite");
        Self::migrate_legacy_database(&path, home)?;
        let legacy_root = home.filter(|home| data_dir == home.join("state/harness")).unwrap_or(data_dir);
        Self::open_internal(&path, Some(legacy_root))
    }

    pub fn open(path: &Path) -> Result<Self, KernelError> {
        Self::open_internal(path, None)
    }

    fn open_internal(path: &Path, legacy_root: Option<&Path>) -> Result<Self, KernelError> {
        OpenOptions::new().create(true).truncate(false).write(true)
            .mode(0o600).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK).open(path)?;
        let mut writer = Connection::open(path)?;
        writer.busy_timeout(std::time::Duration::from_secs(5))?;
        writer.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")?;
        let tx = writer.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute_batch(SCHEMA)?;
        let version = tx.pragma_query_value(None, "user_version", |row| row.get::<_, u32>(0))?;
        if version == 0 {
            tx.execute_batch("UPDATE plugin_record SET byte_len=length(CAST(payload_json AS BLOB))
                +length(CAST(stream AS BLOB))+length(CAST(entity_id AS BLOB))")?;
        }
        if version < 2 {
            if let Some(root) = legacy_root {
                let mut insert = tx.prepare_cached(
                    "INSERT INTO plugin_doc VALUES (?1,?2,?3,?4,0,?5,?6) ON CONFLICT DO NOTHING",
                )?;
                let now = db::now_ms();
                super::plugin_docs::visit_legacy_documents(root, |plugin, collection, key, doc| {
                    insert.execute(params![plugin, collection, key, doc.rev as i64, now, doc.value.to_string()])?;
                    Ok(())
                })?;
            }
            tx.pragma_update(None, "user_version", 2)?;
        }
        tx.commit()?;
        let reader = || Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY).map(Mutex::new);
        Ok(Self { writer: Mutex::new(writer), readers: [reader()?, reader()?], next: Default::default() })
    }

    pub(super) fn doc_get(&self, plugin: &str, collection: &str, key: &str)
        -> Result<Option<PluginDocument>, KernelError>
    {
        validate_name(collection)?;
        validate_name(key)?;
        Ok(self.reader().query_row(
            "SELECT rev,value_json FROM plugin_doc WHERE plugin_id=?1 AND collection=?2 AND doc_key=?3 AND deleted=0",
            params![plugin, collection, key],
            |row| Ok(PluginDocument { rev: read_revision(row, 0)?, value: decode(row, 1)? }),
        ).optional()?)
    }

    pub(super) fn doc_list(&self, plugin: &str, collection: &str)
        -> Result<BTreeMap<String, PluginDocument>, KernelError>
    {
        self.doc_lists(plugin, &[collection.to_owned()]).map(|mut collections| {
            collections.remove(collection).unwrap_or_default()
        })
    }

    pub(super) fn doc_list_page(
        &self,
        plugin: &str,
        collection: &str,
        after_key: Option<&str>,
        max_bytes: usize,
    ) -> Result<(Vec<(String, PluginDocument)>, Option<String>), KernelError> {
        validate_name(collection)?;
        let budget = max_bytes.clamp(1024, 2 * 1024 * 1024);
        let mut reader = self.reader();
        let tx = reader.transaction()?;
        let mut items = Vec::new();
        let mut used = 0usize;
        let mut has_more = false;
        let mut collect = |mut rows: rusqlite::Rows<'_>| -> Result<(), KernelError> {
            while let Some(row) = rows.next()? {
                let key: String = row.get(0)?;
                let rev = read_revision(row, 1)?;
                let raw: String = row.get(2)?;
                let size = raw.len() + key.len() + 32;
                if !items.is_empty() && used + size > budget {
                    has_more = true;
                    break;
                }
                let value = serde_json::from_str(&raw).map_err(|err| KernelError::Invalid(err.to_string()))?;
                items.push((key, PluginDocument { rev, value }));
                used += size;
            }
            Ok(())
        };
        if let Some(after) = after_key {
            let mut stmt = tx.prepare_cached(
                "SELECT doc_key,rev,value_json FROM plugin_doc \
                 WHERE plugin_id=?1 AND collection=?2 AND deleted=0 AND doc_key>?3 \
                 ORDER BY doc_key",
            )?;
            collect(stmt.query(params![plugin, collection, after])?)?;
        } else {
            let mut stmt = tx.prepare_cached(
                "SELECT doc_key,rev,value_json FROM plugin_doc \
                 WHERE plugin_id=?1 AND collection=?2 AND deleted=0 \
                 ORDER BY doc_key",
            )?;
            collect(stmt.query(params![plugin, collection])?)?;
        }
        let next_key = has_more.then(|| items.last().map(|(k, _)| k.clone())).flatten();
        Ok((items, next_key))
    }

    pub(super) fn doc_lists(&self, plugin: &str, collections: &[String])
        -> Result<BTreeMap<String, BTreeMap<String, PluginDocument>>, KernelError>
    {
        let mut reader = self.reader();
        let tx = reader.transaction()?;
        let mut stmt = tx.prepare_cached(
            "SELECT doc_key,rev,value_json FROM plugin_doc WHERE plugin_id=?1 AND collection=?2 AND deleted=0 ORDER BY doc_key",
        )?;
        collections.iter().map(|collection| {
            validate_name(collection)?;
            let docs = stmt.query_map(params![plugin, collection], |row| {
                Ok((row.get(0)?, PluginDocument { rev: read_revision(row, 1)?, value: decode(row, 2)? }))
            })?.collect::<rusqlite::Result<_>>()?;
            Ok((collection.clone(), docs))
        }).collect()
    }

    pub(super) fn doc_put(&self, plugin: &str, collection: &str, key: &str, expected_rev: Option<u64>, value: Value)
        -> Result<PluginDocument, KernelError>
    {
        self.doc_edit(plugin, collection, key, expected_rev, DocOperation::Put { value })
    }

    pub(super) fn doc_delete(&self, plugin: &str, collection: &str, key: &str, expected_rev: Option<u64>)
        -> Result<PluginDocument, KernelError>
    {
        self.doc_edit(plugin, collection, key, expected_rev, DocOperation::Delete)
    }

    fn doc_edit(&self, plugin: &str, collection: &str, key: &str, expected_rev: Option<u64>, op: DocOperation)
        -> Result<PluginDocument, KernelError>
    {
        let mut docs = self.doc_batch(plugin, vec![DocEdit {
            collection: collection.into(), key: key.into(), expected_rev, op,
        }])?;
        Ok(docs.pop().expect("single document edit"))
    }

    pub(super) fn doc_batch(&self, plugin: &str, edits: Vec<DocEdit>) -> Result<Vec<PluginDocument>, KernelError> {
        if !(1..=64).contains(&edits.len()) {
            return Err(KernelError::Invalid("document batch must contain 1 to 64 edits".into()));
        }
        let mut keys = BTreeSet::new();
        let mut bytes = 0;
        let mut values = Vec::with_capacity(edits.len());
        for edit in &edits {
            validate_name(&edit.collection)?;
            validate_name(&edit.key)?;
            if !keys.insert((&edit.collection, &edit.key)) {
                return Err(KernelError::Invalid("document batch repeats a key".into()));
            }
            let value = match &edit.op {
                DocOperation::Put { value } => value.to_string(),
                DocOperation::Delete => "null".into(),
            };
            if value.len() > MAX_DOC_BYTES {
                return Err(KernelError::Invalid("plugin document exceeds 256 KiB".into()));
            }
            bytes += value.len();
            if bytes > MAX_BATCH_BYTES {
                return Err(KernelError::Invalid("document batch exceeds 1 MiB".into()));
            }
            values.push(value);
        }
        let mut conn = lock(&self.writer);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut changed = Vec::with_capacity(edits.len());
        let now = db::now_ms();
        for (edit, serialized) in edits.into_iter().zip(values) {
            let current: Option<(u64, bool)> = tx.query_row(
                "SELECT rev,deleted FROM plugin_doc WHERE plugin_id=?1 AND collection=?2 AND doc_key=?3",
                params![plugin, edit.collection, edit.key], |row| Ok((read_revision(row, 0)?, row.get(1)?)),
            ).optional()?;
            let (rev, deleted) = current.unwrap_or((0, true));
            let (deleting, value) = match edit.op {
                DocOperation::Put { value } => (false, value),
                DocOperation::Delete => (true, Value::Null),
            };
            let matches = if deleted {
                !deleting && (matches!(edit.expected_rev, None | Some(0)) || edit.expected_rev == Some(rev))
            } else {
                edit.expected_rev == Some(rev)
            };
            if !matches {
                return Err(KernelError::Conflict("plugin document revision changed".into()));
            }
            let rev = rev.checked_add(1).filter(|rev| i64::try_from(*rev).is_ok())
                .ok_or_else(|| KernelError::Conflict("plugin document revision limit reached".into()))?;
            tx.execute(
                "INSERT INTO plugin_doc VALUES (?1,?2,?3,?4,?5,?6,?7)
                 ON CONFLICT DO UPDATE SET rev=excluded.rev, deleted=excluded.deleted,
                    updated_ms=excluded.updated_ms, value_json=excluded.value_json",
                params![plugin, edit.collection, edit.key, rev as i64, deleting, now, serialized],
            )?;
            changed.push(PluginDocument { rev, value });
        }
        tx.commit()?;
        Ok(changed)
    }

    pub(super) fn plugin_enabled(&self, plugin: &str) -> Result<bool, KernelError> {
        Ok(self.reader().query_row("SELECT enabled FROM plugin_setting WHERE plugin_id=?1",
            [plugin], |row| row.get(0)).optional()?.unwrap_or(true))
    }

    pub(super) fn set_plugin_enabled(&self, plugin: &str, enabled: bool) -> Result<(), KernelError> {
        lock(&self.writer).execute(
            "INSERT INTO plugin_setting VALUES (?1,?2) ON CONFLICT DO UPDATE SET enabled=excluded.enabled",
            params![plugin, enabled],
        )?;
        Ok(())
    }

    pub(super) fn next_image_ordinal(&self, plugin: &str) -> Result<u64, KernelError> {
        Ok(lock(&self.writer).query_row(
            "INSERT INTO plugin_image_ordinal VALUES (?1,1)
             ON CONFLICT DO UPDATE SET ordinal=ordinal+1 RETURNING ordinal",
            [plugin], |row| read_revision(row, 0),
        )?)
    }

    fn reader(&self) -> std::sync::MutexGuard<'_, Connection> {
        let index = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        lock(&self.readers[index % self.readers.len()])
    }

    /// The host supplies the authenticated plugin and the resolved workspace, if any.
    pub fn scope<'a>(&'a self, plugin: &'a str, workspace: Option<&Path>) -> Result<PluginStoreScope<'a>, KernelError> {
        super::plugin_docs::validate_name(plugin)?;
        let scope = match workspace {
            Some(path) => format!("{:x}", Sha256::digest(path.canonicalize()?.as_os_str().as_encoded_bytes())),
            None => "user".to_owned(),
        };
        Ok(PluginStoreScope { store: self, plugin, scope })
    }
}

pub struct PluginStoreScope<'a> {
    store: &'a PluginStore,
    plugin: &'a str,
    scope: String,
}

fn key_size(key: &str, range: std::ops::RangeInclusive<usize>) -> Result<usize, KernelError> {
    if !range.contains(&key.len()) {
        return Err(KernelError::Invalid("plugin key length is out of range".into()));
    }
    Ok(key.len())
}

fn payload(value: &Value, limit: usize, label: &str) -> Result<String, KernelError> {
    let json = value.to_string();
    if json.len() > limit {
        return Err(KernelError::Invalid(format!("{label} exceeds {} KiB", limit / 1024)));
    }
    Ok(json)
}

fn read_revision(row: &rusqlite::Row<'_>, index: usize) -> rusqlite::Result<u64> {
    u64::try_from(row.get::<_, i64>(index)?).map_err(|error| {
        rusqlite::Error::FromSqlConversionFailure(index, rusqlite::types::Type::Integer, Box::new(error))
    })
}

fn decode(row: &rusqlite::Row<'_>, index: usize) -> rusqlite::Result<Value> {
    serde_json::from_str(&row.get::<_, String>(index)?).map_err(|err| {
        rusqlite::Error::FromSqlConversionFailure(index, rusqlite::types::Type::Text, Box::new(err))
    })
}

impl PluginStoreScope<'_> {
    pub fn upsert_live(&self, entity: &str, updated_ms: i64, value: &Value) -> Result<Option<u64>, KernelError> {
        key_size(entity, 1..=128)?;
        let value = payload(value, MAX_PLUGIN_LIVE_STATE_BYTES, "plugin live state")?;
        let mut writer = lock(&self.store.writer);
        let tx = writer.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let changed = tx.execute(
            "INSERT INTO plugin_live_state VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT DO UPDATE SET updated_ms=excluded.updated_ms, state_json=excluded.state_json
             WHERE excluded.updated_ms >= updated_ms",
            params![self.plugin, self.scope, entity, updated_ms, value],
        )?;
        let seq = if changed == 0 {
            None
        } else {
            Some(tx.query_row(
                "INSERT INTO plugin_live_state_seq VALUES (?1, ?2, 1)
                 ON CONFLICT DO UPDATE SET seq = seq + 1 RETURNING seq",
                params![self.plugin, self.scope], |row| read_revision(row, 0),
            )?)
        };
        tx.commit()?;
        Ok(seq)
    }

    pub fn live(&self, entity: &str) -> Result<Option<(i64, Value)>, KernelError> {
        key_size(entity, 1..=128)?;
        Ok(self.store.reader().query_row(
            "SELECT updated_ms, state_json FROM plugin_live_state
             WHERE plugin_id=?1 AND scope_key=?2 AND entity_id=?3",
            params![self.plugin, self.scope, entity], |row| Ok((row.get(0)?, decode(row, 1)?)),
        ).optional()?)
    }

    pub fn append_records(&self, records: &[Record], quota: RecordQuota) -> Result<(), KernelError> {
        let values = records.iter().map(|record| {
            let keys = key_size(&record.stream, 1..=128)? + key_size(&record.entity_id, 0..=256)?;
            let value = payload(&record.payload, MAX_PLUGIN_RECORD_BYTES, "plugin value")?;
            Ok::<_, KernelError>(((keys + value.len()) as i64, value))
        }).collect::<Result<Vec<_>, _>>()?;
        let mut conn = lock(&self.store.writer);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        {
            let mut insert = tx.prepare_cached(
                "INSERT INTO plugin_record(plugin_id, scope_key, stream, entity_id, ts_ms, byte_len, payload_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )?;
            for (record, (bytes, value)) in records.iter().zip(values) {
                insert.execute(params![self.plugin, self.scope, record.stream, record.entity_id, record.ts_ms, bytes, value])?;
            }
        }
        tx.execute("DELETE FROM plugin_record WHERE plugin_id=?1 AND ts_ms<?2", params![
            self.plugin, db::now_ms() - i64::from(quota.retention_days) * 86_400_000,
        ])?;
        tx.execute(
            "DELETE FROM plugin_record WHERE id IN (
                SELECT id FROM (
                    SELECT id, row_number() OVER newest AS n, sum(byte_len) OVER newest AS bytes
                    FROM plugin_record WHERE plugin_id=?1
                    WINDOW newest AS (ORDER BY ts_ms DESC, id DESC ROWS UNBOUNDED PRECEDING)
                ) WHERE n>?2 OR bytes>?3
            )",
            params![self.plugin, quota.max_rows, quota.max_bytes],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn records(&self, query: &RecordQuery) -> Result<Vec<Record>, KernelError> {
        key_size(&query.stream, 1..=128)?;
        if let Some(entity) = &query.entity_id { key_size(entity, 0..=256)?; }
        let mut conn = self.store.reader();
        let tx = conn.transaction()?;
        let (before_ts, before_id) = match query.before_id {
            Some(id) => {
                let Some(ts) = tx.query_row(
                    "SELECT ts_ms FROM plugin_record WHERE id=?1 AND plugin_id=?2 AND scope_key=?3
                     AND stream=?4 AND (?5 IS NULL OR entity_id=?5)",
                    params![id, self.plugin, self.scope, query.stream, query.entity_id], |row| row.get(0),
                ).optional()? else { return Err(KernelError::NotFound("record cursor".into())); };
                (ts, id)
            }
            None => (i64::MAX, i64::MAX),
        };
        let entity = if query.entity_id.is_some() { "AND entity_id=?7" } else { "AND ?7 IS NULL" };
        let sql = format!(
            "SELECT id, stream, entity_id, ts_ms, payload_json FROM plugin_record
             WHERE plugin_id=?1 AND scope_key=?2 AND stream=?3 AND ts_ms>=?4 AND ts_ms<=?5
             AND (ts_ms, id)<(?6, ?8) {entity} ORDER BY ts_ms DESC, id DESC LIMIT ?9"
        );
        let mut stmt = tx.prepare_cached(&sql)?;
        let result = stmt.query_map(params![
            self.plugin, self.scope, query.stream, query.since_ms.unwrap_or(i64::MIN),
            query.until_ms.unwrap_or(i64::MAX).min(before_ts), before_ts, query.entity_id,
            before_id, query.limit.min(500)
        ], |row| Ok(Record {
            id: Some(row.get(0)?), stream: row.get(1)?, entity_id: row.get(2)?,
            ts_ms: row.get(3)?, payload: decode(row, 4)?,
        }))?.collect::<rusqlite::Result<_>>()?;
        Ok(result)
    }
}

impl PluginStoreScope<'_> {
    pub(super) fn all_live(&self) -> Result<BTreeMap<String, Value>, KernelError> {
        self.read_live(&self.store.reader())
    }

    pub(super) fn all_live_with_seq(&self) -> Result<(u64, BTreeMap<String, Value>), KernelError> {
        let mut reader = self.store.reader();
        let tx = reader.transaction()?;
        let seq = tx.query_row(
            "SELECT seq FROM plugin_live_state_seq WHERE plugin_id=?1 AND scope_key=?2",
            params![self.plugin, self.scope], |row| read_revision(row, 0),
        ).optional()?.unwrap_or_default();
        let state = self.read_live(&tx)?;
        tx.commit()?;
        Ok((seq, state))
    }

    fn read_live(&self, reader: &Connection) -> Result<BTreeMap<String, Value>, KernelError> {
        let mut stmt = reader.prepare_cached("SELECT entity_id, state_json FROM plugin_live_state WHERE plugin_id=?1 AND scope_key=?2")?;
        Ok(stmt.query_map(params![self.plugin, self.scope], |row| Ok((row.get(0)?, decode(row, 1)?)))?
            .collect::<rusqlite::Result<_>>()?)
    }

    pub(super) fn claim_ui(&self, session: &str, op: &str, fingerprint: &str, tool: &str, domains: &str)
        -> Result<Option<Value>, KernelError>
    {
        let conn = lock(&self.store.writer);
        if conn.execute(
            "INSERT INTO plugin_ui_audit(plugin_id,scope_key,session_uid,op_id,fingerprint,tool_name,domains_json,status,created_ms)
             VALUES (?1,?2,?3,?4,?5,?6,?7,'pending',?8) ON CONFLICT(session_uid,op_id) DO NOTHING",
            params![self.plugin, self.scope, session, op, fingerprint, tool, domains, db::now_ms()],
        )? != 0 {
            return Ok(None);
        }
        let (previous, status, response): (String, String, Value) = conn.query_row(
            "SELECT fingerprint,status,summary_json FROM plugin_ui_audit WHERE session_uid=?1 AND op_id=?2",
            params![session, op], |row| Ok((row.get(0)?, row.get(1)?, decode(row, 2)?)),
        )?;
        if previous != fingerprint || status == "pending" {
            return Err(KernelError::Conflict("operation id already in use".into()));
        }
        Ok(Some(response))
    }

    pub(super) fn finish_ui(&self, session: &str, op: &str, response: &Value) -> Result<Value, KernelError> {
        let status = match response["code"].as_str() {
            Some(_) => "rejected",
            None if response["is_error"] == true => "failed",
            None => "succeeded",
        };
        lock(&self.store.writer).execute(
            "UPDATE plugin_ui_audit SET status=?3, summary_json=?4 WHERE session_uid=?1 AND op_id=?2",
            params![session, op, status, response.to_string()],
        )?;
        Ok(serde_json::json!({"session_uid":session,"op_id":op,"status":status,"summary":response}))
    }

    pub(super) fn recent_ui(&self, session: &str) -> Result<Vec<Value>, KernelError> {
        let reader = self.store.reader();
        let mut stmt = reader.prepare_cached(
            "SELECT id,op_id,tool_name,status,created_ms,summary_json FROM plugin_ui_audit
             WHERE plugin_id=?1 AND scope_key=?2 AND session_uid=?3 ORDER BY id DESC LIMIT 64",
        )?;
        Ok(stmt.query_map(params![self.plugin, self.scope, session], |row| Ok(serde_json::json!({
            "id":row.get::<_, i64>(0)?, "op_id":row.get::<_, String>(1)?,
            "tool_name":row.get::<_, String>(2)?, "status":row.get::<_, String>(3)?,
            "created_ms":row.get::<_, i64>(4)?, "summary":decode(row, 5)?,
        })))?.collect::<rusqlite::Result<_>>()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn put(key: &str, expected_rev: Option<u64>, value: Value) -> DocEdit {
        DocEdit { collection: "recipes".into(), key: key.into(), expected_rev, op: DocOperation::Put { value } }
    }

    #[test]
    fn user_documents_keep_monotonic_revisions_and_rollback_a_failed_batch() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("plugin_store.sqlite");
        let old = Connection::open(&path).unwrap();
        old.execute_batch("PRAGMA user_version=1").unwrap();
        drop(old);
        let store = PluginStore::open(&path).unwrap();
        assert_eq!(store.reader().pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0)).unwrap(), 2);
        for (key, revive) in [("a", None), ("b", Some(0)), ("c", Some(2))] {
            assert_eq!(store.doc_put("studio", "recipes", key, None, json!(42)).unwrap().rev, 1);
            assert_eq!(store.doc_delete("studio", "recipes", key, Some(1)).unwrap(), PluginDocument {
                rev: 2, value: Value::Null,
            });
            assert_eq!(store.doc_get("studio", "recipes", key).unwrap(), None);
            assert!(store.doc_put("studio", "recipes", key, Some(1), json!(false)).is_err());
            assert_eq!(store.doc_put("studio", "recipes", key, revive, json!(true)).unwrap().rev, 3);
        }
        assert_eq!(store.doc_list("studio", "recipes").unwrap().keys().collect::<Vec<_>>(), ["a", "b", "c"]);
        assert!(store.doc_list("different", "recipes").unwrap().is_empty());
        assert!(store.doc_batch("studio", vec![
            put("new", None, json!(1)), put("b", Some(1), json!(2)),
        ]).is_err());
        assert!(store.doc_get("studio", "recipes", "new").unwrap().is_none());
        assert!(store.doc_batch("studio", vec![put("new", None, json!(1)), put("new", Some(1), json!(2))]).is_err());
        assert!(store.doc_get("studio", "recipes", "new").unwrap().is_none());
        let delete = DocEdit { collection: "recipes".into(), key: "b".into(), expected_rev: Some(3), op: DocOperation::Delete };
        let changed = store.doc_batch("studio", vec![put("a", Some(3), json!(7)), delete]).unwrap();
        assert_eq!(changed.iter().map(|doc| doc.rev).collect::<Vec<_>>(), [4, 4]);
        drop(store);
        let store = PluginStore::open(&path).unwrap();
        assert_eq!(store.doc_list("studio", "recipes").unwrap().keys().collect::<Vec<_>>(), ["a", "c"]);
        assert_eq!(store.doc_put("studio", "recipes", "b", None, json!(8)).unwrap().rev, 5);
    }

    #[test]
    fn live_state_sequence_survives_reopening_the_store() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("plugin_store.sqlite");
        let store = PluginStore::open(&path).unwrap();
        let scope = store.scope("catalog", None).unwrap();
        assert_eq!(scope.all_live_with_seq().unwrap(), (0, BTreeMap::new()));
        assert_eq!(scope.upsert_live("item", 1, &json!("first")).unwrap(), Some(1));
        assert_eq!(scope.upsert_live("item", 2, &json!("second")).unwrap(), Some(2));
        drop(store);

        let store = PluginStore::open(&path).unwrap();
        let scope = store.scope("catalog", None).unwrap();
        assert_eq!(scope.all_live_with_seq().unwrap(), (2, BTreeMap::from([("item".into(), json!("second"))])));
        assert_eq!(scope.upsert_live("item", 1, &json!("stale")).unwrap(), None);
        assert_eq!(scope.upsert_live("item", 3, &json!("third")).unwrap(), Some(3));
        assert_eq!(scope.all_live_with_seq().unwrap(), (3, BTreeMap::from([("item".into(), json!("third"))])));
    }

    #[test]
    fn legacy_home_database_moves_with_its_wal_state() {
        let home = tempfile::tempdir().unwrap();
        let path = home.path().join("plugin_store.sqlite");
        let old = PluginStore::open(&path).unwrap();
        assert_eq!(old.scope("studio", None).unwrap().upsert_live("fixture", 5, &json!("previous")).unwrap(), Some(1));
        let data = home.path().join("state/harness");
        std::fs::create_dir_all(&data).unwrap();
        let target = data.join("plugin_store.sqlite");
        old.writer.lock().unwrap().pragma_update(None, "user_version", 1).unwrap();
        let legacy = home.path().join("plugins/studio/recipes");
        std::fs::create_dir_all(&legacy).unwrap();
        std::fs::write(legacy.join("portrait.json"), r#"{"rev":4,"value":{"title":"Portrait"}}"#).unwrap();
        std::fs::write(legacy.join("asset.json"), r#"{"title":"Not a user document"}"#).unwrap();
        std::os::unix::fs::symlink(legacy.join("portrait.json"), legacy.join("alias.json")).unwrap();
        let current = PluginStore::open_in_data_dir(&data, Some(home.path())).unwrap();
        assert!(target.exists());
        assert_eq!(current.scope("studio", None).unwrap().live("fixture").unwrap(), Some((5, json!("previous"))));
        assert_eq!(current.doc_list("studio", "recipes").unwrap(),
            BTreeMap::from([("portrait".into(), PluginDocument { rev: 4, value: json!({"title":"Portrait"}) })]));
        assert_eq!(current.doc_delete("studio", "recipes", "portrait", Some(4)).unwrap().rev, 5);
        drop(current);
        let current = PluginStore::open_in_data_dir(&data, Some(home.path())).unwrap();
        assert!(current.doc_list("studio", "recipes").unwrap().is_empty());
    }

    #[test]
    fn document_and_batch_limits_count_serialized_bytes_before_commit() {
        let dir = tempfile::tempdir().unwrap();
        let store = PluginStore::open(&dir.path().join("plugin_store.sqlite")).unwrap();
        let full = json!("a".repeat(MAX_DOC_BYTES - 2));
        let entries = || (0..4).map(|index| put(&format!("key-{index}"), None, full.clone())).collect::<Vec<_>>();
        let mut too_many_bytes = entries();
        too_many_bytes.push(put("extra", None, Value::Null));
        for invalid in [
            Vec::new(),
            vec![put("oversized", None, json!("a".repeat(MAX_DOC_BYTES - 1)))],
            (0..65).map(|index| put(&format!("key-{index}"), None, Value::Null)).collect(),
            too_many_bytes,
        ] {
            assert!(store.doc_batch("studio", invalid).is_err());
            assert!(store.doc_list("studio", "recipes").unwrap().is_empty());
        }
        assert_eq!(store.doc_batch("studio", entries()).unwrap().len(), 4);
    }
}
