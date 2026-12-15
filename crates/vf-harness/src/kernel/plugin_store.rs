//! Current plugin state and bounded time series in their own WAL database.

use std::{fs::OpenOptions, os::unix::fs::OpenOptionsExt, path::Path, sync::Mutex};

use rusqlite::{Connection, OpenFlags, OptionalExtension, TransactionBehavior, params};
use serde_json::Value;
use sha2::{Digest, Sha256};
use vf_harness_proto::ext::{Record, RecordQuery};

use super::{KernelError, db, lock};

const SCHEMA: &str = "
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
    pub fn open(path: &Path) -> Result<Self, KernelError> {
        OpenOptions::new().create(true).truncate(false).write(true)
            .mode(0o600).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK).open(path)?;
        let mut writer = Connection::open(path)?;
        writer.busy_timeout(std::time::Duration::from_secs(5))?;
        writer.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")?;
        let tx = writer.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute_batch(SCHEMA)?;
        if tx.pragma_query_value(None, "user_version", |row| row.get::<_, u32>(0))? == 0 {
            tx.execute_batch("UPDATE plugin_record SET byte_len=length(CAST(payload_json AS BLOB))
                +length(CAST(stream AS BLOB))+length(CAST(entity_id AS BLOB))")?;
            tx.pragma_update(None, "user_version", 1)?;
        }
        tx.commit()?;
        let reader = || Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY).map(Mutex::new);
        Ok(Self { writer: Mutex::new(writer), readers: [reader()?, reader()?], next: Default::default() })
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

fn payload(value: &Value) -> Result<String, KernelError> {
    let json = value.to_string();
    if json.len() > 64 * 1024 {
        return Err(KernelError::Invalid("plugin value exceeds 64 KiB".into()));
    }
    Ok(json)
}

fn decode(row: &rusqlite::Row<'_>, index: usize) -> rusqlite::Result<Value> {
    serde_json::from_str(&row.get::<_, String>(index)?).map_err(|err| {
        rusqlite::Error::FromSqlConversionFailure(index, rusqlite::types::Type::Text, Box::new(err))
    })
}

impl PluginStoreScope<'_> {
    pub fn upsert_live(&self, entity: &str, updated_ms: i64, value: &Value) -> Result<(), KernelError> {
        key_size(entity, 1..=128)?;
        lock(&self.store.writer).execute(
            "INSERT INTO plugin_live_state VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT DO UPDATE SET updated_ms=excluded.updated_ms, state_json=excluded.state_json
             WHERE excluded.updated_ms >= updated_ms",
            params![self.plugin, self.scope, entity, updated_ms, payload(value)?],
        )?;
        Ok(())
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
            let value = payload(&record.payload)?;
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
    pub(super) fn all_live(&self) -> Result<std::collections::BTreeMap<String, Value>, KernelError> {
        let reader = self.store.reader();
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
