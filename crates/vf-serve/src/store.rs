use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use subtle::ConstantTimeEq;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::backend::{Asset, Fault, ImageJob, Result, Turn};

type Command = Box<dyn FnOnce(&mut Connection) + Send>;

/// The metadata database. One worker owns the read-write connection. A second worker reads
/// through its own read-only connection, so a peek never waits behind a write.
#[derive(Clone)]
pub struct Store {
    writer: mpsc::Sender<Command>,
    reader: mpsc::Sender<Command>,
}

/// Whether reading a history chain counts as a use that keeps it from eviction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HistoryAccess {
    Use,
    /// Read only on the reader, for a request that asks what it would reuse.
    Peek,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct StoredTurn {
    pub model: String,
    pub parent: Option<String>,
    #[serde(default)]
    pub weights_digest: Option<String>,
    pub turn: Turn,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct JobRecord {
    pub id: String,
    pub status: String,
    pub asset_id: Option<String>,
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
}

pub(crate) fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
        .min(i64::MAX as u64) as i64
}

fn expires(ttl: Duration) -> i64 {
    now().saturating_add(ttl.as_secs().min(i64::MAX as u64) as i64)
}

fn storage(error: rusqlite::Error) -> Fault {
    eprintln!("metadata database: {error}");
    Fault::new("storage_unavailable", "Metadata storage is unavailable")
}

/// Open the database at the canonical form of `path` and lock it for this process. Return the
/// connection, the held lock and the canonical path.
fn open_owned_db(path: &Path) -> Result<(Connection, File, PathBuf)> {
    let fail = |err: std::io::Error| {
        eprintln!("metadata database owner: {err}");
        Fault::new(
            "storage_unavailable",
            "Cannot acquire exclusive ownership of the metadata database",
        )
    };
    let open = |path: &Path| {
        OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .open(path)
            .map_err(fail)
    };
    drop(open(path)?);
    let path = path.canonicalize().map_err(fail)?;
    let mut owner_path = path.as_os_str().to_owned();
    owner_path.push(".owner");
    let owner = open(Path::new(&owner_path))?;
    // A sidecar lock keeps ownership independent of SQLite's VFS locking style.
    if unsafe { libc::flock(owner.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err(fail(std::io::Error::last_os_error()));
    }
    let db = Connection::open(&path).map_err(storage)?;
    Ok((db, owner, path))
}

/// Read a response chain from `id` back to its root, newest first, with the IDs it read.
fn read_chain(
    db: &Connection,
    id: String,
    model: &str,
    expected_weights_digest: Option<&str>,
    bytes: usize,
) -> Result<(Vec<Turn>, Vec<String>)> {
    let at = now();
    let mut next = Some(id);
    let mut turns = Vec::new();
    let mut ids = Vec::new();
    let mut remaining = bytes;
    let mut query = db
        .prepare_cached(
            "SELECT replay, weights_digest FROM responses WHERE id=?1 AND expires>?2",
        )
        .map_err(storage)?;
    while let Some(id) = next {
        let (data, col_digest): (Vec<u8>, Option<String>) = query
            .query_row(params![id, at], |r| Ok((r.get(0)?, r.get(1)?)))
            .optional()
            .map_err(storage)?
            .ok_or_else(parent_missing)?;
        remaining = remaining
            .checked_sub(data.len())
            .ok_or_else(history_limit)?;
        let row: StoredTurn = decode(&data)?;
        if row.model != model {
            return Err(Fault::new(
                "invalid_request",
                "The parent uses a different model",
            ));
        }
        let stored_digest = col_digest.or(row.weights_digest);
        if let (Some(expected), Some(actual)) =
            (expected_weights_digest, stored_digest.as_deref())
            && expected != actual
        {
            return Err(Fault::new(
                "invalid_request",
                "The parent response belongs to a different checkpoint digest",
            ));
        }
        next = row.parent;
        ids.push(id);
        turns.push(row.turn);
    }
    Ok((turns, ids))
}

/// The device and inode of the file at `path`.
fn file_identity(path: &Path) -> Result<(u64, u64)> {
    let meta = std::fs::metadata(path).map_err(|err| {
        eprintln!("metadata database: {err}");
        Fault::new("storage_unavailable", "Metadata storage is unavailable")
    })?;
    Ok((meta.dev(), meta.ino()))
}

fn decode<T: serde::de::DeserializeOwned>(data: &[u8]) -> Result<T> {
    serde_json::from_slice(data).map_err(|_| Fault::internal())
}

fn add_column(db: &Connection, table: &str, name: &str, kind: &str) -> Result<bool> {
    let mut stmt = db.prepare(&format!("PRAGMA table_info({table})")).map_err(storage)?;
    let rows = stmt.query_map([], |row| row.get::<_, String>(1)).map_err(storage)?;
    for column in rows {
        if column.map_err(storage)? == name {
            return Ok(false);
        }
    }
    db.execute(&format!("ALTER TABLE {table} ADD COLUMN {name} {kind}"), []).map_err(storage)?;
    Ok(true)
}

fn response_missing() -> Fault {
    Fault::new("response_not_found", "The response is unavailable or expired")
}

impl Store {
    pub(crate) fn ready(&self) -> bool {
        !self.writer.is_closed()
    }
    pub async fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_owned();
        let (tx, mut rx) = mpsc::channel::<Command>(128);
        let (ready_tx, ready_rx) = oneshot::channel();
        std::thread::Builder::new()
            .name("vf-metadata".into())
            .spawn(move || {
                let init = || -> Result<(Connection, File, PathBuf)> {
                    let (db, owner, path) = open_owned_db(&path)?;
                    db.busy_timeout(Duration::from_secs(5)).map_err(storage)?;
                    let mode: String = db
                        .query_row("PRAGMA journal_mode=WAL", [], |row| row.get(0))
                        .map_err(storage)?;
                    if mode != "wal" {
                        return Err(Fault::new(
                            "storage_unavailable",
                            "The metadata database requires WAL mode",
                        ));
                    }
                    db.execute_batch(
                        "
                    PRAGMA synchronous=NORMAL;
                    PRAGMA foreign_keys=ON;
                    CREATE TABLE IF NOT EXISTS responses(
                        id TEXT PRIMARY KEY, replay BLOB NOT NULL, expires INTEGER NOT NULL,
                        weights_digest TEXT
                    );
                    CREATE INDEX IF NOT EXISTS responses_expiry ON responses(expires);
                    CREATE TABLE IF NOT EXISTS image_jobs(
                        id TEXT PRIMARY KEY, request BLOB NOT NULL, status TEXT NOT NULL,
                        error TEXT, expires INTEGER NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS image_jobs_expiry ON image_jobs(expires);
                    CREATE TABLE IF NOT EXISTS assets(
                        id TEXT PRIMARY KEY REFERENCES image_jobs(id) ON DELETE CASCADE,
                        media_type TEXT NOT NULL, content BLOB NOT NULL
                    );
                    UPDATE image_jobs SET status='failed', error='server_restarted'
                       WHERE status IN ('queued', 'running');
                ",
                    )
                    .map_err(storage)?;
                    db.execute_batch("BEGIN IMMEDIATE").map_err(storage)?;
                    add_column(&db, "responses", "weights_digest", "TEXT")?;
                    add_column(&db, "responses", "wire", "BLOB")?;
                    add_column(&db, "responses", "last_access", "INTEGER NOT NULL DEFAULT 0")?;
                    if add_column(&db, "responses", "bytes", "INTEGER NOT NULL DEFAULT 0")? {
                        db.execute("UPDATE responses SET bytes=length(replay)+coalesce(length(wire),0)", [])
                            .map_err(storage)?;
                    }
                    add_column(&db, "assets", "token_sha256", "BLOB")?;
                    add_column(&db, "assets", "token_expires", "INTEGER")?;
                    add_column(&db, "image_jobs", "idempotency_key", "TEXT")?;
                    add_column(&db, "image_jobs", "request_sha256", "BLOB")?;
                    add_column(&db, "image_jobs", "result_json", "TEXT")?;
                    db.execute_batch(
                        "CREATE INDEX IF NOT EXISTS responses_access ON responses(last_access);
                         CREATE UNIQUE INDEX IF NOT EXISTS image_jobs_idempotency
                            ON image_jobs(idempotency_key) WHERE idempotency_key IS NOT NULL;
                         COMMIT",
                    )
                        .map_err(storage)?;
                    Ok((db, owner, path))
                };
                match init() {
                    Ok((mut db, _owner, path)) => {
                        let _ = ready_tx.send(file_identity(&path).map(|identity| (path, identity)));
                        while let Some(command) = rx.blocking_recv() {
                            command(&mut db);
                        }
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                    }
                }
            })
            .map_err(|_| Fault::internal())?;
        let (path, identity) = ready_rx.await.map_err(|_| Fault::internal())??;
        let (read_tx, mut read_rx) = mpsc::channel::<Command>(128);
        let (ready_tx, ready_rx) = oneshot::channel();
        // The reader holds the writer open until its own connection closes, so the writer
        // closes last and checkpoints the log.
        let writer = tx.clone();
        std::thread::Builder::new()
            .name("vf-metadata-read".into())
            .spawn(move || {
                let init = || -> Result<Connection> {
                    let db = Connection::open_with_flags(&path, OpenFlags::SQLITE_OPEN_READ_ONLY)
                        .map_err(storage)?;
                    db.busy_timeout(Duration::from_secs(5)).map_err(storage)?;
                    let mode: String = db
                        .query_row("PRAGMA journal_mode", [], |row| row.get(0))
                        .map_err(storage)?;
                    let file: String = db
                        .query_row("SELECT file FROM pragma_database_list WHERE name='main'", [], |row| row.get(0))
                        .map_err(storage)?;
                    if mode != "wal" || Path::new(&file) != path || file_identity(&path)? != identity {
                        return Err(Fault::new(
                            "storage_unavailable",
                            "The metadata reader opened another database than the writer",
                        ));
                    }
                    Ok(db)
                };
                match init() {
                    Ok(mut db) => {
                        let _ = ready_tx.send(Ok(()));
                        while let Some(command) = read_rx.blocking_recv() {
                            command(&mut db);
                        }
                        drop(db);
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                    }
                }
                drop(writer);
            })
            .map_err(|_| Fault::internal())?;
        ready_rx.await.map_err(|_| Fault::internal())??;
        Ok(Self { writer: tx, reader: read_tx })
    }

    async fn call<T: Send + 'static>(
        &self,
        operation: impl FnOnce(&mut Connection) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        Self::run(&self.writer, operation).await
    }

    async fn run<T: Send + 'static>(
        worker: &mpsc::Sender<Command>,
        operation: impl FnOnce(&mut Connection) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let (tx, rx) = oneshot::channel();
        worker
            .send(Box::new(move |db| {
                if !tx.is_closed() {
                    let _ = tx.send(operation(db));
                }
            }))
            .await
            .map_err(|_| Fault::new("storage_unavailable", "Metadata storage is unavailable"))?;
        rx.await.map_err(|_| Fault::internal())?
    }

    pub async fn purge(&self) -> Result<()> {
        self.call(|db| {
            let tx = db.transaction().map_err(storage)?;
            tx.execute("DELETE FROM responses WHERE expires<=?1", [now()])
                .map_err(storage)?;
            tx.execute(
                "DELETE FROM image_jobs WHERE expires<=?1 AND status NOT IN ('queued','running')",
                [now()],
            )
            .map_err(storage)?;
            tx.commit().map_err(storage)
        })
        .await
    }

    pub(crate) async fn put_turn(
        &self, id: String, turn: StoredTurn, wire: Value, ttl: Duration, budget: usize,
    ) -> Result<()> {
        let wire = serde_json::to_vec(&wire).map_err(|_| Fault::internal())?;
        let data = serde_json::to_vec(&turn).map_err(|_| Fault::internal())?;
        self.call(move |db| {
            let tx = db.transaction().map_err(storage)?;
            // Keep ancestors readable for the life of the newly committed child.
            let at = now();
            let deadline = expires(ttl);
            tx.execute("DELETE FROM responses WHERE expires<=?1", [at]).map_err(storage)?;
            let access: i64 = tx.query_row(
                "SELECT coalesce(max(last_access),0)+1 FROM responses", [], |row| row.get(0),
            ).map_err(storage)?;
            let mut parent = turn.parent;
            let bytes = data.len().saturating_add(wire.len());
            let mut kept_bytes = bytes;
            while let Some(key) = parent {
                let (data, bytes): (Vec<u8>, i64) = tx
                    .query_row("SELECT replay, bytes FROM responses WHERE id=?1", [&key], |row| {
                        Ok((row.get(0)?, row.get(1)?))
                    })
                    .optional()
                    .map_err(storage)?
                    .ok_or_else(parent_missing)?;
                let bytes = usize::try_from(bytes).map_err(|_| Fault::internal())?;
                parent = decode::<StoredTurn>(&data)?.parent;
                kept_bytes = kept_bytes.saturating_add(bytes);
                if kept_bytes > budget {
                    return Err(history_limit());
                }
                tx.execute(
                    "UPDATE responses SET expires=max(expires,?2),last_access=?3 WHERE id=?1",
                    params![key, deadline, access],
                ).map_err(storage)?;
            }
            if kept_bytes > budget {
                return Err(history_limit());
            }
            let row_bytes = i64::try_from(bytes).map_err(|_| history_limit())?;
            tx.execute(
                "INSERT INTO responses(id,replay,expires,weights_digest,wire,bytes,last_access)
                VALUES (?1,?2,?3,?4,?5,?6,?7)",
                params![id, data, deadline, turn.weights_digest, wire, row_bytes, access],
            ).map_err(storage)?;
            let total_i64: i64 = tx.query_row(
                "SELECT coalesce(sum(bytes),0) FROM responses", [], |row| row.get(0),
            ).map_err(storage)?;
            let mut total = usize::try_from(total_i64).map_err(|_| Fault::internal())?;
            if total > budget {
                let mut oldest = tx.prepare(
                    "SELECT rowid,bytes FROM responses WHERE last_access<?1 ORDER BY last_access,rowid",
                ).map_err(storage)?;
                let mut rows = oldest.query([access]).map_err(storage)?;
                let mut victims = Vec::new();
                while total > budget {
                    let row = rows.next().map_err(storage)?.ok_or_else(Fault::internal)?;
                    victims.push(row.get::<_, i64>(0).map_err(storage)?);
                    let victim_bytes = usize::try_from(row.get::<_, i64>(1).map_err(storage)?)
                        .map_err(|_| Fault::internal())?;
                    total -= victim_bytes;
                }
                for rowid in victims {
                    tx.execute("DELETE FROM responses WHERE rowid=?1", [rowid]).map_err(storage)?;
                }
            }
            tx.commit().map_err(storage)
        })
        .await
    }

    pub(crate) async fn response(&self, id: String) -> Result<Value> {
        self.call(move |db| {
            let (replay, wire): (Option<Vec<u8>>, Option<Vec<u8>>) = db.query_row(
                "SELECT CASE WHEN wire IS NULL THEN replay END,wire FROM responses WHERE id=?1 AND expires>?2",
                params![id, now()], |row| Ok((row.get(0)?, row.get(1)?)),
            ).optional().map_err(storage)?.ok_or_else(response_missing)?;
            let response = if let Some(wire) = wire {
                decode(&wire)?
            } else {
                let turn: StoredTurn = decode(replay.as_deref().ok_or_else(Fault::internal)?)?;
                json!({
                    "id":id,"object":"response","created_at":0,"status":"completed","store":true,
                    "model":turn.model,"previous_response_id":turn.parent,"output":turn.turn.output,
                    "error":null,"incomplete_details":null,"usage":null
                })
            };
            db.execute(
                "UPDATE responses SET last_access=(SELECT coalesce(max(last_access),0)+1 FROM responses) WHERE id=?1",
                [id],
            ).map_err(storage)?;
            Ok(response)
        }).await
    }

    pub(crate) async fn delete_response(&self, id: String) -> Result<()> {
        self.call(move |db| {
            let deleted = db.execute("DELETE FROM responses WHERE id=?1 AND expires>?2", params![id, now()])
                .map_err(storage)?;
            if deleted == 0 {
                return Err(response_missing());
            }
            Ok(())
        }).await
    }

    pub(crate) async fn chain(
        &self,
        id: String,
        model: String,
        expected_weights_digest: Option<String>,
        bytes: usize,
        access: HistoryAccess,
    ) -> Result<Vec<Turn>> {
        let worker = match access {
            HistoryAccess::Use => &self.writer,
            HistoryAccess::Peek => &self.reader,
        };
        Self::run(worker, move |db| {
            let digest = expected_weights_digest.as_deref();
            let (mut turns, ids) = match access {
                HistoryAccess::Use => read_chain(db, id, &model, digest, bytes)?,
                // One read transaction sees the whole chain at one point in time.
                HistoryAccess::Peek => {
                    let snapshot = db.transaction().map_err(storage)?;
                    read_chain(&snapshot, id, &model, digest, bytes)?
                }
            };
            if access == HistoryAccess::Use {
                let access: i64 = db.query_row(
                    "SELECT coalesce(max(last_access),0)+1 FROM responses", [], |row| row.get(0),
                ).map_err(storage)?;
                let tx = db.transaction().map_err(storage)?;
                for id in ids {
                    tx.execute("UPDATE responses SET last_access=?2 WHERE id=?1", params![id, access])
                        .map_err(storage)?;
                }
                tx.commit().map_err(storage)?;
            }
            turns.reverse();
            Ok(turns)
        })
        .await
    }

    pub(crate) async fn job_for_key(&self, key: Idempotency) -> Result<Option<String>> {
        self.call(move |db| find_job_for_key(db, &key, now())).await
    }

    pub(crate) async fn create_job(
        &self,
        id: String,
        job: ImageJob,
        ttl: Duration,
        key: Option<Idempotency>,
    ) -> Result<Option<String>> {
        let data = serde_json::to_vec(&job).map_err(|_| Fault::internal())?;
        self.call(move |db| {
            let tx = db.transaction().map_err(storage)?;
            if let Some(key) = &key {
                let at = now();
                if let Some(id) = find_job_for_key(&tx, key, at)? {
                    return Ok(Some(id));
                }
                tx.execute(
                    "DELETE FROM image_jobs WHERE idempotency_key=?1 AND expires<=?2
                     AND status NOT IN ('queued','running')",
                    params![key.0, at],
                ).map_err(storage)?;
            }
            tx.execute(
                "INSERT INTO image_jobs (id,request,status,expires,idempotency_key,request_sha256)
                 VALUES (?1,?2,'queued',?3,?4,?5)",
                params![id, data, expires(ttl), key.as_ref().map(|k| &k.0), key.as_ref().map(|k| &k.1)],
            ).map_err(storage)?;
            tx.commit().map_err(storage)?;
            Ok(None)
        })
        .await
    }

    pub(crate) async fn job(&self, id: String) -> Result<JobRecord> {
        self.call(move |db| {
            db.query_row(
                "SELECT id,status,error,result_json FROM image_jobs WHERE id=?1
                AND (expires>?2 OR status IN ('queued','running'))",
                params![id, now()],
                |row| {
                    let id: String = row.get(0)?;
                    let status: String = row.get(1)?;
                    let asset_id = (status == "completed").then(|| id.clone());
                    Ok(JobRecord {
                        id,
                        status,
                        asset_id,
                        error: row.get(2)?,
                        result: row.get::<_, Option<String>>(3)?.map(|value| {
                            serde_json::from_str(&value).map_err(|err| {
                                rusqlite::Error::FromSqlConversionFailure(
                                    3, rusqlite::types::Type::Text, Box::new(err),
                                )
                            })
                        }).transpose()?,
                    })
                },
            )
            .optional()
            .map_err(storage)?
            .ok_or_else(job_missing)
        })
        .await
    }

    pub(crate) async fn job_transition(
        &self,
        id: String,
        status: &'static str,
        error: Option<String>,
        ttl: Duration,
    ) -> Result<bool> {
        self.call(move |db| {
            let changed = db
                .execute(
                    "UPDATE image_jobs SET status=?2,error=?3,expires=?4
                WHERE id=?1 AND status IN ('queued','running')",
                    params![id, status, error, expires(ttl)],
                )
                .map_err(storage)?;
            Ok(changed != 0)
        })
        .await
    }

    pub(crate) async fn finish_job(
        &self,
        id: String,
        asset: Asset,
        result: serde_json::Value,
        ttl: Duration,
        cancel: CancellationToken,
        token_hash: Option<[u8; 32]>,
    ) -> Result<bool> {
        self.call(move |db| {
            let tx = db.transaction().map_err(storage)?;
            let cancelled = cancel.is_cancelled();
            let status = if cancelled { "cancelled" } else { "completed" };
            let changed = tx
                .execute(
                    "UPDATE image_jobs SET status=?3,expires=?2,result_json=?4
                WHERE id=?1 AND status IN ('queued','running')",
                    params![id, expires(ttl), status, (!cancelled).then(|| result.to_string())],
                )
                .map_err(storage)?;
            let published = changed != 0 && !cancelled;
            if published {
                tx.execute(
                    "INSERT INTO assets(id,media_type,content,token_sha256,token_expires) VALUES (?1,?2,?3,?4,?5)",
                    params![id, asset.media_type, asset.bytes, token_hash,
                        token_hash.map(|_| expires(ttl.min(Duration::from_secs(900))))],
                )
                .map_err(storage)?;
            }
            tx.commit().map_err(storage)?;
            Ok(published)
        })
        .await
    }

    pub(crate) async fn authorizes_asset(&self, id: String, token_hash: [u8; 32]) -> Result<bool> {
        self.call(move |db| {
            let stored: Option<Vec<u8>> = db.query_row(
                "SELECT token_sha256 FROM assets JOIN image_jobs USING(id)
                WHERE id=?1 AND expires>?2 AND token_expires>?2",
                params![id, now()], |row| row.get(0),
            ).optional().map_err(storage)?;
            Ok(stored.is_some_and(|hash| bool::from(hash.as_slice().ct_eq(&token_hash))))
        }).await
    }

    pub(crate) async fn asset(&self, id: String) -> Result<(String, Vec<u8>)> {
        self.call(move |db| {
            db.query_row(
                "SELECT media_type,content FROM assets JOIN image_jobs USING(id)
                WHERE id=?1 AND expires>?2",
                params![id, now()],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .map_err(storage)?
            .ok_or_else(|| Fault::new("asset_not_found", "The asset is unavailable or expired"))
        })
        .await
    }
}

pub(crate) fn parent_missing() -> Fault {
    Fault::new(
        "previous_response_not_found",
        "The parent response is unavailable or expired",
    )
}

pub(crate) fn history_limit() -> Fault {
    Fault::new(
        "request_too_large",
        "Response history exceeds the transport byte budget",
    )
}

pub(crate) type Idempotency = (String, [u8; 32]);

fn find_job_for_key(db: &Connection, key: &Idempotency, at: i64) -> Result<Option<String>> {
    let found: Option<(String, [u8; 32])> = db.query_row(
        "SELECT id,request_sha256 FROM image_jobs WHERE idempotency_key=?1
         AND (expires>?2 OR status IN ('queued','running'))",
        params![key.0, at],
        |row| Ok((row.get(0)?, row.get(1)?)),
    ).optional().map_err(storage)?;
    match found {
        Some((id, hash)) if key.1 == hash => Ok(Some(id)),
        Some(_) => Err(Fault::new("idempotency_key_conflict", "This key names a different image request",
        )),
        None => Ok(None),
    }
}

fn job_missing() -> Fault {
    Fault::new("job_not_found", "The image job is unavailable or expired")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::DiskFingerprint;

    fn write_gguf_shard(path: &Path, index: u32, weight: f32) {
        fn string(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend((value.len() as u64).to_le_bytes());
            bytes.extend(value.as_bytes());
        }
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3_u32.to_le_bytes());
        bytes.extend(1_u64.to_le_bytes());
        bytes.extend(3_u64.to_le_bytes());
        string(&mut bytes, "general.architecture");
        bytes.extend(8_u32.to_le_bytes());
        string(&mut bytes, "qwen4");
        for (key, value) in [("split.no", index), ("split.count", 2)] {
            string(&mut bytes, key);
            bytes.extend(4_u32.to_le_bytes());
            bytes.extend(value.to_le_bytes());
        }
        string(&mut bytes, &format!("weight.{index}"));
        bytes.extend(1_u32.to_le_bytes());
        bytes.extend(1_u64.to_le_bytes());
        bytes.extend(0_u32.to_le_bytes());
        bytes.extend(0_u64.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend(weight.to_le_bytes());
        std::fs::write(path, bytes).unwrap();
    }

    fn turn(model: &str) -> StoredTurn {
        StoredTurn {
            model: model.into(),
            parent: None,
            weights_digest: None,
            turn: Turn { input: json!("prompt"), output: vec![json!({"type":"message"})], replay: Vec::new(), tip: None },
        }
    }

    #[tokio::test]
    async fn cache_probe_history_peek_skips_a_busy_writer() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path().join("peek.db")).await.unwrap();
        store.put_turn("parent".into(), turn("fixture"), json!({}), Duration::from_secs(60), 1 << 20).await.unwrap();
        let (entered, busy) = oneshot::channel();
        let (release, held) = std::sync::mpsc::channel::<()>();
        // The writer holds an open write transaction until the peek is done.
        let writer = tokio::spawn({
            let store = store.clone();
            async move {
                store.call(move |db| {
                    let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate).map_err(storage)?;
                    tx.execute("UPDATE responses SET expires=expires+1", []).map_err(storage)?;
                    let _ = entered.send(());
                    let _ = held.recv();
                    tx.commit().map_err(storage)
                }).await
            }
        });
        busy.await.unwrap();
        let peek = store.chain("parent".into(), "fixture".into(), None, 1 << 20, HistoryAccess::Peek);
        let peek = tokio::time::timeout(Duration::from_secs(10), peek).await.expect("a peek waited for the writer");
        assert_eq!(peek.unwrap().len(), 1);
        release.send(()).unwrap();
        writer.await.unwrap().unwrap();
    }

    /// The reader opens the database the writer owns, also for a name SQLite treats specially.
    #[tokio::test]
    async fn cache_probe_history_peek_reads_the_writer_database() {
        struct Remove(Vec<PathBuf>);
        impl Drop for Remove {
            fn drop(&mut self) {
                for path in &self.0 {
                    let _ = std::fs::remove_file(path);
                }
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let special = PathBuf::from(":memory:");
        // SQLite opens `:memory:` as a file in the working directory here. A run that stops before
        // this guard drops leaves `:memory:`, `:memory:.owner`, `:memory:-wal` and `:memory:-shm` there.
        let _remove = Remove(["", ".owner", "-wal", "-shm"].iter()
            .map(|suffix| std::env::current_dir().unwrap().join(format!(":memory:{suffix}")))
            .collect());
        for path in [dir.path().join("serve.db"), special] {
            let store = Store::open(&path).await.unwrap();
            let mut parent = turn("fixture");
            store.put_turn("root".into(), parent.clone(), json!({}), Duration::from_secs(60), 1 << 20).await.unwrap();
            parent.parent = Some("root".into());
            store.put_turn("parent".into(), parent, json!({}), Duration::from_secs(60), 1 << 20).await.unwrap();
            let chain = |access| store.chain("parent".into(), "fixture".into(), None, 1 << 20, access);
            let peek = chain(HistoryAccess::Peek).await.unwrap();
            let used = chain(HistoryAccess::Use).await.unwrap();
            assert_eq!(peek.len(), 2, "{}", path.display());
            assert_eq!(serde_json::to_value(&peek).unwrap(), serde_json::to_value(&used).unwrap());
        }
    }

    #[tokio::test]
    async fn legacy_response_rows_are_readable_and_accounted_after_migration() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("serve.sqlite");
        let replay = serde_json::to_vec(&turn("fixture")).unwrap();
        {
            let db = Connection::open(&path).unwrap();
            db.execute_batch("CREATE TABLE responses(id TEXT PRIMARY KEY, replay BLOB NOT NULL, expires INTEGER NOT NULL)").unwrap();
            db.execute("INSERT INTO responses VALUES ('legacy',?1,?2)", params![replay, now() + 60]).unwrap();
        }
        let store = Store::open(&path).await.unwrap();
        let legacy = store.response("legacy".into()).await.unwrap();
        assert_eq!(legacy["model"], "fixture");
        assert_eq!(legacy["output"], json!([{"type":"message"}]));
        let db = Connection::open(&path).unwrap();
        let bytes: i64 = db.query_row("SELECT bytes FROM responses WHERE id='legacy'", [], |row| row.get(0)).unwrap();
        assert_eq!(bytes, replay.len() as i64);
        db.execute("UPDATE responses SET expires=0", []).unwrap();
        assert_eq!(store.response("legacy".into()).await.unwrap_err().code, "response_not_found");
        assert_eq!(store.delete_response("legacy".into()).await.unwrap_err().code, "response_not_found");
    }

    #[tokio::test]
    async fn response_lru_charges_wire_bytes_and_refreshes_successful_reads() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path().join("serve.sqlite")).await.unwrap();
        let turn = turn("fixture");
        let wire = json!({"output":"x".repeat(512)});
        let row_size = serde_json::to_vec(&turn).unwrap().len() + serde_json::to_vec(&wire).unwrap().len();
        for id in ["keep", "evict", "new"] {
            store.put_turn(id.into(), turn.clone(), wire.clone(), Duration::from_secs(60), 2 * row_size)
                .await.unwrap();
            if id == "evict" {
                assert_eq!(store.response("keep".into()).await.unwrap(), wire);
            }
        }
        assert_eq!(store.response("evict".into()).await.unwrap_err().code, "response_not_found");
        for id in ["keep", "new"] {
            assert_eq!(store.response(id.into()).await.unwrap(), wire);
        }
    }

    #[tokio::test]
    async fn replacing_second_gguf_shard_invalidates_response_history() {
        let dir = tempfile::tempdir().unwrap();
        let first = dir.path().join("weights-00001-of-00002.gguf");
        let second = dir.path().join("weights-00002-of-00002.gguf");
        write_gguf_shard(&first, 0, 1.0);
        write_gguf_shard(&second, 1, 2.0);
        vesperforge::gguf::Checkpoint::open(&first).unwrap();
        let before = DiskFingerprint::capture(&first).unwrap();
        assert_eq!(before.entries.len(), 2);

        let store = Store::open(dir.path().join("serve.sqlite")).await.unwrap();
        store
            .put_turn(
                "first".into(),
                StoredTurn {
                    model: "qwen".into(),
                    parent: None,
                    weights_digest: Some(before.weights_digest.clone()),
                    turn: Turn {
                        input: serde_json::json!("prompt"),
                        output: Vec::new(),
                        replay: Vec::new(),
                        tip: None,
                    },
                },
                json!({"id":"first"}),
                Duration::from_secs(60),
                4096,
            )
            .await
            .unwrap();
        let previous = store
            .chain(
                "first".into(),
                "qwen".into(),
                Some(before.weights_digest.clone()),
                1024,
                HistoryAccess::Use,
            )
            .await
            .unwrap();
        assert_eq!(previous.len(), 1);

        write_gguf_shard(&second, 1, 3.0);
        vesperforge::gguf::Checkpoint::open(&first).unwrap();
        assert!(before.has_changed());
        let after = DiskFingerprint::capture(&first).unwrap();
        assert_ne!(before.weights_digest, after.weights_digest);
        let error = store
            .chain(
                "first".into(),
                "qwen".into(),
                Some(after.weights_digest),
                1024,
                HistoryAccess::Use,
            )
            .await
            .unwrap_err();
        assert_eq!(error.code, "invalid_request");
        assert!(error.message.contains("different checkpoint digest"));
    }
}
