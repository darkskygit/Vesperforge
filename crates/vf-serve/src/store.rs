use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use subtle::ConstantTimeEq;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::backend::{Asset, Fault, ImageJob, Result, Turn};

type Command = Box<dyn FnOnce(&mut Connection) + Send>;

#[derive(Clone)]
pub struct Store(mpsc::Sender<Command>);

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

fn open_owned_db(path: &Path) -> Result<(Connection, File)> {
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
    let db = Connection::open(path).map_err(storage)?;
    Ok((db, owner))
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
        !self.0.is_closed()
    }
    pub async fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_owned();
        let (tx, mut rx) = mpsc::channel::<Command>(128);
        let (ready_tx, ready_rx) = oneshot::channel();
        std::thread::Builder::new()
            .name("vf-metadata".into())
            .spawn(move || {
                let init = || -> Result<(Connection, File)> {
                    let (db, owner) = open_owned_db(&path)?;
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
                    db.execute_batch("CREATE INDEX IF NOT EXISTS responses_access ON responses(last_access); COMMIT")
                        .map_err(storage)?;
                    Ok((db, owner))
                };
                match init() {
                    Ok((mut db, _owner)) => {
                        let _ = ready_tx.send(Ok(()));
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
        ready_rx.await.map_err(|_| Fault::internal())??;
        Ok(Self(tx))
    }

    async fn call<T: Send + 'static>(
        &self,
        operation: impl FnOnce(&mut Connection) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let (tx, rx) = oneshot::channel();
        self.0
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
    ) -> Result<Vec<Turn>> {
        self.call(move |db| {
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
                    (expected_weights_digest.as_deref(), stored_digest.as_deref())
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
            drop(query);
            let access: i64 = db.query_row(
                "SELECT coalesce(max(last_access),0)+1 FROM responses", [], |row| row.get(0),
            ).map_err(storage)?;
            let tx = db.transaction().map_err(storage)?;
            for id in ids {
                tx.execute("UPDATE responses SET last_access=?2 WHERE id=?1", params![id, access])
                    .map_err(storage)?;
            }
            tx.commit().map_err(storage)?;
            turns.reverse();
            Ok(turns)
        })
        .await
    }

    pub(crate) async fn create_job(&self, id: String, job: ImageJob, ttl: Duration) -> Result<()> {
        let data = serde_json::to_vec(&job).map_err(|_| Fault::internal())?;
        self.call(move |db| {
            db.execute(
                "INSERT INTO image_jobs VALUES (?1,?2,'queued',NULL,?3)",
                params![id, data, expires(ttl)],
            )
            .map_err(storage)?;
            Ok(())
        })
        .await
    }

    pub(crate) async fn job(&self, id: String) -> Result<JobRecord> {
        self.call(move |db| {
            db.query_row(
                "SELECT id,status,error FROM image_jobs WHERE id=?1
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
                    "UPDATE image_jobs SET status=?3,expires=?2
                WHERE id=?1 AND status IN ('queued','running')",
                    params![id, expires(ttl), status],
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
            )
            .await
            .unwrap_err();
        assert_eq!(error.code, "invalid_request");
        assert!(error.message.contains("different checkpoint digest"));
    }
}
