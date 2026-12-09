use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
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
                    let has_digest = db
                        .prepare("PRAGMA table_info(responses)")
                        .and_then(|mut stmt| {
                            let rows = stmt.query_map([], |row| row.get::<_, String>(1))?;
                            let mut found = false;
                            for col in rows {
                                if col? == "weights_digest" {
                                    found = true;
                                }
                            }
                            Ok(found)
                        })
                        .map_err(storage)?;
                    if !has_digest {
                        db.execute("ALTER TABLE responses ADD COLUMN weights_digest TEXT", [])
                            .map_err(storage)?;
                    }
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

    pub(crate) async fn put_turn(&self, id: String, turn: StoredTurn, ttl: Duration) -> Result<()> {
        let data = serde_json::to_vec(&turn).map_err(|_| Fault::internal())?;
        self.call(move |db| {
            let tx = db.transaction().map_err(storage)?;
            // Keep ancestors readable for the life of the newly committed child.
            let deadline = expires(ttl);
            let mut parent = turn.parent;
            while let Some(key) = parent {
                let data: Vec<u8> = tx
                    .query_row("SELECT replay FROM responses WHERE id=?1", [&key], |row| {
                        row.get(0)
                    })
                    .optional()
                    .map_err(storage)?
                    .ok_or_else(parent_missing)?;
                parent = decode::<StoredTurn>(&data)?.parent;
                tx.execute(
                    "UPDATE responses SET expires=max(expires,?2) WHERE id=?1",
                    params![key, deadline],
                )
                .map_err(storage)?;
            }
            let digest = turn.weights_digest.clone();
            tx.execute(
                "INSERT INTO responses(id, replay, expires, weights_digest) VALUES (?1,?2,?3,?4)",
                params![id, data, deadline, digest],
            )
            .map_err(storage)?;
            tx.commit().map_err(storage)
        })
        .await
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
                turns.push(row.turn);
            }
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
                    "INSERT INTO assets VALUES (?1,?2,?3)",
                    params![id, asset.media_type, asset.bytes],
                )
                .map_err(storage)?;
            }
            tx.commit().map_err(storage)?;
            Ok(published)
        })
        .await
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
                Duration::from_secs(60),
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
