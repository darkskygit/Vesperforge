use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, Transaction, TransactionBehavior, params};

use super::KernelError;
use super::lock::ProcLock;

/// File write lock protocol of this build. Every row this build inserts into `run`, `exec` or
/// `file_rollback_file` carries it, and `ensure_schema` installs triggers that refuse rows from
/// an older build. The older build takes file write locks under other keys, so it must not keep
/// writing once a newer process has opened the database.
pub const WRITE_LOCK_PROTOCOL: i64 = 2;

/// Refuses rows from a build with an older file write lock protocol. Rows inserted before the
/// upgrade keep the column default and stay readable and updatable.
const LOCK_PROTOCOL_TRIGGERS: &str = r#"
CREATE TRIGGER IF NOT EXISTS run_lock_protocol BEFORE INSERT ON run
WHEN NEW.lock_protocol < 2 BEGIN SELECT RAISE(ABORT, 'data directory requires write lock protocol v2'); END;
CREATE TRIGGER IF NOT EXISTS exec_lock_protocol BEFORE INSERT ON exec
WHEN NEW.lock_protocol < 2 BEGIN SELECT RAISE(ABORT, 'data directory requires write lock protocol v2'); END;
CREATE TRIGGER IF NOT EXISTS file_rollback_file_lock_protocol BEFORE INSERT ON file_rollback_file
WHEN NEW.lock_protocol < 2 BEGIN SELECT RAISE(ABORT, 'data directory requires write lock protocol v2'); END;
"#;

/// Schema of `harness.sqlite`. `assetpack` keeps its own `ap_` tables in the same file.
pub const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS session (
    id              INTEGER PRIMARY KEY,
    uid             TEXT NOT NULL UNIQUE,
    workspace_root  TEXT NOT NULL,
    title           TEXT NOT NULL DEFAULT '',
    active_branch   TEXT NOT NULL DEFAULT 'main',
    created_ms      INTEGER NOT NULL,
    archived        INTEGER NOT NULL DEFAULT 0
) STRICT;

CREATE TABLE IF NOT EXISTS session_plugin_disabled (
    session_id      INTEGER NOT NULL REFERENCES session(id) ON DELETE CASCADE,
    plugin_id       TEXT NOT NULL,
    updated_ms      INTEGER NOT NULL,
    PRIMARY KEY (session_id, plugin_id)
) STRICT, WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS generation (
    id              INTEGER PRIMARY KEY,
    session_id      INTEGER NOT NULL REFERENCES session(id) ON DELETE CASCADE,
    registry_rev    INTEGER NOT NULL,
    provider        TEXT NOT NULL,
    protocol        TEXT NOT NULL,
    model           TEXT NOT NULL,
    weights_digest  TEXT,
    response_id     TEXT,
    prefix_hash     BLOB,
    tokens_in       INTEGER,
    tokens_out      INTEGER,
    cache_read      INTEGER,
    cache_write     INTEGER
) STRICT;

CREATE TABLE IF NOT EXISTS node (
    id              INTEGER PRIMARY KEY,
    session_id      INTEGER NOT NULL REFERENCES session(id) ON DELETE CASCADE,
    parent_id       INTEGER REFERENCES node(id),
    gen_id          INTEGER REFERENCES generation(id),
    kind            TEXT NOT NULL CHECK (kind IN ('system', 'user', 'assistant', 'reasoning', 'tool_call',
                        'tool_result', 'skipped_tool_result', 'compaction', 'summary', 'plugin_state_patch',
                        'config', 'inject', 'override', 'file_rollback')),
    call_node_id    INTEGER REFERENCES node(id),
    call_id         TEXT,
    body            TEXT NOT NULL DEFAULT '',
    meta_json       TEXT,
    created_ms      INTEGER NOT NULL,
    CHECK (parent_id IS NULL OR parent_id < id),
    CHECK (call_node_id IS NULL OR call_node_id < id)
) STRICT;
CREATE INDEX IF NOT EXISTS idx_node_session_id ON node(session_id, id);
CREATE INDEX IF NOT EXISTS idx_node_parent ON node(parent_id);
CREATE INDEX IF NOT EXISTS idx_node_gen ON node(gen_id);

CREATE TABLE IF NOT EXISTS branch (
    session_id      INTEGER NOT NULL REFERENCES session(id) ON DELETE CASCADE,
    id              TEXT NOT NULL,
    name            TEXT NOT NULL,
    head_node_id    INTEGER REFERENCES node(id),
    rev             INTEGER NOT NULL DEFAULT 0,
    updated_ms      INTEGER NOT NULL,
    PRIMARY KEY (session_id, id)
) STRICT;

CREATE TABLE IF NOT EXISTS provider_opaque (
    node_id         INTEGER NOT NULL REFERENCES node(id) ON DELETE CASCADE,
    provider_family TEXT NOT NULL,
    opaque_blob     BLOB NOT NULL,
    PRIMARY KEY (node_id, provider_family)
) STRICT, WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS run (
    id              INTEGER PRIMARY KEY,
    session_id      INTEGER NOT NULL REFERENCES session(id) ON DELETE CASCADE,
    branch_id       TEXT NOT NULL,
    owner           TEXT NOT NULL,
    turn_key        TEXT,
    epoch           INTEGER NOT NULL,
    tail_node_id    INTEGER REFERENCES node(id),
    status          TEXT NOT NULL CHECK (status IN ('running', 'parked', 'fenced', 'done', 'aborted', 'interrupted', 'failed')),
    draft_json      TEXT NOT NULL DEFAULT '',
    updated_ms      INTEGER NOT NULL,
    lock_protocol   INTEGER NOT NULL DEFAULT 1
) STRICT;
CREATE UNIQUE INDEX IF NOT EXISTS idx_run_active_branch
    ON run(session_id, branch_id) WHERE status IN ('running', 'parked');
CREATE INDEX IF NOT EXISTS idx_run_owner_active ON run(owner) WHERE status IN ('running', 'parked');

CREATE TABLE IF NOT EXISTS steer_queue (
    seq             INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      INTEGER NOT NULL REFERENCES session(id) ON DELETE CASCADE,
    run_id          INTEGER NOT NULL REFERENCES run(id) ON DELETE CASCADE,
    op_id           TEXT NOT NULL,
    payload_json    TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('queued', 'applied', 'unapplied')),
    reason          TEXT,
    applied_node_id INTEGER REFERENCES node(id),
    created_ms      INTEGER NOT NULL,
    UNIQUE (session_id, op_id)
) STRICT;

CREATE TABLE IF NOT EXISTS exec (
    call_node_id    INTEGER PRIMARY KEY REFERENCES node(id) ON DELETE CASCADE,
    run_id          INTEGER NOT NULL REFERENCES run(id),
    class           TEXT NOT NULL CHECK (class IN ('read', 'fs_write', 'shell', 'plugin', 'mcp')),
    state           TEXT NOT NULL CHECK (state IN ('awaiting', 'approved', 'intent', 'done', 'unknown', 'failed', 'denied')),
    final_args_json TEXT,
    approval_fp     TEXT,
    file_path       TEXT,
    write_target    TEXT,
    write_inode     TEXT,
    before_recipe   BLOB,
    after_recipe    BLOB,
    receipt_recipe  BLOB,
    lock_protocol   INTEGER NOT NULL DEFAULT 1
) STRICT;
CREATE INDEX IF NOT EXISTS idx_exec_run ON exec(run_id);

CREATE TABLE IF NOT EXISTS fs_write_file (
    call_node_id     INTEGER NOT NULL REFERENCES exec(call_node_id) ON DELETE CASCADE,
    file_path        TEXT NOT NULL,
    before_blob_hash TEXT,
    after_blob_hash  TEXT,
    before_json      TEXT NOT NULL,
    after_json       TEXT NOT NULL,
    PRIMARY KEY (call_node_id, file_path)
) STRICT, WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS file_rollback_file (
    node_id         INTEGER NOT NULL REFERENCES node(id) ON DELETE CASCADE,
    file_path       TEXT NOT NULL,
    owner           TEXT NOT NULL,
    workspace_root  TEXT NOT NULL,
    state           TEXT NOT NULL CHECK (state IN ('intent', 'done', 'unknown')),
    outcome         TEXT,
    initial_outcome TEXT NOT NULL,
    saved_blob_hash TEXT,
    replaced_mode   INTEGER,
    preserved_json  TEXT NOT NULL DEFAULT '[]',
    error           TEXT,
    updated_ms      INTEGER NOT NULL,
    restore_json    TEXT NOT NULL,
    lock_protocol   INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (node_id, file_path)
) STRICT, WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_file_rollback_intent
    ON file_rollback_file(owner) WHERE state = 'intent';
CREATE INDEX IF NOT EXISTS idx_file_rollback_workspace_intent
    ON file_rollback_file(workspace_root) WHERE state = 'intent';

CREATE TABLE IF NOT EXISTS stage_layout (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_root  TEXT NOT NULL UNIQUE,
    layout_json     TEXT NOT NULL,
    title           TEXT NOT NULL,
    updated_ms      INTEGER NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS plugin_state_patch (
    node_id         INTEGER NOT NULL REFERENCES node(id) ON DELETE CASCADE,
    plugin_id       TEXT NOT NULL,
    state_key       TEXT NOT NULL,
    value_json      TEXT,
    PRIMARY KEY (node_id, plugin_id, state_key)
) STRICT, WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS session_kv (
    session_id      INTEGER NOT NULL REFERENCES session(id) ON DELETE CASCADE,
    plugin_id       TEXT NOT NULL,
    state_key       TEXT NOT NULL,
    value_json      TEXT NOT NULL,
    PRIMARY KEY (session_id, plugin_id, state_key)
) STRICT, WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS node_blob (
    node_id         INTEGER NOT NULL REFERENCES node(id) ON DELETE CASCADE,
    slot            TEXT NOT NULL,
    recipe_hash     BLOB NOT NULL,
    content_hash    BLOB NOT NULL,
    mime            TEXT NOT NULL,
    byte_len        INTEGER NOT NULL,
    PRIMARY KEY (node_id, slot)
) STRICT, WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_node_blob_content ON node_blob(content_hash);

CREATE TABLE IF NOT EXISTS upload_pin (
    pin_id          TEXT PRIMARY KEY,
    recipe_hash     BLOB NOT NULL,
    mime            TEXT NOT NULL,
    expires_ms      INTEGER NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS change_log (
    seq             INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      INTEGER NOT NULL,
    op_id           TEXT NOT NULL,
    payload_json    TEXT NOT NULL,
    UNIQUE (session_id, op_id)
) STRICT;
CREATE INDEX IF NOT EXISTS idx_change_log_branch
    ON change_log(session_id, json_extract(payload_json, '$.addr.branch'), seq);
CREATE INDEX IF NOT EXISTS idx_change_log_usage
    ON change_log(session_id, json_extract(payload_json, '$.addr.branch'), seq)
    WHERE json_extract(payload_json, '$.ev.type') = 'usage_updated';

CREATE TABLE IF NOT EXISTS host_action_pending (
    session_id      INTEGER NOT NULL REFERENCES session(id) ON DELETE CASCADE,
    op_id           TEXT NOT NULL,
    fingerprint     TEXT NOT NULL,
    owner           TEXT NOT NULL,
    state           TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending', 'unknown', 'failed')),
    error           TEXT,
    PRIMARY KEY (session_id, op_id)
) STRICT, WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS op_receipt (
    session_id      INTEGER NOT NULL,
    op_id           TEXT NOT NULL,
    fingerprint     TEXT NOT NULL,
    PRIMARY KEY (session_id, op_id)
) STRICT, WITHOUT ROWID;
"#;

/// Opens one connection to the shared database with the multi-process settings every connection
/// must carry: WAL, a 5 s busy timeout and foreign keys.
pub fn open(path: &Path) -> Result<Connection, KernelError> {
    let conn = Connection::open(path)?;
    conn.busy_timeout(Duration::from_millis(5000))?;
    let mode: String = conn.query_row("PRAGMA journal_mode = WAL", [], |row| row.get(0))?;
    if !mode.eq_ignore_ascii_case("wal") {
        return Err(KernelError::Invalid(format!(
            "database refused WAL mode ({mode})"
        )));
    }
    conn.pragma_update(None, "foreign_keys", true)?;
    conn.pragma_update(None, "synchronous", "NORMAL")?;
    Ok(conn)
}

/// Runs `body` in one `BEGIN IMMEDIATE` transaction. Every write goes through here so the write
/// lock is taken up front and a reader never upgrades into `SQLITE_BUSY`. Keep model streams,
/// tool runs and chunk compression outside `body`.
pub fn write_tx<T>(
    conn: &mut Connection,
    body: impl FnOnce(&Transaction<'_>) -> Result<T, KernelError>,
) -> Result<T, KernelError> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let out = body(&tx)?;
    tx.commit()?;
    Ok(out)
}

/// Creates every table and index. Safe to run from several processes at once.
///
/// `lock` is the instance lock of this process. Before the transaction that installs the write
/// lock protocol triggers commits, it confirms that no live process of an older build holds a
/// lock beside it, and the transaction rolls back if one does.
pub fn ensure_schema(conn: &mut Connection, lock: &ProcLock) -> Result<(), KernelError> {
    use rusqlite::OptionalExtension;

    // Legacy rename keeps every incoming reference pointed at the replacement table.
    conn.pragma_update(None, "foreign_keys", false)?;
    if let Err(err) = conn.pragma_update(None, "legacy_alter_table", true) {
        conn.pragma_update(None, "foreign_keys", true)?;
        return Err(err.into());
    }
    let result = (|| -> Result<(), KernelError> {
        write_tx(conn, |tx| {
            let node_sql: Option<String> = tx
                .query_row(
                    "SELECT sql FROM sqlite_schema WHERE type = 'table' AND name = 'node'",
                    [],
                    |row| row.get(0),
                )
                .optional()?;
            if node_sql.is_some_and(|sql| !sql.contains("'file_rollback'")) {
                tx.execute_batch("ALTER TABLE node RENAME TO old_node")?;
                tx.execute_batch(SCHEMA)?;
                tx.execute_batch(
                    "INSERT INTO node (id, session_id, parent_id, gen_id, kind, call_node_id, call_id, body, meta_json, created_ms)
                     SELECT id, session_id, parent_id, gen_id, kind, call_node_id, call_id, body, meta_json, created_ms
                     FROM old_node;
                     DROP TABLE old_node;",
                )?;
            }
            tx.execute_batch(SCHEMA)?;
            if !has_column(tx, "exec", "write_target")? {
                tx.execute_batch(
                    "ALTER TABLE exec ADD COLUMN write_target TEXT;
                     ALTER TABLE exec ADD COLUMN write_inode TEXT;",
                )?;
            }
            if !has_column(tx, "file_rollback_file", "replaced_mode")? {
                tx.execute_batch(
                    "ALTER TABLE file_rollback_file ADD COLUMN replaced_mode INTEGER;
                     ALTER TABLE file_rollback_file ADD COLUMN preserved_json TEXT NOT NULL DEFAULT '[]';",
                )?;
            }
            for table in ["run", "exec", "file_rollback_file"] {
                if !has_column(tx, table, "lock_protocol")? {
                    tx.execute_batch(&format!(
                        "ALTER TABLE {table} ADD COLUMN lock_protocol INTEGER NOT NULL DEFAULT 1"
                    ))?;
                }
            }
            tx.execute_batch(LOCK_PROTOCOL_TRIGGERS)?;
            if !has_column(tx, "host_action_pending", "state")? {
                tx.execute_batch(
                    "ALTER TABLE host_action_pending ADD COLUMN state TEXT NOT NULL
                     DEFAULT 'pending' CHECK (state IN ('pending', 'unknown', 'failed'));
                     ALTER TABLE host_action_pending ADD COLUMN error TEXT;",
                )?;
            }
            assetpack::RusqliteStore::from_connection_with_options(
                tx,
                super::blob::store_options(),
            )
            .map_err(|err| KernelError::Blob(err.to_string()))?;
            lock.reject_legacy_peers()?;
            Ok(())
        })?;
        let violation = conn
            .query_row("PRAGMA foreign_key_check", [], |row| {
                row.get::<_, String>(0)
            })
            .optional()?;
        if let Some(table) = violation {
            return Err(KernelError::Invalid(format!(
                "foreign key violation in {table}"
            )));
        }
        Ok(())
    })();
    let legacy = conn.pragma_update(None, "legacy_alter_table", false);
    let foreign = conn.pragma_update(None, "foreign_keys", true);
    result?;
    legacy?;
    foreign?;
    Ok(())
}

fn has_column(conn: &Connection, table: &str, column: &str) -> rusqlite::Result<bool> {
    conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM pragma_table_info(?1) WHERE name = ?2)",
        params![table, column],
        |row| row.get(0),
    )
}

pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}
