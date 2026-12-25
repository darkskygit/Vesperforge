use std::fs::{File, TryLockError};
use std::future::Future;
use std::ops::{Deref, DerefMut};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::task::{Context, Poll, Wake, Waker};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OpenFlags, OptionalExtension, Transaction, TransactionBehavior, params};

use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot};

use super::{KernelError, lock as mutex_lock};
use super::lock::ProcLock;

/// Write protocol of this build. Every row this build inserts into `run`, `exec` or
/// `file_rollback_file` carries it, every write transaction records it in `writer_protocol`, and
/// the instance lock file carries it as its mark. `ensure_schema` installs triggers that refuse
/// rows from an older build and writes to member sessions from a build that does not know the
/// member rules. Protocol 2 changed the file write lock keys. Protocol 3 added teams.
/// Protocol 4 gates team turn admission with the member workspace lock.
pub const WRITE_LOCK_PROTOCOL: i64 = 4;

/// Tables whose rows belong to one session, with the expression that names the session of the
/// row `{row}`. A member session changes only in a transaction that records the current write
/// protocol, so an older build can still use other sessions but never a member session.
const MEMBER_ROWS: &[(&str, &str)] = &[
    ("session", "{row}.id"),
    ("branch", "{row}.session_id"),
    ("node", "{row}.session_id"),
    ("run", "{row}.session_id"),
    (
        "exec",
        "(SELECT session_id FROM run WHERE id = {row}.run_id)",
    ),
    ("steer_queue", "{row}.session_id"),
    ("change_log", "{row}.session_id"),
    ("op_receipt", "{row}.session_id"),
    ("host_action_pending", "{row}.session_id"),
    ("session_kv", "{row}.session_id"),
    ("session_plugin_disabled", "{row}.session_id"),
    ("background_job", "{row}.session_id"),
    ("node_label", "{row}.session_id"),
];

/// Triggers that depend on the write protocol, as `(name, sql)`. The SQL matches the text SQLite
/// stores, so `ensure_schema` rebuilds exactly the triggers an older build installed.
fn protocol_triggers() -> Vec<(String, String)> {
    let protocol = WRITE_LOCK_PROTOCOL;
    let mut triggers = Vec::new();
    // Rows inserted before an upgrade keep their protocol and stay readable and updatable.
    for table in ["run", "exec", "file_rollback_file"] {
        let name = format!("{table}_lock_protocol");
        let sql = format!(
            "CREATE TRIGGER {name} BEFORE INSERT ON {table}\n\
             WHEN NEW.lock_protocol < {protocol} BEGIN SELECT RAISE(ABORT, \
             'data directory requires write lock protocol v{protocol}'); END"
        );
        triggers.push((name, sql));
    }
    for (table, session) in MEMBER_ROWS {
        for (op, rows) in [
            ("insert", &["NEW"][..]),
            ("update", &["OLD", "NEW"][..]),
            ("delete", &["OLD"][..]),
        ] {
            let sessions = rows
                .iter()
                .map(|row| session.replace("{row}", row))
                .collect::<Vec<_>>()
                .join(", ");
            let name = format!("{table}_{op}_member_writer");
            let sql = format!(
                "CREATE TRIGGER {name} BEFORE {} ON {table}\n\
                 WHEN NOT EXISTS (SELECT 1 FROM writer_protocol WHERE protocol >= {protocol})\n\
                 AND EXISTS (SELECT 1 FROM member WHERE session_id IN ({sessions}))\n\
                 BEGIN SELECT RAISE(ABORT, 'member sessions require write lock protocol v{protocol}'); END",
                op.to_uppercase()
            );
            triggers.push((name, sql));
        }
    }
    triggers
}

/// Schema of `harness.sqlite`. `assetpack` keeps its own `ap_` tables in the same file.
pub const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS session (
    id              INTEGER PRIMARY KEY,
    uid             TEXT NOT NULL UNIQUE,
    workspace_root  TEXT NOT NULL,
    source_workspace TEXT,
    title           TEXT NOT NULL DEFAULT '',
    active_branch   TEXT NOT NULL DEFAULT 'main',
    created_ms      INTEGER NOT NULL,
    archived        INTEGER NOT NULL DEFAULT 0,
    meta_rev        INTEGER NOT NULL DEFAULT 0,
    title_source    TEXT NOT NULL DEFAULT 'empty' CHECK (title_source IN ('empty', 'generated', 'agent', 'user')),
    -- Set once the session claimed its one generated title, so a title is never made twice.
    title_attempted INTEGER NOT NULL DEFAULT 0,
    -- Approval mode a person chose for the session. NULL keeps the launch mode.
    permission_mode TEXT CHECK (permission_mode IN ('plan', 'ask', 'sandbox-auto', 'full-access')),
    -- The mode the session had before it entered plan mode, so it can go back to it.
    pre_plan_mode   TEXT CHECK (pre_plan_mode IN ('ask', 'sandbox-auto', 'full-access'))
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
    cache_write     INTEGER,
    ttft_ms         INTEGER,
    prefill_tokens  INTEGER,
    prefill_ms      INTEGER,
    decode_ms       INTEGER,
    duration_ms     INTEGER,
    effort          TEXT
) STRICT;

CREATE INDEX IF NOT EXISTS idx_generation_session ON generation(session_id);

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
-- Unique so a row can name a node together with the session that owns it.
CREATE UNIQUE INDEX IF NOT EXISTS idx_node_session_id ON node(session_id, id);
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

CREATE TABLE IF NOT EXISTS node_label (
    session_id      INTEGER NOT NULL REFERENCES session(id) ON DELETE CASCADE,
    node_id         INTEGER NOT NULL REFERENCES node(id) ON DELETE CASCADE,
    label           TEXT NOT NULL,
    updated_ms      INTEGER NOT NULL,
    PRIMARY KEY (session_id, node_id)
) STRICT, WITHOUT ROWID;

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
    started_ms      INTEGER,
    updated_ms      INTEGER NOT NULL,
    lock_protocol   INTEGER NOT NULL DEFAULT 1,
    error_text      TEXT,
    reason          TEXT
) STRICT;
CREATE UNIQUE INDEX IF NOT EXISTS idx_run_active_branch
    ON run(session_id, branch_id) WHERE status IN ('running', 'parked');
CREATE INDEX IF NOT EXISTS idx_run_owner_active ON run(owner) WHERE status IN ('running', 'parked');
CREATE INDEX IF NOT EXISTS idx_run_session_running ON run(session_id, id) WHERE status = 'running';
CREATE INDEX IF NOT EXISTS idx_run_session ON run(session_id, id);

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
    audience        TEXT NOT NULL DEFAULT 'both',
    PRIMARY KEY (node_id, slot)
) STRICT, WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_node_blob_content ON node_blob(content_hash);
-- Metadata of one attachment, written once with its slot. Lists read `summary_json` and never the
-- full `meta_json` behind it.
CREATE TABLE IF NOT EXISTS node_blob_meta (
    node_id         INTEGER NOT NULL,
    slot            TEXT NOT NULL,
    summary_json    TEXT NOT NULL,
    meta_json       TEXT NOT NULL,
    PRIMARY KEY (node_id, slot),
    FOREIGN KEY (node_id, slot) REFERENCES node_blob(node_id, slot) ON DELETE CASCADE
) STRICT;
CREATE INDEX IF NOT EXISTS idx_node_call ON node(call_node_id, id) WHERE call_node_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS plugin_receipt_index (
    call_node_id INTEGER PRIMARY KEY REFERENCES node(id) ON DELETE CASCADE,
    plugin_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    session_id INTEGER NOT NULL REFERENCES session(id) ON DELETE CASCADE,
    branch_id TEXT NOT NULL,
    status TEXT NOT NULL,
    created_ms INTEGER NOT NULL,
    summary_json TEXT NOT NULL DEFAULT '{}'
) STRICT;
CREATE INDEX IF NOT EXISTS idx_plugin_receipt_cursor
    ON plugin_receipt_index(plugin_id, created_ms DESC, call_node_id DESC);

CREATE TABLE IF NOT EXISTS backend_task (
    call_node_id INTEGER PRIMARY KEY REFERENCES node(id) ON DELETE CASCADE,
    run_id INTEGER NOT NULL REFERENCES run(id) ON DELETE CASCADE,
    owner TEXT NOT NULL, plugin_id TEXT NOT NULL, endpoint TEXT NOT NULL,
    request_json TEXT NOT NULL, job_id TEXT, cancel INTEGER NOT NULL DEFAULT 0,
    started_ms INTEGER NOT NULL
) STRICT;

-- Attachment metadata of an older build by content hash. Only read for a slot without its own row.
CREATE TABLE IF NOT EXISTS blob_meta (
    content_hash BLOB PRIMARY KEY, meta_json TEXT NOT NULL
) STRICT, WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS blob_pin (
    content_hash BLOB NOT NULL, plugin_id TEXT NOT NULL, label TEXT NOT NULL DEFAULT '',
    created_ms INTEGER NOT NULL, mime TEXT NOT NULL, PRIMARY KEY (content_hash, plugin_id)
) STRICT, WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS blob_variant (
    source_hash BLOB NOT NULL, max_edge INTEGER NOT NULL, variant_recipe_hash BLOB NOT NULL,
    mime TEXT NOT NULL, PRIMARY KEY (source_hash, max_edge)
) STRICT, WITHOUT ROWID;

-- Display size of a stored image, read from its header when the content is stored. Garbage
-- collection drops it with the content.
CREATE TABLE IF NOT EXISTS blob_image_size (
    content_hash    BLOB PRIMARY KEY,
    width           INTEGER NOT NULL CHECK (width > 0),
    height          INTEGER NOT NULL CHECK (height > 0)
) STRICT, WITHOUT ROWID;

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

CREATE TABLE IF NOT EXISTS background_job (
    job_id          TEXT PRIMARY KEY,
    session_id      INTEGER NOT NULL REFERENCES session(id) ON DELETE CASCADE,
    branch_id       TEXT NOT NULL,
    call_node_id    INTEGER NOT NULL,
    owner           TEXT NOT NULL DEFAULT '',
    command         TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('running', 'exited', 'stopped', 'lost')),
    exit_code       INTEGER,
    started_ms      INTEGER NOT NULL,
    ended_ms        INTEGER,
    tail_json       TEXT NOT NULL DEFAULT '[]',
    pgid            INTEGER,
    proc_start_id   TEXT
) STRICT;
CREATE INDEX IF NOT EXISTS idx_background_job_session
    ON background_job(session_id, started_ms);
CREATE INDEX IF NOT EXISTS idx_background_job_running
    ON background_job(session_id) WHERE status = 'running';
-- Team events by member and team sequence number. A query uses it only when its scope filter is
-- this predicate word for word.
CREATE INDEX IF NOT EXISTS idx_change_log_team
    ON change_log(session_id, json_extract(payload_json, '$.ev.value.seq'))
    WHERE json_extract(payload_json, '$.ev.scope') IN ('team_mail', 'team_wake', 'team_run');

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

-- Holds the write protocol of the writer only inside its own write transaction.
CREATE TABLE IF NOT EXISTS writer_protocol (
    protocol        INTEGER PRIMARY KEY
) STRICT;

-- A team. Its lead is a member of it, so the first commit writes both rows.
CREATE TABLE IF NOT EXISTS team (
    id               INTEGER PRIMARY KEY,
    lead_session_id  INTEGER NOT NULL UNIQUE,
    preset           TEXT NOT NULL,
    budget           TEXT NOT NULL,
    receive_external INTEGER NOT NULL DEFAULT 1 CHECK (receive_external IN (0, 1)),
    seq              INTEGER NOT NULL DEFAULT 0,
    -- Runs that posts of members started since a person last wrote to the team.
    wakes            INTEGER NOT NULL DEFAULT 0 CHECK (wakes >= 0),
    UNIQUE (lead_session_id, id),
    FOREIGN KEY (lead_session_id, id) REFERENCES member(session_id, team_id)
        DEFERRABLE INITIALLY DEFERRED
) STRICT;

-- One row per member session. The row is its identity: only the status and the wait change.
-- `started_by` is the lead that started the member and `source_node` its call in the lead
-- session. Both are NULL for the lead.
CREATE TABLE IF NOT EXISTS member (
    session_id      INTEGER PRIMARY KEY REFERENCES session(id),
    team_id         INTEGER NOT NULL REFERENCES team(id),
    started_by      INTEGER,
    source_node     INTEGER,
    status          TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'exited')),
    wait_for        TEXT,
    UNIQUE (session_id, team_id),
    FOREIGN KEY (started_by, team_id) REFERENCES team(lead_session_id, id),
    FOREIGN KEY (started_by, source_node) REFERENCES node(session_id, id),
    CHECK ((started_by IS NULL) = (source_node IS NULL))
) STRICT;
CREATE INDEX IF NOT EXISTS idx_member_team ON member(team_id);
CREATE INDEX IF NOT EXISTS idx_member_wait ON member(json_extract(wait_for, '$.request_id'));
CREATE TRIGGER IF NOT EXISTS member_identity BEFORE UPDATE OF session_id, team_id, started_by, source_node
ON member BEGIN SELECT RAISE(ABORT, 'member identity is immutable'); END;
CREATE TRIGGER IF NOT EXISTS member_kept BEFORE DELETE ON member
BEGIN SELECT RAISE(ABORT, 'member rows are never deleted'); END;
CREATE TRIGGER IF NOT EXISTS team_identity BEFORE UPDATE OF id, lead_session_id ON team
BEGIN SELECT RAISE(ABORT, 'team lead is immutable'); END;
-- Every run of a member reads its preset from here, so the preset is fixed when the team starts.
CREATE TRIGGER IF NOT EXISTS team_preset BEFORE UPDATE OF preset ON team
BEGIN SELECT RAISE(ABORT, 'team preset is immutable'); END;

CREATE TABLE IF NOT EXISTS team_member_profile (
    session_id      INTEGER PRIMARY KEY REFERENCES member(session_id),
    role            TEXT,
    applied_sha256  TEXT,
    applied_paths   TEXT
) STRICT;

CREATE TABLE IF NOT EXISTS team_creation (
    team_id         INTEGER PRIMARY KEY REFERENCES team(id),
    args_json       TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS team_retirement (
    session_id      INTEGER PRIMARY KEY REFERENCES member(session_id),
    at_ms           INTEGER NOT NULL,
    applied         INTEGER NOT NULL CHECK (applied IN (0, 1)),
    diff_stats_json TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS team_start_receipt (
    call_node       INTEGER PRIMARY KEY REFERENCES node(id),
    args_json       TEXT NOT NULL,
    receipt_json    TEXT NOT NULL
) STRICT;

-- A committed post. `UNIQUE (sender_scope, op)` makes a retry return the first post.
CREATE TABLE IF NOT EXISTS message (
    id              INTEGER PRIMARY KEY,
    sender_scope    TEXT NOT NULL,
    op              TEXT NOT NULL,
    body            TEXT NOT NULL,
    target          TEXT NOT NULL,
    reply_to        INTEGER REFERENCES message(id),
    needs_reply     INTEGER NOT NULL DEFAULT 0 CHECK (needs_reply IN (0, 1)),
    source_node     INTEGER REFERENCES node(id),
    created_ms      INTEGER NOT NULL,
    UNIQUE (sender_scope, op)
) STRICT;
CREATE INDEX IF NOT EXISTS idx_message_reply ON message(reply_to) WHERE reply_to IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_message_source_node ON message(source_node) WHERE source_node IS NOT NULL;
CREATE TRIGGER IF NOT EXISTS message_sent BEFORE UPDATE ON message
BEGIN SELECT RAISE(ABORT, 'a committed post is immutable'); END;
CREATE TRIGGER IF NOT EXISTS message_kept BEFORE DELETE ON message
BEGIN SELECT RAISE(ABORT, 'a committed post is never deleted'); END;

-- The blobs a person attached to a post, as `node_blob` binds them to a node. A row keeps its
-- blob alive and serves its MIME type before any recipient adopts the post, and like the post it
-- never changes.
CREATE TABLE IF NOT EXISTS message_blob (
    message_id      INTEGER NOT NULL REFERENCES message(id),
    slot            TEXT NOT NULL,
    recipe_hash     BLOB NOT NULL,
    content_hash    BLOB NOT NULL,
    mime            TEXT NOT NULL,
    byte_len        INTEGER NOT NULL,
    PRIMARY KEY (message_id, slot)
) STRICT, WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_message_blob_content ON message_blob(content_hash);
CREATE TRIGGER IF NOT EXISTS message_blob_sent BEFORE UPDATE ON message_blob
BEGIN SELECT RAISE(ABORT, 'a committed attachment is immutable'); END;
CREATE TRIGGER IF NOT EXISTS message_blob_kept BEFORE DELETE ON message_blob
BEGIN SELECT RAISE(ABORT, 'a committed attachment is never deleted'); END;

CREATE TABLE IF NOT EXISTS team_question (
    message_id      INTEGER PRIMARY KEY REFERENCES message(id),
    details_json    TEXT NOT NULL
) STRICT;

-- One row per post and member recipient. A post to a person has no delivery. The adopted node
-- belongs to the recipient session.
CREATE TABLE IF NOT EXISTS delivery (
    message_id      INTEGER NOT NULL REFERENCES message(id),
    recipient       INTEGER NOT NULL REFERENCES member(session_id),
    status          TEXT NOT NULL CHECK (status IN ('delivered', 'refused', 'picked_up', 'answered')),
    adopted_node    INTEGER,
    reason          TEXT,
    PRIMARY KEY (message_id, recipient),
    FOREIGN KEY (recipient, adopted_node) REFERENCES node(session_id, id),
    CHECK ((status IN ('picked_up', 'answered')) = (adopted_node IS NOT NULL)),
    CHECK ((status = 'refused') = (reason IS NOT NULL))
) STRICT, WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_delivery_open ON delivery(recipient, message_id) WHERE status = 'delivered';
CREATE INDEX IF NOT EXISTS idx_delivery_recipient ON delivery(recipient, status);

-- The latest review of a branch. It never touches the branch's nodes. `owner` is the process
-- that runs it, so a start marks the running reviews of a dead process as failed.
CREATE TABLE IF NOT EXISTS branch_review (
    review_id        TEXT PRIMARY KEY,
    session_id       INTEGER NOT NULL REFERENCES session(id) ON DELETE CASCADE,
    branch_id        TEXT NOT NULL,
    owner            TEXT NOT NULL,
    status           TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed', 'cancelled')),
    model            TEXT NOT NULL,
    base             TEXT,
    error            TEXT,
    started_ms       INTEGER NOT NULL,
    ended_ms         INTEGER,
    -- The SHA-256 of each changed file's diff when the review started, by path.
    file_hashes_json TEXT NOT NULL DEFAULT '{}',
    -- Set when the prompt left out lines of some file's diff.
    diff_truncated   INTEGER NOT NULL DEFAULT 0 CHECK (diff_truncated IN (0, 1)),
    UNIQUE (session_id, branch_id)
) STRICT;
CREATE INDEX IF NOT EXISTS idx_branch_review_running ON branch_review(owner) WHERE status = 'running';

-- One finding of a review, in report order. A person's status survives reloads.
CREATE TABLE IF NOT EXISTS branch_review_finding (
    id              TEXT PRIMARY KEY,
    review_id       TEXT NOT NULL REFERENCES branch_review(review_id) ON DELETE CASCADE,
    seq             INTEGER NOT NULL,
    severity        TEXT NOT NULL CHECK (severity IN ('issue', 'suggestion')),
    path            TEXT,
    line            INTEGER,
    end_line        INTEGER,
    body            TEXT NOT NULL,
    file_diff_hash  TEXT,
    status          TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'steered', 'dismissed')),
    UNIQUE (review_id, seq)
) STRICT;

-- One image task that a page of a global plugin submitted without a session. `seq` is the queue
-- order and `task_id` the public handle. `owner` is the process that runs it.
CREATE TABLE IF NOT EXISTS plugin_task (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL UNIQUE,
    plugin_id TEXT NOT NULL, op_id TEXT NOT NULL, fingerprint TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed', 'cancelled')),
    owner TEXT NOT NULL, endpoint TEXT NOT NULL, created_ms INTEGER NOT NULL,
    finished_ms INTEGER CHECK ((finished_ms IS NULL) = (status IN ('queued', 'running'))),
    tool_name TEXT NOT NULL, summary_json TEXT NOT NULL DEFAULT '{}', args_json TEXT NOT NULL,
    UNIQUE (plugin_id, op_id)
) STRICT;
CREATE UNIQUE INDEX IF NOT EXISTS idx_plugin_task_running ON plugin_task(plugin_id) WHERE status = 'running';
CREATE INDEX IF NOT EXISTS idx_plugin_task_open ON plugin_task(plugin_id, seq) WHERE finished_ms IS NULL;
CREATE INDEX IF NOT EXISTS idx_plugin_task_finished ON plugin_task(plugin_id, finished_ms DESC, task_id DESC)
    WHERE finished_ms IS NOT NULL;
-- One image of a task. `preview_json` is what a view shows before the image lands. An empty `job_id`
-- marks a request that was sent and has no answer yet.
CREATE TABLE IF NOT EXISTS plugin_task_slot (
    task INTEGER NOT NULL REFERENCES plugin_task(seq) ON DELETE CASCADE, slot_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed', 'cancelled')),
    cancel INTEGER NOT NULL DEFAULT 0 CHECK (cancel IN (0, 1)), job_id TEXT, error TEXT,
    preview_json TEXT NOT NULL, item_json TEXT NOT NULL, input_mime TEXT, PRIMARY KEY (task, slot_id)
) STRICT;
CREATE INDEX IF NOT EXISTS idx_plugin_task_slot_sent ON plugin_task_slot(task) WHERE job_id = '';
-- The image of a finished slot, written once. Lists read `summary_json` and never the full `meta_json`.
CREATE TABLE IF NOT EXISTS plugin_task_blob (
    task INTEGER NOT NULL, slot_id TEXT NOT NULL, ordinal INTEGER NOT NULL,
    recipe_hash BLOB NOT NULL, content_hash BLOB NOT NULL, mime TEXT NOT NULL, byte_len INTEGER NOT NULL,
    summary_json TEXT NOT NULL, meta_json TEXT NOT NULL, PRIMARY KEY (task, slot_id),
    FOREIGN KEY (task, slot_id) REFERENCES plugin_task_slot(task, slot_id) ON DELETE CASCADE
) STRICT;
CREATE INDEX IF NOT EXISTS idx_plugin_task_blob_content ON plugin_task_blob(content_hash);
CREATE INDEX IF NOT EXISTS idx_plugin_task_blob_ordinal ON plugin_task_blob(ordinal);
CREATE TRIGGER IF NOT EXISTS plugin_task_blob_kept BEFORE UPDATE ON plugin_task_blob
BEGIN SELECT RAISE(ABORT, 'a finished image is immutable'); END;
"#;

pub(super) fn database_path(path: &Path) -> Result<PathBuf, KernelError> {
    let name = path.file_name().ok_or_else(|| KernelError::Invalid("missing database file name".into()))?;
    let parent = path.parent().filter(|dir| !dir.as_os_str().is_empty()).unwrap_or(Path::new("."));
    // Resolve directory aliases such as /var on macOS while preserving the leaf for NOFOLLOW.
    Ok(parent.canonicalize()?.join(name))
}

/// How long an open waits for another connection, both inside SQLite and for the directory lock.
const BUSY_TIMEOUT: Duration = Duration::from_secs(5);

/// Opens one connection to the shared database with the multi-process settings every connection
/// must carry: WAL, a 5 s busy timeout and foreign keys.
pub fn open(path: &Path) -> Result<Connection, KernelError> {
    let path = database_path(path)?;
    // This handle closes before SQLite opens the file. Closing it later would drop the POSIX locks
    // of the new connection.
    std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(&path)?
        .set_permissions(std::fs::Permissions::from_mode(0o600))?;
    let conn = Connection::open_with_flags(
        &path,
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX
            | OpenFlags::SQLITE_OPEN_NOFOLLOW,
    )?;
    conn.busy_timeout(BUSY_TIMEOUT)?;
    let mode = enable_wal(&conn, &path)?;
    if !mode.eq_ignore_ascii_case("wal") {
        return Err(KernelError::Invalid(format!(
            "database refused WAL mode ({mode})"
        )));
    }
    conn.pragma_update(None, "foreign_keys", true)?;
    conn.pragma_update(None, "synchronous", "NORMAL")?;
    Ok(conn)
}

/// Switches the database at the canonical `path` to WAL and returns the resulting journal mode.
///
/// The first switch upgrades a read lock to a write lock. When two connections do that at once,
/// SQLite fails one with `SQLITE_BUSY` without calling the busy handler, since waiting would
/// deadlock. An OS lock on the parent directory lets one opener switch at a time. The next one
/// finds WAL already on, which needs no write lock. A holder that never lets go, such as a suspended
/// process, fails the open with `SQLITE_BUSY` after `BUSY_TIMEOUT`.
fn enable_wal(conn: &Connection, path: &Path) -> Result<String, KernelError> {
    let parent = path.parent().expect("canonical database path has a parent");
    let dir = File::open(parent)?;
    let deadline = Instant::now() + BUSY_TIMEOUT;
    loop {
        match dir.try_lock() {
            Ok(()) => break,
            Err(TryLockError::WouldBlock) if Instant::now() < deadline => {
                thread::sleep(Duration::from_millis(5));
            }
            Err(TryLockError::WouldBlock) => {
                return Err(KernelError::Db(rusqlite::Error::SqliteFailure(
                    rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_BUSY),
                    Some(format!(
                        "database is locked: another opener holds the lock on {}",
                        parent.display()
                    )),
                )));
            }
            Err(TryLockError::Error(err)) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(TryLockError::Error(err)) => return Err(err.into()),
        }
    }
    let mode = conn.query_row("PRAGMA journal_mode = WAL", [], |row| row.get(0));
    // A child that another thread forks keeps a copy of the handle until it execs, so closing the
    // handle alone could leave the lock held.
    let _ = dir.unlock();
    Ok(mode?)
}

pub(super) struct ReadPool {
    ready: Arc<Semaphore>,
    connections: Mutex<Vec<Option<Connection>>>,
    path: PathBuf,
}

impl ReadPool {
    pub(super) fn open(path: &Path) -> Result<Self, KernelError> {
        let path = database_path(path)?;
        let size = thread::available_parallelism().map_or(4, |n| n.get().clamp(4, 8));
        let connections = (0..size)
            .map(|_| open_reader(&path).map(Some))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            ready: Arc::new(Semaphore::new(size)),
            connections: Mutex::new(connections),
            path,
        })
    }

    async fn permit(&self) -> OwnedSemaphorePermit {
        self.ready.clone().acquire_owned().await.expect("read pool stays open")
    }

    fn borrow(&self, permit: OwnedSemaphorePermit) -> Result<ReadGuard<'_>, KernelError> {
        let conn = mutex_lock(&self.connections).pop().expect("one reader per permit");
        let mut guard = ReadGuard { pool: self, conn, _permit: permit };
        if guard.conn.is_none() {
            guard.conn = Some(open_reader(&self.path)?);
        }
        Ok(guard)
    }

    pub(super) fn read<T>(
        &self,
        body: impl FnOnce(&mut Connection) -> Result<T, KernelError>,
    ) -> Result<T, KernelError> {
        blocking(|| self.read_parked(body))
    }

    pub(super) async fn read_async<T: Send + 'static>(
        self: &Arc<Self>,
        body: impl FnOnce(&mut Connection) -> Result<T, KernelError> + Send + 'static,
    ) -> Result<T, KernelError> {
        let pool = self.clone();
        tokio::task::spawn_blocking(move || pool.read_parked(body))
            .await
            .map_err(std::io::Error::other)?
    }

    // Every permit waiter is a parked thread. The semaphore grants a released permit to the
    // first waiter before that waiter runs. A granted async task would keep the permit until
    // its runtime polls it, and a current thread runtime cannot poll it while its only thread
    // waits here. Unconstrained keeps the Tokio budget from deferring the wake to this same
    // thread.
    fn read_parked<T>(
        &self,
        body: impl FnOnce(&mut Connection) -> Result<T, KernelError>,
    ) -> Result<T, KernelError> {
        let permit = self.ready.clone().try_acquire_owned().unwrap_or_else(|_| {
            wait_for(tokio::task::unconstrained(self.permit()))
        });
        let mut guard = self.borrow(permit)?;
        body(&mut guard)
    }
}

pub(super) fn open_reader(path: &Path) -> Result<Connection, KernelError> {
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX
            | OpenFlags::SQLITE_OPEN_NOFOLLOW,
    )?;
    conn.busy_timeout(BUSY_TIMEOUT)?;
    conn.pragma_update(None, "query_only", true)?;
    Ok(conn)
}

struct ReadGuard<'a> {
    pool: &'a ReadPool,
    conn: Option<Connection>,
    _permit: OwnedSemaphorePermit,
}

impl Deref for ReadGuard<'_> {
    type Target = Connection;

    fn deref(&self) -> &Connection {
        self.conn.as_ref().expect("borrowed connection")
    }
}

impl DerefMut for ReadGuard<'_> {
    fn deref_mut(&mut self) -> &mut Connection {
        self.conn.as_mut().expect("borrowed connection")
    }
}

impl Drop for ReadGuard<'_> {
    fn drop(&mut self) {
        let conn = self.conn.take().filter(|conn| {
            conn.is_autocommit() || conn.execute_batch("ROLLBACK").is_ok()
        });
        mutex_lock(&self.pool.connections).push(conn);
    }
}

fn blocking<T>(body: impl FnOnce() -> T) -> T {
    if tokio::runtime::Handle::try_current()
        .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread)
    {
        tokio::task::block_in_place(body)
    } else {
        body()
    }
}

// The synchronous API can run outside Tokio or on a current thread runtime.
fn wait_for<T>(future: impl Future<Output = T>) -> T {
    struct Unpark(thread::Thread);

    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }

    let waker = Waker::from(Arc::new(Unpark(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(value) => return value,
            Poll::Pending => thread::park(),
        }
    }
}

type WriterJob<'a> = Box<dyn FnOnce(&mut Connection) + Send + 'a>;

enum WriterCmd {
    Call(WriterJob<'static>),
    Checkpoint(oneshot::Sender<rusqlite::Result<()>>),
}

pub(super) struct Writer {
    queue: Option<mpsc::Sender<WriterCmd>>,
    thread: Option<thread::JoinHandle<()>>,
}

impl Writer {
    pub(super) fn start(mut conn: Connection) -> Result<Self, KernelError> {
        let (queue, jobs) = mpsc::channel::<WriterCmd>();
        let thread = thread::Builder::new()
            .name("vf-sqlite-writer".into())
            .spawn(move || {
                for command in jobs {
                    match command {
                        WriterCmd::Call(job) => {
                            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(&mut conn)));
                        }
                        WriterCmd::Checkpoint(reply) => {
                            let _ = reply.send(conn.execute_batch("PRAGMA wal_checkpoint(PASSIVE)"));
                        }
                    }
                }
            })?;
        Ok(Self { queue: Some(queue), thread: Some(thread) })
    }

    #[cfg(test)]
    pub(super) fn is_writer_thread(&self) -> bool {
        self.thread.as_ref().is_some_and(|worker| worker.thread().id() == thread::current().id())
    }

    fn send(&self, command: WriterCmd) -> Result<(), KernelError> {
        self.queue.as_ref().expect("writer stays open").send(command)
            .map_err(|_| std::io::Error::other("SQLite writer closed").into())
    }

    pub(super) fn call<T: Send>(
        &self,
        body: impl FnOnce(&mut Connection) -> Result<T, KernelError> + Send,
    ) -> Result<T, KernelError> {
        blocking(|| {
            let (send, reply) = mpsc::channel();
            let job: WriterJob<'_> = Box::new(move |conn| {
                let value = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(conn)));
                let _ = send.send(value);
            });
            // SAFETY: The reply is sent after the closure has run and its captures are dropped.
            // A disconnected reply means the queued job and its captures were dropped. Once
            // the job is enqueued this stack waits for either outcome without an unwind point.
            let job = unsafe { std::mem::transmute::<WriterJob<'_>, WriterJob<'static>>(job) };
            self.send(WriterCmd::Call(job))?;
            match reply.recv().map_err(std::io::Error::other)? {
                Ok(result) => result,
                Err(panic) => std::panic::resume_unwind(panic),
            }
        })
    }

    pub(super) async fn call_async<T: Send + 'static>(
        &self,
        body: impl FnOnce(&mut Connection) -> Result<T, KernelError> + Send + 'static,
    ) -> Result<T, KernelError> {
        let (send, reply) = oneshot::channel();
        self.send(WriterCmd::Call(Box::new(move |conn| {
            let _ = send.send(body(conn));
        })))?;
        reply.await.map_err(std::io::Error::other)?
    }

    pub(super) async fn checkpoint(&self) -> Result<(), KernelError> {
        let (send, reply) = oneshot::channel();
        self.send(WriterCmd::Checkpoint(send))?;
        reply.await.map_err(std::io::Error::other)??;
        Ok(())
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        self.queue.take();
        if let Some(thread) = self.thread.take()
            && thread.thread().id() != thread::current().id()
        {
            let _ = thread.join();
        }
    }
}

/// Runs `body` in one `BEGIN IMMEDIATE` transaction. Every write goes through here so the write
/// lock is taken up front and a reader never upgrades into `SQLITE_BUSY`. Keep model streams,
/// tool runs and chunk compression outside `body`.
///
/// The transaction records `WRITE_LOCK_PROTOCOL` in `writer_protocol` and removes it before it
/// commits. Only a transaction that records it can change a member session.
pub fn write_tx<T>(
    conn: &mut Connection,
    body: impl FnOnce(&Transaction<'_>) -> Result<T, KernelError>,
) -> Result<T, KernelError> {
    immediate_tx(conn, |tx| {
        tx.prepare_cached("INSERT INTO writer_protocol (protocol) VALUES (?1)")?
            .execute([WRITE_LOCK_PROTOCOL])?;
        let out = body(tx)?;
        tx.prepare_cached("DELETE FROM writer_protocol")?
            .execute([])?;
        Ok(out)
    })
}

fn immediate_tx<T>(
    conn: &mut Connection,
    body: impl FnOnce(&Transaction<'_>) -> Result<T, KernelError>,
) -> Result<T, KernelError> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let out = body(&tx)?;
    tx.commit()?;
    Ok(out)
}

/// Creates every table, index and trigger, and rebuilds the triggers of an older write protocol.
/// Safe to run from several processes at once.
///
/// `lock` is the instance lock of this process. Before the transaction that installs the write
/// lock protocol triggers commits, it confirms that no live process of an older build holds a
/// lock beside it, and the transaction rolls back if one does.
pub fn ensure_schema(conn: &mut Connection, lock: &ProcLock) -> Result<(), KernelError> {
    // Legacy rename keeps every incoming reference pointed at the replacement table.
    conn.pragma_update(None, "foreign_keys", false)?;
    if let Err(err) = conn.pragma_update(None, "legacy_alter_table", true) {
        conn.pragma_update(None, "foreign_keys", true)?;
        return Err(err.into());
    }
    let result = (|| -> Result<(), KernelError> {
        immediate_tx(conn, |tx| {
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
            let node_session_unique: Option<bool> = tx
                .query_row(
                    "SELECT \"unique\" FROM pragma_index_list('node') WHERE name = 'idx_node_session_id'",
                    [],
                    |row| row.get(0),
                )
                .optional()?;
            if node_session_unique == Some(false) {
                tx.execute_batch("DROP INDEX idx_node_session_id")?;
            }
            tx.execute_batch(SCHEMA)?;
            add_column(tx, "background_job", "pgid", "INTEGER")?;
            add_column(tx, "background_job", "proc_start_id", "TEXT")?;
            add_column(tx, "plugin_task_slot", "input_mime", "TEXT")?;
            // The input image of each request that was sent and has no answer yet.
            tx.execute_batch("CREATE VIEW IF NOT EXISTS plugin_task_input AS
                SELECT task, lower(json_extract(item_json, '$.input_blob')) AS content_hash, input_mime AS mime
                FROM plugin_task_slot WHERE job_id = '' AND input_mime IS NOT NULL")?;
            if !has_column(tx, "node_blob", "audience")? {
                tx.execute_batch("ALTER TABLE node_blob ADD COLUMN audience TEXT NOT NULL DEFAULT 'both'")?;
            }
            if !has_column(tx, "blob_pin", "mime")? {
                tx.execute_batch("ALTER TABLE blob_pin ADD COLUMN mime TEXT NOT NULL DEFAULT 'application/octet-stream'")?;
            }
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
            if !has_column(tx, "session", "meta_rev")? {
                // A title from an older build came from a person, so nothing generated replaces
                // it. The protocol row lets the update reach a team member session.
                tx.execute_batch(&format!(
                    "ALTER TABLE session ADD COLUMN meta_rev INTEGER NOT NULL DEFAULT 0;
                     ALTER TABLE session ADD COLUMN title_source TEXT NOT NULL DEFAULT 'empty'
                         CHECK (title_source IN ('empty', 'generated', 'agent', 'user'));
                     INSERT INTO writer_protocol (protocol) VALUES ({WRITE_LOCK_PROTOCOL});
                     UPDATE session SET title_source = 'user' WHERE title <> '';
                     DELETE FROM writer_protocol;"
                ))?;
            }
            if !has_column(tx, "team", "wakes")? {
                tx.execute_batch(
                    "ALTER TABLE team ADD COLUMN wakes INTEGER NOT NULL DEFAULT 0 CHECK (wakes >= 0);",
                )?;
            }
            if !has_column(tx, "session", "title_attempted")? {
                // A session with a title needs no generated one.
                tx.execute_batch(&format!(
                    "ALTER TABLE session ADD COLUMN title_attempted INTEGER NOT NULL DEFAULT 0;
                     INSERT INTO writer_protocol (protocol) VALUES ({WRITE_LOCK_PROTOCOL});
                     UPDATE session SET title_attempted = 1 WHERE title_source <> 'empty';
                     DELETE FROM writer_protocol;"
                ))?;
            }
            if !has_column(tx, "session", "permission_mode")? {
                tx.execute_batch(
                    "ALTER TABLE session ADD COLUMN permission_mode TEXT
                     CHECK (permission_mode IN ('ask', 'full-access'));",
                )?;
            }
            for column in ["source_workspace", "pre_plan_mode"] {
                if !has_column(tx, "session", column)? {
                    tx.execute_batch(&format!("ALTER TABLE session ADD COLUMN {column} TEXT"))?;
                }
            }
            // A column check cannot change in place, so an older session table moves to a new
            // one that takes every mode. Its member triggers go with it and come back below.
            // Older builds launched in ask mode, so a session that kept the launch mode keeps
            // ask. A team member keeps none, as its team preset decides its calls.
            let session_sql: Option<String> = tx
                .query_row(
                    "SELECT sql FROM sqlite_schema WHERE type = 'table' AND name = 'session'",
                    [],
                    |row| row.get(0),
                )
                .optional()?;
            if session_sql.is_some_and(|sql| !sql.contains("'sandbox-auto'")) {
                tx.execute_batch("ALTER TABLE session RENAME TO old_session")?;
                tx.execute_batch(SCHEMA)?;
                tx.execute_batch(
                    "INSERT INTO session (id, uid, workspace_root, source_workspace, title,
                         active_branch, created_ms, archived, meta_rev, title_source,
                         title_attempted, permission_mode, pre_plan_mode)
                     SELECT id, uid, workspace_root, source_workspace, title, active_branch,
                         created_ms, archived, meta_rev, title_source, title_attempted,
                         CASE WHEN permission_mode IS NULL
                             AND id NOT IN (SELECT session_id FROM member)
                             THEN 'ask' ELSE permission_mode END,
                         pre_plan_mode
                     FROM old_session;
                     DROP TABLE old_session;",
                )?;
            }
            if !has_column(tx, "run", "started_ms")? {
                tx.execute_batch("ALTER TABLE run ADD COLUMN started_ms INTEGER")?;
            }
            add_column(tx, "run", "error_text", "TEXT")?;
            add_column(tx, "run", "reason", "TEXT")?;
            for (col, ty) in [
                ("ttft_ms", "INTEGER"),
                ("prefill_tokens", "INTEGER"),
                ("prefill_ms", "INTEGER"),
                ("decode_ms", "INTEGER"),
                ("duration_ms", "INTEGER"),
                ("effort", "TEXT"),
            ] {
                if !has_column(tx, "generation", col)? {
                    tx.execute_batch(&format!("ALTER TABLE generation ADD COLUMN {col} {ty}"))?;
                }
            }
            for (name, sql) in protocol_triggers() {
                let stored: Option<String> = tx
                    .query_row(
                        "SELECT sql FROM sqlite_schema WHERE type = 'trigger' AND name = ?1",
                        [&name],
                        |row| row.get(0),
                    )
                    .optional()?;
                if stored.as_deref() != Some(sql.as_str()) {
                    if stored.is_some() {
                        tx.execute_batch(&format!("DROP TRIGGER {name}"))?;
                    }
                    tx.execute_batch(&sql)?;
                }
            }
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

fn add_column(conn: &Connection, table: &str, column: &str, ty: &str) -> rusqlite::Result<()> {
    if !has_column(conn, table, column)? {
        conn.execute_batch(&format!("ALTER TABLE {table} ADD COLUMN {column} {ty}"))?;
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn select_one(conn: &mut Connection) -> Result<i64, KernelError> {
        Ok(conn.query_row("SELECT 1", [], |row| row.get(0))?)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_sync_read_on_the_runtime_thread_finishes_while_an_async_read_waits() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state.db");
        drop(open(&path).unwrap());
        let pool = Arc::new(ReadPool::open(&path).unwrap());
        let mut held: Vec<_> = std::iter::from_fn(|| pool.ready.clone().try_acquire_owned().ok()).collect();
        let queued = tokio::spawn({
            let pool = pool.clone();
            async move { pool.read_async(select_one).await }
        });
        tokio::task::yield_now().await;
        held.pop();
        assert_eq!(pool.read(select_one).unwrap(), 1);
        drop(held);
        assert_eq!(queued.await.unwrap().unwrap(), 1);
    }
}
