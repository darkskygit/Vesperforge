//! Cross-session search over session titles and conversation text.
//!
//! The index keeps terms and positions only. Text stays in SQLite, so a hit reads its text back
//! and the index highlights that text. `search.idx` is a checkpoint of the index and
//! `search.watermark.json` the last node and change log rows it holds. Both are a cache: a file
//! that is missing, damaged, from another build or ahead of the database makes a full rebuild.
//!
//! The SQLite connection of the store and its index lock are never held together. A sync reads
//! rows, lets the connection go, then writes the index. A search ranks under the index lock,
//! checks its candidates in SQLite without it, then highlights under the index lock again.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::{Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError};
use std::time::{Duration, Instant};

use memory_indexer::{
    Document, FieldId, FieldOptions, MemoryIndex, Mutation, PositionEncoding, Query, Schema,
    SearchMode, SearchOptions, Sort, SortOrder, TextOptions, Value as IndexValue,
};
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use vf_harness_proto::search::{
    SearchHitKind, SearchHitView, SearchIndexStatus, SearchQuery, SearchResponse,
};
use vf_harness_proto::tree::NodeKind;

use super::{KernelError, lock};

const TEXT_OPTIONS: TextOptions = TextOptions::multilingual()
    .with_pinyin()
    .with_prefix()
    .with_fuzzy()
    .with_positions();

/// Node kinds whose text a person reads as the conversation. Reasoning, tool calls, tool results
/// and control nodes never enter the index.
pub(crate) const INDEXED_KINDS: [NodeKind; 4] = [
    NodeKind::User,
    NodeKind::Assistant,
    NodeKind::Summary,
    NodeKind::Compaction,
];
/// Indexed prefix of one text, cut at a character boundary.
pub(crate) const MAX_INDEXED_BYTES: usize = 64 * 1024;
const OPTIMIZE_DEAD_TERMS: usize = 4_096;
const FLUSH_CHANGES: u64 = 64;
const FLUSH_AFTER: Duration = Duration::from_secs(30);
/// Rows one sync step reads before it writes them to the index.
const SYNC_PAGE: usize = 2_048;
const SNIPPET_CHARS: usize = 160;
/// Characters a snippet keeps before its first match.
const SNIPPET_LEAD: usize = 40;
const PREVIEW_CHARS: usize = 280;
const PREVIEW_LEAD: usize = 100;
const DEFAULT_LIMIT: usize = 20;
const MAX_LIMIT: usize = 50;
/// Ranked candidates per returned hit, for the ones SQLite filters out.
const CANDIDATES_PER_HIT: usize = 3;
const MAX_CANDIDATES: usize = 150;
/// Weight of a title hit against a message hit with the same score.
const TITLE_BOOST: f32 = 1.6;

const INDEX_FILE: &str = "search.idx";
const WATERMARK_FILE: &str = "search.watermark.json";
const DB_FILE: &str = "harness.sqlite";

#[derive(Clone, Copy)]
struct Fields {
    doc_kind: FieldId,
    session_uid: FieldId,
    updated_ms: FieldId,
    text: FieldId,
}

fn schema() -> Result<(Schema, Fields), memory_indexer::Error> {
    let mut builder = Schema::builder().position_encoding(PositionEncoding::Bytes);
    let fields = Fields {
        doc_kind: builder.keyword("doc_kind", FieldOptions::new().indexed().stored()),
        session_uid: builder.keyword("session_uid", FieldOptions::new().indexed().stored()),
        updated_ms: builder.i64("updated_ms", FieldOptions::new().sortable().stored()),
        text: builder.text("text", TEXT_OPTIONS, FieldOptions::new().indexed()),
    };
    Ok((builder.build()?, fields))
}

/// The newest rows the index holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Watermark {
    max_node_id: i64,
    max_change_seq: i64,
    /// New sessions carry a title without a change log row.
    #[serde(default)]
    max_session_id: i64,
}

struct SyncState {
    mark: Watermark,
    unflushed: u64,
    flushed_at: Instant,
    /// Set after a rebuild, so the next sync writes the new checkpoint at once.
    force_flush: bool,
}

pub(crate) struct SearchStore {
    index: RwLock<MemoryIndex>,
    schema: Schema,
    fields: Fields,
    dir: PathBuf,
    sync: Mutex<SyncState>,
    reader: Mutex<Option<Connection>>,
    /// Set while the index is rebuilt from SQLite. A search then answers from the rows indexed
    /// so far instead of waiting.
    rebuilding: AtomicBool,
}

fn index_error(err: memory_indexer::Error) -> KernelError {
    match err {
        memory_indexer::Error::InvalidQuery(_) | memory_indexer::Error::QueryTooLarge { .. } => {
            KernelError::Invalid(format!("search query: {err}"))
        }
        other => KernelError::Io(std::io::Error::other(other)),
    }
}

/// The prefix of `text` the index holds.
pub(crate) fn indexed_text(text: &str) -> &str {
    if text.len() <= MAX_INDEXED_BYTES {
        return text;
    }
    let mut end = MAX_INDEXED_BYTES;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text.get(..end).unwrap_or_default()
}

fn session_doc(uid: &str) -> String {
    format!("s:{uid}")
}

fn node_doc(id: i64) -> String {
    format!("n:{id}")
}

fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    let mut file = fs::File::create(&tmp)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    fs::rename(&tmp, path)
}

/// Loads the checkpoint and its watermark, or `None` when the pair cannot be trusted.
fn load(dir: &Path, schema: &Schema) -> Option<(MemoryIndex, Watermark)> {
    let index_path = dir.join(INDEX_FILE);
    let mark_path = dir.join(WATERMARK_FILE);
    if !index_path.exists() && !mark_path.exists() {
        return None;
    }
    let loaded = fs::read(&mark_path)
        .map_err(|err| err.to_string())
        .and_then(|bytes| {
            serde_json::from_slice::<Watermark>(&bytes).map_err(|err| err.to_string())
        })
        .and_then(|mark| {
            let bytes = fs::read(&index_path).map_err(|err| err.to_string())?;
            let index = MemoryIndex::from_checkpoint(schema.clone(), &bytes)
                .map_err(|err| err.to_string())?;
            Ok((index, mark))
        });
    match loaded {
        Ok(pair) => Some(pair),
        Err(reason) => {
            eprintln!("search index in {} is rebuilt: {reason}", dir.display());
            None
        }
    }
}

struct NodeRow {
    id: i64,
    uid: String,
    body: String,
    created_ms: i64,
}

struct TitleRow {
    uid: String,
    title: String,
    updated_ms: i64,
}

/// Rows one sync step read, and the watermark after them.
struct Delta {
    reset: bool,
    nodes: Vec<NodeRow>,
    titles: Vec<TitleRow>,
    mark: Watermark,
    more: bool,
}

const KINDS_SQL: &str = "('user', 'assistant', 'summary', 'compaction')";
const SESSION_UPDATED_SQL: &str =
    "COALESCE((SELECT MAX(updated_ms) FROM branch WHERE session_id = s.id), s.created_ms)";

fn read_delta(conn: &mut Connection, mark: Watermark) -> Result<Delta, KernelError> {
    let tx = conn.transaction()?;
    let max_node: i64 = tx.query_row("SELECT COALESCE(MAX(id), 0) FROM node", [], |r| r.get(0))?;
    let max_seq: i64 = tx.query_row("SELECT COALESCE(MAX(seq), 0) FROM change_log", [], |r| {
        r.get(0)
    })?;
    let max_session: i64 =
        tx.query_row("SELECT COALESCE(MAX(id), 0) FROM session", [], |r| r.get(0))?;
    // A watermark ahead of the database belongs to another database.
    let reset = mark.max_node_id > max_node
        || mark.max_change_seq > max_seq
        || mark.max_session_id > max_session;
    let from = if reset { Watermark::default() } else { mark };
    let nodes = {
        let mut stmt = tx.prepare_cached(&format!(
            "SELECT n.id, s.uid, n.body, n.created_ms FROM node n JOIN session s ON s.id = n.session_id
             WHERE n.id > ?1 AND n.id <= ?2 AND n.kind IN {KINDS_SQL} ORDER BY n.id LIMIT ?3"
        ))?;
        let rows = stmt.query_map(
            params![from.max_node_id, max_node, SYNC_PAGE as i64],
            |row| {
                Ok(NodeRow {
                    id: row.get(0)?,
                    uid: row.get(1)?,
                    body: row.get(2)?,
                    created_ms: row.get(3)?,
                })
            },
        )?;
        rows.collect::<rusqlite::Result<Vec<_>>>()?
    };
    let more = nodes.len() == SYNC_PAGE;
    let node_mark = match nodes.last() {
        Some(last) if more => last.id,
        _ => max_node,
    };
    let titles = if more {
        Vec::new()
    } else {
        let mut stmt = tx.prepare_cached(&format!(
            "SELECT s.uid, s.title, {SESSION_UPDATED_SQL} FROM session s
             WHERE s.id > ?1 AND s.id <= ?2
                OR s.id IN (SELECT session_id FROM change_log WHERE seq > ?3 AND seq <= ?4
                    AND json_extract(payload_json, '$.ev.scope') = 'session_meta')"
        ))?;
        let rows = stmt.query_map(
            params![
                from.max_session_id,
                max_session,
                from.max_change_seq,
                max_seq
            ],
            |row| {
                Ok(TitleRow {
                    uid: row.get(0)?,
                    title: row.get(1)?,
                    updated_ms: row.get(2)?,
                })
            },
        )?;
        rows.collect::<rusqlite::Result<Vec<_>>>()?
    };
    let next = if more {
        Watermark {
            max_node_id: node_mark,
            ..from
        }
    } else {
        Watermark {
            max_node_id: node_mark,
            max_change_seq: max_seq,
            max_session_id: max_session,
        }
    };
    tx.commit()?;
    Ok(Delta {
        reset,
        nodes,
        titles,
        mark: next,
        more,
    })
}

/// A ranked candidate from the index.
struct Candidate {
    doc: String,
    score: f32,
    kind: SearchHitKind,
    session_uid: String,
}

/// Session columns a hit shows.
#[derive(Clone)]
struct SessionInfo {
    id: i64,
    title: String,
    workspace: String,
    archived: bool,
    active_branch: String,
    updated_ms: i64,
    /// `(branch id, name, head)` with the active branch first, then the most recently moved.
    branches: Vec<(String, String, Option<i64>)>,
}

/// A candidate SQLite confirmed, with the text the index highlights.
struct Resolved {
    doc: String,
    score: f32,
    kind: SearchHitKind,
    session_uid: String,
    session: SessionInfo,
    branch_id: String,
    branch_name: String,
    node_id: Option<i64>,
    node_kind: Option<NodeKind>,
    updated_ms: i64,
    text: String,
}

impl SearchStore {
    /// Loads `search.idx` from `dir`, or starts an empty index that the first sync fills.
    pub(crate) fn open(dir: &Path) -> Result<Self, KernelError> {
        let (schema, fields) = schema().map_err(index_error)?;
        let (index, mark, force_flush) = match load(dir, &schema) {
            Some((index, mark)) => (index, mark, false),
            None => (MemoryIndex::new(schema.clone()), Watermark::default(), true),
        };
        Ok(Self {
            index: RwLock::new(index),
            schema,
            fields,
            dir: dir.to_path_buf(),
            sync: Mutex::new(SyncState {
                mark,
                unflushed: 0,
                flushed_at: Instant::now(),
                force_flush,
            }),
            reader: Mutex::new(None),
            rebuilding: AtomicBool::new(force_flush),
        })
    }

    /// Whether the index starts empty and must be filled from SQLite.
    pub(crate) fn rebuilding(&self) -> bool {
        self.rebuilding.load(Ordering::Acquire)
    }

    /// Whether the database holds no session, so a rebuild has nothing to read.
    pub(crate) fn database_is_empty(&self) -> Result<bool, KernelError> {
        self.with_reader(|conn| {
            Ok(
                conn.query_row("SELECT NOT EXISTS (SELECT 1 FROM session)", [], |row| {
                    row.get(0)
                })?,
            )
        })
    }

    fn read_index(&self) -> RwLockReadGuard<'_, MemoryIndex> {
        self.index
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn write_index(&self) -> RwLockWriteGuard<'_, MemoryIndex> {
        self.index
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Runs `body` on the store's own read-only connection.
    fn with_reader<T>(
        &self,
        body: impl FnOnce(&mut Connection) -> Result<T, KernelError>,
    ) -> Result<T, KernelError> {
        let mut reader = lock(&self.reader);
        if reader.is_none() {
            let conn = Connection::open_with_flags(
                self.dir.join(DB_FILE),
                OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
            )?;
            conn.busy_timeout(Duration::from_millis(5000))?;
            *reader = Some(conn);
        }
        match reader.as_mut() {
            Some(conn) => body(conn),
            None => Err(KernelError::Invalid("search reader is closed".to_owned())),
        }
    }

    /// Brings the index up to the committed rows, then writes a checkpoint when enough changed.
    pub(crate) fn catch_up(&self) -> Result<(), KernelError> {
        let mut sync = lock(&self.sync);
        self.catch_up_locked(&mut sync)
    }

    fn catch_up_locked(&self, sync: &mut SyncState) -> Result<(), KernelError> {
        loop {
            let mark = sync.mark;
            let delta = self.with_reader(|conn| read_delta(conn, mark))?;
            let changes = self.apply(&delta)?;
            sync.mark = delta.mark;
            sync.unflushed += changes;
            if delta.reset {
                sync.force_flush = true;
            }
            if !delta.more {
                break;
            }
        }
        self.rebuilding.store(false, Ordering::Release);
        if sync.force_flush
            || sync.unflushed >= FLUSH_CHANGES
            || (sync.unflushed > 0 && sync.flushed_at.elapsed() >= FLUSH_AFTER)
        {
            self.flush(sync)?;
        }
        Ok(())
    }

    /// Syncs before a search. A rebuild that another thread runs is not waited for.
    fn catch_up_for_search(&self) -> SearchIndexStatus {
        let mut sync = match self.sync.try_lock() {
            Ok(sync) => sync,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) if self.rebuilding() => {
                return SearchIndexStatus::Indexing;
            }
            Err(TryLockError::WouldBlock) => lock(&self.sync),
        };
        match self.catch_up_locked(&mut sync) {
            Ok(()) => SearchIndexStatus::Ready,
            Err(err) => {
                eprintln!("search index sync failed: {err}");
                SearchIndexStatus::Unavailable
            }
        }
    }

    /// Writes one sync step to the index. Returns the number of changed documents.
    fn apply(&self, delta: &Delta) -> Result<u64, KernelError> {
        let f = self.fields;
        let mut mutations = Vec::with_capacity(delta.nodes.len() + delta.titles.len());
        for node in &delta.nodes {
            let text = indexed_text(&node.body);
            if text.trim().is_empty() {
                continue;
            }
            let mut doc = Document::new(node_doc(node.id));
            doc.add(f.doc_kind, "node")
                .add(f.session_uid, node.uid.as_str())
                .add(f.updated_ms, node.created_ms)
                .add(f.text, text);
            mutations.push(Mutation::Upsert(doc));
        }
        for title in &delta.titles {
            let text = indexed_text(&title.title);
            if text.trim().is_empty() {
                mutations.push(Mutation::Delete(session_doc(&title.uid)));
                continue;
            }
            let mut doc = Document::new(session_doc(&title.uid));
            doc.add(f.doc_kind, "session")
                .add(f.session_uid, title.uid.as_str())
                .add(f.updated_ms, title.updated_ms)
                .add(f.text, text);
            mutations.push(Mutation::Upsert(doc));
        }
        let mut index = self.write_index();
        if delta.reset {
            *index = MemoryIndex::new(self.schema.clone());
        }
        let changes = mutations.len() as u64;
        if !mutations.is_empty() {
            index.apply_batch(mutations).map_err(index_error)?;
        }
        if index.dead_term_count() >= OPTIMIZE_DEAD_TERMS {
            index.optimize();
        }
        Ok(changes)
    }

    /// Writes the checkpoint, then its watermark. A crash between the two leaves an older
    /// watermark, so the next start replays rows the checkpoint already holds.
    fn flush(&self, sync: &mut SyncState) -> Result<(), KernelError> {
        let checkpoint = self.read_index().checkpoint().map_err(index_error)?;
        write_atomic(&self.dir.join(INDEX_FILE), &checkpoint.bytes)?;
        let mark = serde_json::to_vec(&sync.mark)
            .map_err(|err| KernelError::Io(std::io::Error::other(err)))?;
        write_atomic(&self.dir.join(WATERMARK_FILE), &mark)?;
        self.write_index()
            .mark_checkpoint_persisted(checkpoint.sequence)
            .map_err(index_error)?;
        sync.unflushed = 0;
        sync.force_flush = false;
        sync.flushed_at = Instant::now();
        Ok(())
    }

    /// Syncs the index and writes its checkpoint when it holds unwritten changes.
    pub(crate) fn persist(&self) -> Result<(), KernelError> {
        self.catch_up()?;
        let mut sync = lock(&self.sync);
        if sync.unflushed > 0 || self.read_index().has_unpersisted_changes() {
            self.flush(&mut sync)?;
        }
        Ok(())
    }

    fn query(&self, q: &str, session: Option<&str>) -> Query {
        let f = self.fields;
        let text = || Query::text(f.text, q, SearchMode::Hybrid);
        let titles = Query::Boost {
            query: Box::new(Query::boolean(
                vec![text(), Query::term(f.doc_kind, "session")],
                Vec::new(),
                Vec::new(),
            )),
            factor: TITLE_BOOST,
        };
        let messages = Query::boolean(
            vec![text(), Query::term(f.doc_kind, "node")],
            Vec::new(),
            Vec::new(),
        );
        Query::Boolean {
            must: session
                .map(|uid| Query::term(f.session_uid, uid))
                .into_iter()
                .collect(),
            should: vec![titles, messages],
            must_not: Vec::new(),
            minimum_should_match: Some(1),
        }
    }

    /// Ranks hits in the index, keeps those whose session and branch still show them, and cuts
    /// a highlighted snippet from each.
    pub(crate) fn search(&self, request: &SearchQuery) -> Result<SearchResponse, KernelError> {
        let q = request.q.trim();
        if q.is_empty() {
            return Ok(SearchResponse {
                status: if self.rebuilding() {
                    SearchIndexStatus::Indexing
                } else {
                    SearchIndexStatus::Ready
                },
                ..SearchResponse::default()
            });
        }
        let limit = request.limit.unwrap_or(DEFAULT_LIMIT).clamp(1, MAX_LIMIT);
        let include_archived = request.include_archived.unwrap_or(true);
        let status = self.catch_up_for_search();
        let query = self.query(q, request.session.as_deref());
        let f = self.fields;
        // Stage 1: rank under the index lock.
        let candidates = {
            let mut options = SearchOptions::new((limit * CANDIDATES_PER_HIT).min(MAX_CANDIDATES));
            options.sort = vec![
                Sort::ScoreDesc,
                Sort::Field {
                    field: f.updated_ms,
                    order: SortOrder::Desc,
                },
            ];
            options.stored_fields = vec![f.doc_kind, f.session_uid];
            let result = self
                .read_index()
                .search(&query, options)
                .map_err(index_error)?;
            result
                .hits
                .into_iter()
                .filter_map(|hit| {
                    let stored = |field: FieldId| {
                        hit.fields
                            .iter()
                            .find(|(id, _)| *id == field)
                            .and_then(|(_, values)| values.first())
                            .and_then(|value| match value {
                                IndexValue::String(text) => Some(text.clone()),
                                _ => None,
                            })
                    };
                    let kind = match stored(f.doc_kind)?.as_str() {
                        "session" => SearchHitKind::SessionTitle,
                        _ => SearchHitKind::Node,
                    };
                    Some(Candidate {
                        session_uid: stored(f.session_uid)?,
                        doc: hit.id,
                        score: hit.score,
                        kind,
                    })
                })
                .collect::<Vec<_>>()
        };
        // Stage 2: confirm in SQLite without the index lock.
        let resolved = self.with_reader(|conn| resolve(conn, candidates, include_archived))?;
        let total = resolved.len();
        // Stage 3: highlight under the index lock. The text clause alone names the matched
        // terms, so they are resolved once for every hit.
        let index = self.read_index();
        let highlighter = index
            .highlighter(&Query::text(f.text, q, SearchMode::Hybrid), &[f.text])
            .map_err(index_error)?;
        let hits = resolved
            .into_iter()
            .take(limit)
            .map(|hit| {
                let spans = highlighter
                    .highlight_values(&hit.doc, f.text, &[hit.text.as_str()])
                    .map_err(index_error)?
                    .into_iter()
                    .filter(|highlight| highlight.value_index == 0)
                    .flat_map(|highlight| highlight.spans)
                    .collect::<Vec<_>>();
                let (snippet, highlights) = excerpt(&hit.text, &spans, Excerpt::SNIPPET);
                let (preview, preview_highlights) = excerpt(&hit.text, &spans, Excerpt::PREVIEW);
                Ok(SearchHitView {
                    kind: hit.kind,
                    session_uid: hit.session_uid,
                    session_title: hit.session.title,
                    workspace: hit.session.workspace,
                    archived: hit.session.archived,
                    branch_id: hit.branch_id,
                    branch_name: hit.branch_name,
                    node_id: hit.node_id,
                    node_kind: hit.node_kind,
                    updated_ms: hit.updated_ms,
                    score: hit.score,
                    snippet,
                    highlights,
                    preview,
                    preview_highlights,
                })
            })
            .collect::<Result<Vec<_>, KernelError>>()?;
        Ok(SearchResponse {
            status,
            total,
            hits,
        })
    }
}

/// Starts the thread that syncs the index when the kernel commits rows, and at least every
/// `FLUSH_AFTER` so a quiet store still writes its checkpoint. It ends when the kernel drops
/// the sender.
pub(crate) fn spawn_sync(store: std::sync::Arc<SearchStore>, woken: Receiver<()>) {
    let spawned = std::thread::Builder::new()
        .name("vf-search-sync".to_owned())
        .spawn(move || {
            loop {
                match woken.recv_timeout(FLUSH_AFTER) {
                    Ok(()) | Err(RecvTimeoutError::Timeout) => {
                        if let Err(err) = store.catch_up() {
                            eprintln!("search index sync failed: {err}");
                        }
                    }
                    Err(RecvTimeoutError::Disconnected) => return,
                }
            }
        });
    if let Err(err) = spawned {
        eprintln!("search index sync thread did not start: {err}");
    }
}

fn session_info(conn: &Connection, uid: &str) -> Result<Option<SessionInfo>, KernelError> {
    let row = conn
        .query_row(
            &format!(
                "SELECT s.id, s.title, s.workspace_root, s.archived, s.active_branch, {SESSION_UPDATED_SQL}
                 FROM session s WHERE s.uid = ?1"
            ),
            [uid],
            |row| {
                Ok(SessionInfo {
                    id: row.get(0)?,
                    title: row.get(1)?,
                    workspace: row.get(2)?,
                    archived: row.get(3)?,
                    active_branch: row.get(4)?,
                    updated_ms: row.get(5)?,
                    branches: Vec::new(),
                })
            },
        )
        .optional()?;
    let Some(mut info) = row else {
        return Ok(None);
    };
    let mut stmt = conn.prepare_cached(
        "SELECT id, name, head_node_id FROM branch WHERE session_id = ?1
         ORDER BY (id = ?2) DESC, updated_ms DESC, id ASC",
    )?;
    let rows = stmt.query_map(params![info.id, info.active_branch], |row| {
        Ok((row.get(0)?, row.get(1)?, row.get(2)?))
    })?;
    info.branches = rows.collect::<rusqlite::Result<_>>()?;
    Ok(Some(info))
}

/// Ids of the nodes from the root to `head`.
fn path_ids(conn: &Connection, head: i64) -> Result<HashSet<i64>, KernelError> {
    let mut stmt = conn.prepare_cached(
        "WITH RECURSIVE up(id) AS (
             SELECT ?1
             UNION ALL SELECT n.parent_id FROM node n JOIN up ON n.id = up.id
             WHERE n.parent_id IS NOT NULL
         )
         SELECT id FROM up",
    )?;
    let rows = stmt.query_map([head], |row| row.get(0))?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

fn resolve(
    conn: &mut Connection,
    candidates: Vec<Candidate>,
    include_archived: bool,
) -> Result<Vec<Resolved>, KernelError> {
    let tx = conn.transaction()?;
    let mut sessions: HashMap<String, Option<SessionInfo>> = HashMap::new();
    // Each branch path is read once per search, however many hits it holds.
    let mut paths: HashMap<i64, HashSet<i64>> = HashMap::new();
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        if !seen.insert(candidate.doc.clone()) {
            continue;
        }
        let info = match sessions.get(&candidate.session_uid) {
            Some(info) => info.clone(),
            None => {
                let info = session_info(&tx, &candidate.session_uid)?;
                sessions.insert(candidate.session_uid.clone(), info.clone());
                info
            }
        };
        let Some(info) = info.filter(|info| include_archived || !info.archived) else {
            continue;
        };
        match candidate.kind {
            SearchHitKind::SessionTitle => {
                let text = indexed_text(&info.title).to_owned();
                if text.trim().is_empty() {
                    continue;
                }
                let branch_name = info
                    .branches
                    .iter()
                    .find(|(id, _, _)| *id == info.active_branch)
                    .map(|(_, name, _)| name.clone())
                    .unwrap_or_default();
                out.push(Resolved {
                    doc: candidate.doc,
                    score: candidate.score,
                    kind: candidate.kind,
                    session_uid: candidate.session_uid,
                    branch_id: info.active_branch.clone(),
                    branch_name,
                    node_id: None,
                    node_kind: None,
                    updated_ms: info.updated_ms,
                    session: info,
                    text,
                });
            }
            SearchHitKind::Node => {
                let Some(id) = candidate
                    .doc
                    .strip_prefix("n:")
                    .and_then(|id| id.parse::<i64>().ok())
                else {
                    continue;
                };
                let row: Option<(String, String, i64)> = tx
                    .query_row(
                        "SELECT kind, body, created_ms FROM node WHERE id = ?1 AND session_id = ?2",
                        params![id, info.id],
                        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                    )
                    .optional()?;
                let Some((kind, body, created_ms)) = row else {
                    continue;
                };
                let Some(kind) = NodeKind::parse(&kind).filter(|kind| INDEXED_KINDS.contains(kind))
                else {
                    continue;
                };
                // A node no branch reaches any more, after a rewind or a moved head, is left out.
                let mut owner = None;
                for (branch, name, head) in &info.branches {
                    let Some(head) = *head else {
                        continue;
                    };
                    if !paths.contains_key(&head) {
                        paths.insert(head, path_ids(&tx, head)?);
                    }
                    if paths.get(&head).is_some_and(|path| path.contains(&id)) {
                        owner = Some((branch.clone(), name.clone()));
                        break;
                    }
                }
                let Some((branch_id, branch_name)) = owner else {
                    continue;
                };
                out.push(Resolved {
                    doc: candidate.doc,
                    score: candidate.score,
                    kind: candidate.kind,
                    session_uid: candidate.session_uid,
                    session: info,
                    branch_id,
                    branch_name,
                    node_id: Some(id),
                    node_kind: Some(kind),
                    updated_ms: created_ms,
                    text: indexed_text(&body).to_owned(),
                });
            }
        }
    }
    tx.commit()?;
    Ok(out)
}

/// Shape of a window cut around the first match.
#[derive(Clone, Copy)]
struct Excerpt {
    chars: usize,
    lead: usize,
    /// Lines kept on each side of the matched line, with their line breaks. `None` folds the
    /// window into one line.
    lines_around: Option<usize>,
}

impl Excerpt {
    const SNIPPET: Self = Self {
        chars: SNIPPET_CHARS,
        lead: SNIPPET_LEAD,
        lines_around: None,
    };
    const PREVIEW: Self = Self {
        chars: PREVIEW_CHARS,
        lead: PREVIEW_LEAD,
        lines_around: Some(1),
    };
}

/// Cuts a window of at most `shape.chars` characters around the first span, and moves the
/// spans inside it to byte offsets in the window. Control characters become spaces, so byte
/// offsets stay the same.
fn excerpt(text: &str, spans: &[(u32, u32)], shape: Excerpt) -> (String, Vec<[u32; 2]>) {
    let mut spans: Vec<(usize, usize)> = spans
        .iter()
        .map(|&(start, end)| (start as usize, end as usize))
        .filter(|&(start, end)| {
            start < end
                && end <= text.len()
                && text.is_char_boundary(start)
                && text.is_char_boundary(end)
        })
        .collect();
    spans.sort_unstable();
    let anchor = spans.first().map_or(0, |&(start, _)| start);
    let (region_start, region_end) = match shape.lines_around {
        None => (0, text.len()),
        Some(around) => {
            let before = text.get(..anchor).unwrap_or_default();
            let start = before
                .rmatch_indices('\n')
                .nth(around)
                .map_or(0, |(at, _)| at + 1);
            let after = text.get(anchor..).unwrap_or_default();
            let end = after
                .match_indices('\n')
                .nth(around)
                .map_or(text.len(), |(at, _)| anchor + at);
            (start, end)
        }
    };
    let start = text
        .get(region_start..anchor)
        .unwrap_or_default()
        .char_indices()
        .rev()
        .nth(shape.lead.saturating_sub(1))
        .map_or(region_start, |(at, _)| region_start + at);
    let end = text
        .get(start..region_end)
        .unwrap_or_default()
        .char_indices()
        .nth(shape.chars)
        .map_or(region_end, |(at, _)| start + at);
    let keep_breaks = shape.lines_around.is_some();
    let window: String = text
        .get(start..end)
        .unwrap_or_default()
        .chars()
        .map(|ch| match ch {
            '\n' if keep_breaks => ch,
            _ if ch.is_ascii_control() => ' ',
            _ => ch,
        })
        .collect();
    let mut highlights: Vec<[u32; 2]> = Vec::new();
    for (span_start, span_end) in spans {
        let from = span_start.max(start);
        let to = span_end.min(end);
        if from >= to || !text.is_char_boundary(from) || !text.is_char_boundary(to) {
            continue;
        }
        let range = [(from - start) as u32, (to - start) as u32];
        match highlights.last_mut() {
            Some(last) if range[0] <= last[1] => last[1] = last[1].max(range[1]),
            _ => highlights.push(range),
        }
    }
    (window, highlights)
}

#[cfg(test)]
mod tests {
    use super::{Excerpt, MAX_INDEXED_BYTES, PREVIEW_CHARS, SNIPPET_CHARS, excerpt, indexed_text};

    #[test]
    fn indexed_text_cuts_at_a_character_boundary() {
        let text = "移".repeat(MAX_INDEXED_BYTES);
        let cut = indexed_text(&text);
        assert!(cut.len() <= MAX_INDEXED_BYTES);
        assert!(cut.len() > MAX_INDEXED_BYTES - 3);
        assert!(text.starts_with(cut));
        assert_eq!(indexed_text("short"), "short");
    }

    #[test]
    fn excerpts_keep_byte_spans_on_the_matched_text() {
        let text = format!(
            "first line\n{}\n移动 the build\tagain\nnext line\nlast line{}",
            "前".repeat(100),
            "后".repeat(400)
        );
        let at = text.find("移动").unwrap();
        let spans = [(at as u32, (at + "移动".len()) as u32)];
        let (snippet, highlights) = excerpt(&text, &spans, Excerpt::SNIPPET);
        assert!(snippet.chars().count() <= SNIPPET_CHARS);
        assert!(!snippet.contains('\n') && !snippet.contains('\t'));
        let [start, end] = highlights[0];
        assert_eq!(&snippet[start as usize..end as usize], "移动");
        let (preview, highlights) = excerpt(&text, &spans, Excerpt::PREVIEW);
        assert!(preview.chars().count() <= PREVIEW_CHARS);
        assert_eq!(preview.matches('\n').count(), 2, "{preview}");
        assert!(preview.ends_with("next line"));
        assert!(!preview.contains("first line") && !preview.contains("last line"));
        let [start, end] = highlights[0];
        assert_eq!(&preview[start as usize..end as usize], "移动");
        let (head, none) = excerpt("plain title", &[], Excerpt::SNIPPET);
        assert_eq!(head, "plain title");
        assert!(none.is_empty());
    }
}
