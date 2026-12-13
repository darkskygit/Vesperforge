//! The `history` tool: what a run committed before one of its calls, read back page by page.
//!
//! A call reads only the committed path from its parent node up to the root of its session. It
//! never sees a sibling branch, another session or a draft. Each node passes the kind filter and
//! becomes its visible text before the query matches it, so a query never reaches a field the
//! filter drops. Reasoning shows only when a call names it, and only its visible text: never a
//! provider signature or opaque replay data. The result of an earlier `history` call shows as a
//! placeholder, so reading it again never brings back what the earlier filter allowed.

use std::collections::HashMap;

use rusqlite::{Connection, OptionalExtension};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use vf_harness_proto::tree::{Node, NodeKind};

use super::tree;
use super::{KernelError, SessionKernel};
use crate::builtin::team::SEND;
use crate::ext::ToolOutput;

/// Name of the tool.
pub(crate) const HISTORY: &str = "history";

/// Entries of a page when the call names no limit.
const DEFAULT_LIMIT: usize = 8;
/// Entries of a page at most.
const MAX_LIMIT: usize = 20;
/// Bytes of a whole page at most.
const PAGE_BYTES: usize = 8 * 1024;
/// Room a page keeps for its frame and its cursor.
const FRAME_BYTES: usize = 160;
/// Bytes of the text of one entry in a list.
const EXCERPT_BYTES: usize = 512;
/// Bytes an excerpt shows before the first match of the query.
const LEAD_BYTES: usize = 96;
/// Text in place of the result of an earlier `history` call.
const EARLIER_PAGE: &str = "[an earlier history page, not shown again]";

/// The kinds a call can ask for.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    User,
    Assistant,
    ToolCall,
    ToolResult,
    /// A team post the session adopted or a `send` that went out.
    Message,
    Checkpoint,
    Reasoning,
}

impl Kind {
    const NAMES: [(Self, &'static str); 7] = [
        (Self::User, "user"),
        (Self::Assistant, "assistant"),
        (Self::ToolCall, "tool_call"),
        (Self::ToolResult, "tool_result"),
        (Self::Message, "message"),
        (Self::Checkpoint, "checkpoint"),
        (Self::Reasoning, "reasoning"),
    ];
    /// What a call reads when it names no kinds. Reasoning shows only when a call names it.
    const DEFAULT: [Self; 6] = [
        Self::User,
        Self::Assistant,
        Self::ToolCall,
        Self::ToolResult,
        Self::Message,
        Self::Checkpoint,
    ];

    fn name(self) -> &'static str {
        Self::NAMES
            .iter()
            .find(|(kind, _)| *kind == self)
            .map_or("", |(_, name)| name)
    }

    fn parse(name: &str) -> Option<Self> {
        Self::NAMES
            .iter()
            .find(|(_, known)| *known == name)
            .map(|(kind, _)| *kind)
    }

    /// Whether a stored node of `kind` can show as one of `kinds`. An adopted post shows as a
    /// message, and so does the call of a `send` that went out.
    fn wanted(kind: NodeKind, kinds: &[Self]) -> bool {
        let message = matches!(kind, NodeKind::User | NodeKind::ToolCall | NodeKind::Inject)
            && kinds.contains(&Self::Message);
        message || Self::of(kind).is_some_and(|kind| kinds.contains(&kind))
    }

    /// The kind a stored node shows as, or `None` for a node no call reads.
    fn of(kind: NodeKind) -> Option<Self> {
        match kind {
            NodeKind::User => Some(Self::User),
            NodeKind::Assistant => Some(Self::Assistant),
            NodeKind::ToolCall => Some(Self::ToolCall),
            NodeKind::ToolResult | NodeKind::SkippedToolResult => Some(Self::ToolResult),
            NodeKind::Compaction | NodeKind::Summary => Some(Self::Checkpoint),
            NodeKind::Reasoning => Some(Self::Reasoning),
            NodeKind::System
            | NodeKind::PluginStatePatch
            | NodeKind::Config
            | NodeKind::Inject
            | NodeKind::Override
            | NodeKind::FileRollback => None,
        }
    }
}

/// Where the next page starts. It is bound to the filter and to the path of the page before.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Cursor {
    /// The newest node of the path the first page read.
    anchor: i64,
    /// A list goes on with nodes older than this one. A read goes on in this node.
    node: i64,
    /// Byte offset in the text of `node` where a read goes on.
    offset: usize,
    filter: String,
}

impl Cursor {
    fn encode(&self) -> String {
        format!(
            "{}.{}.{}.{}",
            self.anchor, self.node, self.offset, self.filter
        )
    }

    fn decode(text: &str) -> Option<Self> {
        let mut parts = text.split('.');
        let cursor = Self {
            anchor: parts.next()?.parse().ok()?,
            node: parts.next()?.parse().ok()?,
            offset: parts.next()?.parse().ok()?,
            filter: parts.next()?.to_owned(),
        };
        parts.next().is_none().then_some(cursor)
    }
}

/// The arguments of one `history` call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Query {
    kinds: Vec<Kind>,
    text: Option<String>,
    node: Option<i64>,
    before: Option<Cursor>,
    limit: usize,
}

impl Query {
    pub(crate) fn parse(args: &Value) -> Result<Self, String> {
        let fields = args
            .as_object()
            .ok_or_else(|| "history takes an object".to_owned())?;
        if let Some(key) = fields.keys().find(|key| {
            !matches!(
                key.as_str(),
                "kinds" | "query" | "node" | "before" | "limit"
            )
        }) {
            return Err(format!("history does not take `{key}`"));
        }
        let field = |name: &str| fields.get(name).filter(|value| !value.is_null());
        let mut kinds = match field("kinds") {
            None => Kind::DEFAULT.to_vec(),
            Some(value) => value
                .as_array()
                .filter(|names| !names.is_empty())
                .ok_or_else(|| "`kinds` must be a non-empty list".to_owned())?
                .iter()
                .map(|name| {
                    let name = name.as_str().unwrap_or_default();
                    Kind::parse(name).ok_or_else(|| format!("unknown kind `{name}`"))
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        kinds.sort();
        kinds.dedup();
        let text = match field("query") {
            None => None,
            Some(value) => Some(
                value
                    .as_str()
                    .filter(|text| !text.is_empty())
                    .ok_or_else(|| "`query` must be a non-empty string".to_owned())?
                    .to_owned(),
            ),
        };
        let node = match field("node") {
            None => None,
            Some(value) => Some(
                value
                    .as_i64()
                    .ok_or_else(|| "`node` must be a node id".to_owned())?,
            ),
        };
        let before = match field("before") {
            None => None,
            Some(value) => Some(
                value
                    .as_str()
                    .and_then(Cursor::decode)
                    .ok_or_else(|| "`before` must be a cursor from an earlier page".to_owned())?,
            ),
        };
        let limit = match field("limit") {
            None => DEFAULT_LIMIT,
            Some(value) => value
                .as_u64()
                .and_then(|limit| usize::try_from(limit).ok())
                .filter(|limit| (1..=MAX_LIMIT).contains(limit))
                .ok_or_else(|| format!("`limit` must be 1 to {MAX_LIMIT}"))?,
        };
        Ok(Self {
            kinds,
            text,
            node,
            before,
            limit,
        })
    }

    /// The canonical arguments, as the call records them.
    pub(crate) fn to_args(&self) -> Value {
        let mut args = Map::new();
        args.insert(
            "kinds".to_owned(),
            json!(
                self.kinds
                    .iter()
                    .map(|kind| kind.name())
                    .collect::<Vec<_>>()
            ),
        );
        if let Some(text) = &self.text {
            args.insert("query".to_owned(), json!(text));
        }
        if let Some(node) = self.node {
            args.insert("node".to_owned(), json!(node));
        }
        if let Some(before) = &self.before {
            args.insert("before".to_owned(), json!(before.encode()));
        }
        args.insert("limit".to_owned(), json!(self.limit));
        Value::Object(args)
    }

    /// Names the filter, so a cursor serves only the query that made it.
    fn filter(&self) -> String {
        let mut hash = Sha256::new();
        hash.update(
            json!([
                self.kinds
                    .iter()
                    .map(|kind| kind.name())
                    .collect::<Vec<_>>(),
                self.text,
                self.node
            ])
            .to_string(),
        );
        hash.finalize()[..6]
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }
}

/// One node as the page shows it.
struct Visible {
    kind: Kind,
    /// Text the query matches and the page shows. `None` for reasoning without visible text.
    text: Option<String>,
    fields: Map<String, Value>,
}

/// What the page needs of the path besides each node.
struct PathFacts {
    /// Ids of the path, oldest first.
    ids: Vec<i64>,
    kinds: HashMap<i64, NodeKind>,
    /// The newest override on the path of each node it revises.
    overridden: HashMap<i64, i64>,
    /// The node each override on the path revises.
    revises: HashMap<i64, i64>,
}

impl PathFacts {
    fn read(conn: &Connection, session_uid: &str, head: i64) -> Result<Self, KernelError> {
        let path = tree::path_kinds(conn, head)?;
        let ids = path.iter().map(|(id, _)| *id).collect();
        let kinds: HashMap<i64, NodeKind> = path.iter().copied().collect();
        let mut overridden = HashMap::new();
        let mut revises = HashMap::new();
        for (id, _) in path.iter().filter(|(_, kind)| *kind == NodeKind::Override) {
            let node = tree::node(conn, session_uid, *id)?;
            if let Some(target) = node.meta.as_ref().and_then(|meta| meta["target"].as_i64())
                && kinds.contains_key(&target)
            {
                overridden.insert(target, *id);
                revises.insert(*id, target);
            }
        }
        Ok(Self {
            ids,
            kinds,
            overridden,
            revises,
        })
    }

    fn contains(&self, id: i64) -> bool {
        self.ids.binary_search(&id).is_ok()
    }
}

fn tool_name(node: &Node) -> String {
    node.meta
        .as_ref()
        .and_then(|meta| meta["tool"].as_str())
        .unwrap_or_default()
        .to_owned()
}

/// What a page shows of `node`, or `None` for a node no call reads.
fn visible(
    conn: &Connection,
    session_uid: &str,
    facts: &PathFacts,
    node: &Node,
) -> Result<Option<Visible>, KernelError> {
    // An override shows as the kind it revises, next to the text it replaced.
    let (kind, target) = match facts.revises.get(&node.id) {
        Some(target) => match facts.kinds.get(target).copied().and_then(Kind::of) {
            Some(kind @ (Kind::User | Kind::ToolResult)) => (kind, Some(*target)),
            _ => return Ok(None),
        },
        None if node.kind == NodeKind::Override => return Ok(None),
        None => {
            if let Some(message) = message(conn, node)? {
                return Ok(Some(message));
            }
            match Kind::of(node.kind) {
                Some(kind) => (kind, None),
                None => return Ok(None),
            }
        }
    };
    let mut fields = Map::new();
    let mut text = Some(node.body.clone());
    match (kind, target) {
        (_, Some(target)) => {
            fields.insert("revises".to_owned(), json!(target));
            if kind == Kind::ToolResult
                && tool_name(&tree::node(conn, session_uid, target)?) == HISTORY
            {
                text = Some(EARLIER_PAGE.to_owned());
            }
        }
        (Kind::ToolCall, None) => {
            fields.insert("tool".to_owned(), json!(tool_name(node)));
            // The arguments as the model wrote them. The call's provider signature never shows.
            text = Some(
                node.meta
                    .as_ref()
                    .and_then(|meta| meta.get("args"))
                    .map_or_else(|| node.body.clone(), Value::to_string),
            );
            let state: Option<String> = conn
                .query_row(
                    "SELECT state FROM exec WHERE call_node_id = ?1",
                    [node.id],
                    |row| row.get(0),
                )
                .optional()?;
            if let Some(state) = state {
                fields.insert("state".to_owned(), json!(state));
            }
        }
        (Kind::ToolResult, None) => {
            let tool = tool_name(node);
            if tool == HISTORY {
                text = Some(EARLIER_PAGE.to_owned());
            }
            fields.insert("tool".to_owned(), json!(tool));
            if let Some(call) = node.call_node_id {
                fields.insert("call".to_owned(), json!(call));
            }
            if node.kind == NodeKind::SkippedToolResult {
                fields.insert("skipped".to_owned(), json!(true));
            }
            if node
                .meta
                .as_ref()
                .is_some_and(|meta| meta["is_error"] == true)
            {
                fields.insert("error".to_owned(), json!(true));
            }
        }
        // Only the visible text of reasoning shows. Reasoning kept only as provider data has none.
        (Kind::Reasoning, None) if node.body.trim().is_empty() => text = None,
        _ => {}
    }
    if target.is_none()
        && let Some(by) = facts.overridden.get(&node.id)
    {
        fields.insert("overridden_by".to_owned(), json!(by));
    }
    Ok(Some(Visible { kind, text, fields }))
}

/// A team post `node` stands for, or `None`. A post the session adopted is a node with its
/// message id. A post it sent is the call of a `send` that went out, as its receipt recorded.
fn message(conn: &Connection, node: &Node) -> Result<Option<Visible>, KernelError> {
    let meta = node.meta.as_ref();
    let mut fields = Map::new();
    let text = match node.kind {
        NodeKind::Inject | NodeKind::User => {
            let Some(id) = meta.and_then(|meta| meta["message"].as_i64()) else {
                return Ok(None);
            };
            fields.insert("message".to_owned(), json!(id));
            fields.insert("direction".to_owned(), json!("in"));
            node.body.clone()
        }
        NodeKind::ToolCall if tool_name(node) == SEND => {
            let sent: Option<(i64, String, String)> = conn
                .query_row(
                    "SELECT m.id, m.target, m.body FROM message m
                     JOIN exec e ON e.call_node_id = m.source_node
                     WHERE m.source_node = ?1 AND m.sender_scope = 'call' AND e.state = 'done'",
                    [node.id],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )
                .optional()?;
            let Some((id, to, body)) = sent else {
                return Ok(None);
            };
            fields.insert("message".to_owned(), json!(id));
            fields.insert("direction".to_owned(), json!("out"));
            fields.insert("to".to_owned(), json!(to));
            body
        }
        _ => return Ok(None),
    };
    Ok(Some(Visible {
        kind: Kind::Message,
        text: Some(text),
        fields,
    }))
}

/// Bytes `ch` takes inside a JSON string.
fn escaped_len(ch: char) -> usize {
    match ch {
        '"' | '\\' | '\n' | '\r' | '\t' | '\u{8}' | '\u{c}' => 2,
        ch if (ch as u32) < 0x20 => 6,
        ch => ch.len_utf8(),
    }
}

/// The end of the longest piece of `text` from `start` that takes at most `budget` bytes inside
/// a JSON string. It ends on a character boundary.
fn fit(text: &str, start: usize, budget: usize) -> usize {
    let mut used = 0;
    for (index, ch) in text[start..].char_indices() {
        used += escaped_len(ch);
        if used > budget {
            return start + index;
        }
    }
    text.len()
}

fn floor_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn entry(node: &Node, visible: &Visible) -> Map<String, Value> {
    let mut entry = Map::new();
    entry.insert("node".to_owned(), json!(node.id));
    entry.insert("kind".to_owned(), json!(visible.kind.name()));
    entry.extend(visible.fields.clone());
    if visible.text.is_none() {
        entry.insert("unavailable".to_owned(), json!("no visible text"));
    }
    entry
}

fn page(entries: Vec<Value>, next: Option<Cursor>) -> ToolOutput {
    let mut page = json!({ "entries": entries });
    if let Some(next) = next {
        page["next"] = json!(next.encode());
    }
    ToolOutput::ok(page.to_string())
}

fn unavailable(node: i64) -> ToolOutput {
    ToolOutput::error(format!("node {node} is not on this path"))
}

/// Reads one page for a call whose parent node is `upper`.
fn read_page(
    conn: &Connection,
    session_uid: &str,
    upper: i64,
    query: &Query,
) -> Result<ToolOutput, KernelError> {
    let facts = PathFacts::read(conn, session_uid, upper)?;
    let filter = query.filter();
    let anchor = match &query.before {
        Some(cursor) if cursor.filter != filter => {
            return Ok(ToolOutput::error(
                "`before` belongs to a page with other kinds, query or node",
            ));
        }
        // The page before read this path or a shorter one of it.
        Some(cursor) if !facts.contains(cursor.anchor) || !facts.contains(cursor.node) => {
            return Ok(ToolOutput::error("`before` belongs to another path"));
        }
        Some(cursor) => cursor.anchor,
        None => upper,
    };
    match query.node {
        Some(id) => read_node(conn, session_uid, &facts, query, anchor, &filter, id),
        None => list(conn, session_uid, &facts, query, anchor, &filter),
    }
}

/// One node, read in pieces that each fit a page.
fn read_node(
    conn: &Connection,
    session_uid: &str,
    facts: &PathFacts,
    query: &Query,
    anchor: i64,
    filter: &str,
    id: i64,
) -> Result<ToolOutput, KernelError> {
    if !facts.contains(id) {
        return Ok(unavailable(id));
    }
    let node = tree::node(conn, session_uid, id)?;
    let Some(visible) = visible(conn, session_uid, facts, &node)? else {
        return Ok(unavailable(id));
    };
    if !query.kinds.contains(&visible.kind) {
        return Ok(ToolOutput::error(format!(
            "node {id} is {}, which `kinds` leaves out",
            visible.kind.name()
        )));
    }
    let mut entry = entry(&node, &visible);
    let mut next = None;
    if let Some(text) = &visible.text {
        if query
            .text
            .as_ref()
            .is_some_and(|query| !text.contains(query.as_str()))
        {
            return Ok(page(Vec::new(), None));
        }
        let start = match &query.before {
            Some(cursor) if cursor.node == id => floor_boundary(text, cursor.offset),
            Some(_) => return Ok(ToolOutput::error("`before` belongs to another node")),
            None => 0,
        };
        entry.insert("offset".to_owned(), json!(start));
        let frame = Value::Object(entry.clone()).to_string().len() + FRAME_BYTES + 32;
        let end = fit(text, start, PAGE_BYTES.saturating_sub(frame));
        entry.insert("text".to_owned(), json!(text[start..end]));
        if end < text.len() {
            entry.insert("truncated".to_owned(), json!(true));
            next = Some(Cursor {
                anchor,
                node: id,
                offset: end,
                filter: filter.to_owned(),
            });
        }
    }
    Ok(page(vec![Value::Object(entry)], next))
}

/// Newest first, a short excerpt of each node the filter and query let through.
fn list(
    conn: &Connection,
    session_uid: &str,
    facts: &PathFacts,
    query: &Query,
    anchor: i64,
    filter: &str,
) -> Result<ToolOutput, KernelError> {
    let end = match &query.before {
        Some(cursor) => facts.ids.partition_point(|id| *id < cursor.node),
        None => facts.ids.partition_point(|id| *id <= anchor),
    };
    let mut entries = Vec::new();
    let mut used = FRAME_BYTES;
    let mut next = None;
    let mut last = anchor;
    for id in facts.ids[..end].iter().copied().rev() {
        let stored = facts
            .revises
            .get(&id)
            .and_then(|target| facts.kinds.get(target))
            .or_else(|| facts.kinds.get(&id))
            .copied();
        if stored.is_none_or(|kind| !Kind::wanted(kind, &query.kinds)) {
            continue;
        }
        let node = tree::node(conn, session_uid, id)?;
        let Some(visible) = visible(conn, session_uid, facts, &node)? else {
            continue;
        };
        if !query.kinds.contains(&visible.kind) {
            continue;
        }
        let matched = match (&query.text, &visible.text) {
            (None, _) => Some(0),
            (Some(query), Some(text)) => text.find(query.as_str()),
            (Some(_), None) => None,
        };
        let Some(at) = matched else { continue };
        // The next page goes on with the nodes older than the last one this page shows.
        let resume = |last: i64| Cursor {
            anchor,
            node: last,
            offset: 0,
            filter: filter.to_owned(),
        };
        if entries.len() == query.limit {
            next = Some(resume(last));
            break;
        }
        let mut item = entry(&node, &visible);
        if let Some(text) = &visible.text {
            let start = floor_boundary(text, at.saturating_sub(LEAD_BYTES));
            let stop = fit(text, start, EXCERPT_BYTES);
            item.insert("text".to_owned(), json!(text[start..stop]));
            if start > 0 || stop < text.len() {
                item.insert("truncated".to_owned(), json!(true));
            }
        }
        let item = Value::Object(item);
        let size = item.to_string().len() + 1;
        if used + size > PAGE_BYTES {
            next = Some(resume(last));
            break;
        }
        used += size;
        entries.push(item);
        last = id;
    }
    Ok(page(entries, next))
}

impl SessionKernel {
    /// Runs the `history` call `call_node` of a run of session `session` with frozen `args`. It
    /// reads the committed path from the call's parent up.
    pub(in crate::kernel) fn history(
        &self,
        session_uid: &str,
        call_node: i64,
        args: &Value,
    ) -> Result<ToolOutput, KernelError> {
        let query = match Query::parse(args) {
            Ok(query) => query,
            Err(err) => return Ok(ToolOutput::error(err)),
        };
        self.with_db(|conn| {
            let upper: Option<i64> = conn
                .query_row(
                    "SELECT n.parent_id FROM node n JOIN session s ON s.id = n.session_id
                     WHERE n.id = ?1 AND s.uid = ?2",
                    rusqlite::params![call_node, session_uid],
                    |row| row.get(0),
                )
                .optional()?
                .flatten();
            match upper {
                Some(upper) => read_page(conn, session_uid, upper, &query),
                None => Ok(page(Vec::new(), None)),
            }
        })
    }
}
