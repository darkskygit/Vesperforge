//! What a person reads of a team: a snapshot of its members, waits and posts, and the ordered
//! events after a team sequence number.
//!
//! Both read only committed rows of one team. A post shows its committed body and the status of
//! each delivery. A member's drafts, reasoning, tool calls and tool output never show: they stay
//! in the member's own session. Events carry ids and states, never a body, so a reader takes
//! bodies from the snapshot.

use std::collections::{BTreeMap, HashSet};

use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;
use serde_json::{Map, Value, json};
use tokio::sync::{broadcast, mpsc};

use crate::kernel::{BusEvent, KernelError, SessionKernel, path_input, tree};
use vf_harness_proto::events::ServerEvent;
use vf_harness_proto::tree::{Node, SessionAddr};

/// Posts each part of a snapshot shows at most, newest kept.
const POSTS: usize = 200;
/// Stopped or failed runs the main view shows at most, newest kept.
const RUNS: usize = 50;
/// Change log scopes of team events. Each of their entries carries the team sequence number.
/// `EVENTS` and the predicate of `idx_change_log_team` spell the same list.
const SCOPES: [&str; 3] = ["team_mail", "team_wake", "team_run"];

/// The team events of members of team `?1` after team sequence number `?2`. Its scope filter is
/// the predicate of `idx_change_log_team` word for word, with literals and not parameters, so
/// each member's events are one range of that index.
pub(super) const EVENTS: &str = "SELECT json_extract(c.payload_json, '$.ev.value.seq') AS team_seq,
        s.uid, json_extract(c.payload_json, '$.ev.value')
     FROM member m JOIN change_log c ON c.session_id = m.session_id
     JOIN session s ON s.id = c.session_id
     WHERE m.team_id = ?1
       AND json_extract(c.payload_json, '$.ev.scope') IN ('team_mail', 'team_wake', 'team_run')
       AND json_extract(c.payload_json, '$.ev.value.seq') > ?2
     ORDER BY team_seq, c.seq";

/// The read-only view of one team.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TeamSnapshot {
    pub team: i64,
    /// Trimmed non-empty title of the lead session, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Session of the lead.
    pub lead: String,
    /// The team sequence number the snapshot includes. Events after it follow the snapshot.
    pub last_seq: u64,
    /// Whether the team takes posts from other teams.
    pub receive_external: bool,
    pub members: Vec<MemberView>,
    /// What members wait for, from the waits they asked for.
    pub wait_for: Vec<TeamWait>,
    /// Posts from a person or to the person, and stopped or failed runs, oldest first.
    pub main: Vec<MainEntry>,
    /// Posts between members and member handoff summaries, oldest first.
    pub activity: Vec<PostView>,
    /// Workspace file changes made by team members.
    pub changes: Vec<TeamChangeRow>,
    /// Other teams' leads available in the same harness for cross-team sends.
    pub external_leads: Vec<ExternalLeadOption>,
}

/// Another team's lead selectable as a cross-team recipient.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ExternalLeadOption {
    pub team: i64,
    pub name: String,
    pub lead_session: String,
    pub receive_external: bool,
}

/// One workspace file changed by a team member.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TeamChangeRow {
    pub path: String,
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub member: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MemberView {
    pub session: String,
    pub name: String,
    pub lead: bool,
    /// `active` or `exited`.
    pub status: String,
    /// The run that works now. A person stops it by its id and epoch.
    pub run: Option<MemberRun>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_used: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_effective: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MemberRun {
    pub id: i64,
    pub epoch: i64,
    /// `running` or `parked`.
    pub status: String,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TeamWait {
    pub member: String,
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PostView {
    pub message: i64,
    /// The member session that sent it, or `None` for a person.
    pub from: Option<String>,
    /// The other team a post came from. It shows only this team's recipients and deliveries.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from_team: Option<i64>,
    /// `user`, `everyone`, `lead`, member sessions or lead sessions of other teams, joined with
    /// commas.
    pub to: String,
    pub body: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reply_to: Option<i64>,
    pub needs_reply: bool,
    pub created_ms: i64,
    pub deliveries: Vec<DeliveryView>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DeliveryView {
    pub to: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MainEntry {
    Post(PostView),
    /// A run of a member that a person stopped or that failed. It shows no arguments or output.
    Run {
        member: String,
        run: i64,
        status: String,
        at_ms: i64,
    },
}

impl MainEntry {
    fn at(&self) -> i64 {
        match self {
            Self::Post(post) => post.created_ms,
            Self::Run { at_ms, .. } => *at_ms,
        }
    }
}

/// One team sequence number: a post, a delivery that changed, a wake the limit refused, a wait,
/// a stop a person asked for, or a closed run.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TeamEvent {
    pub seq: u64,
    /// `post`, `picked_up`, `refused`, `wake_limit`, `wait`, `stopping` or `run_closed`.
    pub kind: String,
    /// The ids and states the event names. It never holds a body.
    pub subject: Value,
}

/// The events of one team in order. It ends when the team's kernel stops.
pub struct TeamStream {
    rx: mpsc::Receiver<TeamEvent>,
}

impl TeamStream {
    pub async fn next(&mut self) -> Option<TeamEvent> {
        self.rx.recv().await
    }
}

fn lead_of(conn: &Connection, team: i64) -> Result<String, KernelError> {
    conn.query_row(
        "SELECT s.uid FROM team t JOIN session s ON s.id = t.lead_session_id WHERE t.id = ?1",
        [team],
        |row| row.get(0),
    )
    .optional()?
    .ok_or_else(|| KernelError::NotFound(format!("team {team}")))
}

/// The session id of the lead of `team`.
pub(super) fn lead_id(conn: &Connection, team: i64) -> Result<i64, KernelError> {
    conn.query_row(
        "SELECT lead_session_id FROM team WHERE id = ?1",
        [team],
        |row| row.get(0),
    )
    .optional()?
    .ok_or_else(|| KernelError::NotFound(format!("team {team}")))
}

struct MemberContextInput {
    nodes: Vec<Node>,
    used: Option<u64>,
}

struct SnapshotData {
    snapshot: TeamSnapshot,
    member_contexts: Vec<MemberContextInput>,
    db_changes: BTreeMap<String, Vec<(String, String)>>,
}

fn snapshot(conn: &Connection, team: i64) -> Result<SnapshotData, KernelError> {
    let lead = lead_of(conn, team)?;
    let (last_seq, receive_external, lead_title): (i64, bool, String) = conn.query_row(
        "SELECT t.seq, t.receive_external, s.title
         FROM team t JOIN session s ON s.id = t.lead_session_id
         WHERE t.id = ?1",
        [team],
        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
    )?;
    let name = {
        let trimmed = lead_title.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_owned())
    };
    let mut members = Vec::new();
    let mut member_contexts = Vec::new();
    let mut wait_for = Vec::new();
    {
        let mut stmt = conn.prepare_cached(
            "SELECT s.id, s.uid, s.title, m.status, m.wait_for, r.id, r.epoch, r.status,
                    (SELECT b.head_node_id FROM branch b WHERE b.session_id = s.id AND b.id = 'main')
             FROM member m JOIN session s ON s.id = m.session_id
             LEFT JOIN run r ON r.id = (SELECT x.id FROM run x WHERE x.session_id = s.id
                 AND x.branch_id = 'main' AND x.status IN ('running', 'parked')
                 ORDER BY x.id DESC LIMIT 1)
             WHERE m.team_id = ?1 ORDER BY m.session_id",
        )?;
        let mut rows = stmt.query([team])?;
        while let Some(row) = rows.next()? {
            let _session_id: i64 = row.get(0)?;
            let session: String = row.get(1)?;
            let title: String = row.get(2)?;
            let status: String = row.get(3)?;
            if let Some(wait) = row.get::<_, Option<String>>(4)? {
                let wait: Value = serde_json::from_str(&wait)
                    .map_err(|err| KernelError::Invalid(format!("member wait: {err}")))?;
                wait_for.push(TeamWait {
                    member: session.clone(),
                    kind: wait["kind"].as_str().unwrap_or_default().to_owned(),
                    target: wait["target"].as_str().map(str::to_owned),
                    request_id: wait["request_id"].as_i64(),
                });
            }
            let run = match row.get::<_, Option<i64>>(5)? {
                Some(id) => Some(MemberRun {
                    id,
                    epoch: row.get(6)?,
                    status: row.get(7)?,
                }),
                None => None,
            };
            let head: Option<i64> = row.get(8)?;
            let addr = SessionAddr {
                session: session.clone(),
                branch: "main".to_owned(),
            };
            let nodes = tree::path(conn, &session, head)?;
            let (used, _) = path_input(conn, &addr, head)?;
            member_contexts.push(MemberContextInput { nodes, used });
            members.push(MemberView {
                lead: session == lead,
                session,
                name: title,
                status,
                run,
                context_used: used,
                context_window: None,
                context_effective: None,
            });
        }
    }
    let main_posts = posts(
        conn,
        team,
        "AND (m.target = 'user' OR m.source_node IS NULL)",
    )?;
    let mut activity = posts(
        conn,
        team,
        "AND m.target <> 'user' AND m.source_node IS NOT NULL",
    )?;
    {
        let mut stmt = conn.prepare_cached(
            "SELECT * FROM (
                SELECT n.id, s.uid, n.body, n.created_ms
                FROM node n
                JOIN member m ON m.session_id = n.session_id
                JOIN session s ON s.id = n.session_id
                WHERE m.team_id = ?1 AND n.kind = 'compaction'
                ORDER BY n.id DESC LIMIT ?2
             ) ORDER BY 1",
        )?;
        let handoffs = stmt.query_map(params![team, POSTS as i64], |row| {
            Ok(PostView {
                message: row.get(0)?,
                from: Some(row.get(1)?),
                from_team: None,
                to: "handoff".to_owned(),
                body: row.get(2)?,
                reply_to: None,
                needs_reply: false,
                created_ms: row.get(3)?,
                deliveries: Vec::new(),
                kind: Some("handoff".to_owned()),
            })
        })?;
        for entry in handoffs {
            activity.push(entry?);
        }
    }
    activity.sort_by_key(|post| (post.created_ms, post.message));
    if activity.len() > POSTS {
        let drop_n = activity.len() - POSTS;
        activity.drain(..drop_n);
    }
    let mut main: Vec<MainEntry> = main_posts.into_iter().map(MainEntry::Post).collect();
    {
        let mut stmt = conn.prepare_cached(
            "SELECT * FROM (SELECT s.uid, r.id, r.status, r.updated_ms FROM run r
                JOIN member m ON m.session_id = r.session_id JOIN session s ON s.id = r.session_id
                WHERE m.team_id = ?1 AND r.status IN ('aborted', 'failed')
                ORDER BY r.id DESC LIMIT ?2) ORDER BY 2",
        )?;
        let runs = stmt.query_map(params![team, RUNS as i64], |row| {
            Ok(MainEntry::Run {
                member: row.get(0)?,
                run: row.get(1)?,
                status: row.get(2)?,
                at_ms: row.get(3)?,
            })
        })?;
        for run in runs {
            main.push(run?);
        }
    }
    main.sort_by_key(MainEntry::at);
    let external_leads = {
        let mut stmt = conn.prepare_cached(
            "SELECT t.id, s.title, s.uid, t.receive_external
             FROM team t JOIN session s ON s.id = t.lead_session_id
             WHERE t.id <> ?1 AND s.archived = 0
             ORDER BY t.id",
        )?;
        let rows = stmt.query_map([team], |row| {
            let team_id: i64 = row.get(0)?;
            let raw_title: String = row.get(1)?;
            let lead_session: String = row.get(2)?;
            let receive_external: bool = row.get(3)?;
            let trimmed = raw_title.trim();
            let display = if trimmed.is_empty() {
                format!("Team {team_id}")
            } else {
                trimmed.to_owned()
            };
            Ok(ExternalLeadOption {
                team: team_id,
                name: display,
                lead_session,
                receive_external,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()?
    };
    let db_changes = {
        let mut stmt = conn.prepare_cached(
            "SELECT s.uid, f.file_path, f.before_blob_hash, f.after_blob_hash
             FROM fs_write_file f
             JOIN exec e ON e.call_node_id = f.call_node_id AND e.state = 'done'
             JOIN node n ON n.id = f.call_node_id
             JOIN member m ON m.session_id = n.session_id
             JOIN session s ON s.id = m.session_id
             WHERE m.team_id = ?1
             ORDER BY n.id, f.file_path",
        )?;
        let mut per_member: BTreeMap<String, BTreeMap<String, (bool, bool)>> = BTreeMap::new();
        let mut rows = stmt.query([team])?;
        while let Some(row) = rows.next()? {
            let uid: String = row.get(0)?;
            let path: String = row.get(1)?;
            let had_before = row.get::<_, Option<String>>(2)?.is_some();
            let has_after = row.get::<_, Option<String>>(3)?.is_some();
            per_member
                .entry(uid)
                .or_default()
                .entry(path)
                .and_modify(|(_, after)| *after = has_after)
                .or_insert((had_before, has_after));
        }
        let mut out: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
        for (uid, files) in per_member {
            let entries = files
                .into_iter()
                .map(|(path, (had_before, has_after))| {
                    let kind = match (had_before, has_after) {
                        (false, true) => "added",
                        (true, false) => "deleted",
                        _ => "modified",
                    };
                    (path, kind.to_owned())
                })
                .collect();
            out.insert(uid, entries);
        }
        out
    };
    Ok(SnapshotData {
        snapshot: TeamSnapshot {
            team,
            name,
            lead,
            last_seq: last_seq.max(0) as u64,
            receive_external,
            members,
            wait_for,
            main,
            activity,
            changes: Vec::new(),
            external_leads,
        },
        member_contexts,
        db_changes,
    })
}

/// The team a post comes from: the team of the member that sent it, the team of the chat a
/// person posted in (`person:<team>`), or for the brief that started a team, the team of its one
/// recipient.
const ORIGIN: &str = "CASE
    WHEN m.source_node IS NOT NULL
        THEN (SELECT x.team_id FROM member x WHERE x.session_id = n.session_id)
    WHEN m.sender_scope LIKE 'person:%' THEN CAST(substr(m.sender_scope, 8) AS INTEGER)
    ELSE (SELECT x.team_id FROM delivery d JOIN member x ON x.session_id = d.recipient
        WHERE d.message_id = m.id)
END";

/// The newest posts of `team` that `filter` keeps, oldest first. A post belongs to the team it
/// comes from and to each team a member of which took a delivery of it. A team that a post came
/// to sees only its own recipients and their deliveries, never the rest of the list.
fn posts(conn: &Connection, team: i64, filter: &str) -> Result<Vec<PostView>, KernelError> {
    let sql = format!(
        "SELECT * FROM (SELECT m.id, s.uid, m.target, m.body, m.reply_to, m.needs_reply, m.created_ms,
                {ORIGIN} AS origin
            FROM message m LEFT JOIN node n ON n.id = m.source_node
            LEFT JOIN session s ON s.id = n.session_id
            WHERE (origin = ?1 OR EXISTS (SELECT 1 FROM delivery d JOIN member x
                ON x.session_id = d.recipient WHERE d.message_id = m.id AND x.team_id = ?1
                AND d.status <> 'refused'))
            {filter} ORDER BY m.id DESC LIMIT ?2) ORDER BY 1"
    );
    let mut stmt = conn.prepare_cached(&sql)?;
    let rows = stmt
        .query_map(params![team, POSTS as i64], |row| {
            Ok(PostView {
                message: row.get(0)?,
                from: row.get(1)?,
                to: row.get(2)?,
                body: row.get(3)?,
                reply_to: row.get(4)?,
                needs_reply: row.get(5)?,
                created_ms: row.get(6)?,
                from_team: row
                    .get::<_, Option<i64>>(7)?
                    .filter(|origin| *origin != team),
                deliveries: Vec::new(),
                kind: None,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    // ?2 limits a post from another team to the recipients in this team.
    let mut deliveries = conn.prepare_cached(
        "SELECT s.uid, d.status, d.reason FROM delivery d JOIN session s ON s.id = d.recipient
         WHERE d.message_id = ?1 AND (?2 IS NULL OR EXISTS (SELECT 1 FROM member x
             WHERE x.session_id = d.recipient AND x.team_id = ?2))
         ORDER BY d.recipient",
    )?;
    let mut out = Vec::with_capacity(rows.len());
    for mut post in rows {
        let only = post.from_team.map(|_| team);
        post.deliveries = deliveries
            .query_map(params![post.message, only], |row| {
                Ok(DeliveryView {
                    to: row.get(0)?,
                    status: row.get(1)?,
                    reason: row.get(2)?,
                })
            })?
            .collect::<rusqlite::Result<_>>()?;
        if post.from_team.is_some() {
            post.to = post
                .deliveries
                .iter()
                .map(|delivery| delivery.to.as_str())
                .collect::<Vec<_>>()
                .join(",");
        }
        out.push(post);
    }
    Ok(out)
}

/// The events of `team` after team sequence number `after`, one per number, from the logs of its
/// members.
fn events(conn: &Connection, team: i64, after: u64) -> Result<Vec<TeamEvent>, KernelError> {
    let mut stmt = conn.prepare_cached(EVENTS)?;
    let rows = stmt.query_map(
        params![team, i64::try_from(after).unwrap_or(i64::MAX)],
        |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
            ))
        },
    )?;
    let mut grouped: BTreeMap<i64, Vec<(String, Value)>> = BTreeMap::new();
    for row in rows {
        let (seq, member, value) = row?;
        let value: Value = serde_json::from_str(&value)
            .map_err(|err| KernelError::Invalid(format!("team event: {err}")))?;
        grouped.entry(seq).or_default().push((member, value));
    }
    Ok(grouped
        .into_iter()
        .map(|(seq, rows)| event(seq.max(0) as u64, rows))
        .collect())
}

/// One event from the log entries of one team sequence number. A post has an entry on the
/// sender's log and one on each recipient's. The others have one entry.
fn event(seq: u64, rows: Vec<(String, Value)>) -> TeamEvent {
    let mut subject = Map::new();
    let mut kind = String::new();
    let mut recipients = Vec::new();
    for (member, value) in rows {
        let status = value["status"].as_str().unwrap_or_default();
        match status {
            "sent" => {
                kind = "post".to_owned();
                // A person's post is on the lead's log and has no sending member.
                let from = if value["person"] == true {
                    Value::Null
                } else {
                    json!(member)
                };
                subject.insert("from".to_owned(), from);
                subject.insert("to".to_owned(), value["to"].clone());
            }
            "delivered" => {
                // A post from another team has no entry of its sender here. Its delivery names
                // the sender and the team, so the post still shows.
                if let Some(origin) = value.get("from_team") {
                    kind = "post".to_owned();
                    subject.insert("from".to_owned(), value["from"].clone());
                    subject.insert("from_team".to_owned(), origin.clone());
                }
                recipients.push(member);
            }
            "run_closed" => {
                kind = "run_closed".to_owned();
                subject.insert("member".to_owned(), json!(member));
                if let Some(run) = value.get("run") {
                    subject.insert("run".to_owned(), run.clone());
                }
                if let Some(run_status) = value.get("run_status") {
                    subject.insert("status".to_owned(), run_status.clone());
                }
            }
            "wait" => {
                kind = "wait".to_owned();
                subject.insert("member".to_owned(), json!(member));
                for key in ["kind", "target", "request_id"] {
                    if let Some(field) = value.get(key) {
                        subject.insert(key.to_owned(), field.clone());
                    }
                }
            }
            other => {
                kind = other.to_owned();
                subject.insert("member".to_owned(), json!(member));
                for key in ["node", "reason", "limit", "run"] {
                    if let Some(field) = value.get(key) {
                        subject.insert(key.to_owned(), field.clone());
                    }
                }
            }
        }
        if let Some(message) = value.get("message") {
            subject.insert("message".to_owned(), message.clone());
        }
    }
    if kind == "post" {
        subject.insert("delivered".to_owned(), json!(recipients));
    }
    TeamEvent {
        seq,
        kind,
        subject: Value::Object(subject),
    }
}

fn is_team_event(event: &ServerEvent) -> bool {
    matches!(event, ServerEvent::DocPatch { scope, .. } if SCOPES.contains(&scope.as_str()))
}

impl SessionKernel {
    /// The read-only view of team `team`. It reads one transaction, so its parts and `last_seq`
    /// agree.
    pub fn team_snapshot(&self, team: i64) -> Result<TeamSnapshot, KernelError> {
        let SnapshotData {
            mut snapshot,
            member_contexts,
            mut db_changes,
        } = self.with_db(|conn| {
            let tx = conn.transaction()?;
            snapshot(&tx, team)
        })?;
        let mut seen = HashSet::new();
        for (member, ctx) in snapshot.members.iter_mut().zip(member_contexts.iter()) {
            let (used, window, effective) = self.member_context_summary(&ctx.nodes, ctx.used);
            member.context_used = used;
            member.context_window = window;
            member.context_effective = effective;
            let member_label = if member.name.trim().is_empty() {
                member.session.clone()
            } else {
                member.name.clone()
            };
            if let Some(copy_rows) = self.copy_changes(&member.session)? {
                for (path, kind) in copy_rows {
                    if seen.insert((member.session.clone(), path.clone())) {
                        snapshot.changes.push(TeamChangeRow {
                            path,
                            kind: kind.to_owned(),
                            member: Some(member_label.clone()),
                        });
                    }
                }
            } else if let Some(rows) = db_changes.remove(&member.session) {
                for (path, kind) in rows {
                    if seen.insert((member.session.clone(), path.clone())) {
                        snapshot.changes.push(TeamChangeRow {
                            path,
                            kind,
                            member: Some(member_label.clone()),
                        });
                    }
                }
            }
        }
        Ok(snapshot)
    }

    /// The events of team `team` after team sequence number `after`, then each new one. The
    /// committed log is the only source: a commit in this process wakes the stream at once, and
    /// a commit of another process shows within the poll interval.
    pub fn subscribe_team(&self, team: i64, after: u64) -> Result<TeamStream, KernelError> {
        let mut live = self.inner.bus.subscribe();
        self.with_db(|conn| lead_of(conn, team))?;
        let (tx, rx) = mpsc::channel(64);
        let kernel = self.clone();
        tokio::spawn(async move {
            let poll_interval = kernel.inner.log_poll;
            let mut poll = tokio::time::interval_at(
                tokio::time::Instant::now() + poll_interval,
                poll_interval,
            );
            poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            let mut last = after;
            loop {
                let read = kernel.with_db(|conn| events(conn, team, last));
                match read {
                    Ok(events) => {
                        for event in events {
                            last = event.seq;
                            if tx.send(event).await.is_err() {
                                return;
                            }
                        }
                    }
                    Err(err) => {
                        eprintln!("vf-harness: cannot read team {team} events: {err}");
                        return;
                    }
                }
                loop {
                    tokio::select! {
                        () = tx.closed() => return,
                        _ = poll.tick() => break,
                        recv = live.recv() => match recv {
                            Ok(BusEvent { envelope, .. }) if is_team_event(&envelope.ev) => break,
                            Ok(_) => {}
                            Err(broadcast::error::RecvError::Lagged(_)) => break,
                            Err(broadcast::error::RecvError::Closed) => return,
                        },
                    }
                }
            }
        });
        Ok(TeamStream { rx })
    }
}
