//! The session index: the summaries a person picks a session from, the title and archive flag
//! a person sets, and the one title the kernel makes for a session nobody named.
//!
//! A summary reads session metadata and never moves a head, a branch revision or the time the
//! list sorts by. `meta_rev` versions the metadata a person edits, so a change made from a stale
//! view fails and the view refreshes instead of overwriting it.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use rusqlite::{Connection, OptionalExtension, Transaction, params};
use serde::Deserialize;
use serde_json::{Value, json};
use vf_harness_proto::events::{Envelope, ServerEvent};
pub use vf_harness_proto::session::{SessionPage, SessionStatus, SessionSummary, TeamListing};
use vf_harness_proto::tree::{Node, NodeKind, SessionAddr};
use sha2::{Digest as _, Sha256};
use vf_harness_proto::workspace::{
    ApplyPatchResult, GitDiffView, IsolationKind, RevertDiffRequest, RevertDiffResult,
    WorktreeInfo,
};

use super::model::{Effort, ModelSelection, TitleInput, TitleTurn};
use super::workspace_git::{self, Record};
use super::{HostInjection, KernelError, LIVE, SessionKernel, team, tree};
use crate::builtin::guard::PermissionMode;
use crate::builtin::session::SESSION_TOOLS;
use crate::ext::ToolOutput;

/// A branch a headless host resumes and the workspaces of its session.
pub(crate) struct ResumeTarget {
    pub addr: SessionAddr,
    pub workspace: PathBuf,
    pub source: Option<PathBuf>,
}

/// Largest page a list request returns.
pub const MAX_PAGE: usize = 100;
const DEFAULT_PAGE: usize = 50;
/// Longest title a person can set, in characters.
pub const MAX_TITLE_CHARS: usize = 200;
/// Characters kept of the text a summary shows when the session has no title, and of its preview.
const EXCERPT_CHARS: usize = 160;
/// User turns a session completes before the kernel makes its title.
const TITLE_TURNS: usize = 3;
/// Characters of one question or answer a title request carries.
const TITLE_PART_CHARS: usize = 400;
/// Characters a generated title keeps.
const GENERATED_TITLE_CHARS: usize = 80;

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionQuery {
    /// Lists archived sessions instead of the others.
    #[serde(default)]
    pub archived: bool,
    #[serde(default)]
    pub limit: Option<usize>,
    /// The `next` of the page before.
    #[serde(default)]
    pub after: Option<String>,
}

/// A change a person makes to the metadata of one session.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionUpdate {
    pub expected_meta_rev: u64,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub archived: Option<bool>,
    #[serde(default)]
    pub force: bool,
    #[serde(default)]
    pub cwd: Option<String>,
}

/// Sessions a person sees in the list: every session outside a team, and the lead of each team,
/// which stands for its members.
const LISTED: &str = "(NOT EXISTS (SELECT 1 FROM member m WHERE m.session_id = s.id)
     OR t.id IS NOT NULL)";

/// The sessions a row covers: the session, and every member of the team it leads.
const COVERED: &str = "SELECT s.id UNION ALL SELECT m.session_id FROM member m
     WHERE m.team_id = t.id AND m.session_id <> s.id";

/// A post a member of the row's team sent to the person and asked a reply for, which no post of
/// the person answers yet.
const TEAM_ASKS: &str = "EXISTS (SELECT 1 FROM message q JOIN node n ON n.id = q.source_node
     JOIN member x ON x.session_id = n.session_id
     WHERE x.team_id = t.id AND x.status = 'active' AND q.target = 'user' AND q.needs_reply
     AND NOT EXISTS (SELECT 1 FROM message a WHERE a.reply_to = q.id AND a.source_node IS NULL))";

pub(super) fn summary_sql(filter: &str) -> String {
    format!(
        "SELECT * FROM (
             SELECT s.id, s.uid, s.workspace_root, s.title, s.archived, s.meta_rev,
                 (SELECT COUNT(*) FROM branch b WHERE b.session_id = s.id),
                 COALESCE((SELECT MAX(b.updated_ms) FROM branch b WHERE b.session_id IN ({COVERED})),
                     s.created_ms) AS updated_ms,
                 CASE
                     WHEN EXISTS (SELECT 1 FROM exec e JOIN run r ON r.id = e.run_id
                         WHERE r.session_id IN ({COVERED}) AND r.{active} AND e.state = 'awaiting')
                         OR {TEAM_ASKS} THEN 'asks_you'
                     WHEN EXISTS (SELECT 1 FROM run r WHERE r.session_id IN ({COVERED}) AND r.{live})
                         THEN 'running'
                     WHEN (SELECT r.status FROM run r WHERE r.session_id IN ({COVERED})
                         ORDER BY r.id DESC LIMIT 1) = 'failed' THEN 'failed'
                     ELSE 'idle'
                 END,
                 (SELECT b.head_node_id FROM branch b WHERE b.session_id = s.id AND b.id = s.active_branch),
                 t.id AS team_id,
                 (SELECT COUNT(*) FROM member m WHERE m.team_id = t.id),
                 s.source_workspace,
                 (SELECT r.started_ms FROM run r WHERE r.session_id IN ({COVERED})
                     AND r.status = 'running' ORDER BY r.id DESC LIMIT 1),
                 (SELECT COUNT(*) FROM member m WHERE m.team_id = t.id AND m.status = 'active'
                     AND EXISTS (SELECT 1 FROM run r WHERE r.session_id = m.session_id
                         AND r.status = 'running')),
                 s.active_branch,
                 (SELECT COUNT(*) FROM background_job j WHERE j.session_id = s.id
                     AND j.status = 'running')
             FROM session s LEFT JOIN team t ON t.lead_session_id = s.id WHERE {LISTED}
         ) {filter}",
        active = super::ACTIVE,
        live = LIVE,
    )
}

/// Posts of the main view of `team`: from a person, or from a member to the person.
pub(super) const MAIN_POSTS: &str =
    "SELECT m.body, s.uid FROM message m LEFT JOIN node n ON n.id = m.source_node
     LEFT JOIN session s ON s.id = n.session_id
     WHERE ((m.target = 'user' AND EXISTS (SELECT 1 FROM member x
             WHERE x.session_id = n.session_id AND x.team_id = ?1))
         OR (m.source_node IS NULL AND EXISTS (SELECT 1 FROM delivery d JOIN member x
             ON x.session_id = d.recipient WHERE d.message_id = m.id AND x.team_id = ?1)))";

/// The newest post of the main view of `team` and the member that wrote it.
fn team_preview(conn: &Connection, team: i64) -> Result<(String, Option<String>), KernelError> {
    let post: Option<(String, Option<String>)> = conn
        .query_row(
            &format!("{MAIN_POSTS} ORDER BY m.id DESC LIMIT 1"),
            [team],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    Ok(post
        .map(|(body, from)| (excerpt(&body), from))
        .unwrap_or_default())
}

/// The first post a person made to `team`, which is the brief that started it.
pub(in crate::kernel) fn team_brief(conn: &Connection, team: i64) -> Result<String, KernelError> {
    let body: Option<String> = conn
        .query_row(
            &format!("{MAIN_POSTS} AND m.source_node IS NULL ORDER BY m.id LIMIT 1"),
            [team],
            |row| row.get(0),
        )
        .optional()?;
    Ok(body.as_deref().map(excerpt).unwrap_or_default())
}

/// Collapses whitespace and keeps the first `EXCERPT_CHARS` characters.
pub(super) fn excerpt(text: &str) -> String {
    let mut out = String::new();
    for (count, word) in text.split_whitespace().enumerate() {
        if out.chars().count() >= EXCERPT_CHARS {
            break;
        }
        if count > 0 {
            out.push(' ');
        }
        out.push_str(word);
    }
    out.chars().take(EXCERPT_CHARS).collect()
}

/// The newest non-empty user or assistant text at or above `head`.
fn preview(conn: &Connection, head: Option<i64>) -> Result<String, KernelError> {
    let Some(head) = head else {
        return Ok(String::new());
    };
    let body: Option<String> = conn
        .query_row(
            "WITH RECURSIVE up(id, parent_id, kind, body, meta_json, depth) AS (
                 SELECT id, parent_id, kind, body, meta_json, 0 FROM node WHERE id = ?1
                 UNION ALL
                 SELECT n.id, n.parent_id, n.kind, n.body, n.meta_json, up.depth + 1 FROM node n
                 JOIN up ON n.id = up.parent_id
                 WHERE up.kind NOT IN ('user', 'assistant')
                    OR TRIM(up.body) = ''
                    OR json_extract(up.meta_json, '$.job_wake') IS NOT NULL
             )
             SELECT body FROM up
             WHERE kind IN ('user', 'assistant')
               AND TRIM(body) <> ''
               AND json_extract(meta_json, '$.job_wake') IS NULL
             ORDER BY depth LIMIT 1",
            [head],
            |row| row.get(0),
        )
        .optional()?;
    Ok(body.as_deref().map(excerpt).unwrap_or_default())
}

pub(in crate::kernel) fn first_user_text(conn: &Connection, session: i64) -> Result<String, KernelError> {
    let body: Option<String> = conn
        .query_row(
            "SELECT body FROM node
             WHERE session_id = ?1 AND kind = 'user' AND TRIM(body) <> ''
               AND json_extract(meta_json, '$.job_wake') IS NULL
             ORDER BY id LIMIT 1",
            [session],
            |row| row.get(0),
        )
        .optional()?;
    Ok(body.as_deref().map(excerpt).unwrap_or_default())
}

/// Reads the rows `sql` selects, with its parameters, as summaries and their session IDs.
/// `waiting` is `sandbox_waiting_runs`, read before the caller took the database.
pub(super) fn summaries(
    kernel: &SessionKernel,
    conn: &Connection,
    sql: &str,
    params: impl rusqlite::Params,
    waiting: &HashMap<i64, Vec<i64>>,
) -> Result<Vec<(i64, SessionSummary)>, KernelError> {
    let mut stmt = conn.prepare(sql)?;
    let rows = stmt
        .query_map(params, |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, bool>(4)?,
                row.get::<_, i64>(5)?,
                row.get::<_, i64>(6)?,
                row.get::<_, i64>(7)?,
                row.get::<_, String>(8)?,
                row.get::<_, Option<i64>>(9)?,
                row.get::<_, Option<i64>>(10)?,
                row.get::<_, i64>(11)?,
                row.get::<_, Option<String>>(12)?,
                row.get::<_, Option<i64>>(13)?,
                row.get::<_, u32>(14)?,
                row.get::<_, String>(15)?,
                row.get::<_, u32>(16)?,
            ))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    rows.into_iter()
        .map(
            |(
                id,
                uid,
                workspace,
                title,
                archived,
                meta_rev,
                branches,
                updated_ms,
                status,
                head,
                team,
                members,
                source_workspace,
                run_started_ms,
                running_members,
                active_branch,
                running_jobs,
            )| {
                let title = match team {
                    _ if !title.is_empty() => title,
                    Some(team) => team_brief(conn, team)?,
                    None => first_user_text(conn, id)?,
                };
                let (preview, team) = match team {
                    Some(team) => {
                        let (preview, last_from) = team_preview(conn, team)?;
                        let listing = TeamListing {
                            id: team,
                            members: members.max(0) as u64,
                            running_members,
                            last_from,
                        };
                        (preview, Some(listing))
                    }
                    None => (preview(conn, head)?, None),
                };
                let mut offered = false;
                if !archived && status == "running" {
                    for run in waiting.get(&id).into_iter().flatten() {
                        offered |= conn.query_row(
                            "SELECT EXISTS (SELECT 1 FROM run WHERE id = ?1 AND session_id = ?2 AND status = 'parked')",
                            [*run, id],
                            |row| row.get::<_, bool>(0),
                        )?;
                    }
                }
                let status = match status.as_str() {
                    "asks_you" => SessionStatus::AsksYou,
                    _ if offered => SessionStatus::AsksYou,
                    "running" => SessionStatus::Running,
                    "failed" => SessionStatus::Failed,
                    _ if !archived
                        && team.is_none()
                        && kernel.plan_mode(conn, id)?
                        && tree::branch_has_pending_plan(conn, &active_branch, head)? =>
                    {
                        SessionStatus::AsksYou
                    }
                    _ => SessionStatus::Idle,
                };
                Ok((
                    id,
                    SessionSummary {
                        uid,
                        workspace,
                        source_workspace,
                        title,
                        archived,
                        meta_rev: meta_rev.max(0) as u64,
                        branch_count: branches.max(0) as u64,
                        preview,
                        status,
                        running_jobs,
                        run_started_ms,
                        updated_ms,
                        team,
                        isolation: None,
                    },
                ))
            },
        )
        .collect()
}

pub(super) fn cursor(updated_ms: i64, id: i64) -> String {
    format!("{updated_ms}.{id}")
}

pub(super) fn parse_cursor(raw: &str) -> Result<(i64, i64), KernelError> {
    raw.split_once('.')
        .and_then(|(time, id)| Some((time.parse().ok()?, id.parse().ok()?)))
        .ok_or_else(|| KernelError::Invalid("invalid session list cursor".into()))
}

/// Checks a title a person sets and returns it trimmed.
fn checked_title(raw: &str) -> Result<String, KernelError> {
    let title = raw.trim();
    if title.is_empty() {
        return Err(KernelError::Invalid("title must not be empty".into()));
    }
    if title.chars().count() > MAX_TITLE_CHARS {
        return Err(KernelError::Invalid(format!(
            "title must be at most {MAX_TITLE_CHARS} characters"
        )));
    }
    if title.chars().any(char::is_control) {
        return Err(KernelError::Invalid(
            "title must not contain control characters".into(),
        ));
    }
    Ok(title.to_owned())
}

/// Whether a run of `session` may name it: a session outside a team, or the lead of a team, which
/// names the team in the list. Another member never names it.
pub(super) fn names_itself(conn: &Connection, session: i64) -> Result<bool, KernelError> {
    Ok(conn.query_row(
        "SELECT NOT EXISTS (SELECT 1 FROM member WHERE session_id = ?1)
            OR EXISTS (SELECT 1 FROM team WHERE lead_session_id = ?1)",
        [session],
        |row| row.get(0),
    )?)
}

pub(super) fn session_patch(
    tx: &Transaction<'_>,
    session: i64,
    addr: &SessionAddr,
    key: &str,
    value: Value,
) -> Result<Envelope, KernelError> {
    tree::log(
        tx,
        session,
        None,
        addr,
        None,
        ServerEvent::DocPatch {
            session_uid: addr.session.clone(),
            scope: "session_meta".to_owned(),
            plugin_id: SESSION_TOOLS.to_owned(),
            branch_id: Some(addr.branch.clone()),
            key: Some(key.to_owned()),
            value,
        },
    )
}

/// Commits the title a `set_title` call of `session` gives, in the transaction of its receipt,
/// and returns the receipt. A title a person set stays, and so does the title of an archived
/// session. The title never moves a head, a branch revision or the time the list sorts by.
pub(super) fn title_in_tx(
    tx: &Transaction<'_>,
    session: i64,
    addr: &SessionAddr,
    raw: &str,
    envs: &mut Vec<Envelope>,
) -> Result<ToolOutput, KernelError> {
    let title = match checked_title(raw) {
        Ok(title) => title,
        Err(err) => return Ok(ToolOutput::error(err.to_string())),
    };
    if !names_itself(tx, session)? {
        return Ok(ToolOutput::error("only the lead names its team"));
    }
    let (source, archived): (String, bool) = tx.query_row(
        "SELECT title_source, archived FROM session WHERE id = ?1",
        [session],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    if source == "user" {
        return Ok(ToolOutput::error(
            "the person named this session, so its title stays",
        ));
    }
    if archived {
        return Ok(ToolOutput::error("the session is archived"));
    }
    let meta_rev: i64 = tx.query_row(
        "UPDATE session SET title = ?2, title_source = 'agent', meta_rev = meta_rev + 1
         WHERE id = ?1 RETURNING meta_rev",
        params![session, title],
        |row| row.get(0),
    )?;
    // Lists refresh from this event instead of waiting for the next turn.
    envs.push(session_patch(
        tx,
        session,
        addr,
        "title",
        json!({ "title": title, "title_source": "agent", "meta_rev": meta_rev }),
    )?);
    Ok(ToolOutput::ok(json!({ "title": title }).to_string()))
}

/// Whether `node` is a user message a person typed as a new turn. A steer adds to a running turn.
fn starts_turn(node: &Node) -> bool {
    node.kind == NodeKind::User
        && !node
            .meta
            .as_ref()
            .is_some_and(|meta| meta["steered"] == true || meta.get("job_wake").is_some())
}

fn clip(text: &str, chars: usize) -> String {
    text.trim().chars().take(chars).collect()
}

/// The visible start of a conversation: its first three turns, each the person's text and the
/// answer they saw. A team shows the person only what its lead sends to them. Tool calls and
/// results, reasoning, attachments and host sections never go in, and each part is clipped.
/// When `sent_to_user` is `Some`, the session is a team lead and only committed `send(to="user")`
/// calls present in that map count as visible answers.
pub(super) fn title_input(
    path: &[Node],
    sent_to_user: Option<&HashMap<i64, String>>,
) -> TitleInput {
    let mut turns: Vec<TitleTurn> = Vec::new();
    for node in path {
        let answer = match node.kind {
            NodeKind::User if starts_turn(node) => {
                if turns.len() == TITLE_TURNS {
                    break;
                }
                turns.push(TitleTurn {
                    question: clip(&node.body, TITLE_PART_CHARS),
                    answer: String::new(),
                });
                continue;
            }
            NodeKind::Assistant if sent_to_user.is_none() => node.body.as_str(),
            NodeKind::ToolCall => {
                let Some(sent) = sent_to_user else {
                    continue;
                };
                match sent.get(&node.id) {
                    Some(body) => body.as_str(),
                    None => continue,
                }
            }
            _ => continue,
        };
        if let Some(turn) = turns.last_mut()
            && turn.answer.chars().count() < TITLE_PART_CHARS
        {
            if !turn.answer.is_empty() {
                turn.answer.push('\n');
            }
            turn.answer.push_str(answer.trim());
            turn.answer = clip(&turn.answer, TITLE_PART_CHARS);
        }
    }
    TitleInput { turns }
}

/// Committed `send(to="user")` bodies of `session` whose execution finished (`exec.state = 'done'`).
fn committed_user_sends(
    conn: &Connection,
    session: i64,
) -> Result<HashMap<i64, String>, KernelError> {
    let mut stmt = conn.prepare_cached(
        "SELECT m.source_node, m.body
         FROM message m
         JOIN exec e ON e.call_node_id = m.source_node
         JOIN node n ON n.id = m.source_node
         WHERE n.session_id = ?1
           AND m.sender_scope = 'call'
           AND m.target = 'user'
           AND e.state = 'done'",
    )?;
    let rows = stmt.query_map([session], |row| {
        Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
    })?;
    Ok(rows.collect::<rusqlite::Result<HashMap<_, _>>>()?)
}

/// The title a backend wrote, made fit for the list: its first line without a label, quotes or
/// markup, one space between words and at most 80 characters. `None` when nothing is left.
pub(super) fn clean_title(raw: &str) -> Option<String> {
    let line = raw.lines().map(str::trim).find(|line| !line.is_empty())?;
    let line = line.trim_start_matches('#').trim();
    let line = match line.split_once(':') {
        Some((label, rest)) if label.trim().eq_ignore_ascii_case("title") => rest,
        _ => line,
    };
    let line = line
        .trim()
        .trim_matches(|ch: char| {
            matches!(ch, '"' | '\'' | '`' | '*' | '_' | '\u{201c}' | '\u{201d}')
        })
        .trim_end_matches('.');
    let words: Vec<&str> = line
        .split(|ch: char| ch.is_whitespace() || ch.is_control())
        .filter(|word| !word.is_empty())
        .collect();
    let title: String = words
        .join(" ")
        .chars()
        .take(GENERATED_TITLE_CHARS)
        .collect();
    let title = title.trim_end().to_owned();
    (!title.is_empty()).then_some(title)
}

/// What a claimed title is made from, and the metadata version the claim saw.
pub(in crate::kernel) struct TitleClaim {
    input: TitleInput,
    meta_rev: i64,
}

/// Claims the one generated title of `session` when it completed three user turns on `addr` and
/// nobody named it. The claim is durable, so a crash after it never makes a second request.
fn claim_title(
    tx: &Transaction<'_>,
    session: i64,
    addr: &SessionAddr,
) -> Result<Option<TitleClaim>, KernelError> {
    let row: Option<(i64, bool)> = tx
        .query_row(
            "SELECT meta_rev, EXISTS (SELECT 1 FROM team WHERE lead_session_id = ?1)
             FROM session WHERE id = ?1 AND title_source = 'empty' AND title_attempted = 0
                 AND archived = 0",
            [session],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    let Some((meta_rev, lead)) = row else {
        return Ok(None);
    };
    if !names_itself(tx, session)? {
        return Ok(None);
    }
    let head = tree::branch(tx, session, addr)?.head;
    let path = tree::path(tx, &addr.session, head)?;
    if path.iter().filter(|node| starts_turn(node)).count() < TITLE_TURNS {
        return Ok(None);
    }
    let claimed = tx.execute(
        "UPDATE session SET title_attempted = 1
         WHERE id = ?1 AND title_attempted = 0 AND title_source = 'empty' AND archived = 0",
        [session],
    )?;
    if claimed != 1 {
        return Ok(None);
    }
    let sent_to_user = if lead {
        Some(committed_user_sends(tx, session)?)
    } else {
        None
    };
    Ok(Some(TitleClaim {
        input: title_input(&path, sent_to_user.as_ref()),
        meta_rev,
    }))
}

/// Commits a generated title when the session still has no title and its metadata did not change
/// since the claim. A title a person or a run set wins.
fn commit_generated(
    tx: &Transaction<'_>,
    session: i64,
    addr: &SessionAddr,
    title: &str,
    meta_rev: i64,
    envs: &mut Vec<Envelope>,
) -> Result<(), KernelError> {
    let committed: Option<i64> = tx
        .query_row(
            "UPDATE session SET title = ?2, title_source = 'generated', meta_rev = meta_rev + 1
             WHERE id = ?1 AND title_source = 'empty' AND archived = 0 AND meta_rev = ?3
             RETURNING meta_rev",
            params![session, title, meta_rev],
            |row| row.get(0),
        )
        .optional()?;
    if let Some(meta_rev) = committed {
        envs.push(session_patch(
            tx,
            session,
            addr,
            "title",
            json!({ "title": title, "title_source": "generated", "meta_rev": meta_rev }),
        )?);
    }
    Ok(())
}

#[derive(PartialEq, Eq)]
struct ArchiveMember {
    id: i64,
    uid: String,
    title: String,
    title_source: String,
    workspace: String,
    status: String,
    applied_sha256: Option<String>,
}

fn archive_roster(conn: &Connection, team: i64, lead: i64) -> Result<Vec<ArchiveMember>, KernelError> {
    let mut stmt = conn.prepare_cached(
        "SELECT s.id, s.uid, s.title, s.title_source, s.workspace_root, m.status, p.applied_sha256
         FROM member m JOIN session s ON s.id = m.session_id
         LEFT JOIN team_member_profile p ON p.session_id = s.id
         WHERE m.team_id = ?1 AND s.id <> ?2 ORDER BY s.id",
    )?;
    Ok(stmt.query_map(params![team, lead], |row| {
        Ok(ArchiveMember {
            id: row.get(0)?, uid: row.get(1)?, title: row.get(2)?, title_source: row.get(3)?,
            workspace: row.get(4)?, status: row.get(5)?, applied_sha256: row.get(6)?,
        })
    })?.collect::<rusqlite::Result<_>>()?)
}

fn check_metadata_revision(
    conn: &Connection, session: i64, expected: u64,
) -> Result<(), KernelError> {
    let rev: i64 = conn.query_row("SELECT meta_rev FROM session WHERE id = ?1", [session], |row| row.get(0))?;
    if rev.max(0) as u64 != expected {
        return Err(KernelError::Rejected {
            code: "session_meta_stale",
            message: "the session changed since it was read. Refresh and try again",
        });
    }
    Ok(())
}

fn check_archive_idle(
    conn: &Connection,
    session: i64,
    team: Option<i64>,
) -> Result<(), KernelError> {
    let busy: bool = conn.query_row(
        &format!(
            "SELECT EXISTS (SELECT 1 FROM run WHERE {LIVE} AND
            (session_id = ?1 OR session_id IN (SELECT session_id FROM member WHERE team_id = ?2)))"
        ),
        params![session, team],
        |row| row.get(0),
    )?;
    // A closed team turn may still be reaping its background processes.
    let reaping = if let Some(team) = team {
        conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM background_job j JOIN member m ON m.session_id = j.session_id
             WHERE m.team_id = ?1 AND j.status = 'running')", [team], |row| row.get::<_, bool>(0),
        )?
    } else {
        false
    };
    if busy || reaping {
        return Err(KernelError::Rejected {
            code: "run_active",
            message: "stop active runs before archiving",
        });
    }
    Ok(())
}

impl SessionKernel {
    /// Claims the one generated title of `session` inside an active write transaction.
    pub(in crate::kernel) fn claim_title_in_tx(
        &self,
        tx: &Transaction<'_>,
        addr: &SessionAddr,
        session: i64,
    ) -> Result<Option<TitleClaim>, KernelError> {
        if self.inner.model.titles().is_none() {
            return Ok(None);
        }
        claim_title(tx, session, addr)
    }

    /// Generates and commits a claimed title in the background, outside every lease and
    /// transaction.
    pub(in crate::kernel) fn spawn_title(
        &self,
        addr: &SessionAddr,
        session: i64,
        selection: Option<&ModelSelection>,
        claim: TitleClaim,
    ) {
        // The title uses the session's model at its default effort.
        let selection = selection.map(|selection| ModelSelection {
            model: selection.model.clone(),
            effort: Effort::Auto,
        });
        let kernel = self.clone();
        let addr = addr.clone();
        tokio::spawn(async move {
            let model = kernel.inner.model.clone();
            let Some(titles) = model.titles() else { return };
            // In a team a title runs only on a stream that is free now. Otherwise it is skipped
            // for good, since its claim already counts as the one attempt.
            let stream = match kernel.team_budget(session) {
                Ok(Some(_)) => match kernel.teams().try_stream_turn() {
                    Some(stream) => Some(stream),
                    None => return,
                },
                Ok(None) => None,
                Err(err) => {
                    eprintln!("vf-harness: could not read the team of a title: {err}");
                    return;
                }
            };
            let call = titles.generate(selection.as_ref(), &claim.input);
            let raw = match kernel
                .side_request(session, 0, 0, stream.as_ref(), call)
                .await
            {
                Ok((turn, _)) => turn.text,
                Err(err) => {
                    eprintln!("vf-harness: could not make a title: {}", err.code());
                    return;
                }
            };
            let Some(title) = clean_title(&raw) else {
                return;
            };
            let committed = kernel.write(|tx| {
                let mut envs = Vec::new();
                commit_generated(tx, session, &addr, &title, claim.meta_rev, &mut envs)?;
                Ok(envs)
            });
            match committed {
                Ok(envs) => kernel.emit(envs),
                Err(err) => eprintln!("vf-harness: could not commit a title: {err}"),
            }
        });
    }

    /// Called when a run of `addr` in `session` ended done. Once the session completed three user
    /// turns and nobody named it, it claims the session's one generated title and makes it in the
    /// background, outside every lease and transaction. A failed request leaves the session
    /// untitled, so the list keeps showing its first message.
    #[cfg(test)]
    pub(in crate::kernel) fn offer_title(
        &self,
        addr: &SessionAddr,
        session: i64,
        selection: Option<&ModelSelection>,
    ) {
        let claim = match self.write(|tx| self.claim_title_in_tx(tx, addr, session)) {
            Ok(Some(claim)) => claim,
            Ok(None) => return,
            Err(err) => {
                eprintln!("vf-harness: could not claim a title: {err}");
                return;
            }
        };
        self.spawn_title(addr, session, selection, claim);
    }

    /// One page of the sessions a person can pick, newest first and in a stable order.
    pub fn list_sessions(&self, query: &SessionQuery) -> Result<SessionPage, KernelError> {
        self.reap_peers()?;
        let limit = query.limit.unwrap_or(DEFAULT_PAGE).clamp(1, MAX_PAGE);
        let after = query.after.as_deref().map(parse_cursor).transpose()?;
        let (time, id) = after.unwrap_or((i64::MAX, i64::MAX));
        let sql = summary_sql(
            "WHERE archived = ?1 AND (updated_ms < ?2 OR (updated_ms = ?2 AND id < ?3))
             ORDER BY updated_ms DESC, id DESC LIMIT ?4",
        );
        let waiting = self.sandbox_waiting_runs();
        let mut page = self.with_db(|conn| {
            let tx = conn.transaction()?;
            let mut rows = summaries(
                self,
                &tx,
                &sql,
                params![query.archived, time, id, limit as i64 + 1],
                &waiting,
            )?;
            let archived_count = tx.query_row(
                &format!(
                    "SELECT COUNT(*) FROM session s LEFT JOIN team t ON t.lead_session_id = s.id
                    WHERE {LISTED} AND s.archived = 1"
                ),
                [],
                |row| row.get::<_, i64>(0),
            )?;
            let next = (rows.len() > limit).then(|| {
                rows.truncate(limit);
                let (id, last) = &rows[limit - 1];
                cursor(last.updated_ms, *id)
            });
            Ok(SessionPage {
                sessions: rows.into_iter().map(|(_, summary)| summary).collect(),
                archived_count: archived_count as u64,
                next,
            })
        })?;
        for summary in &mut page.sessions {
            summary.isolation = self.isolation_of(&summary.uid)?.map(|record| record.kind);
        }
        Ok(page)
    }

    /// Sets the title, the archive flag or the workspace directory of an empty session. It fails
    /// when the metadata changed since `expected_meta_rev`, when it changes a team session other
    /// than the title of a lead, which renames the team, when a run is active in a session being
    /// archived, or when a workspace switch targets a non-empty, archived, isolated or busy
    /// session. A title a person sets is never replaced by a generated one.
    pub fn update_session(
        &self,
        uid: &str,
        update: SessionUpdate,
    ) -> Result<SessionSummary, KernelError> {
        self.update_session_checked(uid, update, None)
    }

    pub(super) fn archive_session_for_caller(
        &self,
        uid: &str,
        expected_meta_rev: u64,
        caller_id: i64,
    ) -> Result<SessionSummary, KernelError> {
        self.update_session_checked(
            uid,
            SessionUpdate {
                expected_meta_rev,
                title: None,
                archived: Some(true),
                cwd: None,
                force: false,
            },
            Some(caller_id),
        )
    }

    fn update_session_checked(
        &self,
        uid: &str,
        update: SessionUpdate,
        caller_id: Option<i64>,
    ) -> Result<SessionSummary, KernelError> {
        if update.title.is_none() && update.archived.is_none() && update.cwd.is_none() {
            return Err(KernelError::Invalid(
                "set a title, the archive flag or a workspace directory".into(),
            ));
        }
        let title = update.title.as_deref().map(checked_title).transpose()?;
        let new_workspace = update
            .cwd
            .as_deref()
            .map(|raw| {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return Err(KernelError::Invalid("cwd must not be empty".into()));
                }
                self.validate_workspace(Path::new(trimmed))
            })
            .transpose()?;
        let archive_team = if update.archived.is_some() {
            self.with_db(|conn| {
                let session = tree::session(conn, uid)?;
                if !team::leads(conn, session.id)? {
                    return Ok(None);
                }
                let id = team::member_for(conn, session.id)?;
                if update.archived == Some(true) {
                    check_archive_idle(conn, session.id, id)?;
                }
                Ok(id.map(|id| (id, session.id, PathBuf::from(session.workspace_root))))
            })?
        } else {
            None
        };
        let _lease = archive_team
            .as_ref()
            .map(|(_, _, workspace)| {
                self.try_writer_lease(workspace)?
                    .ok_or_else(|| KernelError::Busy("the team workspace is busy".into()))
            })
            .transpose()?;
        let mut copy_members = std::collections::HashSet::new();
        let mut admissions = Vec::new();
        let mut restored_copies = std::collections::HashMap::new();
        let roster = if let (Some((team, lead, shared)), Some(archived)) = (&archive_team, update.archived) {
            let roster = self.with_db(|conn| {
                check_metadata_revision(conn, *lead, update.expected_meta_rev)?;
                if archived {
                    check_archive_idle(conn, *lead, Some(*team))?;
                }
                archive_roster(conn, *team, *lead)
            })?;
            let locked = std::iter::once(uid)
                .chain(roster.iter().map(|member| member.uid.as_str()))
                .try_for_each(|member| {
                    let admission = self.try_member_admission(member)?.ok_or_else(|| {
                        KernelError::Busy("a team member is opening a turn".into())
                    })?;
                    admissions.push(admission);
                    Ok(())
                });
            if let Err(err) = locked {
                drop(admissions);
                self.wake_team(*lead);
                return Err(err);
            }
            let prepared = (|| {
                if archived {
                    self.with_db(|conn| check_archive_idle(conn, *lead, Some(*team)))?;
                }
                for member in &roster {
                    let isolated = self.was_member_copy(&member.uid, Path::new(&member.workspace));
                    if isolated {
                        copy_members.insert(member.uid.clone());
                    }
                    if archived && isolated && !update.force
                        && self.unapplied_member_copy(&member.uid, member.applied_sha256.as_deref())?
                    {
                        return Err(KernelError::Rejected {
                            code: "dirty_team_copies",
                            message: "the team has unapplied member changes. Set force to archive and discard them",
                        });
                    }
                    if !archived && isolated && member.status == "active"
                        && self.copy_record(&member.uid)?.is_none()
                    {
                        let root = self.restore_member_copy(&member.uid, shared)?;
                        restored_copies.insert(member.uid.clone(), root.to_string_lossy().into_owned());
                    }
                }
                Ok(())
            })();
            if let Err(err) = prepared {
                for member in restored_copies.keys() {
                    let _ = self.remove_copy(member);
                }
                drop(admissions);
                self.wake_team(*lead);
                return Err(err);
            }
            roster
        } else {
            Vec::new()
        };
        let waiting = self.sandbox_waiting_runs();
        let written = self.write(|tx| {
            let session = tree::session(tx, uid)?;
            // Only the lead renames, archives or restores a team.
            let leads_team = team::leads(tx, session.id)?;
            if new_workspace.is_some() || !leads_team {
                team::admit_write(tx, session.id)?;
            }
            let team_id = archive_team.as_ref().map(|(id, _, _)| *id);
            if update.archived.is_some() && leads_team && team_id.is_none() {
                return Err(KernelError::Busy("the session just became a team lead".into()));
            }
            check_metadata_revision(tx, session.id, update.expected_meta_rev)?;
            if update.archived == Some(true) {
                check_archive_idle(tx, session.id, team_id)?;
                if let Some(caller_id) = caller_id {
                    if let Some(reason) =
                        self.check_non_escalation(tx, caller_id, &session, uid)?
                    {
                        return Err(KernelError::Conflict(reason.to_owned()));
                    }
                    if team_id.is_none() {
                        let has_jobs: bool = tx.query_row(
                            "SELECT EXISTS (SELECT 1 FROM background_job WHERE session_id = ?1 AND status = 'running')",
                            [session.id],
                            |row| row.get(0),
                        )?;
                        if has_jobs {
                            return Err(KernelError::Conflict(
                                "cannot archive session with running background jobs".to_owned(),
                            ));
                        }
                    }
                }
            }
            let mut envs = Vec::new();
            let mut members = Vec::new();
            if let (Some(team_id), Some(archived)) = (team_id, update.archived) {
                if archive_roster(tx, team_id, session.id)? != roster {
                    return Err(KernelError::Busy("the team roster changed. Refresh and try again".into()));
                }
                for member in &roster {
                    let ArchiveMember { id, uid, title, title_source, workspace, .. } = member;
                    let copy = copy_members.contains(uid);
                    let workspace = restored_copies.get(uid).unwrap_or(workspace);
                    let revision: i64 = tx.query_row(
                        "UPDATE session SET archived = ?2, workspace_root = ?3, meta_rev = meta_rev + 1
                         WHERE id = ?1 RETURNING meta_rev", params![id, archived, workspace],
                        |row| row.get(0),
                    )?;
                    let addr = SessionAddr { session: uid.clone(), branch: "main".to_owned() };
                    envs.push(session_patch(tx, *id, &addr, "archived", json!({
                        "title": title, "title_source": title_source, "archived": archived,
                        "workspace": workspace, "meta_rev": revision,
                    }))?);
                    if archived {
                        team::mail::refuse_in_tx(tx, team_id, *id, &addr, team::mail::ARCHIVED, &mut envs)?;
                        tx.execute("UPDATE member SET wait_for = NULL WHERE session_id = ?1", [id])?;
                    }
                    members.push((uid.clone(), copy));
                }
            }
            if new_workspace.is_some() {
                if session.archived || update.archived == Some(true) {
                    return Err(KernelError::Rejected {
                        code: "session_archived",
                        message: "archived sessions cannot change workspace",
                    });
                }
                let has_run: bool = tx.query_row(
                    "SELECT EXISTS (SELECT 1 FROM run WHERE session_id = ?1)",
                    [session.id],
                    |row| row.get(0),
                )?;
                if has_run {
                    return Err(KernelError::Rejected {
                        code: "session_not_empty",
                        message: "only an empty session can change workspace",
                    });
                }
                let has_non_config_node: bool = tx.query_row(
                    "SELECT EXISTS (SELECT 1 FROM node WHERE session_id = ?1 AND kind <> 'config')",
                    [session.id],
                    |row| row.get(0),
                )?;
                let branch_count: i64 = tx.query_row(
                    "SELECT COUNT(*) FROM branch WHERE session_id = ?1",
                    [session.id],
                    |row| row.get(0),
                )?;
                if has_non_config_node || branch_count != 1 {
                    return Err(KernelError::Rejected {
                        code: "session_not_empty",
                        message: "only an empty session can change workspace",
                    });
                }
                if session.source_workspace.is_some() || self.isolation_of(uid)?.is_some() {
                    return Err(KernelError::Rejected {
                        code: "session_isolated",
                        message: "isolated sessions cannot change workspace",
                    });
                }
                let running_jobs: i64 = tx.query_row(
                    "SELECT COUNT(*) FROM background_job WHERE session_id = ?1 AND status = 'running'",
                    [session.id],
                    |row| row.get(0),
                )?;
                if running_jobs > 0 {
                    return Err(KernelError::Rejected {
                        code: "workspace_busy",
                        message: "stop running background jobs before changing workspace",
                    });
                }
            }
            let workspace_str = new_workspace
                .as_deref()
                .map(|path| path.to_string_lossy().into_owned());
            let (active_branch, title_source): (String, String) = tx.query_row(
                "UPDATE session SET
                     title = COALESCE(?2, title),
                     title_source = CASE WHEN ?2 IS NULL THEN title_source ELSE 'user' END,
                     archived = COALESCE(?3, archived),
                     workspace_root = COALESCE(?4, workspace_root),
                     meta_rev = meta_rev + 1
                 WHERE id = ?1
                 RETURNING active_branch, title_source",
                params![session.id, title, update.archived, workspace_str],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?;
            let mut rows = summaries(self, tx, &summary_sql("WHERE id = ?1"), [session.id], &waiting)?;
            let summary = rows
                .pop()
                .map(|(_, summary)| summary)
                .ok_or_else(|| KernelError::NotFound(format!("session {uid}")))?;
            let addr = SessionAddr {
                session: uid.to_owned(),
                branch: active_branch,
            };
            let key = match (
                title.is_some(),
                update.archived.is_some(),
                new_workspace.is_some(),
            ) {
                (true, false, false) => "title",
                (false, true, false) => "archived",
                (false, false, true) => "workspace",
                _ => "meta",
            };
            let env = session_patch(
                tx,
                session.id,
                &addr,
                key,
                json!({
                    "title": summary.title,
                    "title_source": title_source,
                    "archived": summary.archived,
                    "workspace": summary.workspace,
                    "meta_rev": summary.meta_rev,
                }),
            )?;
            envs.push(env);
            if let Some(team_id) = team_id && update.archived == Some(true) {
                team::mail::refuse_in_tx(tx, team_id, session.id, &addr, team::mail::ARCHIVED, &mut envs)?;
                tx.execute("UPDATE member SET wait_for = NULL WHERE session_id = ?1", [session.id])?;
            }
            Ok((summary, envs, members))
        });
        let (mut summary, envs, members) = match written {
            Ok(result) => result,
            Err(err) => {
                for member in restored_copies.keys() {
                    let _ = self.remove_copy(member);
                }
                drop(admissions);
                if let Some((_, lead, _)) = archive_team.as_ref() {
                    self.wake_team(*lead);
                }
                return Err(err);
            }
        };
        self.emit(envs);
        if update.archived == Some(true) {
            self.stop_all_jobs_sync(uid);
            summary.running_jobs = 0;
            // The archive has committed. A worktree that stays only costs disk and the person
            // can still remove it.
            if archive_team.is_none()
                && let Ok(Some(workspace)) = self.reclaim_clean_worktree(uid)
            {
                summary.workspace = workspace;
            }
            self.cancel_session_reviews(uid);
            let mut cleanups = Ok(());
            for (member, isolated) in members {
                self.stop_all_jobs_sync(&member);
                self.cancel_session_reviews(&member);
                if isolated {
                    let result = self.remove_copy(&member);
                    cleanups = cleanups.and(result);
                }
            }
            cleanups?;
        }
        drop(admissions);
        if let (Some((_, lead, _)), Some(false)) = (&archive_team, update.archived) {
            self.wake_team(*lead);
        }
        summary.isolation = self.isolation_of(uid)?.map(|record| record.kind);
        Ok(summary)
    }

    /// The approval mode that decides the calls of a session: the one a person chose, else the
    /// launch mode, with sandbox auto read as ask on a host without an OS sandbox. `None` on a
    /// host without approval modes.
    pub(crate) fn approval_mode(&self, session: i64) -> Result<Option<PermissionMode>, KernelError> {
        Ok(self.approval_modes(session)?.0)
    }

    /// `mode` as this host runs it. Without an OS sandbox nothing confines a call that sandbox
    /// auto would let run, so it asks as `Ask` does.
    pub(crate) fn honest_mode(&self, mode: PermissionMode) -> PermissionMode {
        match mode {
            PermissionMode::SandboxAuto if !self.inner.registry.core_sandbox_available() => {
                PermissionMode::Ask
            }
            mode => mode,
        }
    }

    /// Resolves `<uid>` to the active branch of the session and `<uid>_<branch>` to that
    /// branch. A team session answers to its team, so no host resumes it alone.
    pub(crate) fn resolve_resume_target(&self, spec: &str) -> Result<ResumeTarget, KernelError> {
        let (uid, branch) = spec.split_once('_').map_or((spec, None), |(u, b)| (u, Some(b)));
        self.with_db(|conn| {
            let s = tree::session(conn, uid)?;
            let (active, team): (String, bool) = conn.query_row(
                "SELECT active_branch, EXISTS (SELECT 1 FROM member WHERE session_id = ?1)
                 FROM session WHERE id = ?1", [s.id], |r| Ok((r.get(0)?, r.get(1)?)))?;
            if team {
                return Err(KernelError::Invalid(format!("session {uid} belongs to a team")));
            }
            let addr = SessionAddr { session: uid.to_owned(), branch: branch.map_or(active, str::to_owned) };
            tree::branch(conn, s.id, &addr)?;
            let source = s.source_workspace.map(PathBuf::from);
            Ok(ResumeTarget { addr, workspace: PathBuf::from(s.workspace_root), source })
        })
    }

    /// The uid of the latest updated session outside a team that is not archived and works in
    /// `workspace` or in a worktree of it.
    pub(crate) fn latest_solo_session_in_workspace(&self, workspace: &Path) -> Result<Option<String>, KernelError> {
        self.with_db(|conn| Ok(conn.query_row(
            "SELECT uid FROM session s WHERE archived = 0 AND ?1 IN (workspace_root, source_workspace)
                 AND NOT EXISTS (SELECT 1 FROM member m WHERE m.session_id = s.id)
             ORDER BY COALESCE((SELECT MAX(updated_ms) FROM branch b WHERE b.session_id = s.id),
                 created_ms) DESC, id DESC LIMIT 1",
            [workspace.to_string_lossy()], |r| r.get(0)).optional()?))
    }

    /// The approval mode that decides the calls of a session, as `approval_mode`, and the mode
    /// it had before it entered plan mode, read on an existing database connection.
    pub(super) fn approval_modes_in(
        &self,
        conn: &Connection,
        session: i64,
    ) -> Result<(Option<PermissionMode>, Option<PermissionMode>), KernelError> {
        let (mode, before): (Option<String>, Option<String>) = conn.query_row(
            "SELECT permission_mode, pre_plan_mode FROM session WHERE id = ?1",
            [session],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        let honest = |mode: Option<PermissionMode>| mode.map(|mode| self.honest_mode(mode));
        Ok((
            honest(
                mode.as_deref()
                    .and_then(PermissionMode::parse)
                    .or(self.inner.permission_mode),
            ),
            honest(before.as_deref().and_then(PermissionMode::parse)),
        ))
    }

    /// The approval mode that decides the calls of a session, as `approval_mode`, and the mode
    /// it had before it entered plan mode.
    pub(crate) fn approval_modes(
        &self,
        session: i64,
    ) -> Result<(Option<PermissionMode>, Option<PermissionMode>), KernelError> {
        self.with_db(|conn| self.approval_modes_in(conn, session))
    }

    /// Switches the approval mode of a session. It governs every tool call the kernel decides
    /// after this commits, including later calls of a run that is active now. A call that
    /// already waits for a person keeps waiting. Only a host with the built-in approval guard
    /// has modes to switch. Entering plan mode keeps the mode it leaves, so a person can go back
    /// to it.
    pub fn set_permission_mode(
        &self,
        uid: &str,
        mode: PermissionMode,
    ) -> Result<PermissionMode, KernelError> {
        let Some(launch) = self.inner.permission_mode else {
            return Err(KernelError::Invalid(
                "this host has no approval modes to switch".into(),
            ));
        };
        if self.honest_mode(mode) != mode {
            return Err(KernelError::Invalid(
                "sandbox auto needs an OS sandbox and this host has none".into(),
            ));
        }
        let envs = self.write(|tx| {
            let session = super::tree::session(tx, uid)?;
            let (stored, before): (Option<String>, Option<String>) = tx.query_row(
                "SELECT permission_mode, pre_plan_mode FROM session WHERE id = ?1",
                [session.id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?;
            let current = self.honest_mode(
                stored
                    .as_deref()
                    .and_then(PermissionMode::parse)
                    .unwrap_or(launch),
            );
            let pre_plan = match (mode, current) {
                (PermissionMode::Plan, PermissionMode::Plan) => {
                    before.as_deref().and_then(PermissionMode::parse)
                }
                (PermissionMode::Plan, left) => Some(left),
                _ => None,
            };
            let active_branch: String = tx.query_row(
                "UPDATE session SET permission_mode = ?2, pre_plan_mode = ?3 WHERE id = ?1
                 RETURNING active_branch",
                params![session.id, mode.as_str(), pre_plan.map(PermissionMode::as_str)],
                |row| row.get(0),
            )?;
            let addr = SessionAddr {
                session: uid.to_owned(),
                branch: active_branch,
            };
            let mut value = json!({ "mode": mode });
            if let Some(before) = pre_plan {
                value["pre_plan_mode"] = json!(before);
            }
            let env = session_patch(tx, session.id, &addr, "permissions", value)?;
            Ok(vec![env])
        })?;
        self.emit(envs);
        Ok(mode)
    }
}

/// Isolated session workspaces live in this directory of the data directory, under the session
/// uid.
const WORKTREES: &str = "worktrees";

/// Saves the source from surviving worktrees made before sessions stored it.
pub(super) fn backfill_source_workspaces(
    conn: &mut Connection,
    data_dir: &Path,
) -> Result<(), KernelError> {
    let entries = match fs::read_dir(data_dir.join(WORKTREES)) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err.into()),
    };
    let mut records = Vec::new();
    for entry in entries {
        let entry = entry?;
        let uid = entry.file_name().to_string_lossy().into_owned();
        if !entry.file_type()?.is_dir() || uuid::Uuid::parse_str(&uid).is_err() {
            continue;
        }
        match workspace_git::record(&entry.path()) {
            Ok(Some(record)) => records.push((uid, record)),
            Ok(None) => {}
            Err(err) => eprintln!("vf-harness: could not read isolation for session {uid}: {err}"),
        }
    }
    if records.is_empty() {
        return Ok(());
    }
    super::db::write_tx(conn, |tx| {
        let mut update = tx.prepare_cached(
            "UPDATE session SET source_workspace = ?2
             WHERE uid = ?1 AND source_workspace IS NULL AND workspace_root = ?3",
        )?;
        for (uid, record) in records {
            update.execute(params![
                uid,
                record.source.to_string_lossy(),
                record.root.to_string_lossy(),
            ])?;
        }
        Ok(())
    })
}

/// Check for a live run while holding the same write lock as Prompt.
fn worktree_removal_state(conn: &Connection, uid: &str) -> Result<(bool, bool), KernelError> {
    conn.query_row(
        &format!(
            "SELECT s.archived, EXISTS (SELECT 1 FROM run r WHERE r.session_id = s.id AND r.{LIVE})
             FROM session s WHERE s.uid = ?1"
        ),
        [uid],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )
    .optional()?
    .ok_or_else(|| KernelError::NotFound(format!("session {uid}")))
}

fn remove_worktree_in_tx(
    tx: &Transaction<'_>,
    uid: &str,
    dir: &Path,
) -> Result<String, KernelError> {
    let workspace = tx.query_row(
        "UPDATE session SET workspace_root = COALESCE(source_workspace, workspace_root)
         WHERE uid = ?1 RETURNING workspace_root",
        [uid],
        |row| row.get(0),
    )?;
    workspace_git::remove(dir)?;
    Ok(workspace)
}

impl SessionKernel {
    pub(super) fn worktree_dir(&self, uid: &str) -> Result<PathBuf, KernelError> {
        uuid::Uuid::parse_str(uid)
            .map_err(|_| KernelError::Invalid("a worktree is named by a session uid".into()))?;
        Ok(self.data_dir()?.join(WORKTREES).join(uid))
    }

    /// The isolated workspace of session `uid`: its own worktree, else its team copy.
    pub(super) fn isolation_of(&self, uid: &str) -> Result<Option<Record>, KernelError> {
        if uuid::Uuid::parse_str(uid).is_err() {
            return Ok(None);
        }
        if let Some(record) = workspace_git::record(&self.worktree_dir(uid)?)? {
            return Ok(Some(record));
        }
        self.copy_record(uid)
    }

    fn workspace_of(&self, uid: &str) -> Result<String, KernelError> {
        self.with_db(|conn| {
            conn.query_row(
                "SELECT workspace_root FROM session WHERE uid = ?1",
                [uid],
                |row| row.get(0),
            )
            .optional()?
            .ok_or_else(|| KernelError::NotFound(format!("session {uid}")))
        })
    }

    /// Opens a session in an isolated copy of `cwd`: a detached Git worktree whose base commit
    /// holds `cwd` as it is, uncommitted changes included, or a plain copy outside Git. It holds
    /// the writer lease of `cwd` while it reads and never writes to `cwd`. The copy goes away
    /// when the session is archived with no change in it, or on `remove_session_worktree`.
    pub async fn open_isolated(
        &self,
        cwd: PathBuf,
        host: HostInjection,
    ) -> Result<SessionAddr, KernelError> {
        let source = self.validate_workspace(&cwd)?;
        let uid = uuid::Uuid::now_v7().to_string();
        let dir = self.worktree_dir(&uid)?;
        let lease = self.writer_lease(&source).await?;
        let made = tokio::task::spawn_blocking({
            let dir = dir.clone();
            move || workspace_git::isolate(&source, &dir)
        })
        .await
        .map_err(|err| KernelError::Invalid(format!("worktree task failed: {err}")))
        .flatten();
        drop(lease);
        let record = made?;
        match self
            .open_as(uid, record.root, Some(&record.source), host, None)
            .await
        {
            Ok((addr, _)) => Ok(addr),
            Err(err) => {
                let _ = workspace_git::remove(&dir);
                Err(err)
            }
        }
    }

    /// The isolated workspace session `uid` works in, its own or its team copy.
    pub fn session_worktree(&self, uid: &str) -> Result<WorktreeInfo, KernelError> {
        self.workspace_of(uid)?;
        self.isolation_of(uid)?
            .map(|record| record.info())
            .ok_or_else(|| KernelError::NotFound(format!("session {uid} has no worktree")))
    }

    /// Removes the own worktree of session `uid`, and for a Git worktree only its own entry in
    /// the repository. It fails while a run is active in the session. A team copy leaves with
    /// its member instead.
    pub fn remove_session_worktree(&self, uid: &str) -> Result<(), KernelError> {
        let dir = self.with_db(|conn| {
            let (_, busy) = worktree_removal_state(conn, uid)?;
            if busy {
                return Err(KernelError::Rejected {
                    code: "run_active",
                    message: "a run is active in this session",
                });
            }
            let dir = self.worktree_dir(uid)?;
            if workspace_git::record(&dir)?.is_none() {
                return Err(KernelError::NotFound(format!(
                    "session {uid} has no worktree"
                )));
            }
            Ok(dir)
        })?;
        self.stop_all_jobs_sync(uid);
        self.write(|tx| {
            let (_, busy) = worktree_removal_state(tx, uid)?;
            if busy {
                return Err(KernelError::Rejected {
                    code: "run_active",
                    message: "a run is active in this session",
                });
            }
            if workspace_git::record(&dir)?.is_none() {
                return Err(KernelError::NotFound(format!(
                    "session {uid} has no worktree"
                )));
            }
            remove_worktree_in_tx(tx, uid, &dir)?;
            Ok(())
        })?;
        self.cancel_session_reviews(uid);
        Ok(())
    }

    /// Applies the patch of the own isolated workspace of session `uid` to the workspace it was
    /// made from, under that workspace's writer lease, whole or not at all. A dry run only checks.
    pub async fn apply_session_worktree(
        &self,
        uid: &str,
        dry_run: bool,
    ) -> Result<ApplyPatchResult, KernelError> {
        self.workspace_of(uid)?;
        let dir = self.worktree_dir(uid)?;
        let record = workspace_git::record(&dir)?
            .ok_or_else(|| KernelError::NotFound(format!("session {uid} has no worktree")))?;
        self.apply_isolation_patch(dir, record.source, dry_run).await
    }
}

/// Maximum pre-revert file size captured into the single-slot in-memory undo buffer.
const DIFF_UNDO_MAX_BYTES: u64 = 4 * 1024 * 1024;
/// Lifetime of a single-slot in-memory diff undo snapshot.
const DIFF_UNDO_TTL: std::time::Duration = std::time::Duration::from_secs(60);

#[derive(Clone)]
pub(super) struct DiffUndoEntry {
    pub(super) undo_id: String,
    pub(super) created_at: std::time::Instant,
    pub(super) root: PathBuf,
    pub(super) rel: String,
    pub(super) pre_state: PreRevertState,
    pub(super) post_state: PostRevertDigest,
}

#[derive(Clone)]
pub(super) enum PreRevertState {
    Missing,
    File { bytes: Vec<u8>, mode: Option<u32> },
    Symlink(PathBuf),
}

#[derive(Clone, PartialEq, Eq)]
pub(super) enum PostRevertDigest {
    Missing,
    File([u8; 32]),
    Symlink(PathBuf),
}

fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn capture_post_digest(path: &Path) -> Result<PostRevertDigest, KernelError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            Ok(PostRevertDigest::Symlink(std::fs::read_link(path)?))
        }
        Ok(meta) if meta.is_file() => {
            let bytes = std::fs::read(path)?;
            Ok(PostRevertDigest::File(sha256_bytes(&bytes)))
        }
        Ok(_) => Err(KernelError::Rejected {
            code: "file_changed",
            message: "target path changed type on disk",
        }),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(PostRevertDigest::Missing),
        Err(err) => Err(err.into()),
    }
}

fn capture_pre_state(path: &Path) -> Result<Option<PreRevertState>, KernelError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            Ok(Some(PreRevertState::Symlink(std::fs::read_link(path)?)))
        }
        Ok(meta) if meta.is_file() => {
            #[cfg(unix)]
            let mode = {
                use std::os::unix::fs::PermissionsExt as _;
                Some(meta.permissions().mode())
            };
            #[cfg(not(unix))]
            let mode = None;
            let bytes = std::fs::read(path)?;
            Ok(Some(PreRevertState::File { bytes, mode }))
        }
        Ok(_) => Ok(None),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(Some(PreRevertState::Missing)),
        Err(err) => Err(err.into()),
    }
}

fn restore_pre_state(root: &Path, target: &Path, pre: &PreRevertState) -> Result<(), KernelError> {
    match pre {
        PreRevertState::Missing => {
            if std::fs::symlink_metadata(target).is_ok() {
                std::fs::remove_file(target)?;
            }
        }
        PreRevertState::Symlink(link_target) => {
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent)?;
            }
            if std::fs::symlink_metadata(target).is_ok() {
                std::fs::remove_file(target)?;
            }
            #[cfg(unix)]
            std::os::unix::fs::symlink(link_target, target)?;
            #[cfg(not(unix))]
            {
                let _ = link_target;
                return Err(KernelError::Unsupported(
                    "restoring a symbolic link needs a Unix host".to_owned(),
                ));
            }
        }
        PreRevertState::File { bytes, mode } => {
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let parent = target.parent().unwrap_or(root);
            let tmp = parent.join(format!(".vf-undo-{}.tmp", uuid::Uuid::new_v4()));
            let written = (|| -> Result<(), KernelError> {
                std::fs::write(&tmp, bytes)?;
                #[cfg(unix)]
                if let Some(bits) = mode {
                    use std::os::unix::fs::PermissionsExt as _;
                    std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(*bits))?;
                }
                #[cfg(not(unix))]
                let _ = mode;
                std::fs::rename(&tmp, target)?;
                Ok(())
            })();
            if written.is_err() {
                let _ = std::fs::remove_file(&tmp);
            }
            written?;
        }
    }
    Ok(())
}

impl SessionKernel {
    fn is_workspace_busy(&self, uid: &str, canonical_root: &Path) -> Result<bool, KernelError> {
        self.with_db(|conn| {
            if super::rollback::workspace_has_intent(conn, canonical_root)? {
                return Ok(true);
            }
            let root_str = canonical_root.to_string_lossy();
            let active: bool = conn.query_row(
                &format!(
                    "SELECT EXISTS (
                        SELECT 1 FROM run r
                        JOIN session s ON s.id = r.session_id
                        WHERE r.{LIVE} AND (s.uid = ?1 OR s.workspace_root = ?2)
                    )"
                ),
                rusqlite::params![uid, root_str.as_ref()],
                |row| row.get(0),
            )?;
            Ok(active)
        })
    }

    /// The changes in the workspace of session `uid`. A worktree of its own or of its team copy
    /// compares against its base, a plain copy compares against its `base` directory, and any
    /// other workspace compares against `HEAD`. A workspace outside Git with no copy baseline, or
    /// one that is gone, gives an empty view.
    pub fn session_diff(&self, uid: &str) -> Result<GitDiffView, KernelError> {
        let workspace = PathBuf::from(self.workspace_of(uid)?);
        let (mut view, root) = match self.isolation_of(uid)? {
            Some(record) if record.kind == IsolationKind::Copy => {
                let Some(base_dir) = record.base_dir() else {
                    return Ok(GitDiffView::default());
                };
                if !base_dir.is_dir() || !record.root.is_dir() {
                    return Ok(GitDiffView::default());
                }
                let view = workspace_git::copy_diff(&base_dir, &record.root)?;
                (view, record.root)
            }
            Some(record) if record.kind == IsolationKind::Worktree => {
                if !record.root.is_dir() {
                    return Ok(GitDiffView::default());
                }
                let view = workspace_git::workspace_diff(&record.root, record.base.as_deref())?;
                (view, record.root)
            }
            _ => {
                if !workspace.is_dir() {
                    return Ok(GitDiffView::default());
                }
                let view = workspace_git::workspace_diff(&workspace, None)?;
                (view, workspace)
            }
        };
        if let Ok(canon) = root.canonicalize() {
            view.workspace_busy = self.is_workspace_busy(uid, &canon)?;
        }
        Ok(view)
    }

    /// Atomically reverts one file or one hunk in the workspace of session `uid` under both the
    /// workspace writer lease and the target file write lock, rejecting active rollback intents.
    pub async fn revert_session_diff(
        &self,
        uid: &str,
        request: RevertDiffRequest,
    ) -> Result<RevertDiffResult, KernelError> {
        self.reap_peers()?;
        enum Target {
            Git { root: PathBuf, base: Option<String> },
            Copy { base_dir: PathBuf, root: PathBuf },
        }
        let workspace = PathBuf::from(self.workspace_of(uid)?);
        let target = match self.isolation_of(uid)? {
            Some(record) if record.kind == IsolationKind::Copy => {
                let base_dir = record.base_dir().ok_or_else(|| {
                    KernelError::Invalid("isolated copy has no baseline directory".to_owned())
                })?;
                if !base_dir.is_dir() || !record.root.is_dir() {
                    return Err(KernelError::NotFound(
                        "isolated copy workspace is missing".to_owned(),
                    ));
                }
                Target::Copy {
                    base_dir: base_dir.canonicalize()?,
                    root: record.root.canonicalize()?,
                }
            }
            Some(record) if record.kind == IsolationKind::Worktree => {
                if !record.root.is_dir() {
                    return Err(KernelError::NotFound("worktree is missing".to_owned()));
                }
                Target::Git {
                    root: record.root.canonicalize()?,
                    base: record.base,
                }
            }
            _ => {
                if !workspace.is_dir() {
                    return Err(KernelError::NotFound("workspace is missing".to_owned()));
                }
                Target::Git {
                    root: workspace.canonicalize()?,
                    base: None,
                }
            }
        };
        let root = match &target {
            Target::Git { root, .. } | Target::Copy { root, .. } => root.clone(),
        };
        let (rel, confirm_irreversible) = match &request {
            RevertDiffRequest::File {
                path,
                confirm_irreversible,
            }
            | RevertDiffRequest::Hunk {
                path,
                confirm_irreversible,
                ..
            } => (path.clone(), *confirm_irreversible),
        };
        let (canon_rel, full_target) = workspace_git::validate_revert_path(&root, &rel)?;
        let lease = self.writer_lease(&root).await?;
        let file_guard = self.lock_tool_write(&full_target).await?;
        let intent_root = root.clone();
        if self.with_db(|conn| super::rollback::workspace_has_intent(conn, &intent_root))? {
            return Err(KernelError::Rejected {
                code: "rollback_active",
                message: "a rollback is already in progress in this workspace",
            });
        }

        let canon_rel_task = canon_rel.clone();
        let full_target_task = full_target.clone();
        let outcome = tokio::task::spawn_blocking(
            move || -> Result<(bool, Option<(PreRevertState, PostRevertDigest)>, GitDiffView), KernelError> {
                let in_base = match &target {
                    Target::Git { root, base } => {
                        workspace_git::file_in_git_baseline(root, base.as_deref(), &canon_rel_task)?
                    }
                    Target::Copy { base_dir, .. } => {
                        std::fs::symlink_metadata(base_dir.join(&canon_rel_task)).is_ok()
                    }
                };
                let too_large = std::fs::symlink_metadata(&full_target_task)
                    .is_ok_and(|meta| meta.is_file() && meta.len() > DIFF_UNDO_MAX_BYTES);
                if too_large && !confirm_irreversible {
                    let diff = match &target {
                        Target::Git { root, base } => {
                            workspace_git::workspace_diff(root, base.as_deref())?
                        }
                        Target::Copy { base_dir, root } => {
                            workspace_git::copy_diff(base_dir, root)?
                        }
                    };
                    return Ok((false, None, diff));
                }
                let pre_state = if too_large {
                    None
                } else {
                    capture_pre_state(&full_target_task)?
                };
                match (&target, &request) {
                    (
                        Target::Git { root, .. } | Target::Copy { root, .. },
                        RevertDiffRequest::Hunk { hunk, .. },
                    ) => {
                        workspace_git::revert_hunk(root, &canon_rel_task, hunk, in_base)?;
                    }
                    (Target::Git { root, base }, RevertDiffRequest::File { .. }) => {
                        workspace_git::revert_file_git(root, base.as_deref(), &canon_rel_task)?;
                    }
                    (Target::Copy { base_dir, root }, RevertDiffRequest::File { .. }) => {
                        workspace_git::revert_file_copy(base_dir, root, &canon_rel_task)?;
                    }
                }
                let undo_pair = match pre_state {
                    Some(pre) => Some((pre, capture_post_digest(&full_target_task)?)),
                    None => None,
                };
                let diff = match target {
                    Target::Git { root, base } => {
                        workspace_git::workspace_diff(&root, base.as_deref())?
                    }
                    Target::Copy { base_dir, root } => workspace_git::copy_diff(&base_dir, &root)?,
                };
                Ok((true, undo_pair, diff))
            },
        )
        .await
        .map_err(|err| KernelError::Invalid(format!("revert task failed: {err}")))??;

        let (reverted, undo_pair, mut diff) = outcome;
        let undo_id = if reverted {
            let mut undos = super::lock(&self.inner.diff_undos);
            if let Some((pre_state, post_state)) = undo_pair {
                let id = uuid::Uuid::new_v4().to_string();
                undos.insert(
                    uid.to_owned(),
                    DiffUndoEntry {
                        undo_id: id.clone(),
                        created_at: std::time::Instant::now(),
                        root: root.clone(),
                        rel: canon_rel.clone(),
                        pre_state,
                        post_state,
                    },
                );
                Some(id)
            } else {
                undos.remove(uid);
                None
            }
        } else {
            None
        };
        drop(file_guard);
        drop(lease);
        diff.workspace_busy = self.is_workspace_busy(uid, &root)?;
        Ok(RevertDiffResult {
            reverted,
            path: canon_rel,
            needs_confirm: !reverted,
            undo_id,
            diff,
        })
    }

    /// Restores the single-slot in-memory snapshot captured before the last diff revert in
    /// session `uid`, refusing if expired or if the file changed on disk since the revert.
    pub async fn undo_session_diff_revert(
        &self,
        uid: &str,
        undo_id: &str,
    ) -> Result<RevertDiffResult, KernelError> {
        self.workspace_of(uid)?;
        let entry = {
            let mut undos = super::lock(&self.inner.diff_undos);
            match undos.get(uid) {
                Some(entry) if entry.created_at.elapsed() <= DIFF_UNDO_TTL && entry.undo_id == undo_id => {
                    entry.clone()
                }
                Some(entry) if entry.created_at.elapsed() > DIFF_UNDO_TTL => {
                    undos.remove(uid);
                    return Err(KernelError::Rejected {
                        code: "undo_expired",
                        message: "undo snapshot has expired",
                    });
                }
                _ => {
                    return Err(KernelError::Rejected {
                        code: "undo_expired",
                        message: "undo snapshot is missing or expired",
                    });
                }
            }
        };
        let (canon_rel, full_target) =
            workspace_git::validate_revert_path(&entry.root, &entry.rel)?;
        let lease = self.writer_lease(&entry.root).await?;
        let file_guard = self.lock_tool_write(&full_target).await?;
        if self.with_db(|conn| super::rollback::workspace_has_intent(conn, &entry.root))? {
            return Err(KernelError::Rejected {
                code: "rollback_active",
                message: "a rollback is already in progress in this workspace",
            });
        }
        let root_for_restore = entry.root.clone();
        let target_for_restore = full_target.clone();
        let pre_state = entry.pre_state.clone();
        let expected_post = entry.post_state.clone();
        tokio::task::spawn_blocking(move || -> Result<(), KernelError> {
            let current = capture_post_digest(&target_for_restore)?;
            if current != expected_post {
                return Err(KernelError::Rejected {
                    code: "file_changed",
                    message: "file changed on disk after revert",
                });
            }
            restore_pre_state(&root_for_restore, &target_for_restore, &pre_state)
        })
        .await
        .map_err(|err| KernelError::Invalid(format!("undo revert task failed: {err}")))??;

        {
            let mut undos = super::lock(&self.inner.diff_undos);
            if undos.get(uid).is_some_and(|e| e.undo_id == undo_id) {
                undos.remove(uid);
            }
        }
        drop(file_guard);
        drop(lease);
        let diff = self.session_diff(uid)?;
        Ok(RevertDiffResult {
            reverted: true,
            path: canon_rel,
            needs_confirm: false,
            undo_id: None,
            diff,
        })
    }

    /// Removes the own Git worktree of `uid` when nothing in it differs from its base.
    fn reclaim_clean_worktree(&self, uid: &str) -> Result<Option<String>, KernelError> {
        let Ok(dir) = self.worktree_dir(uid) else {
            return Ok(None);
        };
        let eligible = self.with_db(|conn| {
            let (archived, busy) = worktree_removal_state(conn, uid)?;
            if !archived || busy {
                return Ok(false);
            }
            let Some(record) = workspace_git::record(&dir)? else {
                return Ok(false);
            };
            if record.kind != IsolationKind::Worktree {
                return Ok(false);
            }
            let clean = workspace_git::changed_files(&record.root, record.base.as_deref())?
                .is_some_and(|files| files.is_empty());
            Ok(clean)
        })?;
        if !eligible {
            return Ok(None);
        }
        self.stop_all_jobs_sync(uid);
        self.write(|tx| {
            let (archived, busy) = worktree_removal_state(tx, uid)?;
            if !archived || busy {
                return Ok(None);
            }
            let Some(record) = workspace_git::record(&dir)? else {
                return Ok(None);
            };
            if record.kind != IsolationKind::Worktree {
                return Ok(None);
            }
            let clean = workspace_git::changed_files(&record.root, record.base.as_deref())?
                .is_some_and(|files| files.is_empty());
            if !clean {
                return Ok(None);
            }
            remove_worktree_in_tx(tx, uid, &dir).map(Some)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn excerpts_collapse_whitespace_and_keep_the_start() {
        assert_eq!(excerpt("  fix\n the   build "), "fix the build");
        let long = "word ".repeat(100);
        assert_eq!(excerpt(&long).chars().count(), EXCERPT_CHARS);
        assert!(checked_title(" Release notes ").is_ok_and(|title| title == "Release notes"));
        for bad in ["", "   ", "a\nb", &"x".repeat(MAX_TITLE_CHARS + 1)] {
            assert!(checked_title(bad).is_err(), "{bad:?}");
        }
        assert_eq!(parse_cursor(&cursor(12, 3)).unwrap(), (12, 3));
        assert!(parse_cursor("12").is_err());
    }

    fn node(id: i64, kind: NodeKind, body: &str, meta: Option<serde_json::Value>) -> Node {
        Node {
            id,
            session_uid: "s".to_owned(),
            parent_id: (id > 1).then_some(id - 1),
            gen_id: None,
            kind,
            call_node_id: None,
            call_id: None,
            body: body.to_owned(),
            body_bytes: None,
            body_truncated: false,
            meta,
            blobs: Vec::new(),
            created_ms: 0,
        }
    }

    #[test]
    fn title_input_keeps_three_visible_turns() {
        let long = "x".repeat(TITLE_PART_CHARS + 50);
        let path = vec![
            node(1, NodeKind::System, "host section with a key", None),
            node(2, NodeKind::User, " Plan the trip ", None),
            node(3, NodeKind::Reasoning, "private thinking", None),
            node(4, NodeKind::Assistant, "Here is a plan", None),
            node(
                5,
                NodeKind::ToolCall,
                "{}",
                Some(json!({ "tool": "read", "args": { "path": "notes" } })),
            ),
            node(6, NodeKind::ToolResult, "tool output", None),
            node(
                7,
                NodeKind::User,
                "and hotels",
                Some(json!({ "steered": true })),
            ),
            node(8, NodeKind::Assistant, "Hotels too", None),
            node(9, NodeKind::User, &long, None),
            node(10, NodeKind::Assistant, "Done", None),
            node(11, NodeKind::User, "Third", None),
            node(12, NodeKind::User, "Fourth stays out", None),
            node(13, NodeKind::Assistant, "Late answer", None),
        ];
        let input = title_input(&path, None);
        let pairs: Vec<(&str, &str)> = input
            .turns
            .iter()
            .map(|turn| (turn.question.as_str(), turn.answer.as_str()))
            .collect();
        let clipped = "x".repeat(TITLE_PART_CHARS);
        assert_eq!(
            pairs,
            [
                ("Plan the trip", "Here is a plan\nHotels too"),
                (clipped.as_str(), "Done"),
                ("Third", ""),
            ]
        );

        // A team lead shows the person only committed `send(to="user")` calls.
        let send = |id, to: &str, body: &str| {
            node(
                id,
                NodeKind::ToolCall,
                "{}",
                Some(json!({ "tool": "send", "args": { "to": to, "body": body } })),
            )
        };
        let path = vec![
            node(1, NodeKind::User, "Ship the release", None),
            node(2, NodeKind::Assistant, "thinking aloud", None),
            send(3, "everyone", "split the work"),
            send(4, "user", "On it"),
            send(5, "user", "Failed send"),
        ];
        let mut sent = HashMap::new();
        sent.insert(4, "On it".to_owned());
        assert_eq!(
            title_input(&path, Some(&sent)).turns,
            [TitleTurn {
                question: "Ship the release".to_owned(),
                answer: "On it".to_owned(),
            }]
        );
    }

    #[test]
    fn clean_title_keeps_one_plain_line() {
        for (raw, expected) in [
            ("Trip plan", Some("Trip plan")),
            ("  \n# Title: \"Trip   plan.\"\nmore", Some("Trip plan")),
            ("**Release notes**", Some("Release notes")),
            ("title: `Budget`", Some("Budget")),
            ("Ratio: 3 to 1", Some("Ratio: 3 to 1")),
            ("\u{201c}Quoted\u{201d}", Some("Quoted")),
            ("   \n  ", None),
            ("\"\"", None),
        ] {
            assert_eq!(clean_title(raw).as_deref(), expected, "{raw:?}");
        }
        let long = "word ".repeat(40);
        assert_eq!(
            clean_title(&long).unwrap().chars().count(),
            GENERATED_TITLE_CHARS - 1
        );
    }

    #[test]
    fn committed_user_sends_excludes_failed_execs() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(super::super::db::SCHEMA).unwrap();
        conn.execute(
            "INSERT INTO session (id, uid, workspace_root, created_ms) VALUES (1, 's1', '/w', 1)",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO run (id, session_id, branch_id, owner, epoch, status, updated_ms, lock_protocol)
             VALUES (1, 1, 'main', 'test', 1, 'done', 1, ?1)",
            [super::super::db::WRITE_LOCK_PROTOCOL],
        )
        .unwrap();
        for (id, body) in [(10, "done"), (11, "failed"), (12, "denied")] {
            conn.execute(
                "INSERT INTO node (id, session_id, kind, body, created_ms)
                 VALUES (?1, 1, 'tool_call', '{}', 1)",
                [id],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO exec (call_node_id, run_id, class, state, lock_protocol)
                 VALUES (?1, 1, 'read', ?2, ?3)",
                params![id, body, super::super::db::WRITE_LOCK_PROTOCOL],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO message (sender_scope, op, source_node, target, body, needs_reply, created_ms)
                 VALUES ('call', ?1, ?2, 'user', ?3, 0, 1)",
                params![id.to_string(), id, format!("msg-{body}")],
            )
            .unwrap();
        }
        let sent = committed_user_sends(&conn, 1).unwrap();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent.get(&10).map(String::as_str), Some("msg-done"));
        assert!(!sent.contains_key(&11));
        assert!(!sent.contains_key(&12));
    }
}
