//! Kernel execution of cross-session tools (`session_list`, `session_read`, `session_send`,
//! `session_archive`).

use std::path::{Path, PathBuf};

use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};
use vf_harness_proto::ext::SandboxMode;
use vf_harness_proto::session::SessionStatus;
use vf_harness_proto::tree::{NodeKind, SessionAddr};
use vf_harness_proto::workspace::IsolationKind;

use super::driver::RunStart;
use super::sessions;
use super::{
    BRANCH_SUMMARY_TURN_KEY, KernelError, SessionKernel, active_run, db, layout, lock, team, tree,
    workspace_git,
};
use crate::builtin::guard::PermissionMode;
use crate::builtin::session::{
    SESSION_ARCHIVE, SESSION_LIST, SESSION_READ, SESSION_SEND, SessionArchiveArgs, SessionListArgs,
    SessionListStatus, SessionReadArgs, SessionSendArgs,
};
use crate::ext::ToolOutput;

/// Maximum byte length of `session_read` JSON output (24 KiB).
const MAX_SESSION_READ_BYTES: usize = 24 * 1024;
const BODY_TRUNCATED_SUFFIX: &str = "... [truncated]";
/// Maximum cross-session send hops since the last direct human input.
pub(super) const MAX_SESSION_SEND_HOPS: u64 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum AuthorityTier {
    ReadOnly = 0,
    HumanAsk = 1,
    WorkspaceConfined = 2,
    FullHost = 3,
}

fn effective_workspace(row: &tree::SessionRow) -> Option<PathBuf> {
    let raw = row
        .source_workspace
        .as_deref()
        .unwrap_or(row.workspace_root.as_str());
    std::fs::canonicalize(Path::new(raw)).ok()
}

fn sanitize_attr(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '\r' | '\n' => out.push(' '),
            other => out.push(other),
        }
    }
    out
}

fn sanitize_inline_text(raw: &str) -> String {
    raw.chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn mode_tier(mode: Option<PermissionMode>) -> AuthorityTier {
    match mode {
        Some(PermissionMode::Plan) => AuthorityTier::ReadOnly,
        Some(PermissionMode::Ask) => AuthorityTier::HumanAsk,
        Some(PermissionMode::SandboxAuto) => AuthorityTier::WorkspaceConfined,
        Some(PermissionMode::FullAccess) | None => AuthorityTier::FullHost,
    }
}

pub(super) fn check_cross_team_send_escalation(
    conn: &Connection,
    own_lead_id: i64,
    target_lead_id: i64,
) -> Result<Option<&'static str>, KernelError> {
    let Some(own_policy) = team::run_policy(conn, own_lead_id)? else {
        return Ok(None);
    };
    match own_policy.access {
        SandboxMode::ReadOnly => Ok(Some("a read-only team cannot send to another team")),
        SandboxMode::DangerFullAccess => Ok(None),
        SandboxMode::WorkspaceWrite => {
            let own_uid: String = conn.query_row(
                "SELECT uid FROM session WHERE id = ?1",
                [own_lead_id],
                |row| row.get(0),
            )?;
            let target_uid: String = conn.query_row(
                "SELECT uid FROM session WHERE id = ?1",
                [target_lead_id],
                |row| row.get(0),
            )?;
            let own_row = tree::session(conn, &own_uid)?;
            let target_row = tree::session(conn, &target_uid)?;
            let own_ws = effective_workspace(&own_row);
            let target_ws = effective_workspace(&target_row);
            if own_ws.is_none() || own_ws != target_ws {
                return Ok(Some(
                    "a workspace-write team cannot send to a team in another workspace",
                ));
            }
            if team::run_policy(conn, target_lead_id)?
                .is_some_and(|preset| preset.access == SandboxMode::DangerFullAccess)
            {
                return Ok(Some(
                    "a workspace-write team cannot send to a team with higher permissions",
                ));
            }
            Ok(None)
        }
    }
}

fn recoverable_tool_error(err: KernelError) -> Result<ToolOutput, KernelError> {
    match err {
        KernelError::Db(db_err) => Err(KernelError::Db(db_err)),
        other => Ok(ToolOutput::error(other.to_string())),
    }
}

fn run_owner(conn: &Connection, run_id: i64) -> Result<Option<String>, KernelError> {
    Ok(conn
        .query_row("SELECT owner FROM run WHERE id = ?1", [run_id], |row| {
            row.get(0)
        })
        .optional()?)
}

fn is_external_team_or_session(
    conn: &Connection,
    session_id: i64,
    from_uid: &str,
) -> Result<bool, KernelError> {
    let my_team = team::member_for(conn, session_id)?;
    let Some(from_session) = tree::session(conn, from_uid).ok() else {
        return Ok(true);
    };
    let from_team = team::member_for(conn, from_session.id)?;
    Ok(my_team.is_none() || my_team != from_team)
}

/// Counts the maximum inbound cross-session hop since the last direct human input on `tail`.
pub(super) fn caller_send_hop(
    conn: &Connection,
    session_uid: &str,
    session_id: i64,
    tail: Option<i64>,
) -> Result<u64, KernelError> {
    let path = tree::path(conn, session_uid, tail)?;
    let mut max_hop = 0_u64;
    for node in path.iter().rev() {
        if let Some(h) = node
            .meta
            .as_ref()
            .and_then(|m| m.get("hop"))
            .and_then(Value::as_u64)
        {
            max_hop = max_hop.max(h);
            continue;
        }
        if node.kind == NodeKind::Inject
            && let Some(from) = node
                .meta
                .as_ref()
                .and_then(|m| m.get("from"))
                .and_then(Value::as_str)
            && is_external_team_or_session(conn, session_id, from)?
        {
            max_hop = max_hop.max(1);
            continue;
        }
        let is_direct_human = node.kind == NodeKind::User
            && node
                .meta
                .as_ref()
                .is_none_or(|m| m.get("job_wake").is_none() && m.get("from_session").is_none());
        if is_direct_human {
            break;
        }
    }
    Ok(max_hop)
}

pub(super) fn caller_send_hop_for_session(
    conn: &Connection,
    session_id: i64,
) -> Result<u64, KernelError> {
    let (uid, active_branch): (String, String) = conn.query_row(
        "SELECT uid, active_branch FROM session WHERE id = ?1",
        [session_id],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    let head: Option<i64> = conn
        .query_row(
            "SELECT head_node_id FROM branch WHERE session_id = ?1 AND id = ?2",
            params![session_id, active_branch],
            |row| row.get(0),
        )
        .optional()?
        .flatten();
    caller_send_hop(conn, &uid, session_id, head)
}

fn encode_bounded_read(
    mut base: Value,
    list_key: &str,
    body_key: &str,
    mut items: Vec<Value>,
    max_bytes: usize,
) -> String {
    let build = |base: &Value, items: &[Value], truncated: bool| -> String {
        let mut obj = base.clone();
        obj[list_key] = Value::Array(items.to_vec());
        obj["truncated"] = Value::Bool(truncated);
        obj.to_string()
    };

    let full = build(&base, &items, false);
    if full.len() <= max_bytes {
        return full;
    }

    // Drop oldest turns/posts from the front so the newest context stays intact.
    while items.len() > 1 {
        items.remove(0);
        let candidate = build(&base, &items, true);
        if candidate.len() <= max_bytes {
            return candidate;
        }
    }

    // If a single newest item still exceeds the budget, truncate its text field at a UTF-8
    // character boundary using binary search so JSON escaping never overflows `max_bytes`.
    if let Some(item) = items.first_mut()
        && let Some(raw) = item
            .get(body_key)
            .and_then(Value::as_str)
            .map(str::to_owned)
    {
        let mut low = 0usize;
        let mut high = raw.len();
        let mut best: Option<String> = None;
        while low <= high {
            let mid = low + (high - low) / 2;
            let end = raw.floor_char_boundary(mid);
            let shortened = format!("{}{BODY_TRUNCATED_SUFFIX}", &raw[..end]);
            item[body_key] = Value::String(shortened);
            let candidate = build(&base, std::slice::from_ref(item), true);
            if candidate.len() <= max_bytes {
                best = Some(candidate);
                if mid == raw.len() {
                    break;
                }
                low = mid + 1;
            } else if mid == 0 {
                break;
            } else {
                high = mid - 1;
            }
        }
        if let Some(encoded) = best {
            return encoded;
        }
    }

    base[list_key] = Value::Array(Vec::new());
    base["truncated"] = Value::Bool(true);
    base.to_string()
}

fn status_str(status: SessionStatus) -> &'static str {
    match status {
        SessionStatus::Idle => "idle",
        SessionStatus::Running => "running",
        SessionStatus::AsksYou => "asks_you",
        SessionStatus::Failed => "failed",
    }
}

fn turn_count_for_session(
    conn: &Connection,
    session_id: i64,
    active_branch: &str,
    team_id: Option<i64>,
) -> Result<u64, KernelError> {
    if let Some(team_id) = team_id {
        let count: i64 = conn.query_row(
            &format!("SELECT COUNT(*) FROM ({})", sessions::MAIN_POSTS),
            [team_id],
            |row| row.get(0),
        )?;
        return Ok(count.max(0) as u64);
    }
    let head: Option<i64> = conn
        .query_row(
            "SELECT head_node_id FROM branch WHERE session_id = ?1 AND id = ?2",
            params![session_id, active_branch],
            |row| row.get(0),
        )
        .optional()?
        .flatten();
    let Some(head) = head else {
        return Ok(0);
    };
    let count: i64 = conn.query_row(
        "WITH RECURSIVE up(id, parent_id, kind, meta_json) AS (
             SELECT id, parent_id, kind, meta_json FROM node WHERE id = ?1
             UNION ALL
             SELECT n.id, n.parent_id, n.kind, n.meta_json FROM node n
             JOIN up ON n.id = up.parent_id
         )
         SELECT COUNT(*) FROM up
         WHERE kind = 'user'
           AND COALESCE(json_extract(meta_json, '$.steered'), 0) = 0
           AND json_extract(meta_json, '$.job_wake') IS NULL",
        [head],
        |row| row.get(0),
    )?;
    Ok(count.max(0) as u64)
}

fn same_workspace(candidate: &str, filter: &str) -> bool {
    if candidate == filter {
        return true;
    }
    match (
        layout::normalized_workspace(Path::new(candidate)),
        layout::normalized_workspace(Path::new(filter)),
    ) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

impl SessionKernel {
    pub(super) fn run_session_tool(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        call_node: i64,
        tool: &str,
        args: &Value,
    ) -> Result<ToolOutput, KernelError> {
        match tool {
            SESSION_LIST => self.tool_session_list(addr, start, args),
            SESSION_READ => self.tool_session_read(start, args),
            SESSION_SEND => match self.tool_session_send(addr, start, call_node, args) {
                Ok(out) => Ok(out),
                Err(err) => recoverable_tool_error(err),
            },
            SESSION_ARCHIVE => match self.tool_session_archive(start, args) {
                Ok(out) => Ok(out),
                Err(err) => recoverable_tool_error(err),
            },
            _ => Ok(ToolOutput::error(format!("unknown session tool {tool}"))),
        }
    }

    fn authority_tier(
        &self,
        conn: &Connection,
        session_id: i64,
    ) -> Result<AuthorityTier, KernelError> {
        if let Some(preset) = team::run_policy(conn, session_id)? {
            return Ok(match preset.access {
                SandboxMode::ReadOnly => AuthorityTier::ReadOnly,
                SandboxMode::WorkspaceWrite => AuthorityTier::WorkspaceConfined,
                SandboxMode::DangerFullAccess => AuthorityTier::FullHost,
            });
        }
        let (current, pre_plan) = self.approval_modes_in(conn, session_id)?;
        let current_tier = mode_tier(current);
        let pre_plan_tier = pre_plan.map_or(AuthorityTier::ReadOnly, |m| mode_tier(Some(m)));
        Ok(current_tier.max(pre_plan_tier))
    }

    fn target_has_elevated_approvals(&self, target_uid: &str, target_ws: Option<&Path>) -> bool {
        lock(&self.inner.session_approvals)
            .get(target_uid)
            .is_some_and(|approvals| match target_ws {
                Some(ws) => approvals.has_elevated_grant(ws),
                None => !approvals.rules().is_empty(),
            })
    }

    /// Checks non-escalation rules for a `WorkspaceWrite` team lead.
    pub(super) fn check_non_escalation(
        &self,
        conn: &Connection,
        caller_id: i64,
        target: &tree::SessionRow,
        target_uid: &str,
    ) -> Result<Option<&'static str>, KernelError> {
        let caller_team = team::member_for(conn, caller_id)?;
        let caller_tier = self.authority_tier(conn, caller_id)?;
        if caller_team.is_none() || caller_tier != AuthorityTier::WorkspaceConfined {
            return Ok(None);
        }
        let caller_uid: String = conn.query_row(
            "SELECT uid FROM session WHERE id = ?1",
            [caller_id],
            |row| row.get(0),
        )?;
        let caller = tree::session(conn, &caller_uid)?;
        let caller_ws = effective_workspace(&caller);
        let target_ws = effective_workspace(target);
        let ws_eq = caller_ws.is_some() && caller_ws == target_ws;
        if !ws_eq {
            return Ok(Some(
                "a workspace-write team lead cannot target a session in another workspace",
            ));
        }
        let target_tier = self.authority_tier(conn, target.id)?;
        if target_tier > caller_tier {
            return Ok(Some(
                "a workspace-write team lead cannot target a session with higher permissions",
            ));
        }
        if self.target_has_elevated_approvals(target_uid, target_ws.as_deref()) {
            return Ok(Some(
                "a workspace-write team lead cannot target a session with elevated session approvals",
            ));
        }
        Ok(None)
    }

    /// Highlights cross-workspace or higher-permission targets on solo approval cards.
    pub(super) fn session_approval_reason(
        &self,
        conn: &Connection,
        caller_id: i64,
        args: &Value,
    ) -> Result<Option<String>, KernelError> {
        let Some(target_uid) = args
            .get("session")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Ok(None);
        };
        let Ok(target) = tree::session(conn, target_uid) else {
            return Ok(None);
        };
        let caller_uid: String = conn.query_row(
            "SELECT uid FROM session WHERE id = ?1",
            [caller_id],
            |row| row.get(0),
        )?;
        let caller = tree::session(conn, &caller_uid)?;
        let caller_ws = effective_workspace(&caller);
        let target_ws = effective_workspace(&target);
        if caller_ws.is_none() || caller_ws != target_ws {
            return Ok(Some("Target session is in another workspace".to_owned()));
        }
        let caller_tier = self.authority_tier(conn, caller_id)?;
        let target_tier = self.authority_tier(conn, target.id)?;
        if target_tier > caller_tier
            || self.target_has_elevated_approvals(target_uid, target_ws.as_deref())
        {
            return Ok(Some("Target session has higher permissions".to_owned()));
        }
        Ok(None)
    }

    fn tool_session_list(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        args: &Value,
    ) -> Result<ToolOutput, KernelError> {
        let parsed = match SessionListArgs::parse(args) {
            Ok(parsed) => parsed,
            Err(err) => return Ok(ToolOutput::error(err)),
        };
        let after = match parsed.after.as_deref() {
            Some(raw) => match sessions::parse_cursor(raw) {
                Ok(cursor) => Some(cursor),
                Err(err) => return Ok(ToolOutput::error(err.to_string())),
            },
            None => None,
        };
        let waiting = self.sandbox_waiting_runs();
        self.with_db(|conn| {
            let workspace_filter = match parsed.workspace.as_deref() {
                Some(".") => {
                    let root: String = conn.query_row(
                        "SELECT workspace_root FROM session WHERE id = ?1",
                        [start.session_id],
                        |row| row.get(0),
                    )?;
                    Some(root)
                }
                Some(raw) => Some(raw.to_owned()),
                None => None,
            };
            let status_clause = match parsed.status {
                SessionListStatus::Active => "WHERE archived = 0",
                SessionListStatus::Archived => "WHERE archived = 1",
                SessionListStatus::All => "",
            };
            let sql = sessions::summary_sql(&format!(
                "{status_clause} ORDER BY updated_ms DESC, id DESC"
            ));
            let all_rows = sessions::summaries(self, conn, &sql, [], &waiting)?;
            let filtered: Vec<_> = all_rows
                .into_iter()
                .filter(|(_, summary)| match &workspace_filter {
                    Some(filter) => {
                        same_workspace(&summary.workspace, filter)
                            || summary
                                .source_workspace
                                .as_deref()
                                .is_some_and(|src| same_workspace(src, filter))
                    }
                    None => true,
                })
                .collect();
            let total_count = filtered.len();
            let paged: Vec<_> = filtered
                .into_iter()
                .filter(|(id, summary)| match after {
                    Some((after_ms, after_id)) => {
                        summary.updated_ms < after_ms
                            || (summary.updated_ms == after_ms && *id < after_id)
                    }
                    None => true,
                })
                .collect();
            let has_more = paged.len() > parsed.limit;
            let page_rows = &paged[..paged.len().min(parsed.limit)];
            let next = if has_more {
                page_rows
                    .last()
                    .map(|(id, summary)| sessions::cursor(summary.updated_ms, *id))
            } else {
                None
            };
            let mut items = Vec::with_capacity(page_rows.len());
            for (id, summary) in page_rows {
                let active_branch: String = conn.query_row(
                    "SELECT active_branch FROM session WHERE id = ?1",
                    [id],
                    |row| row.get(0),
                )?;
                let turn_count = turn_count_for_session(
                    conn,
                    *id,
                    &active_branch,
                    summary.team.as_ref().map(|t| t.id),
                )?;
                let mut item = json!({
                    "session": summary.uid,
                    "title": summary.title,
                    "workspace": summary.workspace,
                    "kind": if summary.team.is_some() { "team" } else { "single" },
                    "status": status_str(summary.status),
                    "archived": summary.archived,
                    "is_current": summary.uid == addr.session,
                    "updated_ms": summary.updated_ms,
                    "turn_count": turn_count,
                    "preview": summary.preview,
                });
                if let Some(team) = &summary.team {
                    item["team"] = json!({
                        "team_id": team.id,
                        "member_count": team.members,
                        "running_count": team.running_members,
                    });
                }
                items.push(item);
            }
            let mut body = json!({
                "total_count": total_count,
                "sessions": items,
            });
            if let Some(next) = next {
                body["next"] = json!(next);
            }
            Ok(ToolOutput::ok(body.to_string()))
        })
    }

    fn tool_session_read(&self, start: &RunStart, args: &Value) -> Result<ToolOutput, KernelError> {
        let parsed = match SessionReadArgs::parse(args) {
            Ok(parsed) => parsed,
            Err(err) => return Ok(ToolOutput::error(err)),
        };
        let waiting = self.sandbox_waiting_runs();
        self.with_db(|conn| {
            let (target, target_uid) = match tree::session(conn, &parsed.session) {
                Ok(session) => (session, parsed.session.clone()),
                Err(KernelError::NotFound(_)) => {
                    let resolved = if team::leads(conn, start.session_id)?
                        && let Some(team_id) = team::member_for(conn, start.session_id)?
                    {
                        conn.query_row(
                            "SELECT s.uid FROM member m JOIN session s ON s.id = m.session_id
                             WHERE m.team_id = ?1 AND m.started_by IS NOT NULL
                               AND s.title = ?2 COLLATE NOCASE
                             ORDER BY (m.status = 'active') DESC, m.session_id LIMIT 1",
                            params![team_id, parsed.session.trim()],
                            |row| row.get::<_, String>(0),
                        )
                        .optional()?
                    } else {
                        None
                    };
                    let Some(uid) = resolved else {
                        return Ok(ToolOutput::error(format!(
                            "session {} not found",
                            parsed.session
                        )));
                    };
                    (tree::session(conn, &uid)?, uid)
                }
                Err(err) => return Err(err),
            };
            let target_uid = target_uid.as_str();
            let (target_title, target_active_branch): (String, String) = conn.query_row(
                "SELECT title, active_branch FROM session WHERE id = ?1",
                [target.id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?;
            let target_team = team::member_for(conn, target.id)?;
            let target_leads = team::leads(conn, target.id)?;
            if let Some(team_id) = target_team
                && !target_leads
            {
                let (lead_id, lead_uid): (i64, String) = conn.query_row(
                    "SELECT t.lead_session_id, s.uid FROM team t JOIN session s ON s.id = t.lead_session_id WHERE t.id = ?1",
                    [team_id],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )?;
                if start.session_id != lead_id {
                    return Ok(ToolOutput::error(format!(
                        "cannot read subordinate team worker {target_uid}. Read its team lead {lead_uid} instead"
                    )));
                }
            }
            if let Some(team_id) = target_team
                && target_leads
            {
                let mut rows = sessions::summaries(
                    self,
                    conn,
                    &sessions::summary_sql("WHERE id = ?1"),
                    [target.id],
                    &waiting,
                )?;
                let summary = rows.pop().map(|(_, summary)| summary);
                let mut members_stmt = conn.prepare_cached(
                    "SELECT s.uid, CASE WHEN m.started_by IS NULL THEN 'lead' ELSE s.title END,
                            p.role, m.status
                     FROM member m
                     JOIN session s ON s.id = m.session_id
                     LEFT JOIN team_member_profile p ON p.session_id = m.session_id
                     WHERE m.team_id = ?1
                     ORDER BY m.started_by IS NOT NULL, s.id",
                )?;
                let members: Vec<Value> = members_stmt
                    .query_map([team_id], |row| {
                        Ok(json!({
                            "session": row.get::<_, String>(0)?,
                            "name": row.get::<_, String>(1)?,
                            "role": row.get::<_, Option<String>>(2)?,
                            "status": row.get::<_, String>(3)?,
                        }))
                    })?
                    .collect::<rusqlite::Result<_>>()?;
                let mut posts_stmt = conn.prepare_cached(
                    "SELECT m.id, m.body, COALESCE(s.uid, 'user'),
                            CASE WHEN m.source_node IS NULL THEN 'user'
                                 WHEN mem.started_by IS NULL THEN 'lead'
                                 ELSE s.title END
                     FROM message m
                     LEFT JOIN node n ON n.id = m.source_node
                     LEFT JOIN session s ON s.id = n.session_id
                     LEFT JOIN member mem ON mem.session_id = s.id
                     WHERE ((m.target = 'user' AND EXISTS (SELECT 1 FROM member x
                             WHERE x.session_id = n.session_id AND x.team_id = ?1))
                         OR (m.source_node IS NULL AND EXISTS (SELECT 1 FROM delivery d JOIN member x
                             ON x.session_id = d.recipient WHERE d.message_id = m.id AND x.team_id = ?1)))
                     ORDER BY m.id DESC LIMIT ?2",
                )?;
                let mut posts: Vec<Value> = posts_stmt
                    .query_map(params![team_id, parsed.limit as i64], |row| {
                        Ok(json!({
                            "id": row.get::<_, i64>(0)?,
                            "from": row.get::<_, String>(2)?,
                            "from_name": row.get::<_, String>(3)?,
                            "body": row.get::<_, String>(1)?,
                        }))
                    })?
                    .collect::<rusqlite::Result<_>>()?;
                posts.reverse();
                let base = json!({
                    "session": target_uid,
                    "title": summary.as_ref().map_or(target_title.as_str(), |s| s.title.as_str()),
                    "workspace": target.workspace_root,
                    "kind": "team",
                    "status": summary.as_ref().map_or("idle", |s| status_str(s.status)),
                    "archived": target.archived,
                    "team_id": team_id,
                    "members": members,
                });
                return Ok(ToolOutput::ok(encode_bounded_read(
                    base,
                    "posts",
                    "body",
                    posts,
                    MAX_SESSION_READ_BYTES,
                )));
            }
            let head: Option<i64> = conn
                .query_row(
                    "SELECT head_node_id FROM branch WHERE session_id = ?1 AND id = ?2",
                    params![target.id, target_active_branch],
                    |row| row.get(0),
                )
                .optional()?
                .flatten();
            let nodes = tree::path(conn, target_uid, head)?;
            let mut results_by_call = std::collections::HashMap::new();
            for node in &nodes {
                if matches!(node.kind, NodeKind::ToolResult | NodeKind::SkippedToolResult)
                    && let Some(call_id) = node.call_node_id
                {
                    results_by_call.insert(call_id, node);
                }
            }
            let mut turns: Vec<Value> = Vec::new();
            for node in &nodes {
                match node.kind {
                    NodeKind::User => {
                        if node
                            .meta
                            .as_ref()
                            .is_some_and(|m| m.get("job_wake").is_some())
                        {
                            continue;
                        }
                        turns.push(json!({
                            "role": "user",
                            "text": node.body,
                        }));
                    }
                    NodeKind::Assistant => {
                        turns.push(json!({
                            "role": "assistant",
                            "text": node.body,
                        }));
                    }
                    NodeKind::ToolCall if parsed.include_tools => {
                        let tool_name = node
                            .meta
                            .as_ref()
                            .and_then(|m| m.get("tool"))
                            .and_then(Value::as_str)
                            .unwrap_or("tool");
                        let result = results_by_call.get(&node.id).copied();
                        let status = match result {
                            Some(r) if r.kind == NodeKind::SkippedToolResult => "skipped",
                            Some(r)
                                if r.meta
                                    .as_ref()
                                    .and_then(|m| m.get("is_error"))
                                    .and_then(Value::as_bool)
                                    == Some(true) =>
                            {
                                "error"
                            }
                            Some(_) => "ok",
                            None => "pending",
                        };
                        let summary = result
                            .map(|r| sessions::excerpt(&r.body))
                            .unwrap_or_default();
                        turns.push(json!({
                            "role": "tool",
                            "tool": tool_name,
                            "status": status,
                            "summary": summary,
                        }));
                    }
                    _ => {}
                }
            }
            if turns.len() > parsed.limit {
                let start_idx = turns.len() - parsed.limit;
                turns = turns.split_off(start_idx);
            }
            let base = json!({
                "session": target_uid,
                "title": target_title,
                "workspace": target.workspace_root,
                "kind": "single",
                "active_branch": target_active_branch,
                "archived": target.archived,
            });
            Ok(ToolOutput::ok(encode_bounded_read(
                base,
                "turns",
                "text",
                turns,
                MAX_SESSION_READ_BYTES,
            )))
        })
    }

    fn tool_session_send(
        &self,
        addr: &SessionAddr,
        start: &RunStart,
        call_node: i64,
        args: &Value,
    ) -> Result<ToolOutput, KernelError> {
        let parsed = match SessionSendArgs::parse(args) {
            Ok(parsed) => parsed,
            Err(err) => return Ok(ToolOutput::error(err)),
        };
        self.reap_peers()?;

        let prep = self.with_db(|conn| {
            let target = match tree::session(conn, &parsed.session) {
                Ok(session) => session,
                Err(KernelError::NotFound(_)) => {
                    return Ok(Err(format!("session {} not found", parsed.session)));
                }
                Err(err) => return Err(err),
            };
            if target.id == start.session_id {
                return Ok(Err("cannot send a message to the current session".to_owned()));
            }
            let target_team = team::member_for(conn, target.id)?;
            let target_leads = team::leads(conn, target.id)?;
            if let Some(team_id) = target_team
                && !target_leads
            {
                let lead_uid: String = conn.query_row(
                    "SELECT s.uid FROM team t JOIN session s ON s.id = t.lead_session_id WHERE t.id = ?1",
                    [team_id],
                    |row| row.get(0),
                )?;
                return Ok(Err(format!(
                    "cannot send to subordinate team worker {}. Send to its team lead {} instead",
                    parsed.session, lead_uid
                )));
            }
            if let Some(reason) =
                self.check_non_escalation(conn, start.session_id, &target, &parsed.session)?
            {
                return Ok(Err(reason.to_owned()));
            }
            let tail: Option<i64> = conn
                .query_row(
                    "SELECT tail_node_id FROM run WHERE id = ?1",
                    [start.run_id],
                    |row| row.get(0),
                )
                .optional()?
                .flatten();
            let hop = caller_send_hop(conn, &addr.session, start.session_id, tail)?;
            if hop >= MAX_SESSION_SEND_HOPS {
                return Ok(Err(format!(
                    "cross-session send depth limit ({MAX_SESSION_SEND_HOPS}) reached"
                )));
            }
            let caller_title: String = conn.query_row(
                "SELECT title FROM session WHERE id = ?1",
                [start.session_id],
                |row| row.get(0),
            )?;
            let caller_team = team::member_for(conn, start.session_id)?;
            Ok(Ok((
                target,
                target_team.filter(|_| target_leads),
                caller_title,
                caller_team,
                hop + 1,
            )))
        })?;

        let (target, target_team, caller_title, caller_team, next_hop) = match prep {
            Ok(info) => info,
            Err(reason) => return Ok(ToolOutput::error(reason)),
        };

        let envelope = format!(
            "<session-message from=\"{}\" title=\"{}\" hop=\"{}\">\n{}\n</session-message>",
            addr.session,
            sanitize_attr(&caller_title),
            next_hop,
            team::sanitize_reminder_tag(&parsed.message)
        );

        if let Some(team_id) = target_team {
            let (result, envs) = self.write(|tx| {
                let s = tree::session(tx, &parsed.session)?;
                if let Some(reason) =
                    self.check_non_escalation(tx, start.session_id, &s, &parsed.session)?
                {
                    return Ok((Err(reason.to_owned()), Vec::new()));
                }
                if let Some(run) = active_run(tx, s.id, "main")?
                    && run_owner(tx, run.id)?.as_deref() != Some(self.owner())
                {
                    return Ok((
                        Err("target session is currently driven by another process".to_owned()),
                        Vec::new(),
                    ));
                }
                let mut envs = Vec::new();
                let res = team::mail::session_send_in_tx(
                    tx,
                    team_id,
                    s.id,
                    &parsed.session,
                    &addr.session,
                    caller_team,
                    call_node,
                    &envelope,
                    &mut envs,
                )?;
                Ok((res, envs))
            })?;
            let message_id = match result {
                Ok(id) => id,
                Err(reason) => return Ok(ToolOutput::error(reason)),
            };
            self.emit(envs);
            self.wake_team(target.id);
            return Ok(ToolOutput::ok(
                json!({
                    "session": parsed.session,
                    "kind": "team",
                    "delivered": true,
                    "message": message_id,
                })
                .to_string(),
            ));
        }

        if target.archived {
            return Ok(ToolOutput::error("target session is archived"));
        }

        let op_id = format!("session_send:{call_node}");
        let clean_from_title = sanitize_inline_text(&caller_title);
        let mut meta = json!({
            "from_session": addr.session,
            "from_call": call_node,
            "hop": next_hop,
            "message": parsed.message,
        });
        if !clean_from_title.is_empty() {
            meta["from_title"] = json!(clean_from_title);
        }
        let steer_payload = json!({
            "content": [{ "type": "text", "text": envelope }],
            "meta": meta,
        })
        .to_string();

        let (started, wake_run, envs, status) = self.write(|tx| {
            let s = tree::session(tx, &parsed.session)?;
            if team::member_for(tx, s.id)?.is_some() {
                return Err(KernelError::Conflict(
                    "target session became a team member. Retry the send".to_owned(),
                ));
            }
            if let Some(reason) =
                self.check_non_escalation(tx, start.session_id, &s, &parsed.session)?
            {
                return Err(KernelError::Conflict(reason.to_owned()));
            }
            if s.archived {
                return Err(KernelError::Conflict("target session is archived".to_owned()));
            }
            let already_delivered: bool = tx.query_row(
                "SELECT EXISTS(
                     SELECT 1 FROM node
                     WHERE session_id = ?1
                       AND kind = 'inject'
                       AND json_extract(meta_json, '$.from_call') = ?2
                 )",
                params![s.id, call_node],
                |row| row.get(0),
            )?;
            if already_delivered {
                return Ok((None, None, Vec::new(), "started"));
            }
            let target_branch: String = tx.query_row(
                "SELECT active_branch FROM session WHERE id = ?1",
                [s.id],
                |row| row.get(0),
            )?;
            let target_addr = SessionAddr {
                session: parsed.session.clone(),
                branch: target_branch.clone(),
            };
            if let Some(run) = active_run(tx, s.id, &target_branch)? {
                if run_owner(tx, run.id)?.as_deref() != Some(self.owner()) {
                    return Err(KernelError::Conflict(
                        "target session is currently driven by another process".to_owned(),
                    ));
                }
                if run.turn_key.as_deref() == Some(BRANCH_SUMMARY_TURN_KEY) {
                    return Err(KernelError::Conflict(
                        "target session is running a branch summary".to_owned(),
                    ));
                }
                let existing: Option<(i64, String, String)> = tx
                    .query_row(
                        "SELECT seq, payload_json, status FROM steer_queue WHERE session_id = ?1 AND op_id = ?2",
                        params![s.id, op_id],
                        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                    )
                    .optional()?;
                if let Some((_, stored, prev_status)) = existing {
                    if stored != steer_payload {
                        return Err(KernelError::Conflict(
                            "this call already sent a different message".to_owned(),
                        ));
                    }
                    if prev_status == "queued" {
                        return Ok((None, Some(run.id), Vec::new(), "queued"));
                    }
                    return Ok((None, None, Vec::new(), "queued"));
                }
                tx.execute(
                    "INSERT INTO steer_queue (session_id, run_id, op_id, payload_json, status, created_ms)
                     VALUES (?1, ?2, ?3, ?4, 'queued', ?5)",
                    params![s.id, run.id, op_id, steer_payload, db::now_ms()],
                )?;
                return Ok((None, Some(run.id), Vec::new(), "queued"));
            }

            let branch = tree::branch(tx, s.id, &target_addr)?;
            let mut envs = Vec::new();
            let inputs = vec![(
                NodeKind::Inject,
                None,
                None,
                None,
                envelope.clone(),
                Some(meta.clone()),
            )];
            let (run_start, _, _) = self.open_turn_in_tx(
                tx,
                &s,
                &target_addr,
                &branch,
                inputs,
                &[],
                None,
                None,
                self.capabilities,
                true,
                &mut envs,
            )?;
            Ok((Some((target_addr, run_start)), None, envs, "started"))
        })?;

        self.emit(envs);
        if let Some((target_addr, target_start)) = started {
            self.start_driver(target_addr, target_start);
        }
        if let Some(run_id) = wake_run
            && let Some(wake) = lock(&self.inner.live).get(&run_id)
        {
            wake.send_modify(|_| {});
        }

        Ok(ToolOutput::ok(
            json!({
                "session": parsed.session,
                "kind": "single",
                "delivered": true,
                "status": status,
            })
            .to_string(),
        ))
    }

    fn tool_session_archive(
        &self,
        start: &RunStart,
        args: &Value,
    ) -> Result<ToolOutput, KernelError> {
        let parsed = match SessionArchiveArgs::parse(args) {
            Ok(parsed) => parsed,
            Err(err) => return Ok(ToolOutput::error(err)),
        };
        self.reap_peers()?;

        let prep = self.with_db(|conn| {
            let target = match tree::session(conn, &parsed.session) {
                Ok(session) => session,
                Err(KernelError::NotFound(_)) => {
                    return Ok(Err(format!("session {} not found", parsed.session)));
                }
                Err(err) => return Err(err),
            };
            if target.id == start.session_id {
                return Ok(Err("cannot archive the current session".to_owned()));
            }
            let target_team = team::member_for(conn, target.id)?;
            let target_leads = team::leads(conn, target.id)?;
            if let Some(team_id) = target_team
                && !target_leads
            {
                let lead_uid: String = conn.query_row(
                    "SELECT s.uid FROM team t JOIN session s ON s.id = t.lead_session_id WHERE t.id = ?1",
                    [team_id],
                    |row| row.get(0),
                )?;
                return Ok(Err(format!(
                    "cannot archive subordinate team worker {}. Archive its team lead {} instead",
                    parsed.session, lead_uid
                )));
            }
            if let Some(reason) =
                self.check_non_escalation(conn, start.session_id, &target, &parsed.session)?
            {
                return Ok(Err(reason.to_owned()));
            }
            let foreign_run: bool = conn.query_row(
                "SELECT EXISTS(
                     SELECT 1 FROM run
                     WHERE status IN ('running', 'parked')
                       AND owner <> ?1
                       AND (session_id = ?2 OR session_id IN (SELECT session_id FROM member WHERE team_id = ?3))
                 )",
                params![self.owner(), target.id, target_team],
                |row| row.get(0),
            )?;
            if foreign_run {
                return Ok(Err(
                    "target session is currently driven by another process".to_owned(),
                ));
            }
            if target_team.is_none() {
                let has_jobs: bool = conn.query_row(
                    "SELECT EXISTS (SELECT 1 FROM background_job WHERE session_id = ?1 AND status = 'running')",
                    [target.id],
                    |row| row.get(0),
                )?;
                if has_jobs {
                    return Ok(Err(
                        "cannot archive session with running background jobs".to_owned(),
                    ));
                }
            }
            let meta_rev: i64 = conn.query_row(
                "SELECT meta_rev FROM session WHERE id = ?1",
                [target.id],
                |row| row.get(0),
            )?;
            Ok(Ok((
                target.archived,
                target_team.is_some(),
                meta_rev.max(0) as u64,
            )))
        })?;

        let (already_archived, is_team, meta_rev) = match prep {
            Ok(info) => info,
            Err(reason) => return Ok(ToolOutput::error(reason)),
        };

        if already_archived {
            return Ok(ToolOutput::ok(
                json!({
                    "session": parsed.session,
                    "archived": true,
                    "already_archived": true,
                })
                .to_string(),
            ));
        }

        if !is_team
            && let Ok(dir) = self.worktree_dir(&parsed.session)
            && let Some(record) = workspace_git::record(&dir)?
            && record.kind == IsolationKind::Worktree
        {
            let clean = workspace_git::changed_files(&record.root, record.base.as_deref())?
                .is_some_and(|files| files.is_empty());
            if !clean {
                return Ok(ToolOutput::error(
                    "cannot archive session with uncommitted changes in its worktree",
                ));
            }
        }

        let summary =
            self.archive_session_for_caller(&parsed.session, meta_rev, start.session_id)?;
        Ok(ToolOutput::ok(
            json!({
                "session": summary.uid,
                "archived": summary.archived,
                "kind": if is_team { "team" } else { "single" },
            })
            .to_string(),
        ))
    }
}
