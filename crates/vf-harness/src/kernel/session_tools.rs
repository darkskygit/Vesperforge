//! Kernel execution of read-only cross-session tools (`session_list`, `session_read`).

use std::path::Path;

use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};
use vf_harness_proto::session::SessionStatus;
use vf_harness_proto::tree::{NodeKind, SessionAddr};

use super::driver::RunStart;
use super::sessions;
use super::{KernelError, SessionKernel, layout, team, tree};
use crate::builtin::session::{
    SESSION_LIST, SESSION_READ, SessionListArgs, SessionListStatus, SessionReadArgs,
};
use crate::ext::ToolOutput;

/// Maximum byte length of `session_read` JSON output (24 KiB).
const MAX_SESSION_READ_BYTES: usize = 24 * 1024;
const BODY_TRUNCATED_SUFFIX: &str = "... [truncated]";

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
        && let Some(raw) = item.get(body_key).and_then(Value::as_str).map(str::to_owned)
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
        tool: &str,
        args: &Value,
    ) -> Result<ToolOutput, KernelError> {
        match tool {
            SESSION_LIST => self.tool_session_list(addr, start, args),
            SESSION_READ => self.tool_session_read(start, args),
            _ => Ok(ToolOutput::error(format!("unknown session tool {tool}"))),
        }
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
            let all_rows = sessions::summaries(self, conn, &sql, [])?;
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

    fn tool_session_read(
        &self,
        start: &RunStart,
        args: &Value,
    ) -> Result<ToolOutput, KernelError> {
        let parsed = match SessionReadArgs::parse(args) {
            Ok(parsed) => parsed,
            Err(err) => return Ok(ToolOutput::error(err)),
        };
        self.with_db(|conn| {
            let target = match tree::session(conn, &parsed.session) {
                Ok(session) => session,
                Err(KernelError::NotFound(_)) => {
                    return Ok(ToolOutput::error(format!(
                        "session {} not found",
                        parsed.session
                    )));
                }
                Err(err) => return Err(err),
            };
            let target_uid = &parsed.session;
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
}
