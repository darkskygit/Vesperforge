//! Team membership as the kernel enforces it.
//!
//! A session is a member when the `member` table names it. The row is written with the session
//! and never changes, so the identity always comes from the database and never from a request.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use rusqlite::{Connection, OptionalExtension, Transaction, params};
use serde_json::json;
use vf_harness_proto::events::Envelope;
use vf_harness_proto::ext::SandboxMode;
use vf_harness_proto::models::ModelSelection;
use vf_harness_proto::tree::SessionAddr;

use super::{KernelError, SessionKernel, db};
use crate::builtin::team::StartRequest;
use crate::ext::ToolOutput;
use crate::sandbox::RunPolicy;

pub(super) mod activity;
pub(super) mod budget;
pub(super) mod commands;
pub(super) mod copies;
mod feed;
pub use feed::TeamStream;
pub(super) use feed::is_team_event;
pub(super) mod mail;
#[cfg(test)]
mod team_budget_tests;
#[cfg(test)]
mod team_copies_tests;
#[cfg(test)]
mod team_delivery_tests;
#[cfg(test)]
mod team_feed_tests;
#[cfg(test)]
mod team_live_tests;
#[cfg(test)]
mod team_mail_tests;
#[cfg(test)]
mod team_members_tests;
#[cfg(test)]
mod team_policy_tests;

/// Returns the team of the member session `session`, or `None` for a fine-grained session.
pub(super) fn member_for(conn: &Connection, session: i64) -> Result<Option<i64>, KernelError> {
    Ok(conn
        .query_row(
            "SELECT team_id FROM member WHERE session_id = ?1",
            [session],
            |row| row.get(0),
        )
        .optional()?)
}

/// The members to wake after a commit in the team of `session`: its own members with posts that
/// wait for them, and the leads of other teams with posts from this team that wait for them.
pub(in crate::kernel) fn members_to_wake(
    conn: &Connection,
    session: i64,
) -> Result<Vec<String>, KernelError> {
    let Some(team) = member_for(conn, session)? else {
        return Ok(Vec::new());
    };
    let mut stmt = conn.prepare_cached(
        "SELECT DISTINCT s.uid, m.session_id FROM delivery d
         JOIN member m ON m.session_id = d.recipient JOIN session s ON s.id = m.session_id
         JOIN message g ON g.id = d.message_id LEFT JOIN node n ON n.id = g.source_node
         WHERE d.status = 'delivered' AND m.status = 'active' AND (m.team_id = ?1
             OR (SELECT x.team_id FROM member x WHERE x.session_id = n.session_id) = ?1
             OR g.sender_scope = 'person:' || ?1)
         ORDER BY m.session_id",
    )?;
    Ok(stmt
        .query_map([team], |row| row.get::<_, String>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?)
}

/// Whether `session` leads a team. Only a lead starts members.
pub(super) fn leads(conn: &Connection, session: i64) -> Result<bool, KernelError> {
    Ok(conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM team WHERE lead_session_id = ?1)",
        [session],
        |row| row.get(0),
    )?)
}

/// A member workspace copy prepared before the start transaction runs.
pub(in crate::kernel) struct PreparedCopy {
    pub uid: String,
    pub root: PathBuf,
}

/// Outcome of preparing a member copy before `start_member_in_tx`.
pub(in crate::kernel) enum CopyPrep {
    /// Not a fresh start by a lead; let `start_member_in_tx` return its receipt or error.
    Skip,
    /// Copy created under `uid` with working directory `root`.
    Prepared(PreparedCopy),
    /// `prepare_copy` failed; commit an error result and never create a member.
    Failed(String),
}

impl SessionKernel {
    /// Prepares a member copy before `start_member_in_tx` when `lead` leads a team and `call_node`
    /// has not already started a member.
    pub(in crate::kernel) async fn prepare_member_copy(
        &self,
        lead: i64,
        call_node: i64,
    ) -> Result<CopyPrep, KernelError> {
        let shared: Option<String> = self.with_db(|conn| {
            if !leads(conn, lead)? {
                return Ok(None);
            }
            let source: Option<i64> = conn
                .query_row(
                    "SELECT session_id FROM node WHERE id = ?1",
                    [call_node],
                    |row| row.get(0),
                )
                .optional()?;
            if source != Some(lead) {
                return Ok(None);
            }
            let already_started: bool = conn.query_row(
                "SELECT EXISTS (SELECT 1 FROM member WHERE started_by = ?1 AND source_node = ?2)",
                params![lead, call_node],
                |row| row.get(0),
            )?;
            if already_started {
                return Ok(None);
            }
            let workspace: String = conn.query_row(
                "SELECT workspace_root FROM session WHERE id = ?1",
                [lead],
                |row| row.get(0),
            )?;
            Ok(Some(workspace))
        })?;
        let Some(shared) = shared else {
            return Ok(CopyPrep::Skip);
        };
        let uid = uuid::Uuid::now_v7().to_string();
        match self.prepare_copy(&uid, Path::new(&shared)).await {
            Ok(root) => Ok(CopyPrep::Prepared(PreparedCopy { uid, root })),
            Err(err) => Ok(CopyPrep::Failed(err.to_string())),
        }
    }
}

/// Starts every member and commits their briefs with the tool result. The caller wakes the
/// whole roster after the transaction commits.
pub(in crate::kernel) fn start_members_in_tx(
    tx: &Transaction<'_>,
    lead: i64,
    call_node: i64,
    request: &StartRequest,
    prepared: &[Option<Result<PreparedCopy, String>>],
    inherited: Option<&ModelSelection>,
    envs: &mut Vec<Envelope>,
) -> Result<(ToolOutput, bool), KernelError> {
    let team: Option<i64> = tx
        .query_row(
            "SELECT id FROM team WHERE lead_session_id = ?1",
            [lead],
            |row| row.get(0),
        )
        .optional()?;
    let Some(team) = team else {
        return Ok((
            ToolOutput::error("only the lead of a team starts members"),
            false,
        ));
    };
    let source: Option<i64> = tx
        .query_row(
            "SELECT session_id FROM node WHERE id = ?1",
            [call_node],
            |row| row.get(0),
        )
        .optional()?;
    if source != Some(lead) {
        return Err(KernelError::Invalid(format!(
            "call {call_node} is not in the lead session"
        )));
    }
    let args_json =
        serde_json::to_string(request).map_err(|err| KernelError::Invalid(err.to_string()))?;
    let replay: Option<(String, String)> = tx
        .query_row(
            "SELECT args_json, receipt_json FROM team_start_receipt WHERE call_node = ?1",
            [call_node],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    let changed = || ToolOutput::error("this call already started a different member or batch");
    if let Some((stored, receipt)) = replay {
        return Ok((
            if stored == args_json {
                ToolOutput::ok(receipt)
            } else {
                changed()
            },
            false,
        ));
    }
    let lead_workspace: String = tx.query_row(
        "SELECT workspace_root FROM session WHERE id = ?1",
        [lead],
        |row| row.get(0),
    )?;
    let legacy: Option<(String, String, String)> = tx.query_row(
        "SELECT s.uid, s.title, s.workspace_root FROM member m JOIN session s ON s.id = m.session_id
         WHERE m.started_by = ?1 AND m.source_node = ?2 LIMIT 1",
        params![lead, call_node],
        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
    ).optional()?;
    if let Some((uid, name, workspace)) = legacy {
        let out = match (request, mail::post_of(tx, call_node)?) {
            (StartRequest::Single(args), Some((message, brief)))
                if name.eq_ignore_ascii_case(&args.name)
                    && brief == args.brief
                    && (workspace != lead_workspace) == args.copy
                    && args.role.is_none()
                    && args.selection.is_none() =>
            {
                ToolOutput::ok(receipt(&uid, &name, message).to_string())
            }
            _ => changed(),
        };
        return Ok((out, false));
    }
    let mut names = HashSet::new();
    for args in request.members() {
        let exists: bool = tx.query_row(
            "SELECT EXISTS (SELECT 1 FROM member m JOIN session s ON s.id = m.session_id
             WHERE m.team_id = ?1 AND m.started_by IS NOT NULL AND s.title = ?2 COLLATE NOCASE)",
            params![team, args.name],
            |row| row.get(0),
        )?;
        if exists || !names.insert(&args.name) {
            return Ok((
                ToolOutput::error(format!("member name {} is already in use", args.name)),
                false,
            ));
        }
    }
    if let Some(error) = prepared
        .iter()
        .flatten()
        .find_map(|copy| copy.as_ref().err())
    {
        return Ok((ToolOutput::error(error.clone()), false));
    }
    let mut receipts = Vec::new();
    for (index, args) in request.members().iter().enumerate() {
        let (uid, workspace) = if args.copy {
            let copy = prepared
                .get(index)
                .and_then(Option::as_ref)
                .and_then(|copy| copy.as_ref().ok())
                .ok_or_else(|| {
                    KernelError::Invalid("member copy must be prepared before starting".into())
                })?;
            let workspace = copy
                .root
                .to_str()
                .ok_or_else(|| KernelError::Invalid("member copy path is not UTF-8".into()))?;
            (copy.uid.clone(), workspace)
        } else {
            (uuid::Uuid::now_v7().to_string(), lead_workspace.as_str())
        };
        let now = db::now_ms();
        tx.execute(
            "INSERT INTO session (uid, workspace_root, title, title_source, created_ms)
             VALUES (?1, ?2, ?3, 'agent', ?4)",
            params![uid, workspace, args.name, now],
        )?;
        let member = tx.last_insert_rowid();
        tx.execute(
            "INSERT INTO branch (session_id, id, name, head_node_id, rev, updated_ms)
             VALUES (?1, 'main', 'main', NULL, 0, ?2)",
            params![member, now],
        )?;
        set_initial_selection(
            tx,
            member,
            &uid,
            args.selection.as_ref().or(inherited),
            envs,
        )?;
        tx.execute(
            "INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (?1, ?2, ?3, ?4)",
            params![member, team, lead, call_node],
        )?;
        tx.execute(
            "INSERT INTO team_member_profile (session_id, role) VALUES (?1, ?2)",
            params![member, args.role],
        )?;
        let message = mail::brief_in_tx(tx, team, call_node, member, &uid, &args.brief, envs)?;
        receipts.push(receipt(&uid, &args.name, message));
    }
    let result = match request {
        StartRequest::Single(_) => receipts.into_iter().next().unwrap_or_default(),
        StartRequest::Batch(_) => json!({ "members": receipts }),
    }
    .to_string();
    tx.execute(
        "INSERT INTO team_start_receipt (call_node, args_json, receipt_json) VALUES (?1, ?2, ?3)",
        params![call_node, args_json, result],
    )?;
    Ok((ToolOutput::ok(result), true))
}

fn receipt(uid: &str, name: &str, message: i64) -> serde_json::Value {
    json!({ "member": uid, "name": name, "message": message })
}

/// Admits a change that a member session never makes: one a person or a host asks for, a
/// subtask, a configuration or a manual compaction. A member session, the lead included, only
/// changes through its own run and its team, so each of these fails.
pub(super) fn admit_write(conn: &Connection, session: i64) -> Result<(), KernelError> {
    match member_for(conn, session)? {
        Some(_) => Err(KernelError::Rejected {
            code: "member_session",
            message: "a team member session only changes through its own run and its team",
        }),
        None => Ok(()),
    }
}

/// Returns the preset every run of a member session works under, or `None` for a fine-grained
/// session. The team sets it once for all its members, the lead included. Read-only and
/// workspace write keep the network off. Full access keeps it, since an unconfined command can
/// reach the network anyway. A preset only narrows the host ceiling and never widens it.
pub(super) fn run_policy(
    conn: &Connection,
    session: i64,
) -> Result<Option<RunPolicy>, KernelError> {
    let preset: Option<String> = conn
        .query_row(
            "SELECT t.preset FROM member m JOIN team t ON t.id = m.team_id WHERE m.session_id = ?1",
            [session],
            |row| row.get(0),
        )
        .optional()?;
    preset
        .map(|preset| {
            let (access, network) = match preset.as_str() {
                "read_only" => (SandboxMode::ReadOnly, false),
                "workspace_write" => (SandboxMode::WorkspaceWrite, false),
                "full" => (SandboxMode::DangerFullAccess, true),
                other => {
                    return Err(KernelError::Invalid(format!("unknown team preset {other}")));
                }
            };
            Ok(RunPolicy { access, network })
        })
        .transpose()
}

fn set_initial_selection(
    tx: &Transaction<'_>,
    session: i64,
    uid: &str,
    selection: Option<&ModelSelection>,
    envs: &mut Vec<Envelope>,
) -> Result<(), KernelError> {
    if let Some(selection) = selection {
        let addr = SessionAddr {
            session: uid.to_owned(),
            branch: "main".to_owned(),
        };
        let branch = super::tree::branch(tx, session, &addr)?;
        let (_, events) = SessionKernel::append_config(
            tx,
            session,
            &addr,
            &branch,
            None,
            "",
            json!({
                "source": super::MODEL_SELECTION_SOURCE,
                "model": selection.model,
                "effort": selection.effort,
            }),
        )?;
        envs.extend(events);
    }
    Ok(())
}

impl SessionKernel {
    pub(in crate::kernel) fn validate_team_selection(
        &self,
        selection: Option<&ModelSelection>,
    ) -> Result<(), KernelError> {
        if let Some(selection) = selection
            && !self
                .model_catalog()
                .is_some_and(|catalog| catalog.is_public() && catalog.accepts(selection))
        {
            return Err(KernelError::Invalid(
                "the model or reasoning effort is unavailable".into(),
            ));
        }
        Ok(())
    }
}

const WORKER_TEAM_PROTOCOL: &str = concat!(
    "Stay within your assigned scope and do not rewrite another member's work. ",
    "When done or blocked, use send with to: \"lead\" and reply_to set to the relevant message id. ",
    "Include the concrete result or blocker. A line \"Message #N from <name> (<id>)\" is a post ",
    "from your team, not a new request from the user. Once your report returns delivered and ",
    "no tool work is left, end the turn with one short plain text reply and no tool calls."
);

#[derive(Default)]
pub(super) struct RoleNotes {
    pub system: Vec<String>,
    pub member_identity: Option<String>,
}

pub(super) fn sanitize_reminder_tag(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let (mut out, mut i) = (String::with_capacity(raw.len()), 0);
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let mut p = i + 1;
            while bytes.get(p).is_some_and(u8::is_ascii_whitespace) { p += 1; }
            if bytes.get(p) == Some(&b'/') { p += 1; }
            while bytes.get(p).is_some_and(u8::is_ascii_whitespace) { p += 1; }
            if bytes[p..].get(..15).is_some_and(|s| s.eq_ignore_ascii_case(b"system-reminder")) {
                out.push_str("&lt;");
                let rest = &bytes[p + 15..];
                if let Some(rel) = rest.iter().position(|&b| b == b'>' || b == b'<')
                    && rest[rel] == b'>'
                {
                    let end = p + 15 + rel;
                    out.push_str(&raw[i + 1..end]);
                    out.push_str("&gt;");
                    i = end + 1;
                    continue;
                }
                i += 1;
                continue;
            }
        }
        let ch = raw[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

pub(super) fn role_notes(conn: &Connection, session: i64) -> Result<RoleNotes, KernelError> {
    let role: Option<(bool, String, Option<String>)> = conn
        .query_row(
            "SELECT m.started_by IS NULL, s.title, p.role FROM member m
         JOIN session s ON s.id = m.session_id
         LEFT JOIN team_member_profile p ON p.session_id = m.session_id
         WHERE m.session_id = ?1",
            [session],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()?;
    Ok(role.map_or_else(RoleNotes::default, |(lead, name, role)| {
        if lead {
            const LEAD_ROLE_PROTOCOL: &str = concat!(
                "Team role: lead. Ordinary assistant text is invisible to the user. ",
                "Use send with to: \"user\" for every user-facing report or question. ",
                "For a question, set needs_reply and call wait_for on its message id. ",
                "Split independent work and start members in parallel with start_member and copy: true. ",
                "Use member_diff to inspect a member's patch and its merge_check status. ",
                "When the user asked for changes in the workspace, apply each accepted patch with retire_member and apply_first set to true. ",
                "When the user asked only for analysis or a review, leave the copies in place. ",
                "Call retire_member without apply_first only to discard work you reject. ",
                "Send the final report to the user. ",
                "To wait for a member's report, call wait_for on the message id that start_member returned. ",
                "Project memory is read-only during team runs, so if the user asks to remember something, tell them to save it in a single-agent chat. ",
                "Do not send the same task again. ",
                "A line \"Message #N from <name> (<id>)\" is a post from your team, not a new request from the user. ",
                "Once a report sent without needs_reply returns delivered and no tool work is left, ",
                "end the turn with one short plain text reply and no tool calls."
            );
            RoleNotes { system: vec![LEAD_ROLE_PROTOCOL.to_owned()], member_identity: None }
        } else {
            let responsibilities = role.as_deref().unwrap_or("the scope assigned in your brief");
            RoleNotes {
                system: vec![WORKER_TEAM_PROTOCOL.to_owned()],
                member_identity: Some(format!(
                    "Team member identity: {}. Your responsibilities: {}.",
                    sanitize_reminder_tag(&name),
                    sanitize_reminder_tag(responsibilities),
                )),
            }
        }
    }))
}

impl SessionKernel {
    pub(super) fn allows_full_team(&self, workspace: &Path) -> bool {
        self.capabilities.full_access_teams
            && self
                .inner
                .plugin_host
                .run_boundary(
                    workspace,
                    RunPolicy {
                        access: SandboxMode::DangerFullAccess,
                        network: true,
                    },
                )
                .is_ok_and(|boundary| boundary.mode == SandboxMode::DangerFullAccess)
    }
}

impl SessionKernel {
    /// A turn and an offline member workspace operation may not start together. The lock
    /// covers admission across kernel processes and the OS releases it if an owner exits.
    pub(in crate::kernel) fn try_member_admission(
        &self, uid: &str,
    ) -> Result<Option<super::lock::FileLock>, KernelError> {
        let key = assetpack::Hash32::sha3_256(uid.as_bytes()).to_hex();
        let path = self.inner.file_locks_dir.join("team-admission").join(key);
        Ok(super::lock::try_lock_file(&path, false)?)
    }
}
