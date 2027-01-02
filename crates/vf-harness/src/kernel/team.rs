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
use vf_harness_proto::models::{Effort, ModelSelection, ModelState};
use vf_harness_proto::tree::SessionAddr;

use super::{KernelError, SessionKernel, db};
use crate::builtin::team::StartRequest;
use crate::ext::ToolOutput;
use crate::sandbox::RunPolicy;

pub(super) mod activity;
pub(super) mod budget;
pub(super) mod commands;
pub(super) mod copies;
pub(super) mod feed;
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
    /// Prepares `count` member copies in one batch before `start_members_in_tx` when `lead` leads
    /// a team and `call_node` has not already started a member.
    pub(in crate::kernel) async fn prepare_member_copies(
        &self,
        lead: i64,
        call_node: i64,
        count: usize,
        cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    ) -> Result<Vec<CopyPrep>, KernelError> {
        if count == 0 {
            return Ok(Vec::new());
        }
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
            return Ok((0..count).map(|_| CopyPrep::Skip).collect());
        };
        match self
            .prepare_copies_batch_cancellable(Path::new(&shared), count, cancel)
            .await
        {
            Ok(copies) => Ok(copies
                .into_iter()
                .map(|(uid, root)| CopyPrep::Prepared(PreparedCopy { uid, root }))
                .collect()),
            Err(err) => {
                let msg = err.to_string();
                Ok((0..count).map(|_| CopyPrep::Failed(msg.clone())).collect())
            }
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
        let existing_status: Option<String> = tx
            .query_row(
                "SELECT m.status FROM member m JOIN session s ON s.id = m.session_id
                 WHERE m.team_id = ?1 AND m.started_by IS NOT NULL AND s.title = ?2 COLLATE NOCASE
                 LIMIT 1",
                params![team, args.name],
                |row| row.get(0),
            )
            .optional()?;
        if let Some(status) = existing_status {
            let msg = if status == "exited" {
                format!(
                    "member name {} belongs to a retired member. Choose another name.",
                    args.name
                )
            } else {
                format!(
                    "member name {} is already in use. Send to {} to continue its work, or use handoff_member.",
                    args.name, args.name
                )
            };
            return Ok((ToolOutput::error(msg), false));
        }
        if !names.insert(&args.name) {
            return Ok((
                ToolOutput::error(format!(
                    "member name {} is already in use. Send to {} to continue its work, or use handoff_member.",
                    args.name, args.name
                )),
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

/// Admits context configuration and manual idle handoff on branch `"main"` of an active member
/// in an unarchived team. Returns `Ok(None)` for a solo session, `Ok(Some(team_id))` for an
/// admitted member, and `member_session` for retired, archived or off-main calls.
pub(super) fn admit_member_context_write(
    conn: &Connection,
    session: i64,
    branch: &str,
) -> Result<Option<i64>, KernelError> {
    let row: Option<(i64, String, bool, bool)> = conn
        .query_row(
            "SELECT m.team_id, m.status, s.archived, ls.archived
             FROM member m
             JOIN session s ON s.id = m.session_id
             JOIN team t ON t.id = m.team_id
             JOIN session ls ON ls.id = t.lead_session_id
             WHERE m.session_id = ?1",
            [session],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .optional()?;
    let Some((team_id, status, member_archived, lead_archived)) = row else {
        return Ok(None);
    };
    if branch == "main" && status == "active" && !member_archived && !lead_archived {
        Ok(Some(team_id))
    } else {
        Err(KernelError::Rejected {
            code: "member_session",
            message: "a team member session only changes through its own run and its team",
        })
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

const TEAM_MODELS_PLUGIN: &str = "team.models";
const TEAM_MODELS_KEY: &str = "snapshot";

fn fmt_gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

fn render_team_model_catalog(
    options: &[vf_harness_proto::session::ModelOption],
    wired_limit_bytes: Option<u64>,
) -> Option<String> {
    if options.is_empty() {
        return None;
    }
    let loaded_bytes: u64 = options
        .iter()
        .filter(|option| option.status.state.is_some_and(ModelState::is_resident))
        .filter_map(|option| option.status.resident_wired_bytes)
        .sum();
    let header = match wired_limit_bytes {
        Some(limit) => format!(
            "Team model catalog (wired limit {}, currently loaded {}): ",
            fmt_gib(limit),
            fmt_gib(loaded_bytes)
        ),
        None => "Team model catalog: ".to_owned(),
    };
    let entries: Vec<String> = options
        .iter()
        .map(|option| {
            let mut details = Vec::new();
            if option.status.state.is_some_and(ModelState::is_resident) {
                match option.status.resident_wired_bytes.filter(|&bytes| bytes > 0) {
                    Some(bytes) => details.push(format!("loaded {}", fmt_gib(bytes))),
                    None => details.push("loaded".to_owned()),
                }
            } else if let Some(bytes) = option.status.estimated_wired_bytes.filter(|&bytes| bytes > 0) {
                details.push(format!("cold ~{}", fmt_gib(bytes)));
            } else if option.status.state == Some(ModelState::Cold) {
                details.push("cold".to_owned());
            }
            if !option.efforts.is_empty() {
                let efforts: Vec<&str> = std::iter::once("auto")
                    .chain(option.efforts.iter().map(|effort| effort.as_str()))
                    .collect();
                details.push(format!("efforts: {}", efforts.join("/")));
            }
            if option.status.reads_images() == Some(true) {
                details.push("vision".to_owned());
            }
            if details.is_empty() {
                sanitize_reminder_tag(&option.id)
            } else {
                format!(
                    "{} [{}]",
                    sanitize_reminder_tag(&option.id),
                    details.join(", ")
                )
            }
        })
        .collect();
    Some(format!("{header}{}.", entries.join(", ")))
}

impl SessionKernel {
    pub(crate) async fn freeze_team_models_snapshot(&self, session_id: i64) -> Result<(), KernelError> {
        let should_freeze = self.with_db(|conn| {
            if !leads(conn, session_id)? {
                return Ok(false);
            }
            let exists: Option<String> = conn
                .query_row(
                    "SELECT value_json FROM session_kv WHERE session_id = ?1 AND plugin_id = ?2 AND state_key = ?3",
                    params![session_id, TEAM_MODELS_PLUGIN, TEAM_MODELS_KEY],
                    |row| row.get(0),
                )
                .optional()?;
            Ok(exists.is_none())
        })?;
        if !should_freeze {
            return Ok(());
        }
        if !self.model_catalog().is_some_and(super::model::ModelCatalog::is_public) {
            return Ok(());
        }
        let (options, wired_limit) = if self.cached_model_windows().is_none() {
            let view = self.refresh_models().await;
            (view.models, view.wired_limit_bytes)
        } else {
            (self.model_options(), self.wired_limit_bytes())
        };
        let Some(snapshot) = render_team_model_catalog(&options, wired_limit) else {
            return Ok(());
        };
        let json = serde_json::to_string(&snapshot)
            .map_err(|err| KernelError::Invalid(err.to_string()))?;
        self.write(|tx| {
            tx.execute(
                "INSERT OR IGNORE INTO session_kv (session_id, plugin_id, state_key, value_json)
                 VALUES (?1, ?2, ?3, ?4)",
                params![session_id, TEAM_MODELS_PLUGIN, TEAM_MODELS_KEY, json],
            )?;
            Ok(())
        })
    }

    pub(in crate::kernel) fn validate_team_selection(
        &self,
        selection: Option<&ModelSelection>,
    ) -> Result<Option<ModelSelection>, KernelError> {
        let Some(selection) = selection else {
            return Ok(None);
        };
        let Some(catalog) = self.model_catalog().filter(|catalog| catalog.is_public()) else {
            return Err(KernelError::Invalid(
                "the model or reasoning effort is unavailable".into(),
            ));
        };
        let options = catalog.options();
        let Some(option) = options.iter().find(|option| option.id == selection.model) else {
            let available: Vec<String> = options
                .iter()
                .map(|option| {
                    if option.efforts.is_empty() {
                        option.id.clone()
                    } else {
                        let efforts: Vec<&str> = std::iter::once("auto")
                            .chain(option.efforts.iter().map(|effort| effort.as_str()))
                            .collect();
                        format!("{} (efforts: {})", option.id, efforts.join("/"))
                    }
                })
                .collect();
            return Err(KernelError::Invalid(format!(
                "model {} is unavailable. Available models: {}",
                selection.model,
                if available.is_empty() {
                    "none".to_owned()
                } else {
                    available.join(", ")
                }
            )));
        };
        if option.efforts.is_empty() {
            return Ok(Some(ModelSelection {
                model: option.id.clone(),
                effort: Effort::Auto,
            }));
        }
        if selection.effort == Effort::Auto || option.efforts.contains(&selection.effort) {
            return Ok(Some(selection.clone()));
        }
        let efforts: Vec<&str> = std::iter::once("auto")
            .chain(option.efforts.iter().map(|effort| effort.as_str()))
            .collect();
        Err(KernelError::Invalid(format!(
            "effort {} is unavailable for model {}. Available efforts: {}",
            selection.effort.as_str(),
            option.id,
            efforts.join(", ")
        )))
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
    pub user_prefix: Option<String>,
}

pub(super) fn sanitize_reminder_tag(raw: &str) -> String {
    const TAGS: &[&[u8]] = &[b"system-reminder", b"session-message"];
    let bytes = raw.as_bytes();
    let (mut out, mut i) = (String::with_capacity(raw.len()), 0);
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let mut p = i + 1;
            while bytes.get(p).is_some_and(u8::is_ascii_whitespace) { p += 1; }
            if bytes.get(p) == Some(&b'/') { p += 1; }
            while bytes.get(p).is_some_and(u8::is_ascii_whitespace) { p += 1; }
            if let Some(tag) = TAGS
                .iter()
                .find(|tag| bytes[p..].get(..tag.len()).is_some_and(|s| s.eq_ignore_ascii_case(tag)))
            {
                out.push_str("&lt;");
                let rest = &bytes[p + tag.len()..];
                if let Some(rel) = rest.iter().position(|&b| b == b'>' || b == b'<')
                    && rest[rel] == b'>'
                {
                    let end = p + tag.len() + rel;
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
    let Some((lead, name, role)) = role else {
        return Ok(RoleNotes::default());
    };
    if lead {
        const LEAD_ROLE_PROTOCOL: &str = concat!(
            "Team role: lead. Ordinary assistant text is invisible to the user. ",
            "Use send with to: \"user\" for every user-facing report or question. ",
            "For a question, set needs_reply and call wait_for on its message id. ",
            "Split independent work and start members in parallel with start_member and copy: true. ",
            "When another model in your team catalog better fits a member's task and fits within the wired memory budget, pass selection: { model, effort } to start_member, or omit selection to inherit yours. ",
            "Use member_diff to inspect a member's patch and its merge_check status. ",
            "When the user asked for changes in the workspace, apply each accepted patch with retire_member and apply_first set to true. ",
            "When the user asked only for analysis or a review, leave the copies in place. ",
            "Call retire_member without apply_first only to discard work you reject. ",
            "Send the final report to the user. ",
            "To wait for a member's report, call wait_for on the message id that start_member returned. ",
            "Project memory is read-only during team runs, so if the user asks to remember something, tell them to save it in a single-agent chat. ",
            "start_member already delivers brief, so do not follow start_member with a duplicate send of the same brief. ",
            "When a member stops, hits a budget or context limit, or fails, its history and workspace copy are kept. ",
            "Inspect its progress with member_diff or session_read, then continue in place with send or handoff_member (passing selection to switch models if needed). ",
            "To continue a member, send with needs_reply and call wait_for on that message id. ",
            "Only call start_member for new independent work that no member already owns. ",
            "A line \"Message #N from <name> (<id>)\" is a post from your team, not a new request from the user. ",
            "Once a report sent without needs_reply returns delivered and no tool work is left, ",
            "end the turn with one short plain text reply and no tool calls."
        );
        let catalog_snapshot = conn
            .query_row(
                "SELECT value_json FROM session_kv WHERE session_id = ?1 AND plugin_id = ?2 AND state_key = ?3",
                params![session, TEAM_MODELS_PLUGIN, TEAM_MODELS_KEY],
                |row| row.get::<_, String>(0),
            )
            .optional()?
            .and_then(|raw| serde_json::from_str::<String>(&raw).ok())
            .filter(|text| !text.is_empty());
        Ok(RoleNotes {
            system: vec![LEAD_ROLE_PROTOCOL.to_owned()],
            user_prefix: catalog_snapshot,
        })
    } else {
        let responsibilities = role.as_deref().unwrap_or("the scope assigned in your brief");
        Ok(RoleNotes {
            system: vec![WORKER_TEAM_PROTOCOL.to_owned()],
            user_prefix: Some(format!(
                "Team member identity: {}. Your responsibilities: {}.",
                sanitize_reminder_tag(&name),
                sanitize_reminder_tag(responsibilities),
            )),
        })
    }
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
