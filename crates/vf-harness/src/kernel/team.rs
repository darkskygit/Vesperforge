//! Team membership as the kernel enforces it.
//!
//! A session is a member when the `member` table names it. The row is written with the session
//! and never changes, so the identity always comes from the database and never from a request.

use std::path::{Path, PathBuf};

use rusqlite::{Connection, OptionalExtension, Transaction, params};
use serde_json::json;
use vf_harness_proto::events::Envelope;
use vf_harness_proto::ext::SandboxMode;

use super::{KernelError, SessionKernel, db};
use crate::builtin::team::StartArgs;
use crate::ext::ToolOutput;
use crate::sandbox::RunPolicy;

pub(super) mod budget;
mod commands;
pub(super) mod copies;
mod feed;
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
         WHERE d.status = 'delivered' AND (m.team_id = ?1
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

/// Starts a member of the team that `lead` leads, for its call `call_node`. In this transaction
/// the member gets its session, its `main` branch and its member row, and the brief goes to it as
/// its first post. The member starts with nothing else: no history of the lead and no copy of
/// anything the lead saw. A call that already started a member returns its first receipt, and
/// fails when its arguments changed. Returns the tool output and whether `prepared` was used.
pub(in crate::kernel) fn start_member_in_tx(
    tx: &Transaction<'_>,
    lead: i64,
    call_node: i64,
    args: &StartArgs,
    prepared: Option<&PreparedCopy>,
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
    let lead_workspace: String = tx.query_row(
        "SELECT workspace_root FROM session WHERE id = ?1",
        [lead],
        |row| row.get(0),
    )?;
    let started: Option<(String, String, String)> = tx
        .query_row(
            "SELECT s.uid, s.title, s.workspace_root FROM member m JOIN session s ON s.id = m.session_id
             WHERE m.started_by = ?1 AND m.source_node = ?2",
            params![lead, call_node],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()?;
    if let Some((uid, name, member_workspace)) = started {
        let brief = mail::post_of(tx, call_node)?;
        let out = match brief {
            Some((message, brief))
                if name == args.name
                    && brief == args.brief
                    && (member_workspace != lead_workspace) == args.copy =>
            {
                receipt(&uid, &name, message)
            }
            _ => ToolOutput::error("this call already started a different member"),
        };
        return Ok((out, false));
    }
    let (uid, workspace, used_copy) = if args.copy {
        let Some(copy) = prepared else {
            return Err(KernelError::Invalid(
                "member copy must be prepared before starting the member".to_owned(),
            ));
        };
        let workspace = copy
            .root
            .to_str()
            .ok_or_else(|| KernelError::Invalid("member copy path is not UTF-8".to_owned()))?
            .to_owned();
        (copy.uid.clone(), workspace, true)
    } else {
        (uuid::Uuid::now_v7().to_string(), lead_workspace, false)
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
    tx.execute(
        "INSERT INTO member (session_id, team_id, started_by, source_node) VALUES (?1, ?2, ?3, ?4)",
        params![member, team, lead, call_node],
    )?;
    let message = mail::brief_in_tx(tx, team, call_node, member, &uid, &args.brief, envs)?;
    Ok((receipt(&uid, &args.name, message), used_copy))
}

fn receipt(uid: &str, name: &str, message: i64) -> ToolOutput {
    ToolOutput::ok(json!({ "member": uid, "name": name, "message": message }).to_string())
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
