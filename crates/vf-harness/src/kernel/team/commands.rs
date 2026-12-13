//! The commands a person gives a team: start it, post to its members and stop their runs.
//!
//! Each command commits in one transaction and wakes members only after the commit. The kernel
//! takes the team, the recipients and the runs from the database and never from the request.

use std::path::Path;

use rusqlite::{OptionalExtension, Transaction, params};
use serde_json::{Value, json};
use vf_harness_proto::events::{StopTarget, TeamPreset};
use vf_harness_proto::ext::SandboxMode;
use vf_harness_proto::tree::{OpId, SessionAddr};

use super::mail;
use crate::kernel::{Ack, KernelError, LIVE, SessionKernel, db, lock};
use crate::sandbox::RunPolicy;

/// Key scope of the brief that starts a team. The op of `CreateTeam` names the team through it.
const CREATE_SCOPE: &str = "create";

/// Key scope of the posts a person makes in `team`. The team a post comes from is read back from
/// this prefix.
fn person_scope(team: i64) -> String {
    format!("person:{team}")
}

/// What `CreateTeam` returns: the team, its lead and the brief.
fn created(team: i64, lead: &str, message: i64) -> Value {
    json!({ "team": team, "lead": lead, "message": message })
}

/// The team that the brief `message` started, with its lead, workspace and preset.
fn team_of_brief(
    tx: &Transaction<'_>,
    message: i64,
) -> Result<(i64, i64, String, String, String), KernelError> {
    Ok(tx.query_row(
        "SELECT t.id, s.id, s.uid, s.workspace_root, t.preset
         FROM delivery d JOIN team t ON t.lead_session_id = d.recipient
         JOIN session s ON s.id = t.lead_session_id WHERE d.message_id = ?1",
        [message],
        |row| {
            Ok((
                row.get(0)?,
                row.get(1)?,
                row.get(2)?,
                row.get(3)?,
                row.get(4)?,
            ))
        },
    )?)
}

impl SessionKernel {
    /// Starts a team in `workspace`. One commit writes the lead session and its `main` branch,
    /// the team with `preset`, the lead's member row and the person's first post to the lead.
    /// The lead's first turn starts after the commit. Full access needs a host that opens it.
    pub(in crate::kernel) fn create_team(
        &self,
        op: &OpId,
        workspace: &str,
        preset: TeamPreset,
        brief: &str,
    ) -> Result<Ack, KernelError> {
        let root = Path::new(workspace);
        if !root.is_absolute() || !root.is_dir() {
            return Err(KernelError::Invalid(format!(
                "workspace {workspace} is not an absolute directory"
            )));
        }
        if preset == TeamPreset::Full {
            let full = RunPolicy {
                access: SandboxMode::DangerFullAccess,
                network: true,
            };
            let boundary = self.inner.plugin_host.run_boundary(root, full)?;
            if boundary.mode != SandboxMode::DangerFullAccess {
                return Err(KernelError::Rejected {
                    code: "preset_unavailable",
                    message: "the host does not open full access",
                });
            }
        }
        let (ack, envs, lead) = self.write(|tx| {
            let mut envs = Vec::new();
            if let Some((message, body)) = mail::person_post_of(tx, CREATE_SCOPE, &op.0)? {
                let (team, lead, uid, root, stored) = team_of_brief(tx, message)?;
                if (body.as_str(), root.as_str(), stored.as_str())
                    != (brief, workspace, preset.as_str())
                {
                    return Err(KernelError::Conflict(format!(
                        "op {} started a different team",
                        op.0
                    )));
                }
                let ack = Ack {
                    branch: Some("main".to_owned()),
                    status: Some("created".to_owned()),
                    duplicate: true,
                    result: Some(created(team, &uid, message)),
                    ..Ack::default()
                };
                return Ok((ack, envs, lead));
            }
            let uid = uuid::Uuid::now_v7().to_string();
            let now = db::now_ms();
            tx.execute(
                "INSERT INTO session (uid, workspace_root, created_ms) VALUES (?1, ?2, ?3)",
                params![uid, workspace, now],
            )?;
            let lead = tx.last_insert_rowid();
            tx.execute(
                "INSERT INTO branch (session_id, id, name, head_node_id, rev, updated_ms)
                 VALUES (?1, 'main', 'main', NULL, 0, ?2)",
                params![lead, now],
            )?;
            // The team names its lead and the lead row names the team. The foreign key that
            // ties them is checked at commit.
            tx.execute(
                "INSERT INTO team (lead_session_id, preset, budget) VALUES (?1, ?2, '{}')",
                params![lead, preset.as_str()],
            )?;
            let team = tx.last_insert_rowid();
            tx.execute(
                "INSERT INTO member (session_id, team_id) VALUES (?1, ?2)",
                params![lead, team],
            )?;
            let post = mail::person_post_in_tx(
                tx,
                team,
                CREATE_SCOPE,
                &op.0,
                &["lead".to_owned()],
                brief,
                None,
                false,
                &mut envs,
            )?;
            let ack = Ack {
                branch: Some("main".to_owned()),
                status: Some("created".to_owned()),
                result: Some(created(team, &uid, post.message)),
                ..Ack::default()
            };
            Ok((ack, envs, lead))
        })?;
        self.emit(envs);
        self.wake_team(lead);
        Ok(ack)
    }

    /// Commits a person's post to members of `team` and wakes the members it reached. A busy
    /// member takes it at its next step.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::kernel) fn post(
        &self,
        op: &OpId,
        team: i64,
        targets: &[String],
        body: &str,
        reply_to: Option<i64>,
        needs_reply: bool,
    ) -> Result<Ack, KernelError> {
        let (ack, envs, lead) = self.write(|tx| {
            let lead = super::feed::lead_id(tx, team)?;
            let mut envs = Vec::new();
            let post = mail::person_post_in_tx(
                tx,
                team,
                &person_scope(team),
                &op.0,
                targets,
                body,
                reply_to,
                needs_reply,
                &mut envs,
            )?;
            let ack = Ack {
                status: Some("posted".to_owned()),
                duplicate: post.duplicate,
                result: Some(post.receipt),
                ..Ack::default()
            };
            Ok((ack, envs, lead))
        })?;
        self.emit(envs);
        self.wake_team(lead);
        Ok(ack)
    }

    /// Turns on or off whether `team` takes posts from other teams. The switch is a plain value:
    /// setting it again changes nothing and the last setting wins. Posts already sent keep the
    /// delivery status they got.
    pub(in crate::kernel) fn set_external_inbox(
        &self,
        team: i64,
        enabled: bool,
    ) -> Result<Ack, KernelError> {
        self.write(|tx| {
            super::feed::lead_id(tx, team)?;
            tx.execute(
                "UPDATE team SET receive_external = ?2 WHERE id = ?1",
                params![team, enabled],
            )?;
            Ok(Ack {
                status: Some("updated".to_owned()),
                result: Some(json!({ "team": team, "receive_external": enabled })),
                ..Ack::default()
            })
        })
    }

    /// Stops the runs of `team` that a person picked from a snapshot. Every target must be a
    /// member of the team, or nothing stops. A target stops only while its run still works under
    /// the same id and epoch in this process. A newer turn, an ended run or a run of another
    /// process is skipped with its reason. An accepted stop is a `stopping` team event, and later
    /// posts still wake the member.
    pub(in crate::kernel) fn stop_members(
        &self,
        team: i64,
        targets: &[StopTarget],
    ) -> Result<Ack, KernelError> {
        let (results, stops, envs) = self.write(|tx| {
            super::feed::lead_id(tx, team)?;
            let mut members = Vec::with_capacity(targets.len());
            for target in targets {
                let member: Option<i64> = tx
                    .query_row(
                        "SELECT s.id FROM member m JOIN session s ON s.id = m.session_id
                         WHERE s.uid = ?1 AND m.team_id = ?2",
                        params![target.session, team],
                        |row| row.get(0),
                    )
                    .optional()?;
                let Some(member) = member else {
                    return Err(KernelError::Rejected {
                        code: "not_team_member",
                        message: "a person stops only members of this team",
                    });
                };
                members.push(member);
            }
            let mut results = Vec::with_capacity(targets.len());
            let mut stops = Vec::new();
            let mut envs = Vec::new();
            for (target, member) in targets.iter().zip(members) {
                // The member's run that works now, which a newer turn may have replaced.
                let run: Option<(i64, i64, String)> = tx
                    .query_row(
                        &format!(
                            "SELECT id, epoch, owner FROM run WHERE session_id = ?1
                             AND branch_id = 'main' AND {LIVE} ORDER BY id DESC LIMIT 1"
                        ),
                        [member],
                        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                    )
                    .optional()?;
                let skipped = match run {
                    _ if stops.contains(&target.run) => Some("the run is named twice"),
                    None => Some("the run ended"),
                    Some((id, _, _)) if id != target.run => Some("a newer turn runs"),
                    Some((_, epoch, _)) if epoch != target.epoch => Some("the epoch differs"),
                    Some((_, _, owner)) if owner != self.inner.owner => {
                        Some("another process drives the run")
                    }
                    Some(_) if !lock(&self.inner.live).contains_key(&target.run) => {
                        Some("the run ended")
                    }
                    Some(_) => None,
                };
                let mut result = json!({ "session": target.session, "run": target.run });
                if let Some(reason) = skipped {
                    result["status"] = json!("skipped");
                    result["reason"] = json!(reason);
                } else {
                    let addr = SessionAddr {
                        session: target.session.clone(),
                        branch: "main".to_owned(),
                    };
                    mail::stopped_in_tx(tx, team, member, &addr, target.run, &mut envs)?;
                    result["status"] = json!("stopping");
                    stops.push(target.run);
                }
                results.push(result);
            }
            Ok((results, stops, envs))
        })?;
        self.emit(envs);
        for run in stops {
            // The driver may end on its own first. Then there is nothing left to stop.
            let _ = self.cancel_run(run);
        }
        Ok(Ack {
            status: Some("stopping".to_owned()),
            result: Some(json!({ "targets": results })),
            ..Ack::default()
        })
    }
}
