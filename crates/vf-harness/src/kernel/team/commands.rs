//! The commands a person gives a team: start it, post to its members and stop their runs.
//!
//! Each command commits in one transaction and wakes members only after the commit. The kernel
//! takes the team, the recipients and the runs from the database and never from the request.

use std::path::{Path, PathBuf};

use rusqlite::{OptionalExtension, Transaction, params};
use serde_json::{Value, json};
use vf_harness_proto::events::{ContentPart, Envelope, StopTarget, TeamPreset};
use vf_harness_proto::models::ModelSelection;
use vf_harness_proto::team::{TeamDiffStats, TeamFeedEntry};
use vf_harness_proto::tree::{OpId, SessionAddr};

use super::mail;
use crate::kernel::{Ack, KernelError, LIVE, SessionKernel, blob, db, lock};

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
    /// the team with `preset`, the lead's member row and the person's first post to the lead
    /// with its `attachments`. The lead's first turn starts after the commit. Full access needs
    /// a host that opens it.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::kernel) fn create_team(
        &self,
        op: &OpId,
        workspace: &str,
        preset: TeamPreset,
        brief: &str,
        attachments: &[ContentPart],
        selection: Option<&ModelSelection>,
        session_uid: Option<&str>,
    ) -> Result<Ack, KernelError> {
        let invalid = || {
            KernelError::Invalid(format!("workspace {workspace} is not an absolute directory"))
        };
        let raw = Path::new(workspace);
        if !raw.is_absolute() || !raw.is_dir() {
            return Err(invalid());
        }
        // Store the canonical path so the lead matches sessions that `open` and `PATCH cwd` wrote.
        let root = std::fs::canonicalize(raw).map_err(|_| invalid())?;
        let workspace = root.to_str().ok_or_else(invalid)?;
        if preset == TeamPreset::Full && !self.allows_full_team(&root) {
            return Err(KernelError::Rejected {
                code: "preset_unavailable",
                message: "the host does not open full access",
            });
        }
        let args_json = json!({ "selection": selection, "session_uid": session_uid }).to_string();
        let (ack, envs, lead, promoted) = self.write(|tx| {
            let mut envs = Vec::new();
            let attachments = blob::attachments(tx, attachments)?;
            if let Some((message, body)) = mail::person_post_of(tx, CREATE_SCOPE, &op.0)? {
                let (team, lead, uid, root, stored) = team_of_brief(tx, message)?;
                let started_args: Option<String> = tx.query_row(
                    "SELECT args_json FROM team_creation WHERE team_id = ?1", [team],
                    |row| row.get(0),
                ).optional()?;
                let same_args = started_args.as_deref().map_or(
                    selection.is_none() && session_uid.is_none(), |stored| stored == args_json,
                );
                if !same_args || (body.as_str(), root.as_str(), stored.as_str())
                    != (brief, workspace, preset.as_str())
                    || blob::message_parts(tx, message)? != attachments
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
                return Ok((ack, envs, lead, None));
            }
            let selection = self.validate_team_selection(selection)?;
            let (lead, uid, promoted) = if let Some(uid) = session_uid {
                struct Candidate {
                    id: i64,
                    archived: i64,
                    workspace_root: String,
                    source_workspace: Option<String>,
                    active_branch: String,
                    branches: i64,
                    in_team: bool,
                    has_run: bool,
                    has_nodes: bool,
                }
                let candidate = tx
                    .query_row(
                        "SELECT s.id, s.archived, s.workspace_root, s.source_workspace, s.active_branch,
                                (SELECT COUNT(*) FROM branch WHERE session_id = s.id),
                                EXISTS (SELECT 1 FROM member WHERE session_id = s.id),
                                EXISTS (SELECT 1 FROM run WHERE session_id = s.id),
                                EXISTS (SELECT 1 FROM node WHERE session_id = s.id AND kind <> 'config')
                         FROM session s WHERE s.uid = ?1",
                        [uid],
                        |row| {
                            Ok(Candidate {
                                id: row.get(0)?,
                                archived: row.get(1)?,
                                workspace_root: row.get(2)?,
                                source_workspace: row.get(3)?,
                                active_branch: row.get(4)?,
                                branches: row.get(5)?,
                                in_team: row.get(6)?,
                                has_run: row.get(7)?,
                                has_nodes: row.get(8)?,
                            })
                        },
                    )
                    .optional()?;
                let Some(c) = candidate else {
                    return Err(KernelError::NotFound(format!("session {uid} not found")));
                };
                if c.archived != 0 {
                    return Err(KernelError::NotFound(format!("session {uid} is archived")));
                }
                if c.workspace_root != workspace {
                    return Err(KernelError::Invalid(format!(
                        "session {uid} belongs to a different workspace"
                    )));
                }
                if c.source_workspace.is_some() || self.isolation_of(uid)?.is_some() {
                    return Err(KernelError::Conflict(format!(
                        "session {uid} runs in an isolated worktree"
                    )));
                }
                if c.in_team {
                    return Err(KernelError::Conflict(format!(
                        "session {uid} already belongs to a team"
                    )));
                }
                if c.has_run {
                    return Err(KernelError::Conflict(format!(
                        "session {uid} already has a run"
                    )));
                }
                if c.has_nodes {
                    return Err(KernelError::Conflict(format!(
                        "session {uid} already has messages"
                    )));
                }
                if c.active_branch != "main" || c.branches != 1 {
                    return Err(KernelError::Conflict(format!(
                        "session {uid} is not on a single main branch"
                    )));
                }
                (c.id, uid.to_owned(), Some(uid.to_owned()))
            } else {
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
                (lead, uid, None)
            };
            super::set_initial_selection(tx, lead, &uid, selection.as_ref(), &mut envs)?;
            // The team names its lead and the lead row names the team. The foreign key that
            // ties them is checked at commit.
            tx.execute(
                "INSERT INTO team (lead_session_id, preset, budget) VALUES (?1, ?2, '{}')",
                params![lead, preset.as_str()],
            )?;
            let team = tx.last_insert_rowid();
            tx.execute("INSERT INTO team_creation VALUES (?1, ?2)", params![team, args_json])?;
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
                &attachments,
                None,
                false,
                &[],
                &mut envs,
            )?;
            let ack = Ack {
                branch: Some("main".to_owned()),
                status: Some("created".to_owned()),
                result: Some(created(team, &uid, post.message)),
                ..Ack::default()
            };
            Ok((ack, envs, lead, promoted))
        })?;
        if let Some(uid) = promoted {
            lock(&self.inner.session_approvals).remove(&uid);
        }
        self.emit(envs);
        self.wake_team(lead);
        Ok(ack)
    }

    /// Commits a person's post with its `attachments` to members of `team` and wakes the
    /// members it reached. A busy member takes it at its next step.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::kernel) fn post(
        &self,
        op: &OpId,
        team: i64,
        targets: &[String],
        body: &str,
        attachments: &[ContentPart],
        reply_to: Option<i64>,
        needs_reply: bool,
        selected_ids: &[String],
    ) -> Result<Ack, KernelError> {
        let (ack, envs, lead) = self.write(|tx| {
            let lead = super::feed::lead_id(tx, team)?;
            let mut envs = Vec::new();
            let attachments = blob::attachments(tx, attachments)?;
            let post = mail::person_post_in_tx(
                tx,
                team,
                &person_scope(team),
                &op.0,
                targets,
                body,
                &attachments,
                reply_to,
                needs_reply,
                selected_ids,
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
        self.wake_live_human_inbound()?;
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
    /// the same ID in this process, with a positive snapshot epoch at most the current epoch.
    /// A skipped target reports its reason. An accepted stop logs a `stopping` team event. Later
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
                    Some((_, epoch, _)) if target.epoch <= 0 || epoch < target.epoch => Some("the epoch differs"),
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

pub(super) fn member_id(
    conn: &rusqlite::Connection,
    team: i64,
    member: &str,
) -> Result<i64, KernelError> {
    conn.query_row(
        "SELECT m.session_id FROM member m JOIN session s ON s.id = m.session_id
         WHERE m.team_id = ?1 AND (s.uid = ?2 OR (m.started_by IS NOT NULL AND s.title = ?2 COLLATE NOCASE))
         ORDER BY (s.uid = ?2) DESC, m.session_id LIMIT 1",
        params![team, member], |row| row.get(0),
    ).optional()?.ok_or_else(|| KernelError::NotFound(format!("member {member} not found in team {team}")))
}

pub(super) struct Retirement {
    uid: String,
    pub(super) stats: TeamDiffStats,
    pub(super) applied: bool,
}

impl Retirement {
    fn value(&self) -> Value {
        json!({"member": self.uid, "status": "exited", "applied": self.applied, "diff_stats": self.stats})
    }
}

impl SessionKernel {
    pub async fn retire_team_member(
        &self,
        team: i64,
        member: &str,
        apply_first: bool,
    ) -> Result<Ack, KernelError> {
        let (lead, shared, id, uid) = self.with_db(|conn| {
            let lead = super::feed::lead_id(conn, team)?;
            let shared: String = conn.query_row(
                "SELECT workspace_root FROM session WHERE id = ?1",
                [lead],
                |row| row.get(0),
            )?;
            let id = member_id(conn, team, member)?;
            let uid: String =
                conn.query_row("SELECT uid FROM session WHERE id = ?1", [id], |row| {
                    row.get(0)
                })?;
            Ok((lead, PathBuf::from(shared), id, uid))
        })?;
        let lease = self.writer_lease(&shared).await?;
        let kernel = self.clone();
        tokio::task::spawn_blocking(move || {
            let _lease = lease;
            let admission = kernel.try_member_admission(&uid)?.ok_or_else(|| {
                KernelError::Busy("the member is opening a turn or updating its workspace".into())
            })?;
            let outcome = (|| {
                let previous = kernel.with_db(|conn| {
                    check_retirement(conn, id)?;
                    let previous = retirement_of(conn, id, &uid)?;
                    if apply_first && previous.is_none() {
                        super::copies::check_patch_admission(conn, id)?;
                    }
                    Ok(previous)
                })?;
                let retirement = if let Some(previous) = previous {
                    previous
                } else {
                    let patch = kernel.read_member_patch(&uid)?.map(|(patch, _)| patch);
                    let ledger = kernel.with_db(|conn| super::copies::applied_patch(conn, id))?;
                    let mut applied = patch
                        .as_ref()
                        .is_some_and(|patch| ledger.0.as_ref() == Some(&patch.hash));
                    let mut merged = None;
                    if let Some(patch) = &patch
                        && apply_first
                        && !applied
                        && patch.stats.files > 0
                    {
                        let (result, record) = patch.apply(&shared, &ledger, false)?;
                        if !result.applied {
                            let paths = result.conflicts.join(", ");
                            return Err(KernelError::Conflict(if paths.is_empty() {
                                result.message
                            } else {
                                format!("{} ({paths})", result.message)
                            }));
                        }
                        applied = true;
                        merged = record;
                    }
                    let retired = Retirement {
                        uid: uid.clone(),
                        applied,
                        stats: match patch {
                            Some(patch) => patch.stats,
                            None => kernel.with_db(|conn| super::feed::recorded_stats(conn, id))?,
                        },
                    };
                    let envs = kernel.write(|tx| {
                        check_retirement(tx, id)?;
                        if let Some(merged) = &merged {
                            merged.record(tx, id)?;
                        }
                        commit_retirement(tx, team, id, &retired)
                    })?;
                    kernel.emit(envs);
                    retired
                };
                kernel.stop_all_jobs_sync(&uid);
                kernel.cancel_session_reviews(&uid);
                kernel.remove_copy(&uid)?;
                Ok(Ack {
                    status: Some("exited".to_owned()),
                    result: Some(retirement.value()),
                    ..Ack::default()
                })
            })();
            drop(admission);
            kernel.wake_team(lead);
            outcome
        })
        .await
        .map_err(|err| KernelError::Io(std::io::Error::other(err)))?
    }
}

impl SessionKernel {
    /// Retires `member` for the lead's `retire_member` call. Without `apply_first` the member's
    /// run in this process stops first and its waiting posts are refused. With `apply_first` a
    /// working member is never stopped: a run that has no waiting post gets a short time to end
    /// on its own, and the call fails with what the lead can do instead.
    pub(in crate::kernel) async fn retire_team_member_from_lead(
        &self,
        team: i64,
        member: &str,
        apply_first: bool,
        cancel: &mut tokio::sync::watch::Receiver<bool>,
    ) -> Result<Ack, KernelError> {
        let (id, uid) = self.with_db(|conn| {
            let id = member_id(conn, team, member)?;
            let uid: String =
                conn.query_row("SELECT uid FROM session WHERE id = ?1", [id], |row| row.get(0))?;
            Ok((id, uid))
        })?;
        let still_running = || {
            KernelError::Busy(format!(
                "member {member} is still running. Call wait_for to wait for its report, or call \
                 retire_member with apply_first: false to stop and discard its run"
            ))
        };
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut stopped = false;
        loop {
            // Listen before reading the run, so an end between the read and the wait still wakes.
            let closed = self.inner.run_closed.notified();
            tokio::pin!(closed);
            closed.as_mut().enable();
            let run: Option<(i64, String)> = self.with_db(|conn| {
                Ok(conn
                    .query_row(
                        &format!(
                            "SELECT id, owner FROM run WHERE session_id = ?1 AND {LIVE}
                             ORDER BY id DESC LIMIT 1"
                        ),
                        [id],
                        |row| Ok((row.get(0)?, row.get(1)?)),
                    )
                    .optional()?)
            })?;
            let Some((run, owner)) = run else {
                break;
            };
            if apply_first {
                if self.with_db(|conn| mail::waiting(conn, id))? {
                    return Err(still_running());
                }
            } else if !stopped && owner == self.inner.owner {
                let addr = SessionAddr {
                    session: uid.clone(),
                    branch: "main".to_owned(),
                };
                let envs = self.write(|tx| {
                    let mut envs = Vec::new();
                    mail::refuse_in_tx(tx, team, id, &addr, "the member retired", &mut envs)?;
                    mail::stopped_in_tx(tx, team, id, &addr, run, &mut envs)?;
                    Ok(envs)
                })?;
                self.emit(envs);
                // The driver may end on its own first. Then there is nothing left to stop.
                let _ = self.cancel_run(run);
                stopped = true;
            }
            tokio::select! {
                biased;
                () = async {
                    if cancel.wait_for(|stop| *stop).await.is_err() {
                        std::future::pending::<()>().await;
                    }
                } => return Err(KernelError::Busy("the retire_member call was cancelled".into())),
                () = &mut closed => {}
                () = tokio::time::sleep_until(deadline) => return Err(still_running()),
            }
        }
        self.retire_team_member(team, member, apply_first).await
    }

    /// Hands off an idle member in place for the lead's `handoff_member` call. Rejects running
    /// members with `busy`, settles dangling tool calls, generates a checkpoint (using the
    /// requested model if `selection` is given), atomically commits model switch, checkpoint, and
    /// optional follow-up prompt in one write transaction, and wakes the team if mail is pending.
    pub(in crate::kernel) async fn handoff_team_member_from_lead(
        &self,
        team: i64,
        lead_session: i64,
        call_node: i64,
        args: &crate::builtin::team::HandoffMemberArgs,
    ) -> Result<Value, KernelError> {
        let (id, uid, name) = self.with_db(|conn| {
            let id = member_id(conn, team, &args.member)?;
            let allowed: bool = conn.query_row(
                "SELECT m.started_by IS NOT NULL AND m.status = 'active' AND NOT s.archived
                 FROM member m JOIN session s ON s.id = m.session_id WHERE m.session_id = ?1",
                [id], |row| row.get(0),
            )?;
            if !allowed {
                return Err(KernelError::Rejected {
                    code: "member_session", message: "hand off an idle member that is not retired",
                });
            }
            let (uid, name) = conn.query_row("SELECT uid, title FROM session WHERE id = ?1", [id],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)))?;
            Ok((id, uid, name))
        })?;
        let validated_selection = self.validate_team_selection(args.selection.as_ref())?;
        let member_addr = SessionAddr { session: uid.clone(), branch: "main".to_owned() };
        let (mut base, prep_envs) = self.write(|tx| {
            super::admit_member_context_write(tx, id, "main")?;
            if crate::kernel::active_run(tx, id, "main")?.is_some() {
                return Err(KernelError::Busy(format!(
                    "member {name} is still running. Wait for it to finish or call wait_for before handoff_member."
                )));
            }
            let mut envs = Vec::new();
            crate::kernel::settle_dangling_calls_and_cas(tx, id, &member_addr, &mut envs)?;
            let sel_override = validated_selection.clone().map(Some);
            Ok((self.build_handoff_base_in(tx, &member_addr, id, None, sel_override)?, envs))
        })?;
        self.emit(prep_envs);
        self.refresh_workspace_plugins(&member_addr).await?;
        let snap = self.pin_workspace(&member_addr)?;
        let mut note = self.generate_handoff_with_options(
            &member_addr, &snap, &[], &base, None, None,
            crate::kernel::hooks::FallbackPolicy::OverflowOrFormat, false,
            args.note.as_deref(), args.prompt.as_deref(),
        ).await?;
        let empty_copies = std::collections::HashMap::new();
        let (ack, message_id, wake, envs) = self.write(|tx| {
            let commit_team = super::admit_member_context_write(tx, id, "main")?;
            if base.head.is_none() || crate::kernel::tree::branch(tx, id, &member_addr)?.rev != base.rev
                || crate::kernel::active_run(tx, id, "main")?.is_some()
            {
                return Err(KernelError::Stale("handoff_member needs an unchanged idle member branch".into()));
            }
            let mut envs = Vec::new();
            if let Some(sel) = validated_selection.as_ref() {
                let b = crate::kernel::tree::branch(tx, id, &member_addr)?;
                let full = crate::kernel::tree::path(tx, &member_addr.session, b.head)?;
                if self.model_selection(&full).ok().flatten().as_ref() != Some(sel) {
                    let (cfg_ack, cfg_envs) = Self::append_config_unchecked(tx, id, &member_addr, &b, None, "", json!({
                        "source": crate::kernel::model::MODEL_SELECTION_SOURCE, "model": sel.model, "effort": sel.effort,
                    }))?;
                    envs.extend(cfg_envs);
                    envs.push(mail::member_event(tx, team, id, &member_addr, "member_model",
                        json!({ "model": sel.model, "effort": sel.effort }), None)?);
                    base.head = cfg_ack.node;
                    base.rev += 1;
                }
            }
            if let Some(tid) = commit_team {
                let state = Self::team_state_section(tx, tid, id, &empty_copies)?;
                note.body = crate::kernel::handoff::append_team_state(&note.body, &state);
            }
            let (ack, handoff_envs) = Self::commit_handoff(tx, &member_addr, None, &base, &note)?;
            envs.extend(handoff_envs);
            envs.push(mail::member_event(tx, team, id, &member_addr, "team_handoff", json!({ "node": ack.node }), None)?);
            let msg_id = if let Some(prompt) = args.prompt.as_deref() {
                Some(mail::handoff_prompt_in_tx(tx, team, call_node, id, &uid, prompt, args.needs_reply.unwrap_or(true), &mut envs)?)
            } else {
                None
            };
            let wake = msg_id.is_some() || crate::kernel::hooks::has_pending_team_mail(tx, id)?;
            Ok((ack, msg_id, wake, envs))
        })?;
        self.emit(envs);
        if wake { self.wake_team(lead_session); }
        let mut receipt = json!({
            "member": uid, "name": name, "handoff_node": ack.node,
            "model": base.selection.as_ref().map(|s| s.model.as_str()),
        });
        if let Some(fb) = note.author.get("fallback").and_then(Value::as_str) {
            receipt["fallback"] = json!(fb);
            receipt["fallback_note"] = json!("The checkpoint was written without a model summary.");
        }
        if let Some(msg) = message_id { receipt["message"] = json!(msg); }
        Ok(receipt)
    }
}

fn check_retirement(conn: &rusqlite::Connection, session: i64) -> Result<(), KernelError> {
    let allowed: bool = conn.query_row(
        "SELECT m.started_by IS NOT NULL AND NOT s.archived FROM member m
         JOIN session s ON s.id = m.session_id WHERE m.session_id = ?1",
        [session],
        |row| row.get(0),
    )?;
    if !allowed {
        return Err(KernelError::Rejected {
            code: "member_session",
            message: "retire an active member other than the lead",
        });
    }
    super::copies::check_member_idle(conn, session)
}

pub(super) fn retirement_of(
    conn: &rusqlite::Connection,
    id: i64,
    uid: &str,
) -> Result<Option<Retirement>, KernelError> {
    let previous: Option<(bool, String)> = conn
        .query_row(
            "SELECT applied, diff_stats_json FROM team_retirement WHERE session_id = ?1",
            [id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    previous
        .map(|(applied, raw)| {
            let stats =
                serde_json::from_str(&raw).map_err(|err| KernelError::Invalid(err.to_string()))?;
            Ok(Retirement {
                uid: uid.to_owned(),
                applied,
                stats,
            })
        })
        .transpose()
}

fn commit_retirement(
    tx: &Transaction<'_>,
    team: i64,
    id: i64,
    retired: &Retirement,
) -> Result<Vec<Envelope>, KernelError> {
    let Retirement {
        uid,
        applied,
        stats,
    } = retired;
    let mut envs = Vec::new();
    let at_ms = db::now_ms();
    let raw = serde_json::to_string(&stats).map_err(|err| KernelError::Invalid(err.to_string()))?;
    tx.execute(
        "INSERT INTO team_retirement VALUES (?1, ?2, ?3, ?4)",
        params![id, at_ms, applied, raw],
    )?;
    tx.execute(
        "UPDATE member SET status = 'exited', wait_for = NULL WHERE session_id = ?1",
        [id],
    )?;
    let addr = SessionAddr {
        session: uid.clone(),
        branch: "main".to_owned(),
    };
    super::mail::acknowledge_closed_recipients(
        None, tx, None, Some(id), super::mail::AckMode::Closed, &mut envs,
    )?;
    super::mail::refuse_in_tx(tx, team, id, &addr, "the member retired", &mut envs)?;
    let entry = TeamFeedEntry::Run {
        member: uid.clone(),
        run: 0,
        status: "retired".to_owned(),
        at_ms,
        seq: None,
        applied: Some(*applied),
        diff_stats: Some(*stats),
        error: None,
    };
    envs.push(mail::member_event(
        tx,
        team,
        id,
        &addr,
        "member_retired",
        json!({ "entry": entry }),
        None,
    )?);
    Ok(envs)
}
