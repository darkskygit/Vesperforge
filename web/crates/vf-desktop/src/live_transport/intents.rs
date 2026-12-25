use crate::http_sse::HttpRequest;
use crate::image_io;
use serde_json::{Value, json};
use std::time::Duration;
use vf_harness_proto::events::{ActionResponse, KernelCommand};
use vf_harness_proto::jobs::JobView;
use vf_harness_proto::search::SearchResponse;
use vf_harness_proto::session::SessionSummary;
use vf_harness_proto::tree::{OpId, SessionAddr};
use vf_web::app::{UiEvent, VfWebApp};
use vf_web::composer::AttachmentUploadState;
use vf_web::state::{
    ClientIntent, ConnectionStatus, ContextProbeResult, FsDirsResponse, SkillEntry, ThemePreference,
};

use super::fetch::{
    AfterLoad, active_branch_id, active_session_uid, branch_path, command_accepted,
    command_failure, extract_cmd_addr, extract_error_message, parse_action_response,
    push_danger_toast, session_path, to_json_bytes, url_encode, wall_now_ms,
};
use super::{
    ConnectionTarget, FenceScope, HostEffect, HttpOutcome, HttpSettle, LiveTransport,
    MAX_BLOB_BYTES, NavigateAction, WorkerTask, classify_navigate_url,
};

impl LiveTransport {
    pub(super) fn dispatch_and_execute(&mut self, app: &mut VfWebApp, event: UiEvent) {
        let f = app.dispatch_ui_event(event);
        if !f.is_empty() {
            self.execute_intents(app, f);
        }
    }
    pub fn execute_intents(&mut self, app: &mut VfWebApp, intents: Vec<ClientIntent>) {
        let g = self.address_generation;
        for i in intents {
            self.execute_one(app, i, g);
        }
        self.sync_member_peek(app);
    }

    /// Settles the pending send `op` from its reply and stores the drafts that changed.
    fn settle_message(
        &mut self,
        app: &mut VfWebApp,
        op: &str,
        d: Option<&Value>,
        res: &HttpOutcome,
    ) {
        let ok = res.ok && command_accepted(d);
        let retry = !ok
            && (d.is_none()
                || res.status == 0
                || res.status >= 500
                || d.and_then(|v| v.get("code"))
                    .and_then(Value::as_str)
                    .is_some_and(|c| c == "internal" || c.starts_with("http_5")));
        app.handle_prompt_response(
            op,
            ok,
            retry,
            command_failure(d, res.status).as_deref(),
            d.and_then(|v| v.get("run")).and_then(Value::as_i64),
        );
        self.flush_drafts(app, false);
    }

    fn send_projected_command(
        &mut self,
        app: &mut VfWebApp,
        intent: &ClientIntent,
        g: u64,
        scope: FenceScope,
        reload: bool,
    ) {
        let Ok(proj) = intent.project(&mut app.state) else {
            return;
        };
        if proj.get("kind").and_then(Value::as_str) == Some("stale_host_view") {
            push_danger_toast(
                app,
                "This action needs a current view. Refresh and try again.",
            );
            return;
        }
        let Some(cmd) = proj.get("command") else {
            return;
        };
        let (ty, op, addr) = (
            cmd.get("type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            cmd.get("op")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            extract_cmd_addr(cmd),
        );
        // A message keeps its own address, so only a command on a view needs that view.
        if !matches!(scope, FenceScope::Generation) && !self.check_fence(app, g, &scope) {
            app.state.release_sandbox_op(&op);
            return;
        }
        let stale_op = op.clone();
        let is_message = ty == "prompt" || ty == "steer";
        self.request_http(
            g,
            scope,
            false,
            true,
            "POST",
            "/v1/commands",
            to_json_bytes(cmd),
            None,
            Some(Box::new(move |this, app, res| {
                let d: Option<Value> = serde_json::from_str(&res.text).ok();
                // A message keeps its own address, so its reply settles it from any view.
                if is_message {
                    this.settle_message(app, &stale_op, d.as_ref(), &res);
                    return true;
                }
                let resp = parse_action_response(&res.text, d.as_ref(), res.status);
                let failed = !matches!(resp, ActionResponse::Accepted { .. });
                if failed {
                    app.state.release_sandbox_op(&stale_op);
                }
                failed
            })),
            Box::new(move |this, app, res| {
                let d: Option<Value> = serde_json::from_str(&res.text).ok();
                if is_message {
                    this.settle_message(app, &op, d.as_ref(), &res);
                    return true;
                }
                let resp = parse_action_response(&res.text, d.as_ref(), res.status);
                let (stale, acc) = (
                    matches!(resp, ActionResponse::StaleView { .. }),
                    !matches!(resp, ActionResponse::Rejected { .. }),
                );
                let team_id = app.active_team_id();
                let worker_target = team_id.is_some()
                    && addr
                        .as_ref()
                        .is_some_and(|(sid, _)| active_session_uid(app) != *sid);
                if !worker_target {
                    app.handle_action_response(Some(&op), resp);
                }
                if res.status != 401
                    && !this.address_loading
                    && (stale || (reload && (acc || worker_target)))
                {
                    if let Some(tid) = team_id {
                        this.load_team_snapshot(app, tid, true);
                    } else if let Some((sid, bid)) = addr
                        && active_session_uid(app) == sid
                        && active_branch_id(app) == bid
                    {
                        this.load_branch_snapshot(app, &sid, &bid, AfterLoad::Nothing);
                    }
                }
                true
            }),
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn send_update_session(
        &self,
        g: u64,
        sid: String,
        rev: u64,
        title: Option<String>,
        archived: Option<bool>,
        cwd: Option<String>,
        force: bool,
    ) {
        let mut body = json!({ "expected_meta_rev": rev });
        if let Some(o) = body.as_object_mut() {
            if let Some(t) = title {
                o.insert("title".to_owned(), Value::String(t));
            }
            if let Some(a) = archived {
                o.insert("archived".to_owned(), Value::Bool(a));
            }
            if let Some(c) = cwd {
                o.insert("cwd".to_owned(), Value::String(c));
            }
            if force {
                o.insert("force".to_owned(), Value::Bool(true));
            }
        }
        self.request_http(
            g,
            FenceScope::Generation,
            false,
            true,
            "PATCH",
            &session_path(&sid),
            to_json_bytes(&body),
            None,
            Some(Box::new(move |this, app, res| {
                if !res.ok {
                    return false;
                }
                this.dispatch_and_execute(
                    app,
                    if archived.is_none() {
                        UiEvent::SessionsStale
                    } else {
                        UiEvent::SessionArchiveStale
                    },
                );
                true
            })),
            Box::new(move |this, app, res| {
                if res.ok
                    && let Ok(summary) = serde_json::from_str::<SessionSummary>(&res.text)
                    && summary.uid == sid
                {
                    this.dispatch_and_execute(
                        app,
                        UiEvent::SessionUpdated {
                            summary,
                            archive_requested: archived == Some(true),
                        },
                    );
                } else {
                    let code = serde_json::from_str::<Value>(&res.text)
                        .ok()
                        .and_then(|v| v.get("code").and_then(Value::as_str).map(ToOwned::to_owned));
                    this.dispatch_and_execute(
                        app,
                        UiEvent::SessionUpdateFailed {
                            session_uid: sid,
                            code,
                            message: extract_error_message(&res.text, res.status),
                        },
                    );
                }
                true
            }),
        );
    }

    pub(super) fn open_new_session(
        &mut self,
        g: u64,
        cwd: String,
        worktree: bool,
        after: AfterLoad,
    ) {
        let is_compose = matches!(after, AfterLoad::Compose(..));
        if is_compose {
            if self.composing_new_session {
                return;
            }
            self.composing_new_session = true;
        }
        let body = if worktree {
            json!({ "cwd": cwd, "worktree": true })
        } else {
            json!({ "cwd": cwd })
        };
        let on_stale = is_compose.then(|| {
            Box::new(|this: &mut LiveTransport, _: &mut VfWebApp, _| {
                this.composing_new_session = false;
                false
            }) as HttpSettle
        });
        self.request_http(
            g,
            FenceScope::Generation,
            false,
            true,
            "POST",
            "/v1/sessions",
            to_json_bytes(&body),
            None,
            on_stale,
            Box::new(move |this, app, res| {
                if is_compose {
                    this.composing_new_session = false;
                }
                let d: Option<Value> = serde_json::from_str(&res.text).ok();
                let opened = res
                    .ok
                    .then(|| {
                        d.as_ref()
                            .and_then(|v| v.get("session"))
                            .and_then(Value::as_str)
                    })
                    .flatten();
                let branch = d
                    .as_ref()
                    .and_then(|v| v.get("branch"))
                    .and_then(Value::as_str)
                    .unwrap_or("main");
                let message = extract_error_message(&res.text, res.status);
                match (opened, after) {
                    (Some(sid), after) => this.load_branch_snapshot(app, sid, branch, after),
                    (None, _) => {
                        this.dispatch_and_execute(
                            app,
                            UiEvent::SessionCreateFailed {
                                message: message.clone(),
                            },
                        );
                        if res.status != 401 && app.state.session.is_none() && app.team.is_none() {
                            this.boot_default_session(Some(message));
                        }
                    }
                }
                true
            }),
        );
    }

    pub(super) fn execute_one(&mut self, app: &mut VfWebApp, intent: ClientIntent, g: u64) {
        let (sid, bid) = (active_session_uid(app), active_branch_id(app));
        match intent {
            ClientIntent::Submit { .. } => {
                self.prune_pending_uploads(app);
                self.send_projected_command(app, &intent, g, FenceScope::Generation, false);
            }
            ClientIntent::AnswerUser { .. } => {
                self.send_projected_command(app, &intent, g, FenceScope::Generation, false)
            }
            ClientIntent::SelectModel {
                ref session_uid,
                ref branch_id,
                ..
            }
            | ClientIntent::SetContextConfig {
                ref session_uid,
                ref branch_id,
                ..
            }
            | ClientIntent::Compact {
                ref session_uid,
                ref branch_id,
                ..
            } => {
                let scope = match app.active_team_id() {
                    Some(team_id) => FenceScope::Team {
                        team_id,
                        lead_uid: sid.clone(),
                    },
                    None => FenceScope::Branch {
                        session_uid: session_uid.clone(),
                        branch_id: branch_id.clone(),
                    },
                };
                self.send_projected_command(app, &intent, g, scope, true);
            }
            ClientIntent::SandboxAllowOnce { .. }
            | ClientIntent::SandboxKeepDenied { .. }
            | ClientIntent::TogglePluginDisabled { .. }
            | ClientIntent::RetryPlugin { .. }
            | ClientIntent::TrustPlugin { .. }
            | ClientIntent::CancelPluginTrust { .. }
            | ClientIntent::ReloadPlugin { .. } => self.send_projected_command(
                app,
                &intent,
                g,
                FenceScope::Branch {
                    session_uid: sid,
                    branch_id: bid,
                },
                false,
            ),
            ClientIntent::ResolveApproval { approval, decision } => self.post(
                g,
                FenceScope::Generation,
                "/v1/commands",
                to_json_bytes(&KernelCommand::Resolve {
                    approval: approval.clone(),
                    decision,
                }),
                true,
                Box::new(move |this, app, res| {
                    let d: Option<Value> = serde_json::from_str(&res.text).ok();
                    let ok = res.ok && command_accepted(d.as_ref());
                    this.dispatch_and_execute(
                        app,
                        UiEvent::ApprovalResolved {
                            approval,
                            decision,
                            ok,
                            message: (!ok)
                                .then(|| command_failure(d.as_ref(), res.status))
                                .flatten(),
                        },
                    );
                    true
                }),
            ),
            ClientIntent::StopRun {
                session_uid,
                branch_id,
                ..
            } => self.post(
                g,
                FenceScope::Generation,
                "/v1/commands",
                to_json_bytes(&KernelCommand::Cancel {
                    addr: SessionAddr {
                        session: session_uid,
                        branch: branch_id,
                    },
                }),
                true,
                Box::new(|_, app, res| {
                    let d = serde_json::from_str(&res.text).ok();
                    app.handle_action_response(
                        None,
                        parse_action_response(&res.text, d.as_ref(), res.status),
                    );
                    true
                }),
            ),
            ClientIntent::ForkBranch {
                session_uid,
                branch_id,
                node_id,
                new_branch_name,
                op_id,
            } if !self.address_loading && sid == session_uid && bid == branch_id => {
                self.address_generation = self.address_generation.saturating_add(1);
                let fork_op = op_id.clone();
                let body = to_json_bytes(&KernelCommand::Fork {
                    addr: SessionAddr {
                        session: session_uid.clone(),
                        branch: branch_id,
                    },
                    op: OpId(op_id),
                    at: node_id,
                    name: new_branch_name,
                });
                self.post(
                    self.address_generation,
                    FenceScope::Generation,
                    "/v1/commands",
                    body,
                    true,
                    Box::new(move |this, app, res| {
                        let d: Option<Value> = serde_json::from_str(&res.text).ok();
                        if res.ok
                            && command_accepted(d.as_ref())
                            && let Some(b) = d
                                .as_ref()
                                .and_then(|v| v.get("branch"))
                                .and_then(Value::as_str)
                        {
                            this.load_branch_snapshot(app, &session_uid, b, AfterLoad::Nothing);
                        } else {
                            app.handle_action_response(
                                Some(&fork_op),
                                parse_action_response(&res.text, d.as_ref(), res.status),
                            );
                        }
                        true
                    }),
                );
            }
            ClientIntent::FileRollback {
                session_uid,
                branch_id,
                plan_id,
                plan_fp,
                choices,
                op_id,
            } => self.post(
                g,
                FenceScope::Generation,
                "/v1/commands",
                to_json_bytes(&KernelCommand::FileRollback {
                    addr: SessionAddr {
                        session: session_uid,
                        branch: branch_id,
                    },
                    op: OpId(op_id.clone()),
                    plan_id,
                    plan_fp,
                    choices,
                }),
                true,
                Box::new(move |_, app, res| {
                    let ok =
                        res.ok && command_accepted(serde_json::from_str(&res.text).ok().as_ref());
                    app.handle_rollback_apply_response(
                        &op_id,
                        ok,
                        if res.text.is_empty() {
                            "{\"code\":\"transport\",\"message\":\"Request failed\"}"
                        } else {
                            &res.text
                        },
                    );
                    true
                }),
            ),
            ClientIntent::StopJobs {
                session_uid,
                job_id,
            } => {
                let path = match &job_id {
                    Some(id) => format!(
                        "{}/jobs/{}/stop",
                        session_path(&session_uid),
                        url_encode(id)
                    ),
                    None => format!("{}/jobs/stop", session_path(&session_uid)),
                };
                self.post(
                    g,
                    FenceScope::Generation,
                    &path,
                    to_json_bytes(&json!({})),
                    true,
                    Box::new(move |this, app, res| {
                        if active_session_uid(app) != session_uid {
                            if res.ok {
                                this.dispatch_and_execute(app, UiEvent::SessionsStale);
                            }
                            return res.ok;
                        }
                        #[derive(serde::Deserialize)]
                        struct W {
                            #[serde(default)]
                            jobs: Vec<JobView>,
                        }
                        let out = if !res.ok {
                            Err(extract_error_message(&res.text, res.status))
                        } else if job_id.is_some() {
                            serde_json::from_str::<JobView>(&res.text)
                                .map(|j| vec![j])
                                .map_err(|e| e.to_string())
                        } else {
                            serde_json::from_str::<W>(&res.text)
                                .map(|w| w.jobs)
                                .map_err(|e| e.to_string())
                        };
                        app.finish_stopping_jobs(job_id.as_deref(), out);
                        true
                    }),
                );
            }
            ClientIntent::RefreshJobs {
                session_uid,
                branch_id,
                revision,
            } => self.get(
                g,
                FenceScope::Session {
                    session_uid: session_uid.clone(),
                },
                &branch_path(&session_uid, &branch_id),
                true,
                Box::new(move |_, app, res| {
                    #[derive(serde::Deserialize)]
                    struct W {
                        #[serde(default)]
                        jobs: Vec<JobView>,
                    }
                    app.refresh_jobs(
                        revision,
                        res.ok
                            .then(|| serde_json::from_str::<W>(&res.text).ok().map(|s| s.jobs))
                            .flatten(),
                    );
                    true
                }),
            ),
            ClientIntent::CheckoutBranch {
                session_uid,
                branch_id,
            } => {
                self.flush_drafts(app, true);
                self.load_branch_snapshot(app, &session_uid, &branch_id, AfterLoad::Nothing);
            }
            ClientIntent::OpenTeam { team_id } => {
                self.flush_drafts(app, true);
                self.load_team_snapshot(app, team_id, false);
            }
            ClientIntent::ClearSessionAddress if g == self.address_generation => {
                self.flush_drafts(app, true);
                self.close_all_streams();
                app.clear_peek_stream();
                self.address_loading = false;
                self.address_generation = self.address_generation.saturating_add(1);
                self.connect_global_plugins_stream();
            }
            ClientIntent::ReconnectStream if g == self.address_generation => {
                self.failed_images.clear();
                self.close_all_streams();
                match self.connection_target.clone() {
                    Some(ConnectionTarget::Team { team }) => {
                        self.load_team_snapshot(app, team, false)
                    }
                    Some(ConnectionTarget::Branch { session, branch }) => {
                        self.load_branch_snapshot(app, &session, &branch, AfterLoad::Nothing)
                    }
                    Some(ConnectionTarget::GlobalPlugins) => {
                        self.connect_global_plugins_stream();
                        self.fetch_global_settings(g);
                    }
                    None => self.boot(app, None),
                }
            }
            ClientIntent::LoadSessions => self.fetch_session_list(g, false),
            ClientIntent::LoadArchivedSessions => self.fetch_session_list(g, true),
            ClientIntent::NewSession { cwd } => {
                self.open_new_session(g, cwd, false, AfterLoad::Nothing)
            }
            ClientIntent::NewWorktreeSession { cwd } => {
                self.open_new_session(g, cwd, true, AfterLoad::Nothing)
            }
            ClientIntent::NewTeamLaunchpad { cwd } => {
                self.open_new_session(g, cwd, false, AfterLoad::TeamLaunchpad)
            }
            ClientIntent::ComposeNewSession { cwd, text, submit } => {
                self.open_new_session(g, cwd, false, AfterLoad::Compose(text, submit))
            }
            ClientIntent::UpdateSession {
                session_uid,
                expected_meta_rev,
                title,
                archived,
                cwd,
            } => self.send_update_session(
                g,
                session_uid,
                expected_meta_rev,
                title,
                archived,
                cwd,
                false,
            ),
            ClientIntent::RemoveWorktreeAndArchive {
                session_uid,
                expected_meta_rev,
            } => self.request_http(
                g,
                FenceScope::Generation,
                false,
                false,
                "DELETE",
                &format!("{}/worktree", session_path(&session_uid)),
                None,
                None,
                None,
                Box::new(move |this, app, res| {
                    if !res.ok && res.status != 404 {
                        app.handle_archive_check_error(
                            &session_uid,
                            &extract_error_message(&res.text, res.status),
                        );
                    } else {
                        this.send_update_session(
                            g,
                            session_uid,
                            expected_meta_rev,
                            None,
                            Some(true),
                            None,
                            false,
                        );
                    }
                    true
                }),
            ),
            ClientIntent::SetPermissionMode { session_uid, mode } => self.post(
                g,
                FenceScope::Session {
                    session_uid: session_uid.clone(),
                },
                &format!("{}/permissions", session_path(&session_uid)),
                to_json_bytes(&json!({ "mode": mode })),
                false,
                Box::new(move |this, app, res| {
                    if res.ok {
                        return false;
                    }
                    let code = serde_json::from_str::<Value>(&res.text)
                        .ok()
                        .and_then(|v| v.get("code").and_then(Value::as_str).map(ToOwned::to_owned));
                    this.dispatch_and_execute(
                        app,
                        UiEvent::SessionUpdateFailed {
                            session_uid: session_uid.clone(),
                            code,
                            message: extract_error_message(&res.text, res.status),
                        },
                    );
                    let b = active_branch_id(app);
                    this.load_branch_snapshot(app, &session_uid, &b, AfterLoad::Nothing);
                    true
                }),
            ),
            ClientIntent::FetchFsDirs { seq, prefix } => self.get(
                g,
                FenceScope::Generation,
                &format!("/v1/fs/dirs?prefix={}&limit=20", url_encode(&prefix)),
                false,
                Box::new(move |this, app, res| {
                    this.dispatch_and_execute(
                        app,
                        UiEvent::FsDirsLoaded {
                            seq,
                            response: res
                                .ok
                                .then(|| serde_json::from_str::<FsDirsResponse>(&res.text).ok())
                                .flatten()
                                .unwrap_or_default(),
                        },
                    );
                    true
                }),
            ),
            ClientIntent::FetchWorkspaceFiles { session_uid, query } => self.get(
                g,
                FenceScope::Session {
                    session_uid: session_uid.clone(),
                },
                &format!(
                    "{}/files?q={}&limit=32",
                    session_path(&session_uid),
                    url_encode(&query)
                ),
                false,
                Box::new(move |this, app, res| {
                    #[derive(serde::Deserialize)]
                    struct R {
                        files: Vec<String>,
                    }
                    res.ok
                        && serde_json::from_str::<R>(&res.text)
                            .map(|p| {
                                this.dispatch_and_execute(
                                    app,
                                    UiEvent::WorkspaceFilesLoaded {
                                        session_uid,
                                        query,
                                        files: p.files,
                                    },
                                )
                            })
                            .is_ok()
                }),
            ),
            ClientIntent::FetchWorkspaceSkills { session_uid } => self.get(
                g,
                FenceScope::Session {
                    session_uid: session_uid.clone(),
                },
                &format!("{}/skills", session_path(&session_uid)),
                false,
                Box::new(move |this, app, res| {
                    #[derive(serde::Deserialize)]
                    struct R {
                        skills: Vec<SkillEntry>,
                    }
                    res.ok
                        && serde_json::from_str::<R>(&res.text)
                            .map(|p| {
                                this.dispatch_and_execute(
                                    app,
                                    UiEvent::WorkspaceSkillsLoaded {
                                        session_uid,
                                        skills: p.skills,
                                    },
                                )
                            })
                            .is_ok()
                }),
            ),
            ClientIntent::FetchExportSnapshot {
                session_uid,
                branch_id,
                title,
                copy,
                file_name,
            } => self.get(
                g,
                FenceScope::Generation,
                &branch_path(&session_uid, &branch_id),
                false,
                Box::new(move |this, app, res| {
                    if !res.ok {
                        return false;
                    }
                    this.dispatch_and_execute(
                        app,
                        UiEvent::ExportSnapshotLoaded {
                            snapshot: res.text,
                            title,
                            copy,
                            file_name,
                        },
                    );
                    true
                }),
            ),
            ClientIntent::ProbeContextCache {
                session_uid,
                branch_id,
                head_node_id,
                handoff,
            } => self.post(
                g,
                FenceScope::Branch {
                    session_uid: session_uid.clone(),
                    branch_id: branch_id.clone(),
                },
                &format!("{}/context/probe", branch_path(&session_uid, &branch_id)),
                to_json_bytes(&json!({ "head": head_node_id, "handoff": handoff })),
                false,
                Box::new(move |_, app, res| {
                    res.ok
                        && serde_json::from_str::<ContextProbeResult>(&res.text).is_ok_and(|p| {
                            app.handle_context_probe_response(&session_uid, &branch_id, p)
                        })
                }),
            ),
            ClientIntent::SearchMessages { seq, query } => self.get(
                g,
                FenceScope::Generation,
                &format!("/v1/search?q={}&limit=20", url_encode(&query)),
                true,
                Box::new(move |this, app, res| {
                    this.dispatch_and_execute(
                        app,
                        UiEvent::MessageSearchLoaded {
                            seq,
                            query,
                            response: res
                                .ok
                                .then(|| serde_json::from_str::<SearchResponse>(&res.text).ok())
                                .flatten(),
                            now_ms: wall_now_ms(),
                        },
                    );
                    true
                }),
            ),
            ClientIntent::WarmModel { model } => self.post(
                g,
                FenceScope::Generation,
                &format!("/v1/models/{}/warm", url_encode(&model)),
                None,
                false,
                Box::new(move |this, _, _| {
                    this.fetch_model_catalog(g, None);
                    true
                }),
            ),
            ClientIntent::EvictModel { model } => self.fetch_model_catalog(g, Some(model)),
            ClientIntent::RefreshModels => self.fetch_model_catalog(g, None),
            ClientIntent::SetGlobalRoute { route } => {
                self.fetch_global_settings(g);
                if route.is_some()
                    && self.connection_target.is_none()
                    && !self.address_loading
                    && self.streams[0].is_none()
                {
                    self.connect_global_plugins_stream();
                }
            }
            ClientIntent::SignOut => {
                self.flush_drafts(app, true);
                self.request_http(
                    self.address_generation,
                    FenceScope::Generation,
                    true,
                    false,
                    "POST",
                    "/auth/logout?app=true",
                    None,
                    None,
                    None,
                    Box::new(|_, _, _| false),
                );
                self.bearer_token = None;
                self.pending_effects.push(HostEffect::ClearBearerToken {
                    base_url: self.base_url.clone(),
                });
                self.require_sign_in(app, g);
            }
            ClientIntent::SaveCollapsedGroups { groups } => {
                self.ui_state.mutate_and_save(|state| {
                    if state.collapsed_groups != groups {
                        state.collapsed_groups = groups;
                        true
                    } else {
                        false
                    }
                });
            }
            ClientIntent::SaveTreeSummary { enabled } => {
                self.ui_state.mutate_and_save(|state| {
                    if state.tree_summary != enabled {
                        state.tree_summary = enabled;
                        true
                    } else {
                        false
                    }
                });
            }
            ClientIntent::SetNotifyAway { enabled } => {
                self.ui_state.mutate_and_save(|state| {
                    if state.notify_when_away != enabled {
                        state.notify_when_away = enabled;
                        true
                    } else {
                        false
                    }
                });
                self.pending_effects
                    .push(HostEffect::SetNotifyAway { enabled });
            }
            ClientIntent::NotifyAway { title } => {
                self.pending_effects.push(HostEffect::NotifyAway { title });
            }
            ClientIntent::SetTheme { preference } => {
                let pref = match preference {
                    ThemePreference::System => "system",
                    ThemePreference::Light => "light",
                    ThemePreference::Dark => "dark",
                }
                .to_owned();
                let pref_save = pref.clone();
                self.ui_state.mutate_and_save(|state| {
                    if state.theme_preference.as_deref() != Some(pref_save.as_str()) {
                        state.theme_preference = Some(pref_save);
                        true
                    } else {
                        false
                    }
                });
                self.pending_effects
                    .push(HostEffect::SetTheme { preference: pref });
            }
            ClientIntent::SaveTeamActivity { team_id, open } => {
                let key = team_id.to_string();
                self.ui_state.mutate_and_save(|state| {
                    if state.team_activity_open.get(&key).copied() != Some(open) {
                        state.team_activity_open.insert(key, open);
                        true
                    } else {
                        false
                    }
                });
            }
            ClientIntent::RetryAttachment { id } => {
                if let Some(u) = self.pending_uploads.get(&id) {
                    app.composer.update_attachment_state(
                        &u.session_uid,
                        &u.branch_id,
                        &id,
                        AttachmentUploadState::Uploading { progress_pct: 0 },
                    );
                    self.enqueue_blob_upload(&id);
                }
            }
            ClientIntent::CopyText { text } => {
                self.pending_effects.push(HostEffect::CopyText { text });
            }
            ClientIntent::CopyImage { hash } => {
                if image_io::is_safe_blob_id(&hash)
                    && let Some(tx) = &self.job_tx
                {
                    let request = HttpRequest {
                        method: "GET".to_owned(),
                        url: format!("{}/blob/{}", self.base_url, url_encode(&hash)),
                        headers: self.auth_headers(&[]),
                        body: None,
                        timeout: Some(Duration::from_secs(30)),
                        max_bytes: Some(MAX_BLOB_BYTES),
                    };
                    let _ = tx.send(WorkerTask::CopyImageBlob {
                        generation: g,
                        request,
                    });
                } else {
                    push_danger_toast(app, "Invalid image blob identifier");
                }
            }
            ClientIntent::PickAttachments => {
                self.pending_effects.push(HostEffect::PickAttachments);
            }
            ClientIntent::DownloadBlob { hash, file_name } => {
                if image_io::is_safe_blob_id(&hash)
                    && let Some(tx) = &self.job_tx
                {
                    let fallback = if file_name.is_empty() {
                        hash.clone()
                    } else {
                        file_name
                    };
                    let request = HttpRequest {
                        method: "GET".to_owned(),
                        url: format!("{}/blob/{}", self.base_url, url_encode(&hash)),
                        headers: self.auth_headers(&[]),
                        body: None,
                        timeout: Some(Duration::from_secs(60)),
                        max_bytes: Some(MAX_BLOB_BYTES),
                    };
                    let _ = tx.send(WorkerTask::DownloadBlob {
                        generation: g,
                        file_name: fallback,
                        request,
                    });
                } else {
                    push_danger_toast(app, "Invalid download blob identifier");
                }
            }
            ClientIntent::DownloadText { file_name, text } => {
                self.pending_effects.push(HostEffect::SaveFile {
                    file_name,
                    bytes: text.into_bytes(),
                });
            }
            ClientIntent::OpenTarget {
                target_kind,
                target,
            } => {
                self.pending_effects.push(HostEffect::OpenTarget {
                    target_kind,
                    target,
                });
            }
            ClientIntent::NavigateUrl { url } => {
                let auth_required = matches!(app.state.connection, ConnectionStatus::AuthRequired);
                match classify_navigate_url(&url, auth_required) {
                    NavigateAction::SetSafeMode(enabled) => {
                        app.state.safe_mode = enabled;
                        app.host_menu_open = false;
                        app.command_palette_open = false;
                        app.close_tree();
                        if enabled
                            && matches!(
                                app.right_stage,
                                vf_web::inspector::RightStageMode::PluginPanel { .. }
                            )
                        {
                            app.right_stage = vf_web::inspector::RightStageMode::Closed;
                        }
                        self.reload_current_or_boot(app);
                    }
                    NavigateAction::PromptSignIn => {
                        self.pending_effects.push(HostEffect::PromptSignIn {
                            base_url: self.base_url.clone(),
                        });
                    }
                    NavigateAction::OpenRecoveryInBrowser => {
                        self.pending_effects.push(HostEffect::OpenTarget {
                            target_kind: "url".to_owned(),
                            target: format!("{}/recovery", self.base_url),
                        });
                    }
                    NavigateAction::OpenExternalUrl(ext) => {
                        self.pending_effects.push(HostEffect::OpenTarget {
                            target_kind: "url".to_owned(),
                            target: ext,
                        });
                    }
                    NavigateAction::Ignore => {}
                }
            }
            other => self.execute_ext_intent(app, other, g, sid),
        }
    }
}
