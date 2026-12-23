use crate::http_sse::{CancelHandle, SseStreamExit, stream_sse};
use serde_json::{Value, json};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use vf_harness_proto::events::{BtwFrame, KernelCommand, SessionRuleView};
use vf_harness_proto::rollback::{FileRollbackDiff, FileRollbackPlan};
use vf_harness_proto::tree::{OpId, SessionAddr};
use vf_harness_proto::workspace::{ApplyPatchResult, GitDiffView};
use vf_web::app::{ReviewReply, UiEvent, VfWebApp};
use vf_web::bridge::tree::RequestKind as TreeRequestKind;
use vf_web::state::ClientIntent;

use super::fetch::{
    active_branch_id, active_session_uid, branch_path, build_plugin_reply, command_accepted,
    command_failure, extract_error_message, member_path, plugin_path, push_danger_toast,
    session_path, team_path, to_json_bytes, url_encode,
};
use super::{
    ConnectionTarget, FenceScope, LiveTransport, StreamSlot, TransportEvent, TransportEventInner,
};

impl LiveTransport {
    pub(super) fn execute_ext_intent(
        &mut self,
        app: &mut VfWebApp,
        intent: ClientIntent,
        g: u64,
        sid: String,
    ) {
        match intent {
            ClientIntent::CreateTeam { .. } => {
                if let Ok(p) = intent.project(&mut app.state)
                    && let Some(cmd) = p.get("command")
                {
                    let (op, s) = (
                        cmd.get("op")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned(),
                        cmd.get("session_uid")
                            .and_then(Value::as_str)
                            .unwrap_or(&sid)
                            .to_owned(),
                    );
                    self.post(
                        g,
                        FenceScope::Session { session_uid: s },
                        "/v1/commands",
                        to_json_bytes(cmd),
                        true,
                        Box::new(move |this, app, res| {
                            if res.ok
                                && let Some(tid) = serde_json::from_str::<Value>(&res.text)
                                    .ok()
                                    .and_then(|v| v.get("team").and_then(Value::as_i64))
                            {
                                this.load_team_snapshot(app, tid, false);
                            } else {
                                app.fail_team_create(
                                    &op,
                                    &extract_error_message(&res.text, res.status),
                                );
                            }
                            true
                        }),
                    );
                }
            }
            ClientIntent::TeamPost { team_id, .. }
            | ClientIntent::StopTeamMembers { team_id, .. }
            | ClientIntent::SetTeamExternalInbox { team_id, .. } => {
                let is_post = matches!(intent, ClientIntent::TeamPost { .. });
                if let Ok(p) = intent.project(&mut app.state)
                    && let Some(cmd) = p.get("command")
                {
                    let op = cmd
                        .get("op")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    self.post(
                        g,
                        FenceScope::Team {
                            team_id,
                            lead_uid: sid,
                        },
                        "/v1/commands",
                        to_json_bytes(cmd),
                        true,
                        Box::new(move |this, app, res| {
                            let d: Option<Value> = serde_json::from_str(&res.text).ok();
                            let ok = res.ok && command_accepted(d.as_ref());
                            if ok {
                                this.load_team_snapshot(app, team_id, true);
                            }
                            if is_post {
                                app.settle_team_post(
                                    team_id,
                                    &op,
                                    ok.then(|| {
                                        d.as_ref()
                                            .and_then(|v| v.get("message"))
                                            .and_then(Value::as_i64)
                                    })
                                    .flatten(),
                                    (!ok).then(|| extract_error_message(&res.text, res.status)),
                                );
                            } else if !ok {
                                app.team_error(&extract_error_message(&res.text, res.status));
                            }
                            true
                        }),
                    );
                }
            }
            ClientIntent::KeepBtw {
                req,
                session_uid,
                branch_id,
                op_id,
                anchor_head,
                name,
                question,
                answer,
            } => self.post(
                g,
                FenceScope::Generation,
                "/v1/commands",
                to_json_bytes(&KernelCommand::KeepBtw {
                    addr: SessionAddr {
                        session: session_uid.clone(),
                        branch: branch_id,
                    },
                    op: OpId(op_id),
                    anchor_head,
                    name: (!name.is_empty()).then(|| name.clone()),
                    question: question.clone(),
                    answer,
                }),
                true,
                Box::new(move |this, app, res| {
                    let d: Option<Value> = serde_json::from_str(&res.text).ok();
                    let br = d
                        .as_ref()
                        .and_then(|v| v.get("branch"))
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned);
                    let ok = res.ok && command_accepted(d.as_ref()) && br.is_some();
                    this.dispatch_and_execute(
                        app,
                        UiEvent::BtwKept {
                            req,
                            session_uid,
                            ok,
                            branch: ok.then_some(br).flatten(),
                            node: ok
                                .then(|| {
                                    d.as_ref()
                                        .and_then(|v| v.get("node"))
                                        .and_then(Value::as_i64)
                                })
                                .flatten(),
                            name,
                            anchor_head,
                            question,
                            message: (!ok)
                                .then(|| command_failure(d.as_ref(), res.status))
                                .flatten(),
                        },
                    );
                    true
                }),
            ),
            ClientIntent::SessionTree { request } => self.send_tree_request(g, request),
            ClientIntent::AskBtw {
                req,
                session_uid,
                branch_id,
                question,
                head,
            } => self.spawn_btw_stream(req, &session_uid, &branch_id, &question, head),
            ClientIntent::CancelBtw { req } => {
                if let Some(h) = self.btw_streams.remove(&req) {
                    h.cancel();
                }
            }
            ClientIntent::RunPluginTool {
                session_uid,
                branch_id,
                command,
            } => {
                let op = match &command {
                    KernelCommand::RunPluginTool { op, .. } => op.0.clone(),
                    _ => return,
                };
                self.post(
                    g,
                    FenceScope::Branch {
                        session_uid: session_uid.clone(),
                        branch_id,
                    },
                    "/v1/commands",
                    to_json_bytes(&command),
                    true,
                    Box::new(move |this, app, res| {
                        let d: Option<Value> = serde_json::from_str(&res.text).ok();
                        let run_id = res
                            .ok
                            .then(|| {
                                d.as_ref()
                                    .and_then(|v| v.get("run"))
                                    .and_then(Value::as_i64)
                            })
                            .flatten();
                        this.dispatch_and_execute(
                            app,
                            UiEvent::PluginRunReply {
                                session_uid,
                                op,
                                run_id,
                                message: run_id
                                    .is_none()
                                    .then(|| extract_error_message(&res.text, res.status)),
                            },
                        );
                        true
                    }),
                );
            }
            ClientIntent::RevokeSessionRule {
                session_uid,
                rule_id,
                label,
            } => self.send_session_rule(g, session_uid, rule_id, label, false),
            ClientIntent::RestoreSessionRule {
                session_uid,
                rule_id,
            } => self.send_session_rule(g, session_uid, rule_id, String::new(), true),
            ClientIntent::FetchSessionDiff { session_uid } => {
                self.fetch_session_diff_and_worktree(g, &session_uid, true)
            }
            ClientIntent::FetchWorktreeInfo { session_uid } => {
                self.fetch_session_diff_and_worktree(g, &session_uid, false)
            }
            ClientIntent::ApplyWorktree {
                session_uid,
                dry_run,
            } => self.send_apply_patch(
                g,
                FenceScope::Session {
                    session_uid: session_uid.clone(),
                },
                "worktree",
                session_uid.clone(),
                dry_run,
                &format!("{}/worktree/apply", session_path(&session_uid)),
            ),
            ClientIntent::ApplyTeamMemberPatch {
                team_id,
                session_uid,
                dry_run,
            } => self.send_apply_patch(
                g,
                FenceScope::Team {
                    team_id,
                    lead_uid: sid,
                },
                "team",
                session_uid.clone(),
                dry_run,
                &format!("{}/apply-patch", member_path(team_id, &session_uid)),
            ),
            ClientIntent::RevertSessionDiff {
                session_uid,
                request,
            } => self.send_revert_diff(
                g,
                session_uid.clone(),
                false,
                &format!("{}/diff/revert-hunk", session_path(&session_uid)),
                to_json_bytes(&request),
            ),
            ClientIntent::UndoSessionDiffRevert {
                session_uid,
                undo_id,
            } => self.send_revert_diff(
                g,
                session_uid.clone(),
                true,
                &format!("{}/diff/undo-revert", session_path(&session_uid)),
                to_json_bytes(&json!({ "undo_id": undo_id })),
            ),
            ClientIntent::CheckArchiveWorktree { session_uid, .. } => self.get(
                g,
                FenceScope::Generation,
                &format!("{}/diff", session_path(&session_uid)),
                false,
                Box::new(move |this, app, res| {
                    if res.ok
                        && let Ok(d) = serde_json::from_str::<GitDiffView>(&res.text)
                    {
                        let mut f = Vec::new();
                        app.handle_archive_diff_check(&session_uid, d, &mut f);
                        if !f.is_empty() {
                            this.execute_intents(app, f);
                        }
                    } else {
                        app.handle_archive_check_error(
                            &session_uid,
                            &extract_error_message(&res.text, res.status),
                        );
                    }
                    true
                }),
            ),
            ClientIntent::CheckArchiveTeam {
                team_id,
                lead,
                meta_rev,
            } => self.get(
                g,
                FenceScope::Generation,
                &team_path(team_id),
                false,
                Box::new(move |this, app, res| {
                    if res.ok
                        && let Ok(s) =
                            serde_json::from_str::<vf_web::app::team::TeamSnapshot>(&res.text)
                        && s.team == team_id
                        && s.lead == lead
                    {
                        let f = app.request_archive_team(s, meta_rev);
                        if !f.is_empty() {
                            this.execute_intents(app, f);
                        }
                    } else {
                        app.team_error(&extract_error_message(&res.text, res.status));
                    }
                    true
                }),
            ),
            ClientIntent::ArchiveTeam {
                team_id,
                lead,
                meta_rev,
                archived,
                force,
                stop,
            } => {
                if stop.is_empty() {
                    self.send_update_session(g, lead, meta_rev, None, Some(archived), None, force);
                } else {
                    self.post(
                        g,
                        FenceScope::Generation,
                        "/v1/commands",
                        to_json_bytes(&KernelCommand::StopMembers {
                            team: team_id,
                            targets: stop,
                        }),
                        false,
                        Box::new(move |this, app, res| {
                            if !res.ok
                                || !command_accepted(serde_json::from_str(&res.text).ok().as_ref())
                            {
                                app.team_error(&extract_error_message(&res.text, res.status));
                            } else {
                                this.send_update_session(
                                    g,
                                    lead,
                                    meta_rev,
                                    None,
                                    Some(archived),
                                    None,
                                    force,
                                );
                            }
                            true
                        }),
                    );
                }
            }
            ClientIntent::RetireTeamMember {
                team_id,
                session_uid,
                apply_first,
            } => self.post(
                g,
                FenceScope::Team {
                    team_id,
                    lead_uid: sid,
                },
                &format!("{}/retire", member_path(team_id, &session_uid)),
                to_json_bytes(&json!({ "apply_first": apply_first })),
                true,
                Box::new(move |this, app, res| {
                    app.settle_team_retire(
                        team_id,
                        &session_uid,
                        (!res.ok).then(|| extract_error_message(&res.text, res.status)),
                    );
                    if res.ok {
                        this.load_team_snapshot(app, team_id, true);
                    }
                    true
                }),
            ),
            ClientIntent::LoadMemberPatch {
                team_id,
                session_uid,
            } => self.get(
                g,
                FenceScope::Team {
                    team_id,
                    lead_uid: sid,
                },
                &format!("{}/patch", member_path(team_id, &session_uid)),
                true,
                Box::new(move |_, app, res| {
                    app.set_team_member_patch(team_id, &session_uid, res.ok, &res.text);
                    true
                }),
            ),
            ClientIntent::LoadMemberPeek { session_uid } => {
                if let Some(tid) = app.active_team_id() {
                    self.get(
                        g,
                        FenceScope::Team {
                            team_id: tid,
                            lead_uid: sid,
                        },
                        &format!("{}/diff", session_path(&session_uid)),
                        false,
                        Box::new(move |_, app, res| {
                            res.ok
                                && app.active_member_peek() == Some(session_uid.as_str())
                                && serde_json::from_str::<GitDiffView>(&res.text)
                                    .map(|d| app.set_member_peek_data(&session_uid, d))
                                    .is_ok()
                        }),
                    );
                }
            }
            ClientIntent::StartReview {
                session_uid,
                branch_id,
                focus,
            } => self.send_review(
                g,
                ReviewReply::Start,
                session_uid.clone(),
                branch_id.clone(),
                0,
                "POST",
                &format!("{}/review", branch_path(&session_uid, &branch_id)),
                to_json_bytes(&match focus {
                    Some(f) if !f.is_empty() => json!({ "focus": f }),
                    _ => json!({}),
                }),
            ),
            ClientIntent::CancelReview {
                session_uid,
                branch_id,
                review_id,
            } => self.send_review(
                g,
                ReviewReply::Cancel,
                session_uid.clone(),
                branch_id.clone(),
                0,
                "POST",
                &format!(
                    "{}/review/{}/cancel",
                    branch_path(&session_uid, &branch_id),
                    url_encode(&review_id)
                ),
                None,
            ),
            ClientIntent::SetReviewFinding {
                session_uid,
                branch_id,
                finding_id,
                status,
                seq,
            } => self.send_review(
                g,
                ReviewReply::Finding,
                session_uid.clone(),
                branch_id.clone(),
                seq,
                "PATCH",
                &format!(
                    "{}/review/findings/{}",
                    branch_path(&session_uid, &branch_id),
                    url_encode(&finding_id)
                ),
                to_json_bytes(&json!({ "status": status })),
            ),
            ClientIntent::FetchReview {
                session_uid,
                branch_id,
            } => self.send_review(
                g,
                ReviewReply::Fetch,
                session_uid.clone(),
                branch_id.clone(),
                0,
                "GET",
                &format!("{}/review", branch_path(&session_uid, &branch_id)),
                None,
            ),
            ClientIntent::RollbackPreflight {
                session_uid,
                branch_id,
                anchor,
                tip,
            } => self.send_rollback_preflight(
                g,
                session_uid.clone(),
                branch_id.clone(),
                &format!(
                    "{}/rollback/preflight?{}",
                    branch_path(&session_uid, &branch_id),
                    match anchor {
                        Some(a) => format!("anchor={a}&tip={tip}"),
                        None => format!("tip={tip}"),
                    }
                ),
            ),
            ClientIntent::RollbackUndoPreflight {
                session_uid,
                branch_id,
                record,
            } => self.send_rollback_preflight(
                g,
                session_uid.clone(),
                branch_id.clone(),
                &format!(
                    "{}/rollback/undo-preflight?record={record}",
                    branch_path(&session_uid, &branch_id)
                ),
            ),
            ClientIntent::RollbackDiff {
                session_uid,
                branch_id,
                plan_id,
                path: fp,
                from,
                to,
            } => {
                let (f, t) = (
                    serde_json::to_string(&from).unwrap_or_default(),
                    serde_json::to_string(&to).unwrap_or_default(),
                );
                self.get(
                    g,
                    FenceScope::Branch {
                        session_uid: session_uid.clone(),
                        branch_id: branch_id.clone(),
                    },
                    &format!(
                        "{}/rollback/diff?plan={}&path={}&from={}&to={}",
                        branch_path(&session_uid, &branch_id),
                        url_encode(&plan_id),
                        url_encode(&fp),
                        url_encode(f.trim_matches('"')),
                        url_encode(t.trim_matches('"'))
                    ),
                    false,
                    Box::new(move |_, app, res| {
                        app.handle_rollback_diff(
                            &fp,
                            from,
                            to,
                            if res.ok {
                                serde_json::from_str::<FileRollbackDiff>(&res.text)
                                    .map_err(|e| e.to_string())
                            } else {
                                Err(extract_error_message(&res.text, res.status))
                            },
                        );
                        true
                    }),
                );
            }
            ClientIntent::PluginViewState {
                session_uid,
                plugin_id,
                request,
            } => self.send_plugin(
                g,
                "view_state",
                plugin_id.clone(),
                request,
                "GET",
                &format!("{}/view-state", plugin_path(&session_uid, &plugin_id)),
                None,
            ),
            ClientIntent::PluginReceipts {
                session_uid,
                plugin_id,
                request,
                before_ms,
                before_node_id,
                before_task_id,
            } => {
                let mut path = format!(
                    "{}/receipts?before_ms={}",
                    plugin_path(&session_uid, &plugin_id),
                    url_encode(&before_ms)
                );
                if let Some(id) = before_node_id {
                    path.push_str(&format!("&before_node_id={}", url_encode(&id)));
                }
                if let Some(id) = before_task_id {
                    path.push_str(&format!("&before_task_id={}", url_encode(&id)));
                }
                path.push_str("&limit=64");
                self.send_plugin(g, "receipts", plugin_id, request, "GET", &path, None);
            }
            ClientIntent::SubmitGlobalPluginTask {
                plugin_id,
                op_id,
                tool,
                args,
            } => self.send_plugin(
                g,
                "task",
                plugin_id.clone(),
                op_id.clone(),
                "POST",
                &format!("{}/tasks", plugin_path("", &plugin_id)),
                to_json_bytes(&json!({ "op_id": op_id, "tool": tool, "args": args })),
            ),
            ClientIntent::CancelGlobalPluginTask {
                plugin_id,
                task_id,
                slot_id,
            } => self.send_plugin(
                g,
                "task",
                plugin_id.clone(),
                slot_id
                    .as_ref()
                    .map_or_else(|| task_id.clone(), |slot| format!("{task_id}/{slot}")),
                "POST",
                &format!(
                    "{}/tasks/{}/cancel",
                    plugin_path("", &plugin_id),
                    url_encode(&task_id)
                ),
                to_json_bytes(
                    &slot_id.map_or_else(|| json!({}), |slot| json!({ "slot_id": slot })),
                ),
            ),
            ClientIntent::PluginQuery {
                session_uid,
                plugin_id,
                request,
                tool,
                args,
            } => self.send_plugin(
                g,
                "query",
                plugin_id.clone(),
                request.clone(),
                "POST",
                &format!("{}/ui-call", plugin_path(&session_uid, &plugin_id)),
                to_json_bytes(
                    &json!({ "tool": tool, "args": args, "op_id": request, "confirmed": false }),
                ),
            ),
            ClientIntent::PluginUiCall {
                session_uid,
                plugin_id,
                op_id,
                tool,
                args,
                confirmed,
            } => self.send_plugin(
                g,
                "ui_call",
                plugin_id.clone(),
                op_id.clone(),
                "POST",
                &format!("{}/ui-call", plugin_path(&session_uid, &plugin_id)),
                to_json_bytes(
                    &json!({ "tool": tool, "args": args, "op_id": op_id, "confirmed": confirmed }),
                ),
            ),
            ClientIntent::SetGlobalPluginEnabled { plugin_id, enabled } => self.send_global_plugin(
                g,
                "/v1/settings",
                to_json_bytes(&json!({ "plugin_id": plugin_id, "enabled": enabled })),
            ),
            ClientIntent::ReloadGlobalPlugin { plugin_id } => self.send_global_plugin(
                g,
                &format!("/v1/plugins/{}/reload", url_encode(&plugin_id)),
                None,
            ),
            _ => {}
        }
    }

    fn send_tree_request(&self, g: u64, request: vf_web::bridge::tree::Request) {
        let (tgen, base) = (request.generation, session_path(&request.session));
        let (method, path, body) = match request.kind {
            TreeRequestKind::Load => (
                "GET",
                format!("{base}/tree?branch={}", url_encode(&request.branch)),
                None,
            ),
            TreeRequestKind::Preview { target, placement } => (
                "GET",
                format!(
                    "{base}/tree/preview?branch={}&target={target}&placement={}",
                    url_encode(&request.branch),
                    url_encode(
                        serde_json::to_string(&placement)
                            .unwrap_or_default()
                            .trim_matches('"')
                    )
                ),
                None,
            ),
            TreeRequestKind::Navigate { navigation, .. } => (
                "POST",
                format!(
                    "{base}/tree/navigate?branch={}",
                    url_encode(&request.branch)
                ),
                to_json_bytes(&navigation),
            ),
            TreeRequestKind::Label { target, label } => (
                "PUT",
                format!("{base}/nodes/{target}/label"),
                to_json_bytes(&json!({ "label": label })),
            ),
        };
        self.request_http(
            g,
            FenceScope::Branch {
                session_uid: request.session,
                branch_id: request.branch,
            },
            false,
            true,
            method,
            &path,
            body,
            None,
            Some(Box::new(move |_, app, _| app.discard_tree_request(tgen))),
            Box::new(move |this, app, res| {
                if res.status == 401 {
                    app.discard_tree_request(tgen);
                    return true;
                }
                if app.finish_tree_request(tgen, res.ok, &res.text) {
                    this.address_generation = this.address_generation.saturating_add(1);
                    let (ng, s, b, after) = (
                        this.address_generation,
                        active_session_uid(app),
                        active_branch_id(app),
                        app.state.last_seq,
                    );
                    this.connection_target = Some(ConnectionTarget::Branch {
                        session: s.clone(),
                        branch: b.clone(),
                    });
                    this.spawn_sse_slot(
                        StreamSlot::MainBranch,
                        ng,
                        format!("{}/events?after={after}", branch_path(&s, &b)),
                        after,
                        s.clone(),
                    );
                    this.fetch_session_diff_and_worktree(ng, &s, true);
                    this.dispatch_and_execute(app, UiEvent::SessionsStale);
                } else {
                    let f = app.take_frame_intents();
                    if !f.is_empty() {
                        this.execute_intents(app, f);
                    }
                }
                true
            }),
        );
    }

    fn send_global_plugin(&self, g: u64, path: &str, body: Option<Vec<u8>>) {
        self.post(
            g,
            FenceScope::Generation,
            path,
            body,
            false,
            Box::new(move |this, app, res| {
                if res.ok {
                    this.fetch_global_settings(g);
                } else {
                    push_danger_toast(app, &extract_error_message(&res.text, res.status));
                }
                true
            }),
        );
    }
    fn send_session_rule(
        &self,
        g: u64,
        sid: String,
        rule_id: String,
        label: String,
        restored: bool,
    ) {
        let path = format!(
            "{}/approvals/{}{}",
            session_path(&sid),
            url_encode(&rule_id),
            if restored { "/restore" } else { "" }
        );
        self.request_http(
            g,
            FenceScope::Session {
                session_uid: sid.clone(),
            },
            false,
            false,
            if restored { "POST" } else { "DELETE" },
            &path,
            None,
            None,
            None,
            Box::new(move |this, app, res| {
                #[derive(serde::Deserialize)]
                struct R {
                    session_rules: Vec<SessionRuleView>,
                }
                if res.ok
                    && let Ok(p) = serde_json::from_str::<R>(&res.text)
                {
                    this.dispatch_and_execute(
                        app,
                        UiEvent::SessionRulesUpdated {
                            session_uid: sid,
                            session_rules: p.session_rules,
                            revoked_id: (!restored).then_some(rule_id),
                            revoked_label: (!restored).then_some(label),
                            restored,
                        },
                    );
                } else {
                    this.dispatch_and_execute(
                        app,
                        UiEvent::SessionRuleOpFailed {
                            message: extract_error_message(&res.text, res.status),
                        },
                    );
                }
                true
            }),
        );
    }
    fn send_apply_patch(
        &self,
        g: u64,
        scope: FenceScope,
        kind: &'static str,
        target_id: String,
        dry_run: bool,
        path: &str,
    ) {
        self.post(
            g,
            scope,
            path,
            to_json_bytes(&json!({ "dry_run": dry_run })),
            !dry_run,
            Box::new(move |this, app, res| {
                let parsed =
                    serde_json::from_str::<ApplyPatchResult>(&res.text).unwrap_or_else(|_| {
                        ApplyPatchResult {
                            applied: false,
                            dry_run,
                            files: Vec::new(),
                            conflicts: Vec::new(),
                            message: extract_error_message(&res.text, res.status),
                        }
                    });
                let mut f = Vec::new();
                app.handle_apply_patch_result(kind, &target_id, res.ok, parsed, &mut f);
                if res.status != 401 && !f.is_empty() {
                    this.execute_intents(app, f);
                }
                true
            }),
        );
    }
    fn send_revert_diff(&self, g: u64, sid: String, undo: bool, path: &str, body: Option<Vec<u8>>) {
        self.post(
            g,
            FenceScope::Session {
                session_uid: sid.clone(),
            },
            path,
            body,
            true,
            Box::new(move |this, app, res| {
                let raw = if res.status == 401 {
                    "{\"message\":\"Sign in required.\"}".to_owned()
                } else if res.text.is_empty() {
                    format!("{{\"message\":\"HTTP {}\"}}", res.status)
                } else {
                    res.text
                };
                let mut f = Vec::new();
                if undo {
                    app.handle_undo_diff_revert_result(&sid, res.ok, res.status, &raw, &mut f);
                } else {
                    app.handle_revert_diff_result(&sid, res.ok, res.status, &raw, &mut f);
                }
                if res.status != 401 && !f.is_empty() {
                    this.execute_intents(app, f);
                }
                true
            }),
        );
    }
    #[allow(clippy::too_many_arguments)]
    fn send_review(
        &self,
        g: u64,
        kind: ReviewReply,
        sid: String,
        bid: String,
        seq: u64,
        method: &str,
        path: &str,
        body: Option<Vec<u8>>,
    ) {
        self.request_http(
            g,
            FenceScope::Branch {
                session_uid: sid.clone(),
                branch_id: bid.clone(),
            },
            false,
            true,
            method,
            path,
            body,
            None,
            None,
            Box::new(move |this, app, res| {
                let raw = if res.text.is_empty() {
                    format!(
                        "{{\"message\":\"{}\"}}",
                        if res.status > 0 {
                            format!("HTTP {}", res.status)
                        } else {
                            "Could not reach the server.".to_owned()
                        }
                    )
                } else {
                    res.text
                };
                let mut f = Vec::new();
                app.handle_review_reply(kind, &sid, &bid, res.ok, res.status, &raw, seq, &mut f);
                if res.status != 401 && !f.is_empty() {
                    this.execute_intents(app, f);
                }
                true
            }),
        );
    }
    fn send_rollback_preflight(&self, g: u64, sid: String, bid: String, path: &str) {
        self.get(
            g,
            FenceScope::Branch {
                session_uid: sid,
                branch_id: bid,
            },
            path,
            false,
            Box::new(|_, app, res| {
                if res.ok {
                    match serde_json::from_str::<FileRollbackPlan>(&res.text) {
                        Ok(p) => app.handle_rollback_plan(p),
                        Err(e) => app.handle_rollback_preflight_error(&e.to_string()),
                    }
                } else {
                    app.handle_rollback_preflight_error(&extract_error_message(
                        &res.text, res.status,
                    ));
                }
                true
            }),
        );
    }
    #[allow(clippy::too_many_arguments)]
    fn send_plugin(
        &self,
        g: u64,
        kind: &'static str,
        plugin_id: String,
        request: String,
        method: &str,
        path: &str,
        body: Option<Vec<u8>>,
    ) {
        self.request_http_with_timeout(
            g,
            FenceScope::Generation,
            // A global task belongs to no conversation, so its reply counts after a switch.
            kind == "task",
            true,
            method,
            path,
            body,
            None,
            Some(Duration::from_secs(
                if matches!(kind, "task" | "ui_call" | "query") {
                    35
                } else {
                    30
                },
            )),
            None,
            Box::new(move |this, app, res| {
                if let Some(ev) = build_plugin_reply(kind, plugin_id, request, res.status, res.text)
                {
                    this.dispatch_and_execute(app, ev);
                }
                true
            }),
        );
    }
    fn spawn_btw_stream(
        &mut self,
        req: u64,
        sid: &str,
        bid: &str,
        question: &str,
        head: Option<i64>,
    ) {
        let cancel = CancelHandle::new();
        if let Some(prev) = self.btw_streams.insert(req, cancel.clone()) {
            prev.cancel();
        }
        let (url, headers, body, notify) = (
            format!("{}{}/btw", self.base_url, branch_path(sid, bid)),
            self.auth_headers(&[("Content-Type", "application/json")]),
            to_json_bytes(&json!({ "question": question, "head": head })),
            Arc::clone(&self.notify),
        );
        let _ = thread::Builder::new()
            .name("vf-btw-stream".to_owned())
            .spawn(move || {
                let (mut cursor, mut finished) = (String::new(), false);
                let mut on_ev = |_ty: &str, data: &str| {
                    if let Ok(frame) = serde_json::from_str::<BtwFrame>(data) {
                        if matches!(frame, BtwFrame::Done { .. } | BtwFrame::Error { .. }) {
                            finished = true;
                        }
                        (notify)(TransportEvent(TransportEventInner::BtwFrame { req, frame }));
                    }
                };
                let exit = stream_sse(
                    &url,
                    "POST",
                    &headers,
                    body.as_deref(),
                    &mut cursor,
                    &cancel,
                    &mut || {},
                    &mut || {},
                    &mut on_ev,
                );
                if !cancel.is_cancelled() && !finished {
                    let message = match exit {
                        Ok(SseStreamExit::HttpError { status, body }) => {
                            extract_error_message(&body, status)
                        }
                        Err(err) => err,
                        _ => String::new(),
                    };
                    (notify)(TransportEvent(TransportEventInner::BtwFailed {
                        req,
                        message,
                    }));
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live_transport::WorkerTask;
    use std::sync::mpsc;

    #[test]
    fn plugin_requests_use_the_tool_timeout_only_for_calls() {
        let mut transport =
            LiveTransport::new("http://127.0.0.1:1".into(), None, None, Arc::new(|_| {}));
        let (tx, rx) = mpsc::channel();
        transport.job_tx = Some(tx);
        for (kind, seconds) in [
            ("task", 35),
            ("ui_call", 35),
            ("query", 35),
            ("receipts", 30),
            ("view_state", 30),
        ] {
            transport.send_plugin(
                0,
                kind,
                "fixture".into(),
                "request".into(),
                "POST",
                "/fixture",
                None,
            );
            let WorkerTask::Http(job) = rx.try_recv().expect("expected a queued HTTP request")
            else {
                panic!("expected an HTTP request");
            };
            assert_eq!(
                (job.request.timeout, job.bypass_fence),
                (Some(Duration::from_secs(seconds)), kind == "task"),
                "{kind}"
            );
        }
        transport.shutdown();
    }
}
