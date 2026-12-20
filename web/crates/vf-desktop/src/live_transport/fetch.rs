use crate::http_sse::{CancelHandle, HttpRequest, SseStreamExit, stream_sse};
use serde::Serialize;
use serde_json::Value;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use vf_harness_proto::events::ActionResponse;
use vf_harness_proto::session::SessionPage;
use vf_harness_proto::workspace::{GitDiffView, WorktreeInfo};
use vf_web::app::{UiEvent, VfWebApp};
use vf_web::state::{
    ConnectionStatus, ModelCatalogPage, PathSnapshot, ToastMessage, ToastTone, UnavailableTarget,
};

use super::{
    ConnectionTarget, FenceScope, HttpSettle, LiveTransport, StreamSlot, TransportEvent,
    TransportEventInner, WorkerJob, WorkerTask,
};

/// What a branch load does once its snapshot arrives.
pub(super) enum AfterLoad {
    Nothing,
    /// Seeds the new conversation's draft and sends it when asked.
    Compose(String, bool),
    TeamLaunchpad,
    /// Settles the page run that waits for this conversation.
    PluginRun(String),
    /// Restores a danger toast after fallback boot finishes loading the default snapshot.
    DangerToast(String),
}

impl LiveTransport {
    pub(super) fn auth_headers(&self, extra: &[(&str, &str)]) -> Vec<(String, String)> {
        let mut h: Vec<(String, String)> = extra
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        if let Some(t) = &self.bearer_token {
            h.push(("Authorization".to_owned(), format!("Bearer {t}")));
        }
        h
    }
    pub(super) fn get(
        &self,
        g: u64,
        scope: FenceScope,
        path: &str,
        settle_on_401: bool,
        settle: HttpSettle,
    ) {
        self.request_http(
            g,
            scope,
            false,
            settle_on_401,
            "GET",
            path,
            None,
            None,
            None,
            settle,
        );
    }
    pub(super) fn post(
        &self,
        g: u64,
        scope: FenceScope,
        path: &str,
        body: Option<Vec<u8>>,
        settle_on_401: bool,
        settle: HttpSettle,
    ) {
        self.request_http(
            g,
            scope,
            false,
            settle_on_401,
            "POST",
            path,
            body,
            None,
            None,
            settle,
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn request_http(
        &self,
        g: u64,
        scope: FenceScope,
        bypass_fence: bool,
        settle_on_401: bool,
        method: &str,
        path: &str,
        body: Option<Vec<u8>>,
        max_bytes: Option<usize>,
        on_stale: Option<HttpSettle>,
        settle: HttpSettle,
    ) {
        let Some(tx) = &self.job_tx else { return };
        let extra = if body.is_some() {
            &[("Content-Type", "application/json")][..]
        } else {
            &[]
        };
        let request = HttpRequest {
            method: method.to_owned(),
            url: format!("{}{path}", self.base_url),
            headers: self.auth_headers(extra),
            body,
            timeout: Some(Duration::from_secs(30)),
            max_bytes,
        };
        let _ = tx.send(WorkerTask::Http(WorkerJob {
            g,
            scope,
            bypass_fence,
            settle_on_401,
            on_stale,
            settle,
            request,
        }));
    }

    pub fn check_fence(&self, app: &VfWebApp, g: u64, scope: &FenceScope) -> bool {
        if g != self.address_generation {
            return false;
        }
        match scope {
            FenceScope::Generation => true,
            FenceScope::Team { team_id, lead_uid } => {
                !self.address_loading
                    && app.active_team_id() == Some(*team_id)
                    && active_session_uid(app) == *lead_uid
            }
            FenceScope::Session { session_uid } => {
                !self.address_loading
                    && !session_uid.is_empty()
                    && active_session_uid(app) == *session_uid
            }
            FenceScope::Branch {
                session_uid,
                branch_id,
            } => {
                !self.address_loading
                    && !session_uid.is_empty()
                    && active_session_uid(app) == *session_uid
                    && active_branch_id(app) == *branch_id
            }
        }
    }

    pub(super) fn close_all_streams(&mut self) {
        for slot in &mut self.streams {
            if let Some((_, h)) = slot.take() {
                h.cancel();
            }
        }
        self.peek_session = None;
    }
    pub(super) fn slot_index(slot: StreamSlot) -> usize {
        match slot {
            StreamSlot::MainBranch | StreamSlot::MainTeam => 0,
            StreamSlot::TeamLead => 1,
            StreamSlot::MemberPeek => 2,
        }
    }
    pub(super) fn is_current_stream(&self, g: u64, slot: StreamSlot, id: u64) -> bool {
        g == self.address_generation
            && self
                .streams
                .get(Self::slot_index(slot))
                .and_then(Option::as_ref)
                .is_some_and(|(s, _)| *s == id)
    }

    pub(super) fn spawn_sse_slot(
        &mut self,
        slot: StreamSlot,
        g: u64,
        path: String,
        after: u64,
        session_uid: String,
    ) {
        self.seqs.stream = self.seqs.stream.saturating_add(1);
        let (stream_id, cancel) = (self.seqs.stream, CancelHandle::new());
        if let Some(cell) = self.streams.get_mut(Self::slot_index(slot))
            && let Some((_, old)) = cell.replace((stream_id, cancel.clone()))
        {
            old.cancel();
        }
        let (base_url, headers, notify) = (
            self.base_url.clone(),
            self.auth_headers(&[]),
            Arc::clone(&self.notify),
        );
        let _ = thread::Builder::new()
            .name("vf-sse-stream".to_owned())
            .spawn(move || {
                let (mut cursor, mut retry_s) = (after.to_string(), 1u32);
                while !cancel.is_cancelled() {
                    let mut on_open = || {
                        (notify)(TransportEvent(TransportEventInner::SseOpened {
                            g,
                            slot,
                            stream_id,
                        }))
                    };
                    let mut on_act = || {
                        retry_s = 1;
                        (notify)(TransportEvent(TransportEventInner::SseActivity {
                            g,
                            slot,
                            stream_id,
                        }));
                    };
                    let mut on_ev = |ty: &str, data: &str| {
                        if ty == "message" {
                            (notify)(TransportEvent(TransportEventInner::SseEvent {
                                g,
                                slot,
                                stream_id,
                                session_uid: session_uid.clone(),
                                data: data.to_owned(),
                            }));
                        }
                    };
                    let exit = stream_sse(
                        &format!("{base_url}{path}"),
                        "GET",
                        &headers,
                        None,
                        &mut cursor,
                        &cancel,
                        &mut on_open,
                        &mut on_act,
                        &mut on_ev,
                    );
                    if matches!(
                        exit,
                        Ok(SseStreamExit::Cancelled) | Ok(SseStreamExit::HttpError { .. })
                    ) || cancel.is_cancelled()
                    {
                        (notify)(TransportEvent(TransportEventInner::SseClosed {
                            g,
                            slot,
                            stream_id,
                            exit,
                        }));
                        break;
                    }
                    let wait = if matches!(
                        exit,
                        Ok(SseStreamExit::Ended {
                            received_activity: true
                        })
                    ) {
                        Duration::from_millis(250)
                    } else {
                        let cur = retry_s;
                        retry_s = (retry_s * 2).min(16);
                        (notify)(TransportEvent(TransportEventInner::SseReconnecting {
                            g,
                            slot,
                            stream_id,
                            retry_in_s: cur,
                        }));
                        Duration::from_secs(u64::from(cur))
                    };
                    if cancel.wait_cancel_timeout(wait) {
                        break;
                    }
                }
            });
    }

    pub(super) fn begin_address_load(
        &mut self,
        app: &mut VfWebApp,
        target: ConnectionTarget,
    ) -> u64 {
        self.close_all_streams();
        app.clear_peek_stream();
        self.address_generation = self.address_generation.saturating_add(1);
        self.address_loading = true;
        self.connection_target = Some(target);
        app.begin_address_load();
        app.state.connection = ConnectionStatus::LoadingHistory;
        self.address_generation
    }

    pub(super) fn load_branch_snapshot(
        &mut self,
        app: &mut VfWebApp,
        sid: &str,
        bid: &str,
        after: AfterLoad,
    ) {
        if sid.is_empty() {
            return;
        }
        let (sid, bid) = (
            sid.to_owned(),
            if bid.is_empty() { "main" } else { bid }.to_owned(),
        );
        let g = self.begin_address_load(
            app,
            ConnectionTarget::Branch {
                session: sid.clone(),
                branch: bid.clone(),
            },
        );
        self.get(
            g,
            FenceScope::Generation,
            &branch_path(&sid, &bid),
            false,
            Box::new(move |this, app, res| {
                this.address_loading = false;
                let snap = match serde_json::from_str::<PathSnapshot>(&res.text) {
                    _ if !res.ok => Err((res.status, extract_error_message(&res.text, res.status))),
                    Err(_) => Err((0, "Invalid path snapshot".to_owned())),
                    Ok(snap) if snap.addr.session != sid || snap.addr.branch != bid => {
                        Err((0, "Snapshot address mismatch".to_owned()))
                    }
                    Ok(snap) => Ok(snap),
                };
                let snap = match snap {
                    Ok(snap) => snap,
                    Err((status, message)) => {
                        this.show_connection_error(app, g, status, message);
                        if let AfterLoad::PluginRun(op) = after {
                            this.dispatch_and_execute(
                                app,
                                UiEvent::PluginRunOpened {
                                    op,
                                    session_uid: None,
                                    message: Some("The session could not be loaded.".to_owned()),
                                },
                            );
                        }
                        return true;
                    }
                };
                let after_seq = snap.last_seq;
                app.load_path_snapshot(snap);
                match after {
                    AfterLoad::Nothing => {}
                    AfterLoad::Compose(text, submit) => {
                        let f = app.settle_compose_new_session(text, submit);
                        this.execute_intents(app, f);
                    }
                    AfterLoad::TeamLaunchpad => {
                        let _ = app.activate_team_launchpad(&sid);
                    }
                    AfterLoad::PluginRun(op) => this.dispatch_and_execute(
                        app,
                        UiEvent::PluginRunOpened {
                            op,
                            session_uid: Some(sid.clone()),
                            message: None,
                        },
                    ),
                    AfterLoad::DangerToast(msg) => push_danger_toast(app, &msg),
                }
                this.flush_drafts(app, false);
                this.spawn_sse_slot(
                    StreamSlot::MainBranch,
                    g,
                    format!("{}/events?after={after_seq}", branch_path(&sid, &bid)),
                    after_seq,
                    sid.clone(),
                );
                this.fetch_session_diff_and_worktree(g, &sid, true);
                this.dispatch_and_execute(app, UiEvent::SessionsStale);
                true
            }),
        );
    }

    pub(super) fn load_team_snapshot(
        &mut self,
        app: &mut VfWebApp,
        team_id: i64,
        keep_stream: bool,
    ) {
        if team_id <= 0 {
            return;
        }
        let g = if keep_stream {
            self.address_generation
        } else {
            self.begin_address_load(app, ConnectionTarget::Team { team: team_id })
        };
        let scope = if keep_stream {
            FenceScope::Team {
                team_id,
                lead_uid: active_session_uid(app),
            }
        } else {
            FenceScope::Generation
        };
        self.get(
            g,
            scope,
            &team_path(team_id),
            false,
            Box::new(move |this, app, res| {
                if !res.ok {
                    if !keep_stream {
                        this.address_loading = false;
                    }
                    this.show_connection_error(
                        app,
                        g,
                        res.status,
                        extract_error_message(&res.text, res.status),
                    );
                    return true;
                }
                let Ok(snap) = serde_json::from_str::<vf_web::app::team::TeamSnapshot>(&res.text)
                else {
                    if !keep_stream {
                        this.address_loading = false;
                    }
                    this.show_connection_error(app, g, 0, "Invalid team snapshot".to_owned());
                    return true;
                };
                if snap.team != team_id {
                    return false;
                }
                if keep_stream {
                    app.load_team_snapshot(snap);
                    return true;
                }
                let (lead_uid, team_after) = (snap.lead.clone(), snap.last_seq);
                this.get(
                    g,
                    FenceScope::Generation,
                    &branch_path(&lead_uid, "main"),
                    false,
                    Box::new(move |this, app, lr| {
                        this.address_loading = false;
                        if !lr.ok {
                            this.show_connection_error(
                                app,
                                g,
                                lr.status,
                                extract_error_message(&lr.text, lr.status),
                            );
                            return true;
                        }
                        let Ok(ls) = serde_json::from_str::<PathSnapshot>(&lr.text) else {
                            this.show_connection_error(
                                app,
                                g,
                                0,
                                "Invalid team lead snapshot".to_owned(),
                            );
                            return true;
                        };
                        if ls.addr.session != lead_uid || ls.addr.branch != "main" {
                            this.show_connection_error(
                                app,
                                g,
                                0,
                                "Team branch address mismatch".to_owned(),
                            );
                            return true;
                        }
                        let lead_after = ls.last_seq;
                        app.load_team_snapshot(snap);
                        app.load_team_lead_path(ls);
                        if let Some(t) = app.team.as_mut()
                            && let Some(open) = this
                                .ui_state
                                .snapshot()
                                .team_activity_open
                                .get(&team_id.to_string())
                                .copied()
                        {
                            t.activity_open = open;
                        }
                        this.spawn_sse_slot(
                            StreamSlot::MainTeam,
                            g,
                            format!("{}/events?after={team_after}", team_path(team_id)),
                            team_after,
                            lead_uid.clone(),
                        );
                        this.spawn_sse_slot(
                            StreamSlot::TeamLead,
                            g,
                            format!(
                                "{}/events?after={lead_after}",
                                branch_path(&lead_uid, "main")
                            ),
                            lead_after,
                            lead_uid,
                        );
                        this.sync_member_peek(app);
                        this.dispatch_and_execute(app, UiEvent::SessionsStale);
                        true
                    }),
                );
                true
            }),
        );
    }

    pub(super) fn fetch_model_catalog(&mut self, g: u64, evict_model: Option<String>) {
        self.seqs.models = self.seqs.models.saturating_add(1);
        let seq = self.seqs.models;
        let (m, path) = match &evict_model {
            Some(v) => ("POST", format!("/v1/models/{}/evict", url_encode(v))),
            None => ("GET", "/v1/models".to_owned()),
        };
        self.request_http(
            g,
            FenceScope::Generation,
            true,
            false,
            m,
            &path,
            None,
            None,
            None,
            Box::new(move |this, app, res| {
                if seq < this.seqs.models_applied {
                    return false;
                }
                this.seqs.models_applied = seq;
                let failure = evict_model.map(|v| format!("Could not unload {v}"));
                if let Ok(page) = serde_json::from_str::<ModelCatalogPage>(&res.text) {
                    this.dispatch_and_execute(
                        app,
                        UiEvent::ModelsLoaded {
                            page,
                            error: (!res.ok).then_some(failure).flatten(),
                        },
                    );
                    return true;
                }
                if !res.ok {
                    this.dispatch_and_execute(
                        app,
                        UiEvent::ModelsLoaded {
                            page: ModelCatalogPage::default(),
                            error: Some(failure.unwrap_or_else(|| {
                                if res.status > 0 {
                                    format!("HTTP {}", res.status)
                                } else {
                                    "Network error".to_owned()
                                }
                            })),
                        },
                    );
                    return true;
                }
                false
            }),
        );
    }

    pub(super) fn fetch_session_list(&mut self, g: u64, archived: bool) {
        let seq = if archived {
            self.seqs.archived += 1;
            self.seqs.archived
        } else {
            self.seqs.sessions += 1;
            self.seqs.sessions
        };
        let path = if archived {
            "/v1/sessions?archived=true&limit=50"
        } else {
            "/v1/sessions?limit=100"
        };
        self.request_http(
            g,
            FenceScope::Generation,
            false,
            true,
            "GET",
            path,
            None,
            None,
            Some(Box::new(move |this, app, _| {
                this.dispatch_and_execute(app, UiEvent::SessionListAborted { archived });
                true
            })),
            Box::new(move |this, app, res| {
                if seq
                    != if archived {
                        this.seqs.archived
                    } else {
                        this.seqs.sessions
                    }
                {
                    return false;
                }
                let page = res
                    .ok
                    .then(|| serde_json::from_str::<SessionPage>(&res.text).ok())
                    .flatten();
                this.dispatch_and_execute(
                    app,
                    match (archived, page) {
                        (false, Some(p)) => UiEvent::SessionsLoaded {
                            page: p,
                            now_ms: wall_now_ms(),
                        },
                        (false, None) => UiEvent::SessionsFailed,
                        (true, Some(p)) => UiEvent::ArchivedSessionsLoaded { page: p },
                        (true, None) => UiEvent::ArchivedSessionsFailed,
                    },
                );
                true
            }),
        );
    }

    pub(super) fn fetch_global_settings(&mut self, g: u64) {
        self.seqs.settings = self.seqs.settings.saturating_add(1);
        let seq = self.seqs.settings;
        self.get(
            g,
            FenceScope::Generation,
            "/v1/settings",
            false,
            Box::new(move |this, app, res| {
                if seq != this.seqs.settings || !res.ok || res.text.is_empty() {
                    return false;
                }
                this.dispatch_and_execute(app, UiEvent::GlobalSettings { payload: res.text });
                true
            }),
        );
    }

    pub(super) fn fetch_session_diff_and_worktree(
        &mut self,
        g: u64,
        sid: &str,
        include_diff: bool,
    ) {
        if sid.is_empty() {
            return;
        }
        let scope = FenceScope::Session {
            session_uid: sid.to_owned(),
        };
        if include_diff {
            let sid_d = sid.to_owned();
            self.get(
                g,
                scope.clone(),
                &format!("{}/diff", session_path(&sid_d)),
                false,
                Box::new(move |_, app, res| {
                    res.ok
                        && serde_json::from_str::<GitDiffView>(&res.text)
                            .map(|d| app.set_session_diff(&sid_d, d))
                            .is_ok()
                }),
            );
        }
        self.seqs.worktree = self.seqs.worktree.saturating_add(1);
        let (seq, sid_w) = (self.seqs.worktree, sid.to_owned());
        self.get(
            g,
            scope,
            &format!("{}/worktree", session_path(&sid_w)),
            true,
            Box::new(move |this, app, res| {
                if seq != this.seqs.worktree {
                    return false;
                }
                app.set_worktree_info(
                    &sid_w,
                    res.ok
                        .then(|| serde_json::from_str::<WorktreeInfo>(&res.text).ok())
                        .flatten(),
                );
                true
            }),
        );
    }

    pub(super) fn fail_connection(&mut self, app: &mut VfWebApp, status: ConnectionStatus) {
        app.fail_connection(status, wall_now_ms());
    }

    pub(super) fn require_sign_in(&mut self, app: &mut VfWebApp, g: u64) {
        if g != self.address_generation {
            return;
        }
        self.close_all_streams();
        app.clear_peek_stream();
        self.address_loading = false;
        self.address_generation = self.address_generation.saturating_add(1);
        app.clear_global_settings();
        self.fail_connection(app, ConnectionStatus::AuthRequired);
    }

    pub(super) fn show_connection_error(
        &mut self,
        app: &mut VfWebApp,
        g: u64,
        status: u16,
        message: String,
    ) {
        if g != self.address_generation {
            return;
        }
        if status == 401 {
            self.require_sign_in(app, g);
            return;
        }
        self.close_all_streams();
        app.clear_peek_stream();
        self.address_loading = false;
        if matches!(status, 403 | 404 | 410) {
            let is_team = matches!(self.connection_target, Some(ConnectionTarget::Team { .. }));
            self.fail_connection(
                app,
                ConnectionStatus::Unavailable {
                    target: if is_team {
                        UnavailableTarget::Team
                    } else {
                        UnavailableTarget::Session
                    },
                },
            );
            app.sessions.stale = true;
        } else {
            self.fail_connection(app, ConnectionStatus::Error { message });
        }
    }
}

pub(super) fn set_connection_connected(app: &mut VfWebApp) -> bool {
    app.plugin_offline_since_ms = None;
    if matches!(app.state.connection, ConnectionStatus::Connected) {
        return false;
    }
    if matches!(app.state.connection, ConnectionStatus::Reconnecting { .. }) {
        app.snap_surface_motion();
    }
    app.state.connection = ConnectionStatus::Connected;
    true
}
pub(super) fn to_json_bytes<T: Serialize + ?Sized>(val: &T) -> Option<Vec<u8>> {
    serde_json::to_string(val).ok().map(String::into_bytes)
}
pub(super) fn active_session_uid(app: &VfWebApp) -> String {
    if let Some(t) = &app.team {
        return t.snapshot.lead.clone();
    }
    app.state
        .session
        .as_ref()
        .map_or_else(String::new, |s| s.uid.clone())
}
pub(super) fn active_branch_id(app: &VfWebApp) -> String {
    if app.team.is_some() {
        return "main".to_owned();
    }
    app.state.active_branch_id().unwrap_or("main").to_owned()
}
pub(super) fn push_danger_toast(app: &mut VfWebApp, msg: &str) {
    app.state.toast_action = None;
    app.state.toast = Some(ToastMessage {
        text: msg.to_owned(),
        tone: ToastTone::Danger,
    });
}
pub(super) fn wall_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
pub(super) fn extract_cmd_addr(cmd: &Value) -> Option<(String, String)> {
    let a = cmd.get("addr")?;
    Some((
        a.get("session")?.as_str()?.to_owned(),
        a.get("branch")
            .and_then(Value::as_str)
            .unwrap_or("main")
            .to_owned(),
    ))
}
pub(super) fn command_accepted(d: Option<&Value>) -> bool {
    d.is_some_and(|v| {
        v.get("code").is_none() && v.get("status").and_then(Value::as_str) != Some("rejected")
    })
}
pub(super) fn command_failure(d: Option<&Value>, status: u16) -> Option<String> {
    if let Some(v) = d {
        if let Some(m) = v.get("message").and_then(Value::as_str)
            && !m.is_empty()
        {
            return Some(m.to_owned());
        }
        if let Some(c) = v.get("code").and_then(Value::as_str) {
            return Some(format!("Request failed ({c})"));
        }
    }
    Some(if status > 0 {
        format!("HTTP {status}")
    } else {
        "Request failed".to_owned()
    })
}
pub(super) fn build_plugin_reply(
    kind: &str,
    plugin_id: String,
    request: String,
    status: u16,
    payload: String,
) -> Option<UiEvent> {
    Some(UiEvent::PluginReply {
        kind: serde_json::from_str(&format!("\"{kind}\"")).ok()?,
        plugin_id,
        request,
        status,
        payload,
    })
}
pub(super) fn parse_action_response(
    raw: &str,
    data: Option<&Value>,
    status: u16,
) -> ActionResponse {
    if let Ok(parsed) = serde_json::from_str::<ActionResponse>(raw) {
        return parsed;
    }
    if let Some(v) = data
        && let (Some(c), Some(m)) = (
            v.get("code").and_then(Value::as_str),
            v.get("message").and_then(Value::as_str),
        )
    {
        return ActionResponse::Rejected {
            code: c.to_owned(),
            message: m.to_owned(),
        };
    }
    ActionResponse::Rejected {
        code: if status > 0 {
            format!("http_{status}")
        } else {
            "transport".to_owned()
        },
        message: if status > 0 {
            format!("HTTP {status}")
        } else {
            "Request failed".to_owned()
        },
    }
}
pub(super) fn extract_error_message(raw: &str, status: u16) -> String {
    if let Ok(v) = serde_json::from_str::<Value>(raw)
        && let Some(m) = v.get("message").and_then(Value::as_str)
        && !m.is_empty()
    {
        return m.to_owned();
    }
    if status == 0 && !raw.trim().is_empty() {
        return raw.trim().to_owned();
    }
    if status > 0 {
        format!("HTTP {status}")
    } else {
        "Request failed".to_owned()
    }
}
pub(super) fn session_path(sid: &str) -> String {
    format!("/v1/sessions/{}", url_encode(sid))
}
pub(super) fn branch_path(sid: &str, bid: &str) -> String {
    format!(
        "/v1/sessions/{}/branches/{}",
        url_encode(sid),
        url_encode(if bid.is_empty() { "main" } else { bid })
    )
}
pub(super) fn team_path(tid: i64) -> String {
    format!("/v1/teams/{tid}")
}
pub(super) fn member_path(tid: i64, sid: &str) -> String {
    format!("/v1/teams/{tid}/members/{}", url_encode(sid))
}
pub(super) fn plugin_path(sid: &str, pid: &str) -> String {
    if sid.is_empty() {
        format!("/v1/plugins/{}", url_encode(pid))
    } else {
        format!("{}/plugins/{}", session_path(sid), url_encode(pid))
    }
}
pub(super) fn url_encode(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}
