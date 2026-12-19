use serde::{Deserialize, Serialize};
use serde_json::Value;
use vf_harness_proto::{
    events::{KernelCommand, RunPhase},
    tree::{OpId, SessionAddr},
};

use super::VfWebApp;
use crate::state::{ClientIntent, ConnectionStatus, PermissionMode, ToastMessage, ToastTone};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PluginRunRequest {
    pub op: String,
    pub instance: String,
    pub action: String,
    pub plugin: String,
    pub tool: String,
    pub args: Value,
    pub summary: String,
}

pub(super) enum PageRun {
    /// The page waits for its run conversation. `reused` is set when that conversation already exists.
    Opening { request: PluginRunRequest, reused: bool },
    Active { request: PluginRunRequest, addr: SessionAddr, id: Option<i64>, stop: bool, opened: bool },
}

impl VfWebApp {
    fn page_session_addr(&self) -> Option<SessionAddr> {
        let session = self.state.session.as_ref()?;
        let page_session = [&self.global.origin, &self.global.run_session].into_iter()
            .any(|uid| uid.as_deref() == Some(session.uid.as_str()));
        // A page never runs in a team or in an empty conversation that starts as a team.
        if session.uid.is_empty() || self.team.is_some() || self.is_team_launchpad()
            || self.global.route.is_some() && !page_session
        {
            return None;
        }
        Some(SessionAddr {
            session: session.uid.clone(),
            branch: self.state.active_branch_id()?.to_owned(),
        })
    }

    fn page_run_addr(&self) -> Option<SessionAddr> {
        let session = self.state.session.as_ref()?;
        if session.archived || self.state.is_read_only_member()
            || self.state.permissions.is_some_and(|p| p.mode == PermissionMode::Plan)
            || self.global.route.is_some() && self.global_origin().is_none()
        {
            return None;
        }
        self.page_session_addr()
    }

    fn page_run_allowed(&self, plugin: &str) -> bool {
        !self.address_loading && self.state.connection == ConnectionStatus::Connected
            && self.state.plugin_enabled(plugin)
    }

    pub(crate) fn page_run_action(&self, instance: &str) -> Option<(&str, crate::view_renderer::PageRunPhase)> {
        use crate::view_renderer::PageRunPhase;
        if let Some(PageRun::Opening { request: run, .. }) = self.page_runs.get(instance) {
            return Some((run.action.as_str(), PageRunPhase::Opening));
        }
        let addr = self.page_session_addr()?;
        if let Some(PageRun::Active { addr: active, request, .. }) = self.page_runs.get(instance)
            && *active == addr
        {
            return Some((&request.action, PageRunPhase::Running));
        }
        let queued = self.composer.queued_plugin_run(&addr.session, &addr.branch, instance)?;
        queued.plugin_run.as_ref().map(|run| (run.action.as_str(), PageRunPhase::Queued))
    }

    pub(super) fn start_page_run(&mut self, run: PluginRunRequest, intents: &mut Vec<ClientIntent>) {
        if !self.page_run_allowed(&run.plugin) || self.page_run_action(&run.instance).is_some() {
            return;
        }
        if let Some(addr) = self.page_run_addr() {
            self.dispatch_page_run(addr, run, false, intents);
        } else {
            self.open_page_run_session(run, intents);
        }
        self.needs_rerender = true;
    }

    /// Sends a page run to `addr`, or queues it behind a live run, a pending send or earlier queued work.
    fn dispatch_page_run(&mut self, addr: SessionAddr, run: PluginRunRequest, opened: bool, intents: &mut Vec<ClientIntent>) {
        if self.state.branch_has_live_run(&addr.branch)
            || self.composer.has_pending_send_for(&addr.session, &addr.branch)
            || self.sending_page_run(&addr.session, &addr.branch)
        {
            self.composer.enqueue_plugin_run(&addr.session, &addr.branch, run);
        } else if self.composer.front_queued(&addr.session, &addr.branch).is_some() {
            self.composer.enqueue_plugin_run(&addr.session, &addr.branch, run);
            if let Some(next) = self.dispatch_next_queued(&addr.session, &addr.branch) { intents.push(next); }
        } else {
            intents.push(self.send_page_run(addr, run, opened));
        }
    }

    fn is_global_run_page(&self, instance: &str) -> bool {
        matches!(&self.global.route, Some(crate::global_stage::GlobalRoute::Page { plugin, view, param })
            if crate::view_renderer::instance(plugin, view, param.as_deref()) == instance)
    }

    fn open_page_run_session(&mut self, run: PluginRunRequest, intents: &mut Vec<ClientIntent>) -> bool {
        if !self.is_global_run_page(&run.instance) || !self.global.catalog_loaded
            || self.page_runs.values().any(|run| matches!(run, PageRun::Opening { .. }))
        {
            return false;
        }
        // A missing or archived origin has nothing to return to, so the new conversation takes its place.
        if self.global_origin().is_none() {
            self.global.origin = None;
            self.global.origin_team = None;
        }
        let cwd = self.current_workspace().unwrap_or_else(|| ".".into());
        // Runs from a page share one conversation per workspace, named after the plugin.
        // The open conversation is never reused, because it just declined the run.
        let current = self.state.session.as_ref().map(|session| session.uid.as_str());
        let session_uid = self.run_session_title(&run.plugin).and_then(|title| self.sessions.rows.iter()
            .filter(|row| !row.archived && row.team.is_none() && row.workspace == cwd && row.title == title
                && Some(row.uid.as_str()) != current)
            .max_by_key(|row| row.updated_ms).map(|row| row.uid.clone()));
        let reused = session_uid.is_some();
        intents.push(ClientIntent::OpenPluginRunSession { cwd, op: run.op.clone(), session_uid });
        self.page_runs.insert(run.instance.clone(), PageRun::Opening { request: run, reused });
        true
    }

    /// The title of the conversation a plugin's page runs in, from its manifest.
    fn run_session_title(&self, plugin: &str) -> Option<String> {
        let title = self.state.global_plugins().find(|entry| entry.plugin_id == plugin)?.title.as_deref()?;
        Some(session_title(title)).filter(|title| !title.is_empty())
    }

    fn send_page_run(&mut self, addr: SessionAddr, run: PluginRunRequest, opened: bool) -> ClientIntent {
        let command = KernelCommand::RunPluginTool {
            addr: addr.clone(), op: OpId(run.op.clone()), plugin: run.plugin.clone(),
            tool: run.tool.clone(), args: run.args.clone(), summary: run.summary.clone(),
        };
        self.page_runs.insert(run.instance.clone(), PageRun::Active {
            addr: addr.clone(), request: run, id: None, stop: false, opened,
        });
        ClientIntent::RunPluginTool { session_uid: addr.session, branch_id: addr.branch, command }
    }

    pub(super) fn sending_page_run(&self, session: &str, branch: &str) -> bool {
        self.page_runs.values().any(|run| matches!(run, PageRun::Active { addr, id: None, .. }
            if addr.session == session && addr.branch == branch))
    }

    pub(super) fn send_queued_page_run(&mut self, session: &str, branch: &str, run: PluginRunRequest) -> Option<ClientIntent> {
        let addr = self.page_run_addr()?;
        (addr.session == session && addr.branch == branch && self.page_run_allowed(&run.plugin))
            .then(|| self.send_page_run(addr, run, false))
    }

    pub(super) fn settle_plugin_run_open(&mut self, op: &str, session: Option<&str>, message: Option<String>,
        intents: &mut Vec<ClientIntent>) {
        let Some(instance) = self.page_runs.iter().find_map(|(instance, run)|
            matches!(run, PageRun::Opening { request, .. } if request.op == op).then(|| instance.clone()))
        else { return; };
        let Some(PageRun::Opening { request: run, reused }) = self.page_runs.remove(&instance) else { return; };
        self.needs_rerender = true;
        let Some(session) = session else {
            self.page_run_error(message);
            return;
        };
        if !self.is_global_run_page(&instance) || self.state.session.as_ref().is_none_or(|s| s.uid != session)
        {
            return;
        }
        let kept_origin = self.global.origin.is_some();
        if !kept_origin {
            self.global.origin = Some(session.to_owned());
        }
        self.global.run_session = Some(session.to_owned());
        // A plugin run is a single agent's turn.
        self.launchpad_team = None;
        if !self.page_run_allowed(&run.plugin) { return; }
        let Some(addr) = self.page_run_addr() else {
            if reused {
                // The reused conversation cannot run it, for example in Plan mode. Open a new one instead.
                self.global.run_session = None;
                if !kept_origin {
                    self.global.origin = None;
                }
                let cwd = self.current_workspace().unwrap_or_else(|| ".".into());
                intents.push(ClientIntent::OpenPluginRunSession { cwd, op: run.op.clone(), session_uid: None });
                self.page_runs.insert(instance, PageRun::Opening { request: run, reused: false });
            } else {
                self.page_run_error(None);
            }
            return;
        };
        let plugin_title = self.run_session_title(&run.plugin);
        if !reused {
            let title = plugin_title.clone().unwrap_or_else(|| session_title(&run.summary));
            if !title.is_empty() {
                intents.push(ClientIntent::UpdateSession {
                    session_uid: session.into(), expected_meta_rev: self.state.session_meta_rev.unwrap_or(0),
                    title: Some(title), archived: None, cwd: None,
                });
            }
        }
        if kept_origin {
            let text = match plugin_title.filter(|_| reused) {
                Some(title) => format!("Running in {title}"),
                None => "Running in a new chat".into(),
            };
            self.state.toast = Some(ToastMessage { text, tone: ToastTone::Default });
        }
        // A reused conversation can hold earlier work, so the run takes its turn there. It does not count
        // as opened, so a stale session reply can still open a new one.
        self.dispatch_page_run(addr, run, !reused, intents);
    }

    pub(super) fn stop_page_run(&mut self, instance: &str, intents: &mut Vec<ClientIntent>) {
        let Some(current) = self.page_session_addr() else { return; };
        if let Some(queued) = self.composer.queued_plugin_run(&current.session, &current.branch, instance) {
            let id = queued.id.clone();
            self.composer.take_queued_by_id(&current.session, &current.branch, &id);
            self.queue_tray.note_deleted(&id);
        } else if let Some(PageRun::Active { addr, id, stop, .. }) = self.page_runs.get_mut(instance)
            && *addr == current && !*stop
        {
            *stop = true;
            if let Some(run_id) = *id {
                intents.push(ClientIntent::StopRun { session_uid: addr.session.clone(), branch_id: addr.branch.clone(), run_id });
            }
        }
        self.needs_rerender = true;
    }

    pub(super) fn settle_plugin_run_reply(&mut self, session: &str, op: &str, id: Option<i64>,
        message: Option<String>, new_session_required: bool, intents: &mut Vec<ClientIntent>) {
        let Some(instance) = self.page_runs.iter().find_map(|(instance, run)|
            matches!(run, PageRun::Active { addr, request, .. } if addr.session == session && request.op == op)
                .then(|| instance.clone()))
        else { return; };
        if let Some(run_id) = id.filter(|id| !self.state.terminal_runs.contains(id)) {
            if let Some(PageRun::Active { addr, id: active_id, stop, .. }) = self.page_runs.get_mut(&instance) {
                *active_id = Some(run_id);
                if *stop {
                    intents.push(ClientIntent::StopRun { session_uid: addr.session.clone(), branch_id: addr.branch.clone(), run_id });
                }
            }
        } else if let Some(PageRun::Active { addr, request, opened, stop, .. }) = self.page_runs.remove(&instance) {
            if id.is_none() {
                let recovered = new_session_required && !opened && !stop && self.page_run_allowed(&request.plugin)
                    && self.open_page_run_session(request, intents);
                if !recovered && !stop { self.page_run_error(message); }
            } else if let Some(next) = self.dispatch_next_queued(&addr.session, &addr.branch) {
                intents.push(next);
            }
        }
        self.needs_rerender = true;
    }

    pub(super) fn settle_page_run_closed(&mut self, session: &str, branch: &str, run_id: i64) {
        self.page_runs.retain(|_, run| !matches!(run, PageRun::Active { addr, id: Some(id), .. }
            if addr.session == session && addr.branch == branch && *id == run_id));
    }

    pub(super) fn discard_opening_page_runs(&mut self) {
        self.page_runs.retain(|_, run| !matches!(run, PageRun::Opening { .. }));
    }

    pub(super) fn reconcile_page_runs(&mut self) {
        let Some(session) = self.state.session.as_ref() else { return; };
        self.page_runs.retain(|_, run| match run {
            PageRun::Opening { .. } => true,
            PageRun::Active { addr, id: Some(id), .. } if addr.session == session.uid => {
                self.state.active_runs.get(&addr.branch).is_some_and(|run| run.run_id == *id
                    && matches!(run.phase, RunPhase::Running | RunPhase::Parked))
            }
            PageRun::Active { .. } => false,
        });
    }

    pub(super) fn page_run_error(&mut self, message: Option<String>) {
        self.state.toast = Some(ToastMessage {
            text: message.filter(|text| !text.trim().is_empty()).unwrap_or_else(|| "Plugin action failed".into()),
            tone: ToastTone::Danger,
        });
    }
}

/// The first nonblank line of `text`, cut to the length of a conversation title.
fn session_title(text: &str) -> String {
    text.lines().map(str::trim).find(|line| !line.is_empty()).unwrap_or_default().chars().take(36).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{global_stage::GlobalRoute, state::PluginRegistration};
    use serde_json::json;
    use vf_harness_proto::{ext::Origin, tree::SessionMeta};

    fn run() -> PluginRunRequest {
        PluginRunRequest {
            op: "analyze-1".into(), instance: "audio/review/".into(), action: "footer/primary".into(),
            plugin: "audio".into(), tool: "analyze".into(), args: json!({"source":"studio"}),
            summary: "Analyze audio".into(),
        }
    }

    fn app() -> VfWebApp {
        let mut app = VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.state.connection = ConnectionStatus::Connected;
        app.state.register_plugin_entry(PluginRegistration {
            plugin_id: "audio".into(), origin: Origin::UserGlobal, ..Default::default()
        });
        app.global.catalog_loaded = true;
        app.global.route = Some(GlobalRoute::Page { plugin: "audio".into(), view: "review".into(), param: None });
        app
    }

    fn pin(app: &mut VfWebApp, uid: &str, archived: bool) {
        app.state.session = Some(SessionMeta {
            uid: uid.into(), title: "Review".into(), active_branch: "main".into(), archived,
            created_ms: 0, workspace_root: ".".into(),
        });
        app.global.origin = Some(uid.into());
    }

    #[test]
    fn missing_and_archived_origins_open_one_session_and_send_with_its_address() {
        for archived in [false, true] {
            let mut app = app();
            if archived { pin(&mut app, "archived", true); }
            let mut intents = Vec::new();
            app.start_page_run(run(), &mut intents);
            app.start_page_run(run(), &mut intents);
            assert!(matches!(intents.as_slice(), [ClientIntent::OpenPluginRunSession { .. }]));
            intents.clear();
            pin(&mut app, "fresh", false);
            app.global.origin = None;
            app.settle_plugin_run_open("analyze-1", Some("fresh"), None, &mut intents);
            assert_eq!(app.global_origin(), Some("fresh"));
            assert!(matches!(intents.as_slice(), [
                ClientIntent::UpdateSession { title: Some(title), .. },
                ClientIntent::RunPluginTool { command: KernelCommand::RunPluginTool { addr, args, summary, .. }, .. },
            ] if title == "Analyze audio" && addr.session == "fresh"
                && args["source"] == "studio" && summary == "Analyze audio"));
        }
    }

    #[test]
    fn opening_a_run_session_preserves_global_view_data_and_sidebar_position() {
        for archived in [false, true] {
            let mut app = app();
            if archived { pin(&mut app, "old", true); }
            app.state.register_plugin_entry(PluginRegistration { plugin_id: "project".into(), ..Default::default() });
            let live = json!({"live_state":{"mix":"studio"}});
            app.state.plugin_view_data.insert("audio".into(), live.clone());
            app.state.plugin_view_data.insert("project".into(), json!({"live_state":{"mix":"project"}}));
            app.state.set_local_value("audio/review/", "mix", json!("studio"));
            app.state.set_local_value("project/review/", "mix", json!("project"));
            app.page_interaction.sidebar_scroll = 125.0;
            let mut intents = Vec::new();
            app.start_page_run(run(), &mut intents);
            assert!(matches!(intents.as_slice(), [ClientIntent::OpenPluginRunSession { .. }]));
            app.begin_address_load();
            app.load_snapshot(serde_json::from_value(json!({"session":{
                "uid":"fresh","title":"","workspace_root":".","active_branch":"main","created_ms":0,"archived":false
            }})).unwrap());
            app.settle_plugin_run_open("analyze-1", Some("fresh"), None, &mut Vec::new());
            assert_eq!(app.global_origin(), Some("fresh"));
            assert_eq!(app.page_interaction.sidebar_scroll, 125.0);
            assert_eq!(app.state.plugin_view_data["audio"], live);
            assert_eq!(app.state.local_states["audio/review/"]["mix"], "studio");
            assert!(!app.state.plugin_view_data.contains_key("project"));
            assert!(!app.state.local_states.contains_key("project/review/"));
        }
    }

    fn editor_actions(submit: vf_harness_proto::view::ViewAction, binding: &str) -> (crate::view_renderer::ViewButtonAction, crate::view_renderer::ViewButtonAction) {
        use crate::view_renderer::{InputKind, ViewButtonAction};
        use vf_harness_proto::view::{RunArgs, ViewAction};
        let field = ViewButtonAction {
            id: "field".into(), plugin_id: "audio".into(), instance_id: "audio/review/".into(),
            action: submit.clone(), doc: std::sync::Arc::new(json!({"mix":"old"})), item: None,
            value: json!("old"), input: Some(InputKind::Text { multiline: false }),
            plugin_title: "Audio".into(), target_title: "Review".into(), button_label: None, disabled: None,
            on_change: Some(submit), keep_menu_open: false,
        };
        let run = ViewButtonAction {
            id: "footer/primary".into(), input: None, on_change: None,
            action: ViewAction::Run { tool: "analyze".into(),
                args: RunArgs::Expression(format!("object(\"source\", {binding})")), summary: "Analyze".into() },
            ..field.clone()
        };
        (field, run)
    }

    #[test]
    fn button_click_commits_an_edit_before_evaluating_run_args() {
        use crate::app::UiEvent;
        use vf_harness_proto::view::ViewAction;
        let mut app = app();
        pin(&mut app, "review", false);
        let (field, run) = editor_actions(ViewAction::SetLocal { key: "mix".into(), value: None }, "$local.mix");
        app.page_frame.actions = vec![field, run];
        app.handle_hit_action("view:edit", "field", &mut Vec::new());
        app.dispatch_ui_event(UiEvent::EphemeralInput {
            id: "field".into(), purpose: "plugin-field".into(), text: "new mix".into(), is_composing: false,
        });
        app.now_ms += 100;
        let mut intents = Vec::new();
        app.handle_hit_action("view:button", "footer/primary", &mut intents);
        assert_eq!(app.state.local_states["audio/review/"]["mix"], "new mix");
        assert!(matches!(intents.as_slice(), [
            ClientIntent::RunPluginTool { command: KernelCommand::RunPluginTool { args, .. }, .. }
        ] if args["source"] == "new mix"));
        assert!(app.dispatch_ui_event(UiEvent::EphemeralBlur { id: "field".into(), purpose: "plugin-field".into() }).is_empty());
        assert!(app.page_interaction.edit_due.is_none());
    }

    #[test]
    fn run_waits_for_a_submitted_edit_to_refresh_the_view_document() {
        use crate::app::UiEvent;
        use crate::app::plugin_pages::PluginRequest;
        use vf_harness_proto::view::ViewAction;
        let mut app = app();
        pin(&mut app, "review", false);
        app.state.plugin_registrations.get_mut("audio").unwrap().views.push(
            serde_json::from_value(json!({"id":"review","title":"Review","data":{"mix":"state.mix"},
                "spec":{"sections":[{"kind":"section"}]}})).unwrap());
        let (field, run) = editor_actions(
            ViewAction::Invoke { tool: "set_mix".into(), args: Some("object(\"mix\", $local.value)".into()), then_open: None }, "$doc.mix");
        app.page_frame.actions = vec![field, run];
        app.handle_hit_action("view:edit", "field", &mut Vec::new());
        app.dispatch_ui_event(UiEvent::EphemeralInput {
            id: "field".into(), purpose: "plugin-field".into(), text: "new mix".into(), is_composing: false,
        });
        let mut intents = Vec::new();
        app.handle_hit_action("view:button", "footer/primary", &mut intents);
        let [ClientIntent::PluginUiCall { op_id, args, .. }] = intents.as_slice() else { panic!("{intents:?}") };
        assert_eq!(args["mix"], "new mix");
        let reply = |kind, request: String, payload: Value| UiEvent::PluginReply {
            kind, plugin_id: "audio".into(), request, status: 200, payload: payload.to_string(),
        };
        let intents = app.dispatch_ui_event(reply(PluginRequest::UiCall, op_id.clone(), json!({"is_error":false})));
        let [ClientIntent::PluginViewState { request, .. }] = intents.as_slice() else { panic!("{intents:?}") };
        assert!(app.dispatch_ui_event(reply(PluginRequest::ViewState, request.clone(),
            json!({"plugin_id":"audio","live_state":{"mix":"new mix"}}))).is_empty());
        app.prepare_plugin_frame();
        assert!(app.frame_intents.iter().any(|intent| matches!(intent,
            ClientIntent::RunPluginTool { command: KernelCommand::RunPluginTool { args, .. }, .. }
            if args["source"] == "new mix")));
    }

    #[test]
    fn stale_session_rejection_opens_at_most_one_replacement_session() {
        let mut app = app();
        pin(&mut app, "review", false);
        app.start_page_run(run(), &mut Vec::new());
        let mut intents = Vec::new();
        app.settle_plugin_run_reply("review", "analyze-1", None, None, true, &mut intents);
        app.settle_plugin_run_reply("review", "analyze-1", None, None, true, &mut intents);
        assert!(matches!(intents.as_slice(), [ClientIntent::OpenPluginRunSession { .. }]));
        pin(&mut app, "fresh", false);
        app.settle_plugin_run_open("analyze-1", Some("fresh"), None, &mut Vec::new());
        intents.clear();
        app.settle_plugin_run_reply("fresh", "analyze-1", None, Some("Plan mode".into()), true, &mut intents);
        assert!(intents.is_empty());
        assert_eq!(app.state.toast.unwrap().text, "Plan mode");
    }

    #[test]
    fn stop_waits_for_the_matching_run_ack_and_closes_with_the_run() {
        let mut app = app();
        pin(&mut app, "review", false);
        let mut intents = Vec::new();
        app.start_page_run(run(), &mut intents);
        assert!(matches!(intents.as_slice(), [ClientIntent::RunPluginTool { .. }]));
        intents.clear();
        app.stop_page_run("audio/review/", &mut intents);
        app.settle_plugin_run_reply("other", "analyze-1", Some(1), None, false, &mut intents);
        assert!(intents.is_empty());
        app.settle_plugin_run_reply("review", "analyze-1", Some(2), None, false, &mut intents);
        assert!(matches!(intents.as_slice(), [ClientIntent::StopRun { session_uid, run_id: 2, .. }]
            if session_uid == "review"));
        app.settle_page_run_closed("review", "main", 2);
        assert_eq!(app.page_run_action("audio/review/"), None);
    }

    #[test]
    fn only_a_running_or_parked_run_queues_the_next_page_run() {
        use crate::state::ActiveRunState;
        for (phase, live) in [
            (RunPhase::Running, true), (RunPhase::Parked, true),
            (RunPhase::Aborted, false), (RunPhase::Failed, false), (RunPhase::Interrupted, false),
        ] {
            let mut app = app();
            pin(&mut app, "review", false);
            let mut intents = Vec::new();
            app.start_page_run(run(), &mut intents);
            app.settle_plugin_run_reply("review", "analyze-1", Some(2), None, false, &mut intents);
            app.state.active_runs.insert("main".into(), ActiveRunState {
                run_id: 2, epoch: 1, phase, turn_key: None, resume_turn_key: None, started_ms: 0, elapsed_s: 0,
                streaming_text: String::new(), streaming_reasoning: String::new(), reasoning_collapsed: false,
                active_tool_count: 0, progress: None,
            });
            app.reconcile_page_runs();
            assert_eq!(app.page_run_action("audio/review/").is_some(), live, "{phase:?}");
            intents.clear();
            let again = PluginRunRequest { op: "analyze-2".into(), instance: "audio/sources/".into(), ..run() };
            app.start_page_run(again, &mut intents);
            if live {
                assert!(intents.is_empty(), "{phase:?}: {intents:?}");
                assert!(app.composer.front_queued("review", "main").is_some(), "{phase:?}");
            } else {
                assert!(matches!(intents.as_slice(), [ClientIntent::RunPluginTool {
                    command: KernelCommand::RunPluginTool { op, .. }, .. }] if op.0 == "analyze-2"), "{phase:?}: {intents:?}");
                assert!(app.composer.front_queued("review", "main").is_none(), "{phase:?}");
            }
        }
    }

    #[test]
    fn run_after_an_edit_is_dropped_when_the_refreshed_view_disables_it() {
        use crate::app::UiEvent;
        use crate::app::plugin_pages::PluginRequest;
        use vf_harness_proto::view::ViewAction;
        for (mix, runs) in [("new mix", true), ("1000x1400", false)] {
            let mut app = app();
            pin(&mut app, "review", false);
            app.state.plugin_registrations.get_mut("audio").unwrap().views.push(
                serde_json::from_value(json!({"id":"review","title":"Review","data":{"mix":"state.mix","ready":"state.ready"},
                    "spec":{"sections":[{"kind":"section"}]}})).unwrap());
            let (field, mut run) = editor_actions(
                ViewAction::Invoke { tool: "set_mix".into(), args: Some("object(\"mix\", $local.value)".into()), then_open: None }, "$doc.mix");
            run.disabled = Some("$doc.ready == false".into());
            app.page_frame.actions = vec![field, run];
            app.handle_hit_action("view:edit", "field", &mut Vec::new());
            app.dispatch_ui_event(UiEvent::EphemeralInput {
                id: "field".into(), purpose: "plugin-field".into(), text: mix.into(), is_composing: false,
            });
            let mut intents = Vec::new();
            app.handle_hit_action("view:button", "footer/primary", &mut intents);
            let [ClientIntent::PluginUiCall { op_id, .. }] = intents.as_slice() else { panic!("{intents:?}") };
            let reply = |kind, request: String, payload: Value| UiEvent::PluginReply {
                kind, plugin_id: "audio".into(), request, status: 200, payload: payload.to_string(),
            };
            let intents = app.dispatch_ui_event(reply(PluginRequest::UiCall, op_id.clone(), json!({"is_error":false})));
            let [ClientIntent::PluginViewState { request, .. }] = intents.as_slice() else { panic!("{intents:?}") };
            app.dispatch_ui_event(reply(PluginRequest::ViewState, request.clone(),
                json!({"plugin_id":"audio","live_state":{"mix":mix,"ready":runs}})));
            app.prepare_plugin_frame();
            assert_eq!(app.frame_intents.iter().any(|intent| matches!(intent, ClientIntent::RunPluginTool { .. })), runs, "{mix}");
            assert!(app.plugin_views.run_after_edit.is_none(), "{mix}");
        }
    }

    #[test]
    fn an_edit_without_a_session_stream_reads_the_view_state_back() {
        use crate::app::UiEvent;
        use crate::app::plugin_pages::PluginRequest;
        use vf_harness_proto::view::ViewAction;
        for (session, reads_back) in [(false, true), (true, false)] {
            let mut app = app();
            if session { pin(&mut app, "review", false); }
            let (mut field, _) = editor_actions(
                ViewAction::Invoke { tool: "set_mix".into(), args: Some("object(\"mix\", $local.value)".into()), then_open: None }, "$doc.mix");
            field.value = json!("new mix");
            let mut intents = Vec::new();
            app.activate_view_action(field, &mut intents);
            let [ClientIntent::PluginUiCall { op_id, .. }] = intents.as_slice() else { panic!("{intents:?}") };
            let intents = app.dispatch_ui_event(UiEvent::PluginReply {
                kind: PluginRequest::UiCall, plugin_id: "audio".into(), request: op_id.clone(), status: 200,
                payload: json!({"is_error":false}).to_string(),
            });
            assert_eq!(intents.iter().any(|intent| matches!(intent, ClientIntent::PluginViewState { .. })), reads_back,
                "session {session}: {intents:?}");
        }
    }

    #[test]
    fn queued_tools_keep_their_arguments_and_take_the_normal_queue_slot() {
        let mut app = app();
        pin(&mut app, "review", false);
        let addr = app.page_run_addr().unwrap();
        let existing = PluginRunRequest { op: "previous".into(), instance: "audio/sources/".into(), ..run() };
        let _ = app.send_page_run(addr, existing, false);
        let mut intents = Vec::new();
        app.start_page_run(run(), &mut intents);
        assert!(intents.is_empty());
        let queued = app.composer.front_queued("review", "main").unwrap();
        assert_eq!(queued.plugin_run.as_ref(), Some(&run()));
        app.settle_plugin_run_reply("review", "previous", Some(1), None, false, &mut intents);
        app.settle_page_run_closed("review", "main", 1);
        assert!(matches!(app.dispatch_next_queued("review", "main"),
            Some(ClientIntent::RunPluginTool { command: KernelCommand::RunPluginTool { op, args, .. }, .. })
                if op.0 == "analyze-1" && args["source"] == "studio"));
    }
}
