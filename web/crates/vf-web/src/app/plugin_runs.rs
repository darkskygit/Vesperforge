use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use vf_harness_proto::{
    events::{KernelCommand, RunPhase},
    expr::EvalContext,
    tree::{OpId, SessionAddr},
};

use super::VfWebApp;
use crate::state::{ClientIntent, ConnectionStatus, PermissionMode, ToastMessage, ToastTone};
use crate::{global_stage::GlobalRoute, view_renderer::{PRIMARY_ACTION, PageRunPhase}};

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

pub(super) struct ChatPageRun { request: PluginRunRequest, addr: SessionAddr, id: Option<i64>, stop: bool }

pub(super) struct TaskRun {
    pub(super) plugin: String,
    instance: String,
    action: String,
    op: String,
    id: Option<String>,
    stop: bool,
    resend: Option<ClientIntent>,
}

impl TaskRun {
    fn stop_key(&self) -> &str {
        if self.op.is_empty() { self.id.as_deref().unwrap_or_default() } else { &self.op }
    }
}

pub(super) fn flush_pending_task_stops(runs: &mut [TaskRun], cancelling: &mut BTreeSet<(String, String)>, intents: &mut Vec<ClientIntent>) {
    for run in runs {
        if let Some(task_id) = &run.id && std::mem::take(&mut run.stop)
            && cancelling.insert((run.plugin.clone(), task_id.clone()))
        {
            intents.push(ClientIntent::CancelGlobalPluginTask { plugin_id: run.plugin.clone(), task_id: task_id.clone(), slot_id: None });
        }
    }
}

impl VfWebApp {
    fn page_run_addr(&self) -> Option<SessionAddr> {
        let session = self.state.session.as_ref()?;
        // A page never runs in a team or in an empty conversation that starts as a team.
        if session.uid.is_empty() || self.team.is_some() || self.is_team_launchpad() { return None; }
        Some(SessionAddr { session: session.uid.clone(), branch: self.state.active_branch_id()?.to_owned() })
    }

    fn page_run_allowed(&self, plugin: &str) -> bool {
        !self.address_loading && self.state.connection == ConnectionStatus::Connected
            && self.state.plugin_enabled(plugin)
    }

    fn chat_run_allowed(&self) -> bool {
        self.state.session.as_ref().is_some_and(|session| !session.archived) && !self.state.is_read_only_member()
            && self.state.permissions.is_none_or(|p| p.mode != PermissionMode::Plan)
    }

    fn global_run_page(&self, instance: &str, doc: Option<&Value>) -> Option<(&str, bool, bool)> {
        let Some(GlobalRoute::Page { plugin, view, param }) = &self.global.route else { return None };
        if crate::view_renderer::instance(plugin, view, param.as_deref()) != instance { return None; }
        let view = self.state.plugin_registrations.get(plugin).and_then(|entry| entry.views.iter().find(|v| v.id == *view));
        let Some(view) = view else { return Some((plugin, false, false)); };
        let shows = view.data.values().any(|source| source == "tasks");
        let primary = view.spec.as_ref().is_some_and(|spec| {
            let live;
            let doc = if let Some(doc) = doc { doc } else {
                let mut document = crate::view_renderer::document(&self.state, plugin, view, param.as_deref());
                if let Some(viewport) = self.page_paint.borrow().as_ref().and_then(|paint| paint.viewport(plugin, &view.id, param.as_deref())) {
                    document["viewport"] = viewport.clone();
                }
                live = document;
                &live
            };
            let local = self.state.local_states.get(instance).unwrap_or(&Value::Null);
            crate::view_renderer::primary_run(spec, &EvalContext { doc, local, item: None }).is_some()
        });
        Some((plugin, shows, primary))
    }

    fn task_winner(&self, instance: &str, plugin: &str, include_unclaimed: bool) -> Option<Result<usize, &str>> {
        let eligible = |run: &TaskRun| run.instance == instance && !run.action.contains("/selection/");
        for task in self.state.global_tasks(plugin) {
            let id = task["task_id"].as_str()?;
            match self.task_runs.iter().position(|r| r.plugin == plugin
                && (r.id.as_deref() == Some(id) || task["op_id"].as_str() == Some(r.op.as_str()))) {
                Some(i) if eligible(&self.task_runs[i]) && self.task_runs[i].id.as_deref() == Some(id) => return Some(Ok(i)),
                None if include_unclaimed => return Some(Err(id)),
                _ => {}
            }
        }
        self.task_runs.iter().position(eligible).map(Ok)
    }

    fn task_phase(&self, plugin: &str, id: &str) -> PageRunPhase {
        let waits = self.state.global_tasks(plugin).find(|task| task["task_id"] == id).is_none_or(|task|
            task["items"].as_array().is_some_and(|items| items.iter().all(|item| item["status"] == "queued")));
        if waits { PageRunPhase::Queued } else { PageRunPhase::Running }
    }

    pub(crate) fn global_task_action(&self, instance: &str, doc: Option<&Value>) -> Option<(&str, PageRunPhase, &str)> {
        let (plugin, shows, primary) = self.global_run_page(instance, doc)?;
        let (action, id, target) = match self.task_winner(instance, plugin, shows && primary)? {
            Ok(i) => {
                let run = &self.task_runs[i];
                (run.action.as_str(), run.id.as_deref(), run.stop_key())
            }
            Err(id) => (PRIMARY_ACTION, Some(id), id),
        };
        Some((if primary { PRIMARY_ACTION } else { action }, id.map_or(PageRunPhase::Submitting, |id| self.task_phase(plugin, id)), target))
    }

    pub(crate) fn page_run_action(&self, instance: &str) -> Option<(&str, PageRunPhase)> {
        if self.global_run_page(instance, None).is_some() {
            return self.global_task_action(instance, None).map(|(action, phase, _)| (action, phase));
        }
        let addr = self.page_run_addr()?;
        if let Some(ChatPageRun { addr: active, request, .. }) = self.page_runs.get(instance)
            && *active == addr
        {
            return Some((&request.action, PageRunPhase::Running));
        }
        let queued = self.composer.queued_plugin_run(&addr.session, &addr.branch, instance)?;
        queued.plugin_run.as_ref().map(|run| (run.action.as_str(), PageRunPhase::Queued))
    }

    pub(super) fn start_page_run(&mut self, run: PluginRunRequest, intents: &mut Vec<ClientIntent>) {
        let global = self.global_run_page(&run.instance, None).is_some();
        let active = self.page_run_action(&run.instance).map(|(action, _)| action);
        if !self.page_run_allowed(&run.plugin) || if global {
            active == Some(run.action.as_str()) || self.task_runs.iter().any(|task|
                task.instance == run.instance && task.action == run.action && task.id.is_none())
        } else { active.is_some() } { return; }
        self.needs_rerender = true;
        if global {
            let submit = ClientIntent::SubmitGlobalPluginTask { plugin_id: run.plugin.clone(), op_id: run.op.clone(), tool: run.tool, args: run.args };
            intents.push(submit.clone());
            self.task_runs.push(TaskRun { plugin: run.plugin, instance: run.instance, action: run.action,
                op: run.op, id: None, stop: false, resend: Some(submit) });
            return;
        }
        let Some(addr) = self.page_run_addr().filter(|_| self.chat_run_allowed()) else { return };
        // A live run, a pending send or earlier queued work goes first.
        if self.state.branch_has_live_run(&addr.branch)
            || self.composer.has_pending_send_for(&addr.session, &addr.branch)
            || self.sending_page_run(&addr.session, &addr.branch)
        {
            self.composer.enqueue_plugin_run(&addr.session, &addr.branch, run);
        } else if self.composer.front_queued(&addr.session, &addr.branch).is_some() {
            self.composer.enqueue_plugin_run(&addr.session, &addr.branch, run);
            if let Some(next) = self.dispatch_next_queued(&addr.session, &addr.branch) { intents.push(next); }
        } else {
            intents.push(self.send_page_run(addr, run));
        }
    }

    fn send_page_run(&mut self, addr: SessionAddr, run: PluginRunRequest) -> ClientIntent {
        let command = KernelCommand::RunPluginTool {
            addr: addr.clone(), op: OpId(run.op.clone()), plugin: run.plugin.clone(),
            tool: run.tool.clone(), args: run.args.clone(), summary: run.summary.clone(),
        };
        self.page_runs.insert(run.instance.clone(), ChatPageRun { addr: addr.clone(), request: run, id: None, stop: false });
        ClientIntent::RunPluginTool { session_uid: addr.session, branch_id: addr.branch, command }
    }

    pub(super) fn sending_page_run(&self, session: &str, branch: &str) -> bool {
        self.page_runs.values().any(|run| matches!(run, ChatPageRun { addr, id: None, .. }
            if addr.session == session && addr.branch == branch))
    }

    pub(super) fn send_queued_page_run(&mut self, session: &str, branch: &str, run: PluginRunRequest) -> Option<ClientIntent> {
        let addr = self.page_run_addr().filter(|_| self.chat_run_allowed())?;
        (addr.session == session && addr.branch == branch && self.page_run_allowed(&run.plugin))
            .then(|| self.send_page_run(addr, run))
    }

    pub(super) fn stop_page_run(&mut self, payload: &str, intents: &mut Vec<ClientIntent>) {
        self.needs_rerender = true;
        if let Ok((instance, target)) = serde_json::from_str::<(String, String)>(payload) {
            let Some((plugin, shows, primary)) = self.global_run_page(&instance, None) else { return; };
            if !self.page_run_allowed(plugin) { return; }
            match self.task_winner(&instance, plugin, shows && primary) {
                Some(Ok(i)) if self.task_runs[i].stop_key() == target => self.task_runs[i].stop = true,
                Some(Err(id)) if id == target => self.task_runs.push(TaskRun { plugin: plugin.to_owned(), instance,
                    action: PRIMARY_ACTION.into(), op: String::new(), id: Some(id.to_owned()), stop: true, resend: None }),
                _ => return,
            }
            flush_pending_task_stops(&mut self.task_runs, &mut self.cancelling_tasks, intents);
            return;
        }
        let instance = payload;
        let Some(current) = self.page_run_addr() else { return; };
        if let Some(queued) = self.composer.queued_plugin_run(&current.session, &current.branch, instance) {
            let id = queued.id.clone();
            self.composer.take_queued_by_id(&current.session, &current.branch, &id);
            self.queue_tray.note_deleted(&id);
        } else if let Some(ChatPageRun { addr, id, stop, .. }) = self.page_runs.get_mut(instance)
            && *addr == current && !*stop
        {
            *stop = true;
            if let Some(run_id) = *id {
                intents.push(ClientIntent::StopRun { session_uid: addr.session.clone(), branch_id: addr.branch.clone(), run_id });
            }
        }
    }

    /// Cancels the image that `payload` names as a task ID and a slot ID.
    pub(super) fn cancel_task_slot(&mut self, payload: &str, intents: &mut Vec<ClientIntent>) {
        if let Some(GlobalRoute::Page { plugin, .. }) = &self.global.route
            && self.page_run_allowed(plugin)
            && let Ok((task_id, slot_id)) = serde_json::from_str(payload)
        {
            intents.push(ClientIntent::CancelGlobalPluginTask { plugin_id: plugin.clone(), task_id, slot_id });
        }
    }

    /// Settles the reply of a submit, named by its `op_id`, or of a cancel, named by its task ID.
    pub(super) fn settle_task_reply(&mut self, plugin: &str, request: &str, status: u16, payload: &Value, intents: &mut Vec<ClientIntent>) {
        let submit = self.task_runs.iter().position(|run| run.plugin == plugin && run.op == request);
        let Some(task) = payload["task_id"].as_str().filter(|_| status == 200) else {
            if let Some(i) = submit {
                let run = &mut self.task_runs[i];
                if run.id.is_some() { return; }
                if status == 0 && let Some(resend) = run.resend.take() { return intents.push(resend); }
                self.task_runs.remove(i);
            } else {
                self.cancelling_tasks.remove(&(plugin.to_owned(), request.to_owned()));
            }
            let message = ["/error/message", "/message"].iter().find_map(|path| payload.pointer(path).and_then(Value::as_str));
            return self.page_run_error(message.map(str::to_owned));
        };
        let seen = self.task_has_receipt(plugin, task);
        let ended = seen || !matches!(payload["status"].as_str(), Some("queued" | "running"));
        if let Some(i) = submit {
            let run = &mut self.task_runs[i];
            run.id.get_or_insert_with(|| task.to_owned());
            run.resend = None;
        }
        let listed = self.listed_tasks(plugin).contains(task);
        if ended && !listed {
            let count = self.task_runs.len();
            self.task_runs.retain(|run| run.plugin != plugin || run.id.as_deref() != Some(task));
            self.cancelling_tasks.remove(&(plugin.to_owned(), task.to_owned()));
            if self.task_runs.len() != count && !seen { self.mark_plugin_done(plugin); }
        }
        flush_pending_task_stops(&mut self.task_runs, &mut self.cancelling_tasks, intents);
        self.read_tasks_after(plugin, 0);
        // The patches of this task can come before the stream of this conversation opens.
        if ended || !listed { self.read_missing_receipt(plugin, task); }
    }

    fn task_has_receipt(&self, plugin: &str, task: &str) -> bool {
        self.state.plugin_view_data.get(plugin).is_some_and(|data| ["recent_media_receipts", "recent_receipts"].iter()
            .any(|list| data[list].as_array().is_some_and(|rows| rows.iter().any(|row| row["task_id"] == task))))
    }

    fn read_missing_receipt(&mut self, plugin: &str, task: &str) {
        if !self.task_has_receipt(plugin, task) { self.plugin_views.task_reads.insert(plugin.to_owned(), self.now_ms); }
    }

    fn mark_plugin_done(&mut self, plugin: &str) {
        if !matches!(&self.global.route, Some(GlobalRoute::Page { plugin: open, .. }) if open == plugin) {
            self.global.unread_plugin_done.insert(plugin.to_owned());
        }
    }

    pub(super) fn listed_tasks(&self, plugin: &str) -> BTreeSet<String> {
        self.state.global_tasks(plugin).filter_map(|task| task["task_id"].as_str().map(str::to_owned)).collect()
    }

    /// Ends the page runs whose tasks finished, and marks the plugin when its page is not open.
    /// `before` holds the tasks that the plugin listed before its state changed.
    pub(super) fn settle_ended_tasks(&mut self, plugin: &str, before: &BTreeSet<String>) {
        let listed = self.listed_tasks(plugin);
        for run in self.task_runs.iter_mut().filter(|run| run.plugin == plugin && run.id.is_none()) {
            if let Some(task) = self.state.global_tasks(plugin).find(|task| task["op_id"].as_str() == Some(run.op.as_str())) {
                run.id = task["task_id"].as_str().map(str::to_owned);
                run.resend = None;
            }
        }
        let ended: BTreeSet<_> = self.task_runs.iter().filter(|run| run.plugin == plugin).filter_map(|run| run.id.as_deref())
            .filter(|id| !listed.contains(*id) && (before.contains(*id) || self.task_has_receipt(plugin, id))).map(str::to_owned).collect();
        if !ended.is_empty() || !before.is_subset(&listed) { self.mark_plugin_done(plugin); }
        for task in before.difference(&listed) { self.read_missing_receipt(plugin, task); }
        self.cancelling_tasks.retain(|(owner, id)| owner != plugin || !ended.contains(id) && (listed.contains(id) || !before.contains(id)));
        self.task_runs.retain(|run| run.plugin != plugin || run.id.as_ref().is_none_or(|id| !ended.contains(id)));
    }

    pub(super) fn has_global_task(&self, plugin: &str) -> bool {
        self.state.global_tasks(plugin).next().is_some() || self.task_runs.iter().any(|run| run.plugin == plugin && run.id.is_some())
    }

    pub(super) fn global_task_running(&self) -> bool {
        self.state.global_plugins().any(|plugin| self.state.plugin_enabled(&plugin.plugin_id)
            && self.state.global_tasks(&plugin.plugin_id).next().is_some())
    }

    pub(super) fn settle_plugin_run_reply(&mut self, session: &str, op: &str, id: Option<i64>,
        message: Option<String>, intents: &mut Vec<ClientIntent>) {
        let Some(instance) = self.page_runs.iter().find_map(|(instance, run)|
            matches!(run, ChatPageRun { addr, request, .. } if addr.session == session && request.op == op)
                .then(|| instance.clone()))
        else { return; };
        if let Some(run_id) = id.filter(|id| !self.state.terminal_runs.contains(id)) {
            if let Some(ChatPageRun { addr, id: active_id, stop, .. }) = self.page_runs.get_mut(&instance) {
                *active_id = Some(run_id);
                if *stop {
                    intents.push(ClientIntent::StopRun { session_uid: addr.session.clone(), branch_id: addr.branch.clone(), run_id });
                }
            }
        } else if let Some(ChatPageRun { addr, stop, .. }) = self.page_runs.remove(&instance) {
            if id.is_none() {
                if !stop { self.page_run_error(message); }
            } else if let Some(next) = self.dispatch_next_queued(&addr.session, &addr.branch) {
                intents.push(next);
            }
        }
        self.needs_rerender = true;
    }

    pub(super) fn settle_page_run_closed(&mut self, session: &str, branch: &str, run_id: i64) {
        self.page_runs.retain(|_, run| !matches!(run, ChatPageRun { addr, id: Some(id), .. }
            if addr.session == session && addr.branch == branch && *id == run_id));
    }

    pub(super) fn reconcile_page_runs(&mut self) {
        let Some(session) = self.state.session.as_ref() else { return; };
        self.page_runs.retain(|_, run| match run {
            ChatPageRun { addr, id: Some(id), .. } if addr.session == session.uid => {
                self.state.active_runs.get(&addr.branch).is_some_and(|run| run.run_id == *id
                    && matches!(run.phase, RunPhase::Running | RunPhase::Parked))
            }
            ChatPageRun { .. } => false,
        });
    }

    pub(super) fn page_run_error(&mut self, message: Option<String>) {
        self.state.toast = Some(ToastMessage {
            text: message.filter(|text| !text.trim().is_empty()).unwrap_or_else(|| "Plugin action failed".into()),
            tone: ToastTone::Danger,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::PluginRegistration;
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
    fn loading_a_conversation_keeps_global_view_data_and_the_sidebar_position() {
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
            app.begin_address_load();
            app.load_snapshot(serde_json::from_value(json!({"session":{
                "uid":"fresh","title":"","workspace_root":".","active_branch":"main","created_ms":0,"archived":false
            }})).unwrap());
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
        let (field, run) = editor_actions(ViewAction::SetLocal { key: "mix".into(), value: None, scroll_to: None }, "$local.mix");
        app.page_frame.actions = vec![field, run];
        app.handle_hit_action("view:edit", "field", &mut Vec::new());
        app.dispatch_ui_event(UiEvent::EphemeralInput {
            id: "field".into(), purpose: "plugin-field".into(), text: "new mix".into(), is_composing: false,
        });
        app.now_ms += 100;
        let mut intents = Vec::new();
        app.handle_hit_action("view:button", "footer/primary", &mut intents);
        assert_eq!(app.state.local_states["audio/review/"]["mix"], "new mix");
        assert!(matches!(intents.as_slice(), [ClientIntent::SubmitGlobalPluginTask { args, .. }] if args["source"] == "new mix"));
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
            ClientIntent::SubmitGlobalPluginTask { args, .. } if args["source"] == "new mix")));
    }

    #[test]
    fn stop_waits_for_the_matching_run_ack_and_closes_with_the_run() {
        let mut app = app();
        pin(&mut app, "review", false);
        app.global.route = None;
        let mut intents = Vec::new();
        app.start_page_run(run(), &mut intents);
        assert!(matches!(intents.as_slice(), [ClientIntent::RunPluginTool { .. }]));
        intents.clear();
        app.stop_page_run("audio/review/", &mut intents);
        app.settle_plugin_run_reply("other", "analyze-1", Some(1), None, &mut intents);
        assert!(intents.is_empty());
        app.settle_plugin_run_reply("review", "analyze-1", Some(2), None, &mut intents);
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
            app.global.route = None;
            let mut intents = Vec::new();
            app.start_page_run(run(), &mut intents);
            app.settle_plugin_run_reply("review", "analyze-1", Some(2), None, &mut intents);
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
            assert_eq!(app.frame_intents.iter().any(|intent| matches!(intent, ClientIntent::SubmitGlobalPluginTask { .. })), runs, "{mix}");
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
        app.global.route = None;
        let addr = app.page_run_addr().unwrap();
        let existing = PluginRunRequest { op: "previous".into(), instance: "audio/sources/".into(), ..run() };
        let _ = app.send_page_run(addr, existing);
        let mut intents = Vec::new();
        app.start_page_run(run(), &mut intents);
        assert!(intents.is_empty());
        let queued = app.composer.front_queued("review", "main").unwrap();
        assert_eq!(queued.plugin_run.as_ref(), Some(&run()));
        app.settle_plugin_run_reply("review", "previous", Some(1), None, &mut intents);
        app.settle_page_run_closed("review", "main", 1);
        assert!(matches!(app.dispatch_next_queued("review", "main"),
            Some(ClientIntent::RunPluginTool { command: KernelCommand::RunPluginTool { op, args, .. }, .. })
                if op.0 == "analyze-1" && args["source"] == "studio"));
    }

    fn reply(app: &mut VfWebApp, request: &str, status: u16, payload: Value) -> Vec<ClientIntent> {
        app.dispatch_ui_event(crate::app::UiEvent::PluginReply { kind: crate::app::plugin_pages::PluginRequest::Task,
            plugin_id: "audio".into(), request: request.into(), status, payload: payload.to_string() })
    }

    /// Settles a view state and returns what the next frame asks for.
    fn view_reply(app: &mut VfWebApp, request: String, status: u16, mut payload: Value) -> Vec<String> {
        payload["plugin_id"] = json!("audio");
        app.dispatch_ui_event(crate::app::UiEvent::PluginReply { kind: crate::app::plugin_pages::PluginRequest::ViewState,
            plugin_id: "audio".into(), request, status, payload: payload.to_string() });
        asks(app)
    }

    fn asks(app: &mut VfWebApp) -> Vec<String> {
        app.prepare_plugin_frame();
        std::mem::take(&mut app.frame_intents).into_iter().filter_map(|intent| match intent {
            ClientIntent::PluginViewState { session_uid, request, .. } if session_uid.is_empty() => Some(request),
            _ => None,
        }).collect()
    }

    fn patch(app: &mut VfWebApp, active: Value, receipts: Value) {
        app.queue_plugin_patch(serde_json::from_value(json!({"plugin_id":"audio","active_tasks":active,"task_receipts":receipts})).unwrap());
        app.prepare_plugin_frame();
    }

    fn task(id: &str, completed: Option<u32>) -> Value {
        json!({"task_id":id,"started_ms":1,"stage":if completed.is_some() { "denoising" } else { "queued" },
            "completed":completed,"total":completed.map(|_| 28),
            "items":[{"task_id":id,"slot_id":"slot-00","status":if completed.is_some() { "running" } else { "queued" },"pending":true}]})
    }

    fn receipt(id: &str) -> Value {
        json!({"task_id":id,"tool_name":"analyze","status":"cancelled","created_ms":5,"summary":{"task":{"cancelled":true}},"attachments":[]})
    }

    fn tasks_primary(app: &mut VfWebApp) {
        app.state.plugin_registrations.get_mut("audio").unwrap().views.push(serde_json::from_value(json!({
            "id":"review","title":"Review","data":{"jobs":"tasks"},"spec":{"sections":[{"kind":"section"}],
            "footer":{"summary":"","primary":{"kind":"button","label":"Analyze","action":
                {"kind":"run","tool":"analyze","summary":"Analyze","args":{}}}}}})).unwrap());
    }

    fn page(app: &mut VfWebApp, view: &str, param: Option<&str>) -> String {
        app.global.route = Some(GlobalRoute::Page { plugin: "audio".into(), view: view.into(), param: param.map(str::to_owned) });
        crate::view_renderer::instance("audio", view, param)
    }

    fn submit(app: &mut VfWebApp, instance: &str, action: &str, op: &str) -> Vec<ClientIntent> {
        let mut intents = Vec::new();
        app.start_page_run(PluginRunRequest { instance: instance.into(), action: action.into(), op: op.into(), ..run() }, &mut intents);
        intents
    }

    fn stop(app: &mut VfWebApp, instance: &str) -> Vec<ClientIntent> {
        let mut intents = Vec::new();
        let (_, _, target) = app.global_task_action(instance, None).expect("global Stop target");
        app.stop_page_run(&json!([instance, target]).to_string(), &mut intents);
        intents
    }

    fn bound_task(id: &str, op: &str, completed: Option<u32>) -> Value {
        let mut task = task(id, completed);
        task["op_id"] = json!(op);
        task
    }

    fn cancel(id: &str) -> ClientIntent {
        ClientIntent::CancelGlobalPluginTask { plugin_id: "audio".into(), task_id: id.into(), slot_id: None }
    }

    #[test]
    fn an_image_page_stops_its_tasks_in_kernel_order_when_reopened() {
        let mut app = app();
        let image = page(&mut app, "image", Some("#42"));
        assert_eq!(submit(&mut app, &image, "side0/a1", "vary").len(), 1);
        assert_eq!(submit(&mut app, &image, "side0/a2", "upscale").len(), 1);
        reply(&mut app, "upscale", 200, json!({"task_id":"t2","status":"queued"}));
        reply(&mut app, "vary", 200, json!({"task_id":"t1","status":"running"}));
        patch(&mut app, json!([task("t1", Some(1)), task("t2", None)]), json!([]));
        let other = page(&mut app, "image", Some("#43"));
        assert_eq!(app.page_run_action(&other), None);
        page(&mut app, "image", Some("#42"));
        assert_eq!(app.page_run_action(&image), Some(("side0/a1", PageRunPhase::Running)));
        patch(&mut app, json!([task("t2", Some(1))]), json!([receipt("t1")]));
        assert_eq!(app.page_run_action(&image), Some(("side0/a2", PageRunPhase::Running)));
        assert_eq!(stop(&mut app, &image), [cancel("t2")]);
    }

    #[test]
    fn a_task_patch_binds_a_stopped_submit_before_its_reply() {
        let mut app = app();
        let instance = "audio/review/";
        tasks_primary(&mut app);
        submit(&mut app, instance, PRIMARY_ACTION, "op-new");
        assert!(stop(&mut app, instance).is_empty());
        patch(&mut app, json!([bound_task("t1", "op-new", Some(1))]), json!([]));
        assert_eq!(app.task_runs[0].id.as_deref(), Some("t1"));
        assert!(app.task_runs[0].resend.is_none());
        app.finish_plugin_frame();
        assert_eq!(app.frame_intents.iter().filter(|intent| **intent == cancel("t1")).count(), 1);
        assert!(reply(&mut app, "op-new", 200, json!({"task_id":"t1","status":"running"})).is_empty());
        assert!(stop(&mut app, instance).is_empty());
        assert_eq!(app.task_runs.len(), 1);
    }

    #[test]
    fn an_older_unclaimed_task_precedes_a_pending_submit() {
        let mut app = app();
        let instance = "audio/review/";
        tasks_primary(&mut app);
        assert_eq!(submit(&mut app, instance, "footer/secondary/0", "op-new").len(), 1);
        patch(&mut app, json!([bound_task("t_old", "op-old", Some(1))]), json!([]));
        assert_eq!(stop(&mut app, instance), [cancel("t_old")]);
        assert!(app.task_runs[0].id.is_none());
        assert_eq!(app.task_runs[1].id.as_deref(), Some("t_old"));
    }

    #[test]
    fn the_primary_button_stops_each_queued_task_in_order() {
        let mut app = app();
        let instance = "audio/review/";
        let queue = "footer/secondary/0";
        tasks_primary(&mut app);
        assert_eq!(submit(&mut app, instance, queue, "queue-2").len(), 1);
        assert!(submit(&mut app, instance, queue, "duplicate").is_empty());
        reply(&mut app, "queue-2", 200, json!({"task_id":"t2","status":"queued"}));
        assert_eq!(submit(&mut app, instance, queue, "queue-3").len(), 1);
        reply(&mut app, "queue-3", 200, json!({"task_id":"t3","status":"queued"}));
        patch(&mut app, json!([task("t2", Some(1)), task("t3", None)]), json!([]));
        assert_eq!(app.page_run_action(instance), Some((PRIMARY_ACTION, PageRunPhase::Running)));
        assert_eq!(stop(&mut app, instance), [cancel("t2")]);
        patch(&mut app, json!([task("t3", Some(1))]), json!([receipt("t2")]));
        assert_eq!(app.page_run_action(instance), Some((PRIMARY_ACTION, PageRunPhase::Running)));
        assert_eq!(stop(&mut app, instance), [cancel("t3")]);
    }

    #[test]
    fn selection_submits_retry_without_taking_over_the_next_selection() {
        let mut app = app();
        let gallery = page(&mut app, "gallery", None);
        let action = "s1/2/selection/1";
        let sent = submit(&mut app, &gallery, action, "op-1");
        assert_eq!(reply(&mut app, "op-1", 0, Value::Null), sent);
        assert!(reply(&mut app, "op-1", 0, Value::Null).is_empty());
        submit(&mut app, &gallery, action, "op-2");
        patch(&mut app, json!([bound_task("t2", "op-2", Some(1))]), json!([]));
        assert_eq!(app.page_run_action(&gallery), None);
        assert_eq!(submit(&mut app, &gallery, action, "op-3").len(), 1);
        app.set_global_route(None);
        patch(&mut app, json!([]), json!([receipt("t2")]));
        assert!(app.global.unread_plugin_done.contains("audio"));
    }

    #[test]
    fn a_touch_on_the_previous_stop_does_not_cancel_the_next_task() {
        use crate::app::UiEvent::{TouchEnd, TouchStart};

        let mut app = app();
        let instance = "audio/review/";
        tasks_primary(&mut app);
        submit(&mut app, instance, "footer/secondary/0", "op-a");
        reply(&mut app, "op-a", 200, json!({"task_id":"a","status":"queued"}));
        submit(&mut app, instance, "footer/secondary/0", "op-b");
        patch(&mut app, json!([bound_task("a", "op-a", Some(1)), bound_task("b", "op-b", None)]), json!([]));
        let find_stop = |app: &mut VfWebApp| {
            app.render_frame(1280.0, 800.0, 1.0).scene.hit_regions.into_iter()
                .find(|hit| hit.action == "view:stop").unwrap()
        };
        let first = find_stop(&mut app);
        assert_eq!(first.payload, r#"["audio/review/","op-a"]"#);
        let (x, y) = (first.rect.x + first.rect.w * 0.5, first.rect.y + first.rect.h * 0.5);
        app.dispatch_ui_event(TouchStart { x, y, clicks: 1 });

        patch(&mut app, json!([bound_task("b", "op-b", Some(1))]), json!([receipt("a")]));
        let next = find_stop(&mut app);
        assert_eq!(next.payload, r#"["audio/review/","op-b"]"#);
        assert_ne!(first.id, next.id);
        assert!(next.rect.contains(x, y));
        assert!(app.dispatch_ui_event(TouchEnd { x, y, cancelled: false }).is_empty());
        let mut intents = Vec::new();
        app.handle_hit_action("view:stop", &first.payload, &mut intents);
        assert!(intents.is_empty(), "the old key cannot cancel the new task");
        app.dispatch_ui_event(TouchStart { x, y, clicks: 1 });
        assert_eq!(app.dispatch_ui_event(TouchEnd { x, y, cancelled: false }), [cancel("b")]);
    }

    #[test]
    fn a_receipt_clears_cancellation_even_if_the_task_was_never_listed() {
        let mut app = app();
        submit(&mut app, "audio/review/", PRIMARY_ACTION, "op-1");
        reply(&mut app, "op-1", 200, json!({"task_id":"t1","status":"running"}));
        assert_eq!(stop(&mut app, "audio/review/"), [cancel("t1")]);
        assert!(app.listed_tasks("audio").is_empty());
        patch(&mut app, json!([]), json!([receipt("t1")]));
        assert!(app.task_runs.is_empty() && app.cancelling_tasks.is_empty());
    }

    #[test]
    fn a_hidden_primary_run_leaves_stop_on_the_visible_submit_button() {
        let mut app = app();
        let instance = "audio/review/";
        let run = |label| json!({"kind":"button","label":label,"action":{"kind":"run","tool":"analyze","summary":"Analyze","args":{}}});
        let mut primary = run("Hidden");
        primary["when"] = json!("false");
        let view = serde_json::from_value(json!({"id":"review","title":"Review","spec":{"sections":[{"kind":"section"}],
            "footer":{"summary":"","primary":primary,"secondary":[run("Visible")]}}})).unwrap();
        app.state.plugin_registrations.get_mut("audio").unwrap().views.push(view);

        let action = "footer/secondary/0";
        assert_eq!(submit(&mut app, instance, action, "op-1").len(), 1);
        assert_eq!(app.page_run_action(instance), Some((action, PageRunPhase::Submitting)));
        let scene = app.render_frame(1280.0, 800.0, 1.0).scene;
        let hits: Vec<_> = scene.hit_regions.iter().filter(|hit| hit.action == "view:stop").collect();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].payload, r#"["audio/review/","op-1"]"#);
    }

    #[test]
    fn stop_keys_preserve_newlines_and_reject_a_previous_page_parameter() {
        let mut app = app();
        tasks_primary(&mut app);
        app.state.plugin_registrations.get_mut("audio").unwrap().views[0].param = Some("name".into());
        let instance = page(&mut app, "review", Some("A\nB"));
        submit(&mut app, &instance, PRIMARY_ACTION, "op-a");
        reply(&mut app, "op-a", 200, json!({"task_id":"a","status":"running"}));
        let scene = app.render_frame(1280.0, 800.0, 1.0).scene;
        let hit = scene.hit_regions.iter().find(|hit| hit.action == "view:stop").unwrap();
        assert_eq!(serde_json::from_str::<(String, String)>(&hit.payload).unwrap(), (instance, "op-a".into()));

        let other = page(&mut app, "review", Some("A"));
        submit(&mut app, &other, PRIMARY_ACTION, "op-b");
        reply(&mut app, "op-b", 200, json!({"task_id":"b","status":"running"}));
        let mut intents = Vec::new();
        app.handle_hit_action("view:stop", &hit.payload, &mut intents);
        assert!(intents.is_empty());
        page(&mut app, "review", Some("A\nB"));
        app.handle_hit_action("view:stop", &hit.payload, &mut intents);
        assert_eq!(intents, [cancel("a")]);
    }

    #[test]
    fn an_empty_list_template_cannot_take_over_the_page_stop() {
        let mut app = app();
        let instance = "audio/review/";
        let run = |label, primary| json!({"kind":"button","label":label,"primary":primary,
            "action":{"kind":"run","tool":"analyze","summary":"Analyze","args":{}}});
        let view = serde_json::from_value(json!({"id":"review","title":"Review","spec":{"sections":[{
            "kind":"section","actions":[run("Run",false)],
            "children":[{"kind":"list","source":"$doc.empty","template":{"kind":"item","title":"{$item.label}",
                "actions":[run("Run item",true)]}}]}]}})).unwrap();
        app.state.plugin_registrations.get_mut("audio").unwrap().views.push(view);
        let action = "s0/a0";
        assert_eq!(submit(&mut app, instance, action, "op-row").len(), 1);
        assert_eq!(app.page_run_action(instance), Some((action, PageRunPhase::Submitting)));
        let scene = app.render_frame(1280.0, 800.0, 1.0).scene;
        let hits: Vec<_> = scene.hit_regions.iter().filter(|hit| hit.action == "view:stop").collect();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].payload, r#"["audio/review/","op-row"]"#);
    }

    #[test]
    fn a_task_is_submitted_once_and_a_stop_waits_for_its_id() {
        let mut app = app();
        let mut submit = Vec::new();
        app.start_page_run(run(), &mut submit);
        app.start_page_run(run(), &mut submit);
        assert!(matches!(submit.as_slice(), [ClientIntent::SubmitGlobalPluginTask { op_id, .. }] if op_id == "analyze-1"));
        assert_eq!(reply(&mut app, "analyze-1", 0, Value::Null), submit, "a lost reply repeats the same request");
        let mut intents = Vec::new();
        intents.extend(stop(&mut app, "audio/review/"));
        assert!(intents.is_empty());
        let cancel = [ClientIntent::CancelGlobalPluginTask { plugin_id: "audio".into(), task_id: "t1".into(), slot_id: None }];
        assert_eq!(reply(&mut app, "analyze-1", 200, json!({"task_id":"t1","status":"queued"})), cancel);
        intents.extend(stop(&mut app, "audio/review/"));
        assert!(intents.is_empty(), "one stop sends one cancel");
        for (status, payload, toast) in [(503, json!({"message":"Busy"}), "Busy"), (0, Value::Null, "Plugin action failed")] {
            assert!(reply(&mut app, "t1", status, payload.clone()).is_empty(), "a failed cancel never repeats the submit");
            assert_eq!(app.state.toast.take().unwrap().text, toast);
            intents.extend(stop(&mut app, "audio/review/"));
            assert_eq!(std::mem::take(&mut intents), cancel, "a failed cancel can be sent again");
            app.handle_hit_action("view:cancel_slot", r#"["t1","slot-00"]"#, &mut intents);
            let slot = intents.pop().unwrap().project(&mut app.state).unwrap();
            let request = slot["request"].as_str().unwrap();
            assert!(reply(&mut app, request, status, payload).is_empty(), "a failed image cancel never repeats the submit");
            intents.extend(stop(&mut app, "audio/review/"));
            assert!(intents.is_empty(), "a failed image cancel leaves the whole task cancellation pending");
        }
        patch(&mut app, json!([task("t1", Some(3))]), json!([]));
        assert_eq!(app.page_run_action("audio/review/"), Some(("footer/primary", PageRunPhase::Running)));
        patch(&mut app, json!([]), json!([receipt("t1")]));
        assert_eq!(app.page_run_action("audio/review/"), None);
        assert!(app.global.unread_plugin_done.is_empty(), "the page shows the result");

        for (status, payload) in [(0, Value::Null), (429, json!({"message":"The queue is full"}))] {
            app.start_page_run(run(), &mut Vec::new());
            if status == 0 { reply(&mut app, "analyze-1", 0, Value::Null); }
            assert!(reply(&mut app, "analyze-1", status, payload).is_empty());
            assert_eq!(app.page_run_action("audio/review/"), None, "a refused submit frees the button");
        }
        app.start_page_run(run(), &mut Vec::new());
        reply(&mut app, "analyze-1", 200, json!({"task_id":"t1","status":"queued"}));
        assert_eq!(app.page_run_action("audio/review/"), None, "the receipt came before the reply");
    }

    #[test]
    fn a_secondary_run_joins_the_task_queue_while_the_primary_run_keeps_its_page_state() {
        let mut app = app();
        let secondary = |op: &str| PluginRunRequest { op: op.into(), action: "s0/0".into(), ..run() };
        app.start_page_run(run(), &mut Vec::new());
        reply(&mut app, "analyze-1", 200, json!({"task_id":"t1","status":"running"}));
        let mut submit = Vec::new();
        app.start_page_run(secondary("export-1"), &mut submit);
        app.start_page_run(secondary("export-2"), &mut submit);
        app.start_page_run(PluginRunRequest { op: "analyze-2".into(), ..run() }, &mut submit);
        assert!(matches!(submit.as_slice(), [ClientIntent::SubmitGlobalPluginTask { op_id, .. }] if op_id == "export-1"),
            "a second click before the reply and the primary button submit nothing");
        assert_eq!(reply(&mut app, "export-1", 0, Value::Null), submit, "a lost reply repeats the same request");
        assert!(reply(&mut app, "export-1", 200, json!({"task_id":"t2","status":"queued"})).is_empty());
        assert!(matches!(app.page_run_action("audio/review/"), Some(("footer/primary", _))));
        assert!(app.state.session.is_none(), "a queued task opens no conversation");
        let mut intents = Vec::new();
        app.start_page_run(secondary("export-3"), &mut intents);
        assert_eq!(intents.len(), 1, "the next click queues another task after the reply");
        assert!(reply(&mut app, "export-3", 429, json!({"message":"The queue is full"})).is_empty());
        assert_eq!(app.state.toast.take().unwrap().text, "The queue is full");
        intents.clear();
        intents.extend(stop(&mut app, "audio/review/"));
        assert!(matches!(intents.as_slice(), [ClientIntent::CancelGlobalPluginTask { task_id, .. }] if task_id == "t1"));

        // A page in a conversation still runs one tool at a time.
        pin(&mut app, "review", false);
        app.global.route = None;
        app.page_runs.clear();
        let mut intents = Vec::new();
        app.start_page_run(run(), &mut intents);
        app.start_page_run(secondary("export-4"), &mut intents);
        assert!(matches!(intents.as_slice(), [ClientIntent::RunPluginTool { .. }]));
    }

    #[test]
    fn a_late_task_reply_counts_after_a_switch_until_the_plugin_is_gone() {
        let mut app = app();
        pin(&mut app, "review", false);
        app.start_page_run(run(), &mut Vec::new());
        assert!(stop(&mut app, "audio/review/").is_empty());
        app.begin_address_load();
        app.load_snapshot(serde_json::from_value(json!({"session":{
            "uid":"fresh","title":"","workspace_root":".","active_branch":"main","created_ms":0,"archived":false
        }})).unwrap());
        app.prepare_plugin_frame();
        let cancel = reply(&mut app, "analyze-1", 200, json!({"task_id":"t1","status":"queued"}));
        assert!(matches!(cancel.as_slice(), [ClientIntent::CancelGlobalPluginTask { task_id, .. }] if task_id == "t1"));
        assert!(matches!(&app.task_runs[0], TaskRun { id: Some(id), .. } if id == "t1"));
        app.global.route = None;
        assert!(reply(&mut app, "t1", 200, json!({"task_id":"t1","status":"cancelled"})).is_empty());
        assert!(app.task_runs.is_empty() && app.global.unread_plugin_done.contains("audio"), "an ended task marks the rail");
        for signed_out in [false, true] {
            let mut app = self::app();
            app.start_page_run(run(), &mut Vec::new());
            reply(&mut app, "analyze-1", 200, json!({"task_id":"t1","status":"queued"}));
            if signed_out { app.clear_global_settings(); } else { app.state.plugin_registrations.get_mut("audio").unwrap().disabled = true; }
            app.prepare_plugin_frame();
            assert!(app.task_runs.is_empty() && app.plugin_views.task_reads.is_empty(), "signed out {signed_out}");
        }
    }

    #[test]
    fn a_page_that_shows_tasks_stops_one_it_did_not_start() {
        let mut app = app();
        patch(&mut app, json!([task("t1", Some(3)), task("t2", None)]), json!([]));
        assert_eq!(app.page_run_action("audio/review/"), None);
        tasks_primary(&mut app);
        assert_eq!(app.page_run_action("audio/review/"), Some(("footer/primary", PageRunPhase::Running)));
        let mut intents = Vec::new();
        intents.extend(stop(&mut app, "audio/review/"));
        app.handle_hit_action("view:cancel_slot", r#"["t2","slot-01"]"#, &mut intents);
        assert_eq!(intents, [("t1", None), ("t2", Some("slot-01"))].map(|(task_id, slot)| ClientIntent::CancelGlobalPluginTask {
            plugin_id: "audio".into(), task_id: task_id.into(), slot_id: slot.map(str::to_owned) }));
        patch(&mut app, json!([task("t2", None)]), json!([receipt("t1")]));
        assert_eq!(app.page_run_action("audio/review/"), Some(("footer/primary", PageRunPhase::Queued)));
    }

    #[test]
    fn the_rail_shows_a_task_until_it_ends_and_marks_it_until_the_page_opens() {
        let mut app = app();
        app.state.plugin_registrations.get_mut("audio").unwrap().views.push(serde_json::from_value(
            json!({"id":"review","title":"Review","spec":{"sections":[]}})).unwrap());
        app.set_global_route(None);
        let frame = |app: &mut VfWebApp| {
            let scene = app.render_frame(1280.0, 800.0, 1.0).scene;
            let hit = scene.hit_regions.iter().find(|hit| hit.action == "global:plugin").unwrap();
            let tip = scene.tooltips[&hit.id].label.clone();
            let row = hit.rect;
            let texts = scene.commands.iter().filter_map(|cmd| match cmd {
                vf_gpui::scene::DrawCommand::Text { text, y, .. } if (row.y..row.y + row.h).contains(y) && text != "audio" => Some(text.to_string()),
                _ => None,
            }).collect::<String>();
            (tip, texts, app.compute_next_timer_ms())
        };
        assert_eq!(frame(&mut app), ("Healthy".into(), String::new(), None));
        patch(&mut app, json!([task("t1", None), task("t2", None)]), json!([]));
        assert_eq!(frame(&mut app), ("Running".into(), "1 queued".into(), Some(16)));
        patch(&mut app, json!([task("t1", Some(12)), task("t2", None)]), json!([]));
        assert_eq!(frame(&mut app), ("Running".into(), "12/28".into(), Some(16)));
        app.set_reduced_motion(true);
        assert_eq!(app.compute_next_timer_ms(), None, "a still dot needs no frames");
        app.set_reduced_motion(false);
        patch(&mut app, json!([]), json!([receipt("t1"), receipt("t2")]));
        assert_eq!(frame(&mut app), ("Finished".into(), String::new(), None));
        app.open_global_plugin("audio", None, None, &mut Vec::new());
        assert!(app.global.unread_plugin_done.is_empty());
        app.set_global_route(None);
        assert_eq!(frame(&mut app), ("Healthy".into(), String::new(), None));
        // A change to an old receipt is not a finished task.
        patch(&mut app, json!([]), json!([receipt("t1")]));
        assert_eq!(frame(&mut app), ("Healthy".into(), String::new(), None));
    }

    #[test]
    fn patches_of_one_task_before_a_frame_keep_its_last_receipt() {
        let mut app = app();
        let mut last = receipt("t1");
        last["status"] = json!("done");
        for row in [receipt("t1"), last] {
            app.queue_plugin_patch(serde_json::from_value(json!({"plugin_id":"audio","task_receipts":[row]})).unwrap());
        }
        app.prepare_plugin_frame();
        let rows = app.state.plugin_view_data["audio"]["recent_media_receipts"].as_array().unwrap();
        assert_eq!(rows.iter().map(|row| row["status"].as_str().unwrap()).collect::<Vec<_>>(), ["done"]);
    }

    #[test]
    fn a_global_page_reads_older_receipts_after_its_last_task() {
        let mut app = app();
        let request = asks(&mut app).remove(0);
        let rows: Vec<_> = (0..64).map(|row| json!({"task_id":format!("t{row}"),"created_ms":99 - row,"attachments":[]})).collect();
        view_reply(&mut app, request, 200, json!({"recent_receipts":rows}));
        let mut old = receipt("old");
        old["created_ms"] = json!(1);
        for cancelled in [true, false] {
            old["summary"]["task"]["cancelled"] = json!(cancelled);
            patch(&mut app, json!([]), json!([old]));
        }
        assert_eq!(app.state.plugin_view_data["audio"]["recent_receipts"].as_array().unwrap().last().unwrap()["task_id"], "old");
        app.page_frame.receipts = true;
        app.finish_plugin_frame();
        assert!(matches!(app.frame_intents.as_slice(), [ClientIntent::PluginReceipts { session_uid, before_ms, before_node_id: None,
            before_task_id: Some(task), .. }] if session_uid.is_empty() && before_ms == "36" && task == "t63"), "{:?}", app.frame_intents);
    }

    #[test]
    fn a_terminal_patch_stops_an_in_flight_view_read_and_a_late_submit_stays_read() {
        for status in [0, 401, 503] {
            let mut app = app();
            app.set_reduced_motion(true);
            app.start_page_run(run(), &mut Vec::new());
            patch(&mut app, json!([task("t1", Some(12))]), json!([]));
            let first = asks(&mut app).remove(0);
            let read = view_reply(&mut app, first, 200, json!({"active_tasks":[task("t1", Some(12))]}));
            assert!(read.is_empty());
            app.now_ms += 1_000;
            let pending = asks(&mut app).remove(0);
            patch(&mut app, json!([]), json!([receipt("t1")]));
            assert!(view_reply(&mut app, pending, status, json!({})).is_empty());
            assert_eq!(app.next_task_read(), None, "status {status}");
            assert!(app.needs_rerender, "the terminal update still needs one frame");
            app.render_frame(1080.0, 740.0, 2.0);
            assert_eq!(app.compute_next_timer_ms(), None, "status {status}");
            app.set_global_route(None);
            assert!(reply(&mut app, "analyze-1", 200, json!({"task_id":"t1","status":"running"})).is_empty());
            assert!(app.global.unread_plugin_done.is_empty());
            app.render_frame(1080.0, 740.0, 2.0);
            assert_eq!(app.compute_next_timer_ms(), None);
        }
    }

    #[test]
    fn a_task_that_ends_without_a_patch_is_read_again() {
        // After a reconnect the rail asks for the tasks it still shows.
        let mut app = app();
        pin(&mut app, "review", false);
        app.global.route = None;
        patch(&mut app, json!([task("t1", Some(3))]), json!([]));
        app.frame_intents.clear();
        app.state.connection = ConnectionStatus::Reconnecting { retry_in_s: 1 };
        app.prepare_plugin_frame();
        app.state.connection = ConnectionStatus::Connected;
        let mut asked = asks(&mut app);
        // The task left the list before its receipt came, so one more read brings the receipt.
        let mut asked = view_reply(&mut app, asked.remove(0), 200, json!({"active_tasks":[]}));
        assert!(app.global.unread_plugin_done.contains("audio"));
        assert!(view_reply(&mut app, asked.remove(0), 503, json!({})).is_empty());
        app.now_ms += 1_000;
        let mut asked = asks(&mut app);
        assert!(view_reply(&mut app, asked.remove(0), 200, json!({"active_tasks":[],"recent_receipts":[receipt("t1")]})).is_empty());
        assert_eq!(app.next_task_read(), None);
        // A repeated submit can answer with a task that already ended.
        app.task_runs.push(TaskRun { plugin: "audio".into(), instance: "audio/review/".into(), action: String::new(),
            op: "again".into(), id: None, stop: false, resend: None });
        reply(&mut app, "again", 200, json!({"task_id":"t9","status":"done"}));
        assert_eq!((app.task_runs.len(), asks(&mut app).len()), (0, 1));

        // Without a conversation nothing streams, so the page reads until the task ends.
        let mut app = self::app();
        let mut asked = asks(&mut app);
        assert!(view_reply(&mut app, asked.remove(0), 200, json!({"active_tasks":[]})).is_empty());
        app.start_page_run(run(), &mut Vec::new());
        reply(&mut app, "analyze-1", 200, json!({"task_id":"t1","status":"queued"}));
        let mut asked = asks(&mut app);
        app.read_tasks_after("audio", 0);
        assert_eq!(app.next_task_read(), None, "the read is on its way");
        // One failed read does not end the reads. A task in both lists is read until it leaves the active list.
        let (running, ended) = (json!([task("t1", Some(3))]), json!([receipt("t1")]));
        for (status, view, more) in [(200, json!({"active_tasks":running}), true), (503, json!({}), true),
            (200, json!({"active_tasks":running,"recent_receipts":ended}), true), (200, json!({"active_tasks":[],"recent_receipts":ended}), false)]
        {
            assert!(view_reply(&mut app, asked.remove(0), status, view).is_empty());
            assert_eq!(app.next_task_read(), more.then_some(app.now_ms + 1_000));
            if !more { break; }
            app.now_ms += 1_000;
            use ConnectionStatus::{AuthRequired, Connected, Reconnecting};
            for (connection, loading, disabled, due) in [(AuthRequired, false, false, false), (Reconnecting { retry_in_s: 1 }, false, false, false),
                (Connected, true, false, false), (Connected, false, true, false), (Connected, false, false, true)]
            {
                (app.state.connection, app.address_loading) = (connection, loading);
                app.state.plugin_registrations.get_mut("audio").unwrap().disabled = disabled;
                assert_eq!(app.compute_next_timer_ms() == Some(1), due, "a blocked read needs no timer");
            }
            asked = asks(&mut app);
        }
        assert_eq!(app.page_run_action("audio/review/"), None);
    }
}
