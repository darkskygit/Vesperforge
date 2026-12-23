use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use vf_harness_proto::{
    events::{KernelCommand, RunPhase},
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

pub(super) enum PageRun {
    /// A tool that a workspace page runs in the open conversation.
    Chat { request: PluginRunRequest, addr: SessionAddr, id: Option<i64>, stop: bool },
    /// A task of a global page, which belongs to no conversation. The reply brings its `id`.
    /// `resend` repeats a submit that got no answer, once. A task that another button `queued` behind the run of
    /// its page is kept under its own key until the reply.
    Task { plugin: String, action: String, op: String, id: Option<String>, stop: bool, resend: Option<ClientIntent>, queued: bool },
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

    /// The plugin of the open global page when it is `instance`, with whether the page shows tasks.
    fn global_run_page(&self, instance: &str) -> Option<(&str, bool)> {
        let Some(GlobalRoute::Page { plugin, view, param }) = &self.global.route else { return None };
        if crate::view_renderer::instance(plugin, view, param.as_deref()) != instance { return None; }
        let shows = self.state.plugin_registrations.get(plugin).and_then(|entry| entry.views.iter().find(|v| v.id == *view))
            .is_some_and(|view| view.data.values().any(|source| source == "tasks"));
        Some((plugin, shows))
    }

    /// The oldest task that no open page started, such as one from before a reload. A page that
    /// shows tasks can stop it.
    fn unclaimed_task(&self, plugin: &str) -> Option<&str> {
        self.state.global_tasks(plugin).filter_map(|task| task["task_id"].as_str()).find(|task| !self.page_runs.values()
            .any(|run| matches!(run, PageRun::Task { id: Some(id), .. } if id == task)))
    }

    fn task_phase(&self, plugin: &str, id: &str) -> PageRunPhase {
        let waits = self.state.global_tasks(plugin).find(|task| task["task_id"] == id).is_none_or(|task|
            task["items"].as_array().is_some_and(|items| items.iter().all(|item| item["status"] == "queued")));
        if waits { PageRunPhase::Queued } else { PageRunPhase::Running }
    }

    pub(crate) fn page_run_action(&self, instance: &str) -> Option<(&str, PageRunPhase)> {
        if let Some((plugin, shows)) = self.global_run_page(instance) {
            if let Some(PageRun::Task { action, id, .. }) = self.page_runs.get(instance) {
                return Some((action, id.as_ref().map_or(PageRunPhase::Submitting, |id| self.task_phase(plugin, id))));
            }
            return self.unclaimed_task(plugin).filter(|_| shows).map(|id| (PRIMARY_ACTION, self.task_phase(plugin, id)));
        }
        let addr = self.page_run_addr()?;
        if let Some(PageRun::Chat { addr: active, request, .. }) = self.page_runs.get(instance)
            && *active == addr
        {
            return Some((&request.action, PageRunPhase::Running));
        }
        let queued = self.composer.queued_plugin_run(&addr.session, &addr.branch, instance)?;
        queued.plugin_run.as_ref().map(|run| (run.action.as_str(), PageRunPhase::Queued))
    }

    pub(super) fn start_page_run(&mut self, run: PluginRunRequest, intents: &mut Vec<ClientIntent>) {
        let global = self.global_run_page(&run.instance).is_some();
        let active = self.page_run_action(&run.instance).map(|(action, _)| action.to_owned());
        // The kernel queues the tasks of a global page, so only the primary button waits for the run in progress.
        let queued = global && run.action != PRIMARY_ACTION && active.as_ref().is_some_and(|action| *action != run.action);
        let key = format!("{}\n{}", run.instance, run.action);
        if !self.page_run_allowed(&run.plugin) || active.is_some() && !queued || self.page_runs.contains_key(&key) {
            return;
        }
        self.needs_rerender = true;
        if global {
            let submit = ClientIntent::SubmitGlobalPluginTask { plugin_id: run.plugin.clone(), op_id: run.op.clone(), tool: run.tool, args: run.args };
            intents.push(submit.clone());
            self.page_runs.insert(if queued { key } else { run.instance }, PageRun::Task { plugin: run.plugin, action: run.action,
                op: run.op, id: None, stop: false, resend: Some(submit), queued });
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
        self.page_runs.insert(run.instance.clone(), PageRun::Chat { addr: addr.clone(), request: run, id: None, stop: false });
        ClientIntent::RunPluginTool { session_uid: addr.session, branch_id: addr.branch, command }
    }

    pub(super) fn sending_page_run(&self, session: &str, branch: &str) -> bool {
        self.page_runs.values().any(|run| matches!(run, PageRun::Chat { addr, id: None, .. }
            if addr.session == session && addr.branch == branch))
    }

    pub(super) fn send_queued_page_run(&mut self, session: &str, branch: &str, run: PluginRunRequest) -> Option<ClientIntent> {
        let addr = self.page_run_addr().filter(|_| self.chat_run_allowed())?;
        (addr.session == session && addr.branch == branch && self.page_run_allowed(&run.plugin))
            .then(|| self.send_page_run(addr, run))
    }

    pub(super) fn stop_page_run(&mut self, instance: &str, intents: &mut Vec<ClientIntent>) {
        self.needs_rerender = true;
        if let Some((plugin, _)) = self.global_run_page(instance) {
            let plugin_id = plugin.to_owned();
            if !self.page_runs.contains_key(instance) && let Some(id) = self.unclaimed_task(plugin) {
                let run = PageRun::Task { plugin: plugin_id.clone(), action: PRIMARY_ACTION.into(), op: String::new(),
                    id: Some(id.to_owned()), stop: false, resend: None, queued: false };
                self.page_runs.insert(instance.to_owned(), run);
            }
            if let Some(PageRun::Task { id, stop, .. }) = self.page_runs.get_mut(instance)
                && !std::mem::replace(stop, true) && let Some(task_id) = id.clone()
            {
                intents.push(ClientIntent::CancelGlobalPluginTask { plugin_id, task_id, slot_id: None });
            }
            return;
        }
        let Some(current) = self.page_run_addr() else { return; };
        if let Some(queued) = self.composer.queued_plugin_run(&current.session, &current.branch, instance) {
            let id = queued.id.clone();
            self.composer.take_queued_by_id(&current.session, &current.branch, &id);
            self.queue_tray.note_deleted(&id);
        } else if let Some(PageRun::Chat { addr, id, stop, .. }) = self.page_runs.get_mut(instance)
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
        let instance = self.page_runs.iter().find_map(|(instance, run)| matches!(run, PageRun::Task { plugin: owner, op, id, .. }
            if owner == plugin && (op == request || id.as_deref() == Some(request))).then(|| instance.clone()));
        let task = payload["task_id"].as_str().filter(|_| status == 200);
        let seen = task.is_some_and(|task| self.task_has_receipt(plugin, task));
        let ended = seen || task.is_some() && !matches!(payload["status"].as_str(), Some("queued" | "running"));
        let run = instance.as_ref().and_then(|instance| self.page_runs.get_mut(instance));
        let Some(task) = task else {
            match run {
                // A task with an ID was submitted, so the cancel failed, and Stop can send it again.
                Some(PageRun::Task { id: Some(_), stop, .. }) => *stop = false,
                // The host may have the task already. The same `op_id` never starts a second one.
                Some(PageRun::Task { resend: resend @ Some(_), .. }) if status == 0 => return intents.extend(resend.take()),
                _ => { instance.and_then(|instance| self.page_runs.remove(&instance)); }
            }
            let message = ["/error/message", "/message"].iter().find_map(|path| payload.pointer(path).and_then(Value::as_str));
            return self.page_run_error(message.map(str::to_owned));
        };
        if let Some(PageRun::Task { id, stop, resend, queued, .. }) = run {
            *resend = None;
            if id.replace(task.to_owned()).is_none() && *stop && !ended {
                intents.push(ClientIntent::CancelGlobalPluginTask { plugin_id: plugin.to_owned(), task_id: task.to_owned(), slot_id: None });
            }
            if ended || *queued {
                self.page_runs.remove(&instance.unwrap_or_default());
                if ended && !seen { self.mark_plugin_done(plugin); }
            }
        }
        self.read_tasks_after(plugin, 0);
        // The patches of this task can come before the stream of this conversation opens.
        if ended || !self.listed_tasks(plugin).contains(task) { self.read_missing_receipt(plugin, task); }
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
        let ended: Vec<_> = self.page_runs.iter().filter_map(|(instance, run)| match run {
            PageRun::Task { plugin: owner, id: Some(id), .. } if owner == plugin && !listed.contains(id)
                && (before.contains(id) || self.task_has_receipt(plugin, id)) => Some(instance.clone()),
            _ => None,
        }).collect();
        if !ended.is_empty() || !before.is_subset(&listed) { self.mark_plugin_done(plugin); }
        for task in before.difference(&listed) { self.read_missing_receipt(plugin, task); }
        for instance in ended { self.page_runs.remove(&instance); }
    }

    pub(super) fn has_global_task(&self, plugin: &str) -> bool {
        self.state.global_tasks(plugin).next().is_some() || self.page_runs.values()
            .any(|run| matches!(run, PageRun::Task { plugin: owner, id: Some(_), .. } if owner == plugin))
    }

    pub(super) fn global_task_running(&self) -> bool {
        self.state.global_plugins().any(|plugin| self.state.plugin_enabled(&plugin.plugin_id)
            && self.state.global_tasks(&plugin.plugin_id).next().is_some())
    }

    pub(super) fn settle_plugin_run_reply(&mut self, session: &str, op: &str, id: Option<i64>,
        message: Option<String>, intents: &mut Vec<ClientIntent>) {
        let Some(instance) = self.page_runs.iter().find_map(|(instance, run)|
            matches!(run, PageRun::Chat { addr, request, .. } if addr.session == session && request.op == op)
                .then(|| instance.clone()))
        else { return; };
        if let Some(run_id) = id.filter(|id| !self.state.terminal_runs.contains(id)) {
            if let Some(PageRun::Chat { addr, id: active_id, stop, .. }) = self.page_runs.get_mut(&instance) {
                *active_id = Some(run_id);
                if *stop {
                    intents.push(ClientIntent::StopRun { session_uid: addr.session.clone(), branch_id: addr.branch.clone(), run_id });
                }
            }
        } else if let Some(PageRun::Chat { addr, stop, .. }) = self.page_runs.remove(&instance) {
            if id.is_none() {
                if !stop { self.page_run_error(message); }
            } else if let Some(next) = self.dispatch_next_queued(&addr.session, &addr.branch) {
                intents.push(next);
            }
        }
        self.needs_rerender = true;
    }

    pub(super) fn settle_page_run_closed(&mut self, session: &str, branch: &str, run_id: i64) {
        self.page_runs.retain(|_, run| !matches!(run, PageRun::Chat { addr, id: Some(id), .. }
            if addr.session == session && addr.branch == branch && *id == run_id));
    }

    pub(super) fn reconcile_page_runs(&mut self) {
        let Some(session) = self.state.session.as_ref() else { return; };
        self.page_runs.retain(|_, run| match run {
            PageRun::Task { .. } => true,
            PageRun::Chat { addr, id: Some(id), .. } if addr.session == session.uid => {
                self.state.active_runs.get(&addr.branch).is_some_and(|run| run.run_id == *id
                    && matches!(run.phase, RunPhase::Running | RunPhase::Parked))
            }
            PageRun::Chat { .. } => false,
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

    #[test]
    fn a_task_is_submitted_once_and_a_stop_waits_for_its_id() {
        let mut app = app();
        let mut submit = Vec::new();
        app.start_page_run(run(), &mut submit);
        app.start_page_run(run(), &mut submit);
        assert!(matches!(submit.as_slice(), [ClientIntent::SubmitGlobalPluginTask { op_id, .. }] if op_id == "analyze-1"));
        assert_eq!(reply(&mut app, "analyze-1", 0, Value::Null), submit, "a lost reply repeats the same request");
        let mut intents = Vec::new();
        app.stop_page_run("audio/review/", &mut intents);
        assert!(intents.is_empty());
        let cancel = [ClientIntent::CancelGlobalPluginTask { plugin_id: "audio".into(), task_id: "t1".into(), slot_id: None }];
        assert_eq!(reply(&mut app, "analyze-1", 200, json!({"task_id":"t1","status":"queued"})), cancel);
        app.stop_page_run("audio/review/", &mut intents);
        assert!(intents.is_empty(), "one stop sends one cancel");
        for (status, payload, toast) in [(503, json!({"message":"Busy"}), "Busy"), (0, Value::Null, "Plugin action failed")] {
            assert!(reply(&mut app, "t1", status, payload.clone()).is_empty(), "a failed cancel never repeats the submit");
            assert_eq!(app.state.toast.take().unwrap().text, toast);
            app.stop_page_run("audio/review/", &mut intents);
            assert_eq!(std::mem::take(&mut intents), cancel, "a failed cancel can be sent again");
            app.handle_hit_action("view:cancel_slot", r#"["t1","slot-00"]"#, &mut intents);
            assert_eq!(std::mem::take(&mut intents).len(), 1);
            assert!(reply(&mut app, "t1", status, payload).is_empty(), "a failed image cancel never repeats the submit");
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
        app.stop_page_run("audio/review/", &mut intents);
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
        app.stop_page_run("audio/review/", &mut Vec::new());
        app.begin_address_load();
        app.load_snapshot(serde_json::from_value(json!({"session":{
            "uid":"fresh","title":"","workspace_root":".","active_branch":"main","created_ms":0,"archived":false
        }})).unwrap());
        app.prepare_plugin_frame();
        let cancel = reply(&mut app, "analyze-1", 200, json!({"task_id":"t1","status":"queued"}));
        assert!(matches!(cancel.as_slice(), [ClientIntent::CancelGlobalPluginTask { task_id, .. }] if task_id == "t1"));
        assert!(matches!(&app.page_runs["audio/review/"], PageRun::Task { id: Some(id), stop: true, .. } if id == "t1"));
        app.global.route = None;
        assert!(reply(&mut app, "t1", 200, json!({"task_id":"t1","status":"cancelled"})).is_empty());
        assert!(app.page_runs.is_empty() && app.global.unread_plugin_done.contains("audio"), "an ended task marks the rail");
        for signed_out in [false, true] {
            let mut app = self::app();
            app.start_page_run(run(), &mut Vec::new());
            reply(&mut app, "analyze-1", 200, json!({"task_id":"t1","status":"queued"}));
            if signed_out { app.clear_global_settings(); } else { app.state.plugin_registrations.get_mut("audio").unwrap().disabled = true; }
            app.prepare_plugin_frame();
            assert!(app.page_runs.is_empty() && app.plugin_views.task_reads.is_empty(), "signed out {signed_out}");
        }
    }

    #[test]
    fn a_page_that_shows_tasks_stops_one_it_did_not_start() {
        let mut app = app();
        patch(&mut app, json!([task("t1", Some(3)), task("t2", None)]), json!([]));
        assert_eq!(app.page_run_action("audio/review/"), None);
        app.state.plugin_registrations.get_mut("audio").unwrap().views.push(serde_json::from_value(
            json!({"id":"review","title":"Review","data":{"jobs":"tasks"},"spec":{"sections":[]}})).unwrap());
        assert_eq!(app.page_run_action("audio/review/"), Some(("footer/primary", PageRunPhase::Running)));
        let mut intents = Vec::new();
        app.stop_page_run("audio/review/", &mut intents);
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
        app.page_runs.insert("audio/review/".into(), PageRun::Task { plugin: "audio".into(), action: String::new(),
            op: "again".into(), id: None, stop: false, resend: None, queued: false });
        reply(&mut app, "again", 200, json!({"task_id":"t9","status":"done"}));
        assert_eq!((app.page_runs.len(), asks(&mut app).len()), (0, 1));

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
