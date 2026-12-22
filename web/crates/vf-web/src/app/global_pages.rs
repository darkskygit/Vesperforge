use super::*;
use crate::global_stage::{GlobalRoute, SettingsTab};

use serde::Deserialize;
use vf_harness_proto::{
    events::ServiceHealthView,
    ext::{Origin, PluginCapabilities},
    session::ManifestDiagnostic,
    view::PluginView,
};

#[derive(Deserialize)]
struct GlobalSettings {
    host: SettingsHost,
    global_plugins: Vec<InstalledPlugin>,
}

#[derive(Deserialize)]
struct SettingsHost {
    can_sign_out: bool,
}

#[derive(Deserialize)]
struct InstalledPlugin {
    plugin_id: String,
    origin: Origin,
    content_hash: Option<String>,
    manifest: Option<InstalledManifest>,
    enabled: bool,
    health: Option<InstalledHealth>,
    service_health: Option<Value>,
    diagnostic: Option<ManifestDiagnostic>,
}

#[derive(Deserialize)]
struct InstalledManifest {
    title: Option<String>,
    version: String,
    views: Vec<PluginView>,
    capabilities: PluginCapabilities,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum InstalledHealth {
    Healthy { consecutive_failures: u8 },
    Quarantined,
}

impl VfWebApp {
    /// The conversation the page returns to. While the page shows a conversation it opened to
    /// run a tool, that is the origin when it is still live and the run conversation otherwise.
    pub(crate) fn global_origin(&self) -> Option<&str> {
        let origin = self.global.origin.as_deref()?;
        let active = self.active_rail_uid()?;
        if active != origin {
            let run = self.global.run_session.as_deref()
                .filter(|run| *run == active && !self.state.session.as_ref().is_some_and(|session| session.archived))?;
            // A row missing from a partial or unloaded list may still be live.
            let live = match self.sessions.row(origin) {
                Some(row) => !row.archived,
                None => !self.sessions.loaded || self.sessions.has_more,
            };
            return Some(if live { origin } else { run });
        }
        (!self
                .state
                .session
                .as_ref()
                .is_some_and(|session| session.archived)
            && !self
                .team
                .as_ref()
                .is_some_and(|team| team.snapshot.archived)
            && !self.sessions.row(origin).is_some_and(|row| row.archived))
        .then_some(origin)
    }

    pub fn clear_global_settings(&mut self) {
        let ids: Vec<_> = self
            .state
            .global_plugins()
            .map(|plugin| plugin.plugin_id.clone())
            .collect();
        for id in ids {
            self.state.remove_plugin_entry(&id);
        }
        self.global.catalog_loaded = false;
    }

    pub(crate) fn apply_global_settings(&mut self, payload: &str) {
        let Ok(settings) = serde_json::from_str::<GlobalSettings>(payload) else {
            return;
        };
        let installed: BTreeSet<_> = settings
            .global_plugins
            .iter()
            .map(|plugin| plugin.plugin_id.as_str())
            .collect();
        let removed: Vec<_> = self
            .state
            .global_plugins()
            .filter(|plugin| !installed.contains(plugin.plugin_id.as_str()))
            .map(|plugin| plugin.plugin_id.clone())
            .collect();
        for id in removed {
            self.state.remove_plugin_entry(&id);
        }
        self.state.can_sign_out = settings.host.can_sign_out;
        self.global.catalog_loaded = true;
        for plugin in settings.global_plugins {
            if plugin.origin != Origin::UserGlobal {
                continue;
            }
            let service_health = plugin.service_health.and_then(|mut health| {
                // The settings endpoint omits service stderr. The view model uses an empty excerpt.
                if matches!(health["state"].as_str(), Some("restarting" | "quarantined"))
                    && health.get("stderr").is_none()
                {
                    health["stderr"] = Value::String(String::new());
                }
                serde_json::from_value::<ServiceHealthView>(health).ok()
            });
            let mut registration = crate::state::PluginRegistration {
                plugin_id: plugin.plugin_id,
                content_hash: plugin.content_hash.unwrap_or_default(),
                origin: Origin::UserGlobal,
                disabled: !plugin.enabled,
                service_health,
                diagnostic: plugin.diagnostic,
                ..Default::default()
            };
            if let Some(manifest) = plugin.manifest {
                registration.title = manifest.title;
                registration.version = Some(manifest.version);
                registration.views = manifest.views;
                let caps = manifest.capabilities;
                registration.capabilities = [
                    (!caps.commands.is_empty(), "commands"),
                    (!caps.tools.is_empty(), "tools"),
                    (!caps.points.is_empty(), "hooks"),
                    (
                        !registration.views.is_empty() || !caps.slots.is_empty(),
                        "views",
                    ),
                    (caps.state, "state"),
                    (caps.service.is_some(), "services"),
                    (caps.network.is_some(), "network"),
                    (caps.docs.is_some(), "documents"),
                    (caps.records.is_some(), "records"),
                    (!caps.tasks.is_empty(), "backend tasks"),
                ]
                .into_iter()
                .filter(|(present, _)| *present)
                .map(|(_, label)| label.to_owned())
                .collect();
            }
            let id = registration.plugin_id.clone();
            let hash = registration.content_hash.clone();
            if self
                .state
                .plugin_registrations
                .get(&id)
                .is_none_or(|old| old != &registration)
            {
                self.state.boundary.retry(&id, &hash);
                self.state.register_plugin_entry(registration);
            }
            match plugin.health {
                Some(InstalledHealth::Quarantined) => {
                    self.state.boundary.report_breaker(&id, &hash, 0, true)
                }
                Some(InstalledHealth::Healthy {
                    consecutive_failures,
                }) => {
                    if self
                        .state
                        .boundary
                        .record(&id, &hash)
                        .is_some_and(|r| r.strikes != consecutive_failures)
                        && let Some(entry) = self.state.plugin_registrations.get(&id).cloned()
                    {
                        self.state.boundary.retry(&id, &hash);
                        self.state.register_plugin_entry(entry);
                    }
                    self.state
                        .boundary
                        .report_breaker(&id, &hash, consecutive_failures, false);
                }
                None => {}
            }
        }
        self.sync_health_cues();
        self.needs_rerender = true;
    }

    pub(super) fn set_global_route(&mut self, route: Option<GlobalRoute>) {
        if self.global.route == route {
            return;
        }
        self.discard_opening_page_runs();
        self.plugin_views.queries.clear();
        self.plugin_views.run_after_edit = None;
        // Leaving the page drops a draft that waits for a new conversation. One for the origin stays.
        if route.is_some() || self.global.pending_compose.as_ref().is_some_and(|pending| pending.target.is_none()) {
            self.global.pending_compose = None;
        }
        if self.global.route.is_none() {
            self.global.origin = self.active_rail_uid().map(str::to_owned);
            self.global.origin_team = self.team.as_ref().map(|team| team.snapshot.team);
        }
        self.global.parent_view = match (&self.global.route, &route) {
            (
                Some(GlobalRoute::Page {
                    plugin,
                    view,
                    param: None,
                }),
                Some(GlobalRoute::Page {
                    plugin: next,
                    param: Some(_),
                    ..
                }),
            ) if plugin == next => Some(view.clone()),
            (
                Some(GlobalRoute::Page { plugin, .. }),
                Some(GlobalRoute::Page {
                    plugin: next,
                    param: Some(_),
                    ..
                }),
            ) if plugin == next => self.global.parent_view.take(),
            _ => None,
        };
        if route.is_none() {
            self.global.origin = None;
            self.global.origin_team = None;
            self.global.run_session = None;
        }
        self.global.route = route;
        self.global.scroll = 0.0;
        self.close_transient_overlays();
        self.composer.slash_menu_open = false;
        self.composer.focused = false;
        self.panels.drawer_left_open = false;
        self.page_interaction = Default::default();
        self.page_frame = Default::default();
        self.scroll_motion = None;
        self.force_full_frame = true;
        self.needs_rerender = true;
    }

    pub(super) fn navigate_global(
        &mut self,
        route: Option<GlobalRoute>,
        intents: &mut Vec<ClientIntent>,
    ) {
        if self.global.route == route {
            if route.is_some() {
                self.panels.drawer_left_open = false;
                self.close_transient_overlays();
            }
            return;
        }
        self.set_global_route(route.clone());
        if route.is_some() {
            intents.push(ClientIntent::BlurComposer);
        }
        intents.push(ClientIntent::SetGlobalRoute { route });
    }

    pub(super) fn return_from_global(&mut self, intents: &mut Vec<ClientIntent>) {
        // After a run opened another conversation, closing returns to the one the page opened from.
        if let Some(origin) = self.global_origin().filter(|origin| self.active_rail_uid() != Some(*origin)) {
            let origin = origin.to_owned();
            self.handle_hit_action("sessions:open", &origin, intents);
            return;
        }
        if self.global.route.is_some() {
            self.set_global_route(None);
            intents.push(ClientIntent::ReturnFromGlobal);
        }
    }

    pub(super) fn open_global_plugin(
        &mut self,
        plugin: &str,
        view: Option<&str>,
        param: Option<String>,
        intents: &mut Vec<ClientIntent>,
    ) {
        let Some(entry) = self
            .state
            .global_plugins()
            .find(|entry| entry.plugin_id == plugin)
        else {
            return;
        };
        if self.state.safe_mode || entry.disabled {
            return;
        }
        let Some(view) = entry
            .views
            .iter()
            .find(|entry| view.map_or(entry.param.is_none(), |view| entry.id == view))
        else {
            return;
        };
        self.navigate_global(
            Some(GlobalRoute::Page {
                plugin: plugin.into(),
                view: view.id.clone(),
                param,
            }),
            intents,
        );
    }

    pub(super) fn handle_global_hit(
        &mut self,
        action: &str,
        payload: &str,
        intents: &mut Vec<ClientIntent>,
    ) -> bool {
        match action {
            "global:settings" => self.navigate_global(
                Some(GlobalRoute::Settings {
                    tab: SettingsTab::General,
                }),
                intents,
            ),
            "ring0:all_plugins" => {
                self.host_menu_open = false;
                if !self.has_blocking_dialog() {
                    self.navigate_global(
                        Some(GlobalRoute::Settings {
                            tab: SettingsTab::Plugins,
                        }),
                        intents,
                    );
                }
            }
            "global:tab" => {
                if let Some(route) = GlobalRoute::from_target(payload) {
                    match route {
                        GlobalRoute::Settings { .. } => self.navigate_global(Some(route), intents),
                        GlobalRoute::Page { plugin, view, .. } => {
                            self.open_global_plugin(&plugin, Some(&view), None, intents)
                        }
                    }
                }
            }
            "global:plugin" => self.open_global_plugin(payload, None, None, intents),
            "global:back" => {
                let parent = self.global.parent_view.clone();
                self.open_global_plugin(payload, parent.as_deref(), None, intents);
            }
            "global:more" => {
                self.global.more = !self.global.more;
                self.global.more_scroll = 0.0;
            }
            "global:more_body" => {}
            "global:return" => self.return_from_global(intents),
            "global:toggle_plugin" | "global:reload_plugin" => {
                if !self.state.safe_mode
                    && self.global.catalog_loaded
                    && let Some(plugin) = self
                        .state
                        .global_plugins()
                        .find(|plugin| plugin.plugin_id == payload)
                {
                    intents.push(if action == "global:toggle_plugin" {
                        ClientIntent::SetGlobalPluginEnabled {
                            plugin_id: payload.into(),
                            enabled: plugin.disabled,
                        }
                    } else {
                        ClientIntent::ReloadGlobalPlugin {
                            plugin_id: payload.into(),
                        }
                    });
                }
            }
            "global:undo_draft" => {
                if let Ok((session, branch, previous, replacement)) =
                    serde_json::from_str::<(String, String, String, String)>(payload)
                    && self.composer.draft_for(&session, &branch).text == replacement
                {
                    self.composer.set_draft_text(&session, &branch, previous);
                }
            }
            _ => return false,
        }
        true
    }

    fn discard_archived_origin(&mut self, intents: &mut Vec<ClientIntent>) {
        let has_origin_address = self.state.session.is_some() || self.team.is_some();
        if !has_origin_address || self.global_origin().is_some() {
            return;
        }
        let cwd = self.current_workspace().unwrap_or_else(|| ".".into());
        let can_sign_out = self.state.can_sign_out;
        let models = std::mem::take(&mut self.state.models);
        self.pending_fork_edit = None;
        self.load_snapshot(SessionSnapshot {
            session: vf_harness_proto::tree::SessionMeta {
                uid: String::new(),
                workspace_root: cwd,
                title: String::new(),
                active_branch: "main".into(),
                created_ms: 0,
                archived: false,
            },
            branches: Vec::new(),
            nodes: Vec::new(),
            execs: Vec::new(),
            last_seq: 0,
            view_revision: 1,
            plugins: Vec::new(),
            models: Vec::new(),
        });
        self.state.session = None;
        self.state.models = models;
        self.state.can_sign_out = can_sign_out;
        self.state.session_meta_rev = None;
        self.right_stage = crate::inspector::RightStageMode::Closed;
        intents.push(ClientIntent::ClearSessionAddress);
    }

    /// Images a page action names from this plugin's bound receipts. A hash that is malformed, that
    /// no receipt of this page holds or that is not an image is dropped.
    pub(super) fn view_attachments(&self, plugin: &str, entries: &Value) -> Vec<DraftAttachment> {
        let Some(data) = self.state.plugin_view_data.get(plugin) else { return Vec::new() };
        let entries = entries.as_array().map_or_else(|| std::slice::from_ref(entries), Vec::as_slice);
        let mut out: Vec<DraftAttachment> = Vec::new();
        for entry in entries {
            if out.len() == MAX_VIEW_ATTACHMENTS { break; }
            let Some(hash) = entry.as_str().or_else(|| entry["blob_hash"].as_str()) else { continue };
            if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                || out.iter().any(|seen| ready_hash(seen) == Some(hash))
            {
                continue;
            }
            let Some(receipt) = find_plugin_attachment(data, hash) else { continue };
            let mime = receipt["mime"].as_str().unwrap_or("image/png");
            if !mime.starts_with("image/") || mime.chars().any(char::is_control) { continue; }
            let side = |key: &str| receipt[key].as_u64().and_then(|n| u32::try_from(n).ok()).filter(|n| *n > 0);
            let label = plugin_attachment_label(receipt.get("meta"));
            out.push(DraftAttachment {
                id: format!("blob:{hash}"),
                name: if label.is_empty() { "Image".into() } else { label },
                mime: mime.to_owned(),
                byte_len: receipt["byte_len"].as_u64().unwrap_or_default(),
                state: AttachmentUploadState::Ready { recipe_hash: hash.to_owned() },
                size: side("width").zip(side("height")).map(|(w, h)| [w, h]),
                preview: None,
            });
        }
        out
    }

    /// Writes page text and images into the composer. `attachments` is `Some` when the action names
    /// images. Then the text joins the draft on its own line and never replaces it.
    pub(super) fn compose_from_view(
        &mut self,
        text: String,
        attachments: Option<Vec<DraftAttachment>>,
        new_session: bool,
        intents: &mut Vec<ClientIntent>,
    ) {
        let global = self.global.route.is_some();
        if global && new_session && self.global_origin().is_some() {
            let cwd = self.current_workspace().unwrap_or_else(|| ".".into());
            self.global.pending_compose = Some(PendingCompose { target: None, text: String::new(), attachments });
            intents.push(ClientIntent::ComposeNewSession {
                cwd,
                text,
                submit: false,
            });
            return;
        }
        // While the page shows the conversation a run opened, the draft goes to the origin.
        if global && let Some(origin) = self.global_origin().filter(|origin| self.active_rail_uid() != Some(*origin)) {
            let team = self.sessions.row(origin).and_then(|row| row.team.as_ref()).map(|team| team.id)
                .or(self.global.origin_team);
            let target = Some((origin.to_owned(), team));
            self.global.pending_compose = Some(PendingCompose { target, text, attachments });
            self.return_from_global(intents);
            return;
        }
        self.global.pending_compose = None;
        if global {
            self.discard_archived_origin(intents);
            self.navigate_global(None, intents);
        } else if self.current_panes().right_overlay() {
            self.handle_hit_action("inspector:close", "", intents);
            self.motion_cause = vf_gpui::motion::MotionCause::Epistemic;
        }
        self.land_compose(text, attachments, intents);
    }

    fn land_compose(&mut self, text: String, attachments: Option<Vec<DraftAttachment>>, intents: &mut Vec<ClientIntent>) {
        let key = self.active_composer_draft_key().or_else(|| {
            (self.team.is_none() && !self.state.is_read_only_member()).then(|| (
                self.state.session.as_ref().map(|s| s.uid.clone()).unwrap_or_default(),
                self.state.active_branch_id().unwrap_or("main").to_owned(),
            ))
        });
        let Some((scope, branch)) = key else { return };
        let draft = self.composer.draft_for(&scope, &branch);
        if attachments.is_some() {
            // Text that comes with images adds a line, so nothing the person typed is lost.
            let held = draft.text.lines().any(|line| line.trim() == text.trim());
            if !text.trim().is_empty() && !held {
                let joined = if draft.text.is_empty() { text } else { format!("{}\n{text}", draft.text) };
                self.composer.set_draft_text(&scope, &branch, joined);
            }
        } else {
            if !draft.text.is_empty() && draft.text != text {
                self.undo_toast = Some(UndoToast {
                    text: "Draft replaced".into(),
                    action_label: "Undo".into(),
                    action: "global:undo_draft".into(),
                    payload: serde_json::json!([scope, branch, draft.text, text]).to_string(),
                    until_ms: self.now_ms.saturating_add(6_000),
                    tone: ToastTone::Default,
                });
            }
            self.composer.set_draft_text(&scope, &branch, text);
        }
        for attachment in attachments.into_iter().flatten() {
            if !draft.attachments.iter().any(|held| ready_hash(held).is_some() && ready_hash(held) == ready_hash(&attachment)) {
                self.composer.add_attachment(&scope, &branch, attachment);
            }
        }
        intents.push(ClientIntent::FocusComposerAtEnd);
    }

    /// Lands a draft held for the conversation a page returned to, once it loads. Another address
    /// drops it, except the lead conversation a team can load before the team itself.
    pub(super) fn settle_pending_compose(&mut self) {
        let Some((origin, team)) = self.global.pending_compose.as_ref().and_then(|p| p.target.clone()) else { return };
        let session = self.state.session.as_ref().is_some_and(|session| session.uid == origin);
        let arrived = match team {
            Some(team) => self.team.as_ref().is_some_and(|t| t.snapshot.team == team),
            None => self.team.is_none() && session,
        };
        if !arrived {
            if !(team.is_some() && self.team.is_none() && session) {
                self.global.pending_compose = None;
            }
            return;
        }
        let Some(compose) = self.global.pending_compose.take() else { return };
        let mut intents = Vec::new();
        self.land_compose(compose.text, compose.attachments, &mut intents);
        self.composer.focused = true;
        self.frame_intents.extend(intents);
        self.needs_rerender = true;
    }

    pub fn settle_compose_new_session(
        &mut self,
        text: String,
        submit: bool,
    ) -> Vec<ClientIntent> {
        let attachments = self.global.pending_compose.take_if(|pending| pending.target.is_none())
            .and_then(|pending| pending.attachments);
        let Some(session) = self
            .state
            .session
            .as_ref()
            .map(|session| session.uid.clone())
        else {
            return Vec::new();
        };
        let branch = self.state.active_branch_id().unwrap_or("main").to_owned();
        self.set_global_route(None);
        self.composer.set_draft_text(&session, &branch, text);
        for attachment in attachments.into_iter().flatten() {
            self.composer.add_attachment(&session, &branch, attachment);
        }
        self.composer.focused = true;
        self.needs_rerender = true;
        let mut intents = vec![ClientIntent::FocusComposerAtEnd];
        if submit {
            self.composer.clear_draft("", "main");
            intents.extend(self.submit_composer(&session, &branch));
        }
        intents
    }
}

/// A page sends at most this many images to the composer at once.
const MAX_VIEW_ATTACHMENTS: usize = 4;

/// Text and images a page action sends to the composer. `target` names the conversation and team
/// it waits for, or none while a new conversation opens for it.
pub(crate) struct PendingCompose {
    pub(super) target: Option<(String, Option<i64>)>,
    text: String,
    attachments: Option<Vec<DraftAttachment>>,
}

fn ready_hash(attachment: &DraftAttachment) -> Option<&str> {
    match &attachment.state {
        AttachmentUploadState::Ready { recipe_hash } => Some(recipe_hash),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_catalog_uses_the_installed_manifest_and_scoped_actions() {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        let settings = serde_json::json!({
            "host": { "can_sign_out": true },
            "global_plugins": [{
                "plugin_id": "image-studio", "origin": "user_global",
                "content_hash": "0123456789abcdef",
                "manifest": {
                    "title": "Image Studio", "version": "1.2.0",
                    "views": [{ "id": "recipes", "title": "Recipes", "spec": { "sections": [] } }],
                    "capabilities": { "commands": ["recipes"], "tools": ["studio.generate"] }
                },
                "enabled": true, "health": "quarantined",
                "service_health": { "state": "quarantined", "crash_count": 5, "span_s": 20, "reason": "Service exited" },
                "diagnostic": null
            }],
            "mcp_servers": [], "mcp_config_path": null
        });
        app.apply_global_settings(&settings.to_string());
        let plugin = app.state.global_plugins().next().unwrap();
        assert_eq!(plugin.title(), "Image Studio");
        assert_eq!(plugin.version.as_deref(), Some("1.2.0"));
        assert_eq!(plugin.content_hash, "0123456789abcdef");
        assert_eq!(plugin.capabilities, ["commands", "tools", "views"]);
        assert!(
            matches!(&plugin.service_health, Some(ServiceHealthView::Quarantined { stderr, .. }) if stderr.is_empty())
        );
        assert!(app.state.plugin_pages().next().is_none());
        assert!(app.state.can_sign_out);
        assert!(
            app.state
                .boundary
                .is_blocked("image-studio", &plugin.content_hash)
        );

        let mut intents = Vec::new();
        app.handle_hit_action("global:toggle_plugin", "image-studio", &mut intents);
        app.handle_hit_action("global:reload_plugin", "image-studio", &mut intents);
        assert!(matches!(
            intents.as_slice(),
            [
                ClientIntent::SetGlobalPluginEnabled { enabled: false, .. },
                ClientIntent::ReloadGlobalPlugin { .. },
            ]
        ));
    }

    #[test]
    fn compose_replaces_only_draft_text_and_undo_expires() {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        let mut intents = Vec::new();
        app.composer.set_draft_text("", "main", "old draft".into());
        app.navigate_global(
            Some(GlobalRoute::Settings {
                tab: SettingsTab::General,
            }),
            &mut intents,
        );
        app.compose_from_view("new prompt".into(), None, false, &mut intents);
        assert!(app.global.route.is_none());
        assert_eq!(app.composer.draft_for("", "main").text, "new prompt");
        assert!(matches!(
            intents.last(),
            Some(ClientIntent::FocusComposerAtEnd)
        ));
        assert!(!intents.iter().any(|intent| matches!(
            intent,
            ClientIntent::NewSession { .. } | ClientIntent::ComposeNewSession { .. }
        )));
        assert_eq!(app.undo_toast.as_ref().unwrap().until_ms, 6_000);
        app.handle_hit_action("toast:action", "", &mut intents);
        assert_eq!(app.composer.draft_for("", "main").text, "old draft");

        app.compose_from_view("another prompt".into(), None, false, &mut intents);
        app.composer.set_draft_text("", "main", "new edit".into());
        app.handle_hit_action("toast:action", "", &mut intents);
        assert_eq!(app.composer.draft_for("", "main").text, "new edit");
    }

    #[test]
    fn compose_from_an_archived_origin_uses_an_empty_launchpad() {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        let mut intents = Vec::new();
        app.state.session = Some(vf_harness_proto::tree::SessionMeta {
            uid: "archived".into(),
            workspace_root: ".".into(),
            title: "Old session".into(),
            active_branch: "side".into(),
            created_ms: 0,
            archived: false,
        });
        app.composer
            .set_draft_text("archived", "side", "Preserve this".into());
        app.navigate_global(
            Some(GlobalRoute::Settings {
                tab: SettingsTab::General,
            }),
            &mut intents,
        );
        app.state.session.as_mut().unwrap().archived = true;
        assert!(app.global_origin().is_none());
        app.compose_from_view("Fresh prompt".into(), None, false, &mut intents);
        assert!(app.state.session.is_none());
        assert_eq!(
            app.composer.draft_for("archived", "side").text,
            "Preserve this"
        );
        assert_eq!(app.composer.draft_for("", "main").text, "Fresh prompt");
        assert!(
            intents
                .iter()
                .any(|intent| matches!(intent, ClientIntent::ClearSessionAddress))
        );
        assert!(matches!(
            intents.last(),
            Some(ClientIntent::FocusComposerAtEnd)
        ));
    }

    #[test]
    fn global_navigation_keeps_the_session_branch_drawer_and_scroll() {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        let mut intents = Vec::new();
        app.right_stage = crate::inspector::RightStageMode::Changes;
        app.transcript_scroll.scroll_y = 450.0;
        app.transcript_scroll.follow_tail = false;
        app.diff_scroll_y = 135.0;
        let (handled, update) =
            app.route_key_down(true, false, false, false, ",".into(), "", "main");
        assert!(handled);
        assert!(matches!(
            update.last(),
            Some(ClientIntent::SetGlobalRoute { route: Some(_) })
        ));
        app.handle_hit_action("global:tab", "/plugins", &mut intents);
        app.handle_hit_action("global:return", "", &mut intents);
        assert!(matches!(
            intents.last(),
            Some(ClientIntent::ReturnFromGlobal)
        ));
        assert_eq!(app.right_stage, crate::inspector::RightStageMode::Changes);
        assert_eq!(app.transcript_scroll.scroll_y, 450.0);
        assert!(!app.transcript_scroll.follow_tail);
        assert_eq!(app.diff_scroll_y, 135.0);
        assert!(
            intents
                .iter()
                .all(|intent| !matches!(intent, ClientIntent::CheckoutBranch { .. }))
        );
    }
}
