use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use objc2::rc::Retained;
use objc2_core_foundation::CGSize;
use objc2_quartz_core::{CAMetalLayer, CATransaction};
use vf_gpui::input::{CursorKind, HitRegion, hit_test};
use vf_gpui::scene::DrawCommand;
use vf_gpui::theme::ThemeMode;
use vf_web::app::{RenderedAppFrame, UiEvent, VfWebApp};
use vf_web::state::{ClientIntent, ToastAction, ToastMessage, ToastTone};
use winit::dpi::{LogicalPosition, LogicalSize, PhysicalSize};
use winit::keyboard::ModifiersState;
use winit::window::{Theme, Window};

use crate::clipboard::{self, ClipboardContent};
use crate::core_text::CoreTextMeasurer;
use crate::file_drop::{self, DropAction};
use crate::image_io;
use crate::ime::{AnchorOverlay, ImeHostOp, TextInputHost};
use crate::keychain;
use crate::live_transport::{BootTarget, HostEffect, MAX_BLOB_BYTES, PendingUploadFile};
use crate::renderer::MetalRenderer;

use super::policy::{
    ClickTracker, DEEP_LINK_CONFIRM_ACTION, DEEP_LINK_CONFIRM_TTL_MS, FrameSchedule,
    PendingDeepLinkConfirm, ScheduleAction, WindowBadgeEntry, WindowDeepLinkSummary,
    apply_clock_offset, arm_deep_link_open_confirm, confirm_deep_link_open_toast, cursor_icon,
    expire_deep_link_open_confirm_if_needed, format_deep_link_open_prompt, format_window_title,
    next_app_visibility_event, percent_encode,
};
use super::{ActiveTransport, CrossWindowEffect};

/// Per-window independent workbench state sharing `MetalContext` and endpoint configuration.
pub(super) struct WindowSession {
    pub(super) window: Arc<Window>,
    pub(super) layer: Retained<CAMetalLayer>,
    pub(super) renderer: MetalRenderer,
    pub(super) measurer: Rc<CoreTextMeasurer>,
    pub(super) app: VfWebApp,
    pub(super) transport: ActiveTransport,
    pub(super) dark: bool,
    pub(super) font_scale: f32,
    pub(super) window_visible: bool,
    pub(super) window_focused: bool,
    pub(super) app_hidden: bool,
    pub(super) notify_when_away: bool,
    pub(super) last_title: String,
    pub(super) start_instant: Instant,
    pub(super) base_now_ms: u64,
    pub(super) base_wall_ms: Option<u64>,
    pub(super) has_presented: bool,
    pub(super) cursor: (f32, f32),
    pub(super) last_cursor_kind: CursorKind,
    pub(super) last_scene_cursor: CursorKind,
    pub(super) last_hit_regions: Vec<HitRegion>,
    pub(super) modifiers: ModifiersState,
    pub(super) clicks: ClickTracker,
    pub(super) native_input: bool,
    pub(super) input_host: TextInputHost,
    pub(super) pending_dropped_files: Vec<PathBuf>,
    pub(super) dirty: bool,
    pub(super) next_deadline: Option<Instant>,
    pub(super) pending_cross_effects: Vec<CrossWindowEffect>,
    pub(super) pending_deep_link_confirm: Option<PendingDeepLinkConfirm>,
    pub(super) deep_link_confirm_seq: u64,
}

impl WindowSession {
    pub(super) fn now_ms(&self) -> u64 {
        self.base_now_ms
            .saturating_add(self.start_instant.elapsed().as_millis() as u64)
    }

    pub(super) fn take_cross_effects(&mut self) -> Vec<CrossWindowEffect> {
        std::mem::take(&mut self.pending_cross_effects)
    }

    pub(super) fn execute_intents(&mut self, intents: Vec<ClientIntent>) {
        let mut followups = Vec::new();
        if self.native_input {
            let now = self.now_ms();
            for intent in &intents {
                match intent {
                    ClientIntent::EditSessionTitle { session_uid, .. } => {
                        self.input_host
                            .begin_rename(session_uid.clone(), &mut followups);
                    }
                    ClientIntent::BlurComposer => {
                        followups.extend(self.input_host.blur_composer(now));
                    }
                    ClientIntent::FocusComposer => {
                        followups.extend(self.input_host.focus_composer(false, now));
                    }
                    ClientIntent::FocusComposerAtEnd => {
                        followups.extend(self.input_host.focus_composer(true, now));
                    }
                    _ => {}
                }
            }
        }
        self.transport.execute(&mut self.app, intents);
        self.drain_host_effects();
        if !followups.is_empty() {
            self.dispatch_ui_events(followups);
        }
        if self.native_input {
            self.apply_ime_ops();
        }
    }

    pub(super) fn dispatch_ui_events(&mut self, events: Vec<UiEvent>) {
        for ev in events {
            if let UiEvent::ComposerAttachmentRemoved { ref id } = ev {
                self.transport.remove_pending_upload(id);
            }
            let intents = self.app.dispatch_ui_event(ev);
            self.execute_intents(intents);
        }
    }

    pub(super) fn push_toast(&mut self, text: &str, tone: ToastTone) {
        self.pending_deep_link_confirm = None;
        self.app.state.toast_action = None;
        self.app.state.toast = Some(ToastMessage {
            text: text.to_owned(),
            tone,
        });
        self.dirty = true;
    }

    pub(super) fn clear_deep_link_confirm(&mut self) {
        if let Some(pending) = self.pending_deep_link_confirm.take()
            && self.app.state.toast_action.as_ref().is_some_and(|act| {
                act.action == DEEP_LINK_CONFIRM_ACTION && act.payload == pending.token
            })
        {
            self.app.state.toast = None;
            self.app.state.toast_action = None;
            self.dirty = true;
        }
    }

    pub(super) fn arm_deep_link_confirm(&mut self, cwd: String) {
        self.sync_clocks();
        let now = self.now_ms();
        self.clear_deep_link_confirm();
        self.deep_link_confirm_seq = self.deep_link_confirm_seq.saturating_add(1);
        let token = format!("dl-{}", self.deep_link_confirm_seq);
        let defer_until_loaded = self.transport.is_address_loading()
            || (self.app.state.session.is_none() && self.app.team.is_none());
        if defer_until_loaded {
            self.pending_deep_link_confirm = Some(PendingDeepLinkConfirm {
                cwd,
                token,
                expires_at_ms: now.saturating_add(DEEP_LINK_CONFIRM_TTL_MS),
                reapply_after_boot: true,
            });
        } else {
            let pending = arm_deep_link_open_confirm(&mut self.app, cwd, now, token, false);
            self.pending_deep_link_confirm = Some(pending);
        }
        self.dirty = true;
    }

    pub(super) fn reapply_pending_deep_link_confirm_if_needed(&mut self) {
        let now = self.now_ms();
        if self
            .pending_deep_link_confirm
            .as_ref()
            .is_some_and(|p| p.reapply_after_boot)
        {
            if !self.transport.is_address_loading()
                && (self.app.state.session.is_some() || self.app.team.is_some())
            {
                if self.app.state.toast.is_some() {
                    self.pending_deep_link_confirm = None;
                } else if let Some(pending) = self.pending_deep_link_confirm.as_mut() {
                    pending.reapply_after_boot = false;
                    pending.expires_at_ms = now.saturating_add(DEEP_LINK_CONFIRM_TTL_MS);
                    self.app.state.toast = Some(ToastMessage {
                        text: format_deep_link_open_prompt(&pending.cwd),
                        tone: ToastTone::Default,
                    });
                    self.app.state.toast_action = Some(ToastAction {
                        label: "Open".to_owned(),
                        action: DEEP_LINK_CONFIRM_ACTION.to_owned(),
                        payload: pending.token.clone(),
                        expires_at_ms: pending.expires_at_ms,
                    });
                    self.dirty = true;
                }
            }
            return;
        }
        if expire_deep_link_open_confirm_if_needed(
            &mut self.app,
            &mut self.pending_deep_link_confirm,
            now,
        ) {
            self.dirty = true;
            return;
        }
        if let Some(pending) = &self.pending_deep_link_confirm {
            let still_active = self.app.state.toast_action.as_ref().is_some_and(|act| {
                act.action == DEEP_LINK_CONFIRM_ACTION && act.payload == pending.token
            });
            if !still_active {
                self.pending_deep_link_confirm = None;
            }
        }
    }

    pub(super) fn try_handle_deep_link_toast_click(&mut self, x: f32, y: f32) -> bool {
        let Some(hit) = hit_test(&self.last_hit_regions, x, y).cloned() else {
            return false;
        };
        if hit.action == "toast:dismiss" {
            self.pending_deep_link_confirm = None;
            return false;
        }
        if hit.action != DEEP_LINK_CONFIRM_ACTION {
            return false;
        }
        let now = self.now_ms();
        if let Some(intent) = confirm_deep_link_open_toast(
            &mut self.app,
            &mut self.pending_deep_link_confirm,
            &hit.action,
            &hit.payload,
            now,
        ) {
            self.transport.flush_drafts(&mut self.app, true);
            self.execute_intents(vec![intent]);
        }
        self.dirty = true;
        true
    }

    pub(super) fn drain_host_effects(&mut self) {
        loop {
            let effects = self.transport.take_host_effects();
            if effects.is_empty() {
                break;
            }
            for eff in effects {
                match eff {
                    HostEffect::SetImageBgra {
                        hash,
                        width,
                        height,
                        bgra,
                    } => {
                        if let Ok(evicted) =
                            self.renderer.set_image_bgra(&hash, width, height, &bgra)
                        {
                            if let Some(ev) = evicted {
                                self.transport.evict_loaded_image(&ev);
                            }
                            self.renderer.invalidate_content_cache();
                            self.dirty = true;
                        }
                    }
                    HostEffect::RemoveImage { hash } => {
                        self.renderer.remove_image(&hash);
                    }
                    HostEffect::CopyText { text } => {
                        let _ = clipboard::write_clipboard_text(&text);
                    }
                    HostEffect::CopyImagePng { png_bytes } => {
                        if !clipboard::write_clipboard_png(&png_bytes) {
                            self.push_toast("Could not copy image to clipboard", ToastTone::Danger);
                        }
                    }
                    HostEffect::PickAttachments => {
                        let paths = file_drop::pick_attachments_panel();
                        self.modifiers = ModifiersState::default();
                        self.attach_local_paths(paths, false);
                    }
                    HostEffect::SaveFile { file_name, bytes } => {
                        let res = file_drop::save_bytes_panel(&file_name, &bytes);
                        self.modifiers = ModifiersState::default();
                        if let Err(err) = res {
                            self.push_toast(&err, ToastTone::Danger);
                        }
                    }
                    HostEffect::OpenTarget {
                        target_kind,
                        target,
                    } => {
                        if let Err(err) = file_drop::open_target_native(&target_kind, &target) {
                            self.push_toast(&err, ToastTone::Danger);
                        }
                    }
                    HostEffect::PromptSignIn { base_url } => {
                        let entered = keychain::prompt_bearer_token(&base_url);
                        self.modifiers = ModifiersState::default();
                        if let Some(token) = entered {
                            if let Err(err) = keychain::save_bearer_token(&base_url, &token) {
                                self.push_toast(&err, ToastTone::Default);
                            }
                            self.pending_cross_effects
                                .push(CrossWindowEffect::BearerTokenUpdated { token });
                            self.dirty = true;
                        }
                    }
                    HostEffect::ClearBearerToken { base_url } => {
                        self.pending_cross_effects
                            .push(CrossWindowEffect::BearerTokenCleared { base_url });
                    }
                    HostEffect::SetNotifyAway { enabled } => {
                        self.notify_when_away = enabled;
                        self.pending_cross_effects
                            .push(CrossWindowEffect::NotifyAwayChanged { enabled });
                    }
                    HostEffect::NotifyAway { title } => {
                        self.pending_cross_effects
                            .push(CrossWindowEffect::NotifyAway {
                                active_session_uid: self.badge_entry().active_session_uid,
                                title,
                            });
                    }
                    HostEffect::SetTheme { preference } => {
                        self.pending_cross_effects
                            .push(CrossWindowEffect::ThemeChanged { preference });
                    }
                }
            }
        }
    }

    pub(super) fn attach_local_paths(&mut self, paths: Vec<PathBuf>, is_paste: bool) {
        let mut pending = Vec::new();
        for path in paths {
            let meta = match std::fs::metadata(&path) {
                Ok(m) => m,
                Err(_) => continue,
            };
            if !meta.is_file() {
                continue;
            }
            if meta.len() > MAX_BLOB_BYTES as u64 {
                self.push_toast(
                    &format!("File exceeds 64 MiB limit: {}", path.display()),
                    ToastTone::Danger,
                );
                continue;
            }
            match std::fs::read(&path) {
                Ok(bytes) => {
                    let name = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("attachment")
                        .to_owned();
                    let mime = image_io::mime_from_extension(&path).to_owned();
                    pending.push(PendingUploadFile { name, mime, bytes });
                }
                Err(err) => {
                    self.push_toast(
                        &format!("Could not read {}: {err}", path.display()),
                        ToastTone::Danger,
                    );
                }
            }
        }
        if !pending.is_empty() {
            self.transport
                .attach_files(&mut self.app, pending, is_paste);
            self.drain_host_effects();
            self.dirty = true;
        }
    }

    pub(super) fn handle_paste(&mut self) {
        match clipboard::read_clipboard() {
            ClipboardContent::Files(paths) => {
                if self.native_input && self.input_host.is_composing() {
                    let evs = self.input_host.flush_composing(self.now_ms());
                    self.dispatch_ui_events(evs);
                    self.apply_ime_ops();
                }
                self.attach_local_paths(paths, true);
            }
            ClipboardContent::ImagePng { bytes, file_name } => {
                if self.native_input && self.input_host.is_composing() {
                    let evs = self.input_host.flush_composing(self.now_ms());
                    self.dispatch_ui_events(evs);
                    self.apply_ime_ops();
                }
                self.transport.attach_files(
                    &mut self.app,
                    vec![PendingUploadFile {
                        name: file_name,
                        mime: "image/png".to_owned(),
                        bytes,
                    }],
                    true,
                );
                self.drain_host_effects();
                self.dirty = true;
            }
            ClipboardContent::Text(text) => {
                if self.native_input && self.input_host.has_active_input() {
                    let evs = self.input_host.paste_text(&text, self.now_ms());
                    self.dispatch_ui_events(evs);
                    self.apply_ime_ops();
                    self.dirty = true;
                }
            }
            ClipboardContent::Empty => {}
        }
    }

    pub(super) fn process_dropped_files(&mut self) {
        let paths = std::mem::take(&mut self.pending_dropped_files);
        if paths.is_empty() {
            return;
        }
        let clear = self
            .app
            .dispatch_ui_event(UiEvent::StageDragOver { active: false });
        self.execute_intents(clear);
        let option_held = self.modifiers.alt_key();
        let workspace_drop_ready = self.app.workspace_editor.is_some()
            || (self.app.state.nodes.is_empty() && self.app.team.is_none());
        let session_cwd = self
            .app
            .state
            .session
            .as_ref()
            .map(|s| PathBuf::from(&s.workspace_root))
            .filter(|p| !p.as_os_str().is_empty());

        if paths.len() == 1
            && let Some(single) = paths.first()
        {
            match file_drop::classify_drop(
                single,
                single.is_dir(),
                option_held,
                workspace_drop_ready,
                session_cwd.as_deref(),
            ) {
                DropAction::SetWorkspaceDir(dir) => {
                    if self.app.workspace_editor.is_some() {
                        let evs = self
                            .input_host
                            .set_workspace_editor_text(&dir, self.now_ms());
                        if evs.is_empty() {
                            self.dispatch_ui_events(vec![UiEvent::EphemeralInput {
                                id: "vf-ws-edit".to_owned(),
                                purpose: "workspace".to_owned(),
                                text: dir,
                                is_composing: false,
                            }]);
                        } else {
                            self.dispatch_ui_events(evs);
                        }
                        self.apply_ime_ops();
                    } else if let Some(session) = &self.app.state.session {
                        let expected_meta_rev = self
                            .app
                            .sessions
                            .rows
                            .iter()
                            .find(|r| r.uid == session.uid)
                            .map_or(1, |r| r.meta_rev);
                        self.execute_intents(vec![ClientIntent::UpdateSession {
                            session_uid: session.uid.clone(),
                            expected_meta_rev,
                            title: None,
                            archived: None,
                            cwd: Some(dir),
                        }]);
                    }
                }
                DropAction::InsertComposerText(token) => {
                    let evs = self.input_host.insert_composer_token(&token, self.now_ms());
                    self.dispatch_ui_events(evs);
                    self.apply_ime_ops();
                }
                DropAction::UploadFiles(files) => self.attach_local_paths(files, false),
                DropAction::Toast(msg) => self.push_toast(&msg, ToastTone::Default),
            }
            self.dirty = true;
            return;
        }

        if option_held {
            let now = self.now_ms();
            for path in paths {
                let token = file_drop::format_option_drop_token(&path, session_cwd.as_deref());
                let evs = self.input_host.insert_composer_token(&token, now);
                self.dispatch_ui_events(evs);
            }
            self.apply_ime_ops();
            self.dirty = true;
            return;
        }

        let mut upload_files = Vec::new();
        let mut had_dir = false;
        for path in paths {
            if path.is_dir() {
                had_dir = true;
            } else {
                upload_files.push(path);
            }
        }
        if !upload_files.is_empty() {
            self.attach_local_paths(upload_files, false);
        } else if had_dir {
            self.push_toast(
                "Drop a folder on Launchpad to set workspace, or hold Option to insert its path",
                ToastTone::Default,
            );
        }
        self.dirty = true;
    }

    pub(super) fn request_missing_scene_images(&mut self, frame: &RenderedAppFrame, dpr: f32) {
        let mut needed = Vec::new();
        let scan = frame
            .scene
            .commands
            .iter()
            .map(|c| (c, false))
            .chain(frame.scene.overlay.iter().map(|c| (c, true)));
        for (cmd, in_overlay) in scan {
            if let DrawCommand::Image { hash, rect, .. } = cmd {
                if !image_io::is_valid_blob_hash(hash) || self.transport.is_local_preview(hash) {
                    continue;
                }
                let need_full =
                    in_overlay || (rect.w.max(rect.h) * dpr > image_io::MAX_BITMAP_EDGE as f32);
                let have_tex = self.renderer.has_image(hash);
                if !have_tex || (need_full && !self.transport.has_loaded_image(hash, true)) {
                    needed.push((hash.clone(), need_full));
                }
            }
        }
        if !needed.is_empty() {
            self.transport.request_scene_images(&needed);
        }
    }

    pub(super) fn apply_ime_ops(&mut self) {
        let ops = self.input_host.take_ime_ops();
        for op in ops {
            match op {
                ImeHostOp::SetImeAllowed(on) => {
                    self.window.set_ime_allowed(on);
                    if !on {
                        discard_macos_marked_text();
                    }
                }
                ImeHostOp::ResetIme => {
                    self.window.set_ime_allowed(false);
                    discard_macos_marked_text();
                    self.window.set_ime_allowed(true);
                }
                ImeHostOp::SetImeCursorArea { x, y, w: cw, h } => {
                    self.window
                        .set_ime_cursor_area(LogicalPosition::new(x, y), LogicalSize::new(cw, h));
                }
            }
        }
    }

    pub(super) fn active_session_branch(&self) -> (String, String) {
        if let Some(team) = &self.app.team {
            (team.snapshot.lead.clone(), "main".to_owned())
        } else {
            (
                self.app
                    .state
                    .session
                    .as_ref()
                    .map_or_else(String::new, |s| s.uid.clone()),
                self.app
                    .state
                    .active_branch_id()
                    .unwrap_or("main")
                    .to_owned(),
            )
        }
    }

    pub(super) fn active_draft_key(&self) -> (String, String) {
        if let Some(team) = &self.app.team {
            (format!("team:{}", team.snapshot.team), "main".to_owned())
        } else {
            self.active_session_branch()
        }
    }

    pub(super) fn open_surface_in_browser(&self, entrypoint: &str) {
        let Some(base) = self.transport.base_url() else {
            return;
        };
        let (sid, _) = self.active_session_branch();
        let url = if sid.is_empty() {
            format!("{base}{entrypoint}")
        } else {
            format!("{base}{entrypoint}?session={}", percent_encode(&sid))
        };
        let _ = file_drop::open_target_native("url", &url);
    }

    pub(super) fn sync_clocks(&mut self) {
        let elapsed_ms = self.start_instant.elapsed().as_millis() as u64;
        let wall_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(elapsed_ms);
        apply_clock_offset(
            &mut self.app,
            self.base_now_ms,
            self.base_wall_ms,
            elapsed_ms,
            wall_ms,
        );
    }

    pub(super) fn sync_window_title(&mut self) {
        let title = format_window_title(&self.app);
        if title != self.last_title {
            self.window.set_title(&title);
            self.last_title = title;
        }
    }

    pub(super) fn badge_entry(&self) -> WindowBadgeEntry {
        WindowBadgeEntry::from_app(&self.app, self.window_focused)
    }

    pub(super) fn deep_link_summary(&self) -> WindowDeepLinkSummary<'_> {
        let active_team_id = self.app.active_team_id();
        let active_session_uid = self
            .app
            .state
            .session
            .as_ref()
            .map(|s| s.uid.as_str())
            .filter(|u| !u.is_empty());
        let workspace_root = self
            .app
            .state
            .session
            .as_ref()
            .map(|s| s.workspace_root.as_str())
            .filter(|p| !p.is_empty());
        WindowDeepLinkSummary {
            active_session_uid,
            active_team_id,
            workspace_root,
        }
    }

    pub(super) fn active_branch_id_str(&self) -> Option<&str> {
        self.app.state.active_branch_id()
    }

    pub(super) fn workspace_root_owned(&self) -> Option<String> {
        self.app
            .state
            .session
            .as_ref()
            .map(|s| s.workspace_root.as_str())
            .filter(|p| !p.is_empty())
            .map(ToOwned::to_owned)
    }

    pub(super) fn open_deep_link_branch(&mut self, uid: &str, branch: &str) {
        self.clear_deep_link_confirm();
        self.transport.flush_drafts(&mut self.app, true);
        self.transport.open_branch(&mut self.app, uid, branch);
        self.dirty = true;
    }

    pub(super) fn open_deep_link_team(&mut self, team_id: i64) {
        self.clear_deep_link_confirm();
        self.transport.flush_drafts(&mut self.app, true);
        self.transport.open_team(&mut self.app, team_id);
        self.dirty = true;
    }

    pub(super) fn init_demo_if_requested(
        &mut self,
        demo: Option<&str>,
        logical_w: f32,
        logical_h: f32,
        dpr: f32,
    ) -> Result<(), String> {
        #[cfg(feature = "visual-fixture")]
        if let Some(scene) = demo {
            let team = scene == "team"
                || scene.starts_with("team-")
                || matches!(
                    scene,
                    "at-team-members"
                        | "drawer-narrow-team"
                        | "drawer-narrow-peek"
                        | "peek-running"
                );
            let wall_origin: u64 = if team {
                1_781_532_030_000
            } else {
                1_735_689_600_000
            };
            self.app.set_now_ms(1000);
            self.app.set_local_clock_ms(wall_origin + 1000);
            self.app.load_demo_state(scene);
            self.app.set_native_text_input(false);
            let mut frame = self.app.render_frame(logical_w, logical_h, dpr);
            for step in 1..=3u64 {
                let now = 1000 + step * 1000;
                self.app.set_now_ms(now);
                self.app.set_local_clock_ms(wall_origin + now);
                frame = self.app.render_frame(logical_w, logical_h, dpr);
            }
            crate::headless::ensure_demo_images(&mut self.renderer, &frame)?;
            self.renderer.invalidate_content_cache();
            self.base_now_ms = 4000;
            self.base_wall_ms = Some(wall_origin + 4000);
            self.start_instant = Instant::now();
        }
        #[cfg(not(feature = "visual-fixture"))]
        {
            let _ = (demo, logical_w, logical_h, dpr);
        }
        Ok(())
    }

    pub(super) fn configure_layer_size(&self, size: PhysicalSize<u32>, dpr: f64) {
        self.layer.setDrawableSize(CGSize::new(
            f64::from(size.width.max(1)),
            f64::from(size.height.max(1)),
        ));
        self.layer.setContentsScale(dpr.max(1.0));
    }

    pub(super) fn render_now(&mut self, sync_transaction: bool) -> Result<(), String> {
        if !self.window_visible {
            return Ok(());
        }
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        let dpr = self.window.scale_factor().max(1.0) as f32;
        let logical_w = (size.width as f32 / dpr).max(1.0);
        let logical_h = (size.height as f32 / dpr).max(1.0);
        self.sync_clocks();
        let now = self.now_ms();
        let _ = expire_deep_link_open_confirm_if_needed(
            &mut self.app,
            &mut self.pending_deep_link_confirm,
            now,
        );
        let mut frame = self.app.render_frame(logical_w, logical_h, dpr);
        let frame_intents = std::mem::take(&mut frame.intents);
        if !frame_intents.is_empty() {
            self.execute_intents(frame_intents);
        }
        if self.native_input {
            let dk = self.active_draft_key();
            let sync_evs = self.input_host.sync_frame(&frame, (&dk.0, &dk.1), now);
            if !sync_evs.is_empty() {
                self.dispatch_ui_events(sync_evs);
                frame = self.app.render_frame(logical_w, logical_h, dpr);
                let frame_intents2 = std::mem::take(&mut frame.intents);
                if !frame_intents2.is_empty() {
                    self.execute_intents(frame_intents2);
                }
                let dk2 = self.active_draft_key();
                let _ = self.input_host.sync_frame(&frame, (&dk2.0, &dk2.1), now);
            }
            self.input_host.update_ime_cursor_area(&*self.measurer);
            self.apply_ime_ops();
        }
        self.transport.flush_drafts(&mut self.app, false);
        self.transport.poll_turn_detail(&mut self.app);
        self.request_missing_scene_images(&frame, dpr);
        self.last_hit_regions = frame.scene.hit_regions.clone();
        self.last_scene_cursor = frame.scene.cursor;
        self.sync_window_title();
        let blink_ms = self
            .native_input
            .then(|| self.input_host.caret_blink_delay_ms(now))
            .flatten();
        let combined_ms = match (frame.next_timer_ms, blink_ms) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        self.next_deadline =
            match FrameSchedule::plan_for_visibility(self.window_visible, combined_ms).action {
                ScheduleAction::Wait => None,
                ScheduleAction::WaitUntilMs(ms) => Some(Instant::now() + Duration::from_millis(ms)),
            };
        let anchor_dirty = self.native_input && self.input_host.take_visual_dirty();
        if !sync_transaction
            && self.has_presented
            && frame.content_unchanged
            && frame.overlay_unchanged
            && !anchor_dirty
        {
            return Ok(());
        }
        let anchors = if self.native_input {
            self.input_host.build_overlay(&*self.measurer, self.dark)
        } else {
            AnchorOverlay::default()
        };

        if sync_transaction {
            CATransaction::begin();
            CATransaction::setDisableActions(true);
            self.layer.setPresentsWithTransaction(true);
        }
        let drawable = self.layer.nextDrawable();
        let mut render_res = Ok(());
        if let Some(drawable) = drawable {
            match self.renderer.render_app_frame_to_drawable(
                &frame,
                &anchors,
                &self.measurer,
                self.dark,
                &drawable,
                sync_transaction,
            ) {
                Ok(()) => self.has_presented = true,
                Err(err) => render_res = Err(err),
            }
        }
        if sync_transaction {
            CATransaction::commit();
            self.layer.setPresentsWithTransaction(false);
        }
        render_res
    }

    pub(super) fn apply_theme(&mut self, theme: Theme) {
        let mode = match theme {
            Theme::Dark => ThemeMode::Dark,
            Theme::Light => ThemeMode::Light,
        };
        self.dark = matches!(mode, ThemeMode::Dark);
        self.app.set_theme_mode(mode);
        self.renderer.invalidate_content_cache();
        self.has_presented = false;
        self.dirty = true;
    }

    pub(super) fn update_cursor(&mut self, x: f32, y: f32) {
        let kind = self
            .native_input
            .then(|| self.input_host.cursor_at(x, y))
            .flatten()
            .or_else(|| hit_test(&self.last_hit_regions, x, y).map(|r| r.cursor))
            .unwrap_or(self.last_scene_cursor);
        if kind != self.last_cursor_kind {
            self.last_cursor_kind = kind;
            self.window.set_cursor(cursor_icon(kind));
        }
    }

    pub(super) fn sync_app_visibility(&mut self) {
        if let Some(hidden) =
            next_app_visibility_event(self.window_visible, self.window_focused, self.app_hidden)
        {
            self.app_hidden = hidden;
            let vis_intents = self.app.dispatch_ui_event(UiEvent::Visibility { hidden });
            self.execute_intents(vis_intents);
        }
    }

    pub(super) fn hide_window(&mut self) {
        if !self.window_visible {
            return;
        }
        self.window_visible = false;
        self.window_focused = false;
        self.dirty = false;
        self.next_deadline = None;
        self.sync_app_visibility();
        if self.native_input {
            let evs = self.input_host.set_window_focused(false, self.now_ms());
            self.dispatch_ui_events(evs);
            self.apply_ime_ops();
        }
        self.transport.flush_drafts(&mut self.app, true);
        self.renderer.invalidate_content_cache();
        self.has_presented = false;
        self.window.set_visible(false);
    }

    pub(super) fn show_window(&mut self, unminimize: bool) {
        self.window_visible = true;
        self.window_focused = true;
        if unminimize {
            self.window.set_minimized(false);
        }
        self.window.set_visible(true);
        self.window.focus_window();
        self.sync_app_visibility();
        if self.native_input {
            let evs = self.input_host.set_window_focused(true, self.now_ms());
            self.dispatch_ui_events(evs);
            self.apply_ime_ops();
        }
        self.has_presented = false;
        self.dirty = true;
    }

    pub(super) fn apply_font_scale(&mut self, applied: f32) {
        if (self.font_scale - applied).abs() > f32::EPSILON {
            self.font_scale = applied;
            self.transport.save_font_scale(applied);
        }
        let measurer_dyn: Rc<dyn vf_gpui::text::TextMeasurer> = self.measurer.clone();
        self.app.measurer.set_backend(measurer_dyn);
        self.renderer.invalidate_content_cache();
        self.has_presented = false;
        self.dirty = true;
    }

    pub(super) fn resolve_cmd_click_target(&mut self, x: f32, y: f32) -> Option<BootTarget> {
        let hit = hit_test(&self.last_hit_regions, x, y)?;
        if hit.action != "sessions:open" || hit.payload.is_empty() {
            return None;
        }
        let target = if let Some(team_id) = self
            .app
            .sessions
            .row(&hit.payload)
            .and_then(|row| row.team.as_ref())
            .map(|t| t.id)
        {
            BootTarget::Team { team_id }
        } else {
            let branch = self
                .app
                .sessions
                .branch_of
                .get(&hit.payload)
                .cloned()
                .unwrap_or_else(|| "main".to_owned());
            BootTarget::Branch {
                session: hit.payload.clone(),
                branch,
            }
        };
        if self.app.command_palette_open {
            self.app.command_palette_open = false;
            self.app.palette_query.clear();
            self.dirty = true;
        }
        Some(target)
    }
}

#[cfg(target_os = "macos")]
fn discard_macos_marked_text() {
    objc2::rc::autoreleasepool(|_| unsafe {
        if let Some(cls) = objc2::runtime::AnyClass::get(c"NSTextInputContext") {
            let ctx: *mut objc2::runtime::AnyObject = objc2::msg_send![cls, currentInputContext];
            if !ctx.is_null() {
                let _: () = objc2::msg_send![ctx, discardMarkedText];
            }
        }
    });
}

#[cfg(not(target_os = "macos"))]
fn discard_macos_marked_text() {}
