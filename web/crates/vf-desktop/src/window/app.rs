use std::collections::{HashMap, VecDeque};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use objc2::runtime::AnyObject;
use objc2_core_foundation::CGSize;
use objc2_core_graphics::{CGColorSpace, kCGColorSpaceSRGB};
use objc2_metal::MTLPixelFormat;
use objc2_quartz_core::CAMetalLayer;
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use vf_gpui::input::CursorKind;
use vf_gpui::theme::ThemeMode;
use vf_web::app::{UiEvent, VfWebApp};
use vf_web::state::{ClientIntent, InputModality};
use winit::dpi::{LogicalSize, PhysicalPosition};
use winit::event_loop::{ActiveEventLoop, EventLoopProxy};
use winit::keyboard::ModifiersState;
use winit::window::{Theme, Window, WindowId};

use crate::clipboard;
use crate::core_text::CoreTextMeasurer;
use crate::deep_link::{DeepLink, MAX_PENDING_DEEP_LINKS};
use crate::endpoint::{EndpointConfig, ResolvedEndpoint, resolve_or_spawn_endpoint};
use crate::ime::TextInputHost;
use crate::keychain;
use crate::live_transport::{BootTarget, LiveTransport, TransportEvent};
use crate::macos_menu::{
    self, DesktopAction, EditAction, MenuHandle, ShortcutDedup, UrlEventHandle,
};
use crate::metal_ctx::MetalContext;
use crate::notifications;
use crate::renderer::MetalRenderer;
use crate::storage::{SharedUiState, ui_state_path_for_data_dir};
use crate::transport::NoopIntentSink;

use super::policy::{
    ClickTracker, ClosePolicy, DeepLinkBatchLimiter, DeepLinkDispatchDecision, WindowBadgeEntry,
    WindowOrder, aggregate_multi_window_dock_badge, cascade_window_position,
    classify_raw_deep_link, classify_window_close, deep_link_consumes_batch_budget,
    deep_link_requires_open_confirmation, find_known_session_for_workspace,
    match_existing_window_for_deep_link, resolve_initial_cwd, should_post_away_notification,
};
use super::session::WindowSession;
use super::{ActiveTransport, CrossWindowEffect, DesktopEvent, ThemeSelection, WindowConfig};

pub(super) struct DesktopApp {
    pub(super) cfg: WindowConfig,
    pub(super) initial_cwd: Option<String>,
    pub(super) resolved_endpoint: Option<ResolvedEndpoint>,
    pub(super) current_bearer_token: Option<String>,
    pub(super) ui_state: SharedUiState,
    pub(super) proxy: EventLoopProxy<DesktopEvent>,
    pub(super) _menu_handle: Option<MenuHandle>,
    pub(super) pending_urls: Arc<Mutex<VecDeque<String>>>,
    pub(super) _url_handle: Option<UrlEventHandle>,
    pub(super) metal_ctx: Rc<MetalContext>,
    pub(super) saved_font_scale: f32,
    pub(super) notify_when_away: bool,
    pub(super) last_away_notification: Option<(Option<String>, String, Instant)>,
    pub(super) last_dock_badge: Option<String>,
    pub(super) shortcut_dedup: ShortcutDedup,
    pub(super) windows: HashMap<WindowId, WindowSession>,
    pub(super) window_order: WindowOrder<WindowId>,
    pub(super) has_shut_down: bool,
    pub(super) fatal_error: Option<String>,
}

impl DesktopApp {
    pub(super) fn new(
        mut cfg: WindowConfig,
        proxy: EventLoopProxy<DesktopEvent>,
    ) -> Result<Self, String> {
        let metal_ctx = Rc::new(MetalContext::new()?);
        let mut resolved_endpoint = None;
        let mut current_bearer_token = None;
        let mut saved_font_scale = 1.0f32;
        let mut saved_notify_away = false;
        let ui_state = if cfg.demo.is_none() {
            SharedUiState::from_path(ui_state_path_for_data_dir(cfg.data_dir.as_deref()))
        } else {
            SharedUiState::from_path(None)
        };

        if cfg.demo.is_none() {
            let endpoint_cfg = EndpointConfig {
                connect: cfg.connect.clone(),
                data_dir: cfg.data_dir.clone(),
                token_env: cfg.token_env.clone(),
            };
            let resolved = resolve_or_spawn_endpoint(&endpoint_cfg)?;
            current_bearer_token = resolved.bearer_token.clone();
            resolved_endpoint = Some(resolved);

            let saved = ui_state.snapshot();
            if !cfg.theme_explicit
                && let Some(pref) = saved.theme_preference.as_deref()
            {
                cfg.theme = match pref {
                    "light" => ThemeSelection::Light,
                    "dark" => ThemeSelection::Dark,
                    _ => ThemeSelection::System,
                };
            }
            super::apply_saved_window_size(&mut cfg, saved.window_size);
            if let Some(scale) = saved.font_scale {
                saved_font_scale = scale;
            }
            saved_notify_away = saved.notify_when_away;
        }

        let pending_urls = Arc::new(Mutex::new(VecDeque::new()));
        let mut url_handle = None;
        if cfg.demo.is_none() {
            if let Ok(mut q) = pending_urls.lock() {
                for url in cfg.open_urls.iter().take(MAX_PENDING_DEEP_LINKS) {
                    q.push_back(url.clone());
                }
            }
            let url_queue = Arc::clone(&pending_urls);
            let url_proxy = proxy.clone();
            url_handle = Some(macos_menu::install_apple_url_handler(Arc::new(
                move |url| {
                    if let Ok(mut q) = url_queue.lock() {
                        if q.len() >= MAX_PENDING_DEEP_LINKS {
                            q.pop_front();
                        }
                        q.push_back(url);
                    }
                    let _ = url_proxy.send_event(DesktopEvent::OpenUrlsPending);
                },
            )));
        }

        let initial_cwd = resolve_initial_cwd(std::env::current_dir().ok().as_deref());
        Ok(Self {
            cfg,
            initial_cwd,
            resolved_endpoint,
            current_bearer_token,
            ui_state,
            proxy,
            _menu_handle: None,
            pending_urls,
            _url_handle: url_handle,
            metal_ctx,
            saved_font_scale,
            notify_when_away: saved_notify_away,
            last_away_notification: None,
            last_dock_badge: None,
            shortcut_dedup: ShortcutDedup::default(),
            windows: HashMap::new(),
            window_order: WindowOrder::default(),
            has_shut_down: false,
            fatal_error: None,
        })
    }

    pub(super) fn shutdown_all_windows(&mut self) {
        if self.has_shut_down {
            return;
        }
        self.has_shut_down = true;
        for win in self.windows.values_mut() {
            win.transport.flush_and_shutdown(&mut win.app);
        }
        notifications::set_dock_badge(None);
        self.last_dock_badge = None;
    }

    pub(super) fn active_window_id(&self) -> Option<WindowId> {
        self.window_order
            .iter_mru()
            .find(|id| self.windows.contains_key(id))
    }

    pub(super) fn any_visible_window(&self) -> bool {
        self.windows.values().any(|w| w.window_visible)
    }

    pub(super) fn next_visible_window_id(&self) -> Option<WindowId> {
        self.window_order
            .iter_mru()
            .find(|id| self.windows.get(id).is_some_and(|win| win.window_visible))
    }

    pub(super) fn sync_dock_badge(&mut self) {
        let entries: Vec<WindowBadgeEntry> = self
            .windows
            .values()
            .map(WindowSession::badge_entry)
            .collect();
        let badge = aggregate_multi_window_dock_badge(&entries);
        if badge != self.last_dock_badge {
            notifications::set_dock_badge(badge.as_deref());
            self.last_dock_badge = badge;
        }
    }

    pub(super) fn apply_cross_window_effects(
        &mut self,
        source_id: WindowId,
        effects: Vec<CrossWindowEffect>,
    ) {
        for eff in effects {
            match eff {
                CrossWindowEffect::BearerTokenUpdated { token } => {
                    self.current_bearer_token = Some(token.clone());
                    for win in self.windows.values_mut() {
                        win.transport
                            .set_bearer_token(&mut win.app, Some(token.clone()));
                        win.dirty = true;
                    }
                }
                CrossWindowEffect::BearerTokenCleared { base_url } => {
                    keychain::delete_bearer_token(&base_url);
                    self.current_bearer_token = None;
                    for (&id, win) in &mut self.windows {
                        if id != source_id {
                            win.transport
                                .clear_bearer_token_and_require_sign_in(&mut win.app);
                            win.dirty = true;
                        }
                    }
                }
                CrossWindowEffect::NotifyAwayChanged { enabled } => {
                    self.notify_when_away = enabled;
                    if enabled {
                        let _ = notifications::request_authorization();
                    }
                    for (&id, win) in &mut self.windows {
                        if id != source_id {
                            win.notify_when_away = enabled;
                            win.transport.sync_notify_when_away(enabled);
                            let _ = win.app.dispatch_ui_event(UiEvent::NotifyAway { enabled });
                            win.dirty = true;
                        }
                    }
                }
                CrossWindowEffect::NotifyAway {
                    active_session_uid,
                    title,
                } => {
                    let focused_uids: Vec<String> = self
                        .windows
                        .values()
                        .filter(|w| w.window_visible && w.window_focused)
                        .filter_map(|w| w.badge_entry().active_session_uid)
                        .collect();
                    let now = Instant::now();
                    let last = self
                        .last_away_notification
                        .as_ref()
                        .map(|(uid, t, at)| (uid.as_deref(), t.as_str(), *at));
                    if should_post_away_notification(
                        self.notify_when_away,
                        active_session_uid.as_deref(),
                        &title,
                        focused_uids.iter().map(String::as_str),
                        last,
                        now,
                    ) {
                        self.last_away_notification =
                            Some((active_session_uid, title.clone(), now));
                        let _ = notifications::post_away_notification(&title);
                    }
                }
                CrossWindowEffect::ThemeChanged { preference } => {
                    self.cfg.theme = match preference.as_str() {
                        "light" => ThemeSelection::Light,
                        "dark" => ThemeSelection::Dark,
                        _ => ThemeSelection::System,
                    };
                    let target_winit_theme = match self.cfg.theme {
                        ThemeSelection::Light => Some(Theme::Light),
                        ThemeSelection::Dark => Some(Theme::Dark),
                        ThemeSelection::System => None,
                    };
                    for win in self.windows.values_mut() {
                        win.window.set_theme(target_winit_theme);
                        let dark = match self.cfg.theme {
                            ThemeSelection::Dark => true,
                            ThemeSelection::Light => false,
                            ThemeSelection::System => {
                                matches!(win.window.theme(), Some(Theme::Dark))
                            }
                        };
                        win.dark = dark;
                        win.app.set_theme_mode(if dark {
                            ThemeMode::Dark
                        } else {
                            ThemeMode::Light
                        });
                        win.renderer.invalidate_content_cache();
                        win.has_presented = false;
                        win.dirty = true;
                    }
                }
            }
        }
    }

    pub(super) fn drain_window_cross_effects(&mut self, window_id: WindowId) {
        let effects = self
            .windows
            .get_mut(&window_id)
            .map(WindowSession::take_cross_effects)
            .unwrap_or_default();
        if !effects.is_empty() {
            self.apply_cross_window_effects(window_id, effects);
        }
    }

    pub(super) fn spawn_window(
        &mut self,
        event_loop: &ActiveEventLoop,
        target: Option<BootTarget>,
    ) -> Option<WindowId> {
        let (win_w, win_h) = super::clamp_window_size(self.cfg.width, self.cfg.height);
        let mut attrs = Window::default_attributes()
            .with_title("Vesperforge")
            .with_inner_size(LogicalSize::new(f64::from(win_w), f64::from(win_h)))
            .with_min_inner_size(LogicalSize::new(
                f64::from(super::MIN_WINDOW_WIDTH),
                f64::from(super::MIN_WINDOW_HEIGHT),
            ));
        attrs = match self.cfg.theme {
            ThemeSelection::Light => attrs.with_theme(Some(Theme::Light)),
            ThemeSelection::Dark => attrs.with_theme(Some(Theme::Dark)),
            ThemeSelection::System => attrs,
        };
        if let Some(active) = self.active_window_id().and_then(|id| self.windows.get(&id))
            && let Ok(pos) = active.window.outer_position()
        {
            let active_dpr = active.window.scale_factor().max(1.0);
            let new_phys = (
                (f64::from(win_w) * active_dpr).round().max(1.0) as u32,
                (f64::from(win_h) * active_dpr).round().max(1.0) as u32,
            );
            let monitor_bounds = active.window.current_monitor().map(|m| {
                let mp = m.position();
                let ms = m.size();
                ((mp.x, mp.y), (ms.width, ms.height))
            });
            let (nx, ny) =
                cascade_window_position((pos.x, pos.y), new_phys, monitor_bounds, active_dpr);
            attrs = attrs.with_position(PhysicalPosition::new(nx, ny));
        }

        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(err) => {
                if self.windows.is_empty() {
                    self.fatal_error = Some(format!("window creation failed: {err}"));
                    event_loop.exit();
                }
                return None;
            }
        };
        let window_id = window.id();

        let renderer = match MetalRenderer::with_context(Rc::clone(&self.metal_ctx)) {
            Ok(r) => r,
            Err(err) => {
                if self.windows.is_empty() {
                    self.fatal_error = Some(err);
                    event_loop.exit();
                }
                return None;
            }
        };

        let layer = CAMetalLayer::new();
        layer.setDevice(Some(&renderer.ctx.device));
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        if let Some(cs) = CGColorSpace::with_name(Some(unsafe { kCGColorSpaceSRGB })) {
            layer.setColorspace(Some(&cs));
        }
        layer.setDisplaySyncEnabled(true);
        layer.setMaximumDrawableCount(3);
        let phys = window.inner_size();
        let dpr = window.scale_factor().max(1.0);
        layer.setDrawableSize(CGSize::new(
            f64::from(phys.width.max(1)),
            f64::from(phys.height.max(1)),
        ));
        layer.setContentsScale(dpr);

        if let Ok(wh) = window.window_handle()
            && let RawWindowHandle::AppKit(handle) = wh.as_raw()
        {
            let ns_view: *mut AnyObject = handle.ns_view.as_ptr().cast();
            unsafe {
                let _: () = objc2::msg_send![ns_view, setWantsLayer: true];
                let _: () = objc2::msg_send![ns_view, setLayer: &*layer];
            }
        }

        let measurer = Rc::new(CoreTextMeasurer::new());
        let dark = match self.cfg.theme {
            ThemeSelection::Dark => true,
            ThemeSelection::Light => false,
            ThemeSelection::System => matches!(window.theme(), Some(Theme::Dark)),
        };
        let mode = if dark {
            ThemeMode::Dark
        } else {
            ThemeMode::Light
        };
        let mut app = VfWebApp::new(mode, false);
        let font_scale = app.set_font_scale(self.saved_font_scale);
        let measurer_dyn: Rc<dyn vf_gpui::text::TextMeasurer> = measurer.clone();
        app.measurer.set_backend(measurer_dyn);
        app.set_input_modality(InputModality {
            coarse_pointer: false,
            can_hover: true,
        });
        let native_input = self.cfg.demo.is_none();
        app.set_native_text_input(native_input);

        let transport = if let Some(resolved) = &self.resolved_endpoint {
            let transport_proxy = self.proxy.clone();
            let notify = Arc::new(move |ev: TransportEvent| {
                let _ = transport_proxy.send_event(DesktopEvent::Transport(window_id, ev));
            });
            ActiveTransport::Live(LiveTransport::with_shared_ui_state(
                resolved.base_url.clone(),
                self.current_bearer_token.clone(),
                self.ui_state.clone(),
                notify,
            ))
        } else {
            ActiveTransport::Offline(NoopIntentSink)
        };

        let mut session = WindowSession {
            window,
            layer,
            renderer,
            measurer,
            app,
            transport,
            dark,
            font_scale,
            window_visible: true,
            window_focused: true,
            app_hidden: false,
            notify_when_away: self.notify_when_away,
            last_title: "Vesperforge".to_owned(),
            start_instant: Instant::now(),
            base_now_ms: 1000,
            base_wall_ms: None,
            has_presented: false,
            cursor: (0.0, 0.0),
            last_cursor_kind: CursorKind::Default,
            last_scene_cursor: CursorKind::Default,
            last_hit_regions: Vec::new(),
            modifiers: ModifiersState::empty(),
            clicks: ClickTracker::new(),
            native_input,
            input_host: TextInputHost::new(),
            pending_dropped_files: Vec::new(),
            dirty: true,
            next_deadline: None,
            pending_cross_effects: Vec::new(),
            pending_deep_link_confirm: None,
            deep_link_confirm_seq: 0,
        };

        let logical_w = (phys.width as f64 / dpr).max(1.0) as f32;
        let logical_h = (phys.height as f64 / dpr).max(1.0) as f32;
        if let Err(err) = session.init_demo_if_requested(
            self.cfg.demo.as_deref(),
            logical_w,
            logical_h,
            dpr as f32,
        ) {
            if self.windows.is_empty() {
                self.fatal_error = Some(err);
                event_loop.exit();
            }
            return None;
        }

        if self._menu_handle.is_none() {
            let menu_proxy = self.proxy.clone();
            self._menu_handle = Some(macos_menu::install_main_menu(Arc::new(move |action| {
                let _ = menu_proxy.send_event(DesktopEvent::MenuAction(action));
            })));
            let notify_proxy = self.proxy.clone();
            notifications::register_activate_callback(Arc::new(move || {
                let _ =
                    notify_proxy.send_event(DesktopEvent::MenuAction(DesktopAction::ShowWindow));
            }));
            if self.notify_when_away {
                let _ = notifications::request_authorization();
            }
        }

        for existing in self.windows.values_mut() {
            if existing.window_focused {
                existing.window_focused = false;
                existing.sync_app_visibility();
                if existing.native_input {
                    let evs = existing
                        .input_host
                        .set_window_focused(false, existing.now_ms());
                    existing.dispatch_ui_events(evs);
                    existing.apply_ime_ops();
                }
                existing.dirty = true;
            }
        }

        session
            .transport
            .boot_if_live(&mut session.app, self.initial_cwd.as_deref(), target);
        session.window.focus_window();
        self.windows.insert(window_id, session);
        self.window_order.touch(window_id);
        self.sync_dock_badge();
        Some(window_id)
    }

    pub(super) fn close_or_hide_window(&mut self, window_id: WindowId) {
        match classify_window_close(self.windows.len()) {
            ClosePolicy::DestroyWindow => {
                if let Some(mut win) = self.windows.remove(&window_id) {
                    win.transport.flush_and_shutdown(&mut win.app);
                }
                self.window_order.remove(window_id);
                if let Some(next_id) = self.next_visible_window_id()
                    && let Some(next) = self.windows.get(&next_id)
                {
                    next.window.focus_window();
                }
                self.sync_dock_badge();
            }
            ClosePolicy::HideToDock => {
                if let Some(win) = self.windows.get_mut(&window_id) {
                    win.hide_window();
                }
                self.drain_window_cross_effects(window_id);
                self.sync_dock_badge();
            }
        }
    }

    pub(super) fn execute_desktop_action(
        &mut self,
        event_loop: &ActiveEventLoop,
        target_window: Option<WindowId>,
        action: DesktopAction,
        is_repeat: bool,
    ) {
        let composing_target = target_window.or_else(|| self.active_window_id());
        if !matches!(
            action,
            DesktopAction::Quit
                | DesktopAction::ShowWindow
                | DesktopAction::AppDidBecomeActive
                | DesktopAction::Undo
                | DesktopAction::Redo
                | DesktopAction::Cut
                | DesktopAction::Copy
                | DesktopAction::Paste
                | DesktopAction::SelectAll
        ) && composing_target
            .and_then(|id| self.windows.get(&id))
            .is_some_and(|w| w.input_host.is_composing())
        {
            return;
        }

        let now_inst = Instant::now();
        if self.shortcut_dedup.should_skip(action, now_inst, is_repeat) {
            return;
        }
        self.shortcut_dedup.record(action, now_inst);

        if action == DesktopAction::Quit {
            self.shutdown_all_windows();
            event_loop.exit();
            return;
        }

        if action == DesktopAction::NewWindow {
            let _ = self.spawn_window(event_loop, None);
            return;
        }

        let Some(window_id) = target_window.or_else(|| self.active_window_id()) else {
            if matches!(
                action,
                DesktopAction::ShowWindow | DesktopAction::AppDidBecomeActive
            ) {
                let _ = self.spawn_window(event_loop, None);
            }
            return;
        };

        if action == DesktopAction::ShowWindow {
            let show_id = self
                .window_order
                .iter_mru()
                .find(|id| {
                    self.windows.get(id).is_some_and(|w| {
                        !w.window_visible || w.window.is_minimized().unwrap_or(false)
                    })
                })
                .unwrap_or(window_id);
            if let Some(win) = self.windows.get_mut(&show_id) {
                win.show_window(true);
            }
            self.window_order.touch(show_id);
            self.drain_window_cross_effects(show_id);
            self.sync_dock_badge();
            return;
        }

        if action == DesktopAction::AppDidBecomeActive {
            if !self.any_visible_window() {
                if let Some(win) = self.windows.get_mut(&window_id) {
                    win.show_window(false);
                }
                self.window_order.touch(window_id);
                self.drain_window_cross_effects(window_id);
                self.sync_dock_badge();
            }
            return;
        }

        let Some(win) = self.windows.get_mut(&window_id) else {
            return;
        };

        if !win.window_visible
            && matches!(
                action,
                DesktopAction::NewSession
                    | DesktopAction::NewWorktreeSession
                    | DesktopAction::NewTeam
                    | DesktopAction::OpenSettings
                    | DesktopAction::CommandPalette
                    | DesktopAction::FocusComposer
            )
        {
            win.show_window(true);
        }

        let (sid, bid) = win.active_session_branch();
        let in_tree_search =
            win.native_input && win.input_host.active_ephemeral_purpose() == Some("tree-search");
        let out = macos_menu::route_desktop_action(
            &mut win.app,
            action,
            in_tree_search,
            win.font_scale,
            &sid,
            &bid,
        );
        if out.close_window {
            self.close_or_hide_window(window_id);
            return;
        }
        if !out.intents.is_empty() {
            win.execute_intents(out.intents);
        }
        if !out.ui_events.is_empty() {
            win.dispatch_ui_events(out.ui_events);
        }
        if out.focus_composer {
            if win.native_input {
                let evs = win.input_host.focus_composer(false, win.now_ms());
                win.dispatch_ui_events(evs);
                win.apply_ime_ops();
            } else {
                win.execute_intents(vec![ClientIntent::FocusComposer]);
            }
        }
        let mut updated_scale = None;
        if let Some(applied) = out.font_scale_changed {
            win.apply_font_scale(applied);
            updated_scale = Some(applied);
        }
        if let Some(edit) = out.edit_action {
            let now = win.now_ms();
            match edit {
                EditAction::Undo => {
                    let skip_tree_undo = win.native_input
                        && (win.input_host.is_composing()
                            || win.input_host.active_ephemeral_purpose().is_some());
                    let handled = if skip_tree_undo {
                        false
                    } else {
                        let (h, intents) = win.app.route_key_down_with_repeat(
                            true,
                            false,
                            false,
                            false,
                            "z".to_owned(),
                            false,
                            &sid,
                            &bid,
                        );
                        if h {
                            win.execute_intents(intents);
                        }
                        h
                    };
                    if !handled && win.native_input && win.input_host.has_active_input() {
                        let evs = win.input_host.undo_active(now);
                        win.dispatch_ui_events(evs);
                        win.apply_ime_ops();
                    }
                }
                EditAction::Redo => {
                    if win.native_input && win.input_host.has_active_input() {
                        let evs = win.input_host.redo_active(now);
                        win.dispatch_ui_events(evs);
                        win.apply_ime_ops();
                    }
                }
                EditAction::Cut => {
                    if win.native_input
                        && let Some((selected, evs)) = win.input_host.cut_active_selection(now)
                    {
                        if !selected.is_empty() {
                            let _ = clipboard::write_clipboard_text(&selected);
                        }
                        win.dispatch_ui_events(evs);
                        win.apply_ime_ops();
                    }
                }
                EditAction::Copy => {
                    if win.native_input
                        && let Some(selected) = win.input_host.copy_active_selection()
                    {
                        let _ = clipboard::write_clipboard_text(&selected);
                    } else {
                        let canvas_sel = win.app.selected_text();
                        if !canvas_sel.is_empty() {
                            let _ = clipboard::write_clipboard_text(&canvas_sel);
                        }
                    }
                }
                EditAction::Paste => {
                    win.handle_paste();
                }
                EditAction::SelectAll => {
                    if win.native_input && win.input_host.has_active_input() {
                        let evs = win.input_host.select_all_active(now);
                        win.dispatch_ui_events(evs);
                        win.apply_ime_ops();
                    }
                }
            }
        }
        win.dirty = true;
        if let Some(scale) = updated_scale {
            self.saved_font_scale = scale;
            for (&id, other) in &mut self.windows {
                if id != window_id {
                    let applied = other.app.set_font_scale(scale);
                    other.apply_font_scale(applied);
                }
            }
        }
        self.drain_window_cross_effects(window_id);
        self.sync_dock_badge();
    }

    pub(super) fn has_pending_urls(&self) -> bool {
        self.pending_urls.lock().is_ok_and(|q| !q.is_empty())
    }

    fn active_window_workspace_root(&self) -> Option<String> {
        self.active_window_id()
            .and_then(|id| self.windows.get(&id))
            .and_then(WindowSession::workspace_root_owned)
    }

    fn find_known_session_for_workspace(&self, path: &str) -> Option<String> {
        self.windows.values().find_map(|win| {
            find_known_session_for_workspace(
                path,
                win.app
                    .sessions
                    .rows
                    .iter()
                    .map(|r| (r.uid.as_str(), r.workspace.as_str(), r.archived)),
            )
        })
    }

    fn deep_link_to_boot_target(&self, link: DeepLink) -> Option<BootTarget> {
        match link {
            DeepLink::Session { uid, branch, .. } => Some(BootTarget::Branch {
                session: uid,
                branch,
            }),
            DeepLink::Team { team_id, .. } => Some(BootTarget::Team { team_id }),
            DeepLink::OpenWorkspace { .. } | DeepLink::NewSession { .. } => None,
        }
    }

    /// Consumes queued URLs on cold start until the first valid boot target or confirmation prompt.
    pub(super) fn consume_initial_boot_target(
        &mut self,
    ) -> (Option<BootTarget>, Option<String>, bool) {
        if self.resolved_endpoint.is_none() {
            if let Ok(mut q) = self.pending_urls.lock() {
                q.clear();
            }
            return (None, None, false);
        }
        loop {
            let next_raw = self
                .pending_urls
                .lock()
                .ok()
                .and_then(|mut q| q.pop_front());
            let Some(raw) = next_raw else {
                return (None, None, false);
            };
            match classify_raw_deep_link(&raw) {
                DeepLinkDispatchDecision::SilentDrop(err) => {
                    eprintln!("vf-desktop: ignored deep link: {err}");
                }
                DeepLinkDispatchDecision::Route(link) => {
                    let consumed_budget = deep_link_consumes_batch_budget(&link, false);
                    if matches!(link, DeepLink::NewSession { path: None, .. }) {
                        return (None, None, consumed_budget);
                    }
                    if let Some(confirm_cwd) =
                        deep_link_requires_open_confirmation(&link, false, false)
                    {
                        return (None, Some(confirm_cwd.to_owned()), consumed_budget);
                    }
                    return (self.deep_link_to_boot_target(link), None, consumed_budget);
                }
            }
        }
    }

    /// Drains queued `vesperforge://` URLs on hot launch and routes them across windows.
    pub(super) fn drain_pending_urls(
        &mut self,
        event_loop: &ActiveEventLoop,
        initial_creation_used: bool,
    ) {
        let urls: Vec<String> = self
            .pending_urls
            .lock()
            .ok()
            .map(|mut q| q.drain(..).collect())
            .unwrap_or_default();
        if urls.is_empty() {
            return;
        }
        if self.resolved_endpoint.is_none() {
            eprintln!(
                "vf-desktop: ignored {} deep link(s) in demo mode",
                urls.len()
            );
            return;
        }

        let mut activated = false;
        let mut limiter = DeepLinkBatchLimiter::with_creation_used(initial_creation_used);

        for raw in urls {
            let link = match classify_raw_deep_link(&raw) {
                DeepLinkDispatchDecision::SilentDrop(err) => {
                    eprintln!("vf-desktop: ignored deep link: {err}");
                    continue;
                }
                DeepLinkDispatchDecision::Route(link) => {
                    if !activated {
                        macos_menu::activate_app_ignoring_other_apps();
                        activated = true;
                    }
                    link
                }
            };

            let matched = match_existing_window_for_deep_link(
                self.window_order.iter_mru(),
                |id| self.windows.get(&id).map(WindowSession::deep_link_summary),
                &link,
            );
            if !limiter.allow(&link, matched.is_some()) {
                eprintln!("vf-desktop: rate-limited deep link in batch");
                continue;
            }
            if let Some(id) = matched {
                if let Some(win) = self.windows.get_mut(&id) {
                    win.show_window(true);
                    if let DeepLink::Session {
                        ref uid,
                        ref branch,
                        ..
                    } = link
                        && win.active_branch_id_str() != Some(branch.as_str())
                    {
                        win.open_deep_link_branch(uid, branch);
                    }
                }
                self.window_order.touch(id);
                self.drain_window_cross_effects(id);
                self.sync_dock_badge();
                continue;
            }

            let known_session = match &link {
                DeepLink::OpenWorkspace { path, .. } => self.find_known_session_for_workspace(path),
                _ => None,
            };
            if let Some(confirm_cwd) =
                deep_link_requires_open_confirmation(&link, false, known_session.is_some())
            {
                let resolved_cwd = if matches!(link, DeepLink::NewSession { path: None, .. }) {
                    self.active_window_workspace_root()
                        .or_else(|| self.initial_cwd.clone())
                        .unwrap_or_else(|| ".".to_owned())
                } else {
                    confirm_cwd.to_owned()
                };
                let target_id = self
                    .active_window_id()
                    .or_else(|| self.spawn_window(event_loop, None));
                if let Some(id) = target_id {
                    if let Some(win) = self.windows.get_mut(&id) {
                        win.show_window(true);
                        win.arm_deep_link_confirm(resolved_cwd);
                    }
                    self.window_order.touch(id);
                    self.drain_window_cross_effects(id);
                    self.sync_dock_badge();
                }
                continue;
            }

            if let Some(uid) = known_session {
                if link.requests_new_window() || self.windows.is_empty() {
                    let _ = self.spawn_window(
                        event_loop,
                        Some(BootTarget::Branch {
                            session: uid,
                            branch: "main".to_owned(),
                        }),
                    );
                } else if let Some(active_id) = self.active_window_id() {
                    if let Some(win) = self.windows.get_mut(&active_id) {
                        win.show_window(true);
                        win.open_deep_link_branch(&uid, "main");
                    }
                    self.window_order.touch(active_id);
                    self.drain_window_cross_effects(active_id);
                    self.sync_dock_badge();
                }
                continue;
            }

            if link.requests_new_window() || self.windows.is_empty() {
                if let Some(target) = self.deep_link_to_boot_target(link) {
                    let _ = self.spawn_window(event_loop, Some(target));
                }
                continue;
            }

            let Some(active_id) = self.active_window_id() else {
                continue;
            };
            if let Some(win) = self.windows.get_mut(&active_id) {
                win.show_window(true);
                match link {
                    DeepLink::Session { uid, branch, .. } => {
                        win.open_deep_link_branch(&uid, &branch);
                    }
                    DeepLink::Team { team_id, .. } => {
                        win.open_deep_link_team(team_id);
                    }
                    DeepLink::OpenWorkspace { .. } | DeepLink::NewSession { .. } => {}
                }
            }
            self.window_order.touch(active_id);
            self.drain_window_cross_effects(active_id);
            self.sync_dock_badge();
        }
    }
}
