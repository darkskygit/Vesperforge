use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_core_foundation::CGSize;
use objc2_core_graphics::{CGColorSpace, kCGColorSpaceSRGB};
use objc2_metal::MTLPixelFormat;
use objc2_quartz_core::{CAMetalLayer, CATransaction};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use serde_json::json;
use vf_gpui::input::{CursorKind, HitRegion, hit_test};
use vf_gpui::scene::DrawCommand;
use vf_gpui::theme::ThemeMode;
use vf_web::app::{RenderedAppFrame, UiEvent, VfWebApp};
use vf_web::state::{ClientIntent, InputModality, ToastMessage, ToastTone};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalPosition, LogicalSize, PhysicalSize};
use winit::event::{ElementState, Ime, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{Key, ModifiersState, NamedKey};
use winit::window::{CursorIcon, Theme, Window, WindowId};

use crate::clipboard::{self, ClipboardContent};
use crate::core_text::CoreTextMeasurer;
use crate::endpoint::{DEFAULT_TOKEN_ENV, EndpointConfig, resolve_or_spawn_endpoint};
use crate::file_drop::{self, DropAction};
use crate::headless::HeadlessSurface;
use crate::image_io;
use crate::ime::{AnchorOverlay, ImeHostOp, KeyMods, TextInputHost};
use crate::keychain;
use crate::live_transport::{
    HostEffect, LiveTransport, MAX_BLOB_BYTES, PendingUploadFile, TransportEvent,
};
use crate::macos_menu::{self, DesktopAction, EditAction, MenuHandle, ShortcutDedup};
use crate::notifications;
use crate::renderer::MetalRenderer;
use crate::storage::ui_state_path_for_data_dir;
use crate::transport::{IntentSink, NoopIntentSink};

/// Custom user events that wake the winit runloop without polling timers.
#[derive(Debug)]
enum DesktopEvent {
    Transport(TransportEvent),
    MenuAction(DesktopAction),
}

enum ActiveTransport {
    Offline(NoopIntentSink),
    Live(LiveTransport),
}

impl ActiveTransport {
    fn execute(&mut self, app: &mut VfWebApp, intents: Vec<vf_web::state::ClientIntent>) {
        match self {
            Self::Offline(sink) => sink.execute(app, intents),
            Self::Live(live) => live.execute(app, intents),
        }
    }

    fn boot_if_live(&mut self, app: &mut VfWebApp) {
        if let Self::Live(live) = self {
            live.boot(app, None);
        }
    }

    fn handle_event(&mut self, app: &mut VfWebApp, event: TransportEvent) -> bool {
        match self {
            Self::Offline(_) => false,
            Self::Live(live) => live.handle_event(app, event),
        }
    }

    fn poll_turn_detail(&mut self, app: &mut VfWebApp) {
        if let Self::Live(live) = self {
            live.poll_turn_detail(app);
        }
    }

    fn save_window_size(&mut self, width: u32, height: u32) {
        if let Self::Live(live) = self {
            live.save_window_size(width, height);
        }
    }

    fn save_font_scale(&mut self, scale: f32) {
        if let Self::Live(live) = self {
            live.save_font_scale(scale);
        }
    }

    fn ui_state(&self) -> Option<&crate::storage::DesktopUiState> {
        match self {
            Self::Offline(_) => None,
            Self::Live(live) => Some(live.ui_state()),
        }
    }

    fn base_url(&self) -> Option<&str> {
        match self {
            Self::Offline(_) => None,
            Self::Live(live) => Some(live.base_url()),
        }
    }

    fn flush_drafts(&mut self, app: &mut VfWebApp, force: bool) {
        if let Self::Live(live) = self {
            live.flush_drafts(app, force);
        }
    }

    fn flush_and_shutdown(&mut self, app: &mut VfWebApp) {
        if let Self::Live(live) = self {
            live.flush_drafts(app, true);
            live.shutdown();
        }
    }

    fn set_bearer_token(&mut self, app: &mut VfWebApp, token: Option<String>) {
        if let Self::Live(live) = self {
            live.set_bearer_token(app, token);
        }
    }

    fn take_host_effects(&mut self) -> Vec<HostEffect> {
        match self {
            Self::Offline(_) => Vec::new(),
            Self::Live(live) => live.take_host_effects(),
        }
    }

    fn attach_files(&mut self, app: &mut VfWebApp, files: Vec<PendingUploadFile>, is_paste: bool) {
        if let Self::Live(live) = self {
            live.attach_files(app, files, is_paste);
        }
    }

    fn request_scene_images(&mut self, needed: &[(String, bool)]) {
        if let Self::Live(live) = self {
            live.request_scene_images(needed);
        }
    }

    fn remove_pending_upload(&mut self, id: &str) {
        if let Self::Live(live) = self {
            live.remove_pending_upload(id);
        }
    }

    fn evict_loaded_image(&mut self, hash: &str) {
        if let Self::Live(live) = self {
            live.evict_loaded_image(hash);
        }
    }

    fn is_local_preview(&self, hash: &str) -> bool {
        match self {
            Self::Offline(_) => false,
            Self::Live(live) => live.is_local_preview(hash),
        }
    }

    fn has_loaded_image(&self, hash: &str, full: bool) -> bool {
        match self {
            Self::Offline(_) => false,
            Self::Live(live) => live.has_loaded_image(hash, full),
        }
    }
}

/// Next runloop scheduling action derived from `RenderedAppFrame.next_timer_ms`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleAction {
    Wait,
    WaitUntilMs(u64),
}

/// Deterministic event-loop schedule that suspends the thread completely when idle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameSchedule {
    pub action: ScheduleAction,
    pub redraw_requested: bool,
}

impl FrameSchedule {
    /// Plans the next event-loop wait policy from the frame's requested timer.
    pub fn plan(next_timer_ms: Option<u64>) -> Self {
        match next_timer_ms {
            None => Self {
                action: ScheduleAction::Wait,
                redraw_requested: false,
            },
            Some(ms) => Self {
                action: ScheduleAction::WaitUntilMs(ms.max(1)),
                redraw_requested: false,
            },
        }
    }

    /// Plans the event-loop wait policy while forcing idle `Wait` whenever the window is hidden.
    pub fn plan_for_visibility(window_visible: bool, next_timer_ms: Option<u64>) -> Self {
        if !window_visible {
            Self {
                action: ScheduleAction::Wait,
                redraw_requested: false,
            }
        } else {
            Self::plan(next_timer_ms)
        }
    }
}

/// Returns `Some(hidden)` only when the effective hidden state changes so `UiEvent::Visibility`
/// is emitted idempotently without clobbering away marks or issuing duplicate refreshes.
pub fn next_app_visibility_event(
    window_visible: bool,
    window_focused: bool,
    prev_hidden: bool,
) -> Option<bool> {
    let hidden = !window_visible || !window_focused;
    (hidden != prev_hidden).then_some(hidden)
}

/// Maps all five `CursorKind` variants to native `winit` cursor icons.
pub fn cursor_icon(kind: CursorKind) -> CursorIcon {
    match kind {
        CursorKind::Default => CursorIcon::Default,
        CursorKind::Pointer => CursorIcon::Pointer,
        CursorKind::Text => CursorIcon::Text,
        CursorKind::ColResize => CursorIcon::ColResize,
        CursorKind::RowResize => CursorIcon::RowResize,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ThemeSelection {
    Light,
    Dark,
    System,
}

struct WindowConfig {
    demo: Option<String>,
    connect: Option<String>,
    data_dir: Option<PathBuf>,
    token_env: String,
    theme: ThemeSelection,
    theme_explicit: bool,
    width: u32,
    height: u32,
    size_explicit: bool,
}

fn parse_size(raw: &str) -> Result<(u32, u32), String> {
    let (w, h) = raw
        .split_once('x')
        .ok_or_else(|| format!("bad --size {raw}"))?;
    let w: u32 = w.parse().map_err(|_| format!("bad width {w}"))?;
    let h: u32 = h.parse().map_err(|_| format!("bad height {h}"))?;
    if w == 0 || h == 0 {
        return Err(format!("size must be non-zero: {raw}"));
    }
    Ok((w, h))
}

fn parse_window_config(args: &[String]) -> Result<WindowConfig, String> {
    let mut cfg = WindowConfig {
        demo: None,
        connect: None,
        data_dir: None,
        token_env: DEFAULT_TOKEN_ENV.to_owned(),
        theme: ThemeSelection::System,
        theme_explicit: false,
        width: 1440,
        height: 900,
        size_explicit: false,
    };
    let mut i = 0usize;
    while i < args.len() {
        match args.get(i).map(String::as_str) {
            Some("--demo") => {
                i += 1;
                let scene = args
                    .get(i)
                    .ok_or_else(|| "missing scene name after --demo".to_owned())?;
                cfg.demo = Some(scene.clone());
            }
            Some("--connect") => {
                i += 1;
                let url = args
                    .get(i)
                    .ok_or_else(|| "missing URL after --connect".to_owned())?;
                cfg.connect = Some(crate::endpoint::validate_connect_url(url)?);
            }
            Some("--data-dir") => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| "missing path after --data-dir".to_owned())?;
                cfg.data_dir = Some(PathBuf::from(raw));
            }
            Some("--token-env") => {
                i += 1;
                let var = args
                    .get(i)
                    .ok_or_else(|| "missing env var name after --token-env".to_owned())?;
                if var.is_empty() {
                    return Err("--token-env requires a non-empty variable name".to_owned());
                }
                cfg.token_env = var.clone();
            }
            Some("--token") => {
                return Err("plaintext --token is not supported, use --token-env <VAR>".to_owned());
            }
            Some("--theme") => {
                i += 1;
                cfg.theme_explicit = true;
                cfg.theme = match args.get(i).map(String::as_str) {
                    Some("light") => ThemeSelection::Light,
                    Some("dark") => ThemeSelection::Dark,
                    Some("system") => ThemeSelection::System,
                    other => {
                        return Err(format!("bad --theme {}", other.unwrap_or("<missing>")));
                    }
                };
            }
            Some("--size") => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| "missing WxH after --size".to_owned())?;
                let (w, h) = parse_size(raw)?;
                cfg.width = w;
                cfg.height = h;
                cfg.size_explicit = true;
            }
            Some(other) => return Err(format!("unknown argument: {other}")),
            None => {}
        }
        i += 1;
    }
    #[cfg(not(feature = "visual-fixture"))]
    if cfg.demo.is_some() {
        return Err("--demo requires the visual-fixture feature".to_owned());
    }
    Ok(cfg)
}

/// Launches the native 120Hz `CAMetalLayer` desktop window for either a demo scene or live harness.
pub fn run_window_cli(args: &[String]) -> Result<(), String> {
    let cfg = parse_window_config(args)?;
    let event_loop = EventLoop::<DesktopEvent>::with_user_event()
        .build()
        .map_err(|e| format!("event loop failed: {e}"))?;
    let proxy = event_loop.create_proxy();
    let mut handler = DesktopApp::new(cfg, proxy)?;
    event_loop
        .run_app(&mut handler)
        .map_err(|e| format!("event loop error: {e}"))?;
    if let Some(err) = handler.fatal_error {
        return Err(err);
    }
    Ok(())
}

struct ClickTracker {
    last_time: Option<Instant>,
    last_pos: (f32, f32),
    count: u8,
}

impl ClickTracker {
    fn new() -> Self {
        Self {
            last_time: None,
            last_pos: (0.0, 0.0),
            count: 0,
        }
    }

    fn register(&mut self, x: f32, y: f32) -> u8 {
        let now = Instant::now();
        let near = self.last_time.is_some_and(|t| {
            let dx = x - self.last_pos.0;
            let dy = y - self.last_pos.1;
            now.duration_since(t) <= Duration::from_millis(350) && (dx * dx + dy * dy) <= 36.0
        });
        self.count = if near { (self.count % 3) + 1 } else { 1 };
        self.last_time = Some(now);
        self.last_pos = (x, y);
        self.count
    }
}

struct DesktopApp {
    cfg: WindowConfig,
    proxy: EventLoopProxy<DesktopEvent>,
    window: Option<Arc<Window>>,
    layer: Option<Retained<CAMetalLayer>>,
    _menu_handle: Option<MenuHandle>,
    renderer: MetalRenderer,
    measurer: Rc<CoreTextMeasurer>,
    app: VfWebApp,
    transport: ActiveTransport,
    dark: bool,
    font_scale: f32,
    window_visible: bool,
    window_focused: bool,
    app_hidden: bool,
    notify_when_away: bool,
    last_dock_badge: Option<String>,
    shortcut_dedup: ShortcutDedup,
    start_instant: Instant,
    base_now_ms: u64,
    base_wall_ms: Option<u64>,
    has_presented: bool,
    cursor: (f32, f32),
    last_cursor_kind: CursorKind,
    last_scene_cursor: CursorKind,
    last_hit_regions: Vec<HitRegion>,
    modifiers: ModifiersState,
    clicks: ClickTracker,
    native_input: bool,
    input_host: TextInputHost,
    pending_dropped_files: Vec<PathBuf>,
    dirty: bool,
    next_deadline: Option<Instant>,
    fatal_error: Option<String>,
}

impl DesktopApp {
    fn new(mut cfg: WindowConfig, proxy: EventLoopProxy<DesktopEvent>) -> Result<Self, String> {
        let renderer = MetalRenderer::new()?;
        let measurer = Rc::new(CoreTextMeasurer::new());
        let transport = if cfg.demo.is_some() {
            ActiveTransport::Offline(NoopIntentSink)
        } else {
            let endpoint_cfg = EndpointConfig {
                connect: cfg.connect.clone(),
                data_dir: cfg.data_dir.clone(),
                token_env: cfg.token_env.clone(),
            };
            let resolved = resolve_or_spawn_endpoint(&endpoint_cfg)?;
            let transport_proxy = proxy.clone();
            let notify = Arc::new(move |ev: TransportEvent| {
                let _ = transport_proxy.send_event(DesktopEvent::Transport(ev));
            });
            ActiveTransport::Live(LiveTransport::new(
                resolved.base_url,
                resolved.bearer_token,
                ui_state_path_for_data_dir(cfg.data_dir.as_deref()),
                notify,
            ))
        };
        let mut saved_font_scale = 1.0f32;
        let mut saved_notify_away = false;
        if let Some(saved) = transport.ui_state() {
            if !cfg.theme_explicit
                && let Some(pref) = saved.theme_preference.as_deref()
            {
                cfg.theme = match pref {
                    "light" => ThemeSelection::Light,
                    "dark" => ThemeSelection::Dark,
                    _ => ThemeSelection::System,
                };
            }
            if !cfg.size_explicit
                && let Some((w, h)) = saved.window_size
                && w > 0
                && h > 0
            {
                cfg.width = w;
                cfg.height = h;
            }
            if let Some(scale) = saved.font_scale {
                saved_font_scale = scale;
            }
            saved_notify_away = saved.notify_when_away;
        }
        let dark = matches!(cfg.theme, ThemeSelection::Dark);
        let mode = if dark {
            ThemeMode::Dark
        } else {
            ThemeMode::Light
        };
        let mut app = VfWebApp::new(mode, false);
        let font_scale = app.set_font_scale(saved_font_scale);
        let measurer_dyn: Rc<dyn vf_gpui::text::TextMeasurer> = measurer.clone();
        app.measurer.set_backend(measurer_dyn);
        app.set_input_modality(InputModality {
            coarse_pointer: false,
            can_hover: true,
        });
        let native_input = cfg.demo.is_none();
        app.set_native_text_input(native_input);
        Ok(Self {
            cfg,
            proxy,
            window: None,
            layer: None,
            _menu_handle: None,
            renderer,
            measurer,
            app,
            transport,
            dark,
            font_scale,
            window_visible: true,
            window_focused: true,
            app_hidden: false,
            notify_when_away: saved_notify_away,
            last_dock_badge: None,
            shortcut_dedup: ShortcutDedup::default(),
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
            fatal_error: None,
        })
    }

    fn now_ms(&self) -> u64 {
        self.base_now_ms
            .saturating_add(self.start_instant.elapsed().as_millis() as u64)
    }

    fn execute_intents(&mut self, intents: Vec<ClientIntent>) {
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

    fn dispatch_ui_events(&mut self, events: Vec<UiEvent>) {
        for ev in events {
            if let UiEvent::ComposerAttachmentRemoved { ref id } = ev {
                self.transport.remove_pending_upload(id);
            }
            let intents = self.app.dispatch_ui_event(ev);
            self.execute_intents(intents);
        }
    }

    fn push_toast(&mut self, text: &str, tone: ToastTone) {
        self.app.state.toast_action = None;
        self.app.state.toast = Some(ToastMessage {
            text: text.to_owned(),
            tone,
        });
        self.dirty = true;
    }

    fn drain_host_effects(&mut self) {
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
                            self.transport.set_bearer_token(&mut self.app, Some(token));
                            self.dirty = true;
                        }
                    }
                    HostEffect::ClearBearerToken { base_url } => {
                        keychain::delete_bearer_token(&base_url);
                    }
                    HostEffect::SetNotifyAway { enabled } => {
                        self.notify_when_away = enabled;
                        if enabled {
                            let _ = notifications::request_authorization();
                        }
                    }
                    HostEffect::NotifyAway { title } => {
                        if self.notify_when_away && !self.window_focused {
                            let _ = notifications::post_away_notification(&title);
                        }
                    }
                }
            }
        }
    }

    fn attach_local_paths(&mut self, paths: Vec<PathBuf>, is_paste: bool) {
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

    fn handle_paste(&mut self) {
        match clipboard::read_clipboard() {
            ClipboardContent::Files(paths) => self.attach_local_paths(paths, true),
            ClipboardContent::ImagePng { bytes, file_name } => {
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

    fn process_dropped_files(&mut self) {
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

    fn request_missing_scene_images(&mut self, frame: &RenderedAppFrame, dpr: f32) {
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

    fn apply_ime_ops(&mut self) {
        let ops = self.input_host.take_ime_ops();
        let Some(w) = &self.window else {
            return;
        };
        for op in ops {
            match op {
                ImeHostOp::SetImeAllowed(on) => w.set_ime_allowed(on),
                ImeHostOp::ResetIme => {
                    w.set_ime_allowed(false);
                    w.set_ime_allowed(true);
                }
                ImeHostOp::SetImeCursorArea { x, y, w: cw, h } => {
                    w.set_ime_cursor_area(LogicalPosition::new(x, y), LogicalSize::new(cw, h));
                }
            }
        }
    }

    fn active_session_branch(&self) -> (String, String) {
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

    fn active_draft_key(&self) -> (String, String) {
        if let Some(team) = &self.app.team {
            (format!("team:{}", team.snapshot.team), "main".to_owned())
        } else {
            self.active_session_branch()
        }
    }

    fn open_surface_in_browser(&self, entrypoint: &str) {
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

    fn sync_clocks(&mut self) {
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

    fn init_demo_if_requested(
        &mut self,
        logical_w: f32,
        logical_h: f32,
        dpr: f32,
    ) -> Result<(), String> {
        #[cfg(feature = "visual-fixture")]
        if let Some(scene) = self.cfg.demo.clone() {
            let team = scene == "team"
                || scene.starts_with("team-")
                || matches!(
                    scene.as_str(),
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
            self.app.load_demo_state(&scene);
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
            let _ = (logical_w, logical_h, dpr);
        }
        Ok(())
    }

    fn configure_layer_size(&self, size: PhysicalSize<u32>, dpr: f64) {
        if let Some(layer) = &self.layer {
            layer.setDrawableSize(CGSize::new(
                f64::from(size.width.max(1)),
                f64::from(size.height.max(1)),
            ));
            layer.setContentsScale(dpr.max(1.0));
        }
    }

    fn render_now(&mut self, sync_transaction: bool) {
        if !self.window_visible {
            return;
        }
        let (Some(window), Some(layer)) = (self.window.clone(), self.layer.clone()) else {
            return;
        };
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        let dpr = window.scale_factor().max(1.0) as f32;
        let logical_w = (size.width as f32 / dpr).max(1.0);
        let logical_h = (size.height as f32 / dpr).max(1.0);
        self.sync_clocks();
        let now = self.now_ms();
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
        self.sync_dock_badge();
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
            return;
        }
        let anchors = if self.native_input {
            self.input_host.build_overlay(&*self.measurer, self.dark)
        } else {
            AnchorOverlay::default()
        };

        if sync_transaction {
            CATransaction::begin();
            CATransaction::setDisableActions(true);
            layer.setPresentsWithTransaction(true);
        }
        let drawable = layer.nextDrawable();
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
                Err(err) => self.fatal_error = Some(err),
            }
        }
        if sync_transaction {
            CATransaction::commit();
            layer.setPresentsWithTransaction(false);
        }
    }

    fn apply_theme(&mut self, theme: Theme) {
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

    fn update_cursor(&mut self, x: f32, y: f32) {
        let kind = self
            .native_input
            .then(|| self.input_host.cursor_at(x, y))
            .flatten()
            .or_else(|| hit_test(&self.last_hit_regions, x, y).map(|r| r.cursor))
            .unwrap_or(self.last_scene_cursor);
        if kind != self.last_cursor_kind {
            self.last_cursor_kind = kind;
            if let Some(window) = &self.window {
                window.set_cursor(cursor_icon(kind));
            }
        }
    }

    fn sync_dock_badge(&mut self) {
        let badge = notifications::dock_badge_for_app(&self.app, self.window_focused);
        if badge != self.last_dock_badge {
            notifications::set_dock_badge(badge.as_deref());
            self.last_dock_badge = badge;
        }
    }

    fn sync_app_visibility(&mut self) {
        if let Some(hidden) =
            next_app_visibility_event(self.window_visible, self.window_focused, self.app_hidden)
        {
            self.app_hidden = hidden;
            let vis_intents = self.app.dispatch_ui_event(UiEvent::Visibility { hidden });
            self.execute_intents(vis_intents);
        }
    }

    fn hide_window(&mut self) {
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
        if let Some(window) = &self.window {
            window.set_visible(false);
        }
        self.sync_dock_badge();
    }

    fn show_window(&mut self, unminimize: bool) {
        self.window_visible = true;
        self.window_focused = true;
        if let Some(window) = &self.window {
            if unminimize {
                window.set_minimized(false);
            }
            window.set_visible(true);
            window.focus_window();
        }
        self.sync_app_visibility();
        if self.native_input {
            let evs = self.input_host.set_window_focused(true, self.now_ms());
            self.dispatch_ui_events(evs);
            self.apply_ime_ops();
        }
        self.has_presented = false;
        self.sync_dock_badge();
        self.dirty = true;
    }

    fn apply_font_scale(&mut self, applied: f32) {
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

    fn execute_desktop_action(
        &mut self,
        event_loop: &ActiveEventLoop,
        action: DesktopAction,
        is_repeat: bool,
    ) {
        if action != DesktopAction::Quit && self.input_host.is_composing() {
            return;
        }
        let now_inst = Instant::now();
        if self.shortcut_dedup.should_skip(action, now_inst, is_repeat) {
            return;
        }
        self.shortcut_dedup.record(action, now_inst);

        if !self.window_visible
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
            self.show_window(true);
        }

        let (sid, bid) = self.active_session_branch();
        let in_tree_search =
            self.native_input && self.input_host.active_ephemeral_purpose() == Some("tree-search");
        let out = macos_menu::route_desktop_action(
            &mut self.app,
            action,
            in_tree_search,
            self.font_scale,
            &sid,
            &bid,
        );
        if out.quit_app {
            self.transport.flush_and_shutdown(&mut self.app);
            notifications::set_dock_badge(None);
            self.last_dock_badge = None;
            event_loop.exit();
            return;
        }
        if out.close_window {
            self.hide_window();
            return;
        }
        if out.show_window {
            self.show_window(true);
            return;
        }
        if out.app_did_become_active {
            if !self.window_visible {
                self.show_window(false);
            }
            return;
        }
        if !out.intents.is_empty() {
            self.execute_intents(out.intents);
        }
        if !out.ui_events.is_empty() {
            self.dispatch_ui_events(out.ui_events);
        }
        if out.focus_composer {
            if self.native_input {
                let evs = self.input_host.focus_composer(false, self.now_ms());
                self.dispatch_ui_events(evs);
                self.apply_ime_ops();
            } else {
                self.execute_intents(vec![ClientIntent::FocusComposer]);
            }
        }
        if let Some(applied) = out.font_scale_changed {
            self.apply_font_scale(applied);
        }
        if let Some(edit) = out.edit_action
            && !self.input_host.is_composing()
        {
            let now = self.now_ms();
            match edit {
                EditAction::Undo => {
                    let (handled, intents) = self.app.route_key_down_with_repeat(
                        true,
                        false,
                        false,
                        false,
                        "z".to_owned(),
                        false,
                        &sid,
                        &bid,
                    );
                    if handled {
                        self.execute_intents(intents);
                    } else if self.native_input && self.input_host.has_active_input() {
                        let evs = self.input_host.undo_active(now);
                        self.dispatch_ui_events(evs);
                        self.apply_ime_ops();
                    }
                }
                EditAction::Redo => {
                    if self.native_input && self.input_host.has_active_input() {
                        let evs = self.input_host.redo_active(now);
                        self.dispatch_ui_events(evs);
                        self.apply_ime_ops();
                    }
                }
                EditAction::Cut => {
                    if self.native_input
                        && let Some((selected, evs)) = self.input_host.cut_active_selection(now)
                    {
                        let _ = clipboard::write_clipboard_text(&selected);
                        self.dispatch_ui_events(evs);
                        self.apply_ime_ops();
                    }
                }
                EditAction::Copy => {
                    if self.native_input
                        && let Some(selected) = self.input_host.copy_active_selection()
                    {
                        let _ = clipboard::write_clipboard_text(&selected);
                    } else {
                        let canvas_sel = self.app.selected_text();
                        if !canvas_sel.is_empty() {
                            let _ = clipboard::write_clipboard_text(&canvas_sel);
                        }
                    }
                }
                EditAction::Paste => {
                    self.handle_paste();
                }
                EditAction::SelectAll => {
                    if self.native_input && self.input_host.has_active_input() {
                        self.input_host.select_all_active(now);
                    }
                }
            }
        }
        self.dirty = true;
    }
}

fn percent_encode(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            let _ = std::fmt::Write::write_fmt(&mut out, format_args!("%{b:02X}"));
        }
    }
    out
}

fn map_key_name(key: &Key) -> Option<String> {
    match key {
        Key::Named(named) => Some(
            match named {
                NamedKey::Enter => "Enter",
                NamedKey::Escape => "Escape",
                NamedKey::Backspace => "Backspace",
                NamedKey::Tab => "Tab",
                NamedKey::Space => " ",
                NamedKey::ArrowUp => "ArrowUp",
                NamedKey::ArrowDown => "ArrowDown",
                NamedKey::ArrowLeft => "ArrowLeft",
                NamedKey::ArrowRight => "ArrowRight",
                NamedKey::Home => "Home",
                NamedKey::End => "End",
                NamedKey::PageUp => "PageUp",
                NamedKey::PageDown => "PageDown",
                NamedKey::Delete => "Delete",
                _ => return None,
            }
            .to_owned(),
        ),
        Key::Character(s) => Some(s.to_string()),
        _ => None,
    }
}

impl ApplicationHandler<DesktopEvent> for DesktopApp {
    fn user_event(&mut self, event_loop: &ActiveEventLoop, event: DesktopEvent) {
        match event {
            DesktopEvent::Transport(ev) => {
                if self.transport.handle_event(&mut self.app, ev) {
                    self.dirty = true;
                }
                let frame_intents = self.app.take_frame_intents();
                if !frame_intents.is_empty() {
                    self.execute_intents(frame_intents);
                }
                self.drain_host_effects();
                self.sync_dock_badge();
            }
            DesktopEvent::MenuAction(action) => {
                self.execute_desktop_action(event_loop, action, false);
            }
        }
    }

    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            if !self.window_visible {
                self.show_window(true);
            }
            return;
        }
        let mut attrs = Window::default_attributes()
            .with_title("Vesperforge")
            .with_inner_size(LogicalSize::new(
                f64::from(self.cfg.width),
                f64::from(self.cfg.height),
            ));
        attrs = match self.cfg.theme {
            ThemeSelection::Light => attrs.with_theme(Some(Theme::Light)),
            ThemeSelection::Dark => attrs.with_theme(Some(Theme::Dark)),
            ThemeSelection::System => attrs,
        };
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(err) => {
                self.fatal_error = Some(format!("window creation failed: {err}"));
                event_loop.exit();
                return;
            }
        };
        if self.cfg.theme == ThemeSelection::System
            && let Some(sys_theme) = window.theme()
        {
            self.apply_theme(sys_theme);
        }

        let layer = CAMetalLayer::new();
        layer.setDevice(Some(&self.renderer.ctx.device));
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

        let logical_w = (phys.width as f64 / dpr).max(1.0) as f32;
        let logical_h = (phys.height as f64 / dpr).max(1.0) as f32;
        if let Err(err) = self.init_demo_if_requested(logical_w, logical_h, dpr as f32) {
            self.fatal_error = Some(err);
            event_loop.exit();
            return;
        }
        if self._menu_handle.is_none() {
            let menu_proxy = self.proxy.clone();
            self._menu_handle = Some(macos_menu::install_main_menu(Arc::new(move |action| {
                let _ = menu_proxy.send_event(DesktopEvent::MenuAction(action));
            })));
            if self.notify_when_away {
                let _ = notifications::request_authorization();
            }
        }
        self.window = Some(window);
        self.layer = Some(layer);
        self.transport.boot_if_live(&mut self.app);
        self.dirty = true;
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let dpr = self
            .window
            .as_ref()
            .map_or(1.0, |w| w.scale_factor().max(1.0) as f32);
        match event {
            WindowEvent::CloseRequested => {
                self.hide_window();
            }
            WindowEvent::Resized(new_size) => {
                self.configure_layer_size(new_size, f64::from(dpr));
                let logical_w = (new_size.width as f32 / dpr).round().max(1.0) as u32;
                let logical_h = (new_size.height as f32 / dpr).round().max(1.0) as u32;
                self.transport.save_window_size(logical_w, logical_h);
                self.renderer.invalidate_content_cache();
                self.has_presented = false;
                self.render_now(true);
                self.dirty = false;
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                if let Some(window) = &self.window {
                    self.configure_layer_size(window.inner_size(), scale_factor);
                }
                self.renderer.invalidate_content_cache();
                self.has_presented = false;
                self.render_now(true);
                self.dirty = false;
            }
            WindowEvent::ThemeChanged(theme) => {
                if self.cfg.theme == ThemeSelection::System {
                    self.apply_theme(theme);
                }
            }
            WindowEvent::Focused(focused) => {
                if focused && !self.window_visible {
                    self.window_visible = true;
                    self.has_presented = false;
                }
                self.window_focused = focused;
                self.sync_app_visibility();
                if self.native_input {
                    let evs = self.input_host.set_window_focused(focused, self.now_ms());
                    self.dispatch_ui_events(evs);
                    self.apply_ime_ops();
                }
                self.sync_dock_badge();
                if self.window_visible {
                    self.dirty = true;
                }
            }
            WindowEvent::Ime(ime) if self.native_input => {
                let now = self.now_ms();
                let evs = match ime {
                    Ime::Preedit(raw, clause) => {
                        self.input_host.handle_ime_preedit(raw, clause, now)
                    }
                    Ime::Commit(text) => self.input_host.handle_ime_commit(text, now),
                    Ime::Enabled | Ime::Disabled => Vec::new(),
                };
                if !evs.is_empty() {
                    self.dispatch_ui_events(evs);
                    self.dirty = true;
                } else if self.input_host.is_visual_dirty() {
                    self.dirty = true;
                }
                self.apply_ime_ops();
            }
            WindowEvent::CursorMoved { position, .. } => {
                let x = position.x as f32 / dpr;
                let y = position.y as f32 / dpr;
                self.cursor = (x, y);
                if self.native_input && self.input_host.handle_pointer_move(x, y, &*self.measurer) {
                    self.dirty = true;
                    return;
                }
                let intents = self.app.dispatch_ui_event(UiEvent::PointerMove { x, y });
                self.execute_intents(intents);
                self.update_cursor(x, y);
                self.dirty = true;
            }
            WindowEvent::CursorLeft { .. } => {
                let intents = self.app.dispatch_ui_event(UiEvent::PointerLeave);
                self.execute_intents(intents);
                self.dirty = true;
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let (x, y) = self.cursor;
                if self.native_input
                    && button == MouseButton::Left
                    && state == ElementState::Released
                {
                    self.input_host.handle_pointer_up();
                }
                let intents = match (state, button) {
                    (ElementState::Pressed, MouseButton::Right) => self
                        .app
                        .dispatch_ui_event(UiEvent::ContextMenu { x, y, touch: false }),
                    (ElementState::Pressed, btn) => {
                        let clicks = self.clicks.register(x, y);
                        let shift = self.modifiers.shift_key();
                        if self.native_input && btn == MouseButton::Left {
                            let outcome = self.input_host.handle_pointer_down(
                                x,
                                y,
                                clicks,
                                shift,
                                &*self.measurer,
                                self.now_ms(),
                            );
                            self.dispatch_ui_events(outcome.ui_events);
                            self.apply_ime_ops();
                            if let Some(ep) = outcome.open_surface {
                                self.open_surface_in_browser(&ep);
                            }
                            if outcome.consumed {
                                self.dirty = true;
                                return;
                            }
                        }
                        let button_id = match btn {
                            MouseButton::Left => 0,
                            MouseButton::Middle => 1,
                            MouseButton::Right => 2,
                            _ => 0,
                        };
                        self.app.dispatch_ui_event(UiEvent::PointerDown {
                            x,
                            y,
                            clicks,
                            shift,
                            button: button_id,
                            touch: false,
                        })
                    }
                    (ElementState::Released, _) => {
                        self.app.dispatch_ui_event(UiEvent::PointerUp { x, y })
                    }
                };
                self.execute_intents(intents);
                self.dirty = true;
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let (x, y) = self.cursor;
                let (dx, dy, mode) = match delta {
                    MouseScrollDelta::PixelDelta(pos) => {
                        (-pos.x as f32 / dpr, -pos.y as f32 / dpr, 0u8)
                    }
                    MouseScrollDelta::LineDelta(lx, ly) => (-lx, -ly, 1u8),
                };
                if self.native_input
                    && self.input_host.handle_wheel(
                        x,
                        y,
                        if mode == 1 { dy * 24.0 } else { dy },
                        &*self.measurer,
                    )
                {
                    self.dirty = true;
                    return;
                }
                let intents = self.app.dispatch_ui_event(UiEvent::Wheel {
                    x,
                    y,
                    delta_x: dx,
                    delta_y: dy,
                    delta_mode: mode,
                });
                self.execute_intents(intents);
                self.dirty = true;
            }
            WindowEvent::ModifiersChanged(new_mods) => {
                self.modifiers = new_mods.state();
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed {
                    let key_name = map_key_name(&event.logical_key);
                    let text = event.text.as_deref();
                    if key_name.is_none() && text.is_none() {
                        return;
                    }
                    let (sid, bid) = self.active_session_branch();
                    if !self.input_host.is_composing()
                        && let Some(key) = key_name.as_deref()
                    {
                        let in_tree_search = self.native_input
                            && self.input_host.active_ephemeral_purpose() == Some("tree-search");
                        if let Some(action) = macos_menu::match_desktop_shortcut(
                            self.modifiers.super_key(),
                            self.modifiers.control_key(),
                            self.modifiers.alt_key(),
                            self.modifiers.shift_key(),
                            key,
                            in_tree_search,
                        ) {
                            self.execute_desktop_action(event_loop, action, event.repeat);
                            return;
                        }
                    }
                    if self.native_input && self.input_host.has_active_input() {
                        let now = self.now_ms();
                        let mods = KeyMods {
                            mod_primary: self.modifiers.super_key(),
                            ctrl: self.modifiers.control_key(),
                            alt: self.modifiers.alt_key(),
                            shift: self.modifiers.shift_key(),
                        };
                        let menu_open = self.app.composer_has_slash_matches()
                            || self.last_hit_regions.iter().any(|h| {
                                matches!(
                                    h.action.as_str(),
                                    "mention:select" | "mention:select_skill"
                                ) || h.id == "composer:slash_menu"
                            });
                        let has_pause = self.app.has_pending_pause_card()
                            || self
                                .app
                                .team
                                .as_ref()
                                .is_some_and(|t| t.latest_question().is_some());
                        let out = self.input_host.handle_key_down(
                            key_name.as_deref().unwrap_or(""),
                            text,
                            mods,
                            event.repeat,
                            menu_open,
                            has_pause,
                            &*self.measurer,
                            now,
                        );
                        self.dispatch_ui_events(out.ui_events);
                        if out.try_tree_undo {
                            let (handled, intents) = self.app.route_key_down_with_repeat(
                                true,
                                false,
                                false,
                                false,
                                "z".into(),
                                event.repeat,
                                &sid,
                                &bid,
                            );
                            if handled {
                                self.execute_intents(intents);
                            } else {
                                let evs = self.input_host.undo_active(now);
                                self.dispatch_ui_events(evs);
                            }
                            self.apply_ime_ops();
                            self.dirty = true;
                            return;
                        }
                        self.apply_ime_ops();
                        if out.consumed && !out.route_to_app {
                            self.dirty = true;
                            return;
                        }
                    }
                    if let Some(key_name) = key_name {
                        let (_, intents) = self.app.route_key_down_with_repeat(
                            self.modifiers.super_key(),
                            self.modifiers.control_key(),
                            self.modifiers.alt_key(),
                            self.modifiers.shift_key(),
                            key_name,
                            event.repeat,
                            &sid,
                            &bid,
                        );
                        self.execute_intents(intents);
                        self.dirty = true;
                    }
                }
            }
            WindowEvent::HoveredFile(_) => {
                let intents = self
                    .app
                    .dispatch_ui_event(UiEvent::StageDragOver { active: true });
                self.execute_intents(intents);
                self.dirty = true;
            }
            WindowEvent::HoveredFileCancelled => {
                let intents = self
                    .app
                    .dispatch_ui_event(UiEvent::StageDragOver { active: false });
                self.execute_intents(intents);
                self.dirty = true;
            }
            WindowEvent::DroppedFile(path) => {
                self.pending_dropped_files.push(path);
                self.dirty = true;
            }
            WindowEvent::RedrawRequested => {
                self.dirty = false;
                self.render_now(false);
                if self.fatal_error.is_some() {
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if !self.window_visible {
            self.dirty = false;
            self.next_deadline = None;
            event_loop.set_control_flow(ControlFlow::Wait);
            return;
        }
        if !self.pending_dropped_files.is_empty() {
            self.process_dropped_files();
        }
        if self.dirty {
            self.dirty = false;
            if let Some(window) = &self.window {
                window.request_redraw();
            }
            return;
        }
        if let Some(deadline) = self.next_deadline {
            if Instant::now() >= deadline {
                self.next_deadline = None;
                if self.native_input {
                    let now = self.now_ms();
                    let _ = self.input_host.tick_caret_blink(now);
                }
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
            } else {
                event_loop.set_control_flow(ControlFlow::WaitUntil(deadline));
            }
        } else {
            event_loop.set_control_flow(ControlFlow::Wait);
        }
    }
}

fn process_cpu_time_ms() -> f64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
    if rc != 0 {
        return 0.0;
    }
    let u = unsafe { usage.assume_init() };
    let user_ms = (u.ru_utime.tv_sec as f64) * 1000.0 + (u.ru_utime.tv_usec as f64) / 1000.0;
    let sys_ms = (u.ru_stime.tv_sec as f64) * 1000.0 + (u.ru_stime.tv_usec as f64) / 1000.0;
    user_ms + sys_ms
}

fn wait_idle_kqueue(secs: u64) -> Result<(), String> {
    let kq = unsafe { libc::kqueue() };
    if kq < 0 {
        return Err("kqueue creation failed".to_owned());
    }
    let ts = libc::timespec {
        tv_sec: secs as libc::time_t,
        tv_nsec: 0,
    };
    let rc = unsafe { libc::kevent(kq, std::ptr::null(), 0, std::ptr::null_mut(), 0, &ts) };
    unsafe {
        libc::close(kq);
    }
    if rc < 0 {
        return Err("kevent idle wait failed".to_owned());
    }
    Ok(())
}

/// Converges a static scene, renders one Metal frame, verifies `FrameSchedule::Wait`, suspends
/// for `secs` via `kqueue`, and measures `getrusage(RUSAGE_SELF)` CPU time delta.
pub fn run_check_idle_cpu(secs: u64) -> Result<(String, bool), String> {
    let mut surface = HeadlessSurface::new()?;
    let measurer_dyn: Rc<dyn vf_gpui::text::TextMeasurer> = surface.measurer.clone();
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.measurer.set_backend(measurer_dyn);
    app.set_input_modality(InputModality {
        coarse_pointer: false,
        can_hover: true,
    });
    let wall_origin: u64 = 1_735_689_600_000;
    app.set_now_ms(1000);
    app.set_local_clock_ms(wall_origin + 1000);
    #[cfg(feature = "visual-fixture")]
    app.load_demo_state("cjk-mixed-prose");
    app.set_native_text_input(false);
    let mut frame = app.render_frame(1440.0, 900.0, 2.0);
    for step in 1..=3u64 {
        let now = 1000 + step * 1000;
        app.set_now_ms(now);
        app.set_local_clock_ms(wall_origin + now);
        frame = app.render_frame(1440.0, 900.0, 2.0);
    }
    #[cfg(feature = "visual-fixture")]
    crate::headless::ensure_demo_images(&mut surface.renderer, &frame)?;
    let target = surface.ensure_target(2880, 1800)?;
    surface
        .renderer
        .render_app_frame(&frame, &surface.measurer, false, &target)?;

    let schedule = FrameSchedule::plan(frame.next_timer_ms);
    let cpu_before = process_cpu_time_ms();
    if schedule.action == ScheduleAction::Wait && !schedule.redraw_requested {
        wait_idle_kqueue(secs)?;
    }
    let cpu_after = process_cpu_time_ms();
    let cpu_ms = (cpu_after - cpu_before).max(0.0);
    let cpu_pct = (cpu_ms / (secs as f64 * 1000.0)) * 100.0;
    let pass = frame.next_timer_ms.is_none()
        && schedule.action == ScheduleAction::Wait
        && !schedule.redraw_requested
        && cpu_ms < 1.0;

    let report = json!({
        "seconds": secs,
        "next_timer_ms": frame.next_timer_ms,
        "schedule": match schedule.action {
            ScheduleAction::Wait => "wait",
            ScheduleAction::WaitUntilMs(_) => "wait_until",
        },
        "redraw_requested": schedule.redraw_requested,
        "cpu_ms": (cpu_ms * 10000.0).round() / 10000.0,
        "cpu_pct": (cpu_pct * 10000.0).round() / 10000.0,
        "pass": pass,
    });
    let pretty = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    Ok((pretty, pass))
}

fn apply_clock_offset(
    app: &mut VfWebApp,
    base_now_ms: u64,
    base_wall_ms: Option<u64>,
    elapsed_ms: u64,
    system_wall_ms: u64,
) {
    app.set_now_ms(base_now_ms.saturating_add(elapsed_ms));
    let wall = base_wall_ms.map_or(system_wall_ms, |b| b.saturating_add(elapsed_ms));
    app.set_local_clock_ms(wall);
}

#[cfg(test)]
mod tests {
    use vf_gpui::input::CursorKind;
    use winit::window::CursorIcon;

    use super::{
        FrameSchedule, ScheduleAction, cursor_icon, next_app_visibility_event, parse_window_config,
    };

    #[test]
    fn visibility_latch_prevents_duplicate_hidden_or_visible_events() {
        let mut app_hidden = false;

        // Losing focus transitions to hidden once.
        let ev1 = next_app_visibility_event(true, false, app_hidden);
        assert_eq!(ev1, Some(true));
        app_hidden = ev1.unwrap_or(app_hidden);

        // Hiding an already unfocused window does not re-emit hidden.
        assert_eq!(next_app_visibility_event(false, false, app_hidden), None);

        // Showing and focusing transitions back to visible once.
        let ev2 = next_app_visibility_event(true, true, app_hidden);
        assert_eq!(ev2, Some(false));
        app_hidden = ev2.unwrap_or(app_hidden);

        // A follow-up Focused(true) event does not re-emit visible.
        assert_eq!(next_app_visibility_event(true, true, app_hidden), None);
    }

    #[test]
    fn parse_window_config_supports_connect_data_dir_and_rejects_plaintext_token() {
        let args: Vec<String> = [
            "--connect",
            "http://127.0.0.1:7878/",
            "--data-dir",
            "/tmp/vf-data",
            "--token-env",
            "CUSTOM_TOKEN",
            "--theme",
            "dark",
        ]
        .into_iter()
        .map(ToOwned::to_owned)
        .collect();
        let Ok(cfg) = parse_window_config(&args) else {
            panic!("valid window config should parse");
        };
        assert_eq!(cfg.connect.as_deref(), Some("http://127.0.0.1:7878"));
        assert_eq!(
            cfg.data_dir.as_deref(),
            Some(std::path::Path::new("/tmp/vf-data"))
        );
        assert_eq!(cfg.token_env, "CUSTOM_TOKEN");

        let bad: Vec<String> = ["--token", "secret"]
            .into_iter()
            .map(ToOwned::to_owned)
            .collect();
        assert!(parse_window_config(&bad).is_err());
    }

    #[test]
    fn frame_schedule_waits_when_idle_and_sets_timer_when_animating() {
        assert_eq!(
            FrameSchedule::plan(None),
            FrameSchedule {
                action: ScheduleAction::Wait,
                redraw_requested: false,
            }
        );
        assert_eq!(
            FrameSchedule::plan(Some(16)),
            FrameSchedule {
                action: ScheduleAction::WaitUntilMs(16),
                redraw_requested: false,
            }
        );
        assert_eq!(
            FrameSchedule::plan(Some(0)),
            FrameSchedule {
                action: ScheduleAction::WaitUntilMs(1),
                redraw_requested: false,
            }
        );
        assert_eq!(
            FrameSchedule::plan_for_visibility(false, Some(16)),
            FrameSchedule {
                action: ScheduleAction::Wait,
                redraw_requested: false,
            }
        );
        assert_eq!(
            FrameSchedule::plan_for_visibility(true, Some(16)),
            FrameSchedule {
                action: ScheduleAction::WaitUntilMs(16),
                redraw_requested: false,
            }
        );
    }

    #[test]
    fn cursor_kind_maps_all_five_variants() {
        let cases = [
            (CursorKind::Default, CursorIcon::Default),
            (CursorKind::Pointer, CursorIcon::Pointer),
            (CursorKind::Text, CursorIcon::Text),
            (CursorKind::ColResize, CursorIcon::ColResize),
            (CursorKind::RowResize, CursorIcon::RowResize),
        ];
        for (kind, expected) in cases {
            assert_eq!(cursor_icon(kind), expected);
        }
    }

    #[cfg(feature = "visual-fixture")]
    #[test]
    fn static_scene_converges_to_idle_wait_and_active_animates() {
        use crate::core_text::CoreTextMeasurer;
        use std::rc::Rc;
        use vf_gpui::theme::ThemeMode;
        use vf_web::app::VfWebApp;
        use vf_web::state::InputModality;

        let measurer: Rc<dyn vf_gpui::text::TextMeasurer> = Rc::new(CoreTextMeasurer::new());
        let wall_origin: u64 = 1_735_689_600_000;

        let mut static_app = VfWebApp::new(ThemeMode::Light, false);
        static_app.measurer.set_backend(Rc::clone(&measurer));
        static_app.set_input_modality(InputModality {
            coarse_pointer: false,
            can_hover: true,
        });
        static_app.set_now_ms(1000);
        static_app.set_local_clock_ms(wall_origin + 1000);
        static_app.load_demo_state("cjk-mixed-prose");
        static_app.set_native_text_input(false);
        let mut static_frame = static_app.render_frame(1440.0, 900.0, 2.0);
        for step in 1..=3u64 {
            let now = 1000 + step * 1000;
            static_app.set_now_ms(now);
            static_app.set_local_clock_ms(wall_origin + now);
            static_frame = static_app.render_frame(1440.0, 900.0, 2.0);
        }
        assert_eq!(static_frame.next_timer_ms, None);
        assert_eq!(
            FrameSchedule::plan(static_frame.next_timer_ms),
            FrameSchedule {
                action: ScheduleAction::Wait,
                redraw_requested: false,
            }
        );

        let mut active_app = VfWebApp::new(ThemeMode::Light, false);
        active_app.measurer.set_backend(measurer);
        active_app.set_input_modality(InputModality {
            coarse_pointer: false,
            can_hover: true,
        });
        active_app.set_now_ms(1000);
        active_app.set_local_clock_ms(wall_origin + 1000);
        active_app.load_demo_state("active");
        active_app.set_native_text_input(false);
        let mut active_frame = active_app.render_frame(1440.0, 900.0, 2.0);
        for step in 1..=3u64 {
            let now = 1000 + step * 1000;
            active_app.set_now_ms(now);
            active_app.set_local_clock_ms(wall_origin + now);
            active_frame = active_app.render_frame(1440.0, 900.0, 2.0);
        }
        assert_eq!(active_frame.next_timer_ms, Some(16));
        assert_eq!(
            FrameSchedule::plan(active_frame.next_timer_ms),
            FrameSchedule {
                action: ScheduleAction::WaitUntilMs(16),
                redraw_requested: false,
            }
        );
    }

    #[cfg(feature = "visual-fixture")]
    #[test]
    fn demo_clock_advances_active_spinner_after_convergence() {
        use crate::core_text::CoreTextMeasurer;
        use std::rc::Rc;
        use vf_gpui::scene::DrawCommand;
        use vf_gpui::theme::ThemeMode;
        use vf_web::app::VfWebApp;
        use vf_web::state::InputModality;

        let measurer: Rc<dyn vf_gpui::text::TextMeasurer> = Rc::new(CoreTextMeasurer::new());
        let wall_origin: u64 = 1_735_689_600_000;
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.measurer.set_backend(measurer);
        app.set_input_modality(InputModality {
            coarse_pointer: false,
            can_hover: true,
        });
        app.set_now_ms(1000);
        app.set_local_clock_ms(wall_origin + 1000);
        app.load_demo_state("active");
        app.set_native_text_input(false);
        let _ = app.render_frame(1440.0, 900.0, 2.0);
        for step in 1..=3u64 {
            let now = 1000 + step * 1000;
            app.set_now_ms(now);
            app.set_local_clock_ms(wall_origin + now);
            let _ = app.render_frame(1440.0, 900.0, 2.0);
        }

        let base_now_ms = 4000;
        let base_wall_ms = Some(wall_origin + 4000);
        super::apply_clock_offset(&mut app, base_now_ms, base_wall_ms, 0, 0);
        let frame0 = app.render_frame(1440.0, 900.0, 2.0);
        super::apply_clock_offset(&mut app, base_now_ms, base_wall_ms, 250, 0);
        let frame1 = app.render_frame(1440.0, 900.0, 2.0);

        let spinner_phase = |cmds: &[DrawCommand]| -> Option<f32> {
            cmds.iter().find_map(|c| match c {
                DrawCommand::Spinner { phase_deg, .. } => Some(*phase_deg),
                _ => None,
            })
        };
        let p0 = spinner_phase(&frame0.scene.commands);
        let p1 = spinner_phase(&frame1.scene.commands);
        assert!(
            p0.is_some() && p1.is_some(),
            "active scene must draw a spinner"
        );
        assert_ne!(p0, p1, "spinner phase must advance with demo elapsed_ms");
    }
}
