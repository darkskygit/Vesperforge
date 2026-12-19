use std::collections::HashMap;
use std::path::{Path, PathBuf};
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
use vf_harness_proto::session::SessionStatus;
use vf_web::app::{AwayMark, RenderedAppFrame, UiEvent, VfWebApp};
use vf_web::state::{ClientIntent, InputModality, ToastMessage, ToastTone};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalPosition, LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, Ime, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{Key, ModifiersState, NamedKey};
use winit::window::{CursorIcon, Theme, Window, WindowId};

use crate::clipboard::{self, ClipboardContent};
use crate::core_text::CoreTextMeasurer;
use crate::endpoint::{
    DEFAULT_TOKEN_ENV, EndpointConfig, ResolvedEndpoint, resolve_or_spawn_endpoint,
};
use crate::file_drop::{self, DropAction};
use crate::headless::HeadlessSurface;
use crate::image_io;
use crate::ime::{AnchorOverlay, ImeHostOp, KeyMods, TextInputHost};
use crate::keychain;
use crate::live_transport::{
    BootTarget, HostEffect, LiveTransport, MAX_BLOB_BYTES, PendingUploadFile, TransportEvent,
};
use crate::macos_menu::{self, DesktopAction, EditAction, MenuHandle, ShortcutDedup};
use crate::metal_ctx::MetalContext;
use crate::notifications;
use crate::renderer::MetalRenderer;
use crate::storage::{SharedUiState, ui_state_path_for_data_dir};
use crate::transport::{IntentSink, NoopIntentSink};

const CASCADE_STEP_LOGICAL: f64 = 24.0;
const CASCADE_WRAP_MARGIN_LOGICAL: f64 = 48.0;
pub const AWAY_NOTIFY_DEDUP_WINDOW: Duration = Duration::from_secs(2);

/// Custom user events that wake the winit runloop without polling timers.
#[derive(Debug)]
enum DesktopEvent {
    Transport(WindowId, TransportEvent),
    MenuAction(DesktopAction),
}

/// Process-wide effects bubbled up from a single `WindowSession` to `DesktopApp`.
enum CrossWindowEffect {
    BearerTokenUpdated {
        token: String,
    },
    BearerTokenCleared {
        base_url: String,
    },
    NotifyAwayChanged {
        enabled: bool,
    },
    NotifyAway {
        active_session_uid: Option<String>,
        title: String,
    },
    ThemeChanged {
        preference: String,
    },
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

    fn boot_if_live(
        &mut self,
        app: &mut VfWebApp,
        default_cwd: Option<&str>,
        target: Option<BootTarget>,
    ) {
        if let Self::Live(live) = self {
            live.boot_with_target(app, default_cwd, target);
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

    fn clear_bearer_token_and_require_sign_in(&mut self, app: &mut VfWebApp) {
        if let Self::Live(live) = self {
            live.clear_bearer_token_and_require_sign_in(app);
        }
    }

    fn sync_notify_when_away(&mut self, enabled: bool) {
        if let Self::Live(live) = self {
            live.sync_notify_when_away(enabled);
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

/// Resolves the initial workspace directory from the process working directory, returning `None`
/// for the root path `/` used by Finder launches so the harness falls back to its default workspace.
pub fn resolve_initial_cwd(current_dir: Option<&Path>) -> Option<String> {
    let dir = current_dir?;
    if dir == Path::new("/") || dir.as_os_str().is_empty() {
        return None;
    }
    dir.to_str()
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "/")
        .map(ToOwned::to_owned)
}

/// Action taken when a window receives a close request or clean `Cmd+W`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClosePolicy {
    DestroyWindow,
    HideToDock,
}

/// Destroys a secondary window when other windows remain open, or hides the last window to the
/// Dock so SSE streams, Dock badges, and notifications remain active.
pub fn classify_window_close(window_count: usize) -> ClosePolicy {
    if window_count > 1 {
        ClosePolicy::DestroyWindow
    } else {
        ClosePolicy::HideToDock
    }
}

/// Most-recently-used window order for menu routing and focus fallback.
#[derive(Clone, Debug)]
pub struct WindowOrder<Id> {
    order: Vec<Id>,
}

impl<Id> Default for WindowOrder<Id> {
    fn default() -> Self {
        Self { order: Vec::new() }
    }
}

impl<Id: Copy + PartialEq> WindowOrder<Id> {
    /// Moves `id` to the most-recently-used position, inserting it when absent.
    pub fn touch(&mut self, id: Id) {
        self.order.retain(|existing| *existing != id);
        self.order.push(id);
    }

    /// Removes `id` from the order and returns whether it was present.
    pub fn remove(&mut self, id: Id) -> bool {
        let before = self.order.len();
        self.order.retain(|existing| *existing != id);
        self.order.len() != before
    }

    /// Returns the most-recently-used window identifier.
    pub fn active(&self) -> Option<Id> {
        self.order.last().copied()
    }

    /// Iterates window identifiers from most-recently-used to least-recently-used.
    pub fn iter_mru(&self) -> impl Iterator<Item = Id> + '_ {
        self.order.iter().rev().copied()
    }

    /// Returns the number of tracked windows.
    pub fn len(&self) -> usize {
        self.order.len()
    }

    /// Returns whether no windows are tracked.
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }
}

/// Snapshot of one window's pending attention state used for deduplicated Dock badge aggregation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowBadgeEntry {
    pub active_session_uid: Option<String>,
    pub pending_local: usize,
    pub asks_you_session_uids: Vec<String>,
    pub away_mark: Option<AwayMark>,
    pub window_focused: bool,
}

impl WindowBadgeEntry {
    fn from_app(app: &VfWebApp, window_focused: bool) -> Self {
        let approvals = app.state.pending_approvals().len();
        let questions = app.state.pending_questions.len();
        let team_questions = app
            .team
            .as_ref()
            .map_or(0, |t| usize::from(t.latest_question().is_some()));
        let pending_local = approvals
            .saturating_add(questions)
            .saturating_add(team_questions);

        let active_session_uid = if let Some(team) = &app.team {
            Some(team.snapshot.lead.clone())
        } else {
            app.state.session.as_ref().map(|s| s.uid.clone())
        };

        let asks_you_session_uids = app
            .sessions
            .rows
            .iter()
            .filter(|row| !row.archived && row.status == SessionStatus::AsksYou)
            .map(|row| row.uid.clone())
            .collect();

        Self {
            active_session_uid,
            pending_local,
            asks_you_session_uids,
            away_mark: app.away_mark(),
            window_focused,
        }
    }
}

/// Aggregates Dock tile badge counts across all windows while deduplicating shared `session_uid`s.
pub fn aggregate_multi_window_dock_badge(entries: &[WindowBadgeEntry]) -> Option<String> {
    let mut per_session_pending: HashMap<&str, usize> = HashMap::new();
    let mut unnamed_pending = 0usize;
    let mut has_away_done = false;

    for entry in entries {
        if let Some(uid) = entry
            .active_session_uid
            .as_deref()
            .filter(|uid| !uid.is_empty())
        {
            if entry.pending_local > 0 {
                let slot = per_session_pending.entry(uid).or_insert(0);
                *slot = (*slot).max(entry.pending_local);
            }
        } else if entry.pending_local > 0 {
            unnamed_pending = unnamed_pending.max(entry.pending_local);
        }

        for uid in &entry.asks_you_session_uids {
            if !uid.is_empty() {
                let slot = per_session_pending.entry(uid.as_str()).or_insert(0);
                *slot = (*slot).max(1);
            }
        }

        if entry.away_mark == Some(AwayMark::Done) && !entry.window_focused {
            has_away_done = true;
        }
    }

    let total = per_session_pending
        .values()
        .copied()
        .fold(unnamed_pending, usize::saturating_add);
    if total > 0 {
        return Some(total.to_string());
    }
    if has_away_done {
        return Some("•".to_owned());
    }
    None
}

/// Picks the earliest wake deadline across visible windows, ignoring hidden windows so the runloop
/// stays suspended in `ControlFlow::Wait` whenever no visible window needs a timer.
pub fn next_multi_window_deadline(
    windows: impl IntoIterator<Item = (bool, Option<Instant>)>,
) -> Option<Instant> {
    windows
        .into_iter()
        .filter_map(|(visible, deadline)| visible.then_some(deadline).flatten())
        .min()
}

/// Decides whether an away notification should be posted, suppressing it when disabled, when any
/// visible focused window is viewing the same session, or when an identical notification was
/// posted within `AWAY_NOTIFY_DEDUP_WINDOW`.
pub fn should_post_away_notification<'a>(
    notify_when_away: bool,
    active_session_uid: Option<&str>,
    title: &str,
    focused_session_uids: impl IntoIterator<Item = &'a str>,
    last_posted: Option<(Option<&str>, &str, Instant)>,
    now: Instant,
) -> bool {
    if !notify_when_away {
        return false;
    }
    if let Some(uid) = active_session_uid.filter(|u| !u.is_empty())
        && focused_session_uids.into_iter().any(|f| f == uid)
    {
        return false;
    }
    if let Some((prev_uid, prev_title, prev_at)) = last_posted
        && prev_uid == active_session_uid
        && prev_title == title
        && now.saturating_duration_since(prev_at) < AWAY_NOTIFY_DEDUP_WINDOW
    {
        return false;
    }
    true
}

/// Computes the cascaded physical origin for a new window, wrapping back to the monitor origin
/// plus 48 logical points when stepping by 24 logical points would exceed the monitor right or
/// bottom edge.
pub fn cascade_window_position(
    active_origin: (i32, i32),
    new_size: (u32, u32),
    monitor_bounds: Option<((i32, i32), (u32, u32))>,
    dpr: f64,
) -> (i32, i32) {
    let scale = dpr.max(1.0);
    let step = (CASCADE_STEP_LOGICAL * scale).round() as i32;
    let mut x = active_origin.0.saturating_add(step);
    let mut y = active_origin.1.saturating_add(step);
    if let Some(((mon_x, mon_y), (mon_w, mon_h))) = monitor_bounds {
        let wrap_margin = (CASCADE_WRAP_MARGIN_LOGICAL * scale).round() as i32;
        let max_x = mon_x.saturating_add(mon_w as i32);
        let max_y = mon_y.saturating_add(mon_h as i32);
        if x.saturating_add(new_size.0 as i32) > max_x {
            x = mon_x.saturating_add(wrap_margin);
        }
        if y.saturating_add(new_size.1 as i32) > max_y {
            y = mon_y.saturating_add(wrap_margin);
        }
    }
    (x, y)
}

/// Formats the native macOS window title from the active session or team state.
pub fn format_window_title(app: &VfWebApp) -> String {
    if let Some(team) = &app.team {
        let name = team
            .snapshot
            .name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Agent Team");
        return format!("{name} - Vesperforge");
    }
    if let Some(session) = &app.state.session {
        let title = session.title.trim();
        if !title.is_empty() {
            return format!("{title} - Vesperforge");
        }
        if let Some(row) = app.sessions.row(&session.uid) {
            let row_title = row.title.trim();
            if !row_title.is_empty() {
                return format!("{row_title} - Vesperforge");
            }
        }
    }
    "Vesperforge".to_owned()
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

/// Per-window independent workbench state sharing `MetalContext` and endpoint configuration.
struct WindowSession {
    window: Arc<Window>,
    layer: Retained<CAMetalLayer>,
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
    last_title: String,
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
    pending_cross_effects: Vec<CrossWindowEffect>,
}

impl WindowSession {
    fn now_ms(&self) -> u64 {
        self.base_now_ms
            .saturating_add(self.start_instant.elapsed().as_millis() as u64)
    }

    fn take_cross_effects(&mut self) -> Vec<CrossWindowEffect> {
        std::mem::take(&mut self.pending_cross_effects)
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
        for op in ops {
            match op {
                ImeHostOp::SetImeAllowed(on) => self.window.set_ime_allowed(on),
                ImeHostOp::ResetIme => {
                    self.window.set_ime_allowed(false);
                    self.window.set_ime_allowed(true);
                }
                ImeHostOp::SetImeCursorArea { x, y, w: cw, h } => {
                    self.window
                        .set_ime_cursor_area(LogicalPosition::new(x, y), LogicalSize::new(cw, h));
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

    fn sync_window_title(&mut self) {
        let title = format_window_title(&self.app);
        if title != self.last_title {
            self.window.set_title(&title);
            self.last_title = title;
        }
    }

    fn badge_entry(&self) -> WindowBadgeEntry {
        WindowBadgeEntry::from_app(&self.app, self.window_focused)
    }

    fn init_demo_if_requested(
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

    fn configure_layer_size(&self, size: PhysicalSize<u32>, dpr: f64) {
        self.layer.setDrawableSize(CGSize::new(
            f64::from(size.width.max(1)),
            f64::from(size.height.max(1)),
        ));
        self.layer.setContentsScale(dpr.max(1.0));
    }

    fn render_now(&mut self, sync_transaction: bool) -> Result<(), String> {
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
            self.window.set_cursor(cursor_icon(kind));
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
        self.window.set_visible(false);
    }

    fn show_window(&mut self, unminimize: bool) {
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

    fn resolve_cmd_click_target(&mut self, x: f32, y: f32) -> Option<BootTarget> {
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

struct DesktopApp {
    cfg: WindowConfig,
    initial_cwd: Option<String>,
    resolved_endpoint: Option<ResolvedEndpoint>,
    current_bearer_token: Option<String>,
    ui_state: SharedUiState,
    proxy: EventLoopProxy<DesktopEvent>,
    _menu_handle: Option<MenuHandle>,
    metal_ctx: Rc<MetalContext>,
    saved_font_scale: f32,
    notify_when_away: bool,
    last_away_notification: Option<(Option<String>, String, Instant)>,
    last_dock_badge: Option<String>,
    shortcut_dedup: ShortcutDedup,
    windows: HashMap<WindowId, WindowSession>,
    window_order: WindowOrder<WindowId>,
    has_shut_down: bool,
    fatal_error: Option<String>,
}

impl DesktopApp {
    fn new(mut cfg: WindowConfig, proxy: EventLoopProxy<DesktopEvent>) -> Result<Self, String> {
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

        let initial_cwd = resolve_initial_cwd(std::env::current_dir().ok().as_deref());
        Ok(Self {
            cfg,
            initial_cwd,
            resolved_endpoint,
            current_bearer_token,
            ui_state,
            proxy,
            _menu_handle: None,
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

    fn shutdown_all_windows(&mut self) {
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

    fn active_window_id(&self) -> Option<WindowId> {
        self.window_order
            .iter_mru()
            .find(|id| self.windows.contains_key(id))
    }

    fn any_visible_window(&self) -> bool {
        self.windows.values().any(|w| w.window_visible)
    }

    fn next_visible_window_id(&self) -> Option<WindowId> {
        self.window_order
            .iter_mru()
            .find(|id| self.windows.get(id).is_some_and(|win| win.window_visible))
    }

    fn sync_dock_badge(&mut self) {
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

    fn apply_cross_window_effects(&mut self, source_id: WindowId, effects: Vec<CrossWindowEffect>) {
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

    fn drain_window_cross_effects(&mut self, window_id: WindowId) {
        let effects = self
            .windows
            .get_mut(&window_id)
            .map(WindowSession::take_cross_effects)
            .unwrap_or_default();
        if !effects.is_empty() {
            self.apply_cross_window_effects(window_id, effects);
        }
    }

    fn spawn_window(
        &mut self,
        event_loop: &ActiveEventLoop,
        target: Option<BootTarget>,
    ) -> Option<WindowId> {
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
        if let Some(active) = self.active_window_id().and_then(|id| self.windows.get(&id))
            && let Ok(pos) = active.window.outer_position()
        {
            let active_dpr = active.window.scale_factor().max(1.0);
            let new_phys = (
                (f64::from(self.cfg.width) * active_dpr).round().max(1.0) as u32,
                (f64::from(self.cfg.height) * active_dpr).round().max(1.0) as u32,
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

    fn close_or_hide_window(&mut self, window_id: WindowId) {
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

    fn execute_desktop_action(
        &mut self,
        event_loop: &ActiveEventLoop,
        target_window: Option<WindowId>,
        action: DesktopAction,
        is_repeat: bool,
    ) {
        let composing_target = target_window.or_else(|| self.active_window_id());
        if !matches!(
            action,
            DesktopAction::Quit | DesktopAction::ShowWindow | DesktopAction::AppDidBecomeActive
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
        if let Some(edit) = out.edit_action
            && !win.input_host.is_composing()
        {
            let now = win.now_ms();
            match edit {
                EditAction::Undo => {
                    let (handled, intents) = win.app.route_key_down_with_repeat(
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
                        win.execute_intents(intents);
                    } else if win.native_input && win.input_host.has_active_input() {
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
                        let _ = clipboard::write_clipboard_text(&selected);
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
                        win.input_host.select_all_active(now);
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
            DesktopEvent::Transport(window_id, ev) => {
                if let Some(win) = self.windows.get_mut(&window_id) {
                    if win.transport.handle_event(&mut win.app, ev) {
                        win.dirty = true;
                    }
                    let frame_intents = win.app.take_frame_intents();
                    if !frame_intents.is_empty() {
                        win.execute_intents(frame_intents);
                    }
                    win.drain_host_effects();
                    win.sync_window_title();
                }
                self.drain_window_cross_effects(window_id);
                self.sync_dock_badge();
            }
            DesktopEvent::MenuAction(action) => {
                self.execute_desktop_action(event_loop, None, action, false);
            }
        }
    }

    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.windows.is_empty() {
            let _ = self.spawn_window(event_loop, None);
            return;
        }
        if !self.any_visible_window()
            && let Some(active_id) = self.active_window_id()
        {
            if let Some(win) = self.windows.get_mut(&active_id) {
                win.show_window(true);
            }
            self.drain_window_cross_effects(active_id);
            self.sync_dock_badge();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        if matches!(event, WindowEvent::CloseRequested) {
            self.close_or_hide_window(window_id);
            return;
        }

        if let WindowEvent::MouseInput {
            state: ElementState::Pressed,
            button: MouseButton::Left,
            ..
        } = event
            && self.resolved_endpoint.is_some()
            && let Some(win) = self.windows.get_mut(&window_id)
            && win.modifiers.super_key()
            && !win.modifiers.alt_key()
            && !win.modifiers.control_key()
            && !win.modifiers.shift_key()
        {
            let (x, y) = win.cursor;
            if let Some(target) = win.resolve_cmd_click_target(x, y) {
                let _ = self.spawn_window(event_loop, Some(target));
                return;
            }
        }

        if let WindowEvent::KeyboardInput { ref event, .. } = event
            && event.state == ElementState::Pressed
        {
            let matched = self.windows.get(&window_id).and_then(|win| {
                if win.input_host.is_composing() {
                    return None;
                }
                let key_name = map_key_name(&event.logical_key)?;
                let in_tree_search = win.native_input
                    && win.input_host.active_ephemeral_purpose() == Some("tree-search");
                macos_menu::match_desktop_shortcut(
                    win.modifiers.super_key(),
                    win.modifiers.control_key(),
                    win.modifiers.alt_key(),
                    win.modifiers.shift_key(),
                    &key_name,
                    in_tree_search,
                )
            });
            if let Some(action) = matched {
                self.execute_desktop_action(event_loop, Some(window_id), action, event.repeat);
                return;
            }
        }

        let mut new_saved_size = None;
        let mut focus_gained = false;
        let mut render_err = None;
        let mut badge_dirty = false;

        {
            let Some(win) = self.windows.get_mut(&window_id) else {
                return;
            };
            let dpr = win.window.scale_factor().max(1.0) as f32;
            match event {
                WindowEvent::CloseRequested => {}
                WindowEvent::Resized(new_size) => {
                    win.configure_layer_size(new_size, f64::from(dpr));
                    let logical_w = (new_size.width as f32 / dpr).round().max(1.0) as u32;
                    let logical_h = (new_size.height as f32 / dpr).round().max(1.0) as u32;
                    win.transport.save_window_size(logical_w, logical_h);
                    new_saved_size = Some((logical_w, logical_h));
                    win.renderer.invalidate_content_cache();
                    win.has_presented = false;
                    if let Err(err) = win.render_now(true) {
                        render_err = Some(err);
                    }
                    win.dirty = false;
                    badge_dirty = true;
                }
                WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                    win.configure_layer_size(win.window.inner_size(), scale_factor);
                    win.renderer.invalidate_content_cache();
                    win.has_presented = false;
                    if let Err(err) = win.render_now(true) {
                        render_err = Some(err);
                    }
                    win.dirty = false;
                    badge_dirty = true;
                }
                WindowEvent::ThemeChanged(theme) => {
                    if self.cfg.theme == ThemeSelection::System {
                        win.apply_theme(theme);
                    }
                }
                WindowEvent::Focused(focused) => {
                    if focused {
                        focus_gained = true;
                        if !win.window_visible {
                            win.window_visible = true;
                            win.has_presented = false;
                        }
                    }
                    win.window_focused = focused;
                    win.sync_app_visibility();
                    if win.native_input {
                        let evs = win.input_host.set_window_focused(focused, win.now_ms());
                        win.dispatch_ui_events(evs);
                        win.apply_ime_ops();
                    }
                    badge_dirty = true;
                    if win.window_visible {
                        win.dirty = true;
                    }
                }
                WindowEvent::Ime(ime) if win.native_input => {
                    let now = win.now_ms();
                    let evs = match ime {
                        Ime::Preedit(raw, clause) => {
                            win.input_host.handle_ime_preedit(raw, clause, now)
                        }
                        Ime::Commit(text) => win.input_host.handle_ime_commit(text, now),
                        Ime::Enabled | Ime::Disabled => Vec::new(),
                    };
                    if !evs.is_empty() {
                        win.dispatch_ui_events(evs);
                        win.dirty = true;
                    } else if win.input_host.is_visual_dirty() {
                        win.dirty = true;
                    }
                    win.apply_ime_ops();
                }
                WindowEvent::CursorMoved { position, .. } => {
                    let x = position.x as f32 / dpr;
                    let y = position.y as f32 / dpr;
                    win.cursor = (x, y);
                    if win.native_input && win.input_host.handle_pointer_move(x, y, &*win.measurer)
                    {
                        win.dirty = true;
                    } else {
                        let intents = win.app.dispatch_ui_event(UiEvent::PointerMove { x, y });
                        win.execute_intents(intents);
                        win.update_cursor(x, y);
                        win.dirty = true;
                    }
                }
                WindowEvent::CursorLeft { .. } => {
                    let intents = win.app.dispatch_ui_event(UiEvent::PointerLeave);
                    win.execute_intents(intents);
                    win.dirty = true;
                }
                WindowEvent::MouseInput { state, button, .. } => {
                    let (x, y) = win.cursor;
                    if win.native_input
                        && button == MouseButton::Left
                        && state == ElementState::Released
                    {
                        win.input_host.handle_pointer_up();
                    }
                    let mut consumed = false;
                    let intents = match (state, button) {
                        (ElementState::Pressed, MouseButton::Right) => win
                            .app
                            .dispatch_ui_event(UiEvent::ContextMenu { x, y, touch: false }),
                        (ElementState::Pressed, btn) => {
                            let clicks = win.clicks.register(x, y);
                            let shift = win.modifiers.shift_key();
                            if win.native_input && btn == MouseButton::Left {
                                let outcome = win.input_host.handle_pointer_down(
                                    x,
                                    y,
                                    clicks,
                                    shift,
                                    &*win.measurer,
                                    win.now_ms(),
                                );
                                win.dispatch_ui_events(outcome.ui_events);
                                win.apply_ime_ops();
                                if let Some(ep) = outcome.open_surface {
                                    win.open_surface_in_browser(&ep);
                                }
                                consumed = outcome.consumed;
                            }
                            if consumed {
                                Vec::new()
                            } else {
                                let button_id = match btn {
                                    MouseButton::Left => 0,
                                    MouseButton::Middle => 1,
                                    MouseButton::Right => 2,
                                    _ => 0,
                                };
                                win.app.dispatch_ui_event(UiEvent::PointerDown {
                                    x,
                                    y,
                                    clicks,
                                    shift,
                                    button: button_id,
                                    touch: false,
                                })
                            }
                        }
                        (ElementState::Released, _) => {
                            win.app.dispatch_ui_event(UiEvent::PointerUp { x, y })
                        }
                    };
                    if !consumed {
                        win.execute_intents(intents);
                    }
                    win.dirty = true;
                }
                WindowEvent::MouseWheel { delta, .. } => {
                    let (x, y) = win.cursor;
                    let (dx, dy, mode) = match delta {
                        MouseScrollDelta::PixelDelta(pos) => {
                            (-pos.x as f32 / dpr, -pos.y as f32 / dpr, 0u8)
                        }
                        MouseScrollDelta::LineDelta(lx, ly) => (-lx, -ly, 1u8),
                    };
                    if win.native_input
                        && win.input_host.handle_wheel(
                            x,
                            y,
                            if mode == 1 { dy * 24.0 } else { dy },
                            &*win.measurer,
                        )
                    {
                        win.dirty = true;
                    } else {
                        let intents = win.app.dispatch_ui_event(UiEvent::Wheel {
                            x,
                            y,
                            delta_x: dx,
                            delta_y: dy,
                            delta_mode: mode,
                        });
                        win.execute_intents(intents);
                        win.dirty = true;
                    }
                }
                WindowEvent::ModifiersChanged(new_mods) => {
                    win.modifiers = new_mods.state();
                }
                WindowEvent::KeyboardInput { event, .. } => {
                    if event.state == ElementState::Pressed {
                        let key_name = map_key_name(&event.logical_key);
                        let text = event.text.as_deref();
                        if key_name.is_some() || text.is_some() {
                            let (sid, bid) = win.active_session_branch();
                            let mut handled_by_input = false;
                            if win.native_input && win.input_host.has_active_input() {
                                let now = win.now_ms();
                                let mods = KeyMods {
                                    mod_primary: win.modifiers.super_key(),
                                    ctrl: win.modifiers.control_key(),
                                    alt: win.modifiers.alt_key(),
                                    shift: win.modifiers.shift_key(),
                                };
                                let menu_open = win.app.composer_has_slash_matches()
                                    || win.last_hit_regions.iter().any(|h| {
                                        matches!(
                                            h.action.as_str(),
                                            "mention:select" | "mention:select_skill"
                                        ) || h.id == "composer:slash_menu"
                                    });
                                let has_pause = win.app.has_pending_pause_card()
                                    || win
                                        .app
                                        .team
                                        .as_ref()
                                        .is_some_and(|t| t.latest_question().is_some());
                                let out = win.input_host.handle_key_down(
                                    key_name.as_deref().unwrap_or(""),
                                    text,
                                    mods,
                                    event.repeat,
                                    menu_open,
                                    has_pause,
                                    &*win.measurer,
                                    now,
                                );
                                win.dispatch_ui_events(out.ui_events);
                                if out.try_tree_undo {
                                    let (handled, intents) = win.app.route_key_down_with_repeat(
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
                                        win.execute_intents(intents);
                                    } else {
                                        let evs = win.input_host.undo_active(now);
                                        win.dispatch_ui_events(evs);
                                    }
                                    win.apply_ime_ops();
                                    win.dirty = true;
                                    handled_by_input = true;
                                } else {
                                    win.apply_ime_ops();
                                    if out.consumed && !out.route_to_app {
                                        win.dirty = true;
                                        handled_by_input = true;
                                    }
                                }
                            }
                            if !handled_by_input && let Some(key_name) = key_name {
                                let (_, intents) = win.app.route_key_down_with_repeat(
                                    win.modifiers.super_key(),
                                    win.modifiers.control_key(),
                                    win.modifiers.alt_key(),
                                    win.modifiers.shift_key(),
                                    key_name,
                                    event.repeat,
                                    &sid,
                                    &bid,
                                );
                                win.execute_intents(intents);
                                win.dirty = true;
                            }
                        }
                    }
                }
                WindowEvent::HoveredFile(_) => {
                    let intents = win
                        .app
                        .dispatch_ui_event(UiEvent::StageDragOver { active: true });
                    win.execute_intents(intents);
                    win.dirty = true;
                }
                WindowEvent::HoveredFileCancelled => {
                    let intents = win
                        .app
                        .dispatch_ui_event(UiEvent::StageDragOver { active: false });
                    win.execute_intents(intents);
                    win.dirty = true;
                }
                WindowEvent::DroppedFile(path) => {
                    win.pending_dropped_files.push(path);
                    win.dirty = true;
                }
                WindowEvent::RedrawRequested => {
                    win.dirty = false;
                    if let Err(err) = win.render_now(false) {
                        render_err = Some(err);
                    }
                    badge_dirty = true;
                }
                _ => {}
            }
        }

        if let Some((w, h)) = new_saved_size {
            self.cfg.width = w;
            self.cfg.height = h;
        }
        if focus_gained {
            self.window_order.touch(window_id);
        }
        self.drain_window_cross_effects(window_id);
        if badge_dirty {
            self.sync_dock_badge();
        }
        if let Some(err) = render_err {
            self.fatal_error = Some(err);
            event_loop.exit();
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let mut cross_sources = Vec::new();
        let mut any_redraw = false;
        let now_inst = Instant::now();

        for (&id, win) in &mut self.windows {
            if !win.window_visible {
                win.dirty = false;
                win.next_deadline = None;
                continue;
            }
            if !win.pending_dropped_files.is_empty() {
                win.process_dropped_files();
                if !win.pending_cross_effects.is_empty() {
                    cross_sources.push(id);
                }
            }
            if win.dirty {
                win.dirty = false;
                win.window.request_redraw();
                any_redraw = true;
                continue;
            }
            if let Some(deadline) = win.next_deadline
                && now_inst >= deadline
            {
                win.next_deadline = None;
                if win.native_input {
                    let now = win.now_ms();
                    let _ = win.input_host.tick_caret_blink(now);
                }
                win.window.request_redraw();
                any_redraw = true;
            }
        }

        for id in cross_sources {
            self.drain_window_cross_effects(id);
        }

        if any_redraw {
            return;
        }

        match next_multi_window_deadline(
            self.windows
                .values()
                .map(|w| (w.window_visible, w.next_deadline)),
        ) {
            Some(deadline) => event_loop.set_control_flow(ControlFlow::WaitUntil(deadline)),
            None => event_loop.set_control_flow(ControlFlow::Wait),
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.shutdown_all_windows();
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
    use std::path::Path;
    use std::time::{Duration, Instant};

    use vf_gpui::input::CursorKind;
    use vf_gpui::theme::ThemeMode;
    use vf_web::app::{AwayMark, VfWebApp};
    use winit::window::CursorIcon;

    use super::{
        AWAY_NOTIFY_DEDUP_WINDOW, ClosePolicy, FrameSchedule, ScheduleAction, WindowBadgeEntry,
        WindowOrder, aggregate_multi_window_dock_badge, cascade_window_position,
        classify_window_close, cursor_icon, format_window_title, next_app_visibility_event,
        next_multi_window_deadline, parse_window_config, resolve_initial_cwd,
        should_post_away_notification,
    };

    #[test]
    fn resolve_initial_cwd_ignores_root_and_preserves_project_directory() {
        assert_eq!(resolve_initial_cwd(None), None);
        assert_eq!(resolve_initial_cwd(Some(Path::new("/"))), None);
        assert_eq!(resolve_initial_cwd(Some(Path::new(""))), None);
        assert_eq!(
            resolve_initial_cwd(Some(Path::new("/Users/example/proj"))),
            Some("/Users/example/proj".to_owned())
        );
    }

    #[test]
    fn should_post_away_notification_suppresses_focused_session_and_deduplicates_within_2s() {
        let t0 = Instant::now();

        // Disabled preference suppresses all notifications.
        assert!(!should_post_away_notification(
            false,
            Some("s1"),
            "Run finished",
            std::iter::empty(),
            None,
            t0
        ));

        // Suppress when any visible focused window is viewing the same session.
        assert!(!should_post_away_notification(
            true,
            Some("s1"),
            "Run finished",
            ["s1"],
            None,
            t0
        ));

        // Two unfocused windows viewing the same session deduplicate within 2 seconds.
        assert!(should_post_away_notification(
            true,
            Some("s1"),
            "Run finished",
            std::iter::empty(),
            None,
            t0
        ));
        assert!(!should_post_away_notification(
            true,
            Some("s1"),
            "Run finished",
            std::iter::empty(),
            Some((Some("s1"), "Run finished", t0)),
            t0 + Duration::from_millis(500)
        ));
        assert!(should_post_away_notification(
            true,
            Some("s1"),
            "Run finished",
            std::iter::empty(),
            Some((Some("s1"), "Run finished", t0)),
            t0 + AWAY_NOTIFY_DEDUP_WINDOW
        ));

        // Two unfocused windows on distinct sessions both notify cleanly.
        assert!(should_post_away_notification(
            true,
            Some("s2"),
            "Run finished",
            ["s1"],
            Some((Some("s1"), "Run finished", t0)),
            t0 + Duration::from_millis(100)
        ));
    }

    #[test]
    fn cascade_window_position_offsets_and_wraps_at_monitor_edges() {
        // Normal cascade steps by 24 logical points (48 physical pixels at 2x DPR).
        assert_eq!(
            cascade_window_position((100, 100), (1440, 900), Some(((0, 0), (3024, 1964))), 2.0),
            (148, 148)
        );

        // Overflowing right and bottom edges wraps back to monitor origin plus 48 logical points.
        assert_eq!(
            cascade_window_position(
                (1700, 1100),
                (1440, 900),
                Some(((100, 50), (3000, 1900))),
                2.0
            ),
            (196, 146)
        );
    }

    #[test]
    fn classify_window_close_destroys_secondary_and_hides_last_window() {
        assert_eq!(classify_window_close(3), ClosePolicy::DestroyWindow);
        assert_eq!(classify_window_close(2), ClosePolicy::DestroyWindow);
        assert_eq!(classify_window_close(1), ClosePolicy::HideToDock);
        assert_eq!(classify_window_close(0), ClosePolicy::HideToDock);
    }

    #[test]
    fn aggregate_multi_window_dock_badge_deduplicates_same_session_and_sums_distinct() {
        // Two windows open on the same session with 2 pending approvals deduplicate to "2".
        let same_session = vec![
            WindowBadgeEntry {
                active_session_uid: Some("s1".to_owned()),
                pending_local: 2,
                asks_you_session_uids: vec!["s1".to_owned()],
                away_mark: None,
                window_focused: true,
            },
            WindowBadgeEntry {
                active_session_uid: Some("s1".to_owned()),
                pending_local: 2,
                asks_you_session_uids: vec!["s1".to_owned()],
                away_mark: None,
                window_focused: false,
            },
        ];
        assert_eq!(
            aggregate_multi_window_dock_badge(&same_session).as_deref(),
            Some("2")
        );

        // Two windows on distinct sessions sum cleanly, and shared left-rail AsksYou deduplicates.
        let distinct_sessions = vec![
            WindowBadgeEntry {
                active_session_uid: Some("s1".to_owned()),
                pending_local: 1,
                asks_you_session_uids: vec!["s1".to_owned(), "s3".to_owned()],
                away_mark: None,
                window_focused: true,
            },
            WindowBadgeEntry {
                active_session_uid: Some("s2".to_owned()),
                pending_local: 2,
                asks_you_session_uids: vec!["s2".to_owned(), "s3".to_owned()],
                away_mark: None,
                window_focused: false,
            },
        ];
        assert_eq!(
            aggregate_multi_window_dock_badge(&distinct_sessions).as_deref(),
            Some("4")
        );

        // No pending items and one background window done shows the away dot.
        let away_done = vec![
            WindowBadgeEntry {
                active_session_uid: Some("s1".to_owned()),
                pending_local: 0,
                asks_you_session_uids: Vec::new(),
                away_mark: Some(AwayMark::Done),
                window_focused: true,
            },
            WindowBadgeEntry {
                active_session_uid: Some("s2".to_owned()),
                pending_local: 0,
                asks_you_session_uids: Vec::new(),
                away_mark: Some(AwayMark::Done),
                window_focused: false,
            },
        ];
        assert_eq!(
            aggregate_multi_window_dock_badge(&away_done).as_deref(),
            Some("•")
        );

        // All clear returns None.
        let clear = vec![WindowBadgeEntry {
            active_session_uid: Some("s1".to_owned()),
            pending_local: 0,
            asks_you_session_uids: Vec::new(),
            away_mark: None,
            window_focused: false,
        }];
        assert_eq!(aggregate_multi_window_dock_badge(&clear), None);
    }

    #[test]
    fn multi_window_schedule_ignores_hidden_windows_and_picks_min_deadline() {
        let base = Instant::now();
        let t_hidden = base + Duration::from_millis(5);
        let t_slow = base + Duration::from_millis(200);
        let t_fast = base + Duration::from_millis(16);

        // Hidden window with an earlier deadline is ignored in favor of visible windows.
        assert_eq!(
            next_multi_window_deadline([
                (false, Some(t_hidden)),
                (true, Some(t_slow)),
                (true, Some(t_fast)),
            ]),
            Some(t_fast)
        );

        // All hidden or idle windows yield None so the runloop parks in Wait.
        assert_eq!(
            next_multi_window_deadline([(false, Some(t_hidden)), (true, None)]),
            None
        );
        assert_eq!(next_multi_window_deadline([]), None);
    }

    #[test]
    fn window_order_tracks_mru_and_falls_back_on_close() {
        let mut order: WindowOrder<u64> = WindowOrder::default();
        assert!(order.is_empty());
        assert_eq!(order.active(), None);

        order.touch(1);
        order.touch(2);
        order.touch(3);
        assert_eq!(order.len(), 3);
        assert_eq!(order.active(), Some(3));

        order.touch(1);
        assert_eq!(order.active(), Some(1));
        assert_eq!(order.iter_mru().collect::<Vec<_>>(), vec![1, 3, 2]);

        assert!(order.remove(1));
        assert!(!order.remove(1));
        assert_eq!(order.active(), Some(3));
        assert_eq!(order.iter_mru().collect::<Vec<_>>(), vec![3, 2]);
    }

    #[test]
    fn format_window_title_tracks_session_and_fallback() {
        let app = VfWebApp::new(ThemeMode::Light, false);
        assert_eq!(format_window_title(&app), "Vesperforge");
    }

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
