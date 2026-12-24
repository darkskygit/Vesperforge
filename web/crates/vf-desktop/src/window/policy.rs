use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

use vf_gpui::input::CursorKind;
use vf_harness_proto::session::SessionStatus;
use vf_web::app::{AwayMark, VfWebApp};
use vf_web::state::{ClientIntent, ToastAction, ToastMessage, ToastTone};
use winit::keyboard::{Key, NamedKey};
use winit::window::CursorIcon;

use crate::deep_link::{DeepLink, is_disallowed_char};

pub const MIN_WINDOW_WIDTH: u32 = 390;
pub const MIN_WINDOW_HEIGHT: u32 = 480;

/// Clamps a logical window size to the minimum interactive desktop bounds.
pub const fn clamp_window_size(width: u32, height: u32) -> (u32, u32) {
    let w = if width < MIN_WINDOW_WIDTH {
        MIN_WINDOW_WIDTH
    } else {
        width
    };
    let h = if height < MIN_WINDOW_HEIGHT {
        MIN_WINDOW_HEIGHT
    } else {
        height
    };
    (w, h)
}

pub(super) const CASCADE_STEP_LOGICAL: f64 = 24.0;
pub(super) const CASCADE_WRAP_MARGIN_LOGICAL: f64 = 48.0;
pub const AWAY_NOTIFY_DEDUP_WINDOW: Duration = Duration::from_secs(2);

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

/// Summary of one window's active target for MRU deep link window matching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowDeepLinkSummary<'a> {
    pub active_session_uid: Option<&'a str>,
    pub active_team_id: Option<i64>,
    pub workspace_root: Option<&'a str>,
}

/// Dispatch decision for a raw deep link URL before app activation or window routing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeepLinkDispatchDecision {
    SilentDrop(String),
    Route(DeepLink),
}

/// Toast action identifier used to confirm opening a workspace from an external deep link.
pub const DEEP_LINK_CONFIRM_ACTION: &str = "deeplink:open";

/// Expiration window in milliseconds for a deep link workspace confirmation toast.
pub const DEEP_LINK_CONFIRM_TTL_MS: u64 = 15_000;

/// Maximum displayed character count for a sanitized workspace directory name in a toast.
pub const MAX_DEEP_LINK_LABEL_CHARS: usize = 80;

/// Pending workspace open request awaiting explicit user confirmation via the toast action button.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingDeepLinkConfirm {
    pub cwd: String,
    pub token: String,
    pub expires_at_ms: u64,
    pub reapply_after_boot: bool,
}

/// Normalizes a workspace path string for comparison by stripping trailing slashes.
pub fn normalize_workspace_path(path: &str) -> &str {
    let trimmed = path.trim_end_matches('/');
    if trimmed.is_empty() && path.starts_with('/') {
        "/"
    } else {
        trimmed
    }
}

fn sanitize_path_segment(raw: &str, max_chars: usize) -> String {
    raw.chars()
        .filter(|&c| !is_disallowed_char(c))
        .take(max_chars)
        .collect()
}

/// Formats a compact, sanitized directory label for deep link confirmation toasts.
/// Paths with four or more segments keep the first two segments (each up to 16 chars) and the
/// final segment (`/<s0>/<s1>/.../<last>`) so users can distinguish volumes and user directories
/// without echoing 4 KB raw paths, capped at 80 characters.
pub fn sanitize_deep_link_dir_name(path: &str) -> String {
    let trimmed = normalize_workspace_path(path);
    let leading_slash = trimmed.starts_with('/');
    let segments: Vec<String> = trimmed
        .split('/')
        .map(|s| sanitize_path_segment(s, MAX_DEEP_LINK_LABEL_CHARS))
        .filter(|s| !s.is_empty())
        .collect();
    let prefix_slash = if leading_slash { "/" } else { "" };
    let label = match segments.as_slice() {
        [] => return "workspace".to_owned(),
        [only] => {
            let cap = MAX_DEEP_LINK_LABEL_CHARS.saturating_sub(prefix_slash.len());
            let tail: String = only.chars().take(cap).collect();
            format!("{prefix_slash}{tail}")
        }
        [first, last] => {
            let first_cap = 24usize;
            let first_part: String = first.chars().take(first_cap).collect();
            let overhead = prefix_slash.len() + first_part.chars().count() + 1;
            let last_cap = MAX_DEEP_LINK_LABEL_CHARS.saturating_sub(overhead);
            let last_part: String = last.chars().take(last_cap).collect();
            format!("{prefix_slash}{first_part}/{last_part}")
        }
        [first, second, last] => {
            let full = format!("{prefix_slash}{first}/{second}/{last}");
            if full.chars().count() <= MAX_DEEP_LINK_LABEL_CHARS {
                full
            } else {
                let first_part: String = first.chars().take(16).collect();
                let second_part: String = second.chars().take(16).collect();
                let overhead = prefix_slash.len()
                    + first_part.chars().count()
                    + 1
                    + second_part.chars().count()
                    + 1;
                let last_cap = MAX_DEEP_LINK_LABEL_CHARS.saturating_sub(overhead);
                let last_part: String = last.chars().take(last_cap).collect();
                format!("{prefix_slash}{first_part}/{second_part}/{last_part}")
            }
        }
        [first, second, .., last] => {
            let first_part: String = first.chars().take(16).collect();
            let second_part: String = second.chars().take(16).collect();
            let overhead = prefix_slash.len()
                + first_part.chars().count()
                + 1
                + second_part.chars().count()
                + 5;
            let last_cap = MAX_DEEP_LINK_LABEL_CHARS.saturating_sub(overhead);
            let last_part: String = last.chars().take(last_cap).collect();
            format!("{prefix_slash}{first_part}/{second_part}/.../{last_part}")
        }
    };
    if label.is_empty() {
        "workspace".to_owned()
    } else {
        label
    }
}

/// Formats the confirmation toast prompt for opening a workspace from an external deep link.
pub fn format_deep_link_open_prompt(path: &str) -> String {
    format!("Open workspace \"{}\"?", sanitize_deep_link_dir_name(path))
}

/// Finds the first unarchived session UID whose workspace matches `path` after trailing-slash
/// trimming so known-workspace links can route directly without creating a new session.
pub fn find_known_session_for_workspace<'a>(
    path: &str,
    sessions: impl IntoIterator<Item = (&'a str, &'a str, bool)>,
) -> Option<String> {
    let target = normalize_workspace_path(path);
    if target.is_empty() {
        return None;
    }
    sessions.into_iter().find_map(|(uid, ws, archived)| {
        (!archived && !uid.is_empty() && !ws.is_empty() && normalize_workspace_path(ws) == target)
            .then(|| uid.to_owned())
    })
}

/// Returns the target directory path when a deep link requires explicit user confirmation before
/// creating a session, or `None` when it may route directly.
pub fn deep_link_requires_open_confirmation(
    link: &DeepLink,
    matched_existing_window: bool,
    known_session_found: bool,
) -> Option<&str> {
    match link {
        DeepLink::OpenWorkspace { path, .. } => {
            if matched_existing_window || known_session_found {
                None
            } else {
                Some(path.as_str())
            }
        }
        DeepLink::NewSession {
            path: Some(path), ..
        } => Some(path.as_str()),
        DeepLink::NewSession { path: None, .. } => Some("."),
        DeepLink::Session { .. } | DeepLink::Team { .. } => None,
    }
}

/// Clears an expired deep link confirmation pending state and its matching toast without touching
/// unrelated toasts. Deferred cold-start prompts (`reapply_after_boot`) do not expire before display.
pub fn expire_deep_link_open_confirm_if_needed(
    app: &mut VfWebApp,
    pending: &mut Option<PendingDeepLinkConfirm>,
    now_ms: u64,
) -> bool {
    let is_expired = pending
        .as_ref()
        .is_some_and(|p| !p.reapply_after_boot && now_ms >= p.expires_at_ms);
    if !is_expired {
        return false;
    }
    let Some(expired) = pending.take() else {
        return false;
    };
    if app
        .state
        .toast_action
        .as_ref()
        .is_some_and(|act| act.action == DEEP_LINK_CONFIRM_ACTION && act.payload == expired.token)
    {
        app.state.toast = None;
        app.state.toast_action = None;
    }
    true
}

/// Attaches a confirmation toast with an `Open` action button to `app` without emitting any intent.
pub fn arm_deep_link_open_confirm(
    app: &mut VfWebApp,
    cwd: String,
    now_ms: u64,
    token: String,
    reapply_after_boot: bool,
) -> PendingDeepLinkConfirm {
    let expires_at_ms = now_ms.saturating_add(DEEP_LINK_CONFIRM_TTL_MS);
    app.state.toast = Some(ToastMessage {
        text: format_deep_link_open_prompt(&cwd),
        tone: ToastTone::Default,
    });
    app.state.toast_action = Some(ToastAction {
        label: "Open".to_owned(),
        action: DEEP_LINK_CONFIRM_ACTION.to_owned(),
        payload: token.clone(),
        expires_at_ms,
    });
    PendingDeepLinkConfirm {
        cwd,
        token,
        expires_at_ms,
        reapply_after_boot,
    }
}

/// Validates a clicked toast action against the pending confirmation state and visible toast text,
/// returning `ClientIntent::NewSession { cwd }` only when the token, prompt text, and TTL match.
pub fn confirm_deep_link_open_toast(
    app: &mut VfWebApp,
    pending: &mut Option<PendingDeepLinkConfirm>,
    action: &str,
    payload: &str,
    now_ms: u64,
) -> Option<ClientIntent> {
    if action != DEEP_LINK_CONFIRM_ACTION {
        return None;
    }
    if expire_deep_link_open_confirm_if_needed(app, pending, now_ms) {
        return None;
    }
    if app.state.toast_action.as_ref().is_some_and(|act| {
        act.action == DEEP_LINK_CONFIRM_ACTION
            && act.payload == payload
            && now_ms >= act.expires_at_ms
    }) {
        app.state.toast = None;
        app.state.toast_action = None;
        return None;
    }
    let matches_toast = app.state.toast_action.as_ref().is_some_and(|act| {
        act.action == DEEP_LINK_CONFIRM_ACTION
            && act.payload == payload
            && now_ms < act.expires_at_ms
    });
    let matches_pending = pending.as_ref().is_some_and(|p| p.token == payload);
    if !matches_toast || !matches_pending {
        return None;
    }
    let matches_text = pending.as_ref().is_some_and(|p| {
        app.state
            .toast
            .as_ref()
            .is_some_and(|t| t.text == format_deep_link_open_prompt(&p.cwd))
    });
    if !matches_text {
        *pending = None;
        app.state.toast_action = None;
        return None;
    }
    let confirmed = pending.take()?;
    app.state.toast = None;
    app.state.toast_action = None;
    Some(ClientIntent::NewSession { cwd: confirmed.cwd })
}

/// Returns whether routing `link` creates a window, starts a new session, or prompts for workspace
/// confirmation, consuming the per-batch creation budget of one.
pub fn deep_link_consumes_batch_budget(link: &DeepLink, matched_existing_window: bool) -> bool {
    if link.requests_new_window() {
        return true;
    }
    match link {
        DeepLink::Session { .. } | DeepLink::Team { .. } => false,
        DeepLink::OpenWorkspace { .. } => !matched_existing_window,
        DeepLink::NewSession { .. } => true,
    }
}

/// Enforces the per-batch cap of at most one window-creating or session-creating deep link.
#[derive(Clone, Debug, Default)]
pub struct DeepLinkBatchLimiter {
    creation_used: bool,
}

impl DeepLinkBatchLimiter {
    /// Creates a limiter initialized with whether the cold-start link already spent the budget.
    pub fn with_creation_used(creation_used: bool) -> Self {
        Self { creation_used }
    }

    /// Returns `true` when `link` may execute, or `false` when the batch creation cap is reached.
    pub fn allow(&mut self, link: &DeepLink, matched_existing_window: bool) -> bool {
        if !deep_link_consumes_batch_budget(link, matched_existing_window) {
            return true;
        }
        if self.creation_used {
            return false;
        }
        self.creation_used = true;
        true
    }
}

/// Validates a raw deep link URL without performing any filesystem I/O.
/// Malformed or disallowed URLs return `SilentDrop` so untrusted callers cannot steal focus.
pub fn classify_raw_deep_link(raw: &str) -> DeepLinkDispatchDecision {
    match crate::deep_link::parse_deep_link(raw) {
        Ok(link) => DeepLinkDispatchDecision::Route(link),
        Err(err) => DeepLinkDispatchDecision::SilentDrop(err),
    }
}

/// Picks the most-recently-used existing window that already shows `link`.
/// Returns `None` when `link` requests a new window or creates a new session.
pub fn match_existing_window_for_deep_link<'a, Id: Copy>(
    order_mru: impl IntoIterator<Item = Id>,
    candidates: impl Fn(Id) -> Option<WindowDeepLinkSummary<'a>>,
    link: &DeepLink,
) -> Option<Id> {
    match link {
        DeepLink::Session {
            uid,
            new_window: false,
            ..
        } => order_mru.into_iter().find(|&id| {
            candidates(id).is_some_and(|s| {
                s.active_team_id.is_none() && s.active_session_uid == Some(uid.as_str())
            })
        }),
        DeepLink::Team {
            team_id,
            new_window: false,
        } => order_mru
            .into_iter()
            .find(|&id| candidates(id).is_some_and(|s| s.active_team_id == Some(*team_id))),
        DeepLink::OpenWorkspace {
            path,
            new_window: false,
        } => {
            let target = normalize_workspace_path(path);
            order_mru.into_iter().find(|&id| {
                candidates(id).is_some_and(|s| {
                    s.active_team_id.is_none()
                        && s.workspace_root.map(normalize_workspace_path) == Some(target)
                })
            })
        }
        DeepLink::Session {
            new_window: true, ..
        }
        | DeepLink::Team {
            new_window: true, ..
        }
        | DeepLink::OpenWorkspace {
            new_window: true, ..
        }
        | DeepLink::NewSession { .. } => None,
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
    pub(super) fn from_app(app: &VfWebApp, window_focused: bool) -> Self {
        let approvals = app.state.pending_approvals().len();
        let questions = app.state.pending_questions.len();
        let team_questions = app
            .team
            .as_ref()
            .map_or(0, |t| usize::from(t.latest_question().is_some()));
        let pending_local = approvals
            .saturating_add(app.state.active_sandbox_denials().len())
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

pub(super) struct ClickTracker {
    last_time: Option<Instant>,
    last_pos: (f32, f32),
    count: u8,
}

impl ClickTracker {
    pub(super) fn new() -> Self {
        Self {
            last_time: None,
            last_pos: (0.0, 0.0),
            count: 0,
        }
    }

    pub(super) fn register(&mut self, x: f32, y: f32) -> u8 {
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

pub(super) fn percent_encode(raw: &str) -> String {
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

pub(super) fn map_key_name(key: &Key) -> Option<String> {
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

pub(super) fn apply_clock_offset(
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
