use std::collections::BTreeMap;

use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, HitHoverStyle, ICON_STROKE, IconId, SceneBuilder, SurfaceTier};
use vf_gpui::text::{TextMeasurer, TypeMetrics};
use vf_gpui::theme::{Color, ThemeMode, ThemeTokenStore};

/// Button styles of section 3.3 used by host chrome.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ButtonKind {
    Primary,
    Secondary,
    Ghost,
    /// Ghost button whose label sits on an `accent` fill.
    GhostOnAccent,
}

/// Content selected by the host. Text always remains literal.
pub enum ControlLabel {
    Text(String),
    Icon(IconId),
}

impl From<&str> for ControlLabel {
    fn from(text: &str) -> Self {
        Self::Text(text.to_owned())
    }
}

impl From<String> for ControlLabel {
    fn from(text: String) -> Self {
        Self::Text(text)
    }
}

impl From<&String> for ControlLabel {
    fn from(text: &String) -> Self {
        Self::Text(text.clone())
    }
}

impl From<IconId> for ControlLabel {
    fn from(icon: IconId) -> Self {
        Self::Icon(icon)
    }
}

pub(crate) const CONTROL_ICON_SIZE: f32 = 16.0;

fn icon_on_line(
    scene: &mut SceneBuilder,
    id: IconId,
    x: f32,
    y: f32,
    line_height: f32,
    color: Color,
) {
    scene.icon(
        id,
        Rect::new(
            x,
            y + (line_height - CONTROL_ICON_SIZE) * 0.5,
            CONTROL_ICON_SIZE,
            CONTROL_ICON_SIZE,
        ),
        color,
        ICON_STROKE,
    );
}

/// Draws one line of text.
#[allow(clippy::too_many_arguments)]
pub fn label(
    scene: &mut SceneBuilder,
    x: f32,
    y: f32,
    text: impl Into<String>,
    color: Color,
    tm: TypeMetrics,
    weight: FontWeight,
    max_w: f32,
) {
    scene.text(
        x,
        y,
        text,
        color,
        tm.size,
        tm.line_height,
        tm.mono,
        weight,
        false,
        Some(max_w.max(0.0)),
    );
}

/// Draws one line of monospaced text or an explicit vector icon.
#[allow(clippy::too_many_arguments)]
pub fn mono_label(
    scene: &mut SceneBuilder,
    x: f32,
    y: f32,
    content: impl Into<ControlLabel>,
    color: Color,
    tm: TypeMetrics,
    weight: FontWeight,
    max_w: f32,
) {
    match content.into() {
        ControlLabel::Text(text) => scene.text(
            x,
            y,
            text,
            color,
            tm.size,
            tm.line_height,
            true,
            weight,
            false,
            Some(max_w.max(0.0)),
        ),
        ControlLabel::Icon(id) if max_w >= CONTROL_ICON_SIZE => {
            icon_on_line(scene, id, x, y, tm.line_height, color);
        }
        ControlLabel::Icon(_) => {}
    }
}

/// Drawn keycaps in the platform form. The host reports whether Control is the primary modifier.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Keycaps {
    control_is_mod: bool,
}

impl Keycaps {
    pub fn new(control_is_mod: bool) -> Self {
        Self { control_is_mod }
    }

    /// Formats a chord written with the names `Mod`, `Shift`, `Alt`, `Ctrl` and `Enter`, such as
    /// `Mod+Shift+Enter`. macOS gets `⌘⇧↵` and other platforms get `Ctrl+Shift+↵`.
    pub fn chord(self, chord: &str) -> String {
        let keys = chord.split('+').map(|key| match (key, self.control_is_mod) {
            ("Enter", _) => "↵",
            ("Mod", false) => "⌘",
            ("Shift", false) => "⇧",
            ("Alt", false) => "⌥",
            ("Ctrl", false) => "⌃",
            ("Mod", true) => "Ctrl",
            (key, _) => key,
        });
        if self.control_is_mod {
            keys.collect::<Vec<_>>().join("+")
        } else {
            keys.collect()
        }
    }
}

/// Registers a clickable region.
pub fn hit(scene: &mut SceneBuilder, rect: Rect, action: &str, payload: impl Into<String>) {
    let payload = payload.into();
    scene.push_hit(HitRegion {
        id: if payload.is_empty() {
            action.to_owned()
        } else {
            format!("{action}:{payload}")
        },
        rect,
        cursor: CursorKind::Pointer,
        action: action.to_owned(),
        payload,
    });
}

/// Registers a clickable region that paints hover and press in `style`.
pub fn hit_styled(
    scene: &mut SceneBuilder,
    rect: Rect,
    action: &str,
    payload: impl Into<String>,
    style: HitHoverStyle,
) {
    let payload = payload.into();
    let id = if payload.is_empty() {
        action.to_owned()
    } else {
        format!("{action}:{payload}")
    };
    scene.set_hit_hover(&id, style);
    hit(scene, rect, action, payload);
}

/// Registers a clickable region together with its hover tooltip metadata.
pub fn hit_with_tooltip(
    scene: &mut SceneBuilder,
    rect: Rect,
    action: &str,
    payload: impl Into<String>,
    label: impl Into<String>,
    keycap: Option<&str>,
) {
    let payload = payload.into();
    let id = if payload.is_empty() {
        action.to_owned()
    } else {
        format!("{action}:{payload}")
    };
    scene.tooltip(id.clone(), label, keycap);
    scene.push_hit(HitRegion {
        id,
        rect,
        cursor: CursorKind::Pointer,
        action: action.to_owned(),
        payload,
    });
}

/// Registers a region that does nothing on click but names why on hover, such as a key that is
/// unavailable now.
pub fn inert_with_tooltip(scene: &mut SceneBuilder, rect: Rect, id: &str, action: &str, label: &str) {
    scene.tooltip(id.to_owned(), label, None);
    scene.push_hit(HitRegion {
        id: id.to_owned(),
        rect,
        cursor: CursorKind::Default,
        action: action.to_owned(),
        payload: String::new(),
    });
}

/// Registers a region that swallows clicks so they do not reach what lies below.
pub fn block_hits(scene: &mut SceneBuilder, rect: Rect, action: &str) {
    scene.push_hit(HitRegion {
        id: action.to_owned(),
        rect,
        cursor: CursorKind::Default,
        action: action.to_owned(),
        payload: String::new(),
    });
}

/// Draws a focus ring 2 px outside `rect` with a 1 px gap.
pub fn focus_ring(scene: &mut SceneBuilder, theme: &ThemeTokenStore, mode: ThemeMode, rect: Rect) {
    let radius = theme.geometry().capsule(rect.h + 6.0);
    scene.stroke_rect(
        Rect::new(rect.x - 3.0, rect.y - 3.0, rect.w + 6.0, rect.h + 6.0),
        theme.color(mode, "accent"),
        2.0,
        radius,
        false,
    );
}

/// Width of a button with `text` at `tm` and horizontal padding of 2.5u. Labels are medium weight.
pub fn button_width(measurer: &dyn TextMeasurer, text: &str, tm: TypeMetrics, u: f32) -> f32 {
    measurer.measure_weighted(text, tm.size, false, FontWeight::Medium) + 5.0 * u
}

/// Draws a host button and returns its rect.
#[allow(clippy::too_many_arguments)]
pub fn button(
    scene: &mut SceneBuilder,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    rect: Rect,
    content: impl Into<ControlLabel>,
    tm: TypeMetrics,
    kind: ButtonKind,
    focused: bool,
    disabled: bool,
) -> Rect {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let (fill, fg) = match kind {
        ButtonKind::Primary => (
            Some(theme.color(mode, "accent-fill")),
            theme.color(mode, "on-accent"),
        ),
        ButtonKind::Secondary => (Some(theme.color(mode, "well")), theme.color(mode, "ink")),
        ButtonKind::Ghost => (None, theme.color(mode, "ink-3")),
        ButtonKind::GhostOnAccent => (None, theme.color(mode, "accent-ink")),
    };
    let alpha = if disabled { 0.5 } else { 1.0 };
    if kind == ButtonKind::Secondary && !disabled {
        scene.surface(rect, geom.capsule(rect.h), SurfaceTier::CardRaised, theme, mode);
    } else if let Some(fill) = fill {
        scene.fill_rect(rect, fill.faded(alpha), geom.capsule(rect.h));
        if kind == ButtonKind::Secondary {
            scene.stroke_rect(
                rect,
                theme.color(mode, "sep").faded(alpha),
                0.5,
                geom.capsule(rect.h),
                false,
            );
        }
    }
    if focused && !disabled {
        focus_ring(scene, theme, mode, rect);
    }
    let ty = rect.y + ((rect.h - tm.line_height) * 0.5).max(0.0);
    match content.into() {
        ControlLabel::Text(text) => label(
            scene,
            rect.x + 2.5 * u,
            ty,
            text,
            fg.faded(alpha),
            tm,
            FontWeight::Medium,
            rect.w - 4.0 * u,
        ),
        ControlLabel::Icon(id) if rect.w.min(rect.h) >= CONTROL_ICON_SIZE => {
            let x = rect.x + (rect.w - CONTROL_ICON_SIZE) * 0.5;
            icon_on_line(scene, id, x, rect.y, rect.h, fg.faded(alpha));
        }
        ControlLabel::Icon(_) => {}
    }
    rect
}

/// Hover style of a `button` of `kind` drawn in `rect`: solid for the primary button, neutral for
/// the others, at the button's own radius.
pub fn button_hover(theme: &ThemeTokenStore, rect: Rect, kind: ButtonKind) -> HitHoverStyle {
    let radius = theme.geometry().capsule(rect.h);
    match kind {
        ButtonKind::Primary => HitHoverStyle::Solid { radius },
        ButtonKind::Secondary | ButtonKind::Ghost | ButtonKind::GhostOnAccent => {
            HitHoverStyle::Neutral { radius }
        }
    }
}

/// Linear interpolation of two rects with an ease out curve.
pub fn lerp_rect(from: Rect, to: Rect, t: f32) -> Rect {
    let t = t.clamp(0.0, 1.0);
    let e = 1.0 - (1.0 - t) * (1.0 - t) * (1.0 - t);
    Rect::new(
        from.x + (to.x - from.x) * e,
        from.y + (to.y - from.y) * e,
        from.w + (to.w - from.w) * e,
        from.h + (to.h - from.h) * e,
    )
}

/// Tracks open entrance animations for floating overlays (popovers, menus, dialogs, toasts).
/// Entrance is 150 ms ease-out cubic; closing is instant so hit targets release on frame 1.
#[derive(Clone, Debug, Default)]
pub struct OverlayAnimator {
    opened_at: BTreeMap<&'static str, (u64, u32)>,
    reduced_motion: bool,
}

impl OverlayAnimator {
    const DURATION_MS: f32 = 150.0;

    pub fn set_reduced_motion(&mut self, reduced: bool) {
        self.reduced_motion = reduced;
    }

    /// Synchronizes whether `key` is currently open and returns eased entrance progress `0.0..=1.0`.
    pub fn sync(&mut self, key: &'static str, open: bool, now_ms: u64) -> f32 {
        if !open {
            self.opened_at.remove(key);
            return 0.0;
        }
        let entry = self.opened_at.entry(key).or_insert((now_ms, 0));
        if self.reduced_motion {
            entry.1 = 10;
            return 1.0;
        }
        let elapsed_wall = now_ms.saturating_sub(entry.0) as f32;
        let elapsed_frames = (entry.1 as f32) * 16.0;
        let elapsed = elapsed_wall.max(elapsed_frames);
        if elapsed < Self::DURATION_MS {
            entry.1 = entry.1.saturating_add(1);
        }
        let t = (elapsed / Self::DURATION_MS).clamp(0.0, 1.0);
        1.0 - (1.0 - t) * (1.0 - t) * (1.0 - t)
    }

    /// Returns `true` while any open overlay is still in its 150 ms entrance transition.
    pub fn is_animating(&self, now_ms: u64) -> bool {
        if self.reduced_motion {
            return false;
        }
        self.opened_at.values().any(|&(start, frames)| {
            let elapsed = (now_ms.saturating_sub(start) as f32).max((frames as f32) * 16.0);
            elapsed < Self::DURATION_MS
        })
    }

    /// Pushes a subtle translate + scale + alpha entrance layer for `rect`.
    /// `slide_y` is the starting vertical offset in CSS px (positive slides up, negative slides down).
    pub fn push_overlay_layer(
        scene: &mut SceneBuilder,
        rect: Rect,
        progress: f32,
        slide_y: f32,
    ) -> bool {
        if progress >= 0.999 {
            return false;
        }
        let alpha = (0.15 + 0.85 * progress).clamp(0.0, 1.0);
        let scale = 0.97 + 0.03 * progress;
        let offset_y = slide_y * (1.0 - progress);
        let origin = (rect.x + rect.w * 0.5, rect.y + rect.h * 0.5);
        scene.push_layer(alpha, scale, origin, (0.0, offset_y));
        true
    }
}

#[derive(Clone, Debug)]
struct PresenceEntry {
    opened_at: u64,
    closed_at: Option<u64>,
    start_progress: f32,
    seen: bool,
}

/// String-keyed presence animator with configurable enter/exit durations and automatic GC.
#[derive(Clone, Debug)]
pub struct KeyedPresenceAnimator {
    entries: BTreeMap<String, PresenceEntry>,
    enter_ms: u64,
    exit_ms: u64,
    reduced_motion: bool,
}

impl Default for KeyedPresenceAnimator {
    fn default() -> Self {
        Self::new(crate::tokens::M_ENTER, crate::tokens::M_EXIT)
    }
}

impl KeyedPresenceAnimator {
    pub fn new(enter_ms: u64, exit_ms: u64) -> Self {
        Self {
            entries: BTreeMap::new(),
            enter_ms,
            exit_ms,
            reduced_motion: false,
        }
    }

    pub fn set_reduced_motion(&mut self, reduced: bool) {
        self.reduced_motion = reduced;
    }

    pub fn begin_frame(&mut self) {
        for entry in self.entries.values_mut() {
            entry.seen = false;
        }
    }

    fn ease_out_cubic(elapsed: u64, duration: u64) -> f32 {
        if duration == 0 {
            return 1.0;
        }
        let t = (elapsed as f32 / duration as f32).clamp(0.0, 1.0);
        1.0 - (1.0 - t) * (1.0 - t) * (1.0 - t)
    }

    fn smoothstep(elapsed: u64, duration: u64) -> f32 {
        if duration == 0 {
            return 1.0;
        }
        let t = (elapsed as f32 / duration as f32).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    fn entry_progress(&self, entry: &PresenceEntry, now_ms: u64) -> f32 {
        if let Some(closed_at) = entry.closed_at {
            if self.reduced_motion || self.exit_ms == 0 {
                return 0.0;
            }
            let elapsed = now_ms.saturating_sub(closed_at);
            if elapsed >= self.exit_ms {
                0.0
            } else {
                (entry.start_progress * (1.0 - Self::smoothstep(elapsed, self.exit_ms)))
                    .clamp(0.0, 1.0)
            }
        } else if self.reduced_motion || self.enter_ms == 0 {
            1.0
        } else {
            let elapsed = now_ms.saturating_sub(entry.opened_at);
            let eased = Self::ease_out_cubic(elapsed, self.enter_ms);
            (entry.start_progress + (1.0 - entry.start_progress) * eased).clamp(0.0, 1.0)
        }
    }

    /// Synchronizes `key` presence and returns its current progress `0.0..=1.0`.
    pub fn sync(&mut self, key: &str, present: bool, now_ms: u64) -> f32 {
        if present {
            let cur_if_reopening = self.entries.get(key).and_then(|entry| {
                entry
                    .closed_at
                    .map(|_| self.entry_progress(entry, now_ms))
            });
            let entry = self
                .entries
                .entry(key.to_owned())
                .or_insert_with(|| PresenceEntry {
                    opened_at: now_ms,
                    closed_at: None,
                    start_progress: 0.0,
                    seen: true,
                });
            entry.seen = true;
            if let Some(cur) = cur_if_reopening {
                entry.closed_at = None;
                entry.opened_at = now_ms;
                entry.start_progress = cur;
            }
            let cloned = entry.clone();
            self.entry_progress(&cloned, now_ms)
        } else if let Some(cur) = self.entries.get(key).map(|e| {
            if e.closed_at.is_none() {
                Some(self.entry_progress(e, now_ms))
            } else {
                None
            }
        }) {
            if let Some(entry) = self.entries.get_mut(key) {
                entry.seen = true;
                if let Some(start_progress) = cur {
                    entry.closed_at = Some(now_ms);
                    entry.start_progress = start_progress;
                }
                let cloned = entry.clone();
                self.entry_progress(&cloned, now_ms)
            } else {
                0.0
            }
        } else {
            0.0
        }
    }

    /// Returns the current progress `0.0..=1.0` for `key` if tracked.
    pub fn progress(&self, key: &str, now_ms: u64) -> f32 {
        self.entries
            .get(key)
            .map_or(0.0, |entry| self.entry_progress(entry, now_ms))
    }

    /// Marks unseen entries as exiting and garbage-collects expired exit entries.
    pub fn end_frame(&mut self, now_ms: u64) {
        let reduced = self.reduced_motion;
        let exit_ms = self.exit_ms;
        let unseen_starts: Vec<(String, f32)> = self
            .entries
            .iter()
            .filter(|(_, e)| !e.seen && e.closed_at.is_none())
            .map(|(k, e)| (k.clone(), self.entry_progress(e, now_ms)))
            .collect();
        for (key, start_progress) in unseen_starts {
            if let Some(entry) = self.entries.get_mut(&key) {
                entry.closed_at = Some(now_ms);
                entry.start_progress = start_progress;
            }
        }
        self.entries.retain(|_, entry| match entry.closed_at {
            None => true,
            Some(closed_at) => !reduced && exit_ms > 0 && now_ms < closed_at.saturating_add(exit_ms),
        });
    }

    /// Returns `true` while any entry is still entering or exiting.
    pub fn is_animating(&self, now_ms: u64) -> bool {
        if self.reduced_motion {
            return false;
        }
        self.entries.values().any(|entry| match entry.closed_at {
            Some(closed_at) => self.exit_ms > 0 && now_ms < closed_at.saturating_add(self.exit_ms),
            None => self.enter_ms > 0 && now_ms < entry.opened_at.saturating_add(self.enter_ms),
        })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn contains(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }
}

/// Verifies that the overlay surface whose hit region has `overlay_action` owns every point it
/// covers. Each region drawn after the surface that touches it must carry one of
/// `allowed_actions` and stay inside it, and on a 5 by 5 grid the topmost hit is the surface or
/// one of those regions, so nothing underneath or drawn later takes a click through it. The
/// overlay canvas must paint a fill or glass panel on the surface's bounds. `layer_after` is the
/// builder's layer once the overlay is drawn, when the caller drew it on its own builder, and it
/// must be back on the content layer.
#[cfg(test)]
pub fn assert_overlay_wins_hit_and_restores_layer(
    frame: &vf_gpui::scene::SceneFrame,
    overlay_action: &str,
    allowed_actions: &[&str],
    layer_after: Option<vf_gpui::scene::LayerId>,
) {
    use vf_gpui::scene::DrawCommand;
    let regions = &frame.hit_regions;
    let Some(surface_ix) = regions.iter().rposition(|r| r.action == overlay_action) else {
        panic!("{overlay_action}: no hit region");
    };
    let surface = regions[surface_ix].rect;
    let near = |a: f32, b: f32| (a - b).abs() <= 1.0;
    let panel = frame.overlay.iter().any(|c| match c {
        DrawCommand::FillRect { rect, .. } | DrawCommand::Glass { rect, .. } => {
            near(rect.x, surface.x) && near(rect.y, surface.y) && near(rect.w, surface.w) && near(rect.h, surface.h)
        }
        _ => false,
    });
    assert!(panel, "{overlay_action}: the overlay canvas paints no panel on {surface:?}");
    let inside = |r: Rect| {
        r.x >= surface.x - 0.5
            && r.y >= surface.y - 0.5
            && r.x + r.w <= surface.x + surface.w + 0.5
            && r.y + r.h <= surface.y + surface.h + 0.5
    };
    let touch = surface.inset(0.5, 0.5);
    for r in &regions[surface_ix + 1..] {
        let meets = r.rect.x < touch.x + touch.w
            && touch.x < r.rect.x + r.rect.w
            && r.rect.y < touch.y + touch.h
            && touch.y < r.rect.y + r.rect.h;
        if meets {
            assert!(
                allowed_actions.contains(&r.action.as_str()) && inside(r.rect),
                "{overlay_action}: {} at {:?} is drawn over the surface",
                r.action,
                r.rect
            );
        }
    }
    let inner = surface.inset(1.0, 1.0);
    for i in 0..5 {
        for j in 0..5 {
            let x = inner.x + inner.w * i as f32 / 4.0;
            let y = inner.y + inner.h * j as f32 / 4.0;
            let top = regions
                .iter()
                .enumerate()
                .rev()
                .find(|(_, r)| r.rect.contains(x, y));
            let Some((ix, top)) = top else {
                panic!("{overlay_action}: ({x}, {y}) hits nothing");
            };
            let owned = ix == surface_ix || (ix > surface_ix && allowed_actions.contains(&top.action.as_str()));
            assert!(owned, "{overlay_action}: ({x}, {y}) goes through to {}", top.action);
        }
    }
    if let Some(layer) = layer_after {
        assert_eq!(layer, vf_gpui::scene::LayerId::Content, "{overlay_action}: the caller's layer is not given back");
    }
}

/// Verifies that all deduplicated chrome text in `frame` (optionally scoped to `region`,
/// skipping monospaced text, non-alphabetic tokens, and `fixture_data`) belongs to `allowed_labels`.
#[cfg(test)]
pub fn assert_chrome_copy_whitelist(
    frame: &vf_gpui::scene::SceneFrame,
    region: Option<Rect>,
    fixture_data: &[&str],
    allowed_labels: &[&str],
) {
    use std::collections::BTreeSet;
    use vf_gpui::scene::DrawCommand;

    let mut chrome_texts = BTreeSet::new();
    for cmd in frame.commands.iter().chain(frame.overlay.iter()) {
        let (x, y, raw, mono) = match cmd {
            DrawCommand::Text {
                x, y, text, mono, ..
            } => (*x, *y, text.trim(), *mono),
            DrawCommand::TextRun {
                x,
                baseline,
                text,
                mono,
                ..
            } => (*x, *baseline, text.trim(), *mono),
            _ => continue,
        };
        if let Some(r) = region
            && !r.contains(x, y)
        {
            continue;
        }
        if raw.is_empty() || mono || !raw.chars().any(char::is_alphabetic) {
            continue;
        }
        if fixture_data.iter().any(|token| !token.is_empty() && raw == token.trim()) {
            continue;
        }
        chrome_texts.insert(raw.to_owned());
    }

    let disallowed: Vec<&str> = chrome_texts
        .iter()
        .map(String::as_str)
        .filter(|label| !allowed_labels.contains(label))
        .collect();
    assert!(
        disallowed.is_empty(),
        "unexpected chrome copy outside whitelist: {disallowed:?}"
    );
}

/// Smooth 60 fps typewriter catch-up state machine for live streaming text.
/// Snaps immediately on completion or when `reduced_motion` is enabled.
#[derive(Clone, Debug, Default)]
pub struct StreamingReveal {
    active_key: Option<(i64, u64)>,
    revealed_chars: f32,
    target_chars: usize,
    streaming: bool,
    last_tick_ms: Option<u64>,
    reduced_motion: bool,
}

impl StreamingReveal {
    const BASE_CHARS_PER_SEC: f32 = 95.0;
    const CATCHUP_RATE: f32 = 42.0;

    pub fn set_reduced_motion(&mut self, reduced: bool) {
        self.reduced_motion = reduced;
        if reduced {
            self.revealed_chars = self.target_chars as f32;
        }
    }

    /// Syncs the state machine with the active streaming reply `(run_id, epoch, full_text, streaming)`.
    /// Returns the UTF-8 prefix slice to display on this frame.
    pub fn reveal<'a>(
        &mut self,
        key: Option<(i64, u64)>,
        text: &'a str,
        streaming: bool,
        now_ms: u64,
    ) -> &'a str {
        self.streaming = streaming;
        let Some(key) = key else {
            self.active_key = None;
            self.revealed_chars = 0.0;
            self.target_chars = 0;
            self.last_tick_ms = None;
            return text;
        };
        let total_chars = text.chars().count();
        if self.active_key != Some(key) || total_chars < (self.revealed_chars as usize) {
            self.active_key = Some(key);
            self.revealed_chars = if streaming && !self.reduced_motion {
                0.0
            } else {
                total_chars as f32
            };
            self.last_tick_ms = Some(now_ms);
        }
        self.target_chars = total_chars;
        if !streaming || self.reduced_motion {
            self.revealed_chars = total_chars as f32;
            self.last_tick_ms = Some(now_ms);
            return text;
        }
        let dt_s = self
            .last_tick_ms
            .map_or(0.016, |prev| now_ms.saturating_sub(prev).min(100) as f32 / 1000.0);
        self.last_tick_ms = Some(now_ms);
        let backlog = (total_chars as f32 - self.revealed_chars).max(0.0);
        if backlog > 0.0 {
            let step = (Self::BASE_CHARS_PER_SEC + backlog * Self::CATCHUP_RATE) * dt_s;
            self.revealed_chars = (self.revealed_chars + step.max(1.0)).min(total_chars as f32);
        }
        let count = (self.revealed_chars.ceil() as usize).min(total_chars);
        if count >= total_chars {
            text
        } else {
            let end_byte = text
                .char_indices()
                .nth(count)
                .map_or(text.len(), |(idx, _)| idx);
            &text[..end_byte]
        }
    }

    /// Returns `true` while characters are catching up or a live stream is pulsing its caret.
    pub fn is_animating(&self) -> bool {
        if self.reduced_motion {
            return false;
        }
        self.streaming || (self.revealed_chars as usize) < self.target_chars
    }

    /// Smooth alpha (`0.28..=1.0`) for the streaming caret pulse.
    pub fn caret_alpha(&self, now_ms: u64) -> f32 {
        if self.reduced_motion {
            return 0.85;
        }
        let phase = (now_ms as f32 / 1000.0) * std::f32::consts::TAU * 1.1;
        0.28 + 0.72 * (0.5 + 0.5 * phase.cos())
    }
}

/// Formats a byte count as `B`, `KB` or `MB` with one decimal.
pub fn format_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

/// Formats a local clock value in milliseconds as `HH:MM`.
pub fn format_clock(local_ms: u64) -> String {
    let minutes = (local_ms / 60_000) % (24 * 60);
    format!("{:02}:{:02}", minutes / 60, minutes % 60)
}

/// First `n` characters of a hash.
pub fn short_hash(hash: &str, n: usize) -> String {
    hash.chars().take(n).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keycaps_use_the_platform_form() {
        let mac = Keycaps::new(false);
        let ctrl = Keycaps::new(true);
        let cases = [
            ("Mod+Enter", "⌘↵", "Ctrl+↵"),
            ("Mod+Shift+Enter", "⌘⇧↵", "Ctrl+Shift+↵"),
            ("Mod+K", "⌘K", "Ctrl+K"),
            ("Mod+N", "⌘N", "Ctrl+N"),
            ("Mod+Z", "⌘Z", "Ctrl+Z"),
            ("Alt+Enter", "⌥↵", "Alt+↵"),
            ("Enter", "↵", "↵"),
        ];
        for (chord, want_mac, want_ctrl) in cases {
            assert_eq!(mac.chord(chord), want_mac, "{chord} on macOS");
            assert_eq!(ctrl.chord(chord), want_ctrl, "{chord} elsewhere");
        }
        assert_eq!(Keycaps::default(), mac, "a host that reports nothing gets the macOS form");
    }

    #[test]
    fn button_hover_follows_button_kind_and_radius() {
        let theme = ThemeTokenStore::default();
        let r = Rect::new(0.0, 0.0, 96.0, 32.0);
        let radius = theme.geometry().capsule(r.h);
        assert_eq!(button_hover(&theme, r, ButtonKind::Primary), HitHoverStyle::Solid { radius });
        for kind in [ButtonKind::Secondary, ButtonKind::Ghost, ButtonKind::GhostOnAccent] {
            assert_eq!(button_hover(&theme, r, kind), HitHoverStyle::Neutral { radius });
        }
    }

    #[test]
    fn formatters_cover_sizes_clock_and_hash_prefix() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(1843), "1.8 KB");
        assert_eq!(format_bytes(3 * 1024 * 1024), "3.0 MB");
        assert_eq!(format_clock((12 * 60 + 3) * 60_000), "12:03");
        assert_eq!(format_clock(((24 + 1) * 60 + 5) * 60_000), "01:05");
        assert_eq!(short_hash("a41d0c9e77", 8), "a41d0c9e");
        let mid = lerp_rect(
            Rect::new(0.0, 0.0, 100.0, 100.0),
            Rect::new(100.0, 0.0, 200.0, 100.0),
            1.0,
        );
        assert_eq!(mid, Rect::new(100.0, 0.0, 200.0, 100.0));
    }

    #[test]
    fn keyed_presence_animator_lifecycle_gc_and_hits_inert() {
        let mut anim = KeyedPresenceAnimator::new(160, 100);
        anim.begin_frame();
        let p0 = anim.sync("row:1", true, 1_000);
        assert_eq!(p0, 0.0);
        anim.end_frame(1_000);
        assert!(anim.is_animating(1_000));
        assert!(anim.contains("row:1"));

        anim.begin_frame();
        let p1 = anim.sync("row:1", true, 1_160);
        assert!((p1 - 1.0).abs() < 1e-6);
        anim.end_frame(1_160);
        assert!(!anim.is_animating(1_160));

        // Begin exit
        anim.begin_frame();
        let p_exit = anim.sync("row:1", false, 1_200);
        assert!((p_exit - 1.0).abs() < 1e-6);
        anim.end_frame(1_200);
        assert!(anim.is_animating(1_250));
        assert!(anim.contains("row:1"));

        // After exit completes, end_frame GCs the key and is_animating returns false.
        anim.begin_frame();
        anim.end_frame(1_300);
        assert!(!anim.contains("row:1"));
        assert!(!anim.is_animating(1_300));

        // Mid-flight reversal preserves continuous progress without jumping to 0 or 1.
        anim.begin_frame();
        let _ = anim.sync("row:rev", true, 2_000);
        anim.end_frame(2_000);
        anim.begin_frame();
        let mid_enter = anim.sync("row:rev", true, 2_080);
        assert!(mid_enter > 0.5 && mid_enter < 1.0);
        let reverse_exit = anim.sync("row:rev", false, 2_080);
        assert!((reverse_exit - mid_enter).abs() < 1e-5);
        anim.end_frame(2_080);
        let mid_exit = anim.progress("row:rev", 2_130);
        assert!(mid_exit > 0.0 && mid_exit < mid_enter);
        anim.begin_frame();
        let reverse_enter = anim.sync("row:rev", true, 2_130);
        assert!((reverse_enter - mid_exit).abs() < 1e-5);
        anim.end_frame(2_130);

        // with_hits_inert suppresses HitRegion registration only within the closure.
        let mut scene = SceneBuilder::new(800.0, 600.0, 1.0);
        scene.with_hits_inert(|scene| {
            hit(scene, Rect::new(10.0, 10.0, 40.0, 24.0), "test:inert", "");
            scene.tooltip("test:inert", "Should not register", None);
        });
        assert_eq!(scene.hit_count(), 0);
        hit(&mut scene, Rect::new(10.0, 10.0, 40.0, 24.0), "test:live", "");
        assert_eq!(scene.hit_count(), 1);
        let frame = scene.finish();
        assert!(!frame.tooltips.contains_key("test:inert"));
    }

    #[test]
    fn all_icon_ids_match_boot_js_icons_map() {
        let boot_js = include_str!("../../../boot.js");
        let Some(start) = boot_js.find("const ICON_PATHS = {") else {
            panic!("ICON_PATHS not found in web/boot.js");
        };
        let rest = &boot_js[start..];
        let Some(end) = rest.find("};") else {
            panic!("ICON_PATHS closing brace not found in web/boot.js");
        };
        let block = &rest[..end];
        let js_keys: std::collections::BTreeSet<&str> = block
            .lines()
            .filter_map(|line| {
                let trimmed = line.trim();
                let (key, _) = trimmed.split_once(':')?;
                if key.starts_with("const ") {
                    None
                } else {
                    Some(key.trim())
                }
            })
            .collect();

        for &id in IconId::ALL {
            let name = id.as_str();
            assert_eq!(
                serde_json::to_value(id)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_owned)),
                Some(name.to_owned())
            );
            assert!(
                js_keys.contains(name),
                "IconId::{id:?} ({name}) missing from web/boot.js ICON_PATHS"
            );
        }
    }

    #[test]
    fn chrome_copy_whitelist_allows_valid_labels_and_filters_fixture_data() {
        let mut scene = SceneBuilder::new(400.0, 200.0, 1.0);
        let tm = TypeMetrics {
            size: 11.0,
            line_height: 16.0,
            mono: false,
        };
        let mono_tm = TypeMetrics {
            size: 11.0,
            line_height: 16.0,
            mono: true,
        };
        label(&mut scene, 10.0, 10.0, "Send", Color::rgb(255, 255, 255), tm, FontWeight::Regular, 100.0);
        label(&mut scene, 10.0, 30.0, "model-alpha.gguf", Color::rgb(255, 255, 255), tm, FontWeight::Regular, 200.0);
        label(&mut scene, 10.0, 50.0, "42%", Color::rgb(255, 255, 255), tm, FontWeight::Regular, 50.0);
        label(&mut scene, 10.0, 70.0, "src/main.rs", Color::rgb(255, 255, 255), mono_tm, FontWeight::Regular, 100.0);
        let frame = scene.finish();
        assert_chrome_copy_whitelist(&frame, None, &["model-alpha.gguf"], &["Send"]);
    }

    #[test]
    #[should_panic(expected = "Slop helper explanation")]
    fn chrome_copy_whitelist_rejects_unregistered_text() {
        let mut scene = SceneBuilder::new(400.0, 200.0, 1.0);
        let tm = TypeMetrics {
            size: 11.0,
            line_height: 16.0,
            mono: false,
        };
        label(
            &mut scene,
            10.0,
            10.0,
            "Slop helper explanation",
            Color::rgb(255, 255, 255),
            tm,
            FontWeight::Regular,
            200.0,
        );
        let frame = scene.finish();
        assert_chrome_copy_whitelist(&frame, None, &[], &["Send"]);
    }
}
