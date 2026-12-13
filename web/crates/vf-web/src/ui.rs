use std::collections::BTreeMap;

use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder, SurfaceTier};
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
            Some(theme.color(mode, "accent")),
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
}
