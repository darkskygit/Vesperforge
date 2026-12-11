use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, SceneBuilder};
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

/// Draws one line of monospaced text.
#[allow(clippy::too_many_arguments)]
pub fn mono_label(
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
        true,
        weight,
        false,
        Some(max_w.max(0.0)),
    );
}

/// Registers a clickable region.
pub fn hit(scene: &mut SceneBuilder, rect: Rect, action: &str, payload: impl Into<String>) {
    let payload = payload.into();
    scene.push_hit(HitRegion {
        id: format!("{action}:{payload}"),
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
    let radius = theme.geometry().radius_sm() + 2.0;
    scene.stroke_rect(
        Rect::new(rect.x - 3.0, rect.y - 3.0, rect.w + 6.0, rect.h + 6.0),
        theme.color(mode, "ring"),
        2.0,
        radius,
        false,
    );
}

/// Width of a button with `text` at `tm` and horizontal padding of 2.5u.
pub fn button_width(measurer: &dyn TextMeasurer, text: &str, tm: TypeMetrics, u: f32) -> f32 {
    measurer.measure_width(text, tm.size, false) + 5.0 * u
}

/// Draws a host button and returns its rect.
#[allow(clippy::too_many_arguments)]
pub fn button(
    scene: &mut SceneBuilder,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    rect: Rect,
    text: &str,
    tm: TypeMetrics,
    kind: ButtonKind,
    focused: bool,
    disabled: bool,
) -> Rect {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let (fill, fg) = match kind {
        ButtonKind::Primary => (
            Some(theme.color(mode, "primary")),
            theme.color(mode, "primary-foreground"),
        ),
        ButtonKind::Secondary => (
            Some(theme.color(mode, "secondary")),
            theme.color(mode, "secondary-foreground"),
        ),
        ButtonKind::Ghost => (None, theme.color(mode, "muted-foreground")),
        ButtonKind::GhostOnAccent => (None, theme.color(mode, "accent-foreground")),
    };
    let alpha = if disabled { 0.5 } else { 1.0 };
    if let Some(fill) = fill {
        scene.fill_rect(rect, fill.with_alpha(alpha), geom.radius_sm());
    }
    if kind == ButtonKind::Secondary {
        scene.stroke_rect(
            rect,
            theme.color(mode, "border").with_alpha(alpha),
            1.0,
            geom.radius_sm(),
            false,
        );
    }
    if focused && !disabled {
        focus_ring(scene, theme, mode, rect);
    }
    let ty = rect.y + ((rect.h - tm.line_height) * 0.5).max(0.0);
    label(
        scene,
        rect.x + 2.5 * u,
        ty,
        text,
        fg.with_alpha(alpha),
        tm,
        FontWeight::Medium,
        rect.w - 4.0 * u,
    );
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
