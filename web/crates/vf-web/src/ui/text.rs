use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TypeMetrics;
use vf_gpui::theme::Color;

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

pub(super) fn icon_on_line(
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
    }
}
