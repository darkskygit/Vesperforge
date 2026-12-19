use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder, TextAlign};
use vf_gpui::selection::SpanBreak;
use vf_gpui::text::{TextMeasurer, TypeMetrics};
use vf_gpui::theme::Color;

use crate::tokens::truncate_end;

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

/// Draws one line of text centered on the height of `rect`, the standard entry for text inside a
/// single line control. `label` places text by its top edge for flowing lines.
#[allow(clippy::too_many_arguments)]
pub fn label_in(
    scene: &mut SceneBuilder,
    rect: Rect,
    text: impl Into<String>,
    color: Color,
    tm: TypeMetrics,
    weight: FontWeight,
    align: TextAlign,
) {
    scene.label(rect, text, color, tm.size, tm.mono, weight, align);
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

pub(crate) const META_GAP: f32 = 12.0;

#[derive(Clone, Copy)]
pub(crate) enum MetaOverflow {
    Ellipsis,
    Omit,
}

/// Draws short metadata items and returns the right edge of the last item drawn.
#[allow(clippy::too_many_arguments)]
pub(crate) fn meta_row(
    scene: &mut SceneBuilder,
    measure: &dyn TextMeasurer,
    rect: Rect,
    tm: TypeMetrics,
    items: impl IntoIterator<Item = (impl AsRef<str>, Color)>,
    overflow: MetaOverflow,
    selectable: bool,
    weight: FontWeight,
) -> f32 {
    let mut end = None;
    let start = scene.selectable_len();
    let measure_width = |text: &str| measure.measure_width(text, tm.size, tm.mono, weight);
    for (item, color) in items {
        let text = item.as_ref();
        if text.is_empty() {
            continue;
        }
        let x = end.map_or(rect.x, |end| end + META_GAP);
        let room = rect.x + rect.w - x;
        let width = measure_width(text);
        let shown;
        let (text, clipped) = if width <= room {
            (text, false)
        } else if matches!(overflow, MetaOverflow::Ellipsis)
            && room >= measure_width("…")
        {
            shown = truncate_end(measure, text, tm.size, tm.mono, weight, room);
            (shown.as_str(), true)
        } else {
            break;
        };
        if selectable {
            scene.selectable_break(start, SpanBreak::from_whitespace("  "));
            scene.selectable_text(
                Rect::new(x, rect.y, 0.0, tm.line_height),
                text, color, measure, tm, weight, false, Some(room),
            );
        } else {
            label(scene, x, rect.y, text, color, tm, weight, room);
        }
        end = Some(x + if clipped { measure_width(text).min(room) } else { width });
        if clipped {
            break;
        }
    }
    if selectable {
        scene.selectable_break(start, SpanBreak::Line);
    }
    end.unwrap_or(rect.x)
}

/// Converts character indices into adjacent UTF-8 byte ranges.
pub(crate) fn match_spans(text: &str, indices: &[usize]) -> Vec<(usize, usize)> {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    if indices.is_empty() {
        return spans;
    }
    for (i, (start, ch)) in text.char_indices().enumerate() {
        if indices.contains(&i) {
            let end = start + ch.len_utf8();
            match spans.last_mut() {
                Some((_, last_end)) if *last_end == start => *last_end = end,
                _ => spans.push((start, end)),
            }
        }
    }
    spans
}

/// Repaints the same line inside each match so shaping and advance stay stable.
pub(crate) fn match_label(
    scene: &mut SceneBuilder,
    measure: &dyn TextMeasurer,
    rect: Rect,
    text: &str,
    tm: TypeMetrics,
    spans: &[(usize, usize)],
    (ink, matched_ink): (Color, Color),
) -> f32 {
    let shown = truncate_end(measure, text, tm.size, tm.mono, FontWeight::Regular, rect.w);
    if shown.is_empty() {
        return rect.x;
    }
    let width = |text: &str| measure.measure_width(text, tm.size, tm.mono, FontWeight::Regular);
    let visible = if shown == text { shown.len() } else { shown.len() - '…'.len_utf8() };
    let paint = |scene: &mut SceneBuilder, color| {
        scene.text(rect.x, rect.y, &shown, color, tm.size, tm.line_height, tm.mono, FontWeight::Regular, false, None);
    };
    paint(scene, ink);
    let right_edge = rect.x + width(&shown);
    if ink == matched_ink {
        return right_edge;
    }
    for &(start, end) in spans {
        let (Some(before), Some(through)) = (
            text.get(..start.min(visible)),
            text.get(..end.min(visible)),
        ) else {
            continue;
        };
        if before.len() >= through.len() {
            continue;
        }
        let left = if before.is_empty() { -2.0 } else { width(before) };
        let right = if through == shown { width(&shown) + 2.0 } else { width(through) };
        if right > left {
            scene.push_clip(Rect::new(rect.x + left, rect.y, right - left, tm.line_height));
            paint(scene, matched_ink);
            scene.pop_clip();
        }
    }
    right_edge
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
    use vf_gpui::scene::DrawCommand;

    struct FixedWidth;

    impl TextMeasurer for FixedWidth {
        fn measure_width(&self, text: &str, _: f32, _: bool, weight: FontWeight) -> f32 {
            assert_eq!(weight, FontWeight::Regular);
            text.chars().count() as f32 * 8.0
        }
    }

    #[test]
    fn matching_repaints_the_whole_label_at_the_same_origin_and_weight() {
        let mut scene = SceneBuilder::new(200.0, 100.0, 2.0);
        let rect = Rect::new(10.0, 20.0, 180.0, 18.0);
        let title = "AV重试";
        let tm = crate::tokens::TypeRole::Ui.metrics();
        let ink = Color::rgb(90, 90, 90);
        let matched_ink = Color::rgb(20, 20, 20);
        let spans = match_spans(title, &[1, 2]);
        assert_eq!(spans, [(1, 5)]);
        let unfiltered = match_label(&mut scene, &FixedWidth, rect, title, tm, &[], (ink, matched_ink));
        let filtered = match_label(&mut scene, &FixedWidth, rect, title, tm, &spans, (ink, matched_ink));
        assert_eq!(unfiltered, filtered);
        let frame = scene.finish();
        let lines: Vec<_> = frame.commands.iter().filter_map(|command| match command {
            DrawCommand::Text { text, x, weight, color, .. } => Some((text.as_str(), *x, *weight, color.clone())),
            _ => None,
        }).collect();
        assert_eq!(lines, [(title, 10.0, 400, ink.to_css()), (title, 10.0, 400, ink.to_css()), (title, 10.0, 400, matched_ink.to_css())]);
    }

    #[test]
    fn meta_row_gaps_ignore_empty_items_and_copy_as_two_spaces() {
        let mut scene = SceneBuilder::new(200.0, 100.0, 2.0);
        scene.begin_selectable_text();
        let tm = crate::tokens::TypeRole::mono_meta();
        let ink = Color::rgb(90, 90, 90);
        let end = meta_row(
            &mut scene, &FixedWidth, Rect::new(10.0, 20.0, 100.0, tm.line_height), tm,
            [("9.8s", ink), ("", ink), ("cached", ink)], MetaOverflow::Omit, true, FontWeight::Regular,
        );
        let spans = scene.take_selectable_text();
        assert_eq!(end, 102.0);
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[1].rect.x, 54.0);
        assert_eq!(spans[0].break_after, SpanBreak::Whitespace("  ".to_owned()));
        assert_eq!(spans[1].break_after, SpanBreak::Line);
    }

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
