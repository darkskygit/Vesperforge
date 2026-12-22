use vf_gpui::layout::{InlineRow, Rect};
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder, TextAlign};
use vf_gpui::text::{TextMeasurer, TypeMetrics};
use vf_gpui::theme::Color;

use crate::layout_row::CHIP_GAP;
use crate::tokens::{HAIRLINE, Palette2026, R_CHIP, RectExt, TypeRole};

use super::{ButtonHit, hit, hit_id};

pub(crate) const CHIP_H: f32 = 22.0;

pub(crate) fn value_chip(
    scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, text: &str, emphasized: bool, tm: TypeMetrics,
) {
    let face = Rect::new(rect.x, rect.y + (rect.h - CHIP_H) * 0.5, rect.w, CHIP_H);
    scene.fill_rect(face, if emphasized { pal.accent_soft } else { pal.hover }, R_CHIP);
    super::label(scene, face.x + 4.0, face.y + (face.h - tm.line_height) * 0.5, text,
        if emphasized { pal.accent_ink } else { pal.fg2 }, tm, FontWeight::Regular, (face.w - 8.0).max(0.0));
}

pub(crate) const CHOICE_CHROME_WIDTH: f32 = 36.0;

pub(crate) fn choice_chip(scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer,
    rect: Rect, text: &str, lead: bool, open: bool, placeholder: bool, modified: bool) -> bool {
    let face = Rect::new(rect.x, rect.y + (rect.h - CHIP_H) * 0.5, rect.w, CHIP_H);
    if !lead || open {
        scene.fill_rect(if lead { rect } else { face }, if lead { pal.well } else { pal.page_segmented_well }, R_CHIP);
    }
    let tm = TypeRole::Ui.metrics();
    let cy = rect.y + rect.h * 0.5;
    let y = cy - tm.line_height * 0.5;
    let mut x = rect.x + 10.0;
    let arrow_x = rect.right() - 22.0;
    let mut width = (rect.w - CHOICE_CHROME_WIDTH).max(0.0);
    if modified {
        scene.dot(arrow_x - 5.0, cy, 3.0, pal.marker, 1.0, 0.0);
        width = (width - 10.0).max(0.0);
    }
    let weight = if lead { FontWeight::Medium } else { FontWeight::Regular };
    let (prefix, name) = text.rsplit_once(" / ").unwrap_or(("", text));
    let mut truncated = false;
    if !prefix.is_empty() {
        let measure_width = |text: &str| measure.measure_width(text, tm.size, false, FontWeight::Regular);
        let gap = measure_width(" / ");
        let name_w = measure.measure_width(name, tm.size, false, weight);
        let floor = (measure_width(prefix) + gap).min(64.0).min(width * 0.65);
        let prefix_w = (width - name_w).max(floor);
        let shown = crate::tokens::truncate_end(measure, prefix, tm.size, false, FontWeight::Regular, prefix_w - gap);
        truncated = shown != prefix;
        if !shown.is_empty() {
            let w = (measure_width(shown.as_str()) + gap).min(prefix_w);
            super::label(scene, x, y, format!("{shown} / "), pal.fg3, tm, FontWeight::Regular, w);
            x += w;
            width -= w;
        }
    }
    let shown = crate::tokens::truncate_end(measure, name, tm.size, false, weight, width);
    truncated |= shown != name;
    super::label(scene, x, y, shown, if placeholder { pal.fg3 } else { pal.fg1 }, tm, weight, width);
    scene.icon(IconId::ChevDown, Rect::new(arrow_x, cy - 6.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
    truncated
}

pub(crate) fn tag_face(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, selected: bool) -> Color {
    let face = Rect::new(rect.x, rect.y + (rect.h - CHIP_H) * 0.5, rect.w, CHIP_H);
    scene.fill_rect(face, if selected { pal.accent_soft } else { pal.well }, R_CHIP);
    if selected { pal.accent_ink } else { pal.fg2 }
}

pub(crate) fn chip_frame(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    rect: Rect,
    id: &str,
    active: bool,
) {
    let rect = Rect::new(rect.x, rect.y + (rect.h - CHIP_H) * 0.5, rect.w, CHIP_H);
    let motion = scene.motion(id);
    if active {
        scene.fill_rect(rect, pal.sel, R_CHIP);
    } else if motion.hover > 0.0 {
        scene.fill_rect(rect, pal.hover.faded(motion.hover), R_CHIP);
    }
    scene.stroke_rect(rect, pal.line, HAIRLINE, R_CHIP, false);
    scene.mark_hit_styled(id);
}

/// Look of a badge: ink, an optional fill and outline and an optional leading icon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BadgeStyle {
    pub ink: Color,
    pub fill: Option<Color>,
    pub outline: Option<Color>,
    pub icon: Option<IconId>,
    pub icon_trailing: bool,
    pub tm: TypeMetrics,
    pub weight: FontWeight,
}

const BADGE_PAD: f32 = 6.0;
const BADGE_ICON: f32 = 12.0;
/// An icon-only badge keeps the icon at full size: it is the whole message.
const BADGE_ICON_ALONE: f32 = 16.0;

fn badge_icon_size(text: &str) -> f32 {
    if text.is_empty() { BADGE_ICON_ALONE } else { BADGE_ICON }
}
const BADGE_GAP: f32 = 4.0;

impl BadgeStyle {
    pub fn new(ink: Color, tm: TypeMetrics) -> Self {
        Self { ink, fill: None, outline: None, icon: None, icon_trailing: false, tm, weight: FontWeight::Regular }
    }

    pub fn fill(self, fill: Color) -> Self {
        Self { fill: Some(fill), ..self }
    }

    pub fn outline(self, outline: Color) -> Self {
        Self { outline: Some(outline), ..self }
    }

    pub fn icon(self, icon: IconId) -> Self {
        Self { icon: Some(icon), icon_trailing: false, ..self }
    }

    pub fn trailing_icon(self, icon: IconId) -> Self {
        Self { icon: Some(icon), icon_trailing: true, ..self }
    }

    pub fn weight(self, weight: FontWeight) -> Self {
        Self { weight, ..self }
    }

    fn content_width(&self, measurer: &dyn TextMeasurer, text: &str) -> f32 {
        let icon = self.icon.map_or(0.0, |_| badge_icon_size(text) + if text.is_empty() { 0.0 } else { BADGE_GAP });
        icon + measurer.measure_width(text, self.tm.size, self.tm.mono, self.weight)
    }
}

/// Width of a badge for `text` at its natural size.
pub fn badge_width(measurer: &dyn TextMeasurer, text: &str, style: BadgeStyle) -> f32 {
    style.content_width(measurer, text) + 2.0 * BADGE_PAD
}

/// Draws a badge with its content centered in `rect` on both axes.
pub fn badge(scene: &mut SceneBuilder, measurer: &dyn TextMeasurer, rect: Rect, text: &str, style: BadgeStyle) {
    let rect = rect.snap(scene.dpr());
    if let Some(fill) = style.fill {
        scene.fill_rect(rect, fill, R_CHIP);
    }
    if let Some(outline) = style.outline {
        scene.stroke_rect(rect, outline, HAIRLINE, R_CHIP, false);
    }
    let content = style.content_width(measurer, text);
    let mut row = if content <= rect.w - 2.0 * BADGE_PAD {
        InlineRow::centered(rect, content, BADGE_GAP)
    } else {
        InlineRow::new(rect, BADGE_PAD, BADGE_PAD, BADGE_GAP)
    };
    if let Some(icon) = style.icon {
        let side = badge_icon_size(text);
        let slot = if style.icon_trailing { row.take_right(side) } else { row.take_left(side) };
        scene.icon(icon, slot.centered(side, side), style.ink, ICON_STROKE);
    }
    if !text.is_empty() {
        super::label_in(scene, row.rest(), text, style.ink, style.tm, style.weight, TextAlign::Center);
    }
}

/// State of a preset choice such as a hand off threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresetState {
    /// The current value: blue fill and outline.
    Active,
    /// Picked and waiting to apply: dashed blue outline.
    Pending,
    Idle,
}

/// Draws a clickable preset with its label centered on both axes.
pub fn preset_chip(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, text: &str, state: PresetState, hit_spec: ButtonHit<'_>) {
    let id = hit_id(&hit_spec);
    let hover = scene.motion(&id).hover;
    if state == PresetState::Active {
        scene.fill_rect(rect, pal.accent_soft, R_CHIP);
    } else if hover > 0.0 {
        scene.fill_rect(rect, pal.hover.faded(hover), R_CHIP);
    }
    scene.mark_hit_styled(&id);
    let (border, dashed, ink) = match state {
        PresetState::Active => (pal.active, false, pal.accent_ink),
        PresetState::Pending => (pal.active, true, pal.accent_ink),
        PresetState::Idle => (pal.line, false, pal.fg2),
    };
    scene.stroke_rect(rect, border, HAIRLINE, R_CHIP, dashed);
    super::label_in(scene, rect, text, ink, TypeRole::mono_meta(), FontWeight::Regular, TextAlign::Center);
    hit(scene, rect, hit_spec.action, hit_spec.payload);
}

/// Height of a pill in the top bar.
pub const TOPBAR_PILL_H: f32 = 26.0;
const PILL_PAD: f32 = 9.0;
const PILL_ICON: f32 = 16.0;

/// Width an icon takes in a pill row. A narrow glyph such as the diff mark leaves blank columns
/// in its 16px box, so its slot is the width of its ink and the box is drawn centered on the slot.
fn pill_icon_slot_w(id: IconId) -> f32 {
    match id {
        // The diff mark draws only the middle of its box, so it takes a narrower slot.
        IconId::Diff => 12.0,
        _ => PILL_ICON,
    }
}

/// Horizontal extent of an icon's ink in a pill row: its slot, centered on the drawn box.
#[cfg(test)]
pub(crate) fn pill_icon_ink(id: IconId, rect: Rect) -> (f32, f32) {
    let half = pill_icon_slot_w(id).min(rect.w) * 0.5;
    let cx = rect.x + rect.w * 0.5;
    (cx - half, cx + half)
}

/// One visible part of a top bar pill.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PillPart<'a> {
    Icon { id: IconId, color: Color },
    Spinner { phase_deg: f32, color: Color },
    Text { text: &'a str, color: Color },
}

fn pill_part_width(measurer: &dyn TextMeasurer, part: &PillPart<'_>) -> f32 {
    let tm = TypeRole::mono_meta();
    match part {
        PillPart::Icon { id, .. } => pill_icon_slot_w(*id),
        PillPart::Spinner { .. } => PILL_ICON,
        PillPart::Text { text, .. } => measurer.measure_width(text, tm.size, true, FontWeight::Regular),
    }
}

fn pill_content_width(measurer: &dyn TextMeasurer, parts: &[PillPart<'_>]) -> f32 {
    let sum: f32 = parts.iter().map(|part| pill_part_width(measurer, part)).sum();
    sum + parts.len().saturating_sub(1) as f32 * CHIP_GAP
}

/// Natural width of a top bar pill. Callers pass only the parts they show.
pub fn topbar_pill_width(measurer: &dyn TextMeasurer, parts: &[PillPart<'_>]) -> f32 {
    pill_content_width(measurer, parts) + 2.0 * PILL_PAD
}

/// Draws a top bar pill frame and its parts. A frame wider than the parts, such as one widened
/// for touch, keeps the parts centered.
pub fn topbar_pill(scene: &mut SceneBuilder, pal: &Palette2026, measurer: &dyn TextMeasurer, rect: Rect,
    parts: &[PillPart<'_>], id: &str, active: bool) {
    chip_frame(scene, pal, rect, id, active);
    let frame = Rect::new(rect.x, rect.y + (rect.h - CHIP_H) * 0.5, rect.w, CHIP_H).snap(scene.dpr());
    let mut row = InlineRow::centered(frame, pill_content_width(measurer, parts), CHIP_GAP);
    let tm = TypeRole::mono_meta();
    for part in parts {
        let slot = row.take_left(pill_part_width(measurer, part));
        match *part {
            PillPart::Icon { id, color } => scene.icon(id, slot.centered(PILL_ICON, PILL_ICON), color, ICON_STROKE),
            PillPart::Spinner { phase_deg, color } => {
                scene.spinner(slot.x + slot.w * 0.5, slot.center_y(), crate::layout_row::SPINNER_R, color, phase_deg);
            }
            PillPart::Text { text, color } => {
                super::label_in(scene, slot, text, color, tm, FontWeight::Regular, TextAlign::Left);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::scene::DrawCommand;
    use vf_gpui::text::CachedTextMeasurer;

    /// Horizontal extent and vertical center of each text and icon in `frame`.
    fn parts(frame: &vf_gpui::scene::SceneFrame, measure: &dyn TextMeasurer) -> Vec<(f32, f32, f32)> {
        frame.commands.iter().filter_map(|cmd| match cmd {
            DrawCommand::Text { x, y, text, size, mono, line_height, align, .. } => {
                let w = measure.measure_width(text, *size, *mono, FontWeight::Regular);
                let left = match align { TextAlign::Left => *x, TextAlign::Center => x - w * 0.5, TextAlign::Right => x - w };
                Some((left, left + w, y + line_height * 0.5))
            }
            DrawCommand::Icon { id, rect, .. } => {
                let (left, right) = pill_icon_ink(*id, *rect);
                Some((left, right, rect.y + rect.h * 0.5))
            }
            DrawCommand::Spinner { cx, cy, radius, .. } => Some((cx - radius, cx + radius, *cy)),
            _ => None,
        }).collect()
    }

    fn assert_centered(label: &str, frame: &vf_gpui::scene::SceneFrame, measure: &dyn TextMeasurer, rect: Rect) {
        let parts = parts(frame, measure);
        assert!(!parts.is_empty(), "{label} paints nothing");
        let left = parts.iter().map(|p| p.0).fold(f32::MAX, f32::min);
        let right = parts.iter().map(|p| p.1).fold(f32::MIN, f32::max);
        assert!(((left - rect.x) - (rect.x + rect.w - right)).abs() <= 0.5, "{label} margins {left} {right} {rect:?}");
        for part in parts {
            assert!((part.2 - rect.center_y()).abs() <= 0.25, "{label} off center {part:?} {rect:?}");
        }
    }

    #[test]
    fn badges_presets_and_pills_center_their_content() {
        let measure = CachedTextMeasurer::new();
        for pal in [Palette2026::light(), Palette2026::dark()] {
            for dpr in [1.0, 2.0] {
                let styles = [
                    BadgeStyle::new(pal.fg2, TypeRole::mono_meta()).fill(pal.sel),
                    BadgeStyle::new(pal.amber, TypeRole::Ui.metrics()).outline(pal.line).icon(IconId::Warning).weight(FontWeight::Medium),
                ];
                for style in styles {
                    let w = badge_width(&measure, "passed", style);
                    for extra in [0.0, 30.0] {
                        let rect = Rect::new(20.0, 10.0, w + extra, 20.0);
                        let mut scene = SceneBuilder::new(300.0, 100.0, dpr);
                        badge(&mut scene, &measure, rect, "passed", style);
                        assert_centered("badge", &scene.finish(), &measure, rect.snap(dpr));
                    }
                }

                for state in [PresetState::Active, PresetState::Pending, PresetState::Idle] {
                    let rect = Rect::new(80.5, 50.5, 34.0, 22.0);
                    let mut scene = SceneBuilder::new(300.0, 100.0, dpr);
                    preset_chip(&mut scene, &pal, rect, "60%", state, ButtonHit::new("composer:set_handoff", "60"));
                    let frame = scene.finish();
                    assert_centered("preset", &frame, &measure, rect.snap(dpr));
                    let ink = if state == PresetState::Idle { pal.fg2 } else { pal.accent_ink };
                    assert!(frame.commands.iter().any(|cmd| matches!(cmd,
                        DrawCommand::Text { color, align: TextAlign::Center, .. } if *color == ink.to_css())));
                    assert_eq!(frame.hit_regions[0].id, "composer:set_handoff:60");
                }

                let parts = [
                    PillPart::Icon { id: IconId::Diff, color: pal.fg2 },
                    PillPart::Text { text: "3", color: pal.fg1 },
                    PillPart::Text { text: "+12", color: pal.green },
                ];
                let natural = topbar_pill_width(&measure, &parts);
                for (w, shown) in [(natural, 3), (natural + 20.0, 3), (44.0, 1)] {
                    let rect = Rect::new(100.0, 7.0, w, TOPBAR_PILL_H);
                    let mut scene = SceneBuilder::new(300.0, 100.0, dpr);
                    topbar_pill(&mut scene, &pal, &measure, rect, &parts[..shown], "topbar:changes", false);
                    assert_centered("pill", &scene.finish(), &measure, rect.snap(dpr));
                }
            }
        }
    }

    #[test]
    fn icon_only_badges_keep_a_full_size_icon() {
        let measure = CachedTextMeasurer::new();
        let pal = Palette2026::light();
        let style = BadgeStyle::new(pal.amber, TypeRole::Ui.metrics()).fill(pal.amber_bg).icon(IconId::Warning);
        for (text, side) in [("", BADGE_ICON_ALONE), ("Full access", BADGE_ICON)] {
            let rect = Rect::new(10.0, 10.0, badge_width(&measure, text, style), CHIP_H);
            let mut scene = SceneBuilder::new(200.0, 60.0, 2.0);
            badge(&mut scene, &measure, rect, text, style);
            let frame = scene.finish();
            let icon = frame.commands.iter().find_map(|cmd| match cmd {
                DrawCommand::Icon { rect, .. } => Some(*rect),
                _ => None,
            }).expect("badge icon");
            assert_eq!((icon.w, icon.h), (side, side), "{text:?}");
            assert_centered("badge", &frame, &measure, rect);
        }
        assert_eq!(badge_width(&measure, "", style), 28.0, "the icon-only badge keeps its 28px face");
    }

    #[test]
    fn leading_and_trailing_icon_badges_share_width_and_insets() {
        struct WholeWidth;
        impl TextMeasurer for WholeWidth {
            fn measure_width(&self, text: &str, _size: f32, _mono: bool, _weight: FontWeight) -> f32 {
                text.chars().count() as f32 * 8.0
            }
        }

        let measure = WholeWidth;
        let pal = Palette2026::light();
        let base = BadgeStyle::new(pal.fg1, TypeRole::Ui.metrics())
            .fill(pal.sel)
            .weight(FontWeight::Medium);
        for text in ["@editor", "Lead", "Reply"] {
            let leading = base.icon(IconId::Reply);
            let trailing = base.trailing_icon(IconId::External);
            let lead_w = badge_width(&measure, text, leading);
            let trail_w = badge_width(&measure, text, trailing);
            assert_eq!(lead_w, trail_w, "{text:?}");
            let text_w = measure.measure_width(text, base.tm.size, base.tm.mono, base.weight);
            for (style, is_trailing) in [(leading, false), (trailing, true)] {
                let rect = Rect::new(10.0, 10.0, lead_w, 20.0);
                let mut scene = SceneBuilder::new(300.0, 60.0, 1.0);
                badge(&mut scene, &measure, rect, text, style);
                let frame = scene.finish();
                let icon = frame.commands.iter().find_map(|cmd| match cmd {
                    DrawCommand::Icon { rect, .. } => Some(*rect),
                    _ => None,
                }).expect("badge icon");
                let text_cx = frame.commands.iter().find_map(|cmd| match cmd {
                    DrawCommand::Text { x, align: TextAlign::Center, .. } => Some(*x),
                    _ => None,
                }).expect("badge text");
                let text_left = text_cx - text_w * 0.5;
                let text_right = text_cx + text_w * 0.5;
                let edge_gap = if is_trailing { rect.right() - icon.right() } else { icon.x - rect.x };
                let icon_text_gap = if is_trailing { icon.x - text_right } else { text_left - icon.right() };
                assert_eq!(edge_gap, 6.0, "{text:?} trailing={is_trailing}");
                assert_eq!(icon_text_gap, 4.0, "{text:?} trailing={is_trailing}");
            }
        }
    }

    #[test]
    fn label_in_centers_on_the_container_height() {
        let tm = TypeRole::Ui.metrics();
        for (dpr, rect) in [(1.0, Rect::new(4.0, 6.5, 80.0, 28.0)), (2.0, Rect::new(4.25, 6.25, 80.0, 34.0))] {
            let mut scene = SceneBuilder::new(200.0, 60.0, dpr);
            super::super::label_in(&mut scene, rect, "Apply", Color::rgb(0, 0, 0), tm, FontWeight::Regular, TextAlign::Center);
            let frame = scene.finish();
            let [DrawCommand::Text { x, y, line_height, .. }] = frame.commands.as_slice() else {
                panic!("one text expected");
            };
            let snapped = rect.snap(dpr);
            assert_eq!((*y, *line_height), (snapped.y, snapped.h));
            assert_eq!(*x, snapped.x + snapped.w * 0.5);
            assert!((y + line_height * 0.5 - rect.center_y()).abs() <= 0.5 / dpr);
        }
    }
}
