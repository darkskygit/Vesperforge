use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder, TextAlign};
use vf_gpui::text::{TextMeasurer, TypeMetrics};

use crate::tokens::{HAIRLINE, TREE_GUIDE_STROKE, Palette2026, R_CARD, R_CHIP, RectExt, TypeRole, pointer_size, truncate_end};
use crate::ui::status::{STATUS_DOT_W, StatusDot, status_dot};
use crate::ui::{ButtonHit, ButtonKind, icon_button};
use crate::ui::{hit::hit_id, label};

pub(crate) enum RowLeading {
    Icon(IconId),
    EmptyIcon,
    Status { dot: Option<StatusDot>, icon: Option<IconId>, has_icon_slot: bool },
}

pub(crate) struct ListRow<'a> {
    pub title: &'a str,
    pub origin: &'a str,
    pub title_tip: Option<&'a str>,
    pub leading: Option<RowLeading>,
    pub subtitle: &'a str,
    pub progress: Option<f32>,
    pub progress_text: &'a str,
    pub inactive: bool,
    pub control_w: f32,
    /// The target size of the modified dot after the title, or 0 without one.
    pub mark: f32,
    /// The height of a second row of controls, which shares the row fill.
    pub more_h: f32,
    pub external: bool,
    pub process_count: Option<&'a str>,
    pub detail: Option<(&'a str, (bool, IconId))>,
    pub value: &'a str,
    pub value_tm: TypeMetrics,
    pub status: Option<StatusDot>,
    pub trailing: Option<(ButtonHit<'a>, IconId, &'a str)>,
    pub emphasis: bool,
    pub selected: bool,
    pub hovered: bool,
}

/// Draws a row and returns the target of its modified dot with the center line of the dot.
pub(crate) fn list_row(
    scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer, rect: Rect,
    hit: ButtonHit<'_>, row: ListRow<'_>,
) -> (Rect, f32) {
    let id = hit_id(&hit);
    let hover = scene.motion(&id).hover;
    let fill = Rect { h: rect.h + row.more_h, ..rect };
    if row.selected {
        scene.fill_rect(fill, pal.sel, R_CHIP);
    } else if row.hovered || hover > 0.0 {
        scene.fill_rect(fill, pal.hover.faded(if hover > 0.0 { hover } else { 1.0 }), R_CHIP);
    }
    scene.mark_hit_styled(&id);
    let cy = rect.y + rect.h * 0.5;
    let right = rect.right() - 8.0 - row.control_w;
    let trailing = row.trailing.map(|(hit, icon, tip)| {
        let face = Rect::new(right - 16.0, cy - 10.0, 20.0, 20.0);
        (ButtonHit { target: Some(face), ..hit }, face, icon, tip)
    });
    let mut tail = right;
    if trailing.is_some() {
        tail -= 20.0;
    } else {
        let tm = TypeRole::mono_meta();
        let meta = TypeRole::Meta.metrics();
        if let Some((detail, (active, icon))) = row.detail {
            tail -= 12.0;
            scene.icon(icon, Rect::new(tail, cy - 6.0, 12.0, 12.0),
                if active { pal.active } else { pal.fg2 }, ICON_STROKE);
            let width = measure.measure_width(detail, tm.size, true, FontWeight::Regular);
            tail -= width + 7.0;
            scene.text(tail, cy - tm.line_height * 0.5, detail, pal.fg3, tm.size, tm.line_height,
                true, FontWeight::Regular, false, None);
            tail -= 7.0;
        }
        if !row.value.is_empty() {
            let value_tm = row.value_tm;
            tail -= measure.measure_width(row.value, value_tm.size, value_tm.mono, FontWeight::Regular);
            scene.text(tail, cy - value_tm.line_height * 0.5, row.value, pal.fg3, value_tm.size, value_tm.line_height,
                value_tm.mono, FontWeight::Regular, false, None);
            if row.status.is_some() {
                tail -= 7.0;
            }
        }
        if let Some(count) = row.process_count {
            if !row.value.is_empty() {
                tail -= 8.0;
            }
            tail -= measure.measure_width(count, meta.size, false, FontWeight::Regular);
            scene.text(tail, cy - meta.line_height * 0.5, count, pal.fg3, meta.size, meta.line_height,
                false, FontWeight::Regular, false, None);
            tail -= 17.0;
            scene.icon(IconId::Terminal, Rect::new(tail, cy - 6.0, 12.0, 12.0), pal.fg2, ICON_STROKE);
            tail -= 7.0;
        }
        if let Some(status) = row.status {
            tail -= STATUS_DOT_W;
            status_dot(scene, pal, tail, cy, status);
        }
    }
    // A touch target on the dot keeps a full target of the row to its left, so the link icon stays there too.
    let split = row.mark >= crate::tokens::TOUCH_TARGET;
    let external_at_title = row.external && (split || !row.value.is_empty());
    if row.external && !external_at_title {
        tail -= 16.0;
        scene.icon(IconId::External, Rect::new(tail, cy - 6.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
    }
    let tm = TypeRole::Ui.metrics();
    let title_y = cy - tm.line_height * 0.5 - if row.subtitle.is_empty() && row.progress_text.is_empty() { 0.0 } else { 7.0 };
    let title_cy = title_y + tm.line_height * 0.5;
    let mut x = rect.x + 8.0;
    if let Some(leading) = row.leading {
        let marker_cy = title_cy;
        match leading {
            RowLeading::Icon(icon) => scene.icon(icon, Rect::new(x, marker_cy - 6.0, 12.0, 12.0), pal.fg3, ICON_STROKE),
            RowLeading::EmptyIcon => {}
            RowLeading::Status { dot, icon, has_icon_slot } => {
                if let Some(dot) = dot { status_dot(scene, pal, x + 3.0, marker_cy, dot); }
                if has_icon_slot {
                    x += 16.0;
                    if let Some(icon) = icon {
                        scene.icon(icon, Rect::new(x, marker_cy - 6.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
                    }
                }
            }
        }
        x += 16.0;
    }
    let width = (tail - 8.0 - x).max(0.0);
    let mark_gap = if external_at_title { 17.0 } else { 6.0 - row.mark * 0.5 };
    let mark_w = if row.mark > 0.0 { mark_gap + row.mark } else if external_at_title { 16.0 } else { 0.0 };
    let title_width = (width - mark_w).max(0.0);
    let title = truncate_end(measure, row.title, tm.size, false, FontWeight::Regular, title_width);
    let ink = if row.inactive { pal.fg3 } else if row.emphasis { pal.fg1 } else { pal.fg2 };
    let title_w = measure.measure_width(&title, tm.size, false, FontWeight::Regular).min(title_width);
    if external_at_title && width >= 16.0 {
        scene.icon(IconId::External, Rect::new(x + title_w + 4.0, title_cy - 6.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
    }
    let mark = Rect::new((x + title_w + mark_gap).max(if split { rect.x + row.mark } else { 0.0 }),
        (title_cy - row.mark * 0.5).min(rect.bottom() - row.mark).max(rect.y), row.mark, row.mark);
    let start = if row.mark > 0.0 { mark.right() + 4.0 } else { x + title_w + if external_at_title { 22.0 } else { 6.0 } };
    let origin = Rect::new(start, title_y, (x + width - start).max(0.0), tm.line_height);
    let shows_origin = title == row.title && origin_fits(measure, row.origin, origin.w);
    if (title != row.title || !row.origin.is_empty() && !shows_origin) && let Some(key) = row.title_tip {
        let tip = title_tip(row.title, row.origin);
        if hit.action.is_empty() {
            super::inert_with_tooltip(scene, Rect::new(x, title_y, title_width, tm.line_height),
                &format!("view:tip:{key}/title"), "", &tip);
        } else {
            scene.tooltip(&id, tip, None);
        }
    }
    if shows_origin {
        label_with_tip(scene, pal.fg3, measure, origin,
            row.origin, TypeRole::Meta.metrics(), FontWeight::Regular, &format!("{}/origin", hit.payload));
    }
    label(scene, x, title_y, title, ink, tm, FontWeight::Regular, title_width);
    if !row.subtitle.is_empty() {
        let meta = TypeRole::Meta.metrics();
        let steps_w = if row.progress_text.is_empty() { 0.0 }
            else { measure.measure_width(row.progress_text, meta.size, true, FontWeight::Regular) + 8.0 };
        label(scene, x, title_y + tm.line_height, row.subtitle, pal.fg3, meta, FontWeight::Regular, (width - steps_w).max(0.0));
    }
    if !row.progress_text.is_empty() {
        let meta = TypeRole::mono_meta();
        scene.label(Rect::new(x, rect.bottom() - meta.line_height - 4.0, width, meta.line_height),
            row.progress_text, pal.fg3, meta.size, true, FontWeight::Regular, vf_gpui::scene::TextAlign::Right);
    }
    if let Some(progress) = row.progress {
        let track = Rect::new(x, rect.bottom() - 3.0, width, 2.0);
        scene.fill_rect(track, pal.line2, 0.0);
        scene.fill_rect(Rect::new(x, track.y, width * progress.clamp(0.0, 1.0), track.h), ink, 0.0);
    }
    if let Some((tip, key)) = hit.tooltip {
        scene.tooltip(&id, tip, key);
    }
    if !hit.action.is_empty() || hit.id.is_some() {
        let area = Rect { w: (if split { mark.x - rect.x } else { rect.w - row.control_w }).max(0.0), ..rect };
        scene.push_hit(vf_gpui::input::HitRegion {
            id, rect: hit.target.unwrap_or(area), cursor: if hit.action.is_empty() {
                vf_gpui::input::CursorKind::Default
            } else { vf_gpui::input::CursorKind::Pointer },
            action: hit.action.to_owned(), payload: hit.payload,
        });
    }
    if let Some((hit, face, icon, tip)) = trailing {
        icon_button(scene, pal, face, ButtonKind::Ghost.style().compact(), icon, hit, (tip, None));
    }
    (mark, title_cy)
}

/// Whether an origin label has room for all its text or at least its first word. A shorter piece says nothing.
pub(crate) fn origin_fits(measure: &dyn TextMeasurer, origin: &str, width: f32) -> bool {
    let tm = TypeRole::Meta.metrics();
    let text_w = |text: &str| measure.measure_width(text, tm.size, false, FontWeight::Regular);
    let first = origin.split_whitespace().next().unwrap_or_default();
    !origin.is_empty() && (text_w(origin) <= width || width >= text_w(&format!("{first}…")).max(36.0))
}

/// The full title with the origin that the row has no room for.
pub(crate) fn title_tip(title: &str, origin: &str) -> String {
    if origin.is_empty() { title.to_owned() } else { format!("{title}  {origin}") }
}

pub(crate) const FIELD_LABEL_W: f32 = 96.0;

pub(crate) fn field_row_stacks(width: f32, label_w: f32, control_w: f32) -> bool {
    label_w + control_w > width
}

pub(crate) fn field_row(
    scene: &mut SceneBuilder, pal: &Palette2026, measurer: &dyn TextMeasurer,
    rect: Rect, name: &str, value: &str, stack: bool,
) -> f32 {
    let tm = TypeRole::Ui.metrics();
    let name_w = FIELD_LABEL_W;
    let (value_x, value_y, value_w) = if stack {
        (rect.x, rect.y + tm.line_height, rect.w)
    } else {
        (rect.x + name_w, rect.y, rect.w - name_w)
    };
    label(scene, rect.x, rect.y + 3.0, name, pal.fg3, tm, FontWeight::Regular, name_w);
    let shown = crate::perm_rules::truncate_middle(measurer, value, tm.size, true, FontWeight::Regular, value_w);
    crate::ui::mono_label(scene, value_x, value_y + 3.0, shown, pal.fg1, tm, FontWeight::Regular, value_w);
    rect.h + if stack { tm.line_height } else { 0.0 }
}

pub(crate) fn section_header(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, text: &str) {
    let tm = TypeRole::Meta.metrics();
    label(scene, rect.x, rect.y + (rect.h - tm.line_height) * 0.5, text, pal.fg3, tm, FontWeight::Regular, rect.w);
}


pub(crate) const SECTION_BAR_HEIGHT: f32 = 24.0;
pub(crate) const SECTION_BAR_STRIDE: f32 = 32.0;

pub(crate) fn page_control_target(rect: Rect, touch: bool) -> Rect {
    let w = pointer_size(rect.w, touch);
    let h = pointer_size(rect.h, touch);
    let y = if touch && rect.h == SECTION_BAR_HEIGHT {
        rect.y + SECTION_BAR_STRIDE - h
    } else {
        rect.y + (rect.h - h) * 0.5
    };
    Rect::new(rect.x + (rect.w - w) * 0.5, y, w, h)
}

pub(crate) const fn options_width(touch: bool) -> f32 {
    if touch { 44.0 } else { 24.0 }
}

pub(crate) fn section_bar(scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer,
    rect: Rect, title: &str, summary: &str, modified: bool, title_emphasis: bool,
    fold: Option<(&str, bool)>, hittable: bool, label_width: f32, key: &str) {
    let mut right = rect.right();
    let cy = rect.y + rect.h * 0.5;
    if modified {
        right -= 12.0;
        scene.dot(right + 6.0, cy, 3.0, pal.marker, 1.0, 0.0);
    }
    if let Some((key, closed)) = fold {
        let hit = ButtonHit::new(if hittable { "view:fold" } else { "" }, key);
        let id = hit_id(&hit);
        let hover = scene.motion(&id).hover;
        if hover > 0.0 {
            scene.fill_rect(rect, pal.hover.faded(hover), R_CHIP);
        }
        scene.mark_hit_styled(&id);
        if hittable { super::hit(scene, rect, "view:fold", key); }
        let icon = if closed { IconId::ChevRight } else { IconId::ChevDown };
        scene.icon(icon, Rect::new(rect.x, cy - 6.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
        let tm = TypeRole::Ui.metrics();
        let y = cy - tm.line_height * 0.5;
        let title_x = rect.x + 18.0;
        let title_w = measure.measure_width(title, tm.size, false, FontWeight::Medium)
            .min((right - title_x).max(0.0));
        let summary_x = (rect.x + label_width).max(title_x + title_w + 12.0);
        let shown_title = truncate_end(measure, title, tm.size, false, FontWeight::Medium, title_w);
        label(scene, title_x, y, &shown_title, pal.fg1, tm, FontWeight::Medium, title_w);
        let width = (right - summary_x).max(0.0);
        let shown_summary = truncate_end(measure, summary, tm.size, false, FontWeight::Regular, width);
        label(scene, summary_x, y, &shown_summary, pal.fg3, tm, FontWeight::Regular, width);
        if hittable && (shown_title != title || shown_summary != summary) {
            scene.tooltip(id, if shown_title != title { title } else { summary }, None);
        }
    } else {
        let available = (right - rect.x).max(0.0);
        let meta = TypeRole::Ui.metrics();
        let summary_w = measure.measure_width(summary, meta.size, meta.mono, FontWeight::Regular)
            .min(if title.is_empty() { available } else { available * 0.45 });
        let title_w = (available - if summary_w > 0.0 { summary_w + 12.0 } else { 0.0 }).max(0.0);
        if title_emphasis {
            let tm = TypeRole::Title.metrics();
            let (prefix, name) = title.rsplit_once(" / ").map_or((String::new(), title), |(prefix, name)| {
                (format!("{prefix} / "), name)
            });
            let y = cy - tm.line_height * 0.5;
            let prefix_w = measure.measure_width(&prefix, tm.size, false, FontWeight::Regular).min(title_w * 0.65);
            let shown_prefix = truncate_end(measure, &prefix, tm.size, false, FontWeight::Regular, prefix_w);
            let shown_name = truncate_end(measure, name, tm.size, false, FontWeight::Medium, title_w - prefix_w);
            if shown_prefix != prefix || shown_name != name {
                super::inert_with_tooltip(scene, Rect { w: title_w, ..rect }, &format!("view:tip:{key}/title"), "", title);
            }
            label(scene, rect.x, y, shown_prefix, pal.fg3, tm, FontWeight::Regular, prefix_w);
            label(scene, rect.x + prefix_w, y, shown_name, pal.fg1, tm, FontWeight::Medium, title_w - prefix_w);
        } else {
            label_with_tip(scene, pal.fg3, measure, Rect { w: title_w, ..rect }, title,
                TypeRole::Meta.metrics(), FontWeight::Regular, &format!("{key}/title"));
        }
        if summary_w > 0.0 {
            label_with_tip(scene, pal.fg3, measure, Rect::new(right - summary_w, rect.y, summary_w, rect.h),
                summary, meta, FontWeight::Regular, &format!("{key}/summary"));
        }
    }
}

pub(crate) fn field_control_column(rect: Rect, name: &str, label_width: f32, touch: bool, options: bool) -> Rect {
    let offset = if name.is_empty() { 0.0 } else { label_width };
    let reserved = if options { options_width(touch) + 4.0 } else { 0.0 };
    Rect { x: rect.x + offset, w: (rect.w - offset - reserved).max(0.0), ..rect }
}

pub(crate) fn label_with_tip(scene: &mut SceneBuilder, ink: vf_gpui::theme::Color, measure: &dyn TextMeasurer,
    rect: Rect, text: &str, tm: TypeMetrics, weight: FontWeight, id: &str) {
    let shown = truncate_end(measure, text, tm.size, tm.mono, weight, rect.w);
    if shown != text && rect.w > 0.0 {
        super::inert_with_tooltip(scene, rect, &format!("view:tip:{id}"), "", text);
    }
    label(scene, rect.x, rect.y + (rect.h - tm.line_height) * 0.5, shown, ink, tm, weight, rect.w);
}

pub(crate) fn field_row_layout(scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer,
    rect: Rect, mut control: Rect, name: &str, depth: u64, mark_target: f32, force_stack: bool, id: &str, muted: bool) -> (Rect, Rect) {
    let tm = TypeRole::Ui.metrics();
    let x = rect.x + depth as f32 * 14.0;
    let label_w = measure.measure_width(name, tm.size, false, FontWeight::Regular);
    let reserved = if mark_target > 0.0 { 6.0 + mark_target * 0.5 } else { 0.0 };
    let available = (control.x - x - reserved.max(8.0)).max(0.0);
    let stack = !name.is_empty() && (force_stack || label_w > available);
    let row_h = if stack { tm.line_height } else { rect.h };
    let max_width = if stack { (rect.right() - x - reserved).max(0.0) } else { available };
    let shown = truncate_end(measure, name, tm.size, false, FontWeight::Regular, max_width);
    let shown_w = measure.measure_width(&shown, tm.size, false, FontWeight::Regular).min(max_width);
    let y = rect.y + (row_h - tm.line_height) * 0.5;
    if shown != name && max_width > 0.0 {
        super::inert_with_tooltip(scene, Rect::new(x, y, max_width, tm.line_height), &format!("view:tip:{id}/label"), "", name);
    }
    label(scene, x, y, shown, if muted { pal.fg3 } else { pal.fg2 }, tm, FontWeight::Regular, max_width);
    if stack {
        control = Rect { x, y: control.y + row_h + 4.0, w: (rect.right() - x).max(0.0), ..control };
    }
    (control, Rect::new(x, y, shown_w, tm.line_height))
}

pub(crate) const TILE_GAP: f32 = 12.0;
pub(crate) const TILE_CAPTION_GAP: f32 = 6.0;
pub(crate) const TILE_CAPTION_H: f32 = 20.0;

pub(crate) fn tile_columns(width: f32, count: usize, uncapped: bool) -> (usize, f32) {
    let capacity = ((width + TILE_GAP) / (176.0 + TILE_GAP)).floor() as usize;
    let columns = match count {
        1 => 1,
        2 => if width >= 100.0 { 2 } else { 1 },
        _ if width >= 212.0 => capacity.max(2).min(count),
        _ => capacity.clamp(1, count),
    };
    let width = (width - TILE_GAP * (columns - 1) as f32) / columns as f32;
    (columns, if uncapped { width } else if count == 1 { width.min(360.0) } else { width.min(280.0) })
}

pub(crate) fn tile_group(scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer,
    rect: Rect, title: &str, count: &str, meta: &str,
) {
    let tm = TypeRole::Ui.metrics();
    let mono = TypeRole::Mono.metrics();
    let meta_w = measure.measure_width(meta, mono.size, mono.mono, FontWeight::Regular).min(rect.w * 0.5);
    let left_w = (rect.w - if meta_w > 0.0 { meta_w + 12.0 } else { 0.0 }).max(0.0);
    let count_w = measure.measure_width(count, tm.size, false, FontWeight::Regular).min(left_w);
    let title_w = measure.measure_width(title, tm.size, false, FontWeight::Medium)
        .min((left_w - if count_w > 0.0 { count_w + 12.0 } else { 0.0 }).max(0.0));
    let y = rect.y + (rect.h - tm.line_height) * 0.5;
    label(scene, rect.x, y, title, pal.fg1, tm, FontWeight::Medium, title_w);
    label(scene, rect.x + if title_w > 0.0 { title_w + 12.0 } else { 0.0 }, y,
        count, pal.fg3, tm, FontWeight::Regular, count_w);
    if meta_w > 0.0 {
        super::label_in(scene, Rect::new(rect.right() - meta_w, rect.y, meta_w, rect.h), meta, pal.fg3, mono,
            FontWeight::Regular, TextAlign::Right);
    }
}

pub(crate) fn workbench_card(scene: &mut SceneBuilder, start: &vf_gpui::scene::SceneCheckpoint,
    pal: &Palette2026, rect: Rect) {
    scene.fill_rect_before(start, rect, pal.card_well, R_CARD);
}

pub(crate) fn tile_card(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, hash: &str, cover: bool, selected: bool) {
    scene.fill_rect(rect, pal.well, R_CARD);
    if cover { scene.image_cover(hash, rect, R_CARD); }
    else { scene.image_contain(hash, rect, R_CARD); }
    if selected {
        scene.stroke_rect(rect.inset(1.0, 1.0), pal.active, 2.0, R_CARD - 1.0, false);
    } else {
        scene.stroke_rect(rect, pal.line, HAIRLINE, R_CARD, false);
    }
}

/// Draws the dark plate of a control on an image and returns the colors that read on it.
pub(crate) fn tile_action_plate(scene: &mut SceneBuilder, pal: &Palette2026, face: Rect, selected: bool) -> Palette2026 {
    scene.fill_rect(face, crate::tokens::VIEWER_SCRIM, R_CHIP);
    let white = vf_gpui::theme::Color::rgb(255, 255, 255);
    let sel = if selected { pal.active } else { white.faded(0.32) };
    Palette2026 { fg1: white, fg2: white, fg3: white.faded(0.5), sel, hover: white.faded(0.22), ..*pal }
}

pub(crate) fn tile_badge_rect(image: Rect) -> Rect { Rect::new(image.right() - 28.0, image.y + 4.0, 24.0, 24.0) }

pub(crate) fn tile_badge(scene: &mut SceneBuilder, image: Rect, icon: IconId) {
    let badge = tile_badge_rect(image);
    scene.fill_rect(badge, crate::tokens::VIEWER_SCRIM, R_CHIP);
    scene.icon(icon, badge.inset(5.0, 5.0), vf_gpui::theme::Color::rgb(255, 255, 255), ICON_STROKE);
}

/// Labels the top left corner of an image. A label too wide for the space beside the star corner moves below it.
/// The label is cut short instead when that place would reach the checkbox in the lower left corner.
pub(crate) fn tile_mark(scene: &mut SceneBuilder, measure: &dyn TextMeasurer, image: Rect, corner: Rect, star: bool, text: &str) {
    let tm = TypeRole::Meta.metrics();
    let width = |text: &str| measure.measure_width(text, tm.size, false, FontWeight::Medium) + 10.0;
    let (mut y, mut room) = (image.y + 4.0, image.w - 8.0);
    let beside = corner.x - image.x - 6.0;
    if star && width(text) > beside {
        let below = corner.bottom() + 2.0;
        if below + 20.0 + crate::tokens::TOUCH_TARGET <= image.bottom() { y = below; } else { room = beside; }
    }
    let text = crate::tokens::truncate_end(measure, text, tm.size, false, FontWeight::Medium, (room - 10.0).max(0.0));
    let w = width(&text).min(room);
    let plate = Rect::new(image.x + 4.0, y, w, 20.0);
    if w <= 10.0 || plate.bottom() > image.bottom() { return; }
    scene.fill_rect(plate, crate::tokens::VIEWER_SCRIM, R_CHIP);
    let y = plate.y + (plate.h - tm.line_height) * 0.5;
    label(scene, plate.x + 5.0, y, &text, vf_gpui::theme::Color::rgb(255, 255, 255), tm, FontWeight::Medium, w - 10.0);
}

pub(crate) fn tile_caption(scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer,
    rect: Rect, title: &str, subtitle: &str) {
    let tm = TypeRole::Mono.metrics();
    let y = rect.y + (rect.h - tm.line_height) * 0.5;
    let title_w = measure.measure_width(title, tm.size, true, FontWeight::Regular).min(rect.w);
    label(scene, rect.x, y, title, pal.fg3, tm, FontWeight::Regular, title_w);
    let ui = TypeRole::Ui.metrics();
    let dx = if title_w == 0.0 { 0.0 } else { title_w + 8.0 };
    let y = y + (tm.line_height - ui.line_height) * 0.5;
    label(scene, rect.x + dx, y, subtitle, pal.fg1, ui, FontWeight::Regular, (rect.w - dx).max(0.0));
}

pub(crate) fn plugin_notice(scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer, rect: Rect,
    left: &str, right: &str, dot: Option<StatusDot>, reset: Option<&str>) {
    scene.push_clip(rect);
    scene.fill_rect(rect, pal.well, 0.0);
    let cy = rect.y + rect.h * 0.5;
    let mut end = rect.right() - 16.0;
    if let Some(payload) = reset {
        let button = Rect::new(end - 50.0, rect.y, 50.0, rect.h);
        super::button(scene, pal, button, ButtonKind::Secondary.style().compact(), "Reset", ButtonHit::new("ring0:retry_plugin", payload));
        end = button.x - 8.0;
    }
    if !right.is_empty() {
        let width = (measure.measure_width(right, TypeRole::Meta.metrics().size, false, FontWeight::Regular) + 12.0)
            .min((end - rect.x - 16.0).max(12.0));
        if let Some(dot) = dot { status_dot(scene, pal, end - width, cy, dot); }
        section_header(scene, pal, Rect::new(end - width + 12.0, rect.y, width - 12.0, rect.h), right);
        end -= width + 8.0;
    }
    let mut start = rect.x + 16.0;
    if right.is_empty() && let Some(dot) = dot {
        status_dot(scene, pal, start, cy, dot);
        start += 12.0;
    }
    if !left.is_empty() && end > start {
        section_header(scene, pal, Rect::new(start, rect.y, end - start, rect.h), left);
    }
    scene.pop_clip();
}

pub(crate) struct ChoiceMenuLayout {
    pub bounds: Rect,
    pub search: Option<Rect>,
    pub rows: Rect,
    pub footer: Option<Rect>,
    pub visible: std::ops::Range<usize>,
    pub row_h: f32,
    pub scroll: f32,
    pub max_scroll: f32,
}

pub(crate) fn choice_menu_layout(body: Rect, anchor: Rect, count: usize, search: bool,
    footer: bool, touch: bool, scroll: f32) -> ChoiceMenuLayout {
    let row_h = super::menu::menu_row_height(touch);
    // Keep room for an option even when the whole body cannot fit all the chrome.
    let edge = ((body.h - row_h - 8.0) * 0.5).clamp(0.0, 8.0);
    let full_h = (body.h - 2.0 * edge).max(row_h + 8.0);
    let search = search && full_h >= 12.0 + 2.0 * row_h;
    let search_h = if search { row_h + 4.0 } else { 0.0 };
    let footer = footer && full_h >= 12.0 + search_h + 2.0 * row_h;
    let footer_h = if footer { row_h + 4.0 } else { 0.0 };
    let min_w = if footer { 200.0 } else { 160.0 };
    let w = anchor.w.max(min_w).min((body.w - 16.0).max(1.0));
    let content_h = row_h * count.max(1) as f32;
    let fixed_h = 8.0 + search_h + footer_h;
    let below = (body.bottom() - anchor.bottom() - 8.0).max(0.0);
    let above = (anchor.y - body.y - 8.0).max(0.0);
    let down = below >= fixed_h + 4.0 * row_h || above < fixed_h + row_h && below > above;
    let available = if down { below } else { above };
    let overlap = available < fixed_h + row_h;
    let h = (if overlap { full_h } else { available }).min(fixed_h + content_h.min(10.0 * row_h));
    let rows_h = h - fixed_h;
    let max_scroll = content_h - rows_h;
    let scroll = if touch && rows_h < 2.0 * row_h { (scroll / row_h).round() * row_h } else { scroll };
    let scroll = scroll.clamp(0.0, max_scroll.max(0.0));
    let x = (anchor.right() - w).clamp(body.x + 8.0, (body.right() - w - 8.0).max(body.x + 8.0));
    let y = match (overlap, down) {
        (false, true) => anchor.bottom(),
        (false, false) => anchor.y - h,
        (true, true) => body.bottom() - edge - h,
        (true, false) => body.y + edge,
    };
    let bounds = Rect::new(x, y, w, h);
    let rows = Rect::new(x + 4.0, y + 4.0 + search_h, w - 8.0, rows_h);
    let first = (scroll / row_h).floor() as usize;
    let end = (((scroll + rows_h) / row_h).ceil() as usize).min(count);
    ChoiceMenuLayout {
        bounds, rows, row_h, scroll, max_scroll,
        search: (search && h > 0.0).then(|| Rect::new(rows.x, y + 4.0, rows.w, row_h)),
        footer: (footer && h > 0.0).then(|| Rect::new(rows.x, rows.bottom() + 4.0, rows.w, row_h)),
        visible: first.min(end)..end,
    }
}

pub(crate) fn choice_menu_surface(scene: &mut SceneBuilder, pal: &Palette2026, plates: &mut super::surface::Plates, rect: Rect) {
    let depth = plates.float_depth(rect);
    super::surface::float(scene, pal, rect, super::surface::FloatKind::Menu, depth, plates);
    super::block_hits(scene, rect, "view:menu_body");
}

pub(crate) fn choice_menu_row(scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer,
    rect: Rect, title: &str, badge: Option<&str>, hit: Option<ButtonHit<'_>>, selected: bool) {
    let id = hit.as_ref().map_or_else(String::new, hit_id);
    super::menu::menu_row(scene, pal, rect, &id, selected, scene.motion(&id).hover);
    let tm = TypeRole::Ui.metrics();
    let meta = TypeRole::Meta.metrics();
    let mut end = rect.right() - 8.0;
    if selected {
        end -= 18.0;
        scene.icon(IconId::Check, Rect::new(end + 2.0, rect.y + (rect.h - 14.0) * 0.5, 14.0, 14.0), pal.fg2, ICON_STROKE);
    }
    if let Some(badge) = badge {
        let w = measure.measure_width(badge, meta.size, false, FontWeight::Regular).min(rect.w * 0.4);
        end -= w;
        label(scene, end, rect.y + (rect.h - meta.line_height) * 0.5, badge, pal.fg3, meta, FontWeight::Regular, w);
        end -= 6.0;
    }
    label(scene, rect.x + 8.0, rect.y + (rect.h - tm.line_height) * 0.5, title,
        if hit.is_some() { pal.fg1 } else { pal.fg3 }, tm, FontWeight::Regular, (end - rect.x - 8.0).max(0.0));
    if let Some(hit) = hit { super::hit(scene, rect, hit.action, hit.payload); }
}

fn choice_pill_width(measure: &dyn TextMeasurer, label: &str, touch: bool) -> f32 {
    pointer_size(measure.measure_width(label, TypeRole::Meta.metrics().size, false, FontWeight::Regular) + 18.0, touch)
}

pub(crate) fn choice_pills_width(measure: &dyn TextMeasurer, labels: &[&str], touch: bool) -> f32 {
    labels.iter().map(|label| choice_pill_width(measure, label, touch) + 4.0).sum::<f32>() - 4.0
}

pub(crate) fn choice_pills(scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer,
    rect: Rect, labels: &[(&str, &str)], touch: bool, action: &str, selected: impl Fn(usize) -> bool) {
    let widths: Vec<_> = labels.iter().map(|(label, _)| choice_pill_width(measure, label, touch)).collect();
    let mut x = rect.x;
    let tm = TypeRole::Meta.metrics();
    for (i, ((text, key), width)) in labels.iter().zip(widths).enumerate() {
        let face = Rect::new(x, rect.y + (rect.h - 22.0) * 0.5, width, 22.0);
        let (fill, ink) = if selected(i) { (pal.fg1, pal.bg1) } else { (pal.well, pal.fg2) };
        scene.fill_rect(face, fill, R_CHIP);
        let line = Rect::new(x + 4.0, face.y + (face.h - tm.line_height) * 0.5, width - 8.0, tm.line_height);
        scene.label(line, *text, ink, tm.size, false, FontWeight::Regular, vf_gpui::scene::TextAlign::Center);
        super::hit(scene, Rect::new(x, rect.y, width, rect.h), action, *key);
        x += width + 4.0;
    }
}

pub(crate) fn workbench_divider(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect) {
    scene.line(rect.x, rect.y, rect.x, rect.bottom(), pal.line, HAIRLINE);
}

pub(crate) fn workbench_footer(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect) {
    scene.fill_rect(rect, pal.bg1, 0.0);
    scene.line(rect.x, rect.y + 0.5, rect.right(), rect.y + 0.5, pal.line, HAIRLINE);
}

pub(crate) fn workbench_copy(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, text: &str, detail: &str) {
    let tm = TypeRole::Ui.metrics();
    let meta = TypeRole::Meta.metrics();
    let detail_h = if detail.is_empty() { 0.0 } else { meta.line_height };
    let y = rect.y + (rect.h - tm.line_height - detail_h) * 0.5;
    label(scene, rect.x, y, text, pal.fg1, tm, FontWeight::Regular, rect.w);
    if !detail.is_empty() {
        label(scene, rect.x, y + tm.line_height, detail, pal.fg3, meta, FontWeight::Regular, rect.w);
    }
}

pub(crate) fn workbench_footer_copy(scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer,
    rect: Rect, summary: &str, detail: &[String],
) {
    if detail.is_empty() && rect.w > 0.0 {
        // A summary without detail wraps onto a second line, so a long reason reads whole in the fixed footer.
        let tm = TypeRole::Ui.metrics();
        let lines = vf_gpui::text::wrap_text_lines(measure, summary, rect.w, tm.size, false, FontWeight::Regular);
        if lines.len() >= 2 {
            let y = rect.y + (rect.h - 2.0 * tm.line_height) * 0.5;
            let last = truncate_end(measure, &lines[1..].join(" "), tm.size, false, FontWeight::Regular, rect.w);
            label(scene, rect.x, y, &lines[0], pal.fg1, tm, FontWeight::Regular, rect.w);
            label(scene, rect.x, y + tm.line_height, last, pal.fg1, tm, FontWeight::Regular, rect.w);
            return;
        }
    }
    workbench_copy(scene, pal, rect, summary, detail.first().map_or("", String::as_str));
    if detail.len() < 2 { return; }
    let tm = TypeRole::Meta.metrics();
    let y = rect.y + (rect.h + TypeRole::Ui.metrics().line_height - tm.line_height) * 0.5;
    let mut x = rect.x + measure.measure_width(&detail[0], tm.size, tm.mono, FontWeight::Regular) + 12.0;
    for part in &detail[1..] {
        let room = rect.right() - x;
        if room <= 0.0 { break; }
        label(scene, x, y, part, pal.fg3, tm, FontWeight::Regular, room);
        x += measure.measure_width(part, tm.size, tm.mono, FontWeight::Regular) + 12.0;
    }
}

pub(crate) fn wrap_notice_lines(
    measure: &dyn TextMeasurer, text: &str, max_w: f32, tm: TypeMetrics, max_lines: usize,
) -> Vec<String> {
    if text.is_empty() { return Vec::new(); }
    if max_w <= 0.0 || max_lines == 0 { return vec![text.to_owned()]; }
    let lines = vf_gpui::text::wrap_text_lines(measure, text, max_w, tm.size, tm.mono, FontWeight::Regular);
    if lines.len() <= max_lines { return if lines.is_empty() { vec![text.to_owned()] } else { lines }; }
    let mut out = lines[..max_lines - 1].to_vec();
    out.push(truncate_end(measure, &lines[max_lines - 1..].join(" "), tm.size, tm.mono, FontWeight::Regular, max_w));
    out
}

pub(crate) fn workbench_notice(
    scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect,
    tone: vf_harness_proto::view::NoticeTone, copy_rect: Rect, text_lines: &[String], detail_lines: &[String],
) {
    use vf_harness_proto::view::NoticeTone;
    let (fill, icon, ink) = match tone {
        NoticeTone::Info => (pal.well, IconId::Chat, pal.fg2),
        NoticeTone::Warning => (pal.amber_bg, IconId::Warning, pal.amber),
        NoticeTone::Error => (pal.red_bg, IconId::X, pal.red),
    };
    let (tm, meta) = (TypeRole::Ui.metrics(), TypeRole::Meta.metrics());
    scene.fill_rect(rect, fill, R_CARD);
    scene.icon(icon, Rect::new(rect.x + 12.0, copy_rect.y + (tm.line_height - 16.0) * 0.5, 16.0, 16.0), ink, ICON_STROKE);
    let mut y = copy_rect.y;
    for line in text_lines {
        label(scene, copy_rect.x, y, line, pal.fg1, tm, FontWeight::Regular, copy_rect.w);
        y += tm.line_height;
    }
    if !detail_lines.is_empty() {
        if !text_lines.is_empty() { y += 2.0; }
        for line in detail_lines {
            label(scene, copy_rect.x, y, line, pal.fg3, meta, FontWeight::Regular, copy_rect.w);
            y += meta.line_height;
        }
    }
}

pub(crate) fn workbench_indent(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, depth: u64) {
    for i in 0..depth {
        let x = rect.x + i as f32 * 14.0 + 5.0;
        scene.line(x, rect.y, x, rect.bottom(), pal.line, TREE_GUIDE_STROKE);
    }
}

pub(crate) fn workbench_modified(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, cy: f32, reset: Option<&str>) {
    scene.dot(rect.x + rect.w * 0.5, cy, 3.0, pal.marker, 1.0, 0.0);
    if let Some(reset) = reset {
        super::hit_with_tooltip(scene, rect, "view:button", reset, "Reset", None);
    }
}

pub(crate) fn workbench_caption(scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer,
    rect: Rect, label_x: f32, mut value_x: f32, title: &str, (previous, value): (&str, &str), badge: &str, opens: bool) {
    let tm = TypeRole::Ui.metrics();
    let meta = TypeRole::Meta.metrics();
    let badge_w = measure.measure_width(badge, meta.size, false, FontWeight::Regular).min(rect.w * 0.25);
    let y = rect.y + (rect.h - tm.line_height) * 0.5;
    let right = rect.right() - if opens { 18.0 } else { 0.0 };
    let gap = if badge_w > 0.0 { 8.0 } else { 0.0 };
    let text_end = right - badge_w - gap;
    let label_end = if value.is_empty() { text_end } else { value_x - 12.0 };
    let label_w = (label_end - label_x).max(0.0);
    let title = truncate_end(measure, title, tm.size, false, FontWeight::Regular, label_w);
    label(scene, label_x, y, title, pal.fg2, tm, FontWeight::Regular, label_w);
    if !previous.is_empty() {
        let room = (text_end - value_x).max(0.0) * 0.5;
        let arrow = " → ";
        let arrow_w = measure.measure_width(arrow, tm.size, false, FontWeight::Regular);
        let previous = truncate_end(measure, previous, tm.size, false, FontWeight::Regular, (room - arrow_w).max(0.0));
        if !previous.is_empty() {
            let previous = format!("{previous}{arrow}");
            let width = measure.measure_width(&previous, tm.size, false, FontWeight::Regular).min(room);
            label(scene, value_x, y, previous, pal.fg3, tm, FontWeight::Regular, width);
            value_x += width;
        }
    }
    let value_w = (text_end - value_x).max(0.0);
    let shortened;
    let value = if opens {
        shortened = crate::lightbox::truncate_middle_with(measure, value, tm.size, false, FontWeight::Regular, value_w);
        shortened.as_str()
    } else { value };
    label(scene, value_x, y, value, pal.fg1, tm, FontWeight::Regular, value_w);
    label(scene, right - badge_w, y + tm.line_height - meta.line_height, badge,
        pal.fg3, meta, FontWeight::Regular, badge_w);
    if opens {
        scene.icon(IconId::ChevRight, Rect::new(right + 6.0, rect.y + (rect.h - 12.0) * 0.5, 12.0, 12.0), pal.fg3, ICON_STROKE);
    }
}

pub(crate) fn breadcrumb(scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer,
    rect: Rect, parent: Option<&str>, title: &str,
) {
    let (legacy_parent, leaf) = title.rsplit_once(" / ").map_or((None, title), |(parent, leaf)| (Some(parent), leaf));
    let prefix = parent.or(legacy_parent).filter(|title| !title.is_empty())
        .map_or(String::new(), |title| format!("{title} / "));
    let tm = TypeRole::Ui.metrics();
    let y = rect.y + (rect.h - tm.line_height) * 0.5;
    let prefix_w = measure.measure_width(&prefix, tm.size, false, FontWeight::Regular).min(rect.w * 0.65);
    label(scene, rect.x, y, &prefix, pal.fg3, tm, FontWeight::Regular, prefix_w);
    label(scene, rect.x + prefix_w, y, leaf, pal.fg1, tm, FontWeight::Medium, rect.w - prefix_w);
}

pub(crate) fn workbench_canvas(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect) {
    scene.fill_rect(rect, pal.bg0, 0.0);
}

pub(crate) fn canvas_empty(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, text: &str) {
    let tm = TypeRole::Ui.metrics();
    scene.label(rect, text, pal.fg3, tm.size, false, FontWeight::Regular, vf_gpui::scene::TextAlign::Center);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_columns_keep_two_columns_on_a_phone_and_leave_wide_layouts_alone() {
        for count in [2, 3, 4, 8] {
            assert_eq!(tile_columns(342.0, count, false), (2, 165.0), "{count}");
        }
        assert_eq!(tile_columns(200.0, 4, false).0, 1);
        assert_eq!(tile_columns(740.0, 8, false), (4, 176.0));
        assert_eq!(tile_columns(1592.0, 8, false).0, 8);
    }

    #[test]
    fn choice_menu_overlaps_its_trigger_when_neither_side_fits() {
        for (height, anchor_y, down) in [(246.0, 100.0, true), (320.0, 146.0, false)] {
            let body = Rect::new(0.0, 0.0, 390.0, height);
            let anchor = Rect::new(230.0, anchor_y, 120.0, 44.0);
            let layout = choice_menu_layout(body, anchor, 2, true, true, true, 12.0);
            assert!(layout.bounds.intersect(anchor).h > 0.0, "{height}");
            assert!(layout.rows.h >= layout.row_h, "{height}");
            if down {
                assert_eq!(layout.bounds.bottom(), body.bottom() - 8.0);
            } else {
                assert_eq!(layout.bounds.y, body.y + 8.0);
            }
            assert!(layout.search.is_some() && layout.footer.is_some());
            assert!(!layout.visible.is_empty());
        }
    }

    #[test]
    fn choice_menu_stays_on_one_side_with_edge_spacing_and_ten_rows_at_most() {
        let body = Rect::new(40.0, 60.0, 380.0, 800.0);
        for (y, touch, count, chrome, opens_down, limited_by_space) in [
            (80.0, true, 20, true, true, false),
            (812.0, true, 20, true, false, false),
            (520.0, true, 20, true, true, true),
            (560.0, true, 20, true, false, true),
            (80.0, false, 3, false, true, false),
        ] {
            let anchor = Rect::new(255.0, y, 120.0, 44.0);
            let layout = choice_menu_layout(body, anchor, count, chrome, chrome, touch, 12.0);
            let bounds = layout.bounds;
            assert_eq!(bounds.y >= anchor.bottom(), opens_down, "anchor y={y}");
            assert_eq!(bounds.intersect(anchor).h, 0.0);
            assert!(bounds.y >= body.y + 8.0 && bounds.bottom() <= body.bottom() - 8.0);
            let fixed = 8.0 + if chrome { 2.0 * (layout.row_h + 4.0) } else { 0.0 };
            let max_h = fixed + layout.row_h * count.min(10) as f32;
            assert_eq!(bounds.h < max_h, limited_by_space, "anchor y={y}");
            assert_eq!(layout.search.is_some(), chrome);
            assert_eq!(layout.footer.is_some(), chrome);
            if let (Some(search), Some(footer)) = (layout.search, layout.footer) {
                assert!(search.bottom() <= layout.rows.y && layout.rows.bottom() <= footer.y);
                assert!(footer.bottom() <= bounds.bottom() && footer.h == layout.row_h);
            }
            assert_eq!(layout.max_scroll, layout.row_h * count as f32 - layout.rows.h);
        }
    }
    #[test]
    fn breadcrumb_uses_the_parent_and_keeps_the_legacy_leaf() {
        use vf_gpui::scene::DrawCommand;
        let pal = Palette2026::light();
        let measure = vf_gpui::text::CachedTextMeasurer::new();
        for (parent, title, expected) in [
            (Some("Create"), "Gallery / #1", "Create / "),
            (Some("Gallery"), "Gallery / #1", "Gallery / "),
            (Some("Gallery"), "#1", "Gallery / "),
            (None, "Gallery / #1", "Gallery / "),
        ] {
            let mut scene = SceneBuilder::new(390.0, 844.0, 2.0);
            breadcrumb(&mut scene, &pal, &measure, Rect::new(48.0, 50.0, 180.0, 44.0), parent, title);
            let scene = scene.finish();
            let texts: Vec<_> = scene.commands.iter().filter_map(|cmd| match cmd {
                DrawCommand::Text { text, weight, color, .. } => Some((text.as_str(), *weight, color.clone())),
                _ => None,
            }).collect();
            assert_eq!(texts, [(expected, 400, pal.fg3.to_css()), ("#1", 500, pal.fg1.to_css())]);
        }
    }

    #[test]
    fn opening_caption_keeps_both_ends_of_a_long_value() {
        use vf_gpui::scene::DrawCommand;
        let mut scene = SceneBuilder::new(390.0, 844.0, 2.0);
        let value = "Morning tide with the full harbor photo series 2048";
        workbench_caption(&mut scene, &Palette2026::light(), &vf_gpui::text::CachedTextMeasurer::new(),
            Rect::new(16.0, 40.0, 220.0, 44.0), 16.0, 100.0, "Conversation", ("", value), "", true);
        assert!(scene.finish().commands.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. }
            if text.starts_with("Morning") && text.contains('…') && text.ends_with("2048"))));
    }
}
