use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;

use crate::tokens::{Palette2026, R_CHIP, RectExt, TypeRole, pointer_size, truncate_end};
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
    pub leading: Option<RowLeading>,
    pub subtitle: &'a str,
    pub progress: Option<f32>,
    pub progress_text: &'a str,
    pub inactive: bool,
    pub control_w: f32,
    pub external: bool,
    pub process_count: Option<&'a str>,
    pub detail: Option<(&'a str, (bool, IconId))>,
    pub value: &'a str,
    pub status: Option<StatusDot>,
    pub trailing: Option<(ButtonHit<'a>, IconId, &'a str)>,
    pub emphasis: bool,
    pub selected: bool,
    pub hovered: bool,
}

pub(crate) fn list_row(
    scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer, rect: Rect,
    hit: ButtonHit<'_>, row: ListRow<'_>,
) {
    let id = hit_id(&hit);
    let hover = scene.motion(&id).hover;
    if row.selected {
        scene.fill_rect(rect, pal.sel, R_CHIP);
    } else if row.hovered || hover > 0.0 {
        scene.fill_rect(rect, pal.hover.faded(if hover > 0.0 { hover } else { 1.0 }), R_CHIP);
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
        if let Some((detail, (active, icon))) = row.detail {
            tail -= 12.0;
            scene.icon(icon, Rect::new(tail, cy - 6.0, 12.0, 12.0),
                if active { pal.accent } else { pal.fg2 }, ICON_STROKE);
            let width = measure.measure_width(detail, tm.size, true);
            tail -= width + 7.0;
            scene.text(tail, cy - tm.line_height * 0.5, detail, pal.fg3, tm.size, tm.line_height,
                true, FontWeight::Regular, false, None);
            tail -= 7.0;
        }
        if !row.value.is_empty() {
            tail -= measure.measure_width(row.value, tm.size, true);
            scene.text(tail, cy - tm.line_height * 0.5, row.value, pal.fg3, tm.size, tm.line_height,
                true, FontWeight::Regular, false, None);
            if row.status.is_some() {
                tail -= 7.0;
            }
        }
        if let Some(count) = row.process_count {
            if !row.value.is_empty() {
                tail -= 8.0;
            }
            tail -= measure.measure_width(count, tm.size, true);
            scene.text(tail, cy - tm.line_height * 0.5, count, pal.fg3, tm.size, tm.line_height,
                true, FontWeight::Regular, false, None);
            tail -= 17.0;
            scene.icon(IconId::Terminal, Rect::new(tail, cy - 6.0, 12.0, 12.0), pal.fg2, ICON_STROKE);
            tail -= 7.0;
        }
        if let Some(status) = row.status {
            tail -= STATUS_DOT_W;
            status_dot(scene, pal, tail, cy, status);
        }
    }
    let external_at_title = row.external && !row.value.is_empty();
    if row.external && !external_at_title {
        tail -= 16.0;
        scene.icon(IconId::External, Rect::new(tail, cy - 6.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
    }
    let tm = TypeRole::Ui.metrics();
    let title_y = cy - tm.line_height * 0.5 - if row.subtitle.is_empty() && row.progress_text.is_empty() { 0.0 } else { 7.0 };
    let title_cy = title_y + tm.line_height * 0.5;
    let mut x = rect.x + 8.0;
    if let Some(leading) = row.leading {
        let marker_cy = if row.progress_text.is_empty() { cy } else { title_cy };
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
    let title_width = if external_at_title { (width - 16.0).max(0.0) } else { width };
    let title = truncate_end(measure, row.title, tm.size, false, title_width);
    let ink = if row.inactive { pal.fg3 } else if row.emphasis { pal.fg1 } else { pal.fg2 };
    if external_at_title && width >= 16.0 {
        let title_w = measure.measure_width(&title, tm.size, false).min(title_width);
        scene.icon(IconId::External, Rect::new(x + title_w + 4.0, title_cy - 6.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
    }
    label(scene, x, title_y, title, ink, tm, FontWeight::Regular, title_width);
    if !row.subtitle.is_empty() {
        let meta = TypeRole::Meta.metrics();
        let steps_w = if row.progress_text.is_empty() { 0.0 }
            else { measure.measure_width(row.progress_text, meta.size, true) + 8.0 };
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
        scene.push_hit(vf_gpui::input::HitRegion {
            id, rect: hit.target.unwrap_or(rect), cursor: if hit.action.is_empty() {
                vf_gpui::input::CursorKind::Default
            } else { vf_gpui::input::CursorKind::Pointer },
            action: hit.action.to_owned(), payload: hit.payload,
        });
    }
    if let Some((hit, face, icon, tip)) = trailing {
        icon_button(scene, pal, face, ButtonKind::Ghost.style().compact(), icon, hit, (tip, None));
    }
}

const FIELD_LABEL_W: f32 = 96.0;

pub(crate) fn field_row_stacks(measurer: &dyn TextMeasurer, width: f32, value: &str) -> bool {
    FIELD_LABEL_W + measurer.measure_width(value, TypeRole::Ui.metrics().size, true) > width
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
    let shown = crate::perm_rules::truncate_middle(measurer, value, tm.size, true, value_w);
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

pub(crate) fn section_bar(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, title: &str, fold: Option<(&str, bool)>, touch: bool) {
    if let Some((key, closed)) = fold {
        let face = Rect::new(rect.x - 4.0, rect.y, 22.0, rect.h);
        let icon = if closed { IconId::ChevRight } else { IconId::ChevDown };
        let target = touch.then(|| page_control_target(Rect::new(face.x, face.y, pointer_size(face.w, touch), face.h), touch));
        icon_button(scene, pal, face, ButtonKind::Ghost.style().compact(), icon,
            ButtonHit { target, ..ButtonHit::new("view:fold", key) }, (title, None));
        section_header(scene, pal, Rect::new(face.right() + 4.0, rect.y, (rect.w - 26.0).max(0.0), rect.h), title);
    } else {
        section_header(scene, pal, rect, title);
    }
}

pub(crate) fn field_row_layout(scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer,
    rect: Rect, name: &str, control_w: f32, stretch: bool, narrow: bool) -> Rect {
    let tm = TypeRole::Ui.metrics();
    let label_w = measure.measure_width(name, tm.size, false);
    let stack = (narrow && stretch) || label_w + 12.0 + control_w > rect.w;
    let y = if stack { rect.y } else { rect.y + (rect.h - tm.line_height) * 0.5 };
    label(scene, rect.x, y, name, pal.fg2, tm, FontWeight::Regular, rect.w);
    if stack { Rect::new(rect.x, rect.y + tm.line_height + 4.0, if stretch { rect.w } else { control_w }, rect.h) }
    else { Rect::new(rect.right() - control_w, rect.y, control_w, rect.h) }
}

pub(crate) fn tile_card(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, hash: &str) {
    let dpr = scene.dpr();
    let size = (rect.w * dpr).round() / dpr;
    let square = Rect::new((rect.x * dpr).round() / dpr, (rect.y * dpr).round() / dpr, size, size);
    super::media::thumb_contain(scene, pal, square, hash, None);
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
        let width = (measure.measure_width(right, TypeRole::Meta.metrics().size, false) + 12.0)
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

pub(crate) fn choice_menu(scene: &mut SceneBuilder, pal: &Palette2026, plates: &mut super::surface::Plates,
    body: Rect, anchor: Rect, options: &[(&str, &str)], touch: bool, scroll: f32,
    selected: impl Fn(usize) -> bool) -> (Rect, f32) {
    let row_h = super::menu::menu_row_height(touch);
    let w = anchor.w.max(160.0).min((body.w - 16.0).max(1.0));
    let content_h = 8.0 + row_h * options.len() as f32;
    let h = content_h.min(body.h);
    let max_scroll = content_h - h;
    let scroll = scroll.min(max_scroll);
    let x = (anchor.right() - w).clamp(body.x + 8.0, (body.right() - w - 8.0).max(body.x + 8.0));
    let y = if anchor.bottom() + h <= body.bottom() { anchor.bottom() }
        else { (anchor.y - h).max(body.y) };
    let rect = Rect::new(x, y, w, h);
    let prev = scene.layer();
    scene.set_layer(vf_gpui::scene::LayerId::Overlay);
    let depth = plates.float_depth(rect);
    super::surface::float(scene, pal, rect, super::surface::FloatKind::Menu, depth, plates);
    scene.push_clip(rect);
    super::block_hits(scene, rect, "view:menu_body");
    for (i, (title, key)) in options.iter().enumerate() {
        let row = Rect::new(x + 4.0, y + 4.0 + i as f32 * row_h - scroll, w - 8.0, row_h);
        if row.intersect(rect).h <= 0.0 { continue; }
        let id = format!("view:button:{key}");
        super::menu::menu_row(scene, pal, row, &id, selected(i), scene.motion(&id).hover);
        let tm = TypeRole::Ui.metrics();
        label(scene, row.x + 8.0, row.y + (row.h - tm.line_height) * 0.5, *title, pal.fg1, tm, FontWeight::Regular, row.w - 16.0);
        super::hit(scene, row, "view:button", *key);
    }
    scene.pop_clip();
    scene.set_layer(prev);
    (rect, max_scroll)
}
