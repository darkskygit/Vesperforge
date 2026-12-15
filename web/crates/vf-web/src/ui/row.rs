use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;

use crate::tokens::{Palette2026, R_CHIP, RectExt, TypeRole, truncate_end};
use crate::ui::status::{STATUS_DOT_W, StatusDot, status_dot};
use crate::ui::{ButtonHit, ButtonKind, icon_button};
use crate::ui::{hit::hit_id, label};

pub(crate) struct ListRow<'a> {
    pub title: &'a str,
    pub leading: Option<IconId>,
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
    let right = rect.right() - 8.0;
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
        if let Some(status) = row.status {
            tail -= STATUS_DOT_W;
            status_dot(scene, pal, tail, cy, status);
        }
    }
    let mut x = rect.x + 8.0;
    if let Some(icon) = row.leading {
        scene.icon(icon, Rect::new(x, cy - 6.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
        x += 16.0;
    }
    let tm = TypeRole::Ui.metrics();
    let width = (tail - 8.0 - x).max(0.0);
    let title = truncate_end(measure, row.title, tm.size, false, width);
    let ink = if row.emphasis { pal.fg1 } else { pal.fg2 };
    label(scene, x, cy - tm.line_height * 0.5, title, ink, tm, FontWeight::Regular, width);
    if let Some((tip, key)) = hit.tooltip {
        scene.tooltip(&id, tip, key);
    }
    scene.push_hit(vf_gpui::input::HitRegion {
        id, rect: hit.target.unwrap_or(rect), cursor: vf_gpui::input::CursorKind::Pointer,
        action: hit.action.to_owned(), payload: hit.payload,
    });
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
