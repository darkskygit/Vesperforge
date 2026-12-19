use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, HitHoverStyle, IconId, PathData, SceneBuilder, TextAlign};
use vf_gpui::text::TextMeasurer;
use vf_gpui::theme::Color;

use crate::lightbox::{ViewerItem, truncate_middle_with};
use crate::tokens::{HAIRLINE, Palette2026, R_CHIP, RectExt, TOUCH_TARGET, TypeRole};
use crate::ui::{ButtonHit, ButtonKind, ControlSurface, META_GAP, MetaOverflow, hit::hit_id, hit_styled, icon_button, meta_row,
    segmented_for_pointer, segmented_width_for_pointer};
use crate::ui::surface::FloatDepth;

pub(crate) fn thumb(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, hash: &str, hit: Option<ButtonHit<'_>>) {
    thumbnail(scene, pal, rect, hash, hit, true);
}

pub(crate) fn thumb_contain(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, hash: &str, hit: Option<ButtonHit<'_>>) {
    thumbnail(scene, pal, rect, hash, hit, false);
}

pub(crate) fn framed_thumb_contain(
    scene: &mut SceneBuilder, pal: &Palette2026, measurer: &dyn TextMeasurer,
    rect: Rect, hash: &str, overflow: Option<usize>, hit: ButtonHit<'_>,
) {
    thumb_contain(scene, pal, rect, hash, Some(hit));
    if let Some(extra) = overflow {
        scene.fill_rect(rect, crate::tokens::VIEWER_SCRIM, R_CHIP);
        let (text, tm, weight) = (format!("+{extra}"), TypeRole::Title.metrics(), FontWeight::Medium);
        let width = measurer.measure_width(&text, tm.size, tm.mono, weight);
        scene.text(rect.x + (rect.w - width) * 0.5, rect.y + (rect.h - tm.line_height) * 0.5,
            text, vf_gpui::theme::Color::rgb(255, 255, 255), tm.size, tm.line_height, tm.mono, weight, false, None);
    }
    scene.stroke_rect(rect, pal.line, HAIRLINE, R_CHIP, false);
}

fn thumbnail(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, hash: &str, hit: Option<ButtonHit<'_>>, cover: bool) {
    scene.fill_rect(rect, pal.well, R_CHIP);
    if cover { scene.image_cover(hash, rect, R_CHIP); }
    else { scene.image_contain(hash, rect, R_CHIP); }
    if let Some(hit) = hit {
        let id = hit_id(&hit);
        let hover = scene.motion(&id).hover;
        scene.mark_hit_styled(&id);
        if hover > 0.0 {
            scene.fill_rect(rect, pal.hover.faded(hover), R_CHIP);
        }
        if let Some((tip, key)) = hit.tooltip {
            scene.tooltip(&id, tip, key);
        }
        scene.push_hit(HitRegion {
            id, rect: hit.target.unwrap_or(rect), cursor: CursorKind::Pointer,
            action: hit.action.to_owned(), payload: hit.payload,
        });
    }
}

pub(crate) fn thumb_width(size: Option<[u32; 2]>, height: f32) -> f32 {
    match size {
        Some([w, h]) if w > 0 && h > 0 => (height * w as f32 / h as f32).clamp(48.0, 112.0),
        _ => height,
    }
}

pub(crate) const VIEWER_TITLE_H: f32 = 24.0;

pub(crate) fn viewer_footer_top(viewport: Rect, narrow: bool, comparing: bool) -> f32 {
    let inset = if narrow { 12.0 } else { 16.0 };
    let caption = if comparing { 0.0 } else { TypeRole::mono_meta().line_height + 6.0 };
    viewport.bottom() - inset - TOUCH_TARGET - caption
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn viewer_navigation(
    scene: &mut SceneBuilder, measurer: &dyn TextMeasurer, viewport: Rect, narrow: bool,
    position: usize, total: usize, show_arrows: bool, comparing: bool, zoom: Option<f32>,
) {
    let white = Color::rgb(255, 255, 255);
    let size = TOUCH_TARGET;
    let tm = TypeRole::mono_meta();
    let y = viewer_footer_top(viewport, narrow, comparing);
    let x = viewport.x + viewport.w * 0.5;
    let mut label = format!("{position} / {total}");
    if let Some(zoom) = zoom { label.push_str(&format!("  {zoom:.0}%")); }
    let center_w = (measurer.measure_width(&label, tm.size, true, FontWeight::Regular) + 20.0).max(size);
    const MODES: [(&str, &str); 2] = [("Single", "single"), ("Compare", "compare")];
    let mode_width = segmented_width_for_pointer(measurer, &["Single", "Compare"], true);
    let arrows_w = if show_arrows { center_w + size * 2.0 + 8.0 } else { 0.0 };
    let left = x - (arrows_w + mode_width) * 0.5;
    let dark = Palette2026::dark();
    let controls = dark.float;
    let mut pal = Palette2026 { hover: white.faded(0.14), sel: white.faded(0.22), fg2: white, ..dark };
    let style = ButtonKind::Ghost.style();
    if show_arrows {
        let center = Rect::new(left + size, y, center_w, size);
        let h = super::toggle::SEG_H;
        scene.fill_rect(Rect::new(left, y + (size - h) * 0.5, center_w + size * 2.0, h), controls, R_CHIP);
        scene.label(center, label, white, tm.size, true, FontWeight::Regular, TextAlign::Center);
        for (bx, icon, action, tip) in [
            (left, IconId::ChevLeft, "viewer:previous", "Previous image"),
            (center.right(), IconId::ChevRight, "viewer:next", "Next image"),
        ] {
            let button = Rect::new(bx, y, size, size);
            icon_button(scene, &pal, button, style.compact(), icon,
                ButtonHit { target: Some(button), ..ButtonHit::new(action, "") }, (tip, None));
        }
    }
    pal.control_well = controls;
    pal.float_2 = white.mix(controls, 0.16);
    pal.fg2 = dark.fg2;
    let selected = usize::from(comparing);
    segmented_for_pointer(scene, &pal, ControlSurface::Float(FloatDepth::Nested), measurer,
        left + arrows_w + mode_width, y + size * 0.5, &MODES, selected, selected as f32,
        "viewer:toggle_compare", true);
    for (label, payload) in MODES {
        scene.tooltip(format!("viewer:toggle_compare:{payload}"), label, Some("C"));
    }
}

/// The single image caption on a chip, so it stays legible over a bright image.
pub(crate) fn viewer_caption(scene: &mut SceneBuilder, measurer: &dyn TextMeasurer, rect: Rect, parts: &[String], t: f32) {
    let parts: Vec<_> = parts.iter().filter(|part| !part.is_empty()).collect();
    if parts.is_empty() { return; }
    let tm = TypeRole::mono_meta();
    let (pad_x, pad_y) = (8.0, 3.0);
    let width = parts.iter().map(|part| measurer.measure_width(part, tm.size, tm.mono, FontWeight::Regular)).sum::<f32>()
        + META_GAP * (parts.len() - 1) as f32;
    let room = (rect.w - 2.0 * pad_x).max(0.0);
    let chip = Rect::new(rect.x, rect.y - pad_y, width.min(room) + 2.0 * pad_x, tm.line_height + 2.0 * pad_y);
    scene.fill_rect(chip, Palette2026::dark().float.faded(t), R_CHIP);
    let ink = Color::rgb(255, 255, 255).faded(0.7 * t);
    meta_row(scene, measurer, Rect::new(rect.x + pad_x, rect.y, room, tm.line_height), tm,
        parts.into_iter().map(|part| (part, ink)), MetaOverflow::Ellipsis, false, FontWeight::Regular);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn viewer_cell(
    scene: &mut SceneBuilder, pal: &Palette2026, measurer: &dyn TextMeasurer,
    body: Rect, image: Rect, item: &ViewerItem, index: usize, active: bool,
) {
    const RADIUS: f32 = 10.0;
    let body = body.snap(scene.dpr());
    let cell = Rect::new(body.x, body.y - VIEWER_TITLE_H, body.w, body.h + VIEWER_TITLE_H);
    let white = Color::rgb(255, 255, 255);
    scene.fill_rect(cell, Color::rgb(0, 0, 0), RADIUS);
    scene.push_clip(body);
    scene.image_cover(&item.hash, image, 0.0);
    scene.pop_clip();
    // The rectangular image clip ends at the cell's two rounded bottom corners.
    let r = RADIUS.min(body.w * 0.5).min(body.h);
    let (left, right, bottom) = (body.x, body.right(), body.bottom());
    let corners = PathData::new()
        .arc(left + r, bottom - r, r, 180.0, -90.0).line_to(left, bottom).close()
        .arc(right - r, bottom - r, r, 0.0, 90.0).line_to(right, bottom).close();
    scene.path(&corners, pal.bg0, None);

    let tm = TypeRole::Meta.metrics();
    let fallback;
    let label = if item.name.is_empty() {
        fallback = format!("#{}", index + 1);
        &fallback
    } else {
        &item.name
    };
    let pad = 8.0;
    let title = Rect::new(cell.x + pad, cell.y, (cell.w - 2.0 * pad).max(0.0), VIEWER_TITLE_H);
    let mut name_width = title.w;
    if let Some([w, h]) = item.size {
        let dims = format!("{w}×{h}");
        let width = measurer.measure_width(&dims, tm.size, true, FontWeight::Regular).min(title.w);
        scene.label(Rect::new(title.right() - width, title.y, width, title.h),
            dims, white.faded(0.6), tm.size, true, FontWeight::Regular, TextAlign::Right);
        name_width = (name_width - width - pad).max(0.0);
    }
    let text = truncate_middle_with(measurer, label, tm.size, false, FontWeight::Regular, name_width);
    scene.label(Rect { w: name_width, ..title }, text, white.faded(0.9),
        tm.size, false, FontWeight::Regular, TextAlign::Left);
    if active {
        scene.stroke_rect(cell.inset(1.0, 1.0), pal.active, 2.0, RADIUS - 1.0, false);
        hit_styled(scene, cell, "viewer:image", "", HitHoverStyle::None);
    } else {
        hit_styled(scene, cell, "viewer:focus_cell", index.to_string(), HitHoverStyle::None);
    }
}
