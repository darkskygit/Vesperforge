use super::*;
use crate::ui::image_canvas::{self, ImageGeometry, compare_cell, pan_fraction};
use vf_gpui::input::{CursorKind, HitRegion};
use vf_harness_proto::view::StageMode;

pub(crate) struct StageFrame {
    pub rect: Rect,
    pub cells: Vec<ImageGeometry>,
    pub dpr: f32,
}

#[derive(Clone)]
pub(crate) struct StagePress {
    pub id: String,
    pub index: usize,
    pub x: f32,
    pub y: f32,
    pub pan: (f32, f32),
    pub divider: bool,
}

#[derive(Clone)]
pub(crate) struct StageState {
    zoom: f32,
    actual: bool,
    pub pan: (f32, f32),
    pub split: f32,
    pub wipe: bool,
    overlay: bool,
}

impl Default for StageState {
    fn default() -> Self {
        Self { zoom: 1.0, actual: false, pan: (0.0, 0.0), split: 0.5, wipe: false, overlay: false }
    }
}

impl StageState {
    pub fn zoomed(&self) -> bool { self.actual || self.zoom != 1.0 }

    pub fn scale(&self, cell: ImageGeometry, dpr: f32) -> f32 {
        if self.actual { cell.actual_zoom(dpr) } else { self.zoom }
    }

    pub fn toggle_zoom(&mut self) {
        self.actual = !self.zoomed();
        self.zoom = 1.0;
        self.pan = (0.0, 0.0);
    }

    pub fn wheel(&mut self, cell: ImageGeometry, dpr: f32, x: f32, y: f32, delta: f32) {
        if !delta.is_finite() || delta == 0.0 { return; }
        let scale = self.scale(cell, dpr);
        let old = cell.image(scale, self.pan);
        let actual = cell.actual_zoom(dpr);
        let zoom = (scale * (-delta * 0.002).exp()).clamp(actual.min(1.0), actual.max(16.0));
        let new = cell.image(zoom, (0.0, 0.0));
        let (ox, oy) = cell.overflow(zoom);
        let scale = zoom / scale;
        self.pan = (
            pan_fraction(x - (x - old.x) * scale - new.x, ox),
            pan_fraction(y - (y - old.y) * scale - new.y, oy),
        );
        self.zoom = zoom;
        self.actual = false;
    }

    pub fn drag(&mut self, frame: &StageFrame, press: &StagePress, x: f32, y: f32) {
        if press.divider {
            self.split = ((x - frame.rect.x) / frame.rect.w).clamp(0.0, 1.0);
        } else if let Some(cell) = frame.cells.get(press.index) {
            let (ox, oy) = cell.overflow(self.scale(*cell, frame.dpr));
            if ox > 0.0 { self.pan.0 = pan_fraction(press.pan.0 * ox + x - press.x, ox); }
            if oy > 0.0 { self.pan.1 = pan_fraction(press.pan.1 * oy + y - press.y, oy); }
        }
    }

    pub fn toggle(&mut self, button: &str) {
        match button {
            "zoom" => self.toggle_zoom(),
            "wipe" => self.wipe = !self.wipe,
            "overlay" => self.overlay = !self.overlay,
            _ => {}
        }
    }
}

pub(super) fn dimensions(item: &Value) -> (f32, f32) {
    let size = |key: &str| item[key].as_u64().and_then(|n| u32::try_from(n).ok()).filter(|n| *n > 0);
    match (size("width"), size("height")) {
        (Some(w), Some(h)) => (w as f32, h as f32),
        _ => (4.0, 3.0),
    }
}

fn wipe_clips(rect: Rect, split: f32) -> [Rect; 2] {
    let width = rect.w * split;
    [Rect { w: width, ..rect }, Rect { x: rect.x + width, w: rect.w - width, ..rect }]
}

fn box_rect(area: Rect, item: &Value) -> Option<Rect> {
    let n = |key: &str| item[key].as_f64().filter(|x| (0.0..=1.0).contains(x)).map(|x| x as f32);
    let rect = Rect::new(area.x + n("x")? * area.w, area.y + n("y")? * area.h, n("w")? * area.w, n("h")? * area.h)
        .intersect(area);
    (rect.w > 0.0 && rect.h > 0.0).then_some(rect)
}

/// A stage stacked above the inspector leaves room for the rows below it.
const COMPACT_STAGE_H: f32 = 160.0;

impl Draw<'_, '_> {
    pub(super) fn aspect_box(
        &mut self, rect: Rect, id: &str, expressions: [&str; 3], select: Option<&ViewAction>,
        item: Option<&Value>, overlay: bool,
    ) {
        let [width, height, boxes] = expressions;
        let size = |expr| self.value(expr, item).as_f64().map(|x| x as f32).filter(|x| x.is_finite() && *x > 0.0);
        let (Some(w), Some(h)) = (size(width), size(height)) else { return; };
        let ratio = w / h;
        if !ratio.is_finite() || ratio <= 0.0 { return; }
        let area = ImageGeometry::fit(rect, (ratio, 1.0)).image(1.0, (0.0, 0.0));
        image_canvas::aspect_frame(self.scene, self.pal, area, overlay);
        let boxes = self.value(boxes, item);
        self.scene.push_clip(area);
        for (index, item) in boxes.as_array().into_iter().flatten().enumerate() {
            let Some(face) = box_rect(area, item) else { continue; };
            let warning = item["tone"] == "warning";
            let selected = item["selected"] == true;
            image_canvas::aspect_region(self.scene, self.pal, face, selected, warning);
            self.scene.push_clip(face);
            let room = (face.w - 8.0).max(0.0);
            let text = label_text(self.measure, (room - 10.0).max(0.0), item);
            if !text.is_empty() {
                let w = self.measure.measure_width(&text, TypeRole::Meta.metrics().size, false, FontWeight::Regular);
                let label = Rect::new(face.x + 4.0, face.y + 4.0, (w + 10.0).min(room), 20.0);
                image_canvas::aspect_label(self.scene, self.pal, label, &text);
            }
            let key = format!("{id}/box/{index}");
            if let Some(select) = select && self.bind(&key, select, Some(item), item["id"].clone(), None) {
                ui::hit(self.scene, face, "view:button", key);
            }
            self.scene.pop_clip();
        }
        self.scene.pop_clip();
    }

    pub(super) fn stage(&mut self, node: &ViewNode, rect: Rect, id: &str, item: Option<&Value>) -> f32 {
        let ViewNode::Stage { images_expr, selection_list, mode, overlay, on_select, on_prev, on_next, .. } = node else { unreachable!() };
        let data = self.value(images_expr, item);
        let descriptor = |row: &Value| row["hash"].as_str().map(str::trim).is_some_and(|hash| !hash.is_empty());
        let mut images: Vec<_> = selection_list.as_deref().and_then(|id| self.queries?.values().find(|page| page.selection_id() == Some(id))).into_iter()
            .flat_map(|page| page.selected.iter().filter_map(|key| page.selected_item(key)))
            .filter(|row| descriptor(row)).take(4).collect();
        let compares = images.len() >= 2;
        if !compares {
            images = data.as_array().into_iter().flatten().filter(|row| descriptor(row)).take(4).collect();
        }
        let count = images.len();
        if selection_list.is_some() && count == 0 && data.is_null() { return 0.0; }
        let samples = *mode == StageMode::Samples;
        let stage_id = format!("{}/{id}", self.instance);
        // The compared images follow the selection, so no single image is current.
        let steps = [("prev", on_prev), ("next", on_next)].map(|(step, action)| {
            let id = format!("{stage_id}/step/{step}");
            let action = action.as_ref().filter(|_| count > 0 && !compares)?;
            self.bind(&id, action, item, Value::Null, None).then_some(id)
        });
        self.frame.stage_steps.push((stage_id.clone(), steps));
        let default = StageState::default();
        let state = self.page.interaction.stages.get(&stage_id).unwrap_or(&default);
        let bar = if self.touch() { 44.0 } else { 32.0 };
        let toolbar = !samples && count > 0;
        // A centered stage needs room below it for the list's batch bar and both adjoining gaps.
        let batch_space = 2.0 * (super::collection::selection_bar_reserve(self.touch()) + 16.0);
        let margin = if compares && node.anchor_id().is_some() && self.body.h - bar - batch_space >= COMPACT_STAGE_H {
            batch_space
        } else {
            24.0
        };
        let available = (self.body.h - bar - margin).max(1.0);
        let height = match (self.solo_stage, self.compact_stage) {
            (true, false) => available,
            (true, true) => (rect.w * 0.78).clamp(1.0, 300.0).min(available),
            (false, true) => (rect.w * 0.62).clamp(1.0, COMPACT_STAGE_H).min(available),
            (false, false) => (rect.w * 0.62).clamp(1.0, available),
        };
        let area = Rect { y: rect.y + if toolbar { bar } else { 0.0 }, h: height, ..rect };
        let wipe = !samples && count == 2 && state.wipe;
        let clips = wipe_clips(area, state.split);
        let mut cells = Vec::new();
        if count > 0 { self.mark_scroll_target(node, Rect { h: area.bottom() - rect.y, ..rect }, item); }
        image_canvas::stage_background(self.scene, self.pal, area);
        self.scene.push_clip(area);
        for (i, &row) in images.iter().enumerate() {
            let hash = row["hash"].as_str().unwrap_or_default().trim();
            let mut cell = area;
            if samples {
                cell.w = ((area.w - (count - 1) as f32 * 8.0) / count as f32).max(1.0);
                cell.x += i as f32 * (cell.w + 8.0);
            } else if count > 1 && !wipe {
                cell = compare_cell(area, count, i);
            }
            let caption = if samples { 24.0_f32.min(cell.h * 0.5) } else { 0.0 };
            let geometry = ImageGeometry::fit(Rect { h: cell.h - caption, ..cell }, dimensions(row));
            let image = geometry.image(state.scale(geometry, self.scene.dpr()), state.pan);
            let clip = if wipe { clips[i] } else { cell };
            self.scene.push_clip(clip);
            self.scene.image(hash, image);
            let key = format!("{stage_id}/image/{i}");
            if samples {
                let label = Rect::new(cell.x + 8.0, cell.bottom() - caption, (cell.w - 16.0).max(0.0), caption);
                ui::row::section_header(self.scene, self.pal, label, &label_text(self.measure, label.w, row));
                if let Some(select) = on_select && self.bind(&key, select, Some(row), row["id"].clone(), None) {
                    ui::hit(self.scene, cell, "view:button", key);
                }
            } else {
                self.scene.push_hit(HitRegion { id: format!("view:stage_image:{key}"), rect: cell,
                    cursor: CursorKind::Default, action: "view:stage_image".into(), payload: key });
                if state.overlay && let Some(boxes) = overlay {
                    self.aspect_box(image, &format!("{stage_id}/image/{i}/overlay"),
                        [&boxes.width_expr, &boxes.height_expr, &boxes.boxes_expr],
                        boxes.on_select.as_ref(), Some(row), true);
                }
            }
            self.scene.pop_clip();
            cells.push(geometry);
        }
        if wipe {
            let grip = image_canvas::wipe_handle(self.scene, self.pal, area, clips[0].right());
            self.scene.push_hit(HitRegion { id: format!("view:stage_divider:{stage_id}"), rect: grip,
                cursor: CursorKind::ColResize, action: "view:stage_divider".into(), payload: stage_id.clone() });
        }
        self.scene.pop_clip();
        if toolbar {
            let mut x = rect.x;
            let zoom = if state.actual { "100%" } else if state.zoom == 1.0 { "Fit" } else { "Zoom" };
            for (show, key, label) in [
                (true, "zoom", zoom),
                (count == 2, "wipe", if wipe { "Grid" } else { "Wipe" }),
                (overlay.is_some(), "overlay", "Regions"),
            ] {
                if !show { continue; }
                let style = ui::button::ButtonStyle { selected: key == "overlay" && state.overlay, ..ButtonKind::Ghost.style() };
                let width = (ui::button::ButtonSpec::new(style, label).width(self.measure).ceil() + 1.0).max(bar);
                let face = Rect::new(x, rect.y, width.min((rect.right() - x).max(0.0)), bar);
                ui::button::page_button(self.scene, self.pal, face, style,
                    label, false, ButtonHit { target: Some(face), ..ButtonHit::new("view:stage_button", format!("{stage_id}/{key}")) });
                x += face.w + 4.0;
            }
            self.frame.stages.insert(stage_id, StageFrame { rect: area, cells, dpr: self.scene.dpr() });
        }
        area.bottom() - rect.y + 8.0
    }
}

fn label_text(measure: &dyn TextMeasurer, width: f32, row: &Value) -> String {
    crate::tokens::truncate_end(measure, row["label"].as_str().unwrap_or_default(), TypeRole::Meta.metrics().size,
        false, FontWeight::Regular, width)
}

#[test]
fn actual_size_maps_one_image_pixel_to_one_device_pixel_and_zoom_continues_from_there() {
    let cell = Rect::new(0.0, 0.0, 800.0, 600.0);
    for (natural, dpr, zoom) in [((400.0, 300.0), 2.0, 0.25), ((1600.0, 1200.0), 2.0, 1.0), ((64_000.0, 48_000.0), 1.0, 80.0)] {
        let geometry = ImageGeometry::fit(cell, natural);
        let mut state = StageState::default();
        state.toggle_zoom();
        assert_eq!(state.scale(geometry, dpr), zoom);
        assert_eq!(geometry.size(zoom).0 * dpr, natural.0);
        assert!(state.zoomed());
        state.wheel(geometry, dpr, 400.0, 300.0, -10.0);
        assert!((state.scale(geometry, dpr) / zoom - 0.02_f32.exp()).abs() < 1e-3 || zoom > 16.0);
        for _ in 0..80 { state.wheel(geometry, dpr, 400.0, 300.0, 400.0); }
        assert_eq!(state.scale(geometry, dpr), zoom.min(1.0));
        state = StageState::default();
        for _ in 0..80 { state.wheel(geometry, dpr, 400.0, 300.0, -400.0); }
        assert_eq!(state.scale(geometry, dpr), zoom.max(16.0));
    }
    for (natural, dpr) in [((800.0, 600.0), 0.0), ((800.0, 600.0), f32::NAN), ((f32::MAX, 1.0), f32::MIN_POSITIVE)] {
        assert_eq!(ImageGeometry::fit(cell, natural).actual_zoom(dpr), 1.0);
    }
}
