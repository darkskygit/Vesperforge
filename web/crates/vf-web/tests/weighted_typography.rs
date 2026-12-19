#![cfg(feature = "visual-fixture")]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use vf_gpui::layout::Rect;
use vf_gpui::scene::{DrawCommand, FontWeight, SceneBuilder, TextAlign};
use vf_gpui::text::{CachedTextMeasurer, TextMeasurer};
use vf_gpui::theme::ThemeMode;
use vf_web::app::{RenderedAppFrame, UiEvent, VfWebApp};
use vf_web::demo::{CLICK_SUBSTATES, DEMO_SCENES};
use vf_web::dialogs::QueuedSecurityDialog;
use vf_web::state::InputModality;
use vf_web::tokens::Palette2026;

const EPS: f32 = 0.5;
const COMPACT_GAP_MAX: f32 = 32.0;
const MICRO_CLIP_MAX_H: f32 = 44.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExemptionKind {
    FixedColumn,
    IntentionalEllipsis,
}

#[derive(Clone, Copy, Debug)]
struct Exemption {
    kind: ExemptionKind,
    scene: &'static str,
    viewport_w: u32,
    text: &'static str,
    reason: &'static str,
}

const EXEMPTIONS: &[Exemption] = &[
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 0,
        text: "M",
        reason: "inspector.rs:1117 STATUS_SLOT_W and rollback.rs:2823 fixed 16px status glyph column",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 0,
        text: "A",
        reason: "inspector.rs:1117 STATUS_SLOT_W and rollback.rs:2823 fixed 16px status glyph column",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "rollback-conflict-drawer",
        viewport_w: 0,
        text: "(!)",
        reason: "rollback.rs:1591 fixed check_w conflict badge column before status glyph",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "rollback-conflict-drawer",
        viewport_w: 1440,
        text: "Restore before",
        reason: "rollback.rs:2293 nw.max(112.0) fixed minimum label column width",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 390,
        text: "Adapters",
        reason: "view_renderer.rs:1138 fixed form label column width",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 390,
        text: "Sampling",
        reason: "view_renderer.rs:1138 fixed form label column width",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "global-settings-menu",
        viewport_w: 0,
        text: "Workspace devices",
        reason: "ring0.rs:875 fixed-width host menu row with right-aligned commit hash",
    },
    // ui/tabs.rs:119 MIN_PLUGIN_W = 64.0 fixed minimum tab width (centered labels keep >= 18px gap)
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 0,
        text: "Create",
        reason: "ui/tabs.rs:119 MIN_PLUGIN_W fixed minimum tab width",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 0,
        text: "Events",
        reason: "ui/tabs.rs:119 MIN_PLUGIN_W fixed minimum tab width",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 0,
        text: "Gallery",
        reason: "ui/tabs.rs:119 MIN_PLUGIN_W fixed minimum tab width",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 0,
        text: "General",
        reason: "ui/tabs.rs:119 MIN_PLUGIN_W fixed minimum tab width",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 0,
        text: "Image Studio",
        reason: "ui/tabs.rs:119 MIN_PLUGIN_W fixed minimum tab width",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 0,
        text: "Plugins",
        reason: "ui/tabs.rs:119 MIN_PLUGIN_W fixed minimum tab width",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 0,
        text: "Settings",
        reason: "ui/tabs.rs:119 MIN_PLUGIN_W fixed minimum tab width",
    },
    // ui/toggle.rs:46 pointer_size(..., touch) 44px minimum touch segment width on 390px viewport
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 390,
        text: "Active",
        reason: "ui/toggle.rs:46 pointer_size 44px touch segment cell",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 390,
        text: "All",
        reason: "ui/toggle.rs:46 pointer_size 44px touch segment cell",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 390,
        text: "Analogue",
        reason: "ui/toggle.rs:46 pointer_size 44px touch segment cell",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 390,
        text: "Cape",
        reason: "ui/toggle.rs:46 pointer_size 44px touch segment cell",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 390,
        text: "Dark",
        reason: "ui/toggle.rs:46 pointer_size 44px touch segment cell",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 390,
        text: "High",
        reason: "ui/toggle.rs:46 pointer_size 44px touch segment cell",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 390,
        text: "Kept",
        reason: "ui/toggle.rs:46 pointer_size 44px touch segment cell",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 390,
        text: "Labeled",
        reason: "ui/toggle.rs:46 pointer_size 44px touch segment cell",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 390,
        text: "Light",
        reason: "ui/toggle.rs:46 pointer_size 44px touch segment cell",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 390,
        text: "Mira",
        reason: "ui/toggle.rs:46 pointer_size 44px touch segment cell",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 390,
        text: "None",
        reason: "ui/toggle.rs:46 pointer_size 44px touch segment cell",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 390,
        text: "Pip",
        reason: "ui/toggle.rs:46 pointer_size 44px touch segment cell",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 390,
        text: "Prompts",
        reason: "ui/toggle.rs:46 pointer_size 44px touch segment cell",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 390,
        text: "Rain coat",
        reason: "ui/toggle.rs:46 pointer_size 44px touch segment cell",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 390,
        text: "Reading",
        reason: "ui/toggle.rs:46 pointer_size 44px touch segment cell",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 390,
        text: "Standard",
        reason: "ui/toggle.rs:46 pointer_size 44px touch segment cell",
    },
    Exemption {
        kind: ExemptionKind::FixedColumn,
        scene: "*",
        viewport_w: 390,
        text: "Star",
        reason: "ui/toggle.rs:46 pointer_size 44px touch segment cell",
    },
    // Intentional host ellipsis on narrow 390px titles
    Exemption {
        kind: ExemptionKind::IntentionalEllipsis,
        scene: "plugin-view-studio-issues",
        viewport_w: 390,
        text: "Generation notes",
        reason: "ui/row.rs:253 narrow 390px header title relies on host max_width ellipsis",
    },
    Exemption {
        kind: ExemptionKind::IntentionalEllipsis,
        scene: "*",
        viewport_w: 390,
        text: "Winter Portraits",
        reason: "ui/row.rs:253 narrow 390px header title relies on host max_width ellipsis",
    },
];

struct ScaledWeightMeasurer {
    base: CachedTextMeasurer,
}

impl ScaledWeightMeasurer {
    fn new() -> Self {
        Self {
            base: CachedTextMeasurer::new(),
        }
    }

    fn factor(mono: bool, weight: FontWeight) -> f32 {
        match (mono, weight) {
            (_, FontWeight::Regular) => 1.00,
            (false, FontWeight::Medium) => 1.20,
            (false, FontWeight::Semibold) => 1.30,
            (true, FontWeight::Medium) => 1.10,
            (true, FontWeight::Semibold) => 1.15,
        }
    }
}

impl TextMeasurer for ScaledWeightMeasurer {
    fn measure_width(&self, text: &str, size_px: f32, mono: bool, weight: FontWeight) -> f32 {
        self.base
            .measure_width(text, size_px, mono, FontWeight::Regular)
            * Self::factor(mono, weight)
    }
}

#[derive(Clone, Copy)]
struct LayerState {
    alpha: f32,
    scale: f32,
    tx: f32,
    ty: f32,
    fade_group: u32,
}

impl LayerState {
    fn identity() -> Self {
        Self {
            alpha: 1.0,
            scale: 1.0,
            tx: 0.0,
            ty: 0.0,
            fade_group: 0,
        }
    }

    fn map_point(&self, x: f32, y: f32) -> (f32, f32) {
        (self.tx + x * self.scale, self.ty + y * self.scale)
    }

    fn map_rect(&self, r: Rect) -> Rect {
        Rect::new(
            self.tx + r.x * self.scale,
            self.ty + r.y * self.scale,
            r.w * self.scale,
            r.h * self.scale,
        )
    }
}

type ContainerKey = (i32, i32, i32, i32, Option<usize>, u32);

#[derive(Clone, Debug)]
struct TextItem {
    text: String,
    weight: FontWeight,
    mono: bool,
    size_q: i32,
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
    cy: f32,
    lh: f32,
    raw_w: f32,
    mw_scaled: Option<f32>,
    container_key: ContainerKey,
    container_left: f32,
    container_right: f32,
}

impl TextItem {
    fn cx(&self) -> f32 {
        (self.x0 + self.x1) * 0.5
    }
}

#[derive(Clone, Copy, Debug)]
struct VerticalDivider {
    x: f32,
    y_min: f32,
    y_max: f32,
}

fn weight_from_u16(w: u16) -> FontWeight {
    match w {
        500 => FontWeight::Medium,
        600 => FontWeight::Semibold,
        _ => FontWeight::Regular,
    }
}

fn q10(v: f32) -> i32 {
    (v * 10.0).round() as i32
}

fn q100(v: f32) -> i32 {
    (v * 100.0).round() as i32
}

fn rect_intersect(a: Rect, b: Rect) -> Rect {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = (a.x + a.w).min(b.x + b.w);
    let y1 = (a.y + a.h).min(b.y + b.h);
    Rect::new(x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0))
}

fn is_opaque_css(color: &str) -> bool {
    if color.starts_with("rgba(") {
        if let Some(last) = color.trim_end_matches(')').rsplit(',').next() {
            return last.trim().parse::<f32>().is_ok_and(|a| a >= 0.95);
        }
        return false;
    }
    if color.starts_with('#') && color.len() == 9 {
        return &color[7..9] == "ff" || &color[7..9] == "FF";
    }
    true
}

fn innermost_float_plate(plates: &[Rect], cx: f32, cy: f32) -> Option<(usize, Rect)> {
    plates
        .iter()
        .enumerate()
        .filter(|(_, r)| r.contains(cx, cy))
        .min_by(|(_, a), (_, b)| {
            let area_a = a.w * a.h;
            let area_b = b.w * b.h;
            area_a.total_cmp(&area_b)
        })
        .map(|(idx, r)| (idx, *r))
}

fn extract_plane(
    cmds: &[DrawCommand],
    measurer: &dyn TextMeasurer,
    viewport: Rect,
    float_plates: Option<&[Rect]>,
) -> (Vec<TextItem>, Vec<VerticalDivider>) {
    let mut layer_stack = vec![LayerState::identity()];
    let mut next_fade_group = 1u32;
    let mut clip_stack: Vec<Rect> = Vec::new();
    let mut items: Vec<TextItem> = Vec::new();
    let mut dividers = Vec::new();
    let mut seen: HashSet<(i32, i32, String, i32, u16)> = HashSet::new();

    for cmd in cmds {
        match cmd {
            DrawCommand::PushLayer {
                alpha,
                scale,
                origin_x,
                origin_y,
                offset_x,
                offset_y,
            } => {
                let sc = *layer_stack.last().unwrap();
                let new_alpha = sc.alpha * alpha.clamp(0.0, 1.0);
                let fade_group = if *alpha < 0.99 {
                    let id = next_fade_group;
                    next_fade_group += 1;
                    id
                } else {
                    sc.fade_group
                };
                layer_stack.push(LayerState {
                    alpha: new_alpha,
                    scale: sc.scale * *scale,
                    tx: sc.tx + sc.scale * (*offset_x + *origin_x * (1.0 - *scale)),
                    ty: sc.ty + sc.scale * (*offset_y + *origin_y * (1.0 - *scale)),
                    fade_group,
                });
            }
            DrawCommand::PopLayer => {
                if layer_stack.len() > 1 {
                    layer_stack.pop();
                }
            }
            DrawCommand::PushClip { rect } => {
                let sc = *layer_stack.last().unwrap();
                clip_stack.push(sc.map_rect(*rect));
            }
            DrawCommand::PopClip => {
                clip_stack.pop();
            }
            DrawCommand::FillRect { rect, color, .. } => {
                let sc = *layer_stack.last().unwrap();
                if sc.alpha >= 0.99 && is_opaque_css(color) {
                    let sr = sc.map_rect(*rect);
                    if sr.h >= 24.0 && sr.w >= 48.0 && !items.is_empty() {
                        items.retain(|it| !sr.contains(it.cx(), it.cy));
                    }
                }
            }
            DrawCommand::Line { x1, y1, x2, y2, .. } => {
                let sc = *layer_stack.last().unwrap();
                if sc.alpha <= 0.0 {
                    continue;
                }
                let (sx1, sy1) = sc.map_point(*x1, *y1);
                let (sx2, sy2) = sc.map_point(*x2, *y2);
                if (sx1 - sx2).abs() <= 0.5 && (sy2 - sy1).abs() >= 24.0 {
                    dividers.push(VerticalDivider {
                        x: (sx1 + sx2) * 0.5,
                        y_min: sy1.min(sy2),
                        y_max: sy1.max(sy2),
                    });
                }
            }
            DrawCommand::Text {
                x,
                y,
                text,
                size,
                line_height,
                mono,
                weight,
                max_width,
                align,
                ..
            } => {
                if text.is_empty() {
                    continue;
                }
                let sc = *layer_stack.last().unwrap();
                if sc.alpha <= 0.0 {
                    continue;
                }
                let (sx, sy) = sc.map_point(*x, *y);
                let dedup_key = (q100(sx), q100(sy), text.clone(), q100(*size), *weight);
                if !seen.insert(dedup_key) {
                    continue;
                }
                let fw = weight_from_u16(*weight);
                let raw_w = measurer.measure_width(text, *size, *mono, fw) * sc.scale;
                let mw_scaled = max_width.map(|mw| mw * sc.scale);
                let drawn_w = mw_scaled.map_or(raw_w, |mw| raw_w.min(mw));
                let (x0, x1) = match align {
                    TextAlign::Left => (sx, sx + drawn_w),
                    TextAlign::Center => (sx - drawn_w * 0.5, sx + drawn_w * 0.5),
                    TextAlign::Right => (sx - drawn_w, sx),
                };
                let lh = (if *line_height > 0.0 { *line_height } else { *size }) * sc.scale;
                let y0 = sy;
                let y1 = sy + lh;
                let cy = sy + lh * 0.5;

                let mut container_clip = viewport;
                for clip in &clip_stack {
                    if clip.h > MICRO_CLIP_MAX_H {
                        container_clip = rect_intersect(container_clip, *clip);
                    }
                }
                if container_clip.w <= 0.0
                    || container_clip.h <= 0.0
                    || y1 <= container_clip.y
                    || y0 >= container_clip.y + container_clip.h
                {
                    continue;
                }

                let cx = (x0 + x1) * 0.5;
                let plate = float_plates.and_then(|plates| innermost_float_plate(plates, cx, cy));
                let (plate_idx, bounds) = match plate {
                    Some((idx, prect)) => (Some(idx), rect_intersect(container_clip, prect)),
                    None => (None, container_clip),
                };
                let container_key = (
                    q10(container_clip.x),
                    q10(container_clip.y),
                    q10(container_clip.w),
                    q10(container_clip.h),
                    plate_idx,
                    sc.fade_group,
                );
                items.push(TextItem {
                    text: text.clone(),
                    weight: fw,
                    mono: *mono,
                    size_q: q100(*size),
                    x0,
                    x1,
                    y0,
                    y1,
                    cy,
                    lh,
                    raw_w,
                    mw_scaled,
                    container_key,
                    container_left: bounds.x,
                    container_right: bounds.x + bounds.w,
                });
            }
            _ => {}
        }
    }

    (items, dividers)
}

fn same_row(a: &TextItem, b: &TextItem) -> bool {
    if (a.cy - b.cy).abs() > 5.0 {
        return false;
    }
    let overlap = (a.y1.min(b.y1) - a.y0.max(b.y0)).max(0.0);
    overlap >= 0.5 * a.lh.min(b.lh)
}

fn separated_by_divider(left: &TextItem, right: &TextItem, dividers: &[VerticalDivider]) -> bool {
    let y_lo = left.cy.min(right.cy);
    let y_hi = left.cy.max(right.cy);
    dividers
        .iter()
        .any(|d| d.x > left.cx() && d.x < right.cx() && d.y_min <= y_hi && d.y_max >= y_lo)
}

fn find_neighbors_in_bucket(
    items: &[TextItem],
    bucket: &[usize],
    dividers: &[VerticalDivider],
    idx: usize,
) -> (Option<usize>, Option<usize>) {
    let cur = &items[idx];
    let mut best_left: Option<(usize, f32)> = None;
    let mut best_right: Option<(usize, f32)> = None;

    for &j in bucket {
        if j == idx {
            continue;
        }
        let other = &items[j];
        if !same_row(cur, other) {
            continue;
        }
        if other.cx() < cur.cx() {
            if separated_by_divider(other, cur, dividers) {
                continue;
            }
            let gap = cur.x0 - other.x1;
            if best_left.is_none_or(|(_, best_gap)| gap < best_gap) {
                best_left = Some((j, gap));
            }
        } else if other.cx() > cur.cx() {
            if separated_by_divider(cur, other, dividers) {
                continue;
            }
            let gap = other.x0 - cur.x1;
            if best_right.is_none_or(|(_, best_gap)| gap < best_gap) {
                best_right = Some((j, gap));
            }
        }
    }

    (best_left.map(|(j, _)| j), best_right.map(|(j, _)| j))
}

fn match_exemption(
    kind: ExemptionKind,
    scene: &str,
    viewport_w: u32,
    text: &str,
    hit_exemptions: &[AtomicBool],
) -> bool {
    for (idx, ex) in EXEMPTIONS.iter().enumerate() {
        if ex.kind == kind
            && (ex.scene == "*" || ex.scene == scene)
            && (ex.viewport_w == 0 || ex.viewport_w == viewport_w)
            && text == ex.text
        {
            hit_exemptions[idx].store(true, Ordering::Relaxed);
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn check_plane(
    scene_label: &str,
    plane_name: &str,
    viewport_w: u32,
    viewport: Rect,
    cmds_a: &[DrawCommand],
    cmds_b: &[DrawCommand],
    plates_a: Option<&[Rect]>,
    plates_b: Option<&[Rect]>,
    meas_a: &dyn TextMeasurer,
    meas_b: &dyn TextMeasurer,
    hit_exemptions: &[AtomicBool],
    failures: &mut Vec<String>,
) {
    let (items_a, divs_a) = extract_plane(cmds_a, meas_a, viewport, plates_a);
    let (items_b, divs_b) = extract_plane(cmds_b, meas_b, viewport, plates_b);

    let mut b_by_sig: HashMap<(&str, u16, bool, i32), Vec<usize>> = HashMap::new();
    for (j, b) in items_b.iter().enumerate() {
        b_by_sig
            .entry((b.text.as_str(), b.weight as u16, b.mono, b.size_q))
            .or_default()
            .push(j);
    }

    let mut used_b = vec![false; items_b.len()];
    let mut map_a_to_b = vec![None; items_a.len()];
    for (i, a) in items_a.iter().enumerate() {
        if let Some(cands) = b_by_sig.get(&(a.text.as_str(), a.weight as u16, a.mono, a.size_q)) {
            let mut best: Option<(usize, f32)> = None;
            for &j in cands {
                if used_b[j] {
                    continue;
                }
                let b = &items_b[j];
                let dist = (b.cy - a.cy).abs() * 2.0 + (b.x0 - a.x0).abs();
                if best.is_none_or(|(_, best_d)| dist < best_d) {
                    best = Some((j, dist));
                }
            }
            if let Some((j, _)) = best {
                used_b[j] = true;
                map_a_to_b[i] = Some(j);
            }
        }
    }

    let mut buckets_a: HashMap<ContainerKey, Vec<usize>> = HashMap::new();
    for (i, it) in items_a.iter().enumerate() {
        buckets_a.entry(it.container_key).or_default().push(i);
    }
    let mut buckets_b: HashMap<ContainerKey, Vec<usize>> = HashMap::new();
    for (i, it) in items_b.iter().enumerate() {
        buckets_b.entry(it.container_key).or_default().push(i);
    }

    for (i, ta) in items_a.iter().enumerate() {
        if ta.weight == FontWeight::Regular {
            continue;
        }
        let Some(bi) = map_a_to_b[i] else {
            continue;
        };
        let tb = &items_b[bi];

        // 1. max_width overflow check
        if let Some(mw_b) = tb.mw_scaled
            && tb.raw_w > mw_b + EPS
        {
            let exempt = match_exemption(
                ExemptionKind::IntentionalEllipsis,
                scene_label,
                viewport_w,
                &tb.text,
                hit_exemptions,
            );
            if !exempt {
                failures.push(format!(
                    "[{scene_label}@{viewport_w} {plane_name}] max_width overflow text={:?} weight={:?} raw_w_B={:.2} mw={:.2}",
                    tb.text, tb.weight, tb.raw_w, mw_b
                ));
            }
        }

        // 2. Left/right same-row neighbor checks
        let bucket_a = &buckets_a[&ta.container_key];
        let bucket_b = &buckets_b[&tb.container_key];
        let (left_a, right_a) = find_neighbors_in_bucket(&items_a, bucket_a, &divs_a, i);
        let (left_b, right_b) = find_neighbors_in_bucket(&items_b, bucket_b, &divs_b, bi);

        if let Some(la_idx) = left_a {
            let la = &items_a[la_idx];
            let gap_a = ta.x0 - la.x1;
            if let Some(lb_idx) = left_b {
                let lb = &items_b[lb_idx];
                let gap_b = tb.x0 - lb.x1;
                if gap_b < -0.25 {
                    failures.push(format!(
                        "[{scene_label}@{viewport_w} {plane_name}] left overlap text={:?} left={:?} gap_A={:.2} gap_B={:.2}",
                        tb.text, lb.text, gap_a, gap_b
                    ));
                } else if gap_a <= COMPACT_GAP_MAX {
                    if gap_b + EPS < gap_a {
                        let exempt = match_exemption(
                            ExemptionKind::FixedColumn,
                            scene_label,
                            viewport_w,
                            &tb.text,
                            hit_exemptions,
                        );
                        if !exempt || gap_b < 0.0 {
                            failures.push(format!(
                                "[{scene_label}@{viewport_w} {plane_name}] left gap shrank text={:?} left={:?} gap_A={:.2} gap_B={:.2}",
                                tb.text, lb.text, gap_a, gap_b
                            ));
                        }
                    }
                } else if gap_a >= 8.0 && gap_b < 4.0 {
                    failures.push(format!(
                        "[{scene_label}@{viewport_w} {plane_name}] left elastic gap collapsed text={:?} left={:?} gap_A={:.2} gap_B={:.2}",
                        tb.text, lb.text, gap_a, gap_b
                    ));
                }
            }
        }

        if let Some(ra_idx) = right_a {
            let ra = &items_a[ra_idx];
            let gap_a = ra.x0 - ta.x1;
            if let Some(rb_idx) = right_b {
                let rb = &items_b[rb_idx];
                let gap_b = rb.x0 - tb.x1;
                if gap_b < -0.25 {
                    failures.push(format!(
                        "[{scene_label}@{viewport_w} {plane_name}] right overlap text={:?} right={:?} gap_A={:.2} gap_B={:.2}",
                        tb.text, rb.text, gap_a, gap_b
                    ));
                } else if gap_a <= COMPACT_GAP_MAX {
                    if gap_b + EPS < gap_a {
                        let exempt = match_exemption(
                            ExemptionKind::FixedColumn,
                            scene_label,
                            viewport_w,
                            &tb.text,
                            hit_exemptions,
                        );
                        if !exempt || gap_b < 0.0 {
                            failures.push(format!(
                                "[{scene_label}@{viewport_w} {plane_name}] right gap shrank text={:?} right={:?} gap_A={:.2} gap_B={:.2}",
                                tb.text, rb.text, gap_a, gap_b
                            ));
                        }
                    }
                } else if gap_a >= 8.0 && gap_b < 4.0 {
                    failures.push(format!(
                        "[{scene_label}@{viewport_w} {plane_name}] right elastic gap collapsed text={:?} right={:?} gap_A={:.2} gap_B={:.2}",
                        tb.text, rb.text, gap_a, gap_b
                    ));
                }
            }
        }

        // Right-edge check for right-anchored text
        let margin_r_a = ta.container_right - ta.x1;
        let left_dist_a = left_a
            .map(|li| ta.x0 - items_a[li].x1)
            .unwrap_or(ta.x0 - ta.container_left);
        if (0.0..=COMPACT_GAP_MAX).contains(&margin_r_a) && left_dist_a > COMPACT_GAP_MAX {
            let margin_r_b = tb.container_right - tb.x1;
            if margin_r_b + EPS < margin_r_a {
                let exempt = match_exemption(
                    ExemptionKind::FixedColumn,
                    scene_label,
                    viewport_w,
                    &tb.text,
                    hit_exemptions,
                );
                if !exempt || margin_r_b < 0.0 {
                    failures.push(format!(
                        "[{scene_label}@{viewport_w} {plane_name}] right-edge margin shrank text={:?} margin_r_A={:.2} margin_r_B={:.2}",
                        tb.text, margin_r_a, margin_r_b
                    ));
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn check_ab_frames(
    scene_label: &str,
    w: f32,
    h: f32,
    frame_a: &RenderedAppFrame,
    frame_b: &RenderedAppFrame,
    meas_a: &dyn TextMeasurer,
    meas_b: &dyn TextMeasurer,
    hit_exemptions: &[AtomicBool],
    failures: &mut Vec<String>,
) {
    let viewport = Rect::new(0.0, 0.0, w, h);
    let vw = w as u32;
    check_plane(
        scene_label,
        "content",
        vw,
        viewport,
        &frame_a.scene.commands,
        &frame_b.scene.commands,
        None,
        None,
        meas_a,
        meas_b,
        hit_exemptions,
        failures,
    );
    let plates_a: Vec<Rect> = frame_a
        .float_plates
        .iter()
        .filter(|p| p.opacity > 0.0)
        .map(|p| p.rect)
        .collect();
    let plates_b: Vec<Rect> = frame_b
        .float_plates
        .iter()
        .filter(|p| p.opacity > 0.0)
        .map(|p| p.rect)
        .collect();
    check_plane(
        scene_label,
        "overlay",
        vw,
        viewport,
        &frame_a.scene.overlay,
        &frame_b.scene.overlay,
        Some(&plates_a),
        Some(&plates_b),
        meas_a,
        meas_b,
        hit_exemptions,
        failures,
    );
}

fn make_app(scene: &str, coarse: bool, weighted_backend: Option<&Rc<dyn TextMeasurer>>) -> VfWebApp {
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    if let Some(backend) = weighted_backend {
        app.measurer.set_backend(Rc::clone(backend));
    }
    app.set_reduced_motion(true);
    app.set_input_modality(InputModality {
        coarse_pointer: coarse,
        can_hover: !coarse,
    });
    app.set_now_ms(4_000);
    app.set_native_text_input(false);
    app.load_demo_state(scene);
    app
}

fn apply_click_substate(
    app: &mut VfWebApp,
    frame: &RenderedAppFrame,
    action: &str,
    payload: &str,
    w: f32,
    h: f32,
    coarse: bool,
) -> Option<RenderedAppFrame> {
    let hit = frame
        .scene
        .hit_regions
        .iter()
        .find(|r| r.action == action && r.payload == payload)?;
    let (cx, cy) = (hit.rect.x + hit.rect.w * 0.5, hit.rect.y + hit.rect.h * 0.5);
    let _ = app.dispatch_ui_event(UiEvent::PointerDown {
        x: cx,
        y: cy,
        clicks: 1,
        shift: false,
        button: 0,
        touch: coarse,
    });
    let _ = app.dispatch_ui_event(UiEvent::PointerUp { x: cx, y: cy });
    Some(app.render_frame(w, h, 2.0))
}

#[test]
fn weighted_typography_all_305_scenes_ab_invariants() {
    let start = Instant::now();
    let viewports = [
        (1440.0_f32, 900.0_f32, false),
        (800.0_f32, 900.0_f32, false),
        (390.0_f32, 844.0_f32, true),
    ];
    let hit_exemptions: Vec<AtomicBool> = (0..EXEMPTIONS.len())
        .map(|_| AtomicBool::new(false))
        .collect();
    let workers = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(4);
    let next_idx = std::sync::atomic::AtomicUsize::new(0);

    let failures: Vec<String> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            let hit_ref = &hit_exemptions;
            let idx_ref = &next_idx;
            handles.push(s.spawn(move || {
                let meas_a = CachedTextMeasurer::new();
                let meas_b_rc: Rc<dyn TextMeasurer> = Rc::new(ScaledWeightMeasurer::new());
                let mut local_failures = Vec::new();
                loop {
                    let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                    let Some(&scene) = DEMO_SCENES.get(i) else {
                        break;
                    };
                    let mut app_a = make_app(scene, false, None);
                    let mut app_b = make_app(scene, false, Some(&meas_b_rc));
                    let has_subs = CLICK_SUBSTATES.iter().any(|sub| sub.scene == scene);
                    for &(w, h, coarse) in &viewports {
                        let modality = InputModality {
                            coarse_pointer: coarse,
                            can_hover: !coarse,
                        };
                        app_a.set_input_modality(modality);
                        app_b.set_input_modality(modality);
                        let frame_a = app_a.render_frame(w, h, 2.0);
                        let frame_b = app_b.render_frame(w, h, 2.0);
                        check_ab_frames(
                            scene,
                            w,
                            h,
                            &frame_a,
                            &frame_b,
                            &meas_a,
                            meas_b_rc.as_ref(),
                            hit_ref,
                            &mut local_failures,
                        );
                        if has_subs {
                            for sub in CLICK_SUBSTATES.iter().filter(|sub| sub.scene == scene) {
                                let mut sub_app_a = make_app(scene, coarse, None);
                                let mut sub_app_b = make_app(scene, coarse, Some(&meas_b_rc));
                                let base_a = sub_app_a.render_frame(w, h, 2.0);
                                let base_b = sub_app_b.render_frame(w, h, 2.0);
                                if let (Some(sub_a), Some(sub_b)) = (
                                    apply_click_substate(
                                        &mut sub_app_a,
                                        &base_a,
                                        sub.action,
                                        sub.payload,
                                        w,
                                        h,
                                        coarse,
                                    ),
                                    apply_click_substate(
                                        &mut sub_app_b,
                                        &base_b,
                                        sub.action,
                                        sub.payload,
                                        w,
                                        h,
                                        coarse,
                                    ),
                                ) {
                                    let sub_label = format!("{scene}.{}", sub.suffix);
                                    check_ab_frames(
                                        &sub_label,
                                        w,
                                        h,
                                        &sub_a,
                                        &sub_b,
                                        &meas_a,
                                        meas_b_rc.as_ref(),
                                        hit_ref,
                                        &mut local_failures,
                                    );
                                }
                            }
                        }
                    }
                }
                local_failures
            }));
        }
        let mut all = Vec::new();
        for h in handles {
            all.extend(h.join().unwrap());
        }
        all
    });

    assert_eq!(DEMO_SCENES.len() + CLICK_SUBSTATES.len(), 305);
    let elapsed = start.elapsed();
    eprintln!(
        "weighted_typography: 305 scenes x 3 viewports x 2 measurers = 1830 frames in {:.3}s",
        elapsed.as_secs_f64()
    );

    if !failures.is_empty() {
        let mut unique = BTreeMap::<String, (usize, String)>::new();
        for f in &failures {
            let key = f
                .split_once("] ")
                .map_or(f.as_str(), |(_, rest)| rest)
                .to_owned();
            unique
                .entry(key)
                .and_modify(|(c, _)| *c += 1)
                .or_insert_with(|| (1, f.clone()));
        }
        let preview: String = unique
            .values()
            .take(120)
            .map(|(c, ex)| format!("({c}x) {ex}"))
            .collect::<Vec<_>>()
            .join("\n");
        panic!(
            "weighted typography A/B gate found {} failure(s) ({} unique patterns):\n{}",
            failures.len(),
            unique.len(),
            preview
        );
    }

    for (idx, hit) in hit_exemptions.iter().enumerate() {
        assert!(
            hit.load(Ordering::Relaxed),
            "dead exemption #{idx}: {:?} ({})",
            EXEMPTIONS[idx],
            EXEMPTIONS[idx].reason
        );
    }
}

#[test]
fn multi_queue_and_long_workspace_weighted_invariants() {
    let meas_a = CachedTextMeasurer::new();
    let meas_b_rc: Rc<dyn TextMeasurer> = Rc::new(ScaledWeightMeasurer::new());
    let hit_exemptions: Vec<AtomicBool> = (0..EXEMPTIONS.len())
        .map(|_| AtomicBool::new(false))
        .collect();
    let mut failures = Vec::new();

    // 1. Dialogs queue total_count = 3 ("1 of 3" right-aligned header label)
    let mut dlg_a = make_app("dialog-trust-error-long", false, None);
    let mut dlg_b = make_app("dialog-trust-error-long", false, Some(&meas_b_rc));
    let base_req = match dlg_a.dialogs.active.as_ref().map(|a| &a.payload) {
        Some(QueuedSecurityDialog::Trust(t)) => t.req.clone(),
        other => panic!("expected active trust dialog, got {other:?}"),
    };
    for id in ["extra-2", "extra-3"] {
        let mut req = base_req.clone();
        req.plugin_id = format!("org.example.{id}");
        dlg_a.dialogs.enqueue_trust(req.clone(), 4_000, None);
        dlg_b.dialogs.enqueue_trust(req, 4_000, None);
    }
    assert_eq!(dlg_a.dialogs.total_count(), 3);
    let fa = dlg_a.render_frame(1440.0, 900.0, 2.0);
    let fb = dlg_b.render_frame(1440.0, 900.0, 2.0);
    check_ab_frames(
        "dialogs-queue-3",
        1440.0,
        900.0,
        &fa,
        &fb,
        &meas_a,
        meas_b_rc.as_ref(),
        &hit_exemptions,
        &mut failures,
    );

    // 2. Rollback queue_total = 3 ("1 of 3" right-aligned header label)
    let mut rb_a = make_app("rollback-conflict-drawer", false, None);
    let mut rb_b = make_app("rollback-conflict-drawer", false, Some(&meas_b_rc));
    let mut scene_a = SceneBuilder::new(1440.0, 900.0, 2.0);
    let mut scene_b = SceneBuilder::new(1440.0, 900.0, 2.0);
    if let (Some(da), Some(db)) = (rb_a.rollback.as_mut(), rb_b.rollback.as_mut()) {
        vf_web::rollback::render_rollback_with_queue(
            da,
            3,
            1440.0,
            900.0,
            4_000,
            true,
            &rb_a.theme,
            ThemeMode::Light,
            &meas_a,
            &mut scene_a,
        );
        vf_web::rollback::render_rollback_with_queue(
            db,
            3,
            1440.0,
            900.0,
            4_000,
            true,
            &rb_b.theme,
            ThemeMode::Light,
            meas_b_rc.as_ref(),
            &mut scene_b,
        );
    } else {
        panic!("rollback-conflict-drawer did not open a rollback dialog");
    }
    let finished_a = scene_a.finish();
    let finished_b = scene_b.finish();
    check_plane(
        "rollback-conflict-drawer",
        "overlay",
        1440,
        Rect::new(0.0, 0.0, 1440.0, 900.0),
        &finished_a.overlay,
        &finished_b.overlay,
        None,
        None,
        &meas_a,
        meas_b_rc.as_ref(),
        &hit_exemptions,
        &mut failures,
    );

    // 3. Launchpad with an extra-long workspace_name (tests title_weight truncation)
    let long_name =
        "extraordinarily-long-workspace-repository-name-for-weighted-typography-truncation-gate";
    let long_path = "~/Source/extraordinarily-long-workspace-repository-name-for-weighted-typography";
    let pal = Palette2026::for_mode(ThemeMode::Light);
    for &(w, h, narrow, coarse) in &[
        (1440.0_f32, 900.0_f32, false, false),
        (390.0_f32, 844.0_f32, true, true),
    ] {
        let stage = Rect::new(0.0, 56.0, w, h - 56.0);
        let mut sa = SceneBuilder::new(w, h, 2.0);
        let mut sb = SceneBuilder::new(w, h, 2.0);
        let _ = vf_web::launchpad::render_launchpad(
            &mut sa,
            &pal,
            &meas_a,
            stage,
            long_name,
            long_path,
            None,
            &[],
            false,
            &[],
            None,
            0.0,
            4_000,
            narrow,
            coarse,
        );
        let _ = vf_web::launchpad::render_launchpad(
            &mut sb,
            &pal,
            meas_b_rc.as_ref(),
            stage,
            long_name,
            long_path,
            None,
            &[],
            false,
            &[],
            None,
            0.0,
            4_000,
            narrow,
            coarse,
        );
        let fa = sa.finish();
        let fb = sb.finish();
        check_plane(
            "launchpad-long-workspace",
            "content",
            w as u32,
            Rect::new(0.0, 0.0, w, h),
            &fa.commands,
            &fb.commands,
            None,
            None,
            &meas_a,
            meas_b_rc.as_ref(),
            &hit_exemptions,
            &mut failures,
        );
    }

    // 4. Super-long team member names (covers team_tab, team_strip, and team_feed reply pills)
    let long_member_name =
        "Alexander-Maximilian-Bartholomew-Fitzgerald-Lead-Architect-Engineering";
    for &(scene, w, h) in &[
        ("team-reply", 1440.0_f32, 900.0_f32),
        ("team-reply", 800.0_f32, 720.0_f32),
        ("peek-running", 1440.0_f32, 900.0_f32),
    ] {
        let mut ta = make_app(scene, false, None);
        let mut tb = make_app(scene, false, Some(&meas_b_rc));
        for app in [&mut ta, &mut tb] {
            if let Some(team) = app.team.as_mut() {
                team.activity_open = true;
                for m in &mut team.snapshot.members {
                    m.name = long_member_name.to_owned();
                }
            }
        }
        let fa = ta.render_frame(w, h, 2.0);
        let fb = tb.render_frame(w, h, 2.0);
        check_ab_frames(
            &format!("{scene}-long-member"),
            w,
            h,
            &fa,
            &fb,
            &meas_a,
            meas_b_rc.as_ref(),
            &hit_exemptions,
            &mut failures,
        );
    }

    // 5. Super-long InProgress plan step title (covers plan_row.rs Medium truncation)
    let long_plan_step = "Verify every weighted typography call site across team tabs strips feeds and truncate long in-progress plan step titles without clipping";
    let plan_data = vf_web::plan_row::PlanRowData {
        node_id: 25,
        title: Some("Weighted typography plan".to_owned()),
        summary: Some("Verify every Medium truncation call site.".to_owned()),
        items: vec![
            vf_harness_proto::plan::PlanItem {
                id: "s1".to_owned(),
                title: "Completed baseline step".to_owned(),
                status: vf_harness_proto::plan::PlanStatus::Completed,
            },
            vf_harness_proto::plan::PlanItem {
                id: "s2".to_owned(),
                title: long_plan_step.to_owned(),
                status: vf_harness_proto::plan::PlanStatus::InProgress,
            },
        ],
        dimmed: false,
        is_live: true,
        proxy_turn_node: None,
    };
    for &(w, h, axis_w) in &[(1440.0_f32, 900.0_f32, 680.0_f32), (390.0_f32, 844.0_f32, 340.0_f32)] {
        let mut sa = SceneBuilder::new(w, h, 2.0);
        let mut sb = SceneBuilder::new(w, h, 2.0);
        vf_web::plan_row::render_plan_row(
            &mut sa,
            &pal,
            &meas_a,
            &plan_data,
            24.0,
            64.0,
            axis_w,
            true,
            false,
            1.0,
            None,
            None,
            None,
            false,
            4_000,
            false,
        );
        vf_web::plan_row::render_plan_row(
            &mut sb,
            &pal,
            meas_b_rc.as_ref(),
            &plan_data,
            24.0,
            64.0,
            axis_w,
            true,
            false,
            1.0,
            None,
            None,
            None,
            false,
            4_000,
            false,
        );
        let fa = sa.finish();
        let fb = sb.finish();
        check_plane(
            "plan-row-long-in-progress",
            "content",
            w as u32,
            Rect::new(0.0, 0.0, w, h),
            &fa.commands,
            &fb.commands,
            None,
            None,
            &meas_a,
            meas_b_rc.as_ref(),
            &hit_exemptions,
            &mut failures,
        );
    }

    assert!(
        failures.is_empty(),
        "non-fixture weighted invariants failed:\n{}",
        failures.join("\n")
    );
}
