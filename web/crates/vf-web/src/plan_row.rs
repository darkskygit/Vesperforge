use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, HitHoverStyle, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;
use vf_harness_proto::plan::{PlanItem, PlanStatus};

use crate::prose;
use crate::tokens::{TREE_GUIDE_STROKE, Palette2026, R_CHIP, RectExt, TypeRole, truncate_end};
use crate::ui::{hit, hit_styled, hit_with_tooltip};

/// Data needed to render a collapsed or expanded Plan row in the work stream.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanRowData {
    pub node_id: i64,
    pub title: Option<String>,
    pub summary: Option<String>,
    pub items: Vec<PlanItem>,
    /// Superseded or stopped plans dim to `fg3`.
    pub dimmed: bool,
    /// When the owning turn is live and a step is `InProgress`, the row names that step.
    pub is_live: bool,
    /// When this row stands in for the hidden `Implement` user prompt, holds that turn's user
    /// node id so hover exposes copy, rewind and fork actions (never edit).
    pub proxy_turn_node: Option<i64>,
}

/// Counts `(done_or_skipped, total)` steps for `n/m` display.
pub fn plan_progress_counts(items: &[PlanItem]) -> (usize, usize) {
    let done = items
        .iter()
        .filter(|it| matches!(it.status, PlanStatus::Completed | PlanStatus::Skipped))
        .count();
    (done, items.len())
}

/// Display title of a plan, falling back to `"Plan"` when the model gave none.
pub fn plan_display_title(title: Option<&str>) -> &str {
    title
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Plan")
}

/// Renders the 28 px Plan row and its optional expanded step list and plan body.
#[allow(clippy::too_many_arguments)]
pub fn render_plan_row(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    data: &PlanRowData,
    axis_x: f32,
    y: f32,
    axis_w: f32,
    opened: bool,
    body_open: bool,
    reveal: f32,
    hovered_turn: Option<i64>,
    turn_menu: Option<crate::stream::TurnMenuMotion>,
    copied_turn: Option<i64>,
    read_only: bool,
    now_ms: u64,
    prompt_menu: bool,
) -> f32 {
    let row = Rect::new(axis_x - 8.0, y, axis_w + 16.0, 28.0);
    let payload = data.node_id.to_string();
    let hit_id = format!("plan:toggle:{payload}");
    let motion = scene.motion(&hit_id);
    scene.mark_hit_styled(&hit_id);
    if motion.hover > 0.0 {
        scene.fill_rect(row, pal.hover.faded(motion.hover), R_CHIP);
    }

    let ui_tm = TypeRole::Ui.metrics();
    let mono_tm = TypeRole::Mono.metrics();
    let meta_tm = TypeRole::Meta.metrics();
    let cy = row.y + 14.0;
    let has_body = data
        .summary
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());
    let expandable = !data.items.is_empty() || has_body;

    if expandable {
        scene.icon(
            if opened {
                IconId::ChevDown
            } else {
                IconId::ChevRight
            },
            Rect::new(axis_x, cy - 6.5, 11.0, 11.0),
            pal.fg3,
            ICON_STROKE,
        );
    }
    let icon_col = if data.dimmed { pal.fg3 } else { pal.fg2 };
    scene.icon(
        IconId::Checklist,
        Rect::new(axis_x + 18.0, cy - 8.0, 16.0, 16.0),
        icon_col,
        ICON_STROKE,
    );

    let mut lx = axis_x + 40.0;
    let mut rx = axis_x + axis_w;

    // Reserve right action slot when this row acts as the hidden `Implement` turn prompt proxy.
    let has_proxy = data.proxy_turn_node.is_some() && !read_only;
    let proxy_menu = turn_menu.filter(|menu| prompt_menu && !read_only && data.proxy_turn_node == Some(menu.turn));
    let show_proxy_actions = data.proxy_turn_node.is_some_and(|turn_id| {
        !read_only
            && if prompt_menu {
                proxy_menu.is_some_and(|menu| menu.surface.open)
            } else {
                hovered_turn == Some(turn_id) || motion.hover > 0.01
            }
    });
    if show_proxy_actions {
        rx -= if prompt_menu { 98.0 } else { 76.0 };
    } else if has_proxy && prompt_menu {
        rx -= 26.0;
    }

    if !data.items.is_empty() {
        let (done, total) = plan_progress_counts(&data.items);
        let ratio = format!("{done}/{total}");
        let ratio_col = if data.dimmed { pal.fg3 } else { pal.fg2 };
        scene.text(
            lx,
            cy - mono_tm.line_height * 0.5,
            &ratio,
            ratio_col,
            mono_tm.size,
            mono_tm.line_height,
            true,
            FontWeight::Regular,
            false,
            None,
        );
        lx += measurer.measure_width(&ratio, mono_tm.size, true, FontWeight::Regular) + 8.0;
    }

    let in_progress_title = data.is_live.then(|| {
        data.items
            .iter()
            .find(|it| it.status == PlanStatus::InProgress)
            .map(|it| it.title.as_str())
    });
    let (label_text, label_col) = match in_progress_title.flatten() {
        Some(step_title) => (step_title, pal.fg3),
        None => (
            plan_display_title(data.title.as_deref()),
            if data.dimmed { pal.fg3 } else { pal.fg2 },
        ),
    };
    let avail = (rx - lx).max(24.0);
    let shown = truncate_end(measurer, label_text, ui_tm.size, false, FontWeight::Regular, avail);
    scene.text(
        lx,
        cy - ui_tm.line_height * 0.5,
        shown,
        label_col,
        ui_tm.size,
        ui_tm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some(avail),
    );

    if expandable {
        hit(scene, row, "plan:toggle", payload);
    }

    if let Some(turn_id) = data.proxy_turn_node
        && !read_only
    {
        let tid = turn_id.to_string();
        let mut ax = axis_x + axis_w - 22.0;
        let ay = cy - 11.0;

        if prompt_menu {
            let more_r = Rect::new(ax, ay, 22.0, 22.0);
            scene.icon(
                IconId::More,
                Rect::new(more_r.x + 4.0, more_r.y + 4.0, 14.0, 14.0),
                pal.fg3,
                ICON_STROKE,
            );
            hit_styled(
                scene,
                more_r,
                "turn:more_menu",
                tid.clone(),
                HitHoverStyle::Neutral { radius: R_CHIP },
            );
            ax -= 24.0;
        }

        let paint_actions = |scene: &mut SceneBuilder| {
            let tree_r = Rect::new(ax, ay, 22.0, 22.0);
            scene.icon(
                IconId::Branch,
                Rect::new(tree_r.x + 4.0, tree_r.y + 4.0, 14.0, 14.0),
                pal.fg2,
                ICON_STROKE,
            );
            scene.set_hit_hover(&format!("nav:show:{tid}"), HitHoverStyle::Neutral { radius: R_CHIP });
            hit_with_tooltip(scene, tree_r, "nav:show", tid.clone(), "Show in tree", None);
            ax -= 24.0;

            let rewind_r = Rect::new(ax, ay, 22.0, 22.0);
            scene.icon(
                IconId::Undo,
                Rect::new(rewind_r.x + 4.0, rewind_r.y + 4.0, 14.0, 14.0),
                pal.fg2,
                ICON_STROKE,
            );
            scene.set_hit_hover(
                &format!("turn:rewind:{tid}"),
                HitHoverStyle::Neutral { radius: R_CHIP },
            );
            hit_with_tooltip(scene, rewind_r, "turn:rewind", tid.clone(), "Rewind", Some("z"));
            ax -= 24.0;

            let copy_r = Rect::new(ax, ay, 22.0, 22.0);
            let is_copied = copied_turn == Some(turn_id);
            scene.icon(
                if is_copied { IconId::Check } else { IconId::Copy },
                Rect::new(copy_r.x + 4.0, copy_r.y + 4.0, 14.0, 14.0),
                if is_copied { pal.green } else { pal.fg2 },
                ICON_STROKE,
            );
            scene.set_hit_hover(&format!("turn:copy:{tid}"), HitHoverStyle::Neutral { radius: R_CHIP });
            hit_with_tooltip(scene, copy_r, "turn:copy", tid, "Copy", None);
        };
        if let Some(menu) = proxy_menu {
            menu.surface.paint(scene, paint_actions);
        } else if show_proxy_actions {
            paint_actions(scene);
        }
    }

    let mut cur_y = row.bottom();
    if expandable && reveal > 0.001 {
        let body_top = cur_y + 2.0;
        let rail_x = axis_x + 5.0;
        let content_x = axis_x + 18.0;
        let content_w = (axis_w - 18.0).max(120.0);
        let full_h = measure_plan_expanded_height(measurer, data, body_open, content_w);
        let shown_h = if reveal >= 0.999 {
            full_h
        } else {
            (full_h * reveal).max(0.0)
        };
        let clip = Rect::new(axis_x - 8.0, body_top, axis_w + 16.0, shown_h);
        scene.push_clip(clip);
        let paint_body = |scene: &mut SceneBuilder| {
            let mut iy = body_top;
            for item in &data.items {
                let row_cy = iy + 12.0;
                // Only spin `InProgress` while the owning turn is actively running.
                let drawn_status = if !data.is_live && item.status == PlanStatus::InProgress {
                    PlanStatus::Pending
                } else {
                    item.status
                };
                draw_plan_step_status(scene, pal, content_x, row_cy, drawn_status, now_ms);
                let (title_col, weight) = match drawn_status {
                    PlanStatus::InProgress => (pal.fg1, FontWeight::Medium),
                    PlanStatus::Skipped => (pal.fg3, FontWeight::Regular),
                    PlanStatus::Pending | PlanStatus::Completed => (
                        if data.dimmed { pal.fg3 } else { pal.fg2 },
                        FontWeight::Regular,
                    ),
                };
                let tx = axis_x + 40.0;
                let max_tw = (axis_x + axis_w - tx).max(24.0);
                let shown = truncate_end(measurer, &item.title, ui_tm.size, false, weight, max_tw);
                scene.text(
                    tx,
                    row_cy - ui_tm.line_height * 0.5,
                    shown,
                    title_col,
                    ui_tm.size,
                    ui_tm.line_height,
                    false,
                    weight,
                    false,
                    Some(max_tw),
                );
                iy += 24.0;
            }
            if let Some(summary) = data.summary.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                if !data.items.is_empty() {
                    iy += 2.0;
                }
                if body_open {
                    iy = prose::render(scene, pal, measurer, summary, content_x, iy, content_w, None, prose::Surface::Card);
                    iy += 4.0;
                } else {
                    let line_count = summary.lines().count().max(1);
                    let lbl = format!("+{}", crate::tokens::counted(line_count, "line"));
                    let foot = Rect::new(content_x - 4.0, iy, (axis_x + axis_w - content_x + 4.0).max(80.0), 26.0);
                    scene.text(
                        content_x,
                        iy + (26.0 - meta_tm.line_height) * 0.5,
                        &lbl,
                        pal.fg3,
                        meta_tm.size,
                        meta_tm.line_height,
                        false,
                        FontWeight::Regular,
                        false,
                        None,
                    );
                    hit_styled(
                        scene,
                        foot,
                        "plan:toggle_body",
                        data.node_id.to_string(),
                        HitHoverStyle::Neutral { radius: R_CHIP },
                    );
                    iy += 26.0;
                }
            }
            if iy > body_top + 2.0 {
                scene.line(rail_x, body_top + 2.0, rail_x, iy - 4.0, pal.line, TREE_GUIDE_STROKE);
            }
        };
        if opened && reveal >= 0.999 {
            paint_body(scene);
        } else {
            scene.with_hits_inert(paint_body);
        }
        scene.pop_clip();
        cur_y = body_top + shown_h;
    }
    cur_y
}

/// Draws a single 16 px step status glyph centered vertically at `cy` starting at `x`.
pub fn draw_plan_step_status(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    x: f32,
    cy: f32,
    status: PlanStatus,
    now_ms: u64,
) {
    let cx = x + 8.0;
    match status {
        PlanStatus::Pending => {
            scene.stroke_rect(
                Rect::new(cx - 4.5, cy - 4.5, 9.0, 9.0),
                pal.fg3,
                1.2,
                crate::tokens::capsule_radius(9.0),
                false,
            );
        }
        PlanStatus::InProgress => {
            let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
            scene.spinner(cx, cy, 4.5, pal.activity, phase);
        }
        PlanStatus::Completed => {
            scene.icon(
                IconId::Check,
                Rect::new(cx - 7.0, cy - 7.0, 14.0, 14.0),
                pal.fg2,
                ICON_STROKE,
            );
        }
        PlanStatus::Skipped => {
            scene.line(cx - 4.0, cy, cx + 4.0, cy, pal.fg3, 1.4);
        }
    }
}

fn measure_plan_expanded_height(
    measurer: &dyn TextMeasurer,
    data: &PlanRowData,
    body_open: bool,
    content_w: f32,
) -> f32 {
    let mut h = (data.items.len() as f32) * 24.0;
    if let Some(summary) = data.summary.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if !data.items.is_empty() {
            h += 2.0;
        }
        if body_open {
            let lay = prose::cached_layout(measurer, summary, content_w, prose::Surface::Card);
            h += lay.height + 4.0;
        } else {
            h += 26.0;
        }
    }
    h
}
