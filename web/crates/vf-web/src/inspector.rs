use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;

use crate::syntax::{highlight_line, lang_from_path, syntax_color};
use crate::tokens::{
    INSPECTOR_MAX_W, Palette2026, R_CARD, R_CHIP, RectExt, TOPBAR_H, TypeRole, truncate_end,
};
use crate::ui::{block_hits, hit};

/// On-demand Right Stage mode (`0px` closed by default; `420-560px` when open).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum RightStageMode {
    #[default]
    Closed,
    /// Session details: model, workspace, permissions, context, tools, files and branches.
    Details,
    Changes,
    Map,
    MemberPeek {
        session_uid: String,
    },
    PluginPanel {
        plugin_id: String,
        view_id: String,
    },
}

/// One titled group of label and value rows in the session details drawer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DetailSection {
    pub title: String,
    pub rows: Vec<(String, String)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChangedFileSummary {
    pub path: String,
    pub status_char: char,
    pub added: usize,
    pub removed: usize,
    pub preview_lines: Vec<DiffPreviewLine>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiffPreviewLine {
    pub line_no: Option<usize>,
    pub sign: char,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemberPeekData {
    pub name: String,
    pub badge: String,
    pub session_uid: String,
    pub read_summary: Option<String>,
    pub read_elapsed: Option<String>,
    pub diff_card: Option<ChangedFileSummary>,
    pub bash_cmd: Option<String>,
    pub bash_running: bool,
    pub bash_elapsed: Option<String>,
    pub bash_tail: Vec<String>,
    pub patch_added: usize,
    pub patch_removed: usize,
    pub files: Vec<ChangedFileSummary>,
}

/// Renders the Right Stage (`Changes` / `Map` / `MemberPeek`) matching `2026-team-light.png`.
#[allow(clippy::too_many_arguments)]
pub fn render_right_stage(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    mode: &RightStageMode,
    rect: Rect,
    changes: &[ChangedFileSummary],
    peek: Option<&MemberPeekData>,
    branch_names: &[(String, String, bool)],
    details: &[DetailSection],
    now_ms: u64,
    maximized: bool,
) {
    if matches!(mode, RightStageMode::Closed) || rect.w <= 0.0 || rect.h <= 0.0 {
        return;
    }

    scene.fill_rect(rect, pal.bg1, 0.0);
    scene.line(rect.x + 0.5, rect.y, rect.x + 0.5, rect.bottom(), pal.line, 1.0);
    block_hits(scene, rect, "inspector:bg");

    // Draggable left edge handle
    let edge_rect = Rect::new(rect.x - 3.0, rect.y, 6.0, rect.h);
    scene.push_hit(HitRegion {
        id: "inspector:divider".to_owned(),
        rect: edge_rect,
        cursor: CursorKind::ColResize,
        action: "inspector:resize".to_owned(),
        payload: String::new(),
    });

    // Unified Right Stage Header (`40px`) shared across Changes, MemberPeek, Map, and PluginPanel.
    let head = Rect::new(rect.x, rect.y, rect.w, TOPBAR_H);
    scene.line(head.x, head.bottom() - 0.5, head.right(), head.bottom() - 0.5, pal.line, 1.0);

    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::mono_meta();
    let mono_tm = TypeRole::Mono.metrics();
    let cy = head.y + head.h * 0.5 - 0.5;
    let mut lx = head.x + 17.0;
    let mut rx = head.right() - 6.0;

    // Close button `[×]`
    let close_rect = Rect::new(rx - 28.0, cy - 14.0, 28.0, 28.0);
    draw_icon_btn(scene, pal, close_rect, IconId::X, "inspector:close");
    rx = close_rect.x - 8.0;

    // Maximize button
    let max_rect = Rect::new(rx - 28.0, cy - 14.0, 28.0, 28.0);
    draw_icon_btn(
        scene,
        pal,
        max_rect,
        if maximized { IconId::ChevRight } else { IconId::Maximize },
        "inspector:maximize",
    );
    rx = max_rect.x - 8.0;

    match mode {
        RightStageMode::Closed => {}
        RightStageMode::Details => {
            scene.text(lx, cy - ui_tm.line_height * 0.5, "Details", pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Semibold, false, None);
            let body = Rect::new(rect.x, head.bottom(), rect.w, (rect.bottom() - head.bottom()).max(0.0));
            scene.push_clip(body);
            render_details_body(scene, pal, measurer, details, body);
            scene.pop_clip();
        }
        RightStageMode::MemberPeek { session_uid } => {
            let name = peek.map_or("worker", |p| p.name.as_str());
            let badge = peek.map_or("copy", |p| p.badge.as_str());
            scene.icon(
                IconId::Agent,
                Rect::new(lx, cy - 8.0, 16.0, 16.0),
                pal.fg2,
                ICON_STROKE,
            );
            lx += 24.0;
            scene.text(
                lx,
                cy - ui_tm.line_height * 0.5,
                name,
                pal.fg1,
                ui_tm.size,
                ui_tm.line_height,
                false,
                FontWeight::Semibold,
                false,
                None,
            );
            lx += measurer.measure_weighted(name, ui_tm.size, false, FontWeight::Semibold) + 8.0;
            scene.text(
                lx,
                cy - meta_tm.line_height * 0.5,
                badge,
                pal.fg3,
                meta_tm.size,
                meta_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                None,
            );

            // `↗ Branch to session` button
            let br_label = "Branch to session";
            let br_w = 6.0 + 16.0 + 4.0 + measurer.measure_width(br_label, 12.0, false) + 6.0;
            let br_rect = Rect::new(rx - br_w, cy - 12.0, br_w, 24.0);
            let br_motion = scene.motion("inspector:branch_member");
            if br_motion.hover > 0.0 {
                scene.fill_rect(br_rect, pal.hover.faded(br_motion.hover), R_CHIP);
            }
            scene.mark_hit_styled("inspector:branch_member");
            scene.icon(
                IconId::External,
                Rect::new(br_rect.x + 6.0, cy - 8.0, 16.0, 16.0),
                pal.fg2,
                ICON_STROKE,
            );
            scene.text(
                br_rect.x + 26.0,
                cy - 8.5,
                br_label,
                pal.fg2,
                12.0,
                18.0,
                false,
                FontWeight::Regular,
                false,
                None,
            );
            hit(scene, br_rect, "team:branch_member", session_uid);

            // Body
            let body = Rect::new(
                rect.x,
                head.bottom(),
                rect.w,
                (rect.bottom() - head.bottom()).max(0.0),
            );
            scene.push_clip(body);
            if let Some(data) = peek {
                render_member_peek_body(scene, pal, measurer, data, body, now_ms);
            }
            scene.pop_clip();
        }
        RightStageMode::Changes => {
            scene.text(
                lx,
                cy - ui_tm.line_height * 0.5,
                "Changes",
                pal.fg1,
                ui_tm.size,
                ui_tm.line_height,
                false,
                FontWeight::Semibold,
                false,
                None,
            );
            if !changes.is_empty() {
                let mut sx = lx + measurer.measure_weighted("Changes", ui_tm.size, false, FontWeight::Semibold) + 8.0;
                let files_s = format!("{} files", changes.len());
                scene.text(sx, cy - meta_tm.line_height * 0.5, &files_s, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
                sx += measurer.measure_width(&files_s, meta_tm.size, true) + 6.0;
                let total_add: usize = changes.iter().map(|c| c.added).sum();
                let total_del: usize = changes.iter().map(|c| c.removed).sum();
                let add_s = format!("+{total_add}");
                scene.text(sx, cy - meta_tm.line_height * 0.5, &add_s, pal.green, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
                sx += measurer.measure_width(&add_s, meta_tm.size, true) + 6.0;
                if total_del > 0 {
                    let del_s = format!("−{total_del}");
                    scene.text(sx, cy - meta_tm.line_height * 0.5, &del_s, pal.red, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
                }
            }
            let body = Rect::new(
                rect.x,
                head.bottom(),
                rect.w,
                (rect.bottom() - head.bottom()).max(0.0),
            );
            scene.push_clip(body);
            let mut y = body.y + 16.0;
            let card_w = (body.w - 32.0).max(160.0);
            for file in changes {
                y = render_peek_diff_card(scene, pal, measurer, file, body.x + 16.0, y, card_w, true);
                y += 10.0;
            }
            if changes.is_empty() {
                scene.text(
                    body.x + 16.0,
                    y,
                    "No modified files",
                    pal.fg3,
                    ui_tm.size,
                    ui_tm.line_height,
                    false,
                    FontWeight::Regular,
                    false,
                    None,
                );
            }
            scene.pop_clip();
        }
        RightStageMode::Map => {
            scene.text(
                lx,
                cy - ui_tm.line_height * 0.5,
                "Branch map",
                pal.fg1,
                ui_tm.size,
                ui_tm.line_height,
                false,
                FontWeight::Semibold,
                false,
                None,
            );
            let body = Rect::new(
                rect.x,
                head.bottom(),
                rect.w,
                (rect.bottom() - head.bottom()).max(0.0),
            );
            scene.push_clip(body);
            let mut y = body.y + 12.0;
            for (bid, bname, is_head) in branch_names {
                let row = Rect::new(body.x + 12.0, y, (body.w - 24.0).max(120.0), 32.0);
                if *is_head {
                    scene.fill_rect(row, pal.sel, R_CHIP);
                }
                scene.icon(
                    IconId::External,
                    Rect::new(row.x + 8.0, row.y + 9.0, 14.0, 14.0),
                    if *is_head { pal.accent } else { pal.fg2 },
                    ICON_STROKE,
                );
                scene.text(
                    row.x + 28.0,
                    row.y + 6.0,
                    bname,
                    pal.fg1,
                    mono_tm.size,
                    mono_tm.line_height,
                    true,
                    if *is_head { FontWeight::Semibold } else { FontWeight::Regular },
                    false,
                    Some(row.w - 40.0),
                );
                scene.push_hit(vf_gpui::input::HitRegion {
                    id: format!("tree:checkout:{bid}"),
                    rect: row,
                    cursor: vf_gpui::input::CursorKind::Pointer,
                    action: "tree:checkout".to_owned(),
                    payload: bid.clone(),
                });
                y += 34.0;
            }
            let fork_r = Rect::new(body.x + 12.0, y + 8.0, 96.0, 28.0);
            scene.fill_rect(fork_r, pal.raised, R_CHIP);
            scene.stroke_rect(fork_r, pal.line2, 1.0, R_CHIP, false);
            scene.icon(
                IconId::Fork,
                Rect::new(fork_r.x + 8.0, fork_r.y + 7.0, 14.0, 14.0),
                pal.fg2,
                ICON_STROKE,
            );
            scene.text(
                fork_r.x + 28.0,
                fork_r.y + 5.0,
                "Fork",
                pal.fg1,
                ui_tm.size,
                ui_tm.line_height,
                false,
                FontWeight::Medium,
                false,
                None,
            );
            scene.push_hit(vf_gpui::input::HitRegion {
                id: "tree:fork_btn".to_owned(),
                rect: fork_r,
                cursor: vf_gpui::input::CursorKind::Pointer,
                action: "tree:fork".to_owned(),
                payload: String::new(),
            });
            scene.pop_clip();
        }
        RightStageMode::PluginPanel { .. } => {
            scene.text(
                lx,
                cy - ui_tm.line_height * 0.5,
                "Panel",
                pal.fg1,
                ui_tm.size,
                ui_tm.line_height,
                false,
                FontWeight::Semibold,
                false,
                None,
            );
        }
    }

    let _ = INSPECTOR_MAX_W;
}

/// Renders the floating Branch Map popover (`w = 336`, `28px` rows) anchored below the topbar branch chip.
#[allow(clippy::too_many_arguments)]
pub fn render_branch_map_popover(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    anchor_x: f32,
    anchor_y: f32,
    vw: f32,
    branch_names: &[(String, String, bool)],
    now_ms: u64,
) {
    let pop_w = 334.0_f32.min((vw - 24.0).max(240.0));
    let pop_x = anchor_x.clamp(12.0, (vw - pop_w - 12.0).max(12.0));
    let row_h = 28.0;
    let total_rows = 2 + branch_names.len().max(1);
    let pop_h = 30.0 + (total_rows as f32) * row_h + 6.0;
    let pop = Rect::new(pop_x, anchor_y, pop_w, pop_h);

    let sh_caster = Rect::new(pop.x + 12.0, pop.y + 18.0, (pop.w - 24.0).max(1.0), (pop.h - 18.0).max(1.0));
    scene.shadow(sh_caster, R_CARD, 8.0, 16.0, vf_gpui::theme::Color::rgba(0, 0, 0, 38));
    scene.glass(pop, R_CARD, vf_gpui::scene::GlassTier::Thick);
    if pal.bg1.r > 128 {
        scene.fill_rect(pop, vf_gpui::theme::Color::rgba(252, 252, 251, 224), R_CARD);
    }
    let border_r = Rect::new(pop.x + 0.5, pop.y + 0.5, pop.w - 1.0, pop.h - 1.0);
    scene.stroke_rect(border_r, pal.line2, 1.0, R_CARD - 0.5, false);
    block_hits(scene, pop, "map:popover");

    let meta_tm = TypeRole::Meta.metrics();
    let mono_meta = TypeRole::mono_meta();
    let ui_tm = TypeRole::Ui.metrics();
    let mono_tm = TypeRole::Mono.metrics();

    // Header: `Branches` + subtle pin/fork action
    scene.text(pop.x + 12.0, pop.y + 8.0, "Branches", pal.fg3, meta_tm.size, meta_tm.line_height, false, FontWeight::Regular, false, None);
    let fork_r = Rect::new(pop.right() - 26.0, pop.y + 4.0, 22.0, 22.0);
    let px = fork_r.x + 11.0;
    let py = fork_r.y + 11.0;
    let pin_d = vf_gpui::scene::PathData::new()
        .move_to(px - 1.8, py - 4.0)
        .line_to(px + 1.8, py - 4.0)
        .line_to(px + 1.3, py - 0.5)
        .line_to(px + 2.8, py + 0.8)
        .line_to(px - 2.8, py + 0.8)
        .line_to(px - 1.3, py - 0.5)
        .close();
    scene.path(&pin_d, pal.fg3, Some(1.1));
    scene.line(px, py + 0.8, px, py + 4.5, pal.fg3, 1.1);
    scene.push_hit(vf_gpui::input::HitRegion {
        id: "tree:fork_btn".to_owned(),
        rect: fork_r,
        cursor: vf_gpui::input::CursorKind::Pointer,
        action: "tree:fork".to_owned(),
        payload: String::new(),
    });

    let mut y = pop.y + 30.0;
    let trunk_x = pop.x + 18.0;
    let branch_x = pop.x + 34.0;
    let turn1_cy = y + row_h * 0.5;
    let fork_cy = y + row_h * 1.5;

    // Trunk spine from turn 1 down to last branch
    let last_branch_cy = y + ((total_rows - 1) as f32) * row_h + row_h * 0.5;
    scene.fill_rect(Rect::new(trunk_x - 0.75, turn1_cy, 1.5, (last_branch_cy - turn1_cy - 6.0).max(0.0)), pal.line2, 0.5);

    // Row 1: Root turn
    scene.fill_rect(Rect::new(trunk_x - 3.5, turn1_cy - 3.5, 7.0, 7.0), pal.fg1, 3.5);
    scene.text(pop.x + 36.0, y + 5.0, "Why does fetch give up on the first timeo…", pal.fg2, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, Some(pop.w - 72.0));
    let t1_w = measurer.measure_width("2h", mono_meta.size, true);
    scene.text(pop.right() - 14.0 - t1_w, y + 6.0, "2h", pal.fg3, mono_meta.size, mono_meta.line_height, true, FontWeight::Regular, false, None);
    y += row_h;

    // Row 2: Fork point
    let fork_d = vf_gpui::scene::PathData::new()
        .move_to(trunk_x, fork_cy - 5.5)
        .line_to(trunk_x + 5.5, fork_cy)
        .line_to(trunk_x, fork_cy + 5.5)
        .line_to(trunk_x - 5.5, fork_cy)
        .close();
    scene.path(&fork_d, pal.fg1, None);
    scene.text(pop.x + 36.0, y + 5.0, "Add a retry with backoff to fetch(…", pal.fg2, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, Some(pop.w - 110.0));
    let bc_s = format!("{} branches", branch_names.len().max(1));
    let bc_w = measurer.measure_width(&bc_s, mono_meta.size, true);
    scene.text(pop.right() - 14.0 - bc_w, y + 6.0, &bc_s, pal.fg3, mono_meta.size, mono_meta.line_height, true, FontWeight::Regular, false, None);
    y += row_h;

    // Branch rows
    for (bid, bname, is_head) in branch_names {
        let row = Rect::new(pop.x + 6.0, y, pop.w - 12.0, row_h);
        if *is_head {
            scene.fill_rect(row, pal.sel, R_CHIP);
        }
        let rcy = y + row_h * 0.5;
        let line_col = if *is_head { pal.accent } else { pal.line2 };
        if *is_head {
            let curve = vf_gpui::scene::PathData::new()
                .move_to(trunk_x, fork_cy + 5.5)
                .line_to(trunk_x, rcy - 6.0)
                .line_to(trunk_x + 0.8, rcy - 3.0)
                .line_to(trunk_x + 1.8, rcy - 1.8)
                .line_to(trunk_x + 3.0, rcy - 0.8)
                .line_to(trunk_x + 6.0, rcy)
                .line_to(branch_x, rcy);
            scene.path(&curve, line_col, Some(1.5));
            scene.fill_rect(Rect::new(branch_x - 3.5, rcy - 3.5, 7.0, 7.0), pal.accent, 3.5);
        } else {
            scene.line(trunk_x, rcy, branch_x, rcy, line_col, 1.5);
            scene.fill_rect(Rect::new(branch_x - 3.5, rcy - 3.5, 7.0, 7.0), pal.bg1, 3.5);
            scene.stroke_rect(Rect::new(branch_x - 3.5, rcy - 3.5, 7.0, 7.0), pal.fg3, 1.3, 3.5, false);
        }
        scene.text(pop.x + 53.0, y + 4.0, bname, if *is_head { pal.fg1 } else { pal.fg2 }, mono_tm.size, mono_tm.line_height, true, if *is_head { FontWeight::Medium } else { FontWeight::Regular }, false, Some(pop.w - 160.0));
        if *is_head {
            let mut rx = pop.right() - 14.0;
            let el_w = measurer.measure_width("12s", mono_meta.size, true);
            scene.text(rx - el_w, y + 6.0, "12s", pal.fg3, mono_meta.size, mono_meta.line_height, true, FontWeight::Regular, false, None);
            rx -= el_w + 12.0;
            let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
            scene.spinner(rx, rcy, 4.5, pal.accent, phase);
            rx -= 12.0;
            let hw = measurer.measure_width("HEAD", mono_meta.size, true) + 10.0;
            let hr = Rect::new(rx - hw, y + 5.0, hw, 18.0);
            scene.fill_rect(hr, pal.sel, 4.0);
            scene.text(hr.x + 5.0, y + 6.0, "HEAD", pal.fg2, mono_meta.size, mono_meta.line_height, true, FontWeight::Regular, false, None);
        } else {
            let st_s = "3 steps 2h";
            let st_w = measurer.measure_width(st_s, mono_meta.size, true);
            scene.text(pop.right() - 14.0 - st_w, y + 6.0, st_s, pal.fg3, mono_meta.size, mono_meta.line_height, true, FontWeight::Regular, false, None);
        }
        scene.push_hit(vf_gpui::input::HitRegion {
            id: format!("tree:checkout:{bid}"),
            rect: row,
            cursor: vf_gpui::input::CursorKind::Pointer,
            action: "tree:checkout".to_owned(),
            payload: bid.clone(),
        });
        y += row_h;
    }
}

fn render_member_peek_body(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    data: &MemberPeekData,
    body: Rect,
    now_ms: u64,
) {
    let px = body.x + 17.0;
    let pw = (body.w - 33.0).max(180.0);
    let mut y = body.y + 10.0;
    let ui_tm = TypeRole::Ui.metrics();
    let mono_tm = TypeRole::Mono.metrics();
    let meta_tm = TypeRole::mono_meta();

    if let Some(read_sum) = &data.read_summary {
        let srow = Rect::new(px, y, pw, 28.0);
        let rcy = srow.y + 14.0;
        scene.icon(IconId::ChevRight, Rect::new(px, rcy - 7.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
        scene.icon(IconId::File, Rect::new(px + 18.0, rcy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
        scene.text(
            px + 40.0,
            rcy - ui_tm.line_height * 0.5,
            read_sum,
            pal.fg2,
            ui_tm.size,
            ui_tm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(pw - 90.0),
        );
        if let Some(el) = &data.read_elapsed {
            let ew = measurer.measure_width(el, meta_tm.size, true);
            scene.text(
                srow.right() - ew,
                rcy - meta_tm.line_height * 0.5,
                el,
                pal.fg3,
                meta_tm.size,
                meta_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                None,
            );
        }
        y += 38.0;
    }

    if let Some(diff) = &data.diff_card {
        y = render_peek_diff_card(scene, pal, measurer, diff, px, y, pw, false);
        y += 10.0;
    }

    if let Some(cmd) = &data.bash_cmd {
        let head_h = 34.0;
        let tail_h = if data.bash_tail.is_empty() {
            0.0
        } else {
            13.0 + (data.bash_tail.len() as f32) * 20.0
        };
        let card = Rect::new(px, y, pw, head_h + tail_h + 2.0);
        scene.fill_rect(card, pal.bg1, R_CARD);
        scene.stroke_rect(card, pal.line, 1.0, R_CARD, false);
        let ch_cy = card.y + head_h * 0.5 + 1.0;
        scene.icon(
            IconId::Terminal,
            Rect::new(card.x + 12.0, ch_cy - 8.0, 16.0, 16.0),
            pal.fg2,
            ICON_STROKE,
        );
        scene.text(
            card.x + 36.0,
            ch_cy - mono_tm.line_height * 0.5,
            cmd,
            pal.fg1,
            mono_tm.size,
            mono_tm.line_height,
            true,
            FontWeight::Regular,
            false,
            Some((pw - 110.0).max(40.0)),
        );
        if let Some(el) = &data.bash_elapsed {
            let ew = measurer.measure_width(el, meta_tm.size, true);
            let el_x = card.right() - 6.0 - ew;
            scene.text(
                el_x,
                ch_cy - meta_tm.line_height * 0.5,
                el,
                pal.fg3,
                meta_tm.size,
                meta_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                None,
            );
            if data.bash_running {
                let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
                scene.spinner(el_x - 16.0, ch_cy, 5.0, pal.accent, phase);
            }
        }
        if tail_h > 0.0 {
            let tail_rect = Rect::new(card.x + 1.0, card.y + head_h + 1.0, card.w - 2.0, tail_h);
            scene.fill_rect(tail_rect, pal.well, 0.0);
            scene.line(card.x, card.y + head_h + 1.0, card.right(), card.y + head_h + 1.0, pal.line, 1.0);
            for (idx, line) in data.bash_tail.iter().enumerate() {
                let ly = card.y + head_h + 7.5 + (idx as f32) * 20.0;
                let clipped = truncate_end(measurer, line, mono_tm.size, true, pw - 26.0);
                scene.text(
                    card.x + 13.0,
                    ly,
                    clipped,
                    pal.fg2,
                    mono_tm.size,
                    mono_tm.line_height,
                    true,
                    FontWeight::Regular,
                    false,
                    Some(pw - 26.0),
                );
            }
        }
        y += card.h + 10.0;
    }

    // `± Patch +41 −9` section header + `Copy patch`
    if !data.files.is_empty() {
        let sec = Rect::new(px, y, pw, 32.0);
        let scy = sec.y + 16.0;
        scene.icon(IconId::Diff, Rect::new(px, scy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
        let mut sx = px + 24.0;
        scene.text(
            sx,
            scy - ui_tm.line_height * 0.5,
            "Patch",
            pal.fg1,
            ui_tm.size,
            ui_tm.line_height,
            false,
            FontWeight::Medium,
            false,
            None,
        );
        sx += measurer.measure_weighted("Patch", ui_tm.size, false, FontWeight::Medium) + 8.0;
        let add_s = format!("+{}", data.patch_added);
        let del_s = format!("−{}", data.patch_removed);
        scene.text(sx, scy - mono_tm.line_height * 0.5, &add_s, pal.green, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
        sx += measurer.measure_width(&add_s, mono_tm.size, true) + 8.5;
        scene.text(sx, scy - mono_tm.line_height * 0.5, &del_s, pal.red, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);

        let cp_w = 6.0 + 16.0 + 4.0 + measurer.measure_width("Copy patch", 12.0, false) + 6.0;
        let cp_rect = Rect::new(sec.right() - cp_w, scy - 12.0, cp_w, 24.0);
        scene.icon(IconId::Copy, Rect::new(cp_rect.x + 6.0, scy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
        scene.text(cp_rect.x + 26.0, scy - 8.5, "Copy patch", pal.fg2, 12.0, 18.0, false, FontWeight::Regular, false, None);
        hit(scene, cp_rect, "team:copy_patch", &data.session_uid);

        y += 32.0;
        for f in &data.files {
            let frow = Rect::new(px, y, pw, 28.0);
            let fcy = frow.y + 14.0;
            scene.text(
                px,
                fcy - meta_tm.line_height * 0.5,
                f.status_char.to_string(),
                pal.amber,
                meta_tm.size,
                meta_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                None,
            );
            scene.text(
                px + 18.0,
                fcy - mono_tm.line_height * 0.5,
                &f.path,
                pal.fg1,
                mono_tm.size,
                mono_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                Some(pw - 90.0),
            );
            let fa = format!("+{}", f.added);
            let fd = format!("−{}", f.removed);
            let dw = measurer.measure_width(&fd, meta_tm.size, true);
            let aw = measurer.measure_width(&fa, meta_tm.size, true);
            scene.text(frow.right() - dw, fcy - meta_tm.line_height * 0.5, &fd, pal.red, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
            scene.text(frow.right() - dw - 6.0 - aw, fcy - meta_tm.line_height * 0.5, &fa, pal.green, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
            y += 28.0;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn render_peek_diff_card(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    file: &ChangedFileSummary,
    x: f32,
    y: f32,
    w: f32,
    is_changes_drawer: bool,
) -> f32 {
    let head_h = 34.0;
    let body_h = if file.preview_lines.is_empty() {
        0.0
    } else {
        9.0 + (file.preview_lines.len() as f32) * 20.0
    };
    let more_lines = if is_changes_drawer
        && !file.preview_lines.is_empty()
        && file.added + file.removed > file.preview_lines.len()
    {
        3usize
    } else {
        0
    };
    let foot_h = if more_lines > 0 { 26.0 } else { 0.0 };
    let card = Rect::new(x, y, w, head_h + body_h + foot_h + 2.0);
    scene.fill_rect(card, pal.bg1, R_CARD);
    scene.stroke_rect(card, pal.line, 1.0, R_CARD, false);

    let cy = card.y + head_h * 0.5 + 1.0;
    let mono_tm = TypeRole::Mono.metrics();
    scene.icon(IconId::Pencil, Rect::new(card.x + 12.0, cy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
    scene.text(
        card.x + 36.0,
        cy - mono_tm.line_height * 0.5,
        &file.path,
        pal.fg1,
        mono_tm.size,
        mono_tm.line_height,
        true,
        FontWeight::Regular,
        false,
        Some((w - 150.0).max(40.0)),
    );
    let add_s = format!("+{}", file.added);
    let del_s = format!("−{}", file.removed);
    let dw = measurer.measure_width(&del_s, mono_tm.size, true);
    let aw = measurer.measure_width(&add_s, mono_tm.size, true);
    let mut rx = card.right() - 10.0;
    let chev = if is_changes_drawer && !file.preview_lines.is_empty() {
        IconId::ChevDown
    } else {
        IconId::ChevRight
    };
    scene.icon(chev, Rect::new(rx - 12.0, cy - 6.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
    rx -= 26.0;
    if is_changes_drawer {
        let rev_r = Rect::new(rx - 22.0, cy - 11.0, 22.0, 22.0);
        scene.icon(IconId::Undo, Rect::new(rev_r.x + 4.0, cy - 7.0, 14.0, 14.0), pal.fg3, ICON_STROKE);
        hit(scene, rev_r, "diff:revert_file", &file.path);
        rx = rev_r.x - 8.0;
    }
    if file.removed > 0 {
        scene.text(rx - dw, cy - mono_tm.line_height * 0.5, &del_s, pal.red, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
        rx -= dw + 5.0;
    }
    if file.added > 0 {
        scene.text(rx - aw, cy - mono_tm.line_height * 0.5, &add_s, pal.green, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
    }

    if body_h > 0.0 {
        let code_rect = Rect::new(card.x + 1.0, card.y + head_h, card.w - 2.0, body_h - 1.0);
        scene.fill_rect(code_rect, pal.well, 0.0);
        scene.line(card.x, card.y + head_h, card.right(), card.y + head_h, pal.line, 1.0);
        let lang = lang_from_path(&file.path);
        scene.push_clip(code_rect);
        for (idx, line) in file.preview_lines.iter().enumerate() {
            let ly = card.y + head_h + 5.5 + (idx as f32) * 20.0;
            let row_r = Rect::new(code_rect.x, ly, code_rect.w, 20.0);
            if line.sign == '+' {
                scene.fill_rect(row_r, pal.add_bg, 0.0);
            } else if line.sign == '-' {
                scene.fill_rect(row_r, pal.del_bg, 0.0);
            }
            if let Some(no) = line.line_no {
                let ns = format!("{no}");
                let nw = measurer.measure_width(&ns, mono_tm.size, true);
                scene.text(card.x + 32.0 - nw, ly, &ns, pal.fg3, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
            }
            if line.sign != ' ' {
                let sc = if line.sign == '+' { pal.green } else { pal.red };
                scene.text(card.x + 37.0, ly, line.sign.to_string(), sc, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
            }
            let mut tx = card.x + 50.0;
            for span in highlight_line(lang, &line.text) {
                let seg = line.text.get(span.start..span.end).unwrap_or("");
                if !seg.is_empty() {
                    scene.text(tx, ly, seg, syntax_color(span.kind, pal), mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
                    tx += measurer.measure_width(seg, mono_tm.size, true);
                }
            }
        }
        if is_changes_drawer {
            scene.gradient_fill(
                Rect::new(code_rect.right() - 28.0, code_rect.y, 28.0, code_rect.h),
                pal.well.faded(0.0),
                pal.well,
            );
        }
        scene.pop_clip();
    }

    if foot_h > 0.0 {
        let fy = card.y + head_h + body_h;
        let foot_r = Rect::new(card.x + 1.0, fy, card.w - 2.0, foot_h - 0.5);
        scene.fill_rect(foot_r, pal.well, 0.0);
        scene.icon(IconId::ChevDown, Rect::new(card.x + 44.0, fy + 7.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
        let ml = format!("{more_lines} more lines");
        scene.text(card.x + 64.0, fy + 5.5, &ml, pal.fg3, 12.0, 18.0, false, FontWeight::Regular, false, None);
        hit(scene, foot_r, "diff:expand", &file.path);
    }

    card.bottom()
}

fn draw_icon_btn(scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect, icon: IconId, action: &str) {
    let motion = scene.motion(action);
    if motion.hover > 0.0 {
        scene.fill_rect(rect, pal.hover.faded(motion.hover), R_CHIP);
    }
    scene.mark_hit_styled(action);
    scene.icon(icon, Rect::new(rect.x + 6.0, rect.y + 6.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
    hit(scene, rect, action, "");
}

fn render_details_body(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    sections: &[DetailSection],
    body: Rect,
) {
    let meta_tm = TypeRole::Meta.metrics();
    let ui_tm = TypeRole::Ui.metrics();
    let label_w = 96.0;
    let x = body.x + 17.0;
    let value_x = x + label_w;
    let value_w = (body.right() - 16.0 - value_x).max(80.0);
    let mut y = body.y + 14.0;
    for section in sections {
        scene.text(x, y, &section.title, pal.fg3, meta_tm.size, meta_tm.line_height, false, FontWeight::Medium, false, None);
        y += meta_tm.line_height + 4.0;
        for (label, value) in &section.rows {
            scene.text(x, y, label, pal.fg2, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, Some(label_w - 8.0));
            let lines = measurer.wrap_lines(value, value_w, ui_tm.size, false);
            for (i, line) in lines.iter().take(6).enumerate() {
                scene.text(value_x, y + i as f32 * ui_tm.line_height, line, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, Some(value_w));
            }
            y += ui_tm.line_height * lines.len().clamp(1, 6) as f32 + 4.0;
        }
        y += 12.0;
        if y > body.bottom() {
            break;
        }
    }
}
