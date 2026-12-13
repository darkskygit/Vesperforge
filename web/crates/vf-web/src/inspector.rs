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
    /// The session tree: turns, forks and branch heads.
    Trail,
    Changes,
    /// Team members and their state.
    Team,
    Map,
    MemberPeek {
        session_uid: String,
    },
    PluginPanel {
        plugin_id: String,
        view_id: String,
    },
}

impl RightStageMode {
    /// True for the modes the right drawer shows (the branch map is a popover).
    pub fn is_drawer(&self) -> bool {
        !matches!(self, Self::Closed | Self::Map)
    }

    /// The drawer tab this mode belongs to.
    pub fn tab(&self) -> Option<&'static str> {
        match self {
            Self::Details => Some("details"),
            Self::Trail => Some("trail"),
            Self::Changes => Some("changes"),
            Self::Team | Self::MemberPeek { .. } => Some("team"),
            _ => None,
        }
    }

    pub fn from_tab(tab: &str) -> Option<Self> {
        Some(match tab {
            "details" => Self::Details,
            "trail" => Self::Trail,
            "changes" => Self::Changes,
            "team" => Self::Team,
            _ => return None,
        })
    }
}

/// One row of the Trail tab: a turn, a fork or a branch tip of the session tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrailRow {
    /// The user node that starts the turn, for scrolling to it.
    pub turn_node_id: i64,
    pub depth: usize,
    pub on_path: bool,
    pub fork: bool,
    pub head: bool,
    pub summary: String,
    /// `(id, name, active)` of the branches whose head is in this row.
    pub branches: Vec<(String, String, bool)>,
    pub steps: usize,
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
    trail: &[TrailRow],
    team: &[crate::stream::BentoAgentCard],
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
    let cy = head.y + head.h * 0.5 - 0.5;
    let lx = head.x + 17.0;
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

    render_tabs(scene, pal, measurer, mode, head, lx, rx, changes.len(), team.len());
    let body = Rect::new(rect.x, head.bottom(), rect.w, (rect.bottom() - head.bottom()).max(0.0));
    scene.push_clip(body);
    match mode {
        RightStageMode::Closed | RightStageMode::Map => {}
        RightStageMode::Details => render_details_body(scene, pal, measurer, details, body),
        RightStageMode::Trail => render_trail_body(scene, pal, measurer, trail, body),
        RightStageMode::Team => render_team_body(scene, pal, measurer, team, body),
        RightStageMode::MemberPeek { session_uid } => {
            // A sub-header leads back to the member list.
            let sub = Rect::new(body.x, body.y, body.w, 40.0);
            let sy = sub.y + 20.0;
            let back = Rect::new(sub.x + 10.0, sy - 12.0, 24.0, 24.0);
            let back_motion = scene.motion("inspector:back");
            if back_motion.hover > 0.0 {
                scene.fill_rect(back, pal.hover.faded(back_motion.hover), R_CHIP);
            }
            scene.mark_hit_styled("inspector:back");
            scene.icon(IconId::ChevLeft, Rect::new(back.x + 5.0, back.y + 5.0, 14.0, 14.0), pal.fg2, ICON_STROKE);
            scene.push_hit(HitRegion {
                id: "inspector:back".to_owned(),
                rect: back,
                cursor: CursorKind::Pointer,
                action: "inspector:tab".to_owned(),
                payload: "team".to_owned(),
            });
            let mut sx = back.right() + 6.0;
            let name = peek.map_or(session_uid.as_str(), |p| p.name.as_str());
            scene.icon(IconId::Agent, Rect::new(sx, sy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
            sx += 22.0;
            scene.text(sx, sy - ui_tm.line_height * 0.5, name, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Semibold, false, Some((sub.w * 0.45).max(60.0)));
            sx += measurer.measure_weighted(name, ui_tm.size, false, FontWeight::Semibold).min((sub.w * 0.45).max(60.0)) + 8.0;
            if let Some(badge) = peek.map(|p| p.badge.as_str()).filter(|b| !b.is_empty()) {
                scene.text(sx, sy - meta_tm.line_height * 0.5, badge, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
            }
            let br_label = "Branch to session";
            let br_w = 6.0 + 16.0 + 4.0 + measurer.measure_width(br_label, 12.0, false) + 6.0;
            let br_rect = Rect::new(sub.right() - 12.0 - br_w, sy - 12.0, br_w, 24.0);
            let br_motion = scene.motion("team:branch_member");
            if br_motion.hover > 0.0 {
                scene.fill_rect(br_rect, pal.hover.faded(br_motion.hover), R_CHIP);
            }
            scene.icon(IconId::External, Rect::new(br_rect.x + 6.0, sy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
            scene.text(br_rect.x + 26.0, sy - 8.5, br_label, pal.fg2, 12.0, 18.0, false, FontWeight::Regular, false, None);
            hit(scene, br_rect, "team:branch_member", session_uid.as_str());
            scene.line(sub.x, sub.bottom() - 0.5, sub.right(), sub.bottom() - 0.5, pal.line, 1.0);
            if let Some(data) = peek {
                let rest = Rect::new(body.x, sub.bottom(), body.w, (body.h - sub.h).max(0.0));
                render_member_peek_body(scene, pal, measurer, data, rest, now_ms);
            }
        }
        RightStageMode::Changes => {
            let mut y = body.y + 16.0;
            let card_w = (body.w - 32.0).max(160.0);
            for file in changes {
                y = render_peek_diff_card(scene, pal, measurer, file, body.x + 16.0, y, card_w, true);
                y += 10.0;
            }
            if changes.is_empty() {
                scene.text(body.x + 16.0, y, "No modified files", pal.fg3, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
            }
        }
        RightStageMode::PluginPanel { .. } => {}
    }
    scene.pop_clip();
    let _ = INSPECTOR_MAX_W;
}

/// One row of the branch map popover.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BranchMapRow {
    /// The first prompt of the loaded path.
    Root { text: String, time: String },
    /// The turn where `branches` lines of work part.
    Fork { text: String, branches: usize },
    Branch {
        id: String,
        name: String,
        head: bool,
        running: bool,
        /// First line of the branch's latest prompt.
        prompt: String,
        /// `3 turns`, `1 turn`.
        turns: String,
        time: String,
    },
}

/// Renders the floating Branch Map popover anchored below the topbar branch chip.
#[allow(clippy::too_many_arguments)]
pub fn render_branch_map_popover(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    anchor_x: f32,
    anchor_y: f32,
    vw: f32,
    rows: &[BranchMapRow],
    pinned: bool,
    now_ms: u64,
) {
    let pop_w = 380.0_f32.min((vw - 24.0).max(240.0));
    let pop_x = anchor_x.clamp(12.0, (vw - pop_w - 12.0).max(12.0));
    let row_h = 30.0;
    let pop_h = 34.0 + (rows.len().max(1) as f32) * row_h + 8.0;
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

    // Header: `Branches` and the pin that keeps the popover open.
    scene.text(pop.x + 12.0, pop.y + 9.0, "Branches", pal.fg3, meta_tm.size, meta_tm.line_height, false, FontWeight::Regular, false, None);
    let pin_r = Rect::new(pop.right() - 30.0, pop.y + 5.0, 24.0, 24.0);
    let pin_motion = scene.motion("map:pin");
    if pinned {
        scene.fill_rect(pin_r, pal.accent.faded(0.14), R_CHIP);
    } else if pin_motion.hover > 0.0 {
        scene.fill_rect(pin_r, pal.hover.faded(pin_motion.hover), R_CHIP);
    }
    scene.mark_hit_styled("map:pin");
    let px = pin_r.x + 12.0;
    let py = pin_r.y + 11.5;
    let pin_col = if pinned { pal.accent } else { pal.fg3 };
    let pin_d = vf_gpui::scene::PathData::new()
        .move_to(px - 2.2, py - 5.0)
        .line_to(px + 2.2, py - 5.0)
        .line_to(px + 1.6, py - 0.8)
        .line_to(px + 3.4, py + 0.9)
        .line_to(px - 3.4, py + 0.9)
        .line_to(px - 1.6, py - 0.8)
        .close();
    if pinned {
        scene.path(&pin_d, pin_col, None);
    } else {
        scene.path(&pin_d, pin_col, Some(1.2));
    }
    scene.line(px, py + 0.9, px, py + 5.5, pin_col, 1.2);
    hit(scene, pin_r, "map:pin", "");
    // Fork starts a new branch at the head of this one.
    let fork_r = Rect::new(pin_r.x - 28.0, pin_r.y, 24.0, 24.0);
    let fork_motion = scene.motion("tree:fork_btn");
    if fork_motion.hover > 0.0 {
        scene.fill_rect(fork_r, pal.hover.faded(fork_motion.hover), R_CHIP);
    }
    scene.mark_hit_styled("tree:fork_btn");
    scene.icon(IconId::Fork, Rect::new(fork_r.x + 5.0, fork_r.y + 5.0, 14.0, 14.0), pal.fg3, ICON_STROKE);
    scene.push_hit(HitRegion {
        id: "tree:fork_btn".to_owned(),
        rect: fork_r,
        cursor: CursorKind::Pointer,
        action: "tree:fork".to_owned(),
        payload: String::new(),
    });

    let top = pop.y + 34.0;
    let trunk_x = pop.x + 20.0;
    let branch_x = pop.x + 38.0;
    if rows.is_empty() {
        scene.text(pop.x + 14.0, top + 6.0, "No branches", pal.fg3, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
        return;
    }
    // The trunk runs from the first row to the last row that hangs off it.
    let last_cy = top + (rows.len() as f32 - 0.5) * row_h;
    scene.fill_rect(Rect::new(trunk_x - 0.75, top + row_h * 0.5, 1.5, (last_cy - top - row_h * 0.5).max(0.0)), pal.line2, 0.5);

    let right_meta = |scene: &mut SceneBuilder, text: &str, rx: f32, cy: f32| -> f32 {
        if text.is_empty() {
            return rx;
        }
        let w = measurer.measure_width(text, mono_meta.size, true);
        scene.text(rx - w, cy - mono_meta.line_height * 0.5, text, pal.fg3, mono_meta.size, mono_meta.line_height, true, FontWeight::Regular, false, None);
        rx - w - 8.0
    };

    for (i, row) in rows.iter().enumerate() {
        let y = top + i as f32 * row_h;
        let cy = y + row_h * 0.5;
        let rx = pop.right() - 14.0;
        match row {
            BranchMapRow::Root { text, time } => {
                scene.fill_rect(Rect::new(trunk_x - 3.5, cy - 3.5, 7.0, 7.0), pal.fg1, 3.5);
                let rx = right_meta(scene, time, rx, cy);
                let shown = truncate_end(measurer, text, ui_tm.size, false, (rx - pop.x - 40.0).max(20.0));
                scene.text(pop.x + 40.0, cy - ui_tm.line_height * 0.5, shown, pal.fg2, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
            }
            BranchMapRow::Fork { text, branches } => {
                let d = vf_gpui::scene::PathData::new()
                    .move_to(trunk_x, cy - 5.5)
                    .line_to(trunk_x + 5.5, cy)
                    .line_to(trunk_x, cy + 5.5)
                    .line_to(trunk_x - 5.5, cy)
                    .close();
                scene.path(&d, pal.fg1, None);
                let rx = right_meta(scene, &format!("{branches} branches"), rx, cy);
                let shown = truncate_end(measurer, text, ui_tm.size, false, (rx - pop.x - 40.0).max(20.0));
                scene.text(pop.x + 40.0, cy - ui_tm.line_height * 0.5, shown, pal.fg2, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
            }
            BranchMapRow::Branch { id, name, head, running, prompt, turns, time } => {
                let row = Rect::new(pop.x + 6.0, y, pop.w - 12.0, row_h);
                let hit_id = format!("tree:checkout:{id}");
                let motion = scene.motion(&hit_id);
                if *head {
                    scene.fill_rect(row, pal.sel, R_CHIP);
                } else if motion.hover > 0.0 {
                    scene.fill_rect(row, pal.hover.faded(motion.hover), R_CHIP);
                }
                scene.mark_hit_styled(&hit_id);
                let line_col = if *head { pal.accent } else { pal.line2 };
                scene.line(trunk_x, cy, branch_x, cy, line_col, 1.5);
                if *head {
                    scene.fill_rect(Rect::new(branch_x - 3.5, cy - 3.5, 7.0, 7.0), pal.accent, 3.5);
                } else {
                    scene.fill_rect(Rect::new(branch_x - 3.5, cy - 3.5, 7.0, 7.0), pal.bg1, 3.5);
                    scene.stroke_rect(Rect::new(branch_x - 3.5, cy - 3.5, 7.0, 7.0), pal.fg3, 1.3, 3.5, false);
                }
                let mut rx = right_meta(scene, time, rx, cy);
                rx = right_meta(scene, turns, rx, cy);
                if *running {
                    let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
                    scene.spinner(rx - 5.0, cy, 4.5, pal.accent, phase);
                    rx -= 18.0;
                }
                if *head {
                    let hw = measurer.measure_width("HEAD", mono_meta.size, true) + 10.0;
                    let hr = Rect::new(rx - hw, cy - 9.0, hw, 18.0);
                    scene.fill_rect(hr, pal.accent.faded(0.14), 4.0);
                    scene.text(hr.x + 5.0, cy - mono_meta.line_height * 0.5, "HEAD", pal.accent, mono_meta.size, mono_meta.line_height, true, FontWeight::Medium, false, None);
                    rx = hr.x - 8.0;
                }
                let nx = pop.x + 50.0;
                let name_w = measurer
                    .measure_weighted(name, mono_tm.size, true, if *head { FontWeight::Medium } else { FontWeight::Regular })
                    .min((rx - nx) * 0.6);
                let shown = truncate_end(measurer, name, mono_tm.size, true, name_w.max(20.0));
                scene.text(nx, cy - mono_tm.line_height * 0.5, shown, if *head { pal.fg1 } else { pal.fg2 }, mono_tm.size, mono_tm.line_height, true, if *head { FontWeight::Medium } else { FontWeight::Regular }, false, None);
                let px = nx + name_w + 10.0;
                if rx - px > 30.0 && !prompt.is_empty() {
                    let p = truncate_end(measurer, prompt, ui_tm.size, false, rx - px);
                    scene.text(px, cy - ui_tm.line_height * 0.5, p, pal.fg3, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
                }
                hit(scene, row, "tree:checkout", id.as_str());
            }
        }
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

const TABS: [(&str, &str); 4] = [("details", "Details"), ("trail", "Trail"), ("changes", "Changes"), ("team", "Team")];

#[allow(clippy::too_many_arguments)]
fn render_tabs(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    mode: &RightStageMode,
    head: Rect,
    left: f32,
    right: f32,
    changes: usize,
    members: usize,
) {
    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::mono_meta();
    let cy = head.y + head.h * 0.5 - 0.5;
    let active = mode.tab();
    let mut x = left - 8.0;
    for (id, label) in TABS {
        let count = match id {
            "changes" if changes > 0 => Some(changes.to_string()),
            "team" if members > 0 => Some(members.to_string()),
            _ => None,
        };
        let on = active == Some(id);
        let weight = if on { FontWeight::Medium } else { FontWeight::Regular };
        let lw = measurer.measure_weighted(label, ui_tm.size, false, weight);
        let cw = count.as_ref().map_or(0.0, |c| 5.0 + measurer.measure_width(c, meta_tm.size, true));
        let tab = Rect::new(x, cy - 13.0, lw + cw + 20.0, 26.0);
        if tab.right() > right {
            break;
        }
        let hit_id = format!("inspector:tab:{id}");
        let motion = scene.motion(&hit_id);
        if on {
            scene.fill_rect(tab, pal.sel, R_CHIP);
        } else if motion.hover > 0.0 {
            scene.fill_rect(tab, pal.hover.faded(motion.hover), R_CHIP);
        }
        scene.mark_hit_styled(&hit_id);
        scene.text(tab.x + 10.0, cy - ui_tm.line_height * 0.5, label, if on { pal.fg1 } else { pal.fg2 }, ui_tm.size, ui_tm.line_height, false, weight, false, None);
        if let Some(c) = &count {
            scene.text(tab.x + 10.0 + lw + 5.0, cy - meta_tm.line_height * 0.5, c.as_str(), pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
        }
        hit(scene, tab, "inspector:tab", id);
        x = tab.right() + 2.0;
    }
}

fn render_trail_body(scene: &mut SceneBuilder, pal: &Palette2026, measurer: &dyn TextMeasurer, rows: &[TrailRow], body: Rect) {
    let ui_tm = TypeRole::Ui.metrics();
    let mono_meta = TypeRole::mono_meta();
    let row_h = 30.0;
    let mut y = body.y + 10.0;
    if rows.is_empty() {
        scene.text(body.x + 16.0, y + 6.0, "No turns yet", pal.fg3, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
        return;
    }
    let base_x = body.x + 22.0;
    for (i, row) in rows.iter().enumerate() {
        if y > body.bottom() {
            break;
        }
        let r = Rect::new(body.x + 8.0, y, body.w - 16.0, row_h);
        let cy = y + row_h * 0.5;
        let nx = base_x + row.depth as f32 * 16.0;
        let action = if row.on_path {
            Some(("turn:scroll_to", row.turn_node_id.to_string()))
        } else {
            row.branches.first().map(|(id, _, _)| ("tree:checkout", id.clone()))
        };
        let hit_id = action.as_ref().map(|(a, p)| format!("{a}:{p}"));
        if let Some(id) = &hit_id {
            let motion = scene.motion(id);
            if motion.hover > 0.0 {
                scene.fill_rect(r, pal.hover.faded(motion.hover), R_CHIP);
            }
            scene.mark_hit_styled(id);
        }
        // Rail to the next row of the same depth or deeper.
        if rows.get(i + 1).is_some_and(|next| next.depth >= row.depth) {
            scene.fill_rect(Rect::new(nx - 0.75, cy + 5.0, 1.5, row_h - 10.0), if row.on_path { pal.line3 } else { pal.line2 }, 0.5);
        }
        let col = if row.head { pal.accent } else if row.on_path { pal.fg1 } else { pal.fg3 };
        if row.fork {
            let d = vf_gpui::scene::PathData::new()
                .move_to(nx, cy - 4.5)
                .line_to(nx + 4.5, cy)
                .line_to(nx, cy + 4.5)
                .line_to(nx - 4.5, cy)
                .close();
            scene.path(&d, col, None);
        } else if row.on_path {
            scene.fill_rect(Rect::new(nx - 3.5, cy - 3.5, 7.0, 7.0), col, 3.5);
        } else {
            scene.fill_rect(Rect::new(nx - 3.5, cy - 3.5, 7.0, 7.0), pal.bg1, 3.5);
            scene.stroke_rect(Rect::new(nx - 3.5, cy - 3.5, 7.0, 7.0), col, 1.2, 3.5, false);
        }
        // Right: branch chips, then the step count.
        let mut rx = r.right() - 6.0;
        if row.steps > 1 {
            let st = format!("{} steps", row.steps);
            let sw = measurer.measure_width(&st, mono_meta.size, true);
            scene.text(rx - sw, cy - mono_meta.line_height * 0.5, &st, pal.fg3, mono_meta.size, mono_meta.line_height, true, FontWeight::Regular, false, None);
            rx -= sw + 8.0;
        }
        for (_, name, active) in row.branches.iter().rev() {
            let label = if *active { format!("{name} HEAD") } else { name.clone() };
            let w = measurer.measure_width(&label, mono_meta.size, true) + 10.0;
            if rx - w < nx + 80.0 {
                break;
            }
            let chip = Rect::new(rx - w, cy - 9.0, w, 18.0);
            scene.fill_rect(chip, if *active { pal.accent.faded(0.14) } else { pal.sel }, 4.0);
            scene.text(chip.x + 5.0, cy - mono_meta.line_height * 0.5, &label, if *active { pal.accent } else { pal.fg2 }, mono_meta.size, mono_meta.line_height, true, FontWeight::Regular, false, None);
            rx = chip.x - 6.0;
        }
        let tx = nx + 12.0;
        let tw = (rx - tx - 6.0).max(20.0);
        let text = truncate_end(measurer, &row.summary, ui_tm.size, false, tw);
        scene.text(tx, cy - ui_tm.line_height * 0.5, text, if row.on_path { pal.fg1 } else { pal.fg2 }, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
        if let Some((a, p)) = action {
            hit(scene, r, a, p);
        }
        y += row_h;
    }
}

fn render_team_body(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    members: &[crate::stream::BentoAgentCard],
    body: Rect,
) {
    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::mono_meta();
    let mut y = body.y + 10.0;
    if members.is_empty() {
        scene.text(body.x + 16.0, y + 6.0, "No team in this session", pal.fg3, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
        let label = "Start a team";
        let w = 22.0 + 20.0 + measurer.measure_width(label, ui_tm.size, false);
        let b = Rect::new(body.x + 16.0, y + 36.0, w, 28.0);
        let motion = scene.motion("team:open_create");
        scene.fill_rect(b, if motion.hover > 0.0 { pal.hover } else { pal.raised }, R_CHIP);
        scene.stroke_rect(b, pal.line2, 1.0, R_CHIP, false);
        scene.mark_hit_styled("team:open_create");
        scene.icon(IconId::Team, Rect::new(b.x + 10.0, b.y + 6.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
        scene.text(b.x + 32.0, b.y + 5.0, label, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
        hit(scene, b, "team:open_create", "");
        return;
    }
    for m in members {
        let r = Rect::new(body.x + 8.0, y, body.w - 16.0, 48.0);
        let hit_id = format!("team:peek:{}", m.session_uid);
        let motion = scene.motion(&hit_id);
        if m.selected {
            scene.fill_rect(r, pal.sel, R_CHIP);
        } else if motion.hover > 0.0 {
            scene.fill_rect(r, pal.hover.faded(motion.hover), R_CHIP);
        }
        scene.mark_hit_styled(&hit_id);
        let cy = r.y + 16.0;
        let dot = if m.needs_approval { pal.amber_dot } else if m.running { pal.accent } else { pal.fg3 };
        scene.fill_rect(Rect::new(r.x + 10.0, cy - 3.5, 7.0, 7.0), dot, 3.5);
        let mut x = r.x + 26.0;
        scene.text(x, cy - ui_tm.line_height * 0.5, &m.name, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Medium, false, None);
        x += measurer.measure_weighted(&m.name, ui_tm.size, false, FontWeight::Medium) + 8.0;
        if m.is_lead {
            let w = measurer.measure_width("lead", meta_tm.size, true) + 10.0;
            let chip = Rect::new(x, cy - 9.0, w, 18.0);
            scene.fill_rect(chip, pal.sel, 4.0);
            scene.text(chip.x + 5.0, cy - meta_tm.line_height * 0.5, "lead", pal.fg2, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
        }
        let tw = measurer.measure_width(&m.tokens_label, meta_tm.size, true);
        scene.text(r.right() - 10.0 - tw, cy - meta_tm.line_height * 0.5, &m.tokens_label, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
        // Second line: what the member does, and its context gauge.
        let ly = r.y + 32.0;
        let gauge = Rect::new(r.right() - 70.0, ly - 1.5, 60.0, 3.0);
        scene.fill_rect(gauge, pal.line, 1.5);
        scene.fill_rect(Rect::new(gauge.x, gauge.y, gauge.w * m.context_fraction, gauge.h), if m.context_fraction > m.handoff_fraction { pal.amber } else { pal.fg3 }, 1.5);
        let act = truncate_end(measurer, &m.action_text, ui_tm.size, false, (gauge.x - 12.0 - (r.x + 26.0)).max(20.0));
        scene.text(r.x + 26.0, ly - ui_tm.line_height * 0.5, act, pal.fg2, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
        hit(scene, r, "team:peek", m.session_uid.as_str());
        y += 52.0;
    }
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
