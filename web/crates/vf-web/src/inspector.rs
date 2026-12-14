use std::collections::{BTreeMap, BTreeSet};

use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, HitHoverStyle, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;

use crate::syntax::{highlight_line, lang_from_path, syntax_color};
use crate::tokens::{
    INSPECTOR_MAX_W, Palette2026, R_CARD, R_CHIP, RectExt, TOPBAR_H, TypeRole, truncate_end,
};
use crate::ui::{Keycaps, block_hits, hit, hit_styled, hit_with_tooltip};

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
    pub binary: bool,
    pub truncated: bool,
    pub has_revert: bool,
    pub preview_lines: Vec<DiffPreviewLine>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiffPreviewLine {
    pub line_no: Option<usize>,
    pub sign: char,
    pub text: String,
    pub is_hunk_sep: bool,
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

/// Shared diff-drawer and Member Peek interaction state passed into `render_right_stage`.
#[derive(Clone, Debug, Default)]
pub struct InspectorDiffViewState<'a> {
    pub expanded_diffs: Option<&'a BTreeSet<String>>,
    pub collapsed_diffs: Option<&'a BTreeSet<String>>,
    pub full_diffs: Option<&'a BTreeSet<String>>,
    pub diff_scroll_x: Option<&'a BTreeMap<String, f32>>,
    pub hovered_hit_id: Option<&'a str>,
    pub focused_line: Option<(&'a str, usize)>,
    pub flash_line: Option<(&'a str, usize)>,
    pub worktree_active: bool,
    pub has_team: bool,
    pub scroll_y: f32,
    pub narrow: bool,
    pub workspace_busy: bool,
    pub hunk_revertable: Option<&'a BTreeMap<(String, usize), bool>>,
    /// Active revert request: `(path, Some(hunk_idx) | None for file, started_ms)`.
    pub pending_revert: Option<(&'a str, Option<usize>, u64)>,
    /// File whose narrow `···` header action menu is expanded.
    pub file_action_menu: Option<&'a str>,
    /// Review findings placed over the changes.
    pub review: Option<&'a crate::review_card::ReviewOverlay<'a>>,
    pub review_key: Option<crate::review_card::ReviewKey>,
    /// The running review has an id the key can stop.
    pub review_can_cancel: bool,
    pub reduced_motion: bool,
}

/// Options controlling `render_diff_file_card` across Changes drawer, Member Peek, and Work Stream.
#[derive(Clone, Debug, Default)]
pub struct DiffCardRenderOpts<'a> {
    pub is_stream: bool,
    pub expanded: bool,
    pub full_expanded: bool,
    pub narrow: bool,
    pub scroll_x: f32,
    pub hovered_hit_id: Option<&'a str>,
    pub focused_line: Option<(&'a str, usize)>,
    pub flash_line: Option<(&'a str, usize)>,
    pub allow_revert: bool,
    pub workspace_busy: bool,
    pub hunk_revertable: Option<&'a BTreeMap<(String, usize), bool>>,
    pub pending_revert: Option<(&'a str, Option<usize>, u64)>,
    pub file_action_menu_open: bool,
    pub now_ms: u64,
    /// Review findings of the Changes drawer. Their cards show only on an open card.
    pub review: Option<&'a crate::review_card::ReviewOverlay<'a>>,
    /// Top of the drawer content, to report where each finding sits.
    pub review_origin_y: f32,
}

/// Measured scroll bounds emitted by `render_right_stage` for `Changes` and `MemberPeek`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RightStageMetrics {
    pub max_scroll_y: f32,
    pub diff_max_scroll_x: BTreeMap<String, f32>,
    /// Where each review finding sits below the top of the Changes content, in drawing order.
    pub review_tops: Vec<(String, f32)>,
    /// Height of the scrolling Changes content area.
    pub viewport_h: f32,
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
    diff_state: &InspectorDiffViewState<'_>,
) -> RightStageMetrics {
    if matches!(mode, RightStageMode::Closed) || rect.w <= 0.0 || rect.h <= 0.0 {
        return RightStageMetrics::default();
    }

    scene.fill_rect(rect, pal.bg1, 0.0);
    scene.line(rect.x + 0.5, rect.y, rect.x + 0.5, rect.bottom(), pal.line, 1.0);
    block_hits(scene, rect, "inspector:bg");

    // Draggable left edge handle (desktop docked mode only)
    if !diff_state.narrow {
        let edge_rect = Rect::new(rect.x - 3.0, rect.y, 6.0, rect.h);
        scene.push_hit(HitRegion {
            id: "inspector:divider".to_owned(),
            rect: edge_rect,
            cursor: CursorKind::ColResize,
            action: "inspector:resize".to_owned(),
            payload: String::new(),
        });
    }

    // Unified Right Stage Header (`40px` desktop, `44px` narrow)
    let head_h = if diff_state.narrow {
        crate::tokens::TOPBAR_H_NARROW
    } else {
        TOPBAR_H
    };
    let head = Rect::new(rect.x, rect.y, rect.w, head_h);
    scene.line(head.x, head.bottom() - 0.5, head.right(), head.bottom() - 0.5, pal.line, 1.0);

    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::mono_meta();
    let cy = head.y + head.h * 0.5 - 0.5;
    let lx = head.x + 17.0;
    let mut rx = head.right() - 6.0;
    let changes_tab = matches!(mode, RightStageMode::Changes);
    let review_key = diff_state
        .review_key
        .filter(|k| changes_tab && *k != crate::review_card::ReviewKey::Hidden);
    // A drawer under 480 px moves `Apply` and the copy key of a worktree into a 40 px sub-bar.
    let changes_subbar = changes_tab && diff_state.worktree_active && (diff_state.narrow || rect.w < 480.0);
    let draw_key = |scene: &mut SceneBuilder, r: Rect, key: crate::review_card::ReviewKey| {
        crate::review_card::draw_review_key(
            scene,
            pal,
            r,
            key,
            diff_state.review_can_cancel,
            diff_state.hovered_hit_id,
            now_ms,
            diff_state.reduced_motion,
        );
    };

    // Close button `[×]` (`44×44` hit target on narrow, `28×28` on desktop)
    if diff_state.narrow {
        let close_hit = Rect::new(head.right() - 44.0, head.y, 44.0, 44.0);
        let close_vis = Rect::new(close_hit.x + 8.0, close_hit.y + 8.0, 28.0, 28.0);
        let motion = scene.motion("inspector:close");
        if motion.hover > 0.0 {
            scene.fill_rect(close_vis, pal.hover.faded(motion.hover), R_CHIP);
        }
        scene.mark_hit_styled("inspector:close");
        scene.icon(IconId::X, Rect::new(close_vis.x + 6.0, close_vis.y + 6.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
        hit(scene, close_hit, "inspector:close", "");
        rx = close_hit.x - 4.0;
        if let Some(key) = review_key.filter(|_| !changes_subbar) {
            let key_r = Rect::new(rx - 28.0, cy - 14.0, 28.0, 28.0);
            draw_key(scene, key_r, key);
            rx = key_r.x - 4.0;
        }
    } else {
        let close_rect = Rect::new(rx - 28.0, cy - 14.0, 28.0, 28.0);
        draw_icon_btn(scene, pal, close_rect, IconId::X, "inspector:close");
        rx = close_rect.x - 8.0;

        // Maximize button (desktop only)
        let max_rect = Rect::new(rx - 28.0, cy - 14.0, 28.0, 28.0);
        draw_icon_btn(
            scene,
            pal,
            max_rect,
            if maximized { IconId::ChevRight } else { IconId::Maximize },
            "inspector:maximize",
        );
        rx = max_rect.x - 8.0;

        if let Some(key) = review_key {
            let key_r = Rect::new(rx - 28.0, cy - 14.0, 28.0, 28.0);
            draw_key(scene, key_r, key);
            rx = key_r.x - 8.0;
        }

        // Worktree header actions: 28x28 Copy patch icon + 24px Apply primary button (a drawer
        // under 480 px puts them in the 40px sub-bar)
        if changes_tab && diff_state.worktree_active && !changes_subbar {
            rx = draw_apply_header_actions(
                scene,
                pal,
                measurer,
                rx,
                cy,
                "worktree:apply",
                "worktree:copy_patch",
                "",
            );
        }
    }

    render_tabs(
        scene,
        pal,
        measurer,
        mode,
        head,
        lx,
        rx,
        changes.len(),
        team.len(),
        diff_state.has_team || !team.is_empty(),
    );
    let body = Rect::new(rect.x, head.bottom(), rect.w, (rect.bottom() - head.bottom()).max(0.0));
    scene.push_clip(body);
    match mode {
        RightStageMode::Closed | RightStageMode::Map => {}
        RightStageMode::Details => render_details_body(scene, pal, measurer, details, body),
        RightStageMode::Trail => render_trail_body(scene, pal, measurer, trail, body),
        RightStageMode::Team => render_team_body(scene, pal, measurer, team, body),
        RightStageMode::MemberPeek { session_uid } => {
            // A sub-header leads back to the member list and holds Copy patch + Apply + Branch.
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
            let br_rect = Rect::new(sub.right() - 10.0 - 24.0, sy - 12.0, 24.0, 24.0);
            let br_motion = scene.motion("team:branch_member");
            if br_motion.hover > 0.0 {
                scene.fill_rect(br_rect, pal.hover.faded(br_motion.hover), R_CHIP);
            }
            scene.mark_hit_styled("team:branch_member");
            scene.icon(IconId::External, Rect::new(br_rect.x + 4.0, sy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
            hit_with_tooltip(scene, br_rect, "team:branch_member", session_uid.as_str(), "Branch to session", None);

            let sub_rx = draw_apply_header_actions(
                scene,
                pal,
                measurer,
                br_rect.x - 4.0,
                sy,
                "team:apply_patch",
                "team:copy_patch",
                session_uid.as_str(),
            );

            let mut sx = back.right() + 6.0;
            let name = peek.map_or(session_uid.as_str(), |p| p.name.as_str());
            scene.icon(IconId::Agent, Rect::new(sx, sy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
            sx += 22.0;
            let name_max = (sub_rx - sx - 12.0).max(40.0);
            let clipped_name = truncate_end(measurer, name, ui_tm.size, false, name_max);
            scene.text(sx, sy - ui_tm.line_height * 0.5, &clipped_name, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Semibold, false, Some(name_max));
            sx += measurer.measure_weighted(&clipped_name, ui_tm.size, false, FontWeight::Semibold) + 8.0;
            if let Some(badge) = peek.map(|p| p.badge.as_str()).filter(|b| !b.is_empty())
                && sx + 30.0 < sub_rx
            {
                scene.text(sx, sy - meta_tm.line_height * 0.5, badge, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, Some((sub_rx - sx - 4.0).max(20.0)));
            }
            scene.line(sub.x, sub.bottom() - 0.5, sub.right(), sub.bottom() - 0.5, pal.line, 1.0);
            let mut metrics = RightStageMetrics::default();
            if let Some(data) = peek {
                let rest = Rect::new(body.x, sub.bottom(), body.w, (body.h - sub.h).max(0.0));
                metrics = render_member_peek_body(scene, pal, measurer, data, rest, now_ms, diff_state);
            }
            scene.pop_clip();
            let _ = INSPECTOR_MAX_W;
            return metrics;
        }
        RightStageMode::Changes => {
            let changes_body = if changes_subbar {
                let sub = Rect::new(body.x, body.y, body.w, 40.0);
                let sy = sub.y + 20.0;
                let total_add: usize = changes.iter().map(|f| f.added).sum();
                let total_del: usize = changes.iter().map(|f| f.removed).sum();
                let mono_tm = TypeRole::Mono.metrics();
                let mut sx = sub.x + 16.0;
                let add_s = format!("+{total_add}");
                let del_s = format!("−{total_del}");
                scene.text(
                    sx,
                    sy - mono_tm.line_height * 0.5,
                    &add_s,
                    pal.green,
                    mono_tm.size,
                    mono_tm.line_height,
                    true,
                    FontWeight::Regular,
                    false,
                    None,
                );
                sx += measurer.measure_width(&add_s, mono_tm.size, true) + 6.0;
                scene.text(
                    sx,
                    sy - mono_tm.line_height * 0.5,
                    &del_s,
                    pal.red,
                    mono_tm.size,
                    mono_tm.line_height,
                    true,
                    FontWeight::Regular,
                    false,
                    None,
                );
                let actions_x = draw_apply_header_actions(
                    scene,
                    pal,
                    measurer,
                    sub.right() - 10.0,
                    sy,
                    "worktree:apply",
                    "worktree:copy_patch",
                    "",
                );
                if let Some(key) = review_key.filter(|_| diff_state.narrow) {
                    draw_key(scene, Rect::new(actions_x + 2.0 - 28.0, sy - 14.0, 28.0, 28.0), key);
                }
                scene.line(sub.x, sub.bottom() - 0.5, sub.right(), sub.bottom() - 0.5, pal.line, 1.0);
                Rect::new(body.x, sub.bottom(), body.w, (body.h - sub.h).max(0.0))
            } else {
                body
            };
            let start_y = changes_body.y + 16.0 - diff_state.scroll_y;
            let mut y = start_y;
            let card_w = (changes_body.w - 32.0).max(160.0);
            let default_open = changes.len() <= 3;
            let mut diff_max_scroll_x = BTreeMap::new();
            let mut review_tops = Vec::new();
            if let Some(overlay) = diff_state.review.filter(|_| !changes.is_empty()) {
                y = render_general_findings(scene, pal, measurer, overlay, changes_body.x + 16.0, y, card_w, start_y, diff_state, &mut review_tops);
            }
            for file in changes {
                // A file with findings opens in full, so no finding sits on a hidden line.
                let reviewed = diff_state.review.is_some_and(|r| r.file_has_findings(&file.path));
                let expanded = if default_open || reviewed {
                    !diff_state.collapsed_diffs.is_some_and(|s| s.contains(&file.path))
                } else {
                    diff_state.expanded_diffs.is_some_and(|s| s.contains(&file.path))
                };
                let full_expanded = reviewed || diff_state.full_diffs.is_some_and(|s| s.contains(&file.path));
                let scroll_x = diff_state
                    .diff_scroll_x
                    .and_then(|m| m.get(&file.path).copied())
                    .unwrap_or(0.0);
                let opts = DiffCardRenderOpts {
                    is_stream: false,
                    expanded,
                    full_expanded,
                    narrow: diff_state.narrow,
                    scroll_x,
                    hovered_hit_id: diff_state.hovered_hit_id,
                    focused_line: diff_state.focused_line,
                    flash_line: diff_state.flash_line,
                    allow_revert: true,
                    workspace_busy: diff_state.workspace_busy,
                    hunk_revertable: diff_state.hunk_revertable,
                    pending_revert: diff_state.pending_revert,
                    file_action_menu_open: diff_state.file_action_menu == Some(file.path.as_str()),
                    now_ms,
                    review: diff_state.review,
                    review_origin_y: start_y,
                };
                let (next_y, max_x) = render_diff_file_card_measured(scene, pal, measurer, file, changes_body.x + 16.0, y, card_w, &opts, &mut review_tops);
                diff_max_scroll_x.insert(file.path.clone(), max_x);
                y = next_y + 10.0;
            }
            if changes.is_empty() {
                scene.text(changes_body.x + 16.0, changes_body.y + 16.0, "No modified files", pal.fg3, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
            }
            let max_scroll_y = if changes.is_empty() {
                0.0
            } else {
                let content_h = (y - start_y) + 22.0;
                (content_h - changes_body.h).max(0.0)
            };
            scene.pop_clip();
            let _ = INSPECTOR_MAX_W;
            return RightStageMetrics {
                max_scroll_y,
                diff_max_scroll_x,
                review_tops,
                viewport_h: changes_body.h,
            };
        }
        RightStageMode::PluginPanel { .. } => {}
    }
    scene.pop_clip();
    let _ = INSPECTOR_MAX_W;
    RightStageMetrics::default()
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

fn draw_apply_header_actions(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    rx: f32,
    cy: f32,
    apply_action: &str,
    copy_action: &str,
    payload: &str,
) -> f32 {
    let ui_tm = TypeRole::Ui.metrics();
    let white = vf_gpui::theme::Color::rgb(255, 255, 255);
    let apply_w = 10.0 + measurer.measure_weighted("Apply", ui_tm.size, false, FontWeight::Medium) + 10.0;
    let apply_r = Rect::new(rx - apply_w, cy - 12.0, apply_w, 24.0);
    scene.fill_rect(apply_r, pal.accent_bg, R_CHIP);
    scene.text(
        apply_r.x + 10.0,
        cy - ui_tm.line_height * 0.5,
        "Apply",
        white,
        ui_tm.size,
        ui_tm.line_height,
        false,
        FontWeight::Medium,
        false,
        None,
    );
    hit_styled(scene, apply_r, apply_action, payload, HitHoverStyle::Solid { radius: R_CHIP });

    let cp_r = Rect::new(apply_r.x - 6.0 - 28.0, cy - 14.0, 28.0, 28.0);
    let cp_motion = scene.motion(copy_action);
    if cp_motion.hover > 0.0 {
        scene.fill_rect(cp_r, pal.hover.faded(cp_motion.hover), R_CHIP);
    }
    scene.mark_hit_styled(copy_action);
    scene.icon(
        IconId::Copy,
        Rect::new(cp_r.x + 6.0, cp_r.y + 6.0, 16.0, 16.0),
        pal.fg2,
        ICON_STROKE,
    );
    hit_with_tooltip(scene, cp_r, copy_action, payload, "Copy patch", None);
    cp_r.x - 8.0
}

fn render_member_peek_body(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    data: &MemberPeekData,
    body: Rect,
    now_ms: u64,
    diff_state: &InspectorDiffViewState<'_>,
) -> RightStageMetrics {
    let px = body.x + 17.0;
    let pw = (body.w - 33.0).max(180.0);
    let start_y = body.y + 10.0 - diff_state.scroll_y;
    let mut y = start_y;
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

    if let Some(cmd) = &data.bash_cmd {
        let head_h = 34.0;
        let visible_tail = data.bash_tail.len().min(5);
        let tail_h = if visible_tail == 0 {
            0.0
        } else {
            13.0 + (visible_tail as f32) * 20.0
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
            let el_x = card.right() - 10.0 - ew;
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
        } else if data.bash_running {
            let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
            scene.spinner(card.right() - 16.0, ch_cy, 5.0, pal.accent, phase);
        }
        if tail_h > 0.0 {
            let tail_rect = Rect::new(card.x + 1.0, card.y + head_h + 1.0, card.w - 2.0, tail_h);
            scene.fill_rect(tail_rect, pal.well, 0.0);
            scene.line(card.x, card.y + head_h + 1.0, card.right(), card.y + head_h + 1.0, pal.line, 1.0);
            let start = data.bash_tail.len().saturating_sub(5);
            for (idx, line) in data.bash_tail[start..].iter().enumerate() {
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

    let default_open = data.files.len() <= 3;
    let mut diff_max_scroll_x = BTreeMap::new();
    for f in &data.files {
        let expanded = if default_open {
            !diff_state.collapsed_diffs.is_some_and(|s| s.contains(&f.path))
        } else {
            diff_state.expanded_diffs.is_some_and(|s| s.contains(&f.path))
        };
        let full_expanded = diff_state.full_diffs.is_some_and(|s| s.contains(&f.path));
        let scroll_x = diff_state
            .diff_scroll_x
            .and_then(|m| m.get(&f.path).copied())
            .unwrap_or(0.0);
        let opts = DiffCardRenderOpts {
            is_stream: false,
            expanded,
            full_expanded,
            narrow: diff_state.narrow,
            scroll_x,
            hovered_hit_id: diff_state.hovered_hit_id,
            focused_line: diff_state.focused_line,
            flash_line: diff_state.flash_line,
            allow_revert: false,
            workspace_busy: false,
            hunk_revertable: None,
            pending_revert: None,
            file_action_menu_open: false,
            now_ms,
            review: None,
            review_origin_y: 0.0,
        };
        let (next_y, max_x) = render_diff_file_card_measured(scene, pal, measurer, f, px, y, pw, &opts, &mut Vec::new());
        diff_max_scroll_x.insert(f.path.clone(), max_x);
        y = next_y + 10.0;
    }
    let content_h = if y > start_y { (y - start_y) + 16.0 } else { 0.0 };
    RightStageMetrics {
        max_scroll_y: (content_h - body.h).max(0.0),
        diff_max_scroll_x,
        ..Default::default()
    }
}

/// Splits `path` into `(dir_with_slash, filename)`, middle-truncating `dir_with_slash` so the
/// filename is never truncated unless it alone exceeds `max_w`.
fn truncate_diff_path(
    measurer: &dyn TextMeasurer,
    path: &str,
    size: f32,
    max_w: f32,
) -> (String, String) {
    let Some(slash) = path.rfind('/') else {
        return (String::new(), truncate_end(measurer, path, size, true, max_w));
    };
    let dir = &path[..=slash];
    let name = &path[slash + 1..];
    let name_w = measurer.measure_width(name, size, true);
    if name_w >= max_w {
        return (String::new(), truncate_end(measurer, name, size, true, max_w));
    }
    let dir_max = max_w - name_w;
    if measurer.measure_width(dir, size, true) <= dir_max {
        return (dir.to_owned(), name.to_owned());
    }
    let suffix = path[..slash].rfind('/').map_or(dir, |prev| &dir[prev..]);
    let candidate = format!("…{suffix}");
    if measurer.measure_width(&candidate, size, true) <= dir_max {
        return (candidate, name.to_owned());
    }
    let ellipsis = "…/";
    if measurer.measure_width(ellipsis, size, true) <= dir_max {
        return (ellipsis.to_owned(), name.to_owned());
    }
    (String::new(), name.to_owned())
}

/// Unified Diff File Card shared by Changes drawer, Member Peek, and Work Stream (`C1` / `C2`).
#[allow(clippy::too_many_arguments)]
pub fn render_diff_file_card(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    file: &ChangedFileSummary,
    x: f32,
    y: f32,
    w: f32,
    opts: &DiffCardRenderOpts<'_>,
) -> f32 {
    render_diff_file_card_measured(scene, pal, measurer, file, x, y, w, opts, &mut Vec::new()).0
}

/// Cards of the findings that name no file of the changes, above the first file card. Gives the
/// top of the first file card.
#[allow(clippy::too_many_arguments)]
fn render_general_findings(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    overlay: &crate::review_card::ReviewOverlay<'_>,
    x: f32,
    mut y: f32,
    w: f32,
    origin_y: f32,
    diff_state: &InspectorDiffViewState<'_>,
    tops: &mut Vec<(String, f32)>,
) -> f32 {
    for item in &overlay.general {
        let f = item.finding;
        let label = f.path.as_ref().map(|p| match f.line {
            Some(line) => format!("{p}:{line}"),
            None => p.clone(),
        });
        let expanded = overlay.expanded.is_some_and(|e| e.contains(&f.id));
        let layout = crate::review_card::card_layout(measurer, f, w, diff_state.narrow, expanded, label);
        let h = layout.h * item.open;
        tops.push((f.id.clone(), y - origin_y));
        if h >= 1.0 {
            crate::review_card::draw_card(
                scene,
                pal,
                Rect::new(x, y, w, h),
                f,
                &layout,
                overlay.focus == Some(f.id.as_str()),
                diff_state.narrow,
                diff_state.hovered_hit_id,
                true,
            );
        }
        y += (h + 10.0 * item.open).round();
    }
    y
}

#[allow(clippy::too_many_arguments)]
fn render_diff_file_card_measured(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    file: &ChangedFileSummary,
    x: f32,
    y: f32,
    w: f32,
    opts: &DiffCardRenderOpts<'_>,
    review_tops: &mut Vec<(String, f32)>,
) -> (f32, f32) {
    let head_h = if opts.is_stream { 36.0 } else { 34.0 };
    let preview_limit = if !opts.expanded {
        0
    } else if opts.full_expanded {
        usize::MAX
    } else if opts.is_stream {
        6
    } else {
        12
    };
    let shown_count = if file.binary {
        0
    } else {
        file.preview_lines.len().min(preview_limit)
    };
    let visible_lines = &file.preview_lines[..shown_count];
    // Review findings of an open card: file level cards under the head, line cards under their
    // line in the new file. A finding whose line the card does not show is a file level card.
    let review_items: &[crate::review_card::ReviewItem<'_>] = match opts.review {
        Some(r) if !opts.is_stream && opts.expanded => r.file(&file.path),
        _ => &[],
    };
    type PlacedCard = (usize, crate::review_card::CardLayout, f32);
    let mut file_cards: Vec<PlacedCard> = Vec::new();
    let mut line_cards: BTreeMap<usize, Vec<PlacedCard>> = BTreeMap::new();
    for (k, item) in review_items.iter().enumerate() {
        let f = item.finding;
        let row = f.line.and_then(|l| {
            visible_lines
                .iter()
                .position(|v| !v.is_hunk_sep && v.sign != '-' && v.line_no == Some(l as usize))
        });
        let folded = opts.review.and_then(|r| r.collapsed).is_some_and(|c| c.contains(&f.id));
        let full_text = opts.review.and_then(|r| r.expanded).is_some_and(|e| e.contains(&f.id));
        let layout = crate::review_card::card_layout(measurer, f, (w - 2.0).max(0.0), opts.narrow, full_text, None);
        let h = if folded && row.is_some() { 0.0 } else { (layout.h * item.open).round() };
        match row {
            Some(r) => line_cards.entry(r).or_default().push((k, layout, h)),
            None => file_cards.push((k, layout, h)),
        }
    }
    let cards_h: f32 = file_cards.iter().chain(line_cards.values().flatten()).map(|c| c.2).sum();
    let body_h = if visible_lines.is_empty() && file_cards.is_empty() {
        0.0
    } else {
        let rows_h: f32 = visible_lines
            .iter()
            .map(|l| if l.is_hunk_sep { 12.0 } else { 20.0 })
            .sum();
        8.0 + rows_h + cards_h
    };
    let remaining_lines = if !file.binary && opts.expanded {
        file.preview_lines.len().saturating_sub(shown_count)
    } else {
        0
    };
    let foot_h = if remaining_lines > 0 { 26.0 } else { 0.0 };
    let card = Rect::new(x, y, w, head_h + body_h + foot_h);
    scene.fill_rect(card, pal.bg1, R_CARD);

    let cy = card.y + head_h * 0.5;
    let mono_tm = TypeRole::Mono.metrics();
    let meta_tm = TypeRole::mono_meta();

    // Left: 11px chevron, 12px mono status letter, 12px mono path (dir fg3 + name fg1)
    let chev = if body_h > 0.0 {
        IconId::ChevDown
    } else {
        IconId::ChevRight
    };
    scene.icon(chev, Rect::new(card.x + 10.0, cy - 5.5, 11.0, 11.0), pal.fg3, ICON_STROKE);
    let status_col = match file.status_char {
        'A' | 'U' => pal.green,
        'D' => pal.red,
        _ => pal.fg2,
    };
    scene.text(
        card.x + 26.0,
        cy - mono_tm.line_height * 0.5,
        file.status_char.to_string(),
        status_col,
        mono_tm.size,
        mono_tm.line_height,
        true,
        FontWeight::Medium,
        false,
        None,
    );

    // Right stats & reserved action slot (`22px` for collapsed narrow `···`, `46px` otherwise)
    let can_revert_file = opts.allow_revert && file.has_revert;
    let slot_w = if opts.narrow && (opts.is_stream || !opts.file_action_menu_open) {
        22.0
    } else if can_revert_file || !opts.narrow {
        46.0
    } else {
        22.0
    };
    let mut rx = card.right() - 8.0 - slot_w - 6.0;
    if file.binary {
        let bw = measurer.measure_width("binary", mono_tm.size, true);
        scene.text(
            rx - bw,
            cy - mono_tm.line_height * 0.5,
            "binary",
            pal.fg3,
            mono_tm.size,
            mono_tm.line_height,
            true,
            FontWeight::Regular,
            false,
            None,
        );
        rx -= bw + 8.0;
    } else if file.truncated && file.preview_lines.is_empty() {
        let lw = measurer.measure_width("large", mono_tm.size, true);
        scene.text(
            rx - lw,
            cy - mono_tm.line_height * 0.5,
            "large",
            pal.fg3,
            mono_tm.size,
            mono_tm.line_height,
            true,
            FontWeight::Regular,
            false,
            None,
        );
        rx -= lw + 8.0;
    } else {
        let add_s = format!("+{}", file.added);
        let del_s = format!("−{}", file.removed);
        if file.removed > 0 {
            let dw = measurer.measure_width(&del_s, mono_tm.size, true);
            scene.text(
                rx - dw,
                cy - mono_tm.line_height * 0.5,
                &del_s,
                pal.red,
                mono_tm.size,
                mono_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                None,
            );
            rx -= dw + 5.0;
        }
        if file.added > 0 {
            let aw = measurer.measure_width(&add_s, mono_tm.size, true);
            scene.text(
                rx - aw,
                cy - mono_tm.line_height * 0.5,
                &add_s,
                pal.green,
                mono_tm.size,
                mono_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                None,
            );
            rx -= aw + 8.0;
        }
    }

    if let Some(r) = opts.review.filter(|_| !opts.is_stream) {
        rx = crate::review_card::draw_file_count(scene, pal, measurer, r.file(&file.path), rx, cy);
    }

    let path_x = card.x + 42.0;
    let path_max_w = (rx - path_x).max(36.0);
    let (dir_part, name_part) = truncate_diff_path(measurer, &file.path, mono_tm.size, path_max_w);
    let mut tx = path_x;
    if !dir_part.is_empty() {
        scene.text(
            tx,
            cy - mono_tm.line_height * 0.5,
            &dir_part,
            pal.fg3,
            mono_tm.size,
            mono_tm.line_height,
            true,
            FontWeight::Regular,
            false,
            None,
        );
        tx += measurer.measure_width(&dir_part, mono_tm.size, true);
    }
    scene.text(
        tx,
        cy - mono_tm.line_height * 0.5,
        &name_part,
        pal.fg1,
        mono_tm.size,
        mono_tm.line_height,
        true,
        FontWeight::Regular,
        false,
        Some((rx - tx).max(20.0)),
    );

    // Header click target (pushed before action-slot buttons)
    let head_r = Rect::new(card.x, card.y, card.w, head_h);
    let head_action = if opts.is_stream {
        "topbar:changes"
    } else {
        "diff:toggle_file"
    };
    let head_id = format!("{head_action}:{}", file.path);
    scene.mark_hit_styled(&head_id);
    hit(scene, head_r, head_action, &file.path);

    // Reserved 2x22 action slot: `@` mention + optional `Undo` revert (follows backend `can_revert`)
    let slot_rx = card.right() - 8.0;
    let mention_id = format!("diff:mention_file:{}", file.path);
    let revert_id = format!("diff:revert_file:{}", file.path);
    let menu_id = format!("diff:file_menu:{}", file.path);
    let file_pending_started = opts
        .pending_revert
        .and_then(|(p, h, started)| (p == file.path && h.is_none()).then_some(started));
    let header_hovered = opts.hovered_hit_id.is_some_and(|id| {
        id == head_id || id == mention_id || id == revert_id || id == menu_id
    }) || scene.motion(&head_id).hover > 0.0
        || scene.motion(&mention_id).hover > 0.0
        || scene.motion(&revert_id).hover > 0.0;
    let file_revert_hovered = can_revert_file
        && !opts.workspace_busy
        && file_pending_started.is_none()
        && (opts.hovered_hit_id == Some(revert_id.as_str())
            || scene.motion(&revert_id).hover > 0.0);

    if opts.narrow && !opts.is_stream && can_revert_file && !opts.file_action_menu_open {
        let menu_r = Rect::new(slot_rx - 22.0, cy - 11.0, 22.0, 22.0);
        let mm = scene.motion(&menu_id);
        if mm.hover > 0.0 {
            scene.fill_rect(menu_r, pal.hover.faded(mm.hover), R_CHIP);
        }
        scene.icon(
            IconId::More,
            Rect::new(menu_r.x + 4.0, cy - 7.0, 14.0, 14.0),
            pal.fg2,
            ICON_STROKE,
        );
        scene.mark_hit_styled(&menu_id);
        hit(scene, menu_r, "diff:file_menu", &file.path);
    } else if !(opts.is_stream && opts.narrow) {
        // On narrow viewports, a non-revertable file has only `@`, so show it directly without a 1-item `···` menu.
        let show_actions = header_hovered
            || opts.file_action_menu_open
            || file_pending_started.is_some()
            || (opts.narrow && !opts.is_stream && !can_revert_file);
        let revert_r = Rect::new(slot_rx - 22.0, cy - 11.0, 22.0, 22.0);
        let mention_x = if can_revert_file {
            revert_r.x - 2.0 - 22.0
        } else {
            slot_rx - 22.0
        };
        let mention_r = Rect::new(mention_x, cy - 11.0, 22.0, 22.0);
        if show_actions {
            let mm = scene.motion(&mention_id);
            if mm.hover > 0.0 {
                scene.fill_rect(mention_r, pal.hover.faded(mm.hover), R_CHIP);
            }
            scene.icon(
                IconId::At,
                Rect::new(mention_r.x + 4.0, cy - 7.0, 14.0, 14.0),
                pal.fg2,
                ICON_STROKE,
            );
        }
        scene.mark_hit_styled(&mention_id);
        hit_with_tooltip(scene, mention_r, "diff:mention_file", &file.path, "Mention file", Some("@"));

        if can_revert_file {
            if let Some(started_ms) = file_pending_started {
                if opts.now_ms.saturating_sub(started_ms) >= 150 {
                    let phase = ((opts.now_ms as f32 / 900.0) * 360.0) % 360.0;
                    scene.spinner(revert_r.x + 11.0, cy, 5.0, pal.accent, phase);
                } else {
                    scene.icon(
                        IconId::Undo,
                        Rect::new(revert_r.x + 4.0, cy - 7.0, 14.0, 14.0),
                        pal.fg2.faded(0.4),
                        ICON_STROKE,
                    );
                }
            } else if opts.workspace_busy {
                if show_actions {
                    scene.icon(
                        IconId::Undo,
                        Rect::new(revert_r.x + 4.0, cy - 7.0, 14.0, 14.0),
                        pal.fg2.faded(0.4),
                        ICON_STROKE,
                    );
                }
                crate::ui::inert_with_tooltip(scene, revert_r, &revert_id, &revert_id, "Running");
            } else {
                if show_actions {
                    let rm = scene.motion(&revert_id);
                    if rm.hover > 0.0 || file_revert_hovered {
                        scene.fill_rect(revert_r, pal.hover.faded(rm.hover.max(if file_revert_hovered { 1.0 } else { 0.0 })), R_CHIP);
                    }
                    scene.icon(
                        IconId::Undo,
                        Rect::new(revert_r.x + 4.0, cy - 7.0, 14.0, 14.0),
                        if file_revert_hovered { pal.fg1 } else { pal.fg2 },
                        ICON_STROKE,
                    );
                }
                scene.mark_hit_styled(&revert_id);
                hit_with_tooltip(scene, revert_r, "diff:revert_file", &file.path, "Revert file", Some("z"));
            }
        }
    }

    let mut max_scroll_x = 0.0_f32;
    let mut footer_range_bar = false;
    if body_h > 0.0 {
        let code_rect = Rect::new(card.x + 1.0, card.y + head_h, card.w - 2.0, body_h);
        if foot_h == 0.0 {
            let inner_r = (R_CARD - 1.0).max(0.0);
            scene.fill_rect(Rect::new(code_rect.x, code_rect.y, code_rect.w, (code_rect.h - 1.0).max(0.0)), pal.well, inner_r);
            scene.fill_rect(Rect::new(code_rect.x, code_rect.y, code_rect.w, inner_r.min(code_rect.h)), pal.well, 0.0);
        } else {
            scene.fill_rect(code_rect, pal.well, 0.0);
        }
        scene.line(card.x, card.y + head_h, card.right(), card.y + head_h, pal.line, 1.0);
        let lang = lang_from_path(&file.path);
        scene.push_clip(code_rect);

        let num_col_w = 40.0;
        let sign_col_w = 14.0;
        let code_x = card.x + 1.0 + num_col_w + sign_col_w;
        let code_clip = Rect::new(
            code_x,
            code_rect.y,
            (code_rect.right() - code_x).max(0.0),
            code_rect.h,
        );

        let mut ly = card.y + head_h + 4.0;
        // Finding cards draw after the rows, over the fade at the right edge of the code.
        let mut pending_cards: Vec<(Rect, usize, &crate::review_card::CardLayout, bool)> = Vec::new();
        for (k, layout, h) in &file_cards {
            if let Some(item) = review_items.get(*k) {
                review_tops.push((item.finding.id.clone(), ly - opts.review_origin_y));
                if *h >= 1.0 {
                    pending_cards.push((Rect::new(code_rect.x, ly, code_rect.w, *h), *k, layout, false));
                }
            }
            ly += h;
        }
        let mut cur_hunk_idx = 0usize;
        // `(hunk_idx, first_y, last_bottom, any_line_hovered_or_focused)`
        let mut hunk_spans: Vec<(usize, f32, f32, bool)> = Vec::new();
        for (idx, line) in visible_lines.iter().enumerate() {
            if line.is_hunk_sep {
                let sep_w = measurer.measure_width("⋯", meta_tm.size, true);
                scene.text(
                    code_rect.x + (code_rect.w - sep_w) * 0.5,
                    ly - 2.0,
                    "⋯",
                    pal.fg3,
                    meta_tm.size,
                    16.0,
                    true,
                    FontWeight::Regular,
                    false,
                    None,
                );
                ly += 12.0;
                cur_hunk_idx += 1;
                continue;
            }
            let row_h = if foot_h == 0.0 && idx + 1 == visible_lines.len() {
                19.0
            } else {
                20.0
            };
            let row_r = Rect::new(code_rect.x, ly, code_rect.w, row_h);
            let line_hit_id = format!("diff:line:{}:{idx}", file.path);
            let hunk_pending = opts
                .pending_revert
                .is_some_and(|(p, h, _)| p == file.path && (h.is_none() || h == Some(cur_hunk_idx)));
            let is_hovered = !opts.is_stream
                && !hunk_pending
                && (opts.hovered_hit_id == Some(line_hit_id.as_str())
                    || scene.motion(&line_hit_id).hover > 0.0);
            let is_focused = !opts.is_stream && !hunk_pending && opts.focused_line == Some((file.path.as_str(), idx));
            let is_flashing = !opts.is_stream
                && line
                    .line_no
                    .is_some_and(|no| opts.flash_line == Some((file.path.as_str(), no)));

            if let Some(last) = hunk_spans.last_mut().filter(|s| s.0 == cur_hunk_idx) {
                last.2 = ly + row_h;
                last.3 |= is_hovered || is_focused;
            } else {
                hunk_spans.push((cur_hunk_idx, ly, ly + row_h, is_hovered || is_focused));
            }

            if line.sign == '+' {
                scene.fill_rect(row_r, pal.add_bg, 0.0);
            } else if line.sign == '-' {
                scene.fill_rect(row_r, pal.del_bg, 0.0);
            }
            if is_hovered || is_focused {
                scene.fill_rect(row_r, pal.hover, 0.0);
            }

            if (is_hovered || is_focused || is_flashing) && line.line_no.is_some() {
                let at_col = if is_flashing { pal.accent } else { pal.fg2 };
                scene.icon(
                    IconId::At,
                    Rect::new(card.x + num_col_w - 16.0, ly + 4.0, 12.0, 12.0),
                    at_col,
                    ICON_STROKE,
                );
            } else if let Some(no) = line.line_no {
                let ns = format!("{no}");
                let nw = measurer.measure_width(&ns, meta_tm.size, true);
                scene.text(
                    card.x + num_col_w - 4.0 - nw,
                    ly + 2.0,
                    &ns,
                    pal.fg3,
                    meta_tm.size,
                    meta_tm.line_height,
                    true,
                    FontWeight::Regular,
                    false,
                    None,
                );
            }
            if line.sign != ' ' {
                let sc = if line.sign == '+' { pal.green } else { pal.red };
                scene.text(
                    card.x + 1.0 + num_col_w + 3.0,
                    ly,
                    line.sign.to_string(),
                    sc,
                    mono_tm.size,
                    mono_tm.line_height,
                    true,
                    FontWeight::Regular,
                    false,
                    None,
                );
            }
            scene.push_clip(code_clip);
            let mut tx = code_x - opts.scroll_x;
            for span in highlight_line(lang, &line.text) {
                let seg = line.text.get(span.start..span.end).unwrap_or("");
                if !seg.is_empty() {
                    scene.text(
                        tx,
                        ly,
                        seg,
                        syntax_color(span.kind, pal),
                        mono_tm.size,
                        mono_tm.line_height,
                        true,
                        FontWeight::Regular,
                        false,
                        None,
                    );
                    tx += measurer.measure_width(seg, mono_tm.size, true);
                }
            }
            let line_w = tx - (code_x - opts.scroll_x);
            max_scroll_x = max_scroll_x.max((line_w + 16.0 - code_clip.w).max(0.0));
            scene.pop_clip();

            if hunk_pending {
                // Dim pending hunk rows to 40% visual contrast and suppress all hits.
                scene.fill_rect(row_r, pal.well.faded(0.6), 0.0);
            } else if !opts.is_stream
                && let Some(no) = line.line_no
            {
                scene.mark_hit_styled(&line_hit_id);
                if opts.narrow {
                    scene.push_hit(HitRegion {
                        id: line_hit_id,
                        rect: row_r,
                        cursor: CursorKind::Pointer,
                        action: "diff:focus_line".to_owned(),
                        payload: format!("{}:{idx}", file.path),
                    });
                    if is_focused {
                        let gutter_r = Rect::new(code_rect.x, ly, num_col_w, row_h);
                        hit(scene, gutter_r, "diff:mention_line", format!("{}:{no}", file.path));
                    }
                } else {
                    scene.push_hit(HitRegion {
                        id: line_hit_id,
                        rect: row_r,
                        cursor: CursorKind::Pointer,
                        action: "diff:mention_line".to_owned(),
                        payload: format!("{}:{no}", file.path),
                    });
                }
            }
            let row_top = ly;
            ly += 20.0;
            if let Some(cards) = line_cards.get(&idx) {
                let dots: Vec<&vf_harness_proto::review::ReviewFinding> = cards
                    .iter()
                    .filter_map(|c| review_items.get(c.0))
                    .map(|i| i.finding)
                    .filter(|f| f.status != vf_harness_proto::review::ReviewFindingStatus::Dismissed)
                    .collect();
                crate::review_card::draw_gutter_dot(scene, pal, code_rect.x, row_top, row_h, &dots);
                for (k, layout, h) in cards {
                    if let Some(item) = review_items.get(*k) {
                        review_tops.push((item.finding.id.clone(), row_top - opts.review_origin_y));
                        if *h >= 1.0 {
                            pending_cards.push((Rect::new(code_rect.x, ly, code_rect.w, *h), *k, layout, is_focused));
                        }
                    }
                    ly += h;
                }
            }
        }
        scene.gradient_fill(
            Rect::new(code_rect.right() - 28.0, code_rect.y, 28.0, code_rect.h),
            pal.well.faded(0.0),
            pal.well,
        );

        // 2px `accent` range bar for hovered file-level revert button (inset above bottom-left corner radius)
        if file_revert_hovered {
            let bar_h = if foot_h > 0.0 {
                footer_range_bar = true;
                code_rect.h
            } else {
                (code_rect.h - (R_CARD - 2.0)).max(1.0)
            };
            scene.fill_rect(Rect::new(code_rect.x, code_rect.y, 2.0, bar_h), pal.accent, 0.0);
        }

        // Per-hunk revert button (pushed after line hits so it wins over line click)
        let last_visible_hunk_continues = foot_h > 0.0
            && file
                .preview_lines
                .get(shown_count)
                .is_some_and(|next| !next.is_hunk_sep);
        let last_visible_hunk_idx = hunk_spans.last().map(|s| s.0);
        if opts.allow_revert && !file.binary {
            for &(hunk_idx, first_y, last_bottom, hunk_active) in &hunk_spans {
                let can_revert_hunk = opts
                    .hunk_revertable
                    .is_some_and(|m| m.get(&(file.path.clone(), hunk_idx)).copied().unwrap_or(false));
                if !can_revert_hunk {
                    continue;
                }
                let hunk_btn_id = format!("diff:revert_hunk:{}:{hunk_idx}", file.path);
                let hunk_btn_r = Rect::new(code_rect.right() - 8.0 - 20.0, first_y, 20.0, 20.0);
                let hunk_pending_started = opts.pending_revert.and_then(|(p, h, started)| {
                    (p == file.path && h == Some(hunk_idx)).then_some(started)
                });
                let btn_hovered = opts.hovered_hit_id == Some(hunk_btn_id.as_str())
                    || scene.motion(&hunk_btn_id).hover > 0.0;
                let show_btn = hunk_active || btn_hovered || hunk_pending_started.is_some();

                if btn_hovered && !opts.workspace_busy && hunk_pending_started.is_none() {
                    let extends_footer = last_visible_hunk_continues
                        && last_visible_hunk_idx == Some(hunk_idx);
                    let bar_bottom = if extends_footer {
                        footer_range_bar = true;
                        code_rect.bottom()
                    } else if foot_h == 0.0 && last_visible_hunk_idx == Some(hunk_idx) {
                        last_bottom.min(code_rect.bottom() - (R_CARD - 2.0))
                    } else {
                        last_bottom
                    };
                    scene.fill_rect(
                        Rect::new(code_rect.x, first_y, 2.0, (bar_bottom - first_y).max(1.0)),
                        pal.accent,
                        0.0,
                    );
                }

                if show_btn {
                    if let Some(started_ms) = hunk_pending_started {
                        scene.fill_rect(hunk_btn_r, pal.raised, 5.0);
                        scene.stroke_rect(hunk_btn_r, pal.line2, 1.0, 5.0, false);
                        if opts.now_ms.saturating_sub(started_ms) >= 150 {
                            let phase = ((opts.now_ms as f32 / 900.0) * 360.0) % 360.0;
                            scene.spinner(hunk_btn_r.x + 10.0, hunk_btn_r.y + 10.0, 4.5, pal.accent, phase);
                        } else {
                            scene.icon(
                                IconId::Undo,
                                Rect::new(hunk_btn_r.x + 4.0, hunk_btn_r.y + 4.0, 12.0, 12.0),
                                pal.fg2.faded(0.4),
                                ICON_STROKE,
                            );
                        }
                    } else if opts.workspace_busy {
                        scene.fill_rect(hunk_btn_r, pal.raised.faded(0.4), 5.0);
                        scene.stroke_rect(hunk_btn_r, pal.line2.faded(0.4), 1.0, 5.0, false);
                        scene.icon(
                            IconId::Undo,
                            Rect::new(hunk_btn_r.x + 4.0, hunk_btn_r.y + 4.0, 12.0, 12.0),
                            pal.fg2.faded(0.4),
                            ICON_STROKE,
                        );
                        crate::ui::inert_with_tooltip(scene, hunk_btn_r, &hunk_btn_id, &hunk_btn_id, "Running");
                    } else {
                        scene.fill_rect(hunk_btn_r, pal.raised, 5.0);
                        let bm = scene.motion(&hunk_btn_id);
                        if bm.hover > 0.0 || btn_hovered {
                            scene.fill_rect(
                                hunk_btn_r,
                                pal.hover.faded(bm.hover.max(if btn_hovered { 1.0 } else { 0.0 })),
                                5.0,
                            );
                        }
                        scene.stroke_rect(hunk_btn_r, pal.line2, 1.0, 5.0, false);
                        scene.icon(
                            IconId::Undo,
                            Rect::new(hunk_btn_r.x + 4.0, hunk_btn_r.y + 4.0, 12.0, 12.0),
                            if btn_hovered { pal.fg1 } else { pal.fg2 },
                            ICON_STROKE,
                        );
                        scene.mark_hit_styled(&hunk_btn_id);
                        hit_with_tooltip(
                            scene,
                            hunk_btn_r,
                            "diff:revert_hunk",
                            format!("{}:{hunk_idx}", file.path),
                            "Revert hunk",
                            Some("z"),
                        );
                    }
                }
            }
        }
        for (rect, k, layout, line_focused) in pending_cards {
            if let Some(item) = review_items.get(k) {
                let focused = opts.review.and_then(|r| r.focus) == Some(item.finding.id.as_str());
                crate::review_card::draw_card(
                    scene,
                    pal,
                    rect,
                    item.finding,
                    layout,
                    focused || (opts.narrow && line_focused),
                    opts.narrow,
                    opts.hovered_hit_id,
                    false,
                );
            }
        }
        scene.pop_clip();
    }

    if foot_h > 0.0 {
        let fy = card.y + head_h + body_h;
        let foot_r = Rect::new(card.x + 1.0, fy, card.w - 2.0, foot_h - 1.0);
        let inner_r = (R_CARD - 1.0).max(0.0);
        scene.fill_rect(foot_r, pal.well, inner_r);
        scene.fill_rect(Rect::new(foot_r.x, foot_r.y, foot_r.w, inner_r.min(foot_r.h)), pal.well, 0.0);
        if footer_range_bar {
            let bar_h = (foot_r.h - (R_CARD - 2.0)).max(1.0);
            scene.fill_rect(Rect::new(foot_r.x, foot_r.y, 2.0, bar_h), pal.accent, 0.0);
        }
        scene.icon(
            IconId::ChevDown,
            Rect::new(card.x + 44.0, fy + 7.0, 12.0, 12.0),
            pal.fg3,
            ICON_STROKE,
        );
        let ml = format!("+{remaining_lines} lines");
        scene.text(
            card.x + 62.0,
            fy + 4.0,
            &ml,
            pal.fg3,
            12.0,
            18.0,
            true,
            FontWeight::Regular,
            false,
            None,
        );
        hit(scene, foot_r, "diff:expand", &file.path);
    }

    scene.stroke_rect(card, pal.line, 1.0, R_CARD, false);
    (card.bottom(), max_scroll_x)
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
    has_team: bool,
) {
    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::mono_meta();
    let cy = head.y + head.h * 0.5 - 0.5;
    let active = mode.tab();
    let tabs: Vec<(&str, &str)> = TABS
        .iter()
        .copied()
        .filter(|(id, _)| *id != "team" || has_team)
        .collect();
    let avail = (right - (left - 8.0)).max(0.0);

    let total_width = |show_counts: bool, pad: f32| -> f32 {
        tabs.iter()
            .enumerate()
            .map(|(i, (id, label))| {
                let on = active == Some(*id);
                let weight = if on { FontWeight::Medium } else { FontWeight::Regular };
                let lw = measurer.measure_weighted(label, ui_tm.size, false, weight);
                let cw = if show_counts {
                    match *id {
                        "changes" if changes > 0 => 5.0 + measurer.measure_width(&changes.to_string(), meta_tm.size, true),
                        "team" if members > 0 => 5.0 + measurer.measure_width(&members.to_string(), meta_tm.size, true),
                        _ => 0.0,
                    }
                } else {
                    0.0
                };
                lw + cw + pad * 2.0 + if i + 1 < tabs.len() { 2.0 } else { 0.0 }
            })
            .sum()
    };

    let (show_counts, pad) = if total_width(true, 10.0) <= avail {
        (true, 10.0)
    } else if total_width(false, 10.0) <= avail {
        (false, 10.0)
    } else {
        (false, 6.0)
    };

    let mut x = left - 8.0;
    for (id, label) in tabs {
        let count = if show_counts {
            match id {
                "changes" if changes > 0 => Some(changes.to_string()),
                "team" if members > 0 => Some(members.to_string()),
                _ => None,
            }
        } else {
            None
        };
        let on = active == Some(id);
        let weight = if on { FontWeight::Medium } else { FontWeight::Regular };
        let lw = measurer.measure_weighted(label, ui_tm.size, false, weight);
        let cw = count.as_ref().map_or(0.0, |c| 5.0 + measurer.measure_width(c, meta_tm.size, true));
        let tab = Rect::new(x, cy - 13.0, lw + cw + pad * 2.0, 26.0);
        let hit_id = format!("inspector:tab:{id}");
        let motion = scene.motion(&hit_id);
        if on {
            scene.fill_rect(tab, pal.sel, R_CHIP);
        } else if motion.hover > 0.0 {
            scene.fill_rect(tab, pal.hover.faded(motion.hover), R_CHIP);
        }
        scene.mark_hit_styled(&hit_id);
        scene.text(tab.x + pad, cy - ui_tm.line_height * 0.5, label, if on { pal.fg1 } else { pal.fg2 }, ui_tm.size, ui_tm.line_height, false, weight, false, None);
        if let Some(c) = &count {
            scene.text(tab.x + pad + lw + 5.0, cy - meta_tm.line_height * 0.5, c.as_str(), pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ApplyTargetKind {
    Worktree { session_uid: String },
    TeamMember { team_id: i64, session_uid: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApplyPreflightDialog {
    pub target: ApplyTargetKind,
    pub target_label: String,
    pub result: vf_harness_proto::workspace::ApplyPatchResult,
    pub applying: bool,
    pub opened_at_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArchiveWorktreeDialog {
    pub remove_worktree: bool,
    pub running_jobs: usize,
    pub session_uid: String,
    pub expected_meta_rev: u64,
    pub files: Vec<String>,
}

#[allow(clippy::too_many_arguments)]
pub fn render_apply_preflight_dialog(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    dlg: &ApplyPreflightDialog,
    scrim: vf_gpui::theme::Color,
    now_ms: u64,
    vw: f32,
    vh: f32,
    keys: Keycaps,
) {
    scene.set_layer(vf_gpui::scene::LayerId::Overlay);
    scene.fill_rect(Rect::new(0.0, 0.0, vw, vh), scrim, 0.0);
    block_hits(scene, Rect::new(0.0, 0.0, vw, vh), "dialog:surface");

    let ui_tm = TypeRole::Ui.metrics();
    let mono_tm = TypeRole::Mono.metrics();
    let meta_tm = TypeRole::mono_meta();
    let w = 560.0_f32.min((vw - 32.0).max(280.0));
    let shown_files = dlg.result.files.len().min(8);
    let extra_files = dlg.result.files.len().saturating_sub(8);
    let has_err = !dlg.result.conflicts.is_empty() || !dlg.result.message.is_empty();
    let h = 112.0
        + (shown_files as f32) * 24.0
        + if extra_files > 0 { 22.0 } else { 0.0 }
        + if has_err { 28.0 } else { 0.0 };
    let r = Rect::new((vw - w) * 0.5, (vh - h) * 0.5, w, h);
    scene.shadow(r, 12.0, 12.0, 32.0, pal.shadow_float);
    scene.fill_rect(r, pal.raised, 12.0);
    scene.stroke_rect(r, pal.line2, 1.0, 12.0, false);

    let mut y = r.y + 18.0;
    let title = if dlg.target_label.is_empty() {
        "Apply changes".to_owned()
    } else {
        format!("Apply to {}", dlg.target_label)
    };
    scene.text(r.x + 20.0, y, &title, pal.fg1, 15.0, 22.0, false, FontWeight::Semibold, false, Some(w - 40.0));
    y += 30.0;

    for f in dlg.result.files.iter().take(8) {
        let is_conflict = dlg.result.conflicts.contains(f);
        let col = if is_conflict { pal.red } else { pal.fg1 };
        let clipped = truncate_end(measurer, f, mono_tm.size, true, w - 48.0);
        scene.text(r.x + 20.0, y, clipped, col, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
        y += 24.0;
    }
    if extra_files > 0 {
        let more = format!("+{extra_files} more");
        scene.text(r.x + 20.0, y, &more, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
        y += 22.0;
    }

    if has_err {
        let msg = if !dlg.result.message.is_empty() {
            dlg.result.message.clone()
        } else {
            format!("Conflicts in {} files", dlg.result.conflicts.len())
        };
        let clipped = truncate_end(measurer, &msg, ui_tm.size, false, w - 40.0);
        scene.text(r.x + 20.0, y, clipped, pal.red, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
    }

    let by = r.bottom() - 44.0;
    let white = vf_gpui::theme::Color::rgb(255, 255, 255);
    let armed = now_ms.saturating_sub(dlg.opened_at_ms) >= 500;
    let can_apply = !has_err && !dlg.applying && armed;
    let apply_key = keys.chord("Mod+Enter");
    let kbd_w = measurer.measure_width(&apply_key, meta_tm.size, true) + 8.0;
    let apply_lbl_w = measurer.measure_weighted("Apply", ui_tm.size, false, FontWeight::Medium);
    let apply_w = 14.0 + apply_lbl_w + 8.0 + kbd_w + 10.0;
    let apply_r = Rect::new(r.right() - 20.0 - apply_w, by, apply_w, 28.0);
    scene.fill_rect(apply_r, if can_apply { pal.accent_bg } else { pal.accent_bg.faded(0.55) }, R_CHIP);
    scene.text(apply_r.x + 14.0, by + 5.0, "Apply", white, ui_tm.size, ui_tm.line_height, false, FontWeight::Medium, false, None);
    let kr = Rect::new(apply_r.x + 14.0 + apply_lbl_w + 8.0, by + 5.5, kbd_w, 17.0);
    scene.stroke_rect(kr, white.faded(0.32), 1.0, 4.0, false);
    scene.text(kr.x + 4.0, by + 6.0, &apply_key, white.faded(0.85), meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
    if can_apply {
        hit_styled(scene, apply_r, "worktree:apply_confirm", "", HitHoverStyle::Solid { radius: R_CHIP });
    }

    let cancel_w = 14.0 + measurer.measure_width("Cancel", ui_tm.size, false) + 14.0;
    let cancel_r = Rect::new(apply_r.x - 8.0 - cancel_w, by, cancel_w, 28.0);
    scene.stroke_rect(cancel_r, pal.line2, 1.0, R_CHIP, false);
    scene.text(cancel_r.x + 14.0, by + 5.0, "Cancel", pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
    hit(scene, cancel_r, "worktree:apply_cancel", "");
    scene.set_layer(vf_gpui::scene::LayerId::Content);
}

pub fn render_archive_worktree_dialog(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    dlg: &ArchiveWorktreeDialog,
    scrim: vf_gpui::theme::Color,
    vw: f32,
    vh: f32,
) {
    scene.set_layer(vf_gpui::scene::LayerId::Overlay);
    scene.fill_rect(Rect::new(0.0, 0.0, vw, vh), scrim, 0.0);
    block_hits(scene, Rect::new(0.0, 0.0, vw, vh), "dialog:surface");

    let ui_tm = TypeRole::Ui.metrics();
    let mono_tm = TypeRole::Mono.metrics();
    let w = 480.0_f32.min((vw - 32.0).max(280.0));
    let shown = dlg.files.len().min(6);
    let h = 108.0 + (shown as f32) * 22.0 + if dlg.running_jobs > 0 { 24.0 } else { 0.0 };
    let r = Rect::new((vw - w) * 0.5, (vh - h) * 0.5, w, h);
    scene.shadow(r, 12.0, 12.0, 32.0, pal.shadow_float);
    scene.fill_rect(r, pal.raised, 12.0);
    scene.stroke_rect(r, pal.line2, 1.0, 12.0, false);

    let mut y = r.y + 18.0;
    let title = if shown > 0 { "Unapplied worktree changes" }
        else if dlg.remove_worktree { "Remove worktree and archive?" } else { "Archive session?" };
    scene.text(r.x + 20.0, y, title, pal.fg1, 15.0, 22.0, false, FontWeight::Semibold, false, None);
    y += 30.0;
    for f in dlg.files.iter().take(6) {
        let clipped = truncate_end(measurer, f, mono_tm.size, true, w - 40.0);
        scene.text(r.x + 20.0, y, clipped, pal.fg3, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
        y += 22.0;
    }

    if dlg.running_jobs > 0 {
        let action = if dlg.remove_worktree { "Removing the worktree" } else { "Archiving" };
        let message = format!("{action} stops {}.", crate::proc_popover::process_count(dlg.running_jobs));
        scene.text(r.x + 20.0, y, message, pal.fg2, ui_tm.size, ui_tm.line_height,
            false, FontWeight::Regular, false, Some(w - 40.0));
    }

    let by = r.bottom() - 44.0;
    let white = vf_gpui::theme::Color::rgb(255, 255, 255);
    let cancel_w = 16.0 + measurer.measure_weighted("Cancel", ui_tm.size, false, FontWeight::Medium) + 16.0;
    let cancel_r = Rect::new(r.right() - 20.0 - cancel_w, by, cancel_w, 28.0);
    scene.fill_rect(cancel_r, pal.accent_bg, R_CHIP);
    scene.text(cancel_r.x + 16.0, by + 5.0, "Cancel", white, ui_tm.size, ui_tm.line_height, false, FontWeight::Medium, false, None);
    hit_styled(scene, cancel_r, "worktree:archive_cancel", "", HitHoverStyle::Solid { radius: R_CHIP });

    let disc_lbl = if shown > 0 { "Discard and archive" } else { "Archive" };
    let disc_w = 14.0 + measurer.measure_width(disc_lbl, ui_tm.size, false) + 14.0;
    let disc_r = Rect::new(cancel_r.x - 8.0 - disc_w, by, disc_w, 28.0);
    scene.stroke_rect(disc_r, pal.red, 1.0, R_CHIP, false);
    scene.text(disc_r.x + 14.0, by + 5.0, disc_lbl, pal.red, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
    hit(scene, disc_r, "worktree:archive_discard", "");
    scene.set_layer(vf_gpui::scene::LayerId::Content);
}

/// Ring 0 confirmation shown only when the kernel cannot record an undo snapshot for a revert.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IrreversibleRevertDialog {
    pub session_uid: String,
    pub hunk_idx: Option<usize>,
    pub request: vf_harness_proto::workspace::RevertDiffRequest,
    pub opened_at_ms: u64,
    pub hint_until_ms: Option<u64>,
}

#[allow(clippy::too_many_arguments)]
pub fn render_irreversible_revert_dialog(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    dlg: &IrreversibleRevertDialog,
    scrim: vf_gpui::theme::Color,
    now_ms: u64,
    vw: f32,
    vh: f32,
    keys: Keycaps,
) {
    let prev = scene.layer();
    scene.set_layer(vf_gpui::scene::LayerId::Overlay);
    scene.fill_rect(Rect::new(0.0, 0.0, vw, vh), scrim, 0.0);
    block_hits(scene, Rect::new(0.0, 0.0, vw, vh), "dialog:surface");

    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::mono_meta();
    let w = 420.0_f32.min((vw - 32.0).max(280.0));
    let show_hint = dlg.hint_until_ms.is_some_and(|u| now_ms < u);
    let h = if show_hint { 150.0 } else { 130.0 };
    let r = Rect::new((vw - w) * 0.5, (vh - h) * 0.5, w, h);
    scene.shadow(r, 12.0, 12.0, 32.0, pal.shadow_float);
    scene.fill_rect(r, pal.raised, 12.0);
    scene.stroke_rect(r, pal.line2, 1.0, 12.0, false);

    let raw_path = match &dlg.request {
        vf_harness_proto::workspace::RevertDiffRequest::File { path, .. }
        | vf_harness_proto::workspace::RevertDiffRequest::Hunk { path, .. } => path.as_str(),
    };
    let prefix_w = measurer.measure_weighted("Revert ?", 15.0, false, FontWeight::Semibold);
    let path_max_w = (w - 40.0 - prefix_w).max(60.0);
    let (dir, name) = truncate_diff_path(measurer, raw_path, 15.0, path_max_w);
    let title = format!("Revert {dir}{name}?");
    scene.text(
        r.x + 20.0,
        r.y + 18.0,
        &title,
        pal.fg1,
        15.0,
        22.0,
        false,
        FontWeight::Semibold,
        false,
        Some(w - 40.0),
    );
    scene.text(
        r.x + 20.0,
        r.y + 46.0,
        "This cannot be undone.",
        pal.fg2,
        ui_tm.size,
        ui_tm.line_height,
        false,
        FontWeight::Regular,
        false,
        None,
    );

    let by = r.bottom() - if show_hint { 62.0 } else { 44.0 };
    let white = vf_gpui::theme::Color::rgb(255, 255, 255);
    let armed = now_ms.saturating_sub(dlg.opened_at_ms) >= 500;
    let confirm_key = keys.chord("Mod+Enter");
    let kbd_w = measurer.measure_width(&confirm_key, meta_tm.size, true) + 8.0;
    let rev_lbl_w = measurer.measure_weighted("Revert", ui_tm.size, false, FontWeight::Medium);
    let rev_w = 14.0 + rev_lbl_w + 8.0 + kbd_w + 10.0;
    let rev_r = Rect::new(r.right() - 20.0 - rev_w, by, rev_w, 28.0);
    scene.fill_rect(
        rev_r,
        if armed { pal.accent_bg } else { pal.accent_bg.faded(0.55) },
        R_CHIP,
    );
    scene.text(
        rev_r.x + 14.0,
        by + 5.0,
        "Revert",
        white,
        ui_tm.size,
        ui_tm.line_height,
        false,
        FontWeight::Medium,
        false,
        None,
    );
    let kr = Rect::new(rev_r.x + 14.0 + rev_lbl_w + 8.0, by + 5.5, kbd_w, 17.0);
    scene.stroke_rect(kr, white.faded(0.32), 1.0, 4.0, false);
    scene.text(
        kr.x + 4.0,
        by + 6.0,
        &confirm_key,
        white.faded(0.85),
        meta_tm.size,
        meta_tm.line_height,
        true,
        FontWeight::Regular,
        false,
        None,
    );
    if armed {
        hit_styled(
            scene,
            rev_r,
            "diff:revert_confirm_apply",
            "",
            HitHoverStyle::Solid { radius: R_CHIP },
        );
    }

    let cancel_w = 14.0 + measurer.measure_width("Cancel", ui_tm.size, false) + 14.0;
    let cancel_r = Rect::new(rev_r.x - 8.0 - cancel_w, by, cancel_w, 28.0);
    scene.stroke_rect(cancel_r, pal.line2, 1.0, R_CHIP, false);
    scene.text(
        cancel_r.x + 14.0,
        by + 5.0,
        "Cancel",
        pal.fg1,
        ui_tm.size,
        ui_tm.line_height,
        false,
        FontWeight::Regular,
        false,
        None,
    );
    hit(scene, cancel_r, "diff:revert_confirm_cancel", "");

    if show_hint {
        let hint = format!("Press {confirm_key} to confirm");
        let hw = measurer.measure_width(&hint, meta_tm.size, false);
        scene.text(
            r.right() - 20.0 - hw,
            by + 34.0,
            &hint,
            pal.fg2,
            meta_tm.size,
            meta_tm.line_height,
            false,
            FontWeight::Regular,
            false,
            None,
        );
    }

    scene.set_layer(prev);
}
