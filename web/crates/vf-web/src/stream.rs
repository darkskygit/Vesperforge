use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, PathData, SceneBuilder};
use vf_gpui::text::{TextMeasurer, TextRun, wrap_text_runs};
use vf_gpui::theme::Color;

use crate::inspector::ChangedFileSummary;
use crate::syntax::{highlight_line, lang_from_path, syntax_color};
use crate::tokens::{
    PROSE_MAX_W, Palette2026, R_CARD, R_CHIP, R_PILL, RectExt, SPINE_OFFSET_X, SPINE_W,
    STICKY_HEADER_H, TypeRole, single_axis_bounds, truncate_end,
};
use crate::ui::hit;

#[derive(Clone, Debug, PartialEq)]
pub struct BentoAgentCard {
    pub session_uid: String,
    pub name: String,
    pub is_lead: bool,
    pub running: bool,
    pub needs_approval: bool,
    pub action_text: String,
    pub action_mono: bool,
    pub context_fraction: f32,
    pub handoff_fraction: f32,
    pub tokens_label: String,
    pub added: usize,
    pub removed: usize,
    pub selected: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StreamAttachment {
    pub name: String,
    pub dims: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StreamTurn {
    pub node_id: i64,
    pub is_fork: bool,
    pub is_live: bool,
    pub is_error: bool,
    pub is_approval: bool,
    pub recipient: Option<String>,
    pub picked_up: bool,
    pub prompt: String,
    pub attachments: Vec<StreamAttachment>,
    pub sibling_idx: usize,
    pub sibling_total: usize,
    pub steps: Vec<StreamStepRow>,
    pub prose: String,
    pub trailing_prose: String,
    pub show_caret: bool,
    pub caret_alpha: f32,
    pub receipt: Option<String>,
    pub cards: Vec<StreamCard>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum StreamStepRow {
    ThoughtAndReads {
        thought_s: Option<u32>,
        read_count: usize,
        node_id: i64,
        /// Reasoning text and the files read, shown when the row is expanded.
        detail: String,
    },
    Milestone {
        who: String,
        what: String,
        spawned: Vec<String>,
        added: usize,
        removed: usize,
        time: String,
        is_fork: bool,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum StreamCard {
    Diff {
        file: ChangedFileSummary,
        more_lines: usize,
        expanded: bool,
    },
    Command {
        cmd: String,
        passed_label: Option<String>,
        elapsed: String,
        running: bool,
        tail: Vec<String>,
    },
    ErrorRecovery {
        reason: String,
        code: String,
        has_image: bool,
    },
    Approval {
        approval_id: String,
        who: String,
        scope_tags: Vec<String>,
        command: String,
        armed: bool,
    },
}

/// Renders the Team Live Agents Bento Strip (3-column grid) at the top of the work stream.
pub fn render_bento_strip(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    agents: &[BentoAgentCard],
    axis_x: f32,
    y: f32,
    axis_w: f32,
    now_ms: u64,
) -> f32 {
    if agents.is_empty() {
        return y;
    }
    let cols = agents.len().min(3);
    let gap = 8.0;
    let card_w = ((axis_w - gap * ((cols - 1) as f32)) / (cols as f32)).max(120.0);
    let card_h = 82.0;
    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::mono_meta();

    for (idx, ag) in agents.iter().take(3).enumerate() {
        let cx = axis_x + (idx as f32) * (card_w + gap);
        let card = Rect::new(cx, y, card_w, card_h);
        let hit_id = format!("team:peek:{}", ag.session_uid);
        let motion = scene.motion(&hit_id);

        if ag.selected {
            scene.fill_rect(card, pal.bg2, R_CARD);
            scene.stroke_rect(card, pal.line3, 1.0, R_CARD, false);
        } else {
            scene.fill_rect(card, pal.bg1, R_CARD);
            let border = if motion.hover > 0.0 { pal.line2 } else { pal.line };
            scene.stroke_rect(card, border, 1.0, R_CARD, false);
        }
        scene.mark_hit_styled(&hit_id);

        let pad_x = 12.0;
        let inner_w = card_w - pad_x * 2.0;

        // Line 1: icon + name + status
        let l1_y = card.y + 10.0;
        let icon = if ag.is_lead { IconId::Star } else { IconId::Agent };
        scene.icon(icon, Rect::new(card.x + pad_x, l1_y + 1.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
        scene.text(
            card.x + pad_x + 22.0,
            l1_y,
            &ag.name,
            pal.fg1,
            ui_tm.size,
            ui_tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((inner_w - 42.0).max(40.0)),
        );
        if ag.needs_approval {
            scene.fill_rect(
                Rect::new(card.right() - pad_x - 7.0, l1_y + 5.5, 7.0, 7.0),
                pal.amber_dot,
                3.5,
            );
        } else if ag.running {
            let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
            scene.spinner(card.right() - pad_x - 8.5, l1_y + 9.0, 5.0, pal.accent, phase);
        }

        // Line 2: current action
        let l2_y = l1_y + 22.0;
        let l2_color = if ag.needs_approval { pal.amber } else { pal.fg2 };
        let l2_size = if ag.action_mono { 11.5 } else { 12.0 };
        let clipped_act = truncate_end(measurer, &ag.action_text, l2_size, ag.action_mono, inner_w);
        scene.text(
            card.x + pad_x,
            l2_y,
            clipped_act,
            l2_color,
            l2_size,
            18.0,
            ag.action_mono,
            FontWeight::Regular,
            false,
            Some(inner_w),
        );

        // Line 3: 3px context bar + tokens + patch stats
        let l3_y = l2_y + 24.0;
        let mut right_str_w = measurer.measure_width(&ag.tokens_label, meta_tm.size, true);
        let add_s = format!("+{}", ag.added);
        let del_s = format!("−{}", ag.removed);
        let has_patch = ag.added > 0 || ag.removed > 0;
        if has_patch {
            right_str_w += 8.0 + measurer.measure_width(&add_s, meta_tm.size, true) + 6.5 + measurer.measure_width(&del_s, meta_tm.size, true);
        }
        let bar_w = (inner_w - right_str_w - 8.0).max(24.0);
        let bar_r = Rect::new(card.x + pad_x, l3_y + 5.5, bar_w, 3.0);
        scene.fill_rect(bar_r, pal.line2, 1.5);
        let fill_w = (bar_w * ag.context_fraction.clamp(0.0, 1.0)).max(2.0);
        scene.fill_rect(Rect::new(bar_r.x, bar_r.y, fill_w, 3.0), pal.fg2, 1.5);
        let tick_x = bar_r.x + bar_w * ag.handoff_fraction.clamp(0.1, 0.95);
        scene.fill_rect(Rect::new(tick_x, bar_r.y - 2.0, 1.0, 7.0), pal.fg3, 0.5);

        let mut rx = card.right() - pad_x;
        if has_patch {
            let dw = measurer.measure_width(&del_s, meta_tm.size, true);
            scene.text(rx - dw, l3_y - 1.0, &del_s, pal.red, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
            rx -= dw + 6.5;
            let aw = measurer.measure_width(&add_s, meta_tm.size, true);
            scene.text(rx - aw, l3_y - 1.0, &add_s, pal.green, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
            rx -= aw + 8.0;
        }
        let tw = measurer.measure_width(&ag.tokens_label, meta_tm.size, true);
        scene.text(rx - tw, l3_y - 1.0, &ag.tokens_label, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);

        hit(scene, card, "team:peek", &ag.session_uid);
    }

    y + card_h + 18.0
}

/// Renders the 2026 Single-Axis Work Stream with causal spine, prompt blocks, step rows,
/// 8-color inline diffs, command tails, error recovery cards, and approval cards.
/// Returns `(total_content_height, sticky_turn_info)`.
#[allow(clippy::too_many_arguments)]
pub fn render_work_stream(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    stage: Rect,
    scroll_y: f32,
    bento: &[BentoAgentCard],
    turns: &[StreamTurn],
    hovered_turn: Option<i64>,
    turn_menu: Option<i64>,
    expanded_steps: &std::collections::BTreeSet<i64>,
    turn_tops: &mut Vec<(i64, f32)>,
    now_ms: u64,
    narrow: bool,
    bottom_pad: f32,
) -> (f32, Option<(usize, f32, f32)>) {
    turn_tops.clear();
    let (axis_x, axis_w) = single_axis_bounds(stage.x, stage.w, narrow);
    scene.push_clip(stage);

    let mut y = stage.y + 16.0 - scroll_y;
    let start_y = y;

    if !bento.is_empty() {
        y = render_bento_strip(scene, pal, measurer, bento, axis_x, y, axis_w, now_ms);
    }

    let mut sticky_candidate: Option<(usize, f32, f32)> = None;
    struct TurnSpineInfo {
        t_idx: usize,
        top: f32,
        bottom: f32,
        node_cy: f32,
        first_card_top: Option<f32>,
        is_fork: bool,
        is_live: bool,
        is_error: bool,
        is_approval: bool,
    }
    let mut spine_infos: Vec<TurnSpineInfo> = Vec::with_capacity(turns.len());

    for (t_idx, turn) in turns.iter().enumerate() {
        let turn_top = y;
        turn_tops.push((turn.node_id, turn_top - start_y));

        // 1. Prompt block
        let prompt_bottom = render_prompt_block(
            scene,
            pal,
            measurer,
            turn,
            axis_x,
            turn_top,
            axis_w,
            hovered_turn == Some(turn.node_id),
            turn_menu == Some(turn.node_id),
            narrow,
        );
        y = prompt_bottom + 4.0;

        // 2a. Thought & read step rows (before prose)
        for step in &turn.steps {
            if let StreamStepRow::ThoughtAndReads { node_id, detail, .. } = step {
                let expanded = expanded_steps.contains(node_id);
                y = render_step_row(scene, pal, measurer, step, axis_x, y, axis_w, expanded);
                if expanded && !detail.is_empty() {
                    y = render_step_detail(scene, pal, measurer, detail, axis_x + 18.0, y, axis_w.min(PROSE_MAX_W) - 18.0);
                }
            }
        }

        // 3. Prose (with inline code pills; collapse adjacent margins)
        if !turn.prose.is_empty() {
            y = render_prose_block(
                scene,
                pal,
                measurer,
                &turn.prose,
                axis_x,
                y + 4.0,
                axis_w.min(PROSE_MAX_W),
                turn.show_caret && turn.trailing_prose.is_empty(),
                turn.caret_alpha,
            );
        }

        // 2b. Team milestone rows (after prose, matching prototype stream order)
        let mut had_milestones = false;
        let mut first_milestone = true;
        for step in &turn.steps {
            if matches!(step, StreamStepRow::Milestone { .. }) {
                if first_milestone && !turn.prose.is_empty() {
                    y += 8.0;
                    first_milestone = false;
                }
                y = render_step_row(scene, pal, measurer, step, axis_x, y, axis_w, false);
                had_milestones = true;
            }
        }

        // 4. Cards (Diff, Command, ErrorRecovery, Approval)
        let mut first_card_top: Option<f32> = None;
        for (ci, card) in turn.cards.iter().enumerate() {
            y += if ci == 0 && had_milestones { 6.0 } else { 10.0 };
            if first_card_top.is_none() {
                first_card_top = Some(y);
            }
            y = render_stream_card(scene, pal, measurer, card, turn.node_id, axis_x, y, axis_w, now_ms, narrow);
        }

        // 5. Trailing streaming/closing prose after tool/diff cards
        if !turn.trailing_prose.is_empty() {
            y = render_prose_block(
                scene,
                pal,
                measurer,
                &turn.trailing_prose,
                axis_x,
                y + 10.0,
                axis_w.min(PROSE_MAX_W),
                turn.show_caret,
                turn.caret_alpha,
            );
        }

        // 6. Turn receipt (after cards/prose, with 12px gaps between items)
        if let Some(rcpt) = &turn.receipt {
            let meta_tm = TypeRole::mono_meta();
            y += if turn.cards.is_empty() { 8.0 } else { 11.0 };
            let mut rx = axis_x;
            for part in rcpt.split("   ").filter(|s| !s.is_empty()) {
                scene.text(
                    rx,
                    y,
                    part,
                    pal.fg3,
                    meta_tm.size,
                    18.0,
                    true,
                    FontWeight::Regular,
                    false,
                    None,
                );
                rx += measurer.measure_width(part, meta_tm.size, true) + 12.0;
            }
            y += 18.0;
        }

        if had_milestones && turn.cards.is_empty() && turn.receipt.is_none() {
            y -= 2.0;
        }
        let turn_bottom = y;
        spine_infos.push(TurnSpineInfo {
            t_idx,
            top: turn_top,
            bottom: turn_bottom,
            node_cy: turn_top + 22.0,
            first_card_top,
            is_fork: turn.is_fork,
            is_live: turn.is_live,
            is_error: turn.is_error,
            is_approval: turn.is_approval,
        });

        y += crate::layout_row::TURN_GAP_Y;
    }

    // Draw continuous causal spine, turn nodes, and end marks (3.5px visual gap around nodes)
    let spine_x = axis_x - if narrow { 16.0 } else { SPINE_OFFSET_X };
    let node_cx = spine_x + 1.0;
    for (idx, info) in spine_infos.iter().enumerate() {
        let next_node_cy = spine_infos.get(idx + 1).map(|n| n.node_cy);
        let spine_start = info.node_cy + if info.is_fork { 9.0 } else { 8.5 };
        let spine_end = if info.is_error {
            let ey = info.first_card_top.unwrap_or(info.top + 52.0) + 18.0;
            ey - 9.0
        } else if info.is_approval {
            let ey = info.first_card_top.unwrap_or(info.top + 52.0) + 22.0;
            ey - 8.0
        } else if info.is_live {
            let ey = info.bottom - 10.5;
            ey - 8.5
        } else if let Some(ncy) = next_node_cy {
            ncy - 9.0
        } else {
            info.bottom - 4.0
        };
        let spine_h = (spine_end - spine_start).max(0.0);
        if spine_h > 0.0 {
            let spine_col = if (info.is_live || info.is_approval) && !info.is_error {
                pal.accent
            } else {
                pal.line2
            };
            scene.fill_rect(
                Rect::new(spine_x, spine_start, SPINE_W, spine_h),
                spine_col,
                1.0,
            );
        }

        // Turn node (circle or rotated 45deg fork diamond)
        let node_cy = info.node_cy;
        if info.is_fork {
            let r = 5.5;
            let d = PathData::new()
                .move_to(node_cx, node_cy - r)
                .line_to(node_cx + r, node_cy)
                .line_to(node_cx, node_cy + r)
                .line_to(node_cx - r, node_cy)
                .close();
            scene.path(&d, pal.fg1, None);
        } else {
            scene.fill_rect(Rect::new(node_cx - 6.0, node_cy - 6.0, 12.0, 12.0), pal.bg1, 6.0);
            scene.fill_rect(Rect::new(node_cx - 4.5, node_cy - 4.5, 9.0, 9.0), pal.fg1, 4.5);
        }

        // End mark (priority: error > approval > live spinner)
        if info.is_error {
            let ey = info.first_card_top.unwrap_or(info.top + 52.0) + 18.0;
            scene.fill_rect(Rect::new(node_cx - 8.0, ey - 8.0, 16.0, 16.0), pal.bg1, 8.0);
            scene.icon(IconId::X, Rect::new(node_cx - 7.0, ey - 7.0, 14.0, 14.0), pal.red, ICON_STROKE);
        } else if info.is_approval {
            let ey = info.first_card_top.unwrap_or(info.top + 52.0) + 22.0;
            scene.fill_rect(Rect::new(node_cx - 6.0, ey - 6.0, 12.0, 12.0), pal.bg1, 6.0);
            scene.fill_rect(Rect::new(node_cx - 3.5, ey - 3.5, 7.0, 7.0), pal.amber_dot, 3.5);
        } else if info.is_live {
            let ey = info.bottom - 10.5;
            scene.fill_rect(Rect::new(node_cx - 8.0, ey - 8.0, 16.0, 16.0), pal.bg1, 8.0);
            let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
            scene.spinner(node_cx, ey, 5.5, pal.accent, phase);
        }
    }

    // Sticky prompt header check: only stick while this turn still has substantial content below stage.y
    for (idx, info) in spine_infos.iter().enumerate() {
        if info.top < stage.y && info.bottom > stage.y + STICKY_HEADER_H + 64.0 {
            let next_top = spine_infos
                .get(idx + 1)
                .map_or(f32::INFINITY, |n| n.top);
            if next_top > stage.y {
                let push_up = (STICKY_HEADER_H - (next_top - stage.y)).max(0.0);
                sticky_candidate = Some((info.t_idx, info.top, push_up));
            }
        }
    }

    if let Some((t_idx, _, push_up)) = sticky_candidate
        && let Some(turn) = turns.get(t_idx)
    {
        render_sticky_prompt_bar(scene, pal, measurer, turn, stage, axis_x, axis_w, push_up, narrow);
    }

    scene.pop_clip();
    let total_h = (y - start_y) + bottom_pad;
    (total_h, sticky_candidate)
}

#[allow(clippy::too_many_arguments)]
fn render_prompt_block(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    turn: &StreamTurn,
    x: f32,
    y: f32,
    w: f32,
    is_hovered: bool,
    menu_open: bool,
    narrow: bool,
) -> f32 {
    let prompt_tm = TypeRole::Prompt.metrics();
    let pad_l = 14.0;
    let pad_r = if narrow { 16.0 } else { 10.0 };
    let pad_v = 11.0;

    // Right aux cluster width
    let sib_w: f32 = if turn.sibling_total > 1 { 58.0 } else { 0.0 };
    let picked_w: f32 = if turn.picked_up { 82.0 } else { 0.0 };
    let aux_w = sib_w.max(picked_w) + if narrow { 26.0 } else { 0.0 };

    let text_max_w = (w - pad_l - pad_r - aux_w - 12.0).max(120.0);
    let prefix_w = if let Some(rcpt) = &turn.recipient {
        measurer.measure_weighted(rcpt, 13.0, false, FontWeight::Medium) + 18.0
    } else {
        0.0
    };
    let lines = wrap_lines(measurer, &turn.prompt, prompt_tm.size, false, (text_max_w - prefix_w).max(80.0));
    let text_h = (lines.len().max(1) as f32) * prompt_tm.line_height;
    let att_h = if turn.attachments.is_empty() { 0.0 } else { 36.0 };
    let box_h = pad_v * 2.0 + text_h + att_h;
    let card = Rect::new(x, y, w, box_h);

    let hit_id = format!("turn:prompt:{}", turn.node_id);

    scene.fill_rect(card, pal.bg2, R_CARD);
    scene.push_hit(HitRegion {
        id: hit_id,
        rect: card,
        cursor: CursorKind::Default,
        action: "turn:hover".to_owned(),
        payload: turn.node_id.to_string(),
    });

    // Recipient token (`@Everyone` / `@Lead`)
    let mut tx = card.x + pad_l;
    let ty = card.y + pad_v;
    if let Some(rcpt) = &turn.recipient {
        let rw = measurer.measure_weighted(rcpt, 13.0, false, FontWeight::Medium) + 12.0;
        let tok_r = Rect::new(tx, ty + 1.0, rw, 20.0);
        scene.fill_rect(tok_r, pal.sel, 5.0);
        scene.text(
            tok_r.x + 6.0,
            tok_r.y + 1.0,
            rcpt,
            pal.fg1,
            13.0,
            18.0,
            false,
            FontWeight::Medium,
            false,
            None,
        );
        tx += rw + 6.0;
    }

    for (li, line) in lines.iter().enumerate() {
        let lx = if li == 0 { tx } else { card.x + pad_l };
        scene.text(
            lx,
            ty + (li as f32) * prompt_tm.line_height,
            line,
            pal.fg1,
            prompt_tm.size,
            prompt_tm.line_height,
            false,
            FontWeight::Medium,
            false,
            None,
        );
    }

    // Attachments
    if !turn.attachments.is_empty() {
        let mut ax = card.x + pad_l;
        let ay = ty + text_h + 8.0;
        let meta_tm = TypeRole::mono_meta();
        for att in &turn.attachments {
            let nw = measurer.measure_width(&att.name, 13.0, false);
            let dw = measurer.measure_width(&att.dims, meta_tm.size, true);
            let aw = 8.0 + 16.0 + 7.0 + nw + 7.0 + dw + 10.0;
            let ar = Rect::new(ax, ay, aw, 28.0);
            scene.fill_rect(ar, pal.bg1, R_CHIP);
            scene.stroke_rect(ar, pal.line, 1.0, R_CHIP, false);
            scene.icon(IconId::Image, Rect::new(ar.x + 8.0, ar.y + 6.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
            scene.text(ar.x + 31.0, ar.y + 5.0, &att.name, pal.fg1, 13.0, 18.0, false, FontWeight::Regular, false, None);
            scene.text(ar.x + 31.0 + nw + 7.0, ar.y + 6.0, &att.dims, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
            ax += aw + 8.0;
        }
    }

    // Right aux: sibling switcher + hover action cluster (or `···` on narrow) + `Picked up` badge
    let mut rx = card.right() - pad_r;
    if turn.picked_up {
        let bw = 21.5 + measurer.measure_width("Picked up", 11.0, false) + 9.0;
        let br = Rect::new(rx - bw, ty + 1.0, bw, 20.0);
        scene.stroke_rect(br, pal.line, 1.0, R_PILL, false);
        scene.icon(IconId::Check, Rect::new(br.x + 6.5, br.y + 4.0, 12.0, 12.0), pal.fg2, ICON_STROKE);
        scene.text(br.x + 21.5, br.y + 2.0, "Picked up", pal.fg2, 11.0, 16.0, false, FontWeight::Regular, false, None);
        rx = br.x - 6.0;
    }

    if turn.sibling_total > 1 {
        let meta_tm = TypeRole::mono_meta();
        let next_r = Rect::new(rx - 18.0, ty + 3.0, 16.0, 16.0);
        scene.icon(IconId::ChevRight, Rect::new(next_r.x + 2.0, next_r.y + 2.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
        hit(scene, next_r, "branch:next_sibling", turn.node_id.to_string());
        let label = format!("{}/{}", turn.sibling_idx, turn.sibling_total);
        let lw = measurer.measure_width(&label, meta_tm.size, true);
        scene.text(next_r.x - 6.0 - lw, ty + 3.0, &label, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
        let prev_r = Rect::new(next_r.x - 10.0 - lw - 16.0, ty + 3.0, 16.0, 16.0);
        scene.icon(IconId::ChevLeft, Rect::new(prev_r.x + 2.0, prev_r.y + 2.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
        hit(scene, prev_r, "branch:prev_sibling", turn.node_id.to_string());
        rx = prev_r.x - 4.0;
    }

    if narrow {
        let mr = Rect::new(rx - 22.0, ty, 22.0, 22.0);
        scene.icon(IconId::More, Rect::new(mr.x + 4.0, mr.y + 4.0, 14.0, 14.0), pal.fg3, ICON_STROKE);
        hit(scene, mr, "turn:more_menu", turn.node_id.to_string());
        rx = mr.x - 2.0;
    }
    if (narrow && menu_open) || (!narrow && is_hovered) {
        let acts = [
            (IconId::Copy, "turn:copy"),
            (IconId::Undo, "turn:rewind"),
            (IconId::Fork, "turn:fork"),
            (IconId::Pencil, "turn:edit"),
        ];
        for (ic, act) in acts {
            let ar = Rect::new(rx - 22.0, ty, 22.0, 22.0);
            let act_id = format!("{act}:{}", turn.node_id);
            let motion = scene.motion(&act_id);
            scene.fill_rect(ar, pal.hover, 5.0);
            if motion.hover > 0.0 {
                scene.fill_rect(ar, pal.sel.faded(motion.hover), 5.0);
            }
            scene.mark_hit_styled(&act_id);
            scene.icon(ic, Rect::new(ar.x + 4.0, ar.y + 4.0, 14.0, 14.0), pal.fg2, ICON_STROKE);
            hit(scene, ar, act, turn.node_id.to_string());
            rx = ar.x - 2.0;
        }
    }

    card.bottom()
}

#[allow(clippy::too_many_arguments)]
fn render_sticky_prompt_bar(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    turn: &StreamTurn,
    stage: Rect,
    axis_x: f32,
    axis_w: f32,
    push_up: f32,
    narrow: bool,
) {
    let bar = Rect::new(stage.x, stage.y - push_up, stage.w, STICKY_HEADER_H);
    scene.fill_rect(bar, pal.bg1, 0.0);
    scene.line(bar.x, bar.bottom() - 0.5, bar.right(), bar.bottom() - 0.5, pal.line, 1.0);

    let spine_x = axis_x - if narrow { 16.0 } else { SPINE_OFFSET_X } + 1.0;
    let cy = bar.y + bar.h * 0.5;
    if turn.is_fork {
        let r = 5.0;
        let d = PathData::new()
            .move_to(spine_x, cy - r)
            .line_to(spine_x + r, cy)
            .line_to(spine_x, cy + r)
            .line_to(spine_x - r, cy)
            .close();
        scene.path(&d, pal.fg1, None);
    } else {
        scene.fill_rect(Rect::new(spine_x - 4.5, cy - 4.5, 9.0, 9.0), pal.fg1, 4.5);
    }

    let ui_tm = TypeRole::Ui.metrics();
    let clipped = truncate_end(measurer, &turn.prompt, ui_tm.size, false, (axis_w - 80.0).max(80.0));
    scene.text(
        axis_x,
        cy - ui_tm.line_height * 0.5,
        clipped,
        pal.fg1,
        ui_tm.size,
        ui_tm.line_height,
        false,
        FontWeight::Medium,
        false,
        Some((axis_w - 80.0).max(80.0)),
    );
    hit(scene, bar, "turn:scroll_to", turn.node_id.to_string());
}

fn render_step_row(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    step: &StreamStepRow,
    axis_x: f32,
    y: f32,
    axis_w: f32,
    expanded: bool,
) -> f32 {
    let row = Rect::new(axis_x - 8.0, y, axis_w + 16.0, 28.0);
    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::mono_meta();
    let cy = row.y + 14.0;
    let mut lx = axis_x;

    scene.icon(
        if expanded { IconId::ChevDown } else { IconId::ChevRight },
        Rect::new(lx, cy - 6.5, 11.0, 11.0),
        pal.fg3,
        ICON_STROKE,
    );
    lx += 18.0;

    match step {
        StreamStepRow::ThoughtAndReads {
            thought_s,
            read_count,
            node_id,
            ..
        } => {
            if let Some(secs) = thought_s {
                scene.icon(IconId::Spark, Rect::new(lx, cy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
                lx += 22.0;
                let t = format!("Thought {secs}s");
                scene.text(lx, cy - ui_tm.line_height * 0.5, &t, pal.fg2, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
                lx += measurer.measure_width(&t, ui_tm.size, false) + 14.0;
            }
            if *read_count > 0 {
                scene.icon(IconId::File, Rect::new(lx, cy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
                lx += 22.0;
                let r = format!("Read {read_count} files");
                scene.text(lx, cy - ui_tm.line_height * 0.5, &r, pal.fg2, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
            }
            hit(scene, row, "turn:toggle_step", node_id.to_string());
        }
        StreamStepRow::Milestone {
            who,
            what,
            spawned,
            added,
            removed,
            time,
            is_fork,
        } => {
            let ic = if *is_fork { IconId::Fork } else if *added > 0 || *removed > 0 { IconId::Pencil } else { IconId::File };
            scene.icon(ic, Rect::new(lx, cy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
            lx += 22.0;
            scene.text(lx, cy - ui_tm.line_height * 0.5, who, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Medium, false, None);
            lx += measurer.measure_weighted(who, ui_tm.size, false, FontWeight::Medium) + 6.0;
            scene.text(lx, cy - ui_tm.line_height * 0.5, what, pal.fg2, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
            lx += measurer.measure_width(what, ui_tm.size, false) + 7.0;
            for sp in spawned {
                let sw = measurer.measure_width(sp, 12.0, false) + 12.0;
                let sr = Rect::new(lx, cy - 10.0, sw, 20.0);
                scene.fill_rect(sr, pal.sel, 5.0);
                scene.text(sr.x + 6.0, cy - 9.0, sp, pal.fg1, 12.0, 18.0, false, FontWeight::Regular, false, None);
                lx += sw + 6.0;
            }
            if *added > 0 || *removed > 0 {
                let mono_tm = TypeRole::Mono.metrics();
                let a = format!("+{added}");
                let d = format!("−{removed}");
                scene.text(lx, cy - mono_tm.line_height * 0.5, &a, pal.green, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
                lx += measurer.measure_width(&a, mono_tm.size, true) + 6.0;
                scene.text(lx, cy - mono_tm.line_height * 0.5, &d, pal.red, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
            }
            let tw = measurer.measure_width(time, meta_tm.size, true);
            scene.text(axis_x + axis_w - tw, cy - meta_tm.line_height * 0.5, time, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
        }
    }

    row.bottom() + 4.0
}

/// One block of a reply: a wrapped paragraph or a fenced code block.
#[derive(Clone, Debug, PartialEq)]
enum ProseBlock {
    /// Lines of `(text, is_code, x, width)` spans.
    Lines(Vec<Vec<(String, bool, f32, f32)>>),
    Blank,
    Code { lang: String, lines: Vec<String> },
}

const PROSE_CODE_SIZE: f32 = 13.0;
const CODE_BLOCK_LINE_H: f32 = 20.0;
const CODE_BLOCK_PAD: f32 = 10.0;

/// Splits a paragraph into plain and inline code parts. A backtick without a partner stays
/// plain text.
fn inline_parts(para: &str) -> Vec<(&str, bool)> {
    let mut out = Vec::new();
    let mut rest = para;
    while !rest.is_empty() {
        let Some(open) = rest.find('`') else {
            out.push((rest, false));
            break;
        };
        let ticks = rest[open..].len() - rest[open..].trim_start_matches('`').len();
        let fence = &rest[open..open + ticks];
        let after = &rest[open + ticks..];
        match after.find(fence) {
            Some(close) if close > 0 => {
                if open > 0 {
                    out.push((&rest[..open], false));
                }
                out.push((after[..close].trim(), true));
                rest = &after[close + ticks..];
            }
            _ => {
                out.push((&rest[..open + ticks], false));
                rest = after;
            }
        }
    }
    out.retain(|(text, _)| !text.is_empty());
    out
}

/// Lays out a reply into blocks that fit `max_w`. Fenced code keeps its lines and long lines
/// clip inside the block. Paragraphs wrap at spaces and, for text without spaces such as
/// Chinese, between characters.
fn layout_prose(measurer: &dyn TextMeasurer, text: &str, max_w: f32, code_bg: Color) -> Vec<ProseBlock> {
    let tm = TypeRole::Prose.metrics();
    let code_tm = vf_gpui::text::TypeMetrics {
        size: PROSE_CODE_SIZE,
        line_height: 17.0,
        mono: true,
    };
    let mut blocks = Vec::new();
    let mut lines = text.split('\n').peekable();
    while let Some(line) = lines.next() {
        let trimmed = line.trim_start();
        if let Some(info) = trimmed.strip_prefix("```") {
            let mut code = Vec::new();
            for next in lines.by_ref() {
                if next.trim_start().starts_with("```") {
                    break;
                }
                code.push(next.replace('\t', "    "));
            }
            if blocks.last() == Some(&ProseBlock::Blank) {
                blocks.pop();
            }
            blocks.push(ProseBlock::Code {
                lang: info.trim().to_owned(),
                lines: code,
            });
            continue;
        }
        if line.trim().is_empty() {
            // A code block keeps its own margins, so a blank line next to it adds nothing.
            if !matches!(blocks.last(), Some(ProseBlock::Code { .. })) {
                blocks.push(ProseBlock::Blank);
            }
            continue;
        }
        let runs: Vec<TextRun<'_>> = inline_parts(line)
            .into_iter()
            .map(|(part, code)| TextRun {
                text: part,
                metrics: if code { code_tm } else { tm },
                weight: FontWeight::Regular,
                color: Color::rgb(0, 0, 0),
                background: code.then_some(code_bg),
            })
            .collect();
        let wrapped = wrap_text_runs(measurer, &runs, max_w);
        blocks.push(ProseBlock::Lines(
            wrapped
                .into_iter()
                .map(|l| {
                    let mut x = 0.0;
                    l.runs
                        .into_iter()
                        .map(|r| {
                            let span = (r.run.text.to_owned(), r.run.background.is_some(), x, r.width);
                            x += r.width;
                            span
                        })
                        .collect()
                })
                .collect(),
        ));
    }
    blocks
}

thread_local! {
    /// Reply layouts by text, width and measurement revision. Layout measures every break
    /// candidate, so a frame that repaints only a hover reuses the layouts of every reply.
    static PROSE_LAYOUTS: std::cell::RefCell<std::collections::HashMap<(u64, u32, u64), std::rc::Rc<Vec<ProseBlock>>>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

fn cached_prose_layout(measurer: &dyn TextMeasurer, text: &str, max_w: f32, code_bg: Color) -> std::rc::Rc<Vec<ProseBlock>> {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut hasher);
    let key = (hasher.finish(), max_w.to_bits(), measurer.measurement_revision());
    PROSE_LAYOUTS.with(|cache| {
        if let Some(found) = cache.borrow().get(&key) {
            return std::rc::Rc::clone(found);
        }
        let layout = std::rc::Rc::new(layout_prose(measurer, text, max_w, code_bg));
        let mut cache = cache.borrow_mut();
        if cache.len() >= 512 {
            cache.clear();
        }
        cache.insert(key, std::rc::Rc::clone(&layout));
        layout
    })
}

#[allow(clippy::too_many_arguments)]
fn render_prose_block(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    text: &str,
    x: f32,
    mut y: f32,
    max_w: f32,
    show_caret: bool,
    caret_alpha: f32,
) -> f32 {
    let tm = TypeRole::Prose.metrics();
    let mono_tm = TypeRole::Mono.metrics();
    let layout = cached_prose_layout(measurer, text, max_w, pal.bg2);
    let mut last_line_end_x = x;
    let mut last_line_y = y;
    for block in layout.iter() {
        match block {
            ProseBlock::Blank => y += tm.line_height,
            ProseBlock::Lines(lines) => {
                for line in lines {
                    let mut end = x;
                    for (span, code, sx, sw) in line {
                        let cx = x + sx;
                        if *code {
                            scene.fill_rect(Rect::new(cx, y + 4.5, *sw, 17.0), pal.bg2, 4.0);
                            scene.text(cx + 2.0, y + 5.0, span.as_str(), pal.fg1, PROSE_CODE_SIZE, 17.0, true, FontWeight::Regular, false, None);
                        } else {
                            scene.text(cx, y, span.as_str(), pal.fg1, tm.size, tm.line_height, false, FontWeight::Regular, false, None);
                        }
                        end = cx + sw;
                    }
                    last_line_end_x = end;
                    last_line_y = y;
                    y += tm.line_height;
                }
            }
            ProseBlock::Code { lang, lines } => {
                y += 6.0;
                let h = CODE_BLOCK_PAD * 2.0 + (lines.len().max(1) as f32) * CODE_BLOCK_LINE_H;
                let card = Rect::new(x, y, max_w, h);
                scene.fill_rect(card, pal.well, R_CHIP);
                scene.stroke_rect(card, pal.line, 1.0, R_CHIP, false);
                if !lang.is_empty() {
                    let meta_tm = TypeRole::mono_meta();
                    let lw = measurer.measure_width(lang, meta_tm.size, true);
                    scene.text(card.right() - 10.0 - lw, card.y + 4.0, lang.as_str(), pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
                }
                scene.push_clip(card.inset(1.0, 1.0));
                let lang_id = lang_from_path(&format!("x.{lang}"));
                for (idx, line) in lines.iter().enumerate() {
                    let ly = card.y + CODE_BLOCK_PAD + (idx as f32) * CODE_BLOCK_LINE_H;
                    let mut tx = card.x + 12.0;
                    for span in highlight_line(lang_id, line) {
                        let seg = line.get(span.start..span.end).unwrap_or("");
                        if !seg.is_empty() {
                            scene.text(tx, ly, seg, syntax_color(span.kind, pal), mono_tm.size, CODE_BLOCK_LINE_H, true, FontWeight::Regular, false, None);
                            tx += measurer.measure_width(seg, mono_tm.size, true);
                        }
                    }
                }
                scene.pop_clip();
                y = card.bottom() + 6.0;
                last_line_end_x = x;
                last_line_y = card.bottom() - tm.line_height;
            }
        }
    }

    if show_caret {
        scene.fill_rect(
            Rect::new(last_line_end_x + 1.0, last_line_y + 3.5, 2.0, 17.0),
            pal.accent.faded(caret_alpha),
            1.0,
        );
    }
    y
}

fn render_step_detail(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    detail: &str,
    x: f32,
    mut y: f32,
    w: f32,
) -> f32 {
    let tm = TypeRole::Ui.metrics();
    for line in measurer.wrap_lines(detail, w.max(120.0), tm.size, false).iter().take(40) {
        scene.text(x, y, line, pal.fg2, tm.size, tm.line_height, false, FontWeight::Regular, false, None);
        y += tm.line_height;
    }
    y + 6.0
}

#[allow(clippy::too_many_arguments)]
fn render_stream_card(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    card_data: &StreamCard,
    turn_node: i64,
    x: f32,
    y: f32,
    w: f32,
    now_ms: u64,
    narrow: bool,
) -> f32 {
    let mono_tm = TypeRole::Mono.metrics();
    let meta_tm = TypeRole::mono_meta();
    let ui_tm = TypeRole::Ui.metrics();

    match card_data {
        StreamCard::Diff {
            file,
            more_lines,
            expanded,
        } => {
            let head_h = 36.0;
            let body_h = if file.preview_lines.is_empty() {
                0.0
            } else {
                8.0 + (file.preview_lines.len() as f32) * 20.0
            };
            let foot_h = if *more_lines > 0 && !*expanded { 26.0 } else { 0.0 };
            let card = Rect::new(x, y, w, head_h + body_h + foot_h);
            scene.fill_rect(card, pal.bg1, R_CARD);
            scene.stroke_rect(card, pal.line, 1.0, R_CARD, false);

            let cy = card.y + 18.0;
            scene.icon(IconId::Pencil, Rect::new(card.x + 11.0, cy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
            scene.text(card.x + 36.0, cy - mono_tm.line_height * 0.5, &file.path, pal.fg1, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, Some((w - 190.0).max(60.0)));

            // Right header: `+8 −1  Diff ↗  ↺` (hide rollback icon on narrow)
            let mut rx = card.right() - if narrow { 6.0 } else { 4.0 };
            if !narrow {
                let rev_r = Rect::new(rx - 24.0, cy - 12.0, 24.0, 24.0);
                scene.icon(IconId::Undo, Rect::new(rev_r.x + 4.0, cy - 5.5, 14.0, 14.0), pal.fg3, ICON_STROKE);
                hit(scene, rev_r, "diff:revert_file", &file.path);
                rx = rev_r.x - 8.0;
            }

            let diff_lbl_w = measurer.measure_width("Diff", 12.0, false);
            let diff_w = 6.0 + diff_lbl_w + 4.0 + 12.0 + 6.0;
            let diff_r = Rect::new(rx - diff_w, cy - 12.0, diff_w, 24.0);
            scene.text(diff_r.x + 6.0, cy - 8.0, "Diff", pal.fg2, 12.0, 18.0, false, FontWeight::Regular, false, None);
            scene.icon(IconId::External, Rect::new(diff_r.x + 6.0 + diff_lbl_w + 4.0, cy - 5.5, 12.0, 12.0), pal.fg2, ICON_STROKE);
            hit(scene, diff_r, "topbar:changes", &file.path);
            rx = diff_r.x - 8.0;

            if file.removed > 0 {
                let d = format!("−{}", file.removed);
                let dw = measurer.measure_width(&d, mono_tm.size, true);
                scene.text(rx - dw, cy - mono_tm.line_height * 0.5, &d, pal.red, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
                rx -= dw + 5.0;
            }
            if file.added > 0 {
                let a = format!("+{}", file.added);
                let aw = measurer.measure_width(&a, mono_tm.size, true);
                scene.text(rx - aw, cy - mono_tm.line_height * 0.5, &a, pal.green, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
            }

            if body_h > 0.0 {
                let code_r = Rect::new(card.x + 1.0, card.y + head_h, card.w - 2.0, body_h);
                scene.fill_rect(code_r, pal.well, 0.0);
                scene.line(card.x, card.y + head_h, card.right(), card.y + head_h, pal.line, 1.0);
                let lang = lang_from_path(&file.path);
                scene.push_clip(code_r);
                let no_col_w = if narrow { 31.0 } else { 38.0 };
                let sg_col_w = if narrow { 16.0 } else { 20.0 };
                let code_size = if narrow { 11.5 } else { mono_tm.size };
                for (idx, line) in file.preview_lines.iter().enumerate() {
                    let ly = card.y + head_h + 4.0 + (idx as f32) * 20.0;
                    let row_r = Rect::new(code_r.x, ly, code_r.w, 20.0);
                    if line.sign == '+' {
                        scene.fill_rect(row_r, pal.add_bg, 0.0);
                    } else if line.sign == '-' {
                        scene.fill_rect(row_r, pal.del_bg, 0.0);
                    }
                    if let Some(no) = line.line_no {
                        let ns = format!("{no}");
                        let nw = measurer.measure_width(&ns, code_size, true);
                        scene.text(card.x + no_col_w - nw, ly, &ns, pal.fg3, code_size, mono_tm.line_height, true, FontWeight::Regular, false, None);
                    }
                    if line.sign != ' ' {
                        let sc = if line.sign == '+' { pal.green } else { pal.red };
                        let sg_off = if narrow { 4.5 } else { 7.5 };
                        scene.text(card.x + no_col_w + sg_off, ly, line.sign.to_string(), sc, code_size, mono_tm.line_height, true, FontWeight::Regular, false, None);
                    }
                    let mut tx = card.x + no_col_w + sg_col_w;
                    for span in highlight_line(lang, &line.text) {
                        let seg = line.text.get(span.start..span.end).unwrap_or("");
                        if !seg.is_empty() {
                            scene.text(tx, ly, seg, syntax_color(span.kind, pal), code_size, mono_tm.line_height, true, FontWeight::Regular, false, None);
                            tx += measurer.measure_width(seg, code_size, true);
                        }
                    }
                }
                if narrow {
                    scene.gradient_fill(
                        Rect::new(code_r.right() - 28.0, code_r.y, 28.0, code_r.h),
                        pal.bg1.faded(0.0),
                        pal.bg1,
                    );
                }
                scene.pop_clip();
            }

            if foot_h > 0.0 {
                let fy = card.y + head_h + body_h;
                let foot_r = Rect::new(card.x + 1.0, fy, card.w - 2.0, foot_h - 0.5);
                scene.fill_rect(foot_r, pal.well, 0.0);
                let pl = if narrow { 30.0 } else { 38.0 };
                scene.icon(IconId::ChevDown, Rect::new(card.x + pl + 4.0, fy + 7.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
                let ml = format!("{more_lines} more lines");
                scene.text(card.x + pl + 24.0, fy + 4.0, &ml, pal.fg3, 12.0, 18.0, false, FontWeight::Regular, false, None);
                hit(scene, foot_r, "diff:expand", &file.path);
            }

            card.bottom()
        }
        StreamCard::Command {
            cmd,
            passed_label,
            elapsed,
            running,
            tail,
        } => {
            let head_h = 36.0;
            let tail_h = if tail.is_empty() { 0.0 } else { 12.0 + (tail.len() as f32) * 20.0 };
            let card = Rect::new(x, y, w, head_h + tail_h);
            scene.fill_rect(card, pal.bg1, R_CARD);
            scene.stroke_rect(card, pal.line, 1.0, R_CARD, false);

            let cy = card.y + 18.0;
            scene.icon(IconId::Terminal, Rect::new(card.x + 11.0, cy - 8.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
            scene.text(card.x + 36.0, cy - mono_tm.line_height * 0.5, cmd, pal.fg1, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, Some((w - 180.0).max(60.0)));

            let mut rx = card.right() - 11.0;
            scene.icon(IconId::ChevRight, Rect::new(rx - 12.0, cy - 6.0, 12.0, 12.0), pal.fg3, ICON_STROKE);
            rx -= 25.0;
            let ew = measurer.measure_width(elapsed, meta_tm.size, true);
            scene.text(rx - ew, cy - meta_tm.line_height * 0.5, elapsed, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
            rx -= ew + 8.0;
            if let Some(passed) = passed_label {
                let pw = measurer.measure_width(passed, 12.0, false);
                scene.text(rx - pw, cy - 7.5, passed, pal.green, 12.0, 18.0, false, FontWeight::Regular, false, None);
                scene.icon(IconId::Check, Rect::new(rx - pw - 16.0, cy - 5.5, 12.0, 12.0), pal.green, ICON_STROKE);
            } else if *running {
                let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
                scene.spinner(rx - 6.0, cy, 4.5, pal.accent, phase);
            }

            if tail_h > 0.0 {
                let tail_r = Rect::new(card.x + 1.0, card.y + head_h, card.w - 2.0, tail_h - 1.0);
                scene.fill_rect(tail_r, pal.well, 0.0);
                scene.line(card.x, card.y + head_h, card.right(), card.y + head_h, pal.line, 1.0);
                for (idx, line) in tail.iter().take(5).enumerate() {
                    let ly = card.y + head_h + 6.0 + (idx as f32) * 20.0;
                    let clipped = truncate_end(measurer, line, mono_tm.size, true, w - 24.0);
                    scene.text(card.x + 12.0, ly, clipped, pal.fg2, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, Some(w - 24.0));
                }
            }

            card.bottom()
        }
        StreamCard::ErrorRecovery {
            reason,
            code,
            has_image,
        } => {
            let cw = if code.is_empty() { 0.0 } else { measurer.measure_width(code, meta_tm.size, true) + 14.0 };
            let reason_w = (w - 37.0 - 13.0 - cw).max(80.0);
            let reason_lines = measurer.wrap_lines(reason, reason_w, 14.0, false);
            let reason_h = 18.0 * reason_lines.len().max(1) as f32;
            let card = Rect::new(x, y, w, 64.0 + reason_h);
            scene.fill_rect(card, pal.red_bg, R_CARD);
            scene.stroke_rect(card, pal.red_line, 1.0, R_CARD, false);

            let hy = card.y + 8.0;
            scene.icon(IconId::Warning, Rect::new(card.x + 13.0, hy + 3.0, 16.0, 16.0), pal.red, ICON_STROKE);
            for (i, line) in reason_lines.iter().enumerate() {
                scene.text(card.x + 37.0, hy + 2.0 + 18.0 * i as f32, line, pal.fg1, 14.0, 18.0, false, FontWeight::Medium, false, None);
            }
            if !code.is_empty() {
                scene.text(card.right() - cw, hy + 1.5, code, pal.fg3, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
            }

            // Recovery buttons
            let by = hy + reason_h + 14.0;
            let mut bx = card.x + 13.0;
            let sw_label = "Switch model";
            let sw_w = 11.0 + 22.0 + measurer.measure_width(sw_label, ui_tm.size, false) + 28.0;
            let sw_r = Rect::new(bx, by, sw_w, 28.0);
            scene.fill_rect(sw_r, pal.fg1, R_CHIP);
            scene.icon(IconId::Chip, Rect::new(sw_r.x + 11.0, by + 6.0, 16.0, 16.0), pal.bg1, ICON_STROKE);
            scene.text(sw_r.x + 33.0, by + 5.0, sw_label, pal.bg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
            scene.icon(IconId::ChevDown, Rect::new(sw_r.right() - 22.0, by + 8.0, 12.0, 12.0), pal.bg1, ICON_STROKE);
            hit(scene, sw_r, "error:switch_model", "");
            bx = sw_r.right() + 8.0;

            if *has_image {
                let rm_label = "Remove image and retry";
                let rm_w = 11.0 + 22.0 + measurer.measure_width(rm_label, ui_tm.size, false) + 11.0;
                let rm_r = Rect::new(bx, by, rm_w, 28.0);
                scene.fill_rect(rm_r, pal.raised, R_CHIP);
                scene.stroke_rect(rm_r, pal.line2, 1.0, R_CHIP, false);
                scene.icon(IconId::Retry, Rect::new(rm_r.x + 11.0, by + 6.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
                scene.text(rm_r.x + 33.0, by + 5.0, rm_label, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
                hit(scene, rm_r, "error:remove_image_retry", turn_node.to_string());
                bx = rm_r.right() + 8.0;
            }

            let ed_label = "Edit prompt";
            let ed_w = 11.0 + 22.0 + measurer.measure_width(ed_label, ui_tm.size, false) + 11.0;
            let ed_r = Rect::new(bx, by, ed_w, 28.0);
            scene.fill_rect(ed_r, pal.raised, R_CHIP);
            scene.stroke_rect(ed_r, pal.line2, 1.0, R_CHIP, false);
            scene.icon(IconId::Pencil, Rect::new(ed_r.x + 11.0, by + 6.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
            scene.text(ed_r.x + 33.0, by + 5.0, ed_label, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
            hit(scene, ed_r, "error:edit_prompt", turn_node.to_string());

            card.bottom()
        }
        StreamCard::Approval {
            approval_id,
            who,
            scope_tags,
            command,
            armed,
        } => {
            let card = Rect::new(x, y, w, 122.0);
            scene.fill_rect(card, pal.amber_bg, R_CARD);
            scene.stroke_rect(card, pal.amber_line, 1.0, R_CARD, false);

            let hy = card.y + 11.0;
            scene.icon(IconId::Shield, Rect::new(card.x + 13.0, hy + 3.0, 16.0, 16.0), pal.amber, ICON_STROKE);
            let title = format!("{who} wants to run");
            scene.text(card.x + 37.0, hy + 2.0, &title, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Medium, false, None);

            // Scope tags on right
            let mut trx = card.right() - 11.0;
            for tag in scope_tags.iter().rev() {
                let tw = measurer.measure_width(tag, meta_tm.size, true) + 10.0;
                let tr = Rect::new(trx - tw, hy + 2.0, tw, 18.0);
                scene.fill_rect(tr, pal.sel, 4.0);
                scene.text(tr.x + 5.0, hy + 3.0, tag, pal.fg2, meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
                trx = tr.x - 8.0;
            }

            // Command box
            let cmd_box = Rect::new(card.x + 13.0, hy + 30.0, card.w - 26.0, 32.0);
            scene.fill_rect(cmd_box, pal.bg1, R_CHIP);
            scene.stroke_rect(cmd_box, pal.line, 1.0, R_CHIP, false);
            let clipped_cmd = truncate_end(measurer, command, mono_tm.size, true, cmd_box.w - 22.0);
            scene.text(cmd_box.x + 11.0, cmd_box.y + 6.0, clipped_cmd, pal.fg1, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, Some(cmd_box.w - 22.0));

            // Action buttons
            let by = cmd_box.bottom() + 10.0;
            let mut bx = card.x + 13.0;
            let allow_lbl = "Allow once";
            let allow_lbl_w = measurer.measure_weighted(allow_lbl, ui_tm.size, false, FontWeight::Medium);
            let kbd_w = measurer.measure_width("⌘↵", meta_tm.size, true) + 10.0;
            let allow_w = 11.0 + allow_lbl_w + 6.0 + kbd_w + 11.0;
            let allow_r = Rect::new(bx, by, allow_w, 28.0);
            let allow_col = if *armed { pal.accent_bg } else { pal.accent_bg.faded(0.55) };
            scene.fill_rect(allow_r, allow_col, R_CHIP);
            let white = vf_gpui::theme::Color::rgb(255, 255, 255);
            scene.text(allow_r.x + 11.0, by + 5.0, allow_lbl, white, ui_tm.size, ui_tm.line_height, false, FontWeight::Medium, false, None);
            let kbd_r = Rect::new(allow_r.right() - 11.0 - kbd_w, by + 5.0, kbd_w, 18.0);
            scene.stroke_rect(kbd_r, white.faded(0.32), 1.0, 4.0, false);
            scene.text(kbd_r.x + 5.0, by + 6.0, "⌘↵", white.faded(0.85), meta_tm.size, meta_tm.line_height, true, FontWeight::Regular, false, None);
            hit(scene, allow_r, "approval:allow_once", approval_id);
            bx = allow_r.right() + 8.0;

            let deny_w = 22.0 + measurer.measure_width("Deny", ui_tm.size, false);
            let deny_r = Rect::new(bx, by, deny_w, 28.0);
            scene.fill_rect(deny_r, pal.raised, R_CHIP);
            scene.stroke_rect(deny_r, pal.line2, 1.0, R_CHIP, false);
            scene.text(deny_r.x + 11.0, by + 5.0, "Deny", pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
            hit(scene, deny_r, "approval:deny", approval_id);
            bx = deny_r.right() + 8.0;

            let ds_lbl = "Deny and steer";
            let ds_w = 22.0 + measurer.measure_width(ds_lbl, ui_tm.size, false);
            let ds_r = Rect::new(bx, by, ds_w, 28.0);
            scene.fill_rect(ds_r, pal.raised, R_CHIP);
            scene.stroke_rect(ds_r, pal.line2, 1.0, R_CHIP, false);
            scene.text(ds_r.x + 11.0, by + 5.0, ds_lbl, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
            hit(scene, ds_r, "approval:deny_and_steer", approval_id);

            card.bottom()
        }
    }
}

fn wrap_lines(
    measurer: &dyn TextMeasurer,
    text: &str,
    size: f32,
    mono: bool,
    max_w: f32,
) -> Vec<String> {
    let mut out = Vec::new();
    for para in text.split('\n') {
        if para.is_empty() {
            out.push(String::new());
            continue;
        }
        let mut cur = String::new();
        for word in para.split_whitespace() {
            let candidate = if cur.is_empty() {
                word.to_owned()
            } else {
                format!("{cur} {word}")
            };
            if !cur.is_empty() && measurer.measure_width(&candidate, size, mono) > max_w {
                out.push(cur);
                cur = word.to_owned();
            } else {
                cur = candidate;
            }
        }
        if !cur.is_empty() {
            out.push(cur);
        }
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}

#[cfg(test)]
mod prose_tests {
    use super::{ProseBlock, inline_parts, layout_prose};
    use vf_gpui::text::CachedTextMeasurer;
    use vf_gpui::theme::Color;

    #[test]
    fn inline_parts_terminate_on_unpaired_and_fenced_backticks() {
        assert_eq!(inline_parts("`"), vec![("`", false)]);
        assert_eq!(inline_parts("```"), vec![("```", false)]);
        assert_eq!(inline_parts("a `b` c ` d"), vec![("a ", false), ("b", true), (" c `", false), (" d", false)]);
    }

    #[test]
    fn chinese_wraps_inside_the_width_and_fences_become_code_blocks() {
        let measurer = CachedTextMeasurer::new();
        let text = format!("{}\n\n```rust\nfn main() {{}}\n```\n结束 `x` 。", "中".repeat(200));
        let blocks = layout_prose(&measurer, &text, 300.0, Color::rgb(0, 0, 0));
        let Some(ProseBlock::Lines(lines)) = blocks.first() else { panic!("paragraph first") };
        assert!(lines.len() > 5);
        for line in lines {
            let w: f32 = line.iter().map(|span| span.3).sum();
            assert!(w <= 300.5, "line width {w}");
        }
        assert!(blocks.iter().any(|b| matches!(b, ProseBlock::Code { lang, lines } if lang == "rust" && lines == &vec!["fn main() {}".to_owned()])));
    }
}
