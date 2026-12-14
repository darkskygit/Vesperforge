use std::collections::BTreeMap;

use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, PathData, SceneBuilder};
use vf_gpui::text::TextMeasurer;
use vf_gpui::theme::Color;

use crate::app::sessions::{RowEnd, SessionListView};
use crate::state::{ClientState, SessionStatus, SessionSummary};
use crate::tokens::{
    NARROW_BREAKPOINT, Palette2026, R_CHIP, RAIL_ROW_H, RAIL_WIDTH, RectExt, TOPBAR_H, TypeRole,
    format_relative_time, truncate_end,
};
use crate::ui::{Keycaps, block_hits};

/// Auto-collapse predicate (`r2-fable-unified.md` §1.1 & `r2-carbon.md` §1.1):
/// collapses to `0px` when `sessions.len() <= 1 && !has_team && !has_other_active` or `< 900px`.
pub fn should_auto_collapse_rail(
    sessions: &SessionListView,
    has_team: bool,
    current_uid: Option<&str>,
    viewport_w: f32,
) -> bool {
    if viewport_w < NARROW_BREAKPOINT {
        return true;
    }
    // Until the list arrives the rail stays open, so the stage does not jump sideways when the
    // rows load.
    if !sessions.loaded {
        return false;
    }
    if has_team || sessions.rows.len() > 1 {
        return false;
    }
    let has_other_active = sessions.rows.iter().any(|row| {
        Some(row.uid.as_str()) != current_uid
            && matches!(
                row.status,
                SessionStatus::Running | SessionStatus::AsksYou
            )
    });
    !has_other_active
}

/// Renders the `232px` Left Run Rail (or narrow drawer) matching `2026-empty-light.png` / `2026-active-light.png`.
#[allow(clippy::too_many_arguments)]
pub fn render_run_rail(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    sessions: &mut SessionListView,
    state: &ClientState,
    rect: Rect,
    in_empty_state: bool,
    selected_uid_override: Option<&str>,
    preferred_ws: &str,
    now_ms: u64,
    as_drawer: bool,
    keys: Keycaps,
) {
    if rect.w <= 0.0 || rect.h <= 0.0 {
        return;
    }
    if as_drawer {
        scene.shadow(rect, 0.0, 4.0, 24.0, pal.shadow_float);
    }
    scene.fill_rect(rect, pal.bg0, 0.0);
    scene.line(
        rect.right() - 0.5,
        rect.y,
        rect.right() - 0.5,
        rect.bottom(),
        pal.line,
        1.0,
    );
    block_hits(scene, rect, "rail:bg");

    // Top 40px header with `+ New session  ⌘N` (no rail title).
    let head_rect = Rect::new(rect.x, rect.y, rect.w, TOPBAR_H);
    let new_btn = Rect::new(head_rect.x + 6.0, head_rect.y + 6.0, head_rect.w - 12.0, 28.0);
    let new_id = "rail:new_session";
    let new_motion = scene.motion(new_id);
    if in_empty_state {
        scene.fill_rect(new_btn, pal.sel, R_CHIP);
    } else if new_motion.hover > 0.0 {
        scene.fill_rect(new_btn, pal.hover.faded(new_motion.hover), R_CHIP);
    }
    scene.mark_hit_styled(new_id);

    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::mono_meta();
    let icon_rect = Rect::new(new_btn.x + 8.0, new_btn.y + 6.0, 16.0, 16.0);
    scene.icon(IconId::Plus, icon_rect, pal.fg2, ICON_STROKE);
    scene.text(
        new_btn.x + 32.0,
        new_btn.y + (new_btn.h - ui_tm.line_height) * 0.5,
        "New session",
        pal.fg1,
        ui_tm.size,
        ui_tm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some((new_btn.w - 72.0).max(40.0)),
    );
    // `⌘N` kbd badge on right
    let new_key = keys.chord("Mod+N");
    let kbd_w = measurer.measure_width(&new_key, meta_tm.size, true) + 8.0;
    let kbd_rect = Rect::new(
        new_btn.right() - 10.0 - kbd_w,
        new_btn.y + (new_btn.h - 16.0) * 0.5,
        kbd_w,
        16.0,
    );
    scene.stroke_rect(kbd_rect, pal.line, 1.0, 4.0, false);
    scene.text(
        kbd_rect.x + 4.0,
        kbd_rect.y,
        &new_key,
        pal.fg3,
        meta_tm.size,
        meta_tm.line_height,
        true,
        FontWeight::Regular,
        false,
        None,
    );
    scene.push_hit(HitRegion {
        id: new_id.to_owned(),
        rect: new_btn,
        cursor: CursorKind::Pointer,
        action: "sessions:new".to_owned(),
        payload: String::new(),
    });

    // Scrollable session list body
    let list_rect = Rect::new(
        rect.x,
        head_rect.bottom(),
        rect.w,
        (rect.bottom() - head_rect.bottom()).max(0.0),
    );
    sessions.list_rect = list_rect;
    scene.push_clip(list_rect);

    let active_uid = selected_uid_override.or_else(|| state.session.as_ref().map(|s| s.uid.as_str()));
    let max_updated = sessions.rows.iter().map(|r| r.updated_ms.max(0) as u64).max().unwrap_or(0);
    let effective_now = if now_ms < max_updated { max_updated.saturating_add(12_000) } else { now_ms };
    let mut active_rows: Vec<&SessionSummary> = Vec::new();
    let mut workspace_groups: BTreeMap<String, Vec<&SessionSummary>> = BTreeMap::new();

    for uid in &sessions.order {
        let Some(row) = sessions.row(uid) else {
            continue;
        };
        let is_active_group = matches!(
            row.status,
            SessionStatus::Running | SessionStatus::AsksYou
        ) || row.team.is_some();
        if is_active_group {
            active_rows.push(row);
        } else {
            let ws = if row.workspace.trim().is_empty() {
                "workspace".to_owned()
            } else {
                row.workspace.clone()
            };
            workspace_groups.entry(ws).or_default().push(row);
        }
    }
    // Include any rows not yet in `order` (safety fallback)
    for row in &sessions.rows {
        if !sessions.order.contains(&row.uid) {
            let is_active_group = matches!(
                row.status,
                SessionStatus::Running | SessionStatus::AsksYou
            ) || row.team.is_some();
            if is_active_group {
                active_rows.push(row);
            } else {
                let ws = if row.workspace.trim().is_empty() {
                    "workspace".to_owned()
                } else {
                    row.workspace.clone()
                };
                workspace_groups.entry(ws).or_default().push(row);
            }
        }
    }

    let mut y = list_rect.y - sessions.scroll_y;
    let total_start_y = y;
    let mut row_rects: Vec<(String, Rect)> = Vec::new();

    if !active_rows.is_empty() {
        y = draw_group_label(scene, pal, list_rect.x, y, "Active");
        for row in active_rows {
            row_rects.push((row.uid.clone(), Rect::new(list_rect.x + 6.0, y, list_rect.w - 12.0, RAIL_ROW_H)));
            y = draw_rail_row(
                scene,
                pal,
                measurer,
                sessions,
                row,
                list_rect,
                y,
                Some(row.uid.as_str()) == active_uid && !in_empty_state,
                effective_now,
            );
        }
    }

    let mut ordered_ws: Vec<(String, Vec<&SessionSummary>)> = workspace_groups.into_iter().collect();
    ordered_ws.sort_by(|a, b| {
        let a_pref = a.0 == preferred_ws;
        let b_pref = b.0 == preferred_ws;
        b_pref.cmp(&a_pref).then_with(|| a.0.cmp(&b.0))
    });

    for (ws, rows) in ordered_ws {
        y = draw_group_label(scene, pal, list_rect.x, y, &ws);
        for row in rows {
            row_rects.push((row.uid.clone(), Rect::new(list_rect.x + 6.0, y, list_rect.w - 12.0, RAIL_ROW_H)));
            y = draw_rail_row(
                scene,
                pal,
                measurer,
                sessions,
                row,
                list_rect,
                y,
                Some(row.uid.as_str()) == active_uid && !in_empty_state,
                effective_now,
            );
        }
    }

    let content_h = (y - total_start_y) + 16.0;
    sessions.max_scroll_y = (content_h - list_rect.h).max(0.0);
    sessions.scroll_y = sessions.scroll_y.clamp(0.0, sessions.max_scroll_y);

    scene.pop_clip();
    sessions.row_rects = row_rects;

    if let Some(uid) = sessions.menu.clone()
        && let Some((_, row)) = sessions.row_rects.iter().find(|(id, _)| *id == uid)
    {
        render_row_menu(scene, pal, &uid, *row, rect);
    }
}

/// The menu of one session row, below the row or above it near the bottom of the rail.
fn render_row_menu(scene: &mut SceneBuilder, pal: &Palette2026, uid: &str, row: Rect, bounds: Rect) {
    let ui_tm = TypeRole::Ui.metrics();
    let item_h = 30.0;
    let w = 184.0_f32.min(bounds.w - 12.0);
    let h = 8.0 + 4.0 * item_h;
    let x = (row.right() - w).max(bounds.x + 6.0);
    let below = row.bottom() + 2.0;
    let y = if below + h <= bounds.bottom() { below } else { row.y - 2.0 - h };
    let r = Rect::new(x, y, w, h);
    scene.shadow(r, 10.0, 8.0, 24.0, pal.shadow_float);
    scene.fill_rect(r, pal.raised, 10.0);
    scene.stroke_rect(r, pal.line2, 1.0, 10.0, false);
    scene.push_hit(HitRegion {
        id: "sessions:menu_bg".to_owned(),
        rect: r,
        cursor: CursorKind::Default,
        action: "sessions:noop".to_owned(),
        payload: String::new(),
    });
    for (i, (icon, label, action)) in [
        (IconId::Pencil, "Rename", "sessions:rename"),
        (IconId::Copy, "Copy as Markdown", "sessions:copy_md"),
        (IconId::ArrowDown, "Export Markdown", "sessions:export_md"),
        (IconId::Box, "Archive", "sessions:archive"),
    ]
    .into_iter()
    .enumerate()
    {
        let item = Rect::new(r.x + 4.0, r.y + 4.0 + item_h * i as f32, r.w - 8.0, item_h);
        let id = format!("{action}:{uid}");
        let motion = scene.motion(&id);
        if motion.hover > 0.0 {
            scene.fill_rect(item, pal.hover.faded(motion.hover), R_CHIP);
        }
        scene.mark_hit_styled(&id);
        scene.icon(icon, Rect::new(item.x + 8.0, item.y + 7.0, 16.0, 16.0), pal.fg2, ICON_STROKE);
        scene.text(item.x + 32.0, item.y + (item_h - ui_tm.line_height) * 0.5, label, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
        scene.push_hit(HitRegion {
            id,
            rect: item,
            cursor: CursorKind::Pointer,
            action: action.to_owned(),
            payload: uid.to_owned(),
        });
    }
}

fn draw_group_label(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    rail_x: f32,
    y: f32,
    label_text: &str,
) -> f32 {
    let tm = TypeRole::Meta.metrics();
    let top_pad = 14.0;
    let bottom_pad = 4.0;
    scene.text(
        rail_x + 14.0,
        y + top_pad,
        label_text,
        pal.fg3,
        tm.size,
        tm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some(RAIL_WIDTH - 28.0),
    );
    y + top_pad + tm.line_height + bottom_pad
}

#[allow(clippy::too_many_arguments)]
/// Side of the square `···` row menu button.
const RAIL_MORE_W: f32 = 20.0;

fn draw_rail_row(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    sessions: &SessionListView,
    row: &SessionSummary,
    list_rect: Rect,
    y: f32,
    selected: bool,
    now_ms: u64,
) -> f32 {
    let row_rect = Rect::new(list_rect.x + 6.0, y, list_rect.w - 12.0, RAIL_ROW_H);
    if row_rect.bottom() < list_rect.y || row_rect.y > list_rect.bottom() {
        return y + RAIL_ROW_H;
    }
    // The rename field draws the text. The row only draws the field's frame under it.
    if sessions.editing.as_deref() == Some(row.uid.as_str()) {
        let field = Rect::new(row_rect.x + 4.0, row_rect.y + 4.0, row_rect.w - 8.0, row_rect.h - 8.0);
        scene.fill_rect(field, pal.bg1, R_CHIP);
        scene.stroke_rect(field, pal.accent, 1.0, R_CHIP, false);
        scene.stroke_rect(field.inset(-2.0, -2.0), pal.accent.faded(0.22), 2.0, R_CHIP + 2.0, false);
        return y + RAIL_ROW_H;
    }

    let hit_id = format!("sessions:row:{}", row.uid);
    let motion = scene.motion(&hit_id);
    let is_row_hovered =
        motion.hover > 0.0 || sessions.hovered_row.as_deref() == Some(row.uid.as_str());
    if selected {
        scene.fill_rect(row_rect, pal.sel, R_CHIP);
    } else if is_row_hovered {
        let alpha = if motion.hover > 0.0 { motion.hover } else { 1.0 };
        scene.fill_rect(row_rect, pal.hover.faded(alpha), R_CHIP);
    }
    scene.mark_hit_styled(&hit_id);

    let end_kind = match row.status {
        SessionStatus::AsksYou => RowEnd::AsksYou,
        SessionStatus::Running => RowEnd::Running,
        SessionStatus::Failed => RowEnd::Failed,
        SessionStatus::Idle => RowEnd::Time,
    };
    let is_live = matches!(
        row.status,
        SessionStatus::Running | SessionStatus::AsksYou
    ) || row.team.is_some();

    let meta_tm = TypeRole::mono_meta();
    let ui_tm = TypeRole::Ui.metrics();

    // Right-aligned status / time cluster
    let right_x = row_rect.right() - 8.0;
    let mut status_w = 0.0_f32;
    let cy = row_rect.y + row_rect.h * 0.5;
    // The `···` menu button takes the place of the status cluster while the row is hovered, so
    // the two never overlap.
    let show_more = is_row_hovered || sessions.menu.as_deref() == Some(row.uid.as_str());

    if show_more {
        status_w = RAIL_MORE_W + 4.0;
    } else if let Some(team) = &row.team {
        // Team row: amber dot (if waiting) + `2/4` + diamond icon
        let slots = format!("2/{}", team.members.max(1));
        let slots_w = measurer.measure_width(&slots, meta_tm.size, true);
        let icon_w = 9.0;
        let gap = 7.5;
        let mut cursor_x = right_x - icon_w - 2.5;
        draw_team_diamond(scene, Rect::new(cursor_x, cy - 4.5, 9.0, 9.0), pal.accent);
        cursor_x -= gap + slots_w;
        scene.text(
            cursor_x,
            cy - meta_tm.line_height * 0.5,
            &slots,
            pal.fg3,
            meta_tm.size,
            meta_tm.line_height,
            true,
            FontWeight::Regular,
            false,
            None,
        );
        if row.status == SessionStatus::AsksYou {
            cursor_x -= gap + 7.0;
            scene.fill_rect(Rect::new(cursor_x, cy - 3.5, 7.0, 7.0), pal.amber_dot, 3.5);
        }
        status_w = (right_x - cursor_x) + 8.0;
    } else {
        match end_kind {
            RowEnd::Running => {
                let elapsed = format!("{}s", ((now_ms / 1000) % 60).max(1));
                let ew = measurer.measure_width(&elapsed, meta_tm.size, true);
                let tx = right_x - ew;
                scene.text(
                    tx,
                    cy - meta_tm.line_height * 0.5,
                    &elapsed,
                    pal.fg3,
                    meta_tm.size,
                    meta_tm.line_height,
                    true,
                    FontWeight::Regular,
                    false,
                    None,
                );
                let sp_cx = tx - 9.0 - 4.0;
                let phase = ((now_ms as f32 / 900.0) * 360.0) % 360.0;
                scene.spinner(sp_cx, cy, 4.0, pal.accent, phase);
                status_w = (right_x - (sp_cx - 5.0)) + 8.0;
            }
            RowEnd::AsksYou => {
                scene.fill_rect(Rect::new(right_x - 7.0, cy - 3.5, 7.0, 7.0), pal.amber_dot, 3.5);
                status_w = 15.0;
            }
            RowEnd::Failed => {
                let x_rect = Rect::new(right_x - 12.0, cy - 6.0, 12.0, 12.0);
                scene.icon(IconId::X, x_rect, pal.red, ICON_STROKE);
                let rel = format_relative_time(row.updated_ms, now_ms);
                if !rel.is_empty() {
                    let rw = measurer.measure_width(&rel, meta_tm.size, true);
                    scene.text(
                        x_rect.x - 7.0 - rw,
                        cy - meta_tm.line_height * 0.5,
                        &rel,
                        pal.fg3,
                        meta_tm.size,
                        meta_tm.line_height,
                        true,
                        FontWeight::Regular,
                        false,
                        None,
                    );
                    status_w = 12.0 + 5.0 + rw + 8.0;
                } else {
                    status_w = 20.0;
                }
            }
            RowEnd::Unread | RowEnd::Time => {
                let rel = format_relative_time(row.updated_ms, now_ms);
                if !rel.is_empty() {
                    let rw = measurer.measure_width(&rel, meta_tm.size, true);
                    scene.text(
                        right_x - rw,
                        cy - meta_tm.line_height * 0.5,
                        &rel,
                        pal.fg3,
                        meta_tm.size,
                        meta_tm.line_height,
                        true,
                        FontWeight::Regular,
                        false,
                        None,
                    );
                    status_w = rw + 8.0;
                }
            }
        }
    }

    // Left-aligned single-line title (14px from rail left = row_rect.x + 8px)
    let mut title_x = row_rect.x + 8.0;
    if row.isolation == Some(vf_harness_proto::workspace::IsolationKind::Worktree) {
        scene.icon(
            IconId::Branch,
            Rect::new(title_x, cy - 6.0, 12.0, 12.0),
            pal.fg3,
            ICON_STROKE,
        );
        title_x += 16.0;
    }
    let title_max_w = (right_x - status_w - title_x).max(40.0);
    let title = short_session_title(&row.title, &row.uid);
    let clipped = truncate_end(measurer, &title, ui_tm.size, false, title_max_w);
    let fg = if selected || is_live { pal.fg1 } else { pal.fg2 };
    scene.text(
        title_x,
        cy - ui_tm.line_height * 0.5,
        clipped,
        fg,
        ui_tm.size,
        ui_tm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some(title_max_w),
    );

    scene.push_hit(HitRegion {
        id: hit_id,
        rect: row_rect,
        cursor: CursorKind::Pointer,
        action: "sessions:open".to_owned(),
        payload: row.uid.clone(),
    });

    // Pushed after the row so the button is the topmost hit under the pointer.
    if show_more {
        let more_r = Rect::new(right_x + 4.0 - RAIL_MORE_W, cy - RAIL_MORE_W * 0.5, RAIL_MORE_W, RAIL_MORE_W);
        let more_id = format!("sessions:more:{}", row.uid);
        let more_motion = scene.motion(&more_id);
        if more_motion.hover > 0.0 {
            scene.fill_rect(more_r, pal.sel.faded(more_motion.hover), R_CHIP);
        }
        scene.mark_hit_styled(&more_id);
        scene.icon(IconId::More, Rect::new(more_r.x + 3.0, more_r.y + 3.0, 14.0, 14.0), pal.fg2, ICON_STROKE);
        scene.push_hit(HitRegion {
            id: more_id,
            rect: more_r,
            cursor: CursorKind::Pointer,
            action: "sessions:menu".to_owned(),
            payload: row.uid.clone(),
        });
    }
    y + RAIL_ROW_H
}

fn draw_team_diamond(scene: &mut SceneBuilder, rect: Rect, color: Color) {
    let cx = rect.x + rect.w * 0.5;
    let cy = rect.y + rect.h * 0.5;
    let r = rect.w * 0.45;
    let outer = PathData::new()
        .move_to(cx, cy - r)
        .line_to(cx + r, cy)
        .line_to(cx, cy + r)
        .line_to(cx - r, cy)
        .close();
    scene.path(&outer, color, Some(1.3));
    let ir = rect.w * 0.16;
    let inner = PathData::new()
        .move_to(cx, cy - ir)
        .line_to(cx + ir, cy)
        .line_to(cx, cy + ir)
        .line_to(cx - ir, cy)
        .close();
    scene.path(&inner, color, None);
}

/// Returns a short single-line session title (never the full first prompt paragraph).
pub fn short_session_title(title: &str, uid: &str) -> String {
    let first = title
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    if first.is_empty() || first == uid {
        "New session".to_owned()
    } else if first.chars().count() > 48 {
        let prefix: String = first.chars().take(47).collect();
        format!("{prefix}…")
    } else {
        first.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_collapse_hides_rail_for_single_idle_session_or_narrow_viewport() {
        let mut sessions = SessionListView::default();
        assert!(!should_auto_collapse_rail(&sessions, false, None, 1440.0), "open until the list loads");
        sessions.loaded = true;
        sessions.rows.push(SessionSummary {
            uid: "s1".to_owned(),
            workspace: "vesperforge".to_owned(),
            source_workspace: None,
            title: "One".to_owned(),
            archived: false,
            meta_rev: 0,
            branch_count: 1,
            preview: String::new(),
            status: SessionStatus::Idle,
            running_jobs: 0,
            run_started_ms: None,
            updated_ms: 0,
            team: None,
            isolation: None,
        });
        assert!(should_auto_collapse_rail(&sessions, false, Some("s1"), 1440.0));
        assert!(!should_auto_collapse_rail(&sessions, true, Some("s1"), 1440.0));
        assert!(should_auto_collapse_rail(&sessions, true, Some("s1"), 899.0));
    }
}
