use std::collections::BTreeMap;

use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, PathData, SceneBuilder};
use vf_gpui::text::TextMeasurer;
use vf_gpui::theme::Color;

use crate::app::sessions::{RowEnd, SessionListView};
use crate::state::{ClientState, SessionStatus, SessionSummary, abbreviate_home};
use crate::tokens::{
    NARROW_BREAKPOINT, Palette2026, R_CHIP, RAIL_ROW_H, RectExt, TOPBAR_H, TypeRole,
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
    if has_team || sessions.rows.len() > 1 || sessions.has_archived() {
        return false;
    }
    let has_other_active = sessions.rows.iter().any(|row| {
        Some(row.uid.as_str()) != current_uid
            && matches!(row.status, SessionStatus::Running | SessionStatus::AsksYou)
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
    let new_btn = Rect::new(
        head_rect.x + 6.0,
        head_rect.y + 6.0,
        head_rect.w - 12.0,
        28.0,
    );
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

    let active_uid =
        selected_uid_override.or_else(|| state.session.as_ref().map(|s| s.uid.as_str()));
    let wall_ms = sessions.wall_now(now_ms);
    let mut active_rows = Vec::new();
    let mut workspace_groups = BTreeMap::<&str, Vec<_>>::new();
    for row in sessions.order.iter().filter_map(|uid| sessions.row(uid)) {
        if matches!(row.status, SessionStatus::Running | SessionStatus::AsksYou)
            || row.team.is_some()
        {
            active_rows.push(row);
        } else {
            workspace_groups
                .entry(workspace_key(row))
                .or_default()
                .push(row);
        }
    }

    let mut names = BTreeMap::<&str, usize>::new();
    for key in workspace_groups.keys() {
        *names.entry(workspace_label(key)).or_default() += 1;
    }
    let mut groups = Vec::new();
    if !active_rows.is_empty() {
        groups.push(RailGroup {
            heading: GroupHeading::Active,
            rows: active_rows,
            progress: 1.0,
        });
    }
    let mut workspaces: Vec<_> = workspace_groups
        .into_iter()
        .map(|(key, rows)| {
            let name = workspace_label(key);
            let label = if names[name] > 1 {
                let parent = key
                    .trim_end_matches('/')
                    .rsplit_once('/')
                    .map_or("", |(parent, _)| parent);
                format!("{}/{name}", workspace_label(parent))
            } else {
                name.to_owned()
            };
            let open = !sessions.collapsed.contains(key);
            RailGroup {
                heading: GroupHeading::Workspace {
                    key,
                    label,
                    open,
                    unread: !open && rows.iter().any(|row| sessions.is_unread(row, active_uid)),
                },
                rows,
                progress: sessions.group_progress(Some(key), open, now_ms),
            }
        })
        .collect();
    workspaces.sort_by_cached_key(|group| {
        let GroupHeading::Workspace { key, label, .. } = &group.heading else {
            unreachable!()
        };
        (label.to_lowercase(), *key)
    });
    groups.extend(workspaces);
    if sessions.has_archived() {
        groups.push(RailGroup {
            heading: GroupHeading::Archived {
                open: sessions.archived_open,
                loading: sessions.archived_loading,
            },
            rows: sessions.archived_rows.iter().collect(),
            progress: sessions.group_progress(None, sessions.archived_open, now_ms),
        });
    }

    let content_h = groups
        .iter()
        .map(|group| GROUP_H + group.body_height())
        .sum::<f32>()
        + 16.0;
    let max_scroll_y = (content_h - list_rect.h).max(0.0);
    let scroll_y = sessions.scroll_y.clamp(0.0, max_scroll_y);
    let mut y = list_rect.y - scroll_y;
    let mut row_rects = Vec::new();
    let phase = if sessions.reduced_motion {
        0.0
    } else {
        (now_ms % 900) as f32 * 0.4
    };
    for group in groups {
        let heading_rect = Rect::new(list_rect.x, y, list_rect.w, GROUP_H);
        draw_group_label(scene, pal, heading_rect, &group.heading, as_drawer, phase);
        y += GROUP_H;
        let body_h = group.body_height();
        if body_h > 0.0 {
            let body_rect = Rect::new(list_rect.x, y, list_rect.w, body_h).intersect(list_rect);
            scene.push_clip(body_rect);
            for (i, row) in group.rows.iter().enumerate() {
                let row_rect = Rect::new(
                    list_rect.x + 6.0,
                    y + i as f32 * RAIL_ROW_H,
                    list_rect.w - 12.0,
                    RAIL_ROW_H,
                );
                let visible = row_rect.intersect(body_rect);
                if visible.h <= 0.0 {
                    continue;
                }
                row_rects.push((row.uid.clone(), visible));
                draw_rail_row(
                    scene,
                    pal,
                    measurer,
                    sessions,
                    row,
                    row_rect,
                    active_uid,
                    !in_empty_state,
                    wall_ms,
                    phase,
                );
            }
            scene.pop_clip();
        }
        y += body_h;
    }

    scene.pop_clip();
    sessions.scroll_y = scroll_y;
    sessions.max_scroll_y = max_scroll_y;
    sessions.row_rects = row_rects;

    if let Some(uid) = sessions.menu.as_deref()
        && let Some((_, row)) = sessions.row_rects.iter().find(|(id, _)| id == uid)
    {
        let archived = sessions.row(uid).is_some_and(|row| row.archived);
        render_row_menu(scene, pal, uid, *row, rect, archived);
    }
}

fn workspace_key(row: &SessionSummary) -> &str {
    row.source_workspace.as_deref().unwrap_or(&row.workspace)
}

fn workspace_label(key: &str) -> &str {
    key.rsplit('/')
        .find(|part| !part.is_empty())
        .unwrap_or("workspace")
}

const GROUP_H: f32 = 34.0;

struct RailGroup<'a> {
    heading: GroupHeading<'a>,
    rows: Vec<&'a SessionSummary>,
    progress: f32,
}

impl RailGroup<'_> {
    fn body_height(&self) -> f32 {
        self.rows.len() as f32 * RAIL_ROW_H * self.progress
    }
}

enum GroupHeading<'a> {
    Active,
    Workspace {
        key: &'a str,
        label: String,
        open: bool,
        unread: bool,
    },
    Archived {
        open: bool,
        loading: bool,
    },
}

/// The menu of one session row, below the row or above it near the bottom of the rail.
fn render_row_menu(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    uid: &str,
    row: Rect,
    bounds: Rect,
    archived: bool,
) {
    let ui_tm = TypeRole::Ui.metrics();
    let item_h = 30.0;
    let w = 184.0_f32.min(bounds.w - 12.0);
    let items: &[_] = if archived {
        &[
            (IconId::ArrowUp, "Unarchive", "sessions:unarchive"),
            (IconId::Copy, "Copy as Markdown", "sessions:copy_md"),
            (IconId::ArrowDown, "Export Markdown", "sessions:export_md"),
        ]
    } else {
        &[
            (IconId::Pencil, "Rename", "sessions:rename"),
            (IconId::Copy, "Copy as Markdown", "sessions:copy_md"),
            (IconId::ArrowDown, "Export Markdown", "sessions:export_md"),
            (IconId::Box, "Archive", "sessions:archive"),
        ]
    };
    let h = 8.0 + items.len() as f32 * item_h;
    let x = (row.right() - w).max(bounds.x + 6.0);
    let below = row.bottom() + 2.0;
    let y = if below + h <= bounds.bottom() {
        below
    } else {
        row.y - 2.0 - h
    };
    let r = Rect::new(x, y, w, h);
    crate::menu::draw_menu_surface(scene, pal, r);
    scene.push_hit(HitRegion {
        id: "sessions:menu_bg".to_owned(),
        rect: r,
        cursor: CursorKind::Default,
        action: "sessions:noop".to_owned(),
        payload: String::new(),
    });
    for (i, &(icon, label, action)) in items.iter().enumerate() {
        let item = Rect::new(r.x + 4.0, r.y + 4.0 + item_h * i as f32, r.w - 8.0, item_h);
        let id = format!("{action}:{uid}");
        let motion = scene.motion(&id);
        if motion.hover > 0.0 {
            scene.fill_rect(item, pal.hover.faded(motion.hover), R_CHIP);
        }
        scene.mark_hit_styled(&id);
        scene.icon(
            icon,
            Rect::new(item.x + 8.0, item.y + 7.0, 16.0, 16.0),
            pal.fg2,
            ICON_STROKE,
        );
        scene.text(
            item.x + 32.0,
            item.y + (item_h - ui_tm.line_height) * 0.5,
            label,
            pal.fg1,
            ui_tm.size,
            ui_tm.line_height,
            false,
            FontWeight::Regular,
            false,
            None,
        );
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
    rect: Rect,
    heading: &GroupHeading<'_>,
    as_drawer: bool,
    phase: f32,
) {
    let (label, control, unread, loading) = match heading {
        GroupHeading::Active => ("Active", None, false, false),
        GroupHeading::Workspace {
            key,
            label,
            open,
            unread,
        } => (
            label.as_str(),
            Some((
                format!("sessions:group:{key}"),
                "sessions:toggle_group",
                *key,
                *open,
            )),
            *unread,
            false,
        ),
        GroupHeading::Archived { open, loading } => (
            "Archived",
            Some((
                "sessions:archived".to_owned(),
                "sessions:toggle_archived",
                "",
                *open,
            )),
            false,
            *loading && *open,
        ),
    };
    let tm = TypeRole::Meta.metrics();
    scene.text(
        rect.x + 14.0,
        rect.y + 14.0,
        label,
        pal.fg3,
        tm.size,
        tm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some(rect.w - 52.0),
    );
    let Some((id, action, payload, open)) = control else {
        return;
    };
    let icon = Rect::new(rect.right() - 26.0, rect.y + 16.0, 12.0, 12.0);
    if loading {
        scene.spinner(icon.x + 6.0, icon.y + 6.0, 4.5, pal.fg3, phase);
    } else if !open || as_drawer || scene.motion(&id).hover > 0.0 {
        let glyph = if open {
            IconId::ChevDown
        } else {
            IconId::ChevRight
        };
        scene.icon(glyph, icon, pal.fg3, ICON_STROKE);
    }
    if unread {
        scene.fill_rect(
            Rect::new(icon.x - 13.0, icon.y + 3.0, 6.0, 6.0),
            pal.fg1,
            3.0,
        );
    }
    if let GroupHeading::Workspace { key, .. } = heading {
        scene.tooltip(id.clone(), abbreviate_home(key, None), None);
    }
    scene.mark_hit_styled(&id);
    scene.push_hit(HitRegion {
        id,
        rect,
        cursor: CursorKind::Pointer,
        action: action.to_owned(),
        payload: payload.to_owned(),
    });
}

/// Side of the square `···` row menu button.
const RAIL_MORE_W: f32 = 20.0;

#[allow(clippy::too_many_arguments)]
fn draw_rail_row(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    sessions: &SessionListView,
    row: &SessionSummary,
    row_rect: Rect,
    current: Option<&str>,
    show_selection: bool,
    wall_ms: u64,
    phase: f32,
) {
    let selected = show_selection && current == Some(row.uid.as_str());
    // The rename field draws the text. The row only draws the field's frame under it.
    if sessions.editing.as_deref() == Some(row.uid.as_str()) {
        let field = Rect::new(
            row_rect.x + 4.0,
            row_rect.y + 4.0,
            row_rect.w - 8.0,
            row_rect.h - 8.0,
        );
        scene.fill_rect(field, pal.bg1, R_CHIP);
        scene.stroke_rect(field, pal.accent, 1.0, R_CHIP, false);
        scene.stroke_rect(
            field.inset(-2.0, -2.0),
            pal.accent.faded(0.22),
            2.0,
            R_CHIP + 2.0,
            false,
        );
        return;
    }

    let hit_id = format!("sessions:row:{}", row.uid);
    let motion = scene.motion(&hit_id);
    let is_row_hovered =
        motion.hover > 0.0 || sessions.hovered_row.as_deref() == Some(row.uid.as_str());
    if selected {
        scene.fill_rect(row_rect, pal.sel, R_CHIP);
    } else if is_row_hovered {
        let alpha = if motion.hover > 0.0 {
            motion.hover
        } else {
            1.0
        };
        scene.fill_rect(row_rect, pal.hover.faded(alpha), R_CHIP);
    }
    scene.mark_hit_styled(&hit_id);

    let end = sessions.row_end(row, current);
    let unread = sessions.is_unread(row, current);
    let meta_tm = TypeRole::mono_meta();
    let ui_tm = TypeRole::Ui.metrics();
    let right_x = row_rect.right() - 8.0;
    let cy = row_rect.y + row_rect.h * 0.5;
    let show_more = is_row_hovered || sessions.menu.as_deref() == Some(row.uid.as_str());
    let mut tail_x = right_x;

    if let RowEnd::Processes(n) = end {
        let label = if n == 1 { "process" } else { "processes" };
        scene.tooltip(hit_id.clone(), format!("{n} {label}"), None);
    }
    if show_more {
        tail_x -= RAIL_MORE_W;
    } else {
        if let Some(team) = row.team.as_ref().filter(|_| !row.archived) {
            let slots = if team.running_members > 0 {
                format!("{}/{}", team.running_members, team.members)
            } else {
                team.members.to_string()
            };
            tail_x -= 9.0;
            draw_team_diamond(scene, Rect::new(tail_x, cy - 4.5, 9.0, 9.0), pal.accent);
            tail_x -= 7.0 + measurer.measure_width(&slots, meta_tm.size, true);
            scene.text(
                tail_x,
                cy - meta_tm.line_height * 0.5,
                slots,
                pal.fg3,
                meta_tm.size,
                meta_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                None,
            );
            tail_x -= 7.0;
        }
        let time = match end {
            RowEnd::AsksYou => String::new(),
            RowEnd::Time if row.team.is_some() && !row.archived => String::new(),
            RowEnd::Running => row.run_started_ms.map_or_else(String::new, |started| {
                let seconds = wall_ms.saturating_sub(started.max(0) as u64) / 1000;
                if seconds < 60 {
                    format!("{seconds}s")
                } else {
                    format!("{}m", seconds / 60)
                }
            }),
            _ => format_relative_time(row.updated_ms, wall_ms),
        };
        if !time.is_empty() {
            tail_x -= measurer.measure_width(&time, meta_tm.size, true);
            scene.text(
                tail_x,
                cy - meta_tm.line_height * 0.5,
                &time,
                pal.fg3,
                meta_tm.size,
                meta_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                None,
            );
            if end != RowEnd::Time {
                tail_x -= 7.0;
            }
        }
        match end {
            RowEnd::AsksYou => {
                tail_x -= 7.0;
                scene.fill_rect(Rect::new(tail_x, cy - 3.5, 7.0, 7.0), pal.amber_dot, 3.5);
            }
            RowEnd::Running => {
                tail_x -= 9.0;
                scene.spinner(tail_x + 4.5, cy, 4.0, pal.accent, phase);
            }
            RowEnd::Failed => {
                tail_x -= 12.0;
                scene.icon(
                    IconId::X,
                    Rect::new(tail_x, cy - 6.0, 12.0, 12.0),
                    pal.red,
                    ICON_STROKE,
                );
            }
            RowEnd::Unread => {
                tail_x -= 6.0;
                scene.fill_rect(Rect::new(tail_x, cy - 3.0, 6.0, 6.0), pal.fg1, 3.0);
            }
            RowEnd::Processes(_) => {
                tail_x -= 7.0;
                // Inset by half the stroke so its outer diameter stays 7 px.
                scene.stroke_rect(
                    Rect::new(tail_x + 0.75, cy - 2.75, 5.5, 5.5),
                    pal.accent,
                    1.5,
                    2.75,
                    false,
                );
            }
            RowEnd::Time => {}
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
    let title_max_w = (tail_x - 8.0 - title_x).max(0.0);
    let title = short_session_title(&row.title, &row.uid);
    let clipped = truncate_end(measurer, &title, ui_tm.size, false, title_max_w);
    let live = matches!(end, RowEnd::Running | RowEnd::AsksYou) || row.team.is_some();
    let fg = if !row.archived && (selected || live || unread) {
        pal.fg1
    } else {
        pal.fg2
    };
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
        let more_r = Rect::new(
            right_x + 4.0 - RAIL_MORE_W,
            cy - RAIL_MORE_W * 0.5,
            RAIL_MORE_W,
            RAIL_MORE_W,
        );
        let more_id = format!("sessions:more:{}", row.uid);
        let more_motion = scene.motion(&more_id);
        if more_motion.hover > 0.0 {
            scene.fill_rect(more_r, pal.sel.faded(more_motion.hover), R_CHIP);
        }
        scene.mark_hit_styled(&more_id);
        scene.icon(
            IconId::More,
            Rect::new(more_r.x + 3.0, more_r.y + 3.0, 14.0, 14.0),
            pal.fg2,
            ICON_STROKE,
        );
        scene.push_hit(HitRegion {
            id: more_id,
            rect: more_r,
            cursor: CursorKind::Pointer,
            action: "sessions:menu".to_owned(),
            payload: row.uid.clone(),
        });
    }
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
        assert!(
            !should_auto_collapse_rail(&sessions, false, None, 1440.0),
            "open until the list loads"
        );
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
        assert!(should_auto_collapse_rail(
            &sessions,
            false,
            Some("s1"),
            1440.0
        ));
        assert!(!should_auto_collapse_rail(
            &sessions,
            true,
            Some("s1"),
            1440.0
        ));
        assert!(should_auto_collapse_rail(
            &sessions,
            true,
            Some("s1"),
            899.0
        ));
    }
}
