use crate::ui::surface::{FloatDepth, FloatKind, float};
use std::collections::BTreeMap;

use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder, TextAlign};
use vf_gpui::text::TextMeasurer;

use crate::app::sessions::{RowEnd, SessionListView};
use crate::state::{ClientState, SessionStatus, SessionSummary, abbreviate_home};
use crate::tokens::{
    HAIRLINE, PHONE_BREAKPOINT, Palette2026, RAIL_ROW_H, RectExt, TOUCH_TARGET, TypeRole, pointer_size,
    format_relative_time,
};
use crate::ui::{
    ButtonHit, ButtonKind, ButtonLeading, ButtonSpec, ButtonStyle, ButtonTrailing, Keycaps, block_hits, label_in,
};

/// Auto-collapse predicate: collapses when the viewport cannot dock the rail, when a docked rail
/// would leave a compact Command Deck that may drop its permission label, or when
/// `sessions.len() <= 1 && !has_team && !has_other_active`. A rail the user opens docks from
/// `RAIL_DOCK_MIN_W`.
pub fn should_auto_collapse_rail(
    sessions: &SessionListView,
    has_team: bool,
    current_uid: Option<&str>,
    viewport_w: f32,
) -> bool {
    if viewport_w < crate::workbench::RAIL_DOCK_MIN_W || rail_leaves_compact_deck(viewport_w) {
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

/// Whether a docked rail leaves a Command Deck no wider than `COMPACT_DECK_W`.
fn rail_leaves_compact_deck(viewport_w: f32) -> bool {
    let stage_w = viewport_w - crate::tokens::RAIL_WIDTH;
    let narrow = viewport_w < crate::tokens::NARROW_BREAKPOINT;
    crate::deck::bottom_deck_width(stage_w, narrow) <= crate::deck::COMPACT_DECK_W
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
    active_uid: Option<&str>,
    now_ms: u64,
    as_drawer: bool,
    coarse: bool,
    keys: Keycaps,
    footer_h: f32,
    show_selection: bool,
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
        HAIRLINE,
    );
    block_hits(scene, rect, "rail:bg");

    // Top 40px header with `+ New session  ⌘N` (no rail title).
    let search = as_drawer && scene.viewport_width() < PHONE_BREAKPOINT;
    let header_button = pointer_size(28.0, coarse || search);
    let row_h = pointer_size(RAIL_ROW_H, coarse);
    let head_rect = Rect::new(rect.x, rect.y, rect.w, header_button + 12.0);
    let new_btn = Rect::new(
        head_rect.x + 6.0,
        head_rect.y + 6.0,
        head_rect.w - 12.0 - if search { TOUCH_TARGET } else { 0.0 },
        header_button,
    );
    let style = ButtonStyle { selected: in_empty_state && show_selection, ..ButtonKind::Ghost.style() };
    let new_key = keys.chord("Mod+N");
    let new_session = ButtonSpec::new(style, "New session").ink(pal.fg1)
        .leading(ButtonLeading::Icon { id: IconId::Plus, color: Some(pal.fg2), size: 16.0 });
    let new_session = if keys.hide_shortcuts { new_session } else { new_session.trailing(ButtonTrailing::Keycap(&new_key)).spread() };
    new_session.render(scene, pal, measurer, new_btn,
        Some(ButtonHit { id: Some("rail:new_session"), target: Some(new_btn), ..ButtonHit::new("sessions:new", "") }));

    if search {
        let r = Rect::new(new_btn.right(), new_btn.y, TOUCH_TARGET, TOUCH_TARGET);
        let face = ButtonSpec::new(ButtonKind::Ghost.style(), "").render(scene, pal, measurer, r,
            Some(ButtonHit { target: Some(r), ..ButtonHit::new("topbar:cmdk", "rail").tip("Search", None) }));
        crate::topbar::draw_search_icon(scene, face.centered(14.0, 14.0), pal.fg2);
    }

    // Scrollable session list body
    let list_rect = Rect::new(
        rect.x,
        head_rect.bottom(),
        rect.w,
        (rect.bottom() - head_rect.bottom() - footer_h).max(0.0),
    );
    sessions.list_rect = list_rect;
    scene.push_clip(list_rect);

    let active_uid =
        active_uid.or_else(|| state.session.as_ref().map(|s| s.uid.as_str()));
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
        .map(|group| GROUP_H + group.body_height(row_h))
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
        draw_group_label(scene, pal, heading_rect, &group.heading, coarse, phase);
        y += GROUP_H;
        let body_h = group.body_height(row_h);
        if body_h > 0.0 {
            let body_rect = Rect::new(list_rect.x, y, list_rect.w, body_h).intersect(list_rect);
            scene.push_clip(body_rect);
            for (i, row) in group.rows.iter().enumerate() {
                let row_rect = Rect::new(
                    list_rect.x + 6.0,
                    y + i as f32 * row_h,
                    list_rect.w - 12.0,
                    row_h,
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
                    !in_empty_state && show_selection,
                    wall_ms,
                    phase,
                    coarse,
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
    fn body_height(&self, row_h: f32) -> f32 {
        self.rows.len() as f32 * row_h * self.progress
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
pub(crate) fn render_row_menu(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    uid: &str,
    row: Rect,
    bounds: Rect,
    archived: bool,
    touch: bool,
    plates: &mut crate::ui::surface::Plates,
) {
    let ui_tm = TypeRole::Ui.metrics();
    let item_h = crate::menu::menu_row_height(touch);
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
    float(scene, pal, r, FloatKind::Menu, FloatDepth::Base, plates);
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
        crate::menu::menu_row_hover(scene, pal, item, &id);
        scene.icon(
            icon,
            Rect::new(item.x + 8.0, item.y + (item_h - 16.0) * 0.5, 16.0, 16.0),
            pal.fg2,
            ICON_STROKE,
        );
        label_in(scene, item.pad_x(32.0, 8.0), label, pal.fg1, ui_tm, FontWeight::Regular, TextAlign::Left);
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
    crate::ui::row::section_header(scene, pal, Rect::new(rect.x + 14.0, rect.y + 14.0, rect.w - 52.0, TypeRole::Meta.metrics().line_height), label);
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
        crate::ui::status::status_dot(scene, pal, icon.x - 13.0, icon.y + 6.0, crate::ui::status::StatusDot::Unread);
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
    coarse: bool,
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
        crate::ui::input::text_field(scene, pal, field, false);
        return;
    }

    use crate::ui::ButtonHit;
    use crate::ui::row::{ListRow, list_row};
    use crate::ui::status::StatusDot;

    let hit_id = format!("sessions:row:{}", row.uid);
    let hovered = sessions.hovered_row.as_deref() == Some(row.uid.as_str());
    let show_more = !coarse && (hovered || scene.motion(&hit_id).hover > 0.0 || sessions.menu.as_deref() == Some(row.uid.as_str()));
    let end = sessions.row_end(row, current);
    if let RowEnd::Processes(n) = end {
        let label = if n == 1 { "process" } else { "processes" };
        scene.tooltip(&hit_id, format!("{n} {label}"), None);
    }
    let live = matches!(end, RowEnd::Running | RowEnd::AsksYou) || row.team.is_some();
    let time = match end {
        RowEnd::AsksYou => String::new(),
        RowEnd::Time if row.team.is_some() && !row.archived => String::new(),
        RowEnd::Running if row.team.is_some() => String::new(),
        RowEnd::Running => row.run_started_ms.map_or_else(String::new, |started| {
            let seconds = wall_ms.saturating_sub(started.max(0) as u64) / 1000;
            if seconds < 60 { format!("{seconds}s") } else { format!("{}m", seconds / 60) }
        }),
        _ => format_relative_time(row.updated_ms, wall_ms),
    };
    // A running timer changes in place, so it keeps the monospace digits.
    let time_tm = if matches!(end, RowEnd::Running) { TypeRole::mono_meta() } else { TypeRole::Meta.metrics() };
    let status = match end {
        RowEnd::AsksYou => Some(StatusDot::Attention),
        RowEnd::Running => Some(StatusDot::Busy(phase)),
        RowEnd::Failed => Some(StatusDot::Failed),
        RowEnd::Unread => Some(StatusDot::Unread),
        RowEnd::Processes(_) | RowEnd::Time => None,
    };
    let more_id = format!("sessions:more:{}", row.uid);
    let row_menu_hit = || ButtonHit { id: Some(&more_id), ..ButtonHit::new("sessions:menu", &row.uid) };
    let trailing = show_more.then(|| (row_menu_hit(), IconId::More, "Session actions"));
    let team = row.team.as_ref().filter(|_| !row.archived && !show_more);
    let count = team.map(|team| {
        if team.running_members > 0 { format!("{}/{}", team.running_members, team.members) }
        else { team.members.to_string() }
    });
    let team_icon = team.map(|team| (team.running_members > 0, IconId::Team));
    let processes = match end {
        RowEnd::Processes(n) => Some(n.to_string()),
        _ => None,
    };
    list_row(scene, pal, measurer, row_rect,
        ButtonHit { id: Some(&hit_id), ..ButtonHit::new("sessions:open", &row.uid) },
        ListRow {
            origin: "",
            title_tip: None,
            title: &short_session_title(&row.title, &row.uid),
            leading: (row.isolation == Some(vf_harness_proto::workspace::IsolationKind::Worktree)).then_some(crate::ui::row::RowLeading::Icon(IconId::Branch)),
            subtitle: "", progress: None, progress_text: "", inactive: false, control_w: if coarse { TOUCH_TARGET } else { 0.0 }, mark: 0.0, more_h: 0.0, external: false,
            detail: count.as_deref().zip(team_icon), process_count: processes.as_deref(),
            value: &time, value_tm: time_tm, status, trailing, selected, hovered,
            emphasis: !row.archived && (selected || live || sessions.is_unread(row, current)),
        },
    );
    if coarse {
        let more = Rect::new(row_rect.right() - TOUCH_TARGET, row_rect.y, TOUCH_TARGET, row_rect.h);
        crate::ui::icon_button(scene, pal, more, crate::ui::ButtonKind::Ghost.style(), IconId::More,
            ButtonHit { target: Some(more), ..row_menu_hit() }, ("Session actions", None));
    }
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
pub(crate) mod tests {
    use super::*;

    fn idle_row(uid: &str) -> SessionSummary {
        SessionSummary {
            uid: uid.to_owned(),
            workspace: "vesperforge".to_owned(),
            source_workspace: None,
            title: uid.to_owned(),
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
        }
    }

    /// The first whole viewport width where a docked rail leaves a Command Deck wider than
    /// `COMPACT_DECK_W`, found from the deck width formula alone.
    pub(crate) fn auto_dock_min_w() -> f32 {
        let rail_w = crate::tokens::RAIL_WIDTH;
        let mut vw = crate::workbench::RAIL_DOCK_MIN_W;
        while crate::deck::bottom_deck_width(vw - rail_w, vw < crate::tokens::NARROW_BREAKPOINT)
            <= crate::deck::COMPACT_DECK_W
        {
            vw += 1.0;
        }
        vw
    }

    #[test]
    fn auto_collapse_hides_rail_for_single_idle_session() {
        let mut sessions = SessionListView::default();
        assert!(
            !should_auto_collapse_rail(&sessions, false, None, 1440.0),
            "open until the list loads"
        );
        sessions.loaded = true;
        sessions.rows.push(idle_row("s1"));
        assert!(should_auto_collapse_rail(&sessions, false, Some("s1"), 1440.0));
        assert!(!should_auto_collapse_rail(&sessions, true, Some("s1"), 1440.0));
    }

    #[test]
    fn auto_dock_starts_where_a_docked_rail_leaves_a_wide_deck() {
        let min_w = auto_dock_min_w();
        assert!(min_w > crate::workbench::RAIL_DOCK_MIN_W);
        let loading = SessionListView::default();
        let mut solo_team = SessionListView::default();
        solo_team.loaded = true;
        solo_team.rows.push(idle_row("s1"));
        let mut many = SessionListView::default();
        many.loaded = true;
        many.rows.extend([idle_row("s1"), idle_row("s2")]);
        let cases: [(&str, &SessionListView, bool); 3] =
            [("loading", &loading, false), ("team", &solo_team, true), ("many sessions", &many, false)];
        for (name, sessions, has_team) in cases {
            for (vw, collapsed) in [
                (crate::workbench::RAIL_DOCK_MIN_W - 1.0, true),
                (crate::workbench::RAIL_DOCK_MIN_W, true),
                (min_w - 1.0, true),
                (min_w, false),
                (min_w + 1.0, false),
                (crate::tokens::NARROW_BREAKPOINT, false),
                (1440.0, false),
            ] {
                assert_eq!(
                    should_auto_collapse_rail(sessions, has_team, Some("s1"), vw),
                    collapsed,
                    "{name} at {vw}",
                );
            }
        }
    }
}
