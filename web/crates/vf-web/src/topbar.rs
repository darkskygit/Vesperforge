use vf_gpui::layout::{InlineRow, Rect};
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder, TextAlign};
use vf_gpui::text::TextMeasurer;
use vf_gpui::theme::Color;

use crate::layout_row::CHIP_GAP;
use crate::state::{ClientState, PermissionMode};
use crate::tokens::{
    HAIRLINE, NARROW_BREAKPOINT, PHONE_BREAKPOINT, Palette2026, R_CHIP, RectExt, TOPBAR_H, TOPBAR_H_NARROW, TOUCH_TARGET, TypeRole,
    pointer_size, truncate_end,
};
use crate::ui::chip::{self, CHIP_H as BADGE_H};
use crate::ui::{
    BadgeStyle, ButtonHit, ButtonKind, ButtonStyle, PillPart, TOPBAR_PILL_H, badge, badge_width, icon_button, label_in,
    topbar_pill, topbar_pill_width,
};
use crate::ui::{Keycaps, block_hits, hit, hit_with_tooltip};

/// Summary of uncommitted/branch changes shown in the topbar Changes chip.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TopbarChanges {
    pub files: usize,
    pub added: usize,
    pub removed: usize,
    /// A review of the changes runs while the Changes drawer is closed: the spinner phase in
    /// degrees that takes the place of the chip icon.
    pub reviewing: Option<u16>,
}

pub(crate) fn height(viewport_w: f32, coarse: bool) -> f32 {
    let _ = viewport_w;
    if coarse { TOPBAR_H_NARROW } else { TOPBAR_H }
}

/// The topbar's `···` host menu button at the right end of the viewport.
pub fn host_menu_button(viewport_w: f32, coarse: bool) -> Rect {
    if viewport_w < PHONE_BREAKPOINT {
        return Rect::new(viewport_w - 8.0 - TOUCH_TARGET, 0.0, TOUCH_TARGET, TOUCH_TARGET);
    }
    let narrow = viewport_w < NARROW_BREAKPOINT;
    let h = height(viewport_w, coarse);
    let right = viewport_w - if narrow { 8.0 } else { 10.0 };
    let size = pointer_size(28.0, coarse);
    Rect::new(right - size, (h - size) * 0.5, size, size)
}

/// Draws the `···` host menu button with its hit region. A security dialog's scrim lies under
/// a second copy, so Safe mode and Recovery stay one click away.
pub fn draw_host_menu_button(scene: &mut SceneBuilder, pal: &Palette2026, menu_rect: Rect, state: &ClientState) {
    icon_button(scene, pal, menu_rect, ButtonKind::Ghost.style(), IconId::More,
        ButtonHit { id: Some("ring0:menu"), target: Some(menu_rect), ..ButtonHit::new("ring0:toggle_host_menu", "") },
        ("Host menu", None));
    if !state.safe_mode && let Some(issue) = crate::ring0::plugin_issue(state) {
        crate::ui::status::host_menu_dot(scene, pal, menu_rect, issue);
    }
}

/// Renders the solid Ring 0 topbar.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_topbar(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    state: &ClientState,
    team_archived: Option<bool>,
    team_full_access: Option<bool>,
    workspace_name: &str,
    session_title: &str,
    branch_id: &str,
    branch_name: &str,
    branch_count: usize,
    is_empty: bool,
    changes: &TopbarChanges,
    processes: (usize, f32, bool, bool),
    sidebar_open: bool,
    changes_open: bool,
    details_open: bool,
    tree_open: bool,
    rect: Rect,
    viewport_w: f32,
    coarse: bool,
    keys: Keycaps,
) -> (Rect, Option<Rect>) {
    let bar = Rect::new(rect.x, rect.y, rect.w, height(viewport_w, coarse));
    let phone = viewport_w < PHONE_BREAKPOINT;
    let tablet_touch = coarse && !phone;
    let button_size = pointer_size(28.0, phone || coarse);
    let button_gap = if phone { 0.0 } else { 4.0 };
    let hit_rect = |face: Rect| {
        if tablet_touch { Rect::new(face.x, bar.y, face.w, bar.h) } else { face }
    };

    scene.fill_rect(bar, pal.bg1, 0.0);
    scene.line(bar.x, bar.bottom() - 0.5, bar.right(), bar.bottom() - 0.5, pal.line, HAIRLINE);
    block_hits(scene, bar, "topbar:bg");

    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::mono_meta();
    let cy = bar.y + bar.h * 0.5;
    let mut lx = bar.x + if phone { 0.0 } else { 6.0 };

    // 1. Sidebar toggle `[◧]` (never filled when open; hover only)
    let sb_rect = Rect::new(lx, cy - button_size * 0.5, button_size, button_size);
    icon_button(scene, pal, sb_rect, ButtonKind::Ghost.style(), IconId::Sidebar,
        ButtonHit { target: Some(sb_rect), ..ButtonHit::new("topbar:sidebar", "") }, ("Toggle sidebar", None));
    let _ = sidebar_open;
    lx = sb_rect.right() + button_gap;

    // 2. Right-side anchors first so we know max width for breadcrumb
    // `···` host menu
    let menu_rect = host_menu_button(viewport_w, coarse);
    draw_host_menu_button(scene, pal, menu_rect, state);
    let mut rx = menu_rect.x - button_gap;

    // Session details drawer toggle, on every session.
    let details_rect = Rect::new(rx - button_size, cy - button_size * 0.5, button_size, button_size);
    icon_button(scene, pal, details_rect, ButtonStyle { selected: details_open, ..ButtonKind::Ghost.style() },
        IconId::Inspector, ButtonHit { target: Some(details_rect), ..ButtonHit::new("topbar:details", "") }, ("Session details", None));
    rx = details_rect.x - button_gap;

    // Conditional Ring 0 Danger Pill: ONLY when `Full access` or `Safe mode`!
    let full_access = team_full_access.unwrap_or_else(|| {
        team_archived.is_none() && state.permissions.as_ref().is_some_and(|p| p.mode == PermissionMode::FullAccess)
    });
    let danger = state.safe_mode || full_access;
    let danger_label = if state.safe_mode { "Safe mode" } else { "Full access" };
    let danger_icon = if state.safe_mode { IconId::Shield } else { IconId::Warning };
    let danger_style = BadgeStyle::new(pal.amber, ui_tm).fill(pal.amber_bg).icon(danger_icon).weight(FontWeight::Medium);
    let danger_label_w = pointer_size(badge_width(measurer, danger_label, danger_style), tablet_touch);

    let (process_count, process_opacity, process_open, has_processes) = processes;
    let process_label = process_count.to_string();
    let process_parts = [
        PillPart::Icon { id: IconId::Terminal, color: pal.fg2 },
        PillPart::Text { text: &process_label, color: pal.fg1 },
    ];
    let process_width = pointer_size(topbar_pill_width(measurer, &process_parts), tablet_touch);
    let process_reserved = if process_opacity > 0.0 { process_width + 4.0 } else { 0.0 };

    let cmdk_key = keys.chord("Mod+K");
    let key_w = measurer.measure_width(&cmdk_key, meta_tm.size, true, FontWeight::Regular);
    let cmdk_content = |keycap: bool| if keycap { SEARCH_ICON + CHIP_GAP + key_w } else { SEARCH_ICON };
    // An empty pill measures its two pads.
    let cmdk_width = |keycap: bool| pointer_size(cmdk_content(keycap) + topbar_pill_width(measurer, &[]), tablet_touch);

    let count_str = changes.files.to_string();
    let add_str = format!("+{}", changes.added);
    let del_str = format!("−{}", changes.removed);
    let changes_lead = match changes.reviewing {
        Some(phase) => PillPart::Spinner { phase_deg: f32::from(phase), color: pal.activity },
        None => PillPart::Icon { id: IconId::Diff, color: if changes_open { pal.fg1 } else { pal.fg2 } },
    };
    let changes_count = PillPart::Text { text: &count_str, color: pal.fg1 };
    // Only the parts that show take width, so the pill never keeps room for a zero count.
    let changes_parts = |count: bool, diff: bool| {
        let mut parts = vec![changes_lead];
        if count {
            parts.push(changes_count);
        }
        if diff && changes.added > 0 {
            parts.push(PillPart::Text { text: &add_str, color: pal.green });
        }
        if diff && changes.removed > 0 {
            parts.push(PillPart::Text { text: &del_str, color: pal.red });
        }
        parts
    };

    let branch_count_s = branch_count.to_string();
    let branch_icon = PillPart::Icon { id: IconId::Fork, color: if tree_open { pal.fg1 } else { pal.fg2 } };
    let branch_count_part = PillPart::Text { text: &branch_count_s, color: pal.fg3 };
    let worktree_label = state
        .worktree_info
        .as_ref()
        .filter(|w| w.kind == vf_harness_proto::workspace::IsolationKind::Worktree)
        .and_then(|w| w.source_label.as_deref())
        .filter(|s| !s.is_empty() && team_archived.is_none());
    let workspace_w = if workspace_name.is_empty() { 0.0 } else { measurer.measure_width(workspace_name, ui_tm.size, false, FontWeight::Regular) + 16.0 };
    let worktree_w = worktree_label.map_or(0.0, |lbl| 14.0 + measurer.measure_width(lbl, meta_tm.size, true, FontWeight::Regular) + 16.0);
    let chev_w = if is_empty { 0.0 } else { 16.0 };
    let archived = team_archived.unwrap_or_else(|| state.session.as_ref().is_some_and(|s| s.archived));
    let team_icon_w = if team_archived.is_some() { 20.0 } else { 0.0 };
    let archive_w = if archived { 16.0 } else { 0.0 };

    // The bar drops optional details one at a time until the title has room. A phone bar starts compact.
    let title_room = |d: TopbarDetails| {
        let mut right = rx;
        if !phone {
            right -= cmdk_width(d.keycap && !keys.hide_shortcuts) + 4.0;
        }
        if danger {
            right -= danger_label_w + button_gap;
        }
        if changes.files > 0 {
            right -= pointer_size(topbar_pill_width(measurer, &changes_parts(true, d.diff_counts)), tablet_touch) + 4.0;
        }
        right -= process_reserved;
        let branch_w = if branch_count > 1 {
            topbar_pill_width(measurer, &branch_parts(branch_icon, d.branch_name.then_some(branch_name), pal.fg2, Some(branch_count_part))) + 12.0
        } else {
            12.0
        };
        right - lx - branch_w - if d.workspace { workspace_w } else { 0.0 } - if d.worktree { worktree_w } else { 0.0 }
            - archive_w - chev_w - team_icon_w - 12.0
    };
    let title_need = measurer.measure_width(session_title, ui_tm.size, false, FontWeight::Medium).min(TITLE_MIN_W);
    let details = if phone {
        TopbarDetails::COMPACT
    } else {
        TopbarDetails::LEVELS.into_iter().find(|&d| title_room(d) >= title_need).unwrap_or(TopbarDetails::COMPACT)
    };
    let compact = details == TopbarDetails::COMPACT;

    // `⌘K` Omni-Palette chip
    if !phone {
        let show_keycap = !keys.hide_shortcuts && details.keycap;
        let content = cmdk_content(show_keycap);
        let cmdk_w = cmdk_width(show_keycap);
        let cmdk_rect = pill_rect(rx - cmdk_w, cy, cmdk_w);
        crate::ui::chip::chip_frame(scene, pal, cmdk_rect, "topbar:cmdk", false);
        let mut row = InlineRow::centered(cmdk_rect.snap(scene.dpr()), content, CHIP_GAP);
        draw_search_icon(scene, row.take_left(SEARCH_ICON).centered(SEARCH_ICON, SEARCH_ICON), pal.fg2);
        if show_keycap {
            label_in(scene, row.take_left(key_w), &cmdk_key, pal.fg3, meta_tm, FontWeight::Regular, TextAlign::Left);
        }
        hit(scene, hit_rect(cmdk_rect), "topbar:cmdk", "");
        rx = cmdk_rect.x - 4.0;
    }

    let slot = |right| Rect::new(right - TOUCH_TARGET, cy - TOUCH_TARGET * 0.5, TOUCH_TARGET, TOUCH_TARGET);
    if danger {
        // A compact bar keeps the icon and moves the words into the tooltip.
        let danger_slot = phone || (compact && tablet_touch);
        let danger_text = if compact { "" } else { danger_label };
        let dw = if compact { 28.0 } else { danger_label_w };
        let d_rect = Rect::new(rx - if danger_slot { (TOUCH_TARGET + dw) * 0.5 } else { dw }, cy - BADGE_H * 0.5, dw, BADGE_H);
        badge(scene, measurer, d_rect, danger_text, danger_style);
        if !compact {
            hit(scene, hit_rect(d_rect), "topbar:danger_badge", "");
        } else {
            hit_with_tooltip(scene, if danger_slot { slot(rx) } else { d_rect }, "topbar:danger_badge", "", danger_label, None);
        }
        rx = if danger_slot { slot(rx).x } else { d_rect.x } - button_gap;
    }

    let compact_process = phone && process_opacity > 0.0;
    let compact_title_space = 60.0 + 28.0 + if branch_count > 1 { 54.0 } else { 0.0 };

    // Changes pill `[± N  +A −D]` (only when `changes.files > 0`)
    if phone && !danger && !compact_process && changes.files > 0 && rx - lx - TOUCH_TARGET >= bar.w * 0.4 {
        let r = slot(rx);
        let tip = crate::tokens::counted(changes.files, "changed file");
        compact_count(scene, pal, measurer, r, IconId::Diff, changes.files, changes.reviewing, changes_open,
            "topbar:changes", &tip, true);
        rx = r.x;
    } else if !phone && changes.files > 0 {
        let counted_width = topbar_pill_width(measurer, &changes_parts(true, false));
        let icon_only = compact && process_reserved > 0.0
            && rx - lx - counted_width - 4.0 - process_reserved < compact_title_space;
        let parts = changes_parts(!icon_only, details.diff_counts);
        let cw = pointer_size(topbar_pill_width(measurer, &parts), tablet_touch);
        let c_rect = pill_rect(rx - cw, cy, cw);
        topbar_pill(scene, pal, measurer, c_rect, &parts, "topbar:changes", changes_open);
        hit(scene, hit_rect(c_rect), "topbar:changes", "");
        rx = c_rect.x - 4.0;
    }

    let process_anchor = if compact_process {
        let r = slot(rx);
        scene.push_layer(process_opacity, 1.0, (r.x, r.y), (0.0, 0.0));
        compact_count(scene, pal, measurer, r, IconId::Terminal, process_count, None, process_open,
            "proc:toggle", &crate::proc_popover::process_count(process_count), has_processes);
        scene.pop_layer();
        rx = r.x;
        Some(r)
    } else if !phone && process_opacity > 0.0 {
        let chip = pill_rect(rx - process_width, cy, process_width);
        scene.push_layer(process_opacity, 1.0, (chip.x, chip.y), (0.0, 0.0));
        topbar_pill(scene, pal, measurer, chip, &process_parts, "proc:toggle", process_open);
        scene.pop_layer();
        if has_processes {
            hit_with_tooltip(scene, hit_rect(chip), "proc:toggle", "", crate::proc_popover::process_count(process_count), None);
        }
        rx = chip.x - 4.0;
        Some(chip)
    } else { None };

    // 3. Branch chip (only if `branch_count > 1`), placed after breadcrumb
    let branch_compact = compact && process_reserved > 0.0
        && rx - lx - 47.0 - 7.0 < 88.0;
    let branch_count_part = (!branch_compact).then_some(branch_count_part);
    let branch_chip_w = if !phone && branch_count > 1 {
        topbar_pill_width(measurer, &branch_parts(branch_icon, details.branch_name.then_some(branch_name), pal.fg2, branch_count_part))
    } else {
        0.0
    };
    let branch_chip_w = if tablet_touch && branch_chip_w > 0.0 {
        branch_chip_w.clamp(TOUCH_TARGET, (rx - lx - 7.0 - TOUCH_TARGET).max(TOUCH_TARGET))
    } else {
        branch_chip_w
    };

    // 4. Breadcrumb `workspace / [branch] / title ▾`
    let compact_processes = compact && process_reserved > 0.0;
    let max_crumb_w = if phone {
        (rx - lx).max(0.0)
    } else if compact_processes || tablet_touch {
        (rx - lx - branch_chip_w - if branch_count > 1 { 7.0 } else { 0.0 }).max(0.0)
    } else {
        (rx - lx - branch_chip_w - 12.0).max(0.0)
    };
    let ws_text = if details.workspace { workspace_name } else { "" };
    let ws_w = if details.workspace { workspace_w } else { 0.0 };
    let wt_label = worktree_label.filter(|_| details.worktree);
    let wt_w = if wt_label.is_some() { worktree_w } else { 0.0 };
    let title_floor = if phone || compact_processes || tablet_touch || compact { 0.0 } else { 40.0 };
    let title_max_w = (max_crumb_w - ws_w - wt_w - archive_w - chev_w - team_icon_w - 12.0).max(title_floor);
    let clipped_title = truncate_end(measurer, session_title, ui_tm.size, false, FontWeight::Medium, title_max_w);
    let title_w = measurer.measure_width(&clipped_title, ui_tm.size, false, FontWeight::Medium);
    let crumb_w = pointer_size(6.0 + ws_w + wt_w + archive_w + team_icon_w + title_w + chev_w + 6.0,
        tablet_touch).min(max_crumb_w);
    let crumb_rect = if phone { Rect::new(lx, bar.y, max_crumb_w, bar.h) }
        else { Rect::new(lx, cy - 14.0, crumb_w, 28.0) };
    if crumb_rect.w > 0.0 {
        let crumb_motion = scene.motion("topbar:crumb");
        if crumb_motion.hover > 0.0 {
            scene.fill_rect(crumb_rect, pal.hover.faded(crumb_motion.hover), R_CHIP);
        }
        scene.mark_hit_styled("topbar:crumb");

        // Every crumb part takes the full crumb height, so text and icons share one center line.
        let line = |x: f32, w: f32| Rect::new(x, crumb_rect.y, w, crumb_rect.h);
        let separator = |scene: &mut SceneBuilder, x: f32| {
            label_in(scene, line(x, 10.0), "/", pal.fg3, ui_tm, FontWeight::Regular, TextAlign::Left);
        };
        let mut cx = crumb_rect.x + 6.0;
        if !ws_text.is_empty() {
            let ws_text_w = measurer.measure_width(ws_text, ui_tm.size, false, FontWeight::Regular);
            label_in(scene, line(cx, ws_text_w), ws_text, pal.fg2, ui_tm, FontWeight::Regular, TextAlign::Left);
            cx += ws_text_w + 6.0;
            separator(scene, cx);
            cx += 10.0;
        }
        if let Some(wt) = wt_label {
            let wt_start = cx;
            scene.icon(IconId::Fork, line(cx, 12.0).centered(12.0, 12.0), pal.fg3, ICON_STROKE);
            cx += 14.0;
            let wt_text_w = measurer.measure_width(wt, meta_tm.size, true, FontWeight::Regular);
            label_in(scene, line(cx, wt_text_w), wt, pal.fg3, meta_tm, FontWeight::Regular, TextAlign::Left);
            hit_with_tooltip(
                scene,
                Rect::new(wt_start - 2.0, cy - 11.0, 14.0 + wt_text_w + 4.0, 22.0),
                "topbar:worktree_info",
                "",
                format!("Worktree from {wt}"),
                None,
            );
            cx += wt_text_w + 6.0;
            separator(scene, cx);
            cx += 10.0;
        }
        let archive_icon = if archived {
            let icon = line(cx, 12.0).centered(12.0, 12.0);
            scene.icon(IconId::Box, icon, pal.fg3, ICON_STROKE);
            cx += archive_w;
            Some(icon)
        } else {
            None
        };
        if team_archived.is_some() {
            scene.icon(IconId::Team, line(cx, 14.0).centered(14.0, 14.0), pal.fg2, ICON_STROKE);
            cx += team_icon_w;
        }
        label_in(scene, line(cx, title_max_w), &clipped_title, pal.fg1, ui_tm, FontWeight::Medium, TextAlign::Left);
        cx += title_w + 6.0;
        if !is_empty {
            scene.icon(IconId::ChevDown, line(cx, 12.0).centered(12.0, 12.0), pal.fg3, ICON_STROKE);
        }
        hit(scene, hit_rect(crumb_rect), "topbar:crumb", "");
        if let Some(icon) = archive_icon {
            scene.mark_hit_styled("topbar:crumb:archived");
            hit_with_tooltip(scene, icon, "topbar:crumb", "archived", "Archived", None);
        }
        lx = crumb_rect.right() + 7.0;
    }

    if !phone && branch_count > 1 && lx + branch_chip_w <= rx + 0.01 {
        let b_rect = pill_rect(lx, cy, branch_chip_w);
        // A touch pill clamped below its natural width shortens the branch name to fit.
        let spare = b_rect.w - topbar_pill_width(measurer, &branch_parts(branch_icon, Some(""), pal.fg2, branch_count_part));
        let name = if tablet_touch && details.branch_name {
            truncate_end(measurer, branch_name, meta_tm.size, true, FontWeight::Regular, spare.max(0.0))
        } else {
            branch_name.to_owned()
        };
        topbar_pill(scene, pal, measurer, b_rect, &branch_parts(branch_icon, details.branch_name.then_some(name.as_str()), pal.fg2, branch_count_part), "topbar:branch", tree_open);
        scene.push_hit(vf_gpui::input::HitRegion {
            id: "topbar:branch".to_owned(),
            rect: hit_rect(b_rect),
            cursor: vf_gpui::input::CursorKind::Pointer,
            action: "topbar:branch".to_owned(),
            payload: branch_id.to_owned(),
        });
    }

    (bar, process_anchor)
}

/// The parts of the branch pill: the fork icon, the branch name when shown and the branch count when shown.
fn branch_parts<'a>(icon: PillPart<'a>, name: Option<&'a str>, ink: Color, count: Option<PillPart<'a>>) -> Vec<PillPart<'a>> {
    let mut parts = vec![icon];
    parts.extend(name.map(|text| PillPart::Text { text, color: ink }));
    parts.extend(count);
    parts
}

/// Narrowest title the top bar keeps before it drops an optional detail.
const TITLE_MIN_W: f32 = 120.0;

/// The optional top bar details that show. A bar short of room drops them in the order of
/// `LEVELS`, and a bar that still has no room turns compact: the danger badge keeps only its icon,
/// and the changes and branch pills may drop their counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TopbarDetails {
    keycap: bool,
    worktree: bool,
    branch_name: bool,
    diff_counts: bool,
    workspace: bool,
}

impl TopbarDetails {
    const ALL: Self = Self { keycap: true, worktree: true, branch_name: true, diff_counts: true, workspace: true };
    const COMPACT: Self = Self { keycap: false, worktree: false, branch_name: false, diff_counts: false, workspace: false };
    const LEVELS: [Self; 5] = [
        Self::ALL,
        Self { keycap: false, ..Self::ALL },
        Self { keycap: false, worktree: false, ..Self::ALL },
        Self { keycap: false, worktree: false, branch_name: false, ..Self::ALL },
        Self { workspace: true, ..Self::COMPACT },
    ];
}

/// Side of the drawn search glyph box.
pub(crate) const SEARCH_ICON: f32 = 14.0;

/// A top bar pill frame of `w` centered on `cy`.
fn pill_rect(x: f32, cy: f32, w: f32) -> Rect {
    Rect::new(x, cy - TOPBAR_PILL_H * 0.5, w, TOPBAR_PILL_H)
}

/// Icon side and icon to count gap in a phone count pill.
const COMPACT_ICON: f32 = 11.0;
const COMPACT_GAP: f32 = 4.0;

#[allow(clippy::too_many_arguments)]
fn compact_count(
    scene: &mut SceneBuilder, pal: &Palette2026, measurer: &dyn TextMeasurer, target: Rect,
    icon: IconId, count: usize, spinner: Option<u16>, selected: bool, action: &str, tip: &str, clickable: bool,
) {
    let tm = TypeRole::mono_meta();
    let label = if count > 99 { "99+".to_owned() } else { count.to_string() };
    let label_w = measurer.measure_width(&label, tm.size, true, FontWeight::Regular);
    let face = Rect::new(target.x + 2.0, target.center_y() - TOPBAR_PILL_H * 0.5, target.w - 4.0, TOPBAR_PILL_H);
    chip::chip_frame(scene, pal, face, action, selected);
    let mut row = InlineRow::centered(face, COMPACT_ICON + COMPACT_GAP + label_w, COMPACT_GAP);
    let mark = row.take_left(COMPACT_ICON);
    if let Some(phase) = spinner {
        scene.spinner(mark.x + mark.w * 0.5, mark.center_y(), 5.0, pal.activity, f32::from(phase));
    } else {
        scene.icon(icon, mark.centered(COMPACT_ICON, COMPACT_ICON), pal.fg2, ICON_STROKE);
    }
    label_in(scene, row.take_left(label_w), label, pal.fg1, tm, FontWeight::Regular, TextAlign::Left);
    if clickable {
        hit_with_tooltip(scene, target, action, "", tip, None);
    }
}

pub(crate) fn draw_search_icon(scene: &mut SceneBuilder, rect: Rect, color: vf_gpui::theme::Color) {
    let r = rect.w * 0.32;
    let cx = rect.x + rect.w * 0.42;
    let cy = rect.y + rect.h * 0.42;
    let circle = vf_gpui::scene::PathData::new().arc(cx, cy, r, 0.0, 360.0);
    scene.path(&circle, color, Some(1.4));
    scene.line(
        cx + r * 0.72,
        cy + r * 0.72,
        rect.right() - 1.5,
        rect.bottom() - 1.5,
        color,
        1.4,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::scene::{DrawCommand, SceneFrame};
    use vf_gpui::text::CachedTextMeasurer;

    fn render(measure: &dyn TextMeasurer, changes: &TopbarChanges, viewport_w: f32, coarse: bool, processes: usize) -> SceneFrame {
        let pal = Palette2026::light();
        let state = ClientState::new(false);
        let mut scene = SceneBuilder::new(viewport_w, 200.0, 2.0);
        render_topbar(&mut scene, &pal, measure, &state, None, Some(true), "vesperforge", "Fix the retry loop", "main",
            "main", 2, false, changes, (processes, if processes > 0 { 1.0 } else { 0.0 }, false, true), false, false, false,
            false, Rect::new(0.0, 0.0, viewport_w, 0.0), viewport_w, coarse, Keycaps::default().with_hover(!coarse));
        scene.finish()
    }

    /// Horizontal extent and vertical center of each text, icon and spinner whose center lies in `face`.
    fn parts_in(frame: &SceneFrame, measure: &dyn TextMeasurer, face: Rect) -> Vec<(f32, f32, f32)> {
        frame.commands.iter().filter_map(|cmd| match cmd {
            DrawCommand::Text { x, y, text, size, mono, weight, line_height, align, .. } => {
                let weight = if *weight == FontWeight::Medium as u16 { FontWeight::Medium } else { FontWeight::Regular };
                let w = measure.measure_width(text, *size, *mono, weight);
                let left = match align { TextAlign::Left => *x, TextAlign::Center => x - w * 0.5, TextAlign::Right => x - w };
                Some((left, left + w, y + line_height * 0.5))
            }
            DrawCommand::Icon { id, rect, .. } => {
                let (left, right) = chip::pill_icon_ink(*id, *rect);
                Some((left, right, rect.center_y()))
            }
            DrawCommand::Spinner { cx, cy, radius, .. } => Some((cx - radius, cx + radius, *cy)),
            // The search glyph ends its handle 1.5px inside its box.
            DrawCommand::Line { x2, y2, .. } => Some((x2 + 1.5 - SEARCH_ICON, x2 + 1.5, y2 + 1.5 - SEARCH_ICON * 0.5)),
            _ => None,
        }).filter(|p| {
            let cx = (p.0 + p.1) * 0.5;
            cx > face.x && cx < face.right() && p.2 > face.y && p.2 < face.bottom()
        }).collect()
    }

    fn assert_centered(label: &str, parts: &[(f32, f32, f32)], face: Rect) {
        assert!(!parts.is_empty(), "{label} paints nothing");
        let left = parts.iter().map(|p| p.0).fold(f32::MAX, f32::min);
        let right = parts.iter().map(|p| p.1).fold(f32::MIN, f32::max);
        assert!(((left - face.x) - (face.right() - right)).abs() <= 0.5, "{label} margins {left} {right} in {face:?}");
        for part in parts {
            assert!((part.2 - face.center_y()).abs() <= 0.25, "{label} part off center {part:?} in {face:?}");
        }
    }

    fn face_of(frame: &SceneFrame, action: &str) -> Rect {
        let hit = frame.hit_regions.iter().find(|h| h.action == action).unwrap_or_else(|| panic!("{action} hit"));
        let cy = hit.rect.center_y();
        Rect::new(hit.rect.x, cy - BADGE_H * 0.5, hit.rect.w, BADGE_H).snap(2.0)
    }

    #[test]
    fn changes_pill_keeps_only_shown_counts_and_centers_them() {
        let measure = CachedTextMeasurer::new();
        for (added, removed, hidden) in [(12, 0, "−0"), (0, 3, "+0"), (12, 3, "")] {
            let changes = TopbarChanges { files: 3, added, removed, reviewing: None };
            let frame = render(&measure, &changes, 1440.0, false, 0);
            let face = face_of(&frame, "topbar:changes");
            let parts = parts_in(&frame, &measure, face);
            assert_centered(&format!("changes +{added} −{removed}"), &parts, face);
            assert!(!frame.commands.iter().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text == hidden)));
        }
        // A tablet top bar that has room only for the icon widens the pill to the touch size and
        // keeps the icon in its middle.
        let changes = TopbarChanges { files: 3, added: 12, removed: 3, reviewing: None };
        let mut checked = 0;
        for w in (480..900).step_by(10) {
            let frame = render(&measure, &changes, w as f32, true, 2);
            let face = face_of(&frame, "topbar:changes");
            let parts = parts_in(&frame, &measure, face);
            if face.w == TOUCH_TARGET && parts.len() == 1 {
                assert_centered("icon-only changes", &parts, face);
                checked += 1;
            }
        }
        assert!(checked > 0, "some tablet width shows the icon-only pill");
    }

    fn texts(frame: &SceneFrame) -> Vec<String> {
        frame.commands.iter().filter_map(|cmd| match cmd {
            DrawCommand::Text { text, .. } => Some(text.clone()),
            _ => None,
        }).collect()
    }

    #[test]
    fn a_mouse_bar_keeps_every_detail_wherever_the_title_has_room() {
        let measure = CachedTextMeasurer::new();
        let changes = TopbarChanges { files: 3, added: 39, removed: 1, reviewing: None };
        let cmdk = Keycaps::default().chord("Mod+K");
        let details = ["vesperforge", "Full access", "+39", "−1", "Fix the retry loop", cmdk.as_str()];
        for w in [800.0, 960.0, 1440.0] {
            let shown = texts(&render(&measure, &changes, w, false, 0));
            for detail in details {
                assert!(shown.iter().any(|t| t == detail), "{w}: {detail} missing from {shown:?}");
            }
        }
        // A phone bar is compact: the danger badge keeps its icon and the crumb keeps the title.
        let phone = render(&measure, &changes, 390.0, true, 0);
        let shown = texts(&phone);
        for hidden in ["vesperforge", "Full access", "+39", cmdk.as_str()] {
            assert!(!shown.iter().any(|t| t == hidden), "390: {hidden} in {shown:?}");
        }
        assert_eq!(phone.tooltips["topbar:danger_badge"].label, "Full access");
    }

    #[test]
    fn a_short_bar_drops_details_in_order_and_never_overlaps() {
        let measure = CachedTextMeasurer::new();
        let changes = TopbarChanges { files: 3, added: 39, removed: 1, reviewing: None };
        let cmdk = Keycaps::default().chord("Mod+K");
        // Each detail, in the order the bar drops it.
        let order = [cmdk.as_str(), "main", "+39", "vesperforge"];
        let mut last_dropped = 0;
        for w in (480..=960).rev().step_by(8) {
            for coarse in [false, true] {
                let frame = render(&measure, &changes, w as f32, coarse, 2);
                let shown = texts(&frame);
                let dropped = order.iter().take_while(|d| !shown.iter().any(|t| t == *d)).count();
                assert!(order[dropped..].iter().all(|d| shown.iter().any(|t| t == *d)), "{w} coarse={coarse}: {shown:?}");
                if !coarse {
                    assert!(dropped >= last_dropped, "{w}: a narrower bar shows more");
                    last_dropped = dropped;
                }
                let parts: Vec<Rect> = ["topbar:crumb", "topbar:branch", "proc:toggle", "topbar:changes", "topbar:danger_badge",
                    "topbar:cmdk", "topbar:details", "ring0:toggle_host_menu"].iter()
                    .filter_map(|a| frame.hit_regions.iter().find(|h| h.action == *a)).map(|h| h.rect).collect();
                for pair in parts.windows(2) {
                    assert!(pair[0].right() <= pair[1].x + 0.01, "{w} coarse={coarse}: {pair:?} overlap");
                }
            }
        }
        assert!(last_dropped > 0, "some width drops a detail");

        // Docked Run Rail leaves a narrow topbar (`352..=480`) beside `RAIL_WIDTH`.
        let dense = TopbarChanges { files: 12, added: 39, removed: 1, reviewing: None };
        let pal = Palette2026::light();
        let state = ClientState::new(false);
        for w in (352..=480).step_by(8) {
            let vw = w as f32 + crate::tokens::RAIL_WIDTH;
            for processes in [0usize, 2] {
                for coarse in [false, true] {
                    let bar = Rect::new(crate::tokens::RAIL_WIDTH, 0.0, w as f32, height(vw, coarse));
                    let mut scene = SceneBuilder::new(vw, 200.0, 2.0);
                    render_topbar(
                        &mut scene, &pal, &measure, &state, None, Some(true),
                        "vesperforge", "Fix the retry loop", "main", "main", 12, false,
                        &dense, (processes, if processes > 0 { 1.0 } else { 0.0 }, false, true),
                        true, false, false, false,
                        Rect::new(bar.x, bar.y, bar.w, 0.0), vw, coarse, Keycaps::default().with_hover(!coarse),
                    );
                    let frame = scene.finish();
                    let parts: Vec<Rect> = [
                        "topbar:sidebar", "topbar:crumb", "topbar:branch", "proc:toggle",
                        "topbar:changes", "topbar:danger_badge", "topbar:cmdk",
                        "topbar:details", "ring0:toggle_host_menu",
                    ]
                    .iter()
                    .filter_map(|a| frame.hit_regions.iter().find(|h| h.action == *a))
                    .map(|h| h.rect)
                    .collect();
                    for rect in &parts {
                        assert!(
                            rect.x >= bar.x - 0.01 && rect.right() <= bar.right() + 0.01,
                            "docked w={w} proc={processes} coarse={coarse}: {rect:?} outside {bar:?}",
                        );
                    }
                    for pair in parts.windows(2) {
                        assert!(
                            pair[0].right() <= pair[1].x + 0.01,
                            "docked w={w} proc={processes} coarse={coarse}: {pair:?} overlap",
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn full_access_badge_and_search_pill_center_their_content() {
        let measure = CachedTextMeasurer::new();
        let frame = render(&measure, &TopbarChanges::default(), 1440.0, false, 2);
        for action in ["topbar:danger_badge", "topbar:cmdk", "proc:toggle"] {
            let face = face_of(&frame, action);
            assert_centered(action, &parts_in(&frame, &measure, face), face);
        }
    }
}
