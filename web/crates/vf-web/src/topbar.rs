use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder, TextAlign};
use vf_gpui::text::TextMeasurer;

use crate::layout_row::{CHIP_GAP, CHIP_H, ICON_BOX_16};
use crate::state::{ClientState, PermissionMode};
use crate::tokens::{
    HAIRLINE, NARROW_BREAKPOINT, PHONE_BREAKPOINT, Palette2026, R_CHIP, RectExt, TOPBAR_H, TOPBAR_H_NARROW, TOUCH_TARGET, TypeRole,
    pointer_size, truncate_end,
};
use crate::ui::{ButtonHit, ButtonKind, ButtonStyle, chip, icon_button};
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
    if coarse || viewport_w < NARROW_BREAKPOINT { TOPBAR_H_NARROW } else { TOPBAR_H }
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
    let narrow = viewport_w < NARROW_BREAKPOINT;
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
    let mono_tm = TypeRole::Mono.metrics();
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

    // `⌘K` Omni-Palette chip
    if !phone {
        let cmdk_key = keys.chord("Mod+K");
        let show_keycap = !keys.hide_shortcuts && !narrow;
        let cmdk_w = pointer_size(if !show_keycap {
            34.0
        } else {
            9.0 + 16.0 + 6.0 + measurer.measure_width(&cmdk_key, meta_tm.size, true) + 9.0
        }, tablet_touch);
        let cmdk_rect = Rect::new(rx - cmdk_w, cy - 13.0, cmdk_w, 26.0);
        crate::ui::chip::chip_frame(scene, pal, cmdk_rect, "topbar:cmdk", false);
        let search_x = if show_keycap { cmdk_rect.x + 10.0 } else { cmdk_rect.x + (cmdk_w - 14.0) * 0.5 };
        draw_search_icon(scene, Rect::new(search_x, cy - 7.0, 14.0, 14.0), pal.fg2);
        if show_keycap {
            let key_rect = Rect::new(cmdk_rect.x + 28.0, cy - 9.0, cmdk_w - 32.0, 18.0);
            scene.label(key_rect, &cmdk_key, pal.fg3, meta_tm.size, true, FontWeight::Regular, TextAlign::Center);
        }
        hit(scene, hit_rect(cmdk_rect), "topbar:cmdk", "");
        rx = cmdk_rect.x - 4.0;
    }

    // Conditional Ring 0 Danger Pill: ONLY when `Full access` or `Safe mode`!
    let full_access = team_full_access.unwrap_or_else(|| {
        team_archived.is_none() && state.permissions.as_ref().is_some_and(|p| p.mode == PermissionMode::FullAccess)
    });
    let danger = state.safe_mode || full_access;
    let (process_count, process_opacity, process_open, has_processes) = processes;
    let slot = |right| Rect::new(right - TOUCH_TARGET, cy - TOUCH_TARGET * 0.5, TOUCH_TARGET, TOUCH_TARGET);
    if danger {
        let danger_label = if state.safe_mode {
            "Safe mode"
        } else {
            "Full access"
        };
        let danger_icon = if state.safe_mode {
            IconId::Shield
        } else {
            IconId::Warning
        };
        let danger_slot = phone || (narrow && tablet_touch);
        let dw = if narrow {
            28.0
        } else {
            pointer_size(8.0 + ICON_BOX_16 + CHIP_GAP
                + measurer.measure_weighted(danger_label, ui_tm.size, false, FontWeight::Medium) + 8.0,
                tablet_touch)
        };
        let d_rect = Rect::new(rx - if danger_slot { (TOUCH_TARGET + dw) * 0.5 } else { dw }, cy - chip::CHIP_H * 0.5, dw, chip::CHIP_H);
        chip::chip(scene, pal, d_rect, if narrow { "" } else { danger_label },
            Some(danger_icon), chip::ChipTone::Warning);
        if !narrow {
            hit(scene, hit_rect(d_rect), "topbar:danger_badge", "");
        } else {
            hit_with_tooltip(scene, if danger_slot { slot(rx) } else { d_rect }, "topbar:danger_badge", "", danger_label, None);
        }
        rx = if danger_slot { slot(rx).x } else { d_rect.x } - button_gap;
    }

    let compact_process = phone && process_opacity > 0.0;
    let process_label = process_count.to_string();
    let process_width = pointer_size(18.0 + ICON_BOX_16 + CHIP_GAP
        + measurer.measure_width(&process_label, mono_tm.size, true), tablet_touch);
    let process_reserved = if process_opacity > 0.0 { process_width + 4.0 } else { 0.0 };
    let narrow_title_space = 60.0 + 28.0 + if branch_count > 1 { 54.0 } else { 0.0 };

    // Changes chip `[± N  +A −D]` (only when `changes.files > 0`)
    if phone && !danger && !compact_process && changes.files > 0 && rx - lx - TOUCH_TARGET >= bar.w * 0.4 {
        let r = slot(rx);
        let tip = crate::tokens::counted(changes.files, "changed file");
        compact_count(scene, pal, measurer, r, IconId::Diff, changes.files, changes.reviewing, changes_open,
            "topbar:changes", &tip, true);
        rx = r.x;
    } else if !phone && changes.files > 0 {
        let count_str = format!("{}", changes.files);
        let add_str = format!("+{}", changes.added);
        let del_str = format!("−{}", changes.removed);
        let narrow_width = 18.0 + ICON_BOX_16 + CHIP_GAP + measurer.measure_width(&count_str, mono_tm.size, true);
        let icon_only = narrow && process_reserved > 0.0
            && rx - lx - narrow_width - 4.0 - process_reserved < narrow_title_space;
        let cw = if icon_only {
            34.0
        } else if narrow {
            narrow_width
        } else {
            9.0 + ICON_BOX_16
                + CHIP_GAP
                + measurer.measure_width(&count_str, mono_tm.size, true)
                + 6.0
                + measurer.measure_width(&add_str, mono_tm.size, true)
                + 5.0
                + measurer.measure_width(&del_str, mono_tm.size, true)
                + 10.0
        };
        let cw = pointer_size(cw, tablet_touch);
        let c_rect = Rect::new(rx - cw, cy - CHIP_H * 0.5, cw, CHIP_H);
        crate::ui::chip::chip_frame(scene, pal, c_rect, "topbar:changes", changes_open);
        let mut cx = c_rect.x + 9.0;
        if let Some(phase) = changes.reviewing {
            scene.spinner(cx + 8.0, cy, 5.5, pal.activity, f32::from(phase));
        } else {
            draw_plus_minus_icon(scene, Rect::new(cx + 1.0, cy - 7.0, 14.0, 14.0), if changes_open { pal.fg1 } else { pal.fg2 });
        }
        cx += ICON_BOX_16 + CHIP_GAP;
        if !icon_only {
            scene.text(
                cx,
                cy - mono_tm.line_height * 0.5,
                &count_str,
                pal.fg1,
                mono_tm.size,
                mono_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                None,
            );
            cx += measurer.measure_width(&count_str, mono_tm.size, true) + 6.0;
        }
        if !narrow {
            if changes.added > 0 {
                scene.text(
                    cx,
                    cy - mono_tm.line_height * 0.5,
                    &add_str,
                    pal.green,
                    mono_tm.size,
                    mono_tm.line_height,
                    true,
                    FontWeight::Regular,
                    false,
                    None,
                );
                cx += measurer.measure_width(&add_str, mono_tm.size, true) + 5.0;
            }
            if changes.removed > 0 {
                scene.text(
                    cx,
                    cy - mono_tm.line_height * 0.5,
                    &del_str,
                    pal.red,
                    mono_tm.size,
                    mono_tm.line_height,
                    true,
                    FontWeight::Regular,
                    false,
                    None,
                );
            }
        }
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
        let chip = Rect::new(rx - process_width, cy - CHIP_H * 0.5, process_width, CHIP_H);
        scene.push_layer(process_opacity, 1.0, (chip.x, chip.y), (0.0, 0.0));
        crate::ui::chip::chip_frame(scene, pal, chip, "proc:toggle", process_open);
        scene.icon(IconId::Terminal, Rect::new(chip.x + 9.0, cy - 8.0, 16.0, 16.0),
            pal.fg2, ICON_STROKE);
        scene.text(chip.x + 9.0 + ICON_BOX_16 + CHIP_GAP, cy - mono_tm.line_height * 0.5,
            &process_label, pal.fg1, mono_tm.size, mono_tm.line_height, true, FontWeight::Regular, false, None);
        scene.pop_layer();
        if has_processes {
            hit_with_tooltip(scene, hit_rect(chip), "proc:toggle", "", crate::proc_popover::process_count(process_count), None);
        }
        rx = chip.x - 4.0;
        Some(chip)
    } else { None };

    // 3. Branch chip (only if `branch_count > 1`), placed after breadcrumb
    let branch_compact = narrow && process_reserved > 0.0
        && rx - lx - 47.0 - 7.0 < 88.0;
    let branch_chip_w = if !phone && branch_count > 1 {
        let count_s = format!("{branch_count}");
        if narrow {
            if branch_compact { 32.0 } else { 47.0 }
        } else {
            10.0 + 16.0
                + 6.0
                + measurer.measure_width(branch_name, mono_tm.size, true)
                + 6.0
                + measurer.measure_width(&count_s, meta_tm.size, true)
                + 10.0
        }
    } else {
        0.0
    };
    let branch_chip_w = if tablet_touch && branch_chip_w > 0.0 {
        branch_chip_w.clamp(TOUCH_TARGET, (rx - lx - 7.0 - TOUCH_TARGET).max(TOUCH_TARGET))
    } else {
        branch_chip_w
    };

    // 4. Breadcrumb `workspace / [branch] / title ▾`
    let narrow_processes = narrow && process_reserved > 0.0;
    let max_crumb_w = if phone {
        (rx - lx).max(0.0)
    } else if narrow_processes || tablet_touch {
        (rx - lx - branch_chip_w - if branch_count > 1 { 7.0 } else { 0.0 }).max(0.0)
    } else {
        (rx - lx - branch_chip_w - 12.0).max(80.0)
    };
    let ws_text = if narrow { "" } else { workspace_name };
    let ws_w = if ws_text.is_empty() {
        0.0
    } else {
        measurer.measure_width(ws_text, ui_tm.size, false) + 16.0
    };
    let wt_label = if narrow || team_archived.is_some() {
        None
    } else {
        state
            .worktree_info
            .as_ref()
            .filter(|w| w.kind == vf_harness_proto::workspace::IsolationKind::Worktree)
            .and_then(|w| w.source_label.as_deref())
            .filter(|s| !s.is_empty())
    };
    let wt_w = wt_label.map_or(0.0, |lbl| {
        14.0 + measurer.measure_width(lbl, meta_tm.size, true) + 16.0
    });
    let chev_w = if is_empty { 0.0 } else { 16.0 };
    let archived = team_archived.unwrap_or_else(|| state.session.as_ref().is_some_and(|s| s.archived));
    let team_icon_w = if team_archived.is_some() { 20.0 } else { 0.0 };
    let archive_w = if archived { 16.0 } else { 0.0 };
    let title_floor = if phone || narrow_processes || tablet_touch { 0.0 } else { 40.0 };
    let title_max_w = (max_crumb_w - ws_w - wt_w - archive_w - chev_w - team_icon_w - 12.0).max(title_floor);
    let clipped_title = truncate_end(measurer, session_title, ui_tm.size, false, title_max_w);
    let title_w = measurer.measure_weighted(&clipped_title, ui_tm.size, false, FontWeight::Medium);
    let crumb_w = pointer_size(6.0 + ws_w + wt_w + archive_w + team_icon_w + title_w + chev_w + 6.0,
        tablet_touch).min(max_crumb_w);
    let crumb_rect = if phone { Rect::new(lx, bar.y, max_crumb_w, bar.h) }
        else { Rect::new(lx, cy - 14.0, crumb_w, 28.0) };
    let crumb_motion = scene.motion("topbar:crumb");
    if crumb_motion.hover > 0.0 {
        scene.fill_rect(crumb_rect, pal.hover.faded(crumb_motion.hover), R_CHIP);
    }
    scene.mark_hit_styled("topbar:crumb");

    let mut cx = crumb_rect.x + 6.0;
    if !ws_text.is_empty() {
        scene.text(
            cx,
            cy - ui_tm.line_height * 0.5,
            ws_text,
            pal.fg2,
            ui_tm.size,
            ui_tm.line_height,
            false,
            FontWeight::Regular,
            false,
            None,
        );
        cx += measurer.measure_width(ws_text, ui_tm.size, false) + 6.0;
        scene.text(
            cx,
            cy - ui_tm.line_height * 0.5,
            "/",
            pal.fg3,
            ui_tm.size,
            ui_tm.line_height,
            false,
            FontWeight::Regular,
            false,
            None,
        );
        cx += 10.0;
    }
    if let Some(wt) = wt_label {
        let wt_start = cx;
        scene.icon(
            IconId::Fork,
            Rect::new(cx, cy - 6.0, 12.0, 12.0),
            pal.fg3,
            ICON_STROKE,
        );
        cx += 14.0;
        let wt_text_w = measurer.measure_width(wt, meta_tm.size, true);
        scene.text(
            cx,
            cy - meta_tm.line_height * 0.5,
            wt,
            pal.fg3,
            meta_tm.size,
            meta_tm.line_height,
            true,
            FontWeight::Regular,
            false,
            None,
        );
        hit_with_tooltip(
            scene,
            Rect::new(wt_start - 2.0, cy - 11.0, 14.0 + wt_text_w + 4.0, 22.0),
            "topbar:worktree_info",
            "",
            format!("Worktree from {wt}"),
            None,
        );
        cx += wt_text_w + 6.0;
        scene.text(
            cx,
            cy - ui_tm.line_height * 0.5,
            "/",
            pal.fg3,
            ui_tm.size,
            ui_tm.line_height,
            false,
            FontWeight::Regular,
            false,
            None,
        );
        cx += 10.0;
    }
    let archive_icon = if archived {
        let icon = Rect::new(cx, cy - 6.0, 12.0, 12.0);
        scene.icon(IconId::Box, icon, pal.fg3, ICON_STROKE);
        cx += archive_w;
        Some(icon)
    } else {
        None
    };
    if team_archived.is_some() {
        scene.icon(IconId::Team, Rect::new(cx, cy - 7.0, 14.0, 14.0), pal.fg2, ICON_STROKE);
        cx += team_icon_w;
    }
    scene.text(
        cx,
        cy - ui_tm.line_height * 0.5,
        &clipped_title,
        pal.fg1,
        ui_tm.size,
        ui_tm.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(title_max_w),
    );
    cx += title_w + 6.0;
    if !is_empty {
        scene.icon(
            IconId::ChevDown,
            Rect::new(cx, cy - 6.0, 12.0, 12.0),
            pal.fg3,
            ICON_STROKE,
        );
    }
    hit(scene, hit_rect(crumb_rect), "topbar:crumb", "");
    if let Some(icon) = archive_icon {
        scene.mark_hit_styled("topbar:crumb:archived");
        hit_with_tooltip(scene, icon, "topbar:crumb", "archived", "Archived", None);
    }
    lx = crumb_rect.right() + 7.0;

    if !phone && branch_count > 1 {
        let b_rect = Rect::new(lx, cy - 13.0, branch_chip_w, 26.0);
        crate::ui::chip::chip_frame(scene, pal, b_rect, "topbar:branch", tree_open);
        let mut bx = b_rect.x + 8.0;
        scene.icon(
            IconId::Fork,
            Rect::new(bx, cy - 8.0, 16.0, 16.0),
            if tree_open { pal.fg1 } else { pal.fg2 },
            ICON_STROKE,
        );
        bx += 22.0;
        if !narrow {
            let name = if tablet_touch {
                let count_w = measurer.measure_width(&branch_count.to_string(), mono_tm.size, true);
                truncate_end(measurer, branch_name, mono_tm.size, true, (b_rect.w - 46.0 - count_w).max(0.0))
            } else {
                branch_name.to_owned()
            };
            scene.text(
                bx,
                cy - mono_tm.line_height * 0.5,
                &name,
                pal.fg2,
                mono_tm.size,
                mono_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                None,
            );
            bx += measurer.measure_width(&name, mono_tm.size, true) + 6.0;
        }
        if !branch_compact {
            scene.text(
                bx,
                cy - mono_tm.line_height * 0.5,
                format!("{branch_count}"),
                pal.fg3,
                mono_tm.size,
                mono_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                None,
            );
        }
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

#[allow(clippy::too_many_arguments)]
fn compact_count(
    scene: &mut SceneBuilder, pal: &Palette2026, measurer: &dyn TextMeasurer, target: Rect,
    icon: IconId, count: usize, spinner: Option<u16>, selected: bool, action: &str, tip: &str, clickable: bool,
) {
    let tm = TypeRole::mono_meta();
    let label = if count > 99 { "99+".to_owned() } else { count.to_string() };
    let label_w = measurer.measure_width(&label, tm.size, true);
    let cy = target.y + target.h * 0.5;
    let face = Rect::new(target.x + 2.0, cy - CHIP_H * 0.5, target.w - 4.0, CHIP_H);
    chip::chip_frame(scene, pal, face, action, selected);
    let x = target.x + (target.w - label_w - 15.0) * 0.5;
    if let Some(phase) = spinner {
        scene.spinner(x + 5.5, cy, 5.0, pal.activity, f32::from(phase));
    } else {
        scene.icon(icon, Rect::new(x, cy - 5.5, 11.0, 11.0), pal.fg2, ICON_STROKE);
    }
    scene.text(x + 15.0, cy - tm.line_height * 0.5, label, pal.fg1, tm.size, tm.line_height,
        true, FontWeight::Regular, false, None);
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

fn draw_plus_minus_icon(scene: &mut SceneBuilder, rect: Rect, color: vf_gpui::theme::Color) {
    let cx = rect.x + rect.w * 0.5;
    scene.line(cx, rect.y + 1.5, cx, rect.y + 6.5, color, 1.3);
    scene.line(rect.x + 3.0, rect.y + 4.0, rect.right() - 3.0, rect.y + 4.0, color, 1.3);
    scene.line(rect.x + 3.0, rect.bottom() - 2.5, rect.right() - 3.0, rect.bottom() - 2.5, color, 1.3);
}
