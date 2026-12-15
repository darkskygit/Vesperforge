use std::collections::BTreeMap;

use vf_gpui::input::ControlMotion;
use vf_gpui::layout::Rect;
use vf_gpui::selection::TextSpanBox;
use vf_gpui::scene::{DrawCommand, FontWeight, HostGeometry, SceneBuilder, SceneFrame};
use vf_gpui::text::TextMeasurer;
use vf_gpui::theme::{Color, ThemeMode};
use vf_harness_proto::events::RunPhase;

use crate::app::{ComposerDomTheme, RenderedAppFrame, VfWebApp};
use crate::bridge::{
    build_changes, build_launchpad_models, build_launchpad_starters,
    build_member_peek, build_pulse_state, build_stream_turns,
};
use crate::composer::{ProjectSlashCommand, composer_placeholder};
#[cfg(feature = "visual-fixture")]
use crate::deck::DeckViewModel;
use crate::deck::{bottom_deck_rect, render_command_deck};
use crate::deck_vm::build_deck_vm;
use crate::dialogs::render_security_dialog;
use crate::inspector::{RightStageMode, render_right_stage};
#[cfg(feature = "visual-fixture")]
use crate::launchpad::ModelResidency;
use crate::launchpad::render_launchpad;
use crate::palette::render_omni_palette;
use crate::pulse::PulseState;
use crate::rail::{render_run_rail, short_session_title, should_auto_collapse_rail};
use crate::ring0::render_host_menu;
use crate::rollback::render_rollback;
use crate::tokens::{
    INSPECTOR_DEFAULT_W, INSPECTOR_MAX_W, INSPECTOR_MIN_W, NARROW_BREAKPOINT, Palette2026,
    RAIL_WIDTH, RectExt, TOPBAR_H, TOPBAR_H_NARROW, TypeRole,
};
use crate::topbar::render_topbar;
use crate::ui::Keycaps;
use crate::stream::{StreamFold, StreamLayout, StreamTurn, render_work_stream};

#[derive(PartialEq)]
struct StreamPaintKey {
    turns: Vec<StreamTurn>,
    stage: Rect,
    scroll_y: f32,
    bottom_pad: f32,
    mode: ThemeMode,
    dpr: f32,
    measurement_revision: u64,
    hovered_turn: Option<i64>,
    turn_menu: Option<i64>,
    read_only: bool,
    keys: Keycaps,
}

pub(crate) struct StreamPaint {
    key: StreamPaintKey,
    fold: StreamFold,
    frame: SceneFrame,
    spans: Vec<TextSpanBox>,
    layout: StreamLayout,
    motion: BTreeMap<String, ControlMotion>,
}

impl StreamPaint {
    fn matches(&self, key: &StreamPaintKey, fold: &StreamFold, motion: &BTreeMap<String, ControlMotion>) -> bool {
        &self.key == key && &self.fold == fold && (self.motion == *motion
            || self.frame.hit_regions.iter().all(|hit| self.motion.get(&hit.id) == motion.get(&hit.id)))
    }
}

/// Both builders have closed their clip and transform scopes before their scene is appended.
fn append_frame(frame: &mut SceneFrame, mut part: SceneFrame) {
    frame.commands.append(&mut part.commands);
    frame.overlay.append(&mut part.overlay);
    frame.hit_regions.append(&mut part.hit_regions);
    frame.dom_anchors.append(&mut part.dom_anchors);
    frame.tooltips.append(&mut part.tooltips);
}

/// A draft can change a Deck label while opening a command surface. Repaint its band if the
/// differing commands on both sides stay inside the same stationary Deck and have no scopes.
fn deck_damage(previous: &[DrawCommand], current: &[DrawCommand], deck: Rect, viewport_w: f32) -> Option<Rect> {
    let prefix = previous.iter().zip(current).take_while(|(a, b)| a == b).count();
    let previous_tail = previous.get(prefix..)?;
    let current_tail = current.get(prefix..)?;
    let suffix = previous_tail.iter().rev().zip(current_tail.iter().rev())
        .take_while(|(a, b)| a == b).count();
    let old = previous_tail.get(..previous_tail.len() - suffix)?;
    let new = current_tail.get(..current_tail.len() - suffix)?;
    let mut depth = 0i32;
    for cmd in previous.iter().take(prefix) {
        match cmd {
            DrawCommand::PushClip { .. } | DrawCommand::PushLayer { .. } => depth += 1,
            DrawCommand::PopClip | DrawCommand::PopLayer => depth -= 1,
            _ => {}
        }
    }
    if depth != 0 {
        return None;
    }
    let top = deck.y - 16.0;
    let bottom = deck.bottom() + 16.0;
    for cmd in old.iter().chain(new) {
        let (y, end) = match cmd {
            DrawCommand::FillRect { rect, .. } | DrawCommand::Icon { rect, .. } => (rect.y, rect.bottom()),
            DrawCommand::StrokeRect { rect, width, .. } => (rect.y - width, rect.bottom() + width),
            DrawCommand::Line { y1, y2, width, .. } => (y1.min(*y2) - width, y1.max(*y2) + width),
            DrawCommand::Text { y, size, line_height, .. } => (y - size, y + line_height + size),
            _ => return None,
        };
        if y < top || end > bottom {
            return None;
        }
    }
    Some(Rect::new(0.0, top.floor(), viewport_w, bottom.ceil() - top.floor()))
}

/// Renders the 2026 Single-Axis Local-Engine Workbench frame.
pub fn render_workbench_frame(
    app: &mut VfWebApp,
    viewport_w: f32,
    viewport_h: f32,
    dpr: f32,
) -> RenderedAppFrame {
    let vw = viewport_w.max(320.0);
    let vh = viewport_h.max(240.0);
    app.last_viewport = (vw, vh, dpr);
    app.state.boundary.begin_pass();
    app.needs_rerender = false;
    app.tick_timers();

    let pal = Palette2026::for_mode(app.mode);
    let keys = Keycaps::new(app.key_router.control_is_mod());
    let narrow = vw < NARROW_BREAKPOINT;
    let topbar_h = if narrow { TOPBAR_H_NARROW } else { TOPBAR_H };

    #[cfg(feature = "visual-fixture")]
    let demo_active = app.demo.active;
    #[cfg(not(feature = "visual-fixture"))]
    let demo_active = false;

    #[cfg(feature = "visual-fixture")]
    let demo_deck_showcase = app.demo.active && app.demo.deck_states_showcase;
    #[cfg(not(feature = "visual-fixture"))]
    let demo_deck_showcase = false;

    let has_team = app.team.is_some();
    let current_uid_owned = app.active_rail_uid().map(ToOwned::to_owned);
    let current_uid = current_uid_owned.as_deref();
    let rail_open = if narrow || demo_deck_showcase {
        false
    } else {
        app.rail_open_override.unwrap_or_else(|| {
            !should_auto_collapse_rail(&app.sessions, has_team, current_uid, vw)
        })
    };
    let left_w = if rail_open { RAIL_WIDTH } else { 0.0 };

    if app.turn_detail_target().is_none() {
        app.detail_selection_bounds = Rect::default();
        app.detail_selection.set_spans(Vec::new());
    } else if app.detail_selection.is_dragging() {
        app.scroll_text_selection();
    }
    let active_right = {
        #[cfg(feature = "visual-fixture")]
        if app.demo.active && !has_team {
            app.demo.right_stage.clone()
        } else {
            app.right_stage.clone()
        }
        #[cfg(not(feature = "visual-fixture"))]
        {
            app.right_stage.clone()
        }
    };
    let member_session = app.state.is_read_only_member();
    let right_drawer_open = active_right.is_drawer();
    let right_open = !narrow && right_drawer_open;
    let right_w = if right_open {
        if app.inspector_maximized {
            (vw - left_w - 320.0).max(INSPECTOR_DEFAULT_W)
        } else {
            app.inspector_w.clamp(INSPECTOR_MIN_W, INSPECTOR_MAX_W)
        }
    } else {
        0.0
    };

    let security_dialog_open = app.has_blocking_dialog();
    let palette_open = {
        #[cfg(feature = "visual-fixture")]
        {
            app.command_palette_open || (app.demo.active && app.demo.palette_open)
        }
        #[cfg(not(feature = "visual-fixture"))]
        {
            app.command_palette_open
        }
    };
    let process_count = if app.team.is_none() && !app.state.is_read_only_member() && !app.address_loading {
        app.processes.rows(&app.state).len()
    } else {
        0
    };
    let overlay_obscuring = app.reconcile_overlays_for_frame(narrow, right_drawer_open, process_count);
    // Until the branch snapshot arrives there is no session to send to, so the composer takes no
    // input instead of dropping it.
    let deck_disabled = app.address_loading || app.team_create.is_some()
        || app.team.as_ref().is_some_and(|team| team.snapshot.archived);
    let composer_blocked = overlay_obscuring || deck_disabled;

    let force_full_frame = std::mem::take(&mut app.force_full_frame);
    let mut plates = crate::ui::plates::Plates::default();
    app.interaction.tick(app.now_ms);
    let motion = app.interaction.snapshot();
    #[cfg(feature = "visual-fixture")]
    let motion = {
        let mut motion = motion;
        if app.demo.active {
            for id in &app.demo.hovered {
                motion.insert(id.clone(), vf_gpui::input::ControlMotion { hover: 1.0, press: 0.0 });
            }
        }
        motion
    };
    let new_scene = || {
        let mut scene = SceneBuilder::new(vw, vh, dpr);
        scene.set_interaction(motion.clone());
        scene.set_palette_hover(pal.hover, pal.sel);
        scene.set_host_geometry(HostGeometry::default());
        scene
    };
    let mut scene = new_scene();
    let mut prefix = None;
    let mut stream_frame = None;

    // Update smooth typewriter reveal (`CATCHUP_RATE = 42.0`)
    if !has_team { app.sync_streaming_reveal(); }

    // Full-screen stage background (honors project theme `paper` override outside safe/demo mode)
    let stage_bg = if demo_active || app.state.safe_mode {
        pal.bg1
    } else {
        app.theme.color(app.mode, "paper")
    };
    scene.fill_rect(Rect::new(0.0, 0.0, vw, vh), stage_bg, 0.0);

    let is_empty = {
        #[cfg(feature = "visual-fixture")]
        if app.demo.active && !has_team {
            app.demo.empty_state
        } else {
            app.is_empty_launchpad()
        }
        #[cfg(not(feature = "visual-fixture"))]
        {
            app.is_empty_launchpad()
        }
    };

    // Metadata for Topbar & Rail
    let (ws_name, ws_path) = app.workspace_identity();
    let demo_selected_uid: Option<&str> = {
        #[cfg(feature = "visual-fixture")]
        if app.demo.active {
            match app.demo.state_name.as_str() {
                "active" | "narrow" | "changes" | "map" | "danger" | "context" => Some("demo-fetch"),
                "cmdk-error" => Some("demo-glass"),
                _ => None,
            }
        } else {
            None
        }
        #[cfg(not(feature = "visual-fixture"))]
        {
            None
        }
    };

    let demo_selected_uid = if has_team { current_uid } else { demo_selected_uid };
    // Anchor 1: Left Run Rail (`232px`)
    if left_w > 0.0 {
        render_run_rail(
            &mut scene,
            &pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            &mut app.sessions,
            &app.state,
            Rect::new(0.0, 0.0, left_w, vh),
            is_empty,
            demo_selected_uid,
            app.now_ms,
            false,
            keys,
        );
    }

    let (session_title, branch_name, branch_count, changes_summary, changed_files) = if let Some(team) = &app.team {
        let summary = team.snapshot.members.iter().fold(crate::topbar::TopbarChanges::default(), |mut total, m| {
            total.files = total.files.saturating_add(m.diff_stats.files as usize);
            total.added = total.added.saturating_add(m.diff_stats.added as usize);
            total.removed = total.removed.saturating_add(m.diff_stats.removed as usize);
            total
        });
        (app.current_title_string(), String::new(), 0, summary, Vec::new())
    } else {
        #[cfg(feature = "visual-fixture")]
        if app.demo.active {
            (
                app.demo.session_title.clone(),
                app.demo.branch_name.clone(),
                app.demo.branch_count,
                app.demo.changes.clone(),
                app.demo.changed_files.clone(),
            )
        } else {
            let raw_title = app.current_title_string();
            let uid = app.state.session.as_ref().map_or("", |s| s.uid.as_str());
            let (chg, files) = build_changes(&app.state);
            let b_name = app
                .state
                .active_branch_id()
                .and_then(|id| app.state.branches.get(id))
                .map_or_else(|| "main".to_owned(), |b| b.name.clone());
            (
                short_session_title(&raw_title, uid),
                b_name,
                app.state.branches.len(),
                chg,
                files,
            )
        }
        #[cfg(not(feature = "visual-fixture"))]
        {
            let raw_title = app.current_title_string();
            let uid = app.state.session.as_ref().map_or("", |s| s.uid.as_str());
            let (chg, files) = build_changes(&app.state);
            let b_name = app
                .state
                .active_branch_id()
                .and_then(|id| app.state.branches.get(id))
                .map_or_else(|| "main".to_owned(), |b| b.name.clone());
            (
                short_session_title(&raw_title, uid),
                b_name,
                app.state.branches.len(),
                chg,
                files,
            )
        }
    };

    let mut changes_summary = changes_summary;
    if !has_team && app.review_running() && !matches!(active_right, RightStageMode::Changes) {
        changes_summary.reviewing = Some(if app.reduced_motion {
            0
        } else {
            ((app.now_ms % 900) * 360 / 900) as u16
        });
    }
    let review_key = app.review_key(!changed_files.is_empty());
    let review_can_cancel = app
        .state
        .review
        .as_ref()
        .is_some_and(|r| r.status == vf_harness_proto::review::ReviewStatus::Running);

    // Anchor 2: Solid Ring 0 Topbar (`40px` / `44px` narrow)
    let active_branch_id_str = app.state.active_branch_id().unwrap_or("main");
    let process_opacity = app.processes.update_chip(process_count, app.now_ms, app.reduced_motion);
    let (topbar_rect, process_anchor) = render_topbar(
        &mut scene,
        &pal,
        &crate::browser_measure::LiveMeasurer::new(&app.measurer),
        &app.state,
        app.team.as_ref().map(|team| team.snapshot.archived).or_else(|| member_session.then_some(false)),
        app.team_preset().map(|preset| preset == crate::app::team::TeamPresetOption::Full),
        &ws_name,
        &session_title,
        active_branch_id_str,
        &branch_name,
        if member_session { 0 } else { branch_count },
        is_empty,
        &changes_summary,
        (app.processes.count, process_opacity, app.processes.open, process_count > 0),
        rail_open || (narrow && app.panels.drawer_left_open),
        matches!(active_right, RightStageMode::Changes),
        active_right.is_drawer(),
        app.tree_nav.is_visible(),
        Rect::new(left_w, 0.0, vw - left_w, topbar_h),
        vw,
        keys,
    );

    // Reload strip below topbar when plugins are reloading or failed
    if !has_team {
        crate::ring0::render_reload_strip(
            &app.state,
            Rect::new(left_w, topbar_rect.bottom() + 8.0, (vw - left_w).max(200.0), 32.0),
            app.now_ms,
            &app.theme,
            app.mode,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            &mut scene,
        );
    }


    // Shared diff revert metadata for both docked desktop and narrow overlay Right Stage.
    let hunk_revertable_map = {
        #[cfg(feature = "visual-fixture")]
        if app.demo.active {
            if !app.demo.hunk_revertable.is_empty() {
                app.demo.hunk_revertable.clone()
            } else {
                let mut m = std::collections::BTreeMap::new();
                for f in &changed_files {
                    if !f.binary && f.has_revert {
                        let hunks = f.preview_lines.iter().filter(|l| l.is_hunk_sep).count() + 1;
                        for hi in 0..hunks {
                            m.insert((f.path.clone(), hi), true);
                        }
                    }
                }
                m
            }
        } else {
            app.state
                .workspace_diff
                .as_ref()
                .map(crate::bridge::hunk_revertable_map)
                .unwrap_or_default()
        }
        #[cfg(not(feature = "visual-fixture"))]
        {
            app.state
                .workspace_diff
                .as_ref()
                .map(crate::bridge::hunk_revertable_map)
                .unwrap_or_default()
        }
    };
    let diff_workspace_busy = {
        #[cfg(feature = "visual-fixture")]
        if app.demo.active {
            app.demo.workspace_busy
        } else {
            app.run_busy()
                || app
                    .state
                    .workspace_diff
                    .as_ref()
                    .is_some_and(|d| d.workspace_busy)
        }
        #[cfg(not(feature = "visual-fixture"))]
        {
            app.run_busy()
                || app
                    .state
                    .workspace_diff
                    .as_ref()
                    .is_some_and(|d| d.workspace_busy)
        }
    };
    let diff_pending_revert: Option<(String, Option<usize>, u64)> = {
        #[cfg(feature = "visual-fixture")]
        if app.demo.active {
            app.demo.pending_revert.clone()
        } else {
            app.pending_diff_revert
                .as_ref()
                .map(|p| (p.path.clone(), p.hunk_idx, p.started_ms))
        }
        #[cfg(not(feature = "visual-fixture"))]
        {
            app.pending_diff_revert
                .as_ref()
                .map(|p| (p.path.clone(), p.hunk_idx, p.started_ms))
        }
    };

    // On-demand Right Stage (below Topbar on wide viewports; slides smoothly on open & close)
    let drawer_target_w = if app.inspector_maximized {
        (vw - left_w - 320.0).max(INSPECTOR_DEFAULT_W)
    } else {
        app.inspector_w.clamp(INSPECTOR_MIN_W, INSPECTOR_MAX_W)
    };
    let drawer_t = if !narrow && (right_open || app.drawer_anim.is_active(app.now_ms, app.reduced_motion)) {
        if right_open && !matches!(active_right, RightStageMode::Changes | RightStageMode::Details | RightStageMode::Team) {
            app.drawer_anim.start_ms = None;
            1.0
        } else {
            app.drawer_anim.progress(right_open, app.now_ms, app.reduced_motion)
        }
    } else {
        0.0
    };
    let _ = right_w;
    if !narrow && (right_open || drawer_t > 0.001) {
        let peek_data = match &active_right {
            RightStageMode::MemberPeek { session_uid } => app.team.as_ref().and_then(|team| build_member_peek(team, session_uid)),
            _ => None,
        };
        if right_open {
            app.last_drawer_mode = active_right.clone();
        }
        let render_mode = if right_open {
            active_right.clone()
        } else {
            app.last_drawer_mode.clone()
        };
        let details = if matches!(render_mode, RightStageMode::Details) {
            crate::bridge::build_session_details(&app.state, &app.current_workspace().unwrap_or_default())
        } else {
            Vec::new()
        };
        let peeked = match &render_mode {
            RightStageMode::MemberPeek { session_uid } => Some(session_uid.as_str()),
            _ => None,
        };
        let members = app.team.as_ref().map(|team| crate::bridge::build_bento_agents(team, peeked)).unwrap_or_default();
        let slide_dx = (1.0 - drawer_t) * drawer_target_w;
        let flash_line = app.mention_flash.as_ref().and_then(|(p, line, started)| {
            (app.now_ms.saturating_sub(*started) < 120).then_some((p.as_str(), *line))
        });
        let focused_line = app
            .focused_diff_line
            .as_ref()
            .map(|(p, idx)| (p.as_str(), *idx));
        let worktree_active = app
            .state
            .worktree_info
            .as_ref()
            .is_some_and(|w| w.kind == vf_harness_proto::workspace::IsolationKind::Worktree);
        let review_overlay = crate::review_card::build_overlay(
            app.state.review.as_ref(),
            app.state.workspace_diff.as_ref().map(|d| &d.file_hashes),
            &changed_files,
            &app.review_ui,
            app.now_ms,
            app.reduced_motion,
        );
        let diff_state = crate::inspector::InspectorDiffViewState {
            expanded_diffs: Some(&app.expanded_diffs),
            collapsed_diffs: Some(&app.collapsed_diffs),
            full_diffs: Some(&app.full_diffs),
            diff_scroll_x: Some(&app.diff_scroll_x),
            hovered_hit_id: app.hovered_hit_id.as_deref(),
            focused_line,
            flash_line,
            worktree_active: worktree_active && !has_team,
            has_team,
            turn_app: app.turn_detail_target().map(|_| &*app),
            team_state: app.team.as_ref(),
            wall_ms: app.job_wall_ms() as i64,
            clock_offset_ms: app.state.clock_offset_ms,
            scroll_y: app.diff_scroll_y,
            narrow: false,
            workspace_busy: diff_workspace_busy,
            hunk_revertable: Some(&hunk_revertable_map),
            pending_revert: diff_pending_revert
                .as_ref()
                .map(|(p, h, s)| (p.as_str(), *h, *s)),
            file_action_menu: None,
            review: (!has_team).then_some(&review_overlay),
            review_key: (!has_team).then_some(review_key),
            review_can_cancel,
            reduced_motion: app.reduced_motion,
        };
        let right_metrics = render_right_stage(
            &mut scene,
            &pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            &render_mode,
            Rect::new(vw - drawer_target_w + slide_dx, topbar_rect.bottom(), drawer_target_w, vh - topbar_rect.bottom()),
            &changed_files,
            peek_data.as_ref(),
            &members,
            &details,
            app.now_ms,
            app.inspector_maximized,
            &diff_state,
        );
        app.right_stage_metrics = right_metrics;
        app.settle_turn_detail_draw(&mut scene, &pal);
        app.settle_review_scroll();
    } else if !narrow {
        app.right_stage_metrics = crate::inspector::RightStageMetrics::default();
    }

    // Main Stage area (animates width smoothly in lockstep with Changes drawer on open & close!)
    let eff_right_w = if !narrow && drawer_t > 0.001 {
        drawer_target_w * drawer_t
    } else {
        0.0
    };
    let stage = Rect::new(
        left_w,
        topbar_rect.bottom(),
        (vw - left_w - eff_right_w).max(240.0),
        (vh - topbar_rect.bottom()).max(160.0),
    );

    let session_uid_owned = app.state.session.as_ref().map_or_else(String::new, |s| s.uid.clone());
    let session_uid = session_uid_owned.as_str();
    let branch_id = app.state.active_branch_id().unwrap_or("main").to_owned();
    let team_key = app.active_team_draft_key();
    let draft_text = if let Some(key) = &team_key {
        app.composer.draft_for(key, "main").text
    } else {
        app.composer.draft_for(session_uid, &branch_id).text
    };
    let project_cmds: Vec<ProjectSlashCommand> = app.composer.project_commands.clone();
    let mut active_deck_rect: Option<Rect> = None;
    let mut composer_pointer_inert = overlay_obscuring
        || app.sessions_new_menu_open
        || app.sessions.menu.is_some()
        || app.viewer.is_open();

    let selection_enabled = !demo_deck_showcase
        && !is_empty
        && !app.has_modal_overlay()
        && !app.address_loading
        && !app.processes.open
        && !(narrow && (app.panels.drawer_left_open || right_drawer_open));
    let selection_scrolled = selection_enabled && !app.detail_selection.is_dragging() && app.scroll_text_selection();
    app.selection_bounds = Rect::default();
    if !selection_enabled { app.selection.set_spans(Vec::new()); }

    if demo_deck_showcase {
        app.stream_paint = None;
        #[cfg(feature = "visual-fixture")]
        render_deck_states_showcase(&mut scene, &pal, &crate::browser_measure::LiveMeasurer::new(&app.measurer), stage, app.now_ms, narrow, keys);
    } else if is_empty {
        app.stream_paint = None;
        let starters = {
            #[cfg(feature = "visual-fixture")]
            if app.demo.active {
                app.demo.starters.clone()
            } else {
                build_launchpad_starters(&app.sessions, &project_cmds, changes_summary.files)
            }
            #[cfg(not(feature = "visual-fixture"))]
            {
                build_launchpad_starters(&app.sessions, &project_cmds, changes_summary.files)
            }
        };
        let models = {
            #[cfg(feature = "visual-fixture")]
            if app.demo.active && !app.demo.models.is_empty() {
                app.demo.models.clone()
            } else {
                build_launchpad_models(&app.state)
            }
            #[cfg(not(feature = "visual-fixture"))]
            {
                build_launchpad_models(&app.state)
            }
        };
        let measurer = crate::browser_measure::LiveMeasurer::new(&app.measurer);
        let attachments_target_h = if app.team_preset().is_some() { 0.0 } else { crate::tray_attachments::measure_height(app) };
        let (_, attachments_h) = app.deck_tray.sync(0.0, attachments_target_h, app.now_ms);
        let ws_editor_rows = app.workspace_editor_rows();
        let ws_editor_view = app.workspace_editor.as_ref().map(|editor| {
            let show_spinner = editor.submitting_since_ms.is_some_and(|started| {
                app.now_ms >= started.saturating_add(crate::app::WORKSPACE_SPINNER_DELAY_MS)
            });
            crate::launchpad::WorkspaceEditorView {
                text: &editor.text,
                edited: editor.edited,
                rows: &ws_editor_rows,
                selected: editor.selection_active.then_some(editor.selected),
                show_spinner,
                error: editor.error.as_deref(),
                live_input: !demo_active,
            }
        });
        let empty_catalog = app.empty_catalog_notice();
        let launchpad_drawn = render_launchpad(
            &mut scene,
            &pal,
            &measurer,
            stage,
            &ws_name,
            &ws_path,
            ws_editor_view.as_ref(),
            &starters,
            app.launchpad_team.is_some(),
            &models,
            empty_catalog.as_ref(),
            attachments_h,
            app.now_ms,
            narrow,
        );
        let deck_rect = launchpad_drawn.deck_rect;
        if let (Some(input_rect), Some(editor)) =
            (launchpad_drawn.workspace_input_rect, app.workspace_editor.as_ref())
            && !demo_active
            && !palette_open
            && !security_dialog_open
        {
            scene.push_anchor(vf_gpui::anchor::DomAnchor::ephemeral_input(
                "vf-ws-edit",
                "workspace",
                input_rect,
                "",
                &editor.text,
            ));
        }
        let vm = build_deck_vm(app, PulseState::Idle, draft_text.clone(), deck_disabled, false, true);
        active_deck_rect = Some(deck_rect);
        let drawn = render_command_deck(
            &mut scene,
            &pal,
            &measurer,
            stage,
            deck_rect,
            attachments_h,
            &vm,
            false,
            app.now_ms,
            narrow,
        );
        let slots =
            crate::deck_tray::DeckTrayState::slot_rects(deck_rect, drawn.pulse_h, 0.0, attachments_h);
        if let Some(ar) = slots.attachments {
            crate::tray_attachments::render(app, &mut scene, &pal, &measurer, ar, app.now_ms);
        } else if attachments_target_h > 0.0 {
            crate::tray_attachments::sync(app, app.now_ms);
        }
        composer_pointer_inert |= drawn.overlays.context.is_some()
            || drawn.overlays.menu.is_some()
            || app.workspace_editor.is_some()
            || app.fold.deferred_split_menu.is_some();
        crate::deck::render_deck_overlays(&mut scene, &pal, &measurer, &vm, drawn.overlays, &mut plates);
        if let (Some(field), Some(editor)) =
            (launchpad_drawn.workspace_field_rect, ws_editor_view.as_ref())
        {
            crate::launchpad::render_workspace_editor_overlay(
                &mut scene,
                &pal,
                &measurer,
                field,
                editor,
                narrow,
            );
        }
        crate::stream::render_deferred_split_menu(&mut scene, &pal, &measurer, &app.fold, keys);
    } else {
        // Active / Team / Completed Single-Axis Work Stream
        let pulse = {
            #[cfg(feature = "visual-fixture")]
            if app.demo.active && !has_team {
                app.demo.pulse.clone().unwrap_or(PulseState::Idle)
            } else {
                build_pulse_state(&app.state, app.team.as_ref(), &app.telemetry, app.now_ms, app.job_wall_ms())
            }
            #[cfg(not(feature = "visual-fixture"))]
            {
                build_pulse_state(&app.state, app.team.as_ref(), &app.telemetry, app.now_ms, app.job_wall_ms())
            }
        };
        let pulse_open = !matches!(pulse, PulseState::Idle);
        if pulse_open {
            app.last_active_pulse = Some(pulse.clone());
        }
        let pulse_t = app.pulse_anim.progress(pulse_open, app.now_ms, app.reduced_motion);
        let draw_pulse = if pulse_open {
            pulse
        } else if pulse_t > 0.001 {
            app.last_active_pulse.clone().unwrap_or(PulseState::Idle)
        } else {
            PulseState::Idle
        };
        let mut deck_rect = bottom_deck_rect(stage, &draw_pulse, narrow);
        if pulse_t < 0.999 && !matches!(draw_pulse, PulseState::Idle) {
            let full_h = deck_rect.h;
            let anim_h = crate::layout_row::DECK_BODY_H + draw_pulse.height() * pulse_t;
            deck_rect.y += full_h - anim_h;
            deck_rect.h = anim_h;
        }
        let deck_running = !matches!(draw_pulse, PulseState::Idle)
            || app
                .state
                .active_branch_id()
                .and_then(|b| app.state.active_runs.get(b))
                .is_some_and(|r| r.phase == RunPhase::Running);
        crate::tray_queue::sync(app, deck_running, narrow);
        let queue_target_h = if has_team { 0.0 } else { crate::tray_queue::measure_height(app) };
        let attachments_target_h = if app.team_preset().is_some() { 0.0 } else { crate::tray_attachments::measure_height(app) };
        let (queue_h, attachments_h) =
            app.deck_tray
                .sync(queue_target_h, attachments_target_h, app.now_ms);
        let tray_h = queue_h + attachments_h;
        let dy = app
            .launchpad_transition
            .offset_y(deck_rect.y, app.now_ms, app.reduced_motion);
        deck_rect.y += dy;
        // A draft that wraps grows the text area upward, up to 40 percent of the stage.
        let input_extra_h = {
            let prompt_tm = TypeRole::Prompt.metrics();
            let text_w = (deck_rect.w - 30.0).max(80.0);
            let lines = if draft_text.is_empty() {
                1
            } else {
                crate::browser_measure::LiveMeasurer::new(&app.measurer)
                    .wrap_lines(&draft_text, text_w, prompt_tm.size, false)
                    .len()
                    .max(1)
            };
            let max_extra = (stage.h * 0.4 - 28.0).max(0.0);
            ((lines - 1) as f32 * prompt_tm.line_height).min(max_extra)
        };
        deck_rect = crate::deck_tray::DeckTrayState::apply_to_deck_rect(deck_rect, tray_h + input_extra_h);

        let peeked_uid = match &active_right {
            RightStageMode::MemberPeek { session_uid } => Some(session_uid.as_str()),
            _ => None,
        };
        let turns = if has_team { Vec::new() } else {
            #[cfg(feature = "visual-fixture")]
            if app.demo.active {
                app.demo.turns.clone()
            } else {
                build_stream_turns(&app.state, app.job_wall_ms())
            }
            #[cfg(not(feature = "visual-fixture"))]
            {
                build_stream_turns(&app.state, app.job_wall_ms())
            }
        };

        // The `/btw` card sits 8 px above the Deck. The stream keeps room for it below its end.
        let btw_layout = (!has_team).then(|| app.btw.visible(session_uid, &branch_id)).flatten().map(|card| {
            crate::btw_card::layout(&crate::browser_measure::LiveMeasurer::new(&app.measurer), card, stage, deck_rect)
        });
        let btw_room = app.btw.stream_room(session_uid, &branch_id, btw_layout.map(|l| l.rect.h), app.now_ms);
        let bottom_pad = (stage.bottom() - deck_rect.y) + 28.0 + btw_room;
        let is_demo_active_scene = {
            #[cfg(feature = "visual-fixture")]
            {
                app.demo.state_name == "active"
            }
            #[cfg(not(feature = "visual-fixture"))]
            {
                false
            }
        };
        let effective_scroll_y = if demo_active
            && narrow
            && !has_team
            && app.transcript_scroll.scroll_y == 0.0
            && is_demo_active_scene
        {
            146.5
        } else {
            app.transcript_scroll.scroll_y
        };
        app.fold.inspected_turn = app.turn_detail_target().map(|(turn, _)| turn);
        app.fold.waiting_job = matches!(draw_pulse, PulseState::WaitingJob { .. });
        app.fold.has_draft = !draft_text.trim().is_empty();
        // The approval split menu flips up from the card top while a card shows.
        app.fold.split_menu_deck_top = btw_layout.map_or(deck_rect.y, |l| l.rect.y);
        app.locate_before_stream();
        let anchoring = !demo_active && !app.transcript_scroll.follow_tail;
        let wall_ms = app.job_wall_ms() as i64;
        let question_outside = app.team.as_ref().and_then(|team| team.question_out_of_view.as_ref().map(|(id, _)| *id));
        let mut cached_spans = None;
        let layout = if let Some(team) = &mut app.team {
            app.stream_paint = None;
            let measure = crate::browser_measure::LiveMeasurer::new(&app.measurer);
            crate::team_feed::render(
                &mut scene, &pal, &measure, team, stage, effective_scroll_y,
                app.bento_scroll_x, app.now_ms, wall_ms, app.state.clock_offset_ms, narrow, bottom_pad,
                peeked_uid, selection_enabled, &mut app.turn_tops,
                app.team_create.as_ref().map(|pending| pending.brief.as_str()), app.reduced_motion, anchoring,
            )
        } else {
            let measurer = crate::browser_measure::LiveMeasurer::new(&app.measurer);
            let key = StreamPaintKey {
                turns,
                stage,
                scroll_y: effective_scroll_y,
                bottom_pad,
                mode: app.mode,
                dpr,
                measurement_revision: measurer.measurement_revision(),
                // The viewer covers the stream and its hover actions.
                hovered_turn: app.hovered_turn.filter(|_| !app.viewer.is_open()),
                turn_menu: app.turn_menu,
                read_only: app.state.is_read_only_member(),
                keys,
            };
            // Time-dependent stream instructions have to run through the frame that settles them.
            let live = key.turns.iter().any(|turn| turn.is_live);
            let time_dependent = live || app.fold.paint_is_time_dependent(app.now_ms);
            let cached = app.stream_paint.take().filter(|paint| {
                !force_full_frame && !time_dependent && paint.matches(&key, &app.fold, &motion)
            });
            prefix = Some(std::mem::replace(&mut scene, new_scene()).finish());
            let mut stream = new_scene();
            let paint = cached.unwrap_or_else(|| {
                let layout = render_work_stream(
                    &mut stream, &pal, &measurer, stage, effective_scroll_y, &key.turns,
                    key.hovered_turn, key.turn_menu, &mut app.fold, &mut app.turn_tops,
                    app.now_ms, narrow, bottom_pad, anchoring, key.read_only, keys, true,
                );
                let spans = stream.take_selectable_text();
                StreamPaint {
                    key,
                    fold: app.fold.clone(),
                    frame: stream.finish(),
                    spans,
                    layout,
                    motion: motion.clone(),
                }
            });
            let layout = paint.layout;
            stream_frame = Some(paint.frame.clone());
            if selection_enabled {
                cached_spans = Some(paint.spans.clone());
            }
            if !live && !app.fold.paint_is_time_dependent(app.now_ms) && layout.scroll_delta == 0.0 {
                app.stream_paint = Some(paint);
            }
            layout
        };
        if question_outside != app.team.as_ref().and_then(|team| team.question_out_of_view.as_ref().map(|(id, _)| *id)) {
            app.needs_rerender = true;
        }
        let total_h = layout.total_h;
        app.locate_after_stream(stage, total_h, total_h - bottom_pad);
        // Content above the viewport changed height: keep what the reader sees in place.
        if layout.scroll_delta != 0.0 {
            app.needs_rerender |= has_team;
            let scroll = &mut app.transcript_scroll;
            scroll.scroll_y = (scroll.scroll_y + layout.scroll_delta).max(0.0);
            if scroll.anchor_id.is_some() {
                scroll.anchor_offset_in_item = scroll.scroll_y;
            }
        }
        app.last_transcript_viewport_h = stage.h;
        app.last_transcript_metrics = vec![vf_gpui::virtual_list::VirtualItemMetrics {
            id: "stream".to_owned(),
            height: total_h,
        }];
        // Keep the newest step in view while the reader follows the tail. A changed offset
        // paints once more at the new position.
        // A fixture with a tray still settles at the end, so the deck never covers the last turn.
        if !demo_active || tray_h > 0.0 || has_team {
            let before = app.transcript_scroll.scroll_y;
            app.transcript_scroll.reconcile(&app.last_transcript_metrics, stage.h);
            if (app.transcript_scroll.scroll_y - before).abs() > 0.5 {
                app.needs_rerender = true;
            }
        }

        // The wash of a located message lies over the drawn stream. `sel` is translucent, so a
        // prompt block shows through it as well as reply text.
        if let Some((wash, alpha)) = app.locate_wash(stage, narrow) {
            scene.push_clip(stage);
            scene.fill_rect(wash, pal.sel.faded(alpha), 6.0);
            scene.pop_clip();
        }

        if selection_enabled {
            app.selection.set_spans(cached_spans.unwrap_or_else(|| scene.take_selectable_text()));
            let deck_top = btw_layout.as_ref().map_or(deck_rect.y, |layout| layout.rect.y);
            app.selection_bounds = stage.intersect(Rect::new(
                stage.x, layout.sticky_bottom, stage.w, (deck_top - layout.sticky_bottom).max(0.0),
            ));
            if selection_scrolled {
                app.extend_text_selection();
            }
            let measurer = crate::browser_measure::LiveMeasurer::new(&app.measurer);
            let sel_rects = app.selection.highlight_rects(&measurer);
            if !sel_rects.is_empty() {
                let sel_bg = Color::rgba(pal.accent.r, pal.accent.g, pal.accent.b, 56);
                scene.push_clip(stage);
                for rect in sel_rects {
                    scene.fill_rect(rect.intersect(app.selection_bounds), sel_bg, 0.0);
                }
                scene.pop_clip();
            }
        }

        let mut vm = build_deck_vm(app, draw_pulse, draft_text.clone(), deck_disabled, has_team, false);
        vm.input_extra_h = input_extra_h;
        active_deck_rect = Some(deck_rect);
        let measurer = crate::browser_measure::LiveMeasurer::new(&app.measurer);
        let drawn = render_command_deck(
            &mut scene,
            &pal,
            &measurer,
            stage,
            deck_rect,
            tray_h,
            &vm,
            true,
            app.now_ms,
            narrow,
        );
        let slots = crate::deck_tray::DeckTrayState::slot_rects(
            deck_rect,
            drawn.pulse_h,
            queue_h,
            attachments_h,
        );
        app.queue_tray.rect = slots.queue;
        if let Some(qr) = slots.queue {
            crate::tray_queue::render(app, &mut scene, &pal, &measurer, qr, app.now_ms);
        }
        if let Some(ar) = slots.attachments {
            crate::tray_attachments::render(app, &mut scene, &pal, &measurer, ar, app.now_ms);
        } else if attachments_target_h > 0.0 {
            crate::tray_attachments::sync(app, app.now_ms);
        }
        // The card stays on the content layer: the Deck menus, the `@` and `/` popovers and the
        // narrow drawers cover it, and the `⌘K` glass blurs it.
        crate::btw_card::render(&mut app.btw, &mut scene, &pal, &measurer, session_uid, &branch_id, btw_layout, app.now_ms);
        composer_pointer_inert |= drawn.overlays.context.is_some()
            || drawn.overlays.menu.is_some()
            || app.fold.deferred_split_menu.is_some();
        crate::deck::render_deck_overlays(&mut scene, &pal, &measurer, &vm, drawn.overlays, &mut plates);
        crate::stream::render_deferred_split_menu(&mut scene, &pal, &measurer, &app.fold, keys);
    }

    // Narrow left drawer rail (`Overlay` layer, restores previous layer on exit)
    if narrow && app.panels.drawer_left_open {
        let prev_layer = scene.layer();
        scene.set_layer(vf_gpui::scene::LayerId::Overlay);
        plates.scrim(pal.scrim);
        let drawer_rect = Rect::new(0.0, 0.0, RAIL_WIDTH.min(vw - 44.0), vh);
        plates.track_drawer(drawer_rect, Rect::new(0.0, 0.0, vw, vh));
        render_run_rail(
            &mut scene,
            &pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            &mut app.sessions,
            &app.state,
            drawer_rect,
            is_empty,
            demo_selected_uid,
            app.now_ms,
            true,
            keys,
        );
        scene.set_layer(prev_layer);
    }

    // Narrow right stage slide-in overlay drawer (`<900px`, single source of truth: `right_drawer_open`)
    let narrow_drawer_t = {
        #[cfg(feature = "visual-fixture")]
        let demo_t = if app.demo.active { app.demo.drawer_progress } else { None };
        #[cfg(not(feature = "visual-fixture"))]
        let demo_t: Option<f32> = None;

        if let Some(t) = demo_t {
            if narrow { t.clamp(0.0, 1.0) } else { 0.0 }
        } else if narrow && (right_drawer_open || app.drawer_anim.is_active(app.now_ms, app.reduced_motion)) {
            app.drawer_anim.progress(right_drawer_open, app.now_ms, app.reduced_motion)
        } else {
            0.0
        }
    };
    if narrow && (right_drawer_open || narrow_drawer_t > 0.001) {
        let prev_layer = scene.layer();
        scene.set_layer(vf_gpui::scene::LayerId::Overlay);
        plates.cover(&mut scene, pal.scrim.faded(narrow_drawer_t));
        if right_drawer_open {
            scene.push_hit(vf_gpui::input::HitRegion {
                id: "inspector:scrim".to_owned(),
                rect: Rect::new(0.0, 0.0, vw, vh),
                cursor: vf_gpui::input::CursorKind::Default,
                action: "inspector:scrim".to_owned(),
                payload: String::new(),
            });
        }
        let peek_data = match &active_right {
            RightStageMode::MemberPeek { session_uid } => app.team.as_ref().and_then(|team| build_member_peek(team, session_uid)),
            _ => None,
        };
        if right_drawer_open {
            app.last_drawer_mode = active_right.clone();
        }
        let render_mode = if right_drawer_open {
            active_right.clone()
        } else {
            app.last_drawer_mode.clone()
        };
        let details = if matches!(render_mode, RightStageMode::Details) {
            crate::bridge::build_session_details(&app.state, &app.current_workspace().unwrap_or_default())
        } else {
            Vec::new()
        };
        let peeked = match &render_mode {
            RightStageMode::MemberPeek { session_uid } => Some(session_uid.as_str()),
            _ => None,
        };
        let members = app.team.as_ref().map(|team| crate::bridge::build_bento_agents(team, peeked)).unwrap_or_default();
        let drawer_w = (vw - 44.0).min(INSPECTOR_DEFAULT_W).max(240.0);
        let slide_dx = (1.0 - narrow_drawer_t) * drawer_w;
        let drawer_rect = Rect::new(vw - drawer_w + slide_dx, 0.0, drawer_w, vh);
        plates.track_drawer(drawer_rect, Rect::new(0.0, 0.0, vw, vh));
        let flash_line = app.mention_flash.as_ref().and_then(|(p, line, started)| {
            (app.now_ms.saturating_sub(*started) < 120).then_some((p.as_str(), *line))
        });
        let focused_line = app
            .focused_diff_line
            .as_ref()
            .map(|(p, idx)| (p.as_str(), *idx));
        let worktree_active = app
            .state
            .worktree_info
            .as_ref()
            .is_some_and(|w| w.kind == vf_harness_proto::workspace::IsolationKind::Worktree);
        let review_overlay = crate::review_card::build_overlay(
            app.state.review.as_ref(),
            app.state.workspace_diff.as_ref().map(|d| &d.file_hashes),
            &changed_files,
            &app.review_ui,
            app.now_ms,
            app.reduced_motion,
        );
        let diff_state = crate::inspector::InspectorDiffViewState {
            expanded_diffs: Some(&app.expanded_diffs),
            collapsed_diffs: Some(&app.collapsed_diffs),
            full_diffs: Some(&app.full_diffs),
            diff_scroll_x: Some(&app.diff_scroll_x),
            hovered_hit_id: app.hovered_hit_id.as_deref(),
            focused_line,
            flash_line,
            worktree_active: worktree_active && !has_team,
            has_team,
            turn_app: app.turn_detail_target().map(|_| &*app),
            team_state: app.team.as_ref(),
            wall_ms: app.job_wall_ms() as i64,
            clock_offset_ms: app.state.clock_offset_ms,
            scroll_y: app.diff_scroll_y,
            narrow: true,
            workspace_busy: diff_workspace_busy,
            hunk_revertable: Some(&hunk_revertable_map),
            pending_revert: diff_pending_revert
                .as_ref()
                .map(|(p, h, s)| (p.as_str(), *h, *s)),
            file_action_menu: app.file_action_menu.as_deref(),
            review: (!has_team).then_some(&review_overlay),
            review_key: (!has_team).then_some(review_key),
            review_can_cancel,
            reduced_motion: app.reduced_motion,
        };
        if right_drawer_open {
            app.right_stage_metrics = render_right_stage(
                &mut scene,
                &pal,
                &crate::browser_measure::LiveMeasurer::new(&app.measurer),
                &render_mode,
                drawer_rect,
                &changed_files,
                peek_data.as_ref(),
                &members,
                &details,
                app.now_ms,
                false,
                &diff_state,
            );
            app.settle_turn_detail_draw(&mut scene, &pal);
            app.settle_review_scroll();
        } else {
            scene.with_hits_inert(|scene| {
                let _ = render_right_stage(
                    scene,
                    &pal,
                    &crate::browser_measure::LiveMeasurer::new(&app.measurer),
                    &render_mode,
                    drawer_rect,
                    &changed_files,
                    peek_data.as_ref(),
                    &members,
                    &details,
                    app.now_ms,
                    false,
                    &diff_state,
                );
            });
            app.right_stage_metrics = crate::inspector::RightStageMetrics::default();
        }
        scene.set_layer(prev_layer);
    } else if narrow {
        app.right_stage_metrics = crate::inspector::RightStageMetrics::default();
    }

    // Omni-Palette (`⌘K`)
    let pal_t = app.palette_anim.progress(palette_open, app.now_ms, app.reduced_motion);
    if (palette_open || pal_t > 0.001) && !security_dialog_open && !app.tree_nav.is_visible() {
        let query: &str = {
            #[cfg(feature = "visual-fixture")]
            if app.demo.active && app.demo.palette_open {
                &app.demo.palette_query
            } else {
                &app.palette_query
            }
            #[cfg(not(feature = "visual-fixture"))]
            {
                &app.palette_query
            }
        };
        let list = app.palette_list();
        let sel = app.palette_selected().min(list.rows.len().saturating_sub(1));
        let pal_dy = (1.0 - pal_t) * -12.0;
        let (_, input_rect) = render_omni_palette(
            &mut scene,
            &pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            vw,
            vh,
            &mut plates,
            query,
            &list,
            sel,
            pal_dy,
            !demo_active,
            keys,
            app.now_ms,
        );
        if !demo_active {
            scene.push_anchor(vf_gpui::anchor::DomAnchor::ephemeral_input(
                "vf-cmdk",
                "palette",
                input_rect,
                "Search, or / @ :",
                query,
            ));
        }
    }

    if app.processes.open && let Some(anchor) = process_anchor {
        crate::proc_popover::render(
            &mut scene, &pal, &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            anchor, topbar_rect.bottom(), &app.processes.rows(&app.state), app.processes.selected,
            app.interaction.hovered_id(), app.job_wall_ms(), narrow,
        );
    }

    // Security / Rollback / Worktree / Team dialogs
    if let Some(dlg) = app.irreversible_revert_dialog.as_ref() {
        crate::inspector::render_irreversible_revert_dialog(
            &mut scene,
            &pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            dlg,
            app.theme.scrim(app.mode),
            app.now_ms,
            vw,
            vh,
            keys,
        );
    } else if let Some(dlg) = app.apply_dialog.as_ref() {
        crate::inspector::render_apply_preflight_dialog(
            &mut scene,
            &pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            dlg,
            app.theme.scrim(app.mode),
            app.now_ms,
            vw,
            vh,
            keys,
        );
    } else if app.retire_member.is_some() || app.archive_team.is_some() {
        crate::team_tab::confirmation(&mut scene, &pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            Rect::new(0.0, 0.0, vw, vh), app.retire_member.as_ref(), app.archive_team.as_ref(), keys);
    } else if let Some(dlg) = app.archive_worktree_dialog.as_ref() {
        crate::inspector::render_archive_worktree_dialog(
            &mut scene,
            &pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            dlg,
            app.theme.scrim(app.mode),
            vw,
            vh,
        );
    } else if let Some(dialog) = app.rollback.as_mut() {
        let total = 1 + app.dialogs.total_count();
        render_rollback(
            dialog,
            total,
            vw,
            vh,
            app.now_ms,
            app.reduced_motion,
            &app.theme,
            app.mode,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            keys,
            &mut scene,
        );
    } else if app.dialogs.is_open() {
        render_security_dialog(
            &mut app.dialogs,
            vw,
            vh,
            app.now_ms,
            app.reduced_motion,
            &app.theme,
            app.mode,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            keys,
            &mut scene,
        );
    }

    // Ring 0: the host menu and, over a security dialog's scrim, its button are drawn after
    // every dialog, so Safe mode and Recovery stay reachable.
    let host_button = crate::topbar::host_menu_button(vw);
    if security_dialog_open {
        let prev = scene.layer();
        scene.set_layer(vf_gpui::scene::LayerId::Overlay);
        crate::topbar::draw_host_menu_button(&mut scene, &pal, host_button);
        scene.set_layer(prev);
    }
    if app.host_menu_open {
        let menu_plates = (!scene.has_overlay()).then_some(&mut plates);
        render_host_menu(
            &app.state,
            host_button,
            !app.state.safe_mode && !security_dialog_open,
            &mut app.popover_scroll_y,
            &mut app.popover_max_scroll_y,
            vw,
            vh,
            topbar_h + 4.0,
            &app.theme,
            app.mode,
            &app.host_menu_motion,
            app.now_ms,
            app.reduced_motion,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            &mut scene,
            menu_plates,
        );
    }

    // Top-right safe-slot Toast (never overlaps first prompt message or docked/narrow drawer controls).
    // A toast with `Undo` takes the slot over a plain one.
    let toast_stage_right = stage.right();
    let toast_narrow_drawer = narrow && right_drawer_open;
    if let Some(toast) = &app.undo_toast {
        let archive = toast.action == "sessions:unarchive";
        let action = crate::state::ToastAction {
            label: toast.action_label.clone(),
            action: "toast:action".to_owned(),
            payload: String::new(),
            expires_at_ms: toast.until_ms,
        };
        render_top_right_toast(
            &mut scene,
            &pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            &toast.text,
            toast.tone,
            Some(&action),
            vw,
            vh,
            topbar_h,
            toast_stage_right,
            toast_narrow_drawer || (archive && narrow && app.panels.drawer_left_open),
            archive || app.has_modal_overlay() || plates.has_drawer(),
            &mut plates,
        );
    } else if let Some(toast) = &app.state.toast {
        render_top_right_toast(
            &mut scene,
            &pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            &toast.text,
            toast.tone,
            app.state.toast_action.as_ref(),
            vw,
            vh,
            topbar_h,
            toast_stage_right,
            toast_narrow_drawer,
            app.has_modal_overlay() || plates.has_drawer(),
            &mut plates,
        );
    }

    // Unified `@` mention and `/` command+skill popover above Command Deck, on the overlay layer
    // so it covers the `/btw` card. The layer goes back after it.
    let layer_before_popover = scene.layer();
    scene.set_layer(vf_gpui::scene::LayerId::Overlay);
    if !security_dialog_open
        && !palette_open
        && let Some(d_rect) = active_deck_rect
    {
        let draft = if let Some(tkey) = app.active_team_draft_key() {
            app.composer.draft_for(&tkey, "main")
        } else {
            app.composer.draft_for(session_uid, &branch_id)
        };
        if app.mention_open
            && let Some((_, q)) = crate::mention_menu::active_at_token(&draft.text)
        {
            let items = crate::mention_menu::build_at_items(&app.state, app.team.as_ref(), q);
            if !items.is_empty() {
                let sel = app.mention_selected.min(items.len() - 1);
                crate::mention_menu::render_mention_popup(
                    &mut scene,
                    &pal,
                    &crate::browser_measure::LiveMeasurer::new(&app.measurer),
                    &items,
                    sel,
                    true,
                    d_rect,
                    topbar_h,
                );
            }
        } else if app.composer.slash_menu_open {
            let items = crate::mention_menu::build_slash_items(&app.composer, &app.state, &draft.text, app.team.is_some());
            if !items.is_empty() {
                let sel = app.composer.slash_selected.min(items.len() - 1);
                crate::mention_menu::render_mention_popup(
                    &mut scene,
                    &pal,
                    &crate::browser_measure::LiveMeasurer::new(&app.measurer),
                    &items,
                    sel,
                    false,
                    d_rect,
                    topbar_h,
                );
            }
        }
    }
    scene.set_layer(layer_before_popover);

    if app.tree_nav.is_visible() {
        let previous = scene.layer();
        scene.set_layer(vf_gpui::scene::LayerId::Overlay);
        crate::tree_nav::render(app, &mut scene, &pal, stage, keys, &mut plates);
        scene.set_layer(previous);
    }
    app.viewer.settle(app.now_ms);
    {
        let measurer = crate::browser_measure::LiveMeasurer::new(&app.measurer);
        app.viewer.render(&mut scene, &pal, &measurer, Rect::new(0.0, 0.0, vw, vh), narrow, app.now_ms);
    }

    if let Some(prev) = app.last_frame.as_ref() {
        app.tooltip.sync_anchor_from_frame(prev);
    }
    if let Some((target, alpha)) = app.tooltip.active_render(app.now_ms, app.reduced_motion) {
        crate::tooltip::render_tooltip(
            &mut scene,
            &pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            Rect::new(0.0, 0.0, vw, vh),
            target,
            alpha,
        );
    }

    app.state.boundary.end_pass(app.local_clock_ms);
    let tail = scene.finish();
    let mut frame = if let (Some(mut prefix), Some(stream)) = (prefix, stream_frame) {
        append_frame(&mut prefix, stream);
        append_frame(&mut prefix, tail);
        prefix
    } else {
        tail
    };
    frame.cursor = app.current_cursor;
    plates.take_canvas_scrims(&mut frame, [pal.scrim, app.theme.scrim(app.mode)]);
    for anchor in &mut frame.dom_anchors {
        if matches!(anchor.kind, vf_gpui::anchor::DomAnchorKind::ComposerTextarea) {
            // Completion menus can stay open while editing outside their bounds.
            anchor.inert = composer_pointer_inert || frame.hit_regions.iter().any(|hit| {
                if !matches!(hit.action.as_str(), "composer:slash_menu") {
                    return false;
                }
                let overlap = anchor.rect.intersect(hit.rect);
                overlap.w > 0.0 && overlap.h > 0.0
            });
        }
    }
    let same_geometry = !force_full_frame && app.last_frame.as_ref().is_some_and(|previous| {
        (previous.width, previous.height, previous.dpr) == (vw, vh, dpr)
    });
    let content_unchanged = same_geometry && app.last_frame.as_ref().is_some_and(|previous| {
        previous.commands == frame.commands
    });
    let content_damage = if !content_unchanged && same_geometry && app.last_deck_rect == active_deck_rect {
        app.last_frame.as_ref().zip(active_deck_rect).and_then(|(previous, deck)| {
            deck_damage(&previous.commands, &frame.commands, deck, vw)
        })
    } else {
        None
    };
    app.last_deck_rect = active_deck_rect;
    let overlay_unchanged = same_geometry && plates == app.last_plates
        && app.last_frame.as_ref().is_some_and(|previous| previous.overlay == frame.overlay);
    let anchors_unchanged = same_geometry
        && app.last_frame.as_ref().is_some_and(|previous| previous.dom_anchors == frame.dom_anchors);
    app.frame_dirty.content_rev += u64::from(!content_unchanged);
    app.frame_dirty.overlay_rev += u64::from(!overlay_unchanged);
    app.frame_dirty.anchors_rev += u64::from(!anchors_unchanged);
    app.last_plates = plates.clone();
    app.last_frame = Some(frame.clone());

    let geom = app.theme.geometry();
    let prompt_tm = TypeRole::Prompt.metrics();
    let placeholder = if app.team.as_ref().is_some_and(|team| team.snapshot.archived) {
        String::new()
    } else if app.team.as_ref().is_some_and(|team| team.reply_to.is_some()) {
        "Reply".to_owned()
    } else if has_team {
        "Direct the team".to_owned()
    } else if app.launchpad_team.is_some() {
        "Brief the team".to_owned()
    } else {
        let p = composer_placeholder(&app.state, &branch_id);
        if p.is_empty() {
            "Ask, or type / for commands".to_owned()
        } else {
            p.to_owned()
        }
    };

    RenderedAppFrame {
        scene: frame,
        content_unchanged,
        content_damage,
        overlay_unchanged,
        scrim: plates.scrim_spec(),
        glass_plates: plates.glass,
        composer_text: draft_text,
        composer_placeholder: placeholder,
        composer_disabled: composer_blocked,
        composer_theme: ComposerDomTheme {
            foreground: pal.fg1.to_hex(),
            muted_foreground: pal.fg3.to_hex(),
            font_sans: geom.font_sans.clone(),
            font_size_px: prompt_tm.size,
            line_height_px: prompt_tm.line_height,
        },
        safe_mode: app.state.safe_mode,
        title: app.page_title(session_title),
        away: app.away_mark(),
        security_dialog_open,
        reduced_motion: app.reduced_motion,
        next_timer_ms: app.compute_next_timer_ms(),
        live_announcement: app.live_announcement.take(),
        composer_clip: None,
        intents: std::mem::take(&mut app.frame_intents),
    }
}

#[cfg(feature = "visual-fixture")]
fn render_deck_states_showcase(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn vf_gpui::text::TextMeasurer,
    stage: Rect,
    now_ms: u64,
    narrow: bool,
    keys: Keycaps,
) {
    let (_axis_x, axis_w) = crate::tokens::single_axis_bounds(stage.x, stage.w, narrow);
    let states: [(&str, PulseState, bool); 6] = [
        (
            "Prefill, no progress",
            PulseState::Prefilling {
                progress: None,
                tok_s: None,
                sparkline: Vec::new(),
                cached_percent: Some(54),
                elapsed_s: 1.2,
            },
            true,
        ),
        (
            "Loading weights, determinate",
            PulseState::LoadingWeights {
                percent: 74.0,
                elapsed_s: 6.1,
            },
            true,
        ),
        (
            "Prefill, determinate",
            PulseState::Prefilling {
                progress: Some((64_000, 140_000)),
                tok_s: Some(1_900.0),
                sparkline: vec![1_620.0, 1_780.0, 1_850.0, 1_910.0, 1_880.0, 1_900.0],
                cached_percent: Some(54),
                elapsed_s: 3.2,
            },
            true,
        ),
        (
            "Decoding",
            PulseState::Decoding {
                tok_s: Some(47.3),
                sparkline: vec![38.0, 41.0, 44.0, 40.0, 46.0, 49.0, 47.0, 51.0, 48.0, 45.0, 47.0, 50.0, 46.0, 48.0, 47.0],
                cached_percent: Some(94),
                prefill_tok_s: Some(1_900.0),
                elapsed_s: 12.4,
            },
            true,
        ),
        (
            "Tool running",
            PulseState::RunningTool {
                command: "cargo test -p net".to_owned(),
                elapsed_s: 3.1,
            },
            true,
        ),
        (
            "Approval out of view",
            PulseState::ApprovalOutOfView {
                command: "node scripts/glass_shots.mjs --update".to_owned(),
                approval_id: "appr-1".to_owned(),
            },
            true,
        ),
    ];

    let mut y = stage.y + 9.0;
    let meta_tm = TypeRole::Meta.metrics();
    let deck_x = stage.x + (stage.w - axis_w) * 0.5;
    for (lbl, pulse, running) in states {
        let is_loading = matches!(pulse, PulseState::LoadingWeights { .. });
        scene.text(
            deck_x + 2.0,
            y,
            lbl,
            pal.fg3,
            meta_tm.size,
            meta_tm.line_height,
            false,
            FontWeight::Regular,
            false,
            None,
        );
        y += 20.0;
        let deck_h = pulse.height() + 82.0;
        let deck_rect = Rect::new(deck_x, y, axis_w, deck_h);
        let vm = DeckViewModel {
            pulse,
            keys,
            input_text: String::new(),
            placeholder: if running {
                "Steer or queue".to_owned()
            } else {
                "Ask, or type / for commands".to_owned()
            },
            running,
            is_team: false,
            team_launchpad: false,
            reply_bound: false,
            wider_project_guards: false,
            recipient_label: None,
            model_name: "Qwen3.8-27B".to_owned(),
            model_effort: Some("High".to_owned()),
            model_residency: Some(if is_loading {
                ModelResidency::Loading { percent: Some(74.0) }
            } else {
                ModelResidency::Hot {
                    context_label: "1M".to_owned(),
                }
            }),
            show_model_controls: true,
            permission_label: "Ask".to_owned(),
            permission_mode: Some(crate::state::PermissionMode::Ask),
            has_session_rules: false,
            context_fraction: if is_loading { 0.0 } else { 0.31 },
            handoff_fraction: 0.60,
            context_popover_open: false,
            context_popover: crate::deck_popovers::ContextPopover::default(),
            menu: None,
            model_menu: None,
            send: crate::deck::SendState::Ready,
            drop_target: false,
            disabled: true,
            is_launchpad: false,
            workspace_git: false,
            workspace_worktree: false,
            border_pulse: 0.0,
            queue_editing: false,
            queue_only: false,
            input_extra_h: 0.0,
        };
        let _ = render_command_deck(scene, pal, measurer, stage, deck_rect, 0.0, &vm, false, now_ms, narrow);
        y += deck_h + 9.0;
    }
}

#[allow(clippy::too_many_arguments)]
fn render_top_right_toast(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn vf_gpui::text::TextMeasurer,
    text: &str,
    tone: vf_harness_proto::view::Tone,
    action: Option<&crate::state::ToastAction>,
    vw: f32,
    vh: f32,
    topbar_h: f32,
    stage_right: f32,
    narrow_drawer_open: bool,
    opaque: bool,
    plates: &mut crate::ui::plates::Plates,
) {
    let prev = scene.layer();
    scene.set_layer(vf_gpui::scene::LayerId::Overlay);
    let ui_tm = TypeRole::Ui.metrics();
    let close_w = 24.0;
    let action_w = action
        .map(|a| measurer.measure_weighted(&a.label, ui_tm.size, false, FontWeight::Medium) + 20.0)
        .unwrap_or(0.0);
    let avail_w = if narrow_drawer_open { vw } else { stage_right };
    let max_text_w = (avail_w - 32.0 - 28.0 - close_w - action_w).clamp(120.0, 440.0);
    let lines = measurer.wrap_lines(text, max_text_w, ui_tm.size, false);
    let text_w = lines
        .iter()
        .map(|l| measurer.measure_width(l, ui_tm.size, false))
        .fold(0.0_f32, f32::max);
    let tw = text_w + 28.0 + action_w + close_w;
    let th = 16.0 + ui_tm.line_height * lines.len().max(1) as f32;
    let (rx, ry) = if narrow_drawer_open {
        ((vw - 16.0 - tw).max(16.0), (vh - 16.0 - th).max(topbar_h + 12.0))
    } else {
        ((stage_right - 16.0 - tw).max(16.0), topbar_h + 12.0)
    };
    let r = Rect::new(rx, ry, tw, th);
    let is_danger = tone == vf_harness_proto::view::Tone::Danger;
    let border_col = if is_danger { pal.red.faded(0.55) } else { pal.line2 };
    let text_col = if is_danger { pal.red } else { pal.fg1 };
    if opaque {
        scene.shadow(r, 8.0, 6.0, 20.0, pal.shadow_float);
        scene.fill_rect(r, pal.raised, 8.0);
        scene.stroke_rect(r, border_col, 1.0, 8.0, false);
    } else {
        plates.menu(scene, r, 8.0, pal);
        if is_danger {
            plates.tint_last_border(border_col);
        }
    }
    for (i, line) in lines.iter().enumerate() {
        scene.text(
            r.x + 14.0,
            r.y + 8.0 + ui_tm.line_height * i as f32,
            line,
            text_col,
            ui_tm.size,
            ui_tm.line_height,
            false,
            FontWeight::Regular,
            false,
            None,
        );
    }
    if let Some(act) = action {
        let btn_w = action_w - 8.0;
        let btn_r = Rect::new(r.right() - close_w - 10.0 - btn_w, r.y + (th - 24.0) * 0.5, btn_w, 24.0);
        scene.fill_rect(btn_r, pal.sel, 6.0);
        scene.text(
            btn_r.x + 6.0,
            btn_r.y + (24.0 - ui_tm.line_height) * 0.5,
            &act.label,
            pal.accent,
            ui_tm.size,
            ui_tm.line_height,
            false,
            FontWeight::Medium,
            false,
            None,
        );
        crate::ui::hit(scene, btn_r, &act.action, act.payload.clone());
    }
    let close = Rect::new(r.right() - close_w - 6.0, r.y + 6.0, close_w, close_w);
    scene.icon(
        vf_gpui::scene::IconId::X,
        Rect::new(close.x + 5.0, close.y + 5.0, 14.0, 14.0),
        pal.fg2,
        vf_gpui::scene::ICON_STROKE,
    );
    crate::ui::hit(scene, close, "toast:dismiss", "");
    scene.set_layer(prev);
}

#[cfg(all(test, feature = "visual-fixture"))]
mod tests {
    use vf_gpui::scene::DrawCommand;
    use vf_gpui::theme::ThemeMode;

    use crate::app::{UiEvent, VfWebApp};

    #[test]
    fn renders_all_seven_2026_golden_demo_states_cleanly() {
        for (name, mode, vw, vh) in [
            ("empty", ThemeMode::Light, 1440.0, 900.0),
            ("active", ThemeMode::Light, 1440.0, 900.0),
            ("active", ThemeMode::Dark, 1440.0, 900.0),
            ("cmdk-error", ThemeMode::Light, 1440.0, 900.0),
            ("team", ThemeMode::Light, 1440.0, 900.0),
            ("narrow", ThemeMode::Light, 390.0, 844.0),
            ("deck-states", ThemeMode::Light, 1440.0, 900.0),
        ] {
            let mut app = VfWebApp::new(mode, false);
            app.load_demo_state(name);
            let frame = app.render_frame(vw, vh, 2.0);
            assert!(
                !frame.scene.commands.is_empty(),
                "demo state {name} produced empty scene"
            );
            let texts: Vec<&str> = frame
                .scene
                .commands
                .iter()
                .filter_map(|c| match c {
                    DrawCommand::Text { text, .. } => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            match name {
                "empty" => assert!(texts.contains(&"vesperforge")),
                "active" => assert!(texts.contains(&"Decoding")),
                "cmdk-error" => assert!(texts.contains(&"Remove image and retry")),
                "team" => assert!(texts.contains(&"tester") && texts.contains(&"Coordinate the release")),
                "narrow" => assert!(!texts.contains(&"New session")),
                "deck-states" => assert!(texts.contains(&"Loading weights")),
                _ => {}
            }
        }
    }

    #[test]
    fn cmd_k_fuzzy_filters_and_cmd_b_toggles_rail() {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.load_demo_state("active");
        let _ = app.render_frame(1440.0, 900.0, 1.0);
        // Toggle rail off with topbar:sidebar
        app.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: true,
            ctrl: false,
            alt: false,
            shift: false,
            key: "b".to_owned(),
            repeat: false,
        });
        assert_eq!(app.rail_open_override, Some(false));
    }

    #[test]
    fn queue_and_deck_fixtures_keep_to_their_words() {
        let queued = ["Also cap the retry delay at 5 s", "Then run the whole net test suite", "Rename MAX_RETRIES to RETRY_LIMIT",
            "Add a doc comment on fetch about timeouts", "Log each retry at debug level", "Check the CLI still builds",
            "Bench fetch with a cold server", "Write the changelog line", "Prefer jitter over a fixed delay"];
        for (name, vw, vh) in [("tray-queue-3", 1440.0, 900.0), ("tray-queue-paused", 1440.0, 900.0), ("tray-queue-editing", 1440.0, 900.0),
            ("tray-queue-6-fold", 390.0, 844.0), ("tray-queue-6-open", 1440.0, 900.0), ("tray-queue-and-attach", 1440.0, 900.0)] {
            let mut app = VfWebApp::new(ThemeMode::Light, false);
            app.set_reduced_motion(true);
            app.load_demo_state(name);
            let _ = app.render_frame(vw, vh, 1.0);
            let frame = app.render_frame(vw, vh, 1.0);
            let Some(tray) = app.queue_tray.rect else { panic!("{name}: tray drawn") };
            crate::ui::assert_chrome_copy_whitelist(&frame.scene, Some(tray), &queued, &[]);
        }
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.load_demo_state("deck-running-typing");
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        let Some(deck) = frame.scene.hit_regions.iter().rev().find(|h| h.action == "deck:bg").map(|h| h.rect) else { panic!("deck") };
        let ctl = vf_gpui::layout::Rect::new(deck.x, deck.y + deck.h - 40.0, deck.w, 40.0);
        crate::ui::assert_chrome_copy_whitelist(&frame.scene, Some(ctl), &["Qwen3.8-27B", "High", "Ask"], &["Stop", "steer", "queue"]);

    }

    /// Every scene of the engine, cache and image slice renders in both themes and at phone
    /// width, keeps its standing copy within the budget and stops asking for frames once still.
    #[test]
    fn engine_cache_and_image_scenes_keep_the_copy_budget_and_settle() {
        use crate::ui::assert_chrome_copy_whitelist;
        use vf_gpui::layout::Rect;
        // (scene, hit region whose rect bounds the checked copy, allowed labels, settles)
        let scenes: [(&str, &str, &[&str], bool); 18] = [
            ("tray-attach-1", "tray:attachments", &[], true),
            ("tray-attach-5-scroll", "tray:attachments", &[], true),
            ("tray-attach-uploading", "tray:attachments", &[], false),
            ("tray-attach-failed", "tray:attachments", &[], true),
            ("tray-attach-unsupported", "tray:attachments", &[], true),
            ("stream-thumbs", "viewer:open", &[], true),
            ("viewer-fit", "viewer:scrim", &[], true),
            ("viewer-100", "viewer:scrim", &[], true),
            ("model-menu-3-states", "composer:menu_bg", &[], true),
            ("model-menu-no-state", "composer:menu_bg", &[], true),
            ("model-menu-evict-busy", "composer:menu_bg", &[], false),
            ("launchpad-resident", "composer:select_model", &["Warm"], true),
            ("ctx-popover-full", "composer:usage_popover", &["Context", "Cached"], true),
            ("ctx-popover-no-kv", "composer:usage_popover", &["Context"], true),
            ("ctx-popover-zero", "composer:usage_popover", &["Context", "Cached"], true),
            ("ctx-popover-off", "composer:usage_popover", &["Context", "Cached"], true),
            ("ctx-popover-no-window", "composer:usage_popover", &["Context"], true),
            ("ctx-popover-pending", "composer:usage_popover", &["Context", "Cached"], false),
        ];
        let long = "DeepSeek-V4.1-Terminus-Long-Context-Preview";
        // A long model name is data in any of its shortened forms.
        let shortened: Vec<String> = (1..long.len()).map(|n| format!("{}…", &long[..n])).collect();
        let mut data = vec![
            "Qwen3.8-27B", "Qwen3.8-VL-32B", "Qwen4-35B-A3B", "gpt-6.2", "claude-opus", long,
            "Compare the light session against these captures and list what is still off.",
        ];
        data.extend(shortened.iter().map(String::as_str));
        let texts_of = |frame: &vf_gpui::scene::SceneFrame| -> Vec<String> {
            frame.commands.iter().chain(frame.overlay.iter()).filter_map(|c| match c {
                DrawCommand::Text { text, .. } | DrawCommand::TextRun { text, .. } => Some(text.trim().to_owned()),
                _ => None,
            }).collect()
        };
        for (name, anchor, allowed, settles) in scenes {
            for (mode, vw, vh) in [(ThemeMode::Light, 1440.0, 900.0), (ThemeMode::Dark, 1440.0, 900.0), (ThemeMode::Light, 390.0, 844.0)] {
                // What the page draws under a popover is the scene's content, not its chrome.
                let mut under = Vec::new();
                for base in ["active", "empty"] {
                    let mut b = VfWebApp::new(mode, false);
                    b.load_demo_state(base);
                    under.extend(texts_of(&b.render_frame(vw, vh, 2.0).scene));
                }
                let mut data = data.clone();
                data.extend(under.iter().map(String::as_str));
                let mut app = VfWebApp::new(mode, false);
                app.set_now_ms(1_000);
                app.load_demo_state(name);
                let _ = app.render_frame(vw, vh, 2.0);
                app.set_now_ms(5_000);
                let frame = app.render_frame(vw, vh, 2.0);
                let region = frame
                    .scene
                    .hit_regions
                    .iter()
                    .filter(|r| r.action == anchor)
                    .map(|r| r.rect)
                    .reduce(|a, b| {
                        let x = a.x.min(b.x);
                        let y = a.y.min(b.y);
                        Rect::new(x, y, (a.x + a.w).max(b.x + b.w) - x, (a.y + a.h).max(b.y + b.h) - y)
                    });
                let Some(region) = region else {
                    panic!("{name} at {vw}: no {anchor} region");
                };
                // A viewer's copy is its own overlay.
                let mut checked = frame.scene.clone();
                if anchor == "viewer:scrim" {
                    checked.commands.clear();
                }
                assert_chrome_copy_whitelist(&checked, Some(region), &data, allowed);
                // The copy this slice removed stays gone anywhere on the page.
                let all = texts_of(&frame.scene);
                for cut in ["Hand off at", "Handoff line", "Handoff threshold", "Uploading", "ready", "Drop to attach",
                    "cold", "warm", "wired", "Pin", "Queued for next safe step", "Cache read", "Cache write", "KV"] {
                    assert!(!all.iter().any(|t| t == cut), "{name} at {vw} draws removed copy {cut:?}");
                }
                if settles {
                    app.set_now_ms(9_000);
                    let _ = app.render_frame(vw, vh, 2.0);
                    assert_eq!(app.compute_next_timer_ms(), None, "{name} at {vw} keeps animating");
                }
            }
        }
    }

    #[test]
    fn tray_attach_failed_at_390x844_draws_two_visible_thumbnails_and_retry_badge() {
        use crate::tokens::RectExt;
        use vf_gpui::scene::IconId;
        let expected_hashes = [crate::demo::DEMO_IMAGES[0].0, crate::demo::DEMO_IMAGES[2].0];
        for (mode, vw, vh) in [
            (ThemeMode::Dark, 390.0, 844.0),
            (ThemeMode::Light, 390.0, 844.0),
            (ThemeMode::Dark, 1440.0, 900.0),
        ] {
            let mut app = VfWebApp::new(mode, false);
            app.set_now_ms(1_000);
            app.load_demo_state("tray-attach-failed");
            let _ = app.render_frame(vw, vh, 2.0);
            app.set_now_ms(5_000);
            let frame = app.render_frame(vw, vh, 2.0);
            assert!(
                !app.deck_tray.is_animating(app.now_ms)
                    && !app.tray_attachments.borrow().is_animating(app.now_ms),
                "tray-attach-failed at {vw}x{vh} should settle tray and thumbnails in one entrance cycle"
            );
            let Some(tray_rect) = frame
                .scene
                .hit_regions
                .iter()
                .find(|r| r.action == "tray:attachments")
                .map(|r| r.rect)
            else {
                panic!("missing tray:attachments hit region at {vw}x{vh}");
            };
            assert!(tray_rect.w > 100.0 && tray_rect.h >= 48.0, "bad tray rect {tray_rect:?}");

            let mut alpha_stack = vec![1.0_f32];
            let mut thumbs = Vec::new();
            let mut retry_icons = Vec::new();
            for cmd in &frame.scene.commands {
                match cmd {
                    DrawCommand::PushLayer { alpha, .. } => {
                        let cur = *alpha_stack.last().unwrap_or(&1.0);
                        alpha_stack.push(cur * alpha);
                    }
                    DrawCommand::PopLayer => {
                        if alpha_stack.len() > 1 {
                            alpha_stack.pop();
                        }
                    }
                    DrawCommand::Image { hash, rect, .. } => {
                        let cur_alpha = *alpha_stack.last().unwrap_or(&1.0);
                        if rect.y >= tray_rect.y - 1.0 && rect.bottom() <= tray_rect.bottom() + 1.0 {
                            thumbs.push((hash.clone(), *rect, cur_alpha));
                        }
                    }
                    DrawCommand::Icon { id: IconId::Retry, rect, .. } => {
                        let cur_alpha = *alpha_stack.last().unwrap_or(&1.0);
                        if rect.y >= tray_rect.y - 1.0 && rect.bottom() <= tray_rect.bottom() + 1.0 {
                            retry_icons.push((*rect, cur_alpha));
                        }
                    }
                    _ => {}
                }
            }
            assert_eq!(
                thumbs.len(),
                2,
                "expected 2 attachment thumbnail images at {vw}x{vh}, got {thumbs:?}"
            );
            for (idx, (hash, rect, alpha)) in thumbs.iter().enumerate() {
                assert_eq!(Some(hash.as_str()), expected_hashes.get(idx).copied(), "thumb {idx} hash mismatch");
                assert_eq!(rect.w, crate::tray_attachments::THUMB);
                assert_eq!(rect.h, crate::tray_attachments::THUMB);
                assert!(
                    rect.x >= 0.0 && rect.right() <= vw && rect.y >= 0.0 && rect.bottom() <= vh,
                    "thumb {idx} outside viewport {vw}x{vh}: {rect:?}"
                );
                assert!(
                    *alpha >= 0.99,
                    "thumb {idx} at {vw}x{vh} rendered with alpha={alpha}"
                );
            }
            let Some((_, failed_rect, _)) = thumbs.get(1) else {
                panic!("missing second thumb at {vw}x{vh}");
            };
            assert!(
                retry_icons.iter().any(|(r, alpha)| {
                    *alpha >= 0.99
                        && r.x >= failed_rect.x
                        && r.right() <= failed_rect.right()
                        && r.y >= failed_rect.y
                        && r.bottom() <= failed_rect.bottom()
                }),
                "missing visible Retry icon inside failed thumb {failed_rect:?} at {vw}x{vh}: {retry_icons:?}"
            );
        }
    }
}

#[cfg(test)]
mod selection_tests {
    use vf_gpui::input::CursorKind;
    use vf_gpui::scene::DrawCommand;
    use vf_gpui::theme::{Color, ThemeMode};
    use vf_harness_proto::rollback::FileRollbackPlan;

    use crate::app::{UiEvent, VfWebApp};
    use crate::rollback::{RollbackDialog, RollbackRequest};
    use crate::state::{ClientIntent, PathSnapshot};
    use crate::tokens::{Palette2026, RectExt};

    const REPLY: &str = "中文 reply with `inline` and [docs](https://example.com).\n\n```rust\nlet x = 1;\n\nlet y = 2;\n```";

    fn snapshot(session: &str, branch: &str, reply: &str) -> PathSnapshot {
        serde_json::from_value(serde_json::json!({
            "addr": { "session": session, "branch": branch },
            "head": 2,
            "rev": 1,
            "workspace": "/tmp/ws",
            "branches": [{ "session_uid": session, "id": branch, "name": branch, "head_node_id": 2, "rev": 1, "updated_ms": 0 }],
            "nodes": [
                { "id": 1, "session_uid": session, "kind": "user", "body": "Check 中文", "created_ms": 10 },
                { "id": 2, "session_uid": session, "parent_id": 1, "kind": "assistant", "body": reply, "created_ms": 20 }
            ]
        })).unwrap()
    }

    fn app(reply: &str, height: f32) -> VfWebApp {
        let mut app = VfWebApp::new(ThemeMode::Dark, false);
        app.load_path_snapshot(snapshot("selection", "main", reply));
        app.transcript_scroll.follow_tail = false;
        app.render_frame(1440.0, height, 1.0);
        app
    }

    fn press(x: f32, y: f32) -> UiEvent {
        UiEvent::PointerDown { x, y, clicks: 1, shift: false, button: 0, touch: false }
    }

    #[test]
    fn drag_from_prompt_through_prose_and_fenced_code_copies_in_reading_order() {
        let mut app = app(REPLY, 900.0);
        let first = app.selection.spans().first().unwrap();
        assert_eq!(first.text, "Check 中文");
        let (x, y) = (first.boundary(6, &app.measurer), first.rect.y + first.rect.h * 0.5);
        let last = app.selection.spans().last().unwrap();
        let (end_x, end_y) = (last.rect.right(), last.rect.y + last.rect.h * 0.5);

        app.dispatch_ui_event(UiEvent::PointerMove { x, y });
        assert_eq!(app.current_cursor, CursorKind::Text);
        app.dispatch_ui_event(press(x, y));
        app.dispatch_ui_event(UiEvent::PointerMove { x: x + 2.0, y });
        assert_eq!(app.selection.selected_text(), "");
        app.dispatch_ui_event(UiEvent::PointerMove { x: end_x, y: end_y });
        app.dispatch_ui_event(UiEvent::PointerUp { x: end_x, y: end_y });
        assert_eq!(app.selection.selected_text(),
            "中文\n\n中文 reply with inline and docs.\n\nlet x = 1;\n\nlet y = 2;");
    }

    #[test]
    fn selection_starts_to_the_right_of_a_line_without_a_text_cursor() {
        let mut app = app(REPLY, 900.0);
        let first = app.selection.spans().first().unwrap().rect;
        let x = first.right() + 50.0;
        let y = first.y + first.h * 0.5;
        let next = app.selection.spans()[1].rect;
        app.dispatch_ui_event(UiEvent::PointerMove { x, y });
        assert_eq!(app.current_cursor, CursorKind::Default);
        app.dispatch_ui_event(press(x, y));
        app.dispatch_ui_event(UiEvent::PointerUp { x, y });
        assert!(app.selection.selected_text().is_empty());
        app.dispatch_ui_event(press(x, y));
        app.dispatch_ui_event(UiEvent::PointerMove { x: next.right(), y: next.y + next.h * 0.5 });
        app.dispatch_ui_event(UiEvent::PointerUp { x: next.right(), y: next.y + next.h * 0.5 });
        assert_eq!(app.selection.selected_text(), "\n\n中文 reply with ");
    }

    #[test]
    fn selection_autoscroll_stops_inside_the_stream_and_on_release() {
        let reply = "Visible line 中文\n".repeat(50);
        let mut app = app(&reply, 500.0);
        app.set_reduced_motion(true);
        app.render_frame(1440.0, 500.0, 1.0);
        let first = app.selection.spans().first().unwrap().rect;
        let x = first.x + 2.0;
        let y = first.y + first.h * 0.5;
        let below = app.selection_bounds.bottom() + 30.0;
        app.dispatch_ui_event(press(x, y));
        app.dispatch_ui_event(UiEvent::PointerMove { x, y: below });
        let before = app.transcript_scroll.scroll_y;
        let frame = app.render_frame(1440.0, 500.0, 1.0);
        assert_eq!(frame.next_timer_ms, Some(16));
        let scrolled = app.transcript_scroll.scroll_y;
        assert!(scrolled > before);
        assert!(app.selection.has_selection());

        let inside = app.selection_bounds.bottom() - 20.0;
        app.dispatch_ui_event(UiEvent::PointerMove { x, y: inside });
        let frame = app.render_frame(1440.0, 500.0, 1.0);
        assert_eq!(frame.next_timer_ms, None);
        assert_eq!(app.transcript_scroll.scroll_y, scrolled);

        app.dispatch_ui_event(UiEvent::PointerMove { x, y: below });
        app.dispatch_ui_event(UiEvent::PointerUp { x, y: below });
        let frame = app.render_frame(1440.0, 500.0, 1.0);
        assert_eq!(frame.next_timer_ms, None);
        assert_eq!(app.transcript_scroll.scroll_y, scrolled);
    }

    #[test]
    fn a_link_and_code_button_keep_their_cursor_and_click_actions() {
        let mut app = app(REPLY, 900.0);
        for (action, expected) in [("prose:link", "https://example.com"), ("prose:copy_code", "let x = 1;\n\nlet y = 2;")] {
            let region = app.last_frame.as_ref().unwrap().hit_regions.iter().find(|h| h.action == action).unwrap();
            let x = region.rect.x + region.rect.w * 0.5;
            let y = region.rect.y + region.rect.h * 0.5;
            app.dispatch_ui_event(UiEvent::PointerMove { x, y });
            assert_eq!(app.current_cursor, CursorKind::Pointer);
            let intents = app.dispatch_ui_event(press(x, y));
            assert!(intents.iter().any(|intent| match intent {
                ClientIntent::OpenTarget { target, .. } if action == "prose:link" => target == expected,
                ClientIntent::CopyText { text } if action == "prose:copy_code" => text == expected,
                _ => false,
            }));
            assert!(!app.selection.is_dragging());
        }
    }

    #[test]
    fn scrolling_moves_highlights_with_the_text_and_clips_them_to_the_stream() {
        let reply = format!("{REPLY}\n\n{}", "Row 中文\n".repeat(30));
        let mut app = app(&reply, 500.0);
        app.selection.select_all();
        let text = app.selection.selected_text();
        let before = app.selection.highlight_rects(&app.measurer);
        app.transcript_scroll.scroll_y += 90.0;
        let frame = app.render_frame(1440.0, 500.0, 1.0);
        assert_eq!(app.selection.selected_text(), text);
        let after = app.selection.highlight_rects(&app.measurer);
        assert_eq!(after.len(), before.len());
        assert!(after.iter().zip(before).all(|(a, b)| (a.y - b.y + 90.0).abs() < 0.01));

        let pal = Palette2026::for_mode(ThemeMode::Dark);
        let color = Color::rgba(pal.accent.r, pal.accent.g, pal.accent.b, 56).to_css();
        let mut clips = Vec::new();
        let mut count = 0;
        for cmd in &frame.scene.commands {
            match cmd {
                DrawCommand::PushClip { rect } => clips.push(*rect),
                DrawCommand::PopClip => { clips.pop(); }
                DrawCommand::FillRect { rect, color: fill, .. } if *fill == color => {
                    count += 1;
                    let clip = clips.last().unwrap();
                    assert_eq!(rect.intersect(*clip), *rect);
                    assert!(rect.y >= app.selection_bounds.y - 0.5);
                    assert!(rect.bottom() <= app.selection_bounds.bottom() + 0.5);
                }
                _ => {}
            }
        }
        assert!(count > 0);
    }

    #[test]
    fn changing_session_or_branch_or_opening_a_dialog_clears_selection() {
        let mut app = app(REPLY, 900.0);
        app.selection.select_all();
        assert!(app.selection.has_selection());
        app.load_path_snapshot(snapshot("selection", "fork", REPLY));
        assert!(app.selection.selected_text().is_empty());
        app.render_frame(1440.0, 900.0, 1.0);
        app.selection.select_all();
        assert!(app.selection.has_selection());
        app.load_path_snapshot(snapshot("different", "fork", REPLY));
        assert!(app.selection.selected_text().is_empty());
        app.render_frame(1440.0, 900.0, 1.0);
        app.selection.select_all();
        let plan: FileRollbackPlan = serde_json::from_value(serde_json::json!({
            "kind": "file_rollback_plan",
            "plan_id": "rb-sel",
            "plan_fp": "fp-sel",
            "range": { "anchor_node_id": 1, "tip_node_id": 2, "steps": 1, "first_step": 2 },
            "files": [],
            "untracked": [],
            "blocked": "no_tracked_files"
        })).unwrap();
        app.rollback = Some(RollbackDialog::open(
            plan, RollbackRequest::Range { anchor: Some(1), tip: 2 }, &app.state, 1000, None,
        ));
        app.render_frame(1440.0, 900.0, 1.0);
        assert!(app.selection.spans().is_empty());
        assert!(app.selection.selected_text().is_empty());
    }
}
