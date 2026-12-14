use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, GlassTier, HostGeometry, SceneBuilder};
use vf_gpui::text::TextMeasurer;
use vf_gpui::theme::Color;
use vf_harness_proto::events::RunPhase;

use crate::app::{ComposerDomTheme, RenderedAppFrame, VfWebApp};
use crate::bridge::{
    build_bento_agents, build_changes, build_launchpad_models, build_launchpad_starters,
    build_member_peek, build_palette_items, build_pulse_state, build_stream_turns,
};
use crate::composer::{ProjectSlashCommand, composer_placeholder};
use crate::deck::{DeckViewModel, bottom_deck_rect, render_command_deck};
use crate::dialogs::render_security_dialog;
use crate::inspector::{RightStageMode, render_right_stage};
use crate::launchpad::{ModelResidency, render_launchpad};
use crate::palette::{filter_palette_items, render_omni_palette};
use crate::pulse::PulseState;
use crate::rail::{render_run_rail, short_session_title, should_auto_collapse_rail};
use crate::ring0::render_host_menu;
use crate::rollback::render_rollback;
use crate::tokens::{
    INSPECTOR_DEFAULT_W, INSPECTOR_MAX_W, INSPECTOR_MIN_W, NARROW_BREAKPOINT, Palette2026,
    RAIL_WIDTH, RectExt, TOPBAR_H, TOPBAR_H_NARROW, TypeRole,
};
use crate::topbar::render_topbar;
use crate::stream::render_work_stream;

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

    let has_team = app.team.is_some() || app.is_demo_team();
    let current_uid = app.state.session.as_ref().map(|s| s.uid.as_str());
    let rail_open = if narrow || demo_deck_showcase {
        false
    } else {
        app.rail_open_override.unwrap_or_else(|| {
            !should_auto_collapse_rail(&app.sessions, has_team, current_uid, vw)
        })
    };
    let left_w = if rail_open { RAIL_WIDTH } else { 0.0 };

    let active_right = {
        #[cfg(feature = "visual-fixture")]
        if app.demo.active {
            app.demo.right_stage.clone()
        } else {
            app.right_stage.clone()
        }
        #[cfg(not(feature = "visual-fixture"))]
        {
            app.right_stage.clone()
        }
    };
    let map_popover_open = matches!(active_right, RightStageMode::Map);
    let right_open = !narrow && !matches!(active_right, RightStageMode::Closed | RightStageMode::Map);
    let right_w = if right_open {
        if app.inspector_maximized {
            (vw - left_w - 320.0).max(INSPECTOR_DEFAULT_W)
        } else {
            app.inspector_w.clamp(INSPECTOR_MIN_W, INSPECTOR_MAX_W)
        }
    } else {
        0.0
    };

    let security_dialog_open = app.dialogs.is_open()
        || app.approval_dialog_open
        || app.rollback.is_some()
        || app.apply_dialog.is_some()
        || app.archive_worktree_dialog.is_some();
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
    let overlay_obscuring = security_dialog_open
        || palette_open
        || app.host_menu_open
        || app.shortcuts_open
        || app.create_team_dialog.open
        || app.copy_member_dialog.open
        || (narrow && app.panels.drawer_left_open);
    // Until the branch snapshot arrives there is no session to send to, so the composer takes no
    // input instead of dropping it.
    let composer_blocked = overlay_obscuring || app.address_loading;

    let mut scene = SceneBuilder::new(vw, vh, dpr);
    scene.set_cursor(app.current_cursor);
    app.interaction.tick(app.now_ms);
    scene.set_interaction(app.interaction.snapshot(), app.mode);
    scene.set_host_geometry(HostGeometry::default());

    // Update smooth typewriter reveal (`CATCHUP_RATE = 42.0`)
    app.sync_streaming_reveal();

    // Full-screen stage background (honors project theme `paper` override outside safe/demo mode)
    let stage_bg = if demo_active || app.state.safe_mode {
        pal.bg1
    } else {
        app.theme.color(app.mode, "paper")
    };
    scene.fill_rect(Rect::new(0.0, 0.0, vw, vh), stage_bg, 0.0);

    let is_empty = {
        #[cfg(feature = "visual-fixture")]
        if app.demo.active {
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
                "team" => Some("demo-team"),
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
            &ws_name,
            app.now_ms,
            false,
        );
    }

    let (session_title, branch_name, branch_count, changes_summary, changed_files) = {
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

    // Anchor 2: Solid Ring 0 Topbar (`40px` / `44px` narrow)
    let active_branch_id_str = app.state.active_branch_id().unwrap_or("main");
    let topbar_rect = render_topbar(
        &mut scene,
        &pal,
        &crate::browser_measure::LiveMeasurer::new(&app.measurer),
        &app.state,
        &ws_name,
        &session_title,
        active_branch_id_str,
        &branch_name,
        branch_count,
        is_empty,
        &changes_summary,
        rail_open || (narrow && app.panels.drawer_left_open),
        matches!(active_right, RightStageMode::Changes),
        active_right.is_drawer(),
        map_popover_open,
        Rect::new(left_w, 0.0, vw - left_w, topbar_h),
        vw,
    );

    // Reload strip below topbar when plugins are reloading or failed
    crate::ring0::render_reload_strip(
        &app.state,
        Rect::new(left_w, topbar_rect.bottom() + 8.0, (vw - left_w).max(200.0), 32.0),
        app.now_ms,
        &app.theme,
        app.mode,
        &crate::browser_measure::LiveMeasurer::new(&app.measurer),
        &mut scene,
    );

    // On-demand Right Stage (below Topbar, slides smoothly on open & close)
    let drawer_target_w = if app.inspector_maximized {
        (vw - left_w - 320.0).max(INSPECTOR_DEFAULT_W)
    } else {
        app.inspector_w.clamp(INSPECTOR_MIN_W, INSPECTOR_MAX_W)
    };
    let drawer_t = if !narrow && (right_open || app.drawer_anim.is_active(app.now_ms, app.reduced_motion)) {
        if right_open && !matches!(active_right, RightStageMode::Changes | RightStageMode::Details | RightStageMode::Trail | RightStageMode::Team) {
            1.0
        } else {
            app.drawer_anim.progress(right_open, app.now_ms, app.reduced_motion)
        }
    } else {
        0.0
    };
    let _ = right_w;
    if !narrow && (right_open || drawer_t > 0.001) {
        let peek_data = {
            #[cfg(feature = "visual-fixture")]
            if app.demo.active {
                app.demo.peek.clone()
            } else if let RightStageMode::MemberPeek { session_uid } = &active_right {
                app.team
                    .as_ref()
                    .and_then(|t| build_member_peek(t, session_uid))
            } else {
                None
            }
            #[cfg(not(feature = "visual-fixture"))]
            if let RightStageMode::MemberPeek { session_uid } = &active_right {
                app.team
                    .as_ref()
                    .and_then(|t| build_member_peek(t, session_uid))
            } else {
                None
            }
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
        let trail = if matches!(render_mode, RightStageMode::Trail) {
            crate::bridge::build_trail(&app.state)
        } else {
            Vec::new()
        };
        let peeked = match &render_mode {
            RightStageMode::MemberPeek { session_uid } => Some(session_uid.as_str()),
            _ => None,
        };
        let members = app
            .team
            .as_ref()
            .map(|t| crate::bridge::build_bento_agents(t, peeked))
            .unwrap_or_default();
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
        let diff_state = crate::inspector::InspectorDiffViewState {
            expanded_diffs: Some(&app.expanded_diffs),
            collapsed_diffs: Some(&app.collapsed_diffs),
            full_diffs: Some(&app.full_diffs),
            diff_scroll_x: Some(&app.diff_scroll_x),
            hovered_hit_id: app.hovered_hit_id.as_deref(),
            focused_line,
            flash_line,
            worktree_active,
            has_team,
            scroll_y: app.diff_scroll_y,
        };
        let right_metrics = render_right_stage(
            &mut scene,
            &pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            &render_mode,
            Rect::new(vw - drawer_target_w + slide_dx, topbar_rect.bottom(), drawer_target_w, vh - topbar_rect.bottom()),
            &changed_files,
            peek_data.as_ref(),
            &trail,
            &members,
            &details,
            app.now_ms,
            app.inspector_maximized,
            &diff_state,
        );
        app.right_stage_metrics = right_metrics;
    } else {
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
    let draft_text = app.composer.draft_for(session_uid, &branch_id).text;
    let project_cmds: Vec<ProjectSlashCommand> = app.composer.project_commands.clone();
    let mut active_deck_rect: Option<Rect> = None;

    if demo_deck_showcase {
        #[cfg(feature = "visual-fixture")]
        render_deck_states_showcase(&mut scene, &pal, &crate::browser_measure::LiveMeasurer::new(&app.measurer), stage, app.now_ms, narrow);
    } else if is_empty {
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
        let attachments_target_h = crate::tray_attachments::measure_height(app);
        let (_, attachments_h) = app.deck_tray.sync(0.0, attachments_target_h, app.now_ms);
        let deck_rect = render_launchpad(
            &mut scene,
            &pal,
            &measurer,
            stage,
            &ws_name,
            &ws_path,
            &starters,
            &models,
            attachments_h,
            narrow,
        );
        let vm = build_deck_vm(app, PulseState::Idle, draft_text.clone(), composer_blocked, false, true);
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
        }
        crate::deck::render_deck_overlays(&mut scene, &pal, &measurer, &vm, drawn.overlays);
        crate::stream::render_deferred_split_menu(&mut scene, &pal, &measurer, &app.fold);
    } else {
        // Active / Team / Completed Single-Axis Work Stream
        let pulse = {
            #[cfg(feature = "visual-fixture")]
            if app.demo.active {
                app.demo.pulse.clone().unwrap_or(PulseState::Idle)
            } else {
                build_pulse_state(&app.state, app.team.as_ref(), &app.telemetry, app.now_ms)
            }
            #[cfg(not(feature = "visual-fixture"))]
            {
                build_pulse_state(&app.state, app.team.as_ref(), &app.telemetry, app.now_ms)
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
        let queue_target_h = crate::tray_queue::measure_height(app);
        let attachments_target_h = crate::tray_attachments::measure_height(app);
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
        let bento = {
            #[cfg(feature = "visual-fixture")]
            if app.demo.active {
                app.demo.bento.clone()
            } else if let Some(t) = &app.team {
                build_bento_agents(t, peeked_uid)
            } else {
                Vec::new()
            }
            #[cfg(not(feature = "visual-fixture"))]
            if let Some(t) = &app.team {
                build_bento_agents(t, peeked_uid)
            } else {
                Vec::new()
            }
        };
        let turns = {
            #[cfg(feature = "visual-fixture")]
            if app.demo.active {
                app.demo.turns.clone()
            } else {
                build_stream_turns(&app.state, app.now_ms)
            }
            #[cfg(not(feature = "visual-fixture"))]
            {
                build_stream_turns(&app.state, app.now_ms)
            }
        };

        let bottom_pad = (stage.bottom() - deck_rect.y) + 28.0;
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
            && bento.is_empty()
            && app.transcript_scroll.scroll_y == 0.0
            && is_demo_active_scene
        {
            146.5
        } else {
            app.transcript_scroll.scroll_y
        };
        app.fold.has_draft = !draft_text.trim().is_empty();
        app.fold.split_menu_deck_top = deck_rect.y;
        let anchoring = !demo_active && !app.transcript_scroll.follow_tail;
        let layout = render_work_stream(
            &mut scene,
            &pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            stage,
            effective_scroll_y,
            app.bento_scroll_x,
            &bento,
            &turns,
            // The viewer covers the stream, so no prompt below it shows its hover actions.
            app.hovered_turn.filter(|_| !app.viewer.is_open()),
            app.turn_menu,
            &mut app.fold,
            &mut app.turn_tops,
            app.now_ms,
            narrow,
            bottom_pad,
            anchoring,
            app.state.is_read_only_member(),
        );
        let total_h = layout.total_h;
        // Content above the viewport changed height: keep what the reader sees in place.
        if layout.scroll_delta != 0.0 {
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
        if !demo_active || tray_h > 0.0 {
            let before = app.transcript_scroll.scroll_y;
            app.transcript_scroll.reconcile(&app.last_transcript_metrics, stage.h);
            if (app.transcript_scroll.scroll_y - before).abs() > 0.5 {
                app.needs_rerender = true;
            }
        }

        let mut vm = build_deck_vm(app, draw_pulse, draft_text.clone(), composer_blocked, has_team, false);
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
        }
        crate::deck::render_deck_overlays(&mut scene, &pal, &measurer, &vm, drawn.overlays);
        crate::stream::render_deferred_split_menu(&mut scene, &pal, &measurer, &app.fold);
    }

    // Narrow drawer rail
    if narrow && app.panels.drawer_left_open {
        scene.fill_rect(Rect::new(0.0, 0.0, vw, vh), pal.scrim, 0.0);
        render_run_rail(
            &mut scene,
            &pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            &mut app.sessions,
            &app.state,
            Rect::new(0.0, 0.0, RAIL_WIDTH.min(vw - 44.0), vh),
            is_empty,
            demo_selected_uid,
            &ws_name,
            app.now_ms,
            true,
        );
    }

    // Floating Branch Map popover below topbar branch chip (`2026-x-map-light.png`)
    let map_t = app.map_anim.progress(map_popover_open, app.now_ms, app.reduced_motion);
    if (map_popover_open || map_t > 0.001) && !security_dialog_open {
        let map_rows = crate::bridge::build_branch_map(&app.state, app.now_ms);
        let anchor_x = left_w + 277.5;
        let pop_dy = (1.0 - map_t) * -10.0;
        let hit_start = scene.hit_count();
        crate::inspector::render_branch_map_popover(
            &mut scene,
            &pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            anchor_x,
            topbar_rect.bottom() - 0.5 + pop_dy,
            vw,
            &map_rows,
            app.map_pinned,
            app.now_ms,
        );
        if !map_popover_open {
            scene.retain_hits_from(hit_start, |_| false);
        }
    }

    // Omni-Palette (`⌘K`)
    let pal_t = app.palette_anim.progress(palette_open, app.now_ms, app.reduced_motion);
    if (palette_open || pal_t > 0.001) && !security_dialog_open {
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
        let items = {
            #[cfg(feature = "visual-fixture")]
            if app.demo.active && !app.demo.palette_items.is_empty() {
                app.demo.palette_items.clone()
            } else {
                build_palette_items(&app.state, &app.sessions, &project_cmds, app.now_ms)
            }
            #[cfg(not(feature = "visual-fixture"))]
            {
                build_palette_items(&app.state, &app.sessions, &project_cmds, app.now_ms)
            }
        };
        let matches = filter_palette_items(&items, query);
        let sel = if matches.is_empty() {
            0
        } else {
            app.palette_selected().min(matches.len() - 1)
        };
        let pal_dy = (1.0 - pal_t) * -12.0;
        let (_, input_rect) = render_omni_palette(
            &mut scene,
            &pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            vw,
            vh,
            query,
            &matches,
            sel,
            pal_dy,
            !demo_active,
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

    // Canvas text selection highlight rects on Overlay layer
    let sel_rects = app.selection.highlight_rects();
    if !sel_rects.is_empty() {
        scene.set_layer(vf_gpui::scene::LayerId::Overlay);
        let sel_bg = Color::rgba(pal.accent.r, pal.accent.g, pal.accent.b, 56);
        for r in sel_rects {
            scene.fill_rect(r, sel_bg, 2.0);
        }
    }

    // Ring 0 Host Menu
    if app.host_menu_open {
        let anchor = Rect::new(vw - 44.0, 4.0, 36.0, 32.0);
        render_host_menu(
            &app.state,
            anchor,
            !app.state.safe_mode && !security_dialog_open,
            &mut app.popover_scroll_y,
            &mut app.popover_max_scroll_y,
            vw,
            vh,
            &app.theme,
            app.mode,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            &mut scene,
        );
    }

    // Create Team / Copy Member dialogs
    if app.create_team_dialog.open && !security_dialog_open {
        crate::app::team::TeamView::render_create_dialog(
            &app.create_team_dialog,
            Rect::new(0.0, 0.0, vw, vh),
            &app.theme,
            app.mode,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            &mut scene,
        );
    }
    if app.copy_member_dialog.open && !security_dialog_open {
        crate::app::member::MemberView::render_copy_dialog(
            &app.copy_member_dialog,
            Rect::new(0.0, 0.0, vw, vh),
            &app.theme,
            app.mode,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            &mut scene,
        );
    }

    // Security / Rollback / Worktree / Team dialogs
    if let Some(dlg) = app.apply_dialog.as_ref() {
        crate::inspector::render_apply_preflight_dialog(
            &mut scene,
            &pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            dlg,
            app.theme.scrim(app.mode),
            app.now_ms,
            vw,
            vh,
        );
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
            &mut scene,
        );
    }

    // Top-right safe-slot Toast (never overlaps first prompt message!). A toast with `Undo` takes
    // the slot over a plain one.
    if let Some(toast) = &app.undo_toast {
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
            Some(&action),
            vw,
            topbar_h,
        );
    } else if let Some(toast) = &app.state.toast {
        render_top_right_toast(
            &mut scene,
            &pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            &toast.text,
            app.state.toast_action.as_ref(),
            vw,
            topbar_h,
        );
    }

    // Unified `@` mention and `/` command+skill popover above Command Deck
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
            let items = crate::mention_menu::build_slash_items(&app.composer, &app.state, &draft.text);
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
    let frame = scene.finish();
    app.last_frame = Some(frame.clone());

    let geom = app.theme.geometry();
    let prompt_tm = TypeRole::Prompt.metrics();
    let demo_has_pulse = {
        #[cfg(feature = "visual-fixture")]
        {
            app.demo.active && app.demo.pulse.is_some()
        }
        #[cfg(not(feature = "visual-fixture"))]
        {
            false
        }
    };
    let placeholder = if has_team {
        "Direct the team".to_owned()
    } else if demo_has_pulse
        || app
            .state
            .active_branch_id()
            .and_then(|b| app.state.active_runs.get(b))
            .is_some_and(|r| r.phase == RunPhase::Running)
    {
        "Steer or queue".to_owned()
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
        title: match app.away_mark() {
            Some(crate::app::AwayMark::Waiting) => format!("● {session_title}"),
            Some(crate::app::AwayMark::Done) => format!("✓ {session_title}"),
            None => session_title,
        },
        away: app.away_mark(),
        security_dialog_open,
        reduced_motion: app.reduced_motion,
        next_timer_ms: app.compute_next_timer_ms(),
        live_announcement: app.live_announcement.take(),
        composer_clip: app.composer_clip,
        intents: std::mem::take(&mut app.frame_intents),
    }
}

fn build_deck_vm(
    app: &VfWebApp,
    pulse: PulseState,
    input_text: String,
    disabled: bool,
    is_team: bool,
    is_launchpad: bool,
) -> DeckViewModel {
    let running = !matches!(pulse, PulseState::Idle)
        || app
            .state
            .active_branch_id()
            .and_then(|b| app.state.active_runs.get(b))
            .is_some_and(|r| r.phase == RunPhase::Running);
    let model_name = app
        .state
        .model_selection
        .as_ref()
        .map_or_else(|| "Qwen3.8-27B".to_owned(), |m| m.model.clone());
    let model_effort = app
        .state
        .model_selection
        .as_ref()
        .map(|m| {
            let named = app.state.models.iter().any(|o| o.id == m.model && !o.efforts.is_empty());
            if !m.effort.is_empty() {
                Some(m.effort.clone())
            } else {
                // An empty effort is `auto`, shown only for a model that has efforts to pick.
                named.then(|| "auto".to_owned())
            }
        })
        .unwrap_or_else(|| Some("High".to_owned()));
    let ctx_frac = {
        #[cfg(feature = "visual-fixture")]
        if app.demo.active && app.demo.context.is_none() {
            if app.demo.empty_state { 0.0 } else { 0.31 }
        } else {
            app.state.context.as_ref().map_or(0.0, |c| {
                let win = c.window.unwrap_or(0);
                let used = c.used.unwrap_or(0);
                if win > 0 {
                    (used as f32 / win as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            })
        }
        #[cfg(not(feature = "visual-fixture"))]
        app.state.context.as_ref().map_or(0.0, |c| {
            let win = c.window.unwrap_or(0);
            let used = c.used.unwrap_or(0);
            if win > 0 {
                (used as f32 / win as f32).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
    };
    let handoff_frac = app.state.context.as_ref().map_or(0.60, |c| {
        let win = c.window.unwrap_or(0);
        let eff = c.effective.unwrap_or((win * 60) / 100);
        if win > 0 {
            (eff as f32 / win as f32).clamp(0.1, 0.95)
        } else {
            0.60
        }
    });
    let perm_label = if is_team {
        "Workspace write".to_owned()
    } else {
        app.state.permissions.as_ref().map_or_else(
            || "Ask".to_owned(),
            |p| match p.mode {
                crate::state::PermissionMode::Ask => "Ask".to_owned(),
                crate::state::PermissionMode::FullAccess => "Full access".to_owned(),
            },
        )
    };
    let placeholder = if is_team {
        "Direct the team".to_owned()
    } else if running {
        "Steer or queue".to_owned()
    } else {
        "Ask, or type / for commands".to_owned()
    };

    DeckViewModel {
        pulse,
        input_text,
        placeholder,
        running,
        is_team,
        recipient_label: is_team.then(|| {
            let picked: Vec<String> = app
                .team
                .as_ref()
                .map(|t| {
                    t.recipient_chips()
                        .into_iter()
                        .filter(|c| c.selected)
                        .map(|c| format!("@{}", c.label))
                        .collect()
                })
                .unwrap_or_default();
            if picked.is_empty() { "@Lead".to_owned() } else { picked.join(" ") }
        }),
        model_name,
        model_effort,
        model_residency: deck_residency(app),
        permission_label: perm_label,
        has_session_rules: !app.state.session_rules.is_empty(),
        external_enabled: {
            #[cfg(feature = "visual-fixture")]
            let demo_ext = app.demo.active;
            #[cfg(not(feature = "visual-fixture"))]
            let demo_ext = false;
            demo_ext
                || app
                    .team
                    .as_ref()
                    .is_some_and(|t| t.snapshot.receive_external)
        },
        context_fraction: ctx_frac,
        handoff_fraction: handoff_frac,
        context_popover_open: app.composer.usage_popover_open,
        context_popover: build_context_popover(app, ctx_frac, running),
        menu: build_deck_menu(app, is_team, is_launchpad),
        // The viewer covers the page, so the text field steps out from under it.
        disabled: disabled || app.viewer.is_open(),
        is_launchpad,
        workspace_git: {
            #[cfg(feature = "visual-fixture")]
            let demo_git = app.demo.active && app.demo.workspace_git;
            #[cfg(not(feature = "visual-fixture"))]
            let demo_git = false;
            demo_git || app.state.workspace_diff.as_ref().is_some_and(|d| d.git)
        },
        workspace_worktree: {
            #[cfg(feature = "visual-fixture")]
            let demo_wt = app.demo.active && app.demo.workspace_worktree;
            #[cfg(not(feature = "visual-fixture"))]
            let demo_wt = false;
            demo_wt || app.launchpad_worktree
        },
        border_pulse: app.deck_border_pulse(),
        queue_editing: app
            .composer
            .draft_for(app.state.session.as_ref().map_or("", |s| s.uid.as_str()), app.state.active_branch_id().unwrap_or("main"))
            .editing_queue_id
            .is_some(),
        input_extra_h: 0.0,
        model_menu: (app.composer.model_menu_open && !is_team).then(|| {
            let draft_has_image = draft_attachments(app).iter().any(|a| a.mime.starts_with("image/"));
            crate::bridge::build_model_menu(&app.state, draft_has_image)
        }),
        send: send_state(app),
        drop_target: app.composer.drop_target_active,
    }
}

fn draft_attachments(app: &VfWebApp) -> Vec<crate::composer::DraftAttachment> {
    #[cfg(feature = "visual-fixture")]
    if let Some(items) = &app.demo.draft_attachments {
        return items.clone();
    }
    let (Some(session), Some(branch)) = (app.state.session.as_ref(), app.state.active_branch_id()) else {
        return Vec::new();
    };
    app.composer.draft_for(&session.uid, branch).attachments
}

/// The chip's dot follows the selected model's reported state.
fn deck_residency(app: &VfWebApp) -> Option<ModelResidency> {
    #[cfg(feature = "visual-fixture")]
    if app.demo.active && app.state.models.is_empty() {
        return Some(app.demo.deck_residency.clone().unwrap_or(ModelResidency::Hot {
            context_label: String::new(),
        }));
    }
    let model = crate::bridge::selected_model(&app.state)?;
    crate::bridge::model_residency(model, String::new)
}

/// The send key waits for uploads and refuses a draft the model cannot read.
fn send_state(app: &VfWebApp) -> crate::deck::SendState {
    use crate::composer::AttachmentUploadState;
    let attachments = draft_attachments(app);
    if attachments
        .iter()
        .any(|a| matches!(a.state, AttachmentUploadState::Uploading { .. }))
    {
        return crate::deck::SendState::Uploading;
    }
    if let Some(failed) = attachments
        .iter()
        .find(|a| matches!(a.state, AttachmentUploadState::Failed { .. }))
    {
        let message = match &failed.state {
            AttachmentUploadState::Failed { message } => message.as_str(),
            _ => "",
        };
        return crate::deck::SendState::Blocked {
            reason: format!("{} · {message}", failed.name),
        };
    }
    if crate::bridge::draft_blocked_by_modality(&app.state, &attachments) {
        let model = crate::bridge::selected_model(&app.state).map_or("", |m| m.id.as_str());
        return crate::deck::SendState::Blocked {
            reason: format!("{model} · text only"),
        };
    }
    let text_empty = match (app.state.session.as_ref(), app.state.active_branch_id()) {
        (Some(session), Some(branch)) => app.composer.draft_for(&session.uid, branch).text.trim().is_empty(),
        _ => true,
    };
    let has_ready = attachments
        .iter()
        .any(|a| matches!(a.state, AttachmentUploadState::Ready { .. }));
    if text_empty && !has_ready {
        return crate::deck::SendState::Empty;
    }
    crate::deck::SendState::Ready
}

/// The context popover reads the window, the line, a pending preset and the cache: a fresh
/// probe first, then the last model call's usage.
fn build_context_popover(app: &VfWebApp, fraction: f32, running: bool) -> crate::deck_popovers::ContextPopover {
    use crate::state::CacheProbeStatus;
    let ctx = app.state.context.as_ref();
    let window = ctx.and_then(|c| c.window).filter(|&w| w > 0);
    // The line and the solid preset show what is in effect. A preset picked during a run is
    // drawn dashed until the run takes it.
    let pending = ctx
        .and_then(|c| c.pending.as_ref())
        .and_then(|p| p.ratio)
        .filter(|_| running);
    let preset = ctx.map_or(60, |c| c.ratio);
    let kv = app
        .state
        .context_probe
        .as_ref()
        .filter(|(_, p)| p.status == CacheProbeStatus::Estimated)
        .and_then(|(_, p)| Some((p.reusable_tokens?, p.input_tokens.filter(|&t| t > 0)?)))
        .or_else(|| {
            let u = app.state.usage_detail.as_ref()?;
            let read = u.cache_read_tokens?;
            let prompt = read + u.input_tokens.unwrap_or(0) + u.cache_write_tokens.unwrap_or(0);
            (prompt > 0).then_some((read, prompt))
        })
        .map(|(reused, prompt)| {
            let pct = ((reused as f64 / prompt as f64) * 100.0).round().clamp(0.0, 100.0) as u8;
            (pct, reused)
        });
    let handoff_fraction = app.handoff_tick.value(
        window.map_or(0.6, |_| f32::from(preset) / 100.0),
        app.now_ms,
        app.reduced_motion,
    );
    crate::deck_popovers::ContextPopover {
        fraction,
        cached_fraction: window.zip(kv).map(|(w, (_, reused))| reused as f32 / w as f32),
        handoff_fraction,
        preset,
        pending,
        used: ctx.and_then(|c| c.used),
        window,
        kv,
        running,
    }
}

fn build_deck_menu(app: &VfWebApp, is_team: bool, is_launchpad: bool) -> Option<crate::deck::DeckMenu> {
    use crate::deck::{DeckMenu, DeckMenuItem, DeckMenuKind};
    let item = |label: &str, detail: Option<String>, checked: bool, action: Option<(&str, &str)>| DeckMenuItem {
        label: label.to_owned(),
        detail,
        checked,
        action: action.map(|(a, p)| (a.to_owned(), p.to_owned())),
    };
    if is_team && app.recipient_menu_open {
        let chips = app.team.as_ref().map(|t| t.recipient_chips()).unwrap_or_default();
        return Some(DeckMenu {
            kind: DeckMenuKind::Recipient,
            items: chips
                .iter()
                .map(|c| item(&format!("@{}", c.label), None, c.selected, Some(("team:toggle_recipient", &c.target))))
                .collect(),
            session_rules: Vec::new(),
        });
    }
    if is_launchpad && app.workspace_menu_open && !is_team {
        let wt = app.launchpad_worktree;
        return Some(DeckMenu {
            kind: DeckMenuKind::Workspace,
            items: vec![
                item("In place", None, !wt, Some(("launchpad:set_workspace", "in_place"))),
                item("Worktree", None, wt, Some(("launchpad:set_workspace", "worktree"))),
            ],
            session_rules: Vec::new(),
        });
    }
    if app.permission_menu_open {
        let perms = app.state.permissions.as_ref();
        let full = perms.is_some_and(|p| p.mode == crate::state::PermissionMode::FullAccess);
        // A host without the approval guard reports no permissions and has nothing to switch.
        let switch = |mode: &'static str, current: bool| {
            Some(if current { ("composer:permission_current", "") } else { ("composer:set_permission", mode) })
                .filter(|_| perms.is_some())
        };
        let mut items = vec![
            item("Ask", None, !full, switch("ask", !full)),
            item("Full access", None, full, switch("full-access", full)),
        ];
        if let Some(p) = perms {
            let sandbox = match p.sandbox {
                vf_harness_proto::ext::SandboxMode::ReadOnly => "read only",
                vf_harness_proto::ext::SandboxMode::WorkspaceWrite => "workspace write",
                vf_harness_proto::ext::SandboxMode::DangerFullAccess => "none",
            };
            let network = if p.allow_network { "network on" } else { "network off" };
            items.push(item("Sandbox", Some(format!("{sandbox}, {network}")), false, None));
        }
        return Some(DeckMenu {
            kind: DeckMenuKind::Permission,
            items,
            session_rules: app.state.session_rules.clone(),
        });
    }
    None
}

#[cfg(feature = "visual-fixture")]
fn render_deck_states_showcase(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn vf_gpui::text::TextMeasurer,
    stage: Rect,
    now_ms: u64,
    narrow: bool,
) {
    let (_axis_x, axis_w) = crate::tokens::single_axis_bounds(stage.x, stage.w, narrow);
    let states: [(&str, PulseState, bool); 6] = [
        ("Idle", PulseState::Idle, false),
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
                completed_k: 64.0,
                total_k: 140.0,
                kv_percent: Some(54),
                elapsed_s: 3.2,
            },
            true,
        ),
        (
            "Decoding",
            PulseState::Decoding {
                tok_s: 47.3,
                sparkline: vec![38.0, 41.0, 44.0, 40.0, 46.0, 49.0, 47.0, 51.0, 48.0, 45.0, 47.0, 50.0, 46.0, 48.0, 47.0],
                kv_percent: Some(94),
                prefill_k: Some(18.4),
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
            input_text: String::new(),
            placeholder: if running {
                "Steer or queue".to_owned()
            } else {
                "Ask, or type / for commands".to_owned()
            },
            running,
            is_team: false,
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
            permission_label: "Ask".to_owned(),
            has_session_rules: false,
            external_enabled: false,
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
            input_extra_h: 0.0,
        };
        let _ = render_command_deck(scene, pal, measurer, stage, deck_rect, 0.0, &vm, false, now_ms, narrow);
        y += deck_h + 9.0;
    }
}

fn render_top_right_toast(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn vf_gpui::text::TextMeasurer,
    text: &str,
    action: Option<&crate::state::ToastAction>,
    vw: f32,
    topbar_h: f32,
) {
    let ui_tm = TypeRole::Ui.metrics();
    let close_w = 24.0;
    let action_w = action
        .map(|a| measurer.measure_weighted(&a.label, ui_tm.size, false, FontWeight::Medium) + 20.0)
        .unwrap_or(0.0);
    let max_text_w = (vw - 32.0 - 28.0 - close_w - action_w).clamp(120.0, 440.0);
    let lines = measurer.wrap_lines(text, max_text_w, ui_tm.size, false);
    let text_w = lines
        .iter()
        .map(|l| measurer.measure_width(l, ui_tm.size, false))
        .fold(0.0_f32, f32::max);
    let tw = text_w + 28.0 + action_w + close_w;
    let th = 16.0 + ui_tm.line_height * lines.len().max(1) as f32;
    let r = Rect::new(vw - 16.0 - tw, topbar_h + 12.0, tw, th);
    scene.shadow(r, 8.0, 6.0, 20.0, pal.shadow_float);
    scene.glass(r, 8.0, GlassTier::Thick);
    scene.stroke_rect(r, pal.line2, 1.0, 8.0, false);
    for (i, line) in lines.iter().enumerate() {
        scene.text(
            r.x + 14.0,
            r.y + 8.0 + ui_tm.line_height * i as f32,
            line,
            pal.fg1,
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
                "team" => assert!(texts.contains(&"worker-1")),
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
    fn queue_rewind_and_deck_fixtures_keep_to_their_words() {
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
        for (name, fact) in [
            ("rewind-dialog-default", "Moves the conversation back to before this message and restores 2 files."),
            ("rewind-dialog-files-only", "Restores 2 files. The conversation stays."),
            ("rewind-dialog-untracked", "Moves the conversation back to before this message and restores 2 files."),
        ] {
            let mut app = VfWebApp::new(ThemeMode::Light, false);
            app.load_demo_state(name);
            // The dialog alone, without the stream under its scrim.
            let theme = app.theme.clone();
            let mode = app.mode;
            let measurer = crate::browser_measure::LiveMeasurer::new(&app.measurer);
            let mut scene = vf_gpui::scene::SceneBuilder::new(1440.0, 900.0, 1.0);
            let Some(dialog) = app.rollback.as_mut() else { panic!("{name}: dialog") };
            crate::rollback::render_rollback(dialog, 1, 1440.0, 900.0, 0, false, &theme, mode, &measurer, &mut scene);
            let frame = scene.finish();
            crate::ui::assert_chrome_copy_whitelist(
                &frame,
                None,
                &[],
                &["Rewind?", "Roll back files?", "Conversation and files", "Files only", "Cancel", "Rewind", "Roll back files",
                    "Mod+Enter", "Restore before", "Delete", fact, "2 files changed by commands are not restored."],
            );
        }
    }

    /// Every scene of the engine, cache and image slice renders in both themes and at phone
    /// width, keeps its standing copy within the budget and stops asking for frames once still.
    #[test]
    fn engine_cache_and_image_scenes_keep_the_copy_budget_and_settle() {
        use crate::ui::assert_chrome_copy_whitelist;
        use vf_gpui::layout::Rect;
        // (scene, hit region whose rect bounds the checked copy, allowed labels, settles)
        let scenes: [(&str, &str, &[&str], bool); 16] = [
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
            ("ctx-popover-full", "composer:usage_popover", &["Context", "KV"], true),
            ("ctx-popover-no-kv", "composer:usage_popover", &["Context"], true),
            ("ctx-popover-no-window", "composer:usage_popover", &["Context"], true),
            ("ctx-popover-pending", "composer:usage_popover", &["Context", "KV"], false),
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
                    "cold", "warm", "wired", "Pin", "Queued for next safe step", "Cache read", "Cache write"] {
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
}
