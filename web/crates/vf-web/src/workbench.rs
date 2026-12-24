use crate::ui::button::{ButtonHit, ButtonKind};
use crate::ui::surface::{FloatDepth, FloatKind, Scrim, float, scrim};
use std::collections::BTreeMap;

use vf_gpui::input::ControlMotion;
use vf_gpui::layout::Rect;
use vf_gpui::motion::{PresenceEntry, SpringSpec};
use vf_gpui::scroll::ScrollAxes;
use vf_gpui::selection::TextSpanBox;
use vf_gpui::scene::{DrawCommand, FontWeight, HostGeometry, SceneBuilder, SceneFrame};
use vf_gpui::text::TextMeasurer;
use vf_gpui::theme::ThemeMode;
use vf_harness_proto::events::RunPhase;

use crate::app::{ComposerDomTheme, PresenceKey, PresenceSnapshot, RenderedAppFrame, VfWebApp};
use crate::bridge::{
    build_changes, build_launchpad_models, build_launchpad_starters,
    build_member_peek, build_pulse_state, build_stream_turns,
};
use crate::composer::{ProjectSlashCommand, composer_placeholder};
use crate::deck::{bottom_deck_rect, control_height, render_command_deck_with_pointer};
use crate::deck_vm::build_deck_vm;
use crate::dialogs::render_security_dialog;
use crate::inspector::{RightStageMode, render_right_stage};
use crate::launchpad::render_launchpad;
use crate::palette::render_omni_palette;
use crate::pulse::PulseState;
use crate::rail::{render_run_rail, short_session_title, should_auto_collapse_rail};
use crate::ring0::render_host_menu;
use crate::rollback::render_rollback;
use crate::tokens::{
    INSPECTOR_DEFAULT_W, INSPECTOR_MAX_W, INSPECTOR_MIN_W, NARROW_BREAKPOINT, Palette2026,
    RAIL_WIDTH, RectExt, TypeRole,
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
    selected_turns: Option<(i64, i64)>,
    turn_menu: Option<crate::stream::TurnMenuMotion>,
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
    let base = frame.hit_regions.len();
    frame.context_regions.extend(part.context_regions.drain(..).map(|region| vf_gpui::scene::ContextRegion { z: region.z + base, ..region }));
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

/// Uses the same transform for canvas, hit geometry and DOM plates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SurfaceMotion {
    pub open: bool,
    pub alpha: f32,
    scale: f32,
    origin: (f32, f32),
    offset: (f32, f32),
}

impl SurfaceMotion {
    pub(crate) fn new(
        entry: &PresenceEntry<'_, PresenceSnapshot>,
        origin: (f32, f32),
        slide: f32,
        scale: bool,
        scene: &SceneBuilder,
    ) -> Self {
        let dpr = scene.dpr();
        let offset = entry.slide_px(slide.abs()) * slide.signum();
        let scale = if scale { entry.scale(0.98) } else { 1.0 };
        let max_edge = origin.0.max(scene.viewport_width() - origin.0)
            .max(origin.1).max(scene.viewport_height() - origin.1);
        let scale = if (1.0 - scale) * max_edge * dpr < 0.5 { 1.0 } else { scale };
        Self {
            open: !entry.exiting && entry.logically_open,
            alpha: entry.progress,
            scale,
            origin,
            offset: (0.0, (offset * dpr).round() / dpr),
        }
    }

    pub(crate) fn rect(self, r: Rect) -> Rect {
        if self.scale == 1.0 && self.offset == (0.0, 0.0) { return r; }
        Rect::new(
            self.origin.0 + (r.x - self.origin.0) * self.scale + self.offset.0,
            self.origin.1 + (r.y - self.origin.1) * self.scale + self.offset.1,
            r.w * self.scale,
            r.h * self.scale,
        )
    }

    pub(crate) fn paint<R>(self, scene: &mut SceneBuilder, draw: impl FnOnce(&mut SceneBuilder) -> R) -> R {
        let transform = self.alpha < 1.0 || self.offset != (0.0, 0.0);
        if transform { scene.push_layer(self.alpha, self.scale, self.origin, self.offset); }
        let first_hit = scene.hit_count();
        let result = if self.open { draw(scene) } else { scene.with_hits_inert(draw) };
        if transform {
            scene.pop_layer();
            let scene_width = scene.viewport_width();
            scene.retain_hits_from(first_hit, |hit| {
                if !hit.id.ends_with(":scrim") && hit.rect.w < scene_width {
                    hit.rect = self.rect(hit.rect);
                }
                true
            });
        }
        result
    }

    pub(crate) fn plates(self, plates: &mut crate::ui::surface::Plates, first: usize, dpr: f32) {
        if self.alpha < 1.0 {
            for plate in &mut plates.floats[first..] {
                plate.rect = self.rect(plate.rect).snap(dpr);
                plate.opacity *= self.alpha;
            }
        }
    }
}

/// Minimum content column (`320`) plus `16` px margin on each side (`tokens::single_axis_bounds`).
const STAGE_AXIS_MIN_W: f32 = 320.0;
const STAGE_AXIS_EDGE_PAD: f32 = 16.0;
pub(crate) const STAGE_MIN_W: f32 = STAGE_AXIS_MIN_W + 2.0 * STAGE_AXIS_EDGE_PAD;
pub(crate) const RAIL_DOCK_MIN_W: f32 = RAIL_WIDTH + STAGE_MIN_W;
pub(crate) const RIGHT_DOCK_MIN_W: f32 = INSPECTOR_MIN_W + STAGE_MIN_W;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PanePlacement {
    Closed,
    Docked,
    OverlayDrawer,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PaneLayout {
    pub rail: PanePlacement,
    pub right: PanePlacement,
    pub can_dock_rail: bool,
    pub can_dock_right: bool,
    pub left_uses_overlay: bool,
    pub rail_auto_collapsed: bool,
    pub left_w: f32,
    pub drawer_w: f32,
    pub stage_w: f32,
}

impl PaneLayout {
    pub(crate) fn rail_overlay(self) -> bool {
        self.rail == PanePlacement::OverlayDrawer
    }

    pub(crate) fn right_docked(self) -> bool {
        self.right == PanePlacement::Docked
    }

    pub(crate) fn right_overlay(self) -> bool {
        self.right == PanePlacement::OverlayDrawer
    }

    pub(crate) fn has_overlay_drawer(self) -> bool {
        self.rail_overlay() || self.right_overlay()
    }
}

/// Resolves left and right side panes from remaining width while keeping at least `STAGE_MIN_W`
/// for the stage whenever a pane docks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_panes(
    vw: f32,
    want_rail_open: bool,
    drawer_left_open: bool,
    right_open: bool,
    plugin_panel: bool,
    plugin_full_stage: bool,
    inspector_maximized: bool,
    inspector_w: f32,
) -> PaneLayout {
    let can_dock_rail = vw >= RAIL_DOCK_MIN_W;
    let can_dock_right = vw >= RIGHT_DOCK_MIN_W;
    let right = if !right_open {
        PanePlacement::Closed
    } else if can_dock_right {
        PanePlacement::Docked
    } else {
        PanePlacement::OverlayDrawer
    };
    let right_docked = right == PanePlacement::Docked;
    let right_overlay = right == PanePlacement::OverlayDrawer;
    let plugin_full = right_docked && plugin_panel && plugin_full_stage;
    let changes_maximized = right_docked && !plugin_panel && inspector_maximized;

    if !right_docked {
        let left_uses_overlay = !can_dock_rail;
        let rail = if left_uses_overlay {
            if drawer_left_open { PanePlacement::OverlayDrawer } else { PanePlacement::Closed }
        } else if want_rail_open {
            PanePlacement::Docked
        } else {
            PanePlacement::Closed
        };
        let left_w = if rail == PanePlacement::Docked { RAIL_WIDTH } else { 0.0 };
        let drawer_w = if right_overlay {
            (vw - 44.0).min(INSPECTOR_DEFAULT_W).max(240.0)
        } else {
            inspector_w.clamp(INSPECTOR_MIN_W, INSPECTOR_MAX_W)
        };
        return PaneLayout {
            rail,
            right,
            can_dock_rail,
            can_dock_right,
            left_uses_overlay,
            rail_auto_collapsed: false,
            left_w,
            drawer_w,
            stage_w: (vw - left_w).max(240.0),
        };
    }

    if plugin_full {
        let rail = if want_rail_open { PanePlacement::Docked } else { PanePlacement::Closed };
        let left_w = if rail == PanePlacement::Docked { RAIL_WIDTH } else { 0.0 };
        return PaneLayout {
            rail,
            right,
            can_dock_rail,
            can_dock_right,
            left_uses_overlay: false,
            rail_auto_collapsed: false,
            left_w,
            drawer_w: vw - left_w,
            stage_w: (vw - left_w).max(240.0),
        };
    }

    let requested_right_w = if changes_maximized {
        inspector_w.clamp(INSPECTOR_DEFAULT_W, INSPECTOR_MAX_W)
    } else {
        inspector_w.clamp(INSPECTOR_MIN_W, INSPECTOR_MAX_W)
    };
    let rail_blocked_by_right = (vw - RAIL_WIDTH - requested_right_w) < STAGE_MIN_W;
    let rail_auto_collapsed = want_rail_open && rail_blocked_by_right;
    let left_uses_overlay = rail_blocked_by_right;
    let rail = if left_uses_overlay {
        if drawer_left_open { PanePlacement::OverlayDrawer } else { PanePlacement::Closed }
    } else if want_rail_open {
        PanePlacement::Docked
    } else {
        PanePlacement::Closed
    };
    let left_w = if rail == PanePlacement::Docked { RAIL_WIDTH } else { 0.0 };
    let max_right_w = (vw - left_w - STAGE_MIN_W).max(0.0);
    let drawer_w = if changes_maximized {
        max_right_w
    } else {
        requested_right_w.min(max_right_w)
    };
    let stage_w = (vw - left_w - drawer_w).max(240.0);
    PaneLayout {
        rail,
        right,
        can_dock_rail,
        can_dock_right,
        left_uses_overlay,
        rail_auto_collapsed,
        left_w,
        drawer_w,
        stage_w,
    }
}

/// Renders the 2026 single-axis workbench frame.
pub fn render_workbench_frame(
    app: &mut VfWebApp,
    viewport_w: f32,
    viewport_h: f32,
    dpr: f32,
) -> RenderedAppFrame {
    let vw = viewport_w.max(320.0);
    let vh = viewport_h.max(240.0);
    if app.last_viewport != (vw, vh, dpr) {
        app.snap_motion();
    }
    app.last_viewport = (vw, vh, dpr);
    app.has_rendered_frame = true;
    if let Some(team_id) = app.pending_team_auto_open.take()
        && matches!(app.right_stage, RightStageMode::Closed)
        && app.team.as_ref().is_some_and(|t| t.snapshot.team == team_id)
        && !app.closed_team_panels.contains(&team_id)
    {
        if vw >= RIGHT_DOCK_MIN_W {
            app.right_stage = RightStageMode::Team;
        }
    }
    app.launchpad_deck_y.advance(app.now_ms as f64);
    app.advance_scroll();
    app.scroll_router_regions.clear();
    app.state.boundary.begin_pass();
    app.needs_rerender = false;
    app.tick_timers();

    let pal = Palette2026::for_mode(app.mode);
    let keys = Keycaps::new(app.key_router.control_is_mod()).with_hover(app.modality.can_hover);
    let narrow = vw < NARROW_BREAKPOINT;
    let coarse = app.modality.coarse_pointer;
    let touch = coarse;
    let prompt_menu = touch || !app.modality.can_hover;
    app.fold.coarse_pointer = coarse;
    app.fold.prompt_menu = prompt_menu;
    let topbar_h = crate::topbar::height(vw, coarse);

    let global = app.global.route.clone();
    let has_team = app.team.is_some();
    let current_uid_owned = app.active_rail_uid().map(ToOwned::to_owned);
    let current_uid = current_uid_owned.as_deref();
    let active_right = app.right_stage.clone();
    let member_session = app.state.is_read_only_member();
    let right_drawer_open = global.is_none() && active_right.is_drawer();
    let plugin_panel = global.is_none() && matches!(active_right, RightStageMode::PluginPanel { .. });
    let want_rail_open = app.rail_open_override.unwrap_or_else(|| {
        global.is_some() || !should_auto_collapse_rail(&app.sessions, has_team, current_uid, vw)
    });
    let panes = resolve_panes(
        vw,
        want_rail_open,
        app.panels.drawer_left_open,
        right_drawer_open,
        plugin_panel,
        app.plugin_views.full_stage,
        app.inspector_maximized,
        app.inspector_w,
    );
    if !panes.left_uses_overlay {
        app.panels.drawer_left_open = false;
    }
    let left_uses_overlay = panes.left_uses_overlay;
    let right_uses_overlay = !panes.can_dock_right;
    let plugin_full = panes.right_docked() && plugin_panel && app.plugin_views.full_stage;
    let changes_maximized = panes.right_docked() && !plugin_panel && app.inspector_maximized;
    let left_w = panes.left_w;

    if app.turn_detail_target().is_none() {
        app.detail_selection_bounds = Rect::default();
        app.detail_selection.set_spans(Vec::new());
    } else if app.detail_selection.is_dragging() {
        app.scroll_text_selection();
    }
    let security_dialog_open = app.has_blocking_dialog();
    let palette_open = app.command_palette_open;
    let process_count = if app.team.is_none() && !app.state.is_read_only_member() && !app.address_loading {
        app.processes.rows(&app.state).len()
    } else {
        0
    };
    let overlay_obscuring = app.reconcile_overlays_for_frame(panes.has_overlay_drawer(), process_count);
    // Until the branch snapshot arrives there is no session to send to, so the composer takes no
    // input instead of dropping it.
    let deck_disabled = app.address_loading || app.team_create.is_some()
        || app.team.as_ref().is_some_and(|team| team.snapshot.archived);
    let composer_blocked = overlay_obscuring || deck_disabled || global.is_some();

    let force_full_frame = std::mem::take(&mut app.force_full_frame);
    let mut plates = crate::ui::surface::Plates::default();
    app.interaction.tick(app.now_ms);
    let motion = app.control_motion();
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

    paint_stage_background(app, &mut scene, &pal, Rect::new(0.0, 0.0, vw, vh));

    let is_empty = app.is_empty_launchpad();
    let (ws_name, ws_path) = app.workspace_identity();
    let left_drawer_spec = if left_uses_overlay { SpringSpec::PANEL_UNIT } else { SpringSpec::OVERLAY };
    let left_open = panes.rail != PanePlacement::Closed;
    if !left_open {
        app.sync_presence(PresenceKey::RowMenu, None, true, SpringSpec::OVERLAY);
    }
    let left_snapshot = left_open.then_some(if left_uses_overlay {
        PresenceSnapshot::LeftOverlay
    } else {
        PresenceSnapshot::Unit
    });
    let left_was_docked = app
        .presence
        .get(&PresenceKey::LeftDrawer)
        .is_some_and(|entry| matches!(entry.snapshot, PresenceSnapshot::Unit));
    let left_snap = !left_open && (!left_uses_overlay || left_was_docked);
    app.sync_presence(PresenceKey::LeftDrawer, left_snapshot, left_snap, left_drawer_spec);
    if !left_uses_overlay && let Some(entry) = app.presence.get(&PresenceKey::LeftDrawer) {
        let motion = SurfaceMotion::new(&entry, (0.0, 0.0), 0.0, false, &scene);
        if motion.open {
            paint_rail(app, &mut scene, &pal, &mut plates, Rect::new(0.0, 0.0, RAIL_WIDTH, vh),
                is_empty, keys, false, motion, 1.0);
        }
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

    // Anchor 2: Solid Ring 0 Topbar
    let active_branch_id_str = app.state.active_branch_id().unwrap_or("main");
    let process_opacity = app.processes.update_chip(process_count, app.now_ms, app.reduced_motion);
    let mut global_tabs = None;
    let (topbar_rect, process_anchor) = if let Some(route) = &global {
        let (rect, tabs) = crate::global_stage::topbar(
            app, &mut scene, &pal, &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            Rect::new(left_w, 0.0, vw - left_w, topbar_h), route, touch, keys,
        );
        global_tabs = tabs;
        (rect, None)
    } else { render_topbar(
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
        panes.rail != PanePlacement::Closed,
        matches!(active_right, RightStageMode::Changes),
        active_right.is_drawer(),
        app.tree_nav.is_visible(),
        Rect::new(left_w, 0.0, vw - left_w, topbar_h),
        vw,
        coarse,
        keys,
    ) };

    // Reload strip below topbar when plugins are reloading or failed
    if !has_team && global.is_none() {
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
    let hunk_revertable_map = app.state.workspace_diff.as_ref()
        .map(crate::bridge::hunk_revertable_map).unwrap_or_default();
    let diff_workspace_busy = app.run_busy()
        || app.state.workspace_diff.as_ref().is_some_and(|diff| diff.workspace_busy);
    let diff_pending_revert = app.pending_diff_revert.as_ref()
        .map(|pending| (pending.path.clone(), pending.hunk_idx, pending.started_ms));

    let right_drawer_spec = if right_uses_overlay { SpringSpec::PANEL_UNIT } else { SpringSpec::OVERLAY };
    let drawer_w = panes.drawer_w;
    let right_snapshot = right_drawer_open.then(|| PresenceSnapshot::Right(active_right.clone()));
    app.sync_presence(PresenceKey::RightDrawer, right_snapshot, (!right_uses_overlay || security_dialog_open) && !right_drawer_open, right_drawer_spec);
    let stage = Rect::new(
        left_w,
        topbar_rect.bottom(),
        panes.stage_w,
        (vh - topbar_rect.bottom()).max(160.0),
    );
    app.right_stage_metrics = Default::default();
    app.page_frame = Default::default();
    let right = app.presence.get(&PresenceKey::RightDrawer).filter(|_| global.is_none()).and_then(|entry| {
        let PresenceSnapshot::Right(mode) = entry.snapshot else { return None };
        Some((mode.clone(), entry.progress, SurfaceMotion::new(&entry, (vw, 0.0), 0.0, false, &scene)))
    });
    let paint_right = |app: &mut VfWebApp, scene: &mut SceneBuilder, plates: &mut crate::ui::surface::Plates, deck: Option<Rect>| {
        let Some((render_mode, progress, mut motion)) = right.clone() else { return };
        let prev = scene.layer();
        let rect = if plugin_full {
            Rect::new(left_w, topbar_rect.bottom(), drawer_w,
                (deck.map_or(vh, |r| r.y) - topbar_rect.bottom()).max(0.0))
        } else if right_uses_overlay {
            scene.set_layer(vf_gpui::scene::LayerId::Overlay);
            scrim(scene, plates, Scrim::Workbench(&pal), progress);
            if motion.open {
                scene.push_hit(vf_gpui::input::HitRegion {
                    id: "inspector:scrim".into(),
                    rect: Rect::new(0.0, 0.0, vw, vh),
                    cursor: vf_gpui::input::CursorKind::Default,
                    action: "inspector:scrim".into(),
                    payload: String::new(),
                });
            }
            let width = if matches!(
                &render_mode,
                RightStageMode::MemberPeek { .. } | RightStageMode::TurnDetail { member_session: Some(_), .. }
            ) {
                vw
            } else {
                drawer_w
            };
            let rect = Rect::new(vw - width * progress, 0.0, width, vh);
            plates.track_drawer(rect, Rect::new(0.0, 0.0, vw, vh));
            motion.alpha = 1.0;
            rect
        } else {
            Rect::new(vw - drawer_w, topbar_rect.bottom(), drawer_w, vh - topbar_rect.bottom())
        };
        let peeked = match &render_mode {
            RightStageMode::MemberPeek { session_uid } => Some(session_uid.as_str()),
            RightStageMode::Team => app
                .team_selected_member
                .as_deref()
                .or_else(|| app.team.as_ref().map(|t| t.snapshot.lead.as_str())),
            _ => None,
        };
        let peek_data = peeked.and_then(|uid| app.team.as_ref().and_then(|team| build_member_peek(team, uid)));
        let members = app.team.as_ref().map(|team| crate::bridge::build_bento_agents(team, peeked)).unwrap_or_default();
        let member_labels = app.team_member_labels();
        let mut peek_activity = std::mem::take(&mut app.peek_activity);
        let peek_turns = if peek_activity.changes || !motion.open {
            Vec::new()
        } else {
            peeked.and_then(|uid| {
                if app.team.as_ref().is_some_and(|team| team.snapshot.lead == uid) {
                    Some(&app.state)
                } else {
                    app.peek_stream.as_deref().filter(|state| state.matches_session(uid))
                }
            }).map_or_else(Vec::new, |state| {
                let mut peek_open = std::collections::BTreeSet::new();
                peek_activity.fold.collect_open_steps(&mut peek_open);
                if !state.live_output.is_empty() || !peek_activity.fold.live_tool_tails.is_empty() {
                    let wall = app.job_wall_ms();
                    peek_activity.fold.wall_ms = if wall > 0 { wall } else { app.now_ms };
                } else {
                    peek_activity.fold.wall_ms = 0;
                }
                let opts = crate::bridge::StreamBuildOptions::team_member(&peek_open, member_labels.as_ref());
                let mut turns = crate::bridge::build_stream_turns_with_options(state, app.job_wall_ms(), &opts);
                turns.retain(|turn| !turn.blocks.is_empty() || turn.receipt.is_some() || !turn.hide_prompt);
                turns
            })
        };
        let details = if matches!(render_mode, RightStageMode::Details) {
            crate::bridge::build_session_details(&app.state, &app.current_workspace().unwrap_or_default())
        } else { Vec::new() };
        let flash_line = app.mention_flash.as_ref().and_then(|(p, line, started)| {
            (app.now_ms.saturating_sub(*started) < 120).then_some((p.as_str(), *line))
        });
        let worktree_active = app.state.worktree_info.as_ref()
            .is_some_and(|w| w.kind == vf_harness_proto::workspace::IsolationKind::Worktree);
        let review_overlay = crate::review_card::build_overlay(
            app.state.review.as_ref(), app.state.workspace_diff.as_ref().map(|d| &d.file_hashes),
            &changed_files, &app.review_ui, app.now_ms, app.reduced_motion,
        );
        let diff_state = crate::inspector::InspectorDiffViewState {
            expanded_diffs: Some(&app.expanded_diffs),
            collapsed_diffs: Some(&app.collapsed_diffs),
            full_diffs: Some(&app.full_diffs),
            diff_scroll_x: Some(&app.diff_scroll_x),
            hovered_hit_id: app.hovered_hit_id.as_deref(),
            focused_line: app.focused_diff_line.as_ref().map(|(p, idx)| (p.as_str(), *idx)),
            flash_line,
            worktree_active: worktree_active && !has_team,
            has_team,
            plugin_app: Some(&*app),
            turn_app: matches!(render_mode, RightStageMode::TurnDetail { .. }).then_some(&*app),
            team_state: app.team.as_ref(),
            team_selected_member: peeked,
            team_context_member: app.team_context_member.as_deref(),
            team_roster_scroll_y: app.team_roster_scroll_y,
            scroll_y: app.diff_scroll_y,
            narrow: right_uses_overlay,
            workspace_busy: diff_workspace_busy,
            hunk_revertable: Some(&hunk_revertable_map),
            pending_revert: diff_pending_revert.as_ref().map(|(path, hunk, started)| (path.as_str(), *hunk, *started)),
            file_action_menu: if right_uses_overlay { app.file_action_menu.as_deref() } else { None },
            review: (!has_team).then_some(&review_overlay),
            review_key: (!has_team).then_some(review_key),
            review_can_cancel,
            reduced_motion: app.reduced_motion,
        };
        let mut page_frame = crate::view_renderer::PageFrame::default();
        let mut overflow_scroll = None;
        let metrics = motion.paint(scene, |scene| {
            let metrics = render_right_stage(scene, &pal, &crate::browser_measure::LiveMeasurer::new(&app.measurer),
                &render_mode, rect, &changed_files,
                peek_data.as_ref().map(|data| (data, peek_turns.as_slice(), &mut peek_activity)), &members, &details,
                app.now_ms, plugin_full || changes_maximized, &diff_state, plates, &mut page_frame);
            if let Some(menu) = page_frame.overflow.take() {
                overflow_scroll = Some(crate::ui::tabs::overflow_menu(scene, &pal, menu, app.plugin_views.overflow_scroll, touch, plates));
            }
            metrics
        });
        app.peek_activity = peek_activity;
        if motion.open {
            app.page_frame = page_frame;
            if let Some(y) = app.page_frame.scroll_y { app.diff_scroll_y = y; }
            app.right_stage_metrics = metrics;
            app.settle_turn_detail_draw(scene, &pal);
            app.settle_review_scroll();
            app.register_right_scroll(rect, right_uses_overlay);
            app.register_plugin_layout_scrolls();
            if let Some((sidebar, max)) = app.page_frame.sidebar_scroll {
                app.page_interaction.sidebar_scroll = app.page_interaction.sidebar_scroll.min(max);
                let modal = app.page_frame.inspector_resize.is_none() && app.page_frame.category_scroll.is_none();
                app.register_scroll("plugin_sidebar", sidebar, ScrollAxes::Vertical, app.page_interaction.sidebar_scroll, max, modal);
            }
            app.register_plugin_overlay_scrolls();
            if let Some((menu, max)) = app.page_frame.choice_scroll {
                app.register_scroll("plugin_choice", menu, ScrollAxes::Vertical, app.page_interaction.menu_scroll, max, right_uses_overlay);
            }
            if let Some((menu, max)) = overflow_scroll {
                app.register_scroll("plugin_tabs", menu, ScrollAxes::Vertical, app.plugin_views.overflow_scroll, max, right_uses_overlay);
            }
        }
        scene.set_layer(prev);
    };
    if !right_uses_overlay && panes.right_docked() && !plugin_full { paint_right(app, &mut scene, &mut plates, None); }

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
    let active_deck_rect;
    let mut composer_scrolls = false;
    let mut toast_deck = None;
    let mut composer_pointer_inert = overlay_obscuring
        || app.sessions_new_menu_open
        || app.sessions.menu.is_some()
        || app.viewer.is_open();

    let selection_enabled = global.is_none() && !is_empty
        && !app.has_modal_overlay()
        && !app.address_loading
        && !app.processes.open
        && !panes.has_overlay_drawer();
    let selection_scrolled = selection_enabled && !app.detail_selection.is_dragging() && app.scroll_text_selection();
    app.selection_bounds = Rect::default();
    if !selection_enabled { app.selection.set_spans(Vec::new()); }

    if global.is_some() {
        active_deck_rect = None;
        crate::global_stage::render_body(app, &mut scene, &pal, &mut plates, stage, touch);
        app.register_plugin_layout_scrolls();
        if let Some(overflow) = global_tabs {
            let (rect, max) = crate::ui::tabs::overflow_menu(&mut scene, &pal, overflow,
                app.plugin_views.overflow_scroll, touch, &mut plates);
            app.register_scroll("plugin_tabs", rect, ScrollAxes::Vertical,
                app.plugin_views.overflow_scroll, max, true);
        }
        if let Some((sidebar, max)) = app.page_frame.sidebar_scroll {
            app.page_interaction.sidebar_scroll = app.page_interaction.sidebar_scroll.min(max);
            let modal = app.page_frame.inspector_resize.is_none() && app.page_frame.category_scroll.is_none();
            app.register_scroll("plugin_sidebar", sidebar, ScrollAxes::Vertical, app.page_interaction.sidebar_scroll, max, modal);
        }
        app.register_plugin_overlay_scrolls();
        if let Some((rect, max)) = app.page_frame.choice_scroll {
            app.register_scroll("plugin_choice", rect, ScrollAxes::Vertical,
                app.page_interaction.menu_scroll, max, true);
        }
    } else if is_empty {
        app.stream_paint = None;
        app.btw.rect = None;
        app.sync_presence(PresenceKey::Btw, None, true, SpringSpec::OVERLAY);
        let starters = build_launchpad_starters(&app.sessions, &project_cmds, changes_summary.files);
        let models = build_launchpad_models(&app.state);
        let measurer = crate::browser_measure::LiveMeasurer::new(&app.measurer);
        let attachments_target_h = crate::tray_attachments::measure_height(app);
        let (_, attachments_h) = app.deck_tray.sync(0.0, attachments_target_h, app.now_ms);
        let hero_text_w = crate::tokens::single_axis_bounds(stage.x, stage.w, narrow).1 - 30.0;
        let input_lines = crate::deck_vm::composer_lines(app, &draft_text, hero_text_w);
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
                live_input: app.native_text_input(),
            }
        });
        let empty_catalog = app.empty_catalog_notice();
        let launchpad_start = scene.checkpoint();
        let launchpad_drawn = render_launchpad(
            &mut scene,
            &pal,
            &measurer,
            stage,
            &ws_name,
            &ws_path,
            ws_editor_view.as_ref(),
            &starters,
            input_lines,
            &models,
            empty_catalog.as_ref(),
            attachments_h,
            app.now_ms,
            narrow,
            coarse,
        );
        let launchpad = PresenceSnapshot::Launchpad(scene.draw_snapshot(&launchpad_start).into());
        let deck_rect = launchpad_drawn.deck_rect;
        if let (Some(input_rect), Some(editor)) =
            (launchpad_drawn.workspace_input_rect, app.workspace_editor.as_ref())
            && app.native_text_input()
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
        let mut vm = build_deck_vm(app, PulseState::Idle, draft_text.clone(), deck_disabled, false, true);
        vm.input_extra_h = launchpad_drawn.input_extra_h;
        composer_scrolls = launchpad_drawn.input_scrolls;
        if app.launchpad_send_waiting {
            vm.placeholder.clear();
        }
        active_deck_rect = Some(deck_rect);
        let drawn = render_command_deck_with_pointer(
            &mut scene,
            &pal,
            &measurer,
            stage,
            deck_rect,
            attachments_h,
            &vm,
            false,
            app.now_ms,
            coarse,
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
        if let (Some(field), Some(editor)) =
            (launchpad_drawn.workspace_field_rect, ws_editor_view.as_ref())
        {
            crate::launchpad::render_workspace_editor_overlay(
                &mut scene,
                &pal,
                &measurer,
                field,
                editor,
                coarse,
                &mut plates,
            );
        }
        app.sync_presence(PresenceKey::Launchpad, Some(launchpad), false, SpringSpec::OVERLAY);
        crate::deck::render_deck_overlays(app, &mut scene, &pal, &vm, drawn.overlays, &mut plates);
        render_split_menu(app, &mut scene, &pal, keys, &mut plates);
    } else {
        // Active / Team / Completed Single-Axis Work Stream
        let pulse = build_pulse_state(&app.state, app.team.as_ref(), &app.telemetry, app.now_ms, app.job_wall_ms());
        let pulse_open = !matches!(pulse, PulseState::Idle);
        let pulse_works = pulse.shows_work();
        if pulse_open {
            app.last_active_pulse = Some(pulse.clone());
        }
        if app.pulse_target_open != pulse_open {
            app.pulse_target_open = pulse_open;
            app.pulse_progress.retarget(
                f64::from(u8::from(pulse_open)),
                if pulse_open { SpringSpec::OVERLAY } else { SpringSpec::OVERLAY_EXIT },
                app.now_ms as f64, app.motion_cause, app.reduced_motion,
            );
        }
        app.pulse_progress.advance(app.now_ms as f64);
        let pulse_t = app.pulse_progress.position().clamp(0.0, 1.0) as f32;
        let draw_pulse = if pulse_open {
            pulse
        } else if pulse_t > 0.001 {
            app.last_active_pulse.clone().unwrap_or(PulseState::Idle)
        } else {
            PulseState::Idle
        };
        let mut deck_rect = bottom_deck_rect(stage, &draw_pulse, narrow);
        let controls_extra = control_height(coarse) - control_height(false);
        let pulse_h = crate::deck::pulse_height(&draw_pulse, coarse);
        let deck_extra = controls_extra + pulse_h - draw_pulse.height();
        deck_rect.y -= deck_extra;
        deck_rect.h += deck_extra;
        if pulse_t < 0.999 && !matches!(draw_pulse, PulseState::Idle) {
            let full_h = deck_rect.h;
            let anim_h = crate::layout_row::DECK_BODY_H + controls_extra + pulse_h * pulse_t;
            deck_rect.y += full_h - anim_h;
            deck_rect.h = anim_h;
        }
        let deck_running = pulse_works
            || app.state.has_pending_sandbox_grant()
            || app
                .state
                .active_branch_id()
                .and_then(|b| app.state.active_runs.get(b))
                .is_some_and(|r| r.phase == RunPhase::Running);
        crate::tray_queue::sync(app, deck_running, narrow);
        let queue_target_h = if has_team { 0.0 } else { crate::tray_queue::measure_height(app) };
        let attachments_target_h = crate::tray_attachments::measure_height(app);
        let (queue_h, attachments_h) =
            app.deck_tray
                .sync(queue_target_h, attachments_target_h, app.now_ms);
        let tray_h = queue_h + attachments_h;
        // A draft that wraps grows the text area upward by whole lines, up to half the stage.
        let (input_extra_h, scrolls) = crate::deck_vm::flow_input_growth(app, &draft_text, deck_rect.w - 30.0, stage.h);
        composer_scrolls = scrolls;
        deck_rect = crate::deck_tray::DeckTrayState::apply_to_deck_rect(deck_rect, tray_h + input_extra_h);

        let launchpad_sent = std::mem::take(&mut app.launchpad_send_waiting);
        app.sync_presence(PresenceKey::Launchpad, None,
            !launchpad_sent && app.presence.is_logically_open(&PresenceKey::Launchpad), SpringSpec::OVERLAY);
        if let Some(entry) = app.presence.get(&PresenceKey::Launchpad)
            && let PresenceSnapshot::Launchpad(draws) = entry.snapshot
        {
            SurfaceMotion::new(&entry, (0.0, 0.0), 0.0, false, &scene)
                .paint(&mut scene, |scene| scene.replay_draws(draws));
        }
        app.launchpad_prompt_waiting |= launchpad_sent && !has_team;
        if launchpad_sent && let Some(previous) = app.last_deck_rect
        {
            app.launchpad_deck_y = vf_gpui::motion::SpringValue::new(
                f64::from(previous.y - deck_rect.y), SpringSpec::PANEL_PX, app.now_ms as f64,
            );
            app.launchpad_deck_y.retarget(0.0, SpringSpec::PANEL_PX, app.now_ms as f64,
                app.motion_cause, app.reduced_motion);
        }
        deck_rect.y += app.launchpad_deck_y.position() as f32;

        let turns = if has_team {
            Vec::new()
        } else if member_session {
            let mut open = std::collections::BTreeSet::new();
            app.fold.collect_open_steps(&mut open);
            let labels = app.team_member_labels();
            let opts = crate::bridge::StreamBuildOptions::team_member(&open, labels.as_ref());
            crate::bridge::build_stream_turns_with_options(&app.state, app.job_wall_ms(), &opts)
        } else {
            build_stream_turns(&app.state, app.job_wall_ms())
        };

        let first_prompt = turns.first().filter(|turn| !turn.hide_prompt);
        if app.launchpad_prompt_waiting && let Some(turn) = first_prompt {
            app.launchpad_prompt_waiting = false;
            app.sync_presence(PresenceKey::FirstPrompt, Some(PresenceSnapshot::Turn(turn.node_id)),
                false, SpringSpec::OVERLAY);
        }
        app.fold.first_prompt = app.presence.get(&PresenceKey::FirstPrompt).and_then(|entry| {
            match entry.snapshot {
                PresenceSnapshot::Turn(id) if entry.progress < 1.0 => Some((*id, entry.progress)),
                _ => None,
            }
        });

        if app.fold.first_prompt.is_none() {
            app.sync_presence(PresenceKey::FirstPrompt, None, true, SpringSpec::OVERLAY);
        }

        let turn_menu_blocked = app.has_modal_overlay() || app.viewer.is_open() || !prompt_menu;
        let turn_menu = app.turn_menu.filter(|_| !turn_menu_blocked).map(PresenceSnapshot::Turn);
        app.sync_presence(PresenceKey::TurnMenu, turn_menu, turn_menu_blocked, SpringSpec::OVERLAY);
        let turn_menu = app.presence.get(&PresenceKey::TurnMenu).and_then(|entry| match entry.snapshot {
            PresenceSnapshot::Turn(id) => Some(crate::stream::TurnMenuMotion {
                turn: *id,
                surface: SurfaceMotion::new(&entry, (0.0, 0.0), 0.0, false, &scene),
            }),
            _ => None,
        });

        // The stream keeps room for the Deck, the `/btw` card and a notification at the tail.
        let btw_layout = (!has_team).then(|| app.btw.visible(session_uid, &branch_id)).flatten().map(|card| {
            crate::btw_card::layout(&crate::browser_measure::LiveMeasurer::new(&app.measurer), card, stage, deck_rect)
        });
        let deck_top = btw_layout.map_or(deck_rect.y, |layout| layout.rect.y);
        toast_deck = Some(Rect { y: deck_top, ..deck_rect });
        let bottom_pad = stage.bottom() - deck_top + 48.0;
        if app.transcript_scroll.follow_tail && !app.last_transcript_metrics.is_empty() {
            let previous: f32 = app.last_transcript_metrics.iter().map(|item| item.height).sum();
            app.transcript_scroll.scroll_y = (previous - app.stream_bottom_pad + bottom_pad - stage.h).max(0.0);
        }
        app.stream_bottom_pad = bottom_pad;
        let effective_scroll_y = app.transcript_scroll.scroll_y;
        app.fold.inspected_turn = app.turn_detail_target().map(|(turn, _)| turn);
        app.fold.waiting_job = matches!(draw_pulse, PulseState::WaitingJob { .. });
        app.fold.has_draft = !draft_text.trim().is_empty();
        app.fold.deny_and_steer_focus = app.deny_and_steer_focus();
        // The approval split menu flips up from the card top while a card shows.
        app.fold.split_menu_deck_top = deck_top;
        app.locate_before_stream();
        let anchoring = !app.transcript_scroll.follow_tail;
        let align_moving_tail = app.transcript_scroll.follow_tail
            && (app.pulse_progress.is_animating() || app.launchpad_deck_y.is_animating());
        let tail_offset = |layout: StreamLayout, drawn_y: f32| {
            let target = (layout.total_h - stage.h).max(0.0);
            (align_moving_tail && (target - drawn_y).abs() * dpr > 0.5).then_some(target)
        };
        let wall_ms = app.job_wall_ms() as i64;
        let question_outside = app.team.as_ref().and_then(|team| team.question_out_of_view.as_ref().map(|(id, _)| *id));
        let mut cached_spans = None;
        let layout = if let Some(team) = &mut app.team {
            app.stream_paint = None;
            let measure = crate::browser_measure::LiveMeasurer::new(&app.measurer);
            let checkpoint = align_moving_tail.then(|| scene.checkpoint());
            let sticky = (team.sticky_shown, team.sticky_started_ms);
            let brief_files = app.team_create.as_ref().map(|pending| pending.blobs()).unwrap_or_default();
            let mut draw = |scene: &mut SceneBuilder, team: &mut crate::app::team::TeamState, scroll_y| crate::team_feed::render(
                scene, &pal, &measure, team, &app.state, &mut app.fold, stage, scroll_y,
                app.now_ms, wall_ms, app.state.clock_offset_ms, narrow, bottom_pad,
                selection_enabled, &mut app.turn_tops,
                app.team_create.as_ref().map(|pending| (pending.brief.as_str(), brief_files.as_slice())), app.reduced_motion, anchoring,
            );
            let layout = draw(&mut scene, team, effective_scroll_y);
            if let Some(target) = tail_offset(layout, effective_scroll_y)
                && let Some(checkpoint) = checkpoint
            {
                scene.rollback(checkpoint);
                (team.sticky_shown, team.sticky_started_ms) = sticky;
                app.transcript_scroll.scroll_y = target;
                draw(&mut scene, team, target)
            } else {
                layout
            }
        } else {
            let measurer = crate::browser_measure::LiveMeasurer::new(&app.measurer);
            let mut key = StreamPaintKey {
                turns,
                stage,
                scroll_y: effective_scroll_y,
                bottom_pad,
                mode: app.mode,
                dpr,
                measurement_revision: measurer.measurement_revision(),
                // The viewer covers the stream and its hover actions.
                hovered_turn: app.hovered_turn.filter(|_| !app.viewer.is_open()),
                selected_turns: selection_enabled.then(|| app.selection.selected_owner_turns()).flatten(),
                turn_menu,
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
                let mut draw = |stream: &mut SceneBuilder, scroll_y| render_work_stream(
                    stream, &pal, &measurer, stage, scroll_y, &key.turns,
                    key.hovered_turn, key.turn_menu, &mut app.fold, &mut app.turn_tops,
                    app.now_ms, narrow, bottom_pad, anchoring, key.read_only, keys, true, key.selected_turns,
                );
                let mut layout = draw(&mut stream, effective_scroll_y);
                // A live arrival can change content height as the deck moves. Use the measured
                // extent before publishing the frame so neither change leaves a one-frame gap.
                if let Some(target) = tail_offset(layout, effective_scroll_y) {
                    stream = new_scene();
                    layout = draw(&mut stream, target);
                    app.transcript_scroll.scroll_y = target;
                    key.scroll_y = target;
                }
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
        use vf_gpui::virtual_list::VirtualItemMetrics;
        if has_team || app.turn_tops.is_empty() {
            app.last_transcript_metrics = vec![VirtualItemMetrics { id: "stream".to_owned(), height: total_h }];
        } else {
            // The piece anchor has already moved the scroll offset, so reconcile only clamps it.
            app.transcript_scroll.anchor_id = None;
            let mut top = 0.0;
            app.last_transcript_metrics = app.turn_tops.iter().enumerate().map(|(index, (id, _))| {
                let bottom = app.turn_tops.get(index + 1).map_or(total_h, |(_, next)| next + 16.0);
                let height = bottom - top;
                top = bottom;
                VirtualItemMetrics { id: id.to_string(), height }
            }).collect();
        }
        // Keep the newest step in view while the reader follows the tail. A changed offset
        // paints once more at the new position.
        let before = app.transcript_scroll.scroll_y;
        app.transcript_scroll.reconcile(&app.last_transcript_metrics, stage.h);
        if (app.transcript_scroll.scroll_y - before).abs() > 0.5 {
            app.needs_rerender = true;
        }

        app.register_scroll("timeline", Rect::new(stage.x, stage.y, stage.w, (deck_rect.y - stage.y).max(0.0)),
            ScrollAxes::Vertical, app.transcript_scroll.scroll_y, (total_h - stage.h).max(0.0), false);

        // The wash of a located message lies over the drawn stream. `sel` is translucent, so a
        // prompt block shows through it as well as reply text.
        if let Some((wash, alpha)) = app.locate_wash(stage, narrow) {
            scene.push_clip(stage);
            scene.fill_rect(wash, pal.sel.faded(alpha), crate::tokens::R_CHIP);
            scene.pop_clip();
        }

        if selection_enabled {
            app.selection.set_spans(cached_spans.unwrap_or_else(|| scene.take_selectable_text()));
            app.selection_bounds = stage.intersect(Rect::new(
                stage.x, layout.sticky_bottom, stage.w, (deck_top - layout.sticky_bottom).max(0.0),
            ));
            if selection_scrolled {
                app.extend_text_selection();
            }
            let measurer = crate::browser_measure::LiveMeasurer::new(&app.measurer);
            let sel_rects = app.selection.highlight_rects(&measurer);
            if !sel_rects.is_empty() {
                let sel_bg = pal.selection_wash;
                scene.push_clip(stage);
                for rect in sel_rects {
                    scene.fill_rect(rect.intersect(app.selection_bounds), sel_bg, 0.0);
                }
                scene.pop_clip();
            }
        }

        let mut vm = build_deck_vm(app, draw_pulse, draft_text.clone(), deck_disabled, has_team, false);
        if !has_team {
            vm.running = deck_running;
        }
        vm.input_extra_h = input_extra_h;
        active_deck_rect = Some(deck_rect);
        let measurer = crate::browser_measure::LiveMeasurer::new(&app.measurer);
        let drawn = render_command_deck_with_pointer(
            &mut scene,
            &pal,
            &measurer,
            stage,
            deck_rect,
            tray_h,
            &vm,
            true,
            app.now_ms,
            coarse,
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
        // narrow drawers cover it, and the `⌘K` palette covers it.
        let btw = crate::btw_card::snapshot(&mut app.btw, btw_layout)
            .map(|(rect, card)| PresenceSnapshot::Btw(rect, Box::new(card)));
        let other_branch = app.presence.get(&PresenceKey::Btw).is_some_and(|entry| {
            matches!(entry.snapshot, PresenceSnapshot::Btw(_, card)
                if card.session_uid != session_uid || card.branch_id != branch_id)
        });
        app.sync_presence(PresenceKey::Btw, btw, other_branch, SpringSpec::OVERLAY);
        if let Some(entry) = app.presence.get(&PresenceKey::Btw)
            && let PresenceSnapshot::Btw(rect, card) = entry.snapshot
        {
            let motion = SurfaceMotion::new(&entry, (0.0, 0.0), 8.0, false, &scene);
            let measurer = crate::browser_measure::LiveMeasurer::new(&app.measurer);
            motion.paint(&mut scene, |scene| crate::btw_card::draw_card(
                scene, &pal, &measurer, card, *rect, card.scroll_y, app.now_ms, &mut plates,
            ));
            app.btw.rect = motion.open.then(|| motion.rect(*rect));
        }
        composer_pointer_inert |= drawn.overlays.context.is_some()
            || drawn.overlays.menu.is_some()
            || app.fold.deferred_split_menu.is_some();
        crate::deck::render_deck_overlays(app, &mut scene, &pal, &vm, drawn.overlays, &mut plates);
        render_split_menu(app, &mut scene, &pal, keys, &mut plates);
    }

    if left_uses_overlay {
        if let Some(entry) = app.presence.get(&PresenceKey::LeftDrawer) {
            let progress = entry.progress;
            let mut motion = SurfaceMotion::new(&entry, (0.0, 0.0), 0.0, false, &scene);
            motion.alpha = 1.0;
            let w = RAIL_WIDTH.min(vw - 44.0);
            paint_rail(app, &mut scene, &pal, &mut plates, Rect::new(-w * (1.0 - progress), 0.0, w, vh),
                is_empty, keys, true, motion, progress);
        }
    }
    if right_uses_overlay || plugin_full {
        paint_right(app, &mut scene, &mut plates, active_deck_rect);
    }

    let previous_layer = scene.layer();
    scene.set_layer(vf_gpui::scene::LayerId::Overlay);
    let palette_blocked = security_dialog_open || app.tree_nav.is_visible();
    let palette_snapshot = (palette_open && !palette_blocked).then(|| {
        let query = &app.palette_query;
        let list = app.palette_list();
        let sel = app.palette_selected().min(list.rows.len().saturating_sub(1));
        PresenceSnapshot::Palette(query.clone(), list, sel)
    });
    app.sync_presence(PresenceKey::CommandPalette, palette_snapshot, palette_blocked, SpringSpec::OVERLAY);
    if let Some(entry) = app.presence.get(&PresenceKey::CommandPalette)
        && let PresenceSnapshot::Palette(query, list, sel) = entry.snapshot
    {
        let motion = SurfaceMotion::new(&entry, (vw * 0.5, crate::tokens::PALETTE_TOP.min((vh * 0.14).max(24.0))), 0.0, true, &scene);
        let first = plates.floats.len();
        scrim(&mut scene, &mut plates, Scrim::Workbench(&pal), motion.alpha);
        let (input_rect, scroll_rect, max_scroll) = motion.paint(&mut scene, |scene| render_omni_palette(
            scene, &pal, &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            vw, vh, &mut plates, query, list, *sel, app.palette_scroll,
            app.native_text_input(), keys, app.modality.coarse_pointer, app.now_ms,
        ));
        motion.plates(&mut plates, first, dpr);
        if app.native_text_input() {
            let mut anchor = vf_gpui::anchor::DomAnchor::ephemeral_input(
                "vf-cmdk", "palette", motion.rect(input_rect), "Search, or / @ :", query,
            );
            anchor.inert = !motion.open;
            scene.push_anchor(anchor);
        }
        if motion.open {
            app.register_scroll("palette", motion.rect(scroll_rect), ScrollAxes::Vertical, app.palette_scroll, max_scroll, true);
        }
    }

    let process_snapshot = process_anchor.filter(|_| app.processes.open).map(|anchor| {
        PresenceSnapshot::Processes(anchor, app.processes.rows(&app.state).into_iter().cloned().collect(), app.processes.selected)
    });
    app.sync_presence(PresenceKey::ProcessesPopover, process_snapshot, overlay_obscuring, SpringSpec::OVERLAY);
    if let Some(entry) = app.presence.get(&PresenceKey::ProcessesPopover)
        && let PresenceSnapshot::Processes(anchor, rows, selected) = entry.snapshot
    {
        let motion = SurfaceMotion::new(&entry, (0.0, 0.0), -4.0, false, &scene);
        let (rect, max) = motion.paint(&mut scene, |scene| crate::proc_popover::render(
            scene, &pal, &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            *anchor, topbar_rect.bottom(), &rows.iter().collect::<Vec<_>>(), *selected,
            app.interaction.hovered_id(), app.job_wall_ms(), narrow, touch, app.processes.scroll_y, &mut plates,
        ));
        if motion.open { app.register_scroll("processes", motion.rect(rect), ScrollAxes::Vertical, app.processes.scroll_y, max, true); }
    }

    scene.set_layer(previous_layer);

    render_dialog(app, &mut scene, &pal, keys, &mut plates);
    if !app.dialogs.is_open() && !app.state.has_pending_approval()
        && let Some(confirm) = &app.plugin_views.confirmation
    {
        let measurer = crate::browser_measure::LiveMeasurer::new(&app.measurer);
        crate::dialogs::render_plugin_confirmation(&mut scene, &pal, &measurer, keys, coarse, confirm, &mut plates);
    }

    // Ring 0: the host menu and, over a security dialog's scrim, its button are drawn after
    // every dialog, so Safe mode and Recovery stay reachable.
    let host_button = crate::topbar::host_menu_button(vw, coarse);
    if security_dialog_open {
        let prev = scene.layer();
        scene.set_layer(vf_gpui::scene::LayerId::Overlay);
        crate::topbar::draw_host_menu_button(&mut scene, &pal, host_button, &app.state);
        scene.set_layer(prev);
    }
    let menu_top = topbar_h + 4.0;
    let previous_layer = scene.layer();
    app.host_menu_controls.hand_off = app.can_hand_off() && !app.has_blocking_dialog();
    app.sync_presence(PresenceKey::HostMenu, app.host_menu_open.then_some(PresenceSnapshot::Unit),
        false, SpringSpec::OVERLAY);
    if let Some(entry) = app.presence.get(&PresenceKey::HostMenu) {
        let motion = SurfaceMotion::new(&entry, (0.0, 0.0), -4.0, false, &scene);
        let first = plates.floats.len();
        let css_plate = !scene.has_overlay();
        scene.set_layer(vf_gpui::scene::LayerId::Overlay);
        let rect = motion.paint(&mut scene, |scene| render_host_menu(
            &app.state, host_button, !app.state.safe_mode && !security_dialog_open,
            &mut app.popover_scroll_y, &mut app.popover_max_scroll_y, vw, vh, menu_top,
            &app.theme, app.mode, &app.host_menu_controls, app.now_ms, app.reduced_motion, coarse,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer), scene,
            if app.presence.get(&PresenceKey::Dialog).is_some() { FloatDepth::Nested } else { FloatDepth::Base },
            !css_plate, &mut plates,
        ));
        motion.plates(&mut plates, first, dpr);
        if motion.open {
            app.register_scroll("host_menu", motion.rect(rect), ScrollAxes::Vertical, app.popover_scroll_y,
                app.popover_max_scroll_y, true);
        }
    }

    scene.set_layer(previous_layer);

    let previous_layer = scene.layer();
    scene.set_layer(vf_gpui::scene::LayerId::Overlay);
    // An actionable toast takes the same slot as the plain toast it replaces.
    let toast_snapshot = if let Some(toast) = &app.undo_toast {
        let plain_replaced = app.presence.get(&PresenceKey::Toast).is_some_and(|entry| {
            matches!(entry.snapshot, PresenceSnapshot::Toast(old, None)
                if app.state.toast.as_ref() == Some(old))
        });
        if plain_replaced {
            app.state.toast = None;
        }
        Some(PresenceSnapshot::Toast(
            crate::state::ToastMessage { text: toast.text.clone(), tone: toast.tone },
            Some(crate::state::ToastAction {
                label: toast.action_label.clone(),
                action: "toast:action".to_owned(), payload: String::new(), expires_at_ms: toast.until_ms,
            }),
        ))
    } else {
        app.state.toast.clone().map(|toast| PresenceSnapshot::Toast(toast, app.state.toast_action.clone()))
    };
    app.sync_presence(PresenceKey::Toast, toast_snapshot, false, SpringSpec::OVERLAY);
    if let Some(entry) = app.presence.get(&PresenceKey::Toast)
        && let PresenceSnapshot::Toast(toast, action) = entry.snapshot
    {
        let archive = app.undo_toast.as_ref().is_some_and(|toast| toast.action == "sessions:unarchive");
        let drawer = panes.has_overlay_drawer();
        let deck = toast_deck.filter(|_| !drawer);
        let (left, right, bottom) = if let Some(deck) = deck {
            (deck.x, deck.right(), deck.y - 8.0)
        } else {
            let footer = app.page_frame.footer.filter(|rect| !drawer && (global.is_some() || rect.x < stage.right()));
            (
                if drawer { 16.0 } else { stage.x + 16.0 },
                if drawer { vw - 16.0 } else { stage.right() - 16.0 },
                footer.map_or(vh - 16.0, |rect| rect.y - 12.0),
            )
        };
        let motion = SurfaceMotion::new(&entry, (0.0, 0.0), 8.0, false, &scene);
        let first = plates.floats.len();
        let modal = app.presence.get(&PresenceKey::Dialog).is_some();
        let opaque = archive || modal || plates.has_drawer();
        let top = topbar_h + 12.0;
        let area = Rect::new(left, top, (right - left).max(1.0), bottom - top);
        motion.paint(&mut scene, |scene| render_toast(
            scene, &pal, &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            &toast.text, toast.tone, action.as_ref(), area, touch,
            opaque, if modal { FloatDepth::Nested } else { FloatDepth::Base }, &mut plates,
        ));
        motion.plates(&mut plates, first, dpr);
    }

    scene.set_layer(previous_layer);

    let layer_before_popover = scene.layer();
    scene.set_layer(vf_gpui::scene::LayerId::Overlay);
    let mention_blocked = security_dialog_open || palette_open || app.tree_nav.is_visible();
    let mut mention_key = None;
    let mention_snapshot = active_deck_rect.filter(|_| !mention_blocked).and_then(|rect| {
        let draft = if let Some(tkey) = app.active_team_draft_key() {
            app.composer.draft_for(&tkey, "main")
        } else {
            app.composer.draft_for(session_uid, &branch_id)
        };
        let (items, at, selected) = if app.mention_open
            && let Some((_, query)) = crate::mention_menu::active_at_token(&draft.text)
        {
            (crate::mention_menu::build_at_items(&app.state, app.team.as_ref(), query), true, app.mention_selected)
        } else if app.composer.slash_menu_open {
            (crate::mention_menu::build_slash_items(&app.composer, &app.state, &draft.text, app.hide_solo_slash()), false, app.composer.slash_selected)
        } else { return None };
        if items.is_empty() { return None; }
        let selected = selected.min(items.len().saturating_sub(1));
        mention_key = Some((at, draft.text, selected));
        Some(PresenceSnapshot::Mention(rect, at, items, selected))
    });
    let reveal_selected = app.sync_mention_menu_scroll(mention_key);
    app.sync_presence(PresenceKey::MentionMenu, mention_snapshot, mention_blocked, SpringSpec::OVERLAY);
    if let Some(entry) = app.presence.get(&PresenceKey::MentionMenu)
        && let PresenceSnapshot::Mention(rect, at, items, selected) = entry.snapshot
    {
        let motion = SurfaceMotion::new(&entry, (0.0, 0.0), 4.0, false, &scene);
        let (menu_rect, max_scroll) = motion.paint(&mut scene, |scene| {
            crate::mention_menu::render_mention_popup(
                scene, &pal, &crate::browser_measure::LiveMeasurer::new(&app.measurer),
                items, *selected, *at, *rect, topbar_h, touch, &mut app.mention_menu_scroll,
                reveal_selected, &mut plates,
            )
        });
        if motion.open {
            app.register_scroll("mention_menu", motion.rect(menu_rect), ScrollAxes::Vertical,
                app.mention_menu_scroll, max_scroll, true);
        }
    }
    app.reconcile_team_context_popover();
    if let Some(uid) = app.team_context_member.clone()
        && matches!(app.right_stage, RightStageMode::Team)
        && !security_dialog_open
        && !palette_open
        && !app.tree_nav.is_visible()
    {
        let anchor = app.right_stage_metrics.team_context_anchor.or(app.team_context_anchor);
        if let Some(anchor) = anchor
            && let Some(pop) = crate::deck_vm::build_member_context_popover(app, &uid)
        {
            app.team_context_anchor = Some(anchor);
            let measure = crate::browser_measure::LiveMeasurer::new(&app.measurer);
            let model_anchor =
                crate::deck_popovers::render_context_popover(&mut scene, &pal, &measure, anchor, &pop, &mut plates);
            if app.team_model_menu_open
                && let Some(model_anchor) = model_anchor
            {
                let current = pop.member_model.as_deref().unwrap_or("");
                let menu = crate::bridge::build_team_model_menu(&app.state, current);
                let (menu_rect, max_scroll) = crate::deck_popovers::render_team_model_menu(
                    &mut scene,
                    &pal,
                    &measure,
                    model_anchor,
                    &menu,
                    &uid,
                    app.team_model_menu_scroll,
                    coarse,
                    &mut plates,
                );
                app.register_scroll(
                    "team_model_menu",
                    menu_rect,
                    ScrollAxes::Vertical,
                    app.team_model_menu_scroll,
                    max_scroll,
                    true,
                );
            }
        }
    }
    scene.set_layer(layer_before_popover);

    let tree_snapshot = crate::tree_nav::snapshot(app);
    app.sync_presence(PresenceKey::TreeNavigator, tree_snapshot.map(|s| PresenceSnapshot::Tree(Box::new(s))),
        security_dialog_open || palette_open || app.address_loading, SpringSpec::OVERLAY);
    if let Some(entry) = app.presence.get(&PresenceKey::TreeNavigator)
        && let PresenceSnapshot::Tree(tree) = entry.snapshot
    {
        let motion = SurfaceMotion::new(&entry, (stage.x + stage.w * 0.5, crate::tokens::PALETTE_TOP.min((vh * 0.14).max(24.0))), 0.0, !crate::tree_nav::fills_stage(stage), &scene);
        let previous = scene.layer();
        scene.set_layer(vf_gpui::scene::LayerId::Overlay);
        let first = plates.floats.len();
        scrim(&mut scene, &mut plates, Scrim::Workbench(&pal), motion.alpha);
        let (rect, offset, max_scroll) = motion.paint(&mut scene, |scene| {
            crate::tree_nav::render(app, tree, scene, &pal, stage, keys, &mut plates, motion)
        });
        motion.plates(&mut plates, first, dpr);
        if motion.open {
            if let Some(panel) = &mut app.tree_nav.open {
                panel.scroll = offset;
                panel.scroll_limit = max_scroll;
                panel.keep_selected_visible = false;
            }
            app.register_scroll("tree_nav", motion.rect(rect), ScrollAxes::Vertical, offset, max_scroll, true);
        }
        scene.set_layer(previous);
    }
    app.viewer.settle(app.now_ms);
    {
        let measurer = crate::browser_measure::LiveMeasurer::new(&app.measurer);
        app.viewer.render(&mut scene, &pal, &measurer, Rect::new(0.0, 0.0, vw, vh), narrow, coarse, app.now_ms);
    }
    // The context menu sits over every surface it can open on, the viewer included.
    let context_menu = app.context_menu.clone().map(|menu| PresenceSnapshot::ContextMenu(Box::new(menu)));
    app.sync_presence(PresenceKey::ContextMenu, context_menu, false, SpringSpec::OVERLAY);
    if let Some(entry) = app.presence.get(&PresenceKey::ContextMenu)
        && let PresenceSnapshot::ContextMenu(menu) = entry.snapshot
    {
        let motion = SurfaceMotion::new(&entry, menu.at, 0.0, true, &scene);
        let previous = scene.layer();
        scene.set_layer(vf_gpui::scene::LayerId::Overlay);
        let first = plates.floats.len();
        let measurer = crate::browser_measure::LiveMeasurer::new(&app.measurer);
        motion.paint(&mut scene, |scene| crate::context_menu::render(scene, &pal, &measurer, menu, (vw, vh), &mut plates));
        motion.plates(&mut plates, first, dpr);
        scene.set_layer(previous);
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
            &mut plates,
        );
    }

    render_rename(app, &mut scene, panes.rail != PanePlacement::Closed);
    app.state.boundary.end_pass(app.local_clock_ms);
    let tail = scene.finish();
    let mut frame = if let (Some(mut prefix), Some(stream)) = (prefix, stream_frame) {
        append_frame(&mut prefix, stream);
        append_frame(&mut prefix, tail);
        prefix
    } else {
        tail
    };
    app.register_nested_scroll(&frame);
    frame.cursor = app.current_cursor;
    plates.take_canvas_scrims(&mut frame, &pal, &app.theme, app.mode);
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
    app.finish_motion_frame();
    plates.clear_float_bounds();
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
    let placeholder = if let Some(team) = &app.team {
        team.composer_placeholder()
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

    let ephemeral_opacity = frame.dom_anchors.iter().find_map(|anchor| {
        let key = match anchor.id.as_str() {
            "vf-cmdk" => PresenceKey::CommandPalette,
            "vf-session-title" => PresenceKey::Rename,
            "vf-tree-search" | "vf-tree-label" => PresenceKey::TreeNavigator,
            _ => return None,
        };
        app.presence.get(&key).and_then(|entry| (entry.progress < 1.0).then_some(entry.progress))
    });
    RenderedAppFrame {
        scene: frame,
        content_unchanged,
        content_damage,
        overlay_unchanged,
        scrim: plates.scrim_spec(),
        float_plates: plates.floats,
        composer_text: draft_text,
        composer_placeholder: placeholder,
        composer_disabled: composer_blocked,
        ephemeral_opacity,
        composer_theme: ComposerDomTheme {
            foreground: pal.fg1.to_hex(),
            muted_foreground: pal.fg3.to_hex(),
            font_sans: geom.font_sans.clone(),
            font_size_px: prompt_tm.size,
            line_height_px: prompt_tm.line_height,
            ui_font_size_px: TypeRole::Ui.metrics().size,
            mono_font_size_px: TypeRole::Mono.metrics().size,
        },
        safe_mode: app.state.safe_mode,
        title: app.page_title(session_title),
        away: app.away_mark(),
        security_dialog_open,
        reduced_motion: app.reduced_motion,
        next_timer_ms: app.compute_next_timer_ms(),
        live_announcement: app.live_announcement.take(),
        composer_clip: None,
        composer_scrolls,
        intents: std::mem::take(&mut app.frame_intents),
    }
}

pub(crate) fn paint_stage_background(app: &VfWebApp, scene: &mut SceneBuilder, pal: &Palette2026, rect: Rect) {
    let color = if app.state.safe_mode { pal.bg1 } else { app.theme.color(app.mode, "paper") };
    scene.fill_rect(rect, color, 0.0);
}

fn render_rename(app: &mut VfWebApp, scene: &mut SceneBuilder, rail_open: bool) {
    let key = PresenceKey::Rename;
    let occluded = !rail_open || app.has_modal_overlay() || app.viewer.is_open();
    if occluded {
        app.sessions.editing = None;
    }
    if app.sessions.editing.is_none() {
        app.sync_presence(key, None, true, SpringSpec::OVERLAY);
    }
    if let Some(entry) = app.presence.get(&key)
        && let PresenceSnapshot::Rename(_, rect, title) = entry.snapshot
    {
        let motion = SurfaceMotion::new(&entry, (rect.x + rect.w * 0.5, rect.y + rect.h * 0.5), 0.0, true, scene);
        let mut anchor = vf_gpui::anchor::DomAnchor::ephemeral_input(
            "vf-session-title", "session-title", motion.rect(*rect), "Session title", title,
        );
        anchor.inert = !motion.open;
        scene.push_anchor(anchor);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DialogKind {
    IrreversibleRevert(String, String, Option<usize>),
    Apply(crate::inspector::ApplyTargetKind),
    Retire(String),
    ArchiveTeam(i64),
    ArchiveWorktree(String),
    Rollback(crate::rollback::RollbackRequest),
    Security(u64),
}

fn render_dialog(
    app: &mut VfWebApp, scene: &mut SceneBuilder, pal: &Palette2026, keys: Keycaps,
    plates: &mut crate::ui::surface::Plates,
) {
    use vf_gpui::scene::LayerId;
    let kind = if let Some(dialog) = &app.irreversible_revert_dialog {
        use vf_harness_proto::workspace::RevertDiffRequest;
        let (RevertDiffRequest::File { path, .. } | RevertDiffRequest::Hunk { path, .. }) = &dialog.request;
        Some(DialogKind::IrreversibleRevert(dialog.session_uid.clone(), path.clone(), dialog.hunk_idx))
    } else if let Some(dialog) = &app.apply_dialog {
        Some(DialogKind::Apply(dialog.target.clone()))
    } else if let Some(dialog) = &app.retire_member {
        Some(DialogKind::Retire(dialog.uid.clone()))
    } else if let Some(dialog) = &app.archive_team {
        Some(DialogKind::ArchiveTeam(dialog.team_id))
    } else if let Some(dialog) = &app.archive_worktree_dialog {
        Some(DialogKind::ArchiveWorktree(dialog.session_uid.clone()))
    } else if let Some(dialog) = &app.rollback {
        Some(DialogKind::Rollback(dialog.request.clone()))
    } else {
        app.dialogs.active.as_ref().map(|dialog| DialogKind::Security(dialog.opened_at_ms))
    };
    // Queued dialogs share a scrim while their contents change.
    let key = PresenceKey::Dialog;
    let modal_replaced = kind.is_none() && app.has_modal_overlay();
    let snapshot = kind.map(|kind| {
        let (draws, bounds) = app.presence.get(&key).and_then(|entry| match entry.snapshot {
            PresenceSnapshot::Dialog(old, draws, bounds) if *old == kind => Some((draws.clone(), *bounds)),
            _ => None,
        }).unwrap_or_default();
        PresenceSnapshot::Dialog(kind, draws, bounds)
    });
    app.sync_presence(key, snapshot, modal_replaced, SpringSpec::OVERLAY);
    let Some(entry) = app.presence.get(&key) else { return };
    let PresenceSnapshot::Dialog(kind, draws, bounds) = entry.snapshot else { return };
    let kind = kind.clone();
    let (vw, vh) = (scene.viewport_width(), scene.viewport_height());
    let motion = SurfaceMotion::new(&entry, (vw * 0.5, vh * 0.5), 0.0, true, scene);
    let previous = scene.layer();
    if !matches!(kind, DialogKind::Security(_) | DialogKind::Rollback(_)) {
        scene.set_layer(LayerId::Overlay);
    }
    let shade = match kind {
        DialogKind::Retire(_) | DialogKind::ArchiveTeam(_) => Scrim::Workbench(pal),
        DialogKind::Security(_) | DialogKind::Rollback(_) => Scrim::InlineDialog(&app.theme, app.mode),
        _ => Scrim::Dialog(&app.theme, app.mode),
    };
    scrim(scene, plates, shade, motion.alpha);
    if motion.open {
        let draws = motion.paint(scene, |scene| {
            let start = scene.checkpoint();
            paint_dialog_contents(app, scene, pal, keys, vw, vh, plates);
            scene.draw_snapshot(&start)
        });
        app.presence.update_snapshot(&key, PresenceSnapshot::Dialog(kind, draws.into(), plates.dialog_bounds));
    } else {
        motion.paint(scene, |scene| {
            if let Some(rect) = bounds {
                plates.record_float(scene, *rect);
            }
            scene.replay_draws(draws);
        });
    }
    scene.set_layer(previous);
}

fn paint_dialog_contents(
    app: &mut VfWebApp,
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    keys: Keycaps,
    vw: f32,
    vh: f32,
    plates: &mut crate::ui::surface::Plates,
) {
    if let Some(dlg) = app.irreversible_revert_dialog.as_ref() {
        crate::inspector::render_irreversible_revert_dialog(
            scene,
            pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            dlg,
            app.now_ms,
            vw,
            vh,
            keys,
            app.modality.coarse_pointer,
            plates,
        );
    } else if let Some(dlg) = app.apply_dialog.as_ref() {
        crate::inspector::render_apply_preflight_dialog(
            scene,
            pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            dlg,
            app.now_ms,
            vw,
            vh,
            keys,
            app.modality.coarse_pointer,
            plates,
        );
    } else if app.retire_member.is_some() || app.archive_team.is_some() {
        crate::team_tab::confirmation(scene, pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            Rect::new(0.0, 0.0, vw, vh), app.retire_member.as_ref(), app.archive_team.as_ref(), keys,
            app.modality.coarse_pointer, plates);
    } else if let Some(dlg) = app.archive_worktree_dialog.as_ref() {
        crate::inspector::render_archive_worktree_dialog(
            scene,
            pal,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            dlg,
            vw,
            vh,
            app.modality.coarse_pointer,
            plates,
        );
    } else if let Some(dialog) = app.rollback.as_mut() {
        let total = 1 + app.dialogs.total_count();
        dialog.set_coarse_pointer(app.modality.coarse_pointer);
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
            scene,
            plates,
        );
    } else if app.dialogs.is_open() {
        render_security_dialog(
            &mut app.dialogs,
            vw,
            vh,
            app.now_ms,
            app.reduced_motion,
            app.modality.coarse_pointer,
            &app.theme,
            app.mode,
            &crate::browser_measure::LiveMeasurer::new(&app.measurer),
            keys,
            scene,
            plates,
        );
    }
}

fn render_split_menu(app: &mut VfWebApp, scene: &mut SceneBuilder, pal: &Palette2026, keys: Keycaps, plates: &mut crate::ui::surface::Plates) {
    let blocked = app.has_modal_overlay();
    let snapshot = (!blocked).then(|| app.fold.deferred_split_menu.clone()).flatten().map(PresenceSnapshot::Split);
    app.sync_presence(PresenceKey::SplitMenu, snapshot, blocked, SpringSpec::OVERLAY);
    if let Some(entry) = app.presence.get(&PresenceKey::SplitMenu)
        && let PresenceSnapshot::Split(menu) = entry.snapshot
    {
        let previous = scene.layer();
        scene.set_layer(vf_gpui::scene::LayerId::Overlay);
        SurfaceMotion::new(&entry, (0.0, 0.0), 4.0, false, scene).paint(scene, |scene| {
            crate::stream::render_deferred_split_menu(scene, pal, &crate::browser_measure::LiveMeasurer::new(&app.measurer), menu, keys, plates);
        });
        scene.set_layer(previous);
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_rail(
    app: &mut VfWebApp, scene: &mut SceneBuilder, pal: &Palette2026,
    plates: &mut crate::ui::surface::Plates, rect: Rect, is_empty: bool,
    keys: Keycaps, narrow: bool, motion: SurfaceMotion, progress: f32,
) {
    let prev = scene.layer();
    if narrow {
        scene.set_layer(vf_gpui::scene::LayerId::Overlay);
        let viewport = Rect::new(0.0, 0.0, scene.viewport_width(), scene.viewport_height());
        scrim(scene, plates, Scrim::Drawer(pal), progress);
        plates.track_drawer(rect, viewport);
        if motion.open { crate::ui::block_hits(scene, viewport, "rail:scrim"); }
    }
    let measure = crate::browser_measure::LiveMeasurer::new(&app.measurer);
    let active_uid = app.active_rail_uid().map(str::to_owned);
    let touch = app.modality.coarse_pointer;
    let plugins = crate::global_stage::rail_plugins(&app.state);
    let footer_h = crate::global_stage::rail_height(plugins.len(), touch);
    let global = app.global.route.is_some();
    let dot_ms = if app.reduced_motion { 0 } else { app.now_ms };
    let more = motion.paint(scene, |scene| {
        render_run_rail(
            scene, pal, &measure, &mut app.sessions, &app.state, rect, is_empty,
            active_uid.as_deref(), app.now_ms, narrow, touch, keys, footer_h, !global,
        );
        crate::global_stage::render_rail(&app.state, &app.global, scene, pal, &measure, rect, &plugins, touch, dot_ms, plates)
    });
    if motion.open && let Some((rect, max)) = more {
        app.register_scroll("global_rail", motion.rect(rect), ScrollAxes::Vertical, app.global.more_scroll, max, true);
    }
    if motion.open {
        app.register_scroll("rail", motion.rect(app.sessions.list_rect), ScrollAxes::Vertical,
            app.sessions.scroll_y, app.sessions.max_scroll_y, narrow);
    }
    let blocked = !motion.open || app.has_modal_overlay() || app.viewer.is_open();
    let row_menu = app.sessions.menu.as_ref().filter(|_| !blocked).and_then(|uid| {
        let (_, row) = app.sessions.row_rects.iter().find(|(id, _)| id == uid)?;
        let archived = app.sessions.row(uid).is_some_and(|row| row.archived);
        Some(PresenceSnapshot::RowMenu(uid.clone(), *row, rect, archived))
    });
    app.sync_presence(PresenceKey::RowMenu, row_menu, blocked, SpringSpec::OVERLAY);
    if let Some(entry) = app.presence.get(&PresenceKey::RowMenu)
        && let PresenceSnapshot::RowMenu(uid, row, bounds, archived) = entry.snapshot
    {
        SurfaceMotion::new(&entry, (0.0, 0.0), 4.0, false, scene).paint(scene, |scene| {
            crate::rail::render_row_menu(scene, pal, uid, *row, *bounds, *archived, app.modality.coarse_pointer, plates);
        });
    }
    scene.set_layer(prev);
}

#[allow(clippy::too_many_arguments)]
fn render_toast(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn vf_gpui::text::TextMeasurer,
    text: &str,
    tone: crate::state::ToastTone,
    action: Option<&crate::state::ToastAction>,
    area: Rect,
    touch_action: bool,
    opaque: bool,
    depth: FloatDepth,
    plates: &mut crate::ui::surface::Plates,
) {
    let prev = scene.layer();
    scene.set_layer(vf_gpui::scene::LayerId::Overlay);
    let ui_tm = TypeRole::Ui.metrics();
    let close_w = crate::tokens::pointer_size(24.0, touch_action);
    let btn_w = action.map_or(0.0, |a| crate::ui::button_width(measurer, &a.label, ui_tm, 4.0).ceil());
    let action_w = action.map_or(0.0, |_| crate::tokens::pointer_size(btn_w, touch_action) + 8.0);
    let max_text_w = (area.w - 28.0 - close_w - action_w).clamp(1.0, 440.0);
    let lines = measurer.wrap_lines(text, max_text_w, ui_tm.size, false, FontWeight::Regular);
    let text_w = lines
        .iter()
        .map(|l| measurer.measure_width(l, ui_tm.size, false, FontWeight::Regular))
        .fold(0.0_f32, f32::max);
    let tw = text_w + 28.0 + action_w + close_w;
    let text_h = ui_tm.line_height * lines.len().max(1) as f32;
    let th = (16.0 + text_h).max(close_w);
    let r = Rect::new((area.right() - tw).max(area.x), (area.bottom() - th).max(area.y), tw, th);
    let is_danger = tone == crate::state::ToastTone::Danger;
    let text_col = if is_danger { pal.red } else { pal.fg1 };
    float(scene, pal, r, FloatKind::Toast { opaque }, depth, plates);
    crate::ui::block_hits(scene, r, "toast:bg");
    for (i, line) in lines.iter().enumerate() {
        scene.text(
            r.x + 14.0,
            r.y + (th - text_h) * 0.5 + ui_tm.line_height * i as f32,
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
        let target_w = action_w - 8.0;
        let target = Rect::new(r.right() - close_w - 10.0 - target_w, r.y + (th - close_w) * 0.5, target_w, close_w);
        let btn_r = Rect::new(target.x + (target.w - btn_w) * 0.5, r.y + (th - 24.0) * 0.5, btn_w, 24.0);
        crate::ui::button::button(scene, pal, btn_r, ButtonKind::Secondary.style().compact(), &act.label,
            ButtonHit { target: touch_action.then_some(target), ..ButtonHit::new(&act.action, act.payload.clone()) });
    }
    let close = Rect::new(r.right() - close_w - 6.0, r.y + (th - close_w) * 0.5, close_w, close_w);
    let face = if touch_action { close.inset(10.0, 10.0) } else { close };
    crate::ui::button::icon_button(scene, pal, face, ButtonKind::Ghost.style().compact(),
        vf_gpui::scene::IconId::X, ButtonHit { target: touch_action.then_some(close), ..ButtonHit::new("toast:dismiss", "") }, ("Dismiss notification", None));
    scene.set_layer(prev);
}

#[cfg(test)]
mod selection_tests {
    use vf_gpui::input::CursorKind;
    use vf_gpui::scene::DrawCommand;
    use vf_gpui::theme::ThemeMode;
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
        UiEvent::PointerDown { x, y, clicks: 1, shift: false, mod_primary: false, button: 0, touch: false }
    }

    #[test]
    fn toast_action_faces_fit_labels_and_keep_independent_touch_targets() {
        use vf_gpui::{scene::SceneBuilder, text::{CachedTextMeasurer, TextMeasurer}};
        let measurer = CachedTextMeasurer::new();
        let pal = Palette2026::light();
        for touch in [false, true] {
            for label in ["Undo", "Retry", "Open"] {
                let area = super::Rect::new(16.0, 56.0, 288.0, 500.0);
                let mut scene = SceneBuilder::new(320.0, 600.0, 2.0);
                let action = crate::state::ToastAction {
                    label: label.into(),
                    action: "toast:action".into(),
                    payload: String::new(),
                    expires_at_ms: 6000,
                };
                super::render_toast(&mut scene, &pal, &measurer, "Switched",
                    crate::state::ToastTone::Success, Some(&action), area, touch, false,
                    super::FloatDepth::Base, &mut Default::default());
                let frame = scene.finish();
                let face = frame.all_commands().find_map(|cmd| match cmd {
                    DrawCommand::Text { text, size, max_width: Some(width), weight, .. }
                        if text == label => Some((*size, *width, *weight)),
                    _ => None,
                }).unwrap();
                let medium = vf_gpui::scene::FontWeight::Medium;
                assert!(face.1 >= measurer.measure_width(label, face.0, false, medium) + 4.0);
                assert_eq!(face.2, vf_gpui::scene::FontWeight::Regular as u16);

                let hit = |action| frame.hit_regions.iter().find(|h| h.action == action).unwrap().rect;
                let target = hit("toast:action");
                let close = hit("toast:dismiss");
                assert!(target.right() < close.x);
                assert_eq!(hit("toast:bg").right(), area.right());
                if touch {
                    assert!(target.w >= 44.0);
                    assert_eq!((target.h, close.w, close.h), (44.0, 44.0, 44.0));
                }
            }
        }
    }

    #[test]
    fn toast_tracks_the_deck_beside_the_right_stage_without_moving_the_transcript() {
        use crate::inspector::RightStageMode;
        let reply = format!("{}\n\nLast visible line", "A measured line in the transcript.\n\n".repeat(58));
        let mut app = app(&reply, 800.0);
        app.set_reduced_motion(true);
        app.right_stage = RightStageMode::Details;
        app.transcript_scroll.follow_tail = true;
        app.render_frame(1024.0, 800.0, 2.0);
        app.render_frame(1024.0, 800.0, 2.0);
        let scroll = app.transcript_scroll.scroll_y;
        assert!(scroll > 0.0);

        app.state.toast = Some(crate::state::ToastMessage {
            text: "Switched".into(),
            tone: crate::state::ToastTone::Success,
        });
        app.state.toast_action = Some(crate::state::ToastAction {
            label: "Undo".into(),
            action: "nav:undo".into(),
            payload: String::new(),
            expires_at_ms: 6000,
        });
        let frame = app.render_frame(1024.0, 800.0, 2.0);
        let toast = frame.scene.hit_regions.iter().find(|h| h.action == "toast:bg").unwrap().rect;
        let deck = app.last_deck_rect.unwrap();
        let last_line = app.selection.spans().iter().find(|span| span.text == "Last visible line").unwrap();
        assert_eq!(toast.bottom(), deck.y - 8.0);
        assert_eq!(toast.right(), deck.right());
        assert!(last_line.rect.bottom() <= toast.y);
        assert_eq!(app.transcript_scroll.scroll_y, scroll);

        app.handle_hit_action("toast:dismiss", "", &mut Vec::new());
        let frame = app.render_frame(1024.0, 800.0, 2.0);
        assert!(!frame.scene.hit_regions.iter().any(|h| h.action.starts_with("toast:")));
        assert_eq!(app.transcript_scroll.scroll_y, scroll);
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
        let color = pal.selection_wash.to_css();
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

    #[test]
    fn panes_dock_by_remaining_width_across_viewport_table() {
        use super::{PanePlacement, RAIL_DOCK_MIN_W, RIGHT_DOCK_MIN_W, STAGE_MIN_W, resolve_panes};
        use crate::tokens::{INSPECTOR_DEFAULT_W, INSPECTOR_MIN_W, RAIL_WIDTH};

        let widths = [390.0, 480.0, 583.0, 584.0, 640.0, 711.0, 712.0, 800.0, 900.0, 960.0, 1004.0, 1440.0];
        for vw in widths {
            let can_rail = vw >= RAIL_DOCK_MIN_W;
            let can_right = vw >= RIGHT_DOCK_MIN_W;

            // Neither pane requested.
            let none = resolve_panes(vw, false, false, false, false, false, false, INSPECTOR_DEFAULT_W);
            assert_eq!(none.rail, PanePlacement::Closed, "none rail vw={vw}");
            assert_eq!(none.right, PanePlacement::Closed, "none right vw={vw}");
            assert_eq!(none.left_w, 0.0, "none left_w vw={vw}");
            assert_eq!(none.stage_w, vw, "none stage_w vw={vw}");
            assert!(!none.rail_auto_collapsed, "none auto vw={vw}");

            // Only left pane requested (docked when wide enough, overlay drawer otherwise).
            let left_only = resolve_panes(vw, true, !can_rail, false, false, false, false, INSPECTOR_DEFAULT_W);
            let exp_left = if can_rail { PanePlacement::Docked } else { PanePlacement::OverlayDrawer };
            assert_eq!(left_only.rail, exp_left, "left-only rail vw={vw}");
            assert_eq!(left_only.right, PanePlacement::Closed, "left-only right vw={vw}");
            assert!(!left_only.rail_auto_collapsed, "left-only auto vw={vw}");
            if can_rail {
                assert_eq!(left_only.left_w, RAIL_WIDTH, "left-only left_w vw={vw}");
                assert!(left_only.stage_w >= STAGE_MIN_W, "left-only stage_w vw={vw}");
            } else {
                assert_eq!(left_only.left_w, 0.0, "left-only overlay left_w vw={vw}");
            }

            // Only right pane requested.
            let right_only = resolve_panes(vw, false, false, true, false, false, false, INSPECTOR_DEFAULT_W);
            let exp_right = if can_right { PanePlacement::Docked } else { PanePlacement::OverlayDrawer };
            assert_eq!(right_only.rail, PanePlacement::Closed, "right-only rail vw={vw}");
            assert_eq!(right_only.right, exp_right, "right-only right vw={vw}");
            assert!(!right_only.rail_auto_collapsed, "right-only auto vw={vw}");
            if can_right {
                assert!(right_only.drawer_w >= INSPECTOR_MIN_W, "right-only drawer_w vw={vw}");
                assert!(right_only.stage_w >= STAGE_MIN_W, "right-only stage_w vw={vw}");
                assert_eq!(right_only.drawer_w + right_only.stage_w, vw, "right-only sum vw={vw}");
            }

            // Both panes wanted at default right width.
            let both = resolve_panes(vw, true, false, true, false, false, false, INSPECTOR_DEFAULT_W);
            assert_eq!(both.right, exp_right, "both right vw={vw}");
            let both_fit = can_right && (vw - RAIL_WIDTH - INSPECTOR_DEFAULT_W) >= STAGE_MIN_W;
            if both_fit {
                assert_eq!(both.rail, PanePlacement::Docked, "both rail vw={vw}");
                assert!(!both.rail_auto_collapsed, "both auto vw={vw}");
                assert!(both.stage_w >= STAGE_MIN_W, "both stage_w vw={vw}");
                assert_eq!(both.left_w + both.drawer_w + both.stage_w, vw, "both sum vw={vw}");
            } else if can_right {
                assert_eq!(both.rail, PanePlacement::Closed, "both collapsed rail vw={vw}");
                assert!(both.rail_auto_collapsed, "both auto vw={vw}");
                assert!(both.left_uses_overlay, "both left overlay fallback vw={vw}");
                assert!(both.stage_w >= STAGE_MIN_W, "both collapsed stage_w vw={vw}");
                let overlay = resolve_panes(vw, true, true, true, false, false, false, INSPECTOR_DEFAULT_W);
                assert_eq!(overlay.rail, PanePlacement::OverlayDrawer, "both overlay rail vw={vw}");
                assert_eq!(overlay.right, PanePlacement::Docked, "both overlay keeps right docked vw={vw}");
            } else if can_rail {
                assert_eq!(both.rail, PanePlacement::Docked, "rail docks under right overlay vw={vw}");
                assert!(both.stage_w >= STAGE_MIN_W, "rail+right-overlay stage_w vw={vw}");
            } else {
                assert_eq!(both.rail, PanePlacement::Closed, "narrow rail closed vw={vw}");
            }

            // Maximized right pane with rail wanted.
            let maxed = resolve_panes(vw, true, false, true, false, false, true, INSPECTOR_DEFAULT_W);
            assert_eq!(maxed.right, exp_right, "maxed right vw={vw}");
            if can_right {
                assert_eq!(maxed.stage_w, STAGE_MIN_W, "maxed stage_w vw={vw}");
                assert_eq!(maxed.rail_auto_collapsed, !both_fit, "maxed auto vw={vw}");
                assert_eq!(maxed.left_w + maxed.drawer_w + maxed.stage_w, vw, "maxed sum vw={vw}");
            }
        }
    }

    #[test]
    fn every_sidebar_control_opens_overlay_drawer_when_rail_blocked_or_flips_rail() {
        use crate::app::UiEvent;
        use crate::inspector::RightStageMode;
        let controls: [(&str, fn(&mut VfWebApp)); 3] = [
            ("topbar", |app| {
                app.handle_hit_action("topbar:sidebar", "", &mut Vec::new());
            }),
            ("shortcut", |app| {
                app.dispatch_ui_event(UiEvent::KeyDown {
                    mod_primary: true,
                    ctrl: false,
                    alt: false,
                    shift: false,
                    key: "b".to_owned(),
                    repeat: false,
                });
            }),
            ("host menu", |app| {
                app.handle_hit_action("ring0:toggle_sidebar", "", &mut Vec::new());
            }),
        ];
        let close_methods: [(&str, fn(&mut VfWebApp, fn(&mut VfWebApp))); 3] = [
            ("toggle", |app, toggle| toggle(app)),
            ("escape", |app, _| {
                app.dispatch_ui_event(UiEvent::KeyDown {
                    mod_primary: false,
                    ctrl: false,
                    alt: false,
                    shift: false,
                    key: "Escape".to_owned(),
                    repeat: false,
                });
            }),
            ("scrim", |app, _| {
                app.handle_hit_action("rail:scrim", "", &mut Vec::new());
            }),
        ];

        for (name, toggle) in controls {
            for vw in [800.0, 960.0] {
                for (close_name, close_fn) in close_methods {
                    let mut app = app(REPLY, 900.0);
                    app.set_reduced_motion(true);
                    app.rail_open_override = Some(true);
                    app.right_stage = RightStageMode::Changes;
                    app.inspector_maximized = true;
                    let frame = app.render_frame(vw, 900.0, 1.0);
                    assert!(
                        !frame.scene.hit_regions.iter().any(|h| h.id == "rail:new_session"),
                        "{name}/{close_name} at {vw}: rail starts auto-collapsed",
                    );

                    // Opening sidebar shows an overlay drawer without closing the right pane or
                    // changing `rail_open_override`.
                    toggle(&mut app);
                    assert_eq!(app.right_stage, RightStageMode::Changes, "{name}/{close_name} at {vw}");
                    assert!(app.inspector_maximized, "{name}/{close_name} at {vw}");
                    assert_eq!(app.rail_open_override, Some(true), "{name}/{close_name} at {vw}");
                    let open_frame = app.render_frame(vw, 900.0, 1.0);
                    assert!(
                        open_frame.scene.hit_regions.iter().any(|h| h.id == "rail:new_session"),
                        "{name}/{close_name} at {vw}: overlay rail visible",
                    );
                    assert!(
                        open_frame.scene.hit_regions.iter().any(|h| h.id == "rail:scrim"),
                        "{name}/{close_name} at {vw}: overlay rail has scrim",
                    );

                    // Closing via toggle / Escape / scrim closes only the left overlay drawer.
                    close_fn(&mut app, toggle);
                    assert_eq!(app.right_stage, RightStageMode::Changes, "{name}/{close_name} at {vw}");
                    assert!(app.inspector_maximized, "{name}/{close_name} at {vw}");
                    assert_eq!(app.rail_open_override, Some(true), "{name}/{close_name} at {vw}");
                    let closed_frame = app.render_frame(vw, 900.0, 1.0);
                    assert!(
                        !closed_frame.scene.hit_regions.iter().any(|h| h.id == "rail:scrim"),
                        "{name}/{close_name} at {vw}: scrim removed",
                    );
                    assert!(
                        !closed_frame.scene.hit_regions.iter().any(|h| h.id == "rail:new_session"),
                        "{name}/{close_name} at {vw}: rail stays auto-collapsed",
                    );
                }
            }

            // At 640px (between rail and right dock thresholds), the rail docks and the right pane
            // is an overlay drawer. Every sidebar control closes the right overlay and keeps the rail docked.
            let mut mid = app(REPLY, 900.0);
            mid.set_reduced_motion(true);
            mid.rail_open_override = Some(true);
            mid.right_stage = RightStageMode::Changes;
            let frame = mid.render_frame(640.0, 900.0, 1.0);
            assert!(frame.scene.hit_regions.iter().any(|h| h.id == "inspector:scrim"), "{name} at 640");
            toggle(&mut mid);
            assert_eq!(mid.right_stage, RightStageMode::Closed, "{name} at 640");
            assert_eq!(mid.rail_open_override, Some(true), "{name} at 640");
            let frame = mid.render_frame(640.0, 900.0, 1.0);
            assert!(!frame.scene.hit_regions.iter().any(|h| h.id == "inspector:scrim"), "{name} at 640");
            assert!(frame.scene.hit_regions.iter().any(|h| h.id == "rail:new_session"), "{name} at 640");

            // At 1440px both panes fit, so every control toggles the docked rail directly.
            let mut app = app(REPLY, 900.0);
            app.set_reduced_motion(true);
            app.rail_open_override = Some(true);
            app.right_stage = RightStageMode::Changes;
            app.inspector_maximized = true;
            let frame = app.render_frame(1440.0, 900.0, 1.0);
            assert!(frame.scene.hit_regions.iter().any(|h| h.id == "rail:new_session"), "{name} at 1440");
            toggle(&mut app);
            assert_eq!(app.right_stage, RightStageMode::Changes, "{name} at 1440");
            assert!(app.inspector_maximized, "{name} at 1440");
            assert_eq!(app.rail_open_override, Some(false), "{name} at 1440");
            let frame = app.render_frame(1440.0, 900.0, 1.0);
            assert!(!frame.scene.hit_regions.iter().any(|h| h.id == "rail:new_session"), "{name} at 1440");
        }
    }

    #[test]
    fn resize_from_a_maximized_pane_starts_at_the_drawn_width() {
        use crate::inspector::RightStageMode;
        let mut app = app(REPLY, 900.0);
        app.set_reduced_motion(true);
        app.rail_open_override = Some(true);
        app.right_stage = RightStageMode::Changes;
        app.inspector_w = 420.0;
        app.inspector_maximized = true;
        app.render_frame(1100.0, 900.0, 1.0);
        app.handle_hit_action("inspector:resize", "", &mut Vec::new());
        assert_eq!(app.inspector_drag.map(|(_, start_w)| start_w), Some(516.0));
    }

    #[test]
    fn mid_width_auto_collapses_rail_and_restores_on_close_or_widen() {
        use super::STAGE_AXIS_EDGE_PAD;
        use crate::inspector::RightStageMode;
        use crate::tokens::INSPECTOR_DEFAULT_W;
        let mut app = app(REPLY, 900.0);
        app.set_reduced_motion(true);
        app.rail_open_override = Some(true);
        app.right_stage = RightStageMode::Changes;

        for vw in [800.0, 960.0] {
            let frame = app.render_frame(vw, 900.0, 1.0);
            assert!(!frame.scene.hit_regions.iter().any(|h| h.id == "rail:new_session"), "vw={vw}");
            assert!(!frame.scene.hit_regions.iter().any(|h| h.id == "inspector:scrim"), "vw={vw}");
            assert_eq!(app.rail_open_override, Some(true), "vw={vw}");
            let deck = app.last_deck_rect.expect("deck rect");
            let right_margin = if vw < crate::tokens::NARROW_BREAKPOINT { 10.0 } else { STAGE_AXIS_EDGE_PAD };
            assert!(deck.right() <= vw - INSPECTOR_DEFAULT_W - right_margin, "vw={vw}");
        }

        // Closing the right pane restores the docked rail at 800px without changing the override.
        app.handle_hit_action("inspector:close", "", &mut Vec::new());
        assert_eq!(app.rail_open_override, Some(true));
        let frame = app.render_frame(800.0, 900.0, 1.0);
        assert!(frame.scene.hit_regions.iter().any(|h| h.id == "rail:new_session"));
        assert!(!frame.scene.hit_regions.iter().any(|h| h.id == "rail:scrim"));

        // Re-opening the right pane collapses the rail again, and widening to 1004 restores both.
        app.right_stage = RightStageMode::Changes;
        let frame = app.render_frame(800.0, 900.0, 1.0);
        assert!(!frame.scene.hit_regions.iter().any(|h| h.id == "rail:new_session"));
        let frame = app.render_frame(1004.0, 900.0, 1.0);
        assert!(frame.scene.hit_regions.iter().any(|h| h.id == "rail:new_session"));
        let deck = app.last_deck_rect.expect("deck rect at 1004");
        assert!(deck.right() <= 1004.0 - INSPECTOR_DEFAULT_W - STAGE_AXIS_EDGE_PAD);
    }

    fn two_session_app() -> VfWebApp {
        let mut app = app(REPLY, 900.0);
        app.set_reduced_motion(true);
        let page = serde_json::from_value(serde_json::json!({"sessions": [
            {"uid": "selection", "workspace": "/tmp/ws", "title": "One", "archived": false, "meta_rev": 1,
                "branch_count": 1, "preview": "", "updated_ms": 1, "status": "idle"},
            {"uid": "other", "workspace": "/tmp/ws", "title": "Two", "archived": false, "meta_rev": 1,
                "branch_count": 1, "preview": "", "updated_ms": 1, "status": "idle"}
        ]}))
        .unwrap();
        app.dispatch_ui_event(UiEvent::SessionsLoaded { page, now_ms: 10 });
        app.state.permissions = Some(serde_json::from_value(serde_json::json!(
            {"mode": "ask", "sandbox": "workspace-write", "allow_network": false}
        )).unwrap());
        app
    }

    fn rail_docked(frame: &crate::app::RenderedAppFrame) -> bool {
        frame.scene.hit_regions.iter().any(|h| h.id == "rail:new_session")
            && !frame.scene.hit_regions.iter().any(|h| h.id == "rail:scrim")
    }

    #[test]
    fn a_rail_the_user_opens_docks_from_the_rail_dock_minimum() {
        use super::RAIL_DOCK_MIN_W;
        let mut app = two_session_app();
        let frame = app.render_frame(RAIL_DOCK_MIN_W, 900.0, 1.0);
        assert!(!frame.scene.hit_regions.iter().any(|h| h.id == "rail:new_session"));
        app.rail_open_override = Some(true);
        let frame = app.render_frame(RAIL_DOCK_MIN_W, 900.0, 1.0);
        assert!(rail_docked(&frame));
        let frame = app.render_frame(RAIL_DOCK_MIN_W - 1.0, 900.0, 1.0);
        assert!(!rail_docked(&frame));
    }

    #[test]
    fn an_auto_docked_rail_keeps_the_deck_permission_label_for_every_mode_idle_or_running() {
        use crate::state::{ActiveRunState, PermissionMode, permission_label};
        use vf_harness_proto::events::RunPhase;
        let min_w = crate::rail::tests::auto_dock_min_w();
        let mut app = two_session_app();
        let modes = [PermissionMode::Ask, PermissionMode::SandboxAuto, PermissionMode::Plan, PermissionMode::FullAccess];
        for running in [false, true] {
            if running {
                app.state.active_runs.insert("main".to_owned(), ActiveRunState {
                    run_id: 4,
                    epoch: 1,
                    phase: RunPhase::Running,
                    turn_key: Some("t-run".to_owned()),
                    resume_turn_key: None,
                    started_ms: 0,
                    elapsed_s: 0,
                    streaming_text: String::new(),
                    streaming_reasoning: String::new(),
                    reasoning_collapsed: false,
                    active_tool_count: 0,
                    progress: None,
                });
            }
            for mode in modes {
                app.state.permissions.as_mut().expect("permissions").mode = mode;
                let label = permission_label(mode);
                let rail_min = super::RAIL_DOCK_MIN_W;
                for vw in [rail_min, 640.0, 720.0, min_w - 1.0, min_w, min_w + 1.0, 760.0, 800.0, 899.0, 900.0, 960.0, 1440.0] {
                    let frame = app.render_frame(vw, 900.0, 1.0);
                    let case = format!("{label} running={running} at {vw}");
                    assert_eq!(app.rail_open_override, None, "{case}");
                    assert_eq!(rail_docked(&frame), vw >= min_w, "{case}: rail docks by default from {min_w}");
                    let deck = app.last_deck_rect.expect("deck rect");
                    assert!(deck.w > crate::deck::COMPACT_DECK_W, "{case}: deck {}", deck.w);
                    let drawn = frame.scene.all_commands().any(|cmd| matches!(cmd,
                        DrawCommand::Text { text, x, y, .. }
                            if text == label && deck.contains(*x, *y)));
                    assert!(drawn, "{case}: deck draws the permission label");
                }
            }
        }
    }

    #[test]
    fn member_peek_follows_right_stage_docking_and_overlay_form() {
        use crate::inspector::RightStageMode;
        use crate::tokens::{INSPECTOR_DEFAULT_W, INSPECTOR_MIN_W};

        let mut app = app(REPLY, 900.0);
        app.set_reduced_motion(true);
        app.right_stage = RightStageMode::MemberPeek {
            session_uid: "member-1".to_owned(),
        };

        // At 800px, MemberPeek docks as the right stage with no scrim and keeps the composer active.
        let docked_800 = app.render_frame(800.0, 900.0, 1.0);
        assert!(!docked_800.scene.hit_regions.iter().any(|h| h.id == "inspector:scrim"));
        let bg_800 = docked_800
            .scene
            .hit_regions
            .iter()
            .find(|h| h.id == "inspector:bg")
            .expect("docked peek bg at 800");
        assert_eq!(bg_800.rect.w, INSPECTOR_DEFAULT_W);
        assert!(!docked_800.composer_disabled);

        // At 712px (exact right dock threshold), MemberPeek docks at INSPECTOR_MIN_W.
        let docked_712 = app.render_frame(712.0, 900.0, 1.0);
        assert!(!docked_712.scene.hit_regions.iter().any(|h| h.id == "inspector:scrim"));
        let bg_712 = docked_712
            .scene
            .hit_regions
            .iter()
            .find(|h| h.id == "inspector:bg")
            .expect("docked peek bg at 712");
        assert_eq!(bg_712.rect.w, INSPECTOR_MIN_W);

        // At 711px and 390px (below right dock threshold), MemberPeek opens as a full-width overlay.
        for (vw, vh) in [(711.0, 900.0), (390.0, 844.0)] {
            let overlay = app.render_frame(vw, vh, 1.0);
            assert!(overlay.scene.hit_regions.iter().any(|h| h.id == "inspector:scrim"), "vw={vw}");
            assert!(overlay.composer_disabled, "vw={vw}");
            let bg = overlay
                .scene
                .hit_regions
                .iter()
                .find(|h| h.id == "inspector:bg")
                .expect("overlay peek bg");
            assert_eq!(bg.rect.w, vw, "vw={vw}");
        }
    }

    #[test]
    fn overlay_rail_closes_on_session_open_and_new() {
        use crate::inspector::RightStageMode;

        for (action, payload) in [("sessions:open", "other-session"), ("sessions:new", "")] {
            let mut app = app(REPLY, 900.0);
            app.set_reduced_motion(true);
            app.rail_open_override = Some(true);
            app.right_stage = RightStageMode::Changes;
            app.render_frame(800.0, 900.0, 1.0);

            app.handle_hit_action("topbar:sidebar", "", &mut Vec::new());
            assert!(app.panels.drawer_left_open, "{action}");
            let open = app.render_frame(800.0, 900.0, 1.0);
            assert!(open.scene.hit_regions.iter().any(|h| h.id == "rail:scrim"), "{action}");

            app.handle_hit_action(action, payload, &mut Vec::new());
            assert!(!app.panels.drawer_left_open, "{action} closes overlay rail");
            assert_eq!(app.rail_open_override, Some(true), "{action} keeps rail_open_override");
            let closed = app.render_frame(800.0, 900.0, 1.0);
            assert!(!closed.scene.hit_regions.iter().any(|h| h.id == "rail:scrim"), "{action}");
        }
    }

    #[test]
    fn overlay_rail_blocks_drawer_keys_and_escape_layer_order_in_solo_and_team() {
        use crate::app::UiEvent;
        use crate::inspector::RightStageMode;

        let escape = || UiEvent::KeyDown {
            mod_primary: false,
            ctrl: false,
            alt: false,
            shift: false,
            key: "Escape".to_owned(),
            repeat: false,
        };

        // 1. Team mode at 800x900 (docked MemberPeek + overlay left drawer): Esc closes left drawer only.
        let mut team_app = app(REPLY, 900.0);
        team_app.set_reduced_motion(true);
        team_app.team = Some(crate::app::team::TeamState::new(
            serde_json::from_value(serde_json::json!({
                "team": 1,
                "lead": "lead",
                "members": [
                    {"session": "lead", "name": "lead", "lead": true, "status": "active"},
                    {"session": "worker", "name": "worker", "lead": false, "status": "active"}
                ]
            }))
            .expect("team snapshot"),
        ));
        team_app.rail_open_override = Some(true);
        team_app.right_stage = RightStageMode::MemberPeek {
            session_uid: "worker".to_owned(),
        };
        team_app.render_frame(800.0, 900.0, 1.0);
        team_app.handle_hit_action("topbar:sidebar", "", &mut Vec::new());
        assert!(team_app.panels.drawer_left_open);
        team_app.render_frame(800.0, 900.0, 1.0);
        team_app.dispatch_ui_event(escape());
        assert!(!team_app.panels.drawer_left_open, "Esc closes team overlay rail");
        assert!(matches!(team_app.right_stage, RightStageMode::MemberPeek { .. }));

        // Team mode at 640x900 (overlay MemberPeek): Esc closes overlay right drawer.
        team_app.render_frame(640.0, 900.0, 1.0);
        team_app.dispatch_ui_event(escape());
        assert_eq!(team_app.right_stage, RightStageMode::Closed, "Esc closes team overlay peek at 640");

        // 2. Solo mode at 800x900 (docked TurnDetail + overlay left drawer): Esc closes left drawer first.
        let mut solo = app(REPLY, 900.0);
        solo.set_reduced_motion(true);
        solo.rail_open_override = Some(true);
        solo.right_stage = RightStageMode::TurnDetail { turn: 1, member_session: None };
        solo.render_frame(800.0, 900.0, 1.0);
        solo.handle_hit_action("topbar:sidebar", "", &mut Vec::new());
        assert!(solo.panels.drawer_left_open);
        solo.render_frame(800.0, 900.0, 1.0);
        solo.dispatch_ui_event(escape());
        assert!(!solo.panels.drawer_left_open, "Esc closes overlay rail before TurnDetail");
        assert_eq!(solo.right_stage, RightStageMode::TurnDetail { turn: 1, member_session: None });

        // Solo mode at 800x900 (docked Changes + overlay left drawer): `r` does not trigger review.
        solo.right_stage = RightStageMode::Changes;
        solo.render_frame(800.0, 900.0, 1.0);
        solo.handle_hit_action("topbar:sidebar", "", &mut Vec::new());
        solo.render_frame(800.0, 900.0, 1.0);
        assert!(solo.has_drawer_blocking_overlay());
        let intents = solo.dispatch_ui_event(UiEvent::KeyDown {
            mod_primary: false,
            ctrl: false,
            alt: false,
            shift: false,
            key: "r".to_owned(),
            repeat: false,
        });
        assert!(
            !intents.iter().any(|i| matches!(i, crate::state::ClientIntent::StartReview { .. })),
            "overlay rail blocks Changes single-key review shortcut",
        );
    }

    #[test]
    fn clamped_right_stage_resize_starts_from_drawn_width_without_dead_zone() {
        use crate::app::UiEvent;
        use crate::inspector::RightStageMode;

        let mut app = app(REPLY, 900.0);
        app.set_reduced_motion(true);
        app.right_stage = RightStageMode::Changes;
        app.inspector_w = 560.0;
        // At 800px, max right width is 800 - STAGE_MIN_W (352) = 448.
        app.render_frame(800.0, 900.0, 1.0);
        app.handle_hit_action("inspector:resize", "", &mut Vec::new());
        let (start_x, start_w) = app.inspector_drag.expect("resize drag active");
        assert_eq!(start_w, 448.0);

        // Dragging further left stays clamped at 448 without accumulating dead zone.
        app.dispatch_ui_event(UiEvent::PointerMove { x: start_x - 40.0, y: 200.0 });
        assert_eq!(app.inspector_w, 448.0);

        // Dragging right immediately narrows below 448.
        app.dispatch_ui_event(UiEvent::PointerMove { x: start_x + 20.0, y: 200.0 });
        assert_eq!(app.inspector_w, 428.0);
    }
}
