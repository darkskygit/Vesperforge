use std::collections::{BTreeMap, BTreeSet};

use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, HitHoverStyle, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;

use crate::layout_row::CARD_GAP_Y;
use crate::syntax::{highlight_line, lang_from_path, syntax_color};
use crate::tokens::{
    HAIRLINE, INSPECTOR_MAX_W, Palette2026, R_CARD, RectExt, TOPBAR_H, TOUCH_TARGET, TypeRole, pointer_size, truncate_end,
};
use crate::ui::{ButtonHit, ButtonKind, ButtonLeading, ButtonSpec, ButtonTrailing, Keycaps, icon_button, block_hits, hit, hit_with_tooltip};

pub(crate) const HEADER_PAD_X: f32 = 8.0;
pub(crate) const CONTENT_PAD_X: f32 = 16.0;
/// Gap beside a ghost icon key, which carries its own padding.
pub(crate) const GHOST_KEY_GAP: f32 = 4.0;
/// Gap between two keys that both have a fill or an outline.
pub(crate) const SOLID_KEY_GAP: f32 = 8.0;
/// Room between the header tabs and the leftmost header key.
const TABS_END_GAP: f32 = 8.0;
/// Space between the drawer content and the nearest visible thing above it, and below the
/// last item when scrolled to the end.
const SCROLL_PAD_Y: f32 = 16.0;
/// MemberPeek content top. The 36 px segmented row above it keeps 4 px below its control,
/// which adds up to `SCROLL_PAD_Y`.
const PEEK_PAD_TOP: f32 = 12.0;

/// Scroll height of a card list whose first card starts `top_pad` under the viewport top,
/// so a full scroll leaves `SCROLL_PAD_Y` under `last_bottom`.
pub(crate) fn card_list_height(start_y: f32, last_bottom: f32, top_pad: f32) -> f32 {
    last_bottom - start_y + top_pad + SCROLL_PAD_Y
}

/// Content column inset from the right drawer's edges, with the 1px left divider inside it.
pub(crate) fn content_rect(body: Rect) -> Rect {
    Rect::new(
        body.x + CONTENT_PAD_X,
        body.y,
        (body.w - CONTENT_PAD_X * 2.0).max(0.0),
        body.h,
    )
}

/// On-demand Right Stage mode (`0px` closed by default; `420-560px` when open).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum RightStageMode {
    #[default]
    Closed,
    /// Session details: model, workspace, permissions, context, tools, files and branches.
    Details,
    TurnDetail {
        turn: i64,
        member_session: Option<String>,
    },
    Changes,
    /// Team members and their state.
    Team,
    MemberPeek {
        session_uid: String,
    },
    PluginPanel {
        plugin_id: String,
        view_id: String,
        param: Option<String>,
    },
}

impl RightStageMode {
    /// True for the modes the right drawer shows.
    pub fn is_drawer(&self) -> bool {
        !matches!(self, Self::Closed)
    }

    /// The drawer tab this mode belongs to.
    pub fn tab(&self) -> Option<&'static str> {
        match self {
            Self::Details | Self::TurnDetail { member_session: None, .. } => Some("details"),
            Self::Changes => Some("changes"),
            Self::Team | Self::MemberPeek { .. } | Self::TurnDetail { member_session: Some(_), .. } => Some("team"),
            _ => None,
        }
    }

    pub fn from_tab(tab: &str) -> Option<Self> {
        Some(match tab {
            "details" => Self::Details,
            "changes" => Self::Changes,
            "team" => Self::Team,
            _ => return None,
        })
    }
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
    pub running: bool,
    pub files: Vec<ChangedFileSummary>,
}

#[derive(Default)]
pub(crate) struct PeekActivity {
    pub(crate) changes: bool,
    pub(crate) fold: crate::stream::StreamFold,
    pub(crate) scroll: vf_gpui::virtual_list::VirtualListState,
}

impl PeekActivity {
    pub(crate) fn for_team_member() -> Self {
        let mut activity = Self::default();
        activity.fold.default_work_open = true;
        activity.fold.follow_last_step = true;
        activity.scroll.follow_tail = true;
        activity
    }
}

fn enlarge_drawer_tabs(scene: &mut SceneBuilder, first: usize) {
    let size = crate::tokens::TOUCH_TARGET;
    scene.retain_hits_from(first, |hit| {
        hit.rect.y -= (size - hit.rect.h) * 0.5;
        hit.rect.h = size;
        if hit.action == "view:overflow" {
            hit.rect.w = size;
        }
        true
    });
}

/// Shared diff-drawer and Member Peek interaction state passed into `render_right_stage`.
#[derive(Clone, Default)]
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
    pub(crate) plugin_app: Option<&'a crate::app::VfWebApp>,
    pub(crate) turn_app: Option<&'a crate::app::VfWebApp>,
    pub(crate) team_state: Option<&'a crate::app::team::TeamState>,
    pub(crate) team_selected_member: Option<&'a str>,
    pub(crate) team_context_member: Option<&'a str>,
    pub(crate) team_roster_scroll_y: f32,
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
    pub historical: bool,
    pub mention_read_only: bool,
    pub expanded: bool,
    pub full_expanded: bool,
    pub narrow: bool,
    pub coarse_pointer: bool,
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
    pub(crate) team_roster_rect: Rect,
    pub(crate) team_roster_max_scroll_y: f32,
    pub(crate) team_context_anchor: Option<Rect>,
    pub(crate) turn_draw: Option<crate::turn_detail::DrawMetrics>,
}

/// Renders the Right Stage (`Changes` / `Map` / `MemberPeek`) matching `2026-team-light.png`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_right_stage(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    mode: &RightStageMode,
    rect: Rect,
    changes: &[ChangedFileSummary],
    peek: Option<(&MemberPeekData, &[crate::stream::StreamTurn], &mut PeekActivity)>,
    team: &[crate::bridge::team::BentoAgentCard],
    details: &[DetailSection],
    now_ms: u64,
    maximized: bool,
    diff_state: &InspectorDiffViewState<'_>,
    plates: &mut crate::ui::surface::Plates,
    page_frame: &mut crate::view_renderer::PageFrame,
) -> RightStageMetrics {
    if matches!(mode, RightStageMode::Closed) || rect.w <= 0.0 || rect.h <= 0.0 {
        return RightStageMetrics::default();
    }

    scene.fill_rect(rect, pal.bg1, 0.0);
    scene.line(rect.x + 0.5, rect.y, rect.x + 0.5, rect.bottom(), pal.line, HAIRLINE);
    block_hits(scene, rect, "inspector:bg");

    // Draggable left edge handle (desktop docked mode only)
    if !diff_state.narrow && !(maximized && matches!(mode, RightStageMode::PluginPanel { .. })) {
        let edge_rect = Rect::new(rect.x - 3.0, rect.y, 6.0, rect.h);
        scene.push_hit(HitRegion {
            id: "inspector:divider".to_owned(),
            rect: edge_rect,
            cursor: CursorKind::ColResize,
            action: "inspector:resize".to_owned(),
            payload: String::new(),
        });
    }

    // Unified Right Stage Header (`40px` desktop, `44px` narrow, `48px` coarse pointer)
    let touch_drawer = diff_state.plugin_app.is_some_and(|app| app.modality.coarse_pointer);
    let head_h = if touch_drawer {
        crate::tokens::TOUCH_TARGET + 4.0
    } else if diff_state.narrow {
        crate::tokens::TOPBAR_H_NARROW
    } else {
        TOPBAR_H
    };
    let head = Rect::new(rect.x, rect.y, rect.w, head_h);
    scene.line(head.x, head.bottom() - 0.5, head.right(), head.bottom() - 0.5, pal.line, HAIRLINE);

    let ui_tm = TypeRole::Ui.metrics();
    let cy = head.y + head.h * 0.5 - 0.5;
    let lx = head.x + CONTENT_PAD_X;
    let mut rx = head.right() - HEADER_PAD_X;
    let changes_tab = matches!(mode, RightStageMode::Changes);
    let review_key = diff_state
        .review_key
        .filter(|k| changes_tab && *k != crate::review_card::ReviewKey::Hidden);
    // Keep the worktree actions below the tabs when the header is narrow.
    let changes_subbar = changes_tab && diff_state.worktree_active && (diff_state.narrow || rect.w < 480.0);
    let draw_key = |scene: &mut SceneBuilder, right: f32, cy: f32, key: crate::review_card::ReviewKey| {
        let size = pointer_size(28.0, touch_drawer);
        let target = Rect::new(right - size, cy - size * 0.5, size, size);
        let inset = (size - 28.0) * 0.5;
        let face = target.inset(inset, inset);
        crate::review_card::draw_review_key(
            scene,
            pal,
            measurer,
            face,
            touch_drawer.then_some(target),
            key,
            diff_state.review_can_cancel,
            diff_state.hovered_hit_id,
            now_ms,
            diff_state.reduced_motion,
        );
        target.x
    };

    // Close button `[×]` (`44×44` hit target on narrow, `28×28` on desktop)
    if diff_state.narrow {
        let close_hit = Rect::new(head.right() - 44.0, head.y, 44.0, 44.0);
        let close_vis = Rect::new(close_hit.x + 8.0, close_hit.y + 8.0, 28.0, 28.0);
        if scene.viewport_width() >= crate::tokens::PHONE_BREAKPOINT
            || !diff_state.plugin_app.is_some_and(|app| app.has_blocking_dialog()) {
            icon_button(scene, pal, close_vis, ButtonKind::Ghost.style(), IconId::X,
                ButtonHit { target: Some(close_hit), ..ButtonHit::new("inspector:close", "") },
                ("Close inspector", None));
        }
        rx = close_hit.x - 4.0;
        if let Some(key) = review_key.filter(|_| !changes_subbar) {
            rx = draw_key(scene, rx, cy, key) - 4.0;
        }
    } else if touch_drawer {
        let close_hit = Rect::new(head.right() - 44.0, head.y + (head.h - 44.0) * 0.5, 44.0, 44.0);
        let close_vis = Rect::new(close_hit.x + 8.0, close_hit.y + 8.0, 28.0, 28.0);
        icon_button(scene, pal, close_vis, ButtonKind::Ghost.style(), IconId::X,
            ButtonHit { target: Some(close_hit), ..ButtonHit::new("inspector:close", "") }, ("Close inspector", None));
        let max_hit = Rect::new(close_hit.x - 44.0, close_hit.y, 44.0, 44.0);
        let max_vis = Rect::new(max_hit.x + 8.0, max_hit.y + 8.0, 28.0, 28.0);
        let (icon, tip) = if maximized { (IconId::ChevRight, "Restore inspector") } else { (IconId::Maximize, "Maximize inspector") };
        icon_button(scene, pal, max_vis, ButtonKind::Ghost.style(), icon,
            ButtonHit { target: Some(max_hit), ..ButtonHit::new("inspector:maximize", "") }, (tip, None));
        rx = max_hit.x - 4.0;

        if let Some(key) = review_key {
            rx = draw_key(scene, rx, cy, key) - 8.0;
        }

        if changes_tab && diff_state.worktree_active && !changes_subbar {
            rx = draw_apply_header_actions(scene, pal, measurer, rx, cy, WORKTREE_PATCH, touch_drawer) - TABS_END_GAP;
        }
    } else {
        let close_rect = Rect::new(rx - 28.0, cy - 14.0, 28.0, 28.0);
        icon_button(scene, pal, close_rect, ButtonKind::Ghost.style(), IconId::X,
            ButtonHit::new("inspector:close", ""), ("Close inspector", None));
        // Maximize button (desktop only)
        let max_rect = Rect::new(close_rect.x - GHOST_KEY_GAP - 28.0, cy - 14.0, 28.0, 28.0);
        let (icon, tip) = if maximized { (IconId::ChevRight, "Restore inspector") } else { (IconId::Maximize, "Maximize inspector") };
        icon_button(scene, pal, max_rect, ButtonKind::Ghost.style(), icon,
            ButtonHit::new("inspector:maximize", ""), (tip, None));
        let mut left = max_rect.x;
        if let Some(key) = review_key {
            left = draw_key(scene, left - GHOST_KEY_GAP, cy, key);
        }

        // Worktree header actions: Copy patch icon and compact Apply (a drawer under 480 px puts
        // them in the 40px sub-bar)
        if changes_tab && diff_state.worktree_active && !changes_subbar {
            left = draw_apply_header_actions(scene, pal, measurer, left - GHOST_KEY_GAP, cy, WORKTREE_PATCH, touch_drawer);
        }
        rx = left - TABS_END_GAP;
    }

    use crate::ui::tabs::{self, PageTab};
    let mut pages = Vec::new();
    let mut active = None;
    if let Some(app) = diff_state.plugin_app {
        let root = app.plugin_views.parents.first().unwrap_or(mode);
        for (plugin, view) in app.state.plugin_pages().filter(|(_, view)| view.param.is_none()) {
            if matches!(root, RightStageMode::PluginPanel { plugin_id, view_id, .. }
                if plugin_id == &plugin.plugin_id && view_id == &view.id)
            {
                active = Some(pages.len());
            }
            pages.push(PageTab { plugin: &plugin.plugin_id, plugin_title: plugin.title(), view: &view.id, title: &view.title });
        }
    }
    let builtins = if diff_state.has_team || !team.is_empty() {
        [("changes", "Changes", changes.len()), ("team", "Team", team.len())]
    } else {
        [("details", "Details", 0), ("changes", "Changes", changes.len())]
    };
    let first_tab = scene.hit_count();
    let remaining = tabs::builtins(scene, pal, measurer, head, lx - HEADER_PAD_X,
        rx - if pages.is_empty() { 0.0 } else { 30.0 }, &builtins, mode.tab());
    if touch_drawer {
        enlarge_drawer_tabs(scene, first_tab);
    }
    let mut body = Rect::new(rect.x, head.bottom(), rect.w, (rect.bottom() - head.bottom()).max(0.0));
    if let Some(app) = diff_state.plugin_app {
        let draw_tabs = |scene: &mut SceneBuilder| {
            let first = scene.hit_count();
            let right = rx - if touch_drawer { crate::tokens::TOUCH_TARGET - 28.0 } else { 0.0 };
            let overflow = tabs::pages(scene, pal, measurer, head, remaining + 4.0, right, &pages, active,
                app.plugin_views.overflow);
            if touch_drawer {
                enlarge_drawer_tabs(scene, first);
            }
            overflow
        };
        if let RightStageMode::PluginPanel { plugin_id, view_id, param } = mode
            && let Some((plugin, view)) = app.state.plugin_pages().find(|(plugin, view)| &plugin.plugin_id == plugin_id && &view.id == view_id)
        {
            let param = param.as_deref();
            if param.is_some() {
                let doc = crate::view_renderer::document(&app.state, plugin_id, view, param);
                let title = view.resolved_title(&vf_harness_proto::expr::EvalContext {
                    doc: &doc, local: app.state.local_states.get(&crate::view_renderer::instance(plugin_id, view_id, param))
                        .unwrap_or(&serde_json::Value::Null), item: None,
                });
                let (x, w) = if maximized && !diff_state.narrow && !crate::view_renderer::has_tiles(view) {
                    let full = (body.w - 32.0).max(1.0);
                    let w = full.min(crate::tokens::PROSE_MAX_W);
                    (body.x + 16.0 + (full - w) * 0.5 - 4.0, w + 4.0)
                } else {
                    (body.x + 12.0, body.w - 24.0)
                };
                let back_w = crate::tokens::pointer_size(28.0, touch_drawer);
                let heading = Rect::new(x, body.y, w, crate::tokens::pointer_size(32.0, touch_drawer));
                let parent = app.plugin_views.parents.last();
                if parent.is_some() {
                    let back = Rect { w: back_w, ..heading };
                    icon_button(scene, pal, back, ButtonKind::Ghost.style(), IconId::ChevLeft,
                        ButtonHit { target: touch_drawer.then_some(back), ..ButtonHit::new("view:back", "") }, ("Back to plugin page", None));
                }
                let parent_title = parent.and_then(|parent| {
                    let RightStageMode::PluginPanel { plugin_id, view_id, param } = parent else { return None };
                    let (_, view) = app.state.plugin_pages().find(|(plugin, view)|
                        &plugin.plugin_id == plugin_id && &view.id == view_id)?;
                    let param = param.as_deref();
                    let doc = crate::view_renderer::document(&app.state, plugin_id, view, param);
                    let local = app.state.local_states.get(&crate::view_renderer::instance(plugin_id, view_id, param))
                        .unwrap_or(&serde_json::Value::Null);
                    Some(view.resolved_title(&vf_harness_proto::expr::EvalContext { doc: &doc, local, item: None }).into_owned())
                });
                crate::ui::row::breadcrumb(scene, pal, measurer, Rect {
                    x: heading.x + back_w + 8.0, w: (heading.w - back_w - 8.0).max(0.0), ..heading
                }, parent_title.as_deref(), &title);
                body.y += heading.h;
                body.h = (body.h - heading.h).max(0.0);
            }
            let offline = !matches!(app.state.connection, crate::state::ConnectionStatus::Connected);
            let mut service = app.state.boundary.record(plugin_id, &plugin.content_hash).and_then(|record| record.service_health.clone());
            if app.plugin_views.loading(plugin_id) && service == Some(vf_harness_proto::events::ServiceHealthView::Stopped) {
                service = Some(vf_harness_proto::events::ServiceHealthView::Starting);
            }
            let page = crate::view_renderer::Page {
                global: false, invokes_available: true, compose_new_session: false,
                state: &app.state, interaction: &app.page_interaction, plugin: plugin_id, view, param, offline,
                offline_since_ms: app.plugin_views.last_update(plugin_id).or(app.plugin_offline_since_ms),
                local_ms: app.local_clock_ms, service, stage: maximized, obscured: app.has_modal_overlay(),
                coarse: app.modality.coarse_pointer,
                now_ms: if diff_state.reduced_motion { 0 } else { now_ms },
                anchor: app.plugin_views.anchor.as_ref().map(|(key, _)| key.as_str()),
                run_action: app.page_run_action(&crate::view_renderer::instance(plugin_id, &view.id, param.as_deref())),
                stop_target: None,
                busy_action: app.plugin_views.pending.as_ref()
                    .map(|(call, _)| (call.instance.as_str(), call.action.as_str())),
            };
            let checkpoint = scene.checkpoint();
            let old_plates = plates.clone();
            let old_scroll = diff_state.scroll_y;
            let mut max_scroll_y = page.render_cached(scene, pal, measurer, body, old_scroll, plates, page_frame, app);
            let correction = app.plugin_views.anchor.as_ref().zip(page_frame.anchor_position)
                .map_or(0.0, |((_, old), new)| new - old);
            let scroll = (old_scroll + correction).clamp(0.0, max_scroll_y);
            if (scroll - old_scroll).abs() > 0.001 {
                scene.rollback(checkpoint);
                *plates = old_plates;
                *page_frame = Default::default();
                max_scroll_y = page.render_cached(scene, pal, measurer, body, scroll, plates, page_frame, app);
                if scroll != old_scroll + correction {
                    page_frame.pre_clamp_scroll_y = Some(old_scroll);
                }
            }
            page_frame.scroll_y = Some(scroll);
            page_frame.overflow = draw_tabs(scene);
            return RightStageMetrics { max_scroll_y, viewport_h: body.h, ..RightStageMetrics::default() };
        }
        page_frame.overflow = draw_tabs(scene);
    }
    scene.push_clip(body);
    match mode {
        RightStageMode::Closed => {}
        RightStageMode::TurnDetail { turn, member_session } => {
            let metrics = diff_state.turn_app.map_or_else(RightStageMetrics::default, |app| {
                let (mut metrics, draw) = crate::turn_detail::render(
                    scene,
                    pal,
                    measurer,
                    body,
                    app,
                    *turn,
                    member_session.as_deref(),
                    changes,
                    diff_state.narrow,
                );
                metrics.turn_draw = Some(draw);
                metrics
            });
            scene.pop_clip();
            return metrics;
        }
        RightStageMode::Details => {
            let metrics = render_details_body(scene, pal, measurer, details, body, diff_state.scroll_y);
            scene.pop_clip();
            return metrics;
        }
        RightStageMode::Team => {
            let can_hover = diff_state.plugin_app.is_none_or(|app| app.modality.can_hover);
            let now = if diff_state.reduced_motion { 0 } else { now_ms };
            let metrics = diff_state.team_state.map_or_else(RightStageMetrics::default, |state| {
                let selected_uid = diff_state
                    .team_selected_member
                    .unwrap_or(state.snapshot.lead.as_str());
                let max_roster_h = (body.h * 0.40).floor();
                let roster_h = crate::team_tab::roster_content_height(state, team, touch_drawer)
                    .min(max_roster_h)
                    .max(0.0);
                let roster_rect = Rect::new(body.x, body.y, body.w, roster_h);
                scene.push_clip(roster_rect);
                let roster_metrics = crate::team_tab::render(
                    scene,
                    pal,
                    measurer,
                    state,
                    team,
                    Some(selected_uid),
                    diff_state.team_context_member,
                    roster_rect,
                    diff_state.team_roster_scroll_y,
                    touch_drawer,
                    can_hover,
                    now,
                );
                scene.pop_clip();
                let div_y = roster_rect.bottom() - HAIRLINE;
                scene.line(body.x, div_y, body.right(), div_y, pal.line, HAIRLINE);

                let detail_rect = Rect::new(
                    body.x,
                    roster_rect.bottom(),
                    body.w,
                    (body.bottom() - roster_rect.bottom()).max(0.0),
                );
                let top = crate::team_tab::preview_header_in_split(
                    scene,
                    pal,
                    measurer,
                    state,
                    selected_uid,
                    detail_rect,
                    touch_drawer,
                    now,
                );
                let mut detail_metrics = peek.map_or_else(RightStageMetrics::default, |(data, turns, ui)| {
                    let row_h = if touch_drawer { 48.0 } else { 36.0 };
                    let changes_label = if data.files.is_empty() {
                        "Changes".to_owned()
                    } else {
                        format!("Changes {}", data.files.len())
                    };
                    let labels = ["Activity", changes_label.as_str()];
                    let seg_w = crate::ui::segmented_width_for_pointer(measurer, &labels, touch_drawer);
                    let selected = usize::from(ui.changes);
                    crate::ui::segmented_for_pointer(
                        scene,
                        pal,
                        crate::ui::ControlSurface::Paper,
                        measurer,
                        content_rect(detail_rect).x + seg_w,
                        top + row_h * 0.5,
                        &[("Activity", "activity"), (&changes_label, "changes")],
                        selected,
                        selected as f32,
                        "team:peek_tab",
                        touch_drawer,
                    );
                    let rest = Rect::new(
                        detail_rect.x,
                        top + row_h,
                        detail_rect.w,
                        (detail_rect.bottom() - top - row_h).max(0.0),
                    );
                    scene.push_clip(rest);
                    let metrics = if ui.changes {
                        render_member_peek_body(scene, pal, measurer, data, rest, now_ms, diff_state)
                    } else {
                        render_member_activity(
                            scene,
                            pal,
                            measurer,
                            data.running,
                            turns,
                            rest,
                            now_ms,
                            touch_drawer,
                            diff_state.reduced_motion,
                            ui,
                        )
                    };
                    scene.pop_clip();
                    metrics
                });
                detail_metrics.team_roster_rect = roster_rect;
                detail_metrics.team_roster_max_scroll_y = roster_metrics.max_scroll_y;
                detail_metrics.team_context_anchor = roster_metrics.team_context_anchor;
                detail_metrics
            });
            scene.pop_clip();
            return metrics;
        }
        RightStageMode::MemberPeek { session_uid } => {
            let touch = touch_drawer;
            let top = diff_state.team_state.map_or(body.y, |state| {
                crate::team_tab::preview_header(scene, pal, measurer, state, session_uid, body, touch,
                    if diff_state.reduced_motion { 0 } else { now_ms })
            });
            let metrics = peek.map_or_else(RightStageMetrics::default, |(data, turns, ui)| {
                let row_h = if touch { 48.0 } else { 36.0 };
                let changes = if data.files.is_empty() { "Changes".to_owned() } else { format!("Changes {}", data.files.len()) };
                let labels = ["Activity", changes.as_str()];
                let seg_w = crate::ui::segmented_width_for_pointer(measurer, &labels, touch);
                let selected = usize::from(ui.changes);
                crate::ui::segmented_for_pointer(scene, pal, crate::ui::ControlSurface::Paper, measurer,
                    content_rect(body).x + seg_w, top + row_h * 0.5, &[("Activity", "activity"), (&changes, "changes")],
                    selected, selected as f32, "team:peek_tab", touch);
                let rest = Rect::new(body.x, top + row_h, body.w, (body.bottom() - top - row_h).max(0.0));
                scene.push_clip(rest);
                let metrics = if ui.changes {
                    render_member_peek_body(scene, pal, measurer, data, rest, now_ms, diff_state)
                } else {
                    render_member_activity(scene, pal, measurer, data.running, turns, rest, now_ms, touch, diff_state.reduced_motion, ui)
                };
                scene.pop_clip();
                metrics
            });
            scene.pop_clip();
            return metrics;
        }
        RightStageMode::Changes => {
            if let Some(state) = diff_state.team_state {
                let metrics = crate::team_tab::changes(scene, pal, measurer, state, body, diff_state.scroll_y);
                scene.pop_clip();
                return metrics;
            }
            let changes_body = if changes_subbar {
                let sub = Rect::new(body.x, body.y, body.w, pointer_size(40.0, touch_drawer));
                let sy = sub.y + sub.h * 0.5;
                let total_add: usize = changes.iter().map(|f| f.added).sum();
                let total_del: usize = changes.iter().map(|f| f.removed).sum();
                let mono_tm = TypeRole::Mono.metrics();
                let mut sx = sub.x + CONTENT_PAD_X;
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
                sx += measurer.measure_width(&add_s, mono_tm.size, true, FontWeight::Regular) + 6.0;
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
                    scene, pal, measurer, sub.right() - HEADER_PAD_X, sy, WORKTREE_PATCH, touch_drawer,
                );
                if let Some(key) = review_key.filter(|_| diff_state.narrow) {
                    draw_key(scene, actions_x - GHOST_KEY_GAP, sy, key);
                }
                scene.line(sub.x, sub.bottom() - 0.5, sub.right(), sub.bottom() - 0.5, pal.line, HAIRLINE);
                Rect::new(body.x, sub.bottom(), body.w, (body.h - sub.h).max(0.0))
            } else {
                body
            };
            let start_y = changes_body.y + SCROLL_PAD_Y - diff_state.scroll_y;
            let mut y = start_y;
            let content = content_rect(changes_body);
            let card_w = content.w.max(160.0);
            let default_open = changes.len() <= 3;
            let mut diff_max_scroll_x = BTreeMap::new();
            let mut review_tops = Vec::new();
            if let Some(overlay) = diff_state.review.filter(|_| !changes.is_empty()) {
                y = render_general_findings(scene, pal, measurer, overlay, content.x, y, card_w, start_y, diff_state, &mut review_tops);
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
                    historical: false,
                    mention_read_only: false,
                    expanded,
                    full_expanded,
                    narrow: diff_state.narrow,
                    coarse_pointer: touch_drawer,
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
                let (next_y, max_x) = render_diff_file_card_measured(scene, pal, measurer, file, content.x, y, card_w, &opts, &mut review_tops);
                diff_max_scroll_x.insert(file.path.clone(), max_x);
                y = next_y + CARD_GAP_Y;
            }
            if changes.is_empty() {
                scene.text(content.x, changes_body.y + SCROLL_PAD_Y, "No modified files", pal.fg3, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, None);
            }
            let max_scroll_y = if changes.is_empty() {
                0.0
            } else {
                let content_h = card_list_height(start_y, y - CARD_GAP_Y, SCROLL_PAD_Y);
                (content_h - changes_body.h).max(0.0)
            };
            scene.pop_clip();
            let _ = INSPECTOR_MAX_W;
            return RightStageMetrics {
                max_scroll_y,
                diff_max_scroll_x,
                review_tops,
                viewport_h: changes_body.h,
                ..Default::default()
            };
        }
        RightStageMode::PluginPanel { .. } => {}
    }
    scene.pop_clip();
    let _ = INSPECTOR_MAX_W;
    RightStageMetrics::default()
}

/// The key right of `Copy patch`: `Apply`, or a warning key while the patch overlaps another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ApplyKey {
    Apply,
    Conflict,
}

/// The keys of a patch header and the hits they send.
#[derive(Clone, Copy)]
pub(crate) struct PatchActions<'a> {
    pub apply: Option<ApplyKey>,
    pub copy: bool,
    pub apply_action: &'a str,
    pub copy_action: &'a str,
    pub payload: &'a str,
}

const WORKTREE_PATCH: PatchActions<'static> = PatchActions {
    apply: Some(ApplyKey::Apply),
    copy: true,
    apply_action: "worktree:apply",
    copy_action: "worktree:copy_patch",
    payload: "",
};

/// Draws `Copy patch` and the apply key right-aligned to `rx` and returns the left edge of the
/// leftmost target, or `rx` when neither key shows.
pub(crate) fn draw_apply_header_actions(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    rx: f32,
    cy: f32,
    keys: PatchActions<'_>,
    touch: bool,
) -> f32 {
    let icon_size = pointer_size(28.0, touch);
    let icon_target = |right: f32| Rect::new(right - icon_size, cy - icon_size * 0.5, icon_size, icon_size);
    let icon_face = |target: Rect| target.inset((icon_size - 28.0) * 0.5, (icon_size - 28.0) * 0.5);
    let mut left = rx;
    match keys.apply {
        Some(ApplyKey::Apply) => {
            let apply = ButtonSpec::new(ButtonKind::Primary.style().compact(), "Apply");
            let apply_w = apply.width(measurer);
            let apply_target_w = pointer_size(apply_w, touch);
            let apply_r = Rect::new(rx - (apply_target_w + apply_w) * 0.5, cy - 11.0, apply_w, 22.0);
            let apply_target = touch.then(|| Rect::new(rx - apply_target_w, cy - TOUCH_TARGET * 0.5, apply_target_w, TOUCH_TARGET));
            apply.render(scene, pal, measurer, apply_r,
                Some(ButtonHit { target: apply_target, ..ButtonHit::new(keys.apply_action, keys.payload) }));
            left = rx - apply_target_w;
        }
        Some(ApplyKey::Conflict) => {
            let target = icon_target(rx);
            icon_button(scene, pal, icon_face(target), ButtonKind::Ghost.style(), crate::ui::ButtonIcon::Warning(IconId::Warning),
                ButtonHit { target: touch.then_some(target), ..ButtonHit::new(keys.apply_action, keys.payload) },
                (crate::team_strip::CONFLICT, None));
            left = target.x;
        }
        None => {}
    }
    if keys.copy {
        let right = if keys.apply.is_some() { left - GHOST_KEY_GAP } else { rx };
        let copy = icon_target(right);
        icon_button(scene, pal, icon_face(copy), ButtonKind::Ghost.style(), IconId::Copy,
            ButtonHit { target: touch.then_some(copy), ..ButtonHit::new(keys.copy_action, keys.payload) }, ("Copy patch", None));
        left = copy.x;
    }
    left
}

#[allow(clippy::too_many_arguments)]
fn render_member_activity(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    running: bool,
    turns: &[crate::stream::StreamTurn],
    body: Rect,
    now_ms: u64,
    touch: bool,
    reduced_motion: bool,
    ui: &mut PeekActivity,
) -> RightStageMetrics {
    if turns.is_empty() {
        let content = content_rect(body);
        let text = if running { "Starting" } else { "No activity yet" };
        crate::team_feed::label(scene, Rect::new(content.x, body.y + PEEK_PAD_TOP, content.w, 20.0),
            text, pal.fg3, TypeRole::Ui.metrics().size, false, false);
        return RightStageMetrics::default();
    }
    ui.fold.reduced_motion = reduced_motion;
    ui.fold.coarse_pointer = touch;
    let first_hit = scene.hit_count();
    let checkpoint = scene.checkpoint();
    let mut draw = |scene: &mut SceneBuilder, offset| crate::stream::render_work_stream(
        scene, pal, measure, body, offset, turns, None, None, &mut ui.fold, &mut Vec::new(),
        now_ms, true, 28.0, false, true, crate::ui::Keycaps::new(false), false, None,
    );
    let layout = draw(scene, ui.scroll.scroll_y);
    let max = (layout.total_h - body.h).max(0.0);
    let offset = if ui.scroll.follow_tail { max } else { ui.scroll.scroll_y.min(max) };
    if (offset - ui.scroll.scroll_y).abs() > 0.5 {
        scene.rollback(checkpoint);
        draw(scene, offset);
    }
    ui.scroll.scroll_y = offset;
    scene.retain_hits_from(first_hit, |hit| {
        hit.action = match hit.action.as_str() {
            "turn:toggle_step" => "team:peek_step",
            "turn:toggle_work" => "team:peek_work",
            "thought:scroll" => "team:peek_thought_scroll",
            "stream:expand_preview" | "approval:expand_preview" => "team:peek_expand_preview",
            "turn:details" => "team:peek_turn_details",
            "team:peek" | "prose:link" | "prose:copy_code" | "viewer:open" => return true,
            _ => return false,
        }.to_owned();
        hit.id = format!("{}:{}", hit.action, hit.payload);
        true
    });
    RightStageMetrics { max_scroll_y: max, viewport_h: body.h, ..Default::default() }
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
    let content = content_rect(body);
    let px = content.x;
    let pw = content.w.max(180.0);
    let start_y = body.y + PEEK_PAD_TOP - diff_state.scroll_y;
    let mut y = start_y;
    if data.files.is_empty() {
        crate::team_feed::label(scene, Rect::new(px, y, pw, 20.0), "No changes yet", pal.fg3, TypeRole::Ui.metrics().size, false, false);
        y += 24.0;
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
            historical: false,
            mention_read_only: false,
            expanded,
            full_expanded,
            narrow: diff_state.narrow,
            coarse_pointer: false,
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
        y = next_y + CARD_GAP_Y;
    }
    let last_bottom = if data.files.is_empty() { y } else { y - CARD_GAP_Y };
    let content_h = if y > start_y { card_list_height(start_y, last_bottom, PEEK_PAD_TOP) } else { 0.0 };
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
    tm: vf_gpui::text::TypeMetrics,
    weight: FontWeight,
    max_w: f32,
) -> (String, String) {
    let Some(slash) = path.rfind('/') else {
        return (
            String::new(),
            truncate_end(measurer, path, tm.size, tm.mono, weight, max_w),
        );
    };
    let dir = &path[..=slash];
    let name = &path[slash + 1..];
    let name_w = measurer.measure_width(name, tm.size, tm.mono, weight);
    if name_w >= max_w {
        return (
            String::new(),
            truncate_end(measurer, name, tm.size, tm.mono, weight, max_w),
        );
    }
    let dir_max = max_w - name_w;
    if measurer.measure_width(dir, tm.size, tm.mono, weight) <= dir_max {
        return (dir.to_owned(), name.to_owned());
    }
    let suffix = path[..slash].rfind('/').map_or(dir, |prev| &dir[prev..]);
    let candidate = format!("…{suffix}");
    if measurer.measure_width(&candidate, tm.size, tm.mono, weight) <= dir_max {
        return (candidate, name.to_owned());
    }
    let ellipsis = "…/";
    if measurer.measure_width(ellipsis, tm.size, tm.mono, weight) <= dir_max {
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
        y += (h + CARD_GAP_Y * item.open).round();
    }
    y
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_diff_file_card_measured(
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
    let touch = opts.coarse_pointer;
    let head_h = if opts.is_stream { 36.0 } else { pointer_size(34.0, touch) };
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
        pointer_size(8.0 + rows_h + cards_h, touch && !visible_lines.is_empty())
    };
    let remaining_lines = if !file.binary && opts.expanded {
        file.preview_lines.len().saturating_sub(shown_count)
    } else {
        0
    };
    let foot_h = if remaining_lines > 0 { pointer_size(26.0, touch) } else { 0.0 };
    let card = Rect::new(x, y, w, head_h + body_h + foot_h);
    scene.fill_rect(card, pal.bg1, R_CARD);

    let cy = card.y + head_h * 0.5;
    let mono_tm = TypeRole::Mono.metrics();
    let meta_tm = TypeRole::mono_meta();

    // Left: 11px chevron in a 12px box, 12px mono status letter, 12px mono path (dir fg3 + name fg1)
    const HEAD_PAD_L: f32 = 12.0;
    const CHEV_W: f32 = 11.0;
    const CHEV_BOX_W: f32 = 12.0;
    const CHEV_GAP: f32 = 4.0;
    const STATUS_SLOT_W: f32 = 16.0;
    let chev = if body_h > 0.0 {
        IconId::ChevDown
    } else {
        IconId::ChevRight
    };
    scene.icon(chev, Rect::new(card.x + HEAD_PAD_L, cy - CHEV_W * 0.5, CHEV_W, CHEV_W), pal.fg3, ICON_STROKE);
    let status_col = match file.status_char {
        'A' | 'U' => pal.green,
        'D' => pal.red,
        _ => pal.fg2,
    };
    let status_x = card.x + HEAD_PAD_L + CHEV_BOX_W + CHEV_GAP;
    scene.text(
        status_x,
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

    let can_revert_file = opts.allow_revert && file.has_revert;
    let action_w = pointer_size(22.0, touch);
    let action_gap = 2.0;
    let slot_w = if opts.narrow && (opts.is_stream || !opts.file_action_menu_open) {
        action_w
    } else if can_revert_file || (!opts.narrow && !touch) {
        2.0 * action_w + action_gap
    } else {
        action_w
    };
    let mut rx = card.right() - 8.0 - slot_w - 6.0;
    if file.binary {
        let bw = measurer.measure_width("binary", mono_tm.size, true, FontWeight::Regular);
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
        let lw = measurer.measure_width("large", mono_tm.size, true, FontWeight::Regular);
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
            let dw = measurer.measure_width(&del_s, mono_tm.size, true, FontWeight::Regular);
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
            rx -= dw + 6.0;
        }
        if file.added > 0 {
            let aw = measurer.measure_width(&add_s, mono_tm.size, true, FontWeight::Regular);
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

    let path_x = status_x + STATUS_SLOT_W;
    let path_max_w = (rx - path_x).max(36.0);
    let (dir_part, name_part) =
        truncate_diff_path(measurer, &file.path, mono_tm, FontWeight::Regular, path_max_w);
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
        tx += measurer.measure_width(&dir_part, mono_tm.size, true, FontWeight::Regular);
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
    let head_action = if opts.historical {
        "detail:file"
    } else if opts.is_stream {
        "topbar:changes"
    } else {
        "diff:toggle_file"
    };
    let head_id = format!("{head_action}:{}", file.path);
    scene.mark_hit_styled(&head_id);
    hit(scene, head_r, head_action, &file.path);

    let slot_rx = card.right() - 8.0;
    let action_h = pointer_size(22.0, touch);
    let action_rect = |right| Rect::new(right - action_w, cy - action_h * 0.5, action_w, action_h);
    let face = |target: Rect| target.inset((action_w - 22.0) * 0.5, (action_h - 22.0) * 0.5);
    let revert_target = action_rect(slot_rx);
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
        icon_button(scene, pal, face(revert_target), ButtonKind::Ghost.style().compact(), IconId::More,
            ButtonHit { target: touch.then_some(revert_target), ..ButtonHit::new("diff:file_menu", &file.path) },
            ("File actions", None));
    } else if !opts.historical && !(opts.is_stream && opts.narrow) {
        // On narrow viewports, a non-revertable file has only `@`, so show it directly without a 1-item `···` menu.
        let show_actions = touch || header_hovered
            || opts.file_action_menu_open
            || file_pending_started.is_some()
            || (opts.narrow && !opts.is_stream && !can_revert_file);
        let revert_r = face(revert_target);
        let mention_target = if can_revert_file { action_rect(revert_target.x - action_gap) } else { revert_target };
        let mention_r = face(mention_target);
        if show_actions {
            icon_button(scene, pal, mention_r, ButtonKind::Ghost.style().compact(), IconId::At,
                ButtonHit { target: touch.then_some(mention_target), ..ButtonHit::new("diff:mention_file", &file.path) },
                ("Mention file", Some("@")));
        } else {
            scene.set_hit_hover(&mention_id, HitHoverStyle::None);
            hit_with_tooltip(scene, mention_r, "diff:mention_file", &file.path, "Mention file", Some("@"));
        }

        if can_revert_file {
            if let Some(started_ms) = file_pending_started {
                if opts.now_ms.saturating_sub(started_ms) >= 150 {
                    let phase = ((opts.now_ms as f32 / 900.0) * 360.0) % 360.0;
                    scene.spinner(revert_r.x + 11.0, cy, 5.0, pal.activity, phase);
                } else {
                    scene.icon(
                        IconId::Undo,
                        Rect::new(revert_r.x + 4.0, cy - 7.0, 14.0, 14.0),
                        pal.fg2.faded(0.4),
                        ICON_STROKE,
                    );
                }
            } else if show_actions {
                icon_button(scene, pal, revert_r, ButtonKind::Ghost.style().compact().disabled(opts.workspace_busy),
                    IconId::Undo, ButtonHit { target: touch.then_some(revert_target), ..ButtonHit::new("diff:revert_file", &file.path) },
                    if opts.workspace_busy { ("Running", None) } else { ("Revert file", Some("z")) });
            } else if opts.workspace_busy {
                crate::ui::inert_with_tooltip(scene, revert_r, &revert_id, &revert_id, "Running");
            } else {
                scene.set_hit_hover(&revert_id, HitHoverStyle::None);
                hit_with_tooltip(scene, revert_r, "diff:revert_file", &file.path, "Revert file", Some("z"));
            }
        }
    }

    const CARD_BORDER_W: f32 = 1.0;
    const NUM_COL_W: f32 = 40.0;
    const SIGN_COL_W: f32 = 14.0;
    // Left inset that visually centers the sign glyph inside the 14px sign column.
    const SIGN_INSET_X: f32 = 3.0;
    let sign_x = card.x + CARD_BORDER_W + NUM_COL_W + SIGN_INSET_X;
    let mut max_scroll_x = 0.0_f32;
    let mut footer_range_bar = false;
    if body_h > 0.0 {
        let code_rect = Rect::new(card.x + 1.0, card.y + head_h, card.w - 2.0, body_h);
        if !opts.is_stream {
            scene.push_hit(HitRegion {
                id: format!("diff:scroll:{}", file.path),
                rect: code_rect,
                cursor: CursorKind::Default,
                action: "diff:scroll".into(),
                payload: String::new(),
            });
        }
        let well = pal.well_on(pal.bg1);
        if foot_h == 0.0 {
            let inner_r = (R_CARD - 1.0).max(0.0);
            scene.fill_rect(Rect::new(code_rect.x, code_rect.y, code_rect.w, (code_rect.h - 1.0).max(0.0)), well, inner_r);
            scene.fill_rect(Rect::new(code_rect.x, code_rect.y, code_rect.w, inner_r.min(code_rect.h)), well, 0.0);
        } else {
            scene.fill_rect(code_rect, well, 0.0);
        }
        scene.line(card.x, card.y + head_h, card.right(), card.y + head_h, pal.line, HAIRLINE);
        let lang = lang_from_path(&file.path);
        scene.push_clip(code_rect);
        if opts.historical {
            scene.push_hit(HitRegion {
                id: format!("detail:diff:{}", file.path),
                rect: code_rect,
                cursor: CursorKind::Default,
                action: "detail:diff".to_owned(),
                payload: file.path.clone(),
            });
        }

        let num_col_w = NUM_COL_W;
        let code_x = card.x + CARD_BORDER_W + NUM_COL_W + SIGN_COL_W;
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
        let mut focused_hunk = None;
        let touch_action_y = |center: f32| (center - TOUCH_TARGET * 0.5)
            .clamp(code_rect.y, code_rect.y.max(code_rect.bottom() - TOUCH_TARGET));
        // `(hunk_idx, first_y, last_bottom, any_line_hovered_or_focused)`
        let mut hunk_spans: Vec<(usize, f32, f32, bool)> = Vec::new();
        for (idx, line) in visible_lines.iter().enumerate() {
            if line.is_hunk_sep {
                let sep_w = measurer.measure_width("⋯", meta_tm.size, true, FontWeight::Regular);
                scene.text(
                    code_rect.x + (code_rect.w - sep_w) * 0.5,
                    ly - 2.0,
                    "⋯",
                    pal.fg3,
                    meta_tm.size,
                    meta_tm.line_height,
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

            if touch && is_focused {
                focused_hunk = Some((cur_hunk_idx, ly + row_h * 0.5));
            }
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
                let at_col = if is_flashing { pal.marker } else { pal.fg2 };
                scene.icon(
                    IconId::At,
                    Rect::new(card.x + num_col_w - 16.0, ly + 4.0, 12.0, 12.0),
                    at_col,
                    ICON_STROKE,
                );
            } else if let Some(no) = line.line_no {
                let ns = format!("{no}");
                let nw = measurer.measure_width(&ns, meta_tm.size, true, FontWeight::Regular);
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
                    sign_x,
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
            let line_start = scene.selectable_len();
            if opts.historical && line.text.is_empty() {
                scene.record_selectable_text(Rect::new(tx, ly, 0.0, mono_tm.line_height),
                    "", measurer, mono_tm, FontWeight::Regular);
            }
            for span in highlight_line(lang, &line.text) {
                let seg = line.text.get(span.start..span.end).unwrap_or("");
                if !seg.is_empty() {
                    scene.text(tx, ly, seg, syntax_color(span.kind, pal), mono_tm.size,
                        mono_tm.line_height, true, FontWeight::Regular, false, None);
                    if opts.historical {
                        scene.record_selectable_text(Rect::new(tx, ly, 0.0, mono_tm.line_height),
                            seg, measurer, mono_tm, FontWeight::Regular);
                    }
                    tx += measurer.measure_width(seg, mono_tm.size, true, FontWeight::Regular);
                }
            }
            let line_w = tx - (code_x - opts.scroll_x);
            max_scroll_x = max_scroll_x.max((line_w + 16.0 - code_clip.w).max(0.0));
            scene.pop_clip();

            if opts.historical {
                scene.selectable_break(line_start, vf_gpui::selection::SpanBreak::Line);
            }
            if hunk_pending {
                // Dim pending hunk rows to 40% visual contrast and suppress all hits.
                scene.fill_rect(row_r, well.faded(0.6), 0.0);
            } else if !opts.is_stream && !opts.mention_read_only
                && let Some(no) = line.line_no
            {
                scene.mark_hit_styled(&line_hit_id);
                if opts.historical {
                    let gutter = Rect::new(code_rect.x, ly, num_col_w, row_h);
                    if opts.narrow && !is_focused {
                        hit(scene, gutter, "diff:focus_line", format!("{}:{idx}", file.path));
                    } else {
                        hit(scene, gutter, "diff:mention_line", format!("{}:{no}", file.path));
                    }
                } else if touch {
                    scene.push_hit(HitRegion {
                        id: line_hit_id,
                        rect: row_r,
                        cursor: CursorKind::Pointer,
                        action: "diff:line".to_owned(),
                        payload: format!("{}:{idx}", file.path),
                    });
                    if is_focused {
                        let gutter_r = Rect::new(code_rect.x, touch_action_y(ly + row_h * 0.5), TOUCH_TARGET, TOUCH_TARGET);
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
            well.faded(0.0),
            well,
        );

        // 2px `accent` range bar for hovered file-level revert button (inset above bottom-left corner radius)
        if file_revert_hovered {
            let bar_h = if foot_h > 0.0 {
                footer_range_bar = true;
                code_rect.h
            } else {
                (code_rect.h - (R_CARD - 2.0)).max(1.0)
            };
            scene.fill_rect(Rect::new(code_rect.x, code_rect.y, 2.0, bar_h), pal.marker, 0.0);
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
                let selected_y = focused_hunk.filter(|&(index, _)| index == hunk_idx).map(|(_, center)| center);
                let target = touch.then(|| Rect::new(
                    code_rect.right() - 8.0 - TOUCH_TARGET,
                    touch_action_y(selected_y.unwrap_or(first_y + 11.0)),
                    TOUCH_TARGET,
                    TOUCH_TARGET,
                ));
                let hunk_btn_r = target.map_or_else(
                    || Rect::new(code_rect.right() - 8.0 - 22.0, first_y, 22.0, 22.0),
                    face,
                );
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
                        pal.marker,
                        0.0,
                    );
                }

                if show_btn {
                    let style = ButtonKind::Secondary.style().compact()
                        .disabled(hunk_pending_started.is_some() || opts.workspace_busy);
                    if let Some(started_ms) = hunk_pending_started
                        && opts.now_ms.saturating_sub(started_ms) >= 150
                    {
                        let phase = ((opts.now_ms as f32 / 900.0) * 360.0) % 360.0;
                        ButtonSpec::new(style, "").leading(ButtonLeading::Spinner { phase_deg: phase, radius: 4.5 })
                            .render(scene, pal, measurer, hunk_btn_r, None);
                    } else {
                        icon_button(scene, pal, hunk_btn_r, style, IconId::Undo,
                            ButtonHit { target, ..ButtonHit::new("diff:revert_hunk", format!("{}:{hunk_idx}", file.path)) },
                            if style.disabled { ("Running", None) } else { ("Revert hunk", Some("z")) });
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
        let cy = fy + foot_h * 0.5;
        let foot_r = Rect::new(card.x + 1.0, fy, card.w - 2.0, foot_h - 1.0);
        let inner_r = (R_CARD - 1.0).max(0.0);
        let well = pal.well_on(pal.bg1);
        scene.fill_rect(foot_r, well, inner_r);
        scene.fill_rect(Rect::new(foot_r.x, foot_r.y, foot_r.w, inner_r.min(foot_r.h)), well, 0.0);
        if footer_range_bar {
            let bar_h = (foot_r.h - (R_CARD - 2.0)).max(1.0);
            scene.fill_rect(Rect::new(foot_r.x, foot_r.y, 2.0, bar_h), pal.marker, 0.0);
        }
        const EXPAND_ICON_W: f32 = 12.0;
        const EXPAND_ICON_GAP: f32 = 6.0;
        scene.icon(
            IconId::ChevDown,
            Rect::new(sign_x, cy - EXPAND_ICON_W * 0.5, EXPAND_ICON_W, EXPAND_ICON_W),
            pal.fg3,
            ICON_STROKE,
        );
        let ml = format!("+{}", crate::tokens::counted(remaining_lines, "line"));
        let meta_tm = TypeRole::Meta.metrics();
        scene.text(
            sign_x + EXPAND_ICON_W + EXPAND_ICON_GAP,
            cy - meta_tm.line_height * 0.5,
            &ml,
            pal.fg3,
            meta_tm.size,
            meta_tm.line_height,
            false,
            FontWeight::Regular,
            false,
            None,
        );
        let target = if touch { Rect { h: foot_h, ..foot_r } } else { foot_r };
        hit(scene, target, "diff:expand", &file.path);
    }

    scene.stroke_rect(card, pal.line, HAIRLINE, R_CARD, false);
    (card.bottom(), max_scroll_x)
}

fn render_details_body(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    sections: &[DetailSection],
    body: Rect,
    scroll_y: f32,
) -> RightStageMetrics {
    let meta_tm = TypeRole::Meta.metrics();
    let ui_tm = TypeRole::Ui.metrics();
    let content = content_rect(body);
    let x = content.x;
    let mut y = body.y + SCROLL_PAD_Y - scroll_y;
    for section in sections {
        // A section's key column fits its widest key up to half the drawer. A longer key wraps.
        let widest = section.rows.iter().map(|(label, _)| measurer.measure_width(label, ui_tm.size, false, FontWeight::Regular)).fold(0.0, f32::max);
        let label_w = (widest + 12.0).clamp(96.0, (content.w * 0.5).max(96.0));
        let value_x = x + label_w;
        let value_w = (content.right() - value_x).max(80.0);
        scene.text(x, y, &section.title, pal.fg3, meta_tm.size, meta_tm.line_height, false, FontWeight::Medium, false, None);
        y += meta_tm.line_height + 4.0;
        for (label, value) in &section.rows {
            let keys = measurer.wrap_lines(label, label_w - 8.0, ui_tm.size, false, FontWeight::Regular);
            for (i, line) in keys.iter().take(3).enumerate() {
                scene.text(x, y + i as f32 * ui_tm.line_height, line, pal.fg2, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, Some(label_w - 8.0));
            }
            let lines = measurer.wrap_lines(value, value_w, ui_tm.size, false, FontWeight::Regular);
            for (i, line) in lines.iter().take(6).enumerate() {
                scene.text(value_x, y + i as f32 * ui_tm.line_height, line, pal.fg1, ui_tm.size, ui_tm.line_height, false, FontWeight::Regular, false, Some(value_w));
            }
            y += ui_tm.line_height * lines.len().clamp(1, 6).max(keys.len().min(3)) as f32 + 4.0;
        }
        y += 12.0;
    }
    RightStageMetrics {
        max_scroll_y: (y + scroll_y - body.bottom()).max(0.0),
        ..Default::default()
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
pub(crate) fn render_apply_preflight_dialog(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    dlg: &ApplyPreflightDialog,
    now_ms: u64,
    vw: f32,
    vh: f32,
    keys: Keycaps,
    coarse: bool,
    plates: &mut crate::ui::surface::Plates,
) {
    use crate::ui::dialog::{CONFIRM_LINE_GAP, ConfirmFooter, ConfirmLayout, ConfirmWidth};
    let viewport = Rect::new(0.0, 0.0, vw, vh);
    block_hits(scene, viewport, "dialog:surface");

    let ui_tm = TypeRole::Ui.metrics();
    let mono_tm = TypeRole::Mono.metrics();
    let meta_tm = TypeRole::Meta.metrics();
    let w = ConfirmWidth::Wide.px(vw);
    let column = ConfirmLayout::column(w);
    let extra_files = dlg.result.files.len().saturating_sub(8);
    let has_err = !dlg.result.conflicts.is_empty() || !dlg.result.message.is_empty();
    let mut rows: Vec<(String, vf_gpui::theme::Color, vf_gpui::text::TypeMetrics)> = dlg.result.files.iter().take(8).map(|f| {
        let col = if dlg.result.conflicts.contains(f) { pal.red } else { pal.fg1 };
        (truncate_end(measurer, f, mono_tm.size, true, FontWeight::Regular, column), col, mono_tm)
    }).collect();
    if extra_files > 0 {
        rows.push((format!("+{extra_files} more"), pal.fg3, meta_tm));
    }
    if has_err {
        let msg = if !dlg.result.message.is_empty() {
            dlg.result.message.clone()
        } else {
            format!("Conflicts in {}", crate::tokens::counted(dlg.result.conflicts.len(), "file"))
        };
        rows.push((truncate_end(measurer, &msg, ui_tm.size, false, FontWeight::Regular, column), pal.red, ui_tm));
    }
    let body_h = rows.iter().map(|row| row.2.line_height).sum::<f32>()
        + rows.len().saturating_sub(1) as f32 * CONFIRM_LINE_GAP;

    let armed = now_ms.saturating_sub(dlg.opened_at_ms) >= 500;
    let can_apply = !has_err && !dlg.applying && armed;
    let apply_key = keys.chord("Mod+Enter");
    let cancel = ButtonSpec::new(ButtonKind::Secondary.style(), "Cancel");
    let cancel_w = cancel.width(measurer);
    let plain = ButtonSpec::new(ButtonKind::Primary.style().disabled(!can_apply), "Apply");
    let keyed = plain.trailing(ButtonTrailing::Keycap(&apply_key));
    let keep = !keys.hide_shortcuts && ConfirmFooter::fits(&[cancel_w, keyed.width(measurer)], column);
    let apply = if keep { keyed } else { plain };
    let footer = ConfirmFooter::new(vec![cancel_w, apply.width(measurer)], column, coarse);
    let layout = ConfirmLayout::new(viewport, w, body_h, &footer);
    crate::ui::surface::dialog_shell(scene, pal, layout.card, plates);

    let title = if dlg.target_label.is_empty() {
        "Apply changes".to_owned()
    } else {
        format!("Apply to {}", dlg.target_label)
    };
    layout.title(scene, &title, pal.fg1);
    let mut y = layout.body_y;
    for (text, color, tm) in rows {
        crate::ui::label(scene, layout.x, y, text, color, tm, FontWeight::Regular, layout.w);
        y += tm.line_height + CONFIRM_LINE_GAP;
    }
    crate::ui::dialog::render_footer(scene, pal, measurer, &layout, &footer, vec![
        (cancel, ButtonHit::new("worktree:apply_cancel", "")),
        (apply, ButtonHit::new("worktree:apply_confirm", "")),
    ]);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_archive_worktree_dialog(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    dlg: &ArchiveWorktreeDialog,
    vw: f32,
    vh: f32,
    coarse: bool,
    plates: &mut crate::ui::surface::Plates,
) {
    use crate::ui::dialog::{CONFIRM_LINE_GAP, ConfirmFooter, ConfirmLayout, ConfirmWidth, draw_lines, wrapped};
    let viewport = Rect::new(0.0, 0.0, vw, vh);
    block_hits(scene, viewport, "dialog:surface");

    let mono_tm = TypeRole::Mono.metrics();
    let shown = dlg.files.len().min(6);
    let w = if shown > 0 { ConfirmWidth::Wide } else { ConfirmWidth::Compact }.px(vw);
    let column = ConfirmLayout::column(w);
    let message = (dlg.running_jobs > 0).then(|| {
        let action = if dlg.remove_worktree { "Removing the worktree" } else { "Archiving" };
        let message = format!("{action} stops {}.", crate::proc_popover::process_count(dlg.running_jobs));
        wrapped(measurer, &message, TypeRole::Ui, column)
    });
    let files_h = shown as f32 * mono_tm.line_height + shown.saturating_sub(1) as f32 * CONFIRM_LINE_GAP;
    let message_h = message.as_ref().map_or(0.0, |lines| {
        lines.len() as f32 * TypeRole::Ui.metrics().line_height + if shown > 0 { CONFIRM_LINE_GAP } else { 0.0 }
    });

    let cancel = ButtonSpec::new(ButtonKind::Secondary.style(), "Cancel");
    let disc_lbl = if shown > 0 { "Discard and archive" } else { "Archive" };
    let disc = ButtonSpec::new(ButtonKind::Reversed.style(), disc_lbl);
    let footer = ConfirmFooter::new(vec![cancel.width(measurer), disc.width(measurer)], column, coarse);
    let layout = ConfirmLayout::new(viewport, w, files_h + message_h, &footer);
    crate::ui::surface::dialog_shell(scene, pal, layout.card, plates);

    let title = if shown > 0 { "Unapplied worktree changes" }
        else if dlg.remove_worktree { "Remove worktree and archive?" } else { "Archive session?" };
    layout.title(scene, title, pal.fg1);
    let mut y = layout.body_y;
    for f in dlg.files.iter().take(6) {
        let clipped = truncate_end(measurer, f, mono_tm.size, true, FontWeight::Regular, column);
        crate::ui::label(scene, layout.x, y, clipped, pal.fg3, mono_tm, FontWeight::Regular, layout.w);
        y += mono_tm.line_height + CONFIRM_LINE_GAP;
    }
    if let Some(lines) = &message {
        let y = if shown > 0 { y } else { layout.body_y };
        draw_lines(scene, layout.x, y, layout.w, lines, pal.fg2, TypeRole::Ui);
    }
    crate::ui::dialog::render_footer(scene, pal, measurer, &layout, &footer, vec![
        (cancel, ButtonHit::new("worktree:archive_cancel", "")),
        (disc, ButtonHit::new("worktree:archive_discard", "")),
    ]);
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
pub(crate) fn render_irreversible_revert_dialog(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    dlg: &IrreversibleRevertDialog,
    now_ms: u64,
    vw: f32,
    vh: f32,
    keys: Keycaps,
    coarse: bool,
    plates: &mut crate::ui::surface::Plates,
) {
    use crate::ui::dialog::{CONFIRM_LINE_GAP, ConfirmFooter, ConfirmLayout, ConfirmWidth};
    let prev = scene.layer();
    scene.set_layer(vf_gpui::scene::LayerId::Overlay);
    let viewport = Rect::new(0.0, 0.0, vw, vh);
    block_hits(scene, viewport, "dialog:surface");

    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::Meta.metrics();
    let w = ConfirmWidth::Compact.px(vw);
    let column = ConfirmLayout::column(w);
    let show_hint = dlg.hint_until_ms.is_some_and(|u| now_ms < u);

    let armed = now_ms.saturating_sub(dlg.opened_at_ms) >= 500;
    let confirm_key = keys.chord("Mod+Enter");
    let cancel = ButtonSpec::new(ButtonKind::Secondary.style(), "Cancel");
    let cancel_w = cancel.width(measurer);
    let plain = ButtonSpec::new(ButtonKind::Reversed.style().disabled(!armed), "Revert");
    let keyed = plain.trailing(ButtonTrailing::Keycap(&confirm_key));
    let keep = !keys.hide_shortcuts && ConfirmFooter::fits(&[cancel_w, keyed.width(measurer)], column);
    let revert = if keep { keyed } else { plain };
    let footer = ConfirmFooter::new(vec![cancel_w, revert.width(measurer)], column, coarse)
        .with_below(if show_hint { CONFIRM_LINE_GAP + meta_tm.line_height } else { 0.0 });
    let layout = ConfirmLayout::new(viewport, w, ui_tm.line_height, &footer);
    crate::ui::surface::dialog_shell(scene, pal, layout.card, plates);

    let raw_path = match &dlg.request {
        vf_harness_proto::workspace::RevertDiffRequest::File { path, .. }
        | vf_harness_proto::workspace::RevertDiffRequest::Hunk { path, .. } => path.as_str(),
    };
    let title_tm = TypeRole::Title.metrics();
    let prefix_w = measurer.measure_width("Revert ?", title_tm.size, false, FontWeight::Medium);
    let path_max_w = (column - prefix_w).max(60.0);
    let (dir, name) =
        truncate_diff_path(measurer, raw_path, title_tm, FontWeight::Medium, path_max_w);
    layout.title(scene, &format!("Revert {dir}{name}?"), pal.fg1);
    crate::ui::label(scene, layout.x, layout.body_y, "This cannot be undone.", pal.fg2, ui_tm,
        FontWeight::Regular, layout.w);

    let faces = crate::ui::dialog::render_footer(scene, pal, measurer, &layout, &footer, vec![
        (cancel, ButtonHit::new("diff:revert_confirm_cancel", "")),
        (revert, ButtonHit::new("diff:revert_confirm_apply", "")),
    ]);

    if show_hint {
        let hint = format!("Press {confirm_key} to confirm");
        let hw = measurer.measure_width(&hint, meta_tm.size, false, FontWeight::Regular);
        crate::ui::label(scene, layout.right() - hw, faces[1].bottom() + CONFIRM_LINE_GAP, hint, pal.fg2, meta_tm,
            FontWeight::Regular, hw);
    }

    scene.set_layer(prev);
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use vf_gpui::scene::DrawCommand;
    use vf_gpui::text::CachedTextMeasurer;
    use vf_gpui::theme::ThemeMode;

    #[test]
    fn diff_card_path_aligns_with_sign_column_and_expand_chevron() {
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let measurer = CachedTextMeasurer::default();
        let mut scene = SceneBuilder::new(1440.0, 900.0, 2.0);
        let preview_lines: Vec<DiffPreviewLine> = (1..=16)
            .map(|n| DiffPreviewLine {
                line_no: Some(n),
                sign: '+',
                text: format!("line {n}"),
                is_hunk_sep: false,
            })
            .collect();
        let file = ChangedFileSummary {
            path: "src/net.rs".to_owned(),
            status_char: 'M',
            added: 16,
            removed: 0,
            binary: false,
            truncated: false,
            has_revert: true,
            preview_lines,
        };
        let card_x = 100.0;
        let opts = DiffCardRenderOpts {
            is_stream: false,
            historical: false,
            mention_read_only: false,
            expanded: true,
            full_expanded: false,
            narrow: false,
            coarse_pointer: false,
            scroll_x: 0.0,
            hovered_hit_id: None,
            focused_line: None,
            flash_line: None,
            allow_revert: true,
            workspace_busy: false,
            hunk_revertable: None,
            pending_revert: None,
            file_action_menu_open: false,
            now_ms: 0,
            review: None,
            review_origin_y: 0.0,
        };
        render_diff_file_card_measured(&mut scene, &pal, &measurer, &file, card_x, 20.0, 400.0, &opts, &mut Vec::new());
        let frame = scene.finish();

        let mut chevrons = Vec::new();
        let mut status_x = None;
        let mut path_x = None;
        let mut sign_x = None;
        for cmd in &frame.commands {
            match cmd {
                DrawCommand::Icon { id: IconId::ChevDown, rect, .. } => chevrons.push(rect.x),
                DrawCommand::Text { x, text, .. } if text == "M" => status_x = Some(*x),
                DrawCommand::Text { x, text, .. } if text == "src/" => path_x = Some(*x),
                DrawCommand::Text { x, text, .. } if text == "+" && sign_x.is_none() => sign_x = Some(*x),
                _ => {}
            }
        }
        assert_eq!(chevrons.len(), 2, "expected header and expand bar chevrons");
        assert_eq!(chevrons[0], card_x + 12.0);
        assert_eq!(status_x, Some(card_x + 28.0));
        assert_eq!(path_x, Some(card_x + 44.0));
        assert_eq!(sign_x, Some(card_x + 44.0));
        assert_eq!(chevrons[1], card_x + 44.0);
    }

    #[test]
    fn right_stage_header_and_content_insets_align_to_grid() {
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let measurer = CachedTextMeasurer::default();
        let rect = Rect::new(1000.0, 0.0, 440.0, 900.0);

        let mut scene = SceneBuilder::new(1440.0, 900.0, 2.0);
        let details = vec![DetailSection {
            title: "Session".to_owned(),
            rows: vec![("Model".to_owned(), "Qwen3.8-27B".to_owned())],
        }];
        let diff_state = InspectorDiffViewState::default();
        let mut plates = crate::ui::surface::Plates::default();
        let mut page_frame = crate::view_renderer::PageFrame::default();
        render_right_stage(
            &mut scene, &pal, &measurer, &RightStageMode::Details, rect, &[], None, &[],
            &details, 0, false, &diff_state, &mut plates, &mut page_frame,
        );
        let frame = scene.finish();
        let close_right = frame.hit_regions.iter()
            .find(|h| h.action == "inspector:close")
            .expect("close hit")
            .rect
            .right();
        assert_eq!(close_right, rect.right() - 8.0);
        let first_tab_x = frame.hit_regions.iter()
            .find(|h| h.action == "inspector:tab" && h.payload == "details")
            .expect("details tab hit")
            .rect
            .x;
        assert_eq!(first_tab_x, rect.x + 8.0);
        let section_x = frame.commands.iter().find_map(|c| match c {
            DrawCommand::Text { x, text, .. } if text == "Session" => Some(*x),
            _ => None,
        });
        assert_eq!(section_x, Some(rect.x + 16.0));

        let mut peek_scene = SceneBuilder::new(1440.0, 900.0, 2.0);
        let data = MemberPeekData {
            running: false,
            files: vec![ChangedFileSummary {
                path: "notes.txt".to_owned(),
                status_char: 'A',
                added: 2,
                removed: 0,
                binary: false,
                truncated: false,
                has_revert: false,
                preview_lines: Vec::new(),
            }],
        };
        render_member_peek_body(&mut peek_scene, &pal, &measurer, &data, rect, 0, &diff_state);
        let peek_frame = peek_scene.finish();
        let card_rect = peek_frame.commands.iter().find_map(|c| match c {
            DrawCommand::FillRect { rect: r, .. } if (r.w - (rect.w - 32.0)).abs() < 0.01 => Some(*r),
            _ => None,
        }).expect("member peek diff card");
        assert_eq!(card_rect.x, rect.x + 16.0);
        assert_eq!(card_rect.right(), rect.right() - 16.0);
    }

    /// Visible gaps right to left: from `right` to the first hit, then between neighbouring hits.
    pub(crate) fn key_gaps(hits: &[HitRegion], actions: &[&str], right: f32, band: (f32, f32)) -> Vec<f32> {
        let mut edge = right;
        actions.iter().map(|action| {
            let rect = hits.iter()
                .find(|h| h.action == *action && h.rect.y >= band.0 && h.rect.bottom() <= band.1)
                .unwrap_or_else(|| panic!("{action} hit in {band:?}: {:?}",
                    hits.iter().filter(|h| h.action == *action).map(|h| h.rect).collect::<Vec<_>>()))
                .rect;
            let gap = edge - rect.right();
            edge = rect.x;
            gap
        }).collect()
    }

    #[test]
    fn right_stage_key_cluster_gaps() {
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let measurer = CachedTextMeasurer::default();
        let changes = [ChangedFileSummary {
            path: "notes.txt".to_owned(),
            status_char: 'M',
            added: 2,
            removed: 1,
            binary: false,
            truncated: false,
            has_revert: true,
            preview_lines: Vec::new(),
        }];
        let header = (0.0, TOPBAR_H);
        let subbar = (TOPBAR_H, TOPBAR_H + 40.0);
        let cases: [(&str, f32, bool, (f32, f32), &[&str], &[f32]); 4] = [
            ("desktop header", 520.0, false, header,
                &["inspector:close", "inspector:maximize", "review:start", "worktree:apply", "worktree:copy_patch"],
                &[8.0, 4.0, 4.0, 4.0, 4.0]),
            ("drawer header", 440.0, false, header,
                &["inspector:close", "inspector:maximize", "review:start"], &[8.0, 4.0, 4.0]),
            ("drawer sub-bar", 440.0, false, subbar, &["worktree:apply", "worktree:copy_patch"], &[8.0, 4.0]),
            ("narrow sub-bar", 390.0, true, (crate::tokens::TOPBAR_H_NARROW, crate::tokens::TOPBAR_H_NARROW + 40.0),
                &["worktree:apply", "worktree:copy_patch", "review:start"], &[8.0, 4.0, 4.0]),
        ];
        for (name, width, narrow, band, actions, gaps) in cases {
            let rect = Rect::new(1440.0 - width, 0.0, width, 900.0);
            let diff_state = InspectorDiffViewState {
                worktree_active: true,
                narrow,
                review_key: Some(crate::review_card::ReviewKey::Ready),
                ..Default::default()
            };
            let mut scene = SceneBuilder::new(1440.0, 900.0, 2.0);
            render_right_stage(
                &mut scene, &pal, &measurer, &RightStageMode::Changes, rect, &changes, None, &[], &[], 0, false,
                &diff_state, &mut crate::ui::surface::Plates::default(), &mut crate::view_renderer::PageFrame::default(),
            );
            let frame = scene.finish();
            assert_eq!(key_gaps(&frame.hit_regions, actions, rect.right(), band), gaps, "{name}");
        }
    }

    #[test]
    fn right_drawer_card_lists_keep_the_vertical_rhythm() {
        let pal = Palette2026::for_mode(ThemeMode::Light);
        let measurer = CachedTextMeasurer::default();
        let files: Vec<ChangedFileSummary> = (0..5).map(|i| ChangedFileSummary {
            path: format!("src/file{i}.rs"),
            status_char: 'M',
            added: 2,
            removed: 1,
            binary: false,
            truncated: false,
            has_revert: false,
            preview_lines: Vec::new(),
        }).collect();
        let rect = Rect::new(1000.0, 0.0, 440.0, 260.0);
        let cards = |frame: &vf_gpui::scene::SceneFrame| {
            let mut cards: Vec<Rect> = frame.commands.iter().filter_map(|c| match c {
                DrawCommand::FillRect { rect: r, color, radius } if *color == pal.bg1.to_css() && *radius == R_CARD
                    && (r.w - (rect.w - 32.0)).abs() < 0.01 => Some(*r),
                _ => None,
            }).collect();
            cards.sort_by(|a, b| a.y.total_cmp(&b.y));
            cards
        };
        // The top gap, each card gap, and the gap under the last card at full scroll.
        let check = |name: &str, body: Rect, cards: &[Rect], max_scroll: f32, top: f32| {
            assert!(cards.len() == files.len(), "{name}: {} cards", cards.len());
            assert!(max_scroll > 0.0, "{name}: list must scroll");
            let mut gaps = vec![("top", cards[0].y - body.y, top)];
            gaps.extend(cards.windows(2).map(|w| ("between", w[1].y - w[0].bottom(), 12.0)));
            gaps.push(("bottom at full scroll", body.bottom() - (cards[cards.len() - 1].bottom() - max_scroll), 16.0));
            for (what, got, want) in gaps {
                assert!((got - want).abs() < 0.01, "{name} {what}: {got}, want {want}");
            }
        };

        let mut scene = SceneBuilder::new(1440.0, 900.0, 2.0);
        let metrics = render_right_stage(
            &mut scene, &pal, &measurer, &RightStageMode::Changes, rect, &files, None, &[], &[], 0, false,
            &InspectorDiffViewState::default(), &mut crate::ui::surface::Plates::default(),
            &mut crate::view_renderer::PageFrame::default(),
        );
        let frame = scene.finish();
        let found = cards(&frame);
        let body = frame.commands.iter().find_map(|c| match c {
            DrawCommand::PushClip { rect: r, .. } if r.x <= found[0].x && r.right() >= found[0].right() && r.y <= found[0].y => Some(*r),
            _ => None,
        }).expect("changes body clip");
        check("changes", body, &found, metrics.max_scroll_y, 16.0);

        let peek_body = Rect::new(1000.0, 120.0, 440.0, 200.0);
        let mut scene = SceneBuilder::new(1440.0, 900.0, 2.0);
        let data = MemberPeekData { running: false, files: files.clone() };
        let metrics = render_member_peek_body(&mut scene, &pal, &measurer, &data, peek_body, 0, &InspectorDiffViewState::default());
        check("member peek", peek_body, &cards(&scene.finish()), metrics.max_scroll_y, 12.0);

        let details = vec![DetailSection { title: "Session".to_owned(), rows: vec![("Model".to_owned(), "Qwen3.8-27B".to_owned())] }];
        let mut scene = SceneBuilder::new(1440.0, 900.0, 2.0);
        render_details_body(&mut scene, &pal, &measurer, &details, peek_body, 0.0);
        let title_y = scene.finish().commands.iter().find_map(|c| match c {
            DrawCommand::Text { y, text, .. } if text == "Session" => Some(*y),
            _ => None,
        }).expect("section title");
        assert_eq!(title_y - peek_body.y, 16.0);
    }
}
