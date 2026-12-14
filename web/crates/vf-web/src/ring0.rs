use vf_gpui::boundary::{PluginHealthRecord, PluginHealthState, ReloadReport, ReloadStageStatus};
use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{
    FontWeight, GlassTier, HOST_ISLAND_TOP, HOST_SAFE_BOTTOM, HitHoverStyle, ICON_STROKE, IconId,
    SceneBuilder,
};
use vf_gpui::text::{TextMeasurer, TypeStep, truncate_middle, type_metrics};
use vf_gpui::theme::{Color, ThemeDiagnostic, ThemeMode, ThemeTokenStore};
use vf_harness_proto::events::RunPhase;
use vf_harness_proto::ext::SandboxMode;
use vf_harness_proto::tree::NodeKind;

use crate::state::{ClientState, ConnectionStatus, PermissionMode};

/// Islands keep their size when a plugin overrides `text-base`.
const ISLAND_TEXT_BASE: f32 = 13.0;
const ISLAND_PAD: f32 = 4.0;
const CONTROL_H: f32 = 28.0;
const ICON_BUTTON_W: f32 = 28.0;
const ITEM_GAP: f32 = 2.0;
const SEPARATOR_W: f32 = 8.5;

/// Width of the narrowest viewport that shows every island item.
pub const COMPACT_ISLANDS_BELOW: f32 = 640.0;

/// One control of a host island.
#[derive(Clone, Debug, PartialEq)]
pub enum IslandItem {
    Sidebar {
        open: bool,
    },
    Title {
        text: String,
        placeholder: bool,
    },
    Branch {
        id: String,
        name: String,
    },
    Running {
        branch_id: String,
        name: String,
    },
    Reconnecting {
        retry_in_s: u32,
    },
    Permissions {
        mode: PermissionMode,
        sandbox: SandboxMode,
        network: bool,
    },
    SafeMode,
    Inspector {
        open: bool,
    },
    Menu {
        open: bool,
        issue: Option<&'static str>,
    },
}

/// Placed island controls. The left island starts at the stage's left edge and the right island
/// ends at its right edge. Both are glass capsules drawn after every other layer.
#[derive(Clone, Debug, PartialEq)]
pub struct IslandLayout {
    pub left: Rect,
    pub right: Rect,
    pub items: Vec<(IslandItem, Rect)>,
    pub compact: bool,
}

/// Inputs the shell owns.
pub struct IslandInput {
    pub title: (String, bool),
    pub stage: Rect,
    pub viewport_w: f32,
    pub sidebar_open: bool,
    pub inspector_open: bool,
    pub menu_open: bool,
}

/// Title shown for a session: its own title, else the first line of `first_message`, else a
/// muted `New session`. A title equal to the session id is not a title. The second value is
/// true for the muted placeholder.
pub fn display_title(title: &str, uid: &str, first_message: Option<&str>) -> (String, bool) {
    let title = title
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    if !title.is_empty() && title != uid {
        return (title.to_owned(), false);
    }
    first_message
        .and_then(|body| body.lines().map(str::trim).find(|line| !line.is_empty()))
        .map_or_else(
            || ("New session".to_owned(), true),
            |line| (line.to_owned(), false),
        )
}

/// Title of the open session. `listed` is its title from the session list, which knows titles
/// the path snapshot does not carry.
pub fn session_display_title(state: &ClientState, listed: Option<&str>) -> (String, bool) {
    let Some(session) = &state.session else {
        return ("New session".to_owned(), true);
    };
    let first = state
        .nodes
        .values()
        .find(|node| node.kind == NodeKind::User && !node.body.trim().is_empty())
        .map(|node| node.body.as_str());
    display_title(listed.unwrap_or(&session.title), &session.uid, first)
}

/// Most severe plugin state that needs the person, as a color token for the menu dot.
pub fn plugin_issue(state: &ClientState, theme: &ThemeTokenStore) -> Option<&'static str> {
    let records = state.boundary.records();
    let live = || records.iter().filter(|rec| !rec.disabled);
    if live().any(|rec| rec.state == PluginHealthState::BreakerOpen) {
        Some("err")
    } else if live().any(|rec| {
        matches!(
            visible_health(rec, theme),
            PluginHealthState::RolledBack
                | PluginHealthState::Degraded
                | PluginHealthState::NeedsTrust
        )
    }) {
        Some("warn")
    } else {
        None
    }
}

fn island_text() -> vf_gpui::text::TypeMetrics {
    type_metrics(ISLAND_TEXT_BASE, TypeStep::Base)
}

fn pill_width(measurer: &dyn TextMeasurer, text: &str, icon: bool) -> f32 {
    let tm = island_text();
    let text_w = if text.is_empty() {
        0.0
    } else {
        measurer.measure_weighted(text, tm.size, false, FontWeight::Medium)
    };
    let icon_w = if icon { 16.0 } else { 0.0 };
    let gap = if icon && !text.is_empty() { 6.0 } else { 0.0 };
    if text.is_empty() {
        CONTROL_H
    } else {
        (8.0 + icon_w + gap + text_w + 10.0).ceil()
    }
}

fn permission_label(mode: PermissionMode, sandbox: SandboxMode) -> &'static str {
    match (mode, sandbox) {
        (PermissionMode::Plan, _) => "Plan",
        (PermissionMode::FullAccess, _) => "Full access",
        (PermissionMode::Ask, SandboxMode::ReadOnly) => "Read only",
        (PermissionMode::Ask, _) => "Ask",
    }
}

/// Measures and places both islands inside `input.stage`.
pub fn layout_host_islands(
    state: &ClientState,
    input: &IslandInput,
    theme: &ThemeTokenStore,
    measurer: &dyn TextMeasurer,
) -> IslandLayout {
    let island_h = theme.geometry().host_island_height;
    let compact = input.viewport_w < COMPACT_ISLANDS_BELOW;
    let inset = if compact { 10.0 } else { 16.0 };
    let tm = island_text();

    let mut right_items = Vec::new();
    if state.safe_mode {
        right_items.push(IslandItem::SafeMode);
    } else if let Some(perm) = state.permissions {
        right_items.push(IslandItem::Permissions {
            mode: perm.mode,
            sandbox: perm.sandbox,
            network: perm.allow_network,
        });
    }
    right_items.push(IslandItem::Inspector {
        open: input.inspector_open,
    });
    right_items.push(IslandItem::Menu {
        open: input.menu_open,
        issue: (!state.safe_mode)
            .then(|| plugin_issue(state, theme))
            .flatten(),
    });
    let right_widths: Vec<f32> = right_items
        .iter()
        .map(|item| match item {
            IslandItem::SafeMode => {
                pill_width(measurer, if compact { "" } else { "Safe mode" }, true)
            }
            IslandItem::Permissions {
                mode,
                sandbox,
                network,
            } => {
                if compact {
                    CONTROL_H
                } else {
                    pill_width(measurer, permission_label(*mode, *sandbox), true)
                        + if *network { 20.0 } else { 0.0 }
                }
            }
            _ => ICON_BUTTON_W,
        })
        .collect();
    let right_w = 2.0 * ISLAND_PAD
        + right_widths.iter().sum::<f32>()
        + ITEM_GAP * (right_widths.len().saturating_sub(1)) as f32;
    let right = Rect::new(
        input.stage.x + input.stage.w - inset - right_w,
        HOST_ISLAND_TOP,
        right_w,
        island_h,
    );

    let (title, placeholder) = input.title.clone();
    let mut left_items = vec![IslandItem::Sidebar {
        open: input.sidebar_open,
    }];
    left_items.push(IslandItem::Title {
        text: title,
        placeholder,
    });
    if !compact {
        if let ConnectionStatus::Reconnecting { retry_in_s } = state.connection {
            left_items.push(IslandItem::Reconnecting { retry_in_s });
        } else if state.branches.len() > 1
            && let Some(branch) = state.active_branch()
        {
            left_items.push(IslandItem::Branch {
                id: branch.id.clone(),
                name: branch.name.clone(),
            });
        }
        let active = state.active_branch_id().unwrap_or("");
        if let Some((bid, _)) = state
            .active_runs
            .iter()
            .find(|(bid, run)| run.phase == RunPhase::Running && bid.as_str() != active)
        {
            let name = state
                .branches
                .get(bid)
                .map_or(bid.as_str(), |b| b.name.as_str());
            left_items.push(IslandItem::Running {
                branch_id: bid.clone(),
                name: format!("{} running", truncate_middle(name, 18)),
            });
        }
    }
    let left_x = input.stage.x + inset;
    let max_left_w = (right.x - 8.0 - left_x).max(ICON_BUTTON_W + 2.0 * ISLAND_PAD);
    let fixed: f32 = left_items
        .iter()
        .map(|item| match item {
            IslandItem::Sidebar { .. } => ICON_BUTTON_W,
            IslandItem::Title { .. } => 0.0,
            IslandItem::Branch { name, .. } => {
                SEPARATOR_W + pill_width(measurer, &truncate_middle(name, 22), true)
            }
            IslandItem::Running { name, .. } => SEPARATOR_W + pill_width(measurer, name, true),
            IslandItem::Reconnecting { retry_in_s } => {
                SEPARATOR_W + pill_width(measurer, &format!("Reconnecting in {retry_in_s} s"), true)
            }
            _ => 0.0,
        })
        .sum::<f32>()
        + ITEM_GAP * (left_items.len().saturating_sub(1)) as f32;
    let title_cap: f32 = if compact {
        if input.viewport_w < 360.0 {
            110.0
        } else {
            150.0
        }
    } else {
        300.0
    };
    let title_room = (max_left_w - 2.0 * ISLAND_PAD - fixed).clamp(0.0, title_cap);

    let mut items = Vec::new();
    let mut x = left_x + ISLAND_PAD;
    let item_y = HOST_ISLAND_TOP + (island_h - CONTROL_H) * 0.5;
    for item in left_items {
        let w = match &item {
            IslandItem::Sidebar { .. } => ICON_BUTTON_W,
            IslandItem::Title { text, .. } => {
                let text_w = measurer.measure_weighted(text, tm.size, false, FontWeight::Medium);
                (text_w + 14.0).ceil().min(title_room.floor())
            }
            IslandItem::Branch { name, .. } => {
                x += SEPARATOR_W;
                pill_width(measurer, &truncate_middle(name, 22), true)
            }
            IslandItem::Running { name, .. } => {
                x += SEPARATOR_W;
                pill_width(measurer, name, true)
            }
            IslandItem::Reconnecting { retry_in_s } => {
                x += SEPARATOR_W;
                pill_width(measurer, &format!("Reconnecting in {retry_in_s} s"), true)
            }
            _ => 0.0,
        };
        if w <= 0.0 {
            continue;
        }
        items.push((item, Rect::new(x, item_y, w, CONTROL_H)));
        x += w + ITEM_GAP;
    }
    let left = Rect::new(
        left_x,
        HOST_ISLAND_TOP,
        x - ITEM_GAP + ISLAND_PAD - left_x,
        island_h,
    );

    let mut rx = right.x + ISLAND_PAD;
    for (item, w) in right_items.into_iter().zip(right_widths) {
        items.push((item, Rect::new(rx, item_y, w, CONTROL_H)));
        rx += w + ITEM_GAP;
    }
    IslandLayout {
        left,
        right,
        items,
        compact,
    }
}

fn island_icon(scene: &mut SceneBuilder, id: IconId, rect: Rect, color: Color) {
    let size = 16.0;
    scene.icon(
        id,
        Rect::new(
            rect.x + (rect.w - size) * 0.5,
            rect.y + (rect.h - size) * 0.5,
            size,
            size,
        ),
        color,
        ICON_STROKE,
    );
}

/// Registers an island control. Its hover follows the island's capsule.
fn island_hit(scene: &mut SceneBuilder, id: &str, rect: Rect, action: &str, payload: &str) {
    scene.set_hit_hover(id, HitHoverStyle::Neutral { radius: rect.h * 0.5 });
    scene.push_hit(HitRegion {
        id: id.to_owned(),
        rect,
        cursor: CursorKind::Pointer,
        action: action.to_owned(),
        payload: payload.to_owned(),
    });
}

/// Pill with a leading icon. Returns nothing: the caller owns the hit region.
fn island_pill(
    scene: &mut SceneBuilder,
    rect: Rect,
    icon: IconId,
    text: &str,
    fill: Option<Color>,
    fg: Color,
    icon_color: Color,
) {
    let tm = island_text();
    if let Some(fill) = fill {
        scene.fill_rect(rect, fill, rect.h * 0.5);
    }
    let icon_x = if text.is_empty() {
        rect.x + (rect.w - 16.0) * 0.5
    } else {
        rect.x + 8.0
    };
    scene.icon(
        icon,
        Rect::new(icon_x, rect.y + (rect.h - 16.0) * 0.5, 16.0, 16.0),
        icon_color,
        ICON_STROKE,
    );
    if !text.is_empty() {
        let text_x = icon_x + 22.0;
        scene.text(
            text_x,
            rect.y + (rect.h - tm.line_height) * 0.5,
            text,
            fg,
            tm.size,
            tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((rect.x + rect.w - 10.0 - text_x).max(0.0)),
        );
    }
}

/// Draws both islands. They are the topmost layer: only the host draws here, in the built-in
/// colors that overrides never reach. While a security dialog is open only the host menu button
/// reacts.
pub fn render_host_islands(
    layout: &IslandLayout,
    controls: bool,
    now_ms: u64,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    scene: &mut SceneBuilder,
) {
    let island_h = theme.geometry().host_island_height;
    let ink = theme.default_color(mode, "ink");
    let ink2 = theme.default_color(mode, "ink-2");
    let ink3 = theme.default_color(mode, "ink-3");
    let accent = theme.default_color(mode, "accent");
    let accent_ink = theme.default_color(mode, "accent-ink");
    let warn = theme.default_color(mode, "warn");
    let sep = theme.default_color(mode, "sep-strong");
    let tm = island_text();
    for island in [layout.left, layout.right] {
        scene.glass(island, island_h * 0.5, GlassTier::Regular);
        let mut previous: Option<Rect> = None;
        for (item, rect) in layout
            .items
            .iter()
            .filter(|(_, rect)| island.contains(rect.x + 1.0, rect.y + 1.0))
        {
            let separated = matches!(
                item,
                IslandItem::Branch { .. }
                    | IslandItem::Running { .. }
                    | IslandItem::Reconnecting { .. }
            );
            if separated && let Some(prev) = previous {
                let sx = ((prev.x + prev.w + rect.x) * 0.5).round();
                scene.fill_rect(Rect::new(sx, rect.y + 6.0, 0.5, 16.0), sep, 0.0);
            }
            previous = Some(*rect);
            match item {
                IslandItem::Sidebar { open } | IslandItem::Inspector { open } => {
                    let sidebar = matches!(item, IslandItem::Sidebar { .. });
                    if *open {
                        scene.fill_rect(*rect, accent.faded(0.10), rect.h * 0.5);
                    }
                    let id = if sidebar {
                        IconId::Sidebar
                    } else {
                        IconId::Inspector
                    };
                    island_icon(scene, id, *rect, if *open { accent_ink } else { ink2 });
                    if controls {
                        let (hit_id, action) = if sidebar {
                            ("ring0:sidebar", "ring0:toggle_sidebar")
                        } else {
                            ("ring0:inspector", "ring0:toggle_inspector")
                        };
                        island_hit(scene, hit_id, *rect, action, "");
                    }
                }
                IslandItem::Title { text, placeholder } => {
                    scene.text(
                        rect.x + 6.0,
                        rect.y + (rect.h - tm.line_height) * 0.5,
                        text.clone(),
                        if *placeholder { ink3 } else { ink },
                        tm.size,
                        tm.line_height,
                        false,
                        FontWeight::Medium,
                        false,
                        Some((rect.w - 12.0).max(0.0)),
                    );
                }
                IslandItem::Branch { id, name } => {
                    island_pill(
                        scene,
                        *rect,
                        IconId::Branch,
                        &truncate_middle(name, 22),
                        None,
                        ink,
                        ink2,
                    );
                    if controls {
                        island_hit(scene, "ring0:branch", *rect, "ring0:branch_menu", id);
                    }
                }
                IslandItem::Running { branch_id, name } => {
                    scene.fill_rect(*rect, accent.faded(0.10), rect.h * 0.5);
                    let phase = (now_ms % 1000) as f32 * 0.36;
                    scene.spinner(rect.x + 15.0, rect.y + rect.h * 0.5, 6.0, accent, phase);
                    scene.text(
                        rect.x + 30.0,
                        rect.y + (rect.h - tm.line_height) * 0.5,
                        name.clone(),
                        accent_ink,
                        tm.size,
                        tm.line_height,
                        false,
                        FontWeight::Medium,
                        false,
                        Some((rect.w - 40.0).max(0.0)),
                    );
                    if controls {
                        island_hit(
                            scene,
                            "ring0:running",
                            *rect,
                            "ring0:jump_running_branch",
                            branch_id,
                        );
                    }
                }
                IslandItem::Reconnecting { retry_in_s } => {
                    island_pill(
                        scene,
                        *rect,
                        IconId::Clock,
                        &format!("Reconnecting in {retry_in_s} s"),
                        Some(warn.faded(0.16)),
                        warn,
                        warn,
                    );
                }
                IslandItem::Permissions {
                    mode: perm,
                    sandbox,
                    network,
                } => {
                    let full = *perm == PermissionMode::FullAccess;
                    let text = if layout.compact {
                        ""
                    } else {
                        permission_label(*perm, *sandbox)
                    };
                    let (fill, fg, icon_fg) = if full {
                        (Some(warn.faded(0.16)), warn, warn)
                    } else {
                        (None, ink, ink2)
                    };
                    let icon = if full {
                        IconId::Warning
                    } else {
                        IconId::Shield
                    };
                    let body = Rect::new(
                        rect.x,
                        rect.y,
                        rect.w
                            - if *network && !layout.compact {
                                20.0
                            } else {
                                0.0
                            },
                        rect.h,
                    );
                    if let Some(fill) = fill {
                        scene.fill_rect(*rect, fill, rect.h * 0.5);
                    }
                    island_pill(scene, body, icon, text, None, fg, icon_fg);
                    if *network && !layout.compact {
                        scene.icon(
                            IconId::Globe,
                            Rect::new(rect.x + rect.w - 24.0, rect.y + 7.0, 14.0, 14.0),
                            icon_fg,
                            ICON_STROKE,
                        );
                    }
                }
                IslandItem::SafeMode => {
                    let text = if layout.compact { "" } else { "Safe mode" };
                    island_pill(
                        scene,
                        *rect,
                        IconId::ShieldCheck,
                        text,
                        Some(warn.faded(0.16)),
                        warn,
                        warn,
                    );
                }
                IslandItem::Menu { open, issue } => {
                    if *open {
                        scene.fill_rect(*rect, ink.faded(0.09), rect.h * 0.5);
                    }
                    island_icon(scene, IconId::More, *rect, if *open { ink } else { ink2 });
                    if let Some(token) = issue {
                        let dot = Rect::new(rect.x + rect.w - 12.0, rect.y + 5.0, 7.0, 7.0);
                        scene.fill_rect(
                            dot.inset(-1.5, -1.5),
                            theme.default_color(mode, "paper"),
                            5.0,
                        );
                        scene.fill_rect(dot, theme.default_color(mode, token), 3.5);
                    }
                    island_hit(scene, "ring0:menu", *rect, "ring0:toggle_host_menu", "");
                }
            }
        }
    }
}

fn theme_diagnostics<'a>(
    rec: &'a PluginHealthRecord,
    theme: &'a ThemeTokenStore,
) -> impl Iterator<Item = &'a ThemeDiagnostic> {
    theme
        .diagnostics
        .iter()
        .filter(move |diag| diag.plugin_id == rec.plugin_id)
}

fn visible_health(rec: &PluginHealthRecord, theme: &ThemeTokenStore) -> PluginHealthState {
    if rec.state == PluginHealthState::Healthy && theme_diagnostics(rec, theme).next().is_some() {
        PluginHealthState::Degraded
    } else {
        rec.state
    }
}

/// Renders the host menu under the right island: Safe mode, Recovery and plugin health. While a
/// security dialog is open only the first two rows show, so the escape routes stay reachable.
#[allow(clippy::too_many_arguments)]
pub fn render_host_menu(
    state: &ClientState,
    anchor: Rect,
    with_plugins: bool,
    scroll_y: &mut f32,
    max_scroll_y: &mut f32,
    viewport_w: f32,
    viewport_h: f32,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) {
    let u = theme.geometry().space_unit;
    let sm = type_metrics(theme.geometry().text_base, TypeStep::Sm);
    let xs = type_metrics(theme.geometry().text_base, TypeStep::Xs);
    let base = type_metrics(theme.geometry().text_base, TypeStep::Base);
    let geom = theme.geometry();

    let pop_w = if with_plugins { 420.0_f32 } else { 276.0 }.min((viewport_w - 16.0).max(220.0));
    let px = (anchor.x + anchor.w - pop_w).clamp(8.0, (viewport_w - pop_w - 8.0).max(8.0));
    let py = HOST_SAFE_BOTTOM;
    let max_h = (viewport_h - py - 16.0).max(160.0);
    let rows_h = host_menu_header_height(state);

    if !with_plugins {
        let rect = Rect::new(px, py, pop_w, rows_h.min(max_h));
        scene.glass(rect, geom.radius_card, GlassTier::Thick);
        scene.push_hit(HitRegion {
            id: "host_menu:bg".to_owned(),
            rect,
            cursor: CursorKind::Default,
            action: "health_pop:noop".to_owned(),
            payload: String::new(),
        });
        render_menu_rows(state, rect, base, xs, theme, mode, measurer, scene);
        return;
    }
    let records = state.boundary.records();
    let isolated: Vec<&PluginHealthRecord> = records
        .iter()
        .copied()
        .filter(|r| !r.disabled && r.state == PluginHealthState::BreakerOpen)
        .collect();
    let rolled_back: Vec<&PluginHealthRecord> = records
        .iter()
        .copied()
        .filter(|r| !r.disabled && r.state == PluginHealthState::RolledBack)
        .collect();
    let degraded: Vec<&PluginHealthRecord> = records
        .iter()
        .copied()
        .filter(|r| !r.disabled && visible_health(r, theme) == PluginHealthState::Degraded)
        .collect();
    let needs_trust: Vec<&PluginHealthRecord> = records
        .iter()
        .copied()
        .filter(|r| !r.disabled && r.state == PluginHealthState::NeedsTrust)
        .collect();
    let healthy: Vec<&PluginHealthRecord> = records
        .iter()
        .copied()
        .filter(|r| !r.disabled && visible_health(r, theme) == PluginHealthState::Healthy)
        .collect();

    let disabled: Vec<_> = records.iter().copied().filter(|rec| rec.disabled).collect();
    let groups: [(&str, &[&PluginHealthRecord]); 5] = [
        ("ISOLATED", &isolated),
        ("ROLLED BACK", &rolled_back),
        ("DEGRADED", &degraded),
        ("NEEDS TRUST", &needs_trust),
        ("DISABLED", &disabled),
    ];
    let header_h = 28.0;
    let content_h = measure_popover_content_h(state, &groups, &healthy, theme, u);
    let pop_h = (rows_h + header_h + content_h + 2.0 * u).min(max_h);
    let rect = Rect::new(px, py, pop_w, pop_h);

    scene.glass(rect, geom.radius_card, GlassTier::Thick);
    scene.push_hit(HitRegion {
        id: "host_menu:bg".to_owned(),
        rect,
        cursor: CursorKind::Default,
        action: "health_pop:noop".to_owned(),
        payload: String::new(),
    });
    render_menu_rows(state, rect, base, xs, theme, mode, measurer, scene);

    // Group label: "Plugins" with the count of each state.
    let header_y = rect.y + rows_h;
    let mut hx = rect.x + 3.0 * u;
    scene.text(
        hx,
        header_y + 6.0,
        "Plugins",
        theme.color(mode, "ink-3"),
        xs.size,
        xs.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(64.0),
    );
    hx += measurer.measure_width("Plugins", xs.size, false) + 2.0 * u;

    for (cnt, lbl, tok) in [
        (isolated.len(), "isolated", "err"),
        (rolled_back.len(), "rolled back", "warn"),
        (degraded.len(), "degraded", "warn"),
        (needs_trust.len(), "need trust", "ink"),
        (healthy.len(), "healthy", "ok"),
    ] {
        if cnt == 0 {
            continue;
        }
        let chip = format!("{cnt} {lbl}");
        let cw = measurer.measure_width(&chip, xs.size, false);
        if hx + cw > rect.x + rect.w - 3.0 * u {
            break;
        }
        scene.text(
            hx,
            header_y + 6.0,
            chip,
            theme.color(mode, tok),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(cw + 4.0),
        );
        hx += cw + 2.0 * u;
    }

    let body_rect = Rect::new(
        rect.x,
        header_y + header_h,
        rect.w,
        (rect.y + rect.h - header_y - header_h).max(20.0),
    );
    *max_scroll_y = (content_h - body_rect.h).max(0.0);
    *scroll_y = scroll_y.clamp(0.0, *max_scroll_y);

    scene.push_clip(body_rect);
    let mut cy = body_rect.y - *scroll_y;

    if records.is_empty() {
        scene.text(
            rect.x + 3.0 * u,
            cy + 8.0,
            "No plugins registered.",
            theme.color(mode, "ink-3"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(pop_w - 6.0 * u),
        );
        scene.pop_clip();
        return;
    }

    for (label, list) in groups {
        if list.is_empty() {
            continue;
        }
        scene.text(
            rect.x + 3.0 * u,
            cy + 2.0 * u,
            label,
            theme.color(mode, "ink-3"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Semibold,
            false,
            Some(pop_w - 6.0 * u),
        );
        cy += 2.0 * u + xs.line_height + u;
        for rec in list {
            cy = render_popover_row(state, rec, rect.x, cy, rect.w, theme, mode, measurer, scene);
            scene.line(
                rect.x,
                cy,
                rect.x + rect.w,
                cy,
                theme.color(mode, "sep"),
                1.0,
            );
        }
    }

    if !healthy.is_empty() {
        let fold_icon = if state.popover_healthy_expanded {
            IconId::ChevDown
        } else {
            IconId::ChevRight
        };
        let fold_rect = Rect::new(rect.x, cy, rect.w, 28.0);
        scene.icon(
            fold_icon,
            Rect::new(rect.x + 3.0 * u, cy + 6.0, 16.0, 16.0),
            theme.color(mode, "ink-3"),
            ICON_STROKE,
        );
        scene.text(
            rect.x + 3.0 * u + 22.0,
            cy + 5.0,
            format!("{} healthy", healthy.len()),
            theme.color(mode, "ink-3"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(pop_w - 6.0 * u),
        );
        scene.push_hit(HitRegion {
            id: "health_pop:toggle_healthy".to_owned(),
            rect: fold_rect,
            cursor: CursorKind::Pointer,
            action: "health_pop:toggle_healthy".to_owned(),
            payload: String::new(),
        });
        cy += 28.0;
        if state.popover_healthy_expanded {
            for rec in &healthy {
                cy = render_popover_row(
                    state, rec, rect.x, cy, rect.w, theme, mode, measurer, scene,
                );
            }
        }
    }

    scene.pop_clip();
}

fn host_menu_header_height(state: &ClientState) -> f32 {
    let mut h = 4.0 + 2.0 * 32.0; // Safe mode + Open Recovery
    h += 8.0 + 28.0 + 28.0 + 4.0; // Separator + Theme + Glass
    h += 28.0; // Notify when away
    h += 8.0 + 24.0; // Separator + Health/Connection row
    if state.permissions.is_some() {
        h += 20.0;
    }
    if state.context.as_ref().and_then(|c| c.hard).is_some() {
        h += 20.0;
    }
    h += 6.0;
    if state.can_sign_out {
        h += 8.0 + 32.0;
    }
    h + 4.0
}

/// Host menu sections: Safe mode, Open Recovery, Theme/Glass, Health & read-only limits, Sign out.
#[allow(clippy::too_many_arguments)]
fn render_menu_rows(
    state: &ClientState,
    rect: Rect,
    tm: vf_gpui::text::TypeMetrics,
    xs: vf_gpui::text::TypeMetrics,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) {
    use crate::state::{ConnectionStatus, GlassPreference, ThemePreference};

    // The escape routes use the built-in colors, like the islands, so overrides never reach them.
    let geom = theme.geometry();
    let ink = theme.default_color(mode, "ink");
    let ink2 = theme.default_color(mode, "ink-2");
    let ink3 = theme.default_color(mode, "ink-3");
    let sep = theme.default_color(mode, "sep");
    let well = theme.default_color(mode, "well");
    let accent = theme.default_color(mode, "accent");
    let on_accent = theme.default_color(mode, "on-accent");

    let rows = [
        (
            IconId::ShieldCheck,
            "Safe mode",
            "ring0:toggle_safe_mode",
            "host_menu:safe_mode",
        ),
        (
            IconId::Lifebuoy,
            "Open Recovery",
            "ring0:open_recovery",
            "host_menu:recovery",
        ),
    ];
    let mut cy = rect.y + 4.0;
    for (idx, (icon, label, action, id)) in rows.into_iter().enumerate() {
        let row = Rect::new(rect.x + 4.0, cy, rect.w - 8.0, 32.0);
        scene.icon(
            icon,
            Rect::new(row.x + 10.0, row.y + 8.0, 16.0, 16.0),
            ink2,
            ICON_STROKE,
        );
        scene.text(
            row.x + 34.0,
            row.y + (row.h - tm.line_height) * 0.5,
            label,
            ink,
            tm.size,
            tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((row.w - 66.0).max(0.0)),
        );
        if idx == 0 && state.safe_mode {
            scene.icon(
                IconId::Check,
                Rect::new(row.x + row.w - 26.0, row.y + 8.0, 16.0, 16.0),
                theme.default_color(mode, "accent-ink"),
                ICON_STROKE,
            );
        }
        scene.push_hit(HitRegion {
            id: id.to_owned(),
            rect: row,
            cursor: CursorKind::Pointer,
            action: action.to_owned(),
            payload: String::new(),
        });
        cy += 32.0;
    }

    // Appearance: Theme & Glass
    scene.line(
        rect.x + 12.0,
        cy + 4.0,
        rect.x + rect.w - 12.0,
        cy + 4.0,
        sep,
        1.0,
    );
    cy += 8.0;

    // Theme row
    scene.text(
        rect.x + 14.0,
        cy + (28.0 - xs.line_height) * 0.5,
        "Theme",
        ink3,
        xs.size,
        xs.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(56.0),
    );
    let theme_choices = [
        (
            "System",
            "system",
            state.theme_preference == ThemePreference::System,
        ),
        (
            "Light",
            "light",
            state.theme_preference == ThemePreference::Light,
        ),
        (
            "Dark",
            "dark",
            state.theme_preference == ThemePreference::Dark,
        ),
    ];
    let mut tx = rect.x + rect.w - 12.0;
    for (lbl, payload, active) in theme_choices.into_iter().rev() {
        let pw = (measurer.measure_width(lbl, xs.size, false) + 14.0).max(42.0);
        tx -= pw;
        let pill = Rect::new(tx, cy + 4.0, pw, 20.0);
        let r = geom.capsule(pill.h);
        scene.fill_rect(pill, if active { accent } else { well }, r);
        let lw = measurer.measure_width(lbl, xs.size, false);
        scene.text(
            pill.x + ((pill.w - lw) * 0.5).max(4.0),
            pill.y + (pill.h - xs.line_height) * 0.5,
            lbl,
            if active { on_accent } else { ink },
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(pill.w - 4.0),
        );
        let hover_id = format!("host_menu:theme:{payload}");
        scene.set_hit_hover(&hover_id, if active { HitHoverStyle::Solid { radius: geom.capsule(pill.h) } } else { HitHoverStyle::Neutral { radius: geom.capsule(pill.h) } });
        scene.push_hit(HitRegion {
            id: hover_id,
            rect: pill,
            cursor: CursorKind::Pointer,
            action: "ring0:set_theme".to_owned(),
            payload: payload.to_owned(),
        });
        tx -= 4.0;
    }
    cy += 28.0;

    // Glass row
    scene.text(
        rect.x + 14.0,
        cy + (28.0 - xs.line_height) * 0.5,
        "Glass",
        ink3,
        xs.size,
        xs.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(56.0),
    );
    let glass_choices = [
        (
            "Auto",
            "auto",
            state.glass_preference == GlassPreference::Auto,
        ),
        (
            "Solid",
            "solid",
            state.glass_preference == GlassPreference::Solid,
        ),
    ];
    let mut gx = rect.x + rect.w - 12.0;
    for (lbl, payload, active) in glass_choices.into_iter().rev() {
        let pw = (measurer.measure_width(lbl, xs.size, false) + 16.0).max(46.0);
        gx -= pw;
        let pill = Rect::new(gx, cy + 4.0, pw, 20.0);
        let r = geom.capsule(pill.h);
        scene.fill_rect(pill, if active { accent } else { well }, r);
        let lw = measurer.measure_width(lbl, xs.size, false);
        scene.text(
            pill.x + ((pill.w - lw) * 0.5).max(4.0),
            pill.y + (pill.h - xs.line_height) * 0.5,
            lbl,
            if active { on_accent } else { ink },
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(pill.w - 4.0),
        );
        let hover_id = format!("host_menu:glass:{payload}");
        scene.set_hit_hover(&hover_id, if active { HitHoverStyle::Solid { radius: geom.capsule(pill.h) } } else { HitHoverStyle::Neutral { radius: geom.capsule(pill.h) } });
        scene.push_hit(HitRegion {
            id: hover_id,
            rect: pill,
            cursor: CursorKind::Pointer,
            action: "ring0:set_glass".to_owned(),
            payload: payload.to_owned(),
        });
        gx -= 4.0;
    }
    cy += 32.0;

    // Notify when away: off until turned on. The browser asks for permission the first time.
    let notify_row = Rect::new(rect.x + 4.0, cy, rect.w - 8.0, 28.0);
    scene.text(
        rect.x + 14.0,
        cy + (28.0 - xs.line_height) * 0.5,
        "Notify when away",
        ink3,
        xs.size,
        xs.line_height,
        false,
        FontWeight::Medium,
        false,
        Some((rect.w - 72.0).max(0.0)),
    );
    let on = state.notify_when_away;
    let toggle = Rect::new(rect.x + rect.w - 12.0 - 26.0, cy + 6.0, 26.0, 16.0);
    scene.fill_rect(toggle, if on { accent } else { well }, 8.0);
    let knob_x = if on { toggle.x + toggle.w - 14.0 } else { toggle.x + 2.0 };
    scene.fill_rect(
        Rect::new(knob_x, toggle.y + 2.0, 12.0, 12.0),
        if on { on_accent } else { ink3 },
        6.0,
    );
    scene.push_hit(HitRegion {
        id: "host_menu:notify_away".to_owned(),
        rect: notify_row,
        cursor: CursorKind::Pointer,
        action: "ring0:toggle_notify_away".to_owned(),
        payload: String::new(),
    });
    cy += 28.0;

    // Health & read-only host limits
    scene.line(
        rect.x + 12.0,
        cy + 4.0,
        rect.x + rect.w - 12.0,
        cy + 4.0,
        sep,
        1.0,
    );
    cy += 8.0;
    let (health_label, health_col, can_reconnect) = match &state.connection {
        ConnectionStatus::Connected => ("Connected", theme.default_color(mode, "ok"), false),
        ConnectionStatus::LoadingHistory => ("Loading…", ink3, false),
        ConnectionStatus::Reconnecting { .. } => {
            ("Reconnecting…", theme.default_color(mode, "warn"), true)
        }
        ConnectionStatus::LoadError { .. } => {
            ("Sign in required", theme.default_color(mode, "err"), true)
        }
    };
    scene.text(
        rect.x + 14.0,
        cy + (24.0 - xs.line_height) * 0.5,
        "Health",
        ink3,
        xs.size,
        xs.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(56.0),
    );
    let mut right_edge = rect.x + rect.w - 12.0;
    if can_reconnect {
        let rlbl = "Reconnect";
        let rw = (measurer.measure_width(rlbl, xs.size, false) + 12.0).max(60.0);
        let rrect = Rect::new(right_edge - rw, cy + 2.0, rw, 20.0);
        scene.fill_rect(rrect, well, geom.capsule(rrect.h));
        let lw = measurer.measure_width(rlbl, xs.size, false);
        scene.text(
            rrect.x + ((rrect.w - lw) * 0.5).max(4.0),
            rrect.y + (rrect.h - xs.line_height) * 0.5,
            rlbl,
            ink,
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(rrect.w - 4.0),
        );
        let hover_id = "host_menu:reconnect".to_owned();
        scene.set_hit_hover(&hover_id, HitHoverStyle::Neutral { radius: geom.capsule(rrect.h) });
        scene.push_hit(HitRegion {
            id: hover_id,
            rect: rrect,
            cursor: CursorKind::Pointer,
            action: "ring0:reconnect".to_owned(),
            payload: String::new(),
        });
        right_edge = rrect.x - 6.0;
    }
    let hw = measurer.measure_width(health_label, xs.size, false);
    scene.text(
        (right_edge - hw).max(rect.x + 74.0),
        cy + (24.0 - xs.line_height) * 0.5,
        health_label,
        health_col,
        xs.size,
        xs.line_height,
        false,
        FontWeight::Medium,
        false,
        Some((right_edge - rect.x - 74.0).max(20.0)),
    );
    cy += 24.0;

    if let Some(perms) = &state.permissions {
        let mode_lbl = match perms.mode {
            PermissionMode::Plan => "Plan",
            PermissionMode::Ask => "Ask",
            PermissionMode::FullAccess => "Full access",
        };
        let sandbox_lbl = match perms.sandbox {
            SandboxMode::ReadOnly => "Read-only",
            SandboxMode::WorkspaceWrite => "Workspace write",
            SandboxMode::DangerFullAccess => "Full access",
        };
        let summary = format!("{mode_lbl} · {sandbox_lbl}");
        scene.text(
            rect.x + 14.0,
            cy + (20.0 - xs.line_height) * 0.5,
            "Limits",
            ink3,
            xs.size,
            xs.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(56.0),
        );
        let sw = measurer.measure_width(&summary, xs.size, true);
        scene.text(
            (rect.x + rect.w - 12.0 - sw).max(rect.x + 74.0),
            cy + (20.0 - xs.line_height) * 0.5,
            summary,
            ink2,
            xs.size,
            xs.line_height,
            true,
            FontWeight::Regular,
            false,
            Some((rect.w - 86.0).max(20.0)),
        );
        cy += 20.0;
    }
    if let Some(hard) = state.context.as_ref().and_then(|c| c.hard) {
        let cap_txt = format!("{} hard cap", crate::composer::format_tokens(hard));
        scene.text(
            rect.x + 14.0,
            cy + (20.0 - xs.line_height) * 0.5,
            "Ceiling",
            ink3,
            xs.size,
            xs.line_height,
            false,
            FontWeight::Regular,
            false,
            Some(56.0),
        );
        let cw = measurer.measure_width(&cap_txt, xs.size, true);
        scene.text(
            (rect.x + rect.w - 12.0 - cw).max(rect.x + 74.0),
            cy + (20.0 - xs.line_height) * 0.5,
            cap_txt,
            ink2,
            xs.size,
            xs.line_height,
            true,
            FontWeight::Regular,
            false,
            Some((rect.w - 86.0).max(20.0)),
        );
        cy += 20.0;
    }
    cy += 6.0;

    // Sign out (only when can_sign_out is true; Revoke all stays on /recovery)
    if state.can_sign_out {
        scene.line(
            rect.x + 12.0,
            cy + 4.0,
            rect.x + rect.w - 12.0,
            cy + 4.0,
            sep,
            1.0,
        );
        cy += 8.0;
        let row = Rect::new(rect.x + 4.0, cy, rect.w - 8.0, 32.0);
        scene.icon(
            IconId::Logout,
            Rect::new(row.x + 10.0, row.y + 8.0, 16.0, 16.0),
            theme.default_color(mode, "err"),
            ICON_STROKE,
        );
        scene.text(
            row.x + 34.0,
            row.y + (row.h - tm.line_height) * 0.5,
            "Sign out",
            theme.default_color(mode, "err"),
            tm.size,
            tm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some((row.w - 48.0).max(0.0)),
        );
        scene.push_hit(HitRegion {
            id: "host_menu:sign_out".to_owned(),
            rect: row,
            cursor: CursorKind::Pointer,
            action: "ring0:sign_out".to_owned(),
            payload: String::new(),
        });
    }
}

fn measure_popover_content_h(
    state: &ClientState,
    groups: &[(&str, &[&PluginHealthRecord])],
    healthy: &[&PluginHealthRecord],
    theme: &ThemeTokenStore,
    u: f32,
) -> f32 {
    if groups.iter().all(|(_, list)| list.is_empty()) && healthy.is_empty() {
        return 40.0;
    }
    let mut h = 0.0_f32;
    for &(_, list) in groups {
        if list.is_empty() {
            continue;
        }
        h += 2.0 * u + 16.0 + u;
        for rec in list {
            h += popover_row_height(state, rec, theme);
        }
    }
    if !healthy.is_empty() {
        h += 28.0;
        if state.popover_healthy_expanded {
            for rec in healthy {
                h += popover_row_height(state, rec, theme);
            }
        }
    }
    h
}

fn has_manifest_diagnostic(rec: &PluginHealthRecord) -> bool {
    rec.last_diagnostic
        .as_ref()
        .is_some_and(|diag| diag.code == "invalid_manifest")
}

fn overflow_height(rec: &PluginHealthRecord) -> f32 {
    if has_manifest_diagnostic(rec) {
        54.0
    } else {
        76.0
    }
}

const THEME_DIAGNOSTIC_ROW_H: f32 = 22.0;

fn popover_row_height(
    state: &ClientState,
    rec: &PluginHealthRecord,
    theme: &ThemeTokenStore,
) -> f32 {
    let mut h = 28.0;
    h += THEME_DIAGNOSTIC_ROW_H * theme_diagnostics(rec, theme).count() as f32;
    if rec.reload_report.is_some() || rec.last_diagnostic.is_some() {
        h += 20.0;
    }
    h += 32.0;
    if state.popover_expanded_details.contains(&rec.plugin_id) {
        if rec.reload_report.is_some() {
            h += 64.0;
        } else if rec.last_diagnostic.is_some() {
            h += 44.0;
        }
    }
    if state.popover_overflow_plugin.as_deref() == Some(rec.plugin_id.as_str()) {
        h += overflow_height(rec);
    }
    h
}

#[allow(clippy::too_many_arguments)]
fn render_popover_row(
    state: &ClientState,
    rec: &PluginHealthRecord,
    x: f32,
    y: f32,
    w: f32,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) -> f32 {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs = type_metrics(geom.text_base, TypeStep::Xs);
    let pad_x = 3.0 * u;

    let (glyph, col, state_word) = if rec.disabled {
        (
            IconId::Pause,
            theme.color(mode, "ink-3"),
            "disabled".to_owned(),
        )
    } else {
        match visible_health(rec, theme) {
            PluginHealthState::BreakerOpen => (
                IconId::X,
                theme.color(mode, "err"),
                format!("isolated after {} failures", rec.strikes.max(3)),
            ),
            PluginHealthState::NeedsTrust => (
                IconId::Shield,
                theme.color(mode, "ink"),
                "read-only preview".to_owned(),
            ),
            PluginHealthState::RolledBack => (
                IconId::Warning,
                theme.color(mode, "warn"),
                "running last known good".to_owned(),
            ),
            PluginHealthState::Degraded => (
                IconId::Warning,
                theme.color(mode, "warn"),
                "degraded".to_owned(),
            ),
            PluginHealthState::Healthy => {
                (IconId::Check, theme.color(mode, "ok"), "healthy".to_owned())
            }
        }
    };

    scene.icon(
        glyph,
        Rect::new(x + pad_x, y + 6.0, 16.0, 16.0),
        col,
        ICON_STROKE,
    );
    let id_text = truncate_middle(&rec.plugin_id, 18);
    scene.text(
        x + pad_x + 24.0,
        y + 5.0,
        id_text.clone(),
        theme.color(mode, "ink"),
        sm.size,
        sm.line_height,
        false,
        FontWeight::Medium,
        false,
        Some(132.0),
    );
    let hash_x = x + pad_x + 160.0;
    scene.text(
        hash_x,
        y + 6.0,
        rec.short_hash(),
        theme.color(mode, "ink-3"),
        xs.size,
        xs.line_height,
        true,
        FontWeight::Regular,
        false,
        Some(64.0),
    );
    scene.text(
        hash_x + 68.0,
        y + 5.0,
        state_word,
        col,
        sm.size,
        sm.line_height,
        false,
        FontWeight::Regular,
        false,
        Some((w - pad_x - 234.0).max(60.0)),
    );

    let mut cy = y + 28.0;

    if let Some(report) = &rec.reload_report {
        let msg = format!(
            "Reload of {} failed at stage {} of 4 ({})",
            short7(&report.target_hash),
            report.failed_stage_index,
            report.failed_stage_name
        );
        scene.text(
            x + pad_x + 24.0,
            cy + 1.0,
            msg,
            theme.color(mode, "ink-3"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some((w - 2.0 * pad_x - 24.0).max(60.0)),
        );
        cy += 20.0;
    } else if let Some(diag) = &rec.last_diagnostic {
        let ptr = diag.pointer.as_deref().unwrap_or("");
        let span = rec.strike_span_s.map_or_else(String::new, |s| {
            format!("   {} times in {s} s", rec.strikes)
        });
        let line = if ptr.is_empty() {
            format!("{}  {}{span}", diag.stage, diag.code)
        } else {
            format!("{}  {} at {ptr}{span}", diag.stage, diag.code)
        };
        scene.text(
            x + pad_x + 24.0,
            cy + 1.0,
            line,
            theme.color(mode, "ink-3"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some((w - 2.0 * pad_x - 24.0).max(60.0)),
        );
        cy += 20.0;
    }

    for diag in theme_diagnostics(rec, theme) {
        let label = match diag.code.as_str() {
            "unknown_token" => "Unknown theme token",
            "token_locked" => "Theme token is locked",
            "invalid_color" => "Invalid theme color",
            "invalid_value" => "Invalid theme value",
            "contrast_clamped" => "Theme contrast adjusted",
            "geometry_clamped" => "Theme geometry adjusted",
            "alpha_clamped" => "Theme transparency adjusted",
            _ => "Theme override rejected",
        };
        scene.text(
            x + pad_x + 24.0,
            cy + 1.0,
            format!("{label} · {}", diag.token),
            theme.color(mode, "ink-3"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Regular,
            false,
            Some((w - 2.0 * pad_x - 24.0).max(60.0)),
        );
        cy += THEME_DIAGNOSTIC_ROW_H;
    }

    {
        let mut bx = x + w - pad_x;
        let payload_id = serde_json::json!({
            "plugin_id": rec.plugin_id,
            "content_hash": rec.content_hash,
        })
        .to_string();

        if rec.state == PluginHealthState::NeedsTrust && !rec.disabled {
            let btn_w = 96.0;
            bx -= btn_w;
            let brect = Rect::new(bx, cy + 4.0, btn_w, 24.0);
            scene.fill_rect(brect, theme.color(mode, "accent-fill"), geom.capsule(brect.h));
            scene.text(
                brect.x + 10.0,
                brect.y + 4.0,
                "Review trust",
                theme.color(mode, "on-accent"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                Some(btn_w - 8.0),
            );
            let hover_id = format!("health_pop:review_trust:{}", rec.plugin_id);
            scene.set_hit_hover(&hover_id, HitHoverStyle::Solid { radius: geom.capsule(brect.h) });
            scene.push_hit(HitRegion {
                id: hover_id,
                rect: brect,
                cursor: CursorKind::Pointer,
                action: "ring0:review_trust".to_owned(),
                payload: rec.plugin_id.clone(),
            });
            cy += 32.0;
        } else {
            let more_w = 28.0;
            bx -= more_w;
            let more_rect = Rect::new(bx, cy + 4.0, more_w, 24.0);
            scene.stroke_rect(
                more_rect,
                theme.color(mode, "sep"),
                1.0,
                geom.capsule(more_rect.h),
                false,
            );
            scene.icon(
                IconId::More,
                Rect::new(more_rect.x + 6.0, more_rect.y + 4.0, 16.0, 16.0),
                theme.color(mode, "ink"),
                ICON_STROKE,
            );
            let hover_id = format!("health_pop:more:{}", rec.plugin_id);
            scene.set_hit_hover(&hover_id, HitHoverStyle::Neutral { radius: geom.capsule(more_rect.h) });
            scene.push_hit(HitRegion {
                id: hover_id,
                rect: more_rect,
                cursor: CursorKind::Pointer,
                action: "health_pop:toggle_overflow".to_owned(),
                payload: rec.plugin_id.clone(),
            });
            bx -= 2.0 * u;

            let reload_w = 58.0;
            bx -= reload_w;
            let reload_rect = Rect::new(bx, cy + 4.0, reload_w, 24.0);
            scene.fill_rect(
                reload_rect,
                theme.color(mode, "well"),
                geom.capsule(reload_rect.h),
            );
            scene.text(
                reload_rect.x + 10.0,
                reload_rect.y + 4.0,
                "Reload",
                theme.color(mode, "ink"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Medium,
                false,
                None,
            );
            let hover_id = format!("health_pop:reload:{}", rec.plugin_id);
            scene.set_hit_hover(&hover_id, HitHoverStyle::Neutral { radius: geom.capsule(reload_rect.h) });
            scene.push_hit(HitRegion {
                id: hover_id,
                rect: reload_rect,
                cursor: CursorKind::Pointer,
                action: "ring0:reload_plugin".to_owned(),
                payload: payload_id.clone(),
            });
            bx -= 2.0 * u;

            if rec.state == PluginHealthState::BreakerOpen {
                let reset_w = 54.0;
                bx -= reset_w;
                let reset_rect = Rect::new(bx, cy + 4.0, reset_w, 24.0);
                scene.stroke_rect(
                    reset_rect,
                    theme.color(mode, "sep"),
                    1.0,
                    geom.capsule(reset_rect.h),
                    false,
                );
                scene.text(
                    reset_rect.x + 10.0,
                    reset_rect.y + 4.0,
                    "Reset",
                    theme.color(mode, "ink"),
                    xs.size,
                    xs.line_height,
                    false,
                    FontWeight::Medium,
                    false,
                    None,
                );
                let hover_id = format!("health_pop:reset:{}", rec.plugin_id);
                scene.set_hit_hover(&hover_id, HitHoverStyle::Neutral { radius: geom.capsule(reset_rect.h) });
                scene.push_hit(HitRegion {
                    id: hover_id,
                    rect: reset_rect,
                    cursor: CursorKind::Pointer,
                    action: "ring0:retry_plugin".to_owned(),
                    payload: payload_id,
                });
            } else if rec.reload_report.is_some() || rec.last_diagnostic.is_some() {
                let det_w = 60.0;
                bx -= det_w;
                let det_rect = Rect::new(bx, cy + 4.0, det_w, 24.0);
                scene.stroke_rect(
                    det_rect,
                    theme.color(mode, "sep"),
                    1.0,
                    geom.capsule(det_rect.h),
                    false,
                );
                scene.text(
                    det_rect.x + 10.0,
                    det_rect.y + 4.0,
                    "Details",
                    theme.color(mode, "ink"),
                    xs.size,
                    xs.line_height,
                    false,
                    FontWeight::Medium,
                    false,
                    None,
                );
                let hover_id = format!("health_pop:details:{}", rec.plugin_id);
                scene.set_hit_hover(&hover_id, HitHoverStyle::Neutral { radius: geom.capsule(det_rect.h) });
                scene.push_hit(HitRegion {
                    id: hover_id,
                    rect: det_rect,
                    cursor: CursorKind::Pointer,
                    action: "health_pop:toggle_details".to_owned(),
                    payload: rec.plugin_id.clone(),
                });
            }
            cy += 32.0;
        }
    }

    if state.popover_expanded_details.contains(&rec.plugin_id) {
        if let Some(report) = &rec.reload_report {
            cy = render_reload_stages_block(
                report,
                x + pad_x + 24.0,
                cy,
                w - 2.0 * pad_x - 24.0,
                theme,
                mode,
                measurer,
                scene,
            );
        } else if let Some(diag) = &rec.last_diagnostic {
            let box_rect = Rect::new(x + pad_x + 24.0, cy, w - 2.0 * pad_x - 24.0, 38.0);
            scene.fill_rect(box_rect, theme.color(mode, "well"), geom.radius_block);
            scene.text(
                box_rect.x + 8.0,
                box_rect.y + 4.0,
                truncate_middle(&format!("{}: {}", diag.code, diag.message), 52),
                theme.color(mode, "ink"),
                xs.size,
                xs.line_height,
                true,
                FontWeight::Regular,
                false,
                Some(box_rect.w - 16.0),
            );
            if let Some(ptr) = &diag.pointer {
                scene.text(
                    box_rect.x + 8.0,
                    box_rect.y + 20.0,
                    ptr,
                    theme.color(mode, "ink-3"),
                    xs.size,
                    xs.line_height,
                    true,
                    FontWeight::Regular,
                    false,
                    Some(box_rect.w - 16.0),
                );
            }
            cy += 44.0;
        }
    }

    if state.popover_overflow_plugin.as_deref() == Some(rec.plugin_id.as_str()) {
        let menu_w = 196.0;
        let height = overflow_height(rec);
        let menu_rect = Rect::new(x + w - pad_x - menu_w, cy, menu_w, height - 4.0);
        scene.fill_rect(
            menu_rect,
            theme.color(mode, "card-raised"),
            geom.radius_card,
        );
        scene.stroke_rect(
            menu_rect,
            theme.color(mode, "sep"),
            1.0,
            geom.radius_card,
            false,
        );
        let toggle = if rec.disabled {
            ("Enable for this session", "ring0:enable_plugin")
        } else {
            ("Disable for this session", "ring0:disable_plugin")
        };
        let items = [
            (!has_manifest_diagnostic(rec)).then_some(toggle),
            Some(("Copy diagnostics", "ring0:copy_plugin_diagnostics")),
            Some(("Copy plugin path", "ring0:copy_plugin_path")),
        ];
        for (idx, (lbl, act)) in items.into_iter().flatten().enumerate() {
            let row = Rect::new(
                menu_rect.x + 4.0,
                menu_rect.y + 4.0 + (idx as f32) * 22.0,
                menu_w - 8.0,
                22.0,
            );
            scene.text(
                row.x + 6.0,
                row.y + 3.0,
                lbl,
                theme.color(mode, "ink"),
                xs.size,
                xs.line_height,
                false,
                FontWeight::Regular,
                false,
                Some(row.w - 12.0),
            );
            scene.push_hit(HitRegion {
                id: format!("health_pop:ov:{}:{idx}", rec.plugin_id),
                rect: row,
                cursor: CursorKind::Pointer,
                action: act.to_owned(),
                payload: rec.plugin_id.clone(),
            });
        }
        cy += height;
    }

    cy
}

/// Renders the non-blocking `plugin_reload` failure or success strip at the top of `stage.main` (Section 8.4).
#[allow(clippy::too_many_arguments)]
pub fn render_reload_strip(
    state: &ClientState,
    bounds: Rect,
    now_ms: u64,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) -> f32 {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs = type_metrics(geom.text_base, TypeStep::Xs);

    let active_failures: Vec<(&PluginHealthRecord, &ReloadReport)> = state
        .boundary
        .records()
        .into_iter()
        .filter_map(|rec| {
            let report = rec.reload_report.as_ref()?;
            if rec.disabled
                || state
                    .reload_dismissed_hashes
                    .contains(&(rec.plugin_id.clone(), report.target_hash.clone()))
            {
                return None;
            }
            Some((rec, report))
        })
        .collect();

    if active_failures.is_empty() {
        if let Some((pid, new_hash, _)) = &state.reload_success {
            let strip = Rect::new(bounds.x, bounds.y, bounds.w, 32.0);
            scene.fill_rect(strip, theme.color(mode, "well"), 0.0);
            scene.fill_rect(
                Rect::new(strip.x, strip.y, 2.0, strip.h),
                theme.color(mode, "ok"),
                0.0,
            );
            scene.line(
                strip.x,
                strip.y + strip.h - 1.0,
                strip.x + strip.w,
                strip.y + strip.h - 1.0,
                theme.color(mode, "sep"),
                1.0,
            );
            scene.icon(
                IconId::CheckCircle,
                Rect::new(strip.x + 3.0 * u, strip.y + 8.0, 16.0, 16.0),
                theme.color(mode, "ok"),
                ICON_STROKE,
            );
            scene.text(
                strip.x + 3.0 * u + 22.0,
                strip.y + 7.0,
                format!("{pid} reloaded. Now running {}.", short7(new_hash)),
                theme.color(mode, "ok"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Medium,
                false,
                Some((strip.w - 6.0 * u).max(80.0)),
            );
            return 32.0;
        }
        return 0.0;
    }

    let strip = Rect::new(bounds.x, bounds.y, bounds.w, 32.0);
    scene.fill_rect(strip, theme.color(mode, "well"), 0.0);
    scene.fill_rect(
        Rect::new(strip.x, strip.y, 2.0, strip.h),
        theme.color(mode, "warn"),
        0.0,
    );

    let is_reloading = active_failures
        .iter()
        .any(|(rec, _)| state.reload_reloading.contains(&rec.plugin_id));

    // Right-side fixed buttons (never truncate).
    let mut rx = strip.x + strip.w - 3.0 * u;
    let close_w = 24.0;
    rx -= close_w;
    let close_rect = Rect::new(rx, strip.y + 4.0, close_w, 24.0);
    scene.icon(
        IconId::X,
        Rect::new(close_rect.x + 4.0, close_rect.y + 4.0, 16.0, 16.0),
        theme.color(mode, "ink-3"),
        ICON_STROKE,
    );
    if !is_reloading {
        scene.push_hit(HitRegion {
            id: "reload_strip:dismiss".to_owned(),
            rect: close_rect,
            cursor: CursorKind::Pointer,
            action: "reload:dismiss".to_owned(),
            payload: String::new(),
        });
    }
    rx -= u;

    let reload_w = if is_reloading { 86.0 } else { 58.0 };
    rx -= reload_w;
    let reload_rect = Rect::new(rx, strip.y + 4.0, reload_w, 24.0);
    scene.fill_rect(
        reload_rect,
        theme.color(mode, "well"),
        geom.capsule(reload_rect.h),
    );
    if is_reloading {
        let phase = ((now_ms / 16) % 360) as f32;
        scene.spinner(
            reload_rect.x + 12.0,
            reload_rect.y + 12.0,
            5.0,
            theme.color(mode, "ink"),
            phase,
        );
        scene.text(
            reload_rect.x + 22.0,
            reload_rect.y + 4.0,
            "Reloading",
            theme.color(mode, "ink-3"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            None,
        );
    } else {
        scene.text(
            reload_rect.x + 10.0,
            reload_rect.y + 4.0,
            "Reload",
            theme.color(mode, "ink"),
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            None,
        );
        let hover_id = "reload_strip:reload".to_owned();
        scene.set_hit_hover(&hover_id, HitHoverStyle::Neutral { radius: geom.capsule(reload_rect.h) });
        scene.push_hit(HitRegion {
            id: hover_id,
            rect: reload_rect,
            cursor: CursorKind::Pointer,
            action: "reload:rerun".to_owned(),
            payload: String::new(),
        });
    }
    rx -= u;

    let det_w = 58.0;
    rx -= det_w;
    let det_rect = Rect::new(rx, strip.y + 4.0, det_w, 24.0);
    scene.stroke_rect(
        det_rect,
        theme.color(mode, "sep"),
        1.0,
        geom.capsule(det_rect.h),
        false,
    );
    scene.text(
        det_rect.x + 10.0,
        det_rect.y + 4.0,
        "Details",
        theme.color(mode, "ink"),
        xs.size,
        xs.line_height,
        false,
        FontWeight::Medium,
        false,
        None,
    );
    let hover_id = "reload_strip:details".to_owned();
    scene.set_hit_hover(&hover_id, HitHoverStyle::Neutral { radius: geom.capsule(det_rect.h) });
    scene.push_hit(HitRegion {
        id: hover_id,
        rect: det_rect,
        cursor: CursorKind::Pointer,
        action: "reload:toggle_details".to_owned(),
        payload: String::new(),
    });

    scene.icon(
        IconId::Warning,
        Rect::new(strip.x + 3.0 * u, strip.y + 8.0, 16.0, 16.0),
        theme.color(mode, "warn"),
        ICON_STROKE,
    );
    let mut tx = strip.x + 3.0 * u + 22.0;
    let avail_text_w = (rx - tx - u).max(60.0);
    if let Some((rec, report)) = active_failures
        .first()
        .filter(|_| active_failures.len() == 1)
    {
        let lead = format!("{} reload failed", rec.plugin_id);
        let lead_w = measurer.measure_width(&lead, sm.size, false);
        scene.text(
            tx,
            strip.y + 7.0,
            lead,
            theme.color(mode, "warn"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(avail_text_w),
        );
        tx += lead_w;
        let rest_w = (rx - tx - u).max(0.0);
        if rest_w > 24.0 {
            let suffix = format!(
                " at stage {} of 4 ({}). Still running {}.",
                report.failed_stage_index,
                report.failed_stage_name,
                short7(&rec.content_hash)
            );
            let suffix_w = measurer.measure_width(&suffix, sm.size, false);
            // Who started the reload matters more than the rest of the sentence, so the note
            // keeps its room and the suffix ends in an ellipsis when the strip is narrow.
            let note = "started by the agent";
            let note_w = measurer.measure_width(note, xs.size, false);
            let note_room = if report.agent_initiated && rest_w >= note_w + 8.0 + 24.0 {
                note_w + 8.0
            } else {
                0.0
            };
            let suffix_room = rest_w - note_room;
            scene.text(
                tx,
                strip.y + 7.0,
                suffix,
                theme.color(mode, "ink"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some(suffix_room),
            );
            if note_room > 0.0 {
                scene.text(
                    tx + suffix_w.min(suffix_room) + 8.0,
                    strip.y + 8.0,
                    note,
                    theme.color(mode, "ink-3"),
                    xs.size,
                    xs.line_height,
                    false,
                    FontWeight::Regular,
                    false,
                    None,
                );
            }
        }
    } else {
        let lead = format!("{} plugin reloads failed.", active_failures.len());
        let lead_w = measurer.measure_width(&lead, sm.size, false);
        scene.text(
            tx,
            strip.y + 7.0,
            lead,
            theme.color(mode, "warn"),
            sm.size,
            sm.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(avail_text_w),
        );
        tx += lead_w;
        let rest_w = (rx - tx - u).max(0.0);
        if rest_w > 24.0 {
            scene.text(
                tx,
                strip.y + 7.0,
                " Still running the last good versions.",
                theme.color(mode, "ink"),
                sm.size,
                sm.line_height,
                false,
                FontWeight::Regular,
                false,
                Some(rest_w),
            );
        }
    }

    let mut total_h = 32.0;
    if state.reload_details_open {
        let mut dy = strip.y + 32.0;
        for (_, report) in &active_failures {
            let block_h = 64.0;
            let block_rect = Rect::new(bounds.x, dy, bounds.w, block_h);
            scene.fill_rect(block_rect, theme.color(mode, "well"), 0.0);
            scene.fill_rect(
                Rect::new(block_rect.x, block_rect.y, 2.0, block_rect.h),
                theme.color(mode, "warn"),
                0.0,
            );
            render_reload_stages_block(
                report,
                block_rect.x + 3.0 * u,
                dy + 4.0,
                (block_rect.w - 6.0 * u).max(100.0),
                theme,
                mode,
                measurer,
                scene,
            );
            dy += block_h;
            total_h += block_h;
        }
    }

    scene.line(
        bounds.x,
        bounds.y + total_h - 1.0,
        bounds.x + bounds.w,
        bounds.y + total_h - 1.0,
        theme.color(mode, "sep"),
        1.0,
    );
    total_h
}

#[allow(clippy::too_many_arguments)]
fn render_reload_stages_block(
    report: &ReloadReport,
    x: f32,
    y: f32,
    w: f32,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) -> f32 {
    let geom = theme.geometry();
    let xs = type_metrics(geom.text_base, TypeStep::Xs);
    let default_names = ["Validate", "Handshake", "Self test", "Swap"];
    let mut sx = x;
    let mut failed_diag: Option<(String, Option<String>)> = None;

    for (idx, default_name) in default_names.iter().enumerate() {
        let step = report.steps.get(idx);
        let name = step.map_or(*default_name, |s| s.name.as_str());
        let status = step.map_or_else(
            || {
                let stage_num = (idx + 1) as u8;
                if stage_num < report.failed_stage_index {
                    ReloadStageStatus::Passed
                } else if stage_num == report.failed_stage_index {
                    ReloadStageStatus::Failed
                } else {
                    ReloadStageStatus::NotReached
                }
            },
            |s| s.status,
        );
        let (glyph, col) = match status {
            ReloadStageStatus::Passed => ("(v)", theme.color(mode, "ok")),
            ReloadStageStatus::Failed => ("(x)", theme.color(mode, "err")),
            ReloadStageStatus::NotReached => ("(.)", theme.color(mode, "ink-3")),
        };
        if status == ReloadStageStatus::Failed
            && let Some(s) = step
        {
            let msg = s
                .message
                .clone()
                .or_else(|| s.code.clone())
                .unwrap_or_else(|| "stage failed".to_owned());
            failed_diag = Some((msg, s.pointer.clone()));
        }
        let lbl = format!("{glyph} {name}");
        let lw = measurer.measure_width(&lbl, xs.size, false) + 12.0;
        scene.text(
            sx,
            y + 2.0,
            lbl,
            col,
            xs.size,
            xs.line_height,
            false,
            FontWeight::Medium,
            false,
            Some(lw),
        );
        sx += lw;
    }

    if let Some((msg, ptr)) = failed_diag {
        let diag_rect = Rect::new(x, y + 22.0, w, 34.0);
        scene.fill_rect(diag_rect, theme.color(mode, "well"), geom.radius_block);
        let txt = if let Some(p) = ptr {
            format!("{msg}  {p}")
        } else {
            msg
        };
        scene.text(
            diag_rect.x + 8.0,
            diag_rect.y + 8.0,
            truncate_middle(&txt, 72),
            theme.color(mode, "ink"),
            xs.size,
            xs.line_height,
            true,
            FontWeight::Regular,
            false,
            Some((diag_rect.w - 16.0).max(40.0)),
        );
    }

    y + 64.0
}

fn short7(hash: &str) -> &str {
    let len = hash.len().min(7);
    hash.get(..len).unwrap_or(hash)
}
