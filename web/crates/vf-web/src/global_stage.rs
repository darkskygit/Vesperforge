use std::collections::BTreeSet;

use crate::tokens::HAIRLINE;
use crate::topbar::SEARCH_ICON;
use serde::{Deserialize, Serialize};
use vf_gpui::{
    boundary::PluginHealthState,
    layout::{InlineRow, Rect},
    scene::{FontWeight, IconId, LayerId, SceneBuilder, TextAlign},
    text::TextMeasurer,
};
use vf_harness_proto::{events::ServiceHealthView, ext::Origin};

use crate::{
    app::VfWebApp,
    state::{ClientState, PluginRegistration, ThemePreference},
    tokens::{
        PHONE_BREAKPOINT, PROSE_MAX_W, Palette2026, RectExt, TypeRole, pointer_size, truncate_end,
    },
    ui::{
        self, ButtonHit, ButtonKind, ButtonLeading, ButtonSpec, Keycaps,
        status::{STATUS_DOT_W, StatusDot, status_dot},
        surface::Plates,
    },
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GlobalRoute {
    Settings {
        tab: SettingsTab,
    },
    Page {
        plugin: String,
        view: String,
        param: Option<String>,
    },
}

impl GlobalRoute {
    pub(crate) fn from_target(target: &str) -> Option<Self> {
        let (plugin, view) = target.split_once('/')?;
        if plugin.is_empty() {
            let tab = match view {
                "general" => SettingsTab::General,
                "plugins" => SettingsTab::Plugins,
                _ => return None,
            };
            return Some(Self::Settings { tab });
        }
        Some(Self::Page {
            plugin: plugin.into(),
            view: view.into(),
            param: None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SettingsTab {
    General,
    Plugins,
}

#[derive(Default)]
pub(crate) struct GlobalStage {
    pub route: Option<GlobalRoute>,
    /// The conversation the person opened this page from. Closing the page returns to it.
    pub origin: Option<String>,
    /// Images a page action sends to the conversation that opens for them.
    pub pending_compose: Option<Vec<crate::composer::DraftAttachment>>,
    /// Plugins whose task ended while another page or conversation was open.
    pub unread_plugin_done: BTreeSet<String>,
    pub catalog_loaded: bool,
    pub parent_view: Option<String>,
    pub scroll: f32,
    pub max_scroll: f32,
    pub more: bool,
    pub more_scroll: f32,
}

fn plugin_health(
    state: &ClientState,
    plugin: &PluginRegistration,
) -> (Option<StatusDot>, &'static str) {
    if state.safe_mode {
        return (None, "Off in Safe mode");
    }
    if plugin.disabled {
        return (None, "Disabled");
    }
    let record = state
        .boundary
        .record(&plugin.plugin_id, &plugin.content_hash);
    match record.map(|r| r.state) {
        Some(PluginHealthState::BreakerOpen) => (Some(StatusDot::Failed), "Isolated"),
        Some(PluginHealthState::NeedsTrust) => (Some(StatusDot::Attention), "Needs trust"),
        Some(PluginHealthState::Degraded) => (Some(StatusDot::Attention), "Degraded"),
        Some(PluginHealthState::RolledBack) => (Some(StatusDot::Attention), "Rolled back"),
        _ => (None, "Healthy"),
    }
}

/// The dot, tip and progress of a plugin's global tasks. A task that ended out of sight keeps a dot
/// until its page opens.
fn task_status(state: &ClientState, global: &GlobalStage, plugin: &str, now_ms: u64) -> (Option<StatusDot>, &'static str, String) {
    let tasks: Vec<_> = state.global_tasks(plugin).collect();
    let Some(running) = tasks.iter().find(|task| task["total"].is_u64()).or(tasks.first()) else {
        return (global.unread_plugin_done.contains(plugin).then_some(StatusDot::Attention), "Finished", String::new());
    };
    let progress = match (running["completed"].as_u64(), running["total"].as_u64()) {
        (Some(done), Some(total)) => format!("{done}/{total}"),
        _ if tasks.len() > 1 => format!("{} queued", tasks.len() - 1),
        _ => String::new(),
    };
    (Some(StatusDot::Busy((now_ms % 1000) as f32 * 0.36)), "Running", progress)
}

pub(crate) fn rail_plugins(state: &ClientState) -> Vec<&PluginRegistration> {
    let mut plugins: Vec<_> = state
        .global_plugins()
        .filter(|plugin| root_view(plugin).is_some())
        .collect();
    plugins.sort_by_cached_key(|plugin| (plugin.title().to_lowercase(), &plugin.plugin_id));
    plugins
}

fn root_view(plugin: &PluginRegistration) -> Option<&str> {
    plugin
        .views
        .iter()
        .find(|view| view.param.is_none())
        .map(|view| view.id.as_str())
}

pub(crate) fn rail_height(count: usize, touch: bool) -> f32 {
    1.0 + (count.min(4) + 1) as f32 * pointer_size(32.0, touch)
}

fn rail_split<'a>(
    plugins: &[&'a PluginRegistration],
    route: Option<&GlobalRoute>,
) -> (Vec<&'a PluginRegistration>, Vec<&'a PluginRegistration>) {
    if plugins.len() <= 4 {
        return (plugins.to_vec(), Vec::new());
    }
    let mut ordered = plugins.to_vec();
    if let Some(GlobalRoute::Page { plugin, .. }) = route
        && let Some(index) = ordered.iter().position(|entry| entry.plugin_id == *plugin)
        && index > 2
    {
        let active = ordered.remove(index);
        ordered.insert(2, active);
    }
    let hidden = ordered.split_off(3);
    (ordered, hidden)
}

pub(crate) fn render_rail(
    state: &ClientState,
    global: &GlobalStage,
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    bounds: Rect,
    plugins: &[&PluginRegistration],
    touch: bool,
    now_ms: u64,
    plates: &mut Plates,
) -> Option<(Rect, f32)> {
    let route = global.route.as_ref();
    let (visible, hidden) = rail_split(plugins, route);
    let row_h = pointer_size(32.0, touch);
    let top = bounds.bottom() - rail_height(plugins.len(), touch);
    scene.line(
        bounds.x,
        top + 0.5,
        bounds.right() - 1.0,
        top + 0.5,
        pal.line,
        HAIRLINE,
    );
    let mut row = Rect::new(bounds.x + 6.0, top + 1.0, bounds.w - 12.0, row_h);
    let safe_note_fits = state.safe_mode && plugins.iter().all(|entry| {
        measure.measure_width(entry.title(), TypeRole::Ui.metrics().size, false, FontWeight::Regular)
            + measure.measure_width("Off in Safe mode", TypeRole::Meta.metrics().size, false, FontWeight::Regular)
            + 48.0 <= row.w
    });
    let plugin_row = |scene: &mut SceneBuilder, row: Rect, entry: &PluginRegistration| {
        let selected =
            matches!(route, Some(GlobalRoute::Page { plugin, .. }) if plugin == &entry.plugin_id);
        let (mut status, mut health) = plugin_health(state, entry);
        let disabled = state.safe_mode || entry.disabled;
        let mut value = if safe_note_fits { health.to_owned() } else { String::new() };
        if status.is_none() && !disabled {
            let (task, tip, progress) = task_status(state, global, &entry.plugin_id, now_ms);
            if task.is_some() { (status, health, value) = (task, tip, progress); }
        }
        rail_row(
            scene,
            pal,
            measure,
            row,
            IconId::Plugins,
            entry.title(),
            status,
            &value,
            selected,
            disabled,
            ButtonHit {
                id: disabled.then_some(entry.plugin_id.as_str()),
                ..ButtonHit::new(
                    if disabled { "" } else { "global:plugin" },
                    &entry.plugin_id,
                )
                .tip(health, None)
            },
        );
    };
    for entry in visible {
        plugin_row(scene, row, entry);
        row.y += row_h;
    }
    if !hidden.is_empty() {
        let mut dots = hidden.iter().filter(|entry| !state.safe_mode && !entry.disabled)
            .filter_map(|entry| task_status(state, global, &entry.plugin_id, now_ms).0).collect::<Vec<_>>();
        dots.sort_by_key(|dot| !matches!(dot, StatusDot::Busy(_)));
        rail_row(
            scene,
            pal,
            measure,
            row,
            IconId::More,
            "More",
            dots.first().copied(),
            &hidden.len().to_string(),
            global.more,
            false,
            ButtonHit::new("global:more", ""),
        );
        row.y += row_h;
    }
    rail_row(
        scene,
        pal,
        measure,
        row,
        IconId::Sliders,
        "Settings",
        None,
        "",
        matches!(route, Some(GlobalRoute::Settings { .. })),
        false,
        ButtonHit::new("global:settings", ""),
    );
    if !global.more || hidden.is_empty() {
        return None;
    }

    let content_h = hidden.len() as f32 * row_h + 8.0;
    let bottom = top - 8.0;
    let h = content_h.min((bottom - bounds.y - 8.0).max(row_h + 8.0));
    let menu = Rect::new(row.x, bottom - h, row.w, h);
    let max = content_h - h;
    let prev = scene.layer();
    scene.set_layer(LayerId::Overlay);
    let depth = plates.float_depth(menu);
    ui::surface::float(
        scene,
        pal,
        menu,
        ui::surface::FloatKind::Menu,
        depth,
        plates,
    );
    ui::block_hits(scene, menu, "global:more_body");
    scene.push_clip(menu);
    for (i, entry) in hidden.into_iter().enumerate() {
        plugin_row(
            scene,
            Rect::new(
                menu.x + 4.0,
                menu.y + 4.0 + i as f32 * row_h - global.more_scroll.min(max),
                menu.w - 8.0,
                row_h,
            ),
            entry,
        );
    }
    scene.pop_clip();
    scene.set_layer(prev);
    Some((menu, max))
}

#[allow(clippy::too_many_arguments)]
fn rail_row(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    row: Rect,
    icon: IconId,
    title: &str,
    dot: Option<StatusDot>,
    value: &str,
    selected: bool,
    inactive: bool,
    button: ButtonHit<'_>,
) {
    ui::row::list_row(
        scene,
        pal,
        measure,
        row,
        button,
        ui::row::ListRow {
            origin: "",
            title_tip: None,
            title,
            leading: Some(ui::row::RowLeading::Icon(icon)),
            subtitle: "",
            progress: None,
            progress_text: "",
            inactive,
            control_w: 0.0,
            mark: 0.0,
            more_h: 0.0,
            external: false,
            detail: None,
            process_count: None,
            value,
            value_tm: TypeRole::Meta.metrics(),
            status: dot,
            trailing: None,
            selected,
            hovered: false,
            emphasis: selected,
        },
    );
}

pub(crate) fn topbar(
    app: &VfWebApp,
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    bar: Rect,
    route: &GlobalRoute,
    touch: bool,
    keys: Keycaps,
) -> (Rect, Option<ui::tabs::Overflow>) {
    use ui::tabs::PageTab;
    let phone = scene.viewport_width() < PHONE_BREAKPOINT;
    let button_w = pointer_size(28.0, touch);
    let cy = bar.y + bar.h * 0.5;
    let sidebar = Rect::new(
        bar.x + if phone { 0.0 } else { 6.0 },
        cy - button_w * 0.5,
        button_w,
        button_w,
    );
    let menu = crate::topbar::host_menu_button(scene.viewport_width(), touch);
    ui::surface::bar_backdrop(scene, pal, bar);
    ui::icon_button(
        scene,
        pal,
        sidebar,
        ButtonKind::Ghost.style(),
        IconId::Sidebar,
        ButtonHit {
            target: Some(sidebar),
            ..ButtonHit::new("topbar:sidebar", "")
        },
        ("Toggle sidebar", None),
    );
    crate::topbar::draw_host_menu_button(scene, pal, menu, &app.state);

    let mut tabs = Vec::new();
    let (title, active) =
        match route {
            GlobalRoute::Settings { tab } => {
                for (view, title) in [("general", "General"), ("plugins", "Plugins")] {
                    tabs.push(PageTab {
                        plugin: "",
                        plugin_title: "Settings",
                        view,
                        title,
                    });
                }
                ("Settings", Some(usize::from(*tab == SettingsTab::Plugins)))
            }
            GlobalRoute::Page {
                plugin,
                view,
                param,
            } => {
                let entry = app
                    .state
                    .global_plugins()
                    .find(|entry| &entry.plugin_id == plugin);
                let title = entry.map_or(plugin.as_str(), PluginRegistration::title);
                if let Some(entry) = entry {
                    tabs.extend(entry.views.iter().filter(|v| v.param.is_none()).map(|v| {
                        PageTab {
                            plugin,
                            plugin_title: title,
                            view: &v.id,
                            title: &v.title,
                        }
                    }));
                }
                let active = if param.is_some() {
                    app.global
                        .parent_view
                        .as_deref()
                        .or_else(|| tabs.first().map(|tab| tab.view))
                } else {
                    Some(view.as_str())
                };
                (title, tabs.iter().position(|tab| Some(tab.view) == active))
            }
        };
    let tm = TypeRole::Ui.metrics();
    let x = sidebar.right() + 6.0;
    let chord = keys.chord("Mod+K");
    let meta = TypeRole::mono_meta();
    let chord_w = measure.measure_width(&chord, meta.size, true, FontWeight::Regular);
    let search_content = |keycap: bool| if keycap { SEARCH_ICON + SEARCH_GAP + chord_w } else { SEARCH_ICON };
    let search_w = |keycap: bool| if keycap { search_content(true) + 2.0 * SEARCH_PAD } else { button_w };
    let safe_style = ui::BadgeStyle::new(pal.amber, TypeRole::Ui.metrics()).fill(pal.amber_bg).icon(IconId::Shield)
        .weight(FontWeight::Medium);
    let safe_text = if phone { "" } else { "Safe mode" };
    let safe_w = if phone { 28.0 } else { ui::badge_width(measure, safe_text, safe_style) };
    // The right edge of the title and tabs once the search button, with or without its keycap, and the badge take theirs.
    let right_of = |keycap: bool| {
        let mut right = menu.x - 4.0;
        if !phone {
            right -= search_w(keycap) + 4.0;
        }
        if app.state.safe_mode {
            right -= safe_w + 8.0;
        }
        right
    };
    let title_room = |right: f32| (right
        - x
        - if !phone && !tabs.is_empty() {
            button_w + 16.0
        } else {
            0.0
        })
    .clamp(0.0, if phone { 290.0 } else { 250.0 });
    // The title is drawn medium and cut to its room by medium widths, so its slot never passes that room.
    let tab_left = |title: &str, room: f32| x + measure.measure_width(title, tm.size, false, FontWeight::Medium).min(room) + 16.0;
    // The bar drops the search keycap before it moves a tab into the overflow menu.
    let keycap = !phone && !keys.hide_shortcuts && !touch && (tabs.is_empty() || {
        let right = right_of(true);
        let room = title_room(right);
        let clipped = truncate_end(measure, title, tm.size, false, FontWeight::Medium, room);
        ui::tabs::fit_count(right - tab_left(&clipped, room), tabs.len(), tabs.len(), touch) == tabs.len()
    });
    let mut right = menu.x - 4.0;
    if !phone {
        let content = search_content(keycap);
        let search = Rect::new(right - search_w(keycap), cy - button_w * 0.5, search_w(keycap), button_w);
        let face = ButtonSpec::new(ButtonKind::Ghost.style(), "").render(scene, pal, measure, search,
            Some(ButtonHit { target: Some(search), ..ButtonHit::new("topbar:cmdk", "").tip("Search", Some(&chord)) }));
        let mut row = InlineRow::centered(face, content, SEARCH_GAP);
        crate::topbar::draw_search_icon(scene, row.take_left(SEARCH_ICON).centered(SEARCH_ICON, SEARCH_ICON), pal.fg2);
        if keycap {
            ui::label_in(scene, row.take_left(chord_w), &chord, pal.fg3, meta, FontWeight::Regular, TextAlign::Left);
        }
        right = search.x - 4.0;
    }
    if app.state.safe_mode {
        ui::badge(scene, measure, Rect::new(right - safe_w, cy - ui::chip::CHIP_H * 0.5, safe_w, ui::chip::CHIP_H), safe_text, safe_style);
        right -= safe_w + 8.0;
    }
    let title_room = title_room(right);
    let clipped = truncate_end(measure, title, tm.size, false, FontWeight::Medium, title_room);
    ui::label_in(scene, Rect::new(x, bar.y, title_room, bar.h), &clipped, pal.fg1, tm, FontWeight::Medium, TextAlign::Left);
    let tab_head = if phone && !tabs.is_empty() {
        let rect = Rect::new(bar.x, bar.bottom(), bar.w, 44.0);
        ui::surface::bar_backdrop(scene, pal, rect);
        rect
    } else {
        bar
    };
    let tab_x = if phone { bar.x + 12.0 } else { tab_left(&clipped, title_room) };
    let tab_right = if phone { bar.right() - 12.0 } else { right };
    let overflow = ui::tabs::page_tabs(
        scene,
        pal,
        measure,
        tab_head,
        tab_x,
        tab_right,
        &tabs,
        active,
        app.plugin_views.overflow,
        tabs.len(),
        touch,
        "global:tab",
    );
    scene.line(
        bar.x,
        tab_head.bottom() - 0.5,
        bar.right(),
        tab_head.bottom() - 0.5,
        pal.line,
        HAIRLINE,
    );
    (
        Rect {
            h: tab_head.bottom() - bar.y,
            ..bar
        },
        overflow,
    )
}

pub(crate) fn render_body(
    app: &mut VfWebApp,
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    plates: &mut Plates,
    mut body: Rect,
    touch: bool,
) {
    let measure = crate::browser_measure::LiveMeasurer::new(&app.measurer);
    let origin = app.global_origin();
    if let Some(uid) = origin
        && !matches!(app.global.route, Some(GlobalRoute::Page { param: Some(_), .. }))
    {
        let row = Rect {
            h: pointer_size(32.0, touch),
            ..body
        };
        let face = Rect::new(row.x + 6.0, row.y, row.w - 12.0, row.h);
        return_button(app, scene, pal, &measure, face, uid, IconId::ChevLeft);
        divider(scene, pal, row);
        body.y += row.h;
        body.h = (body.h - row.h).max(0.0);
    }
    let Some(route) = &app.global.route else {
        return;
    };
    let (scroll, max) = match route {
        GlobalRoute::Settings { tab } => {
            let w = (body.w - 32.0).min(PROSE_MAX_W);
            let column = Rect::new(body.x + (body.w - w) * 0.5, body.y, w, body.h);
            scene.push_clip(body);
            let draw = |scene: &mut SceneBuilder, scroll| match tab {
                SettingsTab::General => general(app, scene, pal, &measure, column, scroll, touch),
                SettingsTab::Plugins => plugins(app, scene, pal, &measure, column, scroll, touch),
            };
            let checkpoint = scene.checkpoint();
            let old = app.global.scroll;
            let max = (draw(scene, old) + old - body.bottom()).max(0.0);
            if old > max {
                scene.rollback(checkpoint);
                draw(scene, max);
            }
            scene.pop_clip();
            (old.min(max), max)
        }
        GlobalRoute::Page {
            plugin,
            view,
            param,
        } => {
            let entry = app
                .state
                .global_plugins()
                .find(|entry| &entry.plugin_id == plugin);
            let current = entry.and_then(|entry| {
                entry
                    .views
                    .iter()
                    .find(|v| &v.id == view && v.param.is_some() == param.is_some())
            });
            let Some((entry, current)) = entry
                .zip(current)
                .filter(|(entry, _)| app.state.plugin_enabled(&entry.plugin_id))
            else {
                let label = if current.is_none() {
                    "Plugin page unavailable"
                } else {
                    entry.map_or("Plugin page unavailable", |p| {
                        plugin_health(&app.state, p).1
                    })
                };
                ui::row::section_header(
                    scene,
                    pal,
                    Rect::new(body.x + 16.0, body.y + 16.0, body.w - 32.0, 28.0),
                    label,
                );
                return;
            };
            if param.is_some() {
                let doc =
                    crate::view_renderer::document(&app.state, plugin, current, param.as_deref());
                let title = current.resolved_title(&vf_harness_proto::expr::EvalContext {
                    doc: &doc,
                    local: &serde_json::Value::Null,
                    item: None,
                });
                let mut tabs = entry.views.iter().filter(|view| view.param.is_none());
                let parent = match &app.global.parent_view {
                    Some(id) => tabs.find(|view| &view.id == id),
                    None => tabs.next(),
                };
                let h = pointer_size(32.0, touch);
                let back = Rect::new(body.x + 6.0, body.y, pointer_size(28.0, touch), h);
                ui::icon_button(scene, pal, back, ButtonKind::Ghost.style(), IconId::ChevLeft,
                    ButtonHit { target: Some(back), ..ButtonHit::new("global:back", plugin) },
                    ("Back to plugin page", None));
                let mut right = body.right() - 12.0;
                if let Some(uid) = origin {
                    let title = app.current_title_string();
                    let w = (return_spec(pal, IconId::Chat, &title).width(&measure) + RETURN_DOT).min(body.w * 0.40);
                    return_button(app, scene, pal, &measure, Rect::new(right - w, body.y, w, h), uid, IconId::Chat);
                    right -= w + 8.0;
                }
                let x = back.right() + 4.0;
                ui::row::breadcrumb(scene, pal, &measure, Rect::new(x, body.y, (right - x).max(0.0), h),
                    parent.map(|view| view.title.as_str()), &title);
                body.y += h;
                body.h = (body.h - h).max(0.0);
            }
            let mut service = app
                .state
                .boundary
                .record(plugin, &entry.content_hash)
                .and_then(|r| r.service_health.clone());
            if app.plugin_views.loading(plugin) && service == Some(ServiceHealthView::Stopped) {
                service = Some(ServiceHealthView::Starting);
            }
            let page = crate::view_renderer::Page {
                state: &app.state,
                interaction: &app.page_interaction,
                plugin,
                view: current,
                param: param.as_deref(),
                offline: app.state.connection.is_offline(),
                offline_since_ms: app.plugin_offline_since_ms,
                local_ms: app.local_clock_ms,
                service,
                stage: true,
                obscured: app.has_modal_overlay(),
                coarse: app.modality.coarse_pointer,
                now_ms: if app.reduced_motion { 0 } else { app.now_ms },
                anchor: None,
                busy_action: app.plugin_views.pending.as_ref().map(|(call, _)| (call.instance.as_str(), call.action.as_str())),
                run_action: None,
                stop_target: None,
                global: true,
                invokes_available: app.global.catalog_loaded,
                compose_new_session: app.global_origin().is_some(),
            };
            let mut frame = crate::view_renderer::PageFrame::default();
            let settled = page.render_settled(scene, pal, &measure, body, app.global.scroll, plates, &mut frame, app);
            app.page_frame = frame;
            settled
        }
    };
    app.global.scroll = scroll;
    app.global.max_scroll = max;
    app.register_scroll(
        "global_stage",
        body,
        vf_gpui::scroll::ScrollAxes::Vertical,
        app.global.scroll,
        max,
        false,
    );
}

fn return_button(
    app: &VfWebApp,
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    face: Rect,
    uid: &str,
    icon: IconId,
) {
    let title = app.current_title_string();
    let status = app
        .sessions
        .row(uid)
        .map(|session| app.sessions.row_end(session, Some(uid)));
    use crate::app::sessions::RowEnd;
    let phase = if app.reduced_motion {
        0.0
    } else {
        (app.now_ms % 900) as f32 * 0.4
    };
    let (dot, tip) = if app.state.active_question().is_some()
        || app.state.has_pending_approval()
        || status == Some(RowEnd::AsksYou)
    {
        (Some(StatusDot::Attention), "Waiting")
    } else if app.run_busy() || status == Some(RowEnd::Running) {
        (Some(StatusDot::Busy(phase)), "Running")
    } else if status == Some(RowEnd::Failed) {
        (Some(StatusDot::Failed), "Failed")
    } else {
        (None, "Return to session")
    };
    let base = return_spec(pal, icon, "");
    let tm = TypeRole::Ui.metrics();
    let available = (face.w - base.width(measure) - LABEL_GAP - RETURN_DOT).max(0.0);
    let title = truncate_end(measure, &title, tm.size, false, FontWeight::Regular, available);
    let spec = ButtonSpec { text: &title, ..base };
    let face = spec.render(scene, pal, measure, face,
        Some(ButtonHit { target: Some(face), ..ButtonHit::new("global:return", "").tip(tip, None) }));
    if let Some(dot) = dot {
        // The dot follows the label: the label ends one side pad before the natural width.
        let label_end = face.x + spec.width(measure) - BUTTON_PAD;
        status_dot(scene, pal, label_end + RETURN_DOT - STATUS_DOT_W, face.center_y(), dot);
    }
}

/// The return button: an icon and the session title, left aligned.
fn return_spec<'a>(pal: &Palette2026, icon: IconId, title: &'a str) -> ButtonSpec<'a> {
    ButtonSpec::new(ButtonKind::Ghost.style(), title).ink(pal.fg1)
        .leading(ButtonLeading::Icon { id: icon, color: Some(pal.fg2), size: 16.0 }).spread()
}

/// Side padding and part gap of a regular button, and the room after a label for a status dot.
const BUTTON_PAD: f32 = 11.0;
const LABEL_GAP: f32 = 6.0;
const RETURN_DOT: f32 = 14.0 + STATUS_DOT_W;
/// Side padding and icon to chord gap of the search button, the same as the top bar search pill.
const SEARCH_PAD: f32 = 9.0;
const SEARCH_GAP: f32 = 6.0;

fn general(
    app: &VfWebApp,
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    column: Rect,
    scroll: f32,
    touch: bool,
) -> f32 {
    let mut y = column.y + 24.0 - scroll;
    let h = pointer_size(44.0, touch);
    let theme = match app.state.theme_preference {
        ThemePreference::System => 0,
        ThemePreference::Light => 1,
        ThemePreference::Dark => 2,
    };
    let mut preference = |title, choices: &[(&str, &str)], selected, action| {
        let row = Rect { y, h, ..column };
        line(scene, row, title, pal.fg1, FontWeight::Medium);
        ui::segmented_for_pointer(
            scene,
            pal,
            ui::ControlSurface::Paper,
            measure,
            row.right(),
            y + h * 0.5,
            choices,
            selected,
            selected as f32,
            action,
            touch,
        );
        divider(scene, pal, row);
        y += h;
    };
    preference(
        "Theme",
        &[("System", "system"), ("Light", "light"), ("Dark", "dark")],
        theme,
        "ring0:set_theme",
    );
    let row = Rect { y, h, ..column };
    line(scene, row, "Notify when away", pal.fg1, FontWeight::Medium);
    ui::switch(
        scene,
        pal,
        ui::ControlSurface::Paper,
        row.right(),
        y + h * 0.5,
        if app.state.notify_when_away { 1.0 } else { 0.0 },
        1.0,
    );
    ui::hit(scene, row, "ring0:toggle_notify_away", "");
    divider(scene, pal, row);
    row.bottom() + 24.0
}

fn plugins(
    app: &VfWebApp,
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    column: Rect,
    scroll: f32,
    touch: bool,
) -> f32 {
    let mut y = column.y + 24.0 - scroll;
    let global: Vec<_> = app.state.global_plugins().collect();
    y = plugin_group(
        app,
        scene,
        pal,
        measure,
        Rect { y, ..column },
        "Everywhere",
        &global,
        touch,
    );
    y += 24.0;
    if app.global_origin().is_some() {
        let workspace: Vec<_> = app
            .state
            .plugin_registrations
            .values()
            .filter(|p| p.origin == Origin::Project)
            .collect();
        let title = format!("This workspace  {}", app.workspace_identity().0);
        plugin_group(
            app,
            scene,
            pal,
            measure,
            Rect { y, ..column },
            &title,
            &workspace,
            touch,
        ) + 24.0
    } else {
        line(
            scene,
            Rect {
                y,
                h: 32.0,
                ..column
            },
            "Open a session to see its workspace plugins",
            pal.fg2,
            FontWeight::Regular,
        );
        y + 56.0
    }
}

fn plugin_group(
    app: &VfWebApp,
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measure: &dyn TextMeasurer,
    column: Rect,
    title: &str,
    entries: &[&PluginRegistration],
    touch: bool,
) -> f32 {
    let rect = Rect { h: 32.0, ..column };
    ui::row::section_header(scene, pal, rect, title);
    let mut y = rect.bottom();
    if entries.is_empty() {
        line(
            scene,
            Rect {
                y,
                h: 32.0,
                ..column
            },
            "No plugins installed",
            pal.fg2,
            FontWeight::Regular,
        );
        return y + 32.0;
    }
    let mut entries = entries.to_vec();
    entries.sort_by_cached_key(|p| (p.title().to_lowercase(), &p.plugin_id));
    for plugin in entries {
        let record = app
            .state
            .boundary
            .record(&plugin.plugin_id, &plugin.content_hash);
        let (status, health) = plugin_health(&app.state, plugin);
        let row = Rect {
            y,
            h: 48.0,
            ..column
        };
        let h = pointer_size(28.0, touch);
        let control = Rect::new(row.right() - 48.0, y + (row.h - h) * 0.5, 48.0, h);
        let title = Rect::new(row.x, y + 2.0, row.w - 52.0, 22.0);
        line(scene, title, plugin.title(), pal.fg1, FontWeight::Medium);
        let hash: String = plugin.content_hash.chars().take(7).collect();
        let mut metadata = [plugin.version.as_deref().unwrap_or(""), &hash]
            .into_iter()
            .filter(|part| !part.is_empty())
            .collect::<Vec<_>>()
            .join("  ");
        if !metadata.is_empty() {
            metadata.push_str("  ");
        }
        let measure_meta =
            |label: &str| measure.measure_width(label, TypeRole::Ui.metrics().size, false, FontWeight::Regular);
        let status_x = row.x + measure_meta(&metadata);
        if let Some(dot) = status {
            line(
                scene,
                Rect::new(row.x, y + 24.0, (status_x - row.x).max(0.0), 20.0),
                &metadata,
                pal.fg2,
                FontWeight::Regular,
            );
            status_dot(scene, pal, status_x + 4.0, y + 34.0, dot);
            let text_x = status_x + 14.0;
            line(
                scene,
                Rect::new(text_x, y + 24.0, (title.right() - text_x).max(0.0), 20.0),
                health,
                pal.fg2,
                FontWeight::Regular,
            );
        } else {
            metadata.push_str(health);
            line(
                scene,
                Rect::new(row.x, y + 24.0, title.w, 20.0),
                &metadata,
                pal.fg2,
                FontWeight::Regular,
            );
        }
        let enabled = !app.state.safe_mode && !plugin.disabled;
        let is_global = plugin.origin == Origin::UserGlobal;
        let can_manage = (plugin.origin == Origin::Project
            || is_global && app.global.catalog_loaded)
            && !app.state.safe_mode
            && !app.state.connection.is_offline();
        ui::switch(
            scene,
            pal,
            ui::ControlSurface::Paper,
            control.right(),
            control.y + h * 0.5,
            if enabled { 1.0 } else { 0.0 },
            if can_manage { 1.0 } else { 0.45 },
        );
        if can_manage {
            let action = if is_global {
                "global:toggle_plugin"
            } else if enabled {
                "ring0:disable_plugin"
            } else {
                "ring0:enable_plugin"
            };
            ui::hit_with_tooltip(
                scene,
                control,
                action,
                &plugin.plugin_id,
                if enabled {
                    "Disable plugin"
                } else {
                    "Enable plugin"
                },
                None,
            );
        }
        y += row.h;
        if !plugin.capabilities.is_empty() {
            let tm = TypeRole::Ui.metrics();
            for label in
                measure.wrap_lines(&plugin.capabilities.join(", "), column.w, tm.size, false, FontWeight::Regular)
            {
                line(
                    scene,
                    Rect {
                        y,
                        h: 20.0,
                        ..column
                    },
                    &label,
                    pal.fg2,
                    FontWeight::Regular,
                );
                y += 20.0;
            }
        }
        if let Some(rec) = record.filter(|_| status.is_some()) {
            y += 8.0;
            let payload = serde_json::json!({"plugin_id":plugin.plugin_id,"content_hash":plugin.content_hash}).to_string();
            let mut actions = Vec::new();
            if can_manage && is_global {
                if rec.state != PluginHealthState::NeedsTrust {
                    actions.push((
                        if rec.state == PluginHealthState::BreakerOpen {
                            "Reset"
                        } else {
                            "Reload"
                        },
                        "global:reload_plugin",
                        plugin.plugin_id.as_str(),
                    ));
                }
            } else if can_manage {
                match rec.state {
                    PluginHealthState::BreakerOpen => {
                        actions.push(("Reset", "ring0:retry_plugin", payload.as_str()))
                    }
                    PluginHealthState::RolledBack | PluginHealthState::Degraded => {
                        actions.push(("Reload", "ring0:reload_plugin", payload.as_str()))
                    }
                    PluginHealthState::NeedsTrust => actions.push((
                        "Review trust",
                        "ring0:review_trust",
                        plugin.plugin_id.as_str(),
                    )),
                    PluginHealthState::Healthy => {}
                }
            }
            actions.push((
                "Details",
                "health_pop:toggle_details",
                plugin.plugin_id.as_str(),
            ));
            let mut x = row.x;
            for (label, action, payload) in actions {
                let w = pointer_size(
                    ui::button_width(measure, label, TypeRole::Ui.metrics(), 5.0),
                    touch,
                );
                let target = Rect::new(x, y, w, h);
                ui::button(
                    scene,
                    pal,
                    target,
                    ButtonKind::Secondary.style(),
                    label,
                    ButtonHit {
                        target: Some(target),
                        ..ButtonHit::new(action, payload)
                    },
                );
                x += w + 6.0;
            }
            y += h + 4.0;
            if app
                .state
                .popover_expanded_details
                .contains(&plugin.plugin_id)
            {
                let message = rec
                    .last_diagnostic
                    .as_ref()
                    .map(|diagnostic| diagnostic.message.as_str())
                    .or_else(|| match &rec.service_health {
                        Some(
                            ServiceHealthView::Restarting { reason, .. }
                            | ServiceHealthView::Quarantined { reason, .. },
                        ) => Some(reason.as_str()),
                        _ => None,
                    })
                    .unwrap_or(health);
                for label in
                    measure.wrap_lines(message, column.w, TypeRole::Ui.metrics().size, false, FontWeight::Regular)
                {
                    line(
                        scene,
                        Rect {
                            y,
                            h: 22.0,
                            ..column
                        },
                        &label,
                        pal.fg2,
                        FontWeight::Regular,
                    );
                    y += 22.0;
                }
            }
        }
        y += 8.0;
        divider(
            scene,
            pal,
            Rect {
                y,
                h: 1.0,
                ..column
            },
        );
        y += 4.0;
    }
    y
}

fn line(
    scene: &mut SceneBuilder,
    row: Rect,
    text: &str,
    ink: vf_gpui::theme::Color,
    weight: FontWeight,
) {
    let tm = TypeRole::Ui.metrics();
    ui::label_in(scene, row, text, ink, tm, weight, TextAlign::Left);
}

fn divider(scene: &mut SceneBuilder, pal: &Palette2026, row: Rect) {
    scene.line(
        row.x,
        row.bottom() - 0.5,
        row.right(),
        row.bottom() - 0.5,
        pal.line,
        HAIRLINE,
    );
}

#[cfg(all(test, feature = "visual-fixture"))]
mod topbar_tests {
    use super::*;
    use vf_gpui::scene::DrawCommand;
    use vf_gpui::theme::ThemeMode;

    #[test]
    fn page_bar_drops_the_search_keycap_before_any_tab() {
        // A 352 page beside a docked rail fits both tabs beside a short `⌘K` keycap but not beside `Ctrl+K`.
        for (control_is_mod, vw, keycap) in [(true, 584.0, false), (false, 584.0, true), (true, 1440.0, true)] {
            let mut app = VfWebApp::new(ThemeMode::Light, false);
            app.set_reduced_motion(true);
            app.load_demo_state("global-settings-general");
            app.key_router.set_control_is_mod(control_is_mod);
            app.state.control_is_mod = control_is_mod;
            let chord = Keycaps::new(app.key_router.control_is_mod()).chord("Mod+K");
            let _ = app.render_frame(vw, 900.0, 2.0);
            let frame = app.render_frame(vw, 900.0, 2.0).scene;
            let shows_chord = frame.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if *text == chord));
            assert_eq!(shows_chord, keycap, "{vw} {chord}: keycap");
            let search = frame.hit_regions.iter().find(|h| h.action == "topbar:cmdk").expect("search button");
            let tip = frame.tooltips.get(&search.id).expect("search tooltip");
            assert_eq!(tip.keycap.as_deref(), Some(chord.as_str()), "{vw}: the tooltip keeps the shortcut");
            let tabs: Vec<_> = frame.hit_regions.iter().filter(|h| h.action == "global:tab").map(|h| h.rect).collect();
            assert_eq!(tabs.len(), 2, "{vw}: both settings tabs show");
            assert!(frame.hit_regions.iter().all(|h| h.action != "view:overflow"), "{vw}: no tab overflows");
            assert!(tabs.iter().all(|tab| tab.right() <= search.rect.x), "{vw}: tabs clear the search button");
        }
    }

    #[test]
    fn long_page_title_keeps_tabs_and_overflow_clear_of_search_with_touch() {
        for title in ["Image Studio", "Image Studio for every long running batch of renders"] {
            let mut app = VfWebApp::new(ThemeMode::Light, false);
            app.set_reduced_motion(true);
            app.load_demo_state("plugin-view-studio-rs-create-four");
            app.set_input_modality(crate::state::InputModality { coarse_pointer: true, can_hover: false });
            for plugin in app.state.plugin_registrations.values_mut() {
                plugin.title = Some(title.to_owned());
            }
            let _ = app.render_frame(584.0, 900.0, 2.0);
            let frame = app.render_frame(584.0, 900.0, 2.0).scene;
            let search = frame.hit_regions.iter().find(|h| h.action == "topbar:cmdk").expect("search button").rect;
            let bar: Vec<_> = frame.hit_regions.iter()
                .filter(|h| h.action == "global:tab" || h.action == "view:overflow").map(|h| (h.action.clone(), h.rect)).collect();
            assert!(!bar.is_empty(), "{title}: the bar shows tabs");
            for (action, rect) in bar {
                assert!(rect.right() <= search.x, "{title}: {action} ends at {} past search at {}", rect.right(), search.x);
            }
        }
    }
}
