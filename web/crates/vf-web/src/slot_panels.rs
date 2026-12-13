//! L4 slot panels (design system section 6.3) and the per slot fallback strip (section 8.3.1).

use std::collections::{BTreeMap, BTreeSet};

use vf_gpui::boundary::{PluginHealthState, SlotDiagnostic};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, HOST_SAFE_BOTTOM, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::{TextMeasurer, TypeStep, truncate_middle, type_metrics};
use vf_gpui::theme::{ThemeMode, ThemeTokenStore};

use crate::state::ClientState;
use crate::ui::{block_hits, focus_ring, format_clock, hit, label, mono_label};

pub const HEADER_H: f32 = 32.0;
const TAB_MIN: f32 = 64.0;
const TAB_MAX: f32 = 160.0;
const TAB_SHRUNK: f32 = 96.0;
const OVERFLOW_W: f32 = 56.0;
const MENU_ROW_H: f32 = 28.0;
const MENU_MAX_ROWS: f32 = 8.0;

/// One tab of a panel slot.
#[derive(Clone, Debug, PartialEq)]
pub struct PanelTab {
    pub tab_id: String,
    pub title: String,
    pub host: bool,
    pub plugin_id: Option<String>,
    pub content_hash: Option<String>,
    pub view_index: Option<usize>,
    pub health: Option<PluginHealthState>,
}

impl PanelTab {
    /// Accessible name with the health word ("Lint, degraded").
    pub fn accessible_name(&self) -> String {
        match self.health {
            Some(PluginHealthState::Degraded | PluginHealthState::RolledBack) => {
                format!("{}, degraded", self.title)
            }
            Some(PluginHealthState::BreakerOpen) => format!("{}, isolated", self.title),
            Some(PluginHealthState::NeedsTrust) => format!("{}, needs trust", self.title),
            _ => self.title.clone(),
        }
    }
}

/// Which menu of a panel header is open.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PanelMenu {
    Overflow,
    Actions,
}

/// Client state of the panel slots. Hidden tabs are kept per workspace by the shell.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SlotPanelsState {
    pub active: BTreeMap<String, String>,
    pub hidden: BTreeSet<(String, String)>,
    pub menu: Option<(String, PanelMenu)>,
    pub details_open: BTreeSet<(String, String)>,
    pub focus: Option<String>,
    pub opened_empty: BTreeSet<String>,
    pub picked: BTreeMap<String, String>,
    pub menu_scroll: f32,
    pub menu_max_scroll: f32,
}

impl SlotPanelsState {
    /// The active tab id of `slot`, or the first tab.
    pub fn active_id(&self, slot: &str, tabs: &[PanelTab]) -> Option<String> {
        let wanted = self.active.get(slot);
        tabs.iter()
            .find(|t| Some(&t.tab_id) == wanted)
            .or_else(|| tabs.first())
            .map(|t| t.tab_id.clone())
    }

    /// Moves the active tab with `Left`, `Right`, `Home` or `End`.
    pub fn step_tab(&mut self, slot: &str, tabs: &[PanelTab], key: &str) -> bool {
        if tabs.is_empty() {
            return false;
        }
        let cur = self
            .active_id(slot, tabs)
            .and_then(|id| tabs.iter().position(|t| t.tab_id == id))
            .unwrap_or(0);
        let next = match key {
            "ArrowLeft" | "Left" => cur.saturating_sub(1),
            "ArrowRight" | "Right" => (cur + 1).min(tabs.len() - 1),
            "Home" => 0,
            "End" => tabs.len() - 1,
            _ => return false,
        };
        if let Some(t) = tabs.get(next) {
            self.active.insert(slot.to_owned(), t.tab_id.clone());
        }
        true
    }
}

/// Builds the tabs of `slot`: host tabs first in fixed order, then plugin tabs by plugin id and
/// view id. Hidden tabs and Safe mode plugin tabs are left out.
pub fn panel_tabs(
    slot: &str,
    state: &ClientState,
    host_tabs: &[(&str, &str)],
    hidden: &BTreeSet<(String, String)>,
) -> Vec<PanelTab> {
    let mut tabs: Vec<PanelTab> = host_tabs
        .iter()
        .map(|(id, title)| PanelTab {
            tab_id: format!("host:{id}"),
            title: (*title).to_owned(),
            host: true,
            plugin_id: None,
            content_hash: None,
            view_index: None,
            health: None,
        })
        .collect();
    if state.safe_mode {
        return tabs;
    }
    let mut plugin_tabs: Vec<PanelTab> = state
        .plugin_views
        .get(slot)
        .map(|entries| {
            entries
                .iter()
                .enumerate()
                .map(|(i, reg)| PanelTab {
                    tab_id: format!("{}/{}", reg.plugin_id, reg.view_id),
                    title: reg.title.clone(),
                    host: false,
                    plugin_id: Some(reg.plugin_id.clone()),
                    content_hash: Some(reg.content_hash.clone()),
                    view_index: Some(i),
                    health: state
                        .boundary
                        .record(&reg.plugin_id, &reg.content_hash)
                        .map(|r| r.state),
                })
                .filter(|t| !hidden.contains(&(slot.to_owned(), t.tab_id.clone())))
                .collect()
        })
        .unwrap_or_default();
    plugin_tabs.sort_by(|a, b| a.tab_id.cmp(&b.tab_id));
    tabs.extend(plugin_tabs);
    tabs
}

/// Visible tabs with their widths, and the tabs that moved into the `+N` menu.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TabFit {
    pub visible: Vec<(usize, f32)>,
    pub overflow: Vec<usize>,
}

/// Fits tabs into `avail` px (section 6.3.2). Plugin tabs shrink to 96 px first. Then plugin tabs
/// leave from the end into the menu. The active tab and host tabs never leave the strip.
pub fn fit_tabs(tabs: &[PanelTab], natural: &[f32], active: Option<usize>, avail: f32) -> TabFit {
    let mut widths: Vec<f32> = natural.iter().map(|w| w.clamp(TAB_MIN, TAB_MAX)).collect();
    let total = |w: &[f32], skip: &BTreeSet<usize>| -> f32 {
        w.iter()
            .enumerate()
            .filter(|(i, _)| !skip.contains(i))
            .map(|(_, v)| *v)
            .sum()
    };
    let mut out = BTreeSet::new();
    if total(&widths, &out) > avail {
        for (w, t) in widths.iter_mut().zip(tabs.iter()) {
            if !t.host {
                *w = w.min(TAB_SHRUNK);
            }
        }
    }
    if total(&widths, &out) > avail {
        let candidates: Vec<usize> = (0..tabs.len())
            .rev()
            .filter(|&i| Some(i) != active && tabs.get(i).is_some_and(|t| !t.host))
            .collect();
        for i in candidates {
            if total(&widths, &out) + OVERFLOW_W <= avail {
                break;
            }
            out.insert(i);
        }
    }
    TabFit {
        visible: widths
            .iter()
            .enumerate()
            .filter(|(i, _)| !out.contains(i))
            .map(|(i, w)| (i, *w))
            .collect(),
        overflow: out.into_iter().collect(),
    }
}

fn health_icon(h: Option<PluginHealthState>) -> Option<(IconId, &'static str)> {
    match h {
        Some(PluginHealthState::Degraded | PluginHealthState::RolledBack) => {
            Some((IconId::Warning, "warn"))
        }
        Some(PluginHealthState::BreakerOpen) => Some((IconId::X, "err")),
        Some(PluginHealthState::NeedsTrust) => Some((IconId::Shield, "ink-3")),
        _ => None,
    }
}

/// Natural width of a tab label with its mark and health icon.
pub fn natural_tab_width(tab: &PanelTab, measurer: &dyn TextMeasurer, size: f32, u: f32) -> f32 {
    let mut w = measurer.measure_width(&tab.title, size, false) + 6.0 * u;
    if health_icon(tab.health).is_some() {
        w += 12.0 + u;
    }
    w
}

/// Header height of a panel. A docked sidebar header lines up with the host islands.
pub fn header_height(slot: &str, drawer: bool) -> f32 {
    if slot == "panel.bottom" || drawer {
        HEADER_H
    } else {
        HOST_SAFE_BOTTOM
    }
}

fn icon_button(
    scene: &mut SceneBuilder,
    rect: Rect,
    icon: IconId,
    color: vf_gpui::theme::Color,
    action: &str,
    payload: &str,
) {
    scene.icon(
        icon,
        Rect::new(
            rect.x + (rect.w - 16.0) * 0.5,
            rect.y + (rect.h - 16.0) * 0.5,
            16.0,
            16.0,
        ),
        color,
        ICON_STROKE,
    );
    hit(scene, rect, action, payload);
}

/// Renders a panel header. A slot with only its host panel shows that panel's title. A slot
/// with plugin panels shows tabs. Returns the fit so the shell can draw the overflow menu.
#[allow(clippy::too_many_arguments)]
pub fn render_panel_header(
    slot: &str,
    rect: Rect,
    tabs: &[PanelTab],
    panels: &SlotPanelsState,
    drawer: bool,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) -> TabFit {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs = type_metrics(geom.text_base, TypeStep::Xs);
    let title_tm = type_metrics(geom.text_base, TypeStep::Lg);
    let c = |t: &str| theme.color(mode, t);
    let button_y = rect.y + (rect.h - 28.0) * 0.5;

    // Docked sidebars close from the islands. Drawers and the bottom panel close here.
    let mut rx = rect.x + rect.w - 2.0 * u;
    if drawer || slot == "panel.bottom" {
        rx -= 28.0;
        let icon = if drawer { IconId::X } else { IconId::ChevDown };
        icon_button(
            scene,
            Rect::new(rx, button_y, 28.0, 28.0),
            icon,
            c("ink-2"),
            "panel:toggle",
            slot,
        );
    }

    let only_host = tabs.len() == 1 && tabs.first().is_some_and(|t| t.host);
    // The panel menu is the only way back to hidden panels, so a slot left with only its host
    // panel keeps the button while it hides any.
    if !only_host || panels.hidden.iter().any(|(s, _)| s == slot) {
        rx -= 28.0;
        icon_button(
            scene,
            Rect::new(rx, button_y, 28.0, 28.0),
            IconId::More,
            c("ink-2"),
            "panel:actions",
            slot,
        );
    }
    if slot == "sidebar.left" {
        rx -= 28.0;
        icon_button(
            scene,
            Rect::new(rx, button_y, 28.0, 28.0),
            IconId::Plus,
            c("ink-2"),
            "sessions:new_menu",
            "",
        );
    }
    if only_host {
        if let Some(tab) = tabs.first() {
            label(
                scene,
                rect.x + 4.0 * u,
                rect.y + (rect.h - title_tm.line_height) * 0.5,
                tab.title.clone(),
                c("ink"),
                title_tm,
                FontWeight::Semibold,
                (rx - rect.x - 6.0 * u).max(0.0),
            );
        }
        return TabFit {
            visible: tabs.iter().enumerate().map(|(i, _)| (i, 0.0)).collect(),
            overflow: Vec::new(),
        };
    }

    scene.line(
        rect.x,
        rect.y + rect.h - 0.5,
        rect.x + rect.w,
        rect.y + rect.h - 0.5,
        c("sep"),
        1.0,
    );

    let active_id = panels.active_id(slot, tabs);
    let active_idx = active_id
        .as_ref()
        .and_then(|id| tabs.iter().position(|t| &t.tab_id == id));
    let owner = active_idx
        .and_then(|i| tabs.get(i))
        .and_then(|t| t.plugin_id.clone());
    let owner_w = owner.as_ref().map_or(0.0, |o| {
        measurer.measure_width(o, xs.size, false).min(120.0) + 2.0 * u
    });
    if let Some(pid) = owner {
        let ow = (owner_w - 2.0 * u).max(0.0);
        let r = Rect::new(
            rx - u - ow,
            rect.y + (rect.h - xs.line_height) * 0.5,
            ow,
            xs.line_height,
        );
        label(
            scene,
            r.x,
            r.y,
            truncate_middle(&pid, 22),
            c("ink-3"),
            xs,
            FontWeight::Regular,
            ow,
        );
        hit(scene, r, "panel:owner", pid);
    }
    let avail = (rx - rect.x - 3.0 * u - owner_w).max(TAB_MIN);
    let natural: Vec<f32> = tabs
        .iter()
        .map(|t| natural_tab_width(t, measurer, sm.size, u))
        .collect();
    let fit = fit_tabs(tabs, &natural, active_idx, avail);

    let mut x = rect.x + 2.0 * u;
    for (i, w) in &fit.visible {
        let Some(tab) = tabs.get(*i) else {
            continue;
        };
        let tr = Rect::new(x, rect.y, *w, rect.h);
        let is_active = Some(*i) == active_idx;
        let lx = tr.x + 3.0 * u;
        let icon = health_icon(tab.health);
        let icon_w = if icon.is_some() { 12.0 + u } else { 0.0 };
        label(
            scene,
            lx,
            tr.y + (rect.h - sm.line_height) * 0.5,
            tab.title.clone(),
            c(if is_active { "ink" } else { "ink-3" }),
            sm,
            FontWeight::Medium,
            (tr.x + tr.w - 3.0 * u - icon_w - lx).max(8.0),
        );
        if let Some((id, token)) = icon {
            scene.icon(
                id,
                Rect::new(
                    tr.x + tr.w - 3.0 * u - 12.0,
                    tr.y + (rect.h - 12.0) * 0.5,
                    12.0,
                    12.0,
                ),
                c(token),
                ICON_STROKE,
            );
        }
        if is_active {
            scene.fill_rect(
                Rect::new(
                    tr.x + 2.0 * u,
                    tr.y + tr.h - 2.0,
                    (tr.w - 4.0 * u).max(0.0),
                    2.0,
                ),
                c("accent"),
                1.0,
            );
            if panels.focus.as_deref() == Some(slot) {
                focus_ring(scene, theme, mode, tr.inset(2.0, 4.0));
            }
        }
        hit(
            scene,
            tr,
            "panel:select_tab",
            format!("{slot}|{}", tab.tab_id),
        );
        x += w;
    }
    if !fit.overflow.is_empty() {
        let worst = fit
            .overflow
            .iter()
            .filter_map(|i| tabs.get(*i))
            .filter_map(|t| t.health)
            .filter(|h| {
                matches!(
                    h,
                    PluginHealthState::Degraded
                        | PluginHealthState::RolledBack
                        | PluginHealthState::BreakerOpen
                )
            })
            .max();
        let r = Rect::new(x, rect.y, OVERFLOW_W, rect.h);
        let text = format!("+{}", fit.overflow.len());
        let text_w = measurer.measure_width(&text, sm.size, false);
        label(
            scene,
            r.x + 2.0 * u,
            r.y + (rect.h - sm.line_height) * 0.5,
            text,
            c("ink-3"),
            sm,
            FontWeight::Medium,
            text_w + 2.0,
        );
        let mut ix = r.x + 2.0 * u + text_w + 2.0;
        if let Some((id, token)) = health_icon(worst) {
            scene.icon(
                id,
                Rect::new(ix, r.y + (rect.h - 12.0) * 0.5, 12.0, 12.0),
                c(token),
                ICON_STROKE,
            );
            ix += 14.0;
        }
        scene.icon(
            IconId::ChevDown,
            Rect::new(ix, r.y + (rect.h - 12.0) * 0.5, 12.0, 12.0),
            c("ink-3"),
            ICON_STROKE,
        );
        hit(scene, r, "panel:overflow", slot);
    }
    fit
}

/// Menu row: title, owner plugin id, health icon, hit action and its payload.
type MenuRow = (
    String,
    Option<String>,
    Option<(IconId, &'static str)>,
    &'static str,
    String,
);

/// Renders an open overflow or actions menu of a panel below its header.
#[allow(clippy::too_many_arguments)]
pub fn render_panel_menu(
    slot: &str,
    menu: PanelMenu,
    header: Rect,
    tabs: &[PanelTab],
    fit: &TabFit,
    panels: &mut SlotPanelsState,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let xs = type_metrics(geom.text_base, TypeStep::Xs);
    let c = |t: &str| theme.color(mode, t);
    let active = panels
        .active_id(slot, tabs)
        .and_then(|id| tabs.iter().find(|t| t.tab_id == id).cloned());
    let rows: Vec<MenuRow> = match menu {
        PanelMenu::Overflow => fit
            .overflow
            .iter()
            .filter_map(|i| tabs.get(*i))
            .map(|t| {
                (
                    t.title.clone(),
                    t.plugin_id.clone(),
                    health_icon(t.health),
                    "panel:select_tab",
                    format!("{slot}|{}", t.tab_id),
                )
            })
            .collect(),
        PanelMenu::Actions => {
            let hidden_n = panels.hidden.iter().filter(|(s, _)| s == slot).count();
            let mut v = Vec::new();
            if let Some(t) = active.as_ref().filter(|t| !t.host) {
                v.push((
                    "Hide this panel".to_owned(),
                    None,
                    None,
                    "panel:hide",
                    format!("{slot}|{}", t.tab_id),
                ));
            }
            v.push((
                format!("Show hidden panels ({hidden_n})"),
                None,
                None,
                "panel:show_hidden",
                slot.to_owned(),
            ));
            if let Some(pid) = active.as_ref().and_then(|t| t.plugin_id.clone()) {
                v.push((
                    "Plugin details".to_owned(),
                    None,
                    None,
                    "panel:owner",
                    pid.clone(),
                ));
                v.push((
                    "Copy plugin path".to_owned(),
                    None,
                    None,
                    "ring0:copy_plugin_path",
                    pid,
                ));
            }
            v
        }
    };
    let w = 240.0;
    let rows_h = rows.len().max(1) as f32 * MENU_ROW_H;
    let view_h = rows_h.min(MENU_MAX_ROWS * MENU_ROW_H);
    panels.menu_max_scroll = (rows_h - view_h).max(0.0);
    panels.menu_scroll = panels.menu_scroll.clamp(0.0, panels.menu_max_scroll);
    let x = (header.x + header.w - w - u).max(header.x);
    let r = Rect::new(x, header.y + header.h, w, view_h + 2.0 * u);
    scene.fill_rect(r, c("card-raised"), geom.radius_card);
    scene.stroke_rect(r, c("sep"), 1.0, geom.radius_card, false);
    block_hits(scene, r, "panel:menu_noop");
    let list = Rect::new(r.x, r.y + u, r.w, view_h);
    scene.push_clip(list);
    let mut y = list.y - panels.menu_scroll;
    for (title, pid, icon, action, payload) in rows {
        if y + MENU_ROW_H < list.y || y > list.y + list.h {
            y += MENU_ROW_H;
            continue;
        }
        let row = Rect::new(r.x, y, r.w, MENU_ROW_H);
        let mut tx = row.x + 3.0 * u;
        if let Some((id, token)) = icon {
            scene.icon(
                id,
                Rect::new(tx, y + 8.0, 12.0, 12.0),
                c(token),
                ICON_STROKE,
            );
            tx += 18.0;
        }
        label(
            scene,
            tx,
            y + 5.0,
            title,
            c("ink"),
            sm,
            FontWeight::Regular,
            120.0,
        );
        if let Some(pid) = pid {
            mono_label(
                scene,
                r.x + r.w - 3.0 * u - 80.0,
                y + 6.0,
                truncate_middle(&pid, 14),
                c("ink-3"),
                xs,
                FontWeight::Regular,
                80.0,
            );
        }
        hit(scene, row, action, payload);
        y += MENU_ROW_H;
    }
    scene.pop_clip();
}

/// What a fallback strip shows for one failing contribution.
#[derive(Clone, Debug, PartialEq)]
pub struct StripInfo {
    pub slot: String,
    pub tab_id: String,
    pub title: String,
    pub plugin_id: String,
    pub strikes: u8,
    pub isolated: bool,
    pub more_instances: u32,
    pub details_open: bool,
    pub diagnostic: Option<SlotDiagnostic>,
    pub first_ms: Option<u64>,
    pub last_ms: Option<u64>,
    pub stage: bool,
}

impl StripInfo {
    /// Strip model for a failing or isolated contribution. A failure noted in the open pass
    /// counts as the strike it will become when the pass closes.
    #[allow(clippy::too_many_arguments)]
    pub fn from_state(
        state: &ClientState,
        slot: &str,
        tab_id: &str,
        title: &str,
        plugin_id: &str,
        content_hash: &str,
        details_open: bool,
        stage: bool,
    ) -> Option<Self> {
        let rec = state.boundary.record(plugin_id, content_hash);
        let tally = state.boundary.pass_tally(plugin_id, content_hash);
        let failing_now = tally.is_some_and(|t| t.failed > 0);
        let isolated = rec.is_some_and(|r| r.state == PluginHealthState::BreakerOpen);
        let base = rec.map_or(0, |r| r.strikes);
        let strikes = if failing_now && !isolated {
            base.saturating_add(1)
        } else {
            base
        };
        if strikes == 0 && !isolated {
            return None;
        }
        let isolated = isolated || strikes >= 3;
        Some(Self {
            slot: slot.to_owned(),
            tab_id: tab_id.to_owned(),
            title: title.to_owned(),
            plugin_id: plugin_id.to_owned(),
            strikes: strikes.clamp(1, 3),
            isolated,
            more_instances: tally
                .map(|t| t.failed.saturating_sub(1))
                .filter(|n| *n > 0)
                .or_else(|| rec.map(|r| r.more_instances))
                .unwrap_or(0),
            details_open: details_open && !isolated,
            diagnostic: tally
                .and_then(|t| t.diagnostic.clone())
                .or_else(|| rec.and_then(|r| r.last_diagnostic.clone())),
            first_ms: rec.and_then(|r| r.first_failed_ms),
            last_ms: rec.and_then(|r| r.last_failed_ms),
            stage,
        })
    }

    /// First sentence and the rest, by strike count.
    pub fn sentences(&self) -> (String, String) {
        let more = if self.more_instances > 0 {
            format!(" and {} more", self.more_instances)
        } else {
            String::new()
        };
        if self.isolated || self.strikes >= 3 {
            (
                format!("{} is isolated after 3 failures.", self.plugin_id),
                " Its views are off.".to_owned(),
            )
        } else if self.strikes == 2 {
            (
                format!("{} from {} failed again{more}.", self.title, self.plugin_id),
                " One more failure isolates it.".to_owned(),
            )
        } else {
            (
                format!("{} from {} failed{more}.", self.title, self.plugin_id),
                " Showing the default view.".to_owned(),
            )
        }
    }

    pub fn height(&self) -> f32 {
        let base = if self.stage { 32.0 } else { 24.0 };
        if self.details_open { base + 72.0 } else { base }
    }
}

/// Renders the fallback strip of section 8.3.1 at the top of `rect`.
pub fn render_fallback_strip(
    info: &StripInfo,
    rect: Rect,
    theme: &ThemeTokenStore,
    mode: ThemeMode,
    measurer: &dyn TextMeasurer,
    scene: &mut SceneBuilder,
) {
    let geom = theme.geometry();
    let u = geom.space_unit;
    let sm = type_metrics(geom.text_base, TypeStep::Sm);
    let code = type_metrics(geom.text_base, TypeStep::Code);
    let c = |t: &str| theme.color(mode, t);
    let bar_h = if info.stage { 32.0 } else { 24.0 };
    let strip = Rect::new(rect.x, rect.y, rect.w, info.height());
    let isolated = info.isolated || info.strikes >= 3;
    let state_color = c(if isolated { "err" } else { "warn" });
    scene.fill_rect(strip, c("card"), 0.0);
    scene.fill_rect(Rect::new(strip.x, strip.y, 2.0, strip.h), state_color, 0.0);
    scene.line(
        strip.x,
        strip.y + strip.h - 0.5,
        strip.x + strip.w,
        strip.y + strip.h - 0.5,
        c("sep"),
        1.0,
    );

    let ty = strip.y + (bar_h - sm.line_height) * 0.5;
    let mut buttons: Vec<(&str, &str, String)> = Vec::new();
    if info.stage {
        buttons.push(("Reset layout", "fallback:reset_layout", String::new()));
    } else if !isolated {
        buttons.push((
            "Details",
            "fallback:details",
            format!("{}|{}", info.slot, info.tab_id),
        ));
    }
    buttons.push(("Plugin health", "fallback:health", info.plugin_id.clone()));
    let btn_h = if info.stage { 24.0 } else { 20.0 };
    let mut bx = strip.x + strip.w - 2.0 * u;
    for (text, action, payload) in buttons.iter().rev() {
        let w = measurer.measure_width(text, sm.size, false) + 4.0 * u;
        bx -= w;
        let r = Rect::new(bx, strip.y + (bar_h - btn_h) * 0.5, w, btn_h);
        label(
            scene,
            r.x + 2.0 * u,
            r.y + (btn_h - sm.line_height) * 0.5,
            *text,
            c("ink-3"),
            sm,
            FontWeight::Medium,
            w,
        );
        hit(scene, r, action, payload.clone());
        bx -= 2.0 * u;
    }
    let meter_w = 3.0 * 6.0 + 2.0 * u;
    let mx = bx - meter_w;
    for i in 0..3_u8 {
        let dot = Rect::new(
            mx + f32::from(i) * (6.0 + u),
            strip.y + (bar_h - 6.0) * 0.5,
            6.0,
            6.0,
        );
        if i < info.strikes {
            scene.fill_rect(dot, state_color, 3.0);
        } else {
            scene.stroke_rect(dot, c("ink-3"), 1.0, 3.0, false);
        }
    }
    hit(
        scene,
        Rect::new(mx - u, strip.y, meter_w + 2.0 * u, bar_h),
        "fallback:health",
        info.plugin_id.clone(),
    );
    let (first, rest) = info.sentences();
    let icon = if isolated { "(x)" } else { "(!)" };
    let lead = format!("{icon} {first}");
    let text_room = (mx - 2.0 * u - strip.x - 2.0 * u).max(0.0);
    let lead_w = measurer.measure_width(&lead, sm.size, false);
    label(
        scene,
        strip.x + 2.0 * u,
        ty,
        lead,
        state_color,
        sm,
        FontWeight::Medium,
        text_room,
    );
    if lead_w + u < text_room {
        label(
            scene,
            strip.x + 2.0 * u + lead_w,
            ty,
            rest,
            if isolated { state_color } else { c("ink") },
            sm,
            FontWeight::Regular,
            text_room - lead_w,
        );
    }
    if info.details_open {
        let mut y = strip.y + bar_h + u;
        if let Some(d) = &info.diagnostic {
            let head = format!(
                "{} {} {}",
                d.stage,
                d.code,
                d.pointer.clone().unwrap_or_default()
            );
            mono_label(
                scene,
                strip.x + 3.0 * u,
                y,
                head,
                c("ink"),
                code,
                FontWeight::Regular,
                strip.w - 6.0 * u,
            );
            y += code.line_height;
            mono_label(
                scene,
                strip.x + 3.0 * u,
                y,
                d.message.clone(),
                c("ink"),
                code,
                FontWeight::Regular,
                strip.w - 6.0 * u,
            );
            y += code.line_height;
        }
        if let (Some(f), Some(l)) = (info.first_ms, info.last_ms) {
            label(
                scene,
                strip.x + 3.0 * u,
                y + u,
                format!("First failed {}, last {}", format_clock(f), format_clock(l)),
                c("ink-3"),
                sm,
                FontWeight::Regular,
                strip.w - 6.0 * u,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::PluginRegistration;
    use serde_json::json;
    use vf_harness_proto::ext::Origin;
    use vf_harness_proto::view::PluginView;

    fn tab(id: &str, host: bool) -> PanelTab {
        PanelTab {
            tab_id: id.to_owned(),
            title: id.to_owned(),
            host,
            plugin_id: (!host).then(|| id.to_owned()),
            content_hash: None,
            view_index: None,
            health: None,
        }
    }

    #[test]
    fn tabs_order_host_first_then_plugin_id_and_view_id_and_skip_hidden() {
        let mut st = ClientState::new(false);
        for (pid, views) in [
            ("zed.view", vec![("b", "Beta"), ("a", "Alpha")]),
            ("cov.view", vec![("main", "Coverage")]),
        ] {
            st.register_plugin_entry(PluginRegistration {
                plugin_id: pid.to_owned(),
                content_hash: "h".to_owned(),
                origin: Origin::Project,
                views: views
                    .into_iter()
                    .map(|(id, title)| PluginView {
                        id: id.to_owned(),
                        title: title.to_owned(),
                        spec: serde_json::from_value(json!({
                            "slot": {"slot": "sidebar_right"},
                            "root": {"kind": "text", "value": "x"}
                        }))
                        .unwrap_or_else(|e| panic!("{e}")),
                    })
                    .collect(),
                ..PluginRegistration::default()
            });
        }
        let mut hidden = BTreeSet::new();
        hidden.insert(("sidebar.right".to_owned(), "zed.view/b".to_owned()));
        let tabs = panel_tabs("sidebar.right", &st, &[("tree", "Tree")], &hidden);
        let ids: Vec<&str> = tabs.iter().map(|t| t.tab_id.as_str()).collect();
        assert_eq!(ids, vec!["host:tree", "cov.view/main", "zed.view/a"]);
        st.safe_mode = true;
        assert_eq!(
            panel_tabs("sidebar.right", &st, &[("tree", "Tree")], &hidden).len(),
            1
        );
    }

    #[test]
    fn overflow_shrinks_plugin_tabs_then_moves_them_but_keeps_active_and_host() {
        let tabs = vec![
            tab("host:tree", true),
            tab("a", false),
            tab("b", false),
            tab("c", false),
        ];
        let natural = vec![120.0, 150.0, 150.0, 150.0];
        let fit = fit_tabs(&tabs, &natural, Some(0), 1000.0);
        assert!(fit.overflow.is_empty());
        let fit = fit_tabs(&tabs, &natural, Some(0), 410.0);
        assert!(fit.overflow.is_empty());
        assert_eq!(fit.visible.get(1).map(|v| v.1), Some(96.0));
        let fit = fit_tabs(&tabs, &natural, Some(3), 330.0);
        assert_eq!(fit.overflow, vec![1, 2]);
        assert!(fit.visible.iter().any(|(i, _)| *i == 3));
        assert!(fit.visible.iter().any(|(i, _)| *i == 0));

        let mut panels = SlotPanelsState::default();
        assert!(panels.step_tab("sidebar.right", &tabs, "End"));
        assert_eq!(
            panels.active_id("sidebar.right", &tabs).as_deref(),
            Some("c")
        );
        panels.step_tab("sidebar.right", &tabs, "ArrowLeft");
        assert_eq!(
            panels.active_id("sidebar.right", &tabs).as_deref(),
            Some("b")
        );
    }

    #[test]
    fn strip_sentences_follow_strike_count_and_more_instances() {
        let mut info = StripInfo {
            slot: "sidebar.right".to_owned(),
            tab_id: "repo.check/lint".to_owned(),
            title: "Lint".to_owned(),
            plugin_id: "repo.check".to_owned(),
            strikes: 1,
            isolated: false,
            more_instances: 12,
            details_open: false,
            diagnostic: None,
            first_ms: None,
            last_ms: None,
            stage: false,
        };
        assert_eq!(
            info.sentences().0,
            "Lint from repo.check failed and 12 more."
        );
        info.more_instances = 0;
        info.strikes = 2;
        assert_eq!(info.sentences().1, " One more failure isolates it.");
        info.strikes = 3;
        info.isolated = true;
        assert_eq!(
            info.sentences().0,
            "repo.check is isolated after 3 failures."
        );
        assert_eq!(info.height(), 24.0);
        info.stage = true;
        assert_eq!(info.height(), 32.0);
        assert_eq!(tab("x", false).accessible_name(), "x");
    }
}
