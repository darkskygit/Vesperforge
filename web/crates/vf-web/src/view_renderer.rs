use std::{borrow::Cow, collections::{BTreeMap, BTreeSet}, sync::Arc};

use serde_json::{Value, json};
use vf_gpui::{anchor::DomAnchor, layout::Rect, scene::{FontWeight, IconId, SceneBuilder}, text::TextMeasurer};
use vf_harness_proto::{
    events::ServiceHealthView,
    expr::{EvalBudget, EvalContext, eval_expr},
    view::{ChoiceOption, ItemStatus, ListLayout, PluginView, ViewAction, ViewFooter, ViewNode, ViewNotice, image_aspect, view_text},
};

use crate::{
    state::ClientState,
    tokens::{Palette2026, RectExt, TypeRole},
    ui::{self, ButtonHit, ButtonKind, status::StatusDot, toggle::ControlSurface},
};

#[derive(Clone)]
pub(crate) struct ViewButtonAction {
    pub id: String,
    pub plugin_id: String,
    pub instance_id: String,
    pub action: ViewAction,
    pub doc: Arc<Value>,
    pub item: Option<Value>,
    pub value: Value,
    pub input: Option<InputKind>,
    pub on_change: Option<ViewAction>,
    pub keep_menu_open: bool,
    pub plugin_title: String,
    pub target_title: String,
    pub button_label: Option<String>,
}

#[derive(Clone, Copy)]
pub(crate) enum InputKind {
    Text { multiline: bool },
    Number { min: Option<f64>, max: Option<f64>, step: f64, track: Option<Rect>, clearable: bool },
}

impl InputKind {
    pub(crate) fn number(self, value: f64) -> Option<f64> {
        let Self::Number { min, max, step, .. } = self else { return None };
        if !value.is_finite() { return None; }
        let bounded = value.max(min.unwrap_or(f64::MIN)).min(max.unwrap_or(f64::MAX));
        let value = if let (Some(min), Some(max)) = (min, max) {
            (min + ((bounded - min) / step).round() * step).min(max)
        } else { bounded };
        Some(value)
    }

    pub(crate) fn at(self, x: f32) -> Option<f64> {
        let Self::Number { min: Some(min), max: Some(max), track: Some(track), .. } = self else { return None };
        self.number(min + (max - min) * f64::from(((x - track.x) / track.w).clamp(0.0, 1.0)))
    }
}

#[derive(Default)]
pub(crate) struct PageInteraction {
    pub menu: Option<String>,
    pub menu_scroll: f32,
    pub menu_query: String,
    pub menu_search_focused: bool,
    pub sidebar_scroll: f32,
    pub focus: Option<String>,
    pub edit: Option<(ViewButtonAction, String)>,
    pub edit_due: Option<u64>,
    pub edit_composing: bool,
    pub edit_synced: Option<String>,
    pub drag: Option<(ViewButtonAction, f64)>,
}

impl PageInteraction {
    pub(crate) fn close_menu(&mut self) -> bool {
        self.menu_search_focused = false;
        self.menu.take().is_some()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PageRunPhase {
    Opening,
    Running,
    Queued,
}

impl PageRunPhase {
    fn label(self) -> &'static str {
        match self {
            Self::Opening => "Opening session",
            Self::Running => "Running",
            Self::Queued => "Queued",
        }
    }

    fn can_stop(self) -> bool {
        self != Self::Opening
    }
}

#[derive(Default)]
pub(crate) struct PageFrame {
    pub actions: Vec<ViewButtonAction>,
    pub busy: bool,
    pub choice_scroll: Option<(Rect, f32)>,
    pub live_choice: bool,
    pub sidebar_scroll: Option<(Rect, f32)>,
    pub overflow: Option<ui::tabs::Overflow>,
    pub first_visible: Option<(String, f32)>,
    pub anchor_position: Option<f32>,
    pub receipts: bool,
    pub scroll_y: Option<f32>,
}

pub(crate) fn document(state: &ClientState, plugin: &str, view: &PluginView, param: Option<&str>) -> Value {
    let data = state.plugin_view_data.get(plugin).unwrap_or(&Value::Null);
    let global = state.plugin_registrations.get(plugin).is_some_and(|entry| entry.origin == vf_harness_proto::ext::Origin::UserGlobal);
    let mut doc = serde_json::Map::new();
    for (alias, source) in &view.data {
        let (kind, key) = source.split_once('.').unwrap_or((source, ""));
        let value = match kind {
            "state" => data["live_state"].get(key),
            "records" => data["recent_records"].get(key),
            "receipts" if key == "media" => data.get("recent_media_receipts"),
            "receipts" => data.get("recent_receipts"),
            "docs" if global => key.strip_prefix("user.").and_then(|name| data["user_docs"].get(name)),
            "docs" => key.strip_prefix("workspace.").and_then(|name| data["workspace_docs"].get(name)),
            _ => None,
        };
        doc.insert(alias.clone(), value.cloned().unwrap_or(Value::Null));
    }
    if let Some((key, value)) = view.param.as_deref().zip(param) {
        doc.insert(key.to_owned(), json!(value));
    }
    Value::Object(doc)
}

pub(crate) fn instance(plugin: &str, view: &str, param: Option<&str>) -> String {
    format!("{plugin}/{view}/{}", param.unwrap_or_default())
}

fn section_has_tiles(section: &ViewNode) -> bool {
    matches!(section, ViewNode::Section { children, .. }
        if children.iter().any(|child| matches!(child, ViewNode::List { layout: ListLayout::Tiles, .. })))
}

pub(crate) fn has_tiles(view: &PluginView) -> bool {
    view.spec.as_ref().is_some_and(|spec| spec.sections.iter().any(section_has_tiles))
}

pub(crate) struct Page<'a> {
    pub state: &'a ClientState,
    pub global: bool,
    pub invokes_available: bool,
    pub compose_new_session: bool,
    pub interaction: &'a PageInteraction,
    pub plugin: &'a str,
    pub view: &'a PluginView,
    pub param: Option<&'a str>,
    pub offline: bool,
    pub offline_since_ms: Option<u64>,
    pub local_ms: u64,
    pub service: Option<ServiceHealthView>,
    pub stage: bool,
    pub anchor: Option<&'a str>,
    pub busy_action: Option<(&'a str, &'a str)>,
    pub run_action: Option<(&'a str, PageRunPhase)>,
    pub obscured: bool,
    pub narrow: bool,
    pub coarse: bool,
    pub now_ms: u64,
}

impl Page<'_> {
    pub(crate) fn render(&self, scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer,
        body: Rect, scroll: f32, plates: &mut ui::surface::Plates, frame: &mut PageFrame) -> f32 {
        let mut body = body;
        if self.offline || self.service.as_ref().is_some_and(|health| *health != ServiceHealthView::Running) {
            let notice_h = body.h.min(28.0);
            self.notice(scene, pal, measure, Rect { h: notice_h, ..body }, frame);
            body.y += notice_h;
            body.h -= notice_h;
        }
        if let Some(path) = &self.view.entrypoint {
            if !self.global && self.state.session.is_some() {
                let url = format!("/plugins/{}/{}", self.plugin, path);
                scene.push_anchor(DomAnchor::surface(
                    format!("{}/{}", self.plugin, self.view.id), &self.view.id, url, body, self.obscured,
                ));
            }
            return 0.0;
        }
        let Some(spec) = &self.view.spec else { return 0.0 };
        let instance_id = instance(self.plugin, &self.view.id, self.param);
        let local = self.state.local_states.get(&instance_id).unwrap_or(&Value::Null);
        let viewport = scene.viewport_width();
        let split = !spec.sidebar.is_empty() && viewport >= 900.0 && body.w >= 620.0;
        let mut doc = document(self.state, self.plugin, self.view, self.param);
        doc["viewport"] = json!({"split":split});
        let doc = Arc::new(doc);
        let title = self.view.resolved_title(&EvalContext { doc: &doc, local, item: None }).into_owned();
        let plugin_title = self.state.plugin_registrations.get(self.plugin).map_or(self.plugin, |plugin| plugin.title());
        frame.receipts = self.view.data.values().any(|source| source == "receipts");
        let mut draw = Draw {
            scene, pal, measure, plates, frame, page: self, doc, local, instance: instance_id, body, menu: None,
            in_scroll_column: false,
            title, item_title: None, plugin_title,
        };
        let mut sidebar = Rect { w: if split {
            if viewport >= 1200.0 { 420.0 } else { 360.0 }
        } else { body.w }, ..body };
        let footer = spec.footer.as_ref().map(|footer| {
            let height = sidebar.h.min(56.0);
            sidebar.h -= height;
            (footer, Rect { y: sidebar.bottom(), h: height, ..sidebar })
        });
        let mut results = if split { body } else { sidebar };
        let mut y = body.y + 14.0 - scroll;
        if split {
            let side_scroll = self.interaction.sidebar_scroll;
            let side_y = draw.column(&spec.sidebar, sidebar, sidebar.y + 14.0 - side_scroll, "side", false);
            draw.frame.sidebar_scroll = Some((sidebar, (side_y + side_scroll - sidebar.bottom()).max(0.0)));
            results.x += sidebar.w;
            results.w -= sidebar.w;
            ui::row::workbench_divider(draw.scene, pal, results);
        } else if !spec.sidebar.is_empty() {
            y = draw.column(&spec.sidebar, sidebar, y, "side", false);
        }
        y = draw.column(&spec.sections, results, y, "s", self.stage);
        if self.view.data.iter().any(|(alias, source)| source.starts_with("records.")
            && draw.doc[alias].as_array().is_some_and(|records| records.len() == 64)) {
            draw.scene.push_clip(results);
            ui::row::section_header(draw.scene, pal,
                Rect::new(results.x + 16.0, y, (results.w - 32.0).max(1.0), 24.0), "Showing the latest 64");
            draw.scene.pop_clip();
            y += 28.0;
        }
        if let Some((footer, rect)) = footer {
            draw.body = sidebar;
            draw.footer(footer, rect);
        }
        if let Some(menu) = draw.menu.take() {
            draw.choice_menu(menu);
        }
        (y + scroll - results.bottom()).max(0.0)
    }

    fn invokes_disabled(&self) -> bool {
        !self.invokes_available || self.offline || self.service.as_ref().is_some_and(|health| *health != ServiceHealthView::Running)
            || self.state.is_read_only_member()
    }

    fn notice(&self, scene: &mut SceneBuilder, pal: &Palette2026, measure: &dyn TextMeasurer, rect: Rect, frame: &mut PageFrame) {
        let since = || {
            let Some(ts) = self.offline_since_ms else {
                return if !self.offline && self.service == Some(ServiceHealthView::Stopped) { "Not running" }
                    else { "Not updating" }.into();
            };
            let clock = ui::text::format_clock(ts);
            let time = if self.local_ms / 86_400_000 == ts / 86_400_000 { clock }
                else { format!("{}, {clock}", crate::tokens::format_month_day(ts)) };
            format!("Not updating since {time}")
        };
        let crash = |n| if n == 1 { "1 crash".into() } else { format!("{n} crashes") };
        let (left, right, dot) = match (&self.service, self.offline) {
            (Some(ServiceHealthView::Quarantined { crash_count, .. }), _) => (if self.offline { since() } else { String::new() },
                format!("isolated after {crash_count} service crashes"), Some(StatusDot::Failed)),
            (Some(ServiceHealthView::Restarting { crash_count, .. }), _) => (since(),
                format!("restarting after {}", crash(*crash_count)), Some(StatusDot::Attention)),
            (Some(ServiceHealthView::Starting), false) => {
                frame.busy = true;
                ("Starting service".into(), String::new(), Some(StatusDot::Busy((self.now_ms % 1000) as f32 * 0.36)))
            }
            _ => (since(), String::new(), None),
        };
        let reset = matches!(self.service, Some(ServiceHealthView::Quarantined { .. })).then(|| {
            self.state.plugin_registrations.get(self.plugin).map(|plugin| json!({"plugin_id": self.plugin, "content_hash": plugin.content_hash}).to_string())
        }).flatten();
        ui::row::plugin_notice(scene, pal, measure, rect, &left, &right, dot, reset.as_deref());
    }
}

struct ChoiceRow {
    label: String,
    badge: Option<String>,
    key: String,
    selected: bool,
    option: Option<String>,
}

struct ChoiceMenu {
    body: Rect,
    rect: Rect,
    id: String,
    rows: Vec<ChoiceRow>,
    action: ViewAction,
    value: Value,
    multiple: bool,
    clearable: bool,
    enabled: bool,
    footer: Vec<(String, ViewNode)>,
    item: Option<Value>,
    search: bool,
}

fn choice_value(value: &Value, option: Option<&str>, multiple: bool, clearable: bool) -> Value {
    let Some(option) = option else { return Value::Null; };
    if !multiple { return json!(option); }
    let mut next = value.as_array().cloned().unwrap_or_default();
    if let Some(index) = next.iter().position(|value| value == option) {
        next.remove(index);
    } else {
        next.push(json!(option));
    }
    if clearable && next.is_empty() { Value::Null } else { Value::Array(next) }
}

fn choice_selected(value: &Value, option: &str) -> bool {
    value.as_str() == Some(option) || value.as_array().is_some_and(|values| values.iter().any(|v| v == option))
}

fn scroll_hit_visible(touch: bool, body: Rect, raw: Rect) -> bool {
    !touch || raw.h < 44.0 || raw.intersect(body).h >= 44.0
}

struct Draw<'a, 'b> {
    scene: &'a mut SceneBuilder,
    pal: &'a Palette2026,
    measure: &'a dyn TextMeasurer,
    plates: &'a mut ui::surface::Plates,
    frame: &'a mut PageFrame,
    page: &'a Page<'b>,
    doc: Arc<Value>,
    local: &'a Value,
    instance: String,
    body: Rect,
    in_scroll_column: bool,
    menu: Option<ChoiceMenu>,
    title: String,
    item_title: Option<String>,
    plugin_title: &'a str,
}

impl Draw<'_, '_> {
    fn context<'v>(&'v self, item: Option<&'v Value>) -> EvalContext<'v> {
        EvalContext { doc: &self.doc, local: self.local, item }
    }

    fn text(&self, src: &str, item: Option<&Value>) -> String {
        view_text(src, &self.context(item)).unwrap_or_default()
    }

    fn value(&self, src: &str, item: Option<&Value>) -> Value {
        eval_expr(src, &self.context(item), &EvalBudget::default()).unwrap_or_default()
    }

    fn bind(&mut self, id: &str, action: &ViewAction, item: Option<&Value>, value: Value, input: Option<InputKind>) -> bool {
        if matches!(action, ViewAction::Run { .. }) && (self.page.run_action.is_some()
            || self.page.offline || self.page.state.safe_mode || !self.page.invokes_available
            || self.page.service.as_ref().is_some_and(|health| *health != ServiceHealthView::Running))
        {
            return false;
        }
        if action.is_invoke() {
            let editing = input.is_some() && self.page.interaction.edit.as_ref().is_some_and(|(act, _)| act.id == id);
            if self.page.invokes_disabled() || self.busy(id) && !editing { return false; }
        }
        self.frame.actions.push(ViewButtonAction {
            id: id.to_owned(), plugin_id: self.page.plugin.to_owned(), instance_id: self.instance.clone(),
            action: action.clone(), doc: self.doc.clone(), item: item.cloned(), value, input,
            plugin_title: self.plugin_title.into(), target_title: self.item_title.as_ref().unwrap_or(&self.title).clone(),
            button_label: None, on_change: None, keep_menu_open: false,
        });
        true
    }

    fn busy(&mut self, id: &str) -> bool {
        let busy = self.page.busy_action == Some((self.instance.as_str(), id));
        self.frame.busy |= busy;
        busy
    }

    fn visible(&self, node: &ViewNode, item: Option<&Value>) -> bool {
        self.test(node.when(), item, true)
    }

    fn test(&self, binding: Option<&str>, item: Option<&Value>, default: bool) -> bool {
        binding.map_or(default, |expr| self.value(expr, item).as_bool() == Some(true))
    }

    fn column(&mut self, nodes: &[ViewNode], rect: Rect, mut y: f32, prefix: &str, center: bool) -> f32 {
        let old_body = std::mem::replace(&mut self.body, rect);
        self.in_scroll_column = true;
        let full = (rect.w - 32.0).max(1.0);
        let w = if center { full.min(crate::tokens::PROSE_MAX_W) } else { full };
        let tiles = nodes.iter().any(section_has_tiles);
        let x = rect.x + 16.0 + if center && !tiles { (full - w) * 0.5 } else { 0.0 };
        let touch = self.page.narrow || self.page.coarse;
        let row_h = if touch { 44.0 } else { 32.0 };
        self.scene.push_clip(rect);
        for (i, node) in nodes.iter().enumerate() {
            if !self.visible(node, None) { continue; }
            let id = format!("{prefix}{i}");
            if let ViewNode::Section { title, actions, children, collapsible, summary, modified, .. } = node {
                let title = title.as_deref().map_or(String::new(), |s| self.text(s, None));
                let closed = *collapsible && self.local[&id].as_bool().unwrap_or(false);
                let actions: Vec<_> = actions.iter().enumerate().filter(|(_, action)| self.visible(action, None)).collect();
                let summary = if closed { summary.as_deref().map_or(String::new(), |s| self.text(s, None)) }
                    else { String::new() };
                let modified = self.test(modified.as_deref(), None, false);
                if *collapsible || !title.is_empty() || !actions.is_empty() {
                    let bar_w = if section_has_tiles(node) { full } else { w };
                    let global_actions = self.page.global && !actions.is_empty();
                    let action_h = if global_actions && touch { 44.0 } else { ui::row::SECTION_BAR_HEIGHT };
                    let limit = bar_w / (actions.len() as f32 + 0.5);
                    let widths: Vec<_> = actions.iter().map(|(_, control)| {
                        let preferred = self.control_width(control, None);
                        if global_actions { preferred.max(if touch { 44.0 } else { 0.0 }) }
                        else { preferred.min(limit) }
                    }).collect();
                    let actions_w = widths.iter().map(|width| width + 6.0).sum::<f32>();
                    let title_w = if title.is_empty() { if modified { 12.0 } else { 0.0 } }
                        else { self.measure.measure_width(&title, TypeRole::Ui.metrics().size, false) + 32.0 };
                    let split = global_actions && actions_w + title_w > bar_w;
                    let mut right = x + bar_w;
                    let actions_y = y + if split { ui::row::SECTION_BAR_STRIDE } else { 0.0 };
                    for ((j, control), width) in actions.into_iter().zip(widths).rev() {
                        let width = if global_actions && actions_w > bar_w { width * bar_w / actions_w } else { width };
                        right -= width;
                        self.control(control, Rect::new(right, actions_y, width, action_h), &format!("{id}/a{j}"), None);
                        right -= 6.0;
                    }
                    let title_w = if split { bar_w } else { (right - x).max(0.0) };
                    let bar = Rect::new(x, y, title_w, if split { ui::row::SECTION_BAR_HEIGHT } else { action_h });
                    let main = ui::row::section_summary(self.scene, self.pal, self.measure, bar, &summary, modified);
                    ui::row::section_bar(self.scene, self.pal, main, rect, &title, collapsible.then_some((id.as_str(), closed)), touch);
                    y = actions_y + (action_h + 8.0).max(ui::row::SECTION_BAR_STRIDE);
                }
                if !closed {
                    for (j, child) in children.iter().enumerate() {
                        let gap = if matches!(child, ViewNode::Field { .. } | ViewNode::Input { .. }) { 16.0 } else { 4.0 };
                        let width = if matches!(child, ViewNode::List { layout: ListLayout::Tiles, .. }) { full } else { w };
                        let h = self.node(child, Rect::new(x, y, width, row_h), &format!("{id}/{j}"), None);
                        if h > 0.0 { y += h + gap; }
                    }
                }
                y += 12.0;
            } else {
                let h = self.node(node, Rect::new(x, y, w, row_h), &id, None);
                if h > 0.0 { y += h + 4.0; }
            }
        }
        self.scene.pop_clip();
        self.body = old_body;
        self.in_scroll_column = false;
        y
    }

    fn footer(&mut self, footer: &ViewFooter, rect: Rect) {
        self.scene.push_clip(rect);
        ui::row::workbench_footer(self.scene, self.pal, rect);
        let touch = self.page.narrow || self.page.coarse;
        let h = if touch { 44.0 } else { 32.0 };
        let pad = 16.0;
        let controls: Vec<_> = std::iter::once(("footer/primary".to_owned(), footer.primary.as_ref()))
            .chain(footer.secondary.iter().enumerate().map(|(i, node)| (format!("footer/secondary/{i}"), node)))
            .chain(footer.issue_action.iter().map(|node| ("footer/issue".into(), node.as_ref())))
            .filter(|(_, node)| self.visible(node, None))
            .collect();
        let mut right = rect.right() - pad;
        let limit = ((rect.w - 2.0 * pad - 76.0) / controls.len().max(1) as f32 - 6.0).max(if touch { 44.0 } else { 24.0 });
        for (id, control) in controls {
            let w = self.control_width(control, None).clamp(if touch { 44.0 } else { 24.0 }, limit);
            right -= w;
            self.control(control, Rect::new(right, rect.y + (rect.h - h) * 0.5, w, h), &id, None);
            right -= 6.0;
        }
        let mut summary = self.text(&footer.summary, None);
        if let Some((_, phase)) = self.page.run_action {
            summary = if summary.is_empty() { phase.label().into() } else { format!("{}  {summary}", phase.label()) };
        }
        let detail = match &footer.detail {
            Some(vf_harness_proto::view::FooterDetail::Text(text)) => self.text(text, None),
            _ => String::new(),
        };
        ui::row::workbench_copy(self.scene, self.pal,
            Rect::new(rect.x + pad, rect.y, (right - rect.x - pad).max(0.0), rect.h), &summary, &detail);
        self.scene.pop_clip();
    }

    fn indent(&self, rect: Rect, indent: Option<&str>, item: Option<&Value>) -> (Rect, u64) {
        let depth = indent.and_then(|expr| self.value(expr, item).as_u64()).unwrap_or_default().min(3);
        let dx = depth as f32 * 14.0;
        (Rect { x: rect.x + dx, w: (rect.w - dx).max(1.0), ..rect }, depth)
    }

    fn notice_row(&mut self, notice: &ViewNotice, rect: Rect, id: &str, item: Option<&Value>) -> f32 {
        if !self.test(notice.when.as_deref(), item, true) { return 0.0; }
        let shown: Vec<_> = notice.actions.iter().enumerate().filter(|(_, n)| self.visible(n, item)).collect();
        let h = if self.page.narrow || self.page.coarse { 44.0 } else { 28.0 };
        let text = self.text(&notice.text, item);
        let detail = notice.detail.as_deref().map_or(String::new(), |s| self.text(s, item));
        let copy_h = if detail.is_empty() { 28.0 } else { 44.0 };
        let height = copy_h + if shown.is_empty() { 0.0 } else { h + 8.0 };
        ui::row::workbench_notice(self.scene, self.pal, Rect { h: height, ..rect }, notice.tone);
        ui::row::workbench_copy(self.scene, self.pal,
            Rect::new(rect.x + 8.0, rect.y, (rect.w - 16.0).max(0.0), copy_h), &text, &detail);
        let mut x = rect.x + 8.0;
        let limit = ((rect.w - 16.0) / shown.len().max(1) as f32 - 6.0).max(h);
        for (i, control) in shown {
            let w = self.control_width(control, item).clamp(h, limit);
            self.control(control, Rect::new(x, rect.y + copy_h, w, h), &format!("{id}/action/{i}"), item);
            x += w + 6.0;
        }
        height
    }

    fn node(&mut self, node: &ViewNode, rect: Rect, id: &str, item: Option<&Value>) -> f32 {
        if !self.visible(node, item) { return 0.0; }
        match node {
            ViewNode::List { source, layout, key, empty, group_by, template, templates, .. } => {
                let items = self.value(source, None);
                let mut group_indices = BTreeMap::new();
                let mut groups = Vec::<(String, Vec<(String, &Value, &ViewNode)>)>::new();
                let mut identities = BTreeSet::new();
                for (i, item) in items.as_array().into_iter().flatten().enumerate() {
                    let Some(row) = templates.iter().chain(template.as_deref())
                        .find(|node| self.visible(node, Some(item))) else { continue };
                    let identity = if let Some(expr) = key {
                        let value = self.value(expr, Some(item));
                        if !(value.is_number() || value.as_str().is_some_and(|s| !s.is_empty())) {
                            continue;
                        }
                        format!("key:{}", value.to_string().replace('~', "~0").replace('/', "~1"))
                    } else { i.to_string() };
                    if !identities.insert(identity.clone()) { continue; }
                    let group = group_by.as_deref().and_then(|expr| {
                        self.value(expr, Some(item)).as_str().map(str::to_owned)
                    }).unwrap_or_default();
                    let index = *group_indices.entry(group.clone()).or_insert_with(|| {
                        groups.push((group, Vec::new()));
                        groups.len() - 1
                    });
                    groups[index].1.push((identity, item, row));
                }
                if groups.is_empty() {
                    return empty.as_deref().map_or(0.0, |text| {
                        let label = self.text(text, None);
                        ui::row::section_header(self.scene, self.pal, rect, &label);
                        rect.h
                    });
                }
                let tiles = *layout == ListLayout::Tiles;
                let columns = if tiles { ((rect.w + 8.0) / 156.0).floor().max(1.0) as usize } else { 1 };
                let w = (rect.w - 8.0 * (columns - 1) as f32) / columns as f32;
                let h = rect.h.max(42.0) + if tiles { w + 8.0 } else { 0.0 };
                let mut y = rect.y;
                for (group_index, (group, rows)) in groups.into_iter().enumerate() {
                    if !group.is_empty() {
                        if group_index > 0 { y += 8.0; }
                        ui::row::section_header(self.scene, self.pal, Rect { y, h: 24.0, ..rect }, &group);
                        y += 24.0;
                    }
                    for (i, (key, item, row)) in rows.iter().enumerate() {
                        let cell = Rect::new(rect.x + (i % columns) as f32 * (w + 8.0), y, w, if tiles { h } else { rect.h });
                        let id = format!("{id}/{key}");
                        let height = if tiles {
                            if cell.intersect(self.body).h > 0.0 { self.item(row, cell, &id, Some(item), true); }
                            h
                        } else if matches!(row, ViewNode::Item { .. }) && (cell.bottom() + 10.0 <= self.body.y || cell.y >= self.body.bottom()) {
                            rect.h.max(42.0)
                        } else {
                            self.node(row, cell, &id, Some(item))
                        };
                        if key.starts_with("key:") {
                            if self.page.anchor == Some(&id) { self.frame.anchor_position = Some(cell.y); }
                            if self.frame.first_visible.is_none()
                                && (Rect { h: height, ..cell }).intersect(self.body).h > 0.0
                            {
                                self.frame.first_visible = Some((id.clone(), cell.y));
                            }
                        }
                        if !tiles || (i + 1) % columns == 0 || i + 1 == rows.len() { y += height; }
                    }
                }
                y - rect.y
            }
            ViewNode::Item { .. } => self.item(node, Rect { h: rect.h.max(42.0), ..rect }, id, item, false),
            ViewNode::Field { label, control, notice, modified, on_reset, indent, .. } => {
                let base = rect;
                let (rect, depth) = self.indent(rect, indent.as_deref(), item);
                let multiline = matches!(control.as_ref(), ViewNode::Input { multiline: true, .. });
                let width = if multiline { (rect.w * 0.68).max(160.0) } else { self.control_width(control, item) };
                let title = self.text(label, item);
                let touch = self.page.narrow || self.page.coarse;
                let stretch = match control.as_ref() {
                    ViewNode::Choice { options, options_source, multiple, placeholder, value, .. } => {
                        let options = self.choices(options, options_source.as_deref(), item);
                        let labels: Vec<_> = options.iter().take(9).map(|option| option.label.as_str()).collect();
                        let selected = self.value(value, item);
                        let has_pick = options.iter().any(|option| choice_selected(&selected, &option.value));
                        !(has_pick || placeholder.is_none()) || self.choice_inline_width(&labels, *multiple, touch).is_none()
                    }
                    ViewNode::Number { .. } | ViewNode::Input { .. } => true,
                    _ => false,
                };
                let changed = self.test(modified.as_deref(), item, false);
                let mark_size = if touch { 44.0 } else { 20.0 };
                let (mut face, label_rect) = ui::row::field_row_layout(self.scene, self.pal, self.measure, rect, &title,
                    width.min(rect.w), stretch, self.page.narrow && indent.is_none(),
                    if modified.is_some() { mark_size } else { 0.0 });
                if changed {
                    let cy = label_rect.y + label_rect.h * 0.5;
                    let hit = Rect::new(label_rect.right() + 6.0 - mark_size * 0.5, cy - mark_size * 0.5, mark_size, mark_size);
                    let reset_id = format!("{id}/reset");
                    let reset = scroll_hit_visible(touch, self.body, hit)
                        && on_reset.as_ref().is_some_and(|reset| self.bind(&reset_id, reset, item, Value::Null, None));
                    ui::row::workbench_modified(self.scene, self.pal, hit, cy, reset.then_some(reset_id.as_str()));
                }
                if multiline { face.h = 92.0; }
                self.control(control, face, id, item);
                let mut h = face.bottom() - rect.y;
                if let Some(notice) = notice {
                    h += self.notice_row(notice, Rect { y: rect.y + h, ..rect }, &format!("{id}/notice"), item);
                }
                ui::row::workbench_indent(self.scene, self.pal, Rect { h, ..base }, depth);
                h
            }
            ViewNode::Notice(notice) => {
                let height = self.notice_row(notice, Rect { y: rect.y + 6.0, ..rect }, id, item);
                if height > 0.0 { height + 12.0 } else { 0.0 }
            }
            ViewNode::Text { label, value, .. } => {
                let value = self.value(value, item);
                let Some(value) = value.as_str().filter(|value| !value.trim().is_empty()) else { return 0.0; };
                let mut y = rect.y;
                if let Some(label) = label {
                    let label = self.text(label, item);
                    let tm = TypeRole::Meta.metrics();
                    ui::label(self.scene, rect.x, y, &label, self.pal.fg3, tm, FontWeight::Medium, rect.w);
                    y += tm.line_height + 4.0;
                }
                let tm = TypeRole::Prose.metrics();
                for line in self.measure.wrap_lines(value, rect.w, tm.size, tm.mono) {
                    ui::label(self.scene, rect.x, y, &line, self.pal.fg2, tm, FontWeight::Regular, rect.w);
                    y += tm.line_height;
                }
                y - rect.y
            }
            ViewNode::Caption { label, value, badge, action, indent, .. } => {
                let (indented, depth) = self.indent(rect, indent.as_deref(), item);
                ui::row::workbench_indent(self.scene, self.pal, rect, depth);
                let rect = indented;
                let label = self.text(label, item);
                let value = self.text(value, item);
                let badge = badge.as_deref().map_or(String::new(), |s| self.text(s, item));
                let hit = action.as_ref().is_some_and(|a| self.bind(id, a, item, Value::Null, None));
                ui::row::workbench_caption(self.scene, self.pal, self.measure, rect, &label, &value, &badge);
                if hit { ui::hit(self.scene, rect, "view:button", id); }
                rect.h
            }
            ViewNode::Image { src, aspect } => {
                let hash = self.text(src, item);
                let rect = Rect { h: rect.w / aspect.as_deref().and_then(image_aspect).unwrap_or(1.6), ..rect };
                let hit = (!hash.is_empty()).then(|| ButtonHit::new("view:image", &hash));
                if aspect.is_some() { ui::media::thumb_contain(self.scene, self.pal, rect, &hash, hit); }
                else { ui::media::thumb(self.scene, self.pal, rect, &hash, hit); }
                rect.h
            }
            ViewNode::Input { multiline, .. } => {
                let rect = if *multiline { Rect { h: 92.0, ..rect } } else { rect };
                self.control(node, rect, id, item);
                rect.h
            }
            _ => 0.0,
        }
    }

    fn item(&mut self, node: &ViewNode, rect: Rect, id: &str, item: Option<&Value>, tile: bool) -> f32 {
        let ViewNode::Item { title, subtitle, image, status, leading, value, progress, progress_text, action, actions, .. } = node else { return 0.0 };
        let original = rect;
        let stop = self.page.run_action.is_some_and(|(running, phase)| running == id && phase.can_stop()) && matches!(action, Some(ViewAction::Run { .. }));
        let title = if stop { "Stop".into() } else { self.text(title, item) };
        self.item_title = Some(title.clone());
        let status_text = status.as_deref().map(|s| self.text(s, item));
        let dot = match status_text.and_then(|s| serde_json::from_value(json!(s)).ok()) {
            Some(ItemStatus::Busy) => {
                self.frame.busy = true;
                Some(StatusDot::Busy((self.page.now_ms % 1000) as f32 * 0.36))
            }
            Some(ItemStatus::Attention) => Some(StatusDot::Attention),
            Some(ItemStatus::Failed) => Some(StatusDot::Failed),
            Some(ItemStatus::Inactive) => Some(StatusDot::Inactive),
            _ => None,
        };
        let act = action.as_ref().is_some_and(|a| self.bind(id, a, item, Value::Null, None));
        let hit = if stop { ButtonHit::new("view:stop", &self.instance) }
            else { ButtonHit::new(if act { "view:button" } else { "" }, id) };
        let touch = self.page.narrow || self.page.coarse;
        let mut rect = rect;
        if tile {
            let image_rect = Rect { h: rect.w, ..rect };
            let hash = image.as_deref().map_or(String::new(), |s| self.text(s, item));
            ui::row::tile_card(self.scene, self.pal, image_rect, &hash);
            if scroll_hit_visible(touch, self.body, image_rect) {
                if stop { ui::hit(self.scene, image_rect, "view:stop", &self.instance); }
                else if act { ui::hit(self.scene, image_rect, "view:button", id); }
                else if !hash.is_empty() { ui::hit(self.scene, image_rect, "view:image", hash); }
            }
            rect.y += rect.w + 2.0;
            rect.h -= rect.w + 2.0;
        }
        let hit = if scroll_hit_visible(touch, self.body, rect) { hit } else { ButtonHit::new("", id) };
        let controls: Vec<_> = actions.iter().enumerate().filter(|(_, node)| self.visible(node, item)).collect();
        let min = if touch { 44.0 } else { 24.0 };
        let limit = ((rect.w * 0.55 - 4.0 * controls.len() as f32) / controls.len().max(1) as f32).max(min);
        let widths: Vec<_> = controls.iter().map(|(_, node)| self.control_width(node, item).clamp(min, limit)).collect();
        let control_w = widths.iter().map(|w| w + 4.0).sum();
        let subtitle = subtitle.as_deref().map_or(String::new(), |s| self.text(s, item));
        let value = value.as_deref().map_or(String::new(), |s| self.text(s, item));
        let progress_text = progress_text.as_deref().map_or(String::new(), |s| self.text(s, item));
        let progress = progress.as_deref().and_then(|s| self.value(s, item).as_f64()).map(|v| v as f32);
        let icon = leading.as_deref().and_then(|s| {
            let name = self.text(s, item);
            IconId::ALL.iter().copied().find(|icon| icon.as_str() == name)
        });
        let leading = if status.is_some() {
            Some(ui::row::RowLeading::Status { dot, icon, has_icon_slot: leading.is_some() })
        } else {
            leading.as_ref().map(|_| icon.map_or(ui::row::RowLeading::EmptyIcon, ui::row::RowLeading::Icon))
        };
        ui::row::list_row(self.scene, self.pal, self.measure, rect, hit,
            ui::row::ListRow { title: &title, subtitle: &subtitle, progress, progress_text: &progress_text,
                inactive: matches!(dot, Some(StatusDot::Inactive)), leading, detail: None, process_count: None,
                value: &value, status: None, trailing: None,
                external: action.as_ref().is_some_and(ViewAction::opens_url), emphasis: true, selected: false, hovered: false, control_w });
        let mut right = rect.right();
        for ((i, node), w) in controls.into_iter().zip(widths).rev() {
            right -= w;
            self.control(node, Rect::new(right, rect.y, w, rect.h), &format!("{id}/control/{i}"), item);
            right -= 4.0;
        }
        self.item_title = None;
        original.h
    }

    fn choices<'a>(&self, options: &'a [ChoiceOption], source: Option<&str>, item: Option<&Value>) -> Cow<'a, [ChoiceOption]> {
        if let Some(source) = source {
            let value = self.value(source, item);
            let options = value.as_array().into_iter().flatten().filter_map(|entry| {
                serde_json::from_value(entry.clone()).ok()
            }).collect();
            Cow::Owned(options)
        } else {
            Cow::Borrowed(options)
        }
    }

    fn choice_menu(&mut self, menu: ChoiceMenu) {
        let touch = self.page.narrow || self.page.coarse;
        self.frame.live_choice = menu.multiple;
        let footer_gap = 4.0;
        let footer_widths: Vec<_> = menu.footer.iter().map(|(_, node)|
            crate::tokens::pointer_size(self.control_width(node, menu.item.as_ref()), touch)).collect();
        let footer_total: f32 = footer_widths.iter().sum();
        let footer_gaps = footer_widths.len().saturating_sub(1) as f32 * footer_gap;
        let width = if footer_widths.is_empty() { menu.rect.w } else { menu.rect.w.max(footer_total + footer_gaps + 8.0) };
        let anchor = Rect { x: menu.rect.right() - width, w: width, ..menu.rect };
        let layout = ui::row::choice_menu_layout(menu.body, anchor, menu.rows.len(),
            menu.search, !menu.footer.is_empty(), touch, self.page.interaction.menu_scroll);
        if layout.bounds.h <= 0.0 { return; }
        let prior = self.scene.layer();
        self.scene.set_layer(vf_gpui::scene::LayerId::Overlay);
        ui::row::choice_menu_surface(self.scene, self.pal, self.plates, layout.bounds);
        self.scene.push_clip(layout.bounds);
        if let Some(rect) = layout.search {
            let focused = !touch || self.page.interaction.menu_search_focused;
            ui::input::page_text_field(self.scene, self.pal, self.measure, rect, &menu.id,
                &self.page.interaction.menu_query, "Search options", focused, false, false, false);
            ui::hit(self.scene, rect, "view:menu_search", &menu.id);
        }
        self.scene.push_clip(layout.rows);
        if menu.rows.is_empty() {
            ui::row::section_header(self.scene, self.pal, layout.rows, "No matching options");
        }
        for i in layout.visible.clone() {
            let row = &menu.rows[i];
            let rect = Rect::new(layout.rows.x, layout.rows.y + i as f32 * layout.row_h - layout.scroll,
                layout.rows.w, layout.row_h);
            let enabled = menu.enabled && (!touch || rect.intersect(layout.rows).h >= layout.row_h) && {
                let value = choice_value(&menu.value, row.option.as_deref(), menu.multiple, menu.clearable);
                self.bind(&row.key, &menu.action, menu.item.as_ref(), value, None)
            };
            if enabled && menu.multiple && row.option.is_some() {
                self.frame.actions.last_mut().unwrap().keep_menu_open = true;
            }
            ui::row::choice_menu_row(self.scene, self.pal, self.measure, rect, &row.label,
                row.badge.as_deref(), enabled.then_some(row.key.as_str()), row.selected);
        }
        self.scene.pop_clip();
        if let Some(footer) = layout.footer {
            let available = (footer.w - footer_gaps).max(0.0);
            let scale = (available / footer_total).min(1.0);
            let extra = (available - footer_total).max(0.0) / footer_widths.len() as f32;
            let mut x = footer.x;
            for ((id, node), preferred) in menu.footer.into_iter().zip(footer_widths) {
                let w = preferred * scale + extra;
                self.control(&node, Rect::new(x, footer.y, w, footer.h), &id, menu.item.as_ref());
                x += w + footer_gap;
            }
        }
        self.scene.pop_clip();
        self.scene.set_layer(prior);
        self.frame.choice_scroll = Some((layout.bounds, layout.max_scroll));
    }

    fn choice_inline_width(&self, labels: &[&str], multiple: bool, touch: bool) -> Option<f32> {
        if multiple && (1..=8).contains(&labels.len()) {
            Some(ui::row::choice_pills_width(self.measure, labels, touch))
        } else if !multiple && (1..=4).contains(&labels.len()) && labels.iter().all(|s| s.chars().count() <= 12) {
            Some(ui::toggle::segmented_width_for_pointer(self.measure, labels, touch))
        } else {
            None
        }
    }

    fn control_width(&self, node: &ViewNode, item: Option<&Value>) -> f32 {
        match node {
            ViewNode::Toggle { .. } => 44.0,
            ViewNode::Button { label, action, primary, .. } => {
                ui::button::button_width(self.measure, &self.text(label, item), TypeRole::Ui.metrics(), 5.0)
                    + if action.opens_url() { 16.0 } else { 0.0 }
                    + if self.page.compose_new_session && *primary && matches!(action, ViewAction::Compose { .. }) {
                        ui::button::button_width(self.measure, "In new session", TypeRole::Ui.metrics(), 5.0) + 6.0
                    } else { 0.0 }
            }
            ViewNode::Number { .. } | ViewNode::Input { .. } => 160.0,
            ViewNode::Choice { value, options, options_source, multiple, clearable, footer_actions, placeholder, .. } => {
                let options = self.choices(options, options_source.as_deref(), item);
                let labels: Vec<_> = options.iter().take(9).map(|option| option.label.as_str()).collect();
                let touch = self.page.narrow || self.page.coarse;
                let menu = *clearable || footer_actions.iter().any(|node| self.visible(node, item))
                    || options.iter().any(|option| option.badge.is_some());
                let value = self.value(value, item);
                let (selected, has_pick) = self.choice_label(&options, &value, *multiple, placeholder.as_deref(), item);
                let dropdown = (self.measure.measure_width(&selected, TypeRole::Ui.metrics().size, false) + 26.0).max(114.0);
                self.choice_inline_width(&labels, *multiple, touch).filter(|_| has_pick || placeholder.is_none()).map_or(dropdown, |width| {
                    let trigger = if menu { crate::tokens::pointer_size(24.0, touch) + 4.0 } else { 0.0 };
                    (width + trigger).max(if *multiple { 114.0 } else { 100.0 })
                })
            }
            _ => 114.0,
        }
    }

    fn control(&mut self, node: &ViewNode, rect: Rect, id: &str, item: Option<&Value>) {
        if !self.visible(node, item) { return; }
        let pal = self.pal;
        let cy = rect.y + rect.h * 0.5;
        let touch = self.page.narrow || self.page.coarse;
        let target = ui::row::page_control_target(rect, touch);
        let hittable = !self.in_scroll_column || scroll_hit_visible(touch, self.body, target);
        match node {
            ViewNode::Button { label, action, primary, .. } => {
                let stop = matches!(action, ViewAction::Run { .. }) && self.page.run_action.is_some_and(|(running, phase)|
                    phase.can_stop() && (running == id || *primary || id == "footer/primary"));
                if stop {
                    ui::button::page_button(self.scene, pal, rect, ButtonKind::Secondary.style(), "Stop", false,
                        ButtonHit { target: Some(target), ..ButtonHit::new(if hittable { "view:stop" } else { "" }, &self.instance) });
                    return;
                }
                let label = self.text(label, item);
                let action_name = if hittable { "view:button" } else { "" };
                let enabled = self.bind(id, action, item, Value::Null, None);
                if enabled { self.frame.actions.last_mut().unwrap().button_label = Some(label.clone()); }
                let mut style = if *primary || id == "footer/primary" { ButtonKind::Primary } else { ButtonKind::Secondary }.style().disabled(!enabled);
                if rect.h < 28.0 { style = style.compact(); }
                if self.page.compose_new_session && *primary && matches!(action, ViewAction::Compose { .. }) {
                    let gap = 6.0;
                    let extra = ui::button::button_width(self.measure, "In new session", TypeRole::Ui.metrics(), 5.0);
                    let mut secondary = ButtonKind::Secondary.style().disabled(!enabled);
                    if rect.h < 28.0 { secondary = secondary.compact(); }
                    let extra = extra.min((rect.w - gap) * 0.65);
                    let first = Rect { w: (rect.w - gap - extra).max(0.0), ..rect };
                    let second = Rect { x: first.right() + gap, w: extra, ..rect };
                    ui::button::page_button(self.scene, pal, first, style, &label, false,
                        ButtonHit { target: Some(ui::row::page_control_target(first, touch)), ..ButtonHit::new(action_name, id) });
                    ui::button::page_button(self.scene, pal, second, secondary,
                        "In new session", false, ButtonHit { target: Some(ui::row::page_control_target(second, touch)),
                            ..ButtonHit::new(if hittable { "view:compose_new" } else { "" }, id) });
                } else {
                    let hit = ButtonHit { target: Some(target), ..ButtonHit::new(action_name, id) };
                    ui::button::page_button(self.scene, pal, rect, style, &label, action.opens_url(), hit);
                }
            }
            ViewNode::Toggle { value, on_change } => {
                let on = self.value(value, item).as_bool().unwrap_or_default();
                let enabled = self.bind(id, on_change, item, json!(!on), None);
                ui::toggle::switch(self.scene, pal, ControlSurface::Paper, rect.right(), cy, if on { 1.0 } else { 0.0 }, if enabled { 1.0 } else { 0.42 });
                ui::hit(self.scene, target, if enabled { "view:button" } else { "" }, id);
            }
            ViewNode::Choice { value, options, options_source, on_change, multiple, placeholder, clearable, footer_actions } => {
                let options = self.choices(options, options_source.as_deref(), item);
                let value = self.value(value, item);
                let selected = |option: &str| choice_selected(&value, option);
                let picked = options.iter().position(|o| selected(&o.value));
                let footer: Vec<_> = footer_actions.iter().enumerate().filter(|(_, node)| self.visible(node, item))
                    .map(|(i, node)| (format!("{id}/footer/{i}"), node.clone())).collect();
                let busy = self.page.busy_action.is_some_and(|(instance, pending)| {
                    instance == self.instance && pending.strip_prefix(id).is_some_and(|tail| tail.starts_with('/'))
                });
                self.frame.busy |= busy;
                let enabled = (!options.is_empty() || !footer.is_empty() || *clearable && !value.is_null())
                    && !(on_change.is_invoke() && (self.page.invokes_disabled() || busy));
                let has_menu_actions = !footer.is_empty() || *clearable || options.iter().any(|option| option.badge.is_some());
                let trigger = crate::tokens::pointer_size(24.0, touch);
                let inline_rect = Rect { w: rect.w - if has_menu_actions { trigger + 4.0 } else { 0.0 }, ..rect };
                let labels: Vec<_> = options.iter().take(9).map(|option| option.label.as_str()).collect();
                let inline = (picked.is_some() || placeholder.is_none())
                    && self.choice_inline_width(&labels, *multiple, touch).is_some_and(|width| width <= inline_rect.w);
                if inline {
                    let keys: Vec<_> = (0..options.len()).map(|i| format!("{id}/{i}")).collect();
                    let segments: Vec<_> = labels.iter().zip(&keys).map(|(label, key)| (*label, key.as_str())).collect();
                    let raw = if touch && !multiple { Rect { y: cy - 22.0, h: 44.0, ..inline_rect } } else { inline_rect };
                    let hittable = enabled && scroll_hit_visible(touch, self.body, raw);
                    let action = if hittable { "view:button" } else { "" };
                    if *multiple {
                        ui::row::choice_pills(self.scene, pal, self.measure, inline_rect, &segments, touch, action,
                            |i| selected(&options[i].value));
                    } else {
                        ui::toggle::segmented_for_pointer(self.scene, pal, ControlSurface::Paper, self.measure, inline_rect.right(), cy,
                            &segments, picked.unwrap_or(usize::MAX), picked.unwrap_or_default() as f32, action, touch);
                    }
                    if hittable {
                        for (option, key) in options.iter().zip(keys) {
                            let next = choice_value(&value, Some(&option.value), *multiple, *clearable);
                            self.bind(&key, on_change, item, next, None);
                        }
                    }
                    if !has_menu_actions { return; }
                }
                let open = (enabled || *multiple && busy) && self.page.interaction.menu.as_deref() == Some(id);
                let (anchor, hittable) = if inline {
                    let face = Rect::new(rect.right() - trigger, rect.y, trigger, rect.h);
                    let hittable = scroll_hit_visible(touch, self.body, face);
                    let hit = ButtonHit::new(if enabled && hittable { "view:menu" } else { "" }, id);
                    ui::icon_button(self.scene, pal, face, ButtonKind::Ghost.style().compact().disabled(!enabled),
                        IconId::ChevDown, ButtonHit { target: Some(face), ..hit }, ("Options", None));
                    (face, hittable)
                } else {
                    let (label, has_pick) = self.choice_label(&options, &value, *multiple, placeholder.as_deref(), item);
                    ui::chip::choice_chip(self.scene, pal, rect, &label, open, !has_pick);
                    let hittable = scroll_hit_visible(touch, self.body, target);
                    ui::hit(self.scene, target, if enabled && hittable { "view:menu" } else { "" }, id);
                    (target, hittable)
                };
                if !open || !hittable || anchor.intersect(self.body).h <= 0.0 { return; }
                let search = options.len() > 8;
                let query = self.page.interaction.menu_query.to_lowercase();
                let mut rows: Vec<_> = options.iter().enumerate()
                    .filter(|(_, o)| query.is_empty() || o.label.to_lowercase().contains(&query))
                    .map(|(i, o)| ChoiceRow { label: o.label.clone(), badge: o.badge.clone(), key: format!("{id}/option/{i}"),
                        selected: selected(&o.value), option: Some(o.value.clone()) })
                    .collect();
                if *clearable && !value.is_null() && (query.is_empty() || "clear".contains(&query)) {
                    rows.insert(0, ChoiceRow { label: "Clear".into(), badge: None, key: format!("{id}/clear"),
                        selected: false, option: None });
                }
                self.menu = Some(ChoiceMenu { body: self.body, rect: anchor, id: format!("search/{id}"), rows, action: on_change.clone(),
                    value, multiple: *multiple, clearable: *clearable, enabled, footer, item: item.cloned(), search });
            }
            ViewNode::Input { value, placeholder, multiline, mono, on_submit, on_change, .. } => {
                let value = self.value(value, item);
                let enabled = self.bind(id, on_submit, item, value.clone(), Some(InputKind::Text { multiline: *multiline }));
                if enabled { self.frame.actions.last_mut().unwrap().on_change = on_change.clone(); }
                let placeholder = placeholder.as_deref().map_or(String::new(), |s| self.text(s, item));
                self.text_field(rect, id, value.as_str().unwrap_or_default(), &placeholder, enabled, *mono, *multiline);
            }
            ViewNode::Number { value, min, max, step, unit, on_change, placeholder, clearable } => {
                let value = self.value(value, item);
                let step = step.filter(|s| *s > 0.0 && s.is_finite()).unwrap_or(1.0);
                let bounded = min.zip(*max).filter(|(lo, hi)| hi > lo && (hi - lo) / step <= 200.0)
                    .filter(|_| rect.w >= 100.0);
                let track = bounded.map(|_| ui::input::number_track(rect));
                let kind = InputKind::Number { min: *min, max: *max, step, track, clearable: *clearable };
                let enabled = self.bind(id, on_change, item, value.clone(), Some(kind));
                let n = self.page.interaction.drag.as_ref().filter(|(act, _)| act.id == id).map(|(_, value)| *value)
                    .or_else(|| value.as_f64()).unwrap_or(min.unwrap_or_default());
                let unit = unit.as_deref().map_or(String::new(), |s| self.text(s, item));
                let text = if unit.is_empty() { n.to_string() } else { format!("{n} {unit}") };
                let editing = self.page.interaction.edit.as_ref().is_some_and(|(act, _)| act.id == id);
                let unset = value.is_null() && (placeholder.is_some() || *clearable);
                if let Some((lo, hi)) = bounded.filter(|_| !editing && !unset) {
                    ui::input::number_field(self.scene, pal, rect, ((n - lo) / (hi - lo)).clamp(0.0, 1.0) as f32, &text, id,
                        enabled, self.page.interaction.focus.as_deref() == Some(id));
                    let value_rect = Rect::new(rect.right() - 56.0, rect.y, 56.0, rect.h);
                    ui::hit(self.scene, Rect { w: rect.w - 56.0, ..rect }, if enabled { "view:slide" } else { "" }, id);
                    ui::hit(self.scene, value_rect, if enabled { "view:edit" } else { "" }, id);
                } else {
                    let placeholder = placeholder.as_deref().map_or(String::new(), |s| self.text(s, item));
                    self.text_field(rect, id, if unset { "" } else { &text }, &placeholder, enabled, true, false);
                }
            }
            _ => {}
        }
    }

    fn choice_label(&self, options: &[ChoiceOption], value: &Value, multiple: bool, placeholder: Option<&str>, item: Option<&Value>) -> (String, bool) {
        let mut selection = options.iter().filter(|option| choice_selected(value, &option.value));
        let Some(first) = selection.next() else {
            let fallback = if options.is_empty() { "No options" } else { "Choose" };
            return (placeholder.map(|s| self.text(s, item)).filter(|s| !s.is_empty()).unwrap_or_else(|| fallback.into()), false);
        };
        if multiple && let Some(second) = selection.next() {
            let more = selection.count();
            return (if more > 0 { format!("{}, {} +{more}", first.label, second.label) }
                else { format!("{}, {}", first.label, second.label) }, true);
        }
        (first.label.clone(), true)
    }

    fn text_field(&mut self, rect: Rect, id: &str, value: &str, placeholder: &str, enabled: bool, mono: bool, multiline: bool) {
        let edit = self.page.interaction.edit.as_ref().filter(|(act, _)| enabled && act.id == id);
        let text = edit.map_or(value, |(_, draft)| draft);
        ui::input::page_text_field(self.scene, self.pal, self.measure, rect, id, text, placeholder, edit.is_some(), !enabled, mono, multiline);
        let touch = self.page.narrow || self.page.coarse;
        let hittable = !self.in_scroll_column || scroll_hit_visible(touch, self.body, rect);
        ui::hit(self.scene, rect, if enabled && hittable { "view:edit" } else { "" }, id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::{anchor::DomAnchorKind, scene::DrawCommand, text::CachedTextMeasurer};
    use vf_harness_proto::view::ViewKind;

    #[test]
    fn touch_scroll_hides_clipped_hits_and_keeps_undersized_controls_visible_to_checks() {
        let state = ClientState::default();
        let interaction = PageInteraction::default();
        let view: PluginView = serde_json::from_value(json!({
            "id":"list","title":"Items","spec":{"sections":[{"kind":"section","children":[
                {"kind":"item","title":"First","action":{"kind":"set_local","key":"first"}},
                {"kind":"item","title":"Second","action":{"kind":"set_local","key":"second"}}
            ]}]}
        })).unwrap();
        let body = Rect::new(0.0, 0.0, 390.0, 77.0);
        let render = |scroll| {
            let mut scene = SceneBuilder::new(390.0, 77.0, 2.0);
            let pal = Palette2026::light();
            Page {
                global: true, invokes_available: true, compose_new_session: false,
                state: &state, interaction: &interaction, plugin: "studio", view: &view,
                param: None, offline: false, offline_since_ms: None, obscured: false,
                narrow: true, coarse: true, now_ms: 0, stage: true, service: None,
                local_ms: 0, anchor: None, busy_action: None, run_action: None,
            }.render(&mut scene, &pal, &CachedTextMeasurer::new(), body, scroll,
                &mut ui::surface::Plates::default(), &mut PageFrame::default());
            scene.finish()
        };
        let clipped = render(0.0);
        assert!(clipped.commands.iter().any(|draw| matches!(draw, DrawCommand::Text { text, .. } if text == "Second")));
        assert!(!clipped.hit_regions.iter().any(|hit| hit.action == "view:button" && hit.payload == "s0/1"));
        let shown = render(48.0);
        assert!(shown.hit_regions.iter().any(|hit| hit.action == "view:button" && hit.payload == "s0/1" && hit.rect.h == 44.0));
        assert!(scroll_hit_visible(true, body, Rect::new(20.0, 20.0, 60.0, 24.0)));
    }

    fn draw(app: &mut crate::app::VfWebApp, view: PluginView, offline: bool) -> vf_gpui::scene::SceneFrame {
        draw_at_width(app, view, offline, 390.0)
    }

    fn draw_at_width(app: &mut crate::app::VfWebApp, view: PluginView, offline: bool, width: f32) -> vf_gpui::scene::SceneFrame {
        let mut scene = SceneBuilder::new(width, 844.0, 2.0);
        app.page_frame = PageFrame::default();
        Page {
            global: false, invokes_available: true, compose_new_session: false,
            state: &app.state, interaction: &app.page_interaction, plugin: "studio", view: &view,
            param: None, offline, offline_since_ms: None, obscured: false, narrow: width < 600.0, coarse: false, now_ms: 0,
            local_ms: 0, service: None, stage: false, anchor: None, busy_action: None, run_action: None,
        }.render(&mut scene, &Palette2026::light(), &CachedTextMeasurer::new(), Rect::new(0.0, 44.0, width, 800.0),
            0.0, &mut ui::surface::Plates::default(), &mut app.page_frame);
        scene.finish()
    }

    #[test]
    fn readonly_text_wraps_full_words_and_long_unspaced_text_at_body_line_height() {
        let english = "Window reflections, falling rain, soft film grain, silver highlights, and a muted evening palette";
        let cjk = "晚雨拍打窗户墙上闪着微光城市天际线渐渐笼罩在薄雾中".repeat(3);
        let unspaced = "unbroken".repeat(16);
        let value = format!("{english}\n{cjk}\n{unspaced}");
        let view: PluginView = serde_json::from_value(json!({
            "id":"text","title":"Prompt","spec":{"sections":[{"kind":"section","children":[
                {"kind":"text","label":"Final prompt","value":json!(value).to_string()}
            ]}]}
        })).unwrap();
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let frame = draw(&mut app, view, false);
        let tm = TypeRole::Prose.metrics();
        let lines: Vec<_> = frame.commands.iter().filter_map(|command| match command {
            DrawCommand::Text { text, y, size, .. } if *size == tm.size => Some((text.as_str(), *y)),
            _ => None,
        }).collect();
        let split = lines.iter().position(|(line, _)| line.starts_with('晚')).unwrap();
        assert!(split > 1);
        assert_eq!(lines[..split].iter().map(|(word, _)| *word).collect::<Vec<_>>().join(" "), english);
        assert_eq!(lines[split..].iter().map(|(part, _)| *part).collect::<String>(), format!("{cjk}{unspaced}"));
        assert!(lines.windows(2).all(|pair| pair[1].1 - pair[0].1 == tm.line_height));
    }

    #[test]
    fn dropdown_fits_measured_selection_and_short_choices_stay_inline() {
        let selected = "Character / Mira / Outfit / Winter coat / Hat";
        let view: PluginView = serde_json::from_value(json!({
            "id":"choices","title":"Choices","spec":{"sections":[{"kind":"section","children":[
                {"kind":"field","label":"Vary","control":{"kind":"choice","value":"\"hat\"",
                    "options":[{"label":selected,"value":"hat"},{"label":"Recipe","value":"recipe"}],
                    "on_change":{"kind":"set_local","key":"vary"}}},
                {"kind":"field","label":"Mode","control":{"kind":"choice","value":"\"single\"",
                    "options":[{"label":"Single","value":"single"},{"label":"Compare","value":"compare"}],
                    "on_change":{"kind":"set_local","key":"mode"}}}
            ]}]}
        })).unwrap();
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let find = |frame: &vf_gpui::scene::SceneFrame, action, payload| frame.hit_regions.iter()
            .find(|hit| hit.action == action && hit.payload == payload).unwrap().rect;
        let desktop = draw_at_width(&mut app, view.clone(), false, 1440.0);
        let width = CachedTextMeasurer::new().measure_width(selected, TypeRole::Ui.metrics().size, false);
        assert!(find(&desktop, "view:menu", "s0/0").w >= width + 24.0);
        let phone = draw_at_width(&mut app, view, false, 390.0);
        let mode = find(&phone, "view:button", "s0/1/0");
        assert!(phone.commands.iter().any(|command| matches!(command, DrawCommand::Text { text, y, .. }
            if text == "Mode" && *y >= mode.y && *y < mode.bottom())));
    }

    #[test]
    fn changing_fields_or_opening_search_commits_the_old_editor_once() {
        use crate::app::UiEvent;
        let set = json!({"kind":"set_local","key":"first"});
        let options: Vec<_> = (0..9).map(|i| json!({"label":format!("Option {i}"),"value":i.to_string()})).collect();
        let view: PluginView = serde_json::from_value(json!({
            "id":"edit","title":"Edit","spec":{"sections":[{"kind":"section","children":[
                {"kind":"input","value":"$local.first","on_submit":set},
                {"kind":"input","value":"$local.second","on_submit":{"kind":"set_local","key":"second"}},
                {"kind":"field","label":"Source","control":{"kind":"choice","value":"null","options":options,"on_change":set}}
            ]}]}
        })).unwrap();
        for (action, target) in [("view:edit", "s0/1"), ("view:menu", "s0/2")] {
            let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
            draw(&mut app, view.clone(), false);
            app.handle_hit_action("view:edit", "s0/0", &mut Vec::new());
            app.dispatch_ui_event(UiEvent::EphemeralInput {
                id: "s0/0".into(), purpose: "plugin-field".into(), text: "saved".into(), is_composing: false,
            });
            app.handle_hit_action(action, target, &mut Vec::new());
            assert_eq!(app.state.local_states["studio/edit/"]["first"], "saved");
            assert!(app.dispatch_ui_event(UiEvent::EphemeralBlur { id: "s0/0".into(), purpose: "plugin-field".into() }).is_empty());
            let frame = draw(&mut app, view.clone(), false);
            let inputs: Vec<_> = frame.dom_anchors.iter().filter(|anchor|
                anchor.visible && matches!(&anchor.kind, DomAnchorKind::EphemeralInput { .. })).collect();
            if action == "view:menu" {
                assert!(inputs.is_empty());
                let search = frame.hit_regions.iter().find(|hit| hit.action == "view:menu_search").unwrap();
                assert_eq!(search.payload, "search/s0/2");
                app.handle_hit_action(&search.action, &search.payload, &mut Vec::new());
                let frame = draw(&mut app, view.clone(), false);
                let mut inputs = frame.dom_anchors.iter().filter(|anchor|
                    anchor.visible && matches!(&anchor.kind, DomAnchorKind::EphemeralInput { .. }));
                assert_eq!(inputs.next().unwrap().id, "search/s0/2");
                assert!(inputs.next().is_none());
                app.dispatch_ui_event(UiEvent::EphemeralBlur { id: "search/s0/2".into(), purpose: "plugin-field".into() });
                assert!(!app.page_interaction.menu_search_focused);
                assert_eq!(app.page_interaction.menu.as_deref(), Some(target));
                app.close_transient_menus("global:settings");
                assert!(!app.page_interaction.menu_search_focused);
                app.handle_hit_action("view:menu", target, &mut Vec::new());
                let frame = draw_at_width(&mut app, view.clone(), false, 960.0);
                assert!(frame.dom_anchors.iter().any(|anchor| anchor.visible && anchor.id == "search/s0/2"));
            } else {
                assert_eq!(inputs.len(), 1);
                assert_eq!(inputs[0].id, "s0/1");
            }
        }
    }

    #[test]
    fn modified_dot_keeps_field_label_and_controls_in_place() {
        let view: PluginView = serde_json::from_value(json!({
            "id":"channels","title":"Channels","spec":{"sections":[{"kind":"section","children":[
                {"kind":"field","label":"Reference channel balance for the headphone preview",
                    "indent":"3","modified":"$local.changed",
                    "on_reset":{"kind":"set_local","key":"changed","value":"false"},
                    "control":{"kind":"choice","multiple":true,"value":"$local.channels",
                        "options":[{"label":"Left","value":"l"},{"label":"Right","value":"r"}],
                        "on_change":{"kind":"set_local","key":"channels"}}}
            ]}]}
        })).unwrap();
        for width in [390.0, 960.0] {
            let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
            let geometry = |frame: &vf_gpui::scene::SceneFrame| {
                let label = frame.commands.iter().find_map(|command| match command {
                    DrawCommand::Text { text, x, y, .. } if text.starts_with("Reference") => Some((*x, *y)),
                    _ => None,
                }).unwrap();
                let controls: Vec<_> = frame.hit_regions.iter().filter(|hit| {
                    hit.action == "view:menu" || hit.action == "view:button" && hit.payload != "s0/0/reset"
                }).map(|hit| (hit.action.clone(), hit.payload.clone(), hit.rect)).collect();
                assert_eq!(controls.len(), 2);
                (label, controls)
            };
            let before = draw_at_width(&mut app, view.clone(), false, width);
            app.state.set_local_value("studio/channels/", "changed", json!(true));
            let after = draw_at_width(&mut app, view.clone(), false, width);
            assert_eq!(geometry(&before), geometry(&after));
            let reset = after.hit_regions.iter().find(|hit| hit.payload == "s0/0/reset").unwrap();
            let target = if width == 390.0 { 44.0 } else { 20.0 };
            assert_eq!((reset.rect.w, reset.rect.h), (target, target));
        }
    }

    #[test]
    fn short_single_choice_exposes_options_and_keeps_the_unselected_placeholder() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let view: PluginView = serde_json::from_value(json!({
            "id":"mode","title":"Mode","spec":{"sections":[{"kind":"section","children":[
                {"kind":"field","label":"Mix","indent":"1","control":{"kind":"choice","value":"$local.mode",
                    "placeholder":"Choose a mix","options":[{"label":"Mono","value":"mono"},
                        {"label":"Stereo","value":"stereo","badge":"default"}],
                    "footer_actions":[
                        {"kind":"button","label":"New item…","action":{"kind":"set_local","key":"adding","value":"true"}},
                        {"kind":"button","label":"Edit selected item…","action":{"kind":"set_local","key":"editing","value":"true"}}],
                    "on_change":{"kind":"set_local","key":"mode"}}}
            ]}]}
        })).unwrap();
        let unset = draw(&mut app, view.clone(), false);
        assert!(unset.commands.iter().any(|c| matches!(c, DrawCommand::Text { text, .. } if text == "Choose a mix")));
        assert!(!unset.hit_regions.iter().any(|hit| hit.payload == "s0/0/0"));
        app.state.set_local_value("studio/mode/", "mode", json!("stereo"));
        let selected = draw(&mut app, view.clone(), false);
        assert!(selected.hit_regions.iter().any(|hit| hit.action == "view:button" && hit.payload == "s0/0/0"));
        let trigger = selected.hit_regions.iter().find(|hit| hit.action == "view:menu").unwrap();
        assert_eq!(trigger.rect.w, 44.0);
        app.handle_hit_action("view:menu", &trigger.payload, &mut Vec::new());
        let open = draw(&mut app, view, false);
        assert!(open.overlay.iter().any(|c| matches!(c, DrawCommand::Text { text, .. } if text == "default")));
        assert!(open.hit_regions.iter().any(|hit| hit.action == "view:button" && hit.payload == "s0/0/footer/0"));
        let edit = "Edit selected item…";
        let edit_width = CachedTextMeasurer::new().measure_width(edit, TypeRole::Ui.metrics().size, false);
        assert!(open.overlay.iter().any(|c| matches!(c, DrawCommand::Text { text, max_width: Some(width), .. }
            if text == edit && *width >= edit_width)));
    }

    #[test]
    fn short_multiselect_keeps_inline_pills_and_footer_actions() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.state.local_states.insert("studio/channels/".into(), json!({"channels":["l"]}));
        let view: PluginView = serde_json::from_value(json!({
            "id":"channels","title":"Channels","spec":{"sections":[{"kind":"section","children":[
                {"kind":"field","label":"Stereo","control":{"kind":"choice","multiple":true,"value":"$local.channels",
                    "options":[{"label":"L","value":"l","badge":"default"},{"label":"R","value":"r"}],
                    "footer_actions":[{"kind":"button","label":"Add channel","action":{"kind":"set_local","key":"adding","value":"true"}}],
                    "on_change":{"kind":"set_local","key":"channels"}}}
            ]}]}
        })).unwrap();
        let frame = draw(&mut app, view.clone(), false);
        assert!(frame.hit_regions.iter().any(|hit| hit.action == "view:button" && hit.payload == "s0/0/0"));
        assert!(frame.hit_regions.iter().any(|hit| hit.action == "view:menu" && hit.payload == "s0/0"));
        app.page_interaction.menu = Some("s0/0".into());
        let frame = draw(&mut app, view.clone(), false);
        assert!(frame.hit_regions.iter().any(|hit| hit.action == "view:button" && hit.payload == "s0/0/footer/0"));
        app.handle_hit_action("view:button", "s0/0/option/1", &mut Vec::new());
        assert_eq!(app.page_interaction.menu.as_deref(), Some("s0/0"));
        assert_eq!(app.state.local_states["studio/channels/"]["channels"], json!(["l","r"]));
        draw(&mut app, view, false);
        app.handle_hit_action("view:button", "s0/0/footer/0", &mut Vec::new());
        assert!(app.page_interaction.menu.is_none());
        app.page_interaction.menu = Some("s0/0".into());
        app.close_transient_menus("global:settings");
        assert!(app.page_interaction.menu.is_none());
    }

    #[test]
    fn flat_rows_skip_hidden_nodes_and_bind_actions_to_each_record() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.state.plugin_view_data.insert("studio".into(), json!({"live_state":{"tracks":[
            {"id":"hidden","kind":"hidden"},
            {"id":"rhythm","kind":"field","name":"Rhythm","depth":3,"value":true},
            {"id":"notice","kind":"notice"},
            {"id":"voice","kind":"field","name":"Voice","depth":0,"value":false}
        ]}}));
        let view: PluginView = serde_json::from_value(json!({
            "id":"tracks","title":"Tracks","data":{"tracks":"state.tracks"},
            "spec":{"sections":[{"kind":"section","when":"false","children":[{"kind":"item","title":"Invisible"}]},
                {"kind":"section","children":[{"kind":"list","source":"$doc.tracks","key":"$item.id","templates":[
                    {"kind":"notice","when":"$item.kind == \"notice\"","tone":"warning","text":"Check the source",
                        "detail":"The room changed","actions":[{"kind":"button","label":"Resolve","action":{"kind":"set_local","key":"fixed"}}]},
                    {"kind":"field","when":"$item.kind == \"field\"","label":"{$item.name}","indent":"$item.depth",
                        "control":{"kind":"toggle","value":"$item.value",
                            "on_change":{"kind":"set_local","key":"selection","value":"$item.id"}}}
                ]}]}]}
        })).unwrap();
        let frame = draw(&mut app, view, false);
        let rhythm = app.page_frame.actions.iter().find(|a| a.item.as_ref().is_some_and(|v| v["id"] == "rhythm")).unwrap();
        let voice = app.page_frame.actions.iter().find(|a| a.item.as_ref().is_some_and(|v| v["id"] == "voice")).unwrap();
        let rect = |id: &str| frame.hit_regions.iter().find(|hit| hit.payload == id).unwrap().rect;
        assert!(rect(&rhythm.id).y < 80.0);
        assert!(rect(&voice.id).y - rect(&rhythm.id).y > 90.0);
        assert!(!frame.commands.iter().any(|command| matches!(command, DrawCommand::Text { text, .. } if text == "Invisible")));
        let action = voice.clone();
        app.activate_view_action(action, &mut Vec::new());
        assert_eq!(app.state.local_states["studio/tracks/"]["selection"], "voice");
    }

    #[test]
    fn offline_invokes_are_inert_and_local_actions_still_run() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let click = |label: &str, action| json!({"kind":"button","label":label,"action":action});
        let view = serde_json::from_value(json!({"id":"gallery","title":"Gallery","spec":{"sections":[
            {"kind":"section","actions":[
                click("Run", json!({"kind":"invoke","tool":"generate"})),
                click("Keep", json!({"kind":"set_local","key":"filter","value":"true"})),
                click("Compose", json!({"kind":"compose","text":"Recipe"}))
            ], "children":[
                {"kind":"field","label":"Track","control":{"kind":"toggle","value":"true","on_change":{"kind":"invoke","tool":"track"}}},
                {"kind":"item","title":"More","action":{"kind":"open","target":{"kind":"url","href":"https://example.com/"}}}
            ]}
        ]}})).unwrap();
        let scene = draw(&mut app, view, true);
        let hits = |act, payload| scene.hit_regions.iter().any(|region| region.action == act && region.payload == payload);
        assert!(hits("", "s0/a0") && hits("", "s0/0"));
        assert!(hits("view:button", "s0/a1") && hits("view:button", "s0/a2") && hits("view:button", "s0/1"));
        let mut intents = Vec::new();
        for action in app.page_frame.actions.clone() {
            app.activate_view_action(action, &mut intents);
        }
        assert_eq!(app.state.local_states["studio/gallery/"]["filter"], true);
        assert!(intents.iter().any(|i| matches!(i, crate::state::ClientIntent::FocusComposerAtEnd)));
        assert!(intents.iter().any(|i| matches!(i, crate::state::ClientIntent::OpenTarget { .. })));
        assert_eq!(app.compute_next_timer_ms(), None);
    }

    #[test]
    fn disabled_input_dims_its_placeholder_like_a_filled_field() {
        use vf_gpui::scene::DrawCommand;
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let view: PluginView = serde_json::from_value(json!({
            "id":"recipes","title":"Recipes","spec":{"sections":[{"kind":"section","children":[
                {"kind":"input","value":"\"\"","placeholder":"Empty name","on_submit":{"kind":"invoke","tool":"save"}},
                {"kind":"input","value":"\"Filled name\"","on_submit":{"kind":"invoke","tool":"save"}}
            ]}]}
        })).unwrap();
        let online = draw(&mut app, view.clone(), false);
        let offline = draw(&mut app, view, true);
        let color = |frame: &vf_gpui::scene::SceneFrame, label: &str| {
            frame.commands.iter().find_map(|command| match command {
                DrawCommand::Text { text, color, .. } if text == label => Some(color.clone()),
                _ => None,
            }).unwrap()
        };
        assert_ne!(color(&online, "Empty name"), color(&offline, "Empty name"));
        assert_eq!(color(&offline, "Empty name"), color(&offline, "Filled name"));
        assert!(online.hit_regions.iter().any(|hit| hit.action == "view:edit"));
        assert!(!offline.hit_regions.iter().any(|hit| hit.action == "view:edit"));
    }

    #[test]
    fn keyed_list_actions_follow_records_when_groups_reorder() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let view: PluginView = serde_json::from_value(json!({
            "id":"devices","title":"Devices","data":{"rows":"records.rows"},
            "spec":{"sections":[{"kind":"section","children":[{
                "kind":"list","source":"$doc.rows","key":"$item.id","group_by":"$item.room","empty":"No devices",
                "template":{"kind":"item","title":"{$item.id}","action":{"kind":"compose","text":"{$item.id}"}}
            }]}]}
        })).unwrap();
        let first = json!({"id":"lamp/1","room":"Office"});
        let second = json!({"id":"fan","room":"Attic"});
        let mut keys = BTreeMap::new();
        for rows in [[first.clone(), second.clone()], [second, first]] {
            app.state.plugin_view_data.insert("studio".into(), json!({"recent_records":{"rows":rows}}));
            app.page_frame = PageFrame::default();
            draw(&mut app, view.clone(), false);
            assert_eq!(app.page_frame.actions.len(), 2);
            for action in &app.page_frame.actions {
                let record = action.item.as_ref().unwrap()["id"].as_str().unwrap();
                let prior = keys.insert(record.to_owned(), action.id.clone());
                assert!(prior.is_none_or(|prior| action.id == prior));
            }
        }
        assert_ne!(keys["lamp/1"], keys["fan"]);
    }

    #[test]
    fn blank_and_unknown_leading_icons_keep_list_titles_aligned() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.state.plugin_view_data.insert("studio".into(), json!({"recent_records":{"rows":[
            {"title":"Known","icon":"power"}, {"title":"Unknown","icon":"typo"}, {"title":"Blank","icon":""}
        ]}}));
        for status in [None, Some("busy")] {
            let template = json!({"kind":"item","title":"{$item.title}","leading":"{$item.icon}","status":status});
            let view = serde_json::from_value(json!({"id":"devices","title":"Devices","data":{"rows":"records.rows"},
                "spec":{"sections":[{"kind":"section","children":[
                    {"kind":"list","source":"$doc.rows","template":template}
                ]}]}
            })).unwrap();
            let scene = draw(&mut app, view, false);
            let titles: Vec<_> = scene.commands.iter().filter_map(|cmd| match cmd {
                DrawCommand::Text { x, text, .. } if matches!(text.as_str(), "Known" | "Unknown" | "Blank") => Some(*x),
                _ => None,
            }).collect();
            assert_eq!(titles, [if status.is_some() { 56.0 } else { 40.0 }; 3]);
            assert_eq!(scene.commands.iter().filter(|cmd| matches!(cmd, DrawCommand::Icon { id: IconId::Power, .. })).count(), 1);
        }
    }

    #[test]
    fn stopped_plugin_with_no_updates_has_a_clock_independent_notice() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.state.connection = crate::state::ConnectionStatus::Connected;
        let view = serde_json::from_value(json!({"id":"devices","title":"Devices","spec":{"sections":[
            {"kind":"section","children":[{"kind":"item","title":"Lamp"}]}
        ]}})).unwrap();
        app.state.register_plugin_entry(crate::state::PluginRegistration {
            plugin_id: "studio".into(), content_hash: "test".into(), views: vec![view],
            service_health: Some(ServiceHealthView::Stopped), ..Default::default()
        });
        app.right_stage = crate::inspector::RightStageMode::PluginPanel {
            plugin_id: "studio".into(), view_id: "devices".into(), param: None,
        };
        for clock in [60_000, 180_000] {
            app.local_clock_ms = clock;
            let frame = app.render_frame(1440.0, 900.0, 2.0);
            let notices: Vec<_> = frame.scene.commands.iter().filter_map(|cmd| match cmd {
                DrawCommand::Text { text, .. } if text.starts_with("Not ") => Some(text.as_str()),
                _ => None,
            }).collect();
            assert_eq!(notices, ["Not running"]);
        }
    }

    #[test]
    fn tile_contain_track_touch_and_canvas_anchor_share_the_real_components() {
        let mut app = crate::app::VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let hash = "ab".repeat(32);
        app.state.plugin_view_data.insert("studio".into(), json!({"recent_records":{"images":[{"title":"One","hash":hash}]}}));
        let view = serde_json::from_value(json!({
            "id":"gallery","title":"Gallery","data":{"images":"records.images"},"spec":{"sections":[
                {"kind":"section","children":[
                    {"kind":"field","label":"Guidance","control":{"kind":"number","value":"4","min":1,"max":10,
                        "on_change":{"kind":"set_local","key":"g"}}},
                    {"kind":"list","layout":"tiles","source":"$doc.images",
                        "template":{"kind":"item","title":"{$item.title}","image":"{$item.hash}"}}
                ]}
            ]}
        })).unwrap();
        let scene = draw(&mut app, view, false);
        assert!(scene.commands.iter().any(|cmd| matches!(cmd, DrawCommand::Image { rect, cover: false, .. } if rect.w == rect.h)));
        let slide = scene.hit_regions.iter().find(|r| r.action == "view:slide").unwrap();
        assert_eq!(slide.rect.h, 44.0);
        assert!(scene.commands.iter().any(|cmd| matches!(cmd, DrawCommand::FillRect { rect, .. } if rect.w == 1.5 && rect.h == 12.0)));

        app.state.session = Some(vf_harness_proto::tree::SessionMeta {
            uid: "session".into(), title: "Test".into(), workspace_root: "/workspace".into(),
            active_branch: "main".into(), created_ms: 0, archived: false,
        });
        let scene = draw(&mut app, PluginView {
            id: "canvas".into(), title: "Canvas".into(), kind: ViewKind::Canvas, param: None, data: Default::default(),
            spec: None, entrypoint: Some("surfaces/canvas.html".into()),
        }, false);
        assert!(scene.dom_anchors.iter().any(|a| a.visible && matches!(&a.kind,
            DomAnchorKind::SurfaceIframe { entrypoint, .. } if entrypoint == "/plugins/studio/surfaces/canvas.html")));
    }
}
