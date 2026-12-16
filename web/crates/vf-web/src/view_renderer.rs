use std::{borrow::Cow, collections::{BTreeMap, BTreeSet}, sync::Arc};

use serde_json::{Value, json};
use vf_gpui::{anchor::DomAnchor, layout::Rect, scene::{IconId, SceneBuilder}, text::TextMeasurer};
use vf_harness_proto::{
    events::ServiceHealthView,
    expr::{EvalBudget, EvalContext, eval_expr},
    view::{ChoiceOption, ItemStatus, ListLayout, PluginView, ViewAction, ViewNode, image_aspect, view_text},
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
    pub plugin_title: String,
    pub target_title: String,
    pub button_label: Option<String>,
}

#[derive(Clone, Copy)]
pub(crate) enum InputKind {
    Text { multiline: bool },
    Number { min: Option<f64>, max: Option<f64>, step: f64, track: Option<Rect> },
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
    pub focus: Option<String>,
    pub edit: Option<(ViewButtonAction, String)>,
    pub drag: Option<(ViewButtonAction, f64)>,
}

#[derive(Default)]
pub(crate) struct PageFrame {
    pub actions: Vec<ViewButtonAction>,
    pub busy: bool,
    pub choice_scroll: Option<(Rect, f32)>,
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
        let doc = Arc::new(document(self.state, self.plugin, self.view, self.param));
        let title = self.view.resolved_title(&EvalContext { doc: &doc, local, item: None }).into_owned();
        let plugin_title = self.state.plugin_registrations.get(self.plugin).map_or(self.plugin, |plugin| plugin.title());
        frame.receipts = self.view.data.values().any(|source| source == "receipts");
        let mut draw = Draw {
            scene, pal, measure, plates, frame, page: self, doc, local, instance: instance_id, body, menu: None,
            title, item_title: None, plugin_title,
        };
        draw.scene.push_clip(body);
        let mut y = body.y + 14.0 - scroll;
        let full = (body.w - 32.0).max(1.0);
        let w = if self.stage { full.min(crate::tokens::PROSE_MAX_W) } else { full };
        let x = body.x + 16.0 + if self.stage && !has_tiles(self.view) { (full - w) * 0.5 } else { 0.0 };
        for (i, section) in spec.sections.iter().enumerate() {
            let ViewNode::Section { title, actions, children, collapsible } = section else { continue };
            let id = format!("s{i}");
            let title = title.as_deref().map_or(String::new(), |s| draw.text(s, None));
            let closed = local[&id].as_bool().unwrap_or(false);
            if *collapsible || !title.is_empty() || !actions.is_empty() {
                let bar_w = if section_has_tiles(section) { full } else { w };
                let touch = self.narrow || self.coarse;
                let global_actions = self.global && !actions.is_empty();
                let action_h = if global_actions && touch { 44.0 } else { ui::row::SECTION_BAR_HEIGHT };
                let limit = bar_w / (actions.len() as f32 + 0.5);
                let widths: Vec<_> = actions.iter().map(|control| {
                    let preferred = draw.control_width(control, None);
                    if global_actions { preferred.max(if touch { 44.0 } else { 0.0 }) }
                    else { preferred.min(limit) }
                }).collect();
                let actions_w = widths.iter().map(|width| width + 6.0).sum::<f32>();
                let title_w = measure.measure_width(&title, TypeRole::Ui.metrics().size, false) + 32.0;
                let split = global_actions && actions_w + title_w > bar_w;
                let mut right = x + bar_w;
                let actions_y = y + if split { ui::row::SECTION_BAR_STRIDE } else { 0.0 };
                for (j, (control, width)) in actions.iter().zip(widths).enumerate().rev() {
                    let width = if global_actions && actions_w > bar_w { width * bar_w / actions_w } else { width };
                    right -= width;
                    draw.control(control, Rect::new(right, actions_y, width, action_h), &format!("{id}/a{j}"), None);
                    right -= 6.0;
                }
                let title_w = if split { bar_w } else { (right - x).max(0.0) };
                ui::row::section_bar(draw.scene, pal, Rect::new(x, y, title_w, if split { ui::row::SECTION_BAR_HEIGHT } else { action_h }),
                    &title, collapsible.then_some((id.as_str(), closed)), touch);
                y = actions_y + (action_h + 8.0).max(ui::row::SECTION_BAR_STRIDE);
            }
            if !closed {
                let row_h = if self.narrow || self.coarse { 44.0 } else { 32.0 };
                for (j, node) in children.iter().enumerate() {
                    let gap = if matches!(node, ViewNode::Field { .. } | ViewNode::Input { .. }) { 16.0 } else { 4.0 };
                    let width = if matches!(node, ViewNode::List { layout: ListLayout::Tiles, .. }) { full } else { w };
                    y += draw.node(node, Rect::new(x, y, width, row_h), &format!("{id}/{j}")) + gap;
                }
            }
            y += 12.0;
        }
        if self.view.data.iter().any(|(alias, source)| source.starts_with("records.")
            && draw.doc[alias].as_array().is_some_and(|records| records.len() == 64)) {
            ui::row::section_header(draw.scene, pal, Rect::new(x, y, w, 24.0), "Showing the latest 64");
            y += 28.0;
        }
        draw.scene.pop_clip();
        if let Some((rect, rows)) = draw.menu.take() {
            let segments: Vec<_> = rows.iter().map(|(label, key, _)| (label.as_str(), key.as_str())).collect();
            draw.frame.choice_scroll = Some(ui::row::choice_menu(draw.scene, pal, draw.plates, body, rect, &segments,
                self.narrow || self.coarse, self.interaction.menu_scroll, |i| rows[i].2));
        }
        (y + scroll - body.bottom()).max(0.0)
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
    menu: Option<(Rect, Vec<(String, String, bool)>)>,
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
        if action.is_invoke() && (self.page.invokes_disabled() || self.busy(id)) { return false; }
        self.frame.actions.push(ViewButtonAction {
            id: id.to_owned(), plugin_id: self.page.plugin.to_owned(), instance_id: self.instance.clone(),
            action: action.clone(), doc: self.doc.clone(), item: item.cloned(), value, input,
            plugin_title: self.plugin_title.into(), target_title: self.item_title.as_ref().unwrap_or(&self.title).clone(),
            button_label: None,
        });
        true
    }

    fn busy(&mut self, id: &str) -> bool {
        let busy = self.page.busy_action == Some((self.instance.as_str(), id));
        self.frame.busy |= busy;
        busy
    }

    fn node(&mut self, node: &ViewNode, rect: Rect, id: &str) -> f32 {
        match node {
            ViewNode::List { source, layout, key, empty, group_by, template } => {
                let items = self.value(source, None);
                let mut group_indices = BTreeMap::new();
                let mut groups = Vec::<(String, Vec<(String, &Value)>)>::new();
                let mut identities = BTreeSet::new();
                for (i, item) in items.as_array().into_iter().flatten().enumerate() {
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
                    groups[index].1.push((identity, item));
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
                    for (i, (key, item)) in rows.iter().enumerate() {
                        let cell = Rect::new(rect.x + (i % columns) as f32 * (w + 8.0), y + (i / columns) as f32 * h, w, h);
                        let id = format!("{id}/{key}");
                        if key.starts_with("key:") {
                            if self.page.anchor == Some(&id) { self.frame.anchor_position = Some(cell.y); }
                            if self.frame.first_visible.is_none() && cell.intersect(self.body).h > 0.0 {
                                self.frame.first_visible = Some((id.clone(), cell.y));
                            }
                        }
                        if cell.intersect(self.body).h > 0.0 {
                            self.item(template, cell, &id, Some(item), tiles);
                        }
                    }
                    y += h * rows.len().div_ceil(columns) as f32;
                }
                y - rect.y
            }
            ViewNode::Item { .. } => self.item(node, Rect { h: rect.h.max(42.0), ..rect }, id, None, false),
            ViewNode::Field { label, control } => {
                let multiline = matches!(control.as_ref(), ViewNode::Input { multiline: true, .. });
                let width = if multiline { (rect.w * 0.68).max(160.0) } else { self.control_width(control, None) }.min(rect.w);
                let title = self.text(label, None);
                let stretch = matches!(control.as_ref(), ViewNode::Choice { .. } | ViewNode::Number { .. } | ViewNode::Input { .. });
                let mut face = ui::row::field_row_layout(self.scene, self.pal, self.measure, rect, &title, width, stretch, self.page.narrow);
                if multiline { face.h = 92.0; }
                self.control(control, face, id, None);
                face.bottom() - rect.y
            }
            ViewNode::Image { src, aspect } => {
                let hash = self.text(src, None);
                let rect = Rect { h: rect.w / aspect.as_deref().and_then(image_aspect).unwrap_or(1.6), ..rect };
                let hit = (!hash.is_empty()).then(|| ButtonHit::new("view:image", &hash));
                if aspect.is_some() { ui::media::thumb_contain(self.scene, self.pal, rect, &hash, hit); }
                else { ui::media::thumb(self.scene, self.pal, rect, &hash, hit); }
                rect.h
            }
            ViewNode::Input { multiline, .. } => {
                let rect = if *multiline { Rect { h: 92.0, ..rect } } else { rect };
                self.control(node, rect, id, None);
                rect.h
            }
            _ => 0.0,
        }
    }

    fn item(&mut self, node: &ViewNode, rect: Rect, id: &str, item: Option<&Value>, tile: bool) -> f32 {
        let ViewNode::Item { title, subtitle, image, status, leading, value, progress, progress_text, action, trailing } = node else { return 0.0 };
        let original = rect;
        let title = self.text(title, item);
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
        let mut rect = rect;
        if tile {
            let image_rect = Rect { h: rect.w, ..rect };
            let hash = image.as_deref().map_or(String::new(), |s| self.text(s, item));
            ui::row::tile_card(self.scene, self.pal, image_rect, &hash);
            if act { ui::hit(self.scene, image_rect, "view:button", id); }
            else if !hash.is_empty() { ui::hit(self.scene, image_rect, "view:image", hash); }
            rect.y += rect.w + 2.0;
            rect.h -= rect.w + 2.0;
        }
        let control_w = trailing.as_ref().map_or(0.0, |node| self.control_width(node, item).min(rect.w * 0.55));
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
        ui::row::list_row(self.scene, self.pal, self.measure, rect, ButtonHit::new(if act { "view:button" } else { "" }, id),
            ui::row::ListRow { title: &title, subtitle: &subtitle, progress, progress_text: &progress_text,
                inactive: matches!(dot, Some(StatusDot::Inactive)), leading, detail: None, process_count: None,
                value: &value, status: None, trailing: None,
                external: action.as_ref().is_some_and(ViewAction::opens_url), emphasis: true, selected: false, hovered: false, control_w });
        if let Some(node) = trailing {
            self.control(node, Rect::new(rect.right() - control_w, rect.y, control_w, rect.h), &format!("{id}/control"), item);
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

    fn control_width(&self, node: &ViewNode, item: Option<&Value>) -> f32 {
        match node {
            ViewNode::Toggle { .. } => 44.0,
            ViewNode::Button { label, action, primary } => {
                ui::button::button_width(self.measure, &self.text(label, item), TypeRole::Ui.metrics(), 5.0)
                    + if action.opens_url() { 16.0 } else { 0.0 }
                    + if self.page.compose_new_session && *primary && matches!(action, ViewAction::Compose { .. }) {
                        ui::button::button_width(self.measure, "In new session", TypeRole::Ui.metrics(), 5.0) + 6.0
                    } else { 0.0 }
            }
            ViewNode::Number { .. } | ViewNode::Input { .. } => 160.0,
            ViewNode::Choice { options, options_source, multiple: false, .. } => {
                let options = self.choices(options, options_source.as_deref(), item);
                if (1..=4).contains(&options.len()) && options.iter().all(|o| o.label.chars().count() <= 12) {
                    let labels: Vec<_> = options.iter().map(|option| option.label.as_str()).collect();
                    ui::toggle::segmented_width(self.measure, &labels).max(100.0)
                } else { 114.0 }
            }
            _ => 114.0,
        }
    }

    fn control(&mut self, node: &ViewNode, rect: Rect, id: &str, item: Option<&Value>) {
        let pal = self.pal;
        let cy = rect.y + rect.h * 0.5;
        let touch = self.page.narrow || self.page.coarse;
        let target = ui::row::page_control_target(rect, touch);
        match node {
            ViewNode::Button { label, action, primary } => {
                let label = self.text(label, item);
                let enabled = self.bind(id, action, item, Value::Null, None);
                if enabled { self.frame.actions.last_mut().unwrap().button_label = Some(label.clone()); }
                let mut style = if *primary { ButtonKind::Primary } else { ButtonKind::Secondary }.style().disabled(!enabled);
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
                        ButtonHit { target: Some(ui::row::page_control_target(first, touch)), ..ButtonHit::new("view:button", id) });
                    ui::button::page_button(self.scene, pal, second, secondary,
                        "In new session", false, ButtonHit { target: Some(ui::row::page_control_target(second, touch)),
                            ..ButtonHit::new("view:compose_new", id) });
                } else {
                    let hit = ButtonHit { target: Some(target), ..ButtonHit::new("view:button", id) };
                    ui::button::page_button(self.scene, pal, rect, style, &label, action.opens_url(), hit);
                }
            }
            ViewNode::Toggle { value, on_change } => {
                let on = self.value(value, item).as_bool().unwrap_or_default();
                let enabled = self.bind(id, on_change, item, json!(!on), None);
                ui::toggle::switch(self.scene, pal, ControlSurface::Paper, rect.right(), cy, if on { 1.0 } else { 0.0 }, if enabled { 1.0 } else { 0.42 });
                ui::hit(self.scene, target, if enabled { "view:button" } else { "" }, id);
            }
            ViewNode::Choice { value, options, options_source, on_change, multiple } => {
                let options = self.choices(options, options_source.as_deref(), item);
                let value = self.value(value, item);
                let selected = |option: &str| {
                    value.as_str() == Some(option) || value.as_array().is_some_and(|values| values.iter().any(|v| v == option))
                };
                let picked = options.iter().position(|o| selected(&o.value));
                let mut labels = Vec::new();
                let mut keys = Vec::new();
                for (i, option) in options.iter().enumerate() {
                    keys.push(format!("{id}/{i}"));
                    labels.push(option.label.as_str());
                }
                let enabled = !options.is_empty() && !(on_change.is_invoke()
                    && (self.page.invokes_disabled() || keys.iter().any(|key| self.busy(key))));
                let segments: Vec<_> = labels.iter().zip(&keys).map(|(label, key)| (*label, key.as_str())).collect();
                if !multiple && (1..=4).contains(&options.len()) && ui::toggle::segmented_width(self.measure, &labels) <= rect.w
                    && labels.iter().all(|s| s.chars().count() <= 12)
                {
                    let chosen = picked.unwrap_or_default();
                    let first_hit = self.scene.hit_count();
                    ui::toggle::segmented(self.scene, pal, ControlSurface::Paper, self.measure, rect.right(), cy, &segments,
                        picked.unwrap_or(usize::MAX), chosen as f32, if enabled { "view:button" } else { "" });
                    if touch {
                        self.scene.retain_hits_from(first_hit, |hit| {
                            hit.rect.y = target.y;
                            hit.rect.h = target.h;
                            true
                        });
                    }
                } else {
                    let label = if *multiple && picked.is_some() {
                        options.iter().filter(|o| selected(&o.value)).map(|o| o.label.as_str()).collect::<Vec<_>>().join(", ")
                    } else { picked.map_or(if options.is_empty() { "No options" } else { "Choose" }, |i| options[i].label.as_str()).to_owned() };
                    let open = enabled && self.page.interaction.menu.as_deref() == Some(id);
                    ui::chip::choice_chip(self.scene, pal, rect, &label, open);
                    ui::hit(self.scene, target, if enabled { "view:menu" } else { "" }, id);
                    if !open { return; }
                    self.menu = Some((rect, options.iter().zip(&keys).map(|(o, key)| {
                        (o.label.clone(), key.clone(), selected(&o.value))
                    }).collect()));
                }
                for (i, option) in options.iter().enumerate() {
                    let next = if *multiple {
                        let mut next = value.as_array().cloned().unwrap_or_default();
                        if selected(&option.value) { next.retain(|v| v != option.value.as_str()); }
                        else { next.push(json!(option.value)); }
                        Value::Array(next)
                    } else { json!(option.value) };
                    self.bind(&keys[i], on_change, item, next, None);
                }
            }
            ViewNode::Input { value, placeholder, multiline, mono, on_submit } => {
                let value = self.value(value, item);
                let enabled = self.bind(id, on_submit, item, value.clone(), Some(InputKind::Text { multiline: *multiline }));
                self.text_field(rect, id, value.as_str().unwrap_or_default(), placeholder.as_deref().unwrap_or(""), enabled, *mono, *multiline);
            }
            ViewNode::Number { value, min, max, step, unit, on_change } => {
                let value = self.value(value, item);
                let step = step.filter(|s| *s > 0.0 && s.is_finite()).unwrap_or(1.0);
                let bounded = min.zip(*max).filter(|(lo, hi)| hi > lo && (hi - lo) / step <= 200.0);
                let track = bounded.map(|_| ui::input::number_track(rect));
                let kind = InputKind::Number { min: *min, max: *max, step, track };
                let enabled = self.bind(id, on_change, item, value.clone(), Some(kind));
                let n = self.page.interaction.drag.as_ref().filter(|(act, _)| act.id == id).map(|(_, value)| *value)
                    .or_else(|| value.as_f64()).unwrap_or(min.unwrap_or_default());
                let unit = unit.as_deref().map_or(String::new(), |s| self.text(s, item));
                let text = if unit.is_empty() { n.to_string() } else { format!("{n} {unit}") };
                let editing = self.page.interaction.edit.as_ref().is_some_and(|(act, _)| act.id == id);
                if let Some((lo, hi)) = bounded.filter(|_| !editing) {
                    ui::input::number_field(self.scene, pal, rect, ((n - lo) / (hi - lo)).clamp(0.0, 1.0) as f32, &text, id,
                        enabled, self.page.interaction.focus.as_deref() == Some(id));
                    let value_rect = Rect::new(rect.right() - 56.0, rect.y, 56.0, rect.h);
                    ui::hit(self.scene, Rect { w: rect.w - 56.0, ..rect }, if enabled { "view:slide" } else { "" }, id);
                    ui::hit(self.scene, value_rect, if enabled { "view:edit" } else { "" }, id);
                } else {
                    self.text_field(rect, id, &text, "", enabled, true, false);
                }
            }
            _ => {}
        }
    }

    fn text_field(&mut self, rect: Rect, id: &str, value: &str, placeholder: &str, enabled: bool, mono: bool, multiline: bool) {
        let edit = self.page.interaction.edit.as_ref().filter(|(act, _)| enabled && act.id == id);
        let text = edit.map_or(value, |(_, draft)| draft);
        ui::input::page_text_field(self.scene, self.pal, self.measure, rect, id, text, placeholder, edit.is_some(), !enabled, mono, multiline);
        ui::hit(self.scene, rect, if enabled { "view:edit" } else { "" }, id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::{anchor::DomAnchorKind, scene::DrawCommand, text::CachedTextMeasurer};
    use vf_harness_proto::view::ViewKind;

    fn draw(app: &mut crate::app::VfWebApp, view: PluginView, offline: bool) -> vf_gpui::scene::SceneFrame {
        let mut scene = SceneBuilder::new(390.0, 844.0, 2.0);
        Page {
            global: false, invokes_available: true, compose_new_session: false,
            state: &app.state, interaction: &app.page_interaction, plugin: "studio", view: &view,
            param: None, offline, offline_since_ms: None, obscured: false, narrow: true, coarse: false, now_ms: 0,
            local_ms: 0, service: None, stage: false, anchor: None, busy_action: None,
        }.render(&mut scene, &Palette2026::light(), &CachedTextMeasurer::new(), Rect::new(0.0, 44.0, 390.0, 800.0),
            0.0, &mut ui::surface::Plates::default(), &mut app.page_frame);
        scene.finish()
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
