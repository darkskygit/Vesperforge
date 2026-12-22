use std::{collections::{BTreeMap, BTreeSet}, sync::Arc};
use serde::Deserialize;
use crate::tokens::RectExt;
use super::*;

#[derive(Clone)]
pub(crate) struct QueryPlan {
    pub id: String,
    pub tool: String,
    pub args: Value,
    pub height: f32,
    pub key: Option<String>,
    pub group_by: Option<String>,
    pub doc: Arc<Value>,
    pub local: Value,
    pub near_end: bool,
    pub anchor: Option<(String, f32)>,
    pub expansion: Option<(String, f32)>,
    pub sidebar: bool,
    pub sources: Vec<String>,
}

#[derive(Default)]
pub(crate) struct QueryPage {
    pending: Option<(String, bool)>,
    plan: Option<QueryPlan>,
    dirty: bool,
    pub failed: Option<bool>,
    retry: bool,
    folded_headers: BTreeSet<String>,
    groups: Vec<QueryGroup>,
    pub entries: Vec<QueryEntry>,
    pub indices: BTreeMap<String, usize>,
    pub cursor: Option<String>,
    pub collapsed: BTreeSet<String>,
    pub focused: Option<String>,
    pub selected: BTreeSet<String>,
    pub total: Option<usize>,
}

pub(crate) struct QueryEntry {
    pub key: String,
    pub item: Option<Value>,
    pub top: f32,
    pub header: Option<usize>,
    pub count: Option<usize>,
}

impl QueryEntry {
    pub fn height(&self, row: f32) -> f32 { if self.item.is_some() { row } else { 32.0 } }
}

impl QueryPage {
    pub(super) fn invalidate(&mut self, patch: &PluginViewPatch) {
        let collection = self.plan.as_ref().and_then(|plan| plan.args["collection"].as_str());
        let Some(plan) = &self.plan else { return; };
        let has_binding = |kind: &str, key: &str| plan.sources.iter().any(|source| {
            source.split_once('.') == Some((kind, key))
        });
        let affects = patch.live_state.keys().any(|key| has_binding("state", key))
            || patch.records.keys().any(|key| has_binding("records", key))
            || !(patch.media_receipts.is_empty() && patch.task_receipts.is_empty()) && plan.sources.iter().any(|source| source == "receipts.media")
            || patch.docs.keys().any(|key| collection == Some(key) || has_binding("docs", &format!("workspace.{key}")))
            || patch.user_docs.keys().any(|key| collection == Some(key) || has_binding("docs", &format!("user.{key}")));
        if affects {
            self.dirty = true;
            self.pending = None;
        }
    }
    pub fn height(&self, row: f32) -> f32 {
        self.entries.last().map_or(0.0, |entry| entry.top + entry.height(row))
    }
    fn apply(&mut self, plan: &QueryPlan, reply: QueryReply, append: bool) {
        if !append {
            self.entries.clear();
            self.indices.clear();
            self.folded_headers.clear();
        }
        let mut top = self.height(plan.height);
        let mut header = self.entries.last().and_then(|entry| entry.header);
        let key_of = |value: &Value| value.as_str().map(str::to_owned)
            .or_else(|| value.is_number().then(|| value.to_string()));
        if !append || !reply.groups.is_empty() { self.groups = reply.groups; }
        let groups = self.groups.clone();
        let ranks: BTreeMap<_, _> = groups.iter().enumerate().map(|(i, group)| (group.group.as_str(), i)).collect();
        let mut next_group = 0;
        let add_header = |page: &mut Self, key: String, top: &mut f32, count: Option<usize>| {
            let index = page.entries.len();
            page.entries.push(QueryEntry { key, top: *top, item: None, header: Some(index), count });
            *top += 32.0;
            index
        };
        let add_folded = |page: &mut Self, group: &QueryGroup, top: &mut f32, header: &mut Option<usize>| {
            if page.collapsed.contains(&group.group) && page.folded_headers.insert(group.group.clone()) {
                *header = Some(add_header(page, group.group.clone(), top, Some(group.count)));
            }
        };
        for (pinned, item) in reply.pinned_selected.into_iter().map(|item| (true, item))
            .chain(reply.items.into_iter().map(|item| (false, item))) {
            let context = EvalContext { doc: &plan.doc, local: &plan.local, item: Some(&item) };
            let bound = plan.key.as_deref().map(|expr| eval_expr(expr, &context, &EvalBudget::default()).unwrap_or_default());
            let Some(key) = bound.as_ref().and_then(key_of).or_else(|| key_of(&item["key"])).or_else(|| key_of(&item["id"])) else { continue; };
            if !pinned && let Some(expr) = &plan.group_by {
                let value = eval_expr(expr, &context, &EvalBudget::default()).unwrap_or_default();
                if let Some(group) = key_of(&value).or_else(|| key_of(&value["key"])) {
                    let rank = ranks.get(group.as_str()).copied();
                    if let Some(rank) = rank.filter(|rank| *rank >= next_group) {
                        for skipped in &groups[next_group..rank] { add_folded(self, skipped, &mut top, &mut header); }
                        next_group = rank + 1;
                    }
                    let count = rank.map(|rank| groups[rank].count).or_else(|| reply.group_counts.get(&group).copied());
                    let folded = self.collapsed.contains(&group);
                    let needs_header = if folded { self.folded_headers.insert(group.clone()) }
                        else { header.is_none_or(|h| self.entries[h].key != group) };
                    if needs_header { header = Some(add_header(self, group, &mut top, count)); }
                    if folded { continue; }
                }
            }
            if self.indices.contains_key(&key) { continue; }
            self.indices.insert(key.clone(), self.entries.len());
            self.entries.push(QueryEntry { key, item: Some(item), top, header, count:None });
            top += plan.height;
        }
        if reply.next_cursor.is_none() {
            for group in &groups[next_group..] { add_folded(self, group, &mut top, &mut header); }
        }
        self.total = Some(reply.total);
        self.cursor = reply.next_cursor.filter(|cursor| !append || self.cursor.as_ref() != Some(cursor));
    }
}

#[derive(Clone, Deserialize)]
struct QueryGroup {
    #[serde(alias = "key", alias = "id")]
    group: String,
    count: usize,
}
#[derive(Deserialize)]
struct QueryReply {
    items: Vec<Value>,
    #[serde(default)]
    pinned_selected: Vec<Value>,
    total: usize,
    next_cursor: Option<String>,
    #[serde(default)]
    groups: Vec<QueryGroup>,
    #[serde(default)]
    group_counts: BTreeMap<String, usize>,
}

fn query_payload(payload: &Value) -> Option<QueryReply> {
    if payload["is_error"] == true { return None; }
    match payload.get("content").unwrap_or(payload) {
        Value::String(text) => serde_json::from_str(text).ok(),
        body => serde_json::from_value(body.clone()).ok(),
    }
}

impl VfWebApp {
    fn query_address(&self) -> Option<(String, String, String)> {
        if self.state.connection != ConnectionStatus::Connected || self.address_loading { return None; }
        let (session, plugin, view, param) = match &self.global.route {
            Some(crate::global_stage::GlobalRoute::Page { plugin, view, param }) if self.global.catalog_loaded =>
                (String::new(), plugin, view, param),
            None => match &self.right_stage {
                RightStageMode::PluginPanel { plugin_id, view_id, param } =>
                    (self.state.session.as_ref()?.uid.clone(), plugin_id, view_id, param),
                _ => return None,
            },
            _ => return None,
        };
        let registration = self.state.plugin_registrations.get(plugin)?;
        self.state.plugin_enabled(plugin).then(|| (session, instance(plugin, view, param.as_deref()), registration.content_hash.clone()))
    }

    pub(super) fn finish_queries(&mut self) {
        let Some(address) = self.query_address() else {
            self.plugin_views.queries.clear();
            return;
        };
        if self.plugin_views.query_address.as_ref() != Some(&address) {
            self.plugin_views.queries.clear();
            self.plugin_views.query_address = Some(address.clone());
        }
        let Some(plugin_id) = self.active_plugin().map(str::to_owned) else { return; };
        for plan in std::mem::take(&mut self.page_frame.queries) {
            let cache = self.plugin_views.queries.entry(plan.id.clone()).or_default();
            let changed = cache.plan.as_ref().is_none_or(|old| old.args != plan.args || old.tool != plan.tool);
            let refresh = std::mem::take(&mut cache.dirty);
            let retry = std::mem::take(&mut cache.retry).then(|| cache.failed.take()).flatten();
            let append = !changed && !refresh && retry.unwrap_or(cache.total.is_some());
            let send = changed || refresh || retry.is_some()
                || append && cache.failed.is_none() && cache.pending.is_none() && plan.near_end && cache.cursor.is_some();
            if send {
                cache.failed = None;
                let request = self.state.next_op_id();
                let mut args = plan.args.clone();
                if append { args["cursor"] = json!(cache.cursor); }
                if refresh && !changed && let Some((key, _)) = &plan.anchor { args["anchor_item_key"] = json!(key); }
                cache.pending = Some((request.clone(), append));
                self.frame_intents.push(ClientIntent::PluginQuery {
                    session_uid: address.0.clone(), plugin_id: plugin_id.clone(), request, tool: plan.tool.clone(), args,
                });
            }
            cache.plan = Some(plan);
        }
    }

    pub(super) fn query_reply(&mut self, request: &str, status: u16, payload: &Value) {
        if self.query_address().as_ref() != self.plugin_views.query_address.as_ref() { return; }
        let Some(cache) = self.plugin_views.queries.values_mut().find(|page|
            page.pending.as_ref().is_some_and(|(id, _)| id == request)) else { return; };
        if status == 401 {
            self.plugin_views.queries.clear();
            return;
        }
        let (_, append) = cache.pending.take().unwrap();
        let Some(plan) = cache.plan.clone() else { return; };
        let Some(reply) = (status == 200).then(|| query_payload(payload)).flatten() else {
            cache.failed = Some(append);
            self.needs_rerender = true;
            return;
        };
        cache.apply(&plan, reply, append);
        if !append && self.page_interaction.detail_back.is_none()
            && let Some((key, old_top)) = &plan.anchor && let Some(index) = cache.indices.get(key) {
            let extra = plan.expansion.as_ref().and_then(|(key, height)| cache.indices.get(key)
                .filter(|at| *at < index).map(|_| *height)).unwrap_or_default();
            let delta = cache.entries[*index].top + extra - old_top;
            self.scroll_query_by(plan.sidebar, delta);
        }
        self.needs_rerender = true;
    }

    pub(crate) fn activate_query_row(&mut self, payload: &str, intents: &mut Vec<ClientIntent>) {
        let Some((id, key)) = payload.split_once("/row/") else { return; };
        let Some(page) = self.plugin_views.queries.get_mut(id) else { return; };
        if !page.indices.contains_key(key) { return; }
        page.focused = Some(key.into());
        self.page_interaction.query_focus = Some(id.into());
        self.page_interaction.focus = None;
        if id.starts_with("list") { self.open_collection_detail(); }
        if let Some(action) = self.page_action(payload) { self.activate_view_action(action, intents); }
    }

    pub(crate) fn open_collection_detail(&mut self) {
        if self.page_frame.narrow_detail && self.page_interaction.detail_back.is_none() {
            let scroll = if self.global.route.is_some() { &mut self.global.scroll } else { &mut self.diff_scroll_y };
            self.page_interaction.detail_back = Some(std::mem::take(scroll));
        }
    }

    pub(crate) fn close_collection_detail(&mut self) -> bool {
        let Some(scroll) = self.page_interaction.detail_back.take() else { return false; };
        if self.global.route.is_some() { self.global.scroll = scroll; } else { self.diff_scroll_y = scroll; }
        true
    }

    pub(crate) fn dismiss_stage_drawer(&mut self, intents: &mut Vec<ClientIntent>) {
        self.page_interaction.drawer_closed = self.page_frame.drawer_key.clone();
        self.page_interaction.drawer_offset = 0.0;
        if let Some(action) = self.page_action("drawer/dismiss") { self.activate_view_action(action, intents); }
    }

    pub(crate) fn escape_query_layer(&mut self, intents: &mut Vec<ClientIntent>) -> bool {
        if self.page_frame.drawer_open {
            self.dismiss_stage_drawer(intents);
            return true;
        }
        if let Some(id) = self.page_interaction.query_search.take()
            && let Some(mut action) = self.page_action(&id)
            && action.value.as_str().is_some_and(|value| !value.is_empty())
            && let Some(on_change) = action.on_change.take() {
            action.value = json!("");
            action.action = on_change;
            self.activate_view_action(action, intents);
            return true;
        }
        if self.plugin_views.queries.values_mut().any(|page| !page.selected.is_empty()) {
            for page in self.plugin_views.queries.values_mut() { page.selected.clear(); }
            return true;
        }
        self.close_collection_detail() || self.page_interaction.query_focus.take().is_some()
    }

    pub(crate) fn toggle_query_selection(&mut self, payload: &str) {
        if let Some((id, key)) = payload.split_once("/row/")
            && let Some(page) = self.plugin_views.queries.get_mut(id)
            && page.indices.contains_key(key) {
            if !page.selected.remove(key) { page.selected.insert(key.into()); }
            self.page_interaction.query_focus = Some(id.into());
        }
    }

    pub(crate) fn query_key(&mut self, key: &str, intents: &mut Vec<ClientIntent>) -> bool {
        if self.page_interaction.edit.is_some() || self.page_interaction.menu.is_some() { return false; }
        if self.page_interaction.focus.is_some() { return false; }
        let Some(id) = self.page_interaction.query_focus.clone() else { return false; };
        if key == "/" && let Some(search) = self.page_frame.actions.iter()
            .find(|action| matches!(action.input, Some(crate::view_renderer::InputKind::Text { multiline: false }))
                && action.on_change.is_some()).map(|action| action.id.clone()) {
            self.page_interaction.query_search = Some(search.clone());
            self.handle_hit_action("view:edit", &search, intents);
            return true;
        }
        let Some(&(clip, origin, row, expanded, extra)) = self.page_frame.collection_viewports.get(&id) else { return false; };
        let Some(page) = self.plugin_views.queries.get_mut(&id) else { return false; };
        let current = page.focused.as_ref().and_then(|key| page.indices.get(key)).copied();
        if key == "Enter" && let Some(index) = current {
            let payload = format!("{id}/row/{}", page.entries[index].key);
            self.activate_query_row(&payload, intents);
            return true;
        }
        if key == " " && let Some(index) = current && self.page_frame.batch_lists.contains(&id) {
            let payload = format!("{id}/row/{}", page.entries[index].key);
            self.toggle_query_selection(&payload);
            return true;
        }
        let next = match key {
            "ArrowDown" => (current.map_or(0, |i| i + 1)..page.entries.len()).find(|&i| page.entries[i].item.is_some()),
            "ArrowUp" => (0..current.unwrap_or(page.entries.len())).rev().find(|&i| page.entries[i].item.is_some()),
            _ => return false,
        };
        if let Some(i) = next {
            let entry = &page.entries[i];
            page.focused = Some(entry.key.clone());
            let y = origin + entry.top + if expanded.is_some_and(|at| i > at) { extra } else { 0.0 };
            let top = clip.y + if entry.header.is_some() { 32.0 } else { 0.0 };
            let delta = if y < top { y - top } else { (y + row - clip.bottom()).max(0.0) };
            let sidebar = page.plan.as_ref().is_some_and(|plan| plan.sidebar);
            self.scroll_query_by(sidebar, delta);
        }
        self.needs_rerender = true;
        true
    }
    fn scroll_query_by(&mut self, sidebar: bool, delta: f32) {
        let scroll = if sidebar { &mut self.page_interaction.sidebar_scroll }
            else if self.global.route.is_some() { &mut self.global.scroll } else { &mut self.diff_scroll_y };
        *scroll = (*scroll + delta).max(0.0);
    }
    pub(crate) fn retry_query(&mut self, id: &str) {
        if let Some(page) = self.plugin_views.queries.get_mut(id) { page.retry = page.failed.is_some(); }
    }

    pub(crate) fn toggle_query_group(&mut self, payload: &str) {
        if let Some((id, group)) = payload.split_once("/group/")
            && let Some(page) = self.plugin_views.queries.get_mut(id)
            && !page.collapsed.remove(group) {
            page.collapsed.insert(group.into());
        }
    }
}

#[test]
fn plugin_query_groups_follow_reply_order_across_pinned_items_and_pages() {
    let plan = QueryPlan {
        id: "catalog".into(), tool: "lookup".into(), args: json!({}), height: 32.0,
        key: None, group_by: Some("$item.group".into()), doc: Arc::new(Value::Null), local: Value::Null,
        near_end: false, anchor: None, expansion: None, sidebar: false, sources: Vec::new(),
    };
    let mut page = QueryPage { collapsed: BTreeSet::from(["B".into(), "D".into()]), ..Default::default() };
    let groups = json!([{"group":"A","count":2},{"group":"B","count":3},{"group":"C","count":2},{"group":"D","count":2}]);
    page.apply(&plan, query_payload(&json!({"items":[{"id":"a","group":"A"}],
        "pinned_selected":[{"id":"pin","group":"C"}],"groups":groups,"total":9,"next_cursor":"c"})).unwrap(), false);
    page.apply(&plan, query_payload(&json!({"items":[{"id":"c","group":"C"},{"id":"a2","group":"A"}],
        "total":9})).unwrap(), true);
    let keys: Vec<_> = page.entries.iter().map(|entry| entry.key.as_str()).collect();
    assert_eq!(keys, ["pin","A","a","B","C","c","A","a2","D"]);
    assert_eq!(page.entries[page.indices["c"]].header, Some(4));
    page.apply(&plan, query_payload(&json!({"items":[{"id":"b","group":"B"},{"id":"c","group":"C"}],
        "group_counts":{"B":3,"C":2},"total":5})).unwrap(), false);
    assert_eq!(page.entries.iter().map(|entry| (entry.key.as_str(), entry.count)).collect::<Vec<_>>(),
        [("B",Some(3)),("C",Some(2)),("c",None)]);
}

#[test]
fn plugin_query_pages_are_windowed_and_late_replies_stay_discarded() {
    use crate::{app::UiEvent, global_stage::GlobalRoute, state::PluginRegistration};
    use vf_gpui::{scene::DrawCommand, theme::ThemeMode};
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    let view = serde_json::from_value(json!({"id":"catalog","title":"Catalog","data":{"revision":"state.rev","media":"receipts.media"},"spec":{"sections":[
        {"kind":"section","children":[{"kind":"list","query":{"tool":"lookup","row_height":"compact"},
            "group_by":"$item.group","collapsible_groups":true,"expanded_key":"item-0","expanded_body":[
                {"kind":"text","value":"$item.name"}],
            "selection_bar":[{"kind":"button","label":"Batch","action":{"kind":"set_local","key":"batch"}}],
            "template":{"kind":"item","title":"{$item.name}"}}]}
    ]}})).unwrap();
    app.state.register_plugin_entry(PluginRegistration { plugin_id:"catalog".into(), views: vec![view],
        origin: vf_harness_proto::ext::Origin::UserGlobal, ..Default::default() });
    app.global.catalog_loaded = true;
    app.state.connection = ConnectionStatus::Connected;
    app.set_global_route(Some(GlobalRoute::Page { plugin:"catalog".into(), view:"catalog".into(), param:None }));
    let query = |intents: Vec<ClientIntent>| intents.into_iter().find_map(|i| match i {
        ClientIntent::PluginQuery { request, args, .. } => Some((request, args)), _ => None,
    }).unwrap();
    let reply = |app: &mut VfWebApp, request: &str, status, payload: Value| app.dispatch_ui_event(UiEvent::PluginReply {
        kind: PluginRequest::Query, plugin_id:"catalog".into(), request:request.into(), status, payload:payload.to_string(),
    });
    let (first, _) = query(app.render_frame(1440.0, 900.0, 1.0).intents);
    assert!(app.plugin_views.pending.is_none());
    let items: Vec<_> = (0..2000).map(|i| json!({"id":format!("item-{i}"),"name":format!("Row {i}"),"group":"Group"})).collect();
    let page = json!({"items":items,"total":2001,"next_cursor":"next","groups":[{"group":"Group","count":2001}]});
    reply(&mut app, &first, 200, json!({"content":page.to_string()}));
    let frame = app.render_frame(1440.0, 900.0, 1.0);
    let rows = frame.scene.all_commands().filter(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text.starts_with("Row "))).count();
    assert!((2..=35).contains(&rows) && app.page_frame.collection_viewports["s0/0"].4 > 0.0);
    app.activate_query_row("s0/0/row/item-0", &mut Vec::new());
    assert!(app.query_key("ArrowDown", &mut Vec::new()));
    assert_eq!(app.plugin_views.queries["s0/0"].focused.as_deref(), Some("item-1"));
    assert!(!app.render_frame(1440.0, 900.0, 1.0).scene.all_commands().any(|cmd|
        matches!(cmd, DrawCommand::Text { text, .. } if text == "Batch")));
    app.toggle_query_selection("s0/0/row/item-0");
    app.toggle_query_selection("s0/0/row/item-1");
    assert_eq!(app.plugin_views.queries["s0/0"].selected.len(), 2);
    let selection = app.render_frame(1440.0, 900.0, 1.0);
    assert!(selection.scene.all_commands().any(|cmd|
        matches!(cmd, DrawCommand::Text { text, .. } if text == "Batch")));
    assert!(selection.scene.hit_regions.iter().any(|hit| hit.action == "view:selection_bar"));
    let batch = app.page_frame.actions.iter().find(|action| action.id.starts_with("s0/0/selection/")).unwrap();
    assert_eq!(batch.item.as_ref().unwrap()["keys"], json!(["item-0", "item-1"]));
    assert!(app.escape_query_layer(&mut Vec::new()));
    assert!(app.plugin_views.queries["s0/0"].selected.is_empty());
    app.global.scroll = 63_700.0;
    let (next, args) = query(app.render_frame(1440.0, 900.0, 1.0).intents);
    assert_eq!(args["cursor"], "next");
    app.queue_plugin_patch(PluginViewPatch { plugin_id:"catalog".into(), active_tasks: Some(Vec::new()), ..Default::default() });
    assert_eq!(app.plugin_views.queries["s0/0"].pending.as_ref().unwrap().0, next);
    reply(&mut app, &next, 503, Value::Null);
    let error_frame = app.render_frame(1440.0, 900.0, 1.0);
    assert!(error_frame.scene.hit_regions.iter().any(|hit| hit.action == "view:query_retry"));
    assert_eq!(app.plugin_views.queries["s0/0"].cursor.as_deref(), Some("next"));
    app.retry_query("s0/0");
    let (next, args) = query(app.render_frame(1440.0, 900.0, 1.0).intents);
    assert_eq!(args["cursor"], "next");
    app.queue_plugin_patch(PluginViewPatch { plugin_id:"catalog".into(), live_state:BTreeMap::from([("rev".into(), json!(2))]), ..Default::default() });
    reply(&mut app, &next, 200, json!({"content":{"items":[],"total":0}}));
    assert_eq!(app.plugin_views.queries["s0/0"].total, Some(2001));
    let (fresh, args) = query(app.render_frame(1440.0, 900.0, 1.0).intents);
    let anchor = args["anchor_item_key"].as_str().unwrap();
    reply(&mut app, &fresh, 200, json!({"content":{"items":[{"id":anchor,"name":"Kept","group":"Group"}],"total":1}}));
    assert!(app.global.scroll < 84.0, "scroll stays at the refreshed anchor: {}", app.global.scroll);
    app.queue_plugin_patch(serde_json::from_value(json!({"plugin_id":"catalog","task_receipts":[{"task_id":"t1","tool_name":"studio.generate","status":"done","created_ms":1,"summary":{},"attachments":[]}]})).unwrap());
    assert!(app.plugin_views.queries["s0/0"].dirty, "the result of a task changes the listed images");
    app.toggle_query_group("s0/0/group/Group");
    let (collapsed, args) = query(app.render_frame(1440.0, 900.0, 1.0).intents);
    assert_eq!(args["collapsed_groups"], json!(["Group"]));
    reply(&mut app, &collapsed, 401, Value::Null);
    reply(&mut app, &collapsed, 200, page.clone());
    assert!(app.plugin_views.queries.is_empty());
    app.set_global_route(None);
    reply(&mut app, &fresh, 200, page);
    assert!(app.plugin_views.queries.is_empty());
}

#[test]
fn plugin_query_retries_an_initial_failure_and_pins_a_partially_scrolled_group() {
    use crate::{global_stage::GlobalRoute, state::PluginRegistration};
    use vf_gpui::theme::ThemeMode;
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    let view = serde_json::from_value(json!({"id":"catalog","title":"Catalog","spec":{"sections":[
        {"kind":"section","children":[{"kind":"list","query":{"tool":"lookup","row_height":"compact"},
            "collapsible_groups":true,"expanded_key":"b0","expanded_body":[
                {"kind":"text","when":"false","value":"'Hidden'"},
                {"kind":"text","value":"$item.name"}],
            "template":{"kind":"item","title":"{$item.name}"}}]}
    ]}})).unwrap();
    app.state.register_plugin_entry(PluginRegistration { plugin_id:"catalog".into(), views:vec![view],
        origin:vf_harness_proto::ext::Origin::UserGlobal, ..Default::default() });
    app.global.catalog_loaded = true;
    app.state.connection = ConnectionStatus::Connected;
    app.set_global_route(Some(GlobalRoute::Page { plugin:"catalog".into(), view:"catalog".into(), param:None }));
    app.render_frame(760.0, 480.0, 1.0);
    let request = app.plugin_views.queries["s0/0"].pending.as_ref().unwrap().0.clone();
    app.query_reply(&request, 500, &Value::Null);
    let failed = app.render_frame(760.0, 480.0, 1.0);
    assert!(failed.scene.hit_regions.iter().any(|hit| hit.action == "view:query_retry"));
    app.handle_hit_action("view:query_retry", "s0/0", &mut Vec::new());
    app.render_frame(760.0, 480.0, 1.0);
    let request = app.plugin_views.queries["s0/0"].pending.as_ref().unwrap().0.clone();
    let mut items = vec![json!({"id":"a0","group":"A","name":"A recording"})];
    items.extend((0..30).map(|i| json!({"id":format!("b{i}"),"group":"B","name":"B recording"})));
    app.query_reply(&request, 200, &json!({"items":items,"total":31,"groups":[{"group":"A","count":1},{"group":"B","count":30}]}));
    app.render_frame(760.0, 480.0, 1.0);
    let (_, origin, _, _, extra) = app.page_frame.collection_viewports["s0/0"];
    assert!(extra > 0.0 && extra < 52.0);
    let top = app.scroll_router_regions.iter().find(|region| region.id.as_str() == "global_stage").unwrap().rect.y;
    app.global.scroll = origin - top + 64.0 + 10.0;
    let frame = app.render_frame(760.0, 480.0, 1.0);
    let clip = app.page_frame.collection_viewports["s0/0"].0;
    assert!(frame.scene.hit_regions.iter().any(|hit| hit.payload == "s0/0/group/B" && (hit.rect.y - clip.y).abs() < 1.0));
}
