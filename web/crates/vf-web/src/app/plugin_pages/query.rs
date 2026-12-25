use std::{collections::{BTreeMap, BTreeSet, HashMap, HashSet}, sync::Arc};
use serde::Deserialize;
use crate::tokens::RectExt;
use vf_harness_proto::view::ListLayout;
use super::*;

#[derive(Clone)]
pub(crate) struct QueryPlan {
    pub id: String,
    pub tool: String,
    pub args: Value,
    pub height: f32,
    pub media: Option<(ListLayout, f32)>,
    pub key: Option<String>,
    pub selection_id: Option<String>,
    pub group_by: Option<String>,
    pub doc: Arc<Value>,
    pub local: Value,
    pub near_end: bool,
    pub viewport_bottom: f32,
    pub anchor: Option<(String, f32)>,
    pub scroll_anchor: Option<(f32, f32, f32)>,
    pub expansion: Option<(String, f32)>,
    pub sidebar: bool,
    pub sources: Vec<String>,
}

/// How many pages in a row may bring no new row before the list waits for a click.
const MAX_EMPTY_PAGES: u8 = 8;

#[derive(Default)]
pub(crate) struct QueryPage {
    pending: Option<(String, bool)>,
    pub(crate) media: std::cell::RefCell<Option<crate::view_renderer::collection::MediaCells>>,
    selection_anchor: Option<String>,
    plan: Option<QueryPlan>,
    origin_y: Option<f32>,
    pub(crate) anchor_min_height: Option<f32>,
    dirty: bool,
    pub failed: Option<bool>,
    retry: bool,
    empty_pages: u8,
    folded_headers: BTreeSet<String>,
    groups: Vec<QueryGroup>,
    pub entries: Vec<QueryEntry>,
    pub indices: BTreeMap<String, usize>,
    pub cursor: Option<String>,
    pub collapsed: BTreeSet<String>,
    pub focused: Option<String>,
    pub selected: Selected,
    pub(crate) selection_locals: BTreeSet<(String, String)>,
    pub total: Option<usize>,
    /// Names the list and filters that the rows belong to. The number is never used again.
    pub(crate) generation: u64,
}

/// The selected keys in list order, with a set for lookups. A key on a page that is not loaded keeps its place.
#[derive(Default)]
pub(crate) struct Selected {
    keys: Vec<String>,
    set: HashSet<String>,
    items: HashMap<String, Value>,
}

impl std::ops::Deref for Selected {
    type Target = [String];
    fn deref(&self) -> &[String] { &self.keys }
}

impl Selected {
    pub fn contains(&self, key: &str) -> bool { self.set.contains(key) }

    pub fn clear(&mut self) { *self = Self::default(); }

    fn retain(&mut self, keep: impl Fn(&str) -> bool) {
        self.keys.retain(|key| keep(key));
        self.set.retain(|key| keep(key));
        self.items.retain(|key, _| keep(key));
    }
}

pub(crate) struct QueryEntry {
    pub key: String,
    pub item: Option<Value>,
    pub top: f32,
    pub header: Option<usize>,
    pub count: Option<usize>,
    pub pinned: bool,
}

impl QueryEntry {
    pub fn height(&self, row: f32) -> f32 { if self.item.is_some() { row } else { 32.0 } }
}

impl QueryPage {
    pub(crate) fn selection_id(&self) -> Option<&str> {
        self.plan.as_ref()?.selection_id.as_deref()
    }

    pub(crate) fn selected_item(&self, key: &str) -> Option<&Value> {
        self.indices.get(key).and_then(|&i| self.entries[i].item.as_ref())
            .or_else(|| self.selected.items.get(key))
    }

    pub(super) fn invalidate_media(&mut self) {
        if self.plan.as_ref().is_some_and(|plan| plan.sources.iter().any(|source| source == "receipts.media")) {
            self.dirty = true;
            self.pending = None;
        }
    }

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

    /// Whether the search paused after too many pages without a new row.
    pub(crate) fn paused(&self) -> bool {
        self.empty_pages >= MAX_EMPTY_PAGES && self.cursor.is_some() && self.pending.is_none() && self.failed.is_none()
    }

    /// Whether the view shows the last rows while a further page is on its way.
    pub(crate) fn loading_more(&self) -> bool {
        !self.entries.is_empty() && self.failed.is_none() && !self.paused() && self.cursor.is_some()
            && self.plan.as_ref().is_some_and(|plan| plan.near_end)
    }

    /// Whether the first row is still on its way.
    pub(crate) fn searching(&self) -> bool {
        self.failed.is_none() && !self.paused() && self.entries.is_empty() && (self.total.is_none() || self.cursor.is_some())
    }

    pub(super) fn clear_origin(&mut self) { self.origin_y = None; }

    #[cfg(test)]
    pub(super) fn seed_test_plan(&mut self, args: Value, sources: Vec<String>, selection_id: Option<String>) {
        self.plan = Some(QueryPlan {
            id: String::new(), tool: "studio.query".into(), args, height: 48.0, media: None,
            key: None, selection_id, group_by: None, doc: Arc::new(Value::Null), local: Value::Null,
            near_end: false, viewport_bottom: 900.0, anchor: None, scroll_anchor: None,
            expansion: None, sidebar: false, sources,
        });
        self.dirty = false;
    }

    #[cfg(test)]
    pub(super) fn is_dirty(&self) -> bool { self.dirty }

    #[cfg(test)]
    pub(super) fn select_test_key(&mut self, key: &str) {
        self.selected.keys.push(key.to_owned());
        self.selected.set.insert(key.to_owned());
    }

    /// Drops everything that belongs to the previous filters.
    fn restart(&mut self) {
        *self = Self { plan: self.plan.take(), collapsed: std::mem::take(&mut self.collapsed), ..Self::default() };
    }

    fn order_selected(&mut self) {
        let mut loaded: Vec<_> = self.selected.keys.iter().filter_map(|key| self.indices.get(key).copied()).collect();
        loaded.sort_unstable();
        let slots = self.selected.keys.iter_mut().filter(|key| self.indices.contains_key(*key));
        for (slot, index) in slots.zip(loaded) { slot.clone_from(&self.entries[index].key); }
    }

    fn select(&mut self, keys: impl IntoIterator<Item = String>) {
        let Selected { keys: selected, set, items } = &mut self.selected;
        let at = selected.iter().rposition(|key| self.indices.contains_key(key)).map_or(0, |i| i + 1);
        selected.splice(at..at, keys.into_iter().filter(|key| {
            if !set.insert(key.clone()) { return false; }
            if let Some(item) = self.indices.get(key).and_then(|&i| self.entries[i].item.as_ref()) {
                items.insert(key.clone(), item.clone());
            }
            true
        }));
        self.order_selected();
    }

    pub fn can_select(&self, plan: &QueryPlan) -> bool {
        self.failed != Some(false) && !self.dirty && !self.pending.as_ref().is_some_and(|(_, append)| !append)
            && self.plan.as_ref().is_some_and(|old| old.args == plan.args && old.tool == plan.tool
                && old.group_by == plan.group_by && old.height == plan.height)
    }

    /// Whether a row can act. A row of a list that is being replaced can be gone already.
    fn row_ready(&self, key: &str) -> bool {
        self.indices.contains_key(key) && self.plan.as_ref().is_some_and(|plan| self.can_select(plan))
    }

    pub fn height(&self, row: f32) -> f32 {
        self.entries.last().map_or(0.0, |entry| entry.top + entry.height(row))
    }
    fn apply(&mut self, plan: &QueryPlan, reply: QueryReply, append: bool) {
        self.media.get_mut().take();
        if !append {
            self.entries.clear();
            self.indices.clear();
            self.folded_headers.clear();
        }
        let loaded = self.indices.len();
        let mut pinned_rows = 0;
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
            page.entries.push(QueryEntry { key, top: *top, item: None, header: Some(index), count, pinned: false });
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
            if pinned && self.entries.is_empty() && plan.id.ends_with("/picker") {
                header = Some(add_header(self, "Selected".into(), &mut top, None));
            } else if !pinned && plan.id.ends_with("/picker") && plan.group_by.is_none() && self.entries.last().is_some_and(|row| row.pinned) {
                header = Some(add_header(self, plan.args["group"].as_str().unwrap_or("All").into(), &mut top, None));
            }
            pinned_rows += usize::from(pinned);
            self.indices.insert(key.clone(), self.entries.len());
            self.entries.push(QueryEntry { key, item: Some(item), top, header, count:None, pinned });
            top += plan.height;
        }
        if reply.next_cursor.is_none() {
            for group in &groups[next_group..] { add_folded(self, group, &mut top, &mut header); }
        }
        self.total = Some(reply.total);
        self.cursor = reply.next_cursor.filter(|cursor| !append || self.cursor.as_ref() != Some(cursor));
        self.empty_pages = if self.indices.len() > loaded + pinned_rows { 0 } else { self.empty_pages.saturating_add(1) };
        self.order_selected();
        for key in &self.selected.keys {
            if let Some(item) = self.indices.get(key).and_then(|&i| self.entries[i].item.as_ref()) {
                self.selected.items.insert(key.clone(), item.clone());
            }
        }
        if self.cursor.is_none() {
            self.anchor_min_height = None;
            if self.collapsed.is_empty() {
                self.selected.retain(|key| self.indices.contains_key(key));
            }
        }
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
            self.clear_plugin_queries();
            return;
        };
        if self.plugin_views.query_address.as_ref() != Some(&address) {
            self.clear_plugin_queries();
            self.plugin_views.query_address = Some(address.clone());
        }
        let Some(plugin_id) = self.active_plugin().map(str::to_owned) else { return; };
        let mut reset_locals = BTreeSet::new();
        let mut corrections = [None, None];
        for mut plan in std::mem::take(&mut self.page_frame.queries) {
            let current = *self.plugin_scroll(plan.sidebar);
            let already_anchored = !plan.sidebar && self.plugin_views.anchor.is_some() && self.page_frame.anchor_position.is_some();
            let cache = self.plugin_views.queries.entry(plan.id.clone()).or_default();
            let changed = cache.plan.as_ref().is_none_or(|old| old.args != plan.args || old.tool != plan.tool
                || old.group_by != plan.group_by || old.height != plan.height);
            if changed && cache.plan.as_ref().is_none_or(|old| old.tool != plan.tool
                || old.args.as_object().into_iter().flatten().filter(|(k, _)| *k != "collapsed_groups")
                    .ne(plan.args.as_object().into_iter().flatten().filter(|(k, _)| *k != "collapsed_groups")))
            {
                // The picker keeps its rows on screen while a search is on its way.
                if !plan.id.ends_with("/picker") && cache.plan.is_some() {
                    reset_locals.append(&mut cache.selection_locals);
                    cache.restart();
                    // The anchor names a row of the old list, and the new list starts at its top.
                    plan.anchor = None;
                    self.page_interaction.strip_offsets.remove(&plan.id);
                    if let Some((clip, origin, ..)) = self.page_frame.collection_viewports.get(&plan.id) {
                        let scroll = if plan.sidebar { &mut self.page_interaction.sidebar_scroll }
                            else if self.global.route.is_some() { &mut self.global.scroll } else { &mut self.diff_scroll_y };
                        *scroll = (*scroll - (clip.y - origin).max(0.0)).max(0.0);
                    }
                    self.needs_rerender = true;
                }
                self.plugin_views.generation += 1;
                cache.generation = self.plugin_views.generation;
            }
            let origin = plan.scroll_anchor.map(|(origin, ..)| origin);
            let previous = std::mem::replace(&mut cache.origin_y, origin);
            if !changed && !already_anchored
                && self.page_interaction.scroll_target.is_none() && self.page_interaction.detail_back.is_none()
                && cache.plan.as_ref().is_some_and(|old| !Arc::ptr_eq(&old.doc, &plan.doc)
                    && old.doc != plan.doc && old.local == plan.local)
                && let (Some(previous), Some((origin, drawn, top))) = (previous, plan.scroll_anchor)
                && drawn > 0.0 && previous - drawn < top && (origin - previous).abs() > 0.5
            {
                let max = if plan.sidebar { self.page_frame.sidebar_scroll.map_or(f32::INFINITY, |(_, max)| max) }
                    else if self.global.route.is_some() { self.global.max_scroll }
                    else { self.right_stage_metrics.max_scroll_y };
                let target = (drawn + origin - previous).clamp(0.0, max);
                corrections[usize::from(plan.sidebar)].get_or_insert(target - current);
                // Pick the replacement anchor after the viewport has moved.
                cache.plan = Some(plan);
                continue;
            }
            let refresh = std::mem::take(&mut cache.dirty);
            let retry = std::mem::take(&mut cache.retry).then(|| cache.failed.take().unwrap_or(true));
            let append = !changed && !refresh && retry.unwrap_or(cache.total.is_some());
            let send = changed || refresh || retry.is_some()
                || append && cache.failed.is_none() && cache.pending.is_none() && plan.near_end && cache.cursor.is_some()
                    && cache.empty_pages < MAX_EMPTY_PAGES;
            if send {
                cache.failed = None;
                if append { self.needs_rerender = true; } else {
                    cache.empty_pages = 0;
                }
                let request = self.state.next_op_id();
                let mut args = plan.args.clone();
                if append { args["cursor"] = json!(cache.cursor); }
                if refresh && !changed && let Some((key, _)) = &plan.anchor { args["anchor_item_key"] = json!(key); }
                cache.pending = Some((request.clone(), append));
                self.frame_intents.push(ClientIntent::PluginQuery {
                    session_uid: address.0.clone(), plugin_id: plugin_id.clone(), request, tool: plan.tool.clone(), args,
                });
            }
            if let Some(height) = &mut cache.anchor_min_height {
                *height = height.min(plan.viewport_bottom);
            }
            cache.plan = Some(plan);
        }
        for (sidebar, delta) in [false, true].into_iter().zip(corrections) {
            if let Some(delta) = delta {
                if delta.abs() > 0.5 { self.scroll_query_by(sidebar, delta); }
                self.needs_rerender = true;
            }
        }
        self.reset_selection_locals(reset_locals);
    }

    pub(super) fn query_reply(&mut self, request: &str, status: u16, payload: &Value) {
        if self.query_address().as_ref() != self.plugin_views.query_address.as_ref() { return; }
        let Some(cache) = self.plugin_views.queries.values_mut().find(|page|
            page.pending.as_ref().is_some_and(|(id, _)| id == request)) else { return; };
        if status == 401 {
            self.clear_plugin_queries();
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
        if let Some(picker) = self.page_interaction.picker.as_mut().filter(|picker| plan.id.strip_suffix("/picker") == Some(picker.id.as_str()))
            && plan.args["group"].is_null() && plan.args["q"] == ""
        {
            picker.groups = cache.groups.iter().map(|group| json!(group.group)).collect();
        }
        if !append {
            cache.anchor_min_height = None;
            if self.page_interaction.detail_back.is_none()
                && let Some((key, old_top)) = &plan.anchor && let Some(index) = cache.indices.get(key) {
                let extra = plan.expansion.as_ref().and_then(|(key, height)| cache.indices.get(key)
                    .filter(|at| *at < index).map(|_| *height)).unwrap_or_default();
                let new_top = plan.media.and_then(|media| cache.media_cells(media).face(*index))
                    .map_or_else(|| cache.entries[*index].top + extra, |face| face.y);
                cache.anchor_min_height = cache.cursor.as_ref()
                    .map(|_| (new_top + (plan.viewport_bottom - old_top)).max(0.0));
                self.scroll_query_by(plan.sidebar, new_top - old_top);
            }
        }
        self.reset_empty_selection(&plan.id);
        self.needs_rerender = true;
    }

    pub(crate) fn open_picker(&mut self, id: &str, intents: &mut Vec<ClientIntent>) {
        if self.page_interaction.edit_composing { return; }
        if self.page_interaction.picker.as_ref().is_some_and(|picker| picker.id == id) {
            self.close_picker();
            return;
        }
        self.commit_page_edit(false, intents);
        self.close_picker();
        self.page_interaction.close_menu();
        self.page_interaction.focus = Some(id.to_owned());
        self.page_interaction.picker = Some(crate::view_renderer::PickerState {
            id: id.to_owned(), search_focused: !self.modality.coarse_pointer, ..Default::default()
        });
    }

    pub(crate) fn close_picker(&mut self) {
        if let Some(picker) = self.page_interaction.picker.take() {
            self.plugin_views.queries.remove(&format!("{}/picker", picker.id));
            self.page_interaction.focus = Some(picker.id);
            self.needs_rerender = true;
        }
    }

    pub(crate) fn picker_input(&mut self, text: String, composing: bool) {
        let Some(picker) = &mut self.page_interaction.picker else { return; };
        if picker.search == text && picker.composing == composing { return; }
        picker.search = text;
        picker.composing = composing;
        picker.scroll = 0.0;
        picker.due = (!composing).then_some(self.now_ms.saturating_add(120));
        if let Some(cache) = self.plugin_views.queries.get_mut(&format!("{}/picker", picker.id)) {
            cache.dirty |= cache.pending.take().is_some();
            cache.focused = None;
        }
    }

    pub(crate) fn blur_picker(&mut self, id: &str) {
        let Some(picker) = self.page_interaction.picker.as_mut().filter(|picker| picker.id == id) else { return; };
        if picker.composing {
            picker.search = self.plugin_views.queries.get(&format!("{id}/picker")).and_then(|cache| cache.plan.as_ref())
                .and_then(|plan| plan.args["q"].as_str()).unwrap_or_default().into();
        }
        picker.search_focused = false;
        picker.composing = false;
        self.needs_rerender = true;
    }

    pub(crate) fn picker_group(&mut self, group: &str) {
        let Some(picker) = &mut self.page_interaction.picker else { return; };
        if picker.composing || picker.group.as_deref().unwrap_or("") == group { return; }
        picker.group = (!group.is_empty()).then(|| group.into());
        picker.scroll = 0.0;
        self.plugin_views.queries.remove(&format!("{}/picker", picker.id));
    }

    pub(crate) fn pick(&mut self, id: &str, intents: &mut Vec<ClientIntent>) {
        let Some(picker) = &self.page_interaction.picker else { return; };
        if picker.composing || picker.due.is_some() { return; }
        let Some(action) = self.page_action(id) else { return; };
        if !self.page_frame.picker_multiple { self.close_picker(); }
        self.activate_view_action(action, intents);
    }

    pub(crate) fn picker_key(&mut self, key: &str, intents: &mut Vec<ClientIntent>) -> bool {
        let Some(picker) = &mut self.page_interaction.picker else { return false; };
        if matches!(key, " " | "Space" | "Spacebar") { return !picker.search_focused; }
        if !matches!(key, "/" | "ArrowDown" | "ArrowUp" | "Enter" | "Tab") { return false; }
        if picker.composing { return true; }
        self.needs_rerender = true;
        if key == "/" || key == "Tab" {
            picker.search_focused = true;
            return true;
        }
        let id = format!("{}/picker", picker.id);
        let Some(page) = self.plugin_views.queries.get_mut(&id) else { return true; };
        let Some((list, max)) = self.page_frame.picker_scroll else { return true; };
        let Some(plan) = &page.plan else { return true; };
        let first = page.entries.partition_point(|row| row.top + row.height(plan.height) <= picker.scroll);
        let current = page.focused.as_ref().and_then(|key| page.indices.get(key).copied())
            .or_else(|| (first..page.entries.len()).find(|&i| page.entries[i].item.is_some()));
        let target = match key {
            "Enter" => current,
            "ArrowUp" => current.and_then(|i| (0..i).rev().find(|&i| page.entries[i].item.is_some())),
            _ => current.and_then(|i| (i + 1..page.entries.len()).find(|&i| page.entries[i].item.is_some())),
        };
        if let Some(i) = target {
            let row = &page.entries[i];
            page.focused = Some(row.key.clone());
            picker.scroll = picker.scroll.clamp((row.top + plan.height - list.h).max(0.0).min(row.top), row.top).min(max);
            if key == "Enter" { self.pick(&format!("{id}/{i}"), intents); }
        }
        true
    }

    pub(crate) fn activate_query_row(&mut self, payload: &str, intents: &mut Vec<ClientIntent>) {
        let Some((id, key)) = payload.split_once("/row/") else { return; };
        let Some(page) = self.plugin_views.queries.get_mut(id) else { return; };
        if !page.row_ready(key) { return; }
        page.focused = Some(key.into());
        self.page_interaction.query_focus = Some(id.into());
        self.page_interaction.focus = None;
        if id.starts_with("list") { self.open_collection_detail(); }
        if let Some(action) = self.page_action(payload) { self.activate_view_action(action, intents); }
    }

    /// Whether a button can run. The corner button of a gallery cell needs a row that can act.
    pub(crate) fn cell_button_ready(&self, payload: &str) -> bool {
        let Some((id, (key, _))) = payload.split_once("/row/").and_then(|(id, row)| Some((id, row.rsplit_once("/control/")?))) else { return true };
        self.plugin_views.queries.get(id).is_none_or(|page| page.row_ready(key) || page.plan.as_ref().is_some_and(|plan| plan.media.is_none()))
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
        let active = self.plugin_views.queries.iter().filter(|(_, page)| !page.selected.is_empty())
            .find_map(|(id, page)| page.selection_locals.iter().find(|(instance, key)| {
                self.state.local_states.get(instance).is_some_and(|local| local[key] == true)
                    && !self.page_frame.inactive_batch_switches.get(id).is_some_and(|keys| keys.contains(key))
            })).cloned();
        if let Some((instance, key)) = active {
            self.state.set_local_value(&instance, &key, Value::Bool(false));
            self.finish_local_scroll(&instance, &key, true);
            return true;
        }
        let lists: Vec<_> = self.plugin_views.queries.iter().filter(|(_, page)| !page.selected.is_empty())
            .map(|(id, _)| id.clone()).collect();
        if !lists.is_empty() {
            for id in lists { self.clear_query_selection(&id); }
            return true;
        }
        self.close_collection_detail() || self.page_interaction.query_focus.take().is_some()
    }

    pub(in crate::app) fn clear_plugin_queries(&mut self) {
        let locals = std::mem::take(&mut self.plugin_views.queries).into_values()
            .flat_map(|page| page.selection_locals).collect();
        self.reset_selection_locals(locals);
    }

    pub(crate) fn clear_query_selection(&mut self, id: &str) {
        if let Some(page) = self.plugin_views.queries.get_mut(id) {
            page.selected.clear();
            page.selection_anchor = None;
            self.reset_empty_selection(id);
        }
    }

    fn reset_empty_selection(&mut self, id: &str) {
        if let Some(page) = self.plugin_views.queries.get_mut(id).filter(|page| page.selected.is_empty()) {
            let locals = std::mem::take(&mut page.selection_locals);
            self.reset_selection_locals(locals);
        }
    }

    fn reset_selection_locals(&mut self, locals: BTreeSet<(String, String)>) {
        for (instance, key) in locals {
            self.state.set_local_value(&instance, &key, Value::Bool(false));
            self.finish_local_scroll(&instance, &key, false);
            self.needs_rerender = true;
        }
    }

    /// Removes the rows that a batch call handled from the selection it came from.
    pub(super) fn settle_batch(&mut self, call: &Invocation) {
        let (generation, keys) = &call.selection;
        if let Some((list, _)) = call.action.split_once("/selection/")
            && let Some(page) = self.plugin_views.queries.get_mut(list).filter(|page| page.generation == *generation)
        {
            let handled: HashSet<&str> = keys.iter().map(String::as_str).collect();
            page.selected.retain(|key| !handled.contains(key));
            page.selection_anchor = None;
            self.reset_empty_selection(list);
        }
    }

    pub(crate) fn toggle_query_selection(&mut self, payload: &str) {
        self.select_query_pointer(payload, false);
    }

    pub(crate) fn select_query_pointer(&mut self, payload: &str, shift: bool) {
        let Some((id, key)) = payload.split_once("/row/") else { return; };
        let Some(page) = self.plugin_views.queries.get_mut(id) else { return; };
        let Some(&index) = page.indices.get(key) else { return; };
        if !self.page_frame.batch_lists.contains(id) { return; }
        if page.entries[index].item.as_ref().is_some_and(|item| item["pending"] == true) { return; }
        let Some(plan) = page.plan.as_ref().filter(|plan| page.can_select(plan)) else { return; };
        let strip = matches!(plan.media, Some((ListLayout::HorizontalStrip { .. }, _)));
        if shift && !strip
            && let Some(start) = page.selection_anchor.as_ref().and_then(|key| page.indices.get(key)).copied()
        {
            let keys = page.entries[start.min(index)..=start.max(index)].iter()
                .filter(|row| row.item.as_ref().is_some_and(|item| item["pending"] != true))
                .map(|row| row.key.clone()).collect::<Vec<_>>();
            page.select(keys);
        } else {
            if page.selected.contains(key) { page.selected.retain(|selected| selected != key); }
            else if !strip || page.selected.len() < 4 { page.select([key.to_owned()]); }
            page.selection_anchor = Some(key.into());
        }
        page.focused = Some(key.into());
        self.reset_empty_selection(id);
        self.page_interaction.query_focus = Some(id.into());
        self.page_interaction.focus = None;
        self.needs_rerender = true;
    }

    /// Runs the previous or next action of the active stage. A gallery and a slider keep their own arrow keys.
    pub(crate) fn step_stage(&mut self, key: &str, intents: &mut Vec<ClientIntent>) -> bool {
        let step = match key { "ArrowLeft" => 0, "ArrowRight" => 1, _ => return false };
        let page = &self.page_interaction;
        if page.edit.is_some() || page.menu.is_some() || page.picker.is_some() || self.page_frame.drawer_open { return false; }
        let slider = page.focus.as_ref().and_then(|id| self.page_action(id))
            .is_some_and(|action| matches!(action.input, Some(crate::view_renderer::InputKind::Number { track: Some(_), .. })));
        let gallery = page.query_focus.as_ref().and_then(|id| self.plugin_views.queries.get(id)?.plan.as_ref()?.media)
            .is_some_and(|(layout, _)| matches!(layout, ListLayout::JustifiedRows { .. }));
        if slider || gallery { return false; }
        let stages = &self.page_frame.stage_steps;
        let id = match stages.iter().find(|(id, _)| page.stage_focus.as_ref() == Some(id)) {
            Some((_, steps)) => steps[step].as_ref(),
            None => stages.iter().find_map(|(_, steps)| steps[step].as_ref()),
        };
        let Some(action) = id.and_then(|id| self.page_action(id)) else { return false; };
        self.activate_view_action(action, intents);
        self.needs_rerender = true;
        true
    }

    pub(crate) fn query_key(&mut self, key: &str, intents: &mut Vec<ClientIntent>) -> bool {
        if self.page_interaction.edit.is_some() || self.page_interaction.menu.is_some() { return false; }
        if self.page_interaction.focus.is_some() { return false; }
        if key == "/" && let Some(search) = self.query_search_field() {
            self.page_interaction.query_search = Some(search.clone());
            self.handle_hit_action("view:edit", &search, intents);
            return true;
        }
        let Some(id) = self.page_interaction.query_focus.clone() else { return false; };
        let Some(&(clip, origin, row, expanded, extra)) = self.page_frame.collection_viewports.get(&id) else { return false; };
        let Some(page) = self.plugin_views.queries.get_mut(&id) else { return false; };
        let current = page.focused.as_ref().and_then(|key| page.indices.get(key)).copied();
        if key == "Enter" && let Some(index) = current {
            let payload = format!("{id}/row/{}", page.entries[index].key);
            if page.plan.as_ref().is_some_and(|plan| plan.media.is_some()) && self.page_action(&payload).is_none() {
                self.toggle_query_selection(&payload);
            } else { self.activate_query_row(&payload, intents); }
            return true;
        }
        if key == " " && let Some(index) = current && self.page_frame.batch_lists.contains(&id) {
            let payload = format!("{id}/row/{}", page.entries[index].key);
            self.toggle_query_selection(&payload);
            return true;
        }
        let Some(plan) = &page.plan else { return false; };
        let navigable = |i: usize| page.entries[i].item.as_ref().is_some_and(|item| item["pending"] != true);
        let forward = match key {
            "ArrowDown" => true,
            "ArrowUp" => false,
            "ArrowRight" if plan.media.is_some() => true,
            "ArrowLeft" if plan.media.is_some() => false,
            _ => return false,
        };
        let next = if forward { (current.map_or(0, |i| i + 1)..page.entries.len()).find(|&i| navigable(i)) }
            else { (0..current.unwrap_or(page.entries.len())).rev().find(|&i| navigable(i)) };
        if let Some(i) = next {
            let entry = &page.entries[i];
            page.focused = Some(entry.key.clone());
            let face = plan.media.and_then(|media| page.media_cells(media).face(i));
            if let Some((ListLayout::HorizontalStrip { .. }, _)) = plan.media && let Some(face) = face {
                let scroll = self.page_interaction.strip_offsets.entry(id).or_default();
                *scroll = scroll.clamp((face.right() - clip.w).max(0.0).min(face.x), face.x);
            } else {
                let offset = entry.top + if expanded.is_some_and(|at| i > at) { extra } else { 0.0 };
                let y = origin + face.map_or(offset, |face| face.y);
                let top = clip.y + if entry.header.is_some() { 32.0 } else { 0.0 };
                let delta = if y < top { y - top } else { (y + face.map_or(row, |face| face.h) - clip.bottom()).max(0.0) };
                let sidebar = plan.sidebar;
                self.scroll_query_by(sidebar, delta);
            }
        }
        self.needs_rerender = true;
        true
    }

    /// The search field that `/` focuses. The one in the section of the focused list comes first, then one in the
    /// section of any list, then one in the middle column. Any other field needs a focused list.
    fn query_search_field(&self) -> Option<String> {
        let section = |id: &str| id.split('/').next().unwrap_or_default().to_owned();
        let sections: BTreeSet<_> = self.plugin_views.queries.keys().filter(|id| !id.ends_with("/picker")).map(|id| section(id)).collect();
        let focused = self.page_interaction.query_focus.as_deref().map(section);
        let middle = sections.iter().any(|id| id.starts_with("list"));
        self.page_frame.actions.iter()
            .filter(|action| matches!(action.input, Some(crate::view_renderer::InputKind::Text { multiline: false })) && action.on_change.is_some())
            .map(|action| {
                let own = section(&action.id);
                let rank = if focused.as_ref() == Some(&own) { 0 } else if sections.contains(&own) { 1 }
                    else if middle && action.id.starts_with("list") { 2 } else { 3 };
                (rank, &action.id)
            })
            .min_by_key(|(rank, _)| *rank)
            .filter(|(rank, _)| *rank < 3 || focused.is_some())
            .map(|(_, id)| id.clone())
    }

    fn scroll_query_by(&mut self, sidebar: bool, delta: f32) {
        let scroll = if sidebar { &mut self.page_interaction.sidebar_scroll }
            else if self.global.route.is_some() { &mut self.global.scroll } else { &mut self.diff_scroll_y };
        *scroll = (*scroll + delta).max(0.0);
    }
    pub(crate) fn retry_query(&mut self, id: &str) {
        if let Some(page) = self.plugin_views.queries.get_mut(id) {
            page.retry = page.failed.is_some() || page.paused();
            page.empty_pages = 0;
        }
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
        id: "catalog".into(), tool: "lookup".into(), args: json!({}), height: 32.0, media: None,
        key: None, selection_id: None, group_by: Some("$item.group".into()), doc: Arc::new(Value::Null), local: Value::Null,
        near_end: false, viewport_bottom: 0.0, anchor: None, scroll_anchor: None, expansion: None, sidebar: false, sources: Vec::new(),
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
        {"kind":"section","children":[{"kind":"list","query":{"tool":"lookup","row_height":"compact","args":"$local.filters"},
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
    let x: Vec<_> = frame.scene.all_commands().filter_map(|cmd| match cmd {
        DrawCommand::Text { text, x, .. } if text == "Row 0" => Some(*x), _ => None,
    }).collect();
    assert_eq!(x.len(), 2);
    assert_eq!(x[0], x[1]);
    assert!(frame.scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Icon { id: vf_gpui::scene::IconId::ChevDown, .. })));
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
    assert!(selection.scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text == "2 selected")));
    assert!(selection.scene.hit_regions.iter().any(|hit| hit.action == "view:query_clear"));
    let ink = crate::tokens::Palette2026::light().accent.to_css();
    assert!(selection.scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::FillRect { rect, color, .. }
        if rect.w == 2.0 && color == &ink)));
    let batch = app.page_frame.actions.iter().find(|action| action.id.starts_with("s0/0/selection/")).unwrap();
    assert_eq!(batch.item.as_ref().unwrap()["keys"], json!(["item-0", "item-1"]));
    app.handle_hit_action("view:button", "s0/0/selection/0", &mut Vec::new());
    assert_eq!(&app.plugin_views.queries["s0/0"].selected[..], ["item-0", "item-1"]);
    assert!(app.escape_query_layer(&mut Vec::new()));
    assert!(app.plugin_views.queries["s0/0"].selected.is_empty());
    app.toggle_query_selection("s0/0/row/item-0");
    app.handle_hit_action("view:query_clear", "s0/0", &mut Vec::new());
    assert!(app.plugin_views.queries["s0/0"].selected.is_empty());
    app.toggle_query_selection("s0/0/row/item-0");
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
    app.render_frame(1440.0, 900.0, 1.0);
    let previous_clip = app.page_frame.collection_viewports["s0/0"].0;
    app.queue_plugin_patch(PluginViewPatch { plugin_id:"catalog".into(), live_state:BTreeMap::from([("rev".into(), json!(2))]), ..Default::default() });
    reply(&mut app, &next, 200, json!({"content":{"items":[],"total":0}}));
    assert_eq!(app.plugin_views.queries["s0/0"].total, Some(2001));
    let refreshing = app.render_frame(1440.0, 900.0, 1.0);
    assert!(refreshing.scene.hit_regions.iter().any(|hit| hit.action == "view:selection_bar"));
    assert!(!refreshing.scene.hit_regions.iter().any(|hit| hit.action == "view:query_clear"));
    assert_eq!(app.page_frame.collection_viewports["s0/0"].0, previous_clip);
    let (fresh, args) = query(refreshing.intents);
    assert!(app.plugin_views.queries["s0/0"].selected.contains("item-0"));
    let anchor = args["anchor_item_key"].as_str().unwrap();
    let old_top = app.plugin_views.queries["s0/0"].plan.as_ref().unwrap().anchor.as_ref().unwrap().1;
    let before = old_top - app.global.scroll;
    let fresh_items: Vec<_> = std::iter::once(json!({"id":anchor,"name":"Kept","group":"Group"}))
        .chain([json!({"id":"item-0","name":"Row 0","group":"Group"})])
        .chain((0..40).map(|i| json!({"id":format!("fresh-{i}"),"name":"New","group":"Group"}))).collect();
    reply(&mut app, &fresh, 200, json!({"content":{"items":fresh_items,"total":42}}));
    let refreshed = &app.plugin_views.queries["s0/0"];
    assert_eq!(refreshed.entries[refreshed.indices[anchor]].top - app.global.scroll, before);
    app.queue_plugin_patch(serde_json::from_value(json!({"plugin_id":"catalog","task_receipts":[{"task_id":"t1","tool_name":"studio.generate","status":"done","created_ms":1,"summary":{},"attachments":[]}]})).unwrap());
    assert!(app.plugin_views.queries["s0/0"].dirty, "the result of a task changes the listed images");
    app.global.scroll = 0.0;
    app.toggle_query_group("s0/0/group/Group");
    let (collapsed, args) = query(app.render_frame(1440.0, 900.0, 1.0).intents);
    assert_eq!(args["collapsed_groups"], json!(["Group"]));
    reply(&mut app, &collapsed, 200, json!({"items":[],"total":1,"groups":[{"group":"Group","count":1}]}));
    assert!(app.render_frame(1440.0, 900.0, 1.0).scene.all_commands().any(|cmd|
        matches!(cmd, DrawCommand::Icon { id: vf_gpui::scene::IconId::ChevRight, .. })));
    app.toggle_query_group("s0/0/group/Group");
    let (reopen, _) = query(app.render_frame(1440.0, 900.0, 1.0).intents);
    assert!(app.plugin_views.queries["s0/0"].selected.contains("item-0"));
    app.state.set_local_value(&instance("catalog","catalog",None), "filters", json!({"q":"new filter"}));
    let (filtered, args) = query(app.render_frame(1440.0, 900.0, 1.0).intents);
    assert_eq!(args["q"], "new filter");
    assert!(app.plugin_views.queries["s0/0"].selected.is_empty());
    reply(&mut app, &reopen, 200, page.clone());
    reply(&mut app, &filtered, 401, Value::Null);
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

#[test]
fn picker_waits_for_a_running_plugin_service_and_closes_when_offline() {
    use crate::{app::RenderedAppFrame, global_stage::GlobalRoute, state::PluginRegistration};
    use vf_gpui::scene::DrawCommand;
    use vf_harness_proto::ext::Origin;

    for origin in [Origin::Project, Origin::UserGlobal] {
        let mut app = VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.set_reduced_motion(true);
        app.state.connection = ConnectionStatus::Connected;
        app.global.catalog_loaded = true;
        let global = origin == Origin::UserGlobal;
        let view = serde_json::from_value(json!({"id":"catalog","title":"Catalog","spec":{
            "sections":[{"kind":"section","children":[{"kind":"picker","selected_label":"Choose recording",
                "trigger": if global { "dropdown" } else { "button" },
                "query":{"tool":"lookup"},"on_select":{"kind":"set_local","key":"pick"}}]}]
        }})).unwrap();
        app.state.register_plugin_entry(PluginRegistration {
            plugin_id: "catalog".into(), origin, views: vec![view], ..Default::default()
        });
        if global {
            app.set_global_route(Some(GlobalRoute::Page { plugin: "catalog".into(), view: "catalog".into(), param: None }));
        } else {
            app.open_plugin_page("catalog", "catalog", None);
            app.plugin_views.full_stage = true;
        }
        app.plugin_views.refreshed = Some("catalog".into());
        let render = |app: &mut VfWebApp| app.render_frame(1200.0, 760.0, 1.0);
        let trigger = |frame: &RenderedAppFrame| frame.scene.hit_regions.iter()
            .find(|hit| hit.action == "view:picker").map(|hit| hit.rect);
        let starting = |frame: &RenderedAppFrame| frame.scene.all_commands()
            .any(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text == "Starting service"));
        let publish = |app: &mut VfWebApp, health| app.queue_plugin_patch(PluginViewPatch {
            plugin_id: "catalog".into(), service_health: Some(health), ..Default::default()
        });
        publish(&mut app, ServiceHealthView::Running);
        let steady = trigger(&render(&mut app)).unwrap();
        publish(&mut app, ServiceHealthView::Stopped);
        let stopped = render(&mut app);
        assert!(trigger(&stopped).is_none() && !starting(&stopped));
        app.request_plugin_view_state(String::new(), "catalog".into());
        let loading = render(&mut app);
        assert!(trigger(&loading).is_none() && starting(&loading));
        publish(&mut app, ServiceHealthView::Starting);
        let starting_frame = render(&mut app);
        assert!(trigger(&starting_frame).is_none() && starting(&starting_frame));
        publish(&mut app, ServiceHealthView::Running);
        let running = render(&mut app);
        assert!(!starting(&running));
        assert_eq!(trigger(&running), Some(steady));

        for offline in [false, true] {
            publish(&mut app, ServiceHealthView::Running);
            render(&mut app);
            assert!(app.handle_hit_action("view:picker", "s0/0", &mut Vec::new()));
            assert!(app.page_interaction.picker.is_some());
            if offline {
                app.state.connection = ConnectionStatus::Reconnecting { retry_in_s: 1 };
            } else {
                publish(&mut app, ServiceHealthView::Restarting { crash_count: 1, reason: "crash".into(), stderr: String::new() });
            }
            app.prepare_plugin_frame();
            assert!(app.page_interaction.picker.is_none());
            assert!(!app.has_modal_overlay());
        }
    }
}

#[test]
fn picker_debounces_composition_pages_and_restores_focus() {
    use crate::{global_stage::GlobalRoute, state::PluginRegistration, app::UiEvent};
    let mut app = VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
    app.set_reduced_motion(true);
    app.state.register_plugin_entry(PluginRegistration {
        plugin_id: "catalog".into(), origin: vf_harness_proto::ext::Origin::UserGlobal,
        views: vec![serde_json::from_value(json!({"id":"catalog","title":"Catalog","data":{"groups":"state.groups"},"spec":{
            "layout":{"kind":"stage_right_inspector","stage_drawer_on_dismiss":{"kind":"set_local","key":"drawer","value":"false"},
                "stage_drawer":{"kind":"section","title":"Drawer","when":"$local.drawer","children":vec![json!({"kind":"item","title":"Drawer row"}); 40]}},
            "sidebar":[{"kind":"section"},{"kind":"section","children":vec![json!({"kind":"item","title":"Sidebar row"}); 40]}],
            "sections":[{"kind":"section","children":[{"kind":"picker","selected_label":"Choose recording",
                "query":{"tool":"lookup"},"master_groups":"$doc.groups","multiple":true,
                "preview":[{"kind":"text","value":"$item.note"}],
                "on_select":{"kind":"set_local","key":"pick"}}]}]}})).unwrap()], ..Default::default()
    });
    app.state.plugin_view_data.insert("catalog".into(), json!({"live_state":{"groups":["Archive"]}}));
    app.global.catalog_loaded = true;
    app.state.connection = ConnectionStatus::Connected;
    app.set_global_route(Some(GlobalRoute::Page { plugin:"catalog".into(), view:"catalog".into(), param:None }));
    let request = |frame: crate::app::RenderedAppFrame| frame.intents.into_iter().find_map(|intent| match intent {
        ClientIntent::PluginQuery { request, args, .. } => Some((request, args)),
        _ => None,
    });
    let closed = app.render_frame(1000.0, 760.0, 1.0);
    let trigger = closed.scene.hit_regions.iter().find(|hit| hit.action == "view:picker").unwrap().payload.clone();
    assert!(request(closed).is_none());
    assert!(app.handle_hit_action("view:picker", &trigger, &mut Vec::new()));
    let open = app.render_frame(1000.0, 760.0, 1.0);
    let (initial, args) = request(open).unwrap();
    assert_eq!(args["limit"], 50);
    assert_eq!(app.compute_next_timer_ms(), None);
    app.blur_picker("s0/0");
    assert!(app.picker_key(" ", &mut Vec::new()));
    assert!(app.page_interaction.picker.is_some());
    assert!(app.picker_key("Tab", &mut Vec::new()));
    app.state.set_local_value(&instance("catalog","catalog",None), "drawer", json!(true));
    let items: Vec<_> = (0..50).map(|i| json!({"id":format!("r{i}"),"label":"Recording","group":"Archive"})).collect();
    app.query_reply(&initial, 200, &json!({"items":items, "pinned_selected":[{"id":"pin","label":"Pinned","note":"Preview"}],
        "total":51,"next_cursor":"next"}));
    let frame = app.render_frame(1000.0, 760.0, 1.0);
    assert!(app.page_frame.picker_group_scroll.is_some());
    assert_eq!(frame.scene.dom_anchors.iter().filter(|anchor| anchor.id == "s0/0").count(), 1);
    assert!(frame.scene.all_commands().any(|cmd| matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text == "All")));
    assert_eq!(app.plugin_views.queries["s0/0/picker"].entries[2].key, "All");
    assert!(app.picker_key("ArrowDown", &mut Vec::new()));
    assert_eq!(app.plugin_views.queries["s0/0/picker"].focused.as_deref(), Some("r0"));
    assert!(app.picker_key("ArrowUp", &mut Vec::new()));
    assert!(app.picker_key("Enter", &mut Vec::new()));
    assert_eq!(app.state.local_states[&instance("catalog","catalog",None)]["pick"], "pin");
    assert!(app.page_interaction.picker.is_some());
    assert!(frame.scene.all_commands().any(|cmd| matches!(cmd, vf_gpui::scene::DrawCommand::Text { text, .. } if text == "Preview")));
    let list = app.page_frame.picker_scroll.unwrap().0;
    let ink = crate::tokens::Palette2026::light().accent.to_css();
    use vf_gpui::scene::DrawCommand;
    assert!(frame.scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::FillRect { rect, color, .. }
        if rect.x == list.x + 2.0 && rect.w == 2.0 && color == &ink)));
    assert!(frame.scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Line { x1, x2, y1, .. }
        if (*x1 - list.right()).abs() <= 0.5 && x1 == x2 && *y1 == list.y)));
    let wheel = |app: &mut VfWebApp, x, y| app.dispatch_ui_event(UiEvent::Wheel { x, y, delta_x:0.0, delta_y:80.0, delta_mode:0 });
    let overlap = list.intersect(app.page_frame.drawer_scroll.unwrap().0);
    assert!(overlap.w > 8.0 && overlap.h > 8.0);
    wheel(&mut app, overlap.x + 8.0, overlap.y + 8.0);
    assert!(app.page_interaction.picker.as_ref().unwrap().scroll > 0.0);
    assert_eq!(app.page_interaction.drawer_offset, 0.0);
    wheel(&mut app, list.right() + 8.0, list.y + 8.0);
    assert_eq!(app.page_interaction.sidebar_scroll, 0.0);
    app.page_interaction.picker.as_mut().unwrap().scroll = app.page_frame.picker_scroll.unwrap().1;
    let (next, args) = request(app.render_frame(1000.0, 760.0, 1.0)).unwrap();
    assert_eq!(args["cursor"], "next");
    app.query_reply(&next, 200, &json!({"items":[{"id":"last","label":"Last"}],"total":51}));
    assert!(app.plugin_views.queries["s0/0/picker"].indices.contains_key("last"));
    let input = |text: &str, is_composing| UiEvent::EphemeralInput {
        id:"s0/0".into(), purpose:"plugin-field".into(), text:text.into(), is_composing,
    };
    app.dispatch_ui_event(input("日", true));
    app.dispatch_ui_event(UiEvent::EphemeralKeyDown {
        id:"s0/0".into(), purpose:"plugin-field".into(), key:"Enter".into(), shift:false, mod_primary:false,
    });
    assert_eq!(app.state.local_states[&instance("catalog","catalog",None)]["pick"], "pin");
    let composing = app.render_frame(500.0, 760.0, 1.0);
    assert!(composing.scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text == "Recording")));
    assert!(!composing.scene.hit_regions.iter().any(|hit| hit.action == "view:picker_pick"));
    assert!(request(composing).is_none());
    assert!(app.page_frame.picker_group_scroll.is_none());
    assert_eq!(app.compute_next_timer_ms(), None);
    let list = app.page_frame.picker_scroll.unwrap().0;
    wheel(&mut app, list.x + 8.0, list.y + 8.0);
    assert!(app.page_interaction.picker.as_ref().unwrap().scroll > 0.0);
    assert_eq!(app.page_interaction.drawer_offset, 0.0);
    app.undo_toast = Some(crate::app::UndoToast { text:"Changed".into(), action_label:"Undo".into(),
        action:"plugin:undo".into(), payload:String::new(), until_ms:6000, tone:crate::state::ToastTone::Default });
    assert!(!app.plugin_undo_available());
    assert!(app.route_key_down(true,false,false,false,"z".into(),"","main").1.is_empty());
    assert!(app.undo_toast.is_some());
    app.dispatch_ui_event(UiEvent::EphemeralBlur { id:trigger, purpose:"plugin-field".into() });
    let picker = app.page_interaction.picker.as_ref().unwrap();
    assert!(!picker.search_focused && !picker.composing && picker.search.is_empty());
    assert!(app.plugin_undo_available());
    assert!(request(app.render_frame(1000.0, 760.0, 1.0)).is_none());
    app.dispatch_ui_event(input("日本", false));
    assert_eq!(app.render_frame(500.0, 760.0, 1.0).next_timer_ms, Some(120));
    app.dispatch_ui_event(UiEvent::Tick { now_ms:119 });
    assert!(request(app.render_frame(500.0, 760.0, 1.0)).is_none());
    app.dispatch_ui_event(UiEvent::Tick { now_ms:120 });
    let pending = app.render_frame(500.0, 760.0, 1.0);
    assert!(pending.scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text == "Recording")));
    assert!(!pending.scene.hit_regions.iter().any(|hit| hit.action == "view:picker_pick"));
    let (_, args) = request(pending).unwrap();
    assert_eq!(args["q"], "日本");
    app.undo_toast = None;
    assert!(app.route_key_down(false,false,false,false,"Escape".into(),"","main").0);
    assert_eq!(app.page_interaction.focus.as_deref(), Some("s0/0"));
    assert!(app.page_interaction.picker.is_none());
    app.render_frame(500.0, 760.0, 1.0);
    assert_eq!(app.compute_next_timer_ms(), None);
}

#[test]
fn picker_groups_fall_back_to_the_open_query_and_survive_filtering() {
    use crate::{global_stage::GlobalRoute, state::PluginRegistration, app::UiEvent};
    for master in ["null", "$doc.groups"] {
        let mut app = VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.set_reduced_motion(true);
        let view = serde_json::from_value(json!({"id":"catalog","title":"Catalog","data":{"groups":"state.groups"},"spec":{"sections":[{"kind":"section","children":[
            {"kind":"picker","selected_label":"Choose recording","query":{"tool":"lookup"},"master_groups":master,
                "on_select":{"kind":"set_local","key":"pick"}}]}]}})).unwrap();
        app.state.register_plugin_entry(PluginRegistration { plugin_id:"catalog".into(), views:vec![view],
            origin:vf_harness_proto::ext::Origin::UserGlobal, ..Default::default() });
        app.state.plugin_view_data.insert("catalog".into(), json!({"live_state":{"groups":[]}}));
        app.global.catalog_loaded = true;
        app.state.connection = ConnectionStatus::Connected;
        app.set_global_route(Some(GlobalRoute::Page { plugin:"catalog".into(), view:"catalog".into(), param:None }));
        app.render_frame(1000.0, 760.0, 1.0);
        app.handle_hit_action("view:picker", "s0/0", &mut Vec::new());
        let query = |app: &mut VfWebApp| app.render_frame(1000.0, 760.0, 1.0).intents.into_iter().find_map(|intent| match intent {
            ClientIntent::PluginQuery { request, args, .. } => Some((request, args)), _ => None });
        let rail = |app: &mut VfWebApp| app.render_frame(1000.0, 760.0, 1.0).scene.hit_regions.iter()
            .filter(|hit| hit.action == "view:picker_group").map(|hit| hit.payload.clone()).collect::<Vec<_>>();
        let reply = |app: &mut VfWebApp, request: &str, groups: &[&str]| {
            let groups: Vec<_> = groups.iter().map(|group| json!({"group":group,"count":1})).collect();
            app.query_reply(request, 200, &json!({"items":[{"id":"r","label":"Recording"}],"total":1,"groups":groups}));
        };
        let (all, args) = query(&mut app).unwrap();
        assert!(args.get("group").is_none());
        reply(&mut app, &all, &["Archive", "Field"]);
        assert_eq!(rail(&mut app), ["", "Archive", "Field"], "{master}");
        app.handle_hit_action("view:picker_group", "Field", &mut Vec::new());
        let (field, args) = query(&mut app).unwrap();
        assert_eq!(args["group"], "Field");
        reply(&mut app, &field, &["Field"]);
        assert_eq!(rail(&mut app), ["", "Archive", "Field"], "{master}");
        app.handle_hit_action("view:picker_group", "", &mut Vec::new());
        let (again, args) = query(&mut app).unwrap();
        assert!(args.get("group").is_none());
        reply(&mut app, &again, &["Archive", "Field", "Studio"]);
        assert_eq!(rail(&mut app), ["", "Archive", "Field", "Studio"], "{master}");
        app.picker_input("rec".into(), false);
        app.dispatch_ui_event(UiEvent::Tick { now_ms:1_000_000 });
        let (search, args) = query(&mut app).unwrap();
        assert_eq!(args["q"], "rec");
        reply(&mut app, &search, &["Archive"]);
        assert_eq!(rail(&mut app), ["", "Archive", "Field", "Studio"], "{master}");
        app.page_interaction.picker = None;
        app.handle_hit_action("view:picker", "s0/0", &mut Vec::new());
        app.picker_input("field".into(), false);
        app.dispatch_ui_event(UiEvent::Tick { now_ms:2_000_000 });
        let (first, args) = query(&mut app).unwrap();
        assert_eq!(args["q"], "field");
        reply(&mut app, &first, &["Archive"]);
        assert!(rail(&mut app).len() < 2, "{master}: a search never fills the group column");
    }
}

#[test]
fn a_lead_picker_fills_the_bar_beside_actions_and_opens_its_query() {
    use crate::{global_stage::GlobalRoute, state::PluginRegistration};
    use vf_gpui::scene::DrawCommand;
    for (width, count, overflow) in [(1000.0, 2, false), (1000.0, 4, true), (390.0, 2, false), (390.0, 4, true)] {
        let mut app = VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.set_reduced_motion(true);
        let touch = width < 600.0;
        app.set_input_modality(crate::state::InputModality { coarse_pointer:touch, can_hover:!touch });
        let set = json!({"kind":"set_local","key":"pick"});
        let view = serde_json::from_value(json!({"id":"catalog","title":"Catalog","spec":{
            "layout":{"kind":"stage_right_inspector"},"sections":[{"kind":"section"}],"sidebar":[{"kind":"section",
                "lead":{"kind":"picker","selected_label":"Recording ".repeat(12),"query":{"tool":"lookup"},"on_select":set},
                "actions":vec![json!({"kind":"button","label":"Restore","action":set}); count]}]}})).unwrap();
        app.state.register_plugin_entry(PluginRegistration { plugin_id:"catalog".into(), views:vec![view],
            origin:vf_harness_proto::ext::Origin::UserGlobal, ..Default::default() });
        app.global.catalog_loaded = true;
        app.state.connection = ConnectionStatus::Connected;
        app.set_global_route(Some(GlobalRoute::Page { plugin:"catalog".into(), view:"catalog".into(), param:None }));
        let closed = app.render_frame(width, 760.0, 2.0);
        let lead = closed.scene.hit_regions.iter().find(|hit| hit.payload == "head0/lead").unwrap();
        assert_eq!(lead.action, "view:picker");
        let more = closed.scene.hit_regions.iter().find(|hit| hit.action == "view:menu" && hit.payload == "head0/more");
        assert_eq!(more.is_some(), overflow, "{width}");
        let first = closed.scene.hit_regions.iter().filter(|hit| hit.payload.starts_with("head0/") && hit.payload != lead.payload)
            .map(|hit| hit.rect.x).fold(f32::MAX, f32::min);
        assert!((0.0..=8.0).contains(&(first - lead.rect.right())), "{width}: {:?} {first}", lead.rect);
        assert!(lead.rect.w >= 120.0 && (!touch || lead.rect.h >= 44.0), "{width}: {:?}", lead.rect);
        assert!(closed.scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. }
            if text.starts_with("Recording") && text.ends_with('…'))));
        app.handle_hit_action("view:picker", "head0/lead", &mut Vec::new());
        let open = app.render_frame(width, 760.0, 2.0);
        assert!(open.intents.iter().any(|intent| matches!(intent, ClientIntent::PluginQuery { args, .. } if args["limit"] == 50)));
        assert!(app.page_frame.picker_popup.is_some());
    }
}

#[test]
fn a_compact_stage_layout_shows_the_stage_strip_and_caption_above_the_inspector() {
    use crate::{global_stage::GlobalRoute, state::PluginRegistration};
    use vf_gpui::scene::DrawCommand;
    let mut app = VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
    app.set_reduced_motion(true);
    app.set_input_modality(crate::state::InputModality { coarse_pointer:true, can_hover:false });
    let set = json!({"kind":"set_local","key":"pick"});
    let view = serde_json::from_value(json!({"id":"catalog","title":"Catalog","data":{"images":"state.images"},"spec":{
        "layout":{"kind":"stage_right_inspector"},
        "sections":[{"kind":"section","children":[{"kind":"stage","images_expr":"$doc.images"},
            {"kind":"item","title":"Contact sheet"},
            {"kind":"list","layout":{"kind":"horizontal_strip"},"query":{"tool":"lookup"},
                "template":{"kind":"item","title":"{$item.name}","image":"{$item.hash}"}}]}],
        "sidebar":[{"kind":"section","actions":[{"kind":"button","label":"Restore","action":set}]},
            {"kind":"section","children":vec![json!({"kind":"item","title":"Setting"}); 20]}],
        "footer":{"summary":"Ready","primary":{"kind":"button","label":"Done","action":set}}}})).unwrap();
    app.state.register_plugin_entry(PluginRegistration { plugin_id:"catalog".into(), views:vec![view],
        origin:vf_harness_proto::ext::Origin::UserGlobal, ..Default::default() });
    app.state.plugin_view_data.insert("catalog".into(), json!({"live_state":{"images":[{"hash":"a".repeat(64),"width":800,"height":600}]}}));
    app.global.catalog_loaded = true;
    app.state.connection = ConnectionStatus::Connected;
    app.set_global_route(Some(GlobalRoute::Page { plugin:"catalog".into(), view:"catalog".into(), param:None }));
    app.render_frame(390.0, 760.0, 2.0);
    let request = app.plugin_views.queries["s0/2"].pending.as_ref().unwrap().0.clone();
    let rows: Vec<_> = (0..9).map(|i| json!({"id":format!("n{i}"),"name":"Photo","hash":format!("{i:064}")})).collect();
    app.query_reply(&request, 200, &json!({"items":rows,"total":9}));
    app.render_frame(390.0, 760.0, 2.0);
    let frame = app.render_frame(390.0, 760.0, 2.0);
    let hit = |test: &dyn Fn(&vf_gpui::input::HitRegion) -> bool| frame.scene.hit_regions.iter().find(|hit| test(hit)).unwrap().rect;
    let stage = hit(&|hit| hit.action == "view:stage_image");
    let cell = hit(&|hit| hit.payload == "s0/2/row/n0");
    let restore = hit(&|hit| hit.payload == "head0/a0");
    let caption = frame.scene.all_commands().find_map(|cmd| match cmd {
        DrawCommand::Text { text, y, .. } if text == "Contact sheet" => Some(*y), _ => None }).unwrap();
    assert!((120.0..=160.0).contains(&stage.h), "{stage:?}");
    assert!(stage.bottom() <= caption && caption < cell.y, "{stage:?} {caption} {cell:?}");
    assert!(cell.h >= 72.0 && cell.bottom() <= restore.y, "{cell:?} {restore:?}");
    let footer = app.page_frame.footer.unwrap();
    assert!(restore.bottom() <= footer.y && footer.h >= 44.0);
    let max = |app: &VfWebApp| app.scroll_router_regions.iter().find(|region| region.id.as_str() == "global_stage").unwrap().max_y;
    let end = max(&app);
    assert!(end > 0.0);
    app.global.scroll = end;
    let frame = app.render_frame(390.0, 760.0, 2.0);
    assert_eq!((app.page_frame.footer, max(&app)), (Some(footer), end));
    let last = frame.scene.all_commands().filter_map(|cmd| match cmd {
        DrawCommand::Text { text, y, .. } if text == "Setting" => Some(*y), _ => None }).fold(0.0, f32::max);
    assert!(last > footer.y - 60.0 && last < footer.y, "{last} {footer:?}");
}

#[test]
fn text_attribution_and_footer_scroll_use_the_page_clock() {
    use crate::{app::UiEvent, global_stage::GlobalRoute, state::PluginRegistration};
    use vf_gpui::scene::DrawCommand;
    let mut app = VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
    app.set_reduced_motion(true);
    let view = serde_json::from_value(json!({"id":"catalog","title":"Catalog","data":{"sample":"state.sample"},"spec":{
        "sections":[{"kind":"section","children":vec![json!({"kind":"item","title":"Earlier"}); 14]},
            {"kind":"section","title":"Source","collapsible":true,"open":false,
            "summary_segments":"$doc.sample.summary","children":[
                {"kind":"caption","label":"Title","value":"After","previous_value":"Before"},
                {"kind":"list","source":"$doc.sample.rows","template":{"kind":"item","anchor_id":"{$item.anchor}","title":"{$item.title}"}},
                {"kind":"segmented_text","segments":"$doc.sample.parts"},
                {"kind":"text","value":"$doc.sample.long","max_lines":1}]},
            {"kind":"section","children":vec![json!({"kind":"item","title":"More"}); 40]}],
        "footer":{"summary":"Review","detail_items":[{"text":"Go to origin","action":{"kind":"scroll_to","target":"origin"}},
            {"text":"A long detail ".repeat(24)}],
            "secondary":[{"kind":"choice","value":"$local.mode == null ? \"a\" : $local.mode",
                "options":[{"value":"a","label":"A"},{"value":"b","label":"B"}],"on_change":{"kind":"set_local","key":"mode"}}],
            "primary":{"kind":"button","label":"Done","disabled":"$local.mode != \"b\"","action":{"kind":"set_local","key":"done"}}}
    }})).unwrap();
    app.state.register_plugin_entry(PluginRegistration { plugin_id:"catalog".into(), views:vec![view],
        origin:vf_harness_proto::ext::Origin::UserGlobal, ..Default::default() });
    app.state.plugin_view_data.insert("catalog".into(), json!({"live_state":{"sample":{
        "rows":[{"anchor":"origin","title":"Origin"}],
        "parts":[{"id":"first","text":"中文","cut_from_byte":4,"origin_label":"Source"},
            {"id":"complete","text":" Done","cut_from_byte":5}],
        "summary":[{"text":"Changed","modified":true},{"text":"X".repeat(1000)}],
        "long":"A sentence breaks across lines. ".repeat(7)
    }}}));
    app.state.connection = ConnectionStatus::Connected;
    app.global.catalog_loaded = true;
    app.set_global_route(Some(GlobalRoute::Page { plugin:"catalog".into(),view:"catalog".into(),param:None }));
    let has = |frame: &crate::app::RenderedAppFrame, value| frame.scene.all_commands().any(|cmd|
        matches!(cmd, DrawCommand::Text { text, .. } if text == value));
    let frame = app.render_frame(800.0, 540.0, 1.0);
    assert!(has(&frame, "Changed") && !has(&frame, "After"));
    assert!(!frame.scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text {text,..} if text.starts_with("XXXX"))));
    assert!(frame.scene.hit_regions.iter().any(|hit| hit.payload == "footer/detail/0" && hit.rect.h >= 28.0));
    app.set_input_modality(crate::state::InputModality { coarse_pointer:true, can_hover:false });
    let phone = app.render_frame(390.0, 540.0, 2.0);
    assert!(phone.scene.hit_regions.iter().any(|hit| hit.payload == "footer/detail/0" && hit.rect.h >= 44.0));
    assert!(phone.scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. }
        if text.starts_with("A long detail") && text.ends_with('…'))));
    app.set_input_modality(crate::state::InputModality::default());
    let ready = |frame: &crate::app::RenderedAppFrame| frame.scene.hit_regions.iter().any(|hit| hit.action == "view:button" && hit.payload == "footer/primary");
    assert!(!ready(&phone));
    for (choice, enabled) in [("footer/secondary/0/1", true), ("footer/secondary/0/0", false)] {
        app.handle_hit_action("view:button", choice, &mut Vec::new());
        assert_eq!(ready(&app.render_frame(800.0, 540.0, 1.0)), enabled);
    }
    app.handle_hit_action("view:button", "footer/detail/0", &mut Vec::new());
    app.render_frame(800.0, 540.0, 1.0);
    app.render_frame(800.0, 540.0, 1.0);
    let frame = app.render_frame(800.0, 540.0, 1.0);
    assert!(has(&frame, "Before → ") && has(&frame, "After") && has(&frame, "Show all"));
    let ink = crate::tokens::Palette2026::light().fg3.to_css();
    assert_eq!(frame.scene.all_commands().filter(|cmd| matches!(cmd, DrawCommand::Text { text,.. } if text.trim() == "[cut]")).count(), 1);
    let toggle = frame.scene.hit_regions.iter().find(|hit| hit.payload == "closed/text/s1/3").unwrap();
    assert!(toggle.rect.w < 64.0);
    assert!(frame.scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text { text, color,.. } if text == "文" && color == &ink)));
    let target = frame.scene.all_commands().find_map(|cmd| match cmd {
        DrawCommand::Text { text, y, .. } if text == "Origin" => Some(*y), _ => None,
    }).unwrap();
    let stage = app.scroll_router_regions.iter().find(|scroll| scroll.id.as_str() == "global_stage").unwrap();
    let center = (stage.rect.y + app.page_frame.footer.unwrap().y) * 0.5;
    assert!((target - center).abs() < 12.0, "{target} should be near {center}");
    app.handle_hit_action("view:fold", "closed/text/s1/3", &mut Vec::new());
    assert!(has(&app.render_frame(800.0, 540.0, 1.0), "Show less"));
    assert_eq!(app.compute_next_timer_ms(), Some(1_200));
    app.dispatch_ui_event(UiEvent::Tick { now_ms:1_200 });
    app.render_frame(800.0, 540.0, 1.0);
    assert!(app.page_interaction.scroll_target.is_none());
    assert_eq!(app.compute_next_timer_ms(), None);
}

#[test]
fn media_collections_window_strip_cells_and_select_a_gallery_range() {
    use crate::{app::UiEvent, global_stage::GlobalRoute, state::PluginRegistration};
    use vf_gpui::{scene::{DrawCommand, IconId}, theme::ThemeMode};
    for (horizontal, selectable) in [(true, false), (true, true), (false, true)] {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.set_reduced_motion(true);
        let layout = if horizontal { "horizontal_strip" } else { "justified_rows" };
        let view = serde_json::from_value(json!({"id":"catalog","title":"Catalog","data":{"media":"receipts.media"},"spec":{"sections":[
            {"kind":"section","children":[{"kind":"list","query":{"tool":"lookup"},
                "layout":{"kind":layout},"group_by":"$item.group",
                "template":{"kind":"item","title":"{$item.id}","selected":"$item.id == 'item-3' || $item.id == 'item-0'"},
                "selection_id":(horizontal && selectable).then_some("strip"),
                "selection_bar":if horizontal { vec![] } else { vec![json!({"kind":"button","label":"Batch","action":{"kind":"set_local","key":"batch"}})] }},
                {"kind":"stage","images_expr":"null","selection_list":"strip","when":if horizontal {"true"} else {"false"}}]}
        ]}})).unwrap();
        app.state.register_plugin_entry(PluginRegistration { plugin_id:"catalog".into(), views: vec![view],
            origin: vf_harness_proto::ext::Origin::UserGlobal, ..Default::default() });
        app.global.catalog_loaded = true;
        app.state.connection = ConnectionStatus::Connected;
        app.set_input_modality(crate::state::InputModality { coarse_pointer: true, can_hover: false });
        app.set_global_route(Some(GlobalRoute::Page { plugin:"catalog".into(), view:"catalog".into(), param:None }));
        let first = app.render_frame(1080.0, 740.0, 2.0);
        let state = first.intents.iter().find_map(|intent| match intent {
            ClientIntent::PluginViewState { request, .. } => Some(request.clone()), _ => None,
        }).unwrap();
        let request = first.intents.iter().find_map(|i| match i {
            ClientIntent::PluginQuery { request, .. } => Some(request), _ => None,
        }).unwrap();
        let items: Vec<_> = (0..200).map(|i| json!({"id":format!("item-{i}"),"group":if i < 2 {"A"} else {"B"},
            "width":800,"height":600,"hash":format!("{i:064x}"),"starred":i == 1,
            "pending":i == 0,"task_id":"job","slot_id":"slot","progress_text":"12/28"})).collect();
        app.query_reply(request, 200, &json!({"items":items,"total":201,"next_cursor":"next"}));
        let frame = app.render_frame(1080.0, 740.0, 2.0);
        let cells: Vec<_> = frame.scene.hit_regions.iter().filter(|hit| hit.action == "view:media_cell").collect();
        assert!((3..32).contains(&cells.len()));
        assert!(frame.scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Icon { id: IconId::Star, .. })));
        let current: Vec<_> = frame.scene.all_commands().filter_map(|cmd| match cmd {
            DrawCommand::StrokeRect { rect, color, .. } if *color == crate::tokens::Palette2026::light().active.to_css() => Some(*rect),
            _ => None,
        }).collect();
        let cell = cells.iter().find(|hit| hit.payload == "s0/0/row/item-3").unwrap().rect;
        assert_eq!(current, [cell.inset(1.0, 1.0)], "the template marks its current image, but never a pending one");
        let cancel = frame.scene.hit_regions.iter().find(|hit| hit.action == "view:cancel_slot").unwrap();
        let hit = vf_gpui::input::hit_test(&frame.scene.hit_regions, cancel.rect.x + 10.0, cancel.rect.y + 10.0).unwrap();
        assert_eq!(hit.action, "view:cancel_slot");
        assert_eq!(frame.scene.hit_regions.iter().any(|hit| hit.action == "view:query_select"), selectable);
        app.select_query_pointer("s0/0/row/item-0", true);
        assert!(app.plugin_views.queries["s0/0"].selected.is_empty());
        if horizontal {
            let before = app.global.max_scroll;
            app.handle_hit_action("view:media_cell", "s0/0/row/item-2", &mut Vec::new());
            let picked = app.render_frame(1080.0, 740.0, 2.0);
            assert_eq!(app.plugin_views.queries["s0/0"].selected.contains("item-2"), selectable);
            assert_eq!(app.global.max_scroll, before);
            assert!(!picked.scene.hit_regions.iter().any(|hit| hit.action == "view:selection_bar"));
            if selectable {
                app.select_query_pointer("s0/0/row/item-10", false);
                let compared = app.render_frame(1080.0, 740.0, 2.0);
                let images: Vec<_> = compared.scene.commands.iter().filter_map(|cmd| match cmd {
                    DrawCommand::Image { hash, cover:false, .. } => Some(hash.as_str()), _ => None,
                }).collect();
                assert_eq!(images, [format!("{:064x}", 2), format!("{:064x}", 10)]);
            }
            let cancel_ink = frame.scene.all_commands().find_map(|cmd| match cmd {
                DrawCommand::Icon { id: IconId::X, rect, .. } if rect.intersect(cancel.rect).w > 0.0
                    && rect.intersect(cancel.rect).h > 0.0 => Some(rect.bottom()),
                _ => None,
            }).unwrap();
            assert!(frame.scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text { y, text, .. }
                if text == "12/28" && *y >= cancel_ink)));
            assert_eq!(cells[0].rect.h, 72.0);
            assert_eq!(cells[1].rect.x - cells[0].rect.right(), 4.0);
            assert_eq!(cells[2].rect.x - cells[1].rect.right(), 12.0);
            app.dispatch_ui_event(UiEvent::Wheel { x: cells[0].rect.x + 4.0, y: cells[0].rect.y + 4.0,
                delta_x:0.0, delta_y:25_000.0, delta_mode:0 });
            let end = app.render_frame(1080.0, 740.0, 2.0);
            assert!(!end.scene.hit_regions.iter().any(|hit| hit.payload == "s0/0/row/item-0"));
            assert!(end.intents.iter().any(|i| matches!(i, ClientIntent::PluginQuery { args, .. } if args["cursor"] == "next")));
        } else {
            app.select_query_pointer("s0/0/row/item-1", false);
            assert!(app.query_key("ArrowDown", &mut Vec::new()) && app.query_key(" ", &mut Vec::new()));
            app.select_query_pointer("s0/0/row/item-4", true);
            assert_eq!(app.plugin_views.queries["s0/0"].selected[..], ["item-1","item-2","item-3","item-4"]);
            app.global.scroll = 760.0;
            let scrolled = app.render_frame(1080.0, 740.0, 2.0).scene;
            let clip = app.page_frame.collection_viewports["s0/0"].0;
            assert!(scrolled.hit_regions.iter().any(|hit| hit.action == "view:media_cell" && hit.rect.contains(clip.x + 4.0, clip.y + 4.0)));
            assert_eq!(vf_gpui::input::hit_test(&scrolled.hit_regions, clip.x + 4.0, clip.y + 4.0).unwrap().action, "view:query_header");
            app.plugin_reply(PluginRequest::ViewState, "catalog".into(), state, 200,
                json!({"plugin_id":"catalog","recent_media_receipts":[{"task_id":"ended"}]}), &mut Vec::new());
            let refresh = app.render_frame(1080.0, 740.0, 2.0).intents.into_iter().find_map(|intent| match intent {
                ClientIntent::PluginQuery { request, args, .. } => Some((request, args["anchor_item_key"].as_str()?.to_owned())),
                _ => None,
            }).unwrap();
                let before = app.plugin_views.queries["s0/0"].plan.as_ref().unwrap().anchor.as_ref().unwrap().1 - app.global.scroll;
            app.query_reply(&refresh.0, 200, &json!({"items":&items[2..],"total":198}));
            let page = &app.plugin_views.queries["s0/0"];
            let after = page.media_cells(page.plan.as_ref().unwrap().media.unwrap()).face(page.indices[&refresh.1]).unwrap().y - app.global.scroll;
            assert!((after - before).abs() < 0.5);
        }
    }
}

#[test]
fn gallery_progress_keeps_the_deep_anchor_and_compare_until_filters_change() {
    use crate::{global_stage::GlobalRoute, app::plugin_pages::collection_tests::{SIZE, shows, target}};
    use vf_gpui::{scene::SceneFrame, theme::ThemeMode};

    const PLUGIN: &str = "image-studio";
    const GALLERY: &str = "s4/0";
    const KEY: &str = "#151";
    let fixture: Value = serde_json::from_str(include_str!("../../../../../fixtures/plugins/reference-plugins.json")).unwrap();
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.set_reduced_motion(true);
    app.apply_global_settings(&json!({"host":{"can_sign_out":false},
        "global_plugins":fixture["global_plugins"],"mcp_servers":[]}).to_string());
    app.state.boundary.service_health(PLUGIN, ServiceHealthView::Running);
    app.state.connection = ConnectionStatus::Connected;
    app.global.catalog_loaded = true;
    let mut snapshot = json!({"plugin_id":PLUGIN,"service_health":{"state":"running"},"recent_media_receipts":[]});
    app.state.plugin_view_data.insert(PLUGIN.into(), snapshot.clone());
    app.set_global_route(Some(GlobalRoute::Page { plugin:PLUGIN.into(), view:"gallery".into(), param:None }));

    let render = |app: &mut VfWebApp| {
        let frame = app.render_frame(SIZE.0, SIZE.1, 1.0);
        let queries: Vec<_> = frame.intents.into_iter().filter_map(|intent| match intent {
            ClientIntent::PluginQuery { request, args, .. } => Some((request, args)),
            _ => None,
        }).collect();
        (frame.scene, queries)
    };
    let image = |ordinal: usize| json!({
        "id":format!("#{ordinal}"),"key":format!("#{ordinal}"),"label":format!("Image {ordinal}"),
        "date":format!("{ordinal:04}"),"width":800,"height":600,"hash":format!("{ordinal:064x}"),
    });
    let items: Vec<_> = (132..=201).rev().map(image).collect();
    let [(request, _)] = render(&mut app).1.try_into().unwrap();
    app.query_reply(&request, 200, &json!({"items":items[..50],"total":50,"next_cursor":"more"}));
    assert!(render(&mut app).1.is_empty());
    let move_to_row = |app: &mut VfWebApp, key: &str| {
        let query = &app.plugin_views.queries[GALLERY];
        let cell = query.media_cells(query.plan.as_ref().unwrap().media.unwrap())
            .face(query.indices[key]).unwrap();
        let (_, origin, ..) = app.page_frame.collection_viewports[GALLERY];
        let top = app.scroll_router_regions.iter().find(|region| region.id.as_str() == "global_stage").unwrap().rect.y;
        app.global.scroll = (app.global.scroll + origin + cell.y - top - 16.0).clamp(0.0, app.global.max_scroll);
    };
    move_to_row(&mut app, "#152");
    let [(request, args)] = render(&mut app).1.try_into().unwrap();
    assert_eq!(args["cursor"], "more");
    app.query_reply(&request, 200, &json!({"items":items[50..],"total":items.len()}));
    assert!(render(&mut app).1.is_empty());

    let task = |step| json!({"task_id":"progress","started_ms":1,"completed":step,"total":30,
        "items":[{"pending":true,"meta":{"provenance":{"group":"Harbor"}}}]});
    let progress = |app: &mut VfWebApp, tasks: Value| {
        app.queue_plugin_patch(serde_json::from_value(json!({"plugin_id":PLUGIN,"active_tasks":tasks})).unwrap());
        assert!(render(app).1.is_empty(), "progress patch issued a query");
        assert!(render(app).1.is_empty(), "settling a progress patch issued a query");
    };
    app.global.scroll = 1.0;
    assert!(render(&mut app).1.is_empty());
    for tasks in [json!([task(1)]), json!([])] {
        progress(&mut app, tasks);
        assert_eq!(app.global.scroll, 1.0, "the collection starts below the viewport top");
    }

    let row = format!("{GALLERY}/row/{KEY}");
    let row_top = |scene: &SceneFrame| target(scene, "view:media_cell", &row).map(|rect| rect.y);
    move_to_row(&mut app, KEY);
    for key in ["#151", "#150"] { app.toggle_query_selection(&format!("{GALLERY}/row/{key}")); }
    render(&mut app);
    app.toggle_query_selection(&format!("{GALLERY}/row/#150"));
    assert!(!app.plugin_views.queries[GALLERY].selected.items.contains_key("#150"),
        "deselecting a row releases its snapshot");
    app.toggle_query_selection(&format!("{GALLERY}/row/#150"));
    let compare = |app: &mut VfWebApp| {
        app.handle_hit_action("view:button", &format!("{GALLERY}/selection/0"), &mut Vec::new());
        render(app);
        render(app);
        assert!(app.page_interaction.scroll_target.is_none());
    };
    let deep = app.global.scroll;
    compare(&mut app);
    let landed = app.global.scroll;
    assert!(landed > 0.0 && landed < deep);
    for tasks in [json!([task(1)]), json!([task(2)]), json!([])] {
        progress(&mut app, tasks);
        assert_eq!(app.global.scroll, landed, "Compare stays at its automatic landing");
    }
    compare(&mut app);
    assert_eq!(app.global.scroll, deep, "closing Compare restores the deep position");
    compare(&mut app);
    move_to_row(&mut app, KEY);
    let initial = render(&mut app).0;
    let before = row_top(&initial).unwrap_or_else(|| {
        let hits: Vec<_> = initial.hit_regions.iter().filter(|hit| hit.action == "view:media_cell")
            .map(|hit| (&hit.payload, hit.rect.y)).collect();
        panic!("anchor offscreen at {} viewport {:?}, visible {hits:?}",
            app.global.scroll, app.page_frame.collection_viewports[GALLERY]);
    });
    let batch_top = |scene: &SceneFrame| target(scene, "view:query_clear", GALLERY).unwrap().y;
    let batch_before = batch_top(&initial);
    let address = instance(PLUGIN, "gallery", None);
    for step in 1..=30 {
        let tasks = json!([task(step)]);
        if step % 2 == 0 {
            snapshot["active_tasks"] = tasks;
            let ClientIntent::PluginViewState { request, session_uid, .. } =
                app.request_plugin_view_state(String::new(), PLUGIN.into()) else { unreachable!() };
            assert!(session_uid.is_empty());
            app.plugin_reply(PluginRequest::ViewState, PLUGIN.into(), request, 200, snapshot.clone(), &mut Vec::new());
        } else {
            app.queue_plugin_patch(serde_json::from_value(json!({"plugin_id":PLUGIN,"active_tasks":tasks})).unwrap());
        }
        assert!(render(&mut app).1.is_empty(), "progress step {step} issued a query");
        let (scene, queries) = render(&mut app);
        assert!(queries.is_empty(), "progress step {step} issued a query: {queries:?}");
        assert_eq!(app.plugin_views.queries[GALLERY].selected.len(), 2);
        assert_eq!(app.state.local_states[&address]["compare_gallery"], true);
        assert_eq!(row_top(&scene), Some(before), "progress step {step} moved the anchor");

        let deep = app.global.scroll;
        app.global.scroll = 0.0;
        let (top, queries) = render(&mut app);
        assert!(queries.is_empty());
        assert!(shows(&top, &format!("Step {step}/30")), "missing progress at step {step}");
        app.global.scroll = deep;
        assert!(render(&mut app).1.is_empty());
    }

    let receipt = |ordinal| json!({"call_node_id":ordinal,"session_uid":"test-session","branch_id":"main",
        "tool_name":"studio.generate","status":"completed","created_ms":ordinal,"summary":{},"attachments":[]});
    app.queue_plugin_patch(serde_json::from_value(json!({"plugin_id":PLUGIN,"active_tasks":[],
        "media_receipts":[receipt(202),receipt(203)]})).unwrap());
    assert!(render(&mut app).1.is_empty(), "the layout settles before the replacement query");
    let [(request, args)] = render(&mut app).1.try_into().unwrap();
    assert_eq!(args["anchor_item_key"], KEY);
    let refreshed: Vec<_> = [image(203), image(202)].into_iter().chain(items).collect();
    assert_eq!(refreshed[52]["key"], KEY);
    assert_eq!(refreshed[53]["key"], "#150");
    app.query_reply(&request, 200, &json!({"items":refreshed[..53],"total":53,"next_cursor":"after-151"}));
    let (scene, queries) = render(&mut app);
    assert_eq!(app.plugin_views.queries[GALLERY].selected.len(), 2);
    assert_eq!(app.state.local_states[&address]["compare_gallery"], true);
    assert_eq!(
        app.page_frame.stages.values().filter(|stage| stage.rect.h > 0.0 && stage.cells.len() == 2).count(),
        1, "Compare needs both images while the second page is unloaded",
    );
    let batch = app.page_frame.actions.iter()
        .find(|action| action.id.starts_with(&format!("{GALLERY}/selection/")))
        .and_then(|action| action.item.as_ref()).expect("the selection bar binds the batch");
    assert_eq!(batch["hashes"], json!([image(151)["hash"], image(150)["hash"]]),
        "the batch includes the selected image on the unloaded page");
    assert!((row_top(&scene).expect("the deep anchor is visible on the first page") - before).abs() <= 1.0);
    assert!((batch_top(&scene) - batch_before).abs() <= 1.0, "the first page keeps the batch bar at the bottom");
    let [(request, args)] = queries.try_into().unwrap();
    assert_eq!(args["cursor"], "after-151");
    assert_eq!(app.plugin_views.queries[GALLERY].pending, Some((request.clone(), true)));
    let (in_flight, queries) = render(&mut app);
    assert!(queries.is_empty());
    assert!((row_top(&in_flight).unwrap() - before).abs() <= 1.0, "the in-flight frame keeps the anchor");
    assert!((batch_top(&in_flight) - batch_before).abs() <= 1.0);
    app.query_reply(&request, 200, &json!({"items":refreshed[53..],"total":72}));
    let (scene, queries) = render(&mut app);
    assert!(queries.is_empty());
    let page = &app.plugin_views.queries[GALLERY];
    assert_eq!(page.entries.iter().filter(|entry| entry.item.is_some()).count(), 72);
    assert_eq!(page.indices.len(), 72);
    assert!((row_top(&scene).expect("the deep anchor is visible after append") - before).abs() <= 1.0);

    app.plugin_views.queries.get_mut(GALLERY).unwrap().invalidate_media();
    let [(request, args)] = render(&mut app).1.try_into().unwrap();
    assert_eq!(args["anchor_item_key"], KEY);
    app.query_reply(&request, 200, &json!({"items":refreshed[..53],"total":53,"next_cursor":"after-151"}));
    let [(request, _)] = render(&mut app).1.try_into().unwrap();
    let stale_request = request;
    app.queue_plugin_patch(serde_json::from_value(json!({"plugin_id":PLUGIN,
        "media_receipts":[receipt(204)]})).unwrap());
    let (scene, queries) = render(&mut app);
    let [(request, args)] = queries.try_into().unwrap();
    assert_eq!(args["anchor_item_key"], KEY);
    let bar_top = |scene: &SceneFrame| target(scene, "view:selection_bar", "").map(|rect| rect.y);
    let bar_before = bar_top(&initial).unwrap();
    let holds_position = |scene: &SceneFrame| {
        let anchor = row_top(scene);
        let bar = bar_top(scene);
        assert!(anchor.is_some_and(|top| (top - before).abs() <= 1.0),
            "the overlapping refresh moved the anchor from {before} to {anchor:?}");
        assert!(bar.is_some_and(|top| (top - bar_before).abs() <= 1.0),
            "the overlapping refresh moved the batch bar from {bar_before} to {bar:?}");
    };
    holds_position(&scene);
    assert!(target(&scene, "view:query_clear", GALLERY).is_none());
    let (in_flight, queries) = render(&mut app);
    assert!(queries.is_empty());
    holds_position(&in_flight);
    assert!(target(&in_flight, "view:query_clear", GALLERY).is_none());

    app.query_reply(&stale_request, 200, &json!({"items":refreshed[53..],"total":72}));
    let page = &app.plugin_views.queries[GALLERY];
    assert_eq!(page.indices.len(), 53);
    assert_eq!(page.pending, Some((request.clone(), false)));

    let refreshed_again: Vec<_> = [image(204)].into_iter().chain(refreshed.iter().cloned()).collect();
    app.query_reply(&request, 200, &json!({
        "items":refreshed_again[..54],"total":54,"next_cursor":"after-151-again"
    }));
    let (scene, queries) = render(&mut app);
    holds_position(&scene);
    assert!((batch_top(&scene) - batch_before).abs() <= 1.0);
    assert_eq!(app.plugin_views.queries[GALLERY].selected.len(), 2);
    assert_eq!(app.page_frame.stages.values().filter(|stage| stage.rect.h > 0.0 && stage.cells.len() == 2).count(), 1);
    let [(request, args)] = queries.try_into().unwrap();
    assert_eq!(args["cursor"], "after-151-again");
    let reserve = app.plugin_views.queries[GALLERY].anchor_min_height.unwrap();
    let user_scroll = app.global.scroll - 100.0;
    app.global.scroll = user_scroll;
    assert!(render(&mut app).1.is_empty());
    let shrunk = app.plugin_views.queries[GALLERY].anchor_min_height.unwrap();
    assert!((reserve - shrunk - 100.0).abs() <= 1.0);
    app.query_reply(&request, 200, &json!({"items":refreshed_again[54..],"total":73}));
    let page = &app.plugin_views.queries[GALLERY];
    assert_eq!(page.entries.iter().filter(|entry| entry.item.is_some()).count(), 73);
    assert_eq!(page.indices.len(), 73);
    assert_eq!(page.selected.len(), 2);
    assert!(page.anchor_min_height.is_none());
    assert_eq!(app.global.scroll, user_scroll, "append preserves user scroll between pages");

    progress(&mut app, json!([task(1)]));
    app.global.scroll = app.global.max_scroll;
    assert!(render(&mut app).1.is_empty());
    let running_max = app.global.max_scroll;
    progress(&mut app, json!([]));
    assert!(app.global.max_scroll < running_max);
    assert_eq!(app.global.scroll, app.global.max_scroll, "removing progress keeps the bottom pinned");

    app.plugin_views.queries.get_mut(GALLERY).unwrap().invalidate_media();
    let [(request, _)] = render(&mut app).1.try_into().unwrap();
    let remaining: Vec<_> = refreshed.iter().filter(|item| item["key"] != "#150").collect();
    app.query_reply(&request, 200, &json!({"items":remaining,"total":remaining.len()}));
    assert!(app.plugin_views.queries[GALLERY].selected_item("#150").is_none(),
        "the final page releases the missing item's snapshot");
    app.global.scroll = 0.0;
    assert!(render(&mut app).1.is_empty());
    assert!(app.page_frame.stages.is_empty());
    let batch = app.page_frame.actions.iter()
        .find(|action| action.id.starts_with(&format!("{GALLERY}/selection/")))
        .and_then(|action| action.item.as_ref()).expect("the selection bar binds surviving images");
    assert_eq!(batch["keys"], json!(["#151"]));
    assert_eq!(batch["hashes"], json!([image(151)["hash"]]));
    assert!(app.escape_query_layer(&mut Vec::new()));
    let page = &app.plugin_views.queries[GALLERY];
    assert!(page.selected.is_empty());
    assert!(page.selected.items.is_empty(), "clearing the selection releases its snapshots");
    assert_eq!(app.state.local_states[&address]["compare_gallery"], false);
    assert!(render(&mut app).1.is_empty());

    for key in ["#152", "#153"] { app.toggle_query_selection(&format!("{GALLERY}/row/{key}")); }
    render(&mut app);
    compare(&mut app);
    assert_eq!(app.state.local_states[&address]["compare_gallery"], true);

    app.plugin_views.queries.get_mut(GALLERY).unwrap().invalidate_media();
    let [(request, _)] = render(&mut app).1.try_into().unwrap();
    app.query_reply(&request, 200, &json!({"items":[],"total":0}));
    let page = &app.plugin_views.queries[GALLERY];
    assert!(page.selected.is_empty());
    assert!(page.selected.items.is_empty());
    assert_eq!(app.state.local_states[&address]["compare_gallery"], false);
    let (scene, queries) = render(&mut app);
    assert!(queries.is_empty());
    assert!(!shows(&scene, "2 selected"));

    app.state.set_local_value(&address, "kept", json!("kept"));
    let [(request, args)] = render(&mut app).1.try_into().unwrap();
    assert_eq!(args["kept"], true);
    assert!(args.get("anchor_item_key").is_none());
    assert!(app.plugin_views.queries[GALLERY].selected.is_empty());
    assert_eq!(app.state.local_states[&address]["compare_gallery"], false);
    app.query_reply(&request, 200, &json!({"items":[],"total":0}));
    assert!(render(&mut app).1.is_empty());
    assert_eq!(app.global.scroll, 0.0);
    assert_eq!(app.compute_next_timer_ms(), None);
    app.queue_plugin_patch(serde_json::from_value(json!({"plugin_id":PLUGIN,"active_tasks":[task(1)]})).unwrap());
    let (scene, queries) = render(&mut app);
    assert!(queries.is_empty());
    assert_eq!(app.global.scroll, 0.0);
    assert!(shows(&scene, "Step 1/30"));
}

#[test]
fn right_stage_collection_respects_the_existing_static_list_anchor() {
    use crate::state::PluginRegistration;
    use vf_gpui::theme::ThemeMode;
    use vf_harness_proto::tree::SessionMeta;

    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.set_reduced_motion(true);
    app.state.connection = ConnectionStatus::Connected;
    app.state.session = Some(SessionMeta {
        uid:"session".into(), title:"Session".into(), active_branch:"main".into(),
        archived:false, created_ms:0, workspace_root:".".into(),
    });
    let view = serde_json::from_value(json!({"id":"items","title":"Items","data":{"notice":"state.notice","notes":"state.notes"},
        "spec":{"sections":[{"kind":"section","when":"$doc.notice == true","children":[{"kind":"item","title":"New notice"}]},
            {"kind":"section","children":[
                {"kind":"list","query":{"tool":"lookup"},"template":{"kind":"item","title":"{$item.title}"}},
                {"kind":"list","source":"$doc.notes","key":"$item.id","template":{"kind":"item","title":"{$item.title}"}}
            ]}]}})).unwrap();
    app.state.register_plugin_entry(PluginRegistration {
        plugin_id:"catalog".into(), content_hash:"test".into(), views:vec![view], ..Default::default()
    });
    app.right_stage = RightStageMode::PluginPanel { plugin_id:"catalog".into(), view_id:"items".into(), param:None };
    app.plugin_views.full_stage = true;
    let notes: Vec<_> = (0..30).map(|i| json!({"id":i,"title":format!("Note {i}")})).collect();
    app.state.plugin_view_data.insert("catalog".into(), json!({"live_state":{"notes":notes}}));
    let draw = |app: &mut VfWebApp| app.render_frame(1200.0, 720.0, 1.0);
    let request = draw(&mut app).intents.into_iter().find_map(|intent| match intent {
        ClientIntent::PluginQuery { request, .. } => Some(request),
        _ => None,
    }).unwrap();
    let items: Vec<_> = (0..12).map(|i| json!({"id":i,"title":format!("Row {i}")})).collect();
    app.query_reply(&request, 200, &json!({"items":items,"total":items.len()}));
    draw(&mut app);
    let query = &app.plugin_views.queries["s1/0"];
    app.diff_scroll_y = (query.height(query.plan.as_ref().unwrap().height)
        - 0.45 * app.right_stage_metrics.viewport_h).max(64.0);
    let scene = draw(&mut app).scene;
    assert!(app.page_frame.first_visible.is_some(), "the static list has a visible key at scroll {}, query {:?}, viewport {}, first note {}",
        app.diff_scroll_y, app.page_frame.collection_viewports["s1/0"], app.right_stage_metrics.viewport_h,
        super::collection_tests::shows(&scene, "Note 0"));
    let (_, y, ..) = app.page_frame.collection_viewports["s1/0"];
    let before = app.diff_scroll_y;
    let origin = y + before;

    app.queue_plugin_patch(PluginViewPatch { plugin_id:"catalog".into(),
        live_state:BTreeMap::from([("notice".into(), json!(true)), ("notes".into(), json!(notes))]), ..Default::default() });
    draw(&mut app);
    assert!(app.page_frame.anchor_position.is_some());
    let (_, y, ..) = app.page_frame.collection_viewports["s1/0"];
    let growth = y + app.page_frame.scroll_y.unwrap() - origin;
    assert!(growth > 0.0);
    assert_eq!(app.diff_scroll_y, before + growth, "the inspector applies the height change once");
}

#[test]
fn right_stage_collection_stays_at_bottom_after_content_above_shrinks() {
    use crate::state::PluginRegistration;
    use vf_gpui::theme::ThemeMode;
    use vf_harness_proto::tree::SessionMeta;

    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.set_reduced_motion(true);
    app.state.connection = ConnectionStatus::Connected;
    app.state.session = Some(SessionMeta {
        uid:"session".into(), title:"Session".into(), active_branch:"main".into(),
        archived:false, created_ms:0, workspace_root:".".into(),
    });
    let view = serde_json::from_value(json!({"id":"items","title":"Items","data":{"notice":"state.notice"},
        "spec":{"sections":[
            {"kind":"section","when":"$doc.notice == true","children":[{"kind":"item","title":"Temporary notice"}]},
            {"kind":"section","children":[
                {"kind":"list","query":{"tool":"lookup"},"template":{"kind":"item","title":"{$item.title}"}}
            ]}
        ]}})).unwrap();
    app.state.register_plugin_entry(PluginRegistration {
        plugin_id:"catalog".into(), content_hash:"test".into(), views:vec![view], ..Default::default()
    });
    app.right_stage = RightStageMode::PluginPanel { plugin_id:"catalog".into(), view_id:"items".into(), param:None };
    app.plugin_views.full_stage = true;
    app.state.plugin_view_data.insert("catalog".into(), json!({"live_state":{"notice":true}}));

    let draw = |app: &mut VfWebApp| app.render_frame(1200.0, 720.0, 1.0);
    let request = draw(&mut app).intents.into_iter().find_map(|intent| match intent {
        ClientIntent::PluginQuery { request, .. } => Some(request),
        _ => None,
    }).unwrap();
    let items: Vec<_> = (0..40).map(|i| json!({"id":i,"title":format!("Row {i}")})).collect();
    app.query_reply(&request, 200, &json!({"items":items,"total":items.len()}));
    draw(&mut app);
    let old_max = app.right_stage_metrics.max_scroll_y;
    assert!(old_max > 0.0);
    app.diff_scroll_y = old_max;
    draw(&mut app);
    assert!(app.page_frame.first_visible.is_none());

    app.queue_plugin_patch(PluginViewPatch { plugin_id:"catalog".into(),
        live_state:BTreeMap::from([("notice".into(), json!(false))]), ..Default::default() });
    draw(&mut app);
    let new_max = app.right_stage_metrics.max_scroll_y;
    assert!(new_max > 0.0 && old_max > new_max);
    assert_eq!(app.diff_scroll_y, new_max);
}
