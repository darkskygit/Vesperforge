use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vf_harness_proto::{events::{PluginViewPatch, ServiceHealthView}, expr::{EvalBudget, EvalContext, eval_expr}};

use super::VfWebApp;
use crate::{
    inspector::RightStageMode,
    state::{ClientIntent, ConnectionStatus, ToastMessage, ToastTone, merge_receipts, receipt_place},
    view_renderer::{ViewButtonAction, document, instance},
};

#[cfg(test)]
mod collection_tests;
mod query;
pub(crate) use query::{QueryPage, QueryPlan};

const RECEIPT_PAGE: usize = 64;
const HEALTH_READ_MS: u64 = 250;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginRequest {
    ViewState,
    Query,
    Receipts,
    UiCall,
    /// A submit or a cancel of a global task.
    Task,
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Invocation {
    pub session: String,
    pub plugin: String,
    pub op: String,
    pub tool: String,
    pub args: Value,
    pub title: String,
    pub label: String,
    pub plugin_title: String,
    pub action: String,
    pub instance: String,
    pub then_open: Option<(String, Option<String>)>,
    /// The filters of the list and the rows a batch action sent. The rows leave the selection once the call succeeds.
    #[serde(default)]
    pub selection: (u64, Vec<String>),
}

impl Invocation {
    pub fn intent(&self, confirmed: bool) -> ClientIntent {
        ClientIntent::PluginUiCall { session_uid: self.session.clone(), plugin_id: self.plugin.clone(),
            op_id: self.op.clone(), tool: self.tool.clone(), args: self.args.clone(), confirmed }
    }
}

pub(crate) struct Confirmation {
    pub call: Invocation,
    pub reason: String,
    pub confirm_focused: bool,
}

#[derive(Default)]
struct ReceiptPage {
    cursor: Option<(i64, Option<i64>, Option<String>)>,
    request: Option<String>,
    more: bool,
    retry_on_scroll: bool,
}

#[derive(Default)]
pub(crate) struct PluginViewStore {
    pub(crate) queries: BTreeMap<String, QueryPage>,
    /// Counts the filters that lists had.
    generation: u64,
    query_address: Option<(String, String, String)>,
    /// The request in flight, the patches since it left, and whether it reads tasks.
    loading: BTreeMap<String, (String, PluginViewPatch, bool)>,
    pub(super) refreshed: Option<String>,
    /// Patches were missed, so tasks that still show as unfinished may have ended.
    pub(super) check_tasks: bool,
    /// When to read a plugin's tasks again because a result is missing.
    pub(super) task_reads: BTreeMap<String, u64>,
    health_reads: BTreeMap<String, u64>,
    ready: BTreeMap<String, (Value, PluginViewPatch)>,
    buffered: BTreeMap<String, PluginViewPatch>,
    pages: BTreeMap<String, ReceiptPage>,
    scrolls: BTreeMap<String, f32>,
    last_update: BTreeMap<String, u64>,
    pub parents: Vec<RightStageMode>,
    pub full_stage: bool,
    pub overflow: bool,
    pub overflow_scroll: f32,
    pub confirmation: Option<Confirmation>,
    pub pending: Option<(Invocation, bool)>,
    pub coalesced_next: Option<Invocation>,
    pub run_after_edit: Option<ViewButtonAction>,
    pub anchor: Option<(String, f32)>,
}

impl PluginViewStore {
    pub(super) fn change_scope(&mut self, state: &crate::state::ClientState) {
        let mut pages = std::mem::take(&mut self.pages);
        let mut last_update = std::mem::take(&mut self.last_update);
        let global = |id: &str| state.plugin_registrations.get(id)
            .is_some_and(|plugin| plugin.origin == vf_harness_proto::ext::Origin::UserGlobal);
        pages.retain(|plugin, page| {
            page.request = None;
            global(plugin)
        });
        last_update.retain(|plugin, _| global(plugin));
        *self = Self { pages, last_update, check_tasks: true, ..Self::default() };
    }

    pub(super) fn address_loading(&mut self) {
        self.loading.clear();
        self.ready.clear();
        self.buffered.clear();
        self.refreshed = None;
        self.check_tasks = true;
        self.confirmation = None;
        self.pending = None;
        self.coalesced_next = None;
        self.run_after_edit = None;
        self.overflow = false;
        for page in self.pages.values_mut() { page.request = None; }
    }
    pub fn loading(&self, plugin: &str) -> bool { self.loading.contains_key(plugin) }

    pub fn last_update(&self, plugin: &str) -> Option<u64> { self.last_update.get(plugin).copied() }

    pub(super) fn refresh(&mut self) { self.refreshed = None; }

    fn merge_patch(slot: &mut PluginViewPatch, patch: PluginViewPatch) {
        slot.plugin_id = patch.plugin_id;
        if patch.live_state_seq.is_none() || patch.live_state_seq >= slot.live_state_seq {
            slot.live_state.extend(patch.live_state);
            slot.live_state_seq = slot.live_state_seq.max(patch.live_state_seq);
        }
        slot.records.extend(patch.records);
        for (stored, collections) in [(&mut slot.docs, patch.docs), (&mut slot.user_docs, patch.user_docs)] {
            for (collection, entries) in collections {
                let newest = stored.entry(collection).or_default();
                for (name, doc) in entries {
                    if newest.get(&name).is_none_or(|old| old.rev < doc.rev) {
                        newest.insert(name, doc);
                    }
                }
            }
        }
        slot.service_health = patch.service_health.or(slot.service_health.take());
        if patch.active_tasks.is_some() { slot.active_tasks = patch.active_tasks; }
        slot.receipt_appended.extend(patch.receipt_appended);
        let excess = slot.receipt_appended.len().saturating_sub(RECEIPT_PAGE);
        slot.receipt_appended.drain(..excess);
        for receipt in patch.media_receipts {
            if let Some(old) = slot.media_receipts.iter_mut().find(|old| old.call_node_id == receipt.call_node_id) {
                *old = receipt;
            } else {
                slot.media_receipts.push(receipt);
            }
        }
        slot.media_receipts.sort_unstable_by_key(|receipt| (receipt.created_ms, receipt.call_node_id));
        let excess = slot.media_receipts.len().saturating_sub(RECEIPT_PAGE);
        slot.media_receipts.drain(..excess);
        for receipt in patch.task_receipts {
            slot.task_receipts.retain(|old| old.task_id != receipt.task_id);
            slot.task_receipts.push(receipt);
        }
    }
}

impl VfWebApp {
    pub(super) fn save_plugin_scroll(&mut self) {
        if let RightStageMode::PluginPanel { plugin_id, view_id, param } = &self.right_stage {
            self.plugin_views.scrolls.insert(instance(plugin_id, view_id, param.as_deref()), self.diff_scroll_y);
        }
        self.clear_plugin_queries();
        self.page_interaction = Default::default();
        self.plugin_views.anchor = None;
        self.plugin_views.run_after_edit = None;
    }

    pub(super) fn restore_plugin_scroll(&mut self) {
        if let RightStageMode::PluginPanel { plugin_id, view_id, param } = &self.right_stage {
            self.diff_scroll_y = self.plugin_views.scrolls.get(&instance(plugin_id, view_id, param.as_deref())).copied().unwrap_or_default();
        }
    }

    pub(super) fn active_plugin(&self) -> Option<&str> {
        match &self.global.route {
            Some(crate::global_stage::GlobalRoute::Page { plugin, .. }) => return Some(plugin),
            Some(crate::global_stage::GlobalRoute::Settings { .. }) => return None,
            None => {}
        }
        match &self.right_stage {
            RightStageMode::PluginPanel { plugin_id, .. } => Some(plugin_id),
            _ => None,
        }
    }

    fn plugin_service_health(&self, plugin: &str) -> Option<&ServiceHealthView> {
        let registration = self.state.plugin_registrations.get(plugin)?;
        self.state.boundary.record(plugin, &registration.content_hash)?.service_health.as_ref()
    }

    fn plugin_service_waking(&self, plugin: &str) -> bool {
        matches!(self.plugin_service_health(plugin), Some(ServiceHealthView::Starting | ServiceHealthView::Restarting { .. }))
    }

    fn health_read_plugin(&self) -> Option<&str> {
        if self.state.session.is_some() { return None; }
        self.active_plugin().filter(|id| self.state.plugin_enabled(id) && self.plugin_service_waking(id))
    }

    fn schedule_health_read(&mut self, plugin: &str) {
        if self.health_read_plugin() == Some(plugin) {
            self.plugin_views.health_reads.insert(plugin.to_owned(), self.now_ms.saturating_add(HEALTH_READ_MS));
        } else {
            self.plugin_views.health_reads.remove(plugin);
        }
    }

    fn plugin_patch_blocked(&self) -> bool {
        self.page_interaction.edit.is_some() && self.page_interaction.edit_composing
            || self.page_interaction.drag.is_some()
            || self.page_interaction.menu.is_some() && !self.page_frame.live_choice
            || self.plugin_views.overflow || self.plugin_views.confirmation.is_some()
    }

    pub(super) fn queue_plugin_patch(&mut self, mut patch: PluginViewPatch) {
        if !self.state.plugin_enabled(&patch.plugin_id) { return; }
        if !self.state.plugin_live_state_is_current(&patch.plugin_id, patch.live_state_seq) {
            patch.live_state.clear();
            patch.live_state_seq = None;
        }
        if let Some((_, replay, _)) = self.plugin_views.loading.get_mut(&patch.plugin_id) {
            PluginViewStore::merge_patch(replay, patch.clone());
        }
        if let Some((_, replay)) = self.plugin_views.ready.get_mut(&patch.plugin_id) {
            PluginViewStore::merge_patch(replay, patch.clone());
        }
        if patch.service_health == Some(ServiceHealthView::Running) || !patch.live_state.is_empty() || !patch.records.is_empty() {
            self.plugin_views.last_update.insert(patch.plugin_id.clone(), self.local_clock_ms);
        }
        if self.active_plugin() == Some(patch.plugin_id.as_str()) {
            for page in self.plugin_views.queries.values_mut() { page.invalidate(&patch); }

            PluginViewStore::merge_patch(self.plugin_views.buffered.entry(patch.plugin_id.clone()).or_default(), patch);
        } else {
            self.apply_plugin_patch(patch);
        }
    }

    fn apply_plugin_patch(&mut self, patch: PluginViewPatch) {
        let plugin = patch.plugin_id.clone();
        let was_waking = self.plugin_service_waking(&plugin);
        let before = self.listed_tasks(&plugin);
        self.state.apply_plugin_view_patch(patch);
        if self.active_plugin() == Some(plugin.as_str())
            && was_waking
            && self.plugin_service_health(&plugin) == Some(&ServiceHealthView::Running)
        {
            self.clear_plugin_queries();
        }
        self.settle_ended_tasks(&plugin, &before);
    }

    pub(crate) fn prepare_plugin_frame(&mut self) {
        let enabled: BTreeSet<_> = self.state.plugin_pages().map(|(plugin, _)| plugin.plugin_id.clone())
            .chain(self.state.global_plugins().filter(|p| self.state.plugin_enabled(&p.plugin_id)).map(|p| p.plugin_id.clone()))
            .collect();
        self.state.retain_plugin_view_data(&enabled);
        self.plugin_views.loading.retain(|id, _| enabled.contains(id));
        self.plugin_views.ready.retain(|id, _| enabled.contains(id));
        self.plugin_views.buffered.retain(|id, _| enabled.contains(id));
        self.plugin_views.pages.retain(|id, _| enabled.contains(id));
        self.plugin_views.task_reads.retain(|id, _| enabled.contains(id));
        self.task_runs.retain(|run| enabled.contains(&run.plugin));
        self.cancelling_tasks.retain(|(plugin, _)| enabled.contains(plugin));
        self.global.unread_plugin_done.retain(|id| enabled.contains(id));
        if self.plugin_views.confirmation.as_ref().is_some_and(|c| !enabled.contains(&c.call.plugin)) {
            self.plugin_views.confirmation = None;
        }
        if self.state.connection.is_offline()
            || self.plugin_views.pending.as_ref().is_some_and(|(call, _)| !enabled.contains(&call.plugin))
            || self.plugin_views.run_after_edit.as_ref().is_some_and(|run| !enabled.contains(&run.plugin_id))
        {
            self.plugin_views.pending = None;
            self.plugin_views.run_after_edit = None;
        }
        if let RightStageMode::PluginPanel { plugin_id, view_id, .. } = &self.right_stage
            && !self.state.plugin_pages().any(|(p, view)| &p.plugin_id == plugin_id && &view.id == view_id)
        {
            self.save_plugin_scroll();
            self.right_stage = RightStageMode::Details;
            self.plugin_views.full_stage = false;
            self.diff_scroll_y = 0.0;
            self.plugin_views.parents.clear();
            self.motion_cause = vf_gpui::motion::MotionCause::Epistemic;
        }
        if self.plugin_views.coalesced_next.as_ref().is_some_and(|call| !enabled.contains(&call.plugin))
            || self.state.connection.is_offline()
        {
            self.plugin_views.coalesced_next = None;
        }
        if !self.plugin_patch_blocked() {
            let ready = std::mem::take(&mut self.plugin_views.ready);
            let buffered = std::mem::take(&mut self.plugin_views.buffered);
            if self.active_plugin().is_some_and(|id| buffered.contains_key(id) || ready.contains_key(id)) {
                self.plugin_views.anchor = self.page_frame.first_visible.clone();
            }
            for (_, patch) in buffered { self.apply_plugin_patch(patch); }
            for (id, (payload, replay)) in ready { self.apply_plugin_view_state(id, payload, replay); }
        }
        let waking = self.health_read_plugin().map(str::to_owned);
        self.plugin_views.health_reads.retain(|id, _| waking.as_ref() == Some(id));
        if self.page_interaction.picker.is_some() && (self.state.connection.is_offline() || self.active_plugin().is_none_or(|id| {
            !enabled.contains(id) || self.state.plugin_registrations.get(id)
                .and_then(|plugin| self.state.boundary.record(id, &plugin.content_hash))
                .and_then(|record| record.service_health.as_ref())
                .is_some_and(|health| *health != ServiceHealthView::Running)
        })) {
            self.close_picker();
        }
        if let RightStageMode::PluginPanel { plugin_id, view_id, param: Some(param) } = &self.right_stage
            && !self.plugin_views.loading(plugin_id) && !self.plugin_views.ready.contains_key(plugin_id)
            && self.state.plugin_view_data.get(plugin_id).is_some_and(|data| data["plugin_id"] == *plugin_id)
            && self.state.plugin_pages().find(|(p, view)| p.plugin_id == *plugin_id && view.id == *view_id)
                .is_some_and(|(plugin, view)| {
                    if self.state.boundary.record(plugin_id, &plugin.content_hash)
                        .and_then(|record| record.service_health.as_ref()).is_some_and(|health| *health != ServiceHealthView::Running)
                    {
                        return false;
                    }
                    let doc = document(&self.state, plugin_id, view, Some(param));
                    !view.has_resolved_param_title(&EvalContext { doc: &doc, local: &Value::Null, item: None })
                })
        {
            let parent = self.plugin_views.parents.pop().or_else(|| self.state.plugin_pages()
                .find(|(p, view)| p.plugin_id == *plugin_id && view.param.is_none())
                .map(|(_, view)| RightStageMode::PluginPanel { plugin_id: plugin_id.clone(), view_id: view.id.clone(), param: None }));
            if let Some(parent) = parent {
                self.save_plugin_scroll();
                self.right_stage = parent;
                self.restore_plugin_scroll();
            }
        }
        #[cfg(feature = "visual-fixture")]
        if self.demo.active && self.global.route.is_some() { return; }
        if self.state.connection != ConnectionStatus::Connected {
            self.plugin_views.check_tasks = true;
        } else if self.global.catalog_loaded && !self.address_loading {
            let check = std::mem::take(&mut self.plugin_views.check_tasks);
            let stale: Vec<_> = enabled.iter().filter(|id| self.plugin_views.task_reads.get(*id).is_some_and(|due| *due <= self.now_ms)
                || check && self.active_plugin() != Some(id) && self.has_global_task(id))
                .filter(|id| !self.plugin_views.loading(id)).cloned().collect();
            for id in stale {
                self.plugin_views.task_reads.remove(&id);
                let intent = self.request_plugin_view_state(String::new(), id.clone());
                self.plugin_views.loading.entry(id).and_modify(|read| read.2 = true);
                self.frame_intents.push(intent);
            }
            if let Some(id) = waking
                && self.plugin_views.health_reads.get(&id).is_some_and(|due| *due <= self.now_ms)
                && !self.plugin_views.loading(&id) && !self.plugin_views.ready.contains_key(&id)
            {
                self.plugin_views.health_reads.remove(&id);
                let intent = self.request_plugin_view_state(String::new(), id);
                self.frame_intents.push(intent);
            }
        }
        if matches!(self.global.route, Some(crate::global_stage::GlobalRoute::Settings { .. })) { return; }
        let active = self.active_plugin().filter(|plugin| self.state.plugin_enabled(plugin)).map(str::to_owned);
        if self.address_loading || self.state.connection != ConnectionStatus::Connected || active.is_none() {
            self.plugin_views.refreshed = None;
            return;
        }
        let id = active.unwrap();
        if self.plugin_views.refreshed.as_ref() == Some(&id) { return; }
        let session = if self.global.route.is_some() {
            if !self.global.catalog_loaded { return; }
            String::new()
        } else {
            let Some(session) = self.state.session.as_ref().map(|s| s.uid.clone()) else { return; };
            session
        };
        if self.plugin_views.loading(&id) || self.plugin_views.ready.contains_key(&id) { return; }
        self.plugin_views.refreshed = Some(id.clone());
        let intent = self.request_plugin_view_state(session, id);
        self.frame_intents.push(intent);
    }

    /// The next read that a frame can start. A blocked read needs no timer.
    pub(super) fn next_task_read(&self) -> Option<u64> {
        if self.state.connection != ConnectionStatus::Connected || self.address_loading || !self.global.catalog_loaded { return None; }
        let tasks = self.plugin_views.task_reads.iter().filter(|(id, _)| self.state.plugin_enabled(id) && !self.plugin_views.loading(id))
            .map(|(_, due)| *due);
        let health = self.health_read_plugin()
            .filter(|id| !self.plugin_views.loading(id) && !self.plugin_views.ready.contains_key(*id))
            .and_then(|id| self.plugin_views.health_reads.get(id).copied());
        tasks.chain(health).min()
    }

    fn request_plugin_view_state(&mut self, session_uid: String, plugin_id: String) -> ClientIntent {
        let request = self.state.next_op_id();
        self.plugin_views.loading.insert(plugin_id.clone(), (request.clone(), Default::default(), false));
        ClientIntent::PluginViewState { session_uid, plugin_id, request }
    }

    pub(super) fn plugin_scroll(&mut self, sidebar: bool) -> &mut f32 {
        if sidebar { &mut self.page_interaction.sidebar_scroll }
        else if self.global.route.is_some() { &mut self.global.scroll }
        else { &mut self.diff_scroll_y }
    }

    pub(super) fn finish_local_scroll(&mut self, instance: &str, key: &str, restore: bool) {
        if !self.page_interaction.local_scroll.as_ref().is_some_and(|scroll| scroll.instance == instance && scroll.key == key) {
            return;
        }
        let saved = self.page_interaction.local_scroll.take().unwrap();
        self.page_interaction.scroll_target = None;
        if restore && let Some((sidebar, landed)) = saved.landed {
            let offset = self.plugin_scroll(sidebar);
            if (*offset - landed).abs() <= 2.0 {
                *offset = saved.before[usize::from(sidebar)];
                for page in self.plugin_views.queries.values_mut() { page.clear_origin(); }
            }
        }
    }

    pub(super) fn finish_plugin_frame(&mut self) {
        if self.page_frame.drawer_key.is_none() { self.page_interaction.drawer_closed = None; }
        if !self.page_frame.narrow_detail && self.close_collection_detail() { self.needs_rerender = true; }
        if self.page_frame.picker_scroll.is_none() { self.close_picker(); }
        self.finish_queries();
        if self.page_interaction.scroll_target.as_ref().is_some_and(|(_, until)| until.is_none()) {
            if let Some((instance, section)) = self.page_frame.scroll_expand.take() {
                self.state.set_local_value(&instance, &section, Value::Bool(true));
                self.needs_rerender = true;
            } else if let Some((delta, sidebar, stage)) = self.page_frame.scroll_target {
                let region = if sidebar { "plugin_sidebar" } else if self.global.route.is_some() { "global_stage" } else { "right_stage" };
                if let Some(scroll) = self.scroll_router_regions.iter().find(|scroll| scroll.id.as_str() == region) {
                    let y = (scroll.offset_y + delta).clamp(0.0, scroll.max_y);
                    *self.plugin_scroll(sidebar) = y;
                    if let Some(local) = &mut self.page_interaction.local_scroll { local.landed = Some((sidebar, y)); }
                }
                if stage {
                    self.page_interaction.scroll_target = None;
                } else if let Some((_, until)) = &mut self.page_interaction.scroll_target {
                    *until = Some(self.now_ms.saturating_add(1_200));
                }
                self.needs_rerender = true;
            } else {
                self.page_interaction.scroll_target = None;
                self.page_interaction.local_scroll = None;
            }
        }
        self.plugin_views.anchor = None;
        super::plugin_runs::flush_pending_task_stops(&mut self.task_runs, &mut self.cancelling_tasks, &mut self.frame_intents);
        if !self.page_frame.receipts { return; }
        let Some(plugin) = self.active_plugin().map(str::to_owned) else { return; };
        let global = self.global.route.is_some();
        let left = if global { self.global.max_scroll - self.global.scroll } else { self.right_stage_metrics.max_scroll_y - self.diff_scroll_y };
        let session = if global { Some(String::new()) } else { self.state.session.as_ref().map(|s| s.uid.clone()) };
        let Some(session) = session else { return; };
        let Some(page) = self.plugin_views.pages.get_mut(&plugin) else { return; };
        if left > 120.0 {
            page.retry_on_scroll = false;
            return;
        }
        if !page.more || page.request.is_some() || page.retry_on_scroll { return; }
        let Some((ms, node, task)) = page.cursor.clone() else { return; };
        let request = self.state.next_op_id();
        page.request = Some(request.clone());
        self.frame_intents.push(ClientIntent::PluginReceipts { session_uid: session, plugin_id: plugin,
            request, before_ms: ms.to_string(), before_node_id: node.map(|node| node.to_string()), before_task_id: task });
    }

    pub(super) fn plugin_reply(&mut self, kind: PluginRequest, plugin: String, request: String, status: u16, payload: Value, intents: &mut Vec<ClientIntent>) {
        if !self.state.plugin_enabled(&plugin) { return; }
        match kind {
            PluginRequest::Query => return self.query_reply(&request, status, &payload),
            PluginRequest::ViewState => {
                if self.plugin_views.loading.get(&plugin).is_none_or(|(id, ..)| id != &request) { return; }
                let (_, replay, tasks) = self.plugin_views.loading.remove(&plugin).unwrap();
                if status != 200 || payload["plugin_id"].as_str() != Some(&plugin) {
                    if self.plugin_views.run_after_edit.as_ref().is_some_and(|run| run.plugin_id == plugin) {
                        self.plugin_views.run_after_edit = None;
                        self.page_run_error(Some("Could not read the saved settings".into()));
                    }
                    if status == 401 {
                        self.plugin_views.task_reads.remove(&plugin);
                        self.plugin_views.health_reads.remove(&plugin);
                        return;
                    }
                    self.schedule_health_read(&plugin);
                    let active = replay.active_tasks.as_ref().map_or_else(|| self.has_global_task(&plugin), |tasks| !tasks.is_empty());
                    if !replay.task_receipts.is_empty() && !active { return; }
                    if tasks { self.plugin_views.task_reads.insert(plugin, self.now_ms.saturating_add(1_000)); }
                    return;
                }
                self.plugin_views.ready.insert(plugin, (payload, replay));
            }
            PluginRequest::Receipts => {
                let Some(page) = self.plugin_views.pages.get_mut(&plugin) else { return; };
                if page.request.as_deref() != Some(&request) { return; }
                page.request = None;
                if status != 200 {
                    page.retry_on_scroll = true;
                    return;
                }
                page.more = payload.as_array().is_some_and(|rows| rows.len() == RECEIPT_PAGE);
                page.cursor = payload.as_array().and_then(|rows| rows.last()).and_then(receipt_place);
                if status == 200 && let Some(data) = self.state.plugin_view_data.get_mut(&plugin) {
                    merge_receipts(&mut data["recent_receipts"], payload);
                }
            }
            PluginRequest::Task => self.settle_task_reply(&plugin, &request, status, &payload, intents),
            PluginRequest::UiCall => {
                if self.plugin_views.pending.as_ref().is_none_or(|(call, _)| call.op != request || call.plugin != plugin) { return; }
                let (call, confirmed) = self.plugin_views.pending.take().unwrap();
                if status == 401 || status == 0 {
                    self.plugin_views.coalesced_next = None;
                }
                if status == 409 && !confirmed && payload["code"] == "confirm_required"
                    && let Some(reason) = payload["reason"].as_str()
                {
                    self.close_transient_overlays();
                    self.plugin_views.confirmation = Some(Confirmation { call, reason: reason.into(), confirm_focused: false });
                    intents.push(ClientIntent::BlurComposer);
                } else if status != 200 || payload["is_error"] == true {
                    self.plugin_views.run_after_edit = None;
                    let content = (payload["is_error"] == true).then(|| payload["content"].as_str()).flatten()
                        .and_then(|text| text.lines().next()).map(str::trim).filter(|line| !line.is_empty());
                    let text = if let Some(line) = content {
                        format!("{}: {line}", call.plugin_title)
                    } else {
                        ["/error/message", "/message"].iter().find_map(|path| payload.pointer(path)
                            .and_then(Value::as_str).filter(|text| !text.trim().is_empty()))
                            .unwrap_or("Plugin action failed").into()
                    };
                    self.state.toast = Some(ToastMessage { text, tone: ToastTone::Danger });
                } else {
                    self.apply_ui_live_state(&call, &payload);
                    self.arm_plugin_undo(&call, &payload);
                    self.settle_batch(&call);
                    if !confirmed && (call.action.starts_with("nav") || call.action.contains("/selection/")) {
                        self.open_collection_detail();
                    }
                    if let Some((view_id, param)) = call.then_open {
                        let current = match &self.global.route {
                            Some(crate::global_stage::GlobalRoute::Page { plugin: active, view, param })
                                if *active == call.plugin => Some((view, param)),
                            None => match &self.right_stage {
                                RightStageMode::PluginPanel { plugin_id, view_id, param }
                                    if *plugin_id == call.plugin => Some((view_id, param)),
                                _ => None,
                            },
                            _ => None,
                        };
                        if call.session.is_empty() == self.global.route.is_some()
                            && current.is_some_and(|(v, p)| instance(&call.plugin, v, p.as_deref()) == call.instance)
                        {
                            if self.global.route.is_some() {
                                self.open_global_plugin(&call.plugin, Some(&view_id), param, intents);
                            } else {
                                self.open_plugin_page(&call.plugin, &view_id, param);
                            }
                        }
                    }
                    self.dispatch_coalesced_plugin_call(intents);
                    let has_run = self.plugin_views.run_after_edit.as_ref().is_some_and(|run| run.plugin_id == call.plugin);
                    if self.plugin_views.pending.is_none()
                        && (has_run || self.state.session.is_none() || self.team.is_some())
                    {
                        self.plugin_views.ready.remove(&call.plugin);
                        intents.push(self.request_plugin_view_state(call.session, call.plugin));
                    }
                }
            }
        }
        self.dispatch_coalesced_plugin_call(intents);
        self.needs_rerender = true;
    }

    fn arm_plugin_undo(&mut self, call: &Invocation, reply: &Value) {
        self.undo_toast.take_if(|toast| toast.action == "plugin:undo");
        let Ok(undo) = serde_json::from_value::<vf_harness_proto::view::ViewUndo>(reply["undo"].clone()) else { return };
        if undo.label.trim().is_empty() || undo.tool.trim().is_empty() { return; }
        let inverse = Invocation {
            tool: undo.tool, args: Value::Object(undo.args), then_open: None, selection: Default::default(),
            label: "Undo".into(), title: undo.label.clone(), ..call.clone()
        };
        self.undo_toast = Some(super::UndoToast {
            text: undo.label,
            action_label: "Undo".into(),
            action: "plugin:undo".into(),
            payload: json!(inverse).to_string(),
            until_ms: self.now_ms.saturating_add(super::UNDO_TOAST_MS),
            tone: ToastTone::Default,
        });
    }

    pub(super) fn plugin_undo_available(&self) -> bool {
        !self.has_modal_overlay() && self.plugin_views.pending.is_none()
            && !self.composer.focused && !self.composer.is_composing && self.page_interaction.edit.is_none()
            && !self.page_interaction.menu_search_focused && self.workspace_editor.is_none() && self.sessions.editing.is_none()
            && !self.page_interaction.picker.as_ref().is_some_and(|p| p.search_focused || p.composing)
            && self.state.connection == ConnectionStatus::Connected
            && self.undo_toast.as_ref().is_some_and(|toast|
                toast.action == "plugin:undo" && self.now_ms < toast.until_ms)
    }

    pub(super) fn undo_plugin_call(&mut self, payload: &str, intents: &mut Vec<ClientIntent>) {
        let Ok(mut call) = serde_json::from_str::<Invocation>(payload) else { return };
        if self.plugin_views.pending.is_some() || self.plugin_views.confirmation.is_some()
            || self.state.connection != ConnectionStatus::Connected || !self.state.plugin_enabled(&call.plugin)
            || !call.session.is_empty() && !self.state.session.as_ref().is_some_and(|s| s.uid == call.session)
        {
            return;
        }
        call.op = self.state.next_op_id();
        intents.push(call.intent(false));
        self.plugin_views.pending = Some((call, false));
    }

    pub(super) fn dispatch_coalesced_plugin_call(&mut self, intents: &mut Vec<ClientIntent>) {
        if self.plugin_views.pending.is_some() || self.plugin_views.confirmation.is_some() { return; }
        let Some(call) = self.plugin_views.coalesced_next.take() else { return; };
        if self.state.connection == ConnectionStatus::Connected
            && self.state.plugin_enabled(&call.plugin)
            && (call.session.is_empty() || self.state.session.as_ref().is_some_and(|s| s.uid == call.session))
        {
            intents.push(call.intent(false));
            self.plugin_views.pending = Some((call, false));
        }
    }

    fn apply_ui_live_state(&mut self, call: &Invocation, payload: &Value) {
        let plugin = &call.plugin;
        if !self.state.plugin_enabled(plugin)
            || (!call.session.is_empty() && !self.state.session.as_ref().is_some_and(|s| s.uid == call.session))
        {
            return;
        }
        let Some(live) = payload["live_state"].as_object() else { return; };
        let seq = payload["live_state_seq"].as_u64();
        if self.plugin_patch_blocked() && call.then_open.is_none() {
            if self.state.plugin_live_state_is_current(plugin, seq) {
                let patch = PluginViewPatch {
                    plugin_id: plugin.clone(), live_state_seq: seq,
                    live_state: live.iter().map(|(key, value)| (key.clone(), value.clone())).collect(),
                    ..Default::default()
                };
                PluginViewStore::merge_patch(self.plugin_views.buffered.entry(plugin.clone()).or_default(), patch);
            }
            return;
        }
        if !self.state.accept_plugin_live_state(plugin, seq) { return; }
        self.state.plugin_view_data.entry(plugin.clone()).or_insert_with(|| json!({}))["live_state"] = payload["live_state"].clone();
        // A buffered delta can span the snapshot. Future merges must start at its sequence.
        if let Some(seq) = seq {
            let pending = self.plugin_views.buffered.get_mut(plugin).into_iter()
                .chain(self.plugin_views.loading.get_mut(plugin).map(|(_, patch, _)| patch))
                .chain(self.plugin_views.ready.get_mut(plugin).map(|(_, patch)| patch));
            for patch in pending {
                if patch.live_state_seq.is_some_and(|old| old <= seq) {
                    patch.live_state.clear();
                    patch.live_state_seq = None;
                }
            }
        }
    }

    fn apply_plugin_view_state(&mut self, plugin: String, mut payload: Value, replay: PluginViewPatch) {
        let was_waking = self.plugin_service_waking(&plugin);
        let before = self.listed_tasks(&plugin);
        let current = self.active_plugin() == Some(plugin.as_str());
        let seq = payload.as_object_mut().and_then(|object| object.remove("live_state_seq")).and_then(|seq| seq.as_u64());
        let accept_live = self.state.accept_plugin_live_state(&plugin, seq);
        let data = self.state.plugin_view_data.entry(plugin.clone()).or_insert_with(|| json!({}));
        if !accept_live {
            payload["live_state"] = std::mem::take(&mut data["live_state"]);
        }
        let was_empty = data.as_object().is_none_or(serde_json::Map::is_empty);
        let media_changed = if was_empty {
            payload["recent_media_receipts"].as_array().is_some_and(|rows| !rows.is_empty())
                || payload["recent_receipts"].as_array().is_some_and(|rows| !rows.is_empty())
        } else {
            payload["recent_media_receipts"] != data["recent_media_receipts"]
                || payload["recent_receipts"].as_array().is_some_and(|fresh| fresh.iter().any(|receipt|
                    !data["recent_receipts"].as_array().is_some_and(|saved| saved.contains(receipt))))
        };
        if current && media_changed {
            for page in self.plugin_views.queries.values_mut() { page.invalidate_media(); }
        }
        if current && !was_empty && payload["user_docs"] != data["user_docs"] {
            let mut docs_patch = PluginViewPatch { plugin_id: plugin.clone(), ..Default::default() };
            for map in [data["user_docs"].as_object(), payload["user_docs"].as_object()].into_iter().flatten() {
                for key in map.keys() {
                    if payload["user_docs"][key] != data["user_docs"][key] {
                        docs_patch.user_docs.entry(key.clone()).or_default();
                    }
                }
            }
            for page in self.plugin_views.queries.values_mut() { page.invalidate(&docs_patch); }
        }
        let saved = std::mem::take(&mut data["recent_receipts"]);
        let fresh = payload["recent_receipts"].as_array().is_some_and(|rows| rows.len() == RECEIPT_PAGE);
        let page = self.plugin_views.pages.entry(plugin.clone()).or_default();
        if page.cursor.is_none() {
            page.more = fresh;
            page.cursor = payload["recent_receipts"].as_array().and_then(|rows| rows.last()).and_then(receipt_place);
        }
        merge_receipts(&mut payload["recent_receipts"], saved);
        if let Ok(health) = serde_json::from_value::<ServiceHealthView>(payload["service_health"].clone()) {
            self.state.boundary.service_health(&plugin, health);
        }
        *data = payload;
        self.plugin_views.last_update.insert(plugin.clone(), self.local_clock_ms);
        self.state.apply_plugin_view_patch(replay);
        if current && was_waking && self.plugin_service_health(&plugin) == Some(&ServiceHealthView::Running) {
            self.clear_plugin_queries();
        }
        self.schedule_health_read(&plugin);
        self.settle_ended_tasks(&plugin, &before);
        if self.plugin_views.pending.is_none() && self.plugin_views.confirmation.is_none()
            && self.plugin_views.run_after_edit.as_ref().is_some_and(|run| run.plugin_id == plugin)
            && let Some(mut run) = self.plugin_views.run_after_edit.take()
        {
            let current = match &self.global.route {
                Some(crate::global_stage::GlobalRoute::Page { plugin: active, view, param }) if *active == plugin =>
                    Some((view, param)),
                None => match &self.right_stage {
                    RightStageMode::PluginPanel { plugin_id, view_id, param } if *plugin_id == plugin => Some((view_id, param)),
                    _ => None,
                },
                _ => None,
            };
            if let Some((view_id, param)) = current && instance(&plugin, view_id, param.as_deref()) == run.instance_id
                && let Some(view) = self.state.plugin_registrations[&plugin].views.iter().find(|view| view.id == *view_id)
            {
                run.doc = std::sync::Arc::new(document(&self.state, &plugin, view, param.as_deref()));
                let local = self.state.local_states.get(&run.instance_id).cloned().unwrap_or_else(|| json!({}));
                let ctx = EvalContext { doc: &run.doc, local: &local, item: run.item.as_ref() };
                if run.disabled.as_deref().is_none_or(|expr|
                    eval_expr(expr, &ctx, &EvalBudget::default()).ok().and_then(|v| v.as_bool()) != Some(true))
                {
                    let mut intents = Vec::new();
                    self.activate_view_action(run, &mut intents);
                    self.frame_intents.extend(intents);
                }
            }
        }
    }

    pub(super) fn confirm_plugin_call(&mut self, intents: &mut Vec<ClientIntent>) {
        let Some(confirmation) = self.plugin_views.confirmation.take() else { return; };
        let call = confirmation.call;
        if self.state.plugin_enabled(&call.plugin) && self.state.connection == ConnectionStatus::Connected {
            intents.push(call.intent(true));
            self.plugin_views.pending = Some((call, true));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{app::RenderedAppFrame, global_stage::GlobalRoute, state::PluginRegistration};
    use vf_gpui::scene::DrawCommand;
    use vf_harness_proto::{ext::Origin, tree::SessionMeta};

    fn catalog_app() -> VfWebApp {
        let mut app = VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.set_reduced_motion(true);
        app.state.connection = ConnectionStatus::Connected;
        app.global.catalog_loaded = true;
        app.now_ms = 100;
        let view = serde_json::from_value(json!({"id":"items","title":"Items","spec":{"sections":[
            {"kind":"section","children":[{"kind":"list","query":{"tool":"catalog.list"},
                "template":{"kind":"item","title":"{$item.name}"}}]}
        ]}})).unwrap();
        app.state.register_plugin_entry(PluginRegistration {
            plugin_id: "catalog".into(), origin: Origin::UserGlobal, views: vec![view], ..Default::default()
        });
        app.set_global_route(Some(GlobalRoute::Page { plugin: "catalog".into(), view: "items".into(), param: None }));
        app
    }

    fn catalog_read(frame: &RenderedAppFrame) -> String {
        frame.intents.iter().find_map(|intent| match intent {
            ClientIntent::PluginViewState { session_uid, plugin_id, request }
                if session_uid.is_empty() && plugin_id == "catalog" => Some(request.clone()),
            _ => None,
        }).expect("a global view state read")
    }

    fn reply_catalog(app: &mut VfWebApp, request: String, status: u16, health: Option<ServiceHealthView>) {
        let payload = json!({"plugin_id":"catalog","service_health":health,"active_tasks":[]});
        app.plugin_reply(PluginRequest::ViewState, "catalog".into(), request, status, payload, &mut Vec::new());
    }

    #[test]
    fn sessionless_plugin_rechecks_service_until_queries_can_run() {
        let mut app = catalog_app();
        let first = app.render_frame(1200.0, 760.0, 1.0);
        let read = catalog_read(&first);
        let early_query = first.intents.iter().find_map(|intent| match intent {
            ClientIntent::PluginQuery { request, .. } => Some(request.clone()),
            _ => None,
        }).expect("a query before the first health snapshot");
        app.query_reply(&early_query, 503, &Value::Null);
        reply_catalog(&mut app, read, 200, Some(ServiceHealthView::Starting));
        let starting = |frame: &RenderedAppFrame| frame.scene.all_commands()
            .any(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text == "Starting service"));
        assert!(starting(&app.render_frame(1200.0, 760.0, 1.0)));
        assert!(app.plugin_views.task_reads.is_empty());
        assert_eq!(app.next_task_read(), Some(350));
        assert_eq!(app.compute_next_timer_ms(), Some(250));

        app.now_ms = 349;
        assert!(!app.render_frame(1200.0, 760.0, 1.0).intents.iter()
            .any(|intent| matches!(intent, ClientIntent::PluginViewState { .. } | ClientIntent::PluginQuery { .. })));
        app.now_ms += 1;
        let retry = catalog_read(&app.render_frame(1200.0, 760.0, 1.0));
        assert_eq!(app.next_task_read(), None);
        reply_catalog(&mut app, retry, 503, None);
        assert_eq!(app.compute_next_timer_ms(), Some(250));

        app.now_ms += 250;
        let retry = catalog_read(&app.render_frame(1200.0, 760.0, 1.0));
        reply_catalog(&mut app, retry, 200, Some(ServiceHealthView::Restarting {
            crash_count: 1, reason: String::new(), stderr: String::new(),
        }));
        app.render_frame(1200.0, 760.0, 1.0);
        assert_eq!(app.compute_next_timer_ms(), Some(250));

        app.now_ms += 250;
        let retry = catalog_read(&app.render_frame(1200.0, 760.0, 1.0));
        reply_catalog(&mut app, retry, 200, Some(ServiceHealthView::Running));
        let running = app.render_frame(1200.0, 760.0, 1.0);
        assert!(!starting(&running));
        assert!(running.intents.iter().any(|intent| matches!(intent,
            ClientIntent::PluginQuery { session_uid, plugin_id, tool, request, .. }
                if session_uid.is_empty() && plugin_id == "catalog" && tool == "catalog.list" && request != &early_query)));
        assert_eq!(app.next_task_read(), None);
        assert_eq!(app.compute_next_timer_ms(), None);
    }

    #[test]
    fn sessionless_plugin_stops_health_reads_on_scope_or_terminal_health_changes() {
        for reason in ["route", "session", "disabled", "stopped", "quarantined", "unauthorized"] {
            let mut app = catalog_app();
            let read = catalog_read(&app.render_frame(1200.0, 760.0, 1.0));
            reply_catalog(&mut app, read, 200, Some(ServiceHealthView::Starting));
            app.render_frame(1200.0, 760.0, 1.0);
            assert_eq!(app.compute_next_timer_ms(), Some(250));
            match reason {
                "route" => app.set_global_route(None),
                "session" => app.state.session = Some(SessionMeta {
                    uid: "session".into(), title: "Session".into(), active_branch: "main".into(),
                    archived: false, created_ms: 0, workspace_root: ".".into(),
                }),
                "disabled" => app.state.plugin_registrations.get_mut("catalog").unwrap().disabled = true,
                "stopped" => app.state.boundary.service_health("catalog", ServiceHealthView::Stopped),
                "quarantined" => app.state.boundary.service_health("catalog", ServiceHealthView::Quarantined {
                    crash_count: 3, span_s: 10, reason: String::new(), stderr: String::new(),
                }),
                "unauthorized" => {
                    // A refresh may overlap a scheduled check.
                    let ClientIntent::PluginViewState { request, .. } =
                        app.request_plugin_view_state(String::new(), "catalog".into()) else { unreachable!() };
                    reply_catalog(&mut app, request, 401, None);
                    assert!(app.plugin_views.health_reads.is_empty());
                }
                _ => unreachable!(),
            }
            assert_eq!(app.next_task_read(), None, "{reason}");
            for elapsed in [0, 250] {
                app.now_ms += elapsed;
                let frame = app.render_frame(1200.0, 760.0, 1.0);
                assert_eq!(app.compute_next_timer_ms(), None, "{reason}");
                assert!(!frame.intents.iter().any(|intent| matches!(intent, ClientIntent::PluginViewState { .. })), "{reason}");
                assert!(app.plugin_views.health_reads.is_empty(), "{reason}");
            }
        }
    }

    #[test]
    fn then_open_uses_published_state_before_the_stream_and_ignores_older_live_state() {
        let mut app = VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.set_reduced_motion(true);
        app.state.connection = ConnectionStatus::Connected;
        app.state.session = Some(SessionMeta {
            uid: "session".into(), title: "Session".into(), active_branch: "main".into(),
            archived: false, created_ms: 0, workspace_root: ".".into(),
        });
        let views = serde_json::from_value(json!([
            {"id":"items","title":"Items","spec":{"sections":[
                {"kind":"section","children":[{"kind":"text","value":"'Items'"}]}
            ]}},
            {"id":"detail","title":"Item {$doc.ref}","param":"ref","data":{"image":"state.image"},"spec":{
                "sections":[
                    {"kind":"section","when":"$doc.image.ref != $doc.ref","children":[
                        {"kind":"text","value":"'Load details'"}
                    ]},
                    {"kind":"section","when":"$doc.image.ref == $doc.ref","children":[
                        {"kind":"stage","images_expr":"$doc.image.items",
                            "on_next":{"kind":"set_local","key":"step","value":"$doc.image.next"}}
                    ]}
                ]
            }}
        ])).unwrap();
        app.state.register_plugin_entry(PluginRegistration {
            plugin_id: "catalog".into(), origin: Origin::Project, views, ..Default::default()
        });
        app.open_plugin_page("catalog", "items", None);
        app.plugin_views.full_stage = true;
        let initial = app.render_frame(1200.0, 760.0, 1.0);
        let read = initial.intents.iter().find_map(|intent| match intent {
            ClientIntent::PluginViewState { request, .. } => Some(request.clone()),
            _ => None,
        }).unwrap();
        app.plugin_views.pending = Some((Invocation {
            session: "session".into(), plugin: "catalog".into(), op: "open".into(), tool: "catalog.open".into(),
            args: json!({}), title: "Open".into(), label: "Open".into(), plugin_title: "Catalog".into(),
            action: "open".into(), instance: instance("catalog", "items", None),
            then_open: Some(("detail".into(), Some("#3".into()))), selection: Default::default(),
        }, false));
        let image = |reference: &str, next: &str| json!({
            "ref":reference,"next":next,"items":[{"hash":"ab".repeat(32),"width":40,"height":30}],
        });
        let reply = json!({"is_error":false,"live_state_seq":5,"live_state":{"image":image("#3", "#4")}});
        app.plugin_reply(PluginRequest::UiCall, "catalog".into(), "open".into(), 200, reply, &mut Vec::new());
        let frame = app.render_frame(1200.0, 760.0, 1.0);
        assert!(!frame.scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text == "Load details")));
        assert!(app.page_frame.stage_steps.iter().any(|(_, steps)| steps[1].is_some()));
        let (handled, _) = app.route_key_down(false, false, false, false, "ArrowRight".into(), "session", "main");
        assert!(handled);
        assert_eq!(app.state.local_states[&instance("catalog", "detail", Some("#3"))]["step"], "#4");

        let stale = || PluginViewPatch { plugin_id: "catalog".into(), live_state_seq: Some(4),
            live_state: BTreeMap::from([("image".into(), image("#2", "#3"))]), ..Default::default() };
        app.queue_plugin_patch(stale());
        app.plugin_reply(PluginRequest::ViewState, "catalog".into(), read, 200,
            json!({"plugin_id":"catalog","live_state_seq":4,"live_state":{"image":image("#2", "#3")}}), &mut Vec::new());
        app.render_frame(1200.0, 760.0, 1.0);
        assert_eq!(app.state.plugin_view_data["catalog"]["live_state"]["image"], image("#3", "#4"));

        app.queue_plugin_patch(PluginViewPatch { plugin_id: "catalog".into(), live_state_seq: Some(6),
            live_state: BTreeMap::from([("image".into(), image("#3", "#5"))]), ..Default::default() });
        app.render_frame(1200.0, 760.0, 1.0);
        assert_eq!(app.state.plugin_view_data["catalog"]["live_state"]["image"], image("#3", "#5"));
    }

    #[test]
    fn fenced_stream_accepts_a_fresh_store_snapshot() {
        let mut app = catalog_app();
        app.state.apply_plugin_view_patch(PluginViewPatch {
            plugin_id: "catalog".into(), live_state_seq: Some(5),
            live_state: BTreeMap::from([("item".into(), json!("previous"))]), ..Default::default()
        });
        assert!(!app.state.plugin_live_state_is_current("catalog", Some(0)));
        app.state.fence_stream(ConnectionStatus::Reconnecting { retry_in_s: 1 });
        app.state.connection = ConnectionStatus::Connected;
        let read = catalog_read(&app.render_frame(1200.0, 760.0, 1.0));
        app.plugin_reply(PluginRequest::ViewState, "catalog".into(), read, 200,
            json!({"plugin_id":"catalog","live_state_seq":0,"live_state":{"item":"fresh"}}), &mut Vec::new());
        app.render_frame(1200.0, 760.0, 1.0);
        assert_eq!(app.state.plugin_view_data["catalog"]["live_state"]["item"], "fresh");
    }

    #[test]
    fn an_edit_reply_waits_for_the_open_menu_before_applying_live_state() {
        let mut app = catalog_app();
        app.state.apply_plugin_view_patch(PluginViewPatch {
            plugin_id: "catalog".into(), live_state_seq: Some(4),
            live_state: BTreeMap::from([("item".into(), json!("before"))]), ..Default::default()
        });
        app.plugin_views.pending = Some((Invocation {
            session: String::new(), plugin: "catalog".into(), op: "edit".into(), tool: "catalog.edit".into(),
            args: json!({}), title: "Edit".into(), label: "Edit".into(), plugin_title: "Catalog".into(),
            action: "edit".into(), instance: instance("catalog", "items", None),
            then_open: None, selection: Default::default(),
        }, false));
        app.page_interaction.menu = Some("menu".into());
        app.plugin_reply(PluginRequest::UiCall, "catalog".into(), "edit".into(), 200,
            json!({"is_error":false,"live_state_seq":5,"live_state":{"item":"after"}}), &mut Vec::new());
        app.prepare_plugin_frame();
        assert_eq!(app.state.plugin_view_data["catalog"]["live_state"]["item"], "before");
        assert_eq!(app.plugin_views.buffered["catalog"].live_state_seq, Some(5));
        app.page_interaction.menu = None;
        app.prepare_plugin_frame();
        assert_eq!(app.state.plugin_view_data["catalog"]["live_state"]["item"], "after");
        assert!(!app.state.plugin_live_state_is_current("catalog", Some(4)));
    }

    #[test]
    fn plugin_undo_uses_the_reply_scope_and_expires_without_a_timer() {
        use crate::app::UiEvent;
        for trigger in ["expire", "click", "key", "composer"] {
            let mut app = VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
            app.set_reduced_motion(true);
            app.state.connection = ConnectionStatus::Connected;
            app.state.register_plugin_entry(PluginRegistration { plugin_id: "home".into(), ..Default::default() });
            app.plugin_views.pending = Some((Invocation {
                session: String::new(), plugin: "home".into(), op: "change".into(), tool: "level.set".into(),
                args: json!({"level": 2}), title: "Level".into(), label: "Set".into(), plugin_title: "Home".into(),
                action: "s0/a0".into(), instance: "home/settings/".into(), then_open: None, selection: Default::default(),
            }, false));
            let payload = json!({"undo":{"label":"Level changed","tool":"level.set","args":{"level":1}}});
            app.dispatch_ui_event(UiEvent::PluginReply { kind: PluginRequest::UiCall, plugin_id: "home".into(),
                request: "change".into(), status: 200, payload: payload.to_string() });
            assert_eq!(app.undo_toast.as_ref().map(|toast| toast.until_ms), Some(6_000));
            app.render_frame(1024.0, 768.0, 1.0);
            assert_eq!(app.compute_next_timer_ms(), Some(6_000));
            let mut intents = Vec::new();
            match trigger {
                "click" => { app.handle_hit_action("toast:action", "", &mut intents); }
                "key" | "composer" => {
                    app.composer.focused = trigger == "composer";
                    let (handled, key_intents) = app.route_key_down_with_repeat(true, false, false, false,
                        "z".into(), false, "", "");
                    if trigger == "key" { assert!(handled); }
                    intents = key_intents;
                }
                _ => {
                    app.dispatch_ui_event(UiEvent::Tick { now_ms: 5_999 });
                    assert!(app.undo_toast.is_some());
                    app.dispatch_ui_event(UiEvent::Tick { now_ms: 6_000 });
                    app.render_frame(1024.0, 768.0, 1.0);
                    assert_eq!(app.compute_next_timer_ms(), None);
                }
            }
            assert_eq!(app.undo_toast.is_some(), trigger == "composer");
            assert_eq!(intents.iter().filter(|intent| matches!(intent,
                ClientIntent::PluginUiCall { session_uid, plugin_id, tool, args, confirmed: false, op_id }
                    if session_uid.is_empty() && plugin_id == "home" && tool == "level.set"
                        && *args == json!({"level":1}) && op_id != "change")).count(), usize::from(matches!(trigger, "click" | "key")));
        }
    }

    #[test]
    fn isolated_page_retains_its_reset_and_disable_returns_to_details() {
        let mut app = VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let mut registration = PluginRegistration { plugin_id: "home".into(), content_hash: "test".into(), ..Default::default() };
        registration.views.push(serde_json::from_value(json!({"id":"devices","title":"Devices","spec":{"sections":[
            {"kind":"section","children":[{"kind":"item","title":"Lamp"}]}
        ]}})).unwrap());
        app.state.register_plugin_entry(registration.clone());
        app.right_stage = RightStageMode::PluginPanel { plugin_id: "home".into(), view_id: "devices".into(), param: None };
        app.state.apply_plugin_view_patch(PluginViewPatch { plugin_id: "home".into(), service_health: Some(ServiceHealthView::Quarantined {
            crash_count: 5, span_s: 20, reason: "crashed".into(), stderr: String::new(),
        }), ..Default::default() });
        let frame = app.render_frame(1440.0, 900.0, 2.0);
        assert!(frame.scene.hit_regions.iter().any(|region| region.action == "ring0:retry_plugin"));
        registration.disabled = true;
        app.state.register_plugin_entry(registration);
        app.render_frame(1440.0, 900.0, 2.0);
        assert_eq!(app.right_stage, RightStageMode::Details);
    }

    #[test]
    fn unresolved_record_waits_for_a_running_service_before_returning_to_the_list() {
        let mut app = VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let registration = serde_json::from_value::<PluginRegistration>(json!({
            "plugin_id":"home", "content_hash":"test", "origin":"project",
            "views":[
                {"id":"devices","title":"Devices","spec":{"sections":[{"kind":"section"}]}},
                {"id":"device","title":"{$doc.device.name}","param":"id",
                    "data":{"device":"state.device"},"spec":{"sections":[{"kind":"section"}]}},
            ]
        })).unwrap();
        app.state.register_plugin_entry(registration);
        let detail = RightStageMode::PluginPanel {
            plugin_id: "home".into(), view_id: "device".into(), param: Some("lamp".into()),
        };
        app.right_stage = detail.clone();
        app.state.plugin_view_data.insert("home".into(), json!({"plugin_id":"home","live_state":{}}));
        for health in [
            ServiceHealthView::Starting,
            ServiceHealthView::Stopped,
            ServiceHealthView::Quarantined { crash_count: 5, span_s: 20, reason: "crashed".into(), stderr: String::new() },
            ServiceHealthView::Running,
        ] {
            let running = health == ServiceHealthView::Running;
            app.queue_plugin_patch(PluginViewPatch { plugin_id: "home".into(), service_health: Some(health), ..Default::default() });
            app.prepare_plugin_frame();
            if running {
                assert!(matches!(&app.right_stage, RightStageMode::PluginPanel { view_id, param: None, .. } if view_id == "devices"));
            } else {
                assert_eq!(app.right_stage, detail);
            }
        }
    }

    #[test]
    fn plugin_full_stage_and_changes_maximum_are_independent() {
        let mut app = VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let plugin = RightStageMode::PluginPanel { plugin_id: "home".into(), view_id: "devices".into(), param: None };
        let mut intents = Vec::new();
        app.right_stage = RightStageMode::Changes;
        app.handle_hit_action("inspector:maximize", "", &mut intents);
        assert!(app.inspector_maximized && !app.plugin_views.full_stage);
        app.right_stage = plugin.clone();
        app.handle_hit_action("inspector:maximize", "", &mut intents);
        assert!(app.inspector_maximized && app.plugin_views.full_stage);
        assert!(app.close_escape_layer());
        assert_eq!(app.right_stage, plugin);
        assert!(app.inspector_maximized && !app.plugin_views.full_stage);
        assert!(app.close_escape_layer());
        assert_eq!(app.right_stage, RightStageMode::Closed);
        assert!(app.inspector_maximized);
    }

    #[test]
    fn tab_focus_keeps_plugin_patches_live() {
        let mut app = VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let mut registration = PluginRegistration { plugin_id: "home".into(), content_hash: "test".into(), ..Default::default() };
        registration.views.push(serde_json::from_value(json!({"id":"devices","title":"Devices","spec":{"sections":[
            {"kind":"section","children":[{"kind":"field","label":"Brightness","control":{
                "kind":"number","value":"$doc.lamp","on_change":{"kind":"set_local","key":"lamp"}
            }}]}
        ]},"data":{"lamp":"state.lamp"}})).unwrap());
        app.state.register_plugin_entry(registration);
        app.right_stage = RightStageMode::PluginPanel { plugin_id: "home".into(), view_id: "devices".into(), param: None };
        app.render_frame(1440.0, 900.0, 2.0);
        app.dispatch_ui_event(crate::app::UiEvent::KeyDown {
            key: "Tab".into(), shift: false, ctrl: false, alt: false, mod_primary: false, repeat: false,
        });
        assert!(app.page_interaction.focus.is_some() && app.page_interaction.edit.is_none());
        app.queue_plugin_patch(PluginViewPatch { plugin_id: "home".into(), live_state: BTreeMap::from([("lamp".into(), json!(50))]),
            ..Default::default() });
        app.prepare_plugin_frame();
        assert_eq!(app.state.plugin_view_data["home"]["live_state"]["lamp"], 50);
        app.dispatch_ui_event(crate::app::UiEvent::ComposerFocus { focused: true });
        assert!(app.page_interaction.focus.is_none());
    }

    #[test]
    fn buffered_documents_keep_their_scope_and_newest_revision() {
        let mut app = VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        app.state.register_plugin_entry(PluginRegistration {
            plugin_id: "studio".into(),
            origin: vf_harness_proto::ext::Origin::UserGlobal,
            ..Default::default()
        });
        let docs = |rev, value| {
            BTreeMap::from([("recipes".into(), BTreeMap::from([("catalog".into(),
                vf_harness_proto::ext::PluginDocument { rev, value: json!(value) },
            )]))])
        };
        let mut buffered = PluginViewPatch {
            plugin_id: "studio".into(),
            user_docs: docs(4, "portrait"),
            ..Default::default()
        };
        PluginViewStore::merge_patch(&mut buffered, PluginViewPatch {
            plugin_id: "studio".into(),
            docs: docs(8, "workspace recipe"),
            user_docs: docs(3, "previous portrait"),
            ..Default::default()
        });
        app.state.apply_plugin_view_patch(buffered);
        let state = &app.state.plugin_view_data["studio"];
        assert_eq!(state["user_docs"]["recipes"]["catalog"]["value"], "portrait");
        assert_eq!(state["workspace_docs"]["recipes"]["catalog"]["value"], "workspace recipe");
    }

    #[test]
    fn patches_apply_while_a_number_is_focused_and_wait_only_for_composition() {
        use crate::view_renderer::{InputKind, ViewButtonAction};
        for composing in [false, true] {
            let mut app = VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
            let mut registration = PluginRegistration { plugin_id: "studio".into(), content_hash: "test".into(), ..Default::default() };
            registration.views.push(serde_json::from_value(json!({"id":"create","title":"Create","spec":{"sections":[
                {"kind":"section","children":[{"kind":"item","title":"Image"}]}
            ]}})).unwrap());
            app.state.register_plugin_entry(registration);
            app.right_stage = RightStageMode::PluginPanel { plugin_id: "studio".into(), view_id: "create".into(), param: None };
            let images = ViewButtonAction {
                id: "side9/2".into(), plugin_id: "studio".into(), instance_id: "studio/create/".into(),
                action: serde_json::from_value(json!({"kind":"invoke","tool":"studio.workbench"})).unwrap(),
                doc: std::sync::Arc::new(Value::Null), item: None, value: json!(4),
                input: Some(InputKind::Number { min: Some(1.0), max: Some(8.0), step: 1.0, track: None, clearable: false, marks: Default::default() }),
                on_change: None, keep_menu_open: false, plugin_title: "Image Studio".into(), target_title: "Create".into(),
                button_label: None, disabled: None,
            };
            app.page_interaction.edit = Some((images, "4".into()));
            app.page_interaction.edit_composing = composing;
            for (ready, issue) in [(false, "1000x1400 must be a multiple of 16"), (true, "")] {
                app.queue_plugin_patch(PluginViewPatch { plugin_id: "studio".into(),
                    live_state: BTreeMap::from([("workbench".into(), json!({"ready":ready,"issue":issue}))]),
                    ..Default::default() });
                app.prepare_plugin_frame();
                let shown = app.state.plugin_view_data.get("studio").map(|data| data["live_state"]["workbench"].clone());
                if composing {
                    assert_eq!(shown, None, "a patch replaced the text being composed");
                } else {
                    assert_eq!(shown, Some(json!({"ready":ready,"issue":issue})));
                }
                assert_eq!(app.page_interaction.edit.as_ref().map(|(act, draft)| (act.id.as_str(), draft.as_str())),
                    Some(("side9/2", "4")));
            }
            app.page_interaction.edit_composing = false;
            app.prepare_plugin_frame();
            assert_eq!(app.state.plugin_view_data["studio"]["live_state"]["workbench"], json!({"ready":true,"issue":""}));
        }
    }

    #[test]
    fn patches_wait_for_a_control_menu_and_keep_its_scroll_anchor() {
        let mut app = VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let mut registration = PluginRegistration { plugin_id: "home".into(), content_hash: "test".into(), ..Default::default() };
        registration.views.push(serde_json::from_value(json!({"id":"events","title":"Events","spec":{"sections":[
            {"kind":"section","children":[{"kind":"item","title":"Event"}]}
        ]}})).unwrap());
        app.state.register_plugin_entry(registration);
        app.right_stage = RightStageMode::PluginPanel { plugin_id: "home".into(), view_id: "events".into(), param: None };
        app.page_interaction.menu = Some("menu".into());
        app.page_frame.first_visible = Some(("s0/0/key:17".into(), 132.0));
        app.queue_plugin_patch(PluginViewPatch { plugin_id: "home".into(), live_state: BTreeMap::from([("lamp".into(), json!(true))]),
            ..Default::default() });
        app.prepare_plugin_frame();
        assert!(!app.state.plugin_view_data.contains_key("home"));
        app.page_interaction.menu = None;
        app.prepare_plugin_frame();
        assert_eq!(app.state.plugin_view_data["home"]["live_state"]["lamp"], true);
        assert_eq!(app.plugin_views.anchor, Some(("s0/0/key:17".into(), 132.0)));
    }

    #[test]
    fn event_stream_opened_reconciles_media_and_docs_and_waking_patch_clears_queries() {
        let mut app = VfWebApp::new(vf_gpui::theme::ThemeMode::Light, false);
        let mut registration = PluginRegistration {
            plugin_id: "studio".into(),
            content_hash: "test".into(),
            origin: vf_harness_proto::ext::Origin::UserGlobal,
            ..Default::default()
        };
        registration.views.push(serde_json::from_value(json!({"id":"gallery","title":"Gallery","spec":{"sections":[
            {"kind":"section","children":[{"kind":"item","title":"Image"}]}
        ]}})).unwrap());
        app.state.register_plugin_entry(registration);
        app.global.catalog_loaded = true;
        app.global.route = Some(crate::global_stage::GlobalRoute::Page {
            plugin: "studio".into(),
            view: "gallery".into(),
            param: None,
        });
        app.state.connection = ConnectionStatus::Connected;
        app.prepare_plugin_frame();
        let req1 = match app.frame_intents.pop() {
            Some(ClientIntent::PluginViewState { request, .. }) => request,
            other => panic!("expected initial view-state request, got {other:?}"),
        };

        // Patch arriving during in-flight view-state is replayed on top of snapshot without regressing seq.
        assert!(app.ingest_global_plugin_patch(PluginViewPatch {
            plugin_id: "studio".into(),
            live_state_seq: Some(5),
            live_state: BTreeMap::from([("count".into(), json!(2))]),
            service_health: Some(ServiceHealthView::Starting),
            ..Default::default()
        }));
        app.plugin_reply(
            PluginRequest::ViewState,
            "studio".into(),
            req1,
            200,
            json!({
                "plugin_id": "studio",
                "live_state_seq": 4,
                "live_state": {"count": 1},
                "service_health": "starting",
                "recent_media_receipts": [],
                "recent_receipts": [],
                "user_docs": {"recipes": {"r1": {"rev": 1}}}
            }),
            &mut Vec::new(),
        );
        app.prepare_plugin_frame();
        assert_eq!(app.state.plugin_view_data["studio"]["live_state"]["count"], 2);

        // Waking -> Running patch clears cached plugin queries.
        let mut media_page = QueryPage::default();
        media_page.seed_test_plan(
            json!({"collection": "recipes"}),
            vec!["receipts.media".into(), "docs.user.recipes".into()],
            Some("gallery".into()),
        );
        app.plugin_views.queries.insert("q-media".into(), media_page);
        assert!(app.ingest_global_plugin_patch(PluginViewPatch {
            plugin_id: "studio".into(),
            service_health: Some(ServiceHealthView::Running),
            ..Default::default()
        }));
        app.prepare_plugin_frame();
        assert!(app.plugin_views.queries.is_empty(), "Running transition clears waking query failures");

        // Re-seed query page and verify silent EventStreamOpened refreshes and invalidates media + user_docs.
        let mut media_page = QueryPage::default();
        media_page.seed_test_plan(
            json!({"collection": "recipes"}),
            vec!["receipts.media".into()],
            Some("gallery".into()),
        );
        media_page.select_test_key("#1");
        app.plugin_views.queries.insert("q-media".into(), media_page);
        let mut docs_page = QueryPage::default();
        docs_page.seed_test_plan(
            json!({"collection": "recipes"}),
            vec!["docs.user.recipes".into()],
            None,
        );
        app.plugin_views.queries.insert("q-docs".into(), docs_page);

        app.dispatch_ui_event(crate::app::UiEvent::EventStreamOpened);
        app.prepare_plugin_frame();
        let req2 = match app.frame_intents.pop() {
            Some(ClientIntent::PluginViewState { request, .. }) => request,
            other => panic!("expected reconnect view-state request, got {other:?}"),
        };
        app.plugin_reply(
            PluginRequest::ViewState,
            "studio".into(),
            req2,
            200,
            json!({
                "plugin_id": "studio",
                "live_state_seq": 6,
                "live_state": {"count": 3},
                "service_health": "running",
                "recent_media_receipts": [{"task_id": "t2", "call_node_id": 2}],
                "recent_receipts": [],
                "user_docs": {"recipes": {"r1": {"rev": 2}}}
            }),
            &mut Vec::new(),
        );
        app.prepare_plugin_frame();
        assert!(app.plugin_views.queries["q-media"].is_dirty());
        assert!(app.plugin_views.queries["q-media"].selected.contains("#1"));
        assert!(app.plugin_views.queries["q-docs"].is_dirty());
    }
}
