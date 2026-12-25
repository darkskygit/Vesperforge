use super::*;

#[derive(Clone, Default)]
pub(crate) struct PickerState {
    pub id: String,
    pub search: String,
    pub composing: bool,
    pub due: Option<u64>,
    pub search_focused: bool,
    pub group: Option<String>,
    /// The groups of the last reply that no group or search narrowed.
    pub groups: Vec<Value>,
    pub group_scroll: f32,
    pub scroll: f32,
}

pub(super) struct Picker {
    pub(super) node: ViewNode,
    pub(super) id: String,
    pub(super) anchor: Rect,
    pub(super) item: Option<Value>,
}

fn bounds(view: Rect, anchor: Rect, groups: bool, preview: bool) -> Rect {
    if view.w < 720.0 {
        let h = (view.h * 0.80).min(520.0);
        return Rect::new(view.x, view.bottom() - h, view.w, h);
    }
    let w = (400.0_f32 + if groups { 180.0 } else { 0.0 } + if preview { 240.0 } else { 0.0 }).min(view.w);
    let below = anchor.bottom() + 4.0;
    let above = anchor.y - 4.0;
    let (below_avail, above_avail) = (view.bottom() - below, above - view.y);
    let h = 416.0_f32.min(below_avail.max(above_avail).max(0.0));
    let y = if below_avail >= h { below } else { above - h };
    Rect::new(anchor.x.clamp(view.x, view.right() - w), y.clamp(view.y, view.bottom() - h), w, h)
}

impl Draw<'_, '_> {
    pub(super) fn picker_label(&self, node: &ViewNode, item: Option<&Value>) -> String {
        let ViewNode::Picker { selected_label, selected_summary, .. } = node else { return String::new() };
        let label = self.text(selected_label, item);
        let summary = selected_summary.as_deref().map_or(String::new(), |value| self.text(value, item));
        if summary.is_empty() { label } else { format!("{label}  {summary}") }
    }

    pub(super) fn picker_trigger(&mut self, node: &ViewNode, rect: Rect, id: &str, item: Option<&Value>, hittable: bool, modified: bool) {
        let ViewNode::Picker { trigger, on_select, .. } = node else { unreachable!() };
        let enabled = !self.page.offline
            && self.page.invokes_available
            && self.page.service.as_ref().is_none_or(|health| *health == ServiceHealthView::Running)
            && (!on_select.is_invoke() || !self.page.state.is_read_only_member());
        let active = hittable && enabled;
        let label = self.picker_label(node, item);
        let open = self.page.interaction.picker.as_ref().is_some_and(|picker| picker.id == id);
        if *trigger == PickerTrigger::Button {
            // A touch target can start left of the column that clips it.
            let rect = Rect { x: rect.x.max(self.body.x), ..rect };
            let face = Rect { w: (rect.w - if modified { 10.0 } else { 0.0 }).max(0.0), ..rect };
            if modified { self.scene.dot(rect.right() - 4.0, rect.y + rect.h * 0.5, 3.0, self.pal.marker, 1.0, 0.0); }
            let style = ButtonKind::Ghost.style().disabled(!enabled);
            let style = ui::button::ButtonStyle { selected: open && active, ..if enabled { style.link_ink() } else { style } };
            let hit = ButtonHit { target: Some(rect), ..ButtonHit::new(if active { "view:picker" } else { "" }, id) };
            let hit = if active && self.ghost_width(&label) > face.w { hit.tip(&label, None) } else { hit };
            ui::button::page_button(self.scene, self.pal, face, style, &label, false, hit);
        } else {
            let truncated = ui::chip::choice_chip(self.scene, self.pal, self.measure, rect, &label, false, open && active, !enabled, modified);
            if active && truncated { ui::hit_with_tooltip(self.scene, rect, "view:picker", id, label, None); }
            else if active { ui::hit(self.scene, rect, "view:picker", id); }
        }
        if active && self.page.interaction.focus.as_deref() == Some(id) && !open {
            ui::input::row_focus(self.scene, self.pal, rect);
        }
        if open && active && rect.intersect(self.body).h > 0.0 {
            self.picker = Some(Picker { node: node.clone(), id: id.to_owned(), anchor: rect, item: item.cloned() });
        }
    }

    pub(super) fn picker_overlay(&mut self, picker: Picker) {
        let ViewNode::Picker { query, master_groups, preview, on_select, multiple, .. } = &picker.node else { unreachable!() };
        let Some(state) = &self.page.interaction.picker else { return; };
        let id = &picker.id;
        let item = picker.item.as_ref();
        let view = Rect::new(0.0, 0.0, self.scene.viewport_width(), self.scene.viewport_height());
        let popup = bounds(view, picker.anchor, master_groups.is_some(), !preview.is_empty());
        let two = master_groups.is_some() && popup.w >= 560.0;
        let side_preview = !preview.is_empty() && view.w >= 720.0;
        let h = if self.touch() { query.row_height.pixels().max(44.0) } else { query.row_height.pixels() };
        let group = two.then_some(state.group.as_ref()).flatten();
        let cache_id = format!("{id}/picker");
        let cache = self.queries.and_then(|queries| queries.get(&cache_id));
        let mut args = query.args.as_deref().map_or(Value::Null, |expr| self.value(expr, item));
        if !args.is_object() { args = json!({}); }
        args["q"] = json!(state.search);
        args["limit"] = json!(50);
        if let Some(group) = group { args["group"] = json!(group); }
        let search_h = if self.touch() { 44.0 } else { 32.0 };
        let search = Rect::new(popup.x + 8.0, popup.y + 8.0, (popup.w - 64.0).max(0.0), search_h);
        let list_top = search.bottom() + 8.0;
        let retry = cache.is_some_and(|page| page.failed.is_some() || page.paused());
        let status_h = if retry { crate::tokens::pointer_size(28.0, self.touch()) } else { 28.0 };
        let list_h = (popup.bottom() - list_top - status_h).max(0.0);
        let preview_w = if side_preview { 240.0 } else { 0.0 };
        let preview_h = if !preview.is_empty() && !side_preview { list_h * 0.36 } else { 0.0 };
        let group_w = if two { 180.0 } else { 0.0 };
        let list = Rect::new(popup.x + group_w, list_top, (popup.w - group_w - preview_w).max(0.0), list_h - preview_h);
        let max = cache.map_or(0.0, |page| (page.height(h) - list.h).max(0.0));
        let scroll = state.scroll.min(max);
        let plan = QueryPlan {
            selection_id: None, media: None,
            id: cache_id.clone(), tool: query.tool.clone(), args, height: h, key: None,
            group_by: (master_groups.is_some() && group.is_none() && !two).then(|| "$item.group".into()),
            doc: Arc::clone(&self.doc), local: self.local.clone(),
            near_end: scroll + 5.0 * h >= max, anchor: None, scroll_anchor: None, expansion: None, sidebar: false,
            sources: self.page.view.data.values().cloned().collect(),
            viewport_bottom: 0.0,
        };
        let ready = !state.composing && state.due.is_none() && !self.page.invokes_disabled() && !self.page.obscured;
        let can_select = ready && cache.is_some_and(|page| page.can_select(&plan));
        if ready { self.frame.queries.push(plan); }
        self.frame.picker_popup = Some(popup);
        self.frame.picker_scroll = Some((list, max));
        let layer = self.scene.layer();
        self.scene.set_layer(LayerId::Overlay);
        ui::block_hits(self.scene, view, "view:picker_close");
        ui::row::choice_menu_surface(self.scene, self.pal, self.plates, popup);
        ui::block_hits(self.scene, popup, "view:picker_body");
        self.scene.push_clip(popup);
        ui::input::page_text_field(self.scene, self.pal, self.measure, search, id,
            &state.search, "Search options", state.search_focused && !self.page.obscured, false, false, false);
        ui::hit(self.scene, search, "view:picker_search", id);
        ui::button::page_button(self.scene, self.pal, Rect { x: search.right() + 4.0, w: 44.0, ..search },
            ButtonKind::Ghost.style(), "×", false, ButtonHit::new("view:picker_close", "button"));
        if let Some(groups) = master_groups.as_deref().filter(|_| two) {
            let rail = Rect::new(popup.x, list_top, group_w, list_h);
            let groups = self.value(groups, item);
            let groups = groups.as_array().filter(|groups| !groups.is_empty()).unwrap_or(&state.groups);
            let max = ((groups.len() + 1) as f32 * h - rail.h).max(0.0);
            let scroll = state.group_scroll.min(max);
            self.frame.picker_group_scroll = Some((rail, max));
            self.scene.push_clip(rail);
            for (i, (key, label)) in std::iter::once(("", "All")).chain(groups.iter().filter_map(|group| {
                let key = group["id"].as_str().or_else(|| group.as_str())?;
                Some((key, group["label"].as_str().unwrap_or(key)))
            })).enumerate().skip((scroll / h) as usize) {
                let rect = Rect { y: rail.y + i as f32 * h - scroll, h, ..rail };
                if rect.y >= rail.bottom() { break; }
                ui::row::choice_menu_row(self.scene, self.pal, self.measure, rect, label, None,
                    Some(ButtonHit::new("view:picker_group", key)), key == state.group.as_deref().unwrap_or(""));
            }
            self.scene.pop_clip();
            ui::row::workbench_divider(self.scene, self.pal, list);
        }

        let mut highlighted = None;
        let mut hovered = None;
        if let Some(cache) = cache {
            let first = cache.entries.partition_point(|row| row.top + row.height(h) <= scroll);
            let focus = cache.focused.as_ref().and_then(|key| cache.indices.get(key).copied());
            self.scene.push_clip(list);
            for (i, entry) in cache.entries.iter().enumerate().skip(first) {
                let row = Rect { y: list.y + entry.top - scroll, h: entry.height(h), ..list };
                if row.y >= list.bottom() { break; }
                let Some(item) = &entry.item else {
                    self.collection_header(cache, i, row.inset(8.0, 0.0), id, false);
                    continue;
                };
                let action_id = format!("{cache_id}/{i}");
                let label = ["label", "title", "name"].into_iter().find_map(|key| item[key].as_str()).unwrap_or(&entry.key);
                let picked = can_select && self.bind(&action_id, on_select, Some(item), json!(entry.key), None);
                let hover = self.scene.motion(&format!("view:picker_pick:{action_id}")).hover;
                if hover > 0.0 { hovered = Some(item); }
                let focused = focus.map_or(highlighted.is_none(), |focused| i == focused);
                if focused { highlighted = Some(item); }
                ui::row::choice_menu_row(self.scene, self.pal, self.measure, row, label, None,
                    picked.then_some(ButtonHit::new("view:picker_pick", &action_id)), entry.pinned || item["selected"] == true);
                if focused {
                    ui::input::row_focus(self.scene, self.pal, row);
                }
            }
            self.scene.pop_clip();
            if let Some(item) = hovered.or(highlighted).or_else(|| focus.and_then(|i| cache.entries.get(i)).and_then(|entry| entry.item.as_ref())) {
                let rect = if side_preview { Rect::new(list.right(), list_top, preview_w, list_h) }
                    else { Rect::new(list.x, list.bottom(), list.w, preview_h) };
                if side_preview { ui::row::workbench_divider(self.scene, self.pal, rect); }
                else if preview_h > 0.0 { self.scene.line(rect.x, rect.y, rect.right(), rect.y, self.pal.line, HAIRLINE); }
                self.scene.push_clip(rect);
                let body = std::mem::replace(&mut self.body, rect);
                let mut content = Rect { y: rect.y + 8.0, h: 32.0, ..rect.inset(12.0, 0.0) };
                for (i, node) in preview.iter().enumerate() {
                    content.y += self.node(node, content, &format!("{id}/preview/{i}"), Some(item), RowMetrics::default());
                    if content.y >= rect.bottom() { break; }
                }
                self.body = body;
                self.scene.pop_clip();
            }
            let status = Rect { x: popup.x + 12.0, y: popup.bottom() - status_h, h: status_h, ..popup };
            if retry {
                ui::hit(self.scene, status, "view:picker_retry", &cache_id);
            }
            let label = if cache.failed.is_some() { "Could not load items. Retry".into() }
                else if cache.paused() { "No more items found yet. Load more".into() }
                else if cache.searching() { "Loading…".into() }
                else { format!("{} items", cache.total.unwrap_or_default()) };
            ui::row::section_header(self.scene, self.pal, status, &label);
        }
        self.frame.picker_multiple = *multiple;
        self.scene.pop_clip();
        self.scene.set_layer(layer);
    }
}

#[test]
fn picker_avoids_viewport_edges_and_becomes_a_bottom_drawer() {
    let view = Rect::new(0.0, 0.0, 900.0, 760.0);
    for (x, y) in [(0.0, 0.0), (860.0, 0.0), (0.0, 720.0), (860.0, 720.0), (430.0, 350.0)] {
        let anchor = Rect::new(x, y, 40.0, 40.0);
        let popup = bounds(view, anchor, true, true);
        assert_eq!(popup.intersect(view), popup);
        assert!(popup.intersect(anchor).h <= 0.0);
    }
    let view = Rect { w: 719.0, ..view };
    let popup = bounds(view, Rect::default(), true, true);
    assert_eq!((popup.w, popup.bottom()), (view.w, view.bottom()));
}
