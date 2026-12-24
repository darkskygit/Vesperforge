use super::*;

const NOTE_H: f32 = 44.0;

pub(super) fn selection_bar_reserve(touch: bool) -> f32 {
    crate::tokens::pointer_size(40.0, touch) + 8.0
}

/// The line and button under the rows when the next page needs a click.
fn collection_note(cache: &QueryPage) -> Option<(&'static str, &'static str)> {
    if cache.failed.is_some() {
        Some((if cache.total.is_some() { "Could not load more items" } else { "Could not load items" }, "Retry"))
    } else {
        cache.paused().then_some((if cache.entries.is_empty() { "No items found yet" } else { "No more items found yet" }, "Load more"))
    }
}

impl Draw<'_, '_> {
    pub(super) fn collection(&mut self, node: &ViewNode, rect: Rect, id: &str, metrics: RowMetrics) -> f32 {
        let ViewNode::List { query: Some(query), key, collapsible_groups, selection_bar, expanded_key,
            expanded_body, group_by, template, templates, empty, layout, selection_id, .. } = node else { unreachable!() };
        let cache = self.queries.and_then(|queries| queries.get(id));
        let row = query.row_height.pixels();
        let height = cache.map_or(0.0, |cache| cache.height(row));
        let bounds = self.body;
        let top = (bounds.y - rect.y).max(0.0);
        let mut args = query.args.as_deref().map_or(Value::Null, |expr| self.value(expr, None));
        if !args.is_object() { args = json!({}); }
        args["limit"] = json!(query.limit);
        if *collapsible_groups { args["collapsed_groups"] = cache.map_or_else(|| json!([]), |cache| json!(cache.collapsed)); }
        let mut plan = QueryPlan {
            id: id.into(), tool: query.tool.clone(), args, height: row, key: key.clone(), selection_id: selection_id.clone(),
            group_by: group_by.clone().or_else(|| collapsible_groups.then(|| "$item.group".into())),
            doc: Arc::clone(&self.doc), local: self.local.clone(),
            near_end: false, viewport_bottom: (bounds.bottom() - rect.y).max(0.0), anchor: None, scroll_anchor: None, expansion: None, sidebar: self.query_sidebar,
            media: layout.is_media().then_some((*layout, rect.w.max(1.0))),
            sources: self.page.view.data.values().cloned().collect(),
        };
        let Some(cache) = cache.filter(|cache| cache.total.is_some()) else {
            if !self.page.invokes_disabled() && !self.page.interaction.edit_composing { self.frame.queries.push(plan); }
            if let Some(note) = cache.and_then(collection_note) { self.collection_note(Rect { h: NOTE_H, ..rect }, id, note); return NOTE_H; }
            if self.page.invokes_disabled() { return 0.0; }
            ui::row::section_header(self.scene, self.pal, rect, "Loading…");
            return rect.h;
        };
        if !matches!(layout, ListLayout::HorizontalStrip { .. }) {
            plan.scroll_anchor = self.query_scroll.map(|(drawn, top)| (rect.y + drawn, drawn, top));
        }
        let can_select = cache.can_select(&plan);
        let selected = cache.selected.len();
        let selectable = !selection_bar.is_empty() || selection_id.is_some();
        let batch = (selected > 0 && !selection_bar.is_empty()).then(|| {
            let hashes: Vec<_> = cache.selected.iter().filter_map(|key| cache.selected_item(key)?["hash"].as_str())
                .filter(|hash| !hash.trim().is_empty()).collect();
            json!({"keys":cache.selected[..], "hashes":hashes})
        });
        let note = collection_note(cache);
        let gutter = if selection_bar.is_empty() { 0.0 } else if self.touch() { 44.0 } else { 30.0 };
        let expanded_rect = Rect { x: rect.x + gutter + 8.0, w: (rect.w - gutter - 8.0).max(0.0), ..rect };
        for node in selection_bar {
            if let ViewNode::Button { selected: Some(selected), action: Some(ViewAction::SetLocal { key, .. }), .. } = node
                && (!self.visible(node, batch.as_ref()) || !self.test(Some(selected), batch.as_ref(), false))
            {
                self.frame.inactive_batch_switches.entry(id.to_owned()).or_default().insert(key.clone());
            }
        }
        let controls: Vec<_> = selection_bar.iter().enumerate()
            .filter(|(_, node)| batch.is_some() && self.visible(node, batch.as_ref())).collect();
        let batch_height = if batch.is_none() { 0.0 } else { selection_bar_reserve(self.touch()) };
        let note_height = if note.is_some() { NOTE_H } else { 0.0 };
        let reserve = batch_height + note_height;
        if selectable { self.frame.batch_lists.insert(id.to_owned()); }
        if layout.is_media() {
            return self.media_collection(node, rect, id, cache, plan, can_select, controls, batch.as_ref(), reserve);
        }
        let key = expanded_key.as_ref().map(|key| self.text(key, None));
        let expanded = key.as_ref().and_then(|key| cache.indices.get(key)).copied();
        let extra = expanded.map_or(0.0, |i| {
            let entry = &cache.entries[i];
            entry.item.as_ref().map_or(0.0, |item|
                12.0 + self.expanded_height(expanded_body, expanded_rect, &format!("{id}/row/{}/expanded", entry.key), item, metrics))
        });
        plan.expansion = key.map(|key| (key, extra));
        let offset = |i: usize| cache.entries[i].top + if expanded.is_some_and(|at| i > at) { extra } else { 0.0 };
        let limit = rect.y + height + extra;
        let more = if cache.loading_more() && !self.page.invokes_disabled() { NOTE_H } else { 0.0 };
        let natural = height + extra + more + reserve;
        let reserved = natural.max(cache.anchor_min_height.unwrap_or(0.0));
        let full = Rect { h: natural, ..rect }.intersect(bounds);
        let clip = Rect { h: (full.h - reserve).max(0.0), ..full };
        let first = if plan.group_by.is_none() && expanded.is_none() { ((top / row) as usize).min(cache.entries.len()) }
            else { cache.entries.partition_point(|entry| {
                let expanded_before = expanded.is_some_and(|i| cache.entries[i].top <= entry.top);
                entry.top + entry.height(row) + if expanded_before { extra } else { 0.0 } <= top
            }) };
        let blank = self.collection_blank(cache, rect, empty.as_deref());
        self.scene.push_clip(clip);
        if more > 0.0 { ui::row::section_header(self.scene, self.pal, Rect { y: limit, h: NOTE_H, ..rect }, "Loading…"); }
        for i in first..cache.entries.len() {
            let y = rect.y + offset(i);
            if y >= clip.bottom() { break; }
            let entry = &cache.entries[i];
            let face = Rect { y, h: row, ..rect };
            if let Some(item) = &entry.item {
                plan.anchor.get_or_insert_with(|| (entry.key.clone(), offset(i)));
                let key = format!("{id}/row/{}", entry.key);
                if let Some(node) = templates.iter().chain(template.as_deref()).find(|node| self.visible(node, Some(item))) {
                    let checked = cache.selected.contains(&entry.key);
                    self.collection_row = Some(false);
                    self.scene.push_clip(face);
                    if checked { ui::menu::menu_row(self.scene, self.pal, face, "", true, 0.0); }
                    if cache.focused.as_deref() == Some(&entry.key) { ui::input::row_focus(self.scene, self.pal, face); }
                    self.node(node, Rect { x: face.x + gutter, w: (face.w - gutter).max(0.0), ..face }, &key, Some(item), metrics);
                    if gutter > 0.0 {
                        let check = Rect { w: gutter, ..face };
                        ui::toggle::option_checkbox(self.scene, self.pal, check.centered(14.0, 14.0), checked);
                        if can_select { ui::hit(self.scene, check, "view:query_select", &key); }
                    }
                    self.scene.pop_clip();
                    self.collection_row = None;
                }
                if expanded == Some(i) {
                    let mut y = face.bottom() + 6.0;
                    self.scene.push_clip(Rect { y, h: (extra - 12.0).max(0.0), ..expanded_rect });
                    for (index, node) in expanded_body.iter().enumerate() {
                        y += self.node(node, Rect { y, h: 32.0, ..expanded_rect }, &format!("{key}/expanded/{index}"), Some(item), metrics);
                    }
                    self.scene.pop_clip();
                }
            } else if y >= clip.y {
                self.collection_header(cache, i, face, id, *collapsible_groups);
            }
        }
        if let Some(index) = cache.entries.get(first).and_then(|entry| entry.header)
            .filter(|&index| rect.y + offset(index) < clip.y) {
            let next = ((index + 1).max(first)..cache.entries.len()).take_while(|&i| rect.y + offset(i) < clip.y + 32.0)
                .find(|&i| cache.entries[i].item.is_none());
            let y = next.map_or(clip.y, |i| clip.y.min(rect.y + offset(i) - 32.0));
            self.collection_header(cache, index, Rect { y, ..rect }, id, *collapsible_groups);
        }
        self.scene.pop_clip();
        if let Some(note) = note.filter(|_| full.h >= NOTE_H) {
            self.collection_note(Rect { y: full.bottom() - NOTE_H - batch_height.min(full.h - NOTE_H), h: NOTE_H, ..rect }, id, note);
        }
        let batch_bounds = Rect { h: reserved, ..rect }.intersect(bounds);
        if batch.is_some() && batch_bounds.h >= reserve {
            self.selection_bar(batch_bounds, id, selected, controls, batch.as_ref(), can_select);
        }
        plan.near_end = limit - bounds.bottom() <= 5.0 * row && rect.y < bounds.bottom();
        if !self.page.invokes_disabled() && !self.page.interaction.edit_composing { self.frame.queries.push(plan); }
        self.frame.collection_viewports.insert(id.to_owned(), (clip, rect.y, row, expanded, extra));
        if blank { rect.h.max(reserve).max(reserved) } else { reserved }
    }

    /// Fills a list without rows and returns whether it drew something: that a search runs, or that nothing matched.
    fn collection_blank(&mut self, cache: &QueryPage, rect: Rect, empty: Option<&str>) -> bool {
        let text = if cache.searching() && !self.page.invokes_disabled() { "Loading…".into() }
            else if cache.entries.is_empty() && cache.cursor.is_none() && cache.failed.is_none() && let Some(empty) = empty { self.text(empty, None) }
            else { return false };
        ui::row::section_header(self.scene, self.pal, rect, &text);
        true
    }

    fn collection_note(&mut self, row: Rect, id: &str, (text, label): (&str, &str)) {
        let w = self.ghost_width(label).max(68.0);
        ui::row::section_header(self.scene, self.pal, Rect { w: (row.w - w - 8.0).max(0.0), ..row }, text);
        let target = Rect { x: row.right() - w, w, ..row };
        ui::button::page_button(self.scene, self.pal, target, ButtonKind::Secondary.style(), label, false,
            ButtonHit { target: Some(target), ..ButtonHit::new("view:query_retry", id) });
    }

    fn selection_bar(&mut self, clip: Rect, id: &str, selected: usize, controls: Vec<(usize, &ViewNode)>, item: Option<&Value>, enabled: bool) {
        let widths: Vec<_> = controls.iter().map(|(_, node)| self.control_width(node, item).max(28.0)).collect();
        let label = format!("{selected} selected");
        let label_w = self.measure.measure_width(&label, TypeRole::Meta.metrics().size, false, FontWeight::Regular).ceil();
        let clear_w = crate::tokens::pointer_size(28.0, self.touch());
        let fixed = label_w + clear_w + 24.0;
        let total = widths.iter().map(|w| w + 8.0).sum::<f32>();
        let overflow = fixed + total > clip.w;
        let more_w = if overflow { clear_w + 8.0 } else { 0.0 };
        let mut room = clip.w - fixed - more_w;
        let shown = widths.iter().take_while(|w| { room -= **w + 8.0; room >= 0.0 }).count();
        let width = fixed + more_w + widths[..shown].iter().map(|w| w + 8.0).sum::<f32>();
        let h = crate::tokens::pointer_size(40.0, self.touch());
        let face = Rect::new(clip.x + (clip.w - width).max(0.0) * 0.5, clip.bottom() - h - 4.0, width.min(clip.w), h);
        ui::surface::raised_control(self.scene, self.pal, face, self.pal.bg1, crate::tokens::R_CHIP);
        ui::block_hits(self.scene, face, "view:selection_bar");
        self.scene.push_clip(face);
        let mut x = face.x + 8.0;
        ui::row::section_header(self.scene, self.pal, Rect { x, w: label_w, ..face }, &label);
        x += label_w + 8.0;
        ui::button::page_icon_button(self.scene, self.pal, Rect { x, w: clear_w, ..face },
            ButtonKind::Ghost.style().disabled(!enabled), Some(IconId::X), ButtonHit::new(if enabled { "view:query_clear" } else { "" }, id), "Clear selection");
        x += clear_w + 8.0;
        for ((i, node), width) in controls[..shown].iter().zip(widths) {
            let placement = if enabled { ControlPlacement::Default } else { ControlPlacement::Inactive };
            self.control_in(node, Rect { x, w: width, ..face }, &format!("{id}/selection/{i}"), item, placement);
            x += width + 8.0;
        }
        if overflow {
            let more = format!("{id}/selection/more");
            let rect = Rect { x, w: clear_w, ..face };
            if enabled {
                let hidden = controls[shown..].iter().map(|(i, node)| (format!("{more}/{i}"), (*node).clone())).collect();
                self.control_menu(rect, &more, hidden, item, Some(IconId::More), false);
            } else {
                ui::button::page_icon_button(self.scene, self.pal, rect, ButtonKind::Ghost.style().disabled(true),
                    Some(IconId::More), ButtonHit::new("", &more), "More actions");
            }
        }
        self.scene.pop_clip();
    }

    fn expanded_height(&self, nodes: &[ViewNode], rect: Rect, id: &str, item: &Value, metrics: RowMetrics) -> f32 {
        let mut scene = SceneBuilder::new(self.scene.viewport_width(), self.scene.viewport_height(), self.scene.dpr());
        let mut frame = PageFrame::default();
        let mut plates = ui::surface::Plates::default();
        let mut draw = Draw {
            scene: &mut scene, frame: &mut frame, plates: &mut plates,
            page: self.page, pal: self.pal, measure: self.measure, doc: Arc::clone(&self.doc), local: self.local,
            instance: self.instance.clone(), body: self.body, page_body: self.page_body, menu: None, title: self.title.clone(),
            picker: None, item_title: None, plugin_title: self.plugin_title, in_scroll_column: self.in_scroll_column,
            primary_run: self.primary_run, stop_drawn: self.stop_drawn, stop_payload: self.stop_payload.clone(),
            canvas: self.canvas, queries: None, collection_row: None, query_sidebar: false, query_scroll: None, compact_stage: self.compact_stage, solo_stage: false,
        };
        nodes.iter().enumerate().fold(0.0, |height, (i, node)|
            height + draw.node(node, Rect { y: rect.y + height, h: 32.0, ..rect }, &format!("{id}/{i}"), Some(item), metrics))
    }

    pub(super) fn collection_header(&mut self, cache: &QueryPage, index: usize, face: Rect, id: &str, collapsible: bool) {
        let face = Rect { h: 32.0, ..face };
        let entry = &cache.entries[index];
        ui::surface::bar_backdrop(self.scene, self.pal, face);
        self.scene.line(face.x, face.bottom() - 0.5, face.right(), face.bottom() - 0.5, self.pal.line, HAIRLINE);
        let title = entry.count.map_or_else(|| entry.key.clone(), |count| format!("{}  {count}", entry.key));
        let mut label = face;
        if collapsible {
            let icon = if cache.collapsed.contains(&entry.key) { IconId::ChevRight } else { IconId::ChevDown };
            self.scene.icon(icon, Rect::new(face.x, face.y + 10.0, 12.0, 12.0), self.pal.fg3, vf_gpui::scene::ICON_STROKE);
            label = Rect { x: face.x + 18.0, w: (face.w - 18.0).max(0.0), ..face };
            ui::hit(self.scene, face, "view:query_group", &format!("{id}/group/{}", entry.key));
        } else {
            ui::block_hits(self.scene, face, "view:query_header");
        }
        ui::row::section_header(self.scene, self.pal, label, &title);
    }
}

/// Cache the cell rectangles on page changes and width changes. One band lookup
/// finds the first cell that can touch the viewport on either scroll axis.
pub(crate) struct MediaCells {
    layout: ListLayout,
    width: f32,
    extent: f32,
    band: f32,
    first: Vec<usize>,
    faces: Vec<(usize, Rect)>,
}

fn strip_gap(group_changed: bool) -> f32 { if group_changed { 12.0 } else { 4.0 } }

impl MediaCells {
    fn build(cache: &QueryPage, layout: ListLayout, width: f32) -> Self {
        let mut faces = Vec::new();
        let (mut x, mut y) = (0.0, 0.0);
        let mut header = None;
        let band = match layout {
            ListLayout::HorizontalStrip { height_px } => {
                let size = f32::from(height_px.max(64));
                for (index, entry) in cache.entries.iter().enumerate().filter(|(_, entry)| entry.item.is_some()) {
                    if !faces.is_empty() { x += strip_gap(header != entry.header); }
                    faces.push((index, Rect::new(x, 0.0, size, size)));
                    x += size;
                    header = entry.header;
                }
                size
            }
            ListLayout::JustifiedRows { target_height_px } => {
                let target = f32::from(target_height_px.max(44)).min(width);
                let mut row = Vec::new();
                let mut ratios = 0.0;
                let flush = |row: &mut Vec<(usize, f32)>, ratios: &mut f32, y: &mut f32, faces: &mut Vec<_>| {
                    if row.is_empty() { return; }
                    let gaps = (row.len() - 1) as f32 * 4.0;
                    let height = ((width - gaps) / *ratios).min(target);
                    let mut x = 0.0;
                    for (index, ratio) in row.drain(..) {
                        let w = height * ratio;
                        faces.push((index, Rect::new(x, *y, w, height)));
                        x += w + 4.0;
                    }
                    *y += height + 4.0;
                    *ratios = 0.0;
                };
                for (i, entry) in cache.entries.iter().enumerate() {
                    if let Some(item) = &entry.item {
                        let (w, h) = super::stage::dimensions(item);
                        let ratio = (w / h).clamp(0.25, 4.0);
                        row.push((i, ratio));
                        ratios += ratio;
                        if ratios * target + (row.len() - 1) as f32 * 4.0 >= width {
                            flush(&mut row, &mut ratios, &mut y, &mut faces);
                        }
                    } else {
                        flush(&mut row, &mut ratios, &mut y, &mut faces);
                        faces.push((i, Rect::new(0.0, y, width, 32.0)));
                        y += 32.0;
                    }
                }
                flush(&mut row, &mut ratios, &mut y, &mut faces);
                target
            }
            _ => unreachable!(),
        };
        let horizontal = matches!(layout, ListLayout::HorizontalStrip { .. });
        let extent = if horizontal { x } else { y };
        let mut index = 0;
        let mut first = Vec::new();
        for slot in 0..=(extent / band) as usize {
            let offset = slot as f32 * band;
            while faces.get(index).is_some_and(|(_, rect)| if horizontal { rect.right() <= offset } else { rect.bottom() <= offset }) {
                index += 1;
            }
            first.push(index);
        }
        Self { layout, width, extent, band, first, faces }
    }

    pub(crate) fn face(&self, index: usize) -> Option<Rect> {
        let slot = self.faces.binary_search_by_key(&index, |(index, _)| *index).ok()?;
        Some(self.faces[slot].1)
    }
}

impl QueryPage {
    pub(crate) fn media_cells(&self, (layout, width): (ListLayout, f32)) -> std::cell::Ref<'_, MediaCells> {
        if self.media.borrow().as_ref().is_none_or(|cells| cells.layout != layout || cells.width != width) {
            self.media.replace(Some(MediaCells::build(self, layout, width)));
        }
        std::cell::Ref::map(self.media.borrow(), |cells| cells.as_ref().unwrap())
    }
}

impl Draw<'_, '_> {
    fn media_collection(&mut self, node: &ViewNode, rect: Rect, id: &str, cache: &QueryPage, mut plan: QueryPlan,
        enabled: bool, controls: Vec<(usize, &ViewNode)>, batch: Option<&Value>, reserve: f32) -> f32 {
        let ViewNode::List { layout, template, templates, collapsible_groups, empty, .. } = node else { unreachable!() };
        let horizontal = matches!(layout, ListLayout::HorizontalStrip { .. });
        let selectable = self.frame.batch_lists.contains(id);
        let cells = cache.media_cells(plan.media.unwrap());
        let more = if cache.loading_more() && !self.page.invokes_disabled() { NOTE_H } else { 0.0 };
        let height = if horizontal { cells.band } else { cells.extent + more };
        let natural = height + reserve;
        let reserved = if horizontal { natural } else { natural.max(cache.anchor_min_height.unwrap_or(0.0)) };
        let full = Rect { h: natural, ..rect }.intersect(self.body);
        let clip = Rect { h: (full.h - reserve).max(0.0), ..full };
        let max = (cells.extent + 2.0 * more - rect.w).max(0.0);
        let scroll = self.page.interaction.strip_offsets.get(id).copied().unwrap_or(0.0).min(max);
        let top = if horizontal { scroll } else { (clip.y - rect.y).max(0.0) };
        let end = top + if horizontal { clip.w } else { clip.h };
        let mut start = cells.first.get((top / cells.band) as usize).copied().unwrap_or(cells.faces.len());
        if !horizontal { start += cells.faces[start..].partition_point(|(_, face)| face.bottom() <= top); }
        self.scene.push_clip(clip);
        if more > 0.0 {
            let end = if horizontal { Rect { x: rect.x + cells.extent - scroll + 8.0, h: height, ..rect } } else { Rect { y: rect.y + cells.extent, h: more, ..rect } };
            ui::row::section_header(self.scene, self.pal, end, "Loading…");
        }
        // A heading below the top edge still pushes out the heading of the row above it.
        let above = cells.faces.get(start).is_some_and(|(i, face)| cache.entries[*i].item.is_none() && face.y > top);
        let sticky = cells.faces.get(if above { start.saturating_sub(1) } else { start }).and_then(|(i, _)| cache.entries[*i].header)
            .filter(|&i| !horizontal && cells.face(i).is_some_and(|face| face.y < top));
        let mut sticky_y = clip.y;
        for &(index, position) in &cells.faces[start..] {
            if (if horizontal { position.x } else { position.y }) >= end { break; }
            let face = Rect { x: rect.x + position.x - if horizontal { scroll } else { 0.0 },
                y: rect.y + position.y, ..position };
            if face.intersect(clip).w <= 0.0 || face.intersect(clip).h <= 0.0 { continue; }
            let entry = &cache.entries[index];
            if let Some(item) = &entry.item {
                if !horizontal { plan.anchor.get_or_insert_with(|| (entry.key.clone(), position.y)); }
                let key = format!("{id}/row/{}", entry.key);
                let template = templates.iter().chain(template.as_deref()).find(|node| self.visible(node, Some(item)));
                self.media_cell(face, &key, item, template, selectable, cache.selected.contains(&entry.key), enabled);
                if cache.focused.as_deref() == Some(&entry.key) { ui::input::row_focus(self.scene, self.pal, face); }
            } else if face.y >= clip.y {
                sticky_y = sticky_y.min(face.y - 32.0);
                self.collection_header(cache, index, face, id, *collapsible_groups);
            }
        }
        if let Some(index) = sticky { self.collection_header(cache, index, Rect { y: sticky_y, ..rect }, id, *collapsible_groups); }
        self.scene.pop_clip();
        let blank = self.collection_blank(cache, rect, empty.as_deref());
        if full.h >= reserve {
            if let Some(note) = collection_note(cache) { self.collection_note(Rect { y: full.bottom() - reserve, h: NOTE_H, ..rect }, id, note); }
        }
        let batch_bounds = Rect { h: reserved, ..rect }.intersect(self.body);
        if batch.is_some() && batch_bounds.h >= reserve {
            self.selection_bar(batch_bounds, id, cache.selected.len(), controls, batch, enabled);
        }
        if horizontal { self.frame.strips.push((id.into(), clip, scroll, max)); }
        self.frame.collection_viewports.insert(id.into(), (clip, rect.y, 0.0, None, 0.0));
        plan.near_end = if cells.faces.is_empty() { rect.y < self.body.bottom() } else { clip.w > 0.0 && clip.h > 0.0 && cells.extent - end <= cells.band };
        if !self.page.invokes_disabled() && !self.page.interaction.edit_composing { self.frame.queries.push(plan); }
        if blank { reserved.max(rect.h) } else { reserved }
    }

    fn media_cell(&mut self, face: Rect, key: &str, item: &Value, template: Option<&ViewNode>, selectable: bool, selected: bool, enabled: bool) {
        let hash = |item: &Value| item["hash"].as_str().unwrap_or_default().to_owned();
        let pending = item["pending"] == true;
        let mut current = false;
        let mut badge = None;
        let mut mark = String::new();
        let image = if let Some(ViewNode::Item { title, subtitle, image, action, actions, selected, .. }) = template {
            self.item_title = Some(self.text(title, Some(item)));
            if let Some(subtitle) = subtitle && !pending { mark = self.text(subtitle, Some(item)); }
            badge = actions.iter().enumerate().find(|(_, node)| !pending && self.visible(node, Some(item))
                && matches!(node, ViewNode::Button { icon: Some(_), action: Some(_), .. }));
            current = !pending && self.test(selected.as_deref(), Some(item), false);
            if enabled && !pending && let Some(action) = action { self.bind(key, action, Some(item), Value::Null, None); }
            image.as_ref().map_or_else(|| hash(item), |src| self.text(src, Some(item)))
        } else { hash(item) };
        ui::row::tile_card(self.scene, self.pal, face, &image, true, selected || current);
        let parent = format!("view:media_cell:{key}");
        ui::hit_styled(self.scene, face, "view:media_cell", key, HitHoverStyle::None);
        if pending {
            let progress = item["progress_text"].as_str().unwrap_or("Queued");
            let tm = TypeRole::Meta.metrics();
            let w = self.measure.measure_width(progress, tm.size, false, FontWeight::Regular);
            let label = face.centered(w.min((face.w - 8.0).max(0.0)), face.h);
            let label = if item["task_id"].is_string() && face.h <= 88.0 {
                Rect { y: face.bottom() - 24.0, h: 20.0, ..label }
            } else { label };
            ui::row::section_header(self.scene, self.pal, label, progress);
        }
        if let Some(title) = self.item_title.as_ref().filter(|title| !title.is_empty()) {
            let tip = crate::tokens::truncate_end(self.measure, title, TypeRole::Meta.metrics().size, false, FontWeight::Regular, 240.0);
            self.scene.tooltip(&parent, tip, None);
        }
        let target = if pending { Rect::new(face.right() - 44.0, face.y, 44.0, 44.0) }
            else { Rect::new(face.x, face.bottom() - 44.0, 44.0, 44.0) };
        let slot = json!([item["task_id"], item["slot_id"]]).to_string();
        let check = format!("view:query_select:{key}");
        let cancel = format!("view:cancel_slot:{slot}");
        let corner = if self.touch() { Rect::new(face.right() - 44.0, face.y, 44.0, 44.0) }
            else { ui::row::tile_badge_rect(face) };
        let badge = badge.filter(|_| {
            let shared = corner.intersect(target);
            corner.x >= face.x && corner.bottom() <= face.bottom() && !(selectable && shared.w > 0.0 && shared.h > 0.0)
        }).map(|(i, node)| (format!("{key}/control/{i}"), node));
        let hovered = self.scene.motion(&parent).hover > 0.0
            || self.scene.motion(if pending { &cancel } else { &check }).hover > 0.0
            || badge.as_ref().is_some_and(|(id, _)| self.scene.motion(&format!("view:button:{id}")).hover > 0.0);
        let starred = !pending && item["starred"] == true;
        if !mark.trim().is_empty() {
            let star = if badge.is_some() { corner } else { ui::row::tile_badge_rect(face) };
            ui::row::tile_mark(self.scene, self.measure, face, star, starred || badge.is_some(), &mark);
        }
        if let Some((id, node)) = badge.filter(|_| self.touch() || starred || hovered) {
            self.control_in(node, corner, &id, Some(item), ControlPlacement::Tile { selected: starred, enabled });
        } else if starred {
            ui::row::tile_badge(self.scene, face, IconId::Star);
        }
        self.item_title = None;
        let shown = self.touch() || selected || hovered;
        if (selectable && !pending || pending && item["task_id"].is_string())
            && shown && face.w >= target.w && face.h >= target.h {
            let button = target.centered(24.0, 24.0);
            let pal = ui::row::tile_action_plate(self.scene, self.pal, button, selected);
            if pending {
                ui::button::page_icon_button(self.scene, &pal, button, ButtonKind::Ghost.style(), Some(IconId::X),
                    ButtonHit { target: Some(target), ..ButtonHit::new(if enabled { "view:cancel_slot" } else { "" }, &slot) }, "Cancel");
            } else {
                ui::toggle::option_checkbox(self.scene, &pal, target.centered(14.0, 14.0), selected);
                if enabled { ui::hit(self.scene, target, "view:query_select", key); }
            }
        }
    }
}
