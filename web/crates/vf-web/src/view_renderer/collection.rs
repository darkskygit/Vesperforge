use super::*;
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
            near_end: false, anchor: None, expansion: None, sidebar: self.query_sidebar,
            media: layout.is_media().then_some((*layout, rect.w.max(1.0))),
            sources: self.page.view.data.values().cloned().collect(),
        };
        let Some(cache) = cache.filter(|cache| cache.total.is_some()) else {
            if !self.page.invokes_disabled() && !self.page.interaction.edit_composing { self.frame.queries.push(plan); }
            return if cache.is_some_and(|page| page.failed.is_some()) { self.collection_error(rect, id, false) } else { 0.0 };
        };
        let can_select = cache.can_select(&plan);
        let selected = cache.selected.len();
        let selectable = !selection_bar.is_empty() || selection_id.is_some();
        let batch = (selected > 0 && !selection_bar.is_empty()).then(|| json!({"keys":cache.selected}));
        let gutter = if selection_bar.is_empty() { 0.0 } else if self.touch() { 44.0 } else { 30.0 };
        let expanded_rect = Rect { x: rect.x + gutter + 8.0, w: (rect.w - gutter - 8.0).max(0.0), ..rect };
        let controls: Vec<_> = selection_bar.iter().enumerate()
            .filter(|(_, node)| batch.is_some() && self.visible(node, batch.as_ref())).collect();
        let batch_height = if batch.is_none() { 0.0 } else { 48.0 };
        let error_height = if cache.failed.is_some() { 44.0 } else { 0.0 };
        let reserve = batch_height + error_height;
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
        let full = Rect { h: height + extra + reserve, ..rect }.intersect(bounds);
        let clip = Rect { h: (full.h - reserve).max(0.0), ..full };
        let first = if plan.group_by.is_none() && expanded.is_none() { ((top / row) as usize).min(cache.entries.len()) }
            else { cache.entries.partition_point(|entry| {
                let expanded_before = expanded.is_some_and(|i| cache.entries[i].top <= entry.top);
                entry.top + entry.height(row) + if expanded_before { extra } else { 0.0 } <= top
            }) };
        if cache.entries.is_empty() && let Some(empty) = empty {
            ui::row::section_header(self.scene, self.pal, rect, &self.text(empty, None));
        }
        self.scene.push_clip(clip);
        for i in first..cache.entries.len().min(first + 35) {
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
            let next = ((index + 1).max(first)..cache.entries.len().min(first + 35)).find(|&i| cache.entries[i].item.is_none());
            let y = next.map_or(clip.y, |i| clip.y.min(rect.y + offset(i) - 32.0));
            self.collection_header(cache, index, Rect { y, ..rect }, id, *collapsible_groups);
        }
        self.scene.pop_clip();
        if error_height > 0.0 && full.h >= error_height {
            self.collection_error(Rect { y: full.bottom() - error_height - batch_height.min((full.h - error_height).max(0.0)), ..rect }, id, true);
        }
        if batch.is_some() && full.h >= reserve { self.selection_bar(full, id, selected, controls, batch.as_ref(), can_select); }
        plan.near_end = limit - bounds.bottom() <= 5.0 * row && rect.y < bounds.bottom();
        if !self.page.invokes_disabled() && !self.page.interaction.edit_composing { self.frame.queries.push(plan); }
        self.frame.collection_viewports.insert(id.to_owned(), (clip, rect.y, row, expanded, extra));
        if cache.entries.is_empty() && empty.is_some() && cache.failed.is_none() { rect.h }
        else { height + extra + reserve }
    }
    fn collection_error(&mut self, rect: Rect, id: &str, more: bool) -> f32 {
        let row = Rect { h: 44.0, ..rect };
        ui::row::section_header(self.scene, self.pal, row,
            if more { "Could not load more items" } else { "Could not load items" });
        ui::button::page_button(self.scene, self.pal, Rect { x: row.right() - 68.0, w: 68.0, ..row },
            ButtonKind::Secondary.style(), "Retry", false, ButtonHit::new("view:query_retry", id));
        row.h
    }

    fn selection_bar(&mut self, clip: Rect, id: &str, selected: usize, controls: Vec<(usize, &ViewNode)>, item: Option<&Value>, enabled: bool) {
        let widths: Vec<_> = controls.iter().map(|(_, node)| self.control_width(node, item).max(28.0)).collect();
        let label = format!("{selected} selected");
        let label_w = self.measure.measure_width(&label, TypeRole::Meta.metrics().size, false, FontWeight::Regular).ceil();
        let clear_w = if self.touch() { 44.0 } else { 28.0 };
        let width = widths.iter().map(|w| w + 8.0).sum::<f32>() + label_w + clear_w + 24.0;
        let face = Rect::new(clip.x + (clip.w - width).max(0.0) * 0.5, clip.bottom() - 44.0, width.min(clip.w), 40.0);
        ui::surface::raised_control(self.scene, self.pal, face, self.pal.bg1, crate::tokens::R_CHIP);
        ui::block_hits(self.scene, face, "view:selection_bar");
        self.scene.push_clip(face);
        let mut x = face.x + 8.0;
        ui::row::section_header(self.scene, self.pal, Rect { x, w: label_w, ..face }, &label);
        x += label_w + 8.0;
        ui::button::page_icon_button(self.scene, self.pal, Rect { x, w: clear_w, ..face },
            ButtonKind::Ghost.style().disabled(!enabled), Some(IconId::X), ButtonHit::new(if enabled { "view:query_clear" } else { "" }, id), "Clear selection");
        x += clear_w + 8.0;
        for ((i, node), width) in controls.into_iter().zip(widths) {
            let placement = if enabled { ControlPlacement::Default } else { ControlPlacement::Inactive };
            self.control_in(node, Rect { x, w: width.min((face.right() - x).max(0.0)), ..face },
                &format!("{id}/selection/{i}"), item, placement);
            x += width + 8.0;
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
            canvas: self.canvas, queries: None, collection_row: None, query_sidebar: false, compact_stage: self.compact_stage,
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
        let height = if horizontal { cells.band } else { cells.extent };
        let full = Rect { h: height + reserve, ..rect }.intersect(self.body);
        let clip = Rect { h: (full.h - reserve).max(0.0), ..full };
        let max = (cells.extent - rect.w).max(0.0);
        let scroll = self.page.interaction.strip_offsets.get(id).copied().unwrap_or(0.0).min(max);
        let top = if horizontal { scroll } else { (clip.y - rect.y).max(0.0) };
        let end = top + if horizontal { clip.w } else { clip.h };
        let start = cells.first.get((top / cells.band) as usize).copied().unwrap_or(cells.faces.len());
        self.scene.push_clip(clip);
        let sticky = cells.faces[start..].first().and_then(|(i, _)| cache.entries[*i].header)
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
        if cells.faces.is_empty() && let Some(empty) = empty {
            ui::row::section_header(self.scene, self.pal, rect, &self.text(empty, None));
        }
        if full.h >= reserve {
            if cache.failed.is_some() { self.collection_error(Rect { y: full.bottom() - reserve, ..rect }, id, true); }
            if batch.is_some() { self.selection_bar(full, id, cache.selected.len(), controls, batch, enabled); }
        }
        if horizontal { self.frame.strips.push((id.into(), clip, scroll, max)); }
        self.frame.collection_viewports.insert(id.into(), (clip, rect.y, 0.0, None, 0.0));
        plan.near_end = clip.w > 0.0 && clip.h > 0.0 && cells.extent - end <= cells.band;
        if !self.page.invokes_disabled() && !self.page.interaction.edit_composing { self.frame.queries.push(plan); }
        if cells.faces.is_empty() && empty.is_some() { (height + reserve).max(rect.h) } else { height + reserve }
    }

    fn media_cell(&mut self, face: Rect, key: &str, item: &Value, template: Option<&ViewNode>, selectable: bool, selected: bool, enabled: bool) {
        let hash = |item: &Value| item["hash"].as_str().unwrap_or_default().to_owned();
        let pending = item["pending"] == true;
        let mut current = false;
        let image = if let Some(ViewNode::Item { image, action, selected, .. }) = template {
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
        if !pending && item["starred"] == true {
            ui::row::tile_badge(self.scene, face, IconId::Star);
        }
        let target = if pending { Rect::new(face.right() - 44.0, face.y, 44.0, 44.0) }
            else { Rect::new(face.x, face.bottom() - 44.0, 44.0, 44.0) };
        let slot = json!([item["task_id"], item["slot_id"]]).to_string();
        let check = format!("view:query_select:{key}");
        let cancel = format!("view:cancel_slot:{slot}");
        let shown = self.touch() || selected || self.scene.motion(&parent).hover > 0.0
            || self.scene.motion(if pending { &cancel } else { &check }).hover > 0.0;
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
