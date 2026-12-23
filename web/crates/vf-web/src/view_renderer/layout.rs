use super::*;
use vf_harness_proto::view::{ViewLayout, ViewSpec};
impl Draw<'_, '_> {
    pub(super) fn layout(&mut self, spec: &ViewSpec, body: Rect, scroll: f32) -> f32 {
        self.scene.push_clip(body);
        let max = match &spec.layout {
            ViewLayout::StageRightInspector { default_width, min_width, max_width, stage_drawer, stage_drawer_key, stage_drawer_on_dismiss } => {
                let compact = body.w < 760.0;
                let min = f32::from(*min_width);
                let max = f32::from(*max_width);
                let width = self.page.interaction.inspector_width.unwrap_or(f32::from(*default_width)).clamp(min, max);
                let footer = spec.footer.as_ref().map(|footer| (footer, body.h.min(self.footer_height(footer, if compact { body.w } else { width }, 76.0))));
                let view = Rect { h: body.h - footer.map_or(0.0, |(_, h)| h), ..body };
                let mut canvas = if compact { Rect { y: body.y - scroll, ..view } } else { Rect { w: body.w - width, ..view } };
                let stage_scroll = if compact { 0.0 } else { scroll };
                self.compact_stage = compact;
                let mut children = spec.sections.iter().filter(|node| self.visible(node, None))
                    .flat_map(|node| if let ViewNode::Section { children, .. } = node { children.as_slice() } else { std::slice::from_ref(node) })
                    .filter(|node| self.visible(node, None));
                self.solo_stage = matches!(children.next(), Some(ViewNode::Stage { .. })) && children.next().is_none();
                self.query_scroll = Some((scroll, view.y));
                let stage_end = self.column(&spec.sections, if compact { view } else { canvas }, canvas.y + 16.0 - stage_scroll, "s", false);
                self.query_scroll = None;
                self.compact_stage = false;
                self.solo_stage = false;
                let mut panel = if compact {
                    canvas.h = stage_end + 8.0 - canvas.y;
                    Rect { y: canvas.bottom(), h: (view.bottom() - canvas.bottom()).max(0.0), ..view }
                } else {
                    self.frame.inspector_resize = Some((width, min, max));
                    Rect { x: canvas.right(), w: width, ..view }
                };
                if !compact { ui::row::workbench_divider(self.scene, self.pal, Rect { h: body.h, ..panel }); }
                let (toolbar, fields) = spec.sidebar.split_at(spec.sidebar.len().min(1));
                if !toolbar.is_empty() {
                    let rect = Rect { h: if compact { 44.0 } else { panel.h.min(44.0) }, ..panel };
                    self.column(toolbar, rect.intersect(view), rect.y, "head", false);
                    panel.y += rect.h;
                    panel.h = (panel.h - rect.h).max(0.0);
                }
                self.query_sidebar = !compact;
                let side_scroll = if compact { 0.0 } else { self.page.interaction.sidebar_scroll };
                self.query_scroll = Some(if compact { (scroll, view.y) } else { (side_scroll, panel.y) });
                let end = self.column(fields, panel.intersect(view), panel.y + 8.0 - side_scroll, "side", false);
                self.query_sidebar = false;
                self.query_scroll = None;
                if let Some((footer, h)) = footer {
                    let rect = Rect { y: view.bottom(), h, ..panel };
                    self.body = body;
                    self.frame.footer = Some(rect);
                    self.footer(footer, rect);
                }
                if let Some(drawer) = stage_drawer.as_deref().filter(|drawer| self.visible(drawer, None)) {
                    let key = stage_drawer_key.as_ref().map(|key| self.value(key, None)).unwrap_or_else(|| {
                        if let ViewNode::Section { title: Some(title), .. } = drawer { json!(self.text(title, None)) } else { Value::Null }
                    });
                    self.frame.drawer_key = Some(key);
                    if self.frame.drawer_key != self.page.interaction.drawer_closed {
                        let face = if compact { body } else { Rect { x: (canvas.right() - 360.0).max(canvas.x), w: canvas.w.min(360.0), ..canvas } };
                        self.frame.drawer_open = true;
                        if !compact { ui::block_hits(self.scene, canvas, "view:dismiss_drawer"); }
                        ui::surface::bar_backdrop(self.scene, self.pal, face);
                        ui::block_hits(self.scene, face, "view:drawer_body");
                        ui::row::workbench_divider(self.scene, self.pal, face);
                        let top = face.h.min(44.0);
                        let fields = Rect { y: face.y + top, h: face.h - top, ..face };
                        let offset = self.page.interaction.drawer_offset;
                        let end = self.column(std::slice::from_ref(drawer), fields, fields.y + 8.0 - offset, "drawer", false);
                        self.frame.drawer_scroll = Some((fields, (end + offset - fields.bottom()).max(0.0)));
                        if let Some(action) = stage_drawer_on_dismiss {
                            self.bind("drawer/dismiss", action, None, Value::Null, None);
                        }
                        let close = Rect::new(face.right() - top, face.y, top, top);
                        ui::button::page_icon_button(self.scene, self.pal, close, ButtonKind::Ghost.style(),
                            Some(IconId::X), ButtonHit::new("view:dismiss_drawer", ""), "Close");
                    }
                }
                if compact { (end + scroll - view.bottom()).max(0.0) } else {
                    self.frame.sidebar_scroll = Some((panel, (end + side_scroll - panel.bottom()).max(0.0)));
                    self.scene.push_hit(vf_gpui::input::HitRegion {
                        id: "view:resize_inspector".into(), action: "view:resize_inspector".into(),
                        rect: Rect::new(panel.x - 4.0, body.y, 9.0, body.h),
                        cursor: vf_gpui::input::CursorKind::ColResize, payload: String::new(),
                    });
                    (stage_end + scroll - canvas.bottom()).max(0.0)
                }
            }
            ViewLayout::ThreePane { nav_width, list_width } => {
                let narrow = body.w < 720.0;
                let categories = body.w < 1100.0;
                let (list, detail) = spec.sections.split_at(spec.sections.len().min(1));
                self.frame.narrow_detail = narrow && !detail.is_empty();
                let mut middle = body;
                if narrow && self.page.interaction.detail_back.is_some() {
                    let back = Rect { h: 44.0_f32.min(body.h), ..body };
                    ui::button::page_button(self.scene, self.pal, Rect { x: back.x + 16.0, w: 88.0, ..back },
                        ButtonKind::Ghost.style(), "← Back", false, ButtonHit::new("view:detail_back", ""));
                    let rect = Rect { y: back.bottom(), h: body.h - back.h, ..body };
                    (self.column(detail, rect, rect.y + 8.0 - scroll, "detail", false) + scroll - rect.bottom()).max(0.0)
                } else {
                    if !categories {
                        let nav = Rect { w: f32::from(*nav_width).min(body.w * 0.30), ..body };
                        let offset = self.page.interaction.category_offset;
                        let end = self.column(&spec.sidebar, nav, nav.y + 8.0 - offset, "nav", false);
                        self.frame.category_scroll = Some((nav, (end + offset - nav.bottom()).max(0.0), false));
                        middle.x += nav.w;
                        middle.w -= nav.w;
                        ui::row::workbench_divider(self.scene, self.pal, middle);
                    }
                    if !narrow { middle.w = f32::from(*list_width).clamp(160.0, middle.w * 0.7); }
                    if categories && !spec.sidebar.is_empty() {
                        let h = middle.h.min(44.0);
                        self.category_strip(&spec.sidebar, Rect { h, ..middle });
                        middle.y += h;
                        middle.h -= h;
                    }
                    if !narrow {
                        let trailing = Rect { x: middle.right(), w: body.right() - middle.right(), ..body };
                        ui::row::workbench_divider(self.scene, self.pal, trailing);
                        let side = self.page.interaction.sidebar_scroll;
                        self.query_sidebar = true;
                        self.query_scroll = Some((side, trailing.y));
                        let end = self.column(detail, trailing, trailing.y + 8.0 - side, "detail", false);
                        self.query_sidebar = false;
                        self.query_scroll = None;
                        self.frame.sidebar_scroll = Some((trailing, (end + side - trailing.bottom()).max(0.0)));
                    }
                    self.query_scroll = Some((scroll, middle.y));
                    (self.column(list, middle, middle.y + 8.0 - scroll, "list", false) + scroll - middle.bottom()).max(0.0)
                }
            }
            ViewLayout::Default => unreachable!(),
        };
        self.scene.pop_clip();
        while let Some(menu) = self.menu.take() { self.choice_menu(menu); }
        if let Some(picker) = self.picker.take() { self.picker_overlay(picker); }
        max
    }

    fn category_strip(&mut self, nodes: &[ViewNode], rect: Rect) {
        let offset = self.page.interaction.category_offset;
        let mut x = rect.x + 16.0 - offset;
        self.scene.push_clip(rect);
        for (i, node) in nodes.iter().enumerate() {
            if !self.visible(node, None) { continue; }
            let id = format!("nav{i}");
            if let ViewNode::Section { title, actions, children, .. } = node {
                if let Some(title) = title {
                    let title = self.text(title, None);
                    let width = self.measure.measure_width(&title, TypeRole::Ui.metrics().size, false, FontWeight::Medium) + 16.0;
                    ui::row::section_header(self.scene, self.pal, Rect { x, w: width, ..rect }, &title);
                    x += width;
                }
                for (index, child) in actions.iter().chain(children).enumerate() {
                    self.category_node(child, Rect { x, ..rect }, &format!("{id}/{index}"), &mut x);
                }
            } else {
                self.category_node(node, Rect { x, ..rect }, &id, &mut x);
            }
        }
        self.scene.pop_clip();
        self.frame.category_scroll = Some((rect, (x + offset + 8.0 - rect.right()).max(0.0), true));
    }

    fn category_node(&mut self, node: &ViewNode, rect: Rect, id: &str, x: &mut f32) {
        if let ViewNode::List { source, query: None, template, templates, .. } = node {
            let items = self.value(source, None);
            for (i, item) in items.as_array().into_iter().flatten().enumerate() {
                if let Some(row) = templates.iter().chain(template.as_deref()).find(|row| self.visible(row, Some(item))) {
                    *x += self.category_cell(row, Rect { x: *x, ..rect }, &format!("{id}/{i}"), Some(item));
                }
            }
        } else if self.visible(node, None) {
            *x += self.category_cell(node, rect, id, None);
        }
    }

    fn category_cell(&mut self, node: &ViewNode, rect: Rect, id: &str, item: Option<&Value>) -> f32 {
        let width = if let ViewNode::Item { title, .. } = node {
            let title = self.text(title, item);
            self.measure.measure_width(&title, TypeRole::Ui.metrics().size, false, FontWeight::Regular).ceil() + 24.0
        } else {
            self.control_width(node, item).max(44.0)
        };
        let face = Rect { w: width, y: rect.y + 6.0, h: (rect.h - 12.0).max(0.0), ..rect };
        let visible_w = face.intersect(self.body).w;
        if visible_w > 0.0 {
            let first_hit = self.scene.hit_count();
            if matches!(node, ViewNode::Item { .. }) { self.item(node, face, id, item); }
            else { self.control(node, face, id, item); }
            if self.touch() && visible_w < 44.0 { self.scene.retain_hits_from(first_hit, |_| false); }
        }
        width + 4.0
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{app::UiEvent, global_stage::GlobalRoute, state::{ConnectionStatus, PluginRegistration}};

    #[test]
    fn clipped_touch_categories_wait_for_a_full_target() {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        let categories: Vec<_> = (0..8).map(|i| json!({"kind":"item","title":format!("Category {i}"),
            "action":{"kind":"set_local","key":"category","value":i.to_string()}})).collect();
        let view = serde_json::from_value(json!({"id":"library","title":"Library","spec":{
            "layout":{"kind":"three_pane"}, "sidebar":[{"kind":"section","children":categories}],
            "sections":[{"kind":"section","title":"Records"}]
        }})).unwrap();
        app.state.register_plugin_entry(PluginRegistration { plugin_id:"catalog".into(), views: vec![view],
            origin:vf_harness_proto::ext::Origin::UserGlobal, ..Default::default() });
        app.global.catalog_loaded = true;
        app.state.connection = ConnectionStatus::Connected;
        app.set_input_modality(crate::state::InputModality { coarse_pointer: true, can_hover: false });
        app.dispatch_ui_event(UiEvent::GlobalRoute { route: Some(GlobalRoute::Page {
            plugin: "catalog".into(), view: "library".into(), param: None,
        }) });
        let _ = app.render_frame(390.0, 844.0, 1.0);
        let (strip, end, _) = app.page_frame.category_scroll.unwrap();
        app.page_interaction.category_offset = end;
        let full = app.render_frame(390.0, 844.0, 1.0);
        let last = "nav0/7";
        let face = full.scene.hit_regions.iter().find(|hit| hit.payload == last).unwrap().rect;
        app.page_interaction.category_offset = end - (strip.right() - face.x - 32.0);
        let clipped = app.render_frame(390.0, 844.0, 1.0);
        let shown = clipped.scene.all_commands().any(|cmd| matches!(cmd,
            vf_gpui::scene::DrawCommand::Text { text, .. } if text == "Category 7"));
        assert!(shown && !clipped.scene.hit_regions.iter().any(|hit| hit.payload == last));
        app.dispatch_ui_event(UiEvent::Wheel { x: strip.x + 30.0, y: strip.y + 18.0,
            delta_x: 12.0, delta_y: 0.0, delta_mode: 0 });
        let scrolled = app.render_frame(390.0, 844.0, 1.0);
        assert!(scrolled.scene.hit_regions.iter().any(|hit| hit.payload == last && hit.rect.w >= 44.0));
    }

    #[test]
    fn plugin_layout_resizes_dismisses_drawer_and_drills_into_details() {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        let categories: Vec<_> = (0..11).map(|i| json!({"kind":"item","title":format!("Category {i}"),
            "action":{"kind":"set_local","key":"category","value":i.to_string()}})).collect();
        let stage_rows = vec![json!({"kind":"item","title":"Record"}); 55];
        let view = |id: &str, layout: Value| serde_json::from_value(json!({"id":id,"title":"Layout","spec":{
            "layout":layout, "sidebar":[{"kind":"section","title":"Categories","children":categories}], "sections":[
                {"kind":"section","children":if id == "stage" { stage_rows.clone() } else { vec![stage_rows[0].clone()] }},
                {"kind":"section","title":"Details"}]}})).unwrap();
        let views = vec![view("stage", json!({"kind":"stage_right_inspector","stage_drawer_key":"$local.drawer",
            "stage_drawer_on_dismiss":{"kind":"set_local","key":"drawer","value":"'closed'"},
            "stage_drawer":{"kind":"section","title":"Drawer","when":"$local.drawer != 'closed'","children": vec![json!({"kind":"text","value":"'Setting'"}); 55]}})),
            view("three", json!({"kind":"three_pane"}))];
        app.state.register_plugin_entry(PluginRegistration { plugin_id:"catalog".into(), views,
            origin:vf_harness_proto::ext::Origin::UserGlobal, ..Default::default() });
        app.global.catalog_loaded = true;
        app.state.connection = ConnectionStatus::Connected;
        let route = |id: &str| UiEvent::GlobalRoute { route:Some(GlobalRoute::Page { plugin:"catalog".into(),view:id.into(),param:None }) };
        app.dispatch_ui_event(route("stage"));
        let frame = app.render_frame(1440.0, 900.0, 1.0);
        let hit = |action| frame.scene.hit_regions.iter().find(|hit| hit.action == action).unwrap().rect;
        let drawer = hit("view:drawer_body");
        assert_eq!((drawer.w, drawer.right()), (360.0, hit("view:resize_inspector").x + 4.0));
        assert!(app.scroll_router_regions.iter().any(|region| region.id.as_str() == "global_stage" && region.max_y > 0.0));
        for id in ["plugin_sidebar", "plugin_drawer"] {
            assert!(app.scroll_router_regions.iter().any(|region| region.id.as_str() == id && !region.modal));
        }
        app.dispatch_ui_event(UiEvent::PointerDown { x:drawer.right() + 2.0, y:drawer.y + 20.0, clicks:1, shift:false, mod_primary:false, button:0, touch:false });
        app.dispatch_ui_event(UiEvent::PointerUp { x:drawer.right() - 50.0,y:drawer.y + 20.0 });
        assert_eq!(app.page_interaction.inspector_width, Some(452.0));
        app.render_frame(600.0, 900.0, 1.0);
        assert!(app.page_frame.inspector_resize.is_none() && app.page_frame.drawer_open);
        assert!(app.page_frame.drawer_scroll.is_some_and(|(_, max)| max > 0.0));
        let scene = app.render_frame(390.0, 780.0, 1.0).scene;
        let close = scene.hit_regions.iter().find(|hit| hit.action == "view:dismiss_drawer").unwrap();
        assert!(close.rect.w >= 44.0 && close.rect.h >= 44.0);
        assert!(app.route_key_down(false,false,false,false,"Escape".into(),"","main").0);
        app.render_frame(600.0, 900.0, 1.0);
        assert!(!app.page_frame.drawer_open);
        app.state.set_local_value(&instance("catalog", "stage", None), "drawer", json!("new target"));
        app.render_frame(390.0, 780.0, 1.0);
        assert!(app.page_frame.drawer_open);
        assert!(app.close_top_desktop_layer().is_some());
        app.render_frame(390.0, 780.0, 1.0);
        assert!(!app.page_frame.drawer_open);
        app.dispatch_ui_event(route("three"));
        for width in [1440.0, 960.0, 600.0] {
            let frame = app.render_frame(width, 900.0, 1.0);
            let pos = |label| frame.scene.all_commands().find_map(|cmd| match cmd {
                vf_gpui::scene::DrawCommand::Text { text,x,y,.. } if text == label => Some((*x,*y)), _ => None
            });
            let (cx, cy) = pos("Categories").unwrap();
            let (rx, ry) = pos("Record").unwrap();
            if width >= 1100.0 { assert!(cx < rx && rx < pos("Details").unwrap().0); }
            else {
                assert!(cy < ry);
                assert!(app.page_frame.category_scroll.is_some_and(|(rect, max, horizontal)|
                    rect.h == 44.0 && max > 0.0 && horizontal));
            }
            if width == 960.0 {
                let (rect, _, _) = app.page_frame.category_scroll.unwrap();
                assert_eq!(cx - rect.x, 16.0);
                assert!(pos("Category 0").is_some());
                app.dispatch_ui_event(UiEvent::Wheel { x: rect.x + 30.0, y: rect.y + 18.0,
                    delta_x: 0.0, delta_y: 40.0, delta_mode: 0 });
                assert_eq!(app.page_interaction.category_offset, 40.0);
            }
            if width < 720.0 {
                assert!(pos("Details").is_none());
                app.handle_hit_action("view:detail_open","list0/0",&mut Vec::new());
                assert!(app.render_frame(width,900.0,1.0).scene.hit_regions.iter().any(|hit| hit.action == "view:detail_back"));
                app.handle_hit_action("view:detail_back","",&mut Vec::new());
                assert!(app.page_interaction.detail_back.is_none());
                app.handle_hit_action("view:detail_open","list0/0",&mut Vec::new());
                app.render_frame(960.0,900.0,1.0);
                assert!(app.page_interaction.detail_back.is_none());
            }
        }
    }
}
