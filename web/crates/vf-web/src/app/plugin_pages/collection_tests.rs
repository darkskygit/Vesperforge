use super::*;
use crate::{app::UiEvent, global_stage::GlobalRoute, state::{InputModality, PluginRegistration}, tokens::RectExt};
use vf_gpui::{layout::Rect, scene::{DrawCommand, SceneFrame}, theme::ThemeMode};

const ADDRESS: &str = "catalog/catalog/";
pub(super) const SIZE: (f32, f32) = (1000.0, 700.0);

fn catalog(sections: Value, touch: bool) -> VfWebApp {
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.set_reduced_motion(true);
    app.set_input_modality(InputModality { coarse_pointer: touch, can_hover: !touch });
    let view = serde_json::from_value(json!({"id":"catalog","title":"Catalog","data":{"rev":"state.rev"},"spec":{"sections":sections}})).unwrap();
    app.state.register_plugin_entry(PluginRegistration { plugin_id:"catalog".into(), views:vec![view],
        origin:vf_harness_proto::ext::Origin::UserGlobal, ..Default::default() });
    app.global.catalog_loaded = true;
    app.state.connection = ConnectionStatus::Connected;
    app.set_global_route(Some(GlobalRoute::Page { plugin:"catalog".into(), view:"catalog".into(), param:None }));
    app
}

fn set(key: &str) -> Value { json!({"kind":"set_local","key":key,"value":"$item.id"}) }

fn list(extra: Value) -> Value {
    let mut node = json!({"kind":"list","query":{"tool":"lookup","row_height":"compact","args":"$local.filters"},"empty":"Nothing here",
        "template":{"kind":"item","title":"{$item.name}","action":set("opened")}});
    node.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    json!([{"kind":"section","children":[node]}])
}

fn rows(ids: impl IntoIterator<Item = usize>) -> Vec<Value> {
    ids.into_iter().map(|i| json!({"id":format!("r{i}"),"name":format!("Row {i}"),"width":800,"height":600,"hash":format!("{i:064x}")})).collect()
}

/// Renders one frame and returns it with the query it sent.
fn frame(app: &mut VfWebApp, (w, h): (f32, f32)) -> (SceneFrame, Option<(String, Value)>) {
    let frame = app.render_frame(w, h, 1.0);
    let query = frame.intents.into_iter().find_map(|intent| match intent {
        ClientIntent::PluginQuery { request, args, .. } => Some((request, args)), _ => None });
    (frame.scene, query)
}

fn answer(app: &mut VfWebApp, size: (f32, f32), reply: Value) -> Value {
    let (request, args) = frame(app, size).1.expect("a query");
    app.query_reply(&request, 200, &reply);
    args
}

pub(super) fn shows(scene: &SceneFrame, label: &str) -> bool {
    scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text == label))
}

pub(super) fn target(scene: &SceneFrame, action: &str, payload: &str) -> Option<Rect> {
    scene.hit_regions.iter().find(|hit| hit.action == action && hit.payload == payload).map(|hit| hit.rect)
}

fn press(app: &mut VfWebApp, rect: Rect, shift: bool, mod_primary: bool) -> Vec<ClientIntent> {
    let (x, y) = (rect.x + rect.w * 0.5, rect.y + rect.h * 0.5);
    let touch = !app.modality.can_hover;
    let intents = app.dispatch_ui_event(UiEvent::PointerDown { x, y, clicks:1, shift, mod_primary, button:0, touch });
    app.dispatch_ui_event(UiEvent::PointerUp { x, y });
    intents
}

/// Clicks a target of the next frame.
fn click(app: &mut VfWebApp, size: (f32, f32), action: &str, payload: &str) -> Vec<ClientIntent> {
    let rect = target(&frame(app, size).0, action, payload).unwrap_or_else(|| panic!("no {action} {payload}"));
    press(app, rect, false, false)
}

/// A page whose list shows `items`.
fn loaded(extra: Value, touch: bool, size: (f32, f32), items: Vec<Value>) -> VfWebApp {
    let mut app = catalog(list(extra), touch);
    answer(&mut app, size, json!({"items":items,"total":items.len()}));
    frame(&mut app, size);
    app
}

fn local<'a>(app: &'a VfWebApp, key: &str) -> &'a Value {
    app.state.local_states.get(ADDRESS).map_or(&Value::Null, |local| &local[key])
}

fn selected(app: &VfWebApp) -> &[String] { &app.plugin_views.queries["s0/0"].selected }

#[test]
fn a_sparse_search_continues_past_empty_pages_and_then_waits_for_a_click() {
    for layout in [json!({}), json!({"layout":{"kind":"justified_rows"}}), json!({"layout":{"kind":"horizontal_strip"}})] {
        let size = (390.0, 700.0);
        for items in [None, Some(0), Some(1)] {
            let mut stopped = catalog(list(layout.clone()), true);
            if let Some(n) = items { answer(&mut stopped, size, json!({"items":rows(0..n),"total":9,"next_cursor":"c"})); frame(&mut stopped, size); }
            stopped.queue_plugin_patch(PluginViewPatch { plugin_id:"catalog".into(), service_health:Some(ServiceHealthView::Stopped), ..Default::default() });
            for _ in 0..2 { assert!(!shows(&frame(&mut stopped, size).0, "Loading…"), "a stopped service sends no request: {items:?}"); }
        }
        let mut app = catalog(list(layout), true);
        let first = frame(&mut app, size);
        assert!(shows(&first.0, "Loading…") && !shows(&first.0, "Nothing here"));
        let mut page = 0;
        let mut empty = |app: &mut VfWebApp, request: &str| {
            page += 1; app.query_reply(request, 200, &json!({"items":[],"total":9,"next_cursor":format!("c{page}")})); page };
        let mut request = first.1.unwrap().0;
        for i in 0..10 {
            // A refresh with the same filters starts the count again.
            if i == 6 { refresh(&mut app); request = frame(&mut app, size).1.unwrap().0; }
            let page = empty(&mut app, &request);
            let (scene, next) = frame(&mut app, size);
            assert!(shows(&scene, "Loading…") && !shows(&scene, "Nothing here"));
            let (id, args) = next.expect("an empty page asks for the next one");
            assert_eq!(args["cursor"], format!("c{page}"));
            request = id;
        }
        app.query_reply(&request, 200, &json!({"items":rows([1]),"total":9,"next_cursor":"found"}));
        for left in (0..8).rev() {
            let (scene, next) = frame(&mut app, size);
            assert!(shows(&scene, "Loading…"), "a further page is on its way");
            let id = next.expect("a row starts the count again").0;
            empty(&mut app, &id);
            assert_eq!(left == 0, app.plugin_views.queries["s0/0"].paused());
        }
        let (scene, next) = frame(&mut app, size);
        assert!(next.is_none() && shows(&scene, "Load more"));
        assert!(target(&scene, "view:query_retry", "s0/0").is_some_and(|button| button.w >= 44.0 && button.h >= 44.0));
        click(&mut app, size, "view:query_retry", "s0/0");
        let (id, args) = frame(&mut app, size).1.expect("a click continues");
        assert_eq!(args["cursor"], "c18");
        empty(&mut app, &id);
        let id = frame(&mut app, size).1.expect("the count starts again after a click").0;
        app.query_reply(&id, 503, &Value::Null);
        let (scene, next) = frame(&mut app, size);
        assert!(next.is_none() && shows(&scene, "Retry") && !shows(&scene, "Load more"));
        app.state.set_local_value(ADDRESS, "filters", json!({"q":"other"}));
        answer(&mut app, size, json!({"items":[],"total":0}));
        let (scene, next) = frame(&mut app, size);
        assert!(next.is_none() && shows(&scene, "Nothing here") && !shows(&scene, "Loading…") && target(&scene, "view:query_retry", "s0/0").is_none());
    }
}

#[test]
fn a_gallery_cell_runs_its_corner_action_without_opening_unless_a_refresh_runs_or_failed() {
    for touch in [true, false] {
        let action = |label: &str, key: &str| json!({"kind":"button","label":label,"icon":"star","action":set(key)});
        let mut items = rows(0..3);
        items[0]["pending"] = json!(true);
        items[0]["task_id"] = json!("job");
        let mut app = loaded(json!({"layout":{"kind":"justified_rows"},"selection_bar":[action("Compare", "batch")],
            "template":{"kind":"item","title":"{$item.name}","action":set("opened"),"actions":[action("Keep", "kept"), action("Second", "second")]}}),
            touch, SIZE, items.clone());
        let idle = frame(&mut app, SIZE).0;
        let badge = |scene: &SceneFrame, row: &str| target(scene, "view:button", &format!("s0/0/row/{row}/control/0"));
        let cell = target(&idle, "view:media_cell", "s0/0/row/r1").unwrap();
        assert_eq!(idle.tooltips["view:media_cell:s0/0/row/r1"].label, "Row 1");
        assert_eq!(badge(&idle, "r1").is_some(), touch, "the action waits for hover");
        let pending = target(&idle, "view:media_cell", "s0/0/row/r0").unwrap();
        app.dispatch_ui_event(UiEvent::PointerMove { x:pending.x + pending.w * 0.5, y:pending.y + pending.h * 0.5 });
        let waiting = frame(&mut app, SIZE).0;
        assert!(badge(&waiting, "r0").is_none() && target(&waiting, "view:query_select", "s0/0/row/r0").is_none()
            && target(&waiting, "view:cancel_slot", r#"["job",null]"#).is_some());
        app.dispatch_ui_event(UiEvent::PointerMove { x:cell.x + cell.w * 0.5, y:cell.y + cell.h * 0.5 });
        let scene = frame(&mut app, SIZE).0;
        let keep = badge(&scene, "r1").unwrap();
        assert!(keep.intersect(cell) == keep && (!touch || keep.w >= 44.0 && keep.h >= 44.0), "{keep:?} {cell:?}");
        assert!(target(&scene, "view:button", "s0/0/row/r1/control/1").is_none(), "a cell has room for one action");
        assert_eq!(scene.tooltips["view:button:s0/0/row/r1/control/0"].label, "Keep");
        refresh(&mut app);
        press(&mut app, keep, false, false);
        assert_eq!(local(&app, "kept"), &Value::Null, "the refresh starts before the next frame");
        let request = frame(&mut app, SIZE).1.unwrap().0;
        for status in [0, 503] {
            if status > 0 { app.query_reply(&request, status, &Value::Null); }
            assert!(target(&frame(&mut app, SIZE).0, "view:button", "s0/0/row/r1/control/0").is_none(), "{status}");
            press(&mut app, keep, false, false);
            assert_eq!((local(&app, "kept"), local(&app, "opened")), (&Value::Null, &Value::Null), "{status}");
        }
        click(&mut app, SIZE, "view:query_retry", "s0/0");
        answer(&mut app, SIZE, json!({"items":items,"total":3}));
        click(&mut app, SIZE, "view:button", "s0/0/row/r1/control/0");
        assert_eq!((local(&app, "kept"), local(&app, "opened")), (&json!("r1"), &Value::Null));
        press(&mut app, cell, false, false);
        assert_eq!(local(&app, "opened"), "r1");
    }
}

#[test]
fn a_tile_shows_its_subtitle_on_a_plate_clear_of_the_other_corners() {
    // A narrow tile puts the label below the star. A strip tile is too short for that and may cut the label.
    for (layout, touch) in ["wide", "narrow", "strip"].into_iter().flat_map(|layout| [(layout, true), (layout, false)]) {
        let strip = layout == "strip";
        let mut items = rows(0..4);
        for (i, draft) in [(0, true), (1, true), (3, true)] { items[i]["draft"] = json!(draft); }
        items[0]["starred"] = json!(true);
        items[3]["pending"] = json!(true);
        if layout == "narrow" { for item in &mut items { item["width"] = json!(600); item["height"] = json!(1200); } }
        let shape = if strip { json!({"kind":"horizontal_strip","height_px":72}) } else { json!({"kind":"justified_rows","target_height_px":120}) };
        let mut extra = json!({"layout":shape,"selection_bar":[{"kind":"button","label":"Compare","action":set("batch")}],"template":{"kind":"item","title":"{$item.name}",
            "subtitle":"{$item.draft ? \"Draft\" : \"\"}","action":set("opened")}});
        if !strip {
            extra["template"]["actions"] = json!([{"kind":"button","label":"Keep","icon":"star","action":set("kept")}]);
        }
        let mut app = loaded(extra, touch, SIZE, items);
        let scene = frame(&mut app, SIZE).0;
        let labels: Vec<_> = scene.all_commands().filter_map(|cmd| match cmd {
            DrawCommand::Text { text, x, y, .. } if text == "Draft" || strip && text.starts_with("Dr") => Some((*x, *y)), _ => None }).collect();
        assert_eq!(labels.len(), 2, "{layout} {touch}");
        let white = vf_gpui::theme::Color::rgb(255, 255, 255).to_css();
        for (row, (x, y)) in ["r0", "r1"].into_iter().zip(labels) {
            let key = format!("s0/0/row/{row}");
            let cell = target(&scene, "view:media_cell", &key).unwrap();
            let plate = scene.all_commands().find_map(|cmd| match cmd {
                DrawCommand::FillRect { rect, color, .. } if *color == crate::tokens::VIEWER_SCRIM.to_css()
                    && x >= rect.x && x < rect.right() && y >= rect.y && y < rect.bottom() => Some(*rect),
                _ => None,
            }).expect("a plate under the label");
            assert!(plate.intersect(cell) == plate && plate.x - cell.x <= 8.0, "{plate:?} {cell:?}");
            assert_eq!(plate.y - cell.y <= 8.0, layout != "narrow", "{layout} {touch} {row}: {plate:?}");
            assert!(scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text { text, color, .. } if text == "Draft" && *color == white)));
            let star = if touch && !strip { Rect::new(cell.right() - 44.0, cell.y, 44.0, 44.0) }
                else { Rect::new(cell.right() - 28.0, cell.y + 4.0, 24.0, 24.0) };
            let check = Rect::new(cell.x, cell.bottom() - 44.0, 44.0, 44.0);
            for (corner, used) in [(star, row == "r0" || !strip), (check, true)] {
                let shared = plate.intersect(corner);
                assert!(!used || shared.w <= 0.0 || shared.h <= 0.0, "{layout} {touch} {row}: {plate:?} {corner:?}");
            }
        }
    }
}

#[test]
fn a_gallery_heading_stays_on_top_until_the_next_one_pushes_it() {
    let days = ["Friday", "Thursday", "Monday"];
    let mut items = rows(0..60);
    for (i, item) in items.iter_mut().enumerate() { item["day"] = json!(days[i / 20]); }
    let mut app = loaded(json!({"layout":{"kind":"justified_rows"},"group_by":"$item.day"}), false, SIZE, items);
    let heading = |scene: &SceneFrame, day: &str| scene.all_commands().filter_map(|cmd| match cmd {
        DrawCommand::Text { text, y, .. } if text == day => Some(*y), _ => None }).fold(f32::MIN, f32::max);
    let inset = heading(&frame(&mut app, SIZE).0, "Friday") - app.page_frame.collection_viewports["s0/0"].1;
    let mut pushed = 0;
    for step in 0..(app.global.max_scroll / 7.0) as usize {
        app.global.scroll = step as f32 * 7.0;
        let scene = frame(&mut app, SIZE).0;
        let (clip, origin, ..) = app.page_frame.collection_viewports["s0/0"];
        if origin >= clip.y { continue; }
        let shown = days.map(|day| heading(&scene, day) - inset - clip.y);
        let covers = shown.iter().filter(|y| **y > -32.0 && **y <= 0.01).count();
        assert!(covers == 1 || covers == 0 && shown.iter().any(|y| *y > 0.01 && *y < 4.01), "scroll {}: {shown:?}", app.global.scroll);
        pushed += usize::from(shown.iter().any(|y| *y > -32.0 && *y < -0.01));
        // The heading names the day of the first cell under it, unless the next heading is about to push it.
        let top = scene.hit_regions.iter().filter(|hit| hit.action == "view:media_cell" && hit.rect.bottom() > clip.y)
            .min_by(|a, b| a.rect.y.total_cmp(&b.rect.y)).unwrap();
        let day = top.payload["s0/0/row/r".len()..].parse::<usize>().unwrap() / 20;
        if covers == 1 && !shown.iter().any(|y| *y > 0.01 && *y < 40.0) { assert!(shown[day] > -32.0 && shown[day] <= 0.01, "{day} {shown:?}"); }
    }
    assert!(pushed > 0);
}

fn batch(call: &str) -> Value {
    let actions = ["Compare", "Export sheet", "Move to folder", "Remove"].map(|label| json!({"kind":"button","label":label,
        "action":{"kind":"invoke","tool":call,"args":"object(\"keys\", $item.keys, \"hashes\", $item.hashes)"}}));
    json!({"selection_bar":actions})
}

/// The operation ID and arguments of the plugin call that a click sent, and whether a person confirmed it.
fn call(intents: Vec<ClientIntent>) -> (String, Value, bool) {
    intents.into_iter().find_map(|intent| match intent {
        ClientIntent::PluginUiCall { op_id, args, confirmed, .. } => Some((op_id, args, confirmed)), _ => None }).expect("a plugin call")
}

fn settle(app: &mut VfWebApp, op: &str, status: u16, payload: Value) {
    app.plugin_reply(PluginRequest::UiCall, "catalog".into(), op.into(), status, payload, &mut Vec::new());
}

fn refresh(app: &mut VfWebApp) {
    app.queue_plugin_patch(serde_json::from_value(json!({"plugin_id":"catalog","live_state":{"rev":2}})).unwrap());
}

#[test]
fn a_batch_call_sends_rows_in_list_order_and_keeps_them_until_it_succeeds() {
    let mut records = rows((0..2_000).rev());
    records[1990]["hash"] = json!("");
    let mut app = loaded(batch("compare"), false, SIZE, records);
    for key in ["r1", "r10", "r9"] { app.toggle_query_selection(&format!("s0/0/row/{key}")); }
    let sent = |app: &mut VfWebApp| call(click(app, SIZE, "view:button", "s0/0/selection/0"));
    for (status, payload) in [(409, json!({"code":"confirm_required","reason":"Always asks"})), (500, json!({"message":"Busy"}))] {
        let (op, args, _) = sent(&mut app);
        assert_eq!(args["hashes"], json!([format!("{:064x}", 10), format!("{:064x}", 1)]));
        assert_eq!((&args["keys"], selected(&app).len()), (&json!(["r10", "r9", "r1"]), 3), "the call is still on its way");
        app.page_frame.narrow_detail = true;
        settle(&mut app, &op, status, payload);
        assert!(app.page_interaction.detail_back.is_none());
        app.handle_hit_action("view:cancel", "", &mut Vec::new());
        assert_eq!(selected(&app).len(), 3, "a canceled or failed call keeps the rows: {status}");
    }
    let (op, ..) = sent(&mut app);
    frame(&mut app, SIZE);
    app.toggle_query_selection("s0/0/row/r2");
    app.page_frame.narrow_detail = true;
    settle(&mut app, &op, 200, json!({"content":"ok"}));
    assert!(app.page_interaction.detail_back.take().is_some());
    assert_eq!(selected(&app), ["r2"], "a row picked during the call stays");
    app.toggle_query_selection("s0/0/row/r2");
    for (row, shift) in [(1_999, false), (0, true), (5, false)] { app.select_query_pointer(&format!("s0/0/row/r{row}"), shift); }
    let keys: Vec<_> = (0..2_000).rev().filter(|i| *i != 5).map(|i| format!("r{i}")).collect();
    let (op, args, _) = sent(&mut app);
    assert!(selected(&app) == keys && args["keys"] == json!(keys), "a long range keeps its order");
    settle(&mut app, &op, 200, json!({"content":"ok"}));
    assert!(selected(&app).is_empty());
    app.toggle_query_selection("s0/0/row/r2");
    assert_eq!(selected(&app), ["r2"], "a cleared row can be picked again");
    let (op, ..) = sent(&mut app);
    app.state.set_local_value(ADDRESS, "filters", json!({"q":"other"}));
    answer(&mut app, SIZE, json!({"items":rows([2]),"total":1}));
    frame(&mut app, SIZE);
    app.toggle_query_selection("s0/0/row/r2");
    settle(&mut app, &op, 200, json!({"content":"ok"}));
    assert_eq!(selected(&app), ["r2"], "a call of the previous filters leaves the new selection alone");

    // A refresh loads only the first page, and the rows of later pages keep their place.
    let mut app = catalog(list(batch("compare")), false);
    answer(&mut app, SIZE, json!({"items":rows([5, 4]),"total":4,"next_cursor":"next"}));
    answer(&mut app, SIZE, json!({"items":rows([3, 2]),"total":4}));
    frame(&mut app, SIZE);
    for key in ["r2", "r5"] { app.toggle_query_selection(&format!("s0/0/row/{key}")); }
    refresh(&mut app);
    answer(&mut app, SIZE, json!({"items":rows([5, 4]),"total":4,"next_cursor":"next"}));
    frame(&mut app, SIZE);
    app.toggle_query_selection("s0/0/row/r4");
    assert_eq!(selected(&app), ["r5", "r4", "r2"]);
}

#[test]
fn a_local_batch_control_keeps_both_images_in_comparison() {
    let size = (1000.0, 1600.0);
    let mut sections = list(json!({"layout":{"kind":"justified_rows"},"selection_id":"picks","selection_bar":[
        {"kind":"button","label":"Compare","action":{"kind":"set_local","key":"compare","value":"!$local.compare"}},
        {"kind":"button","label":"Export","action":{"kind":"run","tool":"export","summary":"Export images",
            "args":"object(\"keys\", $item.keys)"}}
    ]}));
    sections[0]["children"].as_array_mut().unwrap().push(json!({
        "kind":"stage","images_expr":"null","selection_list":"picks","when":"$local.compare == true"
    }));
    let mut app = catalog(sections, true);
    let items = rows([1, 2, 3]);
    answer(&mut app, size, json!({"items":items,"total":3}));
    for row in ["r1", "r2"] {
        click(&mut app, size, "view:query_select", &format!("s0/0/row/{row}"));
    }
    let images = |scene: SceneFrame| scene.commands.into_iter().filter_map(|cmd| match cmd {
        DrawCommand::Image { hash, cover:false, .. } => Some(hash),
        _ => None,
    }).collect::<Vec<_>>();
    assert_eq!(selected(&app), ["r1", "r2"]);
    assert!(images(frame(&mut app, size).0).is_empty());

    click(&mut app, size, "view:button", "s0/0/selection/0");
    assert_eq!(local(&app, "compare"), true);
    assert_eq!(selected(&app), ["r1", "r2"], "opening comparison keeps the selected rows");
    assert_eq!(images(frame(&mut app, size).0), [format!("{:064x}", 1), format!("{:064x}", 2)]);

    let intents = click(&mut app, size, "view:button", "s0/0/selection/1");
    assert!(intents.iter().any(|intent| matches!(intent, ClientIntent::SubmitGlobalPluginTask { tool, args, .. }
        if tool == "export" && args["keys"] == json!(["r1", "r2"]))));
    assert!(selected(&app).is_empty(), "running a batch consumes the selected rows");
    assert_eq!(local(&app, "compare"), false);
}

#[test]
fn a_local_batch_stage_scrolls_once_and_returns_only_from_its_landing() {
    for (size, touch, start) in [((1440.0, 900.0), false, 1800.0),
        ((390.0, 844.0), true, 1688.0), ((1440.0, 350.0), false, 60.0)]
    {
        let mut sections = list(json!({"layout":{"kind":"justified_rows","target_height_px":180},
            "group_by":"$item.group","selection_id":"picks","selection_bar":[{
                "kind":"button","label":"Compare","variant":"ghost","selected":"$local.show == true && len($item.keys) >= 2",
                "disabled":"len($item.keys) < 2",
                "action":{"kind":"set_local","key":"show","value":"!$local.show","scroll_to":"picks"}
            }]}));
        sections.as_array_mut().unwrap().insert(0, json!({"kind":"section","when":"$local.show == true","children":[
            {"kind":"stage","images_expr":"null","selection_list":"picks","anchor_id":"picks"}
        ]}));
        sections.as_array_mut().unwrap().insert(0, json!({"kind":"section","title":"Filter","children":[
            {"kind":"input","value":"$local.filters.q","placeholder":"Search","on_submit":set("search")}
        ]}));
        let mut app = catalog(sections, touch);
        let mut items = rows(0..120);
        for row in &mut items { row["group"] = json!("Current"); }
        answer(&mut app, size, json!({"items":items,"total":120}));
        frame(&mut app, size);
        let pick = |app: &mut VfWebApp, key| app.toggle_query_selection(&format!("s2/0/row/r{key}"));
        let compare = |app: &mut VfWebApp| click(app, size, "view:button", "s2/0/selection/0");
        let tint = |scene: SceneFrame| scene.commands.into_iter().chain(scene.overlay).find_map(|cmd| match cmd {
            DrawCommand::Text { text, color, .. } if text == "Compare" => Some(color),
            _ => None,
        });
        pick(&mut app, 0);
        pick(&mut app, 1);
        app.global.scroll = start;
        let off = tint(frame(&mut app, size).0).unwrap_or_else(|| panic!("{size:?}: batch button before opening"));
        compare(&mut app);
        frame(&mut app, size);
        let open = frame(&mut app, size).0;
        if size.1 > 350.0 {
            assert_ne!(tint(open).unwrap_or_else(|| panic!("{size:?}: batch button at landing")), off, "{size:?}: selected ink");
        }
        let landed = app.global.scroll;
        assert!((landed - start).abs() > 2.0, "{size:?}: scroll remained at {start}");
        assert!(app.page_interaction.scroll_target.is_none());
        let stage = app.page_frame.stages.values().next().unwrap().rect;
        let viewport = app.scroll_router_regions.iter().find(|region| region.id.as_str() == "global_stage").unwrap().rect;
        let toolbar = if touch { 44.0 } else { 32.0 };
        assert!(stage.y - toolbar >= viewport.y && stage.bottom() <= viewport.bottom(), "{size:?}: {stage:?} {viewport:?}");

        if size.1 > 350.0 {
            compare(&mut app);
        } else {
            assert!(app.escape_query_layer(&mut Vec::new()));
        }
        assert_eq!(app.global.scroll, start);
        compare(&mut app);
        frame(&mut app, size);
        frame(&mut app, size);
        app.global.scroll = 12.0;
        assert!(app.escape_query_layer(&mut Vec::new()));
        assert_eq!(app.global.scroll, 12.0);
        assert_eq!(app.plugin_views.queries["s2/0"].selected.len(), 2);
        assert_eq!(local(&app, "show"), false);
        assert!(app.escape_query_layer(&mut Vec::new()));
        assert!(app.plugin_views.queries["s2/0"].selected.is_empty());

        pick(&mut app, 0);
        pick(&mut app, 1);
        compare(&mut app);
        frame(&mut app, size);
        frame(&mut app, size);
        pick(&mut app, 1);
        let hidden = frame(&mut app, size).0;
        let y = app.page_frame.collection_viewports["s2/0"].1;
        assert!(app.page_frame.stages.is_empty() && !shows(&hidden, "Wipe"));
        assert_eq!(local(&app, "show"), true);
        app.state.set_local_value(ADDRESS, "show", json!(false));
        frame(&mut app, size);
        assert_eq!(app.page_frame.collection_viewports["s2/0"].1, y, "hidden stage occupies zero height");
        app.state.set_local_value(ADDRESS, "show", json!(true));
        let scroll = app.global.scroll;
        pick(&mut app, 1);
        frame(&mut app, size);
        assert!(!app.page_frame.stages.is_empty());
        assert_eq!(app.global.scroll, scroll);
        pick(&mut app, 0);
        pick(&mut app, 1);
        assert_eq!(local(&app, "show"), false);
        assert!(app.page_interaction.local_scroll.is_none());
        pick(&mut app, 0);
        pick(&mut app, 1);
        compare(&mut app);
        frame(&mut app, size);
        pick(&mut app, 1);
        frame(&mut app, size);
        let scroll = app.global.scroll;
        assert!(app.escape_query_layer(&mut Vec::new()));
        assert!(app.plugin_views.queries["s2/0"].selected.is_empty());
        assert_eq!(local(&app, "show"), false);
        assert_eq!(app.global.scroll, scroll);
        assert!(app.page_interaction.local_scroll.is_none());

        pick(&mut app, 0);
        pick(&mut app, 1);
        compare(&mut app);
        app.state.set_local_value(ADDRESS, "filters", json!({"q":"new"}));
        frame(&mut app, size);
        assert_eq!(local(&app, "show"), false);
        assert!(app.plugin_views.queries["s2/0"].selected.is_empty());
    }
}

#[test]
fn escape_clears_selection_when_refresh_leaves_one_available_image() {
    let mut app = loaded(json!({"selection_bar":[{
        "kind":"button","label":"Batch","selected":"$local.show == true && len($item.hashes) >= 2",
        "action":{"kind":"set_local","key":"show","value":"!$local.show"}
    }]}), false, SIZE, rows([0, 1]));
    for key in ["r0", "r1"] { app.toggle_query_selection(&format!("s0/0/row/{key}")); }
    click(&mut app, SIZE, "view:button", "s0/0/selection/0");
    assert_eq!(local(&app, "show"), true);
    refresh(&mut app);
    answer(&mut app, SIZE, json!({"items":rows([0]),"total":1}));
    frame(&mut app, SIZE);
    assert_eq!(selected(&app), ["r0"]);
    app.global.scroll = 12.0;
    app.page_interaction.local_scroll = Some(crate::view_renderer::LocalScroll {
        instance: ADDRESS.into(), key:"show".into(), before: [80.0, 0.0], landed: Some((false, 12.0)),
    });
    assert!(app.escape_query_layer(&mut Vec::new()));
    assert!(selected(&app).is_empty());
    assert_eq!(local(&app, "show"), false);
    assert_eq!(app.global.scroll, 12.0);
    assert!(app.page_interaction.local_scroll.is_none());
}

#[test]
fn escape_closes_compare_before_clearing_a_selection_across_pages() {
    let mut app = loaded(json!({"selection_bar":[{
        "kind":"button","label":"Batch","selected":"$local.show == true && len($item.hashes) >= 2",
        "action":{"kind":"set_local","key":"show","value":"!$local.show"}
    }]}), false, SIZE, rows([0, 1]));
    for key in ["r0", "r1"] { app.toggle_query_selection(&format!("s0/0/row/{key}")); }
    click(&mut app, SIZE, "view:button", "s0/0/selection/0");
    assert_eq!(local(&app, "show"), true);
    refresh(&mut app);
    answer(&mut app, SIZE, json!({"items":rows([0]),"total":2,"next_cursor":"next"}));
    frame(&mut app, SIZE);
    assert!(app.escape_query_layer(&mut Vec::new()));
    assert_eq!(local(&app, "show"), false);
    assert_eq!(selected(&app), ["r0", "r1"]);
    frame(&mut app, SIZE);
    assert!(app.escape_query_layer(&mut Vec::new()));
    assert!(selected(&app).is_empty());
}

#[test]
fn leaving_a_collection_drops_its_selection_and_batch_switch() {
    let mut app = loaded(json!({"selection_bar":[
        {"kind":"button","label":"Batch","action":{"kind":"set_local","key":"show","value":"!$local.show"}}
    ]}), false, SIZE, rows(0..5));
    let route = app.global.route.clone();
    for key in ["r0", "r1"] { app.toggle_query_selection(&format!("s0/0/row/{key}")); }
    click(&mut app, SIZE, "view:button", "s0/0/selection/0");
    assert_eq!(local(&app, "show"), true);
    app.set_global_route(Some(GlobalRoute::Page { plugin:"catalog".into(), view:"catalog".into(), param:Some("r0".into()) }));
    assert!(app.plugin_views.queries.is_empty());
    assert_eq!(local(&app, "show"), false);
    app.set_global_route(route);
    answer(&mut app, SIZE, json!({"items":rows(0..5),"total":5}));
    frame(&mut app, SIZE);
    for key in ["r0", "r1"] { app.toggle_query_selection(&format!("s0/0/row/{key}")); }
    assert_eq!(local(&app, "show"), false);
    assert!(app.escape_query_layer(&mut Vec::new()));
    assert!(selected(&app).is_empty());
}

#[test]
fn a_picker_opens_from_a_narrow_section_overflow() {
    let mut actions = vec![json!({"kind":"button","label":"Choose a long description","action":set("opened")}); 3];
    actions.push(json!({"kind":"picker","trigger":"button","selected_label":"Browse","query":{"tool":"lookup"},"on_select":set("opened")}));
    let size = (390.0, 844.0);
    let mut app = catalog(json!([{"kind":"section","actions":actions}]), true);
    click(&mut app, size, "view:menu", "s0/more");
    click(&mut app, size, "view:picker", "s0/more/a3");
    let (scene, query) = frame(&mut app, size);
    assert!(query.is_some() && scene.hit_regions.iter().any(|hit| hit.action == "view:picker_close"));
}

#[test]
fn a_narrow_batch_bar_moves_actions_into_a_menu() {
    for (touch, size) in [(true, (340.0, 700.0)), (false, SIZE)] {
        let mut app = loaded(batch("compare"), touch, size, rows(0..3));
        app.toggle_query_selection("s0/0/row/r0");
        let scene = frame(&mut app, size).0;
        let bar = target(&scene, "view:selection_bar", "").unwrap();
        let buttons: Vec<_> = scene.hit_regions.iter().filter(|hit| hit.payload.starts_with("s0/0/selection/")).collect();
        let size_ok = |rect: Rect| if touch { rect.w >= 44.0 && rect.h >= 44.0 } else { rect.w >= 24.0 };
        assert!(buttons.iter().all(|hit| size_ok(hit.rect) && hit.rect.x >= bar.x && hit.rect.right() <= bar.right()), "{buttons:?} {bar:?}");
        assert_eq!((target(&scene, "view:menu", "s0/0/selection/more").is_some(), buttons.len() < 4), (touch, touch));
        if !touch { continue; }
        click(&mut app, size, "view:menu", "s0/0/selection/more");
        assert!(shows(&frame(&mut app, size).0, "Compare") && shows(&frame(&mut app, size).0, "Remove"));
        let (op, args, _) = call(click(&mut app, size, "view:button", "s0/0/selection/more/3"));
        settle(&mut app, &op, 409, json!({"code":"confirm_required","reason":"Always asks"}));
        assert_eq!(call(click(&mut app, size, "view:confirm", "")), (op.clone(), args, true));
        assert_eq!(selected(&app), ["r0"], "the confirmed call is still on its way");
        settle(&mut app, &op, 200, json!({"content":"ok"}));
        assert!(selected(&app).is_empty());
    }
}

#[test]
fn a_list_fills_a_tall_window_and_new_filters_start_from_an_empty_top() {
    let mut sections = list(json!({"selection_bar":[{"kind":"button","label":"Batch","action":set("batch")}]}));
    let below: Vec<_> = (0..60).map(|i| json!({"kind":"item","title":format!("Note {i}")})).collect();
    sections.as_array_mut().unwrap().push(json!({"kind":"section","children":below}));
    let mut app = catalog(sections, false);
    answer(&mut app, (1000.0, 2200.0), json!({"items":rows(0..400),"total":400}));
    let scene = frame(&mut app, (1000.0, 2200.0)).0;
    let end = app.page_frame.collection_viewports["s0/0"].0.bottom();
    let drawn: Vec<_> = scene.hit_regions.iter().filter(|hit| hit.action == "view:query_row").map(|hit| hit.rect).collect();
    assert!(drawn.len() > 35 && drawn.iter().any(|row| row.bottom() >= end), "{}", drawn.len());
    app.global.scroll = 3_000.0;
    let shown: Vec<_> = frame(&mut app, SIZE).0.hit_regions.into_iter().filter(|hit| hit.action == "view:query_row").map(|hit| hit.payload).collect();
    app.activate_query_row(&shown[2], &mut Vec::new());
    let opened = local(&app, "opened").clone();
    assert!(shown[2].ends_with(opened.as_str().unwrap()) && opened != "r2", "{opened}");
    refresh(&mut app);
    let (request, args) = frame(&mut app, SIZE).1.unwrap();
    assert!(args["anchor_item_key"].is_string(), "a refresh keeps the place");
    app.query_reply(&request, 503, &Value::Null);
    app.activate_query_row(&shown[3], &mut Vec::new());
    assert_eq!(*local(&app, "opened"), opened, "a stale row opens nothing");
    app.state.set_local_value(ADDRESS, "filters", json!({"q":"new"}));
    let (request, args) = frame(&mut app, SIZE).1.unwrap();
    assert!(args.get("anchor_item_key").is_none());
    assert!(app.plugin_views.queries["s0/0"].focused.is_none() && app.plugin_views.queries["s0/0"].entries.is_empty());
    let scene = frame(&mut app, SIZE).0;
    assert!(shows(&scene, "Loading…") && !scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text.starts_with("Row "))));
    app.query_reply(&request, 200, &json!({"items":rows(0..400),"total":400}));
    assert!(shows(&frame(&mut app, SIZE).0, "Row 0"), "the new rows start at the first one");
}

#[test]
fn modified_clicks_pick_rows_and_slash_and_arrows_stay_with_the_focused_list() {
    let mut sections = list(json!({"selection_bar":[{"kind":"button","label":"Batch","action":set("batch")}]}));
    let field = |key: &str| json!({"kind":"input","value":"''","on_submit":set(key),"on_change":set(key)});
    let name = json!({"kind":"section","children":[field("name")]});
    sections[0]["children"].as_array_mut().unwrap().push(field("q"));
    let mut items = rows(0..6);
    items[3]["pending"] = json!(true);
    let mut plain = catalog(json!([name, list(json!({}))[0]]), false);
    frame(&mut plain, SIZE);
    assert!(!plain.query_key("/", &mut Vec::new()), "a field of another section waits for a focused list");
    let mut app = catalog(json!([name, sections[0], sections[0]]), false);
    for intent in app.render_frame(SIZE.0, SIZE.1, 1.0).intents {
        if let ClientIntent::PluginQuery { request, .. } = intent { app.query_reply(&request, 200, &json!({"items":items,"total":6})); }
    }
    let scene = frame(&mut app, SIZE).0;
    let row = |i: usize| { let r = target(&scene, "view:query_row", &format!("s1/0/row/r{i}")).unwrap(); Rect { w:40.0, ..r } };
    let picked = |app: &VfWebApp| app.plugin_views.queries["s1/0"].selected.join(" ");
    let search = |app: &mut VfWebApp| { assert!(app.query_key("/", &mut Vec::new()));
        let id = app.page_interaction.edit.as_ref().unwrap().0.id.clone(); app.page_interaction.escape(); id };
    assert_eq!(search(&mut app), "s1/1");
    for (i, shift, modified, keys) in [(1, false, true, "r1"), (5, true, false, "r1 r2 r4 r5"), (2, false, true, "r1 r4 r5")] {
        press(&mut app, row(i), shift, modified);
        frame(&mut app, SIZE);
        assert_eq!((picked(&app).as_str(), local(&app, "opened")), (keys, &Value::Null));
    }
    for list in ["s2", "s1"] {
        click(&mut app, SIZE, "view:query_row", &format!("{list}/0/row/r2"));
        assert_eq!((local(&app, "opened"), picked(&app).as_str()), (&json!("r2"), "r1 r4 r5"));
        for (key, row) in [("ArrowDown", "r4"), ("ArrowUp", "r2")] {
            assert!(app.query_key(key, &mut Vec::new()));
            assert_eq!(app.plugin_views.queries[&format!("{list}/0")].focused.as_deref(), Some(row));
        }
        assert_eq!(search(&mut app), format!("{list}/1"));
    }
}

#[test]
fn arrow_keys_step_a_stage_that_shows_an_image_and_follow_a_click_on_it() {
    let step = |value: &str| json!({"kind":"set_local","key":"step","value":value});
    let stage = json!({"kind":"stage","images_expr":"$doc.rev","selection_list":"picks","on_prev":step("'prev'"),"on_next":step("'next'")});
    let size = (1000.0, 1600.0);
    let page = |layout: Value, images: Value| {
        let mut sections = list(layout);
        sections[0]["children"].as_array_mut().unwrap().push(stage.clone());
        let mut app = catalog(sections, false);
        app.state.plugin_view_data.insert("catalog".into(), json!({"live_state":{"rev":images}}));
        let mut items = rows(0..3);
        items[0]["id"] = json!("album/step/next");
        answer(&mut app, size, json!({"items":items,"total":3}));
        app
    };
    let key = |app: &mut VfWebApp, key: &str| { frame(app, size); app.route_key_down(false, false, false, false, key.into(), "", "main"); };
    for (images, menu, name, value) in [(vec![], None, "ArrowRight", Value::Null), (rows([1]), None, "ArrowRight", json!("next")),
        (rows([1]), None, "ArrowLeft", json!("prev")), (rows([1]), Some("menu".to_owned()), "ArrowRight", Value::Null)] {
        let mut app = page(json!({}), if images.is_empty() { Value::Null } else { json!(images) });
        app.page_interaction.menu = menu;
        key(&mut app, name);
        if images.is_empty() { assert!(app.page_frame.stage_steps.is_empty()); }
        assert_eq!((local(&app, "opened"), local(&app, "step")), (&Value::Null, &value), "{name}");
    }
    for part in ["view:stage_image", "view:stage_button"] {
        let mut app = page(json!({"layout":{"kind":"justified_rows"},"selection_id":"picks"}), json!(rows([1])));
        let scene = frame(&mut app, size).0;
        click(&mut app, size, "view:media_cell", "s0/0/row/r1");
        key(&mut app, "ArrowRight");
        assert_eq!(app.plugin_views.queries["s0/0"].focused.as_deref(), Some("r2"));
        assert_eq!(local(&app, "step"), &Value::Null, "the gallery has the keys");
        press(&mut app, scene.hit_regions.iter().find(|hit| hit.action == part).unwrap().rect, false, false);
        key(&mut app, "ArrowRight");
        assert_eq!(local(&app, "step"), "next", "{part}");
        for row in ["r1", "r2"] { app.toggle_query_selection(&format!("s0/0/row/{row}")); }
        app.page_interaction.query_focus = None;
        key(&mut app, "ArrowLeft");
        assert_eq!(local(&app, "step"), "next", "a comparison has no current image");
    }
}

fn text_y(scene: &SceneFrame, label: &str) -> Option<f32> {
    scene.all_commands().find_map(|cmd| match cmd {
        DrawCommand::Text { text, y, .. } if text == label => Some(*y), _ => None })
}

/// Groups a list from the top, adds a row and a group header above a deep row, then leaves one row. `args` decides whether grouping changes the query.
fn regroup(place: &str, sidebar: bool, right: bool, args: &str) {
    use crate::inspector::RightStageMode;
    let query = json!({"args":args,"tool":"lookup","row_height":"compact"});
    let mut column = json!([{"kind":"section","actions":[{"kind":"button","label":"By subject","variant":"ghost","action":set("grouped")}]}]);
    column.as_array_mut().unwrap().extend(list(json!({"query":query,"group_by":"$local.filters.grouped == true ? 'Shared' : null"}))
        .as_array().unwrap().clone());
    let other = json!([{"kind":"section","children":[{"kind":"text","value":"Other"}]}]);
    let (side, sections) = if sidebar { (column, other) } else { (json!([]), column) };
    let mut app = catalog(json!([]), false);
    let entry = app.state.plugin_registrations.get_mut("catalog").unwrap();
    entry.views = vec![serde_json::from_value(json!({"id":"catalog","title":"Catalog","data":{"rev":"state.rev"},
        "spec":{"sidebar":side,"sections":sections}})).unwrap()];
    if right {
        entry.origin = vf_harness_proto::ext::Origin::Project;
        app.set_global_route(None);
        app.state.session = Some(vf_harness_proto::tree::SessionMeta { uid:"session".into(), title:"Session".into(),
            active_branch:"main".into(), archived:false, created_ms:0, workspace_root:".".into() });
        app.right_stage = RightStageMode::PluginPanel { plugin_id:"catalog".into(), view_id:"catalog".into(), param:None };
        app.plugin_views.full_stage = true;
    }
    let toolbar = |scene: &SceneFrame| scene.hit_regions.iter().find(|hit| hit.action == "view:button").map(|hit| hit.rect);
    // A refresh keeps the first row of a long list in place. A new query starts at the top.
    let mut top = None;
    for count in if args == "null" { vec![1] } else { vec![1, 400] } {
        let case = format!("{place}, args {args}, {count} rows");
        app.state.set_local_value(ADDRESS, "filters", json!({}));
        if app.plugin_views.queries.values().any(|page| page.total.is_some()) { refresh(&mut app); }
        answer(&mut app, SIZE, json!({"items":rows(0..count),"total":count}));
        let before = toolbar(&frame(&mut app, SIZE).0);
        top = before;
        assert!(before.is_some_and(|rect| rect.h == 24.0) && *app.plugin_scroll(sidebar) == 0.0, "{case}");

        // The reply can land before the frame that clears the old rows.
        app.state.set_local_value(ADDRESS, "filters", json!({"grouped":true}));
        if args == "null" { refresh(&mut app); }
        answer(&mut app, SIZE, json!({"items":rows(0..count),"total":count}));
        let scene = frame(&mut app, SIZE).0;
        assert!(shows(&scene, "Row 0") && scene.all_commands().any(|cmd| matches!(cmd, DrawCommand::Text { text, .. } if text.starts_with("Shared"))), "{case}");
        assert_eq!((toolbar(&scene), *app.plugin_scroll(sidebar)), (before, 0.0), "{case}: the first grouped frame");
    }

    let case = format!("{place}, args {args}");
    app.state.set_local_value(ADDRESS, "filters", json!({}));
    refresh(&mut app);
    answer(&mut app, SIZE, json!({"items":rows(0..400),"total":400}));
    frame(&mut app, SIZE);
    *app.plugin_scroll(sidebar) = 3_000.0;
    let deep = frame(&mut app, SIZE).0;
    let row = (0..400).map(|i| format!("Row {i}")).filter(|label| text_y(&deep, label).is_some()).nth(5).unwrap();
    let y = text_y(&deep, &row).unwrap();
    if args == "null" { app.state.set_local_value(ADDRESS, "filters", json!({"grouped":true})); }
    refresh(&mut app);
    let mut items = rows(0..400);
    items.insert(0, rows([999]).remove(0));
    answer(&mut app, SIZE, json!({"items":items,"total":401}));
    for step in ["first", "second"] {
        let now = text_y(&frame(&mut app, SIZE).0, &row).unwrap_or_else(|| panic!("{case}: {row} left the screen"));
        assert!((now - y).abs() <= 1.0, "{case}: a new first row moved {row} from {y} to {now} in the {step} frame");
    }

    refresh(&mut app);
    answer(&mut app, SIZE, json!({"items":rows([1]),"total":1}));
    let scene = frame(&mut app, SIZE).0;
    assert_eq!((toolbar(&scene), *app.plugin_scroll(sidebar)), (top, 0.0), "{case}: the first frame of a list that got short");
}

#[test]
fn a_reply_that_adds_rows_above_never_draws_past_the_end_or_moves_a_deep_row() {
    for (place, sidebar, right) in [("page", false, false), ("page sidebar", true, false), ("panel", false, true), ("panel sidebar", true, true)] {
        for args in ["$local.filters", "null"] { regroup(place, sidebar, right, args); }
    }
}

#[test]
fn a_taller_window_draws_settings_from_the_top_at_once() {
    let mut app = catalog(json!([]), false);
    app.set_global_route(Some(GlobalRoute::Settings { tab: crate::global_stage::SettingsTab::Plugins }));
    for i in 0..12 {
        app.state.register_plugin_entry(PluginRegistration { plugin_id:format!("extra{i}"),
            origin:vf_harness_proto::ext::Origin::UserGlobal, ..Default::default() });
    }
    frame(&mut app, (1000.0, 240.0));
    assert!(app.global.max_scroll > 0.0);
    app.global.scroll = app.global.max_scroll;
    let texts = |scene: SceneFrame| scene.commands.into_iter().filter_map(|cmd| match cmd {
        DrawCommand::Text { text, y, .. } => Some((text, y)), _ => None }).collect::<Vec<_>>();
    let first = texts(frame(&mut app, (1000.0, 1600.0)).0);
    assert_eq!(app.global.scroll, 0.0);
    assert_eq!(first, texts(frame(&mut app, (1000.0, 1600.0)).0));
}
