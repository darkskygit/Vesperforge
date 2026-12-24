//! The canvas context menu, the hand off feedback and the turn folding of `/tree`.

use super::tests::{rich_app, summary_session};
use super::*;
use crate::context_menu::Command;
use crate::tokens::RectExt;
use vf_gpui::scene::{ContextKind, DrawCommand};

const W: f32 = 1440.0;
const H: f32 = 900.0;

fn markdown_app() -> VfWebApp {
    let mut app = rich_app(false);
    if let Some(node) = app.state.nodes.get_mut(&5) {
        node.body = "Intro line.\n\n| a | b |\n|---|---|\n| **x** | [docs](https://example.com) |\n\n```sh\nls -la\n```".to_owned();
    }
    let _ = app.render_frame(W, H, 1.0);
    app.render_frame(W, H, 1.0);
    app
}

fn center(r: vf_gpui::layout::Rect) -> (f32, f32) {
    (r.x + r.w * 0.5, r.y + r.h * 0.5)
}

fn hit_center(app: &VfWebApp, action: &str) -> (f32, f32) {
    let frame = app.last_frame.as_ref().expect("a frame");
    center(frame.hit_regions.iter().rev().find(|r| r.action == action).unwrap_or_else(|| panic!("no {action}")).rect)
}

fn region(app: &VfWebApp, kind: ContextKind) -> vf_gpui::layout::Rect {
    let frame = app.last_frame.as_ref().expect("a frame");
    frame.context_regions.iter().find(|r| r.kind == kind).unwrap_or_else(|| panic!("no {kind:?} area")).rect
}

fn labels(app: &VfWebApp) -> Vec<String> {
    app.context_menu.as_ref().map(|menu| menu.items.iter().map(|item| item.label.clone()).collect()).unwrap_or_default()
}

fn right_click(app: &mut VfWebApp, (x, y): (f32, f32)) -> Vec<ClientIntent> {
    let mut intents = app.dispatch_ui_event(UiEvent::PointerDown { x, y, clicks: 1, shift: false, mod_primary: false, button: 2, touch: false });
    intents.extend(app.dispatch_ui_event(UiEvent::ContextMenu { x, y, touch: false }));
    intents
}

fn overlay_texts(frame: &SceneFrame) -> Vec<String> {
    frame.all_commands().filter_map(|c| match c {
        DrawCommand::Text { text, .. } => Some(text.clone()),
        _ => None,
    }).collect()
}

#[test]
fn context_menu_items_follow_what_lies_under_the_pointer() {
    let probe = markdown_app();
    let code = region(&probe, ContextKind::Code);
    let table = region(&probe, ContextKind::Table);
    let message = region(&probe, ContextKind::Message);
    let rewind = ["Copy message", "Rewind to here…"];
    let cases: Vec<(&str, (f32, f32), Vec<&str>)> = vec![
        ("code block", (code.x + 40.0, code.bottom() - 8.0), vec!["Copy code"]),
        ("table cell", (table.x + 8.0, table.y + 8.0), vec!["Copy table"]),
        ("link", hit_center(&probe, "prose:link"), vec!["Open link", "Copy link"]),
        ("reply text", (message.x + 4.0, message.y + 6.0), rewind.to_vec()),
        ("user bubble", hit_center(&probe, "turn:hover"), rewind.to_vec()),
        ("tool row", hit_center(&probe, "turn:toggle_step"), vec!["Copy command", "Copy output"]),
        ("thumbnail", hit_center(&probe, "viewer:open"), vec!["Open", "Copy image", "Save image…"]),
        ("top bar", (W * 0.5, 6.0), vec![]),
    ];
    for (name, at, want) in cases {
        let mut app = markdown_app();
        let intents = right_click(&mut app, at);
        assert!(intents.is_empty(), "{name}: opening runs nothing: {intents:?}");
        assert_eq!(labels(&app), want, "{name}");
        let frame = app.render_frame(W, H, 1.0).scene;
        if !want.is_empty() {
            let texts = overlay_texts(&frame);
            assert!(want.iter().all(|label| texts.iter().any(|t| t == label)), "{name}: drawn {texts:?}");
            assert!(frame.hit_regions.iter().any(|r| r.action == "ctx:item"), "{name}");
        }
    }

    let mut app = markdown_app();
    right_click(&mut app, (code.x + 40.0, code.bottom() - 8.0));
    let mut intents = Vec::new();
    assert!(app.handle_hit_action("ctx:item", "0", &mut intents));
    assert_eq!(intents, vec![ClientIntent::CopyText { text: "ls -la".to_owned() }]);
    assert!(app.context_menu.is_none(), "running an item closes the menu");

    let mut app = markdown_app();
    right_click(&mut app, (table.x + 8.0, table.y + 8.0));
    let Some(Command::Copy(text)) = app.context_menu.as_ref().map(|m| m.items[0].command.clone()) else { panic!("copy table") };
    assert_eq!(text, "| a | b |\n| --- | --- |\n| **x** | [docs](https://example.com) |");

    let mut app = markdown_app();
    right_click(&mut app, hit_center(&probe, "viewer:open"));
    let mut intents = Vec::new();
    app.handle_hit_action("ctx:item", "1", &mut intents);
    assert_eq!(intents, vec![ClientIntent::CopyImage { hash: "ab".repeat(32) }]);
    right_click(&mut app, hit_center(&probe, "viewer:open"));
    let mut intents = Vec::new();
    app.handle_hit_action("ctx:item", "2", &mut intents);
    assert_eq!(intents, vec![ClientIntent::DownloadBlob { hash: "ab".repeat(32), file_name: "shot.png".to_owned() }]);
}

#[test]
fn a_right_click_keeps_the_selection_and_offers_only_copy_over_it() {
    let mut app = markdown_app();
    let message = region(&app, ContextKind::Message);
    let (x, y) = (message.x + 2.0, message.y + 8.0);
    app.dispatch_ui_event(UiEvent::PointerDown { x, y, clicks: 2, shift: false, mod_primary: false, button: 0, touch: false });
    app.dispatch_ui_event(UiEvent::PointerUp { x, y });
    let selected = app.selection.selected_text();
    assert!(app.selection.has_selection() && !selected.is_empty(), "a double click selects a word");

    // The press of the right button neither clears the selection nor acts on the reply.
    let intents = app.dispatch_ui_event(UiEvent::PointerDown { x, y, clicks: 1, shift: false, mod_primary: false, button: 2, touch: false });
    assert!(intents.is_empty() && app.selection.has_selection());
    app.dispatch_ui_event(UiEvent::ContextMenu { x, y, touch: false });
    assert_eq!(labels(&app), vec!["Copy"]);
    let menu = app.context_menu.as_ref().expect("menu");
    assert_eq!(menu.items[0].shortcut.as_deref(), Some("⌘C"));
    assert_eq!(menu.items[0].command, Command::Copy(selected.clone()));
    assert!(app.selection.has_selection(), "the menu keeps the selection");

    // Arrow keys and Enter run the row. Esc closes the menu.
    let (handled, intents) = app.route_key_down(false, false, false, false, "ArrowDown".to_owned(), "rich", "main");
    assert!(handled && intents.is_empty());
    let (_, intents) = app.route_key_down(false, false, false, false, "Enter".to_owned(), "rich", "main");
    assert_eq!(intents, vec![ClientIntent::CopyText { text: selected }]);
    app.dispatch_ui_event(UiEvent::ContextMenu { x, y, touch: false });
    let (handled, _) = app.route_key_down(false, false, false, false, "Escape".to_owned(), "rich", "main");
    assert!(handled && app.context_menu.is_none());

    // Outside the selection the selection clears and the spot decides.
    let code = region(&app, ContextKind::Code);
    app.dispatch_ui_event(UiEvent::ContextMenu { x: code.x + 40.0, y: code.bottom() - 8.0, touch: false });
    assert!(!app.selection.has_selection());
    assert_eq!(labels(&app), vec!["Copy code"]);
    // A wheel scroll closes it.
    app.dispatch_ui_event(UiEvent::Wheel { x: 10.0, y: 10.0, delta_x: 0.0, delta_y: 40.0, delta_mode: 0 });
    assert!(app.context_menu.is_none());
}

#[test]
fn turn_detail_context_copy_keeps_the_dragged_selection() {
    use vf_gpui::text::TextMeasurer;

    let fixture: Value = serde_json::from_str(include_str!("../../../../fixtures/turn-detail-protocol.json")).unwrap();
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.set_reduced_motion(true);
    app.load_path_snapshot(serde_json::from_value(fixture["snapshot"].clone()).unwrap());
    app.open_turn_detail(15, Some(17), &mut Vec::new());
    let request = app.take_turn_detail_request().unwrap();
    app.finish_turn_detail_request(request.generation, true, fixture["detail"].to_string());
    let _ = app.render_frame(W, H, 1.0);
    let frame = app.render_frame(W, H, 1.0).scene;
    let line = |label: &str| {
        frame.all_commands().find_map(|command| match command {
            DrawCommand::Text { x, y, size, mono, text, .. } if text == label => Some((*x, *y, *size, *mono)),
            _ => None,
        }).unwrap()
    };
    let (x, y, _, _) = line("check line 001");
    let (last_x, last_y, size, mono) = line("check line 002");
    let measure = crate::browser_measure::LiveMeasurer::new(&app.measurer);
    let (x, y) = (x + 0.1, y + 10.0);
    let end = (last_x + measure.measure_width("check line 002", size, mono, vf_gpui::scene::FontWeight::Regular) - 0.1, last_y + 10.0);
    app.dispatch_ui_event(UiEvent::PointerDown { x, y, clicks: 1, shift: false, mod_primary: false, button: 0, touch: false });
    app.dispatch_ui_event(UiEvent::PointerMove { x: end.0, y: end.1 });
    app.dispatch_ui_event(UiEvent::PointerUp { x: end.0, y: end.1 });
    let selected = "check line 001\ncheck line 002";
    assert_eq!(app.detail_selection.selected_text(), selected);

    assert!(right_click(&mut app, (x + 8.0, y)).is_empty());
    assert_eq!(labels(&app), ["Copy"]);
    app.render_frame(W, H, 1.0);
    assert_eq!(app.detail_selection.selected_text(), selected, "opening Copy keeps the selection");

    let (x, y) = hit_center(&app, "ctx:item");
    let intents = app.dispatch_ui_event(UiEvent::PointerDown { x, y, clicks: 1, shift: false, mod_primary: false, button: 0, touch: false });
    app.dispatch_ui_event(UiEvent::PointerUp { x, y });
    app.render_frame(W, H, 1.0);
    assert_eq!(intents, [ClientIntent::CopyText { text: selected.to_owned() }]);
    assert!(app.context_menu.is_none());
    assert_eq!(app.detail_selection.selected_text(), selected, "clicking Copy keeps the selection");
}

#[test]
fn a_right_click_on_a_control_never_runs_its_left_click_action() {
    let mut app = markdown_app();
    let (x, y) = hit_center(&app, "composer:attach");
    let intents = right_click(&mut app, (x, y));
    assert!(intents.is_empty(), "a right click on the attach key opened the picker: {intents:?}");
    assert!(app.context_menu.is_none(), "a plain control has no menu");
    let row = app.last_frame.as_ref().and_then(|f| f.hit_regions.iter().find(|r| r.action == "sessions:open" && r.payload == "rich"))
        .map(|r| r.rect).expect("session row");
    let (x, y) = center(row);
    let intents = right_click(&mut app, (x, y));
    assert!(intents.is_empty(), "a right click on a session row opened it: {intents:?}");
    assert_eq!(app.sessions.menu.as_deref(), Some("rich"), "a session row opens the menu of its ··· key");
}

#[test]
fn context_areas_stay_out_of_the_hit_regions() {
    let app = markdown_app();
    let frame = app.last_frame.as_ref().expect("frame");
    assert!(!frame.context_regions.is_empty());
    for region in &frame.context_regions {
        let (x, y) = (region.rect.x + 2.0, region.rect.y + 2.0);
        let touch = vf_gpui::input::hit_test_touch(&frame.hit_regions, x, y);
        assert!(touch.is_none_or(|hit| hit.rect != region.rect), "{:?} became a touch barrier", region.kind);
    }
    // A drag over a reply still selects text.
    let mut app = markdown_app();
    let message = region(&app, ContextKind::Message);
    let (x, y) = (message.x + 2.0, message.y + 8.0);
    app.dispatch_ui_event(UiEvent::PointerDown { x, y, clicks: 1, shift: false, mod_primary: false, button: 0, touch: false });
    app.dispatch_ui_event(UiEvent::PointerMove { x: x + 60.0, y });
    app.dispatch_ui_event(UiEvent::PointerUp { x: x + 60.0, y });
    assert!(app.selection.has_selection(), "the context area blocked a text drag");
}

#[test]
fn a_long_press_opens_the_same_menu_and_its_release_is_not_a_tap() {
    let mut app = markdown_app();
    app.now_ms = 1_000;
    let code = region(&app, ContextKind::Code);
    let (x, y) = (code.x + 40.0, code.bottom() - 8.0);
    app.dispatch_ui_event(UiEvent::TouchStart { x, y, clicks: 1 });
    app.dispatch_ui_event(UiEvent::Tick { now_ms: 1_499 });
    assert!(app.context_menu.is_none());
    app.dispatch_ui_event(UiEvent::Tick { now_ms: 1_500 });
    assert_eq!(labels(&app), vec!["Copy code"]);
    assert!(app.context_menu.as_ref().is_some_and(|menu| menu.touch), "touch rows are 44 px");
    // The browser's own menu event during the press repeats it.
    app.dispatch_ui_event(UiEvent::ContextMenu { x, y, touch: false });
    let intents = app.dispatch_ui_event(UiEvent::TouchEnd { x, y, cancelled: false });
    assert!(intents.is_empty());
    assert!(app.context_menu.is_some(), "the release left the menu open");
}

fn compaction(id: i64, parent: i64, before: u64, after: u64) -> ServerEventEnvelope {
    let node = serde_json::from_value(json!({
        "id": id, "session_uid": "rich", "parent_id": parent, "kind": "compaction",
        "body": "## Goal and acceptance\nKeep going", "created_ms": 20,
        "meta": {"covered_through": parent, "before": before, "after": after},
    })).expect("node");
    ServerEventEnvelope {
        seq: 1_000,
        event: vf_harness_proto::events::ServerEvent::NodeCommitted {
            session_uid: "rich".to_owned(), branch_id: "main".to_owned(), node,
        },
    }
}

fn last_summary(app: &VfWebApp) -> Option<crate::stream::TurnBlock> {
    app.stream_turns().last().and_then(|turn| turn.blocks.last().cloned())
        .filter(|block| matches!(block, crate::stream::TurnBlock::Summary { .. }))
}

#[test]
fn hand_off_now_shows_its_row_at_once_then_the_drop_or_a_retry() {
    use crate::stream::{HandoffRow, TurnBlock};
    let mut app = rich_app(false);
    app.composer.usage_popover_open = true;
    let texts = overlay_texts(&app.render_frame(W, H, 1.0).scene);
    assert!(texts.iter().any(|t| t == "Hand off at") && texts.iter().any(|t| t == "Hand off now"), "{texts:?}");

    app.transcript_scroll.follow_tail = false;
    let mut intents = Vec::new();
    app.handle_hit_action("composer:handoff_now", "", &mut intents);
    assert!(matches!(&intents[..], [ClientIntent::Compact { .. }]), "{intents:?}");
    assert!(!app.composer.usage_popover_open && app.transcript_scroll.follow_tail);
    assert!(matches!(last_summary(&app), Some(TurnBlock::Summary { handoff: Some(HandoffRow::Writing), .. })));
    let texts = overlay_texts(&app.render_frame(W, H, 1.0).scene);
    assert!(texts.iter().any(|t| t == "Writing handoff"), "the next frame shows the row");
    assert!(app.has_live_spinner(), "the row animates until it lands");
    let mut again = Vec::new();
    app.handle_hit_action("composer:handoff_now", "", &mut again);
    assert!(again.is_empty(), "a second press while writing sends nothing");

    app.handle_action_response(None, ActionResponse::Rejected { code: "model".to_owned(), message: "the note missed a section".to_owned() });
    assert_eq!(last_summary(&app), Some(TurnBlock::Summary {
        node_id: crate::stream::HANDOFF_ROW, text: String::new(), tokens: None,
        handoff: Some(HandoffRow::Failed("the note missed a section".to_owned())),
    }));
    assert!(app.state.toast.is_none(), "the row carries the reason");
    let frame = app.render_frame(W, H, 1.0).scene;
    assert!(frame.all_commands().any(|cmd| matches!(cmd,
        DrawCommand::Text { text, color, .. } if text == "Retry" && *color == crate::tokens::Palette2026::light().link.to_css()
    )));
    let mut intents = Vec::new();
    app.handle_hit_action("composer:handoff_now", "", &mut intents);
    assert!(matches!(&intents[..], [ClientIntent::Compact { .. }]), "Retry asks again");

    app.ingest_server_event(compaction(20, 9, 19_000, 2_100));
    assert!(app.state.handoff.is_none());
    assert!(matches!(last_summary(&app), Some(TurnBlock::Summary { node_id: 20, tokens: Some((19_000, 2_100)), handoff: None, .. })));
    let texts = overlay_texts(&app.render_frame(W, H, 1.0).scene);
    assert!(texts.iter().any(|t| t == "19k → 2.1k"), "{texts:?}");
    assert!(!texts.iter().any(|t| t == "Writing handoff"));
}

#[test]
fn the_host_menu_hands_off_and_closes() {
    let mut app = rich_app(false);
    app.host_menu_open = true;
    let texts = overlay_texts(&app.render_frame(W, H, 1.0).scene);
    assert!(texts.iter().any(|t| t == "Hand off"), "{texts:?}");
    let mut intents = Vec::new();
    app.handle_hit_action("ring0:hand_off", "", &mut intents);
    assert!(matches!(&intents[..], [ClientIntent::Compact { .. }]));
    assert!(!app.host_menu_open && app.state.handoff_writing());
}

fn tree_wire(app: &VfWebApp) -> String {
    let load = app.tree_nav.loading.as_ref().expect("load").generation;
    let items: Vec<Value> = (11..=13).map(|id| json!({"node_id": id, "kind": "tool_call", "summary": format!("step {id}")}))
        .chain([json!({"node_id": 14, "kind": "assistant", "summary": "the reply"})]).collect();
    let node = |id: i64, tip: i64, parent: Option<i64>, kind: &str, items: Value| json!({
        "turn_node_id": id, "tip_node_id": tip, "user_parent_node_id": parent, "kind": kind,
        "depth": 0, "is_detached_tip": false, "on_active_path": true,
        "prompt_preview": if kind == "compaction" { "## Goal and acceptance" } else { "a prompt" },
        "reply_preview": "", "steps": 0, "tokens_out": 0, "duration_ms": 0,
        "has_compaction": false, "has_file_checkpoint": false, "created_ms": id, "items": items
    });
    let _ = load;
    json!({"session_uid": "sum", "active_branch": "main", "active_head_node_id": 15,
        "tree_rev": 1, "total_nodes": 6, "truncated": false, "branches": [], "nodes": [
            node(1, 1, None, "user", json!([])),
            node(10, 14, Some(1), "user", Value::Array(items)),
            node(15, 15, Some(10), "compaction", json!([])),
    ]}).to_string()
}

#[test]
fn tree_folds_each_turns_steps_and_selects_the_latest_prompt() {
    use crate::bridge::tree::rows;
    use vf_harness_proto::tree::NodeKind;
    let nodes = json!([
        {"id": 1, "session_uid": "sum", "kind": "user", "body": "first", "created_ms": 1},
        {"id": 10, "session_uid": "sum", "parent_id": 1, "kind": "user", "body": "a prompt", "created_ms": 2},
        {"id": 11, "session_uid": "sum", "parent_id": 10, "kind": "tool_call", "created_ms": 3, "meta": {"tool": "read", "args": {"path": "a"}}},
        {"id": 12, "session_uid": "sum", "parent_id": 11, "kind": "tool_call", "created_ms": 4, "meta": {"tool": "read", "args": {"path": "b"}}},
        {"id": 13, "session_uid": "sum", "parent_id": 12, "kind": "tool_call", "created_ms": 5, "meta": {"tool": "read", "args": {"path": "c"}}},
        {"id": 14, "session_uid": "sum", "parent_id": 13, "kind": "assistant", "body": "the reply", "created_ms": 6},
        {"id": 15, "session_uid": "sum", "parent_id": 14, "kind": "compaction", "body": "## Goal and acceptance", "created_ms": 7}
    ]);
    let mut app = summary_session(15, nodes, Value::Null, json!([]));
    let mut intents = Vec::new();
    app.open_tree(None, false, &mut intents);
    assert_eq!(app.tree_nav.open.as_ref().and_then(|p| p.selected), Some(10), "the latest prompt, not the head");
    let wire = tree_wire(&app);
    let load = app.tree_nav.loading.as_ref().expect("load").generation;
    app.finish_tree_request(load, true, &wire);
    if let Some(panel) = app.tree_nav.open.as_mut() { panel.filter = 1; }

    let shape = |app: &VfWebApp| rows(&app.tree_nav, &app.state).iter()
        .map(|r| (r.text.clone(), r.inner, r.steps)).collect::<Vec<_>>();
    let s = |t: &str, inner: bool, steps: usize| (t.to_owned(), inner, steps);
    assert_eq!(shape(&app), vec![
        s("a prompt", false, 0), s("a prompt", false, 0), s("3 steps", true, 3), s("the reply", true, 0),
        s("Summary  Goal and acceptance", false, 0),
    ], "a turn with three calls takes four rows");

    app.tree_action("nav:steps", "10", &mut intents);
    assert_eq!(shape(&app)[2..6], [s("3 steps", true, 3), s("step 11", true, 0), s("step 12", true, 0), s("step 13", true, 0)]);
    assert_eq!(shape(&app)[6], s("the reply", true, 0), "the steps sit between the prompt and its reply");
    // The keyboard opens and closes the fold, and the fold row is never a rewind target.
    let fold = rows(&app.tree_nav, &app.state).into_iter().find(|r| r.steps > 0).expect("fold row");
    app.tree_action("nav:row", &fold.id.to_string(), &mut intents);
    intents.clear();
    assert!(app.tree_key("ArrowLeft", false, false, &mut intents));
    assert_eq!(shape(&app).len(), 5);
    assert!(intents.iter().all(|i| !matches!(i, ClientIntent::SessionTree { .. })), "{intents:?}");
    let frame = app.render_frame(W, H, 1.0).scene;
    let texts = overlay_texts(&frame);
    assert!(texts.iter().any(|t| t == "3 steps"), "{texts:?}");
    assert!(rows(&app.tree_nav, &app.state).iter().any(|r| r.kind == NodeKind::Compaction && !r.inner));
}

#[cfg(feature = "visual-fixture")]
#[test]
fn hand_off_and_tree_fixtures_draw_their_rows_through_the_live_path() {
    for (scene, text) in [("handoff-writing", "Writing handoff"), ("handoff-failed", "Hand off failed"),
        ("handoff-done", "540k → 2.1k"), ("tree-steps", "16 steps")]
    {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.set_reduced_motion(true);
        app.load_demo_state(scene);
        let texts = overlay_texts(&app.render_frame(W, H, 2.0).scene);
        assert!(texts.iter().any(|t| t == text), "{scene}: {texts:?}");
    }
}

#[test]
fn the_menu_over_the_viewer_takes_its_keys_and_presses_before_the_viewer() {
    let mut app = rich_app(false);
    app.open_viewer("viewer:open", "9:0");
    let _ = app.render_frame(W, H, 1.0);
    let _ = app.render_frame(W, H, 1.0);
    let image = hit_center(&app, "viewer:image");
    let open = |app: &mut VfWebApp| {
        app.dispatch_ui_event(UiEvent::ContextMenu { x: image.0, y: image.1, touch: false });
        assert_eq!(labels(app), vec!["Copy image", "Save image…"], "no Open inside the viewer");
        assert!(app.reconcile_overlays_for_frame(false, 0), "the composer takes no input under the menu");
    };
    open(&mut app);
    let (_, intents) = app.route_key_down(false, false, false, false, "ArrowDown".to_owned(), "rich", "main");
    assert!(intents.is_empty());
    let (_, intents) = app.route_key_down(false, false, false, false, "Enter".to_owned(), "rich", "main");
    assert_eq!(intents, vec![ClientIntent::CopyImage { hash: "ab".repeat(32) }]);
    assert!(app.viewer.is_open() && app.context_menu.is_none());

    open(&mut app);
    let (handled, _) = app.route_key_down(false, false, false, false, "Escape".to_owned(), "rich", "main");
    assert!(handled && app.context_menu.is_none() && app.viewer.is_open(), "Esc closes the menu, not the viewer");

    open(&mut app);
    app.dispatch_ui_event(UiEvent::PointerDown { x: image.0, y: image.1, clicks: 1, shift: false, mod_primary: false, button: 0, touch: false });
    assert!(app.context_menu.is_none() && app.viewer.is_open(), "a press on the image closes only the menu");
}

#[test]
fn a_landed_or_failed_hand_off_never_comes_back_after_a_rewind() {
    let mut app = rich_app(false);
    let mut intents = Vec::new();
    app.handle_hit_action("composer:handoff_now", "", &mut intents);
    // The snapshot that follows the command brings the checkpoint before the stream does.
    let mut nodes: Vec<Value> = app.state.nodes.values().map(|node| serde_json::to_value(node).expect("node")).collect();
    nodes.push(json!({
        "id": 20, "session_uid": "rich", "parent_id": 9, "kind": "compaction", "body": "## Goal", "created_ms": 20,
        "meta": {"covered_through": 9, "before": 40000, "after": 900}}));
    let snap = json!({
        "addr": {"session": "rich", "branch": "main"}, "head": 20, "rev": 4, "workspace": "/work/demo",
        "branches": [{"session_uid": "rich", "id": "main", "name": "main", "head_node_id": 20, "rev": 4, "updated_ms": 0}],
        "nodes": nodes,
    });
    app.load_path_snapshot(serde_json::from_value(snap).expect("snapshot"));
    assert!(app.state.handoff.is_none(), "the snapshot settles the request");
    let rewind = |app: &mut VfWebApp, head: i64, rev: u64| app.ingest_server_event(ServerEventEnvelope { seq: 2_000 + rev, event:
        vf_harness_proto::events::ServerEvent::BranchMoved {
            session_uid: "rich".to_owned(), branch_id: "main".to_owned(), head_node_id: Some(head), rev,
        } });
    rewind(&mut app, 9, 5);
    assert!(last_summary(&app).is_none() && !app.has_live_spinner(), "no Writing handoff after the rewind");

    let mut app = rich_app(false);
    app.handle_hit_action("composer:handoff_now", "", &mut Vec::new());
    app.handle_action_response(None, ActionResponse::Rejected { code: "model".to_owned(), message: "no note".to_owned() });
    assert!(app.state.handoff.is_some());
    rewind(&mut app, 6, 5);
    assert!(app.state.handoff.is_none(), "a failed request goes once its branch moves");
}

#[test]
fn every_hand_off_control_is_the_top_hit_at_its_center() {
    for (w, h) in [(W, H), (1280.0, 800.0), (390.0, 844.0)] {
        let mut app = rich_app(w < 900.0);
        app.turn_menu = None;
        app.composer.usage_popover_open = true;
        let _ = app.render_frame(w, h, 1.0);
        let frame = app.render_frame(w, h, 1.0).scene;
        let controls: Vec<_> = frame.hit_regions.iter()
            .filter(|r| matches!(r.action.as_str(), "composer:set_handoff" | "composer:handoff_now")).collect();
        assert_eq!(controls.len(), 4, "{w}: {controls:?}");
        for control in controls {
            let (x, y) = center(control.rect);
            let top = frame.hit_regions.iter().rev().find(|r| r.rect.contains(x, y)).expect("a hit");
            assert_eq!((top.action.as_str(), top.payload.as_str()), (control.action.as_str(), control.payload.as_str()),
                "{w}: {} {} is under {:?}", control.action, control.payload, top);
        }
    }
}

#[cfg(feature = "visual-fixture")]
#[test]
fn hand_off_now_uses_meta_type_and_state_ink() {
    for (fixture, running) in [("ctx-popover-full", false), ("ctx-popover-pending", true)] {
        let mut app = VfWebApp::new(ThemeMode::Light, false);
        app.set_reduced_motion(true);
        app.load_demo_state(fixture);
        let frame = app.render_frame(390.0, 844.0, 2.0).scene;
        let pal = crate::tokens::Palette2026::for_mode(ThemeMode::Light);
        // The label centers on the full height of the compact face.
        let meta = crate::tokens::TypeRole::Meta.metrics();
        let ink = if running { pal.fg3 } else { pal.link }.to_css();
        assert!(frame.all_commands().any(|cmd| matches!(cmd,
            DrawCommand::Text { text, size, line_height, color, .. }
            if text == "Hand off now" && *size == meta.size && *line_height == crate::ui::ButtonSize::Compact.height()
                && *color == ink
        )), "{fixture}");
        let button = frame.hit_regions.iter().find(|hit| hit.id == "composer:handoff_now").expect("hand off button");
        assert_eq!(button.action, if running { "" } else { "composer:handoff_now" });
        assert_eq!(frame.tooltips.contains_key(&button.id), running);
    }
}
