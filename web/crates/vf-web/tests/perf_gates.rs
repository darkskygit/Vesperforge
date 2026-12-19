use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use serde_json::json;
use vf_gpui::input::CursorKind;
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, SceneBuilder};
use vf_gpui::text::{CachedTextMeasurer, TextMeasurer};
use vf_gpui::theme::ThemeMode;
use vf_web::app::{RenderedAppFrame, UiEvent, VfWebApp};
use vf_web::state::{InputModality, PathSnapshot};
use vf_web::stream::{StreamFold, StreamLayout, StreamTurn, TurnBlock, render_work_stream};
use vf_web::tokens::Palette2026;
use vf_web::ui::Keycaps;

fn load(app: &mut VfWebApp, session: &str, turns: i64) {
    let nodes: Vec<_> = (1..=turns * 2)
        .map(|id| json!({
            "id": id, "session_uid": session, "parent_id": (id > 1).then_some(id - 1),
            "kind": if id % 2 == 1 { "user" } else { "assistant" },
            "body": if id % 2 == 1 { "Inspect the final layout." } else { "The layout is ready." },
            "created_ms": id * 250,
        }))
        .collect();
    let snapshot: PathSnapshot = serde_json::from_value(json!({
        "addr": {"session": session, "branch": "main"},
        "head": (turns > 0).then_some(turns * 2), "rev": 1, "last_seq": 1,
        "title": "Layout review", "nodes": nodes,
    }))
    .expect("valid path snapshot");
    app.load_path_snapshot(snapshot);
}

#[test]
fn wide_turn_detail_places_layout_in_one_frame_and_fades_in() {
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    load(&mut app, "detail", 1);
    frame(&mut app, 1_000);
    let settled = frame(&mut app, 2_000);
    click(&mut app, &settled, "turn:details", true);
    let opened = frame(&mut app, 2_000);
    assert!(opened.scene.hit_regions.iter().any(|hit| hit.action == "detail:back"));
    let deck = hit_rect(&opened, "deck:bg");
    assert_eq!(opened.next_timer_ms, Some(16));
    let final_frame = advance(&mut app, 2_016, 2_600);
    assert_eq!(hit_rect(&final_frame, "deck:bg"), deck);
    assert_eq!(final_frame.next_timer_ms, None);
}

fn frame(app: &mut VfWebApp, at: u64) -> RenderedAppFrame {
    app.set_now_ms(at);
    app.render_frame(1440.0, 900.0, 2.0)
}

fn click(app: &mut VfWebApp, frame: &RenderedAppFrame, action: &str, touch: bool) {
    let hit = frame
        .scene
        .hit_regions
        .iter()
        .find(|hit| hit.action == action)
        .unwrap_or_else(|| panic!("missing hit {action}"));
    let x = hit.rect.x + hit.rect.w * 0.5;
    let y = hit.rect.y + hit.rect.h * 0.5;
    app.dispatch_ui_event(UiEvent::PointerDown {
        x,
        y,
        clicks: 1,
        shift: false,
        button: 0,
        touch,
    });
    app.dispatch_ui_event(UiEvent::PointerUp { x, y });
}

#[test]
fn pg1_idle_zero_timer_and_noop_hover() {
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    for turns in [0, 200] {
        load(&mut app, "idle", turns);
        frame(&mut app, 1_000);
        let settled = frame(&mut app, 2_000);
        assert_eq!(app.compute_next_timer_ms(), None);
        let mask = app.frame_dirty_mask();
        for _ in 0..2 {
            app.dispatch_ui_event(UiEvent::PointerMove {
                x: 1438.0,
                y: 890.0,
            });
            let same = frame(&mut app, 2_000);
            assert_eq!(same.scene.cursor, settled.scene.cursor);
            assert_eq!(app.frame_dirty_mask(), mask);
            assert_eq!(same.next_timer_ms, None);
        }
    }
    app.set_input_modality(InputModality {
        coarse_pointer: true,
        can_hover: false,
        ..InputModality::default()
    });
    let before = frame(&mut app, 3_000);
    click(&mut app, &before, "ring0:toggle_host_menu", true);
    let opened = frame(&mut app, 4_000);
    assert!(opened.content_unchanged);
    assert_eq!(opened.scene.cursor, CursorKind::Default);
}

#[test]
fn pg2_epistemic_silence() {
    let mut app = VfWebApp::new(ThemeMode::Dark, false);
    for uid in ["cold", "switched"] {
        if uid == "switched" {
            app.begin_address_load();
        }
        load(&mut app, uid, 1);
        let initial = frame(&mut app, 1_000);
        assert_eq!(initial.next_timer_ms, None);
        let later = frame(&mut app, 11_000);
        assert!(later.content_unchanged && later.overlay_unchanged);
        assert_eq!(initial.scene.commands, later.scene.commands);
        assert_eq!(initial.scene.overlay, later.scene.overlay);
    }
}

#[test]
fn pg3_overlay_and_typing_isolation() {
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    load(&mut app, "typing", 1);
    let base = frame(&mut app, 1_000);
    click(&mut app, &base, "ring0:toggle_host_menu", false);
    let opened = frame(&mut app, 1_600);
    assert!(opened.content_unchanged);
    assert!(!opened.overlay_unchanged);
    click(&mut app, &opened, "ring0:toggle_host_menu", false);
    let closed = frame(&mut app, 2_200);
    assert!(closed.content_unchanged);
    assert!(!closed.overlay_unchanged);

    click(&mut app, &closed, "composer:usage_menu", false);
    let ctx = frame(&mut app, 2_300);
    assert!(ctx.content_unchanged && !ctx.overlay_unchanged);
    click(&mut app, &ctx, "composer:usage_menu", false);
    assert!(frame(&mut app, 2_400).content_unchanged);

    let (handled, _) = app.route_key_down(true, false, false, false, "k".into(), "typing", "main");
    assert!(handled);
    let palette = frame(&mut app, 2_500);
    assert!(palette.content_unchanged && !palette.overlay_unchanged);
    assert!(palette.scrim.is_some());
    let (handled, _) = app.route_key_down(
        false,
        false,
        false,
        false,
        "Escape".into(),
        "typing",
        "main",
    );
    assert!(handled);
    assert!(frame(&mut app, 2_500).content_unchanged);
    advance(&mut app, 2_516, 2_690);

    let mut draft = String::new();
    for letter in "twenty letters typed".chars() {
        draft.push(letter);
        app.dispatch_ui_event(UiEvent::ComposerInput {
            text: draft.clone(),
        });
        let typed = frame(&mut app, 2_700 + draft.len() as u64 * 10);
        assert_eq!(typed.composer_text, draft);
        if draft.len() > 1 {
            assert!(typed.content_unchanged, "content changed after {draft:?}");
            assert!(typed.overlay_unchanged);
        }
    }

    app.dispatch_ui_event(UiEvent::ComposerInput {
        text: "/tree".to_owned(),
    });
    let before_tree = frame(&mut app, 3_000);
    assert_eq!(before_tree.composer_text, "/tree");
    app.dispatch_ui_event(UiEvent::ComposerKeyDown {
        key: "Enter".to_owned(),
        shift: false,
        key_code: 0,
        is_composing: false,
        modified: false,
        inner: false,
    });
    let tree = frame(&mut app, 3_100);
    assert!(
        tree.scene
            .hit_regions
            .iter()
            .any(|hit| hit.id == "nav:panel")
    );
    assert!(tree.composer_text.is_empty());
    assert!(
        tree.content_damage.is_some(),
        "clearing a slash command only changes the Deck"
    );
}

fn hit_rect(frame: &RenderedAppFrame, action: &str) -> vf_gpui::layout::Rect {
    frame.scene.hit_regions.iter().find(|hit| hit.action == action)
        .unwrap_or_else(|| panic!("missing {action}")).rect
}

fn advance(app: &mut VfWebApp, from: u64, until: u64) -> RenderedAppFrame {
    for now in (from..until).step_by(16) {
        frame(app, now);
    }
    frame(app, until)
}

fn palette_key(app: &mut VfWebApp, key: &str) {
    assert!(app.route_key_down(key == "k", false, false, false, key.into(), "motion", "main").0);
}

#[test]
fn pg4_presence_interrupt_c1_and_exit_frame0_inert_and_focus_release() {
    let mut app = VfWebApp::new(ThemeMode::Dark, false);
    load(&mut app, "motion", 1);
    frame(&mut app, 1_000);
    palette_key(&mut app, "k");
    let alpha = |frame: &RenderedAppFrame| frame.float_plates.last().unwrap().opacity;
    let entered = frame(&mut app, 1_016);
    assert!(alpha(&entered) > 0.0 && alpha(&entered) < 1.0);
    assert_eq!(entered.ephemeral_opacity, Some(alpha(&entered)));
    let before = frame(&mut app, 1_024);
    let hit = hit_rect(&before, "palette:panel");
    assert!(before.scene.dom_anchors.iter().any(|anchor| anchor.id == "vf-cmdk"));

    palette_key(&mut app, "Escape");
    let closing = frame(&mut app, 1_024);
    assert_eq!(alpha(&closing), alpha(&before), "retarget preserves position");
    assert_eq!(closing.ephemeral_opacity, Some(alpha(&closing)));
    assert!(closing.scene.dom_anchors.iter().any(|anchor| anchor.id == "vf-cmdk" && anchor.inert));
    assert!(closing.scene.dom_anchors.iter().any(|anchor| anchor.id == "vf-composer" && !anchor.inert));
    assert!(!closing.scene.hit_regions.iter().any(|region| region.id.starts_with("palette:")));
    let beneath = vf_gpui::input::hit_test(&closing.scene.hit_regions, hit.x + 1.0, hit.y + 1.0);
    assert!(beneath.is_none_or(|hit| !hit.id.starts_with("palette:")));
    assert!(alpha(&frame(&mut app, 1_025)) > alpha(&closing), "retarget preserves the incoming velocity");
    let returning = frame(&mut app, 1_042);
    palette_key(&mut app, "k");
    assert_eq!(alpha(&frame(&mut app, 1_042)), alpha(&returning));
    let open = advance(&mut app, 1_058, 1_500);
    assert_eq!(open.next_timer_ms, None);
    palette_key(&mut app, "Escape");
    let closed = advance(&mut app, 1_500, 2_000);
    assert!(closed.float_plates.is_empty());
    assert!(!closed.scene.dom_anchors.iter().any(|anchor| anchor.id == "vf-cmdk"));
    assert_eq!(closed.next_timer_ms, None);
}

fn run_state(app: &mut VfWebApp, seq: u64, phase: vf_harness_proto::events::RunPhase) {
    use vf_harness_proto::events::{ServerEvent, ServerEventEnvelope};
    app.ingest_server_event(ServerEventEnvelope {
        seq,
        event: ServerEvent::RunState {
            session_uid: "motion".into(), branch_id: "main".into(),
            run_id: if seq < 20 { 7 } else { 8 }, epoch: if seq < 20 { 1 } else { 2 },
            phase, turn_key: None, resume_turn_key: None,
        },
    });
}

fn last_reply_y(frame: &RenderedAppFrame) -> f32 {
    frame.scene.commands.iter().filter_map(|cmd| {
        match cmd {
            vf_gpui::scene::DrawCommand::Text { text, y, .. } if text == "The layout is ready." => Some(*y),
            _ => None,
        }
    }).last().expect("last reply on the scene")
}

#[test]
fn pg5_real_launchpad_and_pulse_transitions_settle_to_none() {
    use vf_harness_proto::events::RunPhase;
    let mut app = VfWebApp::new(ThemeMode::Dark, false);
    load(&mut app, "motion", 0);
    let launchpad = frame(&mut app, 1_000);
    let top = hit_rect(&launchpad, "deck:bg").y;
    app.dispatch_ui_event(UiEvent::ComposerInput { text: "Inspect the final layout.".into() });
    app.dispatch_ui_event(UiEvent::ComposerKeyDown {
        key: "Enter".into(), shift: false, key_code: 0, is_composing: false, modified: false, inner: false,
    });
    run_state(&mut app, 10, RunPhase::Running);
    assert!((hit_rect(&frame(&mut app, 1_000), "deck:bg").y - top).abs() <= 0.5);
    let middle = hit_rect(&frame(&mut app, 1_032), "deck:bg").y;
    let bottom = hit_rect(&advance(&mut app, 1_048, 1_500), "deck:bg").y;
    assert!(top < middle && middle < bottom, "{top} -> {middle} -> {bottom}");
    run_state(&mut app, 11, RunPhase::Done);
    let stopped = frame(&mut app, 1_500);
    assert!(!stopped.scene.hit_regions.iter().any(|hit| hit.action == "composer:stop"));
    assert_eq!(advance(&mut app, 1_500, 2_000).next_timer_ms, None);

    load(&mut app, "motion", 40);
    let idle = advance(&mut app, 2_000, 2_400);
    let mut gap = hit_rect(&idle, "deck:bg").y - last_reply_y(&idle);
    run_state(&mut app, 20, RunPhase::Running);
    for now in (2_400..2_720).step_by(16) {
        if now == 2_432 {
            app.ingest_server_event(serde_json::from_value(json!({
                "seq": 21,
                "event": { "type": "node_committed", "session_uid": "motion", "branch_id": "main",
                    "node": { "id": 81, "session_uid": "motion", "parent_id": 80, "kind": "assistant",
                        "created_ms": 20_250, "body": "A live update added another paragraph.\n\nThe layout is ready." } }
            })).expect("valid live arrival"));
        }
        let moving = frame(&mut app, now);
        let actual_gap = hit_rect(&moving, "deck:bg").y - last_reply_y(&moving);
        if matches!(now, 2_400 | 2_432) {
            // Starting the run removes a receipt. The live node adds a paragraph.
            // Repainting the same content at the same time must have no effect.
            let same_time = frame(&mut app, now);
            gap = hit_rect(&same_time, "deck:bg").y - last_reply_y(&same_time);
        }
        assert!((actual_gap - gap).abs() <= 0.5, "time={now}, gap={actual_gap}, expected={gap}");
    }
    app.dispatch_ui_event(UiEvent::Wheel { x: 650.0, y: 400.0, delta_x: 0.0, delta_y: -200.0, delta_mode: 0 });
    let scrolled = frame(&mut app, 2_720);
    assert_eq!(hit_rect(&scrolled, "deck:bg").h - hit_rect(&idle, "deck:bg").h, 28.0);
    let reply = last_reply_y(&scrolled);
    run_state(&mut app, 22, RunPhase::Done);
    for now in (2_720..3_100).step_by(16) {
        assert_eq!(last_reply_y(&frame(&mut app, now)), reply);
    }
    assert_eq!(frame(&mut app, 3_100).next_timer_ms, None);
}

#[test]
fn pg6_scroll_router_line_mode_axis_lock_and_touch_drag() {
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    load(&mut app, "motion", 40);
    let phone = |app: &mut VfWebApp, now| {
        app.set_now_ms(now);
        app.render_frame(390.0, 844.0, 2.0)
    };
    phone(&mut app, 1_000);
    let idle = phone(&mut app, 1_016);
    let tail = last_reply_y(&idle);
    app.dispatch_ui_event(UiEvent::TouchStart { x: 180.0, y: 420.0, clicks: 1 });
    app.dispatch_ui_event(UiEvent::TouchMove { x: 181.0, y: 418.0 });
    assert_eq!(last_reply_y(&phone(&mut app, 1_016)), tail);
    app.dispatch_ui_event(UiEvent::TouchMove { x: 208.0, y: 400.0 });
    assert_eq!(last_reply_y(&phone(&mut app, 1_016)), tail);
    app.dispatch_ui_event(UiEvent::TouchMove { x: 180.0, y: 410.0 });
    assert_eq!(last_reply_y(&phone(&mut app, 1_016)), tail + 10.0);
    app.dispatch_ui_event(UiEvent::TouchMove { x: 180.0, y: 400.0 });
    app.dispatch_ui_event(UiEvent::TouchEnd { x: 180.0, y: 400.0, cancelled: true });
    assert_eq!(last_reply_y(&phone(&mut app, 1_016)), tail);

    app.dispatch_ui_event(UiEvent::Wheel { x: 180.0, y: 420.0, delta_x: 0.0, delta_y: -2.0, delta_mode: 1 });
    assert_eq!(last_reply_y(&phone(&mut app, 1_016)), tail);
    for now in (1_032..1_400).step_by(16) { phone(&mut app, now); }
    let line_scroll = last_reply_y(&phone(&mut app, 1_400));
    assert_eq!(line_scroll - tail, 40.0);
    app.dispatch_ui_event(UiEvent::TouchStart { x: 175.0, y: 420.0, clicks: 1 });
    app.dispatch_ui_event(UiEvent::TouchMove { x: 180.0, y: 428.0 });
    assert_eq!(last_reply_y(&phone(&mut app, 1_416)), line_scroll);
    app.dispatch_ui_event(UiEvent::TouchMove { x: 184.0, y: 450.0 });
    assert_eq!(last_reply_y(&phone(&mut app, 1_432)) - line_scroll, 22.0);
    app.dispatch_ui_event(UiEvent::TouchEnd { x: 184.0, y: 450.0, cancelled: true });

    let lines = (1..=40).map(|line| json!({
        "kind": "added", "new_line": line, "text": "long code line ".repeat(25),
    })).collect::<Vec<_>>();
    app.set_session_diff("motion", serde_json::from_value(json!({
        "git": true, "has_baseline": true, "workspace_busy": false, "truncated": false,
        "files": [{ "path": "src/check.rs", "status": "modified", "added": 40, "removed": 0,
            "binary": false, "truncated": false, "can_revert": false,
            "hunks": [{ "old_start": 0, "old_lines": 0, "new_start": 1, "new_lines": 40,
                "can_revert": false, "lines": lines }] }],
    })).expect("valid workspace diff"));
    let visible = phone(&mut app, 1_448);
    click(&mut app, &visible, "topbar:changes", true);
    for now in (1_464..1_950).step_by(16) { phone(&mut app, now); }
    let changes = phone(&mut app, 1_950);
    let before = last_reply_y(&changes);
    let code = hit_rect(&changes, "diff:scroll");
    app.dispatch_ui_event(UiEvent::Wheel {
        x: code.x + code.w / 2.0, y: code.y + 10.0,
        delta_x: 100.0, delta_y: -10.0, delta_mode: 0,
    });
    assert_eq!(app.diff_scroll_x.get("src/check.rs"), Some(&100.0));
    assert_eq!(app.diff_scroll_y, 0.0);
    assert_eq!(last_reply_y(&phone(&mut app, 1_966)), before);
    let x = code.x + code.w / 2.0;
    let y = code.y + 10.0;
    app.dispatch_ui_event(UiEvent::TouchStart { x, y, clicks: 1 });
    app.dispatch_ui_event(UiEvent::TouchMove { x: x - 24.0, y: y + 3.0 });
    app.dispatch_ui_event(UiEvent::TouchMove { x: x - 24.0, y: y + 29.0 });
    app.dispatch_ui_event(UiEvent::TouchEnd { x: x - 24.0, y: y + 29.0, cancelled: true });
    assert_eq!(app.diff_scroll_x.get("src/check.rs"), Some(&124.0));
    assert_eq!(app.diff_scroll_y, 0.0);

}

fn rich_reply(turn: i64) -> String {
    use std::fmt::Write;
    let mut reply = format!(
        "Review marker {turn:03}. The checks passed with `LayoutKey` unchanged.\n\nThe result is ready for the next pass."
    );
    if turn % 3 == 1 {
        reply.push_str("\n\n```rust\n");
        for line in 1..=18 {
            writeln!(reply, "    check_layout({line});").unwrap();
        }
        reply.push_str("```");
    }
    if turn % 10 == 0 {
        reply.push_str("\n\n| Stage | Input | Status |\n| --- | --- | --- |\n| Read | Source | Done |\n| Parse | Input | Done |\n| Check | Output | Done |\n| Save | Report | Done |");
    }
    reply
}

fn rich_stream_snapshot(session: &str, turns: i64) -> serde_json::Value {
    let mut nodes = Vec::new();
    let mut push = |kind, body: String, meta: serde_json::Value, call: Option<i64>| {
        let id = nodes.len() as i64 + 1;
        nodes.push(json!({
            "id": id, "session_uid": session, "parent_id": (id > 1).then_some(id - 1),
            "kind": kind, "body": body, "created_ms": id * 250, "gen_id": (id - 1) / 8 + 1,
            "call_node_id": call, "meta": meta,
        }));
        id
    };
    for turn in 1..=turns {
        push("user", format!("Inspect the layout for review {turn:03}."), json!(null), None);
        for (tool, args, result) in [
            ("bash", json!({"cmd": "cargo check"}), "Checking layout\nFinished checking"),
            ("read", json!({"path": "src/layout.rs"}), "LayoutKey { width, revision }"),
            ("read", json!({"path": "src/stream.rs"}), "Keep the visible text anchored."),
        ] {
            let call = push("tool_call", String::new(), json!({"tool": tool, "args": args}), None);
            push(
                "tool_result",
                result.to_owned(),
                json!({"tool": tool, "status": "done", "is_error": false, "duration_ms": 25}),
                Some(call),
            );
        }
        push("assistant", rich_reply(turn), json!(null), None);
    }
    json!({
        "addr": {"session": session, "branch": "main"},
        "head": turns * 8, "rev": 1, "last_seq": 1, "title": "Layout review", "nodes": nodes,
    })
}

fn rich_stream_app(snapshot: serde_json::Value, turns: i64) -> VfWebApp {
    let mut app = VfWebApp::new(ThemeMode::Light, false);
    app.set_reduced_motion(true);
    app.load_path_snapshot(serde_json::from_value(snapshot).unwrap());
    for turn in (5..=turns).step_by(5) {
        let prompt = (turn - 1) * 8 + 1;
        app.fold.work.insert((prompt, 0));
        app.fold.steps.insert(prompt + 1);
    }
    app
}

fn wheel(app: &mut VfWebApp, delta_y: f32) {
    app.dispatch_ui_event(UiEvent::Wheel {
        x: 650.0, y: 400.0, delta_x: 0.0, delta_y, delta_mode: 0,
    });
}

fn stream_event(app: &mut VfWebApp, event: serde_json::Value) {
    let seq = if event["type"] == "run_state" { 2 } else { 0 };
    app.ingest_server_event(serde_json::from_value(json!({"seq": seq, "event": event})).unwrap());
}

fn start_stream(app: &mut VfWebApp, reply: &str) {
    stream_event(app, json!({
        "type": "run_state", "session_uid": "stream", "branch_id": "main",
        "run_id": 7, "epoch": 1, "phase": "running",
    }));
    stream_delta(app, reply);
}

fn stream_delta(app: &mut VfWebApp, delta: &str) {
    stream_event(app, json!({
        "type": "token_delta", "session_uid": "stream", "branch_id": "main",
        "run_id": 7, "epoch": 1, "delta": delta,
    }));
}

fn streaming_snapshot(mut snapshot: serde_json::Value, turns: i64) -> serde_json::Value {
    snapshot["nodes"].as_array_mut().unwrap().pop();
    snapshot["head"] = json!(turns * 8 - 1);
    snapshot
}

type WidthKey = (String, u32, bool, u16);

#[derive(Default)]
struct CountingMeasurer {
    inner: CachedTextMeasurer,
    widths: RefCell<HashMap<WidthKey, f32>>,
    new_widths: Cell<usize>,
    history_reflows: Cell<usize>,
}

impl TextMeasurer for CountingMeasurer {
    fn measure_width(&self, text: &str, size: f32, mono: bool, weight: FontWeight) -> f32 {
        if text.starts_with("Review marker ") && !text.starts_with("Review marker 200.") {
            self.history_reflows.set(self.history_reflows.get() + 1);
        }
        *self.widths.borrow_mut().entry((text.to_owned(), size.to_bits(), mono, weight as u16))
            .or_insert_with(|| {
                self.new_widths.set(self.new_widths.get() + 1);
                self.inner.measure_width(text, size, mono, weight)
            })
    }
}

const LONG_STAGE: Rect = Rect::new(0.0, 60.0, 1440.0, 840.0);
const LONG_BOTTOM_PAD: f32 = 120.0;

fn measure_stream(
    fold: &mut StreamFold,
    turns: &[StreamTurn],
    measure: &CountingMeasurer,
    offset: f32,
    now: u64,
) -> (StreamLayout, Vec<(i64, f32)>) {
    let mut scene = SceneBuilder::new(1440.0, 900.0, 2.0);
    let mut tops = Vec::new();
    let layout = render_work_stream(
        &mut scene, &Palette2026::for_mode(ThemeMode::Light), measure, LONG_STAGE, offset,
        turns, None, None, fold, &mut tops, now, false, LONG_BOTTOM_PAD, offset > 0.0,
        false, Keycaps::default(), true, None,
    );
    (layout, tops)
}

#[test]
fn pg7_long_stream_200_turn_draw_and_measure_budget() {
    const MAX_DRAW_CALLS: usize = 400;
    let app = |turns| rich_stream_app(rich_stream_snapshot("stream", turns), turns);
    let mut short = app(20);
    let mut long = app(200);
    for app in [&mut short, &mut long] {
        frame(app, 1_000);
        frame(app, 1_016);
    }
    for step in 0..10 {
        wheel(&mut short, -180.0);
        wheel(&mut long, -180.0);
        let now = 1_032 + step * 16;
        let short_calls = frame(&mut short, now).scene.commands.len();
        let long_calls = frame(&mut long, now).scene.commands.len();
        assert!(long_calls <= MAX_DRAW_CALLS && long_calls <= short_calls * 6 / 5,
            "wheel step {step}: {long_calls} commands in 200 turns, {short_calls} in 20");
    }

    let measure = CountingMeasurer::default();
    let turns = vf_web::bridge::build_stream_turns(&long.state, 0);
    let mut fold = long.fold.clone();
    let (full, _) = measure_stream(&mut fold, &turns, &measure, 0.0, 2_000);
    let tail = full.total_h - LONG_STAGE.h;
    let right_before_tail = tail - 10.0 * 180.0;
    for step in 0..=10 {
        measure_stream(&mut fold, &turns, &measure, tail - step as f32 * 180.0, 2_016);
    }
    measure.new_widths.set(0);
    for step in 1..=10 {
        let offset = if step <= 5 {
            right_before_tail + step as f32 * 180.0
        } else {
            right_before_tail + (10 - step) as f32 * 180.0
        };
        measure_stream(&mut fold, &turns, &measure, offset, 2_032 + step * 16);
    }
    assert_eq!(measure.new_widths.get(), 0, "steady wheel measures a new width");

    let snapshot = streaming_snapshot(rich_stream_snapshot("stream", 200), 200);
    let mut running = rich_stream_app(snapshot, 200);
    let reply = format!("{}\n\nDraft continuation ", rich_reply(200));
    start_stream(&mut running, &reply);
    let mut turns = vf_web::bridge::build_stream_turns(&running.state, 0);
    let final_index = turns.len() - 1;
    for now in 0..521 {
        let Some(TurnBlock::Prose(text)) = turns[final_index].blocks.last_mut() else {
            panic!("missing live prose");
        };
        text.push('.');
        measure_stream(&mut fold, &turns, &measure, tail, 3_000 + now);
    }
    stream_delta(&mut running, &".".repeat(521));
    frame(&mut running, 4_000);
    frame(&mut running, 4_016);
    for i in 0..30 {
        let delta = " word";
        stream_delta(&mut running, delta);
        let rendered = frame(&mut running, 4_032 + i * 16);
        assert!(rendered.scene.commands.len() <= MAX_DRAW_CALLS, "stream delta {i}");
        let Some(TurnBlock::Prose(text)) = turns[final_index].blocks.last_mut() else {
            panic!("missing live prose");
        };
        text.push_str(delta);
        measure.history_reflows.set(0);
        measure_stream(&mut fold, &turns, &measure, tail, 4_032 + i * 16);
        assert_eq!(measure.history_reflows.get(), 0, "stream delta {i} reflowed history");
    }
    assert_cross_screen_drag(&mut long);
}

fn assert_cross_screen_drag(app: &mut VfWebApp) {
    let origin_id = (192 - 1) * 8 + 1;
    let (_, origin_top) = *app.turn_tops.iter().find(|(turn, _)| *turn == origin_id).unwrap();
    wheel(app, origin_top - 140.0 - app.transcript_scroll.scroll_y);
    frame(app, 6_000);
    let origin = app.selection.spans().iter()
        .find(|span| span.owner.0 == origin_id && span.text.starts_with("Review marker 192."))
        .expect("turn 192 starts in the viewport");
    let x = origin.rect.x + 1.0;
    let y = origin.rect.y + origin.rect.h * 0.5;
    app.dispatch_ui_event(UiEvent::PointerDown { x, y, clicks: 1, shift: false, button: 0, touch: false });
    let (x, y) = (x + 360.0, 899.0);
    app.dispatch_ui_event(UiEvent::PointerMove { x, y });
    let mut reached_end = false;
    for tick in 1..300 {
        frame(app, 6_000 + tick * 16);
        if app.selection.selected_text().contains("Review marker 200.") {
            reached_end = true;
            break;
        }
    }
    app.dispatch_ui_event(UiEvent::PointerUp { x, y });
    assert!(reached_end);
    assert!(app.selection.has_selection());
    let selected = app.selection.selected_text();
    assert!(selected.contains("Review marker 192."));
    assert!(selected.contains("Review marker 200."));
}

#[test]
fn windowed_stream_keeps_piece_offsets_and_sticky_prompt() {
    let app = rich_stream_app(rich_stream_snapshot("offsets", 200), 200);
    let turns = vf_web::bridge::build_stream_turns(&app.state, 0);
    let measure = CountingMeasurer::default();
    let mut windowed = app.fold.clone();
    let (full, _) = measure_stream(&mut windowed, &turns, &measure, 0.0, 1_000);
    let offset = full.total_h - 1_120.0;
    // Warm the anchor at this position before comparing the skipped turn offsets.
    measure_stream(&mut windowed, &turns, &measure, offset, 1_016);
    let (hit, hit_tops) = measure_stream(&mut windowed, &turns, &measure, offset, 1_032);
    let mut cold = app.fold;
    let (miss, miss_tops) = measure_stream(&mut cold, &turns, &measure, offset, 1_032);
    assert_eq!(hit, miss);
    assert_eq!(hit_tops, miss_tops);
    for turn in &turns {
        for piece in -1..3 {
            assert_eq!(windowed.piece_span((turn.node_id, piece)), cold.piece_span((turn.node_id, piece)));
        }
    }
}
